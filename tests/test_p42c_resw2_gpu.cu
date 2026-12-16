// One GB10, no NIC or model files. Time one fresh routed band, including
// the counter reset. GB/s counts useful packed W2 bytes, not DRAM counters.
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_w2_p42a_resw2.cuh"

namespace {
namespace res = ds41::prefill_p42a;
using ds41::runtime::rt_prefill_moe_w2_p24a_kernel;

struct Weights {
    Slab w{kH * kI / 2, 42};
    Buf<uint8_t> raw{size_t(kE) * kH * kKBlks}, blob{size_t(kE) * kH * (kKBlks + 1)};
    Buf<uint32_t> offsets{size_t(kE) * kH};
    Buf<const uint8_t*> scales{kE};
    Buf<const uint32_t*> tables{kE};

    Weights() {
        std::mt19937 rng(42);
        std::vector<uint8_t> plain, packed;
        std::vector<uint32_t> off;
        std::vector<size_t> base;
        build_mixed_s2_modes(kE, plain, packed, off, base, rng);
        packed.resize(blob.n);
        raw.put(plain.data());
        blob.put(packed.data());
        offsets.put(off.data());
        std::vector<const uint8_t*> s(kE);
        std::vector<const uint32_t*> t(kE);
        for (int i = 0; i < kE; ++i) {
            // Mix raw experts and tagged 0/1/2 rows in the same grid.
            s[i] = i % 4 ? blob.p + base[i] : raw.p + size_t(i) * kH * kKBlks;
            t[i] = i % 4 ? offsets.p + i * kH : nullptr;
        }
        scales.put(s.data());
        tables.put(t.data());
    }
};

// A shuffled partition per round gives exactly me rows per active expert.
// A partial expert set exercises compact IDs, empty suffix and nonidentity mapping.
RoutingData balanced(int me, int active) {
    std::mt19937 rng(123);
    std::vector<int> ids(active);
    std::vector<std::vector<std::pair<int, uint8_t>>> buckets(active);
    for (int i = 0; i < active; ++i) ids[i] = i;
    RoutingData r;
    for (int round = 0; round < me; ++round) {
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int i = 0; i < active; i += kTopK) {
            std::sort(ids.begin() + i, ids.begin() + i + kTopK);
            for (int slot = 0; slot < kTopK; ++slot)
                buckets[ids[i + slot]].emplace_back(r.M, uint8_t(slot));
            ++r.M;
        }
    }
    for (int ei = 0; ei < kE; ++ei) {
        r.expert_offs.push_back(int(r.expert_rows.size()));
        r.active_exp.push_back(ei < active ? ei * (kE / active) : 0);
        if (ei < active) {
            for (auto v : buckets[ei]) {
                r.expert_rows.push_back(v.first);
                r.pair_slot.push_back(v.second);
            }
            for (int j = 0; j < me; j += 128) {
                r.tile_ei.push_back(ei);
                r.tile_moff.push_back(j);
            }
        }
        r.expert_ends.push_back(int(r.expert_rows.size()));
    }
    r.expert_offs.push_back(int(r.expert_rows.size()));
    r.n_tiles = int(r.tile_ei.size());
    return r;
}

// Key by logical token and slot so repacking a batch leaves inputs unchanged.
static __global__ void activations(uint8_t* x, uint8_t* sc, const int32_t* tokens, const uint8_t* slots) {
    const int row = blockIdx.x;
    const unsigned key = unsigned(tokens[row] * kTopK + slots[row]) * 2654435761u;
    for (int k = threadIdx.x; k < kI; k += blockDim.x) {
        const unsigned bits = (key + 1 + k) * 0x7feb352du;
        x[row * kI + k] = (bits ^ (bits >> 16)) & 0xbf;
        if (k < kKBlks) sc[row * kKBlks + k] = 119 + ((bits >> 16) & 15);
    }
}

enum class Path { staged, split_ab, dual, half_b };
enum class SharedInput { none, external, band };

template<Path path>
std::vector<float> check(const Weights& weights, const RoutingData& r, int blocks,
                         SharedInput sh, int split = 0) {
    constexpr bool dual = path == Path::dual, direct = path != Path::staged;
    const int m = r.M, group = prefill_p16b::w2_accumulator_tiles(m);
    // Exercise a nonzero offset in a wider destination and descriptor wrap 2 -> 0.
    const int first = 20 - group, width = (group + 1) * 256, origin = kH - width;
    const int qa = split / 4, qb = (m - split + 3) / 4, q = dual ? qa : qa + qb;
    const size_t delta = dual ? size_t(qa) * width : 0;
    const size_t elems = size_t(direct ? qa + qb : m) * width;
    const bool inband = sh == SharedInput::band;
    int active = 0;
    for (int i = 0; i < kE; ++i) active += r.expert_ends[i] > r.expert_offs[i];

    DevRouting d;
    d.upload(r);
    Buf<uint8_t> x(size_t(m) * kTopK * kI), xs(x.n / 32);
    activations<<<m * kTopK, 256>>>(x.p, xs.p, d.d_rows, d.d_slot);
    CHECK_CUDA(cudaGetLastError());

    Buf<float> external(size_t(m) * kH), acc(size_t(m) * group * 256), local(elems);
    Buf<float> tx(direct ? 3 * elems : 1);
    Buf<uint32_t> tickets(size_t(m) * group), ctr(1);
    Buf<comm::GpuRingDevState> ring(1);
    comm::GpuRingDevState state{};
    for (int i = 0; i < (dual ? 2 : 1); ++i) {
        auto& desc = state.direct_tx_slot[(2 + i) % comm::kGpuDirectRingSlots];
        desc.self_rank = 1;
        desc.ok = 1;
        desc.tx_base = tx.p + (i ? 3 * delta : 0);
    }
    ring.put(&state);
    external.fill(0x3c);
    const float* shared = sh == SharedInput::external ? external.p : nullptr;
    auto* ds = direct ? ring.p : nullptr;
    const res::Inputs in{x.p, xs.p, d.d_rows, d.d_slot, d.d_offs,
                         path == Path::half_b ? d.d_ends : nullptr, d.d_act, r.tok_sub,
                         weights.w.ptrs.p, weights.scales.p, weights.tables.p};
    const res::Output out{shared, acc.p, tickets.p, local.p, ctr.p, ds, 2, direct ? q : m,
                          split, qa, qb, delta};
    const res::Band band{first, group, width, origin, inband, true};
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<true, false, dual>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    auto run = [&](bool candidate) {
        ctr.fill();
        if (inband) acc.fill(0x3d);
        if (candidate) {
            CHECK_CUDA(res::launch(in, out, band, blocks, nullptr));
        } else {
            rt_prefill_moe_w2_p24a_kernel<true, false, dual><<<blocks, 512, 65536>>>(
                x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act, d.d_tei, d.d_tmo, d.d_nt,
                weights.w.ptrs.p, weights.scales.p, weights.tables.p,
                shared, acc.p, tickets.p, local.p, ctr.p, kH, first, group, width, origin, inband,
                group, ds, 2, out.q_rows, split, qa, qb, in.ends, r.tok_sub, m, -1, 0,
                nullptr, nullptr, nullptr, nullptr, 0, delta);
            CHECK_CUDA(cudaGetLastError());
        }
    };
    tickets.fill();
    auto bench = [&](bool candidate) {
        local.fill(0x57);
        tx.fill(0x57);
        acc.fill(candidate ? 0x7f : 0x23);
        const float ms = time_ms([&] { run(candidate); });
        tickets.compare(std::vector<uint32_t>(tickets.n), "tickets reset");
        return ms;
    };
    const float before = bench(false);
    const auto ref = local.get(), wire = tx.get();
    // A matched no-op must not count as parity. The first 256 columns
    // are untouched, all m real rows must have data in the next tile.
    auto written = [&](const std::vector<float>& values) {
        int count = 0;
        for (size_t i = 0; i + 256 < values.size(); i += width) {
            uint32_t v;
            std::memcpy(&v, values.data() + i + 256, sizeof(v));
            count += v != 0x57575757u;
        }
        return count;
    };
    CHECK_TRUE(written(ref) + written(wire) == m, "reference coverage");
    const float after = bench(true);
    local.compare(ref, "local FP32 and padding");
    tx.compare(wire, "three peer payloads and padding");
    // Clear destinations and repeat with different scratch to detect stale rows.
    local.fill(0x57);
    tx.fill(0x57);
    acc.fill(0xff);
    run(true);
    local.compare(ref, "repeat local");
    tx.compare(wire, "repeat TX");
    tickets.compare(std::vector<uint32_t>(tickets.n), "repeat tickets reset");
    const double mb = double(active) * group * sizeof(res::Shared::w) / 1e6;
    const char* name = dual ? "dual-MR" : path == Path::split_ab ? "split-AB" :
                       path == Path::half_b ? "half-B" : "FP32";
    std::printf("%s M=%d M_e=%.1f N=%d 0 ULP | P24A %.3f ms %.1f GB/s | ResW2 %.3f ms %.1f GB/s | %.3fx\n",
                name, m, double(m * kTopK) / active, group * 256, before, mb / before,
                after, mb / after, before / after);
    d.destroy();
    // The final N256 tile is common to all the tested group widths.
    return std::vector<float>(ref.begin() + width - 256, ref.begin() + width);
}
} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    bool ready = false;
    CHECK_CUDA(res::configure(ready));
    CHECK_TRUE(ready, "requires GB10 sm_121a with opt-in shared memory");
    const int blocks = std::max(1, dev.multiProcessorCount - 2);
    Weights weights;
    std::puts("Effective packed W2 GB/s per routed band (CUDA events, simulated TX buffers)");
    const auto solo = check<Path::staged>(weights, build_routing(1, false, 6), blocks, SharedInput::none);
    for (int m : {4096, 16384}) {
        const auto batch = check<Path::staged>(weights, build_routing(m, false, 6), blocks, SharedInput::none);
        CHECK_TRUE(!std::memcmp(batch.data(), solo.data(), solo.size() * sizeof(float)), "BINV token zero");
    }
    check<Path::staged>(weights, balanced(32, kE), blocks, SharedInput::none);
    check<Path::split_ab>(weights, balanced(64, kE), blocks, SharedInput::band, 2048);
    check<Path::split_ab>(weights, build_routing(4099, false, 9), blocks, SharedInput::external, 2048);
    check<Path::staged>(weights, balanced(96, kE), blocks, SharedInput::external);
    check<Path::half_b>(weights, build_routing(7040, false, 4, 9344), blocks, SharedInput::band);
    check<Path::staged>(weights, balanced(128, kE), blocks, SharedInput::none);
    check<Path::dual>(weights, balanced(256, kE), blocks, SharedInput::external, 9344);
    check<Path::dual>(weights, build_routing(16384, false, 6), blocks, SharedInput::external, 9344);
    check<Path::dual>(weights, balanced(512, kE / 2), blocks, SharedInput::none, 9344);
}

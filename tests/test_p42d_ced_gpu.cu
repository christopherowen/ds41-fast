// make test-p42d-gpu on one GB10. Synthetic weights, no NIC or pack required.
#include "prefill_gpu_fixture.cuh"
#include "shared_w2_reference.cuh"

namespace {
namespace ced = ds41::ced_w2_p24b;

struct Weights {
    Slab routed{kH * kI / 2, 33};
    Buf<uint8_t> shared{kH * kI}, ss{kH * kI / 1024};
    Buf<uint8_t> blob{kE * kH * (kKBlks + 1)};
    Buf<uint32_t> offsets{kE * kH};
    Buf<const uint8_t*> scales{kE};
    Buf<const uint32_t*> tables{kE};

    Weights() {
        std::mt19937 rng(42);
        pattern<<<512, 256>>>(shared.p, shared.n, 72, 0xbf);
        std::vector<uint8_t> raw, data, s(ss.n);
        for (auto& v : s) v = 122 + rng() % 8;
        ss.put(s.data());
        std::vector<uint32_t> offs;
        std::vector<size_t> base;
        build_mixed_s2_modes(kE, raw, data, offs, base, rng);
        CHECK_CUDA(cudaMemcpy(blob.p, data.data(), data.size(), cudaMemcpyHostToDevice));
        offsets.put(offs.data());
        std::vector<const uint8_t*> sp(kE);
        std::vector<const uint32_t*> op(kE);
        for (int e = 0; e < kE; ++e) {
            sp[e] = blob.p + base[e];
            op[e] = offsets.p + e * kH;
        }
        scales.put(sp.data());
        tables.put(op.data());
    }
};

// Check the unrounded shared result before any routed add can mask a low bit.
static __global__ void prefix_only(ced::SharedW2 sh, int c0, int width, float* out, uint32_t* tk) {
    __shared__ ced::PrefixStorage scratch;
    ced::shared_w2_prefix(scratch, sh, blockIdx.y * 64, blockIdx.x, c0, width,
                          out, tk, decode_moe_opt::detail::evict_last_pol());
}

// Same token and slot get identical activations regardless of CSR position or batch size.
static __global__ void activations(const int* tokens, const uint8_t* slots, uint8_t* x, uint8_t* scales) {
    const int p = blockIdx.x;
    const unsigned row = tokens[p] * kTopK + slots[p];
    for (int c = threadIdx.x; c < kI; c += blockDim.x) {
        const unsigned v = (row * kI + c + 17) * 0x7feb352du;
        x[p * kI + c] = (v ^ (v >> 17)) & 0xbf;
        if (c < kKBlks) scales[p * kKBlks + c] = 123 + ((v >> 24) % 6);
    }
}

int compact(RoutingData& h) {
    int active = 0;
    for (int e = 0; e < kE; ++e) {
        if (h.expert_offs[e] == h.expert_ends[e]) continue;
        h.active_exp[active] = e;
        h.expert_offs[active] = h.expert_offs[e];
        h.expert_ends[active++] = h.expert_ends[e];
    }
    std::fill(h.expert_offs.begin() + active, h.expert_offs.end(), h.M * kTopK);
    return active;
}

void reference_shared(ced::SharedW2 sh, float* dst, int c0, int width) {
    dim3 grid((width + 127) / 128, (sh.rows + 63) / 64);
    ds41::runtime::ref_shared_w2_band_kernel<<<grid, 256>>>(
        sh.act, sh.act_scale, sh.weight, sh.weight_scale, dst, sh.rows, width, c0, width);
}

void fill_shared(Buf<uint8_t>& x, Buf<uint8_t>& xs) {
    pattern<<<512, 256>>>(x.p, x.n, 63, 0xbf);
    std::vector<uint8_t> scales(xs.n);
    for (size_t i = 0; i < xs.n; ++i) scales[i] = 122 + (i * 13 + i / 7) % 9;
    xs.put(scales.data());
}

// The old L35/L36 route uses P13C with full-width output before cyclic packing.
std::vector<float> p13c(const Weights& w, const DevRouting& d, int active,
                       const Buf<uint8_t>& x, const Buf<uint8_t>& xs, ced::SharedW2 sh) {
    Buf<float> base(sh.rows * kH), out(base.n);
    Buf<uint32_t> tickets(sh.rows * (kH / 64)), ctr(1);
    Buf<int> count(1);
    count.put(&active);
    ctr.fill(); tickets.fill();
    reference_shared(sh, base.p, 0, kH);
    CHECK_CUDA(decode_moe_opt::launch_decode_w2_fused_combine_p13c(
        x.p, xs.p, d.d_offs, d.d_act, count.p, w.routed.ptrs.p, w.scales.p, w.tables.p,
        d.d_rows, d.d_slot, base.p, out.p, tickets.p, ctr.p, sh.rows, kI, kH, 48, nullptr, 0));
    tickets.compare(std::vector<uint32_t>(tickets.n), "P13C ticket reset");
    return out.get();
}

template<bool Discard>
void check(const Weights& w, int m, int rank, bool skew, int width, const std::vector<float>& solo) {
    auto h = build_routing(m, skew, 42);
    const int active = compact(h);
    DevRouting single, pair, persistent;
    retile(single, h, ced::task_rows(m, false, false));
    retile(pair, h, ced::task_rows(m, true, false));
    retile(persistent, h, ced::task_rows(m, true, true));
    int tasks = 0;
    CHECK_CUDA(cudaMemcpy(&tasks, persistent.d_nt, sizeof(tasks), cudaMemcpyDeviceToHost));
    CHECK_TRUE(tasks == active && active > 0, "one persistent task per active expert and N panel");
    const int trim = 4112 - m, rows = (m + 3) / 4;
    const size_t q = size_t(rows) * width;
    Buf<uint8_t> x(m * kTopK * kI), xs(x.n / 32), sx(m * kI), ss(sx.n / 32);
    activations<<<m * kTopK, 128>>>(pair.d_rows, pair.d_slot, x.p, xs.p);
    fill_shared(sx, ss);
    const ced::SharedW2 sh{sx.p, ss.p, w.shared.p, w.ss.p, m};
    const bool tail = m == 382 || m == 509;
    const auto full = tail ? p13c(w, pair, active, x, xs, sh) : std::vector<float>{};
    Buf<float> acc(size_t(m) * width), local(q), wire(3 * q);
    Buf<uint32_t> tickets(acc.n / 64), ctr(1);
    Buf<comm::GpuRingDevState> ring(1);
    comm::GpuRingDevState state{};
    tickets.fill();
    float base_ms = 0, fused_ms = 0, persist_ms = 0, combined_ms = 0;
    for (int c0 = 0; c0 < kH; c0 += width) {
        const int band = c0 / width;
        auto& slot = state.direct_tx_slot[band % comm::kGpuDirectRingSlots];
        slot.tx_base = wire.p;
        slot.self_rank = rank;
        slot.ok = 1;
        ring.put(&state);
        reference_shared(sh, acc.p, c0, width);
        const auto initial = acc.get();
        acc.fill(0xff);
        prefix_only<<<dim3(width / 64, (m + 63) / 64), 128>>>(sh, c0, width, acc.p, tickets.p);
        CHECK_CUDA(cudaGetLastError());
        acc.compare(initial, "shared prefix FP32");
        tickets.compare(std::vector<uint32_t>(tickets.n, 1), "prefix publication");
        tickets.fill();

        auto bench = [&](auto fused, auto paired, bool persist) {
            constexpr bool F = decltype(fused)::value, P = decltype(paired)::value;
            const auto& d = persist ? persistent : P ? pair : single;
            local.fill(); wire.fill(); acc.fill(0xff);
            const float ms = time_ms([&] {
                ctr.fill();
                if constexpr (!F) reference_shared(sh, acc.p, c0, width);
                ced::rt_ced_w2_direct_mr_p24b_kernel<576, 2, 2, Discard, P, F>
                    <<<band ? 138 : 144, 128>>>(x.p, xs.p, d.d_rows, d.d_slot, d.d_offs, d.d_act,
                        d.d_tei, d.d_tmo, d.d_nt, w.routed.ptrs.p, w.scales.p, w.tables.p,
                        nullptr, acc.p, tickets.p, local.p, ctr.p, kH, c0, width, true,
                        ring.p, band, rows, trim, persist, sh);
            });
            tickets.compare(std::vector<uint32_t>(tickets.n), "routed ticket reset");
            return ms;
        };
        base_ms += bench(std::false_type{}, std::true_type{}, false);
        const auto loc = local.get(), tx = wire.get();
        for (int t = 0; t < (tail ? m : 1); ++t) {
            const int peer = (rank ^ ((trim + t) & 3)) - 1;
            const float* dst = peer < 0 ? loc.data() : tx.data() + peer * q;
            dst += (t / 4) * width;
            if (tail) CHECK_TRUE(!std::memcmp(dst, full.data() + t * kH + c0, width * sizeof(float)),
                                 "P13C vs P24B L35/L36");
            if (!t) CHECK_TRUE(!std::memcmp(dst, solo.data() + c0, width * sizeof(float)), "M=1 vs batch");
        }
        auto compare = [&](auto fused, auto paired, bool persist) {
            const float ms = bench(fused, paired, persist);
            local.compare(loc, "local FP32 and padding");
            wire.compare(tx, "three peer FP32 payloads and padding");
            return ms;
        };
        fused_ms += compare(std::true_type{}, std::true_type{}, false);
        persist_ms += compare(std::false_type{}, std::true_type{}, true);
        combined_ms += compare(std::true_type{}, std::true_type{}, true);
        if (tail) compare(std::true_type{}, std::false_type{}, false);
        if (m == 382 && band == 1) {
            // A prior RX can fail after a valid TX reservation. The producer
            // still writes the reserved buffer, but it must never be published.
            const auto idx = comm::ring_slot_index(1);
            slot.target_seq = 1;
            slot.slot_idx = idx;
            Buf<comm::GpuDirectRingControl> ctrl(1);
            cudaStream_t rx;
            cudaEvent_t done;
            CHECK_CUDA(cudaStreamCreateWithFlags(&rx, cudaStreamNonBlocking));
            CHECK_CUDA(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            for (bool fail : {false, true}) {
                ring.put(&state);
                ctrl.fill();
                if (fail) {
                    CHECK_CUDA(cudaEventRecord(done));
                    CHECK_CUDA(cudaStreamWaitEvent(rx, done, 0));
                    CHECK_CUDA(cudaMemsetAsync(&ring.p->fault_cached, 1, sizeof(state.fault_cached), rx));
                    CHECK_CUDA(cudaEventRecord(done, rx));
                    CHECK_CUDA(cudaStreamWaitEvent(nullptr, done, 0));
                }
                compare(std::true_type{}, std::true_type{}, false);
                comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(ctrl.p,
                    comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, q, sizeof(float), 0, ring.p, band);
                CHECK_CUDA(cudaGetLastError());
                const auto device = ring.get();
                const auto control = ctrl.get();
                const uint64_t expected = fail ? 0 : 1;
                CHECK_TRUE((device[0].fault_cached != 0) == fail && !control[0].fault &&
                           device[0].gpu_seq_counter == expected &&
                           control[0].gpu_seq_counter == expected &&
                           control[0].slots[idx].gpu_ready_seq == expected, "TX publication");
            }
            CHECK_CUDA(cudaEventDestroy(done));
            CHECK_CUDA(cudaStreamDestroy(rx));
            slot.ok = 0;
            ring.put(&state);
            bench(std::true_type{}, std::true_type{}, false);
            wire.compare(std::vector<float>(wire.n), "invalid reservation");
        }
    }
    std::printf("M=%d rank=%d skew=%d discard=%d width=%d 0 ULP, ms/5120 cols "
                "separate+pair %.3f fused %.3f persistent %.3f both %.3f speedup %.3fx\n",
                m, rank, int(skew), int(Discard), width, base_ms, fused_ms, persist_ms,
                combined_ms, base_ms / combined_ms);
    single.destroy();
    pair.destroy();
    persistent.destroy();
}
} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    CHECK_TRUE(dev.major == 12 && dev.minor == 1, "requires sm_121a");
    Weights weights;
    for (bool skew : {false, true}) {
        auto h = build_routing(1, skew, 42);
        const int active = compact(h);
        DevRouting d;
        retile(d, h, 32);
        Buf<uint8_t> x(kTopK * kI), xs(x.n / 32), sx(kI), ss(kKBlks);
        activations<<<kTopK, 128>>>(d.d_rows, d.d_slot, x.p, xs.p);
        fill_shared(sx, ss);
        auto solo = p13c(weights, d, active, x, xs, {sx.p, ss.p, weights.shared.p, weights.ss.p, 1});
        d.destroy();
        int rank = 0;
        for (int m : {320, 321, 382, 509, 576, 577, 636, 1024, 1025, 1779, 2414, 2560, 4096})
            check<true>(weights, m, rank++ & 3, skew, 1024, solo);
        check<false>(weights, 382, 0, skew, 512, solo);
        check<false>(weights, 509, 1, skew, 256, solo);
    }
}

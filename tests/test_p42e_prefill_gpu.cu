// GB10 parity and CUDA-event timings for the production launchers.
#include "prefill_gpu_fixture.cuh"

namespace ds41::runtime {
#include "ds41_prefill_csr_scan_ab.cuh"
}

namespace {

static __global__ void fill_bf16(__nv_bfloat16* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned x = (i * 2387u) ^ (i * 31337u >> 8);
        dst[i] = __float2bfloat16_rn(float(int(x % 491) - 245) / 512.f);
    }
}

void attention(int m, int origin, int first = 0) {
    constexpr int pool_rows = 65536;
    const int rows = first + m;
    Buf<__nv_bfloat16> q(m * cq::kCqsp64OFlatAllDim), out(q.n), scratch(rows * kHeadDim);
    Buf<__nv_bfloat16> ring(2 * 3 * kSwaWindow * kHeadDim);
    Buf<uint8_t> mx(rows * cq::kKvWinMxfp8RowBytes), pool(pool_rows * kKvEntryBytes);
    Buf<uint8_t> fp(q.n), sc(q.n / 32);
    Buf<int> pos(m), slot(m), phys(m * kIndexTopK), n(m), prev(m * kSwaWindow);
    Buf<float> sinks(kNumHeads), freq(32);
    fill_bf16<<<512, 256>>>(q.p, int(q.n));
    fill_bf16<<<256, 256>>>(ring.p, int(ring.n));
    scratch.fill(0xff);

    std::mt19937 rng(42);
    std::vector<int> positions(m), slots(m, 1), top(phys.n), counts(m), table(prev.n, -1);
    std::vector<uint8_t> kv(mx.n), comp(pool.n);
    std::vector<float> f(32), sink(kNumHeads);
    for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
    for (int i = 0; i < kNumHeads; ++i) sink[i] = (i - 32) / 16.f;
    for (int i = 0; i < m; ++i) {
        const int p = positions[i] = origin + first + i;
        const int start = std::max(0, p + 1 - kSwaWindow);
        for (int k = start; k <= p; ++k)
            if (k >= origin) table[i * kSwaWindow + k - start] = k - origin;
        // Include sparse holes and nonempty garbage past tk, so both masks matter.
        constexpr int edges[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 65, 511};
        counts[i] = std::min(start, i < int(sizeof(edges) / sizeof(int)) ? edges[i] : kIndexTopK);
        for (int k = 0; k < kIndexTopK; ++k)
            top[i * kIndexTopK + k] = (i + k) % 97 == 0 ? -1 : int(rng() % pool_rows);
    }
    for (size_t i = 0; i < kv.size(); ++i)
        kv[i] = i % cq::kKvWinMxfp8RowBytes < 512 ? rng() & 0xbf : 124 + rng() % 5;
    for (size_t i = 0; i < comp.size(); ++i)
        comp[i] = i % kKvEntryBytes < 256 ? rng() & 255 : 32 + rng() % 16;
    mx.put(kv.data()); pool.put(comp.data()); pos.put(positions.data()); n.put(counts.data());
    phys.put(top.data()); freq.put(f.data()); slot.put(slots.data()); sinks.put(sink.data());
    prev.put(table.data());

    const auto plan = cq::select_cqsp64_qtiled_plan(cq::env_prefill_cqsp64_qtiled_mode(),
        m, true, true, true, origin, false, true, cq::env_cqsp64_all_chunks());
    CHECK_TRUE(plan == cq::Cqsp64QtiledPlan::HalfRegQQ4Csa2, "expected Q4 dispatch");
    auto run = [&](bool baseline, bool reuse, bool bf, bool explicit_prev = false) {
        if (reuse) cq::prepare_swa_bf16(mx.p, scratch.p, first, m, nullptr);
        CHECK_CUDA(cq::launch_prefill_csa2_flash_attn_cqsp64(
            q.p, mx.p, nullptr, ring.p, explicit_prev ? prev.p : nullptr, pool.p,
            nullptr, nullptr, n.p, slot.p, pos.p, sinks.p, pack::DTYPE_F32, freq.p,
            bf ? out.p : nullptr, fp.p, sc.p, 1.f / std::sqrt(float(kHeadDim)),
            m, 2, 3, 0, 2, pool_rows / 64, nullptr, 0, explicit_prev ? -1 : origin,
            phys.p, baseline ? 0 : -999, reuse ? scratch.p : nullptr));
    };
    for (bool bf : {true, false}) {
        out.fill(0x55); fp.fill(0x55); sc.fill(0x55);
        run(true, false, bf, true);
        const auto ref = bf ? out.get() : std::vector<__nv_bfloat16>{};
        const auto bytes = fp.get(), scales = sc.get();
        for (bool reuse : {false, true}) {
            out.fill(0xaa); fp.fill(0xaa); sc.fill(0xaa);
            run(false, reuse, bf);
            if (bf) out.compare(ref, "CQSP64 BF16");
            fp.compare(bytes, "CQSP64 FP8");
            sc.compare(scales, "CQSP64 UE8M0");
        }
    }
    const float base = time_ms([&]{ run(true, false, false); });
    const float direct = time_ms([&]{ run(false, false, false); });
    const float cached = time_ms([&]{ run(false, true, false); });
    std::printf("CQSP64 M_sp=%d p0=%d first=%d baseline %.3f ms Q4 %.3f ms "
                "Q4 BF16 incl prep %.3f ms, 0 ULP\n", m, origin, first, base, direct, cached);
}

void grouped(int m, bool skew, bool sized, bool prime) {
    const auto h = build_routing(m, skew, 42);
    DevRouting d;
    d.upload(h);
    Slab w1(kI * kH / 2, 13), w3(kI * kH / 2, 57), s1(kI * kH / 32, -122), s3(kI * kH / 32, -123);
    uint8_t tm1[128], tm3[128];
    stack_map(tm1, w1.data.p);
    stack_map(tm3, w3.data.p);
    const int pairs = m * kTopK;
    const int cap = p37b::queue_capacity(w::compute_max_work_items(m, kI), 3);
    Buf<w::P24dWorkItem> items(cap);
    Buf<int> active(1), jobs(1);
    active.put(&kE);
    Buf<float> rw(pairs);
    std::vector<float> r(pairs);
    for (int i = 0; i < pairs; ++i) r[i] = (1 + i % 53) / 64.f;
    rw.put(r.data());
    Buf<uint8_t> x(m * kH), xs(m * kH / 32), out(pairs * kI), sc(pairs * kI / 32);
    pattern<<<512, 256>>>(x.p, x.n, 81, 0xbf);
    xs.fill(124);
    const int split = prime ? 9344 : m / 2;
    constexpr int stride = 5376;
    Buf<uint8_t> ag(prime ? m * stride : 1);
    if (prime) {
        CHECK_CUDA(cudaMemcpy2D(ag.p, stride, x.p, kH, kH, m, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy2D(ag.p + kH, stride, xs.p, kH/32, kH/32, m, cudaMemcpyDeviceToDevice));
    }
    auto launch = [&] {
        w::launch_prefill_moe_w1w3_p24d(prime ? ag.p : x.p, prime ? ag.p + kH : xs.p,
            d.d_rows, rw.p, d.d_offs, d.d_act, active.p, items.p, jobs.p, cap, m,
            nullptr, s1.ptrs.p, nullptr, nullptr, s3.ptrs.p, nullptr, tm1, tm3, true,
            out.p, sc.p, kH, kI, nullptr, prime ? ag.p + split * stride : nullptr,
            split, prime ? stride : 0, -1, prime, sized, -1, prime);
    };
    auto measure = [&](int group, int& count) {
        setenv("DS41_W1W3_P24D_GRP", group == 3 ? "3" : "1", 1);
        // The hybrid encoder hands the launcher a ready queue from its A/B
        // scan. Its row order is already expert-major with A before B.
        if (prime) {
            std::vector<int> a(runtime::kP16aCsrBlocks * kE), b(a.size());
            for (int e = 0; e < kE; ++e) {
                for (int j = h.expert_offs[e]; j < h.expert_offs[e+1]; ++j)
                    ++(h.expert_rows[j] < split ? a : b)[e];
            }
            Buf<int> ca(a.size()), cb(b.size()), mid(kE + 1);
            ca.put(a.data()); cb.put(b.data());
            const w::CsrWork96 work{items.p, jobs.p, 3, cap, false, sized, -1, w::env_w1w3_p24d_grp()};
            runtime::rt_moe_pack_csr_scan_ab_kernel<false><<<1, kE>>>(
                ca.p, cb.p, d.d_act, d.d_offs, mid.p, active.p, 0, 0,
                nullptr, nullptr, nullptr, nullptr, work);
            CHECK_CUDA(cudaGetLastError());
        }
        const float ms = time_ms(launch);
        count = jobs.get()[0];
        int expected = 0;
        for (int e = 0; e < kE; ++e) {
            int rows = h.expert_offs[e+1] - h.expert_offs[e];
            if (sized && rows % 96 <= 64) rows -= rows % 96;
            expected += 3 * ((rows + 96 * group - 1) / (96 * group));
        }
        CHECK_TRUE(count == expected, "wrong M96 queue length");
        return ms;
    };
    int single = 0, bounded = 0;
    out.fill(0x55); sc.fill(0x55);
    const float ref = measure(1, single);
    const auto bytes = out.get(), scales = sc.get();
    out.fill(0xaa); sc.fill(0xaa);
    const float fast = measure(3, bounded);
    CHECK_TRUE(bounded < single, "expected multi-tile work");
    out.compare(bytes, "P24D W1W3 FP8");
    sc.compare(scales, "P24D W1W3 UE8M0");
    std::printf("P24D M=%d skew=%d sized=%d prime=%d %s GRP=1 %.3f ms (%d M96 CTAs) "
                "GRP=3 %.3f ms (%d M96 CTAs), 0 ULP\n", m, skew, sized, prime,
                prime ? "prebuilt" : "incl build", ref, single, fast, bounded);
    d.destroy();
}
} // namespace

int main() {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 1);
    setenv("DS41_PREFILL_CQSP64_QTILED", "1", 1);
    setenv("DS41_PREFILL_CQSP64_ALL_CHUNKS", "1", 1);
    // grouped() checks the P24D M96 queue formula. Keep the GRP=1
    // reference on that builder even when P43A is enabled by default.
    setenv("DS41_PP_W1W3_P43A", "0", 1);
    setenv("DS41_CQSP64_SWA_BF16_REUSE", "1", 1);
    unsetenv("DS41_P24D_MTILE_REUSE");
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    CHECK_TRUE(dev.major == 12 && dev.minor == 1, "requires sm_121a");
    CHECK_TRUE(cq::env_cqsp64_swa_bf16_reuse(), "expected BF16 reuse");
    w::init_prefill_w1w3_p24d_kernel_attributes();
    for (int m : {256, 512, 1760, 2048}) attention(m, 114691);
    attention(257, 5);
    attention(512, 0);
    attention(1760, 8192, 1760);
    grouped(4096, true, true, false);
    grouped(16384, false, false, false);
    grouped(16384, true, false, true);
}

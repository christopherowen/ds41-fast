// ============================================================================
// tests/test_p18d_cqsp64_tma_gpu.cu — Pass 18D GB10 sm_121a Silicon Verification
//   1. Query-Tiled HalfRegQ 2-Stage CQSP-64 FlashAttention (0-ULP Bit-Exact!):
//        - Verifies 0 byte diffs on O_fp8_out, O_sc_out, and O_sp (BF16) vs V0
//        - Covers M_full = 4096, 8192, 16384 (M_sp = 1024, 2048, 4096) across:
//            * SWA-Only (L0/L1, ratio=0)
//            * Chunk 0 (ctx=0, inline_win_p0=0, mixed SWA+CSA2)
//            * Chunk 7 (ctx=112K, inline_win_p0=114688, full SWA-128+CSA2-512)
//        - Covers edge cases: non-multiple-of-4 M_sp=1027, WRITE_O_BF16=true,
//          freqs32=nullptr, DTYPE_BF16 sink, win_ring wrap, invalid -1 CSA2 keys
//   2. TMA 2D Fused `wq_a + wkv` Dual-Output BF16 GEMM (0 bit diffs!):
//        - Verifies 0 bit diffs vs baseline Pass 13D cp.async across
//          M = 1024, 2048, 4096, 16384 + odd tail M = 2051 (N_qa=1280, N_kv=512, K=5120)
//   3. All timings use cold-L2 64 MiB flush between runs!
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(call) do {                                            \
    cudaError_t _e = (call);                                             \
    if (_e != cudaSuccess) {                                             \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(_e));                                 \
        std::exit(1);                                                    \
    }                                                                    \
} while (0)

__global__ void p18d_l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) buf[i] = make_uint4(salt, salt + 1u, salt + 2u, salt + 3u);
}

__global__ void p18d_fill_u8_kernel(uint8_t* dst, size_t n, uint32_t seed, uint8_t lo, uint8_t hi) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 2654435761u + seed * 1013904223u);
    dst[i] = static_cast<uint8_t>(lo + ((x >> 16) % (hi - lo + 1u)));
}

__global__ void p18d_fill_bf16_kernel(__nv_bfloat16* dst, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 2654435761u + seed * 1013904223u);
    float v = (static_cast<float>(static_cast<int>(x & 1023u) - 512) / 512.0f) * 0.25f;
    dst[i] = __float2bfloat16(v);
}

__global__ void p18d_count_u8_diffs_kernel(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* diffs) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long loc = 0;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(diffs, loc);
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4 = 0;
    uint32_t salt = 1;
    explicit L2Flusher(size_t bytes = 64ull * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CHECK_CUDA(cudaMalloc(&d_buf, bytes));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t s) {
        ++salt;
        p18d_l2_flush_kernel<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, s>>>(d_buf, n_u4, salt);
    }
};

template <typename Fn>
double bench_cold_l2(L2Flusher& fl, cudaStream_t s, Fn&& fn, int warmup = 2, int iters = 6) {
    for (int i = 0; i < warmup; ++i) { fl.flush(s); fn(); }
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    double tot = 0.0;
    for (int i = 0; i < iters; ++i) {
        fl.flush(s);
        CHECK_CUDA(cudaEventRecord(e0, s));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, s));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        tot += ms;
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return tot / iters;
}

unsigned long long count_diffs(const void* a, const void* b, size_t nbytes, cudaStream_t s) {
    unsigned long long* d_cnt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned long long), s));
    p18d_count_u8_diffs_kernel<<<256, 256, 0, s>>>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), nbytes, d_cnt);
    unsigned long long h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK_CUDA(cudaFree(d_cnt));
    return h_cnt;
}

static void verify_and_bench_cqsp64(L2Flusher& fl, cudaStream_t stream) {
    using namespace ds41::prefill_cqsp64;
    CHECK_CUDA(init_cqsp64_kernel_attributes());

    constexpr int M_full = 16384;
    constexpr int M_sp = 4096;
    constexpr int kNumLayers = 20;
    constexpr int total_pages = 1792; // 114,688 rows (ctx=112K)
    constexpr int max_pages = 2048;
    const float softmax_scale = 1.0f / std::sqrt(512.0f);

    __nv_bfloat16 *d_Q = nullptr, *d_win_ring = nullptr, *d_Obf_ref = nullptr, *d_Obf_opt = nullptr, *d_sink_bf16 = nullptr;
    uint8_t *d_kv_mxfp8 = nullptr, *d_comp_fp4 = nullptr;
    uint8_t *d_Of_ref = nullptr, *d_Os_ref = nullptr, *d_Of_opt = nullptr, *d_Os_opt = nullptr;
    int32_t *d_pt = nullptr, *d_topk = nullptr, *d_phys = nullptr, *d_tkn = nullptr, *d_slots = nullptr, *d_pos = nullptr;
    float *d_sink = nullptr, *d_freqs = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q,        size_t(M_sp) * 32768 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_mxfp8, size_t(M_full) * kKvWinMxfp8RowBytes));
    CHECK_CUDA(cudaMalloc(&d_win_ring, size_t(kNumLayers) * 128 * 512 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_comp_fp4, size_t(total_pages) * 64 * ds41::kKvEntryBytes));
    CHECK_CUDA(cudaMalloc(&d_pt,       size_t(ds41::kNumKvSources) * max_pages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk,     size_t(M_sp) * 512 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phys,     size_t(M_sp) * 512 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tkn,      size_t(M_sp) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots,    size_t(M_sp) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos,      size_t(M_sp) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sink,     64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sink_bf16, 64 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_freqs,    32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Of_ref,   size_t(M_sp) * 32768));
    CHECK_CUDA(cudaMalloc(&d_Os_ref,   size_t(M_sp) * 1024));
    CHECK_CUDA(cudaMalloc(&d_Of_opt,   size_t(M_sp) * 32768));
    CHECK_CUDA(cudaMalloc(&d_Os_opt,   size_t(M_sp) * 1024));
    CHECK_CUDA(cudaMalloc(&d_Obf_ref,  size_t(M_sp) * 32768 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Obf_opt,  size_t(M_sp) * 32768 * sizeof(__nv_bfloat16)));

    p18d_fill_bf16_kernel<<<(size_t(M_sp) * 32768 + 255) / 256, 256, 0, stream>>>(d_Q, size_t(M_sp) * 32768, 11);
    p18d_fill_u8_kernel<<<(size_t(M_full) * 528 + 255) / 256, 256, 0, stream>>>(d_kv_mxfp8, size_t(M_full) * 528, 22, 1, 110);
    p18d_fill_bf16_kernel<<<(size_t(kNumLayers) * 128 * 512 + 255) / 256, 256, 0, stream>>>(d_win_ring, size_t(kNumLayers) * 128 * 512, 33);
    p18d_fill_u8_kernel<<<(size_t(total_pages) * 64 * 288 + 255) / 256, 256, 0, stream>>>(d_comp_fp4, size_t(total_pages) * 64 * 288, 44, 1, 110);

    std::vector<int32_t> h_pt(ds41::kNumKvSources * max_pages, 0);
    for (int i = 0; i < max_pages; ++i) h_pt[i] = i;
    std::vector<int32_t> h_slots(M_sp, 0), h_pos(M_sp), h_tkn(M_sp), h_phys(size_t(M_sp) * 512);
    std::vector<float> h_sink(64, -0.25f), h_freqs(32);
    std::vector<__nv_bfloat16> h_sink_bf16(64);
    for (int i = 0; i < 64; ++i) h_sink_bf16[i] = __float2bfloat16(-0.25f + 0.01f * i);
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / 64.0f);

    CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_slots, h_slots.data(), M_sp * 4, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_sink, h_sink.data(), 64 * 4, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_sink_bf16, h_sink_bf16.data(), 64 * 2, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice, stream));

    printf("\n=== Pass 18D CQSP-64 FlashAttention Cold-L2 Verification & Benchmark ===\n");
    std::mt19937 rng(42);
    for (int sc = 0; sc < 3; ++sc) {
        const char* sc_name = (sc == 0) ? "SWA-Only (L0/L1)" : (sc == 1) ? "Chunk 0 (ctx=0)" : "Chunk 7 (ctx=112K)";
        const int inline_p0 = (sc == 1) ? 0 : 114688;
        const int ratio = (sc == 0) ? 0 : 1;
        const int src_idx = (sc == 0) ? -1 : 0;
        const int layer_id = (sc == 0) ? 0 : 2;
        for (int m = 0; m < M_sp; ++m) {
            if (sc == 1) {
                h_pos[m] = m;
                const int avail = std::max(0, m - 127);
                const int tk = std::min(512, avail);
                h_tkn[m] = tk;
                for (int k = 0; k < tk; ++k) h_phys[size_t(m) * 512 + k] = static_cast<int32_t>(rng() % std::max(1, avail));
                for (int k = tk; k < 512; ++k) h_phys[size_t(m) * 512 + k] = -1;
            } else {
                h_pos[m] = 114688 + m;
                h_tkn[m] = (sc == 0) ? 0 : 512;
                for (int k = 0; k < 512; ++k) {
                    h_phys[size_t(m) * 512 + k] = (k == 511 && (m & 7) == 0)
                        ? -1 : static_cast<int32_t>(rng() % (total_pages * 64));
                }
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos.data(), M_sp * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tkn, h_tkn.data(), M_sp * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_phys, h_phys.data(), h_phys.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        printf("\n  [%s]\n", sc_name);
        for (int msp : {1024, 2048, 4096}) {
            auto run_mode = [&](int mode, uint8_t* of, uint8_t* os, __nv_bfloat16* obf = nullptr) {
                CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
                    d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr, ratio ? d_comp_fp4 : nullptr,
                    d_pt, d_topk, d_tkn, d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                    obf, of, os, softmax_scale, msp, layer_id, kNumLayers, src_idx, ratio,
                    max_pages, stream, 0, inline_p0, ratio ? d_phys : nullptr, mode));
            };

            run_mode(0, d_Of_ref, d_Os_ref);
            run_mode(1, d_Of_opt, d_Os_opt);
            unsigned long long d1 = count_diffs(d_Of_ref, d_Of_opt, size_t(msp) * 32768, stream)
                                  + count_diffs(d_Os_ref, d_Os_opt, size_t(msp) * 1024, stream);
            run_mode(2, d_Of_opt, d_Os_opt);
            unsigned long long d2 = count_diffs(d_Of_ref, d_Of_opt, size_t(msp) * 32768, stream)
                                  + count_diffs(d_Os_ref, d_Os_opt, size_t(msp) * 1024, stream);
            if (d1 != 0 || d2 != 0) {
                fprintf(stderr, "FAIL: 0-ULP mismatch at %s M_sp=%d (mode1=%llu mode2=%llu)\n", sc_name, msp, d1, d2);
                std::exit(1);
            }
            double ms0 = bench_cold_l2(fl, stream, [&]() { run_mode(0, d_Of_ref, d_Os_ref); });
            double ms1 = bench_cold_l2(fl, stream, [&]() { run_mode(1, d_Of_opt, d_Os_opt); });
            printf("    M_full=%5d (M_sp=%4d) | V0: %6.3f ms | P18D(mode=1): %6.3f ms (%+6.3f ms, %.2fx) | d_m1=0 d_m2=0 [PASS]\n",
                   msp * 4, msp, ms0, ms1, ms1 - ms0, ms0 / ms1);
        }
    }

    // Edge cases: non-multiple-of-4 M_sp=1027, WRITE_O_BF16=true, freqs32=nullptr, DTYPE_BF16 sink
    printf("\n  [Edge Cases: M_sp=1027 tail + WRITE_O_BF16 + freqs32=nullptr + BF16 sink]\n");
    {
        constexpr int msp_odd = 1027;
        for (int sc = 0; sc < 2; ++sc) {
            const int ratio = (sc == 0) ? 0 : 1;
            const int src_idx = (sc == 0) ? -1 : 0;
            const int layer_id = (sc == 0) ? 0 : 2;
            const int mode_test = (sc == 0) ? 1 : 2;
            CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
                d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr, ratio ? d_comp_fp4 : nullptr,
                d_pt, d_topk, d_tkn, d_slots, d_pos, d_sink_bf16, ds41::pack::DTYPE_BF16, nullptr,
                d_Obf_ref, d_Of_ref, d_Os_ref, softmax_scale, msp_odd, layer_id, kNumLayers, src_idx, ratio,
                max_pages, stream, 0, 114688, ratio ? d_phys : nullptr, 0));
            CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
                d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr, ratio ? d_comp_fp4 : nullptr,
                d_pt, d_topk, d_tkn, d_slots, d_pos, d_sink_bf16, ds41::pack::DTYPE_BF16, nullptr,
                d_Obf_opt, d_Of_opt, d_Os_opt, softmax_scale, msp_odd, layer_id, kNumLayers, src_idx, ratio,
                max_pages, stream, 0, 114688, ratio ? d_phys : nullptr, mode_test));
            unsigned long long df = count_diffs(d_Of_ref, d_Of_opt, size_t(msp_odd) * 32768, stream);
            unsigned long long ds = count_diffs(d_Os_ref, d_Os_opt, size_t(msp_odd) * 1024, stream);
            unsigned long long db = count_diffs(d_Obf_ref, d_Obf_opt, size_t(msp_odd) * 32768 * 2, stream);
            if (df != 0 || ds != 0 || db != 0) {
                fprintf(stderr, "FAIL: edge-case sc=%d diffs: fp8=%llu sc=%llu bf16=%llu\n", sc, df, ds, db);
                std::exit(1);
            }
            printf("    edge sc=%d (M_sp=%d, mode=%d, WRITE_O_BF16=1, freqs=null, BF16 sink): fp8=0 sc=0 bf16=0 [PASS]\n",
                   sc, msp_odd, mode_test);
        }
    }

    cudaFree(d_Q); cudaFree(d_kv_mxfp8); cudaFree(d_win_ring); cudaFree(d_comp_fp4);
    cudaFree(d_pt); cudaFree(d_topk); cudaFree(d_phys); cudaFree(d_tkn); cudaFree(d_slots); cudaFree(d_pos);
    cudaFree(d_sink); cudaFree(d_sink_bf16); cudaFree(d_freqs);
    cudaFree(d_Of_ref); cudaFree(d_Os_ref); cudaFree(d_Of_opt); cudaFree(d_Os_opt);
    cudaFree(d_Obf_ref); cudaFree(d_Obf_opt);
}

static void verify_and_bench_wq_a_wkv_tma(L2Flusher& fl, cudaStream_t stream) {
    ds41::prefill_tma::init_prefill_tma_kernel_attributes();
    constexpr int N_qa = 1280, N_kv = 512, K = 5120, M_max = 16384;
    uint8_t *d_A = nullptr, *d_As = nullptr, *d_Wqa = nullptr, *d_Wqas = nullptr, *d_Wkv = nullptr, *d_Wkvs = nullptr;
    __nv_bfloat16 *d_Cqa_ref = nullptr, *d_Ckv_ref = nullptr, *d_Cqa_tma = nullptr, *d_Ckv_tma = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A,       size_t(M_max) * K));
    CHECK_CUDA(cudaMalloc(&d_As,      size_t(M_max) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_Wqa,     size_t(N_qa) * K));
    CHECK_CUDA(cudaMalloc(&d_Wqas,    size_t(N_qa / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_Wkv,     size_t(N_kv) * K));
    CHECK_CUDA(cudaMalloc(&d_Wkvs,    size_t(N_kv / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_Cqa_ref, size_t(M_max) * N_qa * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ckv_ref, size_t(M_max) * N_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Cqa_tma, size_t(M_max) * N_qa * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ckv_tma, size_t(M_max) * N_kv * sizeof(__nv_bfloat16)));

    p18d_fill_u8_kernel<<<(size_t(M_max) * K + 255) / 256, 256, 0, stream>>>(d_A, size_t(M_max) * K, 101, 1, 110);
    p18d_fill_u8_kernel<<<(size_t(M_max) * (K / 32) + 255) / 256, 256, 0, stream>>>(d_As, size_t(M_max) * (K / 32), 102, 120, 130);
    p18d_fill_u8_kernel<<<(size_t(N_qa) * K + 255) / 256, 256, 0, stream>>>(d_Wqa, size_t(N_qa) * K, 103, 1, 110);
    p18d_fill_u8_kernel<<<(size_t(N_qa / 32) * (K / 32) + 255) / 256, 256, 0, stream>>>(d_Wqas, size_t(N_qa / 32) * (K / 32), 104, 120, 130);
    p18d_fill_u8_kernel<<<(size_t(N_kv) * K + 255) / 256, 256, 0, stream>>>(d_Wkv, size_t(N_kv) * K, 105, 1, 110);
    p18d_fill_u8_kernel<<<(size_t(N_kv / 32) * (K / 32) + 255) / 256, 256, 0, stream>>>(d_Wkvs, size_t(N_kv / 32) * (K / 32), 106, 120, 130);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    printf("\n=== Pass 18D TMA 2D Fused wq_a+wkv (1280+512 x 5120) Cold-L2 Verification & Benchmark ===\n");
    for (int M : {1024, 2048, 2051, 4096, 16384}) {
        auto run_base = [&]() {
            CHECK_CUDA(ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                d_A, d_As, d_Wqa, d_Wqas, d_Cqa_ref, N_qa, d_Wkv, d_Wkvs, d_Ckv_ref, N_kv, M, K, stream, false));
        };
        auto run_tma = [&]() {
            CHECK_CUDA(ds41::prefill_attn_opt::launch_prefill_wq_a_wkv_fused(
                d_A, d_As, d_Wqa, d_Wqas, d_Cqa_tma, N_qa, d_Wkv, d_Wkvs, d_Ckv_tma, N_kv, M, K, stream, true));
        };
        run_base();
        run_tma();
        unsigned long long dqa = count_diffs(d_Cqa_ref, d_Cqa_tma, size_t(M) * N_qa * 2, stream);
        unsigned long long dkv = count_diffs(d_Ckv_ref, d_Ckv_tma, size_t(M) * N_kv * 2, stream);
        if (dqa != 0 || dkv != 0) {
            fprintf(stderr, "FAIL: wq_a+wkv TMA mismatch at M=%d (dqa=%llu dkv=%llu)\n", M, dqa, dkv);
            std::exit(1);
        }
        double flops_gf = 2.0 * double(M) * double(N_qa + N_kv) * double(K) / 1e9;
        double ms_base = bench_cold_l2(fl, stream, run_base);
        double ms_tma  = bench_cold_l2(fl, stream, run_tma);
        printf("  M=%5d | Base(p13d): %6.3f ms (%5.1f TF) | TMA: %6.3f ms (%5.1f TF) | delta=%+6.3f ms/L (%.2fx) | d=0 [PASS]\n",
               M, ms_base, flops_gf / ms_base, ms_tma, flops_gf / ms_tma, ms_tma - ms_base, ms_base / ms_tma);
    }

    cudaFree(d_A); cudaFree(d_As); cudaFree(d_Wqa); cudaFree(d_Wqas); cudaFree(d_Wkv); cudaFree(d_Wkvs);
    cudaFree(d_Cqa_ref); cudaFree(d_Ckv_ref); cudaFree(d_Cqa_tma); cudaFree(d_Ckv_tma);
}

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    L2Flusher flusher;
    verify_and_bench_cqsp64(flusher, stream);
    verify_and_bench_wq_a_wkv_tma(flusher, stream);
    CHECK_CUDA(cudaStreamDestroy(stream));
    printf("\n=== ALL PASS 18D GPU 0-ULP TESTS PASSED ===\n");
    return 0;
}

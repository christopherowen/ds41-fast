// ============================================================================
// tests/bench_wob_canon4.cu — GB10 sm_121a 0-ULP Verification & Benchmark
//   for Single-Pass Canonical-4 `wo_b` MXFP8 x MXFP8 Kernel
//
// Compares:
//   - Baseline: 4x separate K=2048 MXFP8 GEMM (writing 4x [M_sp, 5120] FP32)
//               + reduce4_f32_to_bf16_kernel (exact production `wo_b` flow!)
//   - Canon-4 : 1-launch K=8192 Single-Pass Canonical-4 MXFP8 -> BF16
//               (ZERO FP32 DRAM spill!), testing BOTH `Split4` and `Contiguous`
//               layouts across `Persist2CTA` (12 MiB L2-pinned) & `Smem2S`
//               (zero-workspace) at M_sp = 1024, 2048, 4096.
// ============================================================================

#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_wob_canon4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t err__ = (expr);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

__global__ void bench_reduce4_to_bf16_kernel(
    const float* __restrict__ y_4q,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t elems_per_q
) {
    const size_t n4 = elems_per_q >> 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4* y0 = reinterpret_cast<const float4*>(y_4q + 0u * elems_per_q);
    const float4* y1 = reinterpret_cast<const float4*>(y_4q + 1u * elems_per_q);
    const float4* y2 = reinterpret_cast<const float4*>(y_4q + 2u * elems_per_q);
    const float4* y3 = reinterpret_cast<const float4*>(y_4q + 3u * elems_per_q);
    uint2* dst = reinterpret_cast<uint2*>(out_bf16);
    for (size_t i = tid; i < n4; i += stride) {
        const float4 a = y0[i];
        const float4 b = y1[i];
        const float4 c = y2[i];
        const float4 d = y3[i];
        const float s0 = __fadd_rn(__fadd_rn(a.x, b.x), __fadd_rn(c.x, d.x));
        const float s1 = __fadd_rn(__fadd_rn(a.y, b.y), __fadd_rn(c.y, d.y));
        const float s2 = __fadd_rn(__fadd_rn(a.z, b.z), __fadd_rn(c.z, d.z));
        const float s3 = __fadd_rn(__fadd_rn(a.w, b.w), __fadd_rn(c.w, d.w));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&b01);
        pk.y = *reinterpret_cast<const uint32_t*>(&b23);
        dst[i] = pk;
    }
}

__global__ void count_bf16_diffs_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    size_t n,
    uint32_t* __restrict__ d_diffs
) {
    const uint16_t* au = reinterpret_cast<const uint16_t*>(a);
    const uint16_t* bu = reinterpret_cast<const uint16_t*>(b);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local = 0u;
    for (size_t i = tid; i < n; i += stride) {
        if (au[i] != bu[i]) ++local;
    }
    if (local > 0u) atomicAdd(d_diffs, local);
}

void run_baseline_4x_wob_reduce4(
    const uint8_t* d_a_split4,
    const uint8_t* d_as_split4,
    const uint8_t* d_w,
    const uint8_t* d_ws,
    float* d_y4_f32,
    __nv_bfloat16* d_out_bf16,
    int M_sp, int H, int K_slice
) {
    const size_t y_elems = static_cast<size_t>(M_sp) * static_cast<size_t>(H);
    dim3 grid((H + 127) / 128, (M_sp + 127) / 128, 1);
    for (int k = 0; k < 4; ++k) {
        ds41::prefill_attn_opt::rt_prefill_mxfp8_128x128_k64_s3_kernel<false, false, false, false><<<grid, 256>>>(
            d_a_split4 + static_cast<size_t>(k) * static_cast<size_t>(M_sp) * static_cast<size_t>(K_slice),
            d_as_split4 + static_cast<size_t>(k) * static_cast<size_t>(M_sp) * static_cast<size_t>(K_slice / 32),
            d_w, d_ws,
            d_y4_f32 + static_cast<size_t>(k) * y_elems,
            M_sp, H, K_slice,
            0, k * K_slice, 4 * K_slice,
            K_slice, 0, H, 0, 0);
    }
    const unsigned int rb = static_cast<unsigned int>(
        std::min<size_t>(96u, ((y_elems >> 2) + 255u) / 256u));
    bench_reduce4_to_bf16_kernel<<<rb, 256>>>(d_y4_f32, d_out_bf16, y_elems);
}

void bench_m_sp(int M_sp, int H, int K_slice, float* d_l2_scratch, bool run_timing) {
    const int K = 4 * K_slice;
    const size_t a_elems = static_cast<size_t>(M_sp) * static_cast<size_t>(K);
    const size_t as_elems = a_elems / 32u;
    const size_t w_elems = static_cast<size_t>(H) * static_cast<size_t>(K);
    const size_t ws_elems = (static_cast<size_t>(H) / 32u) * (static_cast<size_t>(K) / 32u);
    const size_t y_elems = static_cast<size_t>(M_sp) * static_cast<size_t>(H);

    std::mt19937 rng(20261215u + static_cast<uint32_t>(M_sp));
    std::uniform_int_distribution<int> fp8_pick(0, 255);
    std::uniform_int_distribution<int> sc_pick(121, 131);

    auto rand_e4m3 = [&]() -> uint8_t {
        uint8_t b = static_cast<uint8_t>(fp8_pick(rng));
        if ((b & 0x7Fu) == 0x7Fu) b = static_cast<uint8_t>(b & 0xFEu);
        return b;
    };

    std::vector<uint8_t> h_a_split4(a_elems), h_as_split4(as_elems);
    std::vector<uint8_t> h_a_contig(a_elems), h_as_contig(as_elems);
    std::vector<uint8_t> h_w(w_elems), h_ws(ws_elems);

    for (int r = 0; r < 4; ++r) {
        for (int m = 0; m < M_sp; ++m) {
            for (int k = 0; k < K_slice; ++k) {
                const uint8_t v = rand_e4m3();
                h_a_split4[(static_cast<size_t>(r) * M_sp + m) * K_slice + k] = v;
                h_a_contig[static_cast<size_t>(m) * K + r * K_slice + k] = v;
            }
            for (int kb = 0; kb < K_slice / 32; ++kb) {
                const uint8_t s = static_cast<uint8_t>(sc_pick(rng));
                h_as_split4[(static_cast<size_t>(r) * M_sp + m) * (K_slice / 32) + kb] = s;
                h_as_contig[static_cast<size_t>(m) * (K / 32) + r * (K_slice / 32) + kb] = s;
            }
        }
    }
    for (size_t i = 0; i < w_elems; ++i) h_w[i] = rand_e4m3();
    for (size_t i = 0; i < ws_elems; ++i) h_ws[i] = static_cast<uint8_t>(sc_pick(rng));

    uint8_t *d_a_s4, *d_as_s4, *d_a_ct, *d_as_ct, *d_w, *d_ws;
    float* d_y4_f32;
    __nv_bfloat16 *d_ref_bf16, *d_out_bf16;
    uint32_t* d_diffs;

    CUDA_CHECK(cudaMalloc(&d_a_s4, a_elems));
    CUDA_CHECK(cudaMalloc(&d_as_s4, as_elems));
    CUDA_CHECK(cudaMalloc(&d_a_ct, a_elems));
    CUDA_CHECK(cudaMalloc(&d_as_ct, as_elems));
    CUDA_CHECK(cudaMalloc(&d_w, w_elems));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_elems));
    CUDA_CHECK(cudaMalloc(&d_y4_f32, 4u * y_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_bf16, y_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, y_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_diffs, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_a_s4, h_a_split4.data(), a_elems, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_as_s4, h_as_split4.data(), as_elems, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_ct, h_a_contig.data(), a_elems, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_as_ct, h_as_contig.data(), as_elems, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_elems, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_ws.data(), ws_elems, cudaMemcpyHostToDevice));

    run_baseline_4x_wob_reduce4(d_a_s4, d_as_s4, d_w, d_ws, d_y4_f32, d_ref_bf16, M_sp, H, K_slice);
    CUDA_CHECK(cudaDeviceSynchronize());

    using ds41::prefill_wob_canon4::TileVariant;
    const TileVariant variants[2] = {
        TileVariant::T128x128_Persist2CTA,
        TileVariant::T128x128_Smem2S,
    };
    const char* vnames[2] = {
        "Persist2CTA (3S, 2CTA)",
        "Smem2S      (0-ws)    ",
    };

    auto check_zero_diffs = [&](const char* label) {
        CUDA_CHECK(cudaMemset(d_diffs, 0, sizeof(uint32_t)));
        count_bf16_diffs_kernel<<<384, 256>>>(d_out_bf16, d_ref_bf16, y_elems, d_diffs);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t diffs = 0u;
        CUDA_CHECK(cudaMemcpy(&diffs, d_diffs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (diffs != 0u) {
            std::fprintf(stderr, "[FAIL] M_sp=%d %s: %u / %zu BF16 bit diffs!\n",
                         M_sp, label, diffs, y_elems);
            std::exit(1);
        }
    };

    for (int vi = 0; vi < 2; ++vi) {
        CUDA_CHECK(cudaMemset(d_out_bf16, 0, y_elems * sizeof(__nv_bfloat16)));
        ds41::prefill_wob_canon4::launch_prefill_wob_canon4_split4(
            d_a_s4, d_as_s4, d_w, d_ws, d_out_bf16, M_sp, H, K_slice, d_l2_scratch, nullptr, variants[vi]);
        check_zero_diffs(vnames[vi]);

        CUDA_CHECK(cudaMemset(d_out_bf16, 0, y_elems * sizeof(__nv_bfloat16)));
        ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
            d_a_ct, d_as_ct, d_w, d_ws, d_out_bf16, M_sp, H, K_slice, d_l2_scratch, nullptr, variants[vi]);
        check_zero_diffs(vnames[vi]);
    }

    if (!run_timing) {
        std::printf("[PASS] Odd M_sp=%d H=%d K=%d: 0 / %zu diffs across both variants x 2 layouts!\n",
                    M_sp, H, K, y_elems);
    } else {
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int kWarm = 8;
        constexpr int kIter = 25;

        auto time_fn = [&](auto fn) -> float {
            for (int i = 0; i < kWarm; ++i) fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < kIter; ++i) fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(kIter);
        };

        const double flops = 2.0 * static_cast<double>(M_sp) * static_cast<double>(H) * static_cast<double>(K);
        const float t_base = time_fn([&]() {
            run_baseline_4x_wob_reduce4(d_a_s4, d_as_s4, d_w, d_ws, d_y4_f32, d_out_bf16, M_sp, H, K_slice);
        });
        const double tf_base = flops / (t_base * 1e9);

        // Non-canonical 1-launch K=8192 BF16 roofline for direct hardware comparison
        const float t_roof = time_fn([&]() {
            dim3 g((H + 127) / 128, (M_sp + 127) / 128, 1);
            ds41::prefill_attn_opt::rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, false, false><<<g, 256>>>(
                d_a_ct, d_as_ct, d_w, d_ws, d_out_bf16, M_sp, H, K, 0, 0, K, K, 0, H, 0, 0);
        });
        const double tf_roof = flops / (t_roof * 1e9);

        std::printf("\n[BENCH] M_sp=%-4d (M_tot=%-5d) H=%d K=%d (4x%d)  [0 / %zu bit diffs on ALL variants!]\n",
                    M_sp, M_sp * 4, H, K, K_slice, y_elems);
        std::printf("  Baseline 4x wo_b(FP32) + reduce4 : %6.3f ms  (%6.1f TF)  [DRAM spill: %.1f MB/L]\n",
                    t_base, tf_base, 2.0 * 4.0 * static_cast<double>(y_elems) * 4.0 / 1e6);
        std::printf("  Non-Canon 128x128x64 3S Roofline : %6.3f ms  (%6.1f TF)  [hardware ceiling, non-0-ULP]\n",
                    t_roof, tf_roof);

        for (int vi = 0; vi < 2; ++vi) {
            const float t_s4 = time_fn([&]() {
                ds41::prefill_wob_canon4::launch_prefill_wob_canon4_split4(
                    d_a_s4, d_as_s4, d_w, d_ws, d_out_bf16, M_sp, H, K_slice, d_l2_scratch, nullptr, variants[vi]);
            });
            const float t_ct = time_fn([&]() {
                ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                    d_a_ct, d_as_ct, d_w, d_ws, d_out_bf16, M_sp, H, K_slice, d_l2_scratch, nullptr, variants[vi]);
            });
            const double tf_s4 = flops / (t_s4 * 1e9);
            const double tf_ct = flops / (t_ct * 1e9);
            std::printf("  Canon-4 %-22s S4: %6.3f ms  (%6.1f TF, %.2fx, %.1f%% roof, save %5.1f ms/20L) | Ct: %6.3f ms (%6.1f TF)\n",
                        vnames[vi], t_s4, tf_s4, t_base / t_s4, 100.0 * tf_s4 / tf_roof, 20.0 * (t_base - t_s4), t_ct, tf_ct);
        }

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    cudaFree(d_a_s4); cudaFree(d_as_s4);
    cudaFree(d_a_ct); cudaFree(d_as_ct);
    cudaFree(d_w);    cudaFree(d_ws);
    cudaFree(d_y4_f32);
    cudaFree(d_ref_bf16); cudaFree(d_out_bf16);
    cudaFree(d_diffs);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    float* d_l2_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2_scratch, ds41::prefill_wob_canon4::kPersistScratchBytes));

    bench_m_sp(137, 5120, 2048, d_l2_scratch, false);
    bench_m_sp(1024, 5120, 2048, d_l2_scratch, true);
    bench_m_sp(2048, 5120, 2048, d_l2_scratch, true);
    bench_m_sp(4096, 5120, 2048, d_l2_scratch, true);

    cudaFree(d_l2_scratch);
    std::printf("\nALL CANONICAL-4 wo_b GB10 TESTS & BENCHMARKS PASSED!\n");
    return 0;
}

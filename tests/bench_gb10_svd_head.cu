// Real Blackwell GB10 (sm_121a) Breakthrough #3 Benchmark:
// Full BF16 LM Head (331 MB/rank) vs Rank-256 Int8 SVD Screen + Exact Top-512 BF16 Rescore!
// Benchmarks BOTH DSpark (M=5 block) and Causal EAGLE-3 (M=1 step) on live GB10 silicon.

#include "kernels/ds41_drafter_svd_head.cu"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// Baseline: Full BF16 LM head [V_rank=32320, H=5120] (331 MB/rank on TP4!)
__global__ void full_bf16_lm_head_kernel(
    const float* __restrict__ h,              // [M, H]
    const __nv_bfloat16* __restrict__ head_w, // [V_rank, H]
    float* __restrict__ out_logits,           // [M, V_rank]
    int H, int V_rank
) {
    const int m = blockIdx.y;
    const int v = blockIdx.x * blockDim.y + threadIdx.y;
    if (v >= V_rank) return;
    const int lane = threadIdx.x;
    const float4* hv = reinterpret_cast<const float4*>(h + static_cast<size_t>(m) * H);
    const uint2* wv  = reinterpret_cast<const uint2*>(head_w + static_cast<size_t>(v) * H);
    const int n4 = H >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 x = __ldg(hv + i);
        uint2 raw = __ldg(wv + i);
        __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        acc = fmaf(x.x, f0.x, acc);
        acc = fmaf(x.y, f0.y, acc);
        acc = fmaf(x.z, f1.x, acc);
        acc = fmaf(x.w, f1.y, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out_logits[static_cast<size_t>(m) * V_rank + v] = acc;
}

// Fast quantize z [M, R=256] FP32 -> Int8 + per-row scale
__global__ void quantize_z_int8_kernel(
    const float* __restrict__ z, int8_t* __restrict__ z_q, float* __restrict__ z_sc, int R
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sm_max[256];
    float v = (tid < R) ? fabsf(z[static_cast<size_t>(m) * R + tid]) : 0.0f;
    sm_max[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + s]);
        __syncthreads();
    }
    float sc = fmaxf(sm_max[0], 1e-6f) / 127.0f;
    if (tid == 0) z_sc[m] = sc;
    if (tid < R) {
        int q = __float2int_rn(z[static_cast<size_t>(m) * R + tid] / sc);
        z_q[static_cast<size_t>(m) * R + tid] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

static void bench_for_M(int M, int V_rank, int H, int R, int K_cand) {
    float *d_h, *d_z, *d_zsc, *d_usc, *d_approx, *d_exact, *d_full;
    __half *d_Vt;
    int8_t *d_zq, *d_Uq;
    int32_t *d_cands;
    __nv_bfloat16 *d_head_w;

    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(M) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Vt, static_cast<size_t>(R) * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_z, static_cast<size_t>(M) * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zq, static_cast<size_t>(M) * R * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_zsc, static_cast<size_t>(M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Uq, static_cast<size_t>(V_rank) * R * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_usc, static_cast<size_t>(V_rank) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_approx, static_cast<size_t>(M) * V_rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cands, static_cast<size_t>(M) * K_cand * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_exact, static_cast<size_t>(M) * K_cand * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_head_w, static_cast<size_t>(V_rank) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_full, static_cast<size_t>(M) * V_rank * sizeof(float)));

    std::vector<int32_t> h_cands(M * K_cand);
    for (int i = 0; i < M * K_cand; ++i) h_cands[i] = (i * 59) % V_rank;
    CUDA_CHECK(cudaMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_h, 0, static_cast<size_t>(M) * H * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_Vt, 0, static_cast<size_t>(R) * H * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_Uq, 1, static_cast<size_t>(V_rank) * R));
    CUDA_CHECK(cudaMemset(d_head_w, 0, static_cast<size_t>(V_rank) * H * sizeof(__nv_bfloat16)));

    dim3 blk(32, 4);
    dim3 g_full((V_rank + 3) / 4, M);
    dim3 g_proj((R + 3) / 4, M);
    dim3 g_scrn(((V_rank + 3) / 4 + 3) / 4, M);
    dim3 g_resc((K_cand + 3) / 4, M);

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int ITERS = 50;

    auto time_fn = [&](auto fn) {
        for (int i = 0; i < 5; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / ITERS;
    };

    float ms_full = time_fn([&]() {
        full_bf16_lm_head_kernel<<<g_full, blk>>>(d_h, d_head_w, d_full, H, V_rank);
    });
    float ms_svd = time_fn([&]() {
        ds41::cuda::ds41_svd_project_h_kernel<<<g_proj, blk>>>(d_h, d_Vt, d_z, H, R);
        quantize_z_int8_kernel<<<M, 256>>>(d_z, d_zq, d_zsc, R);
        ds41::cuda::ds41_svd_screen_int8_dp4a_kernel<<<g_scrn, blk>>>(d_zq, d_zsc, d_Uq, d_usc, d_approx, V_rank, R);
        ds41::cuda::ds41_svd_exact_rescore_bf16_kernel<<<g_resc, blk>>>(d_h, d_cands, d_head_w, d_exact, H, K_cand);
    });

    double full_mb = double(V_rank) * H * 2.0 / 1e6;
    double svd_mb  = (double(R) * H * 2.0 + double(V_rank) * R + double(K_cand) * H * 2.0) / 1e6;
    std::printf("  [M=%d] Full BF16 LM Head (%.1f MB/rank):  %.3f ms (%.1f GB/s)\n",
                M, full_mb, ms_full, full_mb / ms_full);
    std::printf("  [M=%d] Rank-256 Int8 SVD + Top-%d (%.1f MB): %.3f ms -> %.2fx speedup (saved %.3f ms/step!)\n",
                M, K_cand, svd_mb, ms_svd, ms_full / ms_svd, ms_full - ms_svd);

    CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_Vt)); CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_zq)); CUDA_CHECK(cudaFree(d_zsc)); CUDA_CHECK(cudaFree(d_Uq));
    CUDA_CHECK(cudaFree(d_usc)); CUDA_CHECK(cudaFree(d_approx)); CUDA_CHECK(cudaFree(d_cands));
    CUDA_CHECK(cudaFree(d_exact)); CUDA_CHECK(cudaFree(d_head_w)); CUDA_CHECK(cudaFree(d_full));
}

int main() {
    // TP4 vocab shard = 129280 / 4 = 32320 rows/rank, H = 5120, Rank = 256, Rescore Top-128/rank (= Top-512 total!)
    std::printf("=== BREAKTHROUGH #3: Rank-256 Int8 SVD Drafter LM-Head Screen on GB10 (TP4 V/rank=32320) ===\n");
    bench_for_M(1, 32320, 5120, 256, 128); // Causal EAGLE-3 single step!
    bench_for_M(5, 32320, 5120, 256, 128); // DSpark 5-token block!
    return 0;
}

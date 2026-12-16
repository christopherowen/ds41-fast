// ============================================================================
// ds41_dense_fp8.cu — 0-ULP Exact 32x32 Block-Scaled FP8 E4M3 + UE8M0 GEMV
//                     & BF16 RMSNorm (Blackwell GB10 sm_121a)
//
// Matches DeepSeek-V4.1-Flash-1214 dense attention (wq_a, wq_b, wkv, wo_a,
// wo_b) and shared_experts (w1, w3, w2) exact tensor layout:
//   weight: F8_E4M3 [N, K]
//   scale:  F8_E8M0 [N/32, K/32]  (32x32 block scaling!)
// ============================================================================

#include "ds41_config.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::cuda {

__device__ __forceinline__ float dev_fp8_ue8m0(uint8_t exp_byte) {
    if (exp_byte == 255u) return 0.0f;
    if (exp_byte == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(exp_byte) << 23);
}

// Exact RMSNorm with BF16 weights and FP32 accumulation
__global__ void ds41_rmsnorm_bf16_kernel(
    const float* __restrict__ x,          // [M, H]
    const __nv_bfloat16* __restrict__ w,  // [H]
    float* __restrict__ y,                // [M, H]
    int H, float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const float* xm = x + static_cast<size_t>(m) * H;
    float* ym = y + static_cast<size_t>(m) * H;

    double sum_sq = 0.0;
    for (int i = tid; i < H; i += blockDim.x) {
        double v = static_cast<double>(xm[i]);
        sum_sq += v * v;
    }
    __shared__ double sm[256];
    sm[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_rms = static_cast<float>(1.0 / sqrt(sm[0] / static_cast<double>(H) + static_cast<double>(eps)));
    for (int i = tid; i < H; i += blockDim.x) {
        ym[i] = __fmul_rn(__fmul_rn(xm[i], inv_rms), __bfloat162float(w[i]));
    }
}

// Exact 32x32 block-scaled FP8 E4M3 + UE8M0 GEMV: y[m, n] = sum_k x[m, k] * fp8(W[n, k]) * ue8m0(S[n/32, k/32])
__global__ void ds41_dense_fp8_block32_gemv_kernel(
    const float* __restrict__ x,              // [M, K]
    const __nv_fp8_e4m3* __restrict__ W_fp8,  // [N, K]
    const uint8_t* __restrict__ S_ue8m0,      // [N/32, K/32]
    float* __restrict__ y,                    // [M, N]
    int M, int N, int K
) {
    const int m = blockIdx.y;
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    const int lane = threadIdx.x;
    const int k_blocks = K / 32;
    const uint8_t* s_row = S_ue8m0 + static_cast<size_t>(n >> 5) * k_blocks;
    const uint4* w_row_v = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(n) * K); // 16 fp8 per uint4!
    const float4* x_row_v = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);

    float acc = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        const float sc = dev_fp8_ue8m0(__ldg(s_row + b));
        const uint4 w0 = __ldg(w_row_v + 2 * b);
        const uint4 w1 = __ldg(w_row_v + 2 * b + 1);
        const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&w1);
        float blk = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 xv = __ldg(x_row_v + b * 8 + q);
            blk = __fadd_rn(blk, __fmul_rn(xv.x, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb0[4 * q + 0]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.y, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb0[4 * q + 1]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.z, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb0[4 * q + 2]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.w, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb0[4 * q + 3]))));
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 xv = __ldg(x_row_v + b * 8 + 4 + q);
            blk = __fadd_rn(blk, __fmul_rn(xv.x, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb1[4 * q + 0]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.y, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb1[4 * q + 1]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.z, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb1[4 * q + 2]))));
            blk = __fadd_rn(blk, __fmul_rn(xv.w, float(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb1[4 * q + 3]))));
        }
        acc = __fadd_rn(acc, __fmul_rn(blk, sc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc = __fadd_rn(acc, __shfl_down_sync(0xFFFFFFFFu, acc, off));
    }
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = acc;
}

// Router score kernel: computes exact sqrt(softplus(dot(x, gate_weight[e]))) for e in [0..383]
__global__ void ds41_router_scores_bf16_kernel(
    const float* __restrict__ x,               // [M, H=5120]
    const __nv_bfloat16* __restrict__ gate_w,  // [E=384, H=5120]
    float* __restrict__ raw_scores,            // [M, E=384]
    int M, int E, int H
) {
    const int m = blockIdx.y;
    const int e = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M || e >= E) return;
    const int lane = threadIdx.x;
    const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * H);
    const uint2* gv  = reinterpret_cast<const uint2*>(gate_w + static_cast<size_t>(e) * H);
    const int n4 = H >> 2;
    double dot = 0.0;
    for (int i = lane; i < n4; i += 32) {
        float4 a = __ldg(xv + i);
        uint2 raw = __ldg(gv + i);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        dot += double(a.x) * double(f0.x) + double(a.y) * double(f0.y)
             + double(a.z) * double(f1.x) + double(a.w) * double(f1.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) {
        double sp = (dot > 20.0) ? dot : log1p(exp(dot));
        raw_scores[static_cast<size_t>(m) * E + e] = static_cast<float>(sqrt(sp));
    }
}

} // namespace ds41::cuda

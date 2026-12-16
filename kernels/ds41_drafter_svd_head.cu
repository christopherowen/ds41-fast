// ============================================================================
// ds41_drafter_svd_head.cu — Breakthrough #3: Rank-256 Int8 SVD LM-Head Screen
//                            ONLY Inside Drafter (DSpark / Causal EAGLE-3)
//
// Physics on GB10 (235 GB/s sustained):
//  - Full BF16 LM head [129280, 5120] / 4 ranks = 331 MB -> 1.41 ms EVERY step!
//  - Because target rejection sampling guarantees 100.000% exact distribution
//    regardless of drafter approximations, the drafter needs ZERO certificate.
//  - Rank-256 Int8 SVD factors:
//      V_proj [256, 5120] FP16  =  2.62 MB
//      U_int8 [V_rank, 256] Int8 =  8.27 MB/rank (33.1 MB full vocab!)
//    + Exact BF16 rescore of top-512 shortlisted rows (1.3 MB/rank)!
//  - Drops drafter LM head from 1.41 ms -> ~0.16 ms (-1.25 ms/step!),
//    AND unlocks 0.3 ms/step Causal EAGLE-3 rollouts (#7).
// ============================================================================

#include "ds41_config.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::cuda {

// Stage 1: Project hidden state h [M, H=5120] -> low-rank z [M, R=256]
__global__ void ds41_svd_project_h_kernel(
    const float* __restrict__ h,      // [M, H]
    const __half* __restrict__ Vt,    // [R, H]
    float* __restrict__ z_out,        // [M, R]
    int H, int R
) {
    const int m = blockIdx.y;
    const int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= R) return;
    const int lane = threadIdx.x;

    const float4* hv = reinterpret_cast<const float4*>(h + static_cast<size_t>(m) * H);
    const uint2* vtv = reinterpret_cast<const uint2*>(Vt + static_cast<size_t>(r) * H); // 4 halfs = 8B
    const int n4 = H >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 x = __ldg(hv + i);
        uint2 raw = __ldg(vtv + i);
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        acc = fmaf(x.x, f0.x, acc);
        acc = fmaf(x.y, f0.y, acc);
        acc = fmaf(x.z, f1.x, acc);
        acc = fmaf(x.w, f1.y, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) z_out[static_cast<size_t>(m) * R + r] = acc;
}

// Stage 2: Score full vocabulary via Int8 U_q [V, R=256] using __dp4a (4× Int8 MAC / inst!)
// Quantizes z [R=256] to int8 in shared memory once per block -> pure DRAM-bound 33 MB read!
__global__ void ds41_svd_screen_int8_dp4a_kernel(
    const int8_t* __restrict__ z_q,       // [M, R=256] quantized query vector
    const float* __restrict__ z_scale,    // [M]
    const int8_t* __restrict__ U_q,       // [V, R=256] (16-byte aligned rows!)
    const float* __restrict__ U_scale,    // [V]
    float* __restrict__ approx_logits,    // [M, V]
    int V, int R
) {
    const int m = blockIdx.y;
    const int v_base = blockIdx.x * blockDim.y + threadIdx.y; // 1 warp handles 1 vocab row? Better: 1 thread handles 1 row via shared z_q!
    // Actually: R=256 = 64 int32 words! 1 thread per vocab row with vectorized int4 loads gives 128B/warp coalescing if U_q is [V, 256]?
    // Better coalescing: warp (32 lanes) handles 4 rows (8 lanes/row × 8 int32 = 32B/row -> 128B coalesced!)
    const int lane = threadIdx.x;
    const int sub_row = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7 (each reads 32 bytes = two int4s -> 256 bytes/row!)
    const int v = v_base * 4 + sub_row;

    __shared__ int32_t sm_z[64]; // 256 int8 = 64 int32 (load BEFORE v >= V guard! Astra P2 fix)
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int32_t* z_i32 = reinterpret_cast<const int32_t*>(z_q + static_cast<size_t>(m) * R);
    if (tid < 64) sm_z[tid] = z_i32[tid];
    __syncthreads();
    if (v >= V) return;

    const int4* uv = reinterpret_cast<const int4*>(U_q + static_cast<size_t>(v) * R);
    // sub_lane 0..7 reads uv[sub_lane*2] and uv[sub_lane*2 + 1] (32 int8s = 8 int32s)
    int4 u0 = __ldg(uv + sub_lane * 2);
    int4 u1 = __ldg(uv + sub_lane * 2 + 1);
    const int base_i = sub_lane * 8;
    int32_t acc = 0;
    acc = __dp4a(u0.x, sm_z[base_i + 0], acc);
    acc = __dp4a(u0.y, sm_z[base_i + 1], acc);
    acc = __dp4a(u0.z, sm_z[base_i + 2], acc);
    acc = __dp4a(u0.w, sm_z[base_i + 3], acc);
    acc = __dp4a(u1.x, sm_z[base_i + 4], acc);
    acc = __dp4a(u1.y, sm_z[base_i + 5], acc);
    acc = __dp4a(u1.z, sm_z[base_i + 6], acc);
    acc = __dp4a(u1.w, sm_z[base_i + 7], acc);

    // 8-lane sub-warp reduction
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 8);
    if (sub_lane == 0) {
        approx_logits[static_cast<size_t>(m) * V + v] = static_cast<float>(acc) * z_scale[m] * U_scale[v];
    }
}

// Stage 3: Exact BF16 rescore of ONLY the K_cand (512) shortlisted vocab rows!
__global__ void ds41_svd_exact_rescore_bf16_kernel(
    const float* __restrict__ h,              // [M, H=5120]
    const int32_t* __restrict__ cand_ids,     // [M, K_cand]
    const __nv_bfloat16* __restrict__ head_w, // [V, H=5120]
    float* __restrict__ exact_logits,         // [M, K_cand]
    int H, int K_cand
) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * blockDim.y + threadIdx.y;
    if (c >= K_cand) return;
    const int lane = threadIdx.x;
    const int vid = cand_ids[static_cast<size_t>(m) * K_cand + c];

    const float4* hv = reinterpret_cast<const float4*>(h + static_cast<size_t>(m) * H);
    const uint2* wv  = reinterpret_cast<const uint2*>(head_w + static_cast<size_t>(vid) * H);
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
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) exact_logits[static_cast<size_t>(m) * K_cand + c] = acc;
}

} // namespace ds41::cuda

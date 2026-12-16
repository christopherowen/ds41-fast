#ifndef DS41_GLP_KERNEL_CU
#define DS41_GLP_KERNEL_CU

#include "ds41_config.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ds41::cuda {

// ============================================================================
// kernels/ds41_glp.cu — Opt-in Weightless GLP Rank-1 Row Projection (sm_121a)
//
// Invariants:
//  - alpha == 0.0f: immediate early exit (zero memory writes, 0-ULP no-op).
//  - blockIdx.x >= active_m: immediate early exit (padded graph rows untouched).
//  - Block-wide warp-shuffle FP32 reduction for dot = sum(x[h] * dir[h]),
//    followed by x[h] = fmaf(-alpha * dot, dir[h], x[h]).
// ============================================================================

__device__ __forceinline__ void ds41_glp_project_row_impl(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    if (blockDim.x == 0u || blockDim.x > 1024u) return;
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= active_m) return;
    if (!x || !dir || H <= 0) return;

    float* row = x + static_cast<size_t>(row_idx) * static_cast<size_t>(H);

    float local_sum = 0.0f;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        local_sum = fmaf(row[h], dir[h], local_sum);
    }

    __shared__ float warp_sums[32];
    __shared__ float partial_warp_buf[32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int num_warps = static_cast<int>((blockDim.x + 31u) >> 5);
    const int warp_lanes = min(32, static_cast<int>(blockDim.x) - warp * 32);

    if (warp_lanes == 32) {
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_down_sync(kFullMask, local_sum, offset);
        }
        if (lane == 0) {
            warp_sums[warp] = local_sum;
        }
    } else {
        // Safe partial final warp reduction (avoids out-of-mask shuffle UB when blockDim.x % 32 != 0).
        const unsigned active_mask = __activemask();
        partial_warp_buf[lane] = local_sum;
        __syncwarp(active_mask);
        if (lane == 0) {
            float sum = 0.0f;
            for (int i = 0; i < warp_lanes; ++i) {
                sum += partial_warp_buf[i];
            }
            warp_sums[warp] = sum;
        }
    }
    __syncthreads();

    if (num_warps > 1 && warp == 0) {
        // num_warps > 1 guarantees blockDim.x >= 33, so warp 0 has all 32 lanes active.
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(kFullMask, val, offset);
        }
        if (lane == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    const float dot = warp_sums[0];
    const float neg_alpha_dot = -alpha * dot;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        row[h] = fmaf(neg_alpha_dot, dir[h], row[h]);
    }
}

__global__ void ds41_glp_project_rows_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    ds41_glp_project_row_impl(x, dir, active_m, H, alpha);
}

// Device-side active_m variant for canonicalized CUDA Graph buckets
// where *d_active_m is updated via cudaMemcpyAsync before cudaGraphLaunch.
__global__ void ds41_glp_project_rows_devm_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    const int32_t* __restrict__ d_active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    const int active_m = d_active_m ? static_cast<int>(*d_active_m) : 0;
    ds41_glp_project_row_impl(x, dir, active_m, H, alpha);
}

// Clean 256-thread (8 full warps) host launch wrapper for rank-1 GLP projection.
inline cudaError_t launch_ds41_glp_project_rows(
    float* x,
    const float* dir,
    int active_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || active_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_kernel<<<static_cast<unsigned int>(active_m), kBlockThreads, 0, stream>>>(
        x, dir, active_m, H, alpha);
    return cudaGetLastError();
}

// Clean 256-thread host launch wrapper for device-active-M CUDA Graph bucket variant.
inline cudaError_t launch_ds41_glp_project_rows_devm(
    float* x,
    const float* dir,
    const int32_t* d_active_m,
    int bucket_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || bucket_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir || !d_active_m) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_devm_kernel<<<static_cast<unsigned int>(bucket_m), kBlockThreads, 0, stream>>>(
        x, dir, d_active_m, H, alpha);
    return cudaGetLastError();
}

} // namespace ds41::cuda

#endif // DS41_GLP_KERNEL_CU

#pragma once

// One full CTA of 384 experts. Each warp scans its own experts and warp 0
// scans the 12 warp totals. The exclusive index preserves ascending expert
// order even when some experts are empty. Use distinct scratch per call.
struct Ds41ExpertPrefix {
    int begin;
    int total;
};

__device__ __forceinline__ int ds41_expert_warp_sum(int x) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, x, delta);
        if (int(threadIdx.x & 31) >= delta) x += prev;
    }
    return x;
}

__device__ __forceinline__ Ds41ExpertPrefix ds41_expert_prefix(int count, int* sums) {
    static_assert(ds41::kNumRoutedExperts == 384);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int inclusive = ds41_expert_warp_sum(count);
    if (lane == 31) sums[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        const int prefix = ds41_expert_warp_sum(lane < 12 ? sums[lane] : 0);
        if (lane < 12) sums[lane] = prefix;
    }
    __syncthreads();
    return {inclusive - count + (warp ? sums[warp - 1] : 0), sums[11]};
}

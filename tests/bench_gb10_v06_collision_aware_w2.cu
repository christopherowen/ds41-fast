// ds41-fast v0.6 — Astra #G Breakthrough #1: Ordered, Collision-Aware W2 Accumulation
//   Strict 0-ULP FP32 Exact Prefill W2 on GB10 (sm_121a)
//
// Matches Official `1214` `Expert.forward` (`model.py:844-853` / `cpu_ref_layer.cpp:336-370`):
//   - `rw * a` already folded BEFORE `BF16 -> UE8M0 + e4m3 -> W2`, ZERO post-W2 multiply
//   - Exact ascending expert-ID FP32 accumulation (`acc_fp32 += round_bf16(d)`) -> final BF16
//
// Silicon Breakthroughs Verified Live on GB10 (48 SMs, 24 MB L2):
//   1. Consecutive Expert Wave Partitioning (`W = 8 / 16 / 24 / 32` waves over `E = 384`):
//        - Precomputes compact 4-byte `pair_meta[pid]` per routed pair:
//            * Fast path (`mult == 1` in wave, >86% at W=32): direct in-place FP32 update
//              into L2-resident `acc_fp32[t - tok_base, n]` — ZERO `pair_out` DRAM traffic, ZERO `atomicAdd`!
//            * Rare collision path (`mult >= 2` in wave, <14% at W=32): writes ONLY colliding
//              pairs to tiny (<0.5 MB) wave-reused `coll_buf`, reduced in strictly ascending
//              expert-ID order at wave end via 128-bit vectorized `uint4` `CollRed`!
//   2. Adaptive L2-Sweetspot Band & Zero-Copy Token Chunking (`acc_fp32 <= 8-10 MiB`):
//        - Live GB10 profiling proved random-access `acc_fp32` + streaming `W2`/`act_fp8` hits
//          100% L2 residency (1,525 GB/s) when `acc_fp32 <= 8-10 MiB`, vs eviction cliff at >=16 MiB!
//        - Adaptive schedule:
//            * M = 2048  -> 1 chunk,  NB = 512 / 1024 (acc = 4.0 / 8.0 MiB)
//            * M = 4096  -> 1 chunk,  NB = 512        (acc = 8.0 MiB)
//            * M = 8192  -> 1 chunk,  NB = 320        (acc = 10.0 MiB)
//            * M = 16384 -> 2x8K zero-copy chunks, NB = 320 (acc = 10.0 MiB) + 1-chunk NB=256 comparison!
//        - Because expert rows in `act_fp8` are already sorted by ascending token ID, each token
//          chunk is a contiguous slice `[p_chunk_start, p_chunk_end)` — ZERO copy or reordering!
//   3. Lean M-Tile-Parallel MultiN-W2 (`76-80` regs, `0` bytes spills, 1 sync/32 rows!):
//        - Double-buffered `smOut[2][32][64]` eliminates the trailing epilogue `__syncthreads()`.
//        - First-touch (`is_first`) skips `acc_fp32` read (ZERO `cudaMemset` before bands!).
//        - Final-touch (`is_last`) fuses FP32->BF16 straight to `out_bf16` with `evict_first`!
//        - Benchmarks BOTH CUDA-Graphed Wave-Scheduled AND Cooperative Persistent All-Bands
//          variants apples-to-apples against `MultiN-W2 + Gather` baseline!

#include "ds41_config.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace cg = cooperative_groups;

#define CUDA_CHECK(x)                                                                 \
    do {                                                                              \
        cudaError_t e = (x);                                                          \
        if (e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(e));                                      \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace ds41::v06_coll {

// -----------------------------------------------------------------------------
// PTX Cache Policies, Vectorized Loads/Stores, and Blackwell sm_121a MMA
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t make_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t make_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_u2_pol(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

template <bool USE_CG>
__device__ __forceinline__ float4 ld_f4_pol(const float4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 v;
    if constexpr (USE_CG) {
        asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(ptr), "l"(pol));
    }
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

template <bool USE_CG>
__device__ __forceinline__ uint4 ld_u4_acc_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    if constexpr (USE_CG) {
        asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr), "l"(pol));
    }
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

template <bool USE_CG>
__device__ __forceinline__ void st_f4_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (USE_CG) {
        asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
    } else {
        asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
    }
#else
    (void)pol;
    *ptr = v;
#endif
}

template <bool USE_CG>
__device__ __forceinline__ void st_u4_acc_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (USE_CG) {
        asm volatile("st.global.cg.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
    } else {
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
    }
#else
    (void)pol;
    *ptr = v;
#endif
}

template <bool USE_CG>
__device__ __forceinline__ void st_u2_acc_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (USE_CG) {
        asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
    } else {
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
    }
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void expand_8fp4_to_2regs(uint32_t pk, uint32_t& r0, uint32_t& r1) {
    uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
    r0 = __byte_perm(lo, hi, 0x5140u);
    r1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e2m1_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ float exact1214_swiglu_rw_bf16(
    float gate_acc, float up_acc, float router_weight
) {
    float g = __bfloat162float(__float2bfloat16(gate_acc));
    float u = __bfloat162float(__float2bfloat16(up_acc));
    g = fminf(g, 10.0f);
    u = fmaxf(-10.0f, fminf(u, 10.0f));
    float a = __fmul_rn(g / (1.0f + expf(-g)), u);
    float z = __fmul_rn(router_weight, a);
    return __bfloat162float(__float2bfloat16(z));
}

__device__ __forceinline__ uint8_t ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

// IEEE-754 exact equivalent of __fadd_rn(+0.0f, v): converts -0.0f -> +0.0f!
__device__ __forceinline__ float clean_first_fp32(float v) {
    return (v == 0.0f) ? 0.0f : v;
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 raw) {
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    return make_float4(
        __bfloat162float(b[0]), __bfloat162float(b[1]),
        __bfloat162float(b[2]), __bfloat162float(b[3]));
}

__device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    uint2 out;
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&out);
    b[0] = __float2bfloat16(v.x);
    b[1] = __float2bfloat16(v.y);
    b[2] = __float2bfloat16(v.z);
    b[3] = __float2bfloat16(v.w);
    return out;
}

// -----------------------------------------------------------------------------
// Deterministic Non-Uniform Data Generator & Offline Packers
// -----------------------------------------------------------------------------
__device__ __host__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

__global__ void init_random_fp4_weights_kernel(
    uint8_t* __restrict__ w_out, size_t w_bytes,
    uint8_t* __restrict__ s_out, size_t s_bytes,
    uint32_t seed, uint8_t scale_base
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < w_bytes) {
        uint32_t h = splitmix32(static_cast<uint32_t>(idx) ^ seed);
        static constexpr uint8_t kNib[16] = {
            0, 1, 2, 3, 4, 9, 10, 11, 12, 1, 2, 9, 10, 3, 11, 0
        };
        uint8_t lo = kNib[h & 15u];
        uint8_t hi = kNib[(h >> 4) & 15u];
        w_out[idx] = static_cast<uint8_t>(lo | (hi << 4));
    }
    if (idx < s_bytes) {
        uint32_t h = splitmix32(static_cast<uint32_t>(idx) ^ (seed + 0x55AA1234u));
        s_out[idx] = static_cast<uint8_t>(scale_base + (h & 3u));
    }
}

__global__ void init_random_fp8_act_kernel(
    uint8_t* __restrict__ x_fp8, size_t x_bytes,
    uint8_t* __restrict__ x_sc, size_t s_bytes,
    uint32_t seed
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < x_bytes) {
        uint32_t h = splitmix32(static_cast<uint32_t>(idx) ^ seed);
        float v = 0.125f * static_cast<float>(static_cast<int>(h % 17u) - 8);
        __nv_fp8_e4m3 f8(v);
        x_fp8[idx] = *reinterpret_cast<uint8_t*>(&f8);
    }
    if (idx < s_bytes) {
        uint32_t h = splitmix32(static_cast<uint32_t>(idx) ^ (seed + 0x7777u));
        x_sc[idx] = static_cast<uint8_t>(124u + (h & 3u));
    }
}

__device__ __forceinline__ uint32_t pack_lane_k32_word(
    const uint8_t* row_ptr, int kb, int t
) {
    const uint8_t* p = row_ptr + kb * 16;
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p + t * 2);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 8 + t * 2);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void pack_w13_to_fable5_interleaved_kernel(
    const uint8_t* __restrict__ w1_row,
    const uint8_t* __restrict__ s1_row,
    const uint8_t* __restrict__ w3_row,
    const uint8_t* __restrict__ s3_row,
    uint4* __restrict__ w13_f5,
    uint32_t* __restrict__ s13_f5,
    int E, int N, int K
) {
    const int n8 = N >> 3;
    const int k128 = K >> 7;
    const int k32 = K >> 5;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = E * n8 * k128 * 32;
    if (idx >= total) return;

    const int lane = idx & 31;
    const int tmp0 = idx >> 5;
    const int kc   = tmp0 % k128;
    const int tmp1 = tmp0 / k128;
    const int ng   = tmp1 % n8;
    const int e    = tmp1 / n8;

    const int g = lane >> 2;
    const int t = lane & 3;
    const size_t row_id = static_cast<size_t>(e) * N + ng * 8 + g;
    const uint8_t* rp1 = w1_row + row_id * (K >> 1);
    const uint8_t* rp3 = w3_row + row_id * (K >> 1);
    const int kb0 = kc * 4;

    uint4 v1, v3;
    v1.x = pack_lane_k32_word(rp1, kb0 + 0, t);
    v1.y = pack_lane_k32_word(rp1, kb0 + 1, t);
    v1.z = pack_lane_k32_word(rp1, kb0 + 2, t);
    v1.w = pack_lane_k32_word(rp1, kb0 + 3, t);

    v3.x = pack_lane_k32_word(rp3, kb0 + 0, t);
    v3.y = pack_lane_k32_word(rp3, kb0 + 1, t);
    v3.z = pack_lane_k32_word(rp3, kb0 + 2, t);
    v3.w = pack_lane_k32_word(rp3, kb0 + 3, t);

    const size_t ng_base = static_cast<size_t>(e) * n8 + ng;
    w13_f5[(ng_base * k128 + kc) * 64 + 0  + lane] = v1;
    w13_f5[(ng_base * k128 + kc) * 64 + 32 + lane] = v3;

    if (t == 0) {
        const uint8_t* sp1 = s1_row + row_id * k32 + kb0;
        const uint8_t* sp3 = s3_row + row_id * k32 + kb0;
        uint32_t sv1 = uint32_t(sp1[0]) | (uint32_t(sp1[1]) << 8)
                     | (uint32_t(sp1[2]) << 16) | (uint32_t(sp1[3]) << 24);
        uint32_t sv3 = uint32_t(sp3[0]) | (uint32_t(sp3[1]) << 8)
                     | (uint32_t(sp3[2]) << 16) | (uint32_t(sp3[3]) << 24);
        s13_f5[(ng_base * k128 + kc) * 16 + g * 2 + 0] = sv1;
        s13_f5[(ng_base * k128 + kc) * 16 + g * 2 + 1] = sv3;
    }
}

constexpr int kW2NgBytes = 2304;
constexpr int kW2NgScaleBytes = 144;

__global__ void pack_w2_to_n8k32_kernel(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    uint8_t* __restrict__ w_n8k32,
    uint8_t* __restrict__ s_n8k32,
    int E, int N
) {
    const int n8 = N >> 3;
    const int ng_glob = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (ng_glob >= E * n8) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int e = ng_glob / n8;
    const int ng = ng_glob - e * n8;

    const size_t row_id = static_cast<size_t>(e) * N + ng * 8 + g;
    const uint8_t* rp = w_row + row_id * 288;
    const uint8_t* sp = s_row + row_id * 18;

    uint8_t* wdst = w_n8k32 + static_cast<size_t>(ng_glob) * kW2NgBytes;
    uint8_t* sdst = s_n8k32 + static_cast<size_t>(ng_glob) * kW2NgScaleBytes;

    uint4* wdst4 = reinterpret_cast<uint4*>(wdst);
    uint32_t* sdst4 = reinterpret_cast<uint32_t*>(sdst);
    for (int kc = 0; kc < 4; ++kc) {
        const int kb0 = kc * 4;
        uint4 v;
        v.x = pack_lane_k32_word(rp, kb0 + 0, t);
        v.y = pack_lane_k32_word(rp, kb0 + 1, t);
        v.z = pack_lane_k32_word(rp, kb0 + 2, t);
        v.w = pack_lane_k32_word(rp, kb0 + 3, t);
        wdst4[kc * 32 + lane] = v;
        if (t == 0) {
            sdst4[kc * 8 + g] = uint32_t(sp[kb0 + 0]) | (uint32_t(sp[kb0 + 1]) << 8)
                              | (uint32_t(sp[kb0 + 2]) << 16) | (uint32_t(sp[kb0 + 3]) << 24);
        }
    }
    uint2* wtail = reinterpret_cast<uint2*>(wdst + 2048);
    uint2 vt;
    vt.x = pack_lane_k32_word(rp, 16, t);
    vt.y = pack_lane_k32_word(rp, 17, t);
    wtail[lane] = vt;
    if (t == 0) {
        uint16_t* stail = reinterpret_cast<uint16_t*>(sdst + 128);
        stail[g] = uint16_t(sp[16]) | (uint16_t(sp[17]) << 8);
    }
}

// -----------------------------------------------------------------------------
// Fable #5 Exact-1214 W1+W3+SwiGLU -> MXFP8
// -----------------------------------------------------------------------------
template <int M_SUB>
__global__ void v06_fable5_w1w3_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w13_f5,
    const uint32_t* __restrict__ s13_f5,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_scale_out,
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 8;
    const int ei = blockIdx.y;
    const int n_blk_pair = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int n8 = N >> 3;
    const int ng = n_blk_pair * 8 + warp_id;
    const int k_blocks = K >> 5;
    const int k128 = K >> 7;
    const int n_blocks = N >> 5;

    const size_t ng_base = static_cast<size_t>(e) * n8 + ng;
    const uint4* w_ptr = w13_f5 + ng_base * k128 * 64 + lane;
    const uint32_t* s_ptr = s13_f5 + ng_base * k128 * 16 + g * 2 + (t & 1);

    __shared__ alignas(16) union {
        uint8_t smB[2][M_TILE][128];
        float   smAct[M_TILE][64];
    } smem;
    __shared__ alignas(16) uint8_t smSFB[2][M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();

    auto swiz_smB = [](int row, int byte_col) -> int {
        int sec = (byte_col >> 4) ^ (row & 7);
        return (sec << 4) | (byte_col & 15);
    };

    auto load_b_stage = [&](int stage, int kc) {
        const int kb0 = kc * 4;
        const int total_u4 = M_TILE * 8;
        for (int u = threadIdx.x; u < total_u4; u += 256) {
            const int mr = u >> 3;
            const int c16 = u & 7;
            const int rid = sm_rids[mr];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rid >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                v = ld_u4_pol(src + c16, el);
            }
            const int sw_c16 = c16 ^ (mr & 7);
            reinterpret_cast<uint4*>(smem.smB[stage][mr])[sw_c16] = v;
        }
        for (int mr = threadIdx.x; mr < M_TILE; mr += 256) {
            const int rid = sm_rids[mr];
            uint32_t sv = 0x7F7F7F7Fu;
            if (rid >= 0) {
                sv = __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
            }
            *reinterpret_cast<uint32_t*>(smSFB[stage][mr]) = sv;
        }
    };

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const bool is_last_m = (m_off + M_TILE >= m_cnt);
        const uint64_t w_pol = is_last_m ? ef : el;

        for (int i = threadIdx.x; i < M_TILE; i += 256) {
            const bool valid = (i < m_valid);
            sm_rids[i] = valid ? expert_rows[p0 + m_off + i] : -1;
            sm_rw[i]   = valid ? __ldg(pair_weights + p0 + m_off + i) : 0.0f;
        }
        __syncthreads();

        float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

        load_b_stage(0, 0);
        uint4 w1v_cur = ld_u4_pol(w_ptr + 0,  w_pol);
        uint4 w3v_cur = ld_u4_pol(w_ptr + 32, w_pol);
        uint32_t sfa4_cur = __ldg(s_ptr);
        __syncthreads();

        for (int kc = 0; kc < k128; ++kc) {
            const int cur = kc & 1;
            const int nxt = cur ^ 1;

            uint4 w1v_nxt, w3v_nxt;
            uint32_t sfa4_nxt = 0x7F7F7F7Fu;
            if (kc + 1 < k128) {
                load_b_stage(nxt, kc + 1);
                w1v_nxt = ld_u4_pol(w_ptr + (kc + 1) * 64 + 0,  w_pol);
                w3v_nxt = ld_u4_pol(w_ptr + (kc + 1) * 64 + 32, w_pol);
                sfa4_nxt = __ldg(s_ptr + (kc + 1) * 16);
            }

            const uint32_t w1a[4] = {w1v_cur.x, w1v_cur.y, w1v_cur.z, w1v_cur.w};
            const uint32_t w3a[4] = {w3v_cur.x, w3v_cur.y, w3v_cur.z, w3v_cur.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                expand_8fp4_to_2regs(w1a[ks], a0, a2);
                expand_8fp4_to_2regs(w3a[ks], a1, a3);
                const uint32_t sfa = (sfa4_cur >> (ks * 8)) & 0xFFu;
                const int b_col = ks * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr = ms * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.smB[cur][mr][swiz_smB(mr, b_col + t * 4)]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.smB[cur][mr][swiz_smB(mr, b_col + 16 + t * 4)]);
                    uint32_t sfb = (t == 0) ? smSFB[cur][mr][ks] : 127u;
                    mma_m16n8k32_e2m1_e4m3(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            w1v_cur = w1v_nxt;
            w3v_cur = w3v_nxt;
            sfa4_cur = sfa4_nxt;
            __syncthreads();
        }

        const int col = warp_id * 8 + g;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr0 = ms * 8 + t * 2 + 0;
            const int mr1 = ms * 8 + t * 2 + 1;
            if (mr0 < m_valid) smem.smAct[mr0][col] = exact1214_swiglu_rw_bf16(d0[ms], d2[ms], sm_rw[mr0]);
            if (mr1 < m_valid) smem.smAct[mr1][col] = exact1214_swiglu_rw_bf16(d1[ms], d3[ms], sm_rw[mr1]);
        }
        __syncthreads();

        const uint64_t act_pol = (m_cnt > M_TILE) ? ef : el;
        const int sub_blk = warp_id >> 2;
        const int w_in_sub = warp_id & 3;
        const int n_blk32 = n_blk_pair * 2 + sub_blk;
        const int col_base = n_blk32 * 32;
        for (int mr = w_in_sub; mr < m_valid; mr += 4) {
            float h = smem.smAct[mr][sub_blk * 32 + lane];
            float amax = fabsf(h);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
            float inv_s = ue8m0_to_inv_float(s_u8);
            __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h, inv_s))));
            const size_t pid = static_cast<size_t>(p0 + m_off + mr);
            st_u8_pol(act_fp8_out + pid * N + col_base + lane, *reinterpret_cast<uint8_t*>(&f8), act_pol);
            if (lane == 0) st_u8_pol(act_scale_out + pid * n_blocks + n_blk32, s_u8, act_pol);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Baseline Reference: Exact-1214 MultiN-W2 + Canonical Gather
// -----------------------------------------------------------------------------
template <int M_SUB, int N_LOOPS>
__global__ void v06_baseline_multin_w2_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    __nv_bfloat16* __restrict__ pair_tile_bf16,
    int N, int n_band_start, bool pin_pair_tile
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int K = 576;
    constexpr int K_STRIDE = 592;
    constexpr int K_BLOCKS = 18;
    constexpr int N_BAND = N_LOOPS * 64;

    const int ei = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int n8 = N >> 3;
    constexpr int OUT_ROWS = (M_SUB >= 2) ? 32 : 16;
    __shared__ alignas(16) uint8_t smA[M_TILE][K_STRIDE];
    __shared__ alignas(16) uint8_t smSFA[M_TILE][20];
    __shared__ alignas(16) __nv_bfloat16 smOut[OUT_ROWS][64];

    const uint64_t evict_first = make_evict_first();
    const uint64_t evict_last  = make_evict_last();
    const uint64_t out_pol     = pin_pair_tile ? evict_last : evict_first;

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const bool is_last_m = (m_off + M_TILE >= m_cnt);
        const uint64_t w_pol = is_last_m ? evict_first : evict_last;

        const int total_u4 = M_TILE * 36;
        for (int u = threadIdx.x; u < total_u4; u += 256) {
            const int mr = u / 36;
            const int c16 = u - mr * 36;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mr < m_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                v = ld_u4_pol(src + c16, evict_last);
            }
            reinterpret_cast<uint4*>(smA[mr])[c16] = v;
        }
        for (int u = threadIdx.x; u < M_TILE * K_BLOCKS; u += 256) {
            const int mr = u / K_BLOCKS;
            const int kb = u - mr * K_BLOCKS;
            smSFA[mr][kb] = (mr < m_valid)
                ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLOCKS + kb)
                : 127u;
        }
        __syncthreads();

        #pragma unroll 1
        for (int nl = 0; nl < N_LOOPS; ++nl) {
            const int n_col_local = nl * 64;
            const int ng = ((n_band_start + n_col_local) >> 3) + warp_id;
            if (ng >= n8) break;

            const size_t ng_glob = static_cast<size_t>(e) * n8 + ng;
            const uint8_t* wptr = w2_n8k32 + ng_glob * kW2NgBytes;
            const uint8_t* sptr = s2_n8k32 + ng_glob * kW2NgScaleBytes;
            const uint4* wptr4 = reinterpret_cast<const uint4*>(wptr);
            const uint32_t* sptr4 = reinterpret_cast<const uint32_t*>(sptr);

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            uint4 wv_cur = ld_u4_pol(wptr4 + lane, w_pol);
            uint32_t s4_cur = (t == 0) ? __ldg(sptr4 + g) : 0x7F7F7F7Fu;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                uint4 wv_nxt;
                uint32_t s4_nxt = 0x7F7F7F7Fu;
                if (kc + 1 < 4) {
                    wv_nxt = ld_u4_pol(wptr4 + (kc + 1) * 32 + lane, w_pol);
                    if (t == 0) s4_nxt = __ldg(sptr4 + (kc + 1) * 8 + g);
                }
                const uint32_t w_arr[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t b0, b1;
                    expand_8fp4_to_2regs(w_arr[ks], b0, b1);
                    const uint32_t sfb = (s4_cur >> (ks * 8)) & 0xFFu;
                    const int kb = kc * 4 + ks;
                    const int a_col = kb * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                        mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                wv_cur = wv_nxt;
                s4_cur = s4_nxt;
            }
            {
                const uint2* wtail = reinterpret_cast<const uint2*>(wptr + 2048);
                uint2 wt = ld_u2_pol(wtail + lane, w_pol);
                uint16_t st = (t == 0) ? __ldg(reinterpret_cast<const uint16_t*>(sptr + 128) + g) : 0x7F7Fu;
                const uint32_t wt_arr[2] = {wt.x, wt.y};
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b0, b1;
                    expand_8fp4_to_2regs(wt_arr[ks], b0, b1);
                    const uint32_t sfb = (st >> (ks * 8)) & 0xFFu;
                    const int kb = 16 + ks;
                    const int a_col = kb * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                        mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            const int lc0 = warp_id * 8 + t * 2;
            constexpr int MS_STEP = (M_SUB >= 2) ? 2 : 1;
            #pragma unroll
            for (int ms0 = 0; ms0 < M_SUB; ms0 += MS_STEP) {
                const int mr_base = ms0 * 16;
                const int m_chunk_valid = min(OUT_ROWS, max(0, m_valid - mr_base));
                if (m_chunk_valid <= 0) break;
                #pragma unroll
                for (int dm = 0; dm < MS_STEP; ++dm) {
                    const int ms = ms0 + dm;
                    const int r0 = dm * 16 + g;
                    const int r1 = r0 + 8;
                    if (r0 < m_chunk_valid) {
                        smOut[r0][lc0 + 0] = __float2bfloat16(d0[ms]);
                        smOut[r0][lc0 + 1] = __float2bfloat16(d1[ms]);
                    }
                    if (r1 < m_chunk_valid) {
                        smOut[r1][lc0 + 0] = __float2bfloat16(d2[ms]);
                        smOut[r1][lc0 + 1] = __float2bfloat16(d3[ms]);
                    }
                }
                __syncthreads();
                const int out_u4 = m_chunk_valid * 8;
                if (threadIdx.x < out_u4) {
                    const int mr = threadIdx.x >> 3;
                    const int c8 = threadIdx.x & 7;
                    const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr_base + mr);
                    uint4 v = reinterpret_cast<const uint4*>(smOut[mr])[c8];
                    uint4* dst = reinterpret_cast<uint4*>(
                        pair_tile_bf16 + pair_idx * N_BAND + n_col_local);
                    st_u4_pol(dst + c8, v, out_pol);
                }
                __syncthreads();
            }
        }
    }
}

template <int N_BAND, int WARPS_PER_TOK = 1>
__global__ void v06_baseline_gather_band_kernel(
    const __nv_bfloat16* __restrict__ pair_tile_bf16,
    const int32_t* __restrict__ tok_pair_idx,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int n_band_start
) {
    constexpr int VEC_PER_ROW = N_BAND / 8;
    const int warp_glob = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = warp_glob / WARPS_PER_TOK;
    if (m >= M) return;
    const int w_in_tok = warp_glob - m * WARPS_PER_TOK;
    const int lane = threadIdx.x & 31;

    int32_t pid[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        pid[k] = __ldg(tok_pair_idx + static_cast<size_t>(m) * 6 + k);
    }

    const uint64_t ef = make_evict_first();
    for (int v = w_in_tok * 32 + lane; v < VEC_PER_ROW; v += WARPS_PER_TOK * 32) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const uint4* src = reinterpret_cast<const uint4*>(
                pair_tile_bf16 + static_cast<size_t>(pid[k]) * N_BAND) + v;
            uint4 raw = ld_u4_pol(src, ef);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], __bfloat162float(b[j]));
        }
        uint4 out_u4;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(acc[j]);
        uint4* dst = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<size_t>(m) * N + n_band_start) + v;
        *dst = out_u4;
    }
}

// =============================================================================
// ASTRA #G BREAKTHROUGH #1: LEAN M-TILE MULTIN + TOKEN-CHUNKED COLLISION-AWARE W2
// =============================================================================
static constexpr uint32_t kMetaCollBit  = 1u << 31;
static constexpr uint32_t kMetaFirstBit = 1u << 30;
static constexpr uint32_t kMetaLastBit  = 1u << 29;
static constexpr uint32_t kMetaIdxMask  = (1u << 29) - 1u;

struct alignas(8) CollTask {
    uint32_t tok_local_flags; // bits 0..29 = tok_local (tok - tok_base), bit 30 = is_first, bit 31 = is_last
    uint32_t slot_and_mult;   // bits 0..27 = slot_start, bits 28..31 = mult (2..6)
};

// Zero-copy Token-Chunked M-Tile descriptor!
// Because expert rows in act_fp8 are sorted by ascending token ID, each token chunk
// `[tok_base, tok_end)` is a contiguous range `[p_start, p_start + m_valid)` inside `act_fp8`!
struct alignas(8) WaveMTile {
    uint32_t ei_and_meta; // bits 0..15 = ei, bits 16..23 = m_valid (1..64), bit 31 = is_last_mtile_of_expert
    int32_t  p_start;     // absolute pair index in act_fp8 / pair_meta!
};

// Core Lean MultiN Collision-Aware W2 Tile (76-80 regs, 0 spills, 1 sync/32 rows via smOut[2][32][64]!)
template <int M_SUB, int N_LOOPS, bool USE_CG>
__device__ __forceinline__ void run_lean_coll_w2_tile(
    int ei, int p_start, int m_valid, bool is_last_mtile,
    int n_sub_col_local, bool is_last_nsub, int tok_base,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ pair_meta,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    float* __restrict__ acc_fp32,       // [M_chunk, n_band_width]
    __nv_bfloat16* __restrict__ coll_buf, // [max_wave_slots, n_band_width]
    __nv_bfloat16* __restrict__ out_bf16, // [M_total, N]
    int N, int n_band_start, int n_band_width,
    uint8_t (&smA)[M_SUB * 16][592],
    uint8_t (&smSFA)[M_SUB * 16][20],
    __nv_bfloat16 (&smOut)[2][32][64],
    uint32_t (&sm_meta)[M_SUB * 16],
    uint64_t ef, uint64_t el
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int K = 576;
    constexpr int K_BLOCKS = 18;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int e = active_exp[ei];
    const int n8 = N >> 3;
    const uint64_t act_pol = is_last_nsub ? ef : el;
    const uint64_t w_pol   = is_last_mtile ? ef : el;

    const int total_u4 = M_TILE * 36;
    for (int u = threadIdx.x; u < total_u4; u += 256) {
        const int mr = u / 36;
        const int c16 = u - mr * 36;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (mr < m_valid) {
            const uint4* src = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(p_start + mr) * K);
            v = ld_u4_pol(src + c16, act_pol);
        }
        reinterpret_cast<uint4*>(smA[mr])[c16] = v;
    }
    for (int u = threadIdx.x; u < M_TILE * K_BLOCKS; u += 256) {
        const int mr = u / K_BLOCKS;
        const int kb = u - mr * K_BLOCKS;
        smSFA[mr][kb] = (mr < m_valid)
            ? __ldg(act_scale + static_cast<size_t>(p_start + mr) * K_BLOCKS + kb)
            : 127u;
    }
    if (threadIdx.x < M_TILE) {
        sm_meta[threadIdx.x] = (threadIdx.x < m_valid)
            ? __ldg(pair_meta + p_start + threadIdx.x)
            : 0u;
    }
    __syncthreads();

    const int lc0 = warp_id * 8 + t * 2;
    const int rA = threadIdx.x >> 4; // 0..15
    const int c4 = threadIdx.x & 15; // 0..15
    int buf_idx = 0;

    #pragma unroll 1
    for (int nl = 0; nl < N_LOOPS; ++nl) {
        const int n_col_local = n_sub_col_local + nl * 64;
        const int ng = ((n_band_start + n_col_local) >> 3) + warp_id;
        if (ng >= n8) break;

        const size_t ng_glob = static_cast<size_t>(e) * n8 + ng;
        const uint8_t* wptr = w2_n8k32 + ng_glob * kW2NgBytes;
        const uint8_t* sptr = s2_n8k32 + ng_glob * kW2NgScaleBytes;
        const uint4* wptr4 = reinterpret_cast<const uint4*>(wptr);
        const uint32_t* sptr4 = reinterpret_cast<const uint32_t*>(sptr);

        float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

        uint4 wv_cur = ld_u4_pol(wptr4 + lane, w_pol);
        uint32_t s4_cur = (t == 0) ? __ldg(sptr4 + g) : 0x7F7F7F7Fu;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint4 wv_nxt;
            uint32_t s4_nxt = 0x7F7F7F7Fu;
            if (kc + 1 < 4) {
                wv_nxt = ld_u4_pol(wptr4 + (kc + 1) * 32 + lane, w_pol);
                if (t == 0) s4_nxt = __ldg(sptr4 + (kc + 1) * 8 + g);
            }
            const uint32_t w_arr[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0, b1;
                expand_8fp4_to_2regs(w_arr[ks], b0, b1);
                const uint32_t sfb = (s4_cur >> (ks * 8)) & 0xFFu;
                const int kb = kc * 4 + ks;
                const int a_col = kb * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                    uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                    mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            wv_cur = wv_nxt;
            s4_cur = s4_nxt;
        }
        {
            const uint2* wtail = reinterpret_cast<const uint2*>(wptr + 2048);
            uint2 wt = ld_u2_pol(wtail + lane, w_pol);
            uint16_t st = (t == 0) ? __ldg(reinterpret_cast<const uint16_t*>(sptr + 128) + g) : 0x7F7Fu;
            const uint32_t wt_arr[2] = {wt.x, wt.y};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b0, b1;
                expand_8fp4_to_2regs(wt_arr[ks], b0, b1);
                const uint32_t sfb = (st >> (ks * 8)) & 0xFFu;
                const int kb = 16 + ks;
                const int a_col = kb * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                    uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                    mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }

        // Double-buffered smOut[2][32][64]: ONLY 1 __syncthreads() per 32 rows, ZERO trailing sync!
        const int col_in_band = n_col_local + c4 * 4;
        #pragma unroll
        for (int ms0 = 0; ms0 < M_SUB; ms0 += 2) {
            const int mr_base = ms0 * 16;
            const int m_chunk_valid = min(32, max(0, m_valid - mr_base));
            if (m_chunk_valid <= 0) break;
            const int buf = buf_idx & 1;
            buf_idx ^= 1;

            #pragma unroll
            for (int dm = 0; dm < 2; ++dm) {
                const int ms = ms0 + dm;
                const int r0 = dm * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < m_chunk_valid) {
                    smOut[buf][r0][lc0 + 0] = __float2bfloat16(d0[ms]);
                    smOut[buf][r0][lc0 + 1] = __float2bfloat16(d1[ms]);
                }
                if (r1 < m_chunk_valid) {
                    smOut[buf][r1][lc0 + 0] = __float2bfloat16(d2[ms]);
                    smOut[buf][r1][lc0 + 1] = __float2bfloat16(d3[ms]);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                const int rr = dr * 16 + rA;
                if (rr < m_chunk_valid) {
                    const uint32_t m = sm_meta[mr_base + rr];
                    const uint32_t idx = m & kMetaIdxMask; // tok_local (fast) OR coll_slot (coll)
                    const uint2 raw = reinterpret_cast<const uint2*>(smOut[buf][rr])[c4];
                    if (m & kMetaCollBit) {
                        uint2* dst = reinterpret_cast<uint2*>(
                            coll_buf + static_cast<size_t>(idx) * n_band_width + col_in_band);
                        st_u2_acc_pol<USE_CG>(dst, raw, el);
                    } else {
                        float4 add = bf16x4_to_f4(raw);
                        float4* accPtr = reinterpret_cast<float4*>(
                            acc_fp32 + static_cast<size_t>(idx) * n_band_width + col_in_band);
                        const bool is_first = (m & kMetaFirstBit) != 0u;
                        const bool is_last  = (m & kMetaLastBit)  != 0u;
                        float4 res;
                        if (is_first) {
                            res = make_float4(clean_first_fp32(add.x), clean_first_fp32(add.y),
                                              clean_first_fp32(add.z), clean_first_fp32(add.w));
                        } else {
                            float4 cur = ld_f4_pol<USE_CG>(accPtr, is_last ? ef : el);
                            res = make_float4(__fadd_rn(cur.x, add.x), __fadd_rn(cur.y, add.y),
                                              __fadd_rn(cur.z, add.z), __fadd_rn(cur.w, add.w));
                        }
                        if (is_last) {
                            const size_t tok_glob = static_cast<size_t>(tok_base) + idx;
                            uint2* outPtr = reinterpret_cast<uint2*>(
                                out_bf16 + tok_glob * N + n_band_start + col_in_band);
                            st_u2_acc_pol<USE_CG>(outPtr, f4_to_bf16x4(res), ef);
                        } else {
                            st_f4_pol<USE_CG>(accPtr, res, el);
                        }
                    }
                }
            }
        }
    }
}

// Variant A: CUDA-Graphed Wave-Scheduled Lean MultiN CollW2 (76-80 regs, 0 spills!)
template <int M_SUB, int N_LOOPS>
__global__ __launch_bounds__(256, 2) void v06_lean_coll_w2_wave_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ pair_meta,
    const WaveMTile* __restrict__ wave_mtiles,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    float* __restrict__ acc_fp32,
    __nv_bfloat16* __restrict__ coll_buf,
    __nv_bfloat16* __restrict__ out_bf16,
    int tok_base, int N, int n_band_start, int n_band_width
) {
    constexpr int M_TILE = M_SUB * 16;
    __shared__ alignas(16) uint8_t smA[M_TILE][592];
    __shared__ alignas(16) uint8_t smSFA[M_TILE][20];
    __shared__ alignas(16) __nv_bfloat16 smOut[2][32][64];
    __shared__ alignas(16) uint32_t sm_meta[M_TILE];

    const WaveMTile wm = wave_mtiles[blockIdx.x];
    const int ei = static_cast<int>(wm.ei_and_meta & 0xFFFFu);
    const int m_valid = static_cast<int>((wm.ei_and_meta >> 16) & 0xFFu);
    const bool is_last_mtile = (wm.ei_and_meta & 0x80000000u) != 0u;
    const int n_sub_col_local = blockIdx.y * (N_LOOPS * 64);
    const bool is_last_nsub = (blockIdx.y + 1 == gridDim.y);

    run_lean_coll_w2_tile<M_SUB, N_LOOPS, false>(
        ei, wm.p_start, m_valid, is_last_mtile, n_sub_col_local, is_last_nsub, tok_base,
        act_fp8, act_scale, active_exp, pair_meta,
        w2_n8k32, s2_n8k32, acc_fp32, coll_buf, out_bf16,
        N, n_band_start, n_band_width,
        smA, smSFA, smOut, sm_meta,
        make_evict_first(), make_evict_last());
}

// 128-bit Vectorized (`uint4` = 8 BF16s = 2x `float4`) Ascending-ID Wave Collision Reducer!
template <bool USE_CG>
__device__ __forceinline__ void run_wave_coll_reduce_vec8(
    const CollTask* __restrict__ tasks,
    int num_tasks,
    const __nv_bfloat16* __restrict__ coll_buf,
    float* __restrict__ acc_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    int tok_base, int N, int n_band_start, int n_band_width,
    uint64_t ef, uint64_t el
) {
    const int vec8_per_tok = n_band_width >> 3; // 8 elems/thread (128-bit coalesced!)
    const int total_vec8 = num_tasks * vec8_per_tok;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec8; idx += stride) {
        const int ti = idx / vec8_per_tok;
        const int c8 = idx - ti * vec8_per_tok;
        const CollTask ct = tasks[ti];
        const uint32_t tok_loc = ct.tok_local_flags & 0x3FFFFFFFu;
        const bool is_first = (ct.tok_local_flags & (1u << 30)) != 0u;
        const bool is_last  = (ct.tok_local_flags & (1u << 31)) != 0u;
        const uint32_t slot_start = ct.slot_and_mult & 0x0FFFFFFFu;
        const uint32_t mult = ct.slot_and_mult >> 28;
        const int col_in_band = c8 * 8;

        float4* accPtr = reinterpret_cast<float4*>(
            acc_fp32 + static_cast<size_t>(tok_loc) * n_band_width + col_in_band);
        float4 a0 = is_first ? make_float4(0, 0, 0, 0) : ld_f4_pol<USE_CG>(accPtr + 0, is_last ? ef : el);
        float4 a1 = is_first ? make_float4(0, 0, 0, 0) : ld_f4_pol<USE_CG>(accPtr + 1, is_last ? ef : el);

        // Strictly ascending expert-ID order (slots [slot_start .. slot_start + mult - 1])!
        for (uint32_t s = 0; s < mult; ++s) {
            const uint4* src = reinterpret_cast<const uint4*>(
                coll_buf + static_cast<size_t>(slot_start + s) * n_band_width + col_in_band);
            uint4 raw = ld_u4_acc_pol<USE_CG>(src, ef);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            a0.x = __fadd_rn(a0.x, __bfloat162float(b[0]));
            a0.y = __fadd_rn(a0.y, __bfloat162float(b[1]));
            a0.z = __fadd_rn(a0.z, __bfloat162float(b[2]));
            a0.w = __fadd_rn(a0.w, __bfloat162float(b[3]));
            a1.x = __fadd_rn(a1.x, __bfloat162float(b[4]));
            a1.y = __fadd_rn(a1.y, __bfloat162float(b[5]));
            a1.z = __fadd_rn(a1.z, __bfloat162float(b[6]));
            a1.w = __fadd_rn(a1.w, __bfloat162float(b[7]));
        }

        if (is_last) {
            uint4 out_u4;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u4);
            ob[0] = __float2bfloat16(a0.x); ob[1] = __float2bfloat16(a0.y);
            ob[2] = __float2bfloat16(a0.z); ob[3] = __float2bfloat16(a0.w);
            ob[4] = __float2bfloat16(a1.x); ob[5] = __float2bfloat16(a1.y);
            ob[6] = __float2bfloat16(a1.z); ob[7] = __float2bfloat16(a1.w);
            const size_t tok_glob = static_cast<size_t>(tok_base) + tok_loc;
            uint4* outPtr = reinterpret_cast<uint4*>(
                out_bf16 + tok_glob * N + n_band_start + col_in_band);
            st_u4_acc_pol<USE_CG>(outPtr, out_u4, ef);
        } else {
            st_f4_pol<USE_CG>(accPtr + 0, a0, el);
            st_f4_pol<USE_CG>(accPtr + 1, a1, el);
        }
    }
}

__global__ void v06_coll_reduce_wave_kernel(
    const CollTask* __restrict__ tasks,
    int num_tasks,
    const __nv_bfloat16* __restrict__ coll_buf,
    float* __restrict__ acc_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    int tok_base, int N, int n_band_start, int n_band_width
) {
    run_wave_coll_reduce_vec8<false>(
        tasks, num_tasks, coll_buf, acc_fp32, out_bf16,
        tok_base, N, n_band_start, n_band_width,
        make_evict_first(), make_evict_last());
}

// Variant B: Cooperative Persistent All-Bands Wave-Fused Lean MultiN CollW2 (1 LAUNCH/chunk!)
template <int M_SUB, int N_LOOPS>
__global__ __launch_bounds__(256, 2) void v06_lean_coll_w2_coop_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ pair_meta,
    const int32_t* __restrict__ wave_mtile_offs,
    const WaveMTile* __restrict__ all_mtiles,
    const int32_t* __restrict__ wave_coll_offs,
    const CollTask* __restrict__ all_coll_tasks,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    float* __restrict__ acc_fp32,
    __nv_bfloat16* __restrict__ coll_buf,
    __nv_bfloat16* __restrict__ out_bf16,
    int tok_base, int num_waves, int N, int n_band_width
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int SUB_W = N_LOOPS * 64;
    __shared__ alignas(16) uint8_t smA[M_TILE][592];
    __shared__ alignas(16) uint8_t smSFA[M_TILE][20];
    __shared__ alignas(16) __nv_bfloat16 smOut[2][32][64];
    __shared__ alignas(16) uint32_t sm_meta[M_TILE];

    cg::grid_group grid = cg::this_grid();
    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const int n_bands = N / n_band_width;
    const int n_sub_bands = n_band_width / SUB_W;

    for (int band = 0; band < n_bands; ++band) {
        const int n_band_start = band * n_band_width;
        for (int w = 0; w < num_waves; ++w) {
            const int m0 = wave_mtile_offs[w];
            const int m1 = wave_mtile_offs[w + 1];
            const int n_mtiles = m1 - m0;
            const int total_jobs = n_mtiles * n_sub_bands;

            for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
                const int sub = job / n_mtiles;
                const int mi  = job - sub * n_mtiles;
                const WaveMTile wm = all_mtiles[m0 + mi];
                const int ei = static_cast<int>(wm.ei_and_meta & 0xFFFFu);
                const int m_valid = static_cast<int>((wm.ei_and_meta >> 16) & 0xFFu);
                const bool is_last_mtile = (wm.ei_and_meta & 0x80000000u) != 0u;
                run_lean_coll_w2_tile<M_SUB, N_LOOPS, true>(
                    ei, wm.p_start, m_valid, is_last_mtile,
                    sub * SUB_W, (sub + 1 == n_sub_bands), tok_base,
                    act_fp8, act_scale, active_exp, pair_meta,
                    w2_n8k32, s2_n8k32, acc_fp32, coll_buf, out_bf16,
                    N, n_band_start, n_band_width,
                    smA, smSFA, smOut, sm_meta, ef, el);
            }

            const int c0 = wave_coll_offs[w];
            const int c1 = wave_coll_offs[w + 1];
            const int num_coll = c1 - c0;
            const bool more_work = (w + 1 < num_waves) || (band + 1 < n_bands);

            if (num_coll > 0) {
                grid.sync();
                run_wave_coll_reduce_vec8<true>(
                    all_coll_tasks + c0, num_coll, coll_buf, acc_fp32, out_bf16,
                    tok_base, N, n_band_start, n_band_width, ef, el);
                if (more_work) grid.sync();
            } else if (more_work) {
                grid.sync();
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Independent Host CPU Ascending-ID FP32 Accumulation Reference
// -----------------------------------------------------------------------------
static inline uint16_t host_float_to_bf16_bits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

static inline float host_bf16_bits_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}

static void host_ref_cpu_ascending_fp32_from_pairs(
    int M, int K_in,
    const std::vector<int32_t>& h_tok_pair,
    const uint16_t* h_all_pair_bf16,
    std::vector<uint16_t>& out_bf16_bits
) {
    out_bf16_bits.resize(static_cast<size_t>(M) * K_in);
    const int n_threads = std::min(16, std::max(1, M));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int m = tid; m < M; m += n_threads) {
                int p[6];
                for (int k = 0; k < 6; ++k) p[k] = h_tok_pair[m * 6 + k];
                uint16_t* dst = out_bf16_bits.data() + static_cast<size_t>(m) * K_in;
                for (int c = 0; c < K_in; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < 6; ++k) {
                        acc += host_bf16_bits_to_float(h_all_pair_bf16[static_cast<size_t>(p[k]) * K_in + c]);
                    }
                    dst[c] = host_float_to_bf16_bits(acc);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
}

// -----------------------------------------------------------------------------
// Routing Pack (UniformRandom realistic top-6 & ForcedWorstCase 6-way collisions)
// -----------------------------------------------------------------------------
enum class RoutingMode { UniformRandom, ForcedWorstCase, UniformPlusForced64 };

struct RoutingPack {
    int M = 0, E_active = 0, total_pairs = 0;
    std::vector<int32_t> h_active, h_offs, h_rows, h_tok_pair, h_tok_exp;
    std::vector<float> h_tok_w, h_pair_w;
    int32_t *d_active = nullptr, *d_offs = nullptr, *d_rows = nullptr, *d_tok_pair = nullptr;
    float *d_pair_w = nullptr;

    void init(int M_, int E_active_, RoutingMode mode, uint32_t seed = 0xCAFEBABEu) {
        M = M_; E_active = E_active_; total_pairs = M * 6;
        h_active.resize(E_active);
        for (int i = 0; i < E_active; ++i) h_active[i] = i;

        static constexpr float kUnequalW[6] = {0.31f, 0.23f, 0.17f, 0.13f, 0.10f, 0.06f};
        std::vector<std::vector<std::pair<int, float>>> exp_toks(E_active);
        h_tok_exp.resize(total_pairs);
        h_tok_w.resize(total_pairs);
        h_tok_pair.resize(total_pairs);

        uint32_t rng = seed;
        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<int, float>> picked;
            picked.reserve(6);

            bool force_collision = (mode == RoutingMode::ForcedWorstCase)
                                || (mode == RoutingMode::UniformPlusForced64 && m < 64);
            if (force_collision) {
                int pat = m & 7;
                int ids[6];
                int base_mid = std::min(E_active - 6, 12 * ((m / 8) % std::max(1, E_active / 12)));
                if (pat == 0) { for (int k = 0; k < 6; ++k) ids[k] = k; }
                else if (pat == 1) { for (int k = 0; k < 6; ++k) ids[k] = base_mid + k; }
                else if (pat == 2) { for (int k = 0; k < 5; ++k) ids[k] = k; ids[5] = E_active - 1; }
                else if (pat == 3) { ids[0]=0; ids[1]=1; ids[2]=2; ids[3]=3; ids[4]=E_active-2; ids[5]=E_active-1; }
                else if (pat == 4) { ids[0]=0; ids[1]=1; ids[2]=2; ids[3]=std::min(E_active-3,12); ids[4]=std::min(E_active-2,13); ids[5]=std::min(E_active-1,14); }
                else if (pat == 5) { ids[0]=0; ids[1]=1; ids[2]=std::min(E_active-4,24); ids[3]=std::min(E_active-3,25); ids[4]=E_active-2; ids[5]=E_active-1; }
                else if (pat == 6) { ids[0]=0; int b=std::min(E_active-5,24); ids[1]=b; ids[2]=b+1; ids[3]=b+2; ids[4]=b+3; ids[5]=E_active-1; }
                else { for (int k = 0; k < 6; ++k) ids[k] = (k * (E_active / 6) + (m % 5)) % E_active; }
                for (int k = 0; k < 6; ++k) {
                    int cand = ids[k];
                    bool dup = true;
                    while (dup) {
                        dup = false;
                        for (auto& pr : picked) if (pr.first == cand) { dup = true; cand = (cand + 1) % E_active; break; }
                    }
                    picked.push_back({cand, kUnequalW[(m + k) % 6]});
                }
            } else {
                for (int k = 0; k < 6; ++k) {
                    int cand;
                    bool dup;
                    do {
                        rng = splitmix32(rng + 1u);
                        cand = static_cast<int>(rng % static_cast<uint32_t>(E_active));
                        dup = false;
                        for (auto& pr : picked) if (pr.first == cand) { dup = true; break; }
                    } while (dup);
                    picked.push_back({cand, kUnequalW[(m + k) % 6]});
                }
            }

            std::sort(picked.begin(), picked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int k = 0; k < 6; ++k) {
                h_tok_exp[m * 6 + k] = picked[k].first;
                h_tok_w[m * 6 + k] = picked[k].second;
                exp_toks[picked[k].first].push_back({m, picked[k].second});
            }
        }

        h_offs.assign(E_active + 1, 0);
        h_rows.reserve(total_pairs);
        h_pair_w.reserve(total_pairs);
        std::vector<int> tok_fill(M, 0);
        for (int ei = 0; ei < E_active; ++ei) {
            h_offs[ei] = static_cast<int32_t>(h_rows.size());
            for (const auto& pr : exp_toks[ei]) {
                int pid = static_cast<int>(h_rows.size());
                h_rows.push_back(pr.first);
                h_pair_w.push_back(pr.second);
                h_tok_pair[pr.first * 6 + tok_fill[pr.first]++] = pid;
            }
        }
        h_offs[E_active] = static_cast<int32_t>(h_rows.size());

        CUDA_CHECK(cudaMalloc(&d_active, E_active * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_offs, (E_active + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rows, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok_pair, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_active, h_active.data(), E_active * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), (E_active + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rows, h_rows.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tok_pair, h_tok_pair.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_w, h_pair_w.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_active); cudaFree(d_offs); cudaFree(d_rows);
        cudaFree(d_tok_pair); cudaFree(d_pair_w);
    }
};

// -----------------------------------------------------------------------------
// Zero-Copy Token-Chunked Wave Plan Builder (supports 1 or 2+ token chunks!)
// -----------------------------------------------------------------------------
struct ChunkWavePlan {
    int tok_base = 0, tok_cnt = 0;
    int num_waves = 0;
    int max_wave_slots = 0;
    int total_coll_pairs = 0;

    std::vector<int32_t> h_wave_mtile_offs;
    std::vector<WaveMTile> h_mtiles;
    std::vector<int32_t> h_wave_coll_offs;
    std::vector<CollTask> h_coll_tasks;

    int32_t *d_wave_mtile_offs = nullptr, *d_wave_coll_offs = nullptr;
    WaveMTile *d_mtiles = nullptr;
    CollTask *d_coll_tasks = nullptr;

    void upload() {
        CUDA_CHECK(cudaMalloc(&d_wave_mtile_offs, (num_waves + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mtiles, std::max<size_t>(1, h_mtiles.size()) * sizeof(WaveMTile)));
        CUDA_CHECK(cudaMalloc(&d_wave_coll_offs, (num_waves + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_coll_tasks, std::max<size_t>(1, h_coll_tasks.size()) * sizeof(CollTask)));
        CUDA_CHECK(cudaMemcpy(d_wave_mtile_offs, h_wave_mtile_offs.data(), (num_waves + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!h_mtiles.empty()) CUDA_CHECK(cudaMemcpy(d_mtiles, h_mtiles.data(), h_mtiles.size() * sizeof(WaveMTile), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wave_coll_offs, h_wave_coll_offs.data(), (num_waves + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!h_coll_tasks.empty()) CUDA_CHECK(cudaMemcpy(d_coll_tasks, h_coll_tasks.data(), h_coll_tasks.size() * sizeof(CollTask), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_wave_mtile_offs); cudaFree(d_mtiles);
        cudaFree(d_wave_coll_offs); cudaFree(d_coll_tasks);
    }
};

struct MultiChunkWavePlan {
    int num_waves = 0, num_chunks = 1, m_tile = 64;
    double coll_pair_pct = 0.0, build_ms = 0.0;
    int max_wave_slots = 0;
    std::vector<ChunkWavePlan> chunks;
    std::vector<uint32_t> h_pair_meta;
    uint32_t *d_pair_meta = nullptr;

    void build(const RoutingPack& rp, int W, int m_tile_, int n_chunks_) {
        auto t0 = std::chrono::steady_clock::now();
        num_waves = W; m_tile = m_tile_; num_chunks = n_chunks_;
        chunks.resize(num_chunks);
        h_pair_meta.assign(rp.total_pairs, 0u);

        std::vector<int> exp_wave(rp.E_active, 0);
        for (int w = 0; w < W; ++w) {
            int e0 = (w * rp.E_active) / W;
            int e1 = ((w + 1) * rp.E_active) / W;
            for (int e = e0; e < e1; ++e) exp_wave[e] = w;
        }

        int total_coll_pairs = 0;
        max_wave_slots = 0;
        for (int ch = 0; ch < num_chunks; ++ch) {
            ChunkWavePlan& cp = chunks[ch];
            cp.num_waves = W;
            cp.tok_base = (ch * rp.M) / num_chunks;
            const int tok_end = ((ch + 1) * rp.M) / num_chunks;
            cp.tok_cnt = tok_end - cp.tok_base;

            // Build contiguous M-tiles for each expert restricted to tokens [tok_base, tok_end)!
            cp.h_wave_mtile_offs.resize(W + 1);
            cp.h_mtiles.clear();
            for (int w = 0; w < W; ++w) {
                int e0 = (w * rp.E_active) / W;
                int e1 = ((w + 1) * rp.E_active) / W;
                cp.h_wave_mtile_offs[w] = static_cast<int32_t>(cp.h_mtiles.size());
                for (int e = e0; e < e1; ++e) {
                    int p0 = rp.h_offs[e], p1 = rp.h_offs[e + 1];
                    // Expert rows are sorted by ascending token ID -> binary search slice [ps, pe)!
                    const int32_t* rbeg = rp.h_rows.data() + p0;
                    const int32_t* rend = rp.h_rows.data() + p1;
                    int ps = p0 + static_cast<int>(std::lower_bound(rbeg, rend, cp.tok_base) - rbeg);
                    int pe = p0 + static_cast<int>(std::lower_bound(rbeg, rend, tok_end) - rbeg);
                    for (int p = ps; p < pe; p += m_tile) {
                        int mv = std::min(m_tile, pe - p);
                        bool is_last = (p + mv >= pe);
                        WaveMTile wm;
                        wm.ei_and_meta = static_cast<uint32_t>(e)
                                       | (static_cast<uint32_t>(mv) << 16)
                                       | (is_last ? 0x80000000u : 0u);
                        wm.p_start = p;
                        cp.h_mtiles.push_back(wm);
                    }
                }
            }
            cp.h_wave_mtile_offs[W] = static_cast<int32_t>(cp.h_mtiles.size());

            std::vector<std::vector<CollTask>> wave_tasks(W);
            std::vector<int> wave_slots(W, 0);
            cp.total_coll_pairs = 0;
            for (int m = cp.tok_base; m < tok_end; ++m) {
                const uint32_t tok_loc = static_cast<uint32_t>(m - cp.tok_base);
                int k = 0;
                while (k < 6) {
                    int w = exp_wave[rp.h_tok_exp[m * 6 + k]];
                    int k_end = k + 1;
                    while (k_end < 6 && exp_wave[rp.h_tok_exp[m * 6 + k_end]] == w) ++k_end;
                    int mult = k_end - k;
                    bool is_first = (k == 0);
                    bool is_last  = (k_end == 6);
                    if (mult == 1) {
                        uint32_t meta = tok_loc;
                        if (is_first) meta |= kMetaFirstBit;
                        if (is_last)  meta |= kMetaLastBit;
                        h_pair_meta[rp.h_tok_pair[m * 6 + k]] = meta;
                    } else {
                        uint32_t slot_start = static_cast<uint32_t>(wave_slots[w]);
                        wave_slots[w] += mult;
                        cp.total_coll_pairs += mult;
                        for (int s = 0; s < mult; ++s) {
                            int pid = rp.h_tok_pair[m * 6 + k + s];
                            h_pair_meta[pid] = kMetaCollBit | (slot_start + static_cast<uint32_t>(s));
                        }
                        CollTask ct;
                        ct.tok_local_flags = tok_loc
                                           | (is_first ? (1u << 30) : 0u)
                                           | (is_last  ? (1u << 31) : 0u);
                        ct.slot_and_mult = slot_start | (static_cast<uint32_t>(mult) << 28);
                        wave_tasks[w].push_back(ct);
                    }
                    k = k_end;
                }
            }

            cp.h_wave_coll_offs.resize(W + 1);
            cp.h_coll_tasks.clear();
            cp.max_wave_slots = 0;
            for (int w = 0; w < W; ++w) {
                cp.h_wave_coll_offs[w] = static_cast<int32_t>(cp.h_coll_tasks.size());
                cp.max_wave_slots = std::max(cp.max_wave_slots, wave_slots[w]);
                cp.h_coll_tasks.insert(cp.h_coll_tasks.end(), wave_tasks[w].begin(), wave_tasks[w].end());
            }
            cp.h_wave_coll_offs[W] = static_cast<int32_t>(cp.h_coll_tasks.size());
            total_coll_pairs += cp.total_coll_pairs;
            max_wave_slots = std::max(max_wave_slots, cp.max_wave_slots);
        }

        coll_pair_pct = 100.0 * double(total_coll_pairs) / double(rp.total_pairs);
        auto t1 = std::chrono::steady_clock::now();
        build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        CUDA_CHECK(cudaMalloc(&d_pair_meta, rp.total_pairs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_pair_meta, h_pair_meta.data(), rp.total_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        for (auto& cp : chunks) cp.upload();
    }

    void destroy() {
        cudaFree(d_pair_meta);
        for (auto& cp : chunks) cp.destroy();
    }
};

static void check_exact_bf16_bits(
    const char* tag,
    const __nv_bfloat16* d_out_bf16,
    const std::vector<uint16_t>& ref_bits,
    int M, int K_in
) {
    std::vector<uint16_t> got(static_cast<size_t>(M) * K_in);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out_bf16, got.size() * 2, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    double max_abs = 0.0;
    size_t first_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref_bits[i]) {
            if (diffs == 0) first_idx = i;
            diffs++;
            double d = std::abs(double(host_bf16_bits_to_float(got[i]))
                              - double(host_bf16_bits_to_float(ref_bits[i])));
            max_abs = std::max(max_abs, d);
        }
    }
    std::printf("  [VERIFY %-44s] bf16_bit_diffs = %zu / %zu | max_abs = %.3e (%s)\n",
                tag, diffs, got.size(), max_abs, (diffs == 0) ? "0-ULP EXACT PASS!!" : "FAIL!!");
    if (diffs != 0) {
        int row = static_cast<int>(first_idx / K_in);
        int col = static_cast<int>(first_idx % K_in);
        std::fprintf(stderr, "ERROR: First diff at (row=%d, col=%d): got=0x%04X vs ref=0x%04X\n",
                     row, col, got[first_idx], ref_bits[first_idx]);
        std::exit(1);
    }
}

// -----------------------------------------------------------------------------
// Launchers & Benchmark Runners
// -----------------------------------------------------------------------------
template <int M_SUB, int N_BAND>
static void launch_baseline_w2g(
    cudaStream_t st, const RoutingPack& rp,
    const uint8_t* d_act_fp8, const uint8_t* d_act_sc,
    const uint8_t* d_w2_n8, const uint8_t* d_s2_n8,
    __nv_bfloat16* d_pair_tile, __nv_bfloat16* d_out_bf16
) {
    constexpr int K_in = 5120;
    constexpr int N_LOOPS = N_BAND / 64;
    constexpr int GATH_WPT = (N_BAND >= 2048) ? 4 : ((N_BAND >= 1024) ? 2 : 1);
    const int n_bands = K_in / N_BAND;
    const int gather_blocks = (rp.M * GATH_WPT + 7) / 8;
    const bool pin_pair_tile = (static_cast<size_t>(rp.total_pairs) * N_BAND * 2ull <= 20ull * 1024 * 1024);

    for (int b = 0; b < n_bands; ++b) {
        const int nb_start = b * N_BAND;
        v06_baseline_multin_w2_kernel<M_SUB, N_LOOPS><<<rp.E_active, 256, 0, st>>>(
            d_act_fp8, d_act_sc, rp.d_offs, rp.d_active,
            d_w2_n8, d_s2_n8, d_pair_tile, K_in, nb_start, pin_pair_tile);
        v06_baseline_gather_band_kernel<N_BAND, GATH_WPT><<<gather_blocks, 256, 0, st>>>(
            d_pair_tile, rp.d_tok_pair, d_out_bf16, rp.M, K_in, nb_start);
    }
}

template <int M_SUB>
static void build_cpu_ascending_fp32_ref(
    const RoutingPack& rp,
    const uint8_t* d_act_fp8, const uint8_t* d_act_sc,
    const uint8_t* d_w2_n8, const uint8_t* d_s2_n8,
    __nv_bfloat16* d_pair_tile,
    std::vector<uint16_t>& out_cpu_ref_bits
) {
    constexpr int K_in = 5120, NB = 512;
    std::vector<uint16_t> h_all_pairs(static_cast<size_t>(rp.total_pairs) * K_in);
    std::vector<uint16_t> h_band(static_cast<size_t>(rp.total_pairs) * NB);
    for (int b = 0; b < K_in / NB; ++b) {
        v06_baseline_multin_w2_kernel<M_SUB, NB / 64><<<rp.E_active, 256>>>(
            d_act_fp8, d_act_sc, rp.d_offs, rp.d_active,
            d_w2_n8, d_s2_n8, d_pair_tile, K_in, b * NB, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_band.data(), d_pair_tile, h_band.size() * 2, cudaMemcpyDeviceToHost));
        for (int p = 0; p < rp.total_pairs; ++p) {
            std::memcpy(h_all_pairs.data() + static_cast<size_t>(p) * K_in + b * NB,
                        h_band.data() + static_cast<size_t>(p) * NB, NB * 2);
        }
    }
    host_ref_cpu_ascending_fp32_from_pairs(rp.M, K_in, rp.h_tok_pair, h_all_pairs.data(), out_cpu_ref_bits);
}

enum class CollMode { GraphWave, CoopWave };

template <int M_SUB_13, int M_SUB_2, int N_LOOPS, CollMode MODE>
static float bench_lean_coll_w2(
    const char* label,
    const RoutingPack& rp, const MultiChunkWavePlan& plan,
    int n_band, int num_sms,
    const uint8_t* d_x_fp8, const uint8_t* d_x_sc,
    const uint4* d_w13_f5, const uint32_t* d_s13_f5,
    const uint8_t* d_w2_n8, const uint8_t* d_s2_n8,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    float* d_acc_fp32, __nv_bfloat16* d_coll_buf, __nv_bfloat16* d_out_bf16,
    const std::vector<uint16_t>* ref_bits,
    float baseline_w2_ms
) {
    constexpr int K_in = 5120, N_inter = 576;
    constexpr int SUB_W = N_LOOPS * 64;
    const int n_bands = K_in / n_band;
    const int n_sub_bands = n_band / SUB_W;
    const dim3 g13(N_inter / 64, rp.E_active);

    int coop_blocks = num_sms;
    if constexpr (MODE == CollMode::CoopWave) {
        CUDA_CHECK(cudaFuncSetAttribute(
            v06_lean_coll_w2_coop_kernel<M_SUB_2, N_LOOPS>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        int bpsm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, v06_lean_coll_w2_coop_kernel<M_SUB_2, N_LOOPS>, 256, 0));
        coop_blocks = std::max(1, bpsm) * num_sms;
    } else {
        CUDA_CHECK(cudaFuncSetAttribute(
            v06_lean_coll_w2_wave_kernel<M_SUB_2, N_LOOPS>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    const size_t acc_bytes = static_cast<size_t>(rp.M / plan.num_chunks) * n_band * sizeof(float);

    auto run_w13 = [&](cudaStream_t s) {
        v06_fable5_w1w3_exact1214_kernel<M_SUB_13><<<g13, 256, 0, s>>>(
            d_x_fp8, d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
            d_w13_f5, d_s13_f5, d_act_fp8, d_act_sc, K_in, N_inter);
    };

    auto run_w2 = [&](cudaStream_t s) {
        for (int ch = 0; ch < plan.num_chunks; ++ch) {
            const ChunkWavePlan& cp = plan.chunks[ch];
            if constexpr (MODE == CollMode::GraphWave) {
                const int vec8_per_tok = n_band >> 3;
                for (int b = 0; b < n_bands; ++b) {
                    const int nb_start = b * n_band;
                    for (int w = 0; w < cp.num_waves; ++w) {
                        const int m0 = cp.h_wave_mtile_offs[w];
                        const int n_mt = cp.h_wave_mtile_offs[w + 1] - m0;
                        if (n_mt > 0) {
                            dim3 g2(n_mt, n_sub_bands);
                            v06_lean_coll_w2_wave_kernel<M_SUB_2, N_LOOPS><<<g2, 256, 0, s>>>(
                                d_act_fp8, d_act_sc, rp.d_active, plan.d_pair_meta,
                                cp.d_mtiles + m0, d_w2_n8, d_s2_n8,
                                d_acc_fp32, d_coll_buf, d_out_bf16,
                                cp.tok_base, K_in, nb_start, n_band);
                        }
                        const int c0 = cp.h_wave_coll_offs[w];
                        const int num_coll = cp.h_wave_coll_offs[w + 1] - c0;
                        if (num_coll > 0) {
                            const int total_vec8 = num_coll * vec8_per_tok;
                            const int red_blocks = std::min(192, (total_vec8 + 255) / 256);
                            v06_coll_reduce_wave_kernel<<<red_blocks, 256, 0, s>>>(
                                cp.d_coll_tasks + c0, num_coll, d_coll_buf, d_acc_fp32, d_out_bf16,
                                cp.tok_base, K_in, nb_start, n_band);
                        }
                    }
                }
            } else {
                int tok_base = cp.tok_base;
                int num_waves = cp.num_waves;
                int N = K_in;
                int nb = n_band;
                void* args[] = {
                    (void*)&d_act_fp8, (void*)&d_act_sc,
                    (void*)&rp.d_active, (void*)&plan.d_pair_meta,
                    (void*)&cp.d_wave_mtile_offs, (void*)&cp.d_mtiles,
                    (void*)&cp.d_wave_coll_offs, (void*)&cp.d_coll_tasks,
                    (void*)&d_w2_n8, (void*)&d_s2_n8,
                    (void*)&d_acc_fp32, (void*)&d_coll_buf, (void*)&d_out_bf16,
                    (void*)&tok_base, (void*)&num_waves, (void*)&N, (void*)&nb
                };
                CUDA_CHECK(cudaLaunchCooperativeKernel(
                    (void*)v06_lean_coll_w2_coop_kernel<M_SUB_2, N_LOOPS>,
                    dim3(coop_blocks), dim3(256), args, 0, s));
            }
        }
    };

    // Poison BOTH out_bf16 and acc_fp32 to prove ZERO reliance on zero-initialization!
    CUDA_CHECK(cudaMemsetAsync(d_out_bf16, 0x5A, static_cast<size_t>(rp.M) * K_in * 2, st));
    CUDA_CHECK(cudaMemsetAsync(d_acc_fp32, 0xA5, acc_bytes, st));
    run_w2(st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    if (ref_bits != nullptr) {
        check_exact_bf16_bits(label, d_out_bf16, *ref_bits, rp.M, K_in);
    }

    cudaGraph_t gr_w2, gr_full;
    cudaGraphExec_t ex_w2, ex_full;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    run_w2(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr_w2));
    CUDA_CHECK(cudaGraphInstantiate(&ex_w2, gr_w2, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    run_w13(st);
    run_w2(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr_full));
    CUDA_CHECK(cudaGraphInstantiate(&ex_full, gr_full, nullptr, nullptr, 0));

    CUDA_CHECK(cudaGraphLaunch(ex_w2, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = (rp.M >= 16384) ? 10 : 12;

    float sum_w2 = 0.0f, sum_full = 0.0f;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex_w2, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float t_w2 = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_w2, ev0, ev1));
        sum_w2 += t_w2;

        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex_full, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float t_full = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_full, ev0, ev1));
        sum_full += t_full;
    }

    const float ms_w2 = sum_w2 / iters;
    const float ms_full = sum_full / iters;
    const double w2_flops = 2.0 * double(rp.total_pairs) * K_in * N_inter;
    const double tot_flops = 3.0 * w2_flops;
    const double w2_tf = w2_flops / (ms_w2 * 1e9);
    const double tot_tf = tot_flops / (ms_full * 1e9);
    const double speedup = (baseline_w2_ms > 0.0f) ? (baseline_w2_ms / ms_w2) : 1.0;

    std::printf("  [%-32s | ch=%d W=%2d NB=%4d coll=%4.1f%%] W2=%6.3fms (%5.1f TF | %4.2fx) | Full=%6.3fms/L (%5.1f TF | %7.0f tok/s)\n",
                label, plan.num_chunks, plan.num_waves, n_band, plan.coll_pair_pct,
                ms_w2, w2_tf, speedup,
                ms_full, tot_tf, double(rp.M) / ((ms_full * 40.0) * 1e-3));

    cudaGraphExecDestroy(ex_w2); cudaGraphDestroy(gr_w2);
    cudaGraphExecDestroy(ex_full); cudaGraphDestroy(gr_full);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    return ms_w2;
}

template <int M_SUB_13, int M_SUB_2, int N_BAND>
static float bench_baseline_w2_config(
    const char* label,
    const RoutingPack& rp,
    const uint8_t* d_x_fp8, const uint8_t* d_x_sc,
    const uint4* d_w13_f5, const uint32_t* d_s13_f5,
    const uint8_t* d_w2_n8, const uint8_t* d_s2_n8,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    __nv_bfloat16* d_pair_tile, __nv_bfloat16* d_out_bf16,
    std::vector<uint16_t>* out_capture_bits
) {
    constexpr int K_in = 5120, N_inter = 576;
    const dim3 g13(N_inter / 64, rp.E_active);
    CUDA_CHECK(cudaFuncSetAttribute(
        v06_baseline_multin_w2_kernel<M_SUB_2, N_BAND / 64>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));

    auto run_w13 = [&](cudaStream_t s) {
        v06_fable5_w1w3_exact1214_kernel<M_SUB_13><<<g13, 256, 0, s>>>(
            d_x_fp8, d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
            d_w13_f5, d_s13_f5, d_act_fp8, d_act_sc, K_in, N_inter);
    };
    auto run_w2g = [&](cudaStream_t s) {
        launch_baseline_w2g<M_SUB_2, N_BAND>(
            s, rp, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, d_out_bf16);
    };

    CUDA_CHECK(cudaMemsetAsync(d_out_bf16, 0x00, static_cast<size_t>(rp.M) * K_in * 2, st));
    run_w13(st);
    run_w2g(st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    if (out_capture_bits != nullptr) {
        out_capture_bits->resize(static_cast<size_t>(rp.M) * K_in);
        CUDA_CHECK(cudaMemcpy(out_capture_bits->data(), d_out_bf16,
                              out_capture_bits->size() * 2, cudaMemcpyDeviceToHost));
    }

    cudaGraph_t gr_w2, gr_full;
    cudaGraphExec_t ex_w2, ex_full;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    run_w2g(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr_w2));
    CUDA_CHECK(cudaGraphInstantiate(&ex_w2, gr_w2, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    run_w13(st);
    run_w2g(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr_full));
    CUDA_CHECK(cudaGraphInstantiate(&ex_full, gr_full, nullptr, nullptr, 0));

    CUDA_CHECK(cudaGraphLaunch(ex_w2, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = (rp.M >= 16384) ? 10 : 12;

    float sum_w2 = 0.0f, sum_full = 0.0f;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex_w2, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float t_w2 = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_w2, ev0, ev1));
        sum_w2 += t_w2;

        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex_full, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float t_full = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_full, ev0, ev1));
        sum_full += t_full;
    }

    const float ms_w2 = sum_w2 / iters;
    const float ms_full = sum_full / iters;
    const double w2_flops = 2.0 * double(rp.total_pairs) * K_in * N_inter;
    const double tot_flops = 3.0 * w2_flops;
    std::printf("  [%-32s | BASE     NB=%4d          ] W2=%6.3fms (%5.1f TF | 1.00x) | Full=%6.3fms/L (%5.1f TF | %7.0f tok/s)\n",
                label, N_BAND,
                ms_w2, w2_flops / (ms_w2 * 1e9),
                ms_full, tot_flops / (ms_full * 1e9),
                double(rp.M) / ((ms_full * 40.0) * 1e-3));

    cudaGraphExecDestroy(ex_w2); cudaGraphDestroy(gr_w2);
    cudaGraphExecDestroy(ex_full); cudaGraphDestroy(gr_full);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    return ms_w2;
}

} // namespace ds41::v06_coll

int main() {
    using namespace ds41::v06_coll;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::printf("=== ds41-fast v0.6 LIVE GB10: Astra #G Breakthrough #1 — Ordered, Collision-Aware W2 ===\n");
    std::printf("Device: %s | SMs=%d | L2=%.1f MB | Persisting L2=%.1f MB | CoopLaunch=%d\n",
                prop.name, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.persistingL2CacheMaxSize / (1024.0 * 1024.0),
                prop.cooperativeLaunch);

    const int E = 384, K_in = 5120, N_inter = 576;
    const int M_MAX = 16384, P_MAX = M_MAX * 6;
    const size_t w13_bytes = static_cast<size_t>(E) * N_inter * (K_in / 2);
    const size_t s13_bytes = static_cast<size_t>(E) * N_inter * (K_in / 32);
    const size_t w2_bytes  = static_cast<size_t>(E) * K_in * (N_inter / 2);
    const size_t s2_bytes  = static_cast<size_t>(E) * K_in * (N_inter / 32);

    uint8_t *d_w1_row, *d_s1_row, *d_w3_row, *d_s3_row, *d_w2_row, *d_s2_row;
    CUDA_CHECK(cudaMalloc(&d_w1_row, w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_row, s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3_row, w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s3_row, s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_row, w2_bytes));
    CUDA_CHECK(cudaMalloc(&d_s2_row, s2_bytes));

    init_random_fp4_weights_kernel<<<(w13_bytes + 255) / 256, 256>>>(d_w1_row, w13_bytes, d_s1_row, s13_bytes, 0x11111111u, 122);
    init_random_fp4_weights_kernel<<<(w13_bytes + 255) / 256, 256>>>(d_w3_row, w13_bytes, d_s3_row, s13_bytes, 0x22222222u, 122);
    init_random_fp4_weights_kernel<<<(w2_bytes  + 255) / 256, 256>>>(d_w2_row, w2_bytes,  d_s2_row, s2_bytes,  0x33333333u, 123);

    uint4 *d_w13_f5;
    uint32_t *d_s13_f5;
    uint8_t *d_w2_n8, *d_s2_n8;
    CUDA_CHECK(cudaMalloc(&d_w13_f5, 2 * w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s13_f5, 2 * s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_n8, static_cast<size_t>(E) * (K_in / 8) * kW2NgBytes));
    CUDA_CHECK(cudaMalloc(&d_s2_n8, static_cast<size_t>(E) * (K_in / 8) * kW2NgScaleBytes));

    const int total13 = E * (N_inter / 8) * (K_in / 128) * 32;
    pack_w13_to_fable5_interleaved_kernel<<<(total13 + 255) / 256, 256>>>(
        d_w1_row, d_s1_row, d_w3_row, d_s3_row, d_w13_f5, d_s13_f5, E, N_inter, K_in);
    const int total2_warps = E * (K_in / 8);
    pack_w2_to_n8k32_kernel<<<(total2_warps + 7) / 8, 256>>>(d_w2_row, d_s2_row, d_w2_n8, d_s2_n8, E, K_in);

    cudaFree(d_w1_row); cudaFree(d_s1_row); cudaFree(d_w3_row); cudaFree(d_s3_row);
    cudaFree(d_w2_row); cudaFree(d_s2_row);

    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc;
    __nv_bfloat16 *d_pair_tile, *d_coll_buf, *d_out_bf16;
    float *d_acc_fp32;
    const size_t x_bytes = static_cast<size_t>(M_MAX) * K_in;
    const size_t xs_bytes = static_cast<size_t>(M_MAX) * (K_in / 32);
    CUDA_CHECK(cudaMalloc(&d_x_fp8, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_sc,  xs_bytes));
    CUDA_CHECK(cudaMalloc(&d_act_fp8, static_cast<size_t>(P_MAX) * N_inter));
    CUDA_CHECK(cudaMalloc(&d_act_sc,  static_cast<size_t>(P_MAX) * (N_inter / 32)));
    CUDA_CHECK(cudaMalloc(&d_pair_tile, static_cast<size_t>(P_MAX) * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_acc_fp32,  static_cast<size_t>(M_MAX) * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_coll_buf,  static_cast<size_t>(P_MAX) * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16,  static_cast<size_t>(M_MAX) * K_in * sizeof(__nv_bfloat16)));

    init_random_fp8_act_kernel<<<(x_bytes + 255) / 256, 256>>>(d_x_fp8, x_bytes, d_x_sc, xs_bytes, 0x44444444u);
    CUDA_CHECK(cudaDeviceSynchronize());

    // =========================================================================
    // [PHASE 1] EXACT 0-ULP INDEPENDENT CPU ASCENDING-FP32 VERIFICATION AT M=64
    //           (Normal UniformRandom + FORCED WORST-CASE 6-WAY SAME-WAVE COLLISIONS)
    // =========================================================================
    std::printf("\n--- [1] EXACT 0-ULP CPU VERIFICATION: M=64 Normal & FORCED 6-WAY SAME-WAVE COLLISIONS ---\n");
    for (int mode_i = 0; mode_i < 2; ++mode_i) {
        const int M_VER = 64, E_VER = 96;
        RoutingMode rmode = (mode_i == 0) ? RoutingMode::UniformRandom : RoutingMode::ForcedWorstCase;
        const char* mname = (mode_i == 0) ? "M=64 UniformRandom" : "M=64 FORCED-6WAY-COLL";
        RoutingPack rp64;
        rp64.init(M_VER, E_VER, rmode, 0x12345678u + mode_i);

        dim3 g13(N_inter / 64, E_VER);
        v06_fable5_w1w3_exact1214_kernel<1><<<g13, 256>>>(
            d_x_fp8, d_x_sc, rp64.d_pair_w, rp64.d_rows, rp64.d_offs, rp64.d_active,
            d_w13_f5, d_s13_f5, d_act_fp8, d_act_sc, K_in, N_inter);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> cpu_ref64;
        build_cpu_ascending_fp32_ref<1>(rp64, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, cpu_ref64);

        cudaStream_t st;
        CUDA_CHECK(cudaStreamCreate(&st));
        launch_baseline_w2g<1, 512>(st, rp64, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, d_out_bf16);
        CUDA_CHECK(cudaStreamSynchronize(st));
        char tag[96];
        std::snprintf(tag, sizeof(tag), "%s Baseline-MultiN", mname);
        check_exact_bf16_bits(tag, d_out_bf16, cpu_ref64, M_VER, K_in);

        // Test BOTH 1-chunk AND 2-chunk across W=8, 16, 32 and Graph-Wave + Coop-Wave!
        int waves_to_test[3] = {8, 16, 32};
        for (int wi = 0; wi < 3; ++wi) {
            int W = waves_to_test[wi];
            int n_ch = (wi == 1) ? 2 : 1; // also verify 2-chunk on M=64 forced 6-way collisions!
            MultiChunkWavePlan plan;
            plan.build(rp64, W, 32, n_ch);

            // Graph-Wave
            CUDA_CHECK(cudaMemsetAsync(d_acc_fp32, 0xA5, static_cast<size_t>(M_VER) * 512 * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_out_bf16, 0x5A, static_cast<size_t>(M_VER) * K_in * 2, st));
            for (int ch = 0; ch < plan.num_chunks; ++ch) {
                const auto& cp = plan.chunks[ch];
                for (int b = 0; b < K_in / 512; ++b) {
                    for (int w = 0; w < W; ++w) {
                        int m0 = cp.h_wave_mtile_offs[w], n_mt = cp.h_wave_mtile_offs[w + 1] - m0;
                        if (n_mt > 0) {
                            v06_lean_coll_w2_wave_kernel<2, 8><<<dim3(n_mt, 1), 256, 0, st>>>(
                                d_act_fp8, d_act_sc, rp64.d_active, plan.d_pair_meta,
                                cp.d_mtiles + m0, d_w2_n8, d_s2_n8, d_acc_fp32, d_coll_buf, d_out_bf16,
                                cp.tok_base, K_in, b * 512, 512);
                        }
                        int c0 = cp.h_wave_coll_offs[w], nc = cp.h_wave_coll_offs[w + 1] - c0;
                        if (nc > 0) {
                            v06_coll_reduce_wave_kernel<<<std::min(192, (nc * 64 + 255) / 256), 256, 0, st>>>(
                                cp.d_coll_tasks + c0, nc, d_coll_buf, d_acc_fp32, d_out_bf16,
                                cp.tok_base, K_in, b * 512, 512);
                        }
                    }
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(tag, sizeof(tag), "%s GraphW%d ch=%d (coll=%.1f%%)", mname, W, n_ch, plan.coll_pair_pct);
            check_exact_bf16_bits(tag, d_out_bf16, cpu_ref64, M_VER, K_in);

            // Coop-Wave
            int bpsm = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm, v06_lean_coll_w2_coop_kernel<2, 8>, 256, 0));
            CUDA_CHECK(cudaMemsetAsync(d_acc_fp32, 0xA5, static_cast<size_t>(M_VER) * 512 * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_out_bf16, 0x5A, static_cast<size_t>(M_VER) * K_in * 2, st));
            for (int ch = 0; ch < plan.num_chunks; ++ch) {
                const auto& cp = plan.chunks[ch];
                int tb = cp.tok_base, Wv = W, Nv = K_in, nbv = 512;
                void* args[] = {
                    (void*)&d_act_fp8, (void*)&d_act_sc,
                    (void*)&rp64.d_active, (void*)&plan.d_pair_meta,
                    (void*)&cp.d_wave_mtile_offs, (void*)&cp.d_mtiles,
                    (void*)&cp.d_wave_coll_offs, (void*)&cp.d_coll_tasks,
                    (void*)&d_w2_n8, (void*)&d_s2_n8,
                    (void*)&d_acc_fp32, (void*)&d_coll_buf, (void*)&d_out_bf16,
                    (void*)&tb, (void*)&Wv, (void*)&Nv, (void*)&nbv
                };
                CUDA_CHECK(cudaLaunchCooperativeKernel(
                    (void*)v06_lean_coll_w2_coop_kernel<2, 8>,
                    dim3(std::max(1, bpsm) * prop.multiProcessorCount), dim3(256), args, 0, st));
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(tag, sizeof(tag), "%s CoopW%d  ch=%d (coll=%.1f%%)", mname, W, n_ch, plan.coll_pair_pct);
            check_exact_bf16_bits(tag, d_out_bf16, cpu_ref64, M_VER, K_in);
            plan.destroy();
        }
        cudaStreamDestroy(st);
        rp64.destroy();
    }

    // =========================================================================
    // [PHASE 2] LIVE PREFILL BENCHMARKS & 0-ULP VERIFICATION: M = 2048, 4096, 8192, 16384
    // =========================================================================
    auto run_m_suite = [&](int M, bool verify_indep_cpu) {
        std::printf("\n--- [M=%d] (E=384, %d pairs | %s) ---\n",
                    M, M * 6, verify_indep_cpu ? "UniformRandom + 64 Forced-6Way Collisions" : "UniformRandom");
        RoutingPack rp;
        rp.init(M, E, verify_indep_cpu ? RoutingMode::UniformPlusForced64 : RoutingMode::UniformRandom,
                0xBEEF0000u + static_cast<uint32_t>(M));

        std::vector<uint16_t> ref_bits;
        float base_w2_ms = 0.0f;
        if (M == 2048) {
            base_w2_ms = bench_baseline_w2_config<4, 2, 512>(
                "Baseline MultiN-W2+Gather (M32)", rp,
                d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, &ref_bits);
            if (verify_indep_cpu) {
                std::vector<uint16_t> cpu_ref;
                build_cpu_ascending_fp32_ref<2>(rp, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, cpu_ref);
                check_exact_bf16_bits("M=2048 Baseline vs Indep-CPU-FP32", d_out_bf16, cpu_ref, M, K_in);
                ref_bits = std::move(cpu_ref);
            }
        } else if (M == 4096) {
            base_w2_ms = bench_baseline_w2_config<8, 4, 512>(
                "Baseline MultiN-W2+Gather (M64)", rp,
                d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, &ref_bits);
            if (verify_indep_cpu) {
                std::vector<uint16_t> cpu_ref;
                build_cpu_ascending_fp32_ref<4>(rp, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, cpu_ref);
                check_exact_bf16_bits("M=4096 Baseline vs Indep-CPU-FP32", d_out_bf16, cpu_ref, M, K_in);
                ref_bits = std::move(cpu_ref);
            }
        } else if (M == 8192) {
            base_w2_ms = bench_baseline_w2_config<8, 4, 256>(
                "Baseline MultiN-W2+Gather (M64)", rp,
                d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, &ref_bits);
            if (verify_indep_cpu) {
                std::vector<uint16_t> cpu_ref;
                build_cpu_ascending_fp32_ref<4>(rp, d_act_fp8, d_act_sc, d_w2_n8, d_s2_n8, d_pair_tile, cpu_ref);
                check_exact_bf16_bits("M=8192 Baseline vs Indep-CPU-FP32", d_out_bf16, cpu_ref, M, K_in);
                ref_bits = std::move(cpu_ref);
            }
        } else {
            base_w2_ms = bench_baseline_w2_config<8, 4, 256>(
                "Baseline MultiN-W2+Gather (M64)", rp,
                d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, &ref_bits);
        }

        const int waves_list[4] = {8, 16, 24, 32};
        for (int wi = 0; wi < 4; ++wi) {
            const int W = waves_list[wi];
            if (M == 2048) {
                MultiChunkWavePlan p32; p32.build(rp, W, 32, 1);
                bench_lean_coll_w2<4, 2, 8, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB512,4MiB)", rp, p32, 512, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<4, 2, 16, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB1024,8MiB)", rp, p32, 1024, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                if (W == 8 || W == 16) {
                    bench_lean_coll_w2<4, 2, 16, CollMode::CoopWave>(
                        "Coop-CollW2  (M32,NB1024,8MiB)", rp, p32, 1024, prop.multiProcessorCount,
                        d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                        d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                }
                p32.destroy();
            } else if (M == 4096) {
                MultiChunkWavePlan p32; p32.build(rp, W, 32, 1);
                bench_lean_coll_w2<8, 2, 8, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB512,8MiB)", rp, p32, 512, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<8, 2, 10, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB640,10MiB)", rp, p32, 640, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                if (W == 8 || W == 16) {
                    bench_lean_coll_w2<8, 2, 8, CollMode::CoopWave>(
                        "Coop-CollW2  (M32,NB512,8MiB)", rp, p32, 512, prop.multiProcessorCount,
                        d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                        d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                }
                p32.destroy();
            } else if (M == 8192) {
                MultiChunkWavePlan p32; p32.build(rp, W, 32, 1);
                MultiChunkWavePlan p64; p64.build(rp, W, 64, 1);
                bench_lean_coll_w2<8, 2, 5, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB320,10MiB)", rp, p32, 320, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<8, 4, 5, CollMode::GraphWave>(
                    "Graph-CollW2 (M64,NB320,10MiB)", rp, p64, 320, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<8, 2, 4, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,NB256,8MiB)", rp, p32, 256, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                if (W == 8 || W == 16) {
                    bench_lean_coll_w2<8, 4, 5, CollMode::CoopWave>(
                        "Coop-CollW2  (M64,NB320,10MiB)", rp, p64, 320, prop.multiProcessorCount,
                        d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                        d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                }
                p32.destroy(); p64.destroy();
            } else {
                // M = 16384: compare 1-chunk NB=256 (16 MiB) vs ZERO-COPY 2x8K-chunk NB=320 (10 MiB L2-hot!)
                MultiChunkWavePlan p32_1ch; p32_1ch.build(rp, W, 32, 1);
                MultiChunkWavePlan p32_2ch; p32_2ch.build(rp, W, 32, 2);
                MultiChunkWavePlan p64_2ch; p64_2ch.build(rp, W, 64, 2);
                if (wi == 0 || wi == 1 || wi == 3) {
                    std::printf("  [Plan W=%2d] coll=%.2f%% | 2x8K max_slots=%d | build=%.2fms\n",
                                W, p32_2ch.coll_pair_pct, p32_2ch.max_wave_slots, p32_2ch.build_ms);
                }
                bench_lean_coll_w2<8, 2, 4, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,1x16K,NB256)", rp, p32_1ch, 256, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<8, 2, 5, CollMode::GraphWave>(
                    "Graph-CollW2 (M32,2x8K,NB320)", rp, p32_2ch, 320, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                bench_lean_coll_w2<8, 4, 5, CollMode::GraphWave>(
                    "Graph-CollW2 (M64,2x8K,NB320)", rp, p64_2ch, 320, prop.multiProcessorCount,
                    d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                    d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                if (W == 8 || W == 16) {
                    bench_lean_coll_w2<8, 4, 5, CollMode::CoopWave>(
                        "Coop-CollW2  (M64,2x8K,NB320)", rp, p64_2ch, 320, prop.multiProcessorCount,
                        d_x_fp8, d_x_sc, d_w13_f5, d_s13_f5, d_w2_n8, d_s2_n8,
                        d_act_fp8, d_act_sc, d_acc_fp32, d_coll_buf, d_out_bf16, &ref_bits, base_w2_ms);
                }
                p32_1ch.destroy(); p32_2ch.destroy(); p64_2ch.destroy();
            }
        }
        rp.destroy();
    };

    run_m_suite(2048,  true);
    run_m_suite(4096,  true);
    run_m_suite(8192,  true);
    run_m_suite(16384, false);

    cudaFree(d_w13_f5); cudaFree(d_s13_f5);
    cudaFree(d_w2_n8);  cudaFree(d_s2_n8);
    cudaFree(d_x_fp8);  cudaFree(d_x_sc);
    cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_pair_tile); cudaFree(d_acc_fp32);
    cudaFree(d_coll_buf);  cudaFree(d_out_bf16);
    return 0;
}

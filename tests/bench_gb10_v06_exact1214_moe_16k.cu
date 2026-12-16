// ds41-fast v0.6 — Astra #C §1.1 Official `1214` `Expert.forward` (`model.py:844-853`)
//   + Weight-Stationary `M = 64 / 2048 / 4096 / 8192 / 16384` MoE Prefill Benchmark (sm_121a)
//
// Key breakthroughs verified bit-for-bit on live GB10 silicon:
//   1. Exact Official `1214` `Expert.forward` (`model.py:844-853`):
//        - `W1+W3+SwiGLU -> MXFP8` epilogue computes:
//            g = BF16(gate_acc); u = BF16(up_acc);
//            g = fminf(g, 10.0f); u = fmaxf(-10.0f, fminf(u, 10.0f));
//            a = __fmul_rn(g / (1.0f + expf(-g)), u);
//            z = __fmul_rn(router_weight, a);          // weights * x BEFORE BF16 -> e4m3!
//            h = BF16(z);
//          then block-32 UE8M0 amax (`fmaxf(amax, 1e-4f)`) + e4m3 quant on `h`!
//        - `W2` consumes `(act_fp8, act_scale)` with ZERO `sm_rw` load and ZERO router-weight multiply!
//        - Canonical Gather accumulates in ascending expert order with ZERO weight load/multiply!
//        - Proves Astra #C counterexample (`rw=0.3`: before-quant `0.3125` [0x3EA0] != after-W2 `0.30078125` [0x3E9A])
//          AND verifies EXACT `0 / 327,680` BF16 bit diffs vs independent CPU reference with unequal router weights!
//   2. Eliminates the `N_BAND=64` 80-pass DRAM reread cliff at `M=8K/16K`:
//        - Wider `M_TILE=64` (`M_SUB=4`) + fewer `N`-bands (`N_BAND=256 / 512 / 1024`)
//        - Smart L2 weight persistence across `m_off` passes (`evict_last` on non-final `m_off`, `evict_first` on final!)
//        - Flipped-grid `(N_BAND/64, E)` Register-Resident Weight-Stationary `W2` (`w_reg[18]`, ZERO W2 rereads!)
//        - Bank-conflict-free `smA` (XOR-swizzled `128B` in W1/W3 & Fable #5; padded `592B` stride in W2 -> 0-way conflicts!)
//        - Canonical 0-ULP FP32/BF16 gather (NO `atomicAdd`!)
//   3. Exact Fable #5 `e2m1` Weight-as-A `W1/W3` (XOR-swizzled `smB`, in-register exact `1214` SwiGLU)
//        -> connected `W2` end-to-end across `M = 64, 2048, 4096, 8192, 16384` (0/N bit diffs vs CPU ref!).

#include "ds41_config.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CUDA_CHECK(x)                                                                 \
    do {                                                                              \
        cudaError_t e = (x);                                                          \
        if (e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(e));                                      \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace ds41::v06 {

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

// -----------------------------------------------------------------------------
// Official `1214` `Expert.forward` (`model.py:844-853`) Exact Epilogue & Quant
// -----------------------------------------------------------------------------
__device__ __forceinline__ float exact1214_swiglu_rw_bf16(
    float gate_acc, float up_acc, float router_weight
) {
    float g = __bfloat162float(__float2bfloat16(gate_acc));
    float u = __bfloat162float(__float2bfloat16(up_acc));
    g = fminf(g, 10.0f);
    u = fmaxf(-10.0f, fminf(u, 10.0f));
    float a = __fmul_rn(g / (1.0f + expf(-g)), u);
    float z = __fmul_rn(router_weight, a);        // weights * x BEFORE BF16 -> e4m3!
    float h = __bfloat162float(__float2bfloat16(z));
    return h;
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

// -----------------------------------------------------------------------------
// Deterministic Non-Uniform Data Generator & Offline N8K32 Packers
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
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
        // Balanced mix of small/medium pos & neg e2m1 nibbles (0..5, 8..13) to avoid saturation
        static constexpr uint8_t kNib[16] = {
            0, 1, 2, 3, 4, 9, 10, 11, 12, 1, 2, 9, 10, 3, 11, 0
        };
        uint8_t lo = kNib[h & 15u];
        uint8_t hi = kNib[(h >> 4) & 15u];
        w_out[idx] = static_cast<uint8_t>(lo | (hi << 4));
    }
    if (idx < s_bytes) {
        uint32_t h = splitmix32(static_cast<uint32_t>(idx) ^ (seed + 0x55AA1234u));
        s_out[idx] = static_cast<uint8_t>(scale_base + (h & 3u)); // span <= 3 like real 1214!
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
        float v = 0.125f * static_cast<float>(static_cast<int>(h % 17u) - 8); // [-1.0, +1.0]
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

__global__ void pack_w13_to_n8k32_kernel(
    const uint8_t* __restrict__ w_row, // [E, N, K/2]
    const uint8_t* __restrict__ s_row, // [E, N, K/32]
    uint4* __restrict__ w_n8k32,       // [E, N/8, K/128, 32]
    uint32_t* __restrict__ s_n8k32,    // [E, N/8, K/128, 8]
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
    const uint8_t* rp = w_row + row_id * (K >> 1);
    const int kb0 = kc * 4;

    uint4 v;
    v.x = pack_lane_k32_word(rp, kb0 + 0, t);
    v.y = pack_lane_k32_word(rp, kb0 + 1, t);
    v.z = pack_lane_k32_word(rp, kb0 + 2, t);
    v.w = pack_lane_k32_word(rp, kb0 + 3, t);
    w_n8k32[idx] = v;

    if (t == 0) {
        const uint8_t* sp = s_row + row_id * k32 + kb0;
        uint32_t sv = uint32_t(sp[0]) | (uint32_t(sp[1]) << 8)
                    | (uint32_t(sp[2]) << 16) | (uint32_t(sp[3]) << 24);
        s_n8k32[(static_cast<size_t>(e) * n8 + ng) * k128 * 8 + kc * 8 + g] = sv;
    }
}

__global__ void pack_w13_to_fable5_interleaved_kernel(
    const uint8_t* __restrict__ w1_row,
    const uint8_t* __restrict__ s1_row,
    const uint8_t* __restrict__ w3_row,
    const uint8_t* __restrict__ s3_row,
    uint4* __restrict__ w13_f5,        // [E, N/8, K/128, 2, 32]
    uint32_t* __restrict__ s13_f5,     // [E, N/8, K/128, 16] (g*2+0=s1, g*2+1=s3)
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
    const uint8_t* __restrict__ w_row, // [E, N, 288]
    const uint8_t* __restrict__ s_row, // [E, N, 18]
    uint8_t* __restrict__ w_n8k32,     // [E * (N/8) * 2304]
    uint8_t* __restrict__ s_n8k32,     // [E * (N/8) * 144]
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
// 1. Astra #C Counterexample Hardware Proof Kernel (`rw = 0.3f`, `a = 1.0f`):
//    Executes actual Blackwell sm_121a `mma.m16n8k32.e4m3.e2m1` for BOTH:
//      - Official 1214 (weights * x BEFORE BF16 -> e4m3 -> W2) => 0.3125 (0x3EA0)
//      - Old Wrong Order (W2 first, weights * d AFTER W2)      => 0.30078125 (0x3E9A)
// -----------------------------------------------------------------------------
__global__ void astra_c_counterexample_gpu_kernel(
    float rw,
    uint16_t* __restrict__ out_before_bf16_bits,
    uint16_t* __restrict__ out_after_bf16_bits
) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Craft exact a = 1.0f at lane 0 (k=0), 0.0f at lanes 1..31 (k=1..31), W2[row=0, k=0] = 1.0f.
    // W2 row 0: k=0 nibble = 0x2 (1.0f), k=1..31 = 0x0 -> lane 0 (g=0, t=0) gets pk=0x00000002!
    const uint32_t w2_pk = (lane == 0) ? 0x00000002u : 0u;
    uint32_t b0, b1;
    expand_8fp4_to_2regs(w2_pk, b0, b1);
    const uint32_t sfb = 127u; // scale = 1.0

    // Path 1: Official 1214 (rw * a BEFORE BF16 -> UE8M0 -> e4m3 -> W2!)
    __shared__ alignas(16) uint8_t sm_q1[32];
    __shared__ uint8_t sm_s1;
    {
        float a = (lane == 0) ? 1.0f : 0.0f;
        float z = __fmul_rn(rw, a);
        float h = __bfloat162float(__float2bfloat16(z));
        float amax = fabsf(h);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
        float inv_s = ue8m0_to_inv_float(s_u8);
        __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, h * inv_s)));
        sm_q1[lane] = *reinterpret_cast<uint8_t*>(&f8);
        if (lane == 0) sm_s1 = s_u8;
        __syncwarp();

        uint32_t a0 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sm_q1[t * 4]) : 0u;
        uint32_t a1 = 0u;
        uint32_t a2 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sm_q1[16 + t * 4]) : 0u;
        uint32_t a3 = 0u;
        uint32_t sfa = ((t & 1) == 0 && g == 0) ? uint32_t(sm_s1) : 127u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        if (lane == 0) {
            __nv_bfloat16 b = __float2bfloat16(d0);
            *out_before_bf16_bits = *reinterpret_cast<uint16_t*>(&b);
        }
    }

    // Path 2: Old Wrong Order (BF16(a) -> UE8M0 -> e4m3 -> W2 -> rw * d -> BF16)
    __shared__ alignas(16) uint8_t sm_q2[32];
    __shared__ uint8_t sm_s2;
    {
        float a = (lane == 0) ? 1.0f : 0.0f;
        float h = __bfloat162float(__float2bfloat16(a));
        float amax = fabsf(h);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
        float inv_s = ue8m0_to_inv_float(s_u8);
        __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, h * inv_s)));
        sm_q2[lane] = *reinterpret_cast<uint8_t*>(&f8);
        if (lane == 0) sm_s2 = s_u8;
        __syncwarp();

        uint32_t a0 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sm_q2[t * 4]) : 0u;
        uint32_t a1 = 0u;
        uint32_t a2 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sm_q2[16 + t * 4]) : 0u;
        uint32_t a3 = 0u;
        uint32_t sfa = ((t & 1) == 0 && g == 0) ? uint32_t(sm_s2) : 127u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        if (lane == 0) {
            __nv_bfloat16 b = __float2bfloat16(__fmul_rn(rw, d0));
            *out_after_bf16_bits = *reinterpret_cast<uint16_t*>(&b);
        }
    }
}

// -----------------------------------------------------------------------------
// 2A. Standard N8K32 `e4m3 x e2m1` Fused W1+W3+Exact1214(rw * a)->BF16->MXFP8
//     - XOR-swizzled smA[M_TILE][128] (0-way bank conflicts!)
//     - L2-persistent W1/W3 across m_off passes (`evict_last` -> `evict_first` on final pass!)
//     - Exact official `1214` `Expert.forward` epilogue (`weights * x` BEFORE `BF16 -> e4m3`)
// -----------------------------------------------------------------------------
template <int M_SUB>
__global__ void v06_n8k32_w1w3_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights, // [total_pairs] applied BEFORE BF16 -> e4m3!
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w1_n8k32,
    const uint32_t* __restrict__ s1_n8k32,
    const uint4* __restrict__ w3_n8k32,
    const uint32_t* __restrict__ s3_n8k32,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_scale_out,
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 16;
    const int ei = blockIdx.y;
    const int n_blk_pair = blockIdx.x; // 64 output cols = 8 warps x 8 cols (2 exact block-32 scale blocks!)
    const int warp_id = threadIdx.x >> 5; // 0..7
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
    const bool ng_valid = (ng < n8);
    const int k_blocks = K >> 5;
    const int k128 = K >> 7;
    const int n_blocks = N >> 5;

    const size_t ng_base = static_cast<size_t>(e) * n8 + (ng_valid ? ng : 0);
    const uint4* w1_ptr = w1_n8k32 + ng_base * k128 * 32 + lane;
    const uint4* w3_ptr = w3_n8k32 + ng_base * k128 * 32 + lane;
    const uint32_t* s1_ptr = s1_n8k32 + ng_base * k128 * 8 + g;
    const uint32_t* s3_ptr = s3_n8k32 + ng_base * k128 * 8 + g;

    // Exact-size zero-overhead union: 2 x M_TILE x 128B == M_TILE x 64 x 4B!
    __shared__ alignas(16) union {
        uint8_t smA[2][M_TILE][128];
        float   smAct[M_TILE][64];
    } smem;
    __shared__ alignas(16) uint8_t smSFA[2][M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const uint64_t evict_first = make_evict_first();
    const uint64_t evict_last  = make_evict_last();

    auto swiz_smA = [](int row, int byte_col) -> int {
        int sec = (byte_col >> 4) ^ (row & 7);
        return (sec << 4) | (byte_col & 15);
    };

    auto load_a_stage = [&](int stage, int kc) {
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
                v = ld_u4_pol(src + c16, evict_last);
            }
            const int sw_c16 = c16 ^ (mr & 7);
            reinterpret_cast<uint4*>(smem.smA[stage][mr])[sw_c16] = v;
        }
        for (int mr = threadIdx.x; mr < M_TILE; mr += 256) {
            const int rid = sm_rids[mr];
            uint32_t sv = 0x7F7F7F7Fu;
            if (rid >= 0) {
                sv = __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
            }
            *reinterpret_cast<uint32_t*>(smSFA[stage][mr]) = sv;
        }
    };

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const bool is_last_m = (m_off + M_TILE >= m_cnt);
        const uint64_t w_pol = is_last_m ? evict_first : evict_last;

        for (int i = threadIdx.x; i < M_TILE; i += 256) {
            const bool valid = (i < m_valid);
            sm_rids[i] = valid ? expert_rows[p0 + m_off + i] : -1;
            sm_rw[i]   = valid ? __ldg(pair_weights + p0 + m_off + i) : 0.0f;
        }
        __syncthreads();

        float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
        float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
            u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
        }

        // Prologue: stage 0 (kc = 0)
        load_a_stage(0, 0);
        uint4 w1v_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 w3v_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s1_cur = 0x7F7F7F7Fu, s3_cur = 0x7F7F7F7Fu;
        if (ng_valid) {
            w1v_cur = ld_u4_pol(w1_ptr, w_pol);
            w3v_cur = ld_u4_pol(w3_ptr, w_pol);
            if (t == 0) {
                s1_cur = __ldg(s1_ptr);
                s3_cur = __ldg(s3_ptr);
            }
        }
        __syncthreads();

        for (int kc = 0; kc < k128; ++kc) {
            const int cur = kc & 1;
            const int nxt = cur ^ 1;

            // Prefetch kc+1 into other smem buffer + regs BEFORE running MMAs (1 sync/iter!)
            uint4 w1v_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 w3v_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s1_nxt = 0x7F7F7F7Fu, s3_nxt = 0x7F7F7F7Fu;
            if (kc + 1 < k128) {
                load_a_stage(nxt, kc + 1);
                if (ng_valid) {
                    w1v_nxt = ld_u4_pol(w1_ptr + (kc + 1) * 32, w_pol);
                    w3v_nxt = ld_u4_pol(w3_ptr + (kc + 1) * 32, w_pol);
                    if (t == 0) {
                        s1_nxt = __ldg(s1_ptr + (kc + 1) * 8);
                        s3_nxt = __ldg(s3_ptr + (kc + 1) * 8);
                    }
                }
            }

            const uint32_t w1_arr[4] = {w1v_cur.x, w1v_cur.y, w1v_cur.z, w1v_cur.w};
            const uint32_t w3_arr[4] = {w3v_cur.x, w3v_cur.y, w3v_cur.z, w3v_cur.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                expand_8fp4_to_2regs(w1_arr[ks], w1_b0, w1_b1);
                expand_8fp4_to_2regs(w3_arr[ks], w3_b0, w3_b1);
                const uint32_t sfb1 = (s1_cur >> (ks * 8)) & 0xFFu;
                const uint32_t sfb3 = (s3_cur >> (ks * 8)) & 0xFFu;
                const int a_col = ks * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + t * 4)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + t * 4)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + 16 + t * 4)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + 16 + t * 4)]);
                    uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
                    mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                    mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                }
            }
            w1v_cur = w1v_nxt;
            w3v_cur = w3v_nxt;
            s1_cur = s1_nxt;
            s3_cur = s3_nxt;
            __syncthreads();
        }

        // Exact Official `1214` `Expert.forward` (`model.py:844-853`) Epilogue:
        const int lc0 = warp_id * 8 + t * 2;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr0 = ms * 16 + g;
            const int mr1 = mr0 + 8;
            if (mr0 < m_valid) {
                const float rw0 = sm_rw[mr0];
                smem.smAct[mr0][lc0 + 0] = exact1214_swiglu_rw_bf16(g0[ms], u0[ms], rw0);
                smem.smAct[mr0][lc0 + 1] = exact1214_swiglu_rw_bf16(g1[ms], u1[ms], rw0);
            }
            if (mr1 < m_valid) {
                const float rw1 = sm_rw[mr1];
                smem.smAct[mr1][lc0 + 0] = exact1214_swiglu_rw_bf16(g2[ms], u2[ms], rw1);
                smem.smAct[mr1][lc0 + 1] = exact1214_swiglu_rw_bf16(g3[ms], u3[ms], rw1);
            }
        }
        __syncthreads();

        // Block-32 UE8M0 amax + e4m3 quant on `h`! (warps 0..3 -> blk 0, warps 4..7 -> blk 1)
        // When m_cnt > M_TILE (M=8K/16K), stream act_fp8 with evict_first so W1/W3 stay 100% L2-resident!
        const uint64_t act_pol = (m_cnt > M_TILE) ? evict_first : evict_last;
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
            const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
            st_u8_pol(act_fp8_out + pair_idx * N + col_base + lane, *reinterpret_cast<uint8_t*>(&f8), act_pol);
            if (lane == 0) st_u8_pol(act_scale_out + pair_idx * n_blocks + n_blk32, s_u8, act_pol);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 2B. Fable #5 `e2m1` Weight-as-A W1/W3 + In-Register Exact 1214 SwiGLU -> MXFP8
//     - ONE MMA computes BOTH W1 (rows 0..7) and W3 (rows 8..15)!
//     - XOR-swizzled smB[M_TILE][128] (eliminates 8-way shared-memory bank conflict!)
//     - L2-persistent W1/W3 across m_off passes (`evict_last` -> `evict_first` on final!)
//     - Exact official `1214` `Expert.forward` epilogue (`weights * x` BEFORE `BF16 -> e4m3`)
// -----------------------------------------------------------------------------
template <int M_SUB>
__global__ void v06_fable5_w1w3_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights, // [total_pairs] applied BEFORE BF16 -> e4m3!
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w13_f5,       // [E, N/8, K/128, 2, 32]
    const uint32_t* __restrict__ s13_f5,    // [E, N/8, K/128, 16]
    uint8_t* __restrict__ act_fp8_out,      // [total_pairs, N]
    uint8_t* __restrict__ act_scale_out,    // [total_pairs, N/32]
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 8;
    const int ei = blockIdx.y;
    const int n_blk_pair = blockIdx.x; // 64 output cols = 8 warps x 8 cols (2x fewer x_fp8 loads!)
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

    // Exact-size zero-overhead union: 2 x M_TILE x 128B == M_TILE x 64 x 4B!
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

        // IN-REGISTER Exact Official `1214` `Expert.forward` SwiGLU (`weights * x` BEFORE BF16 -> e4m3!)
        const int col = warp_id * 8 + g;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr0 = ms * 8 + t * 2 + 0;
            const int mr1 = ms * 8 + t * 2 + 1;
            if (mr0 < m_valid) {
                smem.smAct[mr0][col] = exact1214_swiglu_rw_bf16(d0[ms], d2[ms], sm_rw[mr0]);
            }
            if (mr1 < m_valid) {
                smem.smAct[mr1][col] = exact1214_swiglu_rw_bf16(d1[ms], d3[ms], sm_rw[mr1]);
            }
        }
        __syncthreads();

        // When m_cnt > M_TILE (M=8K/16K), stream act_fp8 with evict_first so W1/W3 stay 100% L2-resident!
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
// 3A. Wide-M_TILE Multi-N_LOOPS Single-Pass W2 (ZERO `sm_rw`, ZERO rw multiply!)
//     - 8 warps = 64 cols/loop (`N_BAND = N_LOOPS * 64` = 256, 512, or 1024 cols/CTA!)
//     - Bank-conflict-free `smA[M_TILE][592]` (592 = 37*16B -> 0-way conflict on ALL 18 kb blocks!)
//     - Smart L2 W2 persistence across `m_off` (`evict_last` on non-final `m_off`, `evict_first` on final!)
//     - ZERO `pair_weights` arg, ZERO `sm_rw` smem, ZERO router-weight multiply!
// -----------------------------------------------------------------------------
template <int M_SUB, int N_LOOPS>
__global__ void v06_n8k32_w2_multin_exact1214_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    __nv_bfloat16* __restrict__ pair_tile_bf16, // [total_pairs, N_BAND]
    int N, int n_band_start, bool pin_pair_tile
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int K = 576;
    constexpr int K_STRIDE = 592; // 148 words: (r * 20) % 32 hits all 8 disjoint 4-bank groups!
    constexpr int K_BLOCKS = 18;
    constexpr int N_BAND = N_LOOPS * 64;

    const int ei = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..7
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

            // ZERO sm_rw load & ZERO router-weight multiply! Direct BF16 store (32 rows/sync for M_SUB>=2)!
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

// -----------------------------------------------------------------------------
// 3B. Flipped-Grid Register-Resident Weight-Stationary W2 (ZERO `sm_rw`, ZERO rw!)
//     - Grid = (N_BAND / 64, E_active): ALL N_BAND/64 CTAs of expert `ei` launch
//       together on GB10's 20 SMs and share expert `ei`'s act_fp8 (147 KB @ 16K) IN L2!
//     - Each warp loads its [8, 576] W2 panel STRICTLY ONCE into w_reg[18] + s_reg[5]!
//     - Bank-conflict-free smA[M_STEP][592] (M_STEP = 32 or 64)!
// -----------------------------------------------------------------------------
template <int M_SUB>
__global__ void v06_ws_reg_w2_band_exact1214_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ w2_n8k32,
    const uint8_t* __restrict__ s2_n8k32,
    __nv_bfloat16* __restrict__ pair_tile_bf16, // [total_pairs, n_band_width]
    int N, int n_band_start, int n_band_width, bool pin_pair_tile
) {
    constexpr int M_STEP = M_SUB * 16;
    constexpr int K = 576;
    constexpr int K_STRIDE = 592;
    constexpr int K_BLKS = 18;

    const int n_tile_local = blockIdx.x * 64; // varies fastest -> same expert shares L2!
    const int ei = blockIdx.y;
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
    const int ng = ((n_band_start + n_tile_local) >> 3) + warp_id;
    if (ng >= n8) return;

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const uint64_t out_pol = pin_pair_tile ? el : ef;

    // Load ENTIRE W2 [8, 576] panel STRICTLY ONCE into 18 uint32 + 5 scale regs!
    const size_t ng_glob = static_cast<size_t>(e) * n8 + ng;
    const uint8_t* wptr = w2_n8k32 + ng_glob * kW2NgBytes;
    const uint8_t* sptr = s2_n8k32 + ng_glob * kW2NgScaleBytes;
    const uint4* wptr4 = reinterpret_cast<const uint4*>(wptr);
    const uint32_t* sptr4 = reinterpret_cast<const uint32_t*>(sptr);

    uint32_t w_reg[18];
    uint32_t s_reg[5];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        uint4 wv = ld_u4_pol(wptr4 + kc * 32 + lane, ef);
        w_reg[kc * 4 + 0] = wv.x;
        w_reg[kc * 4 + 1] = wv.y;
        w_reg[kc * 4 + 2] = wv.z;
        w_reg[kc * 4 + 3] = wv.w;
        s_reg[kc] = (t == 0) ? __ldg(sptr4 + kc * 8 + g) : 0x7F7F7F7Fu;
    }
    {
        uint2 wt = ld_u2_pol(reinterpret_cast<const uint2*>(wptr + 2048) + lane, ef);
        w_reg[16] = wt.x;
        w_reg[17] = wt.y;
        s_reg[4] = (t == 0) ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(sptr + 128) + g)) : 0x7F7Fu;
    }

    __shared__ alignas(16) uint8_t smA[M_STEP][K_STRIDE];
    __shared__ alignas(16) uint8_t smSFA[M_STEP][20];
    __shared__ alignas(16) __nv_bfloat16 smOut[16][64];

    for (int m_off = 0; m_off < m_cnt; m_off += M_STEP) {
        const int m_valid = min(M_STEP, m_cnt - m_off);
        const int total_u4 = M_STEP * 36;
        for (int u = threadIdx.x; u < total_u4; u += 256) {
            const int mr = u / 36;
            const int c16 = u - mr * 36;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mr < m_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                v = ld_u4_pol(src + c16, el);
            }
            reinterpret_cast<uint4*>(smA[mr])[c16] = v;
        }
        for (int u = threadIdx.x; u < M_STEP * K_BLKS; u += 256) {
            const int mr = u / K_BLKS;
            const int kb = u - mr * K_BLKS;
            smSFA[mr][kb] = (mr < m_valid)
                ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + kb)
                : 127u;
        }
        __syncthreads();

        float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

        #pragma unroll
        for (int kb = 0; kb < 18; ++kb) {
            uint32_t b0, b1;
            expand_8fp4_to_2regs(w_reg[kb], b0, b1);
            const uint32_t sfb = (s_reg[kb >> 2] >> ((kb & 3) * 8)) & 0xFFu;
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

        const int lc0 = warp_id * 8 + t * 2;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr_base = ms * 16;
            const int m_sub_valid = min(16, max(0, m_valid - mr_base));
            if (m_sub_valid <= 0) break;
            if (g < m_sub_valid) {
                smOut[g][lc0 + 0] = __float2bfloat16(d0[ms]);
                smOut[g][lc0 + 1] = __float2bfloat16(d1[ms]);
            }
            if (g + 8 < m_sub_valid) {
                smOut[g + 8][lc0 + 0] = __float2bfloat16(d2[ms]);
                smOut[g + 8][lc0 + 1] = __float2bfloat16(d3[ms]);
            }
            __syncthreads();
            const int out_u4 = m_sub_valid * 8;
            if (threadIdx.x < out_u4) {
                const int mr = threadIdx.x >> 3;
                const int c8 = threadIdx.x & 7;
                const size_t pid = static_cast<size_t>(p0 + m_off + mr_base + mr);
                uint4 v = reinterpret_cast<const uint4*>(smOut[mr])[c8];
                st_u4_pol(reinterpret_cast<uint4*>(pair_tile_bf16 + pid * n_band_width + n_tile_local) + c8, v, out_pol);
            }
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Canonical 0-ULP L2-Hot Band Gather-Reduce (ZERO tok_weights, ZERO multiply!)
// -----------------------------------------------------------------------------
template <int N_BAND, int WARPS_PER_TOK = 1>
__global__ void v06_canonical_gather_band_exact1214_kernel(
    const __nv_bfloat16* __restrict__ pair_tile_bf16, // [total_pairs, N_BAND]
    const int32_t* __restrict__ tok_pair_idx,         // [M, 6] canonical ascending expert order
    __nv_bfloat16* __restrict__ out_bf16,             // [M, N]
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
            for (int j = 0; j < 8; ++j) acc[j] += __bfloat162float(b[j]);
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

// -----------------------------------------------------------------------------
// Independent Host CPU Reference Implementing Official `1214` `Expert.forward`
// -----------------------------------------------------------------------------
static constexpr float kHostFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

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

static inline float host_round_bf16(float x) {
    return host_bf16_bits_to_float(host_float_to_bf16_bits(x));
}

static inline float host_decode_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

static inline uint8_t host_ue8m0_from_amax_fp8(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits;
    std::memcpy(&bits, &raw, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

static inline float host_decode_fp8_e4m3(uint8_t code) {
    uint8_t sign = code >> 7;
    uint8_t exp  = (code >> 3) & 0x0Fu;
    uint8_t mant = code & 0x07u;
    if (exp == 15u && mant == 7u) return 0.0f;
    float val = (exp == 0u)
        ? std::ldexp(static_cast<float>(mant), -9)
        : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

static inline uint8_t host_encode_fp8_e4m3_rn(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    float ax;
    std::memcpy(&ax, &abs_bits, 4);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    int f_exp = static_cast<int>((abs_bits >> 23) & 0xFFu);
    uint32_t f_mant = abs_bits & 0x7FFFFFu;
    if (f_exp >= 121) {
        uint32_t e4 = static_cast<uint32_t>(f_exp - 120);
        uint32_t m3 = f_mant >> 20;
        uint32_t rem = f_mant & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            m3 += 1u;
            if (m3 == 8u) { m3 = 0u; e4 += 1u; }
        }
        if (e4 > 15u || (e4 == 15u && m3 >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (e4 << 3) | m3);
    }
    if (f_exp < 117) return sign;
    uint32_t sig = 0x800000u | f_mant;
    int shift = 141 - f_exp;
    uint32_t q = sig >> shift;
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = sig & mask;
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) q += 1u;
    if (q == 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | q);
}

static inline float host_dot_mxfp8_mxfp4_block32(
    const uint8_t* x_fp8, const uint8_t* x_sc,
    const uint8_t* w_fp4, const uint8_t* w_sc,
    int K
) {
    const int k_blks = K / 32;
    float acc = 0.0f;
    for (int b = 0; b < k_blks; ++b) {
        const double sx = static_cast<double>(host_decode_ue8m0(x_sc[b]));
        const double sw = static_cast<double>(host_decode_ue8m0(w_sc[b]));
        double blk_dot = 0.0;
        const uint8_t* xp = x_fp8 + b * 32;
        const uint8_t* wp = w_fp4 + b * 16;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wp[j];
            double x0 = static_cast<double>(host_decode_fp8_e4m3(xp[2 * j + 0]));
            double x1 = static_cast<double>(host_decode_fp8_e4m3(xp[2 * j + 1]));
            double w0 = static_cast<double>(kHostFp4Lut[byte & 0x0Fu]);
            double w1 = static_cast<double>(kHostFp4Lut[(byte >> 4) & 0x0Fu]);
            blk_dot += x0 * w0 + x1 * w1;
        }
        acc += static_cast<float>(blk_dot * sx * sw);
    }
    return acc;
}

static void host_ref_exact1214_moe_forward(
    int M, int K_in, int N_inter,
    const uint8_t* h_x_fp8, const uint8_t* h_x_sc,
    const std::vector<int32_t>& h_tok_exp,  // [M * 6] ascending expert IDs
    const std::vector<float>& h_tok_w,      // [M * 6] unequal router weights
    const uint8_t* h_w1_row, const uint8_t* h_s1_row,
    const uint8_t* h_w3_row, const uint8_t* h_s3_row,
    const uint8_t* h_w2_row, const uint8_t* h_s2_row,
    std::vector<uint16_t>& out_bf16_bits    // [M * K_in]
) {
    out_bf16_bits.resize(static_cast<size_t>(M) * K_in);
    const size_t w1_e_stride = static_cast<size_t>(N_inter) * (K_in / 2);
    const size_t s1_e_stride = static_cast<size_t>(N_inter) * (K_in / 32);
    const size_t w2_e_stride = static_cast<size_t>(K_in) * (N_inter / 2);
    const size_t s2_e_stride = static_cast<size_t>(K_in) * (N_inter / 32);

    const int n_threads = std::min(16, std::max(1, M));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<float> h_act(N_inter);
            std::vector<uint8_t> q_act(N_inter);
            std::vector<uint8_t> s_act(N_inter / 32);
            std::vector<float> acc_out(K_in);

            for (int m = tid; m < M; m += n_threads) {
                std::fill(acc_out.begin(), acc_out.end(), 0.0f);
                const uint8_t* x_row = h_x_fp8 + static_cast<size_t>(m) * K_in;
                const uint8_t* xs_row = h_x_sc + static_cast<size_t>(m) * (K_in / 32);

                for (int k = 0; k < 6; ++k) {
                    const int e = h_tok_exp[m * 6 + k];
                    const float rw = h_tok_w[m * 6 + k];
                    const uint8_t* w1e = h_w1_row + e * w1_e_stride;
                    const uint8_t* s1e = h_s1_row + e * s1_e_stride;
                    const uint8_t* w3e = h_w3_row + e * w1_e_stride;
                    const uint8_t* s3e = h_s3_row + e * s1_e_stride;
                    const uint8_t* w2e = h_w2_row + e * w2_e_stride;
                    const uint8_t* s2e = h_s2_row + e * s2_e_stride;

                    for (int n = 0; n < N_inter; ++n) {
                        float g_acc = host_dot_mxfp8_mxfp4_block32(
                            x_row, xs_row, w1e + static_cast<size_t>(n) * (K_in / 2),
                            s1e + static_cast<size_t>(n) * (K_in / 32), K_in);
                        float u_acc = host_dot_mxfp8_mxfp4_block32(
                            x_row, xs_row, w3e + static_cast<size_t>(n) * (K_in / 2),
                            s3e + static_cast<size_t>(n) * (K_in / 32), K_in);
                        float g = host_round_bf16(g_acc);
                        float u = host_round_bf16(u_acc);
                        g = std::fmin(g, 10.0f);
                        u = std::fmax(-10.0f, std::fmin(u, 10.0f));
                        float a = (g / (1.0f + std::exp(-g))) * u;
                        float z = rw * a; // Official 1214: weights * x BEFORE BF16 -> e4m3!
                        h_act[n] = host_round_bf16(z);
                    }
                    // Block-32 UE8M0 + e4m3 quant on h_act
                    for (int nb = 0; nb < N_inter / 32; ++nb) {
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(h_act[nb * 32 + j]));
                        uint8_t s_u8 = host_ue8m0_from_amax_fp8(amax);
                        s_act[nb] = s_u8;
                        uint32_t inv_exp = (s_u8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s_u8));
                        uint32_t inv_bits = inv_exp << 23;
                        float inv_s;
                        std::memcpy(&inv_s, &inv_bits, 4);
                        for (int j = 0; j < 32; ++j) {
                            float qf = std::fmax(-448.0f, std::fmin(448.0f, h_act[nb * 32 + j] * inv_s));
                            q_act[nb * 32 + j] = host_encode_fp8_e4m3_rn(qf);
                        }
                    }
                    // W2 consumes (q_act, s_act) with ZERO router-weight multiply!
                    for (int c = 0; c < K_in; ++c) {
                        float d_acc = host_dot_mxfp8_mxfp4_block32(
                            q_act.data(), s_act.data(),
                            w2e + static_cast<size_t>(c) * (N_inter / 2),
                            s2e + static_cast<size_t>(c) * (N_inter / 32), N_inter);
                        acc_out[c] += host_round_bf16(d_acc);
                    }
                }
                for (int c = 0; c < K_in; ++c) {
                    out_bf16_bits[static_cast<size_t>(m) * K_in + c] = host_float_to_bf16_bits(acc_out[c]);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
}

// -----------------------------------------------------------------------------
// Routing Builder (Balanced Experts + Unequal Router Weights `{0.31..0.06}`)
// -----------------------------------------------------------------------------
struct RoutingPack {
    int M = 0, E_active = 0, total_pairs = 0;
    std::vector<int32_t> h_active, h_offs, h_rows, h_tok_pair, h_tok_exp;
    std::vector<float> h_tok_w, h_pair_w;
    int32_t *d_active = nullptr, *d_offs = nullptr, *d_rows = nullptr, *d_tok_pair = nullptr;
    float *d_pair_w = nullptr;

    void init(int M_, int E_active_) {
        M = M_; E_active = E_active_; total_pairs = M * 6;
        h_active.resize(E_active);
        for (int i = 0; i < E_active; ++i) h_active[i] = i;

        static constexpr float kUnequalW[6] = {0.31f, 0.23f, 0.17f, 0.13f, 0.10f, 0.06f};
        std::vector<std::vector<std::pair<int, float>>> exp_toks(E_active);
        h_tok_exp.resize(total_pairs);
        h_tok_w.resize(total_pairs);
        h_tok_pair.resize(total_pairs);

        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<int, float>> picked;
            picked.reserve(6);
            for (int k = 0; k < 6; ++k) {
                int ei = (m * 6 + k) % E_active;
                float w = kUnequalW[(m + k) % 6];
                picked.push_back({ei, w});
            }
            // Canonical ascending expert order!
            std::sort(picked.begin(), picked.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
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
// Verification Test 1: Astra #C Counterexample (`rw = 0.3f`) on Live GB10 & CPU
// -----------------------------------------------------------------------------
static bool verify_astra_c_counterexample() {
    uint16_t *d_before, *d_after;
    CUDA_CHECK(cudaMalloc(&d_before, sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_after, sizeof(uint16_t)));
    astra_c_counterexample_gpu_kernel<<<1, 32>>>(0.3f, d_before, d_after);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint16_t gpu_before = 0, gpu_after = 0;
    CUDA_CHECK(cudaMemcpy(&gpu_before, d_before, sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gpu_after, d_after, sizeof(uint16_t), cudaMemcpyDeviceToHost));
    cudaFree(d_before); cudaFree(d_after);

    // Independent CPU calculation for rw=0.3f, a=1.0f, W2=1.0f
    float h_bef = host_round_bf16(0.3f * 1.0f); // 0.30078125
    uint8_t s_bef = host_ue8m0_from_amax_fp8(std::fabs(h_bef));
    float sc_bef = host_decode_ue8m0(s_bef);
    uint32_t inv_bits_bef = (254u - static_cast<uint32_t>(s_bef)) << 23;
    float inv_bef; std::memcpy(&inv_bef, &inv_bits_bef, 4);
    uint8_t q_bef = host_encode_fp8_e4m3_rn(h_bef * inv_bef);
    uint16_t cpu_before = host_float_to_bf16_bits(host_decode_fp8_e4m3(q_bef) * sc_bef);

    float h_aft = host_round_bf16(1.0f);
    uint8_t s_aft = host_ue8m0_from_amax_fp8(std::fabs(h_aft));
    float sc_aft = host_decode_ue8m0(s_aft);
    uint32_t inv_bits_aft = (254u - static_cast<uint32_t>(s_aft)) << 23;
    float inv_aft; std::memcpy(&inv_aft, &inv_bits_aft, 4);
    uint8_t q_aft = host_encode_fp8_e4m3_rn(h_aft * inv_aft);
    uint16_t cpu_after = host_float_to_bf16_bits(0.3f * (host_decode_fp8_e4m3(q_aft) * sc_aft));

    float v_bef = host_bf16_bits_to_float(gpu_before);
    float v_aft = host_bf16_bits_to_float(gpu_after);
    bool ok = (gpu_before == 0x3EA0u) && (gpu_after == 0x3E9Au)
           && (gpu_before == cpu_before) && (gpu_after == cpu_after)
           && (gpu_before != gpu_after);
    std::printf("[ASTRA #C COUNTEREXAMPLE rw=0.3] GPU before-quant = %.8f (0x%04X) | after-W2 = %.8f (0x%04X) | CPU matches GPU = %s (%s)\n",
                v_bef, gpu_before, v_aft, gpu_after,
                (gpu_before == cpu_before && gpu_after == cpu_after) ? "YES" : "NO",
                ok ? "PASS!!" : "FAIL!!");
    return ok;
}

// -----------------------------------------------------------------------------
// Benchmark Runner: Compare Standard N8K32 vs Fable #5 + Multi-N vs Weight-Stationary W2
// -----------------------------------------------------------------------------
enum class W13Kind { StandardN8K32, Fable5WeightAsA };
enum class W2Kind  { MultiN_M64, WeightStationary_FlippedGrid };

template <W13Kind W13_K, int M_SUB_13, W2Kind W2_K, int M_SUB_2, int N_BAND>
static void run_bench(
    const char* label,
    int M, int E_active, bool cold_flush,
    const uint8_t* d_x_fp8, const uint8_t* d_x_sc,
    const uint4* d_w1_n8, const uint32_t* d_s1_n8,
    const uint4* d_w3_n8, const uint32_t* d_s3_n8,
    const uint4* d_w13_f5, const uint32_t* d_s13_f5,
    const uint8_t* d_w2_n8, const uint8_t* d_s2_n8,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    __nv_bfloat16* d_pair_tile, __nv_bfloat16* d_out_bf16,
    uint8_t* d_flush, size_t flush_n,
    const std::vector<uint16_t>* cpu_ref_bits = nullptr
) {
    constexpr int K_in = 5120, N_inter = 576;
    constexpr int N_LOOPS = N_BAND / 64;
    const int n_bands = K_in / N_BAND;

    RoutingPack rp;
    rp.init(M, E_active);

    const dim3 g13(N_inter / 64, E_active); // 9 CTAs x 256 threads (64 cols/CTA, 2x fewer x_fp8 loads!)
    const dim3 g2_ws(N_BAND / 64, E_active); // Flipped grid: all N_BAND/64 CTAs of expert ei share L2!
    constexpr int GATH_WPT = (N_BAND >= 2048) ? 4 : ((N_BAND >= 1024) ? 2 : 1);
    const int gather_blocks = (M * GATH_WPT + 7) / 8;

    if constexpr (W2_K == W2Kind::MultiN_M64) {
        CUDA_CHECK(cudaFuncSetAttribute(
            v06_n8k32_w2_multin_exact1214_kernel<M_SUB_2, N_LOOPS>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    } else {
        CUDA_CHECK(cudaFuncSetAttribute(
            v06_ws_reg_w2_band_exact1214_kernel<M_SUB_2>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }

    auto launch_w13 = [&](cudaStream_t st) {
        if constexpr (W13_K == W13Kind::StandardN8K32) {
            v06_n8k32_w1w3_exact1214_kernel<M_SUB_13><<<g13, 256, 0, st>>>(
                d_x_fp8, d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
                d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8,
                d_act_fp8, d_act_sc, K_in, N_inter);
        } else {
            v06_fable5_w1w3_exact1214_kernel<M_SUB_13><<<g13, 256, 0, st>>>(
                d_x_fp8, d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
                d_w13_f5, d_s13_f5, d_act_fp8, d_act_sc, K_in, N_inter);
        }
    };

    const bool pin_pair_tile = (static_cast<size_t>(rp.total_pairs) * N_BAND * 2ull <= 20ull * 1024 * 1024);

    auto launch_w2g = [&](cudaStream_t st) {
        for (int b = 0; b < n_bands; ++b) {
            const int nb_start = b * N_BAND;
            if constexpr (W2_K == W2Kind::MultiN_M64) {
                v06_n8k32_w2_multin_exact1214_kernel<M_SUB_2, N_LOOPS><<<E_active, 256, 0, st>>>(
                    d_act_fp8, d_act_sc, rp.d_offs, rp.d_active,
                    d_w2_n8, d_s2_n8, d_pair_tile, K_in, nb_start, pin_pair_tile);
            } else {
                v06_ws_reg_w2_band_exact1214_kernel<M_SUB_2><<<g2_ws, 256, 0, st>>>(
                    d_act_fp8, d_act_sc, rp.d_offs, rp.d_active,
                    d_w2_n8, d_s2_n8, d_pair_tile, K_in, nb_start, N_BAND, pin_pair_tile);
            }
            v06_canonical_gather_band_exact1214_kernel<N_BAND, GATH_WPT><<<gather_blocks, 256, 0, st>>>(
                d_pair_tile, rp.d_tok_pair, d_out_bf16, M, K_in, nb_start);
        }
    };

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    launch_w13(st);
    launch_w2g(st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    if (cpu_ref_bits != nullptr) {
        std::vector<uint16_t> got_bits(static_cast<size_t>(M) * K_in);
        CUDA_CHECK(cudaMemcpy(got_bits.data(), d_out_bf16, got_bits.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        double max_abs = 0.0;
        for (size_t i = 0; i < got_bits.size(); ++i) {
            if (got_bits[i] != (*cpu_ref_bits)[i]) {
                diffs++;
                double d = std::abs(double(host_bf16_bits_to_float(got_bits[i]))
                                  - double(host_bf16_bits_to_float((*cpu_ref_bits)[i])));
                max_abs = std::max(max_abs, d);
            }
        }
        std::printf("  [VERIFY %s] exact_bf16_bit_diffs = %zu / %zu | max_abs = %.3e (%s)\n",
                    label, diffs, got_bits.size(), max_abs, (diffs == 0) ? "0-ULP EXACT PASS!!" : "FAIL!!");
        if (diffs != 0) {
            std::fprintf(stderr, "ERROR: Non-zero bit diffs for %s!\n", label);
            std::exit(1);
        }
    }

    // Capture CUDA Graph for zero-launch-overhead band dispatch
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_w13(st);
    launch_w2g(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    cudaEvent_t ev0, ev1, ev2;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));

    const int iters = cold_flush ? 12 : (M >= 16384 ? 5 : 8);
    float sum_w13 = 0.0f, sum_w2g = 0.0f, sum_graph = 0.0f;
    for (int it = 0; it < iters; ++it) {
        if (cold_flush) CUDA_CHECK(cudaMemsetAsync(d_flush, it & 255, flush_n, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        launch_w13(st);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        launch_w2g(st);
        CUDA_CHECK(cudaEventRecord(ev2, st));
        CUDA_CHECK(cudaEventSynchronize(ev2));
        float t13, t2g;
        CUDA_CHECK(cudaEventElapsedTime(&t13, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t2g, ev1, ev2));
        sum_w13 += t13;
        sum_w2g += t2g;

        if (cold_flush) CUDA_CHECK(cudaMemsetAsync(d_flush, (it + 7) & 255, flush_n, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float tg;
        CUDA_CHECK(cudaEventElapsedTime(&tg, ev0, ev1));
        sum_graph += tg;
    }
    const float ms_w13 = sum_w13 / iters;
    const float ms_w2g = sum_w2g / iters;
    const float ms_tot = sum_graph / iters;
    const double flops = 2.0 * double(rp.total_pairs) * (2.0 * K_in * N_inter + K_in * N_inter);
    const double tflops = flops / (ms_tot * 1e9);
    const double w13_bytes = double(E_active) * 2.0 * N_inter * K_in * (0.5 + 1.0 / 32.0);
    const double w2_bytes  = double(E_active) * 1.0 * K_in * N_inter * (0.5 + 1.0 / 32.0);
    const double tok_s_40l = double(M) / ((ms_tot * 40.0) * 1e-3);

    std::printf("[%-38s | NB=%4d] W13=%6.3fms (%5.1fGB/s) | W2+G=%6.3fms (%5.1fGB/s) | TOT=%6.3fms/L (%5.1f TF | %6.1fms x40L | %7.0f tok/s)\n",
                label, N_BAND,
                ms_w13, w13_bytes / (ms_w13 * 1e6),
                ms_w2g, w2_bytes / (ms_w2g * 1e6),
                ms_tot, tflops, ms_tot * 40.0f, tok_s_40l);

    cudaGraphExecDestroy(ex);
    cudaGraphDestroy(gr);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaStreamDestroy(st);
    rp.destroy();
}

} // namespace ds41::v06

int main() {
    using namespace ds41::v06;
    std::printf("=== ds41-fast v0.6 LIVE GB10: Official 1214 Exact Expert.forward + 16K Weight-Stationary MoE ===\n");

    // 1. Verify Astra #C counterexample (`rw=0.3`: 0.3125 [0x3EA0] != 0.30078125 [0x3E9A])
    if (!verify_astra_c_counterexample()) return 1;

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

    uint4 *d_w1_n8, *d_w3_n8, *d_w13_f5;
    uint32_t *d_s1_n8, *d_s3_n8, *d_s13_f5;
    uint8_t *d_w2_n8, *d_s2_n8;
    CUDA_CHECK(cudaMalloc(&d_w1_n8, w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3_n8, w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_n8, s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s3_n8, s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_f5, 2 * w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s13_f5, 2 * s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_n8, static_cast<size_t>(E) * (K_in / 8) * kW2NgBytes));
    CUDA_CHECK(cudaMalloc(&d_s2_n8, static_cast<size_t>(E) * (K_in / 8) * kW2NgScaleBytes));

    const int total13 = E * (N_inter / 8) * (K_in / 128) * 32;
    pack_w13_to_n8k32_kernel<<<(total13 + 255) / 256, 256>>>(d_w1_row, d_s1_row, d_w1_n8, d_s1_n8, E, N_inter, K_in);
    pack_w13_to_n8k32_kernel<<<(total13 + 255) / 256, 256>>>(d_w3_row, d_s3_row, d_w3_n8, d_s3_n8, E, N_inter, K_in);
    pack_w13_to_fable5_interleaved_kernel<<<(total13 + 255) / 256, 256>>>(
        d_w1_row, d_s1_row, d_w3_row, d_s3_row, d_w13_f5, d_s13_f5, E, N_inter, K_in);
    const int total2_warps = E * (K_in / 8);
    pack_w2_to_n8k32_kernel<<<(total2_warps + 7) / 8, 256>>>(d_w2_row, d_s2_row, d_w2_n8, d_s2_n8, E, K_in);

    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc, *d_flush;
    __nv_bfloat16 *d_pair_tile, *d_out_bf16;
    const size_t x_bytes = static_cast<size_t>(M_MAX) * K_in;
    const size_t xs_bytes = static_cast<size_t>(M_MAX) * (K_in / 32);
    CUDA_CHECK(cudaMalloc(&d_x_fp8, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_sc,  xs_bytes));
    CUDA_CHECK(cudaMalloc(&d_act_fp8, static_cast<size_t>(P_MAX) * N_inter));
    CUDA_CHECK(cudaMalloc(&d_act_sc,  static_cast<size_t>(P_MAX) * (N_inter / 32)));
    CUDA_CHECK(cudaMalloc(&d_pair_tile, static_cast<size_t>(P_MAX) * 1024 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16,  static_cast<size_t>(M_MAX) * K_in * sizeof(__nv_bfloat16)));
    const size_t flush_n = 64 * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_n));

    init_random_fp8_act_kernel<<<(x_bytes + 255) / 256, 256>>>(d_x_fp8, x_bytes, d_x_sc, xs_bytes, 0x44444444u);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 2. Build Independent CPU Golden Reference for M=64 (95 active experts, unequal weights {0.31..0.06})
    const int M_VER = 64, E_VER = 95;
    std::vector<uint8_t> h_x_fp8(static_cast<size_t>(M_VER) * K_in);
    std::vector<uint8_t> h_x_sc(static_cast<size_t>(M_VER) * (K_in / 32));
    std::vector<uint8_t> h_w1(static_cast<size_t>(E_VER) * N_inter * (K_in / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E_VER) * N_inter * (K_in / 32));
    std::vector<uint8_t> h_w3(h_w1.size()), h_s3(h_s1.size());
    std::vector<uint8_t> h_w2(static_cast<size_t>(E_VER) * K_in * (N_inter / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E_VER) * K_in * (N_inter / 32));
    CUDA_CHECK(cudaMemcpy(h_x_fp8.data(), d_x_fp8, h_x_fp8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_x_sc.data(),  d_x_sc,  h_x_sc.size(),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w1.data(), d_w1_row, h_w1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s1.data(), d_s1_row, h_s1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w3.data(), d_w3_row, h_w3.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s3.data(), d_s3_row, h_s3.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w2.data(), d_w2_row, h_w2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2.data(), d_s2_row, h_s2.size(), cudaMemcpyDeviceToHost));

    // Free raw row weights now that packed N8K32 + Fable5 + host verification copies exist
    cudaFree(d_w1_row); cudaFree(d_s1_row); cudaFree(d_w3_row); cudaFree(d_s3_row);
    cudaFree(d_w2_row); cudaFree(d_s2_row);

    RoutingPack rp_ver;
    rp_ver.init(M_VER, E_VER);
    std::vector<uint16_t> cpu_ref_m64;
    host_ref_exact1214_moe_forward(
        M_VER, K_in, N_inter, h_x_fp8.data(), h_x_sc.data(),
        rp_ver.h_tok_exp, rp_ver.h_tok_w,
        h_w1.data(), h_s1.data(), h_w3.data(), h_s3.data(), h_w2.data(), h_s2.data(),
        cpu_ref_m64);
    rp_ver.destroy();

    std::printf("\n--- [1] M=64 (95 exp, C16 Cold-L2) + FULL 0-ULP EXACT 1214 CPU REF VERIFICATION ---\n");
    run_bench<W13Kind::StandardN8K32, 1, W2Kind::MultiN_M64, 1, 5120>(
        "M=64  StdN8K32 + MultiN-1Band-W2", 64, 95, true,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n, &cpu_ref_m64);
    run_bench<W13Kind::StandardN8K32, 1, W2Kind::WeightStationary_FlippedGrid, 1, 5120>(
        "M=64  StdN8K32 + WS-1Band-W2", 64, 95, true,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n, &cpu_ref_m64);
    run_bench<W13Kind::Fable5WeightAsA, 1, W2Kind::MultiN_M64, 1, 5120>(
        "M=64  Fable5-W13 -> Conn MultiN-1B", 64, 95, true,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n, &cpu_ref_m64);
    run_bench<W13Kind::Fable5WeightAsA, 1, W2Kind::WeightStationary_FlippedGrid, 1, 5120>(
        "M=64  Fable5-W13 -> Conn WS-1Band-W2", 64, 95, true,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n, &cpu_ref_m64);

    std::printf("\n--- [2] M=2048 (384 exp x 32 rows) PREFILL ---\n");
    run_bench<W13Kind::StandardN8K32, 2, W2Kind::MultiN_M64, 2, 256>(
        "M=2048 StdN8K32 + MultiN-W2 (M32)", 2048, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 2, W2Kind::MultiN_M64, 2, 512>(
        "M=2048 StdN8K32 + MultiN-W2 (M32)", 2048, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 4, W2Kind::MultiN_M64, 2, 512>(
        "M=2048 Fable5-W13 -> Conn MultiN-W2", 2048, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 4, W2Kind::WeightStationary_FlippedGrid, 2, 512>(
        "M=2048 Fable5-W13 -> Conn WS-Flip-W2", 2048, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);

    std::printf("\n--- [3] M=4096 (384 exp x 64 rows) PREFILL ---\n");
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 256>(
        "M=4096 StdN8K32 + MultiN-W2 (M64)", 4096, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 512>(
        "M=4096 StdN8K32 + MultiN-W2 (M64)", 4096, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 256>(
        "M=4096 Fable5-W13 -> Conn MultiN-W2", 4096, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 512>(
        "M=4096 Fable5-W13 -> Conn MultiN-W2", 4096, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::WeightStationary_FlippedGrid, 4, 256>(
        "M=4096 Fable5-W13 -> Conn WS-Flip-W2", 4096, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);

    std::printf("\n--- [4] M=8192 (384 exp x 128 rows) WEIGHT-STATIONARY PREFILL ---\n");
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 128>(
        "M=8192 StdN8K32 + MultiN-W2 (M64)", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 256>(
        "M=8192 StdN8K32 + MultiN-W2 (M64)", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 512>(
        "M=8192 StdN8K32 + MultiN-W2 (M64)", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::WeightStationary_FlippedGrid, 4, 256>(
        "M=8192 StdN8K32 + WS-Flip-W2 (M64)", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 128>(
        "M=8192 Fable5-W13 -> Conn MultiN-W2", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 256>(
        "M=8192 Fable5-W13 -> Conn MultiN-W2", 8192, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);

    std::printf("\n--- [5] M=16384 (384 exp x 256 rows) WEIGHT-STATIONARY PREFILL ---\n");
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 128>(
        "M=16384 StdN8K32 + MultiN-W2 (M64)", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 256>(
        "M=16384 StdN8K32 + MultiN-W2 (M64)", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::MultiN_M64, 4, 512>(
        "M=16384 StdN8K32 + MultiN-W2 (M64)", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::StandardN8K32, 4, W2Kind::WeightStationary_FlippedGrid, 4, 256>(
        "M=16384 StdN8K32 + WS-Flip-W2 (M64)", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 128>(
        "M=16384 Fable5-W13 -> Conn MultiN-W2", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 256>(
        "M=16384 Fable5-W13 -> Conn MultiN-W2", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);
    run_bench<W13Kind::Fable5WeightAsA, 8, W2Kind::MultiN_M64, 4, 512>(
        "M=16384 Fable5-W13 -> Conn MultiN-W2", 16384, 384, false,
        d_x_fp8, d_x_sc, d_w1_n8, d_s1_n8, d_w3_n8, d_s3_n8, d_w13_f5, d_s13_f5,
        d_w2_n8, d_s2_n8, d_act_fp8, d_act_sc, d_pair_tile, d_out_bf16, d_flush, flush_n);

    return 0;
}

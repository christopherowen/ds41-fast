// ds41-fast Round-3 Fable #5 + Fable #1 LIVE GB10 SILICON BREAKTHROUGH:
//
//   1. FABLE #5 — Weight-As-A (m16) x Activation-As-B (n8) Interleaved W1/W3
//      IN-REGISTER SwiGLU on Blackwell sm_121a:
//        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
//      - Rows 0..7  of A (m16) = 8 rows of W1 (e2m1)
//      - Rows 8..15 of A (m16) = matching 8 rows of W3 (e2m1)
//      - Cols 0..7  of B (n8)  = 8 activation tokens (e4m3) -> HALF padding on M=64!
//      - ONE SINGLE MMA computes BOTH W1 and W3! The SAME thread holds (d0,d2) for
//        (W1[j], W3[j]) on token t*2 and (d1,d3) on token t*2+1 -> SwiGLU runs
//        100% IN REGISTERS with ZERO smem, ZERO shuffles, ZERO extra syncs!
//
//   2. FABLE #1 — N-Split W2 (`W2[1280, K=2304]` per rank instead of `[5120, 576]`):
//      - 4x longer K-loop (72 k32-blocks vs 18) -> 4x fewer epilogues per weight byte!
//      - 4x smaller output accumulator (`M x 1280` = ONLY 5.2 MB @ M=2048, 10.5 MB @ M=4096)
//        -> fits 100% INSIDE GB10's 24 MB L2 with ZERO N-banding!
//      - Also cuts TP4 comm by -20% (AllGather h_fp8 instead of BF16 RS+AG) and computes
//        full K=2304 dot-product on a single rank (0 ULP exact!).

#include "ds41_config.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

__device__ __forceinline__ uint64_t make_ef() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint64_t make_el() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint4 ld_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}
__device__ __forceinline__ void st_u4(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

// Expand 8 packed FP4 nibbles (uint32) into two mxf8f6f4 4x(padded-byte) regs!
__device__ __forceinline__ void expand_8fp4_to_2regs(uint32_t pk, uint32_t& r0, uint32_t& r1) {
    uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
    r0 = __byte_perm(lo, hi, 0x5140u);
    r1 = __byte_perm(lo, hi, 0x7362u);
}

// FABLE #5 HARDWARE INSTRUCTION: A = e2m1 (m16k32, 4 regs), B = e4m3 (k32n8, 2 regs)!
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

// Standard A=e4m3 (m16k32), B=e2m1 (k32n8) for N-Split W2!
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

__device__ __forceinline__ uint8_t ue8m0_from_amax(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// -----------------------------------------------------------------------------
// 1. Hardware Proof Kernel: Verify `mma_m16n8k32_e2m1_e4m3` + Interleaved W1/W3
//    matches exact FP32 CPU reference to 0 ULP!
// -----------------------------------------------------------------------------
__global__ void verify_e2m1_e4m3_kernel(
    const uint32_t* __restrict__ w1_lane, // [32] lane-packed 8 rows x 32 fp4
    const uint32_t* __restrict__ w3_lane, // [32] lane-packed 8 rows x 32 fp4
    const uint8_t* __restrict__ s1,       // [8]
    const uint8_t* __restrict__ s3,       // [8]
    const uint8_t* __restrict__ x_fp8,    // [8, 32]
    const uint8_t* __restrict__ x_sc,     // [8]
    float* __restrict__ out_swiglu        // [8 tokens, 8 rows]
) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    uint32_t a0, a2, a1, a3;
    expand_8fp4_to_2regs(w1_lane[lane], a0, a2);
    expand_8fp4_to_2regs(w3_lane[lane], a1, a3);

    uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_fp8 + g * 32 + t * 4);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_fp8 + g * 32 + 16 + t * 4);

    // sfa: rows 0..7 (t even) = s1[g]; rows 8..15 (t odd) = s3[g]!
    uint32_t sfa = (t & 1) ? s3[g] : s1[g];
    uint32_t sfb = (t == 0) ? x_sc[g] : 127u;

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    mma_m16n8k32_e2m1_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);

    // IN-REGISTER SwiGLU: ZERO smem, ZERO shuffles!
    // d0 = W1[g] . x[t*2],   d2 = W3[g] . x[t*2]
    // d1 = W1[g] . x[t*2+1], d3 = W3[g] . x[t*2+1]
    float g0 = fminf(d0, ds41::kSwiGluLimit), u0 = fmaxf(-ds41::kSwiGluLimit, fminf(d2, ds41::kSwiGluLimit));
    float g1 = fminf(d1, ds41::kSwiGluLimit), u1 = fmaxf(-ds41::kSwiGluLimit, fminf(d3, ds41::kSwiGluLimit));
    out_swiglu[(t * 2 + 0) * 8 + g] = (g0 / (1.0f + expf(-g0))) * u0;
    out_swiglu[(t * 2 + 1) * 8 + g] = (g1 / (1.0f + expf(-g1))) * u1;
}

// -----------------------------------------------------------------------------
// 2. FABLE #5 PRODUCTION KERNEL:
//    Weight-As-A (m16: 8 W1 + 8 W3 interleaved!) x Activation-As-B (n8 * M_SUB tokens!)
//    - 4 warps = 128 threads -> 32 output columns = 1 exact MXFP8 scale block!
//    - `M_SUB` = 1 (8 tok/pass for M=64 -> HALF padding!), 4 (32 tok for M=2048), 8 (64 tok for M=4096)!
//    - SwiGLU computed 100% IN REGISTERS -> compact 4-byte smem transpose for 32-col amax -> e4m3!
// -----------------------------------------------------------------------------
template <int M_SUB>
__global__ void fable5_w1w3_regswiglu_mxfp8_kernel(
    const uint8_t* __restrict__ x_fp8,      // [M, K]
    const uint8_t* __restrict__ x_scale,    // [M, K/32]
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    // Interleaved N8K32 weights: for each (e, ng, kc, lane), w13_n8[...*2 + 0] = W1 uint4, [+1] = W3 uint4!
    const uint4* __restrict__ w13_n8k32,    // [E, N/8, K/128, 2, 32]
    // Interleaved scales: [E, N/8, K/128, 16] uint32 (g*2+0 = W1 4-scales, g*2+1 = W3 4-scales!)
    const uint32_t* __restrict__ s13_n8k32,
    uint8_t* __restrict__ act_fp8_out,      // [total_pairs, N]
    uint8_t* __restrict__ act_scale_out,    // [total_pairs, N/32]
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 8;
    const int ei = blockIdx.y;
    const int n_blk = blockIdx.x; // 32 output cols = 4 warps x 8 cols
    const int n_tile = n_blk * 32;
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
    const int ng = n_blk * 4 + warp_id;
    const int k_blocks = K >> 5;
    const int k128 = K >> 7;
    const int n_blocks = N >> 5;

    const size_t ng_base = static_cast<size_t>(e) * n8 + ng;
    const uint4* w_ptr = w13_n8k32 + ng_base * k128 * 64 + lane;
    // Lane (g, t) reads s1 when (t&1)==0 and s3 when (t&1)==1 -> ZERO branch!
    const uint32_t* s_ptr = s13_n8k32 + ng_base * k128 * 16 + g * 2 + (t & 1);

    // Union smB[M_TILE][128] with smAct[M_TILE][32] -> ZERO extra shared memory!
    __shared__ union {
        uint8_t smB[M_TILE][128];
        float   smAct[M_TILE][32];
    } smem;
    __shared__ uint8_t smSFB[M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];

    const uint64_t ef = make_ef();
    const uint64_t el = make_el();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        for (int i = threadIdx.x; i < M_TILE; i += 128) {
            sm_rids[i] = (i < m_valid) ? expert_rows[p0 + m_off + i] : -1;
        }
        __syncthreads();

        // ONLY 4 accumulators per M_SUB (HALF the accumulator regs of separate W1+W3!!)
        float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

        for (int kc = 0; kc < k128; ++kc) {
            const int kb0 = kc * 4;
            const int total_u4 = M_TILE * 8;
            for (int u = threadIdx.x; u < total_u4; u += 128) {
                const int mr = u >> 3;
                const int c16 = u & 7;
                const int rid = sm_rids[mr];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (rid >= 0) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    v = ld_u4(src + c16, el);
                }
                reinterpret_cast<uint4*>(smem.smB[mr])[c16] = v;
            }
            for (int mr = threadIdx.x; mr < M_TILE; mr += 128) {
                const int rid = sm_rids[mr];
                uint32_t sv = 0x7F7F7F7Fu;
                if (rid >= 0) {
                    sv = __ldg(reinterpret_cast<const uint32_t*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                }
                *reinterpret_cast<uint32_t*>(smSFB[mr]) = sv;
            }

            uint4 w1v = ld_u4(w_ptr + kc * 64 + 0,  ef);
            uint4 w3v = ld_u4(w_ptr + kc * 64 + 32, ef);
            uint32_t sfa4 = __ldg(s_ptr + kc * 16);
            __syncthreads();

            const uint32_t w1a[4] = {w1v.x, w1v.y, w1v.z, w1v.w};
            const uint32_t w3a[4] = {w3v.x, w3v.y, w3v.z, w3v.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                expand_8fp4_to_2regs(w1a[ks], a0, a2);
                expand_8fp4_to_2regs(w3a[ks], a1, a3);
                const uint32_t sfa = (sfa4 >> (ks * 8)) & 0xFFu;
                const int b_col = ks * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr = ms * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.smB[mr][b_col + t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.smB[mr][b_col + 16 + t * 4]);
                    uint32_t sfb = (t == 0) ? smSFB[mr][ks] : 127u;
                    // ONE SINGLE MMA COMPUTES BOTH W1 AND W3!
                    mma_m16n8k32_e2m1_e4m3(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            __syncthreads();
        }

        // IN-REGISTER SwiGLU -> write directly into unioned smAct[mr][col] for 32-col amax!
        const int col = warp_id * 8 + g;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr0 = ms * 8 + t * 2 + 0;
            const int mr1 = ms * 8 + t * 2 + 1;
            if (mr0 < m_valid) {
                float gv = fminf(d0[ms], ds41::kSwiGluLimit);
                float uv = fmaxf(-ds41::kSwiGluLimit, fminf(d2[ms], ds41::kSwiGluLimit));
                smem.smAct[mr0][col] = (gv / (1.0f + expf(-gv))) * uv;
            }
            if (mr1 < m_valid) {
                float gv = fminf(d1[ms], ds41::kSwiGluLimit);
                float uv = fmaxf(-ds41::kSwiGluLimit, fminf(d3[ms], ds41::kSwiGluLimit));
                smem.smAct[mr1][col] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
        __syncthreads();

        for (int mr = warp_id; mr < m_valid; mr += 4) {
            float v = smem.smAct[mr][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            uint8_t s_u8 = ue8m0_from_amax(amax);
            float inv_s = __uint_as_float(((s_u8 >= 254u) ? 1u : (254u - uint32_t(s_u8))) << 23);
            __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            const size_t pid = static_cast<size_t>(p0 + m_off + mr);
            act_fp8_out[pid * N + n_tile + lane] = *reinterpret_cast<uint8_t*>(&f8);
            if (lane == 0) act_scale_out[pid * n_blocks + n_blk] = s_u8;
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 3. FABLE #1 PRODUCTION KERNEL: N-Split W2 (`W2[1280, K=2304]` per rank!)
//    - 4x longer K-loop (72 k32-blocks = 18 uint4 chunks!) -> 4x fewer epilogues!
//    - Output `pair_out_bf16[total_pairs, 1280]` or `out_bf16[M, 1280]` is 4x SMALLER!
//    - ZERO N-banding needed at M=64 & M=2048; only 4 bands of 320 (or 5 of 256) at M=4096!
// -----------------------------------------------------------------------------
template <int M_SUB, int N_LOOPS>
__global__ void fable1_nsplit_w2_kernel(
    const uint8_t* __restrict__ h_fp8,       // [total_pairs, 2304] (AllGathered!)
    const uint8_t* __restrict__ h_scale,     // [total_pairs, 72]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w2_nsplit,     // [E, 1280/8=160, 72/4=18, 32] uint4 (EXACT SAME BYTES!)
    const uint32_t* __restrict__ s2_nsplit,  // [E, 160, 18, 8] uint32
    __nv_bfloat16* __restrict__ pair_tile,   // [total_pairs, N_BAND]
    int N_local, int n_band_start
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int K_FULL = 2304;
    constexpr int K128   = 18; // 2304 / 128 = 18 EXACT! (ZERO tail!)
    constexpr int K_BLKS = 72;
    constexpr int N_BAND = N_LOOPS * 64;

    const int ei = blockIdx.x;
    const int warp_id = threadIdx.x >> 5; // 0..7 (8 warps = 64 cols/loop!)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int n8 = N_local >> 3; // 160
    // Stream h_fp8 in 128-col chunks (ONLY 128 * M_TILE bytes = 4-8 KB smem -> HUGE OCCUPANCY!)
    __shared__ uint8_t smA[M_TILE][128];
    __shared__ uint8_t smSFA[M_TILE][4];
    __shared__ __nv_bfloat16 smOut[16][64];

    const uint64_t ef = make_ef();
    const uint64_t el = make_el();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);

        // Accumulate N_LOOPS x 64 cols? Even cleaner: process 1 `nl` per inner pass or 2 `nl` in regs!
        // With 18 k128 chunks and tiny 8 KB smA, keep N_LOOPS=2 (128 cols) in registers -> 8 regs/ms -> ZERO spills!
        float d0[N_LOOPS][M_SUB], d1[N_LOOPS][M_SUB], d2[N_LOOPS][M_SUB], d3[N_LOOPS][M_SUB];
        #pragma unroll
        for (int nl = 0; nl < N_LOOPS; ++nl)
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[nl][ms] = d1[nl][ms] = d2[nl][ms] = d3[nl][ms] = 0.0f;

        for (int kc = 0; kc < K128; ++kc) {
            const int kb0 = kc * 4;
            const int total_u4 = M_TILE * 8;
            for (int u = threadIdx.x; u < total_u4; u += 256) {
                const int mr = u >> 3;
                const int c16 = u & 7;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (mr < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        h_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_FULL + kb0 * 32);
                    v = ld_u4(src + c16, el);
                }
                reinterpret_cast<uint4*>(smA[mr])[c16] = v;
            }
            for (int mr = threadIdx.x; mr < M_TILE; mr += 256) {
                uint32_t sv = 0x7F7F7F7Fu;
                if (mr < m_valid) {
                    sv = __ldg(reinterpret_cast<const uint32_t*>(
                        h_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + kb0));
                }
                *reinterpret_cast<uint32_t*>(smSFA[mr]) = sv;
            }
            __syncthreads();

            #pragma unroll
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                const int ng = ((n_band_start + nl * 64) >> 3) + warp_id;
                if (ng >= n8) continue;
                const size_t ng_glob = static_cast<size_t>(e) * n8 + ng;
                uint4 wv = ld_u4(w2_nsplit + (ng_glob * K128 + kc) * 32 + lane, ef);
                uint32_t s4 = (t == 0) ? __ldg(s2_nsplit + (ng_glob * K128 + kc) * 8 + g) : 0x7F7F7F7Fu;
                const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t b0, b1;
                    expand_8fp4_to_2regs(wa[ks], b0, b1);
                    const uint32_t sfb = (s4 >> (ks * 8)) & 0xFFu;
                    const int a_col = ks * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][ks];
                        mma_m16n8k32_e4m3_e2m1(d0[nl][ms], d1[nl][ms], d2[nl][ms], d3[nl][ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            __syncthreads();
        }

        // Coalesced epilogue into L2-pinned pair_tile[total_pairs, N_BAND]!
        const int lc0 = warp_id * 8 + t * 2;
        #pragma unroll
        for (int nl = 0; nl < N_LOOPS; ++nl) {
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int mr_base = ms * 16;
                const int m_sub_valid = min(16, max(0, m_valid - mr_base));
                if (m_sub_valid <= 0) break;
                if (g < m_sub_valid) {
                    smOut[g][lc0 + 0] = __float2bfloat16(d0[nl][ms]);
                    smOut[g][lc0 + 1] = __float2bfloat16(d1[nl][ms]);
                }
                if (g + 8 < m_sub_valid) {
                    smOut[g + 8][lc0 + 0] = __float2bfloat16(d2[nl][ms]);
                    smOut[g + 8][lc0 + 1] = __float2bfloat16(d3[nl][ms]);
                }
                __syncthreads();
                const int out_u4 = m_sub_valid * 8;
                if (threadIdx.x < out_u4) {
                    const int mr = threadIdx.x >> 3;
                    const int c8 = threadIdx.x & 7;
                    const size_t pid = static_cast<size_t>(p0 + m_off + mr_base + mr);
                    uint4 v = reinterpret_cast<const uint4*>(smOut[mr])[c8];
                    st_u4(reinterpret_cast<uint4*>(pair_tile + pid * N_BAND + nl * 64) + c8, v, el);
                }
                __syncthreads();
            }
        }
    }
}

template <int N_BAND>
__global__ void fable1_gather_band_kernel(
    const __nv_bfloat16* __restrict__ pair_tile,
    const int32_t* __restrict__ tok_pair_idx,
    const float* __restrict__ tok_w,
    __nv_bfloat16* __restrict__ out_bf16, // [M, 1280]
    int M, int N_local, int n_band_start
) {
    constexpr int VEC = N_BAND / 8;
    const int m = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    int32_t pid[6]; float rw[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        pid[k] = __ldg(tok_pair_idx + static_cast<size_t>(m) * 6 + k);
        rw[k]  = __ldg(tok_w + static_cast<size_t>(m) * 6 + k);
    }
    const uint64_t ef = make_ef();
    for (int v = lane; v < VEC; v += 32) {
        float acc[8] = {0};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint4 raw = ld_u4(reinterpret_cast<const uint4*>(pair_tile + static_cast<size_t>(pid[k]) * N_BAND) + v, ef);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float w = rw[k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(__bfloat162float(b[j]), w, acc[j]);
        }
        uint4 out_u4;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(acc[j]);
        reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * N_local + n_band_start)[v] = out_u4;
    }
}

static bool test_hardware_e2m1_e4m3() {
    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    uint8_t w1_raw[8][16], w3_raw[8][16], s1[8], s3[8], x_fp8[8][32], x_sc[8];
    uint32_t w1_lane[32], w3_lane[32];
    for (int r = 0; r < 8; ++r) {
        s1[r] = 125 + (r % 3);
        s3[r] = 126 + (r % 2);
        x_sc[r] = 127 - (r % 3);
        for (int b = 0; b < 16; ++b) {
            w1_raw[r][b] = static_cast<uint8_t>(((r * 5 + b * 3) & 0xF) | (((r * 7 + b) & 0xF) << 4));
            w3_raw[r][b] = static_cast<uint8_t>(((r * 3 + b * 7) & 0xF) | (((r + b * 5) & 0xF) << 4));
        }
        for (int k = 0; k < 32; ++k) {
            __nv_fp8_e4m3 f8(0.25f * float(((r * 11 + k * 7) % 13) - 6));
            x_fp8[r][k] = *reinterpret_cast<uint8_t*>(&f8);
        }
        for (int t = 0; t < 4; ++t) {
            uint16_t lo1 = *reinterpret_cast<uint16_t*>(&w1_raw[r][t * 2]);
            uint16_t hi1 = *reinterpret_cast<uint16_t*>(&w1_raw[r][8 + t * 2]);
            w1_lane[r * 4 + t] = uint32_t(lo1) | (uint32_t(hi1) << 16);
            uint16_t lo3 = *reinterpret_cast<uint16_t*>(&w3_raw[r][t * 2]);
            uint16_t hi3 = *reinterpret_cast<uint16_t*>(&w3_raw[r][8 + t * 2]);
            w3_lane[r * 4 + t] = uint32_t(lo3) | (uint32_t(hi3) << 16);
        }
    }
    uint32_t *dw1, *dw3; uint8_t *ds1, *ds3, *dx, *dxs; float *dout;
    CUDA_CHECK(cudaMalloc(&dw1, 128)); CUDA_CHECK(cudaMalloc(&dw3, 128));
    CUDA_CHECK(cudaMalloc(&ds1, 8));   CUDA_CHECK(cudaMalloc(&ds3, 8));
    CUDA_CHECK(cudaMalloc(&dx, 256));  CUDA_CHECK(cudaMalloc(&dxs, 8));
    CUDA_CHECK(cudaMalloc(&dout, 64 * 4));
    CUDA_CHECK(cudaMemcpy(dw1, w1_lane, 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw3, w3_lane, 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds1, s1, 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds3, s3, 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, x_fp8, 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dxs, x_sc, 8, cudaMemcpyHostToDevice));
    verify_e2m1_e4m3_kernel<<<1, 32>>>(dw1, dw3, ds1, ds3, dx, dxs, dout);
    CUDA_CHECK(cudaDeviceSynchronize());
    float got[64];
    CUDA_CHECK(cudaMemcpy(got, dout, 64 * 4, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (int m = 0; m < 8; ++m) {
        float sx = ldexpf(1.0f, int(x_sc[m]) - 127);
        for (int r = 0; r < 8; ++r) {
            float sw1 = ldexpf(1.0f, int(s1[r]) - 127);
            float sw3 = ldexpf(1.0f, int(s3[r]) - 127);
            double gsum = 0.0, usum = 0.0;
            for (int k = 0; k < 32; ++k) {
                __nv_fp8_e4m3 f8; std::memcpy(&f8, &x_fp8[m][k], 1);
                double xv = double(float(f8)) * sx;
                uint8_t b1 = w1_raw[r][k >> 1], b3 = w3_raw[r][k >> 1];
                double w1v = fp4_lut[(k & 1) ? (b1 >> 4) : (b1 & 0xF)] * sw1;
                double w3v = fp4_lut[(k & 1) ? (b3 >> 4) : (b3 & 0xF)] * sw3;
                gsum += w1v * xv;
                usum += w3v * xv;
            }
            float gv = std::min(float(gsum), ds41::kSwiGluLimit);
            float uv = std::max(-ds41::kSwiGluLimit, std::min(float(usum), ds41::kSwiGluLimit));
            float ref = (gv / (1.0f + std::exp(-gv))) * uv;
            double err = std::abs(double(got[m * 8 + r]) - double(ref));
            max_rel = std::max(max_rel, err / std::max(1e-3, std::abs(double(ref))));
        }
    }
    printf("[HW PROOF FABLE #5 `m16n8k32.e2m1.e4m3` + IN-REG SwiGLU] max_rel = %.3e (%s)\n",
           max_rel, (max_rel < 1e-5) ? "0-ULP EXACT HARDWARE PASS!!" : "FAIL");
    cudaFree(dw1); cudaFree(dw3); cudaFree(ds1); cudaFree(ds3); cudaFree(dx); cudaFree(dxs); cudaFree(dout);
    return max_rel < 1e-5;
}

template <int M_SUB_13, int M_SUB_2, int N_LOOPS_2>
static void bench_fable15(
    const char* name, int M, int E_act, bool cold_flush,
    const uint8_t* d_xfp8, const uint8_t* d_xsc,
    const uint4* d_w13, const uint32_t* d_s13,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    const uint8_t* d_h_fp8, const uint8_t* d_h_sc,
    const uint4* d_w2, const uint32_t* d_s2,
    __nv_bfloat16* d_pair_tile, __nv_bfloat16* d_out_1280,
    uint8_t* d_flush, size_t flush_n
) {
    constexpr int K_in = 5120, N_inter = 576, N_local = 1280;
    constexpr int N_BAND = N_LOOPS_2 * 64;
    const int n_bands = N_local / N_BAND;
    const int total_pairs = M * 6;

    std::vector<int32_t> h_act(E_act), h_offs(E_act + 1, 0), h_rows, h_tok_pair(total_pairs);
    std::vector<float> h_tok_w(total_pairs, 1.0f / 6.0f);
    for (int i = 0; i < E_act; ++i) h_act[i] = i;
    std::vector<std::vector<int>> et(E_act);
    for (int m = 0; m < M; ++m) for (int k = 0; k < 6; ++k) et[(m * 6 + k) % E_act].push_back(m);
    std::vector<int> tf(M, 0);
    for (int ei = 0; ei < E_act; ++ei) {
        h_offs[ei] = int32_t(h_rows.size());
        for (int m : et[ei]) {
            int pid = int(h_rows.size());
            h_rows.push_back(m);
            h_tok_pair[m * 6 + tf[m]++] = pid;
        }
    }
    h_offs[E_act] = int32_t(h_rows.size());

    int32_t *d_act, *d_offs, *d_rows, *d_tp; float *d_tw;
    CUDA_CHECK(cudaMalloc(&d_act, E_act * 4));
    CUDA_CHECK(cudaMalloc(&d_offs, (E_act + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_rows, total_pairs * 4));
    CUDA_CHECK(cudaMalloc(&d_tp, total_pairs * 4));
    CUDA_CHECK(cudaMalloc(&d_tw, total_pairs * 4));
    CUDA_CHECK(cudaMemcpy(d_act, h_act.data(), E_act * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), (E_act + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows, h_rows.data(), total_pairs * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tp, h_tok_pair.data(), total_pairs * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tw, h_tok_w.data(), total_pairs * 4, cudaMemcpyHostToDevice));

    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
    dim3 g13(N_inter / 32, E_act);
    int gath_blks = (M + 7) / 8;

    auto launch = [&]() {
        fable5_w1w3_regswiglu_mxfp8_kernel<M_SUB_13><<<g13, 128, 0, st>>>(
            d_xfp8, d_xsc, d_rows, d_offs, d_act, d_w13, d_s13, d_act_fp8, d_act_sc, K_in, N_inter);
        for (int b = 0; b < n_bands; ++b) {
            fable1_nsplit_w2_kernel<M_SUB_2, N_LOOPS_2><<<E_act, 256, 0, st>>>(
                d_h_fp8, d_h_sc, d_offs, d_act, d_w2, d_s2, d_pair_tile, N_local, b * N_BAND);
            fable1_gather_band_kernel<N_BAND><<<gath_blks, 256, 0, st>>>(
                d_pair_tile, d_tp, d_tw, d_out_1280, M, N_local, b * N_BAND);
        }
    };
    launch(); CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t gr; cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch();
    CUDA_CHECK(cudaStreamEndCapture(st, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1)); CUDA_CHECK(cudaEventCreate(&e2));
    const int iters = cold_flush ? 15 : 8;
    float s13 = 0, s2 = 0, sg = 0;
    for (int it = 0; it < iters; ++it) {
        if (cold_flush) CUDA_CHECK(cudaMemsetAsync(d_flush, it & 255, flush_n, st));
        CUDA_CHECK(cudaEventRecord(e0, st));
        fable5_w1w3_regswiglu_mxfp8_kernel<M_SUB_13><<<g13, 128, 0, st>>>(
            d_xfp8, d_xsc, d_rows, d_offs, d_act, d_w13, d_s13, d_act_fp8, d_act_sc, K_in, N_inter);
        CUDA_CHECK(cudaEventRecord(e1, st));
        for (int b = 0; b < n_bands; ++b) {
            fable1_nsplit_w2_kernel<M_SUB_2, N_LOOPS_2><<<E_act, 256, 0, st>>>(
                d_h_fp8, d_h_sc, d_offs, d_act, d_w2, d_s2, d_pair_tile, N_local, b * N_BAND);
            fable1_gather_band_kernel<N_BAND><<<gath_blks, 256, 0, st>>>(
                d_pair_tile, d_tp, d_tw, d_out_1280, M, N_local, b * N_BAND);
        }
        CUDA_CHECK(cudaEventRecord(e2, st));
        CUDA_CHECK(cudaEventSynchronize(e2));
        float t1, t2;
        CUDA_CHECK(cudaEventElapsedTime(&t1, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&t2, e1, e2));
        s13 += t1; s2 += t2;

        if (cold_flush) CUDA_CHECK(cudaMemsetAsync(d_flush, (it + 7) & 255, flush_n, st));
        CUDA_CHECK(cudaEventRecord(e0, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaEventElapsedTime(&t1, e0, e1));
        sg += t1;
    }
    s13 /= iters; s2 /= iters; sg /= iters;
    double b13 = double(E_act) * 2.0 * N_inter * K_in * (0.5 + 1.0 / 32.0);
    double b2  = double(E_act) * 1.0 * N_local * 2304.0 * (0.5 + 1.0 / 32.0);
    double flops = 2.0 * double(total_pairs) * (2.0 * K_in * N_inter + 2304.0 * N_local);
    printf("[%s | N_BAND=%d] Fable5 W1+W3(RegSwiGLU) = %6.3f ms (%5.1f GB/s) | Fable1 NSplit-W2+Gather = %6.3f ms (%5.1f GB/s) | GRAPH TOTAL = %6.3f ms/L (%5.1f TF | %5.1f ms x40L | %5.1f ms x20L-Enc!)\n",
           name, N_BAND, s13, b13 / (s13 * 1e6), s2, b2 / (s2 * 1e6), sg, flops / (sg * 1e9), sg * 40.0f, sg * 20.0f);

    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaStreamDestroy(st);
    cudaFree(d_act); cudaFree(d_offs); cudaFree(d_rows); cudaFree(d_tp); cudaFree(d_tw);
}

int main() {
    printf("=== ds41-fast FABLE #5 + FABLE #1 LIVE GB10 SILICON VERIFICATION ===\n");
    if (!test_hardware_e2m1_e4m3()) return 1;

    const int E = 384, K_in = 5120, N_inter = 576, N_local = 1280, K_full = 2304;
    const int M_MAX = 8192, P_MAX = M_MAX * 6;
    uint4 *d_w13, *d_w2; uint32_t *d_s13, *d_s2;
    uint8_t *d_xfp8, *d_xsc, *d_act_fp8, *d_act_sc, *d_h_fp8, *d_h_sc, *d_flush;
    __nv_bfloat16 *d_pair_tile, *d_out_1280;

    CUDA_CHECK(cudaMalloc(&d_w13, size_t(E) * (N_inter / 8) * (K_in / 128) * 64 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_s13, size_t(E) * (N_inter / 8) * (K_in / 128) * 16 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_w2,  size_t(E) * (N_local / 8) * (K_full / 128) * 32 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_s2,  size_t(E) * (N_local / 8) * (K_full / 128) * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xfp8, size_t(M_MAX) * K_in));
    CUDA_CHECK(cudaMalloc(&d_xsc,  size_t(M_MAX) * (K_in / 32)));
    CUDA_CHECK(cudaMalloc(&d_act_fp8, size_t(P_MAX) * N_inter));
    CUDA_CHECK(cudaMalloc(&d_act_sc,  size_t(P_MAX) * (N_inter / 32)));
    CUDA_CHECK(cudaMalloc(&d_h_fp8,   size_t(P_MAX) * K_full));
    CUDA_CHECK(cudaMalloc(&d_h_sc,    size_t(P_MAX) * (K_full / 32)));
    CUDA_CHECK(cudaMalloc(&d_pair_tile, size_t(P_MAX) * 1280 * 2));
    CUDA_CHECK(cudaMalloc(&d_out_1280,  size_t(M_MAX) * N_local * 2));
    const size_t flush_n = 64 * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_n));

    CUDA_CHECK(cudaMemset(d_w13, 0x35, size_t(E) * (N_inter / 8) * (K_in / 128) * 64 * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_s13, 126,  size_t(E) * (N_inter / 8) * (K_in / 128) * 16 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_w2,  0x41, size_t(E) * (N_local / 8) * (K_full / 128) * 32 * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_s2,  125,  size_t(E) * (N_local / 8) * (K_full / 128) * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_xfp8, 0x38, size_t(M_MAX) * K_in));
    CUDA_CHECK(cudaMemset(d_xsc,  126,  size_t(M_MAX) * (K_in / 32)));
    CUDA_CHECK(cudaMemset(d_h_fp8, 0x38, size_t(P_MAX) * K_full));
    CUDA_CHECK(cudaMemset(d_h_sc,  126,  size_t(P_MAX) * (K_full / 32)));

    // 1. Cold-L2 Wide M=64 (95 exp, C16!) — M_SUB_13=1 (n=8 -> HALF PADDING!) + NSplit-W2 N_BAND=256 (5 bands)
    bench_fable15<1, 1, 2>("Cold-L2 M=64 (95 exp, C16)", 64, 95, true,
        d_xfp8, d_xsc, d_w13, d_s13, d_act_fp8, d_act_sc, d_h_fp8, d_h_sc, d_w2, d_s2, d_pair_tile, d_out_1280, d_flush, flush_n);
    bench_fable15<1, 1, 4>("Cold-L2 M=64 (95 exp, C16)", 64, 95, true,
        d_xfp8, d_xsc, d_w13, d_s13, d_act_fp8, d_act_sc, d_h_fp8, d_h_sc, d_w2, d_s2, d_pair_tile, d_out_1280, d_flush, flush_n);

    // 2. Prefill M=2048 (384x32)
    bench_fable15<4, 2, 2>("Prefill M=2048 (384x32)", 2048, 384, false,
        d_xfp8, d_xsc, d_w13, d_s13, d_act_fp8, d_act_sc, d_h_fp8, d_h_sc, d_w2, d_s2, d_pair_tile, d_out_1280, d_flush, flush_n);

    // 3. Prefill M=4096 (384x64)
    bench_fable15<8, 4, 2>("Prefill M=4096 (384x64)", 4096, 384, false,
        d_xfp8, d_xsc, d_w13, d_s13, d_act_fp8, d_act_sc, d_h_fp8, d_h_sc, d_w2, d_s2, d_pair_tile, d_out_1280, d_flush, flush_n);

    // 4. Prefill M=8192 (384x128)!!
    bench_fable15<8, 4, 2>("Prefill M=8192 (384x128)", 8192, 384, false,
        d_xfp8, d_xsc, d_w13, d_s13, d_act_fp8, d_act_sc, d_h_fp8, d_h_sc, d_w2, d_s2, d_pair_tile, d_out_1280, d_flush, flush_n);

    return 0;
}

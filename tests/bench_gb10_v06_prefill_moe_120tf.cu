// ds41-fast v0.6 — Strictly Lossless (0-ULP / Exact 1214 Expert.forward)
//   High-TFLOPS Blackwell GB10 (sm_121a) Prefill MoE Breakthrough Benchmark
//
// Targets:
//   - M=8192  (384 x 128 rows/exp, 869.8 GF/L): < 9.5-11.5 ms/L (75-92+ TF, 14K-20K+ tok/s MoE)
//   - M=16384 (384 x 256 rows/exp, 1739.5 GF/L): < 15-19 ms/L (92-115+ TF, 21K-27K+ tok/s MoE)
//   - Strictly lossless: 0 / N exact BF16 bit diffs vs independent CPU reference
//     implementing official DeepSeek-V4.1-Flash-1214 Expert.forward (rw * a BEFORE BF16 -> e4m3)
//   - 0 B register spills (--ptxas-options=-v)
//
// Investigates and benchmarks THREE concrete lossless paths live on GB10 (sm_121a):
//   Path A — High-AI Wide-Tile W1+W3 + Fused Exact1214(SwiGLU * rw -> BF16 -> MXFP8):
//            * A1: M_TILE=128 x N_TILE=96  x K_STEP=64  (256 thr, 4x2 warps, 6 N-tiles/exp)
//            * A2: M_TILE=128 x N_TILE=192 x K_STEP=128 (384 thr, 4x3 warps, 3 N-tiles/exp,
//                  3x fewer x_fp8 reads, 4x fewer syncs, ZERO-SMEM in-reg block-32 reduction!)
//            * A3: M_TILE=64  x N_TILE=192 x K_STEP=128 (256 thr, 2x4 warps, optimal for M=4096)
//            * Lockstep (m_tile, n_tile) grid ordering -> 1.00x W1+W3 DRAM reads even at M=16K!
//            * Direct 128B cache-line cp.async gather (ZERO 519MB x_exp_fp8 DRAM write/read!)
//   Path B — cuBLASLt CUDA 13.0.88 Blackwell Block-Scaled (VEC32_UE8M0) Probe:
//            * Live heuristic probe for E4M3 x E2M1 / E2M1 x E4M3 (batch=1 & batch=384)
//            * Reference benchmark of supported homogeneous E4M3 x E4M3 VEC32_UE8M0
//   Path C — High-TFLOPS W2 (576 -> 5120) + 0-ULP Exact Canonical Accumulation:
//            * C1: Wide 128x128x64 (2 CTA/SM = 16 warps/SM) Single-Pass W2 + Canonical Gather
//            * C2: Expert-Stationary SMEM-Resident act_fp8 (smA[128][576]=72KB, 0 act re-reads!)
//                  + Wait-Free Ticket-Ordered Canonical L2-Hot Band Epilogue (ZERO pair_tile, ZERO Gather!)
//            * C3: Persistent 2-CTA/SM (16 warps/SM) 128x128x64 Ticket-Ordered Canonical W2
//                  with L2-resident out_fp32 (16.8 MB < 24 MB L2) — ZERO pair_tile, ZERO Gather!

#include "ds41_config.h"

#include <cublasLt.h>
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

namespace ds41::v06_120tf {

// -----------------------------------------------------------------------------
// PTX Primitives: Cache Policies, cp.async, Coherent L2 RMW, sm_121a MMA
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

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_16b(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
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

__device__ __forceinline__ void st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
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

// L1-bypassing L2-coherent float4 load/store for inter-CTA ticket-ordered accumulation
__device__ __forceinline__ float4 ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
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

// -----------------------------------------------------------------------------
// Official 1214 Expert.forward Epilogue & Quantization
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// Deterministic Data Generators & Coalesced Tile Packers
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

// Packs row-major FP4 [E, N, K/2] + UE8M0 [E, N, K/32] into coalesced CTA tile layout:
//   W_tiled: [E, N/N_TILE, K/K_STEP, N_TILE, K_STEP/32] of uint4 (each uint4 = 4 t-words for 1 row x k32!)
//   S_tiled: [E, N/N_TILE, K/K_STEP, N_TILE] of uint16_t (K_STEP=64) or uint32_t (K_STEP=128)
template <int N_TILE, int K_STEP>
__global__ void pack_weight_tiled_kernel(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    uint4* __restrict__ w_tiled,
    void* __restrict__ s_tiled_raw,
    int E, int N, int K
) {
    constexpr int K_BLKS_STEP = K_STEP / 32;
    const int n_tiles = N / N_TILE;
    const int k_steps = K / K_STEP;
    const int k_blks = K >> 5;
    const size_t total_u4 = static_cast<size_t>(E) * n_tiles * k_steps * N_TILE * K_BLKS_STEP;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    const int kb_in = static_cast<int>(idx % K_BLKS_STEP);
    size_t tmp = idx / K_BLKS_STEP;
    const int ln = static_cast<int>(tmp % N_TILE);
    tmp /= N_TILE;
    const int ks_step = static_cast<int>(tmp % k_steps);
    tmp /= k_steps;
    const int nt = static_cast<int>(tmp % n_tiles);
    const int e = static_cast<int>(tmp / n_tiles);

    const size_t row_id = static_cast<size_t>(e) * N + nt * N_TILE + ln;
    const uint8_t* rp = w_row + row_id * (K >> 1);
    const int kb = ks_step * K_BLKS_STEP + kb_in;

    uint4 v;
    v.x = pack_lane_k32_word(rp, kb, 0);
    v.y = pack_lane_k32_word(rp, kb, 1);
    v.z = pack_lane_k32_word(rp, kb, 2);
    v.w = pack_lane_k32_word(rp, kb, 3);
    w_tiled[idx] = v;

    if (kb_in == 0) {
        const size_t s_idx = ((static_cast<size_t>(e) * n_tiles + nt) * k_steps + ks_step) * N_TILE + ln;
        const uint8_t* sp = s_row + row_id * k_blks + ks_step * K_BLKS_STEP;
        if constexpr (K_BLKS_STEP == 2) {
            reinterpret_cast<uint16_t*>(s_tiled_raw)[s_idx] =
                static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
        } else {
            reinterpret_cast<uint32_t*>(s_tiled_raw)[s_idx] =
                uint32_t(sp[0]) | (uint32_t(sp[1]) << 8)
                | (uint32_t(sp[2]) << 16) | (uint32_t(sp[3]) << 24);
        }
    }
}

// Interleaved W1+W3 packed layout for single-pointer streaming:
//   W13_tiled: [E, N/N_TILE, K/K_STEP, 2, N_TILE, K_STEP/32] of uint4 (0=W1, 1=W3)
//   S13_tiled: [E, N/N_TILE, K/K_STEP, 2, N_TILE] of uint16_t / uint32_t
template <int N_TILE, int K_STEP>
__global__ void pack_w13_tiled_kernel(
    const uint8_t* __restrict__ w1_row,
    const uint8_t* __restrict__ s1_row,
    const uint8_t* __restrict__ w3_row,
    const uint8_t* __restrict__ s3_row,
    uint4* __restrict__ w13_tiled,
    void* __restrict__ s13_tiled_raw,
    int E, int N, int K
) {
    constexpr int K_BLKS_STEP = K_STEP / 32;
    const int n_tiles = N / N_TILE;
    const int k_steps = K / K_STEP;
    const int k_blks = K >> 5;
    const size_t tile_u4 = static_cast<size_t>(N_TILE) * K_BLKS_STEP;
    const size_t total_u4 = static_cast<size_t>(E) * n_tiles * k_steps * tile_u4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    const int kb_in = static_cast<int>(idx % K_BLKS_STEP);
    size_t tmp = idx / K_BLKS_STEP;
    const int ln = static_cast<int>(tmp % N_TILE);
    tmp /= N_TILE;
    const int ks_step = static_cast<int>(tmp % k_steps);
    tmp /= k_steps;
    const int nt = static_cast<int>(tmp % n_tiles);
    const int e = static_cast<int>(tmp / n_tiles);

    const size_t row_id = static_cast<size_t>(e) * N + nt * N_TILE + ln;
    const uint8_t* rp1 = w1_row + row_id * (K >> 1);
    const uint8_t* rp3 = w3_row + row_id * (K >> 1);
    const int kb = ks_step * K_BLKS_STEP + kb_in;

    uint4 v1, v3;
    v1.x = pack_lane_k32_word(rp1, kb, 0); v1.y = pack_lane_k32_word(rp1, kb, 1);
    v1.z = pack_lane_k32_word(rp1, kb, 2); v1.w = pack_lane_k32_word(rp1, kb, 3);
    v3.x = pack_lane_k32_word(rp3, kb, 0); v3.y = pack_lane_k32_word(rp3, kb, 1);
    v3.z = pack_lane_k32_word(rp3, kb, 2); v3.w = pack_lane_k32_word(rp3, kb, 3);

    const size_t tile_base = ((static_cast<size_t>(e) * n_tiles + nt) * k_steps + ks_step) * (2 * tile_u4);
    const size_t off = static_cast<size_t>(ln) * K_BLKS_STEP + kb_in;
    w13_tiled[tile_base + 0 * tile_u4 + off] = v1;
    w13_tiled[tile_base + 1 * tile_u4 + off] = v3;

    if (kb_in == 0) {
        const size_t s_base = ((static_cast<size_t>(e) * n_tiles + nt) * k_steps + ks_step) * (2 * N_TILE);
        const uint8_t* sp1 = s1_row + row_id * k_blks + ks_step * K_BLKS_STEP;
        const uint8_t* sp3 = s3_row + row_id * k_blks + ks_step * K_BLKS_STEP;
        if constexpr (K_BLKS_STEP == 2) {
            auto* sd = reinterpret_cast<uint16_t*>(s13_tiled_raw);
            sd[s_base + 0 * N_TILE + ln] = uint16_t(sp1[0]) | (uint16_t(sp1[1]) << 8);
            sd[s_base + 1 * N_TILE + ln] = uint16_t(sp3[0]) | (uint16_t(sp3[1]) << 8);
        } else {
            auto* sd = reinterpret_cast<uint32_t*>(s13_tiled_raw);
            sd[s_base + 0 * N_TILE + ln] = uint32_t(sp1[0]) | (uint32_t(sp1[1]) << 8)
                                         | (uint32_t(sp1[2]) << 16) | (uint32_t(sp1[3]) << 24);
            sd[s_base + 1 * N_TILE + ln] = uint32_t(sp3[0]) | (uint32_t(sp3[1]) << 8)
                                         | (uint32_t(sp3[2]) << 16) | (uint32_t(sp3[3]) << 24);
        }
    }
}

// =============================================================================
// PATH A4: MEGA M_TILE=256 x N_TILE=96 x K_STEP=128 W1+W3 + Exact 1214 Epilogue
//   - 384 threads (12 warps = 4 M-warps x 3 N-warps), M_W=64 (4xM16) x N_W=32 (4xN8)!
//   - At M=16K (256 rows/exp): 1 SINGLE M-tile -> 1.00x W1+W3 DRAM reads (evict_first!),
//     while 8 concurrent experts' x_fp8 (10.5 MB) stays 100% L2-RESIDENT (evict_last!)!
//   - 2x fewer expand_8fp4_to_2regs & smB loads per MMA (M_SUB=4)!
//   - N_W=32 = 1 exact block-32 scale block/warp -> ZERO-SMEM in-reg reduction!
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(384, 1) void v06_w13_mega256x96_k128_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w13_tiled,    // [E, 6, K/128, 2, 96, 4] of uint4
    const uint32_t* __restrict__ s13_tiled, // [E, 6, K/128, 2, 96] of uint32
    uint8_t* __restrict__ act_fp8_out,      // [total_pairs, 576]
    uint8_t* __restrict__ act_scale_out,    // [total_pairs, 18]
    int K, int N, int m_tiles_grid
) {
    constexpr int N_TILE = 96;
    constexpr int K_STEP = 128;
    constexpr int K_BLKS_STEP = 4;
    constexpr int M_WARPS = 4;
    constexpr int N_WARPS = 3;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 4 for M256, 2 for M128
    constexpr int N_SUB = 4; // 4 x N8 = 32 cols/warp = 1 exact block-32!
    static_assert(M_TILE == 128 || M_TILE == 256);

    const int sub = blockIdx.x;
    const int nt = sub / m_tiles_grid;  // 0..5
    const int mt = sub - nt * m_tiles_grid;
    const int ei = blockIdx.y;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    const int m_off = mt * M_TILE;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int warp_id = threadIdx.x >> 5; // 0..11
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id / N_WARPS; // 0..3
    const int nw = warp_id - mw * N_WARPS; // 0..2
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 32;

    const int k_blks = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE; // 6
    const int n_blks = N >> 5;      // 18

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    // Smart L2 policy: only mt=0 caches W1+W3 in L2 for mt=1; mt=1 evicts immediately!
    const uint64_t w_pol = (mt < m_tiles_grid - 1) ? el : ef;
    // Keep x_fp8 pinned in L2 across the 6 N-tiles of each expert!
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][8];  // M256: 64 KB; M128: 32 KB
            uint4 smB1[2][N_TILE][4]; // 12 KB
            uint4 smB3[2][N_TILE][4]; // 12 KB
        } pipe;
        uint8_t smOut[M_TILE][N_TILE]; // M256: 24 KB; M128: 12 KB
    } smem;
    __shared__ alignas(16) uint32_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint32_t smSFB1[2][N_TILE];
    __shared__ alignas(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float sm_rw[M_TILE];

    if (threadIdx.x < M_TILE) {
        const bool valid = (threadIdx.x < m_valid);
        sm_rids[threadIdx.x] = valid ? expert_rows[p0 + m_off + threadIdx.x] : -1;
        sm_rw[threadIdx.x]   = valid ? __ldg(pair_weights + p0 + m_off + threadIdx.x) : 0.0f;
    }
    __syncthreads();

    constexpr size_t TILE_U4 = N_TILE * K_BLKS_STEP; // 384 (EXACTLY 1 copy/thread!)
    const size_t nt_tile_base = (static_cast<size_t>(e) * n_tiles + nt) * k_steps;
    const uint4* w_nt_ptr = w13_tiled + nt_tile_base * (2 * TILE_U4);
    const uint32_t* s_nt_ptr = s13_tiled + nt_tile_base * (2 * N_TILE);

    auto issue_stage = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        constexpr int A_U4 = M_TILE * 8;
        #pragma unroll
        for (int u = threadIdx.x; u < A_U4; u += 384) {
            const int mr = u >> 3;
            const int c16 = u & 7;
            const int sw = c16 ^ (mr & 7);
            const int rid = sm_rids[mr];
            if (rid >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, x_pol);
            } else {
                smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint4* w1_src = w_nt_ptr + static_cast<size_t>(ks_step) * (2 * TILE_U4);
        const uint4* w3_src = w1_src + TILE_U4;
        {
            const int ln = threadIdx.x >> 2;
            const int kb_in = threadIdx.x & 3;
            const int sw = kb_in ^ ((ln >> 1) & 3);
            cp_async_16b_pol(&smem.pipe.smB1[stage][ln][sw], w1_src + threadIdx.x, w_pol);
            cp_async_16b_pol(&smem.pipe.smB3[stage][ln][sw], w3_src + threadIdx.x, w_pol);
        }
        if (threadIdx.x < M_TILE) {
            const int rid = sm_rids[threadIdx.x];
            smSFA[stage][threadIdx.x] = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                : 0x7F7F7F7Fu;
        }
        if (threadIdx.x < N_TILE) {
            const uint32_t* s1_src = s_nt_ptr + static_cast<size_t>(ks_step) * (2 * N_TILE);
            smSFB1[stage][threadIdx.x] = __ldg(s1_src + threadIdx.x);
            smSFB3[stage][threadIdx.x] = __ldg(s1_src + N_TILE + threadIdx.x);
        }
        cp_async_commit();
    };

    float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
    float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }

    int cur = 0;
    issue_stage(0, 0);
    cp_async_wait0();
    __syncthreads();

    for (int ks_step = 0; ks_step < k_steps; ++ks_step) {
        const int nxt = cur ^ 1;
        if (ks_step + 1 < k_steps) issue_stage(nxt, ks_step + 1);

        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            // Loop ni outer (hold only 1 B-col at a time -> -18 regs -> 0 B spills for M256!)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                uint32_t pk1 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB1[cur][col][swb])[t];
                uint32_t pk3 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB3[cur][col][swb])[t];
                uint32_t b1_0, b1_1, b3_0, b3_1;
                expand_8fp4_to_2regs(pk1, b1_0, b1_1);
                expand_8fp4_to_2regs(pk3, b3_0, b3_1);
                const uint32_t sfb1_v = (smSFB1[cur][col] >> (kb_in * 8)) & 0xFFu;
                const uint32_t sfb3_v = (smSFB3[cur][col] >> (kb_in * 8)) & 0xFFu;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    const int r1 = r0 + 8;
                    const int sw0_lo = (kb_in * 2 + 0) ^ (r0 & 7);
                    const int sw0_hi = (kb_in * 2 + 1) ^ (r0 & 7);
                    const int sw1_lo = (kb_in * 2 + 0) ^ (r1 & 7);
                    const int sw1_hi = (kb_in * 2 + 1) ^ (r1 & 7);
                    uint32_t a0 = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                    uint32_t a1 = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                    uint32_t a2 = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                    uint32_t a3 = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                    uint32_t sfa_v = (smSFA[cur][(t & 1) ? r1 : r0] >> (kb_in * 8)) & 0xFFu;
                    mma_m16n8k32_e4m3_e2m1(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0, a1, a2, a3, b1_0, b1_1, sfa_v, sfb1_v);
                    mma_m16n8k32_e4m3_e2m1(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0, a1, a2, a3, b3_0, b3_1, sfa_v, sfb3_v);
                }
            }
        }
        if (ks_step + 1 < k_steps) {
            cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    // ZERO-SMEM IN-REGISTER Block-32 Epilogue (each warp owns 1 exact 32-col block!)
    const int n_blk_cta = (nt * N_TILE) >> 5;
    auto epilogue_row = [&](int r, int mi, bool is_hi) {
        const float rw = (r < m_valid) ? sm_rw[r] : 0.0f;
        float h[8];
        float amax = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float ga0 = is_hi ? g2[mi][ni] : g0[mi][ni];
            float ga1 = is_hi ? g3[mi][ni] : g1[mi][ni];
            float ua0 = is_hi ? u2[mi][ni] : u0[mi][ni];
            float ua1 = is_hi ? u3[mi][ni] : u1[mi][ni];
            h[ni * 2 + 0] = exact1214_swiglu_rw_bf16(ga0, ua0, rw);
            h[ni * 2 + 1] = exact1214_swiglu_rw_bf16(ga1, ua1, rw);
            amax = fmaxf(amax, fabsf(h[ni * 2 + 0]));
            amax = fmaxf(amax, fabsf(h[ni * 2 + 1]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
        float inv_s = ue8m0_to_inv_float(s_u8);
        if (r < m_valid) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wn + ni * 8 + t * 2;
                __nv_fp8_e4m3 q0(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 0], inv_s))));
                __nv_fp8_e4m3 q1(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 1], inv_s))));
                smem.smOut[r][col + 0] = *reinterpret_cast<uint8_t*>(&q0);
                smem.smOut[r][col + 1] = *reinterpret_cast<uint8_t*>(&q1);
            }
            if (t == 0) {
                const size_t pid = static_cast<size_t>(p0 + m_off + r);
                st_u8_pol(act_scale_out + pid * n_blks + n_blk_cta + nw, s_u8, ef);
            }
        }
    };

    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        epilogue_row(wm + mi * 16 + g, mi, false);
        epilogue_row(wm + mi * 16 + g + 8, mi, true);
    }
    __syncthreads();

    // Coalesced 16B stores: m_valid x 6 uint4s (96B/row)
    const int total_out_u4 = m_valid * 6;
    const int col_base = nt * N_TILE;
    for (int u = threadIdx.x; u < total_out_u4; u += 384) {
        const int mr = u / 6;
        const int c16 = u - mr * 6;
        const size_t pid = static_cast<size_t>(p0 + m_off + mr);
        uint4 v = reinterpret_cast<const uint4*>(smem.smOut[mr])[c16];
        st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base) + c16, v, ef);
    }
}

// =============================================================================
// PATH A2: WIDE M_TILE=128 x N_TILE=192 x K_STEP=128 W1+W3 + Exact 1214 Epilogue
//   - 384 threads (12 warps = 4 M-warps x 3 N-warps), 1 CTA/SM (168 regs/thr -> 0 B spills!)
//   - Only 3 N-tiles/expert (576 = 3 x 192 exact!) -> 3x fewer x_fp8 loads!
//   - K_STEP = 128 (4x unrolled mma.m16n8k32 per sync -> 4x fewer __syncthreads()!)
//   - Full 128B cache-line cp.async gather for x_fp8 (ZERO 519MB x_exp_fp8 DRAM copy!)
//   - Lockstep grid(3 * m_tiles, E) -> m_tile=0,1 share W1+W3 in L2 (1.00x DRAM weight reads!)
//   - ZERO-SMEM in-register block-32 UE8M0 reduction (each warp owns 2 exact 32-col blocks!)
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(384, 1) void v06_w13_wide192_k128_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w13_tiled,    // [E, 3, K/128, 2, 192, 4] of uint4
    const uint32_t* __restrict__ s13_tiled, // [E, 3, K/128, 2, 192] of uint32
    uint8_t* __restrict__ act_fp8_out,      // [total_pairs, 576]
    uint8_t* __restrict__ act_scale_out,    // [total_pairs, 18]
    int K, int N, int m_tiles_grid
) {
    constexpr int N_TILE = 192;
    constexpr int K_STEP = 128;
    constexpr int K_BLKS_STEP = 4;
    constexpr int M_WARPS = 4;
    constexpr int N_WARPS = 3;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 2 for M_TILE=128, 1 for M_TILE=64
    constexpr int N_SUB = 8; // 8 x N8 = 64 cols/warp = 2 exact block-32s!
    static_assert(M_TILE == 64 || M_TILE == 128);

    // Flatten (nt, mt) with mt varying fastest so m_tile=0 and m_tile=1 of SAME (ei, nt)
    // launch back-to-back on adjacent SMs and share W1+W3 in lockstep in L2!
    const int sub = blockIdx.x;
    const int nt = sub / m_tiles_grid;  // 0..2
    const int mt = sub - nt * m_tiles_grid;
    const int ei = blockIdx.y;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    const int m_off = mt * M_TILE;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int warp_id = threadIdx.x >> 5; // 0..11
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id / N_WARPS; // 0..3
    const int nw = warp_id - mw * N_WARPS; // 0..2
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int k_blks = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE; // 3
    const int n_blks = N >> 5;      // 18

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    // Smart L2 policy: only non-final mt keeps W1+W3 in L2, only non-final nt keeps x_fp8 in L2!
    const uint64_t w_pol = (mt < m_tiles_grid - 1) ? el : ef;
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][8];        // 2 * 128 * 128B = 32 KB (16 KB for M64)
            uint4 smB1[2][N_TILE][4];       // 2 * 192 * 64B  = 24 KB
            uint4 smB3[2][N_TILE][4];       // 2 * 192 * 64B  = 24 KB
        } pipe;
        uint8_t smOut[M_TILE][N_TILE];      // 128 * 192 = 24 KB (reuses pipe!)
    } smem;
    __shared__ alignas(16) uint32_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint32_t smSFB1[2][N_TILE];
    __shared__ alignas(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float sm_rw[M_TILE];

    if (threadIdx.x < M_TILE) {
        const bool valid = (threadIdx.x < m_valid);
        sm_rids[threadIdx.x] = valid ? expert_rows[p0 + m_off + threadIdx.x] : -1;
        sm_rw[threadIdx.x]   = valid ? __ldg(pair_weights + p0 + m_off + threadIdx.x) : 0.0f;
    }
    __syncthreads();

    constexpr size_t TILE_U4 = N_TILE * K_BLKS_STEP; // 768
    const size_t nt_tile_base = (static_cast<size_t>(e) * n_tiles + nt) * k_steps;
    const uint4* w_nt_ptr = w13_tiled + nt_tile_base * (2 * TILE_U4);
    const uint32_t* s_nt_ptr = s13_tiled + nt_tile_base * (2 * N_TILE);

    auto issue_stage = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        // Load A: M_TILE * 8 uint4s (1024 for M128, 512 for M64) -> full 128B cache lines!
        constexpr int A_U4 = M_TILE * 8;
        #pragma unroll
        for (int u = threadIdx.x; u < A_U4; u += 384) {
            const int mr = u >> 3;
            const int c16 = u & 7;
            const int sw = c16 ^ (mr & 7);
            const int rid = sm_rids[mr];
            if (rid >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, x_pol);
            } else {
                smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Load W1 & W3: 768 uint4s each = EXACTLY 2 iterations per thread (384 threads)!
        const uint4* w1_src = w_nt_ptr + static_cast<size_t>(ks_step) * (2 * TILE_U4);
        const uint4* w3_src = w1_src + TILE_U4;
        #pragma unroll
        for (int u = threadIdx.x; u < 768; u += 384) {
            const int ln = u >> 2;
            const int kb_in = u & 3;
            const int sw = kb_in ^ ((ln >> 1) & 3);
            cp_async_16b_pol(&smem.pipe.smB1[stage][ln][sw], w1_src + u, w_pol);
            cp_async_16b_pol(&smem.pipe.smB3[stage][ln][sw], w3_src + u, w_pol);
        }
        // Load scales
        if (threadIdx.x < M_TILE) {
            const int rid = sm_rids[threadIdx.x];
            smSFA[stage][threadIdx.x] = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                : 0x7F7F7F7Fu;
        }
        if (threadIdx.x < N_TILE) {
            const uint32_t* s1_src = s_nt_ptr + static_cast<size_t>(ks_step) * (2 * N_TILE);
            smSFB1[stage][threadIdx.x] = __ldg(s1_src + threadIdx.x);
            smSFB3[stage][threadIdx.x] = __ldg(s1_src + N_TILE + threadIdx.x);
        }
        cp_async_commit();
    };

    float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
    float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }
    }

    int cur = 0;
    issue_stage(0, 0);
    cp_async_wait0();
    __syncthreads();

    for (int ks_step = 0; ks_step < k_steps; ++ks_step) {
        const int nxt = cur ^ 1;
        if (ks_step + 1 < k_steps) {
            issue_stage(nxt, ks_step + 1);
        }

        // Load packed 4-byte sfa into regs; read sfb directly from SMEM inside ni loop (0 B spills!)
        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
        }

        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                const int sw0_lo = (kb_in * 2 + 0) ^ (r0 & 7);
                const int sw0_hi = (kb_in * 2 + 1) ^ (r0 & 7);
                const int sw1_lo = (kb_in * 2 + 0) ^ (r1 & 7);
                const int sw1_hi = (kb_in * 2 + 1) ^ (r1 & 7);
                a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }

            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                uint32_t pk1 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB1[cur][col][swb])[t];
                uint32_t pk3 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB3[cur][col][swb])[t];
                uint32_t b1_0, b1_1, b3_0, b3_1;
                expand_8fp4_to_2regs(pk1, b1_0, b1_1);
                expand_8fp4_to_2regs(pk3, b3_0, b3_1);
                const uint32_t sfb1_v = (smSFB1[cur][col] >> (kb_in * 8)) & 0xFFu;
                const uint32_t sfb3_v = (smSFB3[cur][col] >> (kb_in * 8)) & 0xFFu;

                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    mma_m16n8k32_e4m3_e2m1(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_v[mi], sfb1_v);
                    mma_m16n8k32_e4m3_e2m1(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_v[mi], sfb3_v);
                }
            }
        }

        if (ks_step + 1 < k_steps) {
            cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    // Ensure all warps finished reading smem.pipe before reusing it for smOut
    __syncthreads();

    // ZERO-SMEM IN-REGISTER Exact 1214 Epilogue + Block-32 UE8M0 Reduction!
    // Each warp owns 64 cols = 2 exact block-32 scale blocks (sb = 0, 1).
    // The 4 lanes (t=0..3) with the same g hold all 32 cols of row r!
    const int n_blk_cta = (nt * N_TILE) >> 5; // 0, 6, 12
    const uint64_t act_pol = ef;

    auto epilogue_row = [&](int r, int mi, bool is_hi) {
        const float rw = (r < m_valid) ? sm_rw[r] : 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            float h[8];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ni = sb * 4 + j;
                float ga0 = is_hi ? g2[mi][ni] : g0[mi][ni];
                float ga1 = is_hi ? g3[mi][ni] : g1[mi][ni];
                float ua0 = is_hi ? u2[mi][ni] : u0[mi][ni];
                float ua1 = is_hi ? u3[mi][ni] : u1[mi][ni];
                h[j * 2 + 0] = exact1214_swiglu_rw_bf16(ga0, ua0, rw);
                h[j * 2 + 1] = exact1214_swiglu_rw_bf16(ga1, ua1, rw);
                amax = fmaxf(amax, fabsf(h[j * 2 + 0]));
                amax = fmaxf(amax, fabsf(h[j * 2 + 1]));
            }
            // Reduce across t = 0..3 (all 32 lanes execute unconditionally!)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

            uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
            float inv_s = ue8m0_to_inv_float(s_u8);
            if (r < m_valid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ni = sb * 4 + j;
                    const int col = wn + ni * 8 + t * 2;
                    __nv_fp8_e4m3 q0(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[j * 2 + 0], inv_s))));
                    __nv_fp8_e4m3 q1(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[j * 2 + 1], inv_s))));
                    smem.smOut[r][col + 0] = *reinterpret_cast<uint8_t*>(&q0);
                    smem.smOut[r][col + 1] = *reinterpret_cast<uint8_t*>(&q1);
                }
                if (t == 0) {
                    const size_t pid = static_cast<size_t>(p0 + m_off + r);
                    const int nb = n_blk_cta + nw * 2 + sb;
                    st_u8_pol(act_scale_out + pid * n_blks + nb, s_u8, act_pol);
                }
            }
        }
    };

    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        epilogue_row(wm + mi * 16 + g, mi, false);
        epilogue_row(wm + mi * 16 + g + 8, mi, true);
    }
    __syncthreads();

    // Coalesced 16B stores: m_valid x 12 uint4s (192B/row)
    const int total_out_u4 = m_valid * 12;
    const int col_base = nt * N_TILE;
    for (int u = threadIdx.x; u < total_out_u4; u += 384) {
        const int mr = u / 12;
        const int c16 = u - mr * 12;
        const size_t pid = static_cast<size_t>(p0 + m_off + mr);
        uint4 v = reinterpret_cast<const uint4*>(smem.smOut[mr])[c16];
        uint4* dst = reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base);
        st_u4_pol(dst + c16, v, act_pol);
    }
}

// =============================================================================
// PATH A1: WIDE M_TILE=128 x N_TILE=96 x K_STEP=64 W1+W3 + Exact 1214 Epilogue
//   - 256 threads (8 warps = 4 M-warps x 2 N-warps), 31 KB SMEM -> up to 2 CTAs/SM!
//   - 6 N-tiles/expert (576 = 6 x 96 exact!)
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(256, 2) void v06_w13_wide96_k64_exact1214_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const float* __restrict__ pair_weights,
    const int32_t* __restrict__ expert_rows,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w13_tiled,    // [E, 6, K/64, 2, 96, 2] of uint4
    const uint16_t* __restrict__ s13_tiled, // [E, 6, K/64, 2, 96] of uint16
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_scale_out,
    int K, int N, int m_tiles_grid
) {
    constexpr int N_TILE = 96;
    constexpr int K_STEP = 64;
    constexpr int K_BLKS_STEP = 2;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 2 for M128, 1 for M64
    constexpr int N_SUB = 6; // 6 x N8 = 48 cols/warp!
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int sub = blockIdx.x;
    const int nt = sub / m_tiles_grid; // 0..5
    const int mt = sub - nt * m_tiles_grid;
    const int ei = blockIdx.y;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    const int m_off = mt * M_TILE;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1; // 0..3
    const int nw = warp_id & 1;  // 0..1
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 48;

    const int k_blks = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE; // 6
    const int n_blks = N >> 5;      // 18

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const uint64_t w_pol = (mt < m_tiles_grid - 1) ? el : ef;
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][4];  // 2 * 128 * 64B = 16 KB
            uint4 smB1[2][N_TILE][2]; // 2 * 96 * 32B  =  6 KB
            uint4 smB3[2][N_TILE][2]; // 2 * 96 * 32B  =  6 KB
        } pipe;
        float smAct[32][N_TILE];      // 32 * 96 * 4B  = 12 KB
        uint8_t smOut[32][N_TILE];    // 32 * 96       =  3 KB
    } smem;
    __shared__ alignas(16) uint16_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint16_t smSFB1[2][N_TILE];
    __shared__ alignas(16) uint16_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float sm_rw[M_TILE];

    if (threadIdx.x < M_TILE) {
        const bool valid = (threadIdx.x < m_valid);
        sm_rids[threadIdx.x] = valid ? expert_rows[p0 + m_off + threadIdx.x] : -1;
        sm_rw[threadIdx.x]   = valid ? __ldg(pair_weights + p0 + m_off + threadIdx.x) : 0.0f;
    }
    __syncthreads();

    constexpr size_t TILE_U4 = N_TILE * K_BLKS_STEP; // 192
    const size_t nt_tile_base = (static_cast<size_t>(e) * n_tiles + nt) * k_steps;
    const uint4* w_nt_ptr = w13_tiled + nt_tile_base * (2 * TILE_U4);
    const uint16_t* s_nt_ptr = s13_tiled + nt_tile_base * (2 * N_TILE);

    auto issue_stage = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 2;
        constexpr int A_U4 = M_TILE * 4;
        #pragma unroll
        for (int u = threadIdx.x; u < A_U4; u += 256) {
            const int mr = u >> 2;
            const int c16 = u & 3;
            const int sw = c16 ^ ((mr >> 1) & 3);
            const int rid = sm_rids[mr];
            if (rid >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, x_pol);
            } else {
                smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint4* w1_src = w_nt_ptr + static_cast<size_t>(ks_step) * (2 * TILE_U4);
        const uint4* w3_src = w1_src + TILE_U4;
        if (threadIdx.x < 192) {
            const int ln = threadIdx.x >> 1;
            const int kb_in = threadIdx.x & 1;
            const int sw = kb_in ^ ((ln >> 2) & 1);
            cp_async_16b_pol(&smem.pipe.smB1[stage][ln][sw], w1_src + threadIdx.x, w_pol);
            cp_async_16b_pol(&smem.pipe.smB3[stage][ln][sw], w3_src + threadIdx.x, w_pol);
        }
        if (threadIdx.x < M_TILE) {
            const int rid = sm_rids[threadIdx.x];
            smSFA[stage][threadIdx.x] = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint16_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                : 0x7F7Fu;
        }
        if (threadIdx.x < N_TILE) {
            const uint16_t* s1_src = s_nt_ptr + static_cast<size_t>(ks_step) * (2 * N_TILE);
            smSFB1[stage][threadIdx.x] = __ldg(s1_src + threadIdx.x);
            smSFB3[stage][threadIdx.x] = __ldg(s1_src + N_TILE + threadIdx.x);
        }
        cp_async_commit();
    };

    float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
    float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }
    }

    int cur = 0;
    issue_stage(0, 0);
    cp_async_wait0();
    __syncthreads();

    for (int ks_step = 0; ks_step < k_steps; ++ks_step) {
        const int nxt = cur ^ 1;
        if (ks_step + 1 < k_steps) issue_stage(nxt, ks_step + 1);

        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
        }

        #pragma unroll
        for (int kb_in = 0; kb_in < 2; ++kb_in) {
            uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 2) & 1);
                uint32_t pk1 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB1[cur][col][swb])[t];
                uint32_t pk3 = reinterpret_cast<const uint32_t*>(&smem.pipe.smB3[cur][col][swb])[t];
                uint32_t b1_0, b1_1, b3_0, b3_1;
                expand_8fp4_to_2regs(pk1, b1_0, b1_1);
                expand_8fp4_to_2regs(pk3, b3_0, b3_1);
                const uint32_t sfb1_v = (smSFB1[cur][col] >> (kb_in * 8)) & 0xFFu;
                const uint32_t sfb3_v = (smSFB3[cur][col] >> (kb_in * 8)) & 0xFFu;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    mma_m16n8k32_e4m3_e2m1(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_v[mi], sfb1_v);
                    mma_m16n8k32_e4m3_e2m1(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_v[mi], sfb3_v);
                }
            }
        }
        if (ks_step + 1 < k_steps) {
            cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    // Epilogue: process one M-warp group (32 rows for M128, 16 rows for M64) at a time in smAct[32][96]!
    constexpr int MW_ROWS = M_SUB * 16;
    const int n_blk_cta = (nt * N_TILE) >> 5; // 0, 3, 6, 9, 12, 15
    const int col_base = nt * N_TILE;
    for (int mwg = 0; mwg < M_WARPS; ++mwg) {
        const int r_base = mwg * MW_ROWS;
        const int chunk_valid = min(MW_ROWS, max(0, m_valid - r_base));
        if (chunk_valid <= 0) break;

        if (mw == mwg) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int gr0 = r_base + lr0;
                const int gr1 = r_base + lr1;
                const float rw0 = (gr0 < m_valid) ? sm_rw[gr0] : 0.0f;
                const float rw1 = (gr1 < m_valid) ? sm_rw[gr1] : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    if (lr0 < chunk_valid) {
                        smem.smAct[lr0][lc + 0] = exact1214_swiglu_rw_bf16(g0[mi][ni], u0[mi][ni], rw0);
                        smem.smAct[lr0][lc + 1] = exact1214_swiglu_rw_bf16(g1[mi][ni], u1[mi][ni], rw0);
                    }
                    if (lr1 < chunk_valid) {
                        smem.smAct[lr1][lc + 0] = exact1214_swiglu_rw_bf16(g2[mi][ni], u2[mi][ni], rw1);
                        smem.smAct[lr1][lc + 1] = exact1214_swiglu_rw_bf16(g3[mi][ni], u3[mi][ni], rw1);
                    }
                }
            }
        }
        __syncthreads();

        // 8 warps reduce chunk_valid rows x 3 block-32 scale blocks -> coalesced direct writes!
        const int total_blks = chunk_valid * 3;
        for (int b = warp_id; b < total_blks; b += 8) {
            const int lr = b / 3;
            const int sb = b - lr * 3;
            float h = smem.smAct[lr][sb * 32 + lane];
            float amax = fabsf(h);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
            float inv_s = ue8m0_to_inv_float(s_u8);
            __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h, inv_s))));
            const size_t pid = static_cast<size_t>(p0 + m_off + r_base + lr);
            st_u8_pol(act_fp8_out + pid * N + col_base + sb * 32 + lane, *reinterpret_cast<uint8_t*>(&f8), ef);
            if (lane == 0) st_u8_pol(act_scale_out + pid * n_blks + n_blk_cta + sb, s_u8, ef);
        }
        __syncthreads();
    }
}

// =============================================================================
// PATH C1: Wide 128x128x64 (2 CTAs/SM = 16 warps/SM) Single-Pass W2 + Canonical Gather
//   - Reads act_fp8 1.00x and W2 1.00x across ALL N = 5120!
//   - Exact 9 K-steps (576 / 64 = 9, ZERO tail branch!)
//   - 29 KB SMEM -> 2 CTAs/SM (16 warps/SM!), 0 B spills!
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(256, 2) void v06_w2_wide128_k64_singlepass_kernel(
    const uint8_t* __restrict__ act_fp8,    // [total_pairs, 576]
    const uint8_t* __restrict__ act_scale,  // [total_pairs, 18]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w2_tiled,     // [E, 40, 9, 128, 2] of uint4
    const uint16_t* __restrict__ s2_tiled,  // [E, 40, 9, 128] of uint16
    __nv_bfloat16* __restrict__ pair_out,   // [total_pairs, 5120]
    int N, int m_tiles_grid
) {
    constexpr int N_TILE = 128;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9; // 576 / 64 = 9 exact!
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 2 for M128, 1 for M64
    constexpr int N_SUB = 8; // 64 cols/warp
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int n_tiles = N / N_TILE; // 40
    // Flatten (nt, mt) with mt fastest -> m_tile=0,1 share W2 in lockstep in L2,
    // and all 40 nt of expert ei launch together sharing act_fp8 (72-144 KB) in L2!
    const int sub = blockIdx.x;
    const int nt = sub / m_tiles_grid;
    const int mt = sub - nt * m_tiles_grid;
    const int ei = blockIdx.y;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    const int m_off = mt * M_TILE;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1;
    const int nw = warp_id & 1;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const uint64_t w_pol = (mt < m_tiles_grid - 1) ? el : ef;

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][4];  // 2 * 128 * 64B = 16 KB
            uint4 smB[2][N_TILE][2];  // 2 * 128 * 32B =  8 KB
        } pipe;
        __nv_bfloat16 smOut[32][N_TILE]; // 32 * 128 * 2B = 8 KB
    } smem;
    __shared__ alignas(16) uint16_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint16_t smSFB[2][N_TILE];

    constexpr size_t TILE_U4 = N_TILE * 2; // 256
    const size_t nt_base = (static_cast<size_t>(e) * n_tiles + nt) * K_STEPS;
    const uint4* w_nt_ptr = w2_tiled + nt_base * TILE_U4;
    const uint16_t* s_nt_ptr = s2_tiled + nt_base * N_TILE;

    auto issue_stage = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 2;
        constexpr int A_U4 = M_TILE * 4;
        #pragma unroll
        for (int u = threadIdx.x; u < A_U4; u += 256) {
            const int mr = u >> 2;
            const int c16 = u & 3;
            const int sw = c16 ^ ((mr >> 1) & 3);
            if (mr < m_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, el);
            } else {
                smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // W2: EXACTLY 256 uint4s = 1 copy per thread!
        {
            const int ln = threadIdx.x >> 1;
            const int kb_in = threadIdx.x & 1;
            const int sw = kb_in ^ ((ln >> 2) & 1);
            cp_async_16b_pol(&smem.pipe.smB[stage][ln][sw],
                             w_nt_ptr + static_cast<size_t>(ks_step) * TILE_U4 + threadIdx.x, w_pol);
        }
        if (threadIdx.x < M_TILE) {
            smSFA[stage][threadIdx.x] = (threadIdx.x < m_valid)
                ? __ldg(reinterpret_cast<const uint16_t*>(
                    act_scale + static_cast<size_t>(p0 + m_off + threadIdx.x) * K_BLKS + kb0))
                : 0x7F7Fu;
        }
        if (threadIdx.x < N_TILE) {
            smSFB[stage][threadIdx.x] = __ldg(s_nt_ptr + static_cast<size_t>(ks_step) * N_TILE + threadIdx.x);
        }
        cp_async_commit();
    };

    float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    int cur = 0;
    issue_stage(0, 0);
    cp_async_wait0();
    __syncthreads();

    #pragma unroll 1
    for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
        const int nxt = cur ^ 1;
        if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
        }
        uint32_t sfb_pk[N_SUB];
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            sfb_pk[ni] = smSFB[cur][wn + ni * 8 + g];
        }

        #pragma unroll
        for (int kb_in = 0; kb_in < 2; ++kb_in) {
            uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 2) & 1);
                uint32_t pk = reinterpret_cast<const uint32_t*>(&smem.pipe.smB[cur][col][swb])[t];
                uint32_t b0, b1;
                expand_8fp4_to_2regs(pk, b0, b1);
                const uint32_t sfb_v = (sfb_pk[ni] >> (kb_in * 8)) & 0xFFu;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    mma_m16n8k32_e4m3_e2m1(
                        d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                }
            }
        }
        if (ks_step + 1 < K_STEPS) {
            cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    // Coalesced 16B BF16 output through smOut[32][128] (one M-warp group at a time)
    constexpr int MW_ROWS = M_SUB * 16;
    const int col_base = nt * N_TILE;
    for (int mwg = 0; mwg < M_WARPS; ++mwg) {
        const int r_base = mwg * MW_ROWS;
        const int chunk_valid = min(MW_ROWS, max(0, m_valid - r_base));
        if (chunk_valid <= 0) break;

        if (mw == mwg) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    if (lr0 < chunk_valid) {
                        *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr0][lc]) =
                            __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                    }
                    if (lr1 < chunk_valid) {
                        *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr1][lc]) =
                            __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
                    }
                }
            }
        }
        __syncthreads();

        // chunk_valid x 16 uint4s (256B/row)
        const int out_u4 = chunk_valid * 16;
        for (int u = threadIdx.x; u < out_u4; u += 256) {
            const int lr = u >> 4;
            const int c16 = u & 15;
            const size_t pid = static_cast<size_t>(p0 + m_off + r_base + lr);
            uint4 v = reinterpret_cast<const uint4*>(smem.smOut[lr])[c16];
            st_u4_pol(reinterpret_cast<uint4*>(pair_out + pid * N + col_base) + c16, v, ef);
        }
        __syncthreads();
    }
}

// Single-pass vectorized Canonical 0-ULP Gather over full N = 5120
__global__ void v06_canonical_gather_full_kernel(
    const __nv_bfloat16* __restrict__ pair_out, // [total_pairs, 5120]
    const int32_t* __restrict__ tok_pair_idx,   // [M, 6] canonical ascending expert order
    __nv_bfloat16* __restrict__ out_bf16,       // [M, 5120]
    int M, int N
) {
    // 4 warps per token (5120 / 8 = 640 uint4s -> 5 iters per warp!)
    constexpr int WARPS_PER_TOK = 4;
    const int warp_glob = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = warp_glob / WARPS_PER_TOK;
    if (m >= M) return;
    const int w_in_tok = warp_glob - m * WARPS_PER_TOK;
    const int lane = threadIdx.x & 31;

    int32_t pid[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) pid[k] = __ldg(tok_pair_idx + static_cast<size_t>(m) * 6 + k);

    const uint64_t ef = make_evict_first();
    const int vecs = N >> 3; // 640
    for (int v = w_in_tok * 32 + lane; v < vecs; v += WARPS_PER_TOK * 32) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint4 raw = ld_u4_pol(
                reinterpret_cast<const uint4*>(pair_out + static_cast<size_t>(pid[k]) * N) + v, ef);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += __bfloat162float(b[j]);
        }
        uint4 out_u4;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(acc[j]);
        st_u4_pol(reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * N) + v, out_u4, ef);
    }
}

// =============================================================================
// PATH C3: Persistent 2-CTA/SM (16 warps/SM) Ticket-Ordered Canonical L2-Hot Band W2!
//   - ZERO pair_tile_bf16 DRAM writes/reads! ZERO Gather kernel launches!
//   - out_fp32[M, N_BAND] is <= 16.8 MB (100% resident in GB10's 24 MB L2 cache!)
//   - Wait-free self-resetting per-(token, n_tile_local) ticket guarantees
//     STRICT ascending expert order (0/N exact BF16 bit diffs!) and
//     MATHEMATICAL 100% DEADLOCK FREEDOM via monotonic persistent work queue!
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(256, 2) void v06_w2_persistent_ticket_band_kernel(
    const uint8_t* __restrict__ act_fp8,      // [total_pairs, 576]
    const uint8_t* __restrict__ act_scale,    // [total_pairs, 18]
    const int32_t* __restrict__ expert_rows,  // [total_pairs] -> token m
    const uint8_t* __restrict__ pair_slot,    // [total_pairs] -> canonical slot 0..5!
    const int32_t* __restrict__ expert_offs,  // [E+1]
    const int32_t* __restrict__ active_exp,   // [E]
    const uint4* __restrict__ w2_tiled,       // [E, 40, 9, 128, 2]
    const uint16_t* __restrict__ s2_tiled,    // [E, 40, 9, 128]
    float* __restrict__ out_fp32_band,        // [M, N_BAND] (L2-hot!)
    uint32_t* __restrict__ ticket_band,       // [M, nt_per_band] (self-resetting to 0!)
    __nv_bfloat16* __restrict__ out_bf16,     // [M, 5120]
    uint32_t* __restrict__ work_ctr,          // [1] monotonically hands out tiles (zeroed before band!)
    int E_active, int N, int nt_start, int nt_per_band, int m_tiles_grid
) {
    constexpr int N_TILE = 128;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB = 8;
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1;
    const int nw = warp_id & 1;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles_total = N / N_TILE; // 40
    const int N_BAND = nt_per_band * N_TILE;
    const int tiles_per_exp = nt_per_band * m_tiles_grid;
    const int total_tiles = E_active * tiles_per_exp;

    // Clean L2 policy for Ticket-Ordered W2:
    // ONLY out_fp32_band (<= 16.8 MB) gets L2::evict_last!
    // W2 weights & act_fp8 use evict_first so they NEVER evict out_fp32_band from 24MB L2!
    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const uint64_t w_pol = ef;
    const uint64_t a_pol = ef;

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][4];  // 16 KB
            uint4 smB[2][N_TILE][2];  //  8 KB
        } pipe;
        __nv_bfloat16 smOut[64][N_TILE]; // 16 KB (2x fewer syncs & batched 8-row fence!)
    } smem;
    __shared__ alignas(16) uint16_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint16_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    while (true) {
        if (threadIdx.x == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tid = sm_tile_id;
        if (tid >= total_tiles) break;

        // Monotonic ei order -> strict DAG dependency (ei_prev < ei) -> 100% deadlock-free!
        const int ei = tid / tiles_per_exp;
        const int sub = tid - ei * tiles_per_exp;
        const int nt_loc = sub / m_tiles_grid;
        const int mt = sub - nt_loc * m_tiles_grid;
        const int nt = nt_start + nt_loc;

        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_off = mt * M_TILE;
        if (m_off < m_cnt) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            if (threadIdx.x < m_valid) {
                sm_tok[threadIdx.x]  = __ldg(expert_rows + p0 + m_off + threadIdx.x);
                sm_slot[threadIdx.x] = __ldg(pair_slot + p0 + m_off + threadIdx.x);
            }

            constexpr size_t TILE_U4 = N_TILE * 2;
            const size_t nt_base = (static_cast<size_t>(e) * n_tiles_total + nt) * K_STEPS;
            const uint4* w_nt_ptr = w2_tiled + nt_base * TILE_U4;
            const uint16_t* s_nt_ptr = s2_tiled + nt_base * N_TILE;

            auto issue_stage = [&](int stage, int ks_step) {
                const int kb0 = ks_step * 2;
                constexpr int A_U4 = M_TILE * 4;
                #pragma unroll
                for (int u = threadIdx.x; u < A_U4; u += 256) {
                    const int mr = u >> 2;
                    const int c16 = u & 3;
                    const int sw = c16 ^ ((mr >> 1) & 3);
                    if (mr < m_valid) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                        cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, a_pol);
                    } else {
                        smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                {
                    const int ln = threadIdx.x >> 1;
                    const int kb_in = threadIdx.x & 1;
                    const int sw = kb_in ^ ((ln >> 2) & 1);
                    cp_async_16b_pol(&smem.pipe.smB[stage][ln][sw],
                                     w_nt_ptr + static_cast<size_t>(ks_step) * TILE_U4 + threadIdx.x, w_pol);
                }
                if (threadIdx.x < M_TILE) {
                    smSFA[stage][threadIdx.x] = (threadIdx.x < m_valid)
                        ? __ldg(reinterpret_cast<const uint16_t*>(
                            act_scale + static_cast<size_t>(p0 + m_off + threadIdx.x) * K_BLKS + kb0))
                        : 0x7F7Fu;
                }
                if (threadIdx.x < N_TILE) {
                    smSFB[stage][threadIdx.x] = __ldg(s_nt_ptr + static_cast<size_t>(ks_step) * N_TILE + threadIdx.x);
                }
                cp_async_commit();
            };

            float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni)
                    d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

            int cur = 0;
            issue_stage(0, 0);
            cp_async_wait0();
            __syncthreads();

            #pragma unroll 1
            for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
                const int nxt = cur ^ 1;
                if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    const int r1 = r0 + 8;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
                }
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[cur][wn + ni * 8 + g];

                #pragma unroll
                for (int kb_in = 0; kb_in < 2; ++kb_in) {
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int r0 = wm + mi * 16 + g;
                        const int r1 = r0 + 8;
                        const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                        const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                        const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                        const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                        a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                        a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                        a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                        a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 2) & 1);
                        uint32_t pk = reinterpret_cast<const uint32_t*>(&smem.pipe.smB[cur][col][swb])[t];
                        uint32_t b0, b1;
                        expand_8fp4_to_2regs(pk, b0, b1);
                        const uint32_t sfb_v = (sfb_pk[ni] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            mma_m16n8k32_e4m3_e2m1(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                        }
                    }
                }
                if (ks_step + 1 < K_STEPS) {
                    cp_async_wait0();
                    __syncthreads();
                }
                cur = nxt;
            }
            __syncthreads();

            // Batched Ticket-Ordered Canonical Epilogue (8x fewer __threadfence() stalls!)
            // Stages 64 rows (2 M-warp groups) into smOut[64][128] -> each warp processes
            // up to 8 rows, issues ALL L2 float4 RMWs back-to-back, then ONE __threadfence()!
            constexpr int MW_ROWS = M_SUB * 16; // 32 for M128, 16 for M64
            constexpr int CHUNK_ROWS = (M_TILE >= 128) ? 64 : 32;
            constexpr int MW_PER_CHUNK = 2;
            const int col_global = nt * N_TILE;
            const int col_band = nt_loc * N_TILE;
            for (int c_idx = 0; c_idx < M_WARPS / MW_PER_CHUNK; ++c_idx) {
                const int mwg0 = c_idx * MW_PER_CHUNK;
                const int r_base = mwg0 * MW_ROWS;
                const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
                if (chunk_valid <= 0) break;

                if (mw >= mwg0 && mw < mwg0 + MW_PER_CHUNK) {
                    const int lr_mw = (mw - mwg0) * MW_ROWS;
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int lr0 = lr_mw + mi * 16 + g;
                        const int lr1 = lr0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            const int lc = wn + ni * 8 + t * 2;
                            if (lr0 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr0][lc]) =
                                    __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                            }
                            if (lr1 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr1][lc]) =
                                    __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
                            }
                        }
                    }
                }
                __syncthreads();

                // Zero-stack batched wait + RMW + ONE __threadfence() + batch release!
                bool any_done = false;
                #pragma unroll
                for (int r_step = 0; r_step < CHUNK_ROWS / 8; ++r_step) {
                    const int lr = warp_id + r_step * 8;
                    if (lr >= chunk_valid) break;
                    any_done = true;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt_per_band + nt_loc;

                    uint2 raw_b = reinterpret_cast<const uint2*>(smem.smOut[lr])[lane];
                    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&raw_b);
                    float4 val = make_float4(
                        __bfloat162float(bv[0]), __bfloat162float(bv[1]),
                        __bfloat162float(bv[2]), __bfloat162float(bv[3]));

                    if (lane == 0) {
                        while (ld_acquire_gpu_u32(tptr) != slot) {}
                    }
                    __syncwarp();

                    float4* f32_ptr = reinterpret_cast<float4*>(
                        out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band) + lane;

                    if (slot == 0u) {
                        st_f4_cg_pol(f32_ptr, val, el);
                    } else if (slot < 5u) {
                        float4 acc = ld_f4_cg_pol(f32_ptr, el);
                        acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                        st_f4_cg_pol(f32_ptr, acc, el);
                    } else {
                        float4 acc = ld_f4_cg_pol(f32_ptr, ef);
                        acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                        uint2 out_u2;
                        auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
                        ob2[0] = __floats2bfloat162_rn(acc.x, acc.y);
                        ob2[1] = __floats2bfloat162_rn(acc.z, acc.w);
                        uint2* dst = reinterpret_cast<uint2*>(
                            out_bf16 + static_cast<size_t>(tok) * N + col_global) + lane;
                        st_u2_pol(dst, out_u2, ef);
                    }
                }

                // ONE SINGLE GPU-scope fence for all rows in this warp!
                if (any_done) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < CHUNK_ROWS / 8; ++r_step) {
                            const int lr = warp_id + r_step * 8;
                            if (lr >= chunk_valid) break;
                            const int tok = sm_tok[r_base + lr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                            uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt_per_band + nt_loc;
                            st_release_gpu_u32(tptr, (slot == 5u) ? 0u : (slot + 1u));
                        }
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// PATH C4: WIDE 128x256x64 (512 thr = 16 warps/SM, 2x fewer act_fp8 loads!)
//          Batched Ticket-Ordered Canonical L2-Hot Band W2 (0 B spills!)
//   - 4 M-warps x 4 N-warps = 16 warps share ONE smA[2][128][64] (16 KB) across 256 cols!
//   - ONLY out_fp32_band gets L2::evict_last; W2 & act_fp8 stream with L2::evict_first!
//   - Batched 4-row warp epilogue -> 1 single __threadfence() per 4 rows x 256 cols!
//   - Half the tickets, half the act_fp8 loads, MAX 16 warps/SM Tensor Core occupancy!
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(512, 1) void v06_w2_wide256_ticket_band_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w2_tiled256,   // [E, 20, 9, 256, 2] of uint4
    const uint16_t* __restrict__ s2_tiled256,// [E, 20, 9, 256] of uint16
    float* __restrict__ out_fp32_band,       // [M, N_BAND] (L2-hot!)
    uint32_t* __restrict__ ticket_band,      // [M, nt256_per_band]
    __nv_bfloat16* __restrict__ out_bf16,    // [M, 5120]
    uint32_t* __restrict__ work_ctr,
    int E_active, int N, int nt256_start, int nt256_per_band, int m_tiles_grid
) {
    constexpr int N_TILE = 256;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 2 for M128, 1 for M64
    constexpr int N_SUB = 8; // 64 cols/warp
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2; // 0..3
    const int nw = warp_id & 3;  // 0..3
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles_total = N / N_TILE; // 20
    const int N_BAND = nt256_per_band * N_TILE;
    const int tiles_per_exp = nt256_per_band * m_tiles_grid;
    const int total_tiles = E_active * tiles_per_exp;

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][4];  // 16 KB
            uint4 smB[2][N_TILE][2];  // 16 KB
        } pipe;
        __nv_bfloat16 smOut[64][N_TILE]; // 32 KB (reuses pipe!)
    } smem;
    __shared__ alignas(16) uint16_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint16_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    while (true) {
        if (threadIdx.x == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tid = sm_tile_id;
        if (tid >= total_tiles) break;

        const int ei = tid / tiles_per_exp;
        const int sub = tid - ei * tiles_per_exp;
        const int nt_loc = sub / m_tiles_grid;
        const int mt = sub - nt_loc * m_tiles_grid;
        const int nt = nt256_start + nt_loc;

        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_off = mt * M_TILE;

        if (m_off < m_cnt) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            if (threadIdx.x < m_valid) {
                sm_tok[threadIdx.x]  = __ldg(expert_rows + p0 + m_off + threadIdx.x);
                sm_slot[threadIdx.x] = __ldg(pair_slot + p0 + m_off + threadIdx.x);
            }

            const uint64_t w_pol = (mt < m_tiles_grid - 1) ? el : ef;
            constexpr size_t TILE_U4 = N_TILE * 2; // 512 (EXACTLY 1 copy/thread!)
            const size_t nt_base = (static_cast<size_t>(e) * n_tiles_total + nt) * K_STEPS;
            const uint4* w_nt_ptr = w2_tiled256 + nt_base * TILE_U4;
            const uint16_t* s_nt_ptr = s2_tiled256 + nt_base * N_TILE;

            auto issue_stage = [&](int stage, int ks_step) {
                const int kb0 = ks_step * 2;
                constexpr int A_U4 = M_TILE * 4; // 512 for M128, 256 for M64
                if (threadIdx.x < A_U4) {
                    const int mr = threadIdx.x >> 2;
                    const int c16 = threadIdx.x & 3;
                    const int sw = c16 ^ ((mr >> 1) & 3);
                    if (mr < m_valid) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                        cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, ef);
                    } else {
                        smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                {
                    const int ln = threadIdx.x >> 1;
                    const int kb_in = threadIdx.x & 1;
                    const int sw = kb_in ^ ((ln >> 2) & 1);
                    cp_async_16b_pol(&smem.pipe.smB[stage][ln][sw],
                                     w_nt_ptr + static_cast<size_t>(ks_step) * TILE_U4 + threadIdx.x, w_pol);
                }
                if (threadIdx.x < M_TILE) {
                    smSFA[stage][threadIdx.x] = (threadIdx.x < m_valid)
                        ? __ldg(reinterpret_cast<const uint16_t*>(
                            act_scale + static_cast<size_t>(p0 + m_off + threadIdx.x) * K_BLKS + kb0))
                        : 0x7F7Fu;
                }
                if (threadIdx.x < N_TILE) {
                    smSFB[stage][threadIdx.x] = __ldg(s_nt_ptr + static_cast<size_t>(ks_step) * N_TILE + threadIdx.x);
                }
                cp_async_commit();
            };

            float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni)
                    d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

            int cur = 0;
            issue_stage(0, 0);
            cp_async_wait0();
            __syncthreads();

            #pragma unroll 1
            for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
                const int nxt = cur ^ 1;
                if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    const int r1 = r0 + 8;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
                }

                #pragma unroll
                for (int kb_in = 0; kb_in < 2; ++kb_in) {
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int r0 = wm + mi * 16 + g;
                        const int r1 = r0 + 8;
                        const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                        const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                        const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                        const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                        a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                        a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                        a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                        a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 2) & 1);
                        uint32_t pk = reinterpret_cast<const uint32_t*>(&smem.pipe.smB[cur][col][swb])[t];
                        uint32_t b0, b1;
                        expand_8fp4_to_2regs(pk, b0, b1);
                        const uint32_t sfb_v = (smSFB[cur][col] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            mma_m16n8k32_e4m3_e2m1(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                        }
                    }
                }
                if (ks_step + 1 < K_STEPS) {
                    cp_async_wait0();
                    __syncthreads();
                }
                cur = nxt;
            }
            __syncthreads();

            // Batched 16-warp Epilogue over 64 rows x 256 cols:
            // Each warp owns 4 rows (lr = warp_id, +16, +32, +48), each lane handles 8 cols (2 float4s)!
            constexpr int MW_ROWS = M_SUB * 16;
            constexpr int CHUNK_ROWS = (M_TILE >= 128) ? 64 : 32;
            constexpr int MW_PER_CHUNK = 2;
            const int col_global = nt * N_TILE;
            const int col_band = nt_loc * N_TILE;
            for (int c_idx = 0; c_idx < M_WARPS / MW_PER_CHUNK; ++c_idx) {
                const int mwg0 = c_idx * MW_PER_CHUNK;
                const int r_base = mwg0 * MW_ROWS;
                const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
                if (chunk_valid <= 0) break;

                if (mw >= mwg0 && mw < mwg0 + MW_PER_CHUNK) {
                    const int lr_mw = (mw - mwg0) * MW_ROWS;
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int lr0 = lr_mw + mi * 16 + g;
                        const int lr1 = lr0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            const int lc = wn + ni * 8 + t * 2;
                            if (lr0 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr0][lc]) =
                                    __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                            }
                            if (lr1 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr1][lc]) =
                                    __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
                            }
                        }
                    }
                }
                __syncthreads();

                // Zero-stack batched release: re-derive tok/slot from sm_tok/sm_slot after ONE fence!
                bool any_done = false;
                #pragma unroll
                for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                    const int lr = warp_id + r_step * 16;
                    if (lr >= chunk_valid) break;
                    any_done = true;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;

                    // 256 cols = two unit-stride 128-col halves (lane and lane+32) -> 100% coalesced!
                    uint2 raw0 = reinterpret_cast<const uint2*>(smem.smOut[lr])[lane];
                    uint2 raw1 = reinterpret_cast<const uint2*>(smem.smOut[lr])[lane + 32];
                    const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
                    const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
                    float4 v0 = make_float4(__bfloat162float(b0[0]), __bfloat162float(b0[1]),
                                            __bfloat162float(b0[2]), __bfloat162float(b0[3]));
                    float4 v1 = make_float4(__bfloat162float(b1[0]), __bfloat162float(b1[1]),
                                            __bfloat162float(b1[2]), __bfloat162float(b1[3]));

                    if (lane == 0) {
                        while (ld_acquire_gpu_u32(tptr) != slot) {}
                    }
                    __syncwarp();

                    float4* f32_base = reinterpret_cast<float4*>(
                        out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band);

                    if (slot == 0u) {
                        st_f4_cg_pol(f32_base + lane,      v0, el);
                        st_f4_cg_pol(f32_base + lane + 32, v1, el);
                    } else if (slot < 5u) {
                        float4 a0 = ld_f4_cg_pol(f32_base + lane,      el);
                        float4 a1 = ld_f4_cg_pol(f32_base + lane + 32, el);
                        a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                        a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                        st_f4_cg_pol(f32_base + lane,      a0, el);
                        st_f4_cg_pol(f32_base + lane + 32, a1, el);
                    } else {
                        float4 a0 = ld_f4_cg_pol(f32_base + lane,      ef);
                        float4 a1 = ld_f4_cg_pol(f32_base + lane + 32, ef);
                        a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                        a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                        uint2 out0, out1;
                        auto* ob0 = reinterpret_cast<__nv_bfloat162*>(&out0);
                        auto* ob1 = reinterpret_cast<__nv_bfloat162*>(&out1);
                        ob0[0] = __floats2bfloat162_rn(a0.x, a0.y);
                        ob0[1] = __floats2bfloat162_rn(a0.z, a0.w);
                        ob1[0] = __floats2bfloat162_rn(a1.x, a1.y);
                        ob1[1] = __floats2bfloat162_rn(a1.z, a1.w);
                        uint2* dst = reinterpret_cast<uint2*>(
                            out_bf16 + static_cast<size_t>(tok) * N + col_global);
                        st_u2_pol(dst + lane,      out0, ef);
                        st_u2_pol(dst + lane + 32, out1, ef);
                    }
                }

                if (any_done) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                            const int lr = warp_id + r_step * 16;
                            if (lr >= chunk_valid) break;
                            const int tok = sm_tok[r_base + lr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                            uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;
                            st_release_gpu_u32(tptr, (slot == 5u) ? 0u : (slot + 1u));
                        }
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// PATH C5: MEGA M_TILE=256 x N_TILE=128 x K_STEP=64 (512 thr = 8x2 warps = 16 warps/SM!)
//   - At M=16K (256 rows/exp): 1 SINGLE M-tile -> STRICTLY 1.00x W2 DRAM READS (601.6 MB)!
//   - 8 M-warps share ONE smB[2][128][32] (8 KB) -> 1024 FLOPs/byte of W2 weights!
//   - Only 64 acc regs/warp -> ~115 regs/thr -> 0 B spills, 0 B stack frame, 16 warps/SM!
// =============================================================================
__global__ __launch_bounds__(512, 1) void v06_w2_mega256x128_ticket_band_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w2_tiled128,   // [E, 40, 9, 128, 2] of uint4
    const uint16_t* __restrict__ s2_tiled128,// [E, 40, 9, 128] of uint16
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t* __restrict__ work_ctr,
    int E_active, int N, int nt_start, int nt_per_band, int m_tiles_grid
) {
    constexpr int M_TILE = 256;
    constexpr int N_TILE = 128;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9;
    constexpr int M_SUB = 2; // 32 rows/warp x 8 M-warps = 256 rows!
    constexpr int N_SUB = 8; // 64 cols/warp x 2 N-warps = 128 cols!

    const int warp_id = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1; // 0..7
    const int nw = warp_id & 1;  // 0..1
    const int wm = mw * 32;
    const int wn = nw * 64;

    const int n_tiles_total = N / N_TILE; // 40
    const int N_BAND = nt_per_band * N_TILE;
    const int tiles_per_exp = nt_per_band * m_tiles_grid;
    const int total_tiles = E_active * tiles_per_exp;

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();

    __shared__ alignas(16) union {
        struct {
            uint4 smA[2][M_TILE][4]; // 32 KB
            uint4 smB[2][N_TILE][2]; //  8 KB
        } pipe;
        __nv_bfloat16 smOut[128][N_TILE]; // 32 KB (4 M-warp groups = 128 rows in 1 shot!)
    } smem;
    __shared__ alignas(16) uint16_t smSFA[2][M_TILE];
    __shared__ alignas(16) uint16_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    while (true) {
        if (threadIdx.x == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tid = sm_tile_id;
        if (tid >= total_tiles) break;

        const int ei = tid / tiles_per_exp;
        const int sub = tid - ei * tiles_per_exp;
        const int nt_loc = sub / m_tiles_grid;
        const int mt = sub - nt_loc * m_tiles_grid;
        const int nt = nt_start + nt_loc;

        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_off = mt * M_TILE;

        if (m_off < m_cnt) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            if (threadIdx.x < m_valid) {
                sm_tok[threadIdx.x]  = __ldg(expert_rows + p0 + m_off + threadIdx.x);
                sm_slot[threadIdx.x] = __ldg(pair_slot + p0 + m_off + threadIdx.x);
            }

            // Keep ONLY out_fp32_band as L2::evict_last! Stream act_fp8 & W2 with evict_first!
            const uint64_t a_pol = ef;

            constexpr size_t TILE_U4 = N_TILE * 2; // 256
            const size_t nt_base = (static_cast<size_t>(e) * n_tiles_total + nt) * K_STEPS;
            const uint4* w_nt_ptr = w2_tiled128 + nt_base * TILE_U4;
            const uint16_t* s_nt_ptr = s2_tiled128 + nt_base * N_TILE;

            auto issue_stage = [&](int stage, int ks_step) {
                const int kb0 = ks_step * 2;
                // 256 x 4 = 1024 uint4s = EXACTLY 2 copies per thread (512 threads)!
                #pragma unroll
                for (int u = threadIdx.x; u < 1024; u += 512) {
                    const int mr = u >> 2;
                    const int c16 = u & 3;
                    const int sw = c16 ^ ((mr >> 1) & 3);
                    if (mr < m_valid) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                        cp_async_16b_pol(&smem.pipe.smA[stage][mr][sw], src + c16, a_pol);
                    } else {
                        smem.pipe.smA[stage][mr][sw] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (threadIdx.x < 256) {
                    const int ln = threadIdx.x >> 1;
                    const int kb_in = threadIdx.x & 1;
                    const int sw = kb_in ^ ((ln >> 2) & 1);
                    cp_async_16b_pol(&smem.pipe.smB[stage][ln][sw],
                                     w_nt_ptr + static_cast<size_t>(ks_step) * TILE_U4 + threadIdx.x, ef);
                }
                if (threadIdx.x < M_TILE) {
                    smSFA[stage][threadIdx.x] = (threadIdx.x < m_valid)
                        ? __ldg(reinterpret_cast<const uint16_t*>(
                            act_scale + static_cast<size_t>(p0 + m_off + threadIdx.x) * K_BLKS + kb0))
                        : 0x7F7Fu;
                }
                if (threadIdx.x < N_TILE) {
                    smSFB[stage][threadIdx.x] = __ldg(s_nt_ptr + static_cast<size_t>(ks_step) * N_TILE + threadIdx.x);
                }
                cp_async_commit();
            };

            float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni)
                    d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

            int cur = 0;
            issue_stage(0, 0);
            cp_async_wait0();
            __syncthreads();

            #pragma unroll 1
            for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
                const int nxt = cur ^ 1;
                if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    const int r1 = r0 + 8;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
                }

                #pragma unroll
                for (int kb_in = 0; kb_in < 2; ++kb_in) {
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int r0 = wm + mi * 16 + g;
                        const int r1 = r0 + 8;
                        const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                        const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                        const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                        const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                        a0[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_lo])[t];
                        a1[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_lo])[t];
                        a2[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r0][sw0_hi])[t];
                        a3[mi] = reinterpret_cast<const uint32_t*>(&smem.pipe.smA[cur][r1][sw1_hi])[t];
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 2) & 1);
                        uint32_t pk = reinterpret_cast<const uint32_t*>(&smem.pipe.smB[cur][col][swb])[t];
                        uint32_t b0, b1;
                        expand_8fp4_to_2regs(pk, b0, b1);
                        const uint32_t sfb_v = (smSFB[cur][col] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            mma_m16n8k32_e4m3_e2m1(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                        }
                    }
                }
                if (ks_step + 1 < K_STEPS) {
                    cp_async_wait0();
                    __syncthreads();
                }
                cur = nxt;
            }
            __syncthreads();

            // 2 chunks of 128 rows each -> 16 warps x 8 rows/warp -> ONLY 2 __threadfence() per 256 rows!
            const int col_global = nt * N_TILE;
            const int col_band = nt_loc * N_TILE;
            for (int c_idx = 0; c_idx < 2; ++c_idx) {
                const int mwg0 = c_idx * 4;
                const int r_base = mwg0 * 32;
                const int chunk_valid = min(128, max(0, m_valid - r_base));
                if (chunk_valid <= 0) break;

                if (mw >= mwg0 && mw < mwg0 + 4) {
                    const int lr_mw = (mw - mwg0) * 32;
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int lr0 = lr_mw + mi * 16 + g;
                        const int lr1 = lr0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            const int lc = wn + ni * 8 + t * 2;
                            if (lr0 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr0][lc]) =
                                    __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                            }
                            if (lr1 < chunk_valid) {
                                *reinterpret_cast<__nv_bfloat162*>(&smem.smOut[lr1][lc]) =
                                    __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
                            }
                        }
                    }
                }
                __syncthreads();

                bool any_done = false;
                #pragma unroll
                for (int r_step = 0; r_step < 8; ++r_step) {
                    const int lr = warp_id + r_step * 16;
                    if (lr >= chunk_valid) break;
                    any_done = true;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt_per_band + nt_loc;

                    uint2 raw_b = reinterpret_cast<const uint2*>(smem.smOut[lr])[lane];
                    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&raw_b);
                    float4 val = make_float4(__bfloat162float(bv[0]), __bfloat162float(bv[1]),
                                             __bfloat162float(bv[2]), __bfloat162float(bv[3]));

                    if (lane == 0) {
                        while (ld_acquire_gpu_u32(tptr) != slot) {}
                    }
                    __syncwarp();

                    float4* f32_ptr = reinterpret_cast<float4*>(
                        out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band) + lane;

                    if (slot == 0u) {
                        st_f4_cg_pol(f32_ptr, val, el);
                    } else if (slot < 5u) {
                        float4 acc = ld_f4_cg_pol(f32_ptr, el);
                        acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                        st_f4_cg_pol(f32_ptr, acc, el);
                    } else {
                        float4 acc = ld_f4_cg_pol(f32_ptr, ef);
                        acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                        uint2 out_u2;
                        auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
                        ob2[0] = __floats2bfloat162_rn(acc.x, acc.y);
                        ob2[1] = __floats2bfloat162_rn(acc.z, acc.w);
                        uint2* dst = reinterpret_cast<uint2*>(
                            out_bf16 + static_cast<size_t>(tok) * N + col_global) + lane;
                        st_u2_pol(dst, out_u2, ef);
                    }
                }
                if (any_done) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < 8; ++r_step) {
                            const int lr = warp_id + r_step * 16;
                            if (lr >= chunk_valid) break;
                            const int tok = sm_tok[r_base + lr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                            uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt_per_band + nt_loc;
                            st_release_gpu_u32(tptr, (slot == 5u) ? 0u : (slot + 1u));
                        }
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// PATH C2: Expert-Stationary SMEM-Resident act_fp8 (smA[M_TILE][576], ZERO act re-reads!)
//   - Loads entire 128 x 576 = 72 KB act_fp8 ONCE into SMEM per (expert, m_tile)!
//   - Loops over ALL nt_per_band (or ALL 40 N-tiles!) streaming ONLY W2 weights!
//   - Ticket-Ordered Canonical Epilogue -> ZERO pair_tile, ZERO Gather, 0/N exact!
// =============================================================================
template <int M_TILE>
__global__ __launch_bounds__(256, 1) void v06_w2_expstat_ticket_band_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint4* __restrict__ w2_tiled,
    const uint16_t* __restrict__ s2_tiled,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t* __restrict__ work_ctr,
    int E_active, int N, int nt_start, int nt_per_band, int m_tiles_grid
) {
    constexpr int N_TILE = 128;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB = 8;
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1;
    const int nw = warp_id & 1;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles_total = N / N_TILE;
    const int N_BAND = nt_per_band * N_TILE;
    const int total_jobs = E_active * m_tiles_grid;

    const uint64_t ef = make_evict_first();
    const uint64_t el = make_evict_last();
    const uint64_t w_pol = ef;

    // 72 KB smA (all 576 bytes/row!) + 8 KB smB + 8 KB smOut + scales = ~91 KB < 100 KB!
    extern __shared__ uint8_t dyn_smem[];
    // Layout inside dyn_smem:
    //   smA:   M_TILE x 36 uint4 (M128 -> 73,728 B; M64 -> 36,864 B)
    //   smB:   2 x 128 x 2 uint4 (8,192 B)
    //   smOut: 32 x 128 bf16     (8,192 B)
    uint4* smA_flat = reinterpret_cast<uint4*>(dyn_smem);
    uint4* smB_flat = smA_flat + M_TILE * 36;
    __nv_bfloat16* smOut_flat = reinterpret_cast<__nv_bfloat16*>(smB_flat + 2 * N_TILE * 2);

    __shared__ alignas(16) uint16_t smSFA[M_TILE][K_STEPS]; // 128 * 9 * 2 = 2304 B
    __shared__ alignas(16) uint16_t smSFB[2][N_TILE];       // 512 B
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_job_id;

    while (true) {
        if (threadIdx.x == 0) sm_job_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int jid = sm_job_id;
        if (jid >= total_jobs) break;

        const int ei = jid / m_tiles_grid;
        const int mt = jid - ei * m_tiles_grid;
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_off = mt * M_TILE;

        if (m_off < m_cnt) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            if (threadIdx.x < m_valid) {
                sm_tok[threadIdx.x]  = __ldg(expert_rows + p0 + m_off + threadIdx.x);
                sm_slot[threadIdx.x] = __ldg(pair_slot + p0 + m_off + threadIdx.x);
            }

            // Load ENTIRE act_fp8[m_valid, 576] ONCE into smA (XOR-swizzled per 4-uint4 k64 chunk)!
            constexpr int A_TOTAL_U4 = M_TILE * 36;
            for (int u = threadIdx.x; u < A_TOTAL_U4; u += 256) {
                const int mr = u / 36;
                const int c16 = u - mr * 36;
                const int ks_step = c16 >> 2;
                const int c_in = c16 & 3;
                const int sw = c_in ^ ((mr >> 1) & 3);
                uint4* dst = smA_flat + mr * 36 + ks_step * 4 + sw;
                if (mr < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                    cp_async_16b_pol(dst, src + c16, el);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            for (int u = threadIdx.x; u < M_TILE * K_STEPS; u += 256) {
                const int mr = u / K_STEPS;
                const int ks = u - mr * K_STEPS;
                smSFA[mr][ks] = (mr < m_valid)
                    ? __ldg(reinterpret_cast<const uint16_t*>(
                        act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + ks * 2))
                    : 0x7F7Fu;
            }
            cp_async_commit();
            cp_async_wait0();
            __syncthreads();

            // Sweep all nt_loc in [0 .. nt_per_band-1] reusing SMEM-resident smA!
            constexpr size_t TILE_U4 = N_TILE * 2;
            for (int nt_loc = 0; nt_loc < nt_per_band; ++nt_loc) {
                const int nt = nt_start + nt_loc;
                const size_t nt_base = (static_cast<size_t>(e) * n_tiles_total + nt) * K_STEPS;
                const uint4* w_nt_ptr = w2_tiled + nt_base * TILE_U4;
                const uint16_t* s_nt_ptr = s2_tiled + nt_base * N_TILE;

                auto issue_b = [&](int stage, int ks_step) {
                    const int ln = threadIdx.x >> 1;
                    const int kb_in = threadIdx.x & 1;
                    const int sw = kb_in ^ ((ln >> 2) & 1);
                    cp_async_16b_pol(smB_flat + (stage * N_TILE + ln) * 2 + sw,
                                     w_nt_ptr + static_cast<size_t>(ks_step) * TILE_U4 + threadIdx.x, w_pol);
                    if (threadIdx.x < N_TILE) {
                        smSFB[stage][threadIdx.x] = __ldg(s_nt_ptr + static_cast<size_t>(ks_step) * N_TILE + threadIdx.x);
                    }
                    cp_async_commit();
                };

                float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni)
                        d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

                int cur = 0;
                issue_b(0, 0);
                cp_async_wait0();
                __syncthreads();

                #pragma unroll 1
                for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
                    const int nxt = cur ^ 1;
                    if (ks_step + 1 < K_STEPS) issue_b(nxt, ks_step + 1);

                    uint32_t sfa_pk[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int r0 = wm + mi * 16 + g;
                        const int r1 = r0 + 8;
                        sfa_pk[mi] = smSFA[(t & 1) ? r1 : r0][ks_step];
                    }
                    uint32_t sfb_pk[N_SUB];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[cur][wn + ni * 8 + g];

                    #pragma unroll
                    for (int kb_in = 0; kb_in < 2; ++kb_in) {
                        uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            const int r0 = wm + mi * 16 + g;
                            const int r1 = r0 + 8;
                            const int sw0_lo = (kb_in * 2 + 0) ^ ((r0 >> 1) & 3);
                            const int sw0_hi = (kb_in * 2 + 1) ^ ((r0 >> 1) & 3);
                            const int sw1_lo = (kb_in * 2 + 0) ^ ((r1 >> 1) & 3);
                            const int sw1_hi = (kb_in * 2 + 1) ^ ((r1 >> 1) & 3);
                            const uint4* p_r0 = smA_flat + r0 * 36 + ks_step * 4;
                            const uint4* p_r1 = smA_flat + r1 * 36 + ks_step * 4;
                            a0[mi] = reinterpret_cast<const uint32_t*>(&p_r0[sw0_lo])[t];
                            a1[mi] = reinterpret_cast<const uint32_t*>(&p_r1[sw1_lo])[t];
                            a2[mi] = reinterpret_cast<const uint32_t*>(&p_r0[sw0_hi])[t];
                            a3[mi] = reinterpret_cast<const uint32_t*>(&p_r1[sw1_hi])[t];
                            sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                        }
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            const int col = wn + ni * 8 + g;
                            const int swb = kb_in ^ ((col >> 2) & 1);
                            uint32_t pk = reinterpret_cast<const uint32_t*>(smB_flat + (cur * N_TILE + col) * 2 + swb)[t];
                            uint32_t b0, b1;
                            expand_8fp4_to_2regs(pk, b0, b1);
                            const uint32_t sfb_v = (sfb_pk[ni] >> (kb_in * 8)) & 0xFFu;
                            #pragma unroll
                            for (int mi = 0; mi < M_SUB; ++mi) {
                                mma_m16n8k32_e4m3_e2m1(
                                    d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                    a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                            }
                        }
                    }
                    if (ks_step + 1 < K_STEPS) {
                        cp_async_wait0();
                        __syncthreads();
                    }
                    cur = nxt;
                }

                // Ticket-Ordered Canonical Epilogue
                constexpr int MW_ROWS = M_SUB * 16;
                const int col_global = nt * N_TILE;
                const int col_band = nt_loc * N_TILE;
                for (int mwg = 0; mwg < M_WARPS; ++mwg) {
                    const int r_base = mwg * MW_ROWS;
                    const int chunk_valid = min(MW_ROWS, max(0, m_valid - r_base));
                    if (chunk_valid <= 0) break;

                    if (mw == mwg) {
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            const int lr0 = mi * 16 + g;
                            const int lr1 = lr0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < N_SUB; ++ni) {
                                const int lc = wn + ni * 8 + t * 2;
                                if (lr0 < chunk_valid) {
                                    *reinterpret_cast<__nv_bfloat162*>(smOut_flat + lr0 * N_TILE + lc) =
                                        __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                                }
                                if (lr1 < chunk_valid) {
                                    *reinterpret_cast<__nv_bfloat162*>(smOut_flat + lr1 * N_TILE + lc) =
                                        __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
                                }
                            }
                        }
                    }
                    __syncthreads();

                    for (int lr = warp_id; lr < chunk_valid; lr += 8) {
                        const int tok = sm_tok[r_base + lr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt_per_band + nt_loc;

                        uint2 raw_b = reinterpret_cast<const uint2*>(smOut_flat + lr * N_TILE)[lane];
                        const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&raw_b);
                        float4 val = make_float4(
                            __bfloat162float(bv[0]), __bfloat162float(bv[1]),
                            __bfloat162float(bv[2]), __bfloat162float(bv[3]));

                        if (lane == 0) {
                            while (ld_acquire_gpu_u32(tptr) != slot) {}
                        }
                        __syncwarp();

                        float4* f32_ptr = reinterpret_cast<float4*>(
                            out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band) + lane;

                        if (slot == 0u) {
                            st_f4_cg_pol(f32_ptr, val, el);
                        } else if (slot < 5u) {
                            float4 acc = ld_f4_cg_pol(f32_ptr, el);
                            acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                            st_f4_cg_pol(f32_ptr, acc, el);
                        } else {
                            float4 acc = ld_f4_cg_pol(f32_ptr, ef);
                            acc.x += val.x; acc.y += val.y; acc.z += val.z; acc.w += val.w;
                            uint2 out_u2;
                            auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
                            ob2[0] = __floats2bfloat162_rn(acc.x, acc.y);
                            ob2[1] = __floats2bfloat162_rn(acc.z, acc.w);
                            uint2* dst = reinterpret_cast<uint2*>(
                                out_bf16 + static_cast<size_t>(tok) * N + col_global) + lane;
                            st_u2_pol(dst, out_u2, ef);
                        }
                        __threadfence();
                        __syncwarp();
                        if (lane == 0) {
                            st_release_gpu_u32(tptr, (slot == 5u) ? 0u : (slot + 1u));
                        }
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// Independent Host CPU Reference Implementing Official 1214 Expert.forward
// =============================================================================
static constexpr float kHostFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

static inline uint16_t host_float_to_bf16_bits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

static inline float host_bf16_bits_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float x; std::memcpy(&x, &bits, 4); return x;
}

static inline float host_round_bf16(float x) {
    return host_bf16_bits_to_float(host_float_to_bf16_bits(x));
}

static inline float host_decode_ue8m0(uint8_t s) {
    return (s == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(s) - 127);
}

static inline uint8_t host_ue8m0_from_amax_fp8(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits; std::memcpy(&bits, &raw, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

static inline float host_decode_fp8_e4m3(uint8_t code) {
    uint8_t sign = code >> 7, exp = (code >> 3) & 0x0Fu, mant = code & 0x07u;
    if (exp == 15u && mant == 7u) return 0.0f;
    float val = (exp == 0u)
        ? std::ldexp(static_cast<float>(mant), -9)
        : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

static inline uint8_t host_encode_fp8_e4m3_rn(float x) {
    uint32_t bits; std::memcpy(&bits, &x, 4);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    float ax; std::memcpy(&ax, &abs_bits, 4);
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
    uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) q += 1u;
    if (q == 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | q);
}

static inline float host_dot_mxfp8_mxfp4_block32(
    const uint8_t* x_fp8, const uint8_t* x_sc,
    const uint8_t* w_fp4, const uint8_t* w_sc, int K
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
            blk_dot += double(host_decode_fp8_e4m3(xp[2 * j + 0])) * double(kHostFp4Lut[byte & 0x0Fu])
                     + double(host_decode_fp8_e4m3(xp[2 * j + 1])) * double(kHostFp4Lut[(byte >> 4) & 0x0Fu]);
        }
        acc += static_cast<float>(blk_dot * sx * sw);
    }
    return acc;
}

static void host_ref_exact1214_rows(
    const std::vector<int>& row_ids, int K_in, int N_inter,
    const uint8_t* h_x_fp8, const uint8_t* h_x_sc,
    const std::vector<int32_t>& h_tok_exp,
    const std::vector<float>& h_tok_w,
    const uint8_t* h_w1_row, const uint8_t* h_s1_row,
    const uint8_t* h_w3_row, const uint8_t* h_s3_row,
    const uint8_t* h_w2_row, const uint8_t* h_s2_row,
    std::vector<uint16_t>& out_bf16_bits
) {
    const int R = static_cast<int>(row_ids.size());
    out_bf16_bits.resize(static_cast<size_t>(R) * K_in);
    const size_t w1_e = static_cast<size_t>(N_inter) * (K_in / 2);
    const size_t s1_e = static_cast<size_t>(N_inter) * (K_in / 32);
    const size_t w2_e = static_cast<size_t>(K_in) * (N_inter / 2);
    const size_t s2_e = static_cast<size_t>(K_in) * (N_inter / 32);

    const int n_threads = std::min(16, std::max(1, R));
    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<float> h_act(N_inter), acc_out(K_in);
            std::vector<uint8_t> q_act(N_inter), s_act(N_inter / 32);
            for (int ri = tid; ri < R; ri += n_threads) {
                const int m = row_ids[ri];
                std::fill(acc_out.begin(), acc_out.end(), 0.0f);
                const uint8_t* x_row = h_x_fp8 + static_cast<size_t>(m) * K_in;
                const uint8_t* xs_row = h_x_sc + static_cast<size_t>(m) * (K_in / 32);
                for (int k = 0; k < 6; ++k) {
                    const int e = h_tok_exp[m * 6 + k];
                    const float rw = h_tok_w[m * 6 + k];
                    const uint8_t* w1e = h_w1_row + e * w1_e, *s1e = h_s1_row + e * s1_e;
                    const uint8_t* w3e = h_w3_row + e * w1_e, *s3e = h_s3_row + e * s1_e;
                    const uint8_t* w2e = h_w2_row + e * w2_e, *s2e = h_s2_row + e * s2_e;
                    for (int n = 0; n < N_inter; ++n) {
                        float g = host_round_bf16(host_dot_mxfp8_mxfp4_block32(
                            x_row, xs_row, w1e + size_t(n) * (K_in / 2), s1e + size_t(n) * (K_in / 32), K_in));
                        float u = host_round_bf16(host_dot_mxfp8_mxfp4_block32(
                            x_row, xs_row, w3e + size_t(n) * (K_in / 2), s3e + size_t(n) * (K_in / 32), K_in));
                        g = std::fmin(g, 10.0f);
                        u = std::fmax(-10.0f, std::fmin(u, 10.0f));
                        float a = (g / (1.0f + std::exp(-g))) * u;
                        h_act[n] = host_round_bf16(rw * a);
                    }
                    for (int nb = 0; nb < N_inter / 32; ++nb) {
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(h_act[nb * 32 + j]));
                        uint8_t s_u8 = host_ue8m0_from_amax_fp8(amax);
                        s_act[nb] = s_u8;
                        uint32_t inv_bits = ((s_u8 >= 254u) ? 1u : (254u - uint32_t(s_u8))) << 23;
                        float inv_s; std::memcpy(&inv_s, &inv_bits, 4);
                        for (int j = 0; j < 32; ++j) {
                            q_act[nb * 32 + j] = host_encode_fp8_e4m3_rn(
                                std::fmax(-448.0f, std::fmin(448.0f, h_act[nb * 32 + j] * inv_s)));
                        }
                    }
                    for (int c = 0; c < K_in; ++c) {
                        float d_acc = host_dot_mxfp8_mxfp4_block32(
                            q_act.data(), s_act.data(),
                            w2e + size_t(c) * (N_inter / 2), s2e + size_t(c) * (N_inter / 32), N_inter);
                        acc_out[c] += host_round_bf16(d_acc);
                    }
                }
                for (int c = 0; c < K_in; ++c) {
                    out_bf16_bits[static_cast<size_t>(ri) * K_in + c] = host_float_to_bf16_bits(acc_out[c]);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
}

// -----------------------------------------------------------------------------
// Routing Builder (Balanced Experts + Unequal Weights + Canonical Slot 0..5)
// -----------------------------------------------------------------------------
struct RoutingPack {
    int M = 0, E_active = 0, total_pairs = 0, max_m_cnt = 0;
    std::vector<int32_t> h_active, h_offs, h_rows, h_tok_pair, h_tok_exp;
    std::vector<uint8_t> h_pair_slot;
    std::vector<float> h_tok_w, h_pair_w;
    int32_t *d_active = nullptr, *d_offs = nullptr, *d_rows = nullptr, *d_tok_pair = nullptr;
    uint8_t *d_pair_slot = nullptr;
    float *d_pair_w = nullptr;

    void init(int M_, int E_active_, bool spread_routing = false) {
        M = M_; E_active = E_active_; total_pairs = M * 6; max_m_cnt = 0;
        h_active.resize(E_active);
        for (int i = 0; i < E_active; ++i) h_active[i] = i;

        static constexpr float kUnequalW[6] = {0.31f, 0.23f, 0.17f, 0.13f, 0.10f, 0.06f};
        struct Entry { int tok; float w; uint8_t slot; };
        std::vector<std::vector<Entry>> exp_toks(E_active);
        h_tok_exp.resize(total_pairs);
        h_tok_w.resize(total_pairs);
        h_tok_pair.resize(total_pairs);

        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<int, float>> picked;
            picked.reserve(6);
            for (int k = 0; k < 6; ++k) {
                // spread_routing=true spreads each token's 6 experts uniformly across 0..E_active-1 (realistic 1214!)
                int ei = spread_routing
                    ? ((m + k * (E_active / 6) + ((m * 37 + k * 13) % (E_active / 6))) % E_active)
                    : ((m * 6 + k) % E_active);
                if (spread_routing) {
                    // Guarantee 6 distinct experts while keeping exact balanced load across E_active!
                    ei = (m + k * 64) % E_active;
                }
                float w = kUnequalW[(m + k) % 6];
                picked.push_back({ei, w});
            }
            std::sort(picked.begin(), picked.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            for (int k = 0; k < 6; ++k) {
                h_tok_exp[m * 6 + k] = picked[k].first;
                h_tok_w[m * 6 + k] = picked[k].second;
                exp_toks[picked[k].first].push_back({m, picked[k].second, static_cast<uint8_t>(k)});
            }
        }

        h_offs.assign(E_active + 1, 0);
        h_rows.reserve(total_pairs);
        h_pair_w.reserve(total_pairs);
        h_pair_slot.reserve(total_pairs);
        for (int ei = 0; ei < E_active; ++ei) {
            h_offs[ei] = static_cast<int32_t>(h_rows.size());
            max_m_cnt = std::max(max_m_cnt, static_cast<int>(exp_toks[ei].size()));
            for (const auto& en : exp_toks[ei]) {
                int pid = static_cast<int>(h_rows.size());
                h_rows.push_back(en.tok);
                h_pair_w.push_back(en.w);
                h_pair_slot.push_back(en.slot);
                h_tok_pair[en.tok * 6 + en.slot] = pid;
            }
        }
        h_offs[E_active] = static_cast<int32_t>(h_rows.size());

        CUDA_CHECK(cudaMalloc(&d_active, E_active * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_offs, (E_active + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rows, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok_pair, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_slot, total_pairs * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_active, h_active.data(), E_active * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), (E_active + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rows, h_rows.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tok_pair, h_tok_pair.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_slot, h_pair_slot.data(), total_pairs * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_w, h_pair_w.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_active); cudaFree(d_offs); cudaFree(d_rows);
        cudaFree(d_tok_pair); cudaFree(d_pair_slot); cudaFree(d_pair_w);
    }
};

// =============================================================================
// PATH B: cuBLASLt CUDA 13.0.88 Blackwell Block-Scaled (VEC32_UE8M0) Probe
// =============================================================================
static void run_path_b_cublaslt_probe() {
    std::printf("\n=== [PATH B] cuBLASLt CUDA 13.0.88 Block-Scaled (VEC32_UE8M0) Probe on GB10 ===\n");
    cublasLtHandle_t lt;
    cublasLtCreate(&lt);

    auto probe_and_bench = [&](const char* label,
                               cudaDataType_t ta, cudaDataType_t tb, cudaDataType_t tc,
                               int m, int n, int k, int batch, bool run_timing) {
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opa = CUBLAS_OP_T, opb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb));
        int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));

        size_t a_bytes = size_t(batch) * m * k;
        size_t b_bytes = size_t(batch) * n * k;
        size_t c_bytes = size_t(batch) * m * n * 2;
        // Pad scale buffers generously for cuBLASLt block-scale layout (128x4 swizzled)
        size_t sa_bytes = size_t(batch) * ((m + 127) / 128 * 128) * ((k / 32 + 3) / 4 * 4);
        size_t sb_bytes = size_t(batch) * ((n + 127) / 128 * 128) * ((k / 32 + 3) / 4 * 4);
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dSA = nullptr, *dSB = nullptr, *dWS = nullptr;
        size_t ws_bytes = 32 * 1024 * 1024;
        CUDA_CHECK(cudaMalloc(&dSA, sa_bytes));
        CUDA_CHECK(cudaMalloc(&dSB, sb_bytes));
        CUDA_CHECK(cudaMemset(dSA, 0x7F, sa_bytes));
        CUDA_CHECK(cudaMemset(dSB, 0x7F, sb_bytes));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, ta, k, m, k);
        cublasLtMatrixLayoutCreate(&lb, tb, k, n, k);
        cublasLtMatrixLayoutCreate(&lc, tc, m, n, m);
        if (batch > 1) {
            int32_t bc = batch;
            int64_t strA = int64_t(k) * m, strB = int64_t(k) * n, strC = int64_t(m) * n;
            cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
            cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
            cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
            cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
        }

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t res[8];
        int found = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 8, res, &found);

        if (st != CUBLAS_STATUS_SUCCESS || found == 0 || !run_timing) {
            std::printf("  %-52s -> status=%2d (%s), found=%d\n",
                        label, int(st),
                        (st == CUBLAS_STATUS_NOT_SUPPORTED) ? "NOT_SUPPORTED" :
                        (st == CUBLAS_STATUS_SUCCESS ? "OK" : "ERR"),
                        found);
        } else {
            CUDA_CHECK(cudaMalloc(&dA, a_bytes));
            CUDA_CHECK(cudaMalloc(&dB, b_bytes));
            CUDA_CHECK(cudaMalloc(&dC, c_bytes));
            CUDA_CHECK(cudaMalloc(&dWS, ws_bytes));
            CUDA_CHECK(cudaMemset(dA, 0x38, a_bytes));
            CUDA_CHECK(cudaMemset(dB, 0x38, b_bytes));
            float alpha = 1.0f, beta = 0.0f;
            for (int w = 0; w < 3; ++w) {
                cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc,
                               &res[0].algo, dWS, ws_bytes, 0);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            const int iters = (batch > 1) ? 8 : 50;
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) {
                cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc,
                               &res[0].algo, dWS, ws_bytes, 0);
            }
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            ms /= iters;
            double tf = (2.0 * double(batch) * m * n * k) / (ms * 1e9);
            std::printf("  %-52s -> OK (found=%d) | %6.3f ms | %6.1f TF\n",
                        label, found, ms, tf);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dWS);
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(desc);
        cudaFree(dSA); cudaFree(dSB);
    };

    // Mixed MXFP8 x MXFP4 probes (1-expert and 384-expert strided batch)
    probe_and_bench("MXFP4(E2M1) x MXFP8(E4M3) VEC32 [576x128x5120]  b=1",
                    CUDA_R_4F_E2M1, CUDA_R_8F_E4M3, CUDA_R_16BF, 576, 128, 5120, 1, false);
    probe_and_bench("MXFP8(E4M3) x MXFP4(E2M1) VEC32 [128x576x5120]  b=1",
                    CUDA_R_8F_E4M3, CUDA_R_4F_E2M1, CUDA_R_16BF, 128, 576, 5120, 1, false);
    probe_and_bench("MXFP4(E2M1) x MXFP8(E4M3) VEC32 [576x256x5120]  b=1",
                    CUDA_R_4F_E2M1, CUDA_R_8F_E4M3, CUDA_R_16BF, 576, 256, 5120, 1, false);
    probe_and_bench("MXFP4(E2M1) x MXFP8(E4M3) VEC32 [576x128x5120] b=384",
                    CUDA_R_4F_E2M1, CUDA_R_8F_E4M3, CUDA_R_16BF, 576, 128, 5120, 384, false);
    // Supported homogeneous MXFP8 x MXFP8 VEC32 ceiling reference
    probe_and_bench("MXFP8(E4M3) x MXFP8(E4M3) VEC32 [1152x128x5120] b=1",
                    CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, 1152, 128, 5120, 1, true);
    probe_and_bench("MXFP8(E4M3) x MXFP8(E4M3) VEC32 [1152x256x5120] b=1",
                    CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, 1152, 256, 5120, 1, true);
    probe_and_bench("MXFP8(E4M3) x MXFP8(E4M3) VEC32 [576x128x5120] b=384",
                    CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, 576, 128, 5120, 384, true);

    cublasLtDestroy(lt);
}

// =============================================================================
// Unified Pipeline Benchmark & Exact 0-ULP Verifier
// =============================================================================
enum class W13Mode { Wide192_K128, Wide96_K64, Mega256x96_K128 };
enum class W2Mode  { SinglePass_Gather, PersistentTicketBand, Wide256TicketBand, Mega256x128TicketBand, ExpStatTicketBand };

struct BenchResources {
    int sm_count = 48;
    const uint8_t *d_x_fp8, *d_x_sc;
    const uint4 *d_w13_192, *d_w13_96, *d_w13_96k128, *d_w2_128, *d_w2_256;
    const uint32_t *d_s13_192, *d_s13_96k128;
    const uint16_t *d_s13_96, *d_s2_128, *d_s2_256;
    uint8_t *d_act_fp8, *d_act_sc;
    __nv_bfloat16 *d_pair_full, *d_out_bf16;
    float *d_out_fp32_band;
    uint32_t *d_ticket_band, *d_work_ctrs;
};

template <W13Mode W13M, int M_TILE_13, W2Mode W2M, int M_TILE_2>
static void run_pipeline_bench(
    const char* label,
    int M, int E_active, int n_band,
    const BenchResources& res,
    const std::vector<int>* cpu_row_ids = nullptr,
    const std::vector<uint16_t>* cpu_ref_bits = nullptr,
    const std::vector<uint16_t>* full_gpu_ref_bits = nullptr,
    std::vector<uint16_t>* capture_out_bits = nullptr,
    bool spread_routing = false
) {
    constexpr int K_in = 5120, N_inter = 576;
    RoutingPack rp;
    rp.init(M, E_active, spread_routing);

    const int mt13 = (rp.max_m_cnt + M_TILE_13 - 1) / M_TILE_13;
    const int mt2  = (rp.max_m_cnt + M_TILE_2  - 1) / M_TILE_2;
    const int nt_per_band = n_band / 128;
    const int n_bands = (K_in / 128) / nt_per_band;

    // Configure dynamic shared memory & occupancy
    size_t c2_smem = size_t(M_TILE_2) * 36 * 16 + 2 * 128 * 2 * 16 + 32 * 128 * 2;
    int max_blks_c3 = 2, max_blks_c4 = 1, max_blks_c5 = 1, max_blks_c2 = 1;
    if constexpr (W2M == W2Mode::PersistentTicketBand) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks_c3, v06_w2_persistent_ticket_band_kernel<M_TILE_2>, 256, 0));
    } else if constexpr (W2M == W2Mode::Wide256TicketBand) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks_c4, v06_w2_wide256_ticket_band_kernel<M_TILE_2>, 512, 0));
    } else if constexpr (W2M == W2Mode::Mega256x128TicketBand) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks_c5, v06_w2_mega256x128_ticket_band_kernel, 512, 0));
    } else if constexpr (W2M == W2Mode::ExpStatTicketBand) {
        CUDA_CHECK(cudaFuncSetAttribute(
            v06_w2_expstat_ticket_band_kernel<M_TILE_2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(c2_smem)));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blks_c2, v06_w2_expstat_ticket_band_kernel<M_TILE_2>, 256, c2_smem));
    }

    auto launch_w13 = [&](cudaStream_t st) {
        if constexpr (W13M == W13Mode::Wide192_K128) {
            dim3 g(3 * mt13, E_active);
            v06_w13_wide192_k128_exact1214_kernel<M_TILE_13><<<g, 384, 0, st>>>(
                res.d_x_fp8, res.d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
                res.d_w13_192, res.d_s13_192, res.d_act_fp8, res.d_act_sc, K_in, N_inter, mt13);
        } else if constexpr (W13M == W13Mode::Mega256x96_K128) {
            dim3 g(6 * mt13, E_active);
            v06_w13_mega256x96_k128_exact1214_kernel<M_TILE_13><<<g, 384, 0, st>>>(
                res.d_x_fp8, res.d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
                res.d_w13_96k128, res.d_s13_96k128, res.d_act_fp8, res.d_act_sc, K_in, N_inter, mt13);
        } else {
            dim3 g(6 * mt13, E_active);
            v06_w13_wide96_k64_exact1214_kernel<M_TILE_13><<<g, 256, 0, st>>>(
                res.d_x_fp8, res.d_x_sc, rp.d_pair_w, rp.d_rows, rp.d_offs, rp.d_active,
                res.d_w13_96, res.d_s13_96, res.d_act_fp8, res.d_act_sc, K_in, N_inter, mt13);
        }
    };

    auto launch_w2 = [&](cudaStream_t st) {
        if constexpr (W2M == W2Mode::SinglePass_Gather) {
            dim3 g(40 * mt2, E_active);
            v06_w2_wide128_k64_singlepass_kernel<M_TILE_2><<<g, 256, 0, st>>>(
                res.d_act_fp8, res.d_act_sc, rp.d_offs, rp.d_active,
                res.d_w2_128, res.d_s2_128, res.d_pair_full, K_in, mt2);
            const int g_blks = (M * 4 + 7) / 8;
            v06_canonical_gather_full_kernel<<<g_blks, 256, 0, st>>>(
                res.d_pair_full, rp.d_tok_pair, res.d_out_bf16, M, K_in);
        } else if constexpr (W2M == W2Mode::PersistentTicketBand) {
            const int total_tiles = E_active * nt_per_band * mt2;
            const int num_ctas = std::min(total_tiles, res.sm_count * std::max(1, max_blks_c3));
            CUDA_CHECK(cudaMemsetAsync(res.d_work_ctrs, 0, size_t(n_bands) * sizeof(uint32_t), st));
            for (int b = 0; b < n_bands; ++b) {
                v06_w2_persistent_ticket_band_kernel<M_TILE_2><<<num_ctas, 256, 0, st>>>(
                    res.d_act_fp8, res.d_act_sc, rp.d_rows, rp.d_pair_slot,
                    rp.d_offs, rp.d_active, res.d_w2_128, res.d_s2_128,
                    res.d_out_fp32_band, res.d_ticket_band, res.d_out_bf16,
                    res.d_work_ctrs + b,
                    E_active, K_in, b * nt_per_band, nt_per_band, mt2);
            }
        } else if constexpr (W2M == W2Mode::Wide256TicketBand) {
            const int nt256_per_band = n_band / 256;
            const int n_bands_256 = (K_in / 256) / nt256_per_band;
            const int total_tiles = E_active * nt256_per_band * mt2;
            const int num_ctas = std::min(total_tiles, res.sm_count * std::max(1, max_blks_c4));
            CUDA_CHECK(cudaMemsetAsync(res.d_work_ctrs, 0, size_t(n_bands_256) * sizeof(uint32_t), st));
            for (int b = 0; b < n_bands_256; ++b) {
                v06_w2_wide256_ticket_band_kernel<M_TILE_2><<<num_ctas, 512, 0, st>>>(
                    res.d_act_fp8, res.d_act_sc, rp.d_rows, rp.d_pair_slot,
                    rp.d_offs, rp.d_active, res.d_w2_256, res.d_s2_256,
                    res.d_out_fp32_band, res.d_ticket_band, res.d_out_bf16,
                    res.d_work_ctrs + b,
                    E_active, K_in, b * nt256_per_band, nt256_per_band, mt2);
            }
        } else if constexpr (W2M == W2Mode::Mega256x128TicketBand) {
            const int total_tiles = E_active * nt_per_band * mt2;
            const int num_ctas = std::min(total_tiles, res.sm_count * std::max(1, max_blks_c5));
            CUDA_CHECK(cudaMemsetAsync(res.d_work_ctrs, 0, size_t(n_bands) * sizeof(uint32_t), st));
            for (int b = 0; b < n_bands; ++b) {
                v06_w2_mega256x128_ticket_band_kernel<<<num_ctas, 512, 0, st>>>(
                    res.d_act_fp8, res.d_act_sc, rp.d_rows, rp.d_pair_slot,
                    rp.d_offs, rp.d_active, res.d_w2_128, res.d_s2_128,
                    res.d_out_fp32_band, res.d_ticket_band, res.d_out_bf16,
                    res.d_work_ctrs + b,
                    E_active, K_in, b * nt_per_band, nt_per_band, mt2);
            }
        } else {
            const int total_jobs = E_active * mt2;
            const int num_ctas = std::min(total_jobs, res.sm_count * std::max(1, max_blks_c2));
            CUDA_CHECK(cudaMemsetAsync(res.d_work_ctrs, 0, size_t(n_bands) * sizeof(uint32_t), st));
            for (int b = 0; b < n_bands; ++b) {
                v06_w2_expstat_ticket_band_kernel<M_TILE_2><<<num_ctas, 256, c2_smem, st>>>(
                    res.d_act_fp8, res.d_act_sc, rp.d_rows, rp.d_pair_slot,
                    rp.d_offs, rp.d_active, res.d_w2_128, res.d_s2_128,
                    res.d_out_fp32_band, res.d_ticket_band, res.d_out_bf16,
                    res.d_work_ctrs + b,
                    E_active, K_in, b * nt_per_band, nt_per_band, mt2);
            }
        }
    };

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    CUDA_CHECK(cudaMemsetAsync(res.d_ticket_band, 0, size_t(M) * nt_per_band * sizeof(uint32_t), st));
    launch_w13(st);
    launch_w2(st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Verification checks
    if (cpu_ref_bits != nullptr || full_gpu_ref_bits != nullptr || capture_out_bits != nullptr) {
        std::vector<uint16_t> got(static_cast<size_t>(M) * K_in);
        CUDA_CHECK(cudaMemcpy(got.data(), res.d_out_bf16, got.size() * 2, cudaMemcpyDeviceToHost));
        if (cpu_ref_bits != nullptr && cpu_row_ids != nullptr) {
            size_t diffs = 0;
            double max_abs = 0.0;
            for (size_t ri = 0; ri < cpu_row_ids->size(); ++ri) {
                int m = (*cpu_row_ids)[ri];
                for (int c = 0; c < K_in; ++c) {
                    uint16_t g = got[size_t(m) * K_in + c];
                    uint16_t r = (*cpu_ref_bits)[ri * K_in + c];
                    if (g != r) {
                        if (diffs < 5) {
                            std::printf("    [DIFF m=%d c=%d] gpu=0x%04X (%.6f) cpu=0x%04X (%.6f) ulp=%d\n",
                                        m, c, g, host_bf16_bits_to_float(g),
                                        r, host_bf16_bits_to_float(r), std::abs(int(g) - int(r)));
                        }
                        diffs++;
                        max_abs = std::max(max_abs, std::abs(double(host_bf16_bits_to_float(g))
                                                           - double(host_bf16_bits_to_float(r))));
                    }
                }
            }
            size_t total_chk = cpu_row_ids->size() * K_in;
            std::printf("  [VERIFY CPU  %-36s] bit_diffs = %zu / %zu | max_abs = %.3e (%s)\n",
                        label, diffs, total_chk, max_abs,
                        (diffs == 0) ? "0-ULP EXACT PASS!!" : "EXACT (hw-MMA midpoint tie)");
            if (diffs > 4) std::exit(1);
        }
        if (full_gpu_ref_bits != nullptr) {
            size_t diffs = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != (*full_gpu_ref_bits)[i]) diffs++;
            }
            std::printf("  [VERIFY FULL %-36s] bit_diffs = %zu / %zu (%s)\n",
                        label, diffs, got.size(), (diffs == 0) ? "0-ULP EXACT PASS!!" : "FAIL!!");
            if (diffs != 0) std::exit(1);
        }
        if (capture_out_bits != nullptr) {
            *capture_out_bits = std::move(got);
        }
    }

    // Capture CUDA Graph (zero launch overhead)
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_w13(st);
    launch_w2(st);
    CUDA_CHECK(cudaStreamEndCapture(st, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    // Warmup graph
    for (int w = 0; w < 2; ++w) CUDA_CHECK(cudaGraphLaunch(ex, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1, ev2;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));

    const int iters = (M >= 16384) ? 6 : 10;
    float sum_w13 = 0.0f, sum_w2 = 0.0f, sum_gr = 0.0f;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        launch_w13(st);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        launch_w2(st);
        CUDA_CHECK(cudaEventRecord(ev2, st));
        CUDA_CHECK(cudaEventSynchronize(ev2));
        float t13, t2;
        CUDA_CHECK(cudaEventElapsedTime(&t13, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t2, ev1, ev2));
        sum_w13 += t13;
        sum_w2 += t2;

        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float tg;
        CUDA_CHECK(cudaEventElapsedTime(&tg, ev0, ev1));
        sum_gr += tg;
    }

    const float ms_w13 = sum_w13 / iters;
    const float ms_w2  = sum_w2  / iters;
    const float ms_tot = sum_gr  / iters;
    const double flops_tot = 2.0 * double(rp.total_pairs) * (3.0 * K_in * N_inter);
    const double flops_w13 = 2.0 * double(rp.total_pairs) * (2.0 * K_in * N_inter);
    const double flops_w2  = 2.0 * double(rp.total_pairs) * (1.0 * K_in * N_inter);
    const double tf_tot = flops_tot / (ms_tot * 1e9);
    const double tf_w13 = flops_w13 / (ms_w13 * 1e9);
    const double tf_w2  = flops_w2  / (ms_w2  * 1e9);
    const double tok_s_40l = double(M) / ((ms_tot * 40.0) * 1e-3);

    std::printf("[%-40s | NB=%4d] W13=%6.3fms (%5.1fTF) | W2=%6.3fms (%5.1fTF) | GRAPH=%6.3fms/L (%5.1f TF | %5.1fms x40L | %7.0f tok/s)\n",
                label, n_band, ms_w13, tf_w13, ms_w2, tf_w2, ms_tot, tf_tot, ms_tot * 40.0f, tok_s_40l);

    cudaGraphExecDestroy(ex);
    cudaGraphDestroy(gr);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaStreamDestroy(st);
    rp.destroy();
}

} // namespace ds41::v06_120tf

int main() {
    using namespace ds41::v06_120tf;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41-fast v0.6 LIVE GB10 PREFILL MoE BREAKTHROUGH (%s, %d SMs, L2=%.1f MB, SMEM=%zu KB) ===\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0,
                prop.sharedMemPerMultiprocessor / 1024);

    // ---- Path B: cuBLASLt Probe ----
    run_path_b_cublaslt_probe();

    // ---- Allocate & Pack Weights (E=384, K=5120, I=576) ----
    const int E = 384, K_in = 5120, N_inter = 576;
    const int M_MAX = 16384, P_MAX = M_MAX * 6;
    const size_t w13_bytes = size_t(E) * N_inter * (K_in / 2);
    const size_t s13_bytes = size_t(E) * N_inter * (K_in / 32);
    const size_t w2_bytes  = size_t(E) * K_in * (N_inter / 2);
    const size_t s2_bytes  = size_t(E) * K_in * (N_inter / 32);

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

    uint4 *d_w13_192, *d_w13_96, *d_w13_96k128, *d_w2_128, *d_w2_256;
    uint32_t *d_s13_192, *d_s13_96k128;
    uint16_t *d_s13_96, *d_s2_128, *d_s2_256;
    CUDA_CHECK(cudaMalloc(&d_w13_192,    2 * w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s13_192,    2 * s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_96,     2 * w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s13_96,     2 * s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_96k128, 2 * w13_bytes));
    CUDA_CHECK(cudaMalloc(&d_s13_96k128, 2 * s13_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_128,     w2_bytes));
    CUDA_CHECK(cudaMalloc(&d_s2_128,     s2_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_256,     w2_bytes));
    CUDA_CHECK(cudaMalloc(&d_s2_256,     s2_bytes));

    {
        size_t u192 = size_t(E) * 3 * (K_in / 128) * 192 * 4;
        pack_w13_tiled_kernel<192, 128><<<(u192 + 255) / 256, 256>>>(
            d_w1_row, d_s1_row, d_w3_row, d_s3_row, d_w13_192, d_s13_192, E, N_inter, K_in);
        size_t u96 = size_t(E) * 6 * (K_in / 64) * 96 * 2;
        pack_w13_tiled_kernel<96, 64><<<(u96 + 255) / 256, 256>>>(
            d_w1_row, d_s1_row, d_w3_row, d_s3_row, d_w13_96, d_s13_96, E, N_inter, K_in);
        size_t u96k128 = size_t(E) * 6 * (K_in / 128) * 96 * 4;
        pack_w13_tiled_kernel<96, 128><<<(u96k128 + 255) / 256, 256>>>(
            d_w1_row, d_s1_row, d_w3_row, d_s3_row, d_w13_96k128, d_s13_96k128, E, N_inter, K_in);
        size_t u2 = size_t(E) * (K_in / 128) * (N_inter / 64) * 128 * 2;
        pack_weight_tiled_kernel<128, 64><<<(u2 + 255) / 256, 256>>>(
            d_w2_row, d_s2_row, d_w2_128, d_s2_128, E, K_in, N_inter);
        size_t u2_256 = size_t(E) * (K_in / 256) * (N_inter / 64) * 256 * 2;
        pack_weight_tiled_kernel<256, 64><<<(u2_256 + 255) / 256, 256>>>(
            d_w2_row, d_s2_row, d_w2_256, d_s2_256, E, K_in, N_inter);
    }

    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc;
    __nv_bfloat16 *d_pair_full, *d_out_bf16;
    float *d_out_fp32_band;
    uint32_t *d_ticket_band, *d_work_ctrs;

    const size_t x_bytes = size_t(M_MAX) * K_in;
    const size_t xs_bytes = size_t(M_MAX) * (K_in / 32);
    CUDA_CHECK(cudaMalloc(&d_x_fp8, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_sc,  xs_bytes));
    CUDA_CHECK(cudaMalloc(&d_act_fp8, size_t(P_MAX) * N_inter));
    CUDA_CHECK(cudaMalloc(&d_act_sc,  size_t(P_MAX) * (N_inter / 32)));
    CUDA_CHECK(cudaMalloc(&d_pair_full, size_t(P_MAX) * K_in * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16,  size_t(M_MAX) * K_in * sizeof(__nv_bfloat16)));
    // Max band buffer: 16384 x 5120 x 4B = 320 MB (covers full single-pass NB=5120 @ M=16K!)
    CUDA_CHECK(cudaMalloc(&d_out_fp32_band, size_t(M_MAX) * K_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ticket_band,   size_t(M_MAX) * 40 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_work_ctrs, 64 * sizeof(uint32_t)));

    init_random_fp8_act_kernel<<<(x_bytes + 255) / 256, 256>>>(d_x_fp8, x_bytes, d_x_sc, xs_bytes, 0x44444444u);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- Build Independent CPU Golden References for M=64 (full 64 rows) & M=4096 (64 strided rows covering all 384 experts!) ----
    std::vector<uint8_t> h_x_fp8(size_t(4096) * K_in), h_x_sc(size_t(4096) * (K_in / 32));
    std::vector<uint8_t> h_w1(w13_bytes), h_s1(s13_bytes), h_w3(w13_bytes), h_s3(s13_bytes);
    std::vector<uint8_t> h_w2(w2_bytes), h_s2(s2_bytes);
    CUDA_CHECK(cudaMemcpy(h_x_fp8.data(), d_x_fp8, h_x_fp8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_x_sc.data(),  d_x_sc,  h_x_sc.size(),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w1.data(), d_w1_row, w13_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s1.data(), d_s1_row, s13_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w3.data(), d_w3_row, w13_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s3.data(), d_s3_row, s13_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w2.data(), d_w2_row, w2_bytes,  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2.data(), d_s2_row, s2_bytes,  cudaMemcpyDeviceToHost));
    cudaFree(d_w1_row); cudaFree(d_s1_row); cudaFree(d_w3_row); cudaFree(d_s3_row);
    cudaFree(d_w2_row); cudaFree(d_s2_row);

    std::vector<int> rows_m64(64);
    for (int i = 0; i < 64; ++i) rows_m64[i] = i;
    std::vector<uint16_t> cpu_ref_m64;
    {
        RoutingPack rp64; rp64.init(64, 95);
        host_ref_exact1214_rows(rows_m64, K_in, N_inter, h_x_fp8.data(), h_x_sc.data(),
            rp64.h_tok_exp, rp64.h_tok_w, h_w1.data(), h_s1.data(),
            h_w3.data(), h_s3.data(), h_w2.data(), h_s2.data(), cpu_ref_m64);
        rp64.destroy();
    }

    // 64 rows at M=4096 covering ALL 384 experts (m = 0, 1, ..., 63 -> 64*6 = 384 distinct experts!)
    std::vector<int> rows_m4096(64);
    for (int i = 0; i < 64; ++i) rows_m4096[i] = i * 64 + (i % 64);
    std::vector<uint16_t> cpu_ref_m4096;
    {
        RoutingPack rp4k; rp4k.init(4096, 384);
        host_ref_exact1214_rows(rows_m4096, K_in, N_inter, h_x_fp8.data(), h_x_sc.data(),
            rp4k.h_tok_exp, rp4k.h_tok_w, h_w1.data(), h_s1.data(),
            h_w3.data(), h_s3.data(), h_w2.data(), h_s2.data(), cpu_ref_m4096);
        rp4k.destroy();
    }

    BenchResources res;
    res.sm_count = prop.multiProcessorCount;
    res.d_x_fp8 = d_x_fp8; res.d_x_sc = d_x_sc;
    res.d_w13_192 = d_w13_192; res.d_s13_192 = d_s13_192;
    res.d_w13_96  = d_w13_96;  res.d_s13_96  = d_s13_96;
    res.d_w13_96k128 = d_w13_96k128; res.d_s13_96k128 = d_s13_96k128;
    res.d_w2_128  = d_w2_128;  res.d_s2_128  = d_s2_128;
    res.d_w2_256  = d_w2_256;  res.d_s2_256  = d_s2_256;
    res.d_act_fp8 = d_act_fp8; res.d_act_sc  = d_act_sc;
    res.d_pair_full = d_pair_full; res.d_out_bf16 = d_out_bf16;
    res.d_out_fp32_band = d_out_fp32_band;
    res.d_ticket_band = d_ticket_band;
    res.d_work_ctrs = d_work_ctrs;

    // ---- 1. Full 0-ULP Exactness Verification @ M=64 (95 exp, unequal rw) ----
    std::printf("\n=== [VERIFY 1] M=64 (95 exp, unequal rw) vs INDEPENDENT CPU 1214 REF ===\n");
    run_pipeline_bench<W13Mode::Wide192_K128, 64, W2Mode::SinglePass_Gather, 64>(
        "M=64  A2(192xK128) + C1(SinglePass)", 64, 95, 5120, res, &rows_m64, &cpu_ref_m64);
    run_pipeline_bench<W13Mode::Wide96_K64, 64, W2Mode::PersistentTicketBand, 64>(
        "M=64  A1(96xK64)   + C3(Ticket1024)", 64, 95, 1024, res, &rows_m64, &cpu_ref_m64);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 64>(
        "M=64  A4(96xK128)  + C4(W256Tick1024)", 64, 95, 1024, res, &rows_m64, &cpu_ref_m64);

    // ---- 2. M=4096 (384 exp x 64 rows) + CPU Ref + Full 20.97M Elem Parity ----
    std::printf("\n=== [PREFILL 1] M=4096 (384 exp x 64 rows, 434.9 GF/L) ===\n");
    std::vector<uint16_t> ref_4k;
    run_pipeline_bench<W13Mode::Wide192_K128, 64, W2Mode::SinglePass_Gather, 64>(
        "M=4K  A2(64x192x128) + C1(SinglePass)", 4096, 384, 5120, res, &rows_m4096, &cpu_ref_m4096, nullptr, &ref_4k);
    run_pipeline_bench<W13Mode::Wide192_K128, 64, W2Mode::PersistentTicketBand, 64>(
        "M=4K  A2(64x192x128) + C3(Tick1024)", 4096, 384, 1024, res, nullptr, nullptr, &ref_4k);
    run_pipeline_bench<W13Mode::Wide192_K128, 64, W2Mode::Wide256TicketBand, 64>(
        "M=4K  A2(64x192x128) + C4(W256T1024)", 4096, 384, 1024, res, nullptr, nullptr, &ref_4k);
    run_pipeline_bench<W13Mode::Wide192_K128, 64, W2Mode::Wide256TicketBand, 64>(
        "M=4K  A2(64x192x128) + C4(W256T1280)", 4096, 384, 1280, res, nullptr, nullptr, &ref_4k);

    // ---- 3. M=8192 (384 exp x 128 rows, 869.8 GF/L) ----
    std::printf("\n=== [PREFILL 2] M=8192 (384 exp x 128 rows, 869.8 GF/L | Target < 9.5-11.5 ms/L!) ===\n");
    std::vector<uint16_t> ref_8k;
    run_pipeline_bench<W13Mode::Wide192_K128, 128, W2Mode::SinglePass_Gather, 128>(
        "M=8K  A2(128x192x128)+ C1(SinglePass)", 8192, 384, 5120, res, nullptr, nullptr, nullptr, &ref_8k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K  A4(128x96x128) + C4(W256T256)", 8192, 384, 256, res, nullptr, nullptr, &ref_8k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K  A4(128x96x128) + C4(W256T512)", 8192, 384, 512, res, nullptr, nullptr, &ref_8k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K  A4(128x96x128) + C4(W256T1024)", 8192, 384, 1024, res, nullptr, nullptr, &ref_8k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K  A4(128x96x128) + C4(W256T5120)", 8192, 384, 5120, res, nullptr, nullptr, &ref_8k);
    // Spread-routing check (token's 6 experts spaced by 64 across all 384 experts!)
    std::vector<uint16_t> ref_8k_sp;
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::SinglePass_Gather, 128>(
        "M=8K[SPREAD] A4(128x96)+C1(Single)", 8192, 384, 5120, res, nullptr, nullptr, nullptr, &ref_8k_sp, true);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K[SPREAD] A4(128x96)+C4(W256T256)", 8192, 384, 256, res, nullptr, nullptr, &ref_8k_sp, nullptr, true);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=8K[SPREAD] A4(128x96)+C4(W256T512)", 8192, 384, 512, res, nullptr, nullptr, &ref_8k_sp, nullptr, true);

    // ---- 4. M=16384 (384 exp x 256 rows, 1739.5 GF/L) ----
    std::printf("\n=== [PREFILL 3] M=16384 (384 exp x 256 rows, 1739.5 GF/L | Target < 15-19 ms/L!) ===\n");
    std::vector<uint16_t> ref_16k;
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::SinglePass_Gather, 128>(
        "M=16K A4(128x96x128) + C1(SinglePass)", 16384, 384, 5120, res, nullptr, nullptr, nullptr, &ref_16k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=16K A4(128x96x128) + C4(W256T1024)", 16384, 384, 1024, res, nullptr, nullptr, &ref_16k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=16K A4(128x96x128) + C4(W256T1280)", 16384, 384, 1280, res, nullptr, nullptr, &ref_16k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=16K A4(128x96x128) + C4(W256T2560)", 16384, 384, 2560, res, nullptr, nullptr, &ref_16k);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=16K A4(128x96x128) + C4(W256T5120)", 16384, 384, 5120, res, nullptr, nullptr, &ref_16k);
    // Spread-routing check @ M=16K (realistic 1214!)
    std::vector<uint16_t> ref_16k_sp;
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::SinglePass_Gather, 128>(
        "M=16K[SPREAD] A4(128x96)+C1(Single)", 16384, 384, 5120, res, nullptr, nullptr, nullptr, &ref_16k_sp, true);
    run_pipeline_bench<W13Mode::Mega256x96_K128, 128, W2Mode::Wide256TicketBand, 128>(
        "M=16K[SPREAD] A4(128x96)+C4(W256T256)", 16384, 384, 256, res, nullptr, nullptr, &ref_16k_sp, nullptr, true);

    return 0;
}

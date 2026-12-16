// ============================================================================
// tests/bench_prefill_moe_p12.cu — Standalone Blackwell GB10 (sm_121a)
//   Prefill MoE W1/W3 & W2 Microbenchmark + 0-ULP Bit-Exact Verifier
//
// Benchmarks and verifies:
//   - rt_prefill_moe_w1w3_a4_opt_kernel<64/128>
//   - rt_prefill_moe_w2_c4_opt_kernel<64/128, true/false>
// against exact frozen baseline copies across:
//   - M = 1024, 4096, 8192 (E = 384, topk = 6, H = 5120, I_rank = 576)
//   - Uniform & Skewed Zipf (with hot experts + tail tiles + empty experts)
//   - Hybrid scales (mode 1 / mode 2 / raw) and unindexed raw scales
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ds41;

namespace ds41::runtime {
inline constexpr int kKvPageTokens = 64;

namespace {

// Exact device primitives matching src/ds41_tp4_runtime.cu:61-662
__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q;
    if (mag <= 0.25f) q = 0.0f;
    else if (mag < 0.75f) q = 0.5f;
    else if (mag <= 1.25f) q = 1.0f;
    else if (mag < 1.75f) q = 1.5f;
    else if (mag <= 2.5f) q = 2.0f;
    else if (mag < 3.5f) q = 3.0f;
    else if (mag <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return sign * q;
}

__device__ __forceinline__ uint64_t dev_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t dev_evict_last_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void dev_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    dev_cp_async_16b(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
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

__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void dev_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void dev_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void dev_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1(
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

__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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

// Include the live production header under test
#include "ds41_prefill_opt.cuh"

// ============================================================================
// Frozen Baseline Reference Copies (from Pass 7B / pre-Pass 12) for 0-ULP Check
// ============================================================================
template <int M_TILE>
__global__ __launch_bounds__(384, 1) void ref_prefill_moe_w1w3_a4_opt_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N
) {
    constexpr int N_TILE = 96;
    constexpr int K_STEP = 128;
    constexpr int M_WARPS = 4;
    constexpr int N_WARPS = 3;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB = 4;
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int nt = static_cast<int>(blockIdx.x);
    const int wt = static_cast<int>(blockIdx.y);
    if (wt >= *d_num_tiles) return;
    const int ei = tile_ei[wt];
    const int m_off = tile_moff[wt];
    const int p0 = expert_offs[ei];
    const int m_cnt = expert_offs[ei + 1] - p0;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int e = active_exp[ei];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id / N_WARPS;
    const int nw = warp_id - mw * N_WARPS;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 32;

    const int k_blks = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE;
    const int n_blks = N >> 5;
    const int col_base = nt * N_TILE;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    extern __shared__ uint8_t dyn_a4_ref[];
    uint4* smA_base  = reinterpret_cast<uint4*>(dyn_a4_ref);
    uint4* smB1_base = smA_base + 2 * M_TILE * 8;
    uint4* smB3_base = smB1_base + 2 * N_TILE * 4;
    uint8_t* smOut   = dyn_a4_ref;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB1[2][N_TILE];
    __shared__ __align__(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const int ln_load = tid >> 2;
    const int kb_load = tid & 3;
    const int sw_b_load = kb_load ^ ((ln_load >> 1) & 3);
    const uint4* w1_row_base = reinterpret_cast<const uint4*>(
        w1_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));
    const uint4* w3_row_base = reinterpret_cast<const uint4*>(
        w3_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));

    const bool has_more_m = (m_off + M_TILE < m_cnt);
    const bool warp_active = (wm < m_valid);
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    const uint8_t* sp_row = nullptr;
    uint8_t mode_row = 0u, base_row = 0u;
    uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
    const bool preload_m1 = (K == 5120);
    if (tid < 2 * N_TILE) {
        const bool is3 = (tid >= N_TILE);
        const int sc_row = col_base + (is3 ? (tid - N_TILE) : tid);
        const uint8_t* s_e = is3 ? s3_e : s1_e;
        const uint32_t* o_e = is3 ? o3_e : o1_e;
        if (o_e == nullptr) {
            sp_row = s_e + static_cast<size_t>(sc_row) * k_blks;
            mode_row = 255u;
        } else {
            sp_row = s_e + __ldg(o_e + sc_row);
            mode_row = __ldg(sp_row);
            if (mode_row == 1u) {
                base_row = __ldg(sp_row + 1);
                if (preload_m1) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) {
                        const uint8_t* p = sp_row + 2 + w * 4;
                        hyb_w[w] = static_cast<uint32_t>(__ldg(p + 0))
                                 | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                 | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                                 | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    }
                }
            } else if (mode_row == 2u) {
                base_row = __ldg(sp_row + 1);
            }
        }
    }

    auto read_4sc_fallback = [&](const uint8_t* sp, uint8_t mode, uint8_t base, int kb0) -> uint32_t {
        if (mode == 255u) {
            const uint8_t* p = sp + kb0;
            if (kb0 + 4 <= k_blks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                return __ldg(reinterpret_cast<const uint32_t*>(p));
            }
            uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 1u) {
            const uint32_t b = base;
            const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((bits >> 0) & 1u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((bits >> 1) & 1u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((bits >> 2) & 1u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((bits >> 3) & 1u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 2u) {
            const uint32_t b = base;
            const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((byte >> 0) & 3u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((byte >> 2) & 3u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((byte >> 4) & 3u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((byte >> 6) & 3u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const uint8_t* p = sp + 1 + kb0;
        uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    };

    if (tid < M_TILE) {
        const bool v = (tid < m_valid);
        sm_rids[tid] = v ? expert_rows[p0 + m_off + tid] : -1;
        sm_rw[tid]   = v ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
    }
    const int r_end = min(M_TILE, (m_valid + 15) & ~15);
    for (int u = tid + m_valid * 8; u < r_end * 8; u += 384) {
        const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
        smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int a_lim = m_valid * 8;
    auto issue_cp = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        uint4* smA_st = smA_base + stage * (M_TILE * 8);
        for (int u = tid; u < a_lim; u += 384) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            const int rid = sm_rids[mr];
            const uint4* src = reinterpret_cast<const uint4*>(
                x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
            dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, x_pol);
        }
        uint4* smB1_st = smB1_base + stage * (N_TILE * 4);
        uint4* smB3_st = smB3_base + stage * (N_TILE * 4);
        if (has_more_m) {
            dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, el);
            dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, el);
        } else if (ks_step & 1) {
            dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, ef);
            dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, ef);
        } else {
            dev_cp_async_16b(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load);
            dev_cp_async_16b(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load);
        }
        dev_cp_async_commit();
    };
    auto issue_sc = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        if (tid < 2 * N_TILE) {
            uint32_t pk;
            if (mode_row == 1u && preload_m1) {
                const uint32_t w_idx = static_cast<uint32_t>(ks_step) >> 3;
                const uint32_t shift = (static_cast<uint32_t>(ks_step) & 7u) * 4u;
                const uint32_t wv = (w_idx == 0u) ? hyb_w[0]
                                  : ((w_idx == 1u) ? hyb_w[1]
                                  : ((w_idx == 2u) ? hyb_w[2]
                                  : ((w_idx == 3u) ? hyb_w[3] : hyb_w[4])));
                const uint32_t bits = (wv >> shift) & 0x0Fu;
                const uint32_t b = base_row;
                pk = (b + ((bits >> 0) & 1u))
                   | ((b + ((bits >> 1) & 1u)) << 8)
                   | ((b + ((bits >> 2) & 1u)) << 16)
                   | ((b + ((bits >> 3) & 1u)) << 24);
            } else {
                pk = read_4sc_fallback(sp_row, mode_row, base_row, kb0);
            }
            if (tid < N_TILE) smSFB1[stage][tid] = pk;
            else              smSFB3[stage][tid - N_TILE] = pk;
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            const int rid = sm_rids[r];
            smSFA[stage][r] = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                : 0x7F7F7F7Fu;
        }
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

    auto compute_stage = [&](auto stage_tag) {
        if (!warp_active) return;
        constexpr int st = decltype(stage_tag)::value;
        const uint4* smA_c  = smA_base  + st * (M_TILE * 8);
        const uint4* smB1_c = smB1_base + st * (N_TILE * 4);
        const uint4* smB3_c = smB3_base + st * (N_TILE * 4);

        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[st][(t & 1) ? (r0 + 8) : r0];
        }
        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* p1_b = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                const uint8_t* p3_b = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                const uint32_t pk1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + t * 2))
                                   | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + 8 + t * 2)) << 16);
                const uint32_t pk3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + t * 2))
                                   | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + 8 + t * 2)) << 16);
                uint32_t b1_0, b1_1, b3_0, b3_1;
                dev_expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                dev_expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                const uint32_t sfb1_v = (smSFB1[st][col] >> (kb_in * 8)) & 0xFFu;
                const uint32_t sfb3_v = (smSFB3[st][col] >> (kb_in * 8)) & 0xFFu;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    dev_mma_m16n8k32_e4m3_e2m1(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_v[mi], sfb1_v);
                    dev_mma_m16n8k32_e4m3_e2m1(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_v[mi], sfb3_v);
                }
            }
        }
    };

    issue_cp(0, 0);
    issue_sc(0, 0);
    dev_cp_async_wait0();
    __syncthreads();
    for (int ks = 0; ks < k_steps; ks += 2) {
        if (ks + 1 < k_steps) issue_cp(1, ks + 1);
        compute_stage(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            issue_sc(1, ks + 1);
            dev_cp_async_wait0();
            __syncthreads();
            if (ks + 2 < k_steps) issue_cp(0, ks + 2);
            compute_stage(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                issue_sc(0, ks + 2);
                dev_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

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
            h[ni * 2 + 0] = exact1214_swiglu_rw(ga0, ua0, rw);
            h[ni * 2 + 1] = exact1214_swiglu_rw(ga1, ua1, rw);
            amax = fmaxf(amax, fabsf(h[ni * 2 + 0]));
            amax = fmaxf(amax, fabsf(h[ni * 2 + 1]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s_u8);
        if (r < m_valid) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wn + ni * 8 + t * 2;
                const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 0], inv_s)))))
                                  | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 1], inv_s))))) << 8);
                *reinterpret_cast<uint16_t*>(&smOut[r * N_TILE + col]) = pk;
            }
            if (t == 0) {
                const size_t pid = static_cast<size_t>(p0 + m_off + r);
                dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw, s_u8, ef);
            }
        }
    };

    if (warp_active) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            epilogue_row(wm + mi * 16 + g, mi, false);
            epilogue_row(wm + mi * 16 + g + 8, mi, true);
        }
    }
    __syncthreads();

    const int total_out_u4 = m_valid * 6;
    for (int u = tid; u < total_out_u4; u += 384) {
        const int mr = u / 6;
        const int c16 = u - mr * 6;
        const size_t pid = static_cast<size_t>(p0 + m_off + mr);
        uint4 v = reinterpret_cast<const uint4*>(smOut + mr * N_TILE)[c16];
        dev_st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base) + c16, v, ef);
    }
}

template <int M_TILE, bool INPLACE_DST>
__global__ __launch_bounds__(512, 1) void ref_prefill_moe_w2_c4_opt_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false
) {
    constexpr int N_TILE = 256;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB = 8;
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles = *d_num_tiles;
    const int N_BAND = nt256_per_band * N_TILE;
    const int total_tiles = n_tiles * nt256_per_band;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_k128_ref[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_k128_ref);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_k128_ref);
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int wt = tile_id / nt256_per_band;
        const int nt_loc = tile_id - wt * nt256_per_band;
        const int nt = nt256_start + nt_loc;

        const int ei = tile_ei[wt];
        const int m_off = tile_moff[wt];
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int m_cnt = expert_offs[ei + 1] - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const int col_global = nt * N_TILE;
        const int col_band = nt_loc * N_TILE;

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
            sm_slot[tid] = __ldg(pair_slot + p0 + m_off + tid);
        }
        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint8_t* w2_e = w2_ptrs[e];
        const uint8_t* s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        const uint8_t* sp2_row = nullptr;
        uint8_t mode2_row = 0u, base2_row = 0u;
        uint32_t s2_bits_lo = 0u, s2_bits_hi = 0u;
        if (tid < N_TILE) {
            const int sc_col = col_global + tid;
            if (o2_e == nullptr) {
                sp2_row = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
                if (mode2_row == 1u) {
                    base2_row = __ldg(sp2_row + 1);
                    s2_bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                               | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                               | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                } else if (mode2_row == 2u) {
                    base2_row = __ldg(sp2_row + 1);
                    s2_bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                               | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                               | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16)
                               | (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                    s2_bits_hi = static_cast<uint32_t>(__ldg(sp2_row + 6));
                }
            }
        }

        auto issue_stage = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = (ks_step < 4);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);

            const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += 512) {
                const int mr = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7) : (u & 3);
                const int sw = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, ef);
            }
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            #pragma unroll 1
            for (int u = tid; u < b_tot; u += 512) {
                const int ln = is_full ? (u >> 2) : (u >> 1);
                const int c16 = is_full ? (u & 3) : (u & 1);
                const int sw = c16 ^ ((ln >> 1) & 3);
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
            }
            dev_cp_async_commit();

            if (tid < N_TILE) {
                uint32_t packed_sf = 0x7F7F7F7Fu;
                if (mode2_row == 1u) {
                    const uint32_t b = base2_row;
                    const uint32_t bits = (s2_bits_lo >> kb0) & 0x0Fu;
                    uint32_t s0 = b + ((bits >> 0) & 1u);
                    uint32_t s1 = b + ((bits >> 1) & 1u);
                    uint32_t s2 = is_full ? (b + ((bits >> 2) & 1u)) : 127u;
                    uint32_t s3 = is_full ? (b + ((bits >> 3) & 1u)) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else if (mode2_row == 2u) {
                    const uint32_t b = base2_row;
                    const uint32_t bv = is_full ? ((s2_bits_lo >> (ks_step * 8)) & 0xFFu) : s2_bits_hi;
                    uint32_t s0 = b + ((bv >> 0) & 3u);
                    uint32_t s1 = b + ((bv >> 2) & 3u);
                    uint32_t s2 = is_full ? (b + ((bv >> 4) & 3u)) : 127u;
                    uint32_t s3 = is_full ? (b + ((bv >> 6) & 3u)) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else {
                    const uint8_t* p = (mode2_row == 255u) ? (sp2_row + kb0) : (sp2_row + 1 + kb0);
                    uint32_t s0 = __ldg(p + 0);
                    uint32_t s1 = __ldg(p + 1);
                    uint32_t s2 = is_full ? __ldg(p + 2) : 127u;
                    uint32_t s3 = is_full ? __ldg(p + 3) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
                smSFB[stage][tid] = packed_sf;
            } else if (tid >= 256 && tid < 256 + M_TILE) {
                const int r = tid - 256;
                if (r < m_valid) {
                    const uint8_t* p = act_scale + static_cast<size_t>(p0 + m_off + r) * K_BLKS + kb0;
                    uint32_t s0 = __ldg(p + 0);
                    uint32_t s1 = __ldg(p + 1);
                    uint32_t s2 = is_full ? __ldg(p + 2) : 127u;
                    uint32_t s3 = is_full ? __ldg(p + 3) : 127u;
                    smSFA[stage][r] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else {
                    smSFA[stage][r] = 0x7F7F7F7Fu;
                }
            }
        };

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const bool warp_active = (wm < m_valid);
        int cur = 0;
        issue_stage(0, 0);
        dev_cp_async_wait0();
        __syncthreads();

        #pragma unroll 1
        for (int ks_step = 0; ks_step < 5; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < 5) issue_stage(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);
                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0 + 8) : r0];
                }
                const int nkb = (ks_step < 4) ? 4 : 2;
                for (int kb_in = 0; kb_in < nkb; ++kb_in) {
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int ar = wm + mi * 16 + a_lane_r;
                        const int ac = kb_in * 2 + a_lane_c;
                        dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 1) & 3);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                        const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                          | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                        uint32_t b0, b1;
                        dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const uint32_t sfb_v = (smSFB[cur][col] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            dev_mma_m16n8k32_e4m3_e2m1(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                        }
                    }
                }
            }
            if (ks_step + 1 < 5) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        constexpr int MW_ROWS = M_SUB * 16;
        constexpr int CHUNK_ROWS = (M_TILE >= 128) ? 64 : 32;
        constexpr int MW_PER_CHUNK = 2;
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
                        const int c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            const int c4_sw = c4 ^ (lr0 & 7);
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + c4_sw * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            const int c4_sw = c4 ^ (lr1 & 7);
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + c4_sw * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            bool need_fence = false;
            #pragma unroll
            for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                const int lr = warp_id + r_step * 16;
                if (lr >= chunk_valid) break;
                const int tok = sm_tok[r_base + lr];
                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;

                const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                float4 v0 = row_f4[lane ^ (lr & 7)];
                float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];

                if (lane == 0) {
                    while (dev_ld_acquire_gpu_u32(tptr) != slot) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(256u);
#endif
                    }
                }
                __syncwarp();

                float4* f32_base = INPLACE_DST
                    ? reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base))
                    : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band);

                if (slot == 0u) {
                    need_fence = true;
                    if (shared_in_band) {
                        const float4 s0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                        const float4 s1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                        v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                        v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                        v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                        v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                    } else if (shared_out != nullptr) {
                        const float4* sh_base = reinterpret_cast<const float4*>(
                            shared_out + static_cast<size_t>(tok) * N + col_global);
                        const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane, ef);
                        const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                        v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                        v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                        v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                        v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                    }
                    dev_st_f4_cg_pol(f32_base + lane,      v0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, v1, el);
                } else if (slot < 5u) {
                    need_fence = true;
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    dev_st_f4_cg_pol(f32_base + lane,      a0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, a1, el);
                } else {
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      ef);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, ef);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    float4* dst = INPLACE_DST
                        ? f32_base
                        : reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                    dev_st_f4_cg_pol(dst + lane,      a0, ef);
                    dev_st_f4_cg_pol(dst + lane + 32, a1, ef);
                    if (lane == 0) *tptr = 0u;
                }
            }

            if (need_fence) {
                __threadfence();
                __syncwarp();
                if (lane == 0) {
                    #pragma unroll
                    for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                        const int lr = warp_id + r_step * 16;
                        if (lr >= chunk_valid) break;
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        if (slot < 5u) {
                            uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * nt256_per_band + nt_loc;
                            dev_st_release_gpu_u32(tptr, slot + 1u);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Dummy comm-like tiny kernel to test co-scheduling headroom alongside W2
__global__ void dummy_comm_probe_kernel(uint32_t* out, int iters) {
    uint32_t acc = threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        acc = acc * 1664525u + 1013904223u;
    }
    if (threadIdx.x == 0) *out = acc;
}

} // namespace
} // namespace ds41::runtime

using namespace ds41::runtime;

#define CUDA_CHECK(call) do {                                           \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                cudaGetErrorString(_e));                                \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

struct HybridScalePack {
    std::vector<uint8_t> blob;
    std::vector<uint32_t> offs;
};

static HybridScalePack build_hybrid_scales(int rows, int k_blks, std::mt19937& rng) {
    HybridScalePack pack;
    pack.offs.resize(rows);
    std::uniform_int_distribution<int> mode_dist(0, 99);
    std::uniform_int_distribution<int> base_dist(122, 129);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < rows; ++r) {
        pack.offs[r] = static_cast<uint32_t>(pack.blob.size());
        int m_roll = mode_dist(rng);
        if (m_roll < 75) {
            // Mode 1: 1-bit delta from base
            pack.blob.push_back(1u);
            pack.blob.push_back(static_cast<uint8_t>(base_dist(rng)));
            int nbytes = (k_blks + 7) / 8;
            for (int b = 0; b < nbytes; ++b) pack.blob.push_back(static_cast<uint8_t>(byte_dist(rng)));
        } else if (m_roll < 93) {
            // Mode 2: 2-bit delta from base
            pack.blob.push_back(2u);
            pack.blob.push_back(static_cast<uint8_t>(base_dist(rng)));
            int nbytes = (k_blks + 3) / 4;
            for (int b = 0; b < nbytes; ++b) pack.blob.push_back(static_cast<uint8_t>(byte_dist(rng)));
        } else {
            // Mode 0: raw UE8M0
            pack.blob.push_back(0u);
            for (int kb = 0; kb < k_blks; ++kb) pack.blob.push_back(static_cast<uint8_t>(base_dist(rng) + (byte_dist(rng) & 3)));
        }
    }
    return pack;
}

struct RoutingCase {
    int M;
    int m_tile;
    const char* name;
    int num_active;
    int num_tiles;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<uint8_t> pair_slot;
    std::vector<int32_t> tile_ei;
    std::vector<int32_t> tile_moff;
};

static RoutingCase build_routing(int M, int m_tile, bool zipf, const char* name, uint32_t seed) {
    constexpr int E = kNumRoutedExperts;
    constexpr int TOPK = kTopK;
    std::mt19937 rng(seed);

    std::vector<double> weights(E);
    if (zipf) {
        // Realistic Zipf + some empty experts (last 16 experts empty for M=1024, or natural Zipf)
        for (int e = 0; e < E; ++e) {
            weights[e] = 1.0 / std::pow(static_cast<double>(e + 2), 1.05);
        }
        // Shuffle expert ranks so hot experts are spread across expert IDs
        std::shuffle(weights.begin(), weights.end(), rng);
        // Zero out a few experts explicitly to exercise empty-expert CSR handling
        weights[7] = 0.0; weights[113] = 0.0; weights[383] = 0.0;
    } else {
        std::fill(weights.begin(), weights.end(), 1.0);
    }

    std::discrete_distribution<int> exp_dist(weights.begin(), weights.end());
    std::uniform_real_distribution<float> rw_dist(0.05f, 0.45f);

    std::vector<std::vector<std::pair<int, int>>> exp_pairs(E);
    std::vector<std::vector<float>> exp_rws(E);
    for (int tok = 0; tok < M; ++tok) {
        int chosen[TOPK];
        int n_ch = 0;
        while (n_ch < TOPK) {
            int e = exp_dist(rng);
            bool dup = false;
            for (int j = 0; j < n_ch; ++j) if (chosen[j] == e) { dup = true; break; }
            if (!dup) chosen[n_ch++] = e;
        }
        std::sort(chosen, chosen + TOPK); // Matches rt_router_topk6_canonical_kernel (ascending expert IDs!)
        for (int s = 0; s < TOPK; ++s) {
            exp_pairs[chosen[s]].push_back({tok, s});
            exp_rws[chosen[s]].push_back(rw_dist(rng));
        }
    }

    RoutingCase rc;
    rc.M = M;
    rc.m_tile = m_tile;
    rc.name = name;
    rc.expert_offs.resize(E + 1, 0);
    rc.active_exp.resize(E, 0);

    int n_act = 0, off = 0;
    for (int e = 0; e < E; ++e) {
        int c = static_cast<int>(exp_pairs[e].size());
        if (c > 0) {
            rc.active_exp[n_act] = e;
            for (int i = 0; i < c; ++i) {
                rc.expert_rows.push_back(exp_pairs[e][i].first);
                rc.pair_slot.push_back(static_cast<uint8_t>(exp_pairs[e][i].second));
                rc.pair_rw.push_back(exp_rws[e][i]);
            }
            off += c;
            ++n_act;
            rc.expert_offs[n_act] = off;
        }
    }
    for (int ei = n_act; ei < E; ++ei) rc.expert_offs[ei + 1] = off;
    rc.num_active = n_act;

    for (int ei = 0; ei < n_act; ++ei) {
        int cnt = rc.expert_offs[ei + 1] - rc.expert_offs[ei];
        for (int mo = 0; mo < cnt; mo += m_tile) {
            rc.tile_ei.push_back(ei);
            rc.tile_moff.push_back(mo);
        }
    }
    rc.num_tiles = static_cast<int>(rc.tile_ei.size());
    return rc;
}

template <typename KernelT>
static void print_kernel_attrs(const char* label, KernelT kern, int threads, int dyn_smem) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(kern)));
    int max_blks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, reinterpret_cast<const void*>(kern), threads, dyn_smem));
    int regs_per_cta = threads * attr.numRegs;
    int free_regs = 65536 - regs_per_cta * max_blks;
    printf("  %-38s | regs=%3d (%5d/CTA, free=%5d) | lmem=%4zu B | smem=%5zu+%5d B | maxCTA/SM=%d\n",
           label, attr.numRegs, regs_per_cta, free_regs,
           attr.localSizeBytes, attr.sharedSizeBytes, dyn_smem, max_blks);
}

int main() {
    constexpr int E = kNumRoutedExperts; // 384
    constexpr int H = kHiddenSize;       // 5120
    constexpr int I_rank = kMoeInterPerRank; // 576
    constexpr int TOPK = kTopK;          // 6
    constexpr int MAX_M = 16384;
    constexpr int MAX_PAIRS = MAX_M * TOPK;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    printf("Device: %s (sm_%d%d), SMs=%d, L2=%d MB, maxSmem/SM=%zu B\n",
           prop.name, prop.major, prop.minor, sm_count,
           prop.l2CacheSize / (1024 * 1024), prop.sharedMemPerMultiprocessor);

    // Set dynamic shared memory attributes identically to src/ds41_tp4_runtime.cu:16979-16984
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<64>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<64, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<64, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w1w3_a4_opt_kernel<64>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w1w3_a4_opt_kernel<128>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w2_c4_opt_kernel<64, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w2_c4_opt_kernel<128, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w2_c4_opt_kernel<64, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(ref_prefill_moe_w2_c4_opt_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    printf("\n=== Kernel Resource Footprint ===\n");
    print_kernel_attrs("ref_w1w3<64>",   ref_prefill_moe_w1w3_a4_opt_kernel<64>, 384, 40960);
    print_kernel_attrs("opt_w1w3<64>",   rt_prefill_moe_w1w3_a4_opt_kernel<64>,  384, 40960);
    print_kernel_attrs("ref_w1w3<128>",  ref_prefill_moe_w1w3_a4_opt_kernel<128>, 384, 57344);
    print_kernel_attrs("opt_w1w3<128>",  rt_prefill_moe_w1w3_a4_opt_kernel<128>,  384, 57344);
    print_kernel_attrs("ref_w2<64,T>",   ref_prefill_moe_w2_c4_opt_kernel<64, true>, 512, 49152);
    print_kernel_attrs("opt_w2<64,T>",   rt_prefill_moe_w2_c4_opt_kernel<64, true>,  512, 49152);
    print_kernel_attrs("ref_w2<128,T>",  ref_prefill_moe_w2_c4_opt_kernel<128, true>, 512, 65536);
    print_kernel_attrs("opt_w2<128,T>",  rt_prefill_moe_w2_c4_opt_kernel<128, true>,  512, 65536);
    print_kernel_attrs("opt_w2<128,F>",  rt_prefill_moe_w2_c4_opt_kernel<128, false>, 512, 65536);

    // Allocate real-scale weights (384 experts)
    const size_t w13_exp_bytes = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_exp_bytes  = static_cast<size_t>(H) * (I_rank / 2);
    const size_t total_w1_bytes = static_cast<size_t>(E) * w13_exp_bytes;
    const size_t total_w2_bytes = static_cast<size_t>(E) * w2_exp_bytes;

    uint8_t *d_w1_slab = nullptr, *d_w3_slab = nullptr, *d_w2_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w1_slab, total_w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3_slab, total_w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_slab, total_w2_bytes));

    // Fill weights with realistic deterministic pseudo-random bytes (copy 4 MB pattern across slabs)
    std::mt19937 rng(42);
    std::vector<uint8_t> pattern(4 * 1024 * 1024);
    for (auto& b : pattern) b = static_cast<uint8_t>(rng() & 0xFFu);
    auto fill_slab = [&](uint8_t* dst, size_t bytes, uint8_t xor_mask) {
        std::vector<uint8_t> tmp(pattern.size());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = pattern[i] ^ xor_mask;
        for (size_t off = 0; off < bytes; off += tmp.size()) {
            size_t chunk = std::min(tmp.size(), bytes - off);
            CUDA_CHECK(cudaMemcpy(dst + off, tmp.data(), chunk, cudaMemcpyHostToDevice));
        }
    };
    fill_slab(d_w1_slab, total_w1_bytes, 0x00u);
    fill_slab(d_w3_slab, total_w1_bytes, 0x5Au);
    fill_slab(d_w2_slab, total_w2_bytes, 0xA5u);

    // Build hybrid scales for all 384 experts
    std::vector<uint8_t> h_s1_all, h_s3_all, h_s2_all;
    std::vector<uint32_t> h_o1_all, h_o3_all, h_o2_all;
    std::vector<size_t> s1_base(E), s3_base(E), s2_base(E);
    for (int e = 0; e < E; ++e) {
        auto p1 = build_hybrid_scales(I_rank, H / 32, rng);
        auto p3 = build_hybrid_scales(I_rank, H / 32, rng);
        auto p2 = build_hybrid_scales(H, I_rank / 32, rng);
        s1_base[e] = h_s1_all.size();
        h_s1_all.insert(h_s1_all.end(), p1.blob.begin(), p1.blob.end());
        h_o1_all.insert(h_o1_all.end(), p1.offs.begin(), p1.offs.end());
        s3_base[e] = h_s3_all.size();
        h_s3_all.insert(h_s3_all.end(), p3.blob.begin(), p3.blob.end());
        h_o3_all.insert(h_o3_all.end(), p3.offs.begin(), p3.offs.end());
        s2_base[e] = h_s2_all.size();
        h_s2_all.insert(h_s2_all.end(), p2.blob.begin(), p2.blob.end());
        h_o2_all.insert(h_o2_all.end(), p2.offs.begin(), p2.offs.end());
    }

    uint8_t *d_s1_slab = nullptr, *d_s3_slab = nullptr, *d_s2_slab = nullptr;
    uint32_t *d_o1_slab = nullptr, *d_o3_slab = nullptr, *d_o2_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s1_slab, h_s1_all.size()));
    CUDA_CHECK(cudaMalloc(&d_s3_slab, h_s3_all.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_slab, h_s2_all.size()));
    CUDA_CHECK(cudaMalloc(&d_o1_slab, h_o1_all.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_o3_slab, h_o3_all.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_o2_slab, h_o2_all.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_s1_slab, h_s1_all.data(), h_s1_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3_slab, h_s3_all.data(), h_s3_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_slab, h_s2_all.data(), h_s2_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_o1_slab, h_o1_all.data(), h_o1_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_o3_slab, h_o3_all.data(), h_o3_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_o2_slab, h_o2_all.data(), h_o2_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E), h_w3_ptrs(E), h_w2_ptrs(E);
    std::vector<const uint8_t*> h_s1_ptrs(E), h_s3_ptrs(E), h_s2_ptrs(E);
    std::vector<const uint32_t*> h_o1_ptrs(E), h_o3_ptrs(E), h_o2_ptrs(E);
    for (int e = 0; e < E; ++e) {
        h_w1_ptrs[e] = d_w1_slab + static_cast<size_t>(e) * w13_exp_bytes;
        h_w3_ptrs[e] = d_w3_slab + static_cast<size_t>(e) * w13_exp_bytes;
        h_w2_ptrs[e] = d_w2_slab + static_cast<size_t>(e) * w2_exp_bytes;
        h_s1_ptrs[e] = d_s1_slab + s1_base[e];
        h_s3_ptrs[e] = d_s3_slab + s3_base[e];
        h_s2_ptrs[e] = d_s2_slab + s2_base[e];
        h_o1_ptrs[e] = d_o1_slab + static_cast<size_t>(e) * I_rank;
        h_o3_ptrs[e] = d_o3_slab + static_cast<size_t>(e) * I_rank;
        h_o2_ptrs[e] = d_o2_slab + static_cast<size_t>(e) * H;
    }

    const uint8_t **d_w1_ptrs, **d_w3_ptrs, **d_w2_ptrs, **d_s1_ptrs, **d_s3_ptrs, **d_s2_ptrs;
    const uint32_t **d_o1_ptrs, **d_o3_ptrs, **d_o2_ptrs;
    auto upload_ptrs = [](auto& d_ptr, const auto& h_vec) {
        CUDA_CHECK(cudaMalloc(&d_ptr, h_vec.size() * sizeof(h_vec[0])));
        CUDA_CHECK(cudaMemcpy(d_ptr, h_vec.data(), h_vec.size() * sizeof(h_vec[0]), cudaMemcpyHostToDevice));
    };
    upload_ptrs(d_w1_ptrs, h_w1_ptrs); upload_ptrs(d_w3_ptrs, h_w3_ptrs); upload_ptrs(d_w2_ptrs, h_w2_ptrs);
    upload_ptrs(d_s1_ptrs, h_s1_ptrs); upload_ptrs(d_s3_ptrs, h_s3_ptrs); upload_ptrs(d_s2_ptrs, h_s2_ptrs);
    upload_ptrs(d_o1_ptrs, h_o1_ptrs); upload_ptrs(d_o3_ptrs, h_o3_ptrs); upload_ptrs(d_o2_ptrs, h_o2_ptrs);

    // Activations + outputs + scratch
    uint8_t *d_x_fp8, *d_x_sc;
    uint8_t *d_act_fp8_ref, *d_act_sc_ref, *d_act_fp8_opt, *d_act_sc_opt;
    float *d_out_ref, *d_out_opt, *d_shared_init, *d_out_band;
    uint32_t *d_ticket, *d_work_ctr;
    uint8_t *d_l2_flush;
    CUDA_CHECK(cudaMalloc(&d_x_fp8, static_cast<size_t>(MAX_M) * H));
    CUDA_CHECK(cudaMalloc(&d_x_sc, static_cast<size_t>(MAX_M) * (H / 32)));
    CUDA_CHECK(cudaMalloc(&d_act_fp8_ref, static_cast<size_t>(MAX_PAIRS) * I_rank));
    CUDA_CHECK(cudaMalloc(&d_act_sc_ref, static_cast<size_t>(MAX_PAIRS) * (I_rank / 32)));
    CUDA_CHECK(cudaMalloc(&d_act_fp8_opt, static_cast<size_t>(MAX_PAIRS) * I_rank));
    CUDA_CHECK(cudaMalloc(&d_act_sc_opt, static_cast<size_t>(MAX_PAIRS) * (I_rank / 32)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_opt, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shared_init, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_band, static_cast<size_t>(MAX_M) * 1280 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ticket, static_cast<size_t>(MAX_M) * 20 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_l2_flush, 64ULL * 1024ULL * 1024ULL));

    // Populate realistic FP8 E4M3 activations (avoid NaN 0x7F/0xFF) & UE8M0 scales (120..130)
    {
        std::vector<uint8_t> h_xfp8(static_cast<size_t>(MAX_M) * H);
        std::vector<uint8_t> h_xsc(static_cast<size_t>(MAX_M) * (H / 32));
        for (size_t i = 0; i < h_xfp8.size(); ++i) {
            uint8_t b = static_cast<uint8_t>(rng() & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; // avoid E4M3 NaN
            h_xfp8[i] = b;
        }
        for (size_t i = 0; i < h_xsc.size(); ++i) {
            h_xsc[i] = static_cast<uint8_t>(122 + (rng() % 8));
        }
        std::vector<float> h_sh(static_cast<size_t>(MAX_M) * H);
        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = fdist(rng);
        CUDA_CHECK(cudaMemcpy(d_x_fp8, h_xfp8.data(), h_xfp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_sc, h_xsc.data(), h_xsc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_shared_init, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    int32_t *d_active_exp, *d_expert_offs, *d_expert_rows, *d_tile_ei, *d_tile_moff, *d_num_tiles;
    float *d_pair_rw;
    uint8_t *d_pair_slot;
    CUDA_CHECK(cudaMalloc(&d_active_exp, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_expert_offs, (E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_expert_rows, MAX_PAIRS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pair_rw, MAX_PAIRS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pair_slot, MAX_PAIRS * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_ei, 4096 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_moff, 4096 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(int32_t)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    struct CaseSpec { int M; int m_tile; bool zipf; const char* label; };
    CaseSpec cases[] = {
        {1024,  64, true,  "M=1024 Zipf (MT=64)"},
        {1024, 128, true,  "M=1024 Zipf (MT=128)"},
        {1024, 128, false, "M=1024 Unif (MT=128)"},
        {4096, 128, true,  "M=4096 Zipf (MT=128)"},
        {4096, 128, false, "M=4096 Unif (MT=128)"},
        {8192, 128, true,  "M=8192 Zipf (MT=128)"},
        {8192, 128, false, "M=8192 Unif (MT=128)"},
        {16384, 128, true, "M=16384 Zipf (MT=128)"},
        {16384, 128, false,"M=16384 Unif (MT=128)"},
    };

    printf("\n=== Benchmark & 0-ULP Bit-Exact Verification (H=5120, I_rank=576, E=384, topk=6) ===\n");
    printf("%-22s | %-5s | %8s %8s %6s %7s | %8s %8s %6s %7s | %s\n",
           "Case", "Tiles",
           "W13_ref", "W13_opt", "Spdup", "TF_opt",
           "W2_ref", "W2_opt", "Spdup", "TF_opt",
           "BitExact");
    printf("-----------------------------------------------------------------------------------------------------------------------\n");

    std::vector<uint8_t> h_fp8_a, h_fp8_b, h_sc_a, h_sc_b;
    std::vector<uint32_t> h_f32_a, h_f32_b;
    bool all_exact = true;

    for (const auto& cs : cases) {
        auto rc = build_routing(cs.M, cs.m_tile, cs.zipf, cs.label, 1000u + cs.M + (cs.zipf ? 1u : 0u));
        const int pairs = cs.M * TOPK;
        CUDA_CHECK(cudaMemcpy(d_active_exp, rc.active_exp.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_offs, rc.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_rows, rc.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_rw, rc.pair_rw.data(), pairs * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_slot, rc.pair_slot.data(), pairs * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_ei, rc.tile_ei.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_moff, rc.tile_moff.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_tiles, &rc.num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));

        const int max_tiles = std::min(2048, (pairs + cs.m_tile - 1) / cs.m_tile + E);

        auto run_w13 = [&](bool use_opt, uint8_t* dst_fp8, uint8_t* dst_sc) {
            if (cs.m_tile == 64) {
                if (use_opt) {
                    rt_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(I_rank / 96, max_tiles), 384, 40960, stream>>>(
                        d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                        dst_fp8, dst_sc, H, I_rank);
                } else {
                    ref_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(I_rank / 96, max_tiles), 384, 40960, stream>>>(
                        d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                        dst_fp8, dst_sc, H, I_rank);
                }
            } else {
                if (use_opt) {
                    rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream>>>(
                        d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                        dst_fp8, dst_sc, H, I_rank);
                } else {
                    ref_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream>>>(
                        d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                        dst_fp8, dst_sc, H, I_rank);
                }
            }
        };

        auto run_w2_all_bands = [&](bool use_opt, const uint8_t* src_fp8, const uint8_t* src_sc, float* dst_f32) {
            // Exact production 4-band SP layout from src/ds41_tp4_runtime.cu:18486-18508
            CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 20 * sizeof(uint32_t), stream));
            int ctr_idx = 0;
            constexpr int band_cols = 1280; // 5 * 256
            auto launch_band = [&](int nt0, int cur_nt, float* d_band_f32, int b_col_base) {
                if (cs.m_tile == 64) {
                    if (use_opt) {
                        rt_prefill_moe_w2_c4_opt_kernel<64, true><<<sm_count, 512, 49152, stream>>>(
                            src_fp8, src_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                            nullptr, d_out_band, d_ticket, d_band_f32, d_work_ctr + (ctr_idx++),
                            H, nt0, cur_nt, band_cols, b_col_base, true);
                    } else {
                        ref_prefill_moe_w2_c4_opt_kernel<64, true><<<sm_count, 512, 49152, stream>>>(
                            src_fp8, src_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                            nullptr, d_out_band, d_ticket, d_band_f32, d_work_ctr + (ctr_idx++),
                            H, nt0, cur_nt, band_cols, b_col_base, true);
                    }
                } else {
                    if (use_opt) {
                        rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                            src_fp8, src_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                            nullptr, d_out_band, d_ticket, d_band_f32, d_work_ctr + (ctr_idx++),
                            H, nt0, cur_nt, band_cols, b_col_base, true);
                    } else {
                        ref_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                            src_fp8, src_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                            nullptr, d_out_band, d_ticket, d_band_f32, d_work_ctr + (ctr_idx++),
                            H, nt0, cur_nt, band_cols, b_col_base, true);
                    }
                }
            };
            for (int b = 0; b < 4; ++b) {
                float* d_band_f32 = dst_f32 + static_cast<size_t>(b) * static_cast<size_t>(cs.M) * band_cols;
                const int nt_begin = b * 5;
                if (cs.M <= 4096) {
                    launch_band(nt_begin, 5, d_band_f32, b * band_cols);
                } else {
                    // Matches src/ds41_tp4_runtime.cu:18500-18503 (3+2 in-place bands for M > 4096)
                    launch_band(nt_begin,     3, d_band_f32, b * band_cols);
                    launch_band(nt_begin + 3, 2, d_band_f32, b * band_cols);
                }
            }
        };

        // 1. Correctness check (0-ULP bit-exact!)
        CUDA_CHECK(cudaMemsetAsync(d_act_fp8_ref, 0, static_cast<size_t>(pairs) * I_rank, stream));
        CUDA_CHECK(cudaMemsetAsync(d_act_sc_ref,  0, static_cast<size_t>(pairs) * (I_rank / 32), stream));
        CUDA_CHECK(cudaMemsetAsync(d_act_fp8_opt, 0, static_cast<size_t>(pairs) * I_rank, stream));
        CUDA_CHECK(cudaMemsetAsync(d_act_sc_opt,  0, static_cast<size_t>(pairs) * (I_rank / 32), stream));
        run_w13(false, d_act_fp8_ref, d_act_sc_ref);
        run_w13(true,  d_act_fp8_opt, d_act_sc_opt);

        CUDA_CHECK(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(cs.M) * 20 * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_ref, d_shared_init, static_cast<size_t>(cs.M) * H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        run_w2_all_bands(false, d_act_fp8_ref, d_act_sc_ref, d_out_ref);

        CUDA_CHECK(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(cs.M) * 20 * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_opt, d_shared_init, static_cast<size_t>(cs.M) * H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        run_w2_all_bands(true, d_act_fp8_opt, d_act_sc_opt, d_out_opt);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        h_fp8_a.resize(static_cast<size_t>(pairs) * I_rank);
        h_fp8_b.resize(h_fp8_a.size());
        h_sc_a.resize(static_cast<size_t>(pairs) * (I_rank / 32));
        h_sc_b.resize(h_sc_a.size());
        h_f32_a.resize(static_cast<size_t>(cs.M) * H);
        h_f32_b.resize(h_f32_a.size());
        CUDA_CHECK(cudaMemcpy(h_fp8_a.data(), d_act_fp8_ref, h_fp8_a.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_fp8_b.data(), d_act_fp8_opt, h_fp8_b.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc_a.data(),  d_act_sc_ref,  h_sc_a.size(),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc_b.data(),  d_act_sc_opt,  h_sc_b.size(),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_f32_a.data(), d_out_ref, h_f32_a.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_f32_b.data(), d_out_opt, h_f32_b.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        size_t w13_fp8_diff = 0, w13_sc_diff = 0, w2_f32_diff = 0;
        for (size_t i = 0; i < h_fp8_a.size(); ++i) if (h_fp8_a[i] != h_fp8_b[i]) ++w13_fp8_diff;
        for (size_t i = 0; i < h_sc_a.size(); ++i)  if (h_sc_a[i] != h_sc_b[i]) ++w13_sc_diff;
        for (size_t i = 0; i < h_f32_a.size(); ++i) if (h_f32_a[i] != h_f32_b[i]) ++w2_f32_diff;
        bool exact = (w13_fp8_diff == 0 && w13_sc_diff == 0 && w2_f32_diff == 0);
        if (!exact) all_exact = false;

        // 2. Timing (warmup 2, measure median of 5 with L2 flush before each run)
        auto bench = [&](auto&& fn) -> float {
            for (int w = 0; w < 2; ++w) { fn(); }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> times;
            for (int it = 0; it < 5; ++it) {
                CUDA_CHECK(cudaMemsetAsync(d_l2_flush, it, 64ULL * 1024ULL * 1024ULL, stream));
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                fn();
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        float w13_ref_ms = bench([&]() { run_w13(false, d_act_fp8_ref, d_act_sc_ref); });
        float w13_opt_ms = bench([&]() { run_w13(true,  d_act_fp8_opt, d_act_sc_opt); });
        float w2_ref_ms  = bench([&]() { run_w2_all_bands(false, d_act_fp8_ref, d_act_sc_ref, d_out_ref); });
        float w2_opt_ms  = bench([&]() { run_w2_all_bands(true,  d_act_fp8_opt, d_act_sc_opt, d_out_opt); });

        double w13_flops = 4.0 * static_cast<double>(pairs) * I_rank * H;
        double w2_flops  = 2.0 * static_cast<double>(pairs) * H * I_rank;
        double w13_tf = w13_flops / (w13_opt_ms * 1e9);
        double w2_tf  = w2_flops  / (w2_opt_ms * 1e9);

        printf("%-22s | %5d | %6.3fms %6.3fms %5.2fx %6.1fT | %6.3fms %6.3fms %5.2fx %6.1fT | %s",
               cs.label, rc.num_tiles,
               w13_ref_ms, w13_opt_ms, w13_ref_ms / w13_opt_ms, w13_tf,
               w2_ref_ms, w2_opt_ms, w2_ref_ms / w2_opt_ms, w2_tf,
               exact ? "0-ULP OK" : "MISMATCH");
        if (!exact) printf(" (fp8=%zu sc=%zu f32=%zu)", w13_fp8_diff, w13_sc_diff, w2_f32_diff);
        printf("\n");
        fflush(stdout);
    }

    // Also test W2 with INPLACE_DST=false and raw unindexed scales (s_offs=nullptr) for correctness
    {
        auto rc = build_routing(1024, 128, true, "raw+non-inplace", 7777u);
        const int pairs = rc.M * TOPK;
        CUDA_CHECK(cudaMemcpy(d_active_exp, rc.active_exp.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_offs, rc.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_rows, rc.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_rw, rc.pair_rw.data(), pairs * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_slot, rc.pair_slot.data(), pairs * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_ei, rc.tile_ei.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_moff, rc.tile_moff.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_tiles, &rc.num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));

        // Raw scales slab (contiguous UE8M0)
        std::vector<uint8_t> h_raw_s1(static_cast<size_t>(E) * I_rank * (H / 32), 126u);
        std::vector<uint8_t> h_raw_s2(static_cast<size_t>(E) * H * (I_rank / 32), 125u);
        for (size_t i = 0; i < h_raw_s1.size(); i += 7) h_raw_s1[i] = static_cast<uint8_t>(123 + (i % 6));
        for (size_t i = 0; i < h_raw_s2.size(); i += 5) h_raw_s2[i] = static_cast<uint8_t>(123 + (i % 6));
        uint8_t *d_rs1, *d_rs2;
        CUDA_CHECK(cudaMalloc(&d_rs1, h_raw_s1.size()));
        CUDA_CHECK(cudaMalloc(&d_rs2, h_raw_s2.size()));
        CUDA_CHECK(cudaMemcpy(d_rs1, h_raw_s1.data(), h_raw_s1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rs2, h_raw_s2.data(), h_raw_s2.size(), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> hr1(E), hr2(E);
        for (int e = 0; e < E; ++e) {
            hr1[e] = d_rs1 + static_cast<size_t>(e) * I_rank * (H / 32);
            hr2[e] = d_rs2 + static_cast<size_t>(e) * H * (I_rank / 32);
        }
        const uint8_t **d_hr1, **d_hr2;
        upload_ptrs(d_hr1, hr1); upload_ptrs(d_hr2, hr2);

        const int max_tiles = std::min(2048, (pairs + 127) / 128 + E);
        ref_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream>>>(
            d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_tile_ei, d_tile_moff, d_num_tiles,
            d_w1_ptrs, d_hr1, nullptr, d_w3_ptrs, d_hr1, nullptr,
            d_act_fp8_ref, d_act_sc_ref, H, I_rank);
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, max_tiles), 384, 57344, stream>>>(
            d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_tile_ei, d_tile_moff, d_num_tiles,
            d_w1_ptrs, d_hr1, nullptr, d_w3_ptrs, d_hr1, nullptr,
            d_act_fp8_opt, d_act_sc_opt, H, I_rank);

        // Non-inplace W2 with shared_out != nullptr, shared_in_band = false
        CUDA_CHECK(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(rc.M) * 20 * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 4 * sizeof(uint32_t), stream));
        ref_prefill_moe_w2_c4_opt_kernel<128, false><<<sm_count, 512, 65536, stream>>>(
            d_act_fp8_ref, d_act_sc_ref, d_expert_rows, d_pair_slot,
            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
            d_w2_ptrs, d_hr2, nullptr,
            d_shared_init, d_out_band, d_ticket, d_out_ref, d_work_ctr,
            H, 0, 5, H, 0, false);

        CUDA_CHECK(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(rc.M) * 20 * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 4 * sizeof(uint32_t), stream));
        rt_prefill_moe_w2_c4_opt_kernel<128, false><<<sm_count, 512, 65536, stream>>>(
            d_act_fp8_opt, d_act_sc_opt, d_expert_rows, d_pair_slot,
            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
            d_w2_ptrs, d_hr2, nullptr,
            d_shared_init, d_out_band, d_ticket, d_out_opt, d_work_ctr,
            H, 0, 5, H, 0, false);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        h_fp8_a.resize(static_cast<size_t>(pairs) * I_rank);
        h_fp8_b.resize(h_fp8_a.size());
        h_f32_a.resize(static_cast<size_t>(rc.M) * 1280);
        h_f32_b.resize(h_f32_a.size());
        CUDA_CHECK(cudaMemcpy(h_fp8_a.data(), d_act_fp8_ref, h_fp8_a.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_fp8_b.data(), d_act_fp8_opt, h_fp8_b.size(), cudaMemcpyDeviceToHost));
        // Compare first 1280 cols of each row (stride H)
        std::vector<uint32_t> fa(static_cast<size_t>(rc.M) * H), fb(static_cast<size_t>(rc.M) * H);
        CUDA_CHECK(cudaMemcpy(fa.data(), d_out_ref, fa.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fb.data(), d_out_opt, fb.size() * 4, cudaMemcpyDeviceToHost));
        size_t d1 = 0, d2 = 0;
        for (size_t i = 0; i < h_fp8_a.size(); ++i) if (h_fp8_a[i] != h_fp8_b[i]) ++d1;
        for (int r = 0; r < rc.M; ++r)
            for (int c = 0; c < 1280; ++c)
                if (fa[r * H + c] != fb[r * H + c]) ++d2;
        printf("\nRaw-scales + INPLACE_DST=false check: %s (w13_diff=%zu, w2_diff=%zu)\n",
               (d1 == 0 && d2 == 0) ? "0-ULP OK" : "MISMATCH", d1, d2);
        if (d1 != 0 || d2 != 0) all_exact = false;
        CUDA_CHECK(cudaFree(d_rs1)); CUDA_CHECK(cudaFree(d_rs2));
        CUDA_CHECK(cudaFree(d_hr1)); CUDA_CHECK(cudaFree(d_hr2));
    }

    // Co-scheduling probe: launch W2 on stream + tiny comm probe on side stream
    {
        cudaStream_t comm_s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&comm_s, cudaStreamNonBlocking));
        uint32_t* d_probe = nullptr;
        CUDA_CHECK(cudaMalloc(&d_probe, sizeof(uint32_t)));
        auto rc = build_routing(4096, 128, true, "cosched", 4242u);
        const int pairs = rc.M * TOPK;
        CUDA_CHECK(cudaMemcpy(d_active_exp, rc.active_exp.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_offs, rc.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_rows, rc.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_slot, rc.pair_slot.data(), pairs * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_ei, rc.tile_ei.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_moff, rc.tile_moff.data(), rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_tiles, &rc.num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_ticket, 0, static_cast<size_t>(rc.M) * 20 * sizeof(uint32_t)));

        auto measure_cosched = [&](bool use_opt) -> float {
            CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, sizeof(uint32_t), stream));
            cudaEvent_t w2_start, p_start, p_end;
            CUDA_CHECK(cudaEventCreate(&w2_start));
            CUDA_CHECK(cudaEventCreate(&p_start));
            CUDA_CHECK(cudaEventCreate(&p_end));
            CUDA_CHECK(cudaEventRecord(w2_start, stream));
            if (use_opt) {
                rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                    d_act_fp8_opt, d_act_sc_opt, d_expert_rows, d_pair_slot,
                    d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                    nullptr, d_out_band, d_ticket, d_out_opt, d_work_ctr,
                    H, 0, 5, 1280, 0, true);
            } else {
                ref_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                    d_act_fp8_ref, d_act_sc_ref, d_expert_rows, d_pair_slot,
                    d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                    nullptr, d_out_band, d_ticket, d_out_ref, d_work_ctr,
                    H, 0, 5, 1280, 0, true);
            }
            CUDA_CHECK(cudaStreamWaitEvent(comm_s, w2_start, 0));
            CUDA_CHECK(cudaEventRecord(p_start, comm_s));
            // Match real ds41_ring_stage_prefill_rs_f32_kernel (256 threads/CTA!)
            dummy_comm_probe_kernel<<<4, 256, 0, comm_s>>>(d_probe, 100);
            CUDA_CHECK(cudaEventRecord(p_end, comm_s));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamSynchronize(comm_s));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, p_start, p_end));
            CUDA_CHECK(cudaEventDestroy(w2_start));
            CUDA_CHECK(cudaEventDestroy(p_start));
            CUDA_CHECK(cudaEventDestroy(p_end));
            return ms;
        };
        float ref_probe = measure_cosched(false);
        float opt_probe = measure_cosched(true);
        printf("Comm-probe co-schedule latency during 48-SM W2 band: ref=%.3fms vs opt=%.3fms\n", ref_probe, opt_probe);
        CUDA_CHECK(cudaFree(d_probe));
        CUDA_CHECK(cudaStreamDestroy(comm_s));
    }

    printf("\nOVERALL: %s\n", all_exact ? "PASS (100% 0-ULP BIT-EXACT)" : "FAIL");
    return all_exact ? 0 : 1;
}

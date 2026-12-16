// ============================================================================
// tests/bench_prefill_mhc_w2.cu — Pass 13E GB10 (sm_121a) X-Ray Profiler +
//   0-ULP Bit-Exact Parity Harness for Prefill mHC & Prefill MoE W2
//   across M = 2048, 4096, 8192, 16384!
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

// ============================================================================
// Exact Device Primitives matching src/ds41_tp4_runtime.cu:61-688
// ============================================================================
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

__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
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

__device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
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

__device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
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

__device__ __forceinline__ void dev_mma_m16n8k16_bf16(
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
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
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

// Include existing production prefill kernels (including rt_prefill_moe_w2_c4_opt_kernel)
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"

// ============================================================================
// EXACT Production Copy of `rt_mhc_post_update_next_fused_hilo_kernel`
// (src/ds41_tp4_runtime.cu:1382-1686) for apples-to-apples 0-ULP reference!
// ============================================================================
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(128, 2) void ref_mhc_post_update_next_fused_hilo_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ pre_mix_next,
    const __nv_bfloat16* __restrict__ hc_fn_hilo,
    const __nv_bfloat16* __restrict__ norm_w_next,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_mixes_next,
    __nv_bfloat16* __restrict__ out_x_norm,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_scale,
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;
    const int gm_u  = m_cta + row_u;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_comb[M_TILE][16];
    __shared__ float sm_post[M_TILE][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    for (int u = tid; u < M_TILE * 16; u += 128) {
        const int r = u >> 4, c = u & 15, gm = m_cta + r;
        sm_comb[r][c] = (gm < M) ? __ldg(hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
    }
    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_post[r][c] = (gm < M) ? __ldg(hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];

    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;
    const int row_swz_u = c8 ^ (row_u & 7);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    double sq_h4_acc = 0.0;
    double sq_x_acc  = 0.0;

    for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
        const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
        #pragma unroll
        for (int u = 0; u < 18; ++u) {
            const int idx = u * 128 + tid;
            dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
        }
        dev_cp_async_commit();

        const int col = (d_blk << 6) + c8 * 8;
        if (gm_u < M) {
            const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 0 * H + col), ef);
            const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 1 * H + col), ef);
            const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 2 * H + col), ef);
            const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 3 * H + col), ef);

            const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};

            float2 s0[4], s1[4], s2[4], s3[4], sub[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            }
            if constexpr (SubOutIsBf16) {
                const uint4 sv = dev_ld_u4_pol(
                    reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + x_base_u + col), ef);
                const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
                }
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr);
                const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col), ef);
                const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col + 4), ef);
                sub[0] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub[1] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub[2] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub[3] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }

            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            double sq_h4_step = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                const float pr = sm_post[row_u][r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
                    const float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
                    ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    const float2 bf = __bfloat1622float2(b2);
                    sq_h4_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                                + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
                const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                smA_u4[r][row_u][row_swz_u] = out_u4;
            }
            sq_h4_acc += sq_h4_step;

            uint32_t xw[4];
            double sq_x_step = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                sq_x_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                           + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            sq_x_acc += sq_x_step;
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                          make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_wait0();
        __syncthreads();

        if (role < 3) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    const int c4 = ks2 * 4;
                    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                    uint32_t b0, b1, b2, b3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                }
            }
            if (n_blks == 80 && (d_blk & 1) == 1) {
                const float v0 = d0 + (dm0 + dl0);
                const float v1 = d1 + (dm1 + dl1);
                const float v2 = d2 + (dm2 + dl2);
                const float v3 = d3 + (dm3 + dl3);
                d0 = d1 = d2 = d3 = 0.0f;
                dm0 = dm1 = dm2 = dm3 = 0.0f;
                dl0 = dl1 = dl2 = dl3 = 0.0f;
                const int sk_mod4 = (d_blk >> 1) & 3;
                if (sk_mod4 == 0) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else if (sk_mod4 == 1) {
                    g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3;
                } else if (sk_mod4 == 2) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else {
                    acc0 += g01_0 + (gp0 + v0);
                    acc1 += g01_1 + (gp1 + v1);
                    acc2 += g01_2 + (gp2 + v2);
                    acc3 += g01_3 + (gp3 + v3);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
    }
    __syncthreads();

    if (role < 3) {
        const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
        const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
        const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
        const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
        const int r0 = g;
        const int r1 = g + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0    ] = t0 * rs;
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0 + 1] = t1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0    ] = t2 * rs;
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0 + 1] = t3 * rs;
        }
    }

    const float inv_rms = sm_x_rsqrt[row_u];
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    for (int d_off = 0; d_off < H; d_off += K_STEP) {
        const int col = d_off + c8 * 8;
        float2 fy[4];
        uint32_t yw[4];
        float amax = 0.0f;
        if (gm_u < M) {
            const uint4 xv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_base_u + col), ef);
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_next + col));
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                fy[k] = __bfloat1622float2(b);
                amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
            }
            if (write_x_norm) {
                dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                              make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        if (gm_u < M) {
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * inv_s)))) << 24);
            const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * inv_s)))) << 24);
            dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
            if (sc_sub == 0) {
                dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
            }
        }
    }
}

// Diagnostic X-Ray variants for mHC:
// Probe 1: Same as ref, EXCEPT replaces (double)bf.x * (double)bf.x with FP32 float sq -> measures FP64 cost!
template <bool SubOutIsBf16 = true, bool SkipMMA = false, bool SkipFP64 = false, bool SkipEpilogue = false>
__global__ __launch_bounds__(128, 2) void probe_mhc_xray_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ pre_mix_next,
    const __nv_bfloat16* __restrict__ hc_fn_hilo,
    const __nv_bfloat16* __restrict__ norm_w_next,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_mixes_next,
    __nv_bfloat16* __restrict__ out_x_norm,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_scale,
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;
    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;
    const int gm_u  = m_cta + row_u;
    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_comb[M_TILE][16];
    __shared__ float sm_post[M_TILE][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    for (int u = tid; u < M_TILE * 16; u += 128) {
        const int r = u >> 4, c = u & 15, gm = m_cta + r;
        sm_comb[r][c] = (gm < M) ? __ldg(hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
    }
    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_post[r][c] = (gm < M) ? __ldg(hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];
    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;
    const int row_swz_u = c8 ^ (row_u & 7);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    double sq_h4_acc = 0.0, sq_x_acc = 0.0;
    float sq_h4_f32 = 0.0f, sq_x_f32 = 0.0f;

    for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
        if constexpr (!SkipMMA) {
            const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
            #pragma unroll
            for (int u = 0; u < 18; ++u) {
                const int idx = u * 128 + tid;
                dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
            }
            dev_cp_async_commit();
        }
        const int col = (d_blk << 6) + c8 * 8;
        if (gm_u < M) {
            const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 0 * H + col), ef);
            const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 1 * H + col), ef);
            const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 2 * H + col), ef);
            const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 3 * H + col), ef);
            const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
            float2 s0[4], s1[4], s2[4], s3[4], sub[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            }
            const uint4 sv = dev_ld_u4_pol(
                reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + x_base_u + col), ef);
            const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));

            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            double sq_h4_step = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                const float pr = sm_post[row_u][r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
                    const float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
                    ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    const float2 bf = __bfloat1622float2(b2);
                    if constexpr (SkipFP64) {
                        sq_h4_f32 = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_h4_f32));
                    } else {
                        sq_h4_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                                    + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                    }
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
                const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                smA_u4[r][row_u][row_swz_u] = out_u4;
            }
            sq_h4_acc += sq_h4_step;

            uint32_t xw[4];
            double sq_x_step = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                if constexpr (SkipFP64) {
                    sq_x_f32 = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_x_f32));
                } else {
                    sq_x_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                               + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                }
            }
            sq_x_acc += sq_x_step;
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                          make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
        }
        if constexpr (!SkipMMA) {
            dev_cp_async_wait0();
            __syncthreads();
            if (role < 3) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 2; ++ks2) {
                        const int c4 = ks2 * 4;
                        uint32_t a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                    }
                }
                if (n_blks == 80 && (d_blk & 1) == 1) {
                    const float v0 = d0 + (dm0 + dl0), v1 = d1 + (dm1 + dl1), v2 = d2 + (dm2 + dl2), v3 = d3 + (dm3 + dl3);
                    d0 = d1 = d2 = d3 = dm0 = dm1 = dm2 = dm3 = dl0 = dl1 = dl2 = dl3 = 0.0f;
                    const int sk_mod4 = (d_blk >> 1) & 3;
                    if (sk_mod4 == 0) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else if (sk_mod4 == 1) { g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3; }
                    else if (sk_mod4 == 2) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else { acc0 += g01_0 + (gp0 + v0); acc1 += g01_1 + (gp1 + v1); acc2 += g01_2 + (gp2 + v2); acc3 += g01_3 + (gp3 + v3); }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (SkipFP64) { sq_h4_acc = sq_h4_f32; sq_x_acc = sq_x_f32; }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
    }
    __syncthreads();
    if (role < 3) {
        const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
        const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
        const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
        const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
        const int r0 = g, r1 = g + 8, gm0 = m_cta + r0, gm1 = m_cta + r1, c0 = wn + t * 2;
        if (gm0 < M) { const float rs = sm_rsqrt[r0]; out_mixes_next[static_cast<size_t>(gm0)*24+c0] = t0*rs; out_mixes_next[static_cast<size_t>(gm0)*24+c0+1] = t1*rs; }
        if (gm1 < M) { const float rs = sm_rsqrt[r1]; out_mixes_next[static_cast<size_t>(gm1)*24+c0] = t2*rs; out_mixes_next[static_cast<size_t>(gm1)*24+c0+1] = t3*rs; }
    }
    if constexpr (!SkipEpilogue) {
        const float inv_rms = sm_x_rsqrt[row_u];
        const int k_blocks = H >> 5, sc_sub = c8 & 3, sc_half = c8 >> 2;
        for (int d_off = 0; d_off < H; d_off += K_STEP) {
            const int col = d_off + c8 * 8;
            float2 fy[4]; uint32_t yw[4]; float amax = 0.0f;
            if (gm_u < M) {
                const uint4 xv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_base_u + col), ef);
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_next + col));
                const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                    const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                    yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                    fy[k] = __bfloat1622float2(b);
                    amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
                }
                if (write_x_norm) dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col), make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            if (gm_u < M) {
                const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                const float inv_s = dev_ue8m0_to_inv_float(s);
                const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * inv_s))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * inv_s)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * inv_s)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * inv_s)))) << 24);
                const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * inv_s))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * inv_s)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * inv_s)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * inv_s)))) << 24);
                dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
                if (sc_sub == 0) dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
            }
        }
    }
}

// Diagnostic W2 probe with configurable:
//   mode == 0: GEMM only (skip epilogue)
//   mode == 1: No-ticket, only slot==5 write (measures 1x final DRAM write)
//   mode == 2: No-ticket, FULL 6x RMW (slot 0..4 el, slot 5 ef) WITHOUT spin-wait or __threadfence!
//   mode == 3: FULL 0-ULP ticket-ordered epilogue with configurable forced_nt_group!
template <int M_TILE = 128>
__global__ __maxnreg__(112) void probe_w2_xray_kernel(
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
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride, int out_col_base, int forced_nt_group, int mode
) {
    constexpr int N_TILE = 256;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int M_WARPS = 2;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB = 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 3;
    const int nw = warp_id & 7;
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int total_tiles = n_tiles * nt256_per_band;
    const int nt_group = min(nt256_per_band, forced_nt_group);
    const int grp_tiles = n_tiles * nt_group;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_k128_probe[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_k128_probe);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_k128_probe);
    __shared__ __align__(16) uint32_t smSFA[5][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[5][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx = tile_id / grp_tiles;
        const int rem = tile_id - g_idx * grp_tiles;
        const int nt_base = g_idx * nt_group;
        const int cur_grp = min(nt_group, nt256_per_band - nt_base);
        const int wt = rem / cur_grp;
        const int nt_loc = nt_base + (rem - wt * cur_grp);
        const int col_global = (nt256_start + nt_loc) * N_TILE;

        const int ei = tile_ei[wt];
        const int m_off = tile_moff[wt];
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int m_cnt = expert_offs[ei + 1] - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const uint8_t* w2_e = w2_ptrs[e];
        const int base_row = p0 + m_off;

        auto issue_cp = [&](int stage, int ks_step) {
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
                    act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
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
        };

        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(0, 0);

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid);
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t* s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row = (o2_e == nullptr) ? (s2_e + static_cast<size_t>(sc_col) * K_BLKS) : (s2_e + __ldg(o2_e + sc_col));
            const uint8_t mode2_row = (o2_e == nullptr) ? 255u : __ldg(sp2_row);
            if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                    smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                   | ((b + ((bits >> 1) & 1u)) << 8)
                                   | (((ks < 4) ? (b + ((bits >> 2) & 1u)) : 127u) << 16)
                                   | (((ks < 4) ? (b + ((bits >> 3) & 1u)) : 127u) << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                   | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                   | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                   | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = (ks < 4) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                              int ks_idx, const uint32_t* sfb_pk) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0[N_SUB], b1[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                    0x5410u);
                dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
            }
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            }
        };

        dev_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int ks_step = 0; ks_step < 5; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < 5) issue_cp(nxt, ks_step + 1);
            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
                compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
                if (ks_step < 4) {
                    compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                    compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
                }
            }
            if (ks_step + 1 < 5) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        if (mode == 0) {
            if (tid == 0 && d0[0][0] == 123456789.0f) moe_out_f32[0] = d0[0][0];
            continue;
        }

        const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;
        constexpr int CHUNK_ROWS = M_SUB * 16;
        constexpr int R_STEPS = CHUNK_ROWS / 16;
        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * CHUNK_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;
            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        if (lr1 < chunk_valid) *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                    }
                }
            }
            __syncthreads();

            if (mode == 1) {
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    const int lr = warp_id + r_step * 16;
                    if (lr < chunk_valid && sm_slot[r_base + lr] == 5u) {
                        const int tok = sm_tok[r_base + lr];
                        const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                        float4 v0 = row_f4[lane ^ (lr & 7)];
                        float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];
                        float4* dst = reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                        dev_st_f4_cg_pol(dst + lane, v0, ef);
                        dev_st_f4_cg_pol(dst + lane + 32, v1, ef);
                    }
                }
            } else if (mode == 2 || mode == 4) {
                // Full 6x RMW WITHOUT ticket spin-wait or __threadfence!
                // mode == 4 masks tok & 1023 (1 MiB) to prove 100% L2-hit RMW ceiling!
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    const int lr = warp_id + r_step * 16;
                    if (lr < chunk_valid) {
                        const int tok = (mode == 4) ? (sm_tok[r_base + lr] & 1023) : sm_tok[r_base + lr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                        float4 v0 = row_f4[lane ^ (lr & 7)];
                        float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];
                        float4* f32_base = reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                        const uint64_t pol = (slot < 5u) ? el : ef;
                        float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      pol);
                        float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, pol);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(f32_base + lane,      a0, pol);
                        dev_st_f4_cg_pol(f32_base + lane + 32, a1, pol);
                    }
                }
            } else {
                // Mode 3: Full 0-ULP ticket-ordered epilogue with forced_nt_group
                uint32_t rem_mask = 0u;
                #pragma unroll
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
                }
                while (rem_mask != 0u) {
                    uint32_t rel_mask = 0u;
                    bool did_any = false;
                    #pragma unroll
                    for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                        if ((rem_mask & (1u << r_step)) == 0u) continue;
                        const int lr = warp_id + r_step * 16;
                        const int tok = sm_tok[r_base + lr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;
                        int ready = 0;
                        if (lane == 0) ready = (dev_ld_acquire_gpu_u32(tptr) == slot) ? 1 : 0;
                        ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
                        if (!ready) continue;
                        __syncwarp();
                        did_any = true;
                        rem_mask &= ~(1u << r_step);
                        const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                        float4 v0 = row_f4[lane ^ (lr & 7)];
                        float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];
                        float4* f32_base = reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                        const uint64_t pol = (slot < 5u) ? el : ef;
                        float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      pol);
                        float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, pol);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(f32_base + lane,      a0, pol);
                        dev_st_f4_cg_pol(f32_base + lane + 32, a1, pol);
                        if (slot < 5u) rel_mask |= (1u << r_step);
                        else if (lane == 0) *tptr = 0u;
                    }
                    if (rel_mask != 0u) {
                        __threadfence();
                        __syncwarp();
                        if (lane == 0) {
                            #pragma unroll
                            for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                                if (rel_mask & (1u << r_step)) {
                                    const int lr = warp_id + r_step * 16;
                                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                                    uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * nt256_per_band + nt_loc;
                                    dev_st_release_gpu_u32(tptr, slot + 1u);
                                }
                            }
                        }
                    } else if (!did_any) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(64u);
#endif
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 1u, seed ^ 2u, seed ^ 3u);
    for (size_t i = idx; i < n_u4; i += stride) buf[i] = v;
}

__global__ void rw_copy_bw_probe_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    const uint64_t ef = dev_evict_first_pol();
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = dev_ld_u4_pol(src + i, ef);
        dev_st_u4_pol(dst + i, v, ef);
    }
}

// Simulates a 4-CTA GPU-ring ReduceScatter step on comm_stream_ (128T/CTA, 4 CTAs)
// to verify SM-reservation overlap vs 48-SM starvation!
__global__ void comm_ring_4cta_probe_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n_f4) {
    const uint64_t ef = dev_evict_first_pol();
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_f4; i += stride) {
        float4 a = dev_ld_f4_cg_pol(src + i, ef);
        float4 b = dev_ld_f4_cg_pol(dst + i, ef);
        b.x = __fadd_rn(a.x, b.x); b.y = __fadd_rn(a.y, b.y);
        b.z = __fadd_rn(a.z, b.z); b.w = __fadd_rn(a.w, b.w);
        dev_st_f4_cg_pol(dst + i, b, ef);
    }
}

struct RoutingCase {
    int M;
    int m_tile;
    int num_active;
    int num_tiles;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<uint8_t> pair_slot;
    std::vector<int32_t> tile_ei;
    std::vector<int32_t> tile_moff;
};

static RoutingCase build_routing(int M, int m_tile, bool zipf, uint32_t seed) {
    constexpr int E = kNumRoutedExperts;
    constexpr int TOPK = kTopK;
    std::mt19937 rng(seed);
    std::vector<double> weights(E, 1.0);
    if (zipf) {
        for (int e = 0; e < E; ++e) weights[e] = 1.0 / std::pow(static_cast<double>(e + 2), 1.05);
        std::shuffle(weights.begin(), weights.end(), rng);
        weights[7] = 0.0; weights[113] = 0.0; weights[383] = 0.0;
    }
    std::discrete_distribution<int> exp_dist(weights.begin(), weights.end());
    std::vector<std::vector<std::pair<int, int>>> exp_pairs(E);
    for (int tok = 0; tok < M; ++tok) {
        int chosen[TOPK];
        int n_ch = 0;
        while (n_ch < TOPK) {
            int e = exp_dist(rng);
            bool dup = false;
            for (int j = 0; j < n_ch; ++j) if (chosen[j] == e) { dup = true; break; }
            if (!dup) chosen[n_ch++] = e;
        }
        std::sort(chosen, chosen + TOPK);
        for (int s = 0; s < TOPK; ++s) exp_pairs[chosen[s]].push_back({tok, s});
    }
    RoutingCase rc;
    rc.M = M;
    rc.m_tile = m_tile;
    rc.expert_offs.assign(E + 1, 0);
    rc.active_exp.assign(E, 0);
    int n_act = 0, off = 0;
    for (int e = 0; e < E; ++e) {
        int c = static_cast<int>(exp_pairs[e].size());
        if (c > 0) {
            rc.active_exp[n_act] = e;
            for (auto& pr : exp_pairs[e]) {
                rc.expert_rows.push_back(pr.first);
                rc.pair_slot.push_back(static_cast<uint8_t>(pr.second));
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

} // namespace
} // namespace ds41::runtime

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

int main() {
    using namespace ds41;
    using namespace ds41::runtime;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    printf("=== Pass 13E GB10 X-Ray: %s (%d SMs, L2=%.1f MiB) ===\n",
           prop.name, sm_count, prop.l2CacheSize / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 48 MiB L2 flush buffer
    const size_t flush_bytes = 48u * 1024u * 1024u;
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<256, 256, 0, stream>>>(d_flush, flush_bytes / 16u, s);
    };

    auto time_cold = [&](auto fn, int warmup = 2, int iters = 7) -> float {
        for (int i = 0; i < warmup; ++i) { flush_l2(i + 1u); fn(); }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ts;
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int i = 0; i < iters; ++i) {
            flush_l2(100u + i);
            CUDA_CHECK(cudaEventRecord(e0, stream));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(ms);
        }
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    size_t total_ulp_diffs = 0;

    // ========================================================================
    // PART A: mHC X-RAY + 0-ULP VERIFY (M_sp = 512, 1024, 2048, 4096 -> M = 2K, 4K, 8K, 16K)
    // ========================================================================
    printf("\n--- PART A: Prefill mHC Cold-L2 Benchmark & 0-ULP Parity (H=5120, Astra P0-6 witness) ---\n");
    {
        constexpr int H = kHiddenSize;
        constexpr int MAX_M_SP = 4096;
        __nv_bfloat16 *d_h4_in, *d_h4_out, *d_sub_bf16, *d_hc_hilo, *d_norm_w, *d_x_norm;
        float *d_sub_f32, *d_post, *d_comb, *d_pm, *d_mixes;
        uint8_t *d_fp8, *d_sc;
        CUDA_CHECK(cudaMalloc(&d_h4_in,   static_cast<size_t>(MAX_M_SP) * 4 * H * 2));
        CUDA_CHECK(cudaMalloc(&d_h4_out,  static_cast<size_t>(MAX_M_SP) * 4 * H * 2));
        CUDA_CHECK(cudaMalloc(&d_sub_bf16,static_cast<size_t>(MAX_M_SP) * H * 2));
        CUDA_CHECK(cudaMalloc(&d_sub_f32, static_cast<size_t>(MAX_M_SP) * H * 4));
        CUDA_CHECK(cudaMalloc(&d_hc_hilo, static_cast<size_t>(H / 64) * 4 * 3 * 24 * 64 * 2));
        CUDA_CHECK(cudaMalloc(&d_norm_w,  static_cast<size_t>(H) * 2));
        CUDA_CHECK(cudaMalloc(&d_x_norm,  static_cast<size_t>(MAX_M_SP) * H * 2));
        CUDA_CHECK(cudaMalloc(&d_post,    static_cast<size_t>(MAX_M_SP) * 4 * 4));
        CUDA_CHECK(cudaMalloc(&d_comb,    static_cast<size_t>(MAX_M_SP) * 16 * 4));
        CUDA_CHECK(cudaMalloc(&d_pm,      static_cast<size_t>(MAX_M_SP) * 4 * 4));
        CUDA_CHECK(cudaMalloc(&d_mixes,   static_cast<size_t>(MAX_M_SP) * 24 * 4));
        CUDA_CHECK(cudaMalloc(&d_fp8,     static_cast<size_t>(MAX_M_SP) * H));
        CUDA_CHECK(cudaMalloc(&d_sc,      static_cast<size_t>(MAX_M_SP) * (H / 32)));

        // Initialize with realistic diverse random BF16 + Astra P0-6 extreme dynamic range rows!
        {
            std::mt19937 rng(12345u);
            std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
            std::vector<__nv_bfloat16> h_h4(static_cast<size_t>(MAX_M_SP) * 4 * H);
            std::vector<__nv_bfloat16> h_sub(static_cast<size_t>(MAX_M_SP) * H);
            std::vector<float> h_sub_f(static_cast<size_t>(MAX_M_SP) * H);
            std::vector<__nv_bfloat16> h_hilo(static_cast<size_t>(H / 64) * 4 * 3 * 24 * 64);
            std::vector<__nv_bfloat16> h_nw(H);
            std::vector<float> h_post(MAX_M_SP * 4), h_comb(MAX_M_SP * 16), h_pm(MAX_M_SP * 4);
            for (size_t i = 0; i < h_h4.size(); ++i) h_h4[i] = __float2bfloat16(dist(rng));
            for (size_t i = 0; i < h_sub.size(); ++i) {
                float v = dist(rng) * 0.5f;
                h_sub[i] = __float2bfloat16(v);
                h_sub_f[i] = v;
            }
            // Astra P0-6 witness rows:
            //   row 0: huge/tiny dynamic range (16384 + 2^-10)
            //   row 1: extreme exponent range (1e22 + 1e-22 -> exercises exact FP64 fallback!)
            //   row 2: all zeros
            for (int c = 0; c < H; ++c) {
                h_h4[0 * 4 * H + 0 * H + c] = __float2bfloat16((c < 16) ? 16384.0f : 0.0009765625f);
                h_h4[1 * 4 * H + 0 * H + c] = __float2bfloat16((c < 8) ? 1e22f : 1e-22f);
                for (int r = 0; r < 4; ++r) h_h4[2 * 4 * H + r * H + c] = __float2bfloat16(0.0f);
                h_sub[2 * H + c] = __float2bfloat16(0.0f);
                h_sub_f[2 * H + c] = 0.0f;
            }
            for (size_t i = 0; i < h_hilo.size(); ++i) h_hilo[i] = __float2bfloat16(dist(rng) * 0.1f);
            for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __float2bfloat16(0.5f + 0.5f * fabsf(dist(rng)));
            for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.25f + 0.1f * dist(rng);
            for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.25f + 0.05f * dist(rng);
            for (size_t i = 0; i < h_pm.size(); ++i)   h_pm[i]   = 0.25f + 0.05f * dist(rng);
            CUDA_CHECK(cudaMemcpy(d_h4_in, h_h4.data(), h_h4.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sub_bf16, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sub_f32, h_sub_f.data(), h_sub_f.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hc_hilo, h_hilo.data(), h_hilo.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_norm_w, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pm, h_pm.data(), h_pm.size() * 4, cudaMemcpyHostToDevice));
        }

        // Measure pure 50/50 R/W LPDDR5X streaming ceiling on GB10!
        double rw_bw_gbs = 213.0;
        {
            const size_t n_u4 = (static_cast<size_t>(2048) * 4 * H * 2) / 16u; // 83.9 MB R + 83.9 MB W = 167.8 MB
            float t_cp = time_cold([&]() {
                rw_copy_bw_probe_kernel<<<sm_count * 4, 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(d_h4_in), reinterpret_cast<uint4*>(d_h4_out), n_u4);
            });
            rw_bw_gbs = (2.0 * n_u4 * 16.0) / (t_cp * 1e6);
            printf("GB10 50/50 R/W pure copy roof (167.8 MB): %.3f ms (%.1f GB/s)\n", t_cp, rw_bw_gbs);
        }

        printf("SubOut | M_sp (M_tot) | Ref(wx1/0)      | P13E(wx1/0)     | 2xCall/L (Ref->P13E) | 20L / 40L Delta | Eff GB/s (%%Roof) | Diffs(wx1/0)\n");
        for (int sub_mode = 0; sub_mode < 2; ++sub_mode) {
            const bool is_bf16 = (sub_mode == 0);
            const void* sub_ptr = is_bf16 ? static_cast<const void*>(d_sub_bf16) : static_cast<const void*>(d_sub_f32);
            for (int M_sp : {512, 1024, 2048, 4096}) {
                const int g_ref = (M_sp + 15) / 16;
                const int g_p1  = ds41_mhc_p13e_grid(M_sp, sm_count, 1);
                const int g_p0  = ds41_mhc_p13e_grid(M_sp, sm_count, 0);

                auto launch_ref = [&](int wx) {
                    if (is_bf16) {
                        ref_mhc_post_update_next_fused_hilo_kernel<true><<<g_ref, 128, 0, stream>>>(
                            d_h4_in, sub_ptr, d_post, d_comb, d_pm, d_hc_hilo, d_norm_w,
                            d_h4_out, d_mixes, d_x_norm, d_fp8, d_sc, M_sp, H, kRmsNormEps, wx);
                    } else {
                        ref_mhc_post_update_next_fused_hilo_kernel<false><<<g_ref, 128, 0, stream>>>(
                            d_h4_in, sub_ptr, d_post, d_comb, d_pm, d_hc_hilo, d_norm_w,
                            d_h4_out, d_mixes, d_x_norm, d_fp8, d_sc, M_sp, H, kRmsNormEps, wx);
                    }
                };
                auto launch_p13e = [&](int wx) {
                    const int g = wx ? g_p1 : g_p0;
                    if (is_bf16) {
                        rt_mhc_post_update_next_fused_p13e_kernel<true><<<g, 128, 0, stream>>>(
                            d_h4_in, sub_ptr, d_post, d_comb, d_pm, d_hc_hilo, d_norm_w,
                            d_h4_out, d_mixes, d_x_norm, d_fp8, d_sc, M_sp, H, kRmsNormEps, wx);
                    } else {
                        rt_mhc_post_update_next_fused_p13e_kernel<false><<<g, 128, 0, stream>>>(
                            d_h4_in, sub_ptr, d_post, d_comb, d_pm, d_hc_hilo, d_norm_w,
                            d_h4_out, d_mixes, d_x_norm, d_fp8, d_sc, M_sp, H, kRmsNormEps, wx);
                    }
                };

                float t_ref1 = time_cold([&]() { launch_ref(1); });
                float t_ref0 = time_cold([&]() { launch_ref(0); });
                float t_p1   = time_cold([&]() { launch_p13e(1); });
                float t_p0   = time_cold([&]() { launch_p13e(0); });

                // Strict 0-ULP parity check for BOTH wx=1 and wx=0 across ALL outputs
                auto verify_mhc = [&](int wx) -> size_t {
                    std::vector<uint16_t> h4_a(M_sp * 4 * H), h4_b(M_sp * 4 * H), xn_a(M_sp * H), xn_b(M_sp * H);
                    std::vector<uint32_t> mx_a(M_sp * 24), mx_b(M_sp * 24);
                    std::vector<uint8_t> fp_a(M_sp * H), fp_b(M_sp * H), sc_a(M_sp * (H / 32)), sc_b(M_sp * (H / 32));
                    launch_ref(wx);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(h4_a.data(), d_h4_out, h4_a.size() * 2, cudaMemcpyDeviceToHost));
                    if (wx) CUDA_CHECK(cudaMemcpy(xn_a.data(), d_x_norm, xn_a.size() * 2, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(mx_a.data(), d_mixes, mx_a.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(fp_a.data(), d_fp8, fp_a.size(), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(sc_a.data(), d_sc, sc_a.size(), cudaMemcpyDeviceToHost));

                    launch_p13e(wx);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(h4_b.data(), d_h4_out, h4_b.size() * 2, cudaMemcpyDeviceToHost));
                    if (wx) CUDA_CHECK(cudaMemcpy(xn_b.data(), d_x_norm, xn_b.size() * 2, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(mx_b.data(), d_mixes, mx_b.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(fp_b.data(), d_fp8, fp_b.size(), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(sc_b.data(), d_sc, sc_b.size(), cudaMemcpyDeviceToHost));

                    size_t diffs = 0;
                    for (size_t i = 0; i < h4_a.size(); ++i) if (h4_a[i] != h4_b[i]) ++diffs;
                    if (wx) for (size_t i = 0; i < xn_a.size(); ++i) if (xn_a[i] != xn_b[i]) ++diffs;
                    for (size_t i = 0; i < mx_a.size(); ++i) if (mx_a[i] != mx_b[i]) ++diffs;
                    for (size_t i = 0; i < fp_a.size(); ++i) if (fp_a[i] != fp_b[i]) ++diffs;
                    for (size_t i = 0; i < sc_a.size(); ++i) if (sc_a[i] != sc_b[i]) ++diffs;
                    return diffs;
                };
                size_t d1 = verify_mhc(1);
                size_t d0 = verify_mhc(0);
                total_ulp_diffs += d1 + d0;

                const double sub_b = is_bf16 ? 2.0 : 4.0;
                const double bytes_wx1 = (double)M_sp * H * (8.0 + sub_b + 8.0 + 2.0 + 1.0) + (double)(H / 64) * 4 * 3 * 24 * 64 * 2;
                const double gbs = bytes_wx1 / (t_p1 * 1e6);
                const float ref_2x = t_ref1 + t_ref0;
                const float p13e_2x = t_p1 + t_p0;
                const float d20 = (p13e_2x - ref_2x) * 20.0f;
                const float d40 = (p13e_2x - ref_2x) * 40.0f;
                printf("%-6s | %4d (%5d) | %6.3f / %6.3f | %6.3f / %6.3f | %6.3f -> %6.3f ms  | %+6.1f / %+6.1f | %5.1f (%4.1f%%)    | %zu / %zu\n",
                       is_bf16 ? "BF16" : "FP32", M_sp, M_sp * 4, t_ref1, t_ref0, t_p1, t_p0,
                       ref_2x, p13e_2x, d20, d40, gbs, 100.0 * gbs / rw_bw_gbs, d1, d0);
                fflush(stdout);
            }
        }

        CUDA_CHECK(cudaFree(d_h4_in)); CUDA_CHECK(cudaFree(d_h4_out)); CUDA_CHECK(cudaFree(d_sub_bf16));
        CUDA_CHECK(cudaFree(d_sub_f32)); CUDA_CHECK(cudaFree(d_hc_hilo)); CUDA_CHECK(cudaFree(d_norm_w));
        CUDA_CHECK(cudaFree(d_x_norm)); CUDA_CHECK(cudaFree(d_post)); CUDA_CHECK(cudaFree(d_comb));
        CUDA_CHECK(cudaFree(d_pm)); CUDA_CHECK(cudaFree(d_mixes)); CUDA_CHECK(cudaFree(d_fp8)); CUDA_CHECK(cudaFree(d_sc));
    }

    // ========================================================================
    // PART B: Prefill MoE W2 Cold-L2 Benchmark & 0-ULP Parity (M = 2048..16384)
    // ========================================================================
    printf("\n--- PART B: Prefill MoE W2 Cold-L2 Benchmark & 0-ULP Parity (E=384, topk=6, H=5120, I_rank=576) ---\n");
    {
        constexpr int E = kNumRoutedExperts;
        constexpr int TOPK = kTopK;
        constexpr int H = kHiddenSize;
        constexpr int I = kMoeInterPerRank;
        constexpr int MAX_M = 16384;
        constexpr int MAX_PAIRS = MAX_M * TOPK;
        constexpr int K_BLKS = I / 32; // 18

        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<64, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, true>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, false>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<64, false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        CUDA_CHECK(cudaFuncSetAttribute(probe_w2_xray_kernel<128>,                   cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

        const size_t w2_exp_bytes = static_cast<size_t>(H) * (I / 2);
        uint8_t* d_w2_slab = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w2_slab, static_cast<size_t>(E) * w2_exp_bytes));
        {
            std::vector<uint8_t> w_pat(w2_exp_bytes);
            for (size_t i = 0; i < w_pat.size(); ++i) w_pat[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
            for (int e = 0; e < E; ++e) {
                for (size_t i = 0; i < 64; ++i) w_pat[i] ^= static_cast<uint8_t>(e);
                CUDA_CHECK(cudaMemcpy(d_w2_slab + e * w2_exp_bytes, w_pat.data(), w2_exp_bytes, cudaMemcpyHostToDevice));
            }
        }

        // Hybrid mode-1 scales + raw UE8M0 scales (both verified 0-ULP!)
        const size_t s2_row_bytes = 5;
        const size_t s2_exp_bytes = static_cast<size_t>(H) * s2_row_bytes;
        const size_t raw_exp_bytes = static_cast<size_t>(H) * K_BLKS;
        std::vector<uint8_t> h_s2(s2_exp_bytes), h_raw(raw_exp_bytes);
        std::vector<uint32_t> h_o2(H);
        for (int r = 0; r < H; ++r) {
            h_o2[r] = static_cast<uint32_t>(r * s2_row_bytes);
            h_s2[r * s2_row_bytes + 0] = 1u;
            h_s2[r * s2_row_bytes + 1] = 125u;
            h_s2[r * s2_row_bytes + 2] = 0x55u;
            h_s2[r * s2_row_bytes + 3] = 0xAAu;
            h_s2[r * s2_row_bytes + 4] = 0x01u;
            for (int k = 0; k < K_BLKS; ++k) h_raw[r * K_BLKS + k] = static_cast<uint8_t>(124u + ((r + k) & 3u));
        }
        uint8_t *d_s2_slab = nullptr, *d_raw_slab = nullptr;
        uint32_t* d_o2_slab = nullptr;
        CUDA_CHECK(cudaMalloc(&d_s2_slab,  static_cast<size_t>(E) * s2_exp_bytes));
        CUDA_CHECK(cudaMalloc(&d_raw_slab, static_cast<size_t>(E) * raw_exp_bytes));
        CUDA_CHECK(cudaMalloc(&d_o2_slab,  static_cast<size_t>(E) * H * sizeof(uint32_t)));
        for (int e = 0; e < E; ++e) {
            CUDA_CHECK(cudaMemcpy(d_s2_slab + e * s2_exp_bytes, h_s2.data(), s2_exp_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_raw_slab + e * raw_exp_bytes, h_raw.data(), raw_exp_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_o2_slab + e * H, h_o2.data(), H * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        std::vector<const uint8_t*> hw2(E), hs2(E), hraw(E);
        std::vector<const uint32_t*> ho2(E);
        for (int e = 0; e < E; ++e) {
            hw2[e]  = d_w2_slab + e * w2_exp_bytes;
            hs2[e]  = d_s2_slab + e * s2_exp_bytes;
            hraw[e] = d_raw_slab + e * raw_exp_bytes;
            ho2[e]  = d_o2_slab + e * H;
        }
        const uint8_t **d_w2_ptrs, **d_s2_ptrs, **d_raw_ptrs;
        const uint32_t **d_o2_ptrs;
        CUDA_CHECK(cudaMalloc(&d_w2_ptrs,  E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_s2_ptrs,  E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_raw_ptrs, E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_o2_ptrs,  E * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_w2_ptrs,  hw2.data(),  E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s2_ptrs,  hs2.data(),  E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_raw_ptrs, hraw.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_o2_ptrs,  ho2.data(),  E * sizeof(void*), cudaMemcpyHostToDevice));

        uint8_t *d_act_fp8, *d_act_sc, *d_pair_slot;
        int32_t *d_active_exp, *d_expert_offs, *d_expert_rows, *d_tile_ei, *d_tile_moff, *d_num_tiles;
        float *d_moe_out, *d_band_buf, *d_sh_sep;
        uint32_t *d_ticket, *d_work_ctr;
        CUDA_CHECK(cudaMalloc(&d_act_fp8, static_cast<size_t>(MAX_PAIRS) * I));
        CUDA_CHECK(cudaMalloc(&d_act_sc,  static_cast<size_t>(MAX_PAIRS) * K_BLKS));
        CUDA_CHECK(cudaMalloc(&d_pair_slot, MAX_PAIRS));
        CUDA_CHECK(cudaMalloc(&d_active_exp, E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_expert_offs, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_expert_rows, MAX_PAIRS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tile_ei,   4096 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tile_moff, 4096 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_moe_out,   static_cast<size_t>(MAX_M) * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_band_buf,  static_cast<size_t>(MAX_M) * 1280 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_sep,    static_cast<size_t>(4096) * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ticket,    static_cast<size_t>(MAX_M) * 20 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_ctr,  32 * sizeof(uint32_t)));
        {
            std::vector<uint8_t> a_pat(static_cast<size_t>(MAX_PAIRS) * I);
            std::vector<uint8_t> sc_pat(static_cast<size_t>(MAX_PAIRS) * K_BLKS);
            for (size_t i = 0; i < a_pat.size(); ++i) a_pat[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Fu);
            for (size_t i = 0; i < sc_pat.size(); ++i) sc_pat[i] = static_cast<uint8_t>(124u + (i % 6u));
            CUDA_CHECK(cudaMemcpy(d_act_fp8, a_pat.data(), a_pat.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_act_sc, sc_pat.data(), sc_pat.size(), cudaMemcpyHostToDevice));
        }

        printf("M     Dist | Ref(3+2/4b)   | P13E-In1b Cyc1b Cyc(sh0) 44SM | GEMM(g20) | TFLOPS(Ref->P13E) | 20L / 40L Delta | Diff(In/Cyc)\n");
        for (int M : {2048, 4096, 8192, 16384}) {
            for (bool zipf : {false, true}) {
                auto rc = build_routing(M, 128, zipf, 2026u + M + (zipf ? 1 : 0));
                const int pairs = M * TOPK;
                CUDA_CHECK(cudaMemcpy(d_active_exp,  rc.active_exp.data(),  E * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_expert_offs, rc.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_expert_rows, rc.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_pair_slot,   rc.pair_slot.data(),   pairs, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tile_ei,     rc.tile_ei.data(),     rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tile_moff,   rc.tile_moff.data(),   rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_num_tiles,   &rc.num_tiles,         sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t)));

                auto run_ref_32 = [&]() {
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    int c = 0;
                    for (int b = 0; b < 4; ++b) {
                        int nt0 = b * 5;
                        rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, nullptr, d_ticket, d_moe_out, d_work_ctr + (c++),
                            H, nt0, 3, H, 0, true);
                        rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, nullptr, d_ticket, d_moe_out, d_work_ctr + (c++),
                            H, nt0 + 3, 2, H, 0, true);
                    }
                };
                auto run_ref_4b = [&]() {
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    for (int b = 0; b < 4; ++b) {
                        rt_prefill_moe_w2_c4_opt_kernel<128, true><<<sm_count, 512, 65536, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, nullptr, d_ticket, d_moe_out, d_work_ctr + b,
                            H, b * 5, 5, H, 0, true);
                    }
                };
                auto run_p13e_in = [&](int num_bands, int sms, bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    const int tpb = 20 / num_bands;
                    for (int b = 0; b < num_bands; ++b) {
                        rt_prefill_moe_w2_p13e_kernel<128, true><<<sms, 512, 65536, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, nullptr, d_ticket, d_moe_out, d_work_ctr + b,
                            H, b * tpb, tpb, H, 0, sh_in, 0);
                    }
                };
                auto run_p13e_cyc = [&](int num_bands, int sms, bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    const int tpb = 20 / num_bands;
                    for (int b = 0; b < num_bands; ++b) {
                        rt_prefill_moe_w2_p13e_kernel<128, false><<<sms, 512, 65536, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, d_band_buf, d_ticket, d_moe_out, d_work_ctr + b,
                            H, b * tpb, tpb, H, 0, sh_in, 0);
                    }
                };
                auto run_gemm_only = [&]() {
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    probe_w2_xray_kernel<128><<<sm_count, 512, 65536, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, d_ticket, d_moe_out, d_work_ctr,
                        H, 0, 20, H, 0, 20, 0);
                };

                // Strict 0-ULP parity check with NON-ZERO shared_in_band initial values!
                std::vector<float> init_sh(static_cast<size_t>(M) * H);
                for (size_t i = 0; i < init_sh.size(); ++i) init_sh[i] = static_cast<float>(static_cast<int>((i * 17u) & 31u) - 16) * 0.0625f;
                std::vector<uint32_t> out_ref(static_cast<size_t>(M) * H), out_in(static_cast<size_t>(M) * H), out_cyc(static_cast<size_t>(M) * H);

                CUDA_CHECK(cudaMemcpyAsync(d_moe_out, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                run_ref_4b();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(out_ref.data(), d_moe_out, out_ref.size() * 4, cudaMemcpyDeviceToHost));

                CUDA_CHECK(cudaMemcpyAsync(d_moe_out, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                run_p13e_in(1, sm_count, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(out_in.data(), d_moe_out, out_in.size() * 4, cudaMemcpyDeviceToHost));

                CUDA_CHECK(cudaMemcpyAsync(d_moe_out, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                run_p13e_cyc(1, sm_count, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(out_cyc.data(), d_moe_out, out_cyc.size() * 4, cudaMemcpyDeviceToHost));

                size_t d_in = 0, d_cyc = 0;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    if (out_ref[i] != out_in[i]) ++d_in;
                    if (out_ref[i] != out_cyc[i]) ++d_cyc;
                }
                total_ulp_diffs += d_in + d_cyc;

                float t_ref32   = time_cold([&]() { run_ref_32(); }, 1, 5);
                float t_ref4b   = time_cold([&]() { run_ref_4b(); }, 1, 5);
                float t_in1b    = time_cold([&]() { run_p13e_in(1, sm_count, true); }, 1, 5);
                float t_cyc1b   = time_cold([&]() { run_p13e_cyc(1, sm_count, true); }, 1, 5);
                float t_cyc_sh0 = time_cold([&]() { run_p13e_cyc(1, sm_count, false); }, 1, 5);
                float t_44sm    = time_cold([&]() { run_p13e_cyc(4, sm_count - 4, true); }, 1, 5);
                float t_gemm    = time_cold([&]() { run_gemm_only(); }, 1, 5);

                const double gflops = 2.0 * static_cast<double>(M) * TOPK * H * I / 1e9;
                const float best_p13e = std::min(t_in1b, t_cyc1b);
                const float d20 = (best_p13e - t_ref32) * 20.0f;
                const float d40 = (best_p13e - t_ref32) * 40.0f;
                printf("%5d %-4s | %5.2f / %5.2f | %6.2f  %5.2f  %6.2f  %5.2f | %6.2f    | %5.1f -> %5.1f TF | %+6.1f / %+6.1f | %zu / %zu\n",
                       M, zipf ? "Zipf" : "Unif", t_ref32, t_ref4b, t_in1b, t_cyc1b, t_cyc_sh0, t_44sm, t_gemm,
                       gflops / t_ref32, gflops / best_p13e, d20, d40, d_in, d_cyc);
                fflush(stdout);
            }
        }

        // Extra 0-ULP edge checks: M_TILE=64 + raw scales (s2_offs=nullptr) + separate shared_out!
        {
            const int M = 4096;
            auto rc64 = build_routing(M, 64, true, 7777u);
            const int pairs = M * TOPK;
            CUDA_CHECK(cudaMemcpy(d_active_exp,  rc64.active_exp.data(),  E * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_expert_offs, rc64.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_expert_rows, rc64.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pair_slot,   rc64.pair_slot.data(),   pairs, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tile_ei,     rc64.tile_ei.data(),     rc64.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tile_moff,   rc64.tile_moff.data(),   rc64.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_num_tiles,   &rc64.num_tiles,         sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t)));

            std::vector<float> h_sh(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = static_cast<float>(static_cast<int>((i * 13u) & 31u) - 16) * 0.125f;
            CUDA_CHECK(cudaMemcpy(d_sh_sep, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));

            std::vector<uint32_t> o_ref(static_cast<size_t>(M) * H), o_p13e(static_cast<size_t>(M) * H);
            CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
            for (int b = 0; b < 4; ++b) {
                rt_prefill_moe_w2_c4_opt_kernel<64, true><<<sm_count, 512, 49152, stream>>>(
                    d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                    d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                    d_w2_ptrs, d_raw_ptrs, nullptr, d_sh_sep, nullptr, d_ticket, d_moe_out, d_work_ctr + b,
                    H, b * 5, 5, H, 0, false);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(o_ref.data(), d_moe_out, o_ref.size() * 4, cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
            rt_prefill_moe_w2_p13e_kernel<64, false><<<sm_count, 512, 49152, stream>>>(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_raw_ptrs, nullptr, d_sh_sep, d_band_buf, d_ticket, d_moe_out, d_work_ctr,
                H, 0, 20, H, 0, false, 0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(o_p13e.data(), d_moe_out, o_p13e.size() * 4, cudaMemcpyDeviceToHost));

            size_t d_edge = 0;
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_p13e[i]) ++d_edge;
            total_ulp_diffs += d_edge;
            printf("Extra 0-ULP edge verify (M=4096 Zipf, M_TILE=64, raw scales, separate shared_out): diffs=%zu\n", d_edge);
        }

        // ====================================================================
        // PART C: Concurrent 4-CTA comm_stream_ Overlap Proof (48 SMs vs 44 SMs @ M=8192)
        // ====================================================================
        printf("\n--- PART C: Concurrent 4-CTA comm_stream_ Co-Schedule Proof (M=8192, 16 MB Ring Step) ---\n");
        {
            const int M = 8192;
            auto rc = build_routing(M, 128, false, 2026u + M);
            const int pairs = M * TOPK;
            CUDA_CHECK(cudaMemcpy(d_active_exp,  rc.active_exp.data(),  E * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_expert_offs, rc.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_expert_rows, rc.expert_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pair_slot,   rc.pair_slot.data(),   pairs, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tile_ei,     rc.tile_ei.data(),     rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tile_moff,   rc.tile_moff.data(),   rc.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_num_tiles,   &rc.num_tiles,         sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t)));

            cudaStream_t comm_stream = nullptr;
            int lp = 0, hp = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lp, &hp));
            CUDA_CHECK(cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, hp));

            const size_t comm_f4 = (16u * 1024u * 1024u) / 16u; // 16 MB read+read+write ring reduce step
            constexpr size_t comm_smem = 32768u; // Realistic 32 KB ring staging SMEM (cannot co-reside on an SM running 72 KB W2!)
            float t_comm_solo = time_cold([&]() {
                comm_ring_4cta_probe_kernel<<<4, 128, comm_smem, stream>>>(
                    reinterpret_cast<const float4*>(d_band_buf), reinterpret_cast<float4*>(d_sh_sep), comm_f4);
            }, 1, 5);
            printf("Solo 4-CTA comm_ring step (16 MB RMW, 32 KB staging SMEM): %.3f ms\n", t_comm_solo);

            for (int w2_sms : {sm_count, sm_count - 4, sm_count - 8}) {
                cudaEvent_t w0, w1, c0, c1, kick;
                CUDA_CHECK(cudaEventCreate(&w0)); CUDA_CHECK(cudaEventCreate(&w1));
                CUDA_CHECK(cudaEventCreate(&c0)); CUDA_CHECK(cudaEventCreate(&c1));
                CUDA_CHECK(cudaEventCreate(&kick));
                std::vector<float> w_ts, c_ts, tot_ts;
                for (int it = 0; it < 5; ++it) {
                    flush_l2(500u + it);
                    CUDA_CHECK(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
                    CUDA_CHECK(cudaEventRecord(w0, stream));
                    CUDA_CHECK(cudaEventRecord(kick, stream));
                    rt_prefill_moe_w2_p13e_kernel<128, false><<<w2_sms, 512, 65536, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, nullptr, d_band_buf, d_ticket, d_moe_out, d_work_ctr,
                        H, 0, 5, H, 0, true, 0);
                    CUDA_CHECK(cudaEventRecord(w1, stream));

                    CUDA_CHECK(cudaStreamWaitEvent(comm_stream, kick, 0));
                    CUDA_CHECK(cudaEventRecord(c0, comm_stream));
                    comm_ring_4cta_probe_kernel<<<4, 128, comm_smem, comm_stream>>>(
                        reinterpret_cast<const float4*>(d_band_buf + 8u * 1024u * 1024u),
                        reinterpret_cast<float4*>(d_sh_sep), comm_f4);
                    CUDA_CHECK(cudaEventRecord(c1, comm_stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                    float tw = 0.0f, tc = 0.0f, ttot = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&tw, w0, w1));
                    CUDA_CHECK(cudaEventElapsedTime(&tc, c0, c1));
                    CUDA_CHECK(cudaEventElapsedTime(&ttot, w0, (tc > tw) ? c1 : w1));
                    w_ts.push_back(tw); c_ts.push_back(tc); tot_ts.push_back(ttot);
                }
                std::sort(w_ts.begin(), w_ts.end());
                std::sort(c_ts.begin(), c_ts.end());
                std::sort(tot_ts.begin(), tot_ts.end());
                printf("W2=%2d SMs (free=%d SMs) | Band0 W2=%.3f ms | 4-CTA comm_stream=%.3f ms | Wall=%.3f ms (vs serial %.3f ms)\n",
                       w2_sms, sm_count - w2_sms, w_ts[2], c_ts[2], tot_ts[2], w_ts[2] + t_comm_solo);
                CUDA_CHECK(cudaEventDestroy(w0)); CUDA_CHECK(cudaEventDestroy(w1));
                CUDA_CHECK(cudaEventDestroy(c0)); CUDA_CHECK(cudaEventDestroy(c1));
                CUDA_CHECK(cudaEventDestroy(kick));
            }
            CUDA_CHECK(cudaStreamDestroy(comm_stream));
        }

        CUDA_CHECK(cudaFree(d_w2_slab)); CUDA_CHECK(cudaFree(d_s2_slab)); CUDA_CHECK(cudaFree(d_raw_slab)); CUDA_CHECK(cudaFree(d_o2_slab));
        CUDA_CHECK(cudaFree(d_w2_ptrs)); CUDA_CHECK(cudaFree(d_s2_ptrs)); CUDA_CHECK(cudaFree(d_raw_ptrs)); CUDA_CHECK(cudaFree(d_o2_ptrs));
        CUDA_CHECK(cudaFree(d_act_fp8)); CUDA_CHECK(cudaFree(d_act_sc)); CUDA_CHECK(cudaFree(d_pair_slot));
        CUDA_CHECK(cudaFree(d_active_exp)); CUDA_CHECK(cudaFree(d_expert_offs)); CUDA_CHECK(cudaFree(d_expert_rows));
        CUDA_CHECK(cudaFree(d_tile_ei)); CUDA_CHECK(cudaFree(d_tile_moff)); CUDA_CHECK(cudaFree(d_num_tiles));
        CUDA_CHECK(cudaFree(d_moe_out)); CUDA_CHECK(cudaFree(d_band_buf)); CUDA_CHECK(cudaFree(d_sh_sep));
        CUDA_CHECK(cudaFree(d_ticket)); CUDA_CHECK(cudaFree(d_work_ctr));
    }

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== SUMMARY: total_ulp_diffs = %zu (%s) ===\n",
           total_ulp_diffs, (total_ulp_diffs == 0) ? "0-ULP BIT-EXACT PASS" : "FAIL");
    return (total_ulp_diffs == 0) ? 0 : 1;
}

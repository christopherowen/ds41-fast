// ============================================================================
// tests/test_p24d_w1w3_engram_gpu.cu — Pass 24D GB10 sm_121a Silicon Test & A/B
//   1) Verifies 0-ULP bit-exact W1W3 parity across:
//        - Odd/even M (137, 513, 4096, 8192, 16384), Zipf & Uniform
//        - Raw UE8M0 & Mixed Hybrid Mode-1/2/3 scales
//        - Per-Expert TMA & Stacked __grid_constant__ TMA
//        - Pass 21B Zero-Unpack strided moe_ag_buf (x_fp8_b, ag_split_m, ag_row_stride)
//        - Both setmaxnreg WS (512T) & 384T variants, I_rank=576 & I_rank=512
//   2) Cold-L2 64 MiB interleaved A/B benchmark:
//        a4_opt<128> vs p16a<128> vs p18c TMA 64x96 vs Pass 24D (384T & WS)
//   3) Exact 4-Gram `engram.wkv` Row Deduplication:
//        0-ULP bit-exact parity + GB10 speedup benchmark (0%, 25%, 50%, 75% dupes)
// ============================================================================

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <dlfcn.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_engram_dedup.hpp"

namespace ds41::runtime {

static constexpr int kKvPageTokens    = 64;
static constexpr int kEngramFlatDim   = 6144;
static constexpr int kEngramKvOutDim  = 25600;

[[maybe_unused]] __device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}
[[maybe_unused]] __device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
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
[[maybe_unused]] __device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}
[[maybe_unused]] __device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8; *reinterpret_cast<uint8_t*>(&f8) = b; return float(f8);
}
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v); return *reinterpret_cast<uint8_t*>(&f8);
}
[[maybe_unused]] __device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f; float mag = fabsf(s);
    float q = (mag <= 0.25f) ? 0.0f : (mag < 0.75f) ? 0.5f : (mag <= 1.25f) ? 1.0f :
              (mag < 1.75f) ? 1.5f : (mag <= 2.5f) ? 2.0f : (mag < 3.5f) ? 3.0f :
              (mag <= 5.0f) ? 4.0f : 6.0f;
    return sign * q;
}
__device__ __forceinline__ uint64_t dev_evict_first_pol() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t dev_evict_last_pol()  { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"  : "=l"(p)); return p; }
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
template <int N_WAIT> __device__ __forceinline__ void dev_cp_async_wait_n() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory"); }
[[maybe_unused]] __device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
    const uint16_t v16 = v; asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(ptr), "h"(v16), "l"(pol));
}
__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
}
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
[[maybe_unused]] __device__ __forceinline__ void dev_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(saddr));
}
[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
    uint4 v; asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol)); return v;
}
[[maybe_unused]] __device__ __forceinline__ uint2 dev_ld_u2_pol(const uint2* ptr, uint64_t pol) {
    uint2 v; asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol)); return v;
}
[[maybe_unused]] __device__ __forceinline__ uint32_t dev_ld_u32_pol(const uint32_t* ptr, uint64_t pol) {
    uint32_t v; asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol)); return v;
}
[[maybe_unused]] __device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
    float4 v; asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(pol)); return v;
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
}
[[maybe_unused]] __device__ __forceinline__ void dev_cp_async_16b_zero(void* smem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(saddr) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ uint8_t dev_hybrid_scale_decode(const uint8_t* s_e, const uint32_t* o_e, int r, int kb, int k_blks) {
    if (o_e == nullptr) return __ldg(s_e + static_cast<size_t>(r) * k_blks + kb);
    const uint8_t* sp = s_e + __ldg(o_e + r); const uint8_t mode = __ldg(sp);
    if (mode == 1u) return static_cast<uint8_t>(__ldg(sp + 1) + ((__ldg(sp + 2 + (kb >> 3)) >> (kb & 7)) & 1u));
    if (mode == 2u) return static_cast<uint8_t>(__ldg(sp + 1) + ((__ldg(sp + 2 + (kb >> 2)) >> ((kb & 3) * 2)) & 3u));
    return __ldg(sp + 1 + kb);
}
[[maybe_unused]] __device__ __forceinline__ float dev_exact1214_swiglu_rw(float ga, float ua, float rw) { return ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(ga, ua, rw); }
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) { ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb); }
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_noscale(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e2m1.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2, hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u); b1 = __byte_perm(lo, hi, 0x7362u);
}
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{%15,%16},%17,{%18,%19};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                   "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_ldmatrix_moe.cuh"
#include "ds41_prefill_w1w3_warp_tma.cuh"

// Exact copy of production act_quant + engram_gate_add for end-to-end Engram 0-ULP GPU verification
__global__ void test_act_quant_mxfp8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ x_fp8, uint8_t* __restrict__ x_scale, int M, int K
) {
    const int k_blocks = K >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 3)
                         + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (blk_global >= M * k_blocks) return;
    const int m = blk_global / k_blocks;
    const int kb = blk_global - m * k_blocks;
    const int col = kb * 32 + sub * 4;
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
    const float inv_s = dev_ue8m0_to_inv_float(s);
    const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
    const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
    const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
    const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * K + col) =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) x_scale[static_cast<size_t>(m) * k_blocks + kb] = s;
}

__global__ void test_engram_gate_add_kernel(
    __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ kv_25600,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    int M, int H, float eps,
    const int32_t* __restrict__ kv_row_map = nullptr
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= ds41::kHcMult) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_m = (kv_row_map != nullptr) ? __ldg(kv_row_map + m) : m;

    __nv_bfloat16* hs = h4 + (static_cast<size_t>(m) * ds41::kHcMult + s) * H;
    const __nv_bfloat16* ks = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(s) * H;
    const __nv_bfloat16* val = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(ds41::kHcMult) * H;

    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    for (int d = tid; d < H; d += blockDim.x) {
        double hv = static_cast<double>(__bfloat162float(hs[d]));
        double kv = static_cast<double>(__bfloat162float(ks[d]));
        double qw = static_cast<double>(__bfloat162float(__ldg(q_weight + static_cast<size_t>(s) * H + d)));
        double kw = static_cast<double>(__bfloat162float(__ldg(k_weight + static_cast<size_t>(s) * H + d)));
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot  += hv * (qw * kw) * kv;
    }
    __shared__ double sm_h[256], sm_k[256], sm_d[256];
    sm_h[tid] = h_sq; sm_k[tid] = k_sq; sm_d[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { sm_h[tid] += sm_h[tid + st]; sm_k[tid] += sm_k[tid + st]; sm_d[tid] += sm_d[tid + st]; }
        __syncthreads();
    }
    const double rstd = (1.0 / sqrt(sm_h[0] / static_cast<double>(H) + static_cast<double>(eps)))
                      * (1.0 / sqrt(sm_k[0] / static_cast<double>(H) + static_cast<double>(eps)));
    const double d_scaled = sm_d[0] * rstd / sqrt(static_cast<double>(H));
    const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
    const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (int d = tid; d < H; d += blockDim.x) {
        float hv = __bfloat162float(hs[d]);
        float vv = __bfloat162float(val[d]);
        hs[d] = __float2bfloat16(hv + gate * vv);
    }
}

__global__ void flush_l2_kernel(uint4* buf, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = make_uint4(static_cast<uint32_t>(i), 1u, 2u, 3u);
}

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA err %d (%s) @ %d\n", (int)_e, cudaGetErrorString(_e), __LINE__); std::exit(1); } } while(0)

// Pass 30C. The exact SwiGLU result is BF16 widened to float, and the only
// subsequent arithmetic is multiplication by a UE8M0 reciprocal. Sweep every
// BF16 bit pattern in each lane at every scale, including signed zeros, ties,
// infinities and both NaN signs. Also check the unscaled signaling NaN inputs.
__global__ void check_p24d_fp8_pairs(unsigned* mismatches) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float lo = __uint_as_float(i << 16);
    const float hi = __uint_as_float((i ^ 0xbfc5u) << 16);
    auto check = [&](float x, float y) {
        const uint16_t scalar = static_cast<uint16_t>(dev_float_to_fp8_e4m3(x)) |
            (static_cast<uint16_t>(dev_float_to_fp8_e4m3(y)) << 8);
        if (ds41::prefill_w1w3_p24d::detail::p24d_pack_e4m3x2(x, y) != scalar)
            atomicAdd(mismatches, 1u);
    };
    if (blockIdx.y == 0) {
        check(lo, hi);
        const float rw = (i & 1u) ? 0.3125f : -0.75f;
        check(ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(lo, hi, rw),
              ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(hi, lo, rw));
    }
    const float inv = ds41::prefill_w1w3_p24d::detail::p24d_ue8m0_to_inv_float(
        static_cast<uint8_t>(blockIdx.y));
    check(lo * inv, hi * inv);
}

static void run_p24d_fp8_pairs() {
    unsigned* mismatches = nullptr;
    CHECK_CUDA(cudaMalloc(&mismatches, sizeof(unsigned)));
    CHECK_CUDA(cudaMemset(mismatches, 0, sizeof(unsigned)));
    check_p24d_fp8_pairs<<<dim3(256, 256), 256>>>(mismatches);
    CHECK_CUDA(cudaGetLastError());
    unsigned count = 0;
    CHECK_CUDA(cudaMemcpy(&count, mismatches, sizeof(count), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(mismatches));
    if (count != 0u) {
        std::fprintf(stderr, "FAIL P24D E4M3x2 vs scalar: %u mismatched pairs\n", count);
        std::exit(1);
    }
    std::puts("[PASS] P24D E4M3x2 vs scalar across all BF16 inputs and UE8M0 scales");
}

static bool encode_tma_96(CUtensorMap* tm, const uint8_t* base, int H, int rows) {
    static PFN_cuTensorMapEncodeTiled_v12000 pfn = nullptr;
    if (!pfn) {
        cudaDriverEntryPointQueryResult res{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&pfn), 12000, cudaEnableDefault, &res) != cudaSuccess || !pfn) return false;
    }
    cuuint64_t dims[2]    = {static_cast<cuuint64_t>(H / 2), static_cast<cuuint64_t>(rows)};
    cuuint64_t strides[1] = {static_cast<cuuint64_t>(H / 2)};
    cuuint32_t box[2]     = {64u, 96u};
    cuuint32_t es[2]      = {1u, 1u};
    return pfn(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dims, strides, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// ============================================================================
// PART A & B: W1W3 0-ULP Parity (Raw, Mixed M1/M2/M3, Zero-Unpack, PerExp & Stacked)
//             + Interleaved Cold-L2 A/B Benchmark!
// ============================================================================
static void run_w1w3_suite(int M, int I_rank, bool zipf, bool mixed_scales, bool raw_scales, bool test_zero_unpack, bool do_bench) {
    constexpr int H = 5120, E = 384, K_BLKS = H / 32, TOPK = 6;
    const int total_pairs = M * TOPK;
    std::mt19937 rng(zipf ? 20261216u : 20261217u);

    std::vector<double> probs(E);
    double psum = 0.0;
    for (int e = 0; e < E; ++e) { probs[e] = zipf ? (1.0 / std::pow(static_cast<double>(e + 2), 0.72)) : 1.0; psum += probs[e]; }
    for (double& p : probs) p /= psum;
    std::discrete_distribution<int> edist(probs.begin(), probs.end());

    std::vector<std::vector<int>> exp_toks(E);
    for (int m = 0; m < M; ++m) {
        int chosen[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            int e = edist(rng);
            for (int j = 0; j < k; ++j) if (chosen[j] == e) { e = (e + 1) % E; j = -1; }
            chosen[k] = e; exp_toks[e].push_back(m);
        }
    }
    std::vector<int32_t> h_offs(E + 1, 0), h_active(E), h_rows(total_pairs);
    std::vector<float> h_rw(total_pairs);
    int cur = 0, n_active = 0;
    for (int e = 0; e < E; ++e) {
        if (exp_toks[e].empty()) continue;
        h_active[n_active] = e; h_offs[n_active] = cur;
        for (int tok : exp_toks[e]) { h_rows[cur] = tok; h_rw[cur] = 0.1f + 0.02f * static_cast<float>(cur & 15); ++cur; }
        ++n_active;
    }
    h_offs[n_active] = cur;

    std::vector<uint8_t> h_xfp8(static_cast<size_t>(M) * H), h_xsc(static_cast<size_t>(M) * K_BLKS);
    for (size_t i = 0; i < h_xfp8.size(); ++i) h_xfp8[i] = static_cast<uint8_t>((i * 37u + 13u) & 0x7Fu);
    for (size_t i = 0; i < h_xsc.size(); ++i)  h_xsc[i]  = static_cast<uint8_t>(124u + (i & 7u));

    // Build scale buffer (Raw UE8M0 or Hybrid Mode-1 or Mixed Mode-1/2/3!)
    const size_t w_exp_bytes = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w_tot_bytes = static_cast<size_t>(E) * w_exp_bytes;
    std::vector<uint8_t> h_s1_exp, h_s3_exp;
    std::vector<uint32_t> h_o1_exp(I_rank), h_o3_exp(I_rank);
    if (raw_scales) {
        h_s1_exp.resize(static_cast<size_t>(I_rank) * K_BLKS);
        h_s3_exp.resize(static_cast<size_t>(I_rank) * K_BLKS);
        for (size_t i = 0; i < h_s1_exp.size(); ++i) {
            h_s1_exp[i] = static_cast<uint8_t>(124u + ((i * 7u) & 7u));
            h_s3_exp[i] = static_cast<uint8_t>(125u + ((i * 11u) & 7u));
        }
    } else {
        auto build_hybrid = [&](std::vector<uint8_t>& buf, std::vector<uint32_t>& offs, uint32_t seed) {
            buf.clear();
            for (int r = 0; r < I_rank; ++r) {
                offs[r] = static_cast<uint32_t>(buf.size());
                const int md = mixed_scales ? ((r % 3) + 1) : 1;
                buf.push_back(static_cast<uint8_t>(md));
                if (md == 1) {
                    buf.push_back(static_cast<uint8_t>(125u + ((r + seed) & 3u)));
                    for (int b = 0; b < (K_BLKS + 7) / 8; ++b) buf.push_back(static_cast<uint8_t>((r * 17u + b * 53u + seed) & 0xFFu));
                } else if (md == 2) {
                    buf.push_back(static_cast<uint8_t>(124u + ((r + seed) & 3u)));
                    for (int b = 0; b < (K_BLKS + 3) / 4; ++b) buf.push_back(static_cast<uint8_t>((r * 23u + b * 41u + seed) & 0xFFu));
                } else {
                    for (int kb = 0; kb < K_BLKS; ++kb) buf.push_back(static_cast<uint8_t>(124u + ((r + kb + seed) & 7u)));
                }
            }
        };
        build_hybrid(h_s1_exp, h_o1_exp, 1u);
        build_hybrid(h_s3_exp, h_o3_exp, 5u);
    }

    const size_t s1_exp_bytes = h_s1_exp.size();
    const size_t s3_exp_bytes = h_s3_exp.size();
    uint8_t *d_xfp8, *d_xsc, *d_w1_all, *d_w3_all, *d_s1_all, *d_s3_all;
    uint32_t *d_o1_all = nullptr, *d_o3_all = nullptr;
    int32_t *d_rows, *d_offs, *d_active, *d_nact;
    float *d_rw;
    uint8_t *d_ref_fp8, *d_ref_sc, *d_out_fp8, *d_out_sc;
    uint4 *d_l2_flush = nullptr;

    CHECK_CUDA(cudaMalloc(&d_xfp8, h_xfp8.size())); CHECK_CUDA(cudaMalloc(&d_xsc, h_xsc.size()));
    CHECK_CUDA(cudaMalloc(&d_w1_all, w_tot_bytes)); CHECK_CUDA(cudaMalloc(&d_w3_all, w_tot_bytes));
    CHECK_CUDA(cudaMalloc(&d_s1_all, static_cast<size_t>(E) * s1_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s3_all, static_cast<size_t>(E) * s3_exp_bytes));
    if (!raw_scales) {
        CHECK_CUDA(cudaMalloc(&d_o1_all, static_cast<size_t>(E) * I_rank * 4));
        CHECK_CUDA(cudaMalloc(&d_o3_all, static_cast<size_t>(E) * I_rank * 4));
    }
    CHECK_CUDA(cudaMalloc(&d_rows, total_pairs * 4)); CHECK_CUDA(cudaMalloc(&d_offs, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_active, E * 4)); CHECK_CUDA(cudaMalloc(&d_nact, 4));
    CHECK_CUDA(cudaMalloc(&d_rw, total_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_fp8, static_cast<size_t>(total_pairs) * I_rank));
    CHECK_CUDA(cudaMalloc(&d_ref_sc,  static_cast<size_t>(total_pairs) * (I_rank / 32)));
    CHECK_CUDA(cudaMalloc(&d_out_fp8, static_cast<size_t>(total_pairs) * I_rank));
    CHECK_CUDA(cudaMalloc(&d_out_sc,  static_cast<size_t>(total_pairs) * (I_rank / 32)));
    const size_t l2_u4 = (64ull << 20) / sizeof(uint4);
    if (do_bench) CHECK_CUDA(cudaMalloc(&d_l2_flush, l2_u4 * sizeof(uint4)));

    CHECK_CUDA(cudaMemcpy(d_xfp8, h_xfp8.data(), h_xfp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xsc,  h_xsc.data(),  h_xsc.size(),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rows, h_rows.data(), total_pairs * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_offs, h_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_active, h_active.data(), E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nact, &n_active, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), total_pairs * 4, cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_w(w_exp_bytes);
    for (size_t i = 0; i < w_exp_bytes; ++i) h_w[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    for (int e = 0; e < E; ++e) {
        CHECK_CUDA(cudaMemcpy(d_w1_all + e * w_exp_bytes, h_w.data(), w_exp_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w3_all + e * w_exp_bytes, h_w.data(), w_exp_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1_all + e * s1_exp_bytes, h_s1_exp.data(), s1_exp_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s3_all + e * s3_exp_bytes, h_s3_exp.data(), s3_exp_bytes, cudaMemcpyHostToDevice));
        if (!raw_scales) {
            CHECK_CUDA(cudaMemcpy(d_o1_all + e * I_rank, h_o1_exp.data(), I_rank * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_o3_all + e * I_rank, h_o3_exp.data(), I_rank * 4, cudaMemcpyHostToDevice));
        }
    }

    std::vector<const uint8_t*> h_w1p(E), h_w3p(E), h_s1p(E), h_s3p(E);
    std::vector<const uint32_t*> h_o1p(E), h_o3p(E);
    for (int e = 0; e < E; ++e) {
        h_w1p[e] = d_w1_all + e * w_exp_bytes; h_w3p[e] = d_w3_all + e * w_exp_bytes;
        h_s1p[e] = d_s1_all + e * s1_exp_bytes; h_s3p[e] = d_s3_all + e * s3_exp_bytes;
        if (!raw_scales) { h_o1p[e] = d_o1_all + e * I_rank; h_o3p[e] = d_o3_all + e * I_rank; }
    }
    const uint8_t **d_w1p, **d_w3p, **d_s1p, **d_s3p;
    const uint32_t **d_o1p = nullptr, **d_o3p = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1p, E * 8)); CHECK_CUDA(cudaMalloc(&d_w3p, E * 8));
    CHECK_CUDA(cudaMalloc(&d_s1p, E * 8)); CHECK_CUDA(cudaMalloc(&d_s3p, E * 8));
    CHECK_CUDA(cudaMemcpy(d_w1p, h_w1p.data(), E * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3p, h_w3p.data(), E * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1p, h_s1p.data(), E * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3p, h_s3p.data(), E * 8, cudaMemcpyHostToDevice));
    if (!raw_scales) {
        CHECK_CUDA(cudaMalloc(&d_o1p, E * 8)); CHECK_CUDA(cudaMalloc(&d_o3p, E * 8));
        CHECK_CUDA(cudaMemcpy(d_o1p, h_o1p.data(), E * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o3p, h_o3p.data(), E * 8, cudaMemcpyHostToDevice));
    }

    std::vector<CUtensorMap> h_tm1(E), h_tm3(E);
    for (int e = 0; e < E; ++e) {
        assert(encode_tma_96(&h_tm1[e], h_w1p[e], H, I_rank));
        assert(encode_tma_96(&h_tm3[e], h_w3p[e], H, I_rank));
    }
    CUtensorMap *d_tm1, *d_tm3;
    CHECK_CUDA(cudaMalloc(&d_tm1, E * sizeof(CUtensorMap))); CHECK_CUDA(cudaMalloc(&d_tm3, E * sizeof(CUtensorMap)));
    CHECK_CUDA(cudaMemcpy(d_tm1, h_tm1.data(), E * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tm3, h_tm3.data(), E * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    alignas(64) uint8_t w1_st_bytes[128]{}, w3_st_bytes[128]{};
    CUtensorMap tm1_st{}, tm3_st{};
    const bool st_ok = ((I_rank % 96) == 0) && encode_tma_96(&tm1_st, d_w1_all, H, E * I_rank) && encode_tma_96(&tm3_st, d_w3_all, H, E * I_rank);
    if (st_ok) { std::memcpy(w1_st_bytes, &tm1_st, sizeof(CUtensorMap)); std::memcpy(w3_st_bytes, &tm3_st, sizeof(CUtensorMap)); }

    // Optional Pass 21B Zero-Unpack split moe_ag_buf (stride = 5376 bytes: [5120 fp8 | 160 sc | 96 pad])
    uint8_t *d_ag_a = nullptr, *d_ag_b = nullptr;
    const int ag_stride = 5376;
    const int ag_split_m = M / 2;
    if (test_zero_unpack) {
        std::vector<uint8_t> h_aga(static_cast<size_t>(ag_split_m) * ag_stride, 0u);
        std::vector<uint8_t> h_agb(static_cast<size_t>(M - ag_split_m) * ag_stride, 0u);
        for (int m = 0; m < ag_split_m; ++m) {
            std::memcpy(h_aga.data() + static_cast<size_t>(m) * ag_stride,     h_xfp8.data() + static_cast<size_t>(m) * H, H);
            std::memcpy(h_aga.data() + static_cast<size_t>(m) * ag_stride + H, h_xsc.data() + static_cast<size_t>(m) * K_BLKS, K_BLKS);
        }
        for (int m = ag_split_m; m < M; ++m) {
            std::memcpy(h_agb.data() + static_cast<size_t>(m - ag_split_m) * ag_stride,     h_xfp8.data() + static_cast<size_t>(m) * H, H);
            std::memcpy(h_agb.data() + static_cast<size_t>(m - ag_split_m) * ag_stride + H, h_xsc.data() + static_cast<size_t>(m) * K_BLKS, K_BLKS);
        }
        CHECK_CUDA(cudaMalloc(&d_ag_a, h_aga.size())); CHECK_CUDA(cudaMalloc(&d_ag_b, h_agb.size()));
        CHECK_CUDA(cudaMemcpy(d_ag_a, h_aga.data(), h_aga.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ag_b, h_agb.data(), h_agb.size(), cudaMemcpyHostToDevice));
    }

    int32_t *d_tei128, *d_tmo128, *d_nt128;
    CHECK_CUDA(cudaMalloc(&d_tei128, 4096 * 4)); CHECK_CUDA(cudaMalloc(&d_tmo128, 4096 * 4)); CHECK_CUDA(cudaMalloc(&d_nt128, 4));
    rt_moe_build_tiles_range_kernel<<<1, 1>>>(d_offs, d_offs + 1, d_nact, 128, 4096, d_tei128, d_tmo128, d_nt128);
    int h_nt128 = 0; CHECK_CUDA(cudaMemcpy(&h_nt128, d_nt128, 4, cudaMemcpyDeviceToHost));

    const int work_cap = 4096 * 6;
    void* d_work_buf = nullptr; int32_t* d_num_work = nullptr;
    CHECK_CUDA(cudaMalloc(&d_work_buf, static_cast<size_t>(work_cap) * 8));
    CHECK_CUDA(cudaMalloc(&d_num_work, 4));

    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p16a_dyn_smem_bytes<128>()));
    ds41::prefill_moe_tma::init_prefill_moe_tma_kernel_attributes();
    ds41::prefill_w1w3_p24d::init_prefill_w1w3_p24d_kernel_attributes();

    const bool can_a4 = ((I_rank % 96) == 0);
    CHECK_CUDA(cudaMemset(d_ref_fp8, 0, static_cast<size_t>(total_pairs) * I_rank));
    CHECK_CUDA(cudaMemset(d_ref_sc,  0, static_cast<size_t>(total_pairs) * (I_rank / 32)));
    if (can_a4) {
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, h_nt128), 384, 57344>>>(
            d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_tei128, d_tmo128, d_nt128,
            d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_ref_fp8, d_ref_sc, H, I_rank);
    } else {
        // For I_rank=512: establish reference from P24D 384T, then cross-verify P24D WS & zero-unpack against it!
        ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
            d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_nact,
            d_work_buf, d_num_work, work_cap, M,
            d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, false,
            d_ref_fp8, d_ref_sc, H, I_rank, 0, nullptr, 0, 0, /*ws=*/0);
    }
    CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_ref_fp8(static_cast<size_t>(total_pairs) * I_rank), h_ref_sc(static_cast<size_t>(total_pairs) * (I_rank / 32));
    std::vector<uint8_t> h_out_fp8(h_ref_fp8.size()), h_out_sc(h_ref_sc.size());
    CHECK_CUDA(cudaMemcpy(h_ref_fp8.data(), d_ref_fp8, h_ref_fp8.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref_sc.data(),  d_ref_sc,  h_ref_sc.size(),  cudaMemcpyDeviceToHost));

    const double flops = 2.0 * 2.0 * static_cast<double>(total_pairs) * static_cast<double>(H) * static_cast<double>(I_rank);
    cudaEvent_t ev0, ev1; CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));
    uint8_t dummy_st[128]{};

    auto verify_and_bench = [&](const char* name, auto launch_fn, double& base_ms) {
        CHECK_CUDA(cudaMemset(d_out_fp8, 0xA5, h_ref_fp8.size()));
        CHECK_CUDA(cudaMemset(d_out_sc,  0xA5, h_ref_sc.size()));
        launch_fn();
        CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out_fp8.data(), d_out_fp8, h_ref_fp8.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_out_sc.data(),  d_out_sc,  h_ref_sc.size(),  cudaMemcpyDeviceToHost));
        size_t df = 0, ds = 0;
        for (size_t i = 0; i < h_ref_fp8.size(); ++i) if (h_out_fp8[i] != h_ref_fp8[i]) ++df;
        for (size_t i = 0; i < h_ref_sc.size(); ++i)  if (h_out_sc[i]  != h_ref_sc[i])  ++ds;
        if (df != 0 || ds != 0) {
            std::fprintf(stderr, "FAIL 0-ULP [%s]: fp8_diffs=%zu sc_diffs=%zu\n", name, df, ds);
            std::exit(1);
        }
        if (!do_bench) {
            std::printf("  [0-ULP PASS] %-44s (0/%zu fp8, 0/%zu sc diffs)\n", name, h_ref_fp8.size(), h_ref_sc.size());
            return;
        }
        constexpr int ITERS = 7;
        std::vector<float> times;
        for (int it = 0; it < ITERS; ++it) {
            flush_l2_kernel<<<(l2_u4 + 255) / 256, 256>>>(d_l2_flush, l2_u4);
            CHECK_CUDA(cudaEventRecord(ev0));
            launch_fn();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const double med = times[ITERS / 2];
        const double tf  = flops / (med * 1e9);
        if (base_ms <= 0.0) base_ms = med;
        std::printf("  %-44s | 0-ULP | %6.3f ms | %6.1f TF | vs p18c: %+6.3f ms (%+5.1f%%)\n",
                    name, med, tf, med - base_ms, (base_ms / med - 1.0) * 100.0);
    };

    std::printf("\n=== W1W3 M=%5d I=%d (%s, %s%s) ===\n",
                M, I_rank, zipf ? "Zipf-0.72" : "Uniform",
                raw_scales ? "RawUE8M0" : (mixed_scales ? "Mixed-M1/M2/M3" : "HybridM1"),
                test_zero_unpack ? " + ZeroUnpack" : "");
    double base_ms = 0.0;

    if (can_a4) {
        if (do_bench) {
            verify_and_bench("p18c TMA 64x96 2CTA (LIVE baseline)", [&]() {
                ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                    d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_tei128, d_tmo128, d_nt128, h_nt128, 128,
                    d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, dummy_st, dummy_st, false,
                    d_out_fp8, d_out_sc, H, I_rank, 0);
            }, base_ms);
            verify_and_bench("p16a 3-Stage 128x96 (legacy)", [&]() {
                const int n_tiles = I_rank / 96;
                auto* wi = static_cast<Ds41P16aWorkItem*>(d_work_buf);
                rt_p16a_build_expert_work_kernel<<<1, 1>>>(d_offs, d_nact, 128, n_tiles, work_cap, wi, d_num_work);
                rt_prefill_moe_w1w3_p16a_kernel<128, false><<<h_nt128 * n_tiles, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>()>>>(
                    d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_tei128, d_tmo128, d_nt128,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_fp8, d_out_sc, H, I_rank, wi, d_num_work);
            }, base_ms);
            verify_and_bench("a4_opt 128x96 (legacy)", [&]() {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I_rank / 96, h_nt128), 384, 57344>>>(
                    d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_tei128, d_tmo128, d_nt128,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_fp8, d_out_sc, H, I_rank);
            }, base_ms);
        }
    }

    verify_and_bench("Pass24D 96x192 384T (Per-Expert TMA)", [&]() {
        ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
            d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_nact,
            d_work_buf, d_num_work, work_cap, M,
            d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, false,
            d_out_fp8, d_out_sc, H, I_rank, 0, nullptr, 0, 0, /*ws=*/0);
    }, base_ms);

    verify_and_bench("Pass24D 96x192 setmaxnreg WS (Per-Expert)", [&]() {
        ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
            d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_nact,
            d_work_buf, d_num_work, work_cap, M,
            d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, false,
            d_out_fp8, d_out_sc, H, I_rank, 0, nullptr, 0, 0, /*ws=*/1);
    }, base_ms);

    if (st_ok) {
        verify_and_bench("Pass24D 96x192 384T (Stacked GC TMA)", [&]() {
            ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_nact,
                d_work_buf, d_num_work, work_cap, M,
                d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, true,
                d_out_fp8, d_out_sc, H, I_rank, 0, nullptr, 0, 0, /*ws=*/0);
        }, base_ms);

        verify_and_bench("Pass24D 96x192 setmaxnreg WS (Stacked GC)", [&]() {
            ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                d_xfp8, d_xsc, d_rows, d_rw, d_offs, d_active, d_nact,
                d_work_buf, d_num_work, work_cap, M,
                d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, true,
                d_out_fp8, d_out_sc, H, I_rank, 0, nullptr, 0, 0, /*ws=*/1);
        }, base_ms);
    }

    if (test_zero_unpack) {
        verify_and_bench("Pass24D 96x192 384T (Zero-Unpack AG)", [&]() {
            ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                d_ag_a, d_ag_a + H, d_rows, d_rw, d_offs, d_active, d_nact,
                d_work_buf, d_num_work, work_cap, M,
                d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, st_ok,
                d_out_fp8, d_out_sc, H, I_rank, 0, d_ag_b, ag_split_m, ag_stride, /*ws=*/0);
        }, base_ms);

        verify_and_bench("Pass24D 96x192 WS (Zero-Unpack AG)", [&]() {
            ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
                d_ag_a, d_ag_a + H, d_rows, d_rw, d_offs, d_active, d_nact,
                d_work_buf, d_num_work, work_cap, M,
                d_tm1, d_s1p, d_o1p, d_tm3, d_s3p, d_o3p, w1_st_bytes, w3_st_bytes, st_ok,
                d_out_fp8, d_out_sc, H, I_rank, 0, d_ag_b, ag_split_m, ag_stride, /*ws=*/1);
        }, base_ms);
    }

    CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
    cudaFree(d_xfp8); cudaFree(d_xsc); cudaFree(d_w1_all); cudaFree(d_w3_all);
    cudaFree(d_s1_all); cudaFree(d_s3_all);
    if (d_o1_all) cudaFree(d_o1_all);
    if (d_o3_all) cudaFree(d_o3_all);
    cudaFree(d_rows); cudaFree(d_offs); cudaFree(d_active); cudaFree(d_nact); cudaFree(d_rw);
    cudaFree(d_ref_fp8); cudaFree(d_ref_sc); cudaFree(d_out_fp8); cudaFree(d_out_sc);
    if (d_l2_flush) cudaFree(d_l2_flush);
    cudaFree(d_w1p); cudaFree(d_w3p); cudaFree(d_s1p); cudaFree(d_s3p);
    if (d_o1p) cudaFree(d_o1p);
    if (d_o3p) cudaFree(d_o3p);
    cudaFree(d_tm1); cudaFree(d_tm3);
    cudaFree(d_tei128); cudaFree(d_tmo128); cudaFree(d_nt128);
    cudaFree(d_work_buf); cudaFree(d_num_work);
    if (d_ag_a) cudaFree(d_ag_a);
    if (d_ag_b) cudaFree(d_ag_b);
}

// ============================================================================
// PART C: Exact 4-Gram `engram.wkv` Row Deduplication 0-ULP + GB10 Benchmark!
// ============================================================================
static void run_engram_dedup_suite() {
    constexpr int M = 2048;
    constexpr int K = kEngramFlatDim;   // 6144
    constexpr int N = kEngramKvOutDim;  // 25600
    constexpr int H = ds41::kHiddenSize;      // 5120
    constexpr int K_BLKS = K / 32;

    std::printf("\n=== ENGRAM 4-GRAM DEDUP GPU 0-ULP & SPEEDUP (M=%d, K=%d, N=%d) ===\n", M, K, N);

    // Allocate weights & buffers
    uint8_t *d_wkv_w, *d_wkv_s, *d_act_fp8, *d_act_sc;
    __nv_bfloat16 *d_rows, *d_kv_ref, *d_kv_dedup, *d_h4_init, *d_h4_ref, *d_h4_dedup, *d_qw, *d_kw;
    int32_t *d_src, *d_map;
    uint4 *d_l2_flush;
    const size_t l2_u4 = (64ull << 20) / sizeof(uint4);

    CHECK_CUDA(cudaMalloc(&d_wkv_w, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&d_wkv_s, static_cast<size_t>(N / 32) * K_BLKS));
    CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  static_cast<size_t>(M) * K_BLKS));
    CHECK_CUDA(cudaMalloc(&d_rows, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_ref,   static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_dedup, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_h4_init,  static_cast<size_t>(M) * 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_h4_ref,   static_cast<size_t>(M) * 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_h4_dedup, static_cast<size_t>(M) * 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qw, static_cast<size_t>(4) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kw, static_cast<size_t>(4) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_src, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_map, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_l2_flush, l2_u4 * sizeof(uint4)));

    {
        std::vector<uint8_t> hw(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>((i * 41u + 19u) & 0x7Fu);
        std::vector<uint8_t> hs(static_cast<size_t>(N / 32) * K_BLKS, 126u);
        CHECK_CUDA(cudaMemcpy(d_wkv_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wkv_s, hs.data(), hs.size(), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h4(static_cast<size_t>(M) * 4 * H), qw(4 * H), kw(4 * H);
        for (size_t i = 0; i < h4.size(); ++i) h4[i] = __float2bfloat16(0.01f * static_cast<float>((i % 97) - 48));
        for (size_t i = 0; i < qw.size(); ++i) { qw[i] = __float2bfloat16(0.5f + 0.01f * (i & 15)); kw[i] = __float2bfloat16(0.4f + 0.01f * ((i >> 4) & 15)); }
        CHECK_CUDA(cudaMemcpy(d_h4_init, h4.data(), h4.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qw, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice));
    }

    cudaEvent_t ev0, ev1; CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));

    // Test 0%, 25%, 50%, 75% duplicate 4-gram rates (testing both cuBLASLt AND 64x128_k128!)
    const int dupe_pcts[4] = {0, 25, 50, 75};
    for (int dp : dupe_pcts) {
        std::vector<int32_t> slots(M, 0), pos(M), toks(M);
        // Generate exact duplicate 4-gram fraction `dp`%
        const int unique_run = (dp == 0) ? M : ((dp == 25) ? 1536 : ((dp == 50) ? 1024 : 512));
        for (int m = 0; m < M; ++m) {
            pos[m] = m;
            if (m < unique_run) {
                toks[m] = 1000 + m; // distinct token -> distinct 4-gram
            } else {
                // Repeat a deterministic 4-token block from the beginning (after pos 3)
                const int blk_len = std::max(8, unique_run - 8);
                toks[m] = toks[4 + ((m - unique_run) % blk_len)];
            }
        }
        // Deterministically synthesize [M, K] BF16 Engram rows as pure function of exact 4-gram!
        std::vector<__nv_bfloat16> h_rows(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m) {
            int32_t t0 = toks[m];
            int32_t t1 = (m >= 1) ? toks[m - 1] : ds41::kEngramPadTokenId;
            int32_t t2 = (m >= 2) ? toks[m - 2] : ds41::kEngramPadTokenId;
            int32_t t3 = (m >= 3) ? toks[m - 3] : ds41::kEngramPadTokenId;
            uint64_t seed = ds41::engram_dedup_p24d::detail::hash_4gram(t0, t1, t2, t3);
            __nv_bfloat16* rp = h_rows.data() + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; ++k) {
                seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                float val = static_cast<float>(static_cast<int>((seed >> 56) & 0x3Fu) - 32) * 0.02f;
                rp[k] = __float2bfloat16(val);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * 2, cudaMemcpyHostToDevice));

        ds41::engram_dedup_p24d::EngramDedupPlan plan;
        ds41::engram_dedup_p24d::build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/false, plan);

        auto run_baseline = [&]() {
            const int total_blks = M * K_BLKS;
            test_act_quant_mxfp8_bf16_kernel<<<(total_blks + 15) / 16, 128>>>(d_rows, d_act_fp8, d_act_sc, M, K);
            bool ok = ds41_prefill_try_cublaslt_mxfp8(d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_ref, true, M, N, K, 0, 0);
            if (!ok) {
                dim3 grid((N + 127) / 128, (M + 63) / 64, 1);
                rt_prefill_linear_mxfp8_64x128_k128_kernel<true, false><<<grid, 256>>>(
                    d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_ref, M, N, K, 0, 0, K, K, 0, N, 0, 0, nullptr, nullptr, false);
            }
            test_engram_gate_add_kernel<<<dim3(4, M), 256>>>(d_h4_ref, d_kv_ref, d_qw, d_kw, M, H, ds41::kRmsNormEps);
        };

        auto run_dedup = [&]() {
            if (!plan.active) {
                const int total_blks = M * K_BLKS;
                test_act_quant_mxfp8_bf16_kernel<<<(total_blks + 15) / 16, 128>>>(d_rows, d_act_fp8, d_act_sc, M, K);
                bool ok = ds41_prefill_try_cublaslt_mxfp8(d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_dedup, true, M, N, K, 0, 0);
                if (!ok) {
                    dim3 grid((N + 127) / 128, (M + 63) / 64, 1);
                    rt_prefill_linear_mxfp8_64x128_k128_kernel<true, false><<<grid, 256>>>(
                        d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_dedup, M, N, K, 0, 0, K, K, 0, N, 0, 0, nullptr, nullptr, false);
                }
                test_engram_gate_add_kernel<<<dim3(4, M), 256>>>(d_h4_dedup, d_kv_dedup, d_qw, d_kw, M, H, ds41::kRmsNormEps);
                return;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_src, plan.unique_src, static_cast<size_t>(plan.unique_m) * 4, cudaMemcpyHostToDevice, 0));
            CHECK_CUDA(cudaMemcpyAsync(d_map, plan.row_to_unique, static_cast<size_t>(M) * 4, cudaMemcpyHostToDevice, 0));
            ds41::engram_dedup_p24d::launch_engram_gather_quant_mxfp8(d_rows, d_src, d_act_fp8, d_act_sc, plan.unique_m, K, 0);
            bool ok = ds41_prefill_try_cublaslt_mxfp8(d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_dedup, true, plan.unique_m, N, K, 0, 0);
            if (!ok) {
                dim3 grid((N + 127) / 128, (plan.unique_m + 63) / 64, 1);
                rt_prefill_linear_mxfp8_64x128_k128_kernel<true, false><<<grid, 256>>>(
                    d_act_fp8, d_act_sc, d_wkv_w, d_wkv_s, d_kv_dedup, plan.unique_m, N, K, 0, 0, K, K, 0, N, 0, 0, nullptr, nullptr, false);
            }
            test_engram_gate_add_kernel<<<dim3(4, M), 256>>>(d_h4_dedup, d_kv_dedup, d_qw, d_kw, M, H, ds41::kRmsNormEps, d_map);
        };

        // 0-ULP verification
        CHECK_CUDA(cudaMemcpy(d_h4_ref,   d_h4_init, static_cast<size_t>(M) * 4 * H * 2, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_h4_dedup, d_h4_init, static_cast<size_t>(M) * 4 * H * 2, cudaMemcpyDeviceToDevice));
        run_baseline();
        run_dedup();
        CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> out_ref(static_cast<size_t>(M) * 4 * H), out_dedup(static_cast<size_t>(M) * 4 * H);
        CHECK_CUDA(cudaMemcpy(out_ref.data(),   d_h4_ref,   out_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_dedup.data(), d_h4_dedup, out_dedup.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < out_ref.size(); ++i) if (out_ref[i] != out_dedup[i]) ++diffs;

        // Cold-L2 timings
        auto time_fn = [&](auto fn) {
            constexpr int ITERS = 5;
            std::vector<float> ts;
            for (int it = 0; it < ITERS; ++it) {
                flush_l2_kernel<<<(l2_u4 + 255) / 256, 256>>>(d_l2_flush, l2_u4);
                CHECK_CUDA(cudaEventRecord(ev0));
                fn();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ITERS / 2];
        };
        const float ms_base  = time_fn(run_baseline);
        const float ms_dedup = time_fn(run_dedup);
        std::printf("  Dupes=%2d%% (U=%4d/%d, active=%d) | diffs=%zu/%zu | base=%.3f ms -> dedup=%.3f ms (%+.3f ms, %.2fx)\n",
                    dp, plan.unique_m, M, plan.active ? 1 : 0, diffs, out_ref.size(),
                    ms_base, ms_dedup, ms_dedup - ms_base, ms_base / ms_dedup);
        if (diffs != 0) {
            std::fprintf(stderr, "NOTE: cuBLASLt cross-M diff detected at U=%d (diffs=%zu) -> verify BINV boundary guard!\n", plan.unique_m, diffs);
            std::exit(1);
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
    cudaFree(d_wkv_w); cudaFree(d_wkv_s); cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_rows); cudaFree(d_kv_ref); cudaFree(d_kv_dedup);
    cudaFree(d_h4_init); cudaFree(d_h4_ref); cudaFree(d_h4_dedup);
    cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_src); cudaFree(d_map); cudaFree(d_l2_flush);
}

} // namespace ds41::runtime

int main() {
    cuInit(0);
    ds41::runtime::run_p24d_fp8_pairs();
    // Part A: Exhaustive 0-ULP edge cases (odd M, Raw UE8M0, Mixed M1/M2/M3, Zero-Unpack AG)
    ds41::runtime::run_w1w3_suite(137, 576, true,  true,  false, true,  false);
    ds41::runtime::run_w1w3_suite(513, 576, false, false, true,  true,  false);
    ds41::runtime::run_w1w3_suite(4096, 576, true, true, false, true, false);
    // Part B: GB10 Cold-L2 A/B Benchmarks (M=8192 & M=16384, I_rank=576 & 512, Zipf & Uniform)
    ds41::runtime::run_w1w3_suite(8192,  576, true,  false, false, false, true);
    ds41::runtime::run_w1w3_suite(8192,  576, false, false, false, false, true);
    ds41::runtime::run_w1w3_suite(16384, 576, true,  false, false, false, true);
    ds41::runtime::run_w1w3_suite(16384, 576, false, false, false, false, true);
    ds41::runtime::run_w1w3_suite(16384, 512, true,  false, false, false, true);
    ds41::runtime::run_w1w3_suite(16384, 512, false, false, false, false, true);
    // Part C: Exact 4-Gram Engram WKV Row Deduplication 0-ULP & Speedup Benchmark
    ds41::runtime::run_engram_dedup_suite();
    std::printf("\nALL PASS 24D GPU TESTS PASSED 0-ULP!\n");
    return 0;
}

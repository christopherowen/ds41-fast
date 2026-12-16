#pragma once

// ============================================================================
// include/ds41_cuda_primitives.cuh — Shared CUDA Device Primitives
//
// Consolidates genuinely identical device-side UE8M0 conversion, FP8 (E4M3)
// quantization/dequantization, and Blackwell/Hopper L2 cache-policy PTX
// helpers across `include/`, `src/runtime/`, and `kernels/`.
//
// IMPORTANT:
//   - Include at GLOBAL scope only (never first inside an anonymous namespace).
//   - Do NOT alter `asm volatile` or `"memory"` clobber qualifiers; every body
//     here is verbatim identical to the consolidated callers for 0-ULP and
//     zero SASS diff on Blackwell GB10 (sm_121a).
//   - Kernel-specialized variants (e.g., non-volatile createpolicy, extra
//     clobbers, clamping/NaN-preserving variants, or host+device helpers)
//     intentionally remain local to their respective headers.
// ============================================================================

#ifdef __CUDACC__
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#define DS41_PRIM __device__ __forceinline__
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define DS41_PRIM_L2 1
#else
#define DS41_PRIM_L2 0
#endif

namespace ds41::prim {

// ----------------------------------------------------------------------------
// UE8M0 & FP8 (E4M3) Numeric Primitives
// ----------------------------------------------------------------------------

DS41_PRIM float ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return __uint_as_float(0x00400000u); // exact 2^-127
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

DS41_PRIM float ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

DS41_PRIM uint8_t ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

DS41_PRIM uint8_t ue8m0_from_amax_fp4(float amax) {
    // 6.0 * 2^-126
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

DS41_PRIM uint8_t float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

DS41_PRIM float fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

// ----------------------------------------------------------------------------
// L2 Cache-Policy Descriptors (sm_90+ / sm_121a)
// ----------------------------------------------------------------------------

DS41_PRIM uint64_t evict_first_pol() {
#if DS41_PRIM_L2
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

DS41_PRIM uint64_t evict_last_pol() {
#if DS41_PRIM_L2
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// ----------------------------------------------------------------------------
// L2 Cache-Hinted Loads & Stores (no memory clobber)
// ----------------------------------------------------------------------------

DS41_PRIM uint4 ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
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

DS41_PRIM uint2 ld_u2_pol(const uint2* ptr, uint64_t pol) {
#if DS41_PRIM_L2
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

DS41_PRIM uint4 ld_u4_l1na_pol(const uint4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM int32_t ld_i32_pol(const int32_t* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    int32_t v;
    asm volatile("ld.global.L2::cache_hint.s32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM float ld_f32_pol(const float* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    float v;
    asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM float4 ld_f4_pol(const float4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    float4 v;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM void st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if DS41_PRIM_L2
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

// ----------------------------------------------------------------------------
// L2 Cache-Hinted Loads, Stores & cp.async (with "memory" clobber)
// ----------------------------------------------------------------------------

DS41_PRIM float4 ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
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

DS41_PRIM void st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_f2_wb_pol(float2* ptr, float2 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.wb.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void cp_async_16b_hint(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

} // namespace ds41::prim

#undef DS41_PRIM
#undef DS41_PRIM_L2
#endif // __CUDACC__

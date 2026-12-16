#pragma once

// ============================================================================
// include/ds41_cdfp16_rs.hpp — Certified CDFP-16 (DeltaExp-FP20 + Exact
//   IEEE-754 Interval Enclosure + Sparse 11-Bit Patch) 0-ULP Lossless
//   4-Rank FP32 -> BF16 ReduceScatter Wire Codec
//
// Mathematical Guarantee (0 / N bit diffs on EVERY IEEE-754 FP32 input):
//   Target: y[i] = RNE_BF16((x0[i] +_rn x1[i]) +_rn (x2[i] +_rn x3[i]))
//
//   Round 1 (2.03125 B/elem = 65 B / 32 floats, contiguous planar layout):
//     For each 32-element FP32 block on rank r:
//       - block_emax (1 B): max biased exponent in [1..254] (0 if none)
//       - codes[32] (64 B): 16 bits/elem:
//           [15]    : sign (1 bit)
//           [14:12] : delta_exp in 0..6 -> e = emax - delta, [11:0] = mant >> 11
//                     (exact interval width <= 2^(e-12), 5 guard bits below BF16,
//                      128x intra-block dynamic range with ZERO outlier blowup!)
//                     delta_exp == 7    -> extended/special:
//                       [11:9] in 0..6  -> e = emax - (7 + sub_d), [8:0] = mant >> 14
//                       [11:0] == 0xE00 -> exact ±0.0 (point interval, 0 escapes)
//                       [11:0] == 0xE01 -> bounded tiny (0 < |x| < 2^(emax-13), emax >= 14)
//                       [11:0] == 0xFFF -> hard escape (Inf, NaN, low-emax subnormal)
//
//   Certify & Reduce (Receiver):
//     Reconstruct exact closed FP32 interval [a_r, b_r] enclosing x_r for r=0..3.
//     If any rank has hard escape (or invalid metadata), mark uncertified.
//     Otherwise evaluate exact directed-rounding canonical tree:
//       s_min = (a0 +_rd a1) +_rd (a2 +_rd a3)
//       s_max = (b0 +_ru b1) +_ru (b2 +_ru b3)
//     If isfinite(s_min) && isfinite(s_max) &&
//        RNE_BF16_bits(s_min) == RNE_BF16_bits(s_max):
//       CERTIFIED! Output RNE_BF16_bits(s_min) — provably 0-ULP bit-exact!
//     Else:
//       Set bit i in 1-bit uncertified bitmap (0.125 B/elem).
//
//   Round 2 (Sparse Exact 11-Bit Patch, only for uncertified indices):
//     Each peer packs ONLY for set bitmap bits:
//       - patch_low11: exact 11-bit mantissa residuals (352 bits = 11 u32 words
//         per 32 uncertified elements = 1.375 B/uncert elem) for delta in 0..6.
//       - patch_esc32: sparse (u_idx, raw_f32) pairs ONLY for uncertified
//         elements with delta == 7 && mant12 != 0xE00.
//     Receiver reconstructs bit-exact FP32 x0..x3 for uncertified indices and
//     evaluates exact RNE_BF16((x0 +_rn x1) +_rn (x2 +_rn x3)).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#define DS41_CDFP16_HD __host__ __device__ __forceinline__
#else
#define DS41_CDFP16_HD inline
#endif

namespace ds41::cdfp16 {

static constexpr uint32_t kBlockSize        = 32u;
static constexpr uint32_t kRound1BlockBytes = 65u;
static constexpr uint32_t kPatchGroupElems  = 32u;
static constexpr uint32_t kPatchGroupWords  = 11u;   // 32 * 11 bits = 352 bits = 11 uint32_t
static constexpr uint32_t kPatchGroupBytes  = 44u;
static constexpr uint16_t kMantExactZero    = 0xE00u;
static constexpr uint16_t kMantBoundedTiny  = 0xE01u;
static constexpr uint16_t kMantHardEscape   = 0xFFFu;

struct EscapePatch {
    uint32_t u_idx;    // index into uncertified list [0 .. n_uncert - 1]
    uint32_t raw_f32;  // exact IEEE-754 FP32 bit pattern
};
static_assert(sizeof(EscapePatch) == 8u, "EscapePatch must be 8 bytes");

struct CodecStats {
    size_t   num_elems          = 0;
    size_t   num_uncert         = 0;
    size_t   total_esc32        = 0;    // summed across all 4 ranks
    size_t   round1_bytes_1r    = 0;    // per rank (codes + emax)
    size_t   bitmap_bytes_1r    = 0;    // per peer (owner -> peer)
    size_t   patch_bytes_4r     = 0;    // summed across all 4 ranks
    double   uncert_rate        = 0.0;
    double   avg_bytes_per_elem = 0.0;  // per rank-element (comparable to 4.00 B/elem FP32)
    double   compression_ratio  = 1.0;  // avg_bytes_per_elem / 4.0
    double   wire_reduction_x   = 1.0;  // 4.0 / avg_bytes_per_elem
};

// ============================================================================
// Size Helpers
// ============================================================================

DS41_CDFP16_HD size_t num_blocks(size_t n) {
    return (n + kBlockSize - 1u) / kBlockSize;
}

DS41_CDFP16_HD size_t bitmap_words(size_t n) {
    return (n + 31u) / 32u;
}

DS41_CDFP16_HD size_t round1_bytes(size_t n) {
    return n * sizeof(uint16_t) + num_blocks(n) * sizeof(uint8_t);
}

DS41_CDFP16_HD size_t bitmap_bytes(size_t n) {
    return bitmap_words(n) * sizeof(uint32_t);
}

DS41_CDFP16_HD size_t patch_low11_words(size_t n_uncert) {
    return ((n_uncert + kPatchGroupElems - 1u) / kPatchGroupElems) * kPatchGroupWords;
}

DS41_CDFP16_HD size_t patch_low11_bytes(size_t n_uncert) {
    return patch_low11_words(n_uncert) * sizeof(uint32_t);
}

// Pass 15M RoCE Wire Layout Helpers (16B-aligned Round-1 + self-describing Round-2 variable patch)
static constexpr uint32_t kWirePatchMagic         = 0x56415231u; // "VAR1" (matches kRingVarSliceMagic)
static constexpr size_t   kWirePatchHeaderBytes   = 16u;
static constexpr size_t   kMinElemsPerRankDefault = 65536u;      // Default DS41_CDFP16_RS activation threshold

DS41_CDFP16_HD size_t align_up_size(size_t val, size_t align) {
    const size_t rem = val % align;
    return (rem == 0u) ? val : (val + (align - rem));
}

DS41_CDFP16_HD size_t r1_codes_bytes(size_t n) {
    return align_up_size(n * sizeof(uint16_t), 16u);
}

DS41_CDFP16_HD size_t r1_emax_bytes(size_t n) {
    return align_up_size(num_blocks(n) * sizeof(uint8_t), 16u);
}

DS41_CDFP16_HD size_t r1_wire_bytes(size_t n) {
    return r1_codes_bytes(n) + r1_emax_bytes(n);
}

DS41_CDFP16_HD size_t r2_low11_padded_bytes(size_t n_uncert) {
    return align_up_size(patch_low11_bytes(n_uncert), 8u);
}

DS41_CDFP16_HD size_t r2_patch_wire_bytes(size_t n_uncert, size_t n_esc32) {
    return kWirePatchHeaderBytes + r2_low11_padded_bytes(n_uncert) + n_esc32 * sizeof(EscapePatch);
}

DS41_CDFP16_HD size_t r2_max_patch_wire_bytes(size_t n) {
    return align_up_size(r2_patch_wire_bytes(n, n), 16u);
}

// Compute max chunk length (multiple of kBlockSize=32) such that Round-1, Bitmap,
// AND worst-case 100%-uncertified + 100%-escape Round-2 patch ALL fit in `slot_cap_bytes`.
DS41_CDFP16_HD size_t max_chunk_elems_for_slot_cap(size_t slot_cap_bytes) {
    if (slot_cap_bytes < 512u) return 0u;
    const size_t max_b = (slot_cap_bytes - 32u) / 300u;
    size_t c = max_b * kBlockSize;
    while (c >= kBlockSize &&
           (r2_max_patch_wire_bytes(c) > slot_cap_bytes ||
            r1_wire_bytes(c) > slot_cap_bytes ||
            bitmap_bytes(c) > slot_cap_bytes)) {
        c -= kBlockSize;
    }
    return c;
}

// ============================================================================
// Exact IEEE-754 Bit Helpers (Host + Device)
// ============================================================================

DS41_CDFP16_HD uint32_t f32_to_u32(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

DS41_CDFP16_HD float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

DS41_CDFP16_HD bool is_f32_finite_bits(uint32_t u) {
    return (u & 0x7F800000u) != 0x7F800000u;
}

DS41_CDFP16_HD uint16_t f32_to_bf16_rn_bits(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    uint16_t out;
    memcpy(&out, &b, sizeof(out));
    return out;
#else
    const uint32_t u = f32_to_u32(x);
    const uint32_t exp = u & 0x7F800000u;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0x7F800000u) {
        if (mant != 0u) return 0x7FFFu;  // canonical quiet NaN matching PTX cvt.rn.bf16.f32
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

DS41_CDFP16_HD float fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

#if !defined(__CUDA_ARCH__)
inline float next_down_f32_finite(float f) {
    const uint32_t u = f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) == 0u) return u32_to_f32(0x80000001u);
    if ((u & 0x80000000u) == 0u) return u32_to_f32(u - 1u);
    return u32_to_f32(u + 1u);
}

inline float next_up_f32_finite(float f) {
    const uint32_t u = f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) == 0u) return u32_to_f32(0x00000001u);
    if ((u & 0x80000000u) == 0u) return u32_to_f32(u + 1u);
    return u32_to_f32(u - 1u);
}
#endif

// Exact IEEE-754 binary32 addition rounded toward -infinity (finite inputs).
// GPU: native single-instruction `add.rm.f32` (`__fadd_rd`).
// Host: exact Knuth TwoSum in IEEE-754 double (zero `fesetround`, zero UB).
DS41_CDFP16_HD float fadd_rd(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rd(a, b);
#else
    const uint32_t ua = f32_to_u32(a);
    const uint32_t ub = f32_to_u32(b);
    if (!is_f32_finite_bits(ua) || !is_f32_finite_bits(ub)) return a + b;
    if (((ua | ub) & 0x7FFFFFFFu) == 0u) {
        return ((ua | ub) == 0u) ? 0.0f : u32_to_f32(0x80000000u);
    }
    const double da = static_cast<double>(a);
    const double db = static_cast<double>(b);
    const double ds = da + db;
    const double dbb = ds - da;
    const double derr = (da - (ds - dbb)) + (db - dbb);
    if (ds == 0.0 && derr == 0.0) return u32_to_f32(0x80000000u);
    const float f = static_cast<float>(ds);
    const uint32_t uf = f32_to_u32(f);
    if (!is_f32_finite_bits(uf)) {
        return (uf == 0x7F800000u) ? u32_to_f32(0x7F7FFFFFu) : f;
    }
    const double diff = (ds - static_cast<double>(f)) + derr;
    return (diff < 0.0) ? next_down_f32_finite(f) : f;
#endif
}

// Exact IEEE-754 binary32 addition rounded toward +infinity (finite inputs).
// GPU: native single-instruction `add.rp.f32` (`__fadd_ru`).
// Host: exact Knuth TwoSum in IEEE-754 double (zero `fesetround`, zero UB).
DS41_CDFP16_HD float fadd_ru(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_ru(a, b);
#else
    const uint32_t ua = f32_to_u32(a);
    const uint32_t ub = f32_to_u32(b);
    if (!is_f32_finite_bits(ua) || !is_f32_finite_bits(ub)) return a + b;
    if (((ua | ub) & 0x7FFFFFFFu) == 0u) {
        return ((ua & ub) == 0x80000000u) ? u32_to_f32(0x80000000u) : 0.0f;
    }
    const double da = static_cast<double>(a);
    const double db = static_cast<double>(b);
    const double ds = da + db;
    const double dbb = ds - da;
    const double derr = (da - (ds - dbb)) + (db - dbb);
    if (ds == 0.0 && derr == 0.0) return 0.0f;
    const float f = static_cast<float>(ds);
    const uint32_t uf = f32_to_u32(f);
    if (!is_f32_finite_bits(uf)) {
        return (uf == 0xFF800000u) ? u32_to_f32(0xFF7FFFFFu) : f;
    }
    const double diff = (ds - static_cast<double>(f)) + derr;
    return (diff > 0.0) ? next_up_f32_finite(f) : f;
#endif
}

// ============================================================================
// Core Per-Element CDFP-16 Encode / Decode / Certify Primitives (Host + Device)
// ============================================================================

DS41_CDFP16_HD uint16_t encode_elem(uint32_t u, uint8_t emax) {
    const uint32_t sign = (u >> 31) & 1u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) {
        return static_cast<uint16_t>((sign << 15) | (7u << 12) | kMantExactZero);
    }
    const uint32_t exp = (abs_u >> 23) & 0xFFu;
    const uint32_t mant = abs_u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>((sign << 15) | (7u << 12) | kMantHardEscape);
    }
    if (exp >= 1u) {
        const uint32_t d = static_cast<uint32_t>(emax) - exp;
        if (d <= 6u) {
            return static_cast<uint16_t>((sign << 15) | (d << 12) | (mant >> 11));
        }
        if (d <= 13u) {
            const uint32_t sub_d = d - 7u;
            return static_cast<uint16_t>((sign << 15) | (7u << 12) | (sub_d << 9) | (mant >> 14));
        }
        return static_cast<uint16_t>((sign << 15) | (7u << 12) | kMantBoundedTiny);
    }
    // Subnormal finite (exp == 0, mant != 0)
    if (emax >= 14u) {
        return static_cast<uint16_t>((sign << 15) | (7u << 12) | kMantBoundedTiny);
    }
    return static_cast<uint16_t>((sign << 15) | (7u << 12) | kMantHardEscape);
}

// Reconstruct exact closed FP32 interval [lo, hi] enclosing original x.
// Returns false iff hard-escaped (or invalid metadata -> fail-closed).
DS41_CDFP16_HD bool decode_interval(uint16_t code16, uint8_t emax, float& lo, float& hi) {
    const uint32_t sign = (static_cast<uint32_t>(code16) >> 15) & 1u;
    const uint32_t delta = (static_cast<uint32_t>(code16) >> 12) & 7u;
    const uint32_t mant12 = static_cast<uint32_t>(code16) & 0xFFFu;
    const uint32_t em = static_cast<uint32_t>(emax);

    if (delta <= 6u) {
        if (em == 0u || em == 255u || delta >= em) {
            lo = 0.0f;
            hi = 0.0f;
            return false;
        }
        const uint32_t exp = em - delta;
        const uint32_t u_lo = (exp << 23) | (mant12 << 11);
        const uint32_t u_hi = u_lo | 0x7FFu;
        if (sign == 0u) {
            lo = u32_to_f32(u_lo);
            hi = u32_to_f32(u_hi);
        } else {
            lo = u32_to_f32(0x80000000u | u_hi);
            hi = u32_to_f32(0x80000000u | u_lo);
        }
        return true;
    }

    const uint32_t sub_d = (mant12 >> 9) & 7u;
    if (sub_d <= 6u) {
        const uint32_t d = 7u + sub_d;
        if (em == 0u || em == 255u || d >= em) {
            lo = 0.0f;
            hi = 0.0f;
            return false;
        }
        const uint32_t exp = em - d;
        const uint32_t mant9 = mant12 & 0x1FFu;
        const uint32_t u_lo = (exp << 23) | (mant9 << 14);
        const uint32_t u_hi = u_lo | 0x3FFFu;
        if (sign == 0u) {
            lo = u32_to_f32(u_lo);
            hi = u32_to_f32(u_hi);
        } else {
            lo = u32_to_f32(0x80000000u | u_hi);
            hi = u32_to_f32(0x80000000u | u_lo);
        }
        return true;
    }

    if (mant12 == kMantExactZero) {
        const float z = u32_to_f32(sign << 31);
        lo = z;
        hi = z;
        return true;
    }
    if (mant12 == kMantBoundedTiny && em >= 14u && em <= 254u) {
        const uint32_t u_hi = ((em - 14u) << 23) | 0x7FFFFFu;
        if (sign == 0u) {
            lo = 0.0f;
            hi = u32_to_f32(u_hi);
        } else {
            lo = u32_to_f32(0x80000000u | u_hi);
            hi = u32_to_f32(0x80000000u);
        }
        return true;
    }

    lo = 0.0f;
    hi = 0.0f;
    return false;
}

// Returns true iff this uncertified element needs a raw 32-bit escape entry in Round 2.
DS41_CDFP16_HD bool needs_esc32_patch(uint16_t code16) {
    const uint32_t delta = (static_cast<uint32_t>(code16) >> 12) & 7u;
    if (delta <= 6u) return false;
    return (static_cast<uint32_t>(code16) & 0xFFFu) != kMantExactZero;
}

// Reconstruct exact FP32 from Round-1 (code16, emax) + Round-2 11-bit residual
// (exact for delta <= 6 and exact ±0.0; other delta==7 entries are overwritten by esc32).
DS41_CDFP16_HD float reconstruct_from_low11(uint16_t code16, uint8_t emax, uint32_t low11) {
    const uint32_t sign = (static_cast<uint32_t>(code16) >> 15) & 1u;
    const uint32_t delta = (static_cast<uint32_t>(code16) >> 12) & 7u;
    const uint32_t mant12 = static_cast<uint32_t>(code16) & 0xFFFu;
    if (delta <= 6u) {
        const uint32_t exp = static_cast<uint32_t>(emax) - delta;
        const uint32_t u = (sign << 31) | (exp << 23) | (mant12 << 11) | (low11 & 0x7FFu);
        return u32_to_f32(u);
    }
    return u32_to_f32(sign << 31);
}

// Pass 16L: Tagged 16-bit residual encoder & bit-exact FP32 reconstructor.
//   - For delta <= 6 (11 missing bits), delta 7..13 (14 missing bits), and exact ±0.0:
//       res16 = raw & 0x3FFFu  (bit 15 == 0, NO extra16 needed!)
//   - For kMantBoundedTiny (0xE01) and kMantHardEscape (0xFFF) (sign already in code16):
//       res16   = 0x8000u | ((raw >> 16) & 0x7FFFu)  (bit 15 == 1)
//       extra16 = raw & 0xFFFFu
// Returns true iff `extra16_out` was written (rare: <0.1% on realistic W2 tensors).
DS41_CDFP16_HD bool encode_tagged_res16(
    uint32_t raw_u32, uint16_t code16, uint16_t& res16_out, uint16_t& extra16_out
) {
    if ((static_cast<uint32_t>(code16) & 0x7FFFu) >= 0x7E01u) {
        res16_out   = static_cast<uint16_t>(0x8000u | ((raw_u32 >> 16) & 0x7FFFu));
        extra16_out = static_cast<uint16_t>(raw_u32 & 0xFFFFu);
        return true;
    }
    res16_out   = static_cast<uint16_t>(raw_u32 & 0x3FFFu);
    extra16_out = 0u;
    return false;
}

// Exact bit-for-bit IEEE-754 FP32 reconstruction from (code16, emax, res16, extra16).
// Provably 0 / 2^32 bit diffs across every finite, signed zero, subnormal, Inf, and NaN!
DS41_CDFP16_HD uint32_t reconstruct_exact_u32_tagged(
    uint16_t code16, uint8_t emax, uint16_t res16, uint16_t extra16
) {
    const uint32_t sign = (static_cast<uint32_t>(code16) >> 15) & 1u;
    if ((res16 & 0x8000u) != 0u) {
        return (sign << 31)
             | ((static_cast<uint32_t>(res16) & 0x7FFFu) << 16)
             | static_cast<uint32_t>(extra16);
    }
    const uint32_t delta  = (static_cast<uint32_t>(code16) >> 12) & 7u;
    const uint32_t mant12 = static_cast<uint32_t>(code16) & 0xFFFu;
    if (delta <= 6u) {
        const uint32_t exp = static_cast<uint32_t>(emax) - delta;
        return (sign << 31) | (exp << 23) | (mant12 << 11) | (static_cast<uint32_t>(res16) & 0x7FFu);
    }
    const uint32_t sub_d = (mant12 >> 9) & 7u;
    if (sub_d <= 6u) {
        const uint32_t exp   = static_cast<uint32_t>(emax) - (7u + sub_d);
        const uint32_t mant9 = mant12 & 0x1FFu;
        return (sign << 31) | (exp << 23) | (mant9 << 14) | (static_cast<uint32_t>(res16) & 0x3FFFu);
    }
    return sign << 31;
}

// Pass 16L: Exact 4-rank canonical tree certification when `self_rank` keeps exact FP32
// (`[x_self, x_self]` point interval) and the 3 remote peers send Round-1 CDFP-16!
// Tightens the sum interval by ~25% vs 4-encoded ranks (~96.1% certified on realistic W2).
DS41_CDFP16_HD bool certify_elem_self_f32_3peer(
    int self_rank,
    float x_self,
    uint16_t cp0, uint8_t emp0,
    uint16_t cp1, uint8_t emp1,
    uint16_t cp2, uint8_t emp2,
    uint16_t& out_bf16_bits
) {
    if (!is_f32_finite_bits(f32_to_u32(x_self))) {
        out_bf16_bits = 0u;
        return false;
    }
    float lp0, hp0, lp1, hp1, lp2, hp2;
    if (!decode_interval(cp0, emp0, lp0, hp0) ||
        !decode_interval(cp1, emp1, lp1, hp1) ||
        !decode_interval(cp2, emp2, lp2, hp2)) {
        out_bf16_bits = 0u;
        return false;
    }
    // Map (self_rank, peer_k = 0..2 where peer_rank = self_rank ^ (k + 1)) -> canonical rank 0..3.
    float a[4], b[4];
    a[self_rank]     = x_self; b[self_rank]     = x_self;
    a[self_rank ^ 1] = lp0;    b[self_rank ^ 1] = hp0;
    a[self_rank ^ 2] = lp1;    b[self_rank ^ 2] = hp1;
    a[self_rank ^ 3] = lp2;    b[self_rank ^ 3] = hp2;

    const float s_min = fadd_rd(fadd_rd(a[0], a[1]), fadd_rd(a[2], a[3]));
    const float s_max = fadd_ru(fadd_ru(b[0], b[1]), fadd_ru(b[2], b[3]));
    if (!is_f32_finite_bits(f32_to_u32(s_min)) ||
        !is_f32_finite_bits(f32_to_u32(s_max))) {
        out_bf16_bits = 0u;
        return false;
    }
    const uint16_t bf_min = f32_to_bf16_rn_bits(s_min);
    const uint16_t bf_max = f32_to_bf16_rn_bits(s_max);
    if (bf_min == bf_max) {
        out_bf16_bits = bf_min;
        return true;
    }
    out_bf16_bits = 0u;
    return false;
}

// Exact 4-rank canonical tree certification on Round 1 data.
// Returns true iff CERTIFIED (out_bf16_bits is provably 0-ULP identical to reference).
DS41_CDFP16_HD bool certify_elem4(
    uint16_t c0, uint8_t em0,
    uint16_t c1, uint8_t em1,
    uint16_t c2, uint8_t em2,
    uint16_t c3, uint8_t em3,
    uint16_t& out_bf16_bits
) {
    float a0, b0, a1, b1, a2, b2, a3, b3;
    if (!decode_interval(c0, em0, a0, b0) ||
        !decode_interval(c1, em1, a1, b1) ||
        !decode_interval(c2, em2, a2, b2) ||
        !decode_interval(c3, em3, a3, b3)) {
        out_bf16_bits = 0u;
        return false;
    }

    const float s_min = fadd_rd(fadd_rd(a0, a1), fadd_rd(a2, a3));
    const float s_max = fadd_ru(fadd_ru(b0, b1), fadd_ru(b2, b3));

    if (!is_f32_finite_bits(f32_to_u32(s_min)) ||
        !is_f32_finite_bits(f32_to_u32(s_max))) {
        out_bf16_bits = 0u;
        return false;
    }

    const uint16_t bf_min = f32_to_bf16_rn_bits(s_min);
    const uint16_t bf_max = f32_to_bf16_rn_bits(s_max);
    if (bf_min == bf_max) {
        out_bf16_bits = bf_min;
        return true;
    }
    out_bf16_bits = 0u;
    return false;
}

DS41_CDFP16_HD uint16_t reduce4_exact_bf16_bits(float x0, float x1, float x2, float x3) {
    const float s = fadd_rn(fadd_rn(x0, x1), fadd_rn(x2, x3));
    return f32_to_bf16_rn_bits(s);
}

// Extract j-th (0..31) 11-bit value from an 11-word (352-bit) packed chunk.
DS41_CDFP16_HD uint32_t unpack_low11_from_chunk(const uint32_t* chunk11, uint32_t j) {
    const uint32_t bit_pos = j * 11u;
    const uint32_t w = bit_pos >> 5;
    const uint32_t s = bit_pos & 31u;
    uint32_t v = chunk11[w] >> s;
    if (s > 21u) {
        v |= chunk11[w + 1u] << (32u - s);
    }
    return v & 0x7FFu;
}

// ============================================================================
// Host Reference Implementation (Encode, Certify, Pack Patch, Apply Patch)
// ============================================================================

inline void encode_host(
    const float* src,
    size_t n,
    uint16_t* codes,
    uint8_t* block_emax
) {
    const size_t nb = num_blocks(n);
    for (size_t b = 0; b < nb; ++b) {
        const size_t base = b * kBlockSize;
        const size_t end = std::min(base + kBlockSize, n);
        uint32_t emax = 0u;
        for (size_t i = base; i < end; ++i) {
            const uint32_t u = f32_to_u32(src[i]);
            const uint32_t exp = (u >> 23) & 0xFFu;
            if (exp >= 1u && exp <= 254u && exp > emax) {
                emax = exp;
            }
        }
        const uint8_t em8 = static_cast<uint8_t>(emax);
        block_emax[b] = em8;
        for (size_t i = base; i < end; ++i) {
            codes[i] = encode_elem(f32_to_u32(src[i]), em8);
        }
    }
}

inline size_t certify_reduce4_host(
    const uint16_t* const codes[4],
    const uint8_t* const block_emax[4],
    size_t n,
    uint16_t* out_bf16_bits,
    uint32_t* bitmap,
    uint32_t* uncert_idx_out = nullptr
) {
    const size_t nb = num_blocks(n);
    size_t n_uncert = 0;
    for (size_t b = 0; b < nb; ++b) {
        const size_t base = b * kBlockSize;
        const size_t end = std::min(base + kBlockSize, n);
        const uint8_t em0 = block_emax[0][b];
        const uint8_t em1 = block_emax[1][b];
        const uint8_t em2 = block_emax[2][b];
        const uint8_t em3 = block_emax[3][b];
        uint32_t mask = 0u;
        for (size_t i = base; i < end; ++i) {
            uint16_t bf = 0u;
            if (certify_elem4(codes[0][i], em0, codes[1][i], em1,
                              codes[2][i], em2, codes[3][i], em3, bf)) {
                out_bf16_bits[i] = bf;
            } else {
                mask |= (1u << static_cast<uint32_t>(i - base));
                if (uncert_idx_out != nullptr) {
                    uncert_idx_out[n_uncert] = static_cast<uint32_t>(i);
                }
                ++n_uncert;
            }
        }
        bitmap[b] = mask;
    }
    return n_uncert;
}

inline size_t bitmap_to_uncert_idx_host(
    const uint32_t* bitmap,
    size_t n,
    uint32_t* uncert_idx_out
) {
    const size_t nw = bitmap_words(n);
    size_t count = 0;
    for (size_t w = 0; w < nw; ++w) {
        uint32_t m = bitmap[w];
        const uint32_t base = static_cast<uint32_t>(w * 32u);
        while (m != 0u) {
            const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(m));
            const uint32_t idx = base + tz;
            if (idx < n) {
                uncert_idx_out[count++] = idx;
            }
            m &= (m - 1u);
        }
    }
    return count;
}

inline void pack_patch_host(
    const float* src,
    const uint16_t* codes,
    const uint32_t* uncert_idx,
    size_t n_uncert,
    uint32_t* patch_low11,
    std::vector<EscapePatch>& patch_esc32
) {
    patch_esc32.clear();
    const size_t n_groups = (n_uncert + kPatchGroupElems - 1u) / kPatchGroupElems;
    std::memset(patch_low11, 0, n_groups * kPatchGroupBytes);
    for (size_t g = 0; g < n_groups; ++g) {
        uint32_t* chunk = patch_low11 + g * kPatchGroupWords;
        const size_t u_base = g * kPatchGroupElems;
        const size_t u_end = std::min(u_base + kPatchGroupElems, n_uncert);
        for (size_t u = u_base; u < u_end; ++u) {
            const uint32_t idx = uncert_idx[u];
            const uint16_t c = codes[idx];
            const uint32_t raw = f32_to_u32(src[idx]);
            const uint32_t j = static_cast<uint32_t>(u - u_base);
            if (((c >> 12) & 7u) <= 6u) {
                const uint32_t low11 = raw & 0x7FFu;
                const uint32_t bit_pos = j * 11u;
                const uint32_t w = bit_pos >> 5;
                const uint32_t s = bit_pos & 31u;
                chunk[w] |= (low11 << s);
                if (s > 21u) {
                    chunk[w + 1u] |= (low11 >> (32u - s));
                }
            } else if (needs_esc32_patch(c)) {
                patch_esc32.push_back(EscapePatch{static_cast<uint32_t>(u), raw});
            }
        }
    }
}

inline void apply_patch_reduce4_host(
    const uint16_t* const codes[4],
    const uint8_t* const block_emax[4],
    const uint32_t* const patch_low11[4],
    const EscapePatch* const patch_esc32[4],
    const size_t n_esc32[4],
    const uint32_t* uncert_idx,
    size_t n_uncert,
    uint16_t* out_bf16_bits
) {
    if (n_uncert == 0u) return;
    std::vector<float> vals(4u * n_uncert);
    for (int r = 0; r < 4; ++r) {
        float* vr = vals.data() + static_cast<size_t>(r) * n_uncert;
        for (size_t u = 0; u < n_uncert; ++u) {
            const uint32_t idx = uncert_idx[u];
            const uint16_t c = codes[r][idx];
            const uint8_t em = block_emax[r][idx >> 5];
            const uint32_t* chunk = patch_low11[r] + (u >> 5) * kPatchGroupWords;
            const uint32_t low11 = unpack_low11_from_chunk(chunk, static_cast<uint32_t>(u & 31u));
            vr[u] = reconstruct_from_low11(c, em, low11);
        }
        for (size_t e = 0; e < n_esc32[r]; ++e) {
            const EscapePatch ep = patch_esc32[r][e];
            if (ep.u_idx < n_uncert) {
                vr[ep.u_idx] = u32_to_f32(ep.raw_f32);
            }
        }
    }
    const float* v0 = vals.data() + 0u * n_uncert;
    const float* v1 = vals.data() + 1u * n_uncert;
    const float* v2 = vals.data() + 2u * n_uncert;
    const float* v3 = vals.data() + 3u * n_uncert;
    for (size_t u = 0; u < n_uncert; ++u) {
        out_bf16_bits[uncert_idx[u]] = reduce4_exact_bf16_bits(v0[u], v1[u], v2[u], v3[u]);
    }
}

// End-to-end host simulation of the full 4-rank CDFP-16 ReduceScatter protocol.
inline CodecStats run_full_protocol_host(
    const float* const inputs[4],
    size_t n,
    uint16_t* out_bf16_bits
) {
    const size_t nb = num_blocks(n);
    std::vector<uint16_t> codes_buf[4];
    std::vector<uint8_t> emax_buf[4];
    const uint16_t* codes_ptr[4];
    const uint8_t* emax_ptr[4];

    for (int r = 0; r < 4; ++r) {
        codes_buf[r].resize(n);
        emax_buf[r].resize(nb);
        encode_host(inputs[r], n, codes_buf[r].data(), emax_buf[r].data());
        codes_ptr[r] = codes_buf[r].data();
        emax_ptr[r] = emax_buf[r].data();
    }

    std::vector<uint32_t> bitmap(bitmap_words(n), 0u);
    std::vector<uint32_t> uncert_idx(n);
    const size_t n_uncert = certify_reduce4_host(
        codes_ptr, emax_ptr, n, out_bf16_bits, bitmap.data(), uncert_idx.data());

    std::vector<uint32_t> peer_uncert_idx(n_uncert);
    const size_t peer_n_uncert = bitmap_to_uncert_idx_host(bitmap.data(), n, peer_uncert_idx.data());

    std::vector<uint32_t> patch_low11_buf[4];
    std::vector<EscapePatch> patch_esc32_buf[4];
    const uint32_t* patch_low11_ptr[4];
    const EscapePatch* patch_esc32_ptr[4];
    size_t n_esc32[4];
    size_t total_esc32 = 0;
    size_t total_patch_bytes = 0;

    const size_t low11_w = patch_low11_words(peer_n_uncert);
    for (int r = 0; r < 4; ++r) {
        patch_low11_buf[r].resize(low11_w);
        pack_patch_host(inputs[r], codes_ptr[r], peer_uncert_idx.data(), peer_n_uncert,
                        patch_low11_buf[r].data(), patch_esc32_buf[r]);
        patch_low11_ptr[r] = patch_low11_buf[r].data();
        patch_esc32_ptr[r] = patch_esc32_buf[r].data();
        n_esc32[r] = patch_esc32_buf[r].size();
        total_esc32 += n_esc32[r];
        total_patch_bytes += sizeof(uint32_t) + low11_w * sizeof(uint32_t) +
                             n_esc32[r] * sizeof(EscapePatch);
    }

    apply_patch_reduce4_host(codes_ptr, emax_ptr, patch_low11_ptr, patch_esc32_ptr,
                             n_esc32, uncert_idx.data(), n_uncert, out_bf16_bits);

    CodecStats st{};
    st.num_elems = n;
    st.num_uncert = n_uncert;
    st.total_esc32 = total_esc32;
    st.round1_bytes_1r = round1_bytes(n);
    st.bitmap_bytes_1r = bitmap_bytes(n);
    st.patch_bytes_4r = total_patch_bytes;
    st.uncert_rate = (n > 0u) ? (static_cast<double>(n_uncert) / static_cast<double>(n)) : 0.0;
    const double avg_patch_1r = static_cast<double>(total_patch_bytes) * 0.25;
    const double total_1r = static_cast<double>(st.round1_bytes_1r + st.bitmap_bytes_1r) + avg_patch_1r;
    st.avg_bytes_per_elem = (n > 0u) ? (total_1r / static_cast<double>(n)) : 0.0;
    st.compression_ratio = st.avg_bytes_per_elem / 4.0;
    st.wire_reduction_x = (st.avg_bytes_per_elem > 0.0) ? (4.0 / st.avg_bytes_per_elem) : 1.0;
    return st;
}

}  // namespace ds41::cdfp16

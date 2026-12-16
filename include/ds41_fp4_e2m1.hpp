#pragma once

// ============================================================================
// include/ds41_fp4_e2m1.hpp — Canonical IEEE FP4 E2M1 Quantization (Ties-to-Even)
//
// Exact bit-for-bit parity across Host C++, CUDA kernels, and
// tools/golden_teacher_1214.py at all 7 FP4 E2M1 midpoints (both + and -):
//   0.25 -> 0.0 (code 0, even)
//   0.75 -> 1.0 (code 2, even)
//   1.25 -> 1.0 (code 2, even)
//   1.75 -> 2.0 (code 4, even)
//   2.50 -> 2.0 (code 4, even)
//   3.50 -> 4.0 (code 6, even)
//   5.00 -> 4.0 (code 6, even)
// ============================================================================

#include <cmath>
#include <cstdint>

namespace ds41 {

#ifdef __CUDACC__
#define DS41_FP4_HD __host__ __device__ __forceinline__
#else
#define DS41_FP4_HD inline
#endif

DS41_FP4_HD uint8_t encode_fp4_e2m1_nibble(float scaled) {
    const float s = (scaled < -6.0f) ? -6.0f : ((scaled > 6.0f) ? 6.0f : scaled);
    const uint8_t sign = (s < 0.0f) ? 8u : 0u;
    const float mag = (s < 0.0f) ? -s : s;
    uint8_t code;
    if (mag <= 0.25f)      code = 0u; // 0.0 (even)
    else if (mag < 0.75f)  code = 1u; // 0.5 (odd)
    else if (mag <= 1.25f) code = 2u; // 1.0 (even)
    else if (mag < 1.75f)  code = 3u; // 1.5 (odd)
    else if (mag <= 2.5f)  code = 4u; // 2.0 (even)
    else if (mag < 3.5f)   code = 5u; // 3.0 (odd)
    else if (mag <= 5.0f)  code = 6u; // 4.0 (even)
    else                   code = 7u; // 6.0 (odd)
    return static_cast<uint8_t>(sign | code);
}

DS41_FP4_HD float decode_fp4_e2m1_nibble(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

DS41_FP4_HD float quant_fp4_e2m1_scalar(float scaled) {
    return decode_fp4_e2m1_nibble(encode_fp4_e2m1_nibble(scaled));
}

#undef DS41_FP4_HD

} // namespace ds41

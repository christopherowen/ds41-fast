// ============================================================================
// tests/test_fp4_e2m1_midpoints_host.cpp — Astra P0-8 Host Unit Test
//
// Verifies IEEE round-to-nearest-even FP4 E2M1 quantization across ALL 7
// midpoints (both + and -), 1-ULP neighbors above/below each midpoint, all 16
// exact grid points, saturation, and nibble <-> scalar bit-exact parity.
// ============================================================================

#include "ds41_cpu_ref.hpp"
#include "ds41_fp4_e2m1.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

int g_failures = 0;

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

struct MidpointCase {
    float   mag;
    uint8_t expect_even_code;
    float   expect_even_val;
    uint8_t expect_below_code;
    float   expect_below_val;
    uint8_t expect_above_code;
    float   expect_above_val;
};

void test_all_7_midpoints_pos_and_neg() {
    // All 7 FP4 E2M1 midpoints between adjacent grid levels:
    //   0.0 (code 0, even)  <-- 0.25 --> 0.5 (code 1, odd)   => ties to 0.0 (code 0)
    //   0.5 (code 1, odd)   <-- 0.75 --> 1.0 (code 2, even)  => ties to 1.0 (code 2)
    //   1.0 (code 2, even)  <-- 1.25 --> 1.5 (code 3, odd)   => ties to 1.0 (code 2)
    //   1.5 (code 3, odd)   <-- 1.75 --> 2.0 (code 4, even)  => ties to 2.0 (code 4)
    //   2.0 (code 4, even)  <-- 2.50 --> 3.0 (code 5, odd)   => ties to 2.0 (code 4)
    //   3.0 (code 5, odd)   <-- 3.50 --> 4.0 (code 6, even)  => ties to 4.0 (code 6)
    //   4.0 (code 6, even)  <-- 5.00 --> 6.0 (code 7, odd)   => ties to 4.0 (code 6)
    const MidpointCase cases[7] = {
        {0.25f, 0u, 0.0f, 0u, 0.0f, 1u, 0.5f},
        {0.75f, 2u, 1.0f, 1u, 0.5f, 2u, 1.0f},
        {1.25f, 2u, 1.0f, 2u, 1.0f, 3u, 1.5f},
        {1.75f, 4u, 2.0f, 3u, 1.5f, 4u, 2.0f},
        {2.50f, 4u, 2.0f, 4u, 2.0f, 5u, 3.0f},
        {3.50f, 6u, 4.0f, 5u, 3.0f, 6u, 4.0f},
        {5.00f, 6u, 4.0f, 6u, 4.0f, 7u, 6.0f},
    };

    for (const auto& c : cases) {
        for (int sgn = 0; sgn < 2; ++sgn) {
            const float sign_mul = (sgn == 0) ? 1.0f : -1.0f;
            const uint8_t sign_bit = (sgn == 0) ? 0u : 8u;

            // 1. Exact midpoint -> MUST round to even code!
            const float mid = sign_mul * c.mag;
            const uint8_t nib = ds41::encode_fp4_e2m1_nibble(mid);
            const float q = ds41::quant_fp4_e2m1_scalar(mid);
            const float dec_ref = ds41::ref::decode_fp4_e2m1(nib);
            const float expect_val = sign_mul * c.expect_even_val;

            CHECK((nib & 7u) == c.expect_even_code, "midpoint magnitude code must be even");
            CHECK(nib == static_cast<uint8_t>(sign_bit | c.expect_even_code), "midpoint signed nibble");
            CHECK((nib & 1u) == 0u, "midpoint rounded code LSB must be 0 (even)");
            CHECK(q == expect_val, "midpoint scalar value");
            CHECK(f32_bits(q) == f32_bits(expect_val), "midpoint scalar IEEE sign+bits");
            CHECK(f32_bits(dec_ref) == f32_bits(q), "cpu_ref decode_fp4_e2m1 parity");

            // 2. 1 ULP toward zero -> strictly below midpoint
            const float below_mag = std::nextafter(c.mag, 0.0f);
            const float below = sign_mul * below_mag;
            const uint8_t nib_below = ds41::encode_fp4_e2m1_nibble(below);
            const float q_below = ds41::quant_fp4_e2m1_scalar(below);
            CHECK(nib_below == static_cast<uint8_t>(sign_bit | c.expect_below_code), "below-midpoint nibble");
            CHECK(f32_bits(q_below) == f32_bits(sign_mul * c.expect_below_val), "below-midpoint scalar");

            // 3. 1 ULP away from zero -> strictly above midpoint
            const float above_mag = std::nextafter(c.mag, std::numeric_limits<float>::infinity());
            const float above = sign_mul * above_mag;
            const uint8_t nib_above = ds41::encode_fp4_e2m1_nibble(above);
            const float q_above = ds41::quant_fp4_e2m1_scalar(above);
            CHECK(nib_above == static_cast<uint8_t>(sign_bit | c.expect_above_code), "above-midpoint nibble");
            CHECK(f32_bits(q_above) == f32_bits(sign_mul * c.expect_above_val), "above-midpoint scalar");
        }
    }
}

void test_grid_and_saturation() {
    static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint8_t code = 0; code < 8u; ++code) {
        for (uint8_t sbit : {uint8_t{0u}, uint8_t{8u}}) {
            const uint8_t nib = static_cast<uint8_t>(sbit | code);
            const float val = (sbit ? -kGrid[code] : kGrid[code]);
            const float dec = ds41::decode_fp4_e2m1_nibble(nib);
            const float dec_ref = ds41::ref::decode_fp4_e2m1(nib);
            CHECK(f32_bits(dec) == f32_bits(val), "decode_fp4_e2m1_nibble exact grid");
            CHECK(f32_bits(dec_ref) == f32_bits(val), "cpu_ref decode_fp4_e2m1 exact grid");
            if (code > 0u) {
                CHECK(ds41::encode_fp4_e2m1_nibble(val) == nib, "roundtrip nonzero grid");
                CHECK(f32_bits(ds41::quant_fp4_e2m1_scalar(val)) == f32_bits(val), "quant_scalar grid");
            }
        }
    }

    // Saturation checks
    CHECK(ds41::encode_fp4_e2m1_nibble(6.5f) == 7u, "clamp +6.5 -> +6.0");
    CHECK(ds41::encode_fp4_e2m1_nibble(1000.0f) == 7u, "clamp +1000 -> +6.0");
    CHECK(ds41::encode_fp4_e2m1_nibble(std::numeric_limits<float>::infinity()) == 7u, "clamp +inf -> +6.0");
    CHECK(ds41::encode_fp4_e2m1_nibble(-6.5f) == 15u, "clamp -6.5 -> -6.0");
    CHECK(ds41::encode_fp4_e2m1_nibble(-1000.0f) == 15u, "clamp -1000 -> -6.0");
    CHECK(ds41::encode_fp4_e2m1_nibble(-std::numeric_limits<float>::infinity()) == 15u, "clamp -inf -> -6.0");
    CHECK(ds41::quant_fp4_e2m1_scalar(0.0f) == 0.0f, "+0.0 -> +0.0");
    CHECK(ds41::quant_fp4_e2m1_scalar(-0.0f) == 0.0f, "-0.0 -> 0.0");
}

} // namespace

int main() {
    test_all_7_midpoints_pos_and_neg();
    test_grid_and_saturation();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_fp4_e2m1_midpoints_host: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("test_fp4_e2m1_midpoints_host: ALL PASSED (7/7 midpoints +/-, 1-ULP neighbors, 16 grid points, saturation)\n");
    return 0;
}

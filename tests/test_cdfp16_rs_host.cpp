// ============================================================================
// tests/test_cdfp16_rs_host.cpp — Host 0-ULP Exactness & Compression Test
//   for Certified CDFP-16 4-Rank FP32 -> BF16 ReduceScatter Wire Codec
// ============================================================================

#include "ds41_cdfp16_rs.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace ds41::cdfp16;

uint16_t ref_reduce4_bf16(float x0, float x1, float x2, float x3) {
    const float s = (x0 + x1) + (x2 + x3);
    return f32_to_bf16_rn_bits(s);
}

size_t verify_case(
    const char* name,
    const std::vector<float>& r0,
    const std::vector<float>& r1,
    const std::vector<float>& r2,
    const std::vector<float>& r3,
    CodecStats* stats_out = nullptr
) {
    const size_t n = r0.size();
    const float* inputs[4] = {r0.data(), r1.data(), r2.data(), r3.data()};
    std::vector<uint16_t> out(n, 0xBEEFu);
    CodecStats st = run_full_protocol_host(inputs, n, out.data());

    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t exp = ref_reduce4_bf16(r0[i], r1[i], r2[i], r3[i]);
        if (out[i] != exp) {
            if (diffs < 10) {
                std::fprintf(stderr,
                    "[FAIL] %s idx=%zu got=0x%04x exp=0x%04x "
                    "(x0=0x%08x x1=0x%08x x2=0x%08x x3=0x%08x)\n",
                    name, i, out[i], exp,
                    f32_to_u32(r0[i]), f32_to_u32(r1[i]),
                    f32_to_u32(r2[i]), f32_to_u32(r3[i]));
            }
            ++diffs;
        }
    }
    if (stats_out != nullptr) *stats_out = st;
    if (diffs != 0) {
        std::fprintf(stderr, "[FAIL] %s: %zu / %zu bit diffs!\n", name, diffs, n);
        std::exit(1);
    }
    std::printf("[PASS] %-36s n=%-8zu diffs=0  cert=%6.2f%%  B/elem=%.3f  ratio=%.4f (%.2fx)\n",
                name, n, (1.0 - st.uncert_rate) * 100.0,
                st.avg_bytes_per_elem, st.compression_ratio, st.wire_reduction_x);
    return diffs;
}

void test_directed_rounding_edge_cases() {
    auto check_rd_ru = [](uint32_t ua, uint32_t ub) {
        const float a = u32_to_f32(ua);
        const float b = u32_to_f32(ub);
        const float rd = fadd_rd(a, b);
        const float rn = a + b;
        const float ru = fadd_ru(a, b);
        if (std::isfinite(rd) && std::isfinite(rn) && std::isfinite(ru)) {
            if (!(rd <= rn && rn <= ru)) {
                std::fprintf(stderr, "[FAIL] rd<=rn<=ru violated for 0x%08x + 0x%08x\n", ua, ub);
                std::exit(1);
            }
        }
        const double real_s = static_cast<double>(a) + static_cast<double>(b);
        if (std::isfinite(rd) && static_cast<double>(rd) > real_s) {
            std::fprintf(stderr, "[FAIL] rd > real_s for 0x%08x + 0x%08x\n", ua, ub);
            std::exit(1);
        }
        if (std::isfinite(ru) && static_cast<double>(ru) < real_s) {
            std::fprintf(stderr, "[FAIL] ru < real_s for 0x%08x + 0x%08x\n", ua, ub);
            std::exit(1);
        }
    };

    const uint32_t specials[] = {
        0x00000000u, 0x80000000u,
        0x00000001u, 0x80000001u,
        0x007FFFFFu, 0x807FFFFFu,
        0x00800000u, 0x80800000u,
        0x3F800000u, 0xBF800000u,
        0x3F800001u, 0xBF800001u,
        0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F7FFFFEu, 0xFF7FFFFEu,
    };
    for (uint32_t ua : specials) {
        for (uint32_t ub : specials) {
            check_rd_ru(ua, ub);
        }
    }

    if (f32_to_u32(fadd_rd(0.0f, 0.0f)) != 0x00000000u) std::exit(2);
    if (f32_to_u32(fadd_rd(0.0f, -0.0f)) != 0x80000000u) std::exit(3);
    if (f32_to_u32(fadd_rd(-0.0f, -0.0f)) != 0x80000000u) std::exit(4);
    if (f32_to_u32(fadd_rd(1.0f, -1.0f)) != 0x80000000u) std::exit(5);
    if (f32_to_u32(fadd_ru(-0.0f, -0.0f)) != 0x80000000u) std::exit(6);
    if (f32_to_u32(fadd_ru(0.0f, -0.0f)) != 0x00000000u) std::exit(7);
    if (f32_to_u32(fadd_ru(1.0f, -1.0f)) != 0x00000000u) std::exit(8);
    if (f32_to_u32(fadd_rd(1.0f, u32_to_f32(0x00000001u))) != 0x3F800000u) std::exit(9);
    if (f32_to_u32(fadd_ru(1.0f, u32_to_f32(0x00000001u))) != 0x3F800001u) std::exit(10);
    if (f32_to_u32(fadd_rd(1.0f, u32_to_f32(0x80000001u))) != 0x3F7FFFFFu) std::exit(11);
    if (f32_to_u32(fadd_ru(1.0f, u32_to_f32(0x80000001u))) != 0x3F800000u) std::exit(12);
    if (f32_to_u32(fadd_rd(u32_to_f32(0x7F7FFFFFu), u32_to_f32(0x7F7FFFFFu))) != 0x7F7FFFFFu) std::exit(13);
    if (f32_to_u32(fadd_ru(u32_to_f32(0x7F7FFFFFu), u32_to_f32(0x7F7FFFFFu))) != 0x7F800000u) std::exit(14);
    std::printf("[PASS] directed_rounding_edge_cases\n");
}

void test_fail_closed_corrupt_metadata() {
    float lo = 0.0f, hi = 0.0f;
    if (decode_interval(0x0000u, 0u, lo, hi)) std::exit(20);
    if (decode_interval(0x0000u, 255u, lo, hi)) std::exit(21);
    if (decode_interval(static_cast<uint16_t>(3u << 12), 3u, lo, hi)) std::exit(22);
    if (decode_interval(static_cast<uint16_t>((7u << 12) | kMantBoundedTiny), 13u, lo, hi)) std::exit(23);
    if (decode_interval(static_cast<uint16_t>((7u << 12) | 0xE55u), 127u, lo, hi)) std::exit(24);
    if (decode_interval(static_cast<uint16_t>((7u << 12) | kMantHardEscape), 127u, lo, hi)) std::exit(25);
    std::printf("[PASS] fail_closed_corrupt_metadata\n");
}

void print_wire_projection(const char* tag, const CodecStats& st) {
    const double remote_elems_16k = 0.75 * 16384.0 * 5120.0;
    const double fp32_mb = remote_elems_16k * 4.0 / 1e6;
    const double cdfp16_mb = remote_elems_16k * st.avg_bytes_per_elem / 1e6;
    const double saved_ms_20l = 20.0 * (fp32_mb - cdfp16_mb) / 22.25;
    std::printf("       -> [%s] M=16384 H=5120 wire/L: FP32=%.2f MB -> CDFP-16=%.2f MB "
                "(%.2fx, save %.2f MB/L = %.1f ms/20L @ 200G, esc32=%.4f%%)\n",
                tag, fp32_mb, cdfp16_mb, st.wire_reduction_x, fp32_mb - cdfp16_mb, saved_ms_20l,
                100.0 * static_cast<double>(st.total_esc32) / (4.0 * static_cast<double>(st.num_elems)));
}

void test_realistic_distributions() {
    constexpr size_t N = 2000000u;
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // 1. Realistic MoE W2 TP4 partial sums (shared hidden direction + per-rank variance + outliers + zeros)
    {
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) r[k].resize(N);
        for (size_t i = 0; i < N; ++i) {
            const float ch_scale = ((i & 63u) == 7u) ? 4.0f : (((i & 15u) == 0u) ? 0.25f : 1.0f);
            const float shared = norm(rng) * ch_scale;
            for (int k = 0; k < 4; ++k) {
                const float p = uni(rng);
                if (p < 0.02f) {
                    r[k][i] = (p < 0.01f) ? 0.0f : -0.0f;
                } else {
                    r[k][i] = shared + norm(rng) * (0.25f * ch_scale);
                }
            }
        }
        CodecStats st{};
        verify_case("realistic_moe_w2_2M", r[0], r[1], r[2], r[3], &st);
        print_wire_projection("realistic_moe_w2", st);
        if (st.wire_reduction_x < 1.70) {
            std::fprintf(stderr, "[FAIL] Expected >= 1.70x on realistic_moe_w2_2M, got %.3fx\n",
                         st.wire_reduction_x);
            std::exit(30);
        }
    }

    // 2. Pure uncorrelated i.i.d. Gaussian N(0, 1) (2,000,000 elems)
    {
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(N);
            for (size_t i = 0; i < N; ++i) r[k][i] = norm(rng);
        }
        CodecStats st{};
        verify_case("iid_gaussian_uncorr_2M", r[0], r[1], r[2], r[3], &st);
        print_wire_projection("iid_gaussian", st);
        if (st.wire_reduction_x < 1.65) {
            std::fprintf(stderr, "[FAIL] Expected >= 1.65x on iid_gaussian_uncorr_2M, got %.3fx\n",
                         st.wire_reduction_x);
            std::exit(31);
        }
    }

    // 3. Harsh zero-mean heavy-outlier MoE (4x channel + 0.5% 8x spikes)
    {
        constexpr size_t M = 1000000u;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) r[k].resize(M);
        for (size_t i = 0; i < M; ++i) {
            const float ch_scale = ((i & 63u) == 7u) ? 4.0f : (((i & 15u) == 0u) ? 0.2f : 1.0f);
            for (int k = 0; k < 4; ++k) {
                const float p = uni(rng);
                if (p > 0.995f) r[k][i] = norm(rng) * ch_scale * 8.0f;
                else            r[k][i] = norm(rng) * ch_scale;
            }
        }
        CodecStats st{};
        verify_case("outlier_heavy_zeromean_1M", r[0], r[1], r[2], r[3], &st);
        print_wire_projection("outlier_zeromean", st);
    }
}

void test_adversarial_midpoints_and_ties() {
    std::vector<float> r[4];
    const uint32_t exps[] = {1u, 2u, 60u, 113u, 126u, 127u, 128u, 140u, 253u, 254u};
    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t e : exps) {
            for (uint32_t m7 = 0; m7 < 128; ++m7) {
                const uint32_t base_mid = (sign << 31) | (e << 23) | (m7 << 16) | 0x8000u;
                const int offsets[] = {-2, -1, 0, 1, 2};
                for (int off : offsets) {
                    const uint32_t target = static_cast<uint32_t>(static_cast<int64_t>(base_mid) + off);
                    const float t = u32_to_f32(target);
                    const float q = t * 0.25f;
                    const float rem = t - (q + q) - q;
                    r[0].push_back(q);
                    r[1].push_back(q);
                    r[2].push_back(q);
                    r[3].push_back(rem);
                }
            }
        }
    }
    verify_case("adversarial_bf16_midpoints", r[0], r[1], r[2], r[3]);
}

void test_adversarial_cancellation() {
    constexpr size_t N = 65536u;
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> big(-1000.0f, 1000.0f);
    std::normal_distribution<float> eps(0.0f, 1e-4f);
    std::vector<float> r[4];
    for (int k = 0; k < 4; ++k) r[k].resize(N);
    for (size_t i = 0; i < N; ++i) {
        const float a = big(rng);
        const float b = big(rng);
        r[0][i] = a + eps(rng);
        r[1][i] = -a;
        r[2][i] = b;
        r[3][i] = -b + eps(rng);
    }
    verify_case("adversarial_cancellation", r[0], r[1], r[2], r[3]);
}

void test_adversarial_specials_subnormals_spread() {
    std::vector<float> r[4];
    for (int m = 0; m < 16; ++m) {
        for (int k = 0; k < 4; ++k) {
            r[k].push_back(((m >> k) & 1) ? -0.0f : +0.0f);
        }
    }
    const uint32_t pool[] = {
        0x00000000u, 0x80000000u,
        0x00000001u, 0x80000001u,
        0x00007FFFu, 0x00008000u, 0x00008001u,
        0x007FFFFFu, 0x807FFFFFu,
        0x00800000u, 0x80800000u,
        0x07000000u, 0x87000000u,
        0x06800000u,
        0x3F800000u, 0xBF800000u,
        0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u,
        0x7FC00000u, 0x7FC00001u, 0x7F800001u, 0xFFC01234u,
    };
    constexpr size_t P = sizeof(pool) / sizeof(pool[0]);
    std::mt19937 rng(4242u);
    std::uniform_int_distribution<size_t> pick(0, P - 1);
    for (size_t i = 0; i < 16384u; ++i) {
        for (int k = 0; k < 4; ++k) {
            r[k].push_back(u32_to_f32(pool[pick(rng)]));
        }
    }
    for (int i = 0; i < 64; ++i) {
        r[0].push_back((i % 32 == 0) ? 1.5e35f : ((i % 3 == 0) ? 1.25e-35f : u32_to_f32(0x00001234u)));
        r[1].push_back((i % 32 == 1) ? -1.5e35f : ((i % 3 == 1) ? -1.25e-35f : u32_to_f32(0x80001234u)));
        r[2].push_back(1.0f);
        r[3].push_back(-1.0f + 1e-6f * static_cast<float>(i));
    }
    verify_case("adversarial_specials_subnorm_spread", r[0], r[1], r[2], r[3]);
}

void test_odd_lengths() {
    std::mt19937 rng(9999u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const size_t lens[] = {1, 2, 7, 31, 32, 33, 63, 64, 65, 95, 1000};
    for (size_t n : lens) {
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(n);
            for (size_t i = 0; i < n; ++i) r[k][i] = dist(rng);
        }
        char label[64];
        std::snprintf(label, sizeof(label), "odd_length_%zu", n);
        verify_case(label, r[0], r[1], r[2], r[3]);
    }
}

}  // namespace

int main() {
    test_directed_rounding_edge_cases();
    test_fail_closed_corrupt_metadata();
    test_realistic_distributions();
    test_adversarial_midpoints_and_ties();
    test_adversarial_cancellation();
    test_adversarial_specials_subnormals_spread();
    test_odd_lengths();
    std::printf("\nALL CDFP-16 HOST 0-ULP TESTS PASSED!\n");
    return 0;
}

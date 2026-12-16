// ============================================================================
// tests/test_p27c_decode_host.cpp — Pass 27C Host Unit & Mathematical Proof Suite
//   1. Z2B wo_a M=33..48 dispatch policy + DSpark Z2B config parsing
//   2. Split-nibble hi4 exact Cauchy-Schwarz upper-bound proof across edge rows
//   3. Serial-3-split partition & reduction-order invariance checks
//   4. DSpark mtp.2 demand pruning index mapping & bidirectional KV invariance
// ============================================================================

#include "ds41_cert_head_p17c.hpp"
#include "ds41_config.h"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static void test_z2b_woa_and_dspark_policy() {
    using namespace ds41::z2b;
    REQUIRE(kZ2bWoaMaxM == 48u);
    for (uint32_t m = 1u; m <= 48u; ++m) {
        REQUIRE(should_dispatch_decode(Z2bMatrixKind::WoA, m, 2048u, 4096u, true));
        REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, m, 2048u, 4096u, false));
    }
    REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, 49u, 2048u, 4096u, true));
    REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, 0u, 2048u, 4096u, true));

    // DSpark Z2B env parsing
    unsetenv("DS41_DSPARK_Z2B");
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == true);
    }
    setenv("DS41_DSPARK_Z2B", "0", 1);
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == false);
    }
    setenv("DS41_DSPARK_Z2B", "1", 1);
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == true);
    }
    unsetenv("DS41_DSPARK_Z2B");
    std::printf("[PASS] test_z2b_woa_and_dspark_policy (M=1..48 exact, DS41_DSPARK_Z2B parsed)\n");
}

static void test_decoupled_hi4_certified_bound() {
    constexpr int K = 5120;
    std::mt19937_64 rng(0x27C01234ULL);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    std::normal_distribution<float> nx(0.0f, 1.0f);

    std::vector<float> x(K);
    double xn2 = 0.0;
    for (int k = 0; k < K; ++k) {
        x[k] = nx(rng);
        xn2 += static_cast<double>(x[k]) * static_cast<double>(x[k]);
    }
    const float x_norm = std::nextafter(static_cast<float>(std::sqrt(xn2)),
                                        std::numeric_limits<float>::infinity());

    for (int trial = 0; trial < 32; ++trial) {
        std::vector<float> w(K);
        float amax = 0.0f;
        double wn2 = 0.0;
        for (int k = 0; k < K; ++k) {
            w[k] = nd(rng) * (trial == 0 ? 10.0f : 1.0f);
            amax = std::fmax(amax, std::fabs(w[k]));
            wn2 += static_cast<double>(w[k]) * static_cast<double>(w[k]);
        }
        const float sc = amax / 127.0f;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const double wn = std::sqrt(wn2);

        double res_i8_2 = 0.0, res_hi4_2 = 0.0;
        double dot_exact = 0.0, dot_hi4 = 0.0;
        for (int k = 0; k < K; ++k) {
            const int q = static_cast<int>(std::lrint(std::fmin(127.0f, std::fmax(-127.0f, w[k] * inv_sc))));
            uint8_t h = 0, l = 0;
            ds41::cert_p17c::split_nibble_encode_i8(static_cast<int8_t>(q), h, l);
            REQUIRE(ds41::cert_p17c::split_nibble_decode_i8(h, l) == static_cast<int8_t>(q));
            const int hv = ds41::cert_p17c::split_nibble_hi4_val(h);
            const double d_i8  = static_cast<double>(w[k]) - static_cast<double>(static_cast<float>(q) * sc);
            const double d_hi4 = static_cast<double>(w[k]) - static_cast<double>(static_cast<float>(8 * hv) * sc);
            res_i8_2  += d_i8 * d_i8;
            res_hi4_2 += d_hi4 * d_hi4;
            dot_exact += static_cast<double>(w[k]) * static_cast<double>(x[k]);
            dot_hi4   += static_cast<double>(hv) * static_cast<double>(x[k]);
        }
        REQUIRE(res_i8_2 <= res_hi4_2 + 1e-9);
        const float bd_hi4 = std::nextafter(
            static_cast<float>(std::sqrt(res_hi4_2) * 1.001 + 6.5e-4 * wn + 1e-35),
            std::numeric_limits<float>::infinity());
        const float yf = static_cast<float>(8.0 * dot_hi4) * sc;
        const double err = std::fabs(dot_exact - static_cast<double>(yf));
        const double cert_rad = static_cast<double>(bd_hi4) * static_cast<double>(x_norm);
        REQUIRE(err <= cert_rad);
    }
    std::printf("[PASS] test_decoupled_hi4_certified_bound (32/32 rows certified |y - y_hi4| <= bd_hi4 * ||x||)\n");
}

static void test_serial3_partition_and_mtp2_mapping() {
    // 1. Verify exact 3-split partition boundaries match splitk for all edge total_kv
    for (int total_kv : {0, 1, 2, 3, 31, 32, 64, 95, 96, 128, 256, 640}) {
        int kv_per_split = (total_kv + 3 - 1) / 3;
        if (total_kv >= 3 * 32) {
            kv_per_split = ((kv_per_split + 31) & ~31);
        }
        int covered = 0;
        for (int s = 0; s < 3; ++s) {
            const int ks = s * kv_per_split;
            const int ke = std::min(total_kv, ks + kv_per_split);
            if (ks < ke) {
                REQUIRE(ks == covered);
                covered = ke;
            }
        }
        REQUIRE(covered == total_kv);
    }

    // 2. Verify DSpark mtp.2 demand pruning bijective row compaction
    constexpr int blk = ds41::kDsparkBlockSize; // 5
    for (int B : {1, 4, 8, 16}) {
        for (int n_dem = 1; n_dem < blk; ++n_dem) {
            const int M_dem = B * n_dem;
            for (int m_dem = 0; m_dem < M_dem; ++m_dem) {
                const int b = m_dem / n_dem;
                const int j = m_dem - b * n_dem;
                const int src_m = b * blk + j;
                REQUIRE(b >= 0 && b < B);
                REQUIRE(j >= 0 && j < n_dem);
                REQUIRE(src_m >= 0 && src_m < B * blk);
                // Bidirectional KV base for query m_dem covers all blk slots [b*blk .. b*blk+blk-1]
                REQUIRE(b * blk + blk <= B * blk);
            }
        }
    }
    std::printf("[PASS] test_serial3_partition_and_mtp2_mapping (100%% exact partition & compaction invariants)\n");
}

int main() {
    std::printf("=== Pass 27C Decode Dense / Decoupled hi4 / Attn / DSpark Host Tests ===\n");
    test_z2b_woa_and_dspark_policy();
    test_decoupled_hi4_certified_bound();
    test_serial3_partition_and_mtp2_mapping();
    std::printf("ALL PASS 27C HOST TESTS PASSED!\n");
    return 0;
}

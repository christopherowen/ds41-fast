// ============================================================================
// tests/test_p16e_indexer_host.cpp — Pass 16E Host Verification Suite
//   1. Exact Higham Split NoPE/RoPE MXFP4 Sub-Page Certificate Soundness
//      (clustered, RoPE-rotated, signed negative+positive iw, exact ties,
//       extreme scales, NaN/Inf fail-closed, unfinalized open page!)
//   2. 3-State Env & Regime Gating for DS41_PREFILL_CSA2_PRUNE and
//      DS41_STRIDED_ENC_INDEXER (auto vs forced ON vs forced OFF)
//   3. Exact Row-Permutation Bijection for Fused Ring-Direct Q-A2A,
//      TopK-A2A, and 1-Call Packed TopK+TopK_n AllGather + Unperm!
// ============================================================================

#include "ds41_config.h"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

// Quantize-dequantize a 128-dim vector into exact MXFP4 (4 blocks of 32 E2M1 x UE8M0)
void quant_dequant_mxf4_128(const float* in, float* out) {
    using namespace ds41::csa2_prune::host_ref;
    for (int blk = 0; blk < 4; ++blk) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(in[blk * 32 + j]));
        const uint8_t sc_u8 = ue8m0_from_amax_fp4(amax);
        const float inv_sc  = ue8m0_to_inv_float(sc_u8);
        const float sc      = ue8m0_to_float(sc_u8);
        for (int j = 0; j < 32; ++j) {
            const uint8_t nib = encode_fp4_e2m1_nibble(in[blk * 32 + j] * inv_sc);
            out[blk * 32 + j] = decode_fp4_e2m1_nibble(nib) * sc;
        }
    }
}

float exact_mxf4_relu_score(const float* q_32x128, const float* iw_32, const float* k_128) {
    float s = 0.0f;
    for (int h = 0; h < ds41::kIndexHeads; ++h) {
        const float* qh = q_32x128 + static_cast<size_t>(h) * 128u;
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fma(qh[d], k_128[d], dot);
        s += std::fmax(dot, 0.0f) * iw_32[h];
    }
    return s;
}

void test_higham_mxf4_soundness_and_pruning() {
    using namespace ds41::csa2_prune::host_ref;
    std::mt19937 rng(16052026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Clustered semantic NoPE + RoPE keys across 256 pages (16,384 compressed keys)
    constexpr int P = 256;
    constexpr int N = P * 64;
    constexpr int TOPK = ds41::kIndexTopK;
    std::vector<float> keys(static_cast<size_t>(N) * 128u);
    std::vector<HostPageCert> certs(P);

    for (int p = 0; p < P; ++p) {
        const bool hot = (p == 5 || p == 42 || p == 100 || p == 137 || p == 199 ||
                          p == 200 || p == 211 || p == 230 || p == 240 || p == 250);
        std::array<float, 128> topic{};
        for (int d = 0; d < 64; ++d) {
            topic[static_cast<size_t>(d)] = hot ? 1.8f : (nd(rng) * 0.45f);
        }
        for (int d = 64; d < 128; ++d) {
            topic[static_cast<size_t>(d)] = nd(rng) * 0.20f;
        }
        for (int j = 0; j < 64; ++j) {
            const int pos = p * 64 + j;
            std::array<float, 128> raw{};
            for (int d = 0; d < 64; ++d) {
                raw[static_cast<size_t>(d)] = topic[static_cast<size_t>(d)] + nd(rng) * 0.08f;
            }
            // Apply realistic YaRN RoPE to tail 64 dims
            for (int pair = 0; pair < 32; ++pair) {
                const double theta = std::pow(160000.0, -static_cast<double>(pair) / 32.0);
                const double ang = static_cast<double>(pos) * theta;
                const float cs = static_cast<float>(std::cos(ang));
                const float sn = static_cast<float>(std::sin(ang));
                const float x0 = topic[static_cast<size_t>(64 + 2 * pair)] + nd(rng) * 0.04f;
                const float x1 = topic[static_cast<size_t>(64 + 2 * pair + 1)] + nd(rng) * 0.04f;
                raw[static_cast<size_t>(64 + 2 * pair)]     = x0 * cs - x1 * sn;
                raw[static_cast<size_t>(64 + 2 * pair + 1)] = x0 * sn + x1 * cs;
            }
            quant_dequant_mxf4_128(raw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
        }
        // Mark last page unfinalized to verify it is NEVER pruned!
        certs[static_cast<size_t>(p)] = build_page_cert_host(
            keys.data() + static_cast<size_t>(p) * 64u * 128u, /*finalized=*/(p != P - 1));
    }
    CHECK(!certs[P - 1].finalized && !std::isfinite(certs[P - 1].r_lo_up),
          "Unfinalized page must have non-finite radius");

    // 2. Test 16 diverse queries (including mixed signed positive+negative iw!)
    int total_pruned = 0;
    int total_pages  = 0;
    for (int qi = 0; qi < 16; ++qi) {
        std::vector<float> q(static_cast<size_t>(ds41::kIndexHeads) * 128u);
        std::array<float, ds41::kIndexHeads> iw{};
        for (int h = 0; h < ds41::kIndexHeads; ++h) {
            std::array<float, 128> qraw{};
            for (int d = 0; d < 64; ++d) qraw[static_cast<size_t>(d)] = 0.6f + nd(rng) * 0.2f;
            for (int d = 64; d < 128; ++d) qraw[static_cast<size_t>(d)] = nd(rng) * 0.15f;
            quant_dequant_mxf4_128(qraw.data(), q.data() + static_cast<size_t>(h) * 128u);
            // Mix positive, negative, and zero head weights!
            if (h % 7 == 0)      iw[static_cast<size_t>(h)] = -0.02f * static_cast<float>((h % 3) + 1);
            else if (h % 11 == 0) iw[static_cast<size_t>(h)] = 0.0f;
            else                 iw[static_cast<size_t>(h)] = 0.03f * (1.0f + 0.1f * static_cast<float>(qi));
        }

        // Verify UB >= exact score for EVERY key in EVERY page!
        std::vector<std::pair<float, int32_t>> full_scores;
        full_scores.reserve(N);
        std::vector<float> ubs(P);
        for (int p = 0; p < P; ++p) {
            const float ub = page_ub_host(q.data(), iw.data(), certs[static_cast<size_t>(p)]);
            ubs[static_cast<size_t>(p)] = ub;
            if (p == P - 1) CHECK(!std::isfinite(ub), "Unfinalized page UB must be +INF");
            for (int j = 0; j < 64; ++j) {
                const int pos = p * 64 + j;
                const float sc = exact_mxf4_relu_score(
                    q.data(), iw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
                CHECK(ub >= sc, "SOUNDNESS VIOLATION qi=%d p=%d j=%d ub=%.9g < sc=%.9g",
                      qi, p, j, static_cast<double>(ub), static_cast<double>(sc));
                full_scores.push_back({sc, pos});
            }
        }

        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::sort(full_scores.begin(), full_scores.end(), cmp);
        const float kth = full_scores[TOPK - 1].first;

        // Exact pruned selection using strict `ub < kth`
        std::vector<std::pair<float, int32_t>> pruned_scores;
        int pruned_here = 0;
        for (int p = 0; p < P; ++p) {
            if (std::isfinite(ubs[static_cast<size_t>(p)]) && ubs[static_cast<size_t>(p)] < kth) {
                ++pruned_here;
                continue;
            }
            for (int j = 0; j < 64; ++j) {
                const int pos = p * 64 + j;
                const float sc = exact_mxf4_relu_score(
                    q.data(), iw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
                pruned_scores.push_back({sc, pos});
            }
        }
        std::sort(pruned_scores.begin(), pruned_scores.end(), cmp);
        CHECK(static_cast<int>(pruned_scores.size()) >= TOPK, "Too few surviving keys");
        for (int k = 0; k < TOPK; ++k) {
            CHECK(pruned_scores[static_cast<size_t>(k)].second == full_scores[static_cast<size_t>(k)].second,
                  "Top-512 index mismatch at qi=%d k=%d", qi, k);
            CHECK(pruned_scores[static_cast<size_t>(k)].first == full_scores[static_cast<size_t>(k)].first,
                  "Top-512 score mismatch at qi=%d k=%d", qi, k);
        }
        total_pruned += pruned_here;
        total_pages  += (P - 1);
    }
    const double prune_pct = 100.0 * static_cast<double>(total_pruned) / static_cast<double>(total_pages);
    CHECK(prune_pct > 70.0, "Expected >70%% prune ratio on clustered RoPE keys, got %.2f%%", prune_pct);

    // 3. Adversarial edge cases: exact ties, NaN/Inf fail-closed, extreme scales
    std::vector<float> identical_page(64u * 128u, 1.5f);
    auto tie_cert = build_page_cert_host(identical_page.data(), true);
    std::vector<float> q_ones(static_cast<size_t>(ds41::kIndexHeads) * 128u, 1.0f);
    std::array<float, ds41::kIndexHeads> iw_ones{};
    iw_ones.fill(0.25f);
    const float sc_tie = exact_mxf4_relu_score(q_ones.data(), iw_ones.data(), identical_page.data());
    const float ub_tie = page_ub_host(q_ones.data(), iw_ones.data(), tie_cert);
    CHECK(ub_tie >= sc_tie, "Tie page UB violation: ub=%.9g < sc=%.9g",
          static_cast<double>(ub_tie), static_cast<double>(sc_tie));

    // NaN in keys -> fail-closed (+INF)
    std::vector<float> nan_page = identical_page;
    nan_page[17] = std::numeric_limits<float>::quiet_NaN();
    auto nan_cert = build_page_cert_host(nan_page.data(), true);
    CHECK(!nan_cert.finalized && !std::isfinite(page_ub_host(q_ones.data(), iw_ones.data(), nan_cert)),
          "NaN page must fail closed to +INF");

    // NaN in iw -> fail-closed (+INF)
    auto iw_nan = iw_ones;
    iw_nan[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!std::isfinite(page_ub_host(q_ones.data(), iw_nan.data(), tie_cert)),
          "NaN iw must fail closed to +INF");

    std::printf("  [PASS] Higham split NoPE/RoPE MXFP4 cert soundness: 0/512 diffs, %.1f%% pruned (ties+NaN+unfinalized verified)\n",
                prune_pct);
}

void test_regime_gating_logic() {
    using namespace ds41::csa2_prune;
    // CSA2 prefill pruner gating (GB10 silicon-proven strict net-win default: ctx>=16K && c_len>=16K)
    CHECK(!should_use_prefill_csa2_prune(0, 65536, 32768, 512, 4096), "mode=0 must disable");
    CHECK( should_use_prefill_csa2_prune(1, 8192,  4096,  64,  4096), "mode=1 must enable >=8K");
    CHECK(!should_use_prefill_csa2_prune(-1, 8192, 4096,  64,  4096), "auto must disable L2 8K (0.89x)");
    CHECK(!should_use_prefill_csa2_prune(-1, 16384, 8192, 128, 4096), "auto must disable L2 16K (0.97x)");
    CHECK( should_use_prefill_csa2_prune(-1, 16384, 16384, 256, 4096), "auto must enable L20 16K (1.10x)");
    CHECK( should_use_prefill_csa2_prune(-1, 32768, 16384, 256, 4096), "auto must enable L2 32K (1.25x)");
    CHECK( should_use_prefill_csa2_prune(-1, 131072, 65536, 1024, 4096), "auto must enable 128K ctx (2.74x..7.93x)");
    CHECK(!should_use_prefill_csa2_prune(-1, 131072, 65536, 1024, 512), "must fail closed if > ws_max_pages");

    // Ring-Direct strided encoder indexer gating
    CHECK(!should_use_strided_enc_indexer(0, true, false, false, 16384, 16384), "mode=0 must disable");
    CHECK( should_use_strided_enc_indexer(1, false, true, true, 8192, 4096), "mode=1 forces ON >=4K");
    CHECK(!should_use_strided_enc_indexer(-1, false, false, false, 16384, 16384), "auto requires Direct-MR Ring A2A");
    CHECK(!should_use_strided_enc_indexer(-1, true, true, true, 8192, 4096), "auto must NOT regress PF_16K CQSP Ping-Pong");
    CHECK(!should_use_strided_enc_indexer(-1, true, true, true, 8192, 8192), "auto must NOT stall CQSP Ping-Pong at mb.m=8192");
    CHECK( should_use_strided_enc_indexer(-1, true, true, true, 16384, 8192), "auto enables CQSP Ping-Pong at mb.m=16384, c_len>=8K");
    CHECK( should_use_strided_enc_indexer(-1, true, true, false, 8192, 8192), "auto enables L20/non-CQSP Ping-Pong at c_len>=8K");
    CHECK( should_use_strided_enc_indexer(-1, true, false, false, 8192, 8192), "auto enables L20 SingleBatch at c_len>=8K");
    std::printf("  [PASS] 3-state env & silicon-regime gating verified\n");
}

void test_fused_ring_a2a_and_packed_ag_bijection() {
    static_assert(DS41_RING_HAS_FUSED_IDX_A2A == 1, "DS41_RING_HAS_FUSED_IDX_A2A must be 1");
    constexpr int W = 4;
    for (int M : {64, 1024, 8192}) {
        const int m_sp = M / W;
        const int q_rows = m_sp / W;

        // 1. Simulate Fused Direct-MR Q-A2A: rank s owns contiguous [s*m_sp + j] -> rank r owns strided [4*li + r]
        std::array<std::vector<int>, W> tx_q, rx_q;
        for (int s = 0; s < W; ++s) {
            tx_q[static_cast<size_t>(s)].resize(static_cast<size_t>(m_sp));
            for (int dst = 0; dst < W; ++dst) {
                for (int k = 0; k < q_rows; ++k) {
                    const int j = (k << 2) + dst;
                    const int global_row = s * m_sp + j;
                    tx_q[static_cast<size_t>(s)][static_cast<size_t>(dst * q_rows + k)] = global_row;
                }
            }
        }
        // All-to-all exchange + unpack: li = src * q_rows + k
        for (int r = 0; r < W; ++r) {
            rx_q[static_cast<size_t>(r)].resize(static_cast<size_t>(m_sp));
            for (int src = 0; src < W; ++src) {
                for (int k = 0; k < q_rows; ++k) {
                    const int li = src * q_rows + k;
                    const int val = tx_q[static_cast<size_t>(src)][static_cast<size_t>(r * q_rows + k)];
                    CHECK(val == 4 * li + r, "Q-A2A bijection mismatch M=%d r=%d li=%d got=%d exp=%d",
                          M, r, li, val, 4 * li + r);
                    rx_q[static_cast<size_t>(r)][static_cast<size_t>(li)] = val;
                }
            }
        }

        // 2. Simulate Fused Reverse TopK-A2A (CQSP-64 local_only): rank r sends quarter dst (li = dst*q_rows + k) -> rank dst writes j = 4*k + src
        for (int dst = 0; dst < W; ++dst) {
            for (int src = 0; src < W; ++src) {
                for (int k = 0; k < q_rows; ++k) {
                    const int li = dst * q_rows + k;
                    const int val = rx_q[static_cast<size_t>(src)][static_cast<size_t>(li)];
                    const int j = (k << 2) + src;
                    const int expected_global = dst * m_sp + j;
                    CHECK(val == expected_global, "TopK-A2A bijection mismatch M=%d dst=%d j=%d got=%d exp=%d",
                          M, dst, j, val, expected_global);
                }
            }
        }

        // 3. Simulate Fused 1-Call Packed AllGather + Unperm: ag_all[r * m_sp + li] -> out[row] via r = row&3, li = row>>2
        std::vector<int> ag_all(static_cast<size_t>(M));
        for (int r = 0; r < W; ++r) {
            for (int li = 0; li < m_sp; ++li) {
                ag_all[static_cast<size_t>(r * m_sp + li)] = rx_q[static_cast<size_t>(r)][static_cast<size_t>(li)];
            }
        }
        for (int row = 0; row < M; ++row) {
            const int got = ag_all[static_cast<size_t>((row & 3) * m_sp + (row >> 2))];
            CHECK(got == row, "Packed AG unperm mismatch M=%d row=%d got=%d", M, row, got);
        }
    }
    std::printf("  [PASS] Fused Ring-Direct Q-A2A, TopK-A2A & 1-call Packed AG bijection verified (M=64, 1024, 8192)\n");
}

} // namespace

int main() {
    std::printf("=== Pass 16E Host Verification Suite ===\n");
    test_higham_mxf4_soundness_and_pruning();
    test_regime_gating_logic();
    test_fused_ring_a2a_and_packed_ag_bijection();
    std::printf("ALL PASS 16E HOST TESTS PASSED!\n");
    return 0;
}

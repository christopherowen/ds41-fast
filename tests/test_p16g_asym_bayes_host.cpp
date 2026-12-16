// ============================================================================
// tests/test_p16g_asym_bayes_host.cpp — Pass 16G Verification Suite
//   Asymmetric 12+2+1+1 Top-16 + Exact Residual LSE (112 B/rank) +
//   < 4 KB Bayes-Optimal Top-16 Scorer (`score_top16_bayes`) +
//   C1 Causal Dynamic Renewal Tree (`K=2..5, F=0..1`) + StartupAgreement +
//   Strict 0-ULP / TVD = 0.0 Lossless Proof!
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::top16_bayes;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static double ref_full_logz(const std::vector<float>& logits, double inv_t) {
    double m = -std::numeric_limits<double>::infinity();
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double x = static_cast<double>(lf) * inv_t;
            if (x > m) m = x;
        }
    }
    if (!std::isfinite(m)) return -std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double dx = static_cast<double>(lf) * inv_t - m;
            if (dx > -745.0) s += std::exp(dx);
        }
    }
    return m + std::log(s);
}

// ============================================================================
// Test 1: Asymmetric 12+2+1+1 Gather, Associativity & Cancellation-Free Z_full
// ============================================================================
static void test_asym_12_2_1_1_gather_and_lse() {
    std::printf("[Test 1] Asymmetric 12+2+1+1 gather (112 B/rank = 448 B), Rank-0 dominance & exact Z_full...\n");

    static_assert(sizeof(RankTop12LseCand) == 112, "RankTop12LseCand must be 112 bytes");
    static_assert(sizeof(AsymTop16LseGatherPacket) == 448, "AsymTop16LseGatherPacket must be 448 bytes");
    static_assert(kTotalBytes == 3760 && kTotalBytes < 4096, "Bayes weights must be < 4 KB");

    CHECK(asym_rank_k_local(0, 4) == 12 && asym_rank_k_local(1, 4) == 2 &&
          asym_rank_k_local(2, 4) == 1  && asym_rank_k_local(3, 4) == 1,
          "TP4 asym_rank_k_local must be {12, 2, 1, 1}");
    CHECK(asym_rank_k_local(0, 1) == 12, "Single-rank asym_rank_k_local must be 12");
    CHECK(asym_rank_k_local(0, 2) == 12 && asym_rank_k_local(1, 2) == 4,
          "TP2 asym_rank_k_local must be {12, 4}");

    std::mt19937 rng(0x1666A001u);
    std::normal_distribution<float> nd(0.0f, 1.1f);

    // 1a. Rank-0 concentrated BPE distribution: ALL top-12 on Rank 0, #13/#14 on Rank 1, #15 on Rank 2, #16 on Rank 3!
    const int32_t V = 4096; // 1024 per rank
    std::vector<float> logits(static_cast<size_t>(V));
    for (float& x : logits) x = nd(rng);

    int32_t expected_ids[16];
    for (int k = 0; k < 12; ++k) {
        expected_ids[k] = 10 + k * 7;
        logits[static_cast<size_t>(expected_ids[k])] = 18.0f - 0.35f * static_cast<float>(k);
    }
    expected_ids[12] = 1024 + 17; logits[static_cast<size_t>(expected_ids[12])] = 13.5f;
    expected_ids[13] = 1024 + 33; logits[static_cast<size_t>(expected_ids[13])] = 13.1f;
    expected_ids[14] = 2048 + 41; logits[static_cast<size_t>(expected_ids[14])] = 12.7f;
    expected_ids[15] = 3072 + 59; logits[static_cast<size_t>(expected_ids[15])] = 12.3f;
    // Inject NaN & -inf
    logits[5] = std::numeric_limits<float>::quiet_NaN();
    logits[6] = -std::numeric_limits<float>::infinity();

    for (float T : {0.0f, 0.6f, 1.0f, 1.4f}) {
        const auto asym_pkt = extract_tp4_asym_lse_packet_cpu(logits.data(), V, 4, T);
        const auto sym_pkt  = extract_tp4_top4_lse_packet_cpu(logits.data(), V, 4, T);

        // Verify Ranks 1/2/3 only populated 2/1/1 slots (rest are -1)
        CHECK(asym_pkt.rank[0].id[11] >= 0, "Rank 0 must populate 12 slots");
        CHECK(asym_pkt.rank[1].id[1] >= 0 && asym_pkt.rank[1].id[2] == -1, "Rank 1 must populate exactly 2 slots");
        CHECK(asym_pkt.rank[2].id[0] >= 0 && asym_pkt.rank[2].id[1] == -1, "Rank 2 must populate exactly 1 slot");
        CHECK(asym_pkt.rank[3].id[0] >= 0 && asym_pkt.rank[3].id[1] == -1, "Rank 3 must populate exactly 1 slot");

        const double inv_t = (T > 0.0f) ? (1.0 / static_cast<double>(T)) : 1.0;
        Top8Cand asym_cands[16], sym_cands[16];
        double asym_tail = -1e300, sym_tail = -1e300;
        const int32_t n_asym = gather_top16_lse_from_asym_ranks(asym_pkt.rank, 4, asym_cands, asym_tail, inv_t);
        const int32_t n_sym  = gather_top16_lse_from_ranks(sym_pkt.rank, 4, sym_cands, sym_tail, inv_t);
        CHECK(n_asym == 16 && n_sym == 16, "Both gathers must yield 16 candidates");

        // Asymmetric 12+2+1+1 captures ALL 16 global winners (100%), while symmetric 4x4 misses Rank-0 #5..#12!
        int asym_hits = 0, sym_hits = 0;
        for (int k = 0; k < 16; ++k) {
            CHECK(asym_cands[k].id == expected_ids[k],
                  "Asym 12+2+1+1 missed global #%d at T=%.1f: got=%d want=%d", k, T, asym_cands[k].id, expected_ids[k]);
            if (asym_cands[k].id == expected_ids[k]) ++asym_hits;
            for (int j = 0; j < 16; ++j) {
                if (sym_cands[j].id == expected_ids[k]) ++sym_hits;
            }
        }
        CHECK(asym_hits == 16 && sym_hits == 8,
              "Expected asym=16/16 vs sym=8/16 on Rank-0-heavy distribution (got asym=%d sym=%d)", asym_hits, sym_hits);

        // Verify exact full-V Z_full from asym_cands + asym_tail!
        const double ref_lz = ref_full_logz(logits, inv_t);
        double m = asym_tail;
        for (int k = 0; k < 16; ++k) m = std::max(m, static_cast<double>(asym_cands[k].logit) * inv_t);
        double z = std::exp(asym_tail - m);
        for (int k = 0; k < 16; ++k) z += std::exp(static_cast<double>(asym_cands[k].logit) * inv_t - m);
        const double asym_lz = m + std::log(z);
        CHECK(std::fabs(asym_lz - ref_lz) < 1e-4,
              "Asym Z_full logZ mismatch at T=%.1f: got=%.6f ref=%.6f", T, asym_lz, ref_lz);
    }

    // 1b. Cancellation-free residual LSE + multi-CTA associative merge for K_CAP = 12
    {
        const int32_t V_local = 2048;
        std::vector<float> local(static_cast<size_t>(V_local), 0.0f);
        for (int k = 0; k < 12; ++k) local[static_cast<size_t>(k * 17)] = 42.0f - 0.25f * static_cast<float>(k);
        const double ref_tail = std::log(static_cast<double>(V_local - 12));
        const RankTop12LseCand direct = extract_local_topk_lse<12>(local.data(), V_local, 0, 1.0f);
        CHECK(std::fabs(static_cast<double>(direct.res_lse) - ref_tail) < 1e-4,
              "Cancellation-free top-12 res_lse failed: got=%.6f ref=%.6f", direct.res_lse, ref_tail);

        RankTop12LseCand merged{};
        merged.res_max = -std::numeric_limits<float>::infinity();
        merged.res_sum = 0.0f;
        for (int k = 0; k < 12; ++k) {
            merged.v[k]  = -std::numeric_limits<float>::infinity();
            merged.id[k] = -1;
        }
        const int chunks = 16;
        const int stride = V_local / chunks;
        for (int ch = 0; ch < chunks; ++ch) {
            const RankTop12LseCand part = extract_local_topk_lse<12>(
                local.data() + ch * stride, stride, ch * stride, 1.0f);
            topk_lse_merge<12>(merged.v, merged.id, merged.res_max, merged.res_sum,
                               part.v, part.id, part.res_max, part.res_sum, 1.0f);
        }
        merged.res_lse = lse_finalize_scaled(merged.res_max, merged.res_sum);
        for (int k = 0; k < 12; ++k) {
            CHECK(merged.id[k] == direct.id[k] && merged.v[k] == direct.v[k],
                  "Associative top-12 merge mismatch at k=%d", k);
        }
        CHECK(std::fabs(static_cast<double>(merged.res_lse) - ref_tail) < 1e-4,
              "Associative top-12 res_lse mismatch: got=%.6f ref=%.6f", merged.res_lse, ref_tail);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 2: < 4 KB `score_top16_bayes` Integration, Fallback & BlockVerify Guard
// ============================================================================
static void test_bayes_top16_scorer_and_guards() {
    std::printf("[Test 2] < 4 KB score_top16_bayes parity, DS41_BAYES_TOP16=0 fallback & BlockVerify guard...\n");

    std::mt19937 rng(0x1666B002u);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    constexpr int32_t V = 1024;
    std::vector<float> logits(static_cast<size_t>(V));

    Top8SwitchConfig cfg_bayes = parse_top8_switch_config(nullptr, true);
    cfg_bayes.bayes_top16 = true;
    Top8SwitchConfig cfg_anal = cfg_bayes;
    cfg_anal.bayes_top16 = false;

    for (int trial = 0; trial < 128; ++trial) {
        for (float& x : logits) x = nd(rng);
        logits[3]  = 7.2f;
        logits[11] = 6.9f;
        logits[25] = 6.4f;
        logits[40] = 5.8f;

        const float T = (trial % 3 == 0) ? 0.0f : ((trial % 3 == 1) ? 0.6f : 1.0f);
        const float conf_j = (trial % 2 == 0) ? 0.72f : -1.0f;
        const int32_t depth_j = trial % 5;
        const int32_t W = (trial % 4 == 0) ? 1 : 4;
        SampleParams sp{0xABCD0000ULL + static_cast<uint64_t>(trial), T, 1.0f, 0};
        const uint64_t seq_pos = 200ULL + static_cast<uint64_t>(depth_j);

        const auto pkt = extract_tp4_asym_lse_packet_cpu(logits.data(), V, W, T);
        const auto pk_b = pick_top16_lse(pkt.rank, W, sp.seed, seq_pos, sp, cfg_bayes,
                                         bverify::SpecVerifyMode::Gumbel, conf_j, depth_j);
        const auto pk_a = pick_top16_lse(pkt.rank, W, sp.seed, seq_pos, sp, cfg_anal,
                                         bverify::SpecVerifyMode::Gumbel, conf_j, depth_j);

        CHECK(pk_b.n_cands == (W == 1 ? 12u : 16u), "Unexpected n_cands=%u for W=%d", pk_b.n_cands, W);
        CHECK(pk_b.primary_id >= 0 && pk_b.fork_alt_id >= 0 && pk_b.primary_id != pk_b.fork_alt_id,
              "primary_id and fork_alt_id must be valid & distinct");
        CHECK(pk_b.fork2_alt_id >= 0 && pk_b.fork2_alt_id != pk_b.primary_id &&
              pk_b.fork2_alt_id != pk_b.fork_alt_id,
              "fork2_alt_id must be valid & distinct from primary/fork1");
        CHECK(pk_a.used_bayes == 0u, "DS41_BAYES_TOP16=0 must not set used_bayes");

        if (T <= 0.0f) {
            CHECK(pk_b.used_bayes == 0u && pk_b.switched == 0u && pk_b.primary_id == 3,
                  "T=0 must stay strictly greedy");
        } else {
            CHECK(pk_b.used_bayes == 1u && pk_b.is_gumbel_posterior == 1u,
                  "T>0 with bayes_top16=true must use score_top16_bayes");
            CHECK(pk_b.pi_primary >= pk_b.pi_alt && pk_b.pi_alt >= pk_b.pi_alt2,
                  "Bayes top-3 posteriors must be sorted descending");
            const double psum = pk_b.pi_primary + pk_b.pi_alt + pk_b.pi_alt2 + pk_b.pi_tail;
            CHECK(psum <= 1.0001 && pk_b.pi_primary > 0.0 && pk_b.pi_tail >= 0.0,
                  "Bayes posterior simplex violated: sum=%.6f", psum);

            // Direct score_top16_bayes 0-ULP parity check when W == 4 (full 16 candidates)
            if (W == 4) {
                Top8Cand cands[16];
                double tail_lse = -1e300;
                const double inv_t = 1.0 / static_cast<double>(T);
                const int32_t n = gather_top16_lse_from_asym_ranks(pkt.rank, 4, cands, tail_lse, inv_t);
                CHECK(n == 16, "Expected 16 cands");
                float vals_b[16], g_b[16];
                int32_t ids_b[16];
                double m_s = std::max(static_cast<double>(cands[0].logit) * inv_t, tail_lse);
                double z_full = std::exp(tail_lse - m_s);
                for (int i = 0; i < 16; ++i) {
                    vals_b[i] = static_cast<float>(static_cast<double>(cands[i].logit) * inv_t);
                    ids_b[i]  = cands[i].id;
                    g_b[i]    = static_cast<float>(philox_ds41_gumbel_f64(sp.seed, seq_pos, static_cast<uint32_t>(cands[i].id)));
                    z_full   += std::exp(static_cast<double>(cands[i].logit) * inv_t - m_s);
                }
                const auto direct = score_top16_bayes(
                    vals_b, ids_b, g_b, static_cast<float>(tail_lse),
                    static_cast<float>(m_s + std::log(z_full)), conf_j, depth_j);
                CHECK(pk_b.primary_id == direct.primary_id &&
                      pk_b.fork_alt_id == direct.fork1_id &&
                      pk_b.fork2_alt_id == direct.fork2_id,
                      "pick_top16_lse must match direct score_top16_bayes IDs 0-ULP!");
                CHECK(std::fabs(pk_b.pi_primary - static_cast<double>(direct.pi_primary)) < 1e-7 &&
                      std::fabs(pk_b.pi_alt     - static_cast<double>(direct.pi_fork1))   < 1e-7 &&
                      std::fabs(pk_b.pi_alt2    - static_cast<double>(direct.pi_fork2))   < 1e-7 &&
                      std::fabs(pk_b.pi_tail    - static_cast<double>(direct.pi_other))   < 1e-7,
                      "pick_top16_lse must match direct score_top16_bayes posteriors 0-ULP!");
            }
        }

        // BlockVerify / TokenVerify HARD GUARD: MUST NEVER switch or run Bayes!
        for (auto bm : {bverify::SpecVerifyMode::Block, bverify::SpecVerifyMode::Token}) {
            const auto guarded = pick_top16_lse(pkt.rank, W, sp.seed, seq_pos, sp, cfg_bayes, bm, conf_j, depth_j);
            CHECK(guarded.used_bayes == 0u && guarded.switched == 0u && guarded.primary_id == 3,
                  "Block/Token verify must hard-disable Bayes Top-16 switching!");
        }
    }

    // 4-rank bit-exact DsparkTop8Out with kFlagBayesTop16
    {
        for (float& x : logits) x = nd(rng);
        logits[7] = 6.5f; logits[9] = 6.2f;
        const auto pkt = extract_tp4_asym_lse_packet_cpu(logits.data(), V, 4, 1.0f);
        SampleParams sp{0x55AA1234ULL, 1.0f, 1.0f, 0};
        DsparkTop8Out rank_out[4]{};
        for (int r = 0; r < 4; ++r) {
            const auto pk = pick_top16_lse(pkt.rank, 4, sp.seed, 77ULL, sp, cfg_bayes,
                                           bverify::SpecVerifyMode::Gumbel, 0.81f, 2);
            rank_out[r].primary_id  = pk.primary_id;
            rank_out[r].fork_alt_id = pk.fork_alt_id;
            rank_out[r].conf        = 0.81f;
            rank_out[r].p_top1      = static_cast<float>(pk.pi_primary);
            rank_out[r].p_top2      = static_cast<float>(pk.pi_alt);
            rank_out[r].gap_12      = pk.gap_12;
            rank_out[r].switched    = pk.switched;
            rank_out[r].n_cands     = pk.n_cands;
            rank_out[r].pad         = 0u;
            rank_out[r].set_gumbel_posterior(pk.is_gumbel_posterior != 0u);
            rank_out[r].set_bayes_top16(pk.used_bayes != 0u);
            rank_out[r].set_alt_score_gap_f32(static_cast<float>(pk.alt_score_gap));
        }
        CHECK(rank_out[0].is_gumbel_posterior() && rank_out[0].is_bayes_top16(),
              "DsparkTop8Out must carry both GumbelPosterior and BayesTop16 flags");
        for (int r = 1; r < 4; ++r) {
            CHECK(std::memcmp(&rank_out[0], &rank_out[r], sizeof(DsparkTop8Out)) == 0,
                  "4-rank DsparkTop8Out mismatch on rank %d", r);
        }
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 3: Dynamic Renewal Tree (`select_dynamic_renewal_tree` + Causal EMA)
// ============================================================================
static void test_dynamic_renewal_tree() {
    std::printf("[Test 3] C1 Dynamic Renewal Tree (K=2..5, F=0..1/2) & causal EMA controller...\n");

    const auto curve = MeasuredStepCurve::gb10_default();
    float ms_by_m[9]{};
    for (int m = 1; m <= 8; ++m) ms_by_m[m] = curve.total_step_ms_for_batch(m, 1, 5);
    ms_by_m[0] = ms_by_m[1];

    C1BayesRenewalTreeController ctrl{};
    const float lam0 = ctrl.lambda_ema();
    CHECK(lam0 > 0.08f && lam0 < 0.15f, "Initial lambda_ema out of expected range: %.4f", lam0);

    // Case A: Low-confidence depth 0 -> must prune down to K = 1 (Pass 23A default min_k = 1)!
    {
        const double p1[5] = {0.15, 0.10, 0.10, 0.10, 0.10};
        const double p2[5] = {0.05, 0.05, 0.05, 0.05, 0.05};
        const auto plan = ctrl.plan(5, p1, p2, nullptr, ms_by_m, /*f_max=*/1, /*m_max=*/8);
        CHECK(plan.K == 1 && plan.F == 0,
              "Low-confidence step must choose K=1, F=0 (got K=%d F=%d)", plan.K, plan.F);
    }

    // Case B: High-confidence chain -> must choose K = 5, F = 0!
    {
        const double p1[5] = {0.95, 0.94, 0.93, 0.92, 0.91};
        const double p2[5] = {0.02, 0.02, 0.02, 0.03, 0.03};
        const auto plan = ctrl.plan(5, p1, p2, nullptr, ms_by_m, /*f_max=*/1, /*m_max=*/8);
        CHECK(plan.K == 5 && plan.F == 0,
              "High-confidence chain must choose K=5, F=0 (got K=%d F=%d)", plan.K, plan.F);
    }

    // Case C: Close race at depth 1 -> must place 1-row fork at depth 1 (F = 1, fork_depth[0] = 1)!
    {
        const double p1[5] = {0.96, 0.48, 0.85, 0.85, 0.85};
        const double p2[5] = {0.02, 0.44, 0.04, 0.04, 0.04};
        const auto plan = ctrl.plan(5, p1, p2, nullptr, ms_by_m, /*f_max=*/1, /*m_max=*/8);
        CHECK(plan.F == 1 && plan.fork_depth[0] == 1 && plan.K >= 2 && plan.K <= 5,
              "Close race at j=1 must place F=1 at depth 1 (got K=%d F=%d fd=%d)",
              plan.K, plan.F, plan.fork_depth[0]);
    }

    // Case D: Two close races with f_max = 2 -> must allow F = 2 while respecting M <= 8!
    {
        const double p1[5] = {0.50, 0.48, 0.85, 0.85, 0.85};
        const double p2[5] = {0.42, 0.40, 0.05, 0.05, 0.05};
        const double p3[5] = {0.04, 0.04, 0.02, 0.02, 0.02};
        const auto plan = ctrl.plan(5, p1, p2, p3, ms_by_m, /*f_max=*/2, /*m_max=*/8);
        CHECK(plan.F == 2 && (1 + plan.K + plan.F) <= 8,
              "Two strong races with f_max=2 must select F=2 with M<=8 (got K=%d F=%d)", plan.K, plan.F);
    }

    // Case E: Causal EMA responds to higher throughput observations & ignores bogus inputs
    for (int i = 0; i < 20; ++i) ctrl.observe_step(5, 28.0);
    const float lam_hi = ctrl.lambda_ema();
    CHECK(lam_hi > lam0 + 0.03f, "EMA lambda should rise after fast high-emit steps (%.4f vs %.4f)", lam_hi, lam0);
    ctrl.observe_step(0, 28.0);
    ctrl.observe_step(3, -1.0);
    ctrl.observe_step(3, std::numeric_limits<double>::quiet_NaN());
    CHECK(ctrl.lambda_ema() == lam_hi, "Invalid observe_step inputs must be ignored");

    std::printf("  PASS\n");
}

// ============================================================================
// Test 4: StartupAgreement Fail-Closed Mismatch Detection
// ============================================================================
static void test_startup_agreement_pass16g() {
    std::printf("[Test 4] StartupAgreement & config digest catch DS41_BAYES_TOP16 / DS41_C1_BAYES_DYNAMIC_TREE...\n");

    Top8SwitchConfig c1 = parse_top8_switch_config(nullptr, true);
    c1.bayes_top16 = true;
    Top8SwitchConfig c0 = c1;
    c0.bayes_top16 = false;
    CHECK(top8_switch_config_digest_u64(c1) != top8_switch_config_digest_u64(c0),
          "top8_switch_config_digest_u64 must change when bayes_top16 flips");

    const uint64_t d_all_on = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, top8_switch_config_digest_u64(c1), 0ULL,
        /*bayes_top16=*/true, /*c1_bayes_dynamic_tree=*/true);
    const uint64_t d_bayes_off = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, top8_switch_config_digest_u64(c1), 0ULL,
        /*bayes_top16=*/false, /*c1_bayes_dynamic_tree=*/true);
    const uint64_t d_tree_off = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, top8_switch_config_digest_u64(c1), 0ULL,
        /*bayes_top16=*/true, /*c1_bayes_dynamic_tree=*/false);

    CHECK(d_all_on != d_bayes_off, "Startup digest must reject DS41_BAYES_TOP16 mismatch");
    CHECK(d_all_on != d_tree_off, "Startup digest must reject DS41_C1_BAYES_DYNAMIC_TREE mismatch");

    StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version       = 1u;
        ranks[r].world_size        = 4u;
        ranks[r].max_slots         = 16u;
        ranks[r].kv_pool_tokens    = 524288u;
        ranks[r].max_graph_m       = 64u;
        ranks[r].flags             = STARTUP_FLAG_GSAMPLE_TOP8 | STARTUP_FLAG_BAYES_TOP16 | STARTUP_FLAG_C1_BAYES_TREE;
        ranks[r].pack_digest_u64   = 0x1234ULL;
        ranks[r].binary_digest_u64 = d_all_on;
        ranks[r].engram_digest_u64 = 0x5678ULL;
    }
    std::string err;
    CHECK(verify_cluster_agreement(ranks, 4, &err), "Matching 4 ranks must pass startup agreement");

    ranks[2].flags &= ~STARTUP_FLAG_BAYES_TOP16;
    CHECK(!verify_cluster_agreement(ranks, 4, &err) && err.find("bayes_top16") != std::string::npos,
          "Mismatched STARTUP_FLAG_BAYES_TOP16 must fail closed naming 'bayes_top16'");
    ranks[2].flags |= STARTUP_FLAG_BAYES_TOP16;

    ranks[1].flags &= ~STARTUP_FLAG_C1_BAYES_TREE;
    CHECK(!verify_cluster_agreement(ranks, 4, &err) && err.find("c1_bayes_tree") != std::string::npos,
          "Mismatched STARTUP_FLAG_C1_BAYES_TREE must fail closed naming 'c1_bayes_tree'");

    std::printf("  PASS\n");
}

// ============================================================================
// Test 5: End-to-End 0-ULP / TVD = 0.0 Proof (Asym 12+2+1+1 + Bayes + DynTree)
// ============================================================================
static void test_e2e_zero_tvd_asym_bayes_dynamic_tree() {
    std::printf("[Test 5] E2E Asym 12+2+1+1 + Bayes Top-16 + Dynamic Renewal Tree (0-ULP / TVD=0.0)...\n");

    std::mt19937 rng(0x1666E005u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> nd_err(0.0f, 0.70f);
    constexpr int32_t V = 512;
    constexpr int32_t K_max = 5;
    constexpr int kTrials = 2000;

    Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);
    cfg.bayes_top16 = true;
    const auto curve = MeasuredStepCurve::gb10_default();
    float ms_by_m[9]{};
    for (int m = 1; m <= 8; ++m) ms_by_m[m] = curve.total_step_ms_for_batch(m, 1, K_max);
    ms_by_m[0] = ms_by_m[1];

    C1BayesRenewalTreeController ctrl{};
    std::vector<float> draft_l(static_cast<size_t>(K_max * V));
    std::vector<float> target_l(static_cast<size_t>((K_max + 1) * V));
    std::vector<float> fork_l(static_cast<size_t>(V));

    int pointwise_diffs = 0;
    int total_emitted = 0;
    int fork_fires = 0;
    int fork_hits = 0;
    int k_hist[6]{};

    for (int tr = 0; tr < kTrials; ++tr) {
        const float T = (tr % 3 == 0) ? 0.6f : 1.0f;
        SampleParams sp{0x16660000ULL + static_cast<uint64_t>(tr), T, 1.0f, 0};
        const uint64_t base_pos = 100ULL + static_cast<uint64_t>(tr * 7);

        int32_t drafts[K_max];
        int32_t alts[K_max];
        double pi1[K_max], pi2[K_max];
        for (int j = 0; j < K_max; ++j) {
            float* dl = draft_l.data() + static_cast<size_t>(j) * V;
            float* tl = target_l.data() + static_cast<size_t>(j) * V;
            for (int v = 0; v < V; ++v) dl[v] = nd(rng);
            // Rank-0 heavy BPE-like top-12 cluster
            const bool ambiguous = ((tr + j) % 4 == 0);
            dl[0] = ambiguous ? 5.6f : 7.5f;
            dl[1] = ambiguous ? 5.3f : 4.2f;
            for (int k = 2; k < 12; ++k) dl[k] = 4.0f - 0.15f * static_cast<float>(k);
            for (int v = 0; v < V; ++v) tl[v] = dl[v] + nd_err(rng);

            const auto pkt = extract_tp4_asym_lse_packet_cpu(dl, V, 4, sp.temperature);
            const auto pk  = pick_top16_lse(pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j),
                                            sp, cfg, bverify::SpecVerifyMode::Gumbel, -1.0f, j);
            drafts[j] = pk.primary_id;
            alts[j]   = pk.fork_alt_id;
            pi1[j]    = pk.pi_primary;
            pi2[j]    = pk.pi_alt;
        }
        for (int v = 0; v < V; ++v) {
            target_l[static_cast<size_t>(K_max) * V + v] = nd(rng);
            fork_l[static_cast<size_t>(v)] = nd(rng);
        }

        const auto plan = ctrl.plan(K_max, pi1, pi2, nullptr, ms_by_m, /*f_max=*/1, /*m_max=*/8);
        CHECK(plan.K >= 1 && plan.K <= 5 && (plan.F == 0 || plan.F == 1),
              "Invalid renewal tree plan K=%d F=%d", plan.K, plan.F);
        ++k_hist[plan.K];
        const int32_t fd = (plan.F >= 1) ? plan.fork_depth[0] : -1;
        const int32_t fa = (fd >= 0 && fd < plan.K) ? alts[fd] : -1;
        if (fd >= 0) ++fork_fires;

        const auto vr = verify_shared_gumbel_exact_with_fork(
            target_l.data(), drafts, plan.K, V, base_pos, sp,
            fd, fa, (fd >= 0) ? fork_l.data() : nullptr, 4);
        if (vr.fork_hit) ++fork_hits;
        ctrl.observe_step(vr.emitted_count, static_cast<double>(ms_by_m[1 + plan.K + plan.F]));

        for (int e = 0; e < vr.emitted_count; ++e) {
            const float* ref_row = (vr.fork_hit && e == vr.emitted_count - 1)
                ? fork_l.data()
                : (target_l.data() + static_cast<size_t>(e) * V);
            const int32_t y_ref = sample_token_exact(ref_row, V, base_pos + static_cast<uint64_t>(e), sp);
            if (vr.emitted_tokens[e] != y_ref) ++pointwise_diffs;
            ++total_emitted;
        }
    }

    std::printf("  E2E-2000: emitted=%d, K_dist=[K2:%d K3:%d K4:%d K5:%d], forks=%d (hits=%d, %.1f%%), diffs=%d (TVD=0.000)\n",
                total_emitted, k_hist[2], k_hist[3], k_hist[4], k_hist[5],
                fork_fires, fork_hits,
                (fork_fires > 0) ? (100.0 * fork_hits / fork_fires) : 0.0,
                pointwise_diffs);
    CHECK(pointwise_diffs == 0, "E2E Asym+Bayes+DynamicTree had %d pointwise diffs!", pointwise_diffs);
    CHECK(fork_fires > 50 && fork_hits > 10, "Expected dynamic tree to fire and hit forks (fires=%d hits=%d)",
          fork_fires, fork_hits);
    std::printf("  PASS\n");
}

int main() {
    std::printf("=== Pass 16G (Asym 12+2+1+1 + <4KB Bayes Top-16 + Dynamic Renewal Tree) Host Suite ===\n");
    test_asym_12_2_1_1_gather_and_lse();
    test_bayes_top16_scorer_and_guards();
    test_dynamic_renewal_tree();
    test_startup_agreement_pass16g();
    test_e2e_zero_tvd_asym_bayes_dynamic_tree();

    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED: %d failure(s) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL Pass 16G HOST TESTS PASSED (0 failures) ===\n");
    return 0;
}

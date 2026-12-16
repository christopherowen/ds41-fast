// ============================================================================
// tests/test_fable_oracle_host.cpp — Portable Host Unit Test for Fable 5.2
//                                    TOP 4 Zero-Training Lossless Breakthroughs
//                                    (ds41_fable_oracle.hpp)
//
// Build & run on macOS:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -Iinclude tests/test_fable_oracle_host.cpp -o build/test_fable_oracle_host && ./build/test_fable_oracle_host
// ============================================================================

#include "ds41_fable_oracle.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

// Unconditional check macro — NEVER compiled out under -DNDEBUG!
#define REQ_CHECK(cond, msg)                                                                   \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

uint64_t test_rng_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float test_rng_uniform_sym(uint64_t& state) noexcept {
    const uint64_t u = test_rng_next(state) >> 11;
    const double d = static_cast<double>(u) * (1.0 / 9007199254740992.0); // [0, 1)
    return static_cast<float>(2.0 * d - 1.0);                             // [-1, 1)
}

void test_fable_b1_oracle_arm0_safety_and_selection() {
    using Oracle = ds41::CounterfactualAcceptanceOracle;

    REQ_CHECK(sizeof(Oracle) <= 4096, "CounterfactualAcceptanceOracle state must be <= 4 KiB");

    // Verify reproducible Philox wrapper matches Philox4x32::gumbel_f64 bit-identically.
    const double g_a = ds41::philox_gumbel_f64(0x123456789ABCDEF0ULL, 42ULL, 1337u);
    const double g_b = ds41::Philox4x32::gumbel_f64(0x123456789ABCDEF0ULL, 42ULL, 1337u);
    REQ_CHECK(g_a == g_b && std::isfinite(g_a), "philox_gumbel_f64 must match Philox4x32 bit-identically");

    Oracle::Config cfg;
    cfg.gamma      = 0.99f;
    cfg.hysteresis = 0.005f;
    cfg.min_warmup = 32u;
    Oracle oracle(cfg);

    // Arm 0 MUST be immutable stock baseline (a_d = 0.8f, all feature weights = 0).
    const auto stock = oracle.arm_config(0);
    REQ_CHECK(stock.a_d == 0.8f && stock.w_markov == 0.0f && stock.w_ngram == 0.0f &&
                  stock.w_recycler == 0.0f && stock.w_fuzzy == 0.0f,
              "Arm 0 must initialize to exact stock baseline");
    REQ_CHECK(!oracle.set_arm(0, Oracle::ArmConfig{1.0f, 1.0f, 1.0f, 1.0f, 1.0f}),
              "set_arm(0, ...) must be rejected (immutable baseline)");
    const auto stock_after = oracle.arm_config(0);
    REQ_CHECK(stock_after.a_d == 0.8f && stock_after.w_ngram == 0.0f,
              "Arm 0 must remain unchanged after rejected set_arm(0)");

    // Reject non-finite / negative a_d / out-of-range arms in set_arm.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    REQ_CHECK(!oracle.set_arm(-1, Oracle::ArmConfig{0.8f, 0, 0, 0, 0}), "Negative arm index rejected");
    REQ_CHECK(!oracle.set_arm(16, Oracle::ArmConfig{0.8f, 0, 0, 0, 0}), "Out-of-range arm index rejected");
    REQ_CHECK(!oracle.set_arm(1, Oracle::ArmConfig{-0.1f, 0, 0, 0, 0}), "Negative a_d rejected");
    REQ_CHECK(!oracle.set_arm(1, Oracle::ArmConfig{qnan, 0, 0, 0, 0}), "NaN a_d rejected");
    REQ_CHECK(!oracle.set_arm(1, Oracle::ArmConfig{0.8f, pinf, 0, 0, 0}), "Inf w_markov rejected");

    // ------------------------------------------------------------------------
    // Scenario A (depth 0): Synthetic feedback where N-gram feature strongly
    // predicts the verified target winner (`w_ngram` arm beats stock arm 0).
    // ------------------------------------------------------------------------
    const uint64_t seed = 0xC0FFEE41ULL;
    for (uint32_t step = 0; step < 64u; ++step) {
        // Candidate 100 has slightly higher raw draft_logit, but Candidate 200 has
        // f_ngram = 1.0f and is ALWAYS the exact target winner.
        const Oracle::Candidate cands[4] = {
            {100, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {200, 2.2f, 0.0f, 1.0f, 0.0f, 0.0f},
            {300, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {400, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        const bool ok = oracle.observe_verified(
            /*depth=*/0, cands, 4, /*target_token_id=*/200, seed, 1000ULL + step, /*temperature=*/0.0f);
        REQ_CHECK(ok, "Valid observe_verified on depth 0 must succeed");

        if (step + 1u < cfg.min_warmup) {
            REQ_CHECK(oracle.select_arm(0) == 0,
                      "select_arm must stay on arm 0 strictly before min_warmup");
        }
    }
    const int best_d0 = oracle.select_arm(0);
    REQ_CHECK(best_d0 != 0, "Depth 0 must switch off arm 0 once w_ngram arm clearly wins");
    REQ_CHECK(oracle.arm_config(best_d0).w_ngram > 0.0f,
              "Depth 0 selected arm must have positive w_ngram");
    REQ_CHECK(oracle.arm_rate(0, best_d0) > oracle.arm_rate(0, 0) + cfg.hysteresis,
              "Selected arm rate must beat arm 0 by at least hysteresis");

    // ------------------------------------------------------------------------
    // Scenario B (depth 2): Synthetic feedback at T=1.0 where exact target draw
    // uses full Gumbel coupling (a_d = 1.0f) while stock uses a_d = 0.8f.
    // Use close logits so Gumbel coupling scale dominates winner choice.
    // ------------------------------------------------------------------------
    const uint64_t seed_b = 0x51A9F4B1ULL;
    for (uint32_t step = 0; step < 300u; ++step) {
        float target_logits[8] = {1.05f, 1.00f, 0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f};
        Oracle::Candidate cands[8];
        for (int i = 0; i < 8; ++i) {
            cands[i] = Oracle::Candidate{i, target_logits[i], 0.0f, 0.0f, 0.0f, 0.0f};
        }
        ds41::SampleParams sp;
        sp.seed        = seed_b;
        sp.temperature = 1.0f;
        const int32_t exact_target = ds41::sample_token_exact(target_logits, 8, 5000ULL + step, sp);
        const bool ok = oracle.observe_verified(
            /*depth=*/2, cands, 8, exact_target, seed_b, 5000ULL + step, /*temperature=*/1.0f);
        REQ_CHECK(ok, "Valid T=1.0 observe_verified on depth 2 must succeed");
    }
    const int best_d2 = oracle.select_arm(2);
    REQ_CHECK(best_d2 != 0, "Depth 2 must select a better a_d arm at T=1.0 when draft==target logits");
    REQ_CHECK(oracle.arm_config(best_d2).a_d >= 0.95f,
              "Depth 2 selected arm should converge to full Gumbel coupling a_d ~= 1.0");
    REQ_CHECK(oracle.arm_rate(2, best_d2) > 0.99f,
              "Exact a_d=1.0 arm must achieve ~100% counterfactual match when draft==target logits");

    // Untouched depth 5 must stay safely on arm 0.
    REQ_CHECK(oracle.select_arm(5) == 0, "Untouched depth must remain on stock arm 0");

    // ------------------------------------------------------------------------
    // Scenario C: Hysteresis guard — tiny improvement below hysteresis stays on arm 0.
    // ------------------------------------------------------------------------
    Oracle::Config hcfg;
    hcfg.gamma      = 1.0f;
    hcfg.hysteresis = 0.05f; // require +5% margin
    hcfg.min_warmup = 10u;
    hcfg.num_arms   = 2u;    // arm 0 (0.8f) vs arm 1 (custom)
    Oracle hyst_oracle(hcfg);
    REQ_CHECK(hyst_oracle.set_arm(1, Oracle::ArmConfig{0.8f, 0.0f, 1.0f, 0.0f, 0.0f}),
              "Custom arm 1 setup must succeed");

    for (int step = 0; step < 100; ++step) {
        // 98/100 times both arm 0 and arm 1 match; only 2/100 times arm 1 beats arm 0 (+2% < +5%).
        const bool arm1_only = (step < 2);
        const Oracle::Candidate cands[2] = {
            {10, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {20, 1.5f, 0.0f, 1.0f, 0.0f, 0.0f},
        };
        const int32_t target = arm1_only ? 20 : 10;
        // Wait: when target == 10, arm 0 wins and arm 1 loses; instead make both win 98/100:
        const Oracle::Candidate cands_both_win[2] = {
            {10, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f},
            {20, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        };
        const bool ok = hyst_oracle.observe_verified(
            0, arm1_only ? cands : cands_both_win, 2, target, seed, 9000ULL + static_cast<uint64_t>(step), 0.0f);
        REQ_CHECK(ok, "Hysteresis test observation must succeed");
    }
    REQ_CHECK(hyst_oracle.arm_rate(0, 1) > hyst_oracle.arm_rate(0, 0),
              "Arm 1 rate should exceed arm 0 by +2%");
    REQ_CHECK(hyst_oracle.select_arm(0) == 0,
              "Margin (+2%) below hysteresis (+5%) must keep stock arm 0");

    // ------------------------------------------------------------------------
    // Scenario D: Online sigma_eps calibration for Fable #B-2.
    // ------------------------------------------------------------------------
    Oracle sigma_hi_oracle(cfg);
    const float sigma_start = sigma_hi_oracle.sigma_eps(0);
    // Repeated mismatches at large delta_g=2.5 (overconfident) -> sigma_eps must increase.
    for (int i = 0; i < 60; ++i) {
        REQ_CHECK(sigma_hi_oracle.observe_margin_outcome(0, 2.5f, false),
                  "Valid margin outcome update must succeed");
    }
    REQ_CHECK(sigma_hi_oracle.sigma_eps(0) > sigma_start + 0.5f &&
                  std::isfinite(sigma_hi_oracle.sigma_eps(0)),
              "Overconfident mismatches must calibrate sigma_eps upward");

    Oracle sigma_lo_oracle(cfg);
    // Consistent matches at small delta_g=0.4 (underconfident) -> sigma_eps must decrease.
    for (int i = 0; i < 80; ++i) {
        REQ_CHECK(sigma_lo_oracle.observe_margin_outcome(0, 0.4f, true),
                  "Valid margin outcome update must succeed");
    }
    REQ_CHECK(sigma_lo_oracle.sigma_eps(0) < sigma_start - 0.1f &&
                  sigma_lo_oracle.sigma_eps(0) >= Oracle::kMinSigmaEps,
              "Underconfident matches must calibrate sigma_eps downward within bounds");

    // ------------------------------------------------------------------------
    // Scenario E: NaN / Inf / invalid input rejection (atomic, zero state mutation).
    // ------------------------------------------------------------------------
    const uint32_t obs_before   = oracle.observations(0);
    const float    score_before = oracle.arm_score(0, best_d0);
    const float    sig_before   = oracle.sigma_eps(0);

    const Oracle::Candidate nan_logit[2]  = {{1, qnan, 0, 0, 0, 0}, {2, 1.0f, 0, 0, 0, 0}};
    const Oracle::Candidate inf_feat[2]   = {{1, 1.0f, 0, pinf, 0, 0}, {2, 0.5f, 0, 0, 0, 0}};
    const Oracle::Candidate neg_tok[2]    = {{-5, 1.0f, 0, 0, 0, 0}, {2, 0.5f, 0, 0, 0, 0}};
    const Oracle::Candidate valid_cand[2] = {{1, 1.0f, 0, 0, 0, 0}, {2, 0.5f, 0, 0, 0, 0}};

    REQ_CHECK(!oracle.observe_verified(0, nan_logit, 2, 1, seed, 1ULL, 1.0f), "NaN draft_logit rejected");
    REQ_CHECK(!oracle.observe_verified(0, inf_feat, 2, 1, seed, 1ULL, 1.0f), "Inf f_ngram rejected");
    REQ_CHECK(!oracle.observe_verified(0, neg_tok, 2, 1, seed, 1ULL, 1.0f), "Negative token_id rejected");
    REQ_CHECK(!oracle.observe_verified(0, valid_cand, 2, 1, seed, 1ULL, qnan), "NaN temperature rejected");
    REQ_CHECK(!oracle.observe_verified(0, valid_cand, 2, 1, seed, 1ULL, -1.0f), "Negative temperature rejected");
    REQ_CHECK(!oracle.observe_verified(0, valid_cand, 2, -1, seed, 1ULL, 1.0f), "Negative target_token_id rejected");
    REQ_CHECK(!oracle.observe_verified(-1, valid_cand, 2, 1, seed, 1ULL, 1.0f), "Negative depth rejected");
    REQ_CHECK(!oracle.observe_verified(8, valid_cand, 2, 1, seed, 1ULL, 1.0f), "Depth >= 8 rejected");
    REQ_CHECK(!oracle.observe_verified(0, nullptr, 2, 1, seed, 1ULL, 1.0f), "Null candidates rejected");
    REQ_CHECK(!oracle.observe_verified(0, valid_cand, 0, 1, seed, 1ULL, 1.0f), "Zero candidates rejected");
    REQ_CHECK(!oracle.observe_margin_outcome(0, qnan, true), "NaN delta_g rejected");
    REQ_CHECK(!oracle.observe_margin_outcome(0, -0.1f, true), "Negative delta_g rejected");
    REQ_CHECK(oracle.pick_winner(nan_logit, 2, 0, seed, 1ULL, 1.0f) == -1, "pick_winner rejects NaN");

    REQ_CHECK(oracle.observations(0) == obs_before, "Rejected inputs must not increment obs_count");
    REQ_CHECK(oracle.arm_score(0, best_d0) == score_before, "Rejected inputs must not mutate arm scores");
    REQ_CHECK(oracle.sigma_eps(0) == sig_before, "Rejected inputs must not mutate sigma_eps");
}

void test_fable_b2_post_gumbel_margin_confidence() {
    const float p_zero = ds41::post_gumbel_margin_confidence(2.5f, 2.5f, 1.0f);
    REQ_CHECK(std::fabs(p_zero - 0.5f) < 1e-6f, "delta_g = 0 must map to exactly 0.5");

    const float p_three = ds41::post_gumbel_margin_confidence(4.0f, 1.0f, 1.0f);
    // 0.5 * erfc(-3 / 2) = 0.98305257...
    REQ_CHECK(std::fabs(p_three - 0.9830526f) < 1e-4f,
              "delta_g = 3, sigma_eps = 1 must map to ~0.983");

    const float p_half = ds41::post_gumbel_margin_confidence(1.5f, 1.0f, 1.0f);
    // 0.5 * erfc(-0.25) = 0.6381632...
    REQ_CHECK(std::fabs(p_half - 0.6381632f) < 1e-4f,
              "delta_g = 0.5, sigma_eps = 1 must map to ~0.638");

    // Shift invariance: (top1 + C, top2 + C) produces identical probability.
    const float p_shift = ds41::post_gumbel_margin_confidence(104.0f, 101.0f, 1.0f);
    REQ_CHECK(std::fabs(p_shift - p_three) < 1e-6f, "Confidence must depend only on delta_g");

    // Strict monotonicity in delta_g.
    const float margins[] = {-3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 0.5f, 1.0f, 2.0f, 3.0f, 5.0f};
    float prev = -1.0f;
    for (float m : margins) {
        const float p = ds41::post_gumbel_margin_confidence(m, 0.0f, 1.0f);
        REQ_CHECK(std::isfinite(p) && p >= 0.0f && p <= 1.0f, "Confidence must be finite in [0, 1]");
        REQ_CHECK(p > prev, "Confidence must increase strictly monotonically with delta_g");
        prev = p;
    }

    // Monotonic decrease with larger sigma_eps for delta_g > 0.
    const float p_sig_small = ds41::post_gumbel_margin_confidence(2.0f, 1.0f, 0.5f);
    const float p_sig_mid   = ds41::post_gumbel_margin_confidence(2.0f, 1.0f, 1.0f);
    const float p_sig_big   = ds41::post_gumbel_margin_confidence(2.0f, 1.0f, 2.0f);
    REQ_CHECK(p_sig_small > p_sig_mid && p_sig_mid > p_sig_big,
              "Larger sigma_eps must reduce confidence for positive margin");

    // NaN / Inf / zero-or-negative sigma safety.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    REQ_CHECK(ds41::post_gumbel_margin_confidence(qnan, 1.0f, 1.0f) == 0.0f, "NaN top1 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(1.0f, qnan, 1.0f) == 0.0f, "NaN top2 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(pinf, 1.0f, 1.0f) == 0.0f, "+Inf top1 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(1.0f, ninf, 1.0f) == 0.0f, "-Inf top2 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(3.0f, 0.0f, 0.0f) == 0.0f, "sigma_eps=0 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(3.0f, 0.0f, -1.0f) == 0.0f, "sigma_eps<0 -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(3.0f, 0.0f, qnan) == 0.0f, "sigma_eps=NaN -> 0.0f");
    REQ_CHECK(ds41::post_gumbel_margin_confidence(3.0f, 0.0f, pinf) == 0.0f, "sigma_eps=+Inf -> 0.0f");
}

void test_fable_b4_srp_fuzzy_copy_index() {
    using Index = ds41::SrpFuzzyCopyIndex;

    REQ_CHECK(sizeof(ds41::SrpSignature256) == 32u, "SrpSignature256 must be 32 bytes");
    {
        Index full_idx; // default 65,536 entries
        REQ_CHECK(full_idx.capacity() == 65536u, "Default capacity must be 65,536");
        REQ_CHECK(full_idx.signature_table_bytes() == 2u * 1024u * 1024u,
                  "64K signature table must be exactly 2 MiB");
    }

    // Test both compact (128-dim dense path) and full h_39 (5120-dim sparse Rademacher path).
    const int32_t dims[2] = {128, 5120};
    for (int32_t dim : dims) {
        Index idx(256u);
        uint64_t rng = 0xB4F4B1E00000ULL + static_cast<uint64_t>(dim);

        std::vector<float> base_h(static_cast<size_t>(dim));
        for (int32_t j = 0; j < dim; ++j) {
            base_h[static_cast<size_t>(j)] = test_rng_uniform_sym(rng);
        }

        // Construct perturbed cosine-similar vector (~5% noise -> cos_sim > 0.998).
        std::vector<float> near_h(static_cast<size_t>(dim));
        for (int32_t j = 0; j < dim; ++j) {
            near_h[static_cast<size_t>(j)] =
                base_h[static_cast<size_t>(j)] + 0.05f * test_rng_uniform_sym(rng);
        }

        // Construct strictly orthogonal vector via Gram-Schmidt against base_h.
        std::vector<float> ortho_h(static_cast<size_t>(dim));
        double dot_bo = 0.0;
        double dot_bb = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            const float r = test_rng_uniform_sym(rng);
            ortho_h[static_cast<size_t>(j)] = r;
            dot_bo += static_cast<double>(base_h[static_cast<size_t>(j)]) * static_cast<double>(r);
            dot_bb += static_cast<double>(base_h[static_cast<size_t>(j)]) *
                      static_cast<double>(base_h[static_cast<size_t>(j)]);
        }
        const double proj = dot_bo / dot_bb;
        for (int32_t j = 0; j < dim; ++j) {
            ortho_h[static_cast<size_t>(j)] =
                static_cast<float>(static_cast<double>(ortho_h[static_cast<size_t>(j)]) -
                                   proj * static_cast<double>(base_h[static_cast<size_t>(j)]));
        }

        // Insert distractor with same signature as base_h but DIFFERENT next_token (c = 999)
        // AND target entry with next_token c = 42 and exact 6-token continuation.
        const int32_t wrong_cont[6] = {901, 902, 903, 904, 905, 906};
        const int32_t good_cont[6]  = {101, 102, 103, 104, 105, 106};
        REQ_CHECK(idx.insert_vector(base_h.data(), dim, /*next_token=*/999, wrong_cont, 6u),
                  "Insert distractor entry must succeed");
        REQ_CHECK(idx.insert_vector(base_h.data(), dim, /*next_token=*/42, good_cont, 6u),
                  "Insert target entry must succeed");

        // Also insert 20 unrelated random entries as background noise.
        std::vector<float> rand_h(static_cast<size_t>(dim));
        for (int n = 0; n < 20; ++n) {
            for (int32_t j = 0; j < dim; ++j) {
                rand_h[static_cast<size_t>(j)] = test_rng_uniform_sym(rng);
            }
            const int32_t noise_cont[6] = {n, n + 1, n + 2, n + 3, n + 4, n + 5};
            REQ_CHECK(idx.insert_vector(rand_h.data(), dim, 42, noise_cont, 6u),
                      "Insert noise entry must succeed");
        }

        // 1. Exact vector query filtered by c = 42 -> Hamming dist 0 and exact 6-token continuation!
        const auto exact_res = idx.query_nearest_vector(base_h.data(), dim, /*next_token_filter=*/42, 32);
        REQ_CHECK(exact_res.found, "Identical vector must match");
        REQ_CHECK(exact_res.hamming_dist == 0, "Identical vector must have Hamming distance 0");
        REQ_CHECK(exact_res.next_token == 42, "Matched entry must satisfy x_(i+1) == c");
        REQ_CHECK(exact_res.continuation_len == 6u, "Must return all 6 continuation tokens");
        for (size_t k = 0; k < 6u; ++k) {
            REQ_CHECK(exact_res.continuation[k] == good_cont[k], "Exact 6-token continuation mismatch");
        }

        // 2. Perturbed cosine-similar vector -> small Hamming distance & exact 6-token continuation!
        const auto near_res = idx.query_nearest_vector(near_h.data(), dim, /*next_token_filter=*/42, 32);
        REQ_CHECK(near_res.found, "Cosine-similar perturbed vector must match within max_hamming_dist=32");
        REQ_CHECK(near_res.hamming_dist <= 24, "Perturbed cosine-similar vector should have small Hamming dist");
        REQ_CHECK(near_res.continuation_len == 6u, "Perturbed match must return all 6 tokens");
        for (size_t k = 0; k < 6u; ++k) {
            REQ_CHECK(near_res.continuation[k] == good_cont[k], "Perturbed match continuation mismatch");
        }

        // 3. Wrong next_token_filter (c = 777) -> rejected even for identical vector!
        const auto wrong_c = idx.query_nearest_vector(base_h.data(), dim, /*next_token_filter=*/777, 256);
        REQ_CHECK(!wrong_c.found, "Unmatched next_token_filter must be rejected");

        // 4. Orthogonal vector -> rejected under max_hamming_dist = 48!
        ds41::SrpSignature256 base_sig{}, ortho_sig{};
        REQ_CHECK(idx.project_vector(base_h.data(), dim, base_sig), "Base projection must succeed");
        REQ_CHECK(idx.project_vector(ortho_h.data(), dim, ortho_sig), "Ortho projection must succeed");
        const int32_t ortho_dist = ds41::SrpSignature256::hamming_distance(base_sig, ortho_sig);
        REQ_CHECK(ortho_dist > 80 && ortho_dist < 176,
                  "Orthogonal vector Hamming distance should concentrate near 128/256");
        const auto ortho_res = idx.query_nearest(ortho_sig, /*next_token_filter=*/42, /*max_hamming_dist=*/48);
        REQ_CHECK(!ortho_res.found, "Orthogonal vector must be rejected by max_hamming_dist=48");

        // 5. NaN/Inf safety in vector projection & insertion.
        std::vector<float> bad_h = base_h;
        bad_h[static_cast<size_t>(dim / 2)] = std::numeric_limits<float>::quiet_NaN();
        REQ_CHECK(!idx.insert_vector(bad_h.data(), dim, 42, good_cont, 6u), "NaN vector insert rejected");
        REQ_CHECK(!idx.query_nearest_vector(bad_h.data(), dim, 42, 48).found, "NaN vector query rejected");
        REQ_CHECK(!idx.insert_vector(nullptr, dim, 42, good_cont, 6u), "Null vector insert rejected");
        REQ_CHECK(!idx.insert_vector(base_h.data(), 0, 42, good_cont, 6u), "dim<=0 insert rejected");
    }

    // ------------------------------------------------------------------------
    // Streaming append_verified + ring-buffer wraparound safety (cap = 8 and cap = 4 < 6).
    // ------------------------------------------------------------------------
    {
        Index ring(8u);
        std::vector<ds41::SrpSignature256> sigs(25u);
        for (size_t t = 0; t < 25u; ++t) {
            sigs[t].sig[0] = 0x1000ULL + static_cast<uint64_t>(t);
            sigs[t].sig[1] = 0x2000ULL ^ (static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL);
            sigs[t].sig[2] = 0x3000ULL + static_cast<uint64_t>(t * 17u);
            sigs[t].sig[3] = 0x4000ULL + static_cast<uint64_t>(t * 31u);
            REQ_CHECK(ring.append_verified_sig(sigs[t], static_cast<int32_t>(1000 + t)),
                      "append_verified_sig must succeed across ring wraparound");
        }
        REQ_CHECK(ring.size() == 8u, "Ring buffer size must cap at max_entries=8");
        REQ_CHECK(ring.total_inserted() == 25u, "total_inserted must track 25 appends");

        // Evicted entry t = 0 must NOT be found.
        const auto evicted = ring.query_nearest(sigs[0], 1000, 0);
        REQ_CHECK(!evicted.found, "Evicted oldest ring entry must not be returned");

        // Entry t = 18 is still live (live window is [17..24]) and has full 6 following tokens [1019..1024]!
        const auto live = ring.query_nearest(sigs[18], 1018, 0);
        REQ_CHECK(live.found && live.hamming_dist == 0, "Live post-wrap entry t=18 must be found");
        REQ_CHECK(live.continuation_len == 6u, "Live entry t=18 must have all 6 backfilled continuation tokens");
        for (int k = 0; k < 6; ++k) {
            REQ_CHECK(live.continuation[static_cast<size_t>(k)] == 1019 + k,
                      "Backfilled continuation after wraparound must be exact");
        }

        // Tiny ring capacity 4 (< kContinuationLen=6): verify zero self-overwrite corruption!
        Index tiny(4u);
        for (size_t t = 0; t < 12u; ++t) {
            REQ_CHECK(tiny.append_verified_sig(sigs[t], static_cast<int32_t>(2000 + t)),
                      "Tiny ring append must succeed");
        }
        REQ_CHECK(tiny.size() == 4u, "Tiny ring size capped at 4");
        // Entry t = 8 is oldest live in [8..11], followed by 3 tokens [2009, 2010, 2011].
        const auto tiny_res = tiny.query_nearest(sigs[8], 2008, 0);
        REQ_CHECK(tiny_res.found && tiny_res.continuation_len == 3u,
                  "Tiny ring cap=4 must backfill exactly 3 tokens without wrapping into self");
        REQ_CHECK(tiny_res.continuation[0] == 2009 &&
                      tiny_res.continuation[1] == 2010 &&
                      tiny_res.continuation[2] == 2011,
                  "Tiny ring backfilled tokens must be exact");
    }
}

void test_fable_b5_ced_forced_token_half_depth_eligible() {
    // Compile-time constexpr verification.
    static_assert(ds41::ced_forced_token_half_depth_eligible(true, true, true, false),
                  "Strict grammar + cur forced + next forced + !needs_full_logits must be eligible");
    static_assert(!ds41::ced_forced_token_half_depth_eligible(false, true, true, false),
                  "Normal mode (no strict grammar) must NEVER be eligible");
    static_assert(!ds41::ced_forced_token_half_depth_eligible(true, true, true, true),
                  "Requesting full logits (e.g., logprobs) must disable half-depth shortcut");

    // Exhaustive truth table over all 16 combinations of the 4 boolean flags.
    int eligible_count = 0;
    for (int strict = 0; strict <= 1; ++strict) {
        for (int cur = 0; cur <= 1; ++cur) {
            for (int next = 0; next <= 1; ++next) {
                for (int logits = 0; logits <= 1; ++logits) {
                    const bool got = ds41::ced_forced_token_half_depth_eligible(
                        strict != 0, cur != 0, next != 0, logits != 0);
                    const bool expected = (strict != 0) && (cur != 0) && (next != 0) && (logits == 0);
                    REQ_CHECK(got == expected, "Exhaustive truth table mismatch for B-5 predicate");
                    if (got) ++eligible_count;
                }
            }
        }
    }
    REQ_CHECK(eligible_count == 1, "Exactly 1 of 16 flag combinations may enable L0..19 half-depth shortcut");
}

void bench_oracle_step_latency() {
    using Oracle = ds41::CounterfactualAcceptanceOracle;
    Oracle oracle;
    Oracle::Candidate cands[32];
    for (int i = 0; i < 32; ++i) {
        cands[i] = Oracle::Candidate{1000 + i, 3.0f - 0.05f * static_cast<float>(i),
                                     (i == 1) ? 1.0f : 0.0f,
                                     (i == 2) ? 1.0f : 0.0f,
                                     (i == 3) ? 1.0f : 0.0f,
                                     (i == 4) ? 1.0f : 0.0f};
    }
    constexpr int kIters = 1000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        for (int d = 0; d < 5; ++d) {
            (void)oracle.observe_verified(
                d, cands, 32, 1000, 0xABCDULL, static_cast<uint64_t>(it * 5 + d), 1.0f);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_5depth_step =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    std::printf("[INFO] CounterfactualAcceptanceOracle sizeof=%zu B, 32cands x 16arms x 5depths = %.2f us/step (%.2f us/depth)\n",
                sizeof(Oracle), us_per_5depth_step, us_per_5depth_step / 5.0);
}

} // namespace

int main() {
    test_fable_b1_oracle_arm0_safety_and_selection();
    test_fable_b2_post_gumbel_margin_confidence();
    test_fable_b4_srp_fuzzy_copy_index();
    test_fable_b5_ced_forced_token_half_depth_eligible();
    bench_oracle_step_latency();

    if (g_failures == 0) {
        std::printf("PASS: test_fable_oracle_host (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_fable_oracle_host (%d checks, %d failures)\n", g_checks, g_failures);
    return 1;
}

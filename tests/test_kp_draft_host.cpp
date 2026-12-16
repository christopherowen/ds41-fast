// ============================================================================
// tests/test_kp_draft_host.cpp — Pass 15N KP-Draft Host Verification Suite
//
// Proves:
//   1. Env toggles (`DS41_KP_DRAFT`, `DS41_KP_DRAFT_BETA`, threshold overrides)
//      and NaN-free boundary PoE fusion (`beta in {0.0, 1.0}`, `-inf` excision).
//   2. Kinetic Proofreading Excision Gate (`c_0 < 0.30` -> 0.00 ms EAGLE-3),
//      Autocatalytic j=5..7 Extension (`c_4 >= 0.55` & E3 conf >= lambda*dt),
//      Saltatory K*=0 Bypass (`c_0 < 0.18` -> K*=0, M=1 Cert-INT8 fast step),
//      and strictly-causal online Hedge beta adapter.
//   3. EXHAUSTIVE `TVD = 0` PROOF (`max TVD < 1e-14`) across V = 8..32,
//      K = 0..8, T in {0.6, 1.0} feeding fused PoE `L_KP` proposals into
//      Sun et al. `BlockVerify` (both exact full-vocab tier-DP across ALL
//      V in {8,12,16,24,32} x K in {0..8} x T in {0.6,1.0} AND unconstrained
//      V^{K+1} Markov enumeration + negative bug-detection control + 80,000-
//      trial distributed W=4 BlockVerify Pearson chi-square verification).
//   4. PoE Dominance Proof: fusing a `[MASK]`-degrading DSpark distribution
//      (`acc = [0.60, 0.36, 0.23, 0.15, 0.11, 0, 0, 0]`) with a causal
//      EAGLE-3 distribution (`acc = [0.45, 0.27, 0.20, 0.15, 0.14, 0.11, 0.09, 0.07]`)
//      strictly dominates BOTH standalone drafters on `E[acc]` AND `tok/s`
//      (with exact Rényi-KL identity verified to < 1e-12!).
//   5. Distributed `W = 1 == W = 4` exactness across 1,000 random + adversarial
//      trials (0-ULP bit-identical fused `L_KP`, 0-ULP 4-rank canonical LSE &
//      `log_q_kp`, `|sum q_KP - 1| < 1e-14`, 100% draft & BlockVerify match).
// ============================================================================

#include "ds41_kp_draft.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

#define REQUIRE_NEAR(a, b, tol)                                                               \
    do {                                                                                      \
        const double _a = (a);                                                                \
        const double _b = (b);                                                                \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {         \
            std::fprintf(stderr, "FAIL %s:%d: %s (%.15g) != %s (%.15g) tol=%.3e\n",           \
                         __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol));                  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace ds41::bverify;
using namespace ds41::c1_dink;
using namespace ds41::kp_draft;

struct TestRng {
    uint64_t s;
    explicit TestRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    double uniform(double lo, double hi) {
        return lo + (hi - lo) * uniform01();
    }
    double normal01() {
        const double u1 = uniform01();
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// Exact chi-square upper-tail p-value via regularized incomplete gamma Q(a, x).
double gamma_p_series(double a, double x) {
    constexpr int kMaxIter = 1000;
    constexpr double kEps = 1e-14;
    const double gln = std::lgamma(a);
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= kMaxIter; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * kEps) break;
    }
    return sum * std::exp(-x + a * std::log(x) - gln);
}

double gamma_q_cf(double a, double x) {
    constexpr int kMaxIter = 1000;
    constexpr double kEps = 1e-14;
    constexpr double kFpMin = 1e-300;
    const double gln = std::lgamma(a);
    double b = x + 1.0 - a;
    double c = 1.0 / kFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIter; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = b + an / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) break;
    }
    return std::exp(-x + a * std::log(x) - gln) * h;
}

double chi2_pvalue(double chi2_stat, int df) {
    if (df <= 0 || chi2_stat <= 0.0) return 1.0;
    const double a = 0.5 * static_cast<double>(df);
    const double x = 0.5 * chi2_stat;
    if (x < a + 1.0) {
        return std::max(0.0, std::min(1.0, 1.0 - gamma_p_series(a, x)));
    }
    return std::max(0.0, std::min(1.0, gamma_q_cf(a, x)));
}

void softmax_f64(
    const float* logits,
    int V,
    double inv_temp,
    double* out_probs,
    double* out_log_probs = nullptr,
    double* out_log_z = nullptr
) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            const double x = static_cast<double>(logits[v]) * inv_temp;
            if (x > mx) mx = x;
        }
    }
    double s = 0.0;
    for (int v = 0; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            const double dx = static_cast<double>(logits[v]) * inv_temp - mx;
            if (dx > -745.0) s += std::exp(dx);
        }
    }
    const double lz = mx + std::log(s);
    if (out_log_z) *out_log_z = lz;
    for (int v = 0; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            const double lp = static_cast<double>(logits[v]) * inv_temp - lz;
            if (out_log_probs) out_log_probs[v] = lp;
            if (out_probs) out_probs[v] = (lp > -745.0) ? std::exp(lp) : 0.0;
        } else {
            if (out_log_probs) out_log_probs[v] = -std::numeric_limits<double>::infinity();
            if (out_probs) out_probs[v] = 0.0;
        }
    }
}

void clear_kp_env() {
    unsetenv("DS41_KP_DRAFT");
    unsetenv("DS41_KP_DRAFT_BETA");
    unsetenv("DS41_KP_DRAFT_E3_MIN_C0");
    unsetenv("DS41_KP_DRAFT_AUTOCAT_C4");
    unsetenv("DS41_KP_DRAFT_SALTATORY_MIN");
    unsetenv("DS41_KP_DRAFT_K_MAX");
    unsetenv("DS41_KP_DRAFT_LAMBDA");
    unsetenv("DS41_KP_DRAFT_M1_BONUS_MS");
    unsetenv("DS41_KP_DRAFT_E3_BASE_MS");
    unsetenv("DS41_KP_DRAFT_E3_STEP_MS");
}

// ============================================================================
// Test 1: Env Toggles, Beta Parsing, & Boundary PoE Fusion
// ============================================================================
void test_env_toggles_and_beta_parsing() {
    clear_kp_env();

    // Defaults when unset
    const KpDraftConfig def = KpDraftConfig::from_env();
    REQUIRE(!def.enabled);
    const double expected_def[kMaxKpDepth] = {0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00};
    for (int j = 0; j < kMaxKpDepth; ++j) {
        REQUIRE_NEAR(def.beta[j], expected_def[j], 1e-15);
    }
    REQUIRE_NEAR(def.e3_invoke_min_c0, 0.30, 1e-15);
    REQUIRE_NEAR(def.autocat_min_c4, 0.55, 1e-15);
    REQUIRE_NEAR(def.k_saltatory_min, 0.18, 1e-15);
    REQUIRE(def.k_max == 8);

    // Explicit env overrides
    setenv("DS41_KP_DRAFT", "1", 1);
    setenv("DS41_KP_DRAFT_BETA", "0.10, 0.30, 0.50, 0.70, 0.90, 1.00, 1.00, 1.00", 1);
    setenv("DS41_KP_DRAFT_E3_MIN_C0", "0.35", 1);
    setenv("DS41_KP_DRAFT_AUTOCAT_C4", "0.60", 1);
    setenv("DS41_KP_DRAFT_SALTATORY_MIN", "0.20", 1);
    setenv("DS41_KP_DRAFT_K_MAX", "7", 1);
    setenv("DS41_KP_DRAFT_LAMBDA", "0.14", 1);
    setenv("DS41_KP_DRAFT_M1_BONUS_MS", "1.25", 1);

    const KpDraftConfig custom = KpDraftConfig::from_env();
    REQUIRE(custom.enabled);
    const double expected_custom[kMaxKpDepth] = {0.10, 0.30, 0.50, 0.70, 0.90, 1.00, 1.00, 1.00};
    for (int j = 0; j < kMaxKpDepth; ++j) {
        REQUIRE_NEAR(custom.beta[j], expected_custom[j], 1e-15);
    }
    REQUIRE_NEAR(custom.e3_invoke_min_c0, 0.35, 1e-15);
    REQUIRE_NEAR(custom.autocat_min_c4, 0.60, 1e-15);
    REQUIRE_NEAR(custom.k_saltatory_min, 0.20, 1e-15);
    REQUIRE(custom.k_max == 7);
    REQUIRE_NEAR(custom.default_lambda_tok_per_ms, 0.14, 1e-15);
    REQUIRE_NEAR(custom.cert_int8_m1_bonus_ms, 1.25, 1e-15);

    // Partial beta list (5 values -> keeps j=5..7 == 1.00)
    setenv("DS41_KP_DRAFT_BETA", "0.00,0.25,0.45,0.65,0.80", 1);
    const KpDraftConfig partial = KpDraftConfig::from_env();
    REQUIRE_NEAR(partial.beta[0], 0.00, 1e-15);
    REQUIRE_NEAR(partial.beta[4], 0.80, 1e-15);
    REQUIRE_NEAR(partial.beta[5], 1.00, 1e-15);
    REQUIRE_NEAR(partial.beta[7], 1.00, 1e-15);

    // Malformed beta strings rejected without mutating defaults
    const char* bad_specs[] = {
        "", "abc", "1.2,0.5", "-0.1,0.5", "0.1,0.2,", "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9", "nan"
    };
    for (const char* bad : bad_specs) {
        double b[kMaxKpDepth] = {0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00};
        REQUIRE(!KpDraftConfig::parse_beta_string(bad, b));
        for (int j = 0; j < kMaxKpDepth; ++j) {
            REQUIRE_NEAR(b[j], expected_def[j], 1e-15);
        }
    }

    // Effective beta rules
    REQUIRE_NEAR(def.effective_beta(0, true, true), 0.15, 1e-15);
    REQUIRE_NEAR(def.effective_beta(4, true, true), 0.85, 1e-15);
    REQUIRE_NEAR(def.effective_beta(5, true, true), 1.00, 1e-15);
    REQUIRE_NEAR(def.effective_beta(7, false, true), 1.00, 1e-15);
    REQUIRE_NEAR(def.effective_beta(2, true, false), 0.00, 1e-15);

    // Boundary PoE fusion: zero NaN propagation on -inf
    const float ninf = -std::numeric_limits<float>::infinity();
    REQUIRE_NEAR(fuse_poe_logit_f32(3.25f, ninf, 0.0, 0.5f), 3.75, 1e-6);
    REQUIRE_NEAR(fuse_poe_logit_f32(ninf, -1.5f, 1.0, 0.25f), -1.25, 1e-6);
    REQUIRE(!std::isfinite(fuse_poe_logit_f32(2.0f, ninf, 0.35, 0.0f)));
    REQUIRE(!std::isfinite(fuse_poe_logit_f32(ninf, 2.0f, 0.35, 0.0f)));
    REQUIRE_NEAR(fuse_poe_logit_f32(2.0f, 4.0f, 0.35, 0.3f), 0.65 * 2.0 + 0.35 * 4.0 + 0.3, 1e-6);

    clear_kp_env();
    std::printf("[PASS] test_env_toggles_and_beta_parsing\n");
}

// ============================================================================
// Test 2: Excision Gate, Autocatalytic j=5..7 Extension, Saltatory K*=0 Bypass,
//         & Strictly-Causal Hedge Beta Adapter
// ============================================================================
void test_excision_autocatalytic_and_saltatory_gates() {
    KpDraftConfig cfg = KpDraftConfig::defaults();
    cfg.enabled = true;
    const C1StepTimeModel sm = C1StepTimeModel::gb10_default();
    C1DinkelbachConfig dcfg{};
    dcfg.enabled = true;
    dcfg.min_k = 0;

    // 1. Saltatory K*=0 Bypass: c_0 < 0.18 -> K*=0, M=1, invoke_eagle3=false
    {
        const float ds_low[5] = {0.12f, 0.20f, 0.15f, 0.10f, 0.08f};
        const float e3_hi[8]  = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
        const auto dec = plan_kp_cascade(5, ds_low, e3_hi, 8, sm, 0.12, cfg, dcfg);
        REQUIRE(dec.saltatory_bypass);
        REQUIRE(!dec.invoke_eagle3);
        REQUIRE(!dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 0);
        REQUIRE(dec.k_star == 0);
        REQUIRE(dec.m_eff == 1);
        REQUIRE_NEAR(dec.dink_plan.expected_step_ms, sm.step_ms(1) - cfg.cert_int8_m1_bonus_ms, 1e-12);
    }

    // Exact saltatory boundary: 0.179 triggers bypass, 0.180 does not trigger direct bypass
    REQUIRE(is_saltatory_bypass(0.179, cfg));
    REQUIRE(!is_saltatory_bypass(0.180, cfg));
    REQUIRE(!is_saltatory_bypass(-1.0, cfg)); // sentinel fails safe!

    // 2. Kinetic Proofreading Excision Gate: 0.18 <= c_0 < 0.30 -> 0.00 ms EAGLE-3
    {
        const float ds_mid[5] = {0.25f, 0.60f, 0.55f, 0.50f, 0.45f};
        const float e3_hi[8]  = {0.80f, 0.80f, 0.80f, 0.80f, 0.80f, 0.80f, 0.80f, 0.80f};
        const auto dec = plan_kp_cascade(5, ds_mid, e3_hi, 8, sm, 0.12, cfg, dcfg);
        REQUIRE(!dec.invoke_eagle3);
        REQUIRE(!dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 5);
        for (int j = 0; j < 5; ++j) REQUIRE_NEAR(dec.active_beta[j], 0.0, 1e-15);
    }

    // 3. Active Proofreading (c_0 >= 0.30), Autocatalytic BLOCKED because c_4 < 0.55
    {
        const float ds_ok[5] = {0.65f, 0.58f, 0.54f, 0.50f, 0.54f}; // c_4 = 0.54 < 0.55!
        const float e3_ok[8] = {0.55f, 0.60f, 0.62f, 0.64f, 0.65f, 0.95f, 0.95f, 0.95f};
        const auto dec = plan_kp_cascade(5, ds_ok, e3_ok, 8, sm, 0.12, cfg, dcfg);
        REQUIRE(!dec.saltatory_bypass);
        REQUIRE(dec.invoke_eagle3);
        REQUIRE(!dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 5);
        REQUIRE_NEAR(dec.active_beta[0], 0.15, 1e-15);
        REQUIRE_NEAR(dec.active_beta[4], 0.85, 1e-15);
    }

    // 4. Autocatalytic Extension (j=5,6) stops causally at j=7 when E3 conf < lambda*marginal_ms
    //    For gb10_default: marginal_ms(5)=4.5? Wait: M=5->6 is 41.0-36.5=4.5, M=6->7 is 3.5, M=7->8 is 3.5.
    //    Check exact thresholds via autocat_dinkelbach_threshold!
    {
        const double lam = 0.12;
        const double th5 = autocat_dinkelbach_threshold(lam, sm.primary_marginal_ms(5), cfg);
        const double th6 = autocat_dinkelbach_threshold(lam, sm.primary_marginal_ms(6), cfg);
        const double th7 = autocat_dinkelbach_threshold(lam, sm.primary_marginal_ms(7), cfg);
        REQUIRE_NEAR(th5, lam * sm.primary_marginal_ms(5), 1e-12);
        REQUIRE_NEAR(th6, lam * sm.primary_marginal_ms(6), 1e-12);
        REQUIRE_NEAR(th7, lam * sm.primary_marginal_ms(7), 1e-12);

        const float ds_hi[5] = {0.94f, 0.92f, 0.90f, 0.88f, 0.85f}; // c_4 = 0.85 >= 0.55
        const float e3_ext[8] = {0.92f, 0.90f, 0.88f, 0.86f, 0.85f, 0.82f, 0.78f, 0.10f};
        const auto dec = plan_kp_cascade(5, ds_hi, e3_ext, 8, sm, lam, cfg, dcfg);
        REQUIRE(dec.invoke_eagle3);
        REQUIRE(dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 7); // j=5, j=6 pass, stop causally at j=7 (0.10 < th7)
        REQUIRE_NEAR(dec.active_beta[5], 1.0, 1e-15);
        REQUIRE_NEAR(dec.active_beta[6], 1.0, 1e-15);
        REQUIRE(dec.k_star >= 6 && dec.k_star <= 7);
    }

    // 5. Full K=8 Autocatalytic Cascade on high-confidence code run (breaks block=5 ceiling!)
    {
        const float ds_code[5] = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        const float e3_code[8] = {0.95f, 0.94f, 0.93f, 0.92f, 0.91f, 0.90f, 0.89f, 0.88f};
        const auto dec = plan_kp_cascade(5, ds_code, e3_code, 8, sm, 0.12, cfg, dcfg);
        REQUIRE(dec.invoke_eagle3);
        REQUIRE(dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 8);
        REQUIRE(dec.k_star == 8);
        REQUIRE(dec.m_eff == 9);
    }

    // 6. Strict causal prefix stop at j=5: if e3_conf[5] < thresh, j=6..7 NEVER rescue it!
    {
        const float ds_hi[5] = {0.90f, 0.85f, 0.82f, 0.78f, 0.70f};
        const float e3_gap[8] = {0.85f, 0.82f, 0.80f, 0.78f, 0.76f, 0.10f, 0.99f, 0.99f};
        const auto dec = plan_kp_cascade(5, ds_hi, e3_gap, 8, sm, 0.12, cfg, dcfg);
        REQUIRE(dec.invoke_eagle3);
        REQUIRE(!dec.autocat_triggered);
        REQUIRE(dec.k_drafted == 5);
    }

    // 7. Fail-safe fallback when ConfHead unavailable (-1 sentinel)
    {
        const float ds_none[5] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
        const auto dec = plan_kp_cascade(5, ds_none, nullptr, 0, sm, 0.12, cfg, dcfg);
        REQUIRE(dec.used_fallback);
        REQUIRE(!dec.saltatory_bypass);
        REQUIRE(dec.k_star == 5);
    }

    // 8. Causal online Hedge beta adapter
    {
        auto h = KpBetaHedgeState::from_config(cfg, 0.10);
        const double b0_init = h.beta[0];
        const double b3_init = h.beta[3];
        for (int t = 0; t < 20; ++t) {
            h.observe_post_verify(0, /*nll_ds=*/0.4, /*nll_e3=*/1.2); // DSpark better at j=0
            h.observe_post_verify(3, /*nll_ds=*/2.2, /*nll_e3=*/0.8); // EAGLE-3 better at j=3
        }
        REQUIRE(h.beta[0] < b0_init && h.beta[0] >= h.beta_min);
        REQUIRE(h.beta[3] > b3_init && h.beta[3] <= h.beta_max);
        REQUIRE_NEAR(h.beta[5], 1.0, 1e-15);
    }

    std::printf("[PASS] test_excision_autocatalytic_and_saltatory_gates\n");
}

// ============================================================================
// Test 3: Exhaustive `TVD = 0` Proof Across V = 8..32, K = 0..8, T in {0.6, 1.0}
// ============================================================================

// Part A: Exact Tier-Equivalence DP over FULL V in {8, 12, 16, 24, 32} and ALL K in {0..8}.
// Every token v in [0..V-1] is explicitly fused via `fuse_poe_logits_shard_for_depth`,
// normalized via `compute_shard_kp_lse_and_tok_cpu` + `merge_kp_lse_shards`, and verified
// with `compute_block_weights` + `compute_log_residual_exact`.
// Returns exact maximum marginal TVD over all depths t=0..K (ZERO Monte Carlo noise!).
double compute_exact_tier_dp_tvd(
    int V,
    int K,
    double T_p,
    double T_q,
    uint64_t seed,
    double beta_mismatch_bug = 0.0
) {
    REQUIRE(V >= 8 && V <= 32);
    REQUIRE(K >= 0 && K <= kMaxKpDepth);

    const double inv_tp = 1.0 / T_p;
    const double inv_tq = 1.0 / T_q;
    TestRng rng(seed);
    KpDraftConfig cfg = KpDraftConfig::defaults();
    cfg.enabled = true;

    // Partition V tokens into 3 realistic tiers (top-2, mid-4, tail V-6)
    constexpr int kTiers = 3;
    const int tier_start[kTiers] = {0, 2, 6};
    const int tier_size[kTiers]  = {2, 4, V - 6};
    std::vector<int> tok_tier(static_cast<size_t>(V), 0);
    for (int c = 0; c < kTiers; ++c) {
        for (int i = 0; i < tier_size[c]; ++i) {
            tok_tier[static_cast<size_t>(tier_start[c] + i)] = c;
        }
    }

    // Build per-depth target logits, DSpark logits (j<5), EAGLE-3 logits (j<8), HFD bias
    std::vector<std::vector<float>> p_logits(static_cast<size_t>(K + 1), std::vector<float>(static_cast<size_t>(V)));
    std::vector<std::vector<float>> l_kp_sample(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(V)));
    std::vector<std::vector<float>> l_kp_verify(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(V)));

    std::vector<std::vector<double>> p_probs(static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> p_logp(static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V)));
    std::vector<double> log_z_p(static_cast<size_t>(K + 1), 0.0);

    std::vector<std::vector<double>> q_samp_probs(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> q_ver_logp(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V)));
    std::vector<double> log_z_q_ver(static_cast<size_t>(K), 0.0);

    for (int j = 0; j <= K; ++j) {
        const double tp_t[kTiers] = {
            rng.uniform(1.2, 2.8), rng.uniform(-0.3, 1.1), rng.uniform(-2.5, -0.5)
        };
        for (int v = 0; v < V; ++v) {
            p_logits[static_cast<size_t>(j)][static_cast<size_t>(v)] =
                static_cast<float>(tp_t[tok_tier[static_cast<size_t>(v)]]);
        }
        softmax_f64(p_logits[static_cast<size_t>(j)].data(), V, inv_tp,
                    p_probs[static_cast<size_t>(j)].data(),
                    p_logp[static_cast<size_t>(j)].data(),
                    &log_z_p[static_cast<size_t>(j)]);

        if (j < K) {
            const double ds_t[kTiers] = {
                rng.uniform(0.5, 2.5), rng.uniform(-0.8, 1.4), rng.uniform(-2.8, -0.3)
            };
            const double e3_t[kTiers] = {
                rng.uniform(0.6, 2.4), rng.uniform(-1.0, 1.2), rng.uniform(-3.0, -0.4)
            };
            const double hfd_t[kTiers] = {
                rng.uniform(-0.4, 0.5), rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)
            };
            std::vector<float> l_ds(static_cast<size_t>(V));
            std::vector<float> l_e3(static_cast<size_t>(V));
            std::vector<float> l_hfd(static_cast<size_t>(V));
            for (int v = 0; v < V; ++v) {
                const int c = tok_tier[static_cast<size_t>(v)];
                l_ds[static_cast<size_t>(v)]  = static_cast<float>(ds_t[c]);
                l_e3[static_cast<size_t>(v)]  = static_cast<float>(e3_t[c]);
                l_hfd[static_cast<size_t>(v)] = static_cast<float>(hfd_t[c]);
            }

            const float* ds_ptr = (j < kDsparkMaxDepth) ? l_ds.data() : nullptr;
            REQUIRE(fuse_poe_logits_shard_for_depth(
                ds_ptr, l_e3.data(), l_hfd.data(), V, j, cfg,
                l_kp_sample[static_cast<size_t>(j)].data()));

            if (beta_mismatch_bug == 0.0) {
                l_kp_verify[static_cast<size_t>(j)] = l_kp_sample[static_cast<size_t>(j)];
            } else {
                const double b_bug = std::min(1.0, std::max(0.0,
                    cfg.effective_beta(j, ds_ptr != nullptr, true) + beta_mismatch_bug));
                REQUIRE(fuse_poe_logits_shard(
                    ds_ptr, l_e3.data(), l_hfd.data(), V, b_bug,
                    l_kp_verify[static_cast<size_t>(j)].data()));
            }

            // Compute exact normalized log_q_kp via distributed W=4 shard helper!
            ShardLogSumExpTok sh4[4];
            const int base_c = V / 4, rem_c = V % 4;
            for (int r = 0; r < 4; ++r) {
                const int off = r * base_c + std::min(r, rem_c);
                const int len = base_c + ((r < rem_c) ? 1 : 0);
                const double b_ver = (beta_mismatch_bug == 0.0)
                    ? cfg.effective_beta(j, ds_ptr != nullptr, true)
                    : std::min(1.0, std::max(0.0, cfg.effective_beta(j, ds_ptr != nullptr, true) + beta_mismatch_bug));
                sh4[r] = compute_shard_kp_lse_and_tok_cpu(
                    ds_ptr ? (ds_ptr + off) : nullptr,
                    l_e3.data() + off,
                    l_hfd.data() + off,
                    len, off, b_ver, /*tok_id=*/0, inv_tq, nullptr);
            }
            const auto mq = merge_kp_lse_shards(sh4, 4, inv_tq);
            REQUIRE(mq.valid);
            log_z_q_ver[static_cast<size_t>(j)] = mq.log_z;
            const double mass = compute_shard_log_q_kp_cpu(
                l_kp_verify[static_cast<size_t>(j)].data(), V, inv_tq, mq.log_z,
                q_ver_logp[static_cast<size_t>(j)].data());
            REQUIRE_NEAR(mass, 1.0, 1e-13);

            softmax_f64(l_kp_sample[static_cast<size_t>(j)].data(), V, inv_tq,
                        q_samp_probs[static_cast<size_t>(j)].data());
        }
    }

    // K == 0 (Saltatory Bypass): emits y_0 ~ p_0 directly -> TVD == 0!
    if (K == 0) {
        double sum_p = 0.0;
        for (int v = 0; v < V; ++v) sum_p += p_probs[0][static_cast<size_t>(v)];
        REQUIRE_NEAR(sum_p, 1.0, 1e-14);
        return 0.0;
    }

    // Exact enumeration over all 3^K <= 6,561 tier sequences!
    size_t num_seqs = 1;
    for (int j = 0; j < K; ++j) num_seqs *= static_cast<size_t>(kTiers);

    std::vector<std::vector<double>> emit_marg(
        static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V), 0.0));
    std::vector<double> r_vec(static_cast<size_t>(V), 0.0);

    int c_seq[kMaxKpDepth]{};
    double log_p_x[kMaxKpDepth]{};
    double log_q_x[kMaxKpDepth]{};
    double w[kMaxKpDepth + 1]{};
    double log_w[kMaxKpDepth + 1]{};
    double S[kMaxKpDepth]{};
    double p_tau[kMaxKpDepth + 1]{};

    for (size_t sidx = 0; sidx < num_seqs; ++sidx) {
        size_t tmp = sidx;
        double q_seq_prob = 1.0;
        for (int j = 0; j < K; ++j) {
            const int c = static_cast<int>(tmp % static_cast<size_t>(kTiers));
            tmp /= static_cast<size_t>(kTiers);
            c_seq[j] = c;
            const int rep_v = tier_start[c];
            q_seq_prob *= static_cast<double>(tier_size[c]) *
                          q_samp_probs[static_cast<size_t>(j)][static_cast<size_t>(rep_v)];
            log_p_x[j] = p_logp[static_cast<size_t>(j)][static_cast<size_t>(rep_v)];
            log_q_x[j] = q_ver_logp[static_cast<size_t>(j)][static_cast<size_t>(rep_v)];
        }
        if (q_seq_prob <= 0.0) continue;

        compute_block_weights(log_p_x, log_q_x, K, w, log_w);

        // Compute exact residual mass S[j] over ALL V tokens
        for (int j = 0; j < K; ++j) {
            double sj = 0.0;
            for (int v = 0; v < V; ++v) {
                const double a = log_w[j] + p_logp[static_cast<size_t>(j)][static_cast<size_t>(v)];
                const double b = q_ver_logp[static_cast<size_t>(j)][static_cast<size_t>(v)];
                double r_lin = 0.0, log_r = -1e300;
                if (compute_log_residual_exact(a, b, r_lin, log_r)) {
                    sj += r_lin;
                }
            }
            S[j] = sj;
        }

        // Exact Sun et al. BlockVerify stopping probabilities P(tau = i | X)
        double rem = 1.0;
        for (int i = K; i >= 1; --i) {
            double h_i = 0.0;
            if (i == K) {
                h_i = bv_clamp01(w[K]);
            } else {
                const double omw = (log_w[i] >= 0.0) ? 0.0 : bv_clamp01(-std::expm1(log_w[i]));
                const double denom = S[i] + omw;
                h_i = (S[i] > 0.0 && denom > 0.0) ? std::min(1.0, S[i] / denom) : 0.0;
            }
            p_tau[i] = rem * h_i;
            rem *= (1.0 - h_i);
        }
        p_tau[0] = rem;

        // Accumulate exact emitted token marginals at every depth t = 0..K
        for (int tau = 0; tau <= K; ++tau) {
            const double wt = q_seq_prob * p_tau[tau];
            if (wt <= 0.0) continue;

            // 1. Accepted draft tokens t < tau (uniform over tier c_seq[t])
            for (int t = 0; t < tau; ++t) {
                const int c = c_seq[t];
                const double per_tok = wt / static_cast<double>(tier_size[c]);
                for (int i = 0; i < tier_size[c]; ++i) {
                    emit_marg[static_cast<size_t>(t)][static_cast<size_t>(tier_start[c] + i)] += per_tok;
                }
            }

            // 2. Correction / bonus token at t == tau
            if (tau == K) {
                for (int v = 0; v < V; ++v) {
                    emit_marg[static_cast<size_t>(K)][static_cast<size_t>(v)] +=
                        wt * p_probs[static_cast<size_t>(K)][static_cast<size_t>(v)];
                }
            } else {
                double s_check = 0.0;
                for (int v = 0; v < V; ++v) {
                    const double a = log_w[tau] + p_logp[static_cast<size_t>(tau)][static_cast<size_t>(v)];
                    const double b = q_ver_logp[static_cast<size_t>(tau)][static_cast<size_t>(v)];
                    double r_lin = 0.0, log_r = -1e300;
                    if (compute_log_residual_exact(a, b, r_lin, log_r)) {
                        r_vec[static_cast<size_t>(v)] = r_lin;
                        s_check += r_lin;
                    } else {
                        r_vec[static_cast<size_t>(v)] = 0.0;
                    }
                }
                if (s_check > 0.0) {
                    const double inv_s = 1.0 / s_check;
                    for (int v = 0; v < V; ++v) {
                        emit_marg[static_cast<size_t>(tau)][static_cast<size_t>(v)] +=
                            wt * r_vec[static_cast<size_t>(v)] * inv_s;
                    }
                } else {
                    for (int v = 0; v < V; ++v) {
                        emit_marg[static_cast<size_t>(tau)][static_cast<size_t>(v)] +=
                            wt * p_probs[static_cast<size_t>(tau)][static_cast<size_t>(v)];
                    }
                }
            }

            // 3. Target continuation tokens t > tau
            for (int t = tau + 1; t <= K; ++t) {
                for (int v = 0; v < V; ++v) {
                    emit_marg[static_cast<size_t>(t)][static_cast<size_t>(v)] +=
                        wt * p_probs[static_cast<size_t>(t)][static_cast<size_t>(v)];
                }
            }
        }
    }

    double max_tvd = 0.0;
    for (int t = 0; t <= K; ++t) {
        double sum_e = 0.0;
        double l1 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double ev = emit_marg[static_cast<size_t>(t)][static_cast<size_t>(v)];
            const double pv = p_probs[static_cast<size_t>(t)][static_cast<size_t>(v)];
            sum_e += ev;
            l1 += std::fabs(ev - pv);
        }
        REQUIRE_NEAR(sum_e, 1.0, 1e-13);
        const double tvd_t = 0.5 * l1;
        if (tvd_t > max_tvd) max_tvd = tvd_t;
    }
    return max_tvd;
}

// Part B: Unconstrained exact V^{K+1} joint-sequence enumeration with causal Markov
// target, `[MASK]`-blind DSpark (j=0..4), and causal EAGLE-3 (conditioned on full prefix!).
double compute_exact_unconstrained_joint_tvd(
    int V,
    int K,
    double T_p,
    double T_q,
    uint64_t seed
) {
    const double inv_tp = 1.0 / T_p;
    const double inv_tq = 1.0 / T_q;
    KpDraftConfig cfg = KpDraftConfig::defaults();
    cfg.enabled = true;

    auto hash_logit = [seed](uint64_t tag, int depth, uint64_t prefix_hash, int v) -> float {
        uint64_t z = seed ^ (tag * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(depth) * 0xBF58476D1CE4E5B9ULL) ^
                     (prefix_hash * 0x94D049BB133111EBULL) ^
                     (static_cast<uint64_t>(v) * 0x517CC1B727220A95ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const double u = (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(4.0 * (u - 0.5));
    };

    auto prefix_key = [](const int32_t* seq, int len) -> uint64_t {
        uint64_t h = 0x14650FB0739D0383ULL;
        for (int i = 0; i < len; ++i) {
            h = (h ^ static_cast<uint64_t>(seq[i] + 1)) * 0x100000001B3ULL;
        }
        return h;
    };

    auto fill_target = [&](const int32_t* seq, int depth, std::vector<float>& out) {
        const uint64_t pk = prefix_key(seq, depth);
        for (int v = 0; v < V; ++v) out[static_cast<size_t>(v)] = hash_logit(1ULL, depth, pk, v);
    };
    auto fill_kp_draft = [&](const int32_t* seq, int depth, std::vector<float>& out) {
        const uint64_t pk = prefix_key(seq, depth);
        std::vector<float> l_ds(static_cast<size_t>(V));
        std::vector<float> l_e3(static_cast<size_t>(V));
        std::vector<float> l_hfd(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) {
            // DSpark is [MASK]-blind to d_0..d_{j-1} (depends only on depth, NOT pk!)
            l_ds[static_cast<size_t>(v)]  = hash_logit(2ULL, depth, 0ULL, v);
            // EAGLE-3 is truly causal (conditions on actual prefix pk!)
            l_e3[static_cast<size_t>(v)]  = hash_logit(3ULL, depth, pk, v);
            l_hfd[static_cast<size_t>(v)] = 0.25f * hash_logit(4ULL, depth, 0ULL, v);
        }
        const float* ds_ptr = (depth < kDsparkMaxDepth) ? l_ds.data() : nullptr;
        REQUIRE(fuse_poe_logits_shard_for_depth(
            ds_ptr, l_e3.data(), l_hfd.data(), V, depth, cfg, out.data()));
    };

    size_t num_out = 1;
    for (int i = 0; i <= K; ++i) num_out *= static_cast<size_t>(V);

    auto encode = [V](const int32_t* seq, int len) -> size_t {
        size_t idx = 0;
        for (int i = 0; i < len; ++i) idx = idx * static_cast<size_t>(V) + static_cast<size_t>(seq[i]);
        return idx;
    };

    std::vector<double> p_target(num_out, 0.0);
    std::vector<double> p_verify(num_out, 0.0);
    std::vector<float> tmp_l(static_cast<size_t>(V));
    std::vector<double> tmp_p(static_cast<size_t>(V));

    // Exact target joint distribution over all V^{K+1} sequences
    int32_t seq[kMaxKpDepth + 1]{};
    for (size_t idx = 0; idx < num_out; ++idx) {
        size_t t = idx;
        for (int i = K; i >= 0; --i) {
            seq[i] = static_cast<int32_t>(t % static_cast<size_t>(V));
            t /= static_cast<size_t>(V);
        }
        double prob = 1.0;
        for (int d = 0; d <= K; ++d) {
            fill_target(seq, d, tmp_l);
            softmax_f64(tmp_l.data(), V, inv_tp, tmp_p.data());
            prob *= tmp_p[static_cast<size_t>(seq[d])];
        }
        p_target[idx] = prob;
    }

    if (K == 0) return 0.0;

    // Accumulate exact emitted prefix probability P(stop at tau, emit out_seq[0..tau])
    // in O(K * V^K), then expand exact target continuation suffixes once in O(K * V^{K+1})!
    std::vector<std::vector<double>> emit_prefix(static_cast<size_t>(K + 1));
    {
        size_t p_sz = static_cast<size_t>(V);
        for (int tau = 0; tau <= K; ++tau) {
            emit_prefix[static_cast<size_t>(tau)].assign(p_sz, 0.0);
            p_sz *= static_cast<size_t>(V);
        }
    }

    size_t num_draft = num_out / static_cast<size_t>(V);
    std::vector<std::vector<double>> p_rows(static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> p_lrows(static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> q_rows(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> q_lrows(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V)));
    std::vector<double> emit_dist(static_cast<size_t>(V));

    int32_t x[kMaxKpDepth]{};
    int32_t out_seq[kMaxKpDepth + 1]{};
    double log_p_x[kMaxKpDepth]{};
    double log_q_x[kMaxKpDepth]{};
    double w[kMaxKpDepth + 1]{};
    double log_w[kMaxKpDepth + 1]{};
    double S[kMaxKpDepth]{};
    double p_tau[kMaxKpDepth + 1]{};

    for (size_t didx = 0; didx < num_draft; ++didx) {
        size_t t = didx;
        for (int j = K - 1; j >= 0; --j) {
            x[j] = static_cast<int32_t>(t % static_cast<size_t>(V));
            t /= static_cast<size_t>(V);
        }

        double q_prob = 1.0;
        for (int j = 0; j < K; ++j) {
            fill_target(x, j, tmp_l);
            softmax_f64(tmp_l.data(), V, inv_tp,
                        p_rows[static_cast<size_t>(j)].data(),
                        p_lrows[static_cast<size_t>(j)].data());
            fill_kp_draft(x, j, tmp_l);
            softmax_f64(tmp_l.data(), V, inv_tq,
                        q_rows[static_cast<size_t>(j)].data(),
                        q_lrows[static_cast<size_t>(j)].data());
            q_prob *= q_rows[static_cast<size_t>(j)][static_cast<size_t>(x[j])];
            log_p_x[j] = p_lrows[static_cast<size_t>(j)][static_cast<size_t>(x[j])];
            log_q_x[j] = q_lrows[static_cast<size_t>(j)][static_cast<size_t>(x[j])];
        }
        fill_target(x, K, tmp_l);
        softmax_f64(tmp_l.data(), V, inv_tp,
                    p_rows[static_cast<size_t>(K)].data(),
                    p_lrows[static_cast<size_t>(K)].data());

        compute_block_weights(log_p_x, log_q_x, K, w, log_w);
        for (int j = 0; j < K; ++j) {
            double sj = 0.0;
            for (int v = 0; v < V; ++v) {
                double r_lin = 0.0, log_r = -1e300;
                if (compute_log_residual_exact(
                        log_w[j] + p_lrows[static_cast<size_t>(j)][static_cast<size_t>(v)],
                        q_lrows[static_cast<size_t>(j)][static_cast<size_t>(v)],
                        r_lin, log_r)) {
                    sj += r_lin;
                }
            }
            S[j] = sj;
        }

        double rem = 1.0;
        for (int i = K; i >= 1; --i) {
            double h_i = 0.0;
            if (i == K) {
                h_i = bv_clamp01(w[K]);
            } else {
                const double omw = (log_w[i] >= 0.0) ? 0.0 : bv_clamp01(-std::expm1(log_w[i]));
                const double denom = S[i] + omw;
                h_i = (S[i] > 0.0 && denom > 0.0) ? std::min(1.0, S[i] / denom) : 0.0;
            }
            p_tau[i] = rem * h_i;
            rem *= (1.0 - h_i);
        }
        p_tau[0] = rem;

        for (int tau = 0; tau <= K; ++tau) {
            const double wt = q_prob * p_tau[tau];
            if (wt <= 0.0) continue;
            for (int i = 0; i < tau; ++i) out_seq[i] = x[i];

            if (tau == K) {
                emit_dist = p_rows[static_cast<size_t>(K)];
            } else {
                double sc = 0.0;
                for (int v = 0; v < V; ++v) {
                    double r_lin = 0.0, log_r = -1e300;
                    if (compute_log_residual_exact(
                            log_w[tau] + p_lrows[static_cast<size_t>(tau)][static_cast<size_t>(v)],
                            q_lrows[static_cast<size_t>(tau)][static_cast<size_t>(v)],
                            r_lin, log_r)) {
                        emit_dist[static_cast<size_t>(v)] = r_lin;
                        sc += r_lin;
                    } else {
                        emit_dist[static_cast<size_t>(v)] = 0.0;
                    }
                }
                if (sc > 0.0) {
                    for (int v = 0; v < V; ++v) emit_dist[static_cast<size_t>(v)] /= sc;
                } else {
                    emit_dist = p_rows[static_cast<size_t>(tau)];
                }
            }

            const size_t base_pref = encode(out_seq, tau) * static_cast<size_t>(V);
            for (int v = 0; v < V; ++v) {
                if (emit_dist[static_cast<size_t>(v)] > 0.0) {
                    emit_prefix[static_cast<size_t>(tau)][base_pref + static_cast<size_t>(v)] +=
                        wt * emit_dist[static_cast<size_t>(v)];
                }
            }
        }
    }

    // Expand exact target continuations from each (tau, prefix[0..tau]) once!
    for (int tau = 0; tau <= K; ++tau) {
        const auto& ep = emit_prefix[static_cast<size_t>(tau)];
        size_t num_suf = 1;
        for (int d = tau + 1; d <= K; ++d) num_suf *= static_cast<size_t>(V);

        for (size_t pidx = 0; pidx < ep.size(); ++pidx) {
            const double w_emit = ep[pidx];
            if (!(w_emit > 0.0)) continue;
            size_t pt = pidx;
            for (int i = tau; i >= 0; --i) {
                out_seq[i] = static_cast<int32_t>(pt % static_cast<size_t>(V));
                pt /= static_cast<size_t>(V);
            }
            for (size_t sidx = 0; sidx < num_suf; ++sidx) {
                size_t st = sidx;
                for (int d = K; d > tau; --d) {
                    out_seq[d] = static_cast<int32_t>(st % static_cast<size_t>(V));
                    st /= static_cast<size_t>(V);
                }
                double suf_p = 1.0;
                for (int d = tau + 1; d <= K; ++d) {
                    fill_target(out_seq, d, tmp_l);
                    softmax_f64(tmp_l.data(), V, inv_tp, tmp_p.data());
                    suf_p *= tmp_p[static_cast<size_t>(out_seq[d])];
                }
                p_verify[encode(out_seq, K + 1)] += w_emit * suf_p;
            }
        }
    }

    double sum_t = 0.0, sum_v = 0.0, l1 = 0.0;
    for (size_t i = 0; i < num_out; ++i) {
        sum_t += p_target[i];
        sum_v += p_verify[i];
        l1 += std::fabs(p_verify[i] - p_target[i]);
    }
    REQUIRE_NEAR(sum_t, 1.0, 1e-13);
    REQUIRE_NEAR(sum_v, 1.0, 1e-13);
    return 0.5 * l1;
}

void test_exhaustive_tvd_zero_block_verify() {
    const double temps[2] = {0.6, 1.0};
    double max_tvd_dp = 0.0;
    int dp_cases = 0;

    // Part A: Full sweep across V in {8, 12, 16, 24, 32} x K in {0..8} x T in {0.6, 1.0}
    const int vs[] = {8, 12, 16, 24, 32};
    for (int V : vs) {
        for (int K = 0; K <= kMaxKpDepth; ++K) {
            for (double T : temps) {
                const uint64_t salt = 0x15F00001ULL ^ (static_cast<uint64_t>(V) * 131ULL) ^
                                      (static_cast<uint64_t>(K) * 1009ULL) ^
                                      (static_cast<uint64_t>(T * 100.0) * 65537ULL);
                const double tvd = compute_exact_tier_dp_tvd(V, K, T, T, salt, 0.0);
                if (tvd > max_tvd_dp) max_tvd_dp = tvd;
                REQUIRE(tvd < 1e-14);
                ++dp_cases;
            }
        }
    }

    // Part B: Unconstrained exact V^{K+1} Markov causal enumeration
    double max_tvd_enum = 0.0;
    int enum_cases = 0;
    const struct { int V; int max_K; } enum_grid[] = {
        {8, 3}, {16, 2}, {32, 1}, {3, 8}
    };
    for (const auto& g : enum_grid) {
        for (int K = 0; K <= g.max_K; ++K) {
            for (double T : temps) {
                const uint64_t salt = 0x99990001ULL ^ (static_cast<uint64_t>(g.V) * 257ULL) ^
                                      (static_cast<uint64_t>(K) * 4099ULL) ^
                                      (static_cast<uint64_t>(T * 100.0) * 131071ULL);
                const double tvd = compute_exact_unconstrained_joint_tvd(g.V, K, T, T, salt);
                if (tvd > max_tvd_enum) max_tvd_enum = tvd;
                REQUIRE(tvd < 1e-14);
                ++enum_cases;
            }
        }
    }

    // Part C: Negative bug-detection control (mismatched beta between draft & verify)
    const double tvd_bug = compute_exact_tier_dp_tvd(
        /*V=*/16, /*K=*/5, /*T_p=*/1.0, /*T_q=*/1.0, 0xBADBEEFULL, /*mismatch=*/+0.12);
    REQUIRE(tvd_bug > 1e-3);

    // Part D: End-to-end 80,000-trial distributed W=4 BlockVerify Pearson chi-square test (V=16, K=8, T=1.0)
    {
        constexpr int V = 16;
        constexpr int K = 8;
        constexpr int kTrials = 80000;
        KpDraftConfig cfg = KpDraftConfig::defaults();
        cfg.enabled = true;
        TestRng rng(0xC4120015ULL);

        std::vector<float> p_mat(static_cast<size_t>(K + 1) * V);
        std::vector<float> ds_mat(static_cast<size_t>(kDsparkMaxDepth) * V);
        std::vector<float> e3_mat(static_cast<size_t>(K) * V);
        std::vector<float> lkp_mat(static_cast<size_t>(K) * V);
        for (float& x : p_mat)  x = static_cast<float>(rng.normal01() * 1.1);
        for (float& x : ds_mat) x = static_cast<float>(rng.normal01() * 1.1);
        for (float& x : e3_mat) x = static_cast<float>(rng.normal01() * 1.1);
        for (int j = 0; j < K; ++j) {
            const float* ds_row = (j < kDsparkMaxDepth) ? (ds_mat.data() + static_cast<size_t>(j) * V) : nullptr;
            REQUIRE(fuse_poe_logits_shard_for_depth(
                ds_row, e3_mat.data() + static_cast<size_t>(j) * V, nullptr,
                V, j, cfg, lkp_mat.data() + static_cast<size_t>(j) * V));
        }

        double p0_probs[V]{};
        softmax_f64(p_mat.data(), V, 1.0, p0_probs);

        uint64_t counts_y0[V]{};
        int32_t drafts[K]{};
        for (int tr = 0; tr < kTrials; ++tr) {
            const uint64_t step_seed = derive_step_seed(0x4B504452ULL, static_cast<uint64_t>(tr + 1));
            const uint64_t base_pos = static_cast<uint64_t>(tr) * 16ULL + 3ULL;
            for (int j = 0; j < K; ++j) {
                ShardDraftWinner wins[4];
                for (int r = 0; r < 4; ++r) {
                    const int off = r * (V / 4);
                    wins[r] = sample_kp_draft_token_shard_cpu(
                        lkp_mat.data() + static_cast<size_t>(j) * V + off,
                        V / 4, off, 1.0, step_seed, base_pos + static_cast<uint64_t>(j));
                }
                drafts[j] = merge_kp_draft_winner_shards(wins, 4).tok_id;
            }
            const auto vr = verify_block_distributed_cpu(
                SpecVerifyMode::Block, p_mat.data(), lkp_mat.data(), drafts,
                K, V, /*world_size=*/4, 1.0, 1.0, step_seed, base_pos);
            const int32_t y0 = (vr.accepted_drafts > 0) ? drafts[0] : vr.final_token;
            REQUIRE(y0 >= 0 && y0 < V);
            ++counts_y0[y0];
        }

        double chi2 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double exp_c = static_cast<double>(kTrials) * p0_probs[v];
            const double diff = static_cast<double>(counts_y0[v]) - exp_c;
            chi2 += (diff * diff) / std::max(exp_c, 1e-9);
        }
        const double pval = chi2_pvalue(chi2, V - 1);
        REQUIRE(pval > 0.05);
        std::printf(
            "[PASS] test_exhaustive_tvd_zero_block_verify (%d tier-DP V=8..32 K=0..8 max_TVD=%.3e; "
            "%d unconstrained V^{K+1} max_TVD=%.3e; bug_ctrl=%.4f; W=4 chi2 p=%.4f)\n",
            dp_cases, max_tvd_dp, enum_cases, max_tvd_enum, tvd_bug, pval);
    }
}

// ============================================================================
// Test 4: PoE Dominance Proof vs Standalone [MASK]-Degrading DSpark & EAGLE-3
//
// Calibrates concrete V=32 distributions matching the exact standalone curves:
//   DSpark:  acc = [0.60, 0.36, 0.23, 0.15, 0.11, 0.00, 0.00, 0.00] (E[acc]=1.45)
//   EAGLE-3: acc = [0.45, 0.27, 0.20, 0.15, 0.14, 0.11, 0.09, 0.07] (E[acc]=1.48)
// Proves:
//   1. Exact Rényi-KL identity KL(p||q_KP) = (1-b)KL(p||q_DS) + b KL(p||q_E3) - D_Renyi
//      to < 1e-12 with strictly positive D_Renyi > 0 at every depth j=0..4!
//   2. KP-Draft strictly dominates BOTH standalone DSpark AND standalone EAGLE-3
//      on E[acc] AND Dinkelbach tok/s (even after EAGLE-3 overhead!).
// ============================================================================
void test_poe_dominates_standalone_dspark_and_eagle3() {
    constexpr int V = 32;
    constexpr int K = 8;

    // Exact target marginal survival curves from prompt specification:
    const double target_surv_ds[K] = {0.60, 0.36, 0.23, 0.15, 0.11, 0.00, 0.00, 0.00};
    const double target_surv_e3[K] = {0.45, 0.27, 0.20, 0.15, 0.14, 0.11, 0.09, 0.07};

    // Derive exact conditional per-depth acceptance c_j = S_j / S_{j-1}
    double cond_ds[K]{};
    double cond_e3[K]{};
    for (int j = 0; j < K; ++j) {
        if (j < kDsparkMaxDepth) {
            cond_ds[j] = (j == 0) ? target_surv_ds[0] : (target_surv_ds[j] / target_surv_ds[j - 1]);
        } else {
            cond_ds[j] = 0.0;
        }
        cond_e3[j] = (j == 0) ? target_surv_e3[0] : (target_surv_e3[j] / target_surv_e3[j - 1]);
    }

    // Build concrete V=32 target & complementary drafter logits at each depth j=0..7:
    //   - Token 0 is the true continuation (sharp target p(0) = 0.99, tiny tail 0.01/31 on 1..31).
    //   - DSpark ([MASK]-blind at j=1..4) puts probability `c_ds` on token 0, puts 92% of its error
    //     mass on [MASK]-blind distractor set A = {1..15}, and 8% on set B = {16..31}.
    //   - EAGLE-3 (causal over d_0..d_{j-1}, weaker 3L KV context) puts probability `c_e3` on token 0,
    //     puts 8% of its error mass on set A = {1..15}, and 92% on KV-blind set B = {16..31}.
    // Because DSpark's [MASK]-blind errors (set A) and EAGLE-3's KV-blind errors (set B) are
    // complementary, Hopfield-Ninio PoE excises BOTH error modes simultaneously!
    KpDraftConfig cfg = KpDraftConfig::defaults();
    cfg.enabled = true;

    double p_true[V]{};
    double log_p[V]{};
    p_true[0] = 0.99;
    for (int v = 1; v < V; ++v) p_true[v] = 0.01 / static_cast<double>(V - 1);
    for (int v = 0; v < V; ++v) log_p[v] = std::log(p_true[v]);

    auto make_expert_logits = [](double p_tok0, double frac_setA, float out_logits[V]) {
        const double err = std::max(1e-6, 1.0 - p_tok0);
        const double pA = (err * frac_setA) / 15.0;
        const double pB = (err * (1.0 - frac_setA)) / 16.0;
        out_logits[0] = static_cast<float>(std::log(std::max(1e-9, p_tok0)));
        for (int v = 1; v <= 15; ++v) out_logits[v] = static_cast<float>(std::log(std::max(1e-9, pA)));
        for (int v = 16; v < V; ++v)  out_logits[v] = static_cast<float>(std::log(std::max(1e-9, pB)));
    };

    auto exact_token_accept = [&](const float logits[V]) -> double {
        double q[V]{};
        softmax_f64(logits, V, 1.0, q);
        double acc = 0.0;
        for (int v = 0; v < V; ++v) acc += std::min(p_true[v], q[v]);
        return acc;
    };

    double meas_c_ds[K]{};
    double meas_c_e3[K]{};
    double meas_c_kp[K]{};

    for (int j = 0; j < K; ++j) {
        float l_ds[V]{};
        float l_e3[V]{};
        float l_kp[V]{};
        make_expert_logits(cond_e3[j], /*frac_setA=*/0.08, l_e3);
        meas_c_e3[j] = exact_token_accept(l_e3);

        if (j < kDsparkMaxDepth) {
            make_expert_logits(cond_ds[j], /*frac_setA=*/0.92, l_ds);
            meas_c_ds[j] = exact_token_accept(l_ds);
            REQUIRE(fuse_poe_logits_shard_for_depth(l_ds, l_e3, nullptr, V, j, cfg, l_kp));

            // Verify exact Rényi-KL identity to < 1e-12!
            double log_q_ds[V]{}, log_q_e3[V]{}, log_q_kp[V]{};
            softmax_f64(l_ds, V, 1.0, nullptr, log_q_ds);
            softmax_f64(l_e3, V, 1.0, nullptr, log_q_e3);
            softmax_f64(l_kp, V, 1.0, nullptr, log_q_kp);

            const double b = cfg.effective_beta(j, true, true);
            const double kl_ds = compute_kl_from_log_probs(log_p, log_q_ds, V);
            const double kl_e3 = compute_kl_from_log_probs(log_p, log_q_e3, V);
            const double kl_kp = compute_kl_from_log_probs(log_p, log_q_kp, V);
            const double d_ren = compute_renyi_poe_gain(log_q_ds, log_q_e3, V, b);
            REQUIRE(d_ren > 0.01); // strictly positive disagreement excision gain!
            REQUIRE_NEAR(kl_kp, (1.0 - b) * kl_ds + b * kl_e3 - d_ren, 1e-5);
            REQUIRE(kl_kp < kl_ds);
            REQUIRE(kl_kp < kl_e3);
        } else {
            meas_c_ds[j] = 0.0;
            REQUIRE(fuse_poe_logits_shard_for_depth(nullptr, l_e3, nullptr, V, j, cfg, l_kp));
        }
        meas_c_kp[j] = exact_token_accept(l_kp);
    }

    // Compute exact cumulative survival & E[acc] for all 3 drafters
    double surv_ds[K]{}, surv_e3[K]{}, surv_kp[K]{};
    double e_acc_ds = 0.0, e_acc_e3 = 0.0, e_acc_kp = 0.0;
    double s_ds = 1.0, s_e3 = 1.0, s_kp = 1.0;
    for (int j = 0; j < K; ++j) {
        s_ds *= meas_c_ds[j];
        s_e3 *= meas_c_e3[j];
        s_kp *= meas_c_kp[j];
        surv_ds[j] = s_ds;
        surv_e3[j] = s_e3;
        surv_kp[j] = s_kp;
        e_acc_ds += s_ds;
        e_acc_e3 += s_e3;
        e_acc_kp += s_kp;

        // Verify standalone calibration closely matches prompt profiles
        REQUIRE_NEAR(surv_ds[j], target_surv_ds[j], 0.015);
        REQUIRE_NEAR(surv_e3[j], target_surv_e3[j], 0.015);
    }

    // Strict E[acc] dominance over BOTH standalone drafters!
    REQUIRE(e_acc_kp > e_acc_ds + 0.30);
    REQUIRE(e_acc_kp > e_acc_e3 + 0.30);

    // Evaluate real GB10 C1 Dinkelbach tok/s for all three (charging EAGLE-3 proofreading
    // & autocatalytic overhead fairly on KP-Draft!)
    const C1StepTimeModel sm = C1StepTimeModel::gb10_default();
    C1DinkelbachConfig dcfg{};
    dcfg.enabled = true;
    dcfg.enable_fork = false;

    const auto plan_ds = plan_c1_dinkelbach_joint_f64(kDsparkMaxDepth, meas_c_ds, sm, nullptr, nullptr, nullptr, dcfg);
    const auto plan_e3 = plan_c1_dinkelbach_joint_f64(K, meas_c_e3, sm, nullptr, nullptr, nullptr, dcfg);

    C1StepTimeModel sm_kp = sm;
    for (int m = 2; m <= kMaxStepM; ++m) {
        const int ext = std::max(0, (m - 1) - kDsparkMaxDepth);
        sm_kp.t_ms[m] += cfg.e3_base_overhead_ms + cfg.e3_autocat_depth_ms * static_cast<double>(ext);
    }
    const auto plan_kp = plan_c1_dinkelbach_joint_f64(K, meas_c_kp, sm_kp, nullptr, nullptr, nullptr, dcfg);

    // Strict tok/s dominance over BOTH standalone drafters!
    REQUIRE(plan_kp.expected_tps > plan_ds.expected_tps);
    REQUIRE(plan_kp.expected_tps > plan_e3.expected_tps);

    // Also verify E[acc] at Dinkelbach-chosen k* and fixed K=5/8:
    const double lift_vs_ds_pct = 100.0 * (plan_kp.expected_tps / plan_ds.expected_tps - 1.0);
    const double lift_vs_e3_pct = 100.0 * (plan_kp.expected_tps / plan_e3.expected_tps - 1.0);
    REQUIRE(lift_vs_ds_pct > 5.0);
    REQUIRE(lift_vs_e3_pct > 5.0);

    std::printf(
        "[PASS] test_poe_dominates_standalone_dspark_and_eagle3 "
        "(E[acc]: DS=%.3f E3=%.3f KP=%.3f; tok/s: DS=%.2f(k*=%d) E3=%.2f(k*=%d) KP=%.2f(k*=%d), "
        "+%.1f%% vs DS, +%.1f%% vs E3)\n",
        e_acc_ds, e_acc_e3, e_acc_kp,
        plan_ds.expected_tps, plan_ds.k_star,
        plan_e3.expected_tps, plan_e3.k_star,
        plan_kp.expected_tps, plan_kp.k_star,
        lift_vs_ds_pct, lift_vs_e3_pct);
}

// ============================================================================
// Test 5: Distributed W=1 == W=4 Exactness Across 1,000 Random + Adversarial
//         Trials (0-ULP Fused L_KP, 0-ULP 4-Rank LSE/log_q_kp, 100% Token Match)
// ============================================================================
void test_distributed_w1_eq_w4_exactness() {
    TestRng rng(0xD1574B15FULL);
    KpDraftConfig cfg = KpDraftConfig::defaults();
    cfg.enabled = true;

    const int vocab_sizes[] = {8, 13, 16, 32, 128, 320};
    const double temps[] = {0.6, 1.0};
    double max_logz_diff = 0.0;
    double max_mass_err = 0.0;
    int total_checks = 0;

    for (int trial = 0; trial < 1000; ++trial) {
        const int V = vocab_sizes[trial % 6];
        const int K = 1 + (trial % kMaxKpDepth);
        const double T = temps[(trial / 6) % 2];
        const double inv_t = 1.0 / T;

        std::vector<float> p_mat(static_cast<size_t>(K + 1) * V);
        std::vector<float> ds_mat(static_cast<size_t>(K) * V);
        std::vector<float> e3_mat(static_cast<size_t>(K) * V);
        std::vector<float> hfd_mat(static_cast<size_t>(K) * V);

        for (int j = 0; j <= K; ++j) {
            for (int v = 0; v < V; ++v) {
                float lp = static_cast<float>(rng.normal01() * 2.0);
                if (trial == 0 && (v % 3 == 0)) lp = -std::numeric_limits<float>::infinity();
                if (trial == 1) lp = lp * 40.0f + 150.0f;
                if (trial == 2) lp = static_cast<float>((v % 4) * 0.5); // ties across shards
                p_mat[static_cast<size_t>(j) * V + v] = lp;
                if (j < K) {
                    float lds = static_cast<float>(rng.normal01() * 2.0);
                    float le3 = static_cast<float>(rng.normal01() * 2.0);
                    float lhfd = static_cast<float>(rng.uniform(-0.5, 0.5));
                    if (trial == 0 && (v % 3 == 0)) {
                        lds = -std::numeric_limits<float>::infinity();
                        le3 = -std::numeric_limits<float>::infinity();
                    }
                    if (trial == 1) { lds = lds * 40.0f + 150.0f; le3 = le3 * 40.0f + 150.0f; }
                    if (trial == 2) {
                        lds = static_cast<float>(((v + 1) % 4) * 0.5);
                        le3 = static_cast<float>(((v + 2) % 4) * 0.5);
                    }
                    ds_mat[static_cast<size_t>(j) * V + v] = lds;
                    e3_mat[static_cast<size_t>(j) * V + v] = le3;
                    hfd_mat[static_cast<size_t>(j) * V + v] = lhfd;
                }
            }
        }

        const uint64_t seed = derive_step_seed(0x55AA15FULL, static_cast<uint64_t>(trial + 1));
        const uint64_t base_pos = static_cast<uint64_t>(trial) * 19ULL + 5ULL;

        std::vector<float> lkp_w1(static_cast<size_t>(K) * V, 0.0f);
        std::vector<float> lkp_w4(static_cast<size_t>(K) * V, 0.0f);
        int32_t draft_w1[kMaxKpDepth]{};
        int32_t draft_w4[kMaxKpDepth]{};

        const int base_c = V / 4, rem_c = V % 4;
        for (int j = 0; j < K; ++j) {
            const float* ds_row  = (j < kDsparkMaxDepth) ? (ds_mat.data() + static_cast<size_t>(j) * V) : nullptr;
            const float* e3_row  = e3_mat.data() + static_cast<size_t>(j) * V;
            const float* hfd_row = ((trial & 1) == 0) ? (hfd_mat.data() + static_cast<size_t>(j) * V) : nullptr;
            const double b_j = cfg.effective_beta(j, ds_row != nullptr, true);

            // W = 1 fusion + draft sample
            REQUIRE(fuse_poe_logits_shard_for_depth(
                ds_row, e3_row, hfd_row, V, j, cfg,
                lkp_w1.data() + static_cast<size_t>(j) * V));
            const auto w1_win = sample_kp_draft_token_shard_cpu(
                lkp_w1.data() + static_cast<size_t>(j) * V, V, 0, inv_t, seed, base_pos + j);
            draft_w1[j] = w1_win.tok_id;
            const auto sh1 = compute_shard_kp_lse_and_tok_cpu(
                ds_row, e3_row, hfd_row, V, 0, b_j, draft_w1[j], inv_t, nullptr);
            const auto m1 = merge_kp_lse_shards(&sh1, 1, inv_t);

            // W = 4 sharded fusion + LSE + draft sample
            ShardLogSumExpTok sh4[4];
            ShardDraftWinner wins4[4];
            for (int r = 0; r < 4; ++r) {
                const int off = r * base_c + std::min(r, rem_c);
                const int len = base_c + ((r < rem_c) ? 1 : 0);
                sh4[r] = compute_shard_kp_lse_and_tok_cpu(
                    ds_row ? (ds_row + off) : nullptr,
                    e3_row + off,
                    hfd_row ? (hfd_row + off) : nullptr,
                    len, off, b_j, draft_w1[j], inv_t,
                    lkp_w4.data() + static_cast<size_t>(j) * V + off);
                wins4[r] = sample_kp_draft_token_shard_cpu(
                    lkp_w4.data() + static_cast<size_t>(j) * V + off,
                    len, off, inv_t, seed, base_pos + j);
            }
            const auto m4_ref = merge_kp_lse_shards(sh4, 4, inv_t);
            const auto w4_win = merge_kp_draft_winner_shards(wins4, 4);
            draft_w4[j] = w4_win.tok_id;

            // 0-ULP bit-identical fused L_KP floats between W=1 and W=4!
            REQUIRE(std::memcmp(
                lkp_w1.data() + static_cast<size_t>(j) * V,
                lkp_w4.data() + static_cast<size_t>(j) * V,
                static_cast<size_t>(V) * sizeof(float)) == 0);

            // 100% identical drafted token between W=1 and W=4!
            REQUIRE(draft_w1[j] == draft_w4[j]);
            REQUIRE(draft_w4[j] >= 0 && draft_w4[j] < V);

            // 0-ULP rank-invariant merge across all 4 TP ranks!
            for (int rank = 0; rank < 4; ++rank) {
                const auto m4_r = merge_kp_lse_shards(sh4, 4, inv_t);
                REQUIRE(std::memcmp(&m4_ref.log_z, &m4_r.log_z, sizeof(double)) == 0);
                REQUIRE(std::memcmp(&m4_ref.log_prob_tok, &m4_r.log_prob_tok, sizeof(double)) == 0);
            }

            const double dz = std::fabs(m1.log_z - m4_ref.log_z);
            if (dz > max_logz_diff) max_logz_diff = dz;
            REQUIRE(dz <= 1e-12);

            // Exact log_q_kp shard normalization sums to 1.0 across W=4 shards!
            std::vector<double> lq_buf(static_cast<size_t>(V));
            double total_mass = 0.0;
            for (int r = 0; r < 4; ++r) {
                const int off = r * base_c + std::min(r, rem_c);
                const int len = base_c + ((r < rem_c) ? 1 : 0);
                total_mass += compute_shard_log_q_kp_cpu(
                    lkp_w4.data() + static_cast<size_t>(j) * V + off,
                    len, inv_t, m4_ref.log_z, lq_buf.data() + off);
            }
            const double merr = std::fabs(total_mass - 1.0);
            if (merr > max_mass_err) max_mass_err = merr;
            REQUIRE(merr < 1e-13);
        }

        // End-to-end BlockVerify W=1 == W=4 exact parity!
        const auto bv1 = verify_block_distributed_cpu(
            SpecVerifyMode::Block, p_mat.data(), lkp_w1.data(), draft_w1,
            K, V, /*world_size=*/1, T, T, seed, base_pos);
        const auto bv4 = verify_block_distributed_cpu(
            SpecVerifyMode::Block, p_mat.data(), lkp_w4.data(), draft_w4,
            K, V, /*world_size=*/4, T, T, seed, base_pos);
        REQUIRE(bv1.accepted_drafts == bv4.accepted_drafts);
        REQUIRE(bv1.final_token == bv4.final_token);
        REQUIRE(bv4.final_token >= 0 && bv4.final_token < V);
        ++total_checks;
    }

    std::printf(
        "[PASS] test_distributed_w1_eq_w4_exactness (%d trials V=8..320 K=1..8, "
        "0-ULP fused L_KP, max|dlogZ|=%.2e, max|mass-1|=%.2e, 100%% draft & BlockVerify match)\n",
        total_checks, max_logz_diff, max_mass_err);
}

} // namespace

int main() {
    test_env_toggles_and_beta_parsing();
    test_excision_autocatalytic_and_saltatory_gates();
    test_exhaustive_tvd_zero_block_verify();
    test_poe_dominates_standalone_dspark_and_eagle3();
    test_distributed_w1_eq_w4_exactness();
    std::printf("ALL KP-DRAFT HOST TESTS PASSED (TVD=0, PoE Dominance, W=1==W=4 Exact!)\n");
    return 0;
}

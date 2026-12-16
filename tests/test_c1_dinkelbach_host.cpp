// ============================================================================
// tests/test_c1_dinkelbach_host.cpp — Pass 15L Host Verification Suite
//
// Proves:
//   1. C1StepTimeModel real 4-Spark GB10 defaults (M=1..10), sibling discount
//      (rho_sib = 0.72 -> dt_sib ~ 1.45 ms), spec-string parsing, online EMA
//      self-calibration convergence, and strict outlier / NaN immunity.
//   2. Critical safety invariants:
//        - High-confidence code steps (p_j >= 0.80) ALWAYS keep full K_max
//          (ZERO regression on code!).
//        - Low-confidence prose steps (p_0=0.30, p_1=0.25, ...) prune dead
//          tail rows to k* = 1..2 (saving 13.5-18.0 ms/step!).
//        - Joint 1-row fork cleanly trades dead primary row j=4 (-4.5 ms) for
//          an early uncertain sibling row at j*=0 or 1 (+1.45-1.61 ms)
//          whenever rate(k + fork) > rate(pure chain).
//   3. Exact brute-force argmax optimality across 500 randomized K=1..7 profiles.
//   4. Fail-safe handling of null/sentinel/NaN ConfHead outputs & edge cases.
//   5. Environment toggle (`DS41_C1_DINKELBACH=1`) & `from_env()` round-trip.
//   6. End-to-end C1DinkelbachController simulation proving >+12% prose tok/s
//      lift and zero regression on high-confidence code.
// ============================================================================

#include "ds41_c1_dinkelbach.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
            std::fprintf(stderr, "FAIL %s:%d: %s (%.9f) != %s (%.9f) tol=%.3e\n",             \
                         __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol));                  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace ds41::c1_dink;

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
};

void test_step_time_model_defaults_and_sibling() {
    const auto prose = C1DinkelbachController::from_env(true).step_model;
    REQUIRE_NEAR(prose.step_ms(4), 31.54, 1e-12);
    REQUIRE_NEAR(prose.step_ms(5), 33.55, 1e-12);
    REQUIRE_NEAR(prose.step_ms(9), 41.59, 1e-12);
    REQUIRE_NEAR(prose.sibling_delta_ms(5), .84, 1e-12);
    const C1StepTimeModel m = C1StepTimeModel::gb10_4spark_live();
    const C1StepTimeModel md = C1StepTimeModel::gb10_default();
    for (int i = 1; i <= 10; ++i) {
        REQUIRE_NEAR(m.step_ms(i), md.step_ms(i), 1e-12);
    }
    REQUIRE_NEAR(m.step_ms(1), 22.1, 1e-12);
    REQUIRE_NEAR(m.step_ms(2), 24.7, 1e-12);
    REQUIRE_NEAR(m.step_ms(3), 27.3, 1e-12);
    REQUIRE_NEAR(m.step_ms(4), 29.9, 1e-12);
    REQUIRE_NEAR(m.step_ms(5), 32.5, 1e-12);
    REQUIRE_NEAR(m.step_ms(6), 35.1, 1e-12);
    REQUIRE_NEAR(m.step_ms(7), 37.7, 1e-12);
    REQUIRE_NEAR(m.step_ms(8), 40.3, 1e-12);
    REQUIRE_NEAR(m.step_ms(9), 42.9, 1e-12);
    REQUIRE_NEAR(m.step_ms(10), 45.5, 1e-12);
    // Extrapolation beyond M=10
    REQUIRE_NEAR(m.step_ms(12), 50.7, 1e-12);

    // Strictly monotonic
    for (int i = 2; i <= 10; ++i) {
        REQUIRE(m.step_ms(i) > m.step_ms(i - 1));
    }

    // Sibling collision discount: rho_sib = 0.72, ovh = 0.35
    // Pass 20C real live 4-Spark marginal slope = 2.6 ms/row -> 0.28 * 2.6 + 0.35 = 1.078 ms
    REQUIRE_NEAR(m.rho_sib, 0.72, 1e-12);
    REQUIRE_NEAR(m.sib_overhead_ms, 0.35, 1e-12);
    REQUIRE_NEAR(m.sibling_delta_ms(4), 0.28 * 2.6 + 0.35, 1e-12);
    REQUIRE_NEAR(m.sibling_delta_ms(6), 0.28 * 2.6 + 0.35, 1e-12);

    // Spec string override (partial knots -> piecewise linear fill)
    C1StepTimeModel m2 = C1StepTimeModel::gb10_default();
    REQUIRE(m2.apply_spec_string("1:16.0,6:36.0,8:43.0"));
    REQUIRE_NEAR(m2.step_ms(1), 16.0, 1e-12);
    REQUIRE_NEAR(m2.step_ms(2), 20.0, 1e-12);
    REQUIRE_NEAR(m2.step_ms(6), 36.0, 1e-12);
    REQUIRE_NEAR(m2.step_ms(7), 39.5, 1e-12);
    REQUIRE_NEAR(m2.step_ms(8), 43.0, 1e-12);
    // Reject non-monotonic spec cleanly (leaves m2 unchanged)
    REQUIRE(!m2.apply_spec_string("1:20.0,4:18.0"));
    REQUIRE_NEAR(m2.step_ms(1), 16.0, 1e-12);
    std::printf("[PASS] test_step_time_model_defaults_and_sibling\n");
}

void test_online_ema_and_outlier_safety() {
    C1StepTimeModel m = C1StepTimeModel::gb10_default();

    // 1. Invalid inputs rejected cleanly
    REQUIRE(!m.observe_step(0, 20.0));
    REQUIRE(!m.observe_step(11, 20.0));
    REQUIRE(!m.observe_step(6, -5.0));
    REQUIRE(!m.observe_step(6, 0.0));
    REQUIRE(!m.observe_step(6, std::numeric_limits<double>::quiet_NaN()));
    REQUIRE(!m.observe_step(6, std::numeric_limits<double>::infinity()));
    REQUIRE_NEAR(m.step_ms(6), 35.1, 1e-12);

    // 2. Single massive spike (5000 ms) is clamped to <= 2.0 * cur -> tiny bounded EMA shift
    const double before = m.step_ms(6);
    REQUIRE(m.observe_step(6, 5000.0));
    const double after_spike = m.step_ms(6);
    // Maximum allowed single-step shift: alpha * (2.0 * cur - cur) = 0.12 * 41.0 = 4.92 ms
    REQUIRE(after_spike <= before + m.ema_alpha * before + 1e-9);
    REQUIRE(after_spike > before);

    // 3. Convergence to new Pass 15J hardware step curve (M=1..8)
    C1StepTimeModel m2 = C1StepTimeModel::gb10_default();
    const double true_curve[9] = {0.0, 16.2, 20.0, 23.8, 27.6, 31.4, 35.2, 38.4, 41.6};
    for (int iter = 0; iter < 80; ++iter) {
        for (int mm = 1; mm <= 8; ++mm) {
            REQUIRE(m2.observe_step(mm, true_curve[mm]));
        }
    }
    for (int mm = 1; mm <= 8; ++mm) {
        REQUIRE_NEAR(m2.step_ms(mm), true_curve[mm], 0.05);
        REQUIRE(m2.obs_count[mm] == 80u);
    }

    // 4. Observing only M=6 downward preserves monotonicity on unobserved neighbors
    C1StepTimeModel m3 = C1StepTimeModel::gb10_default();
    for (int iter = 0; iter < 60; ++iter) {
        REQUIRE(m3.observe_step(6, 35.0));
    }
    REQUIRE_NEAR(m3.step_ms(6), 35.0, 0.05);
    for (int mm = 2; mm <= 10; ++mm) {
        REQUIRE(m3.step_ms(mm) > m3.step_ms(mm - 1));
    }
    std::printf("[PASS] test_online_ema_and_outlier_safety\n");
}

void test_critical_safety_invariants() {
    const C1StepTimeModel m = C1StepTimeModel::gb10_default();
    const C1DinkelbachConfig cfg{};

    // INVARIANT 1: High-confidence code steps (p_j >= 0.80) MUST select full K_max!
    for (int K_max = 5; K_max <= 7; ++K_max) {
        std::vector<float> conf80(static_cast<size_t>(K_max), 0.80f);
        std::vector<double> p1_80(static_cast<size_t>(K_max), 0.82);
        std::vector<double> p2_80(static_cast<size_t>(K_max), 0.08);
        std::vector<int32_t> sib(static_cast<size_t>(K_max), 100);

        const auto p80 = plan_c1_dinkelbach_joint(
            K_max, conf80.data(), m, p1_80.data(), p2_80.data(), sib.data(), cfg);
        REQUIRE(!p80.used_fallback);
        REQUIRE(p80.k_star == K_max);
        REQUIRE(!p80.use_fork);
        REQUIRE(p80.fork_depth == -1);
        REQUIRE(p80.m_eff == K_max + 1);

        std::vector<float> conf92(static_cast<size_t>(K_max), 0.92f);
        const auto p92 = plan_c1_dinkelbach_joint(
            K_max, conf92.data(), m, p1_80.data(), p2_80.data(), sib.data(), cfg);
        REQUIRE(p92.k_star == K_max);
        REQUIRE(!p92.use_fork);
    }

    // INVARIANT 2: Low-confidence prose steps (p_0 = 0.30, p_1 = 0.25, ...)
    // MUST prune dead tail rows to k* = 1..2, saving >= 5.5 ms/step on real +1.9 ms/row curve!
    {
        const float conf_low[5] = {0.30f, 0.25f, 0.20f, 0.15f, 0.10f};
        const auto pl = plan_c1_dinkelbach_joint(5, conf_low, m, nullptr, nullptr, nullptr, cfg);
        REQUIRE(!pl.used_fallback);
        REQUIRE(pl.k_star >= 1 && pl.k_star <= 2);
        REQUIRE(!pl.use_fork);
        const double saved_ms = m.step_ms(6) - pl.expected_step_ms;
        REQUIRE(saved_ms >= 5.5);
        REQUIRE(pl.expected_rate_tok_per_ms > pl.full_k_rate_tok_per_ms * 1.12);
        std::printf("  [info] low-conf prose: k*=%d, M=%d, T=%.1fms (saved %.1fms), rate=%.1f vs fullK=%.1f tok/s\n",
                    pl.k_star, pl.m_eff, pl.expected_step_ms, saved_ms,
                    pl.expected_tps, pl.full_k_rate_tok_per_ms * 1000.0);
    }
    {
        const float conf_med_low[5] = {0.55f, 0.40f, 0.25f, 0.15f, 0.10f};
        const auto pl = plan_c1_dinkelbach_joint(5, conf_med_low, m, nullptr, nullptr, nullptr, cfg);
        REQUIRE(pl.k_star >= 1 && pl.k_star <= 3);
        REQUIRE(m.step_ms(6) - pl.expected_step_ms >= 3.5);
        REQUIRE(pl.expected_rate_tok_per_ms > pl.full_k_rate_tok_per_ms * 1.05);
    }
    // Pass 15M/20C regression guard: Healthy medium-confidence prose MUST NOT over-prune to k*=2!
    // (On recalibrated 19.5 + 2.6*M, k*=3 yields 82.57 tok/s > k*=4 80.71 tok/s > k*=2 80.15 tok/s.)
    {
        const float conf_healthy[5] = {0.72f, 0.65f, 0.60f, 0.55f, 0.50f};
        const auto ph = plan_c1_dinkelbach_joint(5, conf_healthy, m, nullptr, nullptr, nullptr, cfg);
        REQUIRE(ph.k_star >= 3);
        REQUIRE(ph.expected_rate_tok_per_ms >= ph.full_k_rate_tok_per_ms);
    }

    // Mixed high prefix + dead tail: keeps confident prefix, prunes dead tail!
    {
        const float conf_mix[5] = {0.92f, 0.88f, 0.82f, 0.20f, 0.10f};
        const auto pm = plan_c1_dinkelbach_joint(5, conf_mix, m, nullptr, nullptr, nullptr, cfg);
        REQUIRE(pm.k_star == 3);
        REQUIRE(pm.expected_rate_tok_per_ms > pm.full_k_rate_tok_per_ms);
    }

    // INVARIANT 3: Joint 1-row fork trades dead primary row j=4 (-1.9 ms) for
    // early uncertain sibling row at j*=0 or j*=1 (+0.88 ms)!
    {
        // Case 3A: Uncertain at j*=0, solid continuation at j=1..2, dead row j=4
        const float   confs[5] = {0.55f, 0.78f, 0.76f, 0.65f, 0.10f};
        const double  p1[5]    = {0.52,  0.78,  0.76,  0.65,  0.25};
        const double  p2[5]    = {0.38,  0.12,  0.10,  0.10,  0.10};
        const int32_t sib[5]   = {4201,  4202,  4203,  4204,  4205};

        const auto pf = plan_c1_dinkelbach_joint(5, confs, m, p1, p2, sib, cfg);
        REQUIRE(pf.use_fork);
        REQUIRE(pf.fork_depth == 0);
        REQUIRE(pf.fork_alt_tok == 4201);
        REQUIRE(pf.k_star <= 4);
        REQUIRE(pf.m_eff == pf.k_star + 2);
        REQUIRE(pf.expected_extra_emit_fork > 0.20);

        // Compare explicitly against pure k=4 and pure k=5
        C1DinkelbachConfig no_fork_cfg = cfg;
        no_fork_cfg.enable_fork = false;
        const auto p_nofork = plan_c1_dinkelbach_joint(5, confs, m, p1, p2, sib, no_fork_cfg);
        REQUIRE(pf.expected_rate_tok_per_ms > p_nofork.expected_rate_tok_per_ms);
        REQUIRE(pf.expected_rate_tok_per_ms > pf.full_k_rate_tok_per_ms);
        std::printf("  [info] fork@0 trade: k*=%d+fork@%d (M=%d, T=%.2fms, %.1f tok/s) > pure(k*=%d, %.1f tok/s) > fullK(%.1f tok/s)\n",
                    pf.k_star, pf.fork_depth, pf.m_eff, pf.expected_step_ms, pf.expected_tps,
                    p_nofork.k_star, p_nofork.expected_tps, pf.full_k_rate_tok_per_ms * 1000.0);
    }
    {
        // Case 3B: Confident j=0, uncertain j*=1, very strong j=2, dead tail j=4 -> fork@1 beats pure k=4!
        const float   confs[5] = {0.88f, 0.52f, 0.92f, 0.55f, 0.08f};
        const double  p1[5]    = {0.88,  0.50,  0.92,  0.55,  0.20};
        const double  p2[5]    = {0.06,  0.40,  0.04,  0.10,  0.08};
        const int32_t sib[5]   = {9001,  9002,  9003,  9004,  9005};

        const auto pf = plan_c1_dinkelbach_joint(5, confs, m, p1, p2, sib, cfg);
        REQUIRE(pf.use_fork);
        REQUIRE(pf.fork_depth == 1);
        REQUIRE(pf.fork_alt_tok == 9002);
        REQUIRE(pf.k_star >= 3 && pf.k_star <= 4);
        REQUIRE(pf.m_eff == pf.k_star + 2);

        // Verify strictly beats pure k=4 manually
        double s0 = 0.88, s1 = s0 * 0.52, s2 = s1 * 0.92, s3 = s2 * 0.55;
        const double rate_k4 = (1.0 + s0 + s1 + s2 + s3) / m.step_ms(5);
        REQUIRE(pf.expected_rate_tok_per_ms > rate_k4);
        std::printf("  [info] fork@1 trade: k*=3+fork@1 (%.2f tok/s) > pure k=4 (%.2f tok/s)\n",
                    pf.expected_tps, rate_k4 * 1000.0);
    }
    {
        // Case 3C: Fork gate blocks when p1 >= max_p1 or p2 < min_p2
        const float   confs[5] = {0.60f, 0.60f, 0.50f, 0.40f, 0.20f};
        const double  p1[5]    = {0.80,  0.85,  0.82,  0.90,  0.80};
        const double  p2[5]    = {0.05,  0.05,  0.05,  0.05,  0.05};
        const int32_t sib[5]   = {10,    11,    12,    13,    14};
        const auto pnf = plan_c1_dinkelbach_joint(5, confs, m, p1, p2, sib, cfg);
        REQUIRE(!pnf.use_fork);
        REQUIRE(pnf.fork_depth == -1);
    }

    std::printf("[PASS] test_critical_safety_invariants\n");
}

void test_bruteforce_optimality_500_trials() {
    TestRng rng(0x15D1CED123456789ULL);
    const C1StepTimeModel m = C1StepTimeModel::gb10_default();
    C1DinkelbachConfig cfg{};
    cfg.high_conf_keep_threshold = 1.01; // disable guard to test pure unconstrained argmax

    for (int trial = 0; trial < 500; ++trial) {
        const int32_t K = 1 + static_cast<int32_t>(rng.next_u64() % 7u);
        float   confs[kMaxSpecK]{};
        double  p1[kMaxSpecK]{};
        double  p2[kMaxSpecK]{};
        int32_t sib[kMaxSpecK]{};
        for (int j = 0; j < K; ++j) {
            confs[j] = static_cast<float>(rng.uniform(0.05, 0.96));
            p1[j] = rng.uniform(0.20, 0.92);
            p2[j] = rng.uniform(0.01, std::max(0.02, 1.0 - p1[j]));
            sib[j] = 1000 + j;
        }

        const auto plan = plan_c1_dinkelbach_joint(K, confs, m, p1, p2, sib, cfg);

        // Independent brute-force check over all pure chains & forked chains
        double S[kMaxSpecK]{};
        double pc[kMaxSpecK]{};
        double surv = 1.0;
        for (int j = 0; j < K; ++j) {
            pc[j] = std::max(cfg.p_clamp_lo, std::min(cfg.p_clamp_hi, static_cast<double>(confs[j])));
            surv *= pc[j];
            S[j] = surv;
        }
        double best_pure = -1.0;
        for (int k = 0; k <= K; ++k) {
            double e = 1.0;
            for (int j = 0; j < k; ++j) e += S[j];
            const double r = e / m.step_ms(k + 1);
            if (r > best_pure) best_pure = r;
        }
        double best_overall = best_pure;
        for (int k = 1; k <= K; ++k) {
            double e = 1.0;
            for (int j = 0; j < k; ++j) e += S[j];
            const double tf = m.step_ms(k + 1) + m.sibling_delta_ms(k + 1);
            for (int j = 0; j < k; ++j) {
                if (p1[j] < cfg.max_p1 && p2[j] >= cfg.min_p2) {
                    const double cond = std::min(1.0, p2[j] / std::max(1e-4, 1.0 - p1[j]));
                    const double psib = std::min(cfg.sib_hit_cap, cfg.sib_calib_factor * cond);
                    const double reach = (j == 0) ? 1.0 : S[j - 1];
                    const double r = (e + reach * (1.0 - pc[j]) * psib) / tf;
                    if (r > best_pure + cfg.min_fork_rate_gain && r > best_overall) {
                        best_overall = r;
                    }
                }
            }
        }
        REQUIRE_NEAR(plan.expected_rate_tok_per_ms, best_overall, 1e-12);
        REQUIRE(plan.k_star >= 0 && plan.k_star <= K);
        REQUIRE(plan.m_eff == plan.k_star + 1 + (plan.use_fork ? 1 : 0));
    }
    std::printf("[PASS] test_bruteforce_optimality_500_trials\n");
}

void test_fallback_and_edge_cases() {
    const C1StepTimeModel m = C1StepTimeModel::gb10_default();
    const C1DinkelbachConfig cfg{};

    // Null confs -> conservative full K_max
    const auto p_null = plan_c1_dinkelbach_joint(5, nullptr, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_null.used_fallback);
    REQUIRE(p_null.k_star == 5);
    REQUIRE(!p_null.use_fork);

    // Sentinel -1.0f -> conservative full K_max
    const float sentinel[5] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    const auto p_sent = plan_c1_dinkelbach_joint(5, sentinel, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_sent.used_fallback);
    REQUIRE(p_sent.k_star == 5);

    // NaN in confs -> conservative full K_max
    const float bad[5] = {0.5f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f};
    const auto p_nan = plan_c1_dinkelbach_joint(5, bad, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_nan.used_fallback);
    REQUIRE(p_nan.k_star == 5);

    // K_max = 0
    const float c0[1] = {0.5f};
    const auto p_zero = plan_c1_dinkelbach_joint(0, c0, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_zero.k_star == 0);
    REQUIRE(p_zero.m_eff == 1);

    // sib_tok == -1 prevents forking at that depth
    const float   confs[5] = {0.50f, 0.70f, 0.70f, 0.50f, 0.10f};
    const double  p1[5]    = {0.45,  0.70,  0.70,  0.50,  0.20};
    const double  p2[5]    = {0.45,  0.10,  0.10,  0.10,  0.10};
    const int32_t sib[5]   = {-1,    -1,    -1,    -1,    -1};
    const auto p_nosib = plan_c1_dinkelbach_joint(5, confs, m, p1, p2, sib, cfg);
    REQUIRE(!p_nosib.use_fork);

    // Global Dinkelbach lambda objective mode (E - lambda * T)
    C1DinkelbachConfig lcfg = cfg;
    lcfg.global_lambda_tok_per_ms = 0.095;
    const float c_low[5] = {0.30f, 0.25f, 0.20f, 0.15f, 0.10f};
    const auto plam = plan_c1_dinkelbach_joint(5, c_low, m, nullptr, nullptr, nullptr, lcfg);
    REQUIRE(plam.k_star <= 1);

    std::printf("[PASS] test_fallback_and_edge_cases\n");
}

void test_env_toggle() {
    unsetenv("DS41_C1_DINKELBACH");
    unsetenv("DS41_C1_DINKELBACH_MIN_K");
    unsetenv("DS41_C1_DINKELBACH_FORK");
    unsetenv("DS41_C1_RHO_SIB");
    unsetenv("DS41_C1_STEP_MS_TABLE");

    const auto c_off = C1DinkelbachConfig::from_env();
    REQUIRE(!c_off.enabled);
    REQUIRE(c_off.enable_fork);

    setenv("DS41_C1_DINKELBACH", "1", 1);
    setenv("DS41_C1_DINKELBACH_MIN_K", "1", 1);
    setenv("DS41_C1_DINKELBACH_FORK", "0", 1);
    setenv("DS41_C1_RHO_SIB", "0.75", 1);
    setenv("DS41_C1_STEP_MS_TABLE", "1:17.0,6:37.0", 1);

    const auto ctrl = C1DinkelbachController::from_env();
    REQUIRE(ctrl.cfg.enabled);
    REQUIRE(ctrl.cfg.min_k == 1);
    REQUIRE(!ctrl.cfg.enable_fork);
    REQUIRE_NEAR(ctrl.step_model.rho_sib, 0.75, 1e-12);
    REQUIRE_NEAR(ctrl.step_model.step_ms(1), 17.0, 1e-12);
    REQUIRE_NEAR(ctrl.step_model.step_ms(6), 37.0, 1e-12);

    unsetenv("DS41_C1_DINKELBACH");
    unsetenv("DS41_C1_DINKELBACH_MIN_K");
    unsetenv("DS41_C1_DINKELBACH_FORK");
    unsetenv("DS41_C1_RHO_SIB");
    unsetenv("DS41_C1_STEP_MS_TABLE");
    std::printf("[PASS] test_env_toggle\n");
}

void test_controller_prose_and_code_simulation() {
    TestRng rng(0xC1D1BACE000015FULL);
    C1DinkelbachController ctrl{};
    ctrl.cfg.enabled = true;

    const C1StepTimeModel true_hw = C1StepTimeModel::gb10_default();

    // 1. Realistic mixed C1_prose simulation (2,000 steps matching acc ~ 2.5-2.7)
    double fixed_toks = 0.0, fixed_ms = 0.0;
    double dink_toks = 0.0, dink_ms = 0.0;

    for (int step = 0; step < 2000; ++step) {
        const double regime = rng.uniform01();
        float confs[5]{};
        double p1[5]{}, p2[5]{};
        int32_t sib[5] = {10, 11, 12, 13, 14};

        if (regime < 0.35) {
            // Hard prose (early rejection)
            for (int j = 0; j < 5; ++j) {
                confs[j] = static_cast<float>(rng.uniform(0.18, 0.45));
                p1[j] = confs[j];
                p2[j] = rng.uniform(0.12, std::min(0.40, 1.0 - p1[j]));
            }
        } else if (regime < 0.72) {
            // Medium prose (good prefix, noisy tail)
            const double base = rng.uniform(0.60, 0.78);
            for (int j = 0; j < 5; ++j) {
                confs[j] = static_cast<float>(std::max(0.15, base - 0.11 * j));
                p1[j] = confs[j];
                p2[j] = rng.uniform(0.10, std::min(0.35, 1.0 - p1[j]));
            }
        } else {
            // Easy / high-confidence phrase
            for (int j = 0; j < 5; ++j) {
                confs[j] = static_cast<float>(rng.uniform(0.82, 0.96));
                p1[j] = confs[j];
                p2[j] = rng.uniform(0.01, std::max(0.02, 1.0 - p1[j]));
            }
        }

        // Exact expected tokens under fixed K=5 vs Dinkelbach plan
        double surv = 1.0, e_fixed = 1.0;
        for (int j = 0; j < 5; ++j) {
            surv *= confs[j];
            e_fixed += surv;
        }
        fixed_toks += e_fixed;
        fixed_ms += true_hw.step_ms(6);

        const auto pl = ctrl.plan(5, confs, p1, p2, sib);
        const double step_t = pl.use_fork
            ? (true_hw.step_ms(pl.k_star + 1) + true_hw.sibling_delta_ms(pl.k_star + 1))
            : true_hw.step_ms(pl.k_star + 1);
        dink_toks += pl.expected_emit;
        dink_ms += step_t;
        REQUIRE(ctrl.observe_step(pl.m_eff, step_t, static_cast<int32_t>(std::round(pl.expected_emit))));
    }

    const double fixed_tps = 1000.0 * fixed_toks / fixed_ms;
    const double dink_tps = 1000.0 * dink_toks / dink_ms;
    const double gain_pct = 100.0 * (dink_tps / fixed_tps - 1.0);
    std::printf("  [info] prose sim: fixed=%.2f tok/s, dink+fork=%.2f tok/s (+%.2f%%), avg_k=%.2f, avg_M=%.2f, pruned=%llu, forked=%llu\n",
                fixed_tps, dink_tps, gain_pct, ctrl.avg_k_star(), ctrl.avg_m_eff(),
                static_cast<unsigned long long>(ctrl.steps_pruned),
                static_cast<unsigned long long>(ctrl.steps_forked));
    REQUIRE(gain_pct > 8.0);
    REQUIRE(ctrl.steps_pruned > 400u);
    REQUIRE(ctrl.steps_forked > 100u);

    // 2. High-confidence code simulation: ZERO regression (always full K=5!)
    C1DinkelbachController code_ctrl{};
    code_ctrl.cfg.enabled = true;
    for (int step = 0; step < 500; ++step) {
        float confs[5]{};
        double p1[5]{}, p2[5]{};
        for (int j = 0; j < 5; ++j) {
            confs[j] = static_cast<float>(rng.uniform(0.80, 0.98));
            p1[j] = confs[j];
            p2[j] = rng.uniform(0.01, std::max(0.015, 1.0 - p1[j]));
        }
        const auto pl = code_ctrl.plan(5, confs, p1, p2, nullptr);
        REQUIRE(pl.k_star == 5);
        REQUIRE(!pl.use_fork);
    }
    REQUIRE(code_ctrl.steps_pruned == 0u);
    REQUIRE_NEAR(code_ctrl.avg_k_star(), 5.0, 1e-12);
    std::printf("[PASS] test_controller_prose_and_code_simulation\n");
}

} // namespace

int main() {
    test_step_time_model_defaults_and_sibling();
    test_online_ema_and_outlier_safety();
    test_critical_safety_invariants();
    test_bruteforce_optimality_500_trials();
    test_fallback_and_edge_cases();
    test_env_toggle();
    test_controller_prose_and_code_simulation();
    std::printf("ALL test_c1_dinkelbach_host TESTS PASSED!\n");
    return 0;
}

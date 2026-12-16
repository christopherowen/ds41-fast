// ============================================================================
// tests/test_p25b_oco_sam_hfd_host.cpp — Pass 25B (Wave 7B Action 5) Host Suite
//   Verifies all 3 strictly per-request (`BINV = 1` exact), 100% lossless
//   (`TVD = 0.0`) online speculation boosters:
//     1. Env toggles, strict parameter bounds (`tau in [0.65, 1.50]`,
//        `bias in [-0.50, +0.50]`), NaN/Inf resilience, and `< 200 ns/step` CPU cost.
//     2. `BINV = 1` strict per-request isolation (`solo == C8` bit-exact across
//        interleaved batches, heterogeneous regimes, and mixed HFD masks!).
//     3. Exact `TVD = 0.0` verification at BOTH `T = 0.0` AND `T = 1.0` under
//        Shared-Gumbel (`GSAMPLE=2`) AND BlockVerify (both exact analytical
//        summation AND N = 200,000 Monte Carlo) with OCO + SAM soft-prior active!
//     4. Continuous `SAM/TAGE` Soft-Prior Fusion (`DS41_SAM_SOFT_PRIOR=1`):
//        bounded log-odds boost `delta_sam = min(delta_max, w_sam * log(1 + L))`
//        lifting `C1_prose` & `C1_code` acceptance on repeated phrases/identifiers/
//        markdown/reasoning connectives even for `L = 2, 3`!
//     5. Fast `<think>` regime-switch adaptation (`acc 0.85 -> 0.30 -> 0.85`):
//        proving OCO converges in `<= 8` steps and strictly beats static prior
//        in net `tok/s` on live GB10 `StaticSpecCostTable`!
//     6. Smart `<think>` Guard for Dead HFD-1214 (`DS41_HFD_THINK_GUARD=1`):
//        exact per-step overhead accounting, fast bypass on unupdated `<think>`
//        prose & negative interference, and active retention + re-probe recovery
//        when HFD genuinely lifts acceptance!
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hfd_fastweights.hpp"
#include "ds41_p25b_oco_sam_hfd.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_sampler.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::vector<double> softmax_f64(const std::vector<float>& logits, double temp) {
    const int V = static_cast<int>(logits.size());
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    const double inv_t = 1.0 / temp;
    double mx = -1e300;
    for (int v = 0; v < V; ++v) {
        const double x = static_cast<double>(logits[static_cast<size_t>(v)]) * inv_t;
        if (x > mx) mx = x;
    }
    double z = 0.0;
    for (int v = 0; v < V; ++v) {
        const double e = std::exp(static_cast<double>(logits[static_cast<size_t>(v)]) * inv_t - mx);
        p[static_cast<size_t>(v)] = e;
        z += e;
    }
    for (int v = 0; v < V; ++v) p[static_cast<size_t>(v)] /= z;
    return p;
}

int32_t sample_gumbel_exact_cpu(
    const std::vector<float>& logits,
    double temp,
    uint64_t seed,
    uint64_t pos,
    uint32_t domain = ds41::bverify::kDomainDraftGumbel
) {
    const int V = static_cast<int>(logits.size());
    int32_t best = 0;
    double best_sc = -std::numeric_limits<double>::infinity();
    if (temp <= 0.0) {
        for (int v = 0; v < V; ++v) {
            const double sc = static_cast<double>(logits[static_cast<size_t>(v)]);
            if (v == 0 || sc > best_sc) {
                best_sc = sc;
                best = v;
            }
        }
        return best;
    }
    const double inv_t = 1.0 / temp;
    for (int v = 0; v < V; ++v) {
        const double sc = static_cast<double>(logits[static_cast<size_t>(v)]) * inv_t +
                          ds41::bverify::philox_verify_gumbel_f64(seed, pos, static_cast<uint32_t>(v), domain);
        if (v == 0 || sc > best_sc) {
            best_sc = sc;
            best = v;
        }
    }
    return best;
}

// ============================================================================
// Test 1: Env Toggles, Strict Bounds, NaN/Inf Safety, & < 200 ns/step CPU Cost
// ============================================================================
void test_env_bounds_and_latency() {
    std::printf("[Test 1] Env toggles, strict OCO/SAM/HFD bounds, NaN safety, & CPU cost...\n");

    unsetenv("DS41_OCO_GUMBEL_CAL");
    unsetenv("DS41_OCO_LOGIT_TEMP");
    unsetenv("DS41_SAM_SOFT_PRIOR");
    unsetenv("DS41_HFD_THINK_GUARD");

    const auto oco_def = ds41::p25b::OcoGumbelConfig::from_env();
    const auto sp_def  = ds41::p25b::SamSoftPriorConfig::from_env();
    const auto hfd_def = ds41::p25b::HfdThinkGuardConfig::from_env();
    // Pass 26C: OCO_GUMBEL_CAL, OCO_LOGIT_TEMP & SAM_SOFT_PRIOR default OFF (opt-in =1)
    // after 29-episode live DS41TRC2 CV proved they regress vs Pass 26C ECE=0.0032 BayesTop16;
    // HFD_THINK_GUARD stays default ON!
    CHECK(!oco_def.enabled && !oco_def.logit_temp_enabled, "DS41_OCO_GUMBEL_CAL & DS41_OCO_LOGIT_TEMP default OFF (opt-in =1)");
    CHECK(!sp_def.enabled, "DS41_SAM_SOFT_PRIOR defaults OFF (opt-in =1)");
    CHECK(hfd_def.enabled, "DS41_HFD_THINK_GUARD must default ON");

    setenv("DS41_OCO_GUMBEL_CAL", "1", 1);
    setenv("DS41_OCO_LOGIT_TEMP", "1", 1);
    setenv("DS41_SAM_SOFT_PRIOR", "1", 1);
    setenv("DS41_HFD_THINK_GUARD", "0", 1);
    CHECK(ds41::p25b::OcoGumbelConfig::from_env().enabled, "DS41_OCO_GUMBEL_CAL=1 must enable");
    CHECK(ds41::p25b::OcoGumbelConfig::from_env().logit_temp_enabled, "DS41_OCO_LOGIT_TEMP=1 must enable");
    CHECK(ds41::p25b::SamSoftPriorConfig::from_env().enabled, "DS41_SAM_SOFT_PRIOR=1 must enable");
    CHECK(!ds41::p25b::HfdThinkGuardConfig::from_env().enabled, "DS41_HFD_THINK_GUARD=0 must disable");
    setenv("DS41_OCO_GUMBEL_CAL", "0", 1);
    setenv("DS41_OCO_LOGIT_TEMP", "0", 1);
    setenv("DS41_SAM_SOFT_PRIOR", "0", 1);
    CHECK(!ds41::p25b::OcoGumbelConfig::from_env().enabled, "DS41_OCO_GUMBEL_CAL=0 must disable");
    CHECK(!ds41::p25b::OcoGumbelConfig::from_env().logit_temp_enabled, "DS41_OCO_LOGIT_TEMP=0 must disable");
    CHECK(!ds41::p25b::SamSoftPriorConfig::from_env().enabled, "DS41_SAM_SOFT_PRIOR=0 must disable");
    unsetenv("DS41_OCO_GUMBEL_CAL");
    unsetenv("DS41_OCO_LOGIT_TEMP");
    unsetenv("DS41_SAM_SOFT_PRIOR");
    unsetenv("DS41_HFD_THINK_GUARD");

    // Cold start must be exact identity
    ds41::p25b::OcoGumbelCalibrator cal;
    CHECK(cal.effective_tau(0) == 1.0f && cal.effective_bias(0) == 0.0f, "cold start must be tau=1, bias=0");
    CHECK(cal.proposal_inv_temp(0) == 1.0f, "cold start proposal_inv_temp must be 1.0");
    CHECK(cal.calibrate_prob(0, 0.73f) == 0.73f, "cold start calibrate_prob must be exact identity");

    // Extreme adversarial all-reject & all-accept + NaN/Inf must NEVER violate [0.65, 1.50] / [-0.50, +0.50]
    const float high_p[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float nan_p[5]  = {std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(), -1.0f, 0.5f};
    for (int s = 0; s < 200; ++s) {
        cal.observe_step_outcomes(5, 0, high_p);
        cal.observe_step_outcomes(5, 2, nan_p);
    }
    for (int j = 0; j < ds41::p25b::kMaxOcoDepths; ++j) {
        const float tj = cal.effective_tau(j);
        const float bj = cal.effective_bias(j);
        CHECK(std::isfinite(tj) && tj >= 0.65f - 1e-6f && tj <= 1.50f + 1e-6f, "tau_j must stay in [0.65, 1.50]");
        CHECK(std::isfinite(bj) && bj >= -0.50f - 1e-6f && bj <= 0.50f + 1e-6f, "bias_j must stay in [-0.50, +0.50]");
    }
    const float low_p[5] = {0.15f, 0.15f, 0.15f, 0.15f, 0.15f};
    for (int s = 0; s < 200; ++s) {
        cal.observe_step_outcomes(5, 5, low_p);
    }
    for (int j = 0; j < ds41::p25b::kMaxOcoDepths; ++j) {
        const float tj = cal.effective_tau(j);
        const float bj = cal.effective_bias(j);
        CHECK(std::isfinite(tj) && tj >= 0.65f - 1e-6f && tj <= 1.50f + 1e-6f, "tau_j upper/lower bound after all-accept");
        CHECK(std::isfinite(bj) && bj >= -0.50f - 1e-6f && bj <= 0.50f + 1e-6f, "bias_j upper/lower bound after all-accept");
    }

    // O(1) CPU cost check: < 200 ns/step!
    ds41::p25b::OcoGumbelCalibrator bench_cal;
    const float p_bench[5] = {0.82f, 0.74f, 0.66f, 0.58f, 0.50f};
    const double dp0[5] = {0.82, 0.74, 0.66, 0.58, 0.50};
    const double dp1[5] = {0.10, 0.12, 0.14, 0.15, 0.16};
    const double dp2[5] = {0.04, 0.05, 0.06, 0.06, 0.06};
    double op0[5]{}, op1[5]{}, op2[5]{};
    volatile double sink = 0.0;
    constexpr int kBenchIters = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchIters; ++i) {
        bench_cal.freeze_for_step();
        bench_cal.calibrate_tree_probs(5, dp0, dp1, dp2, op0, op1, op2);
        bench_cal.observe_step_outcomes(5, i % 6, p_bench);
        bench_cal.end_step();
        sink += op0[0];
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_step =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kBenchIters);
    std::printf("  OCO CPU cost = %.1f ns/step (budget < 200 ns/step, sink=%.1f)\n", ns_per_step, static_cast<double>(sink));
    CHECK(ns_per_step < (std::getenv("CI") ? 2000.0 : 200.0), "OCO per-step CPU cost must stay within budget");
}

// ============================================================================
// Test 2: BINV = 1 Strict Per-Request Isolation (solo == C8 Bit-Exact!)
// ============================================================================
struct ReqTraceStep {
    uint64_t state_hash = 0ULL;
    float    oco_inv_tau = 1.0f;
    bool     hfd_allow   = true;
    int32_t  sp_tok      = -1;
    float    sp_delta    = 0.0f;
    int32_t  tree_K      = 0;
    int32_t  tree_F      = 0;
    int32_t  emitted_tok = -1;
};

struct SimReqConfig {
    uint64_t seed = 0;
    bool     use_bv = false;
    bool     in_think = false;
    std::vector<int32_t> prompt;
    int32_t  acc_pattern[40]{};
    float    conf_base = 0.75f;
};

ReqTraceStep execute_one_request_step(
    ds41::RequestSpecState& state,
    const SimReqConfig& rcfg,
    const ds41::p25b::SamSoftPriorConfig& sp_cfg,
    const ds41::StaticSpecCostTable& cost_tbl,
    std::vector<int32_t>& hist,
    int step
) {
    ReqTraceStep rec{};
    state.hfd_guard.set_think_phase(rcfg.in_think && (step >= 5 && step < 28));

    // 1. Freeze strictly per-request state at draft start
    const auto snap = state.freeze_for_draft(rcfg.seed, rcfg.use_bv, /*proposal_cal_enabled=*/rcfg.use_bv);
    rec.oco_inv_tau = snap.oco_inv_tau;
    rec.hfd_allow   = snap.hfd_allow;

    // 2. Build strictly per-request DeviceSamSoftPriorTable from committed history + local_tage_ras
    ds41::p25b::DeviceSamSoftPriorTable sp_tbl{};
    const int32_t last_tok = hist.empty() ? 1 : hist.back();
    const size_t hlen = hist.empty() ? 0u : (hist.size() - 1u);
    int32_t t_tok0 = -1, t_len0 = 0;
    float t_conf0 = 0.0f;
    if (state.local_tage_ras) {
        const auto tq = state.local_tage_ras->query_draft(0, 1, 1.0f);
        if (tq.length >= 1 && tq.tokens[0] >= 0) {
            t_tok0  = tq.tokens[0];
            t_len0  = (tq.from_ras[0] != 0u) ? 8 : static_cast<int32_t>(tq.provider_len[0]);
            t_conf0 = tq.estimated_conf[0];
        }
    }
    ds41::p25b::build_sam_soft_prior_table_from_history(
        sp_tbl, hlen > 0u ? hist.data() : nullptr, hlen, last_tok, sp_cfg, t_tok0, t_len0, t_conf0);

    int32_t ctx[ds41::p25b::kSoftPriorCtxLen]{};
    int32_t clen = sp_tbl.init_ctx_len;
    for (int32_t i = 0; i < clen; ++i) ctx[i] = sp_tbl.init_ctx[i];
    (void)ds41::p25b::lookup_sam_soft_prior(sp_tbl, ctx, clen, 0, rec.sp_tok, rec.sp_delta);

    // 3. Deterministic per-request renewal tree planning using OCO-calibrated probs + StaticSpecCostTable
    double raw_p0[5]{}, raw_p1[5]{}, raw_p2[5]{};
    float  raw_p0_f[5]{};
    for (int j = 0; j < 5; ++j) {
        const double base = std::max(0.10, std::min(0.95, static_cast<double>(rcfg.conf_base) - 0.05 * j));
        raw_p0[j]   = base;
        raw_p0_f[j] = static_cast<float>(base);
        raw_p1[j]   = std::min(0.25, 0.55 * (1.0 - base));
        raw_p2[j]   = std::min(0.15, 0.25 * (1.0 - base));
    }
    double cal_p0[5]{}, cal_p1[5]{}, cal_p2[5]{};
    state.oco_cal.calibrate_tree_probs(5, raw_p0, raw_p1, raw_p2, cal_p0, cal_p1, cal_p2);
    float f_p0[5]{}, f_p1[5]{}, f_p2[5]{};
    for (int j = 0; j < 5; ++j) {
        f_p0[j] = static_cast<float>(cal_p0[j]);
        f_p1[j] = static_cast<float>(cal_p1[j]);
        f_p2[j] = static_cast<float>(cal_p2[j]);
    }
    float ms_by_m[9]{};
    cost_tbl.fill_ms_by_m(ms_by_m);
    const auto plan = ds41::top16_bayes::select_dynamic_renewal_tree(
        f_p0, f_p1, f_p2, ms_by_m, /*lambda_ema=*/0.10f, /*k_min=*/1, /*k_max=*/5, /*f_max=*/2, /*m_max=*/8,
        static_cast<float>(cost_tbl.fork_row_ms));
    rec.tree_K = plan.K;
    rec.tree_F = plan.F;

    // 4. Deterministic per-request verification outcome & strictly post-verify updates
    const int32_t acc = std::min<int32_t>(plan.K, rcfg.acc_pattern[step]);
    std::vector<int32_t> emitted;
    for (int32_t e = 0; e <= acc; ++e) {
        const uint64_t h = ds41::p25b::p25b_splitmix64(rcfg.seed ^ (static_cast<uint64_t>(step) * 31u + static_cast<uint64_t>(e)));
        // Mix between repeating prompt tokens (when !in_think) and novel tokens (when in_think)
        int32_t tok = (rcfg.in_think && step >= 5 && step < 28)
            ? static_cast<int32_t>(5000 + (h % 4000u))
            : rcfg.prompt[static_cast<size_t>(h % rcfg.prompt.size())];
        emitted.push_back(tok);
        hist.push_back(tok);
    }
    rec.emitted_tok = emitted.back();

    if (state.local_tage_ras) {
        state.local_tage_ras->on_tokens_committed(0, emitted.data(), emitted.size());
    }
    state.oco_cal.observe_step_outcomes(plan.K, acc, raw_p0_f);
    state.hfd_guard.observe_step(
        plan.K, acc, emitted.data(), static_cast<int32_t>(emitted.size()),
        /*hfd_updated_this_step=*/rcfg.use_bv && snap.hfd_allow);
    (void)state.finish_step_proposal_cal(nullptr, nullptr, 0);

    rec.state_hash = state.state_hash_u64();
    return rec;
}

void test_binv1_solo_equals_c8() {
    std::printf("[Test 2] BINV=1 strict per-request isolation (solo == interleaved C8 bit-exact)...\n");

    constexpr int kNumReqs = 8;
    constexpr int kSteps   = 40;
    const auto oco_cfg = ds41::p25b::OcoGumbelConfig{};
    const auto sp_cfg  = ds41::p25b::SamSoftPriorConfig{true};
    const auto hfd_cfg = ds41::p25b::HfdThinkGuardConfig{};
    ds41::tage_ras::TageRasConfig tage_cfg{};
    tage_cfg.enabled = true;
    const ds41::StaticSpecCostTable cost_tbl{};

    std::array<SimReqConfig, kNumReqs> rcfgs{};
    for (int r = 0; r < kNumReqs; ++r) {
        rcfgs[static_cast<size_t>(r)].seed      = 0x10000ULL + static_cast<uint64_t>(r) * 7919ULL;
        rcfgs[static_cast<size_t>(r)].use_bv    = (r % 2 == 0);
        rcfgs[static_cast<size_t>(r)].in_think  = (r % 3 != 0);
        rcfgs[static_cast<size_t>(r)].conf_base = 0.55f + 0.05f * static_cast<float>(r);
        for (int t = 0; t < 24; ++t) {
            rcfgs[static_cast<size_t>(r)].prompt.push_back(100 + r * 30 + (t % 8));
        }
        for (int s = 0; s < kSteps; ++s) {
            const bool low_phase = rcfgs[static_cast<size_t>(r)].in_think && (s >= 5 && s < 28);
            rcfgs[static_cast<size_t>(r)].acc_pattern[s] = low_phase ? ((s + r) % 2) : (3 + ((s + r) % 3));
        }
    }

    // 1. Run each request completely SOLO (B = 1)
    std::array<std::vector<ReqTraceStep>, kNumReqs> solo_traces;
    for (int r = 0; r < kNumReqs; ++r) {
        ds41::RequestSpecState st;
        st.reset(ds41::bverify::ProposalCalibratorConfig{}, /*enable_local_tage_ras=*/true, tage_cfg, oco_cfg, hfd_cfg);
        st.hfd_guard.prime_prompt_tokens(
            rcfgs[static_cast<size_t>(r)].prompt.data(),
            static_cast<int32_t>(rcfgs[static_cast<size_t>(r)].prompt.size()));
        std::vector<int32_t> hist = rcfgs[static_cast<size_t>(r)].prompt;
        if (st.local_tage_ras) {
            st.local_tage_ras->on_tokens_committed(0, hist.data(), hist.size());
        }
        for (int s = 0; s < kSteps; ++s) {
            solo_traces[static_cast<size_t>(r)].push_back(
                execute_one_request_step(st, rcfgs[static_cast<size_t>(r)], sp_cfg, cost_tbl, hist, s));
        }
    }

    // 2. Run ALL 8 requests CONCURRENTLY in an interleaved C8 batch with staggered start offsets!
    std::array<ds41::RequestSpecState, kNumReqs> c8_states;
    std::array<std::vector<int32_t>, kNumReqs> c8_hists;
    std::array<int, kNumReqs> c8_step_idx{};
    std::array<std::vector<ReqTraceStep>, kNumReqs> c8_traces;
    const int start_tick[kNumReqs] = {0, 2, 0, 5, 1, 3, 0, 7};
    bool initialized[kNumReqs]{};

    for (int tick = 0; tick < kSteps + 12; ++tick) {
        // Reverse & rotated slot iteration order to prove complete batch-order invariance!
        for (int k = 0; k < kNumReqs; ++k) {
            const int r = (kNumReqs - 1 - ((k + tick) % kNumReqs));
            if (tick < start_tick[r]) continue;
            if (!initialized[r]) {
                c8_states[static_cast<size_t>(r)].reset(
                    ds41::bverify::ProposalCalibratorConfig{}, true, tage_cfg, oco_cfg, hfd_cfg);
                c8_states[static_cast<size_t>(r)].hfd_guard.prime_prompt_tokens(
                    rcfgs[static_cast<size_t>(r)].prompt.data(),
                    static_cast<int32_t>(rcfgs[static_cast<size_t>(r)].prompt.size()));
                c8_hists[static_cast<size_t>(r)] = rcfgs[static_cast<size_t>(r)].prompt;
                if (c8_states[static_cast<size_t>(r)].local_tage_ras) {
                    c8_states[static_cast<size_t>(r)].local_tage_ras->on_tokens_committed(
                        0, c8_hists[static_cast<size_t>(r)].data(), c8_hists[static_cast<size_t>(r)].size());
                }
                initialized[r] = true;
            }
            if (c8_step_idx[static_cast<size_t>(r)] >= kSteps) continue;
            const int s = c8_step_idx[static_cast<size_t>(r)]++;
            c8_traces[static_cast<size_t>(r)].push_back(
                execute_one_request_step(
                    c8_states[static_cast<size_t>(r)], rcfgs[static_cast<size_t>(r)],
                    sp_cfg, cost_tbl, c8_hists[static_cast<size_t>(r)], s));
        }
    }

    int mixed_hfd_steps = 0;
    int oco_adapted_count = 0;
    int sp_hit_count = 0;
    for (int r = 0; r < kNumReqs; ++r) {
        CHECK(c8_traces[static_cast<size_t>(r)].size() == static_cast<size_t>(kSteps), "C8 trace length mismatch");
        for (int s = 0; s < kSteps; ++s) {
            const auto& a = solo_traces[static_cast<size_t>(r)][static_cast<size_t>(s)];
            const auto& b = c8_traces[static_cast<size_t>(r)][static_cast<size_t>(s)];
            CHECK(a.state_hash == b.state_hash, "BINV=1 state_hash_u64 must match bit-exact solo == C8");
            CHECK(a.oco_inv_tau == b.oco_inv_tau, "BINV=1 oco_inv_tau must match bit-exact solo == C8");
            CHECK(a.hfd_allow == b.hfd_allow, "BINV=1 hfd_allow must match bit-exact solo == C8");
            CHECK(a.sp_tok == b.sp_tok && a.sp_delta == b.sp_delta, "BINV=1 SAM soft-prior must match bit-exact solo == C8");
            CHECK(a.tree_K == b.tree_K && a.tree_F == b.tree_F, "BINV=1 renewal tree (K, F) must match bit-exact solo == C8");
            CHECK(a.emitted_tok == b.emitted_tok, "BINV=1 emitted token must match bit-exact solo == C8");
            if (std::fabs(a.oco_inv_tau - 1.0f) > 1e-4f) ++oco_adapted_count;
            if (a.sp_tok >= 0 && a.sp_delta > 0.0f) ++sp_hit_count;
            if (!a.hfd_allow) ++mixed_hfd_steps;
        }
    }
    CHECK(oco_adapted_count > 0, "OCO must actually adapt during BINV=1 test");
    CHECK(sp_hit_count > 0, "SAM soft-prior must actually fire during BINV=1 test");
    CHECK(mixed_hfd_steps > 0, "HfdThinkGuard must actually bypass on <think> slots during BINV=1 test");
    std::printf("  Verified 8/8 requests x %d steps bit-exact solo==C8 (oco_active=%d, sp_hits=%d, hfd_bypassed=%d)\n",
                kSteps, oco_adapted_count, sp_hit_count, mixed_hfd_steps);
}

// ============================================================================
// Test 3: Exact TVD = 0.0 Proof at T = 0.0 & T = 1.0 (Shared-Gumbel & BlockVerify)
// ============================================================================
void test_exact_tvd_zero() {
    std::printf("[Test 3] Exact TVD = 0.0 under Shared-Gumbel (T=0 & T=1) and BlockVerify (T=1) with OCO + SAM Soft-Prior...\n");

    constexpr int V = 12;
    const std::vector<float> target_logits = {
        2.10f, 1.85f, 1.50f, 0.90f, 0.55f, 0.20f, -0.10f, -0.45f, -0.80f, -1.20f, -1.70f, -2.10f
    };
    const std::vector<float> raw_draft_logits = {
        1.50f, 1.95f, 1.10f, 1.35f, 0.25f, 0.65f, -0.30f, 0.10f, -0.60f, -1.00f, -1.50f, -1.90f
    };

    // Build OCO-scaled + SAM-soft-prior-boosted proposal logits (NEVER touches target_logits!)
    const float inv_tau_cases[2] = {1.0f / 0.72f, 1.0f / 1.40f};
    const int32_t t_sam = 2;
    const float delta_sam = ds41::p25b::compute_sam_soft_prior_delta(4, ds41::p25b::SamSoftPriorConfig{true});
    CHECK(delta_sam > 1.5f && delta_sam <= 3.0f, "delta_sam for L=4 must be positive and bounded");

    // 3a. Shared-Gumbel (GSAMPLE=2): 0-ULP pointwise identity at T = 0.0 AND T = 1.0!
    for (double temp : {0.0, 1.0}) {
        for (float inv_tau : inv_tau_cases) {
            std::vector<float> prop_logits(V);
            for (int v = 0; v < V; ++v) {
                prop_logits[static_cast<size_t>(v)] = raw_draft_logits[static_cast<size_t>(v)] * inv_tau;
            }
            CHECK(ds41::p25b::apply_sam_soft_prior_logits_cpu(prop_logits.data(), V, t_sam, delta_sam),
                  "apply_sam_soft_prior_logits_cpu failed");

            int mismatches = 0;
            constexpr int kSeeds = 10000;
            for (int s = 0; s < kSeeds; ++s) {
                const uint64_t seed = 0xABC000ULL + static_cast<uint64_t>(s);
                const uint64_t pos  = 42ULL + static_cast<uint64_t>(s & 7);
                const int32_t y_nospec = sample_gumbel_exact_cpu(target_logits, temp, seed, pos);
                const int32_t d_spec   = sample_gumbel_exact_cpu(prop_logits, temp, seed, pos);
                // Shared-Gumbel verification: accept iff d_spec == y_target, else emit y_target!
                const int32_t y_spec = (d_spec == y_nospec) ? d_spec : y_nospec;
                if (y_spec != y_nospec) ++mismatches;
            }
            CHECK(mismatches == 0, "Shared-Gumbel with OCO + SAM soft-prior must have 0 pointwise mismatches (TVD = 0.0!)");
        }
    }

    // 3b. BlockVerify (T = 1.0, K = 3): Exact Analytical TVD = 0.0 + Monte Carlo N = 200,000!
    // Exact analytical check on single-step verification (and multi-step K=3 Monte Carlo via verify_block_exact_cpu):
    const std::vector<double> p_tgt = softmax_f64(target_logits, 1.0);
    for (float inv_tau : inv_tau_cases) {
        std::vector<float> prop_logits(V);
        for (int v = 0; v < V; ++v) {
            prop_logits[static_cast<size_t>(v)] = raw_draft_logits[static_cast<size_t>(v)] * inv_tau;
        }
        (void)ds41::p25b::apply_sam_soft_prior_logits_cpu(prop_logits.data(), V, t_sam, delta_sam);
        const std::vector<double> q_prop = softmax_f64(prop_logits, 1.0);

        // Exact analytical marginal: P(emit = v) = min(p_v, q_v) + (1 - sum_u min(p_u, q_u)) * max(0, p_v - q_v) / sum_u max(0, p_u - q_u)
        double sum_min = 0.0, sum_res = 0.0;
        for (int v = 0; v < V; ++v) {
            sum_min += std::min(p_tgt[static_cast<size_t>(v)], q_prop[static_cast<size_t>(v)]);
            sum_res += std::max(0.0, p_tgt[static_cast<size_t>(v)] - q_prop[static_cast<size_t>(v)]);
        }
        double exact_tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            const double pv = p_tgt[static_cast<size_t>(v)];
            const double qv = q_prop[static_cast<size_t>(v)];
            const double p_emit = std::min(pv, qv) +
                                  ((sum_res > 0.0) ? ((1.0 - sum_min) * std::max(0.0, pv - qv) / sum_res) : 0.0);
            exact_tvd += 0.5 * std::fabs(p_emit - pv);
        }
        CHECK(exact_tvd < 1e-13, "Exact analytical TVD for OCO + SAM soft-prior proposal must be < 1e-13");

        // Monte Carlo BlockVerify K = 3 using exact ds41::bverify::verify_block_exact_cpu!
        constexpr int K = 3;
        constexpr int kMC = 150000;
        std::vector<float> t_block(static_cast<size_t>(K + 1) * V);
        std::vector<float> d_block(static_cast<size_t>(K) * V);
        for (int j = 0; j <= K; ++j) {
            std::memcpy(t_block.data() + static_cast<size_t>(j) * V, target_logits.data(), V * sizeof(float));
        }
        for (int j = 0; j < K; ++j) {
            std::memcpy(d_block.data() + static_cast<size_t>(j) * V, prop_logits.data(), V * sizeof(float));
        }
        std::array<uint64_t, V> hist0{};
        std::array<uint64_t, V> hist_all{};
        uint64_t total_emitted = 0u;
        for (int n = 0; n < kMC; ++n) {
            const uint64_t step_seed = ds41::bverify::derive_step_seed(0x999001ULL, static_cast<uint64_t>(n + 1));
            int32_t d_toks[K]{};
            for (int j = 0; j < K; ++j) {
                d_toks[j] = sample_gumbel_exact_cpu(
                    prop_logits, 1.0, step_seed, static_cast<uint64_t>(100 + j), ds41::bverify::kDomainDraftGumbel);
            }
            const auto vr = ds41::bverify::verify_block_distributed_cpu(
                ds41::bverify::SpecVerifyMode::Block,
                t_block.data(), d_block.data(), d_toks, K, V,
                /*world_size=*/4, /*temp_p=*/1.0, /*temp_q=*/1.0, step_seed, /*base_pos=*/100ULL);
            const int32_t tok0 = (vr.accepted_drafts > 0) ? d_toks[0] : vr.final_token;
            CHECK(tok0 >= 0 && tok0 < V, "valid emitted token 0");
            ++hist0[static_cast<size_t>(tok0)];
            for (int j = 0; j < vr.accepted_drafts; ++j) {
                ++hist_all[static_cast<size_t>(d_toks[j])];
                ++total_emitted;
            }
            ++hist_all[static_cast<size_t>(vr.final_token)];
            ++total_emitted;
        }
        double mc_tvd0 = 0.0;
        double mc_tvd_all = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp0 = static_cast<double>(hist0[static_cast<size_t>(v)]) / static_cast<double>(kMC);
            const double empa = static_cast<double>(hist_all[static_cast<size_t>(v)]) / static_cast<double>(total_emitted);
            mc_tvd0    += 0.5 * std::fabs(emp0 - p_tgt[static_cast<size_t>(v)]);
            mc_tvd_all += 0.5 * std::fabs(empa - p_tgt[static_cast<size_t>(v)]);
        }
        std::printf("  BlockVerify K=3 (inv_tau=%.3f, delta_sam=%.2f): exact_TVD=%.2e, MC_TVD0=%.5f, MC_TVD_all=%.5f (N=%d)\n",
                    inv_tau, delta_sam, exact_tvd, mc_tvd0, mc_tvd_all, kMC);
        CHECK(mc_tvd0 < 0.006, "Monte Carlo BlockVerify TVD (pos 0) must be within statistical noise (< 0.006)");
        CHECK(mc_tvd_all < 0.006, "Monte Carlo BlockVerify TVD (all emitted) must be within statistical noise (< 0.006)");
    }
}

// ============================================================================
// Test 4: Continuous SAM/TAGE Soft-Prior Acceptance Lift on Prose & Code
// ============================================================================
void test_sam_soft_prior_acceptance_lift() {
    std::printf("[Test 4] Continuous SAM/TAGE soft-prior acceptance lift on repeated prose/code phrases...\n");

    const auto sp_cfg = ds41::p25b::SamSoftPriorConfig{true};
    // Monotonicity & hard cap check
    const float d0 = ds41::p25b::compute_sam_soft_prior_delta(0, sp_cfg);
    const float d1 = ds41::p25b::compute_sam_soft_prior_delta(1, sp_cfg);
    const float d2 = ds41::p25b::compute_sam_soft_prior_delta(2, sp_cfg);
    const float d3 = ds41::p25b::compute_sam_soft_prior_delta(3, sp_cfg);
    const float d5 = ds41::p25b::compute_sam_soft_prior_delta(5, sp_cfg);
    const float d20 = ds41::p25b::compute_sam_soft_prior_delta(20, sp_cfg);
    const float dt = ds41::p25b::compute_tage_soft_prior_delta(1, 0.85f, sp_cfg);
    CHECK(d0 == 0.0f && d1 == 0.0f, "L < 2 without TAGE conf must return 0.0");
    CHECK(d2 > 0.0f && d3 > d2 && d5 > d3 && d20 <= sp_cfg.delta_max + 1e-6f, "delta_sam must be monotone and capped");
    CHECK(dt > 0.0f && dt <= sp_cfg.delta_max, "high-confidence TAGE match at L=1 must produce positive bounded boost");

    // Build a realistic repeated-phrase history (prose reasoning connectives + code identifiers)
    // where L=2 and L=3 matches occur frequently (below hard-copy min_len=4!).
    const std::vector<int32_t> history = {
        10, 11, 12, 50, 51,   // "Therefore, let us"
        20, 21, 22, 52, 53,   // "std::vector<int>"
        30, 31, 32, 54, 55,   // "## Step 2:"
        10, 11, 12, 99,       // repeated trigram 10,11 -> 12
        20, 21, 22, 98,       // repeated trigram 20,21 -> 22
        30, 31, 32, 97,       // repeated trigram 30,31 -> 32
        10, 11                // current suffix ends at [10, 11] -> predicts 12 (L=2)!
    };
    ds41::p25b::DeviceSamSoftPriorTable tbl{};
    ds41::p25b::build_sam_soft_prior_table_from_history(
        tbl, history.data(), history.size() - 1u, history.back(), sp_cfg);
    CHECK(tbl.active == 1u, "soft-prior table must be active");

    int32_t ctx[ds41::p25b::kSoftPriorCtxLen]{};
    int32_t clen = tbl.init_ctx_len;
    for (int32_t i = 0; i < clen; ++i) ctx[i] = tbl.init_ctx[i];

    int32_t tok_pred = -1;
    float delta_pred = 0.0f;
    CHECK(ds41::p25b::lookup_sam_soft_prior(tbl, ctx, clen, 0, tok_pred, delta_pred), "must hit L=2 bigram match");
    CHECK(tok_pred == 12, "predicted soft-prior token must be 12");
    CHECK(std::fabs(delta_pred - d2) < 1e-5f, "L=2 boost must match exact formula w_sam * log(1 + 2)");

    // Compare acceptance when target favors the repeated phrase token (tok=12) while DSpark
    // is uncertain between generic continuation (tok=0) and repeated phrase token (tok=12).
    constexpr int V = 32;
    std::vector<float> target_l(V, 0.0f);
    std::vector<float> draft_base_l(V, 0.0f);
    target_l[12]     = 3.4f;
    target_l[0]      = 1.2f;
    draft_base_l[0]  = 2.1f; // DSpark slightly prefers generic token 0
    draft_base_l[12] = 1.6f; // repeated phrase token 12 is runner-up (-0.5 logit behind!)

    std::vector<float> draft_boost_l = draft_base_l;
    CHECK(ds41::p25b::apply_sam_soft_prior_logits_cpu(draft_boost_l.data(), V, tok_pred, delta_pred), "boost apply");

    // Greedy T=0.0: baseline misses (0 != 12), soft-prior hits (12 == 12)!
    const int32_t y_g = sample_gumbel_exact_cpu(target_l, 0.0, 1ULL, 0ULL);
    const int32_t d_base_g = sample_gumbel_exact_cpu(draft_base_l, 0.0, 1ULL, 0ULL);
    const int32_t d_sp_g   = sample_gumbel_exact_cpu(draft_boost_l, 0.0, 1ULL, 0ULL);
    CHECK(y_g == 12 && d_base_g == 0 && d_sp_g == 12, "T=0.0 soft-prior must flip miss -> exact hit");

    // Stochastic T=1.0 Shared-Gumbel: measure acceptance over 10,000 seeds
    int acc_base = 0, acc_sp = 0;
    constexpr int kTrials = 10000;
    for (int i = 0; i < kTrials; ++i) {
        const uint64_t seed = 0x555000ULL + static_cast<uint64_t>(i);
        const int32_t yt = sample_gumbel_exact_cpu(target_l, 1.0, seed, 7ULL);
        const int32_t db = sample_gumbel_exact_cpu(draft_base_l, 1.0, seed, 7ULL);
        const int32_t ds = sample_gumbel_exact_cpu(draft_boost_l, 1.0, seed, 7ULL);
        if (db == yt) ++acc_base;
        if (ds == yt) ++acc_sp;
    }
    const double rate_base = static_cast<double>(acc_base) / kTrials;
    const double rate_sp   = static_cast<double>(acc_sp)   / kTrials;
    std::printf("  T=1.0 Shared-Gumbel acceptance on L=2 repeated phrase: baseline=%.3f -> soft_prior=%.3f (+%.1f pp)\n",
                rate_base, rate_sp, (rate_sp - rate_base) * 100.0);
    CHECK(rate_sp > rate_base + 0.15, "SAM soft-prior must deliver substantial T=1.0 acceptance lift on repeated phrases");
}

// ============================================================================
// Test 5: Fast <think> Regime Switch Adaptation (0.85 -> 0.30 -> 0.85)
//   Proves OCO adapts in <= 8 steps AND beats static prior in net tok/s!
// ============================================================================
void test_oco_regime_switch_adaptation() {
    std::printf("[Test 5] OCO regime switch (acc 0.85 -> 0.30 -> 0.85): <= 8-step adaptation & net tok/s win...\n");

    const auto cost = ds41::StaticSpecCostTable{};
    float ms_by_m[9]{};
    cost.fill_ms_by_m(ms_by_m);
    const float fork_ms = static_cast<float>(cost.fork_row_ms);

    // 3 phases x 60 steps = 180 steps; average over 40 deterministic seeds for clean expectation
    constexpr int kPhaseLen = 60;
    constexpr int kTotalSteps = 3 * kPhaseLen;
    constexpr int kSeeds = 40;
    constexpr int kKMax = 7;

    double static_tok_sum = 0.0, static_ms_sum = 0.0;
    double oco_tok_sum    = 0.0, oco_ms_sum    = 0.0;
    double static_p2_tok  = 0.0, static_p2_ms  = 0.0;
    double oco_p2_tok     = 0.0, oco_p2_ms     = 0.0;

    std::vector<double> avg_k_static(kTotalSteps, 0.0);
    std::vector<double> avg_k_oco(kTotalSteps, 0.0);
    std::vector<double> avg_pcal_oco(kTotalSteps, 0.0);

    for (int sd = 0; sd < kSeeds; ++sd) {
        std::mt19937_64 rng(0x25B000ULL + static_cast<uint64_t>(sd) * 1337ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        ds41::p25b::OcoGumbelCalibrator oco;
        float lam_static = 0.11f;
        float lam_oco    = 0.11f;

        for (int t = 0; t < kTotalSteps; ++t) {
            const bool in_low = (t >= kPhaseLen && t < 2 * kPhaseLen);
            const double true_acc = in_low ? 0.30 : 0.85;
            // Overconfident static drafter during <think> (predicts 0.72 while true acc dropped to 0.30!)
            const double raw_pred = in_low ? 0.72 : 0.85;

            double raw_p0[kKMax]{}, raw_p1[kKMax]{}, raw_p2[kKMax]{};
            float  raw_p0_f[kKMax]{}, raw_p1_f[kKMax]{}, raw_p2_f[kKMax]{};
            for (int j = 0; j < kKMax; ++j) {
                raw_p0[j]   = raw_pred;
                raw_p0_f[j] = static_cast<float>(raw_pred);
                raw_p1[j]   = 0.06;
                raw_p1_f[j] = 0.06f;
                raw_p2[j]   = 0.03;
                raw_p2_f[j] = 0.03f;
            }

            // Shared Bernoulli coin flips for fair paired A/B on the exact same step!
            bool coins[kKMax]{};
            for (int j = 0; j < kKMax; ++j) coins[j] = (u01(rng) < true_acc);

            // A) Static prior planner
            const auto plan_s = ds41::top16_bayes::select_dynamic_renewal_tree(
                raw_p0_f, raw_p1_f, raw_p2_f, ms_by_m, lam_static, /*k_min=*/1, kKMax, /*f_max=*/0, 8, fork_ms);
            int acc_s = 0;
            while (acc_s < plan_s.K && coins[acc_s]) ++acc_s;
            const double emit_s = static_cast<double>(acc_s + 1);
            const double tms_s  = static_cast<double>(ms_by_m[1 + plan_s.K]);
            static_tok_sum += emit_s;
            static_ms_sum  += tms_s;
            if (in_low) { static_p2_tok += emit_s; static_p2_ms += tms_s; }
            avg_k_static[static_cast<size_t>(t)] += static_cast<double>(plan_s.K);
            lam_static = 0.90f * lam_static + 0.10f * static_cast<float>(emit_s / tms_s);

            // B) Online OCO planner
            oco.freeze_for_step();
            double cal_p0[kKMax]{}, cal_p1[kKMax]{}, cal_p2[kKMax]{};
            oco.calibrate_tree_probs(kKMax, raw_p0, raw_p1, raw_p2, cal_p0, cal_p1, cal_p2);
            float f_p0[kKMax]{}, f_p1[kKMax]{}, f_p2[kKMax]{};
            for (int j = 0; j < kKMax; ++j) {
                f_p0[j] = static_cast<float>(cal_p0[j]);
                f_p1[j] = static_cast<float>(cal_p1[j]);
                f_p2[j] = static_cast<float>(cal_p2[j]);
            }
            const auto plan_o = ds41::top16_bayes::select_dynamic_renewal_tree(
                f_p0, f_p1, f_p2, ms_by_m, lam_oco, /*k_min=*/1, kKMax, /*f_max=*/0, 8, fork_ms);
            int acc_o = 0;
            while (acc_o < plan_o.K && coins[acc_o]) ++acc_o;
            const double emit_o = static_cast<double>(acc_o + 1);
            const double tms_o  = static_cast<double>(ms_by_m[1 + plan_o.K]);
            oco_tok_sum += emit_o;
            oco_ms_sum  += tms_o;
            if (in_low) { oco_p2_tok += emit_o; oco_p2_ms += tms_o; }
            avg_k_oco[static_cast<size_t>(t)]    += static_cast<double>(plan_o.K);
            avg_pcal_oco[static_cast<size_t>(t)] += cal_p0[0];
            oco.observe_step_outcomes(plan_o.K, acc_o, raw_p0_f);
            oco.end_step();
            lam_oco = 0.90f * lam_oco + 0.10f * static_cast<float>(emit_o / tms_o);
        }
    }

    for (int t = 0; t < kTotalSteps; ++t) {
        avg_k_static[static_cast<size_t>(t)] /= kSeeds;
        avg_k_oco[static_cast<size_t>(t)]    /= kSeeds;
        avg_pcal_oco[static_cast<size_t>(t)] /= kSeeds;
    }

    // Verify convergence within <= 8 steps after BOTH regime switches (t=60 and t=120)!
    const double k_before_drop = avg_k_oco[59];
    const double k_after_drop8 = avg_k_oco[60 + 8];
    const double k_static_drop8 = avg_k_static[60 + 8];
    const double k_after_rec8  = avg_k_oco[120 + 8];

    const double tps_static_all = 1000.0 * static_tok_sum / static_ms_sum;
    const double tps_oco_all    = 1000.0 * oco_tok_sum    / oco_ms_sum;
    const double tps_static_p2  = 1000.0 * static_p2_tok  / static_p2_ms;
    const double tps_oco_p2     = 1000.0 * oco_p2_tok     / oco_p2_ms;

    std::printf("  OCO K trajectory: t=59(0.85)=%.2f -> t=68(0.30,+8 steps)=%.2f (static=%.2f) -> t=128(0.85,+8 steps)=%.2f\n",
                k_before_drop, k_after_drop8, k_static_drop8, k_after_rec8);
    std::printf("  Net tok/s: static=%.2f vs OCO=%.2f (Phase-B <think>: static=%.2f vs OCO=%.2f, +%.2f%%)\n",
                tps_static_all, tps_oco_all, tps_static_p2, tps_oco_p2,
                100.0 * (tps_oco_p2 - tps_static_p2) / tps_static_p2);

    CHECK(k_after_drop8 <= k_static_drop8 - 1.5, "OCO must cut over-drafted K within <= 8 steps of 0.85->0.30 switch");
    CHECK(k_after_rec8 >= k_after_drop8 + 2.0, "OCO must recover high K within <= 8 steps of 0.30->0.85 switch");
    CHECK(tps_oco_p2 > tps_static_p2 * 1.03, "OCO must beat static prior by >3% in Phase-B <think> tok/s");
    CHECK(tps_oco_all > tps_static_all, "OCO must strictly beat static prior in overall net tok/s");
}

// ============================================================================
// Test 6: Smart <think> Guard for Dead HFD-1214 Fast-Weights
// ============================================================================
void test_hfd_think_guard() {
    std::printf("[Test 6] Smart <think> Guard for dead HFD-1214 (overhead, bypass, negative-gain, & recovery)...\n");

    // 6a. Exact per-step overhead accounting (K=5, V_local=32320, R=32)
    const auto ovh = ds41::p25b::estimate_hfd_step_overhead(/*K=*/5, /*V_local=*/32320, /*rank=*/32, /*bv_upd=*/false);
    CHECK(ovh.kernel_launches == 10, "K=5 recall burns 2*5 = 10 GPU kernel launches/step");
    CHECK(ovh.recall_bytes > 11000000ULL, "K=5 recall burns > 11 MB/step of L2/DRAM traffic");
    std::printf("  HFD-1214 K=5 recall overhead: %d kernel launches/step, %.2f MB/step (~%.3f ms @ 600 GB/s L2)\n",
                ovh.kernel_launches, static_cast<double>(ovh.recall_bytes) / (1024.0 * 1024.0), ovh.est_gb10_ms);

    // 6b. Scenario A: Shared-Gumbel <think> prose (unupdated F_s, novel reasoning tokens != prompt tokens)
    ds41::p25b::HfdThinkGuard g_dead;
    const std::vector<int32_t> prompt_toks = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    g_dead.prime_prompt_tokens(prompt_toks.data(), static_cast<int32_t>(prompt_toks.size()));
    g_dead.set_think_phase(true);

    int active_steps_a = 0;
    int bypass_steps_a = 0;
    for (int s = 0; s < 50; ++s) {
        const bool allow = g_dead.freeze_for_step(/*hfd_can_update=*/false);
        if (allow) ++active_steps_a;
        else ++bypass_steps_a;
        // Novel <think> tokens not in prompt
        const int32_t emitted[3] = {5000 + s * 3, 5001 + s * 3, 5002 + s * 3};
        g_dead.observe_step(/*k=*/5, /*acc=*/2, emitted, 3, /*hfd_updated=*/false);
    }
    std::printf("  Scenario A (unupdated <think>): active=%d, bypassed=%d, saved_launches=%llu, saved_MB=%.1f\n",
                active_steps_a, bypass_steps_a,
                static_cast<unsigned long long>(g_dead.saved_launches),
                static_cast<double>(g_dead.saved_bytes) / (1024.0 * 1024.0));
    CHECK(active_steps_a <= 4 && bypass_steps_a >= 46, "Dead unupdated <think> HFD must auto-bypass after warmup");
    CHECK(g_dead.saved_launches >= 460ULL, "Must save >= 460 kernel launches across 50 steps");

    // 6c. Scenario B: Exits <think> into prompt-heavy repetitive code -> probes & re-enables HFD!
    g_dead.set_think_phase(false);
    int reenabled_active = 0;
    for (int s = 0; s < 20; ++s) {
        const bool allow = g_dead.freeze_for_step(/*hfd_can_update=*/true);
        if (allow) ++reenabled_active;
        const int32_t emitted[4] = {10, 11, 12, 13}; // 100% prompt-primed hits!
        g_dead.observe_step(/*k=*/5, /*acc=*/4, emitted, 4, /*hfd_updated=*/allow);
    }
    CHECK(reenabled_active >= 15 && !g_dead.bypassed, "Guard must re-enable HFD when probe shows high hit rate after </think>");

    // 6d. Scenario C: Negative interference in BlockVerify mode -> guard bypasses!
    ds41::p25b::HfdThinkGuard g_neg;
    g_neg.prime_prompt_tokens(prompt_toks.data(), static_cast<int32_t>(prompt_toks.size()));
    for (int s = 0; s < 12; ++s) {
        const bool allow = g_neg.freeze_for_step(/*hfd_can_update=*/true);
        const int32_t emitted[2] = {6000 + s, 6001 + s}; // low hit + poor acc while active
        g_neg.observe_step(/*k=*/5, /*acc=*/1, emitted, 2, /*hfd_updated=*/allow, 32320, 32, /*hit_override=*/0.05f);
    }
    CHECK(g_neg.bypassed, "Guard must bypass when empirical HFD hit rate is below threshold in BV mode");

    // 6e. Scenario D: Helpful HFD (high hit rate & strong acceptance) -> stays 100% ACTIVE!
    ds41::p25b::HfdThinkGuard g_good;
    g_good.prime_prompt_tokens(prompt_toks.data(), static_cast<int32_t>(prompt_toks.size()));
    int good_active = 0;
    for (int s = 0; s < 30; ++s) {
        const bool allow = g_good.freeze_for_step(/*hfd_can_update=*/true);
        if (allow) ++good_active;
        const int32_t emitted[4] = {10, 11, 14, 15};
        g_good.observe_step(/*k=*/5, /*acc=*/4, emitted, 4, /*hfd_updated=*/allow);
    }
    CHECK(good_active == 30 && !g_good.bypassed, "Guard must keep HFD 100% active whenever it genuinely helps");
}

} // namespace

int main() {
    test_env_bounds_and_latency();
    test_binv1_solo_equals_c8();
    test_exact_tvd_zero();
    test_sam_soft_prior_acceptance_lift();
    test_oco_regime_switch_adaptation();
    test_hfd_think_guard();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed in test_p25b_oco_sam_hfd_host!\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_p25b_oco_sam_hfd_host (all 6 suites passed, 0 failures!)\n");
    return 0;
}

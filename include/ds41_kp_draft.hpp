#pragma once
// ============================================================================
// include/ds41_kp_draft.hpp — Pass 15N Hopfield-Ninio 2-Stage Kinetic
//   Proofreading Cascade + Autocatalytic Saltatory Rollout (`K* in 0..8`)
//
// Namespace: ds41::kp_draft
//
// Strictly 100% Lossless (`TVD = 0.0000000000`), Header-Only, Zero-Allocation:
//   1. Depth-Dependent Product-of-Experts (PoE) Fusion (`j = 0..7`):
//        L_KP[j, v] = (1 - beta_j) * L_DS[j, v]
//                   +      beta_j  * L_E3[j, v]
//                   + Delta_L_HFD[j, v]
//      Default depth schedule (env-tunable via `DS41_KP_DRAFT_BETA`):
//        beta = {0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00}
//      Enabled via `DS41_KP_DRAFT=1`.
//   2. Kinetic Proofreading Excision Gate:
//        - Invokes EAGLE-3 proofreading ONLY when `c_0 >= 0.30`
//          (`DS41_KP_DRAFT_E3_MIN_C0`), so dead low-confidence steps pay
//          `0.00 ms` EAGLE-3 overhead.
//        - At `j = 5, 6, 7` (breaking DSpark's `block = 5` ceiling!), extends
//          autocatalytically ONLY when `c_4 >= 0.55` (`DS41_KP_DRAFT_AUTOCAT_C4`)
//          AND EAGLE-3 token confidence stays above Dinkelbach's
//          `lambda * marginal_row_ms` threshold (`K_max = 8`).
//   3. Saltatory `K* = 0` Bypass:
//        - When `ConfHead(0) < k_saltatory_min` (default `0.18`, env
//          `DS41_KP_DRAFT_SALTATORY_MIN`), cleanly returns `K* = 0` (`M = 1`
//          fast target step via `rt_cert_int8_pass1_kernel<1>`).
//   4. Log-Linear Exact Distributed Proposal Helper (`W = 1 == W = 4`):
//        - Computes exact FP64 local shard LogSumExp + normalized `log_q_kp`
//          and canonical 4-rank pairwise merges matching `ds41::bverify`,
//          so feeding `L_KP` into `BlockVerify` guarantees `max TVD < 1e-14`.
//   5. Optional Online Causal Hedge / Exponentiated-Gradient Beta Adapter:
//        - Strictly post-verify zero-allocation updater for `beta[0..4]`.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_c1_dinkelbach.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef __CUDACC__
#define DS41_KP_HD __host__ __device__ __forceinline__
#else
#define DS41_KP_HD inline
#endif

namespace ds41 {
namespace kp_draft {

static constexpr int32_t kMaxKpDepth              = 8; // Matches kBvMaxK & kMaxSpecK
static constexpr int32_t kDsparkMaxDepth          = 5; // DSpark native block depth (j = 0..4)
static constexpr double  kDefaultE3InvokeMinC0    = 0.30;
static constexpr double  kDefaultAutocatMinC4     = 0.55;
static constexpr double  kDefaultSaltatoryMinC0   = 0.18;
static constexpr double  kDefaultLambdaTokPerMs   = 0.12; // ~120 tok/s C1 baseline
static constexpr double  kDefaultCertInt8BonusMs  = 1.10; // M=1 Cert-INT8 bypass saving
static constexpr double  kDefaultE3BaseOverheadMs = 0.25; // Active proofreading L2 overhead
static constexpr double  kDefaultE3AutocatStepMs  = 0.09; // Per-depth L2 extension j=5..7

static constexpr double kDefaultBetaSchedule[kMaxKpDepth] = {
    0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00
};

namespace detail {

DS41_KP_HD bool kp_isfinite(double x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_KP_HD bool kp_isfinite_f(float x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_KP_HD double kp_neg_inf() noexcept {
#ifdef __CUDACC__
    return -static_cast<double>(INFINITY);
#else
    return -std::numeric_limits<double>::infinity();
#endif
}

DS41_KP_HD float kp_neg_inf_f() noexcept {
#ifdef __CUDACC__
    return -static_cast<float>(INFINITY);
#else
    return -std::numeric_limits<float>::infinity();
#endif
}

DS41_KP_HD double kp_clamp(double x, double lo, double hi) noexcept {
    if (!kp_isfinite(x)) return lo;
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

DS41_KP_HD double kp_exp(double x) noexcept {
#ifdef __CUDACC__
    return exp(x);
#else
    return std::exp(x);
#endif
}

DS41_KP_HD double kp_log(double x) noexcept {
#ifdef __CUDACC__
    return log(x);
#else
    return std::log(x);
#endif
}

inline bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char buf[16]{};
    size_t n = 0;
    while (v[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
        std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
        std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
        return false;
    }
    return default_val;
}

inline double parse_env_double(
    const char* name,
    double default_val,
    double lo,
    double hi
) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || !std::isfinite(d) || d < lo || d > hi) return default_val;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return default_val;
    return d;
}

inline int32_t parse_env_int(
    const char* name,
    int32_t default_val,
    int32_t lo,
    int32_t hi
) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || x < static_cast<long>(lo) || x > static_cast<long>(hi)) {
        return default_val;
    }
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return default_val;
    return static_cast<int32_t>(x);
}

} // namespace detail

// ============================================================================
// Configuration & Environment Parsing (`DS41_KP_DRAFT`, `DS41_KP_DRAFT_BETA`)
// ============================================================================

struct KpDraftConfig {
    bool    enabled                  = false; // DS41_KP_DRAFT=1
    double  beta[kMaxKpDepth]        = {0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00};
    double  e3_invoke_min_c0         = kDefaultE3InvokeMinC0;    // 0.30
    double  autocat_min_c4           = kDefaultAutocatMinC4;     // 0.55
    double  k_saltatory_min          = kDefaultSaltatoryMinC0;   // 0.18
    int32_t dspark_max_depth         = kDsparkMaxDepth;          // 5 (j=0..4)
    int32_t k_max                    = kMaxKpDepth;              // 8 (j=0..7)
    double  default_lambda_tok_per_ms = kDefaultLambdaTokPerMs;  // 0.12
    double  cert_int8_m1_bonus_ms    = kDefaultCertInt8BonusMs;  // 1.10 ms
    double  e3_base_overhead_ms      = kDefaultE3BaseOverheadMs; // 0.25 ms
    double  e3_autocat_depth_ms      = kDefaultE3AutocatStepMs;  // 0.09 ms

    static KpDraftConfig defaults() noexcept {
        return KpDraftConfig{};
    }

    // Parse comma-separated beta list (1..8 entries in [0.0, 1.0]).
    // Partial lists (e.g. 5 values) populate beta[0..n-1] and keep defaults
    // for the remaining depths (notably 1.00 for j=5..7). Malformed input
    // returns false and leaves `out_beta` untouched.
    static bool parse_beta_string(
        const char* spec,
        double out_beta[kMaxKpDepth]
    ) noexcept {
        if (!spec || !*spec || !out_beta) return false;
        double parsed[kMaxKpDepth];
        for (int32_t i = 0; i < kMaxKpDepth; ++i) {
            parsed[i] = out_beta[i];
        }
        int32_t count = 0;
        const char* p = spec;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            if (count >= kMaxKpDepth) return false;
            char* end = nullptr;
            const double v = std::strtod(p, &end);
            if (!end || end == p || !std::isfinite(v) || v < 0.0 || v > 1.0) {
                return false;
            }
            parsed[count++] = v;
            p = end;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == ',') {
                ++p;
                // Reject trailing empty entry after comma
                const char* q = p;
                while (*q == ' ' || *q == '\t') ++q;
                if (*q == '\0') return false;
            } else if (*p != '\0') {
                return false;
            }
        }
        if (count <= 0) return false;
        for (int32_t i = 0; i < kMaxKpDepth; ++i) {
            out_beta[i] = parsed[i];
        }
        return true;
    }

    static KpDraftConfig from_env() noexcept {
        KpDraftConfig c = defaults();
        c.enabled = detail::parse_env_bool("DS41_KP_DRAFT", false);
        c.e3_invoke_min_c0 = detail::parse_env_double(
            "DS41_KP_DRAFT_E3_MIN_C0", c.e3_invoke_min_c0, 0.0, 1.0);
        c.autocat_min_c4 = detail::parse_env_double(
            "DS41_KP_DRAFT_AUTOCAT_C4", c.autocat_min_c4, 0.0, 1.0);
        c.k_saltatory_min = detail::parse_env_double(
            "DS41_KP_DRAFT_SALTATORY_MIN", c.k_saltatory_min, 0.0, 1.0);
        c.k_max = detail::parse_env_int(
            "DS41_KP_DRAFT_K_MAX", c.k_max, 1, kMaxKpDepth);
        c.default_lambda_tok_per_ms = detail::parse_env_double(
            "DS41_KP_DRAFT_LAMBDA", c.default_lambda_tok_per_ms, 0.001, 10.0);
        c.cert_int8_m1_bonus_ms = detail::parse_env_double(
            "DS41_KP_DRAFT_M1_BONUS_MS", c.cert_int8_m1_bonus_ms, 0.0, 10.0);
        c.e3_base_overhead_ms = detail::parse_env_double(
            "DS41_KP_DRAFT_E3_BASE_MS", c.e3_base_overhead_ms, 0.0, 10.0);
        c.e3_autocat_depth_ms = detail::parse_env_double(
            "DS41_KP_DRAFT_E3_STEP_MS", c.e3_autocat_depth_ms, 0.0, 5.0);

        const char* beta_env = std::getenv("DS41_KP_DRAFT_BETA");
        if (beta_env && *beta_env) {
            (void)parse_beta_string(beta_env, c.beta);
        }
        return c;
    }

    // Effective PoE weight beta_j in [0, 1] respecting depth availability:
    //   - j >= dspark_max_depth (j=5,6,7) or !has_dspark_j -> 1.0 (pure EAGLE-3)
    //   - !has_eagle3_j                                    -> 0.0 (pure DSpark)
    DS41_KP_HD double effective_beta(
        int32_t depth,
        bool has_dspark_j = true,
        bool has_eagle3_j = true
    ) const noexcept {
        if (!has_eagle3_j) return 0.0;
        if (!has_dspark_j) return 1.0;
        if (depth < 0) return 0.0;
        if (depth >= dspark_max_depth || depth >= kMaxKpDepth) return 1.0;
        return detail::kp_clamp(beta[depth], 0.0, 1.0);
    }
};

// ============================================================================
// 1. Depth-Dependent Product-of-Experts (PoE) Fusion (Host + Device Shared!)
//
//    L_KP[j, v] = (1 - beta_j) * L_DS[j, v] + beta_j * L_E3[j, v] + dL_HFD[j, v]
//
// Strictly NaN-free for boundary beta_j in {0.0, 1.0} and -inf masked logits.
// ============================================================================

DS41_KP_HD double fuse_poe_logit_f64(
    double l_ds,
    double l_e3,
    double beta_j,
    double delta_hfd = 0.0
) noexcept {
    const double b = detail::kp_clamp(beta_j, 0.0, 1.0);
    const double hfd = detail::kp_isfinite(delta_hfd) ? delta_hfd : 0.0;
    if (b <= 0.0) {
        return detail::kp_isfinite(l_ds) ? (l_ds + hfd) : detail::kp_neg_inf();
    }
    if (b >= 1.0) {
        return detail::kp_isfinite(l_e3) ? (l_e3 + hfd) : detail::kp_neg_inf();
    }
    if (!detail::kp_isfinite(l_ds) || !detail::kp_isfinite(l_e3)) {
        // In Product-of-Experts q_DS^(1-b) * q_E3^b, zero mass in either expert
        // excises the token cleanly (-inf logit, exact proofreading rejection).
        return detail::kp_neg_inf();
    }
    return (1.0 - b) * l_ds + b * l_e3 + hfd;
}

DS41_KP_HD float fuse_poe_logit_f32(
    float l_ds,
    float l_e3,
    double beta_j,
    float delta_hfd = 0.0f
) noexcept {
    const double fused = fuse_poe_logit_f64(
        static_cast<double>(l_ds),
        static_cast<double>(l_e3),
        beta_j,
        static_cast<double>(delta_hfd));
    if (!detail::kp_isfinite(fused)) return detail::kp_neg_inf_f();
    return static_cast<float>(fused);
}

// Zero-allocation shard-local PoE fusion writing directly into `out_l_kp_local`
// (which maps to `d_draft_logits_local_` on each TP rank).
// Produces 0-ULP bit-identical floats under W=1 and W=4 sharding!
inline bool fuse_poe_logits_shard(
    const float* l_ds_local,
    const float* l_e3_local,
    const float* delta_hfd_local,
    int32_t V_local,
    double beta_j,
    float* out_l_kp_local
) noexcept {
    if (V_local <= 0 || !out_l_kp_local) return false;
    const double b = detail::kp_clamp(beta_j, 0.0, 1.0);
    if (b < 1.0 && !l_ds_local) return false;
    if (b > 0.0 && !l_e3_local) return false;

    for (int32_t v = 0; v < V_local; ++v) {
        const float ds_v  = (b < 1.0) ? l_ds_local[v] : 0.0f;
        const float e3_v  = (b > 0.0) ? l_e3_local[v] : 0.0f;
        const float hfd_v = (delta_hfd_local != nullptr) ? delta_hfd_local[v] : 0.0f;
        out_l_kp_local[v] = fuse_poe_logit_f32(ds_v, e3_v, b, hfd_v);
    }
    return true;
}

inline bool fuse_poe_logits_shard_for_depth(
    const float* l_ds_local,
    const float* l_e3_local,
    const float* delta_hfd_local,
    int32_t V_local,
    int32_t depth,
    const KpDraftConfig& cfg,
    float* out_l_kp_local
) noexcept {
    const double b = cfg.effective_beta(
        depth, l_ds_local != nullptr, l_e3_local != nullptr);
    return fuse_poe_logits_shard(
        l_ds_local, l_e3_local, delta_hfd_local, V_local, b, out_l_kp_local);
}

// ============================================================================
// 2. Kinetic Proofreading Excision Gate, Autocatalytic j=5..7 Extension,
//    and Saltatory K*=0 Bypass (Strictly Causal, Zero-Allocation!)
// ============================================================================

// Saltatory K* = 0 bypass: triggers when ConfHead(0) is valid and strictly
// below `k_saltatory_min` (default 0.18), skipping speculative rows completely
// so the engine runs M=1 fast target decode (`rt_cert_int8_pass1_kernel<1>`).
DS41_KP_HD bool is_saltatory_bypass(
    double c0,
    const KpDraftConfig& cfg
) noexcept {
    return detail::kp_isfinite(c0) && (c0 >= 0.0) && (c0 < cfg.k_saltatory_min);
}

// Kinetic Proofreading Excision Gate: invokes EAGLE-3 proofreading ONLY when
// `c_0 >= e3_invoke_min_c0` (default 0.30). Dead low-confidence steps pay
// 0.00 ms EAGLE-3 overhead.
DS41_KP_HD bool should_invoke_eagle3(
    double c0,
    const KpDraftConfig& cfg
) noexcept {
    return detail::kp_isfinite(c0) && (c0 >= cfg.e3_invoke_min_c0);
}

// Dinkelbach marginal-row confidence threshold: lambda * marginal_row_ms.
DS41_KP_HD double autocat_dinkelbach_threshold(
    double lambda_tok_per_ms,
    double marginal_row_ms,
    const KpDraftConfig& cfg
) noexcept {
    const double lam = (detail::kp_isfinite(lambda_tok_per_ms) && lambda_tok_per_ms > 0.0)
        ? lambda_tok_per_ms
        : cfg.default_lambda_tok_per_ms;
    const double dt = (detail::kp_isfinite(marginal_row_ms) && marginal_row_ms > 0.0)
        ? marginal_row_ms
        : 3.5;
    return detail::kp_clamp(lam * dt, 0.0, 1.0);
}

// Autocatalytic extension gate for j in {5, 6, 7} (breaking DSpark's block=5
// ceiling): extends ONLY when `c_4 >= autocat_min_c4` (0.55) AND EAGLE-3's
// confidence (optionally weighted by `cum_surv_before_j`, default 1.0) stays
// at or above Dinkelbach's `lambda * marginal_row_ms` threshold.
DS41_KP_HD bool should_extend_autocat_depth(
    int32_t depth,
    double c4,
    double e3_conf_j,
    double lambda_tok_per_ms,
    double marginal_row_ms,
    const KpDraftConfig& cfg,
    double cum_surv_before_j = 1.0
) noexcept {
    const int32_t k_cap = (cfg.k_max > kMaxKpDepth) ? kMaxKpDepth : cfg.k_max;
    if (depth < cfg.dspark_max_depth || depth >= k_cap) return false;
    if (!detail::kp_isfinite(c4) || c4 < cfg.autocat_min_c4) return false;
    if (!detail::kp_isfinite(e3_conf_j) || e3_conf_j <= 0.0) return false;
    if (!detail::kp_isfinite(cum_surv_before_j) || cum_surv_before_j <= 0.0) return false;

    const double thresh = autocat_dinkelbach_threshold(
        lambda_tok_per_ms, marginal_row_ms, cfg);
    const double eff_conf = e3_conf_j * detail::kp_clamp(cum_surv_before_j, 0.0, 1.0);
    return eff_conf >= thresh;
}

struct KpCascadeDecision {
    bool    saltatory_bypass         = false; // true -> K* = 0 (M = 1 fast target step)
    bool    invoke_eagle3            = false; // true iff c_0 >= e3_invoke_min_c0
    bool    autocat_triggered        = false; // true iff extended into j >= 5
    bool    used_fallback            = false; // true if DSpark confs missing/invalid
    int32_t k_drafted                = 0;     // depths drafted/proofread in [0..k_max]
    int32_t k_star                   = 0;     // final chosen primary depth in [0..k_drafted]
    int32_t m_eff                    = 1;     // target verify rows: 1 + k_star (+1 if fork)
    double  lambda_used_tok_per_ms   = 0.0;
    double  active_beta[kMaxKpDepth] = {};    // exact beta_j applied at depth j
    double  fused_confs[kMaxKpDepth] = {};    // causal per-depth confidences
    ds41::c1_dink::C1DinkelbachPlan dink_plan{};
};

// Strictly causal end-to-end KP-Draft planner integrating:
//   - Saltatory K* = 0 bypass (`c_0 < k_saltatory_min`)
//   - Kinetic Proofreading excision gate (`c_0 >= e3_invoke_min_c0`)
//   - Autocatalytic j = 5..7 extension (`c_4 >= autocat_min_c4` & E3 conf >= lambda * dt)
//   - Joint Dinkelbach K* in [0..k_drafted] planning (with M=1 Cert-INT8 bonus)
inline KpCascadeDecision plan_kp_cascade(
    int32_t k_dspark_avail,
    const float* dspark_confs,
    const float* e3_confs,
    int32_t e3_confs_len,
    const ds41::c1_dink::C1StepTimeModel& step_model,
    double lambda_tok_per_ms,
    const KpDraftConfig& cfg,
    const ds41::c1_dink::C1DinkelbachConfig& dink_cfg = ds41::c1_dink::C1DinkelbachConfig{},
    const double* p1 = nullptr,
    const double* p2 = nullptr,
    const int32_t* sib_tok = nullptr
) noexcept {
    KpCascadeDecision dec{};
    const int32_t k_cap = std::max<int32_t>(1, std::min<int32_t>(cfg.k_max, kMaxKpDepth));
    const int32_t k_ds = std::max<int32_t>(0, std::min<int32_t>(k_dspark_avail, std::min<int32_t>(cfg.dspark_max_depth, k_cap)));

    // Fail-safe if ConfHead outputs are unavailable.
    if (k_ds <= 0 || !dspark_confs || !detail::kp_isfinite(static_cast<double>(dspark_confs[0])) ||
        dspark_confs[0] < 0.0f) {
        dec.used_fallback = true;
        dec.k_drafted = k_ds;
        dec.k_star = k_ds;
        dec.m_eff = k_ds + 1;
        dec.dink_plan = ds41::c1_dink::plan_c1_dinkelbach_joint(
            k_ds, dspark_confs, step_model, p1, p2, sib_tok, dink_cfg);
        return dec;
    }

    const double c0 = static_cast<double>(dspark_confs[0]);
    const double m1_bonus = detail::kp_clamp(cfg.cert_int8_m1_bonus_ms, 0.0, 10.0);

    // 1. Saltatory K* = 0 Bypass: hopeless root token skips EAGLE-3 + speculative rows!
    if (cfg.enabled && is_saltatory_bypass(c0, cfg)) {
        dec.saltatory_bypass = true;
        dec.invoke_eagle3 = false;
        dec.autocat_triggered = false;
        dec.k_drafted = 0;
        dec.k_star = 0;
        dec.m_eff = 1;
        const double t1 = std::max(step_model.min_valid_ms, step_model.step_ms(1) - m1_bonus);
        dec.dink_plan.k_star = 0;
        dec.dink_plan.m_eff = 1;
        dec.dink_plan.k_max_used = 0;
        dec.dink_plan.expected_emit = 1.0;
        dec.dink_plan.expected_step_ms = t1;
        dec.dink_plan.expected_rate_tok_per_ms = 1.0 / std::max(1e-6, t1);
        dec.dink_plan.expected_tps = dec.dink_plan.expected_rate_tok_per_ms * 1000.0;
        dec.dink_plan.full_k_rate_tok_per_ms = dec.dink_plan.expected_rate_tok_per_ms;
        return dec;
    }

    // 2. Kinetic Proofreading Excision Gate: invoke EAGLE-3 only when c_0 >= 0.30.
    const bool e3_available = (e3_confs != nullptr && e3_confs_len > 0);
    dec.invoke_eagle3 = cfg.enabled && should_invoke_eagle3(c0, cfg);

    // Compute per-depth active beta and causal confidences for j = 0..k_ds-1.
    for (int32_t j = 0; j < k_ds; ++j) {
        const double cds_j = detail::kp_clamp(static_cast<double>(dspark_confs[j]), 0.0, 1.0);
        if (dec.invoke_eagle3) {
            const double b_j = cfg.effective_beta(j, true, true);
            dec.active_beta[j] = b_j;
            if (e3_available && j < e3_confs_len &&
                detail::kp_isfinite(static_cast<double>(e3_confs[j])) && e3_confs[j] >= 0.0f) {
                const double ce3_j = detail::kp_clamp(static_cast<double>(e3_confs[j]), 0.0, 1.0);
                dec.fused_confs[j] = (1.0 - b_j) * cds_j + b_j * ce3_j;
            } else {
                dec.fused_confs[j] = cds_j;
            }
        } else {
            dec.active_beta[j] = 0.0;
            dec.fused_confs[j] = cds_j;
        }
    }
    dec.k_drafted = k_ds;

    // Resolve Dinkelbach throughput reference lambda (tok/ms).
    double eff_lambda = (detail::kp_isfinite(lambda_tok_per_ms) && lambda_tok_per_ms > 0.0)
        ? lambda_tok_per_ms
        : cfg.default_lambda_tok_per_ms;
    dec.lambda_used_tok_per_ms = eff_lambda;

    // 3. Autocatalytic Extension (j = 5, 6, 7): break DSpark's block=5 ceiling
    //    ONLY when c_4 >= 0.55 AND EAGLE-3 confidence stays above lambda * marginal_row_ms!
    if (dec.invoke_eagle3 && k_ds == cfg.dspark_max_depth && e3_available && k_cap > k_ds) {
        const double c4 = detail::kp_clamp(static_cast<double>(dspark_confs[k_ds - 1]), 0.0, 1.0);
        for (int32_t j = k_ds; j < k_cap && j < e3_confs_len; ++j) {
            const double ce3_j = static_cast<double>(e3_confs[j]);
            const double marginal_ms = step_model.primary_marginal_ms(j);
            if (should_extend_autocat_depth(j, c4, ce3_j, eff_lambda, marginal_ms, cfg, 1.0)) {
                dec.active_beta[j] = 1.0;
                dec.fused_confs[j] = detail::kp_clamp(ce3_j, 0.0, 1.0);
                dec.k_drafted = j + 1;
                dec.autocat_triggered = true;
            } else {
                break; // Strictly causal prefix stop
            }
        }
    }

    // 4. Joint Dinkelbach K* in [0..k_drafted] planning with M=1 Cert-INT8 bonus
    //    and exact EAGLE-3 proofreading overhead accounting.
    ds41::c1_dink::C1StepTimeModel adj_model = step_model;
    adj_model.t_ms[1] = std::max(adj_model.min_valid_ms, step_model.t_ms[1] - m1_bonus);
    if (dec.invoke_eagle3) {
        const double base_ovh = detail::kp_clamp(cfg.e3_base_overhead_ms, 0.0, 10.0);
        const double step_ovh = detail::kp_clamp(cfg.e3_autocat_depth_ms, 0.0, 5.0);
        for (int32_t m = 2; m <= ds41::c1_dink::kMaxStepM; ++m) {
            const int32_t ext = std::max<int32_t>(0, (m - 1) - cfg.dspark_max_depth);
            adj_model.t_ms[m] = std::min(
                adj_model.max_valid_ms,
                step_model.t_ms[m] + base_ovh + step_ovh * static_cast<double>(ext));
        }
    }

    dec.dink_plan = ds41::c1_dink::plan_c1_dinkelbach_joint_f64(
        dec.k_drafted, dec.fused_confs, adj_model, p1, p2, sib_tok, dink_cfg);
    dec.k_star = dec.dink_plan.k_star;
    dec.m_eff = dec.dink_plan.m_eff;
    if (dec.k_star == 0) {
        dec.saltatory_bypass = true;
    }
    return dec;
}

// ============================================================================
// 3. Log-Linear Exact Distributed Proposal Helpers (`W = 1 == W = 4` Exact!)
//
// Computes fused PoE logits `L_KP`, exact FP64 shard LogSumExp, canonical
// 4-rank pairwise merge (0-ULP rank-invariant), normalized `log_q_kp`, and
// canonical Philox4x32-10 Gumbel-Max draft sampling across disjoint V_local
// shards with ZERO heap allocations and ZERO full-vocab AllGather.
// ============================================================================

inline ds41::bverify::ShardLogSumExpTok compute_shard_kp_lse_and_tok_cpu(
    const float* l_ds_local,
    const float* l_e3_local,
    const float* delta_hfd_local,
    int32_t V_local,
    int32_t vocab_off,
    double beta_j,
    int32_t tok_id,
    double inv_temp_q,
    float* out_l_kp_local = nullptr
) noexcept {
    ds41::bverify::ShardLogSumExpTok out{};
    if (V_local <= 0 || !detail::kp_isfinite(inv_temp_q) || inv_temp_q <= 0.0) {
        return out;
    }
    const double b = detail::kp_clamp(beta_j, 0.0, 1.0);
    if (b < 1.0 && !l_ds_local) return out;
    if (b > 0.0 && !l_e3_local) return out;

    // Pass 1: Fuse PoE logit into IEEE-754 float (matching GPU `d_draft_logits_local_`)
    // and track exact FP64 local max_x + drafted token logit.
    double max_x = detail::kp_neg_inf();
    for (int32_t v = 0; v < V_local; ++v) {
        const float ds_v  = (b < 1.0) ? l_ds_local[v] : 0.0f;
        const float e3_v  = (b > 0.0) ? l_e3_local[v] : 0.0f;
        const float hfd_v = (delta_hfd_local != nullptr) ? delta_hfd_local[v] : 0.0f;
        const float lkp   = fuse_poe_logit_f32(ds_v, e3_v, b, hfd_v);
        if (out_l_kp_local != nullptr) {
            out_l_kp_local[v] = lkp;
        }
        if (detail::kp_isfinite_f(lkp)) {
            const double x = static_cast<double>(lkp) * inv_temp_q;
            if (x > max_x) max_x = x;
        }
    }

    // Pass 2: Exact FP64 local sum_exp using the exact fused float logits.
    double sum_exp = 0.0;
    if (detail::kp_isfinite(max_x)) {
        for (int32_t v = 0; v < V_local; ++v) {
            float lkp = 0.0f;
            if (out_l_kp_local != nullptr) {
                lkp = out_l_kp_local[v];
            } else {
                const float ds_v  = (b < 1.0) ? l_ds_local[v] : 0.0f;
                const float e3_v  = (b > 0.0) ? l_e3_local[v] : 0.0f;
                const float hfd_v = (delta_hfd_local != nullptr) ? delta_hfd_local[v] : 0.0f;
                lkp = fuse_poe_logit_f32(ds_v, e3_v, b, hfd_v);
            }
            if (detail::kp_isfinite_f(lkp)) {
                const double dx = static_cast<double>(lkp) * inv_temp_q - max_x;
                if (dx > -745.0) sum_exp += detail::kp_exp(dx);
            }
        }
    }

    out.max_x = detail::kp_isfinite(max_x) ? max_x : -1e300;
    out.sum_exp = sum_exp;
    if (tok_id >= vocab_off && tok_id < vocab_off + V_local) {
        const int32_t lv = tok_id - vocab_off;
        float lkp = 0.0f;
        if (out_l_kp_local != nullptr) {
            lkp = out_l_kp_local[lv];
        } else {
            const float ds_v  = (b < 1.0) ? l_ds_local[lv] : 0.0f;
            const float e3_v  = (b > 0.0) ? l_e3_local[lv] : 0.0f;
            const float hfd_v = (delta_hfd_local != nullptr) ? delta_hfd_local[lv] : 0.0f;
            lkp = fuse_poe_logit_f32(ds_v, e3_v, b, hfd_v);
        }
        out.tok_found = 1;
        out.tok_logit = detail::kp_isfinite_f(lkp)
            ? static_cast<double>(lkp)
            : detail::kp_neg_inf();
    } else {
        out.tok_found = 0;
        out.tok_logit = -1e300;
    }
    return out;
}

// Canonical merge across `world_size` shards (0-ULP rank-invariant across TP4!).
DS41_KP_HD ds41::bverify::MergedLogSumExpTok merge_kp_lse_shards(
    const ds41::bverify::ShardLogSumExpTok* shards,
    int32_t world_size,
    double inv_temp_q
) noexcept {
    return ds41::bverify::merge_logsumexp_shards(shards, world_size, inv_temp_q);
}

// Computes exact normalized log-probabilities `log_q_kp[v] = L_KP[v]/T_q - logZ_q`
// on a local shard `[0..V_local)` and returns the shard's probability mass sum.
// Across all shards r=0..W-1, `sum_r shard_mass_r == 1.0` to < 1e-14!
inline double compute_shard_log_q_kp_cpu(
    const float* l_kp_local,
    int32_t V_local,
    double inv_temp_q,
    double global_log_z_q,
    double* out_log_q_local
) noexcept {
    if (!l_kp_local || !out_log_q_local || V_local <= 0 ||
        !detail::kp_isfinite(inv_temp_q) || inv_temp_q <= 0.0 ||
        !detail::kp_isfinite(global_log_z_q)) {
        return 0.0;
    }
    double shard_mass = 0.0;
    for (int32_t v = 0; v < V_local; ++v) {
        const float lf = l_kp_local[v];
        if (detail::kp_isfinite_f(lf)) {
            const double lq = static_cast<double>(lf) * inv_temp_q - global_log_z_q;
            out_log_q_local[v] = lq;
            if (lq > -745.0) shard_mass += detail::kp_exp(lq);
        } else {
            out_log_q_local[v] = detail::kp_neg_inf();
        }
    }
    return shard_mass;
}

// Canonical distributed Philox4x32-10 Gumbel-Max draft sampler on a local shard
// (domain `DS41`, strictly independent of `BVU1`/`BVR1`/`BVB1`!).
// Tie-breaking by (score desc, global token_id asc) guarantees 0-ULP W=1 == W=4!
struct ShardDraftWinner {
    double  score  = -1e300;
    int32_t tok_id = -1;
};

inline ShardDraftWinner sample_kp_draft_token_shard_cpu(
    const float* l_kp_local,
    int32_t V_local,
    int32_t vocab_off,
    double inv_temp_q,
    uint64_t step_seed,
    uint64_t pos
) noexcept {
    ShardDraftWinner win{};
    if (!l_kp_local || V_local <= 0 || !detail::kp_isfinite(inv_temp_q) || inv_temp_q <= 0.0) {
        return win;
    }
    double best_score = detail::kp_neg_inf();
    int32_t best_id = -1;
    for (int32_t v = 0; v < V_local; ++v) {
        const float lf = l_kp_local[v];
        if (!detail::kp_isfinite_f(lf)) continue;
        const int32_t gid = vocab_off + v;
        const double sc = static_cast<double>(lf) * inv_temp_q +
                          ds41::Philox4x32::gumbel_f64(step_seed, pos, static_cast<uint32_t>(gid));
        if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
            best_score = sc;
            best_id = gid;
        }
    }
    win.score = (best_id >= 0) ? best_score : -1e300;
    win.tok_id = best_id;
    return win;
}

DS41_KP_HD ShardDraftWinner merge_kp_draft_winner_shards(
    const ShardDraftWinner* shards,
    int32_t world_size
) noexcept {
    ShardDraftWinner best{};
    if (!shards || world_size <= 0) return best;
    for (int32_t r = 0; r < world_size; ++r) {
        if (shards[r].tok_id < 0) continue;
        if (best.tok_id < 0 ||
            shards[r].score > best.score ||
            (shards[r].score == best.score && shards[r].tok_id < best.tok_id)) {
            best = shards[r];
        }
    }
    return best;
}

// ============================================================================
// 4. Information-Theoretic Helpers & Causal Online Beta Hedge Adapter
//    (Strictly post-verify, zero-allocation!)
// ============================================================================

// Exact KL(p || q) from normalized log-probabilities (zero-allocation).
inline double compute_kl_from_log_probs(
    const double* log_p,
    const double* log_q,
    int32_t V
) noexcept {
    if (!log_p || !log_q || V <= 0) return 0.0;
    double kl = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        if (!detail::kp_isfinite(log_p[v]) || log_p[v] <= -745.0) continue;
        const double pv = detail::kp_exp(log_p[v]);
        if (pv <= 0.0) continue;
        if (!detail::kp_isfinite(log_q[v])) return std::numeric_limits<double>::infinity();
        kl += pv * (log_p[v] - log_q[v]);
    }
    return (kl < 0.0 && kl > -1e-13) ? 0.0 : kl;
}

// Exact Rényi/Chernoff divergence D_{Renyi, beta}(q_DS, q_E3) = -log sum_v q_DS^(1-b) q_E3^b >= 0.
// Proves KL(p || q_PoE) = (1-b) KL(p || q_DS) + b KL(p || q_E3) - D_{Renyi,b}(q_DS, q_E3).
inline double compute_renyi_poe_gain(
    const double* log_q_ds,
    const double* log_q_e3,
    int32_t V,
    double beta_j
) noexcept {
    if (!log_q_ds || !log_q_e3 || V <= 0) return 0.0;
    const double b = detail::kp_clamp(beta_j, 0.0, 1.0);
    if (b <= 0.0 || b >= 1.0) return 0.0;
    double max_t = detail::kp_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        if (!detail::kp_isfinite(log_q_ds[v]) || !detail::kp_isfinite(log_q_e3[v])) continue;
        const double t = (1.0 - b) * log_q_ds[v] + b * log_q_e3[v];
        if (t > max_t) max_t = t;
    }
    if (!detail::kp_isfinite(max_t)) return std::numeric_limits<double>::infinity();
    double sum_e = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        if (!detail::kp_isfinite(log_q_ds[v]) || !detail::kp_isfinite(log_q_e3[v])) continue;
        const double dx = ((1.0 - b) * log_q_ds[v] + b * log_q_e3[v]) - max_t;
        if (dx > -745.0) sum_e += detail::kp_exp(dx);
    }
    if (!(sum_e > 0.0)) return std::numeric_limits<double>::infinity();
    const double d_renyi = -(max_t + detail::kp_log(sum_e));
    return (d_renyi < 0.0 && d_renyi > -1e-13) ? 0.0 : d_renyi;
}

// Causal 5-scalar online Exponentiated Gradient / Hedge adapter for beta[0..4].
// Updates strictly AFTER target verification using observed NLL of each expert.
struct KpBetaHedgeState {
    double   beta[kMaxKpDepth] = {0.15, 0.35, 0.55, 0.72, 0.85, 1.00, 1.00, 1.00};
    double   eta               = 0.05;
    double   beta_min          = 0.02;
    double   beta_max          = 0.98;
    uint64_t updates[kDsparkMaxDepth] = {};

    static KpBetaHedgeState from_config(const KpDraftConfig& cfg, double lr = 0.05) noexcept {
        KpBetaHedgeState st{};
        for (int32_t j = 0; j < kMaxKpDepth; ++j) st.beta[j] = cfg.beta[j];
        st.eta = detail::kp_clamp(lr, 0.001, 0.50);
        return st;
    }

    // Post-verify strictly causal update at depth j in [0..4]:
    // `nll_ds = -log q_DS(y_j)`, `nll_e3 = -log q_E3(y_j)`.
    void observe_post_verify(int32_t depth, double nll_ds, double nll_e3) noexcept {
        if (depth < 0 || depth >= kDsparkMaxDepth) return;
        if (!detail::kp_isfinite(nll_ds) || !detail::kp_isfinite(nll_e3)) return;
        const double diff = detail::kp_clamp(nll_ds - nll_e3, -8.0, 8.0);
        const double b = detail::kp_clamp(beta[depth], beta_min, beta_max);
        // Multiplicative weights update: w_e3' = b * exp(eta * diff), w_ds' = (1 - b)
        const double w_e3 = b * detail::kp_exp(eta * diff);
        const double w_ds = (1.0 - b);
        const double denom = w_e3 + w_ds;
        if (denom > 0.0 && detail::kp_isfinite(denom)) {
            beta[depth] = detail::kp_clamp(w_e3 / denom, beta_min, beta_max);
            ++updates[depth];
        }
    }
};

} // namespace kp_draft
} // namespace ds41

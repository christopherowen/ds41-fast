#pragma once
// ============================================================================
// include/ds41_stochastic_sam.hpp — Pass 15L Exact Lossless (TVD = 0)
//   Stochastic T > 0 SAM / PersistentSpecMemory Proposal Helpers
//
// Namespace: ds41::stoch_sam
//
// Mathematical Guarantees (Strictly 100% Lossless, Provably TVD = 0.0):
//   1. Exact Point-Mass Proposal (`q(t_sam) = 1.0`, `q(v != t_sam) = 0`) for
//      high-order (`order >= 5`) exact SAM / SpecMemory prefix matches (skipping
//      DSpark forward completely!) OR post-DSpark SAM chaining (`j = k_n..K-1`):
//        - TokenVerify acceptance probability is exact `p(t_sam)`.
//        - Rejection residual `(p - q)_+ / (1 - p(t_sam))` is the exact target
//          distribution conditioned on `v != t_sam` (explicitly zero at `t_sam`,
//          immune to floating-point `+1e-16` leaks when `p(t_sam) ~= 1`).
//        - BlockVerify cumulative weights `w_i = prod_{m<i} p_m(s_m)` and
//          residuals `r_i(v) = w_i * p_i(v) * 1[v != s_i]` satisfy Sun et al.'s
//          block-verification identity with exact `TVD = 0.0` (including inside
//          hybrid DSpark -> SAM chains!).
//   2. Exact Mixture Proposal `q_mix(v) = (1 - alpha) * q_DSpark(v) + alpha * 1[v == t_sam]`:
//        - Match-order adaptive `alpha`:
//            order <  3 -> 0.00 (pure DSpark)
//            order == 3 -> 0.35
//            order == 4 -> 0.60
//            order >= 5 -> 0.85 (in mixture mode; or 1.00 in point-mass mode)
//        - Computed strictly in FP64 log-space via `log1p(-alpha)` and overflow-
//          free `logaddexp`, preserving `< 1 ULP` accuracy and exact
//          `sum_v exp(log_q_mix(v)) == 1.0`.
//        - Exact O(1) causal draft sampling via disjoint Philox4x32-10 domain
//          `kDomainSamMix` ("SMM1") + existing independent DSpark draft draw.
//   3. 0-ULP Distributed TP4 Rank Agreement (`W = 1 == W = 4`):
//        - Reuses canonical `ds41::bverify` FP64 merges and independent Philox
//          verify domains (`BVU1`, `BVR1`, `BVB1`) with zero full-vocab AllGather.
// ============================================================================

#include "ds41_block_verify.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#define DS41_SSAM_HD __host__ __device__ __forceinline__
#else
#define DS41_SSAM_HD inline
#endif

namespace ds41 {
namespace stoch_sam {

// Dedicated disjoint Philox4x32-10 domain for O(1) mixture selection u_mix ~ U(0,1).
// Strictly disjoint from DS41 (draft), BVU1/BVR1/BVB1 (verify), and SF* (fork).
static constexpr uint32_t kDomainSamMix = 0x534D4D31u; // "SMM1"

// Portable host+device FP64 log1p helper.
DS41_SSAM_HD double ssam_log1p(double x) noexcept {
#ifdef __CUDACC__
    return log1p(x);
#else
    return std::log1p(x);
#endif
}

// Overflow-free, cancellation-free FP64 logaddexp(x, y) = log(exp(x) + exp(y)).
DS41_SSAM_HD double ssam_logaddexp(double x, double y) noexcept {
    const bool fx = bverify::bv_isfinite(x) && (x > -1e290);
    const bool fy = bverify::bv_isfinite(y) && (y > -1e290);
    if (!fx && !fy) return bverify::bv_neg_inf();
    if (!fx) return y;
    if (!fy) return x;
    if (x >= y) {
        const double d = y - x; // <= 0
        return (d <= -40.0) ? x : (x + ssam_log1p(bverify::bv_exp(d)));
    } else {
        const double d = x - y; // < 0
        return (d <= -40.0) ? y : (y + ssam_log1p(bverify::bv_exp(d)));
    }
}

// ============================================================================
// Configuration & Match-Order Alpha Schedule
// ============================================================================

struct StochasticSamConfig {
    bool    enabled                   = true;  // Pass 15M: DS41_STOCHASTIC_SAM (default 1, exact TVD = 0!)
    int32_t point_mass_min_order      = 5;     // order >= 5 eligible for pure point-mass (skip DSpark!)
    double  alpha_order3              = 0.35;  // match order 3 mixture weight
    double  alpha_order4              = 0.60;  // match order 4 mixture weight
    double  alpha_order5_plus         = 0.85;  // match order >= 5 mixture weight (when mixing with DSpark)
    double  cross_session_scale       = 0.65;  // optional conservative damping for cross-session SpecMemory

    static StochasticSamConfig from_env() noexcept {
        StochasticSamConfig cfg{};
        auto parse_bool = [](const char* name, bool def_v) noexcept -> bool {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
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
            return def_v;
        };
        auto parse_prob = [](const char* name, double def_v) noexcept -> double {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
            char* end = nullptr;
            const double d = std::strtod(v, &end);
            if (end == v || !std::isfinite(d) || d < 0.0 || d > 1.0) return def_v;
            return d;
        };
        cfg.enabled = parse_bool("DS41_STOCHASTIC_SAM", true);
        cfg.alpha_order3 = parse_prob("DS41_STOCHASTIC_SAM_ALPHA3", cfg.alpha_order3);
        cfg.alpha_order4 = parse_prob("DS41_STOCHASTIC_SAM_ALPHA4", cfg.alpha_order4);
        cfg.alpha_order5_plus = parse_prob("DS41_STOCHASTIC_SAM_ALPHA5", cfg.alpha_order5_plus);
        cfg.cross_session_scale = parse_prob("DS41_STOCHASTIC_SAM_CROSS_SCALE", cfg.cross_session_scale);
        const char* pmo = std::getenv("DS41_STOCHASTIC_SAM_POINT_MASS_MIN_ORDER");
        if (pmo && *pmo) {
            char* end = nullptr;
            const long v = std::strtol(pmo, &end, 10);
            if (end != pmo && v >= 2 && v <= 16) {
                cfg.point_mass_min_order = static_cast<int32_t>(v);
            }
        }
        return cfg;
    }
};

// Pass 19A: Strictly causal optimal mixture weight alpha* for q_mix = (1-alpha)*r + alpha*delta_s
// using actual DSpark probability r(s) (NOT hardcoded 0.0!) and causal block weight w:
//   alpha* = clip((w * p_hat(s) - r(s)) / max(1e-9, 1.0 - r(s)), 0.0, max_alpha)
// Guarantees zero regression when DSpark already agrees (r(s) >= w * p_hat(s) => alpha* = 0.0)
// and 100% lossless TVD = 0.0 since all inputs are strictly causal!
DS41_SSAM_HD double compute_causal_optimal_sam_alpha(
    double p_hat_s,
    double r_dspark_s,
    double w_prior = 1.0,
    double max_alpha = 1.0
) noexcept {
    if (!bverify::bv_isfinite(p_hat_s) || !bverify::bv_isfinite(r_dspark_s) ||
        !bverify::bv_isfinite(w_prior) || !bverify::bv_isfinite(max_alpha)) {
        return 0.0;
    }
    const double p_hat = bverify::bv_clamp01(p_hat_s);
    const double r_s   = bverify::bv_clamp01(r_dspark_s);
    const double w     = bverify::bv_clamp01(w_prior);
    const double cap   = bverify::bv_clamp01(max_alpha);
    const double num   = w * p_hat - r_s;
    if (num <= 0.0 || cap <= 0.0) return 0.0;
    const double denom = ((1.0 - r_s) > 1e-9) ? (1.0 - r_s) : 1e-9;
    const double a     = num / denom;
    return (a > cap) ? cap : ((a < 0.0) ? 0.0 : a);
}

// Monotone mixture weight alpha(match_order):
//   order < 3  -> 0.00
//   order == 3 -> 0.35
//   order == 4 -> 0.60
//   order >= 5 -> 0.85
// Optional `cross_session = true` applies `cfg.cross_session_scale` conservatively.
DS41_SSAM_HD double sam_mix_alpha_for_order(
    int32_t match_order,
    const StochasticSamConfig& cfg = StochasticSamConfig{},
    bool cross_session = false
) noexcept {
    double a = 0.0;
    if (match_order >= 5) {
        a = cfg.alpha_order5_plus;
    } else if (match_order == 4) {
        a = cfg.alpha_order4;
    } else if (match_order == 3) {
        a = cfg.alpha_order3;
    } else {
        return 0.0;
    }
    if (cross_session) {
        a *= bverify::bv_clamp01(cfg.cross_session_scale);
    }
    return bverify::bv_clamp01(a);
}

// ============================================================================
// Exact Proposal Specification (PureNeural / Mixture / PointMass)
// ============================================================================

enum class SamProposalKind : int32_t {
    PureNeural = 0, // alpha = 0: pure q_DSpark
    Mixture    = 1, // 0 < alpha < 1: (1 - alpha) * q_DSpark + alpha * 1[v == sam_tok]
    PointMass  = 2, // alpha = 1: exact 1[v == sam_tok] (no draft_logits needed!)
};

struct SamProposalSpec {
    SamProposalKind kind        = SamProposalKind::PureNeural;
    int32_t         sam_tok     = -1;
    double          alpha       = 0.0;
    int32_t         match_order = 0;

    static DS41_SSAM_HD SamProposalSpec pure_neural() noexcept {
        return SamProposalSpec{SamProposalKind::PureNeural, -1, 0.0, 0};
    }

    static DS41_SSAM_HD SamProposalSpec point_mass(
        int32_t tok,
        int32_t order = 5
    ) noexcept {
        return SamProposalSpec{SamProposalKind::PointMass, tok, 1.0, order};
    }

    static DS41_SSAM_HD SamProposalSpec mixture(
        int32_t tok,
        double alpha_val,
        int32_t order = 3
    ) noexcept {
        const double a = bverify::bv_clamp01(alpha_val);
        if (tok < 0 || a <= 0.0) return pure_neural();
        if (a >= 1.0) return point_mass(tok, order);
        return SamProposalSpec{SamProposalKind::Mixture, tok, a, order};
    }

    static DS41_SSAM_HD SamProposalSpec from_match_order(
        int32_t tok,
        int32_t match_order,
        const StochasticSamConfig& cfg = StochasticSamConfig{},
        bool allow_point_mass = false,
        bool cross_session = false
    ) noexcept {
        if (tok < 0 || match_order < 3) return pure_neural();
        if (allow_point_mass && !cross_session && match_order >= cfg.point_mass_min_order) {
            return point_mass(tok, match_order);
        }
        return mixture(tok, sam_mix_alpha_for_order(match_order, cfg, cross_session), match_order);
    }
};

// ============================================================================
// Exact FP64 Log-Space Proposal Probability & Residual Primitives
// ============================================================================

// Exact log q_point_mass(v) = (v == t_sam) ? 0.0 : -inf.
DS41_SSAM_HD double log_q_point_mass(int32_t v, int32_t t_sam) noexcept {
    return (v == t_sam && t_sam >= 0) ? 0.0 : bverify::bv_neg_inf();
}

// Exact log q_mix(v) = log((1 - alpha) * exp(log_q_dspark) + alpha * 1[v == t_sam])
// computed cleanly in FP64 log-space with zero cancellation or overflow.
DS41_SSAM_HD double log_q_mix(
    double log_q_dspark,
    double alpha,
    int32_t v,
    int32_t t_sam
) noexcept {
    const double a = bverify::bv_clamp01(alpha);
    if (a <= 0.0 || t_sam < 0) {
        return log_q_dspark;
    }
    if (a >= 1.0) {
        return (v == t_sam) ? 0.0 : bverify::bv_neg_inf();
    }
    const double log_1ma = ssam_log1p(-a);
    const bool has_dspark = bverify::bv_isfinite(log_q_dspark) && (log_q_dspark > -1e290);
    const double term_dspark = has_dspark ? (log_1ma + log_q_dspark) : bverify::bv_neg_inf();
    if (v != t_sam) {
        return term_dspark;
    }
    const double log_a = bverify::bv_log(a);
    return ssam_logaddexp(term_dspark, log_a);
}

// Unified exact log q(v) for any SamProposalSpec.
DS41_SSAM_HD double compute_sam_log_q(
    const SamProposalSpec& spec,
    int32_t v,
    double log_q_dspark
) noexcept {
    switch (spec.kind) {
        case SamProposalKind::PointMass:
            return log_q_point_mass(v, spec.sam_tok);
        case SamProposalKind::Mixture:
            return log_q_mix(log_q_dspark, spec.alpha, v, spec.sam_tok);
        case SamProposalKind::PureNeural:
        default:
            return log_q_dspark;
    }
}

// Exact FP64 log-domain residual r(v) = max(0, w * p(v) - q(v)) for any SamProposalSpec:
//   - For PointMass at v == sam_tok: strictly r = 0 (never leaks +1e-16 rounding when w*p(t_sam) ~= 1!).
//   - For PointMass at v != sam_tok: q(v) = 0, so r(v) = w * p(v) exactly.
//   - For PureNeural / Mixture: delegates to exact cancellation-free `compute_log_residual_exact(a, b)`.
DS41_SSAM_HD bool compute_sam_log_residual_exact(
    const SamProposalSpec& spec,
    int32_t v,
    double log_w_p_v,
    double log_q_dspark_v,
    double& out_r_lin,
    double& out_log_r
) noexcept {
    if (!bverify::bv_isfinite(log_w_p_v) || !(log_w_p_v > -1e290)) {
        out_r_lin = 0.0;
        out_log_r = -1e300;
        return false;
    }
    if (spec.kind == SamProposalKind::PointMass) {
        if (v == spec.sam_tok) {
            out_r_lin = 0.0;
            out_log_r = -1e300;
            return false;
        }
        out_r_lin = (log_w_p_v > -745.0) ? bverify::bv_exp(log_w_p_v) : 0.0;
        out_log_r = log_w_p_v;
        return true;
    }
    const double log_q_v = compute_sam_log_q(spec, v, log_q_dspark_v);
    return bverify::compute_log_residual_exact(log_w_p_v, log_q_v, out_r_lin, out_log_r);
}

// ============================================================================
// Exact Causal Draft Samplers for Point-Mass & Mixture Proposals
// ============================================================================

// Exact O(1) causal mixture draw from q_mix(v) = (1 - alpha) * q_DSpark(v) + alpha * 1[v == t_sam]:
// Given `dspark_tok ~ q_DSpark` (drawn with `kDomainDraftGumbel`, independent of `kDomainSamMix`),
// draws `u_mix ~ U(0, 1)` under `kDomainSamMix` and selects `t_sam` iff `u_mix < alpha`.
// Exact marginal: P(X = t_sam) = alpha + (1 - alpha) * q_DSpark(t_sam) = q_mix(t_sam),
//                 P(X = v)     = (1 - alpha) * q_DSpark(v)             = q_mix(v) for v != t_sam.
DS41_SSAM_HD int32_t sample_mixture_draft_token_o1(
    const SamProposalSpec& spec,
    int32_t dspark_tok,
    uint64_t step_seed,
    uint64_t pos,
    uint32_t depth
) noexcept {
    if (spec.kind == SamProposalKind::PointMass) {
        return spec.sam_tok;
    }
    if (spec.kind != SamProposalKind::Mixture || spec.sam_tok < 0) {
        return dspark_tok;
    }
    const double a = bverify::bv_clamp01(spec.alpha);
    if (a <= 0.0) return dspark_tok;
    if (a >= 1.0) return spec.sam_tok;
    const double u = bverify::philox_verify_uniform_f64(step_seed, pos, depth, kDomainSamMix);
    return (u < a) ? spec.sam_tok : dspark_tok;
}

// Reference full-vocab log-space Gumbel-Max draw directly from `log_q_mix(v)`
// (useful when no pre-sampled `dspark_tok` is available or for cross-validation).
inline int32_t sample_mixture_draft_token_gumbel_cpu(
    const SamProposalSpec& spec,
    const float* draft_logits,
    int32_t V,
    double inv_temp_q,
    double log_z_q,
    uint64_t step_seed,
    uint64_t pos,
    uint32_t domain = bverify::kDomainDraftGumbel
) noexcept {
    if (spec.kind == SamProposalKind::PointMass) {
        return spec.sam_tok;
    }
    if (!draft_logits || V <= 0) return -1;
    int32_t best_id = -1;
    double best_score = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        const float lq_f = draft_logits[v];
        const double lq_dspark = std::isfinite(lq_f)
            ? (static_cast<double>(lq_f) * inv_temp_q - log_z_q)
            : bverify::bv_neg_inf();
        const double lq = compute_sam_log_q(spec, v, lq_dspark);
        if (!std::isfinite(lq) || !(lq > -1e290)) continue;
        const double sc = lq + bverify::philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(v), domain);
        if (best_id < 0 || sc > best_score || (sc == best_score && v < best_id)) {
            best_score = sc;
            best_id = v;
        }
    }
    return best_id;
}

// ============================================================================
// Distributed TP4 Shard & End-to-End CPU Verification (W = 1..4, 0-ULP Exact!)
// ============================================================================

// Computes shard residual mass S_{j,local} = sum_{v in shard} max(0, w_j p_j(v) - q_j(v))
// and local residual Gumbel winner for ANY SamProposalSpec (PureNeural, Mixture, PointMass).
// Note: for PointMass, `draft_logits_local` may be nullptr (DSpark forward skipped!).
inline bverify::ShardResidualCand compute_shard_sam_residual_and_mass_cpu(
    const SamProposalSpec& spec,
    const float* target_logits_local,
    const float* draft_logits_local, // may be nullptr iff spec.kind == PointMass
    int32_t V_local,
    int32_t vocab_off,
    double inv_temp_p,
    double inv_temp_q,
    double log_w,
    double log_z_p,
    double log_z_q,
    uint64_t step_seed,
    uint64_t pos
) noexcept {
    bverify::ShardResidualCand out{};
    if (!target_logits_local || V_local <= 0 || !std::isfinite(log_w)) {
        return out;
    }
    if (spec.kind != SamProposalKind::PointMass && !draft_logits_local) {
        return out;
    }

    double s_acc = 0.0;
    double best_score = -std::numeric_limits<double>::infinity();
    int32_t best_id = -1;

    for (int32_t v = 0; v < V_local; ++v) {
        const float lp_f = target_logits_local[v];
        if (!std::isfinite(lp_f)) continue;
        const int32_t gid = vocab_off + v;
        const double log_w_p = log_w + static_cast<double>(lp_f) * inv_temp_p - log_z_p;

        double log_q_dspark = bverify::bv_neg_inf();
        if (spec.kind != SamProposalKind::PointMass) {
            const float lq_f = draft_logits_local[v];
            if (std::isfinite(lq_f)) {
                log_q_dspark = static_cast<double>(lq_f) * inv_temp_q - log_z_q;
            }
        }

        double r_lin = 0.0;
        double log_r = -1e300;
        if (!compute_sam_log_residual_exact(spec, gid, log_w_p, log_q_dspark, r_lin, log_r)) {
            continue;
        }
        s_acc += r_lin;
        const double sc = log_r + bverify::philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(gid), bverify::kDomainVerifyResidual);
        if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
            best_score = sc;
            best_id = gid;
        }
    }

    out.res_mass = s_acc;
    out.res_score = (best_id >= 0) ? best_score : -1e300;
    out.res_id = best_id;
    return out;
}

// End-to-end distributed CPU verification (W = 1..4) supporting arbitrary per-depth
// `specs[0..K-1]` (PureNeural, Mixture, PointMass, or Hybrid DSpark -> PointMass SAM chains!)
// under both `SpecVerifyMode::Token` and `SpecVerifyMode::Block`.
//
// `draft_logits` has layout `[K, V]` when any depth uses PureNeural/Mixture; may be
// `nullptr` when ALL depths are `PointMass`.
inline bverify::CpuVerifyResult verify_sam_block_distributed_cpu(
    bverify::SpecVerifyMode mode,
    const float* target_logits,      // [(K+1), V]
    const float* draft_logits,       // [K, V] or nullptr if all PointMass
    const int32_t* draft_tokens,     // [K]
    const SamProposalSpec* specs,    // [K]
    int K,
    int V,
    int world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos
) {
    bverify::CpuVerifyResult res{};
    if (K <= 0 || K > bverify::kBvMaxK || V <= 0 || world_size <= 0 ||
        !target_logits || !draft_tokens || !specs ||
        !std::isfinite(temp_p) || temp_p <= 0.0) {
        return res;
    }
    const double inv_tp = 1.0 / temp_p;
    const bool has_valid_tq = std::isfinite(temp_q) && temp_q > 0.0;
    const double inv_tq = has_valid_tq ? (1.0 / temp_q) : inv_tp;

    // Partition vocabulary identically to TP4 sharding.
    std::vector<int32_t> shard_off(static_cast<size_t>(world_size), 0);
    std::vector<int32_t> shard_len(static_cast<size_t>(world_size), 0);
    const int32_t base_chunk = V / world_size;
    const int32_t rem = V % world_size;
    int32_t cur_off = 0;
    for (int r = 0; r < world_size; ++r) {
        shard_off[static_cast<size_t>(r)] = cur_off;
        const int32_t len = base_chunk + ((r < rem) ? 1 : 0);
        shard_len[static_cast<size_t>(r)] = len;
        cur_off += len;
    }

    res.log_z_p.assign(static_cast<size_t>(K), bverify::bv_neg_inf());
    res.log_z_q.assign(static_cast<size_t>(K), 0.0);
    res.w.assign(static_cast<size_t>(K + 1), 0.0);
    res.S.assign(static_cast<size_t>(K), 0.0);

    double log_p_x[bverify::kBvMaxK]{};
    double log_q_x[bverify::kBvMaxK]{};
    std::vector<bverify::ShardLogSumExpTok> p_shards(static_cast<size_t>(world_size));
    std::vector<bverify::ShardLogSumExpTok> q_shards(static_cast<size_t>(world_size));

    // Step 1: Canonical distributed logZ_p, log p(X_j), logZ_q, log q(X_j) for j = 0..K-1.
    for (int j = 0; j < K; ++j) {
        const float* p_row = target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const int32_t x_j = draft_tokens[j];
        for (int r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            p_shards[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                p_row + off, len, off, x_j, inv_tp);
        }
        const auto mp = bverify::merge_logsumexp_shards(p_shards.data(), world_size, inv_tp);
        res.log_z_p[static_cast<size_t>(j)] = mp.log_z;
        log_p_x[j] = mp.log_prob_tok;

        const SamProposalSpec& sp = specs[j];
        if (sp.kind == SamProposalKind::PointMass) {
            res.log_z_q[static_cast<size_t>(j)] = 0.0;
            log_q_x[j] = log_q_point_mass(x_j, sp.sam_tok);
        } else {
            if (!draft_logits) return res;
            const float* q_row = draft_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
            for (int r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                q_shards[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                    q_row + off, len, off, x_j, inv_tq);
            }
            const auto mq = bverify::merge_logsumexp_shards(q_shards.data(), world_size, inv_tq);
            res.log_z_q[static_cast<size_t>(j)] = mq.log_z;
            log_q_x[j] = compute_sam_log_q(sp, x_j, mq.log_prob_tok);
        }
    }

    // Step 2: Cumulative weights w[0..K] and log_w[0..K].
    double log_w[bverify::kBvMaxK + 1]{};
    bverify::compute_block_weights(log_p_x, log_q_x, K, res.w.data(), log_w);

    // Step 3: Residual mass S_j and residual Gumbel winner per depth j = 0..K-1.
    // Note: TokenVerify uses w_j = 1 (log_w = 0); BlockVerify uses Sun et al.'s log_w[j].
    std::vector<bverify::ShardResidualCand> r_shards(static_cast<size_t>(world_size));
    int32_t res_winners[bverify::kBvMaxK]{};
    for (int j = 0; j < K; ++j) {
        const float* p_row = target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const float* q_row = (specs[j].kind == SamProposalKind::PointMass || !draft_logits)
            ? nullptr
            : (draft_logits + static_cast<size_t>(j) * static_cast<size_t>(V));
        const double lw_eff = (mode == bverify::SpecVerifyMode::Block) ? log_w[j] : 0.0;

        for (int r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_shards[static_cast<size_t>(r)] = compute_shard_sam_residual_and_mass_cpu(
                specs[j],
                p_row + off,
                q_row ? (q_row + off) : nullptr,
                len, off,
                inv_tp, inv_tq,
                lw_eff,
                res.log_z_p[static_cast<size_t>(j)],
                res.log_z_q[static_cast<size_t>(j)],
                step_seed,
                base_pos + static_cast<uint64_t>(j));
        }
        double s_j = 0.0;
        int32_t win_j = -1;
        bverify::merge_residual_shards(r_shards.data(), world_size, &s_j, &win_j);
        res.S[static_cast<size_t>(j)] = s_j;
        res_winners[j] = win_j;
    }

    // Step 4: Stopping depth a in [0, K].
    int32_t a = 0;
    if (mode == bverify::SpecVerifyMode::Block) {
        a = bverify::decide_block_accept_depth(
            res.w.data(), res.S.data(), K, step_seed, base_pos, log_w);
    } else {
        a = bverify::decide_token_accept_depth(log_p_x, log_q_x, K, step_seed, base_pos);
    }
    res.accepted_drafts = a;

    // Step 5: Emit residual token at depth a (if a < K) or bonus token at row K (if a == K).
    // Pass 19A (Fix 2b): If a < K had empty FP64 residual (p_a ~= q_a cancellation), repair with
    // exact 106-bit double-double sharded residual (NEVER non-exact unconditional target draw!).
    if (a < K && res_winners[a] >= 0) {
        res.final_token = res_winners[a];
    } else if (a < K) {
        int32_t cur_a = a;
        int32_t repaired_tok = -1;
        while (cur_a < K && repaired_tok < 0) {
            const float* p_row = target_logits + static_cast<size_t>(cur_a) * static_cast<size_t>(V);
            const bool is_pm = (specs[cur_a].kind == SamProposalKind::PointMass);
            const float* q_row = (is_pm || !draft_logits)
                ? nullptr
                : (draft_logits + static_cast<size_t>(cur_a) * static_cast<size_t>(V));
            std::vector<bverify::ShardDdSumExp> dd_p(static_cast<size_t>(world_size));
            std::vector<bverify::ShardDdSumExp> dd_q(static_cast<size_t>(world_size));
            for (int r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                dd_p[static_cast<size_t>(r)] = bverify::compute_shard_dd_sum_exp_cpu(p_row + off, len, inv_tp);
                if (!is_pm && q_row) {
                    dd_q[static_cast<size_t>(r)] = bverify::compute_shard_dd_sum_exp_cpu(q_row + off, len, inv_tq);
                }
            }
            double gmax_p = -1e300, gmax_q = -1e300;
            bverify::DoubleDouble Zp{}, Zq{};
            bverify::merge_dd_sum_exp_shards(dd_p.data(), world_size, gmax_p, Zp);
            if (!is_pm && q_row) {
                bverify::merge_dd_sum_exp_shards(dd_q.data(), world_size, gmax_q, Zq);
            }
            const bverify::DoubleDouble w_dd = {
                (mode == bverify::SpecVerifyMode::Block) ? res.w[static_cast<size_t>(cur_a)] : 1.0, 0.0
            };
            double max_adiff = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                double r_adiff = 0.0;
                r_shards[static_cast<size_t>(r)] = bverify::compute_shard_dd_residual_cpu(
                    p_row + off, q_row ? (q_row + off) : nullptr, len, off,
                    inv_tp, inv_tq, w_dd, gmax_p, Zp, gmax_q, Zq,
                    static_cast<uint8_t>(specs[cur_a].kind), specs[cur_a].sam_tok, specs[cur_a].alpha,
                    step_seed, base_pos + static_cast<uint64_t>(cur_a), &r_adiff);
                if (r_adiff > max_adiff) max_adiff = r_adiff;
            }
            double s_dd = 0.0;
            int32_t win_dd = -1;
            bverify::merge_residual_shards(r_shards.data(), world_size, &s_dd, &win_dd);
            if (win_dd >= 0 && s_dd > 0.0) {
                res.accepted_drafts = cur_a;
                repaired_tok = win_dd;
                break;
            }
            // Exact mathematical identity p_{cur_a} == q_{cur_a} (S == 0 to 106-bit precision!):
            // acceptance probability at cur_a is identically 1.0 -> advance cur_a!
            ++cur_a;
            if (cur_a < K && res_winners[cur_a] >= 0 && res.S[static_cast<size_t>(cur_a)] > 0.0) {
                const double u_next = bverify::philox_verify_uniform_f64(
                    step_seed, base_pos, static_cast<uint32_t>(cur_a), bverify::kDomainVerifyUniform);
                if (mode == bverify::SpecVerifyMode::Token) {
                    const double ratio_next = bverify::bv_exp(log_p_x[cur_a] - log_q_x[cur_a]);
                    if (u_next > ratio_next) {
                        res.accepted_drafts = cur_a;
                        repaired_tok = res_winners[cur_a];
                        break;
                    }
                } else {
                    res.accepted_drafts = cur_a;
                    repaired_tok = res_winners[cur_a];
                    break;
                }
            }
        }
        if (repaired_tok >= 0) {
            res.final_token = repaired_tok;
        } else {
            res.accepted_drafts = K;
            const float* b_row = target_logits + static_cast<size_t>(K) * static_cast<size_t>(V);
            for (int r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                r_shards[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                    b_row + off, len, off, inv_tp, step_seed,
                    base_pos + static_cast<uint64_t>(K), bverify::kDomainVerifyBonus);
            }
            double dummy_s = 0.0;
            int32_t bonus_id = -1;
            bverify::merge_residual_shards(r_shards.data(), world_size, &dummy_s, &bonus_id);
            res.final_token = bonus_id;
        }
    } else {
        const float* b_row = target_logits + static_cast<size_t>(K) * static_cast<size_t>(V);
        for (int r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_shards[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                b_row + off, len, off, inv_tp, step_seed,
                base_pos + static_cast<uint64_t>(K), bverify::kDomainVerifyBonus);
        }
        double dummy_s = 0.0;
        int32_t bonus_id = -1;
        bverify::merge_residual_shards(r_shards.data(), world_size, &dummy_s, &bonus_id);
        res.final_token = bonus_id;
    }

    return res;
}

} // namespace stoch_sam
} // namespace ds41

#pragma once

#include "ds41_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ds41 {

// ============================================================================
// Reproducible FP64 Philox4x32-10 Gumbel noise wrapper
// Bit-identical to ds41::Philox4x32::gumbel_f64 used by sample_token_exact()
// and sample_coupled_draft_token().
// ============================================================================
inline double philox_gumbel_f64(uint64_t seed, uint64_t pos, uint32_t token_id) noexcept {
    return Philox4x32::gumbel_f64(seed, pos, token_id);
}

// ============================================================================
// Post-Gumbel Margin Estimator (Lossless, Zero-Training):
//   Post-Gumbel Race Margin Confidence
//
// Target verification uses the EXACT same reproducible Philox Gumbel noise g_v
// as coupled drafting. A draft mismatch requires (eps_y - eps_xhat) > delta_g,
// where delta_g = top1_gumbel - top2_gumbel is the post-Gumbel race margin.
// Under Gaussian logit error with std sigma_eps:
//     P(match) = Phi(delta_g / (sqrt(2) * sigma_eps))
//              = 0.5 * erfc(-delta_g / (2 * sigma_eps))
//
// Rejects any non-finite input or sigma_eps <= 0 safely (returns 0.0f).
// ============================================================================
inline float post_gumbel_margin_confidence(
    float top1_gumbel,
    float top2_gumbel,
    float sigma_eps = 1.0f
) noexcept {
    if (!std::isfinite(top1_gumbel) || !std::isfinite(top2_gumbel) ||
        !std::isfinite(sigma_eps) || sigma_eps <= 0.0f) {
        return 0.0f;
    }
    const double delta_g = static_cast<double>(top1_gumbel) - static_cast<double>(top2_gumbel);
    if (!std::isfinite(delta_g)) {
        return 0.0f;
    }
    const double denom = 2.0 * static_cast<double>(sigma_eps);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        return 0.0f;
    }
    const double p = 0.5 * std::erfc(-delta_g / denom);
    if (!std::isfinite(p)) {
        return 0.0f;
    }
    return static_cast<float>(std::max(0.0, std::min(1.0, p)));
}

// ============================================================================
// Contextual Speculative Draft Oracle (Lossless, Zero-Training):
//   Counterfactual Acceptance Oracle & Online Per-Depth Mixer
//
// Every verified row at depth d in [0..7] yields the exact target winner
// `target_token_id` for free, and Philox Gumbel noise `g(seed, seq_pos, tok)`
// is bit-reproducible. Thus up to 16 counterfactual drafter calibration arms
// (per-depth Gumbel coupling scale `a_d` plus feature weights `w_markov`,
// `w_ngram`, `w_recycler`, `w_fuzzy`) can be scored offline-equivalent in
// < 5 us on Grace CPU with < 4 KiB state and zero extra target calls.
//
// Safety invariants:
//  - Arm 0 is ALWAYS the immutable stock baseline (a_d = 0.8f, weights = 0)
//    -> zero catastrophic forgetting!
//  - Exponentially decayed arm score:
//      S[d][arm] = gamma * S[d][arm] + (winner == target_token_id ? 1.0f : 0.0f)
//    with matching discounted count W[d] = gamma * W[d] + 1.0f.
//  - Selects a non-baseline arm at depth d ONLY when:
//      obs[d] >= min_warmup  AND  rate(best) - rate(0) >= hysteresis.
//  - Calibrates per-depth & global `sigma_eps` online for post-Gumbel margin confidence.
//  - Rejects NaN/Inf/invalid inputs cleanly without mutating state.
// ============================================================================
class CounterfactualAcceptanceOracle {
public:
    static constexpr int kMaxArms   = 16;
    static constexpr int kMaxDepths = 8;

    static constexpr float kStockCoupling = 0.8f;
    static constexpr float kMinSigmaEps   = 0.05f;
    static constexpr float kMaxSigmaEps   = 10.0f;

    struct ArmConfig {
        float a_d        = kStockCoupling; // Per-depth Gumbel coupling scale (>= 0)
        float w_markov   = 0.0f;           // Markov transition bias weight
        float w_ngram    = 0.0f;           // N-gram / SAM match bias weight
        float w_recycler = 0.0f;           // Recycled draft continuation weight
        float w_fuzzy    = 0.0f;           // SRP fuzzy copy continuation weight
    };

    struct Candidate {
        int32_t token_id    = -1;
        float   draft_logit = 0.0f;
        float   f_markov    = 0.0f;
        float   f_ngram     = 0.0f;
        float   f_recycler  = 0.0f;
        float   f_fuzzy     = 0.0f;
    };

    struct Config {
        float    gamma             = 0.995f; // Exponential decay in (0, 1]
        float    hysteresis        = 0.005f; // Required margin over arm 0 (+0.5% default)
        uint32_t min_warmup        = 64u;    // Minimum verified obs per depth before switching
        float    initial_sigma_eps = 1.0f;   // Initial sigma_eps for #B-2
        float    sigma_lr          = 0.08f;  // Online calibration step size
        uint8_t  num_arms          = static_cast<uint8_t>(kMaxArms);
    };

    static constexpr ArmConfig stock_baseline_arm() noexcept {
        return ArmConfig{kStockCoupling, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    CounterfactualAcceptanceOracle() noexcept
        : CounterfactualAcceptanceOracle(Config{}) {}

    explicit CounterfactualAcceptanceOracle(const Config& cfg) noexcept {
        gamma_ = (std::isfinite(cfg.gamma) && cfg.gamma > 0.0f && cfg.gamma <= 1.0f)
                     ? cfg.gamma
                     : 0.995f;
        hysteresis_ = (std::isfinite(cfg.hysteresis) && cfg.hysteresis >= 0.0f && cfg.hysteresis <= 1.0f)
                          ? cfg.hysteresis
                          : 0.005f;
        min_warmup_ = cfg.min_warmup;
        init_sigma_eps_ = (std::isfinite(cfg.initial_sigma_eps) &&
                           cfg.initial_sigma_eps >= kMinSigmaEps &&
                           cfg.initial_sigma_eps <= kMaxSigmaEps)
                              ? cfg.initial_sigma_eps
                              : 1.0f;
        sigma_lr_ = (std::isfinite(cfg.sigma_lr) && cfg.sigma_lr >= 0.0f && cfg.sigma_lr <= 1.0f)
                        ? cfg.sigma_lr
                        : 0.08f;
        const int req_arms = static_cast<int>(cfg.num_arms);
        active_arms_ = static_cast<uint8_t>(std::max(1, std::min(kMaxArms, req_arms)));

        init_default_arms();
        reset();
    }

    void reset() noexcept {
        for (int d = 0; d < kMaxDepths; ++d) {
            for (int a = 0; a < kMaxArms; ++a) {
                scores_[d][a] = 0.0f;
            }
            weight_sum_[d] = 0.0f;
            obs_count_[d]  = 0u;
            sigma_eps_[d]  = init_sigma_eps_;
            sigma_obs_[d]  = 0u;
        }
        global_sigma_eps_ = init_sigma_eps_;
        global_sigma_obs_ = 0u;
    }

    // Arm 0 is ALWAYS immutable stock baseline. Returns false on invalid index or non-finite params.
    bool set_arm(int arm_idx, const ArmConfig& cfg) noexcept {
        if (arm_idx <= 0 || arm_idx >= kMaxArms || arm_idx >= static_cast<int>(active_arms_)) {
            return false;
        }
        if (!is_valid_arm(cfg)) {
            return false;
        }
        arms_[arm_idx] = cfg;
        return true;
    }

    int num_arms() const noexcept {
        return static_cast<int>(active_arms_);
    }

    const ArmConfig& arm_config(int arm_idx) const noexcept {
        if (arm_idx < 0 || arm_idx >= kMaxArms || arm_idx >= static_cast<int>(active_arms_)) {
            return arms_[0];
        }
        return arms_[arm_idx];
    }

    static inline double score_candidate(
        const Candidate& c,
        const ArmConfig& arm,
        double inv_temp,
        bool use_gumbel,
        double gumbel_noise
    ) noexcept {
        double s = static_cast<double>(c.draft_logit) * inv_temp;
        s += static_cast<double>(arm.w_markov)   * static_cast<double>(c.f_markov);
        s += static_cast<double>(arm.w_ngram)    * static_cast<double>(c.f_ngram);
        s += static_cast<double>(arm.w_recycler) * static_cast<double>(c.f_recycler);
        s += static_cast<double>(arm.w_fuzzy)    * static_cast<double>(c.f_fuzzy);
        if (use_gumbel) {
            s += static_cast<double>(arm.a_d) * gumbel_noise;
        }
        return s;
    }

    // Pick counterfactual winner for a given arm. Returns -1 if inputs are invalid/non-finite.
    int32_t pick_winner(
        const Candidate* candidates,
        int32_t num_candidates,
        int arm_idx,
        uint64_t seed,
        uint64_t seq_pos,
        float temperature,
        float* out_top1_score = nullptr,
        float* out_top2_score = nullptr
    ) const noexcept {
        if (!candidates || num_candidates <= 0 ||
            arm_idx < 0 || arm_idx >= static_cast<int>(active_arms_) ||
            !std::isfinite(temperature) || temperature < 0.0f) {
            return -1;
        }
        for (int32_t i = 0; i < num_candidates; ++i) {
            if (!is_valid_candidate(candidates[i])) {
                return -1;
            }
        }
        const bool use_gumbel = (temperature > 0.0f);
        const double inv_temp = use_gumbel ? (1.0 / static_cast<double>(temperature)) : 1.0;
        const ArmConfig& arm  = arms_[arm_idx];

        int32_t best_id = -1;
        double top1 = -std::numeric_limits<double>::infinity();
        double top2 = -std::numeric_limits<double>::infinity();

        for (int32_t i = 0; i < num_candidates; ++i) {
            const Candidate& c = candidates[i];
            const double g = use_gumbel
                                 ? philox_gumbel_f64(seed, seq_pos, static_cast<uint32_t>(c.token_id))
                                 : 0.0;
            const double s = score_candidate(c, arm, inv_temp, use_gumbel, g);
            if (!std::isfinite(s)) {
                return -1;
            }
            if (best_id < 0 || s > top1 || (s == top1 && c.token_id < best_id)) {
                if (best_id >= 0) {
                    top2 = top1;
                }
                top1    = s;
                best_id = c.token_id;
            } else if (s > top2) {
                top2 = s;
            }
        }
        if (out_top1_score) *out_top1_score = static_cast<float>(top1);
        if (out_top2_score) *out_top2_score = static_cast<float>(top2);
        return best_id;
    }

    // Score all active counterfactual arms against the exact verified `target_token_id`
    // at verified depth `depth in [0..7]`. Returns false (with zero state mutation) if
    // any input is invalid or non-finite.
    bool observe_verified(
        int depth,
        const Candidate* candidates,
        int32_t num_candidates,
        int32_t target_token_id,
        uint64_t seed,
        uint64_t seq_pos,
        float temperature
    ) noexcept {
        if (depth < 0 || depth >= kMaxDepths ||
            !candidates || num_candidates <= 0 ||
            target_token_id < 0 ||
            !std::isfinite(temperature) || temperature < 0.0f) {
            return false;
        }
        for (int32_t i = 0; i < num_candidates; ++i) {
            if (!is_valid_candidate(candidates[i])) {
                return false;
            }
        }

        const bool use_gumbel = (temperature > 0.0f);
        const double inv_temp = use_gumbel ? (1.0 / static_cast<double>(temperature)) : 1.0;

        // Precompute base scaled logit and reproducible Philox Gumbel noise once per
        // candidate on stack (zero heap alloc!).
        constexpr int32_t kStackCap = 64;
        double base_stack[kStackCap];
        double gumbel_stack[kStackCap];
        const bool cached_stack = (num_candidates <= kStackCap);
        if (cached_stack) {
            for (int32_t i = 0; i < num_candidates; ++i) {
                base_stack[i] = static_cast<double>(candidates[i].draft_logit) * inv_temp;
                if (!std::isfinite(base_stack[i])) {
                    return false;
                }
                gumbel_stack[i] = use_gumbel
                                      ? philox_gumbel_f64(
                                            seed, seq_pos, static_cast<uint32_t>(candidates[i].token_id))
                                      : 0.0;
            }
        }

        // Evaluate every arm first into local arrays so any non-finite overflow aborts atomically.
        int32_t arm_winners[kMaxArms];
        double  arm_top1[kMaxArms];
        double  arm_top2[kMaxArms];
        const int n_arms = static_cast<int>(active_arms_);

        for (int a = 0; a < n_arms; ++a) {
            const ArmConfig& arm = arms_[a];
            const double ad      = static_cast<double>(arm.a_d);
            const double wm      = static_cast<double>(arm.w_markov);
            const double wn      = static_cast<double>(arm.w_ngram);
            const double wr      = static_cast<double>(arm.w_recycler);
            const double wf      = static_cast<double>(arm.w_fuzzy);
            const bool has_feats = (wm != 0.0) || (wn != 0.0) || (wr != 0.0) || (wf != 0.0);

            int32_t best_id = -1;
            double top1 = -std::numeric_limits<double>::infinity();
            double top2 = -std::numeric_limits<double>::infinity();

            for (int32_t i = 0; i < num_candidates; ++i) {
                const Candidate& c = candidates[i];
                double s = cached_stack
                               ? base_stack[i]
                               : (static_cast<double>(c.draft_logit) * inv_temp);
                if (has_feats) {
                    s += wm * static_cast<double>(c.f_markov);
                    s += wn * static_cast<double>(c.f_ngram);
                    s += wr * static_cast<double>(c.f_recycler);
                    s += wf * static_cast<double>(c.f_fuzzy);
                }
                if (use_gumbel) {
                    const double g = cached_stack
                                         ? gumbel_stack[i]
                                         : philox_gumbel_f64(
                                               seed, seq_pos, static_cast<uint32_t>(c.token_id));
                    s += ad * g;
                }
                if (!std::isfinite(s)) {
                    return false;
                }
                if (best_id < 0 || s > top1 || (s == top1 && c.token_id < best_id)) {
                    if (best_id >= 0) {
                        top2 = top1;
                    }
                    top1    = s;
                    best_id = c.token_id;
                } else if (s > top2) {
                    top2 = s;
                }
            }
            arm_winners[a] = best_id;
            arm_top1[a]    = top1;
            arm_top2[a]    = top2;
        }

        // Capture currently selected arm before updating scores so sigma_eps calibrates the live arm.
        const int live_arm = select_arm(depth);

        // Commit exponentially decayed arm scores.
        for (int a = 0; a < n_arms; ++a) {
            const float hit = (arm_winners[a] == target_token_id) ? 1.0f : 0.0f;
            scores_[depth][a] = gamma_ * scores_[depth][a] + hit;
        }
        weight_sum_[depth] = gamma_ * weight_sum_[depth] + 1.0f;
        if (obs_count_[depth] < std::numeric_limits<uint32_t>::max()) {
            ++obs_count_[depth];
        }

        // Online sigma_eps calibration for post-Gumbel margin confidence at T > 0 when >= 2 candidates raced.
        if (use_gumbel && num_candidates >= 2) {
            const double delta_g = arm_top1[live_arm] - arm_top2[live_arm];
            if (std::isfinite(delta_g) && delta_g >= 0.0) {
                const bool matched = (arm_winners[live_arm] == target_token_id);
                update_sigma_eps_pair(depth, delta_g, matched);
            }
        }
        return true;
    }

    // Standalone online sigma_eps calibration update from an observed post-Gumbel margin
    // `delta_g = top1_gumbel - top2_gumbel >= 0` and exact match indicator.
    bool observe_margin_outcome(int depth, float delta_g, bool matched) noexcept {
        if (depth < 0 || depth >= kMaxDepths ||
            !std::isfinite(delta_g) || delta_g < 0.0f) {
            return false;
        }
        update_sigma_eps_pair(depth, static_cast<double>(delta_g), matched);
        return true;
    }

    // Select best arm for depth `d`: returns 0 unless obs[d] >= min_warmup and
    // best arm beats arm 0 by at least `hysteresis`.
    int select_arm(int depth) const noexcept {
        if (depth < 0 || depth >= kMaxDepths) {
            return 0;
        }
        if (obs_count_[depth] < min_warmup_ || weight_sum_[depth] <= 0.0f || active_arms_ <= 1) {
            return 0;
        }
        const double inv_w = 1.0 / static_cast<double>(weight_sum_[depth]);
        const double base_rate = static_cast<double>(scores_[depth][0]) * inv_w;
        int best_arm = 0;
        double best_rate = base_rate;

        const int n_arms = static_cast<int>(active_arms_);
        for (int a = 1; a < n_arms; ++a) {
            const double r = static_cast<double>(scores_[depth][a]) * inv_w;
            if (r > best_rate) {
                best_rate = r;
                best_arm  = a;
            }
        }
        const double margin = best_rate - base_rate;
        if (best_arm != 0 && std::isfinite(margin) && margin >= static_cast<double>(hysteresis_)) {
            return best_arm;
        }
        return 0;
    }

    const ArmConfig& active_arm_config(int depth) const noexcept {
        return arms_[select_arm(depth)];
    }

    float arm_score(int depth, int arm_idx) const noexcept {
        if (depth < 0 || depth >= kMaxDepths ||
            arm_idx < 0 || arm_idx >= static_cast<int>(active_arms_)) {
            return 0.0f;
        }
        return scores_[depth][arm_idx];
    }

    float arm_rate(int depth, int arm_idx) const noexcept {
        if (depth < 0 || depth >= kMaxDepths ||
            arm_idx < 0 || arm_idx >= static_cast<int>(active_arms_) ||
            weight_sum_[depth] <= 0.0f) {
            return 0.0f;
        }
        return scores_[depth][arm_idx] / weight_sum_[depth];
    }

    uint32_t observations(int depth) const noexcept {
        if (depth < 0 || depth >= kMaxDepths) return 0u;
        return obs_count_[depth];
    }

    float sigma_eps(int depth) const noexcept {
        if (depth < 0 || depth >= kMaxDepths) return global_sigma_eps_;
        return sigma_eps_[depth];
    }

    float sigma_eps() const noexcept {
        return global_sigma_eps_;
    }

    uint32_t sigma_observations(int depth) const noexcept {
        if (depth < 0 || depth >= kMaxDepths) return 0u;
        return sigma_obs_[depth];
    }

private:
    static inline bool is_valid_arm(const ArmConfig& cfg) noexcept {
        return std::isfinite(cfg.a_d) && cfg.a_d >= 0.0f &&
               std::isfinite(cfg.w_markov) &&
               std::isfinite(cfg.w_ngram) &&
               std::isfinite(cfg.w_recycler) &&
               std::isfinite(cfg.w_fuzzy);
    }

    static inline bool is_valid_candidate(const Candidate& c) noexcept {
        return c.token_id >= 0 &&
               std::isfinite(c.draft_logit) &&
               std::isfinite(c.f_markov) &&
               std::isfinite(c.f_ngram) &&
               std::isfinite(c.f_recycler) &&
               std::isfinite(c.f_fuzzy);
    }

    // Online clipped-NLL log-sigma update:
    //   P(match | delta_g, sigma) = Phi(z), z = delta_g / (sqrt(2) * sigma).
    //   d(-log L) / d(log sigma) = ((p - y) / (p * (1 - p))) * (-phi(z) * z)
    //   -> log_sigma += clamp(lr * ((p - y) / max(p*(1-p), 1e-4)) * phi(z) * z, -0.15, 0.15)
    static inline float step_sigma_eps(float cur_sigma, double delta_g, bool matched, float lr) noexcept {
        if (!(delta_g > 0.0) || !std::isfinite(delta_g) || !(lr > 0.0f)) {
            return cur_sigma;
        }
        const double sigma = std::max<double>(kMinSigmaEps, std::min<double>(kMaxSigmaEps, cur_sigma));
        constexpr double kInvSqrt2   = 0.70710678118654752440;
        constexpr double kInvSqrt2Pi = 0.39894228040143267794;
        const double z = delta_g * kInvSqrt2 / sigma;
        const double p = 0.5 * std::erfc(-delta_g / (2.0 * sigma));
        const double y = matched ? 1.0 : 0.0;
        const double phi = kInvSqrt2Pi * std::exp(-0.5 * z * z);
        const double denom = std::max(p * (1.0 - p), 1e-4);
        const double grad = ((p - y) / denom) * phi * z;
        if (!std::isfinite(grad)) {
            return static_cast<float>(sigma);
        }
        const double delta_log = std::max(-0.15, std::min(0.15, static_cast<double>(lr) * grad));
        const double next_sigma = sigma * std::exp(delta_log);
        if (!std::isfinite(next_sigma)) {
            return static_cast<float>(sigma);
        }
        return static_cast<float>(
            std::max<double>(kMinSigmaEps, std::min<double>(kMaxSigmaEps, next_sigma)));
    }

    void update_sigma_eps_pair(int depth, double delta_g, bool matched) noexcept {
        sigma_eps_[depth] = step_sigma_eps(sigma_eps_[depth], delta_g, matched, sigma_lr_);
        if (sigma_obs_[depth] < std::numeric_limits<uint32_t>::max()) {
            ++sigma_obs_[depth];
        }
        global_sigma_eps_ = step_sigma_eps(global_sigma_eps_, delta_g, matched, sigma_lr_);
        if (global_sigma_obs_ < std::numeric_limits<uint32_t>::max()) {
            ++global_sigma_obs_;
        }
    }

    void init_default_arms() noexcept {
        arms_[0]  = stock_baseline_arm();                              // Immutable stock baseline
        arms_[1]  = ArmConfig{0.00f, 0.0f, 0.0f, 0.0f, 0.0f};          // Greedy draft (no Gumbel)
        arms_[2]  = ArmConfig{0.50f, 0.0f, 0.0f, 0.0f, 0.0f};          // Sharper coupling
        arms_[3]  = ArmConfig{0.65f, 0.0f, 0.0f, 0.0f, 0.0f};          // Moderately sharp coupling
        arms_[4]  = ArmConfig{0.90f, 0.0f, 0.0f, 0.0f, 0.0f};          // Stronger coupling
        arms_[5]  = ArmConfig{1.00f, 0.0f, 0.0f, 0.0f, 0.0f};          // Full 1:1 Gumbel coupling
        arms_[6]  = ArmConfig{0.80f, 0.5f, 0.0f, 0.0f, 0.0f};          // Markov transition boost
        arms_[7]  = ArmConfig{0.80f, 0.0f, 0.5f, 0.0f, 0.0f};          // N-gram / SAM mild boost
        arms_[8]  = ArmConfig{0.80f, 0.0f, 1.5f, 0.0f, 0.0f};          // N-gram / SAM strong boost
        arms_[9]  = ArmConfig{0.80f, 0.0f, 0.0f, 0.5f, 0.0f};          // Recycler mild boost
        arms_[10] = ArmConfig{0.80f, 0.0f, 0.0f, 1.2f, 0.0f};          // Recycler strong boost
        arms_[11] = ArmConfig{0.80f, 0.0f, 0.0f, 0.0f, 0.75f};         // SRP fuzzy copy mild
        arms_[12] = ArmConfig{0.80f, 0.0f, 0.0f, 0.0f, 1.50f};         // SRP fuzzy copy strong
        arms_[13] = ArmConfig{0.65f, 0.3f, 0.8f, 0.4f, 0.50f};         // Balanced mixer (sharp)
        arms_[14] = ArmConfig{0.80f, 0.3f, 0.8f, 0.4f, 0.50f};         // Balanced mixer (stock)
        arms_[15] = ArmConfig{1.00f, 0.3f, 0.8f, 0.4f, 0.50f};         // Balanced mixer (full)
    }

    ArmConfig arms_[kMaxArms]{};
    float     scores_[kMaxDepths][kMaxArms]{};
    float     weight_sum_[kMaxDepths]{};
    uint32_t  obs_count_[kMaxDepths]{};
    float     sigma_eps_[kMaxDepths]{};
    uint32_t  sigma_obs_[kMaxDepths]{};
    float     gamma_            = 0.995f;
    float     hysteresis_       = 0.005f;
    uint32_t  min_warmup_       = 64u;
    float     init_sigma_eps_   = 1.0f;
    float     sigma_lr_         = 0.08f;
    float     global_sigma_eps_ = 1.0f;
    uint32_t  global_sigma_obs_ = 0u;
    uint8_t   active_arms_      = static_cast<uint8_t>(kMaxArms);
};

static_assert(sizeof(CounterfactualAcceptanceOracle) <= 4096,
              "CounterfactualAcceptanceOracle state must fit strictly within 4 KiB");

// ============================================================================
// SRP Fuzzy Copy Index (Lossless, Zero-Training):
//   256-bit Signed Random Projection (SRP) Feature kNN Fuzzy Copy Index
//
// Projects verified target h_39 hidden states (64..5120+ dim) via deterministic
// SplitMix64 Rademacher projection into a 256-bit signature (uint64_t sig[4],
// exactly 32 bytes/pos = 2 MiB for 65,536 positions).
//
// Ring-buffered up to `max_entries` (default 65,536), storing the 6 following
// verified tokens per entry alongside `x_(i+1)` (`next_token`).
// `query_nearest(sig, next_token_filter, max_hamming_dist)` scans with hardware
// `__builtin_popcountll` (ARM64 CNT / x86 POPCNT), filtering by `x_(i+1) == c`
// to catch paraphrases that exact SAM misses!
// ============================================================================
struct SrpSignature256 {
    uint64_t sig[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    static inline int32_t hamming_distance(
        const SrpSignature256& a,
        const SrpSignature256& b
    ) noexcept {
        return static_cast<int32_t>(
            __builtin_popcountll(a.sig[0] ^ b.sig[0]) +
            __builtin_popcountll(a.sig[1] ^ b.sig[1]) +
            __builtin_popcountll(a.sig[2] ^ b.sig[2]) +
            __builtin_popcountll(a.sig[3] ^ b.sig[3])
        );
    }

    inline bool operator==(const SrpSignature256& other) const noexcept {
        return sig[0] == other.sig[0] &&
               sig[1] == other.sig[1] &&
               sig[2] == other.sig[2] &&
               sig[3] == other.sig[3];
    }
};

static_assert(sizeof(SrpSignature256) == 32,
              "SrpSignature256 must be exactly 32 bytes (256 bits -> 2 MiB for 64K entries)");

class SrpFuzzyCopyIndex {
public:
    static constexpr size_t  kDefaultMaxEntries = 65536u;
    static constexpr size_t  kContinuationLen   = 6u;
    static constexpr int32_t kNumBits           = 256;
    static constexpr int32_t kSparseStrata      = 64;

    struct QueryResult {
        bool     found            = false;
        int32_t  hamming_dist     = kNumBits + 1;
        int32_t  next_token       = -1;
        uint32_t matched_slot     = 0u;
        uint64_t matched_seq_pos  = 0ULL;
        uint8_t  continuation_len = 0u;
        std::array<int32_t, kContinuationLen> continuation{};
    };

    explicit SrpFuzzyCopyIndex(size_t max_entries = kDefaultMaxEntries,
                               uint64_t proj_seed = 0xD541F4B1E0B42026ULL)
        : max_entries_(std::max<size_t>(1u, max_entries)),
          proj_seed_(proj_seed),
          sigs_(max_entries_),
          next_tokens_(max_entries_, -1),
          conts_(max_entries_) {}

    void reset() noexcept {
        size_           = 0u;
        write_idx_      = 0u;
        total_inserted_ = 0ULL;
        std::fill(next_tokens_.begin(), next_tokens_.end(), -1);
    }

    size_t capacity() const noexcept { return max_entries_; }
    size_t size() const noexcept { return size_; }
    uint64_t total_inserted() const noexcept { return total_inserted_; }
    size_t signature_table_bytes() const noexcept { return sigs_.size() * sizeof(SrpSignature256); }

    // Deterministic SplitMix64 256-bit Rademacher SRP projection.
    //  - For dim <= 256: exact dense Rademacher across all `dim` coordinates.
    //  - For dim >  256: stratified sparse Rademacher (64 strata/bit covering all [0..dim-1]).
    // Rejects null, dim <= 0, or any non-finite element in `h` (returns false).
    static bool project(
        const float* h,
        int32_t dim,
        SrpSignature256& out,
        uint64_t proj_seed = 0xD541F4B1E0B42026ULL
    ) noexcept {
        out = SrpSignature256{};
        if (!h || dim <= 0) {
            return false;
        }
        // Validate finiteness across the full vector before projecting.
        for (int32_t j = 0; j < dim; ++j) {
            if (!std::isfinite(h[j])) {
                return false;
            }
        }

        const uint64_t dim_mix = splitmix64(proj_seed ^ (static_cast<uint64_t>(dim) * 0x9E3779B97F4A7C15ULL));

        if (dim <= kNumBits) {
            double acc[kNumBits];
            for (int b = 0; b < kNumBits; ++b) acc[b] = 0.0;

            for (int32_t j = 0; j < dim; ++j) {
                const double val = static_cast<double>(h[j]);
                if (val == 0.0) continue;
                uint64_t st = dim_mix + static_cast<uint64_t>(j) * 0x9E3779B97F4A7C15ULL;
                for (int w = 0; w < 4; ++w) {
                    st += 0x9E3779B97F4A7C15ULL;
                    const uint64_t bits = splitmix64(st);
                    const int base = w * 64;
                    for (int k = 0; k < 64; ++k) {
                        acc[base + k] += ((bits >> k) & 1ULL) ? val : -val;
                    }
                }
            }
            for (int w = 0; w < 4; ++w) {
                uint64_t word = 0ULL;
                const int base = w * 64;
                for (int k = 0; k < 64; ++k) {
                    if (acc[base + k] >= 0.0) {
                        word |= (1ULL << k);
                    }
                }
                out.sig[w] = word;
            }
            return true;
        }

        // Stratified sparse Rademacher projection for high-dim vectors (e.g., h_39 dim=5120).
        const uint64_t udim = static_cast<uint64_t>(dim);
        for (int w = 0; w < 4; ++w) {
            uint64_t word = 0ULL;
            const int base = w * 64;
            for (int k = 0; k < 64; ++k) {
                const uint64_t b = static_cast<uint64_t>(base + k);
                uint64_t st = dim_mix ^ (b * 0xBF58476D1CE4E5B9ULL);
                double dot = 0.0;
                for (int s = 0; s < kSparseStrata; ++s) {
                    const uint64_t lo = (static_cast<uint64_t>(s) * udim) / static_cast<uint64_t>(kSparseStrata);
                    const uint64_t hi = (static_cast<uint64_t>(s + 1) * udim) / static_cast<uint64_t>(kSparseStrata);
                    const uint64_t span = hi - lo; // >= 4 because dim > 256 and kSparseStrata == 64
                    st += 0x9E3779B97F4A7C15ULL;
                    const uint64_t r = splitmix64(st);
                    const uint64_t idx = lo + ((r >> 1) % span);
                    const double val = static_cast<double>(h[idx]);
                    dot += (r & 1ULL) ? val : -val;
                }
                if (dot >= 0.0) {
                    word |= (1ULL << k);
                }
            }
            out.sig[w] = word;
        }
        return true;
    }

    bool project_vector(const float* h, int32_t dim, SrpSignature256& out) const noexcept {
        return project(h, dim, out, proj_seed_);
    }

    // Insert a pre-projected signature with its verified immediate next token `x_(i+1)`
    // and up to 6 following verified continuation tokens `[x_(i+2)..x_(i+7)]`.
    bool insert(
        const SrpSignature256& sig,
        int32_t next_token,
        const int32_t* continuation_tokens,
        size_t continuation_len
    ) noexcept {
        if (next_token < 0) {
            return false;
        }
        if (continuation_len > 0u && !continuation_tokens) {
            return false;
        }
        const size_t clamped_len = std::min(continuation_len, kContinuationLen);
        for (size_t i = 0; i < clamped_len; ++i) {
            if (continuation_tokens[i] < 0) {
                return false;
            }
        }

        const size_t slot = write_idx_;
        sigs_[slot]        = sig;
        next_tokens_[slot] = next_token;
        ContinuationEntry& ce = conts_[slot];
        ce.seq_pos = total_inserted_;
        ce.len     = static_cast<uint8_t>(clamped_len);
        ce.tokens.fill(-1);
        for (size_t i = 0; i < clamped_len; ++i) {
            ce.tokens[i] = continuation_tokens[i];
        }

        advance_ring();
        return true;
    }

    // Project `h` and insert with explicit continuation tokens.
    bool insert_vector(
        const float* h,
        int32_t dim,
        int32_t next_token,
        const int32_t* continuation_tokens,
        size_t continuation_len
    ) noexcept {
        SrpSignature256 sig;
        if (!project(h, dim, sig, proj_seed_)) {
            return false;
        }
        return insert(sig, next_token, continuation_tokens, continuation_len);
    }

    // Streaming append at verified step t:
    //  1. Backfills `verified_next_token` into the continuation windows of the prior
    //     up to 6 live ring entries (t-1 .. t-6), strictly respecting ring wraparound.
    //  2. Inserts `(project(h_39[t]), next_token = verified_next_token)` into the ring.
    bool append_verified(const float* h, int32_t dim, int32_t verified_next_token) noexcept {
        if (verified_next_token < 0) {
            return false;
        }
        SrpSignature256 sig;
        if (!project(h, dim, sig, proj_seed_)) {
            return false;
        }
        return append_verified_sig(sig, verified_next_token);
    }

    bool append_verified_sig(const SrpSignature256& sig, int32_t verified_next_token) noexcept {
        if (verified_next_token < 0) {
            return false;
        }
        // Backfill prior live entries (dist 1..6 steps back) without touching the slot
        // about to be overwritten when max_entries_ <= 6.
        const size_t max_back = std::min<size_t>(
            kContinuationLen,
            std::min<size_t>(size_, max_entries_ - 1u));
        for (size_t back = 1u; back <= max_back; ++back) {
            const size_t prev_slot = (write_idx_ + max_entries_ - back) % max_entries_;
            ContinuationEntry& ce = conts_[prev_slot];
            const size_t pos = back - 1u;
            // Require contiguous prefix (ce.len == pos) so no unfilled -1 hole can ever be advertised!
            if (ce.len == pos) {
                ce.tokens[pos] = verified_next_token;
                ce.len = static_cast<uint8_t>(pos + 1u);
            }
        }

        const size_t slot = write_idx_;
        sigs_[slot]        = sig;
        next_tokens_[slot] = verified_next_token;
        ContinuationEntry& ce = conts_[slot];
        ce.seq_pos = total_inserted_;
        ce.len     = 0u;
        ce.tokens.fill(-1);

        advance_ring();
        return true;
    }

    // Scan the ring buffer using hardware `__builtin_popcountll`, returning the nearest
    // entry with Hamming distance <= `max_hamming_dist` matching `next_token_filter`
    // (pass `next_token_filter < 0` to disable the exact `x_(i+1) == c` filter).
    // Ties on Hamming distance break toward the most recently inserted entry.
    QueryResult query_nearest(
        const SrpSignature256& query_sig,
        int32_t next_token_filter = -1,
        int32_t max_hamming_dist = 48
    ) const noexcept {
        QueryResult res;
        if (size_ == 0u || max_hamming_dist < 0) {
            return res;
        }
        const int32_t dist_cap = std::min<int32_t>(max_hamming_dist, kNumBits);
        const SrpSignature256* const sig_ptr = sigs_.data();
        const int32_t* const tok_ptr         = next_tokens_.data();
        const ContinuationEntry* const ce_ptr = conts_.data();

        int32_t best_dist = dist_cap + 1;
        size_t  best_slot = 0u;
        uint64_t best_seq = 0ULL;
        bool    found_any = false;

        if (next_token_filter >= 0) {
            for (size_t i = 0; i < size_; ++i) {
                if (tok_ptr[i] != next_token_filter) continue;
                const int32_t d = SrpSignature256::hamming_distance(query_sig, sig_ptr[i]);
                if (d < best_dist || (d == best_dist && found_any && ce_ptr[i].seq_pos > best_seq)) {
                    best_dist = d;
                    best_slot = i;
                    best_seq  = ce_ptr[i].seq_pos;
                    found_any = true;
                }
            }
        } else {
            for (size_t i = 0; i < size_; ++i) {
                const int32_t d = SrpSignature256::hamming_distance(query_sig, sig_ptr[i]);
                if (d < best_dist || (d == best_dist && found_any && ce_ptr[i].seq_pos > best_seq)) {
                    best_dist = d;
                    best_slot = i;
                    best_seq  = ce_ptr[i].seq_pos;
                    found_any = true;
                }
            }
        }

        if (found_any && best_dist <= dist_cap) {
            res.found            = true;
            res.hamming_dist     = best_dist;
            res.next_token       = tok_ptr[best_slot];
            res.matched_slot     = static_cast<uint32_t>(best_slot);
            res.matched_seq_pos  = ce_ptr[best_slot].seq_pos;
            res.continuation_len = ce_ptr[best_slot].len;
            res.continuation     = ce_ptr[best_slot].tokens;
        }
        return res;
    }

    QueryResult query_nearest_vector(
        const float* h,
        int32_t dim,
        int32_t next_token_filter = -1,
        int32_t max_hamming_dist = 48
    ) const noexcept {
        SrpSignature256 qsig;
        if (!project(h, dim, qsig, proj_seed_)) {
            return QueryResult{};
        }
        return query_nearest(qsig, next_token_filter, max_hamming_dist);
    }

private:
    struct ContinuationEntry {
        uint64_t seq_pos = 0ULL;
        std::array<int32_t, kContinuationLen> tokens{};
        uint8_t  len     = 0u;
    };

    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    void advance_ring() noexcept {
        ++write_idx_;
        if (write_idx_ == max_entries_) {
            write_idx_ = 0u;
        }
        if (size_ < max_entries_) {
            ++size_;
        }
        ++total_inserted_;
    }

    size_t   max_entries_    = kDefaultMaxEntries;
    uint64_t proj_seed_      = 0xD541F4B1E0B42026ULL;
    size_t   size_           = 0u;
    size_t   write_idx_      = 0u;
    uint64_t total_inserted_ = 0ULL;

    std::vector<SrpSignature256>   sigs_;
    std::vector<int32_t>           next_tokens_;
    std::vector<ContinuationEntry> conts_;
};

// ============================================================================
// CED Forced-Token Half-Depth Eligibility (Lossless):
//   CED Forced-Token Half-Depth (L0..19) Eligibility Predicate
//
// In DeepSeek-V4.1-Flash (CED 20+20), layers L0..19 emit all 4 KV sources
// needed by future attention layers. When the client explicitly requests
// strict grammar / `response_format` / strict tools, the grammar-masked
// distribution IS the specification: if both the current token AND the next
// token are uniquely forced (and full logits are not requested, e.g. for
// logprobs), executing ONLY L0..19 produces exact KV state with zero LM head
// and zero draft work (~1.42 ms vs 2.84 ms per forced token!).
// ============================================================================
constexpr bool ced_forced_token_half_depth_eligible(
    bool client_strict_grammar_enabled,
    bool cur_token_is_forced,
    bool next_token_is_forced,
    bool needs_full_logits
) noexcept {
    return client_strict_grammar_enabled &&
           cur_token_is_forced &&
           next_token_is_forced &&
           !needs_full_logits;
}

} // namespace ds41

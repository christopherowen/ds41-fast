#pragma once

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_dspark_diet_p20a.hpp"

namespace ds41::ytree_p28a {

// Host preflight for the fixed-price shared-Gumbel planner. Run after the
// cheap marginal trigger, before requesting a lockstep Markov rollout.
// Pass the *final* planning arrays and limits (including any suffix rows).
//
// Every feasible Y plan has a constant denominator and a nonnegative gain
// proportional to 1 + c0 or 1 + c0*(1+c1). Setting both probabilities to 1
// upper-bounds every such plan, even when it displaces a primary or sibling.
// The ordinary tree is evaluated first and wins ties. Reuse the same planner
// to preserve its Q24 rounding, survival calibration and exact row limits.
inline YTreeContTrigger prune_unselectable_continuation(
    YTreeContTrigger trigger,
    const gumbel_top8::C1BayesRenewalTreeController& ctrl,
    int k_avail, const double* primary, const double* second, const double* third,
    int max_forks, int max_rows, int min_k, const top16_bayes::RenewalCostUs& prices
) noexcept {
    if (!trigger.should_run) return trigger;
    constexpr double perfect[kMaxContSteps] = {1., 1.};
    const auto upper = ctrl.plan_ytree(
        k_avail, primary, second, third, trigger.fork_depth, trigger.num_cont,
        perfect, nullptr, max_forks, max_rows, min_k,
        prices.fork_us / 1000.f, prices.continuation_us / 1000.f, &prices);
    if (upper.fork_len[0] <= 1) return {};
    if (ctrl.markov.setup_us) {
        const auto plain = ctrl.plan(k_avail, primary, second, third, nullptr, max_forks,
                                     max_rows, min_k, -1.f, &prices);
        using Rate = top16_bayes::RenewalRate;
        auto paid = prices;
        paid.continuation_us = ctrl.markov.row_us;
        const auto us = paid.step_us(upper.K, upper.F, upper.fork_len[0] - 1) + ctrl.markov.setup_us;
        if (!c1_dink::better_tree(Rate::from(upper.expected_emit, us),
                Rate::from(plain.expected_emit, prices.step_us(plain.K, plain.F)), ctrl.hurdle)) return {};
    }
    return trigger;
}

// Fixed-price host planner for F=0..4. Each depth has up to two distinct
// alternatives. Missing/duplicate candidates must have zero probability.
struct MarkovTree {
    int available = 0;
    float primary[top16_bayes::kMaxTreeK]{};
    float second[top16_bayes::kMaxTreeK]{};
    float third[top16_bayes::kMaxTreeK]{};
    c1::TreeBudget budget{};
    top16_bayes::RenewalCostUs prices = c1_dink::ProseCost::prices(1200);
    YTreeForkContConfig config{};
    top16_bayes::RenewalRate hurdle{};

    static MarkovTree from_env() noexcept {
        MarkovTree tree;
        tree.budget.forks = gumbel_top8::env_c1_tree_max_forks(true, c1::TreeBudget::max_forks);
        tree.budget.min_k = gumbel_top8::env_c1_tree_min_k();
        tree.config = YTreeForkContConfig::from_env();
        tree.hurdle = global_rate();
        return tree;
    }

    c1_dink::MultiTreePlan plan(c1_dink::Rollout rollout = {}) const noexcept {
        const auto cost = MarkovCost::from(config);
        auto table = prices;
        table.continuation_us = cost.row_us;
        rollout.setup_us = cost.setup_us;
        return c1_dink::select_multibranch(std::clamp(available, 0, top16_bayes::kMaxTreeK),
            primary, second, third, budget, table, rollout, hurdle);
    }

    // Before generation compare every feasible perfect rollout to the best
    // *unpaid* tree. A losing perfect rollout cannot win with real probabilities.
    // Only the neural prefix exposes reusable base logits (no SAM/corpus tail).
    YTreeContTrigger preflight(int neural_k, const int* tokens, const int* alt) const noexcept {
        if (!config.enabled || !tokens || !alt || budget.forks <= 0) return {};
        const int k = std::min({available, neural_k, top16_bayes::kMaxTreeK});
        auto best = plan().rate;
        YTreeContTrigger out{};
        float reach = 1.f;
        for (int d = 0; d + 1 < k; ++d) {
            const float hit = reach * yt_clamp01(second[d]);
            reach *= yt_clamp01(primary[d]);
            if (hit <= config.min_trigger_ev || alt[d] < 0 || tokens[d] == alt[d]) continue;
            const int n = std::min({kMaxContSteps, config.max_fork_len - 1, k - d - 1});
            if (n <= 0) continue;
            const auto upper = plan({d, n, {1.f, 1.f}});
            if (upper.fork_len[0] > 1 && c1_dink::better_tree(upper.rate, best, hurdle)) {
                best = upper.rate;
                out = {true, d, alt[d], upper.fork_len[0] - 1, hit};
            }
        }
        return out;
    }
};

// Reuse gathered INT8 Markov-256 rows on the alternative prefix. The eight
// best corrected logits feed the same shared-Gumbel picker as primary drafts.
// The embedding belongs to the previous *branch* token, never the main chain.
// Input rows are disjoint. tail_lse covers tokens outside the gathered
// rows. Accumulate evictions as well so their probability stays in OTHER.
inline gumbel_top8::Top16PickResult pick_markov8(
    const dspark_diet_p20a::ShortlistCandI8* rows, int count,
    const float* embedding, float base_scale, float markov_scale, double tail_lse,
    uint64_t position, const SampleParams& sp, const gumbel_top8::Top8SwitchConfig& cfg,
    int depth = 0, float confidence = -1.f
) noexcept {
    using namespace gumbel_top8;
    if (!rows || !embedding || count <= 0) return {};
    constexpr int width = kTop8MaxCands;
    float values[width]{}, tmax = gt8_neg_inf_f32(), tsum = 0.f;
    int32_t ids[width];
    std::fill_n(ids, width, -1);
    const float inv_t = gt8_effective_inv_t(sp.temperature);
    lse_accum_scaled(tmax, tsum, static_cast<float>(tail_lse));
    for (int i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (row.tok_id < 0 || row.tok_id >= kVocabSize) continue;
        float dot = 0.f;
        for (int j = 0; j < dspark_diet_p20a::kShortlistMaxDim; ++j)
            dot += embedding[j] * row.mk_w[j];
        const float z = base_scale * row.base_logit + markov_scale * (dot * row.mk_scale);
        topk_lse_push_unique<width>(z, row.tok_id, inv_t, values, ids, tmax, tsum);
    }
    Top8Cand best[width]{};
    int n = 0;
    for (; n < width && ids[n] >= 0; ++n) best[n] = {values[n], ids[n]};
    return pick_top16_lse_from_cands(best, n, lse_finalize_scaled(tmax, tsum),
        sp.seed, position, sp, cfg, bverify::SpecVerifyMode::Gumbel, confidence, depth);
}

} // namespace ds41::ytree_p28a

// Small native bridge for audit_first_rejection_oracle.py. Use the actual host
// scorer and renewal planner, including their float rounding and tie breaks.
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_res16_adapter_p19e.hpp"

extern "C" int score_row(const char* record, uint64_t seed, double* probs, int* ids) {
    ds41::res16::TraceRecordHeaderV2 r;
    std::memcpy(&r, record, sizeof(r));
    auto noise = [&](int id) {
        return ds41::gumbel_top8::philox_ds41_gumbel_f64(seed, r.seq_pos, id);
    };
    // A recorded winner must also beat every competitor in the target Top-32.
    const double winner = r.target_y_logit + noise(r.target_tok);
    for (int i = 0; i < 32; ++i) {
        if (r.target_top_logits[i] + noise(r.target_top_ids[i]) > winner) return -1;
    }
    float g[16];
    double sum = 0;
    int index = -1;
    for (int i = 0; i < 16; ++i) {
        g[i] = static_cast<float>(noise(r.draft_top_ids[i]));
        sum += std::exp(double(r.draft_top_logits[i]) - r.draft_top_logits[0]);
        if (r.draft_top_ids[i] == r.target_tok) index = i;
    }
    const double top = r.draft_top_logits[0] + std::log(sum);
    const double full = std::max<double>(r.draft_lse, top);
    const double residual = full + std::log(-std::expm1(std::min(-1e-6, top - full)));
    const auto b = ds41::top16_bayes::score_top16_bayes(
        r.draft_top_logits, r.draft_top_ids, g, residual, full, r.conf_raw, r.depth_j);
    ids[0] = b.primary_id;
    ids[1] = b.fork1_id;
    probs[0] = b.pi_primary;
    probs[1] = b.pi_fork1;
    probs[2] = b.pi_fork2;
    if (index < 0) return 0;
    int rank = 1;
    for (int i = 0; i < 16; ++i) {
        if (b.pi[i] > b.pi[index] || (b.pi[i] == b.pi[index] && i < index)) ++rank;
    }
    return rank;
}

struct Step {
    double p[3][5];
    int primary[5], sibling[5];
    int k, rejected, rank;
    int planned_k, forks, caught, y_root, cost_us;
};

// Replay the static BINV cost model with independent causal EMA per prompt.
// rank2_odds reweights a near-tied sibling among non-primary outcomes only.
extern "C" void replay(Step* steps, int count, const float* odds, float rank2_odds, int max_forks) {
    ds41::gumbel_top8::C1BayesRenewalTreeController ctrl;
    ds41::StaticSpecCostTable cost;
    float ms[9];
    cost.fill_ms_by_m(ms);
    ctrl.joint.enabled = odds != nullptr;
    if (odds) std::copy_n(odds, 5, ctrl.joint.odds);
    for (int i = 0; i < count; ++i) {
        auto& step = steps[i];
        double p[3][5]{};
        for (int d = 0; d < step.k; ++d) {
            for (int r = 0; r < 3; ++r) p[r][d] = step.p[r][d];
            const float miss = 1.0f - p[0][d];
            if (rank2_odds != 1 && 2 * p[1][d] >= p[0][d] && miss > 0) {
                const float scale = miss / (miss + (rank2_odds - 1) * p[1][d]);
                p[1][d] *= rank2_odds * scale;
                p[2][d] *= scale;
            }
        }
        const auto plan = ctrl.plan_ytree(
            step.k, p[0], p[1], p[2], -1, 0, nullptr, ms, max_forks, 8, 1, cost.fork_row_ms);
        step.planned_k = plan.K;
        step.forks = plan.F;
        step.caught = 0;
        for (int f = 0; f < plan.F; ++f) {
            if (plan.fork_depth[f] == step.rejected && plan.fork_rank[f] + 1 == step.rank)
                step.caught = 1;
        }
        // Only the root of a potential continuation is observable in TRC2.
        const ds41::ytree_p28a::YTreeForkContConfig cfg{};
        const auto trigger = ds41::ytree_p28a::check_ytree_cont_trigger(
            step.k, step.p[0], step.p[1], step.primary, step.sibling, ctrl.lambda_ema(),
            cfg.effective_cont_row_ms(cost.fork_row_ms), 8, cfg);
        step.y_root = trigger.should_run && trigger.fork_depth == step.rejected && step.rank == 2;
        const int tokens = 1 + std::min(plan.K, step.rejected) + step.caught;
        const double elapsed = cost.step_ms(1 + plan.K, plan.F);
        step.cost_us = static_cast<int>(std::lround(1000 * elapsed));
        ctrl.observe_step(tokens, elapsed, 1 + plan.K, plan.F);
    }
}

extern "C" int check_model(const float* refit, int enabled) {
    const ds41::joint_survival::Model model{};
    return model.enabled == (enabled != 0) &&
           std::equal(refit, refit + 5, model.odds, [](float a, float b) {
               return std::abs(a - b) < 1e-6f;
           });
}

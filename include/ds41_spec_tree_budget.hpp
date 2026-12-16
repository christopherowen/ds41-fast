#pragma once

#include "ds41_c1_dinkelbach.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_dspark_b2_adapter.hpp"

namespace ds41::p36c {

// Credit in tenths of a primary row. All positive K steps, including any
// post-planner SAM extension, must debit the same request's account. No
// credit for K=0 (bench_full_suite excludes those steps). No time inputs.
struct PrimaryBudget {
    int64_t credit = 0;

    int limit() const noexcept { return static_cast<int>(std::min<int64_t>(7, (credit + 37) / 10)); }

    void commit(int k) noexcept {
        if (k > 0) credit += 37 - 10*k;
    }
};

inline StaticSpecCostTable prose_cost_from_env() noexcept {
    using Price = c1_dink::ProseCost;
    auto t = StaticSpecCostTable::from_env();
    t.base_step_ms = c1_dink::detail::parse_env_double("DS41_C1_TREE_FLOOR_MS", Price::floor_ms, 1., 200.);
    t.per_row_ms = c1_dink::detail::parse_env_double("DS41_C1_TREE_ROW_MS", Price::primary_ms, .1, 20.);
    t.fork_row_ms = c1_dink::detail::parse_env_double("DS41_C1_TREE_FORK_MS", Price::fork_ms, .05, 20.);
    return t;
}

struct TreePolicy {
    bool calibrate = true;
    bool budget = true;
    bool prose = true;
    StaticSpecCostTable cost{};

    static TreePolicy from_env() noexcept {
        using c1_dink::detail::parse_env_bool;
        return {parse_env_bool("DS41_B2_TREE_CAL", true),
                parse_env_bool("DS41_B2_TREE_BUDGET", true),
                parse_env_bool("DS41_C1_TREE_PROSE_COST", true), prose_cost_from_env()};
    }

    bool use_budget(bool b2_step, int min_k) const noexcept {
        // Respect explicit operator floors that make the 3.7 target impossible.
        return b2_step && budget && min_k <= 3;
    }

    uint64_t digest(uint64_t legacy, double continuation_ms) const noexcept {
        uint64_t h = (legacy ^ 36u) * 1099511628211ULL;
        h = (h ^ (calibrate | (budget << 1) | (prose << 2))) * 1099511628211ULL;
        return (h ^ cost.tree_cost_digest(true, continuation_ms)) * 1099511628211ULL;
    }
};

} // namespace ds41::p36c

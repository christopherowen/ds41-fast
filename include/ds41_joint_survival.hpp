#pragma once

#include <algorithm>
#include <cstdlib>

namespace ds41::joint_survival {

// Pass 29E. Joint CV improved the pooled rate but regressed on folds 0 and 2.
// Read once per controller. The explicit opt-in is for replay and experiments.
inline constexpr bool kDefaultEnabled = false;

struct Model {
    bool enabled = kDefaultEnabled;
    // exp(regularized logit intercept), full-data refit from
    // tools/audit_first_rejection_oracle.py. No correction at d=0 or d>=5.
    float odds[5] = {1.f, 1.08262012f, 1.09266299f, 1.13405065f, 1.19488462f};

    static Model from_env() noexcept {
        Model model{};
        const char* v = std::getenv("DS41_JOINT_PREFIX_SURVIVAL");
        if (v && *v) model.enabled = std::atoi(v) != 0;
        return model;
    }

    // Inputs are the controller's clamped local copies. Convert marginals to
    // P(hit_j | prefix, features). Both tree selectors already multiply these
    // conditionals to get S_j and price sibling branches with S_{j-1}.
    // Tilt the primary vs all alternatives (including OTHER) jointly, leaving
    // sibling ratios unchanged. Never change token identities or target scores.
    void apply(int k, float* primary, float* second, float* third) const noexcept {
        if (!enabled) return;
        for (int j = 1; j < std::min(k, 5); ++j) {
            const float p = primary[j];
            const float weighted = p * odds[j];
            const float norm = (1.0f - p) + weighted;
            primary[j] = weighted / norm;
            second[j] /= norm;
            third[j] /= norm;
        }
    }
};

} // namespace ds41::joint_survival

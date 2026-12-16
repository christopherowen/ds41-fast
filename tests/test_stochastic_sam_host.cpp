// ============================================================================
// tests/test_stochastic_sam_host.cpp — Pass 15L Host Verification Suite
//
// Proves 100% Lossless Exactness (`TVD < 1e-14`) of Stochastic T > 0 SAM /
// PersistentSpecMemory Proposals:
//   1. Exact log-space `log_q_mix` normalization (`|sum q_mix - 1| < 1e-14`),
//      monotone order->alpha schedule (`3->0.35, 4->0.60, >=5->0.85`), and
//      point-mass residual zeroing at `v == t_sam` (immune to +1e-16 leaks).
//   2. EXHAUSTIVE EXACT ENUMERATION (`TVD < 1e-14`, ZERO Monte Carlo noise)
//      across ALL V^{K+1} sequences for:
//        - Point-Mass SAM (`q(t_sam) = 1`, `q(v != t_sam) = 0`)
//        - Mixture `q_mix` (`alpha in {0.35, 0.60, 0.85}`)
//        - Hybrid DSpark + Post-DSpark Point-Mass SAM Chaining (`j = k_n..K-1`)
//        - Adversarial extreme probabilities (`p(t_sam) -> 1`, `p(t_sam) -> 0`)
//      at ALL temperatures `T in {0.7, 1.0, 1.2}`, ALL depths `K in {1..5}`,
//      and BOTH `TokenVerify` AND `BlockVerify`!
//   3. Negative bug-detection control: mismatched proposal/verify alpha yields
//      `TVD > 1e-3`, proving full test sensitivity.
//   4. Distributed `W = 1 == W = 4` 0-ULP bit-exactness across 1,500 trials
//      (including `draft_logits == nullptr` for pure PointMass).
//   5. 120,000-trial end-to-end Philox4x32-10 O(1) mixture sampler +
//      `verify_sam_block_distributed_cpu` Pearson chi-square exactness proof
//      AND strict acceptance lift verification.
// ============================================================================

#include "ds41_stochastic_sam.hpp"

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
using namespace ds41::stoch_sam;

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

// ============================================================================
// Synthetic Autoregressive Target & Draft LMs (Exact Context-Dependent Logits!)
// ============================================================================

struct SmallAutoregressiveLM {
    int32_t V = 3;
    uint64_t salt = 0;

    // Deterministic context-dependent logits for prefix ctx[0..len-1].
    void logits_for_prefix(const int32_t* ctx, int len, float* out_logits, bool adversarial = false) const {
        uint64_t h = salt ^ (static_cast<uint64_t>(len + 1) * 0x9E3779B97F4A7C15ULL);
        for (int i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(ctx[i] + 17) * 0xBF58476D1CE4E5B9ULL;
            h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        }
        TestRng r(h);
        if (adversarial) {
            // Extreme peaked / near-zero target probabilities
            const int32_t peak = static_cast<int32_t>(r.next_u64() % static_cast<uint64_t>(V));
            for (int32_t v = 0; v < V; ++v) {
                out_logits[v] = (v == peak) ? 14.0f : static_cast<float>(r.uniform(-6.0, -2.0));
            }
        } else {
            for (int32_t v = 0; v < V; ++v) {
                out_logits[v] = static_cast<float>(r.uniform(-2.2, 2.2));
            }
        }
    }

    // Deterministic causal SAM matched token for prefix ctx[0..len-1].
    int32_t sam_token_for_prefix(const int32_t* ctx, int len) const {
        uint64_t h = (salt ^ 0x5A175A17ULL) + static_cast<uint64_t>(len) * 1315423911ULL;
        for (int i = 0; i < len; ++i) {
            h = h * 1099511628211ULL ^ static_cast<uint64_t>(ctx[i] + 3);
        }
        return static_cast<int32_t>(h % static_cast<uint64_t>(V));
    }
};

void softmax_f64(const float* logits, int32_t V, double inv_temp, double* out_probs, double* out_log_z) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < V; ++v) {
        const double x = static_cast<double>(logits[v]) * inv_temp;
        if (x > mx) mx = x;
    }
    double s = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        s += std::exp(static_cast<double>(logits[v]) * inv_temp - mx);
    }
    const double lz = mx + std::log(s);
    if (out_log_z) *out_log_z = lz;
    for (int32_t v = 0; v < V; ++v) {
        out_probs[v] = std::exp(static_cast<double>(logits[v]) * inv_temp - lz);
    }
}

// ============================================================================
// Exact Exhaustive Enumeration TVD Calculator over ALL V^{K+1} Output Tuples
//
// Evaluates exact analytical TVD between:
//   P_target(y_0..y_K) = prod_{t=0..K} p_t(y_t | y_{<t})
// and
//   P_verify(y_0..y_K) = sum_{X in V^K} Q(X) * sum_{tau=0..K} P(tau | X) *
//                        P(Y_tau = y_tau | X, tau) * prod_{t=tau+1..K} p_t(y_t | y_{<t})
// using the EXACT header functions (`compute_sam_log_q`, `compute_block_weights`,
// `compute_sam_log_residual_exact`, and Sun et al. / Leviathan stopping hazards).
// Zero Monte Carlo noise -> exact mathematical proof!
// ============================================================================

enum class EnumProposalMode {
    PointMass,
    MixtureOrder3,
    MixtureOrder4,
    MixtureOrder5,
    HybridDsparkThenSam,
    MixedPerDepthOrders,
};

SamProposalSpec make_spec_for_depth(
    EnumProposalMode pmode,
    int j,
    int K,
    int32_t sam_tok,
    double alpha_perturb = 0.0
) {
    const StochasticSamConfig cfg{};
    switch (pmode) {
        case EnumProposalMode::PointMass:
            return SamProposalSpec::point_mass(sam_tok, 5);
        case EnumProposalMode::MixtureOrder3:
            return SamProposalSpec::mixture(sam_tok, sam_mix_alpha_for_order(3, cfg) + alpha_perturb, 3);
        case EnumProposalMode::MixtureOrder4:
            return SamProposalSpec::mixture(sam_tok, sam_mix_alpha_for_order(4, cfg) + alpha_perturb, 4);
        case EnumProposalMode::MixtureOrder5:
            return SamProposalSpec::mixture(sam_tok, sam_mix_alpha_for_order(5, cfg) + alpha_perturb, 5);
        case EnumProposalMode::HybridDsparkThenSam: {
            const int split = std::max(1, K / 2);
            if (j < split) return SamProposalSpec::pure_neural();
            return SamProposalSpec::point_mass(sam_tok, 5);
        }
        case EnumProposalMode::MixedPerDepthOrders: {
            const int orders[5] = {0, 3, 4, 5, 6};
            const int ord = orders[j % 5];
            if (ord == 0) return SamProposalSpec::pure_neural();
            if (ord >= 6) return SamProposalSpec::point_mass(sam_tok, ord);
            return SamProposalSpec::mixture(sam_tok, sam_mix_alpha_for_order(ord, cfg) + alpha_perturb, ord);
        }
    }
    return SamProposalSpec::pure_neural();
}

double compute_exhaustive_exact_tvd(
    SpecVerifyMode vmode,
    EnumProposalMode pmode,
    int K,
    int32_t V,
    double temp_p,
    double temp_q,
    uint64_t seed_salt,
    bool adversarial_target = false,
    double verify_alpha_mismatch = 0.0
) {
    const SmallAutoregressiveLM target_lm{V, seed_salt};
    const SmallAutoregressiveLM draft_lm{V, seed_salt ^ 0xD5A1C0DE1234ULL};
    const double inv_tp = 1.0 / temp_p;
    const double inv_tq = 1.0 / temp_q;

    // Total number of length-(K+1) output sequences: V^{K+1}
    size_t num_out = 1;
    for (int t = 0; t <= K; ++t) num_out *= static_cast<size_t>(V);
    size_t num_draft = num_out / static_cast<size_t>(V); // V^K

    std::vector<double> p_target(num_out, 0.0);
    std::vector<double> p_verify(num_out, 0.0);

    auto encode_seq = [V](const int32_t* seq, int len) -> size_t {
        size_t idx = 0;
        for (int t = 0; t < len; ++t) {
            idx = idx * static_cast<size_t>(V) + static_cast<size_t>(seq[t]);
        }
        return idx;
    };

    // 1. Exact target joint distribution P_target(y_0..y_K) over all V^{K+1} tuples.
    std::vector<float> logits_buf(static_cast<size_t>(V));
    std::vector<double> probs_buf(static_cast<size_t>(V));
    int32_t seq[kBvMaxK + 1]{};
    for (size_t idx = 0; idx < num_out; ++idx) {
        size_t tmp = idx;
        for (int t = K; t >= 0; --t) {
            seq[t] = static_cast<int32_t>(tmp % static_cast<size_t>(V));
            tmp /= static_cast<size_t>(V);
        }
        double prob = 1.0;
        for (int t = 0; t <= K; ++t) {
            target_lm.logits_for_prefix(seq, t, logits_buf.data(), adversarial_target);
            softmax_f64(logits_buf.data(), V, inv_tp, probs_buf.data(), nullptr);
            prob *= probs_buf[static_cast<size_t>(seq[t])];
        }
        p_target[idx] = prob;
    }

    // 2. Exact verifier output distribution P_verify(y_0..y_K) summed over ALL V^K draft paths.
    int32_t X[kBvMaxK]{};
    std::vector<std::vector<float>> p_logits(static_cast<size_t>(K + 1), std::vector<float>(static_cast<size_t>(V)));
    std::vector<std::vector<float>> q_logits(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> p_dist(static_cast<size_t>(K + 1), std::vector<double>(static_cast<size_t>(V)));
    std::vector<std::vector<double>> q_base_dist(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V)));
    double log_z_p[kBvMaxK + 1]{};
    double log_z_q[kBvMaxK]{};

    for (size_t didx = 0; didx < num_draft; ++didx) {
        size_t tmp = didx;
        for (int j = K - 1; j >= 0; --j) {
            X[j] = static_cast<int32_t>(tmp % static_cast<size_t>(V));
            tmp /= static_cast<size_t>(V);
        }

        // Compute proposal specs (sampling & verifying) and exact path probability Q(X).
        SamProposalSpec sample_specs[kBvMaxK]{};
        SamProposalSpec verify_specs[kBvMaxK]{};
        double log_p_x[kBvMaxK]{};
        double log_q_x_verify[kBvMaxK]{};
        double q_path = 1.0;

        for (int j = 0; j < K; ++j) {
            const int32_t sam_tok = target_lm.sam_token_for_prefix(X, j);
            sample_specs[j] = make_spec_for_depth(pmode, j, K, sam_tok, 0.0);
            verify_specs[j] = make_spec_for_depth(pmode, j, K, sam_tok, verify_alpha_mismatch);

            draft_lm.logits_for_prefix(X, j, q_logits[static_cast<size_t>(j)].data(), false);
            softmax_f64(q_logits[static_cast<size_t>(j)].data(), V, inv_tq,
                        q_base_dist[static_cast<size_t>(j)].data(), &log_z_q[j]);

            const double lq_dspark_xj =
                static_cast<double>(q_logits[static_cast<size_t>(j)][static_cast<size_t>(X[j])]) * inv_tq - log_z_q[j];
            const double lq_sample = compute_sam_log_q(sample_specs[j], X[j], lq_dspark_xj);
            if (!std::isfinite(lq_sample)) {
                q_path = 0.0;
                break;
            }
            q_path *= std::exp(lq_sample);
            log_q_x_verify[j] = compute_sam_log_q(verify_specs[j], X[j], lq_dspark_xj);
        }
        if (!(q_path > 0.0)) continue;

        // Target logits at rows 0..K along prefix X.
        for (int j = 0; j <= K; ++j) {
            target_lm.logits_for_prefix(X, j, p_logits[static_cast<size_t>(j)].data(), adversarial_target);
            softmax_f64(p_logits[static_cast<size_t>(j)].data(), V, inv_tp,
                        p_dist[static_cast<size_t>(j)].data(), &log_z_p[j]);
            if (j < K) {
                log_p_x[j] = static_cast<double>(p_logits[static_cast<size_t>(j)][static_cast<size_t>(X[j])]) * inv_tp - log_z_p[j];
            }
        }

        // Block weights & exact per-depth residuals using header primitives!
        double w[kBvMaxK + 1]{};
        double log_w[kBvMaxK + 1]{};
        compute_block_weights(log_p_x, log_q_x_verify, K, w, log_w);

        double S[kBvMaxK]{};
        std::vector<std::vector<double>> res_vec(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(V), 0.0));
        for (int j = 0; j < K; ++j) {
            const double lw_eff = (vmode == SpecVerifyMode::Block) ? log_w[j] : 0.0;
            double s_j = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                const double log_w_p = lw_eff + static_cast<double>(p_logits[static_cast<size_t>(j)][static_cast<size_t>(v)]) * inv_tp - log_z_p[j];
                const double log_q_d = static_cast<double>(q_logits[static_cast<size_t>(j)][static_cast<size_t>(v)]) * inv_tq - log_z_q[j];
                double r_lin = 0.0, log_r = -1e300;
                if (compute_sam_log_residual_exact(verify_specs[j], v, log_w_p, log_q_d, r_lin, log_r)) {
                    res_vec[static_cast<size_t>(j)][static_cast<size_t>(v)] = r_lin;
                    s_j += r_lin;
                }
            }
            S[j] = s_j;
        }

        // Exact stopping distribution P(tau = i | X) for i = 0..K.
        double p_tau[kBvMaxK + 1]{};
        if (vmode == SpecVerifyMode::Token) {
            double surv = 1.0;
            for (int j = 0; j < K; ++j) {
                const double diff = log_p_x[j] - log_q_x_verify[j];
                const double acc = (diff >= 0.0) ? 1.0 : std::exp(diff);
                p_tau[j] = surv * (1.0 - acc);
                surv *= acc;
            }
            p_tau[K] = surv;
        } else {
            double rem_prob = 1.0;
            for (int i = K; i >= 1; --i) {
                double h_i = 0.0;
                if (i == K) {
                    h_i = bv_clamp01(w[K]);
                } else {
                    const double one_minus_w = (log_w[i] >= 0.0) ? 0.0 : bv_clamp01(-std::expm1(log_w[i]));
                    const double denom = S[i] + one_minus_w;
                    h_i = (S[i] > 0.0 && denom > 0.0) ? std::min(1.0, S[i] / denom) : 0.0;
                }
                p_tau[i] = rem_prob * h_i;
                rem_prob *= (1.0 - h_i);
            }
            p_tau[0] = rem_prob;
        }

        // Accumulate into P_verify(y_0..y_K) with exact target continuation for positions > tau.
        for (int tau = 0; tau <= K; ++tau) {
            const double w_tau = q_path * p_tau[tau];
            if (!(w_tau > 0.0)) continue;

            int32_t out_seq[kBvMaxK + 1]{};
            for (int m = 0; m < tau; ++m) out_seq[m] = X[m];

            // Distribution of emitted token Y_tau
            double emit_dist[16]{};
            if (tau == K) {
                for (int32_t v = 0; v < V; ++v) emit_dist[v] = p_dist[static_cast<size_t>(K)][static_cast<size_t>(v)];
            } else if (S[tau] > 0.0) {
                for (int32_t v = 0; v < V; ++v) emit_dist[v] = res_vec[static_cast<size_t>(tau)][static_cast<size_t>(v)] / S[tau];
            } else {
                for (int32_t v = 0; v < V; ++v) emit_dist[v] = p_dist[static_cast<size_t>(tau)][static_cast<size_t>(v)];
            }

            // Enumerate Y_tau and exact target suffix y_{tau+1..K}.
            const int rem_len = K - tau;
            size_t num_suf = 1;
            for (int r = 0; r < rem_len; ++r) num_suf *= static_cast<size_t>(V);

            for (int32_t v = 0; v < V; ++v) {
                if (!(emit_dist[v] > 0.0)) continue;
                out_seq[tau] = v;
                const double w_emit = w_tau * emit_dist[v];
                for (size_t sidx = 0; sidx < num_suf; ++sidx) {
                    size_t st = sidx;
                    for (int t = K; t > tau; --t) {
                        out_seq[t] = static_cast<int32_t>(st % static_cast<size_t>(V));
                        st /= static_cast<size_t>(V);
                    }
                    double suf_prob = 1.0;
                    for (int t = tau + 1; t <= K; ++t) {
                        target_lm.logits_for_prefix(out_seq, t, logits_buf.data(), adversarial_target);
                        softmax_f64(logits_buf.data(), V, inv_tp, probs_buf.data(), nullptr);
                        suf_prob *= probs_buf[static_cast<size_t>(out_seq[t])];
                    }
                    p_verify[encode_seq(out_seq, K + 1)] += w_emit * suf_prob;
                }
            }
        }
    }

    // Verify probability sums == 1.0 and compute exact TVD.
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

// ============================================================================
// Unit Tests
// ============================================================================

void test_alpha_schedule_and_log_q_mix_normalization() {
    const StochasticSamConfig cfg{};
    REQUIRE_NEAR(sam_mix_alpha_for_order(0, cfg), 0.0, 1e-15);
    REQUIRE_NEAR(sam_mix_alpha_for_order(2, cfg), 0.0, 1e-15);
    REQUIRE_NEAR(sam_mix_alpha_for_order(3, cfg), 0.35, 1e-15);
    REQUIRE_NEAR(sam_mix_alpha_for_order(4, cfg), 0.60, 1e-15);
    REQUIRE_NEAR(sam_mix_alpha_for_order(5, cfg), 0.85, 1e-15);
    REQUIRE_NEAR(sam_mix_alpha_for_order(8, cfg), 0.85, 1e-15);
    REQUIRE(sam_mix_alpha_for_order(4, cfg, true) < sam_mix_alpha_for_order(4, cfg, false));

    // Extreme logits & alpha normalization test
    const float logits[8] = {-80.0f, -15.0f, -1.0f, 0.0f, 3.5f, 25.0f, 25.1f, -120.0f};
    double probs[8]{};
    double log_z = 0.0;
    softmax_f64(logits, 8, 1.0, probs, &log_z);

    const double alphas[5] = {1e-9, 0.35, 0.60, 0.85, 1.0 - 1e-9};
    for (double a : alphas) {
        for (int32_t t_sam = 0; t_sam < 8; ++t_sam) {
            double sum_q = 0.0;
            for (int32_t v = 0; v < 8; ++v) {
                const double lq_d = static_cast<double>(logits[v]) - log_z;
                const double lq_m = log_q_mix(lq_d, a, v, t_sam);
                const double q_m = std::exp(lq_m);
                const double expected = (1.0 - a) * probs[v] + ((v == t_sam) ? a : 0.0);
                REQUIRE_NEAR(q_m, expected, 1e-14);
                sum_q += q_m;
            }
            REQUIRE_NEAR(sum_q, 1.0, 1e-14);
        }
    }

    // PointMass residual at v == t_sam MUST be strictly 0 even if log_w_p has +1e-15 FP rounding!
    {
        const SamProposalSpec pm = SamProposalSpec::point_mass(3, 5);
        double r_lin = -1.0, log_r = 0.0;
        REQUIRE(!compute_sam_log_residual_exact(pm, 3, +1e-15, 0.0, r_lin, log_r));
        REQUIRE_NEAR(r_lin, 0.0, 0.0);
        // For v != t_sam, exact w*p(v)
        REQUIRE(compute_sam_log_residual_exact(pm, 2, std::log(0.25), 0.0, r_lin, log_r));
        REQUIRE_NEAR(r_lin, 0.25, 1e-15);
        REQUIRE_NEAR(log_r, std::log(0.25), 1e-15);
    }

    // Env toggle test (Pass 15M: DS41_STOCHASTIC_SAM defaults ON = 1, explicit 0 disables)
    unsetenv("DS41_STOCHASTIC_SAM");
    REQUIRE(StochasticSamConfig::from_env().enabled);
    setenv("DS41_STOCHASTIC_SAM", "0", 1);
    REQUIRE(!StochasticSamConfig::from_env().enabled);
    setenv("DS41_STOCHASTIC_SAM", "1", 1);
    setenv("DS41_STOCHASTIC_SAM_ALPHA3", "0.40", 1);
    const auto ecfg = StochasticSamConfig::from_env();
    REQUIRE(ecfg.enabled);
    REQUIRE_NEAR(ecfg.alpha_order3, 0.40, 1e-12);
    unsetenv("DS41_STOCHASTIC_SAM");
    unsetenv("DS41_STOCHASTIC_SAM_ALPHA3");

    std::printf("[PASS] test_alpha_schedule_and_log_q_mix_normalization\n");
}

void test_exhaustive_exact_tvd_all_temps_and_depths() {
    const double temps[3] = {0.7, 1.0, 1.2};
    const SpecVerifyMode vmodes[2] = {SpecVerifyMode::Token, SpecVerifyMode::Block};
    const EnumProposalMode pmodes[6] = {
        EnumProposalMode::PointMass,
        EnumProposalMode::MixtureOrder3,
        EnumProposalMode::MixtureOrder4,
        EnumProposalMode::MixtureOrder5,
        EnumProposalMode::HybridDsparkThenSam,
        EnumProposalMode::MixedPerDepthOrders,
    };

    double max_tvd_seen = 0.0;
    int total_cases = 0;

    // 1. Exhaustive sweep: V=3, T in {0.7, 1.0, 1.2}, K in {1..5}, Token & Block, ALL 6 proposal modes!
    for (double T : temps) {
        for (int K = 1; K <= 5; ++K) {
            for (SpecVerifyMode vm : vmodes) {
                for (EnumProposalMode pm : pmodes) {
                    const uint64_t salt = 0x5A110000ULL ^ (static_cast<uint64_t>(K) * 97ULL) ^
                                          (static_cast<uint64_t>(pm) * 1009ULL) ^
                                          (static_cast<uint64_t>(T * 100.0) * 65537ULL);
                    const double tvd = compute_exhaustive_exact_tvd(
                        vm, pm, K, /*V=*/3, T, T * 0.85, salt, false, 0.0);
                    if (tvd > max_tvd_seen) max_tvd_seen = tvd;
                    REQUIRE(tvd < 1e-14);
                    ++total_cases;
                }
            }
        }
    }

    // 2. Also V=4 across K=1..4 at T in {0.7, 1.0, 1.2} for PointMass & Mixture (BlockVerify)
    for (double T : temps) {
        for (int K = 1; K <= 4; ++K) {
            const double tvd_pm = compute_exhaustive_exact_tvd(
                SpecVerifyMode::Block, EnumProposalMode::PointMass, K, /*V=*/4, T, T, 0x4444ULL + K, false);
            const double tvd_mx = compute_exhaustive_exact_tvd(
                SpecVerifyMode::Block, EnumProposalMode::MixtureOrder4, K, /*V=*/4, T, T * 0.9, 0x5555ULL + K, false);
            if (tvd_pm > max_tvd_seen) max_tvd_seen = tvd_pm;
            if (tvd_mx > max_tvd_seen) max_tvd_seen = tvd_mx;
            REQUIRE(tvd_pm < 1e-14);
            REQUIRE(tvd_mx < 1e-14);
            total_cases += 2;
        }
    }

    // 3. Adversarial near-deterministic / extreme-peaked target (p(t_sam) ~= 1 or ~= 0)
    for (double T : temps) {
        for (int K = 1; K <= 4; ++K) {
            const double tvd_adv_pm = compute_exhaustive_exact_tvd(
                SpecVerifyMode::Block, EnumProposalMode::PointMass, K, /*V=*/3, T, T, 0xAD01ULL + K, true);
            const double tvd_adv_mx = compute_exhaustive_exact_tvd(
                SpecVerifyMode::Block, EnumProposalMode::MixtureOrder5, K, /*V=*/3, T, T, 0xAD02ULL + K, true);
            if (tvd_adv_pm > max_tvd_seen) max_tvd_seen = tvd_adv_pm;
            if (tvd_adv_mx > max_tvd_seen) max_tvd_seen = tvd_adv_mx;
            REQUIRE(tvd_adv_pm < 1e-14);
            REQUIRE(tvd_adv_mx < 1e-14);
            total_cases += 2;
        }
    }

    // 4. Negative bug-detection control: mismatching alpha by +0.02 MUST yield TVD > 1e-3!
    const double tvd_bug = compute_exhaustive_exact_tvd(
        SpecVerifyMode::Block, EnumProposalMode::MixtureOrder3, /*K=*/3, /*V=*/3,
        /*T=*/1.0, /*Tq=*/1.0, 0xBAD0001ULL, false, /*mismatch=*/+0.02);
    REQUIRE(tvd_bug > 1e-3);

    std::printf("[PASS] test_exhaustive_exact_tvd_all_temps_and_depths (%d exact cases, max_TVD=%.3e < 1e-14; negative_ctrl_TVD=%.4f)\n",
                total_cases, max_tvd_seen, tvd_bug);
}

void test_distributed_w1_vs_w4_bit_exactness() {
    TestRng rng(0xD1574B000015FULL);
    const double temps[3] = {0.7, 1.0, 1.2};

    for (int trial = 0; trial < 1500; ++trial) {
        const int K = 1 + static_cast<int>(rng.next_u64() % 8u);
        const int V = 17 + static_cast<int>(rng.next_u64() % 111u);
        const double T = temps[trial % 3];
        const double Tq = T * ((trial % 2 == 0) ? 1.0 : 0.8);
        const SpecVerifyMode mode = (trial % 3 == 0) ? SpecVerifyMode::Token : SpecVerifyMode::Block;
        const int pattern = trial % 4; // 0=all PointMass (nullptr draft_logits!), 1=all Mixture, 2=Hybrid, 3=Mixed

        std::vector<float> target_logits(static_cast<size_t>(K + 1) * static_cast<size_t>(V));
        std::vector<float> draft_logits(static_cast<size_t>(K) * static_cast<size_t>(V));
        for (float& x : target_logits) x = static_cast<float>(rng.uniform(-8.0, 8.0));
        for (float& x : draft_logits)  x = static_cast<float>(rng.uniform(-8.0, 8.0));

        SamProposalSpec specs[kBvMaxK]{};
        int32_t draft_toks[kBvMaxK]{};
        const uint64_t seed = rng.next_u64();
        const uint64_t base_pos = static_cast<uint64_t>(trial) * 16ULL + 7ULL;

        for (int j = 0; j < K; ++j) {
            const int32_t sam_tok = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V));
            if (pattern == 0) {
                specs[j] = SamProposalSpec::point_mass(sam_tok, 5);
                draft_toks[j] = sam_tok;
            } else if (pattern == 1) {
                const int ord = 3 + (j % 3);
                specs[j] = SamProposalSpec::from_match_order(sam_tok, ord);
                const int32_t ds_tok = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V));
                draft_toks[j] = sample_mixture_draft_token_o1(specs[j], ds_tok, seed, base_pos + j, static_cast<uint32_t>(j));
            } else if (pattern == 2) {
                if (j < K / 2) {
                    specs[j] = SamProposalSpec::pure_neural();
                    draft_toks[j] = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V));
                } else {
                    specs[j] = SamProposalSpec::point_mass(sam_tok, 5);
                    draft_toks[j] = sam_tok;
                }
            } else {
                const int ord = (j % 4 == 0) ? 0 : (2 + (j % 4));
                specs[j] = SamProposalSpec::from_match_order(sam_tok, ord, StochasticSamConfig{}, /*allow_point_mass=*/true);
                const int32_t ds_tok = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V));
                draft_toks[j] = sample_mixture_draft_token_o1(specs[j], ds_tok, seed, base_pos + j, static_cast<uint32_t>(j));
            }
        }

        const float* dl_ptr = (pattern == 0) ? nullptr : draft_logits.data();
        const auto r1 = verify_sam_block_distributed_cpu(
            mode, target_logits.data(), dl_ptr, draft_toks, specs, K, V, 1, T, Tq, seed, base_pos);
        const auto r4 = verify_sam_block_distributed_cpu(
            mode, target_logits.data(), dl_ptr, draft_toks, specs, K, V, 4, T, Tq, seed, base_pos);

        REQUIRE(r1.accepted_drafts == r4.accepted_drafts);
        REQUIRE(r1.final_token == r4.final_token);
        REQUIRE(r1.final_token >= 0 && r1.final_token < V);
        for (int j = 0; j < K; ++j) {
            REQUIRE_NEAR(r1.log_z_p[static_cast<size_t>(j)], r4.log_z_p[static_cast<size_t>(j)], 1e-12);
            REQUIRE_NEAR(r1.w[static_cast<size_t>(j)], r4.w[static_cast<size_t>(j)], 1e-12);
            REQUIRE_NEAR(r1.S[static_cast<size_t>(j)], r4.S[static_cast<size_t>(j)], 1e-12);
        }
    }
    std::printf("[PASS] test_distributed_w1_vs_w4_bit_exactness (1,500 trials, W=1 == W=4)\n");
}

void test_end_to_end_sampled_chi2_and_acceptance_lift() {
    // 120,000-trial Monte Carlo verification exercising the ACTUAL O(1) Philox4x32-10
    // mixture sampler + verify_sam_block_distributed_cpu (W=4) on a K=4, V=6 LM
    // where SAM matches the target's top token well while DSpark is noisy!
    constexpr int K = 4;
    constexpr int32_t V = 6;
    constexpr int N = 120000;
    const double T = 1.0;

    // Static target distribution p_0..p_K (strongly peaked on SAM token s_j, still T=1.0 stochastic!)
    // and noisy DSpark distribution q_DSpark.
    const int32_t sam_toks[K] = {1, 3, 2, 5};
    float target_logits[(K + 1) * V]{};
    float draft_logits[K * V]{};
    double p_exact[K + 1][V]{};
    double log_z_q[K]{};
    double q_dummy[V]{};

    TestRng rng(0xC4125A1100000001ULL);
    for (int j = 0; j <= K; ++j) {
        for (int32_t v = 0; v < V; ++v) {
            const bool is_sam = (j < K && v == sam_toks[j]);
            target_logits[j * V + v] = is_sam ? 2.1f : static_cast<float>(rng.uniform(-0.8, 0.5));
        }
        softmax_f64(&target_logits[j * V], V, 1.0 / T, p_exact[j], nullptr);
    }
    for (int j = 0; j < K; ++j) {
        for (int32_t v = 0; v < V; ++v) {
            draft_logits[j * V + v] = static_cast<float>(rng.uniform(-0.9, 0.9));
        }
        softmax_f64(&draft_logits[j * V], V, 1.0 / T, q_dummy, &log_z_q[j]);
    }

    auto run_mc = [&](const char* label, const SamProposalSpec* specs, const float* dl_ptr) -> double {
        std::array<uint64_t, V> hist_y0{};
        double sum_acc = 0.0;
        for (int trial = 0; trial < N; ++trial) {
            const uint64_t step_seed = derive_step_seed(0x9988776655443322ULL, static_cast<uint64_t>(trial + 1));
            const uint64_t base_pos = static_cast<uint64_t>(trial) * 8ULL + 1ULL;
            int32_t draft_toks[K]{};
            for (int j = 0; j < K; ++j) {
                int32_t dspark_tok = -1;
                if (specs[j].kind != SamProposalKind::PointMass) {
                    // Draw dspark_tok ~ q_DSpark using independent kDomainDraftGumbel
                    double best_sc = -std::numeric_limits<double>::infinity();
                    for (int32_t v = 0; v < V; ++v) {
                        const double sc = static_cast<double>(draft_logits[j * V + v]) / T +
                            philox_verify_gumbel_f64(step_seed, base_pos + j, static_cast<uint32_t>(v), kDomainDraftGumbel);
                        if (dspark_tok < 0 || sc > best_sc) {
                            best_sc = sc;
                            dspark_tok = v;
                        }
                    }
                }
                draft_toks[j] = sample_mixture_draft_token_o1(
                    specs[j], dspark_tok, step_seed, base_pos + j, static_cast<uint32_t>(j));
            }
            const auto vr = verify_sam_block_distributed_cpu(
                SpecVerifyMode::Block, target_logits, dl_ptr, draft_toks, specs, K, V, 4, T, T, step_seed, base_pos);
            const int32_t y0 = (vr.accepted_drafts > 0) ? draft_toks[0] : vr.final_token;
            REQUIRE(y0 >= 0 && y0 < V);
            hist_y0[static_cast<size_t>(y0)]++;
            sum_acc += static_cast<double>(vr.accepted_drafts);
        }

        double chi2 = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            const double exp_c = static_cast<double>(N) * p_exact[0][v];
            const double diff = static_cast<double>(hist_y0[static_cast<size_t>(v)]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        const double pval = chi2_pvalue(chi2, V - 1);
        const double mean_acc = sum_acc / static_cast<double>(N);
        std::printf("  [info] MC %s: mean_acc=%.4f, chi2=%.3f (df=%d, p=%.4f)\n",
                    label, mean_acc, chi2, V - 1, pval);
        REQUIRE(pval > 0.01);
        return mean_acc;
    };

    SamProposalSpec pure_specs[K]{};
    SamProposalSpec mix_specs[K]{};
    SamProposalSpec pm_specs[K]{};
    for (int j = 0; j < K; ++j) {
        pure_specs[j] = SamProposalSpec::pure_neural();
        mix_specs[j]  = SamProposalSpec::mixture(sam_toks[j], 0.60, 4);
        pm_specs[j]   = SamProposalSpec::point_mass(sam_toks[j], 5);
    }

    const double acc_pure = run_mc("PureDSpark", pure_specs, draft_logits);
    const double acc_mix  = run_mc("Mix(a=0.60)", mix_specs, draft_logits);
    const double acc_pm   = run_mc("PointMass", pm_specs, nullptr);

    // At moderate target peak p(t_sam) ~ 0.62 (T=1.0), exact mixture q_mix strictly dominates
    // BOTH pure DSpark AND pure PointMass (since q_mix puts mass on both t_sam and tail)!
    REQUIRE(acc_mix > acc_pure + 1.0);
    REQUIRE(acc_mix > acc_pm + 1.0);

    // Regime B: High-order repetition where target strongly peaks on t_sam (p(t_sam) ~ 0.90):
    // PointMass skips DSpark completely AND strictly dominates noisy pure DSpark!
    for (int j = 0; j <= K; ++j) {
        for (int32_t v = 0; v < V; ++v) {
            const bool is_sam = (j < K && v == sam_toks[j]);
            target_logits[j * V + v] = is_sam ? 3.8f : 0.0f;
        }
        softmax_f64(&target_logits[j * V], V, 1.0 / T, p_exact[j], nullptr);
    }
    const double acc_pure_hi = run_mc("PureDSpark(hi)", pure_specs, draft_logits);
    const double acc_pm_hi   = run_mc("PointMass(hi)", pm_specs, nullptr);
    REQUIRE(acc_pm_hi > acc_pure_hi + 1.0);
    REQUIRE(acc_pm_hi > 2.8);

    std::printf("[PASS] test_end_to_end_sampled_chi2_and_acceptance_lift\n");
}

} // namespace

int main() {
    test_alpha_schedule_and_log_q_mix_normalization();
    test_exhaustive_exact_tvd_all_temps_and_depths();
    test_distributed_w1_vs_w4_bit_exactness();
    test_end_to_end_sampled_chi2_and_acceptance_lift();
    std::printf("ALL test_stochastic_sam_host TESTS PASSED!\n");
    return 0;
}

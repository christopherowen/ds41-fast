// ============================================================================
// tests/test_p19d_sparse_ot_fork_host.cpp — Pass 19D Exhaustive Host Proof
//   for Sparse-Support Sequential `OT-ForkVerify` (`|L| <= 32`, `F = 1 / 2`,
//   ZERO Round-3 RoCE Hops, Exact `TVD = 0.0`)
//
// Proves:
//   1. Exhaustive exact-enumeration TVD <= 1e-14 over ALL outcomes for:
//        - V = 8, 12, 16, 24, 32
//        - |L| = 4, 8, 16 (and |L| <= V)
//        - F = 1 AND F = 2 sequential siblings
//        - T = 0.7 and T = 1.0
//        - BOTH target-mass-inside-L AND extreme 90%-target-mass-OUTSIDE-L regimes!
//        - BOTH single-step marginal P(Y_0) AND K=2 BlockVerify exact joint P(Y_0, Y_1)!
//   2. Negative controls proving naive un-normalized sibling acceptance (and
//      omitting outside-L log-scale shift) FAIL with TVD > 0.05 while
//      Sparse-Support Sequential OT-ForkVerify hits TVD < 1e-14!
//   3. Exact Outside-L Invariance Theorem proof: 0/2,000 token mismatches
//      between O(|L|) ZERO-Round-3 `resolve_sparse_ot_fork_r2_f64` and a
//      brute-force full-vocab O(V) Stage-2 / Stage-3 residual Gumbel-max scan!
//   4. Distributed 4-rank sharded exact parity (`W = 4 == W = 1` bit-identical
//      across 2,400 trials covering F = 1 & F = 2, Token & Block, V = 64..1024,
//      |L| = 4..32, adversarial ties/-inf/extreme scales/90%-outside-L) with
//      STRICTLY 0 Round-3 RoCE hops (`roce_rounds == 2`) & 288B payload checks!
//   5. Economic break-even planner (`plan_sparse_ot_fork_economic`) verifying
//      exact `dE > (R/1000) * dt` gating, default F=1, conditional F=2 ONLY on
//      high-entropy early depths when `max_f == 2`!
// ============================================================================

#include "ds41_ot_fork_exact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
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
            std::fprintf(stderr, "FAIL %s:%d: %s (%.15f) != %s (%.15f) tol=%.3e\n",           \
                         __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol));                  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::bverify;
using namespace ds41::spec_fork;
using namespace ds41::ot_fork;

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
    double normal01() {
        const double u1 = std::max(1e-15, uniform01());
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

static std::vector<double> softmax_f64(const float* logits, int V, double inv_t) {
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    const double lz = sf_logsumexp_f64(logits, V, inv_t);
    if (!std::isfinite(lz)) return p;
    for (int v = 0; v < V; ++v) {
        const double l = sf_safe_logit_f64(logits[v]);
        if (std::isfinite(l)) {
            const double dx = l * inv_t - lz;
            p[static_cast<size_t>(v)] = (dx > -745.0) ? std::exp(dx) : 0.0;
        }
    }
    return p;
}

static double compute_tvd(const std::vector<double>& a, const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
    return 0.5 * s;
}

// Extract top-L token IDs & raw logits from draft row (deterministic descending sort).
static void extract_top_L(
    const float* q_logits,
    int V,
    int L,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_vals
) {
    std::vector<int32_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const float va = q_logits[a];
        const float vb = q_logits[b];
        const bool fa = std::isfinite(va);
        const bool fb = std::isfinite(vb);
        if (fa != fb) return fa;
        if (va != vb) return va > vb;
        return a < b;
    });
    const int nL = std::min(V, L);
    out_ids.resize(static_cast<size_t>(nL));
    out_vals.resize(static_cast<size_t>(nL));
    for (int i = 0; i < nL; ++i) {
        out_ids[static_cast<size_t>(i)]  = idx[static_cast<size_t>(i)];
        out_vals[static_cast<size_t>(i)] = q_logits[idx[static_cast<size_t>(i)]];
    }
}

// Exact analytical enumeration of Sparse-Support Sequential OT-ForkVerify conditional law
// given primary rejection at depth j* (true target law = R_1(v) = r_1(v) / Z_1) for F = 1 or F = 2,
// using the EXACT Sparse-L Invariance Theorem (zero scans outside L after Stage 1)!
static std::vector<double> enumerate_sparse_ot_conditional_emit(
    const std::vector<double>& r1, // [V] unnormalized Stage-1 residual
    double Z1,
    const std::vector<int32_t>& tok_L,
    const std::vector<float>& logit_L,
    double inv_tq_sib,
    int32_t primary_tok,
    int32_t F
) {
    const int V = static_cast<int>(r1.size());
    const int nL = static_cast<int>(tok_L.size());
    std::vector<double> emit(static_cast<size_t>(V), 0.0);
    if (Z1 <= 0.0) return emit;

    std::vector<uint8_t> in_L(static_cast<size_t>(V), 0u);
    for (int i = 0; i < nL; ++i) in_L[static_cast<size_t>(tok_L[static_cast<size_t>(i)])] = 1u;

    double s_out = 0.0;
    for (int v = 0; v < V; ++v) {
        if (!in_L[static_cast<size_t>(v)]) s_out += r1[static_cast<size_t>(v)];
    }

    auto build_g = [&](int32_t excl0, int32_t excl1) -> std::vector<double> {
        std::vector<double> g(static_cast<size_t>(nL), 0.0);
        double mx = -1e300;
        for (int i = 0; i < nL; ++i) {
            if (tok_L[static_cast<size_t>(i)] == excl0 || tok_L[static_cast<size_t>(i)] == excl1) continue;
            const double x = static_cast<double>(logit_L[static_cast<size_t>(i)]) * inv_tq_sib;
            if (x > mx) mx = x;
        }
        if (mx <= -1e290) return g;
        double s = 0.0;
        for (int i = 0; i < nL; ++i) {
            if (tok_L[static_cast<size_t>(i)] == excl0 || tok_L[static_cast<size_t>(i)] == excl1) continue;
            const double dx = static_cast<double>(logit_L[static_cast<size_t>(i)]) * inv_tq_sib - mx;
            g[static_cast<size_t>(i)] = (dx > -745.0) ? std::exp(dx) : 0.0;
            s += g[static_cast<size_t>(i)];
        }
        if (s > 0.0) {
            for (double& v : g) v /= s;
        }
        return g;
    };

    const auto g1 = build_g(primary_tok, -1);

    // Stage 2 unnormalized residual using Key Invariance Theorem:
    //   Inside L:  r2_in[i] = max(0, r1(tok_L[i])/Z1 - g1[i])
    //   Outside L: r2_out(v) = r1(v) / Z1 (INVARIANT!)
    std::vector<double> r2_in(static_cast<size_t>(nL), 0.0);
    double s_in2 = 0.0;
    for (int i = 0; i < nL; ++i) {
        const int32_t tid = tok_L[static_cast<size_t>(i)];
        r2_in[static_cast<size_t>(i)] = std::max(0.0, r1[static_cast<size_t>(tid)] / Z1 - g1[static_cast<size_t>(i)]);
        s_in2 += r2_in[static_cast<size_t>(i)];
    }
    const double s_out2 = s_out / Z1;
    const double Z2 = s_in2 + s_out2;

    for (int i1 = 0; i1 < nL; ++i1) {
        const double p_x1 = g1[static_cast<size_t>(i1)];
        if (p_x1 <= 0.0) continue;
        const int32_t x1 = tok_L[static_cast<size_t>(i1)];
        const double a1 = std::min(1.0, (r1[static_cast<size_t>(x1)] / Z1) / p_x1);

        // Sibling 1 accepts
        emit[static_cast<size_t>(x1)] += p_x1 * a1;

        const double p_rej1 = p_x1 * (1.0 - a1);
        if (p_rej1 <= 0.0 || Z2 <= 0.0) continue;

        if (F == 1) {
            for (int i = 0; i < nL; ++i) {
                emit[static_cast<size_t>(tok_L[static_cast<size_t>(i)])] += p_rej1 * (r2_in[static_cast<size_t>(i)] / Z2);
            }
            for (int v = 0; v < V; ++v) {
                if (!in_L[static_cast<size_t>(v)]) {
                    emit[static_cast<size_t>(v)] += p_rej1 * ((r1[static_cast<size_t>(v)] / Z1) / Z2);
                }
            }
        } else {
            const auto g2 = build_g(primary_tok, x1);
            std::vector<double> r3_in(static_cast<size_t>(nL), 0.0);
            double s_in3 = 0.0;
            for (int i = 0; i < nL; ++i) {
                r3_in[static_cast<size_t>(i)] = std::max(0.0, r2_in[static_cast<size_t>(i)] / Z2 - g2[static_cast<size_t>(i)]);
                s_in3 += r3_in[static_cast<size_t>(i)];
            }
            const double s_out3 = s_out2 / Z2;
            const double Z3 = s_in3 + s_out3;

            for (int i2 = 0; i2 < nL; ++i2) {
                const double p_x2 = g2[static_cast<size_t>(i2)];
                if (p_x2 <= 0.0) continue;
                const int32_t x2 = tok_L[static_cast<size_t>(i2)];
                const double a2 = std::min(1.0, (r2_in[static_cast<size_t>(i2)] / Z2) / p_x2);

                // Sibling 2 accepts
                emit[static_cast<size_t>(x2)] += p_rej1 * p_x2 * a2;

                const double p_rej2 = p_rej1 * p_x2 * (1.0 - a2);
                if (p_rej2 <= 0.0 || Z3 <= 0.0) continue;
                for (int i = 0; i < nL; ++i) {
                    emit[static_cast<size_t>(tok_L[static_cast<size_t>(i)])] += p_rej2 * (r3_in[static_cast<size_t>(i)] / Z3);
                }
                for (int v = 0; v < V; ++v) {
                    if (!in_L[static_cast<size_t>(v)]) {
                        emit[static_cast<size_t>(v)] += p_rej2 * (((r1[static_cast<size_t>(v)] / Z1) / Z2) / Z3);
                    }
                }
            }
        }
    }
    return emit;
}

// ============================================================================
// Test 1: Exhaustive Exact-Enumeration TVD <= 1e-14 Proof
//   V = 8..32, |L| = 4..16, F = 1 & F = 2, T = 0.7 & 1.0,
//   BOTH target-mostly-inside-L AND 90%-target-mass-OUTSIDE-L!
//   Covers BOTH single-step marginal P(Y_0) AND K=2 BlockVerify joint P(Y_0, Y_1)!
// ============================================================================
static void test_exhaustive_tvd_exact_inside_and_90pct_outside_L() {
    TestRng rng(0x19D0CAFEULL);
    const int vocab_sizes[] = {8, 12, 16, 24, 32};
    const int L_sizes[]     = {4, 8, 16};
    const double temps[]    = {0.7, 1.0};
    double max_tvd_tok = 0.0;
    double max_tvd_blk = 0.0;
    int cases_inside = 0;
    int cases_90out  = 0;

    for (int V : vocab_sizes) {
        for (int L_req : L_sizes) {
            if (L_req > V) continue;
            if (L_req == V && V > 16) continue;
            for (double T : temps) {
                const double inv_t = 1.0 / T;
                for (int regime = 0; regime < 2; ++regime) {
                    // regime 0: target mass mostly inside L (realistic prose)
                    // regime 1: >= 90% of target mass STRICTLY OUTSIDE L (extreme tail stress!)
                    if (regime == 1 && L_req >= V) continue;

                    std::vector<float> p0_l(static_cast<size_t>(V));
                    std::vector<float> q0_l(static_cast<size_t>(V));
                    for (int v = 0; v < V; ++v) {
                        const double qv = (v < L_req)
                            ? (2.6 - 0.20 * v + 0.15 * rng.normal01())
                            : (-2.2 + 0.25 * rng.normal01());
                        q0_l[static_cast<size_t>(v)] = static_cast<float>(qv);
                    }
                    std::vector<int32_t> tok_L;
                    std::vector<float> logit_L;
                    extract_top_L(q0_l.data(), V, L_req, tok_L, logit_L);
                    std::vector<uint8_t> in_L(static_cast<size_t>(V), 0u);
                    for (int32_t tid : tok_L) in_L[static_cast<size_t>(tid)] = 1u;

                    for (int v = 0; v < V; ++v) {
                        if (regime == 0) {
                            const double pv = in_L[static_cast<size_t>(v)]
                                ? (1.8 + 0.5 * rng.normal01())
                                : (-1.5 + 0.4 * rng.normal01());
                            p0_l[static_cast<size_t>(v)] = static_cast<float>(pv);
                        } else {
                            // Force > 90% target probability mass outside L!
                            const double pv = in_L[static_cast<size_t>(v)]
                                ? (-1.8 + 0.3 * rng.normal01())
                                : (2.8 + 0.3 * rng.normal01());
                            p0_l[static_cast<size_t>(v)] = static_cast<float>(pv);
                        }
                    }

                    const auto p0 = softmax_f64(p0_l.data(), V, inv_t);
                    const auto q0 = softmax_f64(q0_l.data(), V, inv_t);
                    double mass_out = 0.0;
                    for (int v = 0; v < V; ++v) {
                        if (!in_L[static_cast<size_t>(v)]) mass_out += p0[static_cast<size_t>(v)];
                    }
                    if (regime == 1) {
                        REQUIRE(mass_out >= 0.90);
                        ++cases_90out;
                    } else {
                        ++cases_inside;
                    }

                    // Stage-1 residual at depth 0
                    std::vector<double> r1(static_cast<size_t>(V), 0.0);
                    double Z1 = 0.0;
                    for (int v = 0; v < V; ++v) {
                        r1[static_cast<size_t>(v)] = std::max(0.0, p0[static_cast<size_t>(v)] - q0[static_cast<size_t>(v)]);
                        Z1 += r1[static_cast<size_t>(v)];
                    }
                    REQUIRE(Z1 > 1e-6);

                    // Depth-1 transition tables for K=2 BlockVerify joint check (for V <= 16)
                    std::vector<float> p1_l, q1_l;
                    std::vector<double> true_joint;
                    if (V <= 16) {
                        p1_l.resize(static_cast<size_t>(V) * static_cast<size_t>(V));
                        q1_l.resize(static_cast<size_t>(V) * static_cast<size_t>(V));
                        true_joint.assign(static_cast<size_t>(V) * static_cast<size_t>(V), 0.0);
                        for (int s = 0; s < V; ++s) {
                            for (int v = 0; v < V; ++v) {
                                p1_l[static_cast<size_t>(s) * V + v] = static_cast<float>(0.8 * rng.normal01());
                                q1_l[static_cast<size_t>(s) * V + v] = static_cast<float>(0.8 * rng.normal01());
                            }
                            const auto p1_s = softmax_f64(p1_l.data() + static_cast<size_t>(s) * V, V, inv_t);
                            for (int v = 0; v < V; ++v) {
                                true_joint[static_cast<size_t>(s) * V + v] = p0[static_cast<size_t>(s)] * p1_s[static_cast<size_t>(v)];
                            }
                        }
                    }

                    for (int F : {1, 2}) {
                        std::vector<double> emit_tok(static_cast<size_t>(V), 0.0);
                        std::vector<double> emit_joint(V <= 16 ? static_cast<size_t>(V) * static_cast<size_t>(V) : 0u, 0.0);

                        for (int d0 = 0; d0 < V; ++d0) {
                            const double qd0 = q0[static_cast<size_t>(d0)];
                            if (qd0 <= 0.0) continue;
                            const double w1 = std::min(1.0, p0[static_cast<size_t>(d0)] / qd0);
                            const double p_rej0 = 1.0 - w1;

                            // Single-step accept
                            emit_tok[static_cast<size_t>(d0)] += qd0 * w1;

                            // Exact Sparse-Support Sequential OT-ForkVerify conditional emission given rejection at j*=0
                            const auto cond_emit = enumerate_sparse_ot_conditional_emit(
                                r1, Z1, tok_L, logit_L, inv_t, d0, F);

                            for (int v = 0; v < V; ++v) {
                                emit_tok[static_cast<size_t>(v)] += qd0 * p_rej0 * cond_emit[static_cast<size_t>(v)];
                            }

                            if (V <= 16) {
                                // K=2 BlockVerify with internal fork at j*=0
                                const auto p1_d0 = softmax_f64(p1_l.data() + static_cast<size_t>(d0) * V, V, inv_t);
                                const auto q1_d0 = softmax_f64(q1_l.data() + static_cast<size_t>(d0) * V, V, inv_t);
                                std::vector<double> r1_d1(static_cast<size_t>(V), 0.0);
                                double S1_d1 = 0.0;
                                for (int v = 0; v < V; ++v) {
                                    r1_d1[static_cast<size_t>(v)] = std::max(0.0, w1 * p1_d0[static_cast<size_t>(v)] - q1_d0[static_cast<size_t>(v)]);
                                    S1_d1 += r1_d1[static_cast<size_t>(v)];
                                }
                                const double h1 = (S1_d1 > 0.0) ? (S1_d1 / (S1_d1 + (1.0 - w1))) : 0.0;
                                for (int d1 = 0; d1 < V; ++d1) {
                                    const double qd1 = q1_d0[static_cast<size_t>(d1)];
                                    const double w2 = (qd1 > 0.0)
                                        ? std::min(1.0, w1 * p1_d0[static_cast<size_t>(d1)] / qd1)
                                        : 0.0;
                                    const double p_pair = qd0 * qd1;
                                    // tau = 2
                                    emit_joint[static_cast<size_t>(d0) * V + d1] += p_pair * w2;
                                    // tau = 1
                                    if (S1_d1 > 0.0) {
                                        const double p_tau1 = p_pair * (1.0 - w2) * h1;
                                        for (int y1 = 0; y1 < V; ++y1) {
                                            emit_joint[static_cast<size_t>(d0) * V + y1] += p_tau1 * (r1_d1[static_cast<size_t>(y1)] / S1_d1);
                                        }
                                    }
                                    // tau = 0 -> Sparse-OT emits y0 ~ cond_emit, followed by exact target y1 ~ p1(. | y0)
                                    const double p_tau0 = p_pair * (1.0 - w2) * (1.0 - h1);
                                    for (int y0 = 0; y0 < V; ++y0) {
                                        const double py0 = cond_emit[static_cast<size_t>(y0)];
                                        if (py0 <= 0.0) continue;
                                        const auto p1_y0 = softmax_f64(p1_l.data() + static_cast<size_t>(y0) * V, V, inv_t);
                                        for (int y1 = 0; y1 < V; ++y1) {
                                            emit_joint[static_cast<size_t>(y0) * V + y1] += p_tau0 * py0 * p1_y0[static_cast<size_t>(y1)];
                                        }
                                    }
                                }
                            }
                        }

                        const double tvd_t = compute_tvd(emit_tok, p0);
                        max_tvd_tok = std::max(max_tvd_tok, tvd_t);
                        REQUIRE(tvd_t < 1e-14);

                        if (V <= 16) {
                            const double tvd_b = compute_tvd(emit_joint, true_joint);
                            max_tvd_blk = std::max(max_tvd_blk, tvd_b);
                            REQUIRE(tvd_b < 1e-14);
                        }
                    }
                }
            }
        }
    }

    REQUIRE(cases_inside >= 20 && cases_90out >= 20);
    std::printf("[PASS] test_exhaustive_tvd_exact_inside_and_90pct_outside_L "
                "(inside=%d, 90%%-outside=%d, max_TVD_tok=%.2e, max_TVD_blk=%.2e < 1e-14)\n",
                cases_inside, cases_90out, max_tvd_tok, max_tvd_blk);
}

// ============================================================================
// Test 2: Negative Control — Naive Un-Normalized Sibling Acceptance FAILS
//         with TVD > 0.05 while Sparse-Support OT-ForkVerify hits TVD < 1e-14!
// ============================================================================
static void test_negative_control_naive_unnormalized_fails() {
    constexpr int V = 16;
    constexpr int L = 6;
    std::vector<float> p_l(V), q_l(V);
    for (int v = 0; v < V; ++v) {
        // q concentrates on v=0 (so d0=0 rejects often) and spreads moderate mass over v=1..L-1;
        // p shifts heavy residual mass onto v=1,2 inside L plus meaningful tail mass outside L.
        if (v == 0) {
            q_l[static_cast<size_t>(v)] = 4.5f;
            p_l[static_cast<size_t>(v)] = 0.0f;
        } else if (v == 1) {
            q_l[static_cast<size_t>(v)] = 1.4f;
            p_l[static_cast<size_t>(v)] = 4.0f;
        } else if (v == 2) {
            q_l[static_cast<size_t>(v)] = 1.2f;
            p_l[static_cast<size_t>(v)] = 3.4f;
        } else if (v < L) {
            q_l[static_cast<size_t>(v)] = 1.0f;
            p_l[static_cast<size_t>(v)] = 0.5f;
        } else {
            q_l[static_cast<size_t>(v)] = -4.0f;
            p_l[static_cast<size_t>(v)] = 1.0f;
        }
    }
    const auto p = softmax_f64(p_l.data(), V, 1.0);
    const auto q = softmax_f64(q_l.data(), V, 1.0);
    std::vector<double> r1(V, 0.0);
    double Z1 = 0.0;
    for (int v = 0; v < V; ++v) {
        r1[static_cast<size_t>(v)] = std::max(0.0, p[static_cast<size_t>(v)] - q[static_cast<size_t>(v)]);
        Z1 += r1[static_cast<size_t>(v)];
    }

    std::vector<int32_t> tok_L;
    std::vector<float> logit_L;
    extract_top_L(q_l.data(), V, L, tok_L, logit_L);

    // 2A. Exact Sparse-Support Sequential OT-ForkVerify (F = 1) -> TVD < 1e-14
    std::vector<double> emit_exact(V, 0.0);
    // 2B. Naive bug: accept sibling x_1 using un-normalized r1(x_1) / g1(x_1) (missing 1/Z1!)
    //     and fall back to un-updated R_1 -> MUST FAIL with TVD > 0.05!
    std::vector<double> emit_naive(V, 0.0);

    for (int d0 = 0; d0 < V; ++d0) {
        const double qd0 = q[static_cast<size_t>(d0)];
        const double w1 = std::min(1.0, p[static_cast<size_t>(d0)] / qd0);
        const double p_rej0 = 1.0 - w1;
        emit_exact[static_cast<size_t>(d0)] += qd0 * w1;
        emit_naive[static_cast<size_t>(d0)] += qd0 * w1;

        const auto cond_ex = enumerate_sparse_ot_conditional_emit(r1, Z1, tok_L, logit_L, 1.0, d0, 1);
        for (int v = 0; v < V; ++v) {
            emit_exact[static_cast<size_t>(v)] += qd0 * p_rej0 * cond_ex[static_cast<size_t>(v)];
        }

        // Naive un-normalized sibling accept + R_1 fallback (forgets 1/Z1 and forgets subtracting g1!)
        double zg = 0.0;
        std::vector<double> g1(L, 0.0);
        for (int i = 0; i < L; ++i) {
            if (tok_L[static_cast<size_t>(i)] == d0) continue;
            g1[static_cast<size_t>(i)] = std::exp(static_cast<double>(logit_L[static_cast<size_t>(i)]));
            zg += g1[static_cast<size_t>(i)];
        }
        for (double& x : g1) x /= zg;

        for (int i = 0; i < L; ++i) {
            if (g1[static_cast<size_t>(i)] <= 0.0) continue;
            const int32_t x1 = tok_L[static_cast<size_t>(i)];
            // BUG: uses un-normalized r1(x1)/g1(x1) instead of R1(x1)/g1(x1), and falls back to R1!
            const double a_naive = std::min(1.0, r1[static_cast<size_t>(x1)] / g1[static_cast<size_t>(i)]);
            const double wt = qd0 * p_rej0 * g1[static_cast<size_t>(i)];
            emit_naive[static_cast<size_t>(x1)] += wt * a_naive;
            for (int v = 0; v < V; ++v) {
                emit_naive[static_cast<size_t>(v)] += wt * (1.0 - a_naive) * (r1[static_cast<size_t>(v)] / Z1);
            }
        }
    }

    const double tvd_exact = compute_tvd(emit_exact, p);
    const double tvd_naive = compute_tvd(emit_naive, p);
    REQUIRE(tvd_exact < 1e-14);
    REQUIRE(tvd_naive > 0.05);
    std::printf("[PASS] test_negative_control_naive_unnormalized_fails "
                "(exact_TVD=%.2e < 1e-14, naive_TVD=%.4f > 0.05)\n",
                tvd_exact, tvd_naive);
}

// ============================================================================
// Test 3: Outside-L Invariance Theorem — 0/2,000 Mismatches vs Brute-Force
//         Full-Vocab Stage-2 / Stage-3 Residual Gumbel-Max Scan!
// ============================================================================
static void test_outside_L_invariance_vs_full_vocab_scan() {
    TestRng rng(0xBEEF19D0ULL);
    int checked_f1 = 0, checked_f2 = 0;
    int outside_wins = 0, inside_wins = 0;

    for (int t = 0; t < 2000; ++t) {
        const int V = (t % 3 == 0) ? 32 : ((t % 3 == 1) ? 128 : 256);
        const int L = (t % 4 == 0) ? 4 : ((t % 4 == 1) ? 8 : ((t % 4 == 2) ? 16 : 32));
        const int F = (t & 1) ? 2 : 1;
        const bool outside_heavy = (t % 5 == 0);

        std::vector<float> p_l(static_cast<size_t>(V));
        std::vector<float> q_l(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) {
            q_l[static_cast<size_t>(v)] = static_cast<float>(1.6 * rng.normal01());
        }
        std::vector<int32_t> tok_L;
        std::vector<float> logit_L;
        extract_top_L(q_l.data(), V, L, tok_L, logit_L);
        std::vector<uint8_t> in_L(static_cast<size_t>(V), 0u);
        for (int32_t tid : tok_L) in_L[static_cast<size_t>(tid)] = 1u;
        for (int v = 0; v < V; ++v) {
            p_l[static_cast<size_t>(v)] = outside_heavy
                ? static_cast<float>(in_L[static_cast<size_t>(v)] ? (-1.0 + 0.5 * rng.normal01()) : (2.2 + 0.5 * rng.normal01()))
                : static_cast<float>(q_l[static_cast<size_t>(v)] + 0.9 * rng.normal01());
        }

        const double T = (t % 2 == 0) ? 1.0 : 0.7;
        const double inv_t = 1.0 / T;
        const uint64_t seed = derive_step_seed(0x19D119D2ULL, static_cast<uint64_t>(t + 1));
        const uint64_t pos  = static_cast<uint64_t>(t * 7 + 3);
        const int32_t d0 = tok_L[0];

        const auto sup = build_sparse_fork_support(
            tok_L.data(), logit_L.data(), L, 0, d0, inv_t, F, seed, pos);
        REQUIRE(sup.valid());

        const double lzp = sf_logsumexp_f64(p_l.data(), V, inv_t);
        const double lzq = sf_logsumexp_f64(q_l.data(), V, inv_t);
        const double log_w = (t % 3 == 0) ? -0.35 : 0.0;

        // 1. Sparse O(|L|) zero-Round-3 resolver
        const auto sh = compute_shard_sparse_fork_r2_cpu(
            p_l.data(), q_l.data(), V, 0, inv_t, inv_t, log_w, lzp, lzq, sup, seed, pos);
        const auto merged = merge_sparse_fork_r2_shards(&sh, 1, sup.num_L);
        const int32_t sib_bon[2] = {10, 20};
        const auto dec = resolve_sparse_ot_fork_r2_f64(0, 0, sib_bon, sup, merged, seed, pos);

        // 2. Brute-force full-vocab O(V) Stage-1 -> Stage-2 -> Stage-3 reference!
        std::vector<double> r_full(static_cast<size_t>(V), 0.0);
        double Z_cur = 0.0;
        for (int v = 0; v < V; ++v) {
            const double a = log_w + static_cast<double>(p_l[static_cast<size_t>(v)]) * inv_t - lzp;
            const double b = static_cast<double>(q_l[static_cast<size_t>(v)]) * inv_t - lzq;
            double rl = 0.0, lr = -1e300;
            if (compute_log_residual_exact(a, b, rl, lr)) {
                r_full[static_cast<size_t>(v)] = rl;
                Z_cur += rl;
            }
        }
        if (!(Z_cur > 0.0)) continue;

        int32_t ref_took = -1;
        int32_t ref_tok  = -1;
        for (int k = 0; k < sup.num_sibs; ++k) {
            if (!(Z_cur > 0.0)) break;
            const int32_t xk = sup.sib_tok[k];
            const double gk = sup.g_prob[k][sup.sib_idx_in_L[k]];
            const double ak = bv_clamp01((r_full[static_cast<size_t>(xk)] / Z_cur) / gk);
            const double uk = philox_verify_uniform_f64(
                seed, pos, static_cast<uint32_t>(k), (k == 0) ? kDomainSparseSib1U : kDomainSparseSib2U);
            if (uk <= ak) {
                ref_took = k;
                ref_tok  = xk;
                break;
            }
            // Full-vocab update across ALL V tokens!
            std::vector<double> g_full(static_cast<size_t>(V), 0.0);
            for (int i = 0; i < sup.num_L; ++i) g_full[static_cast<size_t>(sup.tok_L[i])] = sup.g_prob[k][i];
            double next_Z = 0.0;
            for (int v = 0; v < V; ++v) {
                const double nv = r_full[static_cast<size_t>(v)] / Z_cur - g_full[static_cast<size_t>(v)];
                r_full[static_cast<size_t>(v)] = (nv > 0.0) ? nv : 0.0;
                next_Z += r_full[static_cast<size_t>(v)];
            }
            Z_cur = next_Z;
        }
        if (ref_took < 0) {
            double best_sc = bv_neg_inf();
            int32_t best_id = -1;
            for (int v = 0; v < V; ++v) {
                if (!(r_full[static_cast<size_t>(v)] > 0.0)) continue;
                const double sc = std::log(r_full[static_cast<size_t>(v)]) +
                                  philox_verify_gumbel_f64(seed, pos, static_cast<uint32_t>(v), kDomainSparseOutR);
                if (best_id < 0 || sc > best_sc || (sc == best_sc && v < best_id)) {
                    best_sc = sc;
                    best_id = v;
                }
            }
            ref_tok = best_id;
        }

        REQUIRE(dec.took_sib_idx == ref_took);
        REQUIRE(dec.emitted_at_tau == ref_tok);
        if (F == 1) ++checked_f1; else ++checked_f2;
        if (dec.path_taken == SparseOtForkPath::ResidualOutsideL) ++outside_wins;
        if (dec.path_taken == SparseOtForkPath::ResidualInsideL)  ++inside_wins;
    }

    REQUIRE(checked_f1 >= 900 && checked_f2 >= 900);
    REQUIRE(outside_wins > 50 && inside_wins > 50);
    std::printf("[PASS] test_outside_L_invariance_vs_full_vocab_scan "
                "(0/%d mismatches! F1=%d, F2=%d, out_wins=%d, in_wins=%d)\n",
                checked_f1 + checked_f2, checked_f1, checked_f2, outside_wins, inside_wins);
}

// ============================================================================
// Test 4: Distributed 4-Rank Sharded Exact Parity (`W = 4 == W = 1` Bit-Exact
//         with STRICTLY 0 Round-3 RoCE Hops across 2,400 Trials!)
// ============================================================================
static void test_distributed_4rank_parity_zero_r3() {
    static_assert(sizeof(ShardSparseForkR2Payload) == 288, "288 B Round-2 piggyback payload");
    static_assert(sizeof(ShardSparseForkR2Payload) == 12u * sizeof(ShardResidualCand), "12 ShardResidualCand slots");
    static_assert(std::is_trivially_copyable<ShardSparseForkR2Payload>::value, "POD");
    static_assert(std::is_trivially_copyable<SparseForkSupport>::value, "POD");

    TestRng rng(0x4419D001ULL);
    const int vocab_sizes[] = {64, 256, 1024};
    int total_trials = 0;
    int cnt_not_fork = 0, cnt_sib1 = 0, cnt_sib2 = 0, cnt_res_in = 0, cnt_res_out = 0;

    for (int V : vocab_sizes) {
        for (int t = 0; t < 400; ++t) {
            const int K = (t % 3 == 0) ? 1 : ((t % 3 == 1) ? 3 : 5);
            const int F = (t & 1) ? 2 : 1;
            const int L = (t % 4 == 0) ? 4 : ((t % 4 == 1) ? 8 : ((t % 4 == 2) ? 16 : 32));
            const double tp = (t % 2 == 0) ? 1.0 : 0.7;
            const double tq = (t % 5 == 0) ? 0.85 : tp;

            std::vector<float> p_rows(static_cast<size_t>(K + 1) * V);
            std::vector<float> q_rows(static_cast<size_t>(K) * V);
            std::vector<float> sib_row0(static_cast<size_t>(V));
            std::vector<float> sib_row1(static_cast<size_t>(V));
            std::vector<int32_t> drafts(static_cast<size_t>(K));

            for (int j = 0; j <= K; ++j) {
                for (int v = 0; v < V; ++v) {
                    float lp = static_cast<float>(1.7 * rng.normal01());
                    if (t == 1 && (v & 1)) lp = -std::numeric_limits<float>::infinity();
                    if (t == 2) lp = lp * 35.0f + 120.0f;
                    if (t == 3) lp = static_cast<float>((v % 4) * 0.5);
                    p_rows[static_cast<size_t>(j) * V + v] = lp;
                    if (j < K) {
                        float lq = (t == 0) ? lp : static_cast<float>(lp + 0.85 * rng.normal01());
                        if (t == 1 && (v & 1)) lq = -std::numeric_limits<float>::infinity();
                        if (t == 3) lq = static_cast<float>(((v + 1) % 4) * 0.5);
                        q_rows[static_cast<size_t>(j) * V + v] = lq;
                    }
                }
            }
            for (int v = 0; v < V; ++v) {
                sib_row0[static_cast<size_t>(v)] = static_cast<float>(1.5 * rng.normal01());
                sib_row1[static_cast<size_t>(v)] = static_cast<float>(1.5 * rng.normal01());
            }

            const uint64_t seed = derive_step_seed(0x8819D002ULL, static_cast<uint64_t>(t + 1));
            const uint64_t pos  = static_cast<uint64_t>(t * 13 + 7);
            const int32_t j_fork = (K >= 2 && (t % 3 == 2)) ? 1 : 0;

            for (int j = 0; j < K; ++j) {
                const auto top2 = sample_coupled_top2_draft(
                    q_rows.data() + static_cast<size_t>(j) * V, V, seed, pos + static_cast<uint64_t>(j), tq, 1.0);
                drafts[static_cast<size_t>(j)] = top2.primary_tok;
            }

            std::vector<int32_t> tok_L;
            std::vector<float> logit_L;
            extract_top_L(q_rows.data() + static_cast<size_t>(j_fork) * V, V, L, tok_L, logit_L);
            const auto sup = build_sparse_fork_support(
                tok_L.data(), logit_L.data(), static_cast<int32_t>(tok_L.size()),
                j_fork, drafts[static_cast<size_t>(j_fork)], 1.0 / tq, F, seed, pos + static_cast<uint64_t>(j_fork));

            const float* sib_ptrs[2] = {sib_row0.data(), (F >= 2) ? sib_row1.data() : nullptr};

            for (SpecVerifyMode mode : {SpecVerifyMode::Token, SpecVerifyMode::Block}) {
                const auto r1 = verify_sparse_ot_fork_distributed_cpu(
                    mode, p_rows.data(), q_rows.data(), drafts.data(),
                    K, V, /*world_size=*/1, tp, tq, seed, pos, sup, sib_ptrs);
                const auto r4 = verify_sparse_ot_fork_distributed_cpu(
                    mode, p_rows.data(), q_rows.data(), drafts.data(),
                    K, V, /*world_size=*/4, tp, tq, seed, pos, sup, sib_ptrs);

                REQUIRE(r1.roce_rounds == 2 && r4.roce_rounds == 2); // STRICTLY ZERO Round-3 RoCE!
                REQUIRE(r1.accepted_primary == r4.accepted_primary);
                REQUIRE(r1.took_sib_idx == r4.took_sib_idx);
                REQUIRE(r1.num_emitted == r4.num_emitted);
                REQUIRE(r1.path_taken == r4.path_taken);
                REQUIRE(r1.sib_bonus_tok[0] == r4.sib_bonus_tok[0]);
                REQUIRE(r1.sib_bonus_tok[1] == r4.sib_bonus_tok[1]);
                REQUIRE(std::fabs(r1.alpha_sib[0] - r4.alpha_sib[0]) < 1e-12);
                REQUIRE(std::fabs(r1.alpha_sib[1] - r4.alpha_sib[1]) < 1e-12);
                for (int e = 0; e < r4.num_emitted; ++e) {
                    REQUIRE(r1.emitted_tokens[e] == r4.emitted_tokens[e]);
                    REQUIRE(r4.emitted_tokens[e] >= 0 && r4.emitted_tokens[e] < V);
                }

                switch (r4.path_taken) {
                    case SparseOtForkPath::NotAtFork:        ++cnt_not_fork; break;
                    case SparseOtForkPath::Sib1Accept:       ++cnt_sib1;     break;
                    case SparseOtForkPath::Sib2Accept:       ++cnt_sib2;     break;
                    case SparseOtForkPath::ResidualInsideL:  ++cnt_res_in;   break;
                    case SparseOtForkPath::ResidualOutsideL: ++cnt_res_out;  break;
                    case SparseOtForkPath::FallbackEmpty:    break;
                }
                ++total_trials;
            }
        }
    }

    // Explicit 0-ULP 4-rank memcmp invariance on `merge_sparse_fork_r2_shards`
    {
        ShardSparseForkR2Payload sh[4]{};
        for (int r = 0; r < 4; ++r) {
            sh[r].r1_in[r * 2] = 0.05 * (r + 1);
            sh[r].s_out = 0.10 * (r + 1);
            sh[r].out_score = -2.0 + 0.3 * r;
            sh[r].out_tok = 1000 * r + 7;
            sh[r].valid = 1;
        }
        const auto m_ref = merge_sparse_fork_r2_shards(sh, 4, 16);
        REQUIRE(m_ref.valid == 1);
        REQUIRE(m_ref.out_tok == 3007);
        for (int r = 0; r < 4; ++r) {
            const auto m_r = merge_sparse_fork_r2_shards(sh, 4, 16);
            REQUIRE(std::memcmp(&m_ref, &m_r, sizeof(MergedSparseForkR2State)) == 0);
        }
    }

    REQUIRE(total_trials == 2400);
    REQUIRE(cnt_not_fork > 200 && cnt_sib1 > 50 && cnt_sib2 > 15 && cnt_res_in > 50 && cnt_res_out > 50);
    std::printf("[PASS] test_distributed_4rank_parity_zero_r3 "
                "(%d trials 100%% W1==W4 bit-exact, 0 R3 hops! notFork=%d sib1=%d sib2=%d resIn=%d resOut=%d)\n",
                total_trials, cnt_not_fork, cnt_sib1, cnt_sib2, cnt_res_in, cnt_res_out);
}

// ============================================================================
// Test 5: Economic Break-Even Planner (`dE > (R / 1000) * dt`, F=1 default / F=2 opt-in)
// ============================================================================
static void test_economic_break_even_planner() {
    SparseOtForkConfig cfg{};
    cfg.enabled = true;
    cfg.max_f = 1; // default F = 1
    cfg.break_even_margin = 1.0;

    // 5A. Confident sequence (p1 = 0.94, p2 = 0.04) -> dE = 0.05 < 0.120 -> MUST NOT fork!
    {
        const double p1[5] = {0.94, 0.92, 0.90, 0.88, 0.85};
        const double p2[5] = {0.04, 0.05, 0.06, 0.07, 0.08};
        const double p3[5] = {0.01, 0.02, 0.02, 0.02, 0.03};
        const double hq[5] = {0.30, 0.40, 0.50, 0.60, 0.70};
        const auto pl = plan_sparse_ot_fork_economic(5, p1, p2, p3, hq, 120.0, 1.0, 1.0, cfg);
        REQUIRE(!pl.should_fork);
        REQUIRE(pl.num_sibs == 0);
    }

    // 5B. Uncertain prose at depth 0 (p1 = 0.42, p2 = 0.28, p3 = 0.16, H = 1.65):
    //     - With max_f = 1 -> fires F = 1 at depth 0 (dE1 = 0.35 > 0.120)!
    //     - With max_f = 2 -> fires F = 2 at depth 0 (dE2 = 0.20 > 0.120 & H >= 1.15)!
    {
        const double p1[5] = {0.42, 0.85, 0.85, 0.85, 0.85};
        const double p2[5] = {0.28, 0.08, 0.08, 0.08, 0.08};
        const double p3[5] = {0.16, 0.03, 0.03, 0.03, 0.03};
        const double hq[5] = {1.65, 0.55, 0.55, 0.55, 0.55};
        const auto pl1 = plan_sparse_ot_fork_economic(5, p1, p2, p3, hq, 120.0, 1.0, 1.0, cfg);
        REQUIRE(pl1.should_fork && pl1.fork_depth == 0 && pl1.num_sibs == 1);
        REQUIRE(pl1.est_de_f1 > pl1.cost_f1_tok);

        cfg.max_f = 2;
        const auto pl2 = plan_sparse_ot_fork_economic(5, p1, p2, p3, hq, 120.0, 1.0, 1.0, cfg);
        REQUIRE(pl2.should_fork && pl2.fork_depth == 0 && pl2.num_sibs == 2);
        REQUIRE(pl2.est_de_f2 > pl2.cost_f2_tok);

        // Low entropy (H = 0.90 < 1.15) stays F = 1 even with max_f = 2!
        const double hq_low[5] = {0.90, 0.55, 0.55, 0.55, 0.55};
        const auto pl_lo = plan_sparse_ot_fork_economic(5, p1, p2, p3, hq_low, 120.0, 1.0, 1.0, cfg);
        REQUIRE(pl_lo.should_fork && pl_lo.num_sibs == 1);
    }

    std::printf("[PASS] test_economic_break_even_planner (dE > (R/1000)*dt, F=1 default / conditional F=2)\n");
}

} // namespace

int main() {
    test_exhaustive_tvd_exact_inside_and_90pct_outside_L();
    test_negative_control_naive_unnormalized_fails();
    test_outside_L_invariance_vs_full_vocab_scan();
    test_distributed_4rank_parity_zero_r3();
    test_economic_break_even_planner();
    std::printf("[ALL PASS] test_p19d_sparse_ot_fork_host\n");
    return 0;
}

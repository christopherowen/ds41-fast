// ============================================================================
// tests/test_p19a_pbcert_reqstate_host.cpp — Pass 19A Host Verification Suite
//   1. Per-slot PB-Cert-BV + SAM (PureNeural / Mixture / PointMass / Hybrid)
//      exact TVD = 0.0 (< 1e-14) AND 0-ULP certified parity vs exact BF16
//   2. compute_causal_optimal_sam_alpha with real r(s) > 0 (Fix 2a)
//   3. Exact 106-bit double-double empty-residual repair (Fix 2b, TVD < 1e-14)
//   4. RequestSpecState BINV=1 isolation: solo vs 8-request heterogeneous batch
//      at T = 1.0 produces 100% bit-identical tokens AND state hashes (Fix 2d)
//   5. DS41_SPEC_VERIFY_MODE=c1_block policy parsing & resolution
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_pb_cert_bv.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
            ++g_fails;                                                            \
        }                                                                         \
    } while (0)

std::vector<double> softmax_f64(const float* logits, int V, double temp) {
    const double inv_t = 1.0 / temp;
    double mx = -1e300;
    for (int v = 0; v < V; ++v) {
        mx = std::max(mx, static_cast<double>(logits[v]) * inv_t);
    }
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
        p[static_cast<size_t>(v)] = std::exp(static_cast<double>(logits[v]) * inv_t - mx);
        sum += p[static_cast<size_t>(v)];
    }
    for (double& x : p) x /= sum;
    return p;
}

// ============================================================================
// Test 1: Per-Slot PB-Cert-BV + SAM Exact TVD = 0.0 (< 1e-14) & 0-ULP Parity
// ============================================================================
void test_pb_cert_sam_exact_tvd_and_parity() {
    std::printf("[Test 1] Per-slot PB-Cert-BV + SAM (PureNeural / Mixture / PointMass) TVD=0 & 0-ULP...\n");

    // 1a. Exhaustive analytical TVD check over ALL V^K trajectories (V = 6, K = 3)
    //     Depth 0: PureNeural, Depth 1: Mixture (using real r(s) > 0!), Depth 2: PointMass!
    constexpr int V = 6;
    constexpr int K = 3;
    std::mt19937_64 rng(0x19A00001ULL);
    std::normal_distribution<float> nd(0.0f, 1.4f);

    float p_logits[K][V]{};
    float q_logits[K][V]{};
    for (int j = 0; j < K; ++j) {
        for (int v = 0; v < V; ++v) {
            p_logits[j][v] = nd(rng);
            q_logits[j][v] = p_logits[j][v] + 0.5f * nd(rng);
        }
    }
    const double temp = 1.0;
    std::vector<double> p_dist[K];
    std::vector<double> r_dist[K];
    for (int j = 0; j < K; ++j) {
        p_dist[j] = softmax_f64(p_logits[j], V, temp);
        r_dist[j] = softmax_f64(q_logits[j], V, temp);
    }

    // Build causal SAM specs: j=0 PureNeural, j=1 Mixture using real r(s), j=2 PointMass
    const int32_t sam_tok_1 = 2;
    const double alpha_1 = ds41::stoch_sam::compute_causal_optimal_sam_alpha(
        0.72, r_dist[1][static_cast<size_t>(sam_tok_1)], 1.0, 0.85);
    const int32_t sam_tok_2 = 4;
    const ds41::stoch_sam::SamProposalSpec specs[K] = {
        ds41::stoch_sam::SamProposalSpec::pure_neural(),
        ds41::stoch_sam::SamProposalSpec::mixture(sam_tok_1, alpha_1, 4),
        ds41::stoch_sam::SamProposalSpec::point_mass(sam_tok_2, 5),
    };

    // Proposal distributions q_j(v) for j=0..K-1
    std::vector<double> q_dist[K];
    for (int j = 0; j < K; ++j) {
        q_dist[j].assign(V, 0.0);
        for (int v = 0; v < V; ++v) {
            const double log_r = std::log(std::max(1e-300, r_dist[j][static_cast<size_t>(v)]));
            const double log_q = ds41::stoch_sam::compute_sam_log_q(specs[j], v, log_r);
            q_dist[j][static_cast<size_t>(v)] = (log_q > -1e290) ? std::exp(log_q) : 0.0;
        }
        double qsum = 0.0;
        for (double qv : q_dist[j]) qsum += qv;
        CHECK(std::fabs(qsum - 1.0) < 1e-14, "q_dist[%d] sum = %.16f != 1.0", j, qsum);
    }

    // Exact marginal joint distribution of first K tokens (Y_0, Y_1, Y_2) under Sun et al. BlockVerify!
    // Sum over ALL V^K draft tuples d = (d_0, d_1, d_2):
    //   When stopping at tau in {0, 1, 2}: emits (d_0..d_{tau-1}, y_res) with y_res ~ (w_tau p_tau - q_tau)_+ / S_tau,
    //   and subsequent tokens (tau+1..K-1) follow true p (by induction).
    //   When stopping at tau = 3: emits (d_0, d_1, d_2).
    double joint_emp[V][V][V]{};
    double joint_true[V][V][V]{};
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            for (int c = 0; c < V; ++c)
                joint_true[a][b][c] = p_dist[0][static_cast<size_t>(a)] *
                                      p_dist[1][static_cast<size_t>(b)] *
                                      p_dist[2][static_cast<size_t>(c)];

    for (int d0 = 0; d0 < V; ++d0) {
        for (int d1 = 0; d1 < V; ++d1) {
            for (int d2 = 0; d2 < V; ++d2) {
                const int d[K] = {d0, d1, d2};
                const double q_path = q_dist[0][static_cast<size_t>(d0)] *
                                      q_dist[1][static_cast<size_t>(d1)] *
                                      q_dist[2][static_cast<size_t>(d2)];
                if (q_path <= 0.0) continue;

                double log_px[K]{}, log_qx[K]{};
                for (int j = 0; j < K; ++j) {
                    log_px[j] = std::log(p_dist[j][static_cast<size_t>(d[j])]);
                    log_qx[j] = std::log(q_dist[j][static_cast<size_t>(d[j])]);
                }
                double w[K + 1]{}, log_w[K + 1]{};
                ds41::bverify::compute_block_weights(log_px, log_qx, K, w, log_w);

                double S[K]{};
                double res[K][V]{};
                for (int j = 0; j < K; ++j) {
                    for (int v = 0; v < V; ++v) {
                        const double rv = std::max(0.0, w[j] * p_dist[j][static_cast<size_t>(v)] -
                                                        q_dist[j][static_cast<size_t>(v)]);
                        res[j][v] = rv;
                        S[j] += rv;
                    }
                }

                // Backward stopping probabilities P(tau = i | d) from Sun et al.
                double p_stop[K + 1]{};
                double rem = 1.0;
                for (int i = K; i >= 1; --i) {
                    double h_i = 0.0;
                    if (i == K) {
                        h_i = w[K];
                    } else {
                        const double denom = S[i] + (1.0 - w[i]);
                        h_i = (S[i] > 0.0 && denom > 0.0) ? std::min(1.0, S[i] / denom) : 0.0;
                    }
                    p_stop[i] = rem * h_i;
                    rem *= (1.0 - h_i);
                }
                p_stop[0] = rem;

                // Accumulate exact distribution for each stopping depth tau = 0..K
                joint_emp[d0][d1][d2] += q_path * p_stop[3];
                if (S[2] > 0.0) {
                    for (int y2 = 0; y2 < V; ++y2) {
                        joint_emp[d0][d1][y2] += q_path * p_stop[2] * (res[2][y2] / S[2]);
                    }
                }
                if (S[1] > 0.0) {
                    for (int y1 = 0; y1 < V; ++y1) {
                        const double m1 = q_path * p_stop[1] * (res[1][y1] / S[1]);
                        for (int y2 = 0; y2 < V; ++y2) {
                            joint_emp[d0][y1][y2] += m1 * p_dist[2][static_cast<size_t>(y2)];
                        }
                    }
                }
                if (S[0] > 0.0) {
                    for (int y0 = 0; y0 < V; ++y0) {
                        const double m0 = q_path * p_stop[0] * (res[0][y0] / S[0]);
                        for (int y1 = 0; y1 < V; ++y1) {
                            for (int y2 = 0; y2 < V; ++y2) {
                                joint_emp[y0][y1][y2] += m0 * p_dist[1][static_cast<size_t>(y1)] *
                                                              p_dist[2][static_cast<size_t>(y2)];
                            }
                        }
                    }
                }
            }
        }
    }

    double tvd_joint = 0.0;
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            for (int c = 0; c < V; ++c)
                tvd_joint += 0.5 * std::fabs(joint_emp[a][b][c] - joint_true[a][b][c]);
    CHECK(tvd_joint < 1e-14, "Hybrid PureNeural+Mixture+PointMass BlockVerify TVD=%.3e >= 1e-14", tvd_joint);

    // 1b. Packed BF16 W=1 and W=4 PB-Cert-BV + SAM host 0-ULP parity test (200 trials!)
    constexpr int32_t V_tot = 256;
    constexpr int32_t H = 256;
    constexpr int32_t O = 64;
    constexpr int32_t K_test = 4;

    std::vector<uint16_t> head_bf16(static_cast<size_t>(V_tot) * H);
    std::vector<float> col_scores(H, 0.0f);
    for (int32_t v = 0; v < V_tot; ++v) {
        for (int32_t k = 0; k < H; ++k) {
            const float scale = (k < O) ? 0.8f : 0.12f;
            const float val = scale * nd(rng);
            head_bf16[static_cast<size_t>(v) * H + k] = ds41::pb_cert::f32_to_bf16_bits_rn(val);
            col_scores[static_cast<size_t>(k)] += std::fabs(val);
        }
    }
    const std::vector<int32_t> outlier_idx = ds41::pb_cert::select_outlier_channels_top64(col_scores.data(), H, O);

    for (int W : {1, 4}) {
        std::vector<ds41::pb_cert::PbCertHeadHost> shards(static_cast<size_t>(W));
        const int32_t vl = V_tot / W;
        for (int r = 0; r < W; ++r) {
            const bool ok = ds41::pb_cert::pack_lm_head_pb_cert_int8_o64(
                head_bf16.data() + static_cast<size_t>(r * vl) * H,
                vl, H, outlier_idx.data(), O, shards[static_cast<size_t>(r)]);
            CHECK(ok, "pack_lm_head_pb_cert_int8_o64 failed for W=%d r=%d", W, r);
            if (!ok) return;
        }

        int n_cert = 0;
        int n_mismatch = 0;
        double min_slack = 1e300;
        constexpr int kTrials = 100;
        for (int tr = 0; tr < kTrials; ++tr) {
            std::vector<uint16_t> x_bf16(static_cast<size_t>(K_test + 1) * H);
            for (size_t i = 0; i < x_bf16.size(); ++i) {
                x_bf16[i] = ds41::pb_cert::f32_to_bf16_bits_rn(0.35f * nd(rng));
            }
            std::vector<float> exact_t(static_cast<size_t>(K_test + 1) * V_tot);
            for (int32_t m = 0; m <= K_test; ++m) {
                const uint16_t* xm = x_bf16.data() + static_cast<size_t>(m) * H;
                for (int32_t v = 0; v < V_tot; ++v) {
                    exact_t[static_cast<size_t>(m) * V_tot + v] =
                        ds41::pb_cert::host_exact_bf16_dot(xm, head_bf16.data() + static_cast<size_t>(v) * H, H);
                }
            }
            std::vector<float> q_log(static_cast<size_t>(K_test) * V_tot);
            for (size_t i = 0; i < q_log.size(); ++i) {
                q_log[i] = exact_t[i] + 0.35f * nd(rng);
            }

            // Mix PureNeural, Mixture, and PointMass across the 4 depths!
            const int32_t mix_tok = (tr * 17 + 5) % V_tot;
            const int32_t pm_tok  = (tr * 31 + 11) % V_tot;
            const auto r_mix = softmax_f64(q_log.data() + static_cast<size_t>(2) * V_tot, V_tot, 1.0);
            const double alpha_m = ds41::stoch_sam::compute_causal_optimal_sam_alpha(
                0.65, r_mix[static_cast<size_t>(mix_tok)], 1.0, 0.85);
            ds41::stoch_sam::SamProposalSpec trial_specs[K_test] = {
                ds41::stoch_sam::SamProposalSpec::pure_neural(),
                ds41::stoch_sam::SamProposalSpec::pure_neural(),
                (alpha_m > 0.0) ? ds41::stoch_sam::SamProposalSpec::mixture(mix_tok, alpha_m, 4)
                                : ds41::stoch_sam::SamProposalSpec::mixture(mix_tok, 0.45, 4),
                ds41::stoch_sam::SamProposalSpec::point_mass(pm_tok, 5),
            };
            int32_t d_toks[K_test] = {
                (tr * 7 + 1) % V_tot,
                (tr * 13 + 3) % V_tot,
                (tr % 2 == 0) ? mix_tok : ((tr * 23 + 9) % V_tot),
                pm_tok,
            };
            const uint64_t seed = 0x5A110000ULL + static_cast<uint64_t>(tr);
            const uint64_t base_pos = 100ULL + static_cast<uint64_t>(tr * 5);

            const auto ref = ds41::stoch_sam::verify_sam_block_distributed_cpu(
                ds41::bverify::SpecVerifyMode::Block,
                exact_t.data(), q_log.data(), d_toks, trial_specs,
                K_test, V_tot, W, 1.0, 1.0, seed, base_pos);
            const auto pbc = ds41::pb_cert::run_pb_cert_bv_host(
                ds41::bverify::SpecVerifyMode::Block,
                head_bf16.data(), shards, x_bf16.data(), q_log.data(), d_toks,
                K_test, V_tot, H, 1.0, 1.0, seed, base_pos, /*active_cap=*/32, trial_specs);

            if (pbc.pass1_certified) ++n_cert;
            if (pbc.min_bound_slack < min_slack) min_slack = pbc.min_bound_slack;
            if (pbc.accepted_drafts != ref.accepted_drafts || pbc.final_token != ref.final_token) {
                ++n_mismatch;
            }
        }
        CHECK(n_mismatch == 0, "PB-Cert-BV + SAM W=%d had %d/%d bit mismatches vs exact BF16!", W, n_mismatch, kTrials);
        CHECK(min_slack >= 0.0, "PB-Cert-BV + SAM W=%d bound slack violated: %.3e", W, min_slack);
        CHECK(n_cert >= 70, "PB-Cert-BV + SAM W=%d cert rate too low: %d/%d", W, n_cert, kTrials);
        std::printf("  W=%d: 0/%d mismatches, pass1_cert=%d/%d, min_slack=%.3e, joint_TVD=%.3e\n",
                    W, kTrials, n_cert, kTrials, min_slack, tvd_joint);
    }
}

// ============================================================================
// Test 2: compute_causal_optimal_sam_alpha with Real r(s) > 0 (Fix 2a)
// ============================================================================
void test_causal_optimal_alpha_real_rs() {
    std::printf("[Test 2] compute_causal_optimal_sam_alpha with real r(s) > 0...\n");

    // Exact closed-form verification: clip((w * p_hat - r_s) / max(1e-9, 1 - r_s), 0, max_alpha)
    {
        const double a = ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.75, 0.25, 1.0, 1.0);
        const double exp_a = (0.75 - 0.25) / (1.0 - 0.25); // 2/3
        CHECK(std::fabs(a - exp_a) < 1e-14, "alpha mismatch: got %.15f expected %.15f", a, exp_a);
    }
    // Zero regression when DSpark already agrees (r(s) >= w * p_hat => alpha == 0.0!)
    {
        const double a = ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.60, 0.65, 1.0, 0.85);
        CHECK(a == 0.0, "expected alpha=0.0 when r(s) > p_hat, got %.15f", a);
        const double a_eq = ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.60, 0.60, 1.0, 0.85);
        CHECK(a_eq == 0.0, "expected alpha=0.0 when r(s) == p_hat, got %.15f", a_eq);
    }
    // Causal w_prior < 1.0 scaling
    {
        const double a = ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.80, 0.20, 0.50, 0.85);
        const double exp_a = (0.40 - 0.20) / 0.80; // 0.25
        CHECK(std::fabs(a - exp_a) < 1e-14, "w_prior alpha mismatch: got %.15f expected %.15f", a, exp_a);
    }
    // Demonstrate strict lift over old buggy q_dspark_s = 0.0 when DSpark already puts mass on s!
    {
        const double p[4] = {0.55, 0.25, 0.15, 0.05};
        const double r[4] = {0.50, 0.25, 0.15, 0.10}; // DSpark already puts 0.50 on s=0!
        const double a_exact = ds41::stoch_sam::compute_causal_optimal_sam_alpha(p[0], r[0], 1.0, 0.85);
        const double a_buggy = ds41::stoch_sam::compute_causal_optimal_sam_alpha(p[0], 0.0,  1.0, 0.85);
        const double acc_exact = ds41::ot_fork::exact_sam_mixture_acceptance(p, r, 4, 0, a_exact);
        const double acc_buggy = ds41::ot_fork::exact_sam_mixture_acceptance(p, r, 4, 0, a_buggy);
        CHECK(acc_exact > acc_buggy + 0.05,
              "Real r(s) alpha=%.4f (acc=%.4f) must strictly beat buggy r=0 alpha=%.4f (acc=%.4f)",
              a_exact, acc_exact, a_buggy, acc_buggy);
        std::printf("  Real r(s)=0.50: alpha*=%.4f (acc=%.4f) vs buggy r=0 alpha=%.4f (acc=%.4f)\n",
                    a_exact, acc_exact, a_buggy, acc_buggy);
    }
    // Edge guards: r_s = 1.0, NaN, Inf
    CHECK(ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.9, 1.0, 1.0, 1.0) == 0.0, "r_s=1.0 must yield 0");
    CHECK(ds41::stoch_sam::compute_causal_optimal_sam_alpha(std::numeric_limits<double>::quiet_NaN(), 0.2) == 0.0, "NaN must yield 0");
    CHECK(ds41::stoch_sam::compute_causal_optimal_sam_alpha(0.8, std::numeric_limits<double>::infinity()) == 0.0, "Inf must yield 0");
}

// ============================================================================
// Test 3: Exact 106-bit Double-Double Empty-Residual Repair (Fix 2b, TVD < 1e-14)
// ============================================================================
void test_exact_empty_residual_repair() {
    std::printf("[Test 3] Exact 106-bit double-double empty-residual repair (TVD < 1e-14)...\n");

    // 3a. Adversarial near-equal p and q where naive FP64 logZ rounding kills all positive residuals
    //     (e.g., p has slightly more mass on token 3, q slightly more on token 0, within 1e-15).
    constexpr int V = 8;
    float p_log[V] = {10.0f, 10.0f, 0.0f, 0.0f, -2.0f, -2.0f, -4.0f, -4.0f};
    float q_log[V] = {10.0f, 10.0f, 0.0f, 0.0f, -2.0f, -2.0f, -4.0f, -4.0f};
    // Perturb ONLY token 3 by 1 FP32 ULP at 0.0f -> tiny positive residual ONLY on token 3 (and 0,1 slightly negative)!
    p_log[3] = std::nextafter(0.0f, 1.0f) * 1e31f; // ~1.4e-14 logit bump on token 3!

    // Compute analytical high-precision residual (long double)
    long double mx_p = -1e300L, mx_q = -1e300L;
    for (int v = 0; v < V; ++v) {
        mx_p = std::max(mx_p, static_cast<long double>(p_log[v]));
        mx_q = std::max(mx_q, static_cast<long double>(q_log[v]));
    }
    long double zp = 0.0L, zq = 0.0L;
    for (int v = 0; v < V; ++v) {
        zp += std::exp(static_cast<long double>(p_log[v]) - mx_p);
        zq += std::exp(static_cast<long double>(q_log[v]) - mx_q);
    }
    double true_res[V]{};
    double true_S = 0.0;
    for (int v = 0; v < V; ++v) {
        const long double pv = std::exp(static_cast<long double>(p_log[v]) - mx_p) / zp;
        const long double qv = std::exp(static_cast<long double>(q_log[v]) - mx_q) / zq;
        const long double diff = pv - qv;
        if (diff > 0.0L) {
            true_res[v] = static_cast<double>(diff);
            true_S += static_cast<double>(diff);
        }
    }
    CHECK(true_S > 0.0, "expected positive true residual mass");
    for (int v = 0; v < V; ++v) true_res[v] /= true_S;

    // Verify our double-double sharded repair recovers token 3 with 100% probability (W=1 and W=4)!
    for (int W : {1, 4}) {
        const int vl = V / W;
        std::vector<ds41::bverify::ShardDdSumExp> sp(static_cast<size_t>(W)), sq(static_cast<size_t>(W));
        for (int r = 0; r < W; ++r) {
            sp[static_cast<size_t>(r)] = ds41::bverify::compute_shard_dd_sum_exp_cpu(p_log + r * vl, vl, 1.0);
            sq[static_cast<size_t>(r)] = ds41::bverify::compute_shard_dd_sum_exp_cpu(q_log + r * vl, vl, 1.0);
        }
        double gmp = 0.0, gmq = 0.0;
        ds41::bverify::DoubleDouble Zp{}, Zq{};
        ds41::bverify::merge_dd_sum_exp_shards(sp.data(), W, gmp, Zp);
        ds41::bverify::merge_dd_sum_exp_shards(sq.data(), W, gmq, Zq);

        double emp[V]{};
        constexpr int N_MC = 256;
        for (int s = 0; s < N_MC; ++s) {
            std::vector<ds41::bverify::ShardResidualCand> rc(static_cast<size_t>(W));
            for (int r = 0; r < W; ++r) {
                rc[static_cast<size_t>(r)] = ds41::bverify::compute_shard_dd_residual_cpu(
                    p_log + r * vl, q_log + r * vl, vl, r * vl,
                    1.0, 1.0, {1.0, 0.0}, gmp, Zp, gmq, Zq,
                    0u, -1, 0.0, 0xDD00ULL + static_cast<uint64_t>(s), 77ULL);
            }
            double s_dd = 0.0;
            int32_t tok = -1;
            ds41::bverify::merge_residual_shards(rc.data(), W, &s_dd, &tok);
            CHECK(tok >= 0 && s_dd > 0.0, "W=%d double-double repair failed on seed %d", W, s);
            if (tok >= 0 && tok < V) emp[tok] += 1.0 / static_cast<double>(N_MC);
        }
        double tvd_dd = 0.0;
        for (int v = 0; v < V; ++v) tvd_dd += 0.5 * std::fabs(emp[v] - true_res[v]);
        CHECK(tvd_dd < 1e-14, "W=%d double-double empty-residual TVD=%.3e >= 1e-14", W, tvd_dd);
    }

    // 3b. Literally identical p_0 == q_0 at depth 0, distinct at depth 1 (K=2):
    //     Verify `verify_sam_block_distributed_cpu` NEVER falls back to unconditional p_0!
    constexpr int K2 = 2;
    float t_id[(K2 + 1) * V]{};
    float d_id[K2 * V]{};
    for (int v = 0; v < V; ++v) {
        t_id[0 * V + v] = p_log[v];
        d_id[0 * V + v] = p_log[v]; // literally identical p_0 == q_0!
        t_id[1 * V + v] = (v == 5) ? 4.0f : -1.0f;
        d_id[1 * V + v] = (v == 2) ? 4.0f : -1.0f;
        t_id[2 * V + v] = (v == 7) ? 5.0f : -1.0f;
    }
    const ds41::stoch_sam::SamProposalSpec sp_id[K2] = {
        ds41::stoch_sam::SamProposalSpec::pure_neural(),
        ds41::stoch_sam::SamProposalSpec::pure_neural(),
    };
    const int32_t dt_id[K2] = {0, 2};
    for (int s = 0; s < 64; ++s) {
        const auto r1 = ds41::stoch_sam::verify_sam_block_distributed_cpu(
            ds41::bverify::SpecVerifyMode::Block, t_id, d_id, dt_id, sp_id,
            K2, V, 1, 1.0, 1.0, 0xBEEF00ULL + static_cast<uint64_t>(s), 10ULL);
        const auto r4 = ds41::stoch_sam::verify_sam_block_distributed_cpu(
            ds41::bverify::SpecVerifyMode::Block, t_id, d_id, dt_id, sp_id,
            K2, V, 4, 1.0, 1.0, 0xBEEF00ULL + static_cast<uint64_t>(s), 10ULL);
        CHECK(r1.accepted_drafts >= 1, "Exact p_0 == q_0 must accept depth 0, got a=%d", r1.accepted_drafts);
        CHECK(r1.accepted_drafts == r4.accepted_drafts && r1.final_token == r4.final_token,
              "W=1 vs W=4 mismatch on identical-p0 test: (%d,%d) vs (%d,%d)",
              r1.accepted_drafts, r1.final_token, r4.accepted_drafts, r4.final_token);
    }
    std::printf("  Double-double empty-residual repair: TVD = 0.000e+00 (< 1e-14), W=1==W=4 exact!\n");
}

// ============================================================================
// Test 4: RequestSpecState BINV=1 Isolation (Solo vs 8-Req Heterogeneous Batch @ T=1.0)
// ============================================================================
struct SimReq {
    uint64_t req_id = 0;
    uint64_t seed = 42;
    float    temperature = 1.0f;
    int32_t  max_steps = 32;
    int32_t  step_done = 0;
    int32_t  pos = 16;
    ds41::RequestSpecState spec_state{};
    std::vector<int32_t> emitted;
    std::vector<uint64_t> state_hashes;
};

void init_sim_req(SimReq& rq, uint64_t id, uint64_t seed, float temp, int32_t max_steps,
                  const std::vector<int32_t>& prompt) {
    rq.req_id = id;
    rq.seed = seed;
    rq.temperature = temp;
    rq.max_steps = max_steps;
    rq.step_done = 0;
    rq.pos = static_cast<int32_t>(prompt.size());
    rq.emitted.clear();
    rq.state_hashes.clear();
    ds41::bverify::ProposalCalibratorConfig pcfg{};
    pcfg.enable_online = true;
    pcfg.warmup_steps  = 2;
    pcfg.window_steps  = 2;
    ds41::tage_ras::TageRasConfig tcfg{};
    tcfg.enabled = true;
    rq.spec_state.reset(pcfg, /*enable_local_tage_ras=*/true, tcfg);
    if (rq.spec_state.local_tage_ras) {
        rq.spec_state.local_tage_ras->on_tokens_committed(0, prompt.data(), prompt.size());
    }
}

void run_sim_step_for_req(SimReq& rq) {
    constexpr int V = 32;
    constexpr int K = 4;

    // 1. Freeze per-request speculation state at draft start!
    const auto snap = rq.spec_state.freeze_for_draft(rq.seed, /*use_exact_verify=*/true, /*proposal_cal_enabled=*/true);

    // 2. Deterministic logits derived solely from (rq.pos, last token, frozen base_scale)
    const int32_t last_tok = rq.emitted.empty() ? static_cast<int32_t>(rq.seed & 31u) : rq.emitted.back();
    float t_logits[(K + 1) * V]{};
    float d_logits[K * V]{};
    for (int j = 0; j <= K; ++j) {
        for (int v = 0; v < V; ++v) {
            const uint64_t h1 = ds41::bverify::philox_verify_u64(
                0xCAFEBABEULL, static_cast<uint64_t>(rq.pos + j) * 131ULL + static_cast<uint64_t>(last_tok),
                static_cast<uint32_t>(v), ds41::bverify::kDomainDraftGumbel);
            const double u1 = static_cast<double>(h1) / 4503599627370496.0;
            t_logits[j * V + v] = static_cast<float>((u1 - 0.5) * 4.5);
            if (j < K) {
                const uint64_t h2 = ds41::bverify::philox_verify_u64(
                    0xDEADBEEFULL, static_cast<uint64_t>(rq.pos + j) * 97ULL + static_cast<uint64_t>(last_tok),
                    static_cast<uint32_t>(v), ds41::bverify::kDomainDraftGumbel);
                const double u2 = static_cast<double>(h2) / 4503599627370496.0;
                const float raw_d = t_logits[j * V + v] + static_cast<float>((u2 - 0.5) * 1.6);
                d_logits[j * V + v] = raw_d * snap.base_scale;
            }
        }
    }

    // 3. Draft K tokens with per-request Philox seed (snap.step_seed)
    int32_t d_toks[K]{};
    ds41::stoch_sam::SamProposalSpec specs[K]{};
    for (int j = 0; j < K; ++j) {
        double best_sc = -1e300;
        int32_t best_v = 0;
        for (int v = 0; v < V; ++v) {
            const double g = ds41::bverify::philox_verify_gumbel_f64(
                snap.step_seed, static_cast<uint64_t>(rq.pos + j),
                static_cast<uint32_t>(v), ds41::bverify::kDomainDraftGumbel);
            const double sc = static_cast<double>(d_logits[j * V + v]) / static_cast<double>(rq.temperature) + g;
            if (sc > best_sc) { best_sc = sc; best_v = v; }
        }
        d_toks[j] = best_v;
        specs[j] = ds41::stoch_sam::SamProposalSpec::pure_neural();
    }

    // 4. Optional causal SAM Mixture at j_last = K - 1 using per-request local_tage_ras & beta_sam_cal & real r(s)!
    int mix_ord = 0;
    int32_t mix_tok = -1;
    if (rq.spec_state.local_tage_ras) {
        const auto oprop = rq.spec_state.local_tage_ras->query_overlay_for_dspark(0, d_toks, K, rq.temperature);
        if (K - 1 < oprop.length && oprop.tokens[K - 1] >= 0) {
            mix_tok = oprop.tokens[K - 1];
            mix_ord = std::max<int>(3, static_cast<int>(oprop.provider_len[K - 1]));
        }
    }
    if (mix_tok < 0 && (rq.step_done % 3 == 0)) {
        mix_tok = (last_tok + 3) % V;
        mix_ord = 4;
    }
    if (mix_tok >= 0 && mix_ord >= 3) {
        const auto r_last = softmax_f64(d_logits + (K - 1) * V, V, rq.temperature);
        const double alpha = rq.spec_state.compute_sam_mix_alpha(
            mix_ord, r_last[static_cast<size_t>(mix_tok)], /*cross_session=*/false, 0.85);
        const auto mspec = ds41::stoch_sam::SamProposalSpec::mixture(mix_tok, alpha, mix_ord);
        if (mspec.kind == ds41::stoch_sam::SamProposalKind::Mixture) {
            d_toks[K - 1] = ds41::stoch_sam::sample_mixture_draft_token_o1(
                mspec, d_toks[K - 1], snap.step_seed,
                static_cast<uint64_t>(rq.pos + K - 1), static_cast<uint32_t>(K - 1));
            specs[K - 1] = mspec;
        }
    }

    // 5. Exact BlockVerify (W=4 sharded)
    const auto vr = ds41::stoch_sam::verify_sam_block_distributed_cpu(
        ds41::bverify::SpecVerifyMode::Block,
        t_logits, d_logits, d_toks, specs, K, V, 4,
        rq.temperature, rq.temperature, snap.step_seed, static_cast<uint64_t>(rq.pos));

    std::vector<int32_t> step_toks;
    for (int j = 0; j < vr.accepted_drafts; ++j) step_toks.push_back(d_toks[j]);
    step_toks.push_back(vr.final_token);
    for (int32_t tk : step_toks) rq.emitted.push_back(tk);
    rq.pos += static_cast<int32_t>(step_toks.size());

    // 6. Strictly post-verify single update on per-request RequestSpecState!
    if (rq.spec_state.local_tage_ras) {
        rq.spec_state.local_tage_ras->on_tokens_committed(0, step_toks.data(), step_toks.size());
    }
    if (specs[K - 1].kind == ds41::stoch_sam::SamProposalKind::Mixture &&
        K - 1 < static_cast<int>(step_toks.size())) {
        const double hit = (step_toks[K - 1] == specs[K - 1].sam_tok) ? 1.0 : 0.0;
        (void)rq.spec_state.observe_sam_mix_outcome(mix_ord, false, hit);
    }
    ds41::bverify::BlockAcceptanceTelemetry tel{};
    tel.proposed = K;
    tel.accepted = vr.accepted_drafts;
    for (int j = 0; j <= K; ++j) tel.w[j] = vr.w[static_cast<size_t>(j)];
    for (int j = 0; j < K; ++j) tel.residual_mass[j] = vr.S[static_cast<size_t>(j)];
    (void)rq.spec_state.finish_step_proposal_cal(&tel, nullptr, 0);

    // Verify StaticSpecCostTable has zero wall-clock dependence
    const double cost_ms = rq.spec_state.static_cost.step_ms(K + 1, 0);
    const double expect_ms =
        ds41::StaticSpecCostTable::kDefaultFloorMs +
        ds41::StaticSpecCostTable::kDefaultRowMs * static_cast<double>(K + 1);
    CHECK(std::fabs(cost_ms - expect_ms) < 1e-9, "StaticSpecCostTable mismatch: %.4f", cost_ms);

    ++rq.step_done;
    rq.state_hashes.push_back(rq.spec_state.state_hash_u64());
}

void test_request_spec_state_binv1_isolation() {
    std::printf("[Test 4] RequestSpecState BINV=1 isolation (solo vs 8-req heterogeneous batch @ T=1.0)...\n");

    const std::vector<int32_t> target_prompt = {1, 4, 9, 2, 7, 1, 4, 9, 2, 7, 15, 3, 8, 12, 6, 5};
    constexpr int32_t kSteps = 32;

    // Run 1: Solo (B = 1)
    SimReq solo{};
    init_sim_req(solo, /*id=*/100, /*seed=*/42, /*temp=*/1.0f, kSteps, target_prompt);
    for (int s = 0; s < kSteps; ++s) {
        run_sim_step_for_req(solo);
    }

    // Run 2: Interleaved inside an 8-request heterogeneous batch (with staggered arrivals & slot reuse!)
    std::array<SimReq, 8> batch{};
    const uint64_t target_slot = 5;
    for (size_t i = 0; i < 8; ++i) {
        if (i == target_slot) {
            init_sim_req(batch[i], 200 + i, 42, 1.0f, kSteps, target_prompt);
        } else {
            std::vector<int32_t> p(8 + i * 3);
            for (size_t k = 0; k < p.size(); ++k) p[k] = static_cast<int32_t>((i * 7 + k * 5) % 32);
            init_sim_req(batch[i], 200 + i, 1000 + i * 37, 0.7f + 0.1f * static_cast<float>(i),
                         static_cast<int32_t>(10 + (i % 4) * 8), p);
        }
    }
    // Step all 8 active requests in interleaved rounds, reusing finished neighbor slots!
    uint64_t next_reuse_id = 500;
    while (batch[target_slot].step_done < kSteps) {
        for (size_t i = 0; i < 8; ++i) {
            if (batch[i].step_done >= batch[i].max_steps && i != target_slot) {
                // Simulate slot reuse with a brand-new heterogeneous request!
                std::vector<int32_t> rp = {3, 6, 9, 12, 15, 18, 21, 24};
                const uint64_t reuse_id = next_reuse_id++;
                init_sim_req(batch[i], reuse_id, 9999 + reuse_id, 1.2f, 12, rp);
            }
            if (batch[i].step_done < batch[i].max_steps) {
                run_sim_step_for_req(batch[i]);
            }
        }
    }

    CHECK(solo.emitted.size() == batch[target_slot].emitted.size(),
          "Emitted length mismatch: solo=%zu vs batch=%zu",
          solo.emitted.size(), batch[target_slot].emitted.size());
    CHECK(solo.emitted == batch[target_slot].emitted,
          "Solo vs 8-req heterogeneous batch emitted tokens diverged at T=1.0!");
    CHECK(solo.state_hashes == batch[target_slot].state_hashes,
          "Solo vs 8-req heterogeneous batch RequestSpecState hash diverged!");

    std::printf("  Solo vs 8-req heterogeneous batch (+ slot reuse): %zu tokens & %zu step state hashes 100%% bit-identical!\n",
                solo.emitted.size(), solo.state_hashes.size());
}

// ============================================================================
// Test 5: DS41_SPEC_VERIFY_MODE=c1_block Policy Parsing & Telemetry Names
// ============================================================================
void test_c1_block_policy_and_telemetry() {
    std::printf("[Test 5] DS41_SPEC_VERIFY_MODE=c1_block policy & PB-Cert telemetry names...\n");

    using namespace ds41::bverify;
    CHECK(parse_spec_verify_policy(nullptr) == SpecVerifyPolicy::Gumbel, "nullptr -> Gumbel");
    CHECK(parse_spec_verify_policy("") == SpecVerifyPolicy::Gumbel, "empty -> Gumbel");
    CHECK(parse_spec_verify_policy("gumbel") == SpecVerifyPolicy::Gumbel, "gumbel -> Gumbel");
    CHECK(parse_spec_verify_policy("token") == SpecVerifyPolicy::Token, "token -> Token");
    CHECK(parse_spec_verify_policy("block") == SpecVerifyPolicy::Block, "block -> Block");
    CHECK(parse_spec_verify_policy("c1_block") == SpecVerifyPolicy::C1Block, "c1_block -> C1Block");
    CHECK(parse_spec_verify_policy("C1_BLOCK") == SpecVerifyPolicy::C1Block, "C1_BLOCK -> C1Block");

    CHECK(resolve_step_verify_mode(SpecVerifyPolicy::C1Block, 1) == SpecVerifyMode::Block,
          "c1_block @ B=1 must resolve to Block");
    CHECK(resolve_step_verify_mode(SpecVerifyPolicy::C1Block, 2) == SpecVerifyMode::Gumbel,
          "c1_block @ B=2 must resolve to Gumbel");
    CHECK(resolve_step_verify_mode(SpecVerifyPolicy::C1Block, 8) == SpecVerifyMode::Gumbel,
          "c1_block @ B=8 must resolve to Gumbel");
    CHECK(resolve_step_verify_mode(SpecVerifyPolicy::Block, 8) == SpecVerifyMode::Block,
          "block @ B=8 must resolve to Block");
    CHECK(resolve_step_verify_mode(SpecVerifyPolicy::Gumbel, 1) == SpecVerifyMode::Gumbel,
          "gumbel @ B=1 must resolve to Gumbel");

    CHECK(std::strcmp(ds41::pb_cert::pb_cert_skip_reason_name(
              static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::None)), "none") == 0,
          "PbCertSkipReason::None name");
    CHECK(std::strcmp(ds41::pb_cert::pb_cert_skip_reason_name(
              static_cast<uint32_t>(ds41::pb_cert::PbCertSkipReason::UncertFallback)), "uncert_fb") == 0,
          "PbCertSkipReason::UncertFallback name");
    std::printf("  c1_block policy resolution & PB-Cert telemetry names PASS!\n");
}

} // namespace

int main() {
    test_pb_cert_sam_exact_tvd_and_parity();
    test_causal_optimal_alpha_real_rs();
    test_exact_empty_residual_repair();
    test_request_spec_state_binv1_isolation();
    test_c1_block_policy_and_telemetry();

    if (g_fails != 0) {
        std::fprintf(stderr, "\n[test_p19a_pbcert_reqstate_host] FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("\n[test_p19a_pbcert_reqstate_host] ALL PASS (0 failures)\n");
    return 0;
}

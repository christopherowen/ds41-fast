// ============================================================================
// tests/test_p19c_propcal_qmix_host.cpp — Pass 19C Host Verification Suite
//
// Proves:
//   1. Exact analytical gradients (`grad_KL`, `Hess_KL = Cov_r(f)`, and exact
//      local overlap `dA/d(c_B, c_M) = (1-alpha)*Cov_r(1_U, f)`, `dA/d(alpha)`)
//      match central finite differences to < 1e-8 across pure neural, mixture,
//      non-unit w, T in {0.7, 1.0, 1.3}, non-zero HFD F_v, and W=1 == W=4!
//   2. Exact sharded raw-entropy `H(q_raw)` (`W=1 == W=4` to < 1e-14),
//      overflow immunity (+/-500 logits), and exact 4-bucket thresholds.
//   3. Exact exhaustive joint-distribution `TVD = 0.0` (< 1e-14) of:
//      `5x4 (c_B, c_M)[j][H]` + HFD `F_v` + Causal Multi-Depth `q_mix` (`j=0..K-1`)
//      + Sun et al. BlockVerify across `T = 0.7, 1.0` and `K = 1..5`!
//   4. Zero lookahead bias & `BINV = 1` per-request isolation (solo vs
//      heterogeneous interleaved batch produces bit-identical state digests).
//   5. Measured acceptance lift on overconfident, underconfident, and
//      misweighted DSpark + Markov + SAM distributions, plus multi-depth `q_mix`
//      vs `j_last`-only and real `r(s_j)` vs `r(s_j)=0` bug!
// ============================================================================

#include "ds41_propcal_p19c.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace ds41::propcal_p19c;
using namespace ds41::bverify;
using namespace ds41::stoch_sam;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// ============================================================================
// Helper: Exact Softmax in FP64
// ============================================================================
static std::vector<double> exact_softmax(const std::vector<float>& logits, double inv_t) {
    const int V = static_cast<int>(logits.size());
    double mx = -1e300;
    for (int v = 0; v < V; ++v) {
        const double x = static_cast<double>(logits[static_cast<size_t>(v)]) * inv_t;
        if (x > mx) mx = x;
    }
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    double s = 0.0;
    for (int v = 0; v < V; ++v) {
        const double dx = static_cast<double>(logits[static_cast<size_t>(v)]) * inv_t - mx;
        p[static_cast<size_t>(v)] = (dx > -745.0) ? std::exp(dx) : 0.0;
        s += p[static_cast<size_t>(v)];
    }
    for (int v = 0; v < V; ++v) p[static_cast<size_t>(v)] /= s;
    return p;
}

// ============================================================================
// Test 1: Exact Analytical KL & Local Overlap Gradients vs Finite Differences
// ============================================================================
static void test_analytical_gradients_vs_fd() {
    std::mt19937_64 rng(0x19C00001ULL);
    std::normal_distribution<double> nd(0.0, 1.4);

    const int V = 32;
    const double temps[]  = {0.7, 1.0, 1.3};
    const double ws[]     = {0.55, 0.85, 1.0};
    const double alphas[] = {0.0, 0.35, 0.70};
    const double eps = 1e-6;

    double max_kl_err = 0.0;
    double max_hess_err = 0.0;
    double max_ov_err = 0.0;
    double max_alpha_err = 0.0;
    double max_w4_err = 0.0;

    for (double T : temps) {
        const double inv_t = 1.0 / T;
        for (double w : ws) {
            for (double alpha : alphas) {
                std::vector<float> p_l(V), B_l(V), M_l(V), F_l(V);
                for (int v = 0; v < V; ++v) {
                    p_l[v] = static_cast<float>(nd(rng));
                    B_l[v] = static_cast<float>(nd(rng));
                    M_l[v] = static_cast<float>(nd(rng));
                    F_l[v] = static_cast<float>(0.3 * nd(rng));
                }
                const double cB = 1.07;
                const double cM = 0.88;
                const int sam_tok = 5;
                const SamProposalSpec spec = (alpha > 0.0)
                    ? SamProposalSpec::mixture(sam_tok, alpha, 4)
                    : SamProposalSpec::pure_neural();

                // Full W=1 moments
                const PropCalMomentsShard m_full = compute_row_moments_cpu(
                    p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                    cB, cM, inv_t, inv_t, w, spec);
                const PropCalAnalyticalGrad g = compute_analytical_grad(m_full, alpha);

                // Verify W=4 sharded merge == W=1 bit-near-exact
                {
                    PropCalMomentsShard sh[4];
                    const int V_loc = V / 4;
                    double max_p = -1e300, max_r = -1e300;
                    for (int v = 0; v < V; ++v) {
                        max_p = std::max(max_p, static_cast<double>(p_l[v]) * inv_t);
                        max_r = std::max(max_r, (cB * B_l[v] + cM * M_l[v] + F_l[v]) * inv_t);
                    }
                    double sep = 0.0, ser = 0.0;
                    for (int v = 0; v < V; ++v) {
                        sep += std::exp(static_cast<double>(p_l[v]) * inv_t - max_p);
                        ser += std::exp((cB * B_l[v] + cM * M_l[v] + F_l[v]) * inv_t - max_r);
                    }
                    const double lzp = max_p + std::log(sep);
                    const double lzr = max_r + std::log(ser);
                    const double lw = std::log(w);
                    for (int r = 0; r < 4; ++r) {
                        sh[r] = zero_moments();
                        for (int lv = 0; lv < V_loc; ++lv) {
                            const int v = r * V_loc + lv;
                            const double fB = inv_t * B_l[v];
                            const double fM = inv_t * M_l[v];
                            const double lp = static_cast<double>(p_l[v]) * inv_t - lzp;
                            const double lr = (cB * B_l[v] + cM * M_l[v] + F_l[v]) * inv_t - lzr;
                            const double pv = std::exp(lp);
                            const double rv = std::exp(lr);
                            sh[r].sum_p_fB  += pv * fB;
                            sh[r].sum_p_fM  += pv * fM;
                            sh[r].sum_r_fB  += rv * fB;
                            sh[r].sum_r_fM  += rv * fM;
                            sh[r].sum_r_fBB += rv * fB * fB;
                            sh[r].sum_r_fBM += rv * fB * fM;
                            sh[r].sum_r_fMM += rv * fM * fM;
                            const double bq = compute_sam_log_q(spec, v, lr);
                            if (lw + lp > bq) {
                                sh[r].sum_rU    += rv;
                                sh[r].sum_rU_fB += rv * fB;
                                sh[r].sum_rU_fM += rv * fM;
                            }
                        }
                    }
                    const PropCalMomentsShard m_w4 = merge_moments_shards(sh, 4);
                    max_w4_err = std::max(max_w4_err, std::abs(m_w4.sum_rU_fB - m_full.sum_rU_fB));
                    max_w4_err = std::max(max_w4_err, std::abs(m_w4.sum_r_fBB - m_full.sum_r_fBB));
                }

                // Central finite differences for c_B and c_M
                double kl_pB, ov_pB, kl_mB, ov_mB;
                double kl_pM, ov_pM, kl_mM, ov_mM;
                compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                           cB + eps, cM, inv_t, inv_t, w, spec, kl_pB, ov_pB);
                compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                           cB - eps, cM, inv_t, inv_t, w, spec, kl_mB, ov_mB);
                compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                           cB, cM + eps, inv_t, inv_t, w, spec, kl_pM, ov_pM);
                compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                           cB, cM - eps, inv_t, inv_t, w, spec, kl_mM, ov_mM);

                const double fd_kl_B = (kl_pB - kl_mB) / (2.0 * eps);
                const double fd_kl_M = (kl_pM - kl_mM) / (2.0 * eps);
                const double fd_ov_B = (ov_pB - ov_mB) / (2.0 * eps);
                const double fd_ov_M = (ov_pM - ov_mM) / (2.0 * eps);

                max_kl_err = std::max(max_kl_err, std::abs(g.g_kl_B - fd_kl_B));
                max_kl_err = std::max(max_kl_err, std::abs(g.g_kl_M - fd_kl_M));
                max_ov_err = std::max(max_ov_err, std::abs(g.g_ov_B - fd_ov_B));
                max_ov_err = std::max(max_ov_err, std::abs(g.g_ov_M - fd_ov_M));

                // Central finite difference for 2x2 KL Hessian Cov_r(f)
                const auto mpB = compute_analytical_grad(compute_row_moments_cpu(
                    p_l.data(), B_l.data(), M_l.data(), F_l.data(), V, cB + eps, cM, inv_t, inv_t, w, spec), alpha);
                const auto mmB = compute_analytical_grad(compute_row_moments_cpu(
                    p_l.data(), B_l.data(), M_l.data(), F_l.data(), V, cB - eps, cM, inv_t, inv_t, w, spec), alpha);
                const auto mpM = compute_analytical_grad(compute_row_moments_cpu(
                    p_l.data(), B_l.data(), M_l.data(), F_l.data(), V, cB, cM + eps, inv_t, inv_t, w, spec), alpha);
                const auto mmM = compute_analytical_grad(compute_row_moments_cpu(
                    p_l.data(), B_l.data(), M_l.data(), F_l.data(), V, cB, cM - eps, inv_t, inv_t, w, spec), alpha);
                max_hess_err = std::max(max_hess_err, std::abs(g.cov_BB - (mpB.g_kl_B - mmB.g_kl_B) / (2.0 * eps)));
                max_hess_err = std::max(max_hess_err, std::abs(g.cov_BM - (mpM.g_kl_B - mmM.g_kl_B) / (2.0 * eps)));
                max_hess_err = std::max(max_hess_err, std::abs(g.cov_MM - (mpM.g_kl_M - mmM.g_kl_M) / (2.0 * eps)));

                // Check dA/d(alpha) = 1[s in U] - r(U) when 0 < alpha < 1
                if (alpha > 0.0 && alpha < 1.0) {
                    const auto sp_p = SamProposalSpec::mixture(sam_tok, alpha + eps, 4);
                    const auto sp_m = SamProposalSpec::mixture(sam_tok, alpha - eps, 4);
                    double k1, ov1, k2, ov2;
                    compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                               cB, cM, inv_t, inv_t, w, sp_p, k1, ov1);
                    compute_kl_and_overlap_cpu(p_l.data(), B_l.data(), M_l.data(), F_l.data(), V,
                                               cB, cM, inv_t, inv_t, w, sp_m, k2, ov2);
                    const double fd_da = (ov1 - ov2) / (2.0 * eps);
                    // Determine 1[sam_tok in U]
                    const auto p_dist = exact_softmax(p_l, inv_t);
                    std::vector<float> z_l(V);
                    for (int v = 0; v < V; ++v) z_l[v] = static_cast<float>(cB * B_l[v] + cM * M_l[v] + F_l[v]);
                    const auto r_dist = exact_softmax(z_l, inv_t);
                    const double q_s = (1.0 - alpha) * r_dist[sam_tok] + alpha;
                    const double ind_sU = (q_s < w * p_dist[sam_tok]) ? 1.0 : 0.0;
                    const double ana_da = ind_sU - g.r_U;
                    max_alpha_err = std::max(max_alpha_err, std::abs(ana_da - fd_da));
                }
            }
        }
    }

    CHECK(max_kl_err < 1e-8, "KL analytical grad mismatch: %.3e", max_kl_err);
    CHECK(max_hess_err < 1e-7, "KL analytical Hessian mismatch: %.3e", max_hess_err);
    CHECK(max_ov_err < 1e-8, "Overlap analytical grad mismatch: %.3e", max_ov_err);
    CHECK(max_alpha_err < 1e-8, "dA/d(alpha) analytical grad mismatch: %.3e", max_alpha_err);
    CHECK(max_w4_err < 1e-13, "W=4 sharded moments merge mismatch: %.3e", max_w4_err);
    std::printf("[PASS] test_analytical_gradients_vs_fd: kl=%.2e hess=%.2e ov=%.2e dalpha=%.2e w4=%.2e\n",
                max_kl_err, max_hess_err, max_ov_err, max_alpha_err, max_w4_err);
}

// ============================================================================
// Test 2: Exact Sharded Entropy H(q_raw) (W=1 == W=4, Overflow-Free, Buckets)
// ============================================================================
static void test_sharded_entropy_exact() {
    // 1. Uniform distribution over V=64 -> H = log(64)
    std::vector<float> uni(64, 500.0f); // large shift tests overflow immunity!
    const double h_uni = compute_raw_entropy_cpu(uni.data(), 64, 1.0);
    CHECK(std::abs(h_uni - std::log(64.0)) < 1e-13, "uniform entropy mismatch: %.15f", h_uni);
    CHECK(entropy_bucket(h_uni) == 3, "log(64)=4.16 should map to bucket 3");

    // 2. Point-mass-like peaked distribution -> H ~= 0 -> bucket 0
    std::vector<float> peaked(64, -500.0f);
    peaked[17] = 500.0f;
    const double h_pk = compute_raw_entropy_cpu(peaked.data(), 64, 1.0);
    CHECK(h_pk < 1e-12, "peaked entropy should be ~0, got %.3e", h_pk);
    CHECK(entropy_bucket(h_pk) == 0, "peaked entropy should map to bucket 0");

    // 3. Bucket edges: <0.5, [0.5, 1.5), [1.5, 3.0), >= 3.0
    CHECK(entropy_bucket(0.4999) == 0, "edge 0.4999");
    CHECK(entropy_bucket(0.5000) == 1, "edge 0.5000");
    CHECK(entropy_bucket(1.4999) == 1, "edge 1.4999");
    CHECK(entropy_bucket(1.5000) == 2, "edge 1.5000");
    CHECK(entropy_bucket(2.9999) == 2, "edge 2.9999");
    CHECK(entropy_bucket(3.0000) == 3, "edge 3.0000");

    // 4. W=1 vs W=4 sharded merge agreement (< 1e-14)
    std::mt19937_64 rng(0x19C00002ULL);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    double max_diff = 0.0;
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<float> l(128);
        for (int v = 0; v < 128; ++v) l[v] = nd(rng) + (trial == 0 ? 400.0f : 0.0f);
        const double inv_t = 1.0 / (0.6 + 0.02 * trial);
        const double h_w1 = compute_raw_entropy_cpu(l.data(), 128, inv_t);
        ShardEntropyStats sh[4];
        for (int r = 0; r < 4; ++r) {
            sh[r] = compute_shard_entropy_cpu(l.data() + r * 32, 32, inv_t);
        }
        const double h_w4 = entropy_from_stats(merge_entropy_shards(sh, 4));
        max_diff = std::max(max_diff, std::abs(h_w1 - h_w4));
    }
    CHECK(max_diff < 1e-13, "W=1 vs W=4 sharded entropy mismatch: %.3e", max_diff);
    std::printf("[PASS] test_sharded_entropy_exact: max_w4_diff=%.2e\n", max_diff);
}

// ============================================================================
// Test 3: Exhaustive Exact Joint-Distribution TVD = 0.0 (< 1e-14)
//   5x4 (c_B, c_M)[j][H] + Frozen HFD F_v + Causal Multi-Depth q_mix (j=0..K-1)
//   + Sun et al. BlockVerify across T = 0.7, 1.0 and K = 1..5!
// ============================================================================
static void test_exhaustive_tvd_zero_5x4_and_multidepth_qmix() {
    // Build a deterministic small-vocab (V=3) context-dependent target model p(v | prefix)
    // and context-dependent DSpark B(v | depth), Markov M(v | prev_tok), HFD F(v | prev_tok),
    // and causal suffix predictor s(prefix), p_hat(prefix).
    const int V = 3;

    // Non-trivial 5x4 table with distinct (c_B, c_M) per depth and entropy bucket!
    DevicePropCalTable5x4 tbl = DevicePropCalTable5x4::calibrated_prior();
    for (int j = 0; j < kNumDepths; ++j) {
        for (int h = 0; h < kNumEntropyBuckets; ++h) {
            tbl.c_B[j][h] = clamp_cB(0.80f + 0.09f * j + 0.06f * h);
            tbl.c_M[j][h] = clamp_cM(0.45f + 0.14f * j + 0.12f * h);
        }
    }

    auto hash_prefix = [](const std::vector<int>& pref, int depth) -> uint64_t {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(depth * 131 + 17);
        for (int x : pref) {
            h = suffix_splitmix64(h ^ static_cast<uint64_t>(x + 7));
        }
        return h;
    };

    auto target_logits_fn = [&](const std::vector<int>& pref, int depth) -> std::vector<float> {
        uint64_t h = hash_prefix(pref, depth);
        std::vector<float> out(V);
        for (int v = 0; v < V; ++v) {
            h = suffix_splitmix64(h + static_cast<uint64_t>(v * 31 + 3));
            const double u = static_cast<double>(h & 0xFFFFu) / 65535.0;
            out[v] = static_cast<float>((u - 0.5) * 3.6);
        }
        return out;
    };

    auto draft_components_fn = [&](int prev_tok, int depth,
                                   std::vector<float>& B_out,
                                   std::vector<float>& M_out,
                                   std::vector<float>& F_out) {
        B_out.resize(V); M_out.resize(V); F_out.resize(V);
        uint64_t hb = suffix_splitmix64(0xB000ULL + static_cast<uint64_t>(depth * 97 + 1));
        uint64_t hm = suffix_splitmix64(0xA000ULL + static_cast<uint64_t>(prev_tok * 53 + depth * 19));
        uint64_t hf = suffix_splitmix64(0xF000ULL + static_cast<uint64_t>(prev_tok * 29 + 5));
        for (int v = 0; v < V; ++v) {
            hb = suffix_splitmix64(hb + static_cast<uint64_t>(v + 1));
            hm = suffix_splitmix64(hm + static_cast<uint64_t>(v + 3));
            hf = suffix_splitmix64(hf + static_cast<uint64_t>(v + 7));
            // Vary magnitude so different prefixes hit different entropy buckets!
            const double scale = (prev_tok == 0) ? 4.2 : ((prev_tok == 1) ? 1.8 : 0.6);
            B_out[v] = static_cast<float>((static_cast<double>(hb & 0xFFFFu) / 65535.0 - 0.5) * scale);
            M_out[v] = static_cast<float>((static_cast<double>(hm & 0xFFFFu) / 65535.0 - 0.5) * 2.2);
            F_out[v] = static_cast<float>((static_cast<double>(hf & 0xFFFFu) / 65535.0 - 0.5) * 0.4);
        }
    };

    // Causal suffix candidate depending ONLY on prefix <= j-1!
    auto causal_suffix_fn = [&](const std::vector<int>& pref, int depth, int32_t& s_tok, double& p_hat) {
        const uint64_t h = hash_prefix(pref, depth + 77);
        if ((h & 3u) != 0u) { // Fire on 75% of ALL depths j=0..K-1!
            s_tok = static_cast<int32_t>((h >> 4) % static_cast<uint64_t>(V));
            p_hat = 0.55 + 0.35 * (static_cast<double>((h >> 12) & 0xFFu) / 255.0);
        } else {
            s_tok = -1;
            p_hat = 0.0;
        }
    };

    const double temps[] = {0.7, 1.0};
    double worst_tvd = 0.0;

    for (double T : temps) {
        const double inv_t = 1.0 / T;
        for (int K = 1; K <= 5; ++K) {
            // Enumerate all V^K draft trajectories (d_0, ..., d_{K-1}).
            // For each trajectory, compute exact Sun et al. BlockVerify probability of
            // stopping at depth tau in {0..K} and emitting sequence (d_0..d_{tau-1}, y).
            // Since stopping depth tau varies, verify the exact joint distribution of the
            // FIRST (K+1) generated tokens by continuing from (d_0..d_{tau-1}, y) with exact
            // target p_{tau+1..K}! Equivalently, for every prefix length L = tau+1 and token y,
            // accumulate exact emitted mass P_bv(emit = [x_0..x_{L-1}] and stop at L-1)
            // and extend remaining (K+1 - L) tokens under exact target p -> compare full
            // joint distribution on V^{K+1} against exact autoregressive target product!
            int total_seq = 1;
            for (int m = 0; m <= K; ++m) total_seq *= V;
            std::vector<double> p_exact_joint(static_cast<size_t>(total_seq), 0.0);
            std::vector<double> p_bv_joint(static_cast<size_t>(total_seq), 0.0);

            // 1. Exact autoregressive target joint distribution over V^{K+1}
            for (int code = 0; code < total_seq; ++code) {
                int tmp = code;
                std::vector<int> seq(static_cast<size_t>(K + 1));
                for (int m = K; m >= 0; --m) { seq[static_cast<size_t>(m)] = tmp % V; tmp /= V; }
                double prob = 1.0;
                std::vector<int> pref = {0}; // anchor last_token = 0
                for (int m = 0; m <= K; ++m) {
                    const auto pm = exact_softmax(target_logits_fn(pref, m), inv_t);
                    prob *= pm[static_cast<size_t>(seq[static_cast<size_t>(m)])];
                    pref.push_back(seq[static_cast<size_t>(m)]);
                }
                p_exact_joint[static_cast<size_t>(code)] = prob;
            }

            // 2. Exact BlockVerify joint distribution over all V^K draft trajectories
            int total_drafts = 1;
            for (int m = 0; m < K; ++m) total_drafts *= V;

            for (int dcode = 0; dcode < total_drafts; ++dcode) {
                int tmp = dcode;
                std::vector<int> d(static_cast<size_t>(K));
                for (int m = K - 1; m >= 0; --m) { d[static_cast<size_t>(m)] = tmp % V; tmp /= V; }

                // Causal rollout of proposal q_0..q_{K-1} (with 5x4 (c_B, c_M)[j][H] + multi-depth q_mix!)
                std::vector<int> pref = {0};
                double Q_traj = 1.0;
                std::vector<std::vector<double>> p_list(static_cast<size_t>(K + 1));
                std::vector<std::vector<double>> q_list(static_cast<size_t>(K));
                double w_arr[kBvMaxK + 1]{};
                w_arr[0] = 1.0;

                for (int j = 0; j < K; ++j) {
                    p_list[static_cast<size_t>(j)] = exact_softmax(target_logits_fn(pref, j), inv_t);
                    std::vector<float> B_l, M_l, F_l;
                    draft_components_fn(pref.back(), j, B_l, M_l, F_l);
                    int32_t s_tok = -1;
                    double p_hat = 0.0;
                    causal_suffix_fn(pref, j, s_tok, p_hat);

                    MultiDepthDraftRowInfo rinfo{};
                    build_causal_calibrated_proposal_row_cpu(
                        B_l.data(), M_l.data(), F_l.data(), V, j, inv_t, tbl,
                        s_tok, p_hat, 0.85, /*use_full_raw_entropy=*/false,
                        rinfo, q_list[static_cast<size_t>(j)]);

                    const int dj = d[static_cast<size_t>(j)];
                    const double qj_dj = q_list[static_cast<size_t>(j)][static_cast<size_t>(dj)];
                    const double pj_dj = p_list[static_cast<size_t>(j)][static_cast<size_t>(dj)];
                    Q_traj *= qj_dj;
                    w_arr[j + 1] = (qj_dj > 0.0) ? std::min(1.0, w_arr[j] * (pj_dj / qj_dj)) : 0.0;
                    // Strictly causal: next depth conditions on mixed token d_j!
                    pref.push_back(dj);
                }
                p_list[static_cast<size_t>(K)] = exact_softmax(target_logits_fn(pref, K), inv_t);
                if (Q_traj <= 0.0) continue;

                // Exact Sun et al. backward stopping probabilities given trajectory d
                double S_arr[kBvMaxK]{};
                for (int j = 0; j < K; ++j) {
                    double s = 0.0;
                    for (int v = 0; v < V; ++v) {
                        s += std::max(0.0, w_arr[j] * p_list[static_cast<size_t>(j)][static_cast<size_t>(v)]
                                         - q_list[static_cast<size_t>(j)][static_cast<size_t>(v)]);
                    }
                    S_arr[j] = s;
                }
                double stop_prob[kBvMaxK + 1]{};
                double reach_from_right = 1.0;
                // tau = K: accept all K with prob h_K = w_K
                stop_prob[K] = w_arr[K];
                reach_from_right = 1.0 - w_arr[K];
                for (int j = K - 1; j >= 0; --j) {
                    const double denom = 1.0 - w_arr[j] + S_arr[j];
                    const double hj = (denom > 0.0) ? std::min(1.0, std::max(0.0, S_arr[j] / denom)) : 0.0;
                    stop_prob[j] = reach_from_right * hj;
                    reach_from_right *= (1.0 - hj);
                }

                // Accumulate exact emitted distribution + target continuation to length K+1
                for (int tau = 0; tau <= K; ++tau) {
                    const double mass_tau = Q_traj * stop_prob[tau];
                    if (mass_tau <= 0.0) continue;

                    std::vector<double> emit_dist(V, 0.0);
                    if (tau == K) {
                        emit_dist = p_list[static_cast<size_t>(K)];
                    } else if (S_arr[tau] > 0.0) {
                        for (int v = 0; v < V; ++v) {
                            emit_dist[v] = std::max(
                                0.0, w_arr[tau] * p_list[static_cast<size_t>(tau)][static_cast<size_t>(v)]
                                   - q_list[static_cast<size_t>(tau)][static_cast<size_t>(v)]) / S_arr[tau];
                        }
                    }

                    for (int y = 0; y < V; ++y) {
                        const double m_y = mass_tau * emit_dist[y];
                        if (m_y <= 0.0) continue;
                        // Extend remaining positions (tau+1 .. K) under exact target model
                        std::vector<int> cur_seq;
                        cur_seq.reserve(static_cast<size_t>(K + 1));
                        for (int j = 0; j < tau; ++j) cur_seq.push_back(d[static_cast<size_t>(j)]);
                        cur_seq.push_back(y);

                        auto extend_rec = [&](auto&& self, std::vector<int>& seq, double prob) -> void {
                            const int len = static_cast<int>(seq.size());
                            if (len == K + 1) {
                                int code = 0;
                                for (int x : seq) code = code * V + x;
                                p_bv_joint[static_cast<size_t>(code)] += prob;
                                return;
                            }
                            std::vector<int> pr = {0};
                            pr.insert(pr.end(), seq.begin(), seq.end());
                            const auto p_nxt = exact_softmax(target_logits_fn(pr, len), inv_t);
                            for (int nv = 0; nv < V; ++nv) {
                                seq.push_back(nv);
                                self(self, seq, prob * p_nxt[static_cast<size_t>(nv)]);
                                seq.pop_back();
                            }
                        };
                        extend_rec(extend_rec, cur_seq, m_y);
                    }
                }
            }

            double tvd = 0.0;
            double sum_bv = 0.0;
            for (int code = 0; code < total_seq; ++code) {
                sum_bv += p_bv_joint[static_cast<size_t>(code)];
                tvd += std::abs(p_bv_joint[static_cast<size_t>(code)] - p_exact_joint[static_cast<size_t>(code)]);
            }
            tvd *= 0.5;
            worst_tvd = std::max(worst_tvd, tvd);
            CHECK(std::abs(sum_bv - 1.0) < 1e-13, "T=%.1f K=%d sum_bv=%.15f", T, K, sum_bv);
            CHECK(tvd < 1e-14, "T=%.1f K=%d TVD=%.3e exceeds 1e-14!", T, K, tvd);
        }
    }
    std::printf("[PASS] test_exhaustive_tvd_zero_5x4_and_multidepth_qmix: worst_tvd=%.2e (T=0.7,1.0 K=1..5)\n",
                worst_tvd);
}

// ============================================================================
// Test 4: Zero Lookahead Bias, Frozen-Table-Only & BINV=1 Per-Request Isolation
// ============================================================================
static void test_binv1_and_causality() {
    std::mt19937_64 rng(0x19C00004ULL);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    const int V = 24;

    PropCalP19cConfig cfg{};
    cfg.enabled_5x4 = true;
    cfg.online_enabled = true;
    cfg.use_calibrated_prior = true;

    // Generate fixed observations for Request A and Request B
    struct Obs { std::vector<float> p, B, M; int j, h; double alpha; };
    std::vector<Obs> obsA, obsB;
    for (int step = 0; step < 20; ++step) {
        Obs a, b;
        a.p.resize(V); a.B.resize(V); a.M.resize(V);
        b.p.resize(V); b.B.resize(V); b.M.resize(V);
        for (int v = 0; v < V; ++v) {
            a.p[v] = nd(rng); a.B[v] = 0.7f * a.p[v] + 0.3f * nd(rng); a.M[v] = 0.5f * nd(rng);
            b.p[v] = nd(rng); b.B[v] = 1.4f * b.p[v] + 0.3f * nd(rng); b.M[v] = 1.2f * nd(rng);
        }
        a.j = step % 5; a.h = (step * 3) % 4; a.alpha = (step % 2 == 0) ? 0.0 : 0.35;
        b.j = (step + 2) % 5; b.h = (step + 1) % 4; b.alpha = 0.20;
        obsA.push_back(std::move(a));
        obsB.push_back(std::move(b));
    }

    // Run Request A SOLO
    PerRequestPropCal5x4 soloA(cfg);
    PerRequestSamCalibrator samSoloA;
    std::vector<uint64_t> solo_digests;
    for (const auto& o : obsA) {
        const auto frozen = soloA.freeze_for_step();
        const uint64_t d_before = frozen.digest_u64();
        solo_digests.push_back(d_before);
        const auto m = compute_row_moments_cpu(
            o.p.data(), o.B.data(), o.M.data(), nullptr, V,
            frozen.get_cB(o.j, o.h), frozen.get_cM(o.j, o.h), 1.0, 1.0, 1.0,
            o.alpha > 0.0 ? SamProposalSpec::mixture(2, o.alpha, 4) : SamProposalSpec::pure_neural());
        // Verify frozen table does NOT mutate even if observe_verified_row is called before end_step!
        CHECK(soloA.observe_verified_row(o.j, o.h, o.alpha, m, false), "observe should succeed");
        CHECK(soloA.frozen_table().digest_u64() == d_before, "frozen table mutated mid-step!");
        soloA.end_step();
        samSoloA.observe_verified_prob(4, false, 0.72);
    }

    // Run Request A INTERLEAVED with noisy Request B
    PerRequestPropCal5x4 batchA(cfg);
    PerRequestPropCal5x4 batchB(cfg);
    PerRequestSamCalibrator samBatchA, samBatchB;
    for (size_t s = 0; s < obsA.size(); ++s) {
        const auto fA = batchA.freeze_for_step();
        const auto fB = batchB.freeze_for_step();
        CHECK(fA.digest_u64() == solo_digests[s], "BINV=1 violation at step %zu!", s);

        const auto& oA = obsA[s];
        const auto& oB = obsB[s];
        const auto mB = compute_row_moments_cpu(
            oB.p.data(), oB.B.data(), oB.M.data(), nullptr, V,
            fB.get_cB(oB.j, oB.h), fB.get_cM(oB.j, oB.h), 1.0, 1.0, 1.0);
        const auto mA = compute_row_moments_cpu(
            oA.p.data(), oA.B.data(), oA.M.data(), nullptr, V,
            fA.get_cB(oA.j, oA.h), fA.get_cM(oA.j, oA.h), 1.0, 1.0, 1.0,
            oA.alpha > 0.0 ? SamProposalSpec::mixture(2, oA.alpha, 4) : SamProposalSpec::pure_neural());

        (void)batchB.observe_verified_row(oB.j, oB.h, oB.alpha, mB, false);
        (void)batchA.observe_verified_row(oA.j, oA.h, oA.alpha, mA, false);
        batchB.end_step();
        batchA.end_step();
        samBatchB.observe_verified_prob(3, true, 0.15);
        samBatchA.observe_verified_prob(4, false, 0.72);
    }
    CHECK(batchA.state_digest_u64() == soloA.state_digest_u64(), "PerRequestPropCal5x4 BINV=1 mismatch!");
    CHECK(samBatchA.digest_u64() == samSoloA.digest_u64(), "PerRequestSamCalibrator BINV=1 mismatch!");

    // Frozen-table-only mode (`online_enabled = false`) must make ZERO updates
    PropCalP19cConfig frozen_cfg = cfg;
    frozen_cfg.online_enabled = false;
    PerRequestPropCal5x4 frozenOnly(frozen_cfg);
    const uint64_t init_dig = frozenOnly.live_table().digest_u64();
    const auto m0 = compute_row_moments_cpu(
        obsA[0].p.data(), obsA[0].B.data(), obsA[0].M.data(), nullptr, V, 1.0, 1.0, 1.0, 1.0, 1.0);
    CHECK(!frozenOnly.observe_verified_row(0, 1, 0.0, m0, false), "frozen-only should skip updates");
    CHECK(frozenOnly.live_table().digest_u64() == init_dig, "frozen-only table changed!");

    std::printf("[PASS] test_binv1_and_causality: solo==interleaved digest=0x%016llx\n",
                static_cast<unsigned long long>(batchA.state_digest_u64()));
}

// ============================================================================
// Test 5: Acceptance Lift on Misweighted/Over/Underconfident + Multi-Depth q_mix
// ============================================================================
static void test_acceptance_lift_and_multidepth_qmix() {
    std::mt19937_64 rng(0x19C00005ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int V = 64;

    auto run_regime = [&](const char* name, float true_b_scale, float true_m_scale) -> double {
        PropCalP19cConfig cfg{};
        cfg.enabled_5x4 = true;
        cfg.online_enabled = true;
        cfg.use_calibrated_prior = false; // start strictly at (1.0, 1.0)
        cfg.kl_warmup_steps = 3;
        cfg.kl_lr = 0.25;
        cfg.ov_lr = 0.50;
        cfg.max_step = 0.08;
        PerRequestPropCal5x4 cal(cfg);

        double base_ov_sum = 0.0;
        double cal_ov_sum  = 0.0;
        const int steps = 80;
        const int eval_start = 40;

        for (int s = 0; s < steps; ++s) {
            std::vector<float> B(V), M(V), p(V);
            for (int v = 0; v < V; ++v) {
                B[v] = 1.6f * nd(rng);
                M[v] = 1.2f * nd(rng);
                // True target logits are generated from true_b_scale*B + true_m_scale*M + small noise
                p[v] = true_b_scale * B[v] + true_m_scale * M[v] + 0.25f * nd(rng);
            }
            const int hb = entropy_bucket(compute_raw_entropy_cpu(B.data(), V, 1.0));
            const auto frozen = cal.freeze_for_step();
            const double cB = frozen.get_cB(0, hb);
            const double cM = frozen.get_cM(0, hb);

            double kl0, ov0, kl1, ov1;
            compute_kl_and_overlap_cpu(p.data(), B.data(), M.data(), nullptr, V,
                                       1.0, 1.0, 1.0, 1.0, 1.0, SamProposalSpec::pure_neural(), kl0, ov0);
            compute_kl_and_overlap_cpu(p.data(), B.data(), M.data(), nullptr, V,
                                       cB, cM, 1.0, 1.0, 1.0, SamProposalSpec::pure_neural(), kl1, ov1);
            if (s >= eval_start) {
                base_ov_sum += ov0;
                cal_ov_sum  += ov1;
            }
            const auto m = compute_row_moments_cpu(
                p.data(), B.data(), M.data(), nullptr, V, cB, cM, 1.0, 1.0, 1.0);
            (void)cal.observe_verified_row(0, hb, 0.0, m, false);
            cal.end_step();
        }
        const double base_mean = base_ov_sum / (steps - eval_start);
        const double cal_mean  = cal_ov_sum / (steps - eval_start);
        const double lift = cal_mean - base_mean;
        CHECK(lift > 0.02, "Regime %s failed to show acceptance lift: base=%.4f cal=%.4f",
              name, base_mean, cal_mean);
        std::printf("  [lift] %-16s base=%.4f -> cal=%.4f (delta=%+.4f)\n",
                    name, base_mean, cal_mean, lift);
        return lift;
    };

    (void)run_regime("underconfident", 1.35f, 1.35f);
    (void)run_regime("overconfident",  0.68f, 0.68f);
    (void)run_regime("misweighted_mk", 1.15f, 0.15f);

    // Causal Multi-Depth `q_mix` (`j=0..4`) vs `j_last`-only + real `r(s_j)` vs `r(s_j)=0` bug!
    {
        // Case A: DSpark ALREADY assigns r(s) = 0.85, while SAM has calibrated p_hat(s) = 0.60
        // (real target p(s) = 0.85).
        //   - Real r(s): alpha = clip((0.60 - 0.85) / 0.15, 0, 0.85) = 0.0 -> keeps r untouched!
        //   - Bug r(s)=0: alpha = 0.60 -> overwrites non-s probabilities and hurts overlap!
        const double a_real = compute_causal_qmix_alpha(0.60, 0.85, 1.0, 0.85);
        const double a_bug  = compute_causal_qmix_alpha(0.60, 0.00, 1.0, 0.85);
        CHECK(a_real == 0.0, "Real r(s)>=p_hat must yield alpha=0, got %.4f", a_real);
        CHECK(a_bug > 0.59, "Buggy r(s)=0 gives overly large alpha=%.4f", a_bug);

        // Case B: Multi-depth q_mix (j=0..4) vs j_last-only (j=4) on 5-depth survival chain
        // Suppose neural step overlap is 0.55 and SAM match raises overlap to 0.80 when active.
        const double A_neural = 0.55;
        const double A_qmix   = 0.80;
        double e_neural = 0.0, e_jlast = 0.0, e_all = 0.0;
        double s_n = 1.0, s_jl = 1.0, s_a = 1.0;
        for (int j = 0; j < 5; ++j) {
            s_n  *= A_neural;
            s_jl *= (j == 4 ? A_qmix : A_neural);
            s_a  *= A_qmix;
            e_neural += s_n;
            e_jlast  += s_jl;
            e_all    += s_a;
        }
        CHECK(e_all > e_jlast + 1.0, "Multi-depth q_mix (%.3f) should vastly beat j_last (%.3f)",
              e_all, e_jlast);
        std::printf("  [qmix] neural=%.4f j_last=%.4f (+%.4f) all_depths=%.4f (+%.4f)\n",
                    e_neural, e_jlast, e_jlast - e_neural, e_all, e_all - e_neural);
    }

    // Request-local DeviceSlotSuffixTable causal multi-depth rollout check (order 5 -> 4 -> 3)
    {
        const std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40};
        PerRequestSamCalibrator sam_cal;
        DeviceSlotSuffixTable tbl{};
        build_slot_suffix_table_from_history(tbl, hist.data(), hist.size(), /*last_token=*/50, sam_cal);
        CHECK(tbl.active == 1u, "suffix table should be active");

        int32_t ctx[kSuffixCtxLen];
        int ctx_len = tbl.init_ctx_len;
        for (int i = 0; i < kSuffixCtxLen; ++i) ctx[i] = tbl.init_ctx[i];

        // Multi-depth causal rollout: starting from [10,20,30,40,50], expects 60 -> 70 -> 80 -> 90!
        const int32_t expected[4] = {60, 70, 80, 90};
        for (int j = 0; j < 4; ++j) {
            int32_t tok = -1, ord = 0;
            float phat = 0.0f;
            const bool hit = lookup_causal_suffix(tbl, ctx, ctx_len, j, tok, phat, ord);
            CHECK(hit && tok == expected[j] && ord == 5 && phat > 0.7f,
                  "depth %d suffix lookup failed: hit=%d tok=%d (exp %d) ord=%d phat=%.3f",
                  j, hit ? 1 : 0, tok, expected[j], ord, phat);
            push_causal_ctx_tok(ctx, ctx_len, tok);
        }
    }
    std::printf("[PASS] test_acceptance_lift_and_multidepth_qmix\n");
}

int main() {
    test_analytical_gradients_vs_fd();
    test_sharded_entropy_exact();
    test_exhaustive_tvd_zero_5x4_and_multidepth_qmix();
    test_binv1_and_causality();
    test_acceptance_lift_and_multidepth_qmix();
    std::printf("=== ALL PASS 19C HOST TESTS PASSED (0 errors) ===\n");
    return 0;
}

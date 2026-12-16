// ============================================================================
// tests/test_l20_pruner_host.cpp — Host Kill-Gate & Unit Tests for Fable #B-3
//                                  L20 Token-Peek Rank-64 Draft Pruner
//
// Build & run on macOS:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -fsanitize=address,undefined -Iinclude tests/test_l20_pruner_host.cpp -o build/test_l20_pruner_host && ./build/test_l20_pruner_host
// ============================================================================

#include "ds41_l20_pruner.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

// Unconditional check macro — NEVER compiled out under -DNDEBUG!
#define REQ_CHECK(cond, msg)                                                                   \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

uint64_t rng_next(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rng_f32(uint64_t& s, float lo, float hi) noexcept {
    double u = static_cast<double>(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + u * (hi - lo));
}

// ============================================================================
// Toy 4-Token / 3-Step Exact Model for Fable's Mandatory Kill-Gate Test
//   V = 4 tokens {0, 1, 2, 3}, T = 3 generated steps (4^3 = 64 output seqs).
//   Every history node (root + 0..2 emitted tokens) has distinct:
//     - Target logits & exact softmax distribution P_target(. | history)
//     - Mismatched draft distribution Q_draft(. | history)
//     - Strictly-causal L20 hidden state h_20(history) in R^{H_toy}
//   Plus token embeddings e(x) in R^{H_toy} and a calibrated bilinear probe!
// ============================================================================
struct Toy4Tok3StepModel {
    static constexpr int V     = 4;
    static constexpr int T     = 3;
    static constexpr int H_toy = 8;
    static constexpr int R_toy = 4;

    // Embeddings e(0..3) in R^8
    std::array<std::array<float, H_toy>, V> token_embeds{};
    ds41::L20TokenPeekProbe probe;

    Toy4Tok3StepModel() {
        // Distinct non-orthogonal embeddings for the 4 tokens
        uint64_t s = 0xB3001234ULL;
        for (int tok = 0; tok < V; ++tok) {
            for (int c = 0; c < H_toy; ++c) {
                token_embeds[tok][c] = rng_f32(s, -1.0f, 1.0f);
            }
            // Give each token a strong identifiable coordinate too
            token_embeds[tok][tok] += 1.5f;
        }

        // Build a calibrated probe that correlates strongly with target probability
        // so L20 Token-Peek pruning fires frequently on low-probability drafts!
        std::vector<float> P_h(R_toy * H_toy, 0.0f);
        std::vector<float> B_mat(R_toy * H_toy, 0.0f);
        for (int r = 0; r < R_toy; ++r) {
            P_h[static_cast<size_t>(r) * H_toy + r] = 1.0f;
            B_mat[static_cast<size_t>(r) * H_toy + r] = 1.0f;
            P_h[static_cast<size_t>(r) * H_toy + (r + 4)] = 0.35f;
            B_mat[static_cast<size_t>(r) * H_toy + (r + 4)] = 0.35f;
        }

        // Generate calibration dataset across all histories & tokens
        std::vector<float> h_samps;
        std::vector<float> e_samps;
        std::vector<float> targs;
        for (int root = 0; root < V; ++root) {
            // Length 0, 1, 2 histories
            std::vector<std::vector<int>> hists;
            hists.push_back({root});
            for (int a = 0; a < V; ++a) {
                hists.push_back({root, a});
                for (int b = 0; b < V; ++b) {
                    hists.push_back({root, a, b});
                }
            }
            for (const auto& hist : hists) {
                auto h20 = l20_hidden(hist);
                auto p   = target_probs(hist);
                auto q   = draft_probs(hist);
                for (int tok = 0; tok < V; ++tok) {
                    double acc = std::min(1.0, p[tok] / q[tok]);
                    double clamped = std::clamp(acc, 0.02, 0.98);
                    double log_odds = std::log(clamped / (1.0 - clamped));
                    h_samps.insert(h_samps.end(), h20.begin(), h20.end());
                    e_samps.insert(e_samps.end(), token_embeds[tok].begin(), token_embeds[tok].end());
                    targs.push_back(static_cast<float>(log_odds));
                }
            }
        }
        const int N = static_cast<int>(targs.size());
        bool ok = probe.calibrate_ridge_subspace(
            P_h.data(), B_mat.data(), h_samps.data(), e_samps.data(),
            targs.data(), N, H_toy, R_toy, /*lambda=*/1e-2, /*is_binary_labels=*/false);
        REQ_CHECK(ok && probe.calibrated, "Toy 4-token model probe ridge calibration must succeed");
    }

    static uint64_t history_hash(const std::vector<int>& hist) noexcept {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (int tok : hist) {
            h ^= static_cast<uint64_t>(tok + 1) * 0x9E3779B97F4A7C15ULL;
            h = (h << 13) | (h >> 51);
            h *= 0xBF58476D1CE4E5B9ULL;
        }
        return h;
    }

    std::array<float, V> target_logits(const std::vector<int>& hist) const noexcept {
        uint64_t s = history_hash(hist) ^ 0x11111111ULL;
        std::array<float, V> z{};
        for (int tok = 0; tok < V; ++tok) {
            z[tok] = rng_f32(s, -5.0f, 2.5f);
        }
        return z;
    }

    std::array<double, V> target_probs(const std::vector<int>& hist) const noexcept {
        auto z = target_logits(hist);
        double mx = -1e30;
        for (float v : z) mx = std::max(mx, static_cast<double>(v));
        std::array<double, V> p{};
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
            p[i] = std::exp(static_cast<double>(z[i]) - mx);
            sum += p[i];
        }
        for (int i = 0; i < V; ++i) p[i] /= sum;
        return p;
    }

    // Intentionally mismatched draft distribution so low-prob rejections happen frequently!
    std::array<double, V> draft_probs(const std::vector<int>& hist) const noexcept {
        uint64_t s = history_hash(hist) ^ 0x22222222ULL;
        auto z = target_logits(hist);
        double mx = -1e30;
        std::array<double, V> dz{};
        for (int i = 0; i < V; ++i) {
            dz[i] = 0.20 * static_cast<double>(z[i]) + static_cast<double>(rng_f32(s, -1.2f, 1.2f));
            mx = std::max(mx, dz[i]);
        }
        std::array<double, V> q{};
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
            q[i] = std::exp(dz[i] - mx);
            sum += q[i];
        }
        for (int i = 0; i < V; ++i) q[i] /= sum;
        return q;
    }

    // Strictly-causal L20 hidden state depending ONLY on `hist` = (x_0..x_{j-1})
    std::array<float, H_toy> l20_hidden(const std::vector<int>& hist) const noexcept {
        auto p = target_probs(hist);
        auto q = draft_probs(hist);
        uint64_t s = history_hash(hist) ^ 0x33333333ULL;
        std::array<float, H_toy> h{};
        for (int i = 0; i < 4; ++i) {
            // Encode noisy log-odds of acceptance into coordinates 0..3
            double acc = std::clamp(std::min(1.0, p[i] / q[i]), 0.01, 0.99);
            h[i] = static_cast<float>(std::log(acc / (1.0 - acc))) + rng_f32(s, -0.25f, 0.25f);
            h[i + 4] = rng_f32(s, -0.3f, 0.3f);
        }
        return h;
    }

    // Residual distribution norm(max(0, p - q)) for Leviathan rejection sampling
    static std::array<double, V> residual_dist(
        const std::array<double, V>& p,
        const std::array<double, V>& q,
        double& out_reject_prob
    ) noexcept {
        std::array<double, V> r{};
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
            r[i] = std::max(0.0, p[i] - q[i]);
            sum += r[i];
        }
        out_reject_prob = sum;
        if (sum > 0.0) {
            for (int i = 0; i < V; ++i) r[i] /= sum;
        }
        return r;
    }

    // Compute exact ground-truth target sequence distribution P_exact[y1, y2, y3]
    std::array<double, 64> exact_target_seq_dist(int root) const {
        std::array<double, 64> dist{};
        auto p1 = target_probs({root});
        for (int y1 = 0; y1 < V; ++y1) {
            auto p2 = target_probs({root, y1});
            for (int y2 = 0; y2 < V; ++y2) {
                auto p3 = target_probs({root, y1, y2});
                for (int y3 = 0; y3 < V; ++y3) {
                    dist[static_cast<size_t>((y1 * V + y2) * V + y3)] = p1[y1] * p2[y2] * p3[y3];
                }
            }
        }
        return dist;
    }

    // Exact exhaustive probability mass enumerator over the speculative verify tree!
    // mode == 0: Full-depth verification (no L20 pruning)
    // mode == 1: Fable #B-3 L20 Token-Peek pruning (exact!)
    // mode == 2: NEGATIVE CONTROL (violates Fable's Theorem by forcing rejection into
    //            residual whenever L20 drops row 1 instead of verifying x_1 on row 0!)
    void enumerate_stochastic_rec(
        const std::vector<int>& emitted, // starts with {root}, grows up to size 1 + T = 4
        double weight,
        int mode,
        float threshold,
        std::array<double, 64>& out_dist,
        double& out_prune_prob_mass,
        double& out_step_mass
    ) const {
        const int emitted_gen = static_cast<int>(emitted.size()) - 1;
        if (emitted_gen >= T) {
            const int idx = (emitted[1] * V + emitted[2]) * V + emitted[3];
            out_dist[static_cast<size_t>(idx)] += weight;
            return;
        }

        const int rem = T - emitted_gen;
        out_step_mass += weight;

        // Draft K = min(2, rem) tokens -> M = K + 1 rows entering L20!
        if (rem == 1) {
            // K = 1, M = 2 rows: row 0 verifies x_1; dropping row 1 only drops unused bonus past T!
            auto q1 = draft_probs(emitted);
            auto p1 = target_probs(emitted);
            double rej1_unused = 0.0;
            auto res1 = residual_dist(p1, q1, rej1_unused);
            auto h0 = l20_hidden(emitted);

            for (int x1 = 0; x1 < V; ++x1) {
                const double w_d = weight * q1[x1];
                std::array<float, 2 * H_toy> h_buf{};
                std::copy(h0.begin(), h0.end(), h_buf.begin());
                int keep = 2;
                if (mode == 1 || mode == 2) {
                    auto pr = ds41::prune_rows_l20_token_peek(
                        probe, h_buf.data(), token_embeds[x1].data(), 2, threshold, true);
                    keep = pr.keep_rows;
                    if (pr.pruned_rows > 0) out_prune_prob_mass += w_d;
                }
                const double acc1 = std::min(1.0, p1[x1] / q1[x1]);
                if (mode == 2 && keep == 1) {
                    // BUGGY negative control: skips verifying x_1 and draws from residual!
                    for (int y1 = 0; y1 < V; ++y1) {
                        if (res1[y1] <= 0.0) continue;
                        auto nxt = emitted;
                        nxt.push_back(y1);
                        enumerate_stochastic_rec(nxt, w_d * res1[y1], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                    continue;
                }
                // Exact verification on row 0 (ALWAYS kept in mode 0 & mode 1!)
                {
                    auto nxt = emitted;
                    nxt.push_back(x1);
                    enumerate_stochastic_rec(nxt, w_d * acc1, mode, threshold,
                                             out_dist, out_prune_prob_mass, out_step_mass);
                }
                if (acc1 < 1.0) {
                    const double rej_w = w_d * (1.0 - acc1);
                    for (int y1 = 0; y1 < V; ++y1) {
                        if (res1[y1] <= 0.0) continue;
                        auto nxt = emitted;
                        nxt.push_back(y1);
                        enumerate_stochastic_rec(nxt, rej_w * res1[y1], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                }
            }
            return;
        }

        // rem >= 2: Draft K = 2 tokens (x1, x2) -> M = 3 rows entering L20 (row 0, row 1, row 2)
        auto q1 = draft_probs(emitted);
        auto p1 = target_probs(emitted);
        double rej1_unused = 0.0;
        auto res1 = residual_dist(p1, q1, rej1_unused);
        auto h0 = l20_hidden(emitted);

        for (int x1 = 0; x1 < V; ++x1) {
            auto e_x1 = emitted;
            e_x1.push_back(x1);
            auto q2 = draft_probs(e_x1);
            auto p2 = target_probs(e_x1);
            double rej2_unused = 0.0;
            auto res2 = residual_dist(p2, q2, rej2_unused);
            auto h1 = l20_hidden(e_x1);

            for (int x2 = 0; x2 < V; ++x2) {
                const double w_d = weight * q1[x1] * q2[x2];
                auto e_x12 = e_x1;
                e_x12.push_back(x2);
                auto h2 = l20_hidden(e_x12);

                std::array<float, 3 * H_toy> h_buf{};
                std::copy(h0.begin(), h0.end(), h_buf.begin());
                std::copy(h1.begin(), h1.end(), h_buf.begin() + H_toy);
                std::copy(h2.begin(), h2.end(), h_buf.begin() + 2 * H_toy);

                std::array<float, 2 * H_toy> emb_buf{};
                std::copy(token_embeds[x1].begin(), token_embeds[x1].end(), emb_buf.begin());
                std::copy(token_embeds[x2].begin(), token_embeds[x2].end(), emb_buf.begin() + H_toy);

                int keep = 3;
                if (mode == 1 || mode == 2) {
                    auto pr = ds41::prune_rows_l20_token_peek(
                        probe, h_buf.data(), emb_buf.data(), 3, threshold, true);
                    keep = pr.keep_rows;
                    if (pr.pruned_rows > 0) out_prune_prob_mass += w_d;
                }

                // Step 1: verify x_1 on row 0
                const double acc1 = std::min(1.0, p1[x1] / q1[x1]);
                if (mode == 2 && keep == 1) {
                    // BUGGY negative control: violates Fable's Theorem by forcing rejection on prune!
                    for (int y1 = 0; y1 < V; ++y1) {
                        if (res1[y1] <= 0.0) continue;
                        auto nxt = emitted;
                        nxt.push_back(y1);
                        enumerate_stochastic_rec(nxt, w_d * res1[y1], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                    continue;
                }

                // Branch 1a: x_1 rejected -> emit residual y_1 and start next step
                if (acc1 < 1.0) {
                    const double rej1_w = w_d * (1.0 - acc1);
                    for (int y1 = 0; y1 < V; ++y1) {
                        if (res1[y1] <= 0.0) continue;
                        auto nxt = emitted;
                        nxt.push_back(y1);
                        enumerate_stochastic_rec(nxt, rej1_w * res1[y1], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                }

                // Branch 1b: x_1 accepted!
                const double w_acc1 = w_d * acc1;
                if (keep == 1) {
                    // Row 1 was dropped at L20 -> commit x_1 and start fresh step from e_x1!
                    enumerate_stochastic_rec(e_x1, w_acc1, mode, threshold,
                                             out_dist, out_prune_prob_mass, out_step_mass);
                    continue;
                }

                // Row 1 was KEPT -> verify x_2 on row 1 using exact p2!
                const double acc2 = std::min(1.0, p2[x2] / q2[x2]);
                if (acc2 < 1.0) {
                    const double rej2_w = w_acc1 * (1.0 - acc2);
                    for (int y2 = 0; y2 < V; ++y2) {
                        if (res2[y2] <= 0.0) continue;
                        auto nxt = e_x1;
                        nxt.push_back(y2);
                        enumerate_stochastic_rec(nxt, rej2_w * res2[y2], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                }

                // Both x_1 and x_2 accepted!
                const double w_acc12 = w_acc1 * acc2;
                if (keep == 2 || rem == 2) {
                    // Either row 2 was dropped at L20 (no bonus in this step) or we reached T!
                    enumerate_stochastic_rec(e_x12, w_acc12, mode, threshold,
                                             out_dist, out_prune_prob_mass, out_step_mass);
                } else {
                    // keep == 3 and rem == 3 -> row 2 samples exact bonus token y_3 ~ p3!
                    auto p3 = target_probs(e_x12);
                    for (int y3 = 0; y3 < V; ++y3) {
                        auto nxt = e_x12;
                        nxt.push_back(y3);
                        enumerate_stochastic_rec(nxt, w_acc12 * p3[y3], mode, threshold,
                                                 out_dist, out_prune_prob_mass, out_step_mass);
                    }
                }
            }
        }
    }

    // Simulate Philox Gumbel-Max coupled speculative decoding (greedy if temperature==0,
    // stochastic if temperature>0) for T=3 steps, returning exact emitted sequence!
    std::array<int, T> simulate_philox_coupled(
        int root,
        const ds41::SampleParams& params,
        bool enable_l20_prune,
        float threshold,
        int& out_pruned_steps
    ) const {
        std::vector<int> emitted{root};
        while (static_cast<int>(emitted.size()) - 1 < T) {
            const int emitted_gen = static_cast<int>(emitted.size()) - 1;
            const int rem = T - emitted_gen;
            const int K = std::min(2, rem);

            // Draft K tokens using coupled draft logits
            std::vector<int> drafts(static_cast<size_t>(K));
            std::vector<int> cur = emitted;
            for (int k = 0; k < K; ++k) {
                auto q = draft_probs(cur);
                float dl[V];
                for (int v = 0; v < V; ++v) dl[v] = static_cast<float>(std::log(q[v] + 1e-12));
                int d = ds41::sample_coupled_draft_token(
                    dl, V, static_cast<uint64_t>(emitted_gen + k), params, 0.8);
                drafts[static_cast<size_t>(k)] = d;
                cur.push_back(d);
            }

            // Build L20 hidden states & draft embeddings
            const int M = K + 1;
            std::vector<float> h_buf(static_cast<size_t>(M * H_toy));
            std::vector<float> e_buf(static_cast<size_t>(K * H_toy));
            cur = emitted;
            for (int r = 0; r < M; ++r) {
                auto hr = l20_hidden(cur);
                std::copy(hr.begin(), hr.end(), h_buf.begin() + static_cast<size_t>(r * H_toy));
                if (r < K) {
                    const int d = drafts[static_cast<size_t>(r)];
                    std::copy(token_embeds[d].begin(), token_embeds[d].end(),
                              e_buf.begin() + static_cast<size_t>(r * H_toy));
                    cur.push_back(d);
                }
            }

            int keep = M;
            if (enable_l20_prune) {
                auto pr = ds41::prune_rows_l20_token_peek(
                    probe, h_buf.data(), e_buf.data(), M, threshold, true);
                keep = pr.keep_rows;
                if (pr.pruned_rows > 0) ++out_pruned_steps;
            }

            // Verify kept rows 0 .. keep-1 using exact Philox Gumbel-Max target sampler!
            bool rejected = false;
            const int verify_drafts = std::min(keep, K);
            for (int k = 0; k < verify_drafts; ++k) {
                auto z = target_logits(emitted);
                int y = ds41::sample_token_exact(
                    z.data(), V, static_cast<uint64_t>(static_cast<int>(emitted.size()) - 1), params);
                emitted.push_back(y);
                if (y != drafts[static_cast<size_t>(k)]) {
                    rejected = true;
                    break;
                }
            }
            // If all K drafts accepted AND row K was kept AND still < T, emit bonus token!
            if (!rejected && keep == M && static_cast<int>(emitted.size()) - 1 < T) {
                auto z = target_logits(emitted);
                int y = ds41::sample_token_exact(
                    z.data(), V, static_cast<uint64_t>(static_cast<int>(emitted.size()) - 1), params);
                emitted.push_back(y);
            }
        }
        return {emitted[1], emitted[2], emitted[3]};
    }
};

double compute_tvd(const std::array<double, 64>& a, const std::array<double, 64>& b) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < 64; ++i) sum += std::fabs(a[i] - b[i]);
    return 0.5 * sum;
}

// ============================================================================
// TEST 1: Fable's Mandatory Kill-Gate — Exhaustive 4-Token / 3-Step Distribution
//         Enumeration (TVD < 1e-12 for BOTH Greedy AND Stochastic Sampling!)
// ============================================================================
void test_fable_mandatory_kill_gate_exhaustive_tvd() {
    Toy4Tok3StepModel model;
    const float thresholds[] = {0.15f, 0.35f, 0.65f, 0.90f};

    double worst_tvd_vs_full   = 0.0;
    double worst_tvd_vs_exact  = 0.0;
    double max_prune_rate_015  = 0.0;
    double min_neg_ctrl_tvd    = 1.0;

    for (int root = 0; root < Toy4Tok3StepModel::V; ++root) {
        const auto exact_dist = model.exact_target_seq_dist(root);

        std::array<double, 64> full_dist{};
        double full_pruned = 0.0, full_steps = 0.0;
        model.enumerate_stochastic_rec({root}, 1.0, /*mode=*/0, 0.15f, full_dist, full_pruned, full_steps);

        const double tvd_full_exact = compute_tvd(full_dist, exact_dist);
        REQ_CHECK(tvd_full_exact < 1e-12, "Full-depth speculative verification must match exact target (TVD < 1e-12)");

        for (float thr : thresholds) {
            std::array<double, 64> pruned_dist{};
            double pruned_mass = 0.0, step_mass = 0.0;
            model.enumerate_stochastic_rec({root}, 1.0, /*mode=*/1, thr, pruned_dist, pruned_mass, step_mass);

            const double sum_p = std::accumulate(pruned_dist.begin(), pruned_dist.end(), 0.0);
            REQ_CHECK(std::fabs(sum_p - 1.0) < 1e-12, "Pruned sequence probabilities must sum to 1.0");

            const double tvd_vs_full  = compute_tvd(pruned_dist, full_dist);
            const double tvd_vs_exact = compute_tvd(pruned_dist, exact_dist);
            worst_tvd_vs_full  = std::max(worst_tvd_vs_full, tvd_vs_full);
            worst_tvd_vs_exact = std::max(worst_tvd_vs_exact, tvd_vs_exact);

            REQ_CHECK(tvd_vs_full < 1e-12, "Fable kill-gate: TVD(pruned, full) must be < 1e-12");
            REQ_CHECK(tvd_vs_exact < 1e-12, "Fable kill-gate: TVD(pruned, exact) must be < 1e-12");

            if (thr == 0.15f) {
                max_prune_rate_015 = std::max(max_prune_rate_015, pruned_mass / std::max(1e-12, step_mass));
            }
        }

        // Negative control: verify biased non-Fable pruner is CAUGHT with large TVD!
        std::array<double, 64> buggy_dist{};
        double buggy_pruned = 0.0, buggy_steps = 0.0;
        model.enumerate_stochastic_rec({root}, 1.0, /*mode=*/2, 0.50f, buggy_dist, buggy_pruned, buggy_steps);
        const double tvd_buggy = compute_tvd(buggy_dist, exact_dist);
        min_neg_ctrl_tvd = std::min(min_neg_ctrl_tvd, tvd_buggy);
        REQ_CHECK(tvd_buggy > 1e-2, "Negative control (violating Fable's Theorem) must show TVD > 1e-2");
    }

    REQ_CHECK(max_prune_rate_015 > 0.10, "Pruning at threshold=0.15 must actively prune steps (non-trivial!)");

    // Greedy (T = 0) + Philox Gumbel-Max Stochastic (T = 0.8 top_p=0.9, T = 1.0 unfiltered)
    int greedy_diffs = 0;
    int greedy_pruned_steps = 0;
    for (int root = 0; root < Toy4Tok3StepModel::V; ++root) {
        ds41::SampleParams greedy{};
        greedy.temperature = 0.0f;
        int dummy = 0;
        auto seq_full  = model.simulate_philox_coupled(root, greedy, false, 0.15f, dummy);
        auto seq_prune = model.simulate_philox_coupled(root, greedy, true,  0.35f, greedy_pruned_steps);
        if (seq_full != seq_prune) ++greedy_diffs;
    }
    REQ_CHECK(greedy_diffs == 0, "Greedy (T=0) L20 Token-Peek pruning must have 0 mismatches (TVD = 0)");

    int philox_diffs = 0;
    int philox_pruned_steps = 0;
    for (uint64_t seed = 1; seed <= 500; ++seed) {
        for (int root = 0; root < Toy4Tok3StepModel::V; ++root) {
            ds41::SampleParams sp{};
            sp.seed        = seed * 10007ULL + static_cast<uint64_t>(root);
            sp.temperature = (seed & 1ULL) ? 1.0f : 0.8f;
            sp.top_p       = (seed & 1ULL) ? 1.0f : 0.9f;
            sp.top_k       = (seed % 3 == 0) ? 3 : 0;
            int dummy = 0;
            auto seq_full  = model.simulate_philox_coupled(root, sp, false, 0.15f, dummy);
            auto seq_prune = model.simulate_philox_coupled(root, sp, true,  0.15f, philox_pruned_steps);
            if (seq_full != seq_prune) ++philox_diffs;
        }
    }
    REQ_CHECK(philox_diffs == 0, "Philox Gumbel-Max stochastic sampling must be 100% BIT-IDENTICAL");
    REQ_CHECK(philox_pruned_steps > 200, "Philox test must actively exercise L20 pruning");

    std::printf("[KILL-GATE] Exhaustive 4-tok/3-step Stochastic TVD: worst_vs_full=%.3e worst_vs_exact=%.3e (limit 1e-12) PASS\n",
                worst_tvd_vs_full, worst_tvd_vs_exact);
    std::printf("[KILL-GATE] Negative-control (violated Fable Theorem) min_TVD=%.4f (>0.01) PASS\n",
                min_neg_ctrl_tvd);
    std::printf("[KILL-GATE] Greedy diffs=%d | Philox Gumbel-Max diffs=%d / 2000 runs (pruned_steps=%d) PASS\n",
                greedy_diffs, philox_diffs, philox_pruned_steps);
}

// ============================================================================
// TEST 2: Closed-Form Ridge Calibration + INT8 Quantization Fidelity
// ============================================================================
void test_ridge_calibration_and_int8_fidelity() {
    const int H = 64;
    const int R = 16;
    const int N = 400;
    uint64_t s = 0x5249444745ULL;

    std::vector<float> P_h(R * H), B_mat(R * H), true_w(R);
    for (auto& v : P_h)   v = rng_f32(s, -0.5f, 0.5f);
    for (auto& v : B_mat) v = rng_f32(s, -0.5f, 0.5f);
    for (auto& v : true_w) v = rng_f32(s, -1.5f, 1.5f);
    const float true_bias = -0.4f;

    std::vector<float> h_samps(N * H), e_samps(N * H), targets(N);
    for (int i = 0; i < N; ++i) {
        float* hi = h_samps.data() + static_cast<size_t>(i) * H;
        float* ei = e_samps.data() + static_cast<size_t>(i) * H;
        for (int c = 0; c < H; ++c) {
            hi[c] = rng_f32(s, -1.0f, 1.0f);
            ei[c] = rng_f32(s, -1.0f, 1.0f);
        }
        double score = true_bias;
        for (int r = 0; r < R; ++r) {
            double u = 0.0, v = 0.0;
            for (int c = 0; c < H; ++c) {
                u += static_cast<double>(P_h[static_cast<size_t>(r) * H + c]) * hi[c];
                v += static_cast<double>(B_mat[static_cast<size_t>(r) * H + c]) * ei[c];
            }
            score += static_cast<double>(true_w[r]) * u * v;
        }
        targets[i] = static_cast<float>(score);
    }

    ds41::L20TokenPeekProbe probe;
    bool ok = probe.calibrate_ridge_subspace(
        P_h.data(), B_mat.data(), h_samps.data(), e_samps.data(),
        targets.data(), N, H, R, /*lambda=*/1e-6, /*is_binary_labels=*/false);
    REQ_CHECK(ok && probe.calibrated, "Closed-form ridge subspace calibration must succeed");

    double mse_f32 = 0.0;
    double mse_i8  = 0.0;
    for (int i = 0; i < N; ++i) {
        const float* hi = h_samps.data() + static_cast<size_t>(i) * H;
        const float* ei = e_samps.data() + static_cast<size_t>(i) * H;
        const float pf32 = probe.eval_lens_f32(hi, ei) + probe.logit_bias;
        const float pi8  = probe.eval_lens_i8(hi, ei) + probe.logit_bias;
        const double df = static_cast<double>(pf32 - targets[i]);
        const double di = static_cast<double>(pi8  - targets[i]);
        mse_f32 += df * df;
        mse_i8  += di * di;
    }
    mse_f32 /= N;
    mse_i8  /= N;

    REQ_CHECK(mse_f32 < 1e-6, "Closed-form ridge must recover noiseless bilinear signal (MSE < 1e-6)");
    REQ_CHECK(mse_i8  < 5e-2, "Compact INT8 probe must track FP32 ridge signal closely");
    std::printf("[RIDGE] Closed-form Cholesky recovery: mse_f32=%.3e mse_i8=%.3e PASS\n", mse_f32, mse_i8);
}

// ============================================================================
// TEST 3: NaN / Inf / Uncalibrated / Boundary Safety Tests
// ============================================================================
void test_nan_and_boundary_safety() {
    const int H = 16;
    const int R = 4;
    ds41::L20TokenPeekProbe probe;
    probe.init_random_projections(H, R, 0xCAFEu);

    std::vector<float> h(6 * H, 0.5f);
    std::vector<float> e(5 * H, 0.5f);

    // 1. Uncalibrated probe MUST fail safe (keep all M rows!)
    auto r_uncal = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, 0.15f);
    REQ_CHECK(r_uncal.keep_rows == 6 && r_uncal.pruned_rows == 0 && r_uncal.safe_fallback,
              "Uncalibrated probe must fail-safe and keep all rows");

    // Calibrate cleanly with strong negative bias so it WOULD prune finite inputs
    probe.logit_scale = 1.0f;
    probe.logit_bias  = -10.0f;
    probe.calibrated  = true;

    auto r_finite = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, 0.15f);
    REQ_CHECK(r_finite.keep_rows == 1 && r_finite.pruned_rows == 5 && !r_finite.safe_fallback,
              "Strong negative-bias finite input must prune rows 1..5 while ALWAYS keeping row 0");

    // 2. NaN in h_20 -> MUST fail safe (keep all M rows!)
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    h[3] = qnan;
    auto r_nan_h = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, 0.15f);
    REQ_CHECK(r_nan_h.keep_rows == 6 && r_nan_h.safe_fallback, "NaN in h_20 must fail-safe");
    h[3] = 0.5f;

    // 3. +Inf in draft_embeds -> MUST fail safe!
    e[H + 2] = pinf;
    probe.logit_bias = 5.0f; // step 1 passes, step 2 hits +Inf!
    auto r_inf_e = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, 0.15f);
    REQ_CHECK(r_inf_e.keep_rows == 6 && r_inf_e.safe_fallback, "Inf in draft_embeds must fail-safe");
    e[H + 2] = 0.5f;

    // 4. INT8 path NaN safety
    probe.use_int8 = true;
    h[0] = qnan;
    auto r_nan_i8 = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, 0.15f);
    REQ_CHECK(r_nan_i8.keep_rows == 6 && r_nan_i8.safe_fallback, "INT8 path must fail-safe on NaN");
    h[0] = 0.5f;

    // 5. NaN threshold, null pointers, M <= 1
    auto r_nan_thr = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 6, qnan);
    REQ_CHECK(r_nan_thr.keep_rows == 6 && r_nan_thr.safe_fallback, "NaN threshold must fail-safe");
    auto r_null = ds41::prune_rows_l20_token_peek(probe, nullptr, e.data(), 6, 0.15f);
    REQ_CHECK(r_null.keep_rows == 6 && r_null.safe_fallback, "Null h_20 must fail-safe");
    auto r_m1 = ds41::prune_rows_l20_token_peek(probe, h.data(), e.data(), 1, 0.15f);
    REQ_CHECK(r_m1.keep_rows == 1 && r_m1.pruned_rows == 0, "M=1 must keep row 0");

    // 6. Ridge solver rejects NaN / negative lambda
    std::vector<double> bad_x = {1.0, qnan, 1.0, 2.0};
    std::vector<double> bad_y = {1.0, 2.0};
    std::vector<double> out_w;
    REQ_CHECK(!ds41::solve_ridge_cholesky(bad_x.data(), bad_y.data(), 2, 2, 1e-2, false, out_w),
              "solve_ridge_cholesky must reject NaN inputs");
    bad_x[1] = 0.5;
    REQ_CHECK(!ds41::solve_ridge_cholesky(bad_x.data(), bad_y.data(), 2, 2, -1.0, false, out_w),
              "solve_ridge_cholesky must reject negative lambda");

    std::printf("[SAFETY] NaN/Inf/Uncalibrated/Boundary fail-safe checks PASS\n");
}

// ============================================================================
// TEST 4: Full-Scale Rank-64 (H=5120, R=64) Footprint & Latency Benchmark
// ============================================================================
void test_rank64_full_scale_latency_and_footprint() {
    const int H = ds41::kHiddenSize;            // 5120
    const int R = ds41::kL20PrunerDefaultRank;  // 64
    const int M = 6;                            // C1 M=6 (root + 5 drafts)

    ds41::L20TokenPeekProbe probe;
    probe.init_random_projections(H, R, 0xD5410064ULL);
    probe.logit_scale = 1.0f;
    probe.logit_bias  = 1.5f; // keep drafts so all 5 probes run full depth during latency bench!
    probe.calibrated  = true;
    probe.use_int8    = true;

    const size_t w_bytes = probe.int8_weight_bytes();
    const size_t t_bytes = probe.int8_total_bytes();
    REQ_CHECK(w_bytes == 655360u, "Compact INT8 A+B weights at R=64, H=5120 must be exact 655,360 bytes (655 KB)");
    REQ_CHECK(t_bytes <= 656000u, "Total INT8 weights + scales must be <= 656 KB");

    uint64_t s = 0xBEEF64ULL;
    std::vector<float> h20(static_cast<size_t>(M) * H);
    std::vector<float> emb(static_cast<size_t>(M - 1) * H);
    for (auto& v : h20) v = rng_f32(s, -1.0f, 1.0f);
    for (auto& v : emb) v = rng_f32(s, -1.0f, 1.0f);

    // Warmup
    volatile int32_t sink = 0;
    for (int i = 0; i < 10; ++i) {
        auto r = ds41::prune_rows_l20_token_peek(probe, h20.data(), emb.data(), M, 0.15f);
        sink += r.keep_rows;
    }

    const int iters = 100;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        auto r = ds41::prune_rows_l20_token_peek(probe, h20.data(), emb.data(), M, 0.15f);
        sink += r.keep_rows;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_per_call = total_us / static_cast<double>(iters);
    const double us_per_draft = us_per_call / static_cast<double>(M - 1);

    // Also time FP32 path
    probe.use_int8 = false;
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        auto r = ds41::prune_rows_l20_token_peek(probe, h20.data(), emb.data(), M, 0.15f);
        sink += r.keep_rows;
    }
    auto t3 = std::chrono::steady_clock::now();
    const double f32_us_per_draft =
        std::chrono::duration<double, std::micro>(t3 - t2).count() / static_cast<double>(iters * (M - 1));

    REQ_CHECK(sink > 0 && std::isfinite(us_per_draft) && us_per_draft > 0.0,
              "Rank-64 probe latency measurement must be finite and positive");
    std::printf("[RANK-64 H=%d R=%d] INT8 weights=%zu B (total=%zu B) | Host CPU latency: "
                "INT8=%.1f us/draft (%.1f us for M=%d) | FP32=%.1f us/draft PASS\n",
                H, R, w_bytes, t_bytes, us_per_draft, us_per_call, M, f32_us_per_draft);
}

} // namespace

int main() {
    std::printf("=== ds41-fast Fable #B-3: L20 Token-Peek Rank-64 Draft Pruner Host Tests ===\n");
    test_fable_mandatory_kill_gate_exhaustive_tvd();
    test_ridge_calibration_and_int8_fidelity();
    test_nan_and_boundary_safety();
    test_rank64_full_scale_latency_and_footprint();

    std::printf("\nSUMMARY: %d checks executed, %d failures.\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

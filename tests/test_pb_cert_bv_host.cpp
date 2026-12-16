// ============================================================================
// tests/test_pb_cert_bv_host.cpp — Strict Host Verification for `PB-Cert-BV`
//   (Pass 15N: Block-32 INT8 + Outlier-64 BF16 Rateless Exact `BlockVerify`)
//
// Tests:
//   1. Layout & Storage Budget (`V_local = 32320, H = 5120 -> 173.1 MB = 8.36 b/w`)
//   2. Soundness Proof of Cauchy-Schwarz + Higham Logit Interval Enclosure
//      (normal heavy-tailed, outlier-only x_rem=0, subnormal weights, midpoints)
//   3. Realistic Heavy-Tailed Softmax `W = 4` Distributed `BlockVerify` &
//      `TokenVerify` at `T = 0.6, 0.8, 1.0` (`0 / N` certification errors!)
//   4. Adversarial Near-Ties, Boundary `u_acc in (h_lo, h_hi]`, Flat Uniform,
//      and Extreme Sharpness (`0 / N` bit diffs, guaranteed fail-closed!)
// ============================================================================

#include "ds41_pb_cert_bv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace ds41::pb_cert;
using namespace ds41::bverify;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Generate realistic DeepSeek-style BF16 head weights [V, H] and hidden states [M, H]
// where ~45% of activation energy concentrates in the top-64 RMSNorm outlier channels
// and target logits follow a realistic heavy-tailed LLM softmax distribution.
struct SyntheticModel {
    int32_t V = 0;
    int32_t H = 0;
    std::vector<float>    norm_scores;  // [H] |final_norm.weight|
    std::vector<int32_t>  outlier_idx;  // [64]
    std::vector<uint16_t> head_bf16;    // [V * H]
    std::vector<PbCertHeadHost> shards; // [W]

    void build(int32_t v_total, int32_t hidden, int W, uint64_t seed) {
        V = v_total;
        H = hidden;
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> n01(0.0f, 1.0f);

        // 1. Channel importance scores: 64 outlier channels have ~6x larger RMSNorm gamma
        norm_scores.resize(static_cast<size_t>(H));
        for (int32_t k = 0; k < H; ++k) {
            norm_scores[static_cast<size_t>(k)] = 0.8f + 0.4f * std::fabs(n01(rng));
        }
        // Pick 64 scattered outlier channels deterministically
        for (int32_t i = 0; i < kOutlierChannels; ++i) {
            const int32_t idx = (i * 73 + 17) % H;
            norm_scores[static_cast<size_t>(idx)] = 5.5f + 2.5f * std::fabs(n01(rng));
        }
        outlier_idx = select_outlier_channels_top64(norm_scores.data(), H, kOutlierChannels);

        // 2. Weight matrix: low-rank semantic prototypes + isotropic Gaussian (std ~ 0.025)
        //    so realistic activations yield sharp heavy-tailed softmax logits!
        constexpr int32_t kLatent = 16;
        std::vector<float> proto(static_cast<size_t>(kLatent) * static_cast<size_t>(H));
        for (float& p : proto) p = n01(rng) * (0.045f / std::sqrt(static_cast<float>(kLatent)));

        head_bf16.resize(static_cast<size_t>(V) * static_cast<size_t>(H));
        for (int32_t v = 0; v < V; ++v) {
            const float w_std = 0.024f;
            // Assign each vocab row a mild random prototype loading (some rows aligned with topics)
            float coef[kLatent]{};
            if (v < 64) {
                // Make first 64 tokens strong topic anchors so heavy tails arise naturally
                coef[v % kLatent] = 1.6f;
            } else if ((v & 7) == 0) {
                coef[(v >> 3) % kLatent] = 0.65f;
            }
            for (int32_t k = 0; k < H; ++k) {
                float val = n01(rng) * w_std;
                for (int32_t l = 0; l < kLatent; ++l) {
                    if (coef[l] != 0.0f) {
                        val += coef[l] * proto[static_cast<size_t>(l) * static_cast<size_t>(H) + static_cast<size_t>(k)];
                    }
                }
                head_bf16[static_cast<size_t>(v) * static_cast<size_t>(H) + static_cast<size_t>(k)] =
                    f32_to_bf16_bits_rn(val);
            }
        }

        // 3. Pack W sharded `PbCertHeadHost` instances
        shards.resize(static_cast<size_t>(W));
        const int32_t vl = V / W;
        for (int r = 0; r < W; ++r) {
            const uint16_t* sh_ptr = head_bf16.data() + static_cast<size_t>(r * vl) * static_cast<size_t>(H);
            const bool ok = pack_lm_head_pb_cert_int8_o64(
                sh_ptr, vl, H, outlier_idx.data(), kOutlierChannels, shards[static_cast<size_t>(r)]);
            CHECK(ok, "pack_lm_head_pb_cert_int8_o64 failed for shard %d", r);
        }
    }

    // Generate BF16 hidden state x [M, H] aligned with random peak tokens so softmax
    // has realistic LLM entropy. `sharpness` controls peak height (1.0 = sharp/code, 0.35 = high-entropy prose).
    void make_realistic_x(
        int32_t M,
        std::mt19937_64& rng,
        std::vector<uint16_t>& x_bf16,
        std::vector<float>& exact_logits,
        float sharpness = 1.0f
    ) const {
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::uniform_int_distribution<int32_t> tok_dist(0, V - 1);

        x_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
        exact_logits.resize(static_cast<size_t>(M) * static_cast<size_t>(V));

        std::vector<uint8_t> is_out(static_cast<size_t>(H), 0u);
        for (int32_t idx : outlier_idx) is_out[static_cast<size_t>(idx)] = 1u;

        for (int32_t m = 0; m < M; ++m) {
            const int32_t t0 = tok_dist(rng);
            const int32_t t1 = tok_dist(rng);
            const int32_t t2 = tok_dist(rng);
            const int32_t t3 = tok_dist(rng);
            std::vector<float> xf(static_cast<size_t>(H), 0.0f);
            for (int32_t k = 0; k < H; ++k) {
                const float w0 = bf16_bits_to_f32(head_bf16[static_cast<size_t>(t0) * static_cast<size_t>(H) + static_cast<size_t>(k)]);
                const float w1 = bf16_bits_to_f32(head_bf16[static_cast<size_t>(t1) * static_cast<size_t>(H) + static_cast<size_t>(k)]);
                const float w2 = bf16_bits_to_f32(head_bf16[static_cast<size_t>(t2) * static_cast<size_t>(H) + static_cast<size_t>(k)]);
                const float w3 = bf16_bits_to_f32(head_bf16[static_cast<size_t>(t3) * static_cast<size_t>(H) + static_cast<size_t>(k)]);
                const float bg_scale = is_out[static_cast<size_t>(k)] ? 4.8f : 0.45f;
                float val = sharpness * (5.2f * w0 + 4.0f * w1 + 3.2f * w2 + 2.4f * w3) + bg_scale * n01(rng);
                xf[static_cast<size_t>(k)] = val;
            }
            // RMSNorm to realistic ||x||_2 ~ 65-75 (DeepSeek H = 5120 rms ~ 1.0)
            double sum2 = 0.0;
            for (float v : xf) sum2 += static_cast<double>(v) * static_cast<double>(v);
            const float inv_rms = static_cast<float>(std::sqrt(static_cast<double>(H) / (sum2 + 1e-8)));
            uint16_t* xm = x_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
            for (int32_t k = 0; k < H; ++k) {
                xm[k] = f32_to_bf16_bits_rn(xf[static_cast<size_t>(k)] * inv_rms);
            }
            // Compute exact reference BF16 logits
            for (int32_t v = 0; v < V; ++v) {
                exact_logits[static_cast<size_t>(m) * static_cast<size_t>(V) + static_cast<size_t>(v)] =
                    host_exact_bf16_dot(xm, head_bf16.data() + static_cast<size_t>(v) * static_cast<size_t>(H), H);
            }
        }
    }
};

// Sample draft token from draft logits q at temperature T_q via Philox4x32 Gumbel-Max
int32_t sample_from_logits(
    const float* logits,
    int32_t V,
    double inv_tq,
    uint64_t seed,
    uint64_t pos
) {
    int32_t best_id = 0;
    double best_s = -1e300;
    for (int32_t v = 0; v < V; ++v) {
        const double sc = static_cast<double>(logits[v]) * inv_tq +
            philox_verify_gumbel_f64(seed, pos, static_cast<uint32_t>(v), kDomainDraftGumbel);
        if (v == 0 || sc > best_s) {
            best_s = sc;
            best_id = v;
        }
    }
    return best_id;
}

void test_layout_and_storage_budget() {
    const PbCertHeadLayout l = PbCertHeadLayout::make(kDefaultVLocal, kDefaultHiddenSize, kOutlierChannels);
    CHECK(l.valid(), "Default 32320x5120 layout must be valid");
    CHECK(l.K_rem == 5056, "K_rem must be 5056, got %d", l.K_rem);
    CHECK(l.n_blocks == 158, "n_blocks must be 158, got %d", l.n_blocks);
    CHECK(l.blk_stride == 160, "blk_stride must be 160, got %d", l.blk_stride);

    const double mb = static_cast<double>(l.total_bytes()) / (1024.0 * 1024.0);
    const double bpw = l.bits_per_weight();
    const double bf16_mb = (static_cast<double>(l.V_local) * l.H * 2.0) / (1024.0 * 1024.0);
    std::printf("[Test 1] Layout V_local=%d H=%d O=%d: %.2f MiB (%.3f b/w) vs %.2f MiB BF16 (%.2fx smaller)\n",
                l.V_local, l.H, l.O, mb, bpw, bf16_mb, bf16_mb / mb);
    CHECK(bpw > 8.20 && bpw < 8.50, "Expected ~8.36 b/w, got %.4f", bpw);
    CHECK(l.total_bytes() < 175u * 1024u * 1024u, "Expected < 175 MiB/rank");
}

void test_cauchy_schwarz_soundness_edge_cases() {
    std::printf("[Test 2] Cauchy-Schwarz + Higham interval soundness edge cases...\n");
    constexpr int32_t V = 128;
    constexpr int32_t H = 5120;
    std::mt19937_64 rng(0x15A11CE5ULL);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    std::vector<uint16_t> head(static_cast<size_t>(V) * static_cast<size_t>(H));
    for (int32_t v = 0; v < V; ++v) {
        for (int32_t k = 0; k < H; ++k) {
            float val = 0.0f;
            if (v == 0) {
                val = 0.0f; // all-zero row
            } else if (v == 1) {
                val = (k & 1) ? 1e-36f : -1e-36f; // deep subnormal weights
            } else if (v == 2) {
                val = ((k % 32) == 0) ? 12.0f : 0.001f * n01(rng); // huge intra-block dynamic range
            } else if (v == 3) {
                val = ((k & 1) ? 1.0f : -1.0f) * 0.5f; // sign-alternating
            } else {
                val = n01(rng) * 0.03f;
            }
            head[static_cast<size_t>(v) * static_cast<size_t>(H) + static_cast<size_t>(k)] =
                f32_to_bf16_bits_rn(val);
        }
    }

    std::vector<int32_t> oidx(kOutlierChannels);
    for (int32_t i = 0; i < kOutlierChannels; ++i) oidx[static_cast<size_t>(i)] = i * 79;

    PbCertHeadHost packed{};
    CHECK(pack_lm_head_pb_cert_int8_o64(head.data(), V, H, oidx.data(), kOutlierChannels, packed),
          "pack failed in edge-case test");

    // 4 adversarial activation vectors:
    //   m=0: normal heavy outlier
    //   m=1: ONLY outlier channels non-zero (x_rem_norm == 0, x_full_norm == huge!)
    //   m=2: ONLY rem channels non-zero, huge magnitude
    //   m=3: tiny subnormal activation
    constexpr int32_t M = 4;
    std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * static_cast<size_t>(H), 0u);
    for (int32_t k = 0; k < H; ++k) {
        x_bf16[0 * H + k] = f32_to_bf16_bits_rn(n01(rng));
        x_bf16[2 * H + k] = f32_to_bf16_bits_rn(n01(rng) * 250.0f);
        x_bf16[3 * H + k] = f32_to_bf16_bits_rn(n01(rng) * 1e-20f);
    }
    for (int32_t idx : packed.outlier_idx) {
        x_bf16[1 * H + idx] = f32_to_bf16_bits_rn(1000.0f * (1.0f + 0.1f * n01(rng)));
        x_bf16[2 * H + idx] = 0u;
    }

    int violations = 0;
    double max_err_normal = 0.0, max_eps_normal = 0.0;
    for (int32_t m = 0; m < M; ++m) {
        const uint16_t* xm = x_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
        std::vector<float> xo(kOutlierChannels), xr(packed.layout.K_rem);
        double out2 = 0.0, rem2 = 0.0;
        for (int32_t i = 0; i < kOutlierChannels; ++i) {
            xo[static_cast<size_t>(i)] = bf16_bits_to_f32(xm[packed.outlier_idx[static_cast<size_t>(i)]]);
            out2 += static_cast<double>(xo[static_cast<size_t>(i)]) * static_cast<double>(xo[static_cast<size_t>(i)]);
        }
        for (int32_t i = 0; i < packed.layout.K_rem; ++i) {
            xr[static_cast<size_t>(i)] = bf16_bits_to_f32(xm[packed.rem_idx[static_cast<size_t>(i)]]);
            rem2 += static_cast<double>(xr[static_cast<size_t>(i)]) * static_cast<double>(xr[static_cast<size_t>(i)]);
        }
        const float xrn = round_up_f32(std::sqrt(rem2) * 1.0001);
        const float xfn = round_up_f32(std::sqrt(out2 + rem2) * 1.0001);

        for (int32_t v = 0; v < V; ++v) {
            const float z_ex = host_exact_bf16_dot(xm, head.data() + static_cast<size_t>(v) * static_cast<size_t>(H), H);
            const float z_ht = host_packed_dot_row(packed, v, xo.data(), xr.data());
            const double eps = compute_logit_eps_f64(
                packed.err_norm[static_cast<size_t>(v)], packed.w_norm[static_cast<size_t>(v)], xrn, xfn);
            const double err = std::fabs(static_cast<double>(z_ex) - static_cast<double>(z_ht));
            if (err > eps) {
                ++violations;
                std::fprintf(stderr, "BOUND VIOLATION m=%d v=%d: err=%.9g > eps=%.9g\n", m, v, err, eps);
            }
            if (m == 0 && v >= 4) {
                if (err > max_err_normal) max_err_normal = err;
                if (eps > max_eps_normal) max_eps_normal = eps;
            }
        }
    }
    std::printf("  -> violations=%d / %d (normal max_err=%.4f, max_eps=%.4f logits)\n",
                violations, M * V, max_err_normal, max_eps_normal);
    CHECK(violations == 0, "Expected 0 Cauchy-Schwarz bound violations, got %d", violations);
}

void test_realistic_heavy_tailed_bv_and_tv() {
    std::printf("[Test 3] Realistic heavy-tailed & high-entropy W=4 BlockVerify/TokenVerify (T=0.6, 0.8, 1.0)...\n");
    // V_total = 2048 (W=4 shards of 512), H = 5120 (real full hidden size!), K = 5, A_per_shard = 64 (256 global)
    constexpr int32_t V_total = 2048;
    constexpr int32_t H       = 5120;
    constexpr int     W       = 4;
    constexpr int32_t K       = 5;
    constexpr int32_t A_shard = 64; // 4 * 64 = 256 global active tokens

    SyntheticModel model;
    model.build(V_total, H, W, 0xD541154EULL);

    std::mt19937_64 rng(0xBADC0FFEE1234567ULL);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    struct Regime { const char* name; double T; float sharpness; int trials; double min_cert_pct; };
    const Regime regimes[5] = {
        {"T=0.6 sharp ", 0.6, 1.00f, 20, 90.0},
        {"T=0.8 sharp ", 0.8, 1.00f, 20, 90.0},
        {"T=1.0 sharp ", 1.0, 1.00f, 20, 90.0},
        {"T=1.0 prose ", 1.0, 0.58f, 25, 85.0}, // realistic LLM prose (~98-99% mass in top-256 -> ~92-96% Pass-1 cert)
        {"T=1.0 flat  ", 1.0, 0.35f, 15,  0.0}, // ultra-flat tail stress (~30% tail mass -> heavy fail-closed fallback!)
    };

    int total_trials = 0;
    int total_diffs  = 0;
    int total_cert_errors = 0;

    for (const Regime& reg : regimes) {
        const double T = reg.T;
        int cert_pass1 = 0;
        int bonus_only = 0;
        int diffs_t    = 0;
        double sum_logz_w = 0.0;
        double max_err_t = 0.0;
        double min_slack_t = 1e300;

        for (int tr = 0; tr < reg.trials; ++tr) {
            std::vector<uint16_t> x_bf16;
            std::vector<float> exact_logits;
            model.make_realistic_x(K + 1, rng, x_bf16, exact_logits, reg.sharpness);

            // Draft logits q = target logits + realistic DSpark perturbation (std ~ 0.35)
            std::vector<float> draft_logits(static_cast<size_t>(K) * static_cast<size_t>(V_total));
            std::vector<int32_t> draft_tokens(static_cast<size_t>(K));
            const uint64_t step_seed = derive_step_seed(0xABCDEF0123456789ULL + static_cast<uint64_t>(tr),
                                                        static_cast<uint64_t>(tr + 1));
            const uint64_t base_pos  = 100ULL + static_cast<uint64_t>(tr) * 8ULL;

            for (int32_t j = 0; j < K; ++j) {
                for (int32_t v = 0; v < V_total; ++v) {
                    const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(V_total) + static_cast<size_t>(v);
                    draft_logits[idx] = exact_logits[idx] + 0.35f * n01(rng);
                }
                draft_tokens[static_cast<size_t>(j)] = sample_from_logits(
                    draft_logits.data() + static_cast<size_t>(j) * static_cast<size_t>(V_total),
                    V_total, 1.0 / T, step_seed, base_pos + static_cast<uint64_t>(j));
            }

            // Ground-truth full BF16 BlockVerify (W=4)
            const CpuVerifyResult ref_bv = verify_block_distributed_cpu(
                SpecVerifyMode::Block, exact_logits.data(), draft_logits.data(), draft_tokens.data(),
                K, V_total, W, T, T, step_seed, base_pos);

            // PB-Cert-BV (W=4)
            const HostPbCertDiagnostics diag_bv = run_pb_cert_bv_host(
                SpecVerifyMode::Block, model.head_bf16.data(), model.shards, x_bf16.data(),
                draft_logits.data(), draft_tokens.data(),
                K, V_total, H, T, T, step_seed, base_pos, A_shard);

            ++total_trials;
            if (diag_bv.pass1_certified) ++cert_pass1;
            if (diag_bv.bonus_only_uncert) ++bonus_only;
            sum_logz_w += diag_bv.max_logz_width;
            if (diag_bv.max_logit_err > max_err_t) max_err_t = diag_bv.max_logit_err;
            if (diag_bv.min_bound_slack < min_slack_t) min_slack_t = diag_bv.min_bound_slack;

            const bool match_bv = (diag_bv.accepted_drafts == ref_bv.accepted_drafts) &&
                                  (diag_bv.final_token == ref_bv.final_token);
            if (!match_bv) {
                ++diffs_t;
                ++total_diffs;
                if (diag_bv.pass1_certified) ++total_cert_errors;
                std::fprintf(stderr,
                    "MISMATCH BV %s tr=%d cert=%d: pb=(acc=%d tok=%d) vs ref=(acc=%d tok=%d)\n",
                    reg.name, tr, diag_bv.pass1_certified ? 1 : 0,
                    diag_bv.accepted_drafts, diag_bv.final_token,
                    ref_bv.accepted_drafts, ref_bv.final_token);
            }

            // Also verify TokenVerify on every 5th trial!
            if ((tr % 5) == 0) {
                const CpuVerifyResult ref_tv = verify_block_distributed_cpu(
                    SpecVerifyMode::Token, exact_logits.data(), draft_logits.data(), draft_tokens.data(),
                    K, V_total, W, T, T, step_seed, base_pos);
                const HostPbCertDiagnostics diag_tv = run_pb_cert_bv_host(
                    SpecVerifyMode::Token, model.head_bf16.data(), model.shards, x_bf16.data(),
                    draft_logits.data(), draft_tokens.data(),
                    K, V_total, H, T, T, step_seed, base_pos, A_shard);
                const bool match_tv = (diag_tv.accepted_drafts == ref_tv.accepted_drafts) &&
                                      (diag_tv.final_token == ref_tv.final_token);
                if (!match_tv) {
                    ++total_diffs;
                    if (diag_tv.pass1_certified) ++total_cert_errors;
                    std::fprintf(stderr, "MISMATCH TV %s tr=%d\n", reg.name, tr);
                }
            }
        }

        const double cert_pct = 100.0 * static_cast<double>(cert_pass1) / static_cast<double>(reg.trials);
        const double avg_lz_w = sum_logz_w / static_cast<double>(reg.trials);
        std::printf("  %s: Pass-1 cert = %d/%d (%.1f%%), bonus_only=%d, avg_logZ_width=%.5f, max_err=%.4f, min_slack=%.4f, diffs=%d\n",
                    reg.name, cert_pass1, reg.trials, cert_pct, bonus_only, avg_lz_w, max_err_t, min_slack_t, diffs_t);
        CHECK(diffs_t == 0, "Expected 0 diffs in %s, got %d", reg.name, diffs_t);
        CHECK(min_slack_t >= 0.0, "Negative Cauchy-Schwarz bound slack %.6g in %s!", min_slack_t, reg.name);
        CHECK(cert_pct >= reg.min_cert_pct, "Expected Pass-1 cert rate >= %.1f%% in %s, got %.1f%%",
              reg.min_cert_pct, reg.name, cert_pct);
    }

    CHECK(total_cert_errors == 0, "Expected 0 false certifications, got %d", total_cert_errors);
    CHECK(total_diffs == 0, "Expected 0 total diffs across %d trials, got %d", total_trials, total_diffs);
}

void test_adversarial_near_ties_and_boundaries() {
    std::printf("[Test 4] Adversarial near-ties, boundary u_acc, flat uniform, and sharp T...\n");
    constexpr int32_t V_total = 1024;
    constexpr int32_t H       = 5120;
    constexpr int     W       = 4;
    constexpr int32_t K       = 4;
    constexpr int32_t A_shard = 16; // deliberately tight active set to stress-test interval width!

    SyntheticModel model;
    model.build(V_total, H, W, 0xCAFEBABEULL);

    // 4a. Duplicate exact rows v=0 and v=1 (forced exact 0-diff tie!)
    for (int32_t k = 0; k < H; ++k) {
        model.head_bf16[1 * H + k] = model.head_bf16[0 * H + k];
    }
    // Re-pack shard 0 after making row 1 identical to row 0
    CHECK(pack_lm_head_pb_cert_int8_o64(
              model.head_bf16.data(), V_total / W, H, model.outlier_idx.data(),
              kOutlierChannels, model.shards[0]),
          "repack shard 0 failed");

    std::mt19937_64 rng(0x9988776655443322ULL);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    // Run 30 adversarial trials: flat uniform logits, sharp T=0.15, and deliberately misaligned q
    int adv_diffs = 0;
    int adv_uncert_caught = 0;
    for (int tr = 0; tr < 30; ++tr) {
        std::vector<uint16_t> x_bf16;
        std::vector<float> exact_logits;
        model.make_realistic_x(K + 1, rng, x_bf16, exact_logits);

        double T = 1.0;
        if (tr < 10) {
            // Flat / near-zero activation -> near-uniform logits (maximizes tail mass -> stresses fallback!)
            for (uint16_t& b : x_bf16) b = f32_to_bf16_bits_rn(0.02f * n01(rng));
            for (int32_t m = 0; m <= K; ++m) {
                for (int32_t v = 0; v < V_total; ++v) {
                    exact_logits[static_cast<size_t>(m) * V_total + v] = host_exact_bf16_dot(
                        x_bf16.data() + static_cast<size_t>(m) * H,
                        model.head_bf16.data() + static_cast<size_t>(v) * H, H);
                }
            }
            T = 1.0;
        } else if (tr < 20) {
            T = 0.15; // very sharp softmax
        } else {
            T = 1.0; // standard with tiny active cap A_shard=16
        }

        std::vector<float> draft_logits(static_cast<size_t>(K) * static_cast<size_t>(V_total));
        std::vector<int32_t> draft_tokens(static_cast<size_t>(K));
        for (int32_t j = 0; j < K; ++j) {
            for (int32_t v = 0; v < V_total; ++v) {
                const size_t idx = static_cast<size_t>(j) * V_total + v;
                // Make draft logits very close to target logits on half of trials to trigger residual ties!
                const float noise = (tr % 2 == 0) ? 0.01f : 0.6f;
                draft_logits[idx] = exact_logits[idx] + noise * n01(rng);
            }
            draft_tokens[static_cast<size_t>(j)] = sample_from_logits(
                draft_logits.data() + static_cast<size_t>(j) * V_total,
                V_total, 1.0 / T, 0x1111ULL + tr, 50ULL + j);
        }

        const uint64_t seed = derive_step_seed(0x7777ULL, static_cast<uint64_t>(tr + 1));
        const CpuVerifyResult ref = verify_block_distributed_cpu(
            SpecVerifyMode::Block, exact_logits.data(), draft_logits.data(), draft_tokens.data(),
            K, V_total, W, T, T, seed, 50ULL);

        const HostPbCertDiagnostics diag = run_pb_cert_bv_host(
            SpecVerifyMode::Block, model.head_bf16.data(), model.shards, x_bf16.data(),
            draft_logits.data(), draft_tokens.data(),
            K, V_total, H, T, T, seed, 50ULL, A_shard);

        if (!diag.pass1_certified) ++adv_uncert_caught;
        if (diag.accepted_drafts != ref.accepted_drafts || diag.final_token != ref.final_token) {
            ++adv_diffs;
            std::fprintf(stderr, "ADV MISMATCH tr=%d cert=%d: pb=(%d,%d) vs ref=(%d,%d)\n",
                         tr, diag.pass1_certified ? 1 : 0,
                         diag.accepted_drafts, diag.final_token,
                         ref.accepted_drafts, ref.final_token);
        }
    }

    // 4b. Direct unit test of `certify_block_verify_from_u` boundary detection:
    //     Force u_acc[2] strictly inside (h_lo[2], h_hi[2]] -> MUST report certified == false!
    {
        double w_lo[5]     = {1.0, 0.80, 0.60, 0.40, 0.20};
        double w_hi[5]     = {1.0, 0.82, 0.63, 0.43, 0.22};
        double lw_lo[5]    = {0.0, std::log(0.80), std::log(0.60), std::log(0.40), std::log(0.20)};
        double lw_hi[5]    = {0.0, std::log(0.82), std::log(0.63), std::log(0.43), std::log(0.22)};
        double S_lo[5]     = {0.30, 0.25, 0.20, 0.15, 0.0};
        double S_hi[5]     = {0.32, 0.27, 0.22, 0.17, 0.0};
        MergedIntervalCand cands[5]{};
        for (int i = 0; i < 5; ++i) {
            cands[i].valid = true;
            cands[i].S_lo = S_lo[i];
            cands[i].S_hi = S_hi[i];
            cands[i].best_lb_id = 100 + i;
            cands[i].best_lb_score = 5.0;
            cands[i].best_other_ub = 4.0;
            cands[i].gumbel_certified = true;
        }
        // Choose u_acc[4] > 0.22 (continue), u_acc[3] > h_hi[3] (continue),
        // and u_acc[2] right in the middle of (h_lo[2], h_hi[2])!
        const double h2_lo = 0.20 / (0.20 + (1.0 - 0.60)); // 0.3333
        const double h2_hi = 0.22 / (0.22 + (1.0 - 0.63)); // 0.3729
        double u_mid[5] = {0.5, 0.5, 0.5 * (h2_lo + h2_hi), 0.99, 0.99};
        CertBlockVerifyDecision dec{};
        certify_block_verify_from_u(w_lo, w_hi, lw_lo, lw_hi, S_lo, S_hi, cands, 4, u_mid, dec);
        CHECK(!dec.certified && dec.uncert_depth == 2 && !dec.gumbel_uncert,
              "Expected boundary u_acc[2] to fail closed at depth 2, got cert=%d depth=%d",
              dec.certified ? 1 : 0, dec.uncert_depth);

        // Now force u_acc[4] <= w_lo[4] (certified depth tau=4), but make bonus Gumbel uncertified!
        double u_top[5] = {0.5, 0.5, 0.5, 0.5, 0.10};
        cands[4].gumbel_certified = false;
        certify_block_verify_from_u(w_lo, w_hi, lw_lo, lw_hi, S_lo, S_hi, cands, 4, u_top, dec);
        CHECK(!dec.certified && dec.bonus_only_uncert && dec.uncert_depth == 4,
              "Expected bonus-only uncert at depth 4, got cert=%d bonus_only=%d depth=%d",
              dec.certified ? 1 : 0, dec.bonus_only_uncert ? 1 : 0, dec.uncert_depth);
    }

    // 4c. Direct test of `merge_interval_cand_shards` with W=4 competing shards:
    //     Shard 0 has best_lb_id=5 with lb=10.0, ub1=(5, 10.2), ub2=(7, 9.5);
    //     Shard 2 has ub1=(99, 10.05) -> MUST NOT certify because 10.0 < 10.05!
    {
        ShardIntervalCand sh[4]{};
        for (int r = 0; r < 4; ++r) sh[r].valid = 1;
        sh[0].best_lb_id = 5;  sh[0].best_lb_score = 10.0;
        sh[0].ub1_id = 5;      sh[0].ub1_score = 10.2;
        sh[0].ub2_id = 7;      sh[0].ub2_score = 9.5;
        sh[2].best_lb_id = 99; sh[2].best_lb_score = 9.8;
        sh[2].ub1_id = 99;     sh[2].ub1_score = 10.05;
        const MergedIntervalCand m_fail = merge_interval_cand_shards(sh, 4);
        CHECK(!m_fail.gumbel_certified, "Competing shard ub1=10.05 > best_lb=10.0 MUST fail certification!");

        sh[2].ub1_score = 9.95; // now strictly below 10.0!
        const MergedIntervalCand m_pass = merge_interval_cand_shards(sh, 4);
        CHECK(m_pass.gumbel_certified && m_pass.best_lb_id == 5,
              "Expected certified winner id=5 when all other ub <= 9.95 < 10.0");
    }

    std::printf("  -> adversarial diffs=%d / 30 (fail-closed fallbacks triggered=%d/30)\n",
                adv_diffs, adv_uncert_caught);
    CHECK(adv_diffs == 0, "Expected 0 diffs across adversarial trials, got %d", adv_diffs);
}

} // namespace

int main() {
    test_layout_and_storage_budget();
    test_cauchy_schwarz_soundness_edge_cases();
    test_realistic_heavy_tailed_bv_and_tv();
    test_adversarial_near_ties_and_boundaries();

    if (g_failures == 0) {
        std::printf("\nALL PB-CERT-BV HOST TESTS PASSED (0 / N certification errors)!\n");
        return 0;
    }
    std::fprintf(stderr, "\nPB-CERT-BV HOST TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}

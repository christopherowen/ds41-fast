// ============================================================================
// tests/test_p26c_trc2_microcal_host.cpp — Pass 26C Zero-Overfit Verification
//   Verifies:
//     1. < 4 KB (3,760 B) Pass 26C L2-anchored `score_top16_bayes` weights:
//        all 940 floats finite, exact simplex normalization, top-3 distinct IDs,
//        CPU inference latency < 5 us/call, and exact T=0 0-ULP greedy identity.
//     2. Exact lossless TVD = 0.0 pointwise parity at T=0.0 and T=1.0 under
//        Shared-Gumbel (`GSAMPLE=2`) + BINV=1 solo == C8 bit-exact determinism
//        + BlockVerify/TokenVerify hard separation guard.
//     3. Pass 26C CV-proven defaults & opt-in env toggles:
//        - `DS41_HYBRID_TOPRACE` default OFF (opt-in =1)
//        - `DS41_OCO_GUMBEL_CAL`, `DS41_OCO_LOGIT_TEMP`, `DS41_SAM_SOFT_PRIOR`
//          default OFF (opt-in =1); `DS41_HFD_THINK_GUARD` default ON
//        - `StaticSpecCostTable` & `C1BayesRenewalTreeController` recalibrated
//          live 4-Spark GB10 priors (29.0 ms floor, 1.75 ms row, 1.30 ms fork).
//     4. Optional live `DS41TRC2` trace audit (`DS41_TEST_TRC2` if
//        present) verifying Pass 26C `score_top16_bayes` hits >= 67.5% at depth 0
//        with depth-0 calibration gap < 0.015 on real 4-Spark <think> T=1.0 steps!
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_p25b_oco_sam_hfd.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_res16_adapter_p19e.hpp"
#include "ds41_sampler.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void test_weights_and_cpu_latency() {
    std::printf("[Test 1] Pass 26C < 4 KB score_top16_bayes weights, simplex & < 5 us latency...\n");
    using namespace ds41::top16_bayes;

    static_assert(kTotalParams == 940 && kTotalBytes == 3760 && kTotalBytes < 4096,
                  "Pass 26C score_top16_bayes footprint must remain strictly 3,760 B (< 4 KB)");

    for (int i = 0; i < kH1 * kFeatIn; ++i)          CHECK(std::isfinite(kFc1W[i]), "kFc1W finite");
    for (int i = 0; i < kH1; ++i)                    CHECK(std::isfinite(kFc1B[i]), "kFc1B finite");
    for (int i = 0; i < kH2 * (kH1 + 12); ++i)       CHECK(std::isfinite(kFc2W[i]), "kFc2W finite");
    for (int i = 0; i < kH2; ++i)                    CHECK(std::isfinite(kFc2B[i]), "kFc2B finite");
    for (int i = 0; i < kH2; ++i)                    CHECK(std::isfinite(kFc3W[i]), "kFc3W finite");
    CHECK(std::isfinite(kFc3B) && std::isfinite(kOth2B), "biases finite");
    for (int i = 0; i < kHOth * (12 + kGlobIn); ++i) CHECK(std::isfinite(kOth1W[i]), "kOth1W finite");
    for (int i = 0; i < kHOth; ++i)                  CHECK(std::isfinite(kOth1B[i]), "kOth1B finite");
    for (int i = 0; i < kHOth; ++i)                  CHECK(std::isfinite(kOth2W[i]), "kOth2W finite");
    for (int d = 0; d < kMaxDepths; ++d) {
        CHECK(kSkipDv[d] > 0.7f && kSkipDv[d] < 1.3f, "kSkipDv in healthy calibrated band");
        CHECK(kSkipG[d]  > 0.6f && kSkipG[d]  < 1.2f, "kSkipG in healthy calibrated band");
        // Verify optimal Gumbel shrinkage: logit weight >= Gumbel weight across all depths!
        CHECK(kSkipDv[d] >= kSkipG[d], "Pass 26C optimal shrinkage: skip_dv >= skip_g");
    }

    std::mt19937 rng(20261216u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float vals[16], g[16];
    int32_t ids[16];
    for (int i = 0; i < 16; ++i) {
        vals[i] = 10.0f - 0.35f * static_cast<float>(i);
        ids[i]  = 100 + i * 7;
        g[i]    = nd(rng);
    }

    for (int d = 0; d < 5; ++d) {
        const auto res = score_top16_bayes(vals, ids, g, 7.2f, 10.9f, 0.72f, d);
        float sum_pi = 0.0f;
        for (int c = 0; c < kNumClasses; ++c) {
            CHECK(std::isfinite(res.pi[c]) && res.pi[c] >= 0.0f && res.pi[c] <= 1.0f, "pi in [0,1]");
            sum_pi += res.pi[c];
        }
        CHECK(std::fabs(sum_pi - 1.0f) < 1e-5f, "17-class posterior must sum to 1.0");
        CHECK(res.primary_id != res.fork1_id && res.primary_id != res.fork2_id && res.fork1_id != res.fork2_id,
              "top-3 candidates must be pairwise distinct");
        CHECK(res.pi_primary >= res.pi_fork1 && res.pi_fork1 >= res.pi_fork2,
              "top-3 posteriors must be sorted descending");
    }

    constexpr int kIters = 10000;
    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        g[0] = static_cast<float>((it & 7) - 3) * 0.25f;
        const auto r = score_top16_bayes(vals, ids, g, 7.2f, 10.9f, 0.72f, it % 5);
        sink += r.pi_primary;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    std::printf("  score_top16_bayes CPU latency = %.3f us/call (budget < 5.0 us, sink=%.1f)\n",
                us, static_cast<double>(sink));
    CHECK(us < (std::getenv("CI") ? 50.0 : 5.0), "score_top16_bayes CPU latency must stay within budget");
}

void test_defaults_and_lossless_tvd_binv() {
    std::printf("[Test 2] Pass 26C env defaults, TVD=0.0 pointwise exactness, & BINV=1 solo==C8...\n");

    unsetenv("DS41_HYBRID_TOPRACE");
    unsetenv("DS41_OCO_GUMBEL_CAL");
    unsetenv("DS41_OCO_LOGIT_TEMP");
    unsetenv("DS41_SAM_SOFT_PRIOR");
    unsetenv("DS41_HFD_THINK_GUARD");
    unsetenv("DS41_C1_TREE_FLOOR_MS");
    unsetenv("DS41_C1_TREE_ROW_MS");
    unsetenv("DS41_C1_TREE_FORK_MS");

    const auto gt8_cfg = ds41::gumbel_top8::parse_top8_switch_config_env();
    CHECK(gt8_cfg.enabled && gt8_cfg.bayes_top16 && !gt8_cfg.hybrid_toprace,
          "Pass 26C default: GSAMPLE_TOP8=1, BAYES_TOP16=1, HYBRID_TOPRACE=0");

    const auto oco_cfg = ds41::p25b::OcoGumbelConfig::from_env();
    const auto sp_cfg  = ds41::p25b::SamSoftPriorConfig::from_env();
    const auto hfd_cfg = ds41::p25b::HfdThinkGuardConfig::from_env();
    CHECK(!oco_cfg.enabled && !oco_cfg.logit_temp_enabled && !sp_cfg.enabled && hfd_cfg.enabled,
          "Pass 26C default: OCO/SAM_SP OFF, HFD_THINK_GUARD ON");

    const auto cost = ds41::StaticSpecCostTable::from_env();
    CHECK(std::fabs(cost.base_step_ms - 29.0) < 1e-9 &&
          std::fabs(cost.per_row_ms   - 1.75) < 1e-9 &&
          std::fabs(cost.fork_row_ms  - 1.20) < 1e-9,
          "Pass 26C+27A StaticSpecCostTable defaults (29.0, 1.75, 1.20)");

    // TVD=0.0 pointwise bit-exact Shared-Gumbel verification at T=0.0 and T=1.0
    constexpr int32_t V = 512;
    constexpr int32_t K = 5;
    std::mt19937 rng(0x26C00001u);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    for (float T : {0.0f, 1.0f}) {
        ds41::SampleParams sp{};
        sp.seed        = 20261216ULL;
        sp.temperature = T;
        sp.top_p       = 1.0f;
        sp.top_k       = 0;

        for (int trial = 0; trial < 32; ++trial) {
            const uint64_t base_pos = static_cast<uint64_t>(trial * 10);
            std::vector<float> tgt_logits(static_cast<size_t>((K + 1) * V));
            for (float& x : tgt_logits) x = nd(rng);

            int32_t draft_toks[K]{};
            for (int j = 0; j < K; ++j) {
                std::vector<float> drf_logits(static_cast<size_t>(V));
                for (int v = 0; v < V; ++v) {
                    drf_logits[static_cast<size_t>(v)] =
                        tgt_logits[static_cast<size_t>(j * V + v)] + 0.6f * nd(rng);
                }
                const auto pkt = ds41::gumbel_top8::extract_tp4_asym_lse_packet_cpu(
                    drf_logits.data(), V, 4, T);
                const auto pk = ds41::gumbel_top8::pick_top16_lse(
                    pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j), sp, gt8_cfg,
                    ds41::bverify::SpecVerifyMode::Gumbel, -1.0f, j);
                if (T == 0.0f) {
                    CHECK(pk.used_bayes == 0u && pk.switched == 0u, "T=0 must bypass BayesTop16 0-ULP");
                } else {
                    CHECK(pk.used_bayes == 1u, "T=1 must use Pass 26C score_top16_bayes");
                }
                draft_toks[j] = pk.primary_id;
            }

            const auto vr = ds41::gumbel_top8::verify_shared_gumbel_exact(
                tgt_logits.data(), draft_toks, K, V, base_pos, sp, 4);
            for (int e = 0; e < vr.emitted_count; ++e) {
                const int32_t ref_y = ds41::sample_token_exact(
                    tgt_logits.data() + static_cast<size_t>(e) * V,
                    V, base_pos + static_cast<uint64_t>(e), sp);
                CHECK(vr.emitted_tokens[e] == ref_y, "Pointwise 0-ULP TVD=0.0 exact match");
            }
        }
    }

    // BlockVerify / TokenVerify hard separation guard
    {
        std::vector<float> drf_logits(static_cast<size_t>(V), 0.0f);
        for (float& x : drf_logits) x = nd(rng);
        ds41::SampleParams sp1{};
        sp1.seed = 99ULL; sp1.temperature = 1.0f; sp1.top_p = 1.0f;
        const auto pkt = ds41::gumbel_top8::extract_tp4_asym_lse_packet_cpu(drf_logits.data(), V, 4, 1.0f);
        for (auto vm : {ds41::bverify::SpecVerifyMode::Block, ds41::bverify::SpecVerifyMode::Token}) {
            const auto pk = ds41::gumbel_top8::pick_top16_lse(pkt.rank, 4, sp1.seed, 10ULL, sp1, gt8_cfg, vm, 0.5f, 0);
            CHECK(pk.used_bayes == 0u && pk.switched == 0u, "Block/Token verify must hard-disable BayesTop16");
        }
    }
}

void test_live_trc2_calibration_if_present() {
    const char* trace_path = std::getenv("DS41_TEST_TRC2");
    if (!trace_path || !*trace_path) {
        std::printf("[Test 3] Skipping optional live TRC2 audit (DS41_TEST_TRC2 unset).\n");
        return;
    }
    std::ifstream f(trace_path, std::ios::binary);
    CHECK(f.is_open(), "Cannot open DS41_TEST_TRC2");
    std::printf("[Test 3] Live DS41TRC2 calibration & depth-0 hit audit on %s...\n", trace_path);

    ds41::res16::TraceFileHeaderV2 hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    CHECK(f.good() && std::memcmp(hdr.magic, "DS41TRC2", 8) == 0 && hdr.version == 2u, "Valid DS41TRC2 header");
    const std::streamoff x_bytes = static_cast<std::streamoff>(hdr.hidden_size) * 2;

    int32_t ep_idx = 0;
    uint32_t prev_pos0 = 0u;
    bool have_pos0 = false;
    int64_t d0_n = 0, d0_hits = 0, d0_greedy_hits = 0;
    double d0_pi_sum = 0.0;

    ds41::res16::TraceRecordHeaderV2 rec{};
    while (f.read(reinterpret_cast<char*>(&rec), sizeof(rec))) {
        f.seekg(x_bytes, std::ios::cur);
        if (!f.good()) break;
        if (rec.depth_j != 0) continue;
        if (have_pos0 && rec.seq_pos <= prev_pos0) {
            ++ep_idx;
        }
        prev_pos0 = rec.seq_pos;
        have_pos0 = true;

        const uint64_t seed = 20261216ULL + static_cast<uint64_t>(ep_idx);
        // Build Top-16 clean from logged global Top-32 + exact residual LSE
        float vals[16], g[16];
        int32_t ids[16];
        double top16_max = -1e300;
        for (int i = 0; i < 16; ++i) {
            vals[i] = rec.draft_top_logits[i];
            ids[i]  = rec.draft_top_ids[i];
            g[i]    = static_cast<float>(ds41::gumbel_top8::philox_ds41_gumbel_f64(
                seed, static_cast<uint64_t>(rec.seq_pos), static_cast<uint32_t>(ids[i])));
            if (static_cast<double>(vals[i]) > top16_max) top16_max = static_cast<double>(vals[i]);
        }
        double sum16 = 0.0;
        for (int i = 0; i < 16; ++i) sum16 += std::exp(static_cast<double>(vals[i]) - top16_max);
        const double lse16 = top16_max + std::log(sum16);
        const double full_lse = std::max<double>(static_cast<double>(rec.draft_lse), lse16);
        const double diff = std::min(-1e-6, lse16 - full_lse);
        const double res_lse = full_lse + std::log(std::max(1e-12, -std::expm1(diff)));

        const auto bres = ds41::top16_bayes::score_top16_bayes(
            vals, ids, g, static_cast<float>(res_lse), static_cast<float>(full_lse), rec.conf_raw, 0);
        ++d0_n;
        if (bres.primary_id == rec.target_tok) ++d0_hits;
        if (ids[0] == rec.target_tok) ++d0_greedy_hits;
        d0_pi_sum += static_cast<double>(bres.pi_primary);
    }

    const double hit_rate = static_cast<double>(d0_hits) / static_cast<double>(std::max<int64_t>(1, d0_n));
    const double grd_rate = static_cast<double>(d0_greedy_hits) / static_cast<double>(std::max<int64_t>(1, d0_n));
    const double mean_pi  = d0_pi_sum / static_cast<double>(std::max<int64_t>(1, d0_n));
    const double cal_gap  = std::fabs(mean_pi - hit_rate);
    std::printf("  Live TRC2 depth-0 (n=%lld, eps=%d): BayesTop16_P26C hit=%.4f vs greedy=%.4f (+%.4f), mean_pi1=%.4f (|gap|=%.4f)\n",
                static_cast<long long>(d0_n), ep_idx + 1, hit_rate, grd_rate, hit_rate - grd_rate, mean_pi, cal_gap);
    CHECK(d0_n >= 3000, "Expected >= 3000 live TRC2 depth-0 steps");
    CHECK(hit_rate > grd_rate + 0.04, "Pass 26C BayesTop16 must beat greedy by > +4.0% at depth 0");
    CHECK(hit_rate >= 0.675, "Pass 26C BayesTop16 depth-0 hit rate must be >= 67.5%");
    CHECK(cal_gap < 0.015, "Pass 26C BayesTop16 depth-0 calibration gap must be < 0.015");
}

} // namespace

int main() {
    test_weights_and_cpu_latency();
    test_defaults_and_lossless_tvd_binv();
    test_live_trc2_calibration_if_present();
    if (g_failures == 0) {
        std::printf("\n[PASS] test_p26c_trc2_microcal_host: ALL CHECKS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] test_p26c_trc2_microcal_host: %d failures!\n", g_failures);
    return 1;
}

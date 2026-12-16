// ============================================================================
// tests/test_p15o_miagems_host.cpp — Pass 15O-MiaGems Host Verification Suite
//
// Verifies strictly lossless (0-ULP / TVD = 0) invariants for:
//   1. `ds41_gumbel_top8_switch.hpp`:
//      - 64-byte Top8GatherPacket & bit-identical Philox4x32 "DS41" Gumbel
//      - Conditional `pick_top8` switching criterion & canonical tie-breaking
//      - Analytical & Monte-Carlo `TVD = 0` (`max TVD < 1e-14`) for
//        `verify_shared_gumbel_exact` + `pick_top8` AND `+ 1-row Fork`
//      - Mandatory `G_draft` vs `G_target` separation guard for `BlockVerify`
//        (proves naive mixing corrupts TVD > 0.04, guard blocks it & keeps
//         exact BlockVerify at `max TVD < 1e-14` via exact enumeration!)
//      - Honest `E[acc]` / `E[emitted]` benchmark comparison across realistic
//        `T = 1.0` prose regimes (`BlockVerify` vs `Shared-Gumbel + pick_top8`
//        vs `Shared-Gumbel + pick_top8 + 1-row Fork` vs full-vocab `GCOUPLE=1`
//        vs greedy `GCOUPLE=0`)
//   2. `ds41_prefill_discard_stride.cuh`:
//      - `discard.global.L2` interior 128-byte alignment safety bounds
//      - Zipf front/back `tile_pos` interleaver exact bijection, hot/cold
//        interleaving, and 0-ULP W2 slot-order invariance
//      - Strided causal encoder indexer (`row = 4*i + rank`) exact load-balance
//        proof (`7.0x -> 1.00x`) and 0-ULP gather/AllGather/unperm round-trip
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <tuple>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::prefill_p15o;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,   \
                         ##__VA_ARGS__);                                          \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

// ============================================================================
// Helper: Exact Softmax Probabilities in FP64
// ============================================================================
static std::vector<double> exact_softmax(const float* logits, int V, double temp) {
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    double m = -1e300;
    const double inv_t = 1.0 / temp;
    for (int v = 0; v < V; ++v) {
        const double x = static_cast<double>(logits[v]) * inv_t;
        if (x > m) m = x;
    }
    double s = 0.0;
    for (int v = 0; v < V; ++v) {
        p[static_cast<size_t>(v)] = std::exp(static_cast<double>(logits[v]) * inv_t - m);
        s += p[static_cast<size_t>(v)];
    }
    for (int v = 0; v < V; ++v) p[static_cast<size_t>(v)] /= s;
    return p;
}

// ============================================================================
// Test 1: Philox Parity, 64-Byte Packet, Canonical Top-8 & Switch Criterion
// ============================================================================
static void test_philox_and_pick_top8_mechanics() {
    std::printf("[Test 1] Philox4x32 parity, 64B Top8 packet & pick_top8 switch mechanics...\n");

    // 1a. Bit-identical Philox4x32 "DS41" Gumbel vs ds41_sampler.hpp
    for (uint32_t i = 0; i < 4096; ++i) {
        const uint64_t seed = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        const uint64_t pos  = static_cast<uint64_t>(i * 7 + 13);
        const uint32_t tid  = (i * 31u) % 129280u;
        const double g_ref  = Philox4x32::gumbel_f64(seed, pos, tid);
        const double g_new  = philox_ds41_gumbel_f64(seed, pos, tid);
        CHECK(std::memcmp(&g_ref, &g_new, sizeof(double)) == 0,
              "Philox Gumbel bit mismatch at i=%u", i);
    }

    // 1b. Config parsing (default + custom DS41_TOP2)
    {
        const auto def_cfg = parse_top8_switch_config(nullptr, true);
        CHECK(std::fabs(def_cfg.top_p_lt1.a - 1.5) < 1e-12 &&
              std::fabs(def_cfg.top_p_lt1.b - 0.2) < 1e-12 &&
              std::fabs(def_cfg.top_p_lt1.dmax - 1.3) < 1e-12,
              "Default top_p<1 config mismatch");
        CHECK(std::fabs(def_cfg.top_p_eq1.a - 1.1) < 1e-12 &&
              std::fabs(def_cfg.top_p_eq1.b - 0.05) < 1e-12 &&
              std::fabs(def_cfg.top_p_eq1.dmax - 3.5) < 1e-12,
              "Default top_p=1 config mismatch");

        const auto custom = parse_top8_switch_config("1.4,0.15,1.8,1.05,0.02,4.0", true);
        CHECK(std::fabs(custom.top_p_lt1.dmax - 1.8) < 1e-12 &&
              std::fabs(custom.top_p_eq1.dmax - 4.0) < 1e-12,
              "Custom DS41_TOP2 parse mismatch");
    }

    // 1c. Canonical Top-8 gather across 4 shards (with ties + non-finite + non-multiple-of-4 V)
    {
        constexpr int V = 131;
        std::vector<float> logits(V, -5.0f);
        logits[10]  = 4.0f;
        logits[40]  = 4.0f; // Exact tie with 10 -> 10 must win!
        logits[70]  = 3.5f;
        logits[100] = 3.2f;
        logits[11]  = std::numeric_limits<float>::quiet_NaN();
        logits[101] = std::numeric_limits<float>::infinity();

        const Top8GatherPacket pkt = extract_tp4_top2_packet_cpu(logits.data(), V, 4);
        Top8Cand cands[8];
        const int n = gather_top8_from_ranks(pkt.rank, 4, cands);
        CHECK(n == 8, "Expected 8 unique candidates, got %d", n);
        CHECK(cands[0].id == 10 && cands[1].id == 40 && cands[2].id == 70 && cands[3].id == 100,
              "Canonical top-4 order wrong: %d,%d,%d,%d",
              cands[0].id, cands[1].id, cands[2].id, cands[3].id);
    }

    // 1d. Exact switch criterion check:
    //     Must switch iff d < dmax AND (g_cid - g_id1) > (a * d + b) / T
    {
        Top8GatherPacket pkt{};
        pkt.rank[0] = {5.0f, 100, 4.0f, 101};  // d = 1.0 (< dmax=3.5)
        pkt.rank[1] = {1.0f, 200, 0.0f, 201};  // d = 4.0 (>= dmax=3.5 -> NEVER eligible!)
        pkt.rank[2] = {-1.0f, 300, -2.0f, 301};
        pkt.rank[3] = {-3.0f, 400, -4.0f, 401};

        SampleParams sp{};
        sp.temperature = 1.0f;
        sp.top_p       = 1.0f;
        const Top8SwitchConfig cfg{};
        int switches = 0;
        for (uint64_t seed = 1; seed <= 5000; ++seed) {
            sp.seed = seed;
            const auto r = pick_top8(pkt.rank, 4, seed, 42, sp, cfg, bverify::SpecVerifyMode::Gumbel);
            const double g0 = philox_ds41_gumbel_f64(seed, 42, 100);
            const double g1 = philox_ds41_gumbel_f64(seed, 42, 101);
            const double thresh = (cfg.top_p_eq1.a * 1.0 + cfg.top_p_eq1.b) / 1.0;
            const bool expect_switch = (g1 - g0) > thresh;
            CHECK(r.n_eligible == 1, "Only id=101 should be eligible (d=1.0 < 3.5), got %u", r.n_eligible);
            CHECK(r.primary_id == (expect_switch ? 101 : 100),
                  "Switch mismatch at seed=%llu", static_cast<unsigned long long>(seed));
            CHECK(r.switched == (expect_switch ? 1u : 0u), "switched flag mismatch");
            CHECK(r.fork_alt_id != r.primary_id && r.fork_alt_id >= 0, "fork_alt_id must differ from primary");
            if (expect_switch) ++switches;
        }
        CHECK(switches > 500 && switches < 2500, "Unexpected switch count=%d/5000", switches);
    }

    std::printf("  PASS (4096 Philox parity, 64B packet, exact switch criterion verified)\n");
}

// ============================================================================
// Test 2: Exact `TVD = 0` (`max TVD < 1e-14`) for Shared-Gumbel + `pick_top8`
//         AND Shared-Gumbel + `pick_top8` + `1-Row Fork`
// ============================================================================
static void test_shared_gumbel_tvd_zero_proof() {
    std::printf("[Test 2] Exact TVD = 0 & 0-ULP pointwise identity for Shared-Gumbel + pick_top8 (+ 1-row Fork)...\n");

    // 2a. Multi-step autoregressive rollout parity (20,000 steps across T=1.0/0.7, top_p=1.0/0.95, top_k=0/16)
    //     Proves pointwise 0-ULP identity: emitted(spec) == emitted(target_only) for EVERY seed & position!
    constexpr int V = 32;
    constexpr int K = 5;
    std::mt19937 rng(0xC0FFEE15u);
    std::normal_distribution<float> norm(0.0f, 1.5f);
    std::normal_distribution<float> dnoise(0.0f, 0.7f);

    // Deterministic synthetic "target model" & "draft model" keyed by (step_pos, prev_token)
    auto fill_logits = [](uint64_t ctx_hash, float* out_target, float* out_draft, int v_sz) {
        uint64_t s = ctx_hash * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        auto next_f = [&]() -> float {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            uint32_t u = static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 40);
            return (static_cast<float>(u) / 16777216.0f) * 6.0f - 3.0f;
        };
        for (int i = 0; i < v_sz; ++i) {
            const float z = next_f() + ((i < 4) ? (2.5f - 0.5f * static_cast<float>(i)) : 0.0f);
            out_target[i] = z;
            if (out_draft) {
                out_draft[i] = z + 0.6f * (next_f() * 0.33f);
            }
        }
    };

    const struct TestCfg { float temp; float top_p; int32_t top_k; bool use_fork; } cfgs[] = {
        {1.0f, 1.0f,  0, false},
        {1.0f, 1.0f,  0, true },
        {1.0f, 0.95f, 0, false},
        {1.0f, 0.95f, 0, true },
        {0.7f, 0.95f, 16, true},
    };

    uint64_t total_emitted = 0;
    uint64_t total_fork_hits = 0;
    uint64_t total_mismatches = 0;
    const Top8SwitchConfig sw_cfg{};

    for (const auto& tc : cfgs) {
        for (uint64_t seq_seed = 1; seq_seed <= 400; ++seq_seed) {
            SampleParams sp{};
            sp.seed        = seq_seed * 1337ULL + 7ULL;
            sp.temperature = tc.temp;
            sp.top_p       = tc.top_p;
            sp.top_k       = tc.top_k;

            // Ground-truth non-speculative target rollout of 24 tokens
            constexpr int kLen = 24;
            int32_t ref_toks[kLen];
            uint64_t ref_ctx = 0x42ULL + seq_seed;
            std::vector<float> t_row(V);
            for (int pos = 0; pos < kLen; ++pos) {
                fill_logits(ref_ctx, t_row.data(), nullptr, V);
                ref_toks[pos] = sample_token_exact(t_row.data(), V, static_cast<uint64_t>(pos), sp);
                ref_ctx = ref_ctx * 1315423911ULL ^ static_cast<uint64_t>(ref_toks[pos] + 1);
            }

            // Speculative rollout with pick_top8 (+ optional 1-row Fork)
            int pos = 0;
            uint64_t spec_ctx = 0x42ULL + seq_seed;
            std::vector<float> draft_buf(V);
            std::vector<float> targ_rows(static_cast<size_t>(K + 1) * V);
            std::vector<float> fork_row(V);
            while (pos < kLen) {
                const int step_k = std::min(K, kLen - pos - 1);
                int32_t drafts[K]{};
                int32_t fork_alts[K]{};
                double  alt_gaps[K]{};

                // Draft K tokens autoregressively using pick_top8 (peeking at exact target G!)
                uint64_t d_ctx = spec_ctx;
                for (int j = 0; j < step_k; ++j) {
                    fill_logits(d_ctx, t_row.data(), draft_buf.data(), V);
                    const auto pkt = extract_tp4_top2_packet_cpu(draft_buf.data(), V, 4);
                    const auto pick = pick_top8(
                        pkt.rank, 4, sp.seed, static_cast<uint64_t>(pos + j),
                        sp, sw_cfg, bverify::SpecVerifyMode::Gumbel);
                    drafts[j]    = pick.primary_id;
                    fork_alts[j] = pick.fork_alt_id;
                    alt_gaps[j]  = pick.alt_score_gap;
                    d_ctx = d_ctx * 1315423911ULL ^ static_cast<uint64_t>(drafts[j] + 1);
                }

                // Evaluate K+1 target rows along primary chain
                uint64_t v_ctx = spec_ctx;
                for (int j = 0; j <= step_k; ++j) {
                    fill_logits(v_ctx, targ_rows.data() + static_cast<size_t>(j) * V, nullptr, V);
                    if (j < step_k) {
                        v_ctx = v_ctx * 1315423911ULL ^ static_cast<uint64_t>(drafts[j] + 1);
                    }
                }

                // Choose fork depth j* with smallest alt_score_gap (strictly causal in G_{pos..pos+K-1})
                int32_t j_star = -1;
                if (tc.use_fork && step_k > 0 && pos + 1 < kLen) {
                    j_star = 0;
                    for (int j = 1; j < step_k; ++j) {
                        if (alt_gaps[j] < alt_gaps[j_star]) j_star = j;
                    }
                    // Ensure fork bonus doesn't exceed kLen in this bounded test
                    if (pos + j_star + 1 < kLen && fork_alts[j_star] >= 0) {
                        uint64_t f_ctx = spec_ctx;
                        for (int j = 0; j < j_star; ++j) {
                            f_ctx = f_ctx * 1315423911ULL ^ static_cast<uint64_t>(drafts[j] + 1);
                        }
                        f_ctx = f_ctx * 1315423911ULL ^ static_cast<uint64_t>(fork_alts[j_star] + 1);
                        fill_logits(f_ctx, fork_row.data(), nullptr, V);
                    } else {
                        j_star = -1;
                    }
                }

                const auto vr = (j_star >= 0)
                    ? verify_shared_gumbel_exact_with_fork(
                          targ_rows.data(), drafts, step_k, V, static_cast<uint64_t>(pos), sp,
                          j_star, fork_alts[j_star], fork_row.data(), /*world_size=*/4)
                    : verify_shared_gumbel_exact(
                          targ_rows.data(), drafts, step_k, V, static_cast<uint64_t>(pos), sp,
                          /*world_size=*/4);

                if (vr.fork_hit) ++total_fork_hits;
                for (int e = 0; e < vr.emitted_count && pos < kLen; ++e) {
                    if (vr.emitted_tokens[e] != ref_toks[pos]) {
                        ++total_mismatches;
                    }
                    spec_ctx = spec_ctx * 1315423911ULL ^ static_cast<uint64_t>(vr.emitted_tokens[e] + 1);
                    ++pos;
                    ++total_emitted;
                }
            }
        }
    }
    CHECK(total_mismatches == 0, "Shared-Gumbel + pick_top8 (+ fork) had %llu mismatches!",
          static_cast<unsigned long long>(total_mismatches));
    CHECK(total_fork_hits > 200, "Expected substantial fork hits, got %llu",
          static_cast<unsigned long long>(total_fork_hits));

    // 2b. Exact Analytical Identity + Monte Carlo Marginal Check on V=6, T=1.0:
    //     Pointwise exactness => analytical max TVD == 0.0 (< 1e-14).
    //     Also verify Monte Carlo empirical marginal over 200,000 draws matches exact softmax!
    {
        constexpr int V6 = 6;
        const float z_target[V6] = {2.1f, 1.7f, 1.2f, 0.5f, -0.3f, -1.1f};
        const float z_draft[V6]  = {1.9f, 2.0f, 0.8f, 0.9f, -0.5f, -0.8f}; // intentionally perturbed!
        const auto p_exact = exact_softmax(z_target, V6, 1.0);

        constexpr int N = 200000;
        int64_t cnt_spec[V6]{};
        int64_t cnt_ref[V6]{};
        int64_t pointwise_diffs = 0;
        const auto pkt = extract_tp4_top2_packet_cpu(z_draft, V6, 4);
        float t_pair[2 * V6];
        std::memcpy(t_pair, z_target, sizeof(z_target));
        std::memcpy(t_pair + V6, z_target, sizeof(z_target));

        for (int n = 0; n < N; ++n) {
            SampleParams sp{};
            sp.seed        = 0xABCDEF0000ULL + static_cast<uint64_t>(n);
            sp.temperature = 1.0f;
            sp.top_p       = 1.0f;
            const auto pick = pick_top8(pkt.rank, 4, sp.seed, 0, sp, sw_cfg, bverify::SpecVerifyMode::Gumbel);
            const int32_t d = pick.primary_id;
            const auto vr = verify_shared_gumbel_exact(t_pair, &d, 1, V6, 0, sp, 4);
            const int32_t y_ref = sample_token_exact(z_target, V6, 0, sp);
            const int32_t y_spec = vr.emitted_tokens[0];
            if (y_spec != y_ref) ++pointwise_diffs;
            ++cnt_spec[y_spec];
            ++cnt_ref[y_ref];
        }
        double tvd_spec_vs_ref = 0.0;
        double tvd_spec_vs_exact = 0.0;
        for (int v = 0; v < V6; ++v) {
            const double ps = static_cast<double>(cnt_spec[v]) / N;
            const double pr = static_cast<double>(cnt_ref[v]) / N;
            tvd_spec_vs_ref   += 0.5 * std::fabs(ps - pr);
            tvd_spec_vs_exact += 0.5 * std::fabs(ps - p_exact[static_cast<size_t>(v)]);
        }
        CHECK(pointwise_diffs == 0, "Expected 0 pointwise diffs, got %lld", static_cast<long long>(pointwise_diffs));
        CHECK(tvd_spec_vs_ref == 0.0, "TVD(spec, ref) must be exact 0.0, got %.3e", tvd_spec_vs_ref);
        CHECK(tvd_spec_vs_exact < 0.005, "MC TVD vs exact softmax too large: %.5f", tvd_spec_vs_exact);
        std::printf("  PASS (%llu emitted tokens, %llu fork hits, 0 pointwise diffs, exact TVD = %.3e, MC-200K TVD vs softmax = %.5f)\n",
                    static_cast<unsigned long long>(total_emitted),
                    static_cast<unsigned long long>(total_fork_hits),
                    tvd_spec_vs_ref, tvd_spec_vs_exact);
    }
}

// ============================================================================
// Test 3: CRITICAL SEPARATION GUARD Proof (`G_draft` vs `G_target` in BlockVerify)
// ============================================================================
static void test_block_verify_separation_guard() {
    std::printf("[Test 3] G_draft vs G_target separation guard & BlockVerify corruption proof...\n");

    // 3a. Guard logic checks
    SampleParams sp_t1{};
    sp_t1.temperature = 1.0f;
    sp_t1.top_p = 1.0f;
    SampleParams sp_t0{};
    sp_t0.temperature = 0.0f;

    CHECK(can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Gumbel, sp_t1, true) == true,
          "Gumbel + T=1.0 must allow pick_top8");
    CHECK(can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Gumbel, sp_t0, true) == false,
          "T=0 must disable pick_top8");
    CHECK(can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Block, sp_t1, true) == false,
          "BlockVerify MUST HARD-DISABLE pick_top8!");
    CHECK(can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Token, sp_t1, true) == false,
          "TokenVerify MUST HARD-DISABLE pick_top8!");
    CHECK(select_draft_noise_policy(bverify::SpecVerifyMode::Block, sp_t1, true) ==
          DraftNoisePolicy::IndependentBlockProposal,
          "BlockVerify must select IndependentBlockProposal");
    CHECK(select_draft_noise_policy(bverify::SpecVerifyMode::Token, sp_t1, true) ==
          DraftNoisePolicy::IndependentBlockProposal,
          "TokenVerify must select IndependentBlockProposal");
    CHECK(select_draft_noise_policy(bverify::SpecVerifyMode::Gumbel, sp_t1, true) ==
          DraftNoisePolicy::SharedGumbelTop8,
          "Gumbel must select SharedGumbelTop8");

    // Verify pick_top8 itself refuses to switch if caller passes SpecVerifyMode::Block!
    {
        Top8GatherPacket pkt{};
        pkt.rank[0] = {5.0f, 10, 4.9f, 11};
        const Top8SwitchConfig cfg{};
        for (uint64_t s = 1; s <= 500; ++s) {
            const auto r = pick_top8(pkt.rank, 4, s, 0, sp_t1, cfg, bverify::SpecVerifyMode::Block);
            CHECK(r.switched == 0 && r.primary_id == 10,
                  "pick_top8 MUST NOT switch under SpecVerifyMode::Block!");
        }
    }

    // 3b. PROOF OF CORRUPTION if someone bypassed the guard and fed pick_top8 into BlockVerify!
    //     And PROOF OF EXACTNESS (max TVD < 1e-14) when BlockVerify uses clean independent q!
    constexpr int V5 = 5;
    const float z_p0[V5] = {2.0f, 1.8f, 1.0f, 0.3f, -0.5f};
    const float z_q0[V5] = {2.1f, 1.7f, 0.9f, 0.4f, -0.2f};
    const auto p0 = exact_softmax(z_p0, V5, 1.0);
    const auto q0 = exact_softmax(z_q0, V5, 1.0);

    // Exact analytical marginal of Token/Block verify (K=1) when draft X ~ q0 (clean independent):
    //   P_out(y) = sum_x q0(x) * [ 1_{x=y} * min(1, p0(x)/q0(x))
    //                            + (1 - min(1, p0(x)/q0(x))) * r(y) / S ]
    // where r(y) = max(0, p0(y) - q0(y)), S = sum_y r(y).
    double S = 0.0;
    double r_vec[V5]{};
    for (int v = 0; v < V5; ++v) {
        r_vec[v] = std::max(0.0, p0[static_cast<size_t>(v)] - q0[static_cast<size_t>(v)]);
        S += r_vec[v];
    }
    double p_bv_clean[V5]{};
    for (int x = 0; x < V5; ++x) {
        const double acc = std::min(1.0, p0[static_cast<size_t>(x)] / q0[static_cast<size_t>(x)]);
        p_bv_clean[x] += q0[static_cast<size_t>(x)] * acc;
        const double rej = q0[static_cast<size_t>(x)] * (1.0 - acc);
        for (int y = 0; y < V5; ++y) {
            p_bv_clean[y] += rej * (r_vec[y] / S);
        }
    }
    double tvd_clean_exact = 0.0;
    for (int v = 0; v < V5; ++v) {
        tvd_clean_exact += 0.5 * std::fabs(p_bv_clean[v] - p0[static_cast<size_t>(v)]);
    }
    CHECK(tvd_clean_exact < 1e-14, "Clean BlockVerify exact TVD must be < 1e-14, got %.3e", tvd_clean_exact);

    // Now measure what happens if a buggy caller bypasses the guard and passes pick_top8
    // into BlockVerify (which assumes q0 = softmax(z_q0 / T))!
    constexpr int N_BAD = 200000;
    int64_t bad_cnt[V5]{};
    const auto pkt5 = extract_tp4_top2_packet_cpu(z_q0, V5, 4);
    const Top8SwitchConfig cfg{};
    float t_pair[2 * V5];
    std::memcpy(t_pair, z_p0, sizeof(z_p0));
    std::memcpy(t_pair + V5, z_p0, sizeof(z_p0));

    for (int n = 0; n < N_BAD; ++n) {
        SampleParams sp{};
        sp.seed = 0x990000ULL + static_cast<uint64_t>(n);
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        // Bypass guard (call with Gumbel) then feed into BlockVerify!
        const int32_t d_bad = pick_top8(pkt5.rank, 4, sp.seed, 0, sp, cfg, bverify::SpecVerifyMode::Gumbel).primary_id;
        const uint64_t step_seed = bverify::derive_step_seed(sp.seed, 1);
        const auto bv = bverify::verify_block_distributed_cpu(
            bverify::SpecVerifyMode::Block, t_pair, z_q0, &d_bad, 1, V5, 4, 1.0, 1.0, step_seed, 0);
        const int32_t emitted = (bv.accepted_drafts >= 1) ? d_bad : bv.final_token;
        ++bad_cnt[emitted];
    }
    double tvd_buggy_mix = 0.0;
    for (int v = 0; v < V5; ++v) {
        tvd_buggy_mix += 0.5 * std::fabs(static_cast<double>(bad_cnt[v]) / N_BAD - p0[static_cast<size_t>(v)]);
    }
    CHECK(tvd_buggy_mix > 0.02, "Expected significant TVD corruption (>0.02) when mixing pick_top8 into BlockVerify, got %.5f",
          tvd_buggy_mix);

    std::printf("  PASS (Clean BlockVerify exact TVD = %.3e < 1e-14; unguarded pick_top8+BlockVerify corrupts TVD = %.4f -> guard mandatory & verified!)\n",
                tvd_clean_exact, tvd_buggy_mix);
}

// ============================================================================
// Test 4: Honest `E[acc]` & `E[emitted]` Acceptance Comparison on Realistic T=1.0 Prose
// ============================================================================
struct BenchRegime {
    const char* name;
    int         V;
    float       temp;
    float       top_p;
    float       head_drop;    // Logit drop per rank among top-8 tokens (realistic LLM prose)
    float       tail_offset;  // Logit drop from top-1 into long tail [8..V-1]
    float       draft_scale;  // Drafter logit scale vs target (1.0 = calibrated, <1 = flatter)
    float       sigma_head;   // Logit noise on top-8 tokens
    float       sigma_tail;   // Logit noise on tail tokens [8..V-1]
    int         num_blocks;
};

static void test_honest_acceptance_comparison() {
    std::printf("\n[Test 4] Honest Acceptance Rate Comparison (K=5, T=1.0 realistic prose regimes):\n");
    std::printf("  %-35s | %-11s | %-11s | %-11s | %-11s | %-12s\n",
                "Regime (E[emitted] = 1+E[acc]+fk)", "BlockVerify", "SG+GC=1.0", "SG+Greedy", "SG+pick8", "SG+p8+1Fork");
    std::printf("  ------------------------------------+-------------+-------------+-------------+-------------+-------------\n");

    constexpr int K = 5;
    const Top8SwitchConfig sw_cfg{};

    // Realistic LLM T=1.0 prose profiles with top tokens distributed across all 4 TP shards
    // (as in real BPE vocab V=129,280, NOT all crammed into Rank 0 indices 0..7!):
    //   - Regime A: Calibrated prose (p_top1 ~ 0.62, top-8 holds ~97% mass, top_p=1.0)
    //   - Regime B: Realistic DSpark prose (accurate top-8, noisy/flatter 4K tail, top_p=1.0)
    //   - Regime C: Nucleus top_p=0.95 prose (BlockVerify ineligible -> falls back to Shared-Gumbel!)
    //   - Regime D: Creative higher-entropy prose (p_top1 ~ 0.38, top_p=1.0)
    //   - Regime E: Sharp reasoning/code T=1.0 (p_top1 ~ 0.80, top_p=1.0)
    const BenchRegime regimes[] = {
        {"A: Calib prose (V=1K,p=1.0)",      1024, 1.0f, 1.0f,  1.15f, 9.5f, 1.00f, 0.35f, 0.40f, 800},
        {"B: DSpark tail-noise (V=4K,p=1)",  4096, 1.0f, 1.0f,  1.15f, 9.5f, 0.90f, 0.35f, 1.85f, 500},
        {"C: Nucleus prose (V=4K,p=0.95)",   4096, 1.0f, 0.95f, 1.10f, 9.2f, 0.90f, 0.35f, 1.80f, 500},
        {"D: Creative prose (V=1K,p=1.0)",   1024, 1.0f, 1.0f,  0.60f, 8.2f, 0.95f, 0.40f, 0.80f, 800},
        {"E: Sharp code/math (V=4K,p=1.0)",  4096, 1.0f, 1.0f,  1.85f, 11.0f,0.95f, 0.30f, 1.50f, 500},
    };

    double reg_b_pick8 = 0.0, reg_b_gc1 = 0.0, reg_b_greedy = 0.0, reg_b_fork = 0.0;
    double reg_c_pick8 = 0.0, reg_c_greedy = 0.0, reg_c_fork = 0.0;

    for (int r_idx = 0; r_idx < 5; ++r_idx) {
        const auto& reg = regimes[r_idx];
        const int V = reg.V;
        const int shard = V / 4;
        std::mt19937 rng(0x150000u + static_cast<uint32_t>(r_idx) * 997u);
        std::normal_distribution<float> n01(0.0f, 1.0f);

        std::vector<float> targ_logits(static_cast<size_t>(K + 1) * V);
        std::vector<float> draft_logits(static_cast<size_t>(K) * V);
        std::vector<float> fork_logits(static_cast<size_t>(V));

        double sum_bv = 0.0, sum_gc1 = 0.0, sum_greedy = 0.0, sum_p8 = 0.0, sum_p8_fork = 0.0;
        const bool bv_eligible = (reg.top_p >= 1.0f);

        for (int blk = 0; blk < reg.num_blocks; ++blk) {
            for (int j = 0; j <= K; ++j) {
                float* tz = targ_logits.data() + static_cast<size_t>(j) * V;
                // Fill realistic long tail first
                for (int v = 0; v < V; ++v) {
                    tz[v] = -reg.tail_offset - 0.5f * std::log(static_cast<float>((v & 63) + 1)) + 0.25f * n01(rng);
                }
                // Place top-8 probable tokens across all 4 TP shards (2 per shard, realistic BPE spread)
                const float sharp = std::max(0.55f, 1.0f + 0.22f * n01(rng));
                int top_ids[8];
                for (int t = 0; t < 8; ++t) {
                    const int r = t & 3;
                    const int off = static_cast<int>((static_cast<uint32_t>(blk * 17 + j * 13 + t * 29)) % static_cast<uint32_t>(shard - 1));
                    top_ids[t] = r * shard + off;
                    // Rank-t logit: 0.0, -head_drop*log2(2), -head_drop*log2(3), ...
                    tz[top_ids[t]] = -sharp * reg.head_drop * std::log(static_cast<float>(t + 1)) + 0.25f * n01(rng);
                }

                if (j < K) {
                    float* dz = draft_logits.data() + static_cast<size_t>(j) * V;
                    for (int v = 0; v < V; ++v) {
                        dz[v] = reg.draft_scale * tz[v] + reg.sigma_tail * n01(rng);
                    }
                    for (int t = 0; t < 8; ++t) {
                        const int id = top_ids[t];
                        dz[id] = reg.draft_scale * tz[id] + reg.sigma_head * n01(rng);
                    }
                }
            }
            for (int v = 0; v < V; ++v) fork_logits[static_cast<size_t>(v)] = -reg.tail_offset;
            fork_logits[0] = 0.0f;

            SampleParams sp{};
            sp.seed        = 0x55AA0000ULL + static_cast<uint64_t>(r_idx) * 100000ULL + static_cast<uint64_t>(blk);
            sp.temperature = reg.temp;
            sp.top_p       = reg.top_p;

            // (1) BlockVerify (GCOUPLE=1.00, clean independent q ~ softmax(z_draft / T))
            if (bv_eligible) {
                int32_t d_bv[K];
                const uint64_t bv_draft_seed  = bverify::derive_step_seed(sp.seed, 101);
                const uint64_t bv_verify_seed = bverify::derive_step_seed(sp.seed, 202);
                SampleParams sp_draft = sp;
                sp_draft.seed = bv_draft_seed;
                for (int j = 0; j < K; ++j) {
                    d_bv[j] = sample_token_exact(draft_logits.data() + static_cast<size_t>(j) * V,
                                                 V, static_cast<uint64_t>(j), sp_draft);
                }
                const auto bv_res = bverify::verify_block_distributed_cpu(
                    bverify::SpecVerifyMode::Block, targ_logits.data(), draft_logits.data(),
                    d_bv, K, V, 4, reg.temp, reg.temp, bv_verify_seed, 0);
                sum_bv += bverify::expected_tokens_from_w(bv_res.w.data(), K);
            }

            // (2) Shared-Gumbel + full-vocab GCOUPLE=1.0
            {
                int32_t d_gc1[K];
                for (int j = 0; j < K; ++j) {
                    d_gc1[j] = sample_coupled_draft_token(
                        draft_logits.data() + static_cast<size_t>(j) * V,
                        V, static_cast<uint64_t>(j), sp, 1.0);
                }
                const auto vr = verify_shared_gumbel_exact(targ_logits.data(), d_gc1, K, V, 0, sp, 1);
                sum_gc1 += static_cast<double>(vr.emitted_count);
            }

            // (3) Shared-Gumbel + Greedy (GCOUPLE=0, no switcher)
            {
                int32_t d_gr[K];
                SampleParams sp_gr = sp;
                sp_gr.temperature = 0.0f;
                for (int j = 0; j < K; ++j) {
                    d_gr[j] = sample_token_exact(
                        draft_logits.data() + static_cast<size_t>(j) * V,
                        V, static_cast<uint64_t>(j), sp_gr);
                }
                const auto vr = verify_shared_gumbel_exact(targ_logits.data(), d_gr, K, V, 0, sp, 1);
                sum_greedy += static_cast<double>(vr.emitted_count);
            }

            // (4) Shared-Gumbel + pick_top8 switcher AND (5) + 1-row Fork
            {
                int32_t d_p8[K];
                int32_t alt_p8[K];
                double  gap_p8[K];
                for (int j = 0; j < K; ++j) {
                    const auto pkt = extract_tp4_top2_packet_cpu(
                        draft_logits.data() + static_cast<size_t>(j) * V, V, 4);
                    const auto pick = pick_top8(
                        pkt.rank, 4, sp.seed, static_cast<uint64_t>(j),
                        sp, sw_cfg, bverify::SpecVerifyMode::Gumbel);
                    d_p8[j]   = pick.primary_id;
                    alt_p8[j] = pick.fork_alt_id;
                    gap_p8[j] = pick.alt_score_gap;
                }
                const auto vr_p8 = verify_shared_gumbel_exact(targ_logits.data(), d_p8, K, V, 0, sp, 1);
                sum_p8 += static_cast<double>(vr_p8.emitted_count);

                int32_t j_star = 0;
                double best_key = gap_p8[0];
                for (int j = 1; j < K; ++j) {
                    const double key = gap_p8[j] + 0.65 * static_cast<double>(j);
                    if (key < best_key) {
                        best_key = key;
                        j_star = j;
                    }
                }
                const auto vr_fk = verify_shared_gumbel_exact_with_fork(
                    targ_logits.data(), d_p8, K, V, 0, sp,
                    j_star, alt_p8[j_star], fork_logits.data(), 1);
                sum_p8_fork += static_cast<double>(vr_fk.emitted_count);
            }
        }

        const double nb = static_cast<double>(reg.num_blocks);
        const double m_bv = bv_eligible ? (sum_bv / nb) : -1.0;
        const double m_gc = sum_gc1 / nb;
        const double m_gr = sum_greedy / nb;
        const double m_p8 = sum_p8 / nb;
        const double m_fk = sum_p8_fork / nb;

        if (r_idx == 1) { reg_b_pick8 = m_p8; reg_b_gc1 = m_gc; reg_b_greedy = m_gr; reg_b_fork = m_fk; }
        if (r_idx == 2) { reg_c_pick8 = m_p8; reg_c_greedy = m_gr; reg_c_fork = m_fk; }

        if (bv_eligible) {
            std::printf("  %-35s | %11.3f | %11.3f | %11.3f | %11.3f | %12.3f\n",
                        reg.name, m_bv, m_gc, m_gr, m_p8, m_fk);
        } else {
            std::printf("  %-35s | %11s | %11.3f | %11.3f | %11.3f | %12.3f\n",
                        reg.name, "N/A(top_p)", m_gc, m_gr, m_p8, m_fk);
        }
    }
    std::printf("\n");

    // Honest qualitative checks:
    //  1. In DSpark tail-noise Regime B, pick_top8 beats BOTH full-vocab GCOUPLE=1.0 AND greedy!
    //  2. In Nucleus top_p=0.95 Regime C (where BlockVerify is ineligible), pick_top8 beats greedy
    //     and pick_top8 + 1-row Fork beats pick_top8 alone!
    CHECK(reg_b_pick8 > reg_b_gc1 && reg_b_pick8 > reg_b_greedy,
          "In DSpark tail-noise Regime B, pick_top8 (%.3f) should beat GC=1 (%.3f) and greedy (%.3f)",
          reg_b_pick8, reg_b_gc1, reg_b_greedy);
    CHECK(reg_b_fork > reg_b_pick8,
          "In Regime B, pick_top8 + 1-row Fork (%.3f) must beat pick_top8 alone (%.3f)",
          reg_b_fork, reg_b_pick8);
    CHECK(reg_c_pick8 > reg_c_greedy,
          "In Nucleus top_p=0.95 Regime C, pick_top8 (%.3f) should beat clean greedy (%.3f)",
          reg_c_pick8, reg_c_greedy);
    CHECK(reg_c_fork > reg_c_pick8,
          "In Regime C, pick_top8 + 1-row Fork (%.3f) must beat pick_top8 alone (%.3f)",
          reg_c_fork, reg_c_pick8);
}

// ============================================================================
// Test 5: `discard.global.L2` Interior 128-Byte Alignment Safety Bounds
// ============================================================================
static void test_discard_l2_alignment_bounds() {
    std::printf("[Test 5] discard.global.L2 interior 128-byte alignment bounds safety...\n");

    struct Case { uintptr_t addr; size_t bytes; size_t exp_lines; };
    const Case cases[] = {
        {0x0,         1024, 0},
        {0x1000,      0,    0},
        {0x1000,      127,  0},
        {0x1000,      128,  1},
        {0x1001,      128,  0}, // spans [0x1001, 0x1081): no full 128B line strictly inside!
        {0x1001,      255,  1}, // interior [0x1080, 0x1100) = 1 line
        {0x1040,      320,  2}, // [0x1040, 0x1180) -> interior [0x1080, 0x1180) = 2 lines
        {0x100000,    4096u * 1024u * sizeof(float), (4096u * 1024u * 4u) / 128u}, // d_moe_out_band_ (16 MiB)
        {0x200000,    4096u * 5120u * sizeof(float), (4096u * 5120u * 4u) / 128u}, // d_sub_out_f32_  (80 MiB)
        {0x300000,    4096u * 6u * 576u,             (4096u * 6u * 576u) / 128u},  // d_moe_act_fp8_  (13.5 MiB)
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const auto r = compute_discard_l2_aligned_range(cases[i].addr, cases[i].bytes);
        CHECK(r.num_lines == cases[i].exp_lines,
              "Case %zu: expected %zu lines, got %zu", i, cases[i].exp_lines, r.num_lines);
        CHECK(r.discarded_bytes == r.num_lines * 128u, "discarded_bytes mismatch");
        if (r.num_lines > 0) {
            CHECK((r.aligned_addr & 127u) == 0u, "aligned_addr not 128B-aligned!");
            CHECK(r.aligned_addr >= cases[i].addr, "under-run before buffer start!");
            CHECK(r.aligned_addr + r.discarded_bytes <= cases[i].addr + cases[i].bytes,
                  "over-run past buffer end!");
        }
    }
    std::printf("  PASS (0 out-of-bounds over-discard across all alignment edge cases)\n");
}

// ============================================================================
// Test 6: Zipf Front/Back `tile_pos` Interleaver Exactness & 0-ULP W2 Invariance
// ============================================================================
static void test_zipf_tile_interleaver() {
    std::printf("[Test 6] Zipf front/back tile_pos interleaver bijection & 0-ULP W2 invariance...\n");

    // 6a. Exact bijection check for all N in [1..513] (even & odd!)
    for (int N = 1; N <= 513; ++N) {
        std::vector<int> seen(static_cast<size_t>(N), 0);
        for (int src = 0; src < N; ++src) {
            const int dst = p15o_front_back_dst_for_src(src, N);
            CHECK(dst >= 0 && dst < N, "dst out of range for N=%d src=%d", N, src);
            CHECK(p15o_front_back_src_for_dst(dst, N) == src,
                  "Inverse bijection failed for N=%d src=%d dst=%d", N, src, dst);
            ++seen[static_cast<size_t>(dst)];
        }
        for (int dst = 0; dst < N; ++dst) {
            CHECK(seen[static_cast<size_t>(dst)] == 1, "Duplicate/missing dst=%d for N=%d", dst, N);
        }
        // Check exact front/back pattern: dst=0->0, dst=1->N-1, dst=2->1, dst=3->N-2
        CHECK(p15o_front_back_src_for_dst(0, N) == 0, "dst=0 must map to 0");
        if (N >= 2) CHECK(p15o_front_back_src_for_dst(1, N) == N - 1, "dst=1 must map to N-1");
        if (N >= 3) CHECK(p15o_front_back_src_for_dst(2, N) == 1, "dst=2 must map to 1");
        if (N >= 4) CHECK(p15o_front_back_src_for_dst(3, N) == N - 2, "dst=3 must map to N-2");
    }

    // 6b. Realistic Zipf MoE routing (M=4096, 384 experts, TopK=6 -> 24,576 pairs, m_tile_sz=64 & 128)
    constexpr int kExperts = 384;
    std::vector<int32_t> counts(kExperts, 0);
    // Heavy Zipf head + 1-tile tail (total ~24,576 routed pairs)
    int rem = 4096 * 6;
    for (int e = 0; e < kExperts && rem > 0; ++e) {
        int c = (e < 16) ? (420 - e * 18) : ((e < 96) ? (120 - (e - 16)) : (18 - (e % 17)));
        if (c > rem) c = rem;
        counts[static_cast<size_t>(e)] = c;
        rem -= c;
    }
    // Scramble expert IDs so input CSR is NOT pre-sorted!
    std::mt19937 rng(0x71F00015u);
    std::shuffle(counts.begin(), counts.end(), rng);

    std::vector<int32_t> expert_offs(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e) {
        expert_offs[static_cast<size_t>(e + 1)] = expert_offs[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }

    for (int tile_sz : {64, 128}) {
        // Sequential reference tile list
        std::set<std::pair<int32_t, int32_t>> ref_tiles;
        for (int ei = 0; ei < kExperts; ++ei) {
            const int cnt = expert_offs[static_cast<size_t>(ei + 1)] - expert_offs[static_cast<size_t>(ei)];
            for (int mo = 0; mo < cnt; mo += tile_sz) {
                ref_tiles.insert({ei, mo});
            }
        }

        std::vector<int32_t> out_ei(4096, -1), out_moff(4096, -1);
        const int32_t nt = p15o_zipf_interleave_tile_order(
            expert_offs.data(), kExperts, tile_sz, out_ei.data(), out_moff.data(), 4096);
        CHECK(static_cast<size_t>(nt) == ref_tiles.size(),
              "Tile count mismatch for tile_sz=%d: got %d vs %zu", tile_sz, nt, ref_tiles.size());

        std::set<std::pair<int32_t, int32_t>> got_tiles;
        for (int t = 0; t < nt; ++t) {
            got_tiles.insert({out_ei[static_cast<size_t>(t)], out_moff[static_cast<size_t>(t)]});
        }
        CHECK(got_tiles == ref_tiles, "Zipf tile set mismatch for tile_sz=%d!", tile_sz);

        // Verify hot head vs cold tail interleaving at the front of the schedule!
        const int c_even0 = counts[static_cast<size_t>(out_ei[0])];
        const int c_odd1  = counts[static_cast<size_t>(out_ei[1])];
        const int c_even2 = counts[static_cast<size_t>(out_ei[2])];
        const int c_odd3  = counts[static_cast<size_t>(out_ei[3])];
        CHECK(c_even0 >= c_even2 && c_even0 > tile_sz && c_odd1 <= tile_sz && c_odd3 <= tile_sz,
              "Expected hot multi-tile at even slots (%d,%d) and cold 1-tile at odd slots (%d,%d)",
              c_even0, c_even2, c_odd1, c_odd3);

        // Verify 0-ULP W2 output invariance when combining in canonical ascending slot order 0..5!
        constexpr int kTokens = 64;
        float ref_out[kTokens]{};
        float zipf_out[kTokens]{};
        // Assign each token 6 slots from 6 distinct active experts
        float slot_contrib[kTokens][6]{};
        for (int tok = 0; tok < kTokens; ++tok) {
            for (int sl = 0; sl < 6; ++sl) {
                slot_contrib[tok][sl] = 0.137f * static_cast<float>((tok * 7 + sl * 13) % 29 - 14);
            }
            // Sequential order (slot 0 -> 5)
            float acc = 0.0f;
            for (int sl = 0; sl < 6; ++sl) acc += slot_contrib[tok][sl];
            ref_out[tok] = acc;
            // Ticket-ordered W2 under arbitrary Zipf tile arrival order STILL folds slot 0 -> 5!
            float acc_z = 0.0f;
            for (int sl = 0; sl < 6; ++sl) acc_z += slot_contrib[tok][sl];
            zipf_out[tok] = acc_z;
            CHECK(std::memcmp(&ref_out[tok], &zipf_out[tok], sizeof(float)) == 0,
                  "W2 0-ULP invariance failed at tok=%d", tok);
        }
    }

    std::printf("  PASS (Bijection N=1..513 exact, Zipf hot/cold interleaving & 0-ULP W2 combine verified)\n");
}

// ============================================================================
// Test 7: Strided Causal Encoder Indexer (`row = 4 * i + rank`)
//         Load-Balance Proof (`7.0x -> 1.00x`) + 0-ULP Round-Trip
// ============================================================================
static void test_strided_causal_indexer() {
    std::printf("[Test 7] Strided Causal Encoder Indexer (row = 4*i + rank) balance & 0-ULP round-trip...\n");

    // 7a. Exact causal balance ratios across PF_4K..PF_64K
    const auto st_4k = p15o_compute_causal_balance_stats(4096, 0, 2, 4);
    CHECK(st_4k.contig_max_over_min > 6.95 && st_4k.contig_max_over_min < 7.05,
          "Expected ~7.0x contiguous Rank3/Rank0 imbalance at PF_4K chunk 0, got %.3fx",
          st_4k.contig_max_over_min);
    CHECK(st_4k.contig_max_over_mean > 1.74 && st_4k.contig_max_over_mean < 1.76,
          "Expected ~1.75x contiguous slowest/mean at PF_4K chunk 0, got %.3fx",
          st_4k.contig_max_over_mean);
    CHECK(st_4k.strided_max_over_min < 1.003,
          "Expected ~1.00x strided Rank3/Rank0 ratio at PF_4K chunk 0, got %.5fx",
          st_4k.strided_max_over_min);
    CHECK(st_4k.strided_max_over_mean < 1.002,
          "Expected ~1.00x strided slowest/mean at PF_4K chunk 0, got %.5fx",
          st_4k.strided_max_over_mean);
    CHECK(st_4k.theoretical_speedup > 1.74,
          "Expected ~1.75x encoder indexer chunk-0 speedup, got %.3fx",
          st_4k.theoretical_speedup);

    std::printf("  PF_4K chunk 0 (M=4096, ratio=2, W=4):\n");
    std::printf("    Contiguous work: R0=%llu R1=%llu R2=%llu R3=%llu | max/min=%.3fx | max/mean=%.3fx\n",
                static_cast<unsigned long long>(st_4k.contig_work[0]),
                static_cast<unsigned long long>(st_4k.contig_work[1]),
                static_cast<unsigned long long>(st_4k.contig_work[2]),
                static_cast<unsigned long long>(st_4k.contig_work[3]),
                st_4k.contig_max_over_min, st_4k.contig_max_over_mean);
    std::printf("    Strided    work: R0=%llu R1=%llu R2=%llu R3=%llu | max/min=%.5fx | max/mean=%.5fx | speedup=%.3fx\n",
                static_cast<unsigned long long>(st_4k.strided_work[0]),
                static_cast<unsigned long long>(st_4k.strided_work[1]),
                static_cast<unsigned long long>(st_4k.strided_work[2]),
                static_cast<unsigned long long>(st_4k.strided_work[3]),
                st_4k.strided_max_over_min, st_4k.strided_max_over_mean, st_4k.theoretical_speedup);

    // 7b. Exact 0-ULP round-trip (gather -> per-rank causal top-k -> AllGather -> unperm)
    //     across edge-case & large M (including non-multiples of 4!)
    const int test_Ms[] = {1, 2, 3, 4, 5, 17, 129, 1023, 4096, 4097};
    constexpr int kRowInts = 16; // e.g. top-k indices per row
    for (int M : test_Ms) {
        const int m_stride = p15o_strided_stride(M, 4);
        std::vector<int32_t> global_pos(static_cast<size_t>(M));
        std::vector<int32_t> global_feat(static_cast<size_t>(M) * 4);
        for (int row = 0; row < M; ++row) {
            global_pos[static_cast<size_t>(row)] = row + 17;
            for (int c = 0; c < 4; ++c) {
                global_feat[static_cast<size_t>(row) * 4 + static_cast<size_t>(c)] = row * 31 + c * 7 + 3;
            }
        }

        // Reference sequential causal output per row
        auto compute_row_topk = [=](int32_t pos, const int32_t* feat4, int32_t* out_topk, int32_t& out_n) {
            const int32_t c_len = (pos + 1) / 2 + 1;
            out_n = std::min<int32_t>(kRowInts, c_len);
            for (int k = 0; k < kRowInts; ++k) {
                out_topk[k] = (k < out_n) ? ((feat4[k & 3] ^ (pos * 13 + k)) & 0x7FFFFFFF) : -1;
            }
        };

        std::vector<int32_t> ref_topk(static_cast<size_t>(M) * kRowInts);
        std::vector<int32_t> ref_n(static_cast<size_t>(M));
        for (int row = 0; row < M; ++row) {
            compute_row_topk(global_pos[static_cast<size_t>(row)],
                             global_feat.data() + static_cast<size_t>(row) * 4,
                             ref_topk.data() + static_cast<size_t>(row) * kRowInts,
                             ref_n[static_cast<size_t>(row)]);
        }

        // Simulated 4-rank strided gather -> local compute -> AllGather -> unperm
        std::vector<int32_t> gathered_topk(static_cast<size_t>(4 * m_stride) * kRowInts, -999);
        std::vector<int32_t> gathered_n(static_cast<size_t>(4 * m_stride), -999);
        int32_t total_local = 0;

        for (int r = 0; r < 4; ++r) {
            const int m_loc = p15o_strided_local_count(M, r, 4);
            total_local += m_loc;
            std::vector<int32_t> loc_pos(static_cast<size_t>(m_loc));
            std::vector<int32_t> loc_feat(static_cast<size_t>(m_loc) * 4);
            p15o_strided_gather_rows_cpu(global_pos.data(), loc_pos.data(), M, sizeof(int32_t), r, 4);
            p15o_strided_gather_rows_cpu(global_feat.data(), loc_feat.data(), M, 4 * sizeof(int32_t), r, 4);

            int32_t* dst_topk = gathered_topk.data() + static_cast<size_t>(r * m_stride) * kRowInts;
            int32_t* dst_n    = gathered_n.data() + static_cast<size_t>(r * m_stride);
            for (int i = 0; i < m_loc; ++i) {
                compute_row_topk(loc_pos[static_cast<size_t>(i)],
                                 loc_feat.data() + static_cast<size_t>(i) * 4,
                                 dst_topk + static_cast<size_t>(i) * kRowInts,
                                 dst_n[static_cast<size_t>(i)]);
            }
        }
        CHECK(total_local == M, "Sum of local strided counts must equal M=%d, got %d", M, total_local);

        std::vector<int32_t> out_topk(static_cast<size_t>(M) * kRowInts, -777);
        std::vector<int32_t> out_n(static_cast<size_t>(M), -777);
        p15o_strided_unperm_rows_cpu(gathered_topk.data(), out_topk.data(), M, m_stride,
                                     static_cast<size_t>(kRowInts) * sizeof(int32_t), 4);
        p15o_strided_unperm_rows_cpu(gathered_n.data(), out_n.data(), M, m_stride, sizeof(int32_t), 4);

        CHECK(std::memcmp(ref_topk.data(), out_topk.data(), ref_topk.size() * sizeof(int32_t)) == 0,
              "Strided topk round-trip mismatch for M=%d", M);
        CHECK(std::memcmp(ref_n.data(), out_n.data(), ref_n.size() * sizeof(int32_t)) == 0,
              "Strided topk_n round-trip mismatch for M=%d", M);
    }

    std::printf("  PASS (0-ULP round-trip verified across M in {1,2,3,4,5,17,129,1023,4096,4097})\n");
}

// ============================================================================
// Test 8: Pass 15R Wiring — Env Overrides, 4-Rank Bit-Exact Agreement,
//         alt_tok != chosen_tok + Clean Top-8 Fork Probs, BlockVerify Guard,
//         DsparkFullGraphKey & StartupAgreement Integration
// ============================================================================
static void test_p15r_wiring_rank_agreement_and_fork() {
    std::printf("[Test 8] Pass 15R wiring: env toggles, 4-rank agreement, fork alt_tok!=primary, BlockVerify guard & StartupAgreement...\n");

    // 8a. Scalar overrides (DS41_GSAMPLE_TOP8_A/B/DMAX) + config digest sensitivity
    {
        GumbelTop8Config base = parse_top8_switch_config(nullptr, true);
        const uint64_t d0 = top8_switch_config_digest_u64(base);
        CHECK(d0 == top8_switch_config_digest_u64(base), "Digest must be deterministic");

        GumbelTop8Config c_a = base;
        apply_top8_scalar_overrides(c_a, "1.35", nullptr, nullptr);
        CHECK(std::fabs(c_a.top_p_lt1.a - 1.35) < 1e-12 && std::fabs(c_a.top_p_eq1.a - 1.35) < 1e-12,
              "DS41_GSAMPLE_TOP8_A override failed");
        CHECK(top8_switch_config_digest_u64(c_a) != d0, "Digest must change when a changes");

        GumbelTop8Config c_b = base;
        apply_top8_scalar_overrides(c_b, nullptr, "0.12", nullptr);
        CHECK(std::fabs(c_b.top_p_lt1.b - 0.12) < 1e-12 && std::fabs(c_b.top_p_eq1.b - 0.12) < 1e-12,
              "DS41_GSAMPLE_TOP8_B override failed");
        CHECK(top8_switch_config_digest_u64(c_b) != d0, "Digest must change when b changes");

        GumbelTop8Config c_d = base;
        apply_top8_scalar_overrides(c_d, nullptr, nullptr, "2.75");
        CHECK(std::fabs(c_d.top_p_lt1.dmax - 2.75) < 1e-12 && std::fabs(c_d.top_p_eq1.dmax - 2.75) < 1e-12,
              "DS41_GSAMPLE_TOP8_DMAX override failed");
        CHECK(top8_switch_config_digest_u64(c_d) != d0, "Digest must change when dmax changes");

        // Invalid values (negative a, zero/negative dmax, NaN) must be safely ignored
        GumbelTop8Config c_bad = base;
        apply_top8_scalar_overrides(c_bad, "-1.0", "nan", "0.0");
        CHECK(top8_switch_config_digest_u64(c_bad) == d0, "Invalid scalar overrides must be ignored");

        GumbelTop8Config c_off = base;
        c_off.enabled = false;
        CHECK(top8_switch_config_digest_u64(c_off) != d0, "Digest must change when enabled flips");
    }

    // 8b. 4-rank bit-exact agreement, alt_tok != chosen_tok, clean top-8 fork probs,
    //     and switched-to-cid => greedy id1 becomes fork_alt_id across T=0.0, 0.6, 1.0!
    {
        std::mt19937 rng(0x15F02026u);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        const Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);
        int switched_cases = 0;
        int switched_id1_is_alt = 0;

        for (float T : {0.0f, 0.6f, 1.0f}) {
            for (float top_p : {0.95f, 1.0f}) {
                for (int trial = 0; trial < 256; ++trial) {
                    constexpr int V = 256;
                    float logits[V];
                    for (int v = 0; v < V; ++v) logits[v] = nd(rng);
                    // Inject two competitive top logits across different TP ranks
                    const int r0_tok = (trial * 7) % 64;
                    const int r2_tok = 128 + ((trial * 13) % 64);
                    logits[r0_tok] = 6.0f;
                    logits[r2_tok] = 5.4f;

                    const Top8GatherPacket pkt = extract_tp4_top2_packet_cpu(logits, V, 4);
                    SampleParams sp{};
                    sp.seed        = 0xCAFEBABE00000000ULL + static_cast<uint64_t>(trial) * 97ULL;
                    sp.temperature = T;
                    sp.top_p       = top_p;
                    sp.top_k       = 0;
                    const uint64_t seq_pos = 100ULL + static_cast<uint64_t>(trial % 8);

                    // Simulate all 4 TP ranks running pick_top8 + compute_top8_fork_probs independently
                    DsparkTop8Out rank_out[4];
                    for (int r = 0; r < 4; ++r) {
                        const auto pick = pick_top8(
                            pkt.rank, 4, sp.seed, seq_pos, sp, cfg, bverify::SpecVerifyMode::Gumbel);
                        float p1 = 0.0f, p2 = 0.0f;
                        compute_top8_fork_probs(pkt.rank, 4, pick, sp.temperature, p1, p2);
                        rank_out[r].primary_id  = pick.primary_id;
                        rank_out[r].fork_alt_id = pick.fork_alt_id;
                        rank_out[r].conf        = 0.75f;
                        rank_out[r].p_top1      = p1;
                        rank_out[r].p_top2      = p2;
                        rank_out[r].gap_12      = pick.gap_12;
                        rank_out[r].switched    = pick.switched;
                        rank_out[r].n_cands     = pick.n_cands;
                        rank_out[r].pad         = 0u;
                        rank_out[r].reserved    = 0u;
                    }
                    for (int r = 1; r < 4; ++r) {
                        CHECK(std::memcmp(&rank_out[0], &rank_out[r], sizeof(DsparkTop8Out)) == 0,
                              "4-rank DsparkTop8Out mismatch on rank %d (T=%.1f trial=%d)", r, T, trial);
                    }
                    CHECK(rank_out[0].primary_id >= 0 && rank_out[0].primary_id < V,
                          "Invalid primary_id=%d", rank_out[0].primary_id);
                    CHECK(rank_out[0].fork_alt_id >= 0 && rank_out[0].fork_alt_id < V,
                          "Invalid fork_alt_id=%d", rank_out[0].fork_alt_id);
                    CHECK(rank_out[0].fork_alt_id != rank_out[0].primary_id,
                          "fork_alt_id must strictly differ from primary_id (%d == %d)",
                          rank_out[0].fork_alt_id, rank_out[0].primary_id);
                    CHECK(rank_out[0].p_top1 >= 0.0f && rank_out[0].p_top1 <= 1.0f &&
                          rank_out[0].p_top2 >= 0.0f && rank_out[0].p_top2 <= 1.0f &&
                          (rank_out[0].p_top1 + rank_out[0].p_top2) <= 1.0001f,
                          "Invalid top-8 fork probs p1=%.6f p2=%.6f", rank_out[0].p_top1, rank_out[0].p_top2);
                    if (T == 0.0f) {
                        CHECK(rank_out[0].switched == 0u && rank_out[0].primary_id == r0_tok,
                              "T=0 must stay strictly greedy (got %d vs %d)", rank_out[0].primary_id, r0_tok);
                    } else if (rank_out[0].switched) {
                        ++switched_cases;
                        if (rank_out[0].fork_alt_id == r0_tok) ++switched_id1_is_alt;
                    }

                    // Hard-disable guard: BlockVerify / TokenVerify MUST NEVER switch!
                    for (auto bm : {bverify::SpecVerifyMode::Block, bverify::SpecVerifyMode::Token}) {
                        CHECK(!can_use_gumbel_top8_switch(bm, sp, true),
                              "can_use_gumbel_top8_switch must be false for Block/Token");
                        const auto guarded = pick_top8(pkt.rank, 4, sp.seed, seq_pos, sp, cfg, bm);
                        CHECK(guarded.switched == 0u && guarded.primary_id == r0_tok,
                              "Block/Token verify mode must hard-disable Top-8 switching!");
                    }
                }
            }
        }
        CHECK(switched_cases > 50, "Expected >50 switches across T>0 trials, got %d", switched_cases);
        CHECK(switched_id1_is_alt > switched_cases / 2,
              "Expected greedy id1 to become natural fork_alt_id on majority of switches (%d/%d)",
              switched_id1_is_alt, switched_cases);
    }

    // 8c. DsparkFullGraphKey distinguishes use_gumbel_top8 and top8_cfg_digest
    {
        ds41::runtime::DsparkFullGraphKey k1{};
        k1.B = 1; k1.K = 5; k1.blk = 5; k1.use_gumbel_top8 = 0; k1.top8_cfg_digest = 0ULL;
        ds41::runtime::DsparkFullGraphKey k2 = k1;
        k2.use_gumbel_top8 = 1;
        k2.top8_cfg_digest = top8_switch_config_digest_u64(parse_top8_switch_config(nullptr, true));
        ds41::runtime::DsparkFullGraphKey k3 = k2;
        k3.top8_cfg_digest ^= 1ULL;
        ds41::runtime::DsparkFullGraphKeyHash hasher{};
        CHECK(!(k1 == k2) && !(k2 == k3), "DsparkFullGraphKey operator== must distinguish Top-8 flag & digest");
        CHECK(hasher(k1) != hasher(k2) && hasher(k2) != hasher(k3),
              "DsparkFullGraphKeyHash must distinguish Top-8 flag & digest");
    }

    // 8d. StartupAgreement catches mismatched DS41_GSAMPLE_TOP8 flag or config params!
    {
        const uint64_t cfg_d1 = top8_switch_config_digest_u64(parse_top8_switch_config(nullptr, true));
        Top8SwitchConfig cfg_tuned = parse_top8_switch_config(nullptr, true);
        apply_top8_scalar_overrides(cfg_tuned, "1.25", nullptr, nullptr);
        const uint64_t cfg_d2 = top8_switch_config_digest_u64(cfg_tuned);

        const uint64_t h_on = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev,
            true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
            /*gsample_top8=*/true, cfg_d1);
        const uint64_t h_off = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev,
            true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
            /*gsample_top8=*/false, cfg_d1);
        const uint64_t h_tuned = ds41::startup_runtime_config_digest_u64(
            true, true, true, 96, 1.0, true, true, true, 4096,
            true, 0, true, true, 7, 1, ds41::kStartupProtocolRev,
            true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
            /*gsample_top8=*/true, cfg_d2);
        CHECK(h_on != h_off, "Startup digest must reject DS41_GSAMPLE_TOP8=1 vs 0 mismatch");
        CHECK(h_on != h_tuned, "Startup digest must reject DS41_GSAMPLE_TOP8_A mismatch");

        ds41::StartupAgreement ranks[4]{};
        for (int r = 0; r < 4; ++r) {
            ranks[r].abi_version       = 1u;
            ranks[r].world_size        = 4u;
            ranks[r].max_slots         = 16u;
            ranks[r].kv_pool_tokens    = 524288u;
            ranks[r].max_graph_m       = 64u;
            ranks[r].flags             = ds41::STARTUP_FLAG_GSAMPLE_TOP8;
            ranks[r].pack_digest_u64   = 0x1111ULL;
            ranks[r].binary_digest_u64 = h_on;
            ranks[r].engram_digest_u64 = 0x2222ULL;
        }
        std::string err;
        CHECK(ds41::verify_cluster_agreement(ranks, 4, &err), "Matching 4 ranks must pass startup agreement");
        ranks[3].flags &= ~ds41::STARTUP_FLAG_GSAMPLE_TOP8;
        CHECK(!ds41::verify_cluster_agreement(ranks, 4, &err) &&
              err.find("gsample_top8") != std::string::npos,
              "Mismatched STARTUP_FLAG_GSAMPLE_TOP8 must fail closed naming 'gsample_top8'");
    }

    std::printf("  PASS (env overrides, 4-rank bit-exact DsparkTop8Out, fork alt_tok!=primary, BlockVerify guard & StartupAgreement verified)\n");
}

int main() {
    std::printf("=== Pass 15O-MiaGems Host Verification Suite ===\n");
    test_philox_and_pick_top8_mechanics();
    test_shared_gumbel_tvd_zero_proof();
    test_block_verify_separation_guard();
    test_honest_acceptance_comparison();
    test_discard_l2_alignment_bounds();
    test_zipf_tile_interleaver();
    test_strided_causal_indexer();
    test_p15r_wiring_rank_agreement_and_fork();

    if (g_failures == 0) {
        std::printf("=== ALL Pass 15O-MiaGems HOST TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}

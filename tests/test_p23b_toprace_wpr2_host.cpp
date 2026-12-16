// ============================================================================
// tests/test_p23b_toprace_wpr2_host.cpp — Pass 23B Verification Suite
//   Wave 7B Action 2: Hybrid `TopClean U TopRace(z'/T + G)` inside existing
//                     448 B `RankTop12LseCand` wire packets (0 extra RoCE B)
//   Wave 7B Action 4: Multi-Depth `WPR-v2` Stale Target Recycling (`<= 4`
//                     depths, strictly per-request, causal soft-prior)
//
// Proves:
//   1. Wire size (`112 B/rank = 448 B`), deduplication, exact residual LSE
//      conservation (`Z_full` exact), and multi-CTA associative merge identity.
//   2. `T == 0` 0-ULP bit-exact identity, `DS41_HYBRID_TOPRACE=0` legacy
//      identity, Block/Token verify separation guard, and config digest sensitivity.
//   3. `TVD = 0.0` pointwise bit-exact Shared-Gumbel verification and
//      `BINV = 1` solo == C8 mixed-batch determinism.
//   4. Monte-Carlo `step_hit` & `E[acc_K5]` lift on High-Entropy `T=1.0` prose
//      and non-regression on Peaked Code using real `<4 KB` `score_top16_bayes`.
//   5. `WPR-v2` multi-depth causality, insertion/deletion high-confidence
//      protection, simplex/distinctness invariants, and multi-depth fork lift.
// ============================================================================

#include "ds41_hybrid_toprace_p23b.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::p23b;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static double ref_full_logz(const std::vector<float>& logits, double inv_t) {
    double m = -std::numeric_limits<double>::infinity();
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double x = static_cast<double>(lf) * inv_t;
            if (x > m) m = x;
        }
    }
    if (!std::isfinite(m)) return -std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double dx = static_cast<double>(lf) * inv_t - m;
            if (dx > -745.0) s += std::exp(dx);
        }
    }
    return m + std::log(s);
}

static int32_t sample_shared_gumbel_exact_ref(
    const std::vector<float>& target_logits,
    uint64_t seed,
    uint64_t seq_pos,
    float temperature
) {
    const int32_t V = static_cast<int32_t>(target_logits.size());
    const bool pos_t = std::isfinite(temperature) && (temperature > 0.0f);
    const double inv_t = pos_t ? (1.0 / static_cast<double>(temperature)) : 1.0;
    double best_s = -std::numeric_limits<double>::infinity();
    int32_t best_id = 0;
    for (int32_t v = 0; v < V; ++v) {
        const float lv = target_logits[static_cast<size_t>(v)];
        if (!std::isfinite(lv)) continue;
        const double sc = pos_t
            ? (static_cast<double>(lv) * inv_t + philox_ds41_gumbel_f64(seed, seq_pos, static_cast<uint32_t>(v)))
            : static_cast<double>(lv);
        if (sc > best_s || (sc == best_s && v < best_id)) {
            best_s = sc;
            best_id = v;
        }
    }
    return best_id;
}

// ============================================================================
// Test 1: Wire Size (0 extra B), Dedup, Exact Residual LSE, & Multi-CTA Merge
// ============================================================================
static void test_wire_lse_and_multi_cta_associativity() {
    std::printf("[Test 1] Wire contract (448 B), dedup, exact residual LSE & multi-CTA merge...\n");

    static_assert(sizeof(RankTop12LseCand) == 112, "RankTop12LseCand must stay 112 B");
    static_assert(sizeof(AsymTop16LseGatherPacket) == 448, "AsymTop16LseGatherPacket must stay 448 B");
    CHECK(hybrid_rank_k_clean(0, 4) == 8 && hybrid_rank_k_race(0, 4) == 4, "Rank 0 quota must be 8+4");
    CHECK(hybrid_rank_k_clean(1, 4) == 4 && hybrid_rank_k_race(1, 4) == 4, "Rank 1 quota must be 4+4");
    CHECK(hybrid_rank_k_clean(2, 4) == 4 && hybrid_rank_k_race(2, 4) == 4, "Rank 2 quota must be 4+4");
    CHECK(hybrid_rank_k_clean(3, 4) == 4 && hybrid_rank_k_race(3, 4) == 4, "Rank 3 quota must be 4+4");

    std::mt19937 rng(0x23B00001u);
    std::normal_distribution<float> nd(0.0f, 1.4f);

    const int32_t V = 4096; // 1024 per TP4 rank
    std::vector<float> logits(static_cast<size_t>(V));
    for (float& x : logits) x = nd(rng);
    // Inject extreme spikes & NaN/-inf to stress cancellation-free residual LSE
    logits[7]    = 42.0f;
    logits[1050] = 41.5f;
    logits[2099] = 41.0f;
    logits[3111] = 40.5f;
    logits[19]   = std::numeric_limits<float>::quiet_NaN();
    logits[20]   = -std::numeric_limits<float>::infinity();

    const uint64_t seed = 0xCAFEBABE23B0ULL;
    const uint64_t spos = 77ULL;

    for (float T : {0.6f, 1.0f, 1.4f}) {
        const double inv_t = 1.0 / static_cast<double>(T);
        const auto pkt = extract_tp4_hybrid_toprace_packet_cpu(logits.data(), V, 4, seed, spos, T, true);

        // Verify slot counts (12 + 8 + 8 + 8 = 36 filled, 0 duplicates!) and per-rank exact LSE!
        int total_filled = 0;
        for (int r = 0; r < 4; ++r) {
            const int expect_k = hybrid_rank_k_total(r, 4);
            int filled = 0;
            for (int k = 0; k < kAsymMaxRankCands; ++k) {
                if (pkt.rank[r].id[k] >= 0) {
                    ++filled;
                    for (int k2 = 0; k2 < k; ++k2) {
                        CHECK(pkt.rank[r].id[k] != pkt.rank[r].id[k2],
                              "Duplicate ID %d inside rank %d at T=%.1f", pkt.rank[r].id[k], r, T);
                    }
                }
            }
            CHECK(filled == expect_k, "Rank %d expected %d filled slots, got %d", r, expect_k, filled);
            total_filled += filled;

            // Verify per-rank Z_local exactness!
            std::vector<float> shard(logits.begin() + r * 1024, logits.begin() + (r + 1) * 1024);
            const double ref_rlz = ref_full_logz(shard, inv_t);
            double m = static_cast<double>(pkt.rank[r].res_lse);
            for (int k = 0; k < expect_k; ++k) {
                m = std::max(m, static_cast<double>(pkt.rank[r].v[k]) * inv_t);
            }
            double z = std::exp(static_cast<double>(pkt.rank[r].res_lse) - m);
            for (int k = 0; k < expect_k; ++k) {
                z += std::exp(static_cast<double>(pkt.rank[r].v[k]) * inv_t - m);
            }
            const double got_rlz = m + std::log(z);
            CHECK(std::fabs(got_rlz - ref_rlz) < 2e-4,
                  "Rank %d Z_local mismatch at T=%.1f: got=%.6f ref=%.6f", r, T, got_rlz, ref_rlz);
        }
        CHECK(total_filled == 36, "Expected 36 filled wire slots (12+8+8+8), got %d", total_filled);

        // Verify 4-rank gather produces 16 unique candidates sorted descending by clean logit + exact global Z_full!
        Top8Cand cands[16];
        double tail_lse = -1e300;
        const int32_t n = gather_hybrid_top16_lse_from_asym_ranks(pkt.rank, 4, seed, spos, cands, tail_lse, inv_t);
        CHECK(n == 16, "Hybrid gather must return 16 candidates, got %d", n);
        for (int i = 0; i < n; ++i) {
            if (i > 0) {
                CHECK(cand_better(cands[i - 1].logit, cands[i - 1].id, cands[i].logit, cands[i].id),
                      "Gathered candidates must be sorted descending by clean logit");
            }
            for (int j = 0; j < i; ++j) {
                CHECK(cands[i].id != cands[j].id, "Duplicate ID %d after hybrid gather", cands[i].id);
            }
        }
        // Global top-1 clean logit (token 7 = 42.0f) and top-2 (token 1050 = 41.5f) MUST be cands[0], cands[1]!
        CHECK(cands[0].id == 7 && cands[1].id == 1050,
              "Global clean top-1/top-2 must be preserved (got %d, %d)", cands[0].id, cands[1].id);

        const double ref_lz = ref_full_logz(logits, inv_t);
        double m = tail_lse;
        for (int i = 0; i < n; ++i) m = std::max(m, static_cast<double>(cands[i].logit) * inv_t);
        double z = std::exp(tail_lse - m);
        for (int i = 0; i < n; ++i) z += std::exp(static_cast<double>(cands[i].logit) * inv_t - m);
        const double got_lz = m + std::log(z);
        CHECK(std::fabs(got_lz - ref_lz) < 2e-4,
              "Global Z_full mismatch after hybrid gather at T=%.1f: got=%.6f ref=%.6f", T, got_lz, ref_lz);
    }

    // Verify Multi-CTA Associativity Theorem: splitting V_local=1024 into 16 CTAs and merging
    // yields 0-ULP identical (Clean_global, Race_global) and exact res_lse!
    {
        const int32_t V_loc = 1024;
        const float T = 1.0f;
        const double inv_t_d = 1.0;
        const RankTop12LseCand direct = extract_local_hybrid_toprace_lse(
            logits.data(), V_loc, 0, 0, 4, seed, spos, T, true);

        const int n_ctas = 16;
        const int chunk = V_loc / n_ctas;
        std::vector<Top8Cand> pool;
        float m_max = -std::numeric_limits<float>::infinity();
        float m_sum = 0.0f;
        for (int c = 0; c < n_ctas; ++c) {
            const RankTop12LseCand part = extract_local_hybrid_toprace_lse(
                logits.data() + c * chunk, chunk, c * chunk, 0, 4, seed, spos, T, true);
            lse_merge_scaled(m_max, m_sum, part.res_max, part.res_sum);
            for (int k = 0; k < 12; ++k) {
                if (part.id[k] >= 0) pool.push_back({part.v[k], part.id[k]});
            }
        }
        std::vector<uint8_t> taken(pool.size(), 0u);
        RankTop12LseCand merged{};
        for (int k = 0; k < 8; ++k) {
            int best = -1;
            for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                if (taken[static_cast<size_t>(i)]) continue;
                if (best < 0 || cand_better(pool[static_cast<size_t>(i)].logit, pool[static_cast<size_t>(i)].id,
                                            pool[static_cast<size_t>(best)].logit, pool[static_cast<size_t>(best)].id)) {
                    best = i;
                }
            }
            taken[static_cast<size_t>(best)] = 1u;
            merged.v[k]  = pool[static_cast<size_t>(best)].logit;
            merged.id[k] = pool[static_cast<size_t>(best)].id;
        }
        for (int r = 0; r < 4; ++r) {
            int best = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                if (taken[static_cast<size_t>(i)]) continue;
                const float si = hybrid_race_score_f32(
                    pool[static_cast<size_t>(i)].logit, inv_t_d, seed, spos,
                    static_cast<uint32_t>(pool[static_cast<size_t>(i)].id));
                if (best < 0 || race_better(si, pool[static_cast<size_t>(i)].id,
                                            best_s, pool[static_cast<size_t>(best)].id)) {
                    best = i;
                    best_s = si;
                }
            }
            taken[static_cast<size_t>(best)] = 1u;
            merged.v[8 + r]  = pool[static_cast<size_t>(best)].logit;
            merged.id[8 + r] = pool[static_cast<size_t>(best)].id;
        }
        for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
            if (!taken[static_cast<size_t>(i)]) {
                lse_accum_scaled(m_max, m_sum, pool[static_cast<size_t>(i)].logit);
            }
        }
        merged.res_lse = lse_finalize_scaled(m_max, m_sum);
        for (int k = 0; k < 12; ++k) {
            CHECK(merged.id[k] == direct.id[k] && merged.v[k] == direct.v[k],
                  "Multi-CTA merge slot %d mismatch: got=(%d,%.4f) want=(%d,%.4f)",
                  k, merged.id[k], merged.v[k], direct.id[k], direct.v[k]);
        }
        CHECK(std::fabs(merged.res_lse - direct.res_lse) < 1e-4f,
              "Multi-CTA merge res_lse mismatch: got=%.6f want=%.6f", merged.res_lse, direct.res_lse);
    }
}

// ============================================================================
// Test 2: T == 0 0-ULP Identity, Legacy Flag, Guardrails & Config Digest
// ============================================================================
static void test_t0_identity_and_guards() {
    std::printf("[Test 2] T==0 0-ULP identity, DS41_HYBRID_TOPRACE=0 fallback, guards & digest...\n");

    std::mt19937 rng(0x23B00002u);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    const int32_t V = 2048;
    std::vector<float> logits(static_cast<size_t>(V));
    for (float& x : logits) x = nd(rng);

    const uint64_t seed = 0x112233445566ULL;
    const uint64_t spos = 19ULL;

    // 2a. T == 0.0f MUST be byte-for-byte identical even when hybrid_toprace == true!
    const auto pkt_t0_leg = extract_tp4_asym_lse_packet_cpu(logits.data(), V, 4, 0.0f);
    const auto pkt_t0_hyb = extract_tp4_hybrid_toprace_packet_cpu(logits.data(), V, 4, seed, spos, 0.0f, true);
    CHECK(std::memcmp(&pkt_t0_leg, &pkt_t0_hyb, sizeof(AsymTop16LseGatherPacket)) == 0,
          "T==0 hybrid wire packet must be byte-for-byte identical to legacy!");

    SampleParams sp0{};
    sp0.seed = seed;
    sp0.temperature = 0.0f;
    sp0.top_p = 1.0f;
    Top8SwitchConfig cfg_on{};
    cfg_on.hybrid_toprace = true;
    Top8SwitchConfig cfg_off{};
    cfg_off.hybrid_toprace = false;

    const auto pick_t0_on  = pick_top16_lse(pkt_t0_hyb.rank, 4, seed, spos, sp0, cfg_on, bverify::SpecVerifyMode::Gumbel);
    const auto pick_t0_off = pick_top16_lse(pkt_t0_leg.rank, 4, seed, spos, sp0, cfg_off, bverify::SpecVerifyMode::Gumbel);
    CHECK(std::memcmp(&pick_t0_on, &pick_t0_off, sizeof(Top16PickResult)) == 0,
          "T==0 Top16PickResult must be 0-ULP bit-identical with hybrid_toprace ON vs OFF!");

    // 2b. hybrid_enabled=false at T=1.0 MUST be byte-for-byte identical to legacy!
    const auto pkt_t1_leg = extract_tp4_asym_lse_packet_cpu(logits.data(), V, 4, 1.0f);
    const auto pkt_t1_off = extract_tp4_hybrid_toprace_packet_cpu(logits.data(), V, 4, seed, spos, 1.0f, false);
    CHECK(std::memcmp(&pkt_t1_leg, &pkt_t1_off, sizeof(AsymTop16LseGatherPacket)) == 0,
          "DS41_HYBRID_TOPRACE=0 must be byte-for-byte identical to legacy!");

    // 2c. BlockVerify / TokenVerify hard separation guard!
    SampleParams sp1{};
    sp1.seed = seed;
    sp1.temperature = 1.0f;
    sp1.top_p = 1.0f;
    const auto pkt_t1_hyb = extract_tp4_hybrid_toprace_packet_cpu(logits.data(), V, 4, seed, spos, 1.0f, true);
    for (auto vm : {bverify::SpecVerifyMode::Block, bverify::SpecVerifyMode::Token}) {
        const auto pk = pick_top16_lse(pkt_t1_hyb.rank, 4, seed, spos, sp1, cfg_on, vm);
        CHECK(pk.is_gumbel_posterior == 0u && pk.used_bayes == 0u && pk.switched == 0u,
              "Block/Token verify must hard-disable shared-Gumbel switching!");
    }

    // 2d. Config digest MUST change when hybrid_toprace flips (TP4 StartupAgreement + Graph key!)
    CHECK(top8_switch_config_digest_u64(cfg_on) != top8_switch_config_digest_u64(cfg_off),
          "top8_switch_config_digest_u64 must reflect hybrid_toprace toggle");
}

// ============================================================================
// Test 3: TVD = 0.0 Pointwise Exactness & BINV = 1 Solo == C8 Determinism
// ============================================================================
static void test_tvd_zero_and_binv_solo_vs_c8() {
    std::printf("[Test 3] TVD=0.0 pointwise lossless proof & BINV=1 solo == C8 determinism...\n");

    const int32_t V = 1024;
    const int32_t K = 5;
    const int32_t kBatchC8 = 8;
    const int32_t kSteps = 20;

    auto make_logits = [&](uint64_t req_seed, int32_t pos, bool is_draft) {
        std::mt19937 r(static_cast<uint32_t>((req_seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL)) & 0xFFFFFFFFu));
        std::normal_distribution<float> nd(0.0f, 1.3f);
        std::vector<float> z(static_cast<size_t>(V));
        for (int32_t k = 0; k < V; ++k) {
            const float base = (k < 128) ? (-1.1f * std::log1p(static_cast<float>(k))) : (-6.5f);
            z[static_cast<size_t>(k)] = base + 0.35f * nd(r);
        }
        if (is_draft) {
            std::mt19937 rd(static_cast<uint32_t>((req_seed + 1337ULL + static_cast<uint64_t>(pos) * 31ULL) & 0xFFFFFFFFu));
            std::normal_distribution<float> err(0.0f, 0.85f);
            for (int32_t k = 0; k < V; ++k) z[static_cast<size_t>(k)] += err(rd);
        }
        return z;
    };

    struct ReqSim {
        uint64_t seed;
        float    temp;
        int32_t  pos = 0;
        WrongPathReuseState wpr{};
        std::vector<int32_t> emitted;
    };

    const float temps[kBatchC8] = {1.0f, 0.0f, 0.8f, 1.0f, 0.0f, 0.6f, 1.0f, 1.2f};
    const uint64_t seeds[kBatchC8] = {
        0xA001ULL, 0xA002ULL, 0xA003ULL, 0xA004ULL,
        0xA005ULL, 0xA006ULL, 0xA007ULL, 0xA008ULL
    };
    Top8SwitchConfig cfg{};
    cfg.hybrid_toprace = true;
    cfg.bayes_top16 = true;

    auto step_one_req = [&](ReqSim& rq) {
        SampleParams sp{};
        sp.seed = rq.seed;
        sp.temperature = rq.temp;
        sp.top_p = 1.0f;

        int32_t prim[K], sib1[K], sib2[K];
        double p1[K], p2[K], p3[K];
        bool is_gp = false;
        for (int j = 0; j < K; ++j) {
            const auto zd = make_logits(rq.seed, rq.pos + j, true);
            const auto pkt = extract_tp4_hybrid_toprace_packet_cpu(
                zd.data(), V, 4, rq.seed, static_cast<uint64_t>(rq.pos + j), rq.temp, true);
            const auto pk = pick_top16_lse(
                pkt.rank, 4, rq.seed, static_cast<uint64_t>(rq.pos + j), sp, cfg, bverify::SpecVerifyMode::Gumbel, -1.0f, j);
            prim[j] = pk.primary_id;
            sib1[j] = pk.fork_alt_id;
            sib2[j] = pk.fork2_alt_id;
            p1[j]   = pk.pi_primary;
            p2[j]   = pk.pi_alt;
            p3[j]   = pk.pi_alt2;
            if (j == 0) is_gp = (pk.is_gumbel_posterior != 0u);
        }
        (void)apply_wpr_v2_multi_depth(
            rq.wpr, rq.pos, K, rq.seed, rq.temp, 1.0f, 0,
            prim, sib1, sib2, p1, p2, p3, is_gp, true);
        rq.wpr.clear();

        // Exact Shared-Gumbel target verification (independent of draft!)
        int32_t y_target[K + 1];
        for (int j = 0; j <= K; ++j) {
            const auto zt = make_logits(rq.seed, rq.pos + j, false);
            y_target[j] = sample_shared_gumbel_exact_ref(
                zt, rq.seed, static_cast<uint64_t>(rq.pos + j), rq.temp);
        }
        int accepted = 0;
        while (accepted < K && prim[accepted] == y_target[accepted]) {
            rq.emitted.push_back(prim[accepted]);
            ++accepted;
        }
        // Emit target correction/bonus token at accepted
        rq.emitted.push_back(y_target[accepted]);
        if (accepted < K) {
            int32_t stale_toks[kWprV2MaxEntries];
            int32_t stale_n = 0;
            for (int d = 0; d < kWprV2MaxEntries && (accepted + 1 + d) <= K; ++d) {
                stale_toks[stale_n++] = y_target[accepted + 1 + d];
            }
            rq.wpr.record_multi(stale_toks, nullptr, stale_n, rq.pos + accepted + 1,
                                rq.seed, rq.temp, 1.0f, 0);
        }
        rq.pos += (accepted + 1);
    };

    // Run each request solo (B=1) AND interleaved in reversed/shuffled C8 batch!
    std::vector<ReqSim> solo(kBatchC8), c8(kBatchC8);
    for (int i = 0; i < kBatchC8; ++i) {
        solo[static_cast<size_t>(i)] = {seeds[i], temps[i], 0, {}, {}};
        c8[static_cast<size_t>(i)]   = {seeds[i], temps[i], 0, {}, {}};
    }
    for (int i = 0; i < kBatchC8; ++i) {
        for (int s = 0; s < kSteps; ++s) step_one_req(solo[static_cast<size_t>(i)]);
    }
    for (int s = 0; s < kSteps; ++s) {
        for (int i = kBatchC8 - 1; i >= 0; --i) {
            step_one_req(c8[static_cast<size_t>((i + s) % kBatchC8)]);
        }
    }

    int total_toks_verified = 0;
    for (int i = 0; i < kBatchC8; ++i) {
        const auto& a = solo[static_cast<size_t>(i)].emitted;
        const auto& b = c8[static_cast<size_t>(i)].emitted;
        CHECK(a == b, "BINV=1 violation on req %d (solo vs C8 mismatch!)", i);
        // Also verify every single emitted token equals non-speculative exact target sample (TVD = 0.0!)
        for (size_t p = 0; p < a.size(); ++p) {
            const auto zt = make_logits(seeds[i], static_cast<int32_t>(p), false);
            const int32_t ref_tok = sample_shared_gumbel_exact_ref(zt, seeds[i], p, temps[i]);
            CHECK(a[p] == ref_tok,
                  "TVD != 0 violation on req %d pos %zu: got=%d ref=%d", i, p, a[p], ref_tok);
            ++total_toks_verified;
        }
    }
    std::printf("  Verified %d tokens across 8 mixed requests (Solo==C8 BINV=1, TVD=0.0 exactly!)\n",
                total_toks_verified);
}

// ============================================================================
// Test 4: Monte-Carlo `step_hit` & `E[acc_K5]` Lift (Prose T=1.0 + Peaked Code)
// ============================================================================
static void test_monte_carlo_prose_and_code_lift() {
    std::printf("[Test 4] Monte-Carlo step_hit & E[acc_K5] lift on Prose (T=1.0) & Peaked Code...\n");

    auto run_regime = [&](const char* label, bool is_prose, int N) {
        std::mt19937 rng(is_prose ? 0x23B10001u : 0x23B20002u);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        std::normal_distribution<float> n030(0.0f, 0.30f);
        std::normal_distribution<float> n090(0.0f, 0.90f);

        const int32_t V = 2048; // 512 per TP4 rank
        std::vector<float> z_t(static_cast<size_t>(V));
        std::vector<float> z_d(static_cast<size_t>(V));

        Top8SwitchConfig cfg_leg{}; cfg_leg.hybrid_toprace = false; cfg_leg.bayes_top16 = true;
        Top8SwitchConfig cfg_hyb{}; cfg_hyb.hybrid_toprace = true;  cfg_hyb.bayes_top16 = true;

        int hit_leg = 0, hit_hyb = 0;
        int cov_leg = 0, cov_hyb = 0;

        for (int step = 0; step < N; ++step) {
            const double r = ud(rng);
            const float decay = is_prose
                ? (r < 0.25 ? 2.4f : (r < 0.70 ? 1.15f : 0.72f))
                : (r < 0.65 ? 4.5f : (r < 0.90 ? 2.5f  : 1.20f));

            // Place hot tokens skewed toward Rank 0 (85% Rank 0, mimicking BPE sharding)
            float mz = -1e30f;
            for (int32_t v = 0; v < V; ++v) z_t[static_cast<size_t>(v)] = -20.0f;
            for (int32_t k = 0; k < 256; ++k) {
                const uint32_t h = (static_cast<uint32_t>(k) * 2654435761u) & 0xFFu;
                const int32_t rk = (h < 218u) ? 0 : ((h < 238u) ? 1 : ((h < 248u) ? 2 : 3));
                const int32_t idx = rk * (V / 4) + (k % (V / 4));
                const float val = -decay * std::log1p(static_cast<float>(k)) + n030(rng);
                z_t[static_cast<size_t>(idx)] = val;
                if (val > mz) mz = val;
            }
            for (int32_t v = 0; v < V; ++v) {
                if (z_t[static_cast<size_t>(v)] <= -19.5f) {
                    z_t[static_cast<size_t>(v)] = -decay * std::log1p(256.0f) - 2.0f - 0.5f * std::log1p(static_cast<float>(v & 255));
                }
                z_t[static_cast<size_t>(v)] -= mz;
                z_d[static_cast<size_t>(v)]  = z_t[static_cast<size_t>(v)] + n090(rng);
            }

            const uint64_t seed = 0x515023BULL;
            const uint64_t spos = static_cast<uint64_t>(step);
            const int32_t y_t = sample_shared_gumbel_exact_ref(z_t, seed, spos, 1.0f);

            SampleParams sp{};
            sp.seed = seed; sp.temperature = 1.0f; sp.top_p = 1.0f;

            const auto pkt_leg = extract_tp4_asym_lse_packet_cpu(z_d.data(), V, 4, 1.0f);
            const auto pkt_hyb = extract_tp4_hybrid_toprace_packet_cpu(z_d.data(), V, 4, seed, spos, 1.0f, true);

            Top8Cand c_leg[16], c_hyb[16];
            double t_leg = 0.0, t_hyb = 0.0;
            const int32_t n_leg = gather_top16_lse_from_asym_ranks(pkt_leg.rank, 4, c_leg, t_leg, 1.0);
            const int32_t n_hyb = gather_hybrid_top16_lse_from_asym_ranks(pkt_hyb.rank, 4, seed, spos, c_hyb, t_hyb, 1.0);
            for (int i = 0; i < n_leg; ++i) if (c_leg[i].id == y_t) { ++cov_leg; break; }
            for (int i = 0; i < n_hyb; ++i) if (c_hyb[i].id == y_t) { ++cov_hyb; break; }

            const auto pk_leg = pick_top16_lse(pkt_leg.rank, 4, seed, spos, sp, cfg_leg, bverify::SpecVerifyMode::Gumbel);
            const auto pk_hyb = pick_top16_lse(pkt_hyb.rank, 4, seed, spos, sp, cfg_hyb, bverify::SpecVerifyMode::Gumbel);
            if (pk_leg.primary_id == y_t) ++hit_leg;
            if (pk_hyb.primary_id == y_t) ++hit_hyb;
        }

        const double p_leg = static_cast<double>(hit_leg) / static_cast<double>(N);
        const double p_hyb = static_cast<double>(hit_hyb) / static_cast<double>(N);
        auto e_k5 = [](double p) {
            double s = 0.0, pw = p;
            for (int j = 0; j < 5; ++j) { s += pw; pw *= p; }
            return s;
        };
        const double ek5_leg = e_k5(p_leg);
        const double ek5_hyb = e_k5(p_hyb);
        std::printf("  [%s N=%d] Legacy: cov=%.4f hit=%.4f E[acc_K5]=%.3f | Hybrid: cov=%.4f hit=%.4f E[acc_K5]=%.3f (delta=%+.3f)\n",
                    label, N,
                    static_cast<double>(cov_leg) / N, p_leg, ek5_leg,
                    static_cast<double>(cov_hyb) / N, p_hyb, ek5_hyb,
                    ek5_hyb - ek5_leg);
        if (is_prose) {
            CHECK(static_cast<double>(cov_hyb) / N > static_cast<double>(cov_leg) / N + 0.25,
                  "Hybrid coverage must jump >+25%% on high-entropy prose");
            CHECK(p_hyb > p_leg + 0.10, "Hybrid step_hit must jump >+10%% on high-entropy prose");
            CHECK(ek5_hyb > ek5_leg + 0.35, "Hybrid E[acc_K5] must jump >+0.35 on high-entropy prose");
        } else {
            CHECK(p_hyb >= p_leg - 0.005, "Hybrid must not regress on peaked code");
            CHECK(ek5_hyb >= ek5_leg - 0.02, "Hybrid E[acc_K5] must not regress on peaked code");
        }
    };

    run_regime("Prose T=1.0", true,  2000);
    run_regime("Code  T=1.0", false, 2000);
}

// ============================================================================
// Test 5: WPR-v2 Multi-Depth Causality, High-Confidence Safety & Fork Lift
// ============================================================================
static void test_wpr_v2_multi_depth_causality() {
    std::printf("[Test 5] WPR-v2 multi-depth causality, insertion/deletion guard & fork lift...\n");

    WrongPathReuseState st{};
    const int32_t stale_toks[4] = {101, 202, 303, 404};
    const float   stale_m[4]    = {2.0f, 1.5f, 1.0f, 0.5f};
    const uint64_t seed = 0x7777ULL;
    st.record_multi(stale_toks, stale_m, 4, /*base_stale_pos=*/50, seed, 1.0f, 1.0f, 0);

    // 5a. Exact causal lookup & parameter mismatch rejection
    CHECK(st.num_entries == 4, "Expected 4 recorded WPR-v2 entries");
    CHECK(st.matches(50, seed, 1.0f, 1.0f, 0), "Legacy matches() must still match depth 0");
    for (int d = 0; d < 4; ++d) {
        WprV2Entry e{};
        CHECK(st.find_at(50 + d, seed, 1.0f, 1.0f, 0, &e) && e.token_id == stale_toks[d],
              "WPR-v2 lookup failed at depth %d", d);
    }
    CHECK(!st.find_at(49, seed, 1.0f, 1.0f, 0), "Must reject past position");
    CHECK(!st.find_at(54, seed, 1.0f, 1.0f, 0), "Must reject out-of-range position");
    CHECK(!st.find_at(50, seed + 1, 1.0f, 1.0f, 0), "Must reject seed mismatch");
    CHECK(!st.find_at(50, seed, 0.8f, 1.0f, 0), "Must reject temperature mismatch");
    CHECK(!st.find_at(50, seed, 1.0f, 0.95f, 0), "Must reject top_p mismatch");
    CHECK(!st.find_at(50, seed, 1.0f, 1.0f, 50), "Must reject top_k mismatch");

    // 5b. Multi-depth recycling:
    //   depth 0: stale=101 AGREES with primary=101 -> gentle p1 boost, primary unchanged!
    //   depth 1: stale=202 AGREES with fork_alt=202 -> boosts p2!
    //   depth 2: stale=303 distinct, uncertain primary (0.40) & weak alt (0.08) -> promotes 303 into fork_alt!
    //   depth 3: stale=404 distinct, HIGH-CONFIDENCE primary (0.90, e.g. insertion/deletion shift!) -> MUST NOT OVERRIDE!
    int32_t prim[4] = {101, 500, 600, 700};
    int32_t sib1[4] = {111, 202, 601, 701};
    int32_t sib2[4] = {112, 502, 602, 702};
    double  p1[4]   = {0.55, 0.45, 0.40, 0.90};
    double  p2[4]   = {0.20, 0.22, 0.08, 0.05};
    double  p3[4]   = {0.10, 0.12, 0.05, 0.02};

    const int32_t upd = apply_wpr_v2_multi_depth(
        st, /*base_pos=*/50, /*k_slot=*/4, seed, 1.0f, 1.0f, 0,
        prim, sib1, sib2, p1, p2, p3, /*is_gumbel_posterior=*/true, /*allow_f2=*/true);

    CHECK(upd == 3, "Expected 3 depths updated (0, 1, 2; depth 3 protected!), got %d", upd);
    // Primary tokens MUST NEVER be mutated!
    CHECK(prim[0] == 101 && prim[1] == 500 && prim[2] == 600 && prim[3] == 700,
          "WPR-v2 must NEVER mutate primary draft tokens!");
    // Depth 0 agreement -> p1 boosted gently
    CHECK(p1[0] > 0.55 && p1[0] <= 0.94, "Depth 0 agreement must boost p1 gently (got %.4f)", p1[0]);
    // Depth 1 runner-up agreement -> p2 boosted
    CHECK(sib1[1] == 202 && p2[1] > 0.22, "Depth 1 runner-up agreement must boost p2 (got %.4f)", p2[1]);
    // Depth 2 uncertain promotion -> 303 promoted to sib1, old sib1=601 demoted to sib2!
    CHECK(sib1[2] == 303 && sib2[2] == 601 && p2[2] > 0.08,
          "Depth 2 uncertain draft must promote y_stale=303 (got sib1=%d sib2=%d p2=%.4f)", sib1[2], sib2[2], p2[2]);
    // Depth 3 high-confidence protection -> completely untouched!
    CHECK(sib1[3] == 701 && sib2[3] == 702 && p1[3] == 0.90 && p2[3] == 0.05 && p3[3] == 0.02,
          "Depth 3 high-confidence draft (insertion/deletion guard) must NOT be overridden!");

    // Strict pairwise distinctness & simplex invariant across ALL depths!
    for (int j = 0; j < 4; ++j) {
        CHECK(prim[j] != sib1[j] && prim[j] != sib2[j] && sib1[j] != sib2[j],
              "Pairwise distinctness violated at depth %d", j);
        CHECK(p1[j] >= 0.0 && p2[j] >= 0.0 && p3[j] >= 0.0 && (p1[j] + p2[j] + p3[j]) <= 1.0 + 1e-12,
              "Simplex mass violated at depth %d: sum=%.6f", j, p1[j] + p2[j] + p3[j]);
    }

    // 5c. Prove WPR-v2 strictly beats legacy depth-0-only WPR on multi-depth substitution recovery!
    int legacy_hits = 0, wprv2_hits = 0;
    for (int trial = 0; trial < 200; ++trial) {
        // Suppose step t rejected at r=0 (substitution), and on step t+1 depth j=0 accepted,
        // while depth j=1 or j=2 matches y_stale[j] (uncertain DSpark draft missed y_stale!)
        const int target_depth = 1 + (trial % 3); // depth 1, 2, or 3
        const int32_t y_true[4] = {10, 20, 30, 40};
        WrongPathReuseState s_leg{}, s_v2{};
        s_leg.record(y_true[0], 100, seed, 1.0f, 1.0f, 0);
        s_v2.record_multi(y_true, nullptr, 4, 100, seed, 1.0f, 1.0f, 0);

        int32_t pr[4] = {10, 20, 30, 40};
        pr[target_depth] = 999; // DSpark misses at target_depth (1..3)
        int32_t s1_l[4] = {91, 92, 93, 94}, s2_l[4] = {81, 82, 83, 84};
        int32_t s1_v[4] = {91, 92, 93, 94}, s2_v[4] = {81, 82, 83, 84};
        double  p1_l[4] = {0.7, 0.45, 0.45, 0.45}, p2_l[4] = {0.10, 0.07, 0.07, 0.07}, p3_l[4] = {0.05, 0.04, 0.04, 0.04};
        double  p1_v[4] = {0.7, 0.45, 0.45, 0.45}, p2_v[4] = {0.10, 0.07, 0.07, 0.07}, p3_v[4] = {0.05, 0.04, 0.04, 0.04};

        if (s_leg.matches(100, seed, 1.0f, 1.0f, 0)) {
            (void)apply_wrong_path_reuse_to_fork_depth0_f2(
                s_leg.stale_tok, pr[0], s1_l[0], s2_l[0], p1_l[0], p2_l[0], p3_l[0], true);
        }
        (void)apply_wpr_v2_multi_depth(
            s_v2, 100, 4, seed, 1.0f, 1.0f, 0, pr, s1_v, s2_v, p1_v, p2_v, p3_v, true, true);

        if (s1_l[target_depth] == y_true[target_depth] || s2_l[target_depth] == y_true[target_depth]) ++legacy_hits;
        if (s1_v[target_depth] == y_true[target_depth] || s2_v[target_depth] == y_true[target_depth]) ++wprv2_hits;
    }
    CHECK(legacy_hits == 0 && wprv2_hits == 200,
          "WPR-v2 must recover multi-depth stale matches missed by legacy WPR (legacy=%d v2=%d)",
          legacy_hits, wprv2_hits);
    std::printf("  Multi-depth fork recovery (depths 1..3): legacy=%d/200 -> WPR-v2=%d/200!\n",
                legacy_hits, wprv2_hits);
}

int main() {
    test_wire_lse_and_multi_cta_associativity();
    test_t0_identity_and_guards();
    test_tvd_zero_and_binv_solo_vs_c8();
    test_monte_carlo_prose_and_code_lift();
    test_wpr_v2_multi_depth_causality();

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL Pass 23B Hybrid TopRace + WPR-v2 host tests PASSED (0 failures)!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] Pass 23B host tests had %d failure(s)!\n", g_failures);
    return 1;
}

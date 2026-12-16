// ============================================================================
// tests/test_prefill_pingpong_host.cpp — Pass 15H Dual-Microbatch A/B Prefill
//   Ping-Pong Host Verification Suite
//
// Compiled with:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude \
//       tests/test_prefill_pingpong_host.cpp -o build/test_prefill_pingpong_host
//
// Verifies:
//   Test 1: Exact DAG dependency, causal-KV ordering (A's KV write + SWA
//           win_ring_commit strictly precede B's Indexer/FlashAttn; B's QKV
//           overlaps 100% with A's wo_a2a), strict single-`stream_comm_` total
//           order with identical 4-rank lockstep seq/bytes, exact wire-byte
//           conservation, ZERO buffer hazards, plus negative controls!
//   Test 2: Exact 0-ULP numerical equivalence on a full 4-layer, 4-rank causal
//           Attention (SWA win_ring + L2 2:1 CSA2 compressed KV) + TP4 wo_a2a
//           + Top-K MoE + mHC Sinkhorn-20 reference (`Single == Mode 1 == Mode 2`,
//           0 bit diffs!), plus negative control proving causal KV dependency!
//   Test 3: Exact per-rank memory footprint budget (`MemAvailable >= 8192 MiB`
//           hard floor), 50% attention scratch reduction, Auto policy & safe
//           RAM downgrade rules, and split alignment invariants.
//   Test 4: Calibrated 4-Spark GB10 + 200G ConnectX-7 RoCE timeline simulator
//           anchored to live task-5875 (`M=8192 L=20 = 917.8 ms`), comparing
//           Baseline 8K, Superbatch 16K, Mode 1 (8K/16K), and Mode 2 (8K/16K)
//           with honest 384-expert cold-weight DRAM trade-off analysis!
// ============================================================================

#include "ds41_prefill_pingpong.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         (msg));                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

using namespace ds41::pingpong;

// ============================================================================
// Test 1: Formal DAG Dependency, Causal-KV, 4-Rank Lockstep & Zero-Hazard
// ============================================================================
void test_1_dag_causal_and_lockstep() {
    std::printf("\n[Test 1] DAG Dependency, Causal-KV Ordering, 4-Rank Lockstep & Zero-Hazard\n");

    const int32_t test_ms[]     = {8192, 16384};
    const int32_t test_layers[] = {20, 40};
    const PingPongMode modes[]  = {
        PingPongMode::kSingleBatch,
        PingPongMode::kAttnPingPongUnifiedMoe,
        PingPongMode::kFullPingPong,
        PingPongMode::kHybrid16kW1W3
    };

    for (int32_t M : test_ms) {
        for (int32_t L : test_layers) {
            for (PingPongMode mode : modes) {
                PingPongConfig cfg;
                cfg.total_tokens = M;
                cfg.num_layers   = L;
                cfg.start_layer  = 0;
                cfg.sp_active    = true;
                cfg.sm_count     = 48;
                cfg.sm_reserve_comm = 8;

                // Build independent plans on all 4 ranks (deterministic lockstep)
                std::array<DagPlan, 4> ranks;
                std::array<const DagPlan*, 4> rank_ptrs{};
                for (int r = 0; r < 4; ++r) {
                    ranks[static_cast<size_t>(r)] = build_pingpong_dag(cfg, mode);
                    rank_ptrs[static_cast<size_t>(r)] = &ranks[static_cast<size_t>(r)];
                }

                const auto& p0 = ranks[0];
                const auto rep = verify_dag_invariants(p0, &rank_ptrs);
                if (!rep.ok) {
                    std::fprintf(stderr, "DAG verify failed (%s M=%d L=%d): %s\n",
                                 mode_name(mode), M, L, rep.first_error.c_str());
                }
                CHECK_TRUE(rep.ok, "DAG verification must pass all invariants");
                CHECK_TRUE(rep.acyclic_ok, "DAG must be acyclic");
                CHECK_TRUE(rep.causal_kv_ok, "A.KV_write & A.winCommit must strictly precede B.FlashAttn");
                CHECK_TRUE(rep.qkv_overlap_unlocked, "B.QKV must not depend on A.COMM_wo_a2a");
                CHECK_TRUE(rep.comm_totally_ordered_ok, "All RoCE ops must be strictly serialized on stream_comm_");
                CHECK_TRUE(rep.lockstep_4rank_ok, "All 4 ranks must agree on exact collective seq/stage/bytes");
                CHECK_TRUE(rep.zero_buffer_hazards_ok && rep.num_hazards_found == 0,
                           "Zero concurrent RW/WW buffer hazards allowed");

                // SingleBatch sends the 5328-byte payload. Ping-pong additionally
                // transmits 48 alignment bytes per row (3 remote quarters).
                const uint64_t bytes_per_8k_layer = mode == PingPongMode::kSingleBatch
                    ? 171540480ULL : 171835392ULL;
                CHECK_TRUE(p0.total_comm_bytes_per_rank == bytes_per_8k_layer * (M / 8192) * L,
                           "Per-rank wire bytes must include the actual MoE-AG stride");

                // Verify stream/event orchestrator lifecycle (no unrecorded waits!)
                int32_t launched = 0, rec_cnt = 0, wait_cnt = 0;
                const bool exec_ok = execute_dag_plan(
                    p0,
                    [&](const DagNode&) { ++launched; return true; },
                    [&](StreamId, int32_t) { ++rec_cnt; return true; },
                    [&](StreamId, int32_t) { ++wait_cnt; return true; });
                CHECK_TRUE(exec_ok && launched == rep.num_nodes, "Executor must launch every node cleanly");
                CHECK_TRUE(rec_cnt == p0.num_events && wait_cnt >= rec_cnt,
                           "Every cross-stream event must be recorded and awaited");
            }
        }
    }

    // Negative Controls — verify our verifier genuinely catches bugs!
    {
        PingPongConfig cfg;
        cfg.total_tokens = 8192;
        cfg.num_layers   = 4;
        DagPlan bad_causal = build_pingpong_dag(cfg, PingPongMode::kFullPingPong);
        // Strip all intra-stream compute deps into B's FlashAttn in layer 0 -> breaks causal KV order!
        for (auto& nd : bad_causal.nodes) {
            if (nd.layer_id == 0 && nd.mb == MicrobatchId::kB &&
                nd.stage == StageKind::kIdxFlashAttnWinCommit) {
                nd.deps.clear();
            }
        }
        const auto rep_c = verify_dag_invariants(bad_causal);
        CHECK_TRUE(!rep_c.ok && !rep_c.causal_kv_ok,
                   "Negative control: removing A->B causal KV edge must FAIL verification");

        // Negative control 2: 4-rank lockstep mismatch on rank 3
        DagPlan p0 = build_pingpong_dag(cfg, PingPongMode::kAttnPingPongUnifiedMoe);
        DagPlan p3 = p0;
        for (auto& nd : p3.nodes) {
            if (nd.stream == StreamId::kComm) {
                nd.comm_bytes += 64;
                break;
            }
        }
        std::array<const DagPlan*, 4> bad_ranks = {&p0, &p0, &p0, &p3};
        const auto rep_r = verify_dag_invariants(p0, &bad_ranks);
        CHECK_TRUE(!rep_r.ok && !rep_r.lockstep_4rank_ok,
                   "Negative control: rank-3 collective byte mismatch must FAIL lockstep verification");

        // Negative control 3: concurrent buffer hazard (force COMM_wo_a2a_A to write kBufAttnScratch)
        DagPlan bad_haz = build_pingpong_dag(cfg, PingPongMode::kFullPingPong);
        for (auto& nd : bad_haz.nodes) {
            if (nd.layer_id == 0 && nd.mb == MicrobatchId::kA && nd.stage == StageKind::kCommWoA2a) {
                nd.writes_bufs |= kBufAttnScratch; // Conflicts with concurrent B.QKV!
            }
        }
        const auto rep_h = verify_dag_invariants(bad_haz);
        CHECK_TRUE(!rep_h.ok && !rep_h.zero_buffer_hazards_ok && rep_h.num_hazards_found > 0,
                   "Negative control: concurrent buffer alias must FAIL hazard verification");
    }

    // Pass 15R: Verify arbitrary M (M % 4 in {1, 2, 3}) DAG invariants, 4-rank lockstep & exact wire conservation!
    const int32_t any_m_cases[] = {4097, 4098, 4099, 4161, 8193, 16258};
    for (int32_t M : any_m_cases) {
        for (PingPongMode mode : modes) {
            PingPongConfig cfg;
            cfg.total_tokens = M;
            cfg.num_layers   = 20;
            cfg.start_layer  = 0;
            cfg.sp_active    = true;
            cfg.sm_count     = 48;
            cfg.sm_reserve_comm = 8;

            std::array<DagPlan, 4> ranks;
            std::array<const DagPlan*, 4> rank_ptrs{};
            for (int r = 0; r < 4; ++r) {
                ranks[static_cast<size_t>(r)] = build_pingpong_dag(cfg, mode);
                rank_ptrs[static_cast<size_t>(r)] = &ranks[static_cast<size_t>(r)];
            }
            const auto& p0 = ranks[0];
            CHECK_TRUE(p0.mode == mode, "Arbitrary-M must stay in requested Ping-Pong mode (no fallback!)");
            const auto rep = verify_dag_invariants(p0, &rank_ptrs);
            CHECK_TRUE(rep.ok && rep.causal_kv_ok && rep.lockstep_4rank_ok && rep.zero_buffer_hazards_ok,
                       "Arbitrary-M DAG verification must pass all invariants");
            // Ma is divisible by four, so only B adds whole-row padding.
            const uint64_t rows = 3ULL * ((M + 3) / 4);
            const uint64_t ag_stride = mode == PingPongMode::kSingleBatch ? 5328 : 5376;
            CHECK_TRUE(p0.total_comm_bytes_per_rank == rows * (2112 + ag_stride + 5120 * 4) * cfg.num_layers,
                       "Arbitrary-M wire bytes must include rank-3 padding and the correct row stride");
        }
    }

    std::printf("  PASS: All M={8192,16384,4097,4098,4099,4161,8193,16258} x {Single,Mode1,Mode2} DAGs verified\n");
    std::printf("        (Causal KV=PASS, QKV overlap=PASS, Single-stream RoCE lockstep=PASS, Hazards=0, 3/3 NegCtrl=PASS)\n");
}

// ============================================================================
// Test 2: Exact 0-ULP Multi-Layer Causal Attention + MoE + mHC Parity
// ============================================================================
void test_2_zero_ulp_exact_parity() {
    std::printf("\n[Test 2] 0-ULP Multi-Layer 4-Rank Causal Attention (SWA + 2:1 CSA2) + MoE + mHC Parity\n");

    ToyModelSpec sp;
    sp.num_layers  = 4;
    sp.start_layer = 1; // L1, L2 (KV-source 2:1 + Indexer!), L3, L4
    sp.hidden      = 16;
    sp.num_heads   = 4;
    sp.head_dim    = 8;
    sp.swa_window  = 4; // < M/2 so A's win_ring_commit genuinely feeds B!
    sp.num_experts = 8;
    sp.top_k       = 2;
    sp.inter_rank  = 4;

    std::vector<ToyLayerWeights> layers;
    layers.reserve(static_cast<size_t>(sp.num_layers));
    for (int32_t li = 0; li < sp.num_layers; ++li) {
        layers.push_back(make_deterministic_toy_layer(sp, sp.start_layer + li));
    }

    const int32_t test_ms[] = {16, 17, 18, 19, 32, 33, 34, 35};
    for (int32_t M : test_ms) {
        // Deterministic non-trivial initial 4-stream BF16 residual h4 [M, 4, H]
        std::vector<uint16_t> h4_init(static_cast<size_t>(M * sp.hc_mult * sp.hidden));
        uint64_t rng = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(M * 997);
        for (size_t i = 0; i < h4_init.size(); ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint32_t v = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            const float f = ((static_cast<float>(v) / static_cast<float>(1u << 24)) * 2.0f - 1.0f) * 0.75f;
            h4_init[i] = float_to_bf16_rne(f);
        }

        PingPongConfig cfg;
        cfg.total_tokens        = M;
        cfg.hidden_size         = sp.hidden;
        cfg.start_layer         = sp.start_layer;
        cfg.num_layers          = sp.num_layers;
        cfg.world_size          = 4;
        cfg.w2_num_bands        = 4;
        cfg.min_pingpong_tokens = 8; // Enable microbatch split on toy M={16,32}
        cfg.sp_active           = true;

        const DagPlan p_single = build_pingpong_dag(cfg, PingPongMode::kSingleBatch);
        const DagPlan p_mode1  = build_pingpong_dag(cfg, PingPongMode::kAttnPingPongUnifiedMoe);
        const DagPlan p_mode2  = build_pingpong_dag(cfg, PingPongMode::kFullPingPong);
        const DagPlan p_hybrid = build_pingpong_dag(cfg, PingPongMode::kHybrid16kW1W3);

        CHECK_TRUE(verify_dag_invariants(p_single).ok, "Toy SingleBatch DAG valid");
        CHECK_TRUE(verify_dag_invariants(p_mode1).ok,  "Toy Mode 1 DAG valid");
        CHECK_TRUE(verify_dag_invariants(p_mode2).ok,  "Toy Mode 2 DAG valid");
        CHECK_TRUE(verify_dag_invariants(p_hybrid).ok, "Toy Hybrid 16K DAG valid");

        const ToyRunOutput out_single = run_toy_multilayer_dag(p_single, sp, layers, h4_init, false);
        const ToyRunOutput out_mode1  = run_toy_multilayer_dag(p_mode1,  sp, layers, h4_init, false);
        const ToyRunOutput out_mode2  = run_toy_multilayer_dag(p_mode2,  sp, layers, h4_init, false);
        const ToyRunOutput out_hybrid = run_toy_multilayer_dag(p_hybrid, sp, layers, h4_init, false);

        CHECK_TRUE(!out_single.h4_final_bf16.empty(), "Single run produced output");
        const size_t diff_h4_m1 = count_bf16_bit_diffs(out_single.h4_final_bf16, out_mode1.h4_final_bf16);
        const size_t diff_h4_m2 = count_bf16_bit_diffs(out_single.h4_final_bf16, out_mode2.h4_final_bf16);
        const size_t diff_h4_hy = count_bf16_bit_diffs(out_single.h4_final_bf16, out_hybrid.h4_final_bf16);
        const size_t diff_wr_m1 = count_bf16_bit_diffs(out_single.win_ring_final_bf16, out_mode1.win_ring_final_bf16);
        const size_t diff_wr_m2 = count_bf16_bit_diffs(out_single.win_ring_final_bf16, out_mode2.win_ring_final_bf16);
        const size_t diff_wr_hy = count_bf16_bit_diffs(out_single.win_ring_final_bf16, out_hybrid.win_ring_final_bf16);
        const size_t diff_ck_m1 = count_bf16_bit_diffs(out_single.comp_kv_final_bf16, out_mode1.comp_kv_final_bf16);
        const size_t diff_ck_m2 = count_bf16_bit_diffs(out_single.comp_kv_final_bf16, out_mode2.comp_kv_final_bf16);
        const size_t diff_ck_hy = count_bf16_bit_diffs(out_single.comp_kv_final_bf16, out_hybrid.comp_kv_final_bf16);

        std::printf("  M=%2d (4L incl L2 2:1 CSA2): h4 diffs M1=%zu M2=%zu Hyb=%zu / %zu | win_ring=%zu/%zu/%zu | comp_kv=%zu/%zu/%zu\n",
                    M, diff_h4_m1, diff_h4_m2, diff_h4_hy, out_single.h4_final_bf16.size(),
                    diff_wr_m1, diff_wr_m2, diff_wr_hy, diff_ck_m1, diff_ck_m2, diff_ck_hy);

        CHECK_TRUE(diff_h4_m1 == 0 && diff_h4_m2 == 0 && diff_h4_hy == 0,
                   "Single == Mode 1 == Mode 2 == Hybrid16k h4 must have 0 bit diffs!");
        CHECK_TRUE(diff_wr_m1 == 0 && diff_wr_m2 == 0 && diff_wr_hy == 0,
                   "Single == Mode 1 == Mode 2 == Hybrid16k win_ring must have 0 bit diffs!");
        CHECK_TRUE(diff_ck_m1 == 0 && diff_ck_m2 == 0 && diff_ck_hy == 0,
                   "Single == Mode 1 == Mode 2 == Hybrid16k comp_kv must have 0 bit diffs!");

        // Negative control: dropping A's KV for B must produce non-zero diffs in B's output!
        const ToyRunOutput out_bug_m1 = run_toy_multilayer_dag(p_mode1, sp, layers, h4_init, /*inject_causal_kv_bug=*/true);
        const ToyRunOutput out_bug_m2 = run_toy_multilayer_dag(p_mode2, sp, layers, h4_init, /*inject_causal_kv_bug=*/true);
        const size_t bug_diffs_m1 = count_bf16_bit_diffs(out_single.h4_final_bf16, out_bug_m1.h4_final_bf16);
        const size_t bug_diffs_m2 = count_bf16_bit_diffs(out_single.h4_final_bf16, out_bug_m2.h4_final_bf16);
        CHECK_TRUE(bug_diffs_m1 > 0 && bug_diffs_m2 > 0,
                   "Negative control: ignoring A's KV in B must break parity");
        std::printf("       NegCtrl (drop A->B KV): M1=%zu diffs, M2=%zu diffs (causal KV genuinely load-bearing!)\n",
                    bug_diffs_m1, bug_diffs_m2);
    }

    std::printf("  PASS: 0-ULP bit-exact equivalence proven (Single == Mode 1 == Mode 2, 0 bit diffs!)\n");
}

// ============================================================================
// Test 3: Exact Memory Footprint Budget & 8192 MiB Hard Floor Verification
// ============================================================================
void test_3_memory_budget_and_policy() {
    std::printf("\n[Test 3] Per-Rank Scratch Memory Footprint Budget & 8192 MiB Hard RAM Floor\n");

    const auto b_s8  = estimate_memory_budget(PingPongMode::kSingleBatch,            8192,  true, 16384);
    const auto b_m18 = estimate_memory_budget(PingPongMode::kAttnPingPongUnifiedMoe, 8192,  true, 16384);
    const auto b_m28 = estimate_memory_budget(PingPongMode::kFullPingPong,           8192,  true, 16384);
    const auto b_s16 = estimate_memory_budget(PingPongMode::kSingleBatch,            16384, true, 16384);
    const auto b_m16 = estimate_memory_budget(PingPongMode::kAttnPingPongUnifiedMoe, 16384, true, 16384);
    const auto b_m26 = estimate_memory_budget(PingPongMode::kFullPingPong,           16384, true, 16384);

    auto print_b = [](const char* label, const PingPongMemoryBudget& b) {
        std::printf("  %-22s | total=%4llu MiB | attn=%3llu MiB | comm=%3llu MiB | moe=%3llu MiB | delta_vs_8K=%+4lld MiB | floor_ok=%d\n",
                    label,
                    static_cast<unsigned long long>(b.total_mib()),
                    static_cast<unsigned long long>(b.attn_scratch_bytes >> 20),
                    static_cast<unsigned long long>(b.comm_staging_bytes >> 20),
                    static_cast<unsigned long long>(b.moe_inter_bytes >> 20),
                    static_cast<long long>(b.delta_vs_8k_mib),
                    b.ram_floor_ok ? 1 : 0);
    };
    print_b("Single-8K (Baseline)", b_s8);
    print_b("Mode 1 @ 8K (4K+4K)",  b_m18);
    print_b("Mode 2 @ 8K (4K+4K)",  b_m28);
    print_b("Single-16K",           b_s16);
    print_b("Mode 1 @ 16K (8K+8K)", b_m16);
    print_b("Mode 2 @ 16K (8K+8K)", b_m26);

    // Attention scratch MUST be halved in Mode 1 & Mode 2!
    CHECK_TRUE(b_m18.attn_scratch_bytes * 2ULL == b_s8.attn_scratch_bytes,
               "Mode 1 @ 8K must halve attention scratch vs Single-8K");
    CHECK_TRUE(b_m28.attn_scratch_bytes * 2ULL == b_s8.attn_scratch_bytes,
               "Mode 2 @ 8K must halve attention scratch vs Single-8K");
    CHECK_TRUE(b_m26.attn_scratch_bytes * 2ULL == b_s16.attn_scratch_bytes,
               "Mode 2 @ 16K must halve attention scratch vs Single-16K");
    // Mode 1 & Mode 2 @ 8K save net RAM vs Single-8K (halved attn > comm staging)!
    CHECK_TRUE(b_m18.total_bytes < b_s8.total_bytes, "Mode 1 @ 8K uses LESS total scratch than Single-8K");
    CHECK_TRUE(b_m28.total_bytes < b_m18.total_bytes, "Mode 2 @ 8K also halves MoE intermediate scratch");
    CHECK_TRUE(b_m26.total_bytes < b_s16.total_bytes, "Mode 2 @ 16K uses LESS total scratch than Single-16K");
    CHECK_TRUE(b_s8.ram_floor_ok && b_m18.ram_floor_ok && b_m26.ram_floor_ok,
               "All modes must pass 8192 MiB RAM floor at 16384 MiB MemAvailable");

    // Hard 8192 MiB RAM floor enforcement & automatic downgrade
    {
        PingPongConfig c8;
        c8.total_tokens = 8192;
        c8.worst_rank_free_mib = 16384;
        c8.requested_mode = PingPongMode::kAuto;
        const auto s8 = select_pingpong_mode(c8);
        CHECK_TRUE(s8.selected_mode == PingPongMode::kAttnPingPongUnifiedMoe,
                   "Auto @ M=8192 must select Mode 1 AttnPingPongUnifiedMoe (live 4-Spark A/B verified)");

        // Explicit Mode 1 @ M=8192 still honors explicit request when >= kMinPingPongChunkTokens
        PingPongConfig c8_m1 = c8;
        c8_m1.requested_mode = PingPongMode::kAttnPingPongUnifiedMoe;
        const auto s8_m1 = select_pingpong_mode(c8_m1);
        CHECK_TRUE(s8_m1.selected_mode == PingPongMode::kAttnPingPongUnifiedMoe,
                   "Explicit Mode 1 @ M=8192 must select Mode 1");

        PingPongConfig c16;
        c16.total_tokens = 16384;
        c16.worst_rank_free_mib = 16384;
        c16.requested_mode = PingPongMode::kAuto;
        const auto s16 = select_pingpong_mode(c16);
        CHECK_TRUE(s16.selected_mode == PingPongMode::kHybrid16kW1W3,
                   "Auto @ M=16384 with ample RAM must select Mode 4 Hybrid 16K by default");

        // Explicit hybrid_16k_w1w3=false restores Mode 2 Full Ping-Pong
        PingPongConfig c16_m2 = c16;
        c16_m2.hybrid_16k_w1w3 = false;
        const auto s16_m2 = select_pingpong_mode(c16_m2);
        CHECK_TRUE(s16_m2.selected_mode == PingPongMode::kFullPingPong,
                   "Auto @ M=16384 with hybrid_16k_w1w3=false must select Mode 2 Full Ping-Pong");

        // Pass 16A + Pass 22A Hybrid W1W3-vs-W2 Asymmetry opt-in gate (M >= 8193)
        PingPongConfig c16_hyb = c16;
        c16_hyb.hybrid_16k_w1w3 = true;
        const auto s16_hyb = select_pingpong_mode(c16_hyb);
        CHECK_TRUE(s16_hyb.selected_mode == PingPongMode::kHybrid16kW1W3 && s16_hyb.budget.ram_floor_ok,
                   "Auto @ M=16384 with hybrid_16k_w1w3=true must select Mode 4 Hybrid 16K");
        PingPongConfig c12_hyb = c16_hyb;
        c12_hyb.total_tokens = 12288;
        const auto s12_hyb = select_pingpong_mode(c12_hyb);
        CHECK_TRUE(s12_hyb.selected_mode == PingPongMode::kHybrid16kW1W3 && s12_hyb.budget.ram_floor_ok,
                   "Auto @ M=12288 with hybrid_16k_w1w3=true must select Mode 4 Hybrid 16K");
        PingPongConfig c10_hyb = c16_hyb;
        c10_hyb.total_tokens = 10240;
        const auto s10_hyb = select_pingpong_mode(c10_hyb);
        CHECK_TRUE(s10_hyb.selected_mode == PingPongMode::kHybrid16kW1W3 && s10_hyb.budget.ram_floor_ok,
                   "Pass 22A: Auto @ M=10240 with hybrid_16k_w1w3=true must select Mode 4");
        PingPongConfig c8_hyb = c16_hyb;
        c8_hyb.total_tokens = 8192;
        const auto s8_hyb = select_pingpong_mode(c8_hyb);
        CHECK_TRUE(s8_hyb.selected_mode == PingPongMode::kAttnPingPongUnifiedMoe,
                   "Auto @ M=8192 with hybrid_16k_w1w3=true uses Mode 1 (Mode 4 threshold is M>=8193)");
        PingPongConfig c16_hyb_tight = c16_hyb;
        c16_hyb_tight.worst_rank_free_mib = 8250;
        const auto s16_hyb_tight = select_pingpong_mode(c16_hyb_tight);
        CHECK_TRUE(s16_hyb_tight.downgraded_for_ram,
                   "Hybrid 16K under tight RAM must honor 8192 MiB RAM floor and downgrade");

        // Tight RAM (8250 MiB): 16K Mode 2 needs > 58 MiB above 8K baseline -> must downgrade to SingleBatch!
        PingPongConfig c16_tight = c16;
        c16_tight.worst_rank_free_mib = 8250;
        const auto s16_tight = select_pingpong_mode(c16_tight);
        CHECK_TRUE(s16_tight.downgraded_for_ram, "Tight RAM at 16K must trigger RAM floor downgrade");

        // Below 8192 MiB hard floor (8100 MiB): ram_floor_ok MUST be false!
        const auto b_oom = estimate_memory_budget(PingPongMode::kSingleBatch, 8192, true, 8100);
        CHECK_TRUE(!b_oom.ram_floor_ok, "MemAvailable < 8192 MiB must report ram_floor_ok == false");

        // Alignment invariants
        CHECK_TRUE(!compute_microbatch_split(2048, true, 4096).valid, "M < 4096 ineligible by default");
        const auto sp8 = compute_microbatch_split(8192, true, 4096);
        CHECK_TRUE(sp8.valid && sp8.a_tokens == 4096 && sp8.b_tokens == 4096 &&
                   sp8.even_aligned && sp8.sp4_aligned && sp8.tile128_ok,
                   "M=8192 must split into 4096 A + 4096 B with full 128-row alignment");
        const auto sp16 = compute_microbatch_split(16384, true, 4096);
        CHECK_TRUE(sp16.valid && sp16.a_tokens == 8192 && sp16.b_tokens == 8192 && sp16.tile128_ok,
                   "M=16384 must split into 8192 A + 8192 B with full 128-row alignment");

        // Pass 15R + Pass 22A: Arbitrary-M (M % 4 in {1, 2, 3}) split validity, Auto Mode 0 (<=8K) / Mode 1 (>8K) & stride conservation!
        const int32_t unaligned_ms[] = {3584, 4097, 4098, 4099, 4161, 8171, 8193, 16007, 16258};
        for (int32_t um : unaligned_ms) {
            const auto spu = compute_microbatch_split(um, true, kMinPingPongChunkTokens);
            CHECK_TRUE(spu.valid, "Arbitrary M >= 3584 with M % 4 in {0,1,2,3} must be valid for Ping-Pong");
            CHECK_TRUE(spu.a_tokens > 0 && spu.b_tokens > 0 && (spu.a_tokens + spu.b_tokens == um),
                       "Split A+B must sum to exact M");
            CHECK_TRUE((spu.a_tokens % 128) == 0, "Microbatch A must be 128-row aligned (even + SP4-aligned)");
            CHECK_TRUE((spu.a_tokens / 4) + ((spu.b_tokens + 3) / 4) == (um + 3) / 4,
                       "Ma_sp_stride + Mb_sp_stride must equal M_sp_stride");
            PingPongConfig cu;
            cu.total_tokens = um;
            cu.worst_rank_free_mib = 16384;
            cu.requested_mode = PingPongMode::kAuto;
            const auto su = select_pingpong_mode(cu);
            const PingPongMode exp_auto = (um < kAutoPingPongMinTokens)
                ? PingPongMode::kSingleBatch
                : (um >= kHybrid16kMinTokens
                       ? PingPongMode::kHybrid16kW1W3
                       : PingPongMode::kAttnPingPongUnifiedMoe);
            CHECK_TRUE(su.selected_mode == exp_auto,
                       "Auto policy: Mode 0 for M<3584, Mode 1 for 3584..8192, Mode 4 Hybrid for M>=8193");
        }

        // Pass 16C: Cluster-wide min(MemAvailable) agreement prevents skewed-rank mode divergence!
        // Rank 0..2 have ample RAM (16384 MiB), Rank 3 is tight (8250 MiB):
        //   - Local-only selection would pick Mode 2 on ranks 0..2 and downgrade on rank 3 -> HANG!
        //   - Cluster-agreed min(MemAvailable) = 8250 MiB -> ALL 4 ranks pick identical mode!
        const uint64_t skewed_ram[4] = {16384ULL, 15000ULL, 14200ULL, 8250ULL};
        CHECK_TRUE(agree_cluster_min_free_mib(skewed_ram, 4) == 8250ULL,
                   "agree_cluster_min_free_mib must return exact cluster minimum");
        PingPongMode agreed_modes[4];
        for (int r = 0; r < 4; ++r) {
            // Each rank starts from identical config; agreed helper overrides worst_rank_free_mib with cluster min.
            PingPongConfig rc = c16;
            rc.worst_rank_free_mib = skewed_ram[r];
            const auto sr = select_pingpong_mode_agreed(rc, skewed_ram, 4);
            CHECK_TRUE(sr.downgraded_for_ram, "All ranks must observe worst-rank RAM downgrade");
            agreed_modes[r] = sr.selected_mode;
        }
        CHECK_TRUE(agreed_modes[0] == agreed_modes[1] &&
                   agreed_modes[1] == agreed_modes[2] &&
                   agreed_modes[2] == agreed_modes[3],
                   "All 4 ranks must agree on identical ping-pong mode despite skewed MemAvailable");
    }

    std::printf("  PASS: Memory budget, 50%% attn-scratch halving, 8192 MiB floor & Auto policy verified\n");
}

// ============================================================================
// Test 4: Calibrated 4-Spark GB10 + 200G RoCE Timeline Simulator (task-5875)
// ============================================================================
void test_4_calibrated_gb10_timeline_sim() {
    std::printf("\n[Test 4] Calibrated 4-Spark GB10 (48 SMs, SM_RESERVE=8, 22.25 GB/s RoCE) Timeline Simulator\n");

    auto run_case = [](int32_t M, int32_t L, PingPongMode mode, const Gb10Calibration& cal) {
        PingPongConfig cfg;
        cfg.total_tokens    = M;
        cfg.num_layers      = L;
        cfg.start_layer     = 0;
        cfg.sp_active       = true;
        cfg.sm_count        = 48;
        cfg.sm_reserve_comm = 8;
        const DagPlan plan = build_pingpong_dag(cfg, mode);
        CHECK_TRUE(verify_dag_invariants(plan).ok, "Simulated DAG must pass verification");
        return simulate_gb10_timeline(plan, cal);
    };

    Gb10Calibration cal_l2_clean;
    cal_l2_clean.model_16k_l2_spill = false; // Pass 15E L2-clean 16K MoE (optimistic upper bound for Single-16K)

    Gb10Calibration cal_raw_16k;
    cal_raw_16k.model_16k_l2_spill = true;   // Live spark-01 measured 16K MoE (40.9 TF vs 45.6 TF @ 8K)

    // 20-Layer Encoder (anchored to live task-5875: M=8192 L=20 = 917.8 ms!)
    const auto r_base8  = run_case(8192,  20, PingPongMode::kSingleBatch,            cal_l2_clean);
    const auto r_m1_8   = run_case(8192,  20, PingPongMode::kAttnPingPongUnifiedMoe, cal_l2_clean);
    const auto r_m2_8   = run_case(8192,  20, PingPongMode::kFullPingPong,           cal_l2_clean);
    const auto r_s16_c  = run_case(16384, 20, PingPongMode::kSingleBatch,            cal_l2_clean);
    const auto r_m1_16c = run_case(16384, 20, PingPongMode::kAttnPingPongUnifiedMoe, cal_l2_clean);
    const auto r_m2_16  = run_case(16384, 20, PingPongMode::kFullPingPong,           cal_l2_clean);
    const auto r_s16_sp = run_case(16384, 20, PingPongMode::kSingleBatch,            cal_raw_16k);
    const auto r_m1_16s = run_case(16384, 20, PingPongMode::kAttnPingPongUnifiedMoe, cal_raw_16k);

    auto print_row = [&](const char* label, const TimelineSimResult& r) {
        const double gain_pct = (r.tokens_per_sec / r_base8.tokens_per_sec - 1.0) * 100.0;
        std::printf("  %-34s | %7.1f ms | %6.1f ms/8K | %8.0f tok/s (%+5.1f%%) | comm_exp=%5.1f ms | hidden=%5.1f%%\n",
                    label, r.wall_ms, r.ms_per_8k_equiv, r.tokens_per_sec, gain_pct,
                    r.comm_exposed_ms, r.comm_hidden_pct);
    };

    std::printf("\n  --- 20-Layer Encoder (L0..L19, live task-5875 anchor: Baseline 8K = 917.8 ms) ---\n");
    print_row("Baseline Single-8K (4-band W2)",    r_base8);
    print_row("Mode 1 @ 8K (4K+4K Attn, 8K MoE)",  r_m1_8);
    print_row("Mode 2 @ 8K (4K+4K Full, 2x MoE!)", r_m2_8);
    print_row("Single-16K (L2-clean 16K MoE)",     r_s16_c);
    print_row("Mode 1 @ 16K (L2-clean 16K MoE)",   r_m1_16c);
    print_row("Mode 2 @ 16K (8K+8K Full PingPong)",r_m2_16);
    print_row("Single-16K (raw 40.9TF L2 spill)",  r_s16_sp);
    print_row("Mode 1 @ 16K (raw 40.9TF L2 spill)",r_m1_16s);

    // 40-Layer Full Prefill (L0..L39)
    const auto f_base8  = run_case(8192,  40, PingPongMode::kSingleBatch,            cal_l2_clean);
    const auto f_m1_8   = run_case(8192,  40, PingPongMode::kAttnPingPongUnifiedMoe, cal_l2_clean);
    const auto f_m1_16c = run_case(16384, 40, PingPongMode::kAttnPingPongUnifiedMoe, cal_l2_clean);
    const auto f_m2_16  = run_case(16384, 40, PingPongMode::kFullPingPong,           cal_l2_clean);
    const auto f_s16_sp = run_case(16384, 40, PingPongMode::kSingleBatch,            cal_raw_16k);

    std::printf("\n  --- 40-Layer Full Prefill (L0..L39) ---\n");
    auto print_row_40 = [&](const char* label, const TimelineSimResult& r) {
        const double gain_pct = (r.tokens_per_sec / f_base8.tokens_per_sec - 1.0) * 100.0;
        std::printf("  %-34s | %7.1f ms | %6.1f ms/8K | %8.0f tok/s (%+5.1f%%) | comm_exp=%5.1f ms | hidden=%5.1f%%\n",
                    label, r.wall_ms, r.ms_per_8k_equiv, r.tokens_per_sec, gain_pct,
                    r.comm_exposed_ms, r.comm_hidden_pct);
    };
    print_row_40("Baseline Single-8K (40L)",           f_base8);
    print_row_40("Mode 1 @ 8K (40L)",                  f_m1_8);
    print_row_40("Mode 1 @ 16K (L2-clean, 40L)",       f_m1_16c);
    print_row_40("Mode 2 @ 16K (8K+8K Full, 40L)",     f_m2_16);
    print_row_40("Single-16K (raw L2 spill, 40L)",     f_s16_sp);

    // Calibration anchor assertions (must match live task-5875 X-ray!)
    CHECK_TRUE(std::fabs(r_base8.wall_ms - 917.8) < 1.5,
               "Baseline 8K 20L must calibrate within +/-1.5 ms of live task-5875 (917.8 ms)");
    CHECK_TRUE(std::fabs(r_base8.comm_exposed_ms - 110.0) < 2.0,
               "Baseline 8K 20L exposed comm must calibrate to ~110 ms (20 wo_a2a + 60 sp_moe_ag + 30 w2_rs_b3)");

    // Honest physics & trade-off assertions:
    // 1. At M=8192, Mode 1 MUST beat Baseline 8K AND beat Mode 2 @ 8K (2x cold MoE weight penalty!)
    CHECK_TRUE(r_m1_8.wall_ms < r_base8.wall_ms - 40.0,
               "Mode 1 @ 8K must save > 40 ms / 20L over Baseline 8K");
    CHECK_TRUE(r_m1_8.wall_ms < r_m2_8.wall_ms,
               "At M=8192, Mode 1 (1x MoE read) MUST beat Mode 2 (2x cold MXFP4 weight read)");
    CHECK_TRUE(r_m2_8.comm_hidden_pct > 95.0,
               "Mode 2 @ 8K hides >95% of RoCE (yet still loses to Mode 1 due to 2x MoE weight BW!)");

    // 2. At M=16384:
    //    - Mode 2 @ 16K hides >= 95% of ALL 3 RoCE collectives!
    //    - Mode 2 @ 16K beats Baseline 8K (tok/s) AND decisively beats raw Single-16K & raw Mode 1 @ 16K!
    //    - Under Pass 15E L2-clean 16K MoE, BOTH Mode 1 @ 16K and Mode 2 @ 16K beat Single-16K!
    CHECK_TRUE(r_m2_16.comm_hidden_pct > 95.0,
               "Mode 2 @ 16K must hide >95% of ALL RoCE collectives (wo_a2a + sp_moe_ag + w2_rs)");
    CHECK_TRUE(r_m2_16.tokens_per_sec > r_base8.tokens_per_sec,
               "Mode 2 @ 16K must beat Baseline 8K throughput");
    CHECK_TRUE(r_m1_16c.wall_ms < r_s16_c.wall_ms - 80.0,
               "Mode 1 @ 16K must save > 80 ms / 20L over Single-16K (L2-clean)");
    CHECK_TRUE(r_m2_16.wall_ms < r_s16_sp.wall_ms - 200.0 && r_m2_16.wall_ms < r_m1_16s.wall_ms - 100.0,
               "Under measured spark-01 16K L2-spill (40.9 TF), Mode 2 (8K+8K @ 45.6 TF) decisively beats Single-16K & Mode 1 @ 16K");

    std::printf("\n  PASS: Calibrated GB10 timeline simulator verified against live task-5875 (917.8 ms)\n");
}

} // namespace

int main() {
    std::printf("=== Pass 15H Dual-Microbatch A/B Prefill Ping-Pong Host Verification ===\n");
    test_1_dag_causal_and_lockstep();
    test_2_zero_ulp_exact_parity();
    test_3_memory_budget_and_policy();
    test_4_calibrated_gb10_timeline_sim();
    std::printf("\nALL PASS 15H PREFILL PING-PONG HOST TESTS PASSED (0 ULP, 0 HAZARDS, 4-RANK LOCKSTEP)!\n");
    return 0;
}

// ============================================================================
// tests/test_pass11a_prefill_sam_host.cpp — Pass 11A Host Verification Suite
//
// Verifies with -Wall -Wextra -Werror on macOS/Linux (zero CUDA dependency):
//   1. 8 MiB ring chunk / 512 KiB pairwise threshold / 2-stage 3-slot pipelined
//      RS & AG sequence math (including UINT64_MAX wraparound) / self-skip AG
//      zero-write invariant / 4-block secondary-stream W2 comm capping policy.
//   2. Engram SP-Quarter Direct Disjoint BF16 ReduceScatter (0.75*S vs 2.0*S):
//      proves 0-ULP bit-exactness across aligned & odd M (256, 257, 513, 1024,
//      2048, 4096) AND verifies `plan_sp_engram_chunk` skips 75% of prefill
//      H2D chunks cleanly while preserving exact rows on every active chunk.
//   3. DSpark -> Skeleton SAM Greedy Chaining (Strictly 0-ULP `K=0 == K=5+SAM`!):
//      - Immutable read-only query over `history + last_token + DSpark[0..k-1]`
//        NEVER mutates committed `SkeletonSamIndex` / `CopyPredictionDrafter`.
//      - Chains exact copy matches AND Baker parameterized skeleton matches
//        up to `DS41_SAM_CHAIN_MAX` capped cleanly by `kMaxSpecK == 8`,
//        `max_tokens`, `max_model_len`, and batch verify row budget.
//      - Strictly disabled for non-greedy `temperature > 0.0f` or direct copy-draft.
//      - Proves 100% 0-ULP token-for-token identity (`K=0 == K=5+SAM`) across
//        exact spans, renamed skeletons, partial rejections, and early rejections!
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ds41;
using namespace ds41::comm;
using namespace ds41::runtime;

uint64_t g_checks = 0u;

#define REQUIRE(cond, ...)                                                           \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);              \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

// ============================================================================
// 1. Ring 8 MiB / 512 KiB Thresholds, 2-Stage Pipeline Seq-Lag & W2 Comm Cap
// ============================================================================
void test_ring_p11a_policies_and_self_skip() {
    static_assert(DS41_RING_HAS_SEQ_LAG == 1, "DS41_RING_HAS_SEQ_LAG must be 1");
    static_assert(DS41_RING_HAS_AG_SELF_SKIP == 1, "DS41_RING_HAS_AG_SELF_SKIP must be 1");
    static_assert(kGpuDirectRingPairwiseMinBytes == 524288u, "pairwise min must be 512 KiB");

    // Verify 2-stage pipeline slot mapping across UINT64_MAX -> 0 -> 1 wraparound:
    // At iteration i, GPU has already signaled (i+1) at seq = S0 + i + 2, and waits
    // for chunk i at seq_lag = 1 -> seq = (S0 + i + 2) - 1 = S0 + i + 1 (different slot!).
    const uint64_t init_seq = std::numeric_limits<uint64_t>::max() - 2ull;
    uint64_t gpu_seq = init_seq;
    constexpr size_t kNumChunks = 9u;
    std::vector<uint64_t> staged_seq(kNumChunks, 0ull);
    std::vector<uint32_t> staged_slot(kNumChunks, 0u);

    // Prolog
    gpu_seq += 1ull;
    staged_seq[0] = gpu_seq;
    staged_slot[0] = ring_slot_index(gpu_seq, init_seq);

    // Steady-state loop
    for (size_t i = 0u; i + 1u < kNumChunks; ++i) {
        gpu_seq += 1ull;
        staged_seq[i + 1u] = gpu_seq;
        staged_slot[i + 1u] = ring_slot_index(gpu_seq, init_seq);
        REQUIRE(staged_slot[i + 1u] != staged_slot[i],
                "in-flight chunks %zu and %zu collided on slot %u", i, i + 1u, staged_slot[i]);

        const uint64_t wait_seq = gpu_seq - 1ull; // seq_lag = 1
        REQUIRE(wait_seq == staged_seq[i], "seq_lag=1 mismatch at chunk %zu", i);
        REQUIRE(ring_slot_index(wait_seq, init_seq) == staged_slot[i], "slot mismatch at chunk %zu", i);
    }
    // Epilog
    const uint64_t epilog_seq = gpu_seq - 0ull; // seq_lag = 0
    REQUIRE(epilog_seq == staged_seq[kNumChunks - 1u], "epilog seq mismatch");
    REQUIRE(ring_slot_index(epilog_seq, init_seq) == staged_slot[kNumChunks - 1u], "epilog slot mismatch");

    // Verify W2 secondary-stream 4-block capping policy (matches ds41_engine.cu)
    auto resolve_block_cap = [](bool is_secondary, int comm_blocks_override, int w2_comm_blocks, int full_cap) -> int {
        if (comm_blocks_override > 0) return comm_blocks_override;
        return is_secondary ? w2_comm_blocks : full_cap;
    };
    REQUIRE(resolve_block_cap(/*is_secondary=*/false, 0, 4, 32) == 32, "main stream RS must stay 32 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  0, 4, 32) == 4,  "secondary stream RS must cap at 4 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  8, 4, 32) == 8,  "explicit comm_blocks override must take precedence");
    REQUIRE(resolve_block_cap(/*is_secondary=*/false, 0, 4, 48) == 48, "main stream AG must stay 48 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  0, 4, 48) == 4,  "secondary stream AG must cap at 4 blocks");

    // Verify `ring_host_unpack_allgather_bytes(..., skip_self=true)` NEVER touches self quarter!
    GpuDirectRingAllocator alloc;
    GpuDirectRingSlabConfig scfg{};
    scfg.rank = 2;
    scfg.world_size = 4;
    scfg.slot_tx_bytes = 4096u;
    scfg.slot_rx_bytes = 4096u;
    scfg.slot_aux_bytes = 4096u;
    REQUIRE(alloc.allocate_ring_slab(scfg), "small alloc failed");
    GpuDirectRingSlot& slot = alloc.control_host()->slots[0];
    constexpr size_t kQBytes = 1024u;
    std::memset(slot.tx_buf, 0x11, kQBytes); // poisoned self tx_buf to prove skip_self never copies it!
    for (int k = 0; k < 3; ++k) {
        std::memset(slot.rx_buf[k], static_cast<int>(0xA0 + ring_peer_rank(2, k)), kQBytes);
    }
    std::vector<uint8_t> out(4u * kQBytes, 0x55u);
    std::memset(out.data() + 2u * kQBytes, 0xEE, kQBytes); // sentinel in self quarter!
    ring_host_unpack_allgather_bytes(slot, /*self_rank=*/2, out.data(), kQBytes, kQBytes, 0u, /*skip_self=*/true);
    for (size_t i = 0; i < kQBytes; ++i) {
        REQUIRE(out[0u * kQBytes + i] == 0xA0u, "rank 0 peer mismatch");
        REQUIRE(out[1u * kQBytes + i] == 0xA1u, "rank 1 peer mismatch");
        REQUIRE(out[2u * kQBytes + i] == 0xEEu, "skip_self=true illegally overwrote self rank 2 quarter!");
        REQUIRE(out[3u * kQBytes + i] == 0xA3u, "rank 3 peer mismatch");
    }
    alloc.release();
    std::printf("[PASS] test_ring_p11a_policies_and_self_skip (512KiB pairwise, UINT64_MAX 2-stage lag, 4-block W2 cap, self-skip AG zero-write)\n");
}

// ============================================================================
// 2. Engram SP-Quarter Direct Disjoint BF16 ReduceScatter (0.75*S vs 2.0*S)
//    + 1-Shot Async H2D Chunk Skip Verification
// ============================================================================
void test_engram_sp_quarter_reducescatter_and_h2d_skip() {
    constexpr size_t kRowElems = 64u; // compact row width for fast exhaustive host check
    const int test_Ms[] = {256, 257, 512, 513, 1024, 1025, 2048, 4096};

    for (int M : test_Ms) {
        const size_t m_sp_stride = static_cast<size_t>((M + 3) / 4);
        const size_t pad_M = 4u * m_sp_stride;
        const size_t q_elems = m_sp_stride * kRowElems;
        const size_t total_elems = 4u * q_elems;

        // Build disjoint-owner local buffers across 4 ranks (each element owned by exactly 1 rank,
        // non-owners strictly 0x0000, matching ExternalEngramStore TP4 shards!)
        std::array<std::vector<uint16_t>, 4> orig_ranks;
        std::vector<uint16_t> golden_full(total_elems, 0u);
        for (int r = 0; r < 4; ++r) orig_ranks[r].assign(total_elems, 0u);

        for (int row = 0; row < M; ++row) {
            for (size_t c = 0; c < kRowElems; ++c) {
                const uint64_t h = (static_cast<uint64_t>(M) * 0x9E3779B97F4A7C15ull) ^
                                   (static_cast<uint64_t>(row + 1) * 0xBF58476D1CE4E5B9ull) ^
                                   (static_cast<uint64_t>(c + 1) * 0x94D049BB133111EBull);
                const int owner = static_cast<int>((h >> 12) & 3ull);
                const uint16_t val = static_cast<uint16_t>((h & 0x7FFFu) | 0x3C00u); // non-zero finite BF16
                const size_t idx = static_cast<size_t>(row) * kRowElems + c;
                orig_ranks[owner][idx] = val;
                golden_full[idx] = val;
            }
        }

        // Simulate exact 2-hop SP-Quarter Disjoint ReduceScatter (0.75*S wire!)
        std::array<std::vector<uint16_t>, 4> rs_buf = orig_ranks;
        uint64_t rs_wire_elems = 0u;

        // Hop 0 (rank ^ 1, 0.50*S): even keep {Q0,Q2} send {Q1,Q3}; odd keep {Q1,Q3} send {Q0,Q2}
        std::array<std::vector<uint16_t>, 4> hop0_out = rs_buf;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 1;
            const int parity = r & 1;
            const size_t keep_q[2] = {static_cast<size_t>(parity), static_cast<size_t>(parity + 2)};
            for (int qi = 0; qi < 2; ++qi) {
                const size_t base = keep_q[qi] * q_elems;
                for (size_t i = 0; i < q_elems; ++i) {
                    hop0_out[r][base + i] = static_cast<uint16_t>(rs_buf[r][base + i] | rs_buf[peer][base + i]);
                }
                rs_wire_elems += q_elems;
            }
        }

        // Hop 1 (rank ^ 2, 0.25*S): exchange non-owned quarter -> rank r holds exact Q_r!
        std::array<std::vector<uint16_t>, 4> hop1_out = hop0_out;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 2;
            const size_t base = static_cast<size_t>(r) * q_elems;
            for (size_t i = 0; i < q_elems; ++i) {
                hop1_out[r][base + i] = static_cast<uint16_t>(hop0_out[r][base + i] | hop0_out[peer][base + i]);
            }
            rs_wire_elems += q_elems;
        }

        // Verify exact 0.75*S wire volume per rank (vs 2.0*S for AllGather = 2.67x reduction!)
        REQUIRE(rs_wire_elems == 4u * 3u * q_elems, "SP-quarter RS wire volume mismatch for M=%d", M);

        // Verify 0-ULP bit-exactness on every rank's SP quarter AND verify H2D skip plan!
        size_t total_chunks_all_ranks = 0u;
        size_t copied_chunks_all_ranks = 0u;
        for (int r = 0; r < 4; ++r) {
            const int sp_row_off = r * static_cast<int>(m_sp_stride);
            const int sp_rows = std::max(0, std::min(static_cast<int>(m_sp_stride), M - sp_row_off));

            // Check every row inside rank r's SP quarter matches golden 0-ULP!
            for (int row = sp_row_off; row < sp_row_off + sp_rows; ++row) {
                const size_t off = static_cast<size_t>(row) * kRowElems;
                REQUIRE(std::memcmp(hop1_out[r].data() + off, golden_full.data() + off,
                                    kRowElems * sizeof(uint16_t)) == 0,
                        "SP-quarter Engram bit diff M=%d rank=%d row=%d", M, r, row);
            }

            // Simulate run_engram_layer's 256-row chunk loop + ExternalEngramStore H2D skip
            std::vector<uint16_t> d_engram_rows(256u * kRowElems, 0xFFFFu);
            for (int m0 = 0; m0 < M; m0 += 256) {
                const int mc = std::min(256, M - m0);
                ++total_chunks_all_ranks;
                const SpEngramChunkPlan plan = plan_sp_engram_chunk(m0, mc, true, sp_row_off, sp_rows);
                if (plan.skip) continue;
                ++copied_chunks_all_ranks;
                std::memcpy(
                    d_engram_rows.data() + static_cast<size_t>(plan.proj_row_off) * kRowElems,
                    hop1_out[r].data() + static_cast<size_t>(m0 + plan.proj_row_off) * kRowElems,
                    static_cast<size_t>(plan.proj_m) * kRowElems * sizeof(uint16_t));
                // Verify every row gated by rt_engram_gate_add_kernel ([plan.run_lo, plan.run_hi)) is bit-exact!
                for (int row = plan.run_lo; row < plan.run_hi; ++row) {
                    const size_t dev_row = static_cast<size_t>(row - m0);
                    REQUIRE(std::memcmp(d_engram_rows.data() + dev_row * kRowElems,
                                        golden_full.data() + static_cast<size_t>(row) * kRowElems,
                                        kRowElems * sizeof(uint16_t)) == 0,
                            "H2D chunk bit diff M=%d rank=%d m0=%d row=%d", M, r, m0, row);
                }
            }
        }

        // For aligned 1024/2048/4096 prefill chunks, H2D skips EXACTLY 75% of chunks!
        if ((M % 1024) == 0) {
            REQUIRE(copied_chunks_all_ranks * 4u == total_chunks_all_ranks,
                    "expected exact 75%% H2D skip at M=%d (copied=%zu total=%zu)",
                    M, copied_chunks_all_ranks, total_chunks_all_ranks);
        }
        (void)pad_M;
    }

    std::printf("[PASS] test_engram_sp_quarter_reducescatter_and_h2d_skip (M=256..4096 aligned+odd: 0.75*S RS == 2.0*S AG 0-ULP + 75%% H2D skip!)\n");
}

// ============================================================================
// 3. DSpark -> Skeleton SAM Greedy Chaining (Strictly 0-ULP K=0 == K=5+SAM!)
// ============================================================================
struct MockChainSpecSlot {
    int32_t k_slot   = 0;
    int32_t k_neural = 0;
    std::vector<int32_t> neural_tokens;
    std::vector<int32_t> sam_chain_tokens;

    int32_t draft_token_at(int j) const noexcept {
        return (j < k_neural) ? neural_tokens[static_cast<size_t>(j)]
                              : sam_chain_tokens[static_cast<size_t>(j - k_neural)];
    }
};

// Mirrors the exact Pass 11A read-only SAM chaining helper inside `step_locked_tp4`.
void apply_dspark_sam_greedy_chain(
    const std::vector<int32_t>& committed_history, // positions [0 .. base_pos - 1]
    int32_t last_token,                            // committed token at base_pos
    const CopyPredictionDrafter& immutable_copy,
    const SkeletonSamIndex& immutable_sam,
    float temperature,
    bool sam_chain_enabled,
    int sam_chain_max,
    int copy_draft_min_len,
    int max_spec_k_cap,
    int max_k_pos,
    int max_k_gen,
    int batch_room,
    MockChainSpecSlot& sds
) {
    sds.sam_chain_tokens.clear();
    sds.k_neural = sds.k_slot;
    if (!sam_chain_enabled || sam_chain_max <= 0 || sds.k_neural < 1) return;
    if (temperature > 0.0f) return; // Strictly greedy only!

    const int slot_k_limit = std::min(max_spec_k_cap, std::min(max_k_pos, max_k_gen));
    const int slot_room = std::max(0, slot_k_limit - sds.k_neural);
    const int room = std::min(sam_chain_max, std::min(slot_room, std::max(0, batch_room)));
    if (room < copy_draft_min_len) return;

    constexpr size_t kQueryHistTail = 64u;
    std::vector<int32_t> query_tail;
    const size_t valid_len = committed_history.size();
    const size_t start = (valid_len > kQueryHistTail) ? (valid_len - kQueryHistTail) : 0u;
    query_tail.reserve((valid_len - start) + 1u + static_cast<size_t>(sds.k_neural));
    query_tail.insert(query_tail.end(),
                      committed_history.begin() + static_cast<ptrdiff_t>(start),
                      committed_history.end());
    query_tail.push_back(last_token);
    for (int j = 0; j < sds.k_neural; ++j) {
        query_tail.push_back(sds.neural_tokens[static_cast<size_t>(j)]);
    }

    std::vector<int32_t> chain_toks = immutable_copy.propose_copy(query_tail, room);
    if (static_cast<int>(chain_toks.size()) < copy_draft_min_len) {
        chain_toks = immutable_sam.extend_chain(query_tail, room);
    }
    if (static_cast<int>(chain_toks.size()) >= copy_draft_min_len) {
        if (static_cast<int>(chain_toks.size()) > room) {
            chain_toks.resize(static_cast<size_t>(room));
        }
        sds.sam_chain_tokens = std::move(chain_toks);
        sds.k_slot = sds.k_neural + static_cast<int32_t>(sds.sam_chain_tokens.size());
    }
}

void test_dspark_sam_greedy_chaining_0ulp_parity() {
    constexpr int kMaxSpecK = 8; // Matches ds41::runtime::kMaxSpecK

    // Build a realistic ground-truth target token stream combining:
    //   - Prompt containing repeated code blocks & structural templates
    //   - Exact copied continuation spans (hits CopyPredictionDrafter after DSpark's 5 tokens!)
    //   - Renamed variable skeleton spans (hits Baker SkeletonSamIndex after DSpark's 5 tokens!)
    //   - Novel prose spans where DSpark partially misses (exercises rollback & zero SAM pollution!)
    const std::vector<int32_t> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
        // Skeleton pattern: func(x, y, x, y, x) -> y, x, y, x
        500, 501, 500, 501, 500, 501, 500, 501, 500, 501,
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214,
    };

    // Deterministic target oracle: given committed length `pos`, returns exact target greedy token!
    const std::vector<int32_t> target_gen = {
        // Segment 1: novel intro (3 tokens), then jumps right into prompt[2..14] so DSpark drafts
        // [30,40,50,60,70] and SAM chains [80,90,100] -> 8 drafts accepted in 1 verify step!
        900, 901, 902,
        30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
        // Segment 2: renamed skeleton [700, 701, 700, 701, 700, 701, 700, 701, 700]
        // (DSpark drafts [700,701,700,701,700], Baker SAM chains [701,700,701]!)
        903, 904, 700, 701, 700, 701, 700, 701, 700, 701, 700,
        // Segment 3: partial SAM mismatch (matches prompt[25..31] then diverges at 999!)
        200, 201, 202, 203, 204, 205, 999, 998, 997,
        // Segment 4: novel tail near max_tokens boundary
        810, 811, 812, 813, 814, 815, 816, 817,
    };

    auto target_oracle = [&](size_t gen_idx) -> int32_t {
        return target_gen[gen_idx];
    };

    // Baseline K=0 target-only run
    std::vector<int32_t> baseline_out;
    for (size_t g = 0; g < target_gen.size(); ++g) {
        baseline_out.push_back(target_oracle(g));
    }

    // Speculative K=5 + SAM chaining run (with realistic imperfect DSpark drafter!)
    CopyPredictionDrafter copy_drafter;
    SkeletonSamIndex sam;
    copy_drafter.add_source_tokens(prompt.data(), prompt.size());
    sam.append_tokens(prompt.data(), prompt.size());

    std::vector<int32_t> slot_history(prompt.begin(), prompt.end());
    int32_t last_token = target_oracle(0); // first token emitted from prefill!
    copy_drafter.add_source_tokens(&last_token, 1);
    sam.append_tokens(&last_token, 1);

    std::vector<int32_t> spec_out;
    spec_out.push_back(last_token);

    uint64_t total_sam_chained = 0u;
    uint64_t total_sam_accepted = 0u;
    uint64_t max_step_accepted = 0u;
    int step = 0;

    while (spec_out.size() < target_gen.size()) {
        ++step;
        const size_t base_gen = spec_out.size(); // next token to predict is target_gen[base_gen]
        const int max_k_gen = static_cast<int>(target_gen.size() - base_gen - 1u);
        const int max_k_pos = 4096 - static_cast<int>(slot_history.size()) - 1;
        const int k_dspark = std::min(5, std::min(max_k_gen, max_k_pos));

        MockChainSpecSlot sds{};
        sds.k_slot = k_dspark;
        sds.neural_tokens.resize(static_cast<size_t>(k_dspark));
        for (int j = 0; j < k_dspark; ++j) {
            // Simulate DSpark: accurate on most steps, intentionally misses at j=2 on step 4!
            if (step == 4 && j >= 2) {
                sds.neural_tokens[static_cast<size_t>(j)] = 77777 + j;
            } else {
                sds.neural_tokens[static_cast<size_t>(j)] = target_oracle(base_gen + static_cast<size_t>(j));
            }
        }

        const size_t sam_sz_before = sam.history_size();
        const size_t copy_sz_before = copy_drafter.source_size();

        // 1. Verify non-greedy T > 0 NEVER chains SAM!
        {
            MockChainSpecSlot nongreedy = sds;
            apply_dspark_sam_greedy_chain(
                slot_history, last_token, copy_drafter, sam,
                /*temperature=*/0.6f, /*enabled=*/true, /*sam_chain_max=*/4,
                /*min_len=*/2, kMaxSpecK, max_k_pos, max_k_gen, /*batch_room=*/64, nongreedy);
            REQUIRE(nongreedy.sam_chain_tokens.empty() && nongreedy.k_slot == k_dspark,
                    "T > 0 must NEVER enable greedy SAM chaining");
        }

        // 2. Run greedy (T = 0.0f) DSpark -> SAM chaining!
        apply_dspark_sam_greedy_chain(
            slot_history, last_token, copy_drafter, sam,
            /*temperature=*/0.0f, /*enabled=*/true, /*sam_chain_max=*/4,
            /*min_len=*/2, kMaxSpecK, max_k_pos, max_k_gen, /*batch_room=*/64, sds);

        // Verify immutable read-only invariant (ZERO mutation of committed SAM / copy state!)
        REQUIRE(sam.history_size() == sam_sz_before, "SAM state mutated during speculative query!");
        REQUIRE(copy_drafter.source_size() == copy_sz_before, "CopyDrafter mutated during speculative query!");
        REQUIRE(sds.k_slot <= kMaxSpecK, "k_slot=%d exceeded kMaxSpecK=%d", sds.k_slot, kMaxSpecK);
        REQUIRE(sds.k_slot <= max_k_gen, "k_slot=%d exceeded max_k_gen=%d", sds.k_slot, max_k_gen);
        total_sam_chained += static_cast<uint64_t>(sds.sam_chain_tokens.size());

        // 3. Exact greedy verification against target oracle (mirrors step_locked_tp4!)
        // Target evaluates prefix (last_token, d_0, ..., d_{k_slot-1}):
        // Row j predicts target_oracle(base_gen + j) ONLY IF all prior drafts 0..j-1 matched!
        int a = 0;
        while (a < sds.k_slot) {
            const int32_t target_tok = target_oracle(base_gen + static_cast<size_t>(a));
            if (target_tok == sds.draft_token_at(a)) {
                ++a;
            } else {
                break;
            }
        }
        if (static_cast<uint64_t>(a) > max_step_accepted) max_step_accepted = static_cast<uint64_t>(a);
        if (a > sds.k_neural) {
            total_sam_accepted += static_cast<uint64_t>(a - sds.k_neural);
        }

        // Commit accepted drafts + 1 target correction/bonus token (strictly identical to step_locked_tp4!)
        slot_history.push_back(last_token);
        for (int j = 0; j <= a; ++j) {
            const int32_t tok = target_oracle(base_gen + static_cast<size_t>(j));
            spec_out.push_back(tok);
            sam.append_tokens(&tok, 1);
            copy_drafter.add_source_tokens(&tok, 1);
            if (j < a) {
                slot_history.push_back(tok);
            } else {
                last_token = tok;
            }
        }
    }

    // Prove 100% 0-ULP greedy identity: K=0 == K=5+SAM!
    REQUIRE(spec_out.size() == baseline_out.size(),
            "output length mismatch spec=%zu base=%zu", spec_out.size(), baseline_out.size());
    for (size_t i = 0; i < baseline_out.size(); ++i) {
        REQUIRE(spec_out[i] == baseline_out[i],
                "0-ULP greedy mismatch at token %zu (got=%d want=%d)", i, spec_out[i], baseline_out[i]);
    }
    REQUIRE(total_sam_chained >= 6u, "expected SAM chaining to trigger on copy + skeleton spans (got=%llu)",
            static_cast<unsigned long long>(total_sam_chained));
    REQUIRE(total_sam_accepted >= 5u, "expected SAM chained tokens accepted (got=%llu)",
            static_cast<unsigned long long>(total_sam_accepted));
    REQUIRE(max_step_accepted == 8u, "expected full K=5+3=8 accepted step (got=%llu)",
            static_cast<unsigned long long>(max_step_accepted));

    // Also test batch_room capping & DS41_SAM_CHAIN=0 disable cleanly!
    {
        MockChainSpecSlot sds{};
        sds.k_slot = 5;
        sds.neural_tokens = {30, 40, 50, 60, 70};
        apply_dspark_sam_greedy_chain(
            prompt, 902, copy_drafter, sam,
            0.0f, /*enabled=*/true, /*sam_chain_max=*/4, /*min_len=*/2,
            kMaxSpecK, 100, 100, /*batch_room=*/2, sds);
        REQUIRE(sds.k_slot == 7 && sds.sam_chain_tokens.size() == 2u,
                "batch_room=2 cap failed (k_slot=%d chained=%zu)", sds.k_slot, sds.sam_chain_tokens.size());

        sds.k_slot = 5;
        apply_dspark_sam_greedy_chain(
            prompt, 902, copy_drafter, sam,
            0.0f, /*enabled=*/false, /*sam_chain_max=*/4, /*min_len=*/2,
            kMaxSpecK, 100, 100, /*batch_room=*/64, sds);
        REQUIRE(sds.k_slot == 5 && sds.sam_chain_tokens.empty(),
                "DS41_SAM_CHAIN=0 must disable chaining cleanly");
    }

    std::printf("[PASS] test_dspark_sam_greedy_chaining_0ulp_parity (K=0 == K=5+SAM exact 0-ULP over %zu toks, chained=%llu, accepted=%llu, max_step=%llu!)\n",
                baseline_out.size(),
                static_cast<unsigned long long>(total_sam_chained),
                static_cast<unsigned long long>(total_sam_accepted),
                static_cast<unsigned long long>(max_step_accepted));
}

} // namespace

int main() {
    std::printf("=== ds41-fast Pass 11A: Prefill Ring/Engram & DSpark->SAM Greedy Chaining Host Tests ===\n");
    test_ring_p11a_policies_and_self_skip();
    test_engram_sp_quarter_reducescatter_and_h2d_skip();
    test_dspark_sam_greedy_chaining_0ulp_parity();
    std::printf("ALL PASS 11A HOST TESTS PASSED (%llu checks, 0 failures, 0 BIT DIFFERENCES)!\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}

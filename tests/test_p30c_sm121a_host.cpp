#include "ds41_block_verify.hpp"
#include "ds41_p20bd_l2pf_router.hpp"
#include "ds41_predraft_compact_p27d.hpp"
#include "ds41_prefill_w1w3_p24d.cuh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

namespace {

void check_work(const std::vector<int32_t>& counts, int width) {
    using namespace ds41::prefill_w1w3_p24d;
    const int experts = static_cast<int>(counts.size());
    const int nt = compute_n_tiles_192(width);
    std::vector<int32_t> offs(experts + 1);
    std::partial_sum(counts.begin(), counts.end(), offs.begin() + 1);

    // Independent canonical (expert, N, M) enumeration. Comparing in order
    // also catches permutations, including nonadjacent repetitions of a group.
    std::vector<std::tuple<int, int, int>> expected;
    int groups = 0;
    for (int e = 0; e < experts; ++e) {
        if (counts[e] > 0) groups += nt;
        for (int n = 0; n < nt; ++n)
            for (int m = 0; m < counts[e]; m += 96)
                expected.emplace_back(e, n, m);
    }
    for (bool reuse : {false, true}) {
        const int cap = reuse ? experts * nt :
            compute_max_work_items((offs.back() + ds41::kTopK - 1) / ds41::kTopK, width, experts);
        std::vector<P24dWorkItem> items(cap + 1);
        items[cap].m_off = -99;
        const int work = build_work_96(offs.data(), experts, nt, cap, reuse, items.data());
        assert(work == (reuse ? groups : static_cast<int>(expected.size())));
        assert(items[cap].m_off == -99);
        size_t seen = 0;
        for (int w = 0; w < work; ++w) {
            const auto it = items[w];
            assert(it.ei < experts && it.nt < nt);
            const int rows = counts[it.ei];
            int iterations = 0;
            for (P24dMTiles tile(it, rows); tile.m_off < rows; tile.advance()) {
                assert(seen < expected.size());
                assert(expected[seen] == std::make_tuple(it.ei, it.nt, tile.m_off));
                const bool more = tile.m_off + 96 < rows;
                assert(tile.has_next() == (reuse && more));
                assert(tile.evict_last() == (reuse ? more : rows > 96));
                ++iterations;
                ++seen;
            }
            assert(iterations == (reuse ? (rows + 95) / 96 : 1));
        }
        assert(seen == expected.size());
    }
}

void test_worklist() {
    using namespace ds41::prefill_w1w3_p24d;
    unsetenv("DS41_P24D_MTILE_REUSE");
    assert(!env_p24d_mtile_reuse());
    setenv("DS41_P24D_MTILE_REUSE", "0", 1);
    assert(!env_p24d_mtile_reuse());
    setenv("DS41_P24D_MTILE_REUSE", "1", 1);
    assert(env_p24d_mtile_reuse());
    unsetenv("DS41_P24D_MTILE_REUSE");

    check_work({0, 1, 95, 96, 97, 0, 191, 192, 193, 288, 289}, 224);
    check_work({0, 0}, 192);
    std::mt19937 rng(0x30c);
    std::vector<double> weights(ds41::kNumRoutedExperts);
    for (size_t r = 0; r < weights.size(); ++r) weights[r] = 1.0 / (r + 1);
    std::discrete_distribution<int> zipf(weights.begin(), weights.end());
    for (int m : {4096, 8192, 16384}) {
        std::vector<int32_t> uniform(weights.size()), skew(weights.size());
        for (int i = 0; i < m * ds41::kTopK; ++i) {
            ++uniform[i % uniform.size()];
            ++skew[zipf(rng)];
        }
        for (int width : {512, 576}) {
            check_work(uniform, width);
            check_work(skew, width);
        }
    }
}

void test_dspark() {
    using namespace ds41::predraft_p27d;
    using namespace ds41::bverify;
    for (int b = 1; b <= 16; ++b) {
        for (int request : {0, 1, 2, 3, 4}) {
            for (auto policy : {SpecVerifyPolicy::Gumbel, SpecVerifyPolicy::C1Block,
                                SpecVerifyPolicy::Block, SpecVerifyPolicy::Token}) {
                const bool exact_bv = resolve_step_verify_mode(policy, b) != SpecVerifyMode::Gumbel;
                const int cap = resolve_c16_short_blk(b, request, exact_bv);
                const bool eligible = b >= 8 && (request == 2 || request == 3) &&
                    (policy == SpecVerifyPolicy::Gumbel || policy == SpecVerifyPolicy::C1Block);
                assert(cap == (eligible ? request : 0));
                std::vector<PreDraftSlotInput> slots(b);
                for (auto& s : slots) {
                    s.next_pos = 32;
                    s.max_model_len = 4096;
                    s.remaining_tokens = 20;
                    s.base_k_cap = 5;
                }
                PreDraftCompactionPlan plan;
                compute_predraft_compaction_plan(slots.data(), b, 5, true, false, exact_bv,
                                                 request, {}, plan);
                const int blk = resolve_dspark_body_blk(b, plan.max_k_eligible, false, cap, 2048);
                assert(plan.eligible_slots == b && plan.dspark_rows_after == b * blk);
                assert(blk == (eligible ? request : 5));
                for (int k = 1; k <= 8; ++k) {
                    assert(resolve_dspark_body_blk(b, k, true, cap, 2048) == 5);
                    const int body = resolve_dspark_body_blk(b, k, false, cap, 2048);
                    assert(body == (eligible && k <= request ? request : std::max(k, 5)));
                    if (exact_bv) assert(body == resolve_dspark_body_blk(1, k, false, 0, 2048));
                }
            }
        }
    }
    assert(resolve_dspark_body_blk(16, 2, false, 3, 32) == 2);
    assert(resolve_dspark_body_blk(16, 2, false, 0, 32) == 2);
}

void test_bulk() {
    using namespace ds41::p20bd;
    unsetenv("DS41_Z2B_BULK_L2_PREFETCH");
    assert(!env_z2b_bulk_l2_prefetch());
    for (const char* value : {"0", "2", "1x", ""}) {
        setenv("DS41_Z2B_BULK_L2_PREFETCH", value, 1);
        assert(!env_z2b_bulk_l2_prefetch());
    }
    setenv("DS41_Z2B_BULK_L2_PREFETCH", "1", 1);
    assert(env_z2b_bulk_l2_prefetch());
    unsetenv("DS41_Z2B_BULK_L2_PREFETCH");
    constexpr size_t chunk = 128u * 1024u, budget = 9u * 1024u * 1024u;
    assert(plan_z2b_bulk_span(0, budget).bytes == 0);
    assert(plan_z2b_bulk_span(UINTPTR_MAX - 31, 64).bytes == 0);
    assert(plan_z2b_bulk_span(16, SIZE_MAX).bytes == 0);
    assert(plan_z2b_bulk_span(16, budget).chunk_count() == 72);
    for (uintptr_t base = 4096; base < 4112; ++base) {
        for (size_t boundary : {size_t{0}, size_t{32}, chunk, chunk * 2, budget}) {
            for (int delta = -17; delta <= 17; ++delta) {
                if (!boundary && delta < 0) continue;
                const size_t bytes = boundary + delta;
                const auto span = plan_z2b_bulk_span(base, bytes);
                size_t covered = 0;
                for (size_t i = 0; i < span.chunk_count(); ++i) {
                    const size_t len = span.chunk_bytes(i);
                    const size_t offset = span.offset + i * chunk;
                    assert((base + offset) % 16 == 0 && len % 16 == 0);
                    assert(len > 0 && len <= chunk && offset + len <= bytes);
                    assert(offset == span.offset + covered);
                    covered += len;
                }
                const uintptr_t start = (base + 15) & ~uintptr_t{15};
                const uintptr_t end = (base + bytes) & ~uintptr_t{15};
                assert(covered == (end > start ? end - start : 0));
                assert(span.chunk_bytes(span.chunk_count()) == 0 && span.chunk_bytes(SIZE_MAX) == 0);
            }
        }
    }
    alignas(16) uint8_t buffers[128]{};
    const auto plan = plan_attn_window_l2pf_spans(buffers, 48, false, buffers + 48, 80, true, 97);
    assert(!plan.woa_is_z2b && plan.wob_is_z2b && plan.bytes1 == 49);
    assert(plan_z2b_bulk_span(reinterpret_cast<uintptr_t>(plan.ptr1), plan.bytes1).bytes == 48);
}

} // namespace

int main() {
    test_worklist();
    test_dspark();
    test_bulk();
    std::puts("[PASS] Pass 30C P24D grouping and eviction, DSpark BINV, Z2B bulk bounds");
}

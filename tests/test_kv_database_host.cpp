// ============================================================================
// tests/test_kv_database_host.cpp — Portable Host Unit Test for:
//   - Fable #D Breakthrough #3 + Astra #E §E9: ContentAddressedKvDb
//   - Astra #E §E10:                           SharedLoadFlashMlaPlanner
//   - Fable #D Breakthrough #4:                ShadowRerenderScheduler
//
// Build & run on macOS:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -fsanitize=address,undefined -Iinclude tests/test_kv_database_host.cpp -o build/test_kv_database_host && ./build/test_kv_database_host
//
// Build & run on spark-01 (aarch64 Linux):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG -Iinclude tests/test_kv_database_host.cpp -o build/test_kv_database_host && ./build/test_kv_database_host
// ============================================================================

#include "ds41_kv_database.hpp"
#include "ds41_kv_state.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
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

std::vector<int32_t> make_tokens(size_t count, int32_t seed_base, int32_t stride = 17) {
    std::vector<int32_t> toks(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t x = static_cast<uint64_t>(seed_base) +
                           static_cast<uint64_t>(i) * static_cast<uint64_t>(stride);
        toks[i] = static_cast<int32_t>((x * 2654435761ULL) % static_cast<uint64_t>(ds41::kVocabSize));
    }
    return toks;
}

uint64_t synthetic_chunk_digest(uint64_t ns_id, size_t chunk_idx, int32_t first_tok) {
    uint64_t z = ns_id ^ (static_cast<uint64_t>(chunk_idx) * 0x9E3779B97F4A7C15ULL) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(first_tok));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ============================================================================
// Test (a): 0-ULP Content-Addressed Prefix DAG, 890 B/tok/rank Math,
//           128-Row SWA Decoder Replay Boundary, and Namespace Isolation
// ============================================================================
void test_content_addressed_dag_and_namespace_isolation() {
    using Db = ds41::ContentAddressedKvDb;

    // 1. Verify exact DeepSeek-V4.1-Flash-1214 CED 20+20 memory constants.
    REQ_CHECK(Db::kChunkTokens == 128, "Canonical KV chunk boundary must be 128 (SWA-128)");
    REQ_CHECK(Db::kKvBytesPerTokenPerRank == 890ULL, "KV footprint must be exact 890 B/tok/rank");
    REQ_CHECK(Db::kChunkBytesPerRank == 113920ULL, "128-token chunk must be exact 113,920 B/rank");
    REQ_CHECK(Db::bytes_for_tokens_per_rank(1000000ULL) == 890000000ULL,
              "1M tokens must equal exact 890,000,000 B (~0.89 GB/rank)");
    const uint64_t ram_23gib = 23ULL * 1024ULL * 1024ULL * 1024ULL;
    const uint64_t cap_23gib_tokens = Db::estimated_token_capacity(ram_23gib);
    REQ_CHECK(cap_23gib_tokens >= 26000000ULL && cap_23gib_tokens <= 28000000ULL,
              "23 GiB RAM at 890 B/tok/rank must hold ~26-27.7M tokens");

    // 2. Verify chained 128-bit (Fnv64, SplitMix64) key determinism & avalanche.
    auto prompt_512 = make_tokens(512, 1001);
    const auto k0_a = ds41::compute_kv_chunk_key(ds41::kRootChunkKey, prompt_512.data(), 0ULL);
    const auto k0_b = ds41::compute_kv_chunk_key(ds41::kRootChunkKey, prompt_512.data(), 0ULL);
    REQ_CHECK(k0_a == k0_b && !k0_a.is_zero(), "ChunkKey128 must be deterministic and non-zero");

    auto prompt_512_mut = prompt_512;
    prompt_512_mut[7] ^= 1; // Flip 1 bit in chunk 0
    const auto k0_mut = ds41::compute_kv_chunk_key(ds41::kRootChunkKey, prompt_512_mut.data(), 0ULL);
    REQ_CHECK(k0_mut != k0_a && k0_mut.fnv_lo != k0_a.fnv_lo && k0_mut.sm_hi != k0_a.sm_hi,
              "1-bit token change must change both Fnv64 and SplitMix64 key lanes");

    // Chaining: chunk 1 has identical tokens, but mutated parent key must yield different chunk 1 key.
    const auto k1_orig = ds41::compute_kv_chunk_key(k0_a, prompt_512.data() + 128, 0ULL);
    const auto k1_mut  = ds41::compute_kv_chunk_key(k0_mut, prompt_512_mut.data() + 128, 0ULL);
    REQ_CHECK(k1_orig != k1_mut, "Parent hash change must cascade through chained prefix DAG");

    // Order sensitivity inside a chunk.
    auto prompt_swap = prompt_512;
    std::swap(prompt_swap[10], prompt_swap[11]);
    const auto k0_swap = ds41::compute_kv_chunk_key(ds41::kRootChunkKey, prompt_swap.data(), 0ULL);
    REQ_CHECK(k0_swap != k0_a, "Token permutation within chunk must produce a distinct key");

    // 3. Namespace isolation: Stock (0) vs GLP alpha=0.5 vs GLP alpha=1.0 on identical tokens!
    Db::Config cfg;
    cfg.ram_budget_bytes  = 64ULL * Db::kChunkBytesPerRank;
    cfg.nvme_budget_bytes = 0ULL;
    Db db(cfg);

    constexpr uint64_t kNsStock = ds41::kKvStockNamespaceId; // 0
    constexpr uint64_t kNsGlpA  = 0x9A7F123456789ABCULL;
    constexpr uint64_t kNsGlpB  = 0x9A7F123456789ABDULL;
    constexpr uint64_t kNsGlpUnpopulated = 0xDEADBEEF00001214ULL;

    std::vector<uint64_t> stock_digests(4), glp_a_digests(4), glp_b_digests(4);
    for (size_t c = 0; c < 4; ++c) {
        stock_digests[c] = synthetic_chunk_digest(kNsStock, c, prompt_512[c * 128]);
        glp_a_digests[c] = synthetic_chunk_digest(kNsGlpA, c, prompt_512[c * 128]);
        glp_b_digests[c] = synthetic_chunk_digest(kNsGlpB, c, prompt_512[c * 128]);
    }

    const auto ins_stock = db.insert_prefix(prompt_512, kNsStock, &stock_digests, false);
    const auto ins_glp_a = db.insert_prefix(prompt_512, kNsGlpA, &glp_a_digests, false);
    const auto ins_glp_b = db.insert_prefix(prompt_512, kNsGlpB, &glp_b_digests, false);

    REQ_CHECK(ins_stock.status == ds41::KvInsertStatus::kInserted && ins_stock.newly_inserted_chunks == 4,
              "Stock prefix insert must insert 4 chunks");
    REQ_CHECK(ins_glp_a.status == ds41::KvInsertStatus::kInserted && ins_glp_a.newly_inserted_chunks == 4,
              "GLP-A prefix insert must allocate 4 separate chunks");
    REQ_CHECK(ins_glp_b.status == ds41::KvInsertStatus::kInserted && ins_glp_b.newly_inserted_chunks == 4,
              "GLP-B prefix insert must allocate 4 separate chunks");
    REQ_CHECK(db.stats().ram_chunks == 12, "3 namespaces x 4 chunks must occupy 12 distinct RAM pages");

    // Verify all 12 physical RAM pages and keys are strictly disjoint across namespaces.
    std::unordered_set<ds41::PhysicalPageId> seen_pages;
    for (size_t c = 0; c < 4; ++c) {
        REQ_CHECK(ins_stock.chunk_keys[c] != ins_glp_a.chunk_keys[c],
                  "Stock and GLP-A chunk keys must never collide");
        REQ_CHECK(ins_glp_a.chunk_keys[c] != ins_glp_b.chunk_keys[c],
                  "Different GLP alpha namespaces must never collide");
        REQ_CHECK(seen_pages.insert(ins_stock.ram_page_ids[c]).second, "Unique stock RAM page");
        REQ_CHECK(seen_pages.insert(ins_glp_a.ram_page_ids[c]).second, "Unique GLP-A RAM page");
        REQ_CHECK(seen_pages.insert(ins_glp_b.ram_page_ids[c]).second, "Unique GLP-B RAM page");
    }

    // Match each namespace and check exact 0-ULP digest isolation + unpopulated namespace miss.
    const auto m_stock = db.match_prefix(prompt_512, kNsStock);
    const auto m_glp_a = db.match_prefix(prompt_512, kNsGlpA);
    const auto m_glp_u = db.match_prefix(prompt_512, kNsGlpUnpopulated);

    REQ_CHECK(m_stock.matched_chunks == 4 && m_stock.kv_payload_digests == stock_digests,
              "Stock match must return exact stock KV payload digests");
    REQ_CHECK(m_glp_a.matched_chunks == 4 && m_glp_a.kv_payload_digests == glp_a_digests,
              "GLP-A match must return exact GLP-A KV payload digests");
    REQ_CHECK(m_glp_u.matched_chunks == 0 && m_glp_u.swa_replay_row_count == 0 &&
                  m_glp_u.uncached_tail_tokens == 512,
              "Unpopulated GLP namespace must have 0 hits (strict isolation)");

    // 4. Exact 128-row decoder replay boundary tracking (exact multiple + unaligned tail).
    REQ_CHECK(m_stock.swa_replay_chunk_index == 3 &&
                  m_stock.swa_replay_start_token == 384 &&
                  m_stock.swa_replay_end_token == 512 &&
                  m_stock.swa_replay_row_count == 128 &&
                  m_stock.uncached_tail_tokens == 0 &&
                  m_stock.total_decoder_compute_rows == 128,
              "Exact 512-token match must track 128-row decoder replay at [384, 512)");

    auto prompt_555 = prompt_512;
    auto tail_43    = make_tokens(43, 9001);
    prompt_555.insert(prompt_555.end(), tail_43.begin(), tail_43.end());
    const auto m_555 = db.match_prefix(prompt_555, kNsStock);
    const int32_t expected_ced_replay = ds41::CedKvStateMachine::reuse_exact_replay_start(512, 2);
    REQ_CHECK(m_555.matched_chunks == 4 && m_555.matched_tokens == 512 &&
                  m_555.swa_replay_start_token == static_cast<size_t>(expected_ced_replay) &&
                  m_555.swa_replay_row_count == 128 &&
                  m_555.uncached_tail_tokens == 43 &&
                  m_555.total_decoder_compute_rows == 171 &&
                  m_555.kv_bytes_reused_per_rank == 512ULL * 890ULL,
              "555-token match must align SWA-128 replay with CedKvStateMachine and track 43 tail tokens");

    // 5. Prefix DAG branching shares ancestor physical pages & isolates divergent suffixes.
    auto branch_a = prompt_512;
    auto suf_a    = make_tokens(128, 3001);
    branch_a.insert(branch_a.end(), suf_a.begin(), suf_a.end());

    auto branch_b = prompt_512;
    auto suf_b    = make_tokens(128, 4001);
    branch_b.insert(branch_b.end(), suf_b.begin(), suf_b.end());

    const auto ins_ba = db.insert_prefix(branch_a, kNsStock);
    const auto ins_bb = db.insert_prefix(branch_b, kNsStock);
    REQ_CHECK(ins_ba.already_cached_chunks == 4 && ins_ba.newly_inserted_chunks == 1,
              "Branch A must reuse 4 cached parent chunks and insert 1 suffix chunk");
    REQ_CHECK(ins_bb.already_cached_chunks == 4 && ins_bb.newly_inserted_chunks == 1,
              "Branch B must reuse 4 cached parent chunks and insert 1 suffix chunk");
    for (size_t c = 0; c < 4; ++c) {
        REQ_CHECK(ins_ba.ram_page_ids[c] == ins_bb.ram_page_ids[c] &&
                      ins_ba.chunk_ids[c] == ins_bb.chunk_ids[c],
                  "Branches must share exact physical RAM pages for common prefix");
    }
    REQ_CHECK(ins_ba.ram_page_ids[4] != ins_bb.ram_page_ids[4],
              "Divergent branch suffixes must have distinct physical RAM pages");

    // 6. Fail-closed parent validation: missing parent & cross-namespace parent rejected.
    const ds41::ChunkKey128 bogus_parent{0x123456789ABCDEF0ULL, 0xFEDCBA9876543210ULL};
    const auto r_missing = db.insert_chunk(bogus_parent, suf_a.data(), kNsStock, 0ULL, false);
    REQ_CHECK(r_missing.status == ds41::KvInsertStatus::kMissingParent,
              "Chunk insert with missing parent key must fail closed with kMissingParent");
    const auto r_cross_ns = db.insert_chunk(ins_stock.chunk_keys[0], suf_a.data(), kNsGlpA, 0ULL, false);
    REQ_CHECK(r_cross_ns.status == ds41::KvInsertStatus::kMissingParent,
              "Chunk insert linking to parent in a different namespace must fail closed");
}

// ============================================================================
// Test (b): Refcount Pinning + Bounded LRU Eviction + Two-Tier RAM/NVMe
// ============================================================================
void test_pinning_bounded_lru_and_nvme_tier() {
    using Db = ds41::ContentAddressedKvDb;

    // 1. RAM-only bounded LRU with strict zero-eviction of active pinned pages.
    Db::Config ram_only_cfg;
    ram_only_cfg.ram_budget_bytes    = 4ULL * Db::kChunkBytesPerRank; // Exactly 4 RAM pages
    ram_only_cfg.nvme_budget_bytes   = 0ULL;
    ram_only_cfg.enable_nvme_demotion = false;
    Db ram_db(ram_only_cfg);

    REQ_CHECK(ram_db.max_ram_pages() == 4 && ram_db.max_nvme_pages() == 0,
              "RAM-only DB must compute exact 4-page cap");

    auto tok_a = make_tokens(128, 10);
    auto tok_b = make_tokens(128, 20);
    auto tok_c = make_tokens(128, 30);
    auto tok_d = make_tokens(128, 40);
    auto tok_e = make_tokens(128, 50);
    auto tok_f = make_tokens(128, 60);
    auto tok_g = make_tokens(128, 70);

    const auto ra = ram_db.insert_chunk(ds41::kRootChunkKey, tok_a.data(), 0ULL, 0xA1ULL, true);
    const auto rb = ram_db.insert_chunk(ds41::kRootChunkKey, tok_b.data(), 0ULL, 0xB1ULL, true);
    const auto rc = ram_db.insert_chunk(ds41::kRootChunkKey, tok_c.data(), 0ULL, 0xC1ULL, false);
    const auto rd = ram_db.insert_chunk(ds41::kRootChunkKey, tok_d.data(), 0ULL, 0xD1ULL, false);
    REQ_CHECK(ra.status == ds41::KvInsertStatus::kInserted &&
                  rb.status == ds41::KvInsertStatus::kInserted &&
                  rc.status == ds41::KvInsertStatus::kInserted &&
                  rd.status == ds41::KvInsertStatus::kInserted,
              "Initial 4 RAM inserts must succeed");
    // Double-pin A to verify multi-refcount safety.
    REQ_CHECK(ram_db.pin_chunk(ra.chunk_id), "Second pin on chunk A must increment refcount to 2");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id)->pin_count == 2u, "Chunk A pin_count must be 2");

    // Touch C so LRU order (MRU -> LRU) becomes: C, D, B, A (with D oldest unpinned!).
    // Actually note D was inserted after C, so before touching C order is D, C, B, A.
    // After touching C: C, D, B, A -> D is the oldest unpinned chunk!
    const auto mc = ram_db.match_prefix(tok_c, 0ULL);
    REQ_CHECK(mc.matched_chunks == 1, "Touch C must hit");

    // Insert E -> must evict D (NOT pinned A or B, and NOT more-recent C!).
    const auto re = ram_db.insert_chunk(ds41::kRootChunkKey, tok_e.data(), 0ULL, 0xE1ULL, true);
    REQ_CHECK(re.status == ds41::KvInsertStatus::kInserted, "Insert E must succeed by evicting LRU unpinned D");
    REQ_CHECK(ram_db.find_by_id(rd.chunk_id) == nullptr, "Chunk D must be evicted");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id) != nullptr &&
                  ram_db.find_by_id(rb.chunk_id) != nullptr &&
                  ram_db.find_by_id(rc.chunk_id) != nullptr,
              "Pinned A, B and MRU C must survive E insertion");
    REQ_CHECK(ram_db.stats().ram_used_bytes == 4ULL * Db::kChunkBytesPerRank &&
                  ram_db.stats().ram_evictions == 1ULL,
              "RAM byte budget must stay strictly capped with 1 eviction");

    // Unpin A once (refcount 2 -> 1): A is STILL pinned! Insert F -> must evict C.
    REQ_CHECK(ram_db.unpin_chunk(ra.chunk_id), "Unpin A once (2 -> 1)");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id)->pin_count == 1u, "Chunk A must still have pin_count 1");

    const auto rf = ram_db.insert_chunk(ds41::kRootChunkKey, tok_f.data(), 0ULL, 0xF1ULL, true);
    REQ_CHECK(rf.status == ds41::KvInsertStatus::kInserted, "Insert F must evict unpinned C");
    REQ_CHECK(ram_db.find_by_id(rc.chunk_id) == nullptr, "Chunk C must be evicted");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id) != nullptr, "Chunk A (pin_count=1) must NOT be evicted");

    // Now ALL 4 pages (A, B, E, F) are pinned -> inserting G MUST fail closed with zero eviction!
    REQ_CHECK(ram_db.stats().pinned_chunks == 4, "All 4 RAM chunks must be pinned");
    const auto rg_fail = ram_db.insert_chunk(ds41::kRootChunkKey, tok_g.data(), 0ULL, 0x71ULL, false);
    REQ_CHECK(rg_fail.status == ds41::KvInsertStatus::kOutOfMemory,
              "Insert must fail closed when all RAM pages are pinned (zero eviction of active pages)");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id) != nullptr &&
                  ram_db.find_by_id(rb.chunk_id) != nullptr &&
                  ram_db.find_by_id(re.chunk_id) != nullptr &&
                  ram_db.find_by_id(rf.chunk_id) != nullptr,
              "All 4 active pinned pages must remain intact after failed insert");

    // Unpin A (1 -> 0), retry G -> must succeed and reuse A's physical page slot in [0, 4).
    REQ_CHECK(ram_db.unpin_chunk(ra.chunk_id), "Final unpin on A (1 -> 0)");
    const auto rg_ok = ram_db.insert_chunk(ds41::kRootChunkKey, tok_g.data(), 0ULL, 0x71ULL, false);
    REQ_CHECK(rg_ok.status == ds41::KvInsertStatus::kInserted &&
                  rg_ok.ram_page_id >= 0 && rg_ok.ram_page_id < 4,
              "Insert G must succeed after unpinning A and reuse bounded physical page ID");
    REQ_CHECK(ram_db.find_by_id(ra.chunk_id) == nullptr, "Unpinned A must be evicted for G");

    // 2. Two-tier RAM + NVMe demotion & 1-for-1 full-tier swap promotion!
    Db::Config two_tier_cfg;
    two_tier_cfg.ram_budget_bytes     = 4ULL * Db::kChunkBytesPerRank; // 4 RAM pages
    two_tier_cfg.nvme_budget_bytes    = 4ULL * Db::kChunkBytesPerRank; // 4 NVMe slots
    two_tier_cfg.enable_nvme_demotion = true;
    Db tier_db(two_tier_cfg);

    auto p_512 = make_tokens(512, 5000);
    std::vector<uint64_t> p_digests = {0x111ULL, 0x222ULL, 0x333ULL, 0x444ULL};
    const auto ins_p = tier_db.insert_prefix(p_512, 0ULL, &p_digests, /*pin_on_insert=*/false);
    REQ_CHECK(ins_p.newly_inserted_chunks == 4, "Insert 4-chunk prefix P into RAM");

    // Pin P0 and P1 (active request holds 256-tok prefix); P2 and P3 stay unpinned.
    REQ_CHECK(tier_db.pin_chunk(ins_p.chunk_ids[0]) && tier_db.pin_chunk(ins_p.chunk_ids[1]),
              "Pin P0 and P1");

    // Insert 4-chunk prefix Q (only 2 unpinned RAM slots free -> P2, P3 demote to NVMe,
    // and earlier Q chunks demote to NVMe as Q2, Q3 enter RAM, filling BOTH tiers 4/4!).
    auto q_512 = make_tokens(512, 6000);
    const auto ins_q = tier_db.insert_prefix(q_512, 0ULL, nullptr, /*pin_on_insert=*/false);
    REQ_CHECK(ins_q.status == ds41::KvInsertStatus::kInserted && ins_q.newly_inserted_chunks == 4,
              "Two-tier DB must absorb 8 total chunks (4 RAM + 4 NVMe) without losing P0..P3");

    const auto st_full = tier_db.stats();
    REQ_CHECK(st_full.ram_chunks == 4 && st_full.nvme_chunks == 4,
              "Both RAM and NVMe tiers must be 4/4 full");
    REQ_CHECK(st_full.ram_used_bytes <= two_tier_cfg.ram_budget_bytes &&
                  st_full.nvme_used_bytes <= two_tier_cfg.nvme_budget_bytes,
              "Strict RAM and NVMe byte budgets must never be exceeded");
    REQ_CHECK(st_full.nvme_demotions >= 4ULL, "Unpinned RAM pages must demote cleanly to NVMe");

    // Verify P0, P1 stayed in RAM while P2, P3 demoted cleanly to NVMe with full DAG continuity.
    const auto m_p_tiered = tier_db.match_prefix(p_512, 0ULL);
    REQ_CHECK(m_p_tiered.matched_chunks == 4 &&
                  m_p_tiered.ram_hit_chunks == 2 &&
                  m_p_tiered.nvme_hit_chunks == 2 &&
                  m_p_tiered.contiguous_ram_prefix_chunks == 2 &&
                  m_p_tiered.kv_payload_digests == p_digests,
              "Prefix match must span RAM->NVMe seamlessly with preserved 0-ULP payload digests");

    // Promote P2 and P3 back into RAM while BOTH RAM (4/4) and NVMe (4/4) are 100% full!
    REQ_CHECK(tier_db.promote_to_ram(ins_p.chunk_ids[2]), "Promote P2 via 1-for-1 RAM<->NVMe swap");
    REQ_CHECK(tier_db.promote_to_ram(ins_p.chunk_ids[3]), "Promote P3 via 1-for-1 RAM<->NVMe swap");

    const auto m_p_ram = tier_db.match_prefix(p_512, 0ULL);
    REQ_CHECK(m_p_ram.matched_chunks == 4 &&
                  m_p_ram.ram_hit_chunks == 4 &&
                  m_p_ram.nvme_hit_chunks == 0 &&
                  m_p_ram.contiguous_ram_prefix_chunks == 4 &&
                  m_p_ram.kv_payload_digests == p_digests,
              "After swap promotion, all 4 chunks of P must reside in RAM with exact digests");
    REQ_CHECK(tier_db.stats().nvme_promotions == 2ULL &&
                  tier_db.stats().ram_chunks == 4 &&
                  tier_db.stats().nvme_chunks == 4,
              "1-for-1 swap must preserve exact 4 RAM + 4 NVMe occupancy");

    // 3. Pin-rollback safety on mid-prefix OOM (zero pin leaks!).
    Db::Config tiny_cfg;
    tiny_cfg.ram_budget_bytes     = 2ULL * Db::kChunkBytesPerRank;
    tiny_cfg.nvme_budget_bytes    = 0ULL;
    tiny_cfg.enable_nvme_demotion = false;
    Db tiny_db(tiny_cfg);
    const auto r_oom = tiny_db.insert_prefix(p_512, 0ULL, nullptr, /*pin_on_insert=*/true);
    REQ_CHECK(r_oom.status == ds41::KvInsertStatus::kOutOfMemory &&
                  tiny_db.stats().pinned_chunks == 0 &&
                  tiny_db.stats().total_pin_refs == 0ULL,
              "Mid-prefix OOM during pin_on_insert=true must roll back all pins cleanly");
}

// ============================================================================
// Test (c): 8-Fork Parallel Agent SharedLoadFlashMlaPlanner
//           Proving Exact 8.0x Shared Prefix KV Read Savings + Private Tail
//           & SWA-128 Boundary Isolation + Namespace & Trie-Split Safety
// ============================================================================
void test_shared_load_flashmla_planner_8_forks() {
    using Db      = ds41::ContentAddressedKvDb;
    using Planner = ds41::SharedLoadFlashMlaPlanner;

    // 1. 8 parallel agentic tool branches sharing a 64K-token (512-chunk) prefix!
    constexpr size_t kSharedChunks = 512; // 512 * 128 = 65,536 tokens (64K)
    constexpr size_t kSharedTokens = kSharedChunks * static_cast<size_t>(Db::kChunkTokens);
    constexpr size_t kNumForks     = 8;

    Db::Config cfg;
    cfg.ram_budget_bytes  = 2048ULL * Db::kChunkBytesPerRank; // ~233 MB simulated RAM pool
    cfg.nvme_budget_bytes = 0ULL;
    Db db(cfg);

    const auto shared_64k = make_tokens(kSharedTokens, 7777);
    const auto ins_shared = db.insert_prefix(shared_64k, ds41::kKvStockNamespaceId, nullptr, true);
    REQ_CHECK(ins_shared.status == ds41::KvInsertStatus::kInserted &&
                  ins_shared.newly_inserted_chunks == kSharedChunks,
              "64K shared prefix (512 chunks) must insert into RAM cleanly");

    // Build 8 forks:
    //  - Forks 0..3: 64K shared + 2 unique cached private chunks (256 toks) + uncached tail
    //  - Forks 4..7: 64K shared + 0 extra cached chunks + varying tails (32, 64, 128, 200)
    const size_t tail_lens[kNumForks] = {17, 45, 99, 140, 32, 64, 128, 200};
    std::vector<ds41::ForkRequest> forks;
    forks.reserve(kNumForks);

    for (size_t f = 0; f < kNumForks; ++f) {
        ds41::ForkRequest req;
        req.request_id        = 1000ULL + f;
        req.namespace_id      = ds41::kKvStockNamespaceId;
        req.decode_query_rows = 1;
        req.tokens            = shared_64k;

        if (f < 4) {
            auto priv_cached = make_tokens(256, static_cast<int32_t>(20000 + f * 1000));
            req.tokens.insert(req.tokens.end(), priv_cached.begin(), priv_cached.end());
            const auto ins_priv = db.insert_prefix(req.tokens, req.namespace_id);
            REQ_CHECK(ins_priv.already_cached_chunks == kSharedChunks &&
                          ins_priv.newly_inserted_chunks == 2,
                      "Fork private cached suffix must reuse 512 shared chunks and add 2 private chunks");
        }
        auto priv_uncached = make_tokens(tail_lens[f], static_cast<int32_t>(30000 + f * 1000));
        req.tokens.insert(req.tokens.end(), priv_uncached.begin(), priv_uncached.end());
        forks.push_back(std::move(req));
    }

    Planner planner;
    const auto plan = planner.plan(db, forks);

    REQ_CHECK(plan.total_requests == kNumForks && plan.total_waves == 1,
              "All 8 forks sharing 64K prefix must group into 1 Shared-Prefix Wave");
    const auto& wave = plan.waves[0];
    REQ_CHECK(wave.branches.size() == kNumForks, "Wave must contain all 8 branches");
    REQ_CHECK(wave.shared_prefix_chunks == kSharedChunks &&
                  wave.shared_prefix_tokens == kSharedTokens,
              "Wave shared prefix must be exact 512 chunks / 65,536 tokens");
    REQ_CHECK(wave.shared_ram_page_ids == ins_shared.ram_page_ids,
              "Wave shared RAM page IDs must match ContentAddressedKvDb physical pages bit-for-bit");

    // Exact 8.0x shared prefix KV-DRAM read savings proof!
    const uint64_t expected_one_shared_bytes =
        static_cast<uint64_t>(kSharedTokens) * Db::kKvBytesPerTokenPerRank; // 58,327,040 B
    const uint64_t expected_naive_shared_bytes = kNumForks * expected_one_shared_bytes; // 466,616,320 B
    REQ_CHECK(wave.planned_shared_prefix_kv_bytes_per_rank == expected_one_shared_bytes,
              "Planned FlashMLA wave must load 64K shared KV prefix ONCE (58,327,040 B/rank)");
    REQ_CHECK(wave.naive_shared_prefix_kv_bytes_per_rank == expected_naive_shared_bytes,
              "Naive FlashMLA must account for 8x shared KV prefix reads (466,616,320 B/rank)");
    REQ_CHECK(std::fabs(wave.shared_prefix_read_reduction_ratio - 8.0) < 1e-12,
              "Shared prefix KV read reduction ratio must be EXACT 8.0x for 8 parallel forks");
    REQ_CHECK(wave.total_kv_read_reduction_ratio > 7.75,
              "End-to-end KV read reduction (including private tails) must exceed 7.75x");

    // Strict private tail & SWA-128 boundary isolation across all 8 branches.
    std::unordered_set<ds41::PhysicalPageId> shared_page_set(
        wave.shared_ram_page_ids.begin(), wave.shared_ram_page_ids.end());
    std::unordered_set<ds41::PhysicalPageId> seen_private_pages;

    for (size_t f = 0; f < kNumForks; ++f) {
        const auto& br = wave.branches[f];
        REQ_CHECK(br.request_id == 1000ULL + f, "Branches must be in canonical request_id order");
        const size_t expected_priv_cached = (f < 4) ? 2 : 0;
        const size_t expected_priv_total  = expected_priv_cached * 128 + tail_lens[f];
        REQ_CHECK(br.private_cached_ram_chunks == expected_priv_cached,
                  "Branch private cached chunk count must be exact");
        REQ_CHECK(br.private_uncached_tail_tokens == tail_lens[f],
                  "Branch uncached private tail token count must be exact");
        REQ_CHECK(br.private_total_tail_tokens == expected_priv_total,
                  "Branch total private tail tokens must isolate private work from shared prefix");
        REQ_CHECK(br.swa_window_end_token == kSharedTokens + expected_priv_total &&
                      br.swa_window_start_token == br.swa_window_end_token - 128,
                  "Branch SWA-128 window must track exact [total-128, total)");

        // Forks 4 & 5 have private tails 32 & 64 (< 128) -> SWA window crosses shared/private boundary!
        // Forks 0..3 & 6..7 have private tails >= 128 -> SWA window stays strictly in private tail!
        const bool expected_cross = (expected_priv_total < 128);
        REQ_CHECK(br.crosses_shared_to_private_swa == expected_cross,
                  "Branch SWA-128 shared-to-private crossing flag must be exact");

        for (ds41::PhysicalPageId pid : br.private_cached_ram_pages) {
            REQ_CHECK(shared_page_set.find(pid) == shared_page_set.end(),
                      "Private branch RAM page must never collide with shared prefix pages");
            REQ_CHECK(seen_private_pages.insert(pid).second,
                      "Private branch RAM pages must be pairwise disjoint across sibling forks");
        }
    }

    // 2. Namespace isolation in planner: 4 stock forks + 4 GLP forks with identical tokens -> 2 waves!
    constexpr uint64_t kGlpNs = 0xCAFEBABE12140001ULL;
    const auto small_prefix = make_tokens(1024, 8888); // 8 chunks
    REQ_CHECK(db.insert_prefix(small_prefix, ds41::kKvStockNamespaceId).newly_inserted_chunks == 8,
              "Insert stock 8-chunk prefix");
    REQ_CHECK(db.insert_prefix(small_prefix, kGlpNs).newly_inserted_chunks == 8,
              "Insert GLP 8-chunk prefix");

    std::vector<ds41::ForkRequest> mixed_ns;
    for (size_t i = 0; i < 4; ++i) {
        mixed_ns.push_back({2000ULL + i, ds41::kKvStockNamespaceId, small_prefix, 1});
        mixed_ns.push_back({3000ULL + i, kGlpNs, small_prefix, 1});
    }
    const auto mixed_plan = planner.plan(db, mixed_ns);
    REQ_CHECK(mixed_plan.total_waves == 2,
              "Planner must NEVER merge stock and GLP namespaces into the same wave");
    REQ_CHECK(mixed_plan.waves[0].namespace_id != mixed_plan.waves[1].namespace_id &&
                  mixed_plan.waves[0].branches.size() == 4 &&
                  mixed_plan.waves[1].branches.size() == 4 &&
                  std::fabs(mixed_plan.waves[0].shared_prefix_read_reduction_ratio - 4.0) < 1e-12 &&
                  std::fabs(mixed_plan.waves[1].shared_prefix_read_reduction_ratio - 4.0) < 1e-12,
              "Each namespace wave must independently achieve 4.0x shared KV read savings");

    // 3. Optimal tree-splitting: 2 sub-trees sharing only 1 root chunk then 63 divergent chunks each
    //    must split into 2 waves of 4 (saving 2 * 3 * 64 = 384 chunks vs 7 * 1 = 7 merged!).
    const auto root_128   = make_tokens(128, 9900);
    auto tree_a = root_128;
    auto body_a = make_tokens(63 * 128, 9901);
    tree_a.insert(tree_a.end(), body_a.begin(), body_a.end());

    auto tree_b = root_128;
    auto body_b = make_tokens(63 * 128, 9902);
    tree_b.insert(tree_b.end(), body_b.begin(), body_b.end());

    REQ_CHECK(db.insert_prefix(tree_a, ds41::kKvStockNamespaceId).newly_inserted_chunks == 64,
              "Insert tree A (64 chunks)");
    REQ_CHECK(db.insert_prefix(tree_b, ds41::kKvStockNamespaceId).newly_inserted_chunks == 63,
              "Insert tree B (1 shared root + 63 divergent chunks)");

    std::vector<ds41::ForkRequest> split_reqs;
    for (size_t i = 0; i < 4; ++i) {
        split_reqs.push_back({4000ULL + i, ds41::kKvStockNamespaceId, tree_a, 1});
        split_reqs.push_back({5000ULL + i, ds41::kKvStockNamespaceId, tree_b, 1});
    }
    const auto split_plan = planner.plan(db, split_reqs);
    REQ_CHECK(split_plan.total_waves == 2 &&
                  split_plan.waves[0].shared_prefix_chunks == 64 &&
                  split_plan.waves[1].shared_prefix_chunks == 64 &&
                  std::fabs(split_plan.shared_prefix_read_reduction_ratio - 4.0) < 1e-12,
              "Optimal trie splitter must split shallow-root divergent trees into 2 deep 4-fork waves");

    // 4. Partial NVMe awareness: demote tail chunks to NVMe and verify planner reports nvme_pending_chunks.
    Db::Config nvme_cfg;
    nvme_cfg.ram_budget_bytes     = 8ULL * Db::kChunkBytesPerRank;
    nvme_cfg.nvme_budget_bytes    = 8ULL * Db::kChunkBytesPerRank;
    nvme_cfg.enable_nvme_demotion = true;
    Db nvme_db(nvme_cfg);
    const auto nv_prefix = make_tokens(8 * 128, 12345);
    const auto ins_nv    = nvme_db.insert_prefix(nv_prefix, 0ULL);
    REQ_CHECK(ins_nv.newly_inserted_chunks == 8, "Insert 8 chunks for NVMe planner test");
    REQ_CHECK(nvme_db.demote_to_nvme(ins_nv.chunk_ids[6]) &&
                  nvme_db.demote_to_nvme(ins_nv.chunk_ids[7]),
              "Demote chunks 6..7 to NVMe");
    std::vector<ds41::ForkRequest> nv_forks = {
        {6001ULL, 0ULL, nv_prefix, 1},
        {6002ULL, 0ULL, nv_prefix, 1},
    };
    const auto nv_plan = planner.plan(nvme_db, nv_forks);
    REQ_CHECK(nv_plan.total_waves == 1 &&
                  nv_plan.waves[0].shared_prefix_chunks == 6 &&
                  nv_plan.waves[0].branches[0].nvme_pending_chunks == 2 &&
                  nv_plan.waves[0].branches[1].nvme_pending_chunks == 2,
              "Planner must only put contiguous RAM chunks in shared_ram_page_ids and report NVMe pending chunks");
}

// ============================================================================
// Test (d): ShadowRerenderScheduler Tool-Window Prefill Hit (TTFT -> Tool
//           Result Tokens Only) + Client Deviation / Abort / Expiry Safety
// ============================================================================
void test_shadow_rerender_scheduler_tool_window_and_cancellation() {
    using Db    = ds41::ContentAddressedKvDb;
    using Sched = ds41::ShadowRerenderScheduler;

    Db::Config db_cfg;
    db_cfg.ram_budget_bytes  = 128ULL * Db::kChunkBytesPerRank;
    db_cfg.nvme_budget_bytes = 0ULL;
    Db db(db_cfg);

    Sched::Config scfg;
    scfg.think_start_token_id               = 128790;
    scfg.think_end_token_id                 = 128791;
    scfg.min_tool_window_ms                 = 100ULL;
    scfg.max_tool_window_ms                 = 2000ULL;
    scfg.max_chunks_per_job                 = 2; // 2 chunks = 256 tokens per idle GPU slot
    scfg.pin_committed_chunks_until_arrival = true;
    Sched sched(scfg);

    // ------------------------------------------------------------------------
    // Scenario 1: Tool-window shadow prefill hit with <think>...</think> stripped!
    //   Prior conversation = 1024 tokens (8 chunks, already cached in DB).
    //   Assistant turn     = <think> + 384 CoT tokens + </think> + 256 tool-call tokens.
    //   Canonical next turn prefix = 1024 + 256 = 1280 tokens (10 chunks).
    //   Tool result arrives with 48 new tokens -> total 1328 tokens.
    //   Without shadow: TTFT must prefill 256 + 48 = 304 tokens.
    //   With shadow:    TTFT prefills ONLY the 48 new tool-result tokens!
    // ------------------------------------------------------------------------
    const auto prior_1024 = make_tokens(1024, 1100);
    REQ_CHECK(db.insert_prefix(prior_1024, ds41::kKvStockNamespaceId).newly_inserted_chunks == 8,
              "Prior 1024-token prompt must cache 8 chunks");

    std::vector<int32_t> assistant_turn;
    assistant_turn.push_back(scfg.think_start_token_id);
    const auto cot_384 = make_tokens(384, 1200);
    assistant_turn.insert(assistant_turn.end(), cot_384.begin(), cot_384.end());
    assistant_turn.push_back(scfg.think_end_token_id);
    const auto tool_call_256 = make_tokens(256, 1300);
    assistant_turn.insert(assistant_turn.end(), tool_call_256.begin(), tool_call_256.end());

    REQ_CHECK(sched.on_tool_call_dispatched(
                  /*req_id=*/101ULL, prior_1024, assistant_turn,
                  /*strip_thinking_for_next_turn=*/true, &db, ds41::kKvStockNamespaceId,
                  /*dispatch_time_ms=*/100ULL, /*expected_tool_window_ms=*/600ULL),
              "Dispatching tool-call shadow request 101 must succeed");

    // Idle GPU prefill slot opens at t = 180 ms (during the 600 ms tool window).
    const auto jobs_1 = sched.poll_idle_prefill_jobs(/*idle_chunk_budget=*/4, /*now_ms=*/180ULL);
    REQ_CHECK(jobs_1.size() == 1, "Must emit 1 shadow prefill job for chunks 8..9");
    REQ_CHECK(jobs_1[0].req_id == 101ULL &&
                  jobs_1[0].start_chunk_index == 8u &&
                  jobs_1[0].num_chunks == 2u &&
                  jobs_1[0].chunk_tokens == tool_call_256 &&
                  jobs_1[0].decoder_replay_start_token == 896 &&
                  jobs_1[0].decoder_replay_rows == 128,
              "Shadow prefill job must target exact thinking-stripped chunks 8..9 with SWA-128 replay");

    // GPU completes shadow prefill at t = 220 ms and commits cleanly into ContentAddressedKvDb.
    const std::vector<uint64_t> shadow_digests = {0x5A01ULL, 0x5A02ULL};
    REQ_CHECK(sched.complete_job(jobs_1[0].job_id, shadow_digests, db),
              "Completing shadow job must commit chunks 8..9 into ContentAddressedKvDb");
    REQ_CHECK(db.stats().pinned_chunks == 2,
              "Committed shadow chunks must be pinned while awaiting tool result");

    // No further idle jobs should be emitted for req 101 once canonical prefix is fully prefilled.
    REQ_CHECK(sched.poll_idle_prefill_jobs(4, 250ULL).empty(),
              "No redundant shadow jobs once canonical prefix is completely prefilled");

    // External tool returns 48 new tokens at t = 450 ms!
    auto next_turn_1328 = prior_1024;
    next_turn_1328.insert(next_turn_1328.end(), tool_call_256.begin(), tool_call_256.end());
    const auto tool_result_48 = make_tokens(48, 1400);
    next_turn_1328.insert(next_turn_1328.end(), tool_result_48.begin(), tool_result_48.end());

    const auto arrival_ok = sched.on_tool_result_arrived(101ULL, next_turn_1328, db);
    REQ_CHECK(arrival_ok.status == ds41::ToolArrivalStatus::kShadowFullHit &&
                  arrival_ok.prefix_matched_expected,
              "Tool arrival must report full shadow hit");
    REQ_CHECK(arrival_ok.kv_match.matched_chunks == 10 &&
                  arrival_ok.kv_match.matched_tokens == 1280,
              "All 10 canonical prefix chunks (1280 tokens) must hit in ContentAddressedKvDb");
    REQ_CHECK(arrival_ok.new_tool_result_tokens == 48 &&
                  arrival_ok.uncached_prefill_tokens == 48 &&
                  arrival_ok.baseline_uncached_tokens_without_shadow == 304 &&
                  arrival_ok.tokens_saved_from_ttft == 256,
              "TTFT prefill must drop from 304 tokens down to ONLY the 48 new tool-result tokens!");
    REQ_CHECK(arrival_ok.kv_match.kv_payload_digests[8] == 0x5A01ULL &&
                  arrival_ok.kv_match.kv_payload_digests[9] == 0x5A02ULL,
              "Shadow-committed chunks must preserve exact 0-ULP payload digests");
    REQ_CHECK(db.stats().pinned_chunks == 0,
              "Shadow pins must be completely released on tool arrival (zero pin leaks)");

    // ------------------------------------------------------------------------
    // Scenario 2: Client prefix deviation cancellation safety!
    //   Request 202 needs 4 shadow chunks (chunks 8..11 = 512 tokens).
    //   Job 1 (chunks 8..9) completes & pins. Job 2 (chunks 10..11) is IN-FLIGHT.
    //   Client arrives with a DEVIATED prefix (e.g., kept <think> tokens!).
    //   Scheduler must immediately cancel Job 2, unpin chunks 8..9, reject late
    //   Job 2 completion (zero DB mutation!), and return exact lossless fallback.
    // ------------------------------------------------------------------------
    std::vector<int32_t> assistant_turn_2;
    assistant_turn_2.push_back(scfg.think_start_token_id);
    const auto cot_256 = make_tokens(256, 2100);
    assistant_turn_2.insert(assistant_turn_2.end(), cot_256.begin(), cot_256.end());
    assistant_turn_2.push_back(scfg.think_end_token_id);
    const auto tool_call_512 = make_tokens(512, 2200);
    assistant_turn_2.insert(assistant_turn_2.end(), tool_call_512.begin(), tool_call_512.end());

    REQ_CHECK(sched.on_tool_call_dispatched(
                  /*req_id=*/202ULL, prior_1024, assistant_turn_2, true, &db,
                  ds41::kKvStockNamespaceId, /*t=*/500ULL, /*window=*/800ULL),
              "Dispatch request 202 (4 shadow chunks)");

    const auto j202_a = sched.poll_idle_prefill_jobs(4, 550ULL);
    REQ_CHECK(j202_a.size() == 1 && j202_a[0].num_chunks == 2u,
              "First job for req 202 must respect max_chunks_per_job=2");
    REQ_CHECK(sched.complete_job(j202_a[0].job_id, {0xB801ULL, 0xB802ULL}, db),
              "Complete first shadow job for req 202");
    REQ_CHECK(db.stats().pinned_chunks == 2, "2 shadow chunks pinned for req 202");

    // Launch second shadow job (chunks 10..11) and leave it IN-FLIGHT!
    const auto j202_b = sched.poll_idle_prefill_jobs(4, 600ULL);
    REQ_CHECK(j202_b.size() == 1 && j202_b[0].start_chunk_index == 10u && j202_b[0].num_chunks == 2u,
              "Second job for req 202 must be in-flight for chunks 10..11");
    const size_t chunks_before_dev = db.stats().ram_chunks;

    // Client deviates: sends prior_1024 + unstripped assistant_turn_2 + tool_result!
    auto deviated_turn = prior_1024;
    deviated_turn.insert(deviated_turn.end(), assistant_turn_2.begin(), assistant_turn_2.end());
    deviated_turn.insert(deviated_turn.end(), tool_result_48.begin(), tool_result_48.end());

    const auto arrival_dev = sched.on_tool_result_arrived(202ULL, deviated_turn, db);
    REQ_CHECK(arrival_dev.status == ds41::ToolArrivalStatus::kPrefixDeviated &&
                  !arrival_dev.prefix_matched_expected &&
                  arrival_dev.cancelled_inflight_jobs == 1,
              "Client deviation must be detected and cancel the in-flight shadow job immediately");
    REQ_CHECK(arrival_dev.kv_match.matched_chunks == 8 &&
                  arrival_dev.kv_match.matched_tokens == 1024,
              "Lossless fallback must match ONLY the unmodified 1024-token prior prefix");
    REQ_CHECK(db.stats().pinned_chunks == 0,
              "All shadow pins must be released immediately on client deviation");

    // Late completion of cancelled Job 2 MUST be a safe no-op (zero DB inserts, zero pins!).
    REQ_CHECK(!sched.complete_job(j202_b[0].job_id, {0xBAD1ULL, 0xBAD2ULL}, db),
              "Late completion of cancelled job must return false");
    REQ_CHECK(db.stats().ram_chunks == chunks_before_dev && db.stats().pinned_chunks == 0,
              "Cancelled job completion must NOT mutate ContentAddressedKvDb or leak pins");
    REQ_CHECK(sched.stats().cancelled_jobs_discarded == 1ULL &&
                  sched.stats().prefix_deviations == 1ULL,
              "Scheduler stats must accurately record deviation and discarded late job");

    // ------------------------------------------------------------------------
    // Scenario 3: Client abort + window expiration + 3-arg overload + short window skip
    // ------------------------------------------------------------------------
    const auto abort_turn = make_tokens(512, 3100); // 4 chunks via 3-arg convenience overload
    REQ_CHECK(sched.on_tool_call_dispatched(303ULL, abort_turn, false, &db, 0ULL, 1000ULL, 500ULL),
              "3-arg convenience overload on_tool_call_dispatched must succeed");
    const auto j303_a = sched.poll_idle_prefill_jobs(2, 1050ULL);
    REQ_CHECK(j303_a.size() == 1 && sched.complete_job(j303_a[0].job_id, {}, db),
              "Commit first 2 chunks for req 303");
    const auto j303_b = sched.poll_idle_prefill_jobs(2, 1100ULL);
    REQ_CHECK(j303_b.size() == 1, "Second job in-flight for req 303");
    const size_t chunks_before_abort = db.stats().ram_chunks;

    REQ_CHECK(sched.on_client_abort(303ULL, db), "Client abort for req 303 must succeed");
    REQ_CHECK(db.stats().pinned_chunks == 0 && !sched.is_tracking(303ULL),
              "Client abort must unpin shadow chunks and stop tracking req 303");
    REQ_CHECK(!sched.complete_job(j303_b[0].job_id, {}, db) &&
                  db.stats().ram_chunks == chunks_before_abort,
              "Late completion after client abort must be discarded with zero DB mutation");

    // Stale tool-window expiration (> max_tool_window_ms = 2000 ms).
    const auto expire_turn = make_tokens(256, 4100);
    REQ_CHECK(sched.on_tool_call_dispatched(404ULL, expire_turn, false, &db, 0ULL, 2000ULL, 1500ULL),
              "Dispatch req 404 for expiration test");
    const auto j404 = sched.poll_idle_prefill_jobs(2, 2100ULL);
    REQ_CHECK(j404.size() == 1 && sched.complete_job(j404[0].job_id, {}, db),
              "Commit shadow chunks for req 404");
    REQ_CHECK(db.stats().pinned_chunks == 2, "Req 404 holds 2 shadow pins");
    REQ_CHECK(sched.expire_stale(/*now_ms=*/4500ULL, db) == 1 && db.stats().pinned_chunks == 0,
              "expire_stale past 2000 ms window must release all shadow pins");

    // Short expected window (< min_tool_window_ms = 100 ms) must skip speculative prefill.
    const auto short_turn = make_tokens(256, 5100);
    REQ_CHECK(sched.on_tool_call_dispatched(505ULL, short_turn, false, &db, 0ULL, 5000ULL, 50ULL),
              "Short-window dispatch (<100 ms) accepted for tracking");
    REQ_CHECK(sched.poll_idle_prefill_jobs(4, 5010ULL).empty(),
              "Short expected tool window (<100 ms) must not emit speculative shadow jobs");
    REQ_CHECK(sched.on_client_abort(505ULL, db), "Clean up req 505");

    // Unclosed <think> tag must fail-safe (never drop tokens when closing tag is missing).
    std::vector<int32_t> unclosed_turn = {scfg.think_start_token_id, 42, 43, 44};
    REQ_CHECK(sched.canonicalize_assistant_turn(unclosed_turn, true) == unclosed_turn,
              "Unclosed <think> span must remain intact (fail-safe canonicalization)");

    // Non-128-aligned canonical turn: shadow prefills complete 128-token chunks, leaves exact tail.
    const auto unaligned_prior = make_tokens(512, 6100); // 4 chunks
    REQ_CHECK(db.insert_prefix(unaligned_prior, 0ULL).newly_inserted_chunks == 4,
              "Cache 4-chunk prior for unaligned shadow test");
    const auto unaligned_asst = make_tokens(256 + 37, 6200); // 2 full chunks + 37 remainder tokens
    REQ_CHECK(sched.on_tool_call_dispatched(606ULL, unaligned_prior, unaligned_asst, false, &db, 0ULL, 6000ULL, 500ULL),
              "Dispatch unaligned shadow turn 606");
    const auto j606 = sched.poll_idle_prefill_jobs(4, 6050ULL);
    REQ_CHECK(j606.size() == 1 && j606[0].num_chunks == 2u && sched.complete_job(j606[0].job_id, {}, db),
              "Shadow prefill must commit the 2 complete 128-token chunks");
    auto next_unaligned = unaligned_prior;
    next_unaligned.insert(next_unaligned.end(), unaligned_asst.begin(), unaligned_asst.end());
    next_unaligned.insert(next_unaligned.end(), tool_result_48.begin(), tool_result_48.end());
    const auto arr_unaligned = sched.on_tool_result_arrived(606ULL, next_unaligned, db);
    REQ_CHECK(arr_unaligned.status == ds41::ToolArrivalStatus::kShadowFullHit &&
                  arr_unaligned.kv_match.matched_chunks == 6 &&
                  arr_unaligned.uncached_prefill_tokens == 37 + 48 &&
                  arr_unaligned.tokens_saved_from_ttft == 256,
              "Unaligned canonical prefix must save exact 256 aligned tokens and leave 37+48 tail tokens");

    REQ_CHECK(sched.stats().active_awaiting_requests == 0 &&
                  sched.stats().active_inflight_jobs == 0 &&
                  db.stats().pinned_chunks == 0,
              "All requests, in-flight jobs, and pins must drain to exact zero");
}

} // namespace

int main() {
    test_content_addressed_dag_and_namespace_isolation();
    test_pinning_bounded_lru_and_nvme_tier();
    test_shared_load_flashmla_planner_8_forks();
    test_shadow_rerender_scheduler_tool_window_and_cancellation();

    if (g_failures == 0) {
        std::printf("PASS: test_kv_database_host (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_kv_database_host (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
}

#pragma once

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ds41 {

// ============================================================================
// Fable #D Breakthroughs #3 & #4 + Astra #E §E9-E10:
//   1. ContentAddressedKvDb        (RAM + NVMe, 890 B/tok/rank, 0-ULP Prefix DAG)
//   2. SharedLoadFlashMlaPlanner   (Shared-Prefix Wave Planner for F forks)
//   3. ShadowRerenderScheduler     (Tool-Call Window Speculative Post-Tool Prefill)
//
// Architectural grounding (DeepSeek-V4.1-Flash-1214 CED 20+20):
//  - 4 KV sources at layers {2, 8, 14, 20} with compression ratios {2, 2, 2, 1}.
//  - Each KV entry:    288 B (256 B FP4 e2m1 + 32 B FP8 e4m3 scales).
//  - Each index entry:  68 B ( 64 B FP4 e2m1 +  4 B UE8M0 scales).
//  - Total append-only KV per token per rank:
//        (3/2 + 1) * (288 + 68) = 2.5 * 356 = 890 B/tok/rank.
//  - 1,000,000 tokens = ~0.89 GB/rank; 23 GiB RAM = ~26-27.7M tokens/rank!
//  - Fixed canonical chunk size = kSwaWindow = 128 tokens:
//      * Divisible by 2 (and 8): zero odd-token compression carry at chunk edges.
//      * Exact match to SWA-128: traffic-invariant prefix hits + 128-row decoder
//        replay are 0-ULP bit-identical to cold prefill.
// ============================================================================

inline constexpr int32_t  kKvChunkTokens             = kSwaWindow; // 128
inline constexpr uint64_t kKvBytesPerTokenPerRank    = static_cast<uint64_t>(kKvBytesPerTokRank); // 890
inline constexpr uint64_t kKvChunkDataBytesPerRank   = 320ULL * static_cast<uint64_t>(kKvEntryBytes);   // 92,160 B
inline constexpr uint64_t kKvChunkIndexBytesPerRank  = 320ULL * static_cast<uint64_t>(kIndexKeyBytes);  // 21,760 B
inline constexpr uint64_t kKvChunkBytesPerRank       =
    static_cast<uint64_t>(kKvChunkTokens) * kKvBytesPerTokenPerRank; // 113,920 B

static_assert(kKvChunkTokens == 128, "Canonical KV chunk boundary must match SWA-128");
static_assert(kKvChunkTokens % 2 == 0, "Chunk tokens must be even for 2:1 CED KV sources");
static_assert(kKvChunkDataBytesPerRank + kKvChunkIndexBytesPerRank == kKvChunkBytesPerRank,
              "CED 20+20 chunk byte accounting must equal 128 * 890 = 113,920 bytes/rank");

inline constexpr uint64_t kKvStockNamespaceId        = 0ULL;

using KvChunkId      = uint64_t;
using PhysicalPageId = int64_t;

inline constexpr KvChunkId      kInvalidChunkId = 0ULL;
inline constexpr PhysicalPageId kInvalidPageId  = -1LL;

// ----------------------------------------------------------------------------
// 128-bit Content-Addressed Prefix Key: (FNV-1a 64-bit, chained SplitMix64)
// ----------------------------------------------------------------------------
struct ChunkKey128 {
    uint64_t fnv_lo = 0ULL;
    uint64_t sm_hi  = 0ULL;

    constexpr bool is_zero() const noexcept { return fnv_lo == 0ULL && sm_hi == 0ULL; }

    constexpr bool operator==(const ChunkKey128& other) const noexcept {
        return fnv_lo == other.fnv_lo && sm_hi == other.sm_hi;
    }
    constexpr bool operator!=(const ChunkKey128& other) const noexcept {
        return !(*this == other);
    }
    constexpr bool operator<(const ChunkKey128& other) const noexcept {
        if (sm_hi != other.sm_hi) return sm_hi < other.sm_hi;
        return fnv_lo < other.fnv_lo;
    }
};

inline constexpr ChunkKey128 kRootChunkKey{0ULL, 0ULL};

struct ChunkKey128Hash {
    size_t operator()(const ChunkKey128& k) const noexcept {
        uint64_t x = k.fnv_lo ^ (k.sm_hi + 0x9E3779B97F4A7C15ULL + (k.fnv_lo << 6) + (k.fnv_lo >> 2));
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }
};

namespace detail {

inline constexpr uint64_t splitmix64_mix(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline constexpr uint64_t fnv1a_feed_u64(uint64_t h, uint64_t v) noexcept {
    constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;
    for (int b = 0; b < 8; ++b) {
        h ^= (v >> (b * 8)) & 0xFFULL;
        h *= kFnvPrime;
    }
    return h;
}

inline constexpr uint64_t fnv1a_feed_u32(uint64_t h, uint32_t v) noexcept {
    constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;
    for (int b = 0; b < 4; ++b) {
        h ^= (v >> (b * 8)) & 0xFFULL;
        h *= kFnvPrime;
    }
    return h;
}

} // namespace detail

// Computes the deterministic chained 128-bit content-addressed key for a
// canonical 128-token chunk given (parent_chunk_key, tokens[128], namespace_id).
inline ChunkKey128 compute_kv_chunk_key(
    const ChunkKey128& parent_key,
    const int32_t* tokens_128,
    uint64_t namespace_id
) noexcept {
    // Lane 0: FNV-1a 64-bit over (domain, namespace_id, parent_key, tokens[0..127])
    uint64_t fnv = 0xCBF29CE484222325ULL;
    fnv = detail::fnv1a_feed_u64(fnv, 0x445334314B564442ULL); // "DS41KVDB"
    fnv = detail::fnv1a_feed_u64(fnv, namespace_id);
    fnv = detail::fnv1a_feed_u64(fnv, parent_key.fnv_lo);
    fnv = detail::fnv1a_feed_u64(fnv, parent_key.sm_hi);

    // Lane 1: Chained SplitMix64 with independent domain seed
    uint64_t sm = detail::splitmix64_mix(0x51A7F00DCAFE4112ULL ^ namespace_id);
    sm = detail::splitmix64_mix(sm ^ parent_key.sm_hi);
    sm = detail::splitmix64_mix(sm ^ (parent_key.fnv_lo + 0x9E3779B97F4A7C15ULL));

    if (tokens_128 != nullptr) {
        for (int32_t i = 0; i < kKvChunkTokens; ++i) {
            const uint32_t u = static_cast<uint32_t>(tokens_128[i]);
            fnv = detail::fnv1a_feed_u32(fnv, u);
            const uint64_t pos_tok =
                (static_cast<uint64_t>(static_cast<uint32_t>(i)) << 32) | static_cast<uint64_t>(u);
            sm = detail::splitmix64_mix(sm ^ pos_tok);
        }
    }

    // Final cross-lane domain finish (still keeps independent FNV & SplitMix structure)
    fnv = detail::fnv1a_feed_u64(fnv, static_cast<uint64_t>(kKvChunkTokens));
    sm  = detail::splitmix64_mix(sm ^ (static_cast<uint64_t>(kKvChunkTokens) * 0xD6E8FEB86659FD93ULL));

    ChunkKey128 out{fnv, sm};
    if (out.is_zero()) {
        out.fnv_lo = 1ULL; // Never collide with kRootChunkKey sentinel
    }
    return out;
}

// ============================================================================
// 1. ContentAddressedKvDb (Fable #D Breakthrough #3 + Astra #E §E9)
// ============================================================================
enum class KvStorageTier : uint8_t {
    kNone = 0,
    kRam  = 1,
    kNvme = 2,
};

enum class KvInsertStatus : uint8_t {
    kInserted      = 0,
    kAlreadyExists = 1,
    kMissingParent = 2,
    kOutOfMemory   = 3,
    kInvalidInput  = 4,
};

struct KvChunkRecord {
    KvChunkId      chunk_id          = kInvalidChunkId;
    ChunkKey128    key               = kRootChunkKey;
    ChunkKey128    parent_key        = kRootChunkKey;
    KvChunkId      parent_chunk_id   = kInvalidChunkId;
    uint64_t       namespace_id      = kKvStockNamespaceId;
    uint32_t       depth             = 0u; // 0 for tokens [0..127], 1 for [128..255], ...
    uint64_t       kv_payload_digest = 0ULL;
    KvStorageTier  tier              = KvStorageTier::kNone;
    PhysicalPageId ram_page_id       = kInvalidPageId;
    PhysicalPageId nvme_slot_id      = kInvalidPageId;
    uint32_t       pin_count         = 0u;
    uint32_t       child_count       = 0u;
};

struct KvInsertResult {
    KvInsertStatus status          = KvInsertStatus::kInvalidInput;
    KvChunkId      chunk_id        = kInvalidChunkId;
    ChunkKey128    key             = kRootChunkKey;
    KvStorageTier  tier            = KvStorageTier::kNone;
    PhysicalPageId ram_page_id     = kInvalidPageId;
    PhysicalPageId nvme_slot_id    = kInvalidPageId;
    bool           was_promoted    = false;
};

struct KvPrefixInsertResult {
    KvInsertStatus              status              = KvInsertStatus::kInserted;
    size_t                      total_complete_chunks = 0;
    size_t                      newly_inserted_chunks = 0;
    size_t                      already_cached_chunks = 0;
    size_t                      remainder_tail_tokens = 0;
    std::vector<KvChunkId>      chunk_ids;
    std::vector<ChunkKey128>    chunk_keys;
    std::vector<PhysicalPageId> ram_page_ids;
    std::vector<PhysicalPageId> nvme_slot_ids;
    std::vector<KvStorageTier>  tiers;
};

struct KvPrefixMatchResult {
    uint64_t                    namespace_id                = kKvStockNamespaceId;
    size_t                      total_prompt_tokens         = 0;
    size_t                      matched_chunks              = 0;
    size_t                      matched_tokens              = 0;
    size_t                      ram_hit_chunks              = 0;
    size_t                      nvme_hit_chunks             = 0;
    size_t                      contiguous_ram_prefix_chunks = 0;
    // Exact 128-row decoder replay boundary (0-ULP SWA-128 bit-exact reconstruction):
    // When matched_chunks > 0, the decoder replays the last matched 128-token chunk
    // [swa_replay_start_token, swa_replay_end_token) to reconstruct exact SWA-128 state,
    // while the encoder reuses all matched chunks and only prefills uncached_tail_tokens.
    int32_t                     swa_replay_chunk_index      = -1;
    size_t                      swa_replay_start_token      = 0;
    size_t                      swa_replay_end_token        = 0;
    size_t                      swa_replay_row_count        = 0;
    size_t                      uncached_start_token        = 0;
    size_t                      uncached_tail_tokens        = 0;
    size_t                      total_decoder_compute_rows  = 0;
    uint64_t                    kv_bytes_reused_per_rank    = 0ULL;

    std::vector<KvChunkId>      chunk_ids;
    std::vector<ChunkKey128>    chunk_keys;
    std::vector<PhysicalPageId> ram_page_ids;
    std::vector<PhysicalPageId> nvme_slot_ids;
    std::vector<KvStorageTier>  tiers;
    std::vector<uint64_t>       kv_payload_digests;
};

struct KvDbStats {
    uint64_t ram_budget_bytes  = 0ULL;
    uint64_t nvme_budget_bytes = 0ULL;
    uint64_t ram_used_bytes    = 0ULL;
    uint64_t nvme_used_bytes   = 0ULL;
    size_t   max_ram_pages     = 0;
    size_t   max_nvme_pages    = 0;
    size_t   ram_chunks        = 0;
    size_t   nvme_chunks       = 0;
    size_t   pinned_chunks     = 0;
    uint64_t total_pin_refs    = 0ULL;
    uint64_t ram_hits          = 0ULL;
    uint64_t nvme_hits         = 0ULL;
    uint64_t misses            = 0ULL;
    uint64_t inserts           = 0ULL;
    uint64_t ram_evictions     = 0ULL;
    uint64_t nvme_demotions    = 0ULL;
    uint64_t nvme_promotions   = 0ULL;
    uint64_t nvme_evictions    = 0ULL;
};

class ContentAddressedKvDb {
public:
    static constexpr int32_t  kChunkTokens            = kKvChunkTokens;            // 128
    static constexpr uint64_t kKvBytesPerTokenPerRank = ds41::kKvBytesPerTokenPerRank; // 890
    static constexpr uint64_t kChunkBytesPerRank      = kKvChunkBytesPerRank;      // 113,920

    struct Config {
        // Default 23 GiB RAM (~26-27.7M tokens/rank at 890 B/tok) + 256 GiB NVMe tier.
        uint64_t ram_budget_bytes       = 23ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t nvme_budget_bytes      = 256ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t chunk_bytes_per_rank   = kChunkBytesPerRank;
        bool     enable_nvme_demotion   = true;
    };

    ContentAddressedKvDb() : ContentAddressedKvDb(Config{}) {}
    explicit ContentAddressedKvDb(const Config& cfg) : cfg_(cfg) {
        if (cfg_.chunk_bytes_per_rank == 0ULL) {
            cfg_.chunk_bytes_per_rank = kChunkBytesPerRank;
        }
        max_ram_pages_  = static_cast<size_t>(cfg_.ram_budget_bytes / cfg_.chunk_bytes_per_rank);
        max_nvme_pages_ = static_cast<size_t>(cfg_.nvme_budget_bytes / cfg_.chunk_bytes_per_rank);
    }

    static constexpr uint64_t bytes_for_tokens_per_rank(uint64_t num_tokens) noexcept {
        return num_tokens * kKvBytesPerTokenPerRank;
    }

    static constexpr uint64_t estimated_token_capacity(
        uint64_t budget_bytes,
        uint64_t chunk_bytes = kChunkBytesPerRank
    ) noexcept {
        if (chunk_bytes == 0ULL) return 0ULL;
        return (budget_bytes / chunk_bytes) * static_cast<uint64_t>(kChunkTokens);
    }

    const Config& config() const noexcept { return cfg_; }
    size_t max_ram_pages() const noexcept { return max_ram_pages_; }
    size_t max_nvme_pages() const noexcept { return max_nvme_pages_; }
    size_t free_ram_pages() const noexcept {
        return (max_ram_pages_ >= ram_lru_.size()) ? (max_ram_pages_ - ram_lru_.size()) : 0;
    }
    size_t free_nvme_pages() const noexcept {
        return (max_nvme_pages_ >= nvme_lru_.size()) ? (max_nvme_pages_ - nvme_lru_.size()) : 0;
    }

    const KvChunkRecord* find_by_id(KvChunkId chunk_id) const noexcept {
        const auto it = nodes_.find(chunk_id);
        return (it != nodes_.end()) ? &it->second.rec : nullptr;
    }

    const KvChunkRecord* find_by_key(const ChunkKey128& key) const noexcept {
        const auto it = key_to_id_.find(key);
        if (it == key_to_id_.end()) return nullptr;
        return find_by_id(it->second);
    }

    // Insert a single canonical 128-token chunk into the Prefix DAG (RAM tier).
    // Fails closed if parent_key != kRootChunkKey and parent does not exist,
    // or if RAM cannot free a page because all pages are pinned.
    KvInsertResult insert_chunk(
        const ChunkKey128& parent_key,
        const int32_t* tokens_128,
        uint64_t namespace_id,
        uint64_t kv_payload_digest = 0ULL,
        bool pin_on_insert = false,
        bool promote_if_nvme = true
    ) {
        KvInsertResult res;
        if (tokens_128 == nullptr) {
            res.status = KvInsertStatus::kInvalidInput;
            return res;
        }
        const ChunkKey128 key = compute_kv_chunk_key(parent_key, tokens_128, namespace_id);
        res.key = key;

        // Deduplicate if already present in DAG.
        const auto existing_it = key_to_id_.find(key);
        if (existing_it != key_to_id_.end()) {
            const KvChunkId cid = existing_it->second;
            Node& node = nodes_.at(cid);
            bool promoted = false;
            if (promote_if_nvme && node.rec.tier == KvStorageTier::kNvme) {
                promoted = promote_to_ram(cid);
            }
            touch_node_lru(node);
            if (pin_on_insert) {
                (void)pin_chunk(cid);
            }
            res.status       = KvInsertStatus::kAlreadyExists;
            res.chunk_id     = node.rec.chunk_id;
            res.tier         = node.rec.tier;
            res.ram_page_id  = node.rec.ram_page_id;
            res.nvme_slot_id = node.rec.nvme_slot_id;
            res.was_promoted = promoted;
            return res;
        }

        // Validate parent linkage before allocating capacity.
        KvChunkId parent_id = kInvalidChunkId;
        uint32_t  depth     = 0u;
        if (!parent_key.is_zero()) {
            const auto pit = key_to_id_.find(parent_key);
            if (pit == key_to_id_.end()) {
                res.status = KvInsertStatus::kMissingParent;
                return res;
            }
            parent_id = pit->second;
            const Node& pnode = nodes_.at(parent_id);
            if (pnode.rec.namespace_id != namespace_id) {
                res.status = KvInsertStatus::kMissingParent;
                return res;
            }
            depth = pnode.rec.depth + 1u;
        }

        // Ensure RAM capacity (never evicting pinned pages or the parent being linked).
        if (max_ram_pages_ == 0) {
            res.status = KvInsertStatus::kOutOfMemory;
            return res;
        }
        if (ram_lru_.size() >= max_ram_pages_) {
            if (!free_one_ram_page(parent_id)) {
                res.status = KvInsertStatus::kOutOfMemory;
                return res;
            }
        }

        const PhysicalPageId page_id = alloc_ram_page();
        if (page_id == kInvalidPageId) {
            res.status = KvInsertStatus::kOutOfMemory;
            return res;
        }

        const KvChunkId cid = next_chunk_id_++;
        Node node;
        node.rec.chunk_id          = cid;
        node.rec.key               = key;
        node.rec.parent_key        = parent_key;
        node.rec.parent_chunk_id   = parent_id;
        node.rec.namespace_id      = namespace_id;
        node.rec.depth             = depth;
        node.rec.kv_payload_digest = kv_payload_digest;
        node.rec.tier              = KvStorageTier::kRam;
        node.rec.ram_page_id       = page_id;
        node.rec.nvme_slot_id      = kInvalidPageId;
        node.rec.pin_count         = 0u;
        node.rec.child_count       = 0u;

        ram_lru_.push_front(cid);
        node.lru_it = ram_lru_.begin();

        if (parent_id != kInvalidChunkId) {
            ++nodes_.at(parent_id).rec.child_count;
        }

        nodes_.emplace(cid, std::move(node));
        key_to_id_.emplace(key, cid);
        ++inserts_;

        if (pin_on_insert) {
            (void)pin_chunk(cid);
        }

        const Node& inserted = nodes_.at(cid);
        res.status       = KvInsertStatus::kInserted;
        res.chunk_id     = cid;
        res.tier         = inserted.rec.tier;
        res.ram_page_id  = inserted.rec.ram_page_id;
        res.nvme_slot_id = inserted.rec.nvme_slot_id;
        res.was_promoted = false;
        return res;
    }

    // Inserts all complete 128-token chunks in `tokens` under `namespace_id`.
    // If `pin_on_insert == true`, pins every chunk in the inserted/matched prefix;
    // on partial OOM failure, rolls back pins acquired during this call so zero
    // pins leak.
    KvPrefixInsertResult insert_prefix(
        const std::vector<int32_t>& tokens,
        uint64_t namespace_id,
        const std::vector<uint64_t>* kv_payload_digests = nullptr,
        bool pin_on_insert = false
    ) {
        KvPrefixInsertResult out;
        const size_t n_chunks = tokens.size() / static_cast<size_t>(kChunkTokens);
        out.total_complete_chunks = n_chunks;
        out.remainder_tail_tokens = tokens.size() % static_cast<size_t>(kChunkTokens);

        if (kv_payload_digests != nullptr && kv_payload_digests->size() < n_chunks) {
            out.status = KvInsertStatus::kInvalidInput;
            return out;
        }

        out.chunk_ids.reserve(n_chunks);
        out.chunk_keys.reserve(n_chunks);
        out.ram_page_ids.reserve(n_chunks);
        out.nvme_slot_ids.reserve(n_chunks);
        out.tiers.reserve(n_chunks);

        // When pin_on_insert == true, track acquired pins so any mid-prefix OOM
        // rolls back cleanly with zero leaked pins. When pin_on_insert == false,
        // ancestors already have child_count >= 1 (cannot be dropped) and the
        // immediate parent is protected via parent_id, allowing long unpinned
        // prefixes to spill earlier chunks seamlessly to NVMe!
        std::vector<KvChunkId> acquired_pins;
        if (pin_on_insert) {
            acquired_pins.reserve(n_chunks);
        }

        ChunkKey128 parent = kRootChunkKey;
        for (size_t c = 0; c < n_chunks; ++c) {
            const int32_t* ptr = tokens.data() + c * static_cast<size_t>(kChunkTokens);
            const uint64_t digest =
                (kv_payload_digests != nullptr) ? (*kv_payload_digests)[c] : 0ULL;
            const KvInsertResult ir = insert_chunk(
                parent, ptr, namespace_id, digest, pin_on_insert, /*promote_if_nvme=*/true);
            if (ir.status != KvInsertStatus::kInserted &&
                ir.status != KvInsertStatus::kAlreadyExists) {
                if (pin_on_insert) {
                    unpin_chunks(acquired_pins);
                }
                out.status = ir.status;
                return out;
            }
            if (pin_on_insert) {
                acquired_pins.push_back(ir.chunk_id);
            }
            if (ir.status == KvInsertStatus::kInserted) {
                ++out.newly_inserted_chunks;
            } else {
                ++out.already_cached_chunks;
            }
            out.chunk_ids.push_back(ir.chunk_id);
            out.chunk_keys.push_back(ir.key);
            out.ram_page_ids.push_back(ir.ram_page_id);
            out.nvme_slot_ids.push_back(ir.nvme_slot_id);
            out.tiers.push_back(ir.tier);
            parent = ir.key;
        }

        out.status = (out.newly_inserted_chunks > 0 || n_chunks == 0)
                         ? KvInsertStatus::kInserted
                         : KvInsertStatus::kAlreadyExists;
        return out;
    }

    // O(1)-per-chunk prefix-chain match updating LRU recency & hit/miss counters.
    KvPrefixMatchResult match_prefix(
        const std::vector<int32_t>& tokens,
        uint64_t namespace_id
    ) {
        return match_prefix_impl(tokens.data(), tokens.size(), namespace_id, /*mutate_lru_and_stats=*/true);
    }

    // Read-only O(1)-per-chunk prefix-chain match (safe for const planners / inspectors).
    KvPrefixMatchResult match_prefix_readonly(
        const std::vector<int32_t>& tokens,
        uint64_t namespace_id
    ) const {
        return match_prefix_readonly_impl(tokens.data(), tokens.size(), namespace_id);
    }

    bool pin_chunk(KvChunkId chunk_id) noexcept {
        const auto it = nodes_.find(chunk_id);
        if (it == nodes_.end()) return false;
        Node& node = it->second;
        if (node.rec.pin_count == 0u) {
            ++pinned_chunks_;
        }
        ++node.rec.pin_count;
        ++total_pin_refs_;
        touch_node_lru(node);
        return true;
    }

    bool unpin_chunk(KvChunkId chunk_id) noexcept {
        const auto it = nodes_.find(chunk_id);
        if (it == nodes_.end()) return false;
        Node& node = it->second;
        if (node.rec.pin_count == 0u) return false;
        --node.rec.pin_count;
        --total_pin_refs_;
        if (node.rec.pin_count == 0u) {
            --pinned_chunks_;
        }
        return true;
    }

    size_t pin_chunks(const std::vector<KvChunkId>& chunk_ids) noexcept {
        size_t pinned = 0;
        for (KvChunkId cid : chunk_ids) {
            if (pin_chunk(cid)) ++pinned;
        }
        return pinned;
    }

    size_t unpin_chunks(const std::vector<KvChunkId>& chunk_ids) noexcept {
        size_t unpinned = 0;
        for (KvChunkId cid : chunk_ids) {
            if (unpin_chunk(cid)) ++unpinned;
        }
        return unpinned;
    }

    // Promotes an NVMe-resident chunk into RAM.
    // Supports atomic 1-for-1 RAM<->NVMe page swap when both tiers are 100% full!
    bool promote_to_ram(KvChunkId chunk_id) {
        const auto it = nodes_.find(chunk_id);
        if (it == nodes_.end()) return false;
        Node& target = it->second;
        if (target.rec.tier == KvStorageTier::kRam) {
            touch_node_lru(target);
            return true;
        }
        if (target.rec.tier != KvStorageTier::kNvme || max_ram_pages_ == 0) {
            return false;
        }

        // Fast path: free RAM page available directly.
        if (ram_lru_.size() < max_ram_pages_) {
            const PhysicalPageId ram_page = alloc_ram_page();
            if (ram_page == kInvalidPageId) return false;
            const PhysicalPageId old_nvme = target.rec.nvme_slot_id;
            nvme_lru_.erase(target.lru_it);
            recycle_nvme_slot(old_nvme);

            target.rec.tier         = KvStorageTier::kRam;
            target.rec.ram_page_id  = ram_page;
            target.rec.nvme_slot_id = kInvalidPageId;
            ram_lru_.push_front(chunk_id);
            target.lru_it = ram_lru_.begin();
            ++nvme_promotions_;
            return true;
        }

        // Full RAM path: prefer 1-for-1 swap with LRU unpinned RAM page if NVMe demotion is enabled.
        if (cfg_.enable_nvme_demotion && max_nvme_pages_ > 0) {
            const KvChunkId victim_id = find_lru_unpinned_ram(chunk_id);
            if (victim_id != kInvalidChunkId) {
                Node& victim = nodes_.at(victim_id);
                const PhysicalPageId swap_ram  = victim.rec.ram_page_id;
                const PhysicalPageId swap_nvme = target.rec.nvme_slot_id;

                ram_lru_.erase(victim.lru_it);
                nvme_lru_.erase(target.lru_it);

                victim.rec.tier         = KvStorageTier::kNvme;
                victim.rec.ram_page_id  = kInvalidPageId;
                victim.rec.nvme_slot_id = swap_nvme;
                nvme_lru_.push_front(victim_id);
                victim.lru_it = nvme_lru_.begin();

                target.rec.tier         = KvStorageTier::kRam;
                target.rec.ram_page_id  = swap_ram;
                target.rec.nvme_slot_id = kInvalidPageId;
                ram_lru_.push_front(chunk_id);
                target.lru_it = ram_lru_.begin();

                ++nvme_demotions_;
                ++nvme_promotions_;
                return true;
            }
        }

        // Fallback: drop an unpinned RAM leaf to free a page.
        if (!drop_one_ram_leaf(chunk_id)) {
            return false;
        }
        const PhysicalPageId ram_page = alloc_ram_page();
        if (ram_page == kInvalidPageId) return false;
        const PhysicalPageId old_nvme = target.rec.nvme_slot_id;
        nvme_lru_.erase(target.lru_it);
        recycle_nvme_slot(old_nvme);

        target.rec.tier         = KvStorageTier::kRam;
        target.rec.ram_page_id  = ram_page;
        target.rec.nvme_slot_id = kInvalidPageId;
        ram_lru_.push_front(chunk_id);
        target.lru_it = ram_lru_.begin();
        ++nvme_promotions_;
        return true;
    }

    // Explicitly demotes an unpinned RAM chunk to NVMe.
    bool demote_to_nvme(KvChunkId chunk_id) {
        if (!cfg_.enable_nvme_demotion || max_nvme_pages_ == 0) return false;
        const auto it = nodes_.find(chunk_id);
        if (it == nodes_.end()) return false;
        Node& node = it->second;
        if (node.rec.tier != KvStorageTier::kRam || node.rec.pin_count > 0u) {
            return false;
        }
        if (nvme_lru_.size() >= max_nvme_pages_) {
            if (!drop_one_nvme_leaf(chunk_id)) {
                return false;
            }
        }
        const PhysicalPageId nvme_slot = alloc_nvme_slot();
        if (nvme_slot == kInvalidPageId) return false;

        const PhysicalPageId old_ram = node.rec.ram_page_id;
        ram_lru_.erase(node.lru_it);
        recycle_ram_page(old_ram);

        node.rec.tier         = KvStorageTier::kNvme;
        node.rec.ram_page_id  = kInvalidPageId;
        node.rec.nvme_slot_id = nvme_slot;
        nvme_lru_.push_front(chunk_id);
        node.lru_it = nvme_lru_.begin();
        ++nvme_demotions_;
        return true;
    }

    KvDbStats stats() const noexcept {
        KvDbStats s;
        s.ram_budget_bytes  = cfg_.ram_budget_bytes;
        s.nvme_budget_bytes = cfg_.nvme_budget_bytes;
        s.ram_used_bytes    = static_cast<uint64_t>(ram_lru_.size()) * cfg_.chunk_bytes_per_rank;
        s.nvme_used_bytes   = static_cast<uint64_t>(nvme_lru_.size()) * cfg_.chunk_bytes_per_rank;
        s.max_ram_pages     = max_ram_pages_;
        s.max_nvme_pages    = max_nvme_pages_;
        s.ram_chunks        = ram_lru_.size();
        s.nvme_chunks       = nvme_lru_.size();
        s.pinned_chunks     = pinned_chunks_;
        s.total_pin_refs    = total_pin_refs_;
        s.ram_hits          = ram_hits_;
        s.nvme_hits         = nvme_hits_;
        s.misses            = misses_;
        s.inserts           = inserts_;
        s.ram_evictions     = ram_evictions_;
        s.nvme_demotions    = nvme_demotions_;
        s.nvme_promotions   = nvme_promotions_;
        s.nvme_evictions    = nvme_evictions_;
        return s;
    }

private:
    struct Node {
        KvChunkRecord                  rec;
        std::list<KvChunkId>::iterator lru_it;
    };

    void finalize_match_boundaries(KvPrefixMatchResult& res) const noexcept {
        res.matched_tokens = res.matched_chunks * static_cast<size_t>(kChunkTokens);
        res.kv_bytes_reused_per_rank =
            static_cast<uint64_t>(res.matched_chunks) * cfg_.chunk_bytes_per_rank;

        if (res.matched_chunks > 0) {
            res.swa_replay_chunk_index = static_cast<int32_t>(res.matched_chunks - 1);
            res.swa_replay_start_token =
                (res.matched_chunks - 1) * static_cast<size_t>(kChunkTokens);
            res.swa_replay_end_token   = res.matched_tokens;
            res.swa_replay_row_count   = static_cast<size_t>(kChunkTokens);
        } else {
            res.swa_replay_chunk_index = -1;
            res.swa_replay_start_token = 0;
            res.swa_replay_end_token   = 0;
            res.swa_replay_row_count   = 0;
        }
        res.uncached_start_token = res.matched_tokens;
        res.uncached_tail_tokens =
            (res.total_prompt_tokens >= res.matched_tokens)
                ? (res.total_prompt_tokens - res.matched_tokens)
                : 0;
        res.total_decoder_compute_rows = res.swa_replay_row_count + res.uncached_tail_tokens;
    }

    KvPrefixMatchResult match_prefix_impl(
        const int32_t* tokens,
        size_t num_tokens,
        uint64_t namespace_id,
        bool mutate_lru_and_stats
    ) {
        KvPrefixMatchResult res;
        res.namespace_id        = namespace_id;
        res.total_prompt_tokens = num_tokens;
        const size_t n_chunks   = num_tokens / static_cast<size_t>(kChunkTokens);
        if (tokens == nullptr || n_chunks == 0) {
            finalize_match_boundaries(res);
            return res;
        }

        res.chunk_ids.reserve(n_chunks);
        res.chunk_keys.reserve(n_chunks);
        res.ram_page_ids.reserve(n_chunks);
        res.nvme_slot_ids.reserve(n_chunks);
        res.tiers.reserve(n_chunks);
        res.kv_payload_digests.reserve(n_chunks);

        ChunkKey128 parent = kRootChunkKey;
        bool ram_prefix_open = true;
        for (size_t c = 0; c < n_chunks; ++c) {
            const ChunkKey128 key =
                compute_kv_chunk_key(parent, tokens + c * static_cast<size_t>(kChunkTokens), namespace_id);
            const auto it = key_to_id_.find(key);
            if (it == key_to_id_.end()) {
                if (mutate_lru_and_stats) ++misses_;
                break;
            }
            Node& node = nodes_.at(it->second);
            if (node.rec.namespace_id != namespace_id) {
                if (mutate_lru_and_stats) ++misses_;
                break;
            }
            if (mutate_lru_and_stats) {
                touch_node_lru(node);
                if (node.rec.tier == KvStorageTier::kRam) {
                    ++ram_hits_;
                } else if (node.rec.tier == KvStorageTier::kNvme) {
                    ++nvme_hits_;
                }
            }
            if (node.rec.tier == KvStorageTier::kRam) {
                ++res.ram_hit_chunks;
                if (ram_prefix_open) ++res.contiguous_ram_prefix_chunks;
            } else {
                ++res.nvme_hit_chunks;
                ram_prefix_open = false;
            }
            res.chunk_ids.push_back(node.rec.chunk_id);
            res.chunk_keys.push_back(node.rec.key);
            res.ram_page_ids.push_back(node.rec.ram_page_id);
            res.nvme_slot_ids.push_back(node.rec.nvme_slot_id);
            res.tiers.push_back(node.rec.tier);
            res.kv_payload_digests.push_back(node.rec.kv_payload_digest);
            parent = key;
        }
        res.matched_chunks = res.chunk_ids.size();
        finalize_match_boundaries(res);
        return res;
    }

    KvPrefixMatchResult match_prefix_readonly_impl(
        const int32_t* tokens,
        size_t num_tokens,
        uint64_t namespace_id
    ) const {
        KvPrefixMatchResult res;
        res.namespace_id        = namespace_id;
        res.total_prompt_tokens = num_tokens;
        const size_t n_chunks   = num_tokens / static_cast<size_t>(kChunkTokens);
        if (tokens == nullptr || n_chunks == 0) {
            finalize_match_boundaries(res);
            return res;
        }

        res.chunk_ids.reserve(n_chunks);
        res.chunk_keys.reserve(n_chunks);
        res.ram_page_ids.reserve(n_chunks);
        res.nvme_slot_ids.reserve(n_chunks);
        res.tiers.reserve(n_chunks);
        res.kv_payload_digests.reserve(n_chunks);

        ChunkKey128 parent = kRootChunkKey;
        bool ram_prefix_open = true;
        for (size_t c = 0; c < n_chunks; ++c) {
            const ChunkKey128 key =
                compute_kv_chunk_key(parent, tokens + c * static_cast<size_t>(kChunkTokens), namespace_id);
            const auto it = key_to_id_.find(key);
            if (it == key_to_id_.end()) break;
            const Node& node = nodes_.at(it->second);
            if (node.rec.namespace_id != namespace_id) break;

            if (node.rec.tier == KvStorageTier::kRam) {
                ++res.ram_hit_chunks;
                if (ram_prefix_open) ++res.contiguous_ram_prefix_chunks;
            } else {
                ++res.nvme_hit_chunks;
                ram_prefix_open = false;
            }
            res.chunk_ids.push_back(node.rec.chunk_id);
            res.chunk_keys.push_back(node.rec.key);
            res.ram_page_ids.push_back(node.rec.ram_page_id);
            res.nvme_slot_ids.push_back(node.rec.nvme_slot_id);
            res.tiers.push_back(node.rec.tier);
            res.kv_payload_digests.push_back(node.rec.kv_payload_digest);
            parent = key;
        }
        res.matched_chunks = res.chunk_ids.size();
        finalize_match_boundaries(res);
        return res;
    }

    void touch_node_lru(Node& node) noexcept {
        if (node.rec.tier == KvStorageTier::kRam) {
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, node.lru_it);
        } else if (node.rec.tier == KvStorageTier::kNvme) {
            nvme_lru_.splice(nvme_lru_.begin(), nvme_lru_, node.lru_it);
        }
    }

    PhysicalPageId alloc_ram_page() {
        if (!recycled_ram_pages_.empty()) {
            const PhysicalPageId id = recycled_ram_pages_.back();
            recycled_ram_pages_.pop_back();
            return id;
        }
        if (next_ram_page_id_ < static_cast<PhysicalPageId>(max_ram_pages_)) {
            return next_ram_page_id_++;
        }
        return kInvalidPageId;
    }

    void recycle_ram_page(PhysicalPageId page_id) {
        if (page_id != kInvalidPageId) {
            recycled_ram_pages_.push_back(page_id);
        }
    }

    PhysicalPageId alloc_nvme_slot() {
        if (!recycled_nvme_slots_.empty()) {
            const PhysicalPageId id = recycled_nvme_slots_.back();
            recycled_nvme_slots_.pop_back();
            return id;
        }
        if (next_nvme_slot_id_ < static_cast<PhysicalPageId>(max_nvme_pages_)) {
            return next_nvme_slot_id_++;
        }
        return kInvalidPageId;
    }

    void recycle_nvme_slot(PhysicalPageId slot_id) {
        if (slot_id != kInvalidPageId) {
            recycled_nvme_slots_.push_back(slot_id);
        }
    }

    KvChunkId find_lru_unpinned_ram(KvChunkId protected_id) const noexcept {
        for (auto rit = ram_lru_.rbegin(); rit != ram_lru_.rend(); ++rit) {
            const KvChunkId cid = *rit;
            if (cid == protected_id) continue;
            const Node& node = nodes_.at(cid);
            if (node.rec.pin_count == 0u) {
                return cid;
            }
        }
        return kInvalidChunkId;
    }

    bool drop_one_nvme_leaf(KvChunkId protected_id) {
        for (auto rit = nvme_lru_.rbegin(); rit != nvme_lru_.rend(); ++rit) {
            const KvChunkId cid = *rit;
            if (cid == protected_id) continue;
            Node& node = nodes_.at(cid);
            if (node.rec.pin_count == 0u && node.rec.child_count == 0u) {
                const PhysicalPageId slot = node.rec.nvme_slot_id;
                const ChunkKey128    key  = node.rec.key;
                const KvChunkId      pid  = node.rec.parent_chunk_id;
                nvme_lru_.erase(node.lru_it);
                recycle_nvme_slot(slot);
                if (pid != kInvalidChunkId) {
                    const auto pit = nodes_.find(pid);
                    if (pit != nodes_.end() && pit->second.rec.child_count > 0u) {
                        --pit->second.rec.child_count;
                    }
                }
                key_to_id_.erase(key);
                nodes_.erase(cid);
                ++nvme_evictions_;
                return true;
            }
        }
        return false;
    }

    bool drop_one_ram_leaf(KvChunkId protected_id) {
        for (auto rit = ram_lru_.rbegin(); rit != ram_lru_.rend(); ++rit) {
            const KvChunkId cid = *rit;
            if (cid == protected_id) continue;
            Node& node = nodes_.at(cid);
            if (node.rec.pin_count == 0u && node.rec.child_count == 0u) {
                const PhysicalPageId page = node.rec.ram_page_id;
                const ChunkKey128    key  = node.rec.key;
                const KvChunkId      pid  = node.rec.parent_chunk_id;
                ram_lru_.erase(node.lru_it);
                recycle_ram_page(page);
                if (pid != kInvalidChunkId) {
                    const auto pit = nodes_.find(pid);
                    if (pit != nodes_.end() && pit->second.rec.child_count > 0u) {
                        --pit->second.rec.child_count;
                    }
                }
                key_to_id_.erase(key);
                nodes_.erase(cid);
                ++ram_evictions_;
                return true;
            }
        }
        return false;
    }

    // Frees 1 RAM page: prefers demoting LRU unpinned RAM chunk to NVMe if enabled,
    // falling back to leaf-first RAM eviction so DAG integrity & pinned pages are never broken.
    bool free_one_ram_page(KvChunkId protected_id) {
        if (cfg_.enable_nvme_demotion && max_nvme_pages_ > 0) {
            const KvChunkId victim_id = find_lru_unpinned_ram(protected_id);
            if (victim_id != kInvalidChunkId) {
                bool nvme_ready = (nvme_lru_.size() < max_nvme_pages_);
                if (!nvme_ready) {
                    nvme_ready = drop_one_nvme_leaf(protected_id);
                }
                if (nvme_ready) {
                    const PhysicalPageId nvme_slot = alloc_nvme_slot();
                    if (nvme_slot != kInvalidPageId) {
                        Node& victim = nodes_.at(victim_id);
                        const PhysicalPageId old_ram = victim.rec.ram_page_id;
                        ram_lru_.erase(victim.lru_it);
                        recycle_ram_page(old_ram);

                        victim.rec.tier         = KvStorageTier::kNvme;
                        victim.rec.ram_page_id  = kInvalidPageId;
                        victim.rec.nvme_slot_id = nvme_slot;
                        nvme_lru_.push_front(victim_id);
                        victim.lru_it = nvme_lru_.begin();
                        ++nvme_demotions_;
                        return true;
                    }
                }
            }
        }
        return drop_one_ram_leaf(protected_id);
    }

    Config cfg_;
    size_t max_ram_pages_  = 0;
    size_t max_nvme_pages_ = 0;

    KvChunkId      next_chunk_id_     = 1ULL;
    PhysicalPageId next_ram_page_id_  = 0LL;
    PhysicalPageId next_nvme_slot_id_ = 0LL;

    std::vector<PhysicalPageId> recycled_ram_pages_;
    std::vector<PhysicalPageId> recycled_nvme_slots_;

    std::list<KvChunkId> ram_lru_;
    std::list<KvChunkId> nvme_lru_;

    std::unordered_map<KvChunkId, Node>                       nodes_;
    std::unordered_map<ChunkKey128, KvChunkId, ChunkKey128Hash> key_to_id_;

    size_t   pinned_chunks_   = 0;
    uint64_t total_pin_refs_  = 0ULL;
    uint64_t ram_hits_        = 0ULL;
    uint64_t nvme_hits_       = 0ULL;
    uint64_t misses_          = 0ULL;
    uint64_t inserts_         = 0ULL;
    uint64_t ram_evictions_   = 0ULL;
    uint64_t nvme_demotions_  = 0ULL;
    uint64_t nvme_promotions_ = 0ULL;
    uint64_t nvme_evictions_  = 0ULL;
};

// ============================================================================
// 2. SharedLoadFlashMlaPlanner (Astra #E §E10)
//
// Groups F concurrent agentic forks sharing physical RAM prefix pages in
// ContentAddressedKvDb into Shared-Prefix Waves so FlashMLA loads the shared
// 64K-512K KV prefix ONCE across all F forks while strictly isolating each
// branch's private tail and exact SWA-128 window boundary.
// ============================================================================
struct ForkRequest {
    uint64_t             request_id        = 0ULL;
    uint64_t             namespace_id      = kKvStockNamespaceId;
    std::vector<int32_t> tokens;
    int32_t              decode_query_rows = 1;
};

struct BranchExecutionPlan {
    uint64_t                    request_id                   = 0ULL;
    uint64_t                    namespace_id                 = kKvStockNamespaceId;
    int32_t                     decode_query_rows            = 1;
    size_t                      total_tokens                 = 0;
    size_t                      shared_prefix_chunks         = 0;
    size_t                      shared_prefix_tokens         = 0;
    size_t                      private_cached_ram_chunks    = 0;
    std::vector<KvChunkId>      private_cached_chunk_ids;
    std::vector<PhysicalPageId> private_cached_ram_pages;
    size_t                      private_uncached_tail_tokens = 0;
    size_t                      private_total_tail_tokens    = 0;
    size_t                      nvme_pending_chunks          = 0;
    // Exact SWA-128 window & decoder replay boundaries for this branch:
    size_t                      swa_window_start_token       = 0;
    size_t                      swa_window_end_token         = 0;
    size_t                      decoder_replay_start_token   = 0;
    size_t                      decoder_replay_rows          = 0;
    bool                        crosses_shared_to_private_swa = false;
};

struct SharedPrefixWave {
    uint32_t                         wave_id                              = 0u;
    uint64_t                         namespace_id                         = kKvStockNamespaceId;
    size_t                           shared_prefix_chunks                 = 0;
    size_t                           shared_prefix_tokens                 = 0;
    std::vector<KvChunkId>           shared_chunk_ids;
    std::vector<PhysicalPageId>      shared_ram_page_ids;
    std::vector<BranchExecutionPlan> branches;

    // Exact per-rank KV DRAM traffic accounting:
    uint64_t                         naive_shared_prefix_kv_bytes_per_rank   = 0ULL;
    uint64_t                         planned_shared_prefix_kv_bytes_per_rank = 0ULL;
    double                           shared_prefix_read_reduction_ratio      = 1.0;
    uint64_t                         private_tail_kv_bytes_per_rank          = 0ULL;
    uint64_t                         naive_total_kv_bytes_per_rank           = 0ULL;
    uint64_t                         planned_total_kv_bytes_per_rank         = 0ULL;
    double                           total_kv_read_reduction_ratio           = 1.0;
};

struct FlashMlaWavePlan {
    std::vector<SharedPrefixWave> waves;
    size_t                        total_requests                          = 0;
    size_t                        total_waves                             = 0;
    uint64_t                      naive_shared_prefix_kv_bytes_per_rank   = 0ULL;
    uint64_t                      planned_shared_prefix_kv_bytes_per_rank = 0ULL;
    double                        shared_prefix_read_reduction_ratio      = 1.0;
    uint64_t                      naive_total_kv_bytes_per_rank           = 0ULL;
    uint64_t                      planned_total_kv_bytes_per_rank         = 0ULL;
    double                        total_kv_read_reduction_ratio           = 1.0;
    uint64_t                      kv_bytes_saved_per_rank                 = 0ULL;
};

class SharedLoadFlashMlaPlanner {
public:
    struct Config {
        size_t   min_shared_chunks      = 1;
        size_t   max_forks_per_wave     = static_cast<size_t>(kMaxSlots); // 64
        uint64_t kv_bytes_per_tok_rank  = kKvBytesPerTokenPerRank;        // 890
    };

    SharedLoadFlashMlaPlanner() : SharedLoadFlashMlaPlanner(Config{}) {}
    explicit SharedLoadFlashMlaPlanner(const Config& cfg) : cfg_(cfg) {
        if (cfg_.max_forks_per_wave == 0) cfg_.max_forks_per_wave = 1;
        if (cfg_.kv_bytes_per_tok_rank == 0ULL) cfg_.kv_bytes_per_tok_rank = kKvBytesPerTokenPerRank;
    }

    FlashMlaWavePlan plan(
        const ContentAddressedKvDb& db,
        const std::vector<ForkRequest>& requests
    ) const {
        FlashMlaWavePlan plan_out;
        plan_out.total_requests = requests.size();
        if (requests.empty()) return plan_out;

        // Canonical TP4-invariant ordering by (namespace_id, request_id, original_index).
        std::vector<MatchedFork> matched;
        matched.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            MatchedFork mf;
            mf.req   = &requests[i];
            mf.order = i;
            mf.match = db.match_prefix_readonly(requests[i].tokens, requests[i].namespace_id);
            matched.push_back(std::move(mf));
        }

        std::sort(matched.begin(), matched.end(), [](const MatchedFork& a, const MatchedFork& b) {
            if (a.req->namespace_id != b.req->namespace_id) {
                return a.req->namespace_id < b.req->namespace_id;
            }
            if (a.req->request_id != b.req->request_id) {
                return a.req->request_id < b.req->request_id;
            }
            return a.order < b.order;
        });

        // Bucket by (namespace_id, root_ram_chunk_id). Requests without RAM prefix hits
        // go straight to singleton waves.
        struct BucketKey {
            uint64_t  ns_id   = 0ULL;
            KvChunkId root_id = kInvalidChunkId;
            bool operator<(const BucketKey& o) const noexcept {
                if (ns_id != o.ns_id) return ns_id < o.ns_id;
                return root_id < o.root_id;
            }
        };

        std::vector<size_t> singleton_indices;
        std::vector<std::pair<BucketKey, std::vector<size_t>>> buckets;

        for (size_t i = 0; i < matched.size(); ++i) {
            if (matched[i].match.contiguous_ram_prefix_chunks < cfg_.min_shared_chunks ||
                matched[i].match.chunk_ids.empty()) {
                singleton_indices.push_back(i);
                continue;
            }
            const BucketKey bk{matched[i].req->namespace_id, matched[i].match.chunk_ids[0]};
            bool found = false;
            for (auto& kv : buckets) {
                if (kv.first.ns_id == bk.ns_id && kv.first.root_id == bk.root_id) {
                    kv.second.push_back(i);
                    found = true;
                    break;
                }
            }
            if (!found) {
                buckets.push_back({bk, {i}});
            }
        }

        // Sort buckets deterministically by (namespace_id, root_chunk_id).
        std::sort(buckets.begin(), buckets.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<WaveSpec> specs;
        for (const auto& kv : buckets) {
            partition_bucket_optimal(matched, kv.second, /*depth=*/0, specs);
        }
        for (size_t idx : singleton_indices) {
            WaveSpec ws;
            ws.shared_chunks = 0;
            ws.member_indices.push_back(idx);
            specs.push_back(std::move(ws));
        }

        // Emit SharedPrefixWaves with exact physical page lists and byte-reduction math.
        uint32_t next_wave_id = 0u;
        for (auto& ws : specs) {
            std::sort(ws.member_indices.begin(), ws.member_indices.end(),
                      [&matched](size_t a, size_t b) {
                          if (matched[a].req->request_id != matched[b].req->request_id) {
                              return matched[a].req->request_id < matched[b].req->request_id;
                          }
                          return matched[a].order < matched[b].order;
                      });

            // Split oversized groups into waves of at most max_forks_per_wave.
            for (size_t off = 0; off < ws.member_indices.size(); off += cfg_.max_forks_per_wave) {
                const size_t end = std::min(ws.member_indices.size(), off + cfg_.max_forks_per_wave);
                SharedPrefixWave wave;
                wave.wave_id      = next_wave_id++;
                wave.namespace_id = matched[ws.member_indices[off]].req->namespace_id;

                // Recompute exact common RAM-resident prefix across the wave members.
                size_t common_chunks = matched[ws.member_indices[off]].match.contiguous_ram_prefix_chunks;
                for (size_t m = off + 1; m < end; ++m) {
                    const auto& ref_match = matched[ws.member_indices[off]].match;
                    const auto& cur_match = matched[ws.member_indices[m]].match;
                    const size_t lim = std::min(common_chunks, cur_match.contiguous_ram_prefix_chunks);
                    size_t lcp = 0;
                    while (lcp < lim &&
                           ref_match.chunk_ids[lcp] == cur_match.chunk_ids[lcp] &&
                           ref_match.ram_page_ids[lcp] == cur_match.ram_page_ids[lcp]) {
                        ++lcp;
                    }
                    common_chunks = lcp;
                }

                // If only 1 fork in this wave, it can still treat its RAM prefix as
                // shared_prefix_chunks (for uniform execution) with 1.0x ratio, OR
                // for F >= 2 all F forks share those exact pages loaded ONCE!
                wave.shared_prefix_chunks = (common_chunks >= cfg_.min_shared_chunks) ? common_chunks : 0;
                wave.shared_prefix_tokens =
                    wave.shared_prefix_chunks * static_cast<size_t>(kKvChunkTokens);

                const auto& rep = matched[ws.member_indices[off]].match;
                wave.shared_chunk_ids.assign(
                    rep.chunk_ids.begin(),
                    rep.chunk_ids.begin() + static_cast<std::ptrdiff_t>(wave.shared_prefix_chunks));
                wave.shared_ram_page_ids.assign(
                    rep.ram_page_ids.begin(),
                    rep.ram_page_ids.begin() + static_cast<std::ptrdiff_t>(wave.shared_prefix_chunks));

                wave.branches.reserve(end - off);
                for (size_t m = off; m < end; ++m) {
                    const MatchedFork& mf = matched[ws.member_indices[m]];
                    BranchExecutionPlan bp;
                    bp.request_id           = mf.req->request_id;
                    bp.namespace_id         = mf.req->namespace_id;
                    bp.decode_query_rows    = std::max(1, mf.req->decode_query_rows);
                    bp.total_tokens         = mf.req->tokens.size();
                    bp.shared_prefix_chunks = wave.shared_prefix_chunks;
                    bp.shared_prefix_tokens = wave.shared_prefix_tokens;

                    const size_t ram_chunks = mf.match.contiguous_ram_prefix_chunks;
                    if (ram_chunks > wave.shared_prefix_chunks) {
                        bp.private_cached_ram_chunks = ram_chunks - wave.shared_prefix_chunks;
                        bp.private_cached_chunk_ids.assign(
                            mf.match.chunk_ids.begin() + static_cast<std::ptrdiff_t>(wave.shared_prefix_chunks),
                            mf.match.chunk_ids.begin() + static_cast<std::ptrdiff_t>(ram_chunks));
                        bp.private_cached_ram_pages.assign(
                            mf.match.ram_page_ids.begin() + static_cast<std::ptrdiff_t>(wave.shared_prefix_chunks),
                            mf.match.ram_page_ids.begin() + static_cast<std::ptrdiff_t>(ram_chunks));
                    }

                    bp.nvme_pending_chunks = mf.match.nvme_hit_chunks;
                    const size_t ram_tokens = ram_chunks * static_cast<size_t>(kKvChunkTokens);
                    bp.private_uncached_tail_tokens =
                        (bp.total_tokens >= ram_tokens) ? (bp.total_tokens - ram_tokens) : 0;
                    bp.private_total_tail_tokens =
                        (bp.total_tokens >= bp.shared_prefix_tokens)
                            ? (bp.total_tokens - bp.shared_prefix_tokens)
                            : 0;

                    bp.swa_window_end_token = bp.total_tokens;
                    bp.swa_window_start_token =
                        (bp.total_tokens > static_cast<size_t>(kSwaWindow))
                            ? (bp.total_tokens - static_cast<size_t>(kSwaWindow))
                            : 0;
                    bp.decoder_replay_start_token = mf.match.swa_replay_start_token;
                    bp.decoder_replay_rows        = mf.match.swa_replay_row_count;
                    bp.crosses_shared_to_private_swa =
                        (bp.shared_prefix_tokens > 0 &&
                         bp.swa_window_start_token < bp.shared_prefix_tokens &&
                         bp.private_total_tail_tokens > 0);

                    wave.private_tail_kv_bytes_per_rank +=
                        static_cast<uint64_t>(bp.private_total_tail_tokens) * cfg_.kv_bytes_per_tok_rank;
                    wave.branches.push_back(std::move(bp));
                }

                const uint64_t F = static_cast<uint64_t>(wave.branches.size());
                const uint64_t one_shared_bytes =
                    static_cast<uint64_t>(wave.shared_prefix_tokens) * cfg_.kv_bytes_per_tok_rank;

                wave.naive_shared_prefix_kv_bytes_per_rank   = F * one_shared_bytes;
                wave.planned_shared_prefix_kv_bytes_per_rank = (F > 0ULL) ? one_shared_bytes : 0ULL;
                wave.shared_prefix_read_reduction_ratio =
                    (wave.planned_shared_prefix_kv_bytes_per_rank > 0ULL)
                        ? static_cast<double>(wave.naive_shared_prefix_kv_bytes_per_rank) /
                              static_cast<double>(wave.planned_shared_prefix_kv_bytes_per_rank)
                        : 1.0;

                wave.naive_total_kv_bytes_per_rank =
                    wave.naive_shared_prefix_kv_bytes_per_rank + wave.private_tail_kv_bytes_per_rank;
                wave.planned_total_kv_bytes_per_rank =
                    wave.planned_shared_prefix_kv_bytes_per_rank + wave.private_tail_kv_bytes_per_rank;
                wave.total_kv_read_reduction_ratio =
                    (wave.planned_total_kv_bytes_per_rank > 0ULL)
                        ? static_cast<double>(wave.naive_total_kv_bytes_per_rank) /
                              static_cast<double>(wave.planned_total_kv_bytes_per_rank)
                        : 1.0;

                plan_out.naive_shared_prefix_kv_bytes_per_rank   += wave.naive_shared_prefix_kv_bytes_per_rank;
                plan_out.planned_shared_prefix_kv_bytes_per_rank += wave.planned_shared_prefix_kv_bytes_per_rank;
                plan_out.naive_total_kv_bytes_per_rank           += wave.naive_total_kv_bytes_per_rank;
                plan_out.planned_total_kv_bytes_per_rank         += wave.planned_total_kv_bytes_per_rank;
                plan_out.waves.push_back(std::move(wave));
            }
        }

        plan_out.total_waves = plan_out.waves.size();
        plan_out.shared_prefix_read_reduction_ratio =
            (plan_out.planned_shared_prefix_kv_bytes_per_rank > 0ULL)
                ? static_cast<double>(plan_out.naive_shared_prefix_kv_bytes_per_rank) /
                      static_cast<double>(plan_out.planned_shared_prefix_kv_bytes_per_rank)
                : 1.0;
        plan_out.total_kv_read_reduction_ratio =
            (plan_out.planned_total_kv_bytes_per_rank > 0ULL)
                ? static_cast<double>(plan_out.naive_total_kv_bytes_per_rank) /
                      static_cast<double>(plan_out.planned_total_kv_bytes_per_rank)
                : 1.0;
        plan_out.kv_bytes_saved_per_rank =
            (plan_out.naive_total_kv_bytes_per_rank >= plan_out.planned_total_kv_bytes_per_rank)
                ? (plan_out.naive_total_kv_bytes_per_rank - plan_out.planned_total_kv_bytes_per_rank)
                : 0ULL;
        return plan_out;
    }

private:
    struct MatchedFork {
        const ForkRequest*  req   = nullptr;
        size_t              order = 0;
        KvPrefixMatchResult match;
    };

    struct WaveSpec {
        size_t              shared_chunks = 0;
        std::vector<size_t> member_indices;
    };

    // Recursively computes the optimal wave partition maximizing saved shared KV chunks:
    //   keep_savings = (N - 1) * lcp_depth   vs   sum(child_partition_savings).
    uint64_t partition_bucket_optimal(
        const std::vector<MatchedFork>& matched,
        const std::vector<size_t>& members,
        size_t start_depth,
        std::vector<WaveSpec>& out_specs
    ) const {
        if (members.empty()) return 0ULL;
        if (members.size() == 1) {
            WaveSpec ws;
            ws.shared_chunks  = matched[members[0]].match.contiguous_ram_prefix_chunks;
            ws.member_indices = members;
            out_specs.push_back(std::move(ws));
            return 0ULL;
        }

        // Advance to longest common RAM prefix depth shared by all `members`.
        size_t lcp = matched[members[0]].match.contiguous_ram_prefix_chunks;
        for (size_t i = 1; i < members.size(); ++i) {
            const auto& a = matched[members[0]].match;
            const auto& b = matched[members[i]].match;
            const size_t lim = std::min(lcp, b.contiguous_ram_prefix_chunks);
            size_t d = start_depth;
            while (d < lim &&
                   a.chunk_ids[d] == b.chunk_ids[d] &&
                   a.ram_page_ids[d] == b.ram_page_ids[d]) {
                ++d;
            }
            lcp = d;
        }

        const uint64_t keep_savings =
            static_cast<uint64_t>(members.size() - 1) * static_cast<uint64_t>(lcp);

        // Group members by their next chunk at depth `lcp` (if any).
        std::vector<std::pair<KvChunkId, std::vector<size_t>>> child_groups;
        std::vector<size_t> ended_here;
        for (size_t idx : members) {
            const auto& m = matched[idx].match;
            if (lcp >= m.contiguous_ram_prefix_chunks) {
                ended_here.push_back(idx);
            } else {
                const KvChunkId next_cid = m.chunk_ids[lcp];
                bool found = false;
                for (auto& cg : child_groups) {
                    if (cg.first == next_cid) {
                        cg.second.push_back(idx);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    child_groups.push_back({next_cid, {idx}});
                }
            }
        }

        // If no child group has >= 2 members, splitting cannot increase savings.
        bool any_multi_child = false;
        for (const auto& cg : child_groups) {
            if (cg.second.size() >= 2) {
                any_multi_child = true;
                break;
            }
        }
        if (!any_multi_child) {
            WaveSpec ws;
            ws.shared_chunks  = lcp;
            ws.member_indices = members;
            out_specs.push_back(std::move(ws));
            return keep_savings;
        }

        std::sort(child_groups.begin(), child_groups.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<WaveSpec> split_specs;
        uint64_t split_savings = 0ULL;
        if (!ended_here.empty()) {
            WaveSpec ws;
            ws.shared_chunks  = lcp;
            ws.member_indices = ended_here;
            split_savings += static_cast<uint64_t>(ended_here.size() - 1) * static_cast<uint64_t>(lcp);
            split_specs.push_back(std::move(ws));
        }
        for (const auto& cg : child_groups) {
            split_savings += partition_bucket_optimal(matched, cg.second, lcp + 1, split_specs);
        }

        if (split_savings > keep_savings) {
            for (auto& ws : split_specs) {
                out_specs.push_back(std::move(ws));
            }
            return split_savings;
        }

        WaveSpec ws;
        ws.shared_chunks  = lcp;
        ws.member_indices = members;
        out_specs.push_back(std::move(ws));
        return keep_savings;
    }

    Config cfg_;
};

// ============================================================================
// 3. ShadowRerenderScheduler (Fable #D Breakthrough #4)
//
// Exploits the 100-2000 ms external tool-execution window to speculatively
// prefill the canonicalized post-tool assistant prefix (e.g., with <think>...</think>
// stripped for the next turn) during idle GPU prefill capacity, committing
// 128-token chunks cleanly into ContentAddressedKvDb.
//
// Safety invariants (100% lossless, zero wasted pinned state):
//  - Only commits complete 128-token canonical chunks aligned to SWA-128.
//  - Immediately cancels queued/in-flight jobs & unpins shadow chunks on client
//    abort, timeout expiration, or next-turn prefix deviation.
//  - Late job completions after abort/deviation are safely discarded (no-op).
// ============================================================================
struct ShadowPrefillJob {
    uint64_t             job_id                     = 0ULL;
    uint64_t             req_id                     = 0ULL;
    uint64_t             namespace_id               = kKvStockNamespaceId;
    uint32_t             start_chunk_index          = 0u;
    uint32_t             num_chunks                 = 0u;
    ChunkKey128          parent_key                 = kRootChunkKey;
    std::vector<int32_t> chunk_tokens; // exact num_chunks * 128 tokens
    size_t               decoder_replay_start_token = 0;
    size_t               decoder_replay_rows        = 0;
};

enum class ToolArrivalStatus : uint8_t {
    kNotTracked       = 0,
    kShadowFullHit    = 1, // Entire aligned canonical prefix cached before arrival
    kShadowPartialHit = 2, // Prefix matched expected, partially/not yet shadow-prefilled
    kPrefixDeviated   = 3, // Client modified history / did not match canonical prefix
};

struct ToolArrivalResult {
    ToolArrivalStatus   status                                = ToolArrivalStatus::kNotTracked;
    bool                prefix_matched_expected               = false;
    KvPrefixMatchResult kv_match;
    size_t              expected_canonical_tokens             = 0;
    size_t              canonical_aligned_tokens              = 0;
    size_t              shadow_committed_chunks               = 0;
    size_t              new_tool_result_tokens                = 0;
    size_t              uncached_prefill_tokens               = 0;
    size_t              baseline_uncached_tokens_without_shadow = 0;
    size_t              tokens_saved_from_ttft                = 0;
    size_t              cancelled_inflight_jobs               = 0;
};

struct ShadowSchedulerStats {
    size_t   active_awaiting_requests = 0;
    size_t   active_inflight_jobs     = 0;
    uint64_t total_dispatched         = 0ULL;
    uint64_t jobs_emitted             = 0ULL;
    uint64_t jobs_completed           = 0ULL;
    uint64_t committed_shadow_chunks  = 0ULL;
    uint64_t cancelled_jobs_discarded = 0ULL;
    uint64_t full_hits                = 0ULL;
    uint64_t partial_hits             = 0ULL;
    uint64_t prefix_deviations        = 0ULL;
    uint64_t aborted_requests         = 0ULL;
    uint64_t expired_requests         = 0ULL;
};

class ShadowRerenderScheduler {
public:
    struct Config {
        int32_t  think_start_token_id             = 128790;
        int32_t  think_end_token_id               = 128791;
        uint64_t min_tool_window_ms               = 100ULL;
        uint64_t max_tool_window_ms               = 2000ULL;
        size_t   max_pending_requests             = static_cast<size_t>(kMaxSlots);
        size_t   max_chunks_per_job               = 8;
        bool     pin_committed_chunks_until_arrival = true;
    };

    ShadowRerenderScheduler() : ShadowRerenderScheduler(Config{}) {}
    explicit ShadowRerenderScheduler(const Config& cfg) : cfg_(cfg) {
        if (cfg_.max_chunks_per_job == 0) cfg_.max_chunks_per_job = 1;
        if (cfg_.max_pending_requests == 0) cfg_.max_pending_requests = 1;
    }

    const Config& config() const noexcept { return cfg_; }

    // Canonicalizes an assistant turn by stripping matched [think_start .. think_end]
    // spans when `strip_thinking == true`. Unclosed <think> spans are left intact
    // (fail-safe: never corrupts tokens).
    std::vector<int32_t> canonicalize_assistant_turn(
        const std::vector<int32_t>& assistant_turn_tokens,
        bool strip_thinking
    ) const {
        if (!strip_thinking) {
            return assistant_turn_tokens;
        }
        std::vector<int32_t> out;
        out.reserve(assistant_turn_tokens.size());
        size_t i = 0;
        const size_t n = assistant_turn_tokens.size();
        while (i < n) {
            if (assistant_turn_tokens[i] == cfg_.think_start_token_id) {
                size_t close_pos = n;
                for (size_t j = i + 1; j < n; ++j) {
                    if (assistant_turn_tokens[j] == cfg_.think_end_token_id) {
                        close_pos = j;
                        break;
                    }
                }
                if (close_pos < n) {
                    i = close_pos + 1; // Strip [think_start .. think_end] inclusive
                    continue;
                }
            }
            out.push_back(assistant_turn_tokens[i]);
            ++i;
        }
        return out;
    }

    // Registers a request awaiting an external tool-call result (full multi-turn form).
    bool on_tool_call_dispatched(
        uint64_t req_id,
        const std::vector<int32_t>& prior_prefix_tokens,
        const std::vector<int32_t>& assistant_turn_tokens,
        bool strip_thinking_for_next_turn,
        const ContentAddressedKvDb* db = nullptr,
        uint64_t namespace_id = kKvStockNamespaceId,
        uint64_t dispatch_time_ms = 0ULL,
        uint64_t expected_tool_window_ms = 500ULL
    ) {
        if (pending_.find(req_id) != pending_.end()) {
            return false; // Caller must abort/complete prior pending turn for req_id first
        }
        if (pending_.size() >= cfg_.max_pending_requests) {
            return false;
        }

        const std::vector<int32_t> canon_turn =
            canonicalize_assistant_turn(assistant_turn_tokens, strip_thinking_for_next_turn);

        PendingToolRequest entry;
        entry.req_id                   = req_id;
        entry.namespace_id             = namespace_id;
        entry.dispatch_time_ms         = dispatch_time_ms;
        entry.expected_tool_window_ms  = expected_tool_window_ms;
        entry.eligible_for_shadow      = (expected_tool_window_ms >= cfg_.min_tool_window_ms);
        entry.canonical_prefix.reserve(prior_prefix_tokens.size() + canon_turn.size());
        entry.canonical_prefix.insert(
            entry.canonical_prefix.end(), prior_prefix_tokens.begin(), prior_prefix_tokens.end());
        entry.canonical_prefix.insert(
            entry.canonical_prefix.end(), canon_turn.begin(), canon_turn.end());

        entry.total_complete_chunks =
            entry.canonical_prefix.size() / static_cast<size_t>(kKvChunkTokens);

        // Precompute exact chained ChunkKey128s for every complete chunk in the canonical prefix.
        entry.chunk_keys.reserve(entry.total_complete_chunks);
        ChunkKey128 parent = kRootChunkKey;
        for (size_t c = 0; c < entry.total_complete_chunks; ++c) {
            const ChunkKey128 key = compute_kv_chunk_key(
                parent,
                entry.canonical_prefix.data() + c * static_cast<size_t>(kKvChunkTokens),
                namespace_id);
            entry.chunk_keys.push_back(key);
            parent = key;
        }

        if (db != nullptr) {
            const KvPrefixMatchResult match =
                db->match_prefix_readonly(entry.canonical_prefix, namespace_id);
            entry.baseline_cached_chunks = match.matched_chunks;
        } else {
            entry.baseline_cached_chunks = 0;
        }
        entry.next_chunk_to_commit = entry.baseline_cached_chunks;

        pending_.emplace(req_id, std::move(entry));
        ++total_dispatched_;
        return true;
    }

    // Convenience 3-argument overload matching:
    //   on_tool_call_dispatched(req_id, assistant_turn_tokens, strip_thinking_for_next_turn)
    bool on_tool_call_dispatched(
        uint64_t req_id,
        const std::vector<int32_t>& assistant_turn_tokens,
        bool strip_thinking_for_next_turn,
        const ContentAddressedKvDb* db = nullptr,
        uint64_t namespace_id = kKvStockNamespaceId,
        uint64_t dispatch_time_ms = 0ULL,
        uint64_t expected_tool_window_ms = 500ULL
    ) {
        static const std::vector<int32_t> kEmptyPrior;
        return on_tool_call_dispatched(
            req_id, kEmptyPrior, assistant_turn_tokens, strip_thinking_for_next_turn,
            db, namespace_id, dispatch_time_ms, expected_tool_window_ms);
    }

    // Emits speculative shadow prefill jobs while GPU has idle prefill capacity.
    // At most 1 in-flight job per request guarantees strict parent-before-child DAG commits.
    std::vector<ShadowPrefillJob> poll_idle_prefill_jobs(
        size_t idle_chunk_budget,
        uint64_t now_ms
    ) {
        std::vector<ShadowPrefillJob> jobs;
        if (idle_chunk_budget == 0 || pending_.empty()) return jobs;

        // Deterministic priority order: (dispatch_time_ms, req_id).
        std::vector<uint64_t> order;
        order.reserve(pending_.size());
        for (const auto& kv : pending_) {
            order.push_back(kv.first);
        }
        std::sort(order.begin(), order.end(), [this](uint64_t a, uint64_t b) {
            const auto& pa = pending_.at(a);
            const auto& pb = pending_.at(b);
            if (pa.dispatch_time_ms != pb.dispatch_time_ms) {
                return pa.dispatch_time_ms < pb.dispatch_time_ms;
            }
            return pa.req_id < pb.req_id;
        });

        size_t remaining_budget = idle_chunk_budget;
        for (uint64_t req_id : order) {
            if (remaining_budget == 0) break;
            PendingToolRequest& req = pending_.at(req_id);
            if (!req.eligible_for_shadow || req.has_inflight_job) continue;
            if (now_ms >= req.dispatch_time_ms &&
                (now_ms - req.dispatch_time_ms) > cfg_.max_tool_window_ms) {
                continue; // Past window; will be cleaned up by expire_stale()
            }
            if (req.next_chunk_to_commit >= req.total_complete_chunks) continue;

            const size_t chunks_left = req.total_complete_chunks - req.next_chunk_to_commit;
            const size_t n_chunks = std::min({chunks_left, cfg_.max_chunks_per_job, remaining_budget});
            if (n_chunks == 0) continue;

            ShadowPrefillJob job;
            job.job_id            = next_job_id_++;
            job.req_id            = req.req_id;
            job.namespace_id      = req.namespace_id;
            job.start_chunk_index = static_cast<uint32_t>(req.next_chunk_to_commit);
            job.num_chunks        = static_cast<uint32_t>(n_chunks);
            job.parent_key        = (req.next_chunk_to_commit == 0)
                                        ? kRootChunkKey
                                        : req.chunk_keys[req.next_chunk_to_commit - 1];

            const size_t tok_start = req.next_chunk_to_commit * static_cast<size_t>(kKvChunkTokens);
            const size_t tok_count = n_chunks * static_cast<size_t>(kKvChunkTokens);
            job.chunk_tokens.assign(
                req.canonical_prefix.begin() + static_cast<std::ptrdiff_t>(tok_start),
                req.canonical_prefix.begin() + static_cast<std::ptrdiff_t>(tok_start + tok_count));

            if (req.next_chunk_to_commit > 0) {
                job.decoder_replay_start_token =
                    (req.next_chunk_to_commit - 1) * static_cast<size_t>(kKvChunkTokens);
                job.decoder_replay_rows = static_cast<size_t>(kKvChunkTokens);
            } else {
                job.decoder_replay_start_token = 0;
                job.decoder_replay_rows        = 0;
            }

            req.has_inflight_job = true;
            req.inflight_job_id  = job.job_id;
            inflight_jobs_.emplace(
                job.job_id,
                InflightJobRecord{job.job_id, job.req_id, job.start_chunk_index, job.num_chunks, job.parent_key});

            ++jobs_emitted_;
            remaining_budget -= n_chunks;
            jobs.push_back(std::move(job));
        }
        return jobs;
    }

    // Commits a completed shadow prefill job cleanly into ContentAddressedKvDb.
    // Returns false and mutates ZERO DB state if the job was cancelled/aborted/expired.
    bool complete_job(
        uint64_t job_id,
        const std::vector<uint64_t>& chunk_kv_digests,
        ContentAddressedKvDb& db
    ) {
        const auto jit = inflight_jobs_.find(job_id);
        if (jit == inflight_jobs_.end()) {
            ++cancelled_jobs_discarded_;
            return false; // Already cancelled by abort/deviation/expiry -> safe no-op!
        }
        const InflightJobRecord rec = jit->second;
        inflight_jobs_.erase(jit);

        const auto pit = pending_.find(rec.req_id);
        if (pit == pending_.end()) {
            ++cancelled_jobs_discarded_;
            return false;
        }
        PendingToolRequest& req = pit->second;
        req.has_inflight_job = false;
        req.inflight_job_id  = 0ULL;

        if (!chunk_kv_digests.empty() && chunk_kv_digests.size() != rec.num_chunks) {
            return false;
        }

        // Insert chunks sequentially into ContentAddressedKvDb.
        ChunkKey128 parent = rec.parent_key;
        std::vector<KvChunkId> newly_pinned;
        newly_pinned.reserve(rec.num_chunks);
        size_t committed = 0;

        for (uint32_t i = 0; i < rec.num_chunks; ++i) {
            const size_t chunk_idx = static_cast<size_t>(rec.start_chunk_index) + i;
            const int32_t* tok_ptr =
                req.canonical_prefix.data() + chunk_idx * static_cast<size_t>(kKvChunkTokens);
            const uint64_t digest = chunk_kv_digests.empty() ? 0ULL : chunk_kv_digests[i];

            const KvInsertResult ir = db.insert_chunk(
                parent, tok_ptr, req.namespace_id, digest,
                /*pin_on_insert=*/cfg_.pin_committed_chunks_until_arrival,
                /*promote_if_nvme=*/true);

            if (ir.status != KvInsertStatus::kInserted &&
                ir.status != KvInsertStatus::kAlreadyExists) {
                // Roll back pins taken in this job on OOM / missing parent.
                if (cfg_.pin_committed_chunks_until_arrival) {
                    db.unpin_chunks(newly_pinned);
                }
                return false;
            }
            if (cfg_.pin_committed_chunks_until_arrival) {
                newly_pinned.push_back(ir.chunk_id);
            }
            parent = ir.key;
            ++committed;
        }

        for (KvChunkId cid : newly_pinned) {
            req.shadow_pinned_chunks.push_back(cid);
        }
        req.next_chunk_to_commit    += committed;
        req.shadow_committed_chunks += committed;
        ++jobs_completed_;
        committed_shadow_chunks_ += committed;
        return true;
    }

    // Called when the external tool result arrives with the full next-turn prompt.
    // Verifies exact prefix match; on deviation, cancels in-flight jobs and releases
    // all shadow pins cleanly with 100% lossless fallback to actual DB prefix match.
    ToolArrivalResult on_tool_result_arrived(
        uint64_t req_id,
        const std::vector<int32_t>& full_next_turn_tokens,
        ContentAddressedKvDb& db
    ) {
        ToolArrivalResult out;
        const auto pit = pending_.find(req_id);
        if (pit == pending_.end()) {
            out.status = ToolArrivalStatus::kNotTracked;
            out.kv_match = db.match_prefix(full_next_turn_tokens, kKvStockNamespaceId);
            out.uncached_prefill_tokens = out.kv_match.uncached_tail_tokens;
            return out;
        }

        PendingToolRequest req = std::move(pit->second);
        pending_.erase(pit);

        // Cancel any still-in-flight job for this request.
        if (req.has_inflight_job && req.inflight_job_id != 0ULL) {
            if (inflight_jobs_.erase(req.inflight_job_id) > 0) {
                out.cancelled_inflight_jobs = 1;
            }
        }

        // Release all shadow-owned pins (zero pinned-page leaks!).
        db.unpin_chunks(req.shadow_pinned_chunks);

        out.expected_canonical_tokens = req.canonical_prefix.size();
        out.canonical_aligned_tokens  =
            req.total_complete_chunks * static_cast<size_t>(kKvChunkTokens);
        out.shadow_committed_chunks   = req.shadow_committed_chunks;

        const bool prefix_ok =
            full_next_turn_tokens.size() >= req.canonical_prefix.size() &&
            std::equal(req.canonical_prefix.begin(), req.canonical_prefix.end(),
                       full_next_turn_tokens.begin());

        out.prefix_matched_expected = prefix_ok;
        out.kv_match = db.match_prefix(full_next_turn_tokens, req.namespace_id);
        out.uncached_prefill_tokens = out.kv_match.uncached_tail_tokens;

        if (!prefix_ok) {
            out.status = ToolArrivalStatus::kPrefixDeviated;
            out.new_tool_result_tokens = full_next_turn_tokens.size();
            out.baseline_uncached_tokens_without_shadow = out.uncached_prefill_tokens;
            out.tokens_saved_from_ttft = 0;
            ++prefix_deviations_;
            return out;
        }

        out.new_tool_result_tokens = full_next_turn_tokens.size() - req.canonical_prefix.size();
        const size_t baseline_cached_tokens =
            req.baseline_cached_chunks * static_cast<size_t>(kKvChunkTokens);
        out.baseline_uncached_tokens_without_shadow =
            (full_next_turn_tokens.size() >= baseline_cached_tokens)
                ? (full_next_turn_tokens.size() - baseline_cached_tokens)
                : 0;
        out.tokens_saved_from_ttft =
            (out.baseline_uncached_tokens_without_shadow > out.uncached_prefill_tokens)
                ? (out.baseline_uncached_tokens_without_shadow - out.uncached_prefill_tokens)
                : 0;

        if (out.kv_match.matched_chunks >= req.total_complete_chunks &&
            req.shadow_committed_chunks > 0) {
            out.status = ToolArrivalStatus::kShadowFullHit;
            ++full_hits_;
        } else {
            out.status = ToolArrivalStatus::kShadowPartialHit;
            ++partial_hits_;
        }
        return out;
    }

    // Immediately cancels queued/in-flight work and unpins shadow pages on client abort.
    bool on_client_abort(uint64_t req_id, ContentAddressedKvDb& db) {
        const auto pit = pending_.find(req_id);
        if (pit == pending_.end()) return false;

        PendingToolRequest req = std::move(pit->second);
        pending_.erase(pit);

        if (req.has_inflight_job && req.inflight_job_id != 0ULL) {
            inflight_jobs_.erase(req.inflight_job_id);
        }
        db.unpin_chunks(req.shadow_pinned_chunks);
        ++aborted_requests_;
        return true;
    }

    // Cancels and unpins awaiting requests whose tool window exceeded max_tool_window_ms.
    size_t expire_stale(uint64_t now_ms, ContentAddressedKvDb& db) {
        std::vector<uint64_t> stale_ids;
        for (const auto& kv : pending_) {
            const auto& req = kv.second;
            if (now_ms >= req.dispatch_time_ms &&
                (now_ms - req.dispatch_time_ms) > cfg_.max_tool_window_ms) {
                stale_ids.push_back(kv.first);
            }
        }
        for (uint64_t rid : stale_ids) {
            PendingToolRequest req = std::move(pending_.at(rid));
            pending_.erase(rid);
            if (req.has_inflight_job && req.inflight_job_id != 0ULL) {
                inflight_jobs_.erase(req.inflight_job_id);
            }
            db.unpin_chunks(req.shadow_pinned_chunks);
            ++expired_requests_;
        }
        return stale_ids.size();
    }

    bool is_tracking(uint64_t req_id) const noexcept {
        return pending_.find(req_id) != pending_.end();
    }

    ShadowSchedulerStats stats() const noexcept {
        ShadowSchedulerStats s;
        s.active_awaiting_requests = pending_.size();
        s.active_inflight_jobs     = inflight_jobs_.size();
        s.total_dispatched         = total_dispatched_;
        s.jobs_emitted             = jobs_emitted_;
        s.jobs_completed           = jobs_completed_;
        s.committed_shadow_chunks  = committed_shadow_chunks_;
        s.cancelled_jobs_discarded = cancelled_jobs_discarded_;
        s.full_hits                = full_hits_;
        s.partial_hits             = partial_hits_;
        s.prefix_deviations        = prefix_deviations_;
        s.aborted_requests         = aborted_requests_;
        s.expired_requests         = expired_requests_;
        return s;
    }

private:
    struct PendingToolRequest {
        uint64_t                 req_id                  = 0ULL;
        uint64_t                 namespace_id            = kKvStockNamespaceId;
        uint64_t                 dispatch_time_ms        = 0ULL;
        uint64_t                 expected_tool_window_ms = 0ULL;
        bool                     eligible_for_shadow     = true;
        std::vector<int32_t>     canonical_prefix;
        std::vector<ChunkKey128> chunk_keys;
        size_t                   total_complete_chunks   = 0;
        size_t                   baseline_cached_chunks  = 0;
        size_t                   next_chunk_to_commit    = 0;
        size_t                   shadow_committed_chunks = 0;
        bool                     has_inflight_job        = false;
        uint64_t                 inflight_job_id         = 0ULL;
        std::vector<KvChunkId>   shadow_pinned_chunks;
    };

    struct InflightJobRecord {
        uint64_t    job_id            = 0ULL;
        uint64_t    req_id            = 0ULL;
        uint32_t    start_chunk_index = 0u;
        uint32_t    num_chunks        = 0u;
        ChunkKey128 parent_key        = kRootChunkKey;
    };

    Config cfg_;
    uint64_t next_job_id_ = 1ULL;
    std::unordered_map<uint64_t, PendingToolRequest> pending_;
    std::unordered_map<uint64_t, InflightJobRecord>  inflight_jobs_;

    uint64_t total_dispatched_         = 0ULL;
    uint64_t jobs_emitted_             = 0ULL;
    uint64_t jobs_completed_           = 0ULL;
    uint64_t committed_shadow_chunks_  = 0ULL;
    uint64_t cancelled_jobs_discarded_ = 0ULL;
    uint64_t full_hits_                = 0ULL;
    uint64_t partial_hits_             = 0ULL;
    uint64_t prefix_deviations_        = 0ULL;
    uint64_t aborted_requests_         = 0ULL;
    uint64_t expired_requests_         = 0ULL;
};

} // namespace ds41

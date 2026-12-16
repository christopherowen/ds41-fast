#pragma once

#include "ds41_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace ds41 {

// ============================================================================
// Row-Sharded Vocabulary Embedding Table Across TP4 (100% Lossless, 0-ULP)
//
// DeepSeek-V4.1-Flash-1214 `embed.weight` is [129280, 5120] BF16:
//   - Replicated: 129,280 * 5,120 * 2 B = 1,323,827,200 B (1.324 GB / rank)
//   - TP4 sharded: 32,320 * 5,120 * 2 B =   330,956,800 B (331.0 MB / rank)
//   - Savings:     96,960 * 5,120 * 2 B =   992,870,400 B (+0.993 GB / rank)
//
// Each rank owns contiguous vocabulary rows [rank * 32320, (rank + 1) * 32320).
// Non-owner ranks emit all-zero BF16 rows (0x0000); owner rank emits exact
// BF16 bits. A 4-rank gather/masked-OR yields 0-ULP bit-exact parity against
// replicated `embed.weight` for every possible 16-bit BF16 pattern.
// ============================================================================

class ShardedEmbedTable {
public:
    static constexpr int kVocabSize = ds41::kVocabSize;               // 129,280
    static constexpr int kHiddenSize = ds41::kHiddenSize;             // 5,120
    static constexpr int kWorldSize = ds41::kWorldSize;               // 4
    static constexpr int kRowsPerRank = kVocabSize / kWorldSize;      // 32,320

    static_assert(kVocabSize % kWorldSize == 0, "kVocabSize must divide evenly across kWorldSize");

    static constexpr size_t kRowBytesBf16 = static_cast<size_t>(kHiddenSize) * sizeof(uint16_t);
    static constexpr size_t kRankBytesBf16 = static_cast<size_t>(kRowsPerRank) * kRowBytesBf16;
    static constexpr size_t kFullBytesBf16 = static_cast<size_t>(kVocabSize) * kRowBytesBf16;
    static constexpr size_t kSavedBytesPerRank = kFullBytesBf16 - kRankBytesBf16;

    // Canonical DeepSeek-V4.1-Flash-1214 TP4 mapping helpers (fail-closed on OOB)
    static constexpr bool is_valid_token(int32_t token_id) noexcept {
        return token_id >= 0 && token_id < kVocabSize;
    }

    static constexpr int owner_rank(int32_t token_id) noexcept {
        return is_valid_token(token_id) ? static_cast<int>(token_id / kRowsPerRank) : -1;
    }

    static constexpr int local_row(int32_t token_id) noexcept {
        return is_valid_token(token_id) ? static_cast<int>(token_id % kRowsPerRank) : -1;
    }

    static constexpr int32_t global_token_id(int rank, int local_idx) noexcept {
        if (rank < 0 || rank >= kWorldSize || local_idx < 0 || local_idx >= kRowsPerRank) {
            return -1;
        }
        return static_cast<int32_t>(rank * kRowsPerRank + local_idx);
    }

    ShardedEmbedTable() = default;

    ShardedEmbedTable(const ShardedEmbedTable& other)
        : rank_(other.rank_),
          world_size_(other.world_size_),
          vocab_size_(other.vocab_size_),
          rows_per_rank_(other.rows_per_rank_),
          hidden_size_(other.hidden_size_),
          data_(other.data_),
          owned_(other.owned_) {
        if (!owned_.empty()) {
            data_ = owned_.data();
        }
    }

    ShardedEmbedTable& operator=(const ShardedEmbedTable& other) {
        if (this == &other) return *this;
        // Detect self-aliasing view into `this->owned_` BEFORE relinquishing `owned_`!
        if (other.owned_.empty() && other.data_ != nullptr &&
            other.rows_per_rank_ > 0 && other.hidden_size_ > 0) {
            size_t other_elems = 0u;
            size_t other_bytes = 0u;
            if (checked_mul_size(static_cast<size_t>(other.rows_per_rank_),
                                 static_cast<size_t>(other.hidden_size_), other_elems) &&
                checked_mul_size(other_elems, sizeof(uint16_t), other_bytes) &&
                aliases_owned_storage(other.data_, other_bytes)) {
                std::vector<uint16_t> materialized(other.data_, other.data_ + other_elems);
                rank_ = other.rank_;
                world_size_ = other.world_size_;
                vocab_size_ = other.vocab_size_;
                rows_per_rank_ = other.rows_per_rank_;
                hidden_size_ = other.hidden_size_;
                owned_ = std::move(materialized);
                data_ = owned_.data();
                return *this;
            }
        }
        std::vector<uint16_t> new_owned = other.owned_;
        rank_ = other.rank_;
        world_size_ = other.world_size_;
        vocab_size_ = other.vocab_size_;
        rows_per_rank_ = other.rows_per_rank_;
        hidden_size_ = other.hidden_size_;
        owned_ = std::move(new_owned);
        data_ = owned_.empty() ? other.data_ : owned_.data();
        return *this;
    }

    ShardedEmbedTable(ShardedEmbedTable&& other) noexcept
        : rank_(other.rank_),
          world_size_(other.world_size_),
          vocab_size_(other.vocab_size_),
          rows_per_rank_(other.rows_per_rank_),
          hidden_size_(other.hidden_size_),
          data_(other.data_),
          owned_(std::move(other.owned_)) {
        if (!owned_.empty()) {
            data_ = owned_.data();
        }
        other.data_ = nullptr;
    }

    ShardedEmbedTable& operator=(ShardedEmbedTable&& other) noexcept {
        if (this == &other) return *this;
        // Detect self-aliasing view into `this->owned_` BEFORE relinquishing `owned_`!
        if (other.owned_.empty() && other.data_ != nullptr &&
            other.rows_per_rank_ > 0 && other.hidden_size_ > 0) {
            size_t other_elems = 0u;
            size_t other_bytes = 0u;
            if (checked_mul_size(static_cast<size_t>(other.rows_per_rank_),
                                 static_cast<size_t>(other.hidden_size_), other_elems) &&
                checked_mul_size(other_elems, sizeof(uint16_t), other_bytes) &&
                aliases_owned_storage(other.data_, other_bytes)) {
                const uintptr_t o_start = reinterpret_cast<uintptr_t>(owned_.data());
                const uintptr_t o_end   = o_start + owned_.size() * sizeof(uint16_t);
                const uintptr_t v_start = reinterpret_cast<uintptr_t>(other.data_);
                const uintptr_t v_end   = v_start + other_bytes;
                if (v_start >= o_start && v_end <= o_end) {
                    if (other.data_ != owned_.data() && other_bytes > 0u) {
                        std::memmove(owned_.data(), other.data_, other_bytes);
                    }
                    owned_.resize(other_elems); // shrink never reallocates / throws
                    rank_ = other.rank_;
                    world_size_ = other.world_size_;
                    vocab_size_ = other.vocab_size_;
                    rows_per_rank_ = other.rows_per_rank_;
                    hidden_size_ = other.hidden_size_;
                    data_ = owned_.data();
                    other.data_ = nullptr;
                    return *this;
                }
                // Malformed partial overlap outside owned_ live size -> fail closed without dangling pointer.
                reset();
                other.data_ = nullptr;
                return *this;
            }
        }
        rank_ = other.rank_;
        world_size_ = other.world_size_;
        vocab_size_ = other.vocab_size_;
        rows_per_rank_ = other.rows_per_rank_;
        hidden_size_ = other.hidden_size_;
        owned_ = std::move(other.owned_);
        data_ = owned_.empty() ? other.data_ : owned_.data();
        other.data_ = nullptr;
        return *this;
    }

    // Bind zero-copy to a pre-mapped local BF16 shard of shape [rows_per_rank, hidden_size].
    // P0-14: Rejects any pointer aliasing `owned_` storage BEFORE clearing `owned_`,
    // and checks for byte-size overflow.
    bool init_view(
        int rank,
        const uint16_t* local_bf16,
        int vocab_size = kVocabSize,
        int hidden_size = kHiddenSize,
        int world_size = kWorldSize
    ) {
        if (!validate_shape(rank, vocab_size, hidden_size, world_size) || !local_bf16) {
            reset();
            return false;
        }
        const int rpr = vocab_size / world_size;
        size_t shard_elems = 0u;
        size_t shard_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(rpr), static_cast<size_t>(hidden_size), shard_elems) ||
            !checked_mul_size(shard_elems, sizeof(uint16_t), shard_bytes)) {
            return false;
        }
        if (owned_.data() != nullptr && owned_.capacity() > 0u) {
            size_t owned_cap_bytes = 0u;
            if (!checked_mul_size(owned_.capacity(), sizeof(uint16_t), owned_cap_bytes) ||
                ranges_overlap(local_bf16, shard_bytes, owned_.data(), owned_cap_bytes)) {
                return false;
            }
        }
        owned_.clear();
        rank_ = rank;
        world_size_ = world_size;
        vocab_size_ = vocab_size;
        rows_per_rank_ = rpr;
        hidden_size_ = hidden_size;
        data_ = local_bf16;
        return true;
    }

    // Take ownership of a rank-local BF16 shard buffer of length rows_per_rank * hidden_size.
    bool init_owned(
        int rank,
        std::vector<uint16_t> local_bf16,
        int vocab_size = kVocabSize,
        int hidden_size = kHiddenSize,
        int world_size = kWorldSize
    ) {
        if (!validate_shape(rank, vocab_size, hidden_size, world_size)) {
            reset();
            return false;
        }
        const int rpr = vocab_size / world_size;
        size_t expected_elems = 0u;
        size_t expected_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(rpr), static_cast<size_t>(hidden_size), expected_elems) ||
            !checked_mul_size(expected_elems, sizeof(uint16_t), expected_bytes) ||
            local_bf16.size() != expected_elems) {
            reset();
            return false;
        }
        rank_ = rank;
        world_size_ = world_size;
        vocab_size_ = vocab_size;
        rows_per_rank_ = rpr;
        hidden_size_ = hidden_size;
        owned_ = std::move(local_bf16);
        data_ = owned_.data();
        return true;
    }

    // Extract this rank's contiguous slice from a full replicated [vocab_size, hidden_size] BF16 table.
    bool init_from_replicated(
        int rank,
        const uint16_t* full_bf16,
        int vocab_size = kVocabSize,
        int hidden_size = kHiddenSize,
        int world_size = kWorldSize
    ) {
        if (!validate_shape(rank, vocab_size, hidden_size, world_size) || !full_bf16) {
            reset();
            return false;
        }
        const int rpr = vocab_size / world_size;
        size_t shard_elems = 0u;
        size_t shard_bytes = 0u;
        size_t src_offset = 0u;
        if (!checked_mul_size(static_cast<size_t>(rpr), static_cast<size_t>(hidden_size), shard_elems) ||
            !checked_mul_size(shard_elems, sizeof(uint16_t), shard_bytes) ||
            !checked_mul_size(static_cast<size_t>(rank), shard_elems, src_offset)) {
            reset();
            return false;
        }
        std::vector<uint16_t> slice(shard_elems);
        std::memcpy(slice.data(), full_bf16 + src_offset, shard_bytes);
        return init_owned(rank, std::move(slice), vocab_size, hidden_size, world_size);
    }

    void reset() noexcept {
        rank_ = 0;
        world_size_ = kWorldSize;
        vocab_size_ = kVocabSize;
        rows_per_rank_ = kRowsPerRank;
        hidden_size_ = kHiddenSize;
        data_ = nullptr;
        owned_.clear();
    }

    bool is_ready() const noexcept { return data_ != nullptr; }
    int rank() const noexcept { return rank_; }
    int world_size() const noexcept { return world_size_; }
    int vocab_size() const noexcept { return vocab_size_; }
    int rows_per_rank() const noexcept { return rows_per_rank_; }
    int hidden_size() const noexcept { return hidden_size_; }
    size_t local_bytes() const noexcept {
        return static_cast<size_t>(rows_per_rank_) * static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
    }

    bool valid_token(int32_t token_id) const noexcept {
        return token_id >= 0 && token_id < vocab_size_;
    }

    int token_owner_rank(int32_t token_id) const noexcept {
        return valid_token(token_id) ? static_cast<int>(token_id / rows_per_rank_) : -1;
    }

    int token_local_row(int32_t token_id) const noexcept {
        return valid_token(token_id) ? static_cast<int>(token_id % rows_per_rank_) : -1;
    }

    // Returns pointer to local BF16 row if token is in-bounds and owned by this rank, else nullptr.
    const uint16_t* local_row_ptr(int32_t token_id) const noexcept {
        if (!data_ || !valid_token(token_id)) return nullptr;
        if (token_owner_rank(token_id) != rank_) return nullptr;
        const int lr = token_local_row(token_id);
        return data_ + static_cast<size_t>(lr) * static_cast<size_t>(hidden_size_);
    }

    // Local BF16 slice lookup with fail-closed OOB handling:
    //  - Overlapping out_row_bf16 with shard backing memory: returns false WITHOUT touching memory (P0-14).
    //  - OOB token_id (< 0 or >= vocab_size): zeros out_row_bf16 and returns false.
    //  - In-bounds, non-owner rank: zeros out_row_bf16, sets *out_owned = false, returns true.
    //  - In-bounds, owner rank: copies exact BF16 row, sets *out_owned = true, returns true.
    bool lookup_local_bf16(
        int32_t token_id,
        uint16_t* out_row_bf16,
        bool* out_owned = nullptr
    ) const noexcept {
        if (out_owned) *out_owned = false;
        if (!out_row_bf16 || !data_ || hidden_size_ <= 0 || rows_per_rank_ <= 0) return false;

        size_t row_bytes = 0u;
        size_t shard_elems = 0u;
        size_t shard_bytes = 0u;
        if (!checked_mul_size(static_cast<size_t>(hidden_size_), sizeof(uint16_t), row_bytes) ||
            !checked_mul_size(static_cast<size_t>(rows_per_rank_), static_cast<size_t>(hidden_size_), shard_elems) ||
            !checked_mul_size(shard_elems, sizeof(uint16_t), shard_bytes)) {
            return false;
        }
        // P0-14: Enforce disjoint dst vs shard backing memory before any memset/memcpy.
        if (ranges_overlap(out_row_bf16, row_bytes, data_, shard_bytes)) {
            return false;
        }

        if (!valid_token(token_id)) {
            std::memset(out_row_bf16, 0, row_bytes);
            return false;
        }
        if (token_owner_rank(token_id) != rank_) {
            std::memset(out_row_bf16, 0, row_bytes);
            return true;
        }
        const int lr = token_local_row(token_id);
        std::memcpy(
            out_row_bf16,
            data_ + static_cast<size_t>(lr) * static_cast<size_t>(hidden_size_),
            row_bytes
        );
        if (out_owned) *out_owned = true;
        return true;
    }

    // Batch local lookup; fail-closed zeros entire output and returns false if any token is OOB.
    // P0-14: Checks overflow in n_tokens * hidden_size * sizeof(uint16_t) and enforces
    // disjoint out_bf16 vs shard backing memory before writing anything.
    bool lookup_local_batch_bf16(
        const int32_t* token_ids,
        size_t n_tokens,
        uint16_t* out_bf16
    ) const noexcept {
        if (n_tokens == 0) return true;
        if (!token_ids || !out_bf16 || !data_ || hidden_size_ <= 0 || rows_per_rank_ <= 0) return false;
        const size_t H = static_cast<size_t>(hidden_size_);
        size_t total_elems = 0u;
        size_t total_bytes = 0u;
        size_t shard_elems = 0u;
        size_t shard_bytes = 0u;
        if (!checked_mul_size(n_tokens, H, total_elems) ||
            !checked_mul_size(total_elems, sizeof(uint16_t), total_bytes) ||
            !checked_mul_size(static_cast<size_t>(rows_per_rank_), H, shard_elems) ||
            !checked_mul_size(shard_elems, sizeof(uint16_t), shard_bytes)) {
            return false;
        }
        if (ranges_overlap(out_bf16, total_bytes, data_, shard_bytes)) {
            return false;
        }
        for (size_t t = 0; t < n_tokens; ++t) {
            if (!lookup_local_bf16(token_ids[t], out_bf16 + t * H)) {
                std::memset(out_bf16, 0, total_bytes);
                return false;
            }
        }
        return true;
    }

    // Exact 4-rank TP4 gather/allgather simulation:
    // Each rank executes its own local masked BF16 lookup; non-owner ranks emit 0x0000
    // and the unique owner emits exact BF16 bits. Bitwise-OR across all 4 ranks produces
    // a 0-ULP bit-exact replica of a full replicated `embed.weight` lookup.
    // Fails closed (zeros out_bf16 and returns false) on any OOB token or rank mismatch.
    static bool gather_tp4_bf16(
        const std::array<const ShardedEmbedTable*, kWorldSize>& ranks,
        const int32_t* token_ids,
        size_t n_tokens,
        uint16_t* out_bf16
    ) {
        for (int r = 0; r < kWorldSize; ++r) {
            if (!ranks[r] || !ranks[r]->is_ready()) return false;
            if (ranks[r]->world_size() != kWorldSize || ranks[r]->rank() != r) return false;
            if (r > 0) {
                if (ranks[r]->vocab_size() != ranks[0]->vocab_size() ||
                    ranks[r]->hidden_size() != ranks[0]->hidden_size()) {
                    return false;
                }
            }
        }
        if (n_tokens == 0) return true;
        if (!token_ids || !out_bf16) return false;

        const size_t H = static_cast<size_t>(ranks[0]->hidden_size());
        size_t total_elems = 0u;
        size_t total_bytes = 0u;
        if (!checked_mul_size(n_tokens, H, total_elems) ||
            !checked_mul_size(total_elems, sizeof(uint16_t), total_bytes)) {
            return false;
        }
        for (int r = 0; r < kWorldSize; ++r) {
            if (ranges_overlap(out_bf16, total_bytes, ranks[r]->data_, ranks[r]->local_bytes())) {
                return false;
            }
        }
        std::array<std::vector<uint16_t>, kWorldSize> rank_bufs;
        for (int r = 0; r < kWorldSize; ++r) {
            rank_bufs[r].resize(H, 0u);
        }

        for (size_t t = 0; t < n_tokens; ++t) {
            int owners_found = 0;
            for (int r = 0; r < kWorldSize; ++r) {
                bool owned = false;
                if (!ranks[r]->lookup_local_bf16(token_ids[t], rank_bufs[r].data(), &owned)) {
                    std::memset(out_bf16, 0, total_bytes);
                    return false;
                }
                if (owned) ++owners_found;
            }
            if (owners_found != 1) {
                std::memset(out_bf16, 0, total_bytes);
                return false;
            }
            uint16_t* dst = out_bf16 + t * H;
            for (size_t h = 0; h < H; ++h) {
                dst[h] = static_cast<uint16_t>(
                    rank_bufs[0][h] | rank_bufs[1][h] | rank_bufs[2][h] | rank_bufs[3][h]
                );
            }
        }
        return true;
    }

private:
    static bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
        if (a == 0u || b == 0u) {
            out = 0u;
            return true;
        }
        if (a > std::numeric_limits<size_t>::max() / b) return false;
        out = a * b;
        return true;
    }

    static bool ranges_overlap(const void* a, size_t a_bytes,
                               const void* b, size_t b_bytes) noexcept {
        if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
        const uintptr_t a_start  = reinterpret_cast<uintptr_t>(a);
        const uintptr_t b_start  = reinterpret_cast<uintptr_t>(b);
        const uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
        if (a_bytes > max_addr - a_start || b_bytes > max_addr - b_start) return true;
        const uintptr_t a_end = a_start + a_bytes;
        const uintptr_t b_end = b_start + b_bytes;
        return (a_start < b_end) && (b_start < a_end);
    }

    bool aliases_owned_storage(const void* ptr, size_t bytes) const noexcept {
        if (!ptr || bytes == 0u || owned_.data() == nullptr || owned_.capacity() == 0u) return false;
        size_t owned_cap_bytes = 0u;
        if (!checked_mul_size(owned_.capacity(), sizeof(uint16_t), owned_cap_bytes)) return true;
        return ranges_overlap(ptr, bytes, owned_.data(), owned_cap_bytes);
    }

    static bool validate_shape(int rank, int vocab_size, int hidden_size, int world_size) noexcept {
        if (world_size <= 0 || rank < 0 || rank >= world_size) return false;
        if (vocab_size <= 0 || (vocab_size % world_size) != 0) return false;
        if (hidden_size <= 0) return false;
        return true;
    }

    int rank_ = 0;
    int world_size_ = kWorldSize;
    int vocab_size_ = kVocabSize;
    int rows_per_rank_ = kRowsPerRank;
    int hidden_size_ = kHiddenSize;
    const uint16_t* data_ = nullptr;
    std::vector<uint16_t> owned_;
};

} // namespace ds41

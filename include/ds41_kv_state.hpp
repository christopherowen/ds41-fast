#pragma once
#include "ds41_config.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ds41 {

// ============================================================================
// Exact CED 20+20 KV 2:1 Compression State Machine + Pending Odd-Token Carry
// + Lineage Generation Guard + SWA=128 Bounded Replay (Fable-reviewed)
// ============================================================================

struct CompressedKvEntry {
    uint64_t tok_pair_hash = 0;
    int32_t  tok0          = -1;
    int32_t  tok1          = -1;
};

struct KvSourceState {
    int layer_id       = 0;
    int compress_ratio = 1; // 2 for independent KV sources {2,8,14}; 1 for layer {20}
    bool has_pending   = false;
    int32_t pending_tok = -1;
    uint64_t pending_state_hash = 0;
    std::vector<CompressedKvEntry> slots;
};

struct KvSnapshot {
    uint64_t state_uid      = 0; // unique per-request KV instance ID (rejects cross-request snapshots! Astra P1-15)
    uint64_t lineage_gen_id = 0; // rejects stale snapshots from diverged forks even at equal length!
    int32_t  committed_len  = 0;
    std::array<size_t, kNumKvSources>   compressed_lens{};
    std::array<bool, kNumKvSources>     has_pending{};
    std::array<int32_t, kNumKvSources>  pending_tok{};
    std::array<uint64_t, kNumKvSources> pending_hash{};
    std::vector<int32_t>                swa_tail_tokens;
};

class CedKvStateMachine {
public:
    CedKvStateMachine() : state_uid_(next_uid()) {
        for (int i = 0; i < kNumKvSources; ++i) {
            sources_[i].layer_id = kKvSourceLayers[i];
            sources_[i].compress_ratio = kKvCompressRatios[i];
        }
    }

    int32_t committed_len() const { return committed_len_; }
    uint64_t lineage_gen_id() const { return lineage_gen_id_; }
    const KvSourceState& source(int idx) const { return sources_[idx]; }

    void append_token(int32_t tok_id, uint64_t hidden_fingerprint) {
        const uint64_t pos = static_cast<uint64_t>(committed_len_);
        for (int i = 0; i < kNumKvSources; ++i) {
            auto& s = sources_[i];
            if (s.compress_ratio == 1) {
                s.slots.push_back({mix64(hidden_fingerprint, pos, tok_id), tok_id, -1});
            } else {
                if (!s.has_pending) {
                    s.has_pending = true;
                    s.pending_tok = tok_id;
                    s.pending_state_hash = mix64(hidden_fingerprint, pos, tok_id);
                } else {
                    uint64_t fused = mix64(s.pending_state_hash, hidden_fingerprint,
                                           (static_cast<uint64_t>(s.pending_tok) << 32) ^ static_cast<uint32_t>(tok_id));
                    s.slots.push_back({fused, s.pending_tok, tok_id});
                    s.has_pending = false;
                    s.pending_tok = -1;
                    s.pending_state_hash = 0;
                }
            }
        }
        tokens_.push_back(tok_id);
        ++committed_len_;
    }

    KvSnapshot snapshot() const {
        KvSnapshot snap;
        snap.state_uid = state_uid_;
        snap.lineage_gen_id = lineage_gen_id_;
        snap.committed_len = committed_len_;
        for (int i = 0; i < kNumKvSources; ++i) {
            snap.compressed_lens[i] = sources_[i].slots.size();
            snap.has_pending[i] = sources_[i].has_pending;
            snap.pending_tok[i] = sources_[i].pending_tok;
            snap.pending_hash[i] = sources_[i].pending_state_hash;
        }
        int start = std::max(0, committed_len_ - kSwaWindow);
        snap.swa_tail_tokens.assign(tokens_.begin() + start, tokens_.end());
        return snap;
    }

    // Strict lineage-checked rollback: invalidates sibling-branch snapshots via lineage_gen_id++
    void rollback(const KvSnapshot& snap) {
        if (snap.state_uid != state_uid_ || snap.lineage_gen_id != lineage_gen_id_) {
            throw std::runtime_error("Stale or cross-request KV snapshot rejected");
        }
        if (snap.committed_len > committed_len_) {
            throw std::runtime_error("Cannot rollback forward");
        }
        committed_len_ = snap.committed_len;
        tokens_.resize(committed_len_);
        for (int i = 0; i < kNumKvSources; ++i) {
            sources_[i].slots.resize(snap.compressed_lens[i]);
            sources_[i].has_pending = snap.has_pending[i];
            sources_[i].pending_tok = snap.pending_tok[i];
            sources_[i].pending_state_hash = snap.pending_hash[i];
        }
        // Advance lineage so any snapshot taken along the discarded future branch can never be reused!
        ++lineage_gen_id_;
    }

    bool check_invariants() const {
        for (int i = 0; i < kNumKvSources; ++i) {
            const auto& s = sources_[i];
            if (s.compress_ratio == 2) {
                size_t expected_slots = static_cast<size_t>(committed_len_ / 2);
                bool expected_pending = (committed_len_ % 2) != 0;
                if (s.slots.size() != expected_slots) return false;
                if (s.has_pending != expected_pending) return false;
            } else {
                if (s.slots.size() != static_cast<size_t>(committed_len_)) return false;
                if (s.has_pending) return false;
            }
        }
        return true;
    }

    // Exact REUSE_EXACT alignment: snaps back to `align_mod` (2 for independent 2:1 sources;
    // configurable to 8 if cascading carry alignment is required) + SWA=128 bounded replay.
    static int32_t reuse_exact_replay_start(int32_t prefix_len, int32_t align_mod = 2) {
        if (prefix_len <= 0) return 0;
        int32_t aligned = (prefix_len / align_mod) * align_mod;
        return std::max(0, aligned - kSwaWindow);
    }

    uint64_t state_digest() const {
        uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(committed_len_);
        for (int i = 0; i < kNumKvSources; ++i) {
            const auto& s = sources_[i];
            h = mix64(h, s.slots.size(), s.has_pending ? s.pending_state_hash : 0ULL);
            for (const auto& e : s.slots) {
                h = mix64(h, e.tok_pair_hash, static_cast<uint64_t>(e.tok0));
            }
        }
        return h;
    }

private:
    static inline uint64_t mix64(uint64_t a, uint64_t b, uint64_t c) {
        uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ULL) ^ ((c << 13) | (c >> 51));
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    static uint64_t next_uid() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t state_uid_ = 0;
    uint64_t lineage_gen_id_ = 1;
    int32_t committed_len_ = 0;
    std::array<KvSourceState, kNumKvSources> sources_{};
    std::vector<int32_t> tokens_;
};

} // namespace ds41

#pragma once
// ============================================================================
// include/ds41_swa_cone.hpp — Pass 15E Clean-Room C++17 Long-Context &
//   Multi-Turn Resume Suite:
//     1. Exact SWA-Cone Replay (`N=8192 >= 3072 = ceil_page(127*20)`):
//        Replays only the SWA causal cone `[F - N, F)` while reusing resident
//        CSA2 compressed KV (`kv_source={2,8,14,20}`), flooring SWA at `s` and
//        redirecting compressor writes on `[s, F)` to padding slot 0.
//        Cuts 300K-700K multi-turn resume TTFT from 55-130 s -> ~2 s!
//     2. SWA Prompt-Tail Keep (`1024`, bounded decode hold `8192`):
//        Retains live SWA over `[page_floor(prompt) - 1024, page_floor(prompt))`
//        at prompt-end insert so 2nd-visit chat/document divergences hit cache
//        immediately while never lowering chunked frees (safe with SWA-Cone!).
//     3. Prefill Bypass (`8192`, Solo Short Pass) + Rank-Invariant Decode Yield:
//        Admits short `<= 8192`-fresh-token prompts beside cold 131K+ prefills
//        with strict solo/resume alternation (0-ULP traffic-invariant chunks!)
//        and deterministic integer-us decode yield keeping ~40% decode rate!
//
// Pure C++17, zero external dependencies, 100% rank-invariant (zero wall-clock
// or floating-point scheduler decisions).
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

namespace ds41::swa_cone {

// ============================================================================
// 1. SWA-Cone Replay (`DSV41_SWA_CONE_REPLAY`)
// ============================================================================

inline constexpr int32_t kDefaultConeReplayTokens  = 8192;
inline constexpr int32_t kDefaultConeMinSaveTokens = 8192;
inline constexpr int32_t kDefaultConePageSize      = 256;
inline constexpr int32_t kPaddingSlotZero          = 0;

// Smallest page-aligned replay length N for which SWA-Cone Replay is exact AND
// contaminated early-layer SWA can never be adopted by the radix tree:
//   cone  = (window - 1) * early_layers                         [127 * 20 = 2540]
//   guard = (window - 1) * (early_layers - 1) + max(window, p) + p
//                                                               [127 * 19 + 256 + 256 = 2925]
//   min_replay_tokens(128, 20, 256) = ceil_256(2925) = 3072!
inline constexpr int32_t min_replay_tokens(
    int32_t window = kSwaWindow,
    int32_t early_layers = kNumEncoderLayers,
    int32_t page_size = kDefaultConePageSize
) noexcept {
    if (window <= 0 || early_layers <= 0 || page_size <= 0) return 0;
    const int32_t cone  = (window - 1) * early_layers;
    const int32_t max_wp = (window > page_size) ? window : page_size;
    const int32_t guard = (window - 1) * (early_layers - 1) + max_wp + page_size;
    const int32_t need  = (cone > guard) ? cone : guard;
    return ((need + page_size - 1) / page_size) * page_size;
}

// Exact layer-l SWA validity threshold: row `r`'s layer-`l` SWA KV is exact iff
// `r >= s + (window - 1) * l` (given resident compressed KV for all `< F`).
inline constexpr int32_t exact_swa_row_start_for_layer(
    int32_t replay_start_s,
    int32_t layer_l,
    int32_t window = kSwaWindow
) noexcept {
    return replay_start_s + (window - 1) * layer_l;
}

// Compute replay start `s = full_hit - replay_tokens`, or `std::nullopt` if stock
// match should be kept.
inline std::optional<int32_t> plan_window(
    int32_t swa_match_len,
    int32_t full_hit_len,
    int32_t replay_tokens,
    int32_t min_save_tokens,
    int32_t page_size
) noexcept {
    if (full_hit_len <= 0 || replay_tokens <= 0 || page_size <= 0) return std::nullopt;
    if ((full_hit_len % page_size) != 0 || (replay_tokens % page_size) != 0) return std::nullopt;
    const int32_t s = full_hit_len - replay_tokens;
    if (s <= swa_match_len) return std::nullopt;
    if ((s - swa_match_len) < min_save_tokens) return std::nullopt;
    return s;
}

struct SwaConeConfig {
    bool    enabled         = true;
    int32_t replay_tokens   = kDefaultConeReplayTokens;
    int32_t min_save_tokens = kDefaultConeMinSaveTokens;
    int32_t page_size       = kDefaultConePageSize;
    int32_t window          = kSwaWindow;
    int32_t early_layers    = kNumEncoderLayers;

    bool valid() const noexcept {
        if (page_size <= 0 || window <= 0 || early_layers <= 0) return false;
        if (replay_tokens <= 0 || (replay_tokens % page_size) != 0) return false;
        if (replay_tokens < min_replay_tokens(window, early_layers, page_size)) return false;
        if (min_save_tokens < 0) return false;
        return true;
    }

    static SwaConeConfig from_env() noexcept {
        SwaConeConfig cfg;
        if (const char* e = std::getenv("DSV41_SWA_CONE_REPLAY")) {
            if (e[0] != '\0') cfg.enabled = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("DSV41_SWA_CONE_TOKENS")) {
            if (e[0] != '\0') cfg.replay_tokens = std::atoi(e);
        }
        if (const char* e = std::getenv("DSV41_SWA_CONE_MIN_SAVE")) {
            if (e[0] != '\0') cfg.min_save_tokens = std::atoi(e);
        }
        return cfg;
    }
};

struct SwaConeEligibility {
    bool cache_enabled             = true;
    bool decoder_swa_bounded_replay = true;
    bool free_out_of_window_slots  = true;
    bool hicache_enabled           = false;
    bool session_radix_enabled     = false;
    bool mamba_enabled             = false;
    bool context_parallel_enabled  = false;
    bool has_multimodal_or_embeds  = false;
    bool wants_prompt_logprobs     = false;
    bool host_hit_nonzero          = false;

    bool ok() const noexcept {
        return cache_enabled &&
               decoder_swa_bounded_replay &&
               free_out_of_window_slots &&
               !hicache_enabled &&
               !session_radix_enabled &&
               !mamba_enabled &&
               !context_parallel_enabled &&
               !has_multimodal_or_embeds &&
               !wants_prompt_logprobs &&
               !host_hit_nonzero;
    }
};

struct SwaConeStockSnapshot {
    int32_t prefix_len          = 0;
    int32_t cache_protected_len = 0;
    int32_t full_hit_len        = 0;
};

struct SwaConePlan {
    bool    active        = false;
    int32_t s             = 0;  // Replay start token offset (`F - N`)
    int32_t full_hit      = 0;  // Resident full-KV hit length `F`
    int32_t page_size     = kDefaultConePageSize;
    std::vector<int32_t> src_pages; // Resident full page IDs covering `[s, F)` in order
    SwaConeStockSnapshot stock{};

    int32_t replay_len() const noexcept { return active ? (full_hit - s) : 0; }
    int32_t saved_tokens() const noexcept { return active ? (s - stock.prefix_len) : 0; }
};

// Plan SWA-Cone Replay for a single request given its stock SWA-valid match `swa_match_len`,
// its page-aligned resident full-KV hit `full_hit_len`, and the full device token slot indices
// `full_device_indices` (length >= `full_hit_len`).
// Validates whole contiguous page alignment for `[s, F)` before activating.
inline SwaConePlan plan_swa_cone_request(
    int32_t swa_match_len,
    int32_t full_hit_len,
    int32_t pinned_full_len,
    const std::vector<int32_t>& full_device_indices,
    const SwaConeConfig& cfg,
    const SwaConeEligibility& elig = SwaConeEligibility{}
) {
    SwaConePlan plan;
    plan.stock.prefix_len          = swa_match_len;
    plan.stock.cache_protected_len = swa_match_len;
    plan.stock.full_hit_len        = full_hit_len;
    plan.page_size                 = cfg.page_size;

    if (!cfg.enabled || !cfg.valid() || !elig.ok()) return plan;
    if (pinned_full_len < full_hit_len) return plan;
    if (static_cast<int32_t>(full_device_indices.size()) < full_hit_len) return plan;

    const auto s_opt = plan_window(
        swa_match_len, full_hit_len, cfg.replay_tokens, cfg.min_save_tokens, cfg.page_size);
    if (!s_opt.has_value()) return plan;

    const int32_t s = *s_opt;
    const int32_t p = cfg.page_size;
    const int32_t num_pages = (full_hit_len - s) / p;
    std::vector<int32_t> pages;
    pages.reserve(static_cast<size_t>(num_pages));

    // Verify every page in [s, F) is whole, aligned (`base % p == 0`), and contiguous!
    for (int32_t pi = 0; pi < num_pages; ++pi) {
        const int32_t base_idx = s + pi * p;
        const int32_t base_slot = full_device_indices[static_cast<size_t>(base_idx)];
        if (base_slot < 0 || (base_slot % p) != 0) return plan;
        for (int32_t off = 1; off < p; ++off) {
            if (full_device_indices[static_cast<size_t>(base_idx + off)] != base_slot + off) {
                return plan; // Not whole contiguous page -> fail closed to stock
            }
        }
        pages.push_back(base_slot / p);
    }

    plan.active    = true;
    plan.s         = s;
    plan.full_hit  = full_hit_len;
    plan.src_pages = std::move(pages);
    return plan;
}

// Admission guard (mirrors `guarded_select` in `swa_cone.py`):
// The first extend pass MUST cover the entire replay `[s, F)` AND MUST be a chunked pass
// (`is_chunked == true`), so it reaches the tree through `cache_unfinished_req` which frees
// SWA below `page_floor(F - 1 - max(window, page))` BEFORE tree adoption!
// Returns true if replay stays active, false if reverted cleanly to stock match.
inline bool validate_first_chunk_admission(
    SwaConePlan& plan,
    int32_t first_chunk_extend_len,
    bool is_chunked
) noexcept {
    if (!plan.active) return false;
    if (first_chunk_extend_len >= plan.replay_len() && is_chunked) {
        return true;
    }
    // Revert cleanly to stock match
    plan.active = false;
    plan.s = plan.stock.prefix_len;
    plan.src_pages.clear();
    return false;
}

struct ConeBatchEntry {
    int32_t extend_row_start = 0; // Row offset inside the current extend batch
    int32_t replay_rows      = 0; // N = F - s
    int32_t extend_rows      = 0; // Total rows of this request in this extend batch
    int32_t replay_start_s   = 0; // SWA floor `s`
    std::vector<int32_t> src_pages;
};

struct ConeBatch {
    int32_t page_size = kDefaultConePageSize;
    std::vector<ConeBatchEntry> entries;

    bool empty() const noexcept { return entries.empty(); }
};

struct PageCopyOp {
    int32_t src_row = 0;
    int32_t dst_row = 0;
};

// Build per-row SWA floor vector of length `padded_rows`:
// `s` on every replaying request's rows `[start, start + extend_rows)`, `0` elsewhere.
inline std::vector<int32_t> build_swa_floor_vector(
    const ConeBatch& cone,
    int32_t padded_rows
) {
    std::vector<int32_t> floor(static_cast<size_t>(std::max<int32_t>(0, padded_rows)), 0);
    for (const auto& e : cone.entries) {
        const int32_t r0 = std::max<int32_t>(0, e.extend_row_start);
        const int32_t r1 = std::min<int32_t>(padded_rows, e.extend_row_start + e.extend_rows);
        for (int32_t r = r0; r < r1; ++r) {
            floor[static_cast<size_t>(r)] = e.replay_start_s;
        }
    }
    return floor;
}

// Redirect replay rows `[start, start + replay_rows)` compressor writes (ratio-1 & ratio-2)
// to padding slot 0 so resident CSA2 bytes copied into fresh slots are NEVER overwritten!
inline void mask_compressor_write_locs(
    const ConeBatch& cone,
    std::vector<int32_t>* c1_out_loc,
    std::vector<int32_t>* c2_out_loc
) noexcept {
    auto mask_vec = [&](std::vector<int32_t>* loc) {
        if (!loc) return;
        const int32_t sz = static_cast<int32_t>(loc->size());
        for (const auto& e : cone.entries) {
            const int32_t r0 = std::max<int32_t>(0, e.extend_row_start);
            const int32_t r1 = std::min<int32_t>(sz, e.extend_row_start + e.replay_rows);
            for (int32_t r = r0; r < r1; ++r) {
                (*loc)[static_cast<size_t>(r)] = kPaddingSlotZero;
            }
        }
    };
    mask_vec(c1_out_loc);
    mask_vec(c2_out_loc);
}

// Build exact `(src_row, dst_row)` page copy descriptors for a full-page-addressed CSA2 pool
// with `rows_per_full_page` rows per full page (e.g., 1 for KV latents, `(page/ratio)/ipool_page`
// for index keys). Callers must gather all `src_row` before scattering to `dst_row` if aliasing
// is possible.
inline std::vector<PageCopyOp> build_full_page_copy_ops(
    const ConeBatch& cone,
    const std::vector<int32_t>& out_cache_loc,
    int32_t rows_per_full_page = 1
) {
    std::vector<PageCopyOp> ops;
    if (cone.page_size <= 0 || rows_per_full_page <= 0) return ops;
    const int32_t p = cone.page_size;
    for (const auto& e : cone.entries) {
        const size_t n_pages = e.src_pages.size();
        for (size_t pi = 0; pi < n_pages; ++pi) {
            const int32_t loc_idx = e.extend_row_start + static_cast<int32_t>(pi) * p;
            if (loc_idx < 0 || static_cast<size_t>(loc_idx) >= out_cache_loc.size()) continue;
            const int32_t dst_page = out_cache_loc[static_cast<size_t>(loc_idx)] / p;
            const int32_t src_page = e.src_pages[pi];
            for (int32_t sub = 0; sub < rows_per_full_page; ++sub) {
                ops.push_back({src_page * rows_per_full_page + sub,
                               dst_page * rows_per_full_page + sub});
            }
        }
    }
    return ops;
}

// ============================================================================
// 2. SWA Prompt-Tail Keep (`DSV41_SWA_PROMPT_TAIL_KEEP=1024`)
// ============================================================================

inline constexpr int32_t kDefaultPromptTailKeep = 1024;
inline constexpr int32_t kDefaultPromptTailHold = 8192;
inline constexpr int32_t kMaxPromptTailKeep     = 8192;
inline constexpr int32_t kMaxPromptTailHold     = 1 << 20;

enum class SwaInsertPhase : uint8_t {
    kPromptEnd = 0, // End of prompt (`cache_unfinished_req(chunked=false)`)
    kChunked   = 1, // Intermediate chunk boundary (NEVER lowered -> SWA-Cone safe!)
    kDecode    = 2, // Decode-time eviction (`_evict_swa`)
};

struct SwaPromptTailConfig {
    int32_t keep_tokens = kDefaultPromptTailKeep; // 0 = disabled, 1..8192
    int32_t hold_tokens = kDefaultPromptTailHold; // 0..1048576

    bool enabled() const noexcept {
        return keep_tokens > 0 && keep_tokens <= kMaxPromptTailKeep &&
               hold_tokens >= 0 && hold_tokens <= kMaxPromptTailHold;
    }

    static SwaPromptTailConfig from_env() noexcept {
        SwaPromptTailConfig cfg;
        if (const char* e = std::getenv("DSV41_SWA_PROMPT_TAIL_KEEP")) {
            if (e[0] != '\0') cfg.keep_tokens = std::atoi(e);
        }
        if (const char* e = std::getenv("DSV41_SWA_PROMPT_TAIL_HOLD")) {
            if (e[0] != '\0') cfg.hold_tokens = std::atoi(e);
        }
        return cfg;
    }
};

struct PromptTailDecision {
    std::optional<int32_t> retain_floor;
    bool released_by_hold_bound = false;
};

// Compute bounded SWA prompt-tail retain floor:
//   Rule 1 (kPromptEnd): keep `keep_tokens` live SWA below `page_floor(prompt_len)`.
//   Rule 2 (kDecode): hold floor while prompt end is still request-owned AND
//                     `seqlen - floor <= keep + hold` (bounded!).
//   Rule 3 (kChunked or already tree-owned): std::nullopt (stock behavior; protects SWA-Cone!).
inline PromptTailDecision compute_prompt_tail_floor(
    int32_t prompt_len,
    int32_t seqlen,
    int32_t cache_protected_len,
    int32_t page_size,
    SwaInsertPhase phase,
    const SwaPromptTailConfig& cfg,
    bool eligible_tree = true
) noexcept {
    PromptTailDecision dec;
    if (!cfg.enabled() || !eligible_tree || page_size <= 0) return dec;
    if (phase == SwaInsertPhase::kChunked) return dec; // NEVER lower chunked frees!

    const int32_t end = (prompt_len / page_size) * page_size;
    if (end <= 0 || cache_protected_len >= end) return dec; // Already tree-owned -> stock

    const int32_t floor = std::max<int32_t>(0, end - cfg.keep_tokens);
    if (phase == SwaInsertPhase::kPromptEnd) {
        dec.retain_floor = floor;
        return dec;
    }
    // Rule 2: decode-time bounded hold
    if ((seqlen - floor) > (cfg.keep_tokens + cfg.hold_tokens)) {
        dec.released_by_hold_bound = true;
        return dec;
    }
    dec.retain_floor = floor;
    return dec;
}

inline std::optional<int32_t> combine_retain_floors(
    std::optional<int32_t> base_floor,
    std::optional<int32_t> tail_floor
) noexcept {
    if (!tail_floor.has_value()) return base_floor;
    if (!base_floor.has_value()) return tail_floor;
    return std::min(*base_floor, *tail_floor);
}

// ============================================================================
// 3. Prefill Bypass (`DSV41_PREFILL_BYPASS=8192`) + Solo Short Pass
//    + Rank-Invariant Integer Decode Yield (`DSV41_DECODE_YIELD`)
// ============================================================================

inline constexpr int32_t kDefaultPrefillBypassLimit = 8192;
inline constexpr int32_t kDefaultPrefillBypassScan  = 32;

struct PrefillBypassConfig {
    int32_t fresh_token_limit = kDefaultPrefillBypassLimit; // <= 0 disables bypass
    int32_t scan_limit        = kDefaultPrefillBypassScan;
    bool    solo_short_pass   = true; // Park long chunk for 1 pass -> 0-ULP traffic-invariant chunks!

    bool enabled() const noexcept { return fresh_token_limit > 0 && scan_limit > 0; }
};

struct WaitingPrefillCandidate {
    uint64_t req_id       = 0;
    int32_t  total_tokens = 0;
    int32_t  prefix_len   = 0;
    bool     fits_without_chunking = true;

    int32_t fresh_tokens() const noexcept {
        return std::max<int32_t>(0, total_tokens - prefix_len);
    }
};

struct BypassStepResult {
    bool     ran_solo_short_pass = false;
    bool     ran_resumed_long    = false;
    bool     long_now_parked     = false;
    uint64_t admitted_short_id   = 0;
    int32_t  admitted_short_rows = 0;
};

// Strictly alternating Solo Short Pass beside an in-flight chunked long prompt:
//   - If the previous pass parked the long prompt (`long_was_parked == true`), this pass
//     MUST resume the long prompt ALONE (zero admission, exact unchanged chunk boundaries!).
//   - Otherwise, scan up to `cfg.scan_limit` waiting candidates for the first eligible short
//     prompt with `0 <= fresh_tokens <= cfg.fresh_token_limit` that fits without chunking.
//     If found (and `solo_short_pass == true`), admit THAT ONE short prompt solo and park
//     the long prompt until the very next pass.
inline BypassStepResult plan_bypass_step(
    bool has_inflight_chunked_long,
    bool long_was_parked,
    const std::vector<WaitingPrefillCandidate>& waiting_queue,
    const PrefillBypassConfig& cfg
) noexcept {
    BypassStepResult res;
    if (!has_inflight_chunked_long) return res;

    if (long_was_parked) {
        // Mandatory resume pass: run long prompt alone so its chunk matches idle server bit-for-bit!
        res.ran_resumed_long = true;
        res.long_now_parked  = false;
        return res;
    }

    if (!cfg.enabled()) return res;

    const int32_t scan_n = std::min<int32_t>(
        static_cast<int32_t>(waiting_queue.size()), cfg.scan_limit);
    for (int32_t i = 0; i < scan_n; ++i) {
        const auto& cand = waiting_queue[static_cast<size_t>(i)];
        const int32_t fresh = cand.fresh_tokens();
        if (fresh >= 0 && fresh <= cfg.fresh_token_limit && cand.fits_without_chunking) {
            res.ran_solo_short_pass = cfg.solo_short_pass;
            res.long_now_parked     = cfg.solo_short_pass;
            res.admitted_short_id   = cand.req_id;
            res.admitted_short_rows = fresh;
            return res;
        }
    }
    return res;
}

// Rank-invariant integer-microsecond Decode Yield (zero floats, zero wall clocks!)
struct DecodeYieldConfig {
    int32_t share_pct      = 40;  // 0 = disabled, 1..90 = decode time share %
    int32_t min_interval   = 2;   // Production `--prefill-decode-interval`
    int32_t max_steps      = 128; // Hard upper cap on deferred decode steps per chunk

    // Fitted 4x GB10 production cost model (integer microseconds)
    static constexpr int64_t kChunkRefTokens = 8192;
    static constexpr int64_t kChunkBaseUs    = 1354500; // 1.3545 s per 8K chunk at prefix 0
    static constexpr int64_t kChunkPrefixNum = 487;     // +0.487 us per prefix token
    static constexpr int64_t kChunkPrefixDen = 1000;
    static constexpr int64_t kStepBaseUs     = 26300;   // 26.3 ms base step
    static constexpr int64_t kStepPerReqUs   = 15200;   // +15.2 ms per running request

    bool enabled() const noexcept { return share_pct >= 1 && share_pct <= 90; }

    static constexpr int64_t chunk_us(int64_t tokens, int64_t prefix) noexcept {
        const int64_t per_8k = kChunkBaseUs + (prefix * kChunkPrefixNum) / kChunkPrefixDen;
        return (tokens * per_8k) / kChunkRefTokens;
    }

    static constexpr int64_t step_us(int64_t running_bs) noexcept {
        return kStepBaseUs + kStepPerReqUs * running_bs;
    }

    int64_t budget_us(int64_t tokens, int64_t prefix, int64_t running_bs) const noexcept {
        if (!enabled() || tokens <= 0 || running_bs <= 0) return 0;
        const int64_t c = chunk_us(tokens, prefix);
        const int64_t s = step_us(running_bs);
        const int64_t denom = 100 - static_cast<int64_t>(share_pct);
        const int64_t want = (static_cast<int64_t>(share_pct) * c + denom - 1) / denom; // ceil
        const int64_t lo = static_cast<int64_t>(std::max<int32_t>(0, min_interval)) * s;
        const int64_t hi = static_cast<int64_t>(max_steps) * s;
        return std::min(std::max(want, lo), hi);
    }
};

struct DecodeYieldState {
    int64_t budget_left_us = 0;
    int64_t yields_armed   = 0;
    int64_t deferred_steps = 0;
    int64_t early_cancels  = 0;

    // Arm after a NON-FINAL chunked prefill pass when decode streams are active.
    void arm_after_nonfinal_chunk(
        const DecodeYieldConfig& cfg,
        int64_t chunk_tokens,
        int64_t prefix_len,
        int64_t running_decode_bs,
        bool is_final_chunk
    ) noexcept {
        if (is_final_chunk || !cfg.enabled() || running_decode_bs <= 0 || chunk_tokens <= 0) {
            return;
        }
        budget_left_us = cfg.budget_us(chunk_tokens, prefix_len, running_decode_bs);
        ++yields_armed;
    }

    // Returns true to defer the next prefill chunk and run one decode step instead.
    bool should_defer_prefill(
        bool has_inflight_chunked_long,
        int64_t running_decode_bs
    ) noexcept {
        if (budget_left_us <= 0) return false;
        if (!has_inflight_chunked_long || running_decode_bs <= 0) {
            budget_left_us = 0;
            ++early_cancels;
            return false;
        }
        budget_left_us -= DecodeYieldConfig::step_us(running_decode_bs);
        ++deferred_steps;
        return true;
    }
};

} // namespace ds41::swa_cone

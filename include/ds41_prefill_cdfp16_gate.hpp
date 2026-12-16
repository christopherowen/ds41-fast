#pragma once

#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

namespace ds41::p35a {

// M is the full chunk, never the number of rows owned by a half or a rank.
inline constexpr bool cdfp16_eligible(pingpong::PingPongMode mode, int M) noexcept {
    return mode == pingpong::PingPongMode::kHybrid16kW1W3 && M >= 12288;
}

// The existing dual-MB schedule occupies bits 0..38. A different wire
// protocol must disagree even when it happens to use the same band count.
inline uint64_t cdfp16_agreement(const prefill_p16l::W2DirectMrCdfp16Plan& p) noexcept {
    return (uint64_t(p.pad_zero_rows) << 40) | (uint64_t{1} << 39) | (uint64_t(p.num_bands) << 3) |
           (uint64_t(p.split_ma_sp) << 8) | (uint64_t(p.split_mb_sp) << 23);
}

// The two globaltimer samples bracket run_moe_sublayer on the main stream.
inline constexpr size_t kStampBytes = 2 * kNumLayers * sizeof(uint64_t);
inline double moe_region_ms(const uint64_t* stamps, int first, int end) noexcept {
    if (!stamps || first < 0 || first >= end || end > kNumLayers) return -1.0;
    uint64_t ns = 0;
    for (int l = first; l < end; ++l) {
        const auto start = stamps[2 * l], stop = stamps[2 * l + 1];
        if (!start || stop < start) return -1.0;
        ns += stop - start;
    }
    return static_cast<double>(ns) / 1e6;
}

// Single-slot terminal prompt only. No earlier layer may drop FFN rows:
// later SWA windows, compression and DSpark taps still consume them.
inline constexpr bool trim_final_moe(int layer, int rows, bool binv, bool final_prompt,
                                     bool sp, bool need_all_rows) noexcept {
    return binv && final_prompt && !sp && !need_all_rows &&
           layer == kNumLayers - 1 && rows > 1 && rows <= 96;
}

} // namespace ds41::p35a

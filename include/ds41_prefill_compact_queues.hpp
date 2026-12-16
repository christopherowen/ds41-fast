#pragma once

#include "ds41_prefill_w2_reuse_policy.hpp"
#include <climits>
#include <cstdlib>

namespace ds41::p41h {

inline constexpr int kSizedMaxM = 4608;

// The old on/off switch remains an explicit override (including forced
// Mode 4). An invalid maximum fails closed instead of enabling a long run.
inline int sized_max_m(const char* raw) noexcept {
    if (!raw || !*raw) return kSizedMaxM;
    char* end = nullptr;
    const long n = std::strtol(raw, &end, 10);
    return *end == '\0' && n > 0 && n < INT_MAX ? static_cast<int>(n) : 0;
}

constexpr bool encoder_sized(int m, bool mode1, int forced, int max_m) noexcept {
    return forced >= 0 ? forced != 0 : mode1 && m >= 4096 && m <= max_m;
}

inline bool request_encoder_sized(int m, bool mode1) noexcept {
    static const int max_m = sized_max_m(std::getenv("DS41_W1W3_P24D_SIZED_MAX_M"));
    return encoder_sized(m, mode1, p37b::sized_w1w3_override(), max_m);
}

// A full tile covers 96 rows and a retained final tile covers at least
// 65. Bound the launch independently of the allocation used by the scan.
constexpr int sized_main_blocks(int m, int n, int limit) noexcept {
    const int blocks = (m * kTopK / 65) * n;
    return blocks < limit ? blocks : limit;
}

constexpr bool split_scan(int m, bool hybrid, bool packed_p24d, bool joint_w2) noexcept {
    return hybrid && packed_p24d && !joint_w2 && m > 0 && m <= 16384;
}

} // namespace ds41::p41h

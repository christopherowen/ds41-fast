#pragma once

#include <cstddef>
#include <cstdint>

// Decode-only descriptors. Existing prefill offsets and hybrid bytes stay intact.
namespace ds41::inline_w2 {

inline constexpr unsigned kScales = 18;
inline constexpr uint32_t kMask = (1u << kScales) - 1u;
inline constexpr uint32_t kFallback = 1u << 31;
inline constexpr uint32_t kReserved = 0x7c000000u;

#ifdef __CUDACC__
#define DS41_W2_HD __host__ __device__
#else
#define DS41_W2_HD
#endif

DS41_W2_HD inline constexpr bool is_inline(uint32_t word) noexcept {
    return (word & kFallback) == 0;
}

// Bits 25..18 store the base. Bit i is the delta of scale i, little-endian.
DS41_W2_HD inline bool pack(uint8_t base, uint32_t deltas, uint32_t& word) noexcept {
    if (deltas > kMask || (base == 255 && deltas != 0)) return false;
    word = (uint32_t(base) << kScales) | deltas;
    return true;
}

// The caller supplies the byte offset of the original hybrid row for a
// non-inline span. All 31 low bits are available to fallback descriptors.
inline bool encode(const uint8_t* row, size_t offset, uint32_t& word) noexcept {
    if (!row) return false;
    uint8_t base = row[0];
    for (unsigned i = 1; i < kScales; ++i)
        if (row[i] < base) base = row[i];
    uint32_t deltas = 0;
    for (unsigned i = 0; i < kScales; ++i) {
        const unsigned delta = row[i] - base;
        if (delta > 1) {
            if (offset >= kFallback) return false;
            word = kFallback | static_cast<uint32_t>(offset);
            return true;
        }
        deltas |= delta << i;
    }
    return pack(base, deltas, word);
}

DS41_W2_HD inline bool decode(uint32_t word, uint8_t* row,
                              const uint8_t* hybrid = nullptr, size_t bytes = 0) noexcept {
    if (!row) return false;
    if (is_inline(word)) {
        const auto base = static_cast<uint8_t>(word >> kScales);
        if ((word & kReserved) || (base == 255 && (word & kMask))) return false;
        for (unsigned i = 0; i < kScales; ++i)
            row[i] = static_cast<uint8_t>(base + ((word >> i) & 1u));
        return true;
    }
    const size_t off = word & ~kFallback;
    if (!hybrid || off >= bytes) return false;
    const uint8_t* p = hybrid + off;
    const unsigned mode = p[0];
    if (mode == 0) {
        if (bytes - off < 1 + kScales) return false;
        for (unsigned i = 0; i < kScales; ++i) row[i] = p[1 + i];
        return true;
    }
    if (mode > 2 || bytes - off < 2 + (kScales * mode + 7) / 8) return false;
    for (unsigned i = 0; i < kScales; ++i) {
        const unsigned bit = i * mode;
        const unsigned delta = (p[2 + bit / 8] >> (bit % 8)) & ((1u << mode) - 1u);
        if (p[1] + delta > 255) return false;
        row[i] = static_cast<uint8_t>(p[1] + delta);
    }
    return true;
}

#undef DS41_W2_HD
} // namespace ds41::inline_w2

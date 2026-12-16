#pragma once
#include "ds41_config.h"

namespace ds41::longctx::cand {

#ifdef __CUDACC__
#define DS41_CAND_HD __host__ __device__
#else
#define DS41_CAND_HD
#endif

// L20 selects blocks independently of the 512 individual attention keys.
// Lists are ascending, with the forced last (possibly partial) block at the end.
static_assert(kCandidateBlockSize == 8 && kIndexTopK == 512);
inline constexpr int max_blocks = kCandidateTopKBlocks;
inline constexpr int max_keys = max_blocks * kCandidateBlockSize;
inline constexpr int threads = 256;
inline constexpr int stripes = max_keys / threads;
inline constexpr int groups = max_keys / 32;
inline constexpr int groups_per_thread = groups / threads;
// Reuse the two split-index planes. Each vector store stays in one plane.
inline constexpr int stride_a = max_keys / 2;
inline constexpr int stride_b = max_keys - stride_a;
inline constexpr int plane_words = 1152 * kIndexTopK;
inline constexpr int radix_rows = plane_words / stride_a;
static_assert(stride_a % 2 == 0 && stride_b % 2 == 0);
static_assert(radix_rows * stride_a <= plane_words && radix_rows * stride_b <= plane_words);
static_assert(stripes * threads == max_keys && groups_per_thread * threads == groups);

DS41_CAND_HD inline constexpr int visible(int blocks, int len) {
    // A mixed batch can also contain short, unrestricted rows.
    if (!blocks) return len <= max_keys ? len : 0;
    return (blocks - 1) * 8 + ((len - 1) & 7) + 1;
}

DS41_CAND_HD inline constexpr int position(const int32_t* row, int ev) {
    return row ? row[ev >> 3] * 8 + (ev & 7) : ev;
}

DS41_CAND_HD inline constexpr uint32_t ordinal(uint32_t bits) {
    // Map both signs of NaN to -inf. No live key can alias padding.
    if ((bits & 0x7fffffffu) > 0x7f800000u) bits = 0xff800000u;
    // Match FP32 == for signed zero. Every non-NaN score, including -inf,
    // ranks above the zero sentinel for padding.
    if ((bits << 1) == 0) bits = 0;
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

// All blocks before last are complete. Give the forced block priority
// even over +inf, and exclude all-masked blocks as in top.values > -inf.
DS41_CAND_HD inline constexpr uint32_t block_score(const uint32_t* scores, int block, int last) {
    if (block == last) return 0xffffffffu;
    uint32_t best = ordinal(0xff800000u);
    for (int j = 0; j < kCandidateBlockSize; ++j) {
        const uint32_t v = scores[block * kCandidateBlockSize + j];
        if (v > best) best = v;
    }
    return best == ordinal(0xff800000u) ? 0u : best;
}

// A single integer scan computes both exclusive counts. Neither field
// can carry into the other, even for an all-equal row.
static_assert(threads * stripes < 65536);
DS41_CAND_HD inline constexpr uint32_t counts(uint32_t greater, uint32_t equal) {
    return (equal << 16) | greater;
}
DS41_CAND_HD inline constexpr uint32_t offset(uint32_t before, uint32_t ties) {
    const uint32_t eq = before >> 16;
    return (before & 65535u) + (eq < ties ? eq : ties);
}

#undef DS41_CAND_HD
} // namespace ds41::longctx::cand

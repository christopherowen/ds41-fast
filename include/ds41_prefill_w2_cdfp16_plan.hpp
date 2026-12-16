#pragma once
// ============================================================================
// include/ds41_prefill_w2_cdfp16_plan.hpp — Pass 16L Strict 0-ULP Piggyback
//   Certified Direct-MR CDFP-16 W2 Wire Compressor (Plan, ABI, & Host Sim)
//
// Architecture (Design D2 — Strict 0-ULP Piggyback Certified Hybrid):
//   - Uses `B` Direct-MR bands (`B >= 3`, e.g., 20 x 256 @ 16K, 10 x 512 @ 8K,
//     5 x 1024 @ 4K; `q_elems <= 1,179,648` per peer):
//       * Bands `0 .. B-3`: Fused Direct-MR CDFP-16 R1 (`2.03125 B/elem`)
//         written straight in registers at Slot 5 into `slot->tx_buf + 128`,
//         plus coalesced tagged `uint16_t res16` (+ rare sparse `extra16`)
//         into 3 cyclic GPU HBM planes (`b % 3`).
//       * Bands `B-2 .. B-1`: Exact FP32 (`4.000 B/elem`) tail bands so ALL
//         in-flight bitmaps and patches drain cleanly by Exchange `B-1` with
//         ZERO layer-end repair round!
//   - Single FIFO `ALLTOALL_VAR_BYTES_1HOP` exchange per band carries up to
//     3 cache-line-disjoint (128B-aligned) sections per peer:
//       [0 .. 128)                       : P16lPiggybackHeader (RingVarSliceHeader + meta)
//       [128 .. 128 + curr_bytes)        : Band `b` payload (CDFP-16 R1 or FP32)
//                                          written DIRECTLY by W2 kernel on `stream_`!
//       [128 + curr .. + bmap_bytes)     : Band `b-1` uncertified bitmap (0.125 B/elem)
//       [128 + curr + bmap .. total)     : Band `b-2` exact tagged patch to peer `k`
//                                          (`patch_r16[n_uncert]` + sparse `ExtraEntry`
//                                           OR dense `extra16[n_uncert]`, strictly <= 4 B/uncert!)
//   - Strict worst-case single-exchange size per peer (even at 100% adversarial
//     uncertified + 100% hard-escape inputs!):
//       128 B + 4.5 MiB (FP32) + 0.140625 MiB (bmap) + 4.5 MiB (patch)
//       = 9.140625 MiB + 128 B <= 12 MiB RX slot cap -> UNCONDITIONAL FIT, ZERO OVERFLOW!
//   - Mathematical Guarantee:
//       PROVABLY 0 / N BF16 bit diffs vs canonical `RNE_BF16((r0+r1)+(r2+r3))`
//       on EVERY IEEE-754 FP32 input (including cancellation, subnormals, Inf,
//       NaN, odd M % 4 != 0, Mode 1 Split-AB, and DS41_BATCH_INVARIANT_EXACT=1)!
// ============================================================================

#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_P16L_HD __host__ __device__ __forceinline__
#else
#define DS41_P16L_HD inline
#endif

namespace ds41 {
namespace prefill_p16l {

// ============================================================================
// Environment Control (Default OFF = 0 until live 4-Spark RoCE A/B!)
// ============================================================================

inline constexpr bool kDefaultW2DirectMrCdfp16 = false;

inline bool env_w2_direct_mr_cdfp16() noexcept {
    const char* v = std::getenv("DS41_W2_DIRECT_MR_CDFP16");
    if (!v || v[0] == '\0') return kDefaultW2DirectMrCdfp16;
    return std::atoi(v) != 0;
}

// ============================================================================
// Wire Format Constants & 128B-Aligned Piggyback Header ABI
// ============================================================================

inline constexpr uint32_t kP16lVarSliceMagic       = 0x56415231u; // Matches kRingVarSliceMagic ("VAR1")
inline constexpr uint32_t kP16lHeaderMagic2        = 0x5031364Cu; // "P16L"
inline constexpr size_t   kP16lHeaderBytes         = 128u;        // Disjoint 128B cache line from W2 payload!
inline constexpr size_t   kP16lRegionAlign         = 128u;        // Every piggyback section starts on 128B boundary
inline constexpr size_t   kP16lPatchSubAlign       = 16u;
inline constexpr uint16_t kP16lCodePosZero         = static_cast<uint16_t>((7u << 12) | ds41::cdfp16::kMantExactZero);
// Separate outgoing peer compactions. Self repair finishes first on the
// same stream, so it can still use lane zero. Strides are in elements.
inline constexpr int kPatchPeers = 3, kScanStride = 256, kScalarStride = 16;
struct PatchOffsets { size_t index, scan, scalar; };
DS41_P16L_HD PatchOffsets patch_offsets(size_t peer, size_t q) noexcept {
    return {peer * q, peer * kScanStride, peer * kScalarStride};
}

inline constexpr int      kP16lCyclicPlanes        = 3;           // b % 3 cyclic planes (100% race-free!)

enum P16lHeaderFlags : uint32_t {
    kP16lFlagNone       = 0u,
    kP16lFlagCurrFp32   = 1u << 0, // Current band payload is exact FP32 (tail bands B-2, B-1)
    kP16lFlagHasBmap    = 1u << 1, // Carries Band `b-1` uncertified bitmap
    kP16lFlagHasPatch   = 1u << 2, // Carries Band `b-2` tagged residual patch
    kP16lFlagDenseExtra = 1u << 3, // Patch extra16 is dense uint16[n_uncert] (else sparse P16lExtraEntry[n_extra])
};

// Sparse extra16 entry used whenever `n_extra <= n_uncert / 4` (>99.99% of bands).
// Strictly <= 2 * n_uncert bytes so total patch (`patch_r16 + extra`) <= 4 * n_uncert bytes ALWAYS!
struct alignas(8) P16lExtraEntry {
    uint32_t u_idx; // Index into uncertified list [0 .. n_uncert - 1]
    uint16_t lo16;  // Raw FP32 low 16 bits (`raw & 0xFFFF`)
    uint16_t pad;   // Must be 0
};
static_assert(sizeof(P16lExtraEntry) == 8u, "P16lExtraEntry must be 8 bytes");
static_assert(std::is_standard_layout<P16lExtraEntry>::value, "P16lExtraEntry must be standard-layout");

// 128-byte self-describing piggyback slice header.
// First 16 bytes are ABI-identical to `ds41::comm::RingVarSliceHeader` (`magic, total_bytes, meta0, meta1`).
struct alignas(128) P16lPiggybackHeader {
    // --- Bytes 0..15: RingVarSliceHeader prefix ---
    uint32_t magic;              // Must equal kP16lVarSliceMagic ("VAR1")
    uint32_t total_bytes;        // Exact wire bytes for this peer slice (16B-aligned, >= 128, <= max_slice_bytes)
    uint32_t flags;              // P16lHeaderFlags bitmask (RingVarSliceHeader::meta0)
    uint32_t band_idx;           // Current band index 0..B-1 (RingVarSliceHeader::meta1)
    // --- Bytes 16..63: Pass 16L piggyback section metadata ---
    uint32_t magic2;             // Must equal kP16lHeaderMagic2 ("P16L")
    uint32_t q_elems;            // Elements per peer for each band
    uint32_t curr_payload_bytes; // 128B-aligned byte length of current band payload starting at offset 128
    uint32_t bmap_offset;        // Byte offset of Band `b-1` bitmap (0 if !HasBmap)
    uint32_t bmap_bytes;         // 128B-aligned byte length of Band `b-1` bitmap (0 if !HasBmap)
    uint32_t patch_offset;       // Byte offset of Band `b-2` patch (0 if !HasPatch)
    uint32_t patch_n_uncert;     // Number of uncertified elements patched for Band `b-2`
    uint32_t patch_n_extra;      // Number of extra16 elements (sparse count when !DenseExtra)
    uint32_t patch_bytes;        // 16B-aligned byte length of Band `b-2` patch
    uint32_t num_bands;          // Total bands B for sanity check
    uint32_t self_rank;          // Sender rank 0..3
    uint32_t reserved0;
    // --- Bytes 64..127: Cache-line padding to 128 bytes ---
    uint32_t reserved[16];
};
static_assert(sizeof(P16lPiggybackHeader) == kP16lHeaderBytes, "P16lPiggybackHeader must be 128 bytes");
static_assert(alignof(P16lPiggybackHeader) == 128u, "P16lPiggybackHeader must be 128-byte aligned");
static_assert(std::is_standard_layout<P16lPiggybackHeader>::value,
              "P16lPiggybackHeader must be standard-layout");

// ============================================================================
// Exact Wire Size & Offset Helpers (Host + Device)
// ============================================================================

DS41_P16L_HD size_t p16l_align_up(size_t v, size_t a) noexcept {
    const size_t rem = v % a;
    return (rem == 0u) ? v : (v + (a - rem));
}

DS41_P16L_HD size_t p16l_r1_codes_bytes(size_t q_elems) noexcept {
    return p16l_align_up(q_elems * sizeof(uint16_t), kP16lRegionAlign);
}

DS41_P16L_HD size_t p16l_r1_emax_bytes(size_t q_elems) noexcept {
    return p16l_align_up(ds41::cdfp16::num_blocks(q_elems) * sizeof(uint8_t), kP16lRegionAlign);
}

DS41_P16L_HD size_t p16l_r1_payload_bytes(size_t q_elems) noexcept {
    return p16l_r1_codes_bytes(q_elems) + p16l_r1_emax_bytes(q_elems);
}

DS41_P16L_HD size_t p16l_fp32_payload_bytes(size_t q_elems) noexcept {
    return p16l_align_up(q_elems * sizeof(float), kP16lRegionAlign);
}

DS41_P16L_HD size_t p16l_bmap_bytes(size_t q_elems) noexcept {
    return p16l_align_up(ds41::cdfp16::bitmap_bytes(q_elems), kP16lRegionAlign);
}

// Switch from sparse P16lExtraEntry (8B each) to dense uint16[n_uncert] (2B each)
// whenever `8 * n_extra > 2 * n_uncert` (i.e., `n_extra * 4 > n_uncert`), guaranteeing
// total extra bytes <= 2 * n_uncert and total patch bytes <= align16(4 * n_uncert) ALWAYS!
DS41_P16L_HD bool p16l_use_dense_extra(size_t n_uncert, size_t n_extra) noexcept {
    return (n_uncert > 0u) && (n_extra * 4u > n_uncert);
}

DS41_P16L_HD size_t p16l_patch_r16_bytes(size_t n_uncert) noexcept {
    return p16l_align_up(n_uncert * sizeof(uint16_t), kP16lPatchSubAlign);
}

DS41_P16L_HD size_t p16l_patch_extra_bytes(size_t n_uncert, size_t n_extra) noexcept {
    if (n_uncert == 0u || n_extra == 0u) return 0u;
    if (p16l_use_dense_extra(n_uncert, n_extra)) {
        return p16l_align_up(n_uncert * sizeof(uint16_t), kP16lPatchSubAlign);
    }
    return p16l_align_up(n_extra * sizeof(P16lExtraEntry), kP16lPatchSubAlign);
}

DS41_P16L_HD size_t p16l_patch_bytes(size_t n_uncert, size_t n_extra) noexcept {
    if (n_uncert == 0u) return 0u;
    return p16l_patch_r16_bytes(n_uncert) + p16l_patch_extra_bytes(n_uncert, n_extra);
}

DS41_P16L_HD size_t p16l_max_patch_bytes(size_t q_elems) noexcept {
    // Worst-case: 100% uncertified + dense extra16 (n_extra == q_elems)
    return p16l_patch_r16_bytes(q_elems) + p16l_align_up(q_elems * sizeof(uint16_t), kP16lPatchSubAlign);
}

// Strict worst-case single-exchange slice stride (even on Band B-2 carrying
// FP32(B-2) + bmap(B-3) + 100%-adversarial patch(B-4)!).
DS41_P16L_HD size_t p16l_max_slice_bytes(size_t q_elems) noexcept {
    const size_t curr_max = p16l_fp32_payload_bytes(q_elems);
    const size_t bmap_max = p16l_bmap_bytes(q_elems);
    const size_t pat_max  = p16l_max_patch_bytes(q_elems);
    return p16l_align_up(kP16lHeaderBytes + curr_max + bmap_max + pat_max, kP16lRegionAlign);
}

// Reserve up to 5 x 1024 through M=4608. Every valid quarter is a multiple
// of 256 elements, including when a smaller ring chunk limits the workspace.
inline size_t workspace_q_elems(size_t slot_cap) noexcept {
    size_t cap = static_cast<size_t>(prefill_p16b::kDirectMrSmallMaxM / 4) * 1024u;
    while (cap && p16l_max_slice_bytes(cap) > slot_cap) cap -= 256u;
    return cap;
}

// ============================================================================
// Piggyback Band Schedule Helpers
// ============================================================================

DS41_P16L_HD bool p16l_band_is_fp32(int band, int num_bands) noexcept {
    return band >= (num_bands - 2);
}

DS41_P16L_HD bool p16l_band_carries_bmap(int band, int num_bands) noexcept {
    return (band >= 1) && (band <= (num_bands - 2));
}

DS41_P16L_HD bool p16l_band_carries_patch(int band, int num_bands) noexcept {
    return (band >= 2) && (band <= (num_bands - 1));
}

DS41_P16L_HD size_t p16l_band_curr_bytes(int band, int num_bands, size_t q_elems) noexcept {
    return p16l_band_is_fp32(band, num_bands)
        ? p16l_fp32_payload_bytes(q_elems)
        : p16l_r1_payload_bytes(q_elems);
}

// ============================================================================
// Direct-MR CDFP-16 Piggyback Planner
// ============================================================================

struct W2DirectMrCdfp16Plan {
    bool   valid               = false;
    int    num_bands           = 0;  // B >= 3 (e.g., 20 @ 16K, 10 @ 8K, 5 @ 4K)
    int    cdfp16_bands        = 0;  // B - 2
    int    fp32_tail_bands     = 0;  // 2
    int    tiles_per_band      = 0;  // N_TILE = 256 tiles per band
    int    band_cols           = 0;  // tiles_per_band * 256
    int    sub_nt              = 0;  // L2-hot accumulator sub-band tiles
    int    q_rows              = 0;  // rows per rank quarter
    size_t q_elems             = 0;  // q_rows * band_cols (always a multiple of 256!)
    size_t r1_codes_bytes      = 0;  // align128(q_elems * 2)
    size_t r1_payload_bytes    = 0;  // r1_codes_bytes + align128(q_elems / 32)
    size_t fp32_payload_bytes  = 0;  // align128(q_elems * 4)
    size_t bmap_bytes          = 0;  // align128(bitmap_bytes(q_elems))
    size_t max_slice_bytes     = 0;  // Worst-case slice stride per peer <= max_q_bytes
    int    split_m_a           = 0;
    int    split_ma_sp         = 0;
    int    split_mb_sp         = 0;
    int    pad_zero_start_row  = 0;
    int    pad_zero_rows       = 0;
    size_t pad_zero_start_elem = 0;
    size_t pad_zero_count      = 0;
};

DS41_P16L_HD W2DirectMrCdfp16Plan plan_w2_direct_mr_cdfp16(
    int M,
    int H,
    size_t max_q_bytes,
    size_t ws_cap_q_elems,
    int split_ma = 0,
    int split_mb = 0,
    int preferred_bands = 0
) noexcept {
    W2DirectMrCdfp16Plan p{};
    if (M < 12 || H <= 0 || (H % 256) != 0 || max_q_bytes < 4096u || ws_cap_q_elems < 256u) {
        return p;
    }
    const int n_tiles256 = H / 256;
    if (n_tiles256 < 3) return p;

    int q_rows = 0;
    int pad_rows = 0;
    int pad_start_row = 0;
    int ma_sp = 0;
    int mb_sp = 0;

    if (split_ma > 0 || split_mb > 0) {
        if (split_ma <= 0 || split_mb <= 0 || (split_ma + split_mb) != M ||
            (split_ma % 4) != 0) {
            return p;
        }
        ma_sp = split_ma / 4;
        mb_sp = (split_mb + 3) / 4;
        if (3 * mb_sp > split_mb) return p;
        q_rows = ma_sp + mb_sp;
        const int mb_pad = mb_sp * 4;
        pad_rows = mb_pad - split_mb;
        pad_start_row = q_rows - pad_rows;
    } else {
        q_rows = (M + 3) / 4;
        if (3 * q_rows > M) return p;
        const int M_pad = q_rows * 4;
        pad_rows = M_pad - M;
        pad_start_row = q_rows - pad_rows;
    }

    const bool small = M <= prefill_p16b::kDirectMrSmallMaxM;
    const int base_sub_nt = small ? 4 : ((M <= 8192) ? 2 : 1);

    auto try_nb = [&](int nb) noexcept -> bool {
        if (nb < 3 || nb > ds41::prefill_p16b::kMaxDirectMrSpW2Bands || (n_tiles256 % nb) != 0) {
            return false;
        }
        const int tpb = n_tiles256 / nb;
        const int bcols = tpb * 256;
        const size_t q_el = static_cast<size_t>(q_rows) * static_cast<size_t>(bcols);
        if (q_el == 0u || (q_el % 256u) != 0u || q_el > ws_cap_q_elems) return false;
        const size_t max_sl = p16l_max_slice_bytes(q_el);
        if (max_sl > max_q_bytes) return false;

        int snt = (base_sub_nt < tpb) ? base_sub_nt : tpb;
        if (snt > ds41::prefill_p16b::kDirectMrMaxSubNt) snt = ds41::prefill_p16b::kDirectMrMaxSubNt;
        if (snt <= 0) snt = 1;

        p.valid               = true;
        p.num_bands           = nb;
        p.cdfp16_bands        = nb - 2;
        p.fp32_tail_bands     = 2;
        p.tiles_per_band      = tpb;
        p.band_cols           = bcols;
        p.sub_nt              = snt;
        p.q_rows              = q_rows;
        p.q_elems             = q_el;
        p.r1_codes_bytes      = p16l_r1_codes_bytes(q_el);
        p.r1_payload_bytes    = p16l_r1_payload_bytes(q_el);
        p.fp32_payload_bytes  = p16l_fp32_payload_bytes(q_el);
        p.bmap_bytes          = p16l_bmap_bytes(q_el);
        p.max_slice_bytes     = max_sl;
        p.split_m_a           = split_ma;
        p.split_ma_sp         = ma_sp;
        p.split_mb_sp         = mb_sp;
        p.pad_zero_start_row  = pad_start_row;
        p.pad_zero_rows       = pad_rows;
        p.pad_zero_start_elem = static_cast<size_t>(pad_start_row) * static_cast<size_t>(bcols);
        p.pad_zero_count      = static_cast<size_t>(pad_rows) * static_cast<size_t>(bcols);
        return true;
    };

    if (preferred_bands > 0 && try_nb(preferred_bands)) {
        return p;
    }
    // Match raw Direct-MR at 4K/8K when both the workspace and the worst-case
    // slice (FP32 tail + bitmap + dense repair) fit. Otherwise try narrower bands.
    if (small) {
        static constexpr int kCandsSmall[] = {5, 10, 20, 4};
        for (int nb : kCandsSmall) {
            if (try_nb(nb)) return p;
        }
    } else if (M <= 8192) {
        static constexpr int kCandsMed[] = {10, 20, 5, 4};
        for (int nb : kCandsMed) {
            if (try_nb(nb)) return p;
        }
    } else {
        static constexpr int kCandsLarge[] = {20, 10, 5, 4};
        for (int nb : kCandsLarge) {
            if (try_nb(nb)) return p;
        }
    }
    return p;
}

// ============================================================================
// Host Reference 4-Rank End-to-End Piggyback Protocol Simulator
//   Exercises the EXACT 128B wire framing, cyclic 3-plane sender & receiver
//   buffers, sparse/dense extra16 switching, odd-M padding, Split-AB strided
//   output, and 0-ULP certification + repair schedule across all 4 ranks!
// ============================================================================

struct P16lSimStats {
    size_t total_remote_elems   = 0;
    size_t total_fp32_tx_bytes  = 0;
    size_t total_p16l_tx_bytes  = 0;
    size_t last_band_fp32_bytes = 0;
    size_t last_band_p16l_bytes = 0;
    size_t total_cdfp16_elems   = 0; // Across all 4 ranks, bands 0..B-3
    size_t total_uncert_elems   = 0;
    size_t total_extra_entries  = 0;
    size_t dense_extra_slices   = 0;
    double wire_reduction_pct   = 0.0;
    double tail_reduction_pct   = 0.0;
    double cert_rate            = 0.0;
};

#if !defined(__CUDA_ARCH__)
inline bool simulate_p16l_piggyback_4rank_host(
    const float* const rank_inputs[4], // Each [M * H] row-major FP32
    int M,
    int H,
    const W2DirectMrCdfp16Plan& plan,
    uint16_t* const out_bf16_a[4],     // Each [q_rows * H] (or [split_ma_sp * H] in Split-AB)
    uint16_t* const out_bf16_b[4],     // nullptr unless Split-AB ([split_mb_sp * H])
    P16lSimStats* stats_out = nullptr
) {
    if (!plan.valid || M <= 0 || H <= 0) return false;
    const int B = plan.num_bands;
    const size_t q_el = plan.q_elems;
    const size_t nb32 = ds41::cdfp16::num_blocks(q_el);
    const size_t bm_w = ds41::cdfp16::bitmap_words(q_el);
    const size_t max_sl = plan.max_slice_bytes;

    struct RankState {
        std::vector<float>    local_q[ds41::prefill_p16b::kMaxDirectMrSpW2Bands];
        std::vector<uint16_t> res16[kP16lCyclicPlanes][3];
        std::vector<uint16_t> extra16[kP16lCyclicPlanes][3];
        std::vector<uint16_t> rx_c_stash[kP16lCyclicPlanes][3];
        std::vector<uint8_t>  rx_em_stash[kP16lCyclicPlanes][3];
        std::vector<uint32_t> self_bmap[kP16lCyclicPlanes];
        std::vector<uint8_t>  tx_slot[kP16lCyclicPlanes]; // [3 * max_sl]
        std::vector<uint8_t>  rx_slot[kP16lCyclicPlanes][3]; // [max_sl]
    };

    std::vector<RankState> rs(4);
    std::vector<uint32_t> peer_indices(patch_offsets(kPatchPeers, q_el).index);
    for (int r = 0; r < 4; ++r) {
        for (int b = 0; b < B; ++b) rs[r].local_q[b].assign(q_el, 0.0f);
        for (int p = 0; p < kP16lCyclicPlanes; ++p) {
            rs[r].self_bmap[p].assign(bm_w, 0u);
            rs[r].tx_slot[p].assign(3u * max_sl, 0u);
            for (int k = 0; k < 3; ++k) {
                rs[r].res16[p][k].assign(q_el, 0u);
                rs[r].extra16[p][k].assign(q_el, 0u);
                rs[r].rx_c_stash[p][k].assign(q_el, 0u);
                rs[r].rx_em_stash[p][k].assign(nb32, 0u);
                rs[r].rx_slot[p][k].assign(max_sl, 0u);
            }
        }
    }

    auto write_strided_bf16 = [&](int r, int band, size_t idx, uint16_t bf16) {
        const size_t row = idx / static_cast<size_t>(plan.band_cols);
        const size_t col = idx - row * static_cast<size_t>(plan.band_cols);
        const size_t gcol = static_cast<size_t>(band) * static_cast<size_t>(plan.band_cols) + col;
        if (plan.split_m_a > 0 && static_cast<int>(row) >= plan.split_ma_sp) {
            const size_t row_b = row - static_cast<size_t>(plan.split_ma_sp);
            out_bf16_b[r][row_b * static_cast<size_t>(H) + gcol] = bf16;
        } else {
            out_bf16_a[r][row * static_cast<size_t>(H) + gcol] = bf16;
        }
    };

    P16lSimStats st{};

    // Pre-initialize band 0 header on all 4 ranks (mirrors reserve_tx(0))
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            P16lPiggybackHeader hdr{};
            hdr.magic              = kP16lVarSliceMagic;
            hdr.total_bytes        = static_cast<uint32_t>(kP16lHeaderBytes + plan.r1_payload_bytes);
            hdr.flags              = kP16lFlagNone;
            hdr.band_idx           = 0u;
            hdr.magic2             = kP16lHeaderMagic2;
            hdr.q_elems            = static_cast<uint32_t>(q_el);
            hdr.curr_payload_bytes = static_cast<uint32_t>(plan.r1_payload_bytes);
            hdr.num_bands          = static_cast<uint32_t>(B);
            hdr.self_rank          = static_cast<uint32_t>(r);
            std::memcpy(rs[r].tx_slot[0].data() + static_cast<size_t>(k) * max_sl, &hdr, sizeof(hdr));
        }
    }

    for (int b = 0; b < B; ++b) {
        const int p_cur = b % kP16lCyclicPlanes;
        const bool is_fp32 = p16l_band_is_fp32(b, B);
        const size_t curr_bytes = p16l_band_curr_bytes(b, B, q_el);

        // 1. Producer W2 Slot-5 Direct-MR write for Band `b` on all 4 ranks
        for (int r = 0; r < 4; ++r) {
            // Reserve padding zeroing for Rank 3 when M % 4 != 0
            if (plan.pad_zero_count > 0u) {
                if (r == 3) {
                    std::fill(rs[r].local_q[b].begin() + static_cast<ptrdiff_t>(plan.pad_zero_start_elem),
                              rs[r].local_q[b].end(), 0.0f);
                } else {
                    const int pk3 = (r ^ 3) - 1;
                    uint8_t* dst = rs[r].tx_slot[p_cur].data() + static_cast<size_t>(pk3) * max_sl + kP16lHeaderBytes;
                    if (is_fp32) {
                        float* pf = reinterpret_cast<float*>(dst);
                        std::fill(pf + plan.pad_zero_start_elem, pf + q_el, 0.0f);
                    } else {
                        uint16_t* pc = reinterpret_cast<uint16_t*>(dst);
                        uint8_t*  pe = dst + plan.r1_codes_bytes;
                        std::fill(pc + plan.pad_zero_start_elem, pc + q_el, kP16lCodePosZero);
                        std::fill(pe + (plan.pad_zero_start_elem >> 5), pe + nb32, static_cast<uint8_t>(0u));
                        std::fill(rs[r].res16[p_cur][pk3].begin() + static_cast<ptrdiff_t>(plan.pad_zero_start_elem),
                                  rs[r].res16[p_cur][pk3].end(), static_cast<uint16_t>(0u));
                    }
                }
            }

            // Scatter tokens 0..M-1 in 256-col tiles (mirrors rt_prefill_moe_w2_p16b_kernel!)
            for (int tok = 0; tok < M; ++tok) {
                for (int col_in_band = 0; col_in_band < plan.band_cols; col_in_band += 256) {
                    const auto dest = ds41::prefill_p16b::w2_direct_mr_map_token(
                        tok, r, plan.q_rows, plan.band_cols, col_in_band,
                        plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                    const float* src = rank_inputs[r] + static_cast<size_t>(tok) * static_cast<size_t>(H) +
                                       static_cast<size_t>(b) * static_cast<size_t>(plan.band_cols) +
                                       static_cast<size_t>(col_in_band);
                    if (dest.peer_k < 0) {
                        std::memcpy(rs[r].local_q[b].data() + dest.elem_off, src, 256u * sizeof(float));
                    } else {
                        uint8_t* tx_p = rs[r].tx_slot[p_cur].data() +
                                        static_cast<size_t>(dest.peer_k) * max_sl + kP16lHeaderBytes;
                        if (is_fp32) {
                            std::memcpy(tx_p + dest.elem_off * sizeof(float), src, 256u * sizeof(float));
                        } else {
                            uint16_t* codes = reinterpret_cast<uint16_t*>(tx_p) + dest.elem_off;
                            uint8_t*  emaxs = tx_p + plan.r1_codes_bytes + (dest.elem_off >> 5);
                            uint16_t* r16   = rs[r].res16[p_cur][dest.peer_k].data() + dest.elem_off;
                            uint16_t* e16   = rs[r].extra16[p_cur][dest.peer_k].data() + dest.elem_off;
                            for (int blk = 0; blk < 8; ++blk) {
                                uint32_t emax = 0u;
                                for (int j = 0; j < 32; ++j) {
                                    const uint32_t u = ds41::cdfp16::f32_to_u32(src[blk * 32 + j]);
                                    const uint32_t ex = (u >> 23) & 0xFFu;
                                    if (ex >= 1u && ex <= 254u && ex > emax) emax = ex;
                                }
                                const uint8_t em8 = static_cast<uint8_t>(emax);
                                emaxs[blk] = em8;
                                for (int j = 0; j < 32; ++j) {
                                    const uint32_t raw = ds41::cdfp16::f32_to_u32(src[blk * 32 + j]);
                                    const uint16_t c16 = ds41::cdfp16::encode_elem(raw, em8);
                                    codes[blk * 32 + j] = c16;
                                    uint16_t rv = 0u, ev = 0u;
                                    if (ds41::cdfp16::encode_tagged_res16(raw, c16, rv, ev)) {
                                        e16[blk * 32 + j] = ev;
                                    }
                                    r16[blk * 32 + j] = rv;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Variable-length 1-hop exchange for Band `b` (`ALLTOALL_VAR_BYTES_1HOP`)
        for (int src_r = 0; src_r < 4; ++src_r) {
            for (int k = 0; k < 3; ++k) {
                const int dst_r = src_r ^ (k + 1);
                const int dst_k = (dst_r ^ src_r) - 1;
                const uint8_t* tx_ptr = rs[src_r].tx_slot[p_cur].data() + static_cast<size_t>(k) * max_sl;
                P16lPiggybackHeader hdr{};
                std::memcpy(&hdr, tx_ptr, sizeof(hdr));
                if (hdr.magic != kP16lVarSliceMagic || hdr.magic2 != kP16lHeaderMagic2 ||
                    hdr.total_bytes < kP16lHeaderBytes || hdr.total_bytes > max_sl ||
                    hdr.band_idx != static_cast<uint32_t>(b) || hdr.curr_payload_bytes != curr_bytes) {
                    return false;
                }
                std::memcpy(rs[dst_r].rx_slot[p_cur][dst_k].data(), tx_ptr, hdr.total_bytes);
                if (src_r == 0) {
                    st.total_remote_elems  += q_el;
                    st.total_fp32_tx_bytes += q_el * sizeof(float);
                    st.total_p16l_tx_bytes += hdr.total_bytes;
                    if (b == B - 1) {
                        st.last_band_fp32_bytes += q_el * sizeof(float);
                        st.last_band_p16l_bytes += hdr.total_bytes;
                    }
                }
            }
        }

        // 3. Receiver processing on all 4 ranks (overlapped with Band b+1 W2 in real GPU execution)
        const int p_nxt = (b + 1) % kP16lCyclicPlanes;
        for (int r = 0; r < 4; ++r) {
            // (a) Current band `b` certify-or-FP32 reduce
            if (!is_fp32) {
                const uint16_t* cp[3];
                const uint8_t*  ep[3];
                for (int k = 0; k < 3; ++k) {
                    const uint8_t* rx = rs[r].rx_slot[p_cur][k].data() + kP16lHeaderBytes;
                    cp[k] = reinterpret_cast<const uint16_t*>(rx);
                    ep[k] = rx + plan.r1_codes_bytes;
                }
                for (size_t blk = 0; blk < nb32; ++blk) {
                    const size_t base = blk * 32u;
                    const uint8_t em0 = ep[0][blk], em1 = ep[1][blk], em2 = ep[2][blk];
                    uint32_t mask = 0u;
                    for (size_t j = 0; j < 32u; ++j) {
                        const size_t idx = base + j;
                        uint16_t bf = 0u;
                        ++st.total_cdfp16_elems;
                        if (ds41::cdfp16::certify_elem_self_f32_3peer(
                                r, rs[r].local_q[b][idx],
                                cp[0][idx], em0, cp[1][idx], em1, cp[2][idx], em2, bf)) {
                            write_strided_bf16(r, b, idx, bf);
                        } else {
                            mask |= (1u << static_cast<uint32_t>(j));
                            ++st.total_uncert_elems;
                            for (int k = 0; k < 3; ++k) {
                                rs[r].rx_c_stash[p_cur][k][idx] = cp[k][idx];
                                rs[r].rx_em_stash[p_cur][k][blk] = ep[k][blk];
                            }
                        }
                    }
                    rs[r].self_bmap[p_cur][blk] = mask;
                }
                // Copy self_bmap(b) into tx_slot[p_nxt] bitmap region for all 3 peers
                if (b + 1 < B && p16l_band_carries_bmap(b + 1, B)) {
                    const size_t nxt_curr = p16l_band_curr_bytes(b + 1, B, q_el);
                    for (int k = 0; k < 3; ++k) {
                        uint8_t* dst_bm = rs[r].tx_slot[p_nxt].data() +
                                          static_cast<size_t>(k) * max_sl + kP16lHeaderBytes + nxt_curr;
                        std::memset(dst_bm, 0, plan.bmap_bytes);
                        std::memcpy(dst_bm, rs[r].self_bmap[p_cur].data(), bm_w * sizeof(uint32_t));
                    }
                }
            } else {
                // Exact FP32 tail band (b == B-2 or B-1)
                const float* rp[4];
                rp[r] = rs[r].local_q[b].data();
                for (int k = 0; k < 3; ++k) {
                    rp[r ^ (k + 1)] = reinterpret_cast<const float*>(
                        rs[r].rx_slot[p_cur][k].data() + kP16lHeaderBytes);
                }
                for (size_t idx = 0; idx < q_el; ++idx) {
                    const uint16_t bf = ds41::cdfp16::reduce4_exact_bf16_bits(
                        rp[0][idx], rp[1][idx], rp[2][idx], rp[3][idx]);
                    write_strided_bf16(r, b, idx, bf);
                }
            }

            // (b) Apply Band `b-2` exact tagged patches arriving in Exchange `b`
            if (p16l_band_carries_patch(b, B)) {
                const int b_old = b - 2;
                const int p_old = b_old % kP16lCyclicPlanes;
                std::vector<uint32_t> u_idx(q_el);
                const size_t n_u = ds41::cdfp16::bitmap_to_uncert_idx_host(
                    rs[r].self_bmap[p_old].data(), q_el, u_idx.data());

                std::vector<uint16_t> extra_tmp[3];
                const uint16_t* r16_ptr[3]{nullptr, nullptr, nullptr};
                const uint16_t* dense_e_ptr[3]{nullptr, nullptr, nullptr};
                for (int k = 0; k < 3; ++k) {
                    const uint8_t* rx = rs[r].rx_slot[p_cur][k].data();
                    P16lPiggybackHeader hdr{};
                    std::memcpy(&hdr, rx, sizeof(hdr));
                    if ((hdr.flags & kP16lFlagHasPatch) == 0u || hdr.patch_n_uncert != n_u) {
                        return false;
                    }
                    if (n_u > 0u) {
                        const uint8_t* pat = rx + hdr.patch_offset;
                        r16_ptr[k] = reinterpret_cast<const uint16_t*>(pat);
                        const uint8_t* ex_ptr = pat + p16l_patch_r16_bytes(n_u);
                        if ((hdr.flags & kP16lFlagDenseExtra) != 0u) {
                            dense_e_ptr[k] = reinterpret_cast<const uint16_t*>(ex_ptr);
                        } else if (hdr.patch_n_extra > 0u) {
                            extra_tmp[k].assign(n_u, 0u);
                            const auto* entries = reinterpret_cast<const P16lExtraEntry*>(ex_ptr);
                            for (uint32_t ei = 0; ei < hdr.patch_n_extra; ++ei) {
                                if (entries[ei].u_idx >= n_u) return false;
                                extra_tmp[k][entries[ei].u_idx] = entries[ei].lo16;
                            }
                            dense_e_ptr[k] = extra_tmp[k].data();
                        }
                    }
                }
                for (size_t u = 0; u < n_u; ++u) {
                    const uint32_t idx = u_idx[u];
                    float vals[4];
                    vals[r] = rs[r].local_q[b_old][idx];
                    for (int k = 0; k < 3; ++k) {
                        const uint16_t c16 = rs[r].rx_c_stash[p_old][k][idx];
                        const uint8_t  em8 = rs[r].rx_em_stash[p_old][k][idx >> 5];
                        const uint16_t rv  = r16_ptr[k][u];
                        const uint16_t ev  = ((rv & 0x8000u) != 0u && dense_e_ptr[k] != nullptr)
                                                 ? dense_e_ptr[k][u]
                                                 : 0u;
                        const uint32_t exact_u = ds41::cdfp16::reconstruct_exact_u32_tagged(c16, em8, rv, ev);
                        vals[r ^ (k + 1)] = ds41::cdfp16::u32_to_f32(exact_u);
                    }
                    const uint16_t bf = ds41::cdfp16::reduce4_exact_bf16_bits(
                        vals[0], vals[1], vals[2], vals[3]);
                    write_strided_bf16(r, b_old, idx, bf);
                }
            }

            // (c) Prepare Piggyback Header + Band `b-1` Patch for Exchange `b+1`
            if (b + 1 < B) {
                const int b_nxt = b + 1;
                const bool nxt_fp32  = p16l_band_is_fp32(b_nxt, B);
                const bool nxt_bmap  = p16l_band_carries_bmap(b_nxt, B);
                const bool nxt_patch = p16l_band_carries_patch(b_nxt, B);
                const size_t nxt_curr = p16l_band_curr_bytes(b_nxt, B, q_el);
                const size_t nxt_bmap_off = nxt_bmap ? (kP16lHeaderBytes + nxt_curr) : 0u;
                const size_t nxt_bmap_len = nxt_bmap ? plan.bmap_bytes : 0u;
                const size_t nxt_patch_off = kP16lHeaderBytes + nxt_curr + nxt_bmap_len;

                for (int k = 0; k < 3; ++k) {
                    uint8_t* tx_dst = rs[r].tx_slot[p_nxt].data() + static_cast<size_t>(k) * max_sl;
                    uint32_t p_n_uncert = 0u;
                    uint32_t p_n_extra  = 0u;
                    bool     p_dense    = false;
                    size_t   p_bytes    = 0u;

                    if (nxt_patch) {
                        const int b_prev = b - 1;
                        const int p_prev = b_prev % kP16lCyclicPlanes;
                        const uint8_t* rx = rs[r].rx_slot[p_cur][k].data();
                        P16lPiggybackHeader rx_hdr{};
                        std::memcpy(&rx_hdr, rx, sizeof(rx_hdr));
                        if ((rx_hdr.flags & kP16lFlagHasBmap) == 0u) return false;
                        const uint32_t* peer_bm = reinterpret_cast<const uint32_t*>(rx + rx_hdr.bmap_offset);

                        auto* peer_u = peer_indices.data() + patch_offsets(k, q_el).index;
                        const size_t n_u = ds41::cdfp16::bitmap_to_uncert_idx_host(peer_bm, q_el, peer_u);
                        p_n_uncert = static_cast<uint32_t>(n_u);
                        if (n_u > 0u) {
                            std::vector<P16lExtraEntry> sparse_ex;
                            uint16_t* dst_r16 = reinterpret_cast<uint16_t*>(tx_dst + nxt_patch_off);
                            for (size_t u = 0; u < n_u; ++u) {
                                const uint32_t idx = peer_u[u];
                                const uint16_t rv = rs[r].res16[p_prev][k][idx];
                                dst_r16[u] = rv;
                                if ((rv & 0x8000u) != 0u) {
                                    sparse_ex.push_back(P16lExtraEntry{
                                        static_cast<uint32_t>(u), rs[r].extra16[p_prev][k][idx], 0u});
                                }
                            }
                            p_n_extra = static_cast<uint32_t>(sparse_ex.size());
                            st.total_extra_entries += sparse_ex.size();
                            p_dense = p16l_use_dense_extra(n_u, sparse_ex.size());
                            uint8_t* dst_ex = tx_dst + nxt_patch_off + p16l_patch_r16_bytes(n_u);
                            if (p_dense) {
                                ++st.dense_extra_slices;
                                uint16_t* d_ex = reinterpret_cast<uint16_t*>(dst_ex);
                                for (size_t u = 0; u < n_u; ++u) {
                                    d_ex[u] = rs[r].extra16[p_prev][k][peer_u[u]];
                                }
                            } else if (!sparse_ex.empty()) {
                                std::memcpy(dst_ex, sparse_ex.data(), sparse_ex.size() * sizeof(P16lExtraEntry));
                            }
                            p_bytes = p16l_patch_bytes(n_u, sparse_ex.size());
                        }
                    }

                    P16lPiggybackHeader hdr{};
                    hdr.magic              = kP16lVarSliceMagic;
                    hdr.total_bytes        = static_cast<uint32_t>(nxt_patch_off + p_bytes);
                    hdr.flags              = (nxt_fp32 ? kP16lFlagCurrFp32 : 0u) |
                                             (nxt_bmap ? kP16lFlagHasBmap : 0u) |
                                             (nxt_patch ? kP16lFlagHasPatch : 0u) |
                                             (p_dense ? kP16lFlagDenseExtra : 0u);
                    hdr.band_idx           = static_cast<uint32_t>(b_nxt);
                    hdr.magic2             = kP16lHeaderMagic2;
                    hdr.q_elems            = static_cast<uint32_t>(q_el);
                    hdr.curr_payload_bytes = static_cast<uint32_t>(nxt_curr);
                    hdr.bmap_offset        = static_cast<uint32_t>(nxt_bmap_off);
                    hdr.bmap_bytes         = static_cast<uint32_t>(nxt_bmap_len);
                    hdr.patch_offset       = nxt_patch ? static_cast<uint32_t>(nxt_patch_off) : 0u;
                    hdr.patch_n_uncert     = p_n_uncert;
                    hdr.patch_n_extra      = p_n_extra;
                    hdr.patch_bytes        = static_cast<uint32_t>(p_bytes);
                    hdr.num_bands          = static_cast<uint32_t>(B);
                    hdr.self_rank          = static_cast<uint32_t>(r);
                    std::memcpy(tx_dst, &hdr, sizeof(hdr));
                }
            }
        }
    }

    if (st.total_fp32_tx_bytes > 0u) {
        st.wire_reduction_pct =
            100.0 * (1.0 - static_cast<double>(st.total_p16l_tx_bytes) /
                           static_cast<double>(st.total_fp32_tx_bytes));
    }
    if (st.last_band_fp32_bytes > 0u) {
        st.tail_reduction_pct =
            100.0 * (1.0 - static_cast<double>(st.last_band_p16l_bytes) /
                           static_cast<double>(st.last_band_fp32_bytes));
    }
    if (st.total_cdfp16_elems > 0u) {
        st.cert_rate = 1.0 - static_cast<double>(st.total_uncert_elems) /
                             static_cast<double>(st.total_cdfp16_elems);
    }
    if (stats_out) *stats_out = st;
    return true;
}
#endif // !defined(__CUDA_ARCH__)

} // namespace prefill_p16l
} // namespace ds41

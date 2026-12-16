#pragma once

// ============================================================================
// ds41_kv_nvme_l2.hpp — 100% Lossless (0-ULP) Persistent NVMe L2 Prefix
//                       KV-Cache for DeepSeek-V4.1-Flash-1214 (4x GB10 TP4)
//
// Design:
//   - Cryptographic SHA-256 lineage keying binding:
//       (magic_ver, pack_manifest_sha256[32], rank, world_size, page_tokens,
//        kv_layout_flags, namespace_id, prev_page_key[32], token_ids[page_tokens])
//     Zero possibility of stale, cross-model, cross-rank, or diverged reuse.
//   - Complete rank-local per-page payload:
//       1) Compressed MLA c_kv + k_pe  (canonical 128-tok CED: 320 * 288 B = 92,160 B)
//       2) CSA2 Indexer PackedIndexPage (canonical 128-tok CED: 5 * 4,352 B = 21,760 B)
//       3) Optional SWA-128 ring metadata / carry state
//     Stored in a single 4 KiB-aligned binary record protected by header CRC32C,
//     payload CRC32C, and payload SHA-256 (fail-closed on any bit flip or truncation).
//   - High-throughput NVMe I/O & crash-safe atomic persistence:
//       * Linux: optional O_DIRECT + 4 KiB-aligned staging buffers with automatic
//         fallback to buffered pread/pwrite on tmpfs or unsupported filesystems.
//       * macOS: clean portable POSIX pread/pwrite path.
//       * Atomic write-temp + optional fsync + rename for pages, segments, and index.bin.
//       * Batched multi-page write_prefix_pages / read_prefix_pages with optional
//         PackedSegment mode for single-syscall contiguous sequential streaming.
//   - Hard disk quota enforcement with deterministic LRU eviction, restart reload
//     via atomic index.bin (with full disk-scan fallback), mode 0700 private
//     directory verification (rejects symlinks & non-owned dirs), O_NOFOLLOW,
//     and path-traversal protection.
//   - 4-rank lockstep prefix-hit agreement: agree_lockstep_prefix_pages().
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#include <arm_neon.h>
#endif

namespace ds41::kv_l2 {

// ============================================================================
// Constants & Canonical DeepSeek-V4.1-Flash-1214 KV Layout Accounting
// ============================================================================

inline constexpr char     kKeyDomainMagic[8]      = {'D','S','4','1','K','V','K','1'};
inline constexpr char     kRecordMagic[8]         = {'D','S','4','1','K','V','L','2'};
inline constexpr char     kIndexMagic[8]          = {'D','S','4','1','K','V','I','2'};
inline constexpr uint32_t kFormatVersion          = 1u;
inline constexpr uint32_t kIndexVersion           = 1u;

inline constexpr size_t   kDiskAlignBytes         = 4096u; // 4 KiB O_DIRECT sector alignment
inline constexpr size_t   kSectionAlignBytes      = 64u;   // 64 B cache-line section alignment
inline constexpr uint64_t kDefaultMaxGiB          = 64ULL;
inline constexpr uint64_t kBytesPerGiB            = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxSingleRecordBytes   = 256ULL * 1024ULL * 1024ULL; // 256 MiB sanity cap
inline constexpr size_t   kMaxSingleIoChunkBytes  = 512ULL * 1024ULL * 1024ULL; // 512 MiB POSIX cap

// Exact canonical DeepSeek-V4.1-Flash-1214 CED 20+20 per-page byte sizes (128 tokens/page)
//   - 4 KV sources at layers {2, 8, 14, 20} with compression ratios {2, 2, 2, 1}
//   - 128 tokens => 64 + 64 + 64 + 128 = 320 entries = 5 physical 64-entry pages
//   - Compressed KV entry: 288 B (256 B FP4 E2M1 + 32 B FP8 E4M3 scales) => 92,160 B
//   - PackedIndexPage:     68 B/key * 64 keys = 4,352 B/page * 5 pages   => 21,760 B
//   - Total compact payload: 113,920 B (890 B/tok/rank)
inline constexpr uint32_t kDefaultPageTokens      = static_cast<uint32_t>(ds41::kSwaWindow); // 128
inline constexpr uint32_t kRuntimeKvPageTokens    = 64u;
inline constexpr uint32_t kPackedIndexPageBytes   = 4352u; // Exact sizeof(ds41::longctx::PackedIndexPage)
inline constexpr uint64_t kCanonicalMlaKvBytes    = 320ULL * static_cast<uint64_t>(ds41::kKvEntryBytes);  // 92,160 B
inline constexpr uint64_t kCanonicalIndexerBytes  = 320ULL * static_cast<uint64_t>(ds41::kIndexKeyBytes); // 21,760 B
inline constexpr uint64_t kCanonicalPayloadBytes  = kCanonicalMlaKvBytes + kCanonicalIndexerBytes;        // 113,920 B

enum KvLayoutFlags : uint32_t {
    KV_LAYOUT_NONE           = 0u,
    KV_LAYOUT_CED_FP4_288B   = 1u << 0, // Compressed MLA c_kv + k_pe (288 B/entry FP4+FP8)
    KV_LAYOUT_CED_BF16_1024B = 1u << 1, // Uncompressed BF16 fallback (1024 B/entry)
    KV_LAYOUT_CSA2_PACKED_68 = 1u << 2, // CSA2 PackedIndexPage SoA (68 B/key, 4,352 B/64 keys)
    KV_LAYOUT_CSA2_BF16_256  = 1u << 3, // CSA2 BF16 idx_k fallback (256 B/key)
    KV_LAYOUT_SWA_RING_META  = 1u << 4, // Includes SWA-128 ring metadata / carry state
    KV_LAYOUT_CANONICAL_128  = 1u << 5, // Canonical 128-token SWA boundary (320 CED entries)
    KV_LAYOUT_FULL_40L_COMP  = 1u << 6, // Extended 40-layer compact KV layout (~9 KB/tok/rank)
};

inline constexpr uint32_t kDefaultKvLayoutFlags =
    KV_LAYOUT_CED_FP4_288B | KV_LAYOUT_CSA2_PACKED_68 | KV_LAYOUT_CANONICAL_128;

using PageKey = std::array<uint8_t, 32>;
inline constexpr PageKey kRootPageKey{};

struct PageKeyHash {
    size_t operator()(const PageKey& k) const noexcept {
        uint64_t a = 0, b = 0, c = 0, d = 0;
        std::memcpy(&a, k.data() + 0, 8);
        std::memcpy(&b, k.data() + 8, 8);
        std::memcpy(&c, k.data() + 16, 8);
        std::memcpy(&d, k.data() + 24, 8);
        uint64_t h = a ^ (b * 0x9E3779B97F4A7C15ULL) ^ (c * 0xBF58476D1CE4E5B9ULL) ^ d;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

struct KeyContext {
    std::array<uint8_t, 32> pack_manifest_sha256{};
    uint32_t rank            = 0u;
    uint32_t world_size      = static_cast<uint32_t>(ds41::kWorldSize); // 4
    uint32_t page_tokens     = kDefaultPageTokens;                      // 128
    uint32_t kv_layout_flags = kDefaultKvLayoutFlags;
    uint64_t namespace_id    = 0ULL; // 0 = stock lossless; non-zero = isolated namespace (e.g. GLP)
};

// ============================================================================
// Self-Contained Castagnoli CRC32C & FIPS 180-4 SHA-256 (Zero External Deps)
// ============================================================================

namespace detail {

inline void put_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_le64(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline bool round_up_u64_checked(uint64_t value, uint64_t align, uint64_t& out) noexcept {
    if (align == 0ULL) {
        out = value;
        return true;
    }
    const uint64_t rem = value % align;
    if (rem == 0ULL) {
        out = value;
        return true;
    }
    const uint64_t pad = align - rem;
    if (value > std::numeric_limits<uint64_t>::max() - pad) {
        return false;
    }
    out = value + pad;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

// Slice-by-4 Castagnoli CRC32C (polynomial 0x82F63B78 reflected)
struct Crc32cTables {
    uint32_t t[4][256]{};
    Crc32cTables() noexcept {
        constexpr uint32_t kPoly = 0x82F63B78u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? ((c >> 1) ^ kPoly) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0u; i < 256u; ++i) {
            t[1][i] = (t[0][i] >> 8) ^ t[0][t[0][i] & 0xFFu];
            t[2][i] = (t[1][i] >> 8) ^ t[0][t[1][i] & 0xFFu];
            t[3][i] = (t[2][i] >> 8) ^ t[0][t[2][i] & 0xFFu];
        }
    }
};

inline const Crc32cTables& crc32c_tables() noexcept {
    static const Crc32cTables kTables{};
    return kTables;
}

inline uint32_t crc32c_sw_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    const auto& tbl = crc32c_tables().t;
    uint32_t c = ~crc;
    size_t i = 0u;
    while (i + 4u <= len) {
        uint32_t w = 0u;
        std::memcpy(&w, data + i, 4u);
        c ^= w;
        c = tbl[3][c & 0xFFu] ^
            tbl[2][(c >> 8) & 0xFFu] ^
            tbl[1][(c >> 16) & 0xFFu] ^
            tbl[0][(c >> 24) & 0xFFu];
        i += 4u;
    }
    while (i < len) {
        c = tbl[0][(c ^ data[i]) & 0xFFu] ^ (c >> 8);
        ++i;
    }
    return ~c;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
inline uint32_t crc32c_hw_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = ~crc;
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t v = 0ULL;
        std::memcpy(&v, data + i, 8u);
        c = __crc32cd(c, v);
        i += 8u;
    }
    if (i + 4u <= len) {
        uint32_t v = 0u;
        std::memcpy(&v, data + i, 4u);
        c = __crc32cw(c, v);
        i += 4u;
    }
    if (i + 2u <= len) {
        uint16_t v = 0u;
        std::memcpy(&v, data + i, 2u);
        c = __crc32ch(c, v);
        i += 2u;
    }
    if (i < len) {
        c = __crc32cb(c, data[i]);
    }
    return ~c;
}
#endif

} // namespace detail

inline uint32_t crc32c_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    return detail::crc32c_hw_update(crc, data, len);
#else
    return detail::crc32c_sw_update(crc, data, len);
#endif
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0u, static_cast<const uint8_t*>(data), len);
}

// Self-contained FIPS 180-4 SHA-256 (with ARMv8 crypto acceleration when available)
class Sha256 {
public:
    static constexpr uint32_t kRoundConst[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static void compress_scalar(uint32_t state[8], const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = detail::rotr32(w[i - 15], 7) ^ detail::rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = detail::rotr32(w[i - 2], 17) ^ detail::rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = detail::rotr32(e, 6) ^ detail::rotr32(e, 11) ^ detail::rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kRoundConst[i] + w[i];
            const uint32_t S0 = detail::rotr32(a, 2) ^ detail::rotr32(a, 13) ^ detail::rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    static void compress_arm64(uint32_t state[8], const uint8_t block[64]) noexcept {
        uint32x4_t abcd = vld1q_u32(state);
        uint32x4_t efgh = vld1q_u32(state + 4);
        const uint32x4_t abcd_saved = abcd;
        const uint32x4_t efgh_saved = efgh;

        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48)));

        auto step4 = [&](uint32x4_t msg, int round) noexcept {
            const uint32x4_t tmp = vaddq_u32(msg, vld1q_u32(kRoundConst + round));
            const uint32x4_t prev_abcd = abcd;
            abcd = vsha256hq_u32(abcd, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, prev_abcd, tmp);
        };

        auto sched = [](uint32x4_t& a, uint32x4_t b, uint32x4_t c, uint32x4_t d) noexcept {
            a = vsha256su0q_u32(a, b);
            a = vsha256su1q_u32(a, c, d);
        };

        step4(m0,  0); sched(m0, m1, m2, m3);
        step4(m1,  4); sched(m1, m2, m3, m0);
        step4(m2,  8); sched(m2, m3, m0, m1);
        step4(m3, 12); sched(m3, m0, m1, m2);

        step4(m0, 16); sched(m0, m1, m2, m3);
        step4(m1, 20); sched(m1, m2, m3, m0);
        step4(m2, 24); sched(m2, m3, m0, m1);
        step4(m3, 28); sched(m3, m0, m1, m2);

        step4(m0, 32); sched(m0, m1, m2, m3);
        step4(m1, 36); sched(m1, m2, m3, m0);
        step4(m2, 40); sched(m2, m3, m0, m1);
        step4(m3, 44); sched(m3, m0, m1, m2);

        step4(m0, 48);
        step4(m1, 52);
        step4(m2, 56);
        step4(m3, 60);

        abcd = vaddq_u32(abcd, abcd_saved);
        efgh = vaddq_u32(efgh, efgh_saved);
        vst1q_u32(state, abcd);
        vst1q_u32(state + 4, efgh);
    }
#endif

    static void compress(uint32_t state[8], const uint8_t block[64]) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
        compress_arm64(state, block);
#else
        compress_scalar(state, block);
#endif
    }

    void update(const void* data_ptr, size_t len) noexcept {
        if (!data_ptr || len == 0u) return;
        const auto* data = static_cast<const uint8_t*>(data_ptr);
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0u;
        if (buf_len_ > 0u) {
            const size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64u) {
                compress(h_, buf_);
                buf_len_ = 0u;
            }
        }
        while (i + 64u <= len) {
            compress(h_, data + i);
            i += 64u;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    void update_le32(uint32_t v) noexcept {
        uint8_t b[4];
        detail::put_le32(b, v);
        update(b, sizeof(b));
    }

    void update_le64(uint64_t v) noexcept {
        uint8_t b[8];
        detail::put_le64(b, v);
        update(b, sizeof(b));
    }

    std::array<uint8_t, 32> finish() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(h_, buf_);
            buf_len_ = 0u;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - i * 8)) & 0xFFu);
        }
        compress(h_, buf_);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    uint32_t h_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t  buf_[64]{};
    size_t   buf_len_    = 0u;
    uint64_t total_bits_ = 0ULL;
};

inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
    Sha256 ctx;
    ctx.update(data, len);
    return ctx.finish();
}

inline std::string page_key_to_hex(const PageKey& key) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(key[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = kHex[key[i] & 0x0Fu];
    }
    return out;
}

// ============================================================================
// Exact Cryptographic Lineage Keying (0-ULP Fail-Closed)
//
// Page key = SHA-256(
//   kKeyDomainMagic[8], kFormatVersion, pack_manifest_sha256[32],
//   rank, world_size, page_tokens, kv_layout_flags, namespace_id,
//   prev_page_key[32], token_ids[page_tokens]
// )
// ============================================================================

inline PageKey compute_page_key(const KeyContext& ctx,
                                const PageKey& prev_page_key,
                                const int32_t* token_ids) noexcept {
    Sha256 sha;
    sha.update(kKeyDomainMagic, sizeof(kKeyDomainMagic));
    sha.update_le32(kFormatVersion);
    sha.update(ctx.pack_manifest_sha256.data(), ctx.pack_manifest_sha256.size());
    sha.update_le32(ctx.rank);
    sha.update_le32(ctx.world_size);
    sha.update_le32(ctx.page_tokens);
    sha.update_le32(ctx.kv_layout_flags);
    sha.update_le64(ctx.namespace_id);
    sha.update(prev_page_key.data(), prev_page_key.size());
    if (token_ids != nullptr && ctx.page_tokens > 0u) {
        // Canonical little-endian encoding of int32_t token IDs
        uint8_t chunk[256];
        uint32_t pos = 0u;
        while (pos < ctx.page_tokens) {
            const uint32_t n = std::min<uint32_t>(64u, ctx.page_tokens - pos);
            for (uint32_t i = 0u; i < n; ++i) {
                detail::put_le32(chunk + i * 4u, static_cast<uint32_t>(token_ids[pos + i]));
            }
            sha.update(chunk, static_cast<size_t>(n) * 4u);
            pos += n;
        }
    }
    return sha.finish();
}

inline std::vector<PageKey> compute_prefix_keys(const KeyContext& ctx,
                                                const int32_t* tokens,
                                                size_t num_tokens) {
    std::vector<PageKey> keys;
    if (!tokens || ctx.page_tokens == 0u || num_tokens < ctx.page_tokens) {
        return keys;
    }
    const size_t n_pages = num_tokens / static_cast<size_t>(ctx.page_tokens);
    keys.reserve(n_pages);
    PageKey prev = kRootPageKey;
    for (size_t p = 0u; p < n_pages; ++p) {
        const PageKey k = compute_page_key(ctx, prev, tokens + p * static_cast<size_t>(ctx.page_tokens));
        keys.push_back(k);
        prev = k;
    }
    return keys;
}

inline uint64_t compute_layout_hash(uint32_t page_tokens,
                                    uint32_t kv_layout_flags,
                                    uint64_t mla_kv_offset,
                                    uint64_t mla_kv_bytes,
                                    uint64_t indexer_offset,
                                    uint64_t indexer_bytes,
                                    uint64_t swa_meta_offset,
                                    uint64_t swa_meta_bytes,
                                    uint64_t record_total_bytes) noexcept {
    uint8_t buf[64];
    detail::put_le32(buf + 0,  page_tokens);
    detail::put_le32(buf + 4,  kv_layout_flags);
    detail::put_le64(buf + 8,  mla_kv_offset);
    detail::put_le64(buf + 16, mla_kv_bytes);
    detail::put_le64(buf + 24, indexer_offset);
    detail::put_le64(buf + 32, indexer_bytes);
    detail::put_le64(buf + 40, swa_meta_offset);
    detail::put_le64(buf + 48, swa_meta_bytes);
    detail::put_le64(buf + 56, record_total_bytes);

    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < sizeof(buf); ++i) {
        h ^= static_cast<uint64_t>(buf[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// On-Disk Binary Record & Index Manifest Formats (4 KiB Aligned, Fail-Closed)
// ============================================================================

#pragma pack(push, 1)
struct PageRecordHeader {
    char     magic[8];                  //   0..  8: "DS41KVL2"
    uint32_t version;                   //   8.. 12: kFormatVersion (1)
    uint32_t header_bytes;              //  12.. 16: 256
    uint32_t page_tokens;               //  16.. 20
    uint32_t rank;                      //  20.. 24
    uint32_t world_size;                //  24.. 28
    uint32_t kv_layout_flags;           //  28.. 32
    uint64_t namespace_id;              //  32.. 40
    uint8_t  pack_manifest_sha256[32];  //  40.. 72
    uint8_t  page_key[32];              //  72..104
    uint8_t  prev_page_key[32];         // 104..136
    uint64_t mla_kv_offset;             // 136..144 (64 B aligned)
    uint64_t mla_kv_bytes;              // 144..152
    uint64_t indexer_offset;            // 152..160 (64 B aligned)
    uint64_t indexer_bytes;             // 160..168
    uint64_t swa_meta_offset;           // 168..176 (64 B aligned)
    uint64_t swa_meta_bytes;            // 176..184
    uint64_t record_total_bytes;        // 184..192 (4 KiB aligned)
    uint64_t layout_hash;               // 192..200
    uint8_t  payload_sha256[32];        // 200..232
    uint32_t payload_crc32c;            // 232..236
    uint8_t  reserved[16];              // 236..252 (must be 0)
    uint32_t header_crc32c;             // 252..256 (CRC32C over bytes [0..252))
};

struct IndexFileHeader {
    char     magic[8];          //  0.. 8: "DS41KVI2"
    uint32_t version;           //  8..12: kIndexVersion (1)
    uint32_t entry_bytes;       // 12..16: sizeof(IndexEntryDisk)
    uint64_t entry_count;       // 16..24
    uint64_t next_segment_id;   // 24..32
    uint64_t next_lru_seq;      // 32..40
    uint64_t total_disk_bytes;  // 40..48
    uint32_t entries_crc32c;    // 48..52
    uint32_t header_crc32c;     // 52..56 (CRC32C over bytes [0..52))
};

struct IndexEntryDisk {
    uint8_t  page_key[32];      //   0.. 32
    uint8_t  prev_page_key[32]; //  32.. 64
    uint64_t segment_id;        //  64.. 72 (0 = per-page .kvp; >0 = segments/seg_<hex>.kvs)
    uint64_t file_offset;       //  72.. 80 (4 KiB aligned)
    uint64_t record_bytes;      //  80.. 88 (4 KiB aligned)
    uint64_t lru_seq;           //  88.. 96 (monotonic; higher = more recent)
    uint32_t mla_kv_bytes;      //  96..100
    uint32_t indexer_bytes;     // 100..104
    uint32_t swa_meta_bytes;    // 104..108
    uint32_t reserved;          // 108..112
};
#pragma pack(pop)

static_assert(sizeof(PageRecordHeader) == 256, "PageRecordHeader must be 256 bytes");
static_assert(std::is_trivially_copyable_v<PageRecordHeader>, "PageRecordHeader must be trivially copyable");
static_assert(offsetof(PageRecordHeader, header_crc32c) == 252, "header_crc32c must be at offset 252");
static_assert(sizeof(IndexFileHeader) == 56, "IndexFileHeader must be 56 bytes");
static_assert(offsetof(IndexFileHeader, header_crc32c) == 52, "IndexFileHeader::header_crc32c offset mismatch");
static_assert(sizeof(IndexEntryDisk) == 112, "IndexEntryDisk must be 112 bytes");
static_assert(std::is_trivially_copyable_v<IndexEntryDisk>, "IndexEntryDisk must be trivially copyable");

// ============================================================================
// Public Data Structures, Configuration & 4-Rank Lockstep Agreement
// ============================================================================

struct PagePayloadView {
    const uint8_t* mla_kv_data    = nullptr;
    size_t         mla_kv_bytes   = 0u;
    const uint8_t* indexer_data   = nullptr;
    size_t         indexer_bytes  = 0u;
    const uint8_t* swa_meta_data  = nullptr;
    size_t         swa_meta_bytes = 0u;

    size_t total_logical_bytes() const noexcept {
        return mla_kv_bytes + indexer_bytes + swa_meta_bytes;
    }
};

struct PagePayload {
    std::vector<uint8_t> mla_kv;   // Compressed MLA c_kv + k_pe
    std::vector<uint8_t> indexer;  // CSA2 Indexer k_idx / PackedIndexPage
    std::vector<uint8_t> swa_meta; // Optional SWA-128 ring metadata / carry

    PagePayloadView view() const noexcept {
        return PagePayloadView{
            mla_kv.empty() ? nullptr : mla_kv.data(), mla_kv.size(),
            indexer.empty() ? nullptr : indexer.data(), indexer.size(),
            swa_meta.empty() ? nullptr : swa_meta.data(), swa_meta.size()
        };
    }

    size_t total_logical_bytes() const noexcept {
        return mla_kv.size() + indexer.size() + swa_meta.size();
    }

    bool operator==(const PagePayload& o) const noexcept {
        return mla_kv == o.mla_kv && indexer == o.indexer && swa_meta == o.swa_meta;
    }
    bool operator!=(const PagePayload& o) const noexcept { return !(*this == o); }
};

enum class StorageMode : uint8_t {
    PerPage       = 0, // One atomic 4 KiB-aligned .kvp file per page (instant per-page LRU unlink)
    PackedSegment = 1, // Batched prefix writes pack contiguous pages into 1 atomic .kvs segment file
};

enum class ReadStatus : uint8_t {
    Ok = 0,
    Miss,
    CorruptHeader,
    CorruptPayload,
    KeyMismatch,
    ContextMismatch,
    Truncated,
    IoError,
    NotOpen,
};

inline const char* read_status_name(ReadStatus s) noexcept {
    switch (s) {
        case ReadStatus::Ok:              return "Ok";
        case ReadStatus::Miss:            return "Miss";
        case ReadStatus::CorruptHeader:   return "CorruptHeader";
        case ReadStatus::CorruptPayload:  return "CorruptPayload";
        case ReadStatus::KeyMismatch:     return "KeyMismatch";
        case ReadStatus::ContextMismatch: return "ContextMismatch";
        case ReadStatus::Truncated:       return "Truncated";
        case ReadStatus::IoError:         return "IoError";
        case ReadStatus::NotOpen:         return "NotOpen";
    }
    return "Unknown";
}

struct Config {
    std::string dir;
    uint64_t    max_bytes             = kDefaultMaxGiB * kBytesPerGiB; // 64 GiB default
    bool        enable                = false;                         // DS41_KV_L2_ENABLE (default 0)
    bool        use_o_direct          = true;                          // DS41_KV_L2_ODIRECT (default 1)
    bool        fsync_on_write        = false;                         // Optional fsync before atomic rename
    bool        verify_sha256_on_read = true;                          // Verify payload SHA-256 + CRC32C
    bool        create_if_missing     = true;
    bool        auto_flush_index      = true;
    StorageMode storage_mode          = StorageMode::PerPage;

    static bool parse_env_bool(const char* val, bool default_val) noexcept {
        if (!val || val[0] == '\0') return default_val;
        std::string s(val);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "1" || s == "true" || s == "yes" || s == "on")  return true;
        if (s == "0" || s == "false" || s == "no" || s == "off") return false;
        return default_val;
    }

    static Config from_env() {
        Config cfg;
        if (const char* v = std::getenv("DS41_KV_L2_DIR")) {
            cfg.dir = v;
        }
        if (const char* v = std::getenv("DS41_KV_L2_ENABLE")) {
            cfg.enable = parse_env_bool(v, false);
        }
        if (const char* v = std::getenv("DS41_KV_L2_ODIRECT")) {
            cfg.use_o_direct = parse_env_bool(v, true);
        }
        if (const char* v = std::getenv("DS41_KV_L2_MAX_GIB")) {
            char* end = nullptr;
            errno = 0;
            const double gib = std::strtod(v, &end);
            if (errno == 0 && end != v && gib > 0.0) {
                const double bytes = gib * static_cast<double>(kBytesPerGiB);
                if (bytes >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
                    cfg.max_bytes = std::numeric_limits<uint64_t>::max();
                } else {
                    cfg.max_bytes = static_cast<uint64_t>(bytes);
                }
            }
        }
        return cfg;
    }
};

struct Stats {
    uint64_t hit_pages          = 0ULL;
    uint64_t miss_pages         = 0ULL;
    uint64_t corrupt_pages      = 0ULL;
    uint64_t rejected_pages     = 0ULL;
    uint64_t written_pages      = 0ULL;
    uint64_t skipped_existing   = 0ULL;
    uint64_t evictions          = 0ULL;
    uint64_t bytes_read         = 0ULL; // Logical payload bytes verified & returned
    uint64_t bytes_written      = 0ULL; // Logical payload bytes persisted
    uint64_t disk_bytes_read    = 0ULL; // Actual 4 KiB-aligned bytes read from storage
    uint64_t disk_bytes_written = 0ULL; // Actual 4 KiB-aligned bytes written to storage
    uint64_t read_elapsed_ns    = 0ULL;
    uint64_t write_elapsed_ns   = 0ULL;
    uint64_t cached_pages       = 0ULL;
    uint64_t used_disk_bytes    = 0ULL;
    uint64_t max_disk_bytes     = 0ULL;
    uint64_t io_errors          = 0ULL;
    uint64_t o_direct_fallbacks = 0ULL;
    bool     o_direct_enabled   = false;

    double read_mb_per_s() const noexcept {
        if (read_elapsed_ns == 0ULL || disk_bytes_read == 0ULL) return 0.0;
        const double sec = static_cast<double>(read_elapsed_ns) * 1e-9;
        return (static_cast<double>(disk_bytes_read) / (1024.0 * 1024.0)) / sec;
    }

    double write_mb_per_s() const noexcept {
        if (write_elapsed_ns == 0ULL || disk_bytes_written == 0ULL) return 0.0;
        const double sec = static_cast<double>(write_elapsed_ns) * 1e-9;
        return (static_cast<double>(disk_bytes_written) / (1024.0 * 1024.0)) / sec;
    }

    double hit_rate() const noexcept {
        const uint64_t total = hit_pages + miss_pages;
        return (total == 0ULL) ? 0.0 : (static_cast<double>(hit_pages) / static_cast<double>(total));
    }
};

struct PrefixReadResult {
    uint32_t                 hit_pages   = 0u;
    uint32_t                 total_pages = 0u;
    ReadStatus               stop_status = ReadStatus::Ok;
    std::vector<PageKey>     page_keys;
    std::vector<PagePayload> pages;
};

struct PrefixWriteResult {
    uint32_t             written_pages    = 0u;
    uint32_t             skipped_existing = 0u;
    uint32_t             total_pages      = 0u;
    bool                 ok               = false;
    std::vector<PageKey> page_keys;
};

// ============================================================================
// 4-Rank Lockstep Prefix-Hit Agreement (0-ULP Cross-Rank Parity Guarantee)
//
// Returns min_r(rank_hit_pages[r]) across r in [0, world_size) so all TP4 ranks
// ALWAYS restore the exact same prefix length even if one rank evicted a page
// earlier or rejected a corrupt file. Fails closed to 0 on invalid inputs.
// ============================================================================

inline uint32_t agree_lockstep_prefix_pages(const uint32_t rank_hit_pages[4],
                                            int world_size = ds41::kWorldSize) noexcept {
    if (rank_hit_pages == nullptr || world_size <= 0) {
        return 0u;
    }
    uint32_t agreed = rank_hit_pages[0];
    for (int r = 1; r < world_size; ++r) {
        if (rank_hit_pages[r] < agreed) {
            agreed = rank_hit_pages[r];
        }
    }
    return agreed;
}

struct LockstepAgreementDetail {
    uint32_t agreed_pages       = 0u;
    uint32_t max_rank_pages     = 0u;
    int      limiting_rank      = -1;
    bool     had_asymmetry      = false;
};

inline LockstepAgreementDetail agree_lockstep_prefix_detailed(const uint32_t rank_hit_pages[4],
                                                              int world_size = ds41::kWorldSize) noexcept {
    LockstepAgreementDetail d;
    if (rank_hit_pages == nullptr || world_size <= 0) {
        return d;
    }
    d.agreed_pages   = rank_hit_pages[0];
    d.max_rank_pages = rank_hit_pages[0];
    d.limiting_rank  = 0;
    for (int r = 1; r < world_size; ++r) {
        if (rank_hit_pages[r] < d.agreed_pages) {
            d.agreed_pages  = rank_hit_pages[r];
            d.limiting_rank = r;
        }
        if (rank_hit_pages[r] > d.max_rank_pages) {
            d.max_rank_pages = rank_hit_pages[r];
        }
    }
    d.had_asymmetry = (d.max_rank_pages != d.agreed_pages);
    return d;
}

// ============================================================================
// Internal POSIX, Alignment & Security Primitives
// ============================================================================

namespace detail {

class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    bool ensure(size_t bytes, size_t align = kDiskAlignBytes) noexcept {
        if (bytes == 0u) return true;
        uint64_t rounded_u64 = 0ULL;
        if (!round_up_u64_checked(static_cast<uint64_t>(bytes), static_cast<uint64_t>(align), rounded_u64)) {
            return false;
        }
        if (rounded_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        const size_t rounded = static_cast<size_t>(rounded_u64);
        if (ptr_ != nullptr && cap_ >= rounded && align_ >= align) {
            return true;
        }
        void* mem = nullptr;
        const size_t actual_align = std::max(align, sizeof(void*));
        if (::posix_memalign(&mem, actual_align, rounded) != 0 || mem == nullptr) {
            return false;
        }
        release();
        ptr_   = static_cast<uint8_t*>(mem);
        cap_   = rounded;
        align_ = actual_align;
        return true;
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }

    void release() noexcept {
        if (ptr_ != nullptr) {
            std::free(ptr_);
            ptr_   = nullptr;
            cap_   = 0u;
            align_ = 0u;
        }
    }

private:
    uint8_t* ptr_   = nullptr;
    size_t   cap_   = 0u;
    size_t   align_ = 0u;
};

inline bool has_path_traversal(const std::string& p) noexcept {
    if (p.empty()) return true;
    for (char ch : p) {
        if (ch == '\0' || ch == '\\') return true;
    }
    // Check path segments for ".."
    size_t i = 0u;
    while (i < p.size()) {
        while (i < p.size() && p[i] == '/') ++i;
        size_t start = i;
        while (i < p.size() && p[i] != '/') ++i;
        const size_t seg_len = i - start;
        if (seg_len == 2u && p[start] == '.' && p[start + 1u] == '.') {
            return true;
        }
    }
    return false;
}

inline std::string strip_trailing_slashes(std::string p) {
    while (p.size() > 1u && p.back() == '/') {
        p.pop_back();
    }
    return p;
}

inline bool verify_private_dir_lstat(const std::string& path, std::string* err_out) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) {
        if (err_out) *err_out = "lstat failed on '" + path + "': " + std::strerror(errno);
        return false;
    }
    if (S_ISLNK(st.st_mode)) {
        if (err_out) *err_out = "refusing symlink directory '" + path + "'";
        return false;
    }
    if (!S_ISDIR(st.st_mode)) {
        if (err_out) *err_out = "path is not a directory: '" + path + "'";
        return false;
    }
    if (st.st_uid != ::geteuid()) {
        if (err_out) *err_out = "refusing directory not owned by current user: '" + path + "'";
        return false;
    }
    if ((st.st_mode & 0077) != 0) {
        if (err_out) *err_out = "refusing directory with group/world permissions (expected 0700): '" + path + "'";
        return false;
    }
    return true;
}

inline bool ensure_private_dir(const std::string& path, bool create_if_missing, std::string* err_out) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) {
        if (errno != ENOENT || !create_if_missing) {
            if (err_out) *err_out = "directory unavailable '" + path + "': " + std::strerror(errno);
            return false;
        }
        if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
            if (err_out) *err_out = "mkdir(0700) failed on '" + path + "': " + std::strerror(errno);
            return false;
        }
        // Ensure exact 0700 regardless of process umask (safe because we just created it and verify lstat below)
        (void)::chmod(path.c_str(), 0700);
    }
    return verify_private_dir_lstat(path, err_out);
}

inline int open_maybe_direct(const std::string& path,
                             int base_flags,
                             mode_t mode,
                             bool want_o_direct,
                             bool& used_o_direct_out,
                             uint64_t& fallback_counter) noexcept {
    used_o_direct_out = false;
    int flags = base_flags;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
#if defined(__linux__) && defined(O_DIRECT)
    if (want_o_direct) {
        int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
        if (fd >= 0) {
            used_o_direct_out = true;
            return fd;
        }
        if (errno != EINVAL && errno != EOPNOTSUPP) {
            return -1;
        }
        ++fallback_counter;
    }
#else
    (void)want_o_direct;
    (void)fallback_counter;
#endif
    return ::open(path.c_str(), flags, mode);
}

inline bool pread_exact(int fd, uint8_t* dst, size_t len, uint64_t offset) noexcept {
    size_t done = 0u;
    while (done < len) {
        const size_t chunk = std::min(len - done, kMaxSingleIoChunkBytes);
        const ssize_t r = ::pread(fd, dst + done, chunk, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            return false; // Unexpected EOF
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

inline bool pwrite_exact(int fd, const uint8_t* src, size_t len, uint64_t offset) noexcept {
    size_t done = 0u;
    while (done < len) {
        const size_t chunk = std::min(len - done, kMaxSingleIoChunkBytes);
        const ssize_t w = ::pwrite(fd, src + done, chunk, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) {
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

inline bool fsync_fd(int fd) noexcept {
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
}

inline void fsync_dir_best_effort(const std::string& dir_path) noexcept {
    int flags = O_RDONLY;
#ifdef O_DIRECTORY
    flags |= O_DIRECTORY;
#endif
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = ::open(dir_path.c_str(), flags);
    if (fd >= 0) {
        (void)fsync_fd(fd);
        ::close(fd);
    }
}

inline std::string format_segment_filename(uint64_t seg_id) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "seg_%016llx.kvs", static_cast<unsigned long long>(seg_id));
    return std::string(buf);
}

inline bool parse_segment_filename(const std::string& name, uint64_t& seg_id_out) noexcept {
    if (name.size() != 24u) return false; // "seg_" (4) + 16 hex + ".kvs" (4)
    if (name.compare(0, 4, "seg_") != 0 || name.compare(20, 4, ".kvs") != 0) return false;
    uint64_t v = 0ULL;
    for (size_t i = 4u; i < 20u; ++i) {
        const char ch = name[i];
        uint64_t d = 0ULL;
        if (ch >= '0' && ch <= '9')      d = static_cast<uint64_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = static_cast<uint64_t>(ch - 'a' + 10);
        else return false;
        v = (v << 4) | d;
    }
    if (v == 0ULL) return false;
    seg_id_out = v;
    return true;
}

inline std::array<uint8_t, 32> compute_payload_sha256(const uint8_t* mla, size_t mla_len,
                                                      const uint8_t* idx, size_t idx_len,
                                                      const uint8_t* swa, size_t swa_len) noexcept {
    Sha256 sha;
    sha.update_le64(static_cast<uint64_t>(mla_len));
    sha.update_le64(static_cast<uint64_t>(idx_len));
    sha.update_le64(static_cast<uint64_t>(swa_len));
    if (mla && mla_len > 0u) sha.update(mla, mla_len);
    if (idx && idx_len > 0u) sha.update(idx, idx_len);
    if (swa && swa_len > 0u) sha.update(swa, swa_len);
    return sha.finish();
}

inline uint32_t compute_payload_crc32c(const uint8_t* mla, size_t mla_len,
                                       const uint8_t* idx, size_t idx_len,
                                       const uint8_t* swa, size_t swa_len) noexcept {
    uint32_t c = 0u;
    if (mla && mla_len > 0u) c = crc32c_update(c, mla, mla_len);
    if (idx && idx_len > 0u) c = crc32c_update(c, idx, idx_len);
    if (swa && swa_len > 0u) c = crc32c_update(c, swa, swa_len);
    return c;
}

// Compute exact aligned record layout for a PagePayloadView.
inline bool compute_record_layout(const PagePayloadView& payload,
                                  uint64_t& mla_off,
                                  uint64_t& idx_off,
                                  uint64_t& swa_off,
                                  uint64_t& total_bytes) noexcept {
    if (payload.mla_kv_bytes > 0u && payload.mla_kv_data == nullptr) return false;
    if (payload.indexer_bytes > 0u && payload.indexer_data == nullptr) return false;
    if (payload.swa_meta_bytes > 0u && payload.swa_meta_data == nullptr) return false;

    uint64_t cur = sizeof(PageRecordHeader); // 256 (already 64B aligned)
    if (!round_up_u64_checked(cur, kSectionAlignBytes, mla_off)) return false;
    if (!checked_add_u64(mla_off, static_cast<uint64_t>(payload.mla_kv_bytes), cur)) return false;
    if (!round_up_u64_checked(cur, kSectionAlignBytes, idx_off)) return false;
    if (!checked_add_u64(idx_off, static_cast<uint64_t>(payload.indexer_bytes), cur)) return false;
    if (!round_up_u64_checked(cur, kSectionAlignBytes, swa_off)) return false;
    if (!checked_add_u64(swa_off, static_cast<uint64_t>(payload.swa_meta_bytes), cur)) return false;
    if (!round_up_u64_checked(cur, kDiskAlignBytes, total_bytes)) return false;
    if (total_bytes < kDiskAlignBytes || total_bytes > kMaxSingleRecordBytes) return false;
    return true;
}

// Serialize one 4 KiB-aligned page record into dst[0..total_bytes).
inline bool encode_page_record(const KeyContext& ctx,
                               const PageKey& page_key,
                               const PageKey& prev_page_key,
                               const PagePayloadView& payload,
                               uint8_t* dst,
                               uint64_t total_bytes) noexcept {
    uint64_t mla_off = 0, idx_off = 0, swa_off = 0, expected_total = 0;
    if (!compute_record_layout(payload, mla_off, idx_off, swa_off, expected_total)) return false;
    if (expected_total != total_bytes || dst == nullptr) return false;

    // Zero padding & header region for deterministic bit-exact on-disk bytes.
    std::memset(dst, 0, static_cast<size_t>(total_bytes));

    PageRecordHeader hdr{};
    std::memcpy(hdr.magic, kRecordMagic, sizeof(kRecordMagic));
    hdr.version            = kFormatVersion;
    hdr.header_bytes       = static_cast<uint32_t>(sizeof(PageRecordHeader));
    hdr.page_tokens        = ctx.page_tokens;
    hdr.rank               = ctx.rank;
    hdr.world_size         = ctx.world_size;
    hdr.kv_layout_flags    = ctx.kv_layout_flags;
    hdr.namespace_id       = ctx.namespace_id;
    std::memcpy(hdr.pack_manifest_sha256, ctx.pack_manifest_sha256.data(), 32u);
    std::memcpy(hdr.page_key, page_key.data(), 32u);
    std::memcpy(hdr.prev_page_key, prev_page_key.data(), 32u);
    hdr.mla_kv_offset      = mla_off;
    hdr.mla_kv_bytes       = static_cast<uint64_t>(payload.mla_kv_bytes);
    hdr.indexer_offset     = idx_off;
    hdr.indexer_bytes      = static_cast<uint64_t>(payload.indexer_bytes);
    hdr.swa_meta_offset    = swa_off;
    hdr.swa_meta_bytes     = static_cast<uint64_t>(payload.swa_meta_bytes);
    hdr.record_total_bytes = total_bytes;
    hdr.layout_hash        = compute_layout_hash(
        hdr.page_tokens, hdr.kv_layout_flags,
        hdr.mla_kv_offset, hdr.mla_kv_bytes,
        hdr.indexer_offset, hdr.indexer_bytes,
        hdr.swa_meta_offset, hdr.swa_meta_bytes,
        hdr.record_total_bytes);

    if (payload.mla_kv_bytes > 0u) {
        std::memcpy(dst + mla_off, payload.mla_kv_data, payload.mla_kv_bytes);
    }
    if (payload.indexer_bytes > 0u) {
        std::memcpy(dst + idx_off, payload.indexer_data, payload.indexer_bytes);
    }
    if (payload.swa_meta_bytes > 0u) {
        std::memcpy(dst + swa_off, payload.swa_meta_data, payload.swa_meta_bytes);
    }

    const auto payload_sha = compute_payload_sha256(
        payload.mla_kv_data, payload.mla_kv_bytes,
        payload.indexer_data, payload.indexer_bytes,
        payload.swa_meta_data, payload.swa_meta_bytes);
    std::memcpy(hdr.payload_sha256, payload_sha.data(), 32u);
    hdr.payload_crc32c = compute_payload_crc32c(
        payload.mla_kv_data, payload.mla_kv_bytes,
        payload.indexer_data, payload.indexer_bytes,
        payload.swa_meta_data, payload.swa_meta_bytes);
    hdr.header_crc32c = crc32c(&hdr, offsetof(PageRecordHeader, header_crc32c));

    std::memcpy(dst, &hdr, sizeof(PageRecordHeader));
    return true;
}

// Validate & decode one 4 KiB-aligned page record from src[0..actual_bytes).
inline ReadStatus decode_and_verify_record(const uint8_t* src,
                                           size_t actual_bytes,
                                           const KeyContext& expected_ctx,
                                           const PageKey& expected_key,
                                           const PageKey& expected_prev_key,
                                           bool verify_sha256,
                                           PagePayload& out_payload,
                                           std::string* err_out) {
    if (src == nullptr || actual_bytes < sizeof(PageRecordHeader)) {
        if (err_out) *err_out = "record truncated below header size";
        return ReadStatus::Truncated;
    }

    PageRecordHeader hdr{};
    std::memcpy(&hdr, src, sizeof(PageRecordHeader));

    if (std::memcmp(hdr.magic, kRecordMagic, sizeof(kRecordMagic)) != 0 ||
        hdr.version != kFormatVersion ||
        hdr.header_bytes != sizeof(PageRecordHeader)) {
        if (err_out) *err_out = "invalid record magic/version/header_bytes";
        return ReadStatus::CorruptHeader;
    }

    for (uint8_t b : hdr.reserved) {
        if (b != 0u) {
            if (err_out) *err_out = "non-zero reserved header bytes";
            return ReadStatus::CorruptHeader;
        }
    }

    const uint32_t calc_hdr_crc = crc32c(&hdr, offsetof(PageRecordHeader, header_crc32c));
    if (calc_hdr_crc != hdr.header_crc32c) {
        if (err_out) *err_out = "header CRC32C mismatch";
        return ReadStatus::CorruptHeader;
    }

    if (hdr.record_total_bytes < kDiskAlignBytes ||
        (hdr.record_total_bytes % kDiskAlignBytes) != 0ULL ||
        hdr.record_total_bytes > kMaxSingleRecordBytes) {
        if (err_out) *err_out = "invalid record_total_bytes in header";
        return ReadStatus::CorruptHeader;
    }

    if (static_cast<uint64_t>(actual_bytes) < hdr.record_total_bytes) {
        if (err_out) *err_out = "record file truncated vs header record_total_bytes";
        return ReadStatus::Truncated;
    }
    if (static_cast<uint64_t>(actual_bytes) != hdr.record_total_bytes) {
        if (err_out) *err_out = "record size mismatch vs header record_total_bytes";
        return ReadStatus::CorruptHeader;
    }

    // Check lineage key match
    if (std::memcmp(hdr.page_key, expected_key.data(), 32u) != 0 ||
        std::memcmp(hdr.prev_page_key, expected_prev_key.data(), 32u) != 0) {
        if (err_out) *err_out = "page_key or prev_page_key lineage mismatch";
        return ReadStatus::KeyMismatch;
    }

    // Check full model/rank/layout context match (0-ULP fail-closed)
    if (hdr.page_tokens != expected_ctx.page_tokens ||
        hdr.rank != expected_ctx.rank ||
        hdr.world_size != expected_ctx.world_size ||
        hdr.kv_layout_flags != expected_ctx.kv_layout_flags ||
        hdr.namespace_id != expected_ctx.namespace_id ||
        std::memcmp(hdr.pack_manifest_sha256, expected_ctx.pack_manifest_sha256.data(), 32u) != 0) {
        if (err_out) *err_out = "record context (pack/rank/world/layout) mismatch";
        return ReadStatus::ContextMismatch;
    }

    // Bounds-check all payload sections with overflow-safe arithmetic
    if (hdr.mla_kv_offset < sizeof(PageRecordHeader) ||
        (hdr.mla_kv_offset % kSectionAlignBytes) != 0ULL ||
        hdr.mla_kv_offset > hdr.record_total_bytes ||
        hdr.mla_kv_bytes > (hdr.record_total_bytes - hdr.mla_kv_offset)) {
        if (err_out) *err_out = "mla_kv section out of bounds";
        return ReadStatus::CorruptHeader;
    }
    const uint64_t mla_end = hdr.mla_kv_offset + hdr.mla_kv_bytes;
    if (hdr.indexer_offset < mla_end ||
        (hdr.indexer_offset % kSectionAlignBytes) != 0ULL ||
        hdr.indexer_offset > hdr.record_total_bytes ||
        hdr.indexer_bytes > (hdr.record_total_bytes - hdr.indexer_offset)) {
        if (err_out) *err_out = "indexer section out of bounds";
        return ReadStatus::CorruptHeader;
    }
    const uint64_t idx_end = hdr.indexer_offset + hdr.indexer_bytes;
    if (hdr.swa_meta_offset < idx_end ||
        (hdr.swa_meta_offset % kSectionAlignBytes) != 0ULL ||
        hdr.swa_meta_offset > hdr.record_total_bytes ||
        hdr.swa_meta_bytes > (hdr.record_total_bytes - hdr.swa_meta_offset)) {
        if (err_out) *err_out = "swa_meta section out of bounds";
        return ReadStatus::CorruptHeader;
    }

    const uint64_t expected_layout_hash = compute_layout_hash(
        hdr.page_tokens, hdr.kv_layout_flags,
        hdr.mla_kv_offset, hdr.mla_kv_bytes,
        hdr.indexer_offset, hdr.indexer_bytes,
        hdr.swa_meta_offset, hdr.swa_meta_bytes,
        hdr.record_total_bytes);
    if (hdr.layout_hash != expected_layout_hash) {
        if (err_out) *err_out = "record layout_hash mismatch";
        return ReadStatus::CorruptHeader;
    }

    const uint8_t* mla_ptr = (hdr.mla_kv_bytes > 0u) ? (src + hdr.mla_kv_offset) : nullptr;
    const uint8_t* idx_ptr = (hdr.indexer_bytes > 0u) ? (src + hdr.indexer_offset) : nullptr;
    const uint8_t* swa_ptr = (hdr.swa_meta_bytes > 0u) ? (src + hdr.swa_meta_offset) : nullptr;

    const uint32_t calc_crc = compute_payload_crc32c(
        mla_ptr, static_cast<size_t>(hdr.mla_kv_bytes),
        idx_ptr, static_cast<size_t>(hdr.indexer_bytes),
        swa_ptr, static_cast<size_t>(hdr.swa_meta_bytes));
    if (calc_crc != hdr.payload_crc32c) {
        if (err_out) *err_out = "payload CRC32C mismatch";
        return ReadStatus::CorruptPayload;
    }

    if (verify_sha256) {
        const auto calc_sha = compute_payload_sha256(
            mla_ptr, static_cast<size_t>(hdr.mla_kv_bytes),
            idx_ptr, static_cast<size_t>(hdr.indexer_bytes),
            swa_ptr, static_cast<size_t>(hdr.swa_meta_bytes));
        if (std::memcmp(calc_sha.data(), hdr.payload_sha256, 32u) != 0) {
            if (err_out) *err_out = "payload SHA-256 mismatch";
            return ReadStatus::CorruptPayload;
        }
    }

    out_payload.mla_kv.resize(static_cast<size_t>(hdr.mla_kv_bytes));
    if (hdr.mla_kv_bytes > 0u) {
        std::memcpy(out_payload.mla_kv.data(), mla_ptr, static_cast<size_t>(hdr.mla_kv_bytes));
    }
    out_payload.indexer.resize(static_cast<size_t>(hdr.indexer_bytes));
    if (hdr.indexer_bytes > 0u) {
        std::memcpy(out_payload.indexer.data(), idx_ptr, static_cast<size_t>(hdr.indexer_bytes));
    }
    out_payload.swa_meta.resize(static_cast<size_t>(hdr.swa_meta_bytes));
    if (hdr.swa_meta_bytes > 0u) {
        std::memcpy(out_payload.swa_meta.data(), swa_ptr, static_cast<size_t>(hdr.swa_meta_bytes));
    }
    return ReadStatus::Ok;
}

} // namespace detail

// ============================================================================
// NvmeKvL2Store — Production Persistent NVMe L2 Prefix KV-Cache
// ============================================================================

class NvmeKvL2Store {
public:
    NvmeKvL2Store() = default;
    ~NvmeKvL2Store() { close(); }

    NvmeKvL2Store(const NvmeKvL2Store&) = delete;
    NvmeKvL2Store& operator=(const NvmeKvL2Store&) = delete;

    bool open(const Config& cfg, std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        close_locked();

        if (err_out) err_out->clear();
        if (cfg.dir.empty() || detail::has_path_traversal(cfg.dir)) {
            if (err_out) *err_out = "invalid or unsafe KV L2 cache directory path";
            return false;
        }
        if (cfg.max_bytes < kDiskAlignBytes) {
            if (err_out) *err_out = "max_bytes must be at least 4096 bytes";
            return false;
        }

        const std::string root = detail::strip_trailing_slashes(cfg.dir);
        if (!detail::ensure_private_dir(root, cfg.create_if_missing, err_out)) {
            return false;
        }

        const std::string pages_dir    = root + "/pages";
        const std::string segments_dir = root + "/segments";
        const std::string tmp_dir      = root + "/tmp";

        if (!detail::ensure_private_dir(pages_dir, true, err_out) ||
            !detail::ensure_private_dir(segments_dir, true, err_out) ||
            !detail::ensure_private_dir(tmp_dir, true, err_out)) {
            return false;
        }

        cfg_              = cfg;
        cfg_.dir          = root;
        pages_dir_        = pages_dir;
        segments_dir_     = segments_dir;
        tmp_dir_          = tmp_dir;
        index_path_       = root + "/index.bin";
        stats_            = Stats{};
        stats_.max_disk_bytes = cfg_.max_bytes;
        stats_.o_direct_enabled = false;
        used_disk_bytes_  = 0ULL;
        next_segment_id_  = 1ULL;
        next_lru_seq_     = 1ULL;
        index_dirty_      = false;
        is_open_          = true;

        cleanup_tmp_dir_locked();

        if (!load_index_locked()) {
            rebuild_index_from_disk_locked();
            index_dirty_ = true;
        }

        enforce_quota_locked(0ULL);
        if (index_dirty_ && cfg_.auto_flush_index) {
            (void)flush_index_locked(nullptr);
        }
        sync_stats_snapshot_locked();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        close_locked();
    }

    bool is_open() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return is_open_;
    }

    Config config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    Stats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s = stats_;
        s.cached_pages    = entries_.size();
        s.used_disk_bytes = used_disk_bytes_;
        s.max_disk_bytes  = cfg_.max_bytes;
        return s;
    }

    void reset_stats() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const bool odir = stats_.o_direct_enabled;
        stats_ = Stats{};
        stats_.o_direct_enabled = odir;
        sync_stats_snapshot_locked();
    }

    size_t cached_page_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    uint64_t used_disk_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return used_disk_bytes_;
    }

    bool contains(const PageKey& key) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return is_open_ && (entries_.find(key) != entries_.end());
    }

    // Deterministic per-page file path (`<dir>/pages/<xx>/<hex64>.kvp`)
    std::string page_file_path(const PageKey& key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return page_file_path_locked(key);
    }

    // Exact backing file path + offset/size for any currently indexed page (PerPage or PackedSegment)
    std::string entry_file_path(const PageKey& key,
                                uint64_t* offset_out = nullptr,
                                uint64_t* size_out = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = entries_.find(key);
        if (it == entries_.end()) return std::string{};
        const Entry& e = it->second;
        if (offset_out) *offset_out = e.file_offset;
        if (size_out)   *size_out   = e.record_bytes;
        if (e.segment_id == 0ULL) {
            return page_file_path_locked(key);
        }
        return segment_file_path_locked(e.segment_id);
    }

    bool flush_index(std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_open_) {
            if (err_out) *err_out = "store not open";
            return false;
        }
        return flush_index_locked(err_out);
    }

    bool evict_page(const PageKey& key) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_open_) return false;
        const auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        evict_entry_locked(key, /*count_eviction=*/true);
        if (cfg_.auto_flush_index) {
            (void)flush_index_locked(nullptr);
        }
        sync_stats_snapshot_locked();
        return true;
    }

    // Fast index-only prefix probe (no disk payload reads; does not verify checksums).
    uint32_t probe_prefix_pages(const KeyContext& ctx,
                                const int32_t* tokens,
                                size_t num_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_open_ || !tokens || ctx.page_tokens == 0u || num_tokens < ctx.page_tokens) {
            return 0u;
        }
        const size_t n_pages = num_tokens / static_cast<size_t>(ctx.page_tokens);
        PageKey prev = kRootPageKey;
        uint32_t hits = 0u;
        for (size_t p = 0u; p < n_pages; ++p) {
            const PageKey k = compute_page_key(ctx, prev, tokens + p * static_cast<size_t>(ctx.page_tokens));
            if (entries_.find(k) == entries_.end()) break;
            ++hits;
            prev = k;
        }
        return hits;
    }

    // Atomically write a single 4 KiB-aligned page record.
    bool write_page(const KeyContext& ctx,
                    const PageKey& page_key,
                    const PageKey& prev_page_key,
                    const PagePayloadView& payload,
                    std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (err_out) err_out->clear();
        if (!is_open_) {
            if (err_out) *err_out = "store not open";
            return false;
        }

        // Deduplicate if already cached & valid in index
        const auto existing = entries_.find(page_key);
        if (existing != entries_.end()) {
            touch_lru_locked(existing->second);
            ++stats_.skipped_existing;
            if (cfg_.auto_flush_index) (void)flush_index_locked(nullptr);
            sync_stats_snapshot_locked();
            return true;
        }

        const bool ok = write_single_page_file_locked(ctx, page_key, prev_page_key, payload, err_out);
        if (ok && cfg_.auto_flush_index) {
            (void)flush_index_locked(nullptr);
        }
        sync_stats_snapshot_locked();
        return ok;
    }

    bool write_page(const KeyContext& ctx,
                    const PageKey& page_key,
                    const PageKey& prev_page_key,
                    const PagePayload& payload,
                    std::string* err_out = nullptr) {
        return write_page(ctx, page_key, prev_page_key, payload.view(), err_out);
    }

    // Read & strictly verify a single page record (fail-closed on any mismatch/corruption).
    ReadStatus read_page(const KeyContext& ctx,
                         const PageKey& page_key,
                         const PageKey& prev_page_key,
                         PagePayload& out_payload,
                         std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (err_out) err_out->clear();
        if (!is_open_) {
            if (err_out) *err_out = "store not open";
            return ReadStatus::NotOpen;
        }

        const auto it = entries_.find(page_key);
        if (it == entries_.end()) {
            ++stats_.miss_pages;
            return ReadStatus::Miss;
        }

        const Entry e = it->second; // Copy metadata before I/O
        const auto t0 = std::chrono::steady_clock::now();
        const ReadStatus st = read_and_verify_entry_locked(e, ctx, page_key, prev_page_key, out_payload, err_out);
        const auto t1 = std::chrono::steady_clock::now();
        stats_.read_elapsed_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        if (st == ReadStatus::Ok) {
            auto live_it = entries_.find(page_key);
            if (live_it != entries_.end()) {
                touch_lru_locked(live_it->second);
            }
            ++stats_.hit_pages;
            stats_.bytes_read += static_cast<uint64_t>(out_payload.total_logical_bytes());
            sync_stats_snapshot_locked();
            return ReadStatus::Ok;
        }

        handle_read_failure_locked(page_key, st);
        sync_stats_snapshot_locked();
        return st;
    }

    // Batched multi-page prefix writer.
    // In StorageMode::PackedSegment, packs all newly written pages into a SINGLE
    // 4 KiB-aligned atomic segment file (1 contiguous pwrite + 1 atomic rename)
    // whenever the batch fits inside max_bytes!
    PrefixWriteResult write_prefix_pages(const KeyContext& ctx,
                                         const int32_t* tokens,
                                         size_t num_tokens,
                                         const std::vector<PagePayloadView>& payloads,
                                         std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (err_out) err_out->clear();
        PrefixWriteResult res;
        if (!is_open_) {
            if (err_out) *err_out = "store not open";
            return res;
        }
        if (!tokens || ctx.page_tokens == 0u || num_tokens < ctx.page_tokens) {
            res.ok = true;
            return res;
        }

        const size_t n_pages = num_tokens / static_cast<size_t>(ctx.page_tokens);
        if (payloads.size() < n_pages) {
            if (err_out) *err_out = "payloads.size() < complete pages in token prefix";
            return res;
        }

        res.total_pages = static_cast<uint32_t>(n_pages);
        res.page_keys.reserve(n_pages);

        // Compute full cryptographic lineage chain
        std::vector<PageKey> prev_keys;
        prev_keys.reserve(n_pages);
        PageKey prev = kRootPageKey;
        for (size_t p = 0u; p < n_pages; ++p) {
            prev_keys.push_back(prev);
            const PageKey k = compute_page_key(ctx, prev, tokens + p * static_cast<size_t>(ctx.page_tokens));
            res.page_keys.push_back(k);
            prev = k;
        }

        // Identify missing pages in prefix order
        struct PendingPage {
            size_t   idx;
            uint64_t record_bytes;
        };
        std::vector<PendingPage> missing;
        missing.reserve(n_pages);
        uint64_t missing_total_bytes = 0ULL;

        for (size_t p = 0u; p < n_pages; ++p) {
            const auto it = entries_.find(res.page_keys[p]);
            if (it != entries_.end()) {
                touch_lru_locked(it->second);
                ++res.skipped_existing;
                ++stats_.skipped_existing;
                continue;
            }
            uint64_t mla_off = 0, idx_off = 0, swa_off = 0, rec_bytes = 0;
            if (!detail::compute_record_layout(payloads[p], mla_off, idx_off, swa_off, rec_bytes)) {
                if (err_out) *err_out = "invalid payload layout in write_prefix_pages";
                return res;
            }
            uint64_t next_total = 0ULL;
            if (!detail::checked_add_u64(missing_total_bytes, rec_bytes, next_total)) {
                if (err_out) *err_out = "total batch size overflow";
                return res;
            }
            missing_total_bytes = next_total;
            missing.push_back(PendingPage{p, rec_bytes});
        }

        if (missing.empty()) {
            if (cfg_.auto_flush_index && index_dirty_) {
                (void)flush_index_locked(nullptr);
            }
            sync_stats_snapshot_locked();
            res.ok = true;
            return res;
        }

        // Fast path: PackedSegment mode packs contiguous batch into 1 atomic segment file
        if (cfg_.storage_mode == StorageMode::PackedSegment &&
            missing_total_bytes <= cfg_.max_bytes) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!io_buf_.ensure(static_cast<size_t>(missing_total_bytes), kDiskAlignBytes)) {
                if (err_out) *err_out = "aligned staging buffer allocation failed";
                ++stats_.io_errors;
                return res;
            }
            uint8_t* seg_buf = io_buf_.data();
            uint64_t off = 0ULL;
            uint64_t logical_bytes = 0ULL;
            for (const auto& mp : missing) {
                if (!detail::encode_page_record(
                        ctx, res.page_keys[mp.idx], prev_keys[mp.idx],
                        payloads[mp.idx], seg_buf + off, mp.record_bytes)) {
                    if (err_out) *err_out = "failed encoding page into packed segment";
                    return res;
                }
                off += mp.record_bytes;
                logical_bytes += static_cast<uint64_t>(payloads[mp.idx].total_logical_bytes());
            }

            if (!enforce_quota_locked(missing_total_bytes)) {
                if (err_out) *err_out = "unable to satisfy disk quota for packed segment";
                return res;
            }

            const uint64_t seg_id = next_segment_id_++;
            const std::string final_path = segment_file_path_locked(seg_id);
            if (!atomic_write_aligned_file_locked(final_path, segments_dir_, seg_buf,
                                                  static_cast<size_t>(missing_total_bytes), err_out)) {
                ++stats_.io_errors;
                return res;
            }
            const auto t1 = std::chrono::steady_clock::now();
            stats_.write_elapsed_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

            SegmentInfo sinfo{};
            sinfo.segment_id = seg_id;
            sinfo.file_bytes = missing_total_bytes;
            sinfo.live_pages = static_cast<uint32_t>(missing.size());
            segments_.emplace(seg_id, sinfo);
            used_disk_bytes_ += missing_total_bytes;

            off = 0ULL;
            for (const auto& mp : missing) {
                Entry e{};
                e.page_key       = res.page_keys[mp.idx];
                e.prev_page_key  = prev_keys[mp.idx];
                e.segment_id     = seg_id;
                e.file_offset    = off;
                e.record_bytes   = mp.record_bytes;
                e.lru_seq        = next_lru_seq_++;
                e.mla_kv_bytes   = static_cast<uint32_t>(payloads[mp.idx].mla_kv_bytes);
                e.indexer_bytes  = static_cast<uint32_t>(payloads[mp.idx].indexer_bytes);
                e.swa_meta_bytes = static_cast<uint32_t>(payloads[mp.idx].swa_meta_bytes);
                insert_entry_lru_locked(e);
                off += mp.record_bytes;
            }

            res.written_pages        = static_cast<uint32_t>(missing.size());
            stats_.written_pages    += static_cast<uint64_t>(missing.size());
            stats_.bytes_written    += logical_bytes;
            stats_.disk_bytes_written += missing_total_bytes;
            index_dirty_             = true;

            if (cfg_.auto_flush_index) {
                (void)flush_index_locked(nullptr);
            }
            sync_stats_snapshot_locked();
            res.ok = true;
            return res;
        }

        // Standard PerPage mode (or PackedSegment fallback when batch > max_bytes)
        for (const auto& mp : missing) {
            if (!write_single_page_file_locked(ctx, res.page_keys[mp.idx], prev_keys[mp.idx],
                                               payloads[mp.idx], err_out)) {
                if (cfg_.auto_flush_index && index_dirty_) {
                    (void)flush_index_locked(nullptr);
                }
                sync_stats_snapshot_locked();
                return res;
            }
            ++res.written_pages;
        }

        if (cfg_.auto_flush_index && index_dirty_) {
            (void)flush_index_locked(nullptr);
        }
        sync_stats_snapshot_locked();
        res.ok = true;
        return res;
    }

    PrefixWriteResult write_prefix_pages(const KeyContext& ctx,
                                         const int32_t* tokens,
                                         size_t num_tokens,
                                         const std::vector<PagePayload>& payloads,
                                         std::string* err_out = nullptr) {
        std::vector<PagePayloadView> views;
        views.reserve(payloads.size());
        for (const auto& p : payloads) {
            views.push_back(p.view());
        }
        return write_prefix_pages(ctx, tokens, num_tokens, views, err_out);
    }

    // Batched contiguous multi-page prefix reader.
    // Walks pages [0..N) in strict prefix lineage order, coalescing contiguous
    // PackedSegment runs into single large pread() syscalls, verifying every
    // page's header CRC32C, lineage, layout, payload CRC32C, and payload SHA-256.
    // Stops immediately (fail-closed) on the first miss or corrupt page!
    PrefixReadResult read_prefix_pages(const KeyContext& ctx,
                                       const int32_t* tokens,
                                       size_t num_tokens,
                                       uint32_t max_pages = std::numeric_limits<uint32_t>::max(),
                                       std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (err_out) err_out->clear();
        PrefixReadResult res;
        if (!is_open_) {
            res.stop_status = ReadStatus::NotOpen;
            if (err_out) *err_out = "store not open";
            return res;
        }
        if (!tokens || ctx.page_tokens == 0u || num_tokens < ctx.page_tokens || max_pages == 0u) {
            res.stop_status = ReadStatus::Ok;
            return res;
        }

        const size_t total_pages = std::min<size_t>(
            num_tokens / static_cast<size_t>(ctx.page_tokens),
            static_cast<size_t>(max_pages));
        res.total_pages = static_cast<uint32_t>(total_pages);

        // Compute prefix keys & collect maximal indexed prefix
        std::vector<PageKey> keys;
        std::vector<PageKey> prevs;
        std::vector<Entry>   indexed;
        keys.reserve(total_pages);
        prevs.reserve(total_pages);
        indexed.reserve(total_pages);

        PageKey prev = kRootPageKey;
        for (size_t p = 0u; p < total_pages; ++p) {
            const PageKey k = compute_page_key(ctx, prev, tokens + p * static_cast<size_t>(ctx.page_tokens));
            const auto it = entries_.find(k);
            if (it == entries_.end()) {
                ++stats_.miss_pages;
                res.stop_status = ReadStatus::Miss;
                break;
            }
            keys.push_back(k);
            prevs.push_back(prev);
            indexed.push_back(it->second);
            prev = k;
        }

        if (indexed.empty()) {
            sync_stats_snapshot_locked();
            return res;
        }

        res.page_keys.reserve(indexed.size());
        res.pages.reserve(indexed.size());

        size_t p = 0u;
        bool aborted = false;
        while (p < indexed.size() && !aborted) {
            const Entry& first = indexed[p];

            if (first.segment_id > 0ULL) {
                // Coalesce contiguous pages in the same segment into ONE pread()!
                size_t run_end = p + 1u;
                uint64_t run_bytes = first.record_bytes;
                while (run_end < indexed.size()) {
                    const Entry& nxt = indexed[run_end];
                    if (nxt.segment_id != first.segment_id) break;
                    if (nxt.file_offset != first.file_offset + run_bytes) break;
                    uint64_t next_bytes = 0ULL;
                    if (!detail::checked_add_u64(run_bytes, nxt.record_bytes, next_bytes)) break;
                    if (next_bytes > kMaxSingleIoChunkBytes) break;
                    run_bytes = next_bytes;
                    ++run_end;
                }

                const auto t0 = std::chrono::steady_clock::now();
                const std::string seg_path = segment_file_path_locked(first.segment_id);
                bool used_odir = false;
                const int fd = detail::open_maybe_direct(
                    seg_path, O_RDONLY, 0, cfg_.use_o_direct, used_odir, stats_.o_direct_fallbacks);
                if (fd < 0) {
                    const ReadStatus st = (errno == ENOENT) ? ReadStatus::Miss : ReadStatus::IoError;
                    if (err_out) *err_out = "failed opening segment '" + seg_path + "': " + std::strerror(errno);
                    handle_read_failure_locked(keys[p], st);
                    res.stop_status = st;
                    break;
                }
                if (used_odir) stats_.o_direct_enabled = true;

                struct stat fst{};
                if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size < 0) {
                    ::close(fd);
                    if (err_out) *err_out = "invalid segment file stat";
                    handle_read_failure_locked(keys[p], ReadStatus::IoError);
                    res.stop_status = ReadStatus::IoError;
                    break;
                }

                const uint64_t file_size = static_cast<uint64_t>(fst.st_size);
                // If segment was truncated mid-run, clamp read to available bytes so earlier pages
                // still verify and the first truncated page is cleanly rejected as Truncated!
                if (first.file_offset >= file_size) {
                    ::close(fd);
                    if (err_out) *err_out = "segment truncated before page offset";
                    handle_read_failure_locked(keys[p], ReadStatus::Truncated);
                    res.stop_status = ReadStatus::Truncated;
                    break;
                }

                const uint64_t avail_bytes = std::min(run_bytes, file_size - first.file_offset);
                uint64_t read_len = avail_bytes;
                if (used_odir && (read_len % kDiskAlignBytes) != 0ULL) {
                    // Truncated file cannot be O_DIRECT read unaligned; re-open buffered to inspect safely
                    ::close(fd);
                    bool dummy_odir = false;
                    const int bfd = detail::open_maybe_direct(
                        seg_path, O_RDONLY, 0, false, dummy_odir, stats_.o_direct_fallbacks);
                    if (bfd < 0 || !io_buf_.ensure(static_cast<size_t>(read_len), kDiskAlignBytes) ||
                        !detail::pread_exact(bfd, io_buf_.data(), static_cast<size_t>(read_len), first.file_offset)) {
                        if (bfd >= 0) ::close(bfd);
                        handle_read_failure_locked(keys[p], ReadStatus::Truncated);
                        res.stop_status = ReadStatus::Truncated;
                        break;
                    }
                    ::close(bfd);
                } else {
                    if (!io_buf_.ensure(static_cast<size_t>(read_len), kDiskAlignBytes) ||
                        !detail::pread_exact(fd, io_buf_.data(), static_cast<size_t>(read_len), first.file_offset)) {
                        ::close(fd);
                        handle_read_failure_locked(keys[p], ReadStatus::IoError);
                        res.stop_status = ReadStatus::IoError;
                        break;
                    }
                    ::close(fd);
                }
                stats_.disk_bytes_read += read_len;

                uint64_t rel_off = 0ULL;
                for (size_t j = p; j < run_end; ++j) {
                    const uint64_t rec_sz = indexed[j].record_bytes;
                    if (rel_off >= read_len || (read_len - rel_off) < rec_sz) {
                        if (err_out) *err_out = "segment page truncated";
                        handle_read_failure_locked(keys[j], ReadStatus::Truncated);
                        res.stop_status = ReadStatus::Truncated;
                        aborted = true;
                        break;
                    }
                    PagePayload payload;
                    const ReadStatus st = detail::decode_and_verify_record(
                        io_buf_.data() + rel_off,
                        static_cast<size_t>(rec_sz),
                        ctx, keys[j], prevs[j],
                        cfg_.verify_sha256_on_read,
                        payload, err_out);
                    if (st != ReadStatus::Ok) {
                        handle_read_failure_locked(keys[j], st);
                        res.stop_status = st;
                        aborted = true;
                        break;
                    }
                    auto live_it = entries_.find(keys[j]);
                    if (live_it != entries_.end()) {
                        touch_lru_locked(live_it->second);
                    }
                    ++stats_.hit_pages;
                    stats_.bytes_read += static_cast<uint64_t>(payload.total_logical_bytes());
                    res.page_keys.push_back(keys[j]);
                    res.pages.push_back(std::move(payload));
                    ++res.hit_pages;
                    rel_off += rec_sz;
                }
                const auto t1 = std::chrono::steady_clock::now();
                stats_.read_elapsed_ns += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

                p = run_end;
            } else {
                // Per-page .kvp file read
                PagePayload payload;
                const auto t0 = std::chrono::steady_clock::now();
                const ReadStatus st = read_and_verify_entry_locked(
                    first, ctx, keys[p], prevs[p], payload, err_out);
                const auto t1 = std::chrono::steady_clock::now();
                stats_.read_elapsed_ns += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

                if (st != ReadStatus::Ok) {
                    handle_read_failure_locked(keys[p], st);
                    res.stop_status = st;
                    aborted = true;
                    break;
                }
                auto live_it = entries_.find(keys[p]);
                if (live_it != entries_.end()) {
                    touch_lru_locked(live_it->second);
                }
                ++stats_.hit_pages;
                stats_.bytes_read += static_cast<uint64_t>(payload.total_logical_bytes());
                res.page_keys.push_back(keys[p]);
                res.pages.push_back(std::move(payload));
                ++res.hit_pages;
                ++p;
            }
        }

        if (!aborted && res.hit_pages == total_pages) {
            res.stop_status = ReadStatus::Ok;
        }
        sync_stats_snapshot_locked();
        return res;
    }

private:
    struct Entry {
        PageKey  page_key{};
        PageKey  prev_page_key{};
        uint64_t segment_id     = 0ULL;
        uint64_t file_offset    = 0ULL;
        uint64_t record_bytes   = 0ULL;
        uint64_t lru_seq        = 0ULL;
        uint32_t mla_kv_bytes   = 0u;
        uint32_t indexer_bytes  = 0u;
        uint32_t swa_meta_bytes = 0u;
        std::list<PageKey>::iterator lru_it;
    };

    struct SegmentInfo {
        uint64_t segment_id = 0ULL;
        uint64_t file_bytes = 0ULL;
        uint32_t live_pages = 0u;
    };

    void close_locked() {
        if (is_open_) {
            if (index_dirty_) {
                (void)flush_index_locked(nullptr);
            }
            is_open_ = false;
        }
        entries_.clear();
        lru_list_.clear();
        segments_.clear();
        io_buf_.release();
        used_disk_bytes_ = 0ULL;
        index_dirty_     = false;
    }

    void sync_stats_snapshot_locked() noexcept {
        stats_.cached_pages    = entries_.size();
        stats_.used_disk_bytes = used_disk_bytes_;
        stats_.max_disk_bytes  = cfg_.max_bytes;
    }

    std::string page_shard_dir_locked(const PageKey& key) const {
        static constexpr char kHex[] = "0123456789abcdef";
        char shard[3];
        shard[0] = kHex[(key[0] >> 4) & 0x0Fu];
        shard[1] = kHex[key[0] & 0x0Fu];
        shard[2] = '\0';
        return pages_dir_ + "/" + shard;
    }

    std::string page_file_path_locked(const PageKey& key) const {
        return page_shard_dir_locked(key) + "/" + page_key_to_hex(key) + ".kvp";
    }

    std::string segment_file_path_locked(uint64_t seg_id) const {
        return segments_dir_ + "/" + detail::format_segment_filename(seg_id);
    }

    std::string make_tmp_path_locked(const char* tag) {
        const uint64_t seq = ++tmp_seq_;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s.%ld.%llu.tmp",
                      tag,
                      static_cast<long>(::getpid()),
                      static_cast<unsigned long long>(seq));
        return tmp_dir_ + "/" + buf;
    }

    void cleanup_tmp_dir_locked() {
        DIR* dir = ::opendir(tmp_dir_.c_str());
        if (!dir) return;
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dir)) != nullptr) {
            const std::string name(ent->d_name);
            if (name == "." || name == "..") continue;
            const std::string full = tmp_dir_ + "/" + name;
            struct stat st{};
            if (::lstat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                (void)::unlink(full.c_str());
            }
        }
        ::closedir(dir);
    }

    void touch_lru_locked(Entry& e) {
        lru_list_.splice(lru_list_.begin(), lru_list_, e.lru_it);
        e.lru_seq = next_lru_seq_++;
        index_dirty_ = true;
    }

    void insert_entry_lru_locked(Entry e) {
        lru_list_.push_front(e.page_key);
        e.lru_it = lru_list_.begin();
        entries_.emplace(e.page_key, std::move(e));
    }

    void evict_entry_locked(const PageKey& key, bool count_eviction) {
        const auto it = entries_.find(key);
        if (it == entries_.end()) return;
        const uint64_t seg_id    = it->second.segment_id;
        const uint64_t rec_bytes = it->second.record_bytes;

        lru_list_.erase(it->second.lru_it);
        entries_.erase(it);
        index_dirty_ = true;
        if (count_eviction) {
            ++stats_.evictions;
        }

        if (seg_id == 0ULL) {
            (void)::unlink(page_file_path_locked(key).c_str());
            used_disk_bytes_ = (used_disk_bytes_ >= rec_bytes) ? (used_disk_bytes_ - rec_bytes) : 0ULL;
        } else {
            auto sit = segments_.find(seg_id);
            if (sit != segments_.end()) {
                if (sit->second.live_pages > 0u) {
                    --sit->second.live_pages;
                }
                if (sit->second.live_pages == 0u) {
                    const uint64_t fbytes = sit->second.file_bytes;
                    (void)::unlink(segment_file_path_locked(seg_id).c_str());
                    used_disk_bytes_ = (used_disk_bytes_ >= fbytes) ? (used_disk_bytes_ - fbytes) : 0ULL;
                    segments_.erase(sit);
                }
            }
        }
    }

    void evict_whole_segment_locked(uint64_t seg_id) {
        std::vector<PageKey> victims;
        for (const auto& kv : entries_) {
            if (kv.second.segment_id == seg_id) {
                victims.push_back(kv.first);
            }
        }
        for (const auto& k : victims) {
            evict_entry_locked(k, /*count_eviction=*/true);
        }
    }

    bool enforce_quota_locked(uint64_t incoming_bytes) {
        if (incoming_bytes > cfg_.max_bytes) {
            return false;
        }
        while ((used_disk_bytes_ + incoming_bytes > cfg_.max_bytes) && !lru_list_.empty()) {
            const PageKey victim = lru_list_.back();
            const auto vit = entries_.find(victim);
            if (vit == entries_.end()) {
                lru_list_.pop_back();
                continue;
            }
            const uint64_t seg_id = vit->second.segment_id;
            if (seg_id == 0ULL) {
                evict_entry_locked(victim, /*count_eviction=*/true);
            } else {
                // Evicting a packed segment must reclaim its disk space deterministically
                evict_whole_segment_locked(seg_id);
            }
        }
        return (used_disk_bytes_ + incoming_bytes) <= cfg_.max_bytes;
    }

    bool atomic_write_aligned_file_locked(const std::string& final_path,
                                          const std::string& parent_dir,
                                          const uint8_t* aligned_data,
                                          size_t len,
                                          std::string* err_out) {
        const std::string tmp_path = make_tmp_path_locked("kvp");
        bool used_odir = false;
        const bool want_odir = cfg_.use_o_direct && ((len % kDiskAlignBytes) == 0u);
        const int fd = detail::open_maybe_direct(
            tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0600,
            want_odir, used_odir, stats_.o_direct_fallbacks);
        if (fd < 0) {
            if (err_out) *err_out = "failed creating tmp file '" + tmp_path + "': " + std::strerror(errno);
            return false;
        }
        if (used_odir) stats_.o_direct_enabled = true;

        const bool wrote = detail::pwrite_exact(fd, aligned_data, len, 0ULL);
        bool synced = true;
        if (wrote && cfg_.fsync_on_write) {
            synced = detail::fsync_fd(fd);
        }
        const int close_rc = ::close(fd);
        if (!wrote || !synced || close_rc != 0) {
            (void)::unlink(tmp_path.c_str());
            if (err_out) *err_out = "failed writing/syncing tmp file '" + tmp_path + "'";
            return false;
        }

        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            const int e = errno;
            (void)::unlink(tmp_path.c_str());
            if (err_out) *err_out = "atomic rename failed to '" + final_path + "': " + std::strerror(e);
            return false;
        }
        if (cfg_.fsync_on_write) {
            detail::fsync_dir_best_effort(parent_dir);
        }
        return true;
    }

    bool write_single_page_file_locked(const KeyContext& ctx,
                                       const PageKey& page_key,
                                       const PageKey& prev_page_key,
                                       const PagePayloadView& payload,
                                       std::string* err_out) {
        uint64_t mla_off = 0, idx_off = 0, swa_off = 0, rec_bytes = 0;
        if (!detail::compute_record_layout(payload, mla_off, idx_off, swa_off, rec_bytes)) {
            if (err_out) *err_out = "invalid page payload layout";
            return false;
        }
        if (rec_bytes > cfg_.max_bytes) {
            if (err_out) *err_out = "single page record exceeds max_bytes quota";
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (!io_buf_.ensure(static_cast<size_t>(rec_bytes), kDiskAlignBytes)) {
            if (err_out) *err_out = "aligned buffer allocation failed";
            ++stats_.io_errors;
            return false;
        }
        if (!detail::encode_page_record(ctx, page_key, prev_page_key, payload,
                                        io_buf_.data(), rec_bytes)) {
            if (err_out) *err_out = "failed encoding page record";
            return false;
        }

        if (!enforce_quota_locked(rec_bytes)) {
            if (err_out) *err_out = "disk quota enforcement failed";
            return false;
        }

        const std::string shard_dir = page_shard_dir_locked(page_key);
        if (!detail::ensure_private_dir(shard_dir, true, err_out)) {
            ++stats_.io_errors;
            return false;
        }

        const std::string final_path = page_file_path_locked(page_key);
        if (!atomic_write_aligned_file_locked(final_path, shard_dir, io_buf_.data(),
                                              static_cast<size_t>(rec_bytes), err_out)) {
            ++stats_.io_errors;
            return false;
        }

        const auto t1 = std::chrono::steady_clock::now();
        stats_.write_elapsed_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        Entry e{};
        e.page_key       = page_key;
        e.prev_page_key  = prev_page_key;
        e.segment_id     = 0ULL;
        e.file_offset    = 0ULL;
        e.record_bytes   = rec_bytes;
        e.lru_seq        = next_lru_seq_++;
        e.mla_kv_bytes   = static_cast<uint32_t>(payload.mla_kv_bytes);
        e.indexer_bytes  = static_cast<uint32_t>(payload.indexer_bytes);
        e.swa_meta_bytes = static_cast<uint32_t>(payload.swa_meta_bytes);
        insert_entry_lru_locked(e);

        used_disk_bytes_          += rec_bytes;
        ++stats_.written_pages;
        stats_.bytes_written      += static_cast<uint64_t>(payload.total_logical_bytes());
        stats_.disk_bytes_written += rec_bytes;
        index_dirty_               = true;
        return true;
    }

    ReadStatus read_and_verify_entry_locked(const Entry& e,
                                            const KeyContext& ctx,
                                            const PageKey& expected_key,
                                            const PageKey& expected_prev_key,
                                            PagePayload& out_payload,
                                            std::string* err_out) {
        const std::string path = (e.segment_id == 0ULL)
                                     ? page_file_path_locked(expected_key)
                                     : segment_file_path_locked(e.segment_id);

        bool used_odir = false;
        int fd = detail::open_maybe_direct(
            path, O_RDONLY, 0, cfg_.use_o_direct, used_odir, stats_.o_direct_fallbacks);
        if (fd < 0) {
            if (errno == ENOENT) {
                if (err_out) *err_out = "page backing file missing";
                return ReadStatus::Miss;
            }
            if (err_out) *err_out = "open failed on '" + path + "': " + std::strerror(errno);
            return ReadStatus::IoError;
        }
        if (used_odir) stats_.o_direct_enabled = true;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            ::close(fd);
            if (err_out) *err_out = "invalid file stat on '" + path + "'";
            return ReadStatus::IoError;
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);

        if (e.segment_id == 0ULL) {
            if (file_size < e.record_bytes) {
                ::close(fd);
                if (err_out) *err_out = "per-page file truncated on disk";
                return ReadStatus::Truncated;
            }
            if (file_size != e.record_bytes) {
                ::close(fd);
                if (err_out) *err_out = "per-page file size mismatch on disk";
                return ReadStatus::CorruptHeader;
            }
        } else {
            if (e.file_offset > file_size || e.record_bytes > (file_size - e.file_offset)) {
                ::close(fd);
                if (err_out) *err_out = "segment file truncated before end of page record";
                return ReadStatus::Truncated;
            }
        }

        if (!io_buf_.ensure(static_cast<size_t>(e.record_bytes), kDiskAlignBytes)) {
            ::close(fd);
            if (err_out) *err_out = "aligned read buffer allocation failed";
            return ReadStatus::IoError;
        }

        const bool ok_read = detail::pread_exact(
            fd, io_buf_.data(), static_cast<size_t>(e.record_bytes), e.file_offset);
        ::close(fd);
        if (!ok_read) {
            if (err_out) *err_out = "pread failed on '" + path + "'";
            return ReadStatus::IoError;
        }
        stats_.disk_bytes_read += e.record_bytes;

        return detail::decode_and_verify_record(
            io_buf_.data(), static_cast<size_t>(e.record_bytes),
            ctx, expected_key, expected_prev_key,
            cfg_.verify_sha256_on_read,
            out_payload, err_out);
    }

    void handle_read_failure_locked(const PageKey& key, ReadStatus st) {
        ++stats_.miss_pages;
        switch (st) {
            case ReadStatus::CorruptHeader:
            case ReadStatus::CorruptPayload:
            case ReadStatus::Truncated:
                ++stats_.corrupt_pages;
                ++stats_.rejected_pages;
                evict_entry_locked(key, /*count_eviction=*/false);
                if (cfg_.auto_flush_index) (void)flush_index_locked(nullptr);
                break;
            case ReadStatus::KeyMismatch:
            case ReadStatus::ContextMismatch:
                ++stats_.rejected_pages;
                break;
            case ReadStatus::Miss:
                evict_entry_locked(key, /*count_eviction=*/false);
                break;
            case ReadStatus::IoError:
                ++stats_.io_errors;
                ++stats_.rejected_pages;
                break;
            case ReadStatus::Ok:
            case ReadStatus::NotOpen:
                break;
        }
    }

    bool flush_index_locked(std::string* err_out) {
        const size_t n = entries_.size();
        const size_t total_bytes = sizeof(IndexFileHeader) + n * sizeof(IndexEntryDisk);
        std::vector<uint8_t> buf(total_bytes, 0u);

        // Emit entries in LRU order (most recent first)
        uint8_t* ent_dst = buf.data() + sizeof(IndexFileHeader);
        size_t idx = 0u;
        for (const PageKey& k : lru_list_) {
            const auto it = entries_.find(k);
            if (it == entries_.end()) continue;
            const Entry& e = it->second;
            IndexEntryDisk d{};
            std::memcpy(d.page_key, e.page_key.data(), 32u);
            std::memcpy(d.prev_page_key, e.prev_page_key.data(), 32u);
            d.segment_id     = e.segment_id;
            d.file_offset    = e.file_offset;
            d.record_bytes   = e.record_bytes;
            d.lru_seq        = e.lru_seq;
            d.mla_kv_bytes   = e.mla_kv_bytes;
            d.indexer_bytes  = e.indexer_bytes;
            d.swa_meta_bytes = e.swa_meta_bytes;
            d.reserved       = 0u;
            std::memcpy(ent_dst + idx * sizeof(IndexEntryDisk), &d, sizeof(IndexEntryDisk));
            ++idx;
        }

        IndexFileHeader hdr{};
        std::memcpy(hdr.magic, kIndexMagic, sizeof(kIndexMagic));
        hdr.version          = kIndexVersion;
        hdr.entry_bytes      = static_cast<uint32_t>(sizeof(IndexEntryDisk));
        hdr.entry_count      = static_cast<uint64_t>(idx);
        hdr.next_segment_id  = next_segment_id_;
        hdr.next_lru_seq     = next_lru_seq_;
        hdr.total_disk_bytes = used_disk_bytes_;
        hdr.entries_crc32c   = (idx > 0u)
                                   ? crc32c(ent_dst, idx * sizeof(IndexEntryDisk))
                                   : 0u;
        hdr.header_crc32c    = crc32c(&hdr, offsetof(IndexFileHeader, header_crc32c));
        std::memcpy(buf.data(), &hdr, sizeof(IndexFileHeader));

        const std::string tmp_path = make_tmp_path_locked("index");
        int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
        flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        const int fd = ::open(tmp_path.c_str(), flags, 0600);
        if (fd < 0) {
            if (err_out) *err_out = "failed creating temp index file";
            return false;
        }
        const size_t actual_len = sizeof(IndexFileHeader) + idx * sizeof(IndexEntryDisk);
        const bool wrote = detail::pwrite_exact(fd, buf.data(), actual_len, 0ULL);
        bool synced = true;
        if (wrote && cfg_.fsync_on_write) {
            synced = detail::fsync_fd(fd);
        }
        const int close_rc = ::close(fd);
        if (!wrote || !synced || close_rc != 0) {
            (void)::unlink(tmp_path.c_str());
            if (err_out) *err_out = "failed writing/syncing temp index file";
            return false;
        }
        if (::rename(tmp_path.c_str(), index_path_.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            if (err_out) *err_out = "failed renaming temp index file";
            return false;
        }
        if (cfg_.fsync_on_write) {
            detail::fsync_dir_best_effort(cfg_.dir);
        }
        index_dirty_ = false;
        return true;
    }

    bool load_index_locked() {
        int flags = O_RDONLY;
#ifdef O_NOFOLLOW
        flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        const int fd = ::open(index_path_.c_str(), flags);
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(IndexFileHeader))) {
            ::close(fd);
            return false;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        std::vector<uint8_t> raw(file_size);
        const bool ok = detail::pread_exact(fd, raw.data(), file_size, 0ULL);
        ::close(fd);
        if (!ok) return false;

        IndexFileHeader hdr{};
        std::memcpy(&hdr, raw.data(), sizeof(IndexFileHeader));
        if (std::memcmp(hdr.magic, kIndexMagic, sizeof(kIndexMagic)) != 0 ||
            hdr.version != kIndexVersion ||
            hdr.entry_bytes != sizeof(IndexEntryDisk)) {
            return false;
        }
        if (crc32c(&hdr, offsetof(IndexFileHeader, header_crc32c)) != hdr.header_crc32c) {
            return false;
        }
        const uint64_t expected_size =
            static_cast<uint64_t>(sizeof(IndexFileHeader)) +
            hdr.entry_count * static_cast<uint64_t>(sizeof(IndexEntryDisk));
        if (expected_size != static_cast<uint64_t>(file_size)) {
            return false;
        }

        const uint8_t* ent_src = raw.data() + sizeof(IndexFileHeader);
        const uint32_t calc_ent_crc =
            (hdr.entry_count > 0ULL)
                ? crc32c(ent_src, static_cast<size_t>(hdr.entry_count) * sizeof(IndexEntryDisk))
                : 0u;
        if (calc_ent_crc != hdr.entries_crc32c) {
            return false;
        }

        std::vector<Entry> loaded;
        loaded.reserve(static_cast<size_t>(hdr.entry_count));
        uint64_t max_lru = hdr.next_lru_seq;
        uint64_t max_seg = hdr.next_segment_id;

        std::unordered_map<uint64_t, uint64_t> seg_file_sizes;
        for (uint64_t i = 0ULL; i < hdr.entry_count; ++i) {
            IndexEntryDisk d{};
            std::memcpy(&d, ent_src + i * sizeof(IndexEntryDisk), sizeof(IndexEntryDisk));
            if (d.record_bytes < kDiskAlignBytes || (d.record_bytes % kDiskAlignBytes) != 0ULL ||
                (d.file_offset % kDiskAlignBytes) != 0ULL || d.reserved != 0u) {
                ++stats_.corrupt_pages;
                ++stats_.rejected_pages;
                index_dirty_ = true;
                continue;
            }
            Entry e{};
            std::memcpy(e.page_key.data(), d.page_key, 32u);
            std::memcpy(e.prev_page_key.data(), d.prev_page_key, 32u);
            e.segment_id     = d.segment_id;
            e.file_offset    = d.file_offset;
            e.record_bytes   = d.record_bytes;
            e.lru_seq        = d.lru_seq;
            e.mla_kv_bytes   = d.mla_kv_bytes;
            e.indexer_bytes  = d.indexer_bytes;
            e.swa_meta_bytes = d.swa_meta_bytes;

            // Verify backing file exists (regular file, not symlink) and is large enough
            if (e.segment_id == 0ULL) {
                struct stat pst{};
                const std::string ppath = page_file_path_locked(e.page_key);
                if (::lstat(ppath.c_str(), &pst) != 0 || !S_ISREG(pst.st_mode) ||
                    static_cast<uint64_t>(pst.st_size) != e.record_bytes) {
                    if (::lstat(ppath.c_str(), &pst) == 0 && S_ISREG(pst.st_mode)) {
                        ++stats_.corrupt_pages;
                        ++stats_.rejected_pages;
                    }
                    index_dirty_ = true;
                    continue;
                }
            } else {
                auto sit = seg_file_sizes.find(e.segment_id);
                uint64_t seg_sz = 0ULL;
                if (sit == seg_file_sizes.end()) {
                    struct stat sst{};
                    const std::string spath = segment_file_path_locked(e.segment_id);
                    if (::lstat(spath.c_str(), &sst) == 0 && S_ISREG(sst.st_mode) && sst.st_size >= 0) {
                        seg_sz = static_cast<uint64_t>(sst.st_size);
                    }
                    seg_file_sizes.emplace(e.segment_id, seg_sz);
                } else {
                    seg_sz = sit->second;
                }
                if (seg_sz == 0ULL || e.file_offset > seg_sz || e.record_bytes > (seg_sz - e.file_offset)) {
                    ++stats_.corrupt_pages;
                    ++stats_.rejected_pages;
                    index_dirty_ = true;
                    continue;
                }
                if (e.segment_id >= max_seg) max_seg = e.segment_id + 1ULL;
            }
            if (e.lru_seq >= max_lru) max_lru = e.lru_seq + 1ULL;
            loaded.push_back(std::move(e));
        }

        // Sort descending by lru_seq (most recent at front of lru_list_)
        std::sort(loaded.begin(), loaded.end(), [](const Entry& a, const Entry& b) {
            return a.lru_seq > b.lru_seq;
        });

        used_disk_bytes_ = 0ULL;
        for (auto& e : loaded) {
            if (entries_.find(e.page_key) != entries_.end()) continue;
            if (e.segment_id == 0ULL) {
                used_disk_bytes_ += e.record_bytes;
            } else {
                auto& sinfo = segments_[e.segment_id];
                if (sinfo.segment_id == 0ULL) {
                    sinfo.segment_id = e.segment_id;
                    sinfo.file_bytes = seg_file_sizes[e.segment_id];
                    used_disk_bytes_ += sinfo.file_bytes;
                }
                ++sinfo.live_pages;
            }
            lru_list_.push_back(e.page_key);
            auto back_it = std::prev(lru_list_.end());
            e.lru_it = back_it;
            entries_.emplace(e.page_key, std::move(e));
        }

        next_lru_seq_    = std::max<uint64_t>(1ULL, max_lru);
        next_segment_id_ = std::max<uint64_t>(1ULL, max_seg);
        return true;
    }

    void rebuild_index_from_disk_locked() {
        entries_.clear();
        lru_list_.clear();
        segments_.clear();
        used_disk_bytes_ = 0ULL;
        next_segment_id_ = 1ULL;
        next_lru_seq_    = 1ULL;

        std::vector<Entry> discovered;

        // 1. Scan pages/<xx>/*.kvp
        DIR* pdir = ::opendir(pages_dir_.c_str());
        if (pdir) {
            struct dirent* sent = nullptr;
            while ((sent = ::readdir(pdir)) != nullptr) {
                const std::string sname(sent->d_name);
                if (sname.size() != 2u) continue;
                const std::string sdir = pages_dir_ + "/" + sname;
                struct stat dst{};
                if (::lstat(sdir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode)) continue;

                DIR* sub = ::opendir(sdir.c_str());
                if (!sub) continue;
                struct dirent* fent = nullptr;
                while ((fent = ::readdir(sub)) != nullptr) {
                    const std::string fname(fent->d_name);
                    if (fname.size() != 68u || fname.compare(64, 4, ".kvp") != 0) continue;
                    const std::string fpath = sdir + "/" + fname;
                    struct stat fst{};
                    if (::lstat(fpath.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode) ||
                        fst.st_size < static_cast<off_t>(kDiskAlignBytes)) {
                        continue;
                    }
                    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
                    flags |= O_NOFOLLOW;
#endif
                    const int fd = ::open(fpath.c_str(), flags);
                    if (fd < 0) continue;
                    PageRecordHeader hdr{};
                    const bool ok = detail::pread_exact(fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr), 0ULL);
                    ::close(fd);
                    if (!ok) continue;
                    if (std::memcmp(hdr.magic, kRecordMagic, sizeof(kRecordMagic)) != 0 ||
                        hdr.version != kFormatVersion ||
                        hdr.header_bytes != sizeof(PageRecordHeader) ||
                        crc32c(&hdr, offsetof(PageRecordHeader, header_crc32c)) != hdr.header_crc32c ||
                        hdr.record_total_bytes != static_cast<uint64_t>(fst.st_size)) {
                        continue;
                    }
                    Entry e{};
                    std::memcpy(e.page_key.data(), hdr.page_key, 32u);
                    std::memcpy(e.prev_page_key.data(), hdr.prev_page_key, 32u);
                    if (page_key_to_hex(e.page_key) != fname.substr(0, 64)) continue;
                    e.segment_id     = 0ULL;
                    e.file_offset    = 0ULL;
                    e.record_bytes   = hdr.record_total_bytes;
                    e.lru_seq        = static_cast<uint64_t>(fst.st_mtime);
                    e.mla_kv_bytes   = static_cast<uint32_t>(hdr.mla_kv_bytes);
                    e.indexer_bytes  = static_cast<uint32_t>(hdr.indexer_bytes);
                    e.swa_meta_bytes = static_cast<uint32_t>(hdr.swa_meta_bytes);
                    discovered.push_back(std::move(e));
                }
                ::closedir(sub);
            }
            ::closedir(pdir);
        }

        // 2. Scan segments/seg_*.kvs
        std::unordered_map<uint64_t, uint64_t> seg_sizes;
        DIR* segdir = ::opendir(segments_dir_.c_str());
        if (segdir) {
            struct dirent* fent = nullptr;
            while ((fent = ::readdir(segdir)) != nullptr) {
                const std::string fname(fent->d_name);
                uint64_t seg_id = 0ULL;
                if (!detail::parse_segment_filename(fname, seg_id)) continue;
                const std::string fpath = segments_dir_ + "/" + fname;
                struct stat fst{};
                if (::lstat(fpath.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode) ||
                    fst.st_size < static_cast<off_t>(kDiskAlignBytes)) {
                    continue;
                }
                const uint64_t file_sz = static_cast<uint64_t>(fst.st_size);
                int flags = O_RDONLY;
#ifdef O_NOFOLLOW
                flags |= O_NOFOLLOW;
#endif
                const int fd = ::open(fpath.c_str(), flags);
                if (fd < 0) continue;

                uint64_t off = 0ULL;
                while (off + sizeof(PageRecordHeader) <= file_sz) {
                    PageRecordHeader hdr{};
                    if (!detail::pread_exact(fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr), off)) break;
                    if (std::memcmp(hdr.magic, kRecordMagic, sizeof(kRecordMagic)) != 0 ||
                        hdr.version != kFormatVersion ||
                        hdr.header_bytes != sizeof(PageRecordHeader) ||
                        crc32c(&hdr, offsetof(PageRecordHeader, header_crc32c)) != hdr.header_crc32c ||
                        hdr.record_total_bytes < kDiskAlignBytes ||
                        (hdr.record_total_bytes % kDiskAlignBytes) != 0ULL ||
                        hdr.record_total_bytes > (file_sz - off)) {
                        break;
                    }
                    Entry e{};
                    std::memcpy(e.page_key.data(), hdr.page_key, 32u);
                    std::memcpy(e.prev_page_key.data(), hdr.prev_page_key, 32u);
                    e.segment_id     = seg_id;
                    e.file_offset    = off;
                    e.record_bytes   = hdr.record_total_bytes;
                    e.lru_seq        = static_cast<uint64_t>(fst.st_mtime);
                    e.mla_kv_bytes   = static_cast<uint32_t>(hdr.mla_kv_bytes);
                    e.indexer_bytes  = static_cast<uint32_t>(hdr.indexer_bytes);
                    e.swa_meta_bytes = static_cast<uint32_t>(hdr.swa_meta_bytes);
                    discovered.push_back(std::move(e));
                    off += hdr.record_total_bytes;
                }
                ::close(fd);
                seg_sizes[seg_id] = file_sz;
                if (seg_id >= next_segment_id_) next_segment_id_ = seg_id + 1ULL;
            }
            ::closedir(segdir);
        }

        // Sort ascending by mtime so push_front places newest at front with highest lru_seq
        std::sort(discovered.begin(), discovered.end(), [](const Entry& a, const Entry& b) {
            return a.lru_seq < b.lru_seq;
        });

        for (auto& e : discovered) {
            if (entries_.find(e.page_key) != entries_.end()) continue;
            e.lru_seq = next_lru_seq_++;
            if (e.segment_id == 0ULL) {
                used_disk_bytes_ += e.record_bytes;
            } else {
                auto& sinfo = segments_[e.segment_id];
                if (sinfo.segment_id == 0ULL) {
                    sinfo.segment_id = e.segment_id;
                    sinfo.file_bytes = seg_sizes[e.segment_id];
                    used_disk_bytes_ += sinfo.file_bytes;
                }
                ++sinfo.live_pages;
            }
            lru_list_.push_front(e.page_key);
            e.lru_it = lru_list_.begin();
            entries_.emplace(e.page_key, std::move(e));
        }
    }

    mutable std::mutex mu_;
    Config             cfg_;
    std::string        pages_dir_;
    std::string        segments_dir_;
    std::string        tmp_dir_;
    std::string        index_path_;
    bool               is_open_         = false;
    bool               index_dirty_     = false;
    uint64_t           used_disk_bytes_ = 0ULL;
    uint64_t           next_segment_id_ = 1ULL;
    uint64_t           next_lru_seq_    = 1ULL;
    uint64_t           tmp_seq_         = 0ULL;

    std::unordered_map<PageKey, Entry, PageKeyHash> entries_;
    std::list<PageKey>                              lru_list_; // front = MRU, back = LRU
    std::unordered_map<uint64_t, SegmentInfo>       segments_;
    detail::AlignedBuffer                           io_buf_;
    Stats                                           stats_;
};

} // namespace ds41::kv_l2

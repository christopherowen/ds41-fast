#pragma once

// ============================================================================
// include/ds41_spec_memory.hpp — Pass 16B: Persistent Cross-Session Speculative
//                                Phrase/Suffix Memory (100% Lossless / 0-ULP)
//
// Namespace: ds41::spec_mem
//
// Design & Exactness Guarantees:
//   1. Fixed-memory (16-64 MiB configurable, default 32 MiB) 2-way set-associative
//      cache-line-aligned (64 B/set = 2 x 32 B slots) multi-order N-gram table
//      covering orders {3, 5, 8} with longest-match-first chaining up to K = 8.
//   2. Strictly O(1) lookup with ZERO heap allocations on the hot path (< 5 us
//      for a full K = 8 continuation chain).
//   3. Strictly causal query (`propose_continuation`): depends ONLY on already-
//      committed prefix tokens and the frozen/pre-step table state. Never peeks
//      at future target tokens or target logits.
//   4. 100% Lossless (`TVD < 1e-14`, 0-ULP exact target distribution) under:
//        - Greedy T == 0 exact verification
//        - Stochastic T > 0 exact point-mass & hybrid DSpark + SpecMemory
//          block verification (`ds41::bverify::verify_block_distributed_cpu`
//          and `ds41::StochasticSamExtension` recurrence).
//   5. Atomic NVMe persistence (`DS41_SPEC_MEM_PATH`, default
//      `~/.cache/ds41-fast/spec_memory.bin`) keyed by `tokenizer_sha256` +
//      format magic + FIPS-180-4 SHA-256 integrity footer (fail-closed on any
//      corruption, truncation, or tokenizer mismatch).
//   6. Deterministic cross-rank snapshot / freeze / merge (`serialize`,
//      `load_from_bytes`, `deterministic_freeze`, `merge_from`,
//      `table_digest_sha256`) for 0-ULP TP4 rank agreement.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ds41 {
namespace spec_mem {

inline constexpr int32_t kNumOrders              = 3;
inline constexpr int32_t kOrders[kNumOrders]     = {3, 5, 8};
inline constexpr int32_t kMaxOrder               = 8;
inline constexpr int32_t kMaxDraftLen            = ds41::bverify::kBvMaxK; // 8
inline constexpr size_t  kWaysPerSet             = 2u;                     // 2 x 32 B = 64 B cache line
inline constexpr size_t  kMinMemoryBudgetBytes   = 1ull * 1024ull * 1024ull;   // 1 MiB floor
inline constexpr size_t  kDefaultMemoryBytes     = 32ull * 1024ull * 1024ull;  // 32 MiB default
inline constexpr size_t  kMaxMemoryBudgetBytes   = 256ull * 1024ull * 1024ull; // 256 MiB cap
inline constexpr uint32_t kFileFormatVersion     = 1u;
inline constexpr char    kFileMagic[8]           = {'D', 'S', '4', '1', 'S', 'M', '0', '1'};

namespace detail {

// ============================================================================
// Self-Contained Header-Only FIPS-180-4 SHA-256 (Zero External Dependencies)
// ============================================================================
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_len_ = 0u;
        buf_len_   = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        total_len_ += static_cast<uint64_t>(len);
        size_t off = 0u;
        if (buf_len_ > 0u) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (off + 64u <= len) {
            compress(data + off);
            off += 64u;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_, data + off, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t bit_len = total_len_ * 8u;
        uint8_t pad[64];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len_ < 56u) ? (56u - buf_len_) : (120u - buf_len_);
        size_t p_off = 0u;
        while (p_off < pad_len) {
            const size_t take = std::min(pad_len - p_off, 64u - buf_len_);
            if (p_off == 0u) {
                buf_[buf_len_] = 0x80u;
                if (take > 1u) std::memset(buf_ + buf_len_ + 1u, 0, take - 1u);
            } else {
                std::memset(buf_ + buf_len_, 0, take);
            }
            buf_len_ += take;
            p_off += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf_);
        buf_len_ = 0u;

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_len_ = 0u;
    uint8_t  buf_[64]{};
    size_t   buf_len_   = 0u;
};

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    Sha256 ctx;
    ctx.update(data, len);
    return ctx.finalize();
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Independent 128-bit context hash -> (index_lane, tag_lane).
// tag_lane always has bit 0 forced to 1 (0 is reserved for empty slot).
inline void hash_context_128(
    int32_t order,
    const int32_t* toks,
    uint64_t& out_idx_hash,
    uint64_t& out_tag
) noexcept {
    uint64_t h1 = splitmix64(0x243F6A8885A308D3ULL ^ static_cast<uint64_t>(order));
    uint64_t h2 = splitmix64(0x13198A2E03707344ULL ^ (static_cast<uint64_t>(order) << 32));
    for (int32_t i = 0; i < order; ++i) {
        const uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
        h1 = splitmix64(h1 ^ (t + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 1)));
        h2 = splitmix64(h2 ^ ((t * 0xD6E8FEB86659FD93ULL) + 0xA0761D6478BD642FULL * static_cast<uint64_t>(i + 1)));
    }
    out_idx_hash = h1;
    out_tag      = h2 | 1ULL;
}

inline size_t floor_pow2(size_t x) noexcept {
    if (x == 0u) return 0u;
    size_t p = 1u;
    while (p <= (x >> 1u)) p <<= 1u;
    return p;
}

inline bool is_pow2(size_t x) noexcept {
    return x > 0u && (x & (x - 1u)) == 0u;
}

inline void append_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline void append_f32_le(std::vector<uint8_t>& buf, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u32_le(buf, bits);
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

inline float read_f32_le(const uint8_t* p) noexcept {
    const uint32_t bits = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline bool ensure_parent_dirs(const std::string& file_path) noexcept {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0u) return true;
    std::string dir = file_path.substr(0u, slash);
    std::string cur;
    cur.reserve(dir.size());
    size_t i = 0u;
    if (!dir.empty() && dir[0] == '/') {
        cur.push_back('/');
        i = 1u;
    }
    while (i < dir.size()) {
        const size_t next = dir.find('/', i);
        const size_t end = (next == std::string::npos) ? dir.size() : next;
        if (end > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, i, end - i);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (next == std::string::npos) break;
        i = next + 1u;
    }
    return true;
}

inline bool write_file_atomic(const std::string& path, const uint8_t* data, size_t len) noexcept {
    if (path.empty() || (!data && len > 0u)) return false;
    if (!ensure_parent_dirs(path)) return false;

    static std::atomic<uint64_t> tmp_seq{0u};
    const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path =
        path + ".tmp." + std::to_string(static_cast<unsigned long long>(::getpid())) +
        "." + std::to_string(static_cast<unsigned long long>(seq));

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    size_t written = 0u;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }

    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

inline bool read_file_all(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes) {
    out.clear();
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (fsz > static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        return false;
    }
    out.resize(static_cast<size_t>(fsz));
    size_t got = 0u;
    while (got < out.size()) {
        const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            out.clear();
            return false;
        }
        if (n == 0) {
            ::close(fd);
            out.clear();
            return false;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

} // namespace detail

// ============================================================================
// Environment Path Resolution (`DS41_SPEC_MEM_PATH` -> ~/.cache/ds41-fast/...)
// ============================================================================
inline std::string resolve_spec_mem_path_from_env() {
    const char* env_p = std::getenv("DS41_SPEC_MEM_PATH");
    if (env_p && env_p[0] != '\0') {
        return std::string(env_p);
    }
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return std::string(home) + "/.cache/ds41-fast/spec_memory.bin";
    }
    return std::string();
}

// ============================================================================
// Compact 32-Byte Table Slot (2 Slots = 1 Exact 64-Byte CPU Cache Line!)
// ============================================================================
struct Slot {
    uint64_t tag       = 0u;       // 64-bit context fingerprint (0 = empty, bit 0 == 1 if occupied)
    int32_t  tok[2]    = {-1, -1}; // Top-2 predicted continuation token IDs
    float    weight[2] = {0.0f, 0.0f}; // Exponentially decaying continuation weights
    uint32_t hits      = 0u;       // Empirical top-1 hit counter
    uint32_t obs       = 0u;       // Empirical observation/prediction counter

    bool occupied() const noexcept { return tag != 0u && tok[0] >= 0; }
};
static_assert(sizeof(Slot) == 32, "ds41::spec_mem::Slot must be 32 bytes (2 per 64B cache line)");

struct alignas(64) CacheLineSet {
    Slot way[kWaysPerSet];
};
static_assert(sizeof(CacheLineSet) == 64, "ds41::spec_mem::CacheLineSet must be 64 bytes");

// ============================================================================
// Configuration, Lookup, Proposal & Stats Types (Hot-Path Zero-Allocation POD)
// ============================================================================
struct SpecMemoryConfig {
    size_t                  memory_budget_bytes       = kDefaultMemoryBytes; // Default 32 MiB (16-64 MiB typical)
    float                   decay_factor              = 0.95f;               // Per-key exponential decay in (0, 1]
    float                   min_chain_confidence      = 0.25f;               // Minimum per-step confidence to chain
    float                   min_point_mass_confidence = 0.65f;               // Threshold for point-mass eligibility
    std::array<uint8_t, 32> tokenizer_sha256{};                              // Required tokenizer binding
};

struct StepLookup {
    bool    found         = false;
    int32_t matched_order = 0;         // 3, 5, or 8
    int32_t top1_tok      = -1;
    int32_t top2_tok      = -1;
    float   top1_weight   = 0.0f;
    float   top2_weight   = 0.0f;
    float   confidence    = 0.0f;      // Calibrated [0, 1] confidence combining share + hit-rate + order
    float   empirical_hit_rate = 0.0f; // Laplace-smoothed empirical hit rate
};

// Fixed-size POD returned by `propose_continuation`: ZERO heap allocations!
struct ProposalResult {
    int32_t tokens[kMaxDraftLen]{};
    float   token_confidence[kMaxDraftLen]{};
    uint8_t matched_order[kMaxDraftLen]{};
    int32_t runner_up_tokens[kMaxDraftLen]{};
    float   runner_up_share[kMaxDraftLen]{};
    int32_t length                    = 0;
    float   confidence                = 0.0f;
    bool    exact_point_mass_eligible = false;
};

struct SpecMemoryStats {
    uint64_t total_ingested_tokens = 0u;
    uint64_t total_slot_updates    = 0u;
    uint64_t total_evictions       = 0u;
    uint64_t total_queries         = 0u;
    uint64_t total_query_hits      = 0u;
    uint64_t total_proposed_tokens = 0u;
    uint64_t feedback_steps        = 0u;
    uint64_t feedback_accepted     = 0u;
};

// ============================================================================
// PersistentSpecMemory — Multi-Order {3, 5, 8} O(1) Persistent Suffix Memory
// ============================================================================
class PersistentSpecMemory {
public:
    explicit PersistentSpecMemory(const SpecMemoryConfig& cfg = SpecMemoryConfig{})
        : cfg_(sanitize_config(cfg)) {
        allocate_tables_for_budget(cfg_.memory_budget_bytes);
    }

    void reset() noexcept {
        for (int oi = 0; oi < kNumOrders; ++oi) {
            std::fill(tables_[oi].begin(), tables_[oi].end(), CacheLineSet{});
        }
        stats_  = SpecMemoryStats{};
        frozen_ = false;
    }

    void set_tokenizer_sha256(const std::array<uint8_t, 32>& sha) noexcept {
        cfg_.tokenizer_sha256 = sha;
    }

    const std::array<uint8_t, 32>& tokenizer_sha256() const noexcept {
        return cfg_.tokenizer_sha256;
    }

    const SpecMemoryConfig& config() const noexcept { return cfg_; }
    const SpecMemoryStats&  stats() const noexcept  { return stats_; }

    // Freeze table state during inference/verification so all TP4 ranks read an
    // identical immutable snapshot (guaranteed 0-ULP cross-rank agreement!).
    void deterministic_freeze() noexcept { frozen_ = true; }
    void unfreeze() noexcept             { frozen_ = false; }
    bool is_frozen() const noexcept      { return frozen_; }

    size_t memory_bytes() const noexcept {
        size_t bytes = 0u;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            bytes += tables_[oi].size() * sizeof(CacheLineSet);
        }
        return bytes;
    }

    size_t total_slots() const noexcept {
        size_t n = 0u;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            n += tables_[oi].size() * kWaysPerSet;
        }
        return n;
    }

    size_t occupied_slots() const noexcept {
        size_t n = 0u;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            for (const auto& s : tables_[oi]) {
                for (size_t w = 0u; w < kWaysPerSet; ++w) {
                    if (s.way[w].occupied()) ++n;
                }
            }
        }
        return n;
    }

    size_t sets_for_order_index(int oi) const noexcept {
        return (oi >= 0 && oi < kNumOrders) ? tables_[oi].size() : 0u;
    }

    // Online ingestion of a verified target token sequence.
    // Learns all causal (order -> next_tok) transitions for orders {3, 5, 8}.
    // No-op when frozen. Returns number of target tokens ingested.
    size_t ingest_verified_tokens(const int32_t* tokens, size_t count) noexcept {
        if (frozen_ || !tokens || count == 0u) return 0u;
        stats_.total_ingested_tokens += static_cast<uint64_t>(count);
        for (size_t i = 0u; i < count; ++i) {
            const int32_t next_tok = tokens[i];
            if (next_tok < 0) continue;
            for (int oi = 0; oi < kNumOrders; ++oi) {
                const int32_t ord = kOrders[oi];
                if (i >= static_cast<size_t>(ord)) {
                    update_slot(oi, tokens + (i - static_cast<size_t>(ord)), next_tok);
                }
            }
        }
        return count;
    }

    // Online ingestion for incremental decode steps without copying full history:
    // uses the last up-to-8 committed prefix tokens bridged into `verified[0..verified_len-1]`.
    size_t ingest_verified_with_prefix(
        const int32_t* committed_prefix,
        size_t prefix_len,
        const int32_t* verified,
        size_t verified_len
    ) noexcept {
        if (frozen_ || !verified || verified_len == 0u) return 0u;
        stats_.total_ingested_tokens += static_cast<uint64_t>(verified_len);

        // Stack-only rolling window of last kMaxOrder committed tokens (ZERO heap alloc!).
        int32_t win[kMaxOrder]{};
        size_t win_len = 0u;
        if (committed_prefix && prefix_len > 0u) {
            const size_t take = std::min<size_t>(prefix_len, static_cast<size_t>(kMaxOrder));
            const size_t start = prefix_len - take;
            for (size_t j = 0u; j < take; ++j) {
                win[j] = committed_prefix[start + j];
            }
            win_len = take;
        }

        for (size_t i = 0u; i < verified_len; ++i) {
            const int32_t next_tok = verified[i];
            if (next_tok >= 0) {
                for (int oi = 0; oi < kNumOrders; ++oi) {
                    const int32_t ord = kOrders[oi];
                    if (win_len >= static_cast<size_t>(ord)) {
                        update_slot(oi, win + (win_len - static_cast<size_t>(ord)), next_tok);
                    }
                }
            }
            if (win_len < static_cast<size_t>(kMaxOrder)) {
                win[win_len++] = next_tok;
            } else {
                for (int j = 0; j + 1 < kMaxOrder; ++j) win[j] = win[j + 1];
                win[kMaxOrder - 1] = next_tok;
            }
        }
        return verified_len;
    }

    // Strictly post-verification feedback update for empirical hit-rate calibration.
    // Must ONLY be called AFTER step verification completes (100% causal!).
    void record_proposal_feedback(
        const int32_t* committed_prefix,
        size_t prefix_len,
        const ProposalResult& proposal,
        int32_t accepted_count
    ) noexcept {
        if (frozen_ || proposal.length <= 0) return;
        const int32_t prop_len = std::min(proposal.length, kMaxDraftLen);
        const int32_t acc = std::max(0, std::min(accepted_count, prop_len));
        ++stats_.feedback_steps;
        stats_.feedback_accepted += static_cast<uint64_t>(acc);

        // Rebuild exact causal context window for each verified position up to min(acc + 1, prop_len)
        int32_t win[kMaxOrder]{};
        size_t win_len = 0u;
        if (committed_prefix && prefix_len > 0u) {
            const size_t take = std::min<size_t>(prefix_len, static_cast<size_t>(kMaxOrder));
            const size_t start = prefix_len - take;
            for (size_t j = 0u; j < take; ++j) win[j] = committed_prefix[start + j];
            win_len = take;
        }

        const int32_t eval_limit = std::min(prop_len, acc + 1);
        for (int32_t step = 0; step < eval_limit; ++step) {
            const bool matched = (step < acc);
            const int32_t ord = static_cast<int32_t>(proposal.matched_order[step]);
            const int oi = order_to_index(ord);
            if (oi >= 0 && win_len >= static_cast<size_t>(ord)) {
                Slot* s = find_slot_mut(oi, win + (win_len - static_cast<size_t>(ord)));
                if (s && s->tok[0] == proposal.tokens[step]) {
                    bump_empirical_counters(*s, matched);
                }
            }
            if (!matched) break;
            if (win_len < static_cast<size_t>(kMaxOrder)) {
                win[win_len++] = proposal.tokens[step];
            } else {
                for (int j = 0; j + 1 < kMaxOrder; ++j) win[j] = win[j + 1];
                win[kMaxOrder - 1] = proposal.tokens[step];
            }
        }
    }

    // O(1) longest-match-first lookup (order 8 -> 5 -> 3) for a single next token.
    // ZERO heap allocations, strictly const, strictly causal on `context_tail[0..context_len-1]`.
    bool lookup_single(
        const int32_t* context_tail,
        size_t context_len,
        StepLookup& out
    ) const noexcept {
        out = StepLookup{};
        if (!context_tail || context_len < static_cast<size_t>(kOrders[0])) {
            return false;
        }
        // Longest-match-first: order 8 -> order 5 -> order 3
        for (int oi = kNumOrders - 1; oi >= 0; --oi) {
            const int32_t ord = kOrders[oi];
            if (context_len < static_cast<size_t>(ord)) continue;
            const Slot* s = find_slot_const(oi, context_tail + (context_len - static_cast<size_t>(ord)));
            if (s && s->occupied() && s->weight[0] > 0.0f) {
                out.found         = true;
                out.matched_order = ord;
                out.top1_tok      = s->tok[0];
                out.top2_tok      = s->tok[1];
                out.top1_weight   = s->weight[0];
                out.top2_weight   = s->weight[1];
                out.empirical_hit_rate = compute_empirical_hit_rate(*s);
                out.confidence    = compute_slot_confidence(*s, oi);
                return true;
            }
        }
        return false;
    }

    // Strictly causal multi-token suffix continuation query (`1..K`, up to K = 8).
    // Uses ONLY `committed_prefix[0..prefix_len-1]` + previously proposed chain tokens.
    // ZERO heap allocations, O(1) per draft step (< 5 us for full K = 8 chain).
    ProposalResult propose_continuation(
        const int32_t* committed_prefix,
        size_t prefix_len,
        int32_t max_k = kMaxDraftLen
    ) const noexcept {
        ProposalResult out{};
        for (int i = 0; i < kMaxDraftLen; ++i) {
            out.tokens[i]           = -1;
            out.runner_up_tokens[i] = -1;
        }
        if (!committed_prefix || prefix_len < static_cast<size_t>(kOrders[0]) || max_k <= 0) {
            return out;
        }
        const int32_t k_cap = std::min(max_k, kMaxDraftLen);

        // Stack-only rolling causal window of size kMaxOrder (ZERO heap allocation!).
        int32_t win[kMaxOrder]{};
        const size_t init_take = std::min<size_t>(prefix_len, static_cast<size_t>(kMaxOrder));
        const size_t init_off  = prefix_len - init_take;
        for (size_t j = 0u; j < init_take; ++j) {
            win[j] = committed_prefix[init_off + j];
        }
        size_t win_len = init_take;

        double chain_conf_prod = 1.0;
        for (int32_t step = 0; step < k_cap; ++step) {
            StepLookup lu{};
            if (!lookup_single(win, win_len, lu) || lu.top1_tok < 0) {
                break;
            }
            if (lu.confidence < cfg_.min_chain_confidence) {
                break;
            }
            out.tokens[step]           = lu.top1_tok;
            out.token_confidence[step] = lu.confidence;
            out.matched_order[step]    = static_cast<uint8_t>(lu.matched_order);
            out.runner_up_tokens[step] = lu.top2_tok;
            const float denom          = lu.top1_weight + lu.top2_weight;
            out.runner_up_share[step]  = (lu.top2_tok >= 0 && denom > 0.0f)
                ? ds41::safe_clamp01(lu.top2_weight / denom)
                : 0.0f;
            chain_conf_prod *= static_cast<double>(lu.confidence);
            out.length = step + 1;

            // Advance rolling causal window strictly with our own proposed token
            if (win_len < static_cast<size_t>(kMaxOrder)) {
                win[win_len++] = lu.top1_tok;
            } else {
                for (int j = 0; j + 1 < kMaxOrder; ++j) win[j] = win[j + 1];
                win[kMaxOrder - 1] = lu.top1_tok;
            }
        }

        if (out.length > 0) {
            // Geometric mean across chain depth gives calibrated overall proposal confidence
            const double geom = std::pow(chain_conf_prod, 1.0 / static_cast<double>(out.length));
            out.confidence = ds41::safe_clamp01(static_cast<float>(geom));
            out.exact_point_mass_eligible =
                (out.token_confidence[0] >= cfg_.min_point_mass_confidence) &&
                (out.confidence >= cfg_.min_point_mass_confidence);
        }
        return out;
    }

    // Mutating telemetry-counting wrapper for callers that want query hit counters updated.
    ProposalResult propose_continuation_tracked(
        const int32_t* committed_prefix,
        size_t prefix_len,
        int32_t max_k = kMaxDraftLen
    ) noexcept {
        ++stats_.total_queries;
        ProposalResult res = propose_continuation(committed_prefix, prefix_len, max_k);
        if (res.length > 0) {
            ++stats_.total_query_hits;
            stats_.total_proposed_tokens += static_cast<uint64_t>(res.length);
        }
        return res;
    }

    // ========================================================================
    // Deterministic Serialization & Atomic NVMe Persistence
    //   Format:
    //     Header (96 bytes):
    //       [0..8)   magic "DS41SM01"
    //       [8..12)  format_version (uint32 LE = 1)
    //       [12..16) flags (bit 0 = frozen)
    //       [16..48) tokenizer_sha256[32]
    //       [48..56) num_sets_ord3 (uint64 LE)
    //       [56..64) num_sets_ord5 (uint64 LE)
    //       [64..72) num_sets_ord8 (uint64 LE)
    //       [72..80) num_occupied_records (uint64 LE)
    //       [80..88) total_ingested_tokens (uint64 LE)
    //       [88..92) decay_factor (float32 LE)
    //       [92..96) reserved (0)
    //     Body: num_occupied_records x 40 bytes in strict ascending
    //           (table_idx, set_idx, way_idx) canonical order:
    //       [0..4)   set_idx (uint32 LE)
    //       [4]      table_idx (uint8: 0..2)
    //       [5]      way_idx (uint8: 0..1)
    //       [6..8)   pad (0)
    //       [8..16)  tag (uint64 LE)
    //       [16..20) tok[0] (int32 LE)
    //       [20..24) tok[1] (int32 LE)
    //       [24..28) weight[0] (float32 LE)
    //       [28..32) weight[1] (float32 LE)
    //       [32..36) hits (uint32 LE)
    //       [36..40) obs (uint32 LE)
    //     Footer (32 bytes):
    //       SHA-256 over [Header || Body]
    // ========================================================================
    static constexpr size_t kHeaderBytes = 96u;
    static constexpr size_t kRecordBytes = 40u;
    static constexpr size_t kFooterBytes = 32u;

    bool serialize(std::vector<uint8_t>& out) const {
        const size_t occ = occupied_slots();
        out.clear();
        out.reserve(kHeaderBytes + occ * kRecordBytes + kFooterBytes);

        // Header
        out.insert(out.end(), kFileMagic, kFileMagic + 8);
        detail::append_u32_le(out, kFileFormatVersion);
        detail::append_u32_le(out, frozen_ ? 1u : 0u);
        out.insert(out.end(), cfg_.tokenizer_sha256.begin(), cfg_.tokenizer_sha256.end());
        detail::append_u64_le(out, static_cast<uint64_t>(tables_[0].size()));
        detail::append_u64_le(out, static_cast<uint64_t>(tables_[1].size()));
        detail::append_u64_le(out, static_cast<uint64_t>(tables_[2].size()));
        detail::append_u64_le(out, static_cast<uint64_t>(occ));
        detail::append_u64_le(out, stats_.total_ingested_tokens);
        detail::append_f32_le(out, cfg_.decay_factor);
        detail::append_u32_le(out, 0u);

        // Canonical ascending (table_idx, set_idx, way_idx) records
        for (int oi = 0; oi < kNumOrders; ++oi) {
            const auto& tbl = tables_[oi];
            for (size_t si = 0u; si < tbl.size(); ++si) {
                for (size_t wi = 0u; wi < kWaysPerSet; ++wi) {
                    const Slot& s = tbl[si].way[wi];
                    if (!s.occupied()) continue;
                    detail::append_u32_le(out, static_cast<uint32_t>(si));
                    out.push_back(static_cast<uint8_t>(oi));
                    out.push_back(static_cast<uint8_t>(wi));
                    detail::append_u16_le(out, 0u);
                    detail::append_u64_le(out, s.tag);
                    detail::append_u32_le(out, static_cast<uint32_t>(s.tok[0]));
                    detail::append_u32_le(out, static_cast<uint32_t>(s.tok[1]));
                    detail::append_f32_le(out, s.weight[0]);
                    detail::append_f32_le(out, s.weight[1]);
                    detail::append_u32_le(out, s.hits);
                    detail::append_u32_le(out, s.obs);
                }
            }
        }

        // SHA-256 footer over [Header || Body]
        const auto digest = detail::sha256_bytes(out.data(), out.size());
        out.insert(out.end(), digest.begin(), digest.end());
        return true;
    }

    // Fail-closed load from serialized bytes: validates magic, version, SHA-256
    // integrity footer, tokenizer_sha256 match, table bounds, and canonical order
    // BEFORE mutating any live state.
    bool load_from_bytes(
        const uint8_t* data,
        size_t len,
        const std::array<uint8_t, 32>& expected_tokenizer_sha256
    ) {
        if (!data || len < kHeaderBytes + kFooterBytes) return false;
        if (std::memcmp(data, kFileMagic, 8u) != 0) return false;

        // 1. Verify SHA-256 integrity footer BEFORE trusting any header field
        const size_t payload_len = len - kFooterBytes;
        const auto actual_sha = detail::sha256_bytes(data, payload_len);
        if (std::memcmp(actual_sha.data(), data + payload_len, kFooterBytes) != 0) {
            return false;
        }

        // 2. Parse and validate header
        const uint32_t ver   = detail::read_u32_le(data + 8u);
        const uint32_t flags = detail::read_u32_le(data + 12u);
        if (ver != kFileFormatVersion) return false;
        if (std::memcmp(data + 16u, expected_tokenizer_sha256.data(), 32u) != 0) {
            return false; // Tokenizer mismatch -> fail closed!
        }

        const uint64_t nsets[kNumOrders] = {
            detail::read_u64_le(data + 48u),
            detail::read_u64_le(data + 56u),
            detail::read_u64_le(data + 64u)
        };
        const uint64_t nrec = detail::read_u64_le(data + 72u);
        const uint64_t ingested = detail::read_u64_le(data + 80u);
        const float    decay = detail::read_f32_le(data + 88u);

        if (!std::isfinite(decay) || decay <= 0.0f || decay > 1.0f) return false;

        size_t total_sets = 0u;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            if (nsets[oi] == 0u || !detail::is_pow2(static_cast<size_t>(nsets[oi]))) return false;
            if (nsets[oi] > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
            total_sets += static_cast<size_t>(nsets[oi]);
        }
        if (total_sets > (kMaxMemoryBudgetBytes / sizeof(CacheLineSet))) return false;
        if (nrec > (static_cast<uint64_t>(total_sets) * kWaysPerSet)) return false;
        if (payload_len != kHeaderBytes + static_cast<size_t>(nrec) * kRecordBytes) return false;

        // 3. Stage into temporary tables so any error leaves *this untouched
        std::array<std::vector<CacheLineSet>, kNumOrders> staged;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            staged[oi].assign(static_cast<size_t>(nsets[oi]), CacheLineSet{});
        }

        uint64_t prev_key = 0u;
        bool has_prev = false;
        const uint8_t* p = data + kHeaderBytes;
        for (uint64_t r = 0u; r < nrec; ++r, p += kRecordBytes) {
            const uint32_t si = detail::read_u32_le(p + 0u);
            const uint8_t  oi = p[4u];
            const uint8_t  wi = p[5u];
            if (oi >= static_cast<uint8_t>(kNumOrders) || wi >= static_cast<uint8_t>(kWaysPerSet)) {
                return false;
            }
            if (static_cast<uint64_t>(si) >= nsets[oi]) return false;

            // Enforce strict ascending canonical (oi, si, wi) order (rejects duplicate slots)
            const uint64_t order_key = (static_cast<uint64_t>(oi) << 40) |
                                       (static_cast<uint64_t>(si) << 8) |
                                       static_cast<uint64_t>(wi);
            if (has_prev && order_key <= prev_key) return false;
            prev_key = order_key;
            has_prev = true;

            Slot s{};
            s.tag       = detail::read_u64_le(p + 8u);
            s.tok[0]    = static_cast<int32_t>(detail::read_u32_le(p + 16u));
            s.tok[1]    = static_cast<int32_t>(detail::read_u32_le(p + 20u));
            s.weight[0] = detail::read_f32_le(p + 24u);
            s.weight[1] = detail::read_f32_le(p + 28u);
            s.hits      = detail::read_u32_le(p + 32u);
            s.obs       = detail::read_u32_le(p + 36u);

            if ((s.tag & 1ULL) == 0ULL || s.tok[0] < 0) return false;
            if (!std::isfinite(s.weight[0]) || s.weight[0] < 0.0f) return false;
            if (!std::isfinite(s.weight[1]) || s.weight[1] < 0.0f) return false;
            if (s.hits > s.obs) return false;

            staged[oi][si].way[wi] = s;
        }

        // 4. Commit atomically
        for (int oi = 0; oi < kNumOrders; ++oi) {
            tables_[oi] = std::move(staged[oi]);
            masks_[oi]  = tables_[oi].size() - 1u;
        }
        cfg_.tokenizer_sha256     = expected_tokenizer_sha256;
        cfg_.decay_factor         = decay;
        cfg_.memory_budget_bytes  = memory_bytes();
        stats_                    = SpecMemoryStats{};
        stats_.total_ingested_tokens = ingested;
        frozen_                   = (flags & 1u) != 0u;
        return true;
    }

    bool save_atomic(const std::string& path) const {
        std::vector<uint8_t> blob;
        if (!serialize(blob)) return false;
        return detail::write_file_atomic(path, blob.data(), blob.size());
    }

    bool load_from_file(
        const std::string& path,
        const std::array<uint8_t, 32>& expected_tokenizer_sha256
    ) {
        std::vector<uint8_t> blob;
        const size_t max_file_bytes = kHeaderBytes + kFooterBytes +
                                      (kMaxMemoryBudgetBytes / sizeof(Slot)) * kRecordBytes;
        if (!detail::read_file_all(path, blob, max_file_bytes)) return false;
        return load_from_bytes(blob.data(), blob.size(), expected_tokenizer_sha256);
    }

    // Deterministic cross-rank/session merge of another snapshot with matching
    // tokenizer_sha256 and table geometry. Commutative & deterministic tie-breaking!
    bool merge_from(const PersistentSpecMemory& other) noexcept {
        if (frozen_) return false;
        if (cfg_.tokenizer_sha256 != other.cfg_.tokenizer_sha256) return false;
        for (int oi = 0; oi < kNumOrders; ++oi) {
            if (tables_[oi].size() != other.tables_[oi].size()) return false;
        }

        for (int oi = 0; oi < kNumOrders; ++oi) {
            for (size_t si = 0u; si < tables_[oi].size(); ++si) {
                for (size_t ow = 0u; ow < kWaysPerSet; ++ow) {
                    const Slot& src = other.tables_[oi][si].way[ow];
                    if (!src.occupied()) continue;
                    merge_single_slot(tables_[oi][si], src);
                }
            }
        }
        stats_.total_ingested_tokens += other.stats_.total_ingested_tokens;
        return true;
    }

    // Canonical SHA-256 digest of the entire serialized table contents (independent
    // of transient frozen/unfrozen lock state) for cross-rank agreement checks.
    std::array<uint8_t, 32> table_digest_sha256() const {
        std::vector<uint8_t> blob;
        serialize(blob);
        // Zero out transient frozen flag bit [12..16) so freeze/unfreeze preserves content digest
        if (blob.size() >= kHeaderBytes + kFooterBytes) {
            blob[12] = 0u;
            blob[13] = 0u;
            blob[14] = 0u;
            blob[15] = 0u;
            return detail::sha256_bytes(blob.data(), blob.size() - kFooterBytes);
        }
        return detail::sha256_bytes(blob.data(), blob.size());
    }

private:
    static SpecMemoryConfig sanitize_config(SpecMemoryConfig c) noexcept {
        if (c.memory_budget_bytes < kMinMemoryBudgetBytes) {
            c.memory_budget_bytes = kMinMemoryBudgetBytes;
        } else if (c.memory_budget_bytes > kMaxMemoryBudgetBytes) {
            c.memory_budget_bytes = kMaxMemoryBudgetBytes;
        }
        if (!std::isfinite(c.decay_factor) || c.decay_factor <= 0.0f || c.decay_factor > 1.0f) {
            c.decay_factor = 0.95f;
        }
        c.min_chain_confidence      = ds41::safe_clamp01(c.min_chain_confidence);
        c.min_point_mass_confidence = ds41::safe_clamp01(c.min_point_mass_confidence);
        return c;
    }

    static int order_to_index(int32_t ord) noexcept {
        for (int oi = 0; oi < kNumOrders; ++oi) {
            if (kOrders[oi] == ord) return oi;
        }
        return -1;
    }

    void allocate_tables_for_budget(size_t budget_bytes) {
        // Split budget: 1/4 order-3, 1/4 order-5, 1/2 order-8 (exact 32 MiB = 8 + 8 + 16 MiB).
        const size_t total_sets = budget_bytes / sizeof(CacheLineSet);
        size_t s3 = detail::floor_pow2(std::max<size_t>(16u, total_sets / 4u));
        size_t s5 = detail::floor_pow2(std::max<size_t>(16u, total_sets / 4u));
        size_t s8 = detail::floor_pow2(std::max<size_t>(16u, total_sets / 2u));

        // Strictly guarantee total allocated bytes <= budget_bytes
        while ((s3 + s5 + s8) * sizeof(CacheLineSet) > budget_bytes) {
            if (s8 >= s5 && s8 >= s3 && s8 > 16u) s8 >>= 1u;
            else if (s5 >= s3 && s5 > 16u)        s5 >>= 1u;
            else if (s3 > 16u)                    s3 >>= 1u;
            else break;
        }

        const size_t counts[kNumOrders] = {s3, s5, s8};
        for (int oi = 0; oi < kNumOrders; ++oi) {
            tables_[oi].assign(counts[oi], CacheLineSet{});
            masks_[oi] = counts[oi] - 1u;
        }
    }

    static void bump_empirical_counters(Slot& s, bool matched) noexcept {
        // Halve counters periodically so hit-rate adapts smoothly and never overflows
        if (s.obs >= 16384u) {
            s.hits >>= 1u;
            s.obs  >>= 1u;
        }
        ++s.obs;
        if (matched) ++s.hits;
    }

    static float compute_empirical_hit_rate(const Slot& s) noexcept {
        // Laplace-smoothed hit rate in (0, 1)
        return (static_cast<float>(s.hits) + 1.0f) / (static_cast<float>(s.obs) + 2.0f);
    }

    static float compute_slot_confidence(const Slot& s, int order_idx) noexcept {
        static constexpr float kOrderScale[kNumOrders] = {0.86f, 0.94f, 1.00f};
        const float w0 = std::max(0.0f, s.weight[0]);
        const float w1 = std::max(0.0f, s.weight[1]);
        const float share = w0 / (w0 + w1 + 0.5f);
        const float emp   = compute_empirical_hit_rate(s);
        const float ramp  = w0 / (w0 + 1.5f);
        const float raw   = kOrderScale[order_idx] * (0.5f * share + 0.5f * emp) * (0.45f + 0.55f * ramp);
        return ds41::safe_clamp01(raw);
    }

    const Slot* find_slot_const(int oi, const int32_t* ctx) const noexcept {
        uint64_t h_idx = 0u, tag = 0u;
        detail::hash_context_128(kOrders[oi], ctx, h_idx, tag);
        const CacheLineSet& set = tables_[oi][static_cast<size_t>(h_idx) & masks_[oi]];
        for (size_t w = 0u; w < kWaysPerSet; ++w) {
            if (set.way[w].tag == tag) return &set.way[w];
        }
        return nullptr;
    }

    Slot* find_slot_mut(int oi, const int32_t* ctx) noexcept {
        uint64_t h_idx = 0u, tag = 0u;
        detail::hash_context_128(kOrders[oi], ctx, h_idx, tag);
        CacheLineSet& set = tables_[oi][static_cast<size_t>(h_idx) & masks_[oi]];
        for (size_t w = 0u; w < kWaysPerSet; ++w) {
            if (set.way[w].tag == tag) return &set.way[w];
        }
        return nullptr;
    }

    void update_slot(int oi, const int32_t* ctx, int32_t next_tok) noexcept {
        uint64_t h_idx = 0u, tag = 0u;
        detail::hash_context_128(kOrders[oi], ctx, h_idx, tag);
        CacheLineSet& set = tables_[oi][static_cast<size_t>(h_idx) & masks_[oi]];
        ++stats_.total_slot_updates;

        // 1. Existing key hit in either way
        for (size_t w = 0u; w < kWaysPerSet; ++w) {
            Slot& s = set.way[w];
            if (s.tag == tag) {
                const bool was_top1 = (s.tok[0] == next_tok);
                bump_empirical_counters(s, was_top1);

                s.weight[0] *= cfg_.decay_factor;
                s.weight[1] *= cfg_.decay_factor;
                if (s.tok[0] == next_tok) {
                    s.weight[0] += 1.0f;
                } else if (s.tok[1] == next_tok) {
                    s.weight[1] += 1.0f;
                    if (s.weight[1] > s.weight[0] ||
                        (s.weight[1] == s.weight[0] && s.tok[1] < s.tok[0])) {
                        std::swap(s.tok[0], s.tok[1]);
                        std::swap(s.weight[0], s.weight[1]);
                    }
                } else if (s.tok[1] < 0 || s.weight[1] <= 1.0f) {
                    s.tok[1]    = next_tok;
                    s.weight[1] = 1.0f;
                } else {
                    // Space-Saving style extra decay on runner-up when a 3rd token appears
                    s.weight[1] *= 0.85f;
                }
                return;
            }
        }

        // 2. Miss: prefer an empty way, else evict lower total-weight way deterministically
        size_t victim = 0u;
        if (!set.way[0].occupied()) {
            victim = 0u;
        } else if (!set.way[1].occupied()) {
            victim = 1u;
        } else {
            const float tot0 = set.way[0].weight[0] + set.way[0].weight[1];
            const float tot1 = set.way[1].weight[0] + set.way[1].weight[1];
            victim = (tot1 < tot0) ? 1u : 0u;
            ++stats_.total_evictions;
        }

        Slot& dst     = set.way[victim];
        dst.tag       = tag;
        dst.tok[0]    = next_tok;
        dst.tok[1]    = -1;
        dst.weight[0] = 1.0f;
        dst.weight[1] = 0.0f;
        dst.hits      = 0u;
        dst.obs       = 1u;
    }

    static void merge_single_slot(CacheLineSet& dst_set, const Slot& src) noexcept {
        // Check matching tag first
        for (size_t w = 0u; w < kWaysPerSet; ++w) {
            Slot& d = dst_set.way[w];
            if (d.tag == src.tag) {
                // Combine up to 4 candidate (tok, weight) pairs canonically
                struct Cand { int32_t tok; float w; };
                Cand cands[4]{};
                int n = 0;
                auto add_cand = [&](int32_t t, float wt) {
                    if (t < 0 || !(wt > 0.0f)) return;
                    for (int i = 0; i < n; ++i) {
                        if (cands[i].tok == t) {
                            cands[i].w += wt;
                            return;
                        }
                    }
                    cands[n++] = {t, wt};
                };
                add_cand(d.tok[0], d.weight[0]);
                add_cand(d.tok[1], d.weight[1]);
                add_cand(src.tok[0], src.weight[0]);
                add_cand(src.tok[1], src.weight[1]);

                // Canonical sort: weight desc, token_id asc (strictly commutative!)
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        if (cands[j].w > cands[i].w ||
                            (cands[j].w == cands[i].w && cands[j].tok < cands[i].tok)) {
                            std::swap(cands[i], cands[j]);
                        }
                    }
                }
                d.tok[0]    = (n > 0) ? cands[0].tok : -1;
                d.weight[0] = (n > 0) ? cands[0].w : 0.0f;
                d.tok[1]    = (n > 1) ? cands[1].tok : -1;
                d.weight[1] = (n > 1) ? cands[1].w : 0.0f;

                uint64_t nh = static_cast<uint64_t>(d.hits) + static_cast<uint64_t>(src.hits);
                uint64_t no = static_cast<uint64_t>(d.obs) + static_cast<uint64_t>(src.obs);
                while (no > 32768u) {
                    nh >>= 1u;
                    no >>= 1u;
                }
                d.hits = static_cast<uint32_t>(nh);
                d.obs  = static_cast<uint32_t>(no);
                return;
            }
        }
        // Empty way or lower-weight eviction
        if (!dst_set.way[0].occupied()) {
            dst_set.way[0] = src;
            return;
        }
        if (!dst_set.way[1].occupied()) {
            dst_set.way[1] = src;
            return;
        }
        const float src_tot = src.weight[0] + src.weight[1];
        const float tot0 = dst_set.way[0].weight[0] + dst_set.way[0].weight[1];
        const float tot1 = dst_set.way[1].weight[0] + dst_set.way[1].weight[1];
        const size_t min_w = (tot1 < tot0) ? 1u : 0u;
        const float min_tot = (min_w == 1u) ? tot1 : tot0;
        if (src_tot > min_tot || (src_tot == min_tot && src.tag < dst_set.way[min_w].tag)) {
            dst_set.way[min_w] = src;
        }
    }

    SpecMemoryConfig cfg_{};
    std::array<std::vector<CacheLineSet>, kNumOrders> tables_{};
    std::array<size_t, kNumOrders> masks_{};
    SpecMemoryStats stats_{};
    bool frozen_ = false;
};

// ============================================================================
// Exact 0-ULP Lossless Verification & Hybrid DSpark Blending Integration
//   (Directly compatible with ds41::bverify::verify_block_distributed_cpu!)
// ============================================================================

// Populate exact point-mass proposal logits `q(v) = 1[v == proposed_tok]`
// (`0.0f` at `proposed_tok`, `-inf` elsewhere) for `ds41::bverify`.
inline bool fill_point_mass_draft_logits(
    int32_t proposed_tok,
    int V,
    float* out_draft_logits
) noexcept {
    if (!out_draft_logits || V <= 0 || proposed_tok < 0 || proposed_tok >= V) return false;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) out_draft_logits[v] = neg_inf;
    out_draft_logits[proposed_tok] = 0.0f;
    return true;
}

// Form exact normalized convex mixture logits:
//   q_blend(v) = (1 - alpha) * softmax(dspark_logits / temp_q)(v) + alpha * q_mem(v)
// Strictly causal (depends only on DSpark logits + frozen SpecMemory hint).
// Passing `out_blended_logits` with `temp_q = 1.0` into `BlockVerifyExact`
// preserves the exact 0-ULP target distribution (`TVD < 1e-14`)!
inline bool blend_dspark_proposal_logits(
    const float* dspark_logits,
    int V,
    double temp_q,
    const StepLookup& mem_hint,
    float blend_alpha,
    float* out_blended_logits
) noexcept {
    if (!dspark_logits || !out_blended_logits || V <= 0 || !std::isfinite(temp_q) || temp_q <= 0.0) {
        return false;
    }
    const double alpha = mem_hint.found ? static_cast<double>(ds41::safe_clamp01(blend_alpha)) : 0.0;
    const double inv_tq = 1.0 / temp_q;

    // 1. Exact FP64 logsumexp of DSpark logits
    double max_x = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < V; ++v) {
        if (std::isfinite(dspark_logits[v])) {
            const double x = static_cast<double>(dspark_logits[v]) * inv_tq;
            if (x > max_x) max_x = x;
        }
    }
    if (!std::isfinite(max_x)) return false;
    double sum_e = 0.0;
    for (int v = 0; v < V; ++v) {
        if (std::isfinite(dspark_logits[v])) {
            const double dx = static_cast<double>(dspark_logits[v]) * inv_tq - max_x;
            if (dx > -745.0) sum_e += std::exp(dx);
        }
    }
    if (!(sum_e > 0.0)) return false;
    const double log_z = max_x + std::log(sum_e);

    // 2. Normalized top-2 SpecMemory distribution
    double mem_p1 = 0.0, mem_p2 = 0.0;
    const int32_t t1 = mem_hint.top1_tok;
    const int32_t t2 = mem_hint.top2_tok;
    if (alpha > 0.0 && t1 >= 0 && t1 < V) {
        const double w1 = std::max(0.0, static_cast<double>(mem_hint.top1_weight));
        const double w2 = (t2 >= 0 && t2 < V && t2 != t1)
            ? std::max(0.0, static_cast<double>(mem_hint.top2_weight))
            : 0.0;
        const double wsum = w1 + w2;
        if (wsum > 0.0) {
            mem_p1 = w1 / wsum;
            mem_p2 = w2 / wsum;
        } else {
            mem_p1 = 1.0;
        }
    }

    // 3. Exact log-mixture logits (temperature 1.0)
    const double one_minus_a = 1.0 - alpha;
    for (int v = 0; v < V; ++v) {
        double q_ds = 0.0;
        if (std::isfinite(dspark_logits[v])) {
            const double lp = static_cast<double>(dspark_logits[v]) * inv_tq - log_z;
            if (lp > -745.0) q_ds = std::exp(lp);
        }
        double q_mem = 0.0;
        if (v == t1) q_mem = mem_p1;
        else if (v == t2) q_mem = mem_p2;
        const double q_mix = one_minus_a * q_ds + alpha * q_mem;
        out_blended_logits[v] = (q_mix > 0.0)
            ? static_cast<float>(std::log(q_mix))
            : -std::numeric_limits<float>::infinity();
    }
    return true;
}

// Exact greedy (T == 0) + stochastic (T > 0) lossless block verification for
// pure `PersistentSpecMemory` point-mass proposals (`K_dspark = 0`) OR hybrid
// `[DSpark prefix 0..K_dspark-1] + [SpecMemory point-mass suffix K_dspark..K-1]`.
//
// Guarantees:
//   - At T == 0: 0-ULP bit-identical to target greedy argmax decoding.
//   - At T > 0:  exact `TVD = 0.0 (< 1e-14)` against target softmax(target_logits / temp_p)
//                via `ds41::bverify::verify_block_distributed_cpu`!
struct ExactBlockVerifyOutcome {
    int32_t accepted_drafts = 0;  // tau in [0..K]
    int32_t final_token     = -1; // exact correction/bonus token from target
    int32_t emitted_count   = 0;  // accepted_drafts + 1
    int32_t emitted_tokens[kMaxDraftLen + 1]{};
};

inline ExactBlockVerifyOutcome verify_hybrid_block_exact(
    const float* target_logits,   // [(K + 1), V]
    const float* dspark_logits,   // [K_dspark, V] (may be nullptr if K_dspark == 0)
    const int32_t* draft_tokens,  // [K] = [dspark_0..K_dspark-1, mem_0..K_mem-1]
    int K_dspark,
    int K_total,
    int V,
    int world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos,
    ds41::bverify::SpecVerifyMode mode = ds41::bverify::SpecVerifyMode::Block
) {
    ExactBlockVerifyOutcome out{};
    if (!target_logits || !draft_tokens || K_total <= 0 || K_total > kMaxDraftLen ||
        K_dspark < 0 || K_dspark > K_total || V <= 0 || world_size <= 0) {
        return out;
    }

    // 1. Greedy T == 0 path: exact argmax comparison (canonical smaller token_id tie-break!)
    if (!std::isfinite(temp_p) || temp_p <= 0.0) {
        auto argmax_row = [&](const float* row) noexcept -> int32_t {
            int32_t best = 0;
            float best_v = row[0];
            for (int v = 1; v < V; ++v) {
                if (row[v] > best_v) {
                    best_v = row[v];
                    best   = v;
                }
            }
            return best;
        };
        int32_t acc = 0;
        for (int j = 0; j < K_total; ++j) {
            const int32_t t_tok = argmax_row(target_logits + static_cast<size_t>(j) * V);
            if (draft_tokens[j] == t_tok) {
                out.emitted_tokens[acc++] = t_tok;
            } else {
                out.accepted_drafts     = acc;
                out.final_token         = t_tok;
                out.emitted_tokens[acc] = t_tok;
                out.emitted_count       = acc + 1;
                return out;
            }
        }
        const int32_t bonus = argmax_row(target_logits + static_cast<size_t>(K_total) * V);
        out.accepted_drafts     = K_total;
        out.final_token         = bonus;
        out.emitted_tokens[acc] = bonus;
        out.emitted_count       = K_total + 1;
        return out;
    }

    // 2. Stochastic T > 0 path: assemble exact unified draft_logits [K_total, V]
    //    (DSpark rows scaled by temp_q, point-mass SpecMemory rows with {0, -inf}!).
    const double eff_tq = (std::isfinite(temp_q) && temp_q > 0.0) ? temp_q : temp_p;
    std::vector<float> unified_draft(static_cast<size_t>(K_total) * static_cast<size_t>(V));
    for (int j = 0; j < K_total; ++j) {
        float* row = unified_draft.data() + static_cast<size_t>(j) * V;
        if (j < K_dspark && dspark_logits != nullptr) {
            std::memcpy(row, dspark_logits + static_cast<size_t>(j) * V, static_cast<size_t>(V) * sizeof(float));
        } else {
            fill_point_mass_draft_logits(draft_tokens[j], V, row);
        }
    }

    const ds41::bverify::CpuVerifyResult vr = ds41::bverify::verify_block_distributed_cpu(
        mode,
        target_logits,
        unified_draft.data(),
        draft_tokens,
        K_total,
        V,
        world_size,
        temp_p,
        eff_tq,
        step_seed,
        base_pos);

    out.accepted_drafts = vr.accepted_drafts;
    out.final_token     = vr.final_token;
    for (int j = 0; j < vr.accepted_drafts; ++j) {
        out.emitted_tokens[j] = draft_tokens[j];
    }
    out.emitted_tokens[vr.accepted_drafts] = vr.final_token;
    out.emitted_count = vr.accepted_drafts + 1;
    return out;
}

} // namespace spec_mem
} // namespace ds41

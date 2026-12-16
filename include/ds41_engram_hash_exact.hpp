#pragma once

#include "ds41_config.h"
#include "ds41_engram_prewarm.hpp"  // existing host SHA-256

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace ds41::engram {

// Mirrors pack/export_engram_hash_1214.py. Fixed little-endian v1 format.
// Read directly into one allocation. No per-token allocation, PRNG or division
// by shard size. Row IDs are global and must be routed after hashing.
class ExactHash {
    static constexpr int kRows = (kEngramMaxNgram - 1) * kEngramHeads;
    struct Metadata {
        char magic[8];
        uint32_t version, vocab, compressed_vocab, compressed_pad_id, layers[2];
        uint64_t multipliers[2][kEngramMaxNgram];
        uint32_t primes[2][kRows], offsets[2][kRows];
        uint32_t token_map[kVocabSize];
        std::array<uint8_t, 32> sha256;
    };
    static_assert(offsetof(Metadata, multipliers) == 32);
    static_assert(offsetof(Metadata, token_map) == 480);
    static_assert(sizeof(Metadata) == 517632 && sizeof(Metadata) < 1000000);

    std::unique_ptr<Metadata> meta_;
    bool legacy_ = false;

    static const char* validate(const Metadata& m) noexcept {
        if (std::memcmp(m.magic, "DS41EGH1", 8) || m.version != 1 ||
            m.vocab != kVocabSize || m.compressed_vocab != kEngramCompressedVocab ||
            m.layers[0] != kEngramLayers[0] || m.layers[1] != kEngramLayers[1])
            return "invalid 1214 Engram metadata header";
        const auto* bytes = reinterpret_cast<const uint8_t*>(&m);
        using engram_pw::detail::sha256_bytes;
        if (sha256_bytes(bytes, offsetof(Metadata, sha256)) != m.sha256)
            return "Engram metadata SHA-256 mismatch";
        // Pin the tokenizer-independent teacher tables as well. This rejects
        // re-signed legacy multipliers, zero divisors and invalid row ranges.
        constexpr std::array<uint8_t, 32> expected = {
            0x0c,0x54,0x26,0xa3,0x03,0x05,0xe3,0x9b,0x18,0xb2,0x03,0x24,0x89,0xa7,0x33,0x54,
            0xda,0x3c,0x40,0x3f,0x03,0xe4,0xcb,0x59,0xa7,0xe3,0x66,0xae,0x42,0x4f,0xf3,0x6a
        };
        constexpr size_t start = offsetof(Metadata, multipliers);
        if (sha256_bytes(bytes + start, offsetof(Metadata, token_map) - start) != expected)
            return "Engram tables differ from 1214 teacher";
        if (m.compressed_pad_id != m.token_map[kEngramPadTokenId])
            return "invalid compressed Engram pad ID";
        uint32_t next = 0;
        for (uint32_t id : m.token_map) {
            if (id > next) return "noncanonical compressed Engram token map";
            if (id == next) ++next;
        }
        return next == kEngramCompressedVocab ? nullptr : "invalid compressed Engram vocabulary size";
    }

public:
    static constexpr const char* kFilename = "engram_hash_meta_1214.bin";

    // Call once before starting workers. Only an absent file can select the
    // caller's legacy implementation. Never downgrade malformed metadata.
    [[nodiscard]] bool load(const std::string& path, std::string& error) {
        meta_.reset();
        legacy_ = false;
        error.clear();
        std::FILE* file = std::fopen(path.c_str(), "rb");
        if (!file) {
            const int code = errno;
            const char* opt = std::getenv("DS41_ENGRAM_LEGACY_HASH");
            if (code == ENOENT && opt && std::strcmp(opt, "1") == 0) {
                std::fprintf(stderr, "WARNING: %s absent, DS41_ENGRAM_LEGACY_HASH=1 selects "
                                     "legacy Engram hashing (not teacher-exact)\n", path.c_str());
                legacy_ = true;
                return true;
            }
            error = path + ": " + std::strerror(code);
            return false;
        }
        std::unique_ptr<std::FILE, decltype(&std::fclose)> handle(file, std::fclose);
        std::unique_ptr<Metadata> m(new Metadata);
        if (std::fread(m.get(), 1, sizeof(Metadata), file) != sizeof(Metadata) ||
            std::fgetc(file) != EOF || std::ferror(file)) {
            error = path + ": invalid Engram metadata length or read error";
            return false;
        }
        if (const char* reason = validate(*m)) {
            error = path + ": " + reason;
            return false;
        }
        meta_ = std::move(m);
        return true;
    }

    bool exact() const noexcept { return bool(meta_); }
    bool legacy() const noexcept { return legacy_; }

    // Little-endian SHA-256 prefix, matching the 64-bit startup wire fields.
    // Zero denotes failure. Give explicit legacy runs a distinct agreement
    // value so they cannot silently mix with exact ranks.
    uint64_t digest_u64() const noexcept {
        if (legacy_) return 0x4c45474143593132ULL; // LEGACY12
        uint64_t digest = 0;
        if (meta_) std::memcpy(&digest, meta_->sha256.data(), sizeof(digest));
        return digest;
    }

    // li = 0 (L1) or 1 (L14). Pass raw [current, previous, -2, -3],
    // padding missing history with kEngramPadTokenId just like snapshot_toks4.
    [[nodiscard]] bool row_ids(int li, const int64_t toks4[4], uint64_t out[kRows]) const noexcept {
        if (!meta_ || static_cast<unsigned>(li) >= 2 || !toks4 || !out) return false;
        const auto& m = *meta_;
        uint64_t products[kEngramMaxNgram];
        for (int i = 0; i < kEngramMaxNgram; ++i) {
            if (static_cast<uint64_t>(toks4[i]) >= kVocabSize) return false;
            products[i] = m.token_map[toks4[i]] * m.multipliers[li][i];
        }
        uint64_t rolling = products[0];
        for (int n = 1; n < kEngramMaxNgram; ++n) {
            rolling ^= products[n];
            for (int h = 0; h < kEngramHeads; ++h) {
                const int r = (n - 1) * kEngramHeads + h;
                out[r] = rolling % m.primes[li][r] + m.offsets[li][r];
            }
        }
        return true;
    }
};

} // namespace ds41::engram

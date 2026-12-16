#include "ds41_glp.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <unordered_set>

namespace ds41::glp {

namespace {

// ============================================================================
// Self-contained FIPS 180-4 SHA-256
// ============================================================================

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static void compress(uint32_t state[8], const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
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

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(h, buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= len) {
            compress(h, data + i);
            i += 64;
        }
        if (i < len) {
            buf_len = len - i;
            std::memcpy(buf, data + i, buf_len);
        }
    }

    std::array<uint8_t, 32> finish() noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(h, buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(h, buf);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
        return out;
    }
};

// ============================================================================
// GGUF v3 Binary Cursor Helpers (Little-Endian, Bounds-Checked)
// ============================================================================

enum GgufType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

struct BinReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool has(size_t n) const noexcept {
        return n <= size && pos <= size - n;
    }

    template <typename T>
    bool read_le(T& out) noexcept {
        if (!has(sizeof(T))) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string& out, size_t max_len = 1u << 20) {
        uint64_t len = 0;
        if (!read_le(len)) return false;
        if (len > max_len || !has(static_cast<size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_value(uint32_t vtype, int depth = 0) {
        if (depth > 4) return false;
        switch (vtype) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
                if (!has(1)) return false;
                pos += 1;
                return true;
            case GGUF_TYPE_BOOL: {
                uint8_t b = 0;
                if (!read_le(b) || b > 1u) return false;
                return true;
            }
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:
                if (!has(2)) return false;
                pos += 2;
                return true;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32:
                if (!has(4)) return false;
                pos += 4;
                return true;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64:
                if (!has(8)) return false;
                pos += 8;
                return true;
            case GGUF_TYPE_STRING: {
                std::string tmp;
                return read_string(tmp);
            }
            case GGUF_TYPE_ARRAY: {
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!read_le(etype) || !read_le(count)) return false;
                if (count > 1000000ULL) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(etype, depth + 1)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }
};

struct BinWriter {
    std::vector<uint8_t> buf;

    template <typename T>
    void write_le(const T& v) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void write_bytes(const void* p, size_t n) {
        const size_t off = buf.size();
        buf.resize(off + n);
        if (n > 0) std::memcpy(buf.data() + off, p, n);
    }

    void write_string(const std::string& s) {
        const uint64_t len = static_cast<uint64_t>(s.size());
        write_le(len);
        write_bytes(s.data(), s.size());
    }

    void write_kv_u32(const std::string& k, uint32_t v) {
        write_string(k);
        write_le(static_cast<uint32_t>(GGUF_TYPE_UINT32));
        write_le(v);
    }

    void write_kv_f32(const std::string& k, float v) {
        write_string(k);
        write_le(static_cast<uint32_t>(GGUF_TYPE_FLOAT32));
        write_le(v);
    }

    void write_kv_str(const std::string& k, const std::string& v) {
        write_string(k);
        write_le(static_cast<uint32_t>(GGUF_TYPE_STRING));
        write_string(v);
    }

    void align_to(size_t alignment) {
        const size_t rem = buf.size() % alignment;
        if (rem != 0) {
            buf.resize(buf.size() + (alignment - rem), 0u);
        }
    }
};

bool read_integer_meta(BinReader& r, uint32_t vtype, int64_t& out) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:  { uint8_t v = 0;  if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_INT8:   { int8_t v = 0;   if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_UINT16: { uint16_t v = 0; if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_INT16:  { int16_t v = 0;  if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_UINT32: { uint32_t v = 0; if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_INT32:  { int32_t v = 0;  if (!r.read_le(v)) return false; out = v; return true; }
        case GGUF_TYPE_UINT64: {
            uint64_t v = 0;
            if (!r.read_le(v) || v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case GGUF_TYPE_INT64:  { int64_t v = 0;  if (!r.read_le(v)) return false; out = v; return true; }
        default: return false;
    }
}

bool read_float_meta(BinReader& r, uint32_t vtype, float& out) {
    if (vtype == GGUF_TYPE_FLOAT32) {
        return r.read_le(out);
    }
    if (vtype == GGUF_TYPE_FLOAT64) {
        double d = 0.0;
        if (!r.read_le(d) || !std::isfinite(d)) return false;
        out = static_cast<float>(d);
        return true;
    }
    return false;
}

bool parse_strict_uint(const std::string& s, int& out) {
    if (s.empty() || s.size() > 6) return false;
    if (s.size() > 1 && s[0] == '0') return false; // reject leading zeros (e.g. direction.01)
    int val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
    }
    out = val;
    return true;
}

// Parses layer index from canonical Weightless GLP & ds41 tensor names:
//   - "direction.<L>" (official msuiche/weightless GLP v1/v2/v3 spec)
//   - "glp.layer.<L>.direction"
//   - "glp.layers.<L>.direction"
//   - "blk.<L>.glp.direction"
//   - "layer.<L>.direction"
bool parse_glp_layer_index(const std::string& name, int& out_layer) {
    auto match_prefix_suffix = [&](const std::string& prefix, const std::string& suffix) -> bool {
        if (name.size() <= prefix.size() + suffix.size()) return false;
        if (name.compare(0, prefix.size(), prefix) != 0) return false;
        if (!suffix.empty() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
        const std::string mid = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        return parse_strict_uint(mid, out_layer);
    };
    return match_prefix_suffix("direction.", "") ||
           match_prefix_suffix("glp.layer.", ".direction") ||
           match_prefix_suffix("glp.layers.", ".direction") ||
           match_prefix_suffix("blk.", ".glp.direction") ||
           match_prefix_suffix("layer.", ".direction");
}

bool parse_hex64(const std::string& hex, std::array<uint8_t, 32>& out) noexcept {
    if (hex.size() != 64u) return false;
    auto nibble = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nibble(hex[i * 2]);
        const int lo = nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool parse_layer_id_list(const std::string& csv, std::set<int>& out) {
    out.clear();
    if (csv.empty()) return false;
    size_t pos = 0;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string::npos) comma = csv.size();
        size_t b = pos;
        size_t e = comma;
        while (b < e && (csv[b] == ' ' || csv[b] == '\t')) ++b;
        while (e > b && (csv[e - 1] == ' ' || csv[e - 1] == '\t')) --e;
        int lid = -1;
        if (!parse_strict_uint(csv.substr(b, e - b), lid) || lid < 0 || lid >= kMaxLayers) {
            return false;
        }
        if (!out.insert(lid).second) return false;
        if (comma == csv.size()) break;
        pos = comma + 1;
    }
    return !out.empty();
}

inline size_t align_up(size_t value, size_t alignment) noexcept {
    const size_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

} // namespace

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    Sha256Ctx ctx;
    if (data && len > 0) {
        ctx.update(data, len);
    }
    return ctx.finish();
}

std::string sha256_to_hex(const std::array<uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xFu];
        s[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return s;
}

uint64_t compute_glp_cache_namespace(
    const std::string& file_sha256_hex,
    float effective_alpha,
    std::array<uint8_t, 32>* out_effective_digest,
    std::string* out_effective_hex,
    std::string* out_namespace_tag
) {
    // Canonicalize -0.0f to +0.0f so equivalent zeros map identically.
    const float canon_alpha = (effective_alpha == 0.0f) ? 0.0f : effective_alpha;
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &canon_alpha, sizeof(alpha_bits));

    char alpha_hex[16];
    std::snprintf(alpha_hex, sizeof(alpha_hex), "%08x", alpha_bits);

    const std::string preimage = "ds41-glp-ns-v1:" + file_sha256_hex + ":alpha_f32=" + alpha_hex;
    const auto digest = sha256_bytes(
        reinterpret_cast<const uint8_t*>(preimage.data()),
        preimage.size()
    );
    const std::string hex = sha256_to_hex(digest);

    uint64_t ns_id = 0;
    for (int i = 0; i < 8; ++i) {
        ns_id = (ns_id << 8) | static_cast<uint64_t>(digest[i]);
    }
    if (ns_id == kStockCacheNamespaceId) {
        ns_id = 1ULL; // Guarantee GLP namespace NEVER collides with stock (0)
    }

    if (out_effective_digest) *out_effective_digest = digest;
    if (out_effective_hex) *out_effective_hex = hex;
    if (out_namespace_tag) *out_namespace_tag = "glp-v1-" + hex.substr(0, 16);
    return ns_id;
}

bool load_glp_gguf(
    const std::string& path,
    GlpFile& out,
    std::string* err,
    bool has_alpha_override,
    float alpha_override
) {
    out = GlpFile{};
    if (has_alpha_override) {
        if (!std::isfinite(alpha_override) || alpha_override < 0.0f || alpha_override > kGlpAlphaMax) {
            set_err(err, "alpha_override must be finite and in [0.0, 8.0]");
            return false;
        }
    }

    // Open non-blocking and require a regular file (refuse FIFOs, sockets, devices, directories).
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        set_err(err, "failed to open GLP file: " + path);
        return false;
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } fd_guard{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err, "GLP path is not a regular file: " + path);
        return false;
    }
    if (st.st_size <= 0) {
        set_err(err, "GLP file is empty");
        return false;
    }
    static constexpr size_t kMaxFileBytes = 256u * 1024u * 1024u;
    if (static_cast<uint64_t>(st.st_size) > kMaxFileBytes) {
        set_err(err, "GLP file exceeds 256 MiB safety cap");
        return false;
    }

    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < raw.size()) {
        const ssize_t n = ::read(fd, raw.data() + got, raw.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            set_err(err, "failed to read GLP file bytes");
            return false;
        }
        if (n == 0) {
            set_err(err, "unexpected EOF reading GLP file");
            return false;
        }
        got += static_cast<size_t>(n);
    }

    BinReader r{raw.data(), raw.size(), 0};

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.read_le(magic) || !r.read_le(version) || !r.read_le(tensor_count) || !r.read_le(kv_count)) {
        set_err(err, "truncated GGUF header");
        return false;
    }
    if (magic != kGgufMagic) {
        set_err(err, "invalid GGUF magic (expected 'GGUF')");
        return false;
    }
    if (version != kGgufVersion) {
        set_err(err, "unsupported GGUF version (expected 3)");
        return false;
    }
    if (tensor_count == 0 || tensor_count > static_cast<uint64_t>(kMaxLayers)) {
        set_err(err, "invalid GLP tensor_count (must be in 1..40)");
        return false;
    }
    if (kv_count > 10000ULL) {
        set_err(err, "excessive GGUF metadata_kv_count");
        return false;
    }

    bool has_glp_version = false;
    uint32_t glp_version = 0;
    std::string mode = "project";
    bool has_hook_point = false;
    std::string hook_point_str = kGlpHookPostLayer;
    std::string base_model;
    std::string base_org;
    std::string base_name;
    bool has_file_alpha = false;
    float file_alpha = 1.0f;
    bool has_declared_content_sha = false;
    std::string declared_content_sha;
    bool has_layer_ids_meta = false;
    std::string layer_ids_meta;
    size_t alignment = 32;
    std::unordered_set<std::string> seen_keys;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key) || !r.read_le(vtype)) {
            set_err(err, "truncated GGUF metadata key/type");
            return false;
        }
        if (key.empty() || !seen_keys.insert(key).second) {
            set_err(err, "empty or duplicate GGUF metadata key: " + key);
            return false;
        }

        if (key == "glp.version" || key == "glp.spec_version") {
            int64_t iv = 0;
            if (!read_integer_meta(r, vtype, iv) ||
                iv < static_cast<int64_t>(kGlpMinVersion) ||
                iv > static_cast<int64_t>(kGlpMaxVersion)) {
                set_err(err, "glp.spec_version/glp.version must be 1, 2, or 3");
                return false;
            }
            if (has_glp_version && glp_version != static_cast<uint32_t>(iv)) {
                set_err(err, "conflicting glp.version and glp.spec_version metadata");
                return false;
            }
            glp_version = static_cast<uint32_t>(iv);
            has_glp_version = true;
        } else if (key == "glp.mode") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(mode)) {
                set_err(err, "glp.mode must be a string");
                return false;
            }
            if (mode != "project") {
                set_err(err, "unsupported glp.mode (only 'project' is supported)");
                return false;
            }
        } else if (key == "glp.hook_point") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(hook_point_str)) {
                set_err(err, "glp.hook_point must be a string");
                return false;
            }
            if (hook_point_str != kGlpHookPostLayer && hook_point_str != kGlpHookHcFoldPreEngram) {
                set_err(err, "unsupported glp.hook_point (expected 'residual_stream_post_layer' or 'hc_fold_pre_engram'): " + hook_point_str);
                return false;
            }
            has_hook_point = true;
        } else if (key == "glp.alpha" || key == "glp.alpha_default") {
            float parsed_alpha = 0.0f;
            if (!read_float_meta(r, vtype, parsed_alpha) || !std::isfinite(parsed_alpha) ||
                parsed_alpha < 0.0f || parsed_alpha > kGlpAlphaMax) {
                set_err(err, "glp.alpha/glp.alpha_default must be a finite float in [0.0, 8.0]");
                return false;
            }
            if (has_file_alpha && file_alpha != parsed_alpha) {
                set_err(err, "conflicting glp.alpha and glp.alpha_default metadata");
                return false;
            }
            file_alpha = parsed_alpha;
            has_file_alpha = true;
        } else if (key == "glp.content_sha256") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(declared_content_sha)) {
                set_err(err, "glp.content_sha256 must be a string");
                return false;
            }
            has_declared_content_sha = true;
        } else if (key == "glp.layer_ids_zero_based") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(layer_ids_meta)) {
                set_err(err, "glp.layer_ids_zero_based must be a string");
                return false;
            }
            has_layer_ids_meta = true;
        } else if (key == "glp.hidden_size") {
            int64_t iv = 0;
            if (!read_integer_meta(r, vtype, iv) || iv != static_cast<int64_t>(kExpectedHiddenSize)) {
                set_err(err, "glp.hidden_size mismatch (expected 5120)");
                return false;
            }
        } else if (key == "glp.rank") {
            int64_t iv = 0;
            if (!read_integer_meta(r, vtype, iv) || iv != 1) {
                set_err(err, "glp.rank must equal 1");
                return false;
            }
        } else if (key == "general.alignment") {
            int64_t iv = 0;
            if (!read_integer_meta(r, vtype, iv) || iv <= 0 || iv > 65536 || (iv & (iv - 1)) != 0) {
                set_err(err, "general.alignment must be a power of 2 in [1..65536]");
                return false;
            }
            alignment = static_cast<size_t>(iv);
        } else if (key == "general.base_model.0.organization") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(base_org)) {
                set_err(err, "invalid string metadata for " + key);
                return false;
            }
        } else if (key == "general.base_model.0.name") {
            if (vtype != GGUF_TYPE_STRING || !r.read_string(base_name)) {
                set_err(err, "invalid string metadata for " + key);
                return false;
            }
        } else if (key == "glp.base_model" || key == "glp.model" || key == "general.name") {
            std::string s;
            if (vtype != GGUF_TYPE_STRING || !r.read_string(s)) {
                set_err(err, "invalid string metadata for " + key);
                return false;
            }
            if (base_model.empty() || key == "glp.base_model") {
                base_model = std::move(s);
            }
        } else {
            if (!r.skip_value(vtype)) {
                set_err(err, "invalid or truncated GGUF metadata value for key: " + key);
                return false;
            }
        }
    }

    if (base_model.empty() && !base_org.empty() && !base_name.empty()) {
        base_model = base_org + "/" + base_name;
    }

    if (!has_glp_version) {
        set_err(err, "missing required glp.spec_version / glp.version metadata");
        return false;
    }
    if (glp_version == 3u && !has_hook_point) {
        set_err(err, "glp.spec_version=3 requires explicit glp.hook_point metadata");
        return false;
    }
    if (hook_point_str == kGlpHookHcFoldPreEngram && glp_version < 3u) {
        set_err(err, "glp.hook_point='hc_fold_pre_engram' requires glp.spec_version=3");
        return false;
    }
    if (!has_file_alpha && !has_alpha_override) {
        set_err(err, "missing glp.alpha / glp.alpha_default and no --glp-alpha override supplied");
        return false;
    }
    const GlpHookPoint parsed_hook = (hook_point_str == kGlpHookHcFoldPreEngram)
        ? GlpHookPoint::HcFoldPreEngram
        : GlpHookPoint::PostLayerResidual;

    struct TensorEntry {
        std::string name;
        int layer_index = -1;
        uint64_t offset = 0;
    };

    std::vector<TensorEntry> entries;
    entries.reserve(static_cast<size_t>(tensor_count));
    std::set<int> seen_layers;

    for (uint64_t t = 0; t < tensor_count; ++t) {
        std::string name;
        uint32_t n_dims = 0;
        if (!r.read_string(name) || !r.read_le(n_dims)) {
            set_err(err, "truncated GGUF tensor info header");
            return false;
        }
        if (n_dims == 0 || n_dims > 4) {
            set_err(err, "invalid tensor n_dims for " + name);
            return false;
        }
        uint64_t dims[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_le(dims[d])) {
                set_err(err, "truncated GGUF tensor dims for " + name);
                return false;
            }
        }
        uint32_t ggml_type = 0;
        uint64_t rel_offset = 0;
        if (!r.read_le(ggml_type) || !r.read_le(rel_offset)) {
            set_err(err, "truncated GGUF tensor type/offset for " + name);
            return false;
        }

        if (ggml_type != kGgmlTypeF32) {
            set_err(err, "GLP direction tensor must be FP32 (GGML_TYPE_F32): " + name);
            return false;
        }

        const bool valid_1d = (n_dims == 1 && dims[0] == static_cast<uint64_t>(kExpectedHiddenSize));
        const bool valid_2d = (n_dims == 2 &&
                               ((dims[0] == static_cast<uint64_t>(kExpectedHiddenSize) && dims[1] == 1) ||
                                (dims[0] == 1 && dims[1] == static_cast<uint64_t>(kExpectedHiddenSize))));
        if (!valid_1d && !valid_2d) {
            set_err(err, "GLP tensor dimension must be 5120: " + name);
            return false;
        }

        int layer_idx = -1;
        if (!parse_glp_layer_index(name, layer_idx)) {
            set_err(err, "unrecognized GLP layer tensor name: " + name);
            return false;
        }
        if (layer_idx < 0 || layer_idx >= kMaxLayers) {
            set_err(err, "GLP layer index out of [0..39]: " + name);
            return false;
        }
        if (!seen_layers.insert(layer_idx).second) {
            set_err(err, "duplicate GLP layer index: " + std::to_string(layer_idx));
            return false;
        }

        entries.push_back({std::move(name), layer_idx, rel_offset});
    }

    const size_t data_base = align_up(r.pos, alignment);
    if (data_base > raw.size()) {
        set_err(err, "truncated GGUF tensor data alignment padding");
        return false;
    }

    const size_t vec_bytes = static_cast<size_t>(kExpectedHiddenSize) * sizeof(float);

    // Check tensor payload bounds and verify no overlapping slices
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(entries.size());
    std::vector<GlpLayerDirection> loaded_layers;
    loaded_layers.reserve(entries.size());

    for (const auto& te : entries) {
        if (te.offset > raw.size() - data_base) {
            set_err(err, "GLP tensor offset out of bounds: " + te.name);
            return false;
        }
        const size_t abs_off = data_base + static_cast<size_t>(te.offset);
        if (vec_bytes > raw.size() - abs_off) {
            set_err(err, "GLP tensor payload truncated: " + te.name);
            return false;
        }
        ranges.emplace_back(abs_off, abs_off + vec_bytes);

        GlpLayerDirection dir;
        dir.layer_index = te.layer_index;
        dir.tensor_name = te.name;
        dir.direction.resize(static_cast<size_t>(kExpectedHiddenSize));
        std::memcpy(dir.direction.data(), raw.data() + abs_off, vec_bytes);

        double norm_sq = 0.0;
        for (int h = 0; h < kExpectedHiddenSize; ++h) {
            const float v = dir.direction[h];
            if (!std::isfinite(v)) {
                set_err(err, "non-finite value in GLP direction tensor: " + te.name);
                return false;
            }
            norm_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double norm = std::sqrt(norm_sq);
        if (!std::isfinite(norm) || std::abs(norm - 1.0) > kUnitNormTolerance) {
            set_err(err, "GLP direction tensor is not unit-normalized (|norm - 1| > 1e-3): " + te.name);
            return false;
        }
        dir.l2_norm = norm;
        loaded_layers.push_back(std::move(dir));
    }

    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            set_err(err, "overlapping GLP tensor byte ranges in GGUF file");
            return false;
        }
    }

    std::sort(
        loaded_layers.begin(),
        loaded_layers.end(),
        [](const GlpLayerDirection& a, const GlpLayerDirection& b) {
            return a.layer_index < b.layer_index;
        }
    );

    // Compute canonical content SHA-256 over raw FP32 tensor bytes in ascending layer order
    // (matches msuiche/weightless glp.content_sha256 specification).
    Sha256Ctx content_sha_ctx;
    for (const auto& entry : loaded_layers) {
        content_sha_ctx.update(
            reinterpret_cast<const uint8_t*>(entry.direction.data()),
            entry.direction.size() * sizeof(float));
    }
    const auto content_digest = content_sha_ctx.finish();
    const std::string content_hex = sha256_to_hex(content_digest);

    if (has_declared_content_sha) {
        std::array<uint8_t, 32> decl_bytes{};
        if (!parse_hex64(declared_content_sha, decl_bytes)) {
            set_err(err, "glp.content_sha256 must be 64 hex digits");
            return false;
        }
        if (decl_bytes != content_digest) {
            set_err(err, "glp.content_sha256 mismatch against direction tensor bytes");
            return false;
        }
    }

    if (has_layer_ids_meta) {
        std::set<int> declared_layers;
        if (!parse_layer_id_list(layer_ids_meta, declared_layers) || declared_layers != seen_layers) {
            set_err(err, "glp.layer_ids_zero_based does not match direction tensor layer indices");
            return false;
        }
    }

    const float raw_eff_alpha = has_alpha_override ? alpha_override : file_alpha;
    const float eff_alpha = (raw_eff_alpha == 0.0f) ? 0.0f : raw_eff_alpha;
    const auto file_digest = sha256_bytes(raw.data(), raw.size());
    const std::string file_hex = sha256_to_hex(file_digest);

    out.enabled = true;
    out.gguf_version = version;
    out.glp_version = glp_version;
    out.mode = std::move(mode);
    out.hook_point_str = std::move(hook_point_str);
    out.hook_point = parsed_hook;
    out.base_model = std::move(base_model);
    out.file_alpha = has_file_alpha ? ((file_alpha == 0.0f) ? 0.0f : file_alpha) : 0.0f;
    out.effective_alpha = eff_alpha;
    out.file_sha256 = file_digest;
    out.file_sha256_hex = file_hex;
    out.content_sha256 = content_digest;
    out.content_sha256_hex = content_hex;
    out.cache_namespace_id = compute_glp_cache_namespace(
        out.file_sha256_hex,
        out.effective_alpha,
        &out.effective_digest,
        &out.effective_digest_hex,
        &out.cache_namespace_tag
    );
    out.layers = std::move(loaded_layers);
    return true;
}

bool write_synthetic_glp_gguf(
    const std::string& path,
    const SyntheticGlpSpec& spec,
    std::string* err
) {
    if (spec.alignment == 0 || (spec.alignment & (spec.alignment - 1)) != 0 || spec.alignment > 65536) {
        set_err(err, "alignment must be a power of 2 in [1..65536]");
        return false;
    }

    // Prepare payload buffers first so optional content_sha256 and layer_ids can be emitted in metadata.
    std::vector<std::vector<float>> payloads;
    payloads.reserve(spec.layer_dirs.size());
    std::vector<uint64_t> offsets;
    offsets.reserve(spec.layer_dirs.size());

    uint64_t cur_off = 0;
    for (const auto& kv : spec.layer_dirs) {
        std::vector<float> vec = kv.second;
        if (spec.auto_normalize && !vec.empty()) {
            double nsq = 0.0;
            for (float v : vec) nsq += static_cast<double>(v) * static_cast<double>(v);
            const double norm = std::sqrt(nsq);
            if (norm > 0.0 && std::isfinite(norm)) {
                for (float& v : vec) v = static_cast<float>(static_cast<double>(v) / norm);
            }
        }
        cur_off = align_up(static_cast<size_t>(cur_off), spec.alignment);
        offsets.push_back(cur_off);
        cur_off += static_cast<uint64_t>(vec.size()) * sizeof(float);
        payloads.push_back(std::move(vec));
    }

    std::string computed_content_sha;
    std::string computed_layer_ids;
    if (spec.write_content_sha256 || spec.write_layer_ids) {
        std::vector<size_t> order(spec.layer_dirs.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return spec.layer_dirs[a].first < spec.layer_dirs[b].first;
        });
        Sha256Ctx sha_ctx;
        for (size_t k = 0; k < order.size(); ++k) {
            const size_t idx = order[k];
            sha_ctx.update(
                reinterpret_cast<const uint8_t*>(payloads[idx].data()),
                payloads[idx].size() * sizeof(float));
            if (k > 0) computed_layer_ids.push_back(',');
            computed_layer_ids += std::to_string(spec.layer_dirs[idx].first);
        }
        computed_content_sha = spec.content_sha256_override.empty()
            ? sha256_to_hex(sha_ctx.finish())
            : spec.content_sha256_override;
        if (!spec.layer_ids_override.empty()) {
            computed_layer_ids = spec.layer_ids_override;
        }
    }

    BinWriter w;
    w.write_le(kGgufMagic);
    w.write_le(spec.gguf_version);
    w.write_le(static_cast<uint64_t>(spec.layer_dirs.size()));

    uint64_t kv_count = 5; // version, mode, alpha, rank, general.alignment
    if (!spec.hook_point.empty()) ++kv_count;
    if (!spec.base_model.empty()) ++kv_count;
    if (spec.write_hidden_size_meta) ++kv_count;
    if (spec.write_content_sha256) ++kv_count;
    if (spec.write_layer_ids) ++kv_count;
    w.write_le(kv_count);

    w.write_kv_u32(spec.use_weightless_keys ? "glp.spec_version" : "glp.version", spec.glp_version);
    w.write_kv_str("glp.mode", spec.mode);
    if (!spec.hook_point.empty()) {
        w.write_kv_str("glp.hook_point", spec.hook_point);
    }
    w.write_kv_f32(spec.use_weightless_keys ? "glp.alpha_default" : "glp.alpha", spec.alpha);
    w.write_kv_u32("glp.rank", 1u);
    w.write_kv_u32("general.alignment", spec.alignment);
    if (!spec.base_model.empty()) {
        w.write_kv_str("glp.base_model", spec.base_model);
    }
    if (spec.write_hidden_size_meta) {
        w.write_kv_u32("glp.hidden_size", spec.hidden_size_meta);
    }
    if (spec.write_content_sha256) {
        w.write_kv_str("glp.content_sha256", computed_content_sha);
    }
    if (spec.write_layer_ids) {
        w.write_kv_str("glp.layer_ids_zero_based", computed_layer_ids);
    }

    for (size_t i = 0; i < spec.layer_dirs.size(); ++i) {
        const int layer_idx = spec.layer_dirs[i].first;
        const std::string tname = spec.use_weightless_keys
            ? ("direction." + std::to_string(layer_idx))
            : ("glp.layer." + std::to_string(layer_idx) + ".direction");
        w.write_string(tname);
        w.write_le(static_cast<uint32_t>(1u)); // 1D vector
        w.write_le(static_cast<uint64_t>(payloads[i].size()));
        w.write_le(kGgmlTypeF32);
        w.write_le(offsets[i]);
    }

    w.align_to(spec.alignment);
    const size_t data_base = w.buf.size();
    for (size_t i = 0; i < payloads.size(); ++i) {
        const size_t target = data_base + static_cast<size_t>(offsets[i]);
        if (w.buf.size() < target) {
            w.buf.resize(target, 0u);
        }
        w.write_bytes(payloads[i].data(), payloads[i].size() * sizeof(float));
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        set_err(err, "failed to create synthetic GLP file: " + path);
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
    if (!ofs.good()) {
        set_err(err, "failed writing synthetic GLP file: " + path);
        return false;
    }
    return true;
}

void apply_glp_row_cpu(float* row, const float* dir, int H, float alpha) {
    if (alpha == 0.0f) return; // Bit-exact 0-ULP no-op
    if (!row || !dir || H <= 0) return;

    double dot = 0.0;
    for (int h = 0; h < H; ++h) {
        dot += static_cast<double>(row[h]) * static_cast<double>(dir[h]);
    }
    const double scale = static_cast<double>(alpha) * dot;
    for (int h = 0; h < H; ++h) {
        row[h] = static_cast<float>(static_cast<double>(row[h]) - scale * static_cast<double>(dir[h]));
    }
}

void apply_glp_rows_cpu(float* x, const float* dir, int active_m, int H, float alpha) {
    if (alpha == 0.0f) return;
    if (!x || !dir || active_m <= 0 || H <= 0) return;
    for (int m = 0; m < active_m; ++m) {
        apply_glp_row_cpu(x + static_cast<size_t>(m) * static_cast<size_t>(H), dir, H, alpha);
    }
}

float bf16_to_f32_cpu(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rn_cpu(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

void apply_glp_row_bf16_cpu(uint16_t* row, const float* dir, int H, float alpha) {
    if (alpha == 0.0f) return; // Bit-exact 0-ULP no-op
    if (!row || !dir || H <= 0) return;

    double dot = 0.0;
    for (int h = 0; h < H; ++h) {
        dot += static_cast<double>(bf16_to_f32_cpu(row[h])) * static_cast<double>(dir[h]);
    }
    const float neg_alpha_dot = -alpha * static_cast<float>(dot);
    if (neg_alpha_dot == 0.0f) return;
    for (int h = 0; h < H; ++h) {
        const float x = bf16_to_f32_cpu(row[h]);
        row[h] = f32_to_bf16_rn_cpu(std::fmaf(neg_alpha_dot, dir[h], x));
    }
}

void apply_glp_rows_bf16_cpu(uint16_t* x, const float* dir, int active_m, int H, float alpha) {
    if (alpha == 0.0f) return;
    if (!x || !dir || active_m <= 0 || H <= 0) return;
    for (int m = 0; m < active_m; ++m) {
        apply_glp_row_bf16_cpu(x + static_cast<size_t>(m) * static_cast<size_t>(H), dir, H, alpha);
    }
}

void apply_glp_mhc4_mean_bf16_cpu(uint16_t* h4, const float* dir, int active_tokens, int H, float alpha) {
    if (alpha == 0.0f) return; // Bit-exact 0-ULP no-op
    if (!h4 || !dir || active_tokens <= 0 || H <= 0) return;
    const size_t stride4 = static_cast<size_t>(kMhcStreams) * static_cast<size_t>(H);
    for (int t = 0; t < active_tokens; ++t) {
        uint16_t* tok = h4 + static_cast<size_t>(t) * stride4;
        double dot = 0.0;
        for (int h = 0; h < H; ++h) {
            const float mean_h = 0.25f * (
                bf16_to_f32_cpu(tok[0 * H + h]) +
                bf16_to_f32_cpu(tok[1 * H + h]) +
                bf16_to_f32_cpu(tok[2 * H + h]) +
                bf16_to_f32_cpu(tok[3 * H + h]));
            dot += static_cast<double>(mean_h) * static_cast<double>(dir[h]);
        }
        const float neg_alpha_dot = -alpha * static_cast<float>(dot);
        if (neg_alpha_dot == 0.0f) continue;
        for (int s = 0; s < kMhcStreams; ++s) {
            uint16_t* row = tok + static_cast<size_t>(s) * static_cast<size_t>(H);
            for (int h = 0; h < H; ++h) {
                row[h] = f32_to_bf16_rn_cpu(std::fmaf(neg_alpha_dot, dir[h], bf16_to_f32_cpu(row[h])));
            }
        }
    }
}

} // namespace ds41::glp

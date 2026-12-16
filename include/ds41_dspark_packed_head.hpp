#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(__CUDACC__)
#define DS41_P37D_HD __host__ __device__ __forceinline__
#else
#define DS41_P37D_HD inline
#endif

namespace ds41::p37d {

inline bool env_dspark_head_packed5() noexcept {
    const char* v = std::getenv("DS41_DSPARK_HEAD_PACKED5");
    return !v || !*v || (v[0] == '1' && v[1] == '\0');
}

inline bool env_dspark_head_packed7() noexcept {
    const char* v = std::getenv("DS41_DSPARK_HEAD_PACKED7");
    return !v || !*v || std::atoi(v) != 0;
}

// Part, final pack and scorer must all select the same rollout by default.
// Keep the build-time override for differential runs.
#if defined(DS41_P37D_ROLLOUT)
inline constexpr bool kWarpRollout = DS41_P37D_ROLLOUT != 0;
#else
inline constexpr bool kWarpRollout = true;
#endif

// Signed integer key for non-NaN IEEE float scores. The second warp
// reduction takes the smallest token id at the winning key. Both signed
// zeros sort together. A valid -infinity still outranks an absent token.
DS41_P37D_HD int32_t score_key(uint32_t bits, int32_t id) {
    if (id < 0) return INT32_MIN;
    if ((bits << 1) == 0) return 0;
    return int32_t(bits & 0x80000000u ? bits ^ 0x7fffffffu : bits);
}

// One warp consumes 512 consecutive INT8 weights. Each lane keeps its original
// 16 weights. Three word planes contain the low six bits of all four words.
// Bit 6 is dense for width 7. Missing high bits are predicted by sign extension
// and corrected by one XOR record per exceptional lane, in ascending lane order.
struct alignas(8) Tile {
    uint32_t mask, offset;
};

struct Draft5Tile;

struct HeadView {
    const Tile* tiles = nullptr;
    const uint32_t* low = nullptr;
    const uint16_t* seventh = nullptr;
    const uint16_t* patches = nullptr;
    int rows = 0, cols = 0, bits = 0;
    const Draft5Tile* draft5 = nullptr; // read only by ProposalHead dispatch
};

struct PackedHead {
    std::vector<Tile> tiles;
    std::vector<uint32_t> low;
    std::vector<uint16_t> seventh, patches;
    int rows = 0, cols = 0, bits = 0;
    size_t bytes() const {
        return tiles.size()*sizeof(Tile) + low.size()*4 + (seventh.size()+patches.size())*2;
    }
    HeadView view() const {
        return {tiles.data(), low.data(), seventh.data(), patches.data(), rows, cols, bits};
    }
};

// PB-Cert excludes the 64 outlier channels from each 5120-wide row.
// Keep its true stride in the view. Only the last packed tile has padding.
inline constexpr int kPbRem = 5056;
inline int tiles_per_row(int cols) { return cols == kPbRem ? 10 : cols/512; }

inline bool head_shape(int rows, int cols, int bits) {
    return rows > 0 && cols > 0 && (bits == 6 || bits == 7) &&
           (cols % 512 == 0 || (cols == kPbRem && bits == 7)) &&
           uint64_t(rows)*tiles_per_row(cols)*512 <= UINT32_MAX;
}

inline bool can_launch_packed7(int m, int n, int k, bool split_nibble, bool fused_res16) {
    return m >= 1 && m <= 8 && k == 5120 && head_shape(n,k,7) &&
           !split_nibble && !fused_res16;
}

struct LaneWords { uint32_t x, y, z, w; };

// Draft only. Each lane keeps one exact INT8 outlier, its four-bit
// position and a four-bit step index alongside 16 biased INT4 codes.
// Two coalesced loads per warp (256 + 64 B), including all metadata.
struct alignas(8) Draft5Tile {
    uint32_t codes[32][2];
    uint16_t meta[32];
};
static_assert(sizeof(Draft5Tile) == 320);

// An empty tag keeps the enclosing pinned slab standard-layout.
// Only this overload can select the approximate proposal path.
struct ProposalHead : HeadView {};

inline constexpr int kDraftStripe = 256;
inline constexpr int kDraftRefine = 4;

DS41_P37D_HD int quant4(int x, int step) {
    const int q = (x + (x < 0 ? -step/2 : step/2)) / step;
    return q < -8 ? -8 : (q > 7 ? 7 : q);
}

// Fit the integer step and escape jointly. For a fixed step the optimal
// escape is the largest quantization error, which needn't be the peak.
DS41_P37D_HD void pack_draft5_lane(const int8_t* src, Draft5Tile& tile, unsigned lane) {
    int best = INT32_MAX, step = 1, pos = 0;
    for (int s = 1; s <= 16; ++s) {
        int sum = 0, worst = -1, index = 0;
        for (int j = 0; j < 16; ++j) {
            const int d = src[j] - s*quant4(src[j],s);
            sum += d*d;
            if (d*d > worst) { worst = d*d; index = j; }
        }
        if (sum-worst < best) {
            best = sum-worst;
            step = s;
            pos = index;
            if (!best) break;
        }
    }
    uint32_t a = 0, b = 0;
    for (int j = 0; j < 16; ++j) {
        const unsigned q = 8 + (j == pos ? 0 : quant4(src[j],step));
        (j & 4 ? b : a) |= q << (8*(j & 3) + ((j & 8) >> 1));
    }
    tile.codes[lane][0] = a;
    tile.codes[lane][1] = b;
    tile.meta[lane] = uint16_t((uint8_t(src[pos]) << 8) | (pos << 4) | (step-1));
}

DS41_P37D_HD LaneWords decode_draft5_lane(const Draft5Tile& tile, unsigned lane) {
    const uint32_t a = tile.codes[lane][0], b = tile.codes[lane][1];
    const unsigned meta = tile.meta[lane];
    const unsigned step = (meta & 15u) + 1;
    const unsigned pos = (meta >> 4) & 15u;
    const uint32_t patch = (meta >> 8) << (8*(pos & 3));
    // Each unsigned byte stays in [0,240], so neither the multiply nor
    // the bias can carry across bytes. The escape decodes to zero.
    const uint32_t bias = (128 - 8*step)*0x01010101u;
    auto expand = [&](uint32_t x, unsigned word) {
        return (((x & 0x0f0f0f0fu)*step + bias) ^ 0x80808080u) |
               (pos/4 == word ? patch : 0u);
    };
    return {expand(a,0),expand(b,1),expand(a >> 4,2),expand(b >> 4,3)};
}

// Expand four nibbles to byte positions. Each nibble holds one bit from
// each of the four words, so all arithmetic below acts on four bytes at once.
DS41_P37D_HD uint32_t spread(uint32_t x) {
    x = (x | (x << 8)) & 0x00ff00ffu;
    return (x | (x << 4)) & 0x0f0f0f0fu;
}

template<int Bits, int Word>
DS41_P37D_HD uint32_t restore(uint32_t lo, uint32_t plane, uint32_t patch) {
    if constexpr (Bits == 7) {
        const uint32_t a = lo | ((plane << (6-Word)) & 0x40404040u);
        return (a | ((a & 0x40404040u) << 1)) ^ ((patch << (7-Word)) & 0x80808080u);
    } else {
        const uint32_t sign = lo & 0x20202020u;
        return (lo | (sign << 1) | (sign << 2)) ^ ((patch << (6-2*Word)) & 0xc0c0c0c0u);
    }
}

template<int Bits>
DS41_P37D_HD LaneWords decode_lane(HeadView v, uint32_t tile, unsigned lane, Tile t) {
    static_assert(Bits == 6 || Bits == 7);
    const uint32_t i = tile*32 + lane;
    const uint32_t* p = v.low + tile*96 + lane;
    const uint32_t a = p[0], b = p[32], c = p[64];
    const uint32_t d = ((a & 0xc0c0c0c0u) >> 6) | ((b & 0xc0c0c0c0u) >> 4) |
                       ((c & 0xc0c0c0c0u) >> 2);
    const uint32_t plane = Bits == 7 ? spread(v.seventh[i]) : 0;
    uint32_t patch = 0;
    const uint32_t bit = 1u << lane;
    if (t.mask & bit) {
#ifdef __CUDA_ARCH__
        const unsigned rank = __popc(t.mask & (bit-1));
#else
        const unsigned rank = __builtin_popcount(t.mask & (bit-1));
#endif
        const uint16_t* q = v.patches + t.offset + rank*(8-Bits);
        if constexpr (Bits == 7) patch = spread(q[0]);
        else patch = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
    }
    return {restore<Bits,0>(a & 0x3f3f3f3fu, plane, patch),
            restore<Bits,1>(b & 0x3f3f3f3fu, plane, patch),
            restore<Bits,2>(c & 0x3f3f3f3fu, plane, patch),
            restore<Bits,3>(d, plane, patch)};
}

template<int Bits>
DS41_P37D_HD LaneWords decode_lane(HeadView v, uint32_t tile, unsigned lane) {
    return decode_lane<Bits>(v, tile, lane, v.tiles[tile]);
}

// Offline or initialization only. Compare bytes() against raw before allocating device storage.
inline bool pack_head(const int8_t* w, int rows, int cols, int bits, PackedHead& out) {
    out = {};
    if (!w || !head_shape(rows, cols, bits)) return false;
    out.rows = rows;
    out.cols = cols;
    out.bits = bits;
    const size_t stride = tiles_per_row(cols);
    const size_t count = size_t(rows)*stride;
    out.tiles.resize(count);
    out.low.resize(count*96);
    if (bits == 7) out.seventh.resize(count*32);
    for (size_t t = 0; t < count; ++t) {
        const bool pb = cols == kPbRem;
        const size_t base = t*512 - (pb ? (t/10)*64 : 0);
        const unsigned lanes = pb && t%10 == 9 ? 28 : 32;
        Tile& meta = out.tiles[t];
        meta = {0, uint32_t(out.patches.size())};
        for (unsigned l = 0; l < lanes; ++l) {
            uint32_t patch = 0, plane = 0;
            uint32_t words[4]{};
            for (unsigned j = 0; j < 4; ++j) {
                for (unsigned b = 0; b < 4; ++b) {
                    const uint32_t x = uint8_t(w[base+l*16+j*4+b]);
                    words[j] |= (x & 63u) << (8*b);
                    plane |= ((x >> 6) & 1u) << (4*b+j);
                    const unsigned sign = (x >> (bits-1)) & 1u;
                    const unsigned diff = (x >> bits) ^ (sign ? (255u >> bits) : 0u);
                    patch |= diff << ((4*b+j)*(8-bits));
                }
            }
            for (unsigned j = 0; j < 3; ++j)
                out.low[t*96+j*32+l] = words[j] | ((words[3] << (6-2*j)) & 0xc0c0c0c0u);
            if (bits == 7) out.seventh[t*32+l] = uint16_t(plane);
            if (patch) {
                meta.mask |= 1u << l;
                out.patches.push_back(uint16_t(patch));
                if (bits == 6) out.patches.push_back(uint16_t(patch >> 16));
            }
        }
    }
    return true;
}

inline bool valid_head(const PackedHead& h) {
    if (!head_shape(h.rows, h.cols, h.bits)) return false;
    const size_t n = size_t(h.rows)*tiles_per_row(h.cols);
    if (h.tiles.size() != n || h.low.size() != n*96 ||
        h.seventh.size() != (h.bits == 7 ? n*32 : 0)) return false;
    size_t off = 0;
    for (const Tile& t : h.tiles) {
        if (t.offset != off) return false;
        off += __builtin_popcount(t.mask)*(8-h.bits);
    }
    return off == h.patches.size();
}

} // namespace ds41::p37d
#undef DS41_P37D_HD

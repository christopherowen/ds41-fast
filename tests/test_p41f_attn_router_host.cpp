#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_router_l2_prefetch.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace ds41;

static void attention() {
    using namespace p17g;
    for (int ratio : {1, 2}) {
        for (int m = 5; m <= 7; ++m) {
            for (int pos : {0, 31, 64, 128, 255, 511}) {
                int h = select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos);
                assert(h == 4 && m * 3 * (16 / h) <= 96);
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos,
                                                       HeadSplitMode::Force8) == 8);
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos,
                                                       HeadSplitMode::Force16) == 16);
            }
            for (int pos : {-1, 512, 2048, 16384, 65536})
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos) == 8);
        }
    }
    assert(select_decode_attn_heads_per_cta(8, 16, 3, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 32, 3, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 16, 4, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 16, 1, 0, 64) == 4);
    assert(select_decode_attn_heads_per_cta(6, 16, INT32_MAX, 1, 64) == 16);
}

static void router() {
    using namespace p20bd;
    for (int m = 0; m <= 16; ++m)
        assert(router_ldg256_shape(m, 576, 5120, 0x120) == (m >= 1 && m <= 8));
    for (int i = 1; i < 32; ++i) assert(!router_ldg256_shape(6, 576, 5120, 0x120 + i));
    assert(!router_ldg256_shape(6, 512, 5120, 0));
    assert(!router_ldg256_shape(6, 576, 4096, 0));
    int writers[kMoeInterPerRank / 32]{};
    for (int block = kRouterBlocks; block < kFusedBlocks; ++block)
        ++writers[((block - kRouterBlocks) % kSharedBlocks) / 4];
    for (int n : writers) assert(n == 8);
}

static void scales() {
    using namespace decode_moe_lpt;
    unsetenv("DS41_INLINE_W2_SCALES");
    assert(inline_w2_enabled());
    for (auto v : {"", "0", "y", "10", "1", "1 "}) {
        setenv("DS41_INLINE_W2_SCALES", v, 1);
        assert(inline_w2_enabled() == (v[0] == '\0' || std::strcmp(v, "1") == 0));
    }
    uint8_t bytes[64]{};
    uint32_t word{};
    assert(!w2_descriptor(nullptr, 0, word));
    assert(!w2_descriptor(bytes, inline_w2::kFallback, word));
    for (int mode : {0, 2}) {
        bytes[7] = mode;
        assert(w2_descriptor(bytes, 7, word));
        assert(word == (inline_w2::kFallback | 7u));
    }
    bytes[7] = 1;
    bytes[8] = 255;
    bytes[9] = 1;
    assert(w2_descriptor(bytes, 7, word) && !inline_w2::is_inline(word));
    // Exercise every possible bit pattern, including unaligned source
    // offsets, ignored padding, byte carries, and the final two neutral lanes.
    for (unsigned base : {0u, 126u, 254u, 255u}) {
        bytes[8] = base;
        for (uint32_t mask = 0; mask <= (base == 255 ? 0u : inline_w2::kMask); ++mask) {
            bytes[9] = mask;
            bytes[10] = mask >> 8;
            bytes[11] = (mask >> 16) | 0xfc;
            assert(w2_descriptor(bytes, 7, word));
            assert(word == ((base << 18) | mask));
            uint32_t w[5];
            unpack_w2_descriptor(word, w[0], w[1], w[2], w[3], w[4]);
            for (int i = 0; i < 20; ++i) {
                unsigned expected = i >= 18 ? 127u : base + ((mask >> i) & 1u);
                assert(((w[i / 4] >> (8 * (i % 4))) & 255u) == expected);
            }
        }
    }
}

int main() {
    attention();
    router();
    scales();
    std::puts("[PASS] P41F attention dispatch, router shape, inline W2 scale words");
}

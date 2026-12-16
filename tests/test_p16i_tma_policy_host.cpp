// ============================================================================
// tests/test_p16i_tma_policy_host.cpp — Pass 16I Host Unit Test
//   Verifies DS41_PREFILL_TMA env parsing, silicon-verified per-shape gates,
//   alignment checks, and CUtensorMap pure-value cache key hashing.
// ============================================================================

#include "ds41_prefill_tma.cuh"

#include <cassert>
#include <cstdio>

using namespace ds41::prefill_tma;

int main() {
    // 1. Env parsing
    assert(parse_prefill_tma_env(nullptr) == 1);
    assert(parse_prefill_tma_env("")      == 1);
    assert(parse_prefill_tma_env("0")     == 0);
    assert(parse_prefill_tma_env("1")     == 1);
    assert(parse_prefill_tma_env("2")     == 2);

    // 2. Mode 0 disables every shape
    assert(!should_use_tma_for_shape(TmaShapeKind::WqBRope,    0, 4096, 32768, 1280));
    assert(!should_use_tma_for_shape(TmaShapeKind::WoAQuant,   0, 4096,  1024, 4096));
    assert(!should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  0, 4096,  5120, 2048));
    assert(!should_use_tma_for_shape(TmaShapeKind::SharedW1W3, 0, 16384, 2048, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::DenseFp32,  0, 16384, 5120, 2048));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv,     0,  4096, 1792, 5120));

    // 3. Mode 1 (default): silicon-verified winners ON, non-winners OFF
    assert( should_use_tma_for_shape(TmaShapeKind::WqBRope,    1, 2048, 32768, 1280));
    assert( should_use_tma_for_shape(TmaShapeKind::WqBRope,    1, 4096, 32768, 1280));
    assert( should_use_tma_for_shape(TmaShapeKind::WqBRope,    1, 8192,  8192, 1280));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqBRope,    1,  128, 32768, 1280)); // M too small
    assert(!should_use_tma_for_shape(TmaShapeKind::WqBRope,    1, 2048,  1280, 5120)); // N too small (wq_a)

    assert( should_use_tma_for_shape(TmaShapeKind::WoAQuant,   1, 2048, 1024, 4096));
    assert( should_use_tma_for_shape(TmaShapeKind::WoAQuant,   1, 4096, 1024, 4096));
    assert(!should_use_tma_for_shape(TmaShapeKind::WoAQuant,   1, 4096,  128, 4096)); // N % 256 != 0
    assert(!should_use_tma_for_shape(TmaShapeKind::WoAQuant,   1, 4096, 1024, 4096, false));

    assert( should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  1,  512, 5120, 2048));
    assert( should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  1, 1024, 5120, 2048));
    assert( should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  1, 2048, 5120, 2048));
    assert( should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  1, 4096, 5120, 2048));
    assert(!should_use_tma_for_shape(TmaShapeKind::WoBCanon4,  1,  256, 5120, 2048));

    // shared_w1w3: N=2048/2304 ON, N=576 OFF (p13d 128x64x64 faster on N=576!)
    assert( should_use_tma_for_shape(TmaShapeKind::SharedW1W3, 1,  8192, 2048, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::SharedW1W3, 1,  8192, 2304, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::SharedW1W3, 1, 16384, 2048, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::SharedW1W3, 1,  8192,  576, 5120));

    // shared_w2 / DenseFp32: K=2048/2304 ON, K=576 OFF in mode=1, ON in mode=2
    assert( should_use_tma_for_shape(TmaShapeKind::DenseFp32,  1,  8192, 5120, 2048));
    assert( should_use_tma_for_shape(TmaShapeKind::DenseFp32,  1,  8192, 5120, 2304));
    assert( should_use_tma_for_shape(TmaShapeKind::DenseFp32,  1, 16384, 5120, 2048));
    assert(!should_use_tma_for_shape(TmaShapeKind::DenseFp32,  1,  8192, 5120,  576));
    assert( should_use_tma_for_shape(TmaShapeKind::DenseFp32,  2,  8192, 5120,  576));

    // Pass 18D wq_a + wkv fused dual-output (N=1280+512=1792, K=5120, M >= 512)
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1,  1024, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1,  2048, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1,  4096, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1, 16384, 1792, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1,   256, 1792, 5120)); // M too small
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv,     1,  4096, 1792, 5120, false));

    // 4. Alignment checks
    assert( ptr_and_stride_tma_aligned(0x10000u, 1280, 0x20000u, 1280));
    assert(!ptr_and_stride_tma_aligned(0x10008u, 1280, 0x20000u, 1280));
    assert(!ptr_and_stride_tma_aligned(0x10000u, 1288, 0x20000u, 1280));
    assert(!ptr_and_stride_tma_aligned(0u,       1280, 0x20000u, 1280));

    // 5. Pure-value descriptor cache key hashing & equality
    TmaDescKey k1{0x100000u, 4096, 2048, 4096, 128, 128, 3, 2};
    TmaDescKey k2{0x100000u, 4096, 2048, 4096, 128, 128, 3, 2};
    TmaDescKey k3{0x100000u, 4096, 4096, 4096, 128, 128, 3, 2};
    assert(k1 == k2);
    assert(!(k1 == k3));
    assert(tma_key_hash(k1) == tma_key_hash(k2));
    assert(tma_key_hash(k1) != tma_key_hash(k3));
    assert(kTmaWob6MbScratchBytes == 6u * 1024u * 1024u);

    std::printf("[PASS] test_p16i_tma_policy_host (DS41_PREFILL_TMA env, per-shape gates, alignment & CUtensorMap key cache)\n");
    return 0;
}

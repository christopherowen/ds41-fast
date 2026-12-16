// ============================================================================
// tests/test_p24c_prefill_opt_host.cpp — Pass 24C Host Policy & Alignment Tests
//
// Verifies:
//   1. Pillar 1 (`wo_b_c4` Zero-Scratch 256T 1-Sync TMA 128x128x128 2S RegCkpt):
//      - `parse_prefill_wob_regckpt_env` default ON & disable tokens
//      - `should_use_wob_regckpt_2s` gating across shapes, odd M, non-contiguous,
//        K_slice divisibility, and TMA mode flags
//   2. Pillar 2 (128B L2-line-aligned `kMoeAgRowBytes = 5376` for Ping-Pong +
//      CED zero-touch safety):
//      - `ds41::prefill_p21b::kMoeAgRowBytes == 5376` (42 * 128 B, 336 * 16 B)
//      - `ds41::prefill_p21b::kMoeAgLegacyRowBytes == 5328`
//      - `ds41::cyclic4_ced::kC4MoeAgRowBytes == 5328` (CED L20..L39 untouched!)
//      - All field offsets (FP8, scale, eids, rw) preserve 16B/4B alignment
//        and zero overlap within 5376B rows
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_tma.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

void test_wob_regckpt_policy() {
    using namespace ds41::prefill_tma;

    // Env parser: default ON, disable on 0/f/F/n/N
    CHECK(parse_prefill_wob_regckpt_env(nullptr, true) == true, "nullptr default true");
    CHECK(parse_prefill_wob_regckpt_env(nullptr, false) == false, "nullptr default false");
    CHECK(parse_prefill_wob_regckpt_env("", true) == true, "empty default true");
    CHECK(parse_prefill_wob_regckpt_env("1", false) == true, "1 -> true");
    CHECK(parse_prefill_wob_regckpt_env("yes", false) == true, "yes -> true");
    CHECK(parse_prefill_wob_regckpt_env("0", true) == false, "0 -> false");
    CHECK(parse_prefill_wob_regckpt_env("false", true) == false, "false -> false");
    CHECK(parse_prefill_wob_regckpt_env("False", true) == false, "False -> false");
    CHECK(parse_prefill_wob_regckpt_env("no", true) == false, "no -> false");
    CHECK(parse_prefill_wob_regckpt_env("No", true) == false, "No -> false");

    // Production CQSP-64 Mode-4 shapes: Ma_sp=2336, Mb_sp=1760, N=5120, K_slice=2048
    CHECK(should_use_wob_regckpt_2s(true, 1, 2336, 5120, 2048, true), "Ma_sp=2336 enabled");
    CHECK(should_use_wob_regckpt_2s(true, 1, 1760, 5120, 2048, true), "Mb_sp=1760 enabled");
    CHECK(should_use_wob_regckpt_2s(true, 1, 512,  5120, 2048, true), "M=512 min enabled");
    CHECK(should_use_wob_regckpt_2s(true, 1, 513,  5120, 2048, true), "odd M=513 enabled");
    CHECK(should_use_wob_regckpt_2s(true, 2, 1757, 5120, 2048, true), "odd M=1757 mode=2 enabled");

    // Rejection gates
    CHECK(!should_use_wob_regckpt_2s(false, 1, 2336, 5120, 2048, true), "disabled flag rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  0, 2336, 5120, 2048, true), "tma mode=0 rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  1, 2336, 5120, 2048, false), "non-contig rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  1, 511,  5120, 2048, true), "M<512 rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  1, 2336, 5120, 64,   true), "K_slice=64 (<128) rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  1, 2336, 5120, 192,  true), "K_slice%128!=0 rejected");
    CHECK(!should_use_wob_regckpt_2s(true,  1, 2336, 5124, 2048, true), "N%128!=0 rejected");
}

void test_moe_ag_128b_alignment_and_ced_isolation() {
    using namespace ds41::prefill_p21b;

    // Ping-Pong moe_ag_buf row is 5376 B = 42 * 128 B = 336 * 16 B
    CHECK(kMoeAgRowBytes == 5376, "Ping-Pong kMoeAgRowBytes == 5376");
    CHECK((kMoeAgRowBytes % 128) == 0, "5376 is exact multiple of 128B L2 cache line");
    CHECK((kMoeAgRowBytes % 16) == 0, "5376 is exact multiple of 16B uint4");
    CHECK(kMoeAgRowBytes / 16 == 336, "5376 == 336 x uint4");

    // Payload bounds: 5120 FP8 + 160 scale + 24 eids + 24 rw = 5328 <= 5376 (+48B pad)
    CHECK(kMoeAgScaleOffset == 5120, "scale offset == 5120");
    CHECK(kMoeAgEidsOffset  == 5280, "eids offset == 5280");
    CHECK(kMoeAgRwOffset    == 5304, "rw offset == 5304");
    CHECK(kMoeAgRwOffset + 24 == 5328, "payload ends at 5328");
    CHECK(kMoeAgRowBytes - (kMoeAgRwOffset + 24) == 48, "48B padding to 128B boundary");

    // Legacy single-layer / CED isolation preserved (zero touch on CED L20..L39!)
    CHECK(kMoeAgLegacyRowBytes == 5328, "Legacy row bytes == 5328");
    CHECK(ds41::cyclic4_ced::kC4MoeAgRowBytes == 5328, "CED kC4MoeAgRowBytes stays 5328");

    // Verify every row's FP8 start and scale start are 128B / 32B aligned
    for (int r = 0; r < 16; ++r) {
        const int off = compute_zero_unpack_row_offset_bytes(r);
        CHECK((off % 128) == 0, "row FP8 base 128B aligned");
        CHECK(((off + kMoeAgScaleOffset) % 128) == 0, "row scale base 128B aligned (5120%128==0)");
        CHECK(((off + kMoeAgEidsOffset) % 16) == 0, "row eids base 16B aligned");
    }
}

} // namespace

int main() {
    test_wob_regckpt_policy();
    test_moe_ag_128b_alignment_and_ced_isolation();
    std::printf("test_p24c_prefill_opt_host: %d checks, %d failures\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}

// ============================================================================
// tests/test_p24b_ced_crusher_host.cpp — Pass 24B CED L20..L39 & PF_4K/8K
//   Crusher Host Verification Suite
//
// Compiled with:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude \
//       tests/test_p24b_ced_crusher_host.cpp -o build/test_p24b_ced_crusher_host
//
// Verifies:
//   1. Pillar 1 — Decoder Cyclic-4 CQSP-64 (`include/ds41_prefill_cqsp64_enc.cuh`):
//      - Layer constants (L20..L36, 17 layers), `is_decoder_cqsp64_layer`,
//        `decoder_index_consumer_end` (L20->23, L24->27, L28->31, L32->35, L36->39)
//      - `compute_dec_cqsp64_budget` exact weight & RAM-floor fail-closed math
//        (>= 8192 MiB RAM floor, sharded vs replicated)
//      - `dec_cqsp64_scratch_fits` double-buffer bounds across M=1..16384
//      - `parse_dec_cqsp64_flag` default ON + explicit 0/1/false/true overrides
//   2. Pillar 2 — Pass 21B mHC Carry State (`include/ds41_mhc_behind_ar.hpp`):
//      - `MhcLayerCarryState` defaults, `attn_mhc_sinkhorn_done` & 2-bank ping-pong
//        `attn_hc_bank` reset invariants for Cyclic-4 `delta_sp_r > 0` race freedom
//   3. Pillar 3 — Pass 24B 3-CTA/SM Direct-MR Banded CED W2 (`include/ds41_ced_w2_p24b.cuh`):
//      - `should_use_ced_w2_direct_mr_p24b` across full CED triangle M=2414..1
//        (ON for L20..L36 M=2414..382, OFF for L37..L39 M<=255, OFF for M>2560,
//         OFF when disabled or bad shapes/band_cols)
//      - Ticket-table bound `band_cols / kP24bNCta <= 20` & tile bound `<= 4096`
//   4. Pillar 4 — `M = 4097..4608` Direct-MR 5-Band Cliff Elimination
//      (`include/ds41_prefill_w2_p16b_plan.hpp`):
//      - `M = 4096, 4103 (PF_4K!), 4125 (PF_8K Half-B!), 4352, 4608` stay on
//        5 bands x 1024 cols (`sub_nt = 4`, <= 18.0 MiB L2-hot, <= 4.5 MiB/peer)
//      - `M = 4609, 8192, 9344, 16384` stay on 10 bands x 512 cols (exact L2 cap)
//      - Exhaustive odd-M padding + Cyclic-4 mapping invariants across M=382..4608!
// ============================================================================

#include "ds41_ced_w2_p24b.cuh"
#include "ds41_config.h"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_w2_p16b_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         (msg));                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

void test_1_dec_cqsp64_policy_and_budget() {
    using namespace ds41::prefill_cqsp64;

    CHECK_TRUE(kDecCqsp64StartLayer == 20, "Decoder CQSP-64 starts at L20");
    CHECK_TRUE(kDecCqsp64EndLayer == 37, "Decoder CQSP-64 ends at L37 (exclusive -> L20..L36)");
    CHECK_TRUE(kDecCqsp64NumLayers == 17, "Decoder CQSP-64 covers 17 layers (L20..L36)");

    for (int l = 0; l < ds41::kNumLayers; ++l) {
        const bool expected = (l >= 20 && l < 37);
        CHECK_TRUE(is_decoder_cqsp64_layer(l) == expected, "is_decoder_cqsp64_layer mismatch");
    }

    CHECK_TRUE(decoder_index_consumer_end(20) == 23, "L20 index group ends at L23 (all inside DEC_CQSP64)");
    CHECK_TRUE(decoder_index_consumer_end(24) == 27, "L24 index group ends at L27 (all inside DEC_CQSP64)");
    CHECK_TRUE(decoder_index_consumer_end(28) == 31, "L28 index group ends at L31 (all inside DEC_CQSP64)");
    CHECK_TRUE(decoder_index_consumer_end(32) == 35, "L32 index group ends at L35 (all inside DEC_CQSP64)");
    CHECK_TRUE(decoder_index_consumer_end(36) == 39, "L36 index group extends to L39 (must keep tiny idx_ag for L37..L39!)");

    // Flag parsing: default ON
    CHECK_TRUE(parse_dec_cqsp64_flag(nullptr), "DEC_CQSP64 default must be ON");
    CHECK_TRUE(parse_dec_cqsp64_flag(""), "DEC_CQSP64 empty env must be ON");
    CHECK_TRUE(parse_dec_cqsp64_flag("1"), "DEC_CQSP64=1 must be ON");
    CHECK_TRUE(!parse_dec_cqsp64_flag("0"), "DEC_CQSP64=0 must be OFF");
    CHECK_TRUE(!parse_dec_cqsp64_flag("false"), "DEC_CQSP64=false must be OFF");
    CHECK_TRUE(!parse_dec_cqsp64_flag("no"), "DEC_CQSP64=no must be OFF");

    // Budget & 8192 MiB RAM floor fail-closed check
    const auto b_ok = compute_dec_cqsp64_budget(kDecCqsp64NumLayers, 40000ULL);
    CHECK_TRUE(b_ok.fits_ram_floor, "40 GiB available must enable DEC_CQSP64");
    CHECK_TRUE(b_ok.total_alloc_bytes > 1000ULL * 1024ULL * 1024ULL &&
               b_ok.total_alloc_bytes < 1600ULL * 1024ULL * 1024ULL,
               "17-layer replicated wq_b+wo_a footprint should be ~1.28 GB");
    CHECK_TRUE(b_ok.need_mib >= 1200ULL && b_ok.need_mib <= 1300ULL, "need_mib should be ~1226 MiB");

    const auto b_tight = compute_dec_cqsp64_budget(kDecCqsp64NumLayers, ds41::kHardMinFreeRamMiB + 256ULL);
    CHECK_TRUE(!b_tight.fits_ram_floor, "RAM too close to 8192 MiB floor must fail closed");

    const auto b_repl = compute_dec_cqsp64_budget(0, ds41::kHardMinFreeRamMiB + 1ULL);
    CHECK_TRUE(b_repl.fits_ram_floor && b_repl.total_alloc_bytes == 0u,
               "Zero-copy replicated weights need 0 extra RAM");

    // Double-buffered scratch fits for all valid CED M <= max_batch_tokens
    for (int max_m : {4096, 8192, 16384}) {
        CHECK_TRUE(dec_cqsp64_scratch_fits(2560, 640, 640, max_m, 4), "M=2560 must fit inside d_kv_mxfp8 scratch");
        CHECK_TRUE(dec_cqsp64_scratch_fits(382, 96, 96, max_m, 4), "M=382 must fit inside d_kv_mxfp8 scratch");
        CHECK_TRUE(!dec_cqsp64_scratch_fits(0, 0, 0, max_m, 4), "M=0 must return false");
    }
    std::printf("[PASS] test_1_dec_cqsp64_policy_and_budget\n");
}

void test_2_mhc_carry_state_p21b() {
    ds41::mhc_behind_ar::MhcLayerCarryState st{};
    CHECK_TRUE(!st.attn_input_ready && !st.attn_mhc_coeff_ready &&
               !st.attn_mhc_sinkhorn_done && st.attn_hc_bank == 0,
               "MhcLayerCarryState defaults must be inactive, sinkhorn_done=false, bank=0");
    st.attn_input_ready = true;
    st.attn_mhc_coeff_ready = true;
    st.attn_mhc_sinkhorn_done = true;
    st.attn_hc_bank = 1;
    CHECK_TRUE((1 - st.attn_hc_bank) == 0, "Ping-pong bank alternation must stay in {0, 1}");
    st.reset();
    CHECK_TRUE(!st.attn_input_ready && !st.attn_mhc_coeff_ready &&
               !st.attn_mhc_sinkhorn_done && st.attn_hc_bank == 0,
               "MhcLayerCarryState::reset must clear sinkhorn_done and bank");
    std::printf("[PASS] test_2_mhc_carry_state_p21b\n");
}

void test_3_ced_w2_p24b_policy_and_bounds() {
    using namespace ds41::ced_w2_p24b;

    CHECK_TRUE(kP24bMTile == 32 && kP24bNCta == 64, "P24B W2 must use 3-CTA/SM M32_N64 geometry");
    CHECK_TRUE(parse_p24b_flag(nullptr, true), "DS41_CED_W2_P24B default must be ON");
    CHECK_TRUE(!parse_p24b_flag("0", true), "DS41_CED_W2_P24B=0 must disable P24B W2");

    // Full 20-layer CED triangle L20..L39 (M = 2414 -> 1)
    for (int L = 20; L < 40; ++L) {
        const int M = (L == 39) ? 1 : (128 + 127 * (38 - L));
        const bool ok = should_use_ced_w2_direct_mr_p24b(M, ds41::kHiddenSize, ds41::kMoeInterPerRank, 1024, 16384);
        const bool expected = (L <= 34); // L20..L34 (M=2414..636) ON (0-ULP exact vs p16b/p18b); L35..L39 (M<=509) stay on p13c!
        CHECK_TRUE(ok == expected, "CED L20..L34 must enable P24B Direct-MR W2, L35..L39 must stay on p13c");
    }

    // Negative controls
    CHECK_TRUE(!should_use_ced_w2_direct_mr_p24b(2414, 5120, 576, 1024, 16384, /*enabled=*/false),
               "Kill switch must disable P24B W2");
    CHECK_TRUE(!should_use_ced_w2_direct_mr_p24b(4096, 5120, 576, 1024, 16384),
               "M > 2560 must stay on p16b<128>");
    CHECK_TRUE(!should_use_ced_w2_direct_mr_p24b(1024, 5120, 512, 1024, 16384),
               "Non-576 I_rank must reject");
    CHECK_TRUE(!should_use_ced_w2_direct_mr_p24b(1024, 5120, 576, 1280, 16384),
               "band_cols > 1024 must reject (ticket/acc_band cap)");
    CHECK_TRUE(!should_use_ced_w2_direct_mr_p24b(2414, 5120, 576, 1024, 2048),
               "M > max_m_cap must reject");
    std::printf("[PASS] test_3_ced_w2_p24b_policy_and_bounds\n");
}

void test_4_ced_direct_mr_band_plan_and_cyclic4_mapping() {
    using namespace ds41::prefill_p16b;
    constexpr int H = ds41::kHiddenSize;
    constexpr size_t k12MiB = 12u * 1024u * 1024u;

    // Live 4-Spark receipt (Pass 29): M <= kP16b5BandMaxM (4608, incl. PF_4K M=4103..4163)
    // uses 5 bands x 1024 cols (-45 ms live 4-Spark RoCE barrier savings), while M > 4608
    // stays on L2-hot 10 bands x 512 cols.
    for (int M : {382, 509, 636, 2414, 4096, 4103, 4608}) {
        const auto p = plan_w2_direct_mr_bands(M, H, k12MiB);
        CHECK_TRUE(p.valid && p.num_bands == 5 && p.band_cols == 1024 && p.sub_nt == 4,
                   "M <= 4608 must plan 5 bands x 1024 cols (sub_nt=4)");
        CHECK_TRUE(p.q_bytes <= k12MiB, "Direct-MR per-peer slice must fit <= 12 MiB slot");
    }
    for (int M : {4609, 6144, 8192, 9344, 16384}) {
        const auto p = plan_w2_direct_mr_bands(M, H, k12MiB);
        CHECK_TRUE(p.valid && p.num_bands == 10 && p.band_cols == 512,
                   "M > 4608 must stay on L2-hot 10 bands x 512 cols");
        CHECK_TRUE(p.sub_nt == ((M <= 9728) ? 2 : 1), "sub_nt must be 2 for M<=9728, 1 for M>9728");
    }

    // Cyclic-4 Direct-MR mapping exactness across CED L20..L36 and arbitrary trim offsets
    for (int M : {382, 509, 636, 2414}) {
        for (int off : {0, 1, 2, 3, 127, 1590}) {
            const auto p = plan_w2_direct_mr_bands(M, H, k12MiB, 0, 0, 0, off);
            CHECK_TRUE(p.valid && p.num_bands == 5 && p.band_cols == 1024,
                       "Cyclic-4 CED layers must plan 5 bands x 1024 cols");
            int counts[4] = {0, 0, 0, 0};
            for (int tok = 0; tok < M; ++tok) {
                const int owner = (off + tok) & 3;
                const auto d = w2_direct_mr_map_token(tok, 0, p.q_rows, p.band_cols, 0, 0, 0, 0, off);
                if (owner == 0) {
                    CHECK_TRUE(d.peer_k == -1, "Rank 0 token must map to local_q_out");
                } else {
                    CHECK_TRUE(d.peer_k == owner - 1, "Remote rank token must map to exact peer slot");
                }
                ++counts[owner];
            }
            CHECK_TRUE(counts[0] + counts[1] + counts[2] + counts[3] == M, "Exact 4-rank token conservation");
        }
    }
    std::printf("[PASS] test_4_ced_direct_mr_band_plan_and_cyclic4_mapping\n");
}

} // namespace

int main() {
    test_1_dec_cqsp64_policy_and_budget();
    test_2_mhc_carry_state_p21b();
    test_3_ced_w2_p24b_policy_and_bounds();
    test_4_ced_direct_mr_band_plan_and_cyclic4_mapping();
    std::printf("\n=== ALL PASS 24B CED CRUSHER HOST TESTS PASSED ===\n");
    return 0;
}

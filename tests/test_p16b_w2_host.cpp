// ============================================================================
// tests/test_p16b_w2_host.cpp — Pass 16B Host Unit Test Suite
//   Verifies Direct-MR W2 band planning, bounds fallback guards, Split-AB &
//   odd-M (`M % 4 != 0`) token->quarter mapping bijections across all 4 ranks,
//   `GpuRingDirectTxSlot` ABI layout, and env defaults under -Wall -Wextra -Werror.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ds41::prefill_p16b;

static void test_band_plans_and_bounds() {
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr size_t k12MiB = 12u * 1024u * 1024u;

    // 1. Standard M = 4096, 8192, 16384 (contiguous SingleBatch / Mode 2)
    {
        auto p4k = plan_w2_direct_mr_bands(4096, H, k12MiB);
        assert(p4k.valid);
        assert(p4k.num_bands == 5);
        assert(p4k.band_cols == 1024);
        assert(p4k.sub_nt == 4);
        assert(p4k.q_rows == 1024);
        assert(p4k.q_bytes == 4u * 1024u * 1024u);
        assert(p4k.pad_zero_rows == 0);
        assert(p4k.pad_zero_count == 0u);
    }
    {
        auto p8k = plan_w2_direct_mr_bands(8192, H, k12MiB);
        assert(p8k.valid);
        assert(p8k.num_bands == 10);
        assert(p8k.band_cols == 512);
        assert(p8k.sub_nt == 2);
        assert(p8k.q_rows == 2048);
        assert(p8k.q_bytes == 4u * 1024u * 1024u);
        assert(p8k.pad_zero_rows == 0);
    }
    {
        auto p16k = plan_w2_direct_mr_bands(16384, H, k12MiB);
        assert(p16k.valid);
        assert(p16k.num_bands == 10);
        assert(p16k.band_cols == 512);
        assert(p16k.sub_nt == 1);
        assert(p16k.q_rows == 4096);
        assert(p16k.q_bytes == 8u * 1024u * 1024u);
        assert(p16k.q_bytes <= k12MiB);
        assert(p16k.pad_zero_rows == 0);
    }

    // 2. Mode 1 Split-AB (Ma=8192, Mb=8192 -> q_rows=4096, 10x512 = 8 MiB <= 12 MiB!)
    {
        auto pm1 = plan_w2_direct_mr_bands(16384, H, k12MiB, 8192, 8192);
        assert(pm1.valid);
        assert(pm1.num_bands == 10);
        assert(pm1.band_cols == 512);
        assert(pm1.sub_nt == 1);
        assert(pm1.q_rows == 4096);
        assert(pm1.split_m_a == 8192);
        assert(pm1.split_ma_sp == 2048);
        assert(pm1.split_mb_sp == 2048);
        assert(pm1.q_bytes == 8u * 1024u * 1024u);
        assert(pm1.pad_zero_rows == 0);
    }

    // 3. Odd M (M % 4 != 0) padding math
    for (int odd_m : {4097, 4098, 4099, 8193, 8195, 16385, 16387}) {
        auto po = plan_w2_direct_mr_bands(odd_m, H, k12MiB);
        assert(po.valid);
        const int expected_qr = (odd_m + 3) / 4;
        const int expected_pad = expected_qr * 4 - odd_m;
        assert(po.q_rows == expected_qr);
        assert(po.pad_zero_rows == expected_pad);
        assert(po.pad_zero_start_row == expected_qr - expected_pad);
        assert(po.pad_zero_start_elem == static_cast<size_t>(po.pad_zero_start_row) * static_cast<size_t>(po.band_cols));
        assert(po.pad_zero_count == static_cast<size_t>(expected_pad) * static_cast<size_t>(po.band_cols));
        assert(po.pad_zero_start_elem + po.pad_zero_count == po.q_elems);
        assert(po.q_bytes <= k12MiB);
    }

    // 4. Bounds fallback when band_bytes > mr_chunk!
    {
        auto p_small_mr = plan_w2_direct_mr_bands(16384, H, 4u * 1024u * 1024u);
        assert(!p_small_mr.valid); // 8 MiB > 4 MiB -> MUST fail closed to stage fallback!
    }
    {
        auto p_tiny_m = plan_w2_direct_mr_bands(5, H, k12MiB);
        assert(!p_tiny_m.valid); // M < 12 -> fail closed!
    }
    {
        auto p_bad_split = plan_w2_direct_mr_bands(8192, H, k12MiB, 4094, 4098);
        assert(!p_bad_split.valid); // non-multiple-of-4 split -> fail closed!
    }
    std::printf("[PASS] test_band_plans_and_bounds\n");
}

static void test_token_quarter_bijection_all_ranks() {
    // Verify 1-to-1 bijection matching `ds41_ring_stage_prefill_rs_f32_kernel` across all 4 self_ranks!
    for (int self_rank = 0; self_rank < 4; ++self_rank) {
        // Contiguous including odd M % 4 != 0
        for (int M : {64, 129, 4097}) {
            auto plan = plan_w2_direct_mr_bands(M, 5120, 12u * 1024u * 1024u);
            assert(plan.valid);
            std::vector<int> local_seen(static_cast<size_t>(plan.q_rows), 0);
            std::vector<int> tx_seen(static_cast<size_t>(3 * plan.q_rows), 0);
            for (int tok = 0; tok < M; ++tok) {
                auto d = w2_direct_mr_map_token(tok, self_rank, plan.q_rows, plan.band_cols, 256);
                assert(d.owner_rank >= 0 && d.owner_rank < 4);
                assert(d.local_row >= 0 && d.local_row < plan.q_rows);
                assert(d.elem_off == static_cast<size_t>(d.local_row) * static_cast<size_t>(plan.band_cols) + 256u);
                if (d.owner_rank == self_rank) {
                    assert(d.peer_k == -1);
                    local_seen[static_cast<size_t>(d.local_row)]++;
                } else {
                    assert(d.peer_k >= 0 && d.peer_k < 3);
                    assert(ds41::comm::ring_peer_rank(self_rank, d.peer_k) == d.owner_rank);
                    assert(ds41::comm::ring_peer_index(self_rank, d.owner_rank) == d.peer_k);
                    tx_seen[static_cast<size_t>(d.peer_k * plan.q_rows + d.local_row)]++;
                }
            }
            // Check every valid row hit exactly once and padding rows hit 0 times (zeroed by reserve_tx)
            for (int r = 0; r < 4; ++r) {
                for (int lr = 0; lr < plan.q_rows; ++lr) {
                    const int gtok = r * plan.q_rows + lr;
                    const int want = (gtok < M) ? 1 : 0;
                    if (r == self_rank) {
                        assert(local_seen[static_cast<size_t>(lr)] == want);
                    } else {
                        const int pk = ds41::comm::ring_peer_index(self_rank, r);
                        assert(tx_seen[static_cast<size_t>(pk * plan.q_rows + lr)] == want);
                    }
                }
            }
        }

        // Mode 1 Split-AB (Ma=128, Mb=192 -> Ma_sp=32, Mb_sp=48, q_rows=80)
        {
            const int Ma = 128, Mb = 192, M = Ma + Mb;
            auto plan = plan_w2_direct_mr_bands(M, 5120, 12u * 1024u * 1024u, Ma, Mb);
            assert(plan.valid);
            assert(plan.q_rows == 80);
            std::vector<int> local_seen(static_cast<size_t>(plan.q_rows), 0);
            std::vector<int> tx_seen(static_cast<size_t>(3 * plan.q_rows), 0);
            for (int tok = 0; tok < M; ++tok) {
                auto d = w2_direct_mr_map_token(
                    tok, self_rank, plan.q_rows, plan.band_cols, 0,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                if (d.owner_rank == self_rank) {
                    assert(d.peer_k == -1);
                    local_seen[static_cast<size_t>(d.local_row)]++;
                } else {
                    assert(ds41::comm::ring_peer_rank(self_rank, d.peer_k) == d.owner_rank);
                    tx_seen[static_cast<size_t>(d.peer_k * plan.q_rows + d.local_row)]++;
                }
            }
            for (int v : local_seen) assert(v == 1);
            for (int v : tx_seen) assert(v == 1);
        }
    }
    std::printf("[PASS] test_token_quarter_bijection_all_ranks\n");
}

static void test_env_and_abi() {
    static_assert(alignof(ds41::comm::GpuRingDirectTxSlot) == 64u, "64B aligned");
    static_assert(alignof(ds41::comm::GpuRingDevState) == 64u, "64B aligned");
    unsetenv("DS41_PREFILL_INBAND_SHARED_W2");
    unsetenv("DS41_W2_DIRECT_MR_TX");
    unsetenv("DS41_W2_BAND_DISCARD_L2");
    unsetenv("DS41_W2_OVERLAP_SM_RESERVE");
    assert(env_prefill_inband_shared_w2() == true);
    assert(env_w2_direct_mr_tx() == true);
    assert(env_w2_band_discard_l2() == true);
    assert(env_w2_overlap_sm_reserve(true) == 2);
    assert(env_w2_overlap_sm_reserve(false) == 8);
    setenv("DS41_W2_DIRECT_MR_TX", "0", 1);
    assert(env_w2_direct_mr_tx() == false);
    setenv("DS41_W2_BAND_DISCARD_L2", "0", 1);
    assert(env_w2_band_discard_l2() == false);
    setenv("DS41_W2_OVERLAP_SM_RESERVE", "4", 1);
    assert(env_w2_overlap_sm_reserve(true) == 4);
    unsetenv("DS41_W2_DIRECT_MR_TX");
    unsetenv("DS41_W2_BAND_DISCARD_L2");
    unsetenv("DS41_W2_OVERLAP_SM_RESERVE");
    std::printf("[PASS] test_env_and_abi\n");
}

int main() {
    test_band_plans_and_bounds();
    test_token_quarter_bijection_all_ranks();
    test_env_and_abi();
    std::printf("ALL Pass 16B host tests PASSED!\n");
    return 0;
}

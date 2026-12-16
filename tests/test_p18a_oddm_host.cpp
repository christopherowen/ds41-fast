// ============================================================================
// tests/test_p18a_oddm_host.cpp — Pass 18A Host Unit Test Suite
//   Verifies:
//     1. Odd-M Mode 1 Split-AB `plan_w2_direct_mr_bands` across all M % 4 in {0,1,2,3}
//        (M = 4096, 4097, 4098, 4099, 4116, 4117, 4118, 4119, 8192, 8225, 16213, 16383, 16384)
//        including exact q_rows, pad_zero_rows, pad_zero_start_row, pad_rank_mask,
//        pad_zero_start_elem/count, q_bytes <= 12 MiB, and every band slice bounds.
//     2. Exact 4-rank bijection of `w2_direct_mr_map_token` for odd-M Split-AB across
//        all 4 self_ranks + exact 0-ULP 4-rank Direct-MR reduce vs legacy staged FP32->BF16.
//     3. Fail-closed edge guards (`split_ma % 4 != 0`, tiny `split_mb` where `3*mb_sp > split_mb`,
//        `split_ma + split_mb != M`, `M < 12`, tiny MR cap).
//     4. Odd-M Split-AB `plan_w2_direct_mr_cdfp16` parity.
//     5. Odd-M `use_skip_h4b` disjoint-quarter offset invariant across all 4 ranks & both
//        microbatches A/B (guaranteeing ZERO overflow past M even on Rank 2!).
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ds41::prefill_p16b;
using namespace ds41::prefill_p16l;

static uint16_t f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t round_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

static void test_oddm_split_ab_plans() {
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr size_t k12MiB = 12u * 1024u * 1024u;

    const int test_ms[] = {
        4096, 4097, 4098, 4099,
        4116, 4117, 4118, 4119,
        8192, 8225,
        16213, 16383, 16384
    };

    for (int M : test_ms) {
        const auto split = ds41::pingpong::compute_microbatch_split(M, /*sp_active=*/true, 256);
        assert(split.valid);
        assert(split.a_tokens > 0 && split.b_tokens > 0);
        assert(split.a_tokens + split.b_tokens == M);
        assert((split.a_tokens % 4) == 0);

        const int Ma = split.a_tokens;
        const int Mb = split.b_tokens;
        const int expected_ma_sp = Ma / 4;
        const int expected_mb_sp = (Mb + 3) / 4;
        const int expected_q_rows = expected_ma_sp + expected_mb_sp;
        const int expected_pad = expected_mb_sp * 4 - Mb;
        assert(expected_pad == ((4 - (M % 4)) % 4));
        assert(expected_q_rows == (M + 3) / 4);

        const auto p = plan_w2_direct_mr_bands(M, H, k12MiB, Ma, Mb);
        assert(p.valid);
        assert(p.num_bands > 0 && p.num_bands <= kMaxDirectMrSpW2Bands);
        assert(p.tiles_per_band * 256 == p.band_cols);
        assert(p.num_bands * p.band_cols == H);
        assert(p.sub_nt >= 1 && p.sub_nt <= kDirectMrMaxSubNt && p.sub_nt <= p.tiles_per_band);
        assert(p.split_m_a == Ma);
        assert(p.split_ma_sp == expected_ma_sp);
        assert(p.split_mb_sp == expected_mb_sp);
        assert(p.q_rows == expected_q_rows);
        assert(p.q_elems == static_cast<size_t>(expected_q_rows) * static_cast<size_t>(p.band_cols));
        assert(p.q_bytes == p.q_elems * sizeof(float));
        assert(p.q_bytes <= k12MiB);
        assert(p.c4_trim_off == -1);
        assert(p.pad_zero_rows == expected_pad);
        assert(p.pad_zero_start_row == expected_q_rows - expected_pad);
        assert(p.pad_zero_start_row >= expected_ma_sp);
        assert(p.pad_rank_mask == ((expected_pad > 0) ? (1u << 3u) : 0u));
        assert(p.pad_zero_start_elem == static_cast<size_t>(p.pad_zero_start_row) * static_cast<size_t>(p.band_cols));
        assert(p.pad_zero_count == static_cast<size_t>(expected_pad) * static_cast<size_t>(p.band_cols));
        assert(p.pad_zero_start_elem + p.pad_zero_count == p.q_elems);

        // Verify every band slice is strictly within [0, H) and covers [0, H) exactly once.
        for (int bd = 0; bd < p.num_bands; ++bd) {
            const int c0 = bd * p.band_cols;
            const int c1 = c0 + p.band_cols;
            assert(c0 >= 0 && c1 <= H);
            assert((c0 % 256) == 0 && (p.band_cols % 256) == 0);
        }

        // Also check contiguous (SingleBatch / Mode 2 Half-B) plan on the same M.
        const auto pc = plan_w2_direct_mr_bands(M, H, k12MiB);
        assert(pc.valid);
        assert(pc.q_rows == (M + 3) / 4);
        assert(pc.pad_zero_rows == expected_pad);
        assert(pc.pad_rank_mask == ((expected_pad > 0) ? (1u << 3u) : 0u));
        assert(pc.pad_zero_start_elem + pc.pad_zero_count == pc.q_elems);

        // Also check Pass 16L Direct-MR CDFP-16 Split-AB plan on the same M.
        const auto p16l = plan_w2_direct_mr_cdfp16(M, H, k12MiB, 2u * 1024u * 1024u, Ma, Mb);
        assert(p16l.valid);
        assert(p16l.q_rows == expected_q_rows);
        assert(p16l.split_ma_sp == expected_ma_sp);
        assert(p16l.split_mb_sp == expected_mb_sp);
        assert(p16l.pad_zero_rows == expected_pad);
        assert(p16l.pad_zero_start_elem + p16l.pad_zero_count == p16l.q_elems);
    }

    // Fail-closed edge guards
    assert(!plan_w2_direct_mr_bands(4099, H, k12MiB, 2046, 2053).valid); // split_ma % 4 != 0
    assert(!plan_w2_direct_mr_bands(4099, H, k12MiB, 2048, 2050).valid); // split_ma + split_mb != M
    assert(!plan_w2_direct_mr_bands(13,   H, k12MiB, 8,    5).valid);    // 3 * mb_sp = 6 > 5
    assert(!plan_w2_direct_mr_bands(11,   H, k12MiB, 8,    3).valid);    // M < 12
    assert(!plan_w2_direct_mr_bands(16213, H, 4u * 1024u * 1024u, 8064, 8149).valid); // q_bytes > max_q_bytes
    assert(plan_w2_direct_mr_bands(15,   H, k12MiB, 8,    7).valid);     // 3 * 2 = 6 <= 7 -> valid!
    {
        auto p15 = plan_w2_direct_mr_bands(15, H, k12MiB, 8, 7);
        assert(p15.split_ma_sp == 2 && p15.split_mb_sp == 2 && p15.q_rows == 4);
        assert(p15.pad_zero_rows == 1 && p15.pad_zero_start_row == 3 && p15.pad_rank_mask == (1u << 3u));
    }

    std::printf("[PASS] test_oddm_split_ab_plans (13 sizes incl. 4099/8225/16213 + edge guards)\n");
}

static void test_oddm_split_ab_bijection_and_exact_reduce() {
    constexpr int H = 512; // 2 tiles of 256 so 2 bands x 256 cols runs fast while exercising every index path
    constexpr size_t k12MiB = 12u * 1024u * 1024u;

    // Test all 4 remainders M % 4 in {0, 1, 2, 3} with Mode 1 Split-AB
    struct Case { int Ma; int Mb; };
    const Case cases[] = {
        {128, 128}, // M=256 (rem 0, pad=0)
        {128, 129}, // M=257 (rem 1, pad=3)
        {128, 130}, // M=258 (rem 2, pad=2)
        {128, 131}, // M=259 (rem 3, pad=1)
        {2048, 2051}, // PF_4K=4099 (rem 3, pad=1)
    };

    for (const auto& tc : cases) {
        const int Ma = tc.Ma;
        const int Mb = tc.Mb;
        const int M = Ma + Mb;
        const auto plan = plan_w2_direct_mr_bands(M, H, k12MiB, Ma, Mb, /*preferred_bands=*/2);
        assert(plan.valid);
        assert(plan.num_bands == 2);
        assert(plan.band_cols == 256);

        // 1. Exhaustive bijection across all 4 self_ranks
        for (int self_rank = 0; self_rank < 4; ++self_rank) {
            std::vector<int> local_seen(static_cast<size_t>(plan.q_rows), 0);
            std::vector<int> tx_seen(static_cast<size_t>(3 * plan.q_rows), 0);
            for (int tok = 0; tok < M; ++tok) {
                const auto d = w2_direct_mr_map_token(
                    tok, self_rank, plan.q_rows, plan.band_cols, 128,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                assert(d.owner_rank >= 0 && d.owner_rank < 4);
                assert(d.local_row >= 0 && d.local_row < plan.q_rows);
                assert(d.elem_off == static_cast<size_t>(d.local_row) * static_cast<size_t>(plan.band_cols) + 128u);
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
            for (int r = 0; r < 4; ++r) {
                const int valid_mb = std::max(0, std::min(plan.split_mb_sp, Mb - r * plan.split_mb_sp));
                const int valid_rows = plan.split_ma_sp + valid_mb;
                for (int lr = 0; lr < plan.q_rows; ++lr) {
                    const int want = (lr < valid_rows) ? 1 : 0;
                    if (r == self_rank) {
                        assert(local_seen[static_cast<size_t>(lr)] == want);
                    } else {
                        const int pk = ds41::comm::ring_peer_index(self_rank, r);
                        assert(tx_seen[static_cast<size_t>(pk * plan.q_rows + lr)] == want);
                    }
                    if (want == 0) {
                        assert(r == 3);
                        assert(lr >= plan.pad_zero_start_row);
                    }
                }
            }
        }

        // 2. Full 4-rank bit-exact FP32->BF16 reduce simulation (Direct-MR vs legacy staged RS)
        if (M > 300) continue; // full element-level simulation for all 4 remainders 256..259
        std::array<std::vector<float>, 4> rank_full;
        for (int r = 0; r < 4; ++r) {
            rank_full[static_cast<size_t>(r)].resize(static_cast<size_t>(M) * H);
            for (int tok = 0; tok < M; ++tok) {
                for (int c = 0; c < H; ++c) {
                    const uint32_t h = static_cast<uint32_t>((r + 1) * 73856093u ^ (tok + 17) * 19349663u ^ (c + 3) * 83492791u);
                    rank_full[static_cast<size_t>(r)][static_cast<size_t>(tok) * H + c] =
                        (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 16384.0f);
                }
            }
        }

        std::array<std::vector<uint16_t>, 4> dmr_a, dmr_b;
        for (int r = 0; r < 4; ++r) {
            dmr_a[static_cast<size_t>(r)].assign(static_cast<size_t>(plan.split_ma_sp) * H, 0xBEEFu);
            dmr_b[static_cast<size_t>(r)].assign(static_cast<size_t>(plan.split_mb_sp) * H, 0xBEEFu);
        }

        for (int bd = 0; bd < plan.num_bands; ++bd) {
            const int cbase = bd * plan.band_cols;
            // Poison local_q and tx with NaN-like sentinel to prove reserve_tx zeroing covers all pad rows!
            std::array<std::vector<float>, 4> local_q;
            std::array<std::vector<float>, 4> tx_buf;
            for (int r = 0; r < 4; ++r) {
                local_q[static_cast<size_t>(r)].assign(plan.q_elems, 9999.0f);
                tx_buf[static_cast<size_t>(r)].assign(3u * plan.q_elems, -9999.0f);
                // Simulate ds41_ring_reserve_tx_slot_kernel padding zeroing
                if (plan.pad_zero_count > 0u && plan.pad_rank_mask != 0u) {
                    for (uint32_t pr = 0u; pr < 4u; ++pr) {
                        if (((plan.pad_rank_mask >> pr) & 1u) == 0u) continue;
                        if (static_cast<uint32_t>(r) == pr) {
                            std::fill(local_q[static_cast<size_t>(r)].begin() + static_cast<ptrdiff_t>(plan.pad_zero_start_elem),
                                      local_q[static_cast<size_t>(r)].begin() + static_cast<ptrdiff_t>(plan.pad_zero_start_elem + plan.pad_zero_count),
                                      0.0f);
                        } else {
                            const int pk = ds41::comm::ring_peer_index(r, static_cast<int>(pr));
                            const size_t base = static_cast<size_t>(pk) * plan.q_elems + plan.pad_zero_start_elem;
                            std::fill(tx_buf[static_cast<size_t>(r)].begin() + static_cast<ptrdiff_t>(base),
                                      tx_buf[static_cast<size_t>(r)].begin() + static_cast<ptrdiff_t>(base + plan.pad_zero_count),
                                      0.0f);
                        }
                    }
                }
                // Simulate Slot-5 Direct-MR scatter from rank r
                for (int tok = 0; tok < M; ++tok) {
                    for (int cb = 0; cb < plan.band_cols; ++cb) {
                        const auto d = w2_direct_mr_map_token(
                            tok, r, plan.q_rows, plan.band_cols, cb,
                            plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                        const float v = rank_full[static_cast<size_t>(r)][static_cast<size_t>(tok) * H + cbase + cb];
                        if (d.peer_k < 0) {
                            local_q[static_cast<size_t>(r)][d.elem_off] = v;
                        } else {
                            tx_buf[static_cast<size_t>(r)][static_cast<size_t>(d.peer_k) * plan.q_elems + d.elem_off] = v;
                        }
                    }
                }
            }
            // Simulate RoCE exchange + ds41_ring_reduce_rs_f32_to_bf16_direct_kernel on all 4 ranks
            for (int r = 0; r < 4; ++r) {
                const float* src[4];
                src[r] = local_q[static_cast<size_t>(r)].data();
                for (int k = 0; k < 3; ++k) {
                    const int peer = ds41::comm::ring_peer_rank(r, k);
                    const int peer_to_me = ds41::comm::ring_peer_index(peer, r);
                    src[peer] = tx_buf[static_cast<size_t>(peer)].data() + static_cast<size_t>(peer_to_me) * plan.q_elems;
                }
                for (size_t i = 0; i < plan.q_elems; ++i) {
                    const float sum = (src[0][i] + src[1][i]) + (src[2][i] + src[3][i]);
                    const uint16_t bv = f32_to_bf16_rn(sum);
                    const int row = static_cast<int>(i / static_cast<size_t>(plan.band_cols));
                    const int col = static_cast<int>(i - static_cast<size_t>(row) * static_cast<size_t>(plan.band_cols));
                    if (row >= plan.split_ma_sp) {
                        const int rb = row - plan.split_ma_sp;
                        dmr_b[static_cast<size_t>(r)][static_cast<size_t>(rb) * H + cbase + col] = bv;
                    } else {
                        dmr_a[static_cast<size_t>(r)][static_cast<size_t>(row) * H + cbase + col] = bv;
                    }
                }
            }
        }

        // Compare 0-ULP bit-for-bit against canonical reference across ALL 4 ranks!
        for (int r = 0; r < 4; ++r) {
            for (int lr = 0; lr < plan.split_ma_sp; ++lr) {
                const int tok = r * plan.split_ma_sp + lr;
                for (int c = 0; c < H; ++c) {
                    const float s = (rank_full[0][static_cast<size_t>(tok) * H + c] +
                                     rank_full[1][static_cast<size_t>(tok) * H + c]) +
                                    (rank_full[2][static_cast<size_t>(tok) * H + c] +
                                     rank_full[3][static_cast<size_t>(tok) * H + c]);
                    assert(dmr_a[static_cast<size_t>(r)][static_cast<size_t>(lr) * H + c] == f32_to_bf16_rn(s));
                }
            }
            for (int rb = 0; rb < plan.split_mb_sp; ++rb) {
                const int tb = r * plan.split_mb_sp + rb;
                for (int c = 0; c < H; ++c) {
                    uint16_t want = 0u;
                    if (tb < Mb) {
                        const int tok = Ma + tb;
                        const float s = (rank_full[0][static_cast<size_t>(tok) * H + c] +
                                         rank_full[1][static_cast<size_t>(tok) * H + c]) +
                                        (rank_full[2][static_cast<size_t>(tok) * H + c] +
                                         rank_full[3][static_cast<size_t>(tok) * H + c]);
                        want = f32_to_bf16_rn(s);
                    }
                    assert(dmr_b[static_cast<size_t>(r)][static_cast<size_t>(rb) * H + c] == want);
                }
            }
        }
    }
    std::printf("[PASS] test_oddm_split_ab_bijection_and_exact_reduce (0-ULP across all M%%4 in {0,1,2,3})\n");
}

static void test_skip_h4b_disjoint_quarter_bounds() {
    const int test_ms[] = {
        256, 257, 258, 259,
        4096, 4097, 4098, 4099,
        4116, 4117, 4118, 4119,
        8192, 8225, 16213, 16383, 16384
    };
    for (int M : test_ms) {
        const auto split = ds41::pingpong::compute_microbatch_split(M, /*sp_active=*/true, 64);
        assert(split.valid);
        const int Ma = split.a_tokens;
        const int Mb = split.b_tokens;
        const int Ma_stride = (Ma + 3) / 4;
        const int Mb_stride = (Mb + 3) / 4;
        assert(2 * Ma_stride <= Ma);
        assert(2 * Mb_stride <= Mb);

        // Verify on EVERY rank R in {0..3} that:
        //   1. mbA.post, mbA.ffn_post, mbB.post, mbB.ffn_post are pairwise 100% DISJOINT!
        //   2. ALL four ranges lie strictly inside [0, M) (ZERO OOB even if max_M == M!).
        for (int R = 0; R < 4; ++R) {
            const int ma_sp = std::max(0, std::min(Ma_stride, Ma - R * Ma_stride));
            const int mb_sp = std::max(0, std::min(Mb_stride, Mb - R * Mb_stride));
            const int alt_q = (R == 0) ? 1 : 0;

            const int a_post_lo = 0 + R * Ma_stride;
            const int a_post_hi = a_post_lo + ma_sp;
            const int a_ffn_lo  = 0 + alt_q * Ma_stride;
            const int a_ffn_hi  = a_ffn_lo + ma_sp;

            const int b_post_lo = Ma + R * Mb_stride;
            const int b_post_hi = b_post_lo + mb_sp;
            const int b_ffn_lo  = Ma + alt_q * Mb_stride;
            const int b_ffn_hi  = b_ffn_lo + mb_sp;

            assert(a_post_lo >= 0 && a_post_hi <= Ma);
            assert(a_ffn_lo  >= 0 && a_ffn_hi  <= Ma);
            assert(b_post_lo >= Ma && b_post_hi <= M);
            assert(b_ffn_lo  >= Ma && b_ffn_hi  <= M);

            // Pairwise disjointness within A and within B
            assert(a_post_hi <= a_ffn_lo || a_ffn_hi <= a_post_lo);
            assert(b_post_hi <= b_ffn_lo || b_ffn_hi <= b_post_lo);
        }
    }
    std::printf("[PASS] test_skip_h4b_disjoint_quarter_bounds (all 4 ranks, M%%4 in {0,1,2,3}, 0 OOB)\n");
}

int main() {
    test_oddm_split_ab_plans();
    test_oddm_split_ab_bijection_and_exact_reduce();
    test_skip_h4b_disjoint_quarter_bounds();
    std::printf("ALL Pass 18A host tests PASSED!\n");
    return 0;
}

// ============================================================================
// Pass 15M Host Unit Tests:
//   1. Cyclic-4 SP (`owner(m) = m & 3`, `local = m >> 2`) ownership, range,
//      ±1-row load balance, and 0-byte per-layer CED trim across M=128..16384
//      and L=20..39 lightcone W_in(L) = 128 + 127*(39-L).
//   2. 1-shot Block-SP -> Cyclic-4 SP All-to-All pack/exchange/unpack bijection
//      (including Ping-Pong Half-B entry and arbitrary cur_off/new_off).
//   3. Cyclic-4 QKV/MoE/Wo scatter/gather row-order bijection.
//   4. Zero-host inline `win_prev` formula exactness vs legacy CPU table +
//      CED rebase + split M_q<M layers + Ping-Pong Half A/B rebase.
//   5. Ping-Pong A/B independent quarter Sparse-A2A Engram layout bijection.
// ============================================================================
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ds41_prefill_cyclic4_ced.cuh"

namespace c4 = ds41::cyclic4_ced;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void test_cyclic4_math_and_balance() {
    // Exhaustive over dense small range [128..320] + key large prompt/chunk sizes up to 16384
    std::vector<int> ms;
    for (int m = 128; m <= 320; ++m) ms.push_back(m);
    const int extra[] = {
        383, 384, 385, 509, 512, 639, 640, 641, 763, 767, 768, 890, 1017,
        1024, 1144, 1271, 1398, 1525, 1652, 1779, 1906, 2033, 2048, 2160,
        2287, 2414, 2541, 2560, 3071, 4095, 4096, 4102, 6144, 8191, 8192,
        12288, 16383, 16384
    };
    for (int m : extra) ms.push_back(m);

    for (int M : ms) {
        // Sample offsets including 0..15, M-16..M, and 127-step CED offsets
        std::vector<int> offs;
        for (int o = 0; o <= std::min(M, 16); ++o) offs.push_back(o);
        for (int o = std::max(0, M - 16); o <= M; ++o) offs.push_back(o);
        for (int o = 0; o < M; o += 127) offs.push_back(o);
        for (int o = 1; o < M; o += 131) offs.push_back(o);

        for (int off : offs) {
            const int cur_M = M - off;
            int sum_cnt = 0;
            int min_cnt = cur_M + 1;
            int max_cnt = -1;
            const int stride = c4::c4_stride(cur_M);

            std::vector<int> seen(static_cast<size_t>(cur_M), 0);
            for (int r = 0; r < 4; ++r) {
                const int ls = c4::c4_l_start(off, r);
                const int le = c4::c4_l_end(M, r);
                const int cnt = c4::c4_count(off, M, r);
                check(cnt == std::max(0, le - ls), "c4_count == max(0, le - ls)");
                check(cnt <= stride, "c4_count <= c4_stride");
                sum_cnt += cnt;
                min_cnt = std::min(min_cnt, cnt);
                max_cnt = std::max(max_cnt, cnt);

                for (int i = 0; i < cnt; ++i) {
                    const int l = ls + i;
                    const int m = c4::c4_global_row(r, l);
                    check(m >= off && m < M, "global row in [off, M)");
                    check(c4::c4_owner(m) == r, "owner(m) == r");
                    check(c4::c4_local_slot(m) == l, "local_slot(m) == l");
                    const int g = m - off;
                    check(seen[static_cast<size_t>(g)] == 0, "unique ownership");
                    seen[static_cast<size_t>(g)] = 1;
                }
            }
            check(sum_cnt == cur_M, "sum of 4 rank counts == cur_M");
            check(max_cnt - min_cnt <= 1, "exact +-1 row load balance across 4 ranks");
            check(max_cnt == stride, "stride == max(cnt_r)");
            for (int g = 0; g < cur_M; ++g) {
                check(seen[static_cast<size_t>(g)] == 1, "every row covered exactly once");
            }
        }
    }
}

static void test_l20_to_l39_lightcone_zero_byte_trim() {
    // Verify exact lightcone formulas
    check(c4::ced_win_tail(20) == 2541, "W_in(20) == 2541");
    check(c4::ced_win_tail(39) == 128, "W_in(39) == 128");
    check(c4::ced_compute_tail(39) == 1, "Q_out(39) == 1");
    for (int L = 20; L < 39; ++L) {
        check(c4::ced_win_tail(L) == 128 + 127 * (39 - L), "W_in(L) formula");
        check(c4::ced_compute_tail(L) == c4::ced_win_tail(L + 1), "Q_out(L) == W_in(L+1)");
    }

    // Simulate full 4-rank L20..L39 execution for diverse (M, P, p0) scenarios
    struct Scenario { int M; int P; int p0; };
    const Scenario scenarios[] = {
        {128,   128,   0},
        {512,   512,   0},
        {640,   640,   0},
        {1024,  1024,  0},
        {2048,  2048,  0},
        {2541,  2541,  0},
        {4096,  4096,  0},
        {4102,  4102,  0},
        {8192,  8192,  0},
        {16384, 16384, 0},
        {4096,  6000,  0},      // partial tail survives at L20 (637 rows)
        {4096,  5900,  0},      // enters Cyclic-4 at L20 (737 rows), exits at L21 (610 < 640)
        {8192,  12000, 0},      // 0 surviving rows -> immediate early stop at L20
        {4096,  16384, 12288},  // final chunk of 16K prompt
        {4096,  131072, 126976} // final chunk of 128K prompt
    };

    for (const auto& sc : scenarios) {
        const int M = sc.M;
        const int P = sc.P;
        const int p0 = sc.p0;
        const int sp_min_m = 640;

        // Ground-truth replicated state: row m starts with tag (m + 100000)
        std::vector<uint64_t> ref_state(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) ref_state[static_cast<size_t>(m)] = static_cast<uint64_t>(m + 100000);

        // 4 ranks' Cyclic-4 local storage indexed by local slot l = m >> 2
        std::array<std::vector<uint64_t>, 4> rank_h4;
        for (int r = 0; r < 4; ++r) {
            rank_h4[static_cast<size_t>(r)].assign(static_cast<size_t>((M + 3) / 4 + 1), 0ULL);
        }

        auto win_off_for = [&](int L, int cur_off) -> int {
            const int R = c4::ced_win_tail(L);
            const int min_pos = std::max(0, P - R);
            const int raw_off = min_pos - p0;
            if (raw_off <= cur_off) return cur_off;
            if (raw_off >= M) return M;
            if (M <= 128) return cur_off;
            return raw_off;
        };
        auto q_off_for = [&](int L, int cur_off) -> int {
            const int R = c4::ced_compute_tail(L);
            const int min_pos = std::max(0, P - R);
            const int raw_off = min_pos - p0;
            if (raw_off <= cur_off) return cur_off;
            if (raw_off >= M) return M;
            if (M <= 128) return cur_off;
            return raw_off;
        };

        // Enter Cyclic-4 at L20
        int cur_off = win_off_for(20, 0);
        if (cur_off >= M) continue; // immediate stop

        bool in_c4 = (M - cur_off >= sp_min_m);
        std::vector<uint64_t> rep_h4 = ref_state;
        if (in_c4) {
            for (int m = cur_off; m < M; ++m) {
                const int r = c4::c4_owner(m);
                const int l = c4::c4_local_slot(m);
                rank_h4[static_cast<size_t>(r)][static_cast<size_t>(l)] = ref_state[static_cast<size_t>(m)];
            }
        }

        int collectives_in_c4 = 0;
        for (int L = 20; L < 40; ++L) {
            const int new_off = win_off_for(L, cur_off);
            if (new_off >= M) break;
            cur_off = new_off;
            const int cur_M = M - cur_off;

            // Exit Cyclic-4 ONLY at L=36 or when cur_M < sp_min_m
            if (in_c4 && (L >= 36 || cur_M < sp_min_m)) {
                ++collectives_in_c4;
                // Reassemble into rep_h4[cur_off..M)
                for (int r = 0; r < 4; ++r) {
                    const int ls = c4::c4_l_start(cur_off, r);
                    const int cnt = c4::c4_count(cur_off, M, r);
                    for (int i = 0; i < cnt; ++i) {
                        const int m = c4::c4_global_row(r, ls + i);
                        rep_h4[static_cast<size_t>(m)] = rank_h4[static_cast<size_t>(r)][static_cast<size_t>(ls + i)];
                    }
                }
                in_c4 = false;
            }

            const int off_q = q_off_for(L, cur_off);
            if (off_q >= M) break;

            // Update surviving Q rows [off_q..M) in BOTH reference and Cyclic-4 (0-byte pointer advance!)
            const uint64_t layer_mix = static_cast<uint64_t>(L + 1) * 0x9E3779B97F4A7C15ULL;
            for (int m = off_q; m < M; ++m) {
                ref_state[static_cast<size_t>(m)] ^= (layer_mix + static_cast<uint64_t>(m));
            }
            if (in_c4) {
                for (int r = 0; r < 4; ++r) {
                    const int ls_win = c4::c4_l_start(cur_off, r);
                    const int delta_r = c4::c4_delta_local(cur_off, off_q, r);
                    const int ls_q = ls_win + delta_r;
                    check(ls_q == c4::c4_l_start(off_q, r), "delta_local advances exactly to l_start(off_q)");
                    const int cnt_q = c4::c4_count(off_q, M, r);
                    for (int i = 0; i < cnt_q; ++i) {
                        const int m = c4::c4_global_row(r, ls_q + i);
                        rank_h4[static_cast<size_t>(r)][static_cast<size_t>(ls_q + i)] ^=
                            (layer_mix + static_cast<uint64_t>(m));
                    }
                }
            } else {
                for (int m = off_q; m < M; ++m) {
                    rep_h4[static_cast<size_t>(m)] ^= (layer_mix + static_cast<uint64_t>(m));
                }
            }

            cur_off = off_q;
        }

        // At most ONE exit gather collective across the entire L20..L39 trapezoid!
        check(collectives_in_c4 <= 1, "at most 1 exit gather collective in L20..L39");

        // Final surviving rows must be 100% bit-exact with reference!
        check(!in_c4, "cleanly exited Cyclic-4 before final collapse");
        for (int m = cur_off; m < M; ++m) {
            check(rep_h4[static_cast<size_t>(m)] == ref_state[static_cast<size_t>(m)],
                  "final surviving row bit-exact vs reference");
        }
    }
}

static void test_block_to_cyclic4_a2a_plan() {
    struct Case { int M; int cur_off; int new_off; };
    const Case cases[] = {
        {640,   0,    0},
        {640,   0,    1},
        {763,   0,    127},
        {1024,  0,    7},
        {2048,  0,    15},
        {2541,  0,    0},
        {4096,  0,    1555},
        {4102,  0,    1561},
        {8192,  4096, 5651}, // Ping-Pong Half-B -> Cyclic-4 @ 8K!
        {8192,  4096, 4096}, // Ping-Pong Half-B exact boundary
        {16384, 8192, 13843}, // Ping-Pong Half-B -> Cyclic-4 @ 16K!
        {8192,  0,    5651},
        {4096,  127,  2000}
    };

    for (const auto& tc : cases) {
        const int M = tc.M;
        const int cur_off = tc.cur_off;
        const int new_off = tc.new_off;
        const int cur_M = M - cur_off;
        const int old_stride = (cur_M + 3) / 4;

        // Each rank src starts with Block-SP slice [cur_off + src*old_stride .. min(M, cur_off + (src+1)*old_stride))
        std::array<c4::BlockToCyclic4Plan, 4> plans;
        for (int r = 0; r < 4; ++r) {
            plans[static_cast<size_t>(r)] = c4::BlockToCyclic4Plan::build(cur_off, new_off, M, r);
        }

        // All 4 ranks MUST agree on identical pair_cap!
        const int pair_cap = plans[0].pair_cap;
        for (int r = 1; r < 4; ++r) {
            check(plans[static_cast<size_t>(r)].pair_cap == pair_cap, "all ranks agree on pair_cap");
        }
        check(pair_cap > 0, "pair_cap > 0 for non-empty keep");
        check(pair_cap <= (old_stride + 3) / 4 + 1, "pair_cap bounded by ~old_stride/4");

        // Simulate A2A TX buffers [src][dst][pair_cap] -> RX [dst][src][pair_cap]
        std::array<std::vector<int32_t>, 4> tx, rx;
        for (int r = 0; r < 4; ++r) {
            tx[static_cast<size_t>(r)].assign(static_cast<size_t>(4 * pair_cap), -1);
            rx[static_cast<size_t>(r)].assign(static_cast<size_t>(4 * pair_cap), -1);
        }

        // Pack (exact host mirror of rt_cyclic4_pack_block_to_c4_h4_kernel)
        for (int src = 0; src < 4; ++src) {
            const int s_lo = cur_off + src * old_stride;
            const int s_hi = std::min(M, cur_off + (src + 1) * old_stride);
            const auto& send_r = plans[static_cast<size_t>(src)].send_r;
            for (int dst = 0; dst < 4; ++dst) {
                for (int r_idx = 0; r_idx < send_r.cnt[dst]; ++r_idx) {
                    const int m = c4::c4_global_row(dst, send_r.l_beg[dst] + r_idx);
                    check(m >= s_lo && m < s_hi, "packed row owned by src in Block-SP");
                    check(m >= new_off && m < M, "packed row in surviving [new_off, M)");
                    check(c4::c4_owner(m) == dst, "packed row targets correct Cyclic-4 dst");
                    tx[static_cast<size_t>(src)][static_cast<size_t>(dst * pair_cap + r_idx)] = m;
                }
            }
        }

        // Exchange (All-to-All)
        for (int src = 0; src < 4; ++src) {
            for (int dst = 0; dst < 4; ++dst) {
                for (int k = 0; k < pair_cap; ++k) {
                    rx[static_cast<size_t>(dst)][static_cast<size_t>(src * pair_cap + k)] =
                        tx[static_cast<size_t>(src)][static_cast<size_t>(dst * pair_cap + k)];
                }
            }
        }

        // Unpack (exact host mirror of rt_cyclic4_unpack_block_to_c4_h4_kernel)
        for (int dst = 0; dst < 4; ++dst) {
            const auto& pl = plans[static_cast<size_t>(dst)];
            check(pl.new_l_start == c4::c4_l_start(new_off, dst), "new_l_start exact");
            check(pl.new_local_cnt == c4::c4_count(new_off, M, dst), "new_local_cnt exact");
            std::vector<int32_t> local_buf(static_cast<size_t>(pl.new_local_cnt), -1);
            for (int src = 0; src < 4; ++src) {
                const int cnt = pl.recv_r.cnt[src];
                const int l_beg = pl.recv_r.l_beg[src];
                for (int r_idx = 0; r_idx < cnt; ++r_idx) {
                    const int slot = (l_beg + r_idx) - pl.new_l_start;
                    check(slot >= 0 && slot < pl.new_local_cnt, "unpack slot in bounds");
                    check(local_buf[static_cast<size_t>(slot)] == -1, "unpack slot written once");
                    local_buf[static_cast<size_t>(slot)] =
                        rx[static_cast<size_t>(dst)][static_cast<size_t>(src * pair_cap + r_idx)];
                }
            }
            for (int slot = 0; slot < pl.new_local_cnt; ++slot) {
                const int expected_m = c4::c4_global_row(dst, pl.new_l_start + slot);
                check(local_buf[static_cast<size_t>(slot)] == expected_m,
                      "unpacked Cyclic-4 row matches exact global index");
            }
        }
    }
}

static void test_cyclic4_scatter_gather_bijection() {
    // Verify rt_cyclic4_pack_f32_rows_kernel / rt_cyclic4_unpack_bf16_rows_kernel /
    // rt_cyclic4_unpack_qkv_ag_kernel / rt_cyclic4_wo_a2a_pack_kernel index math
    const int cases[][2] = {
        {0, 640}, {127, 2541}, {1555, 4096}, {5651, 8192}, {13843, 16384}, {3, 767}
    };
    for (const auto& tc : cases) {
        const int trim_off = tc[0];
        const int M = tc[1];
        const int cur_M = M - trim_off;
        const int stride = c4::c4_stride(cur_M);

        // 1. Pack global [0..cur_M) -> [4, stride] (ReduceScatter / Wo-A2A pack)
        std::vector<int32_t> packed(static_cast<size_t>(4 * stride), -1);
        for (int r = 0; r < 4; ++r) {
            const int ls = c4::c4_l_start(trim_off, r);
            const int cnt = c4::c4_count(trim_off, M, r);
            for (int slot = 0; slot < stride; ++slot) {
                if (slot < cnt) {
                    const int m = c4::c4_global_row(r, ls + slot);
                    const int g = m - trim_off;
                    packed[static_cast<size_t>(r * stride + slot)] = g;
                }
            }
        }

        // 2. Unpack [4, stride] -> global [0..cur_M) (AllGather unpack)
        for (int g = 0; g < cur_M; ++g) {
            const int m = trim_off + g;
            const int owner = m & 3;
            const int l_start = (trim_off + 3 - owner) >> 2;
            const int slot = (m >> 2) - l_start;
            check(slot >= 0 && slot < stride, "AG unpack slot in bounds");
            const int32_t got_g = packed[static_cast<size_t>(owner * stride + slot)];
            check(got_g == g, "Cyclic-4 pack + unpack is exact identity on [0..cur_M)");
        }
    }
}

static void test_inline_win_prev_exactness() {
    constexpr int W = ds41::kSwaWindow; // 128
    const int p0_cases[] = {0, 1, 7, 63, 126, 127, 128, 255, 1024, 4096, 65536, 126976};
    const int m_cases[]  = {2, 16, 127, 128, 129, 256, 513, 1024, 2541};

    for (int p0 : p0_cases) {
        for (int M : m_cases) {
            // 1. Build legacy CPU h_win_prev table
            std::vector<int32_t> h_win_prev(static_cast<size_t>(M) * W, -1);
            for (int m = 0; m < M; ++m) {
                const int pm = p0 + m;
                const int win_start = std::max(0, pm - W + 1);
                const int win_len = pm - win_start + 1;
                const int first_in_batch = std::max(0, p0 - win_start);
                for (int w = first_in_batch; w < win_len; ++w) {
                    h_win_prev[static_cast<size_t>(m) * W + w] = (win_start + w) - p0;
                }
            }

            // Verify 0-diff at delta = 0
            for (int m = 0; m < M; ++m) {
                const int pm = p0 + m;
                const int win_start = std::max(0, pm - W + 1);
                const int win_len = pm - win_start + 1;
                for (int w = 0; w < win_len; ++w) {
                    const int32_t ref = h_win_prev[static_cast<size_t>(m) * W + w];
                    const int32_t got = c4::inline_win_prev_entry(pm, w, p0);
                    check(got == ref, "inline_win_prev matches legacy CPU table (delta=0)");
                    // Also check raw `(win_start + w) - p0` negative-vs-nonnegative equivalence used in FlashAttn kernels
                    const int32_t raw = (win_start + w) - p0;
                    check((raw >= 0) == (ref >= 0), "raw formula sign matches ref");
                    if (ref >= 0) check(raw == ref, "raw formula value matches ref");
                }
            }

            // 2. Verify CED delta rebasing (`inline_win_p0 += delta`) AND split `M_q < M` (q_off > cur_off)!
            const int deltas[] = {1, 64, 127, 128, M / 2};
            for (int delta : deltas) {
                if (delta >= M) continue;
                const int new_M = M - delta;
                const int rebased_p0 = p0 + delta;
                for (int m = 0; m < new_M; ++m) {
                    const int orig_m = m + delta;
                    const int pm = p0 + orig_m;
                    const int win_start = std::max(0, pm - W + 1);
                    const int win_len = pm - win_start + 1;
                    for (int w = 0; w < win_len; ++w) {
                        int32_t ref = h_win_prev[static_cast<size_t>(orig_m) * W + w];
                        if (ref >= 0) {
                            ref = (ref >= delta) ? (ref - delta) : -1;
                        }
                        const int32_t got = c4::inline_win_prev_entry(pm, w, rebased_p0);
                        check(got == ref, "inline_win_prev exact after CED delta rebase");
                    }
                }

                // Split window-KV/query layer: KV window starts at `delta` (chunk_p0 = p0 + delta),
                // queries start at `delta + q_extra` (still indexing `d_kv_win_cur_` from `delta`!)
                const int q_extra = std::min(127, new_M - 1);
                for (int mq = 0; mq < new_M - q_extra; ++mq) {
                    const int orig_m = delta + q_extra + mq;
                    const int pm = p0 + orig_m;
                    const int win_start = std::max(0, pm - W + 1);
                    const int win_len = pm - win_start + 1;
                    for (int w = 0; w < win_len; ++w) {
                        int32_t ref = h_win_prev[static_cast<size_t>(orig_m) * W + w];
                        if (ref >= 0) {
                            ref = (ref >= delta) ? (ref - delta) : -1;
                        }
                        const int32_t got = c4::inline_win_prev_entry(pm, w, rebased_p0);
                        check(got == ref, "inline_win_prev exact on split M_q < M CED layer");
                    }
                }
            }
        }
    }
}

static void test_pingpong_engram_sparse_a2a_partition() {
    // Verify Ping-Pong Half A [0..Ma) and Half B [Ma..M) independent 4-rank sharding
    const int ms[] = {1024, 2048, 4096, 8192, 16384};
    for (int M : ms) {
        const int Ma = M / 2;
        const int Mb = M - Ma;
        check((Ma & 3) == 0 && (Mb & 3) == 0, "Ma and Mb divisible by 4");
        const int ma_sp = Ma / 4;
        const int mb_sp = Mb / 4;
        const int sp_rows = ma_sp + mb_sp;
        check(sp_rows == M / 4, "sp_rows == M / 4");

        std::array<std::vector<int>, 4> slots;
        for (int r = 0; r < 4; ++r) slots[static_cast<size_t>(r)].assign(static_cast<size_t>(sp_rows), -1);

        for (int tok_m = 0; tok_m < M; ++tok_m) {
            int q = 0, local_m = 0;
            if (tok_m < Ma) {
                q = tok_m / ma_sp;
                local_m = tok_m - q * ma_sp;
            } else {
                const int tb = tok_m - Ma;
                q = tb / mb_sp;
                local_m = ma_sp + (tb - q * mb_sp);
            }
            check(q >= 0 && q < 4, "rank in 0..3");
            check(local_m >= 0 && local_m < sp_rows, "local_m in [0, sp_rows)");
            check(slots[static_cast<size_t>(q)][static_cast<size_t>(local_m)] == -1, "unique slot");
            slots[static_cast<size_t>(q)][static_cast<size_t>(local_m)] = tok_m;
        }

        // Verify Half A lives at [0..ma_sp) = [r*ma_sp .. (r+1)*ma_sp) and
        // Half B lives at [ma_sp..ma_sp+mb_sp) = [Ma + r*mb_sp .. Ma + (r+1)*mb_sp)!
        for (int r = 0; r < 4; ++r) {
            for (int i = 0; i < ma_sp; ++i) {
                check(slots[static_cast<size_t>(r)][static_cast<size_t>(i)] == r * ma_sp + i,
                      "Half A quarter layout exact");
            }
            for (int i = 0; i < mb_sp; ++i) {
                check(slots[static_cast<size_t>(r)][static_cast<size_t>(ma_sp + i)] == Ma + r * mb_sp + i,
                      "Half B quarter layout exact");
            }
        }
    }
}

int main() {
    test_cyclic4_math_and_balance();
    test_l20_to_l39_lightcone_zero_byte_trim();
    test_block_to_cyclic4_a2a_plan();
    test_cyclic4_scatter_gather_bijection();
    test_inline_win_prev_exactness();
    test_pingpong_engram_sparse_a2a_partition();
    std::printf("PASS: test_cyclic4_ced_host (all Cyclic-4 CED, A2A, inline win_prev, Ping-Pong Engram checks 100%% exact!)\n");
    return 0;
}

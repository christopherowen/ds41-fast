#pragma once
// ============================================================================
// include/ds41_ced_w2_slotbuf.cuh — Pass 18B 0-ULP Expert-Adaptive Zero-Ticket
//   L2 Slot-Buffer Hybrid W2 for CED L20..L39 (Blackwell GB10 sm_121a)
//
// Physics (GB10: 48 SMs, 100 KiB SMEM/SM, 24 MiB L2, ~245 GB/s LPDDR5X):
//   1. Across CED L20..L39 (`M_q = 2,414 -> 1`), 384-expert Zipf routing has a
//      bimodal expert distribution:
//        - 180..355 sparse experts (`m_cnt <= 32`) -> cold DRAM weight streaming!
//        -  10..200 dense experts  (`m_cnt >  32`, up to `maxM ~ 1,100`) ->
//          must parallelize across `ceil(m_cnt / 128)` CTAs to prevent HOL tail!
//   2. Ticket-ordered kernels (`p16b<128>`) suffer BOTH:
//        - 1 CTA/SM (64 KiB SMEM, 512T) with 50-87% idle warps on sparse experts,
//        - ticket spin-wait + `__threadfence()` serialization on hot Zipf experts.
//   3. Zero-Ticket L2 Slot-Buffer Hybrid W2 eliminates BOTH simultaneously:
//        - Sub-band slot buffer `slot_buf[M, 6, SUB_COLS]` (`SUB_COLS = 128` or
//          `256`) fits 100% INSIDE existing `d_moe_out_band_` (`[max_M, 1024]`)
//          AND inside 24 MiB L2 (`<= 14.8 MiB` @ M=2414, `<= 7.4 MiB` @ SUB=128)
//          with ZERO extra GPU memory allocation!
//        - Sparse experts (`m_cnt <= T`, `T=16` or `32`) run a 4-CTA/SM 128T
//          `ld.global.L1::no_allocate.L2::cache_hint` weight-streaming kernel
//          at ~240+ GB/s directly into L2-hot `slot_buf` (0 tickets, 0 fences!).
//        - Dense experts (`m_cnt > T`) run an M-tiled `128x256` (or `64x256`)
//          zero-ticket Tensor Core kernel parallelizing hot experts across CTAs
//          directly into L2-hot `slot_buf` (0 tickets, 0 fences!).
//        - A tiny L2-hot canonical combine kernel reduces
//            `((((((shared + slot[0]) + slot[1]) + slot[2]) + slot[3]) + slot[4]) + slot[5])`
//          in EXACT IEEE-754 FP32 ascending-slot order (100% 0-ULP bit-exact!)
//          and writes directly to Direct-MR Cyclic-4 / Block-SP TX via `__stcg`
//          (or `moe_out_f32`) + `discard.global.L2` on dead `slot_buf` lines!
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <cstdlib>
#include <cstdint>

#if defined(__CUDACC__)
#include "ds41_decode_moe_opt.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include <cuda_runtime.h>
#endif

namespace ds41::ced_w2_p18b {

// Env gate: DS41_CED_W2_STREAM_P18B (default ON = 1; set 0 to revert to legacy p16b/p13c)
inline bool env_ced_w2_stream_p18b() noexcept {
    const char* v = std::getenv("DS41_CED_W2_STREAM_P18B");
    if (!v || !*v) return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline int env_ced_w2_stream_max_m() noexcept {
    const char* v = std::getenv("DS41_CED_W2_STREAM_MAX_M");
    if (!v || !*v) return 1700;
    const int parsed = std::atoi(v);
    return (parsed < 0) ? 0 : parsed;
}

inline int env_ced_w2_stream_min_m() noexcept {
    const char* v = std::getenv("DS41_CED_W2_STREAM_MIN_M");
    if (!v || !*v) return 577;
    const int parsed = std::atoi(v);
    return (parsed < 1) ? 1 : parsed;
}

// Compute largest power-of-two `sub_cols` in {1024, 512, 256, 128} such that `[M, 6, sub_cols]`
// fits inside `d_moe_out_band_` (`max_m_cap * 1024` floats) AND `<= 16 MiB` L2!
inline int select_slot_sub_cols(int M, int max_m_cap, int band_cols) noexcept {
    if (M <= 0 || band_cols <= 0 || max_m_cap <= 0) return 0;
    const size_t cap_floats = static_cast<size_t>(max_m_cap) * 1024u;
    constexpr int kCands[] = {1024, 512, 256, 128};
    for (int sc : kCands) {
        if ((band_cols % sc) == 0 &&
            static_cast<size_t>(M) * 6u * static_cast<size_t>(sc) <= cap_floats &&
            static_cast<size_t>(M) * 6u * static_cast<size_t>(sc) * sizeof(float) <= 16u * 1024u * 1024u) {
            return sc;
        }
    }
    return 0;
}

inline bool should_use_ced_w2_stream_p18b(
    int M,
    int H,
    int I_rank,
    int band_cols,
    int max_m_cap,
    bool enabled = true,
    int min_m = 577,
    int max_m = 1700
) noexcept {
    if (!enabled) return false;
    if (M < min_m || M > max_m) return false;
    if (I_rank != 576) return false;
    if (H <= 0 || (H & 255) != 0) return false;
    if (band_cols < 256 || (band_cols & 255) != 0) return false;
    return select_slot_sub_cols(M, max_m_cap, band_cols) >= 256;
}

#if defined(__CUDACC__)

// ============================================================================
// 1. Sparse Expert (`m_cnt <= M_TILE`) 4-CTA/SM Weight-Streaming W2 -> SlotBuf
//    - 128 threads (4 warps), 0 dynamic SMEM -> 4 CTAs/SM (192 CTAs on GB10!)
//    - Loads `smA` ONCE, streams `N_LOOPS` x 32-col weight tiles via register
//      bursts (`ld_u4_l1na_pol(..., ef)`) at ~245 GB/s!
//    - Writes directly into L2-hot `slot_buf[(tok * 6 + slot) * sub_cols + col]`
//      with ZERO tickets, ZERO `__threadfence()`, ZERO spin-wait!
// ============================================================================
template <int K_DIM, int M_SUB, int N_LOOPS>
__global__ __maxnreg__(128) void rt_ced_w2_sparse_slot_p18b_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ sparse_ei_map, // [num_sparse] (or nullptr -> 0..num_sparse-1)
    const int32_t* __restrict__ d_num_sparse,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ slot_buf,              // [M, 6, sub_cols] in L2-hot d_moe_out_band_
    uint32_t* __restrict__ work_ctr,
    int N,                                     // full H (5120)
    int col_sub_start,                         // global col start of this sub-band
    int sub_cols                               // 128 or 256 (multiple of N_CTA)
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(K_DIM == 576 || K_DIM == 512);
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(N_LOOPS == 2 || N_LOOPS == 4 || N_LOOPS == 8);

    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_CTA        = N_LOOPS * 32;
    constexpr int K_BLKS       = K_DIM >> 5;
    constexpr int U4_ROW       = K_DIM >> 4;
    constexpr int SM_A_STRIDE  = (K_DIM == 512) ? 32 : 40;
    constexpr int SM_B_STRIDE  = K_BLKS + 1;
    constexpr int BURST_U4     = 32 * K_BLKS;
    constexpr int BURST_ITERS  = (BURST_U4 + 127) / 128;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;

    const int n_sp = *d_num_sparse;
    if (n_sp <= 0 || sub_cols <= 0) return;

    const int n_ntiles    = sub_cols / N_CTA;
    const int total_tasks = n_sp * n_ntiles;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][SM_A_STRIDE];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][5];
    __shared__ __align__(16) union {
        uint4 smB[32][SM_B_STRIDE];
        float smOut[16][36];
    } smb;
    __shared__               uint32_t smSFB[N_CTA][5];
    __shared__               int32_t  sm_tok[M_TILE];
    __shared__               uint8_t  sm_slot[M_TILE];
    __shared__               int32_t  sm_task;

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    while (true) {
        if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = sm_task;
        if (task >= total_tasks) break;

        const int si = task / n_ntiles;
        const int nt = task - si * n_ntiles;
        const int ei = sparse_ei_map ? sparse_ei_map[si] : si;
        const int n_cta_base = col_sub_start + nt * N_CTA;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t*  w2_e = w2_ptrs[e];
        const uint8_t*  s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        for (int c = tid; c < N_CTA; c += 128) {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k<K_BLKS>(s2_e, o2_e, n_cta_base + c, N, w0, w1, w2, w3, w4);
            smSFB[c][0] = w0; smSFB[c][1] = w1; smSFB[c][2] = w2; smSFB[c][3] = w3; smSFB[c][4] = w4;
        }

        auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS], uint64_t pol) {
            const int n_tile = n_cta_base + nl_idx * 32;
            const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    wreg[it] = ld_u4_l1na_pol(w2_tile_u4 + u, pol);
                }
            }
        };
        auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r  = (K_DIM == 512) ? (u >> 4) : ((u * 3641) >> 16);
                    const int kb = u - r * K_BLKS;
                    smb.smB[r][kb] = wreg[it];
                }
            }
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = (m_valid + 15) >> 4;
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            uint4 wreg[BURST_ITERS];
            issue_nl(0, wreg, w_pol);

            if (tid < m_valid) {
                sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }
            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
                const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            const int r_end = m_sub_act * 16;
            if (m_valid < r_end) {
                const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / SM_A_STRIDE;
                    const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < r_end) {
                if (tid < m_valid) {
                    const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                    smSFA[tid][0] = load_u32_unaligned(sp + 0);
                    smSFA[tid][1] = load_u32_unaligned(sp + 4);
                    smSFA[tid][2] = load_u32_unaligned(sp + 8);
                    smSFA[tid][3] = load_u32_unaligned(sp + 12);
                    if constexpr (K_BLKS == 18) {
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    } else {
                        smSFA[tid][4] = 0x7F7F7F7Fu;
                    }
                } else {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                    smSFA[tid][4] = 0x7F7F7F7Fu;
                }
            }

            store_nl(wreg);
            __syncthreads();

            uint32_t sfa[M_SUB][5];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int sr = (t & 1) ? (r0 + 8) : r0;
                    sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                    sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    sfa[ms][4] = smSFA[sr][4];
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                if (nl + 1 < N_LOOPS) issue_nl(nl + 1, wreg, w_pol);

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                               sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                    constexpr int bid = decltype(bid_tag)::value;
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int ar = ms * 16 + a_lane_r;
                            const int ac = kb * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                            mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[ms], d1[ms], d2[ms], d3[ms],
                                                            a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                        }
                    }
                };

                step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                if constexpr (K_BLKS == 18) {
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                }

                const int col_in_sub = nt * N_CTA + nl * 32 + ep_sub * 4;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                    smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    __syncthreads();
                    if (ep_r < r_cnt) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        const int mr   = ms * 16 + ep_r;
                        const int tok  = sm_tok[mr];
                        const int slot = static_cast<int>(sm_slot[mr]);
                        float4* dst = reinterpret_cast<float4*>(
                            slot_buf + (static_cast<size_t>(tok) * 6u + static_cast<size_t>(slot)) * sub_cols + col_in_sub);
                        st_f4_pol(dst, ov, el);
                    }
                }

                if (nl + 1 < N_LOOPS) {
                    __syncthreads();
                    store_nl(wreg);
                    __syncthreads();
                }
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Dense Expert (`m_cnt > T`) Zero-Ticket M-Tiled Tensor Core W2 -> SlotBuf
//    - 256 threads (8 warps: 1x8 or 2x4), M_TILE = 64 or 128, N_TILE = 128 or 256
//    - Parallelizes hot Zipf experts across `ceil(m_cnt / M_TILE)` CTAs!
//    - ZERO tickets, ZERO `__threadfence()`, ZERO spin-wait!
// ============================================================================
template <int M_TILE, int N_TILE>
__global__ __maxnreg__(112) void rt_ced_w2_dense_slot_p18b_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ slot_buf,              // [M, 6, sub_cols]
    int N,
    int col_sub_start,
    int sub_cols
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(M_TILE == 64 || M_TILE == 128);
    static_assert(N_TILE == 128 || N_TILE == 256);

    constexpr int K       = 576;
    constexpr int K_BLKS  = 18;
    constexpr int M_WARPS = (M_TILE == 128) ? 2 : 1;
    constexpr int N_WARPS = N_TILE / 32; // 4 or 8
    constexpr int NUM_T   = M_WARPS * N_WARPS * 32;
    constexpr int M_SUB   = M_TILE / (M_WARPS * 16); // 4
    constexpr int N_SUB   = 4;

    const int n_tiles = *d_num_tiles;
    const int wt = static_cast<int>(blockIdx.y);
    if (wt >= n_tiles) return;
    const int nt_loc = static_cast<int>(blockIdx.x);
    const int col_in_sub_tile = nt_loc * N_TILE;
    if (col_in_sub_tile >= sub_cols) return;
    const int col_global = col_sub_start + col_in_sub_tile;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id / N_WARPS;
    const int nw      = warp_id - mw * N_WARPS;
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * 32;

    const int ei      = tile_ei[wt];
    const int m_off   = tile_moff[wt];
    const int e       = active_exp[ei];
    const int p0      = expert_offs[ei];
    const int m_cnt   = expert_offs[ei + 1] - p0;
    const int m_valid = min(M_TILE, m_cnt - m_off);
    if (m_valid <= 0) return;

    const uint8_t* w2_e = w2_ptrs[e];
    const int base_row  = p0 + m_off;
    const uint64_t ef   = evict_first_pol();
    const uint64_t el   = evict_last_pol();
    // Pass 18B: Keep W2 weight tile in L2 (`el`) when a hot Zipf expert has multiple
    // M-tiles (`m_cnt > M_TILE`), so all M-tiles share 1 single DRAM read of `w2_e`!
    const uint64_t w_pol = (m_cnt > M_TILE && (m_off + M_TILE < m_cnt)) ? el : ef;

    extern __shared__ uint8_t dyn_p18b_dense[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_p18b_dense);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_p18b_dense);
    __shared__ __align__(16) uint32_t smSFA[5][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[5][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];

    auto cp_async_16b = [&](void* sp, const void* gp, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sp));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(sa), "l"(gp), "l"(pol) : "memory");
#else
        (void)pol; *reinterpret_cast<uint4*>(sp) = *reinterpret_cast<const uint4*>(gp);
#endif
    };

    auto issue_cp = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        const bool is_full = (ks_step < 4);
        uint4* smA_st = smA_base + stage * (M_TILE * 8);
        uint4* smB_st = smB_base + stage * (N_TILE * 4);

        const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
        #pragma unroll 1
        for (int u = tid; u < a_tot; u += NUM_T) {
            const int mr  = is_full ? (u >> 3) : (u >> 2);
            const int c16 = is_full ? (u & 7)  : (u & 3);
            const int sw  = c16 ^ (mr & 7);
            const uint4* src = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
            cp_async_16b(&smA_st[mr * 8 + sw], src + c16, el);
        }
        const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
        #pragma unroll 1
        for (int u = tid; u < b_tot; u += NUM_T) {
            const int ln  = is_full ? (u >> 2) : (u >> 1);
            const int c16 = is_full ? (u & 3)  : (u & 1);
            const int sw  = c16 ^ ((ln >> 1) & 3);
            const uint4* src = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
            cp_async_16b(&smB_st[ln * 4 + sw], src, w_pol);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int r_end = min(M_TILE, (m_valid + 15) & ~15);
    for (int u = tid + m_valid * 8; u < r_end * 8; u += NUM_T) {
        const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
        smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
    }
    issue_cp(0, 0);

    if (tid < m_valid) {
        sm_tok[tid]  = __ldg(expert_rows + base_row + tid);
        sm_slot[tid] = __ldg(pair_slot   + base_row + tid);
    }
    const uint8_t*  s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
    for (int c = tid; c < N_TILE; c += NUM_T) {
        uint32_t w0, w1, w2, w3, w4;
        decode_row_scales_k<K_BLKS>(s2_e, o2_e, col_global + c, N, w0, w1, w2, w3, w4);
        smSFB[0][c] = w0; smSFB[1][c] = w1; smSFB[2][c] = w2; smSFB[3][c] = w3; smSFB[4][c] = w4;
    }
    for (int r = tid; r < M_TILE; r += NUM_T) {
        if (r < m_valid) {
            const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
            smSFA[0][r] = load_u32_unaligned(p0_a + 0);
            smSFA[1][r] = load_u32_unaligned(p0_a + 4);
            smSFA[2][r] = load_u32_unaligned(p0_a + 8);
            smSFA[3][r] = load_u32_unaligned(p0_a + 12);
            smSFA[4][r] = static_cast<uint32_t>(__ldg(p0_a + 16))
                        | (static_cast<uint32_t>(__ldg(p0_a + 17)) << 8) | 0x7F7F0000u;
        } else {
            #pragma unroll
            for (int ks = 0; ks < 5; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
        }
    }

    float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
    const bool warp_active = (m_sub_act > 0);
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                          int ks_idx, const uint32_t* sfb_pk) {
        constexpr int kb_in = decltype(kb_tag)::value;
        uint32_t b0[N_SUB], b1[N_SUB];
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            const int col = wn + ni * 8 + g;
            const int swb = kb_in ^ ((col >> 1) & 3);
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
            const uint32_t pk = __byte_perm(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                0x5410u);
            expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
        }
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            if (mi < m_sub_act) {
                uint32_t a0, a1, a2, a3;
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                const int r0 = wm + mi * 16 + g;
                const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                        a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                }
            }
        }
    };

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (int ks_step = 0; ks_step < 5; ++ks_step) {
        const int nxt = cur ^ 1;
        if (ks_step + 1 < 5) issue_cp(nxt, ks_step + 1);
        if (warp_active) {
            const uint4* smA_c = smA_base + cur * (M_TILE * 8);
            const uint4* smB_c = smB_base + cur * (N_TILE * 4);
            uint32_t sfb_pk[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
            compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
            compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
            if (ks_step < 4) {
                compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
            }
        }
        if (ks_step + 1 < 5) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    // Direct coalesced L2 store into `slot_buf[(tok * 6 + slot) * sub_cols + col_in_sub_tile]`!
    // Write 16 rows at a time (`16 * N_TILE * 4 <= 16 KiB`), safely inside dyn SMEM for ALL (M_TILE, N_TILE)!
    constexpr int CHUNK_ROWS = 16;
    constexpr int COL_F4     = N_TILE >> 2; // 32 or 64
    for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r_base = c_idx * (M_SUB * 16) + mi * 16;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                const int lr0 = g, lr1 = g + 8;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                    if (lr0 < chunk_valid) {
                        *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                    }
                    if (lr1 < chunk_valid) {
                        *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                    }
                }
            }
            __syncthreads();

            const int tot_f4 = chunk_valid * COL_F4;
            for (int u = tid; u < tot_f4; u += NUM_T) {
                const int lr  = u / COL_F4;
                const int c4  = u - lr * COL_F4;
                const float4 v = *reinterpret_cast<const float4*>(&smOut[lr * N_TILE + (c4 ^ (lr & 7)) * 4]);
                const int tok  = sm_tok[r_base + lr];
                const int slot = static_cast<int>(sm_slot[r_base + lr]);
                float4* dst = reinterpret_cast<float4*>(
                    slot_buf + (static_cast<size_t>(tok) * 6u + static_cast<size_t>(slot)) * sub_cols + col_in_sub_tile);
                st_f4_pol(dst + c4, v, el);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 3. L2-Hot Canonical 6-Slot Combine + Direct-MR Cyclic-4 / Block-SP TX Kernel
//    Computes exact `((((((shared + s0) + s1) + s2) + s3) + s4) + s5)` in FP32
//    (100% 0-ULP bit-exact!) and routes directly to local quarter / Direct-MR
//    TX MR (`__stcg`), then discards dead L2 lines of `slot_buf`!
// ============================================================================
template <bool DIRECT_MR_TX, bool DISCARD_L2_SLOT>
__global__ void rt_ced_w2_slot6_combine_p18b_kernel(
    const float* __restrict__ slot_buf,     // [M, 6, sub_cols]
    const float* __restrict__ shared_out,   // [M, sh_stride] (optional; nullptr if none)
    float* __restrict__ moe_out_f32,        // local_q [q_rows, dst_stride] or [M, dst_stride]
    int M,
    int H,
    int col_sub_start,                      // global col start of this sub-band
    int sub_cols,                           // 256, 512, or 1024 (multiple of 32)
    int dst_stride,                         // band_cols or H
    int out_col_base,                       // band global col base
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds = nullptr,
    uint32_t tx_desc_idx = 0u,
    int q_rows = 0,
    int c4_trim_off = -1,
    int sh_row_stride = 0,                  // 0 => H (full shared_out), >0 => in-band stride (e.g. sub_cols)
    int sh_col_base = 0                     // 0 => global col_sub_start, == col_sub_start => local col 0
) {
    using namespace ds41::decode_moe_opt::detail;
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;
    const int c4 = static_cast<int>(threadIdx.x); // 0 .. (sub_cols/4 - 1)
    const int sub_f4 = sub_cols >> 2;
    if (c4 >= sub_f4) return;

    const uint64_t ef = evict_first_pol();
    const float4* sbase = reinterpret_cast<const float4*>(
        slot_buf + static_cast<size_t>(tok) * 6u * static_cast<size_t>(sub_cols));

    float4 acc;
    if (shared_out != nullptr) {
        const int eff_sh_stride = (sh_row_stride > 0) ? sh_row_stride : H;
        const int eff_sh_col    = col_sub_start - sh_col_base;
        const float4* sh4 = reinterpret_cast<const float4*>(
            shared_out + static_cast<size_t>(tok) * eff_sh_stride + eff_sh_col);
        acc = ld_f4_cg_pol(sh4 + c4, ef);
        const float4 v0 = ld_f4_cg_pol(sbase + 0 * sub_f4 + c4, ef);
        acc.x = __fadd_rn(acc.x, v0.x); acc.y = __fadd_rn(acc.y, v0.y);
        acc.z = __fadd_rn(acc.z, v0.z); acc.w = __fadd_rn(acc.w, v0.w);
    } else {
        acc = ld_f4_cg_pol(sbase + 0 * sub_f4 + c4, ef);
    }
    #pragma unroll
    for (int sl = 1; sl < 6; ++sl) {
        const float4 vs = ld_f4_cg_pol(sbase + sl * sub_f4 + c4, ef);
        acc.x = __fadd_rn(acc.x, vs.x); acc.y = __fadd_rn(acc.y, vs.y);
        acc.z = __fadd_rn(acc.z, vs.z); acc.w = __fadd_rn(acc.w, vs.w);
    }

    const int col_in_out = col_sub_start - out_col_base;
    if constexpr (DIRECT_MR_TX) {
        const uint32_t di = tx_desc_idx % ds41::comm::kGpuDirectRingSlots;
        const ds41::comm::GpuRingDirectTxSlot& dslot = ring_ds->direct_tx_slot[di];
        const int self_rank = static_cast<int>(dslot.self_rank);
        const ds41::prefill_p16b::W2DirectMrTokenDest dest =
            ds41::prefill_p16b::w2_direct_mr_map_token(
                tok, self_rank, q_rows, dst_stride, col_in_out, 0, 0, 0, c4_trim_off);
        if (dest.peer_k < 0) {
            float4* loc4 = reinterpret_cast<float4*>(moe_out_f32 + dest.elem_off);
            st_f4_cg_pol(loc4 + c4, acc, ef);
        } else if (dslot.ok != 0u && dslot.tx_base != nullptr && ring_ds->fault_cached == 0u) {
            const size_t q_elems = static_cast<size_t>(q_rows) * static_cast<size_t>(dst_stride);
            float4* tx4 = reinterpret_cast<float4*>(
                dslot.tx_base + static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off);
            __stcg(tx4 + c4, acc);
        }
    } else {
        float4* dst4 = reinterpret_cast<float4*>(
            moe_out_f32 + static_cast<size_t>(tok) * dst_stride + col_in_out);
        st_f4_cg_pol(dst4 + c4, acc, ef);
    }

    if constexpr (DISCARD_L2_SLOT) {
        __syncwarp();
        // Every 8 float4 threads = 128B L2 cache line!
        if ((c4 & 7) == 0) {
            #pragma unroll
            for (int sl = 0; sl < 6; ++sl) {
                ds41::prefill_p15o::p15o_discard_l2_128b(
                    const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sbase + sl * sub_f4 + c4)));
            }
        }
    }
}

#endif // defined(__CUDACC__)

} // namespace ds41::ced_w2_p18b

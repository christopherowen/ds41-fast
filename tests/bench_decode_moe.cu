// ============================================================================
// tests/bench_decode_moe.cu — Pass 13C Decode MoE (M=1..96) GB10 Bandwidth
//   Crusher, 0-ULP Bit-Exact Verification & Paced L2 Prefetch Harness
//
// Methodology (100% faithful to live 40-layer CUDA-Graph decode on GB10):
//   - Allocates a 384-expert weight pool (~1.72 GB >> 24 MiB L2) with realistic
//     DeepSeek-V4.1-Flash-1214 hybrid scales (~80% 1-bit, ~19% 2-bit, ~1% raw).
//   - Multi-layer CUDA Graph cycles disjoint active-expert sets across the
//     384-expert pool so EVERY weight read is 100% TRUE COLD DRAM while
//     activations (x_fp8, act_fp8, moe_out) stay naturally L2-hot.
//   - Verifies 0-ULP / 0-byte exact match against reference kernels across:
//       * M = 1, 6, 12, 24, 48, 64, 96 (I_rank=576, hybrid scales)
//       * Raw uncompressed F8_E8M0 scales (s*_offs == nullptr)
//       * I_rank = 512 (hybrid scales)
//       * Strict M=1 vs M=6 vs M=48 batch-invariance (0-bit diffs!)
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_decode_moe_opt.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::decode_moe_opt::detail;

constexpr double kGb10CeilGBs = 239.0;
constexpr int kSMs = 48;

// ============================================================================
// Exact Reference Primitives & Baseline Kernels (verbatim from runtime.cu)
// ============================================================================

__device__ __forceinline__ uint32_t ref_read_4scales_u32(
    const uint8_t* blob, const uint32_t* row_offs, int row, int kb0, int num_cols
) {
    if (row_offs == nullptr) {
        const uint8_t* p = blob + static_cast<size_t>(row) * num_cols + kb0;
        if (kb0 + 4 <= num_cols && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        uint32_t s0 = (kb0 + 0 < num_cols) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    const uint8_t* sp = blob + __ldg(row_offs + row);
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
        uint32_t s0 = (kb0 + 0 < num_cols) ? (base + ((bits >> 0) & 1u)) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? (base + ((bits >> 1) & 1u)) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? (base + ((bits >> 2) & 1u)) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? (base + ((bits >> 3) & 1u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (mode == 2u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
        uint32_t s0 = (kb0 + 0 < num_cols) ? (base + ((byte >> 0) & 3u)) : 127u;
        uint32_t s1 = (kb0 + 1 < num_cols) ? (base + ((byte >> 2) & 3u)) : 127u;
        uint32_t s2 = (kb0 + 2 < num_cols) ? (base + ((byte >> 4) & 3u)) : 127u;
        uint32_t s3 = (kb0 + 3 < num_cols) ? (base + ((byte >> 6) & 3u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    const uint8_t* p = sp + 1 + kb0;
    uint32_t s0 = (kb0 + 0 < num_cols) ? __ldg(p + 0) : 127u;
    uint32_t s1 = (kb0 + 1 < num_cols) ? __ldg(p + 1) : 127u;
    uint32_t s2 = (kb0 + 2 < num_cols) ? __ldg(p + 2) : 127u;
    uint32_t s3 = (kb0 + 3 < num_cols) ? __ldg(p + 3) : 127u;
    return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

__device__ __forceinline__ uint32_t ref_extract_blk_for_lane(const uint4& my_blk, int g, int t, int ks) {
    const int src_lane = (g << 2) | ks;
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, my_blk.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, my_blk.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, my_blk.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, my_blk.w, src_lane);
    const uint32_t lo_word = (t < 2) ? wx : wy;
    const uint32_t hi_word = (t < 2) ? wz : ww;
    const uint32_t lo16 = (t & 1) ? (lo_word >> 16) : (lo_word & 0xFFFFu);
    const uint32_t hi16 = (t & 1) ? (hi_word >> 16) : (hi_word & 0xFFFFu);
    return lo16 | (hi16 << 16);
}

__device__ __forceinline__ void ref_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    mma_m16n8k32_e4m3_e2m1_bid<0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

template <int M_SUB, int N_WARPS>
__global__ void ref_moe_exact1214_w1w3_swiglu_quant_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILE = N_WARPS * 8;
    constexpr int THREADS = N_WARPS * 32;
    constexpr int K_BLK_STEP = 4;

    const int ei = static_cast<int>(blockIdx.y);
    const int n_tile = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int n_col_warp = n_tile + warp_id * 8;
    const int g_n = n_col_warp + g;
    const bool n_valid = (g_n < N);
    const int k_blocks = K >> 5;
    const int k128 = k_blocks >> 2;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const int safe_n = n_valid ? g_n : 0;
    const uint4* w1_row_u4 = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(safe_n) * (K >> 1));
    const uint4* w3_row_u4 = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(safe_n) * (K >> 1));

    __shared__ __align__(16) union {
        uint8_t smA[2][M_TILE][128];
        float   smAct[M_TILE][64];
    } smem;
    __shared__ __align__(16) uint8_t smSFA[2][M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    auto swiz_smA = [](int row, int byte_col) -> int {
        int sec = (byte_col >> 4) ^ (row & 7);
        return (sec << 4) | (byte_col & 15);
    };

    auto load_a_stage = [&](int stage, int kb0) {
        const int total_u4 = M_TILE * 8;
        for (int u = static_cast<int>(threadIdx.x); u < total_u4; u += THREADS) {
            const int mr = u >> 3;
            const int c16 = u & 7;
            const int rid = sm_rids[mr];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rid >= 0) {
                v = ld_u4_pol(reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32) + c16, el);
            }
            const int sw_c16 = c16 ^ (mr & 7);
            reinterpret_cast<uint4*>(smem.smA[stage][mr])[sw_c16] = v;
        }
        for (int mr = static_cast<int>(threadIdx.x); mr < M_TILE; mr += THREADS) {
            const int rid = sm_rids[mr];
            uint32_t sv = 0x7F7F7F7Fu;
            if (rid >= 0) {
                sv = __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
            }
            *reinterpret_cast<uint32_t*>(smSFA[stage][mr]) = sv;
        }
    };

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

        for (int i = static_cast<int>(threadIdx.x); i < M_TILE; i += THREADS) {
            sm_rids[i] = (i < m_valid) ? expert_rows[p0 + m_off + i] : -1;
            sm_rw[i]   = (i < m_valid) ? pair_rw[p0 + m_off + i] : 0.0f;
        }
        __syncthreads();

        float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
        float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
            u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
        }

        load_a_stage(0, 0);
        uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 w3_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s1_cur = 0x7F7F7F7Fu, s3_cur = 0x7F7F7F7Fu;
        if (n_valid) {
            w1_cur = ld_u4_pol(w1_row_u4 + t, w_pol);
            w3_cur = ld_u4_pol(w3_row_u4 + t, w_pol);
            if (t == 0) {
                s1_cur = ref_read_4scales_u32(s1_e, o1_e, safe_n, 0, k_blocks);
                s3_cur = ref_read_4scales_u32(s3_e, o3_e, safe_n, 0, k_blocks);
            }
        }
        __syncthreads();

        for (int kc = 0; kc < k128; ++kc) {
            const int cur = kc & 1;
            const int nxt = cur ^ 1;
            uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 w3_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s1_nxt = 0x7F7F7F7Fu, s3_nxt = 0x7F7F7F7Fu;
            if (kc + 1 < k128) {
                const int kb_next = (kc + 1) * K_BLK_STEP;
                load_a_stage(nxt, kb_next);
                if (n_valid) {
                    w1_nxt = ld_u4_pol(w1_row_u4 + kb_next + t, w_pol);
                    w3_nxt = ld_u4_pol(w3_row_u4 + kb_next + t, w_pol);
                    if (t == 0) {
                        s1_nxt = ref_read_4scales_u32(s1_e, o1_e, safe_n, kb_next, k_blocks);
                        s3_nxt = ref_read_4scales_u32(s3_e, o3_e, safe_n, kb_next, k_blocks);
                    }
                }
            }
            #pragma unroll
            for (int ks = 0; ks < K_BLK_STEP; ++ks) {
                uint32_t p1_w = ref_extract_blk_for_lane(w1_cur, g, t, ks);
                uint32_t p3_w = ref_extract_blk_for_lane(w3_cur, g, t, ks);
                uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                expand_8fp4_to_mxf8f6f4_b(p1_w, w1_b0, w1_b1);
                expand_8fp4_to_mxf8f6f4_b(p3_w, w3_b0, w3_b1);
                const uint32_t sfb1 = (s1_cur >> (ks * 8)) & 0xFFu;
                const uint32_t sfb3 = (s3_cur >> (ks * 8)) & 0xFFu;
                const int a_col = ks * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + t * 4)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + t * 4)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + 16 + t * 4)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + 16 + t * 4)]);
                    uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
                    ref_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                    ref_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                }
            }
            w1_cur = w1_nxt; w3_cur = w3_nxt;
            s1_cur = s1_nxt; s3_cur = s3_nxt;
            __syncthreads();
        }

        const int local_c0 = warp_id * 8 + t * 2;
        const int local_c1 = local_c0 + 1;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr0 = ms * 16 + g;
            const int mr1 = mr0 + 8;
            if (mr0 < m_valid) {
                const float rw = sm_rw[mr0];
                smem.smAct[mr0][local_c0] = exact1214_swiglu_rw(g0[ms], u0[ms], rw);
                smem.smAct[mr0][local_c1] = exact1214_swiglu_rw(g1[ms], u1[ms], rw);
            }
            if (mr1 < m_valid) {
                const float rw = sm_rw[mr1];
                smem.smAct[mr1][local_c0] = exact1214_swiglu_rw(g2[ms], u2[ms], rw);
                smem.smAct[mr1][local_c1] = exact1214_swiglu_rw(g3[ms], u3[ms], rw);
            }
        }
        __syncthreads();

        const int n_blocks = N >> 5;
        const int sub_blk = warp_id >> 2;
        const int w_in_sub = warp_id & 3;
        const int nb = (n_tile >> 5) + sub_blk;
        if (nb < n_blocks) {
            const int col_base = nb * 32;
            for (int mr = w_in_sub; mr < m_valid; mr += 4) {
                const float v = smem.smAct[mr][sub_blk * 32 + lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                act_fp8_out[pair_idx * N + col_base + lane] = q;
                if (lane == 0) act_sc_out[pair_idx * n_blocks + nb] = s;
            }
        }
        __syncthreads();
    }
}

template <int M_SUB, int N_LOOPS>
__global__ void ref_moe_exact1214_w2_resident_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int SM_STRIDE = 592;
    const int ei = static_cast<int>(blockIdx.y);
    const int n_cta_base = static_cast<int>(blockIdx.x) * (N_LOOPS * 32);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int k_blocks = K >> 5;
    const int u4_per_row = K >> 4;
    const uint8_t* w2_e = w2_ptrs[e];
    const uint8_t* s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    __shared__ __align__(16) uint8_t smA[M_TILE][SM_STRIDE];
    __shared__ uint8_t smSFA[M_TILE][20];
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

        const int total_u4 = M_TILE * u4_per_row;
        for (int u = static_cast<int>(threadIdx.x); u < total_u4; u += 128) {
            const int mr = u / u4_per_row;
            const int c16 = u - mr * u4_per_row;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mr < m_valid) {
                v = __ldg(reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K) + c16);
            }
            reinterpret_cast<uint4*>(smA[mr])[c16] = v;
        }
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * k_blocks; u += 128) {
            const int mr = u / k_blocks;
            const int kb = u - mr * k_blocks;
            smSFA[mr][kb] = (mr < m_valid) ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * k_blocks + kb) : 127u;
        }
        __syncthreads();

        #pragma unroll 1
        for (int nl = 0; nl < N_LOOPS; ++nl) {
            const int n_col_warp = n_cta_base + nl * 32 + warp_id * 8;
            if (n_cta_base + nl * 32 >= N) break;
            const int g_n = n_col_warp + g;
            const bool n_valid = (g_n < N);
            const int safe_n = n_valid ? g_n : 0;
            const uint4* w2_row_u4 = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(safe_n) * (K >> 1));

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            uint4 wb_cur = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s4_cur = 0x7F7F7F7Fu;
            const int rem0 = min(4, k_blocks);
            if (n_valid) {
                if (t < rem0) wb_cur = ld_u4_pol(w2_row_u4 + t, w_pol);
                if (t == 0) s4_cur = ref_read_4scales_u32(s2_e, o2_e, safe_n, 0, k_blocks);
            }
            for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
                const int rem = min(4, k_blocks - kb0);
                uint4 wb_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s4_nxt = 0x7F7F7F7Fu;
                const int kb_next = kb0 + 4;
                if (kb_next < k_blocks && n_valid) {
                    const int rem_n = min(4, k_blocks - kb_next);
                    if (t < rem_n) wb_nxt = ld_u4_pol(w2_row_u4 + kb_next + t, w_pol);
                    if (t == 0) s4_nxt = ref_read_4scales_u32(s2_e, o2_e, safe_n, kb_next, k_blocks);
                }
                for (int ks = 0; ks < rem; ++ks) {
                    uint32_t p = ref_extract_blk_for_lane(wb_cur, g, t, ks);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(p, b0, b1);
                    const uint32_t sfb = (s4_cur >> (ks * 8)) & 0xFFu;
                    const int kb = kb0 + ks;
                    const int a_col = kb * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                        ref_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                wb_cur = wb_nxt;
                s4_cur = s4_nxt;
            }
            const int c0 = n_col_warp + t * 2;
            if (c0 + 1 < N) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr0 = ms * 16 + g;
                    const int mr1 = mr0 + 8;
                    if (mr0 < m_valid) {
                        float* dst = pair_out_f32 + static_cast<size_t>(p0 + m_off + mr0) * N + c0;
                        dst[0] = d0[ms]; dst[1] = d1[ms];
                    }
                    if (mr1 < m_valid) {
                        float* dst = pair_out_f32 + static_cast<size_t>(p0 + m_off + mr1) * N + c0;
                        dst[0] = d2[ms]; dst[1] = d3[ms];
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int M_SUB = 1>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void ref_moe_tc_decode_w1w3_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr
) {
    constexpr int M_TILE = M_SUB * 16;
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const int total_tasks = (*d_num_active) * n_ntiles;
    if (total_tasks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const int k_blocks = K >> 5;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32];
            uint4 smW1[32][16];
            uint4 smW3[32][16];
        } p;
        float smAct[M_TILE][32];
    } sm;
    __shared__ uint8_t  smSFA[M_TILE][16];
    __shared__ int32_t  sm_rids[M_TILE];
    __shared__ float    sm_rw[M_TILE];
    __shared__ int32_t  sm_task;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    while (true) {
        if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = sm_task;
        if (task >= total_tasks) break;

        const int ei = task / n_ntiles;
        const int nb = task - ei * n_ntiles;
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e  = w1_ptrs[e];
        const uint8_t* s1_e  = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e  = w3_ptrs[e];
        const uint8_t* s3_e  = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;
        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);

        const uint8_t* sp1_row = nullptr;
        const uint8_t* sp3_row = nullptr;
        uint8_t mode1_row = 0u, base1_row = 0u;
        uint8_t mode3_row = 0u, base3_row = 0u;
        if (gn_g_valid) {
            if (o1_e != nullptr) {
                sp1_row   = s1_e + __ldg(o1_e + gn_g);
                mode1_row = __ldg(sp1_row);
                if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
            } else {
                sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
            }
            if (o3_e != nullptr) {
                sp3_row   = s3_e + __ldg(o3_e + gn_g);
                mode3_row = __ldg(sp3_row);
                if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
            } else {
                sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
            }
        }
        auto read_hoisted_4s = [&](const uint8_t* sp, const uint32_t* oe, uint8_t mode, uint8_t base, int kb_s) -> uint32_t {
            if (oe == nullptr) {
                const uint8_t* p = sp + kb_s;
                if (kb_s + 4 <= k_blocks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                    return __ldg(reinterpret_cast<const uint32_t*>(p));
                }
                uint32_t s0 = (kb_s + 0 < k_blocks) ? __ldg(p + 0) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? __ldg(p + 1) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? __ldg(p + 2) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? __ldg(p + 3) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            if (mode == 1u) {
                const uint32_t b = base;
                const uint32_t bits = (__ldg(sp + 2 + (kb_s >> 3)) >> (kb_s & 7)) & 0x0Fu;
                uint32_t s0 = (kb_s + 0 < k_blocks) ? (b + ((bits >> 0) & 1u)) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? (b + ((bits >> 1) & 1u)) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? (b + ((bits >> 2) & 1u)) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? (b + ((bits >> 3) & 1u)) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            if (mode == 2u) {
                const uint32_t b = base;
                const uint32_t byte = __ldg(sp + 2 + (kb_s >> 2));
                uint32_t s0 = (kb_s + 0 < k_blocks) ? (b + ((byte >> 0) & 3u)) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? (b + ((byte >> 2) & 3u)) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? (b + ((byte >> 4) & 3u)) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? (b + ((byte >> 6) & 3u)) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            const uint8_t* p = sp + 1 + kb_s;
            uint32_t s0 = (kb_s + 0 < k_blocks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb_s + 1 < k_blocks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb_s + 2 < k_blocks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb_s + 3 < k_blocks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? pair_rw[p0 + m_off + tid] : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.p.smA[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_sc = (M_TILE - m_valid) * 16;
                for (int u = tid; u < pad_sc; u += 128) smSFA[m_valid + (u >> 4)][u & 15] = 127u;
            }
            __syncthreads();

            float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
            float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
                u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
            }

            for (int kb0 = 0; kb0 < k_blocks; kb0 += 16) {
                const int rem = min(16, k_blocks - kb0);
                const int rem_a_u4 = rem * 2;
                const int tot_a = m_valid * rem_a_u4;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr  = (rem == 16) ? (u >> 5) : (u / rem_a_u4);
                    const int c16 = (rem == 16) ? (u & 31) : (u - mr * rem_a_u4);
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                const int tot_sc = m_valid * rem;
                for (int u = tid; u < tot_sc; u += 128) {
                    const int mr = (rem == 16) ? (u >> 4) : (u / rem);
                    const int s  = (rem == 16) ? (u & 15) : (u - mr * rem);
                    const int rid = sm_rids[mr];
                    smSFA[mr][s] = __ldg(x_scale + static_cast<size_t>(rid) * k_blocks + kb0 + s);
                }
                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    const int lr = warp_id * 8 + r2 * 2 + hw;
                    const int gn = n_tile + lr;
                    if (hl < rem) {
                        uint4 v1 = make_uint4(0u, 0u, 0u, 0u), v3 = make_uint4(0u, 0u, 0u, 0u);
                        if (gn < N) {
                            const uint4* w1r = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn) * (K >> 1));
                            const uint4* w3r = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn) * (K >> 1));
                            v1 = ld_u4_pol(w1r + kb0 + hl, w_pol);
                            v3 = ld_u4_pol(w3r + kb0 + hl, w_pol);
                        }
                        const int sw = hl ^ (lr & 7);
                        sm.p.smW1[lr][sw] = v1; sm.p.smW3[lr][sw] = v3;
                    }
                }
                const uint32_t my_sf1 = (gn_g_valid && t * 4 < rem)
                    ? read_hoisted_4s(sp1_row, o1_e, mode1_row, base1_row, kb0 + t * 4) : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = (gn_g_valid && t * 4 < rem)
                    ? read_hoisted_4s(sp3_row, o3_e, mode3_row, base3_row, kb0 + t * 4) : 0x7F7F7F7Fu;
                __syncthreads();

                const uint32_t sf1_q0 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0);
                const uint32_t sf1_q1 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1);
                const uint32_t sf1_q2 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2);
                const uint32_t sf1_q3 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3);
                const uint32_t sf3_q0 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0);
                const uint32_t sf3_q1 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1);
                const uint32_t sf3_q2 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2);
                const uint32_t sf3_q3 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3);

                #pragma unroll
                for (int kb_in = 0; kb_in < 16; ++kb_in) {
                    const int swb = kb_in ^ (col_w & 7);
                    const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                    const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                    const uint32_t pk1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2))
                                       | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)) << 16);
                    const uint32_t pk3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2))
                                       | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)) << 16);
                    uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                    expand_8fp4_to_mxf8f6f4_b(pk1, w1_b0, w1_b1);
                    expand_8fp4_to_mxf8f6f4_b(pk3, w3_b0, w3_b1);
                    const uint32_t sf1_w = (kb_in < 4) ? sf1_q0 : ((kb_in < 8) ? sf1_q1 : ((kb_in < 12) ? sf1_q2 : sf1_q3));
                    const uint32_t sf3_w = (kb_in < 4) ? sf3_q0 : ((kb_in < 8) ? sf3_q1 : ((kb_in < 12) ? sf3_q2 : sf3_q3));
                    const uint32_t sfb1 = (sf1_w >> ((kb_in & 3) * 8)) & 0xFFu;
                    const uint32_t sfb3 = (sf3_w >> ((kb_in & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r, ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb_in];
                        ref_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                        ref_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                    }
                }
                __syncthreads();
            }

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int lr0 = ms * 16 + g, lr1 = lr0 + 8;
                if (lr0 < m_valid) {
                    const float rw = sm_rw[lr0];
                    sm.smAct[lr0][local_c0] = exact1214_swiglu_rw(g0[ms], u0[ms], rw);
                    sm.smAct[lr0][local_c1] = exact1214_swiglu_rw(g1[ms], u1[ms], rw);
                }
                if (lr1 < m_valid) {
                    const float rw = sm_rw[lr1];
                    sm.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2[ms], u2[ms], rw);
                    sm.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3[ms], u3[ms], rw);
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) act_fp8_out[pair_idx * N + n_tile + lane] = q;
                if (lane == 0) act_sc_out[pair_idx * n_blocks + nb] = s;
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

template <int M_SUB>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void ref_moe_tc_decode_w2_fast576_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,
    int N,
    uint32_t* __restrict__ work_ctr
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_CTA  = 128;
    constexpr int K      = 576;
    constexpr int K_BLKS = 18;
    constexpr int U4_ROW = 36;

    const int n_act = *d_num_active;
    if (n_act <= 0) return;
    const int n_ntiles = (N + N_CTA - 1) / N_CTA;
    const int total_tasks = n_act * n_ntiles;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r = tid >> 3;
    const int ep_sub = tid & 7;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][40];
    __shared__               uint8_t  smSFA[M_TILE][20];
    __shared__ __align__(16) union {
        uint4 smB[32][19];
        float smOut[16][32];
    } smb;
    __shared__               uint32_t smSFB[128][5];
    __shared__               int32_t  sm_task;

    const int col_w = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    while (true) {
        if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = sm_task;
        if (task >= total_tasks) break;

        const int ei = task / n_ntiles;
        const int nt = task - ei * n_ntiles;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w2_e = w2_ptrs[e];
        const uint8_t* s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k<18>(s2_e, o2_e, n_cta_base + tid, N, w0, w1, w2, w3, w4);
            smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
        }

        const int num_nl = min(4, (N - n_cta_base + 31) >> 5);
        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr = u / U4_ROW, c16 = u - mr * U4_ROW;
                const uint4* src = reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 40;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / 40, c = u - (mr - m_valid) * 40;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int tot_sc = M_TILE * K_BLKS;
            for (int u = tid; u < tot_sc; u += 128) {
                const int mr = u / K_BLKS, kb = u - mr * K_BLKS;
                smSFA[mr][kb] = (mr < m_valid) ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + kb) : 127u;
            }

            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(n_tile) * 288);
                const bool full32 = (n_tile + 32 <= N);
                uint4 wreg[5];
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r = (u * 3641) >> 16;
                        wreg[it] = (full32 || (n_tile + r < N)) ? ld_u4_pol(w2_tile_u4 + u, w_pol) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (nl > 0) __syncthreads();
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r = (u * 3641) >> 16, kb = u - r * 18;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
                __syncthreads();

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1], sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                #pragma unroll 2
                for (int kb = 0; kb < 18; ++kb) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                      | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    const uint32_t sf_w = (kb < 4) ? sf0 : ((kb < 8) ? sf1 : ((kb < 12) ? sf2 : ((kb < 16) ? sf3 : sf4)));
                    const uint32_t sfb  = (sf_w >> ((kb & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r, ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb];
                        ref_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }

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
                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        *reinterpret_cast<float4*>(
                            pair_out_f32 + static_cast<size_t>(p0 + m_off + ms * 16 + ep_r) * N + n_tile + ep_sub * 4) = ov;
                    }
                }
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

__global__ void ref_moe_canonical_combine_kernel(
    const float* __restrict__ pair_out_f32,
    const int32_t* __restrict__ tok_to_pairs,
    const float* __restrict__ shared_out,
    float* __restrict__ moe_out,
    int M, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int h = h4 * 4;
    if (m >= M || h >= H) return;

    float4 acc = shared_out
        ? __ldg(reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * H + h))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int32_t* pids = tok_to_pairs + static_cast<size_t>(m) * kTopK;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int p = pids[k];
        if (p >= 0) {
            const float4 pv = __ldg(reinterpret_cast<const float4*>(pair_out_f32 + static_cast<size_t>(p) * H + h));
            acc.x = __fadd_rn(acc.x, pv.x);
            acc.y = __fadd_rn(acc.y, pv.y);
            acc.z = __fadd_rn(acc.z, pv.z);
            acc.w = __fadd_rn(acc.w, pv.w);
        }
    }
    *reinterpret_cast<float4*>(moe_out + static_cast<size_t>(m) * H + h) = acc;
}

__global__ void ref_l2_prefetch_paced_kernel(const uint8_t* __restrict__ ptr, size_t nbytes, uint32_t pace_ns) {
    const int lane = static_cast<int>(threadIdx.x);
    for (size_t off = 0; off < nbytes; off += 8192u) {
        const size_t p0 = off + static_cast<size_t>(lane) * 128u;
        const size_t p1 = p0 + 4096u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (p0 < nbytes) asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + p0));
        if (p1 < nbytes) asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + p1));
#else
        (void)p0; (void)p1;
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (pace_ns > 0u && off + 8192u < nbytes) __nanosleep(pace_ns);
#else
        (void)pace_ns;
#endif
    }
}

__global__ void ring_wait_sim_kernel(uint32_t wait_us) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    // Simulate ~wait_us RoCE ring wait with 1 thread sleeping (0 DRAM traffic!)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (uint32_t i = 0; i < wait_us; ++i) __nanosleep(1000u);
    }
#else
    (void)wait_us;
#endif
}

__global__ void dense_weight_read_bench_kernel(const uint4* __restrict__ w, size_t n_u4, uint32_t* sink) {
    const uint64_t ef = evict_first_pol();
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = ld_u4_pol(w + i, ef);
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

__global__ void zero_u32_kernel(uint32_t* ptr, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) ptr[i] = 0u;
}

__global__ void gpu_clock_burn_kernel(uint4* buf, size_t n_u4, uint32_t iters) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(1u, 2u, 3u, 4u);
    for (uint32_t k = 0; k < iters; ++k) {
        for (size_t i = idx; i < n_u4; i += stride) {
            uint4 x = __ldg(buf + i);
            v.x ^= x.x; v.y += x.y; v.z ^= x.z; v.w += x.w;
        }
    }
    if (idx == 0 && v.x == 0xDEADBEEFu) buf[0] = v;
}

__global__ void fill_bytes_pattern_kernel(uint8_t* ptr, size_t n, uint32_t seed, bool fp8_safe) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = fp8_safe ? static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)))
                          : static_cast<uint8_t>(h & 0xFFu);
    }
}

struct HybridScalePack {
    std::vector<uint8_t> blob;
    std::vector<uint32_t> offs;
};

static HybridScalePack pack_hybrid_scales(int rows, int cols, uint32_t seed) {
    HybridScalePack out;
    out.offs.resize(rows);
    std::mt19937 rng(seed);
    for (int r = 0; r < rows; ++r) {
        out.offs[r] = static_cast<uint32_t>(out.blob.size());
        uint32_t pick = rng() % 100u;
        uint8_t base = static_cast<uint8_t>(122 + (rng() % 7));
        if (pick < 80u) {
            out.blob.push_back(1u);
            out.blob.push_back(base);
            int nbytes = (cols + 7) / 8;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else if (pick < 99u) {
            out.blob.push_back(2u);
            out.blob.push_back(base);
            int nbytes = (cols + 3) / 4;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else {
            out.blob.push_back(0u);
            for (int c = 0; c < cols; ++c) out.blob.push_back(static_cast<uint8_t>(base + (rng() & 3u)));
        }
    }
    return out;
}

struct CsrRouting {
    int M = 0;
    int E_act = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<int32_t> tok_to_pairs;
    std::vector<uint8_t> pair_slot;
};

static CsrRouting build_routing_from_tok_eids(
    int M, const std::vector<std::vector<int>>& tok_eids, const std::vector<std::vector<float>>& tok_rws
) {
    const int E = kNumRoutedExperts;
    std::vector<int> exp_counts(E, 0);
    for (int m = 0; m < M; ++m) {
        for (int e : tok_eids[m]) exp_counts[e]++;
    }
    CsrRouting r;
    r.M = M;
    r.tok_to_pairs.assign(M * kTopK, -1);
    std::vector<int> e_to_ei(E, -1);
    for (int e = 0; e < E; ++e) {
        if (exp_counts[e] > 0) {
            e_to_ei[e] = static_cast<int>(r.active_exp.size());
            r.active_exp.push_back(e);
        }
    }
    r.E_act = static_cast<int>(r.active_exp.size());
    r.expert_offs.assign(E + 1, 0);
    int cur = 0;
    for (int ei = 0; ei < r.E_act; ++ei) {
        r.expert_offs[ei] = cur;
        cur += exp_counts[r.active_exp[ei]];
    }
    for (int ei = r.E_act; ei <= E; ++ei) r.expert_offs[ei] = cur;

    const int n_pairs = M * kTopK;
    r.expert_rows.resize(n_pairs);
    r.pair_rw.resize(n_pairs);
    r.pair_slot.resize(n_pairs);
    std::vector<int> cursor(r.E_act);
    for (int ei = 0; ei < r.E_act; ++ei) cursor[ei] = r.expert_offs[ei];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            int ei = e_to_ei[tok_eids[m][k]];
            int p = cursor[ei]++;
            r.expert_rows[p] = m;
            r.pair_rw[p] = tok_rws[m][k];
            r.pair_slot[p] = static_cast<uint8_t>(k);
            r.tok_to_pairs[m * kTopK + k] = p;
        }
    }
    return r;
}

static CsrRouting build_routing(int M, int target_e_act, bool zipf, uint32_t seed, int exp_offset) {
    std::mt19937 rng(seed);
    const int E = kNumRoutedExperts;
    target_e_act = std::max(kTopK, std::min(target_e_act, std::min(M * kTopK, E)));
    std::vector<int> pool(target_e_act);
    for (int i = 0; i < target_e_act; ++i) pool[i] = (exp_offset + i) % E;
    std::sort(pool.begin(), pool.end());

    std::vector<double> cdf(target_e_act);
    double sum = 0.0;
    for (int i = 0; i < target_e_act; ++i) {
        double w = zipf ? (1.0 / std::pow(static_cast<double>(i + 1), 0.75)) : 1.0;
        sum += w;
        cdf[i] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::vector<std::vector<int>> tok_eids(M);
    std::vector<std::vector<float>> tok_rws(M, std::vector<float>(kTopK));
    int next_forced = 0;
    for (int m = 0; m < M; ++m) {
        auto& v = tok_eids[m];
        while (static_cast<int>(v.size()) < kTopK) {
            int cand;
            if (next_forced < target_e_act) {
                cand = pool[next_forced++];
            } else {
                double u = static_cast<double>(rng()) / static_cast<double>(rng.max());
                int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (idx >= target_e_act) idx = target_e_act - 1;
                cand = pool[idx];
            }
            if (std::find(v.begin(), v.end(), cand) == v.end()) v.push_back(cand);
        }
        std::sort(v.begin(), v.end());
        float rw_sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[m][k] = 0.05f + 0.35f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            rw_sum += tok_rws[m][k];
        }
        for (int k = 0; k < kTopK; ++k) tok_rws[m][k] = (tok_rws[m][k] / rw_sum) * kRoutedScalingFactor;
    }
    return build_routing_from_tok_eids(M, tok_eids, tok_rws);
}

struct DeviceRoutingSlot {
    int32_t* d_active_exp = nullptr;
    int32_t* d_expert_offs = nullptr;
    int32_t* d_expert_rows = nullptr;
    float*   d_pair_rw = nullptr;
    int32_t* d_tok_to_pairs = nullptr;
    uint8_t* d_pair_slot = nullptr;
    int32_t* d_num_active = nullptr;

    void upload(const CsrRouting& r) {
        CHECK_CUDA(cudaMalloc(&d_active_exp, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_offs, (kNumRoutedExperts + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_rows, r.expert_rows.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_rw, r.pair_rw.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tok_to_pairs, r.tok_to_pairs.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, r.pair_slot.size() * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));

        CHECK_CUDA(cudaMemset(d_active_exp, 0, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_active_exp, r.active_exp.data(), r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_offs, r.expert_offs.data(), r.expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_rows, r.expert_rows.data(), r.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_rw, r.pair_rw.data(), r.pair_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tok_to_pairs, r.tok_to_pairs.data(), r.tok_to_pairs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, r.pair_slot.data(), r.pair_slot.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        int32_t na = r.E_act;
        CHECK_CUDA(cudaMemcpy(d_num_active, &na, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void free_all() {
        if (d_active_exp) cudaFree(d_active_exp);
        if (d_expert_offs) cudaFree(d_expert_offs);
        if (d_expert_rows) cudaFree(d_expert_rows);
        if (d_pair_rw) cudaFree(d_pair_rw);
        if (d_tok_to_pairs) cudaFree(d_tok_to_pairs);
        if (d_pair_slot) cudaFree(d_pair_slot);
        if (d_num_active) cudaFree(d_num_active);
        *this = DeviceRoutingSlot{};
    }
};

struct BenchCase {
    int M;
    int E_act;
    bool zipf;
    const char* label;
};

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    constexpr int H = kHiddenSize;           // 5120
    constexpr int I_rank = kMoeInterPerRank; // 576
    constexpr int E = kNumRoutedExperts;     // 384
    constexpr int K_blks_H = H / 32;         // 160
    constexpr int K_blks_I = I_rank / 32;    // 18

    const size_t w1_exp_bytes = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_exp_bytes = static_cast<size_t>(H) * (I_rank / 2);
    uint8_t *d_w1_pool = nullptr, *d_w3_pool = nullptr, *d_w2_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes));
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x1111u, false);
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x3333u, false);
    fill_bytes_pattern_kernel<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes, 0x2222u, false);

    // Pack realistic hybrid scales (80% 1-bit, 19% 2-bit, 1% raw)
    std::vector<uint8_t> h_s1_all, h_s3_all, h_s2_all;
    std::vector<uint32_t> h_o1_all, h_o3_all, h_o2_all;
    std::vector<size_t> s1_exp_off(E), s3_exp_off(E), s2_exp_off(E);
    std::vector<size_t> o1_exp_off(E), o3_exp_off(E), o2_exp_off(E);
    for (int e = 0; e < E; ++e) {
        auto p1 = pack_hybrid_scales(I_rank, K_blks_H, 1000u + e);
        auto p3 = pack_hybrid_scales(I_rank, K_blks_H, 2000u + e);
        auto p2 = pack_hybrid_scales(H,      K_blks_I, 3000u + e);
        s1_exp_off[e] = h_s1_all.size(); h_s1_all.insert(h_s1_all.end(), p1.blob.begin(), p1.blob.end());
        s3_exp_off[e] = h_s3_all.size(); h_s3_all.insert(h_s3_all.end(), p3.blob.begin(), p3.blob.end());
        s2_exp_off[e] = h_s2_all.size(); h_s2_all.insert(h_s2_all.end(), p2.blob.begin(), p2.blob.end());
        o1_exp_off[e] = h_o1_all.size(); h_o1_all.insert(h_o1_all.end(), p1.offs.begin(), p1.offs.end());
        o3_exp_off[e] = h_o3_all.size(); h_o3_all.insert(h_o3_all.end(), p3.offs.begin(), p3.offs.end());
        o2_exp_off[e] = h_o2_all.size(); h_o2_all.insert(h_o2_all.end(), p2.offs.begin(), p2.offs.end());
    }
    uint8_t *d_s1_pool = nullptr, *d_s3_pool = nullptr, *d_s2_pool = nullptr;
    uint32_t *d_o1_pool = nullptr, *d_o3_pool = nullptr, *d_o2_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_s1_pool, h_s1_all.size()));
    CHECK_CUDA(cudaMalloc(&d_s3_pool, h_s3_all.size()));
    CHECK_CUDA(cudaMalloc(&d_s2_pool, h_s2_all.size()));
    CHECK_CUDA(cudaMalloc(&d_o1_pool, h_o1_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_o3_pool, h_o3_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_o2_pool, h_o2_all.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_s1_pool, h_s1_all.data(), h_s1_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_pool, h_s3_all.data(), h_s3_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_pool, h_s2_all.data(), h_s2_all.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o1_pool, h_o1_all.data(), h_o1_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o3_pool, h_o3_all.data(), h_o3_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o2_pool, h_o2_all.data(), h_o2_all.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w1_ptrs(E), h_w3_ptrs(E), h_w2_ptrs(E);
    std::vector<const uint8_t*> h_s1_ptrs(E), h_s3_ptrs(E), h_s2_ptrs(E);
    std::vector<const uint32_t*> h_o1_ptrs(E), h_o3_ptrs(E), h_o2_ptrs(E);
    for (int e = 0; e < E; ++e) {
        h_w1_ptrs[e] = d_w1_pool + static_cast<size_t>(e) * w1_exp_bytes;
        h_w3_ptrs[e] = d_w3_pool + static_cast<size_t>(e) * w1_exp_bytes;
        h_w2_ptrs[e] = d_w2_pool + static_cast<size_t>(e) * w2_exp_bytes;
        h_s1_ptrs[e] = d_s1_pool + s1_exp_off[e];
        h_s3_ptrs[e] = d_s3_pool + s3_exp_off[e];
        h_s2_ptrs[e] = d_s2_pool + s2_exp_off[e];
        h_o1_ptrs[e] = d_o1_pool + o1_exp_off[e];
        h_o3_ptrs[e] = d_o3_pool + o3_exp_off[e];
        h_o2_ptrs[e] = d_o2_pool + o2_exp_off[e];
    }
    const uint8_t **d_w1_ptrs, **d_w3_ptrs, **d_w2_ptrs, **d_s1_ptrs, **d_s3_ptrs, **d_s2_ptrs;
    const uint32_t **d_o1_ptrs, **d_o3_ptrs, **d_o2_ptrs;
    CHECK_CUDA(cudaMalloc(&d_w1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_o2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3_ptrs, h_w3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_ptrs, h_s3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o1_ptrs, h_o1_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o3_ptrs, h_o3_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_o2_ptrs, h_o2_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    const double avg_s1_exp = static_cast<double>(h_s1_all.size() + h_o1_all.size() * 4) / E;
    const double avg_s3_exp = static_cast<double>(h_s3_all.size() + h_o3_all.size() * 4) / E;
    const double avg_s2_exp = static_cast<double>(h_s2_all.size() + h_o2_all.size() * 4) / E;
    const double w1w3_bytes_per_exp = 2.0 * w1_exp_bytes + avg_s1_exp + avg_s3_exp;
    const double w2_bytes_per_exp   = 1.0 * w2_exp_bytes + avg_s2_exp;
    const double tot_bytes_per_exp  = w1w3_bytes_per_exp + w2_bytes_per_exp;
    std::printf("Pool: 384 experts (I_rank=%d, H=%d) | W1+W3=%.3f MB/exp, W2=%.3f MB/exp, Total=%.3f MB/exp\n",
                I_rank, H, w1w3_bytes_per_exp / 1e6, w2_bytes_per_exp / 1e6, tot_bytes_per_exp / 1e6);

    constexpr int MAX_M = 96;
    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc, *d_ref_act_fp8, *d_ref_act_sc;
    float *d_pair_out, *d_ref_pair_out, *d_shared_out, *d_moe_out, *d_ref_moe_out;
    uint32_t *d_work_ctr, *d_ticket;
    CHECK_CUDA(cudaMalloc(&d_x_fp8, MAX_M * H));
    CHECK_CUDA(cudaMalloc(&d_x_sc, MAX_M * K_blks_H));
    CHECK_CUDA(cudaMalloc(&d_act_fp8, MAX_M * kTopK * I_rank));
    CHECK_CUDA(cudaMalloc(&d_act_sc, MAX_M * kTopK * K_blks_I));
    CHECK_CUDA(cudaMalloc(&d_ref_act_fp8, MAX_M * kTopK * I_rank));
    CHECK_CUDA(cudaMalloc(&d_ref_act_sc, MAX_M * kTopK * K_blks_I));
    CHECK_CUDA(cudaMalloc(&d_pair_out, static_cast<size_t>(MAX_M) * kTopK * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_pair_out, static_cast<size_t>(MAX_M) * kTopK * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_shared_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_moe_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_moe_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(MAX_M) * ((H + 63) / 64) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(MAX_M) * ((H + 63) / 64) * sizeof(uint32_t)));

    fill_bytes_pattern_kernel<<<64, 256>>>(d_x_fp8, MAX_M * H, 0xAAAAu, true);
    {
        std::vector<uint8_t> hsc(MAX_M * K_blks_H);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = static_cast<uint8_t>(122 + (i * 7u) % 7u);
        CHECK_CUDA(cudaMemcpy(d_x_sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));
        std::vector<float> hsh(MAX_M * H);
        for (size_t i = 0; i < hsh.size(); ++i) hsh[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * 0.01f;
        CHECK_CUDA(cudaMemcpy(d_shared_out, hsh.data(), hsh.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Warm up GB10 clock to sustained boost
    uint4* d_burn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_burn, 32ULL * 1024 * 1024));
    gpu_clock_burn_kernel<<<96, 256>>>(d_burn, (32ULL * 1024 * 1024) / 16, 50);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // ========================================================================
    // 1. Occupancy check for K32PP<4> (4 CTAs/SM!), K32PP<8>, K32PP<16>, W2
    // ========================================================================
    {
        auto show_occ = [](const char* name, auto fn) {
            int b = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, 128, 0);
            std::printf("OCC %-28s: %d CTAs/SM\n", name, b);
        };
        show_occ("Cur W1W3<1>",        ref_moe_tc_decode_w1w3_kernel<1>);
        show_occ("Opt K16-M8 (leg)",   ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k16_m8_kernel);
        show_occ("P15I K16Seq<16,PDL>",ds41::decode_moe_opt::rt_moe_decode_w1w3_p15i_k16seq_kernel<16, true>);
        show_occ("P15I K32Seq<8,PDL>", ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<8, true>);
        show_occ("P15I K32Seq<16,PDL>",ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<16, true>);
        show_occ("P15I W2-576<1,2,HM>",ds41::decode_moe_opt::rt_moe_decode_w2_fast_p13c_kernel<576, 1, 2, true, true, true>);
        show_occ("P15I W2-576<1,2>",   ds41::decode_moe_opt::rt_moe_decode_w2_fast_p13c_kernel<576, 1, 2, true, true, false>);
        show_occ("P15I W2-576<2,2>",   ds41::decode_moe_opt::rt_moe_decode_w2_fast_p13c_kernel<576, 2, 2, true, false, false>);
        show_occ("P15I W2-512<1,2>",   ds41::decode_moe_opt::rt_moe_decode_w2_fast_p13c_kernel<512, 1, 2, true, true, false>);
    }

    // ========================================================================
    // 2. END-TO-END COLD-DRAM CUDA GRAPH & EAGER BENCHMARK + 0-ULP + 5x REPLAY
    // ========================================================================
    const BenchCase cases[] = {
        {1,  6,   false, "M=1  E=6  (C1-1tok)"},
        {6,  22,  true,  "M=6  E=22 (C1-Zipf)"},
        {6,  30,  false, "M=6  E=30 (C1-Unif)"},
        {8,  36,  true,  "M=8  E=36 (C1.3-Zp)"},
        {12, 48,  true,  "M=12 E=48 (C2-Zipf)"},
        {16, 60,  true,  "M=16 E=60 (C2.6-Zp)"},
        {24, 96,  true,  "M=24 E=96 (C4-Zipf)"},
        {48, 180, true,  "M=48 E=180(C8-Zipf)"},
        {48, 220, false, "M=48 E=220(C8-Unif)"},
        {64, 240, true,  "M=64 E=240(C10-Zipf)"},
        {96, 300, true,  "M=96 E=300(C16-Zipf)"},
    };

    std::printf("\n=== END-TO-END DECODE MoE (W1W3 + W2 + Combine, Cold-DRAM CUDA Graph, I_rank=576, Hybrid Scales) ===\n");
    std::printf("%-20s | %-11s | %-11s | %-11s | %-12s | %-15s | %-13s\n",
                "Case", "Ref (us)", "NoPDL (us)", "P15I (us)", "40L vs Ref", "P15I GB/s (%)", "0-ULP / 5xRep");
    std::printf("---------------------+-------------+-------------+-------------+--------------+-----------------+--------------\n");

    struct EagerRow {
        const char* label;
        double ref_ms40;
        double p15i_ms40;
        double graph_ref_ms40;
        double graph_nopdl_ms40;
        double graph_p15i_ms40;
    };
    std::vector<EagerRow> eager_rows;

    for (const auto& bc : cases) {
        const int n_slots = std::max(1, std::min(32, (E + bc.E_act - 1) / bc.E_act));
        const int layers_per_graph = std::max(n_slots, (bc.E_act < 40) ? 16 : (bc.E_act < 120 ? 8 : 4));
        std::vector<DeviceRoutingSlot> slots(n_slots);
        int actual_e_sum = 0;
        for (int s = 0; s < n_slots; ++s) {
            auto r = build_routing(bc.M, bc.E_act, bc.zipf, 42u + s * 131u, (s * bc.E_act) % E);
            actual_e_sum += r.E_act;
            slots[s].upload(r);
        }
        const double avg_e = static_cast<double>(actual_e_sum) / n_slots;
        const int max_active = std::min(bc.M * kTopK, E);
        const int w1w3_ntiles = (I_rank + 31) / 32;
        const int w2_ntiles   = (H + 127) / 128;
        const int reps = (bc.E_act <= 60) ? 8 : 4;

        // 0-ULP Exactness Check vs exact1214 reference on slot 0 (both PDL=0 and default PDL=auto + 5x CUDA-Graph replay!)
        {
            const auto& sl = slots[0];
            ref_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I_rank + 31) / 32, max_active), 128, 0, stream>>>(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_ref_act_fp8, d_ref_act_sc, H, I_rank);
            ref_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, max_active), 128, 0, stream>>>(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, d_ref_pair_out, I_rank, H);
            ref_moe_canonical_combine_kernel<<<dim3((H / 4 + 255) / 256, bc.M), 256, 0, stream>>>(
                d_ref_pair_out, sl.d_tok_to_pairs, d_shared_out, d_ref_moe_out, bc.M, H);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint8_t> a0(bc.M * kTopK * I_rank), a1(bc.M * kTopK * I_rank);
            std::vector<uint8_t> s0(bc.M * kTopK * K_blks_I), s1(bc.M * kTopK * K_blks_I);
            std::vector<uint32_t> o0(bc.M * H), o1(bc.M * H);
            CHECK_CUDA(cudaMemcpy(a0.data(), d_ref_act_fp8, a0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), d_ref_act_sc, s0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));

            for (int pdl_ov : {0, -1}) {
                CHECK_CUDA(cudaMemsetAsync(d_act_fp8, 0xCC, bc.M * kTopK * I_rank, stream));
                CHECK_CUDA(cudaMemsetAsync(d_act_sc, 0xCC, bc.M * kTopK * K_blks_I, stream));
                CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xCD, static_cast<size_t>(bc.M) * H * sizeof(float), stream));
                zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
                ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                    d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                    d_act_fp8, d_act_sc, bc.M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, pdl_ov);
                ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                    d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                    sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                    bc.M, I_rank, H, kSMs, stream, pdl_ov);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(a1.data(), d_act_fp8, a1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s1.data(), d_act_sc, s1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
                size_t da = 0, ds = 0, do_ = 0;
                for (size_t i = 0; i < a0.size(); ++i) if (a0[i] != a1[i]) ++da;
                for (size_t i = 0; i < s0.size(); ++i) if (s0[i] != s1[i]) ++ds;
                for (size_t i = 0; i < o0.size(); ++i) if (o0[i] != o1[i]) ++do_;
                if (da != 0 || ds != 0 || do_ != 0) {
                    std::fprintf(stderr, "0-ULP FAIL on %s (pdl_ov=%d): act_fp8=%zu act_sc=%zu moe_out=%zu\n",
                                 bc.label, pdl_ov, da, ds, do_);
                    return 1;
                }
            }

            // 5x consecutive CUDA-Graph replay determinism & 0-ULP verification!
            cudaGraph_t g_rep; cudaGraphExec_t e_rep;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, bc.M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, -1);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                bc.M, I_rank, H, kSMs, stream, -1);
            CHECK_CUDA(cudaStreamEndCapture(stream, &g_rep));
            CHECK_CUDA(cudaGraphInstantiate(&e_rep, g_rep, nullptr, nullptr, 0));
            cudaGraphDestroy(g_rep);
            for (int r = 0; r < 5; ++r) {
                CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xCE, static_cast<size_t>(bc.M) * H * sizeof(float), stream));
                CHECK_CUDA(cudaGraphLaunch(e_rep, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < o0.size(); ++i) {
                    if (o0[i] != o1[i]) {
                        std::fprintf(stderr, "5x GRAPH REPLAY FAIL on %s (rep=%d, idx=%zu)\n", bc.label, r + 1, i);
                        return 1;
                    }
                }
            }
            cudaGraphExecDestroy(e_rep);
        }

        auto capture_exec = [&](auto launch_fn) -> cudaGraphExec_t {
            cudaGraph_t graph; cudaGraphExec_t exec;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < layers_per_graph; ++l) launch_fn(slots[l % n_slots]);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            return exec;
        };
        auto time_exec = [&](cudaGraphExec_t exec) -> double {
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(e1, stream));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
        };
        auto time_eager = [&](auto launch_fn) -> double {
            for (int l = 0; l < layers_per_graph; ++l) launch_fn(slots[l % n_slots]);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int r = 0; r < reps; ++r) {
                for (int l = 0; l < layers_per_graph; ++l) launch_fn(slots[l % n_slots]);
            }
            CHECK_CUDA(cudaEventRecord(e1, stream));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (static_cast<double>(ms) * 1000.0) / (reps * layers_per_graph);
        };

        auto run_ref = [&](const DeviceRoutingSlot& sl) {
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            if (bc.M <= 64) {
                ref_moe_tc_decode_w1w3_kernel<1><<<std::min(max_active * w1w3_ntiles, kSMs * 4), 128, 0, stream>>>(
                    d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                    d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                    d_act_fp8, d_act_sc, H, I_rank, sl.d_num_active, d_work_ctr + 0);
                ref_moe_tc_decode_w2_fast576_kernel<1><<<std::min(max_active * w2_ntiles, kSMs * 4), 128, 0, stream>>>(
                    d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, d_pair_out, H, d_work_ctr + 1);
            } else {
                ref_moe_tc_decode_w1w3_kernel<2><<<std::min(max_active * w1w3_ntiles, kSMs * 3), 128, 0, stream>>>(
                    d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                    d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                    d_act_fp8, d_act_sc, H, I_rank, sl.d_num_active, d_work_ctr + 0);
                ref_moe_tc_decode_w2_fast576_kernel<2><<<std::min(max_active * w2_ntiles, kSMs * 3), 128, 0, stream>>>(
                    d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_o2_ptrs, d_pair_out, H, d_work_ctr + 1);
            }
            ref_moe_canonical_combine_kernel<<<dim3((H / 4 + 255) / 256, bc.M), 256, 0, stream>>>(
                d_pair_out, sl.d_tok_to_pairs, d_shared_out, d_moe_out, bc.M, H);
        };
        auto run_p15i = [&](const DeviceRoutingSlot& sl, int pdl_ov) {
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, bc.M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream, pdl_ov);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                bc.M, I_rank, H, kSMs, stream, pdl_ov);
        };

        cudaGraphExec_t exec_before = capture_exec(run_ref);
        cudaGraphExec_t exec_nopdl  = capture_exec([&](const DeviceRoutingSlot& sl) { run_p15i(sl, 0); });
        cudaGraphExec_t exec_after  = capture_exec([&](const DeviceRoutingSlot& sl) { run_p15i(sl, -1); });

        // Warmup all graphs + interleaved A/B/C median (eliminates GB10 boost clock drift!)
        CHECK_CUDA(cudaGraphLaunch(exec_before, stream));
        CHECK_CUDA(cudaGraphLaunch(exec_nopdl, stream));
        CHECK_CUDA(cudaGraphLaunch(exec_after, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        double tb[3], tn[3], ta[3];
        for (int k = 0; k < 3; ++k) {
            tb[k] = time_exec(exec_before);
            tn[k] = time_exec(exec_nopdl);
            ta[k] = time_exec(exec_after);
        }
        std::sort(tb, tb + 3);
        std::sort(tn, tn + 3);
        std::sort(ta, ta + 3);
        double before_us = tb[1];
        double nopdl_us  = tn[1];
        double after_us  = ta[1];
        cudaGraphExecDestroy(exec_before);
        cudaGraphExecDestroy(exec_nopdl);
        cudaGraphExecDestroy(exec_after);

        // Eager timing (interleaved median of 3)
        double eb[3], ea[3];
        for (int k = 0; k < 3; ++k) {
            eb[k] = time_eager(run_ref);
            ea[k] = time_eager([&](const DeviceRoutingSlot& sl) { run_p15i(sl, -1); });
        }
        std::sort(eb, eb + 3);
        std::sort(ea, ea + 3);
        eager_rows.push_back({
            bc.label,
            eb[1] * 40.0 / 1000.0,
            ea[1] * 40.0 / 1000.0,
            before_us * 40.0 / 1000.0,
            nopdl_us  * 40.0 / 1000.0,
            after_us  * 40.0 / 1000.0
        });

        double a_gbs = (avg_e * tot_bytes_per_exp) / (after_us * 1e3);
        double delta_40l_ms = (after_us - before_us) * 40.0 / 1000.0;
        std::printf("%-20s | %8.1f us | %8.1f us | %8.1f us | %+8.2f ms | %6.1f (%5.1f%%) | 0d / 5xPASS\n",
                    bc.label, before_us, nopdl_us, after_us, delta_40l_ms,
                    a_gbs, 100.0 * a_gbs / kGb10CeilGBs);

        for (auto& sl : slots) sl.free_all();
    }

    std::printf("\n=== 40-LAYER COLD-DRAM SUMMARY (CUDA-Graph vs Eager, ms/40L) ===\n");
    std::printf("%-20s | %-11s | %-11s | %-11s | %-11s | %-11s | %-10s\n",
                "Case", "Graph Ref", "Graph NoPDL", "Graph P15I", "Eager Ref", "Eager P15I", "PDL Gain");
    std::printf("---------------------+-------------+-------------+-------------+-------------+-------------+-----------\n");
    for (const auto& er : eager_rows) {
        std::printf("%-20s | %8.2f ms | %8.2f ms | %8.2f ms | %8.2f ms | %8.2f ms | %+7.3f ms\n",
                    er.label, er.graph_ref_ms40, er.graph_nopdl_ms40, er.graph_p15i_ms40,
                    er.ref_ms40, er.p15i_ms40, er.graph_p15i_ms40 - er.graph_nopdl_ms40);
    }

    // ========================================================================
    // 3. STRICT BATCH-INVARIANCE CHECK: M=1 == M=6 == M=8 == M=12 == M=16 == M=48 == M=96
    // ========================================================================
    {
        std::vector<int> tok0_eids = {7, 42, 103, 199, 256, 371};
        std::vector<float> tok0_rws = {0.31f, 0.28f, 0.26f, 0.24f, 0.22f, 0.19f};
        auto run_for_M = [&](int M) -> std::vector<uint32_t> {
            std::mt19937 rng(999u + M);
            std::vector<std::vector<int>> eids(M);
            std::vector<std::vector<float>> rws(M, std::vector<float>(kTopK));
            eids[0] = tok0_eids; rws[0] = tok0_rws;
            for (int m = 1; m < M; ++m) {
                while (static_cast<int>(eids[m].size()) < kTopK) {
                    int c = static_cast<int>(rng() % E);
                    if (std::find(eids[m].begin(), eids[m].end(), c) == eids[m].end()) eids[m].push_back(c);
                }
                std::sort(eids[m].begin(), eids[m].end());
                for (int k = 0; k < kTopK; ++k) rws[m][k] = 0.25f;
            }
            DeviceRoutingSlot sl;
            sl.upload(build_routing_from_tok_eids(M, eids, rws));
            CHECK_CUDA(cudaMemsetAsync(d_moe_out, 0xEE, static_cast<size_t>(M) * H * sizeof(float), stream));
            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_o2_ptrs,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                M, I_rank, H, kSMs, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> out0(H);
            CHECK_CUDA(cudaMemcpy(out0.data(), d_moe_out, H * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            sl.free_all();
            return out0;
        };
        auto t0_m1 = run_for_M(1);
        for (int M : {6, 8, 12, 16, 48, 96}) {
            auto t0_m = run_for_M(M);
            size_t diffs = 0;
            for (int i = 0; i < H; ++i) if (t0_m1[i] != t0_m[i]) ++diffs;
            if (diffs != 0) {
                std::fprintf(stderr, "BATCH-INVARIANCE FAIL: M=1 vs M=%d -> %zu diffs\n", M, diffs);
                return 1;
            }
        }
        std::printf("\nBATCH-INVARIANCE CHECK (M=1==6==8==12==16==48==96, token 0): 0 ULP / 0 bit diffs [PASS]\n");
    }

    // ========================================================================
    // 4. EXTRA 0-ULP CHECKS: Raw F8_E8M0 scales (offs==nullptr) & I_rank=512
    // ========================================================================
    {
        // 4a. Uncompressed raw F8_E8M0 scales on M=6, 48
        const size_t raw_s1_bytes = static_cast<size_t>(I_rank) * K_blks_H;
        const size_t raw_s2_bytes = static_cast<size_t>(H) * K_blks_I;
        uint8_t *d_rs1, *d_rs3, *d_rs2;
        CHECK_CUDA(cudaMalloc(&d_rs1, 32 * raw_s1_bytes));
        CHECK_CUDA(cudaMalloc(&d_rs3, 32 * raw_s1_bytes));
        CHECK_CUDA(cudaMalloc(&d_rs2, 32 * raw_s2_bytes));
        std::vector<uint8_t> h1(32 * raw_s1_bytes), h3(32 * raw_s1_bytes), h2(32 * raw_s2_bytes);
        for (size_t i = 0; i < h1.size(); ++i) h1[i] = static_cast<uint8_t>(123 + (i * 13u) % 6u);
        for (size_t i = 0; i < h3.size(); ++i) h3[i] = static_cast<uint8_t>(124 + (i * 17u) % 6u);
        for (size_t i = 0; i < h2.size(); ++i) h2[i] = static_cast<uint8_t>(122 + (i * 19u) % 6u);
        CHECK_CUDA(cudaMemcpy(d_rs1, h1.data(), h1.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs3, h3.data(), h3.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs2, h2.data(), h2.size(), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> hrs1(E), hrs3(E), hrs2(E);
        for (int e = 0; e < E; ++e) {
            hrs1[e] = d_rs1 + static_cast<size_t>(e % 32) * raw_s1_bytes;
            hrs3[e] = d_rs3 + static_cast<size_t>(e % 32) * raw_s1_bytes;
            hrs2[e] = d_rs2 + static_cast<size_t>(e % 32) * raw_s2_bytes;
        }
        const uint8_t **d_rs1_p, **d_rs3_p, **d_rs2_p;
        CHECK_CUDA(cudaMalloc(&d_rs1_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_rs3_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d_rs2_p, E * sizeof(void*)));
        CHECK_CUDA(cudaMemcpy(d_rs1_p, hrs1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs3_p, hrs3.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs2_p, hrs2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        for (int M : {1, 6, 8, 16, 48}) {
            DeviceRoutingSlot sl;
            sl.upload(build_routing(M, std::min(M * 4, 120), true, 777u + M, 0));
            const int ma = std::min(M * kTopK, E);
            ref_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I_rank + 31) / 32, ma), 128, 0, stream>>>(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_rs1_p, nullptr, d_w3_ptrs, d_rs3_p, nullptr,
                d_ref_act_fp8, d_ref_act_sc, H, I_rank);
            ref_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, ma), 128, 0, stream>>>(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp,
                d_w2_ptrs, d_rs2_p, nullptr, d_ref_pair_out, I_rank, H);
            ref_moe_canonical_combine_kernel<<<dim3((H / 4 + 255) / 256, M), 256, 0, stream>>>(
                d_ref_pair_out, sl.d_tok_to_pairs, d_shared_out, d_ref_moe_out, M, H);

            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_rs1_p, nullptr, d_w3_ptrs, d_rs3_p, nullptr,
                d_act_fp8, d_act_sc, M, H, I_rank, kSMs, sl.d_num_active, d_work_ctr + 0, stream);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d_rs2_p, nullptr,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                M, I_rank, H, kSMs, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> o0(M * H), o1(M * H);
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o0.size(); ++i) {
                if (o0[i] != o1[i]) { std::fprintf(stderr, "RAW-SCALE FAIL M=%d\n", M); return 1; }
            }
            sl.free_all();
        }
        cudaFree(d_rs1); cudaFree(d_rs3); cudaFree(d_rs2);
        cudaFree(d_rs1_p); cudaFree(d_rs3_p); cudaFree(d_rs2_p);
        std::printf("RAW F8_E8M0 SCALE PARITY (M=1,6,8,16,48, I_rank=576): 0 ULP / 0 bit diffs [PASS]\n");

        // 4b. I_rank = 512 with hybrid scales on M=1, 6, 48
        constexpr int I512 = 512;
        constexpr int K512_BLKS = I512 / 32;
        std::vector<uint8_t> h512_s2; std::vector<uint32_t> h512_o2;
        std::vector<size_t> off512_s(32), off512_o(32);
        for (int e = 0; e < 32; ++e) {
            auto p2 = pack_hybrid_scales(H, K512_BLKS, 5120u + e);
            off512_s[e] = h512_s2.size(); h512_s2.insert(h512_s2.end(), p2.blob.begin(), p2.blob.end());
            off512_o[e] = h512_o2.size(); h512_o2.insert(h512_o2.end(), p2.offs.begin(), p2.offs.end());
        }
        uint8_t* d512_s2; uint32_t* d512_o2;
        CHECK_CUDA(cudaMalloc(&d512_s2, h512_s2.size()));
        CHECK_CUDA(cudaMalloc(&d512_o2, h512_o2.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d512_s2, h512_s2.data(), h512_s2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d512_o2, h512_o2.data(), h512_o2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> h512_sp(E); std::vector<const uint32_t*> h512_op(E);
        for (int e = 0; e < E; ++e) { h512_sp[e] = d512_s2 + off512_s[e % 32]; h512_op[e] = d512_o2 + off512_o[e % 32]; }
        const uint8_t** d512_sp; const uint32_t** d512_op;
        CHECK_CUDA(cudaMalloc(&d512_sp, E * sizeof(void*)));
        CHECK_CUDA(cudaMalloc(&d512_op, E * sizeof(void*)));
        CHECK_CUDA(cudaMemcpy(d512_sp, h512_sp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d512_op, h512_op.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        for (int M : {1, 6, 8, 16, 48}) {
            DeviceRoutingSlot sl;
            sl.upload(build_routing(M, std::min(M * 4, 120), true, 888u + M, 0));
            const int ma = std::min(M * kTopK, E);
            ref_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I512 + 31) / 32, ma), 128, 0, stream>>>(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_ref_act_fp8, d_ref_act_sc, H, I512);
            ref_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, ma), 128, 0, stream>>>(
                d_ref_act_fp8, d_ref_act_sc, sl.d_expert_offs, sl.d_active_exp,
                d_w2_ptrs, d512_sp, d512_op, d_ref_pair_out, I512, H);
            ref_moe_canonical_combine_kernel<<<dim3((H / 4 + 255) / 256, M), 256, 0, stream>>>(
                d_ref_pair_out, sl.d_tok_to_pairs, d_shared_out, d_ref_moe_out, M, H);

            zero_u32_kernel<<<1, 32, 0, stream>>>(d_work_ctr, 4);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_x_fp8, d_x_sc, sl.d_expert_rows, sl.d_pair_rw, sl.d_expert_offs, sl.d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_o1_ptrs, d_w3_ptrs, d_s3_ptrs, d_o3_ptrs,
                d_act_fp8, d_act_sc, M, H, I512, kSMs, sl.d_num_active, d_work_ctr + 0, stream);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                d_act_fp8, d_act_sc, sl.d_expert_offs, sl.d_active_exp, sl.d_num_active,
                d_w2_ptrs, d512_sp, d512_op,
                sl.d_expert_rows, sl.d_pair_slot, d_shared_out, d_moe_out, d_ticket, d_work_ctr + 1,
                M, I512, H, kSMs, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> o0(M * H), o1(M * H);
            CHECK_CUDA(cudaMemcpy(o0.data(), d_ref_moe_out, o0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o1.data(), d_moe_out, o1.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o0.size(); ++i) {
                if (o0[i] != o1[i]) { std::fprintf(stderr, "I512 FAIL M=%d\n", M); return 1; }
            }
            sl.free_all();
        }
        cudaFree(d512_s2); cudaFree(d512_o2); cudaFree(d512_sp); cudaFree(d512_op);
        std::printf("I_rank=512 HYBRID SCALE PARITY (M=1,6,8,16,48):       0 ULP / 0 bit diffs [PASS]\n");
    }

    // ========================================================================
    // 5. ZERO-STALL PACED L2 WEIGHT PREFETCH BENCHMARK (35 us Ring-Wait Sim)
    // ========================================================================
    std::printf("\n=== PACED L2 WEIGHT PREFETCH BENCHMARK (Cold vs Post-35us-Ring-Wait L2-Hot) ===\n");
    std::printf("%-10s | %-11s | %-11s | %-11s | %-11s | %-13s | %-16s\n",
                "Size", "Cold Read", "Cur 1W-PF", "4-CTA PF", "8-CTA PF", "Read Post-35u", "Saved / 80x AR");
    std::printf("-----------+-------------+-------------+-------------+-------------+---------------+-----------------\n");
    {
        constexpr int N_SLABS = 48;
        constexpr size_t SLAB_STRIDE = 4ULL * 1024 * 1024;
        const size_t sizes[] = {2ULL * 1024 * 1024, 3ULL * 1024 * 1024, 4ULL * 1024 * 1024};

        auto time_slabs = [&](auto fn, int reps_s) -> double {
            cudaGraph_t graph; cudaGraphExec_t exec;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int s = 0; s < N_SLABS; ++s) fn(d_w1_pool + static_cast<size_t>(s) * SLAB_STRIDE);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int r = 0; r < reps_s; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaEventRecord(e1, stream));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
            return (static_cast<double>(ms) * 1000.0) / (reps_s * N_SLABS);
        };

        // Measure pure simulated 35 us ring-wait kernel baseline
        double t_wait35 = time_slabs([&](const uint8_t*) {
            ring_wait_sim_kernel<<<1, 32, 0, stream>>>(35u);
        }, 4);

        for (size_t sz : sizes) {
            double t_cold = time_slabs([&](const uint8_t* p) {
                dense_weight_read_bench_kernel<<<96, 256, 0, stream>>>(reinterpret_cast<const uint4*>(p), sz / 16, d_work_ctr);
            }, 6);
            double t_pf1w = time_slabs([&](const uint8_t* p) {
                ref_l2_prefetch_paced_kernel<<<1, 32, 0, stream>>>(p, sz, 16u);
            }, 6);
            double t_pf4c = time_slabs([&](const uint8_t* p) {
                ds41::decode_moe_opt::launch_prefetch_l2_weights_p13c(p, sz, nullptr, 0, stream, 4, 0u);
            }, 6);
            double t_pf8c = time_slabs([&](const uint8_t* p) {
                ds41::decode_moe_opt::launch_prefetch_l2_weights_p13c(p, sz, nullptr, 0, stream, 8, 0u);
            }, 6);
            // Launch 4-CTA PF -> wait 35us (simulating RoCE AR completing) -> read weights!
            double t_pf_wait_read = time_slabs([&](const uint8_t* p) {
                ds41::decode_moe_opt::launch_prefetch_l2_weights_p13c(p, sz, nullptr, 0, stream, 4, 0u);
                ring_wait_sim_kernel<<<1, 32, 0, stream>>>(35u);
                dense_weight_read_bench_kernel<<<96, 256, 0, stream>>>(reinterpret_cast<const uint4*>(p), sz / 16, d_work_ctr);
            }, 4);
            double t_pf_wait_only = time_slabs([&](const uint8_t* p) {
                ds41::decode_moe_opt::launch_prefetch_l2_weights_p13c(p, sz, nullptr, 0, stream, 4, 0u);
                ring_wait_sim_kernel<<<1, 32, 0, stream>>>(35u);
            }, 4);
            double t_post_35u = std::max(0.0, t_pf_wait_read - t_pf_wait_only);
            double saved = t_cold - t_post_35u;
            std::printf("%4.1f MiB   | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %10.2f us | %+5.2f us (%+.2fms)\n",
                        static_cast<double>(sz) / (1024.0 * 1024.0),
                        t_cold, t_pf1w, t_pf4c, t_pf8c, t_post_35u, saved, saved * 80.0 / 1000.0);
        }
        (void)t_wait35;
    }

    std::printf("\nALL PASS 13C VERIFICATION & BENCHMARK CHECKS PASSED!\n");
    return 0;
}

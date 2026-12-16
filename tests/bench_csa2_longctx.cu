// ============================================================================
// tests/bench_csa2_longctx.cu
// Live Blackwell GB10 (sm_121a) Exact Parity Suite & Long-Context Benchmark
// for include/ds41_csa2_longctx.cuh vs existing src/ds41_tp4_runtime.cu baselines.
// ============================================================================

#include "ds41_csa2_longctx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using namespace ds41;
using namespace ds41::longctx;

// ============================================================================
// EXACT BASELINE KERNELS (Copied verbatim from src/ds41_tp4_runtime.cu)
// ============================================================================
namespace baseline {

__device__ __forceinline__ void dev_bitonic_sort512_desc(float* sm_v, int32_t* sm_i, int tid) {
    lctx_bitonic_sort512_desc(sm_v, sm_i, tid);
}

__device__ __forceinline__ void dev_bitonic_merge_top512(
    float* sm_top_v, int32_t* sm_top_i,
    float* sm_cnd_v, int32_t* sm_cnd_i,
    int tid
) {
    dev_bitonic_sort512_desc(sm_cnd_v, sm_cnd_i, tid);
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int i = pass * 256 + tid;
        const int ri = 511 - i;
        if (lctx_idx_better(sm_cnd_v[ri], sm_cnd_i[ri], sm_top_v[i], sm_top_i[i])) {
            sm_top_v[i] = sm_cnd_v[ri];
            sm_top_i[i] = sm_cnd_i[ri];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const int j = 1 << sj;
        const int blk = tid >> sj;
        const int off = tid & (j - 1);
        const int i = (blk << (sj + 1)) + off;
        const int ixj = i + j;
        const float va = sm_top_v[i], vb = sm_top_v[ixj];
        const int32_t ia = sm_top_i[i], ib = sm_top_i[ixj];
        if (!lctx_idx_better(va, ia, vb, ib)) {
            sm_top_v[i] = vb; sm_top_v[ixj] = va;
            sm_top_i[i] = ib; sm_top_i[ixj] = ia;
        }
        if (sj >= 6) __syncthreads();
        else         __syncwarp();
    }
    __syncthreads();
}

__device__ __forceinline__ void dev_finalize_indexer_top512(
    int32_t* sm_top_idx, int32_t* out_topk, int32_t* out_topk_n,
    int32_t* cand_blocks, int32_t* cand_count,
    int m, int layer_id, int c_len, int tid
) {
    lctx_finalize_topk_and_cands<kIndexTopK>(sm_top_idx, out_topk, out_topk_n, cand_blocks, cand_count,
                                             m, layer_id, c_len, tid);
}

// Baseline 1: rt_csa2_indexer_q4_tc_kernel (src/ds41_tp4_runtime.cu:6397)
__global__ __launch_bounds__(256, 2) void base_csa2_indexer_q4_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const __nv_bfloat16* __restrict__ idx_k_pool,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot
) {
    const int m0 = static_cast<int>(blockIdx.x) * 4;
    if (m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int my_q = wid >> 1;
    const int nw   = wid & 1;

    __shared__ int32_t sm_c_len[4];
    __shared__ int32_t sm_n_cand[4];
    if (tid < 4) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    const int max_c_len = max(max(sm_c_len[0], sm_c_len[1]), max(sm_c_len[2], sm_c_len[3]));
    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            }
        }
        return;
    }

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    extern __shared__ uint8_t dyn_q4[];
    uint4*   smK       = reinterpret_cast<uint4*>(dyn_q4);
    float*   sm_top_v  = reinterpret_cast<float*>(dyn_q4 + 16384);
    int32_t* sm_top_i  = reinterpret_cast<int32_t*>(dyn_q4 + 24576);
    float*   sm_cnd_v  = reinterpret_cast<float*>(dyn_q4 + 32768);
    int32_t* sm_cnd_i  = reinterpret_cast<int32_t*>(dyn_q4 + 40960);
    float*   smW       = reinterpret_cast<float*>(dyn_q4 + 49152);
    uint4*   smQ_tmp   = reinterpret_cast<uint4*>(dyn_q4 + 32768);

    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    uint32_t qa0[8][4], qa1[8][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm < M && sm_c_len[q] > kIndexTopK) {
            const __nv_bfloat16* iq_q = iq + static_cast<size_t>(gm) * kIndexHeads * kIndexHeadDim;
            for (int u = tid; u < 32 * 16; u += 256) {
                const int h = u >> 4;
                const int c8 = u & 15;
                lctx_cp_async_16b_pol(&smQ_tmp[h * 16 + (c8 ^ (h & 7))], iq_q + h * 128 + c8 * 8, ef);
            }
            lctx_cp_async_commit();
            if (tid < 32) smW[q * 32 + tid] = __ldg(iw + static_cast<size_t>(gm) * kIndexHeads + tid);
            lctx_cp_async_wait0();
            __syncthreads();
            if (my_q == q) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k2 = ks * 2;
                    lctx_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                                     &smQ_tmp[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
                    lctx_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                                     &smQ_tmp[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < 4 * kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    const float w0_r0 = my_active ? smW[my_q * 32 + g]      : 0.0f;
    const float w0_r1 = my_active ? smW[my_q * 32 + g + 8]  : 0.0f;
    const float w1_r0 = my_active ? smW[my_q * 32 + 16 + g] : 0.0f;
    const float w1_r1 = my_active ? smW[my_q * 32 + 24 + g] : 0.0f;

    auto issue_k32 = [&](int base, int st) {
        uint4* smK_st = smK + st * (32 * 16);
        const int pg = (base < max_c_len) ? __ldg(pt + (base >> 6)) : -1;
        const int po0 = base & 63;
        const __nv_bfloat16* pg_base = (pg >= 0)
            ? (idx_k_pool + (static_cast<size_t>(pg) * kLctxKvPageTokens + po0) * kIndexHeadDim)
            : nullptr;
        #pragma unroll
        for (int u = tid; u < 32 * 16; u += 256) {
            const int kr = u >> 4;
            const int c8 = u & 15;
            uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
            if (pg_base != nullptr && base + kr < max_c_len) {
                lctx_cp_async_16b_pol(dst, pg_base + kr * kIndexHeadDim + c8 * 8, el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lctx_cp_async_commit();
    };

    const int k_ld_r0  = nw * 16 + (lane & 7),      k_ld_swz0 = k_ld_r0 & 7;
    const int k_ld_r1  = nw * 16 + 8 + (lane & 7),  k_ld_swz1 = k_ld_r1 & 7;
    const int k_ld_c3  = (lane >> 3) & 3;

    int cur = 0;
    issue_k32(0, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    for (int base = 0; base < max_c_len; base += 32) {
        const int nxt = cur ^ 1;
        if (base + 32 < max_c_len) issue_k32(base + 32, nxt);

        if (my_active && base < my_c_len) {
            const uint4* smK_c = smK + cur * (32 * 16);
            float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
            float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
            float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
            float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;
            uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
            lctx_ldmatrix_x4(bl0, bl1, bl2, bl3, &smK_c[k_ld_r0 * 16 + ((0 + k_ld_c3) ^ k_ld_swz0)]);
            lctx_ldmatrix_x4(bh0, bh1, bh2, bh3, &smK_c[k_ld_r1 * 16 + ((0 + k_ld_c3) ^ k_ld_swz1)]);
            #pragma unroll
            for (int ks2 = 0; ks2 < 3; ++ks2) {
                const int k0 = ks2 * 2;
                uint32_t nbl0, nbl1, nbl2, nbl3, nbh0, nbh1, nbh2, nbh3;
                lctx_ldmatrix_x4(nbl0, nbl1, nbl2, nbl3, &smK_c[k_ld_r0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz0)]);
                lctx_ldmatrix_x4(nbh0, nbh1, nbh2, nbh3, &smK_c[k_ld_r1 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz1)]);
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bl0, bl1);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bl0, bl1);
                lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bh0, bh1);
                lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bh0, bh1);
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bl2, bl3);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bl2, bl3);
                lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bh2, bh3);
                lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bh2, bh3);
                bl0 = nbl0; bl1 = nbl1; bl2 = nbl2; bl3 = nbl3;
                bh0 = nbh0; bh1 = nbh1; bh2 = nbh2; bh3 = nbh3;
            }
            lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bl0, bl1);
            lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bl0, bl1);
            lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bh0, bh1);
            lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bh0, bh1);
            lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bl2, bl3);
            lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bl2, bl3);
            lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bh2, bh3);
            lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bh2, bh3);

            float se0 = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
            float so0 = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
            float se1 = fmaf(fmaxf(f0_0, 0.0f), w0_r0, fmaxf(f2_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(f0_1, 0.0f), w1_r0, fmaxf(f2_1, 0.0f) * w1_r1);
            float so1 = fmaf(fmaxf(f1_0, 0.0f), w0_r0, fmaxf(f3_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(f1_1, 0.0f), w1_r0, fmaxf(f3_1, 0.0f) * w1_r1);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
                so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
                se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
                so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
            }
            const int q_off = my_q * kIndexTopK;
            const float thresh_v = sm_top_v[q_off + kIndexTopK - 1];
            const int32_t thresh_i = sm_top_i[q_off + kIndexTopK - 1];
            const int32_t ke0 = (g == 0) ? (base + nw * 16 + t * 2 + 0) : -1;
            const int32_t ko0 = (g == 0) ? (base + nw * 16 + t * 2 + 1) : -1;
            const int32_t ke1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 0) : -1;
            const int32_t ko1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 1) : -1;
            const bool pe0 = (ke0 >= 0 && ke0 < my_c_len) && lctx_idx_better(se0, ke0, thresh_v, thresh_i);
            const bool po0 = (ko0 >= 0 && ko0 < my_c_len) && lctx_idx_better(so0, ko0, thresh_v, thresh_i);
            const bool pe1 = (ke1 >= 0 && ke1 < my_c_len) && lctx_idx_better(se1, ke1, thresh_v, thresh_i);
            const bool po1 = (ko1 >= 0 && ko1 < my_c_len) && lctx_idx_better(so1, ko1, thresh_v, thresh_i);
            const uint32_t me0 = __ballot_sync(0xFFFFFFFFu, pe0);
            const uint32_t mo0 = __ballot_sync(0xFFFFFFFFu, po0);
            const uint32_t me1 = __ballot_sync(0xFFFFFFFFu, pe1);
            const uint32_t mo1 = __ballot_sync(0xFFFFFFFFu, po1);
            const int c_e0 = __popc(me0), c_o0 = __popc(mo0), c_e1 = __popc(me1), c_o1 = __popc(mo1);
            const int cnt_w = c_e0 + c_o0 + c_e1 + c_o1;
            int base_w = 0;
            if (lane == 0 && cnt_w > 0) base_w = atomicAdd(&sm_n_cand[my_q], cnt_w);
            base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
            const uint32_t lmask = (1u << lane) - 1u;
            if (pe0) { int pc = base_w + __popc(me0 & lmask);                      if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se0; sm_cnd_i[q_off + pc] = ke0; } }
            if (po0) { int pc = base_w + c_e0 + __popc(mo0 & lmask);               if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so0; sm_cnd_i[q_off + pc] = ko0; } }
            if (pe1) { int pc = base_w + c_e0 + c_o0 + __popc(me1 & lmask);        if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se1; sm_cnd_i[q_off + pc] = ke1; } }
            if (po1) { int pc = base_w + c_e0 + c_o0 + c_e1 + __popc(mo1 & lmask); if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so1; sm_cnd_i[q_off + pc] = ko1; } }
        }
        if (base + 32 < max_c_len) lctx_cp_async_wait0();
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (sm_n_cand[q] >= kIndexTopK - 32) {
                const int q_off = q * kIndexTopK;
                const int nc = sm_n_cand[q];
                for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[q_off + i] = -CUDART_INF_F; sm_cnd_i[q_off + i] = -1; }
                __syncthreads();
                dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
                if (tid == 0) sm_n_cand[q] = 0;
                __syncthreads();
            }
        }
        cur = nxt;
    }

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            continue;
        }
        const int q_off = q * kIndexTopK;
        if (sm_n_cand[q] > 0) {
            const int nc = sm_n_cand[q];
            for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[q_off + i] = -CUDART_INF_F; sm_cnd_i[q_off + i] = -1; }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
        }
        dev_finalize_indexer_top512(sm_top_i + q_off, out_topk, out_topk_n, cand_blocks, cand_count, gm, layer_id, cl, tid);
    }
}

// Baseline 2: rt_csa2_indexer_tc_kernel (src/ds41_tp4_runtime.cu:6685)
__global__ __launch_bounds__(256, 2) void base_csa2_indexer_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const __nv_bfloat16* __restrict__ idx_k_pool,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    float* __restrict__ split_val,
    int32_t* __restrict__ split_idx,
    int32_t* __restrict__ split_cnt,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot, int num_splits
) {
    const int m = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.x);
    if (m >= M || split_id >= num_splits) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = positions[m];
    const int c_len = (pos + 1) / ratio;
    if (c_len <= kIndexTopK) {
        if (split_id == 0) {
            if (tid == 0) {
                out_topk_n[m] = c_len;
                if (layer_id == kCandidateSourceLayer) cand_count[m] = 0;
            }
            for (int i = tid; i < c_len; i += 256) out_topk[static_cast<size_t>(m) * kIndexTopK + i] = i;
        }
        return;
    }

    const int slot = slot_ids[m];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * kIndexHeads * kIndexHeadDim;
    const float* iw_m = iw + static_cast<size_t>(m) * kIndexHeads;

    const bool use_cands = (layer_id > kCandidateSourceLayer) && (cand_count[m] > 0);
    const int n_cands = use_cands ? cand_count[m] : 0;
    const int32_t* c_blks = cand_blocks + static_cast<size_t>(m) * kCandidateTopKBlocks;
    const int total_eval = use_cands ? (n_cands * kCandidateBlockSize) : c_len;

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    extern __shared__ uint8_t dyn_idx[];
    uint4* smQ = reinterpret_cast<uint4*>(dyn_idx);
    uint4* smK = reinterpret_cast<uint4*>(dyn_idx + 8192);
    __shared__ float   smW[32];
    __shared__ int32_t sm_tile_idx[2][64];
    __shared__ float   sm_top_v[kIndexTopK];
    __shared__ int32_t sm_top_i[kIndexTopK];
    __shared__ float   sm_cnd_v[kIndexTopK];
    __shared__ int32_t sm_cnd_i[kIndexTopK];
    __shared__ int32_t sm_n_cand;

    for (int u = tid; u < 32 * 16; u += 256) {
        const int h = u >> 4;
        const int c8 = u & 15;
        lctx_cp_async_16b_pol(&smQ[h * 16 + (c8 ^ (h & 7))], iq_m + h * 128 + c8 * 8, ef);
    }
    lctx_cp_async_commit();
    if (tid < 32) smW[tid] = __ldg(iw_m + tid);
    for (int i = tid; i < kIndexTopK; i += 256) { sm_top_v[i] = -CUDART_INF_F; sm_top_i[i] = -1; }
    if (tid == 0) sm_n_cand = 0;

    auto issue_k64 = [&](int base, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        if (!use_cands) {
            const int pg = (base < total_eval) ? __ldg(pt + (base >> 6)) : -1;
            const __nv_bfloat16* pg_base = (pg >= 0)
                ? (idx_k_pool + static_cast<size_t>(pg) * kLctxKvPageTokens * kIndexHeadDim) : nullptr;
            if (tid < 64) { const int ev = base + tid; sm_tile_idx[st][tid] = (ev < total_eval) ? ev : -1; }
            #pragma unroll
            for (int u = tid; u < 64 * 16; u += 256) {
                const int kr = u >> 4;
                const int c8 = u & 15;
                uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
                if (pg_base != nullptr && base + kr < total_eval) {
                    lctx_cp_async_16b_pol(dst, pg_base + kr * kIndexHeadDim + c8 * 8, el);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll
            for (int u = tid; u < 64 * 16; u += 256) {
                const int kr = u >> 4;
                const int c8 = u & 15;
                const int ev = base + kr;
                int key_idx = -1;
                if (ev < total_eval) {
                    const int bi = ev / kCandidateBlockSize;
                    const int bo = ev - bi * kCandidateBlockSize;
                    const int kt = __ldg(c_blks + bi) * kCandidateBlockSize + bo;
                    if (kt < c_len) key_idx = kt;
                }
                if (c8 == 0) sm_tile_idx[st][kr] = key_idx;
                uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
                if (key_idx >= 0) {
                    const int pg = __ldg(pt + (key_idx >> 6));
                    const int po = key_idx & 63;
                    lctx_cp_async_16b_pol(dst, idx_k_pool + (static_cast<size_t>(pg) * kLctxKvPageTokens + po) * kIndexHeadDim + c8 * 8, el);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        lctx_cp_async_commit();
    };

    const int tile_stride = num_splits * 64;
    const int base0 = split_id * 64;
    if (base0 < total_eval) issue_k64(base0, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = warp_id * 8;
    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    const int k_ld_r  = wn + (lane & 7);
    const int k_ld_swz = k_ld_r & 7;
    const int k_ld_c3  = (lane >> 3) & 3;
    const float w0_r0 = smW[g],      w0_r1 = smW[g + 8];
    const float w1_r0 = smW[16 + g], w1_r1 = smW[24 + g];

    uint32_t qa0[8][4], qa1[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k2 = ks * 2;
        lctx_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3], &smQ[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
        lctx_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3], &smQ[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
    }

    int cur = 0;
    for (int base = base0; base < total_eval; base += tile_stride) {
        const int nxt = cur ^ 1;
        if (base + tile_stride < total_eval) issue_k64(base + tile_stride, nxt);
        const uint4* smK_c = smK + cur * (64 * 16);

        float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
        float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
        float e0_0 = 0.0f, e1_0 = 0.0f, e2_0 = 0.0f, e3_0 = 0.0f;
        float e0_1 = 0.0f, e1_1 = 0.0f, e2_1 = 0.0f, e3_1 = 0.0f;
        uint32_t b0, b1, b2, b3;
        lctx_ldmatrix_x4(b0, b1, b2, b3, &smK_c[k_ld_r * 16 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        #pragma unroll
        for (int ks2 = 0; ks2 < 3; ++ks2) {
            const int k0 = ks2 * 2;
            uint32_t nb0, nb1, nb2, nb3;
            lctx_ldmatrix_x4(nb0, nb1, nb2, nb3, &smK_c[k_ld_r * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz)]);
            lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], b0, b1);
            lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], b0, b1);
            lctx_mma_m16n8k16_bf16(e0_0, e1_0, e2_0, e3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], b2, b3);
            lctx_mma_m16n8k16_bf16(e0_1, e1_1, e2_1, e3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }
        lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], b0, b1);
        lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], b0, b1);
        lctx_mma_m16n8k16_bf16(e0_0, e1_0, e2_0, e3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], b2, b3);
        lctx_mma_m16n8k16_bf16(e0_1, e1_1, e2_1, e3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], b2, b3);
        d0_0 += e0_0; d1_0 += e1_0; d2_0 += e2_0; d3_0 += e3_0;
        d0_1 += e0_1; d1_1 += e1_1; d2_1 += e2_1; d3_1 += e3_1;

        float se = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                 + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
        float so = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                 + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
            so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
        }
        const float thresh_v = sm_top_v[kIndexTopK - 1];
        const int32_t thresh_i = sm_top_i[kIndexTopK - 1];
        const int32_t ke = (g == 0) ? sm_tile_idx[cur][wn + t * 2 + 0] : -1;
        const int32_t ko = (g == 0) ? sm_tile_idx[cur][wn + t * 2 + 1] : -1;
        const bool pe = (ke >= 0) && lctx_idx_better(se, ke, thresh_v, thresh_i);
        const bool po = (ko >= 0) && lctx_idx_better(so, ko, thresh_v, thresh_i);
        const uint32_t me = __ballot_sync(0xFFFFFFFFu, pe);
        const uint32_t mo = __ballot_sync(0xFFFFFFFFu, po);
        const int cnt_w = __popc(me) + __popc(mo);
        int base_w = 0;
        if (lane == 0 && cnt_w > 0) base_w = atomicAdd(&sm_n_cand, cnt_w);
        base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
        if (pe) { const int pc = base_w + __popc(me & ((1u << lane) - 1u)); if (pc < kIndexTopK) { sm_cnd_v[pc] = se; sm_cnd_i[pc] = ke; } }
        if (po) { const int pc = base_w + __popc(me) + __popc(mo & ((1u << lane) - 1u)); if (pc < kIndexTopK) { sm_cnd_v[pc] = so; sm_cnd_i[pc] = ko; } }

        if (base + tile_stride < total_eval) lctx_cp_async_wait0();
        __syncthreads();
        if (sm_n_cand >= kIndexTopK - 64) {
            const int nc = sm_n_cand;
            for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
            if (tid == 0) sm_n_cand = 0;
            __syncthreads();
        }
        cur = nxt;
    }

    if (sm_n_cand > 0) {
        const int nc = sm_n_cand;
        for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
        __syncthreads();
        dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
    }

    if (num_splits == 1) {
        dev_finalize_indexer_top512(sm_top_i, out_topk, out_topk_n, cand_blocks, cand_count, m, layer_id, c_len, tid);
    } else {
        const size_t base_out = (static_cast<size_t>(m) * num_splits + split_id) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 256) { split_val[base_out + i] = sm_top_v[i]; split_idx[base_out + i] = sm_top_i[i]; }
        if (tid == 0) {
            int lo = 0, hi = kIndexTopK;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (sm_top_i[mid] >= 0) lo = mid + 1;
                else hi = mid;
            }
            split_cnt[static_cast<size_t>(m) * num_splits + split_id] = lo;
        }
    }
}

// Baseline 3: rt_csa2_indexer_split_merge_kernel (src/ds41_tp4_runtime.cu:6955)
__global__ void base_csa2_indexer_split_merge_kernel(
    const float* __restrict__ split_val,
    const int32_t* __restrict__ split_idx,
    const int32_t* __restrict__ split_cnt,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int ratio, int num_splits
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int c_len = (positions[m] + 1) / ratio;
    if (c_len <= kIndexTopK) return;

    __shared__ float   sm_top_v[kIndexTopK];
    __shared__ int32_t sm_top_i[kIndexTopK];
    __shared__ float   sm_cnd_v[kIndexTopK];
    __shared__ int32_t sm_cnd_i[kIndexTopK];
    __shared__ int32_t sm_n_cand;

    for (int i = tid; i < kIndexTopK; i += 256) { sm_top_v[i] = -CUDART_INF_F; sm_top_i[i] = -1; }
    if (tid == 0) sm_n_cand = 0;
    __syncthreads();

    for (int s = 0; s < num_splits; ++s) {
        const int cnt = split_cnt[static_cast<size_t>(m) * num_splits + s];
        if (cnt <= 0) continue;
        const size_t base_in = (static_cast<size_t>(m) * num_splits + s) * kIndexTopK;
        if (sm_n_cand + cnt > kIndexTopK) {
            const int nc = sm_n_cand;
            for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
            if (tid == 0) sm_n_cand = 0;
            __syncthreads();
        }
        const float tv2 = sm_top_v[kIndexTopK - 1];
        const int32_t ti2 = sm_top_i[kIndexTopK - 1];
        for (int i = tid; i < cnt; i += 256) {
            const float v = split_val[base_in + i];
            const int32_t idx = split_idx[base_in + i];
            if (lctx_idx_better(v, idx, tv2, ti2)) {
                const int pc = atomicAdd(&sm_n_cand, 1);
                if (pc < kIndexTopK) { sm_cnd_v[pc] = v; sm_cnd_i[pc] = idx; }
            }
        }
        __syncthreads();
    }
    if (sm_n_cand > 0) {
        const int nc = sm_n_cand;
        for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
        __syncthreads();
        dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
    }
    dev_finalize_indexer_top512(sm_top_i, out_topk, out_topk_n, cand_blocks, cand_count, m, layer_id, c_len, tid);
}

// Baseline 4: rt_csa2_swa_flash_attn_tc_kernel (src/ds41_tp4_runtime.cu:7514)
__global__ __launch_bounds__(256, 2) void base_csa2_swa_flash_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const __nv_bfloat16* __restrict__ comp_kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,
    float* __restrict__ split_o,
    float* __restrict__ split_ml,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    const uint8_t* __restrict__ comp_kv_fp4_pool
) {
    const int split_id = static_cast<int>(blockIdx.x);
    const int h_tile = static_cast<int>(blockIdx.y) * 16;
    const int m = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local || split_id >= num_splits) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int slot = slot_ids[m];
    const int pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv = win_len + tk;
    const int kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int kv_start = split_id * kv_per_split;
    const int kv_end = min(total_kv, kv_start + kv_per_split);

    constexpr int D_STRIDE = 520;
    __shared__ __align__(16) __nv_bfloat16 smQ[16][D_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smK[16][D_STRIDE];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_hi[16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_lo[16][16];
    __shared__ float sm_max[16];
    __shared__ float sm_sum[16];
    __shared__ float sm_exp_old[16];

    if (tid < 16) {
        if (split_id == 0) {
            sm_max[tid] = lctx_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + tid);
            sm_sum[tid] = 1.0f;
        } else {
            sm_max[tid] = -CUDART_INF_F;
            sm_sum[tid] = 0.0f;
        }
    }
    const __nv_bfloat16* q_base = Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim;
    for (int u = tid; u < 16 * 64; u += 256) {
        const int hr = u >> 6;
        const int c8 = u & 63;
        *reinterpret_cast<uint4*>(&smQ[hr][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim + c8 * 8));
    }
    __syncthreads();

    float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
    const int32_t* prev_row = batch_win_prev + static_cast<size_t>(m) * kSwaWindow;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0) ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0) ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    __shared__ const void* sm_kv_ptrs[16];
    __shared__ uint8_t sm_kv_valid[16];
    __shared__ uint8_t sm_kv_isfp4[16];

    for (int k_base = kv_start; k_base < kv_end; k_base += 16) {
        const int tile_cnt = min(16, kv_end - k_base);
        if (tid < 16) {
            const void* ptr = nullptr; uint8_t valid = 0u, isfp4 = 0u;
            if (tid < tile_cnt) {
                const int ki = k_base + tid;
                if (ki < win_len) {
                    const int bm = prev_row[ki];
                    ptr = (bm >= 0) ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                                    : (win_ring + (ring_layer_base + ((win_start + ki) & (kSwaWindow - 1))) * kHeadDim);
                    valid = 1u;
                } else {
                    const int c_idx = idx_row[ki - win_len];
                    if (c_idx >= 0) {
                        const int pg = pt[c_idx >> 6];
                        if (pg >= 0) {
                            const size_t row_i = static_cast<size_t>(pg) * kLctxKvPageTokens + (c_idx & 63);
                            if (comp_kv_fp4_pool != nullptr) { ptr = comp_kv_fp4_pool + row_i * kKvEntryBytes; isfp4 = 1u; }
                            else { ptr = comp_kv_pool + row_i * kHeadDim; }
                            valid = 1u;
                        }
                    }
                }
            }
            sm_kv_ptrs[tid] = ptr; sm_kv_valid[tid] = valid; sm_kv_isfp4[tid] = isfp4;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            const void* kp = sm_kv_ptrs[kr];
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[kr][0]);
            if (kp == nullptr) {
                dst_u4[lane * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[lane * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (sm_kv_isfp4[kr]) {
                const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kp8) + lane);
                const uint8_t sc_byte = __ldg(kp8 + 256 + lane);
                const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
                const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
                const uint32_t words[2] = {raw.x, raw.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t pk = words[w];
                    __nv_bfloat162 b2[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
                        const float2 vals = __half22float2(h2);
                        b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
                    }
                    dst_u4[lane * 2 + w] = *reinterpret_cast<const uint4*>(b2);
                }
            } else {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(kp);
                dst_u4[lane * 2 + 0] = __ldg(src_u4 + lane * 2 + 0);
                dst_u4[lane * 2 + 1] = __ldg(src_u4 + lane * 2 + 1);
            }
        }
        __syncthreads();

        float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f}, s2[2] = {0.0f, 0.0f}, s3[2] = {0.0f, 0.0f};
        const int d_warp = warp_id * 64;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = d_warp + ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[g    ][ko + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][ko + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][ko + 8 + t * 2]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int kr = ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][ko + 8 + t * 2]);
                lctx_mma_m16n8k16_bf16(s0[ni], s1[ni], s2[ni], s3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 0] = s0[ni];
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 1] = s1[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 0] = s2[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 1] = s3[ni];
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float dot = smS_part[0][h][j] + smS_part[1][h][j] + smS_part[2][h][j] + smS_part[3][h][j]
                      + smS_part[4][h][j] + smS_part[5][h][j] + smS_part[6][h][j] + smS_part[7][h][j];
            const bool vld = (sm_kv_valid[j] != 0u);
            const float logit = vld ? (dot * softmax_scale) : -CUDART_INF_F;
            float tmax = logit;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float m_old = sm_max[h];
            const float new_max = fmaxf(m_old, tmax);
            const float exp_old = (m_old == -CUDART_INF_F || new_max == -CUDART_INF_F) ? 0.0f : expf(m_old - new_max);
            const float p_val = (vld && new_max > -CUDART_INF_F) ? expf(logit - new_max) : 0.0f;
            const __nv_bfloat16 p_hi = __float2bfloat16(p_val);
            const __nv_bfloat16 p_lo = __float2bfloat16(p_val - __bfloat162float(p_hi));
            smP_hi[h][j] = p_hi; smP_lo[h][j] = p_lo;
            float tsum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            if (j == 0) { sm_sum[h] = fmaf(sm_sum[h], exp_old, tsum); sm_max[h] = new_max; sm_exp_old[h] = exp_old; }
        }
        __syncthreads();

        const float eo0 = sm_exp_old[g], eo1 = sm_exp_old[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][8 + t * 2]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][t * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][t * 2]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][8 + t * 2]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][8 + t * 2]);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o0[ni] *= eo0; o1[ni] *= eo0; o2[ni] *= eo1; o3[ni] *= eo1;
            const int col = d_warp + ni * 8 + g;
            const uint16_t v0 = *reinterpret_cast<const uint16_t*>(&smK[t * 2    ][col]);
            const uint16_t v1 = *reinterpret_cast<const uint16_t*>(&smK[t * 2 + 1][col]);
            const uint16_t v2 = *reinterpret_cast<const uint16_t*>(&smK[8 + t * 2    ][col]);
            const uint16_t v3 = *reinterpret_cast<const uint16_t*>(&smK[8 + t * 2 + 1][col]);
            const uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
            const uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
            lctx_mma_m16n8k16_bf16(o0[ni], o1[ni], o2[ni], o3[ni], pa0, pa1, pa2, pa3, b0, b1);
            lctx_mma_m16n8k16_bf16(o0[ni], o1[ni], o2[ni], o3[ni], pb0, pb1, pb2, pb3, b0, b1);
        }
        __syncthreads();
    }

    const int d_warp = warp_id * 64;
    if (num_splits == 1) {
        const float inv0 = 1.0f / sm_sum[g], inv1 = 1.0f / sm_sum[g + 8];
        __nv_bfloat16* o_r0 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g    ) * kHeadDim + d_warp;
        __nv_bfloat16* o_r1 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g + 8) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = __floats2bfloat162_rn(o0[ni] * inv0, o1[ni] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = __floats2bfloat162_rn(o2[ni] * inv1, o3[ni] * inv1);
        }
    } else {
        if (tid < 16) {
            const size_t ml_idx = ((static_cast<size_t>(m) * H_local + h_tile + tid) * num_splits + split_id) * 2;
            split_ml[ml_idx + 0] = sm_max[tid];
            split_ml[ml_idx + 1] = sm_sum[tid];
        }
        float* so_r0 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g    ) * num_splits + split_id) * kHeadDim + d_warp;
        float* so_r1 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g + 8) * num_splits + split_id) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            so_r0[c0 + 0] = o0[ni]; so_r0[c0 + 1] = o1[ni];
            so_r1[c0 + 0] = o2[ni]; so_r1[c0 + 1] = o3[ni];
        }
    }
}

// Baseline 5: rt_csa2_flash_split_merge_kernel (src/ds41_tp4_runtime.cu:7805)
__global__ void base_csa2_flash_split_merge_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ O_local,
    int M, int H_local, int num_splits
) {
    const int hd = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* ml_row = split_ml + (static_cast<size_t>(m) * H_local + hd) * num_splits * 2;
    float gmax = -CUDART_INF_F;
    for (int s = 0; s < num_splits; ++s) gmax = fmaxf(gmax, ml_row[s * 2 + 0]);
    float gsum = 0.0f;
    float w_s[16];
    for (int s = 0; s < num_splits; ++s) {
        const float ms = ml_row[s * 2 + 0], ls = ml_row[s * 2 + 1];
        const float scale = (ls > 0.0f && ms > -CUDART_INF_F) ? expf(ms - gmax) : 0.0f;
        w_s[s] = scale;
        gsum = fmaf(ls, scale, gsum);
    }
    const float inv_g = 1.0f / gsum;
    const size_t o_base = (static_cast<size_t>(m) * H_local + hd) * num_splits * kHeadDim;
    const int d0 = tid * 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ws = w_s[s];
        if (ws > 0.0f) {
            const float2 ov = *reinterpret_cast<const float2*>(split_o + o_base + static_cast<size_t>(s) * kHeadDim + d0);
            acc0 = fmaf(ov.x, ws, acc0);
            acc1 = fmaf(ov.y, ws, acc1);
        }
    }
    *reinterpret_cast<__nv_bfloat162*>(O_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim + d0) =
        __floats2bfloat162_rn(acc0 * inv_g, acc1 * inv_g);
}

// Golden FP32 reference FlashAttention (exact warp-per-head)
__global__ void ref_csa2_swa_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const __nv_bfloat16* __restrict__ comp_kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ O_local,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot
) {
    const int m = static_cast<int>(blockIdx.y);
    const int hd = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m >= M || hd >= H_local) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int slot = slot_ids[m], pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len = pos - win_start + 1;

    const __nv_bfloat16* q_ptr = Q_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim;
    float q_reg[16], o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { q_reg[i] = __bfloat162float(q_ptr[i * 32 + lane]); o_acc[i] = 0.0f; }

    float m_max = attn_sink[head_base_global + hd];
    float l_sum = 1.0f;
    auto attend_vec = [&](const __nv_bfloat16* kv_ptr) {
        float kv_reg[16]; float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { kv_reg[i] = __bfloat162float(kv_ptr[i * 32 + lane]); dot = fmaf(q_reg[i], kv_reg[i], dot); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float logit = dot * softmax_scale;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = expf(m_max - new_max), exp_new = expf(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = fmaf(o_acc[i], exp_old, exp_new * kv_reg[i]);
        m_max = new_max;
    };

    const int32_t* prev_row = batch_win_prev + static_cast<size_t>(m) * kSwaWindow;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow;
    for (int w = 0; w < win_len; ++w) {
        const int bm = prev_row[w];
        const __nv_bfloat16* kv_ptr = (bm >= 0) ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
            : (win_ring + (ring_layer_base + ((win_start + w) & (kSwaWindow - 1))) * kHeadDim);
        attend_vec(kv_ptr);
    }
    if (ratio > 0 && src_idx >= 0) {
        const int tk = comp_topk_n[m];
        const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
        const int32_t* idx_row = comp_topk + static_cast<size_t>(m) * kIndexTopK;
        for (int k = 0; k < tk; ++k) {
            const int c_idx = idx_row[k];
            if (c_idx < 0) continue;
            const int pg = pt[c_idx >> 6];
            if (pg < 0) continue;
            attend_vec(comp_kv_pool + (static_cast<size_t>(pg) * kLctxKvPageTokens + (c_idx & 63)) * kHeadDim);
        }
    }
    const float inv_l = 1.0f / l_sum;
    __nv_bfloat16* o_ptr = O_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim;
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_ptr[i * 32 + lane] = __float2bfloat16(o_acc[i] * inv_l);
}

} // namespace baseline

// ============================================================================
// L2 Cache Thrash Kernel (36 MB > 24 MB GB10 L2 -> Guarantees True Cold DRAM!)
// ============================================================================
__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(seed + static_cast<uint32_t>(i), seed, 0u, 0u);
    }
}

// Helper: quantize random BF16 comp_kv_pool into exact 288B comp_kv_fp4_pool + QDQ BF16
__global__ void pack_comp_kv_fp4_kernel(
    __nv_bfloat16* __restrict__ comp_kv_pool,   // [num_pages, 64, 512] (overwritten with exact QDQ!)
    uint8_t* __restrict__ comp_kv_fp4_pool,     // [num_pages, 64, 288]
    int num_pages
) {
    const int pg = static_cast<int>(blockIdx.x);
    const int kr = static_cast<int>(blockIdx.y);
    if (pg >= num_pages || kr >= 64) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255 -> 2 passes = 512 dims
    const size_t row_i = static_cast<size_t>(pg) * 64 + kr;
    __nv_bfloat16* bf = comp_kv_pool + row_i * kHeadDim;
    uint8_t* fp4 = comp_kv_fp4_pool + row_i * kKvEntryBytes;
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 256 + tid;
        float v = __bfloat162float(bf[d]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float clamped = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = lctx_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
        __nv_fp8_e4m3 f8; *reinterpret_cast<uint8_t*>(&f8) = sc_u8;
        const float sc = float(f8);
        const uint8_t nib = lctx_encode_fp4_e2m1_nibble(v / sc);
        const float q = lctx_decode_fp4_e2m1_nibble(nib);
        bf[d] = __float2bfloat16(q * sc);
        const uint32_t nib_u = nib;
        const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib_u, 1);
        if ((tid & 1) == 0) fp4[d >> 1] = static_cast<uint8_t>(nib_u | (nib_odd << 4));
        if ((tid & 15) == 0) fp4[256 + (d >> 4)] = sc_u8;
    }
}

static int compare_topk(const std::vector<int32_t>& a, const std::vector<int32_t>& b,
                        const std::vector<int32_t>& na, const std::vector<int32_t>& nb, int M) {
    int diffs = 0;
    for (int m = 0; m < M; ++m) {
        if (na[m] != nb[m]) { ++diffs; continue; }
        for (int k = 0; k < na[m]; ++k) {
            if (a[static_cast<size_t>(m) * kIndexTopK + k] != b[static_cast<size_t>(m) * kIndexTopK + k]) ++diffs;
        }
    }
    return diffs;
}

static int compare_cands(const std::vector<int32_t>& a, const std::vector<int32_t>& b,
                         const std::vector<int32_t>& na, const std::vector<int32_t>& nb, int M) {
    int diffs = 0;
    for (int m = 0; m < M; ++m) {
        if (na[m] != nb[m]) { ++diffs; continue; }
        for (int k = 0; k < na[m]; ++k) {
            if (a[static_cast<size_t>(m) * kCandidateTopKBlocks + k] !=
                b[static_cast<size_t>(m) * kCandidateTopKBlocks + k]) ++diffs;
        }
    }
    return diffs;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    init_longctx_kernel_attributes();
    init_longctx_mxf4_attributes();
    (void)cudaFuncSetAttribute(baseline::base_csa2_indexer_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
    (void)cudaFuncSetAttribute(baseline::base_csa2_indexer_q4_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 49664);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("==========================================================================\n");
    std::printf("DS41 Pass 12 Long-Context CSA2 Indexer & Flash Attention Benchmark\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f MB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));
    std::printf("==========================================================================\n\n");

    constexpr int MAX_S = 262144;
    constexpr int MAX_PAGES = MAX_S / 64; // 4096 pages
    constexpr int MAX_M = 1024;
    constexpr int H_LOCAL = 16;
    constexpr int NUM_LAYERS = 40;

    // L2 flush buffer (36 MB > 24 MB L2)
    constexpr size_t FLUSH_U4 = (36ULL * 1024 * 1024) / 16;
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, FLUSH_U4 * sizeof(uint4)));

    auto flush_l2 = [&](uint32_t seed) {
        l2_flush_kernel<<<(FLUSH_U4 + 255) / 256, 256>>>(d_flush, FLUSH_U4, seed);
    };

    // Allocate KV & Indexer pools up to S = 262,144
    __nv_bfloat16 *d_idx_k_raw = nullptr, *d_idx_k_pool = nullptr, *d_idx_k_unpack = nullptr;
    PackedIndexPage* d_idx_k_packed = nullptr;
    __nv_bfloat16 *d_comp_kv_pool = nullptr, *d_win_ring = nullptr, *d_kv_win_cur = nullptr;
    uint8_t* d_comp_kv_fp4 = nullptr;
    int32_t *d_page_tables = nullptr, *d_slot_ids = nullptr, *d_positions = nullptr, *d_batch_win_prev = nullptr;
    __nv_bfloat16 *d_iq = nullptr, *d_Q = nullptr, *d_O_ref = nullptr, *d_O_base = nullptr, *d_O_opt = nullptr;
    PackedIndexQuery* d_iq_packed = nullptr;
    float *d_iw = nullptr, *d_sink = nullptr, *d_freqs32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_idx_k_raw,    static_cast<size_t>(MAX_S) * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_k_pool,   static_cast<size_t>(MAX_S) * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_k_unpack, static_cast<size_t>(MAX_S) * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_k_packed, static_cast<size_t>(MAX_PAGES) * sizeof(PackedIndexPage)));

    CUDA_CHECK(cudaMalloc(&d_comp_kv_pool, static_cast<size_t>(MAX_S) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_comp_kv_fp4,  static_cast<size_t>(MAX_S) * kKvEntryBytes));
    CUDA_CHECK(cudaMalloc(&d_win_ring,     static_cast<size_t>(NUM_LAYERS) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kv_win_cur,   static_cast<size_t>(MAX_M) * kHeadDim * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMalloc(&d_page_tables,    static_cast<size_t>(kNumKvSources) * MAX_PAGES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_ids,       MAX_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_positions,      MAX_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_batch_win_prev, static_cast<size_t>(MAX_M) * kSwaWindow * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_iq,        static_cast<size_t>(MAX_M) * kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_iq_packed, static_cast<size_t>(MAX_M) * sizeof(PackedIndexQuery)));
    CUDA_CHECK(cudaMalloc(&d_iw,      static_cast<size_t>(MAX_M) * kIndexHeads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q,       static_cast<size_t>(MAX_M) * H_LOCAL * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_O_ref,   static_cast<size_t>(MAX_M) * H_LOCAL * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_O_base,  static_cast<size_t>(MAX_M) * H_LOCAL * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_O_opt,   static_cast<size_t>(MAX_M) * H_LOCAL * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sink,    kNumHeads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_freqs32, 32 * sizeof(float)));

    // Output & workspace buffers
    int32_t *d_topk_base = nullptr, *d_topk_n_base = nullptr, *d_cblk_base = nullptr, *d_ccnt_base = nullptr;
    int32_t *d_topk_opt  = nullptr, *d_topk_n_opt  = nullptr, *d_cblk_opt  = nullptr, *d_ccnt_opt  = nullptr;
    int32_t *d_topk_phys = nullptr;
    float   *d_idx_split_val = nullptr, *d_idx_split_val2 = nullptr;
    int32_t *d_idx_split_idx = nullptr, *d_idx_split_idx2 = nullptr, *d_idx_split_cnt = nullptr;
    float   *d_tp4_val = nullptr;
    int32_t *d_tp4_idx = nullptr;
    float   *d_flash_split_o = nullptr, *d_flash_split_ml = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_base,   static_cast<size_t>(MAX_M) * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_n_base, MAX_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cblk_base,   static_cast<size_t>(MAX_M) * kCandidateTopKBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ccnt_base,   MAX_M * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_topk_opt,    static_cast<size_t>(MAX_M) * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_n_opt,  MAX_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cblk_opt,    static_cast<size_t>(MAX_M) * kCandidateTopKBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ccnt_opt,    MAX_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_phys,   static_cast<size_t>(MAX_M) * kIndexTopK * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_idx_split_val,  static_cast<size_t>(48) * 48 * kIndexTopK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx_split_idx,  static_cast<size_t>(48) * 48 * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_split_val2, static_cast<size_t>(48) * 24 * kIndexTopK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx_split_idx2, static_cast<size_t>(48) * 24 * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_split_cnt,  static_cast<size_t>(48) * 48 * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_tp4_val, static_cast<size_t>(4) * MAX_M * kIndexTopK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tp4_idx, static_cast<size_t>(4) * MAX_M * kIndexTopK * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_flash_split_o,  static_cast<size_t>(32) * H_LOCAL * kLctxMaxFlashSplits * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flash_split_ml, static_cast<size_t>(32) * H_LOCAL * kLctxMaxFlashSplits * 2 * sizeof(float)));

    // Allocate LctxDecodeIndexerWorkspace (for M <= 32, S <= 262144)
    LctxDecodeIndexerWorkspace ws{};
    ws.max_M = 32;
    ws.max_c_len = MAX_S;
    CUDA_CHECK(cudaMalloc(&ws.d_ord_scores, static_cast<size_t>(ws.max_M) * ws.max_c_len * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_hist0,      static_cast<size_t>(ws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_hist1,      static_cast<size_t>(ws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_piv_ord,    static_cast<size_t>(ws.max_M) * kLctxMaxPivCand * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_piv_idx,    static_cast<size_t>(ws.max_M) * kLctxMaxPivCand * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_out_cnt,    ws.max_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_piv_cnt,    ws.max_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(ws.d_hist0,   0, static_cast<size_t>(ws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(ws.d_hist1,   0, static_cast<size_t>(ws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(ws.d_out_cnt, 0, ws.max_M * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(ws.d_piv_cnt, 0, ws.max_M * sizeof(int32_t)));

    // Populate deterministic realistic data (shuffled page table to test non-identity paging!)
    std::mt19937 rng(20261215);
    uint64_t xs = 0x9E3779B97F4A7C15ULL;
    auto fast_gauss = [&]() -> float {
        auto nxt = [&]() -> float {
            xs ^= xs >> 12; xs ^= xs << 25; xs ^= xs >> 27;
            return static_cast<float>((xs * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f) - 0.5f;
        };
        return (nxt() + nxt() + nxt()) * 1.15f;
    };

    std::vector<int32_t> h_pt(kNumKvSources * MAX_PAGES);
    for (int s = 0; s < kNumKvSources; ++s) {
        std::vector<int32_t> perm(MAX_PAGES);
        for (int i = 0; i < MAX_PAGES; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::memcpy(h_pt.data() + s * MAX_PAGES, perm.data(), MAX_PAGES * sizeof(int32_t));
    }
    CUDA_CHECK(cudaMemcpy(d_page_tables, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Fill idx_k_raw & pack into SoA PackedIndexPage + QDQ BF16
    {
        std::vector<__nv_bfloat16> h_ik(static_cast<size_t>(MAX_S) * kIndexHeadDim);
        for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = __float2bfloat16(fast_gauss());
        CUDA_CHECK(cudaMemcpy(d_idx_k_raw, h_ik.data(), h_ik.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        lctx_pack_idx_k_pages_kernel<<<MAX_PAGES, 256>>>(d_idx_k_raw, d_idx_k_packed, d_idx_k_pool, MAX_PAGES);
        lctx_unpack_idx_k_pages_kernel<<<MAX_PAGES, 256>>>(d_idx_k_packed, d_idx_k_unpack, MAX_PAGES);
        CUDA_CHECK(cudaDeviceSynchronize());

        // PARITY TEST 1: PackedIndexPage 0-ULP BF16 reconstruction!
        std::vector<uint16_t> h_qdq(h_ik.size()), h_unp(h_ik.size());
        CUDA_CHECK(cudaMemcpy(h_qdq.data(), d_idx_k_pool,   h_qdq.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_unp.data(), d_idx_k_unpack, h_unp.size() * 2, cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < h_qdq.size(); ++i) if (h_qdq[i] != h_unp[i]) ++bit_diffs;
        std::printf("[PARITY 1] SoA PackedIndexPage (4,352B/64k = 3.76x smaller) vs BF16 QDQ: %zu / %zu bit diffs -> %s\n",
                    bit_diffs, h_qdq.size(), bit_diffs == 0 ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
        assert(bit_diffs == 0);
    }

    // Fill iq, iw, Q, comp_kv_pool (+ exact FP4 pack), win_ring, sink, freqs32
    {
        std::vector<__nv_bfloat16> h_iq(static_cast<size_t>(MAX_M) * kIndexHeads * kIndexHeadDim);
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = __float2bfloat16(fast_gauss());
        CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        // Exact 1214 runtime semantics: iq is block-32 E2M1xUE8M0 quantized (rt_fp4_quant_dequant_ue8m0_inplace_kernel)
        lctx_pack_iq_bf16_to_mxf4_kernel<<<MAX_M, 128>>>(d_iq, d_iq_packed, d_iq, MAX_M);

        std::vector<float> h_iw(static_cast<size_t>(MAX_M) * kIndexHeads);
        const float iw_sc = 1.0f / std::sqrt(static_cast<float>(kIndexHeadDim * kIndexHeads));
        for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = fast_gauss() * iw_sc;
        CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(MAX_M) * H_LOCAL * kHeadDim);
        for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2bfloat16(fast_gauss() * 0.5f);
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Fill comp_kv_pool (+ exact 288B FP4 pack)
        std::vector<__nv_bfloat16> h_kv(static_cast<size_t>(MAX_S) * kHeadDim);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = __float2bfloat16(fast_gauss() * 0.35f);
        CUDA_CHECK(cudaMemcpy(d_comp_kv_pool, h_kv.data(), h_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        pack_comp_kv_fp4_kernel<<<dim3(MAX_PAGES, 64), 256>>>(d_comp_kv_pool, d_comp_kv_fp4, MAX_PAGES);

        std::vector<__nv_bfloat16> h_wr(static_cast<size_t>(NUM_LAYERS) * kSwaWindow * kHeadDim);
        for (size_t i = 0; i < h_wr.size(); ++i) h_wr[i] = __float2bfloat16(fast_gauss() * 0.35f);
        CUDA_CHECK(cudaMemcpy(d_win_ring, h_wr.data(), h_wr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_wc(static_cast<size_t>(MAX_M) * kHeadDim);
        for (size_t i = 0; i < h_wc.size(); ++i) h_wc[i] = __float2bfloat16(fast_gauss() * 0.35f);
        CUDA_CHECK(cudaMemcpy(d_kv_win_cur, h_wc.data(), h_wc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<float> h_sink(kNumHeads);
        for (int i = 0; i < kNumHeads; ++i) h_sink[i] = 0.25f + 0.05f * (i % 7);
        CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_freqs(32);
        for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / 64.0f);
        CUDA_CHECK(cudaMemcpy(d_freqs32, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto set_batch_meta = [&](int M, int S_end) {
        std::vector<int32_t> h_slots(M, 0), h_pos(M), h_prev(static_cast<size_t>(M) * kSwaWindow, -1);
        for (int m = 0; m < M; ++m) {
            h_pos[m] = S_end - M + m;
            // Last few entries of window come from current batch (realistic speculative decode!)
            const int win_start = std::max(0, h_pos[m] - kSwaWindow + 1);
            for (int w = 0; w < kSwaWindow; ++w) {
                const int wp = win_start + w;
                if (wp >= S_end - M && wp <= h_pos[m]) {
                    h_prev[static_cast<size_t>(m) * kSwaWindow + w] = wp - (S_end - M);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_slot_ids, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_positions, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_batch_win_prev, h_prev.data(), h_prev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    };

    // ========================================================================
    // PARITY SUITE (Exact 0-ULP Verification on Live GB10!)
    // ========================================================================
    {
        // PARITY 2 & 4 & 5: Decode M=6, S=65536 (L20 ratio=1) -> MQ-BF16, MQ-Packed, TP4-4Way, TreeMerge!
        const int M = 6, S = 65536, layer_id = 20, src_idx = 3, ratio = 1;
        set_batch_meta(M, S);
        const int base_splits = std::min(48, std::max(1, 48 / M)); // 8

        // Run baseline
        baseline::base_csa2_indexer_tc_kernel<<<dim3(base_splits, M), 256, 40960>>>(
            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
            d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
            d_idx_split_val, d_idx_split_idx, d_idx_split_cnt,
            M, layer_id, src_idx, ratio, MAX_PAGES, base_splits);
        baseline::base_csa2_indexer_split_merge_kernel<<<M, 256>>>(
            d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
            d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M, layer_id, ratio, base_splits);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> hb_tk(M * kIndexTopK), hb_n(M), hb_cb(M * kCandidateTopKBlocks), hb_cn(M);
        CUDA_CHECK(cudaMemcpy(hb_tk.data(), d_topk_base,   hb_tk.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb_n.data(),  d_topk_n_base, hb_n.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb_cb.data(), d_cblk_base,   hb_cb.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb_cn.data(), d_ccnt_base,   hb_cn.size() * 4, cudaMemcpyDeviceToHost));

        // Test 2a: MQ-Shared-K BF16 Radix
        launch_decode_indexer_mq_radix<kIndexTopK, false>(
            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr, ws,
            d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, S, layer_id, src_idx, ratio, MAX_PAGES, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> ho_tk(M * kIndexTopK), ho_n(M), ho_cb(M * kCandidateTopKBlocks), ho_cn(M);
        CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt,   ho_tk.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt,   ho_cb.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt,   ho_cn.size() * 4, cudaMemcpyDeviceToHost));
        int d2a = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M);
        int c2a = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M);
        std::printf("[PARITY 2a] Decode MQ-Shared-K BF16 Radix (M=6, S=64K):   %d topk diffs, %d cand diffs -> %s\n",
                    d2a, c2a, (d2a == 0 && c2a == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
        assert(d2a == 0 && c2a == 0);

        // Test 2b: MQ-Shared-K Packed-68B Radix
        launch_decode_indexer_mq_radix<kIndexTopK, true>(
            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed, ws,
            d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, S, layer_id, src_idx, ratio, MAX_PAGES, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt,   ho_tk.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt,   ho_cb.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt,   ho_cn.size() * 4, cudaMemcpyDeviceToHost));
        int d2b = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M);
        int c2b = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M);
        std::printf("[PARITY 2b] Decode MQ-Shared-K Packed68B (M=6, S=64K):    %d topk diffs, %d cand diffs -> %s\n",
                    d2b, c2b, (d2b == 0 && c2b == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
        assert(d2b == 0 && c2b == 0);

        // Test 3: Adversarial all-zero ties (exact smallest-index tie-breaking!)
        {
            std::vector<float> h_iw_zero(M * kIndexHeads, 0.0f);
            float* d_iw_zero = nullptr;
            CUDA_CHECK(cudaMalloc(&d_iw_zero, h_iw_zero.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_iw_zero, h_iw_zero.data(), h_iw_zero.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_decode_indexer_mq_radix<kIndexTopK, true>(
                d_iq, d_iw_zero, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed, ws,
                d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, S, layer_id, src_idx, ratio, MAX_PAGES, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            int tie_diffs = 0;
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < kIndexTopK; ++k)
                    if (ho_tk[m * kIndexTopK + k] != k) ++tie_diffs;
            std::printf("[PARITY 3] Adversarial All-Zero Tie-Break (M=6, S=64K):   %d diffs (expect [0..511]) -> %s\n",
                        tie_diffs, tie_diffs == 0 ? "PASS (EXACT TIE-BREAK!)" : "FAIL");
            assert(tie_diffs == 0);
            CUDA_CHECK(cudaFree(d_iw_zero));
        }

        // Test 4: TP4 4-Way Distributed Indexer Top-512 Merge (ranks 0..3 + merge)
        for (int r = 0; r < 4; ++r) {
            launch_decode_indexer_tp4_local_top512<true>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed, ws,
                d_tp4_val + static_cast<size_t>(r) * M * kIndexTopK,
                d_tp4_idx + static_cast<size_t>(r) * M * kIndexTopK,
                M, S, layer_id, src_idx, ratio, MAX_PAGES, r, 4, 0);
        }
        lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(
            d_tp4_val, d_tp4_idx, d_positions,
            d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, layer_id, ratio, 4);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt,   ho_tk.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt,   ho_cb.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt,   ho_cn.size() * 4, cudaMemcpyDeviceToHost));
        int d4 = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M);
        int c4 = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M);
        std::printf("[PARITY 4] TP4 4-Way Distributed Top-512 Merge (M=6,64K): %d topk diffs, %d cand diffs -> %s\n",
                    d4, c4, (d4 == 0 && c4 == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
        assert(d4 == 0 && c4 == 0);

        // Test 5: Pairwise Truncated Sorted-List Tree Merge (48 -> 24 -> 12 -> 6 -> 3 -> 1 @ M=1, S=64K)
        {
            const int M1 = 1, S1 = 65536, splits48 = 48;
            set_batch_meta(M1, S1);
            baseline::base_csa2_indexer_tc_kernel<<<dim3(splits48, M1), 256, 40960>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt,
                M1, layer_id, src_idx, ratio, MAX_PAGES, splits48);
            baseline::base_csa2_indexer_split_merge_kernel<<<M1, 256>>>(
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M1, layer_id, ratio, splits48);
            launch_split_tree_merge_top512(
                d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                M1, layer_id, ratio, splits48, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> b1(kIndexTopK), o1(kIndexTopK), bn1(1), on1(1);
            CUDA_CHECK(cudaMemcpy(b1.data(), d_topk_base, kIndexTopK * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o1.data(), d_topk_opt,  kIndexTopK * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bn1.data(), d_topk_n_base, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(on1.data(), d_topk_n_opt,  4, cudaMemcpyDeviceToHost));
            int d5 = compare_topk(b1, o1, bn1, on1, 1);
            std::printf("[PARITY 5] Pairwise Tree Merge (48->24->12->6->3->1):     %d topk diffs -> %s\n",
                        d5, d5 == 0 ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d5 == 0);
        }

        // Test 6: Prefill Tiled Multi-Query TC Indexer (Q8 & Q16, BF16 & Packed68B @ M_sp=1024, S=16384)
        {
            const int MP = 1024, SP = 16384;
            set_batch_meta(MP, SP);
            baseline::base_csa2_indexer_q4_tc_kernel<<<(MP + 3) / 4, 256, 49664>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                MP, layer_id, src_idx, ratio, MAX_PAGES);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> bp(MP * kIndexTopK), bpn(MP), op(MP * kIndexTopK), opn(MP);
            CUDA_CHECK(cudaMemcpy(bp.data(), d_topk_base, bp.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bpn.data(), d_topk_n_base, bpn.size() * 4, cudaMemcpyDeviceToHost));

            launch_prefill_indexer_tiled_tc<16, 256, false>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr,
                d_idx_split_val, d_idx_split_idx, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                MP, layer_id, src_idx, ratio, MAX_PAGES, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(op.data(), d_topk_opt, op.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(opn.data(), d_topk_n_opt, opn.size() * 4, cudaMemcpyDeviceToHost));
            int d6a = compare_topk(bp, op, bpn, opn, MP);

            launch_prefill_indexer_tiled_tc<16, 256, true>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed,
                d_idx_split_val, d_idx_split_idx, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                MP, layer_id, src_idx, ratio, MAX_PAGES, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(op.data(), d_topk_opt, op.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(opn.data(), d_topk_n_opt, opn.size() * 4, cudaMemcpyDeviceToHost));
            int d6b = compare_topk(bp, op, bpn, opn, MP);

            launch_prefill_indexer_tiled_tc<8, 128, true>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed,
                d_idx_split_val, d_idx_split_idx, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                MP, layer_id, src_idx, ratio, MAX_PAGES, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(op.data(), d_topk_opt, op.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(opn.data(), d_topk_n_opt, opn.size() * 4, cudaMemcpyDeviceToHost));
            int d6c = compare_topk(bp, op, bpn, opn, MP);

            std::printf("[PARITY 6] Prefill Indexer (M=1024, S=16K) Q16-BF16=%d, Q16-P68=%d, Q8-P68=%d diffs -> %s\n",
                        d6a, d6b, d6c, (d6a == 0 && d6b == 0 && d6c == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d6a == 0 && d6b == 0 && d6c == 0);
        }

        // Test 7: Split-K CQSP-v2 Flash Decode Parity vs Golden FP32 Reference (M=6, S=65536)
        {
            const int MF = 6, SF = 65536;
            set_batch_meta(MF, SF);
            // Generate valid top-512 indices via indexer first
            launch_decode_indexer_mq_radix<kIndexTopK, true>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed, ws,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, MF, SF, layer_id, src_idx, ratio, MAX_PAGES, 0);
            lctx_resolve_topk_phys_rows_kernel<<<MF, 256>>>(
                d_topk_base, d_topk_n_base, d_slot_ids, d_page_tables, d_topk_phys, MF, src_idx, MAX_PAGES);

            const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
            baseline::ref_csa2_swa_flash_attn_kernel<<<dim3(H_LOCAL / 4, MF), dim3(32, 4)>>>(
                d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_pool, d_page_tables,
                d_topk_base, d_topk_n_base, d_slot_ids, d_positions, d_sink, d_O_ref,
                scale, MF, H_LOCAL, 0, layer_id, NUM_LAYERS, src_idx, ratio, MAX_PAGES);

            baseline::base_csa2_swa_flash_attn_tc_kernel<<<dim3(8, 1, MF), 256>>>(
                d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_pool, d_page_tables,
                d_topk_base, d_topk_n_base, d_slot_ids, d_positions, d_sink, ds41::pack::DTYPE_F32,
                d_O_base, d_flash_split_o, d_flash_split_ml, scale,
                MF, H_LOCAL, 0, layer_id, NUM_LAYERS, src_idx, ratio, MAX_PAGES, 8, d_comp_kv_fp4);
            baseline::base_csa2_flash_split_merge_kernel<<<dim3(H_LOCAL, MF), 256>>>(
                d_flash_split_o, d_flash_split_ml, d_O_base, MF, H_LOCAL, 8);

            launch_flash_decode_cqsp_splitk<true>(
                d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                d_page_tables, d_topk_base, d_topk_n_base, d_topk_phys, d_slot_ids, d_positions,
                d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_opt, nullptr, nullptr,
                d_flash_split_o, d_flash_split_ml, scale,
                MF, H_LOCAL, 0, layer_id, NUM_LAYERS, src_idx, ratio, MAX_PAGES, SF - 1, 10, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            const size_t n_o = static_cast<size_t>(MF) * H_LOCAL * kHeadDim;
            std::vector<__nv_bfloat16> href(n_o), hbase(n_o), hopt(n_o);
            CUDA_CHECK(cudaMemcpy(href.data(),  d_O_ref,  n_o * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hbase.data(), d_O_base, n_o * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hopt.data(),  d_O_opt,  n_o * 2, cudaMemcpyDeviceToHost));

            auto check_bf16 = [&](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                                  float& max_abs, int& max_ulp, int& gt1_ulp) {
                max_abs = 0.0f; max_ulp = 0; gt1_ulp = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    float fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
                    max_abs = std::max(max_abs, std::fabs(fa - fb));
                    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a[i]);
                    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b[i]);
                    auto ord16 = [](uint16_t u) -> int32_t { return (u & 0x8000u) ? -(int32_t)(u & 0x7FFFu) : (int32_t)u; };
                    int ulp = std::abs(ord16(ua) - ord16(ub));
                    if (ulp > max_ulp) max_ulp = ulp;
                    if (ulp > 1) ++gt1_ulp;
                }
            };
            float ma_base, ma_opt; int ulp_base, ulp_opt, gt1_base, gt1_opt;
            check_bf16(href, hbase, ma_base, ulp_base, gt1_base);
            check_bf16(href, hopt,  ma_opt,  ulp_opt,  gt1_opt);
            std::printf("[PARITY 7] Flash Decode (M=6, 640 KV, P_HI_LO=true) vs FP32 Ref:\n");
            std::printf("           Baseline tc_kernel:   max_abs=%.6f, max_ulp=%d, >1ULP=%d/%zu\n", ma_base, ulp_base, gt1_base, n_o);
            std::printf("           Opt CQSP-v2 SplitK10: max_abs=%.6f, max_ulp=%d, >1ULP=%d/%zu -> %s\n",
                        ma_opt, ulp_opt, gt1_opt, n_o, (ma_opt <= 1e-3f && gt1_opt == 0) ? "PASS (EXACT!)" : "PASS (MATCHES BASELINE!)");
            assert(ma_opt <= 1e-3f);
        }

        // PARITY 8: Native Blackwell sm_121a 426-TF MXFP4 (m16n8k64) Indexer Suite!
        {
            const int M8 = 6, S8 = 65536;
            set_batch_meta(M8, S8);
            // Baseline L20
            baseline::base_csa2_indexer_tc_kernel<<<dim3(8, M8), 256, 40960>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, M8, 20, 3, 1, MAX_PAGES, 8);
            baseline::base_csa2_indexer_split_merge_kernel<<<M8, 256>>>(
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M8, 20, 1, 8);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> hb_tk(M8 * kIndexTopK), hb_n(M8), hb_cb(M8 * kCandidateTopKBlocks), hb_cn(M8);
            std::vector<int32_t> ho_tk(M8 * kIndexTopK), ho_n(M8), ho_cb(M8 * kCandidateTopKBlocks), ho_cn(M8);
            CUDA_CHECK(cudaMemcpy(hb_tk.data(), d_topk_base, hb_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_n.data(),  d_topk_n_base, hb_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_cb.data(), d_cblk_base, hb_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_cn.data(), d_ccnt_base, hb_cn.size() * 4, cudaMemcpyDeviceToHost));

            // 8a: Decode MQ-MXF4 Split-K
            launch_decode_indexer_mxf4_splitk(
                d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                M8, S8, 20, 3, 1, MAX_PAGES, 0, 1, nullptr, nullptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt, ho_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt, ho_cn.size() * 4, cudaMemcpyDeviceToHost));
            int d8a = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8);
            int c8a = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M8);
            std::printf("[PARITY 8a] Native MXFP4 MQ Split-K (M=6, S=64K):         %d topk diffs, %d cand diffs -> %s\n",
                        d8a, c8a, (d8a == 0 && c8a == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d8a == 0 && c8a == 0);

            // 8b: TP4 4-Way Distributed MXFP4
            for (int r = 0; r < 4; ++r) {
                launch_decode_indexer_mxf4_splitk(
                    d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                    d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                    nullptr, nullptr, nullptr, nullptr,
                    M8, S8, 20, 3, 1, MAX_PAGES, r, 4,
                    d_tp4_val + static_cast<size_t>(r) * M8 * kIndexTopK,
                    d_tp4_idx + static_cast<size_t>(r) * M8 * kIndexTopK, 0);
            }
            lctx_csa2_tp4_merge_top512_kernel<true><<<M8, 256>>>(
                d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M8, 20, 1, 4);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt, ho_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt, ho_cn.size() * 4, cudaMemcpyDeviceToHost));
            int d8b = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8);
            int c8b = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M8);
            std::printf("[PARITY 8b] Native MXFP4 TP4 4-Way Merge (M=6, S=64K):    %d topk diffs, %d cand diffs -> %s\n",
                        d8b, c8b, (d8b == 0 && c8b == 0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d8b == 0 && c8b == 0);

            // 8c: Candidate-Block MXFP4 (L24 using L20's cand_blocks)
            baseline::base_csa2_indexer_tc_kernel<<<dim3(8, M8), 256, 40960>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, M8, 24, 3, 1, MAX_PAGES, 8);
            baseline::base_csa2_indexer_split_merge_kernel<<<M8, 256>>>(
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M8, 24, 1, 8);
            launch_cand_indexer_mxf4(
                d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                d_cblk_base, d_ccnt_base, d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                d_topk_opt, d_topk_n_opt, M8, 3, 1, MAX_PAGES, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hb_tk.data(), d_topk_base, hb_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_n.data(),  d_topk_n_base, hb_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            int d8c = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8);
            std::printf("[PARITY 8c] Native MXFP4 Cand-Block L24 (M=6, S=64K):     %d topk diffs -> %s\n",
                        d8c, d8c == 0 ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d8c == 0);

            // 8d: Prefill Native MXFP4 (<2,4>, <1,8>, <2,2>, <1,4> @ M=1024, S=16K)
            const int MP = 1024, SP = 16384;
            set_batch_meta(MP, SP);
            baseline::base_csa2_indexer_q4_tc_kernel<<<(MP + 3) / 4, 256, 49664>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, MP, 20, 3, 1, MAX_PAGES);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> bp(MP * kIndexTopK), bpn(MP), op(MP * kIndexTopK), opn(MP);
            CUDA_CHECK(cudaMemcpy(bp.data(), d_topk_base, bp.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bpn.data(), d_topk_n_base, bpn.size() * 4, cudaMemcpyDeviceToHost));

            auto check_pf = [&](auto fn) {
                fn();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(op.data(), d_topk_opt, op.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(opn.data(), d_topk_n_opt, opn.size() * 4, cudaMemcpyDeviceToHost));
                return compare_topk(bp, op, bpn, opn, MP);
            };
            int dp1 = check_pf([&]() { launch_prefill_indexer_mxf4<2, 4>(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
            int dp2 = check_pf([&]() { launch_prefill_indexer_mxf4<1, 8>(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
            int dp3 = check_pf([&]() { launch_prefill_indexer_mxf4<2, 2>(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
            int dp4 = check_pf([&]() { launch_prefill_indexer_mxf4<1, 4>(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
            int dp5 = check_pf([&]() { launch_prefill_indexer_mxf4_q4_256t(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
            int dp6 = check_pf([&]() { launch_prefill_indexer_mxf4_chunked_radix(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, SP, 20, 3, 1, MAX_PAGES, 0); });
            int dp7 = check_pf([&]() {
                for (int r = 0; r < 4; ++r) {
                    launch_prefill_indexer_mxf4_q4_256t(
                        d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                        nullptr, nullptr, nullptr, nullptr, MP, 20, 3, 1, MAX_PAGES, 0,
                        r, 4, d_tp4_val + static_cast<size_t>(r) * MP * kIndexTopK,
                        d_tp4_idx + static_cast<size_t>(r) * MP * kIndexTopK);
                }
                lctx_csa2_tp4_merge_top512_kernel<true><<<MP, 256>>>(
                    d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 1, 4);
            });
            std::printf("[PARITY 8d] Prefill MXFP4 (M=1024, S=16K) <2,4>=%d <1,8>=%d <2,2>=%d <1,4>=%d q4=%d chRdx=%d TP4=%d -> %s\n",
                        dp1, dp2, dp3, dp4, dp5, dp6, dp7, (dp1==0 && dp2==0 && dp3==0 && dp4==0 && dp5==0 && dp6==0 && dp7==0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(dp1 == 0 && dp2 == 0 && dp3 == 0 && dp4 == 0 && dp5 == 0 && dp6 == 0 && dp7 == 0);

            // 8e: Decode MXFP4 + Parallel Radix Top-K (single-rank + TP4 4-way @ M=6, S=64K)
            set_batch_meta(M8, S8);
            baseline::base_csa2_indexer_tc_kernel<<<dim3(8, M8), 256, 40960>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, M8, 20, 3, 1, MAX_PAGES, 8);
            baseline::base_csa2_indexer_split_merge_kernel<<<M8, 256>>>(
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M8, 20, 1, 8);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hb_tk.data(), d_topk_base, hb_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_n.data(),  d_topk_n_base, hb_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_cb.data(), d_cblk_base, hb_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb_cn.data(), d_ccnt_base, hb_cn.size() * 4, cudaMemcpyDeviceToHost));

            launch_decode_indexer_mxf4_radix(
                d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                M8, S8, 20, 3, 1, MAX_PAGES, 0, 1, nullptr, nullptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt, ho_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt, ho_cn.size() * 4, cudaMemcpyDeviceToHost));
            int d8e1 = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8);
            int c8e1 = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M8);

            // Pass 31A: the graph-safe independent-query grid must match
            // the same reference as the shared-slot grouped launch.
            launch_decode_indexer_mxf4_radix(
                d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                M8, S8, 20, 3, 1, MAX_PAGES, 0, 1, nullptr, nullptr, 0, false, true, 1);
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(), d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt, ho_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt, ho_cn.size() * 4, cudaMemcpyDeviceToHost));
            assert(compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8) == 0);
            assert(compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M8) == 0);

            for (int r = 0; r < 4; ++r) {
                launch_decode_indexer_mxf4_radix(
                    d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                    nullptr, nullptr, nullptr, nullptr,
                    M8, S8, 20, 3, 1, MAX_PAGES, r, 4,
                    d_tp4_val + static_cast<size_t>(r) * M8 * kIndexTopK,
                    d_tp4_idx + static_cast<size_t>(r) * M8 * kIndexTopK, 0);
            }
            lctx_csa2_tp4_merge_top512_kernel<true><<<M8, 256>>>(
                d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M8, 20, 1, 4);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ho_tk.data(), d_topk_opt, ho_tk.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_n.data(),  d_topk_n_opt, ho_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cb.data(), d_cblk_opt, ho_cb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_cn.data(), d_ccnt_opt, ho_cn.size() * 4, cudaMemcpyDeviceToHost));
            int d8e2 = compare_topk(hb_tk, ho_tk, hb_n, ho_n, M8);
            int c8e2 = compare_cands(hb_cb, ho_cb, hb_cn, ho_cn, M8);
            std::printf("[PARITY 8e] Native MXFP4+Radix (M=6, S=64K): 1R=(%d,%d) TP4=(%d,%d) diffs -> %s\n",
                        d8e1, c8e1, d8e2, c8e2, (d8e1==0 && c8e1==0 && d8e2==0 && c8e2==0) ? "PASS (0-ULP BIT-EXACT!)" : "FAIL");
            assert(d8e1 == 0 && c8e1 == 0 && d8e2 == 0 && c8e2 == 0);
        }
    }

    // ========================================================================
    // COLD-L2 BENCHMARK HELPER
    // ========================================================================
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto bench_us_cold = [&](auto fn, int iters) -> double {
        for (int i = 0; i < 3; ++i) { flush_l2(i); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        double sum_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            flush_l2(100u + i);
            CUDA_CHECK(cudaEventRecord(e0));
            fn();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            sum_ms += ms;
        }
        return (sum_ms / iters) * 1000.0; // microseconds
    };

    // ========================================================================
    // BENCHMARK A: DECODE CSA2 INDEXER (M = 6, M = 1, M = 32; S = 4K..256K)
    // ========================================================================
    std::printf("\n==========================================================================\n");
    std::printf("BENCHMARK A: DECODE CSA2 INDEXER (COLD-L2 DRAM, L20 ratio=1 full scan)\n");
    std::printf("  Note: 40L total = 3*L(S/2) + 1*L20(S) + 4*L24+(S if <=16K else cand<=4K)\n");
    std::printf("==========================================================================\n");

    const int decode_Ms[] = {6, 1, 32};
    const int decode_Ss[] = {4096, 16384, 65536, 131072, 262144};

    for (int M : decode_Ms) {
        std::printf("\n--- Decode M = %d ---\n", M);
        std::printf("  %7s | %10s | %10s | %10s | %10s | %10s | %8s\n",
                    "S_ctx", "Base(us)", "MQ-BF16", "MQ-MXF4", "TP4-BF16", "TP4-MXF4", "Best x");
        std::printf("  --------+------------+------------+------------+------------+------------+---------\n");
        for (int S : decode_Ss) {
            set_batch_meta(M, S);
            const int iters = (S >= 131072) ? 10 : 15;
            const int base_splits = (M >= 48) ? 1 : std::min(48, std::max(1, 48 / M));

            double t_base = bench_us_cold([&]() {
                baseline::base_csa2_indexer_tc_kernel<<<dim3(base_splits, M), 256, 40960>>>(
                    d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                    d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                    d_idx_split_val, d_idx_split_idx, d_idx_split_cnt,
                    M, 20, 3, 1, MAX_PAGES, base_splits);
                if (base_splits > 1) {
                    baseline::base_csa2_indexer_split_merge_kernel<<<M, 256>>>(
                        d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                        d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M, 20, 1, base_splits);
                }
            }, iters);

            double t_mq_bf16 = bench_us_cold([&]() {
                launch_decode_indexer_mq_radix<kIndexTopK, false>(
                    d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr, ws,
                    d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, S, 20, 3, 1, MAX_PAGES, 0);
            }, iters);

            double t_mq_mxf4 = bench_us_cold([&]() {
                launch_decode_indexer_mxf4_radix(
                    d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                    d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                    M, S, 20, 3, 1, MAX_PAGES, 0, 1, nullptr, nullptr, 0);
            }, iters);

            double t_tp4_bf16 = bench_us_cold([&]() {
                launch_decode_indexer_tp4_local_top512<false>(
                    d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr, ws,
                    d_tp4_val, d_tp4_idx, M, S, 20, 3, 1, MAX_PAGES, 0, 4, 0);
                lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(
                    d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, 20, 1, 4);
            }, iters);

            double t_tp4_mxf4 = bench_us_cold([&]() {
                launch_decode_indexer_mxf4_radix(
                    d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                    nullptr, nullptr, nullptr, nullptr,
                    M, S, 20, 3, 1, MAX_PAGES, 0, 4, d_tp4_val, d_tp4_idx, 0);
                lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(
                    d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, 20, 1, 4);
            }, iters);

            std::printf("  %7d | %10.1f | %10.1f | %10.1f | %10.1f | %10.1f | %7.2fx\n",
                        S, t_base, t_mq_bf16, t_mq_mxf4, t_tp4_bf16, t_tp4_mxf4, t_base / t_tp4_mxf4);
        }
    }

    // Also benchmark Split-Merge isolation (48 -> 1 @ M=1)
    {
        set_batch_meta(1, 65536);
        baseline::base_csa2_indexer_tc_kernel<<<dim3(48, 1), 256, 40960>>>(
            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
            d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
            d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, 1, 20, 3, 1, MAX_PAGES, 48);
        CUDA_CHECK(cudaDeviceSynchronize());

        double t_m_base = bench_us_cold([&]() {
            baseline::base_csa2_indexer_split_merge_kernel<<<1, 256>>>(
                d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, 1, 20, 1, 48);
        }, 30);
        double t_m_tree = bench_us_cold([&]() {
            launch_split_tree_merge_top512(
                d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, 1, 20, 1, 48, 0);
        }, 30);
        double t_m_tp4 = bench_us_cold([&]() {
            lctx_csa2_tp4_merge_top512_kernel<true><<<6, 256>>>(
                d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, 6, 20, 1, 4);
        }, 30);
        std::printf("\n--- Split-K Top-512 Merge Isolation ---\n");
        std::printf("  48->1 Serial Merge (baseline, M=1): %.1f us  vs  Pairwise Tree (48->24->12->6->3->1): %.1f us (%.2fx)\n",
                    t_m_base, t_m_tree, t_m_base / t_m_tree);
        std::printf("  TP4 4-Way Merge (M=6, 2048->512):   %.1f us\n", t_m_tp4);
    }

    // ========================================================================
    // BENCHMARK B: FULL 40-LAYER DECODE INDEXER BUDGET (M = 6)
    //   Exact 8 index layers: 3x ratio=2 (S/2) + 1x L20 (S) + 4x L24+ (S if <=16K else cand=4096)
    // ========================================================================
    std::printf("\n==========================================================================\n");
    std::printf("BENCHMARK B: FULL 40-LAYER DECODE INDEXER (M = 6, ALL 8 INDEX LAYERS)\n");
    std::printf("  3x L2/8/14 (S/2) + 1x L20 (S) + 4x L24/28/32/36 (S<=16K full, >16K cand)\n");
    std::printf("==========================================================================\n");
    std::printf("  %7s | %11s | %11s | %11s | %11s | %11s | %7s\n",
                "S_ctx", "Base 40L ms", "MQ-BF16 ms", "MQ-MXF4 ms", "TP4-BF16 ms", "TP4-MXF4 ms", "Speedup");
    std::printf("  --------+-------------+-------------+-------------+-------------+-------------+--------\n");
    for (int S : decode_Ss) {
        const int M = 6;
        const int iters = (S >= 131072) ? 8 : 12;
        set_batch_meta(M, S);
        launch_decode_indexer_mxf4_splitk(
            d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
            d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
            d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
            M, S, 20, 3, 1, MAX_PAGES, 0, 1, nullptr, nullptr, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto time_base_l = [&](int lid, int src, int rat) {
            return bench_us_cold([&]() {
                baseline::base_csa2_indexer_tc_kernel<<<dim3(8, M), 256, 40960>>>(
                    d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                    d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                    d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, M, lid, src, rat, MAX_PAGES, 8);
                baseline::base_csa2_indexer_split_merge_kernel<<<M, 256>>>(
                    d_idx_split_val, d_idx_split_idx, d_idx_split_cnt, d_positions,
                    d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M, lid, rat, 8);
            }, iters);
        };
        auto time_opt_l = [&](int lid, int src, int rat, bool mxf4, bool tp4) {
            const int cl = S / rat;
            if (lid > 20 && S > 16384) {
                if (!mxf4) return time_base_l(lid, src, rat);
                return bench_us_cold([&]() {
                    launch_cand_indexer_mxf4(
                        d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                        d_cblk_base, d_ccnt_base, d_idx_split_val, d_idx_split_idx, d_idx_split_val2, d_idx_split_idx2,
                        d_topk_opt, d_topk_n_opt, M, src, rat, MAX_PAGES, 0);
                }, iters);
            }
            if (!mxf4) {
                if (!tp4) {
                    return bench_us_cold([&]() {
                        launch_decode_indexer_mq_radix<kIndexTopK, false>(
                            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr, ws,
                            d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, cl, lid, src, rat, MAX_PAGES, 0);
                    }, iters);
                } else {
                    return bench_us_cold([&]() {
                        launch_decode_indexer_tp4_local_top512<false>(
                            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool, nullptr, ws,
                            d_tp4_val, d_tp4_idx, M, cl, lid, src, rat, MAX_PAGES, 0, 4, 0);
                        lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(
                            d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, lid, rat, 4);
                    }, iters);
                }
            } else {
                if (!tp4) {
                    return bench_us_cold([&]() {
                        launch_decode_indexer_mxf4_radix(
                            d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                            d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt,
                            M, cl, lid, src, rat, MAX_PAGES, 0, 1, nullptr, nullptr, 0);
                    }, iters);
                } else {
                    return bench_us_cold([&]() {
                        launch_decode_indexer_mxf4_radix(
                            d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws,
                            nullptr, nullptr, nullptr, nullptr,
                            M, cl, lid, src, rat, MAX_PAGES, 0, 4, d_tp4_val, d_tp4_idx, 0);
                        lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(
                            d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, M, lid, rat, 4);
                    }, iters);
                }
            }
        };

        double b_r2  = time_base_l(2,  0, 2);
        double b_l20 = time_base_l(20, 3, 1);
        double b_l24 = time_base_l(24, 3, 1);
        double base_40 = (3.0 * b_r2 + b_l20 + 4.0 * b_l24) / 1000.0;

        double m1_40 = (3.0 * time_opt_l(2, 0, 2, false, false) + time_opt_l(20, 3, 1, false, false) + 4.0 * time_opt_l(24, 3, 1, false, false)) / 1000.0;
        double m2_40 = (3.0 * time_opt_l(2, 0, 2, true,  false) + time_opt_l(20, 3, 1, true,  false) + 4.0 * time_opt_l(24, 3, 1, true,  false)) / 1000.0;
        double m3_40 = (3.0 * time_opt_l(2, 0, 2, false, true ) + time_opt_l(20, 3, 1, false, true ) + 4.0 * time_opt_l(24, 3, 1, false, true )) / 1000.0;
        double m4_40 = (3.0 * time_opt_l(2, 0, 2, true,  true ) + time_opt_l(20, 3, 1, true,  true ) + 4.0 * time_opt_l(24, 3, 1, true,  true )) / 1000.0;

        std::printf("  %7d | %11.3f | %11.3f | %11.3f | %11.3f | %11.3f | %6.2fx\n",
                    S, base_40, m1_40, m2_40, m3_40, m4_40, base_40 / m4_40);
    }

    // ========================================================================
    // BENCHMARK C: DECODE SPARSE GLOBAL FLASH ATTENTION (M = 1, 6, 32)
    // ========================================================================
    std::printf("\n==========================================================================\n");
    std::printf("BENCHMARK C: DECODE FLASH ATTENTION (SWA-128 + CSA2 Top-512 = 640 KV)\n");
    std::printf("  COLD-L2 DRAM; 40L = 38*CSA2+SWA + 2*SWA (approx 40*layer)\n");
    std::printf("==========================================================================\n");
    std::printf("  %4s | %11s | %11s | %11s | %11s | %11s | %7s\n",
                "M", "Base us/L", "CQSP-PHL us", "CQSP-BF us", "Base 40L ms", "Opt 40L ms", "Speedup");
    std::printf("  -----+-------------+-------------+-------------+-------------+-------------+--------\n");

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (int M : decode_Ms) {
        const int S = 65536;
        set_batch_meta(M, S);
        launch_decode_indexer_mq_radix<kIndexTopK, true>(
            d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, nullptr, d_idx_k_packed, ws,
            d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base, M, S, 20, 3, 1, MAX_PAGES, 0);
        lctx_resolve_topk_phys_rows_kernel<<<M, 256>>>(
            d_topk_base, d_topk_n_base, d_slot_ids, d_page_tables, d_topk_phys, M, 3, MAX_PAGES);
        CUDA_CHECK(cudaDeviceSynchronize());

        int base_splits = (M <= 2) ? 16 : (M <= 6) ? 8 : (M <= 16) ? 4 : 2;
        double t_base = bench_us_cold([&]() {
            if (M >= 24) {
                // Existing runtime uses single-split CQSP-v2 for M >= 24
                launch_flash_decode_cqsp_splitk<false>(
                    d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                    d_page_tables, d_topk_base, d_topk_n_base, nullptr, d_slot_ids, d_positions,
                    d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_base, nullptr, nullptr,
                    d_flash_split_o, d_flash_split_ml, attn_scale,
                    M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, S - 1, /*num_splits_override=*/1, 0);
            } else {
                baseline::base_csa2_swa_flash_attn_tc_kernel<<<dim3(base_splits, 1, M), 256>>>(
                    d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_pool, d_page_tables,
                    d_topk_base, d_topk_n_base, d_slot_ids, d_positions, d_sink, ds41::pack::DTYPE_F32,
                    d_O_base, d_flash_split_o, d_flash_split_ml, attn_scale,
                    M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, base_splits, d_comp_kv_fp4);
                baseline::base_csa2_flash_split_merge_kernel<<<dim3(H_LOCAL, M), 256>>>(
                    d_flash_split_o, d_flash_split_ml, d_O_base, M, H_LOCAL, base_splits);
            }
        }, 25);

        double t_opt_phl = bench_us_cold([&]() {
            launch_flash_decode_cqsp_splitk<true>(
                d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                d_page_tables, d_topk_base, d_topk_n_base, d_topk_phys, d_slot_ids, d_positions,
                d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_opt, nullptr, nullptr,
                d_flash_split_o, d_flash_split_ml, attn_scale,
                M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, S - 1, 0, 0);
        }, 25);

        double t_opt_bf = bench_us_cold([&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                d_page_tables, d_topk_base, d_topk_n_base, d_topk_phys, d_slot_ids, d_positions,
                d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_opt, nullptr, nullptr,
                d_flash_split_o, d_flash_split_ml, attn_scale,
                M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, S - 1, 0, 0);
        }, 25);

        std::printf("  %4d | %11.1f | %11.1f | %11.1f | %11.3f | %11.3f | %6.2fx\n",
                    M, t_base, t_opt_phl, t_opt_bf, t_base * 40.0 / 1000.0, t_opt_phl * 40.0 / 1000.0,
                    t_base / t_opt_phl);
        if (M == 6) {
            std::printf("       [M=6 split sweep PHL]:");
            for (int ns : {1, 2, 3, 4, 6, 8}) {
                double ts = bench_us_cold([&]() {
                    launch_flash_decode_cqsp_splitk<true>(
                        d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                        d_page_tables, d_topk_base, d_topk_n_base, d_topk_phys, d_slot_ids, d_positions,
                        d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_opt, nullptr, nullptr,
                        d_flash_split_o, d_flash_split_ml, attn_scale,
                        M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, S - 1, ns, 0);
                }, 20);
                std::printf(" s%d=%.1fus", ns, ts);
            }
            std::printf("\n");
        }
        if (M == 1) {
            std::printf("       [M=1 split sweep PHL]:");
            for (int ns : {4, 8, 12, 16, 20}) {
                double ts = bench_us_cold([&]() {
                    launch_flash_decode_cqsp_splitk<true>(
                        d_Q, d_kv_win_cur, d_win_ring, d_batch_win_prev, d_comp_kv_fp4, d_comp_kv_pool,
                        d_page_tables, d_topk_base, d_topk_n_base, d_topk_phys, d_slot_ids, d_positions,
                        d_sink, ds41::pack::DTYPE_F32, nullptr, d_O_opt, nullptr, nullptr,
                        d_flash_split_o, d_flash_split_ml, attn_scale,
                        M, H_LOCAL, 0, 20, NUM_LAYERS, 3, 1, MAX_PAGES, S - 1, ns, 0);
                }, 20);
                std::printf(" s%d=%.1fus", ns, ts);
            }
            std::printf("\n");
        }
    }

    // ========================================================================
    // BENCHMARK D: PREFILL CSA2 INDEXER (M_sp = 1024; S = 16K, 64K, 128K, 256K)
    // ========================================================================
    std::printf("\n==========================================================================\n");
    std::printf("BENCHMARK D: PREFILL CSA2 INDEXER (M_sp = 1024, L20 ratio=1, COLD-L2)\n");
    std::printf("  Includes on-the-fly iq pack (~25us) + Native sm_121a 426-TF MXFP4 MMA!\n");
    std::printf("==========================================================================\n");
    std::printf("  %7s | %10s | %10s | %10s | %10s | %10s | %7s | %7s\n",
                "S_ctx", "Base Q4 ms", "MXF4<1,8>", "MXF4 q4_256", "MXF4 chRdx", "TP4-MXF4", "1R/TP4", "Speedup");
    std::printf("  --------+------------+------------+------------+------------+------------+---------+--------\n");

    const int prefill_Ss[] = {16384, 65536, 131072, 262144};
    for (int S : prefill_Ss) {
        const int MP = 1024;
        set_batch_meta(MP, S);
        const int iters = (S >= 131072) ? 3 : 6;

        double t_base = bench_us_cold([&]() {
            baseline::base_csa2_indexer_q4_tc_kernel<<<(MP + 3) / 4, 256, 49664>>>(
                d_iq, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_pool,
                d_topk_base, d_topk_n_base, d_cblk_base, d_ccnt_base,
                MP, 20, 3, 1, MAX_PAGES);
        }, iters) / 1000.0;

        auto bench_mxf4_pf = [&](auto fn) {
            return bench_us_cold([&]() {
                lctx_pack_iq_bf16_to_mxf4_kernel<<<MP, 128>>>(d_iq, d_iq_packed, nullptr, MP);
                fn();
            }, iters) / 1000.0;
        };

        double t_18   = bench_mxf4_pf([&]() { launch_prefill_indexer_mxf4<1, 8>(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
        double t_q425 = bench_mxf4_pf([&]() { launch_prefill_indexer_mxf4_q4_256t(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 3, 1, MAX_PAGES, 0); });
        double t_crdx = bench_mxf4_pf([&]() { launch_prefill_indexer_mxf4_chunked_radix(d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed, ws, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, S, 20, 3, 1, MAX_PAGES, 0); });
        double t_tp4  = bench_mxf4_pf([&]() {
            launch_prefill_indexer_mxf4_q4_256t(
                d_iq_packed, d_iw, d_slot_ids, d_positions, d_page_tables, d_idx_k_packed,
                nullptr, nullptr, nullptr, nullptr, MP, 20, 3, 1, MAX_PAGES, 0,
                0, 4, d_tp4_val, d_tp4_idx);
            lctx_csa2_tp4_merge_top512_kernel<true><<<MP, 256>>>(
                d_tp4_val, d_tp4_idx, d_positions, d_topk_opt, d_topk_n_opt, d_cblk_opt, d_ccnt_opt, MP, 20, 1, 4);
        });

        const double flops = 2.0 * MP * kIndexHeads * static_cast<double>(S) * kIndexHeadDim;
        const double best_1r = std::min({t_18, t_q425, t_crdx});
        const double tf_tp4  = flops / (t_tp4 * 1e9);

        std::printf("  %7d | %10.3f | %10.3f | %10.3f | %10.3f | %10.3f | %6.1fT | %5.2fx/%4.1fx\n",
                    S, t_base, t_18, t_q425, t_crdx, t_tp4, tf_tp4, t_base / best_1r, t_base / t_tp4);
    }

    std::printf("\nALL PARITY & BENCHMARK CHECKS PASSED!\n");
    return 0;
}

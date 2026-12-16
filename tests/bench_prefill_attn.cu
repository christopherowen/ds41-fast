// ============================================================================
// tests/bench_prefill_attn.cu — Pass 13D GB10 Prefill Dense MXFP8/BF16 GEMM &
//   SWA-128 + CSA2 Top-512 FlashAttention Cold-L2 Profiler & 0-ULP Verifier
//
// Build on spark-02 (GB10 sm_121a):
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -Iinclude tests/bench_prefill_attn.cu -ldl -o bench_prefill_attn
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <mutex>
#include <unordered_map>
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

// ============================================================================
// Exact Baseline Kernels from src/ds41_tp4_runtime.cu & include/ds41_prefill_opt.cuh
// ============================================================================
namespace baseline {

using namespace ds41;
using namespace ds41::prefill_attn_opt;

static constexpr int kKvPageTokens = 64;

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) { return pa_load_dense_elem(data, dtype, idx); }
__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) { return pa_ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) { return pa_ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) { return pa_float_to_fp8_e4m3(v); }
__device__ __forceinline__ uint64_t dev_evict_first_pol() { return pa_evict_first_pol(); }
__device__ __forceinline__ uint64_t dev_evict_last_pol() { return pa_evict_last_pol(); }
__device__ __forceinline__ void dev_cp_async_16b(void* s, const void* g) { pa_cp_async_16b_pol(s, g, pa_evict_last_pol()); }
__device__ __forceinline__ void dev_cp_async_16b_pol(void* s, const void* g, uint64_t pol) { pa_cp_async_16b_pol(s, g, pol); }
__device__ __forceinline__ void dev_cp_async_commit() { pa_cp_async_commit(); }
__device__ __forceinline__ void dev_cp_async_wait0() { pa_cp_async_wait0(); }
__device__ __forceinline__ uint2 dev_ld_u2_pol(const uint2* p, uint64_t pol) { return pa_ld_u2_pol(p, pol); }
__device__ __forceinline__ void dev_st_u4_pol(uint4* p, uint4 v, uint64_t pol) { pa_st_u4_pol(p, v, pol); }
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* p, float4 v, uint64_t pol) { pa_st_f4_cg_pol(p, v, pol); }
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) { pa_ldmatrix_x4(a, b, c, d, p); }
__device__ __forceinline__ void dev_ldmatrix_x4_trans(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) { pa_ldmatrix_x4_trans(a, b, c, d, p); }
__device__ __forceinline__ float dev_fast_exp2f(float x) { return pa_fast_exp2f(x); }
__device__ __forceinline__ void dev_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    pa_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    pa_mma_m16n8k32_e4m3_e4m3_bid<0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t, uint32_t& b0, uint32_t& b1) { b0 = b1 = 0; }
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* p, uint8_t v, uint64_t) { *p = v; }
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* p, uint64_t) { return *p; }
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* p, uint32_t v) { *p = v; }
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float) { return 127u; }
__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float x) { return x; }
__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t) { return 1.0f; }
__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t) { return 1.0f; }

__device__ __forceinline__ void dev_dequant_fp4_to_bf16_smem(uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte) {
    pa_dequant_fp4_to_bf16_smem(smKV_u4, row, lane, raw, sc_byte);
}
#include "ds41_prefill_opt.cuh"

template <bool OUT_BF16, int EPILOGUE, int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(256, 2) void rt_linear_bf16_mma_large_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    constexpr int SM_STRIDE = 40;
    constexpr int WM_SUB = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB[2][N_TILE][SM_STRIDE];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    auto issue_k32 = [&](int k0, int buf) {
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * 4; u += 256) {
            const int r = u >> 2, c8 = u & 3, gm = m_cta + r;
            if (gm < M) dev_cp_async_16b(&smA[buf][r][c8 * 8], X + static_cast<size_t>(gm) * K + k0 + c8 * 8);
            else        *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < N_TILE * 4; u += 256) {
            const int r = u >> 2, c8 = u & 3, gn = n_cta + r;
            if (gn < N) dev_cp_async_16b(&smB[buf][r][c8 * 8], W + static_cast<size_t>(gn) * K + k0 + c8 * 8);
            else        *reinterpret_cast<uint4*>(&smB[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
    };

    const int n_steps = K >> 5;
    int cur = 0;
    if (n_steps > 0) {
        issue_k32(0, cur);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) issue_k32((step + 1) * 32, nxt);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][ko + t * 2]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][ko + t * 2]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][ko + 8 + t * 2]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][ko + 8 + t * 2]);
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][ko + 8 + t * 2]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    dev_mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                          a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }
        if (step + 1 < n_steps) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        const int gr0 = m_cta + wm + mi * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            const int c0 = n_cta + wn + ni * 8 + t * 2;
            if (gr0 < M) {
                if (c0 < N) {
                    float v0 = dev_prefill_dense_epilogue<EPILOGUE>(d0[mi][ni], scale_out, row_scale, gr0);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0] = __float2bfloat16(v0);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0] = v0;
                }
                if (c0 + 1 < N) {
                    float v1 = dev_prefill_dense_epilogue<EPILOGUE>(d1[mi][ni], scale_out, row_scale, gr0);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = __float2bfloat16(v1);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = v1;
                }
            }
            if (gr1 < M) {
                if (c0 < N) {
                    float v2 = dev_prefill_dense_epilogue<EPILOGUE>(d2[mi][ni], scale_out, row_scale, gr1);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0] = __float2bfloat16(v2);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0] = v2;
                }
                if (c0 + 1 < N) {
                    float v3 = dev_prefill_dense_epilogue<EPILOGUE>(d3[mi][ni], scale_out, row_scale, gr1);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = __float2bfloat16(v3);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = v3;
                }
            }
        }
    }
}


__global__ __launch_bounds__(128, 2) void rt_csa2_swa_flash_attn_cqsp_v2_kernel(
    const __nv_bfloat16* __restrict__ Q_local,      // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,     // [M, 128]
    const uint8_t* __restrict__ comp_kv_fp4_pool,   // [total_pages, 64, 288] exact packed FP4+FP8!
    const int32_t* __restrict__ page_tables,        // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,          // [M, 512]
    const int32_t* __restrict__ comp_topk_n,        // [M]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,              // [32] if non-null => fuse inverse-RoPE on d=448..511!
    __nv_bfloat16* __restrict__ O_local,            // [M, H_local, 512] (nullable if O_fp8_out set)
    uint8_t* __restrict__ O_fp8_out,                // [M, H_local * 512] (nullable)
    uint8_t* __restrict__ O_sc_out,                 // [M, H_local * 16]  (nullable)
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot
) {
    // Grid: (H_local / 16, M), Block: 128 (4 warps), 2 CTAs/SM!
    const int h_tile = static_cast<int>(blockIdx.x) * 16;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || h_tile >= H_local) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // EXACT 50,176 B (49 KiB) dynamic SMEM + 0 B static -> GUARANTEED 2 CTAs/SM (8 warps/SM)!
    // Final 1,024 B overlays sm_win_ptrs (256 B), smRed (256 B), and smP_u32 (1,024 B)!
    extern __shared__ uint8_t dyn_smem[];
    uint4* smQ_u4  = reinterpret_cast<uint4*>(dyn_smem);         // 16,384 B (16 x 64 u4)
    uint4* smKV_u4 = reinterpret_cast<uint4*>(dyn_smem + 16384); // 32,768 B (32 x 64 u4)
    uint32_t* smP_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 49152); // 1,024 B (16 x 16 u32)
    float*    smRed   = reinterpret_cast<float*>(dyn_smem + 49152);    //   256 B (16 x 4 f32)
    const __nv_bfloat16** sm_win_ptrs =
        reinterpret_cast<const __nv_bfloat16**>(dyn_smem + 49152);     //   256 B (32 ptrs)

    // 1. Issue async Q load with L2::evict_first
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim);
    #pragma unroll
    for (int u = tid; u < 1024; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        dev_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
    }
    dev_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;

    // Register-only online softmax state (replicated across all 4 warps for rows g & g+8 -> deferred row_l!)
    float row_m0 = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g) * kLog2E;
    float row_m1 = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g + 8) * kLog2E;
    float row_l0 = (wid == 0) ? 1.0f : 0.0f;
    float row_l1 = (wid == 0) ? 1.0f : 0.0f;

    // Each warp owns 128 D-cols (16 x N8 = 64 FP32 accumulators!)
    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len   = pos - win_start + 1;
    const int tk        = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;

    const int32_t* prev_row = batch_win_prev + static_cast<size_t>(m) * kSwaWindow;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    const int q_ld_row = lane & 15, q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = wid * 8 + (lane & 7);
    const int k_ld_swz = k_ld_row & 7;
    const int k_ld_c3  = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16; // 16 uint4s = 128 BF16s per warp!

    dev_cp_async_wait0();
    __syncthreads();

    auto run_k32_compute = [&](int tile_cnt, uint8_t my_wmask, bool do_prefetch,
                               int next_t0, uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
        // Split prefetch Stage 1: resolve next tile's 8 CONTIGUOUS FP4 row offsets (wid*8 + r) under QK^T!
        // Uses 32-bit row indices (8 regs instead of 16 for 64-bit pointers) and ZERO cross-warp smMask!
        int32_t row_nxt[8];
        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int32_t ro = -1;
                const int ki = next_t0 + wid * 8 + r;
                if (ki < tk) {
                    const int c_idx = __ldcs(idx_row + ki);
                    if (c_idx >= 0) {
                        const int pg = __ldg(pt + (c_idx >> 6));
                        if (pg >= 0) ro = (pg << 6) + (c_idx & 63);
                    }
                }
                row_nxt[r] = ro;
            }
        }

        // Phase 1: Q[16, 512] @ K[8, 512]^T per warp -> COMPLETE scores in registers (ZERO smS_part!)
        // Software-pipelined ldmatrix.x4 hides SMEM latency completely!
        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        uint32_t b0, b1, b2, b3, a0, a1, a2, a3, na0, na1, na2, na3;
        dev_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        dev_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
        dev_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
        #pragma unroll 4
        for (int dc = 0; dc < 60; dc += 4) {
            uint32_t nb0, nb1, nb2, nb3, pa0, pa1, pa2, pa3, pna0, pna1, pna2, pna3;
            dev_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
            dev_ldmatrix_x4(pa0, pa1, pa2, pa3, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
            dev_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            dev_ldmatrix_x4(pna0, pna1, pna2, pna3, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
            dev_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            a0 = pa0; a1 = pa1; a2 = pa2; a3 = pa3;
            na0 = pna0; na1 = pna1; na2 = pna2; na3 = pna3;
        }
        dev_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
        dev_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
        sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;

        // Split prefetch Stage 2: issue next tile's 288B FP4 L2 loads NOW (hidden under Softmax + P@V!)
        if (do_prefetch) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t ro = row_nxt[r];
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                    raw_io[r] = dev_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_io[r]  = __ldg(kp + 256 + lane);
                    nm |= static_cast<uint8_t>(1u << r);
                } else {
                    raw_io[r] = make_uint2(0u, 0u);
                    sc_io[r]  = 0u;
                }
            }
            next_wmask = nm;
        }

        // Register-only online softmax with deferred row_l (ZERO smSum, ZERO smMask!)
        const int kc0 = wid * 8 + t * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (kc0 < tile_cnt) && (((my_wmask >> (t * 2 + 0)) & 1u) != 0u);
        const bool v1 = (kc1 < tile_cnt) && (((my_wmask >> (t * 2 + 1)) & 1u) != 0u);
        const float l00 = v0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
        const float l01 = v1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
        const float l10 = v0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
        const float l11 = v1 ? (sa3 * scale_log2e) : -CUDART_INF_F;

        float m0 = fmaxf(l00, l01);
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        float m1 = fmaxf(l10, l11);
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        if (t == 0) {
            smRed[g * 4 + wid]       = m0;
            smRed[(g + 8) * 4 + wid] = m1;
        }
        __syncthreads();

        const float tm0 = fmaxf(fmaxf(smRed[g * 4 + 0], smRed[g * 4 + 1]), fmaxf(smRed[g * 4 + 2], smRed[g * 4 + 3]));
        const float tm1 = fmaxf(fmaxf(smRed[(g + 8) * 4 + 0], smRed[(g + 8) * 4 + 1]), fmaxf(smRed[(g + 8) * 4 + 2], smRed[(g + 8) * 4 + 3]));
        const float m_new0 = fmaxf(row_m0, tm0);
        const float m_new1 = fmaxf(row_m1, tm1);
        const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : dev_fast_exp2f(row_m0 - m_new0);
        const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : dev_fast_exp2f(row_m1 - m_new1);
        const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
        const bool rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
        row_m0 = m_new0;
        row_m1 = m_new1;

        const float p00 = v0 ? dev_fast_exp2f(l00 - m_new0) : 0.0f;
        const float p01 = v1 ? dev_fast_exp2f(l01 - m_new0) : 0.0f;
        const float p10 = v0 ? dev_fast_exp2f(l10 - m_new1) : 0.0f;
        const float p11 = v1 ? dev_fast_exp2f(l11 - m_new1) : 0.0f;

        float ls0 = p00 + p01;
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        float ls1 = p10 + p11;
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        row_l0 = fmaf(row_l0, al0, ls0);
        row_l1 = fmaf(row_l1, al1, ls1);

        // Barrier before smP_u32 overwrites overlaid smRed!
        __syncthreads();
        const __nv_bfloat162 pk0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 pk1 = __floats2bfloat162_rn(p10, p11);
        smP_u32[g * 16 + wid * 4 + t]       = *reinterpret_cast<const uint32_t*>(&pk0);
        smP_u32[(g + 8) * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk1);
        if (rs0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; }
        }
        if (rs1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o2[j] *= al1; o3[j] *= al1; }
        }
        __syncthreads();

        // Phase 2: P[16, 32] @ V[32, 128] per warp (32 MMAs, double-buffered ldmatrix.x4.trans!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t pa0, pa1, pa2, pa3;
            dev_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP_u32[(lane & 15) * 16 + ks * 8 + (lane >> 4) * 4]);
            const int v_base = ks * 16 + v_ld_row;
            uint32_t bl0, bl1, br0, br1;
            dev_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
            #pragma unroll
            for (int j2 = 0; j2 < 7; ++j2) {
                uint32_t nbl0, nbl1, nbr0, nbr1;
                dev_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                dev_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                dev_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
            }
            dev_mma_m16n8k16_bf16(o0[14], o1[14], o2[14], o3[14], pa0, pa1, pa2, pa3, bl0, bl1);
            dev_mma_m16n8k16_bf16(o0[15], o1[15], o2[15], o3[15], pa0, pa1, pa2, pa3, br0, br1);
        }
    };

    uint2 raw_cur[8];
    uint8_t sc_cur[8];
    uint8_t wmask_cur = 0u;

    // 2. Stage A: Sliding-Window SWA-128 (BF16, <= 4 tiles of 32, L2::evict_last!)
    for (int w0 = 0; w0 < win_len; w0 += 32) {
        const int cnt = min(32, win_len - w0);
        if (tid < 32) {
            if (tid < cnt) {
                const int bm = prev_row[w0 + tid];
                sm_win_ptrs[tid] = (bm >= 0)
                    ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                    : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & (kSwaWindow - 1))) * kHeadDim);
            } else {
                sm_win_ptrs[tid] = nullptr;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = tid; u < 2048; u += 128) {
            const int kr = u >> 6;
            const int c = u & 63;
            const __nv_bfloat16* kp = sm_win_ptrs[kr];
            uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
            if (kp != nullptr) dev_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
            else               *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
        dev_cp_async_wait0();
        __syncthreads();
        const bool prefetch_fp4_0 = (w0 + 32 >= win_len) && (tk > 0) && (comp_kv_fp4_pool != nullptr);
        run_k32_compute(cnt, 0xFFu, prefetch_fp4_0, 0, raw_cur, sc_cur, wmask_cur);
        __syncthreads();
    }

    // 3. Stage B: CSA2 Compressed Top-512 (EXACT 288B PACKED FP4 -> 3.55x less L2 BW, 16 tiles of 32!)
    // Tile 0 was ALREADY prefetched during the final SWA tile (if win_len > 0)!
    if (tk > 0 && comp_kv_fp4_pool != nullptr) {
        if (win_len <= 0) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = wid * 8 + r;
                uint2 rv = make_uint2(0u, 0u);
                uint8_t sv = 0u;
                if (ki < tk) {
                    const int c_idx = __ldcs(idx_row + ki);
                    if (c_idx >= 0) {
                        const int pg = __ldg(pt + (c_idx >> 6));
                        if (pg >= 0) {
                            const uint8_t* kp = comp_kv_fp4_pool
                                + (static_cast<size_t>(pg) * kKvPageTokens + (c_idx & 63)) * kKvEntryBytes;
                            rv = dev_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                            sv = __ldg(kp + 256 + lane);
                            nm |= static_cast<uint8_t>(1u << r);
                        }
                    }
                }
                raw_cur[r] = rv; sc_cur[r] = sv;
            }
            wmask_cur = nm;
        }

        for (int t0 = 0; t0 < tk; t0 += 32) {
            const int cnt = min(32, tk - t0);
            const uint8_t wm = wmask_cur;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int kr = wid * 8 + r;
                if ((wm >> r) & 1u) {
                    dev_dequant_fp4_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                } else {
                    const int swz = kr & 7;
                    smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            run_k32_compute(cnt, wm, (t0 + 32 < tk), t0 + 32, raw_cur, sc_cur, wmask_cur);
            if (t0 + 32 < tk) __syncthreads();
        }
    }

    // 4. Final once-per-query deferred row_l reduction + Fused Inverse-RoPE (wid==3, j=8..15)
    //    + COALESCED 16-Byte L2::evict_first Epilogue via dead smQ_u4 (kills 4x DRAM write amp!)
    __syncthreads();
    if (t == 0) {
        smRed[g * 4 + wid]       = row_l0;
        smRed[(g + 8) * 4 + wid] = row_l1;
    }
    __syncthreads();

    const float inv0 = 1.0f / fmaxf((smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]), 1e-20f);
    const float inv1 = 1.0f / fmaxf((smRed[(g + 8) * 4 + 0] + smRed[(g + 8) * 4 + 1]) + (smRed[(g + 8) * 4 + 2] + smRed[(g + 8) * 4 + 3]), 1e-20f);
    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;
    const size_t h_r0 = h_base + g;
    const size_t h_r1 = h_r0 + 8;

    // Reuse dead smQ_u4 (16,384 B) for coalesced staging:
    //   - O_fp8_out staging: 16 x 512 B = 8,192 B (offset 0) + O_sc_out: 16 x 16 B = 256 B (offset 8192)
    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc  = smOut_fp8 + 8192;

    // Emit 4 block-32s per warp (bh = 0..3 -> 32 cols each = 128 cols/warp!)
    #pragma unroll
    for (int bh = 0; bh < 4; ++bh) {
        __nv_bfloat162 bf0[4], bf1[4];
        float2 f0[4], f1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
        const bool do_rope = (freqs32 != nullptr) && (wid == 3) && (bh >= 2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            float x0 = o0[j] * inv0, x1 = o1[j] * inv0;
            float y0 = o2[j] * inv1, y1 = o3[j] * inv1;
            if (do_rope) {
                const float2 bx = __bfloat1622float2(__floats2bfloat162_rn(x0, x1));
                const float2 by = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
                const int pair = (j - 8) * 4 + t;
                const float angle = static_cast<float>(pos) * __ldg(freqs32 + pair);
                float sn_pos, cs;
                __sincosf(angle, &sn_pos, &cs);
                const float sn = -sn_pos;
                x0 = bx.x * cs - bx.y * sn;
                x1 = bx.x * sn + bx.y * cs;
                y0 = by.x * cs - by.y * sn;
                y1 = by.x * sn + by.y * cs;
            }
            bf0[k] = __floats2bfloat162_rn(x0, x1);
            bf1[k] = __floats2bfloat162_rn(y0, y1);
            f0[k] = __bfloat1622float2(bf0[k]);
            f1[k] = __bfloat1622float2(bf1[k]);
            amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
        }
        if (O_local != nullptr) {
            __nv_bfloat16* o_r0 = O_local + h_r0 * kHeadDim + d_warp_base;
            __nv_bfloat16* o_r1 = O_local + h_r1 * kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
            }
        }
        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            const uint8_t s0_u8 = dev_ue8m0_from_amax_fp8(amax0);
            const uint8_t s1_u8 = dev_ue8m0_from_amax_fp8(amax1);
            const float is0 = dev_ue8m0_to_inv_float(s0_u8);
            const float is1 = dev_ue8m0_to_inv_float(s1_u8);
            uint8_t* sm_r0 = smOut_fp8 + g * kHeadDim + d_warp_base;
            uint8_t* sm_r1 = smOut_fp8 + (g + 8) * kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                const uint16_t p0 = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0))))
                                  | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                const uint16_t p1 = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1))))
                                  | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p1;
            }
            if (t == 0) {
                smOut_sc[g * 16 + wid * 4 + bh]       = s0_u8;
                smOut_sc[(g + 8) * 16 + wid * 4 + bh] = s1_u8;
            }
        }
    }

    if (O_fp8_out != nullptr && O_sc_out != nullptr) {
        __syncthreads();
        uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_base * kHeadDim);
        const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
        #pragma unroll
        for (int u = tid; u < 512; u += 128) {
            dev_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < 16) {
            dev_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * (kHeadDim >> 5)) + tid,
                          reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}


} // namespace baseline

// ============================================================================
// Utilities & 0-ULP Exact Comparator
// ============================================================================
__global__ void flush_l2_kernel(uint4* buf, size_t n_u4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = idx; i < n_u4; i += stride) buf[i] = z;
}

__global__ void fill_fp8_pattern_kernel(uint8_t* dst, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t h = static_cast<uint32_t>(idx) * 2654435761u ^ seed;
    h ^= h >> 16;
    uint8_t sign = (h & 1u) ? 0x80u : 0x00u;
    uint8_t exp_mant = 0x18u + ((h >> 1) % 0x38u);
    dst[idx] = sign | exp_mant;
}

__global__ void fill_ue8m0_pattern_kernel(uint8_t* dst, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t h = static_cast<uint32_t>(idx) * 2246822519u ^ seed;
    dst[idx] = static_cast<uint8_t>(122u + (h % 6u));
}

__global__ void fill_bf16_pattern_kernel(__nv_bfloat16* dst, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t h = (static_cast<uint32_t>(idx) * 747796405u + 2891336453u) ^ seed;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float f = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * scale;
    dst[idx] = __float2bfloat16(f);
}

__global__ void fill_fp4_pool_kernel(uint8_t* dst, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t h = static_cast<uint32_t>(idx) * 2654435761u ^ seed;
    dst[idx] = ((idx % 288u) < 256u) ? static_cast<uint8_t>(h & 0xFFu)
                                     : static_cast<uint8_t>(0x30u + ((h >> 8) & 0x0Fu));
}

__global__ void diff_bytes_kernel(const uint8_t* a, const uint8_t* b, size_t n, uint64_t* d_cnt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t local = 0;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++local;
    }
    if (local > 0) atomicAdd(reinterpret_cast<unsigned long long*>(d_cnt), static_cast<unsigned long long>(local));
}

static uint64_t count_byte_diffs(const void* a, const void* b, size_t nbytes, cudaStream_t stream) {
    uint64_t* d_cnt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(uint64_t)));
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream));
    diff_bytes_kernel<<<192, 256, 0, stream>>>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), nbytes, d_cnt);
    uint64_t h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaFree(d_cnt);
    return h_cnt;
}

template <typename Fn>
double bench_cold_us(uint4* d_flush, size_t flush_u4, cudaStream_t stream, Fn&& fn, int warmup = 2, int iters = 8) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<double> times;
    times.reserve(iters);
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    for (int i = 0; i < iters; ++i) {
        flush_l2_kernel<<<192, 256, 0, stream>>>(d_flush, flush_u4);
        CHECK_CUDA(cudaEventRecord(e0, stream));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, stream));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(static_cast<double>(ms) * 1000.0);
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

struct Totals {
    double d20_ms = 0.0;
    double d40_ms = 0.0;
    uint64_t total_diffs = 0;
};

static void print_row(const char* name, double base_us, double opt_us, double flops, int n20, int n40, uint64_t diffs, Totals* tot) {
    const double tf = flops / (opt_us * 1e6);
    const double d20 = (opt_us - base_us) * n20 / 1000.0;
    const double d40 = (opt_us - base_us) * n40 / 1000.0;
    std::printf("%-30s | %8.1f | %8.1f | %7.1f | %6.2fx | %+8.2f | %+8.2f | %llu %s\n",
                name, base_us, opt_us, tf, base_us / opt_us, d20, d40,
                static_cast<unsigned long long>(diffs), diffs == 0 ? "EXACT" : "MISMATCH!");
    if (tot != nullptr) {
        tot->d20_ms += d20;
        tot->d40_ms += d40;
        tot->total_diffs += diffs;
    }
}

static Totals bench_gemm_crusher(int M, uint4* d_flush, size_t flush_u4, cudaStream_t stream) {
    using namespace ds41::prefill_attn_opt;
    const int M_sp = M / 4;
    Totals tot;

    uint8_t *d_A = nullptr, *d_SA = nullptr, *d_W = nullptr, *d_SW = nullptr;
    uint8_t *d_W2 = nullptr, *d_SW2 = nullptr, *d_C_fp8_ref = nullptr, *d_C_sc_ref = nullptr;
    uint8_t *d_C_fp8_opt = nullptr, *d_C_sc_opt = nullptr;
    void *d_C_ref = nullptr, *d_C_opt = nullptr, *d_C2_ref = nullptr, *d_C2_opt = nullptr;
    __nv_bfloat16 *d_X_bf = nullptr, *d_W_bf = nullptr;
    int32_t *d_pos = nullptr;
    float *d_freqs = nullptr;

    const size_t max_A = static_cast<size_t>(M) * 8192u;
    const size_t max_W = 8192u * 4096u;
    const size_t max_C = static_cast<size_t>(M) * 8192u * 4u;

    CHECK_CUDA(cudaMalloc(&d_A, max_A));
    CHECK_CUDA(cudaMalloc(&d_SA, max_A / 32u));
    CHECK_CUDA(cudaMalloc(&d_W, max_W));
    CHECK_CUDA(cudaMalloc(&d_SW, (max_W / 32u) + 4096u));
    CHECK_CUDA(cudaMalloc(&d_W2, 1280u * 5120u));
    CHECK_CUDA(cudaMalloc(&d_SW2, (1280u * 5120u) / 32u));
    CHECK_CUDA(cudaMalloc(&d_C_ref, max_C));
    CHECK_CUDA(cudaMalloc(&d_C_opt, max_C));
    CHECK_CUDA(cudaMalloc(&d_C2_ref, static_cast<size_t>(M_sp) * 512u * 2u));
    CHECK_CUDA(cudaMalloc(&d_C2_opt, static_cast<size_t>(M_sp) * 512u * 2u));
    CHECK_CUDA(cudaMalloc(&d_C_fp8_ref, static_cast<size_t>(M) * 2048u));
    CHECK_CUDA(cudaMalloc(&d_C_sc_ref, static_cast<size_t>(M) * 64u));
    CHECK_CUDA(cudaMalloc(&d_C_fp8_opt, static_cast<size_t>(M) * 2048u));
    CHECK_CUDA(cudaMalloc(&d_C_sc_opt, static_cast<size_t>(M) * 64u));
    CHECK_CUDA(cudaMalloc(&d_X_bf, static_cast<size_t>(M_sp) * 5120u * 2u));
    CHECK_CUDA(cudaMalloc(&d_W_bf, 512u * 5120u * 2u));
    CHECK_CUDA(cudaMalloc(&d_pos, static_cast<size_t>(M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs, 32u * sizeof(float)));

    fill_fp8_pattern_kernel<<<(max_A + 255) / 256, 256, 0, stream>>>(d_A, max_A, 101u);
    fill_ue8m0_pattern_kernel<<<(max_A / 32u + 255) / 256, 256, 0, stream>>>(d_SA, max_A / 32u, 102u);
    fill_fp8_pattern_kernel<<<(max_W + 255) / 256, 256, 0, stream>>>(d_W, max_W, 103u);
    fill_ue8m0_pattern_kernel<<<((max_W / 32u) + 255) / 256, 256, 0, stream>>>(d_SW, max_W / 32u, 104u);
    fill_fp8_pattern_kernel<<<(1280u * 5120u + 255) / 256, 256, 0, stream>>>(d_W2, 1280u * 5120u, 105u);
    fill_ue8m0_pattern_kernel<<<((1280u * 5120u) / 32u + 255) / 256, 256, 0, stream>>>(d_SW2, (1280u * 5120u) / 32u, 106u);
    fill_bf16_pattern_kernel<<<(static_cast<size_t>(M_sp) * 5120u + 255) / 256, 256, 0, stream>>>(d_X_bf, static_cast<size_t>(M_sp) * 5120u, 107u, 0.5f);
    fill_bf16_pattern_kernel<<<(512u * 5120u + 255) / 256, 256, 0, stream>>>(d_W_bf, 512u * 5120u, 108u, 0.2f);
    std::vector<int32_t> h_pos(M);
    for (int i = 0; i < M; ++i) h_pos[i] = i + 4096;
    std::vector<float> h_freqs(32);
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::printf("\n===================================================================================================================\n");
    std::printf("PREFILL DENSE MXFP8/BF16 GEMM CRUSHER (Cold L2 = 48 MiB) | M=%d (M_sp=%d)\n", M, M_sp);
    std::printf("===================================================================================================================\n");
    std::printf("%-30s | %8s | %8s | %7s | %7s | %8s | %8s | %s\n",
                "Op", "Base us", "Opt us", "Opt TF", "Speedup", "20L dms", "40L dms", "0-ULP Diffs");
    std::printf("-------------------------------------------------------------------------------------------------------------------\n");

    // 1. wq_a + wkv FUSED [M_sp, 1280+512, 5120]
    {
        auto run_base = [&]() {
            baseline::ds41_prefill_try_cublaslt_mxfp8(d_A, d_SA, d_W, d_SW, d_C_ref, true, M_sp, 1280, 5120, 0, stream);
            baseline::ds41_prefill_try_cublaslt_mxfp8(d_A, d_SA, d_W2, d_SW2, d_C2_ref, true, M_sp, 512, 5120, 0, stream);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_wq_a_wkv_fused(
                d_A, d_SA, d_W, d_SW, static_cast<__nv_bfloat16*>(d_C_opt), 1280,
                d_W2, d_SW2, static_cast<__nv_bfloat16*>(d_C2_opt), 512, M_sp, 5120, stream));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M_sp) * 1280 * 2, stream)
                       + count_byte_diffs(d_C2_ref, d_C2_opt, static_cast<size_t>(M_sp) * 512 * 2, stream);
        print_row("wq_a+wkv FUSED [M_sp,1792]", b_us, o_us, 2.0 * M_sp * 1792 * 5120, 20, 40, diffs, &tot);
    }

    // 2. wq_b + Q-RoPE tail64 FUSED [M, 8192, 1280]
    {
        auto run_base = [&]() {
            baseline::ds41_prefill_try_cublaslt_mxfp8(d_A, d_SA, d_W, d_SW, d_C_ref, true, M, 8192, 1280, 0, stream);
            baseline::rt_prefill_rope_tail64_bf16_kernel<<<(M + 7) / 8, dim3(32, 8), 0, stream>>>(
                static_cast<__nv_bfloat16*>(d_C_ref), d_pos, d_freqs, M, 16, 512, false);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_wq_b_rope_fused(
                d_A, d_SA, d_W, d_SW, static_cast<__nv_bfloat16*>(d_C_opt), d_pos, d_freqs, M, 8192, 1280, 0, stream));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M) * 8192 * 2, stream);
        print_row("wq_b+Q-RoPE FUSED [M,8192]", b_us, o_us, 2.0 * M * 8192 * 1280, 20, 40, diffs, &tot);
    }

    // 3. wo_a grouped (2 x [M, 1024, 4096]) + FUSE_QUANT
    {
        auto run_base = [&]() {
            dim3 grid(1024 / 128, (M + 63) / 64, 2);
            baseline::rt_prefill_linear_mxfp8_64x128_k128_kernel<true, true><<<grid, 256, 0, stream>>>(
                d_A, d_SA, d_W, d_SW, nullptr, M, 1024, 4096, 0, 0, 4096, 8192, 4096, 2048, 1024, 1024,
                d_C_fp8_ref, d_C_sc_ref, false);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_wo_a_quant(
                d_A, d_SA, d_W, d_SW, d_C_fp8_opt, d_C_sc_opt,
                M, 1024, 4096, 2, 8192, 4096, 2048, 1024, 0, 1024, stream));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_fp8_ref, d_C_fp8_opt, static_cast<size_t>(M) * 2048, stream)
                       + count_byte_diffs(d_C_sc_ref, d_C_sc_opt, static_cast<size_t>(M) * 64, stream);
        print_row("wo_a+Quant [2xM,1024,4096]", b_us, o_us, 2.0 * 2 * M * 1024 * 4096, 20, 40, diffs, &tot);
    }

    // 4. shared_w1w3 [M, 576, 5120] fused SwiGLU + Quant
    {
        auto run_base = [&]() {
            dim3 grid((576 + 63) / 64, (M + 63) / 64);
            baseline::rt_prefill_shared_w1w3_64x64_k128_kernel<<<grid, 256, 0, stream>>>(
                d_A, d_SA, d_W, d_SW, d_W2, d_SW2, d_C_fp8_ref, d_C_sc_ref, M, 576, 5120);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_shared_w1w3_opt(
                d_A, d_SA, d_W, d_SW, d_W2, d_SW2, d_C_fp8_opt, d_C_sc_opt, M, 576, 5120, stream));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_fp8_ref, d_C_fp8_opt, static_cast<size_t>(M) * 576, stream)
                       + count_byte_diffs(d_C_sc_ref, d_C_sc_opt, static_cast<size_t>(M) * 18, stream);
        print_row("sh_w1w3+SwiGLU+Q [M,576]", b_us, o_us, 4.0 * M * 576 * 5120, 20, 40, diffs, &tot);
    }

    // 5. shared_w2 FP32 [M, 5120, 576] (4 bands)
    {
        auto run_base = [&]() {
            if (M <= 4096) {
                for (int b = 0; b < 4; ++b) {
                    dim3 grid(1280 / 128, (M + 63) / 64, 1);
                    baseline::rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<grid, 256, 0, stream>>>(
                        d_A, d_SA, d_W, d_SW, static_cast<float*>(d_C_ref) + static_cast<size_t>(b) * M * 1280,
                        M, 1280, 576, b * 1280, 0, 576, 576, 0, 1280, 0, 0, nullptr, nullptr, true);
                }
            } else {
                for (int b = 0; b < 4; ++b) {
                    float* dst_b = static_cast<float*>(d_C_ref) + static_cast<size_t>(b) * M * 1280;
                    baseline::rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<dim3(768 / 128, (M + 63) / 64), 256, 0, stream>>>(
                        d_A, d_SA, d_W, d_SW, dst_b, M, 768, 576, b * 1280, 0, 576, 576, 0, 1280, 0, 0, nullptr, nullptr, true);
                    baseline::rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<dim3(512 / 128, (M + 63) / 64), 256, 0, stream>>>(
                        d_A, d_SA, d_W, d_SW, dst_b + 768, M, 512, 576, b * 1280 + 768, 0, 576, 576, 0, 1280, 0, 0, nullptr, nullptr, true);
                }
            }
        };
        auto run_opt = [&]() {
            if (M <= 4096) {
                for (int b = 0; b < 4; ++b) {
                    CHECK_CUDA(launch_prefill_mxfp8_128x128(
                        d_A, d_SA, d_W, d_SW, static_cast<float*>(d_C_opt) + static_cast<size_t>(b) * M * 1280,
                        false, M, 1280, 576, b * 1280, 0, 576, 576, 1280, true, stream));
                }
            } else {
                for (int b = 0; b < 4; ++b) {
                    float* dst_b = static_cast<float*>(d_C_opt) + static_cast<size_t>(b) * M * 1280;
                    CHECK_CUDA(launch_prefill_mxfp8_128x128(
                        d_A, d_SA, d_W, d_SW, dst_b, false, M, 768, 576, b * 1280, 0, 576, 576, 1280, true, stream));
                    CHECK_CUDA(launch_prefill_mxfp8_128x128(
                        d_A, d_SA, d_W, d_SW, dst_b + 768, false, M, 512, 576, b * 1280 + 768, 0, 576, 576, 1280, true, stream));
                }
            }
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M) * 5120 * 4, stream);
        print_row("sh_w2 FP32 banded [M,5120]", b_us, o_us, 2.0 * M * 5120 * 576, 20, 40, diffs, &tot);
    }

    // 6. idx_wq_b MXFP8 [M_sp, 4096, 1280] (3/20L, 8/40L)
    {
        auto run_base = [&]() {
            baseline::ds41_prefill_try_cublaslt_mxfp8(d_A, d_SA, d_W, d_SW, d_C_ref, true, M_sp, 4096, 1280, 0, stream);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_mxfp8_128x128(
                d_A, d_SA, d_W, d_SW, d_C_opt, true, M_sp, 4096, 1280, 0, 0, 1280, 1280, 4096, false, stream));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M_sp) * 4096 * 2, stream);
        print_row("idx_wq_b [M_sp,4096,1280]", b_us, o_us, 2.0 * M_sp * 4096 * 1280, 3, 8, diffs, &tot);
    }

    // 7. router BF16 [M_sp, 384, 5120] + sqrt(softplus)
    {
        auto run_base = [&]() {
            if (((384 + 127) / 128) * ((M_sp + 127) / 128) < 48) {
                dim3 grid((384 + 63) / 64, (M_sp + 63) / 64);
                baseline::rt_prefill_bf16_gemm_64x64_kernel<false, 2><<<grid, 128, 0, stream>>>(
                    d_X_bf, d_W_bf, d_C_ref, M_sp, 384, 5120, 1.0f, nullptr);
            } else {
                dim3 grid((384 + 127) / 128, (M_sp + 127) / 128);
                baseline::rt_linear_bf16_mma_large_kernel<false, 2, 128, 128, 4, 2><<<grid, 256, 0, stream>>>(
                    d_X_bf, d_W_bf, d_C_ref, M_sp, 384, 5120, 1.0f, nullptr);
            }
        };
        auto run_opt = [&]() {
            CHECK_CUDA((launch_prefill_bf16_opt<false, 2>(
                d_X_bf, d_W_bf, d_C_opt, M_sp, 384, 5120, 1.0f, nullptr, stream)));
        };
        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M_sp) * 384 * 4, stream);
        print_row("router BF16 [M_sp,384,5120]", b_us, o_us, 2.0 * M_sp * 384 * 5120, 20, 40, diffs, &tot);
    }

    std::printf("-------------------------------------------------------------------------------------------------------------------\n");
    std::printf("%-30s | %8s | %8s | %7s | %7s | %+8.2f | %+8.2f | %llu %s\n",
                "GEMM SUBTOTAL (winning ops)", "-", "-", "-", "-", tot.d20_ms, tot.d40_ms,
                static_cast<unsigned long long>(tot.total_diffs), tot.total_diffs == 0 ? "ALL EXACT" : "FAIL!");

    cudaFree(d_A); cudaFree(d_SA); cudaFree(d_W); cudaFree(d_SW);
    cudaFree(d_W2); cudaFree(d_SW2); cudaFree(d_C_ref); cudaFree(d_C_opt);
    cudaFree(d_C2_ref); cudaFree(d_C2_opt);
    cudaFree(d_C_fp8_ref); cudaFree(d_C_sc_ref); cudaFree(d_C_fp8_opt); cudaFree(d_C_sc_opt);
    cudaFree(d_X_bf); cudaFree(d_W_bf); cudaFree(d_pos); cudaFree(d_freqs);
    return tot;
}

static Totals bench_flash_attn_crusher(int M, uint4* d_flush, size_t flush_u4, cudaStream_t stream) {
    using namespace ds41::prefill_attn_opt;
    constexpr int H = 16;
    constexpr int D = 512;
    Totals tot;

    CHECK_CUDA(cudaFuncSetAttribute(
        baseline::rt_csa2_swa_flash_attn_cqsp_v2_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kPrefillFlashOptSmemBytes)));

    std::printf("\n===================================================================================================================\n");
    std::printf("PREFILL SWA-128 + CSA2 TOP-512 FLASHATTENTION CRUSHER (Cold L2 = 48 MiB) | M=%d, H_local=%d, D=%d\n", M, H, D);
    std::printf("===================================================================================================================\n");
    std::printf("%-30s | %8s | %8s | %7s | %7s | %8s | %8s | %s\n",
                "Config", "Base us", "Opt us", "Opt TF", "Speedup", "20L dms", "40L dms", "0-ULP Diffs");
    std::printf("-------------------------------------------------------------------------------------------------------------------\n");

    struct FaCase { const char* label; int S_ctx; int ratio; int n20; int n40; bool count_in_primary; };
    std::vector<FaCase> cases;
    if (M == 4096) {
        cases = {
            {"SWA-only (L0..L1, S=4K)",       4096,  0,  2,  2, true},
            {"SWA+Top512 (S=4K, r=2)",        4096,  2, 18, 38, true},
            {"SWA+Top512 (S=32K, r=2)",      32768,  2, 18, 38, false},
        };
    } else {
        cases = {
            {"SWA-only (L0..L1, S=8K)",       8192,  0,  2,  2, true},
            {"SWA+Top512 (S=8K, r=2)",        8192,  2, 18, 38, false},
            {"SWA+Top512 (S=32K, r=2)",      32768,  2, 18, 38, false},
            {"SWA+Top512 (S=64K, r=2)",      65536,  2, 18, 38, true},
        };
    }

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (const auto& tc : cases) {
        const int n_comp = tc.S_ctx / 2;
        const int max_pages = (n_comp + 63) / 64;

        __nv_bfloat16 *d_Q = nullptr, *d_kv_cur = nullptr, *d_ring = nullptr;
        int32_t *d_prev = nullptr, *d_pt = nullptr, *d_topk = nullptr, *d_topkn = nullptr;
        int32_t *d_slots = nullptr, *d_pos = nullptr;
        uint8_t *d_pool = nullptr, *d_ofp8_ref = nullptr, *d_osc_ref = nullptr, *d_ofp8_opt = nullptr, *d_osc_opt = nullptr;
        float *d_sink = nullptr, *d_freqs = nullptr;

        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(M) * H * D * 2u));
        CHECK_CUDA(cudaMalloc(&d_kv_cur, static_cast<size_t>(M) * D * 2u));
        CHECK_CUDA(cudaMalloc(&d_ring, 128u * D * 2u));
        CHECK_CUDA(cudaMalloc(&d_prev, static_cast<size_t>(M) * 128u * 4u));
        CHECK_CUDA(cudaMalloc(&d_pt, static_cast<size_t>(4) * max_pages * 4u));
        CHECK_CUDA(cudaMalloc(&d_topk, static_cast<size_t>(M) * 512u * 4u));
        CHECK_CUDA(cudaMalloc(&d_topkn, static_cast<size_t>(M) * 4u));
        CHECK_CUDA(cudaMalloc(&d_slots, static_cast<size_t>(M) * 4u));
        CHECK_CUDA(cudaMalloc(&d_pos, static_cast<size_t>(M) * 4u));
        CHECK_CUDA(cudaMalloc(&d_pool, static_cast<size_t>(max_pages) * 64u * 288u));
        CHECK_CUDA(cudaMalloc(&d_ofp8_ref, static_cast<size_t>(M) * H * D));
        CHECK_CUDA(cudaMalloc(&d_osc_ref, static_cast<size_t>(M) * H * 16u));
        CHECK_CUDA(cudaMalloc(&d_ofp8_opt, static_cast<size_t>(M) * H * D));
        CHECK_CUDA(cudaMalloc(&d_osc_opt, static_cast<size_t>(M) * H * 16u));
        CHECK_CUDA(cudaMalloc(&d_sink, H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32u * sizeof(float)));

        fill_bf16_pattern_kernel<<<(static_cast<size_t>(M) * H * D + 255) / 256, 256, 0, stream>>>(d_Q, static_cast<size_t>(M) * H * D, 201u, 0.5f);
        fill_bf16_pattern_kernel<<<(static_cast<size_t>(M) * D + 255) / 256, 256, 0, stream>>>(d_kv_cur, static_cast<size_t>(M) * D, 202u, 0.5f);
        fill_bf16_pattern_kernel<<<(128u * D + 255) / 256, 256, 0, stream>>>(d_ring, 128u * D, 203u, 0.5f);
        fill_fp4_pool_kernel<<<(static_cast<size_t>(max_pages) * 64u * 288u + 255) / 256, 256, 0, stream>>>(d_pool, static_cast<size_t>(max_pages) * 64u * 288u, 204u);

        std::vector<int32_t> h_slots(M, 0), h_pos(M), h_topkn(M, tc.ratio > 0 ? 512 : 0);
        std::vector<int32_t> h_prev(static_cast<size_t>(M) * 128u), h_pt(4u * max_pages), h_topk(static_cast<size_t>(M) * 512u);
        std::vector<float> h_sink(H, -0.5f), h_freqs(32);
        for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
        for (int m = 0; m < M; ++m) {
            h_pos[m] = tc.S_ctx - M + m;
            for (int w = 0; w < 128; ++w) {
                int p = h_pos[m] - 127 + w;
                h_prev[static_cast<size_t>(m) * 128u + w] = (p >= tc.S_ctx - M) ? (p - (tc.S_ctx - M)) : -1;
            }
            for (int k = 0; k < 512; ++k) {
                uint32_t h = static_cast<uint32_t>((m * 512 + k) * 2654435761u ^ 0x9e3779b9u);
                h_topk[static_cast<size_t>(m) * 512u + k] = static_cast<int32_t>(h % static_cast<uint32_t>(n_comp));
            }
        }
        for (int p = 0; p < 4 * max_pages; ++p) h_pt[p] = p % max_pages;
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), M * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topkn, h_topkn.data(), M * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), h_prev.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), 32u * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        auto run_base = [&]() {
            baseline::rt_csa2_swa_flash_attn_cqsp_v2_kernel<<<dim3(1, M), 128, kPrefillFlashOptSmemBytes, stream>>>(
                d_Q, d_kv_cur, d_ring, d_prev, d_pool, d_pt, d_topk, d_topkn, d_slots, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8_ref, d_osc_ref,
                sm_scale, M, H, 0, 0, 1, 0, tc.ratio, max_pages);
        };
        auto run_opt = [&]() {
            CHECK_CUDA(launch_prefill_csa2_flash_attn_opt(
                d_Q, d_kv_cur, d_ring, d_prev, d_pool, d_pt, d_topk, d_topkn, d_slots, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8_opt, d_osc_opt,
                sm_scale, M, H, 0, 0, 1, 0, tc.ratio, max_pages, stream));
        };

        double b_us = bench_cold_us(d_flush, flush_u4, stream, run_base);
        double o_us = bench_cold_us(d_flush, flush_u4, stream, run_opt);
        uint64_t diffs = count_byte_diffs(d_ofp8_ref, d_ofp8_opt, static_cast<size_t>(M) * H * D, stream)
                       + count_byte_diffs(d_osc_ref, d_osc_opt, static_cast<size_t>(M) * H * 16u, stream);
        double kv_per_q = (tc.ratio > 0) ? 640.0 : 128.0;
        double flops = 4.0 * static_cast<double>(M) * H * kv_per_q * D;
        print_row(tc.label, b_us, o_us, flops, tc.n20, tc.n40, diffs, tc.count_in_primary ? &tot : nullptr);
        if (!tc.count_in_primary) tot.total_diffs += diffs;

        cudaFree(d_Q); cudaFree(d_kv_cur); cudaFree(d_ring); cudaFree(d_prev); cudaFree(d_pt);
        cudaFree(d_topk); cudaFree(d_topkn); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_pool);
        cudaFree(d_ofp8_ref); cudaFree(d_osc_ref); cudaFree(d_ofp8_opt); cudaFree(d_osc_opt);
        cudaFree(d_sink); cudaFree(d_freqs);
    }

    std::printf("-------------------------------------------------------------------------------------------------------------------\n");
    std::printf("%-30s | %8s | %8s | %7s | %7s | %+8.2f | %+8.2f | %llu %s\n",
                (M == 4096) ? "FLASH SUBTOTAL (S=4K primary)" : "FLASH SUBTOTAL (S=64K primary)",
                "-", "-", "-", "-", tot.d20_ms, tot.d40_ms,
                static_cast<unsigned long long>(tot.total_diffs), tot.total_diffs == 0 ? "ALL EXACT" : "FAIL!");
    return tot;
}

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const size_t flush_bytes = 48ULL * 1024ULL * 1024ULL;
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    const size_t flush_u4 = flush_bytes / sizeof(uint4);

    Totals g4 = bench_gemm_crusher(4096, d_flush, flush_u4, stream);
    Totals f4 = bench_flash_attn_crusher(4096, d_flush, flush_u4, stream);
    Totals g8 = bench_gemm_crusher(8192, d_flush, flush_u4, stream);
    Totals f8 = bench_flash_attn_crusher(8192, d_flush, flush_u4, stream);

    const uint64_t all_diffs = g4.total_diffs + f4.total_diffs + g8.total_diffs + f8.total_diffs;
    std::printf("\n===================================================================================================================\n");
    std::printf("PASS 13D GRAND SUMMARY (0-ULP BIT-EXACT, Cold L2 = 48 MiB on GB10 sm_121a)\n");
    std::printf("  M=4096 (M_sp=1024, S=4K):  20L delta = %+7.2f ms | 40L delta = %+7.2f ms | diffs = %llu\n",
                g4.d20_ms + f4.d20_ms, g4.d40_ms + f4.d40_ms, static_cast<unsigned long long>(g4.total_diffs + f4.total_diffs));
    std::printf("  M=8192 (M_sp=2048, S=64K): 20L delta = %+7.2f ms | 40L delta = %+7.2f ms | diffs = %llu\n",
                g8.d20_ms + f8.d20_ms, g8.d40_ms + f8.d40_ms, static_cast<unsigned long long>(g8.total_diffs + f8.total_diffs));
    std::printf("===================================================================================================================\n");

    baseline::ds41_prefill_cublaslt_clear_stream(stream);
    cudaFree(d_flush);
    cudaStreamDestroy(stream);
    return (all_diffs == 0) ? 0 : 1;
}

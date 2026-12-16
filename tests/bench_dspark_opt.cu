// ============================================================================
// tests/bench_dspark_opt.cu — Pass 14C Standalone GB10 Benchmark & 0-ULP
//   Bit-Exact Parity Suite for DSpark INT8/INT4 Proposal Head & Coalesced
//   Batched Markov+Argmax Rollout (`include/ds41_dspark_int8_head.cuh`)
//
// Builds standalone on GB10 (`sm_121a`):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -Iinclude tests/bench_dspark_opt.cu -o bench_dspark_opt
// ============================================================================

#include "ds41_dspark_int8_head.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define REQ_CHECK(cond, msg)                                                                   \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================================
// Verbatim pre-Pass-14C baseline kernels for A/B 0-ULP parity & benchmarking
// ============================================================================
namespace baseline_p14c {

using ds41::runtime::dspark_int8::DsparkInt4HeadView;
using ds41::runtime::dspark_int8::DsparkStepOut;
using ds41::runtime::dspark_int8::evict_first_pol;
using ds41::runtime::dspark_int8::ld_u4_evict;
using ds41::runtime::dspark_int8::mma_m16n8k16_bf16;
using ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2;
using ds41::runtime::dspark_int8::float_to_ordered_int;
using ds41::runtime::dspark_int8::ordered_int_to_float;
using ds41::runtime::dspark_int8::philox_gumbel_f64_update_pruned;

template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(128, 4)
void dspark_int4_head_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_int4,
    const uint8_t* __restrict__ group_amax,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int n    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (n >= N) return;

    const int n32 = K >> 5;
    const int n8  = K >> 3;
    const uint4* w_u4   = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(n) * (K >> 1));
    const uint8_t* g_sc = group_amax + static_cast<size_t>(n) * n32;
    const uint4* x_u4   = reinterpret_cast<const uint4*>(X);
    const uint64_t ef   = evict_first_pol();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    auto dot8_i4 = [&](uint32_t w32, int col8, float gdot[M_FIXED]) {
        const float wf0 = static_cast<float>(static_cast<int>(w32 & 0xFu) - 8);
        const float wf1 = static_cast<float>(static_cast<int>((w32 >> 4) & 0xFu) - 8);
        const float wf2 = static_cast<float>(static_cast<int>((w32 >> 8) & 0xFu) - 8);
        const float wf3 = static_cast<float>(static_cast<int>((w32 >> 12) & 0xFu) - 8);
        const float wf4 = static_cast<float>(static_cast<int>((w32 >> 16) & 0xFu) - 8);
        const float wf5 = static_cast<float>(static_cast<int>((w32 >> 20) & 0xFu) - 8);
        const float wf6 = static_cast<float>(static_cast<int>((w32 >> 24) & 0xFu) - 8);
        const float wf7 = static_cast<float>(static_cast<int>((w32 >> 28) & 0xFu) - 8);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * n8 + col8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                const float d = fmaf(wf0, f0.x, fmaf(wf1, f0.y,
                                fmaf(wf2, f1.x, fmaf(wf3, f1.y,
                                fmaf(wf4, f2.x, fmaf(wf5, f2.y,
                                fmaf(wf6, f3.x, wf7 * f3.y)))))));
                gdot[m] += d;
            }
        }
    };

    if (lane < n32) {
        uint4 wq = ld_u4_evict(w_u4 + lane, ef);
        uint8_t am = __ldg(g_sc + lane);
        for (int g = lane; g < n32; g += 32) {
            uint4 wq_next = make_uint4(0u, 0u, 0u, 0u);
            uint8_t am_next = 0u;
            if (g + 32 < n32) {
                wq_next = ld_u4_evict(w_u4 + g + 32, ef);
                am_next = __ldg(g_sc + g + 32);
            }
            float gdot[M_FIXED];
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) gdot[m] = 0.0f;
            const int col8 = g << 2;
            dot8_i4(wq.x, col8 + 0, gdot);
            dot8_i4(wq.y, col8 + 1, gdot);
            dot8_i4(wq.z, col8 + 2, gdot);
            dot8_i4(wq.w, col8 + 3, gdot);
            const float am_f = static_cast<float>(am);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (EXACT_M || m < M) {
                    acc[m] = fmaf(am_f, gdot[m], acc[m]);
                }
            }
            wq = wq_next;
            am = am_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            acc[m] = v;
        }
    }

    if (lane == 0) {
        const float sc = __ldg(row_scale + n) * (1.0f / 7.0f);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                Y[static_cast<size_t>(m) * N + n] = acc[m] * sc;
            }
        }
    }
}

inline bool launch_dspark_int4_head(
    const __nv_bfloat16* d_x, const DsparkInt4HeadView& h4,
    float* d_y, int M, int N, int K, cudaStream_t stream
) {
    if (!d_x || !h4.valid() || !d_y || M <= 0 || M > 8 || N <= 0 || K <= 0 ||
        h4.vocab_local != N || h4.hidden_size != K || ((K & 31) != 0)) {
        return false;
    }
    const dim3 grid((N + 3) / 4, 1);
    const dim3 block(32, 4);
    if (M == 5) {
        dspark_int4_head_gemv_kernel<5, true><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M == 7) {
        dspark_int4_head_gemv_kernel<7, true><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M == 1) {
        dspark_int4_head_gemv_kernel<1, true><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 4) {
        dspark_int4_head_gemv_kernel<4, false><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else {
        dspark_int4_head_gemv_kernel<8, false><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    }
    return true;
}

template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(128, 8)
void dspark_int8_head_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_int8,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int n    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (n >= N) return;

    const int n16 = K >> 4;
    const int n8  = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(n) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = evict_first_pol();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    auto dot8 = [&](uint32_t w_lo, uint32_t w_hi, int col8) {
        const float wf0 = static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu));
        const float wf1 = static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu));
        const float wf2 = static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu));
        const float wf3 = static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu));
        const float wf4 = static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu));
        const float wf5 = static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu));
        const float wf6 = static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu));
        const float wf7 = static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu));
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * n8 + col8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                const float d = fmaf(wf0, f0.x, fmaf(wf1, f0.y,
                                fmaf(wf2, f1.x, fmaf(wf3, f1.y,
                                fmaf(wf4, f2.x, fmaf(wf5, f2.y,
                                fmaf(wf6, f3.x, wf7 * f3.y)))))));
                acc[m] += d;
            }
        }
    };

    if (lane < n16) {
        uint4 wq = ld_u4_evict(w_u4 + lane, ef);
        for (int i = lane; i < n16; i += 32) {
            uint4 wq_next = make_uint4(0u, 0u, 0u, 0u);
            if (i + 32 < n16) {
                wq_next = ld_u4_evict(w_u4 + i + 32, ef);
            }
            const int col8 = i << 1;
            dot8(wq.x, wq.y, col8);
            dot8(wq.z, wq.w, col8 + 1);
            wq = wq_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            acc[m] = v;
        }
    }

    if (lane == 0) {
        const float sc = __ldg(row_scale + n);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                Y[static_cast<size_t>(m) * N + n] = acc[m] * sc;
            }
        }
    }
}

template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(256, 2)
void dspark_int8_head_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_int8,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int WM_SUB = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || n_cta >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[M_TILE][8];
    __shared__ __align__(16) uint4 smB[N_TILE][8];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;
        }
    }

    const int w_r = tid >> 2;
    const int w_c = tid & 3;
    const int gn  = n_cta + w_r;
    const uint4* w_row_u4 = (gn < N)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn) * K)
        : nullptr;
    const uint64_t ef = evict_first_pol();

    const int n_steps = K >> 6;
    const int n8_row  = K >> 3;
    uint4 w_cur = (n_steps > 0 && w_row_u4)
        ? ld_u4_evict(w_row_u4 + w_c, ef)
        : make_uint4(0u, 0u, 0u, 0u);

    for (int s = 0; s < n_steps; ++s) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += 256) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gm = m_cta + r;
            const uint4 xv = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X) + static_cast<size_t>(gm) * n8_row + s * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[r][c ^ (r & 7)] = xv;
        }
        uint4 b_u0, b_u1;
        unpack_i8x16_to_bf16_u4x2(w_cur, b_u0, b_u1);
        smB[w_r][(w_c * 2 + 0) ^ (w_r & 7)] = b_u0;
        smB[w_r][(w_c * 2 + 1) ^ (w_r & 7)] = b_u1;
        __syncthreads();

        uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1 < n_steps && w_row_u4) {
            w_next = ld_u4_evict(w_row_u4 + (s + 1) * 4 + w_c, ef);
        }

        if (m_cta + wm < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c0 = ks * 2;
                const int c1 = ks * 2 + 1;
                uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        const int r0 = wm + mi * 16 + g;
                        const int r1 = r0 + 8;
                        a0[mi] = reinterpret_cast<const uint32_t*>(&smA[r0][c0 ^ (r0 & 7)])[t];
                        a1[mi] = reinterpret_cast<const uint32_t*>(&smA[r1][c0 ^ (r1 & 7)])[t];
                        a2[mi] = reinterpret_cast<const uint32_t*>(&smA[r0][c1 ^ (r0 & 7)])[t];
                        a3[mi] = reinterpret_cast<const uint32_t*>(&smA[r1][c1 ^ (r1 & 7)])[t];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < WN_SUB; ++ni) {
                    const int col = wn + ni * 8 + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[col][c0 ^ (col & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[col][c1 ^ (col & 7)])[t];
                    #pragma unroll
                    for (int mi = 0; mi < WM_SUB; ++mi) {
                        if (m_cta + wm + mi * 16 < M) {
                            mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                              a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
        w_cur = w_next;
    }

    if (m_cta + wm >= M) return;
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const float sc0 = (c0 < N) ? __ldg(row_scale + c0) : 0.0f;
        const float sc1 = (c0 + 1 < N) ? __ldg(row_scale + c0 + 1) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                if (c0 < N)     Y[static_cast<size_t>(gr0) * N + c0]     = d0[mi][ni] * sc0;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr0) * N + c0 + 1] = d1[mi][ni] * sc1;
            }
            if (gr1 < M) {
                if (c0 < N)     Y[static_cast<size_t>(gr1) * N + c0]     = d2[mi][ni] * sc0;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr1) * N + c0 + 1] = d3[mi][ni] * sc1;
            }
        }
    }
}

inline bool launch_dspark_int8_head(
    const __nv_bfloat16* d_x, const int8_t* d_w_int8, const float* d_row_scale,
    float* d_y, int M, int N, int K, cudaStream_t stream
) {
    if (!d_x || !d_w_int8 || !d_row_scale || !d_y || M <= 0 || N <= 0 || K <= 0 || ((K & 63) != 0)) {
        return false;
    }
    if (M <= 8) {
        const dim3 grid((N + 3) / 4, 1);
        const dim3 block(32, 4);
        if (M == 5)      dspark_int8_head_gemv_kernel<5, true><<<grid, block, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
        else if (M == 7) dspark_int8_head_gemv_kernel<7, true><<<grid, block, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
        else if (M == 1) dspark_int8_head_gemv_kernel<1, true><<<grid, block, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
        else if (M <= 4) dspark_int8_head_gemv_kernel<4, false><<<grid, block, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
        else             dspark_int8_head_gemv_kernel<8, false><<<grid, block, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
        return true;
    }
    if (M <= 16) {
        dspark_int8_head_mma_kernel<16, 64, 1, 8><<<dim3((N + 63) / 64, 1), 256, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
    } else if (M <= 32) {
        dspark_int8_head_mma_kernel<32, 64, 2, 4><<<dim3((N + 63) / 64, 1), 256, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
    } else if (M <= 64) {
        dspark_int8_head_mma_kernel<64, 64, 2, 4><<<dim3((N + 63) / 64, 1), 256, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
    } else {
        dspark_int8_head_mma_kernel<128, 64, 4, 2><<<dim3((N + 63) / 64, (M + 127) / 128), 256, 0, stream>>>(d_x, d_w_int8, d_row_scale, d_y, M, N, K);
    }
    return true;
}

template <int BC_TILE>
__global__ void dspark_markov_argmax_batched_part_kernel(
    const float* __restrict__ base_logits,
    const int32_t* __restrict__ prev_toks,
    const __nv_bfloat16* __restrict__ mk_embed, int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,  int mk_head_rows,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    double gcouple,
    double* __restrict__ part_scores,
    int32_t* __restrict__ part_ids,
    float* __restrict__ draft_logits_out,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f, float mk_scale = 1.0f
) {
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   sm_emb[BC_TILE][256];
    __shared__ float   sm_mk[8][BC_TILE];
    __shared__ double  sm_s[8][BC_TILE];
    __shared__ int32_t sm_id[8][BC_TILE];
    __shared__ int     sm_cta_ord[BC_TILE];
    __shared__ uint8_t sm_valid[BC_TILE];

    if (tid < bc_cur) {
        const int ptok = prev_toks[b_tile + tid];
        sm_valid[tid] = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= 256) ? 1u : 0u;
        sm_cta_ord[tid] = float_to_ordered_int(-3.4e38f);
    }
    __syncthreads();
    for (int bi = 0; bi < bc_cur; ++bi) {
        if (tid < D_mk) {
            const int ptok = prev_toks[b_tile + bi];
            sm_emb[bi][tid] = sm_valid[bi]
                ? __bfloat162float(__ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid))
                : 0.0f;
        }
    }
    __syncthreads();

    const bool my_bi_active = (lane < bc_cur);
    const int my_bi = my_bi_active ? (b_tile + lane) : b_tile;
    const float my_temp = (my_bi_active && temps) ? __ldg(temps + my_bi) : 0.0f;
    const bool my_greedy = (!isfinite(my_temp) || my_temp <= 0.0f || gcouple <= 0.0);
    const double my_inv_t = my_greedy ? 1.0 : (1.0 / static_cast<double>(my_temp));
    const float  my_inv_t_f = static_cast<float>(my_inv_t);
    const float  gcouple_f  = static_cast<float>(gcouple);
    const uint64_t my_seed = (my_bi_active && seeds) ? __ldg(seeds + my_bi) : 0ULL;
    const uint64_t my_pos  = (my_bi_active && seq_pos_base)
        ? (__ldg(seq_pos_base + my_bi) + static_cast<uint64_t>(j))
        : static_cast<uint64_t>(j);
    const size_t my_row_off = static_cast<size_t>(my_bi * K + j) * V_local;
    const float* my_row = base_logits + my_row_off;
    float* my_out_row = draft_logits_out ? (draft_logits_out + my_row_off) : nullptr;

    double lane_best_s = -1e300;
    int32_t lane_best_id = vocab_off;

    const int n8 = D_mk >> 3;
    const int stride = n_ctas * 8;
    for (int v = cta * 8 + wid; v < V_local; v += stride) {
        const int gid = vocab_off + v;
        float dot[BC_TILE];
        #pragma unroll
        for (int bi = 0; bi < BC_TILE; ++bi) dot[bi] = 0.0f;

        if (gid < mk_head_rows) {
            const uint4* hd4 = reinterpret_cast<const uint4*>(
                mk_head + static_cast<size_t>(gid) * D_mk);
            for (int d8 = lane; d8 < n8; d8 += 32) {
                const uint4 hv = __ldg(hd4 + d8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
                const int base = d8 << 3;
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) {
                    if (bi < bc_cur && sm_valid[bi]) {
                        dot[bi] = fmaf(sm_emb[bi][base + 0], f0.x, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 1], f0.y, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 2], f1.x, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 3], f1.y, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 4], f2.x, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 5], f2.y, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 6], f3.x, dot[bi]);
                        dot[bi] = fmaf(sm_emb[bi][base + 7], f3.y, dot[bi]);
                    }
                }
            }
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                if (bi < bc_cur) {
                    float val = dot[bi];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
                    }
                    if (lane == 0) sm_mk[wid][bi] = val;
                }
            }
        } else if (lane < bc_cur) {
            sm_mk[wid][lane] = 0.0f;
        }
        __syncwarp();

        if (my_bi_active) {
            const float base_v = __ldg(my_row + v);
            const float mk_v   = sm_mk[wid][lane];
            const float lv = (base_scale == 1.0f && mk_scale == 1.0f)
                ? (base_v + mk_v)
                : fmaf(base_v, base_scale, mk_v * mk_scale);
            if (my_out_row != nullptr) {
                my_out_row[v] = lv;
            }
            if (my_greedy) {
                const double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
                if (l > lane_best_s || (l == lane_best_s && gid < lane_best_id)) {
                    lane_best_s = l;
                    lane_best_id = gid;
                }
            } else {
                philox_gumbel_f64_update_pruned(
                    my_seed, my_pos, static_cast<uint32_t>(gid),
                    lv, my_inv_t, my_inv_t_f, gcouple, gcouple_f,
                    &sm_cta_ord[lane], lane_best_s, lane_best_id);
            }
        }
        __syncwarp();
    }

    if (my_bi_active) {
        sm_s[wid][lane] = lane_best_s;
        sm_id[wid][lane] = lane_best_id;
    }
    __syncthreads();

    if (tid < bc_cur) {
        double bs = sm_s[0][tid];
        int32_t bid = sm_id[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_s[w][tid] > bs || (sm_s[w][tid] == bs && sm_id[w][tid] < bid)) {
                bs = sm_s[w][tid];
                bid = sm_id[w][tid];
            }
        }
        part_scores[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = bs;
        part_ids[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = bid;
    }
}

inline void launch_dspark_markov_argmax_batched(
    const float* d_base_logits, const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const uint64_t* d_seeds, const uint64_t* d_seq_pos_base, const float* d_temps,
    double gcouple, double* d_part_s, int32_t* d_part_id,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream, float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f, float mk_scale = 1.0f
) {
    if (bc == 1) {
        dspark_markov_argmax_batched_part_kernel<1><<<dim3(n_ctas, 1), 256, 0, stream>>>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
            d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale);
    } else if (bc <= 4) {
        dspark_markov_argmax_batched_part_kernel<4><<<dim3(n_ctas, 1), 256, 0, stream>>>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
            d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale);
    } else {
        const int y_tiles = (bc + 15) / 16;
        dspark_markov_argmax_batched_part_kernel<16><<<dim3(n_ctas, y_tiles), 256, 0, stream>>>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
            d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale);
    }
}

} // namespace baseline_p14c

// ============================================================================
// Read-Only L2 Cache Scrub Kernel (64 MiB > 24 MiB GB10 L2) for True Cold-L2
// Timing WITHOUT contaminating timed kernels with 24 MiB of dirty writebacks!
// ============================================================================
__global__ void l2_scrub_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t salt, uint32_t* __restrict__ sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = salt;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = __ldg(buf + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu && tid == 0) {
        *sink = acc;
    }
}

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static double median_us(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    using namespace ds41::runtime::dspark_int8;

    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    const int sm_count = prop.multiProcessorCount;
    const int n_ctas = std::min(64, std::max(1, sm_count));
    std::printf("[INFO] Device: %s (sm_%d%d, SMs=%d, L2=%.1f MiB, n_ctas=%d)\n",
                prop.name, prop.major, prop.minor, sm_count,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), n_ctas);

    // Production TP4 DSpark dimensions
    constexpr int V_local = 32320;
    constexpr int H       = 5120;
    constexpr int D_mk    = 256;
    constexpr int MAX_M   = 160;
    constexpr int MAX_B   = 20;
    constexpr int MAX_K   = 7;

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // L2 scrub buffer: 64 MiB (2.67x GB10 24 MiB L2)
    constexpr size_t kScrubBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr size_t kScrubU4    = kScrubBytes / sizeof(uint4);
    uint4* d_scrub = nullptr;
    uint32_t* d_scrub_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scrub, kScrubBytes));
    CHECK_CUDA(cudaMalloc(&d_scrub_sink, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_scrub, 0x5A, kScrubBytes));
    CHECK_CUDA(cudaMemset(d_scrub_sink, 0, sizeof(uint32_t)));
    uint32_t scrub_salt = 1u;
    auto flush_l2 = [&]() {
        l2_scrub_kernel<<<sm_count * 4, 256, 0, stream>>>(d_scrub, kScrubU4, scrub_salt++, d_scrub_sink);
    };

    // Allocate synthetic realistic test tensors
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * H);
    std::vector<int8_t>        h_w8(static_cast<size_t>(V_local) * H);
    std::vector<float>         h_rscale(V_local);
    std::vector<__nv_bfloat16> h_mk_emb(static_cast<size_t>(2048) * D_mk);
    std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(V_local + 1024) * D_mk);
    std::vector<float>         h_base_logits(static_cast<size_t>(MAX_B * MAX_K) * V_local);

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2bfloat16(rand_uniform(rng, -2.5f, 2.5f));
    }
    for (size_t i = 0; i < h_w8.size(); ++i) {
        int v = static_cast<int>(xorshift32(rng) % 255u) - 127;
        h_w8[i] = static_cast<int8_t>(v);
    }
    for (int i = 0; i < V_local; ++i) {
        h_rscale[i] = rand_uniform(rng, 0.0005f, 0.015f);
    }
    for (size_t i = 0; i < h_mk_emb.size(); ++i) {
        h_mk_emb[i] = __float2bfloat16(rand_uniform(rng, -1.5f, 1.5f));
    }
    for (size_t i = 0; i < h_mk_head.size(); ++i) {
        h_mk_head[i] = __float2bfloat16(rand_uniform(rng, -1.2f, 1.2f));
    }
    for (size_t i = 0; i < h_base_logits.size(); ++i) {
        h_base_logits[i] = rand_uniform(rng, -12.0f, 12.0f);
    }
    // Inject deliberate ties & extreme logits to stress tie-breaking and edge cases
    for (int r = 0; r < MAX_B * MAX_K; ++r) {
        const size_t off = static_cast<size_t>(r) * V_local;
        h_base_logits[off + 17] = 14.25f;
        h_base_logits[off + 999] = 14.25f;
        h_base_logits[off + V_local - 1] = -INFINITY;
    }

    __nv_bfloat16* d_x = nullptr;
    int8_t* d_w8 = nullptr;
    float* d_rscale = nullptr;
    uint8_t* d_w4 = nullptr;
    uint8_t* d_amax4 = nullptr;
    float* d_y_ref = nullptr;
    float* d_y_opt = nullptr;
    __nv_bfloat16* d_mk_emb = nullptr;
    __nv_bfloat16* d_mk_head = nullptr;
    float* d_base_logits = nullptr;
    float* d_draft_ref = nullptr;
    float* d_draft_opt = nullptr;
    int32_t* d_prev_toks = nullptr;
    uint64_t* d_seeds = nullptr;
    uint64_t* d_spos = nullptr;
    float* d_temps = nullptr;
    double* d_part_s_ref = nullptr;
    int32_t* d_part_id_ref = nullptr;
    double* d_part_s_opt = nullptr;
    int32_t* d_part_id_opt = nullptr;
    DsparkStepOut* d_pack_ref = nullptr;
    DsparkStepOut* d_pack_opt = nullptr;

    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w8, h_w8.size() * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_rscale, h_rscale.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w4, static_cast<size_t>(V_local) * (H / 2)));
    CHECK_CUDA(cudaMalloc(&d_amax4, static_cast<size_t>(V_local) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(MAX_M) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_opt, static_cast<size_t>(MAX_M) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mk_emb, h_mk_emb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mk_head, h_mk_head.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_base_logits, h_base_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_draft_ref, h_base_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_draft_opt, h_base_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prev_toks, MAX_B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seeds, MAX_B * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_spos, MAX_B * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_temps, MAX_B * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_s_ref, static_cast<size_t>(MAX_B) * n_ctas * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_part_id_ref, static_cast<size_t>(MAX_B) * n_ctas * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_part_s_opt, static_cast<size_t>(MAX_B) * n_ctas * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_part_id_opt, static_cast<size_t>(MAX_B) * n_ctas * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pack_ref, static_cast<size_t>(MAX_B * MAX_K) * sizeof(DsparkStepOut)));
    CHECK_CUDA(cudaMalloc(&d_pack_opt, static_cast<size_t>(MAX_B * MAX_K) * sizeof(DsparkStepOut)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w8, h_w8.data(), h_w8.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rscale, h_rscale.data(), h_rscale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mk_emb, h_mk_emb.data(), h_mk_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mk_head, h_mk_head.data(), h_mk_head.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_base_logits, h_base_logits.data(), h_base_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    dspark_int4_build_from_int8_kernel<><<<V_local, 256, 0, stream>>>(d_w8, d_w4, d_amax4, V_local, H);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    DsparkInt4HeadView h4{};
    h4.w_int4 = d_w4;
    h4.group_amax = d_amax4;
    h4.row_scale = d_rscale;
    h4.vocab_local = V_local;
    h4.hidden_size = H;

    // ========================================================================
    // PART 1: 0-ULP / EXACT PARITY TESTS
    // ========================================================================
    std::printf("\n=== PART 1: PARITY TESTS (Baseline vs Optimized) ===\n");

    // 1A. INT4 Head Parity (M = 1..8)
    for (int M : {1, 2, 4, 5, 6, 7, 8}) {
        const size_t cnt = static_cast<size_t>(M) * V_local;
        CHECK_CUDA(cudaMemsetAsync(d_y_ref, 0, cnt * sizeof(float), stream));
        CHECK_CUDA(cudaMemsetAsync(d_y_opt, 0, cnt * sizeof(float), stream));
        REQ_CHECK(baseline_p14c::launch_dspark_int4_head(d_x, h4, d_y_ref, M, V_local, H, stream), "base int4");
        REQ_CHECK(launch_dspark_int4_head(d_x, h4, d_y_opt, M, V_local, H, stream), "opt int4");
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> href(cnt), hopt(cnt);
        CHECK_CUDA(cudaMemcpy(href.data(), d_y_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hopt.data(), d_y_opt, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        double max_ref = 0.0;
        size_t bit_diffs = 0;
        int top1_diffs = 0;
        for (int m = 0; m < M; ++m) {
            int ar = 0, ao = 0;
            float br = -1e30f, bo = -1e30f;
            for (int v = 0; v < V_local; ++v) {
                const size_t idx = static_cast<size_t>(m) * V_local + v;
                if (std::memcmp(&href[idx], &hopt[idx], 4) != 0) ++bit_diffs;
                max_ref = std::max(max_ref, std::fabs(static_cast<double>(href[idx])));
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(href[idx]) - static_cast<double>(hopt[idx])));
                if (href[idx] > br) { br = href[idx]; ar = v; }
                if (hopt[idx] > bo) { bo = hopt[idx]; ao = v; }
            }
            if (ar != ao) ++top1_diffs;
        }
        const double max_rel = max_abs / (max_ref + 1e-9);
        std::printf("  [INT4 Head] M=%3d: max_abs=%.3e (rel=%.3e), bit_diffs=%zu / %zu, top1_diffs=%d/%d\n",
                    M, max_abs, max_rel, bit_diffs, cnt, top1_diffs, M);
        REQ_CHECK(max_rel <= 1e-5 && top1_diffs == 0, "INT4 Head parity failed");
    }

    // 1B. INT8 Head Parity (M = 1..160 + non-aligned N)
    for (int M : {1, 2, 4, 5, 6, 7, 8, 10, 15, 16, 20, 32, 35, 40, 48, 64, 80, 96, 112, 128, 160}) {
        const size_t cnt = static_cast<size_t>(M) * V_local;
        CHECK_CUDA(cudaMemsetAsync(d_y_ref, 0, cnt * sizeof(float), stream));
        CHECK_CUDA(cudaMemsetAsync(d_y_opt, 0, cnt * sizeof(float), stream));
        REQ_CHECK(baseline_p14c::launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_ref, M, V_local, H, stream), "base int8");
        REQ_CHECK(launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_opt, M, V_local, H, stream), "opt int8");
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> href(cnt), hopt(cnt);
        CHECK_CUDA(cudaMemcpy(href.data(), d_y_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hopt.data(), d_y_opt, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        size_t bit_diffs = 0;
        int top1_diffs = 0;
        for (int m = 0; m < M; ++m) {
            int ar = 0, ao = 0;
            float br = -1e30f, bo = -1e30f;
            for (int v = 0; v < V_local; ++v) {
                const float r = href[static_cast<size_t>(m) * V_local + v];
                const float o = hopt[static_cast<size_t>(m) * V_local + v];
                REQ_CHECK(std::isfinite(o), "non-finite opt int8 logit");
                if (std::memcmp(&r, &o, 4) != 0) ++bit_diffs;
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(r) - static_cast<double>(o)));
                if (r > br) { br = r; ar = v; }
                if (o > bo) { bo = o; ao = v; }
            }
            if (ar != ao) ++top1_diffs;
        }
        std::printf("  [INT8 Head] M=%3d: max_abs=%.3e, bit_diffs=%zu, top1_diffs=%d/%d\n",
                    M, max_abs, bit_diffs, top1_diffs, M);
        REQ_CHECK(max_abs <= 1e-5, "INT8 Head max_abs > 1e-5");
        REQ_CHECK(top1_diffs == 0, "INT8 Head top1_diffs != 0");
    }

    // Also test non-multiple-of-64 N edge case (N = 32317, M = 80 and M = 5)
    for (int M : {5, 80}) {
        const int N_odd = 32317;
        const size_t cnt = static_cast<size_t>(M) * N_odd;
        REQ_CHECK(baseline_p14c::launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_ref, M, N_odd, H, stream), "base odd");
        REQ_CHECK(launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_opt, M, N_odd, H, stream), "opt odd");
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> href(cnt), hopt(cnt);
        CHECK_CUDA(cudaMemcpy(href.data(), d_y_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hopt.data(), d_y_opt, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (size_t i = 0; i < cnt; ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(href[i]) - static_cast<double>(hopt[i])));
        }
        std::printf("  [INT8 Head N=%d] M=%3d: max_abs=%.3e\n", N_odd, M, max_abs);
        REQ_CHECK(max_abs <= 1e-5, "INT8 Head odd N max_abs > 1e-5");
    }

    // 1C. Markov + Argmax Batched 0-ULP Parity across B, K, T, gcouple, scales, save_draft_logits!
    struct MkCfg {
        int B;
        int K;
        float temp_mode; // 0.0, 1.0, or -1.0 (mixed)
        double gcouple;
        float base_scale;
        float mk_scale;
        bool save_logits;
        int vocab_off;
        int mk_head_rows;
        int d_mk;
    };
    std::vector<MkCfg> mk_tests;
    for (int B : {1, 2, 4, 8, 16}) {
        for (int K : {1, 5, 7}) {
            mk_tests.push_back({B, K, 0.0f, 1.0,  1.0f, 1.0f, false, 0, V_local, D_mk});
            mk_tests.push_back({B, K, 1.0f, 0.80, 1.0f, 1.0f, false, 0, V_local, D_mk});
            mk_tests.push_back({B, K, 1.0f, 1.0,  1.0f, 1.0f, false, 0, V_local, D_mk});
        }
    }
    // Extra edge cases: mixed temps, non-unit scales, save_draft_logits, odd B, truncated mk_head_rows, D_mk=128
    mk_tests.push_back({16, 5, -1.0f, 0.80, 0.85f, 0.35f, true,  0, V_local, D_mk});
    mk_tests.push_back({4,  5,  1.0f, 0.80, 0.90f, 0.50f, true,  0, V_local - 13, D_mk});
    mk_tests.push_back({1,  7,  1.0f, 1.00, 1.0f,  1.0f,  true,  0, V_local, D_mk});
    mk_tests.push_back({17, 5, -1.0f, 0.80, 1.0f,  1.0f,  false, 0, V_local, D_mk});
    mk_tests.push_back({7,  5,  1.0f, 0.80, 1.0f,  1.0f,  true,  0, V_local, 128});

    int mk_pass_count = 0;
    for (const auto& tc : mk_tests) {
        std::vector<int32_t> h_prev(tc.B);
        std::vector<uint64_t> h_seeds(tc.B), h_spos(tc.B);
        std::vector<float> h_temps(tc.B);
        for (int b = 0; b < tc.B; ++b) {
            h_prev[b] = (b == 3 && tc.B > 4) ? -1 : ((b * 137 + 19) % 2048);
            h_seeds[b] = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(b + 1) * 0xBF58476D1CE4E5B9ULL);
            h_spos[b]  = 128ULL + static_cast<uint64_t>(b * 37);
            if (tc.temp_mode < 0.0f) {
                h_temps[b] = (b % 3 == 0) ? 0.0f : ((b % 3 == 1) ? 0.7f : 1.0f);
            } else {
                h_temps[b] = tc.temp_mode;
            }
        }
        CHECK_CUDA(cudaMemcpy(d_prev_toks, h_prev.data(), tc.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seeds, h_seeds.data(), tc.B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_spos, h_spos.data(), tc.B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_temps, h_temps.data(), tc.B * sizeof(float), cudaMemcpyHostToDevice));

        float* d_out_ref = tc.save_logits ? d_draft_ref : nullptr;
        float* d_out_opt = tc.save_logits ? d_draft_opt : nullptr;
        if (tc.save_logits) {
            const size_t bytes = static_cast<size_t>(tc.B * tc.K) * V_local * sizeof(float);
            CHECK_CUDA(cudaMemsetAsync(d_draft_ref, 0, bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_draft_opt, 0, bytes, stream));
        }

        for (int j = 0; j < tc.K; ++j) {
            baseline_p14c::launch_dspark_markov_argmax_batched(
                d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, tc.mk_head_rows,
                d_seeds, d_spos, d_temps, tc.gcouple, d_part_s_ref, d_part_id_ref,
                tc.B, tc.K, j, V_local, tc.vocab_off, tc.d_mk, n_ctas, stream,
                d_out_ref, tc.base_scale, tc.mk_scale);
            dspark_argmax_final_pack_kernel<><<<tc.B, 64, 0, stream>>>(
                d_part_s_ref, d_part_id_ref, nullptr, d_pack_ref, nullptr, tc.B, n_ctas, j * tc.B);

            launch_dspark_markov_argmax_batched(
                d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, tc.mk_head_rows,
                d_seeds, d_spos, d_temps, tc.gcouple, d_part_s_opt, d_part_id_opt,
                tc.B, tc.K, j, V_local, tc.vocab_off, tc.d_mk, n_ctas, stream,
                d_out_opt, tc.base_scale, tc.mk_scale);
            dspark_argmax_final_pack_kernel<><<<tc.B, 64, 0, stream>>>(
                d_part_s_opt, d_part_id_opt, nullptr, d_pack_opt, nullptr, tc.B, n_ctas, j * tc.B);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<DsparkStepOut> h_ref_p(tc.B * tc.K), h_opt_p(tc.B * tc.K);
        CHECK_CUDA(cudaMemcpy(h_ref_p.data(), d_pack_ref, h_ref_p.size() * sizeof(DsparkStepOut), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_opt_p.data(), d_pack_opt, h_opt_p.size() * sizeof(DsparkStepOut), cudaMemcpyDeviceToHost));

        int tok_diffs = 0;
        int score_bit_diffs = 0;
        for (size_t i = 0; i < h_ref_p.size(); ++i) {
            if (h_ref_p[i].token_id != h_opt_p[i].token_id) ++tok_diffs;
            if (std::memcmp(&h_ref_p[i].score, &h_opt_p[i].score, sizeof(double)) != 0) ++score_bit_diffs;
        }
        if (tok_diffs != 0 || score_bit_diffs != 0) {
            std::fprintf(stderr, "[FAIL] Markov B=%d K=%d T=%.1f gc=%.2f sc=(%.2f,%.2f) D=%d: tok_diffs=%d score_bit_diffs=%d\n",
                         tc.B, tc.K, tc.temp_mode, tc.gcouple, tc.base_scale, tc.mk_scale, tc.d_mk, tok_diffs, score_bit_diffs);
            for (size_t i = 0; i < h_ref_p.size(); ++i) {
                if (h_ref_p[i].token_id != h_opt_p[i].token_id ||
                    std::memcmp(&h_ref_p[i].score, &h_opt_p[i].score, sizeof(double)) != 0) {
                    std::fprintf(stderr, "   idx=%zu ref=(id=%d, s=%.17g) opt=(id=%d, s=%.17g)\n",
                                 i, h_ref_p[i].token_id, h_ref_p[i].score, h_opt_p[i].token_id, h_opt_p[i].score);
                    break;
                }
            }
            std::exit(1);
        }
        if (tc.save_logits) {
            const size_t cnt = static_cast<size_t>(tc.B * tc.K) * V_local;
            std::vector<float> lr(cnt), lo(cnt);
            CHECK_CUDA(cudaMemcpy(lr.data(), d_draft_ref, cnt * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(lo.data(), d_draft_opt, cnt * sizeof(float), cudaMemcpyDeviceToHost));
            size_t ldiffs = 0;
            for (size_t i = 0; i < cnt; ++i) {
                if (std::memcmp(&lr[i], &lo[i], 4) != 0) ++ldiffs;
            }
            REQ_CHECK(ldiffs == 0, "Markov save_draft_logits not 0-ULP bit-exact!");
        }
        ++mk_pass_count;
    }
    std::printf("  [PASS] All %d Markov+Argmax configs: 0 token diffs, 0-ULP bit-exact scores & draft_logits!\n",
                mk_pass_count);

    // ========================================================================
    // PART 2: COLD-L2 GB10 MICRO-BENCHMARKS (Baseline vs Optimized)
    // ========================================================================
    std::printf("\n=== PART 2: COLD-L2 BENCHMARKS (GB10 sm_121a, V_local=%d, H=%d, D_mk=%d) ===\n",
                V_local, H, D_mk);

    constexpr int kWarmup = 5;
    constexpr int kIters  = 25;
    std::vector<cudaEvent_t> ev0(kIters), ev1(kIters);
    for (int i = 0; i < kIters; ++i) {
        CHECK_CUDA(cudaEventCreate(&ev0[i]));
        CHECK_CUDA(cudaEventCreate(&ev1[i]));
    }

    auto bench_cold_us = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarmup; ++i) {
            flush_l2();
            fn();
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < kIters; ++i) {
            flush_l2();
            CHECK_CUDA(cudaEventRecord(ev0[i], stream));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1[i], stream));
        }
        CHECK_CUDA(cudaEventSynchronize(ev1[kIters - 1]));
        std::vector<double> times(kIters);
        for (int i = 0; i < kIters; ++i) {
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[i], ev1[i]));
            times[i] = static_cast<double>(ms) * 1000.0;
        }
        return median_us(times);
    };

    // 2A. INT4 Head Cold-L2 Benchmark
    std::printf("\n--- INT4 Proposal Head (Cold-L2) ---\n");
    for (int M : {1, 5, 7, 8}) {
        const double bytes = static_cast<double>(V_local) * (H / 2 + H / 32) +
                             static_cast<double>(V_local) * 4.0 +
                             static_cast<double>(M) * H * 2.0 +
                             static_cast<double>(M) * V_local * 4.0;
        const double base_us = bench_cold_us([&]() {
            baseline_p14c::launch_dspark_int4_head(d_x, h4, d_y_ref, M, V_local, H, stream);
        });
        const double opt_us = bench_cold_us([&]() {
            launch_dspark_int4_head(d_x, h4, d_y_opt, M, V_local, H, stream);
        });
        std::printf("  INT4 M=%2d: before=%7.1f us (%5.1f GB/s) -> after=%7.1f us (%5.1f GB/s) | speedup=%.2fx (saved %+.1f us)\n",
                    M, base_us, (bytes / 1e3) / base_us, opt_us, (bytes / 1e3) / opt_us,
                    base_us / opt_us, base_us - opt_us);
    }

    // 2B. INT8 Head Cold-L2 Benchmark
    std::printf("\n--- INT8 Proposal Head (Cold-L2) ---\n");
    double head_base_us[17][8] = {};
    double head_opt_us[17][8]  = {};
    struct HeadBenchCase { int B; int K; int M; const char* tag; };
    const HeadBenchCase head_cases[] = {
        {1, 5,   5, "C1  (B=1,  K=5)"},
        {1, 7,   7, "C1  (B=1,  K=7)"},
        {2, 5,  10, "C2  (B=2,  K=5)"},
        {4, 5,  20, "C4  (B=4,  K=5)"},
        {8, 5,  40, "C8  (B=8,  K=5)"},
        {16, 5, 80, "C16 (B=16, K=5)"},
        {16, 7,112, "C16 (B=16, K=7)"},
    };
    for (const auto& hc : head_cases) {
        const double bytes = static_cast<double>(V_local) * H * 1.0 +
                             static_cast<double>(V_local) * 4.0 +
                             static_cast<double>(hc.M) * H * 2.0 +
                             static_cast<double>(hc.M) * V_local * 4.0;
        const double base_us = bench_cold_us([&]() {
            baseline_p14c::launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_ref, hc.M, V_local, H, stream);
        });
        const double opt_us = bench_cold_us([&]() {
            launch_dspark_int8_head(d_x, d_w8, d_rscale, d_y_opt, hc.M, V_local, H, stream);
        });
        if (hc.B <= 16 && hc.K <= 7) {
            head_base_us[hc.B][hc.K] = base_us;
            head_opt_us[hc.B][hc.K]  = opt_us;
        }
        std::printf("  INT8 %s M=%3d: before=%7.1f us (%5.1f GB/s) -> after=%7.1f us (%5.1f GB/s) | speedup=%.2fx (saved %+.1f us)\n",
                    hc.tag, hc.M, base_us, (bytes / 1e3) / base_us, opt_us, (bytes / 1e3) / opt_us,
                    base_us / opt_us, base_us - opt_us);
    }

    // 2C. Batched Markov + Argmax Benchmark (Cold-L2 before K-step rollout AND Cold-L2 single-step)
    std::printf("\n--- Batched Markov+Argmax Rollout (Cold-L2 before K-step rollout) ---\n");
    struct MkBenchCase { int B; int K; float temp; double gc; const char* tag; };
    const MkBenchCase mk_cases[] = {
        {1,  5, 0.0f, 1.0,  "C1  (B=1,  K=5, T=0.0)"},
        {1,  5, 1.0f, 0.80, "C1  (B=1,  K=5, T=1.0)"},
        {1,  7, 0.0f, 1.0,  "C1  (B=1,  K=7, T=0.0)"},
        {1,  7, 1.0f, 0.80, "C1  (B=1,  K=7, T=1.0)"},
        {4,  5, 0.0f, 1.0,  "C4  (B=4,  K=5, T=0.0)"},
        {4,  5, 1.0f, 0.80, "C4  (B=4,  K=5, T=1.0)"},
        {8,  5, 0.0f, 1.0,  "C8  (B=8,  K=5, T=0.0)"},
        {8,  5, 1.0f, 0.80, "C8  (B=8,  K=5, T=1.0)"},
        {16, 5, 0.0f, 1.0,  "C16 (B=16, K=5, T=0.0)"},
        {16, 5, 1.0f, 0.80, "C16 (B=16, K=5, T=1.0)"},
    };

    for (const auto& mc : mk_cases) {
        std::vector<int32_t> h_prev(mc.B);
        std::vector<uint64_t> h_seeds(mc.B), h_spos(mc.B);
        std::vector<float> h_temps(mc.B, mc.temp);
        for (int b = 0; b < mc.B; ++b) {
            h_prev[b] = (b * 97 + 11) % 2048;
            h_seeds[b] = 0xCAFEBABE12345678ULL + b;
            h_spos[b]  = 256ULL + b;
        }
        CHECK_CUDA(cudaMemcpy(d_prev_toks, h_prev.data(), mc.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seeds, h_seeds.data(), mc.B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_spos, h_spos.data(), mc.B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_temps, h_temps.data(), mc.B * sizeof(float), cudaMemcpyHostToDevice));

        // 1-step cold-L2
        const double step_bytes = static_cast<double>(V_local) * D_mk * 2.0 +
                                  static_cast<double>(mc.B) * V_local * 4.0;
        const double base_1s_us = bench_cold_us([&]() {
            baseline_p14c::launch_dspark_markov_argmax_batched(
                d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, V_local,
                d_seeds, d_spos, d_temps, mc.gc, d_part_s_ref, d_part_id_ref,
                mc.B, mc.K, 0, V_local, 0, D_mk, n_ctas, stream);
            dspark_argmax_final_pack_kernel<><<<mc.B, 64, 0, stream>>>(
                d_part_s_ref, d_part_id_ref, nullptr, d_pack_ref, nullptr, mc.B, n_ctas, 0);
        });
        const double opt_1s_us = bench_cold_us([&]() {
            launch_dspark_markov_argmax_batched(
                d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, V_local,
                d_seeds, d_spos, d_temps, mc.gc, d_part_s_opt, d_part_id_opt,
                mc.B, mc.K, 0, V_local, 0, D_mk, n_ctas, stream);
            dspark_argmax_final_pack_kernel<><<<mc.B, 64, 0, stream>>>(
                d_part_s_opt, d_part_id_opt, nullptr, d_pack_opt, nullptr, mc.B, n_ctas, 0);
        });

        // Full K-step rollout (cold L2 before j=0)
        const double base_ks_us = bench_cold_us([&]() {
            for (int j = 0; j < mc.K; ++j) {
                baseline_p14c::launch_dspark_markov_argmax_batched(
                    d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, V_local,
                    d_seeds, d_spos, d_temps, mc.gc, d_part_s_ref, d_part_id_ref,
                    mc.B, mc.K, j, V_local, 0, D_mk, n_ctas, stream);
                dspark_argmax_final_pack_kernel<><<<mc.B, 64, 0, stream>>>(
                    d_part_s_ref, d_part_id_ref, nullptr, d_pack_ref, nullptr, mc.B, n_ctas, j * mc.B);
            }
        });
        const double opt_ks_us = bench_cold_us([&]() {
            for (int j = 0; j < mc.K; ++j) {
                launch_dspark_markov_argmax_batched(
                    d_base_logits, d_prev_toks, d_mk_emb, 2048, d_mk_head, V_local,
                    d_seeds, d_spos, d_temps, mc.gc, d_part_s_opt, d_part_id_opt,
                    mc.B, mc.K, j, V_local, 0, D_mk, n_ctas, stream);
                dspark_argmax_final_pack_kernel<><<<mc.B, 64, 0, stream>>>(
                    d_part_s_opt, d_part_id_opt, nullptr, d_pack_opt, nullptr, mc.B, n_ctas, j * mc.B);
            }
        });

        std::printf("  MK %s | 1-step cold: %6.1f -> %6.1f us (%5.1f GB/s) | %d-step: %7.1f -> %7.1f us (%.2fx, saved %+.1f us)\n",
                    mc.tag, base_1s_us, opt_1s_us, (step_bytes / 1e3) / opt_1s_us,
                    mc.K, base_ks_us, opt_ks_us, base_ks_us / opt_ks_us, base_ks_us - opt_ks_us);
        if (mc.temp == 1.0f) {
            const double tot_before = head_base_us[mc.B][mc.K] + base_ks_us;
            const double tot_after  = head_opt_us[mc.B][mc.K]  + opt_ks_us;
            std::printf("     => COMBINED (INT8 Head + %d×Markov, T=1.0): %.3f ms -> %.3f ms (SAVED %.3f ms, %.2fx)\n",
                        mc.K, tot_before / 1000.0, tot_after / 1000.0,
                        (tot_before - tot_after) / 1000.0, tot_before / tot_after);
        }
    }

    for (int i = 0; i < kIters; ++i) {
        CHECK_CUDA(cudaEventDestroy(ev0[i]));
        CHECK_CUDA(cudaEventDestroy(ev1[i]));
    }
    CHECK_CUDA(cudaFree(d_scrub));
    CHECK_CUDA(cudaFree(d_scrub_sink));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_w8));
    CHECK_CUDA(cudaFree(d_rscale));
    CHECK_CUDA(cudaFree(d_w4));
    CHECK_CUDA(cudaFree(d_amax4));
    CHECK_CUDA(cudaFree(d_y_ref));
    CHECK_CUDA(cudaFree(d_y_opt));
    CHECK_CUDA(cudaFree(d_mk_emb));
    CHECK_CUDA(cudaFree(d_mk_head));
    CHECK_CUDA(cudaFree(d_base_logits));
    CHECK_CUDA(cudaFree(d_draft_ref));
    CHECK_CUDA(cudaFree(d_draft_opt));
    CHECK_CUDA(cudaFree(d_prev_toks));
    CHECK_CUDA(cudaFree(d_seeds));
    CHECK_CUDA(cudaFree(d_spos));
    CHECK_CUDA(cudaFree(d_temps));
    CHECK_CUDA(cudaFree(d_part_s_ref));
    CHECK_CUDA(cudaFree(d_part_id_ref));
    CHECK_CUDA(cudaFree(d_part_s_opt));
    CHECK_CUDA(cudaFree(d_part_id_opt));
    CHECK_CUDA(cudaFree(d_pack_ref));
    CHECK_CUDA(cudaFree(d_pack_opt));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\n[ALL PASS] bench_dspark_opt completed cleanly!\n");
    return 0;
}

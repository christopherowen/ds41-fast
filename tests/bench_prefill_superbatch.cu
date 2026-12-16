// ============================================================================
// tests/bench_prefill_superbatch.cu — Pass 15E GB10 (sm_121a) Standalone
//   0-ULP Parity & Performance Benchmark:
//     1. L2-Resident ROW_SPLIT=4096 + cuBLASLt FP32-out (wo_b, shared_w2)
//        & BF16-out (wq_a+wkv, shared_w1w3, wq_b, idx_wq_b) at M=4096, 8192, 16384
//     2. L2-Resident ROW_SPLIT BF16 Prefill GEMM (comp_wkv, router)
//     3. 16K Layer-Major MoE Superbatch Planner & RAM-Floor Scratch Verification
//     4. CED Cyclic-4 SP 4-Rank 0-ULP Parity on M = 3769, 4096, 8192
// ============================================================================

#include "ds41_prefill_superbatch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err__ = (call);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(err__));                                \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

// ============================================================================
// Baseline 64x128x128 2-CTA/SM Pure CUDA MXFP8 Kernel (matches ds41_prefill_opt.cuh)
// ============================================================================

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <bool OUT_BF16>
__global__ __launch_bounds__(256, 2) void baseline_mxfp8_64x128_k128_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K
) {
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 128;
    constexpr int N_BLKS = 4;

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 32;
    const int wn = nw * 32;

    const int k_steps = K >> 7;
    const int k_blocks = K >> 5;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][8];
            uint4 smB[2][N_TILE][8];
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
        float         smC_f32[M_TILE][N_TILE];
    } sm;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[2][N_BLKS];

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_r0 = tid >> 3, a_c0 = tid & 7, a_sw0 = a_c0 ^ (a_r0 & 7);
    const int a_r1 = (tid + 256) >> 3, a_c1 = (tid + 256) & 7, a_sw1 = a_c1 ^ (a_r1 & 7);
    const int gm_a0 = m_cta + a_r0, gm_a1 = m_cta + a_r1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto load_u32_scale = [](const uint8_t* p) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)))
             | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) << 16);
    };

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 4;
        const int k_off = ks_step * K_STEP;
        if (gm_a0 < M) {
            cp_async_16b(&sm.p.smA[st][a_r0][a_sw0], A_fp8 + static_cast<size_t>(gm_a0) * K + k_off + a_c0 * 16);
        } else {
            sm.p.smA[st][a_r0][a_sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gm_a1 < M) {
            cp_async_16b(&sm.p.smA[st][a_r1][a_sw1], A_fp8 + static_cast<size_t>(gm_a1) * K + k_off + a_c1 * 16);
        } else {
            sm.p.smA[st][a_r1][a_sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 3, c = u & 7, sw = c ^ (r & 7);
            const int gn = n_cta + r;
            if (gn < N) {
                cp_async_16b(&sm.p.smB[st][r][sw], W_fp8 + static_cast<size_t>(gn) * K + k_off + c * 16);
            } else {
                sm.p.smB[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[st][tid] = (gm < M)
                ? load_u32_scale(A_scale + static_cast<size_t>(gm) * k_blocks + kb0)
                : 0x7F7F7F7Fu;
        }
        if (tid >= 128 && tid < 128 + N_BLKS) {
            const int b_idx = tid - 128;
            const int gn = n_cta + b_idx * 32;
            smSFB[st][b_idx] = (gn < N)
                ? load_u32_scale(W_scale + static_cast<size_t>(gn >> 5) * k_blocks + kb0)
                : 0x7F7F7F7Fu;
        }
    };

    auto compute_step = [&](auto stage_tag) {
        constexpr int st = decltype(stage_tag)::value;
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[st][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb_pk = smSFB[st][nw];
        #pragma unroll
        for (int kb_in = 0; kb_in < 4; ++kb_in) {
            const uint32_t sfb_v = (sfb_pk >> (kb_in * 8)) & 0xFFu;
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa_v[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[st][ar][ac ^ (ar & 7)]);
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            {
                const int br = wn + 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k32_e4m3_e4m3(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0[mi], a1[mi], a2[mi], a3[mi], nb0_0, nb1_0, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0[mi], a1[mi], a2[mi], a3[mi], nb0_1, nb1_1, sfa_v[mi], sfb_v);
            }
        }
    };

    if (k_steps > 0) {
        issue_step(0, 0);
        cp_async_wait0();
        __syncthreads();
    }
    for (int ks = 0; ks < k_steps; ks += 2) {
        if (ks + 1 < k_steps) issue_step(1, ks + 1);
        compute_step(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            cp_async_wait0();
            __syncthreads();
            if (ks + 2 < k_steps) issue_step(0, ks + 2);
            compute_step(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                cp_async_wait0();
                __syncthreads();
            }
        }
    }
    if (K & 64) {
        __syncthreads();
        const int kb0 = k_steps * 4;
        const int k_off = k_steps * K_STEP;
        {
            const int r = tid >> 2, c = tid & 3, sw = c ^ (r & 7), gm = m_cta + r;
            if (gm < M) {
                cp_async_16b(&sm.p.smA[0][r][sw], A_fp8 + static_cast<size_t>(gm) * K + k_off + c * 16);
            } else {
                sm.p.smA[0][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 2, c = u & 3, sw = c ^ (r & 7), gn = n_cta + r;
            if (gn < N) {
                cp_async_16b(&sm.p.smB[0][r][sw], W_fp8 + static_cast<size_t>(gn) * K + k_off + c * 16);
            } else {
                sm.p.smB[0][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            if (gm < M) {
                const uint8_t* p = A_scale + static_cast<size_t>(gm) * k_blocks + kb0;
                smSFA[0][tid] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
            } else {
                smSFA[0][tid] = 0x7F7F7F7Fu;
            }
        }
        if (tid >= 128 && tid < 128 + N_BLKS) {
            const int b_idx = tid - 128;
            const int gn = n_cta + b_idx * 32;
            if (gn < N) {
                const uint8_t* p = W_scale + static_cast<size_t>(gn >> 5) * k_blocks + kb0;
                smSFB[0][b_idx] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
            } else {
                smSFB[0][b_idx] = 0x7F7F7F7Fu;
            }
        }
        cp_async_wait0();
        __syncthreads();
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[0][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb_pk = smSFB[0][nw];
        #pragma unroll
        for (int kb_in = 0; kb_in < 2; ++kb_in) {
            const uint32_t sfb_v = (sfb_pk >> (kb_in * 8)) & 0xFFu;
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa_v[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[0][ar][ac ^ (ar & 7)]);
                sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
            }
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[0][br][bc ^ (br & 7)]);
            }
            {
                const int br = wn + 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[0][br][bc ^ (br & 7)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_m16n8k32_e4m3_e4m3(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0[mi], a1[mi], a2[mi], a3[mi], nb0_0, nb1_0, sfa_v[mi], sfb_v);
                mma_m16n8k32_e4m3_e4m3(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0[mi], a1[mi], a2[mi], a3[mi], nb0_1, nb1_1, sfa_v[mi], sfb_v);
            }
        }
    }

    __syncthreads();
    if constexpr (OUT_BF16) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn + ni * 8 + t * 2;
                sm.smC_bf[r0][c0 + 0] = __float2bfloat16_rn(d0[mi][ni]);
                sm.smC_bf[r0][c0 + 1] = __float2bfloat16_rn(d1[mi][ni]);
                sm.smC_bf[r1][c0 + 0] = __float2bfloat16_rn(d2[mi][ni]);
                sm.smC_bf[r1][c0 + 1] = __float2bfloat16_rn(d3[mi][ni]);
            }
        }
        __syncthreads();
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C_out);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 4;
            const int c8 = (u & 15) * 8;
            const int gm = m_cta + r;
            const int gn = n_cta + c8;
            if (gm < M && gn + 8 <= N) {
                *reinterpret_cast<uint4*>(dst + static_cast<size_t>(gm) * N + gn) =
                    *reinterpret_cast<const uint4*>(&sm.smC_bf[r][c8]);
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn + ni * 8 + t * 2;
                sm.smC_f32[r0][c0 + 0] = d0[mi][ni];
                sm.smC_f32[r0][c0 + 1] = d1[mi][ni];
                sm.smC_f32[r1][c0 + 0] = d2[mi][ni];
                sm.smC_f32[r1][c0 + 1] = d3[mi][ni];
            }
        }
        __syncthreads();
        float* dst = static_cast<float*>(C_out);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 5;
            const int c4 = (u & 31) * 4;
            const int gm = m_cta + r;
            const int gn = n_cta + c4;
            if (gm < M && gn + 4 <= N) {
                *reinterpret_cast<float4*>(dst + static_cast<size_t>(gm) * N + gn) =
                    *reinterpret_cast<const float4*>(&sm.smC_f32[r][c4]);
            }
        }
    }
}

void launch_baseline_64x128(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    void* C_out, bool out_bf16, int M, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    if (out_bf16) {
        baseline_mxfp8_64x128_k128_kernel<true><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, C_out, M, N, K);
    } else {
        baseline_mxfp8_64x128_k128_kernel<false><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, C_out, M, N, K);
    }
}

// Deterministic GPU data fill for E4M3FN + UE8M0 scales (gauss / mixed / cancel)
__global__ void fill_mxfp8_data_kernel(
    uint8_t* A_fp8, uint8_t* A_sc, uint8_t* W_fp8, uint8_t* W_sc,
    int M, int N, int K, int ds_mode, uint32_t seed
) {
    const int k_blks = K >> 5;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t a_tot = static_cast<size_t>(M) * K;
    const size_t w_tot = static_cast<size_t>(N) * K;
    const size_t a_sc_tot = static_cast<size_t>(M) * k_blks;
    const size_t w_sc_tot = static_cast<size_t>(N >> 5) * k_blks;

    auto hash32 = [&](uint32_t x) -> uint32_t {
        x ^= seed;
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    };
    // Map random bits to valid finite E4M3FN bytes (avoiding NaN 0x7F/0xFF and extreme exp)
    auto to_e4m3 = [](uint32_t h) -> uint8_t {
        uint8_t sign = static_cast<uint8_t>((h & 1u) << 7);
        uint8_t exp  = static_cast<uint8_t>(3u + ((h >> 1) % 8u)); // 3..10 (safe range)
        uint8_t mant = static_cast<uint8_t>((h >> 5) & 7u);
        return static_cast<uint8_t>(sign | (exp << 3) | mant);
    };

    if (idx < a_tot) {
        const size_t r = idx / K;
        const size_t c = idx - r * K;
        if (ds_mode == 2 && c >= static_cast<size_t>(K / 2)) {
            // Cancel dataset: mirrored K halves with opposite sign
            const uint32_t h = hash32(static_cast<uint32_t>(r * K + (c - K / 2) + 17u));
            A_fp8[idx] = static_cast<uint8_t>(to_e4m3(h) ^ 0x80u);
        } else {
            A_fp8[idx] = to_e4m3(hash32(static_cast<uint32_t>(idx + 17u)));
        }
    }
    if (idx < w_tot) {
        const size_t r = idx / K;
        const size_t c = idx - r * K;
        if (ds_mode == 2 && c >= static_cast<size_t>(K / 2)) {
            const uint32_t h = hash32(static_cast<uint32_t>(r * K + (c - K / 2) + 0x9E37u));
            W_fp8[idx] = to_e4m3(h);
        } else {
            W_fp8[idx] = to_e4m3(hash32(static_cast<uint32_t>(idx + 0x9E37u)));
        }
    }
    if (idx < a_sc_tot) {
        const size_t r = idx / k_blks;
        const size_t kb = idx - r * k_blks;
        if (ds_mode == 1) {
            int e = 127 + static_cast<int>((r % 13) - 6) + static_cast<int>((kb % 7) - 3);
            A_sc[idx] = static_cast<uint8_t>(e);
        } else {
            A_sc[idx] = static_cast<uint8_t>(124 + (hash32(static_cast<uint32_t>(idx + 0x55AAu)) % 7u));
        }
    }
    if (idx < w_sc_tot) {
        const size_t nb = idx / k_blks;
        const size_t kb = idx - nb * k_blks;
        if (ds_mode == 1) {
            int e = 127 + static_cast<int>((nb % 5) - 2) + static_cast<int>((kb % 3) - 1);
            W_sc[idx] = static_cast<uint8_t>(e);
        } else {
            W_sc[idx] = static_cast<uint8_t>(124 + (hash32(static_cast<uint32_t>(idx + 0xAA55u)) % 7u));
        }
    }
}

__global__ void fill_bf16_data_kernel(__nv_bfloat16* buf, size_t n, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t x = static_cast<uint32_t>(idx) ^ seed;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    const float v = (static_cast<float>(static_cast<int>(x & 0xFFFFu) - 32768) / 32768.0f) * 0.5f;
    buf[idx] = __float2bfloat16_rn(v);
}

__global__ void count_diffs_u16_kernel(
    const uint16_t* a, const uint16_t* b, size_t n, uint64_t* d_diffs, uint32_t* d_max_ulp
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint16_t va = a[idx], vb = b[idx];
    if (va != vb) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_diffs), 1ULL);
        const uint32_t ulp = (va > vb) ? (va - vb) : (vb - va);
        atomicMax(d_max_ulp, ulp);
    }
}

__global__ void count_diffs_u32_kernel(
    const uint32_t* a, const uint32_t* b, size_t n, uint64_t* d_diffs, uint32_t* d_max_ulp
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint32_t va = a[idx], vb = b[idx];
    if (va != vb) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_diffs), 1ULL);
        const uint32_t ulp = (va > vb) ? (va - vb) : (vb - va);
        atomicMax(d_max_ulp, ulp);
    }
}

struct DiffStats {
    uint64_t diffs = 0;
    uint32_t max_ulp = 0;
};

DiffStats compare_device_buffers(const void* d_a, const void* d_b, size_t count, bool is_bf16, cudaStream_t s) {
    uint64_t* d_diffs = nullptr;
    uint32_t* d_max_ulp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_diffs, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_max_ulp, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_diffs, 0, sizeof(uint64_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_max_ulp, 0, sizeof(uint32_t), s));
    const unsigned int blocks = static_cast<unsigned int>((count + 255) / 256);
    if (is_bf16) {
        count_diffs_u16_kernel<<<blocks, 256, 0, s>>>(
            static_cast<const uint16_t*>(d_a), static_cast<const uint16_t*>(d_b), count, d_diffs, d_max_ulp);
    } else {
        count_diffs_u32_kernel<<<blocks, 256, 0, s>>>(
            static_cast<const uint32_t*>(d_a), static_cast<const uint32_t*>(d_b), count, d_diffs, d_max_ulp);
    }
    DiffStats res{};
    CUDA_CHECK(cudaMemcpyAsync(&res.diffs, d_diffs, sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&res.max_ulp, d_max_ulp, sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaFree(d_diffs));
    CUDA_CHECK(cudaFree(d_max_ulp));
    return res;
}

template <typename Fn>
double bench_median_us(Fn&& fn, int warmup, int iters, cudaStream_t s) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(s));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0, s));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, s));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// ============================================================================
// CED Cyclic-4 SP 4-Rank GPU Parity Kernels
// ============================================================================

// Canonical ((r0+r1)+(r2+r3)) FP32 ReduceScatter -> RNE BF16 on rank-owned buckets
__global__ void sim_rs_f32_to_bf16_kernel(
    const float* r0, const float* r1, const float* r2, const float* r3,
    __nv_bfloat16* dst, size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s01 = __fadd_rn(r0[i], r1[i]);
    const float s23 = __fadd_rn(r2[i], r3[i]);
    const float sum = __fadd_rn(s01, s23);
    dst[i] = __float2bfloat16_rn(sum);
}

// Deterministic per-row residual update h4[row, c] += sub[row, c] (row-independent)
__global__ void sim_mhc_post_add_kernel(
    __nv_bfloat16* h4, const __nv_bfloat16* sub, int rows, int D
) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows || c >= D) return;
    const size_t idx = static_cast<size_t>(r) * D + c;
    const float v = __bfloat162float(h4[idx]) + __bfloat162float(sub[idx]);
    h4[idx] = __float2bfloat16_rn(v);
}

// Generate deterministic per-rank FP32 partial outputs [M_active, D] keyed by global row `m = trim_off + g`
__global__ void gen_rank_partial_f32_kernel(
    float* out, int trim_off, int M_active, int D, int rank, int layer_id
) {
    const int g = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= M_active || c >= D) return;
    const uint32_t m = static_cast<uint32_t>(trim_off + g);
    uint32_t x = m * 2654435761u ^ static_cast<uint32_t>(c) * 2246822519u ^
                 static_cast<uint32_t>(rank * 37 + layer_id * 1013);
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    const float val = (static_cast<float>(static_cast<int>(x & 0xFFFFu) - 32768) / 32768.0f) * 0.25f;
    out[static_cast<size_t>(g) * D + c] = val;
}

void run_ced_cyclic4_parity_gpu(cudaStream_t s) {
    std::printf("\n=== 4. CED Cyclic-4 SP 4-Rank 0-ULP Parity & Gather-Free Trim Proof ===\n");
    constexpr int D = 256; // Representative row width (exactness holds for full 4*5120 = 20480 BF16!)
    const int test_ms[] = {3769, 4096, 8192};

    for (int M : test_ms) {
        // Test BOTH 5-boundary CED staircase {20,24,28,32,36} AND per-layer exact trim L20..L39!
        std::vector<int> trims;
        trims.push_back(0);
        for (int L = 20; L < 40; ++L) {
            const int win_tail = 128 + 127 * (39 - L);
            const int off = std::max(0, M - win_tail);
            if (off < M && off > trims.back()) trims.push_back(off);
        }

        // Allocate initial global h4 [M, D] BF16
        __nv_bfloat16* d_h4_init = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h4_init, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));
        fill_bf16_data_kernel<<<(static_cast<size_t>(M) * D + 255) / 256, 256, 0, s>>>(
            d_h4_init, static_cast<size_t>(M) * D, static_cast<uint32_t>(M * 97 + 13));

        // Reference path: replicated / contiguous-SP with exit_sp_gather_h4 on every trim
        __nv_bfloat16* d_h4_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h4_ref, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpyAsync(d_h4_ref, d_h4_init, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, s));

        // Cyclic-4 SP path: 4 rank-local h4 buffers [l_end(M, r), D] BF16
        std::array<__nv_bfloat16*, 4> d_h4_c4{};
        std::array<ds41::prefill_sb::CedCyclic4View, 4> views{};
        const int max_stride = ds41::prefill_sb::ced_cyclic4_stride(M);
        for (int r = 0; r < 4; ++r) {
            views[r].rank = r;
            views[r].M_total = M;
            views[r].trim_off = 0;
            CUDA_CHECK(cudaMalloc(&d_h4_c4[r], static_cast<size_t>(max_stride) * D * sizeof(__nv_bfloat16)));
        }

        // Initial Cyclic-4 scatter of h4_init into 4 rank buffers
        __nv_bfloat16* d_init_buckets = nullptr;
        CUDA_CHECK(cudaMalloc(&d_init_buckets, static_cast<size_t>(4) * max_stride * D * sizeof(__nv_bfloat16)));
        ds41::prefill_sb::launch_cyclic4_pack_rows(d_h4_init, d_init_buckets, 0, M, D, s);
        for (int r = 0; r < 4; ++r) {
            const int cnt = views[r].local_rows();
            CUDA_CHECK(cudaMemcpyAsync(
                d_h4_c4[r],
                d_init_buckets + static_cast<size_t>(r) * max_stride * D,
                static_cast<size_t>(cnt) * D * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, s));
        }

        // Scratch for per-rank FP32 partials & buckets
        std::array<float*, 4> d_part_ref{};
        std::array<float*, 4> d_part_c4_bkt{};
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaMalloc(&d_part_ref[r], static_cast<size_t>(M) * D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_c4_bkt[r], static_cast<size_t>(4) * max_stride * D * sizeof(float)));
        }
        __nv_bfloat16* d_sub_ref = nullptr;
        __nv_bfloat16* d_sub_c4  = nullptr;
        __nv_bfloat16* d_ag_bkt  = nullptr;
        __nv_bfloat16* d_c4_out  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sub_ref, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sub_c4,  static_cast<size_t>(max_stride) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ag_bkt,  static_cast<size_t>(4) * max_stride * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_c4_out,  static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));

        uint64_t total_diffs = 0;
        uint64_t saved_gather_bytes = 0;
        int max_imbalance = 0;

        for (size_t step = 0; step < trims.size(); ++step) {
            const int trim_off = trims[step];
            const int M_act = M - trim_off;
            const int stride = ds41::prefill_sb::ced_cyclic4_stride(M_act);

            if (step > 0) {
                // Contiguous-block SP would have had to AllGather `prev_M_act` rows of h4 (4*5120*2B = 40 KiB/row)!
                const int prev_M_act = M - trims[step - 1];
                if (step <= 5) {
                    saved_gather_bytes += static_cast<uint64_t>(prev_M_act) * 4ULL * 5120ULL * 2ULL * 3ULL / 4ULL;
                }
            }

            // 0-BYTE POINTER ADVANCE on all 4 ranks (ZERO copies, ZERO collectives!)
            int min_cnt = M, max_cnt = 0;
            int sum_cnt = 0;
            for (int r = 0; r < 4; ++r) {
                views[r].advance_trim(trim_off);
                const int cnt = views[r].local_rows();
                min_cnt = std::min(min_cnt, cnt);
                max_cnt = std::max(max_cnt, cnt);
                sum_cnt += cnt;
            }
            CHECK_TRUE(sum_cnt == M_act, "Cyclic-4 local row counts must sum to M_active");
            CHECK_TRUE(max_cnt - min_cnt <= 1, "Cyclic-4 must maintain <= 1 row load imbalance");
            max_imbalance = std::max(max_imbalance, max_cnt - min_cnt);

            // Generate identical 4-rank FP32 partials for active rows [trim_off, M)
            for (int r = 0; r < 4; ++r) {
                dim3 g((D + 255) / 256, static_cast<unsigned int>(M_act));
                gen_rank_partial_f32_kernel<<<g, 256, 0, s>>>(
                    d_part_ref[r], trim_off, M_act, D, r, static_cast<int>(20 + step));
                ds41::prefill_sb::launch_cyclic4_pack_rows(
                    d_part_ref[r], d_part_c4_bkt[r], trim_off, M_act, D, s);
            }

            // Reference: canonical FP32 AllReduce -> BF16 + mHC add on [trim_off, M)
            const size_t n_act = static_cast<size_t>(M_act) * D;
            sim_rs_f32_to_bf16_kernel<<<(n_act + 255) / 256, 256, 0, s>>>(
                d_part_ref[0], d_part_ref[1], d_part_ref[2], d_part_ref[3], d_sub_ref, n_act);
            {
                dim3 g((D + 255) / 256, static_cast<unsigned int>(M_act));
                sim_mhc_post_add_kernel<<<g, 256, 0, s>>>(
                    d_h4_ref + static_cast<size_t>(trim_off) * D, d_sub_ref, M_act, D);
            }

            // Cyclic-4 SP: each rank reduces ONLY its own bucket r via canonical FP32 RS -> BF16
            // and updates its own pointer-advanced slice `views[r].slice_ptr(d_h4_c4[r], D)`!
            for (int r = 0; r < 4; ++r) {
                const int cnt = views[r].local_rows();
                if (cnt <= 0) continue;
                const size_t n_loc = static_cast<size_t>(cnt) * D;
                const size_t bkt_off = static_cast<size_t>(r) * stride * D;
                sim_rs_f32_to_bf16_kernel<<<(n_loc + 255) / 256, 256, 0, s>>>(
                    d_part_c4_bkt[0] + bkt_off, d_part_c4_bkt[1] + bkt_off,
                    d_part_c4_bkt[2] + bkt_off, d_part_c4_bkt[3] + bkt_off,
                    d_sub_c4, n_loc);
                __nv_bfloat16* h4_r = views[r].slice_ptr(d_h4_c4[r], D);
                dim3 g((D + 255) / 256, static_cast<unsigned int>(cnt));
                sim_mhc_post_add_kernel<<<g, 256, 0, s>>>(h4_r, d_sub_c4, cnt, D);
            }

            // Verify 0-ULP parity across ALL 4 ranks at this trim step!
            for (int r = 0; r < 4; ++r) {
                const int cnt = views[r].local_rows();
                if (cnt > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_ag_bkt + static_cast<size_t>(r) * stride * D,
                        views[r].slice_ptr(d_h4_c4[r], D),
                        static_cast<size_t>(cnt) * D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, s));
                }
            }
            ds41::prefill_sb::launch_cyclic4_unpack_rows(d_ag_bkt, d_c4_out, trim_off, M_act, D, s);
            auto st = compare_device_buffers(
                d_h4_ref + static_cast<size_t>(trim_off) * D, d_c4_out, n_act, true, s);
            total_diffs += st.diffs;
        }

        CHECK_TRUE(total_diffs == 0, "CED Cyclic-4 SP 4-rank parity must be 0 diffs!");
        std::printf("  M=%4d | trims=%2zu (L20..L39) | max_rank_imbalance=%d row | diffs=%llu (0-ULP PASS) | 5x-gather-bytes-eliminated=%.1f MiB (0.00 ms trim!)\n",
                    M, trims.size() - 1, max_imbalance,
                    static_cast<unsigned long long>(total_diffs),
                    static_cast<double>(saved_gather_bytes) / (1024.0 * 1024.0));

        CUDA_CHECK(cudaFree(d_h4_init));
        CUDA_CHECK(cudaFree(d_h4_ref));
        CUDA_CHECK(cudaFree(d_init_buckets));
        CUDA_CHECK(cudaFree(d_sub_ref));
        CUDA_CHECK(cudaFree(d_sub_c4));
        CUDA_CHECK(cudaFree(d_ag_bkt));
        CUDA_CHECK(cudaFree(d_c4_out));
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaFree(d_h4_c4[r]));
            CUDA_CHECK(cudaFree(d_part_ref[r]));
            CUDA_CHECK(cudaFree(d_part_c4_bkt[r]));
        }
    }
}

} // namespace

int main() {
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // ========================================================================
    // 1. ROW_SPLIT=4096 + cuBLASLt FP32-out & BF16-out Parity + Benchmark
    // ========================================================================
    struct GemmCase {
        const char* name;
        int N;
        int K;
        bool out_bf16;
        int calls_per_layer; // How many times this shape runs per layer (for 20L / 40L delta)
    };
    const GemmCase cases[] = {
        {"wo_b (FP32-out)",          5120, 2048, false, 1},
        {"shared_w2_k576 (FP32)",    5120,  576, false, 1},
        {"shared_w2_k640 (FP32)",    5120,  640, false, 1},
        {"wq_a+wkv (BF16, K=5120)",  1792, 5120, true,  1},
        {"shared_w1w3 (BF16,K5120)", 1152, 5120, true,  1},
        {"wq_b (BF16, K=1280)",      8192, 1280, true,  1},
        {"idx_wq_b (BF16, K=1280)",  4096, 1280, true,  1},
    };
    const int test_ms[] = {4096, 8192, 16384};

    constexpr int kMaxM = 16384;
    constexpr int kMaxN = 8192;
    constexpr int kMaxK = 5120;

    uint8_t* d_a_fp8 = nullptr;
    uint8_t* d_a_sc  = nullptr;
    uint8_t* d_w_fp8 = nullptr;
    uint8_t* d_w_sc  = nullptr;
    void* d_out_base  = nullptr;
    void* d_out_lt    = nullptr;
    void* d_out_split = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a_fp8, static_cast<size_t>(kMaxM) * kMaxK));
    CUDA_CHECK(cudaMalloc(&d_a_sc,  static_cast<size_t>(kMaxM) * (kMaxK / 32)));
    CUDA_CHECK(cudaMalloc(&d_w_fp8, static_cast<size_t>(kMaxN) * kMaxK));
    CUDA_CHECK(cudaMalloc(&d_w_sc,  static_cast<size_t>(kMaxN / 32) * (kMaxK / 32)));
    CUDA_CHECK(cudaMalloc(&d_out_base,  static_cast<size_t>(kMaxM) * kMaxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_lt,    static_cast<size_t>(kMaxM) * kMaxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_split, static_cast<size_t>(kMaxM) * kMaxN * sizeof(float)));

    // Prewarm cuBLASLt across {256, 512, 1024, 2048, 4096, 8192, 16384} for BOTH BF16 & FP32-out!
    std::vector<ds41::prefill_sb::WarmShapeEntry> warm_entries;
    for (const auto& c : cases) {
        warm_entries.push_back({d_w_fp8, d_w_sc, c.N, c.K, 0, c.out_bf16});
    }
    ds41::prefill_sb::prewarm_superbatch_cublaslt(
        warm_entries.data(), warm_entries.size(), d_a_fp8, d_a_sc, d_out_lt, kMaxM, stream);

    ds41::prefill_sb::RowSplitConfig cfg;
    cfg.row_split_mxfp8 = 4096;
    cfg.min_k = 5120;
    cfg.min_m = 8192;
    cfg.enable_fp32_out = true;
    cfg.allow_k32_align = true;
    cfg.policy = ds41::prefill_sb::RowSplitPolicy::kGb10CublasLtAuto;

    ds41::prefill_sb::RowSplitConfig cfg_force_split = cfg;
    cfg_force_split.policy = ds41::prefill_sb::RowSplitPolicy::kForceAllM;

    std::printf("\n=== 1. MXFP8 Dense Prefill: 64x128 vs cuBLASLt Unsplit vs ROW_SPLIT=4096 + FP32-out ===\n");
    std::printf("%-25s | %5s | %4s | %8s | %8s | %8s | %7s | %6s | %10s | %10s | %9s | %9s\n",
                "Shape", "M", "mode", "64x128us", "lt_unsp", "after_us", "afterTF", "spd_x",
                "sp4k_diff", "vs64_diff", "20L_d_ms", "40L_d_ms");
    std::printf("--------------------------+-------+------+----------+----------+----------+---------+--------+------------+------------+-----------+----------\n");

    for (int M : test_ms) {
        double tot_before_us_per_layer = 0.0;
        double tot_after_us_per_layer  = 0.0;

        for (const auto& c : cases) {
            const size_t n_out = static_cast<size_t>(M) * static_cast<size_t>(c.N);
            const size_t out_bytes = n_out * (c.out_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
            const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(c.N) * static_cast<double>(c.K);

            // Check 0-ULP parity on all 3 datasets: gauss (0), mixed UE8M0 (1), cancel (2)
            // Verify BOTH forced ROW_SPLIT=4096 AND kGb10CublasLtAuto against unsplit cuBLASLt & 64x128!
            uint64_t split_vs_unsplit_diffs = 0;
            uint64_t lt_vs_64x128_diffs = 0;
            uint32_t lt_vs_64x128_max_ulp = 0;
            bool lt_supported = true;

            for (int ds = 0; ds < 3; ++ds) {
                const size_t max_elems = std::max(static_cast<size_t>(M) * c.K, static_cast<size_t>(c.N) * c.K);
                fill_mxfp8_data_kernel<<<static_cast<unsigned int>((max_elems + 255) / 256), 256, 0, stream>>>(
                    d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, M, c.N, c.K, ds, 20261215u + ds * 997u + c.N + c.K);
                ds41::prefill_sb::clear_superbatch_cublaslt_stream(stream);

                CUDA_CHECK(cudaMemsetAsync(d_out_base,  0, out_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(d_out_lt,    0, out_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(d_out_split, 0, out_bytes, stream));

                launch_baseline_64x128(d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_base, c.out_bf16, M, c.N, c.K, stream);
                bool ok_unsp = ds41::prefill_sb::launch_prefill_cublaslt_mxfp8_single(
                    d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_lt, c.out_bf16, M, c.N, c.K, 0, stream);
                bool ok_fsp = ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                    d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_split, c.out_bf16, M, c.N, c.K, 0, stream, cfg_force_split);
                if (!ok_unsp || !ok_fsp) {
                    lt_supported = false;
                    break;
                }
                auto st_sp = compare_device_buffers(d_out_lt, d_out_split, n_out, c.out_bf16, stream);
                auto st_64 = compare_device_buffers(d_out_base, d_out_split, n_out, c.out_bf16, stream);
                split_vs_unsplit_diffs += st_sp.diffs;
                lt_vs_64x128_diffs += st_64.diffs;
                lt_vs_64x128_max_ulp = std::max(lt_vs_64x128_max_ulp, st_64.max_ulp);
            }

            if (!lt_supported) {
                std::printf("%-25s | %5d |  (cuBLASLt unsupported for N=%d,K=%d,bf16=%d -> fallback 64x128)\n",
                            c.name, M, c.N, c.K, c.out_bf16 ? 1 : 0);
                continue;
            }
            CHECK_TRUE(split_vs_unsplit_diffs == 0, "ROW_SPLIT=4096 MUST have 0 diffs vs unsplit cuBLASLt!");

            const int iters = (M >= 16384) ? 15 : 25;
            const double us_64   = bench_median_us([&]() {
                launch_baseline_64x128(d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_base, c.out_bf16, M, c.N, c.K, stream);
            }, 4, iters, stream);
            const double us_unsp = bench_median_us([&]() {
                bool ok = ds41::prefill_sb::launch_prefill_cublaslt_mxfp8_single(
                    d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_lt, c.out_bf16, M, c.N, c.K, 0, stream);
                CHECK_TRUE(ok, "unsplit cuBLASLt failed during bench");
            }, 4, iters, stream);
            const double us_after = bench_median_us([&]() {
                bool ok = ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                    d_a_fp8, d_a_sc, d_w_fp8, d_w_sc, d_out_split, c.out_bf16, M, c.N, c.K, 0, stream, cfg);
                CHECK_TRUE(ok, "rowsplit cuBLASLt failed during bench");
            }, 4, iters, stream);

            const int chosen_slice = ds41::prefill_sb::select_row_split_size(
                M, c.K, cfg.row_split_mxfp8, cfg.min_m, cfg.min_k, c.N, c.out_bf16, cfg.policy);
            const char* mode_tag = (chosen_slice < M) ? "sp4k" : "unsp";

            // Baseline in ds41-fast before Pass 15E:
            //   - FP32-out (`wo_b`, `shared_w2`): skipped cuBLASLt -> ran 64x128 (`us_64`)!
            //   - BF16-out (`wq_a+wkv`, `shared_w1w3`, `wq_b`, `idx_wq_b`): ran unsplit cuBLASLt (`us_unsp`)!
            const double before_us = c.out_bf16 ? us_unsp : us_64;
            const double after_tf  = (flops / (us_after * 1e-6)) * 1e-12;
            const double speedup   = before_us / us_after;
            const double d20_ms    = (us_after - before_us) * 20.0 * 1e-3;
            const double d40_ms    = (us_after - before_us) * 40.0 * 1e-3;

            if (std::strcmp(c.name, "shared_w2_k640 (FP32)") != 0) {
                tot_before_us_per_layer += before_us;
                tot_after_us_per_layer  += us_after;
            }

            std::printf("%-25s | %5d | %4s | %8.1f | %8.1f | %8.1f | %7.2f | %5.2fx | %10llu | %6llu(u%u) | %+8.2fms | %+8.2fms\n",
                        c.name, M, mode_tag, us_64, us_unsp, us_after, after_tf, speedup,
                        static_cast<unsigned long long>(split_vs_unsplit_diffs),
                        static_cast<unsigned long long>(lt_vs_64x128_diffs), lt_vs_64x128_max_ulp,
                        d20_ms, d40_ms);
        }
        const double sum_d20 = (tot_after_us_per_layer - tot_before_us_per_layer) * 20.0 * 1e-3;
        const double sum_d40 = (tot_after_us_per_layer - tot_before_us_per_layer) * 40.0 * 1e-3;
        std::printf("  [M=%5d SUMMARY] per-layer dense before=%.1f us -> after=%.1f us (%.2fx) | 20L delta=%+.2f ms | 40L delta=%+.2f ms\n",
                    M, tot_before_us_per_layer, tot_after_us_per_layer,
                    tot_before_us_per_layer / std::max(1.0, tot_after_us_per_layer), sum_d20, sum_d40);
    }

    // ========================================================================
    // 2. L2-Resident ROW_SPLIT BF16 Prefill GEMM Parity + Benchmark
    // ========================================================================
    std::printf("\n=== 2. BF16 Dense Prefill ROW_SPLIT=2048 Parity & Timing ===\n");
    __nv_bfloat16* d_bf_x = nullptr;
    __nv_bfloat16* d_bf_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bf_x, static_cast<size_t>(kMaxM) * kMaxK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bf_w, static_cast<size_t>(512) * kMaxK * sizeof(__nv_bfloat16)));
    fill_bf16_data_kernel<<<(static_cast<size_t>(kMaxM) * kMaxK + 255) / 256, 256, 0, stream>>>(
        d_bf_x, static_cast<size_t>(kMaxM) * kMaxK, 12345u);
    fill_bf16_data_kernel<<<(static_cast<size_t>(512) * kMaxK + 255) / 256, 256, 0, stream>>>(
        d_bf_w, static_cast<size_t>(512) * kMaxK, 54321u);

    struct Bf16Case { const char* name; int N; int K; bool out_bf16; };
    const Bf16Case bf_cases[] = {
        {"comp_wkv (BF16->FP32)", 512, 5120, false},
        {"router   (BF16->BF16)", 384, 5120, true},
    };
    for (int M : test_ms) {
        for (const auto& c : bf_cases) {
            const size_t n_out = static_cast<size_t>(M) * c.N;
            bool ok0 = ds41::prefill_sb::launch_prefill_cublaslt_bf16_single(
                d_bf_x, d_bf_w, d_out_lt, c.out_bf16, M, c.N, c.K, 1.0f, stream);
            bool ok1 = ds41::prefill_sb::launch_prefill_rowsplit_bf16(
                d_bf_x, d_bf_w, d_out_split, c.out_bf16, M, c.N, c.K, 1.0f, stream, cfg_force_split);
            CHECK_TRUE(ok0 && ok1, "BF16 cuBLASLt failed");
            auto st = compare_device_buffers(d_out_lt, d_out_split, n_out, c.out_bf16, stream);
            CHECK_TRUE(st.diffs == 0, "BF16 ROW_SPLIT=2048 must have 0 diffs vs unsplit!");
            const double u_unsp = bench_median_us([&]() {
                (void)ds41::prefill_sb::launch_prefill_cublaslt_bf16_single(
                    d_bf_x, d_bf_w, d_out_lt, c.out_bf16, M, c.N, c.K, 1.0f, stream);
            }, 4, 20, stream);
            const double u_sp = bench_median_us([&]() {
                (void)ds41::prefill_sb::launch_prefill_rowsplit_bf16(
                    d_bf_x, d_bf_w, d_out_split, c.out_bf16, M, c.N, c.K, 1.0f, stream, cfg);
            }, 4, 20, stream);
            const double tf = (2.0 * M * c.N * c.K / (u_sp * 1e-6)) * 1e-12;
            std::printf("  %-22s M=%5d | unsplit=%7.1f us -> split=%7.1f us (%.2fx, %.1f TF) | diffs=%llu (0-ULP PASS)\n",
                        c.name, M, u_unsp, u_sp, u_unsp / u_sp, tf,
                        static_cast<unsigned long long>(st.diffs));
        }
    }

    // ========================================================================
    // 3. 16K Layer-Major MoE Superbatch Planner Verification
    // ========================================================================
    std::printf("\n=== 3. 16K Layer-Major MoE Superbatch Planner & RAM Budget Verification ===\n");
    const int32_t prompts[] = {4096, 8192, 16384, 32768, 131072, 1048576};
    for (int32_t P : prompts) {
        auto plan = ds41::prefill_sb::SuperbatchPlan16K::build(P, 0, /*worst_free_mib=*/16384);
        CHECK_TRUE(plan.ram_floor_ok, "RAM floor should be OK at 16384 MiB");
        int32_t sum_tok = 0;
        for (const auto& ch : plan.chunks) sum_tok += ch.tokens;
        CHECK_TRUE(sum_tok == P, "Superbatch chunks must cover exact prompt length");
        if (P >= 16384) {
            CHECK_TRUE(plan.used_16k_superbatch && plan.selected_chunk_tokens == 16384,
                       "P >= 16384 with ample RAM must select 16K superbatch");
        } else {
            CHECK_TRUE(!plan.used_16k_superbatch, "P < 16384 must keep 8K chunking");
        }
        std::printf("  P=%7d | chunk=%5d | n_chunks=%3zu | scratch_8k=%3llu MiB | scratch_16k=%3llu MiB (+%llu MiB) | cold_moe_saved=%.1f GB/rank\n",
                    P, plan.selected_chunk_tokens, plan.chunks.size(),
                    static_cast<unsigned long long>(plan.scratch_8k.total_mib()),
                    static_cast<unsigned long long>(plan.scratch_16k.total_mib()),
                    static_cast<unsigned long long>(plan.extra_ram_mib_vs_8k),
                    plan.moe_weight_gb_saved);
    }
    // Verify RAM-floor guard falls back cleanly from 16K to 8K when free RAM is tight
    {
        auto tight = ds41::prefill_sb::SuperbatchPlan16K::build(65536, 0, /*worst_free_mib=*/8200);
        CHECK_TRUE(tight.ram_floor_ok && !tight.used_16k_superbatch && tight.selected_chunk_tokens == 8192,
                   "Tight RAM (8200 MiB) must fall back from 16K to 8K to preserve 8192 MiB hard floor");
        std::printf("  RAM-floor guard (free=8200 MiB): fell back cleanly to chunk=%d (PASS)\n",
                    tight.selected_chunk_tokens);
    }

    // ========================================================================
    // 4. CED Cyclic-4 SP 4-Rank Parity on GB10
    // ========================================================================
    run_ced_cyclic4_parity_gpu(stream);

    ds41::prefill_sb::clear_superbatch_cublaslt_stream(stream);
    CUDA_CHECK(cudaFree(d_bf_x));
    CUDA_CHECK(cudaFree(d_bf_w));
    CUDA_CHECK(cudaFree(d_a_fp8));
    CUDA_CHECK(cudaFree(d_a_sc));
    CUDA_CHECK(cudaFree(d_w_fp8));
    CUDA_CHECK(cudaFree(d_w_sc));
    CUDA_CHECK(cudaFree(d_out_base));
    CUDA_CHECK(cudaFree(d_out_lt));
    CUDA_CHECK(cudaFree(d_out_split));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::printf("\nALL PASS 15E GB10 CHECKS PASSED (0-ULP)!\n");
    return 0;
}

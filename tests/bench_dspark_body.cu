// ============================================================================
// tests/bench_dspark_body.cu — Pass 15D Standalone GB10 (sm_121a) 0-ULP
//   Bit-Exact Parity & Cold-L2 Benchmark for 3-Layer DSpark Body Optimization,
//   Noise-Row Deduplication, Fused mHC/Shared/MoE (`E=128, topk=3`), &
//   Compact 2064 B Top-256 Sorted Shortlist Merge
//
// Builds standalone on GB10 (`sm_121a`):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -Iinclude tests/bench_dspark_body.cu -o bench_dspark_body
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_dspark_body_opt.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

namespace {

using namespace ds41;
using namespace ds41::dspark_body_opt;
using namespace ds41::dspark_body_opt::detail;

constexpr int kSMs = 48;
constexpr int kVocabBench = 2048; // compact synthetic embed table for bench (real row stride = 5120)

// ============================================================================
// Synthetic Data Initializers & Cold-L2 Thrash
// ============================================================================

__global__ void fill_bf16_k(__nv_bfloat16* ptr, size_t n, uint32_t seed, float scale) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += st) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

__global__ void fill_f32_k(float* ptr, size_t n, uint32_t seed, float scale) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += st) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
    }
}

__global__ void fill_fp8_k(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += st) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}

__global__ void fill_u8_range_k(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += st) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void thrash_l2_k(const uint4* junk, size_t n_u4, uint32_t* sink) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (; i < n_u4; i += st) {
        const uint4 v = junk[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xCAFEBABEu) atomicXor(sink, acc);
}

// ============================================================================
// Verbatim Baseline DSpark Body Kernels from `src/ds41_tp4_runtime.cu`
// ============================================================================
namespace baseline {

__device__ __forceinline__ uint32_t ref_read_4sc(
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__global__ void rt_embed_mhc_init_kernel(
    const int32_t* __restrict__ token_ids, const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ h4_out, float* __restrict__ pre_mix_out,
    int M, int H, int vocab_size
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    if (d == 0) {
        pre_mix_out[m * 4 + 0] = 1.0f; pre_mix_out[m * 4 + 1] = 0.0f;
        pre_mix_out[m * 4 + 2] = 0.0f; pre_mix_out[m * 4 + 3] = 0.0f;
    }
    if (d >= H) return;
    int tok = token_ids[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __nv_bfloat16 bv = embed_w[static_cast<size_t>(tok) * H + d];
    const size_t base = static_cast<size_t>(m) * 4 * H;
    h4_out[base + 0 * H + d] = bv; h4_out[base + 1 * H + d] = bv;
    h4_out[base + 2 * H + d] = bv; h4_out[base + 3 * H + d] = bv;
}

__global__ void rt_mhc_rsqrt_kernel(
    const __nv_bfloat16* __restrict__ h4, float* __restrict__ out_rsqrt, int M, int H4, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint4* hm4 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4);
    const int n8 = H4 >> 3;
    double d_sq = 0.0;
    for (int i = tid; i < n8; i += blockDim.x) {
        const uint4 v = __ldg(hm4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        d_sq += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        d_sq += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        d_sq += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        d_sq += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    __shared__ double sm_w[8];
    if ((tid & 31) == 0) sm_w[tid >> 5] = d_sq;
    __syncthreads();
    if (tid == 0) {
        double tot = sm_w[0]+sm_w[1]+sm_w[2]+sm_w[3]+sm_w[4]+sm_w[5]+sm_w[6]+sm_w[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(H4) + static_cast<double>(eps)));
    }
}

__global__ void rt_mhc_project_smallm_f32_kernel(
    const __nv_bfloat16* __restrict__ h4, const float* __restrict__ hc_fn,
    const float* __restrict__ rsqrt_vals, float* __restrict__ out_mixes, int M, int H4
) {
    const int j = static_cast<int>(blockIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 8;
    const int m_cnt = min(8, M - m_base);
    if (j >= 24 || m_cnt <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int n4 = H4 >> 2;
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(j) * H4);
    const uint2* h2 = reinterpret_cast<const uint2*>(h4);
    const uint64_t ef = evict_first_pol();
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int c = tid; c < n4; c += 256) {
        const uint4 wu = ld_u4_pol(w4 + c, ef);
        const float4 wv = *reinterpret_cast<const float4*>(&wu);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const uint2 hv = __ldg(h2 + static_cast<size_t>(m_base + mi) * n4 + c);
                const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                acc[mi] = fmaf(h0.x, wv.x, fmaf(h0.y, wv.y, acc[mi]));
                acc[mi] = fmaf(h1.x, wv.z, fmaf(h1.y, wv.w, acc[mi]));
            }
        }
    }
    __shared__ float sm_w[8][8];
    const int wid = tid >> 5, lane = tid & 31;
    for (int mi = 0; mi < m_cnt; ++mi) {
        float v = acc[mi];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm_w[mi][wid] = v;
    }
    __syncthreads();
    if (tid < m_cnt) {
        const int gm = m_base + tid;
        float tot = (sm_w[tid][0]+sm_w[tid][1]) + (sm_w[tid][2]+sm_w[tid][3])
                  + (sm_w[tid][4]+sm_w[tid][5]) + (sm_w[tid][6]+sm_w[tid][7]);
        out_mixes[static_cast<size_t>(gm) * 24 + j] = tot * rsqrt_vals[gm];
    }
}

// Verbatim baseline `rt_mhc_project_fused_large_f32_kernel` (`grid = ceil(M/32)` -> 1..3 CTAs!)
__global__ __launch_bounds__(256, 2) void rt_mhc_project_fused_large_f32_kernel(
    const __nv_bfloat16* __restrict__ h4, const float* __restrict__ hc_fn,
    float* __restrict__ out_mixes, int M, int H4, float eps
) {
    constexpr int M_TILE = 32, N_TILE = 24, K_STEP = 64, SM_STRIDE = 72;
    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m_grp = warp_id >> 2, role = warp_id & 3, wm = m_grp * 16, wn = role * 8;
    const uint64_t ef = evict_first_pol(), el = evict_last_pol();

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_hi[2][N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_mid[2][N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_lo[2][N_TILE][SM_STRIDE];
    __shared__ float sm_rsqrt[M_TILE];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    double sq_acc = 0.0;

    auto load_k64 = [&](int k0, int buf) {
        const int r = tid >> 3, c8 = tid & 7, gm = m_cta + r;
        if (gm < M) cp_async_16b_pol(&smA[buf][r][c8 * 8], h4 + static_cast<size_t>(gm) * H4 + k0 + c8 * 8, ef);
        else *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        cp_async_commit();
        for (int u = tid; u < 384; u += 256) {
            const int rb = u >> 4, c4 = u & 15;
            const uint4 wu = ld_u4_pol(reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(rb) * H4 + k0 + c4 * 4), el);
            const float4 wf = *reinterpret_cast<const float4*>(&wu);
            const __nv_bfloat162 hi0 = __floats2bfloat162_rn(wf.x, wf.y), hi1 = __floats2bfloat162_rn(wf.z, wf.w);
            const float2 hf0 = __bfloat1622float2(hi0), hf1 = __bfloat1622float2(hi1);
            const float rx0 = wf.x - hf0.x, ry0 = wf.y - hf0.y, rx1 = wf.z - hf1.x, ry1 = wf.w - hf1.y;
            const __nv_bfloat162 mid0 = __floats2bfloat162_rn(rx0, ry0), mid1 = __floats2bfloat162_rn(rx1, ry1);
            const float2 mf0 = __bfloat1622float2(mid0), mf1 = __bfloat1622float2(mid1);
            const __nv_bfloat162 lo0 = __floats2bfloat162_rn(rx0 - mf0.x, ry0 - mf0.y);
            const __nv_bfloat162 lo1 = __floats2bfloat162_rn(rx1 - mf1.x, ry1 - mf1.y);
            const int col = c4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&smB_hi[buf][rb][col + 0]) = hi0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_hi[buf][rb][col + 2]) = hi1;
            *reinterpret_cast<__nv_bfloat162*>(&smB_mid[buf][rb][col + 0]) = mid0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_mid[buf][rb][col + 2]) = mid1;
            *reinterpret_cast<__nv_bfloat162*>(&smB_lo[buf][rb][col + 0]) = lo0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_lo[buf][rb][col + 2]) = lo1;
        }
    };

    const int n_steps = H4 / K_STEP;
    int cur = 0;
    load_k64(0, cur); cp_async_wait0(); __syncthreads();
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) load_k64((step + 1) * K_STEP, nxt);
        if (role < 3) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + 8 + t * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&smB_hi[cur][wn + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&smB_hi[cur][wn + g][ko + 8 + t * 2]));
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&smB_mid[cur][wn + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&smB_mid[cur][wn + g][ko + 8 + t * 2]));
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3,
                    *reinterpret_cast<const uint32_t*>(&smB_lo[cur][wn + g][ko + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&smB_lo[cur][wn + g][ko + 8 + t * 2]));
            }
        } else {
            const int r = wm + (lane >> 1), c8_0 = (lane & 1) * 4;
            float local_sq = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][r][(c8_0 + blk) * 8]);
                const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[k]));
                    local_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, local_sq));
                }
            }
            sq_acc += static_cast<double>(local_sq);
        }
        if (step + 1 < n_steps) { cp_async_wait0(); __syncthreads(); }
        cur = nxt;
    }
    if (role == 3) {
        sq_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_acc, 1);
        if ((lane & 1) == 0) sm_rsqrt[wm + (lane >> 1)] = static_cast<float>(1.0 / sqrt(sq_acc / static_cast<double>(H4) + static_cast<double>(eps)));
    }
    __syncthreads();
    if (role < 3) {
        const int r0 = wm + g, r1 = r0 + 8, gm0 = m_cta + r0, gm1 = m_cta + r1, c0 = wn + t * 2;
        if (gm0 < M) { const float rs = sm_rsqrt[r0]; out_mixes[static_cast<size_t>(gm0)*24+c0] = d0*rs; out_mixes[static_cast<size_t>(gm0)*24+c0+1] = d1*rs; }
        if (gm1 < M) { const float rs = sm_rsqrt[r1]; out_mixes[static_cast<size_t>(gm1)*24+c0] = d2*rs; out_mixes[static_cast<size_t>(gm1)*24+c0+1] = d3*rs; }
    }
}

__global__ void rt_mhc_split_sinkhorn_kernel(
    const float* __restrict__ mixes, const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb, int M
) {
    const int m = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (m >= M || tid >= 16) return;
    const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    const float* mx = mixes + static_cast<size_t>(m) * 24;
    if (tid < 4) {
        out_pre[m * 4 + tid]  = (1.0f / (1.0f + expf(-(mx[tid] * sc0 + hc_base[tid])))) + kHcEps;
        out_post[m * 4 + tid] = 2.0f / (1.0f + expf(-(mx[4 + tid] * sc1 + hc_base[4 + tid])));
    }
    const int r = tid >> 2, c = tid & 3, r_base = r << 2;
    float v = mx[8 + tid] * sc2 + hc_base[8 + tid];
    {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base+0), r1 = __shfl_sync(0xFFFFu, v, r_base+1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base+2), r3 = __shfl_sync(0xFFFFu, v, r_base+3);
        const float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        const float e0 = __shfl_sync(0xFFFFu, ev, r_base+0), e1 = __shfl_sync(0xFFFFu, ev, r_base+1);
        const float e2 = __shfl_sync(0xFFFFu, ev, r_base+2), e3 = __shfl_sync(0xFFFFu, ev, r_base+3);
        v = ev / (e0 + e1 + e2 + e3) + kHcEps;
    }
    {
        const float c0 = __shfl_sync(0xFFFFu, v, 0+c), c1 = __shfl_sync(0xFFFFu, v, 4+c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8+c), c3 = __shfl_sync(0xFFFFu, v, 12+c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base+0), r1 = __shfl_sync(0xFFFFu, v, r_base+1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base+2), r3 = __shfl_sync(0xFFFFu, v, r_base+3);
        v /= (r0 + r1 + r2 + r3 + kHcEps);
        const float c0 = __shfl_sync(0xFFFFu, v, 0+c), c1 = __shfl_sync(0xFFFFu, v, 4+c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8+c), c3 = __shfl_sync(0xFFFFu, v, 12+c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + tid] = v;
}

__global__ void rt_mhc_pre_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h4, const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ x_out,
    int M, int H, float eps, __nv_bfloat16* __restrict__ x_pre_out = nullptr
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const float w0 = pre_mix[m*4+0], w1 = pre_mix[m*4+1], w2 = pre_mix[m*4+2], w3 = pre_mix[m*4+3];
    __shared__ __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ double sm_w[8];
    __shared__ float sm_inv_rms;
    const uint4* s0 = reinterpret_cast<const uint4*>(h4 + base + 0 * H);
    const uint4* s1 = reinterpret_cast<const uint4*>(h4 + base + 1 * H);
    const uint4* s2 = reinterpret_cast<const uint4*>(h4 + base + 2 * H);
    const uint4* s3 = reinterpret_cast<const uint4*>(h4 + base + 3 * H);
    uint4* sm4 = reinterpret_cast<uint4*>(sm_x);
    const int n8 = H >> 3;
    double d_sq = 0.0;
    for (int i = tid; i < n8; i += 256) {
        const uint4 v0 = __ldg(s0+i), v1 = __ldg(s1+i), v2 = __ldg(s2+i), v3 = __ldg(s3+i);
        const uint32_t a0[4]={v0.x,v0.y,v0.z,v0.w}, a1[4]={v1.x,v1.y,v1.z,v1.w};
        const uint32_t a2[4]={v2.x,v2.y,v2.z,v2.w}, a3[4]={v3.x,v3.y,v3.z,v3.w};
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(w0*f0.x+w1*f1.x+w2*f2.x+w3*f3.x, w0*f0.y+w1*f1.y+w2*f2.y+w3*f3.y);
            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
            const float2 bf = __bfloat1622float2(b2);
            d_sq += static_cast<double>(bf.x)*static_cast<double>(bf.x) + static_cast<double>(bf.y)*static_cast<double>(bf.y);
        }
        sm4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (x_pre_out != nullptr) {
        uint4* pre4 = reinterpret_cast<uint4*>(x_pre_out + static_cast<size_t>(m) * H);
        for (int i = tid; i < n8; i += 256) pre4[i] = sm4[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    if ((tid & 31) == 0) sm_w[tid >> 5] = d_sq;
    __syncthreads();
    if (tid == 0) {
        double tot = sm_w[0]+sm_w[1]+sm_w[2]+sm_w[3]+sm_w[4]+sm_w[5]+sm_w[6]+sm_w[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;
    uint4* dst4 = reinterpret_cast<uint4*>(x_out + static_cast<size_t>(m) * H);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    for (int i = tid; i < n8; i += 256) {
        const uint4 xv = sm4[i], wv = __ldg(nw4 + i);
        const uint32_t xa[4]={xv.x,xv.y,xv.z,xv.w}, wa[4]={wv.x,wv.y,wv.z,wv.w};
        uint32_t oa[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
            const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(fw.x*(fx.x*inv_rms), fw.y*(fx.y*inv_rms));
            oa[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        dst4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
    }
}

__global__ void rt_mhc_post_update_kernel(
    const __nv_bfloat16* __restrict__ h4_in, const float* __restrict__ sub_out,
    const float* __restrict__ hc_post, const float* __restrict__ hc_comb,
    __nv_bfloat16* __restrict__ h4_out, int M, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (m >= M || d >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 0*H + d));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 1*H + d));
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 2*H + d));
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 3*H + d));
    const uint32_t a0[4]={v0.x,v0.y,v0.z,v0.w}, a1[4]={v1.x,v1.y,v1.z,v1.w};
    const uint32_t a2[4]={v2.x,v2.y,v2.z,v2.w}, a3[4]={v3.x,v3.y,v3.z,v3.w};
    float2 s0[4], s1[4], s2[4], s3[4], sub[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s0[k]=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
        s1[k]=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
        s2[k]=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
        s3[k]=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
    }
    const float4 slo = __ldg(reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m)*H + d));
    const float4 shi = __ldg(reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m)*H + d + 4));
    sub[0]=__bfloat1622float2(__floats2bfloat162_rn(slo.x,slo.y));
    sub[1]=__bfloat1622float2(__floats2bfloat162_rn(slo.z,slo.w));
    sub[2]=__bfloat1622float2(__floats2bfloat162_rn(shi.x,shi.y));
    sub[3]=__bfloat1622float2(__floats2bfloat162_rn(shi.z,shi.w));
    const float* ds = hc_comb + static_cast<size_t>(m)*16;
    const float* hp = hc_post + static_cast<size_t>(m)*4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float c0=ds[0*4+r], c1=ds[1*4+r], c2=ds[2*4+r], c3=ds[3*4+r], pr=hp[r];
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                c0*s0[k].x+c1*s1[k].x+c2*s2[k].x+c3*s3[k].x+pr*sub[k].x,
                c0*s0[k].y+c1*s1[k].y+c2*s2[k].y+c3*s3[k].y+pr*sub[k].y);
            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(h4_out + base + r*H + d) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__global__ void rt_act_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc, int M, int K
) {
    const int m = static_cast<int>(blockIdx.y);
    const int nb = static_cast<int>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int lane = static_cast<int>(threadIdx.x);
    const int n_blks = K >> 5;
    if (m >= M || nb >= n_blks) return;
    const int d = nb * 32 + lane;
    const float v = __bfloat162float(__ldg(x + static_cast<size_t>(m) * K + d));
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint8_t s = ue8m0_from_amax_fp8(amax);
    out_fp8[static_cast<size_t>(m) * K + d] = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * ue8m0_to_inv_float(s))));
    if (lane == 0) out_sc[static_cast<size_t>(m) * n_blks + nb] = s;
}

__global__ void rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc, int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    __shared__ double sm_sq[256];
    double s = 0.0;
    for (int d = tid; d < D; d += 256) {
        const double v = static_cast<double>(__bfloat162float(xm[d]));
        s += v * v;
    }
    sm_sq[tid] = s;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sm_sq[tid] += sm_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_sq[0] / static_cast<double>(D) + static_cast<double>(eps)));
    const int n_blks = D >> 5, wid = tid >> 5, lane = tid & 31;
    for (int b = wid; b < n_blks; b += 8) {
        const int d = b * 32 + lane;
        const __nv_bfloat16 bv = __float2bfloat16_rn(__bfloat162float(__ldg(nw + d)) * (__bfloat162float(xm[d]) * inv_rms));
        xm[d] = bv;
        const float fv = __bfloat162float(bv);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t sc = ue8m0_from_amax_fp8(amax);
        out_fp8[static_cast<size_t>(m) * D + d] = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * ue8m0_to_inv_float(sc))));
        if (lane == 0) out_sc[static_cast<size_t>(m) * n_blks + b] = sc;
    }
}

__global__ void rt_rope_tail64_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32, int M, int num_heads, int D, bool inverse
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int pair = static_cast<int>(threadIdx.x);
    if (m >= M || h >= num_heads || pair >= 32) return;
    float sn, cs;
    sincosf(static_cast<float>(__ldg(positions + m)) * __ldg(freqs32 + pair), &sn, &cs);
    if (inverse) sn = -sn;
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(x + (static_cast<size_t>(m) * num_heads + h) * D + (D - 64)) + pair;
    const float2 v = __bfloat1622float2(*p2);
    *p2 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)), __fmaf_rn(cs, v.y, __fmul_rn(sn, v.x)));
}

__global__ void rt_dspark_kv_norm_rope_qdq_kernel(
    __nv_bfloat16* __restrict__ kv_buf, const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32, int N, float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ double sm_sq[256];
    const __nv_bfloat16 b0 = xm[tid], b1 = xm[tid + 256];
    sm_x[tid] = b0; sm_x[tid + 256] = b1;
    const double v0 = static_cast<double>(__bfloat162float(b0)), v1 = static_cast<double>(__bfloat162float(b1));
    sm_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm_sq[tid] += sm_sq[tid + s]; __syncthreads(); }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_sq[0] / static_cast<double>(kHeadDim) + static_cast<double>(eps)));
    sm_x[tid]       = __float2bfloat16(__bfloat162float(__ldg(kv_norm_w + tid)) * (__bfloat162float(b0) * inv_rms));
    sm_x[tid + 256] = __float2bfloat16(__bfloat162float(__ldg(kv_norm_w + tid + 256)) * (__bfloat162float(b1) * inv_rms));
    __syncthreads();
    const int pos = __ldg(positions + row);
    if (tid < 32) {
        float sn, cs; sincosf(static_cast<float>(pos) * __ldg(freqs32 + tid), &sn, &cs);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();
    const int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d = (wid + pass * 8) * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = ue8m0_from_amax_fp8(amax);
        const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * ue8m0_to_inv_float(s))));
        xm[d] = __float2bfloat16(fp8_e4m3_to_float(q) * ue8m0_to_float(s));
    }
}

__global__ void rt_dspark_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_local, const __nv_bfloat16* __restrict__ win_kv_pool,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ win_start, const int32_t* __restrict__ win_count,
    const __nv_bfloat16* __restrict__ draft_kv, const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ O_local, float softmax_scale, int B, int blk, int H_local
) {
    const int m_d = static_cast<int>(blockIdx.y);
    const int hd = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m_d >= B * blk || hd >= H_local) return;
    const int lane = static_cast<int>(threadIdx.x), b = m_d / blk;
    auto unpack_u4 = [](const uint4& v, float out[8]) {
        const float2 f0=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        out[0]=f0.x; out[1]=f0.y; out[2]=f1.x; out[3]=f1.y; out[4]=f2.x; out[5]=f2.y; out[6]=f3.x; out[7]=f3.y;
    };
    const uint4* q4 = reinterpret_cast<const uint4*>(Q_local + (static_cast<size_t>(m_d)*H_local + hd)*kHeadDim);
    float q_reg[16], o_acc[16];
    unpack_u4(__ldg(q4 + lane), q_reg); unpack_u4(__ldg(q4 + 32 + lane), q_reg + 8);
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = softmax_scale * kLog2E;
    float m_max = attn_sink[hd] * kLog2E, l_sum = 1.0f;
    auto attend_vec = [&](const __nv_bfloat16* kv_ptr) {
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        float kv_reg[16]; unpack_u4(__ldg(kv4 + lane), kv_reg); unpack_u4(__ldg(kv4 + 32 + lane), kv_reg + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float lg = dot * scale_log2, nm = fmaxf(m_max, lg);
        const float eo = exp2f(m_max - nm), en = exp2f(lg - nm);
        l_sum = fmaf(l_sum, eo, en);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = fmaf(o_acc[i], eo, en * kv_reg[i]);
        m_max = nm;
    };
    const int slot = slot_ids[b], w_start = win_start[b], w_cnt = win_count[b];
    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot) * kSwaWindow * kHeadDim;
    for (int t = 0; t < w_cnt; ++t) attend_vec(slot_win + static_cast<size_t>((w_start + t) & (kSwaWindow - 1)) * kHeadDim);
    const __nv_bfloat16* draft_base = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;
    for (int j = 0; j < blk; ++j) attend_vec(draft_base + static_cast<size_t>(j) * kHeadDim);
    const float inv_l = 1.0f / l_sum;
    auto pack_u4 = [&](const float in[8]) -> uint4 {
        const __nv_bfloat162 b0=__floats2bfloat162_rn(in[0]*inv_l,in[1]*inv_l);
        const __nv_bfloat162 b1=__floats2bfloat162_rn(in[2]*inv_l,in[3]*inv_l);
        const __nv_bfloat162 b2=__floats2bfloat162_rn(in[4]*inv_l,in[5]*inv_l);
        const __nv_bfloat162 b3=__floats2bfloat162_rn(in[6]*inv_l,in[7]*inv_l);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                          *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
    };
    uint4* o4 = reinterpret_cast<uint4*>(O_local + (static_cast<size_t>(m_d)*H_local + hd)*kHeadDim);
    o4[lane] = pack_u4(o_acc); o4[32 + lane] = pack_u4(o_acc + 8);
}

__global__ void rt_shared_swiglu_clamp_bf16_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, __nv_bfloat16* __restrict__ act_bf16, int total
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    const float g = fminf(gate[idx], kSwiGluLimit);
    const float u = fmaxf(-kSwiGluLimit, fminf(up[idx], kSwiGluLimit));
    act_bf16[idx] = __float2bfloat16(__fmul_rn(g / (1.0f + expf(-g)), u));
}

__global__ void rt_router_topk_generic_canonical_kernel(
    const float* __restrict__ raw_scores, const float* __restrict__ gate_bias,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights, int M, int E, int topk
) {
    const int m = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const float* rs = raw_scores + static_cast<size_t>(m) * E;
    const int n_tiles = (E + 31) >> 5;
    float r_reg[4], b_reg[4];
    for (int t = 0; t < n_tiles; ++t) {
        const int e = t * 32 + lane;
        if (e < E) { r_reg[t] = rs[e]; b_reg[t] = r_reg[t] + gate_bias[e]; }
        else { r_reg[t] = 0.0f; b_reg[t] = -1e30f; }
    }
    uint32_t used_mask = 0u;
    int32_t top_id[8]; float top_r[8];
    for (int k = 0; k < topk; ++k) {
        float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
        for (int t = 0; t < n_tiles; ++t) {
            const int ce = t * 32 + lane;
            if (ce < E && (used_mask & (1u << t)) == 0u) {
                if (b_reg[t] > lb || (b_reg[t] == lb && ce < le)) { lb = b_reg[t]; lr = r_reg[t]; le = ce; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
        }
        if (le < E && (le & 31) == lane) used_mask |= (1u << (le >> 5));
        if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
    }
    if (lane == 0) {
        double denom = 1e-20;
        for (int k = 0; k < topk; ++k) denom += static_cast<double>(top_r[k]);
        for (int i = 0; i < topk; ++i)
            for (int j = i + 1; j < topk; ++j)
                if (top_id[j] < top_id[i]) { int32_t ti=top_id[i]; top_id[i]=top_id[j]; top_id[j]=ti; float tr=top_r[i]; top_r[i]=top_r[j]; top_r[j]=tr; }
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = top_id[k];
            out_weights[m * topk + k] = static_cast<float>((static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
        }
    }
}

__global__ void rt_moe_pack_csr_generic_kernel(
    const int32_t* __restrict__ eids, const float* __restrict__ rw, int M, int E, int topk,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, int32_t* __restrict__ out_num_active
) {
    const int tid = static_cast<int>(threadIdx.x), n_pairs = M * topk;
    __shared__ int32_t sm_counts[kDsparkRoutedExperts], sm_cursor[kDsparkRoutedExperts];
    for (int e = tid; e < E; e += blockDim.x) { sm_counts[e] = 0; sm_cursor[e] = 0; }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += blockDim.x) {
        const int e = eids[i];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int n_act = 0, off = 0;
        expert_offs[0] = 0;
        for (int e = 0; e < E; ++e) {
            if (sm_counts[e] > 0) {
                active_exp[n_act] = e; sm_cursor[e] = off; off += sm_counts[e];
                ++n_act; expert_offs[n_act] = off;
            }
        }
        for (int ei = n_act; ei < E; ++ei) { active_exp[ei] = 0; expert_offs[ei + 1] = off; }
        out_num_active[0] = n_act;
    }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        if (sm_counts[e] == 0) continue;
        int dst = sm_cursor[e];
        for (int i = 0; i < n_pairs; ++i) {
            if (eids[i] == e) {
                expert_rows[dst] = i / topk; pair_rw[dst] = rw[i]; tok_to_pairs[i] = dst; ++dst;
            }
        }
    }
}

template <int M_SUB, int N_WARPS>
__global__ void rt_moe_exact1214_w1w3_swiglu_quant_kernel(
    const uint8_t* __restrict__ x_fp8, const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows, const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs, const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs, const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs, const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out, uint8_t* __restrict__ act_sc_out, int K, int N
) {
    constexpr int M_TILE = M_SUB * 16, N_TILE = N_WARPS * 8, THREADS = N_WARPS * 32;
    const int ei = static_cast<int>(blockIdx.y), n_tile = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = expert_offs[ei], p1 = expert_offs[ei + 1], m_cnt = p1 - p0;
    if (m_cnt <= 0) return;
    const int e = active_exp[ei], g_n = n_tile + warp_id * 8 + g;
    const bool n_valid = (g_n < N);
    const int k_blocks = K >> 5, k128 = k_blocks >> 2, safe_n = n_valid ? g_n : 0;
    const uint4* w1_row = reinterpret_cast<const uint4*>(w1_ptrs[e] + static_cast<size_t>(safe_n) * (K >> 1));
    const uint4* w3_row = reinterpret_cast<const uint4*>(w3_ptrs[e] + static_cast<size_t>(safe_n) * (K >> 1));
    const uint8_t *s1_e = s1_ptrs[e], *s3_e = s3_ptrs[e];
    const uint32_t *o1_e = s1_offs ? s1_offs[e] : nullptr, *o3_e = s3_offs ? s3_offs[e] : nullptr;

    __shared__ __align__(16) union { uint8_t smA[2][M_TILE][128]; float smAct[M_TILE][64]; } smem;
    __shared__ __align__(16) uint8_t smSFA[2][M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float sm_rw[M_TILE];
    const uint64_t ef = evict_first_pol(), el = evict_last_pol();

    auto swiz = [](int row, int bc) -> int { return (((bc >> 4) ^ (row & 7)) << 4) | (bc & 15); };
    auto load_a = [&](int st, int kb0) {
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * 8; u += THREADS) {
            const int mr = u >> 3, c16 = u & 7, rid = sm_rids[mr];
            uint4 v = (rid >= 0) ? ld_u4_pol(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rid)*K + kb0*32) + c16, el) : make_uint4(0u,0u,0u,0u);
            reinterpret_cast<uint4*>(smem.smA[st][mr])[c16 ^ (mr & 7)] = v;
        }
        for (int mr = static_cast<int>(threadIdx.x); mr < M_TILE; mr += THREADS) {
            const int rid = sm_rids[mr];
            *reinterpret_cast<uint32_t*>(smSFA[st][mr]) = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_scale + static_cast<size_t>(rid)*k_blocks + kb0)) : 0x7F7F7F7Fu;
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
        float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB], u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) g0[ms]=g1[ms]=g2[ms]=g3[ms]=u0[ms]=u1[ms]=u2[ms]=u3[ms]=0.0f;
        load_a(0, 0);
        uint4 w1_c = n_valid ? ld_u4_pol(w1_row + t, w_pol) : make_uint4(0u,0u,0u,0u);
        uint4 w3_c = n_valid ? ld_u4_pol(w3_row + t, w_pol) : make_uint4(0u,0u,0u,0u);
        uint32_t s1_c = (n_valid && t == 0) ? ref_read_4sc(s1_e, o1_e, safe_n, 0, k_blocks) : 0x7F7F7F7Fu;
        uint32_t s3_c = (n_valid && t == 0) ? ref_read_4sc(s3_e, o3_e, safe_n, 0, k_blocks) : 0x7F7F7F7Fu;
        __syncthreads();
        for (int kc = 0; kc < k128; ++kc) {
            const int cur = kc & 1, nxt = cur ^ 1;
            uint4 w1_n = make_uint4(0u,0u,0u,0u), w3_n = make_uint4(0u,0u,0u,0u);
            uint32_t s1_n = 0x7F7F7F7Fu, s3_n = 0x7F7F7F7Fu;
            if (kc + 1 < k128) {
                const int kbn = (kc + 1) * 4;
                load_a(nxt, kbn);
                if (n_valid) {
                    w1_n = ld_u4_pol(w1_row + kbn + t, w_pol); w3_n = ld_u4_pol(w3_row + kbn + t, w_pol);
                    if (t == 0) { s1_n = ref_read_4sc(s1_e, o1_e, safe_n, kbn, k_blocks); s3_n = ref_read_4sc(s3_e, o3_e, safe_n, kbn, k_blocks); }
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b10, b11, b30, b31;
                expand_8fp4_to_mxf8f6f4_b(ref_extract_blk_for_lane(w1_c, g, t, ks), b10, b11);
                expand_8fp4_to_mxf8f6f4_b(ref_extract_blk_for_lane(w3_c, g, t, ks), b30, b31);
                const uint32_t sfb1 = __shfl_sync(0xFFFFFFFFu, (s1_c >> (ks * 8)) & 0xFFu, g * 4);
                const uint32_t sfb3 = __shfl_sync(0xFFFFFFFFu, (s3_c >> (ks * 8)) & 0xFFu, g * 4);
                const int ac = ks * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g, r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz(r0, ac + t * 4)]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz(r1, ac + t * 4)]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz(r0, ac + 16 + t * 4)]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz(r1, ac + 16 + t * 4)]);
                    const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
                    ref_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                    ref_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, b30, b31, sfa, sfb3);
                }
            }
            w1_c = w1_n; w3_c = w3_n; s1_c = s1_n; s3_c = s3_n;
            if (kc + 1 < k128) __syncthreads();
        }
        __syncthreads();
        const int lc0 = warp_id * 8 + t * 2;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int r0 = ms * 16 + g, r1 = r0 + 8;
            if (r0 < m_valid) {
                smem.smAct[r0][lc0]     = ds41::decode_moe_opt::detail::exact1214_swiglu_rw(g0[ms], u0[ms], sm_rw[r0]);
                smem.smAct[r0][lc0 + 1] = ds41::decode_moe_opt::detail::exact1214_swiglu_rw(g1[ms], u1[ms], sm_rw[r0]);
            }
            if (r1 < m_valid) {
                smem.smAct[r1][lc0]     = ds41::decode_moe_opt::detail::exact1214_swiglu_rw(g2[ms], u2[ms], sm_rw[r1]);
                smem.smAct[r1][lc0 + 1] = ds41::decode_moe_opt::detail::exact1214_swiglu_rw(g3[ms], u3[ms], sm_rw[r1]);
            }
        }
        __syncthreads();
        const int n_blocks = N >> 5;
        for (int mr = warp_id; mr < m_valid; mr += N_WARPS) {
            for (int sb = 0; sb < (N_TILE >> 5); ++sb) {
                const int col_base = n_tile + sb * 32;
                if (col_base >= N) continue;
                const float v = smem.smAct[mr][sb * 32 + lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                act_fp8_out[pair_idx * N + col_base + lane] = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * ue8m0_to_inv_float(s))));
                if (lane == 0) act_sc_out[pair_idx * n_blocks + (col_base >> 5)] = s;
            }
        }
        __syncthreads();
    }
}

template <int M_SUB, int N_LOOPS>
__global__ void rt_moe_exact1214_w2_resident_kernel(
    const uint8_t* __restrict__ act_fp8, const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs, const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs, const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32, int K, int N
) {
    constexpr int M_TILE = M_SUB * 16, SM_STRIDE = 592;
    const int ei = static_cast<int>(blockIdx.y), n_cta_base = static_cast<int>(blockIdx.x) * (N_LOOPS * 32);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = expert_offs[ei], p1 = expert_offs[ei + 1], m_cnt = p1 - p0;
    if (m_cnt <= 0) return;
    const int e = active_exp[ei], k_blocks = K >> 5, u4_row = K >> 4;
    const uint8_t *w2_e = w2_ptrs[e], *s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    __shared__ __align__(16) uint8_t smA[M_TILE][SM_STRIDE];
    __shared__ uint8_t smSFA[M_TILE][20];
    const uint64_t ef = evict_first_pol(), el = evict_last_pol();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * u4_row; u += 128) {
            const int mr = u / u4_row, c16 = u - mr * u4_row;
            reinterpret_cast<uint4*>(smA[mr])[c16] = (mr < m_valid)
                ? __ldg(reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * k_blocks; u += 128) {
            const int mr = u / k_blocks, kb = u - mr * k_blocks;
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
            const uint4* w2_row = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(safe_n) * (K >> 1));
            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms]=d1[ms]=d2[ms]=d3[ms]=0.0f;
            uint4 wb_c = (n_valid && t < min(4, k_blocks)) ? ld_u4_pol(w2_row + t, w_pol) : make_uint4(0u,0u,0u,0u);
            uint32_t s4_c = (n_valid && t == 0) ? ref_read_4sc(s2_e, o2_e, safe_n, 0, k_blocks) : 0x7F7F7F7Fu;
            for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
                const int rem = min(4, k_blocks - kb0);
                uint4 wb_n = make_uint4(0u,0u,0u,0u); uint32_t s4_n = 0x7F7F7F7Fu;
                if (kb0 + 4 < k_blocks && n_valid) {
                    if (t < min(4, k_blocks - (kb0 + 4))) wb_n = ld_u4_pol(w2_row + kb0 + 4 + t, w_pol);
                    if (t == 0) s4_n = ref_read_4sc(s2_e, o2_e, safe_n, kb0 + 4, k_blocks);
                }
                for (int ks = 0; ks < rem; ++ks) {
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(ref_extract_blk_for_lane(wb_c, g, t, ks), b0, b1);
                    const uint32_t sfb = __shfl_sync(0xFFFFFFFFu, (s4_c >> (ks * 8)) & 0xFFu, g * 4);
                    const int kb = kb0 + ks, ac = kb * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g, r1 = r0 + 8;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][ac + t * 4]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][ac + t * 4]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][ac + 16 + t * 4]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][ac + 16 + t * 4]);
                        ref_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, smSFA[(t&1)?r1:r0][kb], sfb);
                    }
                }
                wb_c = wb_n; s4_c = s4_n;
            }
            const int c0 = n_col_warp + t * 2;
            if (c0 + 1 < N) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr0 = ms * 16 + g, mr1 = mr0 + 8;
                    if (mr0 < m_valid) { float* d = pair_out_f32 + static_cast<size_t>(p0+m_off+mr0)*N + c0; d[0]=d0[ms]; d[1]=d1[ms]; }
                    if (mr1 < m_valid) { float* d = pair_out_f32 + static_cast<size_t>(p0+m_off+mr1)*N + c0; d[0]=d2[ms]; d[1]=d3[ms]; }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void rt_moe_canonical_combine_generic_kernel(
    const float* __restrict__ pair_out_f32, const int32_t* __restrict__ tok_to_pairs,
    const float* __restrict__ shared_out, float* __restrict__ moe_out, int M, int H, int topk
) {
    const int m = static_cast<int>(blockIdx.y), h = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || h >= H) return;
    float acc = shared_out ? shared_out[static_cast<size_t>(m) * H + h] : 0.0f;
    const int32_t* pids = tok_to_pairs + static_cast<size_t>(m) * topk;
    for (int k = 0; k < topk; ++k) {
        const int p = pids[k];
        if (p >= 0) acc = __fadd_rn(acc, pair_out_f32[static_cast<size_t>(p) * H + h]);
    }
    moe_out[static_cast<size_t>(m) * H + h] = acc;
}

// Generic baseline MXFP8 dense linear (wraps `rt_linear_mxfp8_tc_decode_p12_kernel` with EPILOGUE_MODE=0)
template <bool OUT_BF16>
void launch_linear_mxfp8(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W_fp8, const uint8_t* W_sc,
    void* C_out, int M, int N, int K,
    int groups, int a_row_stride, int a_grp_off, int c_row_stride, int c_grp_off, int w_grp_stride,
    cudaStream_t stream
) {
    if (M <= 16) {
        ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<OUT_BF16, 1, 4, 8, 2, 0>
            <<<dim3((N + 31) / 32, 1, groups), 128, 0, stream>>>(
                A_fp8, A_sc, W_fp8, W_sc, C_out, M, N, K, 0, 0, K, a_row_stride, a_grp_off, c_row_stride, c_grp_off, w_grp_stride);
    } else if (M <= 32) {
        ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<OUT_BF16, 2, 4, 8, 2, 0>
            <<<dim3((N + 31) / 32, 1, groups), 256, 0, stream>>>(
                A_fp8, A_sc, W_fp8, W_sc, C_out, M, N, K, 0, 0, K, a_row_stride, a_grp_off, c_row_stride, c_grp_off, w_grp_stride);
    } else {
        const int my = (M + 63) / 64;
        ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<OUT_BF16, 4, 2, 8, 2, 0>
            <<<dim3((N + 15) / 16, my, groups), 256, 0, stream>>>(
                A_fp8, A_sc, W_fp8, W_sc, C_out, M, N, K, 0, 0, K, a_row_stride, a_grp_off, c_row_stride, c_grp_off, w_grp_stride);
    }
}

} // namespace baseline

// ============================================================================
// Hybrid Scale Pool Builder (80% 1-bit, 19% 2-bit, 1% raw — exact 1214 mix!)
// ============================================================================
struct ExpertPool {
    int E = 0, H = 0, I_rank = 0;
    bool hybrid = true;
    uint8_t *w1 = nullptr, *w3 = nullptr, *w2 = nullptr;
    uint8_t *s1 = nullptr, *s3 = nullptr, *s2 = nullptr;
    uint32_t *o1 = nullptr, *o3 = nullptr, *o2 = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_w3_ptrs = nullptr, **d_w2_ptrs = nullptr;
    const uint8_t **d_s1_ptrs = nullptr, **d_s3_ptrs = nullptr, **d_s2_ptrs = nullptr;
    const uint32_t **d_o1_ptrs = nullptr, **d_o3_ptrs = nullptr, **d_o2_ptrs = nullptr;

    void init(int E_, int H_, int I_, bool hybrid_, uint32_t seed) {
        E = E_; H = H_; I_rank = I_; hybrid = hybrid_;
        const size_t w1_e = static_cast<size_t>(I_rank) * (H >> 1);
        const size_t w2_e = static_cast<size_t>(H) * (I_rank >> 1);
        CHECK_CUDA(cudaMalloc(&w1, static_cast<size_t>(E) * w1_e));
        CHECK_CUDA(cudaMalloc(&w3, static_cast<size_t>(E) * w1_e));
        CHECK_CUDA(cudaMalloc(&w2, static_cast<size_t>(E) * w2_e));
        fill_u8_range_k<<<256, 256>>>(w1, static_cast<size_t>(E) * w1_e, seed + 1, 0xFFu, 0u);
        fill_u8_range_k<<<256, 256>>>(w3, static_cast<size_t>(E) * w1_e, seed + 2, 0xFFu, 0u);
        fill_u8_range_k<<<256, 256>>>(w2, static_cast<size_t>(E) * w2_e, seed + 3, 0xFFu, 0u);

        auto build_scales = [&](int rows, int cols_kb, uint8_t*& d_blob, uint32_t*& d_offs,
                                std::vector<size_t>& e_blob_offs, uint32_t sseed) {
            std::mt19937 rng(sseed);
            if (!hybrid) {
                const size_t per_e = static_cast<size_t>(rows) * cols_kb;
                std::vector<uint8_t> h_s(static_cast<size_t>(E) * per_e);
                for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = static_cast<uint8_t>(122 + (rng() & 7));
                CHECK_CUDA(cudaMalloc(&d_blob, h_s.size()));
                CHECK_CUDA(cudaMemcpy(d_blob, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
                d_offs = nullptr;
                e_blob_offs.resize(E);
                for (int e = 0; e < E; ++e) e_blob_offs[e] = static_cast<size_t>(e) * per_e;
                return;
            }
            std::vector<uint8_t> h_blob;
            std::vector<uint32_t> h_offs(static_cast<size_t>(E) * rows);
            e_blob_offs.resize(E);
            for (int e = 0; e < E; ++e) {
                e_blob_offs[e] = h_blob.size();
                size_t cur_off = 0;
                for (int r = 0; r < rows; ++r) {
                    h_offs[static_cast<size_t>(e) * rows + r] = static_cast<uint32_t>(cur_off);
                    const uint32_t roll = rng() % 100;
                    if (roll < 80) {
                        const int nb = (cols_kb + 7) >> 3;
                        h_blob.push_back(1u);
                        h_blob.push_back(static_cast<uint8_t>(123 + (rng() & 3)));
                        for (int b = 0; b < nb; ++b) h_blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
                        cur_off += 2 + nb;
                    } else if (roll < 99) {
                        const int nb = (cols_kb + 3) >> 2;
                        h_blob.push_back(2u);
                        h_blob.push_back(static_cast<uint8_t>(122 + (rng() & 3)));
                        for (int b = 0; b < nb; ++b) h_blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
                        cur_off += 2 + nb;
                    } else {
                        h_blob.push_back(0u);
                        for (int b = 0; b < cols_kb; ++b) h_blob.push_back(static_cast<uint8_t>(122 + (rng() & 7)));
                        cur_off += 1 + cols_kb;
                    }
                }
            }
            CHECK_CUDA(cudaMalloc(&d_blob, h_blob.size()));
            CHECK_CUDA(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc(&d_offs, h_offs.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        };

        std::vector<size_t> s1_eo, s3_eo, s2_eo;
        build_scales(I_rank, H >> 5, s1, o1, s1_eo, seed + 11);
        build_scales(I_rank, H >> 5, s3, o3, s3_eo, seed + 12);
        build_scales(H, I_rank >> 5, s2, o2, s2_eo, seed + 13);

        std::vector<const uint8_t*> pw1(E), pw3(E), pw2(E), ps1(E), ps3(E), ps2(E);
        std::vector<const uint32_t*> po1(E), po3(E), po2(E);
        for (int e = 0; e < E; ++e) {
            pw1[e] = w1 + static_cast<size_t>(e) * w1_e;
            pw3[e] = w3 + static_cast<size_t>(e) * w1_e;
            pw2[e] = w2 + static_cast<size_t>(e) * w2_e;
            ps1[e] = s1 + s1_eo[e];
            ps3[e] = s3 + s3_eo[e];
            ps2[e] = s2 + s2_eo[e];
            po1[e] = hybrid ? (o1 + static_cast<size_t>(e) * I_rank) : nullptr;
            po3[e] = hybrid ? (o3 + static_cast<size_t>(e) * I_rank) : nullptr;
            po2[e] = hybrid ? (o2 + static_cast<size_t>(e) * H) : nullptr;
        }
        auto copy_ptrs = [&](auto**& d_dst, const auto& h_src) {
            CHECK_CUDA(cudaMalloc(&d_dst, h_src.size() * sizeof(h_src[0])));
            CHECK_CUDA(cudaMemcpy(d_dst, h_src.data(), h_src.size() * sizeof(h_src[0]), cudaMemcpyHostToDevice));
        };
        copy_ptrs(d_w1_ptrs, pw1); copy_ptrs(d_w3_ptrs, pw3); copy_ptrs(d_w2_ptrs, pw2);
        copy_ptrs(d_s1_ptrs, ps1); copy_ptrs(d_s3_ptrs, ps3); copy_ptrs(d_s2_ptrs, ps2);
        if (hybrid) {
            copy_ptrs(d_o1_ptrs, po1); copy_ptrs(d_o3_ptrs, po3); copy_ptrs(d_o2_ptrs, po2);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void destroy() {
        cudaFree(w1); cudaFree(w3); cudaFree(w2);
        cudaFree(s1); cudaFree(s3); cudaFree(s2);
        if (o1) cudaFree(o1); if (o3) cudaFree(o3); if (o2) cudaFree(o2);
        cudaFree(d_w1_ptrs); cudaFree(d_w3_ptrs); cudaFree(d_w2_ptrs);
        cudaFree(d_s1_ptrs); cudaFree(d_s3_ptrs); cudaFree(d_s2_ptrs);
        if (d_o1_ptrs) cudaFree(d_o1_ptrs); if (d_o3_ptrs) cudaFree(d_o3_ptrs); if (d_o2_ptrs) cudaFree(d_o2_ptrs);
    }
};

// ============================================================================
// Bit-Exact Comparison Helpers
// ============================================================================
template <typename T>
size_t count_bit_diffs(const T* d_a, const T* d_b, size_t n) {
    std::vector<T> ha(n), hb(n);
    CHECK_CUDA(cudaMemcpy(ha.data(), d_a, n * sizeof(T), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, n * sizeof(T), cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0) ++diffs;
    }
    return diffs;
}

// ============================================================================
// TEST 1: Noise-Row Deduplication Helpers & Full Layer-0 Pre-RoPE 0-ULP Parity
// ============================================================================
void test_layer0_dedup_parity(cudaStream_t stream) {
    std::printf("\n=== [TEST 1] Layer-0 Noise-Row Deduplication & Pre-RoPE 0-ULP Parity ===\n");
    const int H = kHiddenSize, H_local = kHeadsPerRank, D = kHeadDim, qr = kQLoraRank;
    const int max_M = 80;

    __nv_bfloat16 *d_embed, *d_attn_norm, *d_q_norm, *d_kv_norm;
    uint8_t *d_wqa_w, *d_wqa_s, *d_wkv_w, *d_wkv_s, *d_wqb_w, *d_wqb_s;
    float *d_freqs32;
    CHECK_CUDA(cudaMalloc(&d_embed, static_cast<size_t>(kVocabBench) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_attn_norm, H * 2));
    CHECK_CUDA(cudaMalloc(&d_q_norm, qr * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_norm, D * 2));
    CHECK_CUDA(cudaMalloc(&d_wqa_w, static_cast<size_t>(qr) * H));
    CHECK_CUDA(cudaMalloc(&d_wqa_s, static_cast<size_t>(qr >> 5) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_wkv_w, static_cast<size_t>(D) * H));
    CHECK_CUDA(cudaMalloc(&d_wkv_s, static_cast<size_t>(D >> 5) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_wqb_w, static_cast<size_t>(H_local * D) * qr));
    CHECK_CUDA(cudaMalloc(&d_wqb_s, static_cast<size_t>((H_local * D) >> 5) * (qr >> 5)));
    CHECK_CUDA(cudaMalloc(&d_freqs32, 32 * sizeof(float)));

    fill_bf16_k<<<256, 256, 0, stream>>>(d_embed, static_cast<size_t>(kVocabBench) * H, 101u, 1.5f);
    fill_bf16_k<<<64, 256, 0, stream>>>(d_attn_norm, H, 102u, 1.2f);
    fill_bf16_k<<<64, 256, 0, stream>>>(d_q_norm, qr, 103u, 1.1f);
    fill_bf16_k<<<64, 256, 0, stream>>>(d_kv_norm, D, 104u, 1.1f);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_wqa_w, static_cast<size_t>(qr) * H, 105u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_wqa_s, static_cast<size_t>(qr >> 5) * (H >> 5), 106u, 7u, 122u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_wkv_w, static_cast<size_t>(D) * H, 107u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_wkv_s, static_cast<size_t>(D >> 5) * (H >> 5), 108u, 7u, 122u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_wqb_w, static_cast<size_t>(H_local * D) * qr, 109u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_wqb_s, static_cast<size_t>((H_local * D) >> 5) * (qr >> 5), 110u, 7u, 122u);
    std::vector<float> h_freqs(32);
    for (int i = 0; i < 32; ++i) h_freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
    CHECK_CUDA(cudaMemcpyAsync(d_freqs32, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice, stream));

    // Buffers for reference (full M_d) and optimized (dedup B+1 -> scatter)
    int32_t *d_toks_full, *d_toks_dedup, *d_pos;
    __nv_bfloat16 *d_h4_ref, *d_h4_ded, *d_h4_scat;
    float *d_pm_ref, *d_rsq_ref, *d_rsq_ded, *d_rsq_scat;
    __nv_bfloat16 *d_xn_ref, *d_xn_ded, *d_xn_scat, *d_qr_ref, *d_qr_ded, *d_kv_ref, *d_kv_ded, *d_kv_opt;
    __nv_bfloat16 *d_q_ref, *d_q_ded, *d_q_opt;
    uint8_t *d_afp8_ref, *d_asc_ref, *d_afp8_ded, *d_asc_ded, *d_afp8_scat, *d_asc_scat;
    CHECK_CUDA(cudaMalloc(&d_toks_full, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_toks_dedup, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_pos, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_h4_ref, static_cast<size_t>(max_M) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_ded, static_cast<size_t>(max_M) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_scat, static_cast<size_t>(max_M) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_pm_ref, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_rsq_ref, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_rsq_ded, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_rsq_scat, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_xn_ref, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xn_ded, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xn_scat, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_qr_ref, static_cast<size_t>(max_M) * qr * 2));
    CHECK_CUDA(cudaMalloc(&d_qr_ded, static_cast<size_t>(max_M) * qr * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_ref, static_cast<size_t>(max_M) * D * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_ded, static_cast<size_t>(max_M) * D * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_opt, static_cast<size_t>(max_M) * D * 2));
    CHECK_CUDA(cudaMalloc(&d_q_ref, static_cast<size_t>(max_M) * H_local * D * 2));
    CHECK_CUDA(cudaMalloc(&d_q_ded, static_cast<size_t>(max_M) * H_local * D * 2));
    CHECK_CUDA(cudaMalloc(&d_q_opt, static_cast<size_t>(max_M) * H_local * D * 2));
    CHECK_CUDA(cudaMalloc(&d_afp8_ref, static_cast<size_t>(max_M) * H));
    CHECK_CUDA(cudaMalloc(&d_asc_ref, static_cast<size_t>(max_M) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_afp8_ded, static_cast<size_t>(max_M) * H));
    CHECK_CUDA(cudaMalloc(&d_asc_ded, static_cast<size_t>(max_M) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_afp8_scat, static_cast<size_t>(max_M) * H));
    CHECK_CUDA(cudaMalloc(&d_asc_scat, static_cast<size_t>(max_M) * (H >> 5)));

    const std::pair<int, int> configs[] = {{1, 5}, {1, 7}, {4, 5}, {8, 5}, {16, 5}};
    for (auto [B, K] : configs) {
        const int M_d = B * K, M_ded = B + 1;
        const int32_t noise_tok = 1777;
        std::vector<int32_t> h_full(M_d), h_ded(M_ded), h_pos(M_d);
        for (int b = 0; b < B; ++b) {
            const int32_t anchor = 13 + b * 37;
            h_ded[b] = anchor;
            h_full[b * K] = anchor;
            h_pos[b * K] = 50 + b * 11;
            for (int j = 1; j < K; ++j) {
                h_full[b * K + j] = noise_tok;
                h_pos[b * K + j] = 50 + b * 11 + j;
            }
        }
        h_ded[B] = noise_tok;
        CHECK_CUDA(cudaMemcpyAsync(d_toks_full, h_full.data(), M_d * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_toks_dedup, h_ded.data(), M_ded * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos.data(), M_d * 4, cudaMemcpyHostToDevice, stream));

        // --- BASELINE on ALL M_d = B * K rows ---
        baseline::rt_embed_mhc_init_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream>>>(
            d_toks_full, d_embed, d_h4_ref, d_pm_ref, M_d, H, kVocabBench);
        baseline::rt_mhc_rsqrt_kernel<<<M_d, 256, 0, stream>>>(d_h4_ref, d_rsq_ref, M_d, 4 * H, kRmsNormEps);
        baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(
            d_h4_ref, d_pm_ref, d_attn_norm, d_xn_ref, M_d, H, kRmsNormEps);
        baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(
            d_xn_ref, d_afp8_ref, d_asc_ref, M_d, H);
        baseline::launch_linear_mxfp8<true>(d_afp8_ref, d_asc_ref, d_wqa_w, d_wqa_s, d_qr_ref, M_d, qr, H, 1, H, 0, qr, 0, qr, stream);
        baseline::launch_linear_mxfp8<true>(d_afp8_ref, d_asc_ref, d_wkv_w, d_wkv_s, d_kv_ref, M_d, D, H, 1, H, 0, D, 0, D, stream);
        baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_d, 256, 0, stream>>>(
            d_qr_ref, d_q_norm, d_afp8_ref, d_asc_ref, M_d, qr, kRmsNormEps);
        baseline::launch_linear_mxfp8<true>(d_afp8_ref, d_asc_ref, d_wqb_w, d_wqb_s, d_q_ref, M_d, H_local * D, qr, 1, qr, 0, H_local * D, 0, H_local * D, stream);
        baseline::rt_rope_tail64_bf16_kernel<<<dim3(H_local, M_d), 32, 0, stream>>>(d_q_ref, d_pos, d_freqs32, M_d, H_local, D, false);
        baseline::rt_dspark_kv_norm_rope_qdq_kernel<<<M_d, 256, 0, stream>>>(d_kv_ref, d_kv_norm, d_pos, d_freqs32, M_d, kRmsNormEps);

        // --- OPTIMIZED on ONLY M_ded = B + 1 rows + Dedup Scatter! ---
        launch_dspark_dedup_embed_mhc_init_norm_quant(
            d_toks_dedup, d_embed, ds41::pack::DTYPE_BF16, d_attn_norm, ds41::pack::DTYPE_BF16,
            d_h4_ded, d_rsq_ded, d_xn_ded, d_afp8_ded, d_asc_ded, M_ded, H, kVocabBench, kRmsNormEps, stream);
        // Verify standalone scatter helpers (BF16, FP8+sc, F32):
        launch_dspark_dedup_scatter_bf16(d_h4_ded, d_h4_scat, B, K, 4 * H, stream);
        launch_dspark_dedup_scatter_f32(d_rsq_ded, d_rsq_scat, B, K, 1, stream);
        launch_dspark_dedup_scatter_bf16(d_xn_ded, d_xn_scat, B, K, H, stream);
        launch_dspark_dedup_scatter_fp8(d_afp8_ded, d_asc_ded, d_afp8_scat, d_asc_scat, B, K, H, stream);
        // Run pre-RoPE wq_a, wkv, q_norm, wq_b on ONLY M_ded = B + 1 rows!
        baseline::launch_linear_mxfp8<true>(d_afp8_ded, d_asc_ded, d_wqa_w, d_wqa_s, d_qr_ded, M_ded, qr, H, 1, H, 0, qr, 0, qr, stream);
        baseline::launch_linear_mxfp8<true>(d_afp8_ded, d_asc_ded, d_wkv_w, d_wkv_s, d_kv_ded, M_ded, D, H, 1, H, 0, D, 0, D, stream);
        baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_ded, 256, 0, stream>>>(
            d_qr_ded, d_q_norm, d_afp8_ded, d_asc_ded, M_ded, qr, kRmsNormEps);
        baseline::launch_linear_mxfp8<true>(d_afp8_ded, d_asc_ded, d_wqb_w, d_wqb_s, d_q_ded, M_ded, H_local * D, qr, 1, qr, 0, H_local * D, 0, H_local * D, stream);
        // Fused Dedup Scatter + RoPE (Q) & Fused Dedup `wq_b + Scatter + RoPE` (Q2) & Fused Dedup KV Norm + RoPE + QDQ!
        launch_dspark_dedup_scatter_rope_tail64_bf16(d_q_ded, d_pos, d_freqs32, d_q_opt, B, K, H_local, D, stream);
        launch_dspark_dedup_kv_norm_rope_qdq(d_kv_ded, d_kv_norm, ds41::pack::DTYPE_BF16, d_pos, d_freqs32, d_kv_opt, B, K, kRmsNormEps, stream);
        // Also verify zero-intermediate fused `dspark_dedup_wq_b_rope` against `d_q_ref`!
        launch_dspark_dedup_wq_b_rope(d_afp8_ded, d_asc_ded, d_wqb_w, d_wqb_s, d_pos, d_freqs32, d_q_ded, B, K, H_local * D, qr, 0, stream);
        // Re-check baseline act_fp8/asc for x_norm parity (before q_norm overwrote d_afp8_ref):
        baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(
            d_xn_ref, d_afp8_ref, d_asc_ref, M_d, H);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const size_t d_h4 = count_bit_diffs(d_h4_ref, d_h4_scat, static_cast<size_t>(M_d) * 4 * H);
        const size_t d_rs = count_bit_diffs(d_rsq_ref, d_rsq_scat, M_d);
        const size_t d_xn = count_bit_diffs(d_xn_ref, d_xn_scat, static_cast<size_t>(M_d) * H);
        const size_t d_f8 = count_bit_diffs(d_afp8_ref, d_afp8_scat, static_cast<size_t>(M_d) * H);
        const size_t d_sc = count_bit_diffs(d_asc_ref, d_asc_scat, static_cast<size_t>(M_d) * (H >> 5));
        const size_t d_q  = count_bit_diffs(d_q_ref, d_q_opt, static_cast<size_t>(M_d) * H_local * D);
        const size_t d_qf = count_bit_diffs(d_q_ref, d_q_ded, static_cast<size_t>(M_d) * H_local * D);
        const size_t d_kv = count_bit_diffs(d_kv_ref, d_kv_opt, static_cast<size_t>(M_d) * D);
        std::printf("  B=%2d K=%d (M_d=%2d -> M_dedup=%2d, %.2fx): h4=%zu rsq=%zu xn=%zu fp8=%zu sc=%zu Q=%zu Qfused=%zu KV=%zu diffs\n",
                    B, K, M_d, M_ded, static_cast<double>(M_d) / M_ded, d_h4, d_rs, d_xn, d_f8, d_sc, d_q, d_qf, d_kv);
        REQ_CHECK(d_h4 == 0 && d_rs == 0 && d_xn == 0 && d_f8 == 0 && d_sc == 0 && d_q == 0 && d_qf == 0 && d_kv == 0,
                  "Layer-0 noise-row dedup must be 0-ULP bit-exact!");
    }

    cudaFree(d_embed); cudaFree(d_attn_norm); cudaFree(d_q_norm); cudaFree(d_kv_norm);
    cudaFree(d_wqa_w); cudaFree(d_wqa_s); cudaFree(d_wkv_w); cudaFree(d_wkv_s); cudaFree(d_wqb_w); cudaFree(d_wqb_s);
    cudaFree(d_freqs32); cudaFree(d_toks_full); cudaFree(d_toks_dedup); cudaFree(d_pos);
    cudaFree(d_h4_ref); cudaFree(d_h4_ded); cudaFree(d_h4_scat); cudaFree(d_pm_ref);
    cudaFree(d_rsq_ref); cudaFree(d_rsq_ded); cudaFree(d_rsq_scat);
    cudaFree(d_xn_ref); cudaFree(d_xn_ded); cudaFree(d_xn_scat);
    cudaFree(d_qr_ref); cudaFree(d_qr_ded); cudaFree(d_kv_ref); cudaFree(d_kv_ded); cudaFree(d_kv_opt);
    cudaFree(d_q_ref); cudaFree(d_q_ded); cudaFree(d_q_opt);
    cudaFree(d_afp8_ref); cudaFree(d_asc_ref); cudaFree(d_afp8_ded); cudaFree(d_asc_ded);
    cudaFree(d_afp8_scat); cudaFree(d_asc_scat);
}

// ============================================================================
// TEST 2: Fused mHC Post-Update + Split-8 Proj+Sinkhorn + InvRoPE+Quant Parity
// ============================================================================
void test_mhc_and_invrope_parity(cudaStream_t stream) {
    std::printf("\n=== [TEST 2] Fused DSpark mHC + RMSNorm + Quant & InvRoPE+Quant 0-ULP Parity ===\n");
    const int H = kHiddenSize, H4 = 4 * H, H_local = kHeadsPerRank, max_M = 80;

    __nv_bfloat16 *d_h4_in, *d_h4_ded, *d_h4_ref, *d_h4_opt, *d_norm_w;
    __nv_bfloat16 *d_x_ref, *d_x_opt, *d_xpre_ref, *d_xpre_opt, *d_fn_bf16;
    float *d_sub_out, *d_hc_post, *d_hc_comb, *d_next_pm, *d_post_ded, *d_comb_ded, *d_pm_ded;
    float *d_rsq_ref, *d_rsq_opt, *d_fn_f32, *d_scale, *d_base, *d_split_sc;
    float *d_pre_ref, *d_post_ref, *d_comb_ref, *d_pre_opt, *d_post_opt, *d_comb_opt;
    uint8_t *d_fp8_ref, *d_sc_ref, *d_fp8_opt, *d_sc_opt;
    uint32_t *d_arrive;
    CHECK_CUDA(cudaMalloc(&d_h4_in, static_cast<size_t>(max_M) * H4 * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_ded, static_cast<size_t>(max_M) * H4 * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_ref, static_cast<size_t>(max_M) * H4 * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_opt, static_cast<size_t>(max_M) * H4 * 2));
    CHECK_CUDA(cudaMalloc(&d_norm_w, H * 2));
    CHECK_CUDA(cudaMalloc(&d_x_ref, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_x_opt, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xpre_ref, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xpre_opt, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_sub_out, static_cast<size_t>(max_M) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_hc_post, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_hc_comb, max_M * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_next_pm, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_post_ded, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_comb_ded, max_M * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_pm_ded, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_rsq_ref, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_rsq_opt, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_fn_f32, static_cast<size_t>(24) * H4 * 4));
    CHECK_CUDA(cudaMalloc(&d_fn_bf16, static_cast<size_t>(24) * H4 * 2));
    CHECK_CUDA(cudaMalloc(&d_scale, 3 * 4));
    CHECK_CUDA(cudaMalloc(&d_base, 24 * 4));
    CHECK_CUDA(cudaMalloc(&d_split_sc, static_cast<size_t>(max_M) * 24 * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_pre_ref, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_post_ref, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_comb_ref, max_M * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_pre_opt, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_post_opt, max_M * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_comb_opt, max_M * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_ref, static_cast<size_t>(max_M) * H_local * kHeadDim));
    CHECK_CUDA(cudaMalloc(&d_sc_ref, static_cast<size_t>(max_M) * H_local * 16));
    CHECK_CUDA(cudaMalloc(&d_fp8_opt, static_cast<size_t>(max_M) * H_local * kHeadDim));
    CHECK_CUDA(cudaMalloc(&d_sc_opt, static_cast<size_t>(max_M) * H_local * 16));
    CHECK_CUDA(cudaMalloc(&d_arrive, 4));
    CHECK_CUDA(cudaMemsetAsync(d_arrive, 0, 4, stream));

    fill_bf16_k<<<256, 256, 0, stream>>>(d_h4_ded, static_cast<size_t>(max_M) * H4, 201u, 1.5f);
    fill_bf16_k<<<64, 256, 0, stream>>>(d_norm_w, H, 202u, 1.2f);
    fill_f32_k<<<256, 256, 0, stream>>>(d_sub_out, static_cast<size_t>(max_M) * H, 203u, 1.0f);
    fill_f32_k<<<64, 256, 0, stream>>>(d_post_ded, max_M * 4, 204u, 0.5f);
    fill_f32_k<<<64, 256, 0, stream>>>(d_comb_ded, max_M * 16, 205u, 0.25f);
    fill_f32_k<<<64, 256, 0, stream>>>(d_pm_ded, max_M * 4, 206u, 0.5f);
    fill_f32_k<<<256, 256, 0, stream>>>(d_fn_f32, static_cast<size_t>(24) * H4, 207u, 0.05f);
    fill_bf16_k<<<256, 256, 0, stream>>>(d_fn_bf16, static_cast<size_t>(24) * H4, 208u, 0.05f);
    fill_f32_k<<<1, 32, 0, stream>>>(d_scale, 3, 209u, 0.2f);
    fill_f32_k<<<1, 32, 0, stream>>>(d_base, 24, 210u, 0.1f);

    const std::pair<int, int> configs[] = {{1, 5}, {1, 7}, {4, 5}, {8, 5}, {16, 5}};
    for (auto [B, K] : configs) {
        const int M = B * K;
        // Scatter dedup inputs to full for baseline reference
        launch_dspark_dedup_scatter_bf16(d_h4_ded, d_h4_in, B, K, H4, stream);
        launch_dspark_dedup_scatter_f32(d_post_ded, d_hc_post, B, K, 4, stream);
        launch_dspark_dedup_scatter_f32(d_comb_ded, d_hc_comb, B, K, 16, stream);
        launch_dspark_dedup_scatter_f32(d_pm_ded, d_next_pm, B, K, 4, stream);

        // Baseline: 4 separate kernels!
        baseline::rt_mhc_post_update_kernel<<<dim3((H / 8 + 255) / 256, M), 256, 0, stream>>>(
            d_h4_in, d_sub_out, d_hc_post, d_hc_comb, d_h4_ref, M, H);
        baseline::rt_mhc_rsqrt_kernel<<<M, 256, 0, stream>>>(d_h4_ref, d_rsq_ref, M, H4, kRmsNormEps);
        baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            d_h4_ref, d_next_pm, d_norm_w, d_x_ref, M, H, kRmsNormEps, d_xpre_ref);
        baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M), dim3(32, 4), 0, stream>>>(
            d_x_ref, d_fp8_ref, d_sc_ref, M, H);

        // Opt A: DEDUP_IN=true, WRITE_FP8=true, WRITE_X_PRE=true (zero h4_a scatter!)
        launch_dspark_mhc_post_update_norm_quant<false, true, true, true>(
            d_h4_ded, d_sub_out, d_post_ded, d_comb_ded, d_pm_ded,
            d_norm_w, ds41::pack::DTYPE_BF16, d_h4_opt, d_rsq_opt,
            d_x_opt, d_fp8_opt, d_sc_opt, d_xpre_opt, M, B, K, H, kRmsNormEps, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const size_t dh4 = count_bit_diffs(d_h4_ref, d_h4_opt, static_cast<size_t>(M) * H4);
        const size_t drs = count_bit_diffs(d_rsq_ref, d_rsq_opt, M);
        const size_t dx  = count_bit_diffs(d_x_ref, d_x_opt, static_cast<size_t>(M) * H);
        const size_t dxp = count_bit_diffs(d_xpre_ref, d_xpre_opt, static_cast<size_t>(M) * H);
        const size_t df8 = count_bit_diffs(d_fp8_ref, d_fp8_opt, static_cast<size_t>(M) * H);
        const size_t dsc = count_bit_diffs(d_sc_ref, d_sc_opt, static_cast<size_t>(M) * (H >> 5));

        // Opt B: Split-8 mHC proj+Sinkhorn batch-invariance (row 0 at M=1 vs row 0 at M=B*K, BOTH F32 & BF16!)
        launch_dspark_mhc_project_sinkhorn(
            d_h4_opt, d_fn_f32, ds41::pack::DTYPE_F32, d_rsq_opt, d_split_sc, d_arrive,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, 1, H4, stream);
        launch_dspark_mhc_project_sinkhorn(
            d_h4_opt, d_fn_f32, ds41::pack::DTYPE_F32, d_rsq_opt, d_split_sc, d_arrive,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32,
            d_pre_opt, d_post_opt, d_comb_opt, M, H4, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const size_t b_f32 = count_bit_diffs(d_pre_ref, d_pre_opt, 4) +
                             count_bit_diffs(d_post_ref, d_post_opt, 4) +
                             count_bit_diffs(d_comb_ref, d_comb_opt, 16);

        launch_dspark_mhc_project_sinkhorn(
            d_h4_opt, d_fn_bf16, ds41::pack::DTYPE_BF16, d_rsq_opt, d_split_sc, d_arrive,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, 1, H4, stream);
        launch_dspark_mhc_project_sinkhorn(
            d_h4_opt, d_fn_bf16, ds41::pack::DTYPE_BF16, d_rsq_opt, d_split_sc, d_arrive,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32,
            d_pre_opt, d_post_opt, d_comb_opt, M, H4, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const size_t b_bf16 = count_bit_diffs(d_pre_ref, d_pre_opt, 4) +
                              count_bit_diffs(d_post_ref, d_post_opt, 4) +
                              count_bit_diffs(d_comb_ref, d_comb_opt, 16);

        std::printf("  B=%2d K=%d (M=%2d): post_upd[h4=%zu rsq=%zu x=%zu xpre=%zu fp8=%zu sc=%zu] proj_binv[f32=%zu bf16=%zu]\n",
                    B, K, M, dh4, drs, dx, dxp, df8, dsc, b_f32, b_bf16);
        REQ_CHECK(dh4 == 0 && drs == 0 && dx == 0 && dxp == 0 && df8 == 0 && dsc == 0 && b_f32 == 0 && b_bf16 == 0,
                  "Fused mHC + RMSNorm + Quant must be 0-ULP bit-exact!");
    }

    // InvRoPE + MXFP8 Quant parity
    __nv_bfloat16 *d_o_ref, *d_o_in;
    int32_t *d_pos;
    float *d_freqs32;
    CHECK_CUDA(cudaMalloc(&d_o_ref, static_cast<size_t>(max_M) * H_local * kHeadDim * 2));
    CHECK_CUDA(cudaMalloc(&d_o_in, static_cast<size_t>(max_M) * H_local * kHeadDim * 2));
    CHECK_CUDA(cudaMalloc(&d_pos, max_M * 4));
    CHECK_CUDA(cudaMalloc(&d_freqs32, 32 * 4));
    fill_bf16_k<<<256, 256, 0, stream>>>(d_o_in, static_cast<size_t>(max_M) * H_local * kHeadDim, 211u, 1.5f);
    std::vector<int32_t> hp(max_M);
    for (int i = 0; i < max_M; ++i) hp[i] = 17 + i * 3;
    std::vector<float> hf(32);
    for (int i = 0; i < 32; ++i) hf[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
    CHECK_CUDA(cudaMemcpyAsync(d_pos, hp.data(), max_M * 4, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_freqs32, hf.data(), 32 * 4, cudaMemcpyHostToDevice, stream));
    for (int M : {5, 7, 20, 40, 80}) {
        CHECK_CUDA(cudaMemcpyAsync(d_o_ref, d_o_in, static_cast<size_t>(M) * H_local * kHeadDim * 2, cudaMemcpyDeviceToDevice, stream));
        baseline::rt_rope_tail64_bf16_kernel<<<dim3(H_local, M), 32, 0, stream>>>(d_o_ref, d_pos, d_freqs32, M, H_local, kHeadDim, true);
        baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H_local * kHeadDim) >> 5) / 4, M), dim3(32, 4), 0, stream>>>(
            d_o_ref, d_fp8_ref, d_sc_ref, M, H_local * kHeadDim);
        launch_dspark_inv_rope_tail64_quant_fp8(d_o_in, d_pos, d_freqs32, d_fp8_opt, d_sc_opt, M, H_local, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const size_t df8 = count_bit_diffs(d_fp8_ref, d_fp8_opt, static_cast<size_t>(M) * H_local * kHeadDim);
        const size_t dsc = count_bit_diffs(d_sc_ref, d_sc_opt, static_cast<size_t>(M) * H_local * 16);
        REQ_CHECK(df8 == 0 && dsc == 0, "Fused inv_rope_tail64_quant_fp8 must be 0-ULP!");
    }
    std::printf("  inv_rope_tail64_quant_fp8 (M=5,7,20,40,80): 0 diffs PASS\n");

    cudaFree(d_h4_in); cudaFree(d_h4_ded); cudaFree(d_h4_ref); cudaFree(d_h4_opt); cudaFree(d_norm_w);
    cudaFree(d_x_ref); cudaFree(d_x_opt); cudaFree(d_xpre_ref); cudaFree(d_xpre_opt); cudaFree(d_sub_out);
    cudaFree(d_hc_post); cudaFree(d_hc_comb); cudaFree(d_next_pm); cudaFree(d_post_ded); cudaFree(d_comb_ded); cudaFree(d_pm_ded);
    cudaFree(d_rsq_ref); cudaFree(d_rsq_opt); cudaFree(d_fn_f32); cudaFree(d_fn_bf16); cudaFree(d_scale); cudaFree(d_base);
    cudaFree(d_split_sc); cudaFree(d_pre_ref); cudaFree(d_post_ref); cudaFree(d_comb_ref);
    cudaFree(d_pre_opt); cudaFree(d_post_opt); cudaFree(d_comb_opt);
    cudaFree(d_fp8_ref); cudaFree(d_sc_ref); cudaFree(d_fp8_opt); cudaFree(d_sc_opt); cudaFree(d_arrive);
    cudaFree(d_o_ref); cudaFree(d_o_in); cudaFree(d_pos); cudaFree(d_freqs32);
}

// ============================================================================
// TEST 3: Fused Shared Expert + Fast DSpark MoE (`E=128, topk=3`) 0-ULP Parity
//   (Hybrid & Raw scales, I_rank=576 & 512, + 5x CUDA Graph ticket-reset test!)
// ============================================================================
void test_dspark_moe_parity(cudaStream_t stream) {
    std::printf("\n=== [TEST 3] Fused Shared Expert + Fast DSpark MoE (E=128, topk=3) 0-ULP Parity ===\n");
    const int H = kHiddenSize, E = kDsparkRoutedExperts, topk = kDsparkTopK, I_sh = kMoeInterPerRank;
    const int max_M = 80;

    __nv_bfloat16 *d_x, *d_gate_w, *d_sh_act_bf16;
    float *d_gate_b, *d_raw_ref, *d_raw_opt, *d_rw_ref, *d_rw_opt, *d_pair_rw_ref, *d_pair_rw_opt;
    float *d_sh_g, *d_sh_u, *d_sh_out_ref, *d_sh_out_opt, *d_sh_gu_sc;
    float *d_pair_out, *d_moe_ref, *d_moe_opt;
    uint8_t *d_x_fp8, *d_x_sc, *d_sh_w1_w, *d_sh_w1_s, *d_sh_w3_w, *d_sh_w3_s, *d_sh_w2_w, *d_sh_w2_s;
    uint8_t *d_sh_afp8_ref, *d_sh_asc_ref, *d_sh_afp8_opt, *d_sh_asc_opt;
    uint8_t *d_moe_afp8_ref, *d_moe_asc_ref, *d_moe_afp8_opt, *d_moe_asc_opt, *d_pair_slot;
    int32_t *d_eids_ref, *d_eids_opt, *d_aexp_ref, *d_aexp_opt, *d_eoffs_ref, *d_eoffs_opt;
    int32_t *d_erows_ref, *d_erows_opt, *d_t2p_ref, *d_t2p_opt, *d_nact_ref, *d_nact_opt;
    uint32_t *d_work_ctr, *d_ticket, *d_sh_arrive;

    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(max_M) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_gate_w, static_cast<size_t>(E) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_gate_b, E * 4));
    CHECK_CUDA(cudaMalloc(&d_raw_ref, static_cast<size_t>(max_M) * E * 4));
    CHECK_CUDA(cudaMalloc(&d_raw_opt, static_cast<size_t>(max_M) * E * 4));
    CHECK_CUDA(cudaMalloc(&d_eids_ref, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_eids_opt, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_ref, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_opt, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_aexp_ref, E * 4));
    CHECK_CUDA(cudaMalloc(&d_aexp_opt, E * 4));
    CHECK_CUDA(cudaMalloc(&d_eoffs_ref, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_eoffs_opt, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_erows_ref, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_erows_opt, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_pair_rw_ref, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_pair_rw_opt, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_t2p_ref, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_t2p_opt, max_M * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_pair_slot, max_M * topk));
    CHECK_CUDA(cudaMalloc(&d_nact_ref, 4));
    CHECK_CUDA(cudaMalloc(&d_nact_opt, 4));
    CHECK_CUDA(cudaMalloc(&d_work_ctr, 8));
    CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(max_M) * (H / 64) * 4));
    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(max_M) * (H / 64) * 4, stream));
    CHECK_CUDA(cudaMalloc(&d_x_fp8, static_cast<size_t>(max_M) * H));
    CHECK_CUDA(cudaMalloc(&d_x_sc, static_cast<size_t>(max_M) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_w1_w, static_cast<size_t>(I_sh) * H));
    CHECK_CUDA(cudaMalloc(&d_sh_w1_s, static_cast<size_t>(I_sh >> 5) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_w3_w, static_cast<size_t>(I_sh) * H));
    CHECK_CUDA(cudaMalloc(&d_sh_w3_s, static_cast<size_t>(I_sh >> 5) * (H >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_w2_w, static_cast<size_t>(H) * I_sh));
    CHECK_CUDA(cudaMalloc(&d_sh_w2_s, static_cast<size_t>(H >> 5) * (I_sh >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_g, static_cast<size_t>(max_M) * I_sh * 4));
    CHECK_CUDA(cudaMalloc(&d_sh_u, static_cast<size_t>(max_M) * I_sh * 4));
    CHECK_CUDA(cudaMalloc(&d_sh_act_bf16, static_cast<size_t>(max_M) * I_sh * 2));
    CHECK_CUDA(cudaMalloc(&d_sh_gu_sc, static_cast<size_t>(2) * max_M * I_sh * 4));
    CHECK_CUDA(cudaMalloc(&d_sh_arrive, 64 * 4));
    CHECK_CUDA(cudaMemsetAsync(d_sh_arrive, 0, 64 * 4, stream));
    CHECK_CUDA(cudaMalloc(&d_sh_afp8_ref, static_cast<size_t>(max_M) * I_sh));
    CHECK_CUDA(cudaMalloc(&d_sh_asc_ref, static_cast<size_t>(max_M) * (I_sh >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_afp8_opt, static_cast<size_t>(max_M) * I_sh));
    CHECK_CUDA(cudaMalloc(&d_sh_asc_opt, static_cast<size_t>(max_M) * (I_sh >> 5)));
    CHECK_CUDA(cudaMalloc(&d_sh_out_ref, static_cast<size_t>(max_M) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_sh_out_opt, static_cast<size_t>(max_M) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_moe_afp8_ref, static_cast<size_t>(max_M) * topk * I_sh));
    CHECK_CUDA(cudaMalloc(&d_moe_asc_ref, static_cast<size_t>(max_M) * topk * (I_sh >> 5)));
    CHECK_CUDA(cudaMalloc(&d_moe_afp8_opt, static_cast<size_t>(max_M) * topk * I_sh));
    CHECK_CUDA(cudaMalloc(&d_moe_asc_opt, static_cast<size_t>(max_M) * topk * (I_sh >> 5)));
    CHECK_CUDA(cudaMalloc(&d_pair_out, static_cast<size_t>(max_M) * topk * H * 4));
    CHECK_CUDA(cudaMalloc(&d_moe_ref, static_cast<size_t>(max_M) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_moe_opt, static_cast<size_t>(max_M) * H * 4));

    fill_bf16_k<<<256, 256, 0, stream>>>(d_x, static_cast<size_t>(max_M) * H, 301u, 1.0f);
    fill_bf16_k<<<256, 256, 0, stream>>>(d_gate_w, static_cast<size_t>(E) * H, 302u, 0.2f);
    fill_f32_k<<<4, 256, 0, stream>>>(d_gate_b, E, 303u, 0.1f);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_sh_w1_w, static_cast<size_t>(I_sh) * H, 304u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_sh_w1_s, static_cast<size_t>(I_sh >> 5) * (H >> 5), 305u, 7u, 122u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_sh_w3_w, static_cast<size_t>(I_sh) * H, 306u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_sh_w3_s, static_cast<size_t>(I_sh >> 5) * (H >> 5), 307u, 7u, 122u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_sh_w2_w, static_cast<size_t>(H) * I_sh, 308u);
    fill_u8_range_k<<<64, 256, 0, stream>>>(d_sh_w2_s, static_cast<size_t>(H >> 5) * (I_sh >> 5), 309u, 7u, 122u);
    baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, max_M), dim3(32, 4), 0, stream>>>(
        d_x, d_x_fp8, d_x_sc, max_M, H);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    struct MoeMode { int I_rank; bool hybrid; const char* tag; };
    const MoeMode modes[] = {
        {576, true,  "I576_hyb"},
        {576, false, "I576_raw"},
        {512, true,  "I512_hyb"},
    };
    for (const auto& md : modes) {
        ExpertPool ep;
        ep.init(E, H, md.I_rank, md.hybrid, 400u + md.I_rank + (md.hybrid ? 1 : 0));
        const int test_ms[] = {5, 7, 20, 40, 80};
        for (int M : test_ms) {
            if (md.I_rank != 576 && M != 5 && M != 80) continue;
            // Shared baseline (5 launches!)
            baseline::launch_linear_mxfp8<false>(d_x_fp8, d_x_sc, d_sh_w1_w, d_sh_w1_s, d_sh_g, M, I_sh, H, 1, H, 0, I_sh, 0, I_sh, stream);
            baseline::launch_linear_mxfp8<false>(d_x_fp8, d_x_sc, d_sh_w3_w, d_sh_w3_s, d_sh_u, M, I_sh, H, 1, H, 0, I_sh, 0, I_sh, stream);
            baseline::rt_shared_swiglu_clamp_bf16_kernel<<<(M * I_sh + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act_bf16, M * I_sh);
            baseline::rt_act_quant_mxfp8_kernel<<<dim3(((I_sh >> 5) + 3) / 4, M), dim3(32, 4), 0, stream>>>(d_sh_act_bf16, d_sh_afp8_ref, d_sh_asc_ref, M, I_sh);
            baseline::launch_linear_mxfp8<false>(d_sh_afp8_ref, d_sh_asc_ref, d_sh_w2_w, d_sh_w2_s, d_sh_out_ref, M, H, I_sh, 1, I_sh, 0, H, 0, H, stream);

            // Baseline router + CSR + legacy MoE W1W3 + W2 + combine
            if (M <= 16) dspark_router_bf16_tc_kernel<1><<<dim3(E / 8, 1), 128, 0, stream>>>(d_x, d_gate_w, d_raw_ref, M, E, H);
            else         dspark_router_bf16_tc_kernel<2><<<dim3(E / 8, (M + 31) / 32), 128, 0, stream>>>(d_x, d_gate_w, d_raw_ref, M, E, H);
            baseline::rt_router_topk_generic_canonical_kernel<<<M, 32, 0, stream>>>(d_raw_ref, d_gate_b, d_eids_ref, d_rw_ref, M, E, topk);
            baseline::rt_moe_pack_csr_generic_kernel<<<1, 256, 0, stream>>>(
                d_eids_ref, d_rw_ref, M, E, topk, d_aexp_ref, d_eoffs_ref, d_erows_ref, d_pair_rw_ref, d_t2p_ref, d_nact_ref);
            const int max_act = std::min(M * topk, E);
            if (M <= 16) {
                baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((md.I_rank + 31) / 32, max_act), 128, 0, stream>>>(
                    d_x_fp8, d_x_sc, d_erows_ref, d_pair_rw_ref, d_eoffs_ref, d_aexp_ref,
                    ep.d_w1_ptrs, ep.d_s1_ptrs, ep.d_o1_ptrs, ep.d_w3_ptrs, ep.d_s3_ptrs, ep.d_o3_ptrs,
                    d_moe_afp8_ref, d_moe_asc_ref, H, md.I_rank);
                baseline::rt_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                    d_moe_afp8_ref, d_moe_asc_ref, d_eoffs_ref, d_aexp_ref, ep.d_w2_ptrs, ep.d_s2_ptrs, ep.d_o2_ptrs,
                    d_pair_out, md.I_rank, H);
            } else {
                baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3((md.I_rank + 63) / 64, max_act), 256, 0, stream>>>(
                    d_x_fp8, d_x_sc, d_erows_ref, d_pair_rw_ref, d_eoffs_ref, d_aexp_ref,
                    ep.d_w1_ptrs, ep.d_s1_ptrs, ep.d_o1_ptrs, ep.d_w3_ptrs, ep.d_s3_ptrs, ep.d_o3_ptrs,
                    d_moe_afp8_ref, d_moe_asc_ref, H, md.I_rank);
                baseline::rt_moe_exact1214_w2_resident_kernel<2, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                    d_moe_afp8_ref, d_moe_asc_ref, d_eoffs_ref, d_aexp_ref, ep.d_w2_ptrs, ep.d_s2_ptrs, ep.d_o2_ptrs,
                    d_pair_out, md.I_rank, H);
            }
            baseline::rt_moe_canonical_combine_generic_kernel<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
                d_pair_out, d_t2p_ref, d_sh_out_ref, d_moe_ref, M, H, topk);

            // --- OPTIMIZED Pass 15D DSpark MoE Sublayer (captured & replayed 5x in CUDA Graph!) ---
            cudaGraph_t gr; cudaGraphExec_t ge;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_dspark_moe_sublayer_fast(
                d_x, d_x_fp8, d_x_sc, d_gate_w, d_gate_b, ds41::pack::DTYPE_F32,
                d_sh_w1_w, d_sh_w1_s, d_sh_w3_w, d_sh_w3_s, d_sh_w2_w, d_sh_w2_s,
                ep.d_w1_ptrs, ep.d_s1_ptrs, ep.d_o1_ptrs, ep.d_w3_ptrs, ep.d_s3_ptrs, ep.d_o3_ptrs,
                ep.d_w2_ptrs, ep.d_s2_ptrs, ep.d_o2_ptrs,
                d_raw_opt, d_eids_opt, d_rw_opt,
                d_aexp_opt, d_eoffs_opt, d_erows_opt, d_pair_rw_opt, d_t2p_opt, d_pair_slot,
                d_nact_opt, d_work_ctr, d_ticket,
                d_sh_gu_sc, d_sh_arrive, d_sh_afp8_opt, d_sh_asc_opt, d_sh_out_opt,
                d_moe_afp8_opt, d_moe_asc_opt, d_moe_opt,
                true, M, E, md.I_rank, I_sh, H, kSMs, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &gr));
            CHECK_CUDA(cudaGraphInstantiate(&ge, gr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                CHECK_CUDA(cudaGraphLaunch(ge, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(ge));
            CHECK_CUDA(cudaGraphDestroy(gr));

            const size_t d_sh  = count_bit_diffs(d_sh_out_ref, d_sh_out_opt, static_cast<size_t>(M) * H);
            const size_t d_eid = count_bit_diffs(d_eids_ref, d_eids_opt, M * topk);
            const size_t d_af8 = count_bit_diffs(d_moe_afp8_ref, d_moe_afp8_opt, static_cast<size_t>(M) * topk * md.I_rank);
            const size_t d_moe = count_bit_diffs(d_moe_ref, d_moe_opt, static_cast<size_t>(M) * H);
            std::printf("  [%s] M=%2d (5x graph): shared=%zu router=%zu w1w3_fp8=%zu moe_out=%zu diffs\n",
                        md.tag, M, d_sh, d_eid, d_af8, d_moe);
            REQ_CHECK(d_sh == 0 && d_eid == 0 && d_af8 == 0 && d_moe == 0,
                      "Fast DSpark MoE + Fused Shared Expert must be 0-ULP bit-exact!");
        }
        ep.destroy();
    }

    cudaFree(d_x); cudaFree(d_gate_w); cudaFree(d_gate_b); cudaFree(d_raw_ref); cudaFree(d_raw_opt);
    cudaFree(d_eids_ref); cudaFree(d_eids_opt); cudaFree(d_rw_ref); cudaFree(d_rw_opt);
    cudaFree(d_aexp_ref); cudaFree(d_aexp_opt); cudaFree(d_eoffs_ref); cudaFree(d_eoffs_opt);
    cudaFree(d_erows_ref); cudaFree(d_erows_opt); cudaFree(d_pair_rw_ref); cudaFree(d_pair_rw_opt);
    cudaFree(d_t2p_ref); cudaFree(d_t2p_opt); cudaFree(d_pair_slot); cudaFree(d_nact_ref); cudaFree(d_nact_opt);
    cudaFree(d_work_ctr); cudaFree(d_ticket); cudaFree(d_x_fp8); cudaFree(d_x_sc);
    cudaFree(d_sh_w1_w); cudaFree(d_sh_w1_s); cudaFree(d_sh_w3_w); cudaFree(d_sh_w3_s);
    cudaFree(d_sh_w2_w); cudaFree(d_sh_w2_s); cudaFree(d_sh_g); cudaFree(d_sh_u);
    cudaFree(d_sh_act_bf16); cudaFree(d_sh_gu_sc); cudaFree(d_sh_arrive);
    cudaFree(d_sh_afp8_ref); cudaFree(d_sh_asc_ref); cudaFree(d_sh_afp8_opt); cudaFree(d_sh_asc_opt);
    cudaFree(d_sh_out_ref); cudaFree(d_sh_out_opt); cudaFree(d_moe_afp8_ref); cudaFree(d_moe_asc_ref);
    cudaFree(d_moe_afp8_opt); cudaFree(d_moe_asc_opt); cudaFree(d_pair_out); cudaFree(d_moe_ref); cudaFree(d_moe_opt);
}

// ============================================================================
// TEST 4: Compact 2064 B Top-256 Sorted Shortlist Merge 0-Byte Parity & Speedup
// ============================================================================
void test_shortlist_merge_parity_and_bench(cudaStream_t stream) {
    std::printf("\n=== [TEST 4] Compact 2064 B Top-256 Sorted Shortlist Merge (4-Rank) ===\n");
    std::printf("  sizeof(DsparkShortlistRow256)=%zu (ids@0, vals@%zu, lse@%zu)\n",
                sizeof(DsparkShortlistRow256), offsetof(DsparkShortlistRow256, vals), offsetof(DsparkShortlistRow256, lse));

    const int max_rows = 80;
    DsparkShortlistRow256 *d_ag, *d_ref, *d_opt, *d_opt_ptrs;
    CHECK_CUDA(cudaMalloc(&d_ag, static_cast<size_t>(4) * max_rows * sizeof(DsparkShortlistRow256)));
    CHECK_CUDA(cudaMalloc(&d_ref, static_cast<size_t>(max_rows) * sizeof(DsparkShortlistRow256)));
    CHECK_CUDA(cudaMalloc(&d_opt, static_cast<size_t>(max_rows) * sizeof(DsparkShortlistRow256)));
    CHECK_CUDA(cudaMalloc(&d_opt_ptrs, static_cast<size_t>(max_rows) * sizeof(DsparkShortlistRow256)));

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));

    for (int num_rows : {1, 5, 7, 16, 20, 40, 80}) {
        std::vector<DsparkShortlistRow256> h_ag(static_cast<size_t>(4) * num_rows);
        std::mt19937 rng(9001u + num_rows * 17u);
        for (int r = 0; r < num_rows; ++r) {
            const int edge = r % 7;
            for (int rk = 0; rk < 4; ++rk) {
                std::array<ShortlistEntry, kShortlistCount> list;
                const uint32_t id_base = static_cast<uint32_t>(rk) * 32320u;
                for (uint32_t k = 0; k < kShortlistCount; ++k) {
                    uint32_t id = id_base + ((k * 97u + r * 13u + rk * 7u) % 32320u);
                    float sc = 0.0f;
                    if (edge == 0) { // general random descending
                        sc = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) * 0.03125f;
                    } else if (edge == 1) { // heavy cross-rank exact ties
                        sc = static_cast<float>(static_cast<int>(rng() % 8) - 4) * 0.5f;
                    } else if (edge == 2) { // all spent!
                        sc = kShortlistSpent;
                    } else if (edge == 3) { // half spent, half tied
                        sc = (k < 40u) ? 1.25f : kShortlistSpent;
                    } else if (edge == 4) { // one rank dominates
                        sc = (rk == (r & 3)) ? (10.0f - 0.01f * k) : (-5.0f - 0.01f * k);
                    } else if (edge == 5) { // identical scores across all 256 entries
                        sc = 3.5f;
                    } else { // sparse spent in last 100 entries
                        sc = (k < 156u) ? (static_cast<float>(static_cast<int>(rng() % 64)) * 0.25f) : kShortlistSpent;
                    }
                    list[k] = {id, sc};
                }
                std::sort(list.begin(), list.end(), shortlist_precedes);
                DsparkShortlistRow256& dst = h_ag[static_cast<size_t>(rk) * num_rows + r];
                for (uint32_t k = 0; k < kShortlistCount; ++k) {
                    dst.ids[k] = list[k].id;
                    dst.vals[k] = list[k].score;
                }
                dst.lse = (r == 0) ? (rk == 0 ? 0.0f : -17.0f) : static_cast<float>(r - 3 * rk) * 0.375f;
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_ag, h_ag.data(), h_ag.size() * sizeof(DsparkShortlistRow256), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_ref, 0x55, num_rows * sizeof(DsparkShortlistRow256), stream));
        CHECK_CUDA(cudaMemsetAsync(d_opt, 0xAA, num_rows * sizeof(DsparkShortlistRow256), stream));
        CHECK_CUDA(cudaMemsetAsync(d_opt_ptrs, 0xCC, num_rows * sizeof(DsparkShortlistRow256), stream));

        launch_dspark_shortlist_winner_search4(d_ag, d_ref, num_rows, 4, stream);
        launch_dspark_shortlist_merge4(d_ag, d_opt, num_rows, 4, stream);
        launch_dspark_shortlist_merge4(
            d_ag + 0 * num_rows, d_ag + 1 * num_rows, d_ag + 2 * num_rows, d_ag + 3 * num_rows,
            d_opt_ptrs, num_rows, 4, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<DsparkShortlistRow256> h_ref(num_rows), h_opt(num_rows), h_ptrs(num_rows);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, num_rows * sizeof(DsparkShortlistRow256), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_opt.data(), d_opt, num_rows * sizeof(DsparkShortlistRow256), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ptrs.data(), d_opt_ptrs, num_rows * sizeof(DsparkShortlistRow256), cudaMemcpyDeviceToHost));

        size_t diffs = 0, diffs_p = 0;
        for (int r = 0; r < num_rows; ++r) {
            for (uint32_t k = 0; k < kShortlistCount; ++k) {
                if (h_ref[r].ids[k] != h_opt[r].ids[k] || std::memcmp(&h_ref[r].vals[k], &h_opt[r].vals[k], 4) != 0) ++diffs;
                if (h_ref[r].ids[k] != h_ptrs[r].ids[k] || std::memcmp(&h_ref[r].vals[k], &h_ptrs[r].vals[k], 4) != 0) ++diffs_p;
            }
            if (std::memcmp(&h_ref[r].lse, &h_opt[r].lse, 4) != 0) ++diffs;
            if (std::memcmp(&h_ref[r].lse, &h_ptrs[r].lse, 4) != 0) ++diffs_p;
        }
        REQ_CHECK(diffs == 0 && diffs_p == 0, "Shortlist merge must be 0-byte exact to winner_search!");

        // Micro-benchmark winner_search vs merge_sorted
        auto time_us = [&](bool sorted) {
            for (int w = 0; w < 5; ++w) {
                if (sorted) launch_dspark_shortlist_merge4(d_ag, d_opt, num_rows, 4, stream);
                else        launch_dspark_shortlist_winner_search4(d_ag, d_ref, num_rows, 4, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> times(15);
            for (int i = 0; i < 15; ++i) {
                CHECK_CUDA(cudaEventRecord(e0, stream));
                if (sorted) launch_dspark_shortlist_merge4(d_ag, d_opt, num_rows, 4, stream);
                else        launch_dspark_shortlist_winner_search4(d_ag, d_ref, num_rows, 4, stream);
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                times[i] = ms * 1000.0f;
            }
            std::sort(times.begin(), times.end());
            return times[7];
        };
        const float w_us = time_us(false), m_us = time_us(true);
        std::printf("  rows=%2d (wire=%6.1f KB/rank): diffs=0 PASS | winner=%.1f us -> merge=%.1f us (%.2fx)\n",
                    num_rows, (num_rows * 2064.0) / 1024.0, w_us, m_us, w_us / m_us);
    }

    CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
    cudaFree(d_ag); cudaFree(d_ref); cudaFree(d_opt); cudaFree(d_opt_ptrs);
}

// ============================================================================
// BENCHMARK: True Cold-L2 Full 3-Layer DSpark Body (`mtp.0/1/2`, TP4 rank)
//   Compares verbatim current `run_dspark_body_eager` + `run_dspark_attention`
//   + `run_dspark_moe_sublayer` (`before_ms`) vs Pass 15D `ds41_dspark_body_opt`
//   (`after_ms`) across C1 (K=5, 7), C4 (K=5), C8 (K=5), C16 (K=5)!
// ============================================================================
struct DsparkLayerBufs {
    float *hc_attn_fn, *hc_attn_sc, *hc_attn_bs;
    float *hc_ffn_fn, *hc_ffn_sc, *hc_ffn_bs;
    __nv_bfloat16 *attn_norm, *ffn_norm, *q_norm, *kv_norm;
    float *attn_sink;
    uint8_t *wqa_w, *wqa_s, *wkv_w, *wkv_s, *wqb_w, *wqb_s, *woa_w, *woa_s, *wob_w, *wob_s;
    __nv_bfloat16 *gate_w;
    float *gate_b;
    uint8_t *sh_w1_w, *sh_w1_s, *sh_w3_w, *sh_w3_s, *sh_w2_w, *sh_w2_s;
    ExpertPool experts;

    void init(int L, uint32_t seed) {
        const int H = kHiddenSize, H4 = 4 * H, qr = kQLoraRank, D = kHeadDim;
        const int H_loc = kHeadsPerRank, o_grp = kOGroups / kWorldSize, o_mid = o_grp * kOLoraRank;
        const int E = kDsparkRoutedExperts, I_rank = kMoeInterPerRank, I_sh = kMoeInterPerRank;
        auto m = [](auto** p, size_t b) { CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(p), b)); };
        m(&hc_attn_fn, size_t(24)*H4*4); m(&hc_attn_sc, 3*4); m(&hc_attn_bs, 24*4);
        m(&hc_ffn_fn,  size_t(24)*H4*4); m(&hc_ffn_sc,  3*4); m(&hc_ffn_bs,  24*4);
        m(&attn_norm, H*2); m(&ffn_norm, H*2); m(&q_norm, qr*2); m(&kv_norm, D*2); m(&attn_sink, H_loc*4);
        m(&wqa_w, size_t(qr)*H); m(&wqa_s, size_t(qr>>5)*(H>>5));
        m(&wkv_w, size_t(D)*H);  m(&wkv_s, size_t(D>>5)*(H>>5));
        m(&wqb_w, size_t(H_loc*D)*qr); m(&wqb_s, size_t((H_loc*D)>>5)*(qr>>5));
        m(&woa_w, size_t(o_grp*kOLoraRank)*4096); m(&woa_s, size_t((o_grp*kOLoraRank)>>5)*(4096>>5));
        m(&wob_w, size_t(H)*o_mid); m(&wob_s, size_t(H>>5)*(o_mid>>5));
        m(&gate_w, size_t(E)*H*2); m(&gate_b, E*4);
        m(&sh_w1_w, size_t(I_sh)*H); m(&sh_w1_s, size_t(I_sh>>5)*(H>>5));
        m(&sh_w3_w, size_t(I_sh)*H); m(&sh_w3_s, size_t(I_sh>>5)*(H>>5));
        m(&sh_w2_w, size_t(H)*I_sh); m(&sh_w2_s, size_t(H>>5)*(I_sh>>5));

        fill_f32_k<<<256, 256>>>(hc_attn_fn, size_t(24)*H4, seed + 1, 0.04f);
        fill_f32_k<<<1, 32>>>(hc_attn_sc, 3, seed + 2, 0.2f);
        fill_f32_k<<<1, 32>>>(hc_attn_bs, 24, seed + 3, 0.1f);
        fill_f32_k<<<256, 256>>>(hc_ffn_fn, size_t(24)*H4, seed + 4, 0.04f);
        fill_f32_k<<<1, 32>>>(hc_ffn_sc, 3, seed + 5, 0.2f);
        fill_f32_k<<<1, 32>>>(hc_ffn_bs, 24, seed + 6, 0.1f);
        fill_bf16_k<<<64, 256>>>(attn_norm, H, seed + 7, 1.0f);
        fill_bf16_k<<<64, 256>>>(ffn_norm, H, seed + 8, 1.0f);
        fill_bf16_k<<<64, 256>>>(q_norm, qr, seed + 9, 1.0f);
        fill_bf16_k<<<64, 256>>>(kv_norm, D, seed + 10, 1.0f);
        fill_f32_k<<<1, 32>>>(attn_sink, H_loc, seed + 11, 0.5f);
        fill_fp8_k<<<256, 256>>>(wqa_w, size_t(qr)*H, seed + 12);
        fill_u8_range_k<<<64, 256>>>(wqa_s, size_t(qr>>5)*(H>>5), seed + 13, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(wkv_w, size_t(D)*H, seed + 14);
        fill_u8_range_k<<<64, 256>>>(wkv_s, size_t(D>>5)*(H>>5), seed + 15, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(wqb_w, size_t(H_loc*D)*qr, seed + 16);
        fill_u8_range_k<<<64, 256>>>(wqb_s, size_t((H_loc*D)>>5)*(qr>>5), seed + 17, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(woa_w, size_t(o_grp*kOLoraRank)*4096, seed + 18);
        fill_u8_range_k<<<64, 256>>>(woa_s, size_t((o_grp*kOLoraRank)>>5)*(4096>>5), seed + 19, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(wob_w, size_t(H)*o_mid, seed + 20);
        fill_u8_range_k<<<64, 256>>>(wob_s, size_t(H>>5)*(o_mid>>5), seed + 21, 7u, 122u);
        fill_bf16_k<<<256, 256>>>(gate_w, size_t(E)*H, seed + 22, 0.25f);
        fill_f32_k<<<4, 256>>>(gate_b, E, seed + 23, 0.1f);
        fill_fp8_k<<<256, 256>>>(sh_w1_w, size_t(I_sh)*H, seed + 24);
        fill_u8_range_k<<<64, 256>>>(sh_w1_s, size_t(I_sh>>5)*(H>>5), seed + 25, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(sh_w3_w, size_t(I_sh)*H, seed + 26);
        fill_u8_range_k<<<64, 256>>>(sh_w3_s, size_t(I_sh>>5)*(H>>5), seed + 27, 7u, 122u);
        fill_fp8_k<<<256, 256>>>(sh_w2_w, size_t(H)*I_sh, seed + 28);
        fill_u8_range_k<<<64, 256>>>(sh_w2_s, size_t(H>>5)*(I_sh>>5), seed + 29, 7u, 122u);
        experts.init(E, H, I_rank, true, seed + 100u + static_cast<uint32_t>(L) * 1000u);
    }

    void destroy() {
        cudaFree(hc_attn_fn); cudaFree(hc_attn_sc); cudaFree(hc_attn_bs);
        cudaFree(hc_ffn_fn); cudaFree(hc_ffn_sc); cudaFree(hc_ffn_bs);
        cudaFree(attn_norm); cudaFree(ffn_norm); cudaFree(q_norm); cudaFree(kv_norm); cudaFree(attn_sink);
        cudaFree(wqa_w); cudaFree(wqa_s); cudaFree(wkv_w); cudaFree(wkv_s);
        cudaFree(wqb_w); cudaFree(wqb_s); cudaFree(woa_w); cudaFree(woa_s); cudaFree(wob_w); cudaFree(wob_s);
        cudaFree(gate_w); cudaFree(gate_b);
        cudaFree(sh_w1_w); cudaFree(sh_w1_s); cudaFree(sh_w3_w); cudaFree(sh_w3_s); cudaFree(sh_w2_w); cudaFree(sh_w2_s);
        experts.destroy();
    }
};

void bench_full_3layer_dspark_body(cudaStream_t stream) {
    std::printf("\n=== [BENCH] Full 3-Layer DSpark Body Cold-L2 (TP4 rank, E=128 top-3, I=576, SWA=128) ===\n");
    const int H = kHiddenSize, H4 = 4 * H, qr = kQLoraRank, D = kHeadDim;
    const int H_loc = kHeadsPerRank, o_grp = kOGroups / kWorldSize, o_mid = o_grp * kOLoraRank;
    const int E = kDsparkRoutedExperts, topk = kDsparkTopK, I_rank = kMoeInterPerRank, I_sh = kMoeInterPerRank;
    const int max_B = 16, max_M = 80;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    DsparkLayerBufs layers[3];
    for (int L = 0; L < 3; ++L) layers[L].init(L, 10000u + L * 2000u);

    __nv_bfloat16 *d_embed, *d_final_norm, *d_win_kv[3];
    CHECK_CUDA(cudaMalloc(&d_embed, size_t(kVocabBench) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_final_norm, H * 2));
    fill_bf16_k<<<256, 256>>>(d_embed, size_t(kVocabBench) * H, 501u, 1.2f);
    fill_bf16_k<<<64, 256>>>(d_final_norm, H, 502u, 1.0f);
    for (int L = 0; L < 3; ++L) {
        CHECK_CUDA(cudaMalloc(&d_win_kv[L], size_t(max_B) * kSwaWindow * D * 2));
        fill_bf16_k<<<256, 256>>>(d_win_kv[L], size_t(max_B) * kSwaWindow * D, 510u + L, 0.8f);
    }

    // Shared runtime scratch buffers
    int32_t *d_toks_full, *d_toks_ded, *d_pos, *d_slot_ids, *d_win_start, *d_win_count;
    float *d_freqs32;
    __nv_bfloat16 *d_h4_a, *d_h4_b, *d_x_norm, *d_x_pre, *d_qr, *d_kv_cur, *d_kv_ded, *d_q_loc, *d_q_ded, *d_o_loc, *d_o_mid;
    float *d_pm_a, *d_pm_b, *d_hc_post, *d_hc_comb, *d_hc_mix, *d_rsqrt, *d_split_sc, *d_sub_out;
    uint8_t *d_act_fp8, *d_act_sc, *d_mid_fp8, *d_mid_sc;
    float *d_raw_sc, *d_rw, *d_pair_rw, *d_sh_g, *d_sh_u, *d_sh_out, *d_sh_gu_sc, *d_pair_out;
    __nv_bfloat16 *d_sh_act_bf;
    uint8_t *d_sh_afp8, *d_sh_asc, *d_moe_afp8, *d_moe_asc, *d_pair_slot;
    int32_t *d_eids, *d_aexp, *d_eoffs, *d_erows, *d_t2p, *d_nact;
    uint32_t *d_arrive, *d_work_ctr, *d_ticket, *d_sh_arrive, *d_sink;
    uint4 *d_thrash;

    auto m = [](auto** p, size_t b) { CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(p), b)); };
    m(&d_toks_full, max_M * 4); m(&d_toks_ded, (max_B + 1) * 4); m(&d_pos, max_M * 4);
    m(&d_slot_ids, max_B * 4); m(&d_win_start, max_B * 4); m(&d_win_count, max_B * 4); m(&d_freqs32, 32 * 4);
    m(&d_h4_a, size_t(max_M) * H4 * 2); m(&d_h4_b, size_t(max_M) * H4 * 2);
    m(&d_x_norm, size_t(max_M) * H * 2); m(&d_x_pre, size_t(max_M) * H * 2);
    m(&d_qr, size_t(max_M) * qr * 2); m(&d_kv_cur, size_t(max_M) * D * 2); m(&d_kv_ded, size_t(max_B + 1) * D * 2);
    m(&d_q_loc, size_t(max_M) * H_loc * D * 2); m(&d_q_ded, size_t(max_B + 1) * H_loc * D * 2);
    m(&d_o_loc, size_t(max_M) * H_loc * D * 2); m(&d_o_mid, size_t(max_M) * o_mid * 2);
    m(&d_pm_a, max_M * 4 * 4); m(&d_pm_b, max_M * 4 * 4); m(&d_hc_post, max_M * 4 * 4); m(&d_hc_comb, max_M * 16 * 4);
    m(&d_hc_mix, max_M * 24 * 4); m(&d_rsqrt, max_M * 4); m(&d_split_sc, size_t(max_M) * 24 * 8 * 4);
    m(&d_sub_out, size_t(max_M) * H * 4);
    m(&d_act_fp8, size_t(max_M) * H_loc * D); m(&d_act_sc, size_t(max_M) * ((H_loc * D) >> 5));
    m(&d_mid_fp8, size_t(max_M) * o_mid); m(&d_mid_sc, size_t(max_M) * (o_mid >> 5));
    m(&d_raw_sc, size_t(max_M) * E * 4); m(&d_rw, max_M * topk * 4); m(&d_pair_rw, max_M * topk * 4);
    m(&d_sh_g, size_t(max_M) * I_sh * 4); m(&d_sh_u, size_t(max_M) * I_sh * 4);
    m(&d_sh_act_bf, size_t(max_M) * I_sh * 2); m(&d_sh_out, size_t(max_M) * H * 4);
    m(&d_sh_gu_sc, size_t(2) * max_M * I_sh * 4); m(&d_pair_out, size_t(max_M) * topk * H * 4);
    m(&d_sh_afp8, size_t(max_M) * I_sh); m(&d_sh_asc, size_t(max_M) * (I_sh >> 5));
    m(&d_moe_afp8, size_t(max_M) * topk * I_rank); m(&d_moe_asc, size_t(max_M) * topk * (I_rank >> 5));
    m(&d_pair_slot, max_M * topk);
    m(&d_eids, max_M * topk * 4); m(&d_aexp, E * 4); m(&d_eoffs, (E + 1) * 4);
    m(&d_erows, max_M * topk * 4); m(&d_t2p, max_M * topk * 4); m(&d_nact, 4);
    m(&d_arrive, 4); m(&d_work_ctr, 8); m(&d_ticket, size_t(max_M) * (H / 64) * 4);
    m(&d_sh_arrive, 64 * 4); m(&d_sink, 4);
    const size_t thrash_bytes = 96ULL * 1024 * 1024;
    m(&d_thrash, thrash_bytes);
    CHECK_CUDA(cudaMemset(d_thrash, 0x3C, thrash_bytes));
    CHECK_CUDA(cudaMemset(d_arrive, 0, 4));
    CHECK_CUDA(cudaMemset(d_ticket, 0, size_t(max_M) * (H / 64) * 4));
    CHECK_CUDA(cudaMemset(d_sh_arrive, 0, 64 * 4));
    CHECK_CUDA(cudaMemset(d_sink, 0, 4));

    std::vector<float> h_freqs(32);
    for (int i = 0; i < 32; ++i) h_freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
    CHECK_CUDA(cudaMemcpy(d_freqs32, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));

    cudaStream_t aux_stream;
    CHECK_CUDA(cudaStreamCreate(&aux_stream));
    cudaEvent_t ev_in, ev_sh, e0, e1;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_sh, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));

    // Warm up GB10 clocks to 2200 MHz
    for (int w = 0; w < 6; ++w) thrash_l2_k<<<256, 256, 0, stream>>>(d_thrash, thrash_bytes / 16, d_sink);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    struct BenchCfg { const char* name; int B; int K; };
    const BenchCfg cfgs[] = {
        {"C1  (B=1,  K=5)", 1, 5},
        {"C1  (B=1,  K=7)", 1, 7},
        {"C4  (B=4,  K=5)", 4, 5},
        {"C8  (B=8,  K=5)", 8, 5},
        {"C16 (B=16, K=5)", 16, 5},
    };

    for (const auto& c : cfgs) {
        const int B = c.B, K = c.K, M_d = B * K, M_ded = B + 1;
        std::vector<int32_t> h_full(M_d), h_ded(M_ded), h_pos(M_d), h_sid(B), h_ws(B), h_wc(B);
        for (int b = 0; b < B; ++b) {
            h_sid[b] = b; h_ws[b] = 0; h_wc[b] = kSwaWindow;
            h_ded[b] = 21 + b * 41;
            h_full[b * K] = h_ded[b];
            h_pos[b * K] = 128 + b * 7;
            for (int j = 1; j < K; ++j) { h_full[b * K + j] = 1777; h_pos[b * K + j] = 128 + b * 7 + j; }
        }
        h_ded[B] = 1777;
        CHECK_CUDA(cudaMemcpy(d_toks_full, h_full.data(), M_d * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_toks_ded, h_ded.data(), M_ded * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M_d * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slot_ids, h_sid.data(), B * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_win_start, h_ws.data(), B * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_win_count, h_wc.data(), B * 4, cudaMemcpyHostToDevice));

        // ------------------------------------------------------------------
        // BASELINE: Verbatim current `run_dspark_body_eager` (3 layers)
        // ------------------------------------------------------------------
        auto run_baseline = [&]() {
            baseline::rt_embed_mhc_init_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream>>>(
                d_toks_full, d_embed, d_h4_a, d_pm_a, M_d, H, kVocabBench);
            auto mhc_base = [&](const __nv_bfloat16* h4_src, const float* fn) {
                if (M_d <= 16) {
                    baseline::rt_mhc_rsqrt_kernel<<<M_d, 256, 0, stream>>>(h4_src, d_rsqrt, M_d, H4, kRmsNormEps);
                    baseline::rt_mhc_project_smallm_f32_kernel<<<dim3(24, (M_d + 7) / 8), 256, 0, stream>>>(
                        h4_src, fn, d_rsqrt, d_hc_mix, M_d, H4);
                } else {
                    baseline::rt_mhc_project_fused_large_f32_kernel<<<(M_d + 31) / 32, 256, 0, stream>>>(
                        h4_src, fn, d_hc_mix, M_d, H4, kRmsNormEps);
                }
            };
            const int h_warps = (M_d <= 8) ? 1 : ((M_d <= 16) ? 2 : 4);
            const int max_act = std::min(M_d * topk, E);
            for (int L = 0; L < 3; ++L) {
                const auto& lw = layers[L];
                // Attn mHC (unfused!)
                mhc_base(d_h4_a, lw.hc_attn_fn);
                baseline::rt_mhc_split_sinkhorn_kernel<<<M_d, 16, 0, stream>>>(
                    d_hc_mix, lw.hc_attn_sc, lw.hc_attn_bs, d_pm_b, d_hc_post, d_hc_comb, M_d);
                baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(
                    d_h4_a, d_pm_a, lw.attn_norm, d_x_norm, M_d, H, kRmsNormEps);
                // Attn sublayer (NO L0 dedup, separate quant, separate RoPE, separate inv_rope+quant!)
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(
                    d_x_norm, d_act_fp8, d_act_sc, M_d, H);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqa_w, lw.wqa_s, d_qr, M_d, qr, H, 1, H, 0, qr, 0, qr, stream);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wkv_w, lw.wkv_s, d_kv_cur, M_d, D, H, 1, H, 0, D, 0, D, stream);
                baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_d, 256, 0, stream>>>(
                    d_qr, lw.q_norm, d_act_fp8, d_act_sc, M_d, qr, kRmsNormEps);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqb_w, lw.wqb_s, d_q_loc, M_d, H_loc * D, qr, 1, qr, 0, H_loc * D, 0, H_loc * D, stream);
                baseline::rt_rope_tail64_bf16_kernel<<<dim3(H_loc, M_d), 32, 0, stream>>>(d_q_loc, d_pos, d_freqs32, M_d, H_loc, D, false);
                baseline::rt_dspark_kv_norm_rope_qdq_kernel<<<M_d, 256, 0, stream>>>(d_kv_cur, lw.kv_norm, d_pos, d_freqs32, M_d, kRmsNormEps);
                baseline::rt_dspark_bidir_attn_kernel<<<dim3((H_loc + h_warps - 1) / h_warps, M_d), dim3(32, h_warps), 0, stream>>>(
                    d_q_loc, d_win_kv[L], d_slot_ids, d_win_start, d_win_count, d_kv_cur, lw.attn_sink, d_o_loc, attn_scale, B, K, H_loc);
                baseline::rt_rope_tail64_bf16_kernel<<<dim3(H_loc, M_d), 32, 0, stream>>>(d_o_loc, d_pos, d_freqs32, M_d, H_loc, D, true);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((o_grp * 4096) >> 5) / 4, M_d), dim3(32, 4), 0, stream>>>(
                    d_o_loc, d_act_fp8, d_act_sc, M_d, o_grp * 4096);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.woa_w, lw.woa_s, d_o_mid, M_d, kOLoraRank, 4096, o_grp, o_grp * 4096, 4096, o_mid, kOLoraRank, kOLoraRank, stream);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((o_mid >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(
                    d_o_mid, d_act_fp8, d_act_sc, M_d, o_mid);
                baseline::launch_linear_mxfp8<false>(d_act_fp8, d_act_sc, lw.wob_w, lw.wob_s, d_sub_out, M_d, H, o_mid, 1, o_mid, 0, H, 0, H, stream);
                baseline::rt_mhc_post_update_kernel<<<dim3((H / 8 + 255) / 256, M_d), 256, 0, stream>>>(
                    d_h4_a, d_sub_out, d_hc_post, d_hc_comb, d_h4_b, M_d, H);

                // FFN mHC (unfused!)
                mhc_base(d_h4_b, lw.hc_ffn_fn);
                baseline::rt_mhc_split_sinkhorn_kernel<<<M_d, 16, 0, stream>>>(
                    d_hc_mix, lw.hc_ffn_sc, lw.hc_ffn_bs, d_pm_a, d_hc_post, d_hc_comb, M_d);
                baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(
                    d_h4_b, d_pm_b, lw.ffn_norm, d_x_norm, M_d, H, kRmsNormEps);
                // Legacy MoE + 5-launch unfused shared expert!
                if (M_d <= 16) dspark_router_bf16_tc_kernel<1><<<dim3(E / 8, 1), 128, 0, stream>>>(d_x_norm, lw.gate_w, d_raw_sc, M_d, E, H);
                else           dspark_router_bf16_tc_kernel<2><<<dim3(E / 8, (M_d + 31) / 32), 128, 0, stream>>>(d_x_norm, lw.gate_w, d_raw_sc, M_d, E, H);
                baseline::rt_router_topk_generic_canonical_kernel<<<M_d, 32, 0, stream>>>(d_raw_sc, lw.gate_b, d_eids, d_rw, M_d, E, topk);
                baseline::rt_moe_pack_csr_generic_kernel<<<1, 256, 0, stream>>>(
                    d_eids, d_rw, M_d, E, topk, d_aexp, d_eoffs, d_erows, d_pair_rw, d_t2p, d_nact);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(
                    d_x_norm, d_act_fp8, d_act_sc, M_d, H);
                // 5-launch unfused shared expert overlapped on aux_stream (exact match to runtime.cu!)
                cudaEventRecord(ev_in, stream);
                cudaStreamWaitEvent(aux_stream, ev_in, 0);
                baseline::launch_linear_mxfp8<false>(d_act_fp8, d_act_sc, lw.sh_w1_w, lw.sh_w1_s, d_sh_g, M_d, I_sh, H, 1, H, 0, I_sh, 0, I_sh, aux_stream);
                baseline::launch_linear_mxfp8<false>(d_act_fp8, d_act_sc, lw.sh_w3_w, lw.sh_w3_s, d_sh_u, M_d, I_sh, H, 1, H, 0, I_sh, 0, I_sh, aux_stream);
                baseline::rt_shared_swiglu_clamp_bf16_kernel<<<(M_d * I_sh + 255) / 256, 256, 0, aux_stream>>>(d_sh_g, d_sh_u, d_sh_act_bf, M_d * I_sh);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((I_sh >> 5) + 3) / 4, M_d), dim3(32, 4), 0, aux_stream>>>(d_sh_act_bf, d_sh_afp8, d_sh_asc, M_d, I_sh);
                baseline::launch_linear_mxfp8<false>(d_sh_afp8, d_sh_asc, lw.sh_w2_w, lw.sh_w2_s, d_sh_out, M_d, H, I_sh, 1, I_sh, 0, H, 0, H, aux_stream);
                cudaEventRecord(ev_sh, aux_stream);
                // Legacy routed MoE + pair_out spill + combine
                if (M_d <= 16) {
                    baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I_rank + 31) / 32, max_act), 128, 0, stream>>>(
                        d_act_fp8, d_act_sc, d_erows, d_pair_rw, d_eoffs, d_aexp,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs,
                        d_moe_afp8, d_moe_asc, H, I_rank);
                    baseline::rt_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                        d_moe_afp8, d_moe_asc, d_eoffs, d_aexp, lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs,
                        d_pair_out, I_rank, H);
                } else {
                    baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3((I_rank + 63) / 64, max_act), 256, 0, stream>>>(
                        d_act_fp8, d_act_sc, d_erows, d_pair_rw, d_eoffs, d_aexp,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs,
                        d_moe_afp8, d_moe_asc, H, I_rank);
                    baseline::rt_moe_exact1214_w2_resident_kernel<2, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                        d_moe_afp8, d_moe_asc, d_eoffs, d_aexp, lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs,
                        d_pair_out, I_rank, H);
                }
                cudaStreamWaitEvent(stream, ev_sh, 0);
                baseline::rt_moe_canonical_combine_generic_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream>>>(
                    d_pair_out, d_t2p, d_sh_out, d_sub_out, M_d, H, topk);
                baseline::rt_mhc_post_update_kernel<<<dim3((H / 8 + 255) / 256, M_d), 256, 0, stream>>>(
                    d_h4_b, d_sub_out, d_hc_post, d_hc_comb, d_h4_a, M_d, H);
            }
            baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(
                d_h4_a, d_pm_a, d_final_norm, d_x_norm, M_d, H, kRmsNormEps, d_x_pre);
        };

        // ------------------------------------------------------------------
        // OPTIMIZED: Pass 15D Modernized 3-Layer DSpark Body (`ds41_dspark_body_opt`)
        // ------------------------------------------------------------------
        auto run_opt = [&]() {
            const int h_warps = (M_d <= 8) ? 1 : ((M_d <= 16) ? 2 : 4);
            // Layer 0 Entry: 1-launch dedup `embed + h4 + rsqrt + attn_norm + MXFP8 quant` on ONLY M_ded = B + 1 rows!
            launch_dspark_dedup_embed_mhc_init_norm_quant(
                d_toks_ded, d_embed, ds41::pack::DTYPE_BF16, layers[0].attn_norm, ds41::pack::DTYPE_BF16,
                d_h4_a, d_rsqrt, d_x_norm, d_act_fp8, d_act_sc, M_ded, H, kVocabBench, kRmsNormEps, stream);

            for (int L = 0; L < 3; ++L) {
                const auto& lw = layers[L];
                const bool is_l0 = (L == 0);
                const int M_pre = is_l0 ? M_ded : M_d;

                // 1. High-BW 192-CTA Split-8 mHC Proj + Last-CTA Sinkhorn (`M_ded` on L0, `M_d` on L1/L2)
                launch_dspark_mhc_project_sinkhorn(
                    d_h4_a, lw.hc_attn_fn, ds41::pack::DTYPE_F32, d_rsqrt, d_split_sc, d_arrive,
                    lw.hc_attn_sc, ds41::pack::DTYPE_F32, lw.hc_attn_bs, ds41::pack::DTYPE_F32,
                    d_pm_b, d_hc_post, d_hc_comb, M_pre, H4, stream);

                // 2. Attention Pre-RoPE (`M_ded` on L0 -> 2.5x–4.71x reduction!) + Fused RoPE
                if (is_l0) {
                    baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqa_w, lw.wqa_s, d_qr, M_ded, qr, H, 1, H, 0, qr, 0, qr, stream);
                    baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wkv_w, lw.wkv_s, d_kv_ded, M_ded, D, H, 1, H, 0, D, 0, D, stream);
                    baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_ded, 256, 0, stream>>>(
                        d_qr, lw.q_norm, d_act_fp8, d_act_sc, M_ded, qr, kRmsNormEps);
                    launch_dspark_dedup_wq_b_rope(
                        d_act_fp8, d_act_sc, lw.wqb_w, lw.wqb_s, d_pos, d_freqs32, d_q_loc, B, K, H_loc * D, qr, 0, stream);
                    launch_dspark_dedup_kv_norm_rope_qdq(d_kv_ded, lw.kv_norm, ds41::pack::DTYPE_BF16, d_pos, d_freqs32, d_kv_cur, B, K, kRmsNormEps, stream);
                } else {
                    baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqa_w, lw.wqa_s, d_qr, M_d, qr, H, 1, H, 0, qr, 0, qr, stream);
                    baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wkv_w, lw.wkv_s, d_kv_cur, M_d, D, H, 1, H, 0, D, 0, D, stream);
                    baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_d, 256, 0, stream>>>(
                        d_qr, lw.q_norm, d_act_fp8, d_act_sc, M_d, qr, kRmsNormEps);
                    ds41::decode_fused::launch_wq_b_rope_p12(
                        d_act_fp8, d_act_sc, lw.wqb_w, lw.wqb_s, d_q_loc, M_d, H_loc * D, qr, 0, d_pos, d_freqs32, stream);
                    baseline::rt_dspark_kv_norm_rope_qdq_kernel<<<M_d, 256, 0, stream>>>(
                        d_kv_cur, lw.kv_norm, d_pos, d_freqs32, M_d, kRmsNormEps);
                }

                // 3. Bidir Attention + Fused InvRoPE+Quant + Fused `wo_a_fp8` + Fast `wo_b`
                baseline::rt_dspark_bidir_attn_kernel<<<dim3((H_loc + h_warps - 1) / h_warps, M_d), dim3(32, h_warps), 0, stream>>>(
                    d_q_loc, d_win_kv[L], d_slot_ids, d_win_start, d_win_count, d_kv_cur, lw.attn_sink, d_o_loc, attn_scale, B, K, H_loc);
                launch_dspark_inv_rope_tail64_quant_fp8(d_o_loc, d_pos, d_freqs32, d_act_fp8, d_act_sc, M_d, H_loc, stream);
                ds41::decode_fused::launch_wo_a_fp8_p12(
                    d_act_fp8, d_act_sc, lw.woa_w, lw.woa_s, d_mid_fp8, d_mid_sc, M_d, kOLoraRank, 4096, o_grp, 0, stream);
                ds41::decode_fused::launch_wo_b_p12(
                    d_mid_fp8, d_mid_sc, lw.wob_w, lw.wob_s, d_sub_out, M_d, H, o_mid, 0, o_mid, stream);

                // 4. Fused Attn Post-Update + rsqrt + Pre-Mix + FFN Norm + MXFP8 Quant (zero-copy `DEDUP_IN` on L0!)
                if (is_l0) {
                    launch_dspark_mhc_post_update_norm_quant<false, true, true, false>(
                        d_h4_a, d_sub_out, d_hc_post, d_hc_comb, d_pm_b,
                        lw.ffn_norm, ds41::pack::DTYPE_BF16, d_h4_b, d_rsqrt,
                        d_x_norm, d_act_fp8, d_act_sc, nullptr, M_d, B, K, H, kRmsNormEps, stream);
                } else {
                    launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                        d_h4_a, d_sub_out, d_hc_post, d_hc_comb, d_pm_b,
                        lw.ffn_norm, ds41::pack::DTYPE_BF16, d_h4_b, d_rsqrt,
                        d_x_norm, d_act_fp8, d_act_sc, nullptr, M_d, B, K, H, kRmsNormEps, stream);
                }

                // 5. High-BW 192-CTA Split-8 FFN mHC Proj + Last-CTA Sinkhorn
                launch_dspark_mhc_project_sinkhorn(
                    d_h4_b, lw.hc_ffn_fn, ds41::pack::DTYPE_F32, d_rsqrt, d_split_sc, d_arrive,
                    lw.hc_ffn_sc, ds41::pack::DTYPE_F32, lw.hc_ffn_bs, ds41::pack::DTYPE_F32,
                    d_pm_a, d_hc_post, d_hc_comb, M_d, H4, stream);

                // 6. Fast DSpark MoE (`E=128, topk=3`, 2-launch fused shared + 255 GB/s routed + ZERO pair_out spill!)
                launch_dspark_moe_sublayer_fast(
                    d_x_norm, d_act_fp8, d_act_sc, lw.gate_w, lw.gate_b, ds41::pack::DTYPE_F32,
                    lw.sh_w1_w, lw.sh_w1_s, lw.sh_w3_w, lw.sh_w3_s, lw.sh_w2_w, lw.sh_w2_s,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs,
                    d_raw_sc, d_eids, d_rw,
                    d_aexp, d_eoffs, d_erows, d_pair_rw, d_t2p, d_pair_slot,
                    d_nact, d_work_ctr, d_ticket,
                    d_sh_gu_sc, d_sh_arrive, d_sh_afp8, d_sh_asc, d_sh_out,
                    d_moe_afp8, d_moe_asc, d_sub_out,
                    true, M_d, E, I_rank, I_sh, H, kSMs, stream, aux_stream, ev_in, ev_sh);

                // 7. Fused FFN Post-Update + Next Attn Norm + Quant (OR Final Norm + x_pre_out on L2!)
                if (L < 2) {
                    launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                        d_h4_b, d_sub_out, d_hc_post, d_hc_comb, d_pm_a,
                        layers[L + 1].attn_norm, ds41::pack::DTYPE_BF16, d_h4_a, d_rsqrt,
                        d_x_norm, d_act_fp8, d_act_sc, nullptr, M_d, B, K, H, kRmsNormEps, stream);
                } else {
                    launch_dspark_mhc_post_update_norm_quant<false, false, false, true>(
                        d_h4_b, d_sub_out, d_hc_post, d_hc_comb, d_pm_a,
                        d_final_norm, ds41::pack::DTYPE_BF16, d_h4_a, nullptr,
                        d_x_norm, nullptr, nullptr, d_x_pre, M_d, B, K, H, kRmsNormEps, stream);
                }
            }
        };

        auto bench_cold_ms = [&](auto fn) {
            for (int w = 0; w < 2; ++w) {
                thrash_l2_k<<<256, 256, 0, stream>>>(d_thrash, thrash_bytes / 16, d_sink);
                fn();
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> ms_list(11);
            for (int t = 0; t < 11; ++t) {
                thrash_l2_k<<<256, 256, 0, stream>>>(d_thrash, thrash_bytes / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e0, stream));
                fn();
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float dt = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&dt, e0, e1));
                ms_list[t] = dt;
            }
            std::sort(ms_list.begin(), ms_list.end());
            return ms_list[5];
        };

        // Also measure CUDA-Graph replay for both baseline and optimized!
        auto bench_graph_cold_ms = [&](auto fn) {
            cudaGraph_t gr; cudaGraphExec_t ge;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CHECK_CUDA(cudaStreamEndCapture(stream, &gr));
            CHECK_CUDA(cudaGraphInstantiate(&ge, gr, 0));
            const float ms = bench_cold_ms([&]() { CHECK_CUDA(cudaGraphLaunch(ge, stream)); });
            CHECK_CUDA(cudaGraphExecDestroy(ge));
            CHECK_CUDA(cudaGraphDestroy(gr));
            return ms;
        };

        const float before_eager = bench_cold_ms(run_baseline);
        const float after_eager  = bench_cold_ms(run_opt);
        const float before_graph = bench_graph_cold_ms(run_baseline);
        const float after_graph  = bench_graph_cold_ms(run_opt);
        int32_t h_nact_last = 0;
        CHECK_CUDA(cudaMemcpy(&h_nact_last, d_nact, 4, cudaMemcpyDeviceToHost));
        std::printf("  %s (L2 n_act=%3d) | Eager: %6.3f -> %6.3f ms (%.2fx, -%.3f ms) | Graph: %6.3f -> %6.3f ms (%.2fx, -%.3f ms)\n",
                    c.name, h_nact_last,
                    before_eager, after_eager, before_eager / after_eager, before_eager - after_eager,
                    before_graph, after_graph, before_graph / after_graph, before_graph - after_graph);

        // Component X-ray for C1 (K=5) and C16 (K=5)
        if ((B == 1 && K == 5) || (B == 16 && K == 5)) {
            auto time_seg = [&](auto fn) {
                thrash_l2_k<<<256, 256, 0, stream>>>(d_thrash, thrash_bytes / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e0, stream));
                fn();
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float dt = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&dt, e0, e1));
                return dt;
            };
            const auto& lw = layers[0];
            const float t_mhc_b = time_seg([&]() {
                if (M_d <= 16) {
                    baseline::rt_mhc_rsqrt_kernel<<<M_d, 256, 0, stream>>>(d_h4_a, d_rsqrt, M_d, H4, kRmsNormEps);
                    baseline::rt_mhc_project_smallm_f32_kernel<<<dim3(24, (M_d + 7) / 8), 256, 0, stream>>>(d_h4_a, lw.hc_attn_fn, d_rsqrt, d_hc_mix, M_d, H4);
                } else {
                    baseline::rt_mhc_project_fused_large_f32_kernel<<<(M_d + 31) / 32, 256, 0, stream>>>(d_h4_a, lw.hc_attn_fn, d_hc_mix, M_d, H4, kRmsNormEps);
                }
                baseline::rt_mhc_split_sinkhorn_kernel<<<M_d, 16, 0, stream>>>(d_hc_mix, lw.hc_attn_sc, lw.hc_attn_bs, d_pm_b, d_hc_post, d_hc_comb, M_d);
                baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(d_h4_a, d_pm_a, lw.attn_norm, d_x_norm, M_d, H, kRmsNormEps);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(d_x_norm, d_act_fp8, d_act_sc, M_d, H);
                baseline::rt_mhc_post_update_kernel<<<dim3((H / 8 + 255) / 256, M_d), 256, 0, stream>>>(d_h4_a, d_sub_out, d_hc_post, d_hc_comb, d_h4_b, M_d, H);
            });
            const float t_mhc_o = time_seg([&]() {
                launch_dspark_mhc_project_sinkhorn(d_h4_a, lw.hc_attn_fn, ds41::pack::DTYPE_F32, d_rsqrt, d_split_sc, d_arrive,
                    lw.hc_attn_sc, ds41::pack::DTYPE_F32, lw.hc_attn_bs, ds41::pack::DTYPE_F32, d_pm_b, d_hc_post, d_hc_comb, M_d, H4, stream);
                launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                    d_h4_a, d_sub_out, d_hc_post, d_hc_comb, d_pm_b, lw.ffn_norm, ds41::pack::DTYPE_BF16,
                    d_h4_b, d_rsqrt, d_x_norm, d_act_fp8, d_act_sc, nullptr, M_d, B, K, H, kRmsNormEps, stream);
            });
            const float t_l0_b = time_seg([&]() {
                baseline::rt_embed_mhc_init_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream>>>(d_toks_full, d_embed, d_h4_a, d_pm_a, M_d, H, kVocabBench);
                baseline::rt_mhc_pre_mix_rmsnorm_kernel<<<M_d, 256, 0, stream>>>(d_h4_a, d_pm_a, lw.attn_norm, d_x_norm, M_d, H, kRmsNormEps);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((H >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(d_x_norm, d_act_fp8, d_act_sc, M_d, H);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqa_w, lw.wqa_s, d_qr, M_d, qr, H, 1, H, 0, qr, 0, qr, stream);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wkv_w, lw.wkv_s, d_kv_cur, M_d, D, H, 1, H, 0, D, 0, D, stream);
                baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_d, 256, 0, stream>>>(d_qr, lw.q_norm, d_act_fp8, d_act_sc, M_d, qr, kRmsNormEps);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqb_w, lw.wqb_s, d_q_loc, M_d, H_loc * D, qr, 1, qr, 0, H_loc * D, 0, H_loc * D, stream);
                baseline::rt_rope_tail64_bf16_kernel<<<dim3(H_loc, M_d), 32, 0, stream>>>(d_q_loc, d_pos, d_freqs32, M_d, H_loc, D, false);
                baseline::rt_dspark_kv_norm_rope_qdq_kernel<<<M_d, 256, 0, stream>>>(d_kv_cur, lw.kv_norm, d_pos, d_freqs32, M_d, kRmsNormEps);
            });
            const float t_l0_o = time_seg([&]() {
                launch_dspark_dedup_embed_mhc_init_norm_quant(d_toks_ded, d_embed, ds41::pack::DTYPE_BF16, lw.attn_norm, ds41::pack::DTYPE_BF16,
                    d_h4_a, d_rsqrt, d_x_norm, d_act_fp8, d_act_sc, M_ded, H, kVocabBench, kRmsNormEps, stream);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wqa_w, lw.wqa_s, d_qr, M_ded, qr, H, 1, H, 0, qr, 0, qr, stream);
                baseline::launch_linear_mxfp8<true>(d_act_fp8, d_act_sc, lw.wkv_w, lw.wkv_s, d_kv_ded, M_ded, D, H, 1, H, 0, D, 0, D, stream);
                baseline::rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<M_ded, 256, 0, stream>>>(d_qr, lw.q_norm, d_act_fp8, d_act_sc, M_ded, qr, kRmsNormEps);
                launch_dspark_dedup_wq_b_rope(d_act_fp8, d_act_sc, lw.wqb_w, lw.wqb_s, d_pos, d_freqs32, d_q_loc, B, K, H_loc * D, qr, 0, stream);
                launch_dspark_dedup_kv_norm_rope_qdq(d_kv_ded, lw.kv_norm, ds41::pack::DTYPE_BF16, d_pos, d_freqs32, d_kv_cur, B, K, kRmsNormEps, stream);
            });
            const float t_moe_b = time_seg([&]() {
                const int max_act = std::min(M_d * topk, E);
                if (M_d <= 16) dspark_router_bf16_tc_kernel<1><<<dim3(E / 8, 1), 128, 0, stream>>>(d_x_norm, lw.gate_w, d_raw_sc, M_d, E, H);
                else           dspark_router_bf16_tc_kernel<2><<<dim3(E / 8, (M_d + 31) / 32), 128, 0, stream>>>(d_x_norm, lw.gate_w, d_raw_sc, M_d, E, H);
                baseline::rt_router_topk_generic_canonical_kernel<<<M_d, 32, 0, stream>>>(d_raw_sc, lw.gate_b, d_eids, d_rw, M_d, E, topk);
                baseline::rt_moe_pack_csr_generic_kernel<<<1, 256, 0, stream>>>(d_eids, d_rw, M_d, E, topk, d_aexp, d_eoffs, d_erows, d_pair_rw, d_t2p, d_nact);
                baseline::launch_linear_mxfp8<false>(d_act_fp8, d_act_sc, lw.sh_w1_w, lw.sh_w1_s, d_sh_g, M_d, I_sh, H, 1, H, 0, I_sh, 0, I_sh, stream);
                baseline::launch_linear_mxfp8<false>(d_act_fp8, d_act_sc, lw.sh_w3_w, lw.sh_w3_s, d_sh_u, M_d, I_sh, H, 1, H, 0, I_sh, 0, I_sh, stream);
                baseline::rt_shared_swiglu_clamp_bf16_kernel<<<(M_d * I_sh + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act_bf, M_d * I_sh);
                baseline::rt_act_quant_mxfp8_kernel<<<dim3(((I_sh >> 5) + 3) / 4, M_d), dim3(32, 4), 0, stream>>>(d_sh_act_bf, d_sh_afp8, d_sh_asc, M_d, I_sh);
                baseline::launch_linear_mxfp8<false>(d_sh_afp8, d_sh_asc, lw.sh_w2_w, lw.sh_w2_s, d_sh_out, M_d, H, I_sh, 1, I_sh, 0, H, 0, H, stream);
                if (M_d <= 16) {
                    baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3((I_rank + 31) / 32, max_act), 128, 0, stream>>>(
                        d_act_fp8, d_act_sc, d_erows, d_pair_rw, d_eoffs, d_aexp,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs, d_moe_afp8, d_moe_asc, H, I_rank);
                    baseline::rt_moe_exact1214_w2_resident_kernel<1, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                        d_moe_afp8, d_moe_asc, d_eoffs, d_aexp, lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs, d_pair_out, I_rank, H);
                } else {
                    baseline::rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3((I_rank + 63) / 64, max_act), 256, 0, stream>>>(
                        d_act_fp8, d_act_sc, d_erows, d_pair_rw, d_eoffs, d_aexp,
                        lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                        lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs, d_moe_afp8, d_moe_asc, H, I_rank);
                    baseline::rt_moe_exact1214_w2_resident_kernel<2, 8><<<dim3((H + 255) / 256, max_act), 128, 0, stream>>>(
                        d_moe_afp8, d_moe_asc, d_eoffs, d_aexp, lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs, d_pair_out, I_rank, H);
                }
                baseline::rt_moe_canonical_combine_generic_kernel<<<dim3((H + 255) / 256, M_d), 256, 0, stream>>>(
                    d_pair_out, d_t2p, d_sh_out, d_sub_out, M_d, H, topk);
            });
            const float t_moe_o = time_seg([&]() {
                launch_dspark_moe_sublayer_fast(
                    d_x_norm, d_act_fp8, d_act_sc, lw.gate_w, lw.gate_b, ds41::pack::DTYPE_F32,
                    lw.sh_w1_w, lw.sh_w1_s, lw.sh_w3_w, lw.sh_w3_s, lw.sh_w2_w, lw.sh_w2_s,
                    lw.experts.d_w1_ptrs, lw.experts.d_s1_ptrs, lw.experts.d_o1_ptrs,
                    lw.experts.d_w3_ptrs, lw.experts.d_s3_ptrs, lw.experts.d_o3_ptrs,
                    lw.experts.d_w2_ptrs, lw.experts.d_s2_ptrs, lw.experts.d_o2_ptrs,
                    d_raw_sc, d_eids, d_rw, d_aexp, d_eoffs, d_erows, d_pair_rw, d_t2p, d_pair_slot,
                    d_nact, d_work_ctr, d_ticket, d_sh_gu_sc, d_sh_arrive, d_sh_afp8, d_sh_asc, d_sh_out,
                    d_moe_afp8, d_moe_asc, d_sub_out, true, M_d, E, I_rank, I_sh, H, kSMs, stream, aux_stream, ev_in, ev_sh);
            });
            std::printf("    X-Ray (1L): mHC %.3f->%.3f ms (%.2fx) | L0-PreRoPE %.3f->%.3f ms (%.2fx) | MoE+Sh %.3f->%.3f ms (%.2fx)\n",
                        t_mhc_b, t_mhc_o, t_mhc_b / t_mhc_o,
                        t_l0_b, t_l0_o, t_l0_b / t_l0_o,
                        t_moe_b, t_moe_o, t_moe_b / t_moe_o);
        }
    }

    CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaEventDestroy(ev_in)); CHECK_CUDA(cudaEventDestroy(ev_sh));
    CHECK_CUDA(cudaStreamDestroy(aux_stream));
    for (int L = 0; L < 3; ++L) { layers[L].destroy(); cudaFree(d_win_kv[L]); }
    cudaFree(d_embed); cudaFree(d_final_norm); cudaFree(d_toks_full); cudaFree(d_toks_ded);
    cudaFree(d_pos); cudaFree(d_slot_ids); cudaFree(d_win_start); cudaFree(d_win_count); cudaFree(d_freqs32);
    cudaFree(d_h4_a); cudaFree(d_h4_b); cudaFree(d_x_norm); cudaFree(d_x_pre); cudaFree(d_qr);
    cudaFree(d_kv_cur); cudaFree(d_kv_ded); cudaFree(d_q_loc); cudaFree(d_q_ded); cudaFree(d_o_loc); cudaFree(d_o_mid);
    cudaFree(d_pm_a); cudaFree(d_pm_b); cudaFree(d_hc_post); cudaFree(d_hc_comb); cudaFree(d_hc_mix);
    cudaFree(d_rsqrt); cudaFree(d_split_sc); cudaFree(d_sub_out); cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_mid_fp8); cudaFree(d_mid_sc); cudaFree(d_raw_sc); cudaFree(d_rw); cudaFree(d_pair_rw);
    cudaFree(d_sh_g); cudaFree(d_sh_u); cudaFree(d_sh_act_bf); cudaFree(d_sh_out); cudaFree(d_sh_gu_sc);
    cudaFree(d_pair_out); cudaFree(d_sh_afp8); cudaFree(d_sh_asc); cudaFree(d_moe_afp8); cudaFree(d_moe_asc);
    cudaFree(d_pair_slot); cudaFree(d_eids); cudaFree(d_aexp); cudaFree(d_eoffs); cudaFree(d_erows);
    cudaFree(d_t2p); cudaFree(d_nact); cudaFree(d_arrive); cudaFree(d_work_ctr); cudaFree(d_ticket);
    cudaFree(d_sh_arrive); cudaFree(d_sink); cudaFree(d_thrash);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Pass 15D DSpark Body Optimization Suite on %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    test_layer0_dedup_parity(stream);
    test_mhc_and_invrope_parity(stream);
    test_dspark_moe_parity(stream);
    test_shortlist_merge_parity_and_bench(stream);
    bench_full_3layer_dspark_body(stream);

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("\nALL PASS 15D 0-ULP PARITY TESTS & BENCHMARKS PASSED!\n");
    return 0;
}

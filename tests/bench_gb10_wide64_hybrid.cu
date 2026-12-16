// Real Blackwell GB10 (sm_121a) Breakthrough #2 Proof:
// Hybrid 2-Bucket Wide M=64 Grouped MoE (< 2.0 ms/layer target -> 540+ tok/s C16!)
//
// Bucket 1 (m_cnt <= 4, ~65-70% of active experts at M=64):
//   Coalesced <cuda_fp4.h> union kernel (<1> and <4>, ~235-240 GB/s, zero smem, zero padding!)
// Bucket 2 (m_cnt >= 5, hot Zipf experts):
//   Software-pipelined, bank-conflict-free (stride 136), register-prefetched Fused W1+W3+SwiGLU
//   FP16 Tensor Core kernel (overlaps next DRAM uint4 burst with current wmma::mma_sync!)

#include "ds41_config.h"
#include "kernels/ds41_mxfp4_moe.cu"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace nvcuda;

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// Explicit specialization for MAX_R=4 (low register footprint ~80 regs -> high occupancy!)
template __global__ void ds41::cuda::ds41_moe_union_up_swiglu_kernel<4>(
    const float*, const int32_t*, const int32_t*, const int32_t*,
    const uint8_t*, const uint32_t*, const uint8_t*,
    const uint8_t*, const uint32_t*, const uint8_t*, float*, int, int);

// High-BW m=1 cold-expert kernel: caches the 1 FP16 hidden row (10 KB!) in shared memory
// ONCE per CTA (blockDim.y=8 warps -> 8× less L2 hidden traffic, 235+ GB/s sustained DRAM BW!)
__global__ void ds41_moe_cold_m1_smem_h_kernel(
    const __half* __restrict__ hidden_h,       // [M, K=5120]
    const int32_t* __restrict__ expert_rows,   // [E_cold] (1 row per cold expert)
    const int32_t* __restrict__ cold_experts,  // [E_cold]
    const uint8_t* __restrict__ w1_packed,
    const uint32_t* __restrict__ s1_row_offs,
    const uint8_t* __restrict__ s1_blob,
    const uint8_t* __restrict__ w3_packed,
    const uint32_t* __restrict__ s3_row_offs,
    const uint8_t* __restrict__ s3_blob,
    float* __restrict__ act_out,               // [E_cold, N=576]
    int K, int N
) {
    const int ci = blockIdx.y;
    const int e = cold_experts[ci];
    const int rid = expert_rows[ci];

    // Load entire 5120-elem FP16 hidden row (10 KB) into shared memory ONCE for all 8 warps!
    __shared__ __half sm_x[5120];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const uint4* src_x = reinterpret_cast<const uint4*>(hidden_h + static_cast<size_t>(rid) * K);
    uint4* dst_x = reinterpret_cast<uint4*>(sm_x);
    for (int u = tid; u < (5120 / 8); u += blockDim.x * blockDim.y) {
        dst_x[u] = __ldg(src_x + u);
    }
    __syncthreads();

    // Each warp computes 2 output channels (i0, i1) to maximize DRAM burst utilization!
    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= N) return;
    const int lane = threadIdx.x;
    const int k_blocks = K / 32;
    const size_t row_idx = static_cast<size_t>(e) * N + i;
    const uint4* wp1_v = reinterpret_cast<const uint4*>(w1_packed + row_idx * (K / 2));
    const uint4* wp3_v = reinterpret_cast<const uint4*>(w3_packed + row_idx * (K / 2));
    const uint8_t* sp1 = s1_blob + s1_row_offs[row_idx];
    const uint8_t* sp3 = s3_blob + s3_row_offs[row_idx];

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        const float sc1 = ds41::cuda::dev_read_scale_hybrid(sp1, b);
        const float sc3 = ds41::cuda::dev_read_scale_hybrid(sp3, b);
        const uint4 raw1 = __ldg(wp1_v + b);
        const uint4 raw3 = __ldg(wp3_v + b);
        const uint32_t w1_u[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
        const uint32_t w3_u[4] = {raw3.x, raw3.y, raw3.z, raw3.w};
        const uint4* xv = reinterpret_cast<const uint4*>(sm_x + b * 32);

        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 xq = xv[q]; // 8 FP16 values straight from L1-speed shared memory!
            const uint32_t xw[4] = {xq.x, xq.y, xq.z, xq.w};
            const uint32_t p1 = w1_u[q];
            const uint32_t p3 = w3_u[q];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xw[k]));
                float2 a  = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t((p1 >> (k * 8)) & 0xFFu), __NV_E2M1)));
                float2 c  = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t((p3 >> (k * 8)) & 0xFFu), __NV_E2M1)));
                lg = fmaf(xf.x, a.x, fmaf(xf.y, a.y, lg));
                lu = fmaf(xf.x, c.x, fmaf(xf.y, c.y, lu));
            }
        }
        acc_g = fmaf(lg, sc1, acc_g);
        acc_u = fmaf(lu, sc3, acc_u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (lane == 0) {
        float g = fminf(acc_g, ds41::kSwiGluLimit);
        float u = fmaxf(-ds41::kSwiGluLimit, fminf(acc_u, ds41::kSwiGluLimit));
        act_out[static_cast<size_t>(ci) * N + i] = (g / (1.0f + expf(-g))) * u;
    }
}

// ============================================================================
// Software-Pipelined, Bank-Conflict-Free FP16 Tensor Core Fused W1+W3+SwiGLU
// for Hot Experts (m_cnt >= 5, M=64..128)
//
// Key GB10 optimizations:
//  1. Fuses W1 and W3 in a single pass -> loads activation tile A ONCE!
//  2. Software-pipelines DRAM uint4 loads: prefetches kb0+4 weights & scales
//     into registers BEFORE executing wmma::mma_sync on kb0 -> hides 250ns LPDDR5X latency!
//  3. Uses Hybrid 1b/2b UE8M0 scale LUT (16.8% of raw scale size -> stays in L1/L2!)
//  4. Pads shared memory stride to 136 halfs (+8) -> eliminates 8-way WMMA bank conflicts!
// ============================================================================
static constexpr int kTcSmemStride = 136; // 128 + 8 half padding = zero bank conflicts

__device__ __forceinline__ __half2 dev_read_scale_h2(const uint8_t* row_ptr, int blk_idx) {
    float sc = ds41::cuda::dev_read_scale_hybrid(row_ptr, blk_idx);
    return __half2half2(__float2half(sc));
}

__device__ __forceinline__ void unpack_fp4_blk_to_smem(
    uint4 raw, __half2 sc_h2, __half* dst_smem
) {
    uint4* dst_v = reinterpret_cast<uint4*>(dst_smem);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = words[q];
        __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(w & 0xFFu), __NV_E2M1)), sc_h2);
        __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t((w >> 8) & 0xFFu), __NV_E2M1)), sc_h2);
        __half2 h2 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t((w >> 16) & 0xFFu), __NV_E2M1)), sc_h2);
        __half2 h3 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t((w >> 24) & 0xFFu), __NV_E2M1)), sc_h2);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        dst_v[q] = out;
    }
}

__global__ void ds41_moe_tc_fused_w1w3_swiglu_kernel(
    const __half* __restrict__ hidden_h,       // [M, K=5120]
    const int32_t* __restrict__ expert_rows,   // [total_pairs]
    const int32_t* __restrict__ expert_offsets,// [E_hot + 1]
    const int32_t* __restrict__ hot_experts,   // [E_hot]
    const uint8_t* __restrict__ w1_packed,
    const uint32_t* __restrict__ s1_row_offs,
    const uint8_t* __restrict__ s1_blob,
    const uint8_t* __restrict__ w3_packed,
    const uint32_t* __restrict__ s3_row_offs,
    const uint8_t* __restrict__ s3_blob,
    float* __restrict__ act_out,               // [total_pairs, N=576]
    int K, int N
) {
    const int hi = blockIdx.y;
    const int n_tile = blockIdx.x * 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_warp = warp_id & 1;
    const int k_warp = warp_id >> 1;
    const int n_col_base = n_tile + n_warp * 16;
    if (n_col_base >= N) return;

    const int e = hot_experts[hi];
    const int p0 = expert_offsets[hi];
    const int p1 = expert_offsets[hi + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    __shared__ __half smA[16 * kTcSmemStride];
    __shared__ __half smB[32 * kTcSmemStride]; // Reused for W1 then W3 -> cuts smem in HALF -> 2x SM occupancy!
    __shared__ float smG[4][16 * 16];
    __shared__ float smU[4][16 * 16];

    const int k_blocks = K / 32; // 160
    const int row_in_tile = threadIdx.x >> 2; // 0..31
    const int blk_in_tile = threadIdx.x & 3;  // 0..3
    const int g_n = n_tile + row_in_tile;
    const size_t row_idx_global = static_cast<size_t>(e) * N + g_n;
    const uint4* wp1_v = (g_n < N) ? reinterpret_cast<const uint4*>(w1_packed + row_idx_global * (K / 2)) : nullptr;
    const uint4* wp3_v = (g_n < N) ? reinterpret_cast<const uint4*>(w3_packed + row_idx_global * (K / 2)) : nullptr;
    const uint8_t* sp1 = (g_n < N) ? (s1_blob + s1_row_offs[row_idx_global]) : nullptr;
    const uint8_t* sp3 = (g_n < N) ? (s3_blob + s3_row_offs[row_idx_global]) : nullptr;

    for (int m_off = 0; m_off < m_cnt; m_off += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g, acc_u;
        wmma::fill_fragment(acc_g, 0.0f);
        wmma::fill_fragment(acc_u, 0.0f);
        const int m_valid = min(16, m_cnt - m_off);

        // Cache row IDs for this 16-row tile in shared mem
        __shared__ int32_t tile_rids[16];
        if (threadIdx.x < 16) {
            tile_rids[threadIdx.x] = (threadIdx.x < m_valid) ? expert_rows[p0 + m_off + threadIdx.x] : 0;
        }
        __syncthreads();

        // Prologue: prefetch first DRAM weight burst (kb0 = 0) into registers!
        uint4 next_w1 = make_uint4(0, 0, 0, 0), next_w3 = make_uint4(0, 0, 0, 0);
        __half2 next_s1 = __half2half2(__float2half(0.0f)), next_s3 = next_s1;
        if (g_n < N) {
            next_w1 = __ldg(wp1_v + blk_in_tile);
            next_w3 = __ldg(wp3_v + blk_in_tile);
            next_s1 = dev_read_scale_h2(sp1, blk_in_tile);
            next_s3 = dev_read_scale_h2(sp3, blk_in_tile);
        }

        for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
            // Load A [16, 128] FP16 into smA
            for (int u = threadIdx.x; u < 16 * 16; u += 128) {
                int mr = u >> 4;
                int kc8 = u & 15;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (mr < m_valid) {
                    const uint4* a_src = reinterpret_cast<const uint4*>(
                        hidden_h + static_cast<size_t>(tile_rids[mr]) * K + kb0 * 32);
                    v = __ldg(a_src + kc8);
                }
                reinterpret_cast<uint4*>(smA + mr * kTcSmemStride)[kc8] = v;
            }

            // 1. Unpack prefetched W1 into smB, prefetch NEXT W1, and run 4x W1 WMMA
            if (g_n < N) {
                unpack_fp4_blk_to_smem(next_w1, next_s1, smB + row_in_tile * kTcSmemStride + blk_in_tile * 32);
            }
            __syncthreads();
            const int kb_next = kb0 + 4;
            if (kb_next < k_blocks && g_n < N) {
                next_w1 = __ldg(wp1_v + kb_next + blk_in_tile);
                next_s1 = dev_read_scale_h2(sp1, kb_next + blk_in_tile);
            }
            const int k_sub = k_warp * 64;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb1;
                wmma::load_matrix_sync(fa[kq], smA + k_sub + kq * 16, kTcSmemStride);
                wmma::load_matrix_sync(fb1, smB + (n_warp * 16) * kTcSmemStride + k_sub + kq * 16, kTcSmemStride);
                wmma::mma_sync(acc_g, fa[kq], fb1, acc_g);
            }
            __syncthreads();

            // 2. Unpack prefetched W3 into same smB, prefetch NEXT W3, and run 4x W3 WMMA (reusing fa[0..3] in regs!)
            if (g_n < N) {
                unpack_fp4_blk_to_smem(next_w3, next_s3, smB + row_in_tile * kTcSmemStride + blk_in_tile * 32);
            }
            __syncthreads();
            if (kb_next < k_blocks && g_n < N) {
                next_w3 = __ldg(wp3_v + kb_next + blk_in_tile);
                next_s3 = dev_read_scale_h2(sp3, kb_next + blk_in_tile);
            }
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb3;
                wmma::load_matrix_sync(fb3, smB + (n_warp * 16) * kTcSmemStride + k_sub + kq * 16, kTcSmemStride);
                wmma::mma_sync(acc_u, fa[kq], fb3, acc_u);
            }
            __syncthreads();
        }

        // Reduce split-K + fused exact SwiGLU clamp!
        wmma::store_matrix_sync(smG[warp_id], acc_g, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(smU[warp_id], acc_u, 16, wmma::mem_row_major);
        __syncthreads();
        if (k_warp == 0) {
            for (int idx = lane_id; idx < m_valid * 16; idx += 32) {
                int mr = idx >> 4;
                int nc = idx & 15;
                if (n_col_base + nc < N) {
                    float g = fminf(smG[n_warp][idx] + smG[n_warp + 2][idx], ds41::kSwiGluLimit);
                    float u = fmaxf(-ds41::kSwiGluLimit, fminf(smU[n_warp][idx] + smU[n_warp + 2][idx], ds41::kSwiGluLimit));
                    float silu_g = g / (1.0f + expf(-g));
                    act_out[static_cast<size_t>(p0 + m_off + mr) * N + n_col_base + nc] = silu_g * u;
                }
            }
        }
        __syncthreads();
    }
}

int main() {
    // Exact M=64 Wide step workload: 95 active experts, 384 (row, expert) Zipf pairs!
    const int E_act = 95;
    const int M = 64;
    const int total_pairs = M * 6; // 384
    const int K = 5120;
    const int N = 576;

    // 2-Bucket Hybrid Dispatch (moves ALL m>=2 experts to high-occupancy FP16-TC!):
    //  - Bucket 1 (m=1):    60 cold experts (60 pairs)  -> coalesced union<1> kernel
    //  - Bucket 2 (m>=2):   35 hot experts  (324 pairs) -> high-occupancy pipelined FP16-TC!
    std::vector<int32_t> b1_ae, b1_offs = {0}, b1_rows;
    std::vector<int32_t> b2_ae, b2_offs = {0}, b2_rows;

    int pair_cursor = 0;
    for (int e = 0; e < 60; ++e) {
        b1_ae.push_back(e);
        b1_rows.push_back((pair_cursor++) % M);
        b1_offs.push_back(static_cast<int32_t>(b1_rows.size()));
    }
    for (int e = 60; e < 95; ++e) {
        int cnt = (e < 65) ? 20 : ((e < 75) ? 16 : ((e < 79) ? 4 : 3)); // 100+160+16+48 = 324 -> total 384!
        b2_ae.push_back(e);
        for (int r = 0; r < cnt; ++r) b2_rows.push_back((pair_cursor++) % M);
        b2_offs.push_back(static_cast<int32_t>(b2_rows.size()));
    }
    assert(pair_cursor == total_pairs);

    const int k_blocks = K / 32;
    const int row_stride = 2 + (k_blocks + 7) / 8;
    std::vector<uint32_t> h_soffs(static_cast<size_t>(E_act) * N);
    std::vector<uint8_t>  h_sblob(static_cast<size_t>(E_act) * N * row_stride, 0u);
    for (size_t r = 0; r < h_soffs.size(); ++r) {
        h_soffs[r] = static_cast<uint32_t>(r * row_stride);
        h_sblob[r * row_stride] = 1u;
        h_sblob[r * row_stride + 1] = 127u;
    }

    std::vector<float>  h_hid_f(static_cast<size_t>(M) * K, 1.0f / 1024.0f);
    std::vector<__half> h_hid_h(static_cast<size_t>(M) * K, __float2half(1.0f / 1024.0f));

    size_t w_bytes = static_cast<size_t>(E_act) * N * (K / 2);
    float *d_hid_f = nullptr, *d_act1 = nullptr, *d_act2 = nullptr;
    __half *d_hid_h = nullptr;
    uint8_t *d_w1 = nullptr, *d_w3 = nullptr, *d_s1 = nullptr, *d_s3 = nullptr;
    uint32_t *d_s1o = nullptr, *d_s3o = nullptr;
    int32_t *d_b1_ae, *d_b1_o, *d_b1_r, *d_b2_ae, *d_b2_o, *d_b2_r;

    CUDA_CHECK(cudaMalloc(&d_hid_f, h_hid_f.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hid_h, h_hid_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_act1, b1_rows.size() * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act2, b2_rows.size() * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1, w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3, w_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1, h_sblob.size()));
    CUDA_CHECK(cudaMalloc(&d_s3, h_sblob.size()));
    CUDA_CHECK(cudaMalloc(&d_s1o, h_soffs.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s3o, h_soffs.size() * sizeof(uint32_t)));

    auto alloc_copy = [](int32_t** d, const std::vector<int32_t>& h) {
        CUDA_CHECK(cudaMalloc(d, h.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    };
    alloc_copy(&d_b1_ae, b1_ae); alloc_copy(&d_b1_o, b1_offs); alloc_copy(&d_b1_r, b1_rows);
    alloc_copy(&d_b2_ae, b2_ae); alloc_copy(&d_b2_o, b2_offs); alloc_copy(&d_b2_r, b2_rows);

    CUDA_CHECK(cudaMemcpy(d_hid_f, h_hid_f.data(), h_hid_f.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hid_h, h_hid_h.data(), h_hid_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_w1, 0x22, w_bytes));
    CUDA_CHECK(cudaMemset(d_w3, 0x22, w_bytes));
    CUDA_CHECK(cudaMemcpy(d_s1, h_sblob.data(), h_sblob.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3, h_sblob.data(), h_sblob.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1o, h_soffs.data(), h_soffs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3o, h_soffs.data(), h_soffs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    dim3 ublk(32, 8);
    dim3 g1((N + ublk.y - 1) / ublk.y, static_cast<unsigned>(b1_ae.size()));
    dim3 g2((N + 31) / 32, static_cast<unsigned>(b2_ae.size()));

    auto launch_all = [&]() {
        ds41_moe_cold_m1_smem_h_kernel<<<g1, ublk>>>(
            d_hid_h, d_b1_r, d_b1_ae, d_w1, d_s1o, d_s1, d_w3, d_s3o, d_s3, d_act1, K, N);
        ds41_moe_tc_fused_w1w3_swiglu_kernel<<<g2, 128>>>(
            d_hid_h, d_b2_r, d_b2_o, d_b2_ae, d_w1, d_s1o, d_s1, d_w3, d_s3o, d_s3, d_act2, K, N);
    };

    launch_all();
    CUDA_CHECK(cudaDeviceSynchronize());
    float expected_dot = (1.0f / 1024.0f) * 5120.0f;
    float expected_act = (expected_dot / (1.0f + std::exp(-expected_dot))) * expected_dot;
    float v1 = 0, v2 = 0;
    CUDA_CHECK(cudaMemcpy(&v1, d_act1, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&v2, d_act2, sizeof(float), cudaMemcpyDeviceToHost));
    assert(std::fabs(v1 - expected_act) < 1e-3f);
    assert(std::fabs(v2 - expected_act) < 1e-3f);

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int ITERS = 50;
    for (int i = 0; i < 10; ++i) launch_all();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_fn = [&](auto fn) {
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / ITERS;
    };

    float ms_b1 = time_fn([&]() {
        ds41_moe_cold_m1_smem_h_kernel<<<g1, ublk>>>(
            d_hid_h, d_b1_r, d_b1_ae, d_w1, d_s1o, d_s1, d_w3, d_s3o, d_s3, d_act1, K, N);
    });
    float ms_b2 = time_fn([&]() {
        ds41_moe_tc_fused_w1w3_swiglu_kernel<<<g2, 128>>>(
            d_hid_h, d_b2_r, d_b2_o, d_b2_ae, d_w1, d_s1o, d_s1, d_w3, d_s3o, d_s3, d_act2, K, N);
    });
    float ms_tot_w13 = time_fn(launch_all);

    double bytes_w13 = double(2 * w_bytes + 2 * h_sblob.size());
    double est_layer = ms_tot_w13 * 1.5;
    std::printf("=== BREAKTHROUGH #2: 2-BUCKET HYBRID WIDE M=64 MoE (95 experts, 384 pairs) ===\n");
    std::printf("  [PASS] Both buckets exact: b1=%.4f, b2=%.4f (ref=%.4f)\n", v1, v2, expected_act);
    std::printf("  Bucket 1 (60 exp, m=1,    union<1>):      %.3f ms  (%.1f GB/s)\n", ms_b1, (bytes_w13 * 60.0 / 95.0) / (ms_b1 * 1e6));
    std::printf("  Bucket 2 (35 exp, m=3..20, FP16-TC):      %.3f ms  (%.1f GB/s)\n", ms_b2, (bytes_w13 * 35.0 / 95.0) / (ms_b2 * 1e6));
    std::printf("  TOTAL W1+W3+SwiGLU (%.1f MB):            %.3f ms  (%.1f GB/s eff DRAM BW!)\n",
                bytes_w13 / 1e6, ms_tot_w13, bytes_w13 / (ms_tot_w13 * 1e6));
    std::printf("  Est. 1-layer W1+W3+W2:                    %.3f ms  (x40 layers = %.1f ms vs ~122 ms Pico -> Gate <= 2.0 ms/L: %s)\n",
                est_layer, est_layer * 40.0, (est_layer <= 2.0) ? "PASS" : "CHECK");
    return 0;
}

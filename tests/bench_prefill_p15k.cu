// ============================================================================
// tests/bench_prefill_p15k.cu — Pass 15K Prefill Compute Breakthrough
//   Silicon X-Ray, Cold-L2 Microbenchmark & 0-ULP Bit-Exact Verifier (GB10 sm_121a)
//
// Build on spark-02:
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
//     --expt-relaxed-constexpr -Xptxas -v -Iinclude tests/bench_prefill_p15k.cu -ldl -o bench_prefill_p15k
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_prefill_compute_p15k.cuh"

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

// ============================================================================
// Cold-L2 Flush (64 MiB > 24 MiB GB10 L2)
// ============================================================================
__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 0x9E3779B9u, seed + 1u, seed + 2u);
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4 = (64ULL * 1024 * 1024) / 16;
    uint32_t iter = 0;
    L2Flusher() { CHECK_CUDA(cudaMalloc(&d_buf, n_u4 * 16)); }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t s) {
        l2_flush_kernel<<<192, 256, 0, s>>>(d_buf, n_u4, ++iter);
    }
};

template <typename Fn>
double bench_cold_ms(L2Flusher& fl, cudaStream_t s, Fn&& fn, int warmup = 2, int iters = 6) {
    for (int i = 0; i < warmup; ++i) {
        fl.flush(s);
        fn();
    }
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        fl.flush(s);
        CHECK_CUDA(cudaEventRecord(ev0, s));
        fn();
        CHECK_CUDA(cudaEventRecord(ev1, s));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return static_cast<double>(times[times.size() / 2]);
}

static size_t count_diffs_bytes(const uint8_t* d_a, const uint8_t* d_b, size_t n) {
    std::vector<uint8_t> ha(n), hb(n);
    CHECK_CUDA(cudaMemcpy(ha.data(), d_a, n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, n, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
    return diffs;
}

// ============================================================================
// Baseline Helpers & Included ds41_prefill_opt.cuh in Isolated Namespace
// ============================================================================
namespace base_opt {

using namespace ds41;
static constexpr int kKvPageTokens = 64;

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    return ds41::prefill_attn_opt::pa_load_dense_elem(data, dtype, idx);
}
__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    return ds41::prefill_attn_opt::pa_ue8m0_to_inv_float(s);
}
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    return ds41::prefill_attn_opt::pa_ue8m0_from_amax_fp8(amax);
}
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    return ds41::prefill_attn_opt::pa_float_to_fp8_e4m3(v);
}
__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    return ds41::prefill_attn_opt::pa_evict_first_pol();
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    return ds41::prefill_attn_opt::pa_evict_last_pol();
}
__device__ __forceinline__ void dev_cp_async_16b(void* s, const void* g) {
    ds41::prefill_attn_opt::pa_cp_async_16b_pol(s, g, ds41::prefill_attn_opt::pa_evict_last_pol());
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* s, const void* g, uint64_t pol) {
    ds41::prefill_attn_opt::pa_cp_async_16b_pol(s, g, pol);
}
__device__ __forceinline__ void dev_cp_async_commit() { ds41::prefill_attn_opt::pa_cp_async_commit(); }
__device__ __forceinline__ void dev_cp_async_wait0()  { ds41::prefill_attn_opt::pa_cp_async_wait0(); }
__device__ __forceinline__ void dev_st_u4_pol(uint4* p, uint4 v, uint64_t pol) {
    ds41::prefill_attn_opt::pa_st_u4_pol(p, v, pol);
}
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* p, float4 v, uint64_t pol) {
    ds41::prefill_attn_opt::pa_st_f4_cg_pol(p, v, pol);
}
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* p, uint8_t v, uint64_t) { *p = v; }
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
    ds41::prefill_attn_opt::pa_ldmatrix_x4(a, b, c, d, p);
}
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    ds41::prefill_attn_opt::pa_mma_m16n8k32_e4m3_e4m3_bid<0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* p, uint64_t) { return *p; }
__device__ __forceinline__ void dev_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    ds41::prefill_attn_opt::pa_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float) { return 127u; }
__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float v) { return v; }
__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) { return __uint_as_float(static_cast<uint32_t>(s) << 23); }
__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) { return float(*reinterpret_cast<const __nv_fp8_e4m3*>(&b)); }

#include "ds41_prefill_opt.cuh"

// Exact Pass 14D wo_a2a pack/unpack/reduce4 kernels from src/ds41_tp4_runtime.cu
static constexpr int kSpWoA2aRowBytes = 2112;
static constexpr int kSpWoA2aRowU4    = 132;

__global__ void rt_sp_wo_a2a_pack_kernel(
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_sc,
    uint8_t* __restrict__ a2a_tx,
    int M, int M_sp_stride
) {
    const int M_pad = M_sp_stride * 4;
    const size_t tot_u4 = static_cast<size_t>(M_pad) * kSpWoA2aRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(mid_fp8);
    const uint4* sc_4  = reinterpret_cast<const uint4*>(mid_sc);
    uint4* dst_4       = reinterpret_cast<uint4*>(a2a_tx);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t row = idx / kSpWoA2aRowU4;
        const size_t col = idx - row * kSpWoA2aRowU4;
        uint4 v;
        if (static_cast<int>(row) < M) {
            v = (col < 128u) ? fp8_4[row * 128u + col] : sc_4[row * 4u + (col - 128u)];
        } else {
            v = (col < 128u) ? make_uint4(0u, 0u, 0u, 0u)
                             : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        dst_4[idx] = v;
    }
}

__global__ void rt_sp_wo_a2a_unpack_kernel(
    const uint8_t* __restrict__ a2a_rx,
    uint8_t* __restrict__ unp_fp8,
    uint8_t* __restrict__ unp_sc,
    int M_sp, int M_sp_stride
) {
    const size_t m_sp_sz = static_cast<size_t>(M_sp);
    const size_t q_u4    = static_cast<size_t>(M_sp_stride) * kSpWoA2aRowU4;
    const size_t tot_u4  = 4u * m_sp_sz * kSpWoA2aRowU4;
    const size_t tid     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride  = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4   = reinterpret_cast<const uint4*>(a2a_rx);
    uint4* fp8_4         = reinterpret_cast<uint4*>(unp_fp8);
    uint4* sc_4          = reinterpret_cast<uint4*>(unp_sc);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t row_all = idx / kSpWoA2aRowU4;
        const size_t col     = idx - row_all * kSpWoA2aRowU4;
        const size_t k       = row_all / m_sp_sz;
        const size_t m       = row_all - k * m_sp_sz;
        const uint4 v        = src_4[k * q_u4 + m * kSpWoA2aRowU4 + col];
        if (col < 128u) {
            fp8_4[(k * m_sp_sz + m) * 128u + col] = v;
        } else {
            sc_4[(k * m_sp_sz + m) * 4u + (col - 128u)] = v;
        }
    }
}

__global__ void rt_sp_wo_a2a_reduce4_to_bf16_kernel(
    const float* __restrict__ y_4q,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t elems_per_q
) {
    const size_t n4 = elems_per_q >> 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4* y0 = reinterpret_cast<const float4*>(y_4q + 0u * elems_per_q);
    const float4* y1 = reinterpret_cast<const float4*>(y_4q + 1u * elems_per_q);
    const float4* y2 = reinterpret_cast<const float4*>(y_4q + 2u * elems_per_q);
    const float4* y3 = reinterpret_cast<const float4*>(y_4q + 3u * elems_per_q);
    uint2* dst = reinterpret_cast<uint2*>(out_bf16);
    for (size_t i = tid; i < n4; i += stride) {
        const float4 a = y0[i];
        const float4 b = y1[i];
        const float4 c = y2[i];
        const float4 d = y3[i];
        const float s0 = __fadd_rn(__fadd_rn(a.x, b.x), __fadd_rn(c.x, d.x));
        const float s1 = __fadd_rn(__fadd_rn(a.y, b.y), __fadd_rn(c.y, d.y));
        const float s2 = __fadd_rn(__fadd_rn(a.z, b.z), __fadd_rn(c.z, d.z));
        const float s3 = __fadd_rn(__fadd_rn(a.w, b.w), __fadd_rn(c.w, d.w));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&b01);
        pk.y = *reinterpret_cast<const uint32_t*>(&b23);
        dst[i] = pk;
    }
}

static constexpr int kSpQkvAgRowBytes = 2352;
static constexpr int kSpQkvAgRowU4    = 147;

__global__ void rt_kv_win_norm_rope_fp8qdq_kernel(
    __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w, uint32_t w_dtype,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    int M, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ double sm_sq[8];
    double sq = 0.0;
    if (tid < 64) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + tid);
        reinterpret_cast<uint4*>(sm_x)[tid] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        sq = static_cast<double>(lsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const double tot = sm_sq[0] + sm_sq[1];
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(tot / static_cast<double>(kHeadDim) + static_cast<double>(eps)));
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = k * 256 + tid;
        const float nw = dev_load_dense_elem(w, w_dtype, d);
        sm_x[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
    }
    __syncthreads();
    if (tid < 32) {
        const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const int d0 = (kHeadDim - 64) + 2 * tid;
        const float x0 = __bfloat162float(sm_x[d0]);
        const float x1 = __bfloat162float(sm_x[d0 + 1]);
        sm_x[d0]     = __float2bfloat16(x0 * cs - x1 * sn);
        sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kb = it * 8 + wid;
        const int col = kb * 32 + lane;
        const float v = __bfloat162float(sm_x[col]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float sc = dev_ue8m0_to_float(s);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        sm_x[col] = __float2bfloat16(dev_fp8_e4m3_to_float(q) * sc);
    }
    __syncthreads();
    if (tid < 64) {
        reinterpret_cast<uint4*>(xm)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    }
}

__global__ void rt_sp_pack_qkv_ag_kernel(
    const uint8_t* __restrict__ qr_fp8_sp,
    const uint8_t* __restrict__ qr_sc_sp,
    const __nv_bfloat16* __restrict__ kv_sp,
    uint8_t* __restrict__ packed_q,
    int M_sp
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp) * kSpQkvAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(qr_fp8_sp);
    const uint4* kv_4  = reinterpret_cast<const uint4*>(kv_sp);
    uint4* dst_4       = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / kSpQkvAgRowU4;
        const size_t col = idx - m * kSpQkvAgRowU4;
        if (col < 80u) {
            dst_4[idx] = fp8_4[m * 80u + col];
        } else if (col < 83u) {
            const uint8_t* srow = qr_sc_sp + m * 40u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (col == 80u) {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 0u);
                const uint2 b = *reinterpret_cast<const uint2*>(srow + 8u);
                v = make_uint4(a.x, a.y, b.x, b.y);
            } else if (col == 81u) {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 16u);
                const uint2 b = *reinterpret_cast<const uint2*>(srow + 24u);
                v = make_uint4(a.x, a.y, b.x, b.y);
            } else {
                const uint2 a = *reinterpret_cast<const uint2*>(srow + 32u);
                v.x = a.x; v.y = a.y;
            }
            dst_4[idx] = v;
        } else {
            dst_4[idx] = kv_4[m * 64u + (col - 83u)];
        }
    }
}

__global__ void rt_sp_unpack_qkv_ag_kernel(
    const uint8_t* __restrict__ packed_all,
    uint8_t* __restrict__ qr_fp8_full,
    uint8_t* __restrict__ qr_sc_full,
    __nv_bfloat16* __restrict__ kv_full,
    int M, int M_sp_stride, int self_rank
) {
    const size_t tot_u4 = static_cast<size_t>(M) * kSpQkvAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4       = reinterpret_cast<uint4*>(qr_fp8_full);
    uint4* kv_4        = reinterpret_cast<uint4*>(kv_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / kSpQkvAgRowU4;
        const int owner  = static_cast<int>(m) / M_sp_stride;
        if (owner == self_rank) continue;
        const size_t col = idx - m * kSpQkvAgRowU4;
        const uint4 v    = src_4[idx];
        if (col < 80u) {
            fp8_4[m * 80u + col] = v;
        } else if (col < 83u) {
            uint8_t* srow = qr_sc_full + m * 40u;
            if (col == 80u) {
                *reinterpret_cast<uint2*>(srow + 0u) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(srow + 8u) = make_uint2(v.z, v.w);
            } else if (col == 81u) {
                *reinterpret_cast<uint2*>(srow + 16u) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(srow + 24u) = make_uint2(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(srow + 32u) = make_uint2(v.x, v.y);
            }
        } else {
            kv_4[m * 64u + (col - 83u)] = v;
        }
    }
}

} // namespace base_opt

// ============================================================================
// Random Data Fill Helpers
// ============================================================================
static void fill_rand_fp8(uint8_t* d_ptr, size_t n, uint32_t seed) {
    std::vector<uint8_t> h(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = static_cast<uint8_t>(rng() & 0x7Fu);
        if ((v & 0x7Fu) >= 0x7Eu) v = 0x38u; // avoid NaN
        if (rng() & 1u) v |= 0x80u;
        h[i] = v;
    }
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n, cudaMemcpyHostToDevice));
}

static void fill_rand_ue8m0(uint8_t* d_ptr, size_t n, uint32_t seed, uint8_t lo = 123, uint8_t hi = 128) {
    std::vector<uint8_t> h(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<uint8_t>(lo + (rng() % (hi - lo + 1)));
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n, cudaMemcpyHostToDevice));
}

static void fill_rand_bf16(__nv_bfloat16* d_ptr, size_t n, uint32_t seed) {
    std::vector<__nv_bfloat16> h(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(dist(rng));
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}

// ============================================================================
// 1. X-Ray: `wo` (wo_a + pack + unpack + 4x wo_b + reduce4) & `qkv` (wq_a+wkv, wq_b+rope)
// ============================================================================
static void xray_wo_and_qkv(L2Flusher& fl, cudaStream_t stream) {
    std::printf("\n====================================================================\n");
    std::printf("1. X-RAY: wo (SP A2A path) & qkv @ M = 4096, 8192, 16384\n");
    std::printf("====================================================================\n");

    constexpr int max_M = 16384;
    constexpr int max_M_sp = max_M / 4;
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr int H_local = ds41::kHeadsPerRank; // 16
    constexpr int D = ds41::kHeadDim; // 512
    constexpr int O_flat = H_local * D; // 8192

    uint8_t *d_o_fp8, *d_o_sc, *d_woa_w, *d_woa_s, *d_mid_fp8, *d_mid_sc;
    uint8_t *d_a2a_tx, *d_a2a_rx, *d_unp_fp8, *d_unp_sc;
    uint8_t *d_wob_w, *d_wob_s;
    float *d_attn_out;
    __nv_bfloat16 *d_sub_out_bf16;

    CHECK_CUDA(cudaMalloc(&d_o_fp8, static_cast<size_t>(max_M) * O_flat));
    CHECK_CUDA(cudaMalloc(&d_o_sc,  static_cast<size_t>(max_M) * (O_flat / 32)));
    CHECK_CUDA(cudaMalloc(&d_woa_w, static_cast<size_t>(2048) * 4096));
    CHECK_CUDA(cudaMalloc(&d_woa_s, static_cast<size_t>(2048 / 32) * (4096 / 32)));
    CHECK_CUDA(cudaMalloc(&d_mid_fp8, static_cast<size_t>(max_M) * 2048));
    CHECK_CUDA(cudaMalloc(&d_mid_sc,  static_cast<size_t>(max_M) * 64));
    CHECK_CUDA(cudaMalloc(&d_a2a_tx,  static_cast<size_t>(max_M) * 2112));
    CHECK_CUDA(cudaMalloc(&d_a2a_rx,  static_cast<size_t>(max_M) * 2112));
    CHECK_CUDA(cudaMalloc(&d_unp_fp8, static_cast<size_t>(max_M) * 2048));
    CHECK_CUDA(cudaMalloc(&d_unp_sc,  static_cast<size_t>(max_M) * 64));
    CHECK_CUDA(cudaMalloc(&d_wob_w,   static_cast<size_t>(H) * 8192));
    CHECK_CUDA(cudaMalloc(&d_wob_s,   static_cast<size_t>(H / 32) * (8192 / 32)));
    CHECK_CUDA(cudaMalloc(&d_attn_out, static_cast<size_t>(4) * max_M_sp * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sub_out_bf16, static_cast<size_t>(max_M_sp) * H * sizeof(__nv_bfloat16)));

    fill_rand_fp8(d_o_fp8, static_cast<size_t>(max_M) * O_flat, 101);
    fill_rand_ue8m0(d_o_sc, static_cast<size_t>(max_M) * (O_flat / 32), 102);
    fill_rand_fp8(d_woa_w, static_cast<size_t>(2048) * 4096, 103);
    fill_rand_ue8m0(d_woa_s, static_cast<size_t>(2048 / 32) * (4096 / 32), 104);
    fill_rand_fp8(d_wob_w, static_cast<size_t>(H) * 8192, 105);
    fill_rand_ue8m0(d_wob_s, static_cast<size_t>(H / 32) * (8192 / 32), 106);

    // Also test wq_b + rope vs cuBLASLt + rope
    uint8_t *d_qr_fp8, *d_qr_sc, *d_wqb_w, *d_wqb_s;
    __nv_bfloat16 *d_q_local;
    int32_t *d_pos;
    float *d_freqs;
    CHECK_CUDA(cudaMalloc(&d_qr_fp8, static_cast<size_t>(max_M) * 1280));
    CHECK_CUDA(cudaMalloc(&d_qr_sc,  static_cast<size_t>(max_M) * 40));
    CHECK_CUDA(cudaMalloc(&d_wqb_w,  static_cast<size_t>(8192) * 1280));
    CHECK_CUDA(cudaMalloc(&d_wqb_s,  static_cast<size_t>(8192 / 32) * 40));
    CHECK_CUDA(cudaMalloc(&d_q_local, static_cast<size_t>(max_M) * 8192 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pos,    static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs,  32 * sizeof(float)));
    fill_rand_fp8(d_qr_fp8, static_cast<size_t>(max_M) * 1280, 201);
    fill_rand_ue8m0(d_qr_sc, static_cast<size_t>(max_M) * 40, 202);
    fill_rand_fp8(d_wqb_w, static_cast<size_t>(8192) * 1280, 203);
    fill_rand_ue8m0(d_wqb_s, static_cast<size_t>(8192 / 32) * 40, 204);
    {
        std::vector<int32_t> hp(max_M);
        for (int i = 0; i < max_M; ++i) hp[i] = i;
        CHECK_CUDA(cudaMemcpy(d_pos, hp.data(), max_M * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> hf(32);
        for (int i = 0; i < 32; ++i) hf[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 64.0f);
        CHECK_CUDA(cudaMemcpy(d_freqs, hf.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Also test contiguous K=8192 wo_b on cuBLASLt (to see upper-bound TFLOPs!)
    uint8_t *d_unp_8k_fp8, *d_unp_8k_sc;
    CHECK_CUDA(cudaMalloc(&d_unp_8k_fp8, static_cast<size_t>(max_M_sp) * 8192));
    CHECK_CUDA(cudaMalloc(&d_unp_8k_sc,  static_cast<size_t>(max_M_sp) * 256));
    fill_rand_fp8(d_unp_8k_fp8, static_cast<size_t>(max_M_sp) * 8192, 301);
    fill_rand_ue8m0(d_unp_8k_sc, static_cast<size_t>(max_M_sp) * 256, 302);

    const ds41::prefill_sb::RowSplitConfig sb_cfg = ds41::prefill_sb::RowSplitConfig::from_env();

    for (int M : {4096, 8192, 16384}) {
        const int M_sp = M / 4;
        const size_t y_q = static_cast<size_t>(M_sp) * H;
        const double woa_gflops = 2.0 * M * 2.0 * 1024.0 * 4096.0 * 1e-9;
        const double wob_gflops = 2.0 * M_sp * H * 8192.0 * 1e-9;
        const double wqb_gflops = 2.0 * M * 8192.0 * 1280.0 * 1e-9;

        // wo_a (Pass 13D 128x128_k64_s3)
        double t_woa = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_mid_fp8, d_mid_sc,
                M, 1024, 4096, 2, 8192, 4096, 2048, 1024, 0, 1024, stream);
        });
        // pack
        double t_pack = bench_cold_ms(fl, stream, [&]() {
            const unsigned int pb = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * 132u + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_pack_kernel<<<pb, 256, 0, stream>>>(d_mid_fp8, d_mid_sc, d_a2a_tx, M, M_sp);
        });
        // copy tx->rx once
        CHECK_CUDA(cudaMemcpyAsync(d_a2a_rx, d_a2a_tx, static_cast<size_t>(M) * 2112, cudaMemcpyDeviceToDevice, stream));
        // unpack
        double t_unpack = bench_cold_ms(fl, stream, [&]() {
            const unsigned int ub = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * 132u + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_unpack_kernel<<<ub, 256, 0, stream>>>(d_a2a_rx, d_unp_fp8, d_unp_sc, M_sp, M_sp);
        });
        // 4x baseline wo_b (rt_prefill_linear_mxfp8_64x128_k128_kernel<false,false> - what runtime ACTUALLY hits!)
        double t_wob_base = bench_cold_ms(fl, stream, [&]() {
            dim3 grid((H + 127) / 128, (M_sp + 63) / 64, 1);
            for (int k = 0; k < 4; ++k) {
                base_opt::rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<grid, 256, 0, stream>>>(
                    d_unp_fp8 + static_cast<size_t>(k) * M_sp * 2048u,
                    d_unp_sc  + static_cast<size_t>(k) * M_sp * 64u,
                    d_wob_w, d_wob_s, d_attn_out + static_cast<size_t>(k) * y_q,
                    M_sp, H, 2048, 0, k * 2048, 8192,
                    2048, 0, H, 0, 0, nullptr, nullptr, false);
            }
        });
        // 4x Pass 13D 128x128_k64_s3 wo_b (for comparison)
        double t_wob_128 = bench_cold_ms(fl, stream, [&]() {
            for (int k = 0; k < 4; ++k) {
                ds41::prefill_attn_opt::launch_prefill_mxfp8_128x128(
                    d_unp_fp8 + static_cast<size_t>(k) * M_sp * 2048u,
                    d_unp_sc  + static_cast<size_t>(k) * M_sp * 64u,
                    d_wob_w, d_wob_s, d_attn_out + static_cast<size_t>(k) * y_q, false,
                    M_sp, H, 2048, 0, k * 2048, 8192, 2048, H, false, stream);
            }
        });
        // reduce4
        double t_red4 = bench_cold_ms(fl, stream, [&]() {
            const unsigned int rb = static_cast<unsigned int>(std::min<size_t>(96u, ((y_q >> 2) + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_reduce4_to_bf16_kernel<<<rb, 256, 0, stream>>>(d_attn_out, d_sub_out_bf16, y_q);
        });
        // cuBLASLt single K=8192 BF16-out (theoretical ceiling for wo_b!)
        double t_wob_lt_bf16 = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                d_unp_8k_fp8, d_unp_8k_sc, d_wob_w, d_wob_s, d_sub_out_bf16, true,
                M_sp, H, 8192, 0, stream, sb_cfg);
        });

        // Pass 15K: Fused wo_a + direct a2a_tx pack!
        uint8_t* d_a2a_tx_p15k = nullptr;
        __nv_bfloat16* d_out_p15k = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a2a_tx_p15k, static_cast<size_t>(M) * 2112));
        CHECK_CUDA(cudaMalloc(&d_out_p15k, static_cast<size_t>(M_sp) * H * sizeof(__nv_bfloat16)));

        // Parity check: wo_a_sp_a2a vs wo_a + pack
        ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
            d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_mid_fp8, d_mid_sc,
            M, 1024, 4096, 2, 8192, 4096, 2048, 1024, 0, 1024, stream);
        {
            const unsigned int pb = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * 132u + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_pack_kernel<<<pb, 256, 0, stream>>>(d_mid_fp8, d_mid_sc, d_a2a_tx, M, M_sp);
        }
        ds41::prefill_p15k::launch_p15k_wo_a_quant_sp_a2a(
            d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_a2a_tx_p15k,
            M, M_sp, 1024, 4096, 2, 8192, 4096, 0, 1024, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        size_t woa_diffs = 0;
        {
            std::vector<uint8_t> h_ref(static_cast<size_t>(M) * 2112), h_new(static_cast<size_t>(M) * 2112);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_a2a_tx, h_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_new.data(), d_a2a_tx_p15k, h_new.size(), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] != h_new[i]) ++woa_diffs;
        }

        // Parity check: wo_b_sp_a2a (64x128_reg & 64x128_k128) vs unpack + 4x wo_b + reduce4
        CHECK_CUDA(cudaMemcpyAsync(d_a2a_rx, d_a2a_tx, static_cast<size_t>(M) * 2112, cudaMemcpyDeviceToDevice, stream));
        {
            const unsigned int ub = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * 132u + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_unpack_kernel<<<ub, 256, 0, stream>>>(d_a2a_rx, d_unp_fp8, d_unp_sc, M_sp, M_sp);
            dim3 grid((H + 127) / 128, (M_sp + 63) / 64, 1);
            for (int k = 0; k < 4; ++k) {
                base_opt::rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<grid, 256, 0, stream>>>(
                    d_unp_fp8 + static_cast<size_t>(k) * M_sp * 2048u,
                    d_unp_sc  + static_cast<size_t>(k) * M_sp * 64u,
                    d_wob_w, d_wob_s, d_attn_out + static_cast<size_t>(k) * y_q,
                    M_sp, H, 2048, 0, k * 2048, 8192,
                    2048, 0, H, 0, 0, nullptr, nullptr, false);
            }
            const unsigned int rb = static_cast<unsigned int>(std::min<size_t>(96u, ((y_q >> 2) + 255u) / 256u));
            base_opt::rt_sp_wo_a2a_reduce4_to_bf16_kernel<<<rb, 256, 0, stream>>>(d_attn_out, d_sub_out_bf16, y_q);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h_wob_ref(y_q), h_wob_new(y_q);
        CHECK_CUDA(cudaMemcpy(h_wob_ref.data(), d_sub_out_bf16, y_q * 2, cudaMemcpyDeviceToHost));

        ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_reg(
            d_a2a_rx, d_wob_w, d_wob_s, d_out_p15k, M_sp, M_sp, H, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_wob_new.data(), d_out_p15k, y_q * 2, cudaMemcpyDeviceToHost));
        size_t wob64_diffs = 0;
        for (size_t i = 0; i < y_q; ++i) if (h_wob_ref[i] != h_wob_new[i]) ++wob64_diffs;

        ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_k128(
            d_a2a_rx, d_wob_w, d_wob_s, d_out_p15k, M_sp, M_sp, H, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_wob_new.data(), d_out_p15k, y_q * 2, cudaMemcpyDeviceToHost));
        size_t wob128x64_diffs = 0;
        for (size_t i = 0; i < y_q; ++i) if (h_wob_ref[i] != h_wob_new[i]) ++wob128x64_diffs;

        if (woa_diffs != 0 || wob64_diffs != 0 || wob128x64_diffs != 0) {
            std::fprintf(stderr, "FATAL 0-ULP FAIL in wo @ M=%d: woa=%zu wob64=%zu wobk128=%zu\n",
                         M, woa_diffs, wob64_diffs, wob128x64_diffs);
            std::exit(1);
        }

        double t_woa_p15k = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_p15k::launch_p15k_wo_a_quant_sp_a2a(
                d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_a2a_tx_p15k,
                M, M_sp, 1024, 4096, 2, 8192, 4096, 0, 1024, stream);
        });
        double t_wob_p15k_128x64 = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_k128(
                d_a2a_rx, d_wob_w, d_wob_s, d_out_p15k, M_sp, M_sp, H, stream);
        });
        double t_wob_p15k_64 = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_p15k::launch_p15k_wo_b_sp_a2a_64x128_reg(
                d_a2a_rx, d_wob_w, d_wob_s, d_out_p15k, M_sp, M_sp, H, stream);
        });
        cudaFree(d_a2a_tx_p15k);
        cudaFree(d_out_p15k);

        // wq_b + rope fused (Pass 13D) vs cuBLASLt + separate rope
        double t_wqb_p13d = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(
                d_qr_fp8, d_qr_sc, d_wqb_w, d_wqb_s, d_q_local, d_pos, d_freqs,
                M, 8192, 1280, 0, stream);
        });
        double t_wqb_lt = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                d_qr_fp8, d_qr_sc, d_wqb_w, d_wqb_s, d_q_local, true,
                M, 8192, 1280, 0, stream, sb_cfg);
            base_opt::rt_prefill_rope_tail64_bf16_kernel<<<(M + 7) / 8, dim3(32, 8), 0, stream>>>(
                d_q_local, d_pos, d_freqs, M, 16, 512, false);
        });

        const double tot_wo_base = t_woa + t_pack + t_unpack + t_wob_base + t_red4;
        std::printf("M=%5d (M_sp=%4d):\n", M, M_sp);
        std::printf("  wo_a (128x128_s3) : %6.3f ms (%5.1f TF)\n", t_woa, woa_gflops / t_woa);
        std::printf("  pack              : %6.3f ms\n", t_pack);
        std::printf("  unpack            : %6.3f ms\n", t_unpack);
        std::printf("  4x wo_b (64x128!) : %6.3f ms (%5.1f TF)  [CURRENT RUNTIME PATH!]\n", t_wob_base, wob_gflops / t_wob_base);
        std::printf("  reduce4_to_bf16   : %6.3f ms\n", t_red4);
        std::printf("  => TOTAL wo (base): %6.3f ms/L (%6.1f ms/20L)\n", tot_wo_base, tot_wo_base * 20.0);
        std::printf("  P15K wo_a+pack    : %6.3f ms (%5.1f TF)  [diffs=%zu vs wo_a+pack=%.3f ms]\n",
                    t_woa_p15k, woa_gflops / t_woa_p15k, woa_diffs, t_woa + t_pack);
        std::printf("  P15K wo_b 64x128k1: %6.3f ms (%5.1f TF)  [diffs=%zu vs unp+4x+red=%.3f ms]\n",
                    t_wob_p15k_128x64, wob_gflops / t_wob_p15k_128x64, wob128x64_diffs, t_unpack + t_wob_base + t_red4);
        std::printf("  P15K wo_b 64x128r : %6.3f ms (%5.1f TF)  [diffs=%zu vs unp+4x+red=%.3f ms]\n",
                    t_wob_p15k_64, wob_gflops / t_wob_p15k_64, wob64_diffs, t_unpack + t_wob_base + t_red4);
        const double best_wo = t_woa_p15k + std::min(t_wob_p15k_128x64, t_wob_p15k_64);
        std::printf("  => TOTAL wo (P15K): %6.3f ms/L (%6.1f ms/20L) [SAVED %.3f ms/L = %.1f ms/20L, %.2fx!]\n",
                    best_wo, best_wo * 20.0, tot_wo_base - best_wo, (tot_wo_base - best_wo) * 20.0, tot_wo_base / best_wo);
        std::printf("  cuBLASLt K=8192   : %6.3f ms (%5.1f TF)  [BF16-out ceiling]\n", t_wob_lt_bf16, wob_gflops / t_wob_lt_bf16);
        std::printf("  wq_b+rope (P13D)  : %6.3f ms (%5.1f TF)\n", t_wqb_p13d, wqb_gflops / t_wqb_p13d);
        std::printf("  wq_b(LT)+rope     : %6.3f ms (%5.1f TF)  [delta = %+.3f ms/L, %+.1f ms/20L]\n",
                    t_wqb_lt, wqb_gflops / t_wqb_lt, t_wqb_lt - t_wqb_p13d, (t_wqb_lt - t_wqb_p13d) * 20.0);
    }

    cudaFree(d_o_fp8); cudaFree(d_o_sc); cudaFree(d_woa_w); cudaFree(d_woa_s);
    cudaFree(d_mid_fp8); cudaFree(d_mid_sc); cudaFree(d_a2a_tx); cudaFree(d_a2a_rx);
    cudaFree(d_unp_fp8); cudaFree(d_unp_sc); cudaFree(d_wob_w); cudaFree(d_wob_s);
    cudaFree(d_attn_out); cudaFree(d_sub_out_bf16);
    cudaFree(d_qr_fp8); cudaFree(d_qr_sc); cudaFree(d_wqb_w); cudaFree(d_wqb_s);
    cudaFree(d_q_local); cudaFree(d_pos); cudaFree(d_freqs);
    cudaFree(d_unp_8k_fp8); cudaFree(d_unp_8k_sc);
}

// ============================================================================
// 2. X-Ray: FlashAttention (`rt_prefill_csa2_flash_attn_opt_kernel`)
// ============================================================================
static void xray_flash(L2Flusher& fl, cudaStream_t stream) {
    std::printf("\n====================================================================\n");
    std::printf("2. X-RAY: FlashAttention (SWA-128 + CSA2 Top-512) @ M = 4096, 8192, 16384\n");
    std::printf("====================================================================\n");

    constexpr int max_M = 16384;
    constexpr int H_local = 16;
    constexpr int D = 512;
    constexpr int num_pages = 256; // 16384 compressed rows (256 * 64)

    __nv_bfloat16 *d_Q, *d_kv_win, *d_win_ring, *d_sink;
    uint8_t *d_comp_fp4, *d_O_fp8, *d_O_sc;
    int32_t *d_prev, *d_pt, *d_topk, *d_topk_n, *d_topk_n_zero, *d_slots, *d_pos, *d_pos_zero;
    float *d_freqs;

    CHECK_CUDA(cudaMalloc(&d_Q,        static_cast<size_t>(max_M) * H_local * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_win,   static_cast<size_t>(max_M) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_win_ring, static_cast<size_t>(128) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sink,     64 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_comp_fp4, static_cast<size_t>(num_pages) * 64 * 288));
    CHECK_CUDA(cudaMalloc(&d_O_fp8,    static_cast<size_t>(max_M) * H_local * D));
    CHECK_CUDA(cudaMalloc(&d_O_sc,     static_cast<size_t>(max_M) * H_local * 16));
    CHECK_CUDA(cudaMalloc(&d_prev,     static_cast<size_t>(max_M) * 128 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt,       4 * num_pages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk,     static_cast<size_t>(max_M) * 512 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_n,   static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_n_zero, static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots,    static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos,      static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_zero, static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs,    32 * sizeof(float)));

    fill_rand_bf16(d_Q, static_cast<size_t>(max_M) * H_local * D, 401);
    fill_rand_bf16(d_kv_win, static_cast<size_t>(max_M) * D, 402);
    fill_rand_bf16(d_win_ring, 128 * D, 403);
    fill_rand_bf16(d_sink, 64, 404);
    fill_rand_fp8(d_comp_fp4, static_cast<size_t>(num_pages) * 64 * 288, 405);
    CHECK_CUDA(cudaMemset(d_slots, 0, max_M * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_topk_n_zero, 0, max_M * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_pos_zero, 0, max_M * sizeof(int32_t)));

    {
        std::vector<int32_t> h_pt(4 * num_pages);
        for (int i = 0; i < num_pages; ++i) h_pt[i] = i;
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<int32_t> h_pos(max_M), h_tkn(max_M);
        std::vector<int32_t> h_prev(static_cast<size_t>(max_M) * 128, -1);
        std::vector<int32_t> h_topk(static_cast<size_t>(max_M) * 512, 0);
        std::mt19937 rng(777);
        for (int m = 0; m < max_M; ++m) {
            h_pos[m] = m + 1024; // simulate full SWA-128 + full Top-512 (ratio=2 -> c_len >= 512)
            int c_len = (h_pos[m] + 1) / 2;
            h_tkn[m] = std::min(512, c_len);
            int ws = std::max(0, m - 127);
            for (int j = 0; j < 128; ++j) {
                int src = m - 127 + j;
                h_prev[static_cast<size_t>(m) * 128 + j] = (src >= 0) ? src : -1;
            }
            for (int j = 0; j < 512; ++j) {
                h_topk[static_cast<size_t>(m) * 512 + j] = (j * 13 + (m & 63)) % std::max(512, c_len);
            }
            (void)ws;
        }
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), max_M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_n, h_tkn.data(), max_M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), h_prev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<float> hf(32);
        for (int i = 0; i < 32; ++i) hf[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 64.0f);
        CHECK_CUDA(cudaMemcpy(d_freqs, hf.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    }

    uint8_t *d_O_fp8_p15k = nullptr, *d_O_sc_p15k = nullptr;
    CHECK_CUDA(cudaMalloc(&d_O_fp8_p15k, static_cast<size_t>(max_M) * H_local * D));
    CHECK_CUDA(cudaMalloc(&d_O_sc_p15k,  static_cast<size_t>(max_M) * H_local * 16));

    const float scale = 1.0f / std::sqrt(512.0f);
    for (int M : {4096, 8192, 16384}) {
        double gflops_full = static_cast<double>(M) * 16.0 * 640.0 * 512.0 * 4.0 * 1e-9;

        // Reference run
        ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
            d_Q, d_kv_win, d_win_ring, d_prev, d_comp_fp4, d_pt, d_topk, d_topk_n,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_BF16, d_freqs,
            nullptr, d_O_fp8, d_O_sc, scale, M, H_local, 0, 2, 1, 0, 2, num_pages, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<uint8_t> h_o_ref(static_cast<size_t>(M) * H_local * D);
        std::vector<uint8_t> h_s_ref(static_cast<size_t>(M) * H_local * 16);
        std::vector<uint8_t> h_o_new(h_o_ref.size()), h_s_new(h_s_ref.size());
        CHECK_CUDA(cudaMemcpy(h_o_ref.data(), d_O_fp8, h_o_ref.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_ref.data(), d_O_sc,  h_s_ref.size(), cudaMemcpyDeviceToHost));

        // Verify P15K-HalfQ-2CTA (V4_5: 128T 2 CTAs/SM, halfQ-in-regs + unaliased smRed + vec_e4m3x2, 0-ULP!)
        CHECK_CUDA(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
            d_Q, d_kv_win, d_win_ring, d_prev, d_comp_fp4, d_pt, d_topk, d_topk_n,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_BF16, d_freqs,
            nullptr, d_O_fp8_p15k, d_O_sc_p15k, scale, M, H_local, 0, 2, 1, 0, 2, num_pages, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_o_new.data(), d_O_fp8_p15k, h_o_new.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_new.data(), d_O_sc_p15k,  h_s_new.size(), cudaMemcpyDeviceToHost));
        size_t v45_odiff = 0, v45_sdiff = 0;
        for (size_t i = 0; i < h_o_ref.size(); ++i) if (h_o_ref[i] != h_o_new[i]) ++v45_odiff;
        for (size_t i = 0; i < h_s_ref.size(); ++i) if (h_s_ref[i] != h_s_new[i]) ++v45_sdiff;
        if (v45_odiff != 0 || v45_sdiff != 0) {
            std::fprintf(stderr, "FATAL 0-ULP FAIL in flash @ M=%d: o=%zu s=%zu\n", M, v45_odiff, v45_sdiff);
            std::exit(1);
        }

        double t_full = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
                d_Q, d_kv_win, d_win_ring, d_prev, d_comp_fp4, d_pt, d_topk, d_topk_n,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_BF16, d_freqs,
                nullptr, d_O_fp8, d_O_sc, scale, M, H_local, 0, 2, 1, 0, 2, num_pages, stream);
        });
        double t_v45 = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
                d_Q, d_kv_win, d_win_ring, d_prev, d_comp_fp4, d_pt, d_topk, d_topk_n,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_BF16, d_freqs,
                nullptr, d_O_fp8_p15k, d_O_sc_p15k, scale, M, H_local, 0, 2, 1, 0, 2, num_pages, stream);
        });
        std::printf("M=%5d:\n", M);
        std::printf("  BASE P13D Flash     : %6.3f ms (%5.1f TF, %6.1f ms/20L)\n", t_full, gflops_full / t_full, t_full * 20.0);
        std::printf("  P15K HalfQ-2CTA V4_5: %6.3f ms (%5.1f TF, %6.1f ms/20L) [%.2fx, SAVED %.1f ms/20L, diffs=%zu/%zu]\n",
                    t_v45, gflops_full / t_v45, t_v45 * 20.0, t_full / t_v45, (t_full - t_v45) * 20.0,
                    v45_odiff, v45_sdiff);
    }

    cudaFree(d_O_fp8_p15k); cudaFree(d_O_sc_p15k);

    cudaFree(d_Q); cudaFree(d_kv_win); cudaFree(d_win_ring); cudaFree(d_sink);
    cudaFree(d_comp_fp4); cudaFree(d_O_fp8); cudaFree(d_O_sc);
    cudaFree(d_prev); cudaFree(d_pt); cudaFree(d_topk); cudaFree(d_topk_n);
    cudaFree(d_topk_n_zero); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_pos_zero);
    cudaFree(d_freqs);
}

// ============================================================================
// 3. X-Ray: MoE `w1w3` (`rt_prefill_moe_w1w3_a4_opt_kernel<128/64>`)
// ============================================================================
static void xray_w1w3(L2Flusher& fl, cudaStream_t stream) {
    std::printf("\n====================================================================\n");
    std::printf("3. X-RAY: MoE w1w3 (E=384, topk=6, H=5120, I=576) @ M = 4096, 8192, 16384\n");
    std::printf("====================================================================\n");

    constexpr int E = 384;
    constexpr int topk = 6;
    constexpr int K = 5120;
    constexpr int N = 576;
    constexpr int max_M = 16384;
    constexpr int max_pairs = max_M * topk;

    CHECK_CUDA(cudaFuncSetAttribute(base_opt::rt_prefill_moe_w1w3_a4_opt_kernel<64>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
    CHECK_CUDA(cudaFuncSetAttribute(base_opt::rt_prefill_moe_w1w3_a4_opt_kernel<128>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));

    const size_t w_exp_bytes = static_cast<size_t>(N) * (K / 2);
    const size_t s_exp_bytes = static_cast<size_t>(N) * (K / 32);
    uint8_t *d_w1_all, *d_w3_all, *d_s1_all, *d_s3_all;
    CHECK_CUDA(cudaMalloc(&d_w1_all, static_cast<size_t>(E) * w_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w3_all, static_cast<size_t>(E) * w_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s1_all, static_cast<size_t>(E) * s_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s3_all, static_cast<size_t>(E) * s_exp_bytes));
    CHECK_CUDA(cudaMemset(d_w1_all, 0x35, static_cast<size_t>(E) * w_exp_bytes));
    CHECK_CUDA(cudaMemset(d_w3_all, 0x24, static_cast<size_t>(E) * w_exp_bytes));
    CHECK_CUDA(cudaMemset(d_s1_all, 126,  static_cast<size_t>(E) * s_exp_bytes));
    CHECK_CUDA(cudaMemset(d_s3_all, 126,  static_cast<size_t>(E) * s_exp_bytes));

    std::vector<const uint8_t*> hw1(E), hw3(E), hs1(E), hs3(E);
    for (int e = 0; e < E; ++e) {
        hw1[e] = d_w1_all + static_cast<size_t>(e) * w_exp_bytes;
        hw3[e] = d_w3_all + static_cast<size_t>(e) * w_exp_bytes;
        hs1[e] = d_s1_all + static_cast<size_t>(e) * s_exp_bytes;
        hs3[e] = d_s3_all + static_cast<size_t>(e) * s_exp_bytes;
    }
    const uint8_t **d_w1p, **d_w3p, **d_s1p, **d_s3p;
    CHECK_CUDA(cudaMalloc(&d_w1p, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_w3p, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_s1p, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_s3p, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_w1p, hw1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3p, hw3.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1p, hs1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3p, hs3.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc, *d_act_fp8_p15k, *d_act_sc_p15k;
    CHECK_CUDA(cudaMalloc(&d_x_fp8, static_cast<size_t>(max_M) * K));
    CHECK_CUDA(cudaMalloc(&d_x_sc,  static_cast<size_t>(max_M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(max_pairs) * N));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  static_cast<size_t>(max_pairs) * (N / 32)));
    CHECK_CUDA(cudaMalloc(&d_act_fp8_p15k, static_cast<size_t>(max_pairs) * N));
    CHECK_CUDA(cudaMalloc(&d_act_sc_p15k,  static_cast<size_t>(max_pairs) * (N / 32)));
    fill_rand_fp8(d_x_fp8, static_cast<size_t>(max_M) * K, 501);
    fill_rand_ue8m0(d_x_sc, static_cast<size_t>(max_M) * (K / 32), 502);
    // Use realistic varied weights/scales so 0-ULP parity test catches any indexing/scale bug!
    fill_rand_fp8(d_w1_all, static_cast<size_t>(E) * w_exp_bytes, 503);
    fill_rand_fp8(d_w3_all, static_cast<size_t>(E) * w_exp_bytes, 504);
    fill_rand_ue8m0(d_s1_all, static_cast<size_t>(E) * s_exp_bytes, 505);
    fill_rand_ue8m0(d_s3_all, static_cast<size_t>(E) * s_exp_bytes, 506);

    int32_t *d_rows, *d_offs, *d_aexp, *d_tei, *d_tmoff, *d_ntiles;
    float *d_rw;
    CHECK_CUDA(cudaMalloc(&d_rows,  max_pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rw,    max_pairs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_offs,  (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_aexp,  E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tei,   4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tmoff, 4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ntiles, sizeof(int32_t)));

    for (int M : {4096, 8192, 16384}) {
        const int pairs = M * topk;
        const int mt = (M <= 4096) ? 64 : 128;
        std::vector<int32_t> h_offs(E + 1, 0), h_aexp(E), h_rows(pairs);
        std::vector<float> h_rw(pairs);
        std::mt19937 rng(999 + M);
        // Slightly non-uniform realistic expert counts (tests partial tails too!)
        int rem_p = pairs;
        for (int e = 0; e < E; ++e) {
            h_aexp[e] = e;
            int cnt = (e == E - 1) ? rem_p : std::min(rem_p, std::max(1, (pairs / E) + static_cast<int>((rng() % 33) - 16)));
            rem_p -= cnt;
            h_offs[e + 1] = h_offs[e] + cnt;
            for (int j = 0; j < cnt; ++j) {
                h_rows[h_offs[e] + j] = rng() % M;
                h_rw[h_offs[e] + j] = 0.1f + 0.2f * static_cast<float>(rng() & 255) / 255.0f;
            }
        }
        std::vector<int32_t> h_tei, h_tmoff;
        for (int e = 0; e < E; ++e) {
            int cnt = h_offs[e + 1] - h_offs[e];
            for (int off = 0; off < cnt; off += mt) {
                h_tei.push_back(e);
                h_tmoff.push_back(off);
            }
        }
        int num_tiles = static_cast<int>(h_tei.size());
        CHECK_CUDA(cudaMemcpy(d_rows, h_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), pairs * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_offs, h_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_aexp, h_aexp.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tei, h_tei.data(), num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tmoff, h_tmoff.data(), num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ntiles, &num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));

        double gflops = 2.0 * 2.0 * static_cast<double>(pairs) * N * K * 1e-9;
        double t_base = bench_cold_ms(fl, stream, [&]() {
            if (mt == 64) {
                base_opt::rt_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(N / 96, num_tiles), 384, 40960, stream>>>(
                    d_x_fp8, d_x_sc, d_rows, d_rw, d_offs, d_aexp, d_tei, d_tmoff, d_ntiles,
                    d_w1p, d_s1p, nullptr, d_w3p, d_s3p, nullptr, d_act_fp8, d_act_sc, K, N);
            } else {
                base_opt::rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(N / 96, num_tiles), 384, 57344, stream>>>(
                    d_x_fp8, d_x_sc, d_rows, d_rw, d_offs, d_aexp, d_tei, d_tmoff, d_ntiles,
                    d_w1p, d_s1p, nullptr, d_w3p, d_s3p, nullptr, d_act_fp8, d_act_sc, K, N);
            }
        });
        std::printf("M=%5d (MT=%3d, tiles=%3d): BASE w1w3_a4_opt   = %6.3f ms/L (%5.1f TF, %5.1f ms/20L)\n",
                    M, mt, num_tiles, t_base, gflops / t_base, t_base * 20.0);
    }

    cudaFree(d_act_fp8_p15k); cudaFree(d_act_sc_p15k);

    cudaFree(d_w1_all); cudaFree(d_w3_all); cudaFree(d_s1_all); cudaFree(d_s3_all);
    cudaFree(d_w1p); cudaFree(d_w3p); cudaFree(d_s1p); cudaFree(d_s3p);
    cudaFree(d_x_fp8); cudaFree(d_x_sc); cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_rows); cudaFree(d_rw); cudaFree(d_offs); cudaFree(d_aexp);
    cudaFree(d_tei); cudaFree(d_tmoff); cudaFree(d_ntiles);
}

// ============================================================================
// 4. X-Ray & 0-ULP Verifier: SP QKV AllGather MXFP8 KV Pack/Unpack (-21.1% Wire!)
// ============================================================================
static void xray_qkv_mxfp8_ag(L2Flusher& fl, cudaStream_t stream) {
    std::printf("\n====================================================================\n");
    std::printf("4. X-RAY: SP QKV AllGather MXFP8 KV (1856 B vs 2352 B, -21.1%% wire)\n");
    std::printf("====================================================================\n");

    constexpr int max_M = 16384;
    constexpr int max_M_sp = max_M / 4;
    constexpr int self_rank = 1;

    __nv_bfloat16 *d_kv_in, *d_kv_sp_ref, *d_kv_sp_new, *d_kv_full_ref, *d_kv_full_new, *d_norm_w;
    uint8_t *d_qr_fp8_in, *d_qr_sc_in;
    uint8_t *d_qr_fp8_ref, *d_qr_sc_ref, *d_qr_fp8_new, *d_qr_sc_new;
    uint8_t *d_pack_ref, *d_pack_new;
    int32_t *d_pos;
    float *d_freqs;

    CHECK_CUDA(cudaMalloc(&d_kv_in,       static_cast<size_t>(max_M) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_sp_ref,   static_cast<size_t>(max_M) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_sp_new,   static_cast<size_t>(max_M) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_full_ref, static_cast<size_t>(max_M) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_kv_full_new, static_cast<size_t>(max_M) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_norm_w,      512 * 2));
    CHECK_CUDA(cudaMalloc(&d_qr_fp8_in,   static_cast<size_t>(max_M) * 1280));
    CHECK_CUDA(cudaMalloc(&d_qr_sc_in,    static_cast<size_t>(max_M) * 40));
    CHECK_CUDA(cudaMalloc(&d_qr_fp8_ref,  static_cast<size_t>(max_M) * 1280));
    CHECK_CUDA(cudaMalloc(&d_qr_sc_ref,   static_cast<size_t>(max_M) * 40));
    CHECK_CUDA(cudaMalloc(&d_qr_fp8_new,  static_cast<size_t>(max_M) * 1280));
    CHECK_CUDA(cudaMalloc(&d_qr_sc_new,   static_cast<size_t>(max_M) * 40));
    CHECK_CUDA(cudaMalloc(&d_pack_ref,    static_cast<size_t>(max_M) * base_opt::kSpQkvAgRowBytes));
    CHECK_CUDA(cudaMalloc(&d_pack_new,    static_cast<size_t>(max_M) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes));
    CHECK_CUDA(cudaMalloc(&d_pos,         static_cast<size_t>(max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs,       32 * sizeof(float)));

    fill_rand_bf16(d_kv_in, static_cast<size_t>(max_M) * 512, 801);
    fill_rand_bf16(d_norm_w, 512, 802);
    fill_rand_fp8(d_qr_fp8_in, static_cast<size_t>(max_M) * 1280, 803);
    fill_rand_ue8m0(d_qr_sc_in, static_cast<size_t>(max_M) * 40, 804);
    {
        std::vector<int32_t> hp(max_M);
        for (int m = 0; m < max_M; ++m) hp[m] = m + 17;
        CHECK_CUDA(cudaMemcpy(d_pos, hp.data(), max_M * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> hf(32);
        for (int i = 0; i < 32; ++i) hf[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 64.0f);
        CHECK_CUDA(cudaMemcpy(d_freqs, hf.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    }

    const float eps = 1e-6f;
    for (int M : {4096, 8192, 16384}) {
        const int M_sp = M / 4;
        // Simulate all 4 ranks producing their packed quarters -> AG -> unpack on self_rank=1
        CHECK_CUDA(cudaMemcpyAsync(d_kv_sp_ref, d_kv_in, static_cast<size_t>(M) * 512 * 2, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_kv_sp_new, d_kv_in, static_cast<size_t>(M) * 512 * 2, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_qr_fp8_ref, 0xAA, static_cast<size_t>(M) * 1280, stream));
        CHECK_CUDA(cudaMemsetAsync(d_qr_sc_ref,  0xAA, static_cast<size_t>(M) * 40, stream));
        CHECK_CUDA(cudaMemsetAsync(d_kv_full_ref, 0xAA, static_cast<size_t>(M) * 512 * 2, stream));
        CHECK_CUDA(cudaMemsetAsync(d_qr_fp8_new, 0xAA, static_cast<size_t>(M) * 1280, stream));
        CHECK_CUDA(cudaMemsetAsync(d_qr_sc_new,  0xAA, static_cast<size_t>(M) * 40, stream));
        CHECK_CUDA(cudaMemsetAsync(d_kv_full_new, 0xAA, static_cast<size_t>(M) * 512 * 2, stream));

        // Reference: norm+rope+qdq + pack (all 4 ranks) + unpack (self_rank)
        base_opt::rt_kv_win_norm_rope_fp8qdq_kernel<<<M, 256, 0, stream>>>(
            d_kv_sp_ref, d_norm_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs, M, eps);
        {
            const unsigned int pb = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * base_opt::kSpQkvAgRowU4 + 255u) / 256u));
            base_opt::rt_sp_pack_qkv_ag_kernel<<<pb, 256, 0, stream>>>(
                d_qr_fp8_in, d_qr_sc_in, d_kv_sp_ref, d_pack_ref, M);
            base_opt::rt_sp_unpack_qkv_ag_kernel<<<pb, 256, 0, stream>>>(
                d_pack_ref, d_qr_fp8_ref, d_qr_sc_ref, d_kv_full_ref, M, M_sp, self_rank);
        }

        // P15K: fused norm+rope+qdq+pack_mxfp8 (all 4 ranks) + unpack_mxfp8 (self_rank)
        CHECK_CUDA(ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
            d_kv_sp_new, d_norm_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs,
            d_qr_fp8_in, d_qr_sc_in, d_pack_new, M, eps, stream));
        CHECK_CUDA(ds41::prefill_p15k::launch_p15k_sp_unpack_qkv_ag_mxfp8(
            d_pack_new, d_qr_fp8_new, d_qr_sc_new, d_kv_full_new, M, M_sp, self_rank, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        size_t d_kvsp = count_diffs_bytes(reinterpret_cast<const uint8_t*>(d_kv_sp_ref),
                                          reinterpret_cast<const uint8_t*>(d_kv_sp_new),
                                          static_cast<size_t>(M) * 512 * 2);
        size_t d_qrf  = count_diffs_bytes(d_qr_fp8_ref, d_qr_fp8_new, static_cast<size_t>(M) * 1280);
        size_t d_qrs  = count_diffs_bytes(d_qr_sc_ref,  d_qr_sc_new,  static_cast<size_t>(M) * 40);
        size_t d_kvf  = count_diffs_bytes(reinterpret_cast<const uint8_t*>(d_kv_full_ref),
                                          reinterpret_cast<const uint8_t*>(d_kv_full_new),
                                          static_cast<size_t>(M) * 512 * 2);
        if (d_kvsp != 0 || d_qrf != 0 || d_qrs != 0 || d_kvf != 0) {
            std::fprintf(stderr, "FATAL 0-ULP FAIL in QKV MXFP8 AG @ M=%d: kv_sp=%zu qr_fp8=%zu qr_sc=%zu kv_full=%zu\n",
                         M, d_kvsp, d_qrf, d_qrs, d_kvf);
            std::exit(1);
        }

        // Benchmark single-rank work (pack M_sp rows + unpack M rows)
        double t_base = bench_cold_ms(fl, stream, [&]() {
            base_opt::rt_kv_win_norm_rope_fp8qdq_kernel<<<M_sp, 256, 0, stream>>>(
                d_kv_sp_ref, d_norm_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs, M_sp, eps);
            const unsigned int pb = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M_sp) * base_opt::kSpQkvAgRowU4 + 255u) / 256u));
            base_opt::rt_sp_pack_qkv_ag_kernel<<<pb, 256, 0, stream>>>(
                d_qr_fp8_in, d_qr_sc_in, d_kv_sp_ref, d_pack_ref, M_sp);
            const unsigned int ub = static_cast<unsigned int>(std::min<size_t>(96u, (static_cast<size_t>(M) * base_opt::kSpQkvAgRowU4 + 255u) / 256u));
            base_opt::rt_sp_unpack_qkv_ag_kernel<<<ub, 256, 0, stream>>>(
                d_pack_ref, d_qr_fp8_ref, d_qr_sc_ref, d_kv_full_ref, M, M_sp, self_rank);
        });
        double t_p15k = bench_cold_ms(fl, stream, [&]() {
            ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
                d_kv_sp_new, d_norm_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs,
                d_qr_fp8_in, d_qr_sc_in, d_pack_new, M_sp, eps, stream);
            ds41::prefill_p15k::launch_p15k_sp_unpack_qkv_ag_mxfp8(
                d_pack_new, d_qr_fp8_new, d_qr_sc_new, d_kv_full_new, M, M_sp, self_rank, stream);
        });
        const double mb_saved_20l = static_cast<double>(M) * (2352 - 1856) * 0.75 * 20.0 / 1e6;
        const double roce_save_20l = mb_saved_20l / 22.25; // @ 22.25 GB/s RoCE
        std::printf("M=%5d (M_sp=%4d): BASE=%.3f ms/L | P15K=%.3f ms/L (compute save=%+.1f ms/20L) | RoCE wire=-%.1f MB/20L (~%.1f ms/20L @ 22.25 GB/s) diffs=0/0/0/0\n",
                    M, M_sp, t_base, t_p15k, (t_base - t_p15k) * 20.0, mb_saved_20l, roce_save_20l);
    }

    cudaFree(d_kv_in); cudaFree(d_kv_sp_ref); cudaFree(d_kv_sp_new);
    cudaFree(d_kv_full_ref); cudaFree(d_kv_full_new); cudaFree(d_norm_w);
    cudaFree(d_qr_fp8_in); cudaFree(d_qr_sc_in);
    cudaFree(d_qr_fp8_ref); cudaFree(d_qr_sc_ref); cudaFree(d_qr_fp8_new); cudaFree(d_qr_sc_new);
    cudaFree(d_pack_ref); cudaFree(d_pack_new); cudaFree(d_pos); cudaFree(d_freqs);
}

int main(int argc, char** argv) {
    bool run_wo = (argc == 1), run_flash = (argc == 1), run_qkv = (argc == 1), run_w1w3 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--wo") == 0) run_wo = true;
        else if (std::strcmp(argv[i], "--flash") == 0) run_flash = true;
        else if (std::strcmp(argv[i], "--qkv") == 0) run_qkv = true;
        else if (std::strcmp(argv[i], "--w1w3") == 0) run_w1w3 = true;
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, SMEM/SM=%.1f KiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024.0);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    L2Flusher fl;

    if (run_wo)    xray_wo_and_qkv(fl, stream);
    if (run_qkv)   xray_qkv_mxfp8_ag(fl, stream);
    if (run_flash) xray_flash(fl, stream);
    if (run_w1w3)  xray_w1w3(fl, stream);

    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}

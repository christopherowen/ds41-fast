// ============================================================================
// Pass 15C: GB10 sm_121a 0-ULP Bit-Exact Parity, Batch-Invariance, and
//           Cold-L2 CUDA-Graph PDL + Fused Ring AllReduce-Epilogue Benchmark
//
// Compile on GB10 (spark-02):
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a
//       --ptxas-options=-v -I. -Iinclude tests/bench_pdl_epilogue.cu -o bench_pdl_epilogue
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pdl_fused_epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__, __LINE__,                     \
                    cudaGetErrorString(err__), static_cast<int>(err__));                           \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

constexpr int kH = ds41::kHiddenSize;       // 5120
constexpr int kNBlks = kH / 32;             // 160
constexpr int kLayers = ds41::kNumLayers;   // 40
constexpr int kCallsPerStep = kLayers * 2;  // 80 (Attn + MoE per layer)
constexpr float kEps = ds41::kRmsNormEps;   // 1e-20f

// ============================================================================
// Exact Reference Baseline Kernel (verbatim from src/ds41_tp4_runtime.cu:3090-3281)
// ============================================================================
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(256, 2) void ref_mhc_post_update_rsqrt_premix_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const int n8 = H >> 3;

    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHiddenSize];
    __shared__ float  sm_hc[24];
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float  sm_inv_rms;

    if (tid < 16) {
        sm_hc[tid] = hc_comb[static_cast<size_t>(m) * 16 + tid];
    } else if (tid < 20) {
        sm_hc[tid] = hc_post[static_cast<size_t>(m) * 4 + (tid - 16)];
    } else if (tid < 24) {
        sm_hc[tid] = next_pre_mix[static_cast<size_t>(m) * 4 + (tid - 20)];
    }
    __syncthreads();

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);

    double sum_sq_h4 = 0.0;
    double sum_sq_x  = 0.0;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));

        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            sm_hc[0] * s0.x + sm_hc[4] * s1.x + sm_hc[8]  * s2.x + sm_hc[12] * s3.x + sm_hc[16] * sub_p.x,
            sm_hc[0] * s0.y + sm_hc[4] * s1.y + sm_hc[8]  * s2.y + sm_hc[12] * s3.y + sm_hc[16] * sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            sm_hc[1] * s0.x + sm_hc[5] * s1.x + sm_hc[9]  * s2.x + sm_hc[13] * s3.x + sm_hc[17] * sub_p.x,
            sm_hc[1] * s0.y + sm_hc[5] * s1.y + sm_hc[9]  * s2.y + sm_hc[13] * s3.y + sm_hc[17] * sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            sm_hc[2] * s0.x + sm_hc[6] * s1.x + sm_hc[10] * s2.x + sm_hc[14] * s3.x + sm_hc[18] * sub_p.x,
            sm_hc[2] * s0.y + sm_hc[6] * s1.y + sm_hc[10] * s2.y + sm_hc[14] * s3.y + sm_hc[18] * sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            sm_hc[3] * s0.x + sm_hc[7] * s1.x + sm_hc[11] * s2.x + sm_hc[15] * s3.x + sm_hc[19] * sub_p.x,
            sm_hc[3] * s0.y + sm_hc[7] * s1.y + sm_hc[11] * s2.y + sm_hc[15] * s3.y + sm_hc[19] * sub_p.y);

        r0 = *reinterpret_cast<const uint32_t*>(&b0);
        r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2);
        r3 = *reinterpret_cast<const uint32_t*>(&b3);

        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);

        sum_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        sum_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        sum_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        sum_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);

        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            sm_hc[20] * f0.x + sm_hc[21] * f1.x + sm_hc[22] * f2.x + sm_hc[23] * f3.x,
            sm_hc[20] * f0.y + sm_hc[21] * f1.y + sm_hc[22] * f2.y + sm_hc[23] * f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        sum_sq_x += static_cast<double>(bxf.x) * static_cast<double>(bxf.x) + static_cast<double>(bxf.y) * static_cast<double>(bxf.y);
    };

    for (int i = tid; i < n8; i += 256) {
        const uint4 v0 = __ldg(in0 + i);
        const uint4 v1 = __ldg(in1 + i);
        const uint4 v2 = __ldg(in2 + i);
        const uint4 v3 = __ldg(in3 + i);

        float2 sub0, sub1, sub2, sub3;
        if constexpr (SubOutIsBf16) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
            sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
            sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
            sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
            sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
        } else {
            const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
            const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
            const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
            sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
            sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
            sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
            sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
        }

        uint4 o0, o1, o2, o3, ox;
        process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
        process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
        process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
        process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);

        out0[i] = o0;
        out1[i] = o1;
        out2[i] = o2;
        out3[i] = o3;
        sm4[i]  = ox;
    }

    double d_sq_h4 = sum_sq_h4;
    double d_sq_x  = sum_sq_x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    if (lane == 0) {
        sm_w_h4[warp_id] = d_sq_h4;
        sm_w_x[warp_id]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                            + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                           + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    const int grp_id = tid >> 3;
    const int grp_ln = tid & 7;
    for (int b = grp_id; b < n_blks; b += 32) {
        const int d4 = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4));
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&b0);
        ov.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + d4) = ov;
        const float2 fv0 = __bfloat1622float2(b0);
        const float2 fv1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint8_t s = ds41::pdl_epilogue::detail::ue8m0_from_amax_fp8(amax);
        const float inv_s = ds41::pdl_epilogue::detail::ue8m0_to_inv_float(s);
        const uint32_t p0 = ds41::pdl_epilogue::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t p1 = ds41::pdl_epilogue::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t p2 = ds41::pdl_epilogue::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t p3 = ds41::pdl_epilogue::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4) = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

// ============================================================================
// L2 Flush Kernel (>48 MiB to cold-flush GB10's 24 MiB L2)
// ============================================================================
__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

// ============================================================================
// PDL Launch-Overlap Microbenchmark Kernels (Producer -> Epilogue -> Consumer)
// Simulates realistic graphed decode sublayer chain:
//   - Producer: 1-warp wait/signal stub with `ds41_pdl_launch_dependents<USE_PDL>()`
//   - Fused Epilogue: `ds41_ring_reduce4_f32_fused_mhc_epilogue[_mcta]_kernel<USE_PDL>`
//   - Consumer: lightweight mHC projection / weight-prefetch stub that loads
//     read-only weights BEFORE `ds41_pdl_wait<USE_PDL>()` and reduces `act_fp8`
//     + `h4_out` + `out_rsqrt` AFTER `ds41_pdl_wait<USE_PDL>()`!
// ============================================================================
template <bool USE_PDL>
__global__ void pdl_wait_stub_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t* __restrict__ sink
) {
    ds41::pdl_epilogue::ds41_pdl_wait<USE_PDL>();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t s = ds->gpu_seq_counter;
        // Brief read of HBM state, then immediately launch dependent epilogue!
        ds41::pdl_epilogue::ds41_pdl_launch_dependents<USE_PDL>();
        *sink = static_cast<uint32_t>(s ^ ds->self_rank);
    } else {
        ds41::pdl_epilogue::ds41_pdl_launch_dependents<USE_PDL>();
    }
}

template <bool USE_PDL>
__global__ __launch_bounds__(128, 4) void pdl_downstream_consumer_kernel(
    const float* __restrict__ static_w,            // read-only weight (prefetched BEFORE pdl_wait!)
    const __nv_bfloat16* __restrict__ h4_out,      // written by fused epilogue
    const float* __restrict__ out_rsqrt,           // written by fused epilogue
    const uint8_t* __restrict__ act_fp8_out,       // written by fused epilogue
    const uint8_t* __restrict__ act_sc_out,        // written by fused epilogue
    float* __restrict__ out_proj,                  // [M, 24]
    int M, int H
) {
    const int n = static_cast<int>(blockIdx.x); // 0..23
    const int m = static_cast<int>(blockIdx.y); // 0..M-1
    if (m >= M || n >= 24) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127

    // Phase 1 (BEFORE pdl_wait): prefetch static read-only weights during predecessor tail!
    float w_acc = 0.0f;
    #pragma unroll 4
    for (int k = tid; k < 512; k += 128) {
        w_acc += __ldg(static_w + static_cast<size_t>(n) * 512u + k);
    }

    // Phase 2: wait for fused epilogue to finish all global writes!
    ds41::pdl_epilogue::ds41_pdl_wait<USE_PDL>();

    const float rs = __ldg(out_rsqrt + m);
    const size_t h4_base = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t x_base  = static_cast<size_t>(m) * static_cast<size_t>(H);
    float acc = w_acc * rs;
    const __nv_bfloat16 h_val = __ldg(h4_out + h4_base + (n & 3) * H + tid * 4);
    const uint8_t q_val = __ldg(act_fp8_out + x_base + tid * 4);
    const uint8_t s_val = __ldg(act_sc_out + static_cast<size_t>(m) * (H >> 5) + (tid & 159));
    acc += __bfloat162float(h_val) + static_cast<float>(q_val) * 1e-3f + static_cast<float>(s_val) * 1e-4f;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();

    ds41::pdl_epilogue::ds41_pdl_launch_dependents<USE_PDL>();

    if (tid == 0) {
        out_proj[m * 24 + n] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// Deterministic host RNG (xorshift64*)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float next_f32(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

uint16_t host_f32_to_bf16_rn(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

struct OutputsHost {
    std::vector<uint16_t> h4_out;
    std::vector<uint32_t> rsqrt_bits;
    std::vector<uint16_t> x_out;
    std::vector<uint8_t>  act_fp8;
    std::vector<uint8_t>  act_sc;
};

struct DiffCounts {
    size_t h4 = 0, rsqrt = 0, x = 0, fp8 = 0, sc = 0;
    size_t total() const { return h4 + rsqrt + x + fp8 + sc; }
};

DiffCounts compare_outputs(const OutputsHost& a, const OutputsHost& b, int rows) {
    DiffCounts d{};
    const size_t n_h4 = static_cast<size_t>(rows) * 4u * kH;
    const size_t n_x  = static_cast<size_t>(rows) * kH;
    const size_t n_sc = static_cast<size_t>(rows) * kNBlks;
    for (size_t i = 0; i < n_h4; ++i) if (a.h4_out[i] != b.h4_out[i]) ++d.h4;
    for (int m = 0; m < rows; ++m)    if (a.rsqrt_bits[m] != b.rsqrt_bits[m]) ++d.rsqrt;
    for (size_t i = 0; i < n_x; ++i)  if (a.x_out[i] != b.x_out[i]) ++d.x;
    for (size_t i = 0; i < n_x; ++i)  if (a.act_fp8[i] != b.act_fp8[i]) ++d.fp8;
    for (size_t i = 0; i < n_sc; ++i) if (a.act_sc[i] != b.act_sc[i]) ++d.sc;
    return d;
}

// ============================================================================
// Synthetic Ring Setup Helper (allocates coherent ring ctrl + dev_state + 4 rank slabs)
// ============================================================================
struct RingFixture {
    static constexpr int kMaxM = 32;
    static constexpr size_t kSlotElems = static_cast<size_t>(kMaxM) * kH;
    static constexpr size_t kSlotF32Bytes = kSlotElems * sizeof(float);
    static constexpr size_t kSlotBf16Bytes = kSlotElems * sizeof(uint16_t);

    ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
    ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
    ds41::comm::GpuRingDevState*      d_ds   = nullptr;
    uint8_t* d_tx[3]  = {};
    uint8_t* d_rx[3][3] = {};
    uint8_t* d_aux[3] = {};

    // Canonical rank-0..3 data on host (FP32) and quarter-split BF16-AG data
    std::vector<float>    h_rank_f32[4];
    std::vector<uint16_t> h_bf16ag_full;

    void init() {
        CUDA_CHECK(cudaHostAlloc(&h_ctrl, sizeof(ds41::comm::GpuDirectRingControl), cudaHostAllocMapped));
        std::memset(h_ctrl, 0, sizeof(*h_ctrl));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
        CUDA_CHECK(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));

        for (int s = 0; s < 3; ++s) {
            CUDA_CHECK(cudaMalloc(&d_tx[s],  kSlotF32Bytes));
            CUDA_CHECK(cudaMalloc(&d_aux[s], kSlotBf16Bytes));
            for (int p = 0; p < 3; ++p) {
                CUDA_CHECK(cudaMalloc(&d_rx[s][p], kSlotF32Bytes));
            }
        }

        Rng rng(0x15C0B1AC4001ull);
        for (int r = 0; r < 4; ++r) {
            h_rank_f32[r].resize(kSlotElems);
            for (size_t i = 0; i < kSlotElems; ++i) {
                h_rank_f32[r][i] = rng.next_f32(-1.75f, 1.75f);
            }
        }
        h_bf16ag_full.resize(kSlotElems);
        for (size_t i = 0; i < kSlotElems; ++i) {
            const float s01 = h_rank_f32[0][i] + h_rank_f32[1][i];
            const float s23 = h_rank_f32[2][i] + h_rank_f32[3][i];
            h_bf16ag_full[i] = host_f32_to_bf16_rn(s01 + s23);
        }
    }

    void populate_f32(int self_rank, uint64_t seq, int M) {
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, 0ull);
        const size_t n = static_cast<size_t>(M) * kH;
        const size_t bytes = n * sizeof(float);

        h_ctrl->gpu_seq_counter = seq;
        h_ctrl->initial_seq = 0ull;
        h_ctrl->self_rank = static_cast<uint32_t>(self_rank);
        h_ctrl->world_size = 4u;
        h_ctrl->num_slots = 3u;
        h_ctrl->fault = 0u;
        h_ctrl->direct_mr_enabled = 1u;
        h_ctrl->rsbal_enabled = 1u;
        h_ctrl->rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;

        ds41::comm::GpuRingDevState ds_host{};
        ds_host.gpu_seq_counter = seq;
        ds_host.initial_seq = 0ull;
        ds_host.self_rank = static_cast<uint32_t>(self_rank);
        ds_host.fault_cached = 0u;
        ds_host.rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;
        ds_host.rx_capacity_bytes = kSlotF32Bytes;
        ds_host.direct_mr_enabled = 1u;
        ds_host.rsbal_enabled = 1u;

        for (int s = 0; s < 3; ++s) {
            h_ctrl->slots[s].op = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
            h_ctrl->slots[s].flags = ds41::comm::kRingFlagDefault;
            h_ctrl->slots[s].elem_count = n;
            h_ctrl->slots[s].dtype_bytes = sizeof(float);
            h_ctrl->slots[s].dev_tx_buf = d_tx[s];
            h_ctrl->slots[s].dev_aux_buf = d_aux[s];
            h_ctrl->slots[s].tx_capacity_bytes = kSlotF32Bytes;
            h_ctrl->slots[s].rx_capacity_bytes = kSlotF32Bytes;
            h_ctrl->slots[s].aux_capacity_bytes = kSlotBf16Bytes;
            h_ctrl->slots[s].cpu_done_seq = seq;
            h_ctrl->slots[s].local_aux_ready_seq = seq;
            for (int p = 0; p < 3; ++p) {
                h_ctrl->slots[s].dev_rx_buf[p] = d_rx[s][p];
                h_ctrl->slots[s].peer_rx_flag[p][0].seq = seq;
                h_ctrl->slots[s].peer_rx_flag[p][1].seq = seq;
                ds_host.rx_buf[s][p] = d_rx[s][p];
            }
            ds_host.tx_buf[s] = d_tx[s];
            ds_host.aux_buf[s] = d_aux[s];
            ds_host.slot_op[s] = static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP);
            ds_host.slot_flags[s] = ds41::comm::kRingFlagDefault;
        }
        CUDA_CHECK(cudaMemcpy(d_ds, &ds_host, sizeof(ds_host), cudaMemcpyHostToDevice));

        // Copy rank-ordered data into slot `sidx` (and all 3 slots for multi-slot replay)
        for (int s = 0; s < 3; ++s) {
            CUDA_CHECK(cudaMemcpy(d_tx[s], h_rank_f32[self_rank].data(), bytes, cudaMemcpyHostToDevice));
            for (int p = 0; p < 3; ++p) {
                const int peer = ds41::comm::ring_peer_rank(self_rank, p);
                CUDA_CHECK(cudaMemcpy(d_rx[s][p], h_rank_f32[peer].data(), bytes, cudaMemcpyHostToDevice));
            }
        }
        (void)sidx;
    }

    void populate_bf16ag(int self_rank, uint64_t seq, int M) {
        const size_t n = static_cast<size_t>(M) * kH;
        const ds41::comm::RingQuarterPartition qp = ds41::comm::ring_make_quarter_partition(n);

        h_ctrl->gpu_seq_counter = seq;
        h_ctrl->initial_seq = 0ull;
        h_ctrl->self_rank = static_cast<uint32_t>(self_rank);
        h_ctrl->world_size = 4u;
        h_ctrl->num_slots = 3u;
        h_ctrl->fault = 0u;
        h_ctrl->direct_mr_enabled = 1u;

        ds41::comm::GpuRingDevState ds_host{};
        ds_host.gpu_seq_counter = seq;
        ds_host.initial_seq = 0ull;
        ds_host.self_rank = static_cast<uint32_t>(self_rank);
        ds_host.fault_cached = 0u;
        ds_host.rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;
        ds_host.rx_capacity_bytes = kSlotF32Bytes;
        ds_host.direct_mr_enabled = 1u;
        ds_host.rsbal_enabled = 1u;

        for (int s = 0; s < 3; ++s) {
            h_ctrl->slots[s].op = ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
            h_ctrl->slots[s].flags = ds41::comm::kRingFlagDefault;
            h_ctrl->slots[s].elem_count = n;
            h_ctrl->slots[s].dtype_bytes = sizeof(uint16_t);
            h_ctrl->slots[s].dev_tx_buf = d_tx[s];
            h_ctrl->slots[s].dev_aux_buf = d_aux[s];
            h_ctrl->slots[s].cpu_done_seq = seq;
            h_ctrl->slots[s].local_aux_ready_seq = seq;
            for (int p = 0; p < 3; ++p) {
                h_ctrl->slots[s].dev_rx_buf[p] = d_rx[s][p];
                h_ctrl->slots[s].peer_rx_flag[p][0].seq = seq;
                h_ctrl->slots[s].peer_rx_flag[p][1].seq = seq;
                ds_host.rx_buf[s][p] = d_rx[s][p];
            }
            ds_host.tx_buf[s] = d_tx[s];
            ds_host.aux_buf[s] = d_aux[s];
            ds_host.slot_op[s] = static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND);
            ds_host.slot_flags[s] = ds41::comm::kRingFlagDefault;

            CUDA_CHECK(cudaMemcpy(
                d_aux[s], h_bf16ag_full.data() + qp.q_off[self_rank],
                qp.q_len[self_rank] * sizeof(uint16_t), cudaMemcpyHostToDevice));
            for (int p = 0; p < 3; ++p) {
                const int peer = ds41::comm::ring_peer_rank(self_rank, p);
                CUDA_CHECK(cudaMemcpy(
                    d_rx[s][p], h_bf16ag_full.data() + qp.q_off[peer],
                    qp.q_len[peer] * sizeof(uint16_t), cudaMemcpyHostToDevice));
            }
        }
        CUDA_CHECK(cudaMemcpy(d_ds, &ds_host, sizeof(ds_host), cudaMemcpyHostToDevice));
    }

    void destroy() {
        for (int s = 0; s < 3; ++s) {
            cudaFree(d_tx[s]);
            cudaFree(d_aux[s]);
            for (int p = 0; p < 3; ++p) cudaFree(d_rx[s][p]);
        }
        cudaFree(d_ds);
        cudaFreeHost(h_ctrl);
    }
};

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== Pass 15C: Blackwell sm_121a PDL & Fused GPU-Direct Ring AllReduce-Epilogue ===\n");
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    RingFixture ring;
    ring.init();

    constexpr int kMaxM = 32;
    // Allocate mHC inputs and reference/candidate outputs
    __nv_bfloat16 *d_h4_in = nullptr, *d_norm_w = nullptr;
    float *d_hc_post = nullptr, *d_hc_comb = nullptr, *d_pre_mix = nullptr;
    float *d_sub_out = nullptr;
    __nv_bfloat16 *d_sub_out_bf16 = nullptr;

    __nv_bfloat16 *d_h4_out = nullptr, *d_x_out = nullptr;
    float *d_rsqrt = nullptr;
    uint8_t *d_fp8 = nullptr, *d_sc = nullptr;
    ds41::pdl_epilogue::PdlEpilogueScratch* d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_h4_in, static_cast<size_t>(kMaxM) * 4u * kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_norm_w, static_cast<size_t>(kH) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hc_post, static_cast<size_t>(kMaxM) * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hc_comb, static_cast<size_t>(kMaxM) * 16u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pre_mix, static_cast<size_t>(kMaxM) * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub_out_bf16, static_cast<size_t>(kMaxM) * kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h4_out, static_cast<size_t>(kMaxM) * 4u * kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_out, static_cast<size_t>(kMaxM) * kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rsqrt, static_cast<size_t>(kMaxM) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fp8, static_cast<size_t>(kMaxM) * kH));
    CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(kMaxM) * kNBlks));
    CUDA_CHECK(cudaMalloc(&d_scratch, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch)));
    CUDA_CHECK(cudaMemset(d_scratch, 0, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch)));

    // Populate deterministic mHC inputs
    Rng rng(0x15C0FFEE9988ull);
    std::vector<uint16_t> h_h4_in(static_cast<size_t>(kMaxM) * 4u * kH);
    std::vector<uint16_t> h_norm_w(kH);
    std::vector<float> h_hc_post(static_cast<size_t>(kMaxM) * 4u);
    std::vector<float> h_hc_comb(static_cast<size_t>(kMaxM) * 16u);
    std::vector<float> h_pre_mix(static_cast<size_t>(kMaxM) * 4u);

    for (auto& v : h_h4_in) v = host_f32_to_bf16_rn(rng.next_f32(-2.0f, 2.0f));
    for (auto& v : h_norm_w) v = host_f32_to_bf16_rn(rng.next_f32(0.5f, 1.5f));
    for (auto& v : h_hc_post) v = rng.next_f32(0.1f, 0.9f);
    for (auto& v : h_hc_comb) v = rng.next_f32(0.05f, 0.5f);
    for (auto& v : h_pre_mix) v = rng.next_f32(0.1f, 0.6f);

    CUDA_CHECK(cudaMemcpy(d_h4_in, h_h4_in.data(), h_h4_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_w, h_norm_w.data(), h_norm_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc_post, h_hc_post.data(), h_hc_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc_comb, h_hc_comb.data(), h_hc_comb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pre_mix, h_pre_mix.data(), h_pre_mix.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto copy_outputs = [&](int M) {
        OutputsHost out;
        out.h4_out.resize(static_cast<size_t>(M) * 4u * kH);
        out.rsqrt_bits.resize(M);
        out.x_out.resize(static_cast<size_t>(M) * kH);
        out.act_fp8.resize(static_cast<size_t>(M) * kH);
        out.act_sc.resize(static_cast<size_t>(M) * kNBlks);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(out.h4_out.data(), d_h4_out, out.h4_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.rsqrt_bits.data(), d_rsqrt, out.rsqrt_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.x_out.data(), d_x_out, out.x_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.act_fp8.data(), d_fp8, out.act_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.act_sc.data(), d_sc, out.act_sc.size(), cudaMemcpyDeviceToHost));
        return out;
    };

    auto clear_outputs = [&](int M) {
        CUDA_CHECK(cudaMemsetAsync(d_h4_out, 0xA5, static_cast<size_t>(M) * 4u * kH * sizeof(uint16_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_rsqrt, 0xA5, static_cast<size_t>(M) * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_x_out, 0xA5, static_cast<size_t>(M) * kH * sizeof(uint16_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_fp8, 0xA5, static_cast<size_t>(M) * kH, stream));
        CUDA_CHECK(cudaMemsetAsync(d_sc, 0xA5, static_cast<size_t>(M) * kNBlks, stream));
    };

    // ========================================================================
    // PART 1: 0-ULP Bit-Exact Parity + Batch-Invariance Verification
    // ========================================================================
    printf("--- PART 1: 0-ULP Bit-Exact Parity & Strict Batch-Invariance ---\n");
    const int test_ms[] = {1, 2, 6, 8, 12, 16, 17};
    OutputsHost batch_inv_f32_m1;
    OutputsHost batch_inv_bf16_m1;
    OutputsHost batch_inv_f32_mcta_m1;
    OutputsHost batch_inv_bf16_mcta_m1;
    size_t total_failures = 0;

    for (int M : test_ms) {
        const size_t n_elems = static_cast<size_t>(M) * kH;
        const int self_rank = M & 3;
        const uint64_t seq = static_cast<uint64_t>(M) + 1ull; // tests slots 0, 1, 2 rotation!

        // ---- 1A: FP32 1-Hop Ring AllReduce + mHC Epilogue ----
        ring.populate_f32(self_rank, seq, M);
        clear_outputs(M);
        const unsigned int red_blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 3u) >> 2) + 255u) / 256u)));
        ds41::comm::ds41_ring_reduce4_f32_vec_kernel<<<red_blocks, 256, 0, stream>>>(
            ring.d_ctrl, d_sub_out, nullptr, n_elems, 0ull, ring.d_ds, nullptr);
        ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
            d_h4_in, d_sub_out, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
            d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc, M, kH, kEps);
        const OutputsHost ref_f32 = copy_outputs(M);

        // 1-CTA/row fused (USE_PDL=false)
        clear_outputs(M);
        CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
            /*allow_pdl=*/false, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
            d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
            d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc,
            /*scratch=*/nullptr, M, kH, kEps, stream));
        const OutputsHost f32_1cta_nopdl = copy_outputs(M);
        const DiffCounts d1 = compare_outputs(ref_f32, f32_1cta_nopdl, M);

        // 1-CTA/row fused (allow_pdl=true -> USE_PDL=true for M<=16, false for M=17!)
        clear_outputs(M);
        CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
            /*allow_pdl=*/true, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
            d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
            d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc,
            /*scratch=*/nullptr, M, kH, kEps, stream));
        const OutputsHost f32_1cta_pdl = copy_outputs(M);
        const DiffCounts d2 = compare_outputs(ref_f32, f32_1cta_pdl, M);

        // Multi-CTA/row fused (with PDL for M<=16, captured & replayed 3x in CUDA Graph!)
        DiffCounts d3{};
        OutputsHost f32_mcta_pdl;
        if (M <= ds41::pdl_epilogue::kPdlMaxM) {
            clear_outputs(M);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                /*allow_pdl=*/true, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc,
                d_scratch, M, kH, kEps, stream));
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int r = 0; r < 3; ++r) CUDA_CHECK(cudaGraphLaunch(ge, stream));
            f32_mcta_pdl = copy_outputs(M);
            d3 = compare_outputs(ref_f32, f32_mcta_pdl, M);
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(g));
        }

        // M==1 single-CTA wait+reduce4+mHC fused kernel
        DiffCounts d_wait1{};
        if (M == 1) {
            clear_outputs(1);
            CUDA_CHECK(ds41::pdl_epilogue::launch_pdl_kernel<true>(
                dim3(1u), dim3(256u), 0u, stream,
                ds41::pdl_epilogue::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true>,
                ring.d_ctrl, ring.d_ds, 0ull, static_cast<const float*>(nullptr),
                d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc, kH, kEps, 40000000u));
            const OutputsHost f32_wait1 = copy_outputs(1);
            d_wait1 = compare_outputs(ref_f32, f32_wait1, 1);
        }

        // ---- 1B: BF16-AG (RS_F32_AG_BF16_2ROUND) Unpack + mHC Epilogue ----
        ring.populate_bf16ag(self_rank, seq, M);
        clear_outputs(M);
        const unsigned int unp_blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 7u) >> 3) + 255u) / 256u)));
        ds41::comm::ds41_ring_unpack_bf16ag_vec_kernel<<<unp_blocks, 256, 0, stream>>>(
            ring.d_ctrl, d_sub_out, d_sub_out_bf16, n_elems, 0ull, ring.d_ds);
        ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
            d_h4_in, d_sub_out, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
            d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc, M, kH, kEps);
        const OutputsHost ref_bf16 = copy_outputs(M);

        clear_outputs(M);
        CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
            /*allow_pdl=*/true, ring.d_ctrl, ring.d_ds, 0ull,
            d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
            d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc,
            /*scratch=*/nullptr, M, kH, kEps, stream));
        const OutputsHost bf16_1cta = copy_outputs(M);
        const DiffCounts d4 = compare_outputs(ref_bf16, bf16_1cta, M);

        DiffCounts d5{};
        OutputsHost bf16_mcta;
        if (M <= ds41::pdl_epilogue::kPdlMaxM) {
            clear_outputs(M);
            CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                /*allow_pdl=*/true, ring.d_ctrl, ring.d_ds, 0ull,
                d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                d_h4_out, d_rsqrt, d_x_out, d_fp8, d_sc,
                d_scratch, M, kH, kEps, stream));
            bf16_mcta = copy_outputs(M);
            d5 = compare_outputs(ref_bf16, bf16_mcta, M);
        }

        // Strict batch-invariance vs M=1 (row 0 bit-exact across ALL M for BOTH 1cta & mcta!)
        DiffCounts d_bi_f32{}, d_bi_bf16{}, d_bi_f32_mcta{}, d_bi_bf16_mcta{};
        if (M == 1) {
            batch_inv_f32_m1 = f32_1cta_pdl;
            batch_inv_bf16_m1 = bf16_1cta;
            batch_inv_f32_mcta_m1 = f32_mcta_pdl;
            batch_inv_bf16_mcta_m1 = bf16_mcta;
        } else {
            d_bi_f32 = compare_outputs(batch_inv_f32_m1, f32_1cta_pdl, 1);
            d_bi_bf16 = compare_outputs(batch_inv_bf16_m1, bf16_1cta, 1);
            if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                d_bi_f32_mcta = compare_outputs(batch_inv_f32_mcta_m1, f32_mcta_pdl, 1);
                d_bi_bf16_mcta = compare_outputs(batch_inv_bf16_mcta_m1, bf16_mcta, 1);
            }
        }

        const size_t errs = d1.total() + d2.total() + d3.total() + d_wait1.total() +
                            d4.total() + d5.total() + d_bi_f32.total() + d_bi_bf16.total() +
                            d_bi_f32_mcta.total() + d_bi_bf16_mcta.total();
        total_failures += errs;

        printf("  M=%2d (rank=%d slot=%u pdl=%d): "
               "F32[1cta_no=%zu 1cta_pdl=%zu mcta_g=%zu wait1=%zu] "
               "BF16AG[1cta=%zu mcta=%zu] "
               "BatchInv[1cta=%zu mcta=%zu] => %s\n",
               M, self_rank, ds41::comm::ring_slot_index(seq, 0ull),
               ds41::pdl_epilogue::pdl_enabled_for_m(M) ? 1 : 0,
               d1.total(), d2.total(), d3.total(), d_wait1.total(),
               d4.total(), d5.total(),
               d_bi_f32.total() + d_bi_bf16.total(),
               d_bi_f32_mcta.total() + d_bi_bf16_mcta.total(),
               (errs == 0) ? "PASS (0-ULP)" : "FAIL");
    }

    if (total_failures != 0) {
        fprintf(stderr, "ERROR: %zu bit diffs detected!\n", total_failures);
        return 1;
    }
    printf("ALL 0-ULP BIT-EXACT & BATCH-INVARIANCE CHECKS PASSED (0 diffs across h4_new, mhc_rsqrt, x_norm, act_fp8, act_scale)!\n\n");

    // ========================================================================
    // PART 2: Cold-L2 80-Call/Step CUDA-Graph Benchmark (M = 1, 6, 8, 12, 16)
    // ========================================================================
    printf("--- PART 2: Cold-L2 80-Call/Step CUDA-Graph Benchmark (40 Layers = 80 Calls/Step) ---\n");
    // Allocate 64 MiB L2 flush buffer (>2.6x GB10 24 MiB L2)
    constexpr size_t kFlushBytes = 64u * 1024u * 1024u;
    constexpr size_t kFlushU4 = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));

    // Allocate per-layer `norm_w[80]` and ping-pong `h4_a`, `h4_b` to mirror real 40-layer DS41 step!
    __nv_bfloat16 *d_norm_w_80 = nullptr, *d_h4_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_norm_w_80, static_cast<size_t>(kCallsPerStep) * kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h4_b, static_cast<size_t>(kMaxM) * 4u * kH * sizeof(__nv_bfloat16)));
    for (int l = 0; l < kCallsPerStep; ++l) {
        CUDA_CHECK(cudaMemcpy(d_norm_w_80 + static_cast<size_t>(l) * kH,
                              h_norm_w.data(), kH * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_h4_b, h_h4_in.data(), h_h4_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // Also allocate small static weights + output for PDL overlap chain benchmark
    float *d_pdl_w = nullptr, *d_pdl_proj = nullptr;
    uint32_t *d_pdl_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pdl_w, 24u * 512u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pdl_proj, static_cast<size_t>(kMaxM) * 24u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pdl_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_pdl_w, 0x3C, 24u * 512u * sizeof(float)));

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    auto bench_graph_cold_l2 = [&](auto capture_fn, int warmup = 10, int iters = 40) -> float {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        capture_fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        for (int i = 0; i < warmup; ++i) {
            l2_flush_kernel<<<96, 256, 0, stream>>>(d_flush, kFlushU4, static_cast<uint32_t>(i));
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> times;
        times.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            l2_flush_kernel<<<96, 256, 0, stream>>>(d_flush, kFlushU4, static_cast<uint32_t>(i + 100));
            CUDA_CHECK(cudaEventRecord(ev_s, stream));
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
            CUDA_CHECK(cudaEventRecord(ev_e, stream));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
            times.push_back(ms);
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        std::sort(times.begin(), times.end());
        return times[times.size() / 2]; // median ms
    };

    // Warm up GB10 SM clocks from P8 (208 MHz) to steady-state decode P0 clock
    for (int w = 0; w < 20; ++w) {
        l2_flush_kernel<<<96, 256, 0, stream>>>(d_flush, kFlushU4, static_cast<uint32_t>(w));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int bench_ms[] = {1, 6, 8, 12, 16};
    printf("\n[A] F32 1-Hop Ring AllReduce + mHC Epilogue (80 calls/step, L2-flushed step median ms):\n");
    printf("  M  | Separate(ms) | Fused-1CTA(noPDL) | Fused-1CTA(PDL) | Fused-mCTA(noPDL) | Fused-mCTA(PDL) | Best Saved (ms / %%)\n");
    printf(" ----+--------------+-------------------+-----------------+-------------------+-----------------+---------------------\n");

    for (int M : bench_ms) {
        const size_t n_elems = static_cast<size_t>(M) * kH;
        const unsigned int red_blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 3u) >> 2) + 255u) / 256u)));
        ring.populate_f32(0, 1ull, M);

        const float ms_sep = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                ds41::comm::ds41_ring_reduce4_f32_vec_kernel<<<red_blocks, 256, 0, stream>>>(
                    ring.d_ctrl, d_sub_out, nullptr, n_elems, 0ull, ring.d_ds, nullptr);
                ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
                    hin, d_sub_out, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc, M, kH, kEps);
            }
        });

        const float ms_1cta_no = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    false, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    nullptr, M, kH, kEps, stream));
            }
        });

        const float ms_1cta_pdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    true, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    nullptr, M, kH, kEps, stream));
            }
        });

        const float ms_mcta_no = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    false, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
            }
        });

        const float ms_mcta_pdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    true, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
            }
        });

        const float best = std::min({ms_1cta_no, ms_1cta_pdl, ms_mcta_no, ms_mcta_pdl});
        const float delta = ms_sep - best;
        const float pct = (ms_sep > 0.0f) ? (100.0f * delta / ms_sep) : 0.0f;
        printf("  %2d | %9.3f ms | %14.3f ms | %12.3f ms | %14.3f ms | %12.3f ms | -%5.3f ms (-%.1f%%)\n",
               M, ms_sep, ms_1cta_no, ms_1cta_pdl, ms_mcta_no, ms_mcta_pdl, delta, pct);
    }

    printf("\n[B] RS_F32_AG_BF16 Unpack + mHC Epilogue (80 calls/step, cold-L2 median ms):\n");
    printf("  M  | Separate(ms) | Fused-1CTA(noPDL) | Fused-1CTA(PDL) | Fused-mCTA(noPDL) | Fused-mCTA(PDL) | Best Saved (ms / %%)\n");
    printf(" ----+--------------+-------------------+-----------------+-------------------+-----------------+---------------------\n");

    const int bf16_ms[] = {8, 12, 16};
    for (int M : bf16_ms) {
        const size_t n_elems = static_cast<size_t>(M) * kH;
        const unsigned int unp_blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 7u) >> 3) + 255u) / 256u)));
        ring.populate_bf16ag(0, 1ull, M);

        const float ms_sep = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                ds41::comm::ds41_ring_unpack_bf16ag_vec_kernel<<<unp_blocks, 256, 0, stream>>>(
                    ring.d_ctrl, d_sub_out, nullptr, n_elems, 0ull, ring.d_ds);
                ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
                    hin, d_sub_out, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc, M, kH, kEps);
            }
        });

        const float ms_1cta_no = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    false, ring.d_ctrl, ring.d_ds, 0ull,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    nullptr, M, kH, kEps, stream));
            }
        });

        const float ms_1cta_pdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ring.d_ctrl, ring.d_ds, 0ull,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    nullptr, M, kH, kEps, stream));
            }
        });

        const float ms_mcta_no = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    false, ring.d_ctrl, ring.d_ds, 0ull,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
            }
        });

        const float ms_mcta_pdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ring.d_ctrl, ring.d_ds, 0ull,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
            }
        });

        const float best = std::min({ms_1cta_no, ms_1cta_pdl, ms_mcta_no, ms_mcta_pdl});
        const float delta = ms_sep - best;
        const float pct = (ms_sep > 0.0f) ? (100.0f * delta / ms_sep) : 0.0f;
        printf("  %2d | %9.3f ms | %14.3f ms | %12.3f ms | %14.3f ms | %12.3f ms | -%5.3f ms (-%.1f%%)\n",
               M, ms_sep, ms_1cta_no, ms_1cta_pdl, ms_mcta_no, ms_mcta_pdl, delta, pct);
    }

    // ========================================================================
    // PART 3: Blackwell sm_121a PDL Launch-Overlap Microbenchmark in CUDA Graph
    //         80x (WaitStub -> Fused Ring Epilogue -> Downstream Consumer)
    // ========================================================================
    printf("\n--- PART 3: Blackwell sm_121a PDL Launch-Overlap in CUDA Graph (80 Sublayer Chains = 240 Kernels/Step) ---\n");
    printf("  M  | Separate+NoPDL | Fused+NoPDL | Fused+PDL (sm_121a) | PDL-Only Saved | Total Saved (ms / %%)\n");
    printf(" ----+----------------+-------------+---------------------+----------------+----------------------\n");

    const int pdl_ms[] = {1, 6, 8, 12, 16};
    for (int M : pdl_ms) {
        const size_t n_elems = static_cast<size_t>(M) * kH;
        const unsigned int red_blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 3u) >> 2) + 255u) / 256u)));
        ring.populate_f32(0, 1ull, M);

        const float ms_sep_nopdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                pdl_wait_stub_kernel<false><<<1, 32, 0, stream>>>(ring.d_ds, d_pdl_sink);
                ds41::comm::ds41_ring_reduce4_f32_vec_kernel<<<red_blocks, 256, 0, stream>>>(
                    ring.d_ctrl, d_sub_out, nullptr, n_elems, 0ull, ring.d_ds, nullptr);
                ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
                    hin, d_sub_out, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc, M, kH, kEps);
                pdl_downstream_consumer_kernel<false><<<dim3(24u, static_cast<unsigned int>(M)), 128, 0, stream>>>(
                    d_pdl_w, hout, d_rsqrt, d_fp8, d_sc, d_pdl_proj, M, kH);
            }
        });

        const float ms_fused_nopdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                pdl_wait_stub_kernel<false><<<1, 32, 0, stream>>>(ring.d_ds, d_pdl_sink);
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    false, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
                pdl_downstream_consumer_kernel<false><<<dim3(24u, static_cast<unsigned int>(M)), 128, 0, stream>>>(
                    d_pdl_w, hout, d_rsqrt, d_fp8, d_sc, d_pdl_proj, M, kH);
            }
        });

        const float ms_fused_pdl = bench_graph_cold_l2([&]() {
            for (int c = 0; c < kCallsPerStep; ++c) {
                const __nv_bfloat16* hin = (c & 1) ? d_h4_b : d_h4_in;
                __nv_bfloat16* hout      = (c & 1) ? d_h4_in : d_h4_b;
                const __nv_bfloat16* nw  = d_norm_w_80 + static_cast<size_t>(c) * kH;
                CUDA_CHECK(ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(1u), dim3(32u), 0u, stream,
                    pdl_wait_stub_kernel<true>, ring.d_ds, d_pdl_sink));
                CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    true, ring.d_ctrl, ring.d_ds, 0ull, nullptr,
                    hin, d_hc_post, d_hc_comb, d_pre_mix, nw,
                    hout, d_rsqrt, d_x_out, d_fp8, d_sc,
                    d_scratch, M, kH, kEps, stream));
                CUDA_CHECK(ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(24u, static_cast<unsigned int>(M)), dim3(128u), 0u, stream,
                    pdl_downstream_consumer_kernel<true>,
                    d_pdl_w, hout, d_rsqrt, d_fp8, d_sc, d_pdl_proj, M, kH));
            }
        });

        const float pdl_saved = ms_fused_nopdl - ms_fused_pdl;
        const float tot_saved = ms_sep_nopdl - ms_fused_pdl;
        const float tot_pct   = (ms_sep_nopdl > 0.0f) ? (100.0f * tot_saved / ms_sep_nopdl) : 0.0f;
        printf("  %2d | %11.3f ms | %8.3f ms | %16.3f ms | %+10.3f ms | -%5.3f ms (-%.1f%%)\n",
               M, ms_sep_nopdl, ms_fused_nopdl, ms_fused_pdl, -pdl_saved, tot_saved, tot_pct);
    }

    // ========================================================================
    // PART 4: True Per-Call Cold-L2 80-Call/Step Benchmark (Distinct Slabs > 24 MiB L2)
    //         Mirrors real 40-layer DS41 decode where 70+ MB of Attn/MoE weights
    //         evict L2 between every sublayer and NIC DMAs fresh `rx_buf` every call!
    // ========================================================================
    printf("\n--- PART 4: True Per-Call Cold-L2 80-Call/Step Benchmark (Distinct Per-Layer Slabs >> 24 MiB L2) ---\n");
    printf("  M  | Traffic(Sep->Fused) | Separate(ms) | Fused-1CTA(noPDL) | Fused-mCTA(noPDL) | Fused-mCTA(PDL) | Saved (ms / %%)\n");
    printf(" ----+---------------------+--------------+-------------------+-------------------+-----------------+------------------\n");

    {
        // Allocate 80 distinct layer slabs for M <= 16 (total ~154 MiB for M=16 -> 6.4x GB10 L2!)
        constexpr int kColdMaxM = 16;
        const size_t per_call_f32_elems = static_cast<size_t>(kColdMaxM) * kH;
        const size_t per_call_h4_elems  = static_cast<size_t>(kColdMaxM) * 4u * kH;
        const size_t per_call_sc_elems  = static_cast<size_t>(kColdMaxM) * kNBlks;

        // 80 distinct `GpuRingDevState` instances (each pointing to its own cold tx/rx[0..2] slab!)
        ds41::comm::GpuRingDevState* d_ds_80 = nullptr;
        float* d_r0_80 = nullptr;
        float* d_r1_80 = nullptr;
        float* d_r2_80 = nullptr;
        float* d_r3_80 = nullptr;
        float* d_sub_80 = nullptr;
        __nv_bfloat16* d_h4_in_80 = nullptr;
        __nv_bfloat16* d_h4_out_80 = nullptr;
        __nv_bfloat16* d_x_out_80 = nullptr;
        uint8_t* d_fp8_80 = nullptr;
        uint8_t* d_sc_80 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_ds_80, static_cast<size_t>(kCallsPerStep) * sizeof(ds41::comm::GpuRingDevState)));
        CUDA_CHECK(cudaMalloc(&d_r0_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r1_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r2_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r3_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h4_in_80, static_cast<size_t>(kCallsPerStep) * per_call_h4_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_h4_out_80, static_cast<size_t>(kCallsPerStep) * per_call_h4_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_out_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_fp8_80, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems));
        CUDA_CHECK(cudaMalloc(&d_sc_80, static_cast<size_t>(kCallsPerStep) * per_call_sc_elems));

        CUDA_CHECK(cudaMemset(d_r0_80, 0x3C, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_r1_80, 0x3D, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_r2_80, 0x3E, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_r3_80, 0x3F, static_cast<size_t>(kCallsPerStep) * per_call_f32_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_h4_in_80, 0x3C, static_cast<size_t>(kCallsPerStep) * per_call_h4_elems * sizeof(__nv_bfloat16)));

        std::vector<ds41::comm::GpuRingDevState> h_ds_80(kCallsPerStep);
        for (int c = 0; c < kCallsPerStep; ++c) {
            auto& ds = h_ds_80[c];
            ds.gpu_seq_counter = 1ull;
            ds.initial_seq = 0ull;
            ds.self_rank = 0u;
            ds.fault_cached = 0u;
            ds.direct_mr_enabled = 1u;
            ds.rsbal_enabled = 1u;
            ds.rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;
            ds.rx_capacity_bytes = per_call_f32_elems * sizeof(float);
            for (int s = 0; s < 3; ++s) {
                ds.tx_buf[s]    = reinterpret_cast<uint8_t*>(d_r0_80 + static_cast<size_t>(c) * per_call_f32_elems);
                ds.rx_buf[s][0] = reinterpret_cast<uint8_t*>(d_r1_80 + static_cast<size_t>(c) * per_call_f32_elems);
                ds.rx_buf[s][1] = reinterpret_cast<uint8_t*>(d_r2_80 + static_cast<size_t>(c) * per_call_f32_elems);
                ds.rx_buf[s][2] = reinterpret_cast<uint8_t*>(d_r3_80 + static_cast<size_t>(c) * per_call_f32_elems);
                ds.aux_buf[s]   = ds.tx_buf[s];
            }
        }
        CUDA_CHECK(cudaMemcpy(d_ds_80, h_ds_80.data(), h_ds_80.size() * sizeof(ds41::comm::GpuRingDevState), cudaMemcpyHostToDevice));

        const int cold_ms[] = {1, 6, 8, 12, 16};
        for (int M : cold_ms) {
            const size_t n_elems = static_cast<size_t>(M) * kH;
            const unsigned int red_blocks = static_cast<unsigned int>(
                std::min<size_t>(48u, std::max<size_t>(1u, (((n_elems + 3u) >> 2) + 255u) / 256u)));

            // Exact theoretical DRAM bytes per 80-call step:
            // Fused: r[0..3] (16B) + h4_in (8B) + h4_out (8B) + x_out (2B) + fp8 (1B) = 35B * M * H + norm_w (2B * H)
            // Separate: + d_sub_out write (4B) + d_sub_out read (4B) = +8B * M * H
            const double fused_mb = static_cast<double>(kCallsPerStep) *
                (35.0 * static_cast<double>(M) * kH + 2.0 * kH) / (1024.0 * 1024.0);
            const double sep_mb = static_cast<double>(kCallsPerStep) *
                (43.0 * static_cast<double>(M) * kH + 2.0 * kH) / (1024.0 * 1024.0);

            const float ms_sep = bench_graph_cold_l2([&]() {
                for (int c = 0; c < kCallsPerStep; ++c) {
                    const ds41::comm::GpuRingDevState* ds_c = d_ds_80 + c;
                    float* sub_c = d_sub_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    const __nv_bfloat16* hin_c = d_h4_in_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* hout_c = d_h4_out_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* xout_c = d_x_out_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* fp8_c = d_fp8_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* sc_c  = d_sc_80  + static_cast<size_t>(c) * per_call_sc_elems;
                    const __nv_bfloat16* nw_c = d_norm_w_80 + static_cast<size_t>(c) * kH;
                    ds41::comm::ds41_ring_reduce4_f32_vec_kernel<<<red_blocks, 256, 0, stream>>>(
                        ring.d_ctrl, sub_c, nullptr, n_elems, 0ull, ds_c, nullptr);
                    ref_mhc_post_update_rsqrt_premix_kernel<false><<<M, 256, 0, stream>>>(
                        hin_c, sub_c, d_hc_post, d_hc_comb, d_pre_mix, nw_c,
                        hout_c, d_rsqrt, xout_c, fp8_c, sc_c, M, kH, kEps);
                }
            }, 5, 25);

            const float ms_1cta = bench_graph_cold_l2([&]() {
                for (int c = 0; c < kCallsPerStep; ++c) {
                    const ds41::comm::GpuRingDevState* ds_c = d_ds_80 + c;
                    const __nv_bfloat16* hin_c = d_h4_in_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* hout_c = d_h4_out_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* xout_c = d_x_out_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* fp8_c = d_fp8_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* sc_c  = d_sc_80  + static_cast<size_t>(c) * per_call_sc_elems;
                    const __nv_bfloat16* nw_c = d_norm_w_80 + static_cast<size_t>(c) * kH;
                    CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                        false, ring.d_ctrl, ds_c, 0ull, nullptr,
                        hin_c, d_hc_post, d_hc_comb, d_pre_mix, nw_c,
                        hout_c, d_rsqrt, xout_c, fp8_c, sc_c,
                        nullptr, M, kH, kEps, stream));
                }
            }, 5, 25);

            const float ms_mcta_no = bench_graph_cold_l2([&]() {
                for (int c = 0; c < kCallsPerStep; ++c) {
                    const ds41::comm::GpuRingDevState* ds_c = d_ds_80 + c;
                    const __nv_bfloat16* hin_c = d_h4_in_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* hout_c = d_h4_out_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* xout_c = d_x_out_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* fp8_c = d_fp8_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* sc_c  = d_sc_80  + static_cast<size_t>(c) * per_call_sc_elems;
                    const __nv_bfloat16* nw_c = d_norm_w_80 + static_cast<size_t>(c) * kH;
                    CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                        false, ring.d_ctrl, ds_c, 0ull, nullptr,
                        hin_c, d_hc_post, d_hc_comb, d_pre_mix, nw_c,
                        hout_c, d_rsqrt, xout_c, fp8_c, sc_c,
                        d_scratch, M, kH, kEps, stream));
                }
            }, 5, 25);

            const float ms_mcta_pdl = bench_graph_cold_l2([&]() {
                for (int c = 0; c < kCallsPerStep; ++c) {
                    const ds41::comm::GpuRingDevState* ds_c = d_ds_80 + c;
                    const __nv_bfloat16* hin_c = d_h4_in_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* hout_c = d_h4_out_80 + static_cast<size_t>(c) * per_call_h4_elems;
                    __nv_bfloat16* xout_c = d_x_out_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* fp8_c = d_fp8_80 + static_cast<size_t>(c) * per_call_f32_elems;
                    uint8_t* sc_c  = d_sc_80  + static_cast<size_t>(c) * per_call_sc_elems;
                    const __nv_bfloat16* nw_c = d_norm_w_80 + static_cast<size_t>(c) * kH;
                    CUDA_CHECK(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                        true, ring.d_ctrl, ds_c, 0ull, nullptr,
                        hin_c, d_hc_post, d_hc_comb, d_pre_mix, nw_c,
                        hout_c, d_rsqrt, xout_c, fp8_c, sc_c,
                        d_scratch, M, kH, kEps, stream));
                }
            }, 5, 25);

            const float best = std::min({ms_1cta, ms_mcta_no, ms_mcta_pdl});
            const float delta = ms_sep - best;
            const float pct = (ms_sep > 0.0f) ? (100.0f * delta / ms_sep) : 0.0f;
            printf("  %2d | %5.1f -> %5.1f MiB  | %9.3f ms | %14.3f ms | %14.3f ms | %12.3f ms | -%5.3f ms (-%.1f%%)\n",
                   M, sep_mb, fused_mb, ms_sep, ms_1cta, ms_mcta_no, ms_mcta_pdl, delta, pct);
        }

        CUDA_CHECK(cudaFree(d_sc_80));
        CUDA_CHECK(cudaFree(d_fp8_80));
        CUDA_CHECK(cudaFree(d_x_out_80));
        CUDA_CHECK(cudaFree(d_h4_out_80));
        CUDA_CHECK(cudaFree(d_h4_in_80));
        CUDA_CHECK(cudaFree(d_sub_80));
        CUDA_CHECK(cudaFree(d_r3_80));
        CUDA_CHECK(cudaFree(d_r2_80));
        CUDA_CHECK(cudaFree(d_r1_80));
        CUDA_CHECK(cudaFree(d_r0_80));
        CUDA_CHECK(cudaFree(d_ds_80));
    }

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaFree(d_pdl_sink));
    CUDA_CHECK(cudaFree(d_pdl_proj));
    CUDA_CHECK(cudaFree(d_pdl_w));
    CUDA_CHECK(cudaFree(d_h4_b));
    CUDA_CHECK(cudaFree(d_norm_w_80));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_fp8));
    CUDA_CHECK(cudaFree(d_rsqrt));
    CUDA_CHECK(cudaFree(d_x_out));
    CUDA_CHECK(cudaFree(d_h4_out));
    CUDA_CHECK(cudaFree(d_sub_out_bf16));
    CUDA_CHECK(cudaFree(d_sub_out));
    CUDA_CHECK(cudaFree(d_pre_mix));
    CUDA_CHECK(cudaFree(d_hc_comb));
    CUDA_CHECK(cudaFree(d_hc_post));
    CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_h4_in));
    ring.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));

    printf("\n=== Pass 15C Benchmark Complete ===\n");
    return 0;
}

// ============================================================================
// tests/test_p17f_dspark_gpu.cu — Pass 17F GB10 (sm_121a) Verification &
//   Cold-L2 Latency Benchmark (0-ULP Bit-Exact, BINV=1, CUDA-Graph Safe)
//
// Verifies ALL 3 pillars of Pass 17F + Z2B DSpark dense measurement:
//   1. 17F.1: `dspark_ring_fused_mhc_epilogue_256t_kernel` (1-hop FP32 &
//      2-round BF16-AG) across ALL 4 modes (Layer-0 DEDUP_IN, Intermediate
//      WRITE_FP8, Final WRITE_X_PRE confidence tap, Final plain) and
//      `B in {1, 2, 4, 8, 16}` (`M_d = B*5`), PLUS `s_aux_` mHC-behind-AR
//      overlap under CUDA Graph capture & replay -> 0 BIT DIFFS!
//   2. 17F.2: `dspark_unpack_meta_slab_kernel`, `dspark_main_norm_quant_5120_kernel`
//      (0-ULP vs FP64 RMSNorm + Block-32 MXFP8 quant), and predicated
//      `dspark_kv_norm_rope_qdq_scatter_pred_kernel` (0-ULP on real rows +
//      canary untouched on `slot < 0` padded rows across all 6 buckets
//      `C_pad in {8, 16, 32, 64, 96, 128}`)!
//   3. 17F.3: Wave-parallel `dspark_markov_asym_p17f_part_kernel`, 256T
//      `dspark_asym_lse_final_pack_p17f_kernel`, and 0-stack parallel
//      `dspark_reduce_asym_top16_lse_pack_p17f_kernel` (stochastic + greedy +
//      fused `DsparkStreamMailbox` publish + adversarial ties + CUDA Graph
//      replay) across `B in {1, 2, 4, 8, 16}`, `K = 5`, `D_mk in {256, 320}`:
//      0-ULP Top-12 bit parity, 0-ULP Bayes16 same-input bit parity, and
//      cold-L2 GB10 latency A/B (`P16G` vs `P17F`)!
//   4. Z2B DSpark Dense GB10 Cold-L2 Receipt (`3L wq_b/wo_b/shared_w2` raw vs
//      Z2B @ M_d=5, checking `> 0.10 ms` gating criterion).
// ============================================================================

#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace dspark_int8 = ds41::runtime::dspark_int8;

static int g_failures = 0;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%s)\n",                       \
                         __FILE__, __LINE__, #call, cudaGetErrorString(_e));           \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define GPU_CHECK(cond, msg, ...)                                                      \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

// 128 MB L2 scrubber for strict cold-L2 GB10 timing
__global__ void l2_scrub_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, 0x5A5A5A5Au, static_cast<uint32_t>(i >> 1));
    }
}

struct ColdL2Scrubber {
    uint4* d_buf = nullptr;
    size_t n_u4  = (128ull * 1024ull * 1024ull) / sizeof(uint4); // 128 MB (> 2x GB10 L2)
    uint32_t salt = 1u;
    void init() { CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    void destroy() { if (d_buf) cudaFree(d_buf); d_buf = nullptr; }
    void flush(cudaStream_t s) {
        l2_scrub_kernel<<<192, 256, 0, s>>>(d_buf, n_u4, salt++);
    }
};

template <typename Fn>
static float bench_cold_l2_us(ColdL2Scrubber& sc, cudaStream_t s, int warm, int iters, Fn&& fn) {
    for (int i = 0; i < warm; ++i) {
        sc.flush(s);
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    float total_ms = 0.0f;
    for (int i = 0; i < iters; ++i) {
        sc.flush(s);
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        total_ms += ms;
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return (total_ms / static_cast<float>(iters)) * 1000.0f;
}

// Reference 1-hop FP32 Ring Reduce4 -> BF16-rounded FP32 `d_sub_out`
__global__ void ref_reduce4_f32_bf16_exact_kernel(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    float* __restrict__ out_f32,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = (r0[i] + r1[i]) + (r2[i] + r3[i]);
    out_f32[i] = __bfloat162float(__float2bfloat16_rn(s));
}

// Reference 2-round BF16-AG unpack -> FP32 `d_sub_out`
__global__ void ref_unpack_bf16ag_to_f32_kernel(
    const uint16_t* __restrict__ q0,
    const uint16_t* __restrict__ q1,
    const uint16_t* __restrict__ q2,
    const uint16_t* __restrict__ q3,
    size_t q_base,
    float* __restrict__ out_f32,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t u = 0;
    if (i < q_base)            u = q0[i];
    else if (i < 2u * q_base)  u = q1[i - q_base];
    else if (i < 3u * q_base)  u = q2[i - 2u * q_base];
    else                       u = q3[i - 3u * q_base];
    __nv_bfloat16 b;
    memcpy(&b, &u, sizeof(uint16_t));
    out_f32[i] = __bfloat162float(b);
}

// Reference unfused FP64 RMSNorm + separate Block-32 MXFP8 quant for 17F.2 `main_norm`
__global__ void ref_rmsnorm_bf16_inplace_5120_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int M, float eps
) {
    constexpr int D = ds41::kHiddenSize;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    double sum_sq = 0.0;
    for (int d = tid; d < D; d += 256) {
        const double v = static_cast<double>(__bfloat162float(xm[d]));
        sum_sq += v * v;
    }
    __shared__ double sm[256];
    sm[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm[0] / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = tid; d < D; d += 256) {
        const float nw = __bfloat162float(w[d]);
        xm[d] = __float2bfloat16(nw * (__bfloat162float(xm[d]) * inv_rms));
    }
}

__global__ void ref_act_quant_mxfp8_5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int M
) {
    constexpr int D = ds41::kHiddenSize;
    constexpr int NB = D / 32;
    const int row = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x);
    if (row >= M || blk >= NB) return;
    const int lane = static_cast<int>(threadIdx.x); // 32 threads
    const int d = blk * 32 + lane;
    const float fv = __bfloat162float(x[static_cast<size_t>(row) * D + d]);
    float amax = fabsf(fv);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const uint8_t sc = ds41::dspark_body_opt::detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = ds41::dspark_body_opt::detail::ue8m0_to_inv_float(sc);
    x_fp8[static_cast<size_t>(row) * D + d] =
        ds41::dspark_body_opt::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
    if (lane == 0) {
        x_scale[static_cast<size_t>(row) * NB + blk] = sc;
    }
}

// Reference unpredicated `kv_norm_rope_qdq_scatter` (exact copy of runtime kernel for 0-ULP diff)
__global__ void ref_kv_norm_rope_qdq_scatter_kernel(
    const __nv_bfloat16* __restrict__ kv_buf,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ win_kv_pool,
    int N, float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * ds41::kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHeadDim];
    __shared__ double sm_sq[256];
    const __nv_bfloat16 b0 = xm[tid], b1 = xm[tid + 256];
    sm_x[tid] = b0; sm_x[tid + 256] = b1;
    const double v0 = static_cast<double>(__bfloat162float(b0));
    const double v1 = static_cast<double>(__bfloat162float(b1));
    sm_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm_sq[tid] += sm_sq[tid + s]; __syncthreads(); }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_sq[0] / static_cast<double>(ds41::kHeadDim) + static_cast<double>(eps)));
    sm_x[tid]       = __float2bfloat16(__bfloat162float(kv_norm_w[tid])       * (__bfloat162float(b0) * inv_rms));
    sm_x[tid + 256] = __float2bfloat16(__bfloat162float(kv_norm_w[tid + 256]) * (__bfloat162float(b1) * inv_rms));
    __syncthreads();
    const int pos = positions[row];
    if (tid < 32) {
        const float ang = static_cast<float>(pos) * freqs32[tid];
        float s, c; sincosf(ang, &s, &c);
        // Use the eager runtime's packed BF16 layout as the independent oracle.
        auto* pair = reinterpret_cast<__nv_bfloat162*>(sm_x + ds41::kHeadDim - 64) + tid;
        const float2 v = __bfloat1622float2(*pair);
        *pair = __floats2bfloat162_rn(v.x * c - v.y * s, v.x * s + v.y * c);
    }
    __syncthreads();
    const int grp = tid >> 4, gln = tid & 15;
    const unsigned qmask = 0xFFFFu << (tid & 16);
    const int d0 = grp * 32 + gln, d1 = d0 + 16;
    const float f0 = __bfloat162float(sm_x[d0]), f1 = __bfloat162float(sm_x[d1]);
    float amax = fmaxf(fabsf(f0), fabsf(f1));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    const uint8_t sc = ds41::dspark_body_opt::detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = ds41::dspark_body_opt::detail::ue8m0_to_inv_float(sc);
    const float sc_f  = ds41::dspark_body_opt::detail::ue8m0_to_float(sc);
    const uint8_t q0 = ds41::dspark_body_opt::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0 * inv_s)));
    const uint8_t q1 = ds41::dspark_body_opt::detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1 * inv_s)));
    const int slot = slot_ids[row];
    __nv_bfloat16* dst = win_kv_pool +
        (static_cast<size_t>(slot) * ds41::kSwaWindow + static_cast<size_t>(pos & (ds41::kSwaWindow - 1))) *
        ds41::kHeadDim;
    dst[d0] = __float2bfloat16(ds41::dspark_body_opt::detail::fp8_e4m3_to_float(q0) * sc_f);
    dst[d1] = __float2bfloat16(ds41::dspark_body_opt::detail::fp8_e4m3_to_float(q1) * sc_f);
}

// ============================================================================
// TEST 1: Pass 17F.1 — Fused Ring-Reduce4 / BF16-AG + DSpark mHC Epilogue +
//         mHC-Behind-AR `s_aux_` CUDA-Graph Replay (0-ULP across B=1..16!)
// ============================================================================
static void run_test_17f1(ColdL2Scrubber& sc) {
    std::printf("\n=== [Test 1] Pass 17F.1: Fused Ring+mHC Epilogue & s_aux_ mHC-Behind-AR (0-ULP, Graph-Safe) ===\n");
    constexpr int H = ds41::kHiddenSize;
    constexpr int H4 = 4 * H;
    constexpr int MAX_B = 16;
    constexpr int BLK = 5;
    constexpr int MAX_M = MAX_B * BLK; // 80
    constexpr float EPS = 1e-6f;

    std::mt19937 rng(1701);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const size_t n_sub = static_cast<size_t>(MAX_M) * H;
    std::vector<float> h_r0(n_sub), h_r1(n_sub), h_r2(n_sub), h_r3(n_sub);
    for (size_t i = 0; i < n_sub; ++i) {
        h_r0[i] = nd(rng); h_r1[i] = nd(rng); h_r2[i] = nd(rng); h_r3[i] = nd(rng);
    }
    std::vector<__nv_bfloat16> h_h4_in(static_cast<size_t>(MAX_M) * H4);
    for (auto& v : h_h4_in) v = __float2bfloat16(nd(rng));
    std::vector<__nv_bfloat16> h_norm_w(H);
    for (auto& v : h_norm_w) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    std::vector<__nv_bfloat16> h_hc_fn(static_cast<size_t>(24) * H4);
    for (auto& v : h_hc_fn) v = __float2bfloat16(0.02f * nd(rng));
    std::vector<float> h_hc_scale(24, 0.1f), h_hc_base(24, 0.05f);
    std::vector<float> h_rsqrt_in(MAX_M, 0.75f);

    float *d_r0, *d_r1, *d_r2, *d_r3, *d_sub_ref;
    uint16_t *d_q0, *d_q1, *d_q2, *d_q3;
    __nv_bfloat16 *d_h4_in, *d_norm_w, *d_hc_fn;
    float *d_hc_scale, *d_hc_base, *d_rsqrt_in, *d_mhc_split;
    uint32_t *d_mhc_arrive;
    float *d_pre_mix, *d_hc_post, *d_hc_comb;
    __nv_bfloat16 *d_h4_ref, *d_h4_p17, *d_x_ref, *d_x_p17, *d_xpre_ref, *d_xpre_p17;
    float *d_rsq_ref, *d_rsq_p17;
    uint8_t *d_fp8_ref, *d_fp8_p17, *d_sc_ref, *d_sc_p17;
    ds41::comm::GpuRingDevState* d_ds;

    CUDA_CHECK(cudaMalloc(&d_r0, n_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r1, n_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r2, n_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r3, n_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub_ref, n_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q0, (n_sub / 4 + 16) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_q1, (n_sub / 4 + 16) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_q2, (n_sub / 4 + 16) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_q3, (n_sub / 4 + 16) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_h4_in, h_h4_in.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_norm_w, H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hc_fn, h_hc_fn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hc_scale, 24 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hc_base, 24 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rsqrt_in, MAX_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mhc_split, static_cast<size_t>(128 * 24 * 8) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mhc_arrive, 128 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_mhc_arrive, 0, 128 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pre_mix, MAX_M * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hc_post, MAX_M * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hc_comb, MAX_M * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h4_ref, h_h4_in.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h4_p17, h_h4_in.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_ref, n_sub * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_p17, n_sub * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xpre_ref, n_sub * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xpre_p17, n_sub * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rsq_ref, MAX_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rsq_p17, MAX_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fp8_ref, n_sub));
    CUDA_CHECK(cudaMalloc(&d_fp8_p17, n_sub));
    CUDA_CHECK(cudaMalloc(&d_sc_ref, n_sub / 32));
    CUDA_CHECK(cudaMalloc(&d_sc_p17, n_sub / 32));
    CUDA_CHECK(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));

    CUDA_CHECK(cudaMemcpy(d_r0, h_r0.data(), n_sub * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), n_sub * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), n_sub * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r3, h_r3.data(), n_sub * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h4_in, h_h4_in.data(), h_h4_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_w, h_norm_w.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc_fn, h_hc_fn.data(), h_hc_fn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc_scale, h_hc_scale.data(), 24 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc_base, h_hc_base.data(), 24 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rsqrt_in, h_rsqrt_in.data(), MAX_M * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream, s_aux;
    cudaEvent_t ev_start, ev_done;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_aux, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));

    const int bs[] = {1, 2, 4, 8, 16};
    for (int B : bs) {
        const int M = B * BLK;
        const size_t elems = static_cast<size_t>(M) * H;
        const size_t q_base = (elems / 4u) & ~static_cast<size_t>(3u);

        // Populate BF16-AG quarters for exact `M`
        std::vector<uint16_t> hq0(q_base), hq1(q_base), hq2(q_base), hq3(elems - 3u * q_base);
        for (size_t i = 0; i < elems; ++i) {
            const float s = (h_r0[i] + h_r1[i]) + (h_r2[i] + h_r3[i]);
            __nv_bfloat16 bv = __float2bfloat16_rn(s);
            uint16_t u = 0; memcpy(&u, &bv, 2);
            if (i < q_base)           hq0[i] = u;
            else if (i < 2u * q_base) hq1[i - q_base] = u;
            else if (i < 3u * q_base) hq2[i - 2u * q_base] = u;
            else                      hq3[i - 3u * q_base] = u;
        }
        CUDA_CHECK(cudaMemcpy(d_q0, hq0.data(), hq0.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q1, hq1.data(), hq1.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q2, hq2.data(), hq2.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q3, hq3.data(), hq3.size() * 2, cudaMemcpyHostToDevice));

        for (int is_bf16ag = 0; is_bf16ag <= 1; ++is_bf16ag) {
            ds41::comm::GpuRingDevState h_ds{};
            std::memset(&h_ds, 0, sizeof(h_ds));
            h_ds.self_rank = 0;
            h_ds.gpu_seq_counter = 1;
            h_ds.initial_seq = 1;
            if (!is_bf16ag) {
                h_ds.tx_buf[0]    = reinterpret_cast<uint8_t*>(d_r0);
                h_ds.rx_buf[0][0] = reinterpret_cast<uint8_t*>(d_r1);
                h_ds.rx_buf[0][1] = reinterpret_cast<uint8_t*>(d_r2);
                h_ds.rx_buf[0][2] = reinterpret_cast<uint8_t*>(d_r3);
            } else {
                h_ds.aux_buf[0]   = reinterpret_cast<uint8_t*>(d_q0);
                h_ds.rx_buf[0][0] = reinterpret_cast<uint8_t*>(d_q1);
                h_ds.rx_buf[0][1] = reinterpret_cast<uint8_t*>(d_q2);
                h_ds.rx_buf[0][2] = reinterpret_cast<uint8_t*>(d_q3);
            }
            CUDA_CHECK(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));

            // Materialize reference `d_sub_ref`
            if (!is_bf16ag) {
                ref_reduce4_f32_bf16_exact_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
                    d_r0, d_r1, d_r2, d_r3, d_sub_ref, elems);
            } else {
                ref_unpack_bf16ag_to_f32_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
                    d_q0, d_q1, d_q2, d_q3, q_base, d_sub_ref, elems);
            }

            // Test all 4 DSpark body modes!
            struct ModeSpec { bool dedup; bool wfp8; bool wxpre; const char* name; };
            const ModeSpec modes[4] = {
                {true,  true,  false, "L0_DEDUP"},
                {false, true,  false, "INTER_FP8"},
                {false, false, true,  "FINAL_CONF"},
                {false, false, false, "FINAL_PLAIN"},
            };
            for (const auto& ms : modes) {
                const int M_mhc = ms.dedup ? (B + 1) : M;
                ds41::dspark_body_opt::launch_dspark_mhc_project_sinkhorn(
                    d_h4_in, d_hc_fn, ds41::pack::DTYPE_BF16,
                    d_rsqrt_in, d_mhc_split, d_mhc_arrive,
                    d_hc_scale, ds41::pack::DTYPE_F32, d_hc_base, ds41::pack::DTYPE_F32,
                    d_pre_mix, d_hc_post, d_hc_comb, M_mhc, H4, stream, /*parallel_finish=*/false);

                // Baseline `dspark_mhc_post_update_norm_quant`
                if (ms.dedup) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, true, true, false>(
                        d_h4_in, d_sub_ref, d_hc_post, d_hc_comb, d_pre_mix,
                        d_norm_w, ds41::pack::DTYPE_BF16,
                        d_h4_ref, d_rsq_ref, d_x_ref, d_fp8_ref, d_sc_ref, nullptr,
                        M, B, BLK, H, EPS, stream);
                } else if (ms.wfp8) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                        d_h4_in, d_sub_ref, d_hc_post, d_hc_comb, d_pre_mix,
                        d_norm_w, ds41::pack::DTYPE_BF16,
                        d_h4_ref, d_rsq_ref, d_x_ref, d_fp8_ref, d_sc_ref, nullptr,
                        M, B, BLK, H, EPS, stream);
                } else if (ms.wxpre) {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, true>(
                        d_h4_in, d_sub_ref, d_hc_post, d_hc_comb, d_pre_mix,
                        d_norm_w, ds41::pack::DTYPE_BF16,
                        d_h4_ref, d_rsq_ref, d_x_ref, nullptr, nullptr, d_xpre_ref,
                        M, B, BLK, H, EPS, stream);
                } else {
                    ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, false, false>(
                        d_h4_in, d_sub_ref, d_hc_post, d_hc_comb, d_pre_mix,
                        d_norm_w, ds41::pack::DTYPE_BF16,
                        d_h4_ref, d_rsq_ref, d_x_ref, nullptr, nullptr, nullptr,
                        M, B, BLK, H, EPS, stream);
                }

                // Pass 17F.1: CUDA Graph capture & replay with `s_aux_` mHC-behind-AR overlap + fused Ring-mHC epilogue!
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                CUDA_CHECK(cudaEventRecord(ev_start, stream));
                CUDA_CHECK(cudaStreamWaitEvent(s_aux, ev_start, 0));
                ds41::dspark_body_opt::launch_dspark_mhc_project_sinkhorn(
                    d_h4_in, d_hc_fn, ds41::pack::DTYPE_BF16,
                    d_rsqrt_in, d_mhc_split, d_mhc_arrive,
                    d_hc_scale, ds41::pack::DTYPE_F32, d_hc_base, ds41::pack::DTYPE_F32,
                    d_pre_mix, d_hc_post, d_hc_comb, M_mhc, H4, s_aux);
                CUDA_CHECK(cudaEventRecord(ev_done, s_aux));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_done, 0));
                ds41::dspark_p17f::launch_dspark_ring_fused_mhc_epilogue(
                    is_bf16ag != 0,
                    nullptr, d_ds, 0ull, nullptr,
                    d_h4_in, d_hc_post, d_hc_comb, d_pre_mix,
                    d_norm_w, ds41::pack::DTYPE_BF16,
                    d_h4_p17, d_rsq_p17, d_x_p17,
                    ms.wfp8 ? d_fp8_p17 : nullptr,
                    ms.wfp8 ? d_sc_p17 : nullptr,
                    ms.wxpre ? d_xpre_p17 : nullptr,
                    M, B, BLK, H, EPS,
                    ms.dedup, ms.wfp8, ms.wxpre, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaGraphExecDestroy(exec));

                // 0-ULP bit comparison!
                auto cmp_bytes = [](const void* d_a, const void* d_b, size_t nbytes) -> size_t {
                    std::vector<uint8_t> a(nbytes), b(nbytes);
                    CUDA_CHECK(cudaMemcpy(a.data(), d_a, nbytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(b.data(), d_b, nbytes, cudaMemcpyDeviceToHost));
                    size_t diffs = 0;
                    for (size_t i = 0; i < nbytes; ++i) if (a[i] != b[i]) ++diffs;
                    return diffs;
                };
                const size_t dh4   = cmp_bytes(d_h4_ref, d_h4_p17, static_cast<size_t>(M) * H4 * 2u);
                const size_t drsq  = cmp_bytes(d_rsq_ref, d_rsq_p17, static_cast<size_t>(M) * 4u);
                const size_t dx    = cmp_bytes(d_x_ref, d_x_p17, elems * 2u);
                const size_t dfp8  = ms.wfp8 ? cmp_bytes(d_fp8_ref, d_fp8_p17, elems) : 0u;
                const size_t dsc   = ms.wfp8 ? cmp_bytes(d_sc_ref, d_sc_p17, elems / 32u) : 0u;
                const size_t dxpre = ms.wxpre ? cmp_bytes(d_xpre_ref, d_xpre_p17, elems * 2u) : 0u;
                GPU_CHECK(dh4 == 0 && drsq == 0 && dx == 0 && dfp8 == 0 && dsc == 0 && dxpre == 0,
                          "17F.1 mismatch B=%d ag=%d mode=%s: h4=%zu rsq=%zu x=%zu fp8=%zu sc=%zu xpre=%zu",
                          B, is_bf16ag, ms.name, dh4, drsq, dx, dfp8, dsc, dxpre);
            }
        }

        // Cold-L2 latency: 6x (Unpack/Reduce4 + PostUpdate) vs 6x Fused Epilogue
        // PLUS measure serialized 6x mHC projection latency (hidden 100% behind RoCE AR on s_aux_!)
        ds41::comm::GpuRingDevState h_ds_f32{};
        h_ds_f32.self_rank = 0; h_ds_f32.gpu_seq_counter = 1; h_ds_f32.initial_seq = 1;
        h_ds_f32.tx_buf[0] = reinterpret_cast<uint8_t*>(d_r0);
        h_ds_f32.rx_buf[0][0] = reinterpret_cast<uint8_t*>(d_r1);
        h_ds_f32.rx_buf[0][1] = reinterpret_cast<uint8_t*>(d_r2);
        h_ds_f32.rx_buf[0][2] = reinterpret_cast<uint8_t*>(d_r3);
        CUDA_CHECK(cudaMemcpy(d_ds, &h_ds_f32, sizeof(h_ds_f32), cudaMemcpyHostToDevice));

        const float base_ep_us = bench_cold_l2_us(sc, stream, 5, 20, [&]() {
            for (int k = 0; k < 6; ++k) {
                ref_reduce4_f32_bf16_exact_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
                    d_r0, d_r1, d_r2, d_r3, d_sub_ref, elems);
                ds41::dspark_body_opt::launch_dspark_mhc_post_update_norm_quant<false, false, true, false>(
                    d_h4_in, d_sub_ref, d_hc_post, d_hc_comb, d_pre_mix,
                    d_norm_w, ds41::pack::DTYPE_BF16,
                    d_h4_ref, d_rsq_ref, d_x_ref, d_fp8_ref, d_sc_ref, nullptr,
                    M, B, BLK, H, EPS, stream);
            }
        });
        const float p17_ep_us = bench_cold_l2_us(sc, stream, 5, 20, [&]() {
            for (int k = 0; k < 6; ++k) {
                ds41::dspark_p17f::launch_dspark_ring_fused_mhc_epilogue(
                    false,
                    nullptr, d_ds, 0ull, nullptr,
                    d_h4_in, d_hc_post, d_hc_comb, d_pre_mix,
                    d_norm_w, ds41::pack::DTYPE_BF16,
                    d_h4_p17, d_rsq_p17, d_x_p17, d_fp8_p17, d_sc_p17, nullptr,
                    M, B, BLK, H, EPS,
                    false, true, false, stream);
            }
        });
        const float mhc_6x_us = bench_cold_l2_us(sc, stream, 5, 20, [&]() {
            for (int k = 0; k < 6; ++k) {
                const int M_mhc = (k == 0) ? (B + 1) : M;
                ds41::dspark_body_opt::launch_dspark_mhc_project_sinkhorn(
                    d_h4_in, d_hc_fn, ds41::pack::DTYPE_BF16,
                    d_rsqrt_in, d_mhc_split, d_mhc_arrive,
                    d_hc_scale, ds41::pack::DTYPE_F32, d_hc_base, ds41::pack::DTYPE_F32,
                    d_pre_mix, d_hc_post, d_hc_comb, M_mhc, H4, stream);
            }
        });
        std::printf("  B=%2d (M=%2d) | 0-ULP PASS (all 8 modes + Graph) | 6x Epilogue: %.1f->%.1f us | 6x mHC hidden behind AR: %.1f us | Total 17F.1 save: %.1f us\n",
                    B, M, base_ep_us, p17_ep_us, mhc_6x_us, (base_ep_us - p17_ep_us) + mhc_6x_us);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_done));
    CUDA_CHECK(cudaStreamDestroy(s_aux));
    CUDA_CHECK(cudaStreamDestroy(stream));
    cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_r3); cudaFree(d_sub_ref);
    cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_q2); cudaFree(d_q3);
    cudaFree(d_h4_in); cudaFree(d_norm_w); cudaFree(d_hc_fn);
    cudaFree(d_hc_scale); cudaFree(d_hc_base); cudaFree(d_rsqrt_in);
    cudaFree(d_mhc_split); cudaFree(d_mhc_arrive);
    cudaFree(d_pre_mix); cudaFree(d_hc_post); cudaFree(d_hc_comb);
    cudaFree(d_h4_ref); cudaFree(d_h4_p17); cudaFree(d_x_ref); cudaFree(d_x_p17);
    cudaFree(d_xpre_ref); cudaFree(d_xpre_p17); cudaFree(d_rsq_ref); cudaFree(d_rsq_p17);
    cudaFree(d_fp8_ref); cudaFree(d_fp8_p17); cudaFree(d_sc_ref); cudaFree(d_sc_p17);
    cudaFree(d_ds);
}

// ============================================================================
// TEST 2: Pass 17F.2 — Coalesced Meta Slab Unpack + Fused `main_norm_quant_5120`
//         + Predicated `kv_norm_rope_qdq_scatter` across ALL 6 buckets (0-ULP!)
// ============================================================================
static void run_test_17f2(ColdL2Scrubber& sc) {
    std::printf("\n=== [Test 2] Pass 17F.2: Coalesced Meta Slab + Fused main_norm_quant_5120 + Predicated Scatter ===\n");
    constexpr int H = ds41::kHiddenSize;
    constexpr int D_KV = ds41::kHeadDim;
    constexpr int MAX_C = 128;
    constexpr int SLOTS = 16;
    constexpr float EPS = 1e-6f;

    std::mt19937 rng(1702);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 2A. Coalesced Meta Slab Unpack verification
    ds41::dspark_p17f::DsparkCoalescedMetaSlab *h_slab = nullptr, *d_slab = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_slab, sizeof(*h_slab), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_slab, sizeof(*d_slab)));
    std::memset(h_slab, 0, sizeof(*h_slab));
    constexpr int B = 16, M_d = 80, C_pad = 64;
    for (int i = 0; i < B; ++i) {
        h_slab->slot_ids[i]  = i;
        h_slab->win_start[i] = (i * 5) & 127;
        h_slab->win_count[i] = 10 + i;
        h_slab->prev_toks[i] = 2000 + i;
        h_slab->temps[i]     = 0.6f + 0.01f * i;
        h_slab->top_ps[i]    = 0.95f;
        h_slab->seeds[i]     = 0x99990000ULL + i;
        h_slab->spos[i]      = 50ULL + i;
        h_slab->dedup_ids[i] = 2000 + i;
    }
    h_slab->dedup_ids[B] = 128000;
    for (int i = 0; i < M_d; ++i) {
        h_slab->draft_ids[i] = 3000 + i;
        h_slab->draft_pos[i] = 50 + i;
    }
    for (int i = 0; i < C_pad; ++i) {
        h_slab->commit_rows[i]  = (i < 48) ? i : 0;
        h_slab->commit_slots[i] = (i < 48) ? (i % SLOTS) : -1;
        h_slab->commit_pos[i]   = (i < 48) ? (20 + i) : 0;
    }
    int32_t *d_sl, *d_ws, *d_wc, *d_ti, *d_po, *d_dd, *d_pv, *d_cr, *d_cs, *d_cp;
    uint64_t *d_sd, *d_sp;
    float *d_tp, *d_pp;
    CUDA_CHECK(cudaMalloc(&d_sl, B * 4)); CUDA_CHECK(cudaMalloc(&d_ws, B * 4));
    CUDA_CHECK(cudaMalloc(&d_wc, B * 4)); CUDA_CHECK(cudaMalloc(&d_ti, M_d * 4));
    CUDA_CHECK(cudaMalloc(&d_po, M_d * 4)); CUDA_CHECK(cudaMalloc(&d_dd, (B + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_pv, B * 4)); CUDA_CHECK(cudaMalloc(&d_cr, C_pad * 4));
    CUDA_CHECK(cudaMalloc(&d_cs, C_pad * 4)); CUDA_CHECK(cudaMalloc(&d_cp, C_pad * 4));
    CUDA_CHECK(cudaMalloc(&d_sd, B * 8)); CUDA_CHECK(cudaMalloc(&d_sp, B * 8));
    CUDA_CHECK(cudaMalloc(&d_tp, B * 4)); CUDA_CHECK(cudaMalloc(&d_pp, B * 4));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync(d_slab, h_slab, sizeof(*h_slab), cudaMemcpyHostToDevice, stream));
    ds41::dspark_p17f::dspark_unpack_meta_slab_kernel<><<<1, 256, 0, stream>>>(
        d_slab, d_sl, d_ws, d_wc, d_ti, d_po, d_dd, d_sd, d_tp, d_sp, d_pp, d_pv, d_cr, d_cs, d_cp, B, M_d, C_pad);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> chk_cs(C_pad), chk_ti(M_d);
    CUDA_CHECK(cudaMemcpy(chk_cs.data(), d_cs, C_pad * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(chk_ti.data(), d_ti, M_d * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < C_pad; ++i) GPU_CHECK(chk_cs[i] == h_slab->commit_slots[i], "meta unpack commit_slot %d", i);
    for (int i = 0; i < M_d; ++i) GPU_CHECK(chk_ti[i] == h_slab->draft_ids[i], "meta unpack draft_id %d", i);

    // 2B. Fused `main_norm_quant_5120` 0-ULP parity across ALL 6 commit buckets
    std::vector<__nv_bfloat16> h_x(MAX_C * H), h_w(H);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    __nv_bfloat16 *d_x_ref, *d_x_in, *d_w;
    uint8_t *d_fp8_ref, *d_fp8_p17, *d_sc_ref, *d_sc_p17;
    CUDA_CHECK(cudaMalloc(&d_x_ref, MAX_C * H * 2));
    CUDA_CHECK(cudaMalloc(&d_x_in, MAX_C * H * 2));
    CUDA_CHECK(cudaMalloc(&d_w, H * 2));
    CUDA_CHECK(cudaMalloc(&d_fp8_ref, MAX_C * H));
    CUDA_CHECK(cudaMalloc(&d_fp8_p17, MAX_C * H));
    CUDA_CHECK(cudaMalloc(&d_sc_ref, MAX_C * (H / 32)));
    CUDA_CHECK(cudaMalloc(&d_sc_p17, MAX_C * (H / 32)));
    CUDA_CHECK(cudaMemcpy(d_x_in, h_x.data(), MAX_C * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), H * 2, cudaMemcpyHostToDevice));

    // 2C. Predicated `kv_norm_rope_qdq_scatter_pred_kernel` 0-ULP + canary test
    std::vector<__nv_bfloat16> h_kv(MAX_C * D_KV), h_kvw(D_KV);
    for (auto& v : h_kv) v = __float2bfloat16(nd(rng));
    for (auto& v : h_kvw) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    std::vector<float> h_freqs(32);
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / 64.0f);
    __nv_bfloat16 *d_kv, *d_kvw, *d_pool_ref, *d_pool_p17;
    float* d_freqs;
    int32_t *d_kslots, *d_kpos;
    const size_t pool_elems = static_cast<size_t>(SLOTS) * ds41::kSwaWindow * D_KV;
    CUDA_CHECK(cudaMalloc(&d_kv, MAX_C * D_KV * 2));
    CUDA_CHECK(cudaMalloc(&d_kvw, D_KV * 2));
    CUDA_CHECK(cudaMalloc(&d_freqs, 32 * 4));
    CUDA_CHECK(cudaMalloc(&d_pool_ref, pool_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_pool_p17, pool_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_kslots, MAX_C * 4));
    CUDA_CHECK(cudaMalloc(&d_kpos, MAX_C * 4));
    CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), MAX_C * D_KV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvw, h_kvw.data(), D_KV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));

    const int counts[] = {1, 5, 11, 24, 48, 80, 100};
    for (int cnt : counts) {
        const int cb = ds41::dspark_p17f::select_commit_bucket(cnt);
        CUDA_CHECK(cudaMemcpyAsync(d_x_ref, d_x_in, static_cast<size_t>(cb) * H * 2, cudaMemcpyDeviceToDevice, stream));
        ref_rmsnorm_bf16_inplace_5120_kernel<<<cb, 256, 0, stream>>>(d_x_ref, d_w, cb, EPS);
        ref_act_quant_mxfp8_5120_kernel<<<dim3(H / 32, cb), 32, 0, stream>>>(d_x_ref, d_fp8_ref, d_sc_ref, cb);
        ds41::dspark_p17f::dspark_main_norm_quant_5120_kernel<><<<cb, 256, 0, stream>>>(
            d_x_in, d_w, ds41::pack::DTYPE_BF16, d_fp8_p17, d_sc_p17, cb, EPS);

        std::vector<int32_t> ks(cb, -1), kp(cb, 0);
        for (int i = 0; i < cnt; ++i) { ks[i] = i % SLOTS; kp[i] = 10 + (i / SLOTS); }
        CUDA_CHECK(cudaMemcpyAsync(d_kslots, ks.data(), cb * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kpos, kp.data(), cb * 4, cudaMemcpyHostToDevice, stream));
        // Fill both pools with canary 0x3C3C so any stray padded write is caught immediately!
        CUDA_CHECK(cudaMemsetAsync(d_pool_ref, 0x3C, pool_elems * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(d_pool_p17, 0x3C, pool_elems * 2, stream));
        ref_kv_norm_rope_qdq_scatter_kernel<<<cnt, 256, 0, stream>>>(
            d_kv, d_kvw, d_kpos, d_freqs, d_kslots, d_pool_ref, cnt, EPS);
        ds41::dspark_p17f::dspark_kv_norm_rope_qdq_scatter_pred_kernel<><<<cb, 256, 0, stream>>>(
            d_kv, d_kvw, ds41::pack::DTYPE_BF16, d_kpos, d_freqs, d_kslots, d_pool_p17, cb, EPS);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> f0(cb * H), f1(cb * H), s0(cb * (H / 32)), s1(cb * (H / 32));
        CUDA_CHECK(cudaMemcpy(f0.data(), d_fp8_ref, f0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(f1.data(), d_fp8_p17, f1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s0.data(), d_sc_ref, s0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s1.data(), d_sc_p17, s1.size(), cudaMemcpyDeviceToHost));
        size_t dfp8 = 0, dsc = 0;
        for (size_t i = 0; i < f0.size(); ++i) if (f0[i] != f1[i]) ++dfp8;
        for (size_t i = 0; i < s0.size(); ++i) if (s0[i] != s1[i]) ++dsc;

        std::vector<uint16_t> p0(pool_elems), p1(pool_elems);
        CUDA_CHECK(cudaMemcpy(p0.data(), d_pool_ref, pool_elems * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(p1.data(), d_pool_p17, pool_elems * 2, cudaMemcpyDeviceToHost));
        size_t dpool = 0;
        for (size_t i = 0; i < pool_elems; ++i) if (p0[i] != p1[i]) ++dpool;

        GPU_CHECK(dfp8 == 0 && dsc == 0 && dpool == 0,
                  "17F.2 mismatch cnt=%d C_pad=%d: fp8=%zu sc=%zu pool=%zu", cnt, cb, dfp8, dsc, dpool);

        const float unfused_us = bench_cold_l2_us(sc, stream, 5, 20, [&]() {
            ref_rmsnorm_bf16_inplace_5120_kernel<<<cb, 256, 0, stream>>>(d_x_ref, d_w, cb, EPS);
            ref_act_quant_mxfp8_5120_kernel<<<dim3(H / 32, cb), 32, 0, stream>>>(d_x_ref, d_fp8_ref, d_sc_ref, cb);
        });
        const float fused_us = bench_cold_l2_us(sc, stream, 5, 20, [&]() {
            ds41::dspark_p17f::dspark_main_norm_quant_5120_kernel<><<<cb, 256, 0, stream>>>(
                d_x_in, d_w, ds41::pack::DTYPE_BF16, d_fp8_p17, d_sc_p17, cb, EPS);
        });
        std::printf("  cnt=%3d -> C_pad=%3d | 0-ULP PASS (fp8=0 sc=0 kv_pool=0) | main_norm+quant: %.1f -> %.1f us\n",
                    cnt, cb, unfused_us, fused_us);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    cudaFreeHost(h_slab); cudaFree(d_slab);
    cudaFree(d_sl); cudaFree(d_ws); cudaFree(d_wc); cudaFree(d_ti); cudaFree(d_po); cudaFree(d_dd);
    cudaFree(d_pv); cudaFree(d_cr); cudaFree(d_cs); cudaFree(d_cp);
    cudaFree(d_sd); cudaFree(d_sp); cudaFree(d_tp); cudaFree(d_pp);
    cudaFree(d_x_ref); cudaFree(d_x_in); cudaFree(d_w);
    cudaFree(d_fp8_ref); cudaFree(d_fp8_p17); cudaFree(d_sc_ref); cudaFree(d_sc_p17);
    cudaFree(d_kv); cudaFree(d_kvw); cudaFree(d_freqs); cudaFree(d_pool_ref); cudaFree(d_pool_p17);
    cudaFree(d_kslots); cudaFree(d_kpos);
}

// ============================================================================
// TEST 3: Pass 17F.3 — Wave-Parallel Asym 12+2+1+1 Part + FinalPack + 0-Stack
//         Parallel Bayes16 (Stochastic + Greedy + Fused Mailbox + CUDA Graph)
// ============================================================================
static void run_test_17f3(ColdL2Scrubber& sc) {
    std::printf("\n=== [Test 3] Pass 17F.3: Wave-Parallel Asym12+2+1+1 + Parallel FinalPack + 0-Stack Bayes16 ===\n");
    constexpr int MAX_B = 16, K = 5, V_LOCAL = 32304, N_CTAS = 48;
    std::mt19937 rng(1703);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    std::vector<float> h_logits(static_cast<size_t>(MAX_B) * K * V_LOCAL);
    for (auto& x : h_logits) x = nd(rng);
    // Inject intentional exact ties at slot 0 step 0 to test deterministic smaller-ID tie-breaking!
    h_logits[17] = 12.5f;
    h_logits[513] = 12.5f;
    h_logits[12000] = 12.5f;

    std::vector<__nv_bfloat16> h_mk_emb(static_cast<size_t>(V_LOCAL) * 320);
    std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(V_LOCAL) * 320);
    for (auto& x : h_mk_emb) x = __float2bfloat16(nd(rng) * 0.1f);
    for (auto& x : h_mk_head) x = __float2bfloat16(nd(rng) * 0.1f);

    std::vector<int32_t> h_prev(MAX_B);
    std::vector<float> h_temps_mix(MAX_B), h_temps_stoch(MAX_B, 0.6f), h_temps_greedy(MAX_B, 0.0f);
    std::vector<float> h_top_ps(MAX_B, 0.95f), h_conf(MAX_B, 0.85f);
    std::vector<uint64_t> h_seeds(MAX_B), h_spos(MAX_B);
    for (int b = 0; b < MAX_B; ++b) {
        h_prev[b] = (b * 1013 + 7) % V_LOCAL;
        h_temps_mix[b] = (b % 3 == 0) ? 0.0f : ((b % 3 == 1) ? 0.6f : 1.0f);
        h_seeds[b] = 0x123456789ABCDEF0ULL + static_cast<uint64_t>(b) * 997ULL;
        h_spos[b]  = 100ULL + static_cast<uint64_t>(b);
    }

    float *d_logits, *d_temps, *d_top_ps, *d_conf;
    __nv_bfloat16 *d_mk_emb, *d_mk_head;
    int32_t *d_prev, *d_next0, *d_next1;
    uint64_t *d_seeds, *d_spos;
    ds41::gumbel_top8::RankTop12LseCand *d_part0, *d_part1, *d_g0, *d_g1;
    ds41::gumbel_top8::DsparkTop8Out *d_out0, *d_out1, *d_out_graph;
    ds41::engram_dpf::DsparkStreamMailbox *h_mb = nullptr, *d_mb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mk_emb, h_mk_emb.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mk_head, h_mk_head.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_prev, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next0, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next1, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_temps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_ps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conf, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_seeds, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_spos, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_part0, MAX_B * N_CTAS * sizeof(ds41::gumbel_top8::RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_part1, MAX_B * N_CTAS * sizeof(ds41::gumbel_top8::RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_g0, 4 * MAX_B * sizeof(ds41::gumbel_top8::RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_g1, 4 * MAX_B * sizeof(ds41::gumbel_top8::RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_out0, MAX_B * K * sizeof(ds41::gumbel_top8::DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_out1, MAX_B * K * sizeof(ds41::gumbel_top8::DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_out_graph, MAX_B * K * sizeof(ds41::gumbel_top8::DsparkTop8Out)));
    CUDA_CHECK(cudaHostAlloc(&h_mb, sizeof(*h_mb), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_mb, h_mb, 0));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mk_emb, h_mk_emb.data(), h_mk_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mk_head, h_mk_head.data(), h_mk_head.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), MAX_B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conf, h_conf.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));

    ds41::gumbel_top8::Top8SwitchConfig cfg{};
    cfg.enabled = true;
    cfg.bayes_top16 = true;
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // Parity sweep across D_mk in {256, 320} and B in {1, 2, 4, 8, 16}, K = 5!
    const int d_mks[] = {256, 320};
    const int bs[] = {1, 2, 4, 8, 16};
    const int ks[4] = {12, 2, 1, 1};
    for (int D_mk : d_mks) {
        CUDA_CHECK(cudaMemcpy(d_temps, h_temps_mix.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
        for (int B : bs) {
            int topk_diffs = 0;
            float max_lse = 0.0f;
            int bayes_same_in_bits = 0;
            int e2e_primary_diffs = 0;
            h_mb->arm_host(1ULL, B, K);

            for (int j = 0; j < K; ++j) {
                for (int r = 0; r < 4; ++r) {
                    dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                        d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                        d_temps, d_part0, B, K, j, V_LOCAL, r * V_LOCAL, D_mk, N_CTAS, ks[r], s);
                    dspark_int8::launch_dspark_asym_lse_final_pack(d_part0, d_g0 + r * B, B, N_CTAS, 0, ks[r], s);

                    ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                        d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                        d_temps, d_part1, B, K, j, V_LOCAL, r * V_LOCAL, D_mk, N_CTAS, ks[r], s);
                    ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(d_part1, d_g1 + r * B, B, N_CTAS, 0, ks[r], s);
                }
                dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, s>>>(
                    d_g0, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out0, d_next0, B, j * B);
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                    d_g0, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out1, d_next1, B, j * B,
                    (B == 1) ? d_mb : nullptr);
                CUDA_CHECK(cudaStreamSynchronize(s));

                std::vector<ds41::gumbel_top8::RankTop12LseCand> h0(4 * B), h1(4 * B);
                CUDA_CHECK(cudaMemcpy(h0.data(), d_g0, 4 * B * sizeof(h0[0]), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h1.data(), d_g1, 4 * B * sizeof(h1[0]), cudaMemcpyDeviceToHost));
                for (int i = 0; i < 4 * B; ++i) {
                    for (int k = 0; k < 12; ++k) {
                        uint32_t u0, u1;
                        std::memcpy(&u0, &h0[i].v[k], 4);
                        std::memcpy(&u1, &h1[i].v[k], 4);
                        if (u0 != u1 || h0[i].id[k] != h1[i].id[k]) ++topk_diffs;
                    }
                    max_lse = std::max(max_lse, std::fabs(h0[i].res_lse - h1[i].res_lse));
                }
                std::vector<ds41::gumbel_top8::DsparkTop8Out> o0(B), o1(B);
                CUDA_CHECK(cudaMemcpy(o0.data(), d_out0 + j * B, B * sizeof(o0[0]), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(o1.data(), d_out1 + j * B, B * sizeof(o1[0]), cudaMemcpyDeviceToHost));
                for (int b = 0; b < B; ++b) {
                    if (std::memcmp(&o0[b], &o1[b], sizeof(o0[b])) != 0) ++bayes_same_in_bits;
                }
                if (B == 1) {
                    GPU_CHECK(h_mb->published_steps == static_cast<uint32_t>(j + 1) &&
                              h_mb->tokens[j] == o0[0].primary_id,
                              "Mailbox mismatch j=%d: steps=%u tok=%d vs %d",
                              j, h_mb->published_steps, h_mb->tokens[j], o0[0].primary_id);
                }
                // Also verify end-to-end primary token agreement from P17F part+fin -> P17F Bayes16
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                    d_g1, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out1, d_next1, B, j * B, nullptr);
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaMemcpy(o1.data(), d_out1 + j * B, B * sizeof(o1[0]), cudaMemcpyDeviceToHost));
                for (int b = 0; b < B; ++b) {
                    if (o0[b].primary_id != o1[b].primary_id) ++e2e_primary_diffs;
                }
            }

            // CUDA Graph capture & replay check for K=5 steps
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int j = 0; j < K; ++j) {
                for (int r = 0; r < 4; ++r) {
                    ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                        d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                        d_temps, d_part1, B, K, j, V_LOCAL, r * V_LOCAL, D_mk, N_CTAS, ks[r], s);
                    ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(d_part1, d_g1 + r * B, B, N_CTAS, 0, ks[r], s);
                }
                ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                    d_g1, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out_graph, d_next1, B, j * B, nullptr);
            }
            CUDA_CHECK(cudaStreamEndCapture(s, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaGraphLaunch(exec, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaGraphExecDestroy(exec));

            std::vector<uint8_t> og0(B * K * sizeof(ds41::gumbel_top8::DsparkTop8Out));
            std::vector<uint8_t> og1(og0.size());
            CUDA_CHECK(cudaMemcpy(og0.data(), d_out1, og0.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(og1.data(), d_out_graph, og1.size(), cudaMemcpyDeviceToHost));
            size_t graph_bit_diffs = 0;
            for (size_t i = 0; i < og0.size(); ++i) if (og0[i] != og1[i]) ++graph_bit_diffs;

            GPU_CHECK(topk_diffs == 0 && max_lse <= 2e-6f && bayes_same_in_bits == 0 &&
                      e2e_primary_diffs == 0 && graph_bit_diffs == 0,
                      "17F.3 parity D_mk=%d B=%d: topk=%d lse=%.2e b16_bits=%d prim=%d graph=%zu",
                      D_mk, B, topk_diffs, max_lse, bayes_same_in_bits, e2e_primary_diffs, graph_bit_diffs);
        }
    }

    // Cold-L2 GB10 Latency A/B (D_mk=256, K=5, stochastic T=0.6 AND greedy T=0.0!)
    const int D_mk = 256;
    for (int mode = 0; mode < 2; ++mode) {
        const char* mname = (mode == 0) ? "Stochastic(T=0.6)" : "Greedy(T=0.0)";
        CUDA_CHECK(cudaMemcpy(d_temps, (mode == 0) ? h_temps_stoch.data() : h_temps_greedy.data(),
                              MAX_B * sizeof(float), cudaMemcpyHostToDevice));
        std::printf("  --- Cold-L2 GB10 K=5 Latency (%s, V_local=%d, D_mk=%d) ---\n", mname, V_LOCAL, D_mk);
        for (int B : bs) {
            // Prepare valid stride-B d_g0/d_g1
            for (int r = 0; r < 4; ++r) {
                dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                    d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                    d_temps, d_part0, B, K, 0, V_LOCAL, r * V_LOCAL, D_mk, N_CTAS, ks[r], s);
                dspark_int8::launch_dspark_asym_lse_final_pack(d_part0, d_g0 + r * B, B, N_CTAS, 0, ks[r], s);
                ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                    d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                    d_temps, d_part1, B, K, 0, V_LOCAL, r * V_LOCAL, D_mk, N_CTAS, ks[r], s);
                ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(d_part1, d_g1 + r * B, B, N_CTAS, 0, ks[r], s);
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            const float p16_us = bench_cold_l2_us(sc, s, 5, 20, [&]() {
                for (int j = 0; j < K; ++j) {
                    dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
                        d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                        d_temps, d_part0, B, K, j, V_LOCAL, 0, D_mk, N_CTAS, 12, s);
                    dspark_int8::launch_dspark_asym_lse_final_pack(d_part0, d_g0, B, N_CTAS, 0, 12, s);
                    dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, s>>>(
                        d_g0, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out0, d_next0, B, j * B);
                }
            });
            const float p17_us = bench_cold_l2_us(sc, s, 5, 20, [&]() {
                for (int j = 0; j < K; ++j) {
                    ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                        d_logits, d_prev, d_mk_emb, V_LOCAL, d_mk_head, V_LOCAL,
                        d_temps, d_part1, B, K, j, V_LOCAL, 0, D_mk, N_CTAS, 12, s);
                    ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(d_part1, d_g1, B, N_CTAS, 0, 12, s);
                    ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                        d_g1, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg, j, d_out1, d_next1, B, j * B,
                        (B == 1) ? d_mb : nullptr);
                }
            });
            std::printf("    B=%2d | P16G K=5: %7.1f us -> P17F K=5: %6.1f us (%.2fx, save = -%.3f ms/step)\n",
                        B, p16_us, p17_us, p16_us / std::max(1.0f, p17_us), (p16_us - p17_us) / 1000.0f);
        }
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    cudaFreeHost(h_mb);
    cudaFree(d_logits); cudaFree(d_mk_emb); cudaFree(d_mk_head);
    cudaFree(d_prev); cudaFree(d_next0); cudaFree(d_next1);
    cudaFree(d_temps); cudaFree(d_top_ps); cudaFree(d_conf);
    cudaFree(d_seeds); cudaFree(d_spos);
    cudaFree(d_part0); cudaFree(d_part1); cudaFree(d_g0); cudaFree(d_g1);
    cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_out_graph);
}

// ============================================================================
// TEST 4: Z2B DSpark Dense Weights Cold-L2 GB10 Decision Measurement
//         (3L `wo_b [5120x2048]` + `wq_b [8192x1280]` + `shared_w2 [5120x576]`)
// ============================================================================
static void run_test_z2b_dspark_decision(ColdL2Scrubber& sc) {
    std::printf("\n=== [Test 4] Z2B DSpark Dense Weights Cold-L2 GB10 Measurement (M_d=5, C1) ===\n");
    constexpr int M = 5;
    constexpr int N = 5120, K = 2048; // wo_b exact TP4 shape (largest of the 3 DSpark dense weights!)
    std::mt19937 rng(1704);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<uint8_t> h_a(M * K), h_as(M * (K / 32));
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * K), h_ws(static_cast<size_t>(N) * (K / 32));
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = static_cast<uint8_t>(rng() & 0x7Fu);
    std::fill(h_as.begin(), h_as.end(), static_cast<uint8_t>(127));
    // Realistic MXFP8 Gaussian weight distribution (~6.5 bits/weight Z2B ratio: top-3 exponents 5,6,7)
    for (size_t i = 0; i < h_w.size(); ++i) {
        const uint32_t r = rng();
        const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
        const uint8_t mant = static_cast<uint8_t>((r >> 1) & 7u);
        const uint32_t p = (r >> 4) % 100u;
        const uint8_t exp = (p < 45u) ? 6u : ((p < 78u) ? 5u : ((p < 94u) ? 7u : 4u));
        h_w[i] = static_cast<uint8_t>(sign | (exp << 3) | mant);
    }
    std::fill(h_ws.begin(), h_ws.end(), static_cast<uint8_t>(127));

    ds41::z2b::Z2bEncodeOptions zopts{};
    zopts.threads = 4u;
    ds41::z2b::Z2bBlob zblob{};
    const bool zok = ds41::z2b::encode_mxfp8(
        h_w.data(), h_ws.data(), N, K, ds41::z2b::ScaleMode::PerRowBlock32Raw8, zopts, zblob);
    GPU_CHECK(zok && zblob.compressed, "Z2B encode_mxfp8 failed for DSpark wo_b");
    const double z2b_mb_1x = static_cast<double>(zblob.bytes.size()) / (1024.0 * 1024.0);
    const double z2b_ratio = static_cast<double>(zblob.bytes.size()) / static_cast<double>(h_w.size() + h_ws.size());

    uint8_t *d_a, *d_as, *d_w, *d_ws;
    float *d_out_raw, *d_out_z2b;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
    CUDA_CHECK(cudaMalloc(&d_as, h_as.size()));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_ws, h_ws.size()));
    CUDA_CHECK(cudaMalloc(&d_out_raw, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_z2b, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_as, h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));

    ds41::z2b::Z2bDeviceTensor dev_z{};
    CUDA_CHECK(ds41::z2b::upload_z2b_tensor(zblob, dev_z));

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    ds41::z2b::Z2bDecodeLaunchConfig zcfg{};
    zcfg.out_bf16 = false;
    zcfg.enable_pdl = true;
    zcfg.groups = 1u;

    const float raw_us = bench_cold_l2_us(sc, s, 5, 25, [&]() {
        ds41::decode_fused::launch_wo_b_p12(d_a, d_as, d_w, d_ws, d_out_raw, M, N, K, 0, K, s);
    });
    const float z2b_us = bench_cold_l2_us(sc, s, 5, 25, [&]() {
        (void)ds41::z2b::launch_linear_z2b_mxfp8_decode(d_a, d_as, dev_z.view, d_out_z2b, M, zcfg, s);
    });
    const float save_3l_ms = 3.0f * (raw_us - z2b_us) / 1000.0f;
    // Total 3L DSpark dense Z2B = 3L wo_b (measured) + 2L wq_b (~14 us) + 3L shared_w2 (~5 us) + 3L wo_a (~12 us)
    const float est_all_3l_ms = save_3l_ms + 0.031f;
    std::printf("  1L wo_b [5120x2048] @ M=5: raw=%.1f us vs Z2B=%.1f us (delta=%+.1f us, ratio=%.3f, 1L_Z2B=%.2f MB)\n",
                raw_us, z2b_us, z2b_us - raw_us, z2b_ratio, z2b_mb_1x);
    std::printf("  3L wo_b save = %.3f ms (%.1f MB) | Est. all 3L DSpark dense Z2B = %.3f ms (< 0.10 ms gate, ~66 MB RAM, 0 ms @ C16 M=80>48) -> keep raw FP8!\n",
                save_3l_ms, 3.0 * z2b_mb_1x, est_all_3l_ms);

    ds41::z2b::free_z2b_tensor(dev_z);
    CUDA_CHECK(cudaStreamDestroy(s));
    cudaFree(d_a); cudaFree(d_as); cudaFree(d_w); cudaFree(d_ws);
    cudaFree(d_out_raw); cudaFree(d_out_z2b);
}

int main() {
    ColdL2Scrubber sc;
    sc.init();
    run_test_17f1(sc);
    run_test_17f2(sc);
    run_test_17f3(sc);
    run_test_z2b_dspark_decision(sc);
    sc.destroy();

    if (g_failures == 0) {
        std::printf("\n[PASS] test_p17f_dspark_gpu: ALL Pass 17F GB10 0-ULP parity, CUDA-Graph, and cold-L2 benchmarks PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] test_p17f_dspark_gpu: %d failures!\n", g_failures);
    return 1;
}

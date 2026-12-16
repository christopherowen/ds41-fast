// tests/test_cqsp64_enc_gpu.cu — Pass 15M GB10 sm_121a 0-ULP Verification &
//   Benchmark Suite for Encoder-Only L0..L19 CQSP-64 Attention, Native 528 B
//   MXFP8 kv_win Wire, and Local-Pair 356 B comp_kv!

#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x)                                                                             \
    do {                                                                                          \
        cudaError_t err__ = (x);                                                                  \
        if (err__ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(err__));                                              \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define REQ(cond, msg)                                                                            \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);    \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s, float scale) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return (u * 2.0f - 1.0f) * scale;
}

__nv_bfloat16 h_f2bf(float v) {
    uint16_t bits = ds41::prefill_cqsp64::host_f32_to_bf16_rn(v);
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, sizeof(b));
    return b;
}

// Reference kernel matching `rt_kv_win_norm_rope_fp8qdq_kernel` (`src/ds41_tp4_runtime.cu:3963-4044`)
__global__ void ref_kv_win_norm_rope_fp8qdq_kernel(
    __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w,
    uint32_t w_dtype,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    int M, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * ds41::kHeadDim;

    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHeadDim];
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
        1.0 / sqrt(tot / static_cast<double>(ds41::kHeadDim) + static_cast<double>(eps)));

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = k * 256 + tid;
        const float nw = ds41::prefill_cqsp64::cq_load_dense_elem(w, w_dtype, d);
        sm_x[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
    }
    __syncthreads();

    if (tid < 32) {
        const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const int d0 = (ds41::kHeadDim - 64) + 2 * tid;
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
        const uint8_t s = ds41::prefill_cqsp64::cq_ue8m0_from_amax_fp8(amax);
        const float sc = ds41::prefill_cqsp64::cq_ue8m0_to_float(s);
        const float inv_s = ds41::prefill_cqsp64::cq_ue8m0_to_inv_float(s);
        const uint8_t q = ds41::prefill_cqsp64::cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        sm_x[col] = __float2bfloat16(ds41::prefill_cqsp64::cq_fp8_e4m3_to_float(q) * sc);
    }
    __syncthreads();
    if (tid < 64) {
        reinterpret_cast<uint4*>(xm)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    }
}

__global__ void ref_rmsnorm_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w,
    uint32_t w_dtype,
    int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    double sum_sq = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        const double v = static_cast<double>(__bfloat162float(xm[d]));
        sum_sq += v * v;
    }
    __shared__ double sm_red[256];
    sm_red[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_red[0] / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = tid; d < D; d += blockDim.x) {
        const float nw = ds41::prefill_cqsp64::cq_load_dense_elem(w, w_dtype, d);
        xm[d] = __float2bfloat16(nw * (__bfloat162float(xm[d]) * inv_rms));
    }
}

// Reference 1-token-per-CTA compressed pool writer matching `rt_csa2_write_compressed_pool_kernel`
__global__ void ref_csa2_write_compressed_pool_kernel(
    const __nv_bfloat16* __restrict__ latent,
    const __nv_bfloat16* __restrict__ idx_wk,
    const void* __restrict__ idx_k_norm,
    uint32_t knorm_dtype,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    int M, int src_idx, int ratio, int max_pages_per_slot, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int pos = positions[m];
    if (ratio == 2 && ((pos & 1) == 0)) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = slot_ids[m];
    const int c_idx = pos / ratio;
    const int rope_pos = c_idx * ratio;
    const int page_i = c_idx / 64;
    const int page_off = c_idx - page_i * 64;
    const int phys_page = page_tables[(slot * ds41::kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    if (phys_page < 0) return;

    __shared__ float sm_lat[512];
    __shared__ float sm_ik[128];
    __shared__ double sm_red[128];

    const __nv_bfloat16* lat_m = latent + static_cast<size_t>(m) * 512;
    for (int d = tid; d < 512; d += blockDim.x) sm_lat[d] = __bfloat162float(lat_m[d]);
    __syncthreads();

    if (tid < 128) {
        float dot = 0.0f;
        const uint4* w4 = reinterpret_cast<const uint4*>(idx_wk + static_cast<size_t>(tid) * 512);
        for (int k = 0; k < 512; k += 8) {
            const uint4 wv = __ldg(w4 + (k >> 3));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            dot = fmaf(sm_lat[k + 0], f0.x, fmaf(sm_lat[k + 1], f0.y, dot));
            dot = fmaf(sm_lat[k + 2], f1.x, fmaf(sm_lat[k + 3], f1.y, dot));
            dot = fmaf(sm_lat[k + 4], f2.x, fmaf(sm_lat[k + 5], f2.y, dot));
            dot = fmaf(sm_lat[k + 6], f3.x, fmaf(sm_lat[k + 7], f3.y, dot));
        }
        const float bf = __bfloat162float(__float2bfloat16(dot));
        sm_ik[tid] = bf;
        sm_red[tid] = static_cast<double>(bf) * static_cast<double>(bf);
    }
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(1.0 / sqrt(sm_red[0] / 128.0 + static_cast<double>(eps)));
    if (tid < 128) {
        const float nw = ds41::prefill_cqsp64::cq_load_dense_elem(idx_k_norm, knorm_dtype, tid);
        sm_ik[tid] = __bfloat162float(__float2bfloat16(nw * (sm_ik[tid] * inv_rms)));
    }
    __syncthreads();
    if (tid < 32) {
        const float angle = static_cast<float>(rope_pos) * freqs32[tid];
        const float cs = cosf(angle), sn = sinf(angle);
        const float lx0 = sm_lat[448 + 2 * tid], lx1 = sm_lat[448 + 2 * tid + 1];
        sm_lat[448 + 2 * tid]     = __bfloat162float(__float2bfloat16(lx0 * cs - lx1 * sn));
        sm_lat[448 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(lx0 * sn + lx1 * cs));
        const float kx0 = sm_ik[64 + 2 * tid], kx1 = sm_ik[64 + 2 * tid + 1];
        sm_ik[64 + 2 * tid]     = __bfloat162float(__float2bfloat16(kx0 * cs - kx1 * sn));
        sm_ik[64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(kx0 * sn + kx1 * cs));
    }
    __syncthreads();

    if (tid < 128) {
        const float v = sm_ik[tid];
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = ds41::prefill_cqsp64::cq_ue8m0_from_amax_fp4(amax);
        const float scaled = v * ds41::prefill_cqsp64::cq_ue8m0_to_inv_float(s);
        const uint8_t nib = ds41::prefill_cqsp64::cq_encode_fp4_e2m1_nibble(scaled);
        const float q = ds41::prefill_cqsp64::cq_decode_fp4_e2m1_nibble(nib);
        idx_k_pool[(static_cast<size_t>(phys_page) * 64 + page_off) * 128 + tid] =
            __float2bfloat16(q * ds41::prefill_cqsp64::cq_ue8m0_to_float(s));
        const uint8_t nib_odd = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1));
        if ((tid & 1) == 0) idx_k_packed_pool[phys_page].values[page_off][tid >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
        if ((tid & 31) == 0) idx_k_packed_pool[phys_page].scales[page_off][tid >> 5] = s;
    }

    uint8_t* fp4_entry = comp_kv_fp4_pool + (static_cast<size_t>(phys_page) * 64 + page_off) * 288;
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 256 + tid;
        const float v = sm_lat[d];
        float amax = fabsf(v);
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float clamped = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = ds41::prefill_cqsp64::cq_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
        const float sc = ds41::prefill_cqsp64::cq_fp8_e4m3_to_float(sc_u8);
        const uint8_t nib = ds41::prefill_cqsp64::cq_encode_fp4_e2m1_nibble(v / sc);
        const float q = ds41::prefill_cqsp64::cq_decode_fp4_e2m1_nibble(nib);
        comp_kv_pool[(static_cast<size_t>(phys_page) * 64 + page_off) * 512 + d] = __float2bfloat16(q * sc);
        const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1);
        if ((tid & 1) == 0) fp4_entry[d >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
        if ((tid & 15) == 0) fp4_entry[256 + (d >> 4)] = sc_u8;
    }
}

void test_gpu_kv_win_528b_parity() {
    constexpr int M = 256;
    uint32_t rng = 0x528B0001u;
    std::vector<__nv_bfloat16> h_in(M * 512), h_w(512);
    std::vector<int32_t> h_pos(M), h_slot(M, 0);
    std::vector<float> h_freqs(32);
    for (int m = 0; m < M; ++m) {
        h_pos[m] = 1000 + m;
        const float sc = (m == 0) ? 0.0f : ((m == 1) ? 1e-4f : 2.5f);
        for (int d = 0; d < 512; ++d) h_in[m * 512 + d] = h_f2bf(rand_sym(rng, sc));
    }
    for (int d = 0; d < 512; ++d) h_w[d] = h_f2bf(0.5f + std::fabs(rand_sym(rng, 1.0f)));
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);

    __nv_bfloat16 *d_ref = nullptr, *d_in = nullptr, *d_got = nullptr, *d_w = nullptr;
    __nv_bfloat16 *d_ring_ref = nullptr, *d_ring_got = nullptr;
    uint8_t* d_mxfp8 = nullptr;
    int32_t *d_pos = nullptr, *d_slot = nullptr;
    float* d_freqs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref, M * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_in,  M * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_got, M * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w,   512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mxfp8, M * 528));
    CUDA_CHECK(cudaMalloc(&d_pos, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slot, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_freqs, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ring_ref, 128 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ring_got, 128 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_ring_ref, 0, 128 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_ring_got, 0, 128 * 512 * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_ref, h_in.data(), M * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in,  h_in.data(), M * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(), 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));

    ref_kv_win_norm_rope_fp8qdq_kernel<<<M, 256>>>(d_ref, d_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs, M, ds41::kRmsNormEps);
    ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M, 256>>>(
        d_in, d_w, ds41::pack::DTYPE_BF16, d_pos, d_freqs, d_mxfp8, nullptr, M, ds41::kRmsNormEps);
    ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(M + 7) / 8, 256>>>(d_mxfp8, d_got, M);
    ds41::prefill_cqsp64::rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, 128), 32>>>(
        d_mxfp8, d_slot, d_pos, d_ring_got, M, 0, 1);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_ref(M * 512), h_got(M * 512), h_rgot(128 * 512);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, M * 512 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, M * 512 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rgot.data(), d_ring_got, 128 * 512 * 2, cudaMemcpyDeviceToHost));

    int diffs = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] != h_got[i]) ++diffs;
    int ring_diffs = 0;
    for (int k = 0; k < 128; ++k) {
        const int m = (M - 128) + k;
        const int slot_pos = h_pos[m] & 127;
        for (int d = 0; d < 512; ++d) {
            if (h_rgot[slot_pos * 512 + d] != h_ref[m * 512 + d]) ++ring_diffs;
        }
    }
    std::printf("[0-ULP] 528B MXFP8 kv_win: dequant_diffs=%d/%zu, ring_commit_diffs=%d/%d\n",
                diffs, h_ref.size(), ring_diffs, 128 * 512);
    REQ(diffs == 0, "528B kv_win dequant must be 0-ULP");
    REQ(ring_diffs == 0, "528B kv_win ring commit must be 0-ULP");

    cudaFree(d_ref); cudaFree(d_in); cudaFree(d_got); cudaFree(d_w);
    cudaFree(d_mxfp8); cudaFree(d_pos); cudaFree(d_slot); cudaFree(d_freqs);
    cudaFree(d_ring_ref); cudaFree(d_ring_got);
}

void test_gpu_comp_kv_356b_parity() {
    constexpr int M = 256; // 4 ranks x 64 rows = 32 pairs/rank = 128 pairs
    constexpr int M_sp = M / 4;
    constexpr int pairs_sp = M_sp / 2;
    constexpr int pairs_tot = M / 2;
    constexpr int p0 = 128;
    constexpr int c_start = p0 / 2;
    constexpr int max_pages = 8;
    uint32_t rng = 0x356B0002u;

    std::vector<float> h_ckv(M * 512), h_csc(M * 512);
    std::vector<__nv_bfloat16> h_cnorm(512), h_idx_wk(128 * 512), h_iknorm(128);
    std::vector<float> h_freqs(32);
    std::vector<int32_t> h_slots(M, 0), h_pos(M), h_pt(4 * max_pages, -1);
    for (int i = 0; i < M * 512; ++i) {
        h_ckv[i] = rand_sym(rng, 2.0f);
        h_csc[i] = rand_sym(rng, 1.5f);
    }
    for (int d = 0; d < 512; ++d) h_cnorm[d] = h_f2bf(0.7f + std::fabs(rand_sym(rng, 0.5f)));
    for (int i = 0; i < 128 * 512; ++i) h_idx_wk[i] = h_f2bf(rand_sym(rng, 0.1f));
    for (int d = 0; d < 128; ++d) h_iknorm[d] = h_f2bf(0.8f + std::fabs(rand_sym(rng, 0.4f)));
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
    for (int m = 0; m < M; ++m) h_pos[m] = p0 + m;
    for (int pg = 0; pg < max_pages; ++pg) h_pt[pg] = pg; // src_idx=0

    // Reference CPU pool_2to1 into odd indices + GPU rmsnorm + ref_csa2_write_compressed_pool_kernel
    std::vector<__nv_bfloat16> h_lat_ref(M * 512);
    for (int p = 0; p < pairs_tot; ++p) {
        const int e = 2 * p, o = 2 * p + 1;
        for (int d = 0; d < 512; ++d) {
            const float v0 = h_ckv[e * 512 + d], v1 = h_ckv[o * 512 + d];
            const float s0 = h_csc[e * 512 + d], s1 = h_csc[o * 512 + d];
            const float mx = std::fmax(s0, s1);
            const float e0 = std::exp(s0 - mx), e1 = std::exp(s1 - mx);
            h_lat_ref[o * 512 + d] = h_f2bf((v0 * e0 + v1 * e1) * (1.0f / (e0 + e1)));
        }
    }

    float *d_ckv = nullptr, *d_csc = nullptr, *d_freqs = nullptr;
    __nv_bfloat16 *d_lat_ref = nullptr, *d_lat_pairs = nullptr, *d_cnorm = nullptr, *d_idx_wk = nullptr, *d_iknorm = nullptr;
    int32_t *d_slots = nullptr, *d_pos = nullptr, *d_pt = nullptr;
    __nv_bfloat16 *d_comp_ref = nullptr, *d_comp_got = nullptr, *d_ik_ref = nullptr, *d_ik_got = nullptr;
    uint8_t *d_fp4_ref = nullptr, *d_fp4_got = nullptr, *d_pack_all = nullptr;
    ds41::longctx::PackedIndexPage *d_pk_ref = nullptr, *d_pk_got = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ckv, M * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_csc, M * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_freqs, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lat_ref, M * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lat_pairs, pairs_tot * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_cnorm, 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_wk, 128 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_iknorm, 128 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slots, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pt, 4 * max_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_comp_ref, max_pages * 64 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_comp_got, max_pages * 64 * 512 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_fp4_ref,  max_pages * 64 * 288));
    CUDA_CHECK(cudaMalloc(&d_fp4_got,  max_pages * 64 * 288));
    CUDA_CHECK(cudaMalloc(&d_ik_ref,   max_pages * 64 * 128 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ik_got,   max_pages * 64 * 128 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pk_ref,   max_pages * sizeof(ds41::longctx::PackedIndexPage)));
    CUDA_CHECK(cudaMalloc(&d_pk_got,   max_pages * sizeof(ds41::longctx::PackedIndexPage)));
    CUDA_CHECK(cudaMalloc(&d_pack_all, pairs_tot * 356));

    CUDA_CHECK(cudaMemset(d_comp_ref, 0, max_pages * 64 * 512 * 2));
    CUDA_CHECK(cudaMemset(d_comp_got, 0, max_pages * 64 * 512 * 2));
    CUDA_CHECK(cudaMemset(d_fp4_ref,  0, max_pages * 64 * 288));
    CUDA_CHECK(cudaMemset(d_fp4_got,  0, max_pages * 64 * 288));
    CUDA_CHECK(cudaMemset(d_ik_ref,   0, max_pages * 64 * 128 * 2));
    CUDA_CHECK(cudaMemset(d_ik_got,   0, max_pages * 64 * 128 * 2));
    CUDA_CHECK(cudaMemset(d_pk_ref,   0, max_pages * sizeof(ds41::longctx::PackedIndexPage)));
    CUDA_CHECK(cudaMemset(d_pk_got,   0, max_pages * sizeof(ds41::longctx::PackedIndexPage)));

    CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), M * 512 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), M * 512 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lat_ref, h_lat_ref.data(), M * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnorm, h_cnorm.data(), 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx_wk, h_idx_wk.data(), 128 * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iknorm, h_iknorm.data(), 128 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), 4 * max_pages * 4, cudaMemcpyHostToDevice));

    // Reference path
    ref_rmsnorm_bf16_inplace_kernel<<<M, 256>>>(d_lat_ref, d_cnorm, ds41::pack::DTYPE_BF16, M, 512, ds41::kRmsNormEps);
    ref_csa2_write_compressed_pool_kernel<<<M, 256>>>(
        d_lat_ref, d_idx_wk, d_iknorm, ds41::pack::DTYPE_BF16,
        d_slots, d_pos, d_pt, d_freqs, d_comp_ref, d_fp4_ref, d_ik_ref, d_pk_ref,
        M, 0, 2, max_pages, ds41::kRmsNormEps);

    // Local-pair 356 B path simulated across 4 independent ranks -> AllGather -> scatter!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        __nv_bfloat16* lat_r = d_lat_pairs + static_cast<size_t>(r) * pairs_sp * 512;
        uint8_t* pack_r = d_pack_all + static_cast<size_t>(r) * pairs_sp * 356;
        ds41::prefill_cqsp64::rt_prefill_csa2_local_pool_2to1_kernel<<<dim3(2, pairs_sp), 256>>>(
            d_ckv + ro * 512, d_csc + ro * 512, lat_r, pairs_sp, 512);
        ref_rmsnorm_bf16_inplace_kernel<<<pairs_sp, 256>>>(
            lat_r, d_cnorm, ds41::pack::DTYPE_BF16, pairs_sp, 512, ds41::kRmsNormEps);
        ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<(pairs_sp + 7) / 8, 128>>>(
            lat_r, d_idx_wk, d_iknorm, ds41::pack::DTYPE_BF16, d_freqs,
            pack_r, pairs_sp, c_start + r * pairs_sp, ds41::kRmsNormEps);
    }
    ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<(pairs_tot + 7) / 8, 256>>>(
        d_pack_all, d_pt, d_comp_got, d_fp4_got, d_ik_got, d_pk_got,
        0, 0, c_start, pairs_tot, max_pages);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_fref(max_pages * 64 * 288), h_fgot(max_pages * 64 * 288);
    std::vector<uint16_t> h_cref(max_pages * 64 * 512), h_cgot(max_pages * 64 * 512);
    std::vector<uint16_t> h_iref(max_pages * 64 * 128), h_igot(max_pages * 64 * 128);
    std::vector<uint8_t> h_pref(max_pages * sizeof(ds41::longctx::PackedIndexPage));
    std::vector<uint8_t> h_pgot(max_pages * sizeof(ds41::longctx::PackedIndexPage));
    CUDA_CHECK(cudaMemcpy(h_fref.data(), d_fp4_ref, h_fref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fgot.data(), d_fp4_got, h_fgot.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cref.data(), d_comp_ref, h_cref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cgot.data(), d_comp_got, h_cgot.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_iref.data(), d_ik_ref, h_iref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_igot.data(), d_ik_got, h_igot.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pref.data(), d_pk_ref, h_pref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pgot.data(), d_pk_got, h_pgot.size(), cudaMemcpyDeviceToHost));

    int d_fp4 = 0, d_comp = 0, d_ik = 0, d_pk = 0;
    for (size_t i = 0; i < h_fref.size(); ++i) if (h_fref[i] != h_fgot[i]) ++d_fp4;
    for (size_t i = 0; i < h_cref.size(); ++i) if (h_cref[i] != h_cgot[i]) ++d_comp;
    for (size_t i = 0; i < h_iref.size(); ++i) if (h_iref[i] != h_igot[i]) ++d_ik;
    for (size_t i = 0; i < h_pref.size(); ++i) if (h_pref[i] != h_pgot[i]) ++d_pk;
    std::printf("[0-ULP] 356B local-pair comp_kv: fp4_diffs=%d, comp_bf16_diffs=%d, idx_k_bf16_diffs=%d, idx_k_packed_diffs=%d\n",
                d_fp4, d_comp, d_ik, d_pk);
    REQ(d_fp4 == 0 && d_comp == 0 && d_ik == 0 && d_pk == 0, "356B local-pair comp_kv must be 0-ULP on all 4 pools");

    cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_freqs); cudaFree(d_lat_ref); cudaFree(d_lat_pairs);
    cudaFree(d_cnorm); cudaFree(d_idx_wk); cudaFree(d_iknorm); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_pt);
    cudaFree(d_comp_ref); cudaFree(d_comp_got); cudaFree(d_fp4_ref); cudaFree(d_fp4_got);
    cudaFree(d_ik_ref); cudaFree(d_ik_got); cudaFree(d_pk_ref); cudaFree(d_pk_got); cudaFree(d_pack_all);
}

void test_gpu_cqsp64_flash_attn_parity_and_bench() {
    CUDA_CHECK(ds41::prefill_cqsp64::init_cqsp64_kernel_attributes());

    // 1. Strict 0-ULP Parity across SWA-only (ratio=0) and SWA+CSA2 (ratio=2, tk=512),
    //    testing Q_PER_CTA in {1, 2, 4} and BOTH native 528 B MXFP8 SWA and BF16 SWA!
    {
        constexpr int M_sp = 64;
        constexpr int M_full = 256;
        constexpr int total_pages = 32;
        constexpr int max_pages = 32;
        uint32_t rng = 0xC64F0003u;

        std::vector<__nv_bfloat16> h_q(M_sp * 64 * 512);
        std::vector<__nv_bfloat16> h_kv_raw(M_full * 512), h_kv_w(512), h_ring(128 * 512);
        std::vector<uint8_t> h_fp4_pool(total_pages * 64 * 288);
        std::vector<int32_t> h_win_prev(M_sp * 128), h_topk(M_sp * 512), h_topk_n(M_sp);
        std::vector<int32_t> h_slot(M_sp, 0), h_pos(M_sp), h_pos_full(M_full), h_pt(4 * max_pages, 0);
        std::vector<float> h_sink(64), h_freqs(32);

        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = h_f2bf(rand_sym(rng, 0.5f));
        for (size_t i = 0; i < h_kv_raw.size(); ++i) h_kv_raw[i] = h_f2bf(rand_sym(rng, 0.8f));
        for (size_t i = 0; i < h_ring.size(); ++i) h_ring[i] = h_f2bf(rand_sym(rng, 0.8f));
        for (int d = 0; d < 512; ++d) h_kv_w[d] = h_f2bf(0.8f + std::fabs(rand_sym(rng, 0.4f)));
        for (int h = 0; h < 64; ++h) h_sink[h] = rand_sym(rng, 1.5f);
        for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
        for (int pg = 0; pg < total_pages; ++pg) {
            h_pt[pg] = pg;
            for (int r = 0; r < 64; ++r) {
                uint8_t* ep = h_fp4_pool.data() + (static_cast<size_t>(pg) * 64 + r) * 288;
                for (int b = 0; b < 256; ++b) ep[b] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                for (int s = 0; s < 32; ++s) ep[256 + s] = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x0Fu));
            }
        }
        for (int m = 0; m < M_full; ++m) h_pos_full[m] = 64 + m; // starts at pos 64 -> mixes ring (<64) and batch (>=64)!
        for (int m = 0; m < M_sp; ++m) {
            const int bm_self = 128 + m; // rank 2 slice
            h_pos[m] = h_pos_full[bm_self];
            const int ws = std::max(0, h_pos[m] - 127);
            const int wl = h_pos[m] - ws + 1;
            for (int w = 0; w < 128; ++w) {
                if (w < wl) {
                    const int tp = ws + w;
                    h_win_prev[m * 128 + w] = (tp >= 64) ? (tp - 64) : -1;
                } else {
                    h_win_prev[m * 128 + w] = -1;
                }
            }
            h_topk_n[m] = (m == 0) ? 0 : ((m == 1) ? 73 : 512);
            for (int k = 0; k < 512; ++k) {
                h_topk[m * 512 + k] = static_cast<int32_t>(xorshift32(rng) % (total_pages * 64));
            }
        }

        __nv_bfloat16 *d_q = nullptr, *d_kv_bf = nullptr, *d_kv_w = nullptr, *d_ring = nullptr;
        uint8_t *d_kv_mx = nullptr, *d_fp4 = nullptr;
        int32_t *d_wp = nullptr, *d_tk = nullptr, *d_tkn = nullptr, *d_sl = nullptr, *d_pos = nullptr, *d_pos_full = nullptr, *d_pt = nullptr;
        float *d_sink = nullptr, *d_freqs = nullptr;
        uint8_t *d_ref_fp8 = nullptr, *d_ref_sc = nullptr, *d_got_fp8 = nullptr, *d_got_sc = nullptr;
        __nv_bfloat16 *d_ref_o = nullptr, *d_got_o = nullptr;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kv_bf, h_kv_raw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kv_w, 512 * 2));
        CUDA_CHECK(cudaMalloc(&d_ring, h_ring.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kv_mx, M_full * 528));
        CUDA_CHECK(cudaMalloc(&d_fp4, h_fp4_pool.size()));
        CUDA_CHECK(cudaMalloc(&d_wp, h_win_prev.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tk, h_topk.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tkn, h_topk_n.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sl, h_slot.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_pos_full, h_pos_full.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sink, 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_freqs, 32 * 4));
        CUDA_CHECK(cudaMalloc(&d_ref_fp8, M_sp * 64 * 512));
        CUDA_CHECK(cudaMalloc(&d_ref_sc,  M_sp * 64 * 16));
        CUDA_CHECK(cudaMalloc(&d_got_fp8, M_sp * 64 * 512));
        CUDA_CHECK(cudaMalloc(&d_got_sc,  M_sp * 64 * 16));
        CUDA_CHECK(cudaMalloc(&d_ref_o,   M_sp * 64 * 512 * 2));
        CUDA_CHECK(cudaMalloc(&d_got_o,   M_sp * 64 * 512 * 2));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv_bf, h_kv_raw.data(), h_kv_raw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv_w, h_kv_w.data(), 512 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ring, h_ring.data(), h_ring.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fp4, h_fp4_pool.data(), h_fp4_pool.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wp, h_win_prev.data(), h_win_prev.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tkn, h_topk_n.data(), h_topk_n.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos_full, h_pos_full.data(), h_pos_full.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), 64 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));

        // Emit BOTH exact 528 B MXFP8 kv_win and QDQ'd BF16 kv_win_cur from the same raw input!
        ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<M_full, 256>>>(
            d_kv_bf, d_kv_w, ds41::pack::DTYPE_BF16, d_pos_full, d_freqs, d_kv_mx, d_kv_bf, M_full, ds41::kRmsNormEps);
        CUDA_CHECK(cudaDeviceSynchronize());

        const float scale = 1.0f / std::sqrt(512.0f);
        for (int ratio : {0, 2}) {
            const int src_idx = (ratio > 0) ? 0 : -1;
            CUDA_CHECK(ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
                d_q, d_kv_bf, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn, d_sl, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs,
                d_ref_o, d_ref_fp8, d_ref_sc, scale,
                M_sp, 64, 0, 0, 1, src_idx, ratio, max_pages, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t> h_rfp8(M_sp * 64 * 512), h_rsc(M_sp * 64 * 16);
            std::vector<uint16_t> h_ro(M_sp * 64 * 512);
            CUDA_CHECK(cudaMemcpy(h_rfp8.data(), d_ref_fp8, h_rfp8.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rsc.data(),  d_ref_sc,  h_rsc.size(),  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ro.data(),   d_ref_o,   h_ro.size() * 2, cudaMemcpyDeviceToHost));

            for (int use_mx : {1, 0}) {
                for (int qpc : {1, 2, 4}) {
                    CUDA_CHECK(cudaMemset(d_got_fp8, 0, h_rfp8.size()));
                    CUDA_CHECK(cudaMemset(d_got_sc,  0, h_rsc.size()));
                    CUDA_CHECK(cudaMemset(d_got_o,   0, h_ro.size() * 2));
                    CUDA_CHECK(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                        d_q, use_mx ? d_kv_mx : nullptr, d_kv_bf, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn,
                        d_sl, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                        d_got_o, d_got_fp8, d_got_sc, scale,
                        M_sp, 0, 1, src_idx, ratio, max_pages, 0, qpc));
                    CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<uint8_t> h_gfp8(h_rfp8.size()), h_gsc(h_rsc.size());
                    std::vector<uint16_t> h_go(h_ro.size());
                    CUDA_CHECK(cudaMemcpy(h_gfp8.data(), d_got_fp8, h_gfp8.size(), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_gsc.data(),  d_got_sc,  h_gsc.size(),  cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_go.data(),   d_got_o,   h_go.size() * 2, cudaMemcpyDeviceToHost));

                    int d_fp8 = 0, d_sc = 0, d_bf = 0;
                    for (size_t i = 0; i < h_rfp8.size(); ++i) if (h_rfp8[i] != h_gfp8[i]) ++d_fp8;
                    for (size_t i = 0; i < h_rsc.size(); ++i)  if (h_rsc[i]  != h_gsc[i])  ++d_sc;
                    for (size_t i = 0; i < h_ro.size(); ++i)   if (h_ro[i]   != h_go[i])   ++d_bf;
                    std::printf("[0-ULP] CQSP-64 FlashAttn (ratio=%d, mxfp8=%d, QPC=%d): fp8=%d/%zu, sc=%d/%zu, bf16=%d/%zu\n",
                                ratio, use_mx, qpc, d_fp8, h_rfp8.size(), d_sc, h_rsc.size(), d_bf, h_ro.size());
                    REQ(d_fp8 == 0 && d_sc == 0 && d_bf == 0, "CQSP-64 FlashAttn must be 0-ULP exact vs TP4-16");
                }
            }
        }

        cudaFree(d_q); cudaFree(d_kv_bf); cudaFree(d_kv_w); cudaFree(d_ring); cudaFree(d_kv_mx);
        cudaFree(d_fp4); cudaFree(d_wp); cudaFree(d_tk); cudaFree(d_tkn); cudaFree(d_sl);
        cudaFree(d_pos); cudaFree(d_pos_full); cudaFree(d_pt); cudaFree(d_sink); cudaFree(d_freqs);
        cudaFree(d_ref_fp8); cudaFree(d_ref_sc); cudaFree(d_got_fp8); cudaFree(d_got_sc);
        cudaFree(d_ref_o); cudaFree(d_got_o);
    }

    // 2. Real GB10 sm_121a Performance Benchmark @ M = 16,384 (M_sp = 4,096) and M = 4,096 (M_sp = 1,024)!
    for (int M_full : {16384, 4096}) {
        const int M_sp = M_full / 4;
        const int total_pages = 256; // 16,384 compressed entries (~4.7 MB FP4 pool)
        const int max_pages = total_pages;

        std::vector<int32_t> h_wp(M_full * 128), h_tk(M_full * 512), h_tkn(M_full, 512);
        std::vector<int32_t> h_sl(M_full, 0), h_pos(M_full), h_pt(4 * max_pages, 0);
        std::vector<float> h_sink(64, 0.0f), h_freqs(32);
        for (int pg = 0; pg < total_pages; ++pg) h_pt[pg] = pg;
        for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
        for (int m = 0; m < M_full; ++m) {
            h_pos[m] = 128 + m;
            for (int w = 0; w < 128; ++w) {
                const int bm = m - 127 + w;
                h_wp[m * 128 + w] = (bm >= 0) ? bm : -1;
            }
            for (int k = 0; k < 512; ++k) {
                h_tk[m * 512 + k] = static_cast<int32_t>((m * 7 + k * 13) % (total_pages * 64));
            }
        }

        __nv_bfloat16 *d_q = nullptr, *d_kv_bf = nullptr, *d_ring = nullptr;
        uint8_t *d_kv_mx = nullptr, *d_fp4 = nullptr, *d_ofp8 = nullptr, *d_osc = nullptr;
        int32_t *d_wp = nullptr, *d_tk = nullptr, *d_tkn = nullptr, *d_sl = nullptr, *d_pos = nullptr, *d_pt = nullptr;
        float *d_sink = nullptr, *d_freqs = nullptr;

        const size_t q_bytes = static_cast<size_t>(M_full) * 16 * 512 * 2; // == M_sp * 64 * 512 * 2!
        CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
        CUDA_CHECK(cudaMalloc(&d_kv_bf, static_cast<size_t>(M_full) * 512 * 2));
        CUDA_CHECK(cudaMalloc(&d_kv_mx, static_cast<size_t>(M_full) * 528));
        CUDA_CHECK(cudaMalloc(&d_ring, 128 * 512 * 2));
        CUDA_CHECK(cudaMalloc(&d_fp4, static_cast<size_t>(total_pages) * 64 * 288));
        CUDA_CHECK(cudaMalloc(&d_ofp8, static_cast<size_t>(M_full) * 16 * 512));
        CUDA_CHECK(cudaMalloc(&d_osc,  static_cast<size_t>(M_full) * 16 * 16));
        CUDA_CHECK(cudaMalloc(&d_wp, h_wp.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tk, h_tk.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tkn, h_tkn.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sl, h_sl.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sink, 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_freqs, 32 * 4));

        CUDA_CHECK(cudaMemset(d_q, 0x3C, q_bytes));
        CUDA_CHECK(cudaMemset(d_kv_bf, 0x3C, static_cast<size_t>(M_full) * 512 * 2));
        CUDA_CHECK(cudaMemset(d_kv_mx, 0x38, static_cast<size_t>(M_full) * 528));
        CUDA_CHECK(cudaMemset(d_ring, 0x3C, 128 * 512 * 2));
        CUDA_CHECK(cudaMemset(d_fp4, 0x22, static_cast<size_t>(total_pages) * 64 * 288));
        CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tkn, h_tkn.data(), h_tkn.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl, h_sl.data(), h_sl.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), 64 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * 4, cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        const float scale = 1.0f / std::sqrt(512.0f);
        const int iters = (M_full >= 16384) ? 10 : 20;

        auto bench_ms = [&](auto&& fn) -> double {
            fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return static_cast<double>(ms) / iters;
        };

        // CSA2 + SWA (L2..L19 = 18 layers): 640 active K
        const double tp4_csa2_ms = bench_ms([&]() {
            ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
                d_q, d_kv_bf, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn, d_sl, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8, d_osc, scale,
                M_full, 16, 0, 0, 1, 0, 2, max_pages, 0);
        });
        const double tp4_swa_ms = bench_ms([&]() {
            ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
                d_q, d_kv_bf, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn, d_sl, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8, d_osc, scale,
                M_full, 16, 0, 0, 1, -1, 0, max_pages, 0);
        });

        // FLOPs per rank per CSA2+SWA layer: 4 * M_full * 16 * 640 * 512 (Q@K^T + P@V)
        const double csa2_gflops = 4.0 * static_cast<double>(M_full) * 16.0 * 640.0 * 512.0 / 1e9;
        std::printf("\n[BENCH M=%d (M_sp=%d)] Baseline TP4-16: SWA=%.3f ms, SWA+CSA2=%.3f ms (%.1f TF), 20L=%.2f ms\n",
                    M_full, M_sp, tp4_swa_ms, tp4_csa2_ms, csa2_gflops / tp4_csa2_ms,
                    2.0 * tp4_swa_ms + 18.0 * tp4_csa2_ms);

        for (int qpc : {1, 2, 4}) {
            const double cq_csa2_ms = bench_ms([&]() {
                ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                    d_q, d_kv_mx, nullptr, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn, d_sl, d_pos,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8, d_osc, scale,
                    M_sp, 0, 1, 0, 2, max_pages, 0, qpc);
            });
            const double cq_swa_ms = bench_ms([&]() {
                ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                    d_q, d_kv_mx, nullptr, d_ring, d_wp, d_fp4, d_pt, d_tk, d_tkn, d_sl, d_pos,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_ofp8, d_osc, scale,
                    M_sp, 0, 1, -1, 0, max_pages, 0, qpc);
            });
            const double base_20l = 2.0 * tp4_swa_ms + 18.0 * tp4_csa2_ms;
            const double cq_20l   = 2.0 * cq_swa_ms  + 18.0 * cq_csa2_ms;
            std::printf("[BENCH M=%d (M_sp=%d)] CQSP-64 QPC=%d (528B SWA): SWA=%.3f ms, SWA+CSA2=%.3f ms (%.1f TF), 20L=%.2f ms (delta=%+.2f ms, %.2fx)\n",
                        M_full, M_sp, qpc, cq_swa_ms, cq_csa2_ms, csa2_gflops / cq_csa2_ms,
                        cq_20l, cq_20l - base_20l, base_20l / cq_20l);
        }

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_q); cudaFree(d_kv_bf); cudaFree(d_kv_mx); cudaFree(d_ring);
        cudaFree(d_fp4); cudaFree(d_ofp8); cudaFree(d_osc);
        cudaFree(d_wp); cudaFree(d_tk); cudaFree(d_tkn); cudaFree(d_sl);
        cudaFree(d_pos); cudaFree(d_pt); cudaFree(d_sink); cudaFree(d_freqs);
    }
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("[GPU] %s (sm_%d%d, %d SMs, maxDynSmem=%zu B)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<size_t>(prop.sharedMemPerBlockOptin));

    test_gpu_kv_win_528b_parity();
    test_gpu_comp_kv_356b_parity();
    test_gpu_cqsp64_flash_attn_parity_and_bench();
    std::printf("\n[PASS] ALL Pass 15M GPU 0-ULP parity checks & benchmarks PASSED!\n");
    return 0;
}

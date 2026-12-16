// ============================================================================
// tests/bench_gb10_dspark_graph.cu — Live GB10 CUDA-Graphed 3-Layer DSpark
//                                    (mtp.0/1/2, block=5) + Rank-256 Int8 SVD Head!
//
// Compares on REAL Blackwell GB10 silicon (spark-01):
//  1. Eager 3-layer DSpark + Full BF16 LM Head (331 MB/rank)
//  2. CUDA-Graphed 3-layer DSpark + Full BF16 LM Head
//  3. CUDA-Graphed 3-layer DSpark + Breakthrough #3 Rank-256 Int8 SVD Head (12.2 MB/rank)!
// ============================================================================

#include "ds41_config.h"
#include "kernels/ds41_mxfp4_moe.cu"
#include "kernels/ds41_mhc_norm.cu"
#include "kernels/ds41_dense_fp8.cu"
#include "kernels/ds41_drafter_svd_head.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

__global__ void quant_z_k(const float* z, int8_t* zq, float* zsc, int R) {
    int m = blockIdx.x, tid = threadIdx.x;
    __shared__ float sm[256];
    float v = (tid < R) ? fabsf(z[size_t(m) * R + tid]) : 0.0f;
    sm[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]); __syncthreads(); }
    float sc = fmaxf(sm[0], 1e-6f) / 127.0f;
    if (tid == 0) zsc[m] = sc;
    if (tid < R) zq[size_t(m) * R + tid] = int8_t(max(-127, min(127, __float2int_rn(z[size_t(m) * R + tid] / sc))));
}

__global__ void full_head_tiled_m5_k(
    const float* __restrict__ h,              // [5, H=5120]
    const __nv_bfloat16* __restrict__ head_w, // [V_rank=32320, H=5120]
    float* __restrict__ out,                  // [5, V_rank]
    int H, int V_rank
) {
    // Tiled across M=5 so each 331 MB BF16 weight row is read ONCE for all 5 draft tokens!
    const int v = blockIdx.x * blockDim.y + threadIdx.y;
    if (v >= V_rank) return;
    const int lane = threadIdx.x;
    const uint2* wv = reinterpret_cast<const uint2*>(head_w + size_t(v) * H);
    const int n4 = H >> 2;
    float acc[5] = {0, 0, 0, 0, 0};
    for (int i = lane; i < n4; i += 32) {
        uint2 raw = __ldg(wv + i);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            float4 x = __ldg(reinterpret_cast<const float4*>(h + size_t(m) * H) + i);
            acc[m] = fmaf(x.x, f0.x, fmaf(x.y, f0.y, fmaf(x.z, f1.x, fmaf(x.w, f1.y, acc[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
        if (lane == 0) out[size_t(m) * V_rank + v] = acc[m];
    }
}

__global__ void thrash_l2_k(const uint4* junk, size_t n, uint32_t* sink) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x, st = gridDim.x * blockDim.x;
    uint32_t a = 0;
    for (; i < n; i += st) { uint4 v = junk[i]; a ^= v.x ^ v.y; }
    if (a == 0xCAFEBABEu) atomicXor(sink, a);
}

int main() {
    // DSpark mtp.0/1/2: 3 layers, block=5, 128 experts top-3 (avg ~10 unique experts/layer across 5 draft tokens)
    const int M = 5, H = 5120, I_rank = 576, U_exp = 10, V_rank = 32320, R = 256, K_cand = 128;

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    float *d_x, *d_xn, *d_act, *d_dn, *d_z, *d_zsc, *d_usc, *d_approx, *d_exact, *d_full;
    __nv_bfloat16 *d_nw, *d_head_w;
    __half *d_Vt;
    int8_t *d_zq, *d_Uq;
    int32_t *d_ae, *d_offs, *d_rows, *d_cands;
    uint8_t *d_w1, *d_w3, *d_w2, *d_s1b, *d_s3b, *d_s2b;
    uint32_t *d_s1o, *d_s3o, *d_s2o, *d_sink;
    uint4 *d_thrash;

    const size_t n_exp_total = 3 * U_exp; // 3 distinct layers × 10 unique experts = 30 expert slices (~134 MB!)
    const size_t s1_row = 2 + (H / 32 + 7) / 8;
    const size_t s2_row = 2 + (I_rank / 32 + 7) / 8;

    auto zalloc = [](auto** p, size_t b) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), b)); CUDA_CHECK(cudaMemset(*p, 0, b)); };
    zalloc(&d_x, M * H * 4); zalloc(&d_xn, M * H * 4); zalloc(&d_nw, H * 2);
    zalloc(&d_act, U_exp * I_rank * 4); zalloc(&d_dn, U_exp * H * 4);
    zalloc(&d_w1, n_exp_total * I_rank * (H / 2)); zalloc(&d_w3, n_exp_total * I_rank * (H / 2));
    zalloc(&d_w2, n_exp_total * H * (I_rank / 2));
    zalloc(&d_s1b, n_exp_total * I_rank * s1_row); zalloc(&d_s3b, n_exp_total * I_rank * s1_row);
    zalloc(&d_s2b, n_exp_total * H * s2_row);
    zalloc(&d_s1o, n_exp_total * I_rank * 4); zalloc(&d_s3o, n_exp_total * I_rank * 4); zalloc(&d_s2o, n_exp_total * H * 4);
    zalloc(&d_ae, U_exp * 4); zalloc(&d_offs, (U_exp + 1) * 4); zalloc(&d_rows, U_exp * 4);
    zalloc(&d_head_w, size_t(V_rank) * H * 2); zalloc(&d_full, size_t(M) * V_rank * 4);
    zalloc(&d_Vt, size_t(R) * H * 2); zalloc(&d_z, M * R * 4); zalloc(&d_zq, M * R); zalloc(&d_zsc, M * 4);
    zalloc(&d_Uq, size_t(V_rank) * R); zalloc(&d_usc, V_rank * 4); zalloc(&d_approx, size_t(M) * V_rank * 4);
    zalloc(&d_cands, M * K_cand * 4); zalloc(&d_exact, M * K_cand * 4);
    zalloc(&d_thrash, 96ULL * 1024 * 1024); zalloc(&d_sink, 4);

    // Populate valid 1-bit scale headers
    std::vector<uint32_t> s1o(n_exp_total * I_rank), s2o(n_exp_total * H);
    std::vector<uint8_t> s1b(n_exp_total * I_rank * s1_row, 0u), s2b(n_exp_total * H * s2_row, 0u);
    for (size_t r = 0; r < s1o.size(); ++r) { s1o[r] = uint32_t(r * s1_row); s1b[r * s1_row] = 1; s1b[r * s1_row + 1] = 127; }
    for (size_t r = 0; r < s2o.size(); ++r) { s2o[r] = uint32_t(r * s2_row); s2b[r * s2_row] = 1; s2b[r * s2_row + 1] = 127; }
    std::vector<int32_t> ae(U_exp), offs(U_exp + 1), rows(U_exp);
    for (int i = 0; i < U_exp; ++i) { ae[i] = i; offs[i] = i; rows[i] = i % M; }
    offs[U_exp] = U_exp;
    CUDA_CHECK(cudaMemcpy(d_s1o, s1o.data(), s1o.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3o, s1o.data(), s1o.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2o, s2o.data(), s2o.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1b, s1b.data(), s1b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3b, s1b.data(), s1b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2b, s2b.data(), s2b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ae, ae.data(), ae.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, offs.data(), offs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));

    auto run_3layers = [&](bool use_svd, cudaStream_t st) {
        dim3 blk(32, 4);
        for (int L = 0; L < 3; ++L) {
            size_t e_off = size_t(L) * U_exp;
            ds41::cuda::ds41_rmsnorm_bf16_kernel<<<M, 256, 0, st>>>(d_x, d_nw, d_xn, H, 1e-6f);
            ds41::cuda::ds41_moe_union_up_swiglu_kernel<1><<<dim3((I_rank + 3) / 4, U_exp), blk, 0, st>>>(
                d_xn, d_rows, d_offs, d_ae,
                d_w1 + e_off * I_rank * (H / 2), d_s1o + e_off * I_rank, d_s1b,
                d_w3 + e_off * I_rank * (H / 2), d_s3o + e_off * I_rank, d_s3b,
                d_act, H, I_rank);
            ds41::cuda::ds41_moe_down_mxfp4_0ulp_kernel<<<dim3((H + 3) / 4, U_exp), blk, 0, st>>>(
                d_act, d_ae, d_w2 + e_off * H * (I_rank / 2), d_s2o + e_off * H, d_s2b,
                d_dn, U_exp, H, I_rank);
        }
        if (use_svd) {
            ds41::cuda::ds41_svd_project_h_kernel<<<dim3((R + 3) / 4, M), blk, 0, st>>>(d_xn, d_Vt, d_z, H, R);
            quant_z_k<<<M, 256, 0, st>>>(d_z, d_zq, d_zsc, R);
            ds41::cuda::ds41_svd_screen_int8_dp4a_kernel<<<dim3(((V_rank + 3) / 4 + 3) / 4, M), blk, 0, st>>>(
                d_zq, d_zsc, d_Uq, d_usc, d_approx, V_rank, R);
            ds41::cuda::ds41_svd_exact_rescore_bf16_kernel<<<dim3((K_cand + 3) / 4, M), blk, 0, st>>>(
                d_xn, d_cands, d_head_w, d_exact, H, K_cand);
        } else {
            full_head_tiled_m5_k<<<dim3((V_rank + 3) / 4, 1), blk, 0, st>>>(d_xn, d_head_w, d_full, H, V_rank);
        }
    };

    // Capture TWO CUDA Graphs: (A) Full BF16 Head, (B) Rank-256 Int8 SVD Head!
    cudaGraph_t g_full, g_svd;
    cudaGraphExec_t ge_full, ge_svd;
    run_3layers(false, s); run_3layers(true, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    run_3layers(false, s);
    CUDA_CHECK(cudaStreamEndCapture(s, &g_full));
    CUDA_CHECK(cudaGraphInstantiate(&ge_full, g_full, 0));

    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    run_3layers(true, s);
    CUDA_CHECK(cudaStreamEndCapture(s, &g_svd));
    CUDA_CHECK(cudaGraphInstantiate(&ge_svd, g_svd, 0));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    auto bench_cold = [&](auto fn) {
        const int TR = 30;
        float sum = 0.0f;
        for (int t = 0; t < TR; ++t) {
            thrash_l2_k<<<128, 256, 0, s>>>(d_thrash, 96ULL * 1024 * 1024 / 16, d_sink);
            CUDA_CHECK(cudaEventRecord(e0, s));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, s));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float dt = 0; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            sum += dt;
        }
        return sum / TR;
    };

    float ms_eager_full = bench_cold([&]() { run_3layers(false, s); });
    float ms_graph_full = bench_cold([&]() { CUDA_CHECK(cudaGraphLaunch(ge_full, s)); });
    float ms_graph_svd  = bench_cold([&]() { CUDA_CHECK(cudaGraphLaunch(ge_svd, s)); });

    std::printf("=== LIVE GB10 CUDA-GRAPHED 3-LAYER DSPARK (mtp.0/1/2, block=5, cold L2) ===\n");
    std::printf("  Eager 3L DSpark + Tiled Full BF16 Head (331 MB): %.3f ms\n", ms_eager_full);
    std::printf("  CUDA Graph 3L DSpark + Tiled Full BF16 Head:     %.3f ms\n", ms_graph_full);
    std::printf("  CUDA Graph 3L DSpark + Rank-256 Int8 SVD Head:   %.3f ms  (%.2fx faster, saved %.3f ms/step!)\n",
                ms_graph_svd, ms_graph_full / ms_graph_svd, ms_graph_full - ms_graph_svd);
    return 0;
}

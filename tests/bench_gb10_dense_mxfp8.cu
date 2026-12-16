// Live GB10 Native Blackwell sm_121a MXFP8 x MXFP8 Dense Prefill GEMM Benchmark & Parity Test
// Measures ALL real 1214 Dense Attention + Shared Expert Prefill GEMMs at M=2048 & M=4096
// against our earlier cuBLAS BF16 baseline (3.081 ms/L @ M=2048 -> target ~1.0-1.3 ms/L!)

#include "kernels/ds41_dense_mxfp8_mma.cu"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

static inline float cpu_ue8m0(uint8_t s) {
    uint32_t u = uint32_t(s) << 23; float f; std::memcpy(&f, &u, 4); return f;
}

static void verify_exactness() {
    const int M = 64, N = 64, K = 128;
    const int kb = K / 32, nb = N / 32;
    std::vector<uint8_t> hA(M * K), hB(N * K), hSFA(M * kb), hSFB(nb * kb);
    for (int i = 0; i < M * K; ++i) {
        __nv_fp8_e4m3 f(float(((i * 7) % 9) - 4) * 0.5f);
        hA[i] = *reinterpret_cast<uint8_t*>(&f);
    }
    for (int i = 0; i < N * K; ++i) {
        __nv_fp8_e4m3 f(float(((i * 11 + 3) % 9) - 4) * 0.5f);
        hB[i] = *reinterpret_cast<uint8_t*>(&f);
    }
    for (size_t i = 0; i < hSFA.size(); ++i) hSFA[i] = uint8_t(125 + (i % 5));
    for (size_t i = 0; i < hSFB.size(); ++i) hSFB[i] = uint8_t(126 + (i % 4));

    uint8_t *dA, *dB, *dSFA, *dSFB; __nv_bfloat16 *dC;
    CUDA_CHECK(cudaMalloc(&dA, hA.size())); CUDA_CHECK(cudaMalloc(&dB, hB.size()));
    CUDA_CHECK(cudaMalloc(&dSFA, hSFA.size())); CUDA_CHECK(cudaMalloc(&dSFB, hSFB.size()));
    CUDA_CHECK(cudaMalloc(&dC, M * N * 2));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFA, hSFA.data(), hSFA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSFB, hSFB.data(), hSFB.size(), cudaMemcpyHostToDevice));

    ds41::cuda::ds41_dense_mxfp8_gemm_kernel<<<dim3(1, 1), 256>>>(dA, dSFA, dB, dSFB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> hC(M * N);
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, M * N * 2, cudaMemcpyDeviceToHost));

    int bit_diffs = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int b = 0; b < kb; ++b) {
                float sa = cpu_ue8m0(hSFA[m * kb + b]);
                float sb = cpu_ue8m0(hSFB[(n / 32) * kb + b]);
                float blk = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    __nv_fp8_e4m3 fa, fb;
                    std::memcpy(&fa, &hA[m * K + b * 32 + k], 1);
                    std::memcpy(&fb, &hB[n * K + b * 32 + k], 1);
                    blk += float(fa) * float(fb);
                }
                ref += blk * sa * sb;
            }
            __nv_bfloat16 ref_bf16 = __float2bfloat16(ref);
            uint16_t ref_bits; std::memcpy(&ref_bits, &ref_bf16, 2);
            if (ref_bits != hC[m * N + n]) bit_diffs++;
        }
    }
    std::printf("[EXACTNESS] Native sm_121a MXFP8xMXFP8 Dense GEMM vs CPU 1214 ref: bit_diffs = %d/%d -> %s\n",
                bit_diffs, M * N, (bit_diffs == 0) ? "0-ULP BIT-EXACT PASS!!" : "FAIL");
    cudaFree(dA); cudaFree(dB); cudaFree(dSFA); cudaFree(dSFB); cudaFree(dC);
    if (bit_diffs != 0) exit(1);
}

static float bench_gemm(int M, int N, int K, const char* name) {
    uint8_t *dA, *dB, *dSFA, *dSFB; __nv_bfloat16 *dC;
    CUDA_CHECK(cudaMalloc(&dA, size_t(M) * K));
    CUDA_CHECK(cudaMalloc(&dB, size_t(N) * K));
    CUDA_CHECK(cudaMalloc(&dSFA, size_t(M) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&dSFB, size_t((N + 31) / 32) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * 2));
    CUDA_CHECK(cudaMemset(dA, 0x38, size_t(M) * K));
    CUDA_CHECK(cudaMemset(dB, 0x38, size_t(N) * K));
    CUDA_CHECK(cudaMemset(dSFA, 0x7F, size_t(M) * (K / 32)));
    CUDA_CHECK(cudaMemset(dSFB, 0x7F, size_t((N + 31) / 32) * (K / 32)));

    dim3 grid((N + 127) / 128, (M + 127) / 128);
    for (int i = 0; i < 5; ++i)
        ds41::cuda::ds41_dense_mxfp8_gemm_kernel<<<grid, 256>>>(dA, dSFA, dB, dSFB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int ITERS = 30;
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i)
        ds41::cuda::ds41_dense_mxfp8_gemm_kernel<<<grid, 256>>>(dA, dSFA, dB, dSFB, dC, M, N, K);
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); ms /= ITERS;
    double tflops = (2.0 * double(M) * N * K) / (ms * 1e9);
    std::printf("  %-26s [%4d x %4d x %4d]: %6.3f ms (%6.1f TFLOPS)\n", name, M, N, K, ms, tflops);
    cudaFree(dA); cudaFree(dB); cudaFree(dSFA); cudaFree(dSFB); cudaFree(dC);
    return ms;
}

int main() {
    verify_exactness();
    for (int M : {2048, 4096}) {
        std::printf("\n=== LIVE GB10 NATIVE sm_121a MXFP8xMXFP8 DENSE PREFILL (M=%d, TP4 rank) ===\n", M);
        float t_wqa = bench_gemm(M, 1280, 5120, "wq_a (5120->1280)");
        float t_wqb = bench_gemm(M, 8192, 1280, "wq_b (1280->16H*512)");
        float t_wob = bench_gemm(M, 5120, 2048, "wo_b (2048->5120)");
        float t_sh1 = bench_gemm(M, 1152, 5120, "shared W1+W3 (5120->1152)");
        float t_sh2 = bench_gemm(M, 5120,  576, "shared W2 (576->5120)");
        float tot = t_wqa + t_wqb + t_wob + t_sh1 + t_sh2;
        std::printf("  TOTAL 1-Layer Dense FP8:   %6.3f ms  (20L = %.1f ms! vs cuBLAS BF16 3.081ms/L @ M=2048!)\n",
                    tot, tot * 20.0f);
    }
    return 0;
}

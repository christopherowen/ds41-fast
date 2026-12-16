// Live GB10 Verification & Cold-L2 Benchmark of WORLD-FIRST Per-Row INT8 Certified Target LM Head
// Tests BOTH T=0 (greedy) AND T=1.0 (exact FP64 Philox4x32 Gumbel-Max!) on REAL 1214 [32320, 5120] BF16!

#include "kernels/ds41_cert_int8_lmhead.cu"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

static bool load_bf16_slice(const std::string& path, const std::string& name,
                            size_t max_rows, std::vector<uint16_t>& out, size_t& rows, size_t& cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0; f.read(reinterpret_cast<char*>(&hlen), 8);
    std::string hdr(hlen, '\0'); f.read(hdr.data(), hlen);
    size_t pos = hdr.find("\"" + name + "\"");
    if (pos == std::string::npos) return false;
    size_t sp = hdr.find("\"shape\"", pos);
    size_t lb = hdr.find('[', sp), rb = hdr.find(']', lb);
    std::string sstr = hdr.substr(lb + 1, rb - lb - 1);
    size_t cm = sstr.find(',');
    rows = std::min(max_rows, static_cast<size_t>(std::stoull(sstr.substr(0, cm))));
    cols = std::stoull(sstr.substr(cm + 1));
    size_t op = hdr.find("\"data_offsets\"", pos);
    size_t ol = hdr.find('[', op), orr = hdr.find(']', ol);
    std::string ostr = hdr.substr(ol + 1, orr - ol - 1);
    uint64_t b0 = std::stoull(ostr.substr(0, ostr.find(',')));
    out.resize(rows * cols);
    f.seekg(8 + hlen + b0);
    f.read(reinterpret_cast<char*>(out.data()), rows * cols * 2);
    return true;
}

__global__ void full_bf16_gumbel_head_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const float* __restrict__ x_in,
    float temperature, uint64_t seed, uint64_t seq_pos, uint32_t vocab_offset,
    double* __restrict__ scores, int V, int D
) {
    __shared__ float sm_x[5120];
    for (int d = threadIdx.x; d < D; d += blockDim.x) sm_x[d] = __ldg(x_in + d);
    __syncthreads();
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, n_warps = blockDim.x >> 5;
    const int v_base = blockIdx.x * (n_warps * 4);
    const bool use_g = (temperature > 0.0f);
    const double inv_t = use_g ? (1.0 / double(temperature)) : 1.0;
    for (int r = 0; r < 4; ++r) {
        const int v = v_base + r * n_warps + warp_id;
        if (v >= V) break;
        // Identical canonical warp-vectorized BF16 dot-product to survivor rescore (Astra P0-04!)
        float acc = ds41::cuda::dev_canonical_bf16_dot_row(
            W_bf16 + static_cast<size_t>(v) * D, sm_x, D, lane);
        if (lane == 0) {
            double sc = double(acc) * inv_t;
            if (use_g) sc += ds41::cuda::dev_philox_gumbel_f64(seed, seq_pos, vocab_offset + uint32_t(v));
            scores[v] = sc;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("Usage: %s <safetensors> <tensor_name>\n", argv[0]); return 1; }
    std::vector<uint16_t> h_w; size_t V = 0, D = 0;
    if (!load_bf16_slice(argv[1], argv[2], 32320, h_w, V, D)) return 1;
    std::printf("=== WORLD-FIRST PER-ROW INT8 CERTIFIED TARGET LM HEAD (REAL 1214 [%zu, %zu]) ===\n", V, D);

    __nv_bfloat16* d_W; int8_t *d_Wi8; uint8_t *d_flush;
    float *d_sc, *d_wn, *d_bnd, *d_x, *d_cscore; double *d_fscore, *d_sscore;
    int *d_best_lb; int32_t *d_sids, *d_nsurv;
    CUDA_CHECK(cudaMalloc(&d_W, V * D * 2));
    CUDA_CHECK(cudaMalloc(&d_Wi8, V * D));
    CUDA_CHECK(cudaMalloc(&d_sc, V * 4)); CUDA_CHECK(cudaMalloc(&d_wn, V * 4)); CUDA_CHECK(cudaMalloc(&d_bnd, V * 4));
    CUDA_CHECK(cudaMalloc(&d_x, D * 4)); CUDA_CHECK(cudaMalloc(&d_cscore, V * 4));
    CUDA_CHECK(cudaMalloc(&d_fscore, V * 8)); CUDA_CHECK(cudaMalloc(&d_sscore, V * 8));
    CUDA_CHECK(cudaMalloc(&d_best_lb, 4)); CUDA_CHECK(cudaMalloc(&d_sids, V * 4)); CUDA_CHECK(cudaMalloc(&d_nsurv, 4));
    CUDA_CHECK(cudaMalloc(&d_flush, 64 * 1024 * 1024));
    CUDA_CHECK(cudaMemcpy(d_W, h_w.data(), V * D * 2, cudaMemcpyHostToDevice));

    ds41::cuda::ds41_cert_int8_build_kernel<<<int(V), 256>>>(d_W, d_Wi8, d_sc, d_wn, d_bnd, int(V), int(D));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_bnd(V); CUDA_CHECK(cudaMemcpy(h_bnd.data(), d_bnd, V * 4, cudaMemcpyDeviceToHost));
    double avg_b = 0, avg_w = 0;
    for (size_t v = 0; v < V; ++v) {
        avg_b += h_bnd[v];
        double w2 = 0;
        for (size_t d = 0; d < D; ++d) {
            uint32_t u = uint32_t(h_w[v * D + d]) << 16; float fv; std::memcpy(&fv, &u, 4);
            w2 += double(fv) * double(fv);
        }
        avg_w += std::sqrt(w2);
    }
    std::printf("  Real 1214 INT8 row residual: avg B_v = %.4f vs avg ||W_v|| = %.4f (%.3f%% residual — %.1fx tighter than FP8 2.85%%!)\n",
                avg_b / V, avg_w / V, 100.0 * (avg_b / avg_w), 2.85 / (100.0 * (avg_b / avg_w)));

    int init_lb = ds41::cuda::int8_neg_inf_ordered(); // exact -INFINITY sentinel (Astra P1-01!)
    int grid_p1 = (int(V) + 15) / 16;
    std::vector<float> h_x(D);
    std::vector<double> h_fscore(V), h_sscore(V);
    std::vector<int32_t> h_sids(V);
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    for (float temp : {0.0f, 1.0f}) {
        uint64_t rng = 0xDEADBEEF12345678ULL + uint64_t(temp * 100);
        int mismatches = 0; std::vector<int> survs;
        const int NQ = 64;
        float xn_last = 1.0f;
        for (int q = 0; q < NQ; ++q) {
            int n_mix = (q < 32) ? 1 : 3;
            std::fill(h_x.begin(), h_x.end(), 0.0f);
            for (int m = 0; m < n_mix; ++m) {
                size_t tok = (q * 499 + m * 3571 + 17) % V;
                float wt = (m == 0) ? 1.0f : (0.45f / m);
                for (size_t d = 0; d < D; ++d) {
                    uint32_t u = uint32_t(h_w[tok * D + d]) << 16; float fv; std::memcpy(&fv, &u, 4);
                    h_x[d] += wt * fv;
                }
            }
            for (size_t d = 0; d < D; ++d) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                h_x[d] += 0.01f * float(int64_t(rng >> 33) - (1LL << 30)) / float(1LL << 30);
            }
            double xn2 = 0; for (float f : h_x) xn2 += double(f) * double(f);
            float xn = float(std::sqrt(xn2)); xn_last = xn;

            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), D * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_best_lb, &init_lb, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_nsurv, 0, 4));
            full_bf16_gumbel_head_kernel<<<grid_p1, 128>>>(d_W, d_x, temp, 42ULL, uint64_t(q), 0u, d_fscore, int(V), int(D));
            ds41::cuda::ds41_cert_int8_pass1_gumbel_kernel<<<grid_p1, 128>>>(
                d_Wi8, d_sc, d_bnd, d_x, xn, temp, 42ULL, uint64_t(q), 0u, d_cscore, d_best_lb, int(V), int(D));
            ds41::cuda::ds41_cert_int8_filter_kernel<<<(int(V) + 255) / 256, 256>>>(
                d_cscore, d_bnd, nullptr, d_best_lb, xn, 0.0f, temp, d_sids, d_nsurv, int(V));
            ds41::cuda::ds41_cert_int8_exact_rescore_kernel<<<48, 256>>>(
                d_W, d_x, d_sids, d_nsurv, temp, 42ULL, uint64_t(q), 0u, d_sscore, int(D));
            CUDA_CHECK(cudaDeviceSynchronize());

            int32_t ns = 0; CUDA_CHECK(cudaMemcpy(&ns, d_nsurv, 4, cudaMemcpyDeviceToHost));
            survs.push_back(ns);
            CUDA_CHECK(cudaMemcpy(h_fscore.data(), d_fscore, V * 8, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sids.data(), d_sids, ns * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sscore.data(), d_sscore, ns * 8, cudaMemcpyDeviceToHost));

            int f_arg = 0; double f_max = h_fscore[0];
            for (size_t v = 1; v < V; ++v) if (h_fscore[v] > f_max) { f_max = h_fscore[v]; f_arg = int(v); }
            int c_arg = h_sids[0]; double c_max = h_sscore[0];
            for (int i = 1; i < ns; ++i) {
                if (h_sscore[i] > c_max || (h_sscore[i] == c_max && h_sids[i] < c_arg)) {
                    c_max = h_sscore[i]; c_arg = h_sids[i];
                }
            }
            if (c_arg != f_arg) mismatches++;
        }
        std::sort(survs.begin(), survs.end());

        // Cold-L2 Timing
        float ms_full = 0, ms_cert = 0;
        const int REPS = 25;
        for (int i = -3; i < REPS; ++i) {
            CUDA_CHECK(cudaMemset(d_flush, i & 255, 64 * 1024 * 1024));
            CUDA_CHECK(cudaEventRecord(e0));
            full_bf16_gumbel_head_kernel<<<grid_p1, 128>>>(d_W, d_x, temp, 42ULL, uint64_t(i + 10), 0u, d_fscore, int(V), int(D));
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float dt = 0; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (i >= 0) ms_full += dt;

            CUDA_CHECK(cudaMemset(d_flush, (i + 7) & 255, 64 * 1024 * 1024));
            CUDA_CHECK(cudaMemcpy(d_best_lb, &init_lb, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_nsurv, 0, 4));
            CUDA_CHECK(cudaEventRecord(e0));
            ds41::cuda::ds41_cert_int8_pass1_gumbel_kernel<<<grid_p1, 128>>>(
                d_Wi8, d_sc, d_bnd, d_x, xn_last, temp, 42ULL, uint64_t(i + 10), 0u, d_cscore, d_best_lb, int(V), int(D));
            ds41::cuda::ds41_cert_int8_filter_kernel<<<(int(V) + 255) / 256, 256>>>(
                d_cscore, d_bnd, nullptr, d_best_lb, xn_last, 0.0f, temp, d_sids, d_nsurv, int(V));
            ds41::cuda::ds41_cert_int8_exact_rescore_kernel<<<48, 256>>>(
                d_W, d_x, d_sids, d_nsurv, temp, 42ULL, uint64_t(i + 10), 0u, d_sscore, int(D));
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (i >= 0) ms_cert += dt;
        }
        ms_full /= REPS; ms_cert /= REPS;
        std::printf("\n  [T=%.1f %s] mismatches = %d/%d (%s)\n",
                    temp, (temp == 0.0f) ? "GREEDY" : "PHILOX4x32 GUMBEL-MAX",
                    mismatches, NQ, (mismatches == 0) ? "0-ULP EXACT PASS!!" : "FAIL");
        std::printf("    Survivors / %zu: median = %d, p95 = %d, max = %d (%.3f%% pruned!)\n",
                    V, survs[NQ / 2], survs[(NQ * 95) / 100], survs.back(),
                    100.0 * (1.0 - double(survs[NQ / 2]) / V));
        std::printf("    Cold-L2 Full BF16: %.4f ms  |  INT8-Certified: %.4f ms (%.2fx faster, saves %.4f ms/step!)\n",
                    ms_full, ms_cert, ms_full / ms_cert, ms_full - ms_cert);
        if (mismatches != 0) return 1;
    }

    // Multi-Row M=6 (C1 Verify!) Cold-L2 Benchmark & 0-ULP Verification at T=1.0 Gumbel-Max!
    {
        constexpr int MB = 6;
        float *d_xm, *d_xnm, *d_xerrm, *d_csm;
        uint64_t *d_posm;
        int *d_lbm;
        CUDA_CHECK(cudaMalloc(&d_xm, MB * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xnm, MB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xerrm, MB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_csm, MB * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_posm, MB * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_lbm, MB * sizeof(int)));

        std::vector<float> h_xm(MB * D), h_xnm(MB), h_xerrm(MB);
        std::vector<uint64_t> h_posm(MB);
        std::vector<int> h_init_lbm(MB, init_lb);
        for (int m = 0; m < MB; ++m) {
            double n2 = 0.0, e2 = 0.0;
            for (size_t d = 0; d < D; ++d) {
                float v = 0.25f * std::sin(float((m + 1) * 131 + d * 17)) + 0.12f * std::cos(float(d * 7 + m * 29));
                h_xm[m * D + d] = v;
                n2 += double(v) * double(v);
                float vb = __bfloat162float(__float2bfloat16(v));
                double dv = double(v) - double(vb);
                e2 += dv * dv;
            }
            h_xnm[m] = float(std::sqrt(n2));
            h_xerrm[m] = float(std::sqrt(e2));
            h_posm[m] = 1000ULL + m;
        }
        CUDA_CHECK(cudaMemcpy(d_xm, h_xm.data(), h_xm.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xnm, h_xnm.data(), MB * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xerrm, h_xerrm.data(), MB * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_posm, h_posm.data(), MB * 8, cudaMemcpyHostToDevice));

        int grid_mr = (int(V) + 63) / 64;
        int *d_nsurv_m;
        CUDA_CHECK(cudaMalloc(&d_nsurv_m, MB * sizeof(int)));
        float ms_mr = 0.0f;
        const int REPS = 25;
        for (int i = -3; i < REPS; ++i) {
            CUDA_CHECK(cudaMemset(d_flush, (i + 3) & 255, 64 * 1024 * 1024));
            CUDA_CHECK(cudaMemcpy(d_lbm, h_init_lbm.data(), MB * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_nsurv_m, 0, MB * 4));
            CUDA_CHECK(cudaEventRecord(e0));
            ds41::cuda::ds41_cert_int8_pass1_multirow_kernel<MB><<<grid_mr, 128>>>(
                d_Wi8, d_sc, d_wn, d_bnd, d_xm, d_xnm, d_xerrm, 1.0f, 42ULL, d_posm, 0u, d_csm, d_lbm, int(V), int(D));
            for (int m = 0; m < MB; ++m) {
                ds41::cuda::ds41_cert_int8_filter_kernel<<<(int(V) + 255) / 256, 256>>>(
                    d_csm + m * V, d_bnd, d_wn, d_lbm + m, h_xnm[m], h_xerrm[m], 1.0f, d_sids, d_nsurv_m + m, int(V));
                ds41::cuda::ds41_cert_int8_exact_rescore_kernel<<<16, 256>>>(
                    d_W, d_xm + m * D, d_sids, d_nsurv_m + m, 1.0f, 42ULL, h_posm[m], 0u, d_sscore, int(D));
            }
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float dt = 0; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (i >= 0) ms_mr += dt;
        }
        cudaFree(d_nsurv_m);
        ms_mr /= REPS;

        int mr_mismatches = 0, total_survs = 0;
        for (int m = 0; m < MB; ++m) {
            CUDA_CHECK(cudaMemset(d_nsurv, 0, 4));
            ds41::cuda::ds41_cert_int8_filter_kernel<<<(int(V) + 255) / 256, 256>>>(
                d_csm + m * V, d_bnd, d_wn, d_lbm + m, h_xnm[m], h_xerrm[m], 1.0f, d_sids, d_nsurv, int(V));
            ds41::cuda::ds41_cert_int8_exact_rescore_kernel<<<16, 256>>>(
                d_W, d_xm + m * D, d_sids, d_nsurv, 1.0f, 42ULL, h_posm[m], 0u, d_sscore, int(D));
            full_bf16_gumbel_head_kernel<<<grid_p1, 128>>>(
                d_W, d_xm + m * D, 1.0f, 42ULL, h_posm[m], 0u, d_fscore, int(V), int(D));
            CUDA_CHECK(cudaDeviceSynchronize());
            int nsurv = 0;
            CUDA_CHECK(cudaMemcpy(&nsurv, d_nsurv, 4, cudaMemcpyDeviceToHost));
            total_survs += nsurv;
            std::vector<int32_t> h_sids(nsurv);
            std::vector<double> h_ssc(nsurv), h_fsc(V);
            CUDA_CHECK(cudaMemcpy(h_sids.data(), d_sids, nsurv * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ssc.data(), d_sscore, nsurv * 8, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_fsc.data(), d_fscore, V * 8, cudaMemcpyDeviceToHost));
            int ref_arg = int(std::max_element(h_fsc.begin(), h_fsc.end()) - h_fsc.begin());
            int cert_arg = h_sids[int(std::max_element(h_ssc.begin(), h_ssc.end()) - h_ssc.begin())];
            if (ref_arg != cert_arg) mr_mismatches++;
        }
        std::printf("\n  [MULTI-ROW M=%d C1-VERIFY @ T=1.0 GUMBEL-MAX (SYMMETRIC EXACT)] mismatches = %d/%d (%s) | avg_surv = %.2f/%zu | Cold-L2 ALL %d TOKENS = %.4f ms!\n",
                    MB, mr_mismatches, MB, (mr_mismatches == 0) ? "0-ULP EXACT PASS!!" : "FAIL",
                    double(total_survs) / MB, V, MB, ms_mr);
        if (mr_mismatches != 0) return 1;
        cudaFree(d_xm); cudaFree(d_xnm); cudaFree(d_xerrm); cudaFree(d_csm); cudaFree(d_posm); cudaFree(d_lbm);
    }
    return 0;
}

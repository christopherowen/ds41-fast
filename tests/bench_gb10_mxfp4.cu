// Real Blackwell GB10 (sm_121a) 0-ULP Verification & Microbenchmark Harness
// Benchmarks ds41_mxfp4_moe.cu (hybrid 1b/2b scale LUT vs raw UE8M0) and
// verifies exact GPU wide (M=6) == narrow (M=1) bitwise parity (0 ULP!).

#include "ds41_config.h"
#include "ds41_cpu_ref.hpp"
#include "kernels/ds41_mxfp4_moe.cu"
#include "kernels/ds41_mhc_norm.cu"

#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// Build packed hybrid (1b/2b/raw) scale blob + row offset table for [E, N_rows, K_blocks]
static void pack_scales_blob(
    const std::vector<uint8_t>& raw_scales,
    int total_rows, int cols,
    bool force_raw,
    std::vector<uint32_t>& out_offs,
    std::vector<uint8_t>& out_blob,
    size_t* out_c1 = nullptr, size_t* out_c2 = nullptr, size_t* out_raw = nullptr
) {
    out_offs.resize(total_rows);
    out_blob.clear();
    size_t c1 = 0, c2 = 0, cr = 0;
    const int b1 = (cols + 7) / 8;
    const int b2 = (cols + 3) / 4;
    for (int r = 0; r < total_rows; ++r) {
        out_offs[r] = static_cast<uint32_t>(out_blob.size());
        const uint8_t* row = raw_scales.data() + static_cast<size_t>(r) * cols;
        if (force_raw) {
            out_blob.push_back(0u);
            out_blob.insert(out_blob.end(), row, row + cols);
            cr++;
            continue;
        }
        uint8_t mn = 255, mx = 0;
        for (int c = 0; c < cols; ++c) {
            if (row[c] < mn) mn = row[c];
            if (row[c] > mx) mx = row[c];
        }
        int span = int(mx) - int(mn);
        if (span <= 1) {
            out_blob.push_back(1u);
            out_blob.push_back(mn);
            size_t base = out_blob.size();
            out_blob.resize(base + b1, 0u);
            for (int c = 0; c < cols; ++c) {
                if (row[c] != mn) out_blob[base + (c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
            }
            c1++;
        } else if (span <= 3) {
            out_blob.push_back(2u);
            out_blob.push_back(mn);
            size_t base = out_blob.size();
            out_blob.resize(base + b2, 0u);
            for (int c = 0; c < cols; ++c) {
                uint8_t d = static_cast<uint8_t>(row[c] - mn);
                out_blob[base + (c >> 2)] |= static_cast<uint8_t>(d << ((c & 3) * 2));
            }
            c2++;
        } else {
            out_blob.push_back(0u);
            out_blob.insert(out_blob.end(), row, row + cols);
            cr++;
        }
    }
    if (out_c1) *out_c1 = c1;
    if (out_c2) *out_c2 = c2;
    if (out_raw) *out_raw = cr;
}

static void run_0ulp_gpu_parity_test() {
    // Realistic DeepSeek-V4.1 dimensions on rank: H=5120, I_rank=576, E=32, M=6
    const int H = 5120;
    const int I_rank = 576;
    const int E = 32;
    const int M = 6;
    const int active_E = 6; // 6 experts shared across M=6 rows

    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> uf(-0.5f, 0.5f);

    std::vector<float> h_hidden(M * H);
    for (auto& v : h_hidden) v = uf(rng);

    std::vector<uint8_t> h_w1(static_cast<size_t>(E) * I_rank * (H / 2));
    std::vector<uint8_t> h_w3(static_cast<size_t>(E) * I_rank * (H / 2));
    std::vector<uint8_t> h_s1(static_cast<size_t>(E) * I_rank * (H / 32));
    std::vector<uint8_t> h_s3(static_cast<size_t>(E) * I_rank * (H / 32));
    for (auto& b : h_w1) b = static_cast<uint8_t>(rng());
    for (auto& b : h_w3) b = static_cast<uint8_t>(rng());
    // Realistic 1214 distribution: 75% span<=1 (1-bit), 25% span<=3 (2-bit)
    for (int r = 0; r < E * I_rank; ++r) {
        int span = (r % 4 == 0) ? 3 : 1;
        uint8_t base = static_cast<uint8_t>(120 + (r % 5));
        for (int c = 0; c < H / 32; ++c) {
            h_s1[static_cast<size_t>(r) * (H / 32) + c] = static_cast<uint8_t>(base + (rng() % (span + 1)));
            h_s3[static_cast<size_t>(r) * (H / 32) + c] = static_cast<uint8_t>(base + (rng() % (span + 1)));
        }
    }

    std::vector<uint32_t> s1_offs_hyb, s3_offs_hyb, s1_offs_raw, s3_offs_raw;
    std::vector<uint8_t>  s1_blob_hyb, s3_blob_hyb, s1_blob_raw, s3_blob_raw;
    size_t c1=0, c2=0, cr=0;
    pack_scales_blob(h_s1, E * I_rank, H / 32, false, s1_offs_hyb, s1_blob_hyb, &c1, &c2, &cr);
    pack_scales_blob(h_s3, E * I_rank, H / 32, false, s3_offs_hyb, s3_blob_hyb);
    pack_scales_blob(h_s1, E * I_rank, H / 32, true,  s1_offs_raw, s1_blob_raw);
    pack_scales_blob(h_s3, E * I_rank, H / 32, true,  s3_offs_raw, s3_blob_raw);

    // Every active expert processes all M=6 rows (worst-case union reuse)
    std::vector<int32_t> h_ae(active_E), h_offs(active_E + 1), h_rows;
    for (int ae = 0; ae < active_E; ++ae) {
        h_ae[ae] = ae * 3;
        h_offs[ae] = static_cast<int32_t>(h_rows.size());
        for (int m = 0; m < M; ++m) h_rows.push_back(m);
    }
    h_offs[active_E] = static_cast<int32_t>(h_rows.size());
    const size_t total_pairs = h_rows.size();

    float *d_hidden = nullptr, *d_act_hyb = nullptr, *d_act_raw = nullptr, *d_act_m1 = nullptr;
    uint8_t *d_w1 = nullptr, *d_w3 = nullptr, *d_s1_h = nullptr, *d_s3_h = nullptr, *d_s1_r = nullptr, *d_s3_r = nullptr;
    uint32_t *d_s1o_h = nullptr, *d_s3o_h = nullptr, *d_s1o_r = nullptr, *d_s3o_r = nullptr;
    int32_t *d_ae = nullptr, *d_offs = nullptr, *d_rows = nullptr;

    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1, h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_w3, h_w3.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_h, s1_blob_hyb.size()));
    CUDA_CHECK(cudaMalloc(&d_s3_h, s3_blob_hyb.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_r, s1_blob_raw.size()));
    CUDA_CHECK(cudaMalloc(&d_s3_r, s3_blob_raw.size()));
    CUDA_CHECK(cudaMalloc(&d_s1o_h, s1_offs_hyb.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s3o_h, s3_offs_hyb.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s1o_r, s1_offs_raw.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s3o_r, s3_offs_raw.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ae, h_ae.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_offs, h_offs.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rows, h_rows.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_hyb, total_pairs * I_rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act_raw, total_pairs * I_rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act_m1,  active_E * I_rank * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w3, h_w3.data(), h_w3.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_h, s1_blob_hyb.data(), s1_blob_hyb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3_h, s3_blob_hyb.data(), s3_blob_hyb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_r, s1_blob_raw.data(), s1_blob_raw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3_r, s3_blob_raw.data(), s3_blob_raw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1o_h, s1_offs_hyb.data(), s1_offs_hyb.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3o_h, s3_offs_hyb.data(), s3_offs_hyb.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1o_r, s1_offs_raw.data(), s1_offs_raw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s3o_r, s3_offs_raw.data(), s3_offs_raw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ae, h_ae.data(), h_ae.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    dim3 block(32, 4);
    dim3 grid((I_rank + block.y - 1) / block.y, active_E);

    // 1. Run Hybrid 1b/2b vs Raw UE8M0 on GB10 -> MUST BE 0 ULP BIT-EXACT!
    ds41::cuda::ds41_moe_union_up_swiglu_kernel<6><<<grid, block>>>(
        d_hidden, d_rows, d_offs, d_ae,
        d_w1, d_s1o_h, d_s1_h, d_w3, d_s3o_h, d_s3_h, d_act_hyb, H, I_rank);
    ds41::cuda::ds41_moe_union_up_swiglu_kernel<6><<<grid, block>>>(
        d_hidden, d_rows, d_offs, d_ae,
        d_w1, d_s1o_r, d_s1_r, d_w3, d_s3o_r, d_s3_r, d_act_raw, H, I_rank);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> out_hyb(total_pairs * I_rank), out_raw(total_pairs * I_rank);
    CUDA_CHECK(cudaMemcpy(out_hyb.data(), d_act_hyb, out_hyb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_raw.data(), d_act_raw, out_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    assert(std::memcmp(out_hyb.data(), out_raw.data(), out_hyb.size() * sizeof(float)) == 0);
    std::printf("[PASS] GB10 GPU Hybrid 1b/2b == Raw UE8M0: 0 ULP BIT-EXACT! (1b=%zu, 2b=%zu, raw=%zu; scale_ratio=%.1f%%)\n",
                c1, c2, cr, 100.0 * double(s1_blob_hyb.size()) / double(s1_blob_raw.size()));

    // 2. Prove M=6 wide == M=1 narrow BIT-EXACT (0 ULP!) on real GB10 hardware!
    std::vector<int32_t> h_offs_m1(active_E + 1), h_rows_m1(active_E, 0);
    for (int ae = 0; ae <= active_E; ++ae) h_offs_m1[ae] = ae;
    int32_t *d_offs_m1 = nullptr, *d_rows_m1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_offs_m1, h_offs_m1.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rows_m1, h_rows_m1.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_offs_m1, h_offs_m1.data(), h_offs_m1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows_m1, h_rows_m1.data(), h_rows_m1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ds41::cuda::ds41_moe_union_up_swiglu_kernel<1><<<grid, block>>>(
        d_hidden, d_rows_m1, d_offs_m1, d_ae,
        d_w1, d_s1o_h, d_s1_h, d_w3, d_s3o_h, d_s3_h, d_act_m1, H, I_rank);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> out_m1(active_E * I_rank);
    CUDA_CHECK(cudaMemcpy(out_m1.data(), d_act_m1, out_m1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int ae = 0; ae < active_E; ++ae) {
        // Pair index for row m=0 in wide M=6 is h_offs[ae] + 0
        const float* wide_row0 = out_hyb.data() + static_cast<size_t>(h_offs[ae]) * I_rank;
        const float* narrow_row0 = out_m1.data() + static_cast<size_t>(ae) * I_rank;
        assert(std::memcmp(wide_row0, narrow_row0, I_rank * sizeof(float)) == 0);
    }
    std::printf("[PASS] GB10 GPU Wide (M=6) == Narrow (M=1): 0 ULP BIT-EXACT across all %d experts!\n", active_E);

    // 3. Benchmark realistic 24-expert layer (typical M=6 unique expert union) Hybrid vs Raw on GB10!
    const int B_E = 24;
    std::vector<int32_t> b_ae(B_E), b_offs(B_E + 1), b_rows(B_E, 0);
    for (int ae = 0; ae < B_E; ++ae) { b_ae[ae] = ae; b_offs[ae] = ae; b_rows[ae] = ae % M; }
    b_offs[B_E] = B_E;
    int32_t *db_ae = nullptr, *db_offs = nullptr, *db_rows = nullptr;
    float *db_act = nullptr;
    CUDA_CHECK(cudaMalloc(&db_ae, B_E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&db_offs, (B_E + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&db_rows, B_E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&db_act, B_E * I_rank * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(db_ae, b_ae.data(), B_E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db_offs, b_offs.data(), (B_E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db_rows, b_rows.data(), B_E * sizeof(int32_t), cudaMemcpyHostToDevice));

    dim3 bgrid((I_rank + block.y - 1) / block.y, B_E);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int ITERS = 100;

    // Warmup
    for (int i = 0; i < 10; ++i) {
        ds41::cuda::ds41_moe_union_up_swiglu_kernel<1><<<bgrid, block>>>(
            d_hidden, db_rows, db_offs, db_ae,
            d_w1, d_s1o_h, d_s1_h, d_w3, d_s3o_h, d_s3_h, db_act, H, I_rank);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) {
        ds41::cuda::ds41_moe_union_up_swiglu_kernel<1><<<bgrid, block>>>(
            d_hidden, db_rows, db_offs, db_ae,
            d_w1, d_s1o_h, d_s1_h, d_w3, d_s3o_h, d_s3_h, db_act, H, I_rank);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_hyb = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_hyb, ev0, ev1));
    ms_hyb /= ITERS;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) {
        ds41::cuda::ds41_moe_union_up_swiglu_kernel<1><<<bgrid, block>>>(
            d_hidden, db_rows, db_offs, db_ae,
            d_w1, d_s1o_r, d_s1_r, d_w3, d_s3o_r, d_s3_r, db_act, H, I_rank);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_raw = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_raw, ev0, ev1));
    ms_raw /= ITERS;

    double bytes_w = double(B_E) * 2.0 * I_rank * (H / 2);
    double bytes_s_raw = double(B_E) * 2.0 * I_rank * (H / 32);
    double bytes_s_hyb = bytes_s_raw * (double(s1_blob_hyb.size()) / double(s1_blob_raw.size()));
    std::printf("[BENCH] 24-expert W1+W3+SwiGLU on GB10 (H=5120, I/rank=576):\n");
    std::printf("        Raw UE8M0:    %.3f ms  (%.1f GB/s eff)\n", ms_raw, (bytes_w + bytes_s_raw) / (ms_raw * 1e6));
    std::printf("        Hybrid 1b/2b: %.3f ms  (%.1f GB/s eff, delta=%.2f%%)\n",
                ms_hyb, (bytes_w + bytes_s_hyb) / (ms_hyb * 1e6), (ms_raw - ms_hyb) / ms_raw * 100.0);

    // 4. Verify & benchmark Single-Pass mHC Sinkhorn-20 kernel (M=6)
    float *d_mhc_l = nullptr, *d_mhc_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mhc_l, M * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mhc_o, M * 16 * sizeof(float)));
    std::vector<float> h_mhc_l(M * 16), h_mhc_o(M * 16);
    for (int i = 0; i < M * 16; ++i) h_mhc_l[i] = 0.25f * static_cast<float>((i * 5) % 11 - 5);
    CUDA_CHECK(cudaMemcpy(d_mhc_l, h_mhc_l.data(), h_mhc_l.size() * sizeof(float), cudaMemcpyHostToDevice));

    ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<M, 16>>>(d_mhc_l, d_mhc_o, M);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_mhc_o.data(), d_mhc_o, h_mhc_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (int m = 0; m < M; ++m) {
        float ref_ds[16];
        ds41::ref::mhc_sinkhorn20(h_mhc_l.data() + m * 16, ref_ds);
        for (int i = 0; i < 16; ++i) max_diff = std::fmax(max_diff, std::fabs(ref_ds[i] - h_mhc_o[m * 16 + i]));
    }
    assert(max_diff < 1e-6f);

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) {
        ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<M, 16>>>(d_mhc_l, d_mhc_o, M);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_mhc = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_mhc, ev0, ev1));
    ms_mhc /= ITERS;
    std::printf("[PASS] GB10 mHC Sinkhorn-20 vs CPU ref max_diff=%.2e | %.4f ms (x40 layers = %.2f ms)\n",
                max_diff, ms_mhc, ms_mhc * 40.0f);
}

int main() {
    run_0ulp_gpu_parity_test();
    return 0;
}

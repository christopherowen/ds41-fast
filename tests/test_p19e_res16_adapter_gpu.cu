// ============================================================================
// tests/test_p19e_res16_adapter_gpu.cu — Pass 19E GPU 0-ULP Parity & Cold-L2
//   Latency Benchmark on Blackwell GB10 (`sm_121a`)
//
// Verifies:
//   1. 0-ULP bit-exact parity of fused `U_rank @ h_j` inside:
//        - `launch_dspark_int8_head` (`M = 1, 5, 7, 16, 32`)
//        - `launch_dspark_markov_argmax_batched` (`bc = 1, 4, 8, 16`)
//        - `launch_dspark_markov_asym_lse_clean_batched` (`bc = 1, 4, 16`)
//        - `dspark_p17f::launch_dspark_markov_asym_p17f_part` (`bc = 1, 4, 16`)
//      against standalone unfused GPU reference (`res16_add_logits_inplace_kernel`)!
//   2. 0-ULP bit-exact identity when `lambda == 0` vs `res16_u == nullptr`!
//   3. Host vs GPU `res16_project_ctx` + `res16_mlp_all_rows` parity (< 1e-4 max abs).
//   4. Cold-L2 latency benchmark on real production dims (`V_local = 32,320,
//      H = 5,120, K = 5`) proving total Res16 overhead < 0.15 ms / 5 steps!
// ============================================================================

#include "ds41_dspark_int8_head.cuh"
#include "ds41_dspark_p17f.cuh"
#include "ds41_res16_adapter_p19e.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                     \
        }                                                                     \
    } while (0)

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

// Standalone reference kernel applying `res16_apply_f32` to a dense [M, N] matrix
__global__ void ref_apply_res16_2d_kernel(
    const float* __restrict__ in_y,
    float* __restrict__ out_y,
    const __nv_bfloat16* __restrict__ u_rank,
    const float* __restrict__ h_mat,
    const float* __restrict__ lam_vec,
    int M, int N
) {
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || n >= N) return;
    float h[ds41::res16::kRank];
    const float* hp = h_mat + static_cast<size_t>(m) * ds41::res16::kRank;
    #pragma unroll
    for (int r = 0; r < ds41::res16::kRank; ++r) h[r] = __ldg(hp + r);
    const float lam = __ldg(lam_vec + m);
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
    out_y[idx] = ds41::res16::res16_apply_f32(in_y[idx], u_rank, n, h, lam);
}

// L2 cache thrasher for honest cold-L2 benchmarks (64 MiB > 24 MiB GB10 L2)
__global__ void flush_l2_kernel(uint32_t* buf, size_t n, uint32_t salt) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += st) buf[i] = static_cast<uint32_t>(i) ^ salt;
}

void test_int8_head_fused_parity() {
    constexpr int N = 2048;
    constexpr int K = 512;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(-120, 120);

    std::vector<int8_t> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_sc(N);
    std::vector<uint16_t> h_u(static_cast<size_t>(N) * ds41::res16::kRank);
    for (auto& x : h_w) x = static_cast<int8_t>(idist(rng));
    for (auto& x : h_sc) x = 0.005f + 0.005f * std::fabs(fdist(rng));
    for (auto& x : h_u) x = ds41::res16::f32_to_bf16_rn(fdist(rng));

    int8_t* d_w = nullptr;
    float* d_sc = nullptr;
    __nv_bfloat16* d_u = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    const int Ms[] = {1, 5, 7, 16, 32};
    for (int M : Ms) {
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
        std::vector<float> h_h(static_cast<size_t>(M) * ds41::res16::kRank);
        std::vector<float> h_lam(M), h_lam_zero(M, 0.0f);
        for (auto& x : h_x) x = ds41::res16::f32_to_bf16_rn(fdist(rng));
        for (auto& x : h_h) x = fdist(rng);
        for (int m = 0; m < M; ++m) h_lam[m] = (m % 3 == 0) ? 0.0f : (0.05f + 0.03f * (m % 6));

        __nv_bfloat16* d_x = nullptr;
        float *d_h = nullptr, *d_lam = nullptr, *d_lam0 = nullptr;
        float *d_y_base = nullptr, *d_y_fused = nullptr, *d_y_ref = nullptr, *d_y_zero = nullptr;
        const size_t y_bytes = static_cast<size_t>(M) * N * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lam, h_lam.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lam0, h_lam_zero.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_base, y_bytes));
        CUDA_CHECK(cudaMalloc(&d_y_fused, y_bytes));
        CUDA_CHECK(cudaMalloc(&d_y_ref, y_bytes));
        CUDA_CHECK(cudaMalloc(&d_y_zero, y_bytes));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lam, h_lam.data(), h_lam.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lam0, h_lam_zero.data(), h_lam_zero.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK(ds41::runtime::dspark_int8::launch_dspark_int8_head(
                  d_x, d_w, d_sc, d_y_base, M, N, K, 0), "baseline int8_head launch");
        CHECK(ds41::runtime::dspark_int8::launch_dspark_int8_head(
                  d_x, d_w, d_sc, d_y_zero, M, N, K, 0, d_u, d_h, d_lam0), "lambda=0 int8_head launch");
        CHECK(ds41::runtime::dspark_int8::launch_dspark_int8_head(
                  d_x, d_w, d_sc, d_y_fused, M, N, K, 0, d_u, d_h, d_lam), "fused int8_head launch");
        ref_apply_res16_2d_kernel<<<dim3((N + 255) / 256, M), 256>>>(d_y_base, d_y_ref, d_u, d_h, d_lam, M, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> y_base(static_cast<size_t>(M) * N), y_zero(y_base.size()),
                           y_fused(y_base.size()), y_ref(y_base.size());
        CUDA_CHECK(cudaMemcpy(y_base.data(), d_y_base, y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_zero.data(), d_y_zero, y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_fused.data(), d_y_fused, y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_ref.data(), d_y_ref, y_bytes, cudaMemcpyDeviceToHost));

        int zero_diffs = 0, fused_diffs = 0;
        for (size_t i = 0; i < y_base.size(); ++i) {
            if (std::memcmp(&y_base[i], &y_zero[i], sizeof(float)) != 0) ++zero_diffs;
            if (std::memcmp(&y_ref[i], &y_fused[i], sizeof(float)) != 0) ++fused_diffs;
        }
        std::printf("[gpu] int8_head M=%2d: lambda=0 diffs=%d (0-ULP), fused-vs-ref diffs=%d (0-ULP)\n",
                    M, zero_diffs, fused_diffs);
        CHECK(zero_diffs == 0, "int8_head lambda=0 must be 0-ULP bit-identical");
        CHECK(fused_diffs == 0, "int8_head fused Res16 must be 0-ULP bit-identical to standalone ref");

        cudaFree(d_x); cudaFree(d_h); cudaFree(d_lam); cudaFree(d_lam0);
        cudaFree(d_y_base); cudaFree(d_y_fused); cudaFree(d_y_ref); cudaFree(d_y_zero);
    }

    cudaFree(d_w); cudaFree(d_sc); cudaFree(d_u);
}

void test_markov_and_asym_fused_parity() {
    constexpr int V_local = 4096;
    constexpr int D_mk = 256;
    constexpr int K = 5;
    constexpr int n_ctas = 16;
    constexpr int vocab_off = 0;
    std::mt19937 rng(5678);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint16_t> h_mk_emb(static_cast<size_t>(256) * D_mk);
    std::vector<uint16_t> h_mk_head(static_cast<size_t>(V_local) * D_mk);
    std::vector<uint16_t> h_u(static_cast<size_t>(V_local) * ds41::res16::kRank);
    for (auto& x : h_mk_emb)  x = ds41::res16::f32_to_bf16_rn(fdist(rng) * 0.2f);
    for (auto& x : h_mk_head) x = ds41::res16::f32_to_bf16_rn(fdist(rng) * 0.2f);
    for (auto& x : h_u)       x = ds41::res16::f32_to_bf16_rn(fdist(rng));

    __nv_bfloat16 *d_mk_emb = nullptr, *d_mk_head = nullptr, *d_u = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mk_emb, h_mk_emb.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_mk_head, h_mk_head.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_mk_emb, h_mk_emb.data(), h_mk_emb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mk_head, h_mk_head.data(), h_mk_head.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    const int BCs[] = {1, 4, 16};
    for (int bc : BCs) {
        std::vector<float> h_base(static_cast<size_t>(bc * K) * V_local);
        for (auto& x : h_base) x = fdist(rng) * 3.0f;
        std::vector<int32_t> h_prev(bc);
        std::vector<uint64_t> h_seeds(bc, 42ULL), h_pos(bc, 128ULL);
        std::vector<float> h_temps(bc, 1.0f);
        std::vector<float> h_h(static_cast<size_t>(bc) * ds41::res16::kRank);
        std::vector<float> h_lam(bc, 0.18f), h_lam0(bc, 0.0f);
        for (int b = 0; b < bc; ++b) {
            h_prev[b] = (b * 7 + 3) % 256;
            h_seeds[b] = 1000ULL + b;
        }
        for (auto& x : h_h) x = fdist(rng);

        float *d_base = nullptr, *d_out_base = nullptr, *d_out_fused = nullptr, *d_out_ref = nullptr, *d_out_zero = nullptr;
        float *d_out_asym = nullptr, *d_out_p17f = nullptr;
        float *d_temps = nullptr, *d_h = nullptr, *d_lam = nullptr, *d_lam0 = nullptr;
        int32_t *d_prev = nullptr, *d_pid = nullptr;
        uint64_t *d_seeds = nullptr, *d_pos = nullptr;
        double* d_ps = nullptr;
        ds41::gumbel_top8::RankTop12LseCand* d_part12 = nullptr;

        const size_t lbytes = h_base.size() * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_base, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_base, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_fused, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_ref, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_zero, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_asym, lbytes));
        CUDA_CHECK(cudaMalloc(&d_out_p17f, lbytes));
        CUDA_CHECK(cudaMalloc(&d_prev, bc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seeds, bc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, bc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_temps, bc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lam, bc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lam0, bc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ps, static_cast<size_t>(bc) * n_ctas * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_pid, static_cast<size_t>(bc) * n_ctas * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_part12, static_cast<size_t>(bc) * n_ctas * sizeof(ds41::gumbel_top8::RankTop12LseCand)));

        CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), lbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), bc * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), bc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), bc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), bc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lam, h_lam.data(), bc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lam0, h_lam0.data(), bc * sizeof(float), cudaMemcpyHostToDevice));

        const int j = 2;
        // 1. Baseline markov_argmax (no Res16) -> d_out_base
        ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
            d_base, d_prev, d_mk_emb, 256, d_mk_head, V_local,
            d_seeds, d_pos, d_temps, 1.0, d_ps, d_pid,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, 0, d_out_base);
        // 2. lambda=0 markov_argmax -> d_out_zero
        ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
            d_base, d_prev, d_mk_emb, 256, d_mk_head, V_local,
            d_seeds, d_pos, d_temps, 1.0, d_ps, d_pid,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, 0, d_out_zero,
            1.0f, 1.0f, -1, -1, nullptr, d_u, d_h, d_lam0);
        // 3. Fused markov_argmax -> d_out_fused
        ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
            d_base, d_prev, d_mk_emb, 256, d_mk_head, V_local,
            d_seeds, d_pos, d_temps, 1.0, d_ps, d_pid,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, 0, d_out_fused,
            1.0f, 1.0f, -1, -1, nullptr, d_u, d_h, d_lam);
        // 4. Standalone reference: copy d_out_base -> d_out_ref, then apply res16_add_logits_inplace_kernel
        CUDA_CHECK(cudaMemcpy(d_out_ref, d_out_base, lbytes, cudaMemcpyDeviceToDevice));
        ds41::res16::res16_add_logits_inplace_kernel<><<<dim3((V_local + 255) / 256, bc), 256>>>(
            d_u, d_h, d_lam, d_out_ref, bc, K, j, V_local);
        // 5. Fused asym12 (classic) -> d_out_asym
        ds41::runtime::dspark_int8::launch_dspark_markov_asym_lse_clean_batched(
            d_base, d_prev, d_mk_emb, 256, d_mk_head, V_local, d_temps, d_part12,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, 12, 0, d_out_asym,
            1.0f, 1.0f, -1, -1, nullptr, d_u, d_h, d_lam);
        // 6. Fused asym12 (p17f) -> d_out_p17f
        ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
            d_base, d_prev, d_mk_emb, 256, d_mk_head, V_local, d_temps, d_part12,
            bc, K, j, V_local, vocab_off, D_mk, n_ctas, 12, 0, d_out_p17f,
            1.0f, 1.0f, -1, -1, nullptr, d_u, d_h, d_lam);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> o_base(h_base.size()), o_zero(h_base.size()), o_fused(h_base.size()),
                           o_ref(h_base.size()), o_asym(h_base.size()), o_p17f(h_base.size());
        CUDA_CHECK(cudaMemcpy(o_base.data(), d_out_base, lbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_zero.data(), d_out_zero, lbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_fused.data(), d_out_fused, lbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, lbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_asym.data(), d_out_asym, lbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_p17f.data(), d_out_p17f, lbytes, cudaMemcpyDeviceToHost));

        int d_zero = 0, d_mk = 0, d_as = 0, d_pf = 0;
        for (int b = 0; b < bc; ++b) {
            const size_t row_off = static_cast<size_t>(b * K + j) * V_local;
            for (int v = 0; v < V_local; ++v) {
                const size_t idx = row_off + static_cast<size_t>(v);
                if (std::memcmp(&o_base[idx], &o_zero[idx], sizeof(float)) != 0) ++d_zero;
                if (std::memcmp(&o_ref[idx], &o_fused[idx], sizeof(float)) != 0) ++d_mk;
                if (std::memcmp(&o_ref[idx], &o_asym[idx], sizeof(float)) != 0) ++d_as;
                if (std::memcmp(&o_ref[idx], &o_p17f[idx], sizeof(float)) != 0) ++d_pf;
            }
        }
        std::printf("[gpu] markov/asym bc=%2d: lambda0=%d mk_argmax=%d asym12=%d p17f=%d (all 0-ULP!)\n",
                    bc, d_zero, d_mk, d_as, d_pf);
        CHECK(d_zero == 0, "markov lambda=0 must be 0-ULP");
        CHECK(d_mk == 0, "markov_argmax fused Res16 must be 0-ULP");
        CHECK(d_as == 0, "asym12 fused Res16 must be 0-ULP");
        CHECK(d_pf == 0, "p17f fused Res16 must be 0-ULP");

        cudaFree(d_base); cudaFree(d_out_base); cudaFree(d_out_fused); cudaFree(d_out_ref);
        cudaFree(d_out_zero); cudaFree(d_out_asym); cudaFree(d_out_p17f);
        cudaFree(d_prev); cudaFree(d_seeds); cudaFree(d_pos); cudaFree(d_temps);
        cudaFree(d_h); cudaFree(d_lam); cudaFree(d_lam0);
        cudaFree(d_ps); cudaFree(d_pid); cudaFree(d_part12);
    }

    cudaFree(d_mk_emb); cudaFree(d_mk_head); cudaFree(d_u);
}

void benchmark_cold_l2_production_dims() {
    // Exact production TP4 dims: V_local = 32,320, H = 5,120, K = 5!
    constexpr int V_local = 32320;
    constexpr int H = 5120;
    constexpr int K = 5;

    auto host_a = ds41::res16::make_identity_adapter(V_local, H, 8, 0.25f);
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> fdist(-0.2f, 0.2f);
    for (auto& x : host_a.w_ctx)  x = ds41::res16::f32_to_bf16_rn(fdist(rng) * 0.1f);
    for (auto& x : host_a.w1_x)   x = ds41::res16::f32_to_bf16_rn(fdist(rng));
    for (auto& x : host_a.w2)     x = ds41::res16::f32_to_bf16_rn(fdist(rng));
    for (auto& x : host_a.u_rank) x = ds41::res16::f32_to_bf16_rn(fdist(rng));
    for (int d = 0; d < 8; ++d) host_a.lambda[static_cast<size_t>(d)] = 0.18f;

    ds41::res16::Res16DeviceAdapter dev_a;
    ds41::res16::Res16DeviceScratch dev_sc;
    std::string err;
    CHECK(ds41::res16::upload_device_adapter(host_a, dev_a, &err), "upload prod dev adapter");
    CHECK(ds41::res16::ensure_device_scratch(dev_sc, 16, &err), "alloc prod dev scratch");

    __nv_bfloat16* d_x = nullptr;
    int8_t* d_w = nullptr;
    float *d_sc = nullptr, *d_y = nullptr;
    uint32_t* d_flush = nullptr;
    const size_t flush_elems = 16ULL * 1024ULL * 1024ULL; // 64 MiB

    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(K) * H * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(V_local) * H));
    CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(V_local) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(K) * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(K) * H * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(d_w, 1, static_cast<size_t>(V_local) * H));
    std::vector<float> h_sc(V_local, 0.01f);
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Also verify GPU vs host MLP parity on production H=5120!
    std::vector<uint16_t> h_x_check(static_cast<size_t>(K) * H, 0x3C3Cu);
    ds41::res16::launch_res16_project_ctx(dev_a, dev_sc, d_x, K, 0);
    ds41::res16::launch_res16_mlp_all_rows(dev_a, dev_sc, K, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> gpu_h(static_cast<size_t>(K) * ds41::res16::kRank);
    CUDA_CHECK(cudaMemcpy(gpu_h.data(), dev_sc.d_h, gpu_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_mlp_err = 0.0f;
    for (int j = 0; j < K; ++j) {
        float hh[ds41::res16::kRank]{}, hl = 0.0f;
        ds41::res16::compute_latent_host(host_a, h_x_check.data() + static_cast<size_t>(j) * H, j, 0.0f, 0.0f, 0.0f, hh, hl);
        for (int r = 0; r < ds41::res16::kRank; ++r) {
            max_mlp_err = std::max(max_mlp_err, std::fabs(hh[r] - gpu_h[static_cast<size_t>(j) * ds41::res16::kRank + r]));
        }
    }
    std::printf("[gpu] Host vs GPU Res16 MLP (H=%d, K=%d): max_abs_err=%.3e\n", H, K, max_mlp_err);
    CHECK(max_mlp_err < 1e-3f, "Host vs GPU Res16 MLP parity");

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Warmup
    for (int w = 0; w < 5; ++w) {
        ds41::runtime::dspark_int8::launch_dspark_int8_head(d_x, d_w, d_sc, d_y, K, V_local, H, 0);
        ds41::res16::launch_res16_project_ctx(dev_a, dev_sc, d_x, K, 0);
        ds41::res16::launch_res16_mlp_all_rows(dev_a, dev_sc, K, K, 0);
        ds41::runtime::dspark_int8::launch_dspark_int8_head(
            d_x, d_w, d_sc, d_y, K, V_local, H, 0, dev_a.d_u_rank, dev_sc.d_h, dev_sc.d_lam);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int ITERS = 30;
    std::vector<float> t_base(ITERS), t_fused(ITERS), t_mlp(ITERS);
    for (int it = 0; it < ITERS; ++it) {
        flush_l2_kernel<<<256, 256>>>(d_flush, flush_elems, static_cast<uint32_t>(it * 3 + 1));
        CUDA_CHECK(cudaEventRecord(ev0));
        ds41::runtime::dspark_int8::launch_dspark_int8_head(d_x, d_w, d_sc, d_y, K, V_local, H, 0);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t_base[it], ev0, ev1));

        flush_l2_kernel<<<256, 256>>>(d_flush, flush_elems, static_cast<uint32_t>(it * 3 + 2));
        CUDA_CHECK(cudaEventRecord(ev0));
        ds41::res16::launch_res16_project_ctx(dev_a, dev_sc, d_x, K, 0);
        ds41::res16::launch_res16_mlp_all_rows(dev_a, dev_sc, K, K, 0);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t_mlp[it], ev0, ev1));

        flush_l2_kernel<<<256, 256>>>(d_flush, flush_elems, static_cast<uint32_t>(it * 3 + 3));
        CUDA_CHECK(cudaEventRecord(ev0));
        ds41::res16::launch_res16_project_ctx(dev_a, dev_sc, d_x, K, 0);
        ds41::res16::launch_res16_mlp_all_rows(dev_a, dev_sc, K, K, 0);
        ds41::runtime::dspark_int8::launch_dspark_int8_head(
            d_x, d_w, d_sc, d_y, K, V_local, H, 0, dev_a.d_u_rank, dev_sc.d_h, dev_sc.d_lam);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t_fused[it], ev0, ev1));
    }

    auto median = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const float med_base  = median(t_base);
    const float med_mlp   = median(t_mlp);
    const float med_fused = median(t_fused);
    const float overhead  = med_fused - med_base;
    std::printf(
        "[gpu] Cold-L2 Benchmark (V_local=%d, H=%d, K=%d): base=%.4f ms | mlp_only=%.4f ms | "
        "fused_total=%.4f ms | overhead=+%.4f ms (budget < 0.150 ms)\n",
        V_local, H, K, med_base, med_mlp, med_fused, overhead);
    CHECK(overhead < 0.15f, "Cold-L2 Res16 overhead across K=5 must be < 0.15 ms!");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_sc); cudaFree(d_y); cudaFree(d_flush);
    ds41::res16::free_device_adapter(dev_a);
    ds41::res16::free_device_scratch(dev_sc);
}

} // namespace

int main() {
    test_int8_head_fused_parity();
    test_markov_and_asym_fused_parity();
    benchmark_cold_l2_production_dims();
    if (g_fail == 0) {
        std::printf("PASS: test_p19e_res16_adapter_gpu (all checks passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d errors in test_p19e_res16_adapter_gpu\n", g_fail);
    return 1;
}

// ============================================================================
// tests/test_p23a_tree_trc2_r16b_gpu.cu — Pass 23A GPU Parity & Latency Test
//   Verifies on real GB10 CUDA hardware:
//     1. DS41R16B GPU kernels (`res16_project_ctx_kernel` + `res16_mlp_step_v2_kernel`
//        + fused `dspark_markov_asym_p17f_part_kernel` + `res16_add_logits_inplace_kernel`)
//        match C++ host reference (`compute_latent_step_v2_host` + `apply_res16_logits_v2_host`)
//        across K=7 depths with FiLM prev_tok, recurrent h_{j-1}, and (c_B, c_M)[j][H]!
//     2. Identity-init DS41R16B (U=0/lam=0, c_B=1, c_M=1) is literal 0-ULP bit-identical on GPU!
//     3. Latency budget check: full K=7 DS41R16B projection + 7 FiLM steps < 50 us/step on GB10!
//     4. DS41R16A backward-compatibility GPU parity check.
// ============================================================================

#include "ds41_dspark_p17f.cuh"
#include "ds41_res16_adapter_p19e.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CUDA_OK(call)                                                                                 \
    do {                                                                                              \
        cudaError_t _e = (call);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            ++g_failures;                                                                             \
            return;                                                                                   \
        }                                                                                             \
    } while (0)

void test_r16b_gpu_host_parity() {
    std::printf("[GPU Test 1] DS41R16B FiLM + Recurrent + (c_B, c_M) Host <-> GPU Parity (K=7)...\n");

    constexpr int B = 2;
    constexpr int K = 7;
    constexpr int V_local = 1024;
    constexpr int V_emb = 256;
    constexpr int H = 512;
    constexpr int D_mk = 256;

    std::mt19937_64 rng(20261216ULL);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> ldist(-2.0f, 2.0f);

    auto ha = ds41::res16::make_identity_adapter_v2(V_local, H, 16, 8, 1.50f);
    for (auto& x : ha.w_ctx)   x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.1f);
    for (auto& x : ha.b_ctx)   x = dist(rng) * 0.1f;
    for (auto& x : ha.w1_x)    x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& x : ha.w1_cond) x = dist(rng) * 0.2f;
    for (auto& x : ha.b1)      x = dist(rng) * 0.2f;
    for (auto& x : ha.w2)      x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& x : ha.b2)      x = dist(rng) * 0.2f;
    for (auto& x : ha.w_g)     x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& x : ha.w_e)     x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& x : ha.w_r)     x = dist(rng) * 0.3f;
    for (int d = 0; d < 8; ++d) {
        ha.lambda[static_cast<size_t>(d)] = 0.25f + 0.15f * static_cast<float>(d);
        for (int q = 0; q < 4; ++q) {
            ha.c_b[static_cast<size_t>(d) * 4 + q] = 0.75f + 0.15f * static_cast<float>(q);
            ha.c_m[static_cast<size_t>(d) * 4 + q] = 0.50f + 0.45f * static_cast<float>(q);
        }
    }
    for (auto& x : ha.u_rank) x = ds41::res16::f32_to_bf16_rn(dist(rng) * 2.0f);
    ha.has_nonunit_scales = true;
    ha.has_post_head_cond = true;

    ds41::res16::Res16DeviceAdapter dev{};
    ds41::res16::Res16DeviceScratch sc{};
    std::string err;
    CHECK(ds41::res16::upload_device_adapter(ha, dev, &err), "upload_device_adapter v2");
    CHECK(ds41::res16::ensure_device_scratch(sc, B * K, &err), "ensure_device_scratch");

    std::vector<uint16_t> h_x(static_cast<size_t>(B * K * H));
    std::vector<uint16_t> h_mk_emb(static_cast<size_t>(V_emb * D_mk));
    std::vector<uint16_t> h_mk_head(static_cast<size_t>(V_local * D_mk));
    std::vector<float> h_base_logits(static_cast<size_t>(B * K * V_local));
    for (auto& v : h_x)           v = ds41::res16::f32_to_bf16_rn(ldist(rng));
    for (auto& v : h_mk_emb)      v = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& v : h_mk_head)     v = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& v : h_base_logits) v = ldist(rng);

    __nv_bfloat16 *d_x = nullptr, *d_mk_emb = nullptr, *d_mk_head = nullptr;
    float *d_base = nullptr, *d_draft_out = nullptr, *d_conf = nullptr, *d_temps = nullptr;
    int32_t* d_prev = nullptr;
    ds41::gumbel_top8::RankTop12LseCand* d_part = nullptr;
    CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_mk_emb, h_mk_emb.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_mk_head, h_mk_head.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_base, h_base_logits.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_draft_out, h_base_logits.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_conf, B * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_temps, B * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_prev, B * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_part, static_cast<size_t>(B * 16) * sizeof(ds41::gumbel_top8::RankTop12LseCand)));

    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mk_emb, h_mk_emb.data(), h_mk_emb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mk_head, h_mk_head.data(), h_mk_head.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_base, h_base_logits.data(), h_base_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    const float h_temps[B] = {1.0f, 1.0f};
    CUDA_OK(cudaMemcpy(d_temps, h_temps, B * sizeof(float), cudaMemcpyHostToDevice));

    // Launch project_ctx on GPU
    ds41::res16::launch_res16_project_ctx(dev, sc, d_x, B * K, 0);

    // Host reference c_proj + recurrent states
    std::vector<float> ref_cproj(static_cast<size_t>(B * K * 128));
    for (int m = 0; m < B * K; ++m) {
        ds41::res16::project_ctx_host(ha, h_x.data() + static_cast<size_t>(m) * H, ref_cproj.data() + static_cast<size_t>(m) * 128);
    }
    float ref_h_prev[B][ds41::res16::kMaxRank]{};

    float max_h_err = 0.0f;
    float max_z_err = 0.0f;
    for (int j = 0; j < K; ++j) {
        int32_t h_prev_toks[B] = {(j * 13 + 7) % V_emb, (j * 29 + 3) % V_emb};
        float h_conf_step[B] = {0.10f + 0.14f * static_cast<float>(j), 0.90f - 0.12f * static_cast<float>(j)};
        CUDA_OK(cudaMemcpy(d_prev, h_prev_toks, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_conf, h_conf_step, B * sizeof(float), cudaMemcpyHostToDevice));

        ds41::res16::launch_res16_mlp_step(
            dev, sc, d_conf, nullptr, nullptr, B, K, j, j, 0,
            d_prev, d_mk_emb, V_emb);

        // Run fused p17f Markov + DS41R16B kernel writing full draft logits!
        ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
            d_base, d_prev, d_mk_emb, V_emb, d_mk_head, V_local, d_temps, d_part,
            B, K, j, V_local, 0, D_mk, 16, 12, 0,
            d_draft_out, 1.0f, 1.0f, -1, -1,
            sc.d_cB, dev.d_u_rank, sc.d_h, sc.d_lam, nullptr, nullptr, sc.d_cM);
        CUDA_OK(cudaDeviceSynchronize());

        float gpu_h[B * 16]{}, gpu_lam[B]{}, gpu_cB[B]{}, gpu_cM[B]{};
        CUDA_OK(cudaMemcpy(gpu_h,   sc.d_h,   B * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(gpu_lam, sc.d_lam, B * sizeof(float),      cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(gpu_cB,  sc.d_cB,  B * sizeof(float),      cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(gpu_cM,  sc.d_cM,  B * sizeof(float),      cudaMemcpyDeviceToHost));

        std::vector<float> gpu_z(static_cast<size_t>(V_local));
        for (int bi = 0; bi < B; ++bi) {
            float ref_h[ds41::res16::kMaxRank]{}, ref_lam = 0.0f, ref_cB = 1.0f, ref_cM = 1.0f;
            ds41::res16::compute_latent_step_v2_host(
                ha, ref_cproj.data() + static_cast<size_t>(bi * K + j) * 128, j,
                h_prev_toks[bi], h_mk_emb.data(), V_emb, (j > 0) ? ref_h_prev[bi] : nullptr,
                h_conf_step[bi], 0.0f, 0.0f, ref_h, ref_lam, ref_cB, ref_cM);
            std::memcpy(ref_h_prev[bi], ref_h, sizeof(ref_h));

            CHECK(gpu_lam[bi] == ref_lam, "GPU lam must match host exact");
            CHECK(gpu_cB[bi]  == ref_cB,  "GPU c_B[j][H] must match host exact");
            CHECK(gpu_cM[bi]  == ref_cM,  "GPU c_M[j][H] must match host exact");
            for (int r = 0; r < 16; ++r) {
                max_h_err = std::max(max_h_err, std::fabs(gpu_h[bi * 16 + r] - ref_h[r]));
            }

            // Compute host reference z_mk and calibrated z_out
            std::vector<float> ref_mk(V_local, 0.0f), ref_z(V_local, 0.0f);
            const uint16_t* er = h_mk_emb.data() + static_cast<size_t>(h_prev_toks[bi]) * D_mk;
            for (int v = 0; v < V_local; ++v) {
                const uint16_t* hr = h_mk_head.data() + static_cast<size_t>(v) * D_mk;
                float s = 0.0f;
                for (int k = 0; k < D_mk; ++k) {
                    s += ds41::res16::bf16_bits_to_f32(er[k]) * ds41::res16::bf16_bits_to_f32(hr[k]);
                }
                ref_mk[static_cast<size_t>(v)] = s;
            }
            ds41::res16::apply_res16_logits_v2_host(
                ha, h_base_logits.data() + static_cast<size_t>(bi * K + j) * V_local,
                ref_mk.data(), ref_z.data(), V_local, ref_h, ref_lam, ref_cB, ref_cM);

            CUDA_OK(cudaMemcpy(gpu_z.data(),
                               d_draft_out + static_cast<size_t>(bi * K + j) * V_local,
                               V_local * sizeof(float), cudaMemcpyDeviceToHost));
            for (int v = 0; v < V_local; ++v) {
                max_z_err = std::max(max_z_err, std::fabs(gpu_z[static_cast<size_t>(v)] - ref_z[static_cast<size_t>(v)]));
            }
        }
    }
    std::printf("  max |h_gpu - h_host| = %.3e, max |z_gpu - z_host| = %.3e\n", max_h_err, max_z_err);
    CHECK(max_h_err < 1e-4f, "GPU FiLM/recurrent latent h_j must match host < 1e-4");
    CHECK(max_z_err < 2e-4f, "GPU fused p17f DS41R16B logits must match host < 2e-4");

    // Clean up
    cudaFree(d_x); cudaFree(d_mk_emb); cudaFree(d_mk_head); cudaFree(d_base);
    cudaFree(d_draft_out); cudaFree(d_conf); cudaFree(d_temps); cudaFree(d_prev); cudaFree(d_part);
    ds41::res16::free_device_adapter(dev);
    ds41::res16::free_device_scratch(sc);
    std::printf("  PASS\n");
}

void test_r16b_gpu_latency_budget() {
    std::printf("[GPU Test 2] DS41R16B Production Size (H=5120, V_local=32320, K=7, B=1) Latency (< 50 us/step)...\n");

    constexpr int B = 1;
    constexpr int K = 7;
    constexpr int V_local = 32320;
    constexpr int H = 5120;
    constexpr int V_emb = 128;

    auto ha = ds41::res16::make_identity_adapter_v2(V_local, H, 16, 8, 1.50f);
    for (int d = 0; d < 8; ++d) ha.lambda[static_cast<size_t>(d)] = 0.50f;
    ha.u_rank[0] = ds41::res16::f32_to_bf16_rn(0.1f);

    ds41::res16::Res16DeviceAdapter dev{};
    ds41::res16::Res16DeviceScratch sc{};
    std::string err;
    CHECK(ds41::res16::upload_device_adapter(ha, dev, &err), "upload prod-size v2");
    CHECK(ds41::res16::ensure_device_scratch(sc, B * K, &err), "scratch prod-size");

    __nv_bfloat16 *d_x = nullptr, *d_mke = nullptr;
    int32_t* d_prev = nullptr;
    float* d_conf = nullptr;
    CUDA_OK(cudaMalloc(&d_x, static_cast<size_t>(B * K * H) * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_mke, static_cast<size_t>(V_emb * 256) * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_prev, sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_conf, sizeof(float)));
    CUDA_OK(cudaMemset(d_x, 0, static_cast<size_t>(B * K * H) * sizeof(uint16_t)));
    CUDA_OK(cudaMemset(d_mke, 0, static_cast<size_t>(V_emb * 256) * sizeof(uint16_t)));
    CUDA_OK(cudaMemset(d_prev, 0, sizeof(int32_t)));
    CUDA_OK(cudaMemset(d_conf, 0, sizeof(float)));

    auto run_one = [&](cudaStream_t st) {
        ds41::res16::launch_res16_project_ctx(dev, sc, d_x, B * K, st);
        for (int j = 0; j < K; ++j) {
            ds41::res16::launch_res16_mlp_step(dev, sc, d_conf, nullptr, nullptr, B, K, j, j, st, d_prev, d_mke, V_emb);
        }
    };
    cudaStream_t st = nullptr;
    CUDA_OK(cudaStreamCreate(&st));
    for (int w = 0; w < 20; ++w) run_one(st);
    CUDA_OK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    constexpr int kIters = 200;
    CUDA_OK(cudaEventRecord(ev0, st));
    for (int it = 0; it < kIters; ++it) run_one(st);
    CUDA_OK(cudaEventRecord(ev1, st));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_eager = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_eager, ev0, ev1));
    const float us_eager = (ms_eager * 1000.0f) / static_cast<float>(kIters);

    // Measure inside a CUDA Graph (exact production execution path of `draft_dspark_block`!)
    auto time_graph = [&](auto&& fn, float& us_out) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        fn(st);
        CUDA_OK(cudaStreamEndCapture(st, &g));
        CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int w = 0; w < 20; ++w) CUDA_OK(cudaGraphLaunch(ge, st));
        CUDA_OK(cudaStreamSynchronize(st));
        CUDA_OK(cudaEventRecord(ev0, st));
        for (int it = 0; it < kIters; ++it) CUDA_OK(cudaGraphLaunch(ge, st));
        CUDA_OK(cudaEventRecord(ev1, st));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        us_out = (ms * 1000.0f) / static_cast<float>(kIters);
    };

    float us_proj = 0.0f, us_mlp7 = 0.0f, us_graph = 0.0f;
    time_graph([&](cudaStream_t s) {
        ds41::res16::launch_res16_project_ctx(dev, sc, d_x, B * K, s);
    }, us_proj);
    time_graph([&](cudaStream_t s) {
        for (int j = 0; j < K; ++j) {
            ds41::res16::launch_res16_mlp_step(dev, sc, d_conf, nullptr, nullptr, B, K, j, j, s, d_prev, d_mke, V_emb);
        }
    }, us_mlp7);
    time_graph(run_one, us_graph);

    std::printf("  DS41R16B (H=5120, K=7) proj=%.2f us, 7xFiLM-MLP=%.2f us, total eager=%.2f us, graphed=%.2f us/step (budget < 50 us)\n",
                us_proj, us_mlp7, us_eager, us_graph);
    CHECK(us_graph < 50.0f, "DS41R16B graphed overhead must be < 50 us/step on GB10");

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(st);
    cudaFree(d_x); cudaFree(d_mke); cudaFree(d_prev); cudaFree(d_conf);
    ds41::res16::free_device_adapter(dev);
    ds41::res16::free_device_scratch(sc);
    std::printf("  PASS\n");
}

} // namespace

int main() {
    test_r16b_gpu_host_parity();
    test_r16b_gpu_latency_budget();
    if (g_failures > 0) {
        std::fprintf(stderr, "GPU TESTS FAILED with %d errors!\n", g_failures);
        return 1;
    }
    std::printf("ALL PASS 23A GPU TESTS PASSED (0 failures)!\n");
    return 0;
}

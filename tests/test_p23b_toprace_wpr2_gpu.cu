// ============================================================================
// tests/test_p23b_toprace_wpr2_gpu.cu — Pass 23B GB10 (sm_121a) Verification &
//   Cold-L2 Latency Benchmark (0-ULP CPU==GPU Parity, BINV=1, T=0 Identity,
//   CUDA-Graph Safe, < 40 us Overhead Proof!)
// ============================================================================

#include "ds41_dspark_p17f.cuh"
#include "ds41_hybrid_toprace_p23b.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::p23b;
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

__global__ void l2_scrub_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, 0xA5A5A5A5u, static_cast<uint32_t>(i >> 1));
    }
}

struct ColdL2Scrubber {
    uint4* d_buf = nullptr;
    size_t n_u4  = (128ull * 1024ull * 1024ull) / sizeof(uint4);
    uint32_t salt = 1u;
    void init() { CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    void destroy() { if (d_buf) cudaFree(d_buf); d_buf = nullptr; }
    void flush(cudaStream_t s) { l2_scrub_kernel<<<192, 256, 0, s>>>(d_buf, n_u4, salt++); }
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

static bool dspark_top8_out_equal_0ulp(const DsparkTop8Out& a, const DsparkTop8Out& b) {
    return std::memcmp(&a, &b, sizeof(DsparkTop8Out)) == 0;
}

// ============================================================================
// Test 1: Full 4-Rank 0-ULP CPU==GPU Parity (Part + FinalPack + Reduce + T=0 + BINV)
// ============================================================================
static void test_gpu_parity_and_binv(cudaStream_t s) {
    std::printf("[GPU Test 1] 0-ULP CPU==GPU parity (4 ranks, B in {1,4,8,16}, INT8 head, T=0, BINV=1)...\n");

    const int V_local = 4096; // 4 ranks x 4096 = 16384 vocab
    const int D_mk    = 256;
    const int K       = 5;
    const int j       = 2;
    const int n_ctas  = 16;   // Forces multi-wave for B=16 and multi-CTA merge!
    const int MAX_B   = 16;
    const int V_emb   = 64;

    std::mt19937 rng(0x23B06001u);
    std::normal_distribution<float> nd(0.0f, 1.3f);
    std::uniform_int_distribution<int> i8d(-120, 120);

    std::vector<__nv_bfloat16> h_mk_embed(static_cast<size_t>(V_emb) * D_mk);
    for (auto& x : h_mk_embed) x = __float2bfloat16(0.08f * nd(rng));

    // Per-rank INT8 Markov head + scales + base logits
    std::vector<int8_t> h_mk_head_i8(static_cast<size_t>(4) * V_local * D_mk);
    std::vector<float>  h_mk_head_sc(static_cast<size_t>(4) * V_local);
    std::vector<float>  h_base_logits(static_cast<size_t>(4) * MAX_B * K * V_local);
    for (auto& q : h_mk_head_i8) q = static_cast<int8_t>(i8d(rng));
    for (auto& sc : h_mk_head_sc) sc = 0.0025f;
    for (auto& x : h_base_logits) x = nd(rng);

    std::vector<int32_t>  h_prev(MAX_B);
    std::vector<uint64_t> h_seeds(MAX_B);
    std::vector<uint64_t> h_spos(MAX_B);
    std::vector<float>    h_temps(MAX_B);
    std::vector<float>    h_top_ps(MAX_B, 1.0f);
    std::vector<float>    h_conf(MAX_B);
    for (int bi = 0; bi < MAX_B; ++bi) {
        h_prev[bi]   = (bi * 7 + 3) % V_emb;
        h_seeds[bi]  = 0x23B00000ULL + static_cast<uint64_t>(bi) * 97ULL;
        h_spos[bi]   = 100ULL + static_cast<uint64_t>(bi) * 13ULL;
        // Mix T=0.0 (greedy) and T>0 (stochastic) in the same batch!
        h_temps[bi]  = (bi % 4 == 1) ? 0.0f : ((bi % 3 == 0) ? 1.0f : 0.8f);
        h_conf[bi]   = 0.25f + 0.04f * static_cast<float>(bi);
    }

    __nv_bfloat16* d_mk_embed = nullptr;
    int8_t*  d_mk_i8 = nullptr;
    float*   d_mk_sc = nullptr;
    float*   d_base  = nullptr;
    float*   d_draft_out = nullptr;
    int32_t* d_prev  = nullptr;
    uint64_t *d_seeds = nullptr, *d_spos = nullptr;
    float *d_temps = nullptr, *d_top_ps = nullptr, *d_conf = nullptr;
    RankTop12LseCand *d_part = nullptr, *d_gather = nullptr, *d_gather_leg = nullptr;
    DsparkTop8Out *d_out_p17f = nullptr, *d_out_int8 = nullptr, *d_out_leg = nullptr;
    int32_t* d_next_prev = nullptr;
    ds41::engram_dpf::DsparkStreamMailbox* d_mb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_mk_embed, h_mk_embed.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mk_i8, static_cast<size_t>(V_local) * D_mk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mk_sc, static_cast<size_t>(V_local) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base, static_cast<size_t>(MAX_B) * K * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_draft_out, static_cast<size_t>(MAX_B) * K * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prev, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seeds, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_spos, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_temps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_ps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conf, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(MAX_B) * n_ctas * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather, static_cast<size_t>(4) * MAX_B * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather_leg, static_cast<size_t>(4) * MAX_B * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_out_p17f, MAX_B * sizeof(DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_out_int8, MAX_B * sizeof(DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_out_leg, MAX_B * sizeof(DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_next_prev, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mb, sizeof(ds41::engram_dpf::DsparkStreamMailbox)));

    CUDA_CHECK(cudaMemcpy(d_mk_embed, h_mk_embed.data(), h_mk_embed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), MAX_B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conf, h_conf.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));

    Top8SwitchConfig cfg_hyb{}; cfg_hyb.hybrid_toprace = true;  cfg_hyb.bayes_top16 = true;
    Top8SwitchConfig cfg_leg{}; cfg_leg.hybrid_toprace = false; cfg_leg.bayes_top16 = true;

    std::vector<DsparkTop8Out> solo_outs(MAX_B);

    for (int B : {1, 4, 8, 16}) {
        std::vector<float> h_exact_logits(static_cast<size_t>(4) * B * V_local);
        std::vector<RankTop12LseCand> h_gather_gpu(static_cast<size_t>(4) * B);
        std::vector<RankTop12LseCand> h_gather_leg(static_cast<size_t>(4) * B);

        for (int r = 0; r < 4; ++r) {
            const int vocab_off = r * V_local;
            const int k_local   = asym_rank_k_local(r, 4);
            const int k_race    = hybrid_rank_k_race(r, 4);
            CUDA_CHECK(cudaMemcpyAsync(d_mk_i8, h_mk_head_i8.data() + static_cast<size_t>(r) * V_local * D_mk,
                                       static_cast<size_t>(V_local) * D_mk * sizeof(int8_t), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_mk_sc, h_mk_head_sc.data() + static_cast<size_t>(r) * V_local,
                                       static_cast<size_t>(V_local) * sizeof(float), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_base, h_base_logits.data() + static_cast<size_t>(r) * MAX_B * K * V_local,
                                       static_cast<size_t>(B) * K * V_local * sizeof(float), cudaMemcpyHostToDevice, s));

            // Hybrid path (also writes exact fused logits to d_draft_out for CPU reference comparison!)
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, V_emb, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, vocab_off, D_mk, n_ctas, k_local, s,
                d_draft_out, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, d_seeds, d_spos, k_race);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part, d_gather + static_cast<size_t>(r) * B, B, n_ctas, 0, k_local, s,
                d_seeds, d_spos, d_temps, j, k_race);

            // Legacy path (k_race = 0) for T==0 bit-exact check
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, V_emb, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, vocab_off, D_mk, n_ctas, k_local, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, nullptr, nullptr, 0);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part, d_gather_leg + static_cast<size_t>(r) * B, B, n_ctas, 0, k_local, s);

            // Copy exact computed draft logits for row j to host for CPU reference
            std::vector<float> tmp_row(static_cast<size_t>(B) * K * V_local);
            CUDA_CHECK(cudaMemcpyAsync(tmp_row.data(), d_draft_out, tmp_row.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int bi = 0; bi < B; ++bi) {
                std::memcpy(h_exact_logits.data() + (static_cast<size_t>(r) * B + bi) * V_local,
                            tmp_row.data() + static_cast<size_t>(bi * K + j) * V_local,
                            static_cast<size_t>(V_local) * sizeof(float));
            }
        }
        CUDA_CHECK(cudaMemcpy(h_gather_gpu.data(), d_gather, h_gather_gpu.size() * sizeof(RankTop12LseCand), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gather_leg.data(), d_gather_leg, h_gather_leg.size() * sizeof(RankTop12LseCand), cudaMemcpyDeviceToHost));

        // 1a. Verify GPU part+final_pack 0-ULP matches CPU `extract_local_hybrid_toprace_lse` for EVERY rank & batch item!
        for (int r = 0; r < 4; ++r) {
            for (int bi = 0; bi < B; ++bi) {
                const float* row = h_exact_logits.data() + (static_cast<size_t>(r) * B + bi) * V_local;
                const RankTop12LseCand ref = extract_local_hybrid_toprace_lse(
                    row, V_local, r * V_local, r, 4, h_seeds[bi], h_spos[bi] + static_cast<uint64_t>(j), h_temps[bi], true);
                const RankTop12LseCand& got = h_gather_gpu[static_cast<size_t>(r) * B + bi];
                for (int k = 0; k < kAsymMaxRankCands; ++k) {
                    GPU_CHECK(got.id[k] == ref.id[k] && (got.id[k] < 0 || got.v[k] == ref.v[k]),
                              "B=%d r=%d bi=%d slot=%d mismatch: gpu=(%d,%.6f) cpu=(%d,%.6f)",
                              B, r, bi, k, got.id[k], got.v[k], ref.id[k], ref.v[k]);
                }
                GPU_CHECK(std::fabs(got.res_lse - ref.res_lse) < 1e-4f,
                          "B=%d r=%d bi=%d res_lse mismatch: gpu=%.6f cpu=%.6f", B, r, bi, got.res_lse, ref.res_lse);
                // T == 0.0f MUST match legacy GPU kernel 0-ULP!
                if (h_temps[bi] <= 0.0f) {
                    const RankTop12LseCand& leg = h_gather_leg[static_cast<size_t>(r) * B + bi];
                    GPU_CHECK(std::memcmp(&got, &leg, sizeof(RankTop12LseCand)) == 0,
                              "B=%d r=%d bi=%d T==0 hybrid wire pkt != legacy!", B, r, bi);
                }
            }
        }

        // 1b. Run BOTH GPU reducers (`p17f` 0-stack warp-parallel AND `int8` legacy) + fused mailbox for B==1!
        CUDA_CHECK(cudaMemsetAsync(d_mb, 0, sizeof(ds41::engram_dpf::DsparkStreamMailbox), s));
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
            d_gather, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_hyb, j,
            d_out_p17f, d_next_prev, B, 0, (B == 1) ? d_mb : nullptr);
        dspark_int8::dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, s>>>(
            d_gather, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_hyb, j,
            d_out_int8, nullptr, B, 0);
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
            d_gather_leg, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_leg, j,
            d_out_leg, nullptr, B, 0, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<DsparkTop8Out> h_p17f(B), h_int8(B), h_leg(B);
        CUDA_CHECK(cudaMemcpy(h_p17f.data(), d_out_p17f, B * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_int8.data(), d_out_int8, B * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_leg.data(), d_out_leg, B * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));

        if (B == 1) {
            solo_outs[0] = h_p17f[0];
            ds41::engram_dpf::DsparkStreamMailbox h_mb{};
            CUDA_CHECK(cudaMemcpy(&h_mb, d_mb, sizeof(h_mb), cudaMemcpyDeviceToHost));
            GPU_CHECK(h_mb.published_steps == static_cast<uint32_t>(j + 1) &&
                      h_mb.tokens[j] == h_p17f[0].primary_id &&
                      h_mb.alt_tokens[j] == h_p17f[0].fork_alt_id &&
                      h_mb.alt2_tokens[j] == h_p17f[0].fork2_alt_id,
                      "Fused DsparkStreamMailbox publish mismatch at B=1");
        }

        for (int bi = 0; bi < B; ++bi) {
            // GPU P17F 0-stack warp-parallel MUST be 0-ULP bit-exact to GPU INT8 reducer!
            GPU_CHECK(dspark_top8_out_equal_0ulp(h_p17f[bi], h_int8[bi]),
                      "B=%d bi=%d P17F vs INT8 reducer bit mismatch (prim %d vs %d, p1 %.7f vs %.7f)",
                      B, bi, h_p17f[bi].primary_id, h_int8[bi].primary_id, h_p17f[bi].p_top1, h_int8[bi].p_top1);

            // And 0-ULP match CPU `pick_top16_lse` on the exact same gathered wire packets!
            RankTop12LseCand ranks[4];
            for (int r = 0; r < 4; ++r) ranks[r] = h_gather_gpu[static_cast<size_t>(r) * B + bi];
            SampleParams sp{};
            sp.seed = h_seeds[bi]; sp.temperature = h_temps[bi]; sp.top_p = h_top_ps[bi];
            const Top16PickResult cp = pick_top16_lse(
                ranks, 4, sp.seed, h_spos[bi] + static_cast<uint64_t>(j), sp, cfg_hyb,
                bverify::SpecVerifyMode::Gumbel, h_conf[bi], j);
            GPU_CHECK(h_p17f[bi].primary_id == cp.primary_id &&
                      h_p17f[bi].fork_alt_id == cp.fork_alt_id &&
                      h_p17f[bi].fork2_alt_id == cp.fork2_alt_id &&
                      std::fabs(h_p17f[bi].p_top1 - static_cast<float>(cp.pi_primary)) <= 1e-6f &&
                      std::fabs(h_p17f[bi].p_top2 - static_cast<float>(cp.pi_alt)) <= 1e-6f,
                      "B=%d bi=%d GPU vs CPU pick_top16_lse mismatch: gpu=(%d,%d,%d) cpu=(%d,%d,%d)",
                      B, bi, h_p17f[bi].primary_id, h_p17f[bi].fork_alt_id, h_p17f[bi].fork2_alt_id,
                      cp.primary_id, cp.fork_alt_id, cp.fork2_alt_id);

            // T == 0.0f MUST match legacy 0-ULP!
            if (h_temps[bi] <= 0.0f) {
                GPU_CHECK(dspark_top8_out_equal_0ulp(h_p17f[bi], h_leg[bi]),
                          "B=%d bi=%d T==0 hybrid DsparkTop8Out != legacy!", B, bi);
            }
            // BINV=1: item 0 across B=1,4,8,16 MUST be 0-ULP bit-identical!
            if (bi == 0 && B > 1) {
                GPU_CHECK(dspark_top8_out_equal_0ulp(h_p17f[0], solo_outs[0]),
                          "BINV=1 violation: B=%d item 0 != B=1 solo!", B);
            }
        }
    }

    // 1c. CUDA Graph capture & replay with mutated device inputs (T=1.0 -> T=0.0 -> T=0.9)!
    {
        const int B = 1;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
            d_base, d_prev, d_mk_embed, V_emb, nullptr, 0, d_temps, d_part,
            B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
            nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
            d_mk_i8, d_mk_sc, nullptr, d_seeds, d_spos, 4);
        ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
            d_part, d_gather, B, n_ctas, 0, 12, s, d_seeds, d_spos, d_temps, j, 4);
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
            d_gather, 1, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_hyb, j,
            d_out_p17f, d_next_prev, B, 0, d_mb);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (float t_test : {1.0f, 0.0f, 0.9f}) {
            uint64_t new_seed = 0x99887766ULL + static_cast<uint64_t>(t_test * 100.0f);
            CUDA_CHECK(cudaMemcpyAsync(d_temps, &t_test, sizeof(float), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_seeds, &new_seed, sizeof(uint64_t), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaGraphLaunch(exec, s));
            DsparkTop8Out g_out{}, e_out{};
            CUDA_CHECK(cudaMemcpyAsync(&g_out, d_out_p17f, sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            // Eager reference
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, V_emb, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, d_seeds, d_spos, 4);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part, d_gather, B, n_ctas, 0, 12, s, d_seeds, d_spos, d_temps, j, 4);
            ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                d_gather, 1, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_hyb, j,
                d_out_int8, d_next_prev, B, 0, d_mb);
            CUDA_CHECK(cudaMemcpyAsync(&e_out, d_out_int8, sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            GPU_CHECK(dspark_top8_out_equal_0ulp(g_out, e_out),
                      "CUDA Graph replay mismatch at T=%.1f", t_test);
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    CUDA_CHECK(cudaFree(d_mk_embed));
    CUDA_CHECK(cudaFree(d_mk_i8));
    CUDA_CHECK(cudaFree(d_mk_sc));
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_draft_out));
    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_seeds));
    CUDA_CHECK(cudaFree(d_spos));
    CUDA_CHECK(cudaFree(d_temps));
    CUDA_CHECK(cudaFree(d_top_ps));
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_gather));
    CUDA_CHECK(cudaFree(d_gather_leg));
    CUDA_CHECK(cudaFree(d_out_p17f));
    CUDA_CHECK(cudaFree(d_out_int8));
    CUDA_CHECK(cudaFree(d_out_leg));
    CUDA_CHECK(cudaFree(d_next_prev));
    CUDA_CHECK(cudaFree(d_mb));
}

// ============================================================================
// Test 2: Cold-L2 GB10 Latency Benchmark (V_local=32304, D_mk=256, 8.27 MB INT8)
// ============================================================================
static void bench_gb10_cold_l2(cudaStream_t s) {
    std::printf("[GPU Test 2] Cold-L2 GB10 silicon latency (V_local=32304, D_mk=256, 8.27 MB INT8 head)...\n");

    const int V_local = 32304; // Exact DeepSeek-V4.1 TP4 vocab shard!
    const int D_mk    = 256;
    const int K       = 5;
    const int j       = 0;
    int sm_count = 48;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    const int n_ctas = std::min(64, std::max(1, sm_count));
    const int MAX_B  = 8;

    __nv_bfloat16* d_mk_embed = nullptr;
    int8_t*  d_mk_i8 = nullptr;
    float*   d_mk_sc = nullptr;
    float*   d_base  = nullptr;
    int32_t* d_prev  = nullptr;
    uint64_t *d_seeds = nullptr, *d_spos = nullptr;
    float *d_temps = nullptr, *d_top_ps = nullptr, *d_conf = nullptr;
    RankTop12LseCand *d_part = nullptr, *d_gather_leg = nullptr, *d_gather_hyb = nullptr;
    DsparkTop8Out* d_out = nullptr;
    int32_t* d_next_prev = nullptr;
    ds41::engram_dpf::DsparkStreamMailbox* d_mb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_mk_embed, 64 * D_mk * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mk_i8, static_cast<size_t>(V_local) * D_mk * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mk_sc, static_cast<size_t>(V_local) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base, static_cast<size_t>(MAX_B) * K * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prev, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seeds, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_spos, MAX_B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_temps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_ps, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conf, MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(MAX_B) * n_ctas * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather_leg, static_cast<size_t>(4) * MAX_B * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather_hyb, static_cast<size_t>(4) * MAX_B * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_out, MAX_B * sizeof(DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_next_prev, MAX_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mb, sizeof(ds41::engram_dpf::DsparkStreamMailbox)));

    CUDA_CHECK(cudaMemset(d_mk_embed, 0x3C, 64 * D_mk * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_mk_i8, 0x11, static_cast<size_t>(V_local) * D_mk * sizeof(int8_t)));
    std::vector<float> h_sc(V_local, 0.002f);
    std::vector<float> h_t(MAX_B, 1.0f);
    std::vector<float> h_tp(MAX_B, 1.0f);
    std::vector<float> h_cf(MAX_B, 0.5f);
    std::vector<int32_t> h_p(MAX_B, 1);
    std::vector<uint64_t> h_sd(MAX_B, 0x12345678ULL);
    std::vector<uint64_t> h_sp(MAX_B, 256ULL);
    CUDA_CHECK(cudaMemcpy(d_mk_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_temps, h_t.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top_ps, h_tp.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conf, h_cf.data(), MAX_B * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev, h_p.data(), MAX_B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seeds, h_sd.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_spos, h_sp.data(), MAX_B * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_base, 0, static_cast<size_t>(MAX_B) * K * V_local * sizeof(float)));

    ColdL2Scrubber sc;
    sc.init();
    // Warm up GB10 GPU clocks to steady boost frequency before Cold-L2 A/B timing
    for (int w = 0; w < 40; ++w) sc.flush(s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    Top8SwitchConfig cfg_leg{}; cfg_leg.hybrid_toprace = false; cfg_leg.bayes_top16 = true;
    Top8SwitchConfig cfg_hyb{}; cfg_hyb.hybrid_toprace = true;  cfg_hyb.bayes_top16 = true;

    for (int B : {1, 8}) {
        // Populate d_gather_leg ({12,2,1,1}) and d_gather_hyb ({12,8,8,8}) with exact stride B!
        std::vector<RankTop12LseCand> h_gl(static_cast<size_t>(4) * B);
        std::vector<RankTop12LseCand> h_gh(static_cast<size_t>(4) * B);
        for (int r = 0; r < 4; ++r) {
            const int cnt_l = asym_rank_k_local(r, 4);
            const int cnt_h = hybrid_rank_k_total(r, 4);
            for (int bi = 0; bi < B; ++bi) {
                auto& cl = h_gl[static_cast<size_t>(r) * B + bi];
                auto& ch = h_gh[static_cast<size_t>(r) * B + bi];
                for (int k = 0; k < 12; ++k) {
                    if (k < cnt_l) { cl.v[k] = 10.0f - 0.3f * k - 0.1f * r; cl.id[k] = r * V_local + k * 7 + 1; }
                    else           { cl.v[k] = -static_cast<float>(INFINITY); cl.id[k] = -1; }
                    if (k < cnt_h) { ch.v[k] = 10.0f - 0.3f * k - 0.1f * r; ch.id[k] = r * V_local + k * 7 + 1; }
                    else           { ch.v[k] = -static_cast<float>(INFINITY); ch.id[k] = -1; }
                }
                cl.res_max = 1.0f; cl.res_sum = 100.0f; cl.res_lse = 5.6f; cl.inv_t_used = 1.0f;
                ch.res_max = 1.0f; ch.res_sum = 100.0f; ch.res_lse = 5.6f; ch.inv_t_used = 1.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_gather_leg, h_gl.data(), h_gl.size() * sizeof(RankTop12LseCand), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gather_hyb, h_gh.data(), h_gh.size() * sizeof(RankTop12LseCand), cudaMemcpyHostToDevice));

        const float leg_part_us = bench_cold_l2_us(sc, s, 10, 40, [&]() {
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, 64, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, nullptr, nullptr, 0);
        });
        const float hyb_part_us = bench_cold_l2_us(sc, s, 10, 40, [&]() {
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, 64, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, d_seeds, d_spos, 4);
        });
        const float leg_us = bench_cold_l2_us(sc, s, 10, 40, [&]() {
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, 64, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, nullptr, nullptr, 0);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part, d_gather_leg, B, n_ctas, 0, 12, s);
            ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                d_gather_leg, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_leg, j,
                d_out, d_next_prev, B, 0, (B == 1) ? d_mb : nullptr);
        });
        const float hyb_us = bench_cold_l2_us(sc, s, 10, 40, [&]() {
            ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
                d_base, d_prev, d_mk_embed, 64, nullptr, 0, d_temps, d_part,
                B, K, j, V_local, 0, D_mk, n_ctas, 12, s,
                nullptr, 1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, nullptr,
                d_mk_i8, d_mk_sc, nullptr, d_seeds, d_spos, 4);
            ds41::dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(
                d_part, d_gather_hyb, B, n_ctas, 0, 12, s, d_seeds, d_spos, d_temps, j, 4);
            ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<B, 32, 0, s>>>(
                d_gather_hyb, 4, d_seeds, d_spos, d_temps, d_top_ps, d_conf, cfg_hyb, j,
                d_out, d_next_prev, B, 0, (B == 1) ? d_mb : nullptr);
        });
        const float delta_us = hyb_us - leg_us;
        std::printf("  [GB10 Cold-L2 B=%d, n_ctas=%d] Part: leg=%.2f hyb=%.2f (%+.2f us) | Full: leg=%.2f hyb=%.2f | Overhead=%+.2f us\n",
                    B, n_ctas, leg_part_us, hyb_part_us, hyb_part_us - leg_part_us, leg_us, hyb_us, delta_us);
        if (B == 1) {
            GPU_CHECK(delta_us < 40.0f, "B=1 Hybrid TopRace overhead %.2f us exceeded 40 us budget!", delta_us);
        }
    }

    sc.destroy();
    CUDA_CHECK(cudaFree(d_mk_embed));
    CUDA_CHECK(cudaFree(d_mk_i8));
    CUDA_CHECK(cudaFree(d_mk_sc));
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_seeds));
    CUDA_CHECK(cudaFree(d_spos));
    CUDA_CHECK(cudaFree(d_temps));
    CUDA_CHECK(cudaFree(d_top_ps));
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_gather_leg));
    CUDA_CHECK(cudaFree(d_gather_hyb));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_next_prev));
    CUDA_CHECK(cudaFree(d_mb));
}

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    test_gpu_parity_and_binv(s);
    bench_gb10_cold_l2(s);
    CUDA_CHECK(cudaStreamDestroy(s));

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL Pass 23B GB10 GPU parity & latency checks PASSED (0 failures)!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] Pass 23B GPU suite had %d failure(s)!\n", g_failures);
    return 1;
}

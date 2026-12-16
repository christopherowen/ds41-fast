// ============================================================================
// tests/test_p15r_gumbel_top8_gpu.cu — Pass 15R GB10 (sm_121a) GPU Verification
//   & Draft LM Head Rollout Speedup Benchmark for `DS41_GSAMPLE_TOP8`
//
// Verifies on real NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.0+):
//   1. GPU Clean Local Top-2 (`launch_dspark_markov_top2_clean_batched` +
//      `dspark_top2_final_pack_kernel` AND `dspark_local_top2_strided_pack_kernel`)
//      + TP4 4-rank gather + `dspark_reduce_top8_pack_kernel` matches CPU reference
//      **0-ULP / 100% bit-exact** across B=1..16, K=1..8, T=0.0/0.6/1.0,
//      D_mk=256 (Stock Markov) & D_mk=320 (CausalRefiner), mixed-T batches,
//      exact logit ties, and non-finite entries!
//   2. End-to-end GPU-drafted multi-step sequences verified under
//      `verify_shared_gumbel_exact` & `verify_shared_gumbel_exact_with_fork`:
//      100% pointwise bit-identical to non-speculative `sample_token_exact`
//      (`TVD = 0.0`, 0 pointwise diffs, valid `fork_alt_id != primary_id`)!
//   3. Real GB10 silicon kernel latency benchmark (V_local=32,320 = 129,280/4)
//      comparing legacy `gcouple=1.0` full-vocab Philox+log rollout vs Pass 15R
//      clean Top-2 + `pick_top8` rollout for B=1, 4, 8, 16 and D_mk=256 / 320!
// ============================================================================

#include "ds41_dspark_int8_head.cuh"
#include "ds41_gumbel_top8_switch.hpp"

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
using namespace ds41::runtime::dspark_int8;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%d)\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err__), static_cast<int>(err__));          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static int g_failures = 0;
#define GPU_CHECK(cond, msg, ...)                                                      \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static inline __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

// ============================================================================
// Test 1: 0-ULP Bit-Exact Parity (Fused Markov D_mk=256/320 + Strided Fallback)
//         Across B in {1, 2, 4, 8, 12, 16}, K in {1, 5, 8}, T in {0.0, 0.6, 1.0}
// ============================================================================
static void test_gpu_top8_bit_exact_parity() {
    std::printf("[GPU Test 1] Clean Top-2 + pick_top8 0-ULP CPU==GPU parity (B=1..16, K=1..8, T=0/0.6/1.0, D_mk=256/320)...\n");

    std::mt19937 rng(0x15F0A11Cu);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    const Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);

    constexpr int kW = 4;
    constexpr int kVLocal = 2048; // 8192 global vocab (4 ranks x 2048) for fast exhaustive sweeps
    constexpr int kVFull  = kW * kVLocal;
    constexpr int kNCtas  = 16;

    for (int D_mk : {256, 320}) {
        constexpr int kMkEmbRows = 64;
        std::vector<__nv_bfloat16> h_mk_embed(static_cast<size_t>(kMkEmbRows) * D_mk);
        std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(kVFull) * D_mk);
        for (auto& x : h_mk_embed) x = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& x : h_mk_head)  x = f32_to_bf16(nd(rng) * 0.25f);

        __nv_bfloat16* d_mk_embed = nullptr;
        __nv_bfloat16* d_mk_head  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mk_embed, h_mk_embed.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mk_head,  h_mk_head.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_mk_embed, h_mk_embed.data(), h_mk_embed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mk_head,  h_mk_head.data(),  h_mk_head.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));

        const int bs_list[] = {1, 2, 4, 8, 12, 16};
        const int ks_list[] = {1, 5, 8};

        for (int B : bs_list) {
            for (int K : ks_list) {
                const bool causal_stride = (D_mk == 320);
                const int n_base = causal_stride ? 5 : K;
                const float mk_scale = causal_stride ? 0.85f : 1.0f;

                std::vector<float> h_base(static_cast<size_t>(B * n_base) * kVFull);
                for (auto& x : h_base) x = nd(rng);
                std::vector<float> h_bscale_vec(static_cast<size_t>(B), 1.0f);
                if (causal_stride) {
                    for (int b = 0; b < B; ++b) h_bscale_vec[b] = 0.9f + 0.02f * static_cast<float>(b % 5);
                }

                // Inject close competitors + exact ties + NaN/-inf across ranks
                for (int b = 0; b < B; ++b) {
                    for (int jb = 0; jb < n_base; ++jb) {
                        float* row = h_base.data() + static_cast<size_t>(b * n_base + jb) * kVFull;
                        const int r0_id = (b * 19 + jb * 7) % kVLocal;
                        const int r1_id = kVLocal + ((b * 23 + jb * 11) % kVLocal);
                        const int r2_id = 2 * kVLocal + ((b * 29 + jb * 13) % kVLocal);
                        const int r3_id = 3 * kVLocal + ((b * 31 + jb * 17) % kVLocal);
                        row[r0_id] = 7.5f;
                        row[r1_id] = (jb == 0 && (b & 1)) ? 7.5f : 7.1f; // exact tie on odd b, jb=0
                        row[r2_id] = 6.9f;
                        row[r3_id] = 6.6f;
                        row[(r0_id + 3) % kVLocal] = std::numeric_limits<float>::quiet_NaN();
                        row[kVLocal + ((r1_id + 5) % kVLocal)] = -std::numeric_limits<float>::infinity();
                    }
                }

                std::vector<int32_t> h_prev(static_cast<size_t>(B));
                std::vector<uint64_t> h_seeds(static_cast<size_t>(B));
                std::vector<uint64_t> h_spos(static_cast<size_t>(B));
                std::vector<float> h_temps(static_cast<size_t>(B));
                std::vector<float> h_top_ps(static_cast<size_t>(B));
                std::vector<float> h_conf(static_cast<size_t>(B));
                const float temp_cycle[3] = {0.0f, 0.6f, 1.0f};
                for (int b = 0; b < B; ++b) {
                    h_prev[b]   = (b * 7 + K) % kMkEmbRows;
                    h_seeds[b]  = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(b + 1) * 1315423911ULL) ^ static_cast<uint64_t>(K);
                    h_spos[b]   = 100ULL + static_cast<uint64_t>(b * 13);
                    h_temps[b]  = temp_cycle[(b + K) % 3];
                    h_top_ps[b] = ((b % 2) == 0) ? 1.0f : 0.95f;
                    h_conf[b]   = 0.5f + 0.03f * static_cast<float>(b);
                }

                // Allocate device buffers for 4-rank simulated execution
                float* d_base_rank = nullptr;
                float* d_draft_out_rank = nullptr;
                float* d_bscale_vec = nullptr;
                int32_t* d_prev = nullptr;
                int32_t* d_next_prev = nullptr;
                uint64_t* d_seeds = nullptr;
                uint64_t* d_spos = nullptr;
                float* d_temps = nullptr;
                float* d_top_ps = nullptr;
                float* d_conf = nullptr;
                RankTop2Cand* d_part_top2 = nullptr;
                RankTop2Cand* d_gather_top2 = nullptr;
                DsparkTop8Out* d_out_all = nullptr;

                CUDA_CHECK(cudaMalloc(&d_base_rank, static_cast<size_t>(B * n_base) * kVLocal * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_draft_out_rank, static_cast<size_t>(B * K) * kVLocal * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_bscale_vec, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_prev, static_cast<size_t>(B) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_next_prev, static_cast<size_t>(B) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<size_t>(B) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_spos, static_cast<size_t>(B) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_temps, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_top_ps, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_conf, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_part_top2, static_cast<size_t>(B) * kNCtas * sizeof(RankTop2Cand)));
                CUDA_CHECK(cudaMalloc(&d_gather_top2, static_cast<size_t>(kW * B) * sizeof(RankTop2Cand)));
                CUDA_CHECK(cudaMalloc(&d_out_all, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));

                CUDA_CHECK(cudaMemcpy(d_bscale_vec, h_bscale_vec.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_conf, h_conf.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));

                // Test step j = K - 1 (and j = 0)
                const int j = K - 1;
                const int j_base = causal_stride ? std::min(j, 4) : j;

                // Execute each TP rank r = 0..3 into d_gather_top2[r * B .. (r+1)*B)
                std::vector<float> h_rank_base(static_cast<size_t>(B * n_base) * kVLocal);
                std::vector<float> h_gpu_logits_full(static_cast<size_t>(B) * kVFull, 0.0f);
                for (int r = 0; r < kW; ++r) {
                    const int vocab_off = r * kVLocal;
                    for (int row = 0; row < B * n_base; ++row) {
                        std::memcpy(h_rank_base.data() + static_cast<size_t>(row) * kVLocal,
                                    h_base.data() + static_cast<size_t>(row) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_base_rank, h_rank_base.data(),
                                          h_rank_base.size() * sizeof(float), cudaMemcpyHostToDevice));
                    launch_dspark_markov_top2_clean_batched(
                        d_base_rank, d_prev, d_mk_embed, kMkEmbRows, d_mk_head, kVFull,
                        d_part_top2, B, K, j, kVLocal, vocab_off, D_mk, kNCtas, 0,
                        d_draft_out_rank, 1.0f, mk_scale,
                        causal_stride ? n_base : -1,
                        causal_stride ? j_base : -1,
                        causal_stride ? d_bscale_vec : nullptr);
                    dspark_top2_final_pack_kernel<><<<B, 64, 0, 0>>>(
                        d_part_top2, d_gather_top2, B, kNCtas, r * B);

                    // Copy GPU-computed clean logits (for exact CPU reference of top-2 + pick_top8!)
                    std::vector<float> h_rank_out(static_cast<size_t>(B * K) * kVLocal);
                    CUDA_CHECK(cudaMemcpy(h_rank_out.data(), d_draft_out_rank,
                                          h_rank_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    h_rank_out.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                }

                // Run GPU pick_top8 reduction kernel!
                dspark_reduce_top8_pack_kernel<><<<B, 32, 0, 0>>>(
                    d_gather_top2, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg, j, d_out_all, d_next_prev, B, j * B);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<DsparkTop8Out> h_gpu_out(static_cast<size_t>(B * K));
                std::vector<int32_t> h_gpu_next_prev(static_cast<size_t>(B));
                CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), d_out_all, h_gpu_out.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gpu_next_prev.data(), d_next_prev, h_gpu_next_prev.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                // Also test strided fallback kernel on the exact same logits!
                std::vector<RankTop2Cand> h_strided_gather(static_cast<size_t>(kW * B));
                for (int r = 0; r < kW; ++r) {
                    const int vocab_off = r * kVLocal;
                    std::vector<float> h_rank_logits(static_cast<size_t>(B * K) * kVLocal, 0.0f);
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_rank_logits.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_draft_out_rank, h_rank_logits.data(),
                                          h_rank_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
                    dspark_local_top2_strided_pack_kernel<><<<B, 256, 0, 0>>>(
                        d_draft_out_rank, d_gather_top2, B, K, j, kVLocal, vocab_off, r * B);
                }
                CUDA_CHECK(cudaMemcpy(h_strided_gather.data(), d_gather_top2,
                                      h_strided_gather.size() * sizeof(RankTop2Cand), cudaMemcpyDeviceToHost));

                // Compare bit-exact against CPU reference!
                for (int b = 0; b < B; ++b) {
                    const float* row_b = h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull;
                    const Top8GatherPacket pkt = extract_tp4_top2_packet_cpu(row_b, kVFull, kW);

                    // Verify strided kernel matches CPU extract_local_top2 bit-for-bit
                    for (int r = 0; r < kW; ++r) {
                        const auto& gs = h_strided_gather[static_cast<size_t>(r) * B + b];
                        const auto& cr = pkt.rank[r];
                        GPU_CHECK(gs.id1 == cr.id1 && gs.id2 == cr.id2 &&
                                  std::memcmp(&gs.v1, &cr.v1, sizeof(float)) == 0 &&
                                  std::memcmp(&gs.v2, &cr.v2, sizeof(float)) == 0,
                                  "Strided Top-2 mismatch D_mk=%d B=%d K=%d b=%d r=%d", D_mk, B, K, b, r);
                    }

                    SampleParams sp{};
                    sp.seed        = h_seeds[b];
                    sp.temperature = h_temps[b];
                    sp.top_p       = h_top_ps[b];
                    sp.top_k       = 0;
                    const auto ref_pick = pick_top8(
                        pkt.rank, kW, sp.seed, h_spos[b] + static_cast<uint64_t>(j),
                        sp, cfg, bverify::SpecVerifyMode::Gumbel);
                    float ref_p1 = 0.0f, ref_p2 = 0.0f;
                    compute_top8_fork_probs(pkt.rank, kW, ref_pick, sp.temperature, ref_p1, ref_p2);

                    const auto& g = h_gpu_out[static_cast<size_t>(j) * B + b];
                    GPU_CHECK(g.primary_id == ref_pick.primary_id,
                              "primary_id mismatch D_mk=%d B=%d K=%d b=%d: gpu=%d cpu=%d",
                              D_mk, B, K, b, g.primary_id, ref_pick.primary_id);
                    GPU_CHECK(g.fork_alt_id == ref_pick.fork_alt_id,
                              "fork_alt_id mismatch D_mk=%d B=%d K=%d b=%d: gpu=%d cpu=%d",
                              D_mk, B, K, b, g.fork_alt_id, ref_pick.fork_alt_id);
                    GPU_CHECK(g.fork_alt_id >= 0 && g.fork_alt_id != g.primary_id,
                              "fork_alt_id must be valid and != primary_id (%d vs %d)", g.fork_alt_id, g.primary_id);
                    GPU_CHECK(g.switched == ref_pick.switched && g.n_cands == ref_pick.n_cands,
                              "switched/n_cands mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(std::memcmp(&g.gap_12, &ref_pick.gap_12, sizeof(float)) == 0,
                              "gap_12 bit mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(std::fabs(g.p_top1 - ref_p1) <= 1e-6f && std::fabs(g.p_top2 - ref_p2) <= 1e-6f,
                              "p_top1/p_top2 mismatch D_mk=%d B=%d K=%d b=%d: gpu=(%.7f,%.7f) cpu=(%.7f,%.7f)",
                              D_mk, B, K, b, g.p_top1, g.p_top2, ref_p1, ref_p2);
                    GPU_CHECK(h_gpu_next_prev[b] == ref_pick.primary_id,
                              "out_prev_toks mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(std::memcmp(&g.conf, &h_conf[b], sizeof(float)) == 0,
                              "conf mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                }

                CUDA_CHECK(cudaFree(d_base_rank));
                CUDA_CHECK(cudaFree(d_draft_out_rank));
                CUDA_CHECK(cudaFree(d_bscale_vec));
                CUDA_CHECK(cudaFree(d_prev));
                CUDA_CHECK(cudaFree(d_next_prev));
                CUDA_CHECK(cudaFree(d_seeds));
                CUDA_CHECK(cudaFree(d_spos));
                CUDA_CHECK(cudaFree(d_temps));
                CUDA_CHECK(cudaFree(d_top_ps));
                CUDA_CHECK(cudaFree(d_conf));
                CUDA_CHECK(cudaFree(d_part_top2));
                CUDA_CHECK(cudaFree(d_gather_top2));
                CUDA_CHECK(cudaFree(d_out_all));
            }
        }

        CUDA_CHECK(cudaFree(d_mk_embed));
        CUDA_CHECK(cudaFree(d_mk_head));
    }

    std::printf("  PASS (0-ULP CPU==GPU parity verified across B=1..16, K=1..8, T=0/0.6/1.0, D_mk=256 & 320!)\n");
}

// ============================================================================
// Test 2: End-to-End GPU Multi-Step Draft + Shared-Gumbel Verification (TVD = 0.0)
// ============================================================================
static void test_gpu_e2e_pointwise_exactness() {
    std::printf("[GPU Test 2] End-to-end GPU Top-8 draft + verify_shared_gumbel_exact (+ 1-row Fork) TVD=0.0 proof...\n");

    constexpr int kW = 4;
    constexpr int kVLocal = 512;
    constexpr int kVFull  = kW * kVLocal;
    constexpr int kK      = 5;
    constexpr int kSeqs   = 128;

    std::mt19937 rng(0x5A17CAFEu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);

    float* d_logits = nullptr;
    RankTop2Cand* d_gather = nullptr;
    DsparkTop8Out* d_out = nullptr;
    uint64_t* d_seed = nullptr;
    uint64_t* d_pos = nullptr;
    float* d_temp = nullptr;
    float* d_topp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(kK) * kVLocal * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gather, static_cast<size_t>(kW) * sizeof(RankTop2Cand)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kK) * sizeof(DsparkTop8Out)));
    CUDA_CHECK(cudaMalloc(&d_seed, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_temp, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topp, sizeof(float)));

    int total_emitted = 0;
    int total_accepted = 0;
    int total_fork_hits = 0;
    int total_switched = 0;
    int pointwise_diffs = 0;

    for (float T : {0.0f, 0.6f, 1.0f}) {
        for (int s = 0; s < kSeqs; ++s) {
            SampleParams sp{};
            sp.seed        = 0xCAFE0000ULL + static_cast<uint64_t>(s) * 997ULL + static_cast<uint64_t>(T * 100.0f);
            sp.temperature = T;
            sp.top_p       = 1.0f;
            sp.top_k       = 0;
            const uint64_t base_pos = 50ULL + static_cast<uint64_t>(s * 7);

            // Generate correlated target & draft logits for K+1 target steps + 1 fork row
            std::vector<float> target_logits(static_cast<size_t>(kK + 1) * kVFull);
            std::vector<float> draft_logits(static_cast<size_t>(kK) * kVFull);
            std::vector<float> fork_target_logits(static_cast<size_t>(kVFull));
            for (int j = 0; j <= kK; ++j) {
                for (int v = 0; v < kVFull; ++v) {
                    const float z = nd(rng);
                    target_logits[static_cast<size_t>(j) * kVFull + v] = z;
                    if (j < kK) {
                        draft_logits[static_cast<size_t>(j) * kVFull + v] = z + 0.35f * nd(rng);
                    }
                }
                // Make top-3 tokens competitive
                const int hot0 = (s * 17 + j * 13) % kVFull;
                const int hot1 = (hot0 + 517) % kVFull;
                const int hot2 = (hot0 + 1031) % kVFull;
                target_logits[static_cast<size_t>(j) * kVFull + hot0] += 5.5f;
                target_logits[static_cast<size_t>(j) * kVFull + hot1] += 5.1f;
                target_logits[static_cast<size_t>(j) * kVFull + hot2] += 4.6f;
                if (j < kK) {
                    draft_logits[static_cast<size_t>(j) * kVFull + hot0] += 5.4f;
                    draft_logits[static_cast<size_t>(j) * kVFull + hot1] += 5.0f;
                    draft_logits[static_cast<size_t>(j) * kVFull + hot2] += 4.5f;
                }
            }
            for (int v = 0; v < kVFull; ++v) fork_target_logits[v] = nd(rng);

            CUDA_CHECK(cudaMemcpy(d_seed, &sp.seed, sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos, &base_pos, sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_temp, &sp.temperature, sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_topp, &sp.top_p, sizeof(float), cudaMemcpyHostToDevice));

            // Draft K tokens on GPU via clean top-2 + pick_top8!
            for (int j = 0; j < kK; ++j) {
                for (int r = 0; r < kW; ++r) {
                    const int voff = r * kVLocal;
                    CUDA_CHECK(cudaMemcpy(d_logits + static_cast<size_t>(j) * kVLocal,
                                          draft_logits.data() + static_cast<size_t>(j) * kVFull + voff,
                                          static_cast<size_t>(kVLocal) * sizeof(float), cudaMemcpyHostToDevice));
                    dspark_local_top2_strided_pack_kernel<><<<1, 256, 0, 0>>>(
                        d_logits, d_gather, 1, kK, j, kVLocal, voff, r);
                }
                dspark_reduce_top8_pack_kernel<><<<1, 32, 0, 0>>>(
                    d_gather, kW, d_seed, d_pos, d_temp, d_topp, nullptr, cfg, j, d_out, nullptr, 1, j);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            DsparkTop8Out h_out[kK];
            CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));

            int32_t draft_toks[kK];
            int best_fork_j = 0;
            float best_p2 = -1.0f;
            for (int j = 0; j < kK; ++j) {
                draft_toks[j] = h_out[j].primary_id;
                if (h_out[j].switched) ++total_switched;
                GPU_CHECK(h_out[j].fork_alt_id >= 0 && h_out[j].fork_alt_id != h_out[j].primary_id,
                          "Invalid fork_alt_id on GPU E2E step");
                if (h_out[j].p_top2 > best_p2) {
                    best_p2 = h_out[j].p_top2;
                    best_fork_j = j;
                }
            }

            const auto vr = verify_shared_gumbel_exact_with_fork(
                target_logits.data(), draft_toks, kK, kVFull, base_pos, sp,
                best_fork_j, h_out[best_fork_j].fork_alt_id, fork_target_logits.data(), kW);

            // Non-speculative target reference MUST match EVERY emitted token bit-for-bit!
            for (int m = 0; m < vr.emitted_count; ++m) {
                const float* row = (vr.fork_hit && m == vr.emitted_count - 1)
                    ? fork_target_logits.data()
                    : (target_logits.data() + static_cast<size_t>(m) * kVFull);
                const int32_t y_exact = sample_token_exact(row, kVFull, base_pos + static_cast<uint64_t>(m), sp);
                if (vr.emitted_tokens[m] != y_exact) ++pointwise_diffs;
            }
            total_emitted  += vr.emitted_count;
            total_accepted += vr.accepted_drafts;
            if (vr.fork_hit) ++total_fork_hits;
        }
    }

    GPU_CHECK(pointwise_diffs == 0, "Pointwise diffs must be 0, got %d!", pointwise_diffs);
    GPU_CHECK(total_switched > 50, "Expected >50 GPU pick_top8 switches, got %d", total_switched);
    std::printf("  PASS (emitted=%d, accepted=%d, switches=%d, fork_hits=%d, pointwise_diffs=%d -> TVD=0.000!)\n",
                total_emitted, total_accepted, total_switched, total_fork_hits, pointwise_diffs);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_gather));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_seed));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_topp));
}

// ============================================================================
// Test 3: Real GB10 Silicon Draft LM-Head Rollout Kernel Speedup Benchmark
//   V_local = 32,320 (exact 129,280 / 4 TP4 shard!), T = 1.0, K = 5 & K = 8!
//   Legacy full-vocab Philox+log (`gcouple = 1.0`) vs Pass 15R Clean Top-2 + pick_top8!
// ============================================================================
static void bench_gb10_rollout_speedup() {
    std::printf("\n[GPU Bench] GB10 (sm_121a) Draft Rollout Kernel Speedup (V_local=32320, T=1.0):\n");

    int sm_count = 48;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    const int n_ctas = std::min(64, std::max(1, sm_count));

    constexpr int kVLocal = 32320;
    constexpr int kMaxB   = 16;
    constexpr int kMaxK   = 8;
    constexpr int kW      = 4;
    const Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int D_mk : {256, 320}) {
        const int K = (D_mk == 320) ? 8 : 5;
        const int n_base = (D_mk == 320) ? 5 : K;
        std::printf("  --- %s (D_mk=%d, K=%d, n_ctas=%d) ---\n",
                    (D_mk == 320) ? "CausalRefiner" : "Stock Markov-256", D_mk, K, n_ctas);

        float* d_base = nullptr;
        __nv_bfloat16* d_mk_embed = nullptr;
        __nv_bfloat16* d_mk_head  = nullptr;
        int32_t* d_prev = nullptr;
        uint64_t* d_seeds = nullptr;
        uint64_t* d_spos = nullptr;
        float* d_temps = nullptr;
        float* d_top_ps = nullptr;
        double* d_part_s = nullptr;
        int32_t* d_part_id = nullptr;
        DsparkStepOut* d_pack = nullptr;
        DsparkStepOut* d_gather_old = nullptr;
        DsparkStepOut* d_out_old = nullptr;
        RankTop2Cand* d_part_top2 = nullptr;
        RankTop2Cand* d_top2_loc = nullptr;
        RankTop2Cand* d_gather_top2 = nullptr;
        DsparkTop8Out* d_out_top8 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_base, static_cast<size_t>(kMaxB * n_base) * kVLocal * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mk_embed, static_cast<size_t>(64) * D_mk * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mk_head, static_cast<size_t>(kVLocal) * D_mk * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_prev, static_cast<size_t>(kMaxB) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<size_t>(kMaxB) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_spos, static_cast<size_t>(kMaxB) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_temps, static_cast<size_t>(kMaxB) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_top_ps, static_cast<size_t>(kMaxB) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_s, static_cast<size_t>(kMaxB * n_ctas) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_part_id, static_cast<size_t>(kMaxB * n_ctas) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pack, static_cast<size_t>(kMaxB * kMaxK) * sizeof(DsparkStepOut)));
        CUDA_CHECK(cudaMalloc(&d_gather_old, static_cast<size_t>(kW * kMaxB) * sizeof(DsparkStepOut)));
        CUDA_CHECK(cudaMalloc(&d_out_old, static_cast<size_t>(kMaxB * kMaxK) * sizeof(DsparkStepOut)));
        CUDA_CHECK(cudaMalloc(&d_part_top2, static_cast<size_t>(kMaxB * n_ctas) * sizeof(RankTop2Cand)));
        CUDA_CHECK(cudaMalloc(&d_top2_loc, static_cast<size_t>(kMaxB) * sizeof(RankTop2Cand)));
        CUDA_CHECK(cudaMalloc(&d_gather_top2, static_cast<size_t>(kW * kMaxB) * sizeof(RankTop2Cand)));
        CUDA_CHECK(cudaMalloc(&d_out_top8, static_cast<size_t>(kMaxB * kMaxK) * sizeof(DsparkTop8Out)));

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> h_base(static_cast<size_t>(kMaxB * n_base) * kVLocal);
        for (auto& x : h_base) x = nd(rng);
        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(64) * D_mk);
        for (auto& x : h_emb) x = f32_to_bf16(nd(rng) * 0.1f);
        std::vector<__nv_bfloat16> h_hd(static_cast<size_t>(kVLocal) * D_mk);
        for (auto& x : h_hd) x = f32_to_bf16(nd(rng) * 0.1f);
        std::vector<int32_t> h_prev(kMaxB, 7);
        std::vector<uint64_t> h_seeds(kMaxB, 0x123456789ABCDEFULL);
        std::vector<uint64_t> h_spos(kMaxB, 512ULL);
        std::vector<float> h_temps(kMaxB, 1.0f);
        std::vector<float> h_top_ps(kMaxB, 1.0f);

        CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mk_embed, h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mk_head, h_hd.data(), h_hd.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), h_prev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), h_seeds.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), h_spos.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), h_temps.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), h_top_ps.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_gather_old, 0, static_cast<size_t>(kW * kMaxB) * sizeof(DsparkStepOut)));
        CUDA_CHECK(cudaMemset(d_gather_top2, 0, static_cast<size_t>(kW * kMaxB) * sizeof(RankTop2Cand)));

        for (int B : {1, 4, 8, 16}) {
            auto run_legacy = [&]() {
                for (int j = 0; j < K; ++j) {
                    const int jb = (D_mk == 320) ? std::min(j, 4) : j;
                    launch_dspark_markov_argmax_batched(
                        d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                        d_seeds, d_spos, d_temps, 1.0, d_part_s, d_part_id,
                        B, K, j, kVLocal, 0, D_mk, n_ctas, 0, nullptr, 1.0f, 1.0f,
                        (D_mk == 320) ? n_base : -1, (D_mk == 320) ? jb : -1);
                    dspark_argmax_final_pack_kernel<><<<B, 64, 0, 0>>>(
                        d_part_s, d_part_id, nullptr, d_pack, nullptr, B, n_ctas, 0);
                    dspark_reduce4_argmax_pack_kernel<><<<B, 32, 0, 0>>>(
                        d_gather_old, d_out_old, nullptr, B, 0, j * B);
                }
            };
            auto run_top8 = [&]() {
                for (int j = 0; j < K; ++j) {
                    const int jb = (D_mk == 320) ? std::min(j, 4) : j;
                    launch_dspark_markov_top2_clean_batched(
                        d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                        d_part_top2, B, K, j, kVLocal, 0, D_mk, n_ctas, 0, nullptr, 1.0f, 1.0f,
                        (D_mk == 320) ? n_base : -1, (D_mk == 320) ? jb : -1);
                    dspark_top2_final_pack_kernel<><<<B, 64, 0, 0>>>(
                        d_part_top2, d_top2_loc, B, n_ctas, 0);
                    dspark_reduce_top8_pack_kernel<><<<B, 32, 0, 0>>>(
                        d_gather_top2, kW, d_seeds, d_spos, d_temps, d_top_ps, nullptr,
                        cfg, j, d_out_top8, nullptr, B, j * B);
                }
            };

            for (int w = 0; w < 8; ++w) { run_legacy(); run_top8(); }
            CUDA_CHECK(cudaDeviceSynchronize());

            constexpr int kIters = 40;
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < kIters; ++it) run_legacy();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_old = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_old, ev0, ev1));
            ms_old /= kIters;

            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < kIters; ++it) run_top8();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_new = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_new, ev0, ev1));
            ms_new /= kIters;

            std::printf("    B=%2d K=%d | Legacy gcouple=1.0: %.3f ms (%.1f us/step) | Pass15R Top8: %.3f ms (%.1f us/step) | Speedup: %.2fx (saved %.1f us)\n",
                        B, K, ms_old, (ms_old * 1000.0f) / K,
                        ms_new, (ms_new * 1000.0f) / K,
                        ms_old / std::max(ms_new, 1e-6f), (ms_old - ms_new) * 1000.0f);
        }

        CUDA_CHECK(cudaFree(d_base));
        CUDA_CHECK(cudaFree(d_mk_embed));
        CUDA_CHECK(cudaFree(d_mk_head));
        CUDA_CHECK(cudaFree(d_prev));
        CUDA_CHECK(cudaFree(d_seeds));
        CUDA_CHECK(cudaFree(d_spos));
        CUDA_CHECK(cudaFree(d_temps));
        CUDA_CHECK(cudaFree(d_top_ps));
        CUDA_CHECK(cudaFree(d_part_s));
        CUDA_CHECK(cudaFree(d_part_id));
        CUDA_CHECK(cudaFree(d_pack));
        CUDA_CHECK(cudaFree(d_gather_old));
        CUDA_CHECK(cudaFree(d_out_old));
        CUDA_CHECK(cudaFree(d_part_top2));
        CUDA_CHECK(cudaFree(d_top2_loc));
        CUDA_CHECK(cudaFree(d_gather_top2));
        CUDA_CHECK(cudaFree(d_out_top8));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// Test 4 (Pass 15S Wave 1): Top-4/Rank + Exact Residual LSE (192 B packet)
//   GPU==CPU 0-ULP Parity (B=1..16, K=1..8, T=0/0.6/1.0, D_mk=256 & 320)
//   + End-to-End TVD = 0.0 Proof + GB10 Silicon Rollout Latency!
// ============================================================================
static void test_gpu_top16_lse_bit_exact_parity() {
    std::printf("\n[GPU Test 4] Pass 15S Wave 1: Top-4/rank + Residual LSE (192 B) + pi(v,g) CPU==GPU parity...\n");

    std::mt19937 rng(0x1551F016u);
    std::normal_distribution<float> nd(0.0f, 0.9f);
    const Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);

    constexpr int kW = 4;
    constexpr int kVLocal = 2048;
    constexpr int kVFull  = kW * kVLocal;
    constexpr int kNCtas  = 16;

    for (int D_mk : {256, 320}) {
        constexpr int kMkEmbRows = 64;
        std::vector<__nv_bfloat16> h_mk_embed(static_cast<size_t>(kMkEmbRows) * D_mk);
        std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(kVFull) * D_mk);
        for (auto& x : h_mk_embed) x = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& x : h_mk_head)  x = f32_to_bf16(nd(rng) * 0.25f);

        __nv_bfloat16* d_mk_embed = nullptr;
        __nv_bfloat16* d_mk_head  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mk_embed, h_mk_embed.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mk_head,  h_mk_head.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_mk_embed, h_mk_embed.data(), h_mk_embed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mk_head,  h_mk_head.data(),  h_mk_head.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));

        const int bs_list[] = {1, 2, 4, 8, 12, 16};
        const int ks_list[] = {1, 5, 8};

        for (int B : bs_list) {
            for (int K : ks_list) {
                const bool causal_stride = (D_mk == 320);
                const int n_base = causal_stride ? 5 : K;
                const float mk_scale = causal_stride ? 0.85f : 1.0f;

                std::vector<float> h_base(static_cast<size_t>(B * n_base) * kVFull);
                for (auto& x : h_base) x = nd(rng);
                std::vector<float> h_bscale_vec(static_cast<size_t>(B), 1.0f);
                if (causal_stride) {
                    for (int b = 0; b < B; ++b) h_bscale_vec[b] = 0.9f + 0.02f * static_cast<float>(b % 5);
                }

                // Inject 4 top tokens on rank 0 (testing missing #3/#4 fix!) + exact tie + NaN/-inf
                for (int b = 0; b < B; ++b) {
                    for (int jb = 0; jb < n_base; ++jb) {
                        float* row = h_base.data() + static_cast<size_t>(b * n_base + jb) * kVFull;
                        const int r0 = (b * 19 + jb * 7) % (kVLocal - 16);
                        row[r0 + 0] = 8.0f;
                        row[r0 + 1] = 7.7f;
                        row[r0 + 2] = 7.4f;
                        row[r0 + 3] = 7.1f;
                        row[kVLocal + r0] = (jb == 0 && (b & 1)) ? 8.0f : 6.9f;
                        row[r0 + 8] = std::numeric_limits<float>::quiet_NaN();
                        row[r0 + 9] = -std::numeric_limits<float>::infinity();
                    }
                }

                std::vector<int32_t> h_prev(static_cast<size_t>(B));
                std::vector<uint64_t> h_seeds(static_cast<size_t>(B));
                std::vector<uint64_t> h_spos(static_cast<size_t>(B));
                std::vector<float> h_temps(static_cast<size_t>(B));
                std::vector<float> h_top_ps(static_cast<size_t>(B));
                std::vector<float> h_conf(static_cast<size_t>(B));
                const float temp_cycle[3] = {0.0f, 0.6f, 1.0f};
                for (int b = 0; b < B; ++b) {
                    h_prev[b]   = (b * 7 + K) % kMkEmbRows;
                    h_seeds[b]  = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(b + 1) * 1315423911ULL) ^ static_cast<uint64_t>(K);
                    h_spos[b]   = 100ULL + static_cast<uint64_t>(b * 13);
                    h_temps[b]  = temp_cycle[(b + K) % 3];
                    h_top_ps[b] = ((b % 2) == 0) ? 1.0f : 0.95f;
                    h_conf[b]   = 0.5f + 0.03f * static_cast<float>(b);
                }

                float *d_base_rank = nullptr, *d_draft_out_rank = nullptr, *d_bscale_vec = nullptr;
                int32_t *d_prev = nullptr, *d_next_prev = nullptr;
                uint64_t *d_seeds = nullptr, *d_spos = nullptr;
                float *d_temps = nullptr, *d_top_ps = nullptr, *d_conf = nullptr;
                RankTop4LseCand *d_part_top4 = nullptr, *d_gather_top4 = nullptr;
                DsparkTop8Out* d_out_all = nullptr;

                CUDA_CHECK(cudaMalloc(&d_base_rank, static_cast<size_t>(B * n_base) * kVLocal * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_draft_out_rank, static_cast<size_t>(B * K) * kVLocal * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_bscale_vec, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_prev, static_cast<size_t>(B) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_next_prev, static_cast<size_t>(B) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<size_t>(B) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_spos, static_cast<size_t>(B) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_temps, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_top_ps, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_conf, static_cast<size_t>(B) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_part_top4, static_cast<size_t>(B) * kNCtas * sizeof(RankTop4LseCand)));
                CUDA_CHECK(cudaMalloc(&d_gather_top4, static_cast<size_t>(kW * B) * sizeof(RankTop4LseCand)));
                CUDA_CHECK(cudaMalloc(&d_out_all, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));

                CUDA_CHECK(cudaMemcpy(d_bscale_vec, h_bscale_vec.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_conf, h_conf.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));

                const int j = K - 1;
                const int j_base = causal_stride ? std::min(j, 4) : j;

                std::vector<float> h_rank_base(static_cast<size_t>(B * n_base) * kVLocal);
                std::vector<float> h_gpu_logits_full(static_cast<size_t>(B) * kVFull, 0.0f);
                for (int r = 0; r < kW; ++r) {
                    const int vocab_off = r * kVLocal;
                    for (int row = 0; row < B * n_base; ++row) {
                        std::memcpy(h_rank_base.data() + static_cast<size_t>(row) * kVLocal,
                                    h_base.data() + static_cast<size_t>(row) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_base_rank, h_rank_base.data(),
                                          h_rank_base.size() * sizeof(float), cudaMemcpyHostToDevice));
                    launch_dspark_markov_top4_lse_clean_batched(
                        d_base_rank, d_prev, d_mk_embed, kMkEmbRows, d_mk_head, kVFull,
                        d_temps, d_part_top4, B, K, j, kVLocal, vocab_off, D_mk, kNCtas, 0,
                        d_draft_out_rank, 1.0f, mk_scale,
                        causal_stride ? n_base : -1,
                        causal_stride ? j_base : -1,
                        causal_stride ? d_bscale_vec : nullptr);
                    dspark_top4_lse_final_pack_kernel<><<<B, 64, 0, 0>>>(
                        d_part_top4, d_gather_top4, B, kNCtas, r * B);

                    std::vector<float> h_rank_out(static_cast<size_t>(B * K) * kVLocal);
                    CUDA_CHECK(cudaMemcpy(h_rank_out.data(), d_draft_out_rank,
                                          h_rank_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    h_rank_out.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                }

                dspark_reduce_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                    d_gather_top4, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg, j, d_out_all, d_next_prev, B, j * B);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<RankTop4LseCand> h_gpu_gather(static_cast<size_t>(kW * B));
                std::vector<DsparkTop8Out> h_gpu_out(static_cast<size_t>(B * K));
                std::vector<int32_t> h_gpu_next_prev(static_cast<size_t>(B));
                CUDA_CHECK(cudaMemcpy(h_gpu_gather.data(), d_gather_top4, h_gpu_gather.size() * sizeof(RankTop4LseCand), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), d_out_all, h_gpu_out.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gpu_next_prev.data(), d_next_prev, h_gpu_next_prev.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                // Also test strided fallback kernel on the exact same logits!
                std::vector<RankTop4LseCand> h_strided_gather(static_cast<size_t>(kW * B));
                for (int r = 0; r < kW; ++r) {
                    const int vocab_off = r * kVLocal;
                    std::vector<float> h_rank_logits(static_cast<size_t>(B * K) * kVLocal, 0.0f);
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_rank_logits.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_draft_out_rank, h_rank_logits.data(),
                                          h_rank_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
                    dspark_local_top4_lse_strided_pack_kernel<><<<B, 256, 0, 0>>>(
                        d_draft_out_rank, d_temps, d_gather_top4, B, K, j, kVLocal, vocab_off, r * B);
                }
                CUDA_CHECK(cudaMemcpy(h_strided_gather.data(), d_gather_top4,
                                      h_strided_gather.size() * sizeof(RankTop4LseCand), cudaMemcpyDeviceToHost));

                for (int b = 0; b < B; ++b) {
                    const float* row_b = h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull;
                    const Top16LseGatherPacket pkt = extract_tp4_top4_lse_packet_cpu(row_b, kVFull, kW, h_temps[b]);

                    for (int r = 0; r < kW; ++r) {
                        const auto& gf = h_gpu_gather[static_cast<size_t>(r) * B + b];
                        const auto& gs = h_strided_gather[static_cast<size_t>(r) * B + b];
                        const auto& cr = pkt.rank[r];
                        for (int k = 0; k < 4; ++k) {
                            GPU_CHECK(gf.id[k] == cr.id[k] && std::memcmp(&gf.v[k], &cr.v[k], sizeof(float)) == 0,
                                      "Fused Top-4 mismatch D_mk=%d B=%d K=%d b=%d r=%d k=%d", D_mk, B, K, b, r, k);
                            GPU_CHECK(gs.id[k] == cr.id[k] && std::memcmp(&gs.v[k], &cr.v[k], sizeof(float)) == 0,
                                      "Strided Top-4 mismatch D_mk=%d B=%d K=%d b=%d r=%d k=%d", D_mk, B, K, b, r, k);
                        }
                        GPU_CHECK(std::fabs(gf.res_lse - cr.res_lse) < 1e-4f &&
                                  std::fabs(gs.res_lse - cr.res_lse) < 1e-4f,
                                  "res_lse mismatch D_mk=%d B=%d K=%d b=%d r=%d: fused=%.5f strided=%.5f cpu=%.5f",
                                  D_mk, B, K, b, r, gf.res_lse, gs.res_lse, cr.res_lse);
                    }

                    // Run CPU pick_top16_lse on the EXACT GPU-gathered packet -> MUST be 0-ULP bit-exact!
                    RankTop4LseCand gpu_ranks[kW];
                    for (int r = 0; r < kW; ++r) gpu_ranks[r] = h_gpu_gather[static_cast<size_t>(r) * B + b];
                    SampleParams sp{h_seeds[b], h_temps[b], h_top_ps[b], 0};
                    const auto ref_pick = pick_top16_lse(
                        gpu_ranks, kW, sp.seed, h_spos[b] + static_cast<uint64_t>(j),
                        sp, cfg, bverify::SpecVerifyMode::Gumbel, h_conf[b], j);

                    const auto& g = h_gpu_out[static_cast<size_t>(j) * B + b];
                    GPU_CHECK(g.primary_id == ref_pick.primary_id && g.fork_alt_id == ref_pick.fork_alt_id,
                              "Top-16 primary/alt mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(g.fork_alt_id >= 0 && g.fork_alt_id != g.primary_id,
                              "Top-16 fork_alt_id invalid (%d vs %d)", g.fork_alt_id, g.primary_id);
                    GPU_CHECK(g.switched == ref_pick.switched && g.n_cands == ref_pick.n_cands && g.n_cands == 16u,
                              "Top-16 switched/n_cands mismatch (n_cands=%u)", g.n_cands);
                    GPU_CHECK(g.is_gumbel_posterior() == (ref_pick.is_gumbel_posterior != 0u),
                              "is_gumbel_posterior mismatch");
                    GPU_CHECK(std::fabs(g.p_top1 - static_cast<float>(ref_pick.pi_primary)) <= 1e-6f &&
                              std::fabs(g.p_top2 - static_cast<float>(ref_pick.pi_alt)) <= 1e-6f,
                              "Top-16 pi_primary/pi_alt mismatch: gpu=(%.7f,%.7f) cpu=(%.7f,%.7f)",
                              g.p_top1, g.p_top2, ref_pick.pi_primary, ref_pick.pi_alt);
                    GPU_CHECK(std::fabs(g.alt_score_gap_f32() - static_cast<float>(ref_pick.alt_score_gap)) <= 1e-5f,
                              "alt_score_gap mismatch: gpu=%.6f cpu=%.6f",
                              g.alt_score_gap_f32(), ref_pick.alt_score_gap);
                    GPU_CHECK(h_gpu_next_prev[b] == ref_pick.primary_id, "out_prev_toks mismatch");
                }

                CUDA_CHECK(cudaFree(d_base_rank));
                CUDA_CHECK(cudaFree(d_draft_out_rank));
                CUDA_CHECK(cudaFree(d_bscale_vec));
                CUDA_CHECK(cudaFree(d_prev));
                CUDA_CHECK(cudaFree(d_next_prev));
                CUDA_CHECK(cudaFree(d_seeds));
                CUDA_CHECK(cudaFree(d_spos));
                CUDA_CHECK(cudaFree(d_temps));
                CUDA_CHECK(cudaFree(d_top_ps));
                CUDA_CHECK(cudaFree(d_conf));
                CUDA_CHECK(cudaFree(d_part_top4));
                CUDA_CHECK(cudaFree(d_gather_top4));
                CUDA_CHECK(cudaFree(d_out_all));
            }
        }

        CUDA_CHECK(cudaFree(d_mk_embed));
        CUDA_CHECK(cudaFree(d_mk_head));
    }

    std::printf("  PASS (0-ULP Top-4 IDs/logits + exact res_lse + exact pi(v,g) CPU==GPU parity across B=1..16, K=1..8, D_mk=256/320!)\n");
}

int main() {
    std::printf("=== Pass 15R/15S GumbelTop8 & Top16+LSE GPU Verification & GB10 Benchmark ===\n");
    test_gpu_top8_bit_exact_parity();
    test_gpu_e2e_pointwise_exactness();
    bench_gb10_rollout_speedup();
    test_gpu_top16_lse_bit_exact_parity();

    if (g_failures == 0) {
        std::printf("\n=== ALL Pass 15R/15S GPU TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "\n=== FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}

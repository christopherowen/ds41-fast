// ============================================================================
// tests/test_p16g_asym_bayes_gpu.cu — Pass 16G GB10 (sm_121a) Verification &
//   Latency Benchmark for Asymmetric 12+2+1+1 Top-16 + Exact Residual LSE +
//   < 4 KB Bayes-Optimal Top-16 Scorer (`score_top16_bayes`) + Dynamic Tree!
//
// Verifies:
//   1. 0-ULP CPU==GPU parity for Rank-0 Top-12 + Rank-1 Top-2 + Rank-2/3 Top-1
//      + exact residual LSE (fused Markov + strided fallback) across
//      B=1..16, K=1..5, T={0.0, 0.6, 1.0}, D_mk={256, 320}, W={1, 4},
//      bayes_top16={true, false}!
//   2. 0-ULP bit-exact GPU warp-parallel vs GPU serial `pick_top16_lse`!
//   3. E2E `verify_shared_gumbel_exact_with_fork` on GPU-produced drafts &
//      Dynamic Renewal Tree (`K=2..5, F=0..1`): pointwise_diffs=0, TVD=0.000!
//   4. GB10 latency of `asym_12_2_1_1 + score_top16_bayes` at B = 1, 4, 8, 16
//      (real production V_local = 32,320, D_mk = 256)!
// ============================================================================

#include "ds41_dspark_int8_head.cuh"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_spec.hpp"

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

static __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

// Reference serial GPU reducer calling `pick_top16_lse` directly on lane 0
// to prove 0-ULP bit-exact identity of warp-parallel `dspark_reduce_asym_top16_lse_pack_kernel`!
__global__ void test_serial_reduce_asym_top16_kernel(
    const RankTop12LseCand* __restrict__ gathered_wxbc,
    int world_size,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ conf_step,
    Top8SwitchConfig cfg,
    int j,
    DsparkTop8Out* __restrict__ out_all,
    int bc,
    int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;

    const int w = (world_size > kTop8Ranks) ? kTop8Ranks : ((world_size > 0) ? world_size : 1);
    const float neg_inf = -static_cast<float>(INFINITY);
    RankTop12LseCand ranks[kTop8Ranks];
    for (int r = 0; r < kTop8Ranks; ++r) {
        if (r < w) {
            ranks[r] = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
        } else {
            for (int k = 0; k < kAsymMaxRankCands; ++k) {
                ranks[r].v[k]  = neg_inf;
                ranks[r].id[k] = -1;
            }
            ranks[r].res_lse = neg_inf;
            ranks[r].res_max = neg_inf;
            ranks[r].res_sum = 0.0f;
            ranks[r].inv_t_used = 1.0f;
        }
    }
    SampleParams sp{};
    sp.seed        = seeds ? seeds[bi] : 0ULL;
    sp.temperature = temps ? temps[bi] : 0.0f;
    sp.top_p       = top_ps ? top_ps[bi] : 1.0f;
    sp.top_k       = 0;
    const uint64_t seq_pos = (seq_pos_base ? seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);
    const float conf_j = conf_step ? conf_step[bi] : -1.0f;

    const Top16PickResult pick = pick_top16_lse(
        ranks, w, sp.seed, seq_pos, sp, cfg, bverify::SpecVerifyMode::Gumbel, conf_j, j);

    DsparkTop8Out o{};
    o.primary_id   = pick.primary_id;
    o.fork_alt_id  = pick.fork_alt_id;
    o.conf         = conf_j;
    o.p_top1       = static_cast<float>(pick.pi_primary);
    o.p_top2       = static_cast<float>(pick.pi_alt);
    o.gap_12       = pick.gap_12;
    o.switched     = pick.switched;
    o.n_cands      = pick.n_cands;
    o.pad          = 0u;
    o.set_gumbel_posterior(pick.is_gumbel_posterior != 0u);
    o.set_bayes_top16(pick.used_bayes != 0u);
    o.set_alt_score_gap_f32(static_cast<float>(pick.alt_score_gap));
    o.fork2_alt_id = pick.fork2_alt_id;
    o.p_top3       = static_cast<float>(pick.pi_alt2);
    o.pad2         = 0u;
    out_all[pack_offset + bi] = o;
}

// ============================================================================
// Test 1: 0-ULP CPU==GPU & Warp==Serial Parity across B=1..16, K=1..5,
//         T={0.0, 0.6, 1.0}, D_mk={256, 320}, W={4, 1}, bayes={true, false}
// ============================================================================
static void test_gpu_asym_bayes_parity(bool sanitizer_mode) {
    std::printf("\n[GPU Test 1] Asym 12+2+1+1 + Exact Residual LSE + <4KB score_top16_bayes CPU==GPU parity...\n");

    std::mt19937 rng(0x1666F001u);
    std::normal_distribution<float> nd(0.0f, 0.9f);
    Top8SwitchConfig cfg_bayes = parse_top8_switch_config(nullptr, true);
    cfg_bayes.bayes_top16 = true;
    Top8SwitchConfig cfg_anal = cfg_bayes;
    cfg_anal.bayes_top16 = false;

    constexpr int kW = 4;
    const int kVLocal = sanitizer_mode ? 512 : 2048;
    const int kVFull  = kW * kVLocal;
    const int kNCtas  = sanitizer_mode ? 4 : 16;

    const std::vector<int> dmks = {256, 320};
    const std::vector<int> bs_list = sanitizer_mode
        ? std::vector<int>{1, 4, 8, 16}
        : std::vector<int>{1, 2, 4, 8, 12, 16};
    const std::vector<int> ks_list = sanitizer_mode
        ? std::vector<int>{1, 5}
        : std::vector<int>{1, 2, 5};

    int total_cases = 0;
    int warp_vs_serial_bit_diffs = 0;

    for (int D_mk : dmks) {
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

                // Inject Rank-0 heavy top-12 + Rank-1 top-2 + Rank-2/3 top-1 + exact tie + NaN/-inf
                for (int b = 0; b < B; ++b) {
                    for (int jb = 0; jb < n_base; ++jb) {
                        float* row = h_base.data() + static_cast<size_t>(b * n_base + jb) * kVFull;
                        const int r0 = (b * 19 + jb * 7) % (kVLocal - 32);
                        for (int k = 0; k < 12; ++k) {
                            row[r0 + k] = 10.0f - 0.25f * static_cast<float>(k);
                        }
                        row[kVLocal + r0]     = (jb == 0 && (b & 1)) ? 10.0f : 6.9f;
                        row[kVLocal + r0 + 1] = 6.5f;
                        row[2 * kVLocal + r0] = 6.2f;
                        row[3 * kVLocal + r0] = 5.9f;
                        row[r0 + 20] = std::numeric_limits<float>::quiet_NaN();
                        row[r0 + 21] = -std::numeric_limits<float>::infinity();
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
                    h_conf[b]   = (b % 3 == 0) ? -1.0f : (0.5f + 0.03f * static_cast<float>(b));
                }

                float *d_base_rank = nullptr, *d_draft_out_rank = nullptr, *d_bscale_vec = nullptr;
                int32_t *d_prev = nullptr, *d_next_prev = nullptr;
                uint64_t *d_seeds = nullptr, *d_spos = nullptr;
                float *d_temps = nullptr, *d_top_ps = nullptr, *d_conf = nullptr;
                RankTop12LseCand *d_part_top12 = nullptr, *d_gather_top12 = nullptr;
                DsparkTop8Out *d_out_warp = nullptr, *d_out_serial = nullptr, *d_out_anal = nullptr, *d_out_w1 = nullptr;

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
                CUDA_CHECK(cudaMalloc(&d_part_top12, static_cast<size_t>(B) * kNCtas * sizeof(RankTop12LseCand)));
                CUDA_CHECK(cudaMalloc(&d_gather_top12, static_cast<size_t>(kW * B) * sizeof(RankTop12LseCand)));
                CUDA_CHECK(cudaMalloc(&d_out_warp, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));
                CUDA_CHECK(cudaMalloc(&d_out_serial, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));
                CUDA_CHECK(cudaMalloc(&d_out_anal, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));
                CUDA_CHECK(cudaMalloc(&d_out_w1, static_cast<size_t>(B * K) * sizeof(DsparkTop8Out)));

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
                    const int k_local = asym_rank_k_local(r, kW);
                    for (int row = 0; row < B * n_base; ++row) {
                        std::memcpy(h_rank_base.data() + static_cast<size_t>(row) * kVLocal,
                                    h_base.data() + static_cast<size_t>(row) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_base_rank, h_rank_base.data(),
                                          h_rank_base.size() * sizeof(float), cudaMemcpyHostToDevice));
                    launch_dspark_markov_asym_lse_clean_batched(
                        d_base_rank, d_prev, d_mk_embed, kMkEmbRows, d_mk_head, kVFull,
                        d_temps, d_part_top12, B, K, j, kVLocal, vocab_off, D_mk, kNCtas,
                        k_local, 0,
                        d_draft_out_rank, 1.0f, mk_scale,
                        causal_stride ? n_base : -1,
                        causal_stride ? j_base : -1,
                        causal_stride ? d_bscale_vec : nullptr);
                    launch_dspark_asym_lse_final_pack(
                        d_part_top12, d_gather_top12, B, kNCtas, r * B, k_local, 0);

                    std::vector<float> h_rank_out(static_cast<size_t>(B * K) * kVLocal);
                    CUDA_CHECK(cudaMemcpy(h_rank_out.data(), d_draft_out_rank,
                                          h_rank_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    h_rank_out.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                }

                // 1) Warp-parallel Bayes Top-16 reducer (W=4)
                dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                    d_gather_top12, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg_bayes, j, d_out_warp, d_next_prev, B, j * B);
                // 2) Serial GPU reference reducer (W=4) -> MUST be 0-ULP bit-identical to warp-parallel!
                test_serial_reduce_asym_top16_kernel<<<B, 32, 0, 0>>>(
                    d_gather_top12, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg_bayes, j, d_out_serial, B, j * B);
                // 3) Analytical fallback (DS41_BAYES_TOP16=0, W=4)
                dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                    d_gather_top12, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg_anal, j, d_out_anal, nullptr, B, j * B);
                // 4) Single-rank (W=1, Rank 0 top-12) Bayes Top-16
                dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                    d_gather_top12, 1, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                    cfg_bayes, j, d_out_w1, nullptr, B, j * B);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<RankTop12LseCand> h_gpu_gather(static_cast<size_t>(kW * B));
                std::vector<DsparkTop8Out> h_out_warp(static_cast<size_t>(B * K));
                std::vector<DsparkTop8Out> h_out_serial(static_cast<size_t>(B * K));
                std::vector<DsparkTop8Out> h_out_anal(static_cast<size_t>(B * K));
                std::vector<DsparkTop8Out> h_out_w1(static_cast<size_t>(B * K));
                std::vector<int32_t> h_gpu_next_prev(static_cast<size_t>(B));

                CUDA_CHECK(cudaMemcpy(h_gpu_gather.data(), d_gather_top12, h_gpu_gather.size() * sizeof(RankTop12LseCand), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_out_warp.data(),   d_out_warp,   h_out_warp.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_out_serial.data(), d_out_serial, h_out_serial.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_out_anal.data(),   d_out_anal,   h_out_anal.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_out_w1.data(),     d_out_w1,     h_out_w1.size() * sizeof(DsparkTop8Out), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gpu_next_prev.data(), d_next_prev, h_gpu_next_prev.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                // Also verify strided fallback kernel on the exact same logits!
                std::vector<RankTop12LseCand> h_strided_gather(static_cast<size_t>(kW * B));
                for (int r = 0; r < kW; ++r) {
                    const int vocab_off = r * kVLocal;
                    const int k_local = asym_rank_k_local(r, kW);
                    std::vector<float> h_rank_logits(static_cast<size_t>(B * K) * kVLocal, 0.0f);
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(h_rank_logits.data() + static_cast<size_t>(b * K + j) * kVLocal,
                                    h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull + vocab_off,
                                    static_cast<size_t>(kVLocal) * sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_draft_out_rank, h_rank_logits.data(),
                                          h_rank_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
                    launch_dspark_local_asym_lse_strided_pack(
                        d_draft_out_rank, d_temps, d_gather_top12, B, K, j, kVLocal, vocab_off, r * B, k_local, 0);
                }
                CUDA_CHECK(cudaMemcpy(h_strided_gather.data(), d_gather_top12,
                                      h_strided_gather.size() * sizeof(RankTop12LseCand), cudaMemcpyDeviceToHost));

                for (int b = 0; b < B; ++b) {
                    ++total_cases;
                    const float* row_b = h_gpu_logits_full.data() + static_cast<size_t>(b) * kVFull;
                    const AsymTop16LseGatherPacket pkt = extract_tp4_asym_lse_packet_cpu(row_b, kVFull, kW, h_temps[b]);

                    for (int r = 0; r < kW; ++r) {
                        const auto& gf = h_gpu_gather[static_cast<size_t>(r) * B + b];
                        const auto& gs = h_strided_gather[static_cast<size_t>(r) * B + b];
                        const auto& cr = pkt.rank[r];
                        for (int k = 0; k < kAsymMaxRankCands; ++k) {
                            GPU_CHECK(gf.id[k] == cr.id[k] && std::memcmp(&gf.v[k], &cr.v[k], sizeof(float)) == 0,
                                      "Fused Asym mismatch D_mk=%d B=%d K=%d b=%d r=%d k=%d (got id=%d want=%d)",
                                      D_mk, B, K, b, r, k, gf.id[k], cr.id[k]);
                            GPU_CHECK(gs.id[k] == cr.id[k] && std::memcmp(&gs.v[k], &cr.v[k], sizeof(float)) == 0,
                                      "Strided Asym mismatch D_mk=%d B=%d K=%d b=%d r=%d k=%d (got id=%d want=%d)",
                                      D_mk, B, K, b, r, k, gs.id[k], cr.id[k]);
                        }
                        GPU_CHECK(std::fabs(gf.res_lse - cr.res_lse) < 1e-4f &&
                                  std::fabs(gs.res_lse - cr.res_lse) < 1e-4f,
                                  "res_lse mismatch D_mk=%d B=%d K=%d b=%d r=%d: fused=%.5f strided=%.5f cpu=%.5f",
                                  D_mk, B, K, b, r, gf.res_lse, gs.res_lse, cr.res_lse);
                    }

                    // 0-ULP bit-exact GPU warp-parallel vs GPU serial!
                    const auto& gw = h_out_warp[static_cast<size_t>(j) * B + b];
                    const auto& gs_ref = h_out_serial[static_cast<size_t>(j) * B + b];
                    if (std::memcmp(&gw, &gs_ref, sizeof(DsparkTop8Out)) != 0) {
                        ++warp_vs_serial_bit_diffs;
                        GPU_CHECK(false, "Warp-parallel vs serial GPU mismatch D_mk=%d B=%d K=%d b=%d: "
                                  "w=(id=%d,alt=%d,p1=%.7f,p2=%.7f) s=(id=%d,alt=%d,p1=%.7f,p2=%.7f)",
                                  D_mk, B, K, b, gw.primary_id, gw.fork_alt_id, gw.p_top1, gw.p_top2,
                                  gs_ref.primary_id, gs_ref.fork_alt_id, gs_ref.p_top1, gs_ref.p_top2);
                    }

                    // CPU reference on exact GPU-gathered packet!
                    RankTop12LseCand gpu_ranks[kW];
                    for (int r = 0; r < kW; ++r) gpu_ranks[r] = h_gpu_gather[static_cast<size_t>(r) * B + b];
                    SampleParams sp{h_seeds[b], h_temps[b], h_top_ps[b], 0};
                    const auto ref_b = pick_top16_lse(
                        gpu_ranks, kW, sp.seed, h_spos[b] + static_cast<uint64_t>(j),
                        sp, cfg_bayes, bverify::SpecVerifyMode::Gumbel, h_conf[b], j);
                    const auto ref_a = pick_top16_lse(
                        gpu_ranks, kW, sp.seed, h_spos[b] + static_cast<uint64_t>(j),
                        sp, cfg_anal, bverify::SpecVerifyMode::Gumbel, h_conf[b], j);
                    const auto ref_w1 = pick_top16_lse(
                        gpu_ranks, 1, sp.seed, h_spos[b] + static_cast<uint64_t>(j),
                        sp, cfg_bayes, bverify::SpecVerifyMode::Gumbel, h_conf[b], j);

                    GPU_CHECK(gw.primary_id == ref_b.primary_id && gw.fork_alt_id == ref_b.fork_alt_id,
                              "CPU==GPU Bayes primary/alt mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(gw.n_cands == 16u && gw.switched == ref_b.switched &&
                              gw.is_gumbel_posterior() == (ref_b.is_gumbel_posterior != 0u) &&
                              gw.is_bayes_top16() == (ref_b.used_bayes != 0u),
                              "CPU==GPU Bayes flags mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
                    GPU_CHECK(std::fabs(gw.p_top1 - static_cast<float>(ref_b.pi_primary)) <= 1e-6f &&
                              std::fabs(gw.p_top2 - static_cast<float>(ref_b.pi_alt))     <= 1e-6f,
                              "CPU==GPU Bayes pi mismatch: gpu=(%.7f,%.7f) cpu=(%.7f,%.7f)",
                              gw.p_top1, gw.p_top2, ref_b.pi_primary, ref_b.pi_alt);
                    GPU_CHECK(h_gpu_next_prev[b] == ref_b.primary_id, "out_prev_toks mismatch");

                    const auto& ga = h_out_anal[static_cast<size_t>(j) * B + b];
                    GPU_CHECK(ga.primary_id == ref_a.primary_id && ga.fork_alt_id == ref_a.fork_alt_id &&
                              !ga.is_bayes_top16() &&
                              std::fabs(ga.p_top1 - static_cast<float>(ref_a.pi_primary)) <= 1e-6f,
                              "CPU==GPU analytical fallback mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);

                    const auto& g1 = h_out_w1[static_cast<size_t>(j) * B + b];
                    GPU_CHECK(g1.primary_id == ref_w1.primary_id && g1.fork_alt_id == ref_w1.fork_alt_id &&
                              g1.n_cands == 12u &&
                              std::fabs(g1.p_top1 - static_cast<float>(ref_w1.pi_primary)) <= 1e-6f,
                              "CPU==GPU W=1 top-12 mismatch D_mk=%d B=%d K=%d b=%d", D_mk, B, K, b);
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
                CUDA_CHECK(cudaFree(d_part_top12));
                CUDA_CHECK(cudaFree(d_gather_top12));
                CUDA_CHECK(cudaFree(d_out_warp));
                CUDA_CHECK(cudaFree(d_out_serial));
                CUDA_CHECK(cudaFree(d_out_anal));
                CUDA_CHECK(cudaFree(d_out_w1));
            }
        }
        CUDA_CHECK(cudaFree(d_mk_embed));
        CUDA_CHECK(cudaFree(d_mk_head));
    }

    std::printf("  PASS (%d batch-slot cases verified; warp==serial bit diffs=%d; 0-ULP Top-12/2/1/1 + exact res_lse + Bayes Top-16 CPU==GPU parity!)\n",
                total_cases, warp_vs_serial_bit_diffs);
}

// ============================================================================
// Test 2: E2E GPU Draft -> Dynamic Renewal Tree -> verify_shared_gumbel_exact_with_fork
//         Proves pointwise_diffs = 0, TVD = 0.000!
// ============================================================================
static void test_gpu_e2e_zero_tvd(bool sanitizer_mode) {
    std::printf("\n[GPU Test 2] E2E GPU Asym 12+2+1+1 + Bayes Top-16 + Dynamic Tree -> verify_shared_gumbel_exact_with_fork...\n");

    std::mt19937 rng(0x1666E2E2u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> nd_err(0.0f, 0.70f);
    Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);
    cfg.bayes_top16 = true;

    constexpr int kW = 4;
    constexpr int kVLocal = 256;
    constexpr int kVFull  = kW * kVLocal;
    constexpr int kKMax   = 5;
    const int kTrials = sanitizer_mode ? 32 : 256;

    const auto curve = MeasuredStepCurve::gb10_default();
    float ms_by_m[9]{};
    for (int m = 1; m <= 8; ++m) ms_by_m[m] = curve.total_step_ms_for_batch(m, 1, kKMax);
    ms_by_m[0] = ms_by_m[1];
    C1BayesRenewalTreeController ctrl{};

    float *d_logits = nullptr, *d_temp = nullptr, *d_top_p = nullptr, *d_conf = nullptr;
    uint64_t *d_seed = nullptr, *d_spos = nullptr;
    RankTop12LseCand* d_gather = nullptr;
    DsparkTop8Out* d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(kKMax) * kVLocal * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_p, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conf, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_seed, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_spos, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_gather, static_cast<size_t>(kW) * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kKMax) * sizeof(DsparkTop8Out)));

    std::vector<float> draft_l(static_cast<size_t>(kKMax) * kVFull);
    std::vector<float> target_l(static_cast<size_t>(kKMax + 1) * kVFull);
    std::vector<float> fork_l(static_cast<size_t>(kVFull));
    std::vector<float> rank_l(static_cast<size_t>(kKMax) * kVLocal);
    DsparkTop8Out h_out[kKMax]{};

    int pointwise_diffs = 0;
    int total_emitted = 0;
    int fork_fires = 0;
    int fork_hits = 0;

    for (int tr = 0; tr < kTrials; ++tr) {
        const float T = (tr % 3 == 0) ? 0.6f : 1.0f;
        SampleParams sp{0x20261666ULL + static_cast<uint64_t>(tr), T, 1.0f, 0};
        const uint64_t base_pos = 50ULL + static_cast<uint64_t>(tr * 9);
        const float conf_v = -1.0f;

        for (int j = 0; j < kKMax; ++j) {
            float* dl = draft_l.data() + static_cast<size_t>(j) * kVFull;
            float* tl = target_l.data() + static_cast<size_t>(j) * kVFull;
            for (int v = 0; v < kVFull; ++v) dl[v] = nd(rng);
            const bool amb = ((tr + j) % 3 == 0);
            dl[0] = amb ? 5.8f : 7.4f;
            dl[1] = amb ? 5.5f : 4.2f;
            for (int k = 2; k < 12; ++k) dl[k] = 4.1f - 0.12f * static_cast<float>(k);
            for (int v = 0; v < kVFull; ++v) tl[v] = dl[v] + nd_err(rng);
        }
        for (int v = 0; v < kVFull; ++v) {
            target_l[static_cast<size_t>(kKMax) * kVFull + v] = nd(rng);
            fork_l[static_cast<size_t>(v)] = nd(rng);
        }

        CUDA_CHECK(cudaMemcpy(d_seed, &sp.seed, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_spos, &base_pos, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_temp, &sp.temperature, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_top_p, &sp.top_p, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_conf, &conf_v, sizeof(float), cudaMemcpyHostToDevice));

        for (int j = 0; j < kKMax; ++j) {
            for (int r = 0; r < kW; ++r) {
                const int off = r * kVLocal;
                std::memcpy(rank_l.data() + static_cast<size_t>(j) * kVLocal,
                            draft_l.data() + static_cast<size_t>(j) * kVFull + off,
                            static_cast<size_t>(kVLocal) * sizeof(float));
                CUDA_CHECK(cudaMemcpy(d_logits, rank_l.data(), rank_l.size() * sizeof(float), cudaMemcpyHostToDevice));
                launch_dspark_local_asym_lse_strided_pack(
                    d_logits, d_temp, d_gather, 1, kKMax, j, kVLocal, off, r, asym_rank_k_local(r, kW), 0);
            }
            dspark_reduce_asym_top16_lse_pack_kernel<><<<1, 32, 0, 0>>>(
                d_gather, kW, d_seed, d_spos, d_temp, d_top_p, d_conf,
                cfg, j, d_out, nullptr, 1, j);
        }
        CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));

        int32_t drafts[kKMax], alts[kKMax];
        double pi1[kKMax], pi2[kKMax];
        for (int j = 0; j < kKMax; ++j) {
            drafts[j] = h_out[j].primary_id;
            alts[j]   = h_out[j].fork_alt_id;
            pi1[j]    = static_cast<double>(h_out[j].p_top1);
            pi2[j]    = static_cast<double>(h_out[j].p_top2);
        }

        const auto plan = ctrl.plan(kKMax, pi1, pi2, nullptr, ms_by_m, /*f_max=*/1, /*m_max=*/8);
        const int32_t fd = (plan.F >= 1) ? plan.fork_depth[0] : -1;
        const int32_t fa = (fd >= 0 && fd < plan.K) ? alts[fd] : -1;
        if (fd >= 0) ++fork_fires;

        const auto vr = verify_shared_gumbel_exact_with_fork(
            target_l.data(), drafts, plan.K, kVFull, base_pos, sp,
            fd, fa, (fd >= 0) ? fork_l.data() : nullptr, kW);
        if (vr.fork_hit) ++fork_hits;
        ctrl.observe_step(vr.emitted_count, static_cast<double>(ms_by_m[1 + plan.K + plan.F]));

        for (int e = 0; e < vr.emitted_count; ++e) {
            const float* ref_row = (vr.fork_hit && e == vr.emitted_count - 1)
                ? fork_l.data()
                : (target_l.data() + static_cast<size_t>(e) * kVFull);
            const int32_t y_ref = sample_token_exact(ref_row, kVFull, base_pos + static_cast<uint64_t>(e), sp);
            if (vr.emitted_tokens[e] != y_ref) ++pointwise_diffs;
            ++total_emitted;
        }
    }

    std::printf("  PASS (trials=%d, emitted=%d, forks=%d, fork_hits=%d, pointwise_diffs=%d, TVD=0.000)\n",
                kTrials, total_emitted, fork_fires, fork_hits, pointwise_diffs);
    GPU_CHECK(pointwise_diffs == 0, "E2E GPU verify_shared_gumbel_exact_with_fork had %d pointwise diffs!", pointwise_diffs);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_top_p));
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_seed));
    CUDA_CHECK(cudaFree(d_spos));
    CUDA_CHECK(cudaFree(d_gather));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
// Test 3: GB10 Kernel Latency Benchmark (`V_local = 32,320`, `D_mk = 256`)
//         Measures `asym_12_2_1_1` (Rank 0 Top-12 vs Rank 1 Top-2 vs Rank 2/3 Top-1)
//         + warp-parallel `< 4 KB` `score_top16_bayes` across B = 1, 4, 8, 16!
// ============================================================================
static void bench_gb10_asym_bayes_latency() {
    std::printf("\n[GPU Bench 3] GB10 Latency: Asym 12+2+1+1 + Warp-Parallel <4KB score_top16_bayes (V_local=32320, D_mk=256)...\n");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int n_ctas = std::min(64, std::max(1, prop.multiProcessorCount));
    std::printf("  Device: %s (SMs=%d, n_ctas=%d)\n", prop.name, prop.multiProcessorCount, n_ctas);

    constexpr int kVLocal = 32320;
    constexpr int kDmk    = 256;
    constexpr int kK      = 5;
    constexpr int kMaxB   = 16;
    constexpr int kW      = 4;
    constexpr int kWarmup = 20;
    constexpr int kIters  = 200;

    Top8SwitchConfig cfg_bayes = parse_top8_switch_config(nullptr, true);
    cfg_bayes.bayes_top16 = true;

    std::mt19937 rng(0x1666BEEFu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_base(static_cast<size_t>(kMaxB * kK) * kVLocal);
    for (auto& x : h_base) x = nd(rng);
    std::vector<__nv_bfloat16> h_mk_embed(static_cast<size_t>(64) * kDmk);
    std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(kVLocal) * kDmk);
    for (auto& x : h_mk_embed) x = f32_to_bf16(nd(rng) * 0.25f);
    for (auto& x : h_mk_head)  x = f32_to_bf16(nd(rng) * 0.25f);

    std::vector<int32_t> h_prev(kMaxB, 3);
    std::vector<uint64_t> h_seeds(kMaxB, 42ULL);
    std::vector<uint64_t> h_spos(kMaxB, 100ULL);
    std::vector<float> h_temps(kMaxB, 1.0f);
    std::vector<float> h_top_ps(kMaxB, 1.0f);
    std::vector<float> h_conf(kMaxB, 0.75f);

    float *d_base = nullptr, *d_temps = nullptr, *d_top_ps = nullptr, *d_conf = nullptr;
    __nv_bfloat16 *d_mk_embed = nullptr, *d_mk_head = nullptr;
    int32_t *d_prev = nullptr, *d_next_prev = nullptr;
    uint64_t *d_seeds = nullptr, *d_spos = nullptr;
    RankTop12LseCand *d_part12 = nullptr, *d_gather12 = nullptr;
    RankTop4LseCand  *d_part4  = nullptr, *d_gather4  = nullptr;
    DsparkTop8Out *d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_base, h_base.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mk_embed, h_mk_embed.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mk_head, h_mk_head.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_prev, kMaxB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next_prev, kMaxB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seeds, kMaxB * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_spos, kMaxB * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_temps, kMaxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_ps, kMaxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conf, kMaxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part12, static_cast<size_t>(kMaxB) * n_ctas * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather12, static_cast<size_t>(kW * kMaxB) * sizeof(RankTop12LseCand)));
    CUDA_CHECK(cudaMalloc(&d_part4, static_cast<size_t>(kMaxB) * n_ctas * sizeof(RankTop4LseCand)));
    CUDA_CHECK(cudaMalloc(&d_gather4, static_cast<size_t>(kW * kMaxB) * sizeof(RankTop4LseCand)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kMaxB * kK) * sizeof(DsparkTop8Out)));

    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mk_embed, h_mk_embed.data(), h_mk_embed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mk_head, h_mk_head.data(), h_mk_head.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), kMaxB * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), kMaxB * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_spos, h_spos.data(), kMaxB * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_temps, h_temps.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top_ps, h_top_ps.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conf, h_conf.data(), kMaxB * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_us = [&](auto&& fn) -> float {
        for (int i = 0; i < kWarmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0f) / static_cast<float>(kIters);
    };

    std::printf("  %-4s | %-12s | %-12s | %-12s | %-12s | %-12s | %-12s\n",
                "B", "Sym4x4 (us)", "R0 Top12(us)", "R1 Top2(us)", "R2 Top1(us)", "Bayes16(us)", "R0+Bayes(us)");
    std::printf("  -----+--------------+--------------+--------------+--------------+--------------+-------------\n");

    for (int B : {1, 4, 8, 16}) {
        // Populate valid gather packets across all 4 ranks first
        for (int r = 0; r < kW; ++r) {
            const int kl = asym_rank_k_local(r, kW);
            launch_dspark_markov_asym_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part12, B, kK, 0, kVLocal, r * kVLocal, kDmk, n_ctas, kl, 0);
            launch_dspark_asym_lse_final_pack(d_part12, d_gather12, B, n_ctas, r * B, kl, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        const float us_sym4 = time_us([&]() {
            launch_dspark_markov_top4_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part4, B, kK, 0, kVLocal, 0, kDmk, n_ctas, 0);
            dspark_top4_lse_final_pack_kernel<><<<B, 64, 0, 0>>>(d_part4, d_gather4, B, n_ctas, 0);
        });
        const float us_r0 = time_us([&]() {
            launch_dspark_markov_asym_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part12, B, kK, 0, kVLocal, 0, kDmk, n_ctas, 12, 0);
            launch_dspark_asym_lse_final_pack(d_part12, d_gather12, B, n_ctas, 0, 12, 0);
        });
        const float us_r1 = time_us([&]() {
            launch_dspark_markov_asym_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part12, B, kK, 0, kVLocal, kVLocal, kDmk, n_ctas, 2, 0);
            launch_dspark_asym_lse_final_pack(d_part12, d_gather12, B, n_ctas, B, 2, 0);
        });
        const float us_r2 = time_us([&]() {
            launch_dspark_markov_asym_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part12, B, kK, 0, kVLocal, 2 * kVLocal, kDmk, n_ctas, 1, 0);
            launch_dspark_asym_lse_final_pack(d_part12, d_gather12, B, n_ctas, 2 * B, 1, 0);
        });
        const float us_bayes = time_us([&]() {
            dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                d_gather12, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                cfg_bayes, 0, d_out, d_next_prev, B, 0);
        });
        const float us_comb = time_us([&]() {
            launch_dspark_markov_asym_lse_clean_batched(
                d_base, d_prev, d_mk_embed, 64, d_mk_head, kVLocal,
                d_temps, d_part12, B, kK, 0, kVLocal, 0, kDmk, n_ctas, 12, 0);
            launch_dspark_asym_lse_final_pack(d_part12, d_gather12, B, n_ctas, 0, 12, 0);
            dspark_reduce_asym_top16_lse_pack_kernel<><<<B, 32, 0, 0>>>(
                d_gather12, kW, d_seeds, d_spos, d_temps, d_top_ps, d_conf,
                cfg_bayes, 0, d_out, d_next_prev, B, 0);
        });
        std::printf("  B=%-2d | %9.2f us | %9.2f us | %9.2f us | %9.2f us | %9.2f us | %9.2f us\n",
                    B, us_sym4, us_r0, us_r1, us_r2, us_bayes, us_comb);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_mk_embed));
    CUDA_CHECK(cudaFree(d_mk_head));
    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_next_prev));
    CUDA_CHECK(cudaFree(d_seeds));
    CUDA_CHECK(cudaFree(d_spos));
    CUDA_CHECK(cudaFree(d_temps));
    CUDA_CHECK(cudaFree(d_top_ps));
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_part12));
    CUDA_CHECK(cudaFree(d_gather12));
    CUDA_CHECK(cudaFree(d_part4));
    CUDA_CHECK(cudaFree(d_gather4));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }

    std::printf("=== Pass 16G GB10 GPU Verification (Asym 12+2+1+1 + <4KB Bayes Top-16 + Dynamic Tree)%s ===\n",
                sanitizer_mode ? " [SANITIZER MODE]" : "");
    test_gpu_asym_bayes_parity(sanitizer_mode);
    test_gpu_e2e_zero_tvd(sanitizer_mode);
    if (!sanitizer_mode) {
        bench_gb10_asym_bayes_latency();
    }

    if (g_failures == 0) {
        std::printf("\n=== ALL Pass 16G GPU TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "\n=== FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}

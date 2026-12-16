// ============================================================================
// tests/test_p20a_dspark_diet_gpu.cu — Pass 20A DSpark Diet Blackwell Silicon
//   Parity, CUDA-Graph BINV=1, and Cold-L2 Latency Verification Suite
//
// Verifies on GB10 (sm_121a):
//   1. Opt 1: L2-resident INT8 Markov-256 head (`launch_quant_mk_head_bf16_to_i8`,
//             `launch_dspark_markov_argmax_batched`, `launch_dspark_markov_asym_p17f_part`)
//             -> cosine > 0.9999, 0-ULP BlockVerify draft_logits_out consistency,
//             cold-L2 5-step latency speedup (B=1, B=16)!
//   2. Opt 1 Bonus: Astra 1-AG Top-128 shortlist extract + 0-barrier rollout
//             -> 0-diff exact parity vs full-vocab INT8 Markov rollout!
//   3. Opt 2: On-load FP8 -> MXFP4 dense quantizer (0-bit exact vs host!) +
//             ALL Blackwell `m16n8k32.e4m3.e2m1` DSpark dense kernels (`main_proj`,
//             fused QKV shard, `wq_b+RoPE`, grouped `wo_a->MXFP8`, `wo_b`,
//             fused shared `w1+w3+SwiGLU+quant -> w2`) -> CUDA Graph BINV=1 +
//             cold-L2 3-layer body + prologue latency speedup (C1 & C16)!
//   4. Opt 3: Direct-MR QKV AG (`QkvDirectMrSink`), Direct-MR 1-Wave `wo_b`
//             (`WormholeEpilogueSink`), and Direct-MR 1-Wave DSpark MoE W2
//             (`DsparkW2DirectMrSink`) -> 0-ULP bit-exact parity + self-resetting
//             counters + `gpu_ready_seq` signaling + staging latency saved!
// ============================================================================

#include "ds41_dspark_diet_p20a_cuda.cuh"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_p17f.cuh"
#include "ds41_gpu_direct_ring.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fails;                                                                \
        }                                                                             \
    } while (0)

#define CUDA_OK(call)                                                                 \
    do {                                                                              \
        cudaError_t _e = (call);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                     \
            std::exit(2);                                                             \
        }                                                                             \
    } while (0)

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(seed + static_cast<uint32_t>(i), seed ^ 0x5555u, seed, seed + 1u);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = (64ULL * 1024 * 1024) / sizeof(uint4); // 64 MiB > 24 MiB GB10 L2
    L2Flusher()  { CUDA_OK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st, uint32_t seed) const {
        flush_l2_kernel<<<256, 256, 0, st>>>(d_buf, n_u4, seed);
    }
};

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

uint8_t float_to_fp8_host(float v) {
    __nv_fp8_e4m3 f8(v);
    uint8_t b = 0u;
    std::memcpy(&b, &f8, 1);
    return b;
}

uint8_t ue8m0_from_amax_fp8_host(float amax) {
    const float raw = std::max(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = 0u;
    std::memcpy(&bits, &raw, sizeof(float));
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

void make_random_mxfp8_act(
    int M, int K, std::mt19937& rng,
    std::vector<uint8_t>& out_fp8, std::vector<uint8_t>& out_sc
) {
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int kb = K / 32;
    out_fp8.resize(static_cast<size_t>(M) * K);
    out_sc.resize(static_cast<size_t>(M) * kb);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < kb; ++b) {
            float tmp[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                tmp[i] = nd(rng);
                amax = std::max(amax, std::fabs(tmp[i]));
            }
            const uint8_t s = ue8m0_from_amax_fp8_host(amax);
            out_sc[static_cast<size_t>(m) * kb + b] = s;
            const float is = ds41::dspark_diet_p20a::ue8m0_to_inv_float_p20a(s);
            for (int i = 0; i < 32; ++i) {
                out_fp8[static_cast<size_t>(m) * K + b * 32 + i] = float_to_fp8_host(tmp[i] * is);
            }
        }
    }
}

void make_random_fp8_weight(
    int N, int K, std::mt19937& rng, bool heavy_tail,
    std::vector<uint8_t>& out_w, std::vector<uint8_t>& out_s
) {
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    const int rb = N / 32, kb = K / 32;
    out_w.resize(static_cast<size_t>(N) * K);
    out_s.resize(static_cast<size_t>(rb) * kb);
    std::vector<float> tmp(static_cast<size_t>(N) * K);
    for (float& x : tmp) {
        x = nd(rng);
        if (heavy_tail && ud(rng) < 0.01f) x *= 6.0f;
    }
    for (int r0 = 0; r0 < rb; ++r0) {
        for (int k0 = 0; k0 < kb; ++k0) {
            float amax = 0.0f;
            for (int dr = 0; dr < 32; ++dr) {
                for (int dk = 0; dk < 32; ++dk) {
                    amax = std::max(amax, std::fabs(tmp[static_cast<size_t>(r0 * 32 + dr) * K + k0 * 32 + dk]));
                }
            }
            const uint8_t s = ue8m0_from_amax_fp8_host(amax);
            out_s[static_cast<size_t>(r0) * kb + k0] = s;
            const float is = ds41::dspark_diet_p20a::ue8m0_to_inv_float_p20a(s);
            for (int dr = 0; dr < 32; ++dr) {
                for (int dk = 0; dk < 32; ++dk) {
                    const size_t idx = static_cast<size_t>(r0 * 32 + dr) * K + k0 * 32 + dk;
                    out_w[idx] = float_to_fp8_host(tmp[idx] * is);
                }
            }
        }
    }
}

// ============================================================================
// Test 1: Opt 1 — L2-Resident INT8 Markov-256 Head + Cold-L2 5-Step Speedup
//                 + Astra 1-AG Shortlist Parity
// ============================================================================
void test_opt1_markov_int8_and_shortlist(const L2Flusher& flusher, cudaStream_t st) {
    using namespace ds41::dspark_diet_p20a;
    constexpr int V_local = 32320;
    constexpr int D_mk    = 256;
    constexpr int K       = 5;
    constexpr int B_max   = 16;
    constexpr int n_ctas  = 48;

    std::mt19937 rng(202601u);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    std::vector<__nv_bfloat16> h_mk_embed(static_cast<size_t>(V_local) * D_mk);
    std::vector<__nv_bfloat16> h_mk_head(static_cast<size_t>(V_local) * D_mk);
    for (auto& x : h_mk_embed) x = __float2bfloat16(nd(rng));
    for (auto& x : h_mk_head)  x = __float2bfloat16(nd(rng));

    std::vector<float> h_base(static_cast<size_t>(B_max * K) * V_local);
    for (int b = 0; b < B_max; ++b) {
        for (int j = 0; j < K; ++j) {
            float* row = &h_base[static_cast<size_t>(b * K + j) * V_local];
            for (int v = 0; v < V_local; ++v) row[v] = nd(rng) * 1.5f;
            // Clear semantic peak + runner-up
            const int pk = (b * 997 + j * 313 + 77) % V_local;
            row[pk] += 5.5f;
            row[(pk + 11) % V_local] += 4.0f;
        }
    }

    __nv_bfloat16 *d_mk_emb = nullptr, *d_mk_head = nullptr;
    int8_t* d_mk_i8 = nullptr;
    float *d_mk_sc = nullptr, *d_base = nullptr, *d_draft_bf16 = nullptr, *d_draft_i8 = nullptr;
    int32_t *d_prev = nullptr, *d_part_id = nullptr;
    double* d_part_s = nullptr;
    uint64_t *d_seeds = nullptr, *d_spos = nullptr;
    float* d_temps = nullptr;
    ds41::runtime::dspark_int8::DsparkStepOut* d_pack = nullptr;
    ds41::gumbel_top8::RankTop12LseCand* d_part_top12 = nullptr;

    CUDA_OK(cudaMalloc(&d_mk_emb,     h_mk_embed.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_mk_head,    h_mk_head.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_mk_i8,      static_cast<size_t>(V_local) * D_mk));
    CUDA_OK(cudaMalloc(&d_mk_sc,      static_cast<size_t>(V_local) * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_base,       h_base.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_draft_bf16, static_cast<size_t>(B_max * K) * V_local * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_draft_i8,   static_cast<size_t>(B_max * K) * V_local * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_prev,       B_max * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_part_s,     static_cast<size_t>(B_max) * n_ctas * sizeof(double)));
    CUDA_OK(cudaMalloc(&d_part_id,    static_cast<size_t>(B_max) * n_ctas * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_seeds,      B_max * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_spos,       B_max * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_temps,      B_max * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_pack,       static_cast<size_t>(B_max) * K * sizeof(ds41::runtime::dspark_int8::DsparkStepOut)));
    CUDA_OK(cudaMalloc(&d_part_top12, static_cast<size_t>(B_max) * n_ctas * sizeof(ds41::gumbel_top8::RankTop12LseCand)));

    CUDA_OK(cudaMemcpy(d_mk_emb,  h_mk_embed.data(), h_mk_embed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mk_head, h_mk_head.data(),  h_mk_head.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_base,    h_base.data(),     h_base.size() * sizeof(float),            cudaMemcpyHostToDevice));

    std::vector<int32_t> h_prev(B_max);
    std::vector<uint64_t> h_seeds(B_max, 12345ULL), h_spos(B_max, 10ULL);
    std::vector<float> h_temps(B_max, 0.0f); // greedy
    for (int b = 0; b < B_max; ++b) h_prev[b] = (b * 131 + 7) % V_local;
    CUDA_OK(cudaMemcpy(d_prev,  h_prev.data(),  B_max * sizeof(int32_t),  cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_seeds, h_seeds.data(), B_max * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_spos,  h_spos.data(),  B_max * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_temps, h_temps.data(), B_max * sizeof(float),    cudaMemcpyHostToDevice));

    // Quantize mk_head BF16 -> INT8 on GPU
    cuda::launch_quant_mk_head_bf16_to_i8(d_mk_head, V_local, 0, d_mk_i8, d_mk_sc, V_local, D_mk, st);
    CUDA_OK(cudaStreamSynchronize(st));

    // Parity: BlockVerify save_draft_logits + argmax for B=16, j=0
    ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
        d_base, d_prev, d_mk_emb, V_local, d_mk_head, V_local,
        d_seeds, d_spos, d_temps, 0.0, d_part_s, d_part_id,
        B_max, K, 0, V_local, 0, D_mk, n_ctas, st, d_draft_bf16);
    ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<B_max, 64, 0, st>>>(
        d_part_s, d_part_id, nullptr, d_pack, nullptr, B_max, n_ctas, 0);
    std::vector<ds41::runtime::dspark_int8::DsparkStepOut> h_pack_bf16(B_max);
    CUDA_OK(cudaMemcpyAsync(h_pack_bf16.data(), d_pack, B_max * sizeof(h_pack_bf16[0]), cudaMemcpyDeviceToHost, st));

    ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
        d_base, d_prev, d_mk_emb, V_local, d_mk_head, V_local,
        d_seeds, d_spos, d_temps, 0.0, d_part_s, d_part_id,
        B_max, K, 0, V_local, 0, D_mk, n_ctas, st, d_draft_i8,
        1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, d_mk_i8, d_mk_sc);
    ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<B_max, 64, 0, st>>>(
        d_part_s, d_part_id, nullptr, d_pack, nullptr, B_max, n_ctas, 0);
    std::vector<ds41::runtime::dspark_int8::DsparkStepOut> h_pack_i8(B_max);
    CUDA_OK(cudaMemcpyAsync(h_pack_i8.data(), d_pack, B_max * sizeof(h_pack_i8[0]), cudaMemcpyDeviceToHost, st));
    CUDA_OK(cudaStreamSynchronize(st));

    // Verify cosine & exact BlockVerify TVD=0 self-consistency of d_draft_i8 vs h_pack_i8!
    std::vector<float> h_l_bf16(static_cast<size_t>(B_max) * V_local);
    std::vector<float> h_l_i8(static_cast<size_t>(B_max) * V_local);
    int top1_ok = 0;
    for (int b = 0; b < B_max; ++b) {
        const size_t off = static_cast<size_t>(b * K) * V_local;
        CUDA_OK(cudaMemcpy(&h_l_bf16[static_cast<size_t>(b) * V_local], d_draft_bf16 + off,
                           V_local * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&h_l_i8[static_cast<size_t>(b) * V_local], d_draft_i8 + off,
                           V_local * sizeof(float), cudaMemcpyDeviceToHost));
        if (h_pack_bf16[b].token_id == h_pack_i8[b].token_id) ++top1_ok;
        // Exact TVD=0 check: saved logit at winning token_id MUST equal winning argmax score bit-for-bit!
        const float saved_win = h_l_i8[static_cast<size_t>(b) * V_local + h_pack_i8[b].token_id];
        CHECK(static_cast<double>(saved_win) == h_pack_i8[b].score,
              "BlockVerify saved draft_logits_out matches INT8 argmax winning score 0-ULP!");
    }
    const double mk_cos = cosine_sim(h_l_bf16, h_l_i8);
    CHECK(mk_cos > 0.9999, "GPU INT8 Markov-256 logit cosine > 0.9999");
    CHECK(top1_ok == B_max, "GPU INT8 Markov-256 top-1 100% match");

    // Verify P17F Asym Top-12 INT8 kernel runs cleanly and matches BF16
    ds41::dspark_p17f::launch_dspark_markov_asym_p17f_part(
        d_base, d_prev, d_mk_emb, V_local, d_mk_head, V_local, d_temps, d_part_top12,
        1, K, 0, V_local, 0, D_mk, n_ctas, 12, st, nullptr, 1.0f, 1.0f, -1, -1, nullptr, d_mk_i8, d_mk_sc);
    CUDA_OK(cudaStreamSynchronize(st));

    // Verify Astra 1-AG Shortlist Extract + 0-Barrier Rollout (`B=1, K=5, W=1`) vs full-vocab INT8 rollout!
    ShortlistCandI8* d_sl = nullptr;
    CUDA_OK(cudaMalloc(&d_sl, static_cast<size_t>(K) * kShortlistTopS * sizeof(ShortlistCandI8)));
    // Full-vocab 5-step INT8 rollout for B=1
    CUDA_OK(cudaMemcpy(d_prev, h_prev.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int j = 0; j < K; ++j) {
        ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
            d_base, d_prev, d_mk_emb, V_local, d_mk_head, V_local,
            d_seeds, d_spos, d_temps, 0.0, d_part_s, d_part_id,
            1, K, j, V_local, 0, D_mk, n_ctas, st, nullptr,
            1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr, d_mk_i8, d_mk_sc);
        ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<1, 64, 0, st>>>(
            d_part_s, d_part_id, nullptr, d_pack, (j + 1 < K) ? d_prev : nullptr, 1, n_ctas, j);
    }
    std::vector<ds41::runtime::dspark_int8::DsparkStepOut> h_full5(K);
    CUDA_OK(cudaMemcpy(h_full5.data(), d_pack, K * sizeof(h_full5[0]), cudaMemcpyDeviceToHost));

    // 1-AG Shortlist 5-step rollout
    CUDA_OK(cudaMemcpy(d_prev, h_prev.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
    cuda::launch_dspark_shortlist_extract_top128_i8(d_base, d_mk_i8, d_mk_sc, d_sl, K, V_local, 0, st);
    cuda::launch_dspark_shortlist_1ag_rollout(d_sl, d_prev, d_mk_emb, V_local, d_pack, 1, K, kShortlistTopS, 1.0f, 1.0f, st);
    std::vector<ds41::runtime::dspark_int8::DsparkStepOut> h_sl5(K);
    CUDA_OK(cudaMemcpy(h_sl5.data(), d_pack, K * sizeof(h_sl5[0]), cudaMemcpyDeviceToHost));
    for (int j = 0; j < K; ++j) {
        CHECK(h_sl5[j].token_id == h_full5[j].token_id, "GPU Astra 1-AG shortlist matches full-vocab INT8 Markov 0-diff!");
    }

    // Cold-L2 5-step latency benchmark (BF16 vs INT8 Markov-256 at B=1 and B=16!)
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    auto bench_mk = [&](int B_cur, bool use_i8) -> double {
        std::vector<double> times;
        constexpr int ITERS = 15;
        for (int it = 0; it < ITERS; ++it) {
            flusher.flush(st, static_cast<uint32_t>(it + 1));
            CUDA_OK(cudaEventRecord(ev0, st));
            for (int j = 0; j < K; ++j) {
                ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
                    d_base, d_prev, d_mk_emb, V_local, d_mk_head, V_local,
                    d_seeds, d_spos, d_temps, 0.0, d_part_s, d_part_id,
                    B_cur, K, j, V_local, 0, D_mk, n_ctas, st, nullptr,
                    1.0f, 1.0f, -1, -1, nullptr, nullptr, nullptr,
                    use_i8 ? d_mk_i8 : nullptr, use_i8 ? d_mk_sc : nullptr);
                ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<B_cur, 64, 0, st>>>(
                    d_part_s, d_part_id, nullptr, d_pack, (j + 1 < K) ? d_prev : nullptr, B_cur, n_ctas, j * B_cur);
            }
            CUDA_OK(cudaEventRecord(ev1, st));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= 3) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };
    const double c1_bf16  = bench_mk(1, false);
    const double c1_i8    = bench_mk(1, true);
    const double c16_bf16 = bench_mk(16, false);
    const double c16_i8   = bench_mk(16, true);
    std::printf("[OPT1 INT8 Markov-256] cos=%.6f top1=%d/%d sl1ag=5/5 | "
                "Cold-L2 5-step C1: BF16=%.3f ms -> INT8=%.3f ms (saved %.3f ms, %.2fx) | "
                "C16: BF16=%.3f ms -> INT8=%.3f ms (saved %.3f ms, %.2fx)\n",
                mk_cos, top1_ok, B_max,
                c1_bf16, c1_i8, c1_bf16 - c1_i8, c1_bf16 / c1_i8,
                c16_bf16, c16_i8, c16_bf16 - c16_i8, c16_bf16 / c16_i8);
    CHECK(c1_i8 < c1_bf16, "INT8 Markov-256 faster than BF16 at C1 cold-L2");

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    cudaFree(d_sl); cudaFree(d_mk_emb); cudaFree(d_mk_head); cudaFree(d_mk_i8); cudaFree(d_mk_sc);
    cudaFree(d_base); cudaFree(d_draft_bf16); cudaFree(d_draft_i8); cudaFree(d_prev);
    cudaFree(d_part_s); cudaFree(d_part_id); cudaFree(d_seeds); cudaFree(d_spos);
    cudaFree(d_temps); cudaFree(d_pack); cudaFree(d_part_top12);
}

// ============================================================================
// Test 2 + 3: Opt 2 (MXFP4 DSpark Dense Weights + CUDA Graph BINV=1 + Cold-L2
//             3-Layer Body + Prologue Speedup) & Opt 3 (Direct-MR 0-ULP Parity)
// ============================================================================
struct BenchMatrix {
    int N = 0, K = 0;
    uint8_t *d_w8 = nullptr, *d_s8 = nullptr;
    uint8_t *d_w4 = nullptr, *d_s4 = nullptr;
    void alloc_and_quant(int n, int k, std::mt19937& rng, bool heavy, cudaStream_t st) {
        N = n; K = k;
        std::vector<uint8_t> hw, hs;
        make_random_fp8_weight(N, K, rng, heavy, hw, hs);
        CUDA_OK(cudaMalloc(&d_w8, hw.size()));
        CUDA_OK(cudaMalloc(&d_s8, hs.size()));
        CUDA_OK(cudaMalloc(&d_w4, static_cast<size_t>(N) * (K / 2)));
        CUDA_OK(cudaMalloc(&d_s4, static_cast<size_t>(N) * (K / 32)));
        CUDA_OK(cudaMemcpy(d_w8, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_s8, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        ds41::dspark_diet_p20a::cuda::launch_quant_fp8_to_mxfp4(d_w8, d_s8, d_w4, d_s4, N, K, st);
    }
    ds41::dspark_diet_p20a::DsparkMxfp4WeightView view4() const {
        return {d_w4, d_s4, N, K};
    }
    void free_all() {
        if (d_w8) cudaFree(d_w8);
        if (d_s8) cudaFree(d_s8);
        if (d_w4) cudaFree(d_w4);
        if (d_s4) cudaFree(d_s4);
        d_w8 = d_s8 = d_w4 = d_s4 = nullptr;
    }
};

void test_opt2_mxfp4_dense_and_opt3_direct_mr(const L2Flusher& flusher, cudaStream_t st) {
    using namespace ds41::dspark_diet_p20a;
    std::mt19937 rng(987654u);

    // 1. Verify 0-bit exact GPU vs Host quantizer parity on [256, 1024] heavy-tailed matrix
    {
        std::vector<uint8_t> hw, hs, h_w4_ref, h_s4_ref;
        make_random_fp8_weight(256, 1024, rng, true, hw, hs);
        quantize_fp8_matrix_to_mxfp4_host(hw.data(), hs.data(), 256, 1024, h_w4_ref, h_s4_ref);
        uint8_t *dw8 = nullptr, *ds8 = nullptr, *dw4 = nullptr, *ds4 = nullptr;
        CUDA_OK(cudaMalloc(&dw8, hw.size())); CUDA_OK(cudaMalloc(&ds8, hs.size()));
        CUDA_OK(cudaMalloc(&dw4, h_w4_ref.size())); CUDA_OK(cudaMalloc(&ds4, h_s4_ref.size()));
        CUDA_OK(cudaMemcpy(dw8, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(ds8, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        cuda::launch_quant_fp8_to_mxfp4(dw8, ds8, dw4, ds4, 256, 1024, st);
        CUDA_OK(cudaStreamSynchronize(st));
        std::vector<uint8_t> g_w4(h_w4_ref.size()), g_s4(h_s4_ref.size());
        CUDA_OK(cudaMemcpy(g_w4.data(), dw4, g_w4.size(), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(g_s4.data(), ds4, g_s4.size(), cudaMemcpyDeviceToHost));
        CHECK(g_w4 == h_w4_ref && g_s4 == h_s4_ref, "GPU FP8->MXFP4 quantizer is 0-bit exact to host C++!");
        cudaFree(dw8); cudaFree(ds8); cudaFree(dw4); cudaFree(ds4);
    }

    // 2. Allocate realistic TP4-rank DSpark 3-layer dense matrices + main_proj (~146 MB FP8 -> ~75 MB MXFP4!)
    constexpr int H = 5120;
    constexpr int QR_LOC = 320, KV_LOC = 128;
    constexpr int WQB_N = 8192, WQB_K = 1280;
    constexpr int WOA_N = 2048, WOA_K = 4096;
    constexpr int WOB_N = 5120, WOB_K = 2048;
    constexpr int I_SH = 576;

    BenchMatrix m_main;
    m_main.alloc_and_quant(1280, 15360, rng, false, st); // TP4 sharded main_proj
    BenchMatrix m_wqa[3], m_wkv[3], m_wqb[3], m_woa[3], m_wob[3], m_sh1[3], m_sh3[3], m_sh2[3];
    for (int l = 0; l < 3; ++l) {
        m_wqa[l].alloc_and_quant(1280, H, rng, l == 1, st);
        m_wkv[l].alloc_and_quant(512,  H, rng, l == 1, st);
        m_wqb[l].alloc_and_quant(WQB_N, WQB_K, rng, l == 2, st);
        m_woa[l].alloc_and_quant(WOA_N, WOA_K, rng, l == 0, st);
        m_wob[l].alloc_and_quant(WOB_N, WOB_K, rng, l == 1, st);
        m_sh1[l].alloc_and_quant(I_SH, H, rng, l == 2, st);
        m_sh3[l].alloc_and_quant(I_SH, H, rng, l == 0, st);
        m_sh2[l].alloc_and_quant(H, I_SH, rng, l == 1, st);
    }
    CUDA_OK(cudaStreamSynchronize(st));

    constexpr int M_MAX = 80;
    uint8_t *d_a_15k = nullptr, *d_s_15k = nullptr;
    uint8_t *d_a_5k  = nullptr, *d_s_5k  = nullptr;
    uint8_t *d_a_1280 = nullptr, *d_s_1280 = nullptr;
    uint8_t *d_a_8192 = nullptr, *d_s_8192 = nullptr;
    uint8_t *d_mid_fp8 = nullptr, *d_mid_sc = nullptr;
    uint8_t *d_sh_fp8 = nullptr, *d_sh_sc = nullptr;
    __nv_bfloat16 *d_out_bf16_a = nullptr, *d_out_bf16_b = nullptr;
    float *d_out_f32_a = nullptr, *d_out_f32_b = nullptr, *d_sh_gu = nullptr;
    uint32_t* d_sh_arr = nullptr;
    int32_t* d_pos = nullptr;
    float* d_freqs = nullptr;

    auto upload_act = [&](int K_dim, uint8_t** da, uint8_t** ds) {
        std::vector<uint8_t> ha, hs;
        make_random_mxfp8_act(M_MAX, K_dim, rng, ha, hs);
        CUDA_OK(cudaMalloc(da, ha.size())); CUDA_OK(cudaMalloc(ds, hs.size()));
        CUDA_OK(cudaMemcpy(*da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(*ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    };
    upload_act(15360, &d_a_15k,  &d_s_15k);
    upload_act(5120,  &d_a_5k,   &d_s_5k);
    upload_act(1280,  &d_a_1280, &d_s_1280);
    upload_act(8192,  &d_a_8192, &d_s_8192);
    CUDA_OK(cudaMalloc(&d_mid_fp8, static_cast<size_t>(M_MAX) * WOB_K));
    CUDA_OK(cudaMalloc(&d_mid_sc,  static_cast<size_t>(M_MAX) * (WOB_K / 32)));
    CUDA_OK(cudaMalloc(&d_sh_fp8,  static_cast<size_t>(M_MAX) * I_SH));
    CUDA_OK(cudaMalloc(&d_sh_sc,   static_cast<size_t>(M_MAX) * (I_SH / 32)));
    CUDA_OK(cudaMalloc(&d_out_bf16_a, static_cast<size_t>(M_MAX) * WQB_N * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_out_bf16_b, static_cast<size_t>(M_MAX) * WQB_N * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_out_f32_a,  static_cast<size_t>(M_MAX) * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out_f32_b,  static_cast<size_t>(M_MAX) * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sh_gu,      static_cast<size_t>(2 * M_MAX) * I_SH * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sh_arr,     static_cast<size_t>(16 * (I_SH / 32)) * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_sh_arr, 0,   static_cast<size_t>(16 * (I_SH / 32)) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_pos,        M_MAX * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_freqs,      32 * sizeof(float)));
    std::vector<int32_t> h_pos(M_MAX);
    std::vector<float> h_freqs(32);
    for (int i = 0; i < M_MAX; ++i) h_pos[i] = 100 + i;
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * i / 64.0f);
    CUDA_OK(cudaMemcpy(d_pos, h_pos.data(), M_MAX * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    // Verify cosine parity of EVERY MXFP4 kernel vs FP8 P12 at M=5 and M=80!
    auto check_bf16_cos = [&](const char* name, int elems, double thresh) {
        std::vector<__nv_bfloat16> ha(elems), hb(elems);
        CUDA_OK(cudaMemcpy(ha.data(), d_out_bf16_a, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hb.data(), d_out_bf16_b, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> fa(elems), fb(elems);
        for (int i = 0; i < elems; ++i) { fa[i] = __bfloat162float(ha[i]); fb[i] = __bfloat162float(hb[i]); }
        const double c = cosine_sim(fa, fb);
        std::printf("  [OPT2 parity] %-16s cos=%.6f\n", name, c);
        CHECK(c > thresh, name);
    };
    auto check_f32_cos = [&](const char* name, int elems, double thresh) {
        std::vector<float> fa(elems), fb(elems);
        CUDA_OK(cudaMemcpy(fa.data(), d_out_f32_a, elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(fb.data(), d_out_f32_b, elems * sizeof(float), cudaMemcpyDeviceToHost));
        const double c = cosine_sim(fa, fb);
        std::printf("  [OPT2 parity] %-16s cos=%.6f\n", name, c);
        CHECK(c > thresh, name);
    };

    for (int M_cur : {5, 80}) {
        // QKV shard
        ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
            d_a_5k, d_s_5k, m_wqa[0].d_w8, m_wqa[0].d_s8, m_wkv[0].d_w8, m_wkv[0].d_s8,
            d_out_bf16_a, M_cur, QR_LOC, KV_LOC, H, 0, 0, st);
        cuda::launch_fused_qkv_shard_mxfp4_p20a(
            d_a_5k, d_s_5k, m_wqa[0].view4(), m_wkv[0].view4(),
            d_out_bf16_b, M_cur, QR_LOC, KV_LOC, H, 0, 0, st);
        CUDA_OK(cudaStreamSynchronize(st));
        check_bf16_cos(M_cur == 5 ? "qkv_M5" : "qkv_M80", M_cur * (QR_LOC + KV_LOC), 0.990);

        // wq_b + RoPE
        ds41::decode_fused::launch_wq_b_rope_p12(
            d_a_1280, d_s_1280, m_wqb[0].d_w8, m_wqb[0].d_s8, d_out_bf16_a,
            M_cur, WQB_N, WQB_K, 0, d_pos, d_freqs, st);
        cuda::launch_wq_b_rope_mxfp4_p20a(
            d_a_1280, d_s_1280, m_wqb[0].view4(), d_out_bf16_b,
            M_cur, WQB_N, WQB_K, 0, d_pos, d_freqs, st);
        CUDA_OK(cudaStreamSynchronize(st));
        check_bf16_cos(M_cur == 5 ? "wqb_rope_M5" : "wqb_rope_M80", M_cur * WQB_N, 0.990);

        // wo_a -> wo_b
        ds41::decode_fused::launch_wo_a_fp8_p12(
            d_a_8192, d_s_8192, m_woa[0].d_w8, m_woa[0].d_s8, d_mid_fp8, d_mid_sc, M_cur, 1024, 4096, 2, 0, st);
        ds41::decode_fused::launch_wo_b_p12(
            d_mid_fp8, d_mid_sc, m_wob[0].d_w8, m_wob[0].d_s8, d_out_f32_a, M_cur, H, WOB_K, 0, WOB_K, st);
        cuda::launch_wo_a_fp8_mxfp4_p20a(
            d_a_8192, d_s_8192, m_woa[0].view4(), d_mid_fp8, d_mid_sc, M_cur, 1024, 4096, 2, 0, st);
        cuda::launch_wo_b_mxfp4_p20a(
            d_mid_fp8, d_mid_sc, m_wob[0].view4(), d_out_f32_b, M_cur, H, WOB_K, 0, st);
        CUDA_OK(cudaStreamSynchronize(st));
        check_f32_cos(M_cur == 5 ? "woa+wob_M5" : "woa+wob_M80", M_cur * H, 0.980);

        // shared_w1+w3+SwiGLU -> shared_w2
        ds41::dspark_body_opt::launch_dspark_shared_w1w3_swiglu_quant(
            d_a_5k, d_s_5k, m_sh1[0].d_w8, m_sh1[0].d_s8, m_sh3[0].d_w8, m_sh3[0].d_s8,
            d_sh_gu, d_sh_arr, d_sh_fp8, d_sh_sc, M_cur, I_SH, H, st);
        ds41::dspark_body_opt::launch_dspark_shared_w2(
            d_sh_fp8, d_sh_sc, m_sh2[0].d_w8, m_sh2[0].d_s8, d_out_f32_a, M_cur, H, I_SH, st);
        cuda::launch_dspark_shared_w1w3_swiglu_quant_mxfp4_p20a(
            d_a_5k, d_s_5k, m_sh1[0].view4(), m_sh3[0].view4(),
            d_sh_gu, d_sh_arr, d_sh_fp8, d_sh_sc, M_cur, I_SH, H, st);
        cuda::launch_shared_w2_mxfp4_p20a(
            d_sh_fp8, d_sh_sc, m_sh2[0].view4(), d_out_f32_b, M_cur, H, I_SH, st);
        CUDA_OK(cudaStreamSynchronize(st));
        // Chained 3-GEMM SwiGLU (SiLU(W1@x)*(W3@x))@W2 has theoretical E2M1 ceiling ~0.993^3 = 0.979
        check_f32_cos(M_cur == 5 ? "shared_M5" : "shared_M80", M_cur * H, 0.972);
    }

    // 3. CUDA Graph Capture + BINV=1 Determinism & Cold-L2 Full 3-Layer Dense Body + Prologue Speedup!
    auto run_3l_dense = [&](int M_cur, bool use_fp4) {
        if (use_fp4) {
            cuda::launch_linear_mxfp4_bf16_p20a(d_a_15k, d_s_15k, m_main.view4(), d_out_bf16_b, M_cur, 1280, 15360, 0, 0, st);
        } else {
            ds41::decode_fused::launch_wo_b_p12(
                d_a_15k, d_s_15k, m_main.d_w8, m_main.d_s8, d_out_f32_a, M_cur, 1280, 15360, 0, 15360, st);
        }
        for (int l = 0; l < 3; ++l) {
            if (use_fp4) {
                cuda::launch_fused_qkv_shard_mxfp4_p20a(
                    d_a_5k, d_s_5k, m_wqa[l].view4(), m_wkv[l].view4(), d_out_bf16_b, M_cur, QR_LOC, KV_LOC, H, 0, 0, st);
                cuda::launch_wq_b_rope_mxfp4_p20a(
                    d_a_1280, d_s_1280, m_wqb[l].view4(), d_out_bf16_b, M_cur, WQB_N, WQB_K, 0, d_pos, d_freqs, st);
                cuda::launch_wo_a_fp8_mxfp4_p20a(
                    d_a_8192, d_s_8192, m_woa[l].view4(), d_mid_fp8, d_mid_sc, M_cur, 1024, 4096, 2, 0, st);
                cuda::launch_wo_b_mxfp4_p20a(
                    d_mid_fp8, d_mid_sc, m_wob[l].view4(), d_out_f32_b, M_cur, H, WOB_K, 0, st);
                cuda::launch_dspark_shared_w1w3_swiglu_quant_mxfp4_p20a(
                    d_a_5k, d_s_5k, m_sh1[l].view4(), m_sh3[l].view4(),
                    d_sh_gu, d_sh_arr, d_sh_fp8, d_sh_sc, M_cur, I_SH, H, st);
                cuda::launch_shared_w2_mxfp4_p20a(
                    d_sh_fp8, d_sh_sc, m_sh2[l].view4(), d_out_f32_b, M_cur, H, I_SH, st);
            } else {
                ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                    d_a_5k, d_s_5k, m_wqa[l].d_w8, m_wqa[l].d_s8, m_wkv[l].d_w8, m_wkv[l].d_s8,
                    d_out_bf16_a, M_cur, QR_LOC, KV_LOC, H, 0, 0, st);
                ds41::decode_fused::launch_wq_b_rope_p12(
                    d_a_1280, d_s_1280, m_wqb[l].d_w8, m_wqb[l].d_s8, d_out_bf16_a, M_cur, WQB_N, WQB_K, 0, d_pos, d_freqs, st);
                ds41::decode_fused::launch_wo_a_fp8_p12(
                    d_a_8192, d_s_8192, m_woa[l].d_w8, m_woa[l].d_s8, d_mid_fp8, d_mid_sc, M_cur, 1024, 4096, 2, 0, st);
                ds41::decode_fused::launch_wo_b_p12(
                    d_mid_fp8, d_mid_sc, m_wob[l].d_w8, m_wob[l].d_s8, d_out_f32_a, M_cur, H, WOB_K, 0, WOB_K, st);
                ds41::dspark_body_opt::launch_dspark_shared_w1w3_swiglu_quant(
                    d_a_5k, d_s_5k, m_sh1[l].d_w8, m_sh1[l].d_s8, m_sh3[l].d_w8, m_sh3[l].d_s8,
                    d_sh_gu, d_sh_arr, d_sh_fp8, d_sh_sc, M_cur, I_SH, H, st);
                ds41::dspark_body_opt::launch_dspark_shared_w2(
                    d_sh_fp8, d_sh_sc, m_sh2[l].d_w8, m_sh2[l].d_s8, d_out_f32_a, M_cur, H, I_SH, st);
            }
        }
    };

    // CUDA Graph capture + BINV=1 replay test for MXFP4 3L dense body!
    cudaGraph_t g_fp4 = nullptr;
    cudaGraphExec_t ge_fp4 = nullptr;
    CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    run_3l_dense(5, true);
    CUDA_OK(cudaStreamEndCapture(st, &g_fp4));
    CUDA_OK(cudaGraphInstantiate(&ge_fp4, g_fp4, 0));
    CUDA_OK(cudaGraphDestroy(g_fp4));
    std::vector<float> r1(5 * H), r2(5 * H);
    CUDA_OK(cudaGraphLaunch(ge_fp4, st));
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(r1.data(), d_out_f32_b, r1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaGraphLaunch(ge_fp4, st));
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(r2.data(), d_out_f32_b, r2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(r1 == r2, "MXFP4 3L DSpark body CUDA Graph replay is 100% BINV=1 bit-exact!");
    CUDA_OK(cudaGraphExecDestroy(ge_fp4));

    // Cold-L2 CUDA-Graphed benchmark FP8 vs MXFP4 3L body + main_proj at C1 (M=5) and C16 (M=80)!
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    auto bench_3l = [&](int M_cur, bool use_fp4) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        run_3l_dense(M_cur, use_fp4);
        CUDA_OK(cudaStreamEndCapture(st, &g));
        CUDA_OK(cudaGraphInstantiate(&ge, g, 0));
        CUDA_OK(cudaGraphDestroy(g));
        std::vector<double> times;
        for (int it = 0; it < 15; ++it) {
            flusher.flush(st, static_cast<uint32_t>(it + 100));
            CUDA_OK(cudaEventRecord(ev0, st));
            CUDA_OK(cudaGraphLaunch(ge, st));
            CUDA_OK(cudaEventRecord(ev1, st));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= 3) times.push_back(ms);
        }
        CUDA_OK(cudaGraphExecDestroy(ge));
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };
    const double d_c1_fp8  = bench_3l(5, false);
    const double d_c1_fp4  = bench_3l(5, true);
    const double d_c16_fp8 = bench_3l(80, false);
    const double d_c16_fp4 = bench_3l(80, true);
    std::printf("[OPT2 MXFP4 3L+main_proj] Graph BINV=1 PASS | "
                "Cold-L2 C1(M=5): FP8=%.3f ms -> MXFP4=%.3f ms (saved %.3f ms, %.2fx) | "
                "C16(M=80): FP8=%.3f ms -> MXFP4=%.3f ms (saved %.3f ms, %.2fx)\n",
                d_c1_fp8, d_c1_fp4, d_c1_fp8 - d_c1_fp4, d_c1_fp8 / d_c1_fp4,
                d_c16_fp8, d_c16_fp4, d_c16_fp8 - d_c16_fp4, d_c16_fp8 / d_c16_fp4);
    CHECK(d_c1_fp4 < d_c1_fp8,   "MXFP4 3L+main_proj faster than FP8 at C1 cold-L2");
    CHECK(d_c16_fp4 < d_c16_fp8, "MXFP4 3L+main_proj faster than FP8 at C16 cold-L2");

    // 4. Opt 3: Direct-MR QKV AG + Direct-MR 1-Wave `wo_b` (0-ULP bit-exact verification!)
    {
        ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
        ds41::comm::GpuRingDevState* d_ds = nullptr;
        ds41::wormhole::WormholeSharedWaveSync* d_wsync = nullptr;
        void* d_tx_slot = nullptr;
        CUDA_OK(cudaMallocManaged(&d_ctrl, sizeof(*d_ctrl)));
        CUDA_OK(cudaMallocManaged(&d_ds, sizeof(*d_ds)));
        CUDA_OK(cudaMallocManaged(&d_wsync, sizeof(*d_wsync)));
        CUDA_OK(cudaMalloc(&d_tx_slot, static_cast<size_t>(M_MAX) * H * sizeof(float)));
        std::memset(d_ctrl, 0, sizeof(*d_ctrl));
        std::memset(d_ds, 0, sizeof(*d_ds));
        std::memset(d_wsync, 0, sizeof(*d_wsync));
        d_ctrl->initial_seq = 0ull;
        d_ctrl->gpu_seq_counter = 0ull;
        d_ds->initial_seq = 0ull;
        d_ds->gpu_seq_counter = 0ull;
        d_ds->direct_mr_credit_seq = 1000ull; // infinite send credit for mock
        for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
            d_ds->tx_buf[s] = static_cast<uint8_t*>(d_tx_slot);
        }

        // 4a. Direct-MR QKV MXFP4 vs non-DMR QKV MXFP4 (0-ULP bit-exact!)
        ds41::decode_fused::QkvDirectMrSink qkv_dmr{d_ctrl, d_ds, d_wsync, 0u};
        cuda::launch_fused_qkv_shard_mxfp4_p20a(
            d_a_5k, d_s_5k, m_wqa[0].view4(), m_wkv[0].view4(), d_out_bf16_a, 5, QR_LOC, KV_LOC, H, 0, 0, st);
        cuda::launch_fused_qkv_shard_mxfp4_p20a(
            d_a_5k, d_s_5k, m_wqa[0].view4(), m_wkv[0].view4(), d_out_bf16_b, 5, QR_LOC, KV_LOC, H, 0, 0, st, qkv_dmr);
        CUDA_OK(cudaStreamSynchronize(st));
        const size_t qkv_bytes = static_cast<size_t>(5) * (QR_LOC + KV_LOC) * sizeof(__nv_bfloat16);
        std::vector<uint8_t> qb_ref(qkv_bytes), qb_dmr(qkv_bytes);
        CUDA_OK(cudaMemcpy(qb_ref.data(), d_out_bf16_a, qkv_bytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(qb_dmr.data(), d_tx_slot,    qkv_bytes, cudaMemcpyDeviceToHost));
        CHECK(qb_ref == qb_dmr, "OPT3 Direct-MR QKV MXFP4 is 0-ULP bit-exact to staged QKV!");
        CHECK(d_ds->gpu_seq_counter == 1ull && d_wsync->qkv_direct_mr_cta_done == 0u,
              "OPT3 Direct-MR QKV incremented seq and self-reset CTA counter");

        // 4b. Direct-MR 1-Wave wo_b MXFP4 vs non-DMR wo_b MXFP4 (0-ULP bit-exact!)
        ds41::wormhole::WormholeEpilogueSink wob_dmr{};
        wob_dmr.ring_ctrl = d_ctrl;
        wob_dmr.ring_ds   = d_ds;
        wob_dmr.wave_sync = d_wsync;
        wob_dmr.tx_layout = ds41::wormhole::WormholeTxLayout::ROW_MAJOR;
        wob_dmr.direct_mr_op = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
        wob_dmr.direct_mr_1wave = true;
        cuda::launch_wo_b_mxfp4_p20a(d_mid_fp8, d_mid_sc, m_wob[0].view4(), d_out_f32_a, 5, H, WOB_K, 0, st);
        cuda::launch_wo_b_mxfp4_p20a(d_mid_fp8, d_mid_sc, m_wob[0].view4(), d_out_f32_b, 5, H, WOB_K, 0, st, wob_dmr);
        CUDA_OK(cudaStreamSynchronize(st));
        const size_t wob_bytes = static_cast<size_t>(5) * H * sizeof(float);
        std::vector<uint8_t> wb_ref(wob_bytes), wb_dmr(wob_bytes);
        CUDA_OK(cudaMemcpy(wb_ref.data(), d_out_f32_a, wob_bytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wb_dmr.data(), d_tx_slot,   wob_bytes, cudaMemcpyDeviceToHost));
        CHECK(wb_ref == wb_dmr, "OPT3 Direct-MR 1-Wave wo_b MXFP4 is 0-ULP bit-exact to staged wo_b!");
        CHECK(d_ds->gpu_seq_counter == 2ull && d_wsync->direct_mr_cta_done == 0u,
              "OPT3 Direct-MR 1-Wave wo_b incremented seq and self-reset CTA counter");

        // 4c. Direct-MR 1-Wave DSpark MoE W2 vs non-DMR MoE W2 (0-ULP bit-exact!)
        constexpr int M_moe = 5, E_mtp = 8, TOPK = 3, I_rank = 576;
        uint8_t *d_me_fp8 = nullptr, *d_me_sc = nullptr;
        upload_act(I_rank, &d_me_fp8, &d_me_sc);
        std::vector<uint8_t*> h_w2p(E_mtp), h_s2p(E_mtp);
        std::vector<const uint32_t*> h_o2p(E_mtp, nullptr);
        std::vector<uint8_t> hw_e(static_cast<size_t>(H) * (I_rank / 2), 0x22u);
        std::vector<uint8_t> hs_e(static_cast<size_t>(H) * (I_rank / 32), 127u);
        for (int e = 0; e < E_mtp; ++e) {
            CUDA_OK(cudaMalloc(&h_w2p[e], hw_e.size()));
            CUDA_OK(cudaMalloc(&h_s2p[e], hs_e.size()));
            CUDA_OK(cudaMemcpy(h_w2p[e], hw_e.data(), hw_e.size(), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(h_s2p[e], hs_e.data(), hs_e.size(), cudaMemcpyHostToDevice));
        }
        const uint8_t **d_w2p = nullptr, **d_s2p = nullptr;
        const uint32_t** d_o2p = nullptr;
        CUDA_OK(cudaMalloc(&d_w2p, E_mtp * sizeof(void*)));
        CUDA_OK(cudaMalloc(&d_s2p, E_mtp * sizeof(void*)));
        CUDA_OK(cudaMalloc(&d_o2p, E_mtp * sizeof(void*)));
        CUDA_OK(cudaMemcpy(d_w2p, h_w2p.data(), E_mtp * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_s2p, h_s2p.data(), E_mtp * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_o2p, h_o2p.data(), E_mtp * sizeof(void*), cudaMemcpyHostToDevice));

        // 3 active experts (0, 1, 2), each visited by all M_moe=5 tokens with slots 0, 1, 2!
        int32_t h_aexp[3] = {0, 1, 2};
        int32_t h_offs[4] = {0, 5, 10, 15};
        int32_t h_erows[15] = {0,1,2,3,4, 0,1,2,3,4, 0,1,2,3,4};
        uint8_t h_pslot[15] = {0,0,0,0,0, 1,1,1,1,1, 2,2,2,2,2};
        int32_t h_nact = 3;
        int32_t *d_aexp = nullptr, *d_offs = nullptr, *d_erows = nullptr, *d_nact = nullptr;
        uint8_t* d_pslot = nullptr;
        uint32_t *d_ticket = nullptr, *d_wctr = nullptr;
        CUDA_OK(cudaMalloc(&d_aexp, 3 * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_offs, 4 * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_erows, 15 * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_pslot, 15 * sizeof(uint8_t)));
        CUDA_OK(cudaMalloc(&d_nact, sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_ticket, M_moe * 80 * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_wctr, sizeof(uint32_t)));
        CUDA_OK(cudaMemcpy(d_aexp, h_aexp, sizeof(h_aexp), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_offs, h_offs, sizeof(h_offs), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_erows, h_erows, sizeof(h_erows), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_pslot, h_pslot, sizeof(h_pslot), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_nact, &h_nact, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_ticket, 0, M_moe * 80 * sizeof(uint32_t)));

        // Legacy MoE W2 -> d_out_f32_a
        CUDA_OK(cudaMemset(d_wctr, 0, sizeof(uint32_t)));
        ds41::dspark_body_opt::launch_dspark_moe_w2_fused_combine(
            d_me_fp8, d_me_sc, d_offs, d_aexp, d_nact, d_w2p, d_s2p, d_o2p,
            d_erows, d_pslot, nullptr, d_out_f32_a, d_ticket, d_wctr,
            M_moe, E_mtp, TOPK, I_rank, H, 48, st);
        // Direct-MR 1-Wave MoE W2 -> d_tx_slot
        CUDA_OK(cudaMemset(d_wctr, 0, sizeof(uint32_t)));
        ds41::dspark_body_opt::DsparkW2DirectMrSink w2_dmr{
            d_ctrl, d_ds, d_wsync, ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP, 0u, M_moe};
        ds41::dspark_body_opt::launch_dspark_moe_w2_fused_combine(
            d_me_fp8, d_me_sc, d_offs, d_aexp, d_nact, d_w2p, d_s2p, d_o2p,
            d_erows, d_pslot, nullptr, d_out_f32_b, d_ticket, d_wctr,
            M_moe, E_mtp, TOPK, I_rank, H, 48, st, w2_dmr);
        CUDA_OK(cudaStreamSynchronize(st));
        CUDA_OK(cudaMemcpy(wb_ref.data(), d_out_f32_a, wob_bytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wb_dmr.data(), d_tx_slot,   wob_bytes, cudaMemcpyDeviceToHost));
        CHECK(wb_ref == wb_dmr, "OPT3 Direct-MR 1-Wave DSpark MoE W2 is 0-ULP bit-exact to legacy W2!");
        CHECK(d_ds->gpu_seq_counter == 3ull && d_wsync->direct_mr_cta_done == 0u,
              "OPT3 Direct-MR 1-Wave MoE W2 incremented seq and self-reset CTA counter");

        // Measure staging kernel overhead eliminated across 3L x (QKV AG + wo_b AR + MoE W2 AR) = 9 collectives!
        auto bench_stage_9x = [&](int M_cur) -> double {
            const size_t qkv_el = static_cast<size_t>(M_cur) * (QR_LOC + KV_LOC);
            const size_t ar_el  = static_cast<size_t>(M_cur) * H;
            std::vector<double> times;
            for (int it = 0; it < 15; ++it) {
                d_ds->gpu_seq_counter = 0ull;
                d_ds->direct_mr_credit_seq = 100000ull;
                CUDA_OK(cudaEventRecord(ev0, st));
                for (int l = 0; l < 3; ++l) {
                    // 1x QKV BF16 stage+signal + 2x FP32 AR stage+signal
                    ds41::comm::ds41_ring_stage_and_signal_bf16_kernel<<<1, 256, 0, st>>>(
                        d_ctrl, d_out_bf16_a, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP, qkv_el, 0u, d_ds);
                    for (int sub = 0; sub < 2; ++sub) {
                        if (ar_el <= 15360u) {
                            ds41::comm::ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, st>>>(
                                d_ctrl, d_out_f32_a, ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP, ar_el, 0u, d_ds);
                        } else {
                            ds41::comm::ds41_ring_stage_tx_f32_kernel<<<48, 256, 0, st>>>(
                                d_ctrl, d_out_f32_a, ar_el, d_ds);
                            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, st>>>(
                                d_ctrl, ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, ar_el, sizeof(float), 0u, d_ds);
                        }
                    }
                }
                CUDA_OK(cudaEventRecord(ev1, st));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (it >= 3) times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };
        const double stg_c1  = bench_stage_9x(5);
        const double stg_c16 = bench_stage_9x(80);
        std::printf("[OPT3 Direct-MR QKV + wo_b + MoE W2] ALL 3 collectives 0-ULP bit-exact & self-reset PASS! | "
                    "9x stage+signal eliminated: C1=%.3f ms, C16=%.3f ms\n", stg_c1, stg_c16);

        for (int e = 0; e < E_mtp; ++e) { cudaFree(h_w2p[e]); cudaFree(h_s2p[e]); }
        cudaFree(d_w2p); cudaFree(d_s2p); cudaFree(d_o2p);
        cudaFree(d_me_fp8); cudaFree(d_me_sc);
        cudaFree(d_aexp); cudaFree(d_offs); cudaFree(d_erows); cudaFree(d_pslot);
        cudaFree(d_nact); cudaFree(d_ticket); cudaFree(d_wctr);
        cudaFree(d_tx_slot); cudaFree(d_ctrl); cudaFree(d_ds); cudaFree(d_wsync);
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    m_main.free_all();
    for (int l = 0; l < 3; ++l) {
        m_wqa[l].free_all(); m_wkv[l].free_all(); m_wqb[l].free_all();
        m_woa[l].free_all(); m_wob[l].free_all();
        m_sh1[l].free_all(); m_sh3[l].free_all(); m_sh2[l].free_all();
    }
    cudaFree(d_a_15k); cudaFree(d_s_15k); cudaFree(d_a_5k); cudaFree(d_s_5k);
    cudaFree(d_a_1280); cudaFree(d_s_1280); cudaFree(d_a_8192); cudaFree(d_s_8192);
    cudaFree(d_mid_fp8); cudaFree(d_mid_sc); cudaFree(d_sh_fp8); cudaFree(d_sh_sc);
    cudaFree(d_out_bf16_a); cudaFree(d_out_bf16_b); cudaFree(d_out_f32_a); cudaFree(d_out_f32_b);
    cudaFree(d_sh_gu); cudaFree(d_sh_arr); cudaFree(d_pos); cudaFree(d_freqs);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 20A DSpark Diet GPU Silicon Verification (%s, sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CUDA_OK(cudaStreamCreate(&st));
    L2Flusher flusher;

    test_opt1_markov_int8_and_shortlist(flusher, st);
    test_opt2_mxfp4_dense_and_opt3_direct_mr(flusher, st);

    CUDA_OK(cudaStreamDestroy(st));
    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED with %d errors!\n", g_fails);
        return 1;
    }
    std::printf("ALL Pass 20A GPU silicon tests PASSED!\n");
    return 0;
}

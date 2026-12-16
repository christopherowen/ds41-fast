// ============================================================================
// tests/bench_gb10_v06_c1_megakernel.cu — Live GB10 (sm_121a) Bit-Exact Parity
//                                         & 40-Layer Benchmark for Fable #D #6
//                                         C1 Per-Layer Fused Megakernel
//
// Verifies EXACT 0-BIT-DIFF parity between:
//   - Unfused 5-kernel sequence:
//       1. ds41_mhc_sinkhorn20_kernel
//       2. ds41_rmsnorm_bf16_kernel
//       3. ds41_act_quant_mxfp8_kernel
//       4. ds41_canonical_router_topk6_kernel
//       5. ds41_device_pack_routed_pairs_kernel (_devm_kernel)
//   - Fused 2-kernel C1 Megakernel:
//       Stage A: ds41_c1_fused_mhc_rmsnorm_mxfp8_kernel (0 DRAM RT xnorm->MXFP8)
//       Stage B: ds41_c1_fused_router_csr_kernel        (0 DRAM RT router->CSR)
//
// Benchmarks 40-layer latency (both Eager & CUDA-Graphed) at M=1 and M=6!
// ============================================================================

#include "ds41_config.h"
#include "kernels/ds41_mhc_norm.cu"
#include "kernels/ds41_dense_fp8.cu"
#include "kernels/ds41_mxfp4_blackwell_mma.cu"
#include "kernels/ds41_layer_full.cu"
#include "kernels/ds41_c1_megakernel.cu"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x)                                                                          \
    do {                                                                                       \
        cudaError_t err__ = (x);                                                               \
        if (err__ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,                 \
                         cudaGetErrorString(err__));                                           \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace {

uint64_t splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float lo, float hi) {
    double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + u * (hi - lo));
}

template <typename T>
size_t count_bit_diffs(const std::vector<T>& a, const std::vector<T>& b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++diffs;
    }
    return diffs;
}

struct ParitySummary {
    size_t ds16_diffs = 0;
    size_t xnorm_diffs = 0;
    size_t xfp8_diffs = 0;
    size_t xscale_diffs = 0;
    size_t eids_diffs = 0;
    size_t rw_diffs = 0;
    size_t active_exp_diffs = 0;
    size_t expert_offs_diffs = 0;
    size_t expert_rows_diffs = 0;
    size_t pair_weights_diffs = 0;
    size_t token_to_pairs_diffs = 0;

    size_t total() const {
        return ds16_diffs + xnorm_diffs + xfp8_diffs + xscale_diffs +
               eids_diffs + rw_diffs + active_exp_diffs + expert_offs_diffs +
               expert_rows_diffs + pair_weights_diffs + token_to_pairs_diffs;
    }
};

ParitySummary run_parity_case(
    int M_bucket,
    int M_act,
    bool use_devm,
    int max_active_slots,
    int weight_slab_experts,
    bool force_ties,
    uint64_t seed
) {
    const int H = ds41::kHiddenSize;
    const int E = ds41::kNumRoutedExperts;
    const int K = ds41::kTopK;
    const int k_blocks = H / 32;

    std::vector<float> h_logits16(static_cast<size_t>(M_bucket) * 16);
    std::vector<float> h_x(static_cast<size_t>(M_bucket) * H);
    std::vector<__nv_bfloat16> h_nw(H);
    std::vector<float> h_raw(static_cast<size_t>(M_bucket) * E);
    std::vector<float> h_bias(E);

    for (auto& v : h_logits16) v = rand_f32(seed, -3.5f, 3.5f);
    for (int m = 0; m < M_bucket; ++m) {
        // Mix normal scale, tiny scale (to test amax clamp 1e-4), and large scale
        float scale = (m % 3 == 0) ? 2.5f : ((m % 3 == 1) ? 1e-5f : 12.0f);
        for (int i = 0; i < H; ++i) {
            h_x[static_cast<size_t>(m) * H + i] = rand_f32(seed, -scale, scale);
        }
    }
    for (int i = 0; i < H; ++i) {
        h_nw[i] = __float2bfloat16(rand_f32(seed, 0.25f, 1.75f));
    }
    for (int e = 0; e < E; ++e) {
        h_bias[e] = force_ties ? 0.0f : rand_f32(seed, -0.2f, 0.2f);
    }
    for (int m = 0; m < M_bucket; ++m) {
        for (int e = 0; e < E; ++e) {
            if (force_ties) {
                // Deliberately create multi-way exact score ties + shared experts across rows!
                int bucket = static_cast<int>(splitmix64(seed) % 8);
                h_raw[static_cast<size_t>(m) * E + e] = 0.25f * static_cast<float>(bucket);
            } else {
                h_raw[static_cast<size_t>(m) * E + e] = rand_f32(seed, 0.01f, 3.0f);
            }
        }
        if (force_ties) {
            // Force exact 10-way tie at top score on specific non-contiguous expert IDs
            int tie_ids[10] = {377, 12, 199, 5, 383, 64, 128, 31, 0, 255};
            for (int t = 0; t < 10; ++t) {
                h_raw[static_cast<size_t>(m) * E + tie_ids[t]] = 5.0f;
            }
        }
    }

    // Device buffers
    float *d_logits16 = nullptr, *d_x = nullptr, *d_raw = nullptr, *d_bias = nullptr;
    __nv_bfloat16* d_nw = nullptr;
    int32_t* d_active_m = nullptr;

    // Reference outputs
    float *d_ds16_ref = nullptr, *d_xn_ref = nullptr, *d_rw_ref = nullptr, *d_pw_ref = nullptr;
    uint8_t *d_xf8_ref = nullptr, *d_xsc_ref = nullptr;
    int32_t *d_eids_ref = nullptr, *d_ae_ref = nullptr, *d_offs_ref = nullptr;
    int32_t *d_rows_ref = nullptr, *d_t2p_ref = nullptr;

    // Fused outputs
    float *d_ds16_fus = nullptr, *d_xn_fus = nullptr, *d_rw_fus = nullptr, *d_pw_fus = nullptr;
    uint8_t *d_xf8_fus = nullptr, *d_xsc_fus = nullptr;
    int32_t *d_eids_fus = nullptr, *d_ae_fus = nullptr, *d_offs_fus = nullptr;
    int32_t *d_rows_fus = nullptr, *d_t2p_fus = nullptr;

    auto dalloc = [](auto** p, size_t n) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)));
        CUDA_CHECK(cudaMemset(*p, 0x5A, n * sizeof(**p)));
    };

    dalloc(&d_logits16, static_cast<size_t>(M_bucket) * 16);
    dalloc(&d_x, static_cast<size_t>(M_bucket) * H);
    dalloc(&d_nw, H);
    dalloc(&d_raw, static_cast<size_t>(M_bucket) * E);
    dalloc(&d_bias, E);
    dalloc(&d_active_m, 1);

    const size_t n_pairs_b = static_cast<size_t>(M_bucket) * K;
    dalloc(&d_ds16_ref, static_cast<size_t>(M_bucket) * 16);
    dalloc(&d_xn_ref, static_cast<size_t>(M_bucket) * H);
    dalloc(&d_xf8_ref, static_cast<size_t>(M_bucket) * H);
    dalloc(&d_xsc_ref, static_cast<size_t>(M_bucket) * k_blocks);
    dalloc(&d_eids_ref, n_pairs_b);
    dalloc(&d_rw_ref, n_pairs_b);
    dalloc(&d_ae_ref, static_cast<size_t>(max_active_slots));
    dalloc(&d_offs_ref, static_cast<size_t>(max_active_slots) + 1);
    dalloc(&d_rows_ref, n_pairs_b);
    dalloc(&d_pw_ref, n_pairs_b);
    dalloc(&d_t2p_ref, n_pairs_b);

    dalloc(&d_ds16_fus, static_cast<size_t>(M_bucket) * 16);
    dalloc(&d_xn_fus, static_cast<size_t>(M_bucket) * H);
    dalloc(&d_xf8_fus, static_cast<size_t>(M_bucket) * H);
    dalloc(&d_xsc_fus, static_cast<size_t>(M_bucket) * k_blocks);
    dalloc(&d_eids_fus, n_pairs_b);
    dalloc(&d_rw_fus, n_pairs_b);
    dalloc(&d_ae_fus, static_cast<size_t>(max_active_slots));
    dalloc(&d_offs_fus, static_cast<size_t>(max_active_slots) + 1);
    dalloc(&d_rows_fus, n_pairs_b);
    dalloc(&d_pw_fus, n_pairs_b);
    dalloc(&d_t2p_fus, n_pairs_b);

    CUDA_CHECK(cudaMemcpy(d_logits16, h_logits16.data(), h_logits16.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    int32_t h_active_m = static_cast<int32_t>(M_act);
    CUDA_CHECK(cudaMemcpy(d_active_m, &h_active_m, sizeof(int32_t), cudaMemcpyHostToDevice));

    // ---- Run Unfused 5-kernel reference ----
    ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<M_bucket, 16>>>(d_logits16, d_ds16_ref, M_bucket);
    ds41::cuda::ds41_rmsnorm_bf16_kernel<<<M_bucket, 256>>>(d_x, d_nw, d_xn_ref, H, ds41::kRmsNormEps);
    const int q_blocks = (M_bucket * k_blocks + 3) / 4;
    ds41::cuda::ds41_act_quant_mxfp8_kernel<<<q_blocks, 128>>>(d_xn_ref, d_xf8_ref, d_xsc_ref, M_bucket, H);
    ds41::cuda::ds41_canonical_router_topk6_kernel<<<M_act, 1>>>(d_raw, d_bias, d_eids_ref, d_rw_ref, M_act);
    if (use_devm) {
        ds41::cuda::ds41_device_pack_routed_pairs_devm_kernel<<<1, 1>>>(
            d_eids_ref, d_rw_ref, M_bucket, d_active_m, K, max_active_slots, weight_slab_experts,
            d_ae_ref, d_offs_ref, d_rows_ref, d_pw_ref, d_t2p_ref);
    } else {
        ds41::cuda::ds41_device_pack_routed_pairs_kernel<<<1, 1>>>(
            d_eids_ref, d_rw_ref, M_bucket, K, max_active_slots, weight_slab_experts,
            d_ae_ref, d_offs_ref, d_rows_ref, d_pw_ref, d_t2p_ref);
    }

    // ---- Run Fused 2-kernel C1 Megakernel ----
    ds41::cuda::launch_c1_stage_a(
        d_logits16, d_ds16_fus, d_x, d_nw, d_xn_fus, d_xf8_fus, d_xsc_fus,
        M_bucket, H, ds41::kRmsNormEps);
    ds41::cuda::launch_c1_stage_b(
        d_raw, d_bias, M_bucket, use_devm ? d_active_m : nullptr,
        max_active_slots, weight_slab_experts,
        d_eids_fus, d_rw_fus,
        d_ae_fus, d_offs_fus, d_rows_fus, d_pw_fus, d_t2p_fus);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy back & compare bit-for-bit!
    auto d2h = [](const auto* dp, size_t n) {
        using T = std::remove_const_t<std::remove_pointer_t<decltype(dp)>>;
        std::vector<T> v(n);
        CUDA_CHECK(cudaMemcpy(v.data(), dp, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    };

    ParitySummary sum;
    sum.ds16_diffs   = count_bit_diffs(d2h(d_ds16_ref, static_cast<size_t>(M_bucket) * 16),
                                       d2h(d_ds16_fus, static_cast<size_t>(M_bucket) * 16),
                                       static_cast<size_t>(M_bucket) * 16);
    sum.xnorm_diffs  = count_bit_diffs(d2h(d_xn_ref, static_cast<size_t>(M_bucket) * H),
                                       d2h(d_xn_fus, static_cast<size_t>(M_bucket) * H),
                                       static_cast<size_t>(M_bucket) * H);
    sum.xfp8_diffs   = count_bit_diffs(d2h(d_xf8_ref, static_cast<size_t>(M_bucket) * H),
                                       d2h(d_xf8_fus, static_cast<size_t>(M_bucket) * H),
                                       static_cast<size_t>(M_bucket) * H);
    sum.xscale_diffs = count_bit_diffs(d2h(d_xsc_ref, static_cast<size_t>(M_bucket) * k_blocks),
                                       d2h(d_xsc_fus, static_cast<size_t>(M_bucket) * k_blocks),
                                       static_cast<size_t>(M_bucket) * k_blocks);
    sum.eids_diffs   = count_bit_diffs(d2h(d_eids_ref, static_cast<size_t>(M_act) * K),
                                       d2h(d_eids_fus, static_cast<size_t>(M_act) * K),
                                       static_cast<size_t>(M_act) * K);
    sum.rw_diffs     = count_bit_diffs(d2h(d_rw_ref, static_cast<size_t>(M_act) * K),
                                       d2h(d_rw_fus, static_cast<size_t>(M_act) * K),
                                       static_cast<size_t>(M_act) * K);

    auto h_ae_ref   = d2h(d_ae_ref, static_cast<size_t>(max_active_slots));
    auto h_ae_fus   = d2h(d_ae_fus, static_cast<size_t>(max_active_slots));
    auto h_offs_ref = d2h(d_offs_ref, static_cast<size_t>(max_active_slots) + 1);
    auto h_offs_fus = d2h(d_offs_fus, static_cast<size_t>(max_active_slots) + 1);
    const size_t active_pairs = static_cast<size_t>(h_offs_ref[max_active_slots]);

    sum.active_exp_diffs    = count_bit_diffs(h_ae_ref, h_ae_fus, static_cast<size_t>(max_active_slots));
    sum.expert_offs_diffs   = count_bit_diffs(h_offs_ref, h_offs_fus, static_cast<size_t>(max_active_slots) + 1);
    sum.expert_rows_diffs   = count_bit_diffs(d2h(d_rows_ref, n_pairs_b), d2h(d_rows_fus, n_pairs_b), active_pairs);
    sum.pair_weights_diffs  = count_bit_diffs(d2h(d_pw_ref, n_pairs_b), d2h(d_pw_fus, n_pairs_b), active_pairs);
    sum.token_to_pairs_diffs = count_bit_diffs(d2h(d_t2p_ref, n_pairs_b), d2h(d_t2p_fus, n_pairs_b), n_pairs_b);

    // Also verify zero-DRAM-RT mode (out_xnorm == nullptr, out_ids == nullptr, out_weights == nullptr)
    CUDA_CHECK(cudaMemset(d_xf8_fus, 0xA5, static_cast<size_t>(M_bucket) * H));
    CUDA_CHECK(cudaMemset(d_xsc_fus, 0xA5, static_cast<size_t>(M_bucket) * k_blocks));
    CUDA_CHECK(cudaMemset(d_t2p_fus, 0xA5, n_pairs_b * sizeof(int32_t)));
    ds41::cuda::launch_c1_stage_a(
        d_logits16, d_ds16_fus, d_x, d_nw, nullptr, d_xf8_fus, d_xsc_fus,
        M_bucket, H, ds41::kRmsNormEps);
    ds41::cuda::launch_c1_stage_b(
        d_raw, d_bias, M_bucket, use_devm ? d_active_m : nullptr,
        max_active_slots, weight_slab_experts,
        nullptr, nullptr,
        d_ae_fus, d_offs_fus, d_rows_fus, d_pw_fus, d_t2p_fus);
    CUDA_CHECK(cudaDeviceSynchronize());

    sum.xfp8_diffs          += count_bit_diffs(d2h(d_xf8_ref, static_cast<size_t>(M_bucket) * H),
                                               d2h(d_xf8_fus, static_cast<size_t>(M_bucket) * H),
                                               static_cast<size_t>(M_bucket) * H);
    sum.xscale_diffs        += count_bit_diffs(d2h(d_xsc_ref, static_cast<size_t>(M_bucket) * k_blocks),
                                               d2h(d_xsc_fus, static_cast<size_t>(M_bucket) * k_blocks),
                                               static_cast<size_t>(M_bucket) * k_blocks);
    sum.token_to_pairs_diffs += count_bit_diffs(d2h(d_t2p_ref, n_pairs_b),
                                                d2h(d_t2p_fus, n_pairs_b), n_pairs_b);

    cudaFree(d_logits16); cudaFree(d_x); cudaFree(d_nw); cudaFree(d_raw); cudaFree(d_bias); cudaFree(d_active_m);
    cudaFree(d_ds16_ref); cudaFree(d_xn_ref); cudaFree(d_xf8_ref); cudaFree(d_xsc_ref);
    cudaFree(d_eids_ref); cudaFree(d_rw_ref); cudaFree(d_ae_ref); cudaFree(d_offs_ref);
    cudaFree(d_rows_ref); cudaFree(d_pw_ref); cudaFree(d_t2p_ref);
    cudaFree(d_ds16_fus); cudaFree(d_xn_fus); cudaFree(d_xf8_fus); cudaFree(d_xsc_fus);
    cudaFree(d_eids_fus); cudaFree(d_rw_fus); cudaFree(d_ae_fus); cudaFree(d_offs_fus);
    cudaFree(d_rows_fus); cudaFree(d_pw_fus); cudaFree(d_t2p_fus);
    return sum;
}

template <typename Fn>
double measure_us(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

void run_40layer_bench(int M) {
    const int L = ds41::kNumLayers; // 40 layers
    const int H = ds41::kHiddenSize;
    const int E = ds41::kNumRoutedExperts;
    const int K = ds41::kTopK;
    const int k_blocks = H / 32;
    const int max_active_slots = (M * K < E) ? (M * K) : E;

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));

    // Per-layer distinct weights/inputs so 40-layer loop exercises realistic working set
    float *d_logits16 = nullptr, *d_x = nullptr, *d_xn = nullptr, *d_ds16 = nullptr;
    float *d_raw = nullptr, *d_bias = nullptr, *d_rw = nullptr, *d_pw = nullptr;
    __nv_bfloat16* d_nw = nullptr;
    uint8_t *d_xf8 = nullptr, *d_xsc = nullptr;
    int32_t *d_eids = nullptr, *d_ae = nullptr, *d_offs = nullptr, *d_rows = nullptr, *d_t2p = nullptr;

    auto zalloc = [](auto** p, size_t n) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)));
        CUDA_CHECK(cudaMemset(*p, 0, n * sizeof(**p)));
    };

    zalloc(&d_logits16, static_cast<size_t>(L) * M * 16);
    zalloc(&d_ds16,     static_cast<size_t>(L) * M * 16);
    zalloc(&d_x,        static_cast<size_t>(L) * M * H);
    zalloc(&d_xn,       static_cast<size_t>(L) * M * H);
    zalloc(&d_nw,       static_cast<size_t>(L) * H);
    zalloc(&d_xf8,      static_cast<size_t>(L) * M * H);
    zalloc(&d_xsc,      static_cast<size_t>(L) * M * k_blocks);
    zalloc(&d_raw,      static_cast<size_t>(L) * M * E);
    zalloc(&d_bias,     static_cast<size_t>(L) * E);
    zalloc(&d_eids,     static_cast<size_t>(L) * M * K);
    zalloc(&d_rw,       static_cast<size_t>(L) * M * K);
    zalloc(&d_ae,       static_cast<size_t>(L) * max_active_slots);
    zalloc(&d_offs,     static_cast<size_t>(L) * (max_active_slots + 1));
    zalloc(&d_rows,     static_cast<size_t>(L) * M * K);
    zalloc(&d_pw,       static_cast<size_t>(L) * M * K);
    zalloc(&d_t2p,      static_cast<size_t>(L) * M * K);

    // Populate deterministic non-zero router scores so CSR does real work
    uint64_t seed = 0xD5410006ULL + static_cast<uint64_t>(M);
    std::vector<float> h_raw(static_cast<size_t>(L) * M * E);
    for (auto& v : h_raw) v = rand_f32(seed, 0.05f, 2.5f);
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_x(static_cast<size_t>(L) * M * H);
    for (auto& v : h_x) v = rand_f32(seed, -1.5f, 1.5f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int q_blocks = (M * k_blocks + 3) / 4;

    auto run_unfused4 = [&]() {
        for (int l = 0; l < L; ++l) {
            ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<M, 16, 0, st>>>(
                d_logits16 + static_cast<size_t>(l) * M * 16,
                d_ds16     + static_cast<size_t>(l) * M * 16, M);
            ds41::cuda::ds41_rmsnorm_bf16_kernel<<<M, 256, 0, st>>>(
                d_x  + static_cast<size_t>(l) * M * H,
                d_nw + static_cast<size_t>(l) * H,
                d_xn + static_cast<size_t>(l) * M * H, H, ds41::kRmsNormEps);
            ds41::cuda::ds41_canonical_router_topk6_kernel<<<M, 1, 0, st>>>(
                d_raw  + static_cast<size_t>(l) * M * E,
                d_bias + static_cast<size_t>(l) * E,
                d_eids + static_cast<size_t>(l) * M * K,
                d_rw   + static_cast<size_t>(l) * M * K, M);
            ds41::cuda::ds41_device_pack_routed_pairs_kernel<<<1, 1, 0, st>>>(
                d_eids + static_cast<size_t>(l) * M * K,
                d_rw   + static_cast<size_t>(l) * M * K,
                M, K, max_active_slots, 0,
                d_ae   + static_cast<size_t>(l) * max_active_slots,
                d_offs + static_cast<size_t>(l) * (max_active_slots + 1),
                d_rows + static_cast<size_t>(l) * M * K,
                d_pw   + static_cast<size_t>(l) * M * K,
                d_t2p  + static_cast<size_t>(l) * M * K);
        }
    };

    auto run_unfused5 = [&]() {
        for (int l = 0; l < L; ++l) {
            ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<M, 16, 0, st>>>(
                d_logits16 + static_cast<size_t>(l) * M * 16,
                d_ds16     + static_cast<size_t>(l) * M * 16, M);
            ds41::cuda::ds41_rmsnorm_bf16_kernel<<<M, 256, 0, st>>>(
                d_x  + static_cast<size_t>(l) * M * H,
                d_nw + static_cast<size_t>(l) * H,
                d_xn + static_cast<size_t>(l) * M * H, H, ds41::kRmsNormEps);
            ds41::cuda::ds41_act_quant_mxfp8_kernel<<<q_blocks, 128, 0, st>>>(
                d_xn  + static_cast<size_t>(l) * M * H,
                d_xf8 + static_cast<size_t>(l) * M * H,
                d_xsc + static_cast<size_t>(l) * M * k_blocks, M, H);
            ds41::cuda::ds41_canonical_router_topk6_kernel<<<M, 1, 0, st>>>(
                d_raw  + static_cast<size_t>(l) * M * E,
                d_bias + static_cast<size_t>(l) * E,
                d_eids + static_cast<size_t>(l) * M * K,
                d_rw   + static_cast<size_t>(l) * M * K, M);
            ds41::cuda::ds41_device_pack_routed_pairs_kernel<<<1, 1, 0, st>>>(
                d_eids + static_cast<size_t>(l) * M * K,
                d_rw   + static_cast<size_t>(l) * M * K,
                M, K, max_active_slots, 0,
                d_ae   + static_cast<size_t>(l) * max_active_slots,
                d_offs + static_cast<size_t>(l) * (max_active_slots + 1),
                d_rows + static_cast<size_t>(l) * M * K,
                d_pw   + static_cast<size_t>(l) * M * K,
                d_t2p  + static_cast<size_t>(l) * M * K);
        }
    };

    auto run_fused2 = [&]() {
        for (int l = 0; l < L; ++l) {
            ds41::cuda::launch_c1_stage_a(
                d_logits16 + static_cast<size_t>(l) * M * 16,
                d_ds16     + static_cast<size_t>(l) * M * 16,
                d_x        + static_cast<size_t>(l) * M * H,
                d_nw       + static_cast<size_t>(l) * H,
                nullptr, // ZERO DRAM write for xnorm!
                d_xf8      + static_cast<size_t>(l) * M * H,
                d_xsc      + static_cast<size_t>(l) * M * k_blocks,
                M, H, ds41::kRmsNormEps, st);
            ds41::cuda::launch_c1_stage_b(
                d_raw  + static_cast<size_t>(l) * M * E,
                d_bias + static_cast<size_t>(l) * E,
                M, nullptr, max_active_slots, 0,
                nullptr, nullptr, // ZERO DRAM round-trip for eids/rw!
                d_ae   + static_cast<size_t>(l) * max_active_slots,
                d_offs + static_cast<size_t>(l) * (max_active_slots + 1),
                d_rows + static_cast<size_t>(l) * M * K,
                d_pw   + static_cast<size_t>(l) * M * K,
                d_t2p  + static_cast<size_t>(l) * M * K, st);
        }
    };

    const int warmup = 20;
    const int iters = 200;

    // 1. Eager stream timing
    const double us_eager_u4 = measure_us(st, warmup, iters, run_unfused4);
    const double us_eager_u5 = measure_us(st, warmup, iters, run_unfused5);
    const double us_eager_f2 = measure_us(st, warmup, iters, run_fused2);

    // 2. CUDA Graph timing
    auto capture_and_time = [&](auto&& fn) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        double us = measure_us(st, warmup, iters, [&]() { CUDA_CHECK(cudaGraphLaunch(exec, st)); });
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(g));
        return us;
    };

    const double us_graph_u4 = capture_and_time(run_unfused4);
    const double us_graph_u5 = capture_and_time(run_unfused5);
    const double us_graph_f2 = capture_and_time(run_fused2);

    std::printf("\n[BENCH M=%d | 40 layers | H=%d | E=%d | Top-%d]\n", M, H, E, K);
    std::printf("  Eager  Unfused 4-kernel (160 launches, no MXFP8): %8.1f us (%5.2f us/layer)\n",
                us_eager_u4, us_eager_u4 / L);
    std::printf("  Eager  Unfused 5-kernel (200 launches, +MXFP8)  : %8.1f us (%5.2f us/layer)\n",
                us_eager_u5, us_eager_u5 / L);
    std::printf("  Eager  Fused   2-kernel ( 80 launches, +MXFP8)  : %8.1f us (%5.2f us/layer)  [%.2fx vs 4k | %.2fx vs 5k | saves %.1f us]\n",
                us_eager_f2, us_eager_f2 / L,
                us_eager_u4 / us_eager_f2, us_eager_u5 / us_eager_f2, us_eager_u5 - us_eager_f2);
    std::printf("  Graph  Unfused 4-kernel (160 nodes,    no MXFP8): %8.1f us (%5.2f us/layer)\n",
                us_graph_u4, us_graph_u4 / L);
    std::printf("  Graph  Unfused 5-kernel (200 nodes,    +MXFP8)  : %8.1f us (%5.2f us/layer)\n",
                us_graph_u5, us_graph_u5 / L);
    std::printf("  Graph  Fused   2-kernel ( 80 nodes,    +MXFP8)  : %8.1f us (%5.2f us/layer)  [%.2fx vs 4k | %.2fx vs 5k | saves %.1f us]\n",
                us_graph_f2, us_graph_f2 / L,
                us_graph_u4 / us_graph_f2, us_graph_u5 / us_graph_f2, us_graph_u5 - us_graph_f2);

    cudaFree(d_logits16); cudaFree(d_ds16); cudaFree(d_x); cudaFree(d_xn); cudaFree(d_nw);
    cudaFree(d_xf8); cudaFree(d_xsc); cudaFree(d_raw); cudaFree(d_bias);
    cudaFree(d_eids); cudaFree(d_rw); cudaFree(d_ae); cudaFree(d_offs);
    cudaFree(d_rows); cudaFree(d_pw); cudaFree(d_t2p);
    CUDA_CHECK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41-fast Fable #D #6: C1 Per-Layer Fused Megakernel (Live GB10 Verification) ===\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    struct TestCase {
        const char* name;
        int M_bucket;
        int M_act;
        bool use_devm;
        int max_slots;
        int slab_exp;
        bool force_ties;
        uint64_t seed;
    };

    const TestCase cases[] = {
        {"M=1  standard",                 1,  1, false,  6,  0, false, 101},
        {"M=6  C1 standard",              6,  6, false, 36,  0, false, 202},
        {"M=6  C1 exact multi-way ties",  6,  6, false, 36,  0, true,  303},
        {"M=8  standard + slab mod 96",   8,  8, false, 48, 96, false, 404},
        {"M=12 devm M_act=5 padded",     12,  5, true,  48,  0, false, 505},
        {"M=16 max C1 + ties",           16, 16, false, 96,  0, true,  606},
        {"M=16 truncated max_slots=12",  16, 16, false, 12,  0, false, 707},
        {"M=6  devm M_act=0 empty",       6,  0, true,  36,  0, false, 808},
    };

    size_t total_bit_diffs = 0;
    for (const auto& tc : cases) {
        ParitySummary s = run_parity_case(
            tc.M_bucket, tc.M_act, tc.use_devm, tc.max_slots, tc.slab_exp, tc.force_ties, tc.seed);
        const size_t d = s.total();
        total_bit_diffs += d;
        std::printf("[PARITY] %-30s -> total_bit_diffs=%zu "
                    "(ds16=%zu xnorm=%zu xfp8=%zu xsc=%zu eids=%zu rw=%zu ae=%zu offs=%zu rows=%zu pw=%zu t2p=%zu) %s\n",
                    tc.name, d,
                    s.ds16_diffs, s.xnorm_diffs, s.xfp8_diffs, s.xscale_diffs,
                    s.eids_diffs, s.rw_diffs, s.active_exp_diffs, s.expert_offs_diffs,
                    s.expert_rows_diffs, s.pair_weights_diffs, s.token_to_pairs_diffs,
                    (d == 0) ? "PASS" : "FAIL");
    }

    if (total_bit_diffs != 0) {
        std::fprintf(stderr, "FATAL: C1 megakernel parity FAILED with %zu total bit diffs!\n", total_bit_diffs);
        return 1;
    }
    std::printf("\nALL PARITY CHECKS PASSED: 0 BIT DIFFS ACROSS ALL 8 TEST CONFIGURATIONS!\n");

    run_40layer_bench(1);
    run_40layer_bench(6);
    return 0;
}

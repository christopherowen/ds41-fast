// tests/test_glp_gpu.cu — GB10 (sm_121a) GPU parity + 0-ULP no-op + CUDA Graph
//                         replay verification for Weightless GLP kernels.

#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

#define CUDA_CHECK(expr)                                                                   \
    do {                                                                                   \
        cudaError_t err__ = (expr);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n",                           \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(err__));            \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

static std::vector<float> make_unit_dir(int H, uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(H));
    uint32_t s = seed;
    double nsq = 0.0;
    for (int i = 0; i < H; ++i) {
        s = s * 1664525u + 1013904223u;
        float val = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        v[i] = val;
        nsq += static_cast<double>(val) * static_cast<double>(val);
    }
    const double inv = 1.0 / std::sqrt(nsq);
    for (int i = 0; i < H; ++i) {
        v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
    return v;
}

static void test_fp32_rows_and_devm() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    constexpr int M_bucket = 8;
    constexpr int M_active = 5;
    auto dir = make_unit_dir(H, 1234u);

    std::vector<float> h_orig(static_cast<size_t>(M_bucket) * H);
    for (int m = 0; m < M_bucket; ++m) {
        for (int h = 0; h < H; ++h) {
            h_orig[static_cast<size_t>(m) * H + h] =
                std::sin(static_cast<float>(m * 43 + h) * 0.011f) * 2.75f;
        }
    }
    h_orig[0] = -0.0f;
    h_orig[1] = 1.40129846e-45f; // subnormal

    float *d_x = nullptr, *d_dir = nullptr;
    int32_t* d_active_m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_orig.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dir, dir.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_active_m, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_dir, dir.data(), dir.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 1. alpha == 0.0f -> 0-ULP bit-exact no-op (both direct launch & kernel invocation)
    CUDA_CHECK(cudaMemcpy(d_x, h_orig.data(), h_orig.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows(d_x, d_dir, M_bucket, H, 0.0f, nullptr));
    ds41::cuda::ds41_glp_project_rows_kernel<<<M_bucket, 256>>>(d_x, d_dir, M_bucket, H, 0.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_got(h_orig.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_x, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(h_got.data(), h_orig.data(), h_orig.size() * sizeof(float)) == 0);

    // 2. alpha == 0.85f on active_m = 5 via devm kernel -> matches CPU ref, padded rows untouched
    int32_t act = M_active;
    CUDA_CHECK(cudaMemcpy(d_active_m, &act, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_orig.data(), h_orig.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_devm(d_x, d_dir, d_active_m, M_bucket, H, 0.85f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_x, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> h_ref = h_orig;
    ds41::apply_glp_rows_cpu(h_ref.data(), dir.data(), M_active, H, 0.85f);
    double max_err = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(M_active) * H; ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i])));
    }
    REQUIRE(max_err < 1e-5);
    REQUIRE(std::memcmp(h_got.data() + static_cast<size_t>(M_active) * H,
                        h_orig.data() + static_cast<size_t>(M_active) * H,
                        static_cast<size_t>(M_bucket - M_active) * H * sizeof(float)) == 0);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_dir));
    CUDA_CHECK(cudaFree(d_active_m));
    std::printf("[PASS] GPU FP32 rows + devm: 0-ULP alpha=0 no-op, max_err=%.2e, padded rows untouched!\n", max_err);
}

static void test_bf16_mhc4_and_cuda_graph() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    constexpr int M_bucket = 6; // 6 tokens * 4 streams = 24 rows
    auto dir = make_unit_dir(H, 5678u);

    std::vector<uint16_t> h_orig(static_cast<size_t>(M_bucket) * 4u * H);
    for (int t = 0; t < M_bucket; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int h = 0; h < H; ++h) {
                const float v = std::cos(static_cast<float>(t * 71 + s * 29 + h) * 0.015f) * 2.0f +
                                0.5f * static_cast<float>(s + 1) * dir[h];
                h_orig[(static_cast<size_t>(t) * 4u + s) * H + h] = ds41::f32_to_bf16_rn_cpu(v);
            }
        }
    }
    h_orig[0] = 0x8000u; // -0.0 BF16
    h_orig[1] = 0x0001u; // smallest subnormal BF16

    __nv_bfloat16* d_h4 = nullptr;
    float* d_dir = nullptr;
    int32_t* d_active_rows = nullptr;
    int32_t* d_active_toks = nullptr;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaMalloc(&d_h4, h_orig.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_dir, dir.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_active_rows, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_toks, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_dir, dir.data(), dir.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_got(h_orig.size());

    // 1. BF16 alpha == 0.0f -> 0-ULP bit-exact no-op for BOTH post_layer and hc_fold_pre_engram!
    CUDA_CHECK(cudaMemcpy(d_h4, h_orig.data(), h_orig.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_bf16(d_h4, d_dir, M_bucket * 4, H, 0.0f, stream));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(d_h4, d_dir, M_bucket, H, 0.0f, stream));
    ds41::cuda::ds41_glp_project_rows_bf16_kernel<<<M_bucket * 4, 256, 0, stream>>>(d_h4, d_dir, M_bucket * 4, H, 0.0f);
    ds41::cuda::ds41_glp_project_mhc4_mean_bf16_kernel<<<M_bucket, 256, 0, stream>>>(d_h4, d_dir, M_bucket, H, 0.0f);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_h4, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    REQUIRE(h_got == h_orig);

    // 2. CUDA Graph capture & 16x replay for `residual_stream_post_layer` (devm, varying active_m!)
    cudaGraph_t graph_post = nullptr;
    cudaGraphExec_t exec_post = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_bf16_devm(
        d_h4, d_dir, d_active_rows, M_bucket * 4, H, 1.0f, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_post));
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    CUDA_CHECK(cudaGraphInstantiate(&exec_post, graph_post, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&exec_post, graph_post, nullptr, nullptr, 0));
#endif
    CUDA_CHECK(cudaGraphDestroy(graph_post));

    for (int iter = 0; iter < 16; ++iter) {
        const int active_toks = 1 + (iter % M_bucket);
        const int32_t active_rows = active_toks * 4;
        CUDA_CHECK(cudaMemcpyAsync(d_active_rows, &active_rows, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_h4, h_orig.data(), h_orig.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(exec_post, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_h4, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_ref = h_orig;
        ds41::apply_glp_rows_bf16_cpu(h_ref.data(), dir.data(), active_rows, H, 1.0f);
        int max_ulp = 0;
        for (size_t i = 0; i < static_cast<size_t>(active_rows) * H; ++i) {
            int diff = std::abs(static_cast<int>(h_got[i]) - static_cast<int>(h_ref[i]));
            if (diff > max_ulp) max_ulp = diff;
        }
        REQUIRE(max_ulp <= 1); // FP32 warp reduction order vs FP64 CPU dot: <= 1 BF16 ULP
        // Padded rows strictly 0-ULP untouched!
        if (active_toks < M_bucket) {
            REQUIRE(std::memcmp(
                h_got.data() + static_cast<size_t>(active_rows) * H,
                h_orig.data() + static_cast<size_t>(active_rows) * H,
                static_cast<size_t>(M_bucket * 4 - active_rows) * H * sizeof(uint16_t)) == 0);
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec_post));

    // 3. CUDA Graph capture & 16x replay for `hc_fold_pre_engram` (4-stream mean-broadcast, devm!)
    cudaGraph_t graph_fold = nullptr;
    cudaGraphExec_t exec_fold = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16_devm(
        d_h4, d_dir, d_active_toks, M_bucket, H, 0.75f, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_fold));
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    CUDA_CHECK(cudaGraphInstantiate(&exec_fold, graph_fold, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&exec_fold, graph_fold, nullptr, nullptr, 0));
#endif
    CUDA_CHECK(cudaGraphDestroy(graph_fold));

    for (int iter = 0; iter < 16; ++iter) {
        const int32_t active_toks = 1 + (iter % M_bucket);
        CUDA_CHECK(cudaMemcpyAsync(d_active_toks, &active_toks, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_h4, h_orig.data(), h_orig.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(exec_fold, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_h4, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_ref = h_orig;
        ds41::apply_glp_mhc4_mean_bf16_cpu(h_ref.data(), dir.data(), active_toks, H, 0.75f);
        int max_ulp = 0;
        for (size_t i = 0; i < static_cast<size_t>(active_toks) * 4u * H; ++i) {
            int diff = std::abs(static_cast<int>(h_got[i]) - static_cast<int>(h_ref[i]));
            if (diff > max_ulp) max_ulp = diff;
        }
        REQUIRE(max_ulp <= 1);
        if (active_toks < M_bucket) {
            REQUIRE(std::memcmp(
                h_got.data() + static_cast<size_t>(active_toks) * 4u * H,
                h_orig.data() + static_cast<size_t>(active_toks) * 4u * H,
                static_cast<size_t>(M_bucket - active_toks) * 4u * H * sizeof(uint16_t)) == 0);
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec_fold));

    CUDA_CHECK(cudaFree(d_h4));
    CUDA_CHECK(cudaFree(d_dir));
    CUDA_CHECK(cudaFree(d_active_rows));
    CUDA_CHECK(cudaFree(d_active_toks));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[PASS] GPU BF16 4-stream mHC (post_layer & hc_fold_pre_engram) + 16x CUDA Graph replay (<=1 BF16 ULP, 0-ULP alpha=0 & padding)!\n");
}

static void test_hc_fold_oproj_f32_bf16canon_batch_invariance() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    constexpr int M_bucket = 6;
    constexpr int M_active = 4;

    // 1. Exact audit counterexample: dir = e_0, alpha = 0.25, raw FP32 x[0] = 1.00390625f
    //    (rounds to BF16 1.0f; must yield exact 0.75f for BOTH unrounded FP32 and pre-rounded BF16 input).
    std::vector<float> dir_e0(H, 0.0f);
    dir_e0[0] = 1.0f;
    std::vector<float> raw_ce(H, 0.0f);
    std::vector<float> preround_ce(H, 0.0f);
    raw_ce[0] = 1.00390625f;
    preround_ce[0] = ds41::bf16_to_f32_cpu(ds41::f32_to_bf16_rn_cpu(raw_ce[0]));
    REQUIRE(raw_ce[0] != preround_ce[0]);

    float *d_raw = nullptr, *d_preround = nullptr, *d_dir = nullptr;
    __nv_bfloat16* d_bf16 = nullptr;
    int32_t* d_active_m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, static_cast<size_t>(M_bucket) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_preround, static_cast<size_t>(M_bucket) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bf16, static_cast<size_t>(M_bucket) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dir, static_cast<size_t>(H) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_active_m, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_dir, dir_e0.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_raw, raw_ce.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_preround, preround_ce.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_raw, d_dir, 1, H, 0.25f, nullptr));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_preround, d_dir, 1, H, 0.25f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_raw_ce(H), got_pre_ce(H);
    CUDA_CHECK(cudaMemcpy(got_raw_ce.data(), d_raw, H * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_pre_ce.data(), d_preround, H * sizeof(float), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(got_raw_ce.data(), got_pre_ce.data(), H * sizeof(float)) == 0);
    REQUIRE(got_raw_ce[0] == 0.75f);

    // A zero projection still canonicalizes FP32 inputs, preserving signed zero.
    raw_ce[0] = 0.0f;
    raw_ce[1] = -0.0f;
    raw_ce[2] = 1.00390625f;
    CUDA_CHECK(cudaMemcpy(d_raw, raw_ce.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_raw, d_dir, 1, H, 1.0f));
    CUDA_CHECK(cudaMemcpy(got_raw_ce.data(), d_raw, H * sizeof(float), cudaMemcpyDeviceToHost));
    REQUIRE(got_raw_ce[1] == 0.0f && std::signbit(got_raw_ce[1]));
    REQUIRE(got_raw_ce[2] == 1.0f);

    // 2. Full H=5120 multi-row test: unrounded FP32 (M<=8) vs pre-rounded BF16-in-FP32 (M>=9) vs native BF16 (SP).
    auto dir = make_unit_dir(H, 9001u);
    std::vector<float> h_raw(static_cast<size_t>(M_bucket) * H);
    std::vector<float> h_preround(static_cast<size_t>(M_bucket) * H);
    std::vector<uint16_t> h_bf16(static_cast<size_t>(M_bucket) * H);
    for (int m = 0; m < M_bucket; ++m) {
        for (int h = 0; h < H; ++h) {
            // Deliberately retain sub-BF16 FP32 fractional bits so M<=8 and M>=9 inputs differ before canonicalization.
            const float v = std::sin(static_cast<float>(m * 53 + h) * 0.019f) * 3.1234567f +
                            17.0f * static_cast<float>(m + 1) * dir[h];
            const uint16_t b = ds41::f32_to_bf16_rn_cpu(v);
            h_raw[static_cast<size_t>(m) * H + h] = v;
            h_preround[static_cast<size_t>(m) * H + h] = ds41::bf16_to_f32_cpu(b);
            h_bf16[static_cast<size_t>(m) * H + h] = b;
        }
    }
    h_raw[0] = -0.0f;
    h_preround[0] = -0.0f;
    h_bf16[0] = 0x8000u;
    h_raw[1] = 1.00390625f;
    h_preround[1] = ds41::bf16_to_f32_cpu(ds41::f32_to_bf16_rn_cpu(h_raw[1]));
    h_bf16[1] = ds41::f32_to_bf16_rn_cpu(h_raw[1]);

    CUDA_CHECK(cudaMemcpy(d_dir, dir.data(), H * sizeof(float), cudaMemcpyHostToDevice));

    // 2a. alpha == 0.0f -> 0-ULP bit-exact no-op on raw FP32 (does NOT round raw FP32 values!).
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_raw, d_dir, M_bucket, H, 0.0f, nullptr));
    ds41::cuda::ds41_glp_project_rows_f32_bf16canon_kernel<<<M_bucket, 256>>>(d_raw, d_dir, M_bucket, H, 0.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_got_raw(h_raw.size());
    CUDA_CHECK(cudaMemcpy(h_got_raw.data(), d_raw, h_got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(h_got_raw.data(), h_raw.data(), h_raw.size() * sizeof(float)) == 0);

    // 2b. Active alpha == 0.65f: unrounded FP32 (M<=8) == pre-rounded BF16-in-FP32 (M>=9) == native BF16 (SP), 0-ULP!
    const int32_t act = M_active;
    CUDA_CHECK(cudaMemcpy(d_active_m, &act, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_preround, h_preround.data(), h_preround.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_raw, d_dir, M_active, H, 0.65f, nullptr));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon_devm(d_preround, d_dir, d_active_m, M_bucket, H, 0.65f, nullptr));
    CUDA_CHECK(ds41::cuda::launch_ds41_glp_project_rows_bf16(d_bf16, d_dir, M_active, H, 0.65f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got_pre(h_preround.size());
    std::vector<uint16_t> h_got_bf16(h_bf16.size());
    CUDA_CHECK(cudaMemcpy(h_got_raw.data(), d_raw, h_got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_pre.data(), d_preround, h_got_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_bf16.data(), d_bf16, h_got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    // Active rows: 0-ULP bit-for-bit identical between unrounded FP32 and pre-rounded BF16-in-FP32!
    REQUIRE(std::memcmp(h_got_raw.data(), h_got_pre.data(),
                        static_cast<size_t>(M_active) * H * sizeof(float)) == 0);
    // Active rows: 0-ULP bit-for-bit identical to SP BF16 kernel output!
    for (size_t i = 0; i < static_cast<size_t>(M_active) * H; ++i) {
        REQUIRE(ds41::f32_to_bf16_rn_cpu(h_got_raw[i]) == h_got_bf16[i]);
        // Confirm stored FP32 value is already an exact BF16 value (lower 16 mantissa bits == 0).
        uint32_t bits = 0u;
        std::memcpy(&bits, &h_got_raw[i], sizeof(uint32_t));
        REQUIRE((bits & 0xFFFFu) == 0u);
    }
    // Padded rows strictly 0-ULP untouched!
    REQUIRE(std::memcmp(h_got_raw.data() + static_cast<size_t>(M_active) * H,
                        h_raw.data() + static_cast<size_t>(M_active) * H,
                        static_cast<size_t>(M_bucket - M_active) * H * sizeof(float)) == 0);
    REQUIRE(std::memcmp(h_got_pre.data() + static_cast<size_t>(M_active) * H,
                        h_preround.data() + static_cast<size_t>(M_active) * H,
                        static_cast<size_t>(M_bucket - M_active) * H * sizeof(float)) == 0);

    CUDA_CHECK(cudaFree(d_raw));
    CUDA_CHECK(cudaFree(d_preround));
    CUDA_CHECK(cudaFree(d_bf16));
    CUDA_CHECK(cudaFree(d_dir));
    CUDA_CHECK(cudaFree(d_active_m));
    std::printf("[PASS] GPU hc_fold_pre_engram companion o_proj BF16-canonicalized FP32: 0-ULP exact across M<=8 (raw FP32), M>=9 (pre-rounded BF16), and SP (native BF16)!\n");
}

// Compare the register-resident kernels with the generic GPU implementation.
// Include a sentinel row outside the launch and the dispatch boundary.
static void test_cached_glp_parity() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    const auto dir = make_unit_dir(H, 2001u);
    float* d_dir = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dir, H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_dir, dir.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    auto compare = [&](auto* dev, int rows, int active, auto reference, auto candidate) {
        using T = std::remove_pointer_t<decltype(dev)>;
        std::vector<T> input(static_cast<size_t>(rows) * H);
        for (size_t j = 0; j < input.size(); ++j)
            input[j] = static_cast<T>(std::sin(static_cast<float>(j) * 0.031f));
        const size_t bytes = input.size() * sizeof(T);
        std::vector<T> result(input.size()), expected(input.size());
        CUDA_CHECK(cudaMalloc(&dev, bytes));
        CUDA_CHECK(cudaMemcpy(dev, input.data(), bytes, cudaMemcpyHostToDevice));
        reference(dev, active);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(expected.data(), dev, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dev, input.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(candidate(dev, d_dir, active, H, 0.75f, nullptr));
        CUDA_CHECK(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(result.data(), expected.data(), bytes) == 0);
        if (active == 7) {
            cudaStream_t stream = nullptr;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamCreate(&stream));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            CUDA_CHECK(candidate(dev, d_dir, active, H, 0.75f, stream));
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            for (int i = 0; i < 3; ++i) {
                CUDA_CHECK(cudaMemcpy(dev, input.data(), bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost));
                REQUIRE(std::memcmp(result.data(), expected.data(), bytes) == 0);
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
        CUDA_CHECK(cudaFree(dev));
    };
    for (int m : {1, 7, 9, 64, 255, 256, 257}) {
        compare(static_cast<float*>(nullptr), m + 1, m, [&](float* x, int count) {
            ds41::cuda::ds41_glp_project_rows_f32_bf16canon_kernel<<<count, 256>>>(x, d_dir, count, H, 0.75f);
        }, ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon);
        compare(static_cast<__nv_bfloat16*>(nullptr), 4 * (m + 1), m, [&](__nv_bfloat16* x, int count) {
            ds41::cuda::ds41_glp_project_mhc4_mean_bf16_kernel<<<count, 256>>>(x, d_dir, count, H, 0.75f);
        }, ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16);
    }
    CUDA_CHECK(cudaFree(d_dir));
}

} // namespace

int main() {
    test_cached_glp_parity();
    test_fp32_rows_and_devm();
    test_bf16_mhc4_and_cuda_graph();
    test_hc_fold_oproj_f32_bf16canon_batch_invariance();
    std::printf("=== ALL GPU WEIGHTLESS GLP TESTS PASSED ===\n");
    return 0;
}

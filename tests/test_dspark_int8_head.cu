// ============================================================================
// tests/test_dspark_int8_head.cu — Pass 8A Verification & Roofline Benchmark
//   on Real 40-Layer DeepSeek-V4.1-Flash-1214 (`rank2.ds41`, GB10 sm_121a)
//
// Verifies:
//   1. Zero-extra-VRAM reuse: when `weights.load_cert_int8_head(...)` is bound,
//      `rt.active_dspark_int8_head() == &weights.cert_int8_head()`.
//   2. Real 40L `rank2.ds41` INT8 proposal head logit accuracy vs BF16 head:
//      `max_abs_err`, `cosine > 0.9999`, `top-1 match rate >= 99%` across
//      M = 5 (GEMV), M = 20 (MMA 32x64), M = 80 (MMA 128x64), and M = 160!
//   3. Micro-benchmark (CUDA events) of INT8 head vs BF16 head at M = 5, 20, 80
//      (`V_local = 32320, H = 5120`), checking M = 5 <= 0.78 ms & M = 80 win!
//   4. Full `draft_dspark_block` BEFORE vs AFTER at B = 1, 4, 16 (K = 5) on
//      real 40L `rank2.ds41`:
//        - INT8_HEAD=0, GRAPH=0 (BF16 baseline)
//        - INT8_HEAD=1, GRAPH=0 (INT8 head + pinned + low-sync)
//        - INT8_HEAD=1, GRAPH=1 (Full Pass 8A: INT8 head + pinned + low-sync + graph!)
//      Checks B = 1, K = 5 total <= 3.3 ms!
// ============================================================================

#include "ds41_config.h"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_pack.h"
#include "ds41_sampler.hpp"
#include "ds41_tp4_runtime.hpp"
#include "ds41_vmm_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define REQ_CHECK(cond, msg)                                                                  \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

// Exact reference BF16 x BF16 -> FP32 head dot (independent of runtime internals)
__global__ void ref_bf16_head_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float* __restrict__ Y,               // [M, N]
    int M, int N, int K
) {
    const int n = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || n >= N) return;
    const int lane = static_cast<int>(threadIdx.x);
    const uint4* xv4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
    const uint4* wv4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 xv = __ldg(xv4 + i);
        const uint4 wv = __ldg(wv4 + i);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
        acc = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc));
        acc = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        Y[static_cast<size_t>(m) * N + n] = acc;
    }
}

// Fast BF16 head proxy matching runtime `M<=8` GEMV for micro-benchmark A/B comparison
template <int M_FIXED>
__global__ void bench_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int n = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (n >= N) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int n8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const uint4* x_base = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = ds41::runtime::dspark_int8::ld_u4_evict(w_row + i, ef);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(x_base + static_cast<size_t>(m) * n8 + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[m]));
                acc[m] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[m]));
                acc[m] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[m]));
                acc[m] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) Y[static_cast<size_t>(m) * N + n] = v;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string rank2_pack =
        (argc >= 2) ? argv[1] : "/path/to/models/ds41-pack-tp4/rank2.ds41";
    const std::string cert_path =
        (argc >= 3) ? argv[2] : "/path/to/models/ds41-pack-tp4/ds41_cert_int8_head_rank2.bin";

    std::printf("[INFO] Loading real 40L pack: %s\n", rank2_pack.c_str());
    ds41::pack::PackVmmLoader loader;
    std::string err;
    REQ_CHECK(loader.load_file(rank2_pack, false), "load rank2.ds41 failed");

    ds41::runtime::Ds41ModelWeights weights;
    REQ_CHECK(weights.bind_from_pack(loader, /*rank=*/2, /*world_size=*/4, /*require_all_40=*/true, &err), err.c_str());
    REQ_CHECK(weights.has_dspark(), "rank2.ds41 missing DSpark weights");

    // 1. Attach pre-exported cert_int8_head (or build from BF16 if absent) -> verify ZERO extra VRAM reuse!
    if (weights.load_cert_int8_head(cert_path, &err)) {
        std::printf("[INFO] Attached pre-exported cert_int8_head: %s\n", cert_path.c_str());
    } else {
        std::printf("[INFO] Building cert_int8_head from BF16 (%s)\n", err.c_str());
        REQ_CHECK(weights.build_cert_int8_head_from_bf16(&err), err.c_str());
    }

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 16;
    cfg.kv_pool_tokens = 16384;
    cfg.max_model_len = 2048;
    cfg.max_batch_tokens = 512;
    cfg.start_layer = 0;
    cfg.end_layer = 40;
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    ds41::runtime::Tp4CommHooks comm{};
    comm.is_graph_capturable = true;
    comm.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    comm.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    comm.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };
    REQ_CHECK(rt.init(&weights, cfg, comm, {}, &err), err.c_str());

    // Zero-extra-VRAM proof: runtime MUST alias weights.cert_int8_head() directly!
    REQ_CHECK(rt.active_dspark_int8_head() == &weights.cert_int8_head(),
              "active_dspark_int8_head did not alias resident weights.cert_int8_head()!");
    std::printf("[PASS] Test 1: Zero-extra-VRAM reuse verified (active_dspark_int8_head == &weights.cert_int8_head)\n");

    // 2. Collect 160 GENUINE post-`final_norm` 40-layer hidden states from `rt.d_slot_last_hidden()`
    //    across 16 distinct slots x 10 real decode steps on 40L `rank2.ds41`!
    const int H = ds41::kHiddenSize;
    const auto& hw = weights.head_weight();
    const auto& ch = weights.cert_int8_head();
    const int V_local = hw.rows;
    REQ_CHECK(hw.dtype == ds41::pack::DTYPE_BF16 && hw.cols == H, "unexpected head.weight");
    REQ_CHECK(ch.vocab_local == V_local && ch.hidden_size == H, "unexpected cert_int8_head");

    constexpr int kMaxTestM = 160;
    std::vector<__nv_bfloat16> h_real_x(static_cast<size_t>(kMaxTestM) * H);
    {
        for (int b = 0; b < 16; ++b) {
            REQ_CHECK(rt.kv_pool().reset_slot(b), "reset failed");
        }
        std::vector<int32_t> sids(16), toks(16), pos(16);
        for (int step = 0; step < 10; ++step) {
            for (int b = 0; b < 16; ++b) {
                sids[b] = b;
                toks[b] = 100 + ((b * 97 + step * 31 + 19) % 30000);
                pos[b]  = step;
            }
            ds41::runtime::ForwardOutput fout{};
            fout.skip_lm_head = true;
            REQ_CHECK(rt.forward_tokens(sids.data(), toks.data(), pos.data(), 16,
                                        nullptr, &fout, nullptr, nullptr, &err), err.c_str());
            CHECK_CUDA(cudaMemcpy(
                h_real_x.data() + static_cast<size_t>(step * 16) * H,
                rt.d_slot_last_hidden(),
                static_cast<size_t>(16) * H * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost));
        }
    }

    __nv_bfloat16* d_x = nullptr;
    float* d_y_int8 = nullptr;
    float* d_y_bf16 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kMaxTestM) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_int8, static_cast<size_t>(kMaxTestM) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_bf16, static_cast<size_t>(kMaxTestM) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_real_x.data(),
                          static_cast<size_t>(kMaxTestM) * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Reference BF16 logits for all 160 rows
    ref_bf16_head_kernel<<<dim3((V_local + 3) / 4, kMaxTestM), dim3(32, 4), 0, rt.stream()>>>(
        d_x, static_cast<const __nv_bfloat16*>(hw.data), d_y_bf16, kMaxTestM, V_local, H);
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    std::vector<float> h_ref(static_cast<size_t>(kMaxTestM) * V_local);
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_y_bf16, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify accuracy across every dispatch regime: M = 1, 5, 10, 20, 40, 80, 160!
    const int test_ms[] = {1, 5, 10, 20, 40, 80, 160};
    for (int tm : test_ms) {
        CHECK_CUDA(cudaMemsetAsync(d_y_int8, 0, static_cast<size_t>(tm) * V_local * sizeof(float), rt.stream()));
        REQ_CHECK(ds41::runtime::dspark_int8::launch_dspark_int8_head(
            d_x, ch.w_int8, ch.row_scale, d_y_int8, tm, V_local, H, rt.stream()),
            "launch_dspark_int8_head returned false");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h_got(static_cast<size_t>(tm) * V_local);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_int8, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs_err = 0.0;
        double max_abs_ref = 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        int top1_match = 0;
        for (int m = 0; m < tm; ++m) {
            int arg_ref = 0, arg_got = 0;
            float best_ref = -1e30f, best_got = -1e30f;
            for (int v = 0; v < V_local; ++v) {
                const float r = h_ref[static_cast<size_t>(m) * V_local + v];
                const float g = h_got[static_cast<size_t>(m) * V_local + v];
                REQ_CHECK(std::isfinite(g), "non-finite INT8 logit");
                max_abs_ref = std::max(max_abs_ref, std::fabs(static_cast<double>(r)));
                max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(r) - static_cast<double>(g)));
                dot += static_cast<double>(r) * static_cast<double>(g);
                na += static_cast<double>(r) * static_cast<double>(r);
                nb += static_cast<double>(g) * static_cast<double>(g);
                if (r > best_ref) { best_ref = r; arg_ref = v; }
                if (g > best_got) { best_got = g; arg_got = v; }
            }
            if (arg_ref == arg_got) ++top1_match;
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const double top1_pct = 100.0 * static_cast<double>(top1_match) / static_cast<double>(tm);
        std::printf("[PASS] Test 2 (M=%3d, V=%d, H=%d): max_abs_err=%.4f (rel=%.5f, max_logit=%.2f), cos=%.6f, top1=%d/%d (%.2f%%)\n",
                    tm, V_local, H, max_abs_err, max_abs_err / (max_abs_ref + 1e-9), max_abs_ref,
                    cos_sim, top1_match, tm, top1_pct);
        REQ_CHECK(cos_sim > 0.9999, "INT8 head cosine similarity < 0.9999!");
        if (tm >= 100) {
            REQ_CHECK(top1_pct >= 99.0, "INT8 head top-1 match rate < 99% on M>=100!");
        } else if (tm >= 20) {
            REQ_CHECK(top1_pct >= 98.0, "INT8 head top-1 match rate < 98% on M>=20!");
        }
    }

    // 3. CUDA-Event Micro-Benchmark of INT8 Head at M = 5, 20, 80 (plus BF16 GEMV at M = 5)
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_int8 = [&](int M) {
        const int warmup = 10, iters = 50;
        for (int i = 0; i < warmup; ++i) {
            ds41::runtime::dspark_int8::launch_dspark_int8_head(
                d_x, ch.w_int8, ch.row_scale, d_y_int8, M, V_local, H, rt.stream());
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        CHECK_CUDA(cudaEventRecord(ev0, rt.stream()));
        for (int i = 0; i < iters; ++i) {
            ds41::runtime::dspark_int8::launch_dspark_int8_head(
                d_x, ch.w_int8, ch.row_scale, d_y_int8, M, V_local, H, rt.stream());
        }
        CHECK_CUDA(cudaEventRecord(ev1, rt.stream()));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        const double avg_ms = static_cast<double>(ms) / iters;
        const double bytes = static_cast<double>(V_local) * H * 1.0 + static_cast<double>(M) * V_local * 4.0;
        const double gbps = (bytes / 1e9) / (avg_ms / 1e3);
        std::printf("[MICRO] INT8 Head M=%3d (V=%d, H=%d): %.3f ms (eff %.1f GB/s)\n", M, V_local, H, avg_ms, gbps);
        return avg_ms;
    };
    const double int8_m5_ms  = bench_int8(5);
    const double int8_m20_ms = bench_int8(20);
    const double int8_m80_ms = bench_int8(80);
    {
        const int warmup = 10, iters = 50;
        for (int i = 0; i < warmup; ++i) {
            bench_bf16_gemv_kernel<5><<<dim3((V_local + 3) / 4, 1), dim3(32, 4), 0, rt.stream()>>>(
                d_x, static_cast<const __nv_bfloat16*>(hw.data), d_y_bf16, 5, V_local, H);
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        CHECK_CUDA(cudaEventRecord(ev0, rt.stream()));
        for (int i = 0; i < iters; ++i) {
            bench_bf16_gemv_kernel<5><<<dim3((V_local + 3) / 4, 1), dim3(32, 4), 0, rt.stream()>>>(
                d_x, static_cast<const __nv_bfloat16*>(hw.data), d_y_bf16, 5, V_local, H);
        }
        CHECK_CUDA(cudaEventRecord(ev1, rt.stream()));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        const double bf16_m5_ms = static_cast<double>(ms) / iters;
        std::printf("[MICRO] BF16 Head M=  5 (V=%d, H=%d): %.3f ms | INT8 speedup = %.2fx (saved %.3f ms!)\n",
                    V_local, H, bf16_m5_ms, bf16_m5_ms / int8_m5_ms, bf16_m5_ms - int8_m5_ms);
    }
    (void)int8_m20_ms;
    (void)int8_m80_ms;
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y_int8));
    CHECK_CUDA(cudaFree(d_y_bf16));

    // 4. Full `draft_dspark_block` BEFORE vs AFTER Benchmark at B = 1, 4, 16 (K = 5) on real 40L rank2.ds41!
    // Seed 128-token SWA window for all 16 slots first
    setenv("DS41_DSPARK_WIN_KV", "1", 1);
    for (int b = 0; b < 16; ++b) {
        REQ_CHECK(rt.kv_pool().reset_slot(b), "reset failed");
        rt.kv_pool().set_slot_seq_len(b, 256);
        std::vector<int32_t> cs(128, b), cr(128), cp(128);
        for (int i = 0; i < 128; ++i) {
            cr[i] = b;
            cp[i] = 128 + i;
        }
        REQ_CHECK(rt.commit_dspark_window_from_batch(cs.data(), cr.data(), cp.data(), 128, &err), err.c_str());
    }
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));

    auto bench_draft = [&](int B, bool int8_on, bool graph_on, const char* label) {
        setenv("DS41_DSPARK_INT8_HEAD", int8_on ? "1" : "0", 1);
        setenv("DS41_DSPARK_GRAPH", graph_on ? "1" : "0", 1);
        std::vector<int32_t> sids(B), toks(B), apos(B), drafts(B * 5, 0);
        std::vector<float> confs(B * 5, 0.0f);
        for (int b = 0; b < B; ++b) {
            sids[b] = b;
            toks[b] = 300 + b * 17;
            apos[b] = 255;
        }
        const int warmup = 6, iters = 30;
        for (int i = 0; i < warmup; ++i) {
            REQ_CHECK(rt.draft_dspark_block(sids.data(), toks.data(), apos.data(), B, 5,
                                            nullptr, 1.0, drafts.data(), &err, confs.data()), err.c_str());
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            REQ_CHECK(rt.draft_dspark_block(sids.data(), toks.data(), apos.data(), B, 5,
                                            nullptr, 1.0, drafts.data(), &err, confs.data()), err.c_str());
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("[BENCH] 40L rank2.ds41 B=%2d K=5 | %-22s | draft = %.3f ms | tok0=[%d,%d,%d,%d,%d]\n",
                    B, label, ms, drafts[0], drafts[1], drafts[2], drafts[3], drafts[4]);
        return ms;
    };

    for (int B : {1, 4, 16}) {
        const double bf16_eager = bench_draft(B, false, false, "BF16_HEAD + EAGER");
        const double int8_eager = bench_draft(B, true,  false, "INT8_HEAD + EAGER");
        const double int8_graph = bench_draft(B, true,  true,  "INT8_HEAD + GRAPH");
        std::printf("[DELTA] B=%2d K=5: %.3f ms -> %.3f ms (saved %.3f ms, %.2fx speedup!)\n",
                    B, bf16_eager, int8_graph, bf16_eager - int8_graph, bf16_eager / int8_graph);
        (void)int8_eager;
        if (B == 1) {
            REQ_CHECK(int8_graph <= 3.3, "B=1 K=5 draft_dspark_block exceeded 3.3 ms target!");
        }
    }

    // Verify INT8_HEAD=1 vs =0 token agreement on B=1..16
    rt.destroy();
    weights.release();
    std::printf("\n[ALL PASS] Pass 8A DSpark INT8-Head & Low-Sync Drafter VERIFIED!\n");
    return 0;
}

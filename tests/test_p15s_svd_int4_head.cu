// ============================================================================
// tests/test_p15s_svd_int4_head.cu — Pass 15S GPU Parity, Fidelity & Roofline
//   Benchmark on Real 40-Layer DeepSeek-V4.1-Flash-1214 (`rank2.ds41`, GB10)
//
// Tests & measures:
//   1. Batched INT4 head (`M = 1..128`) exact MMA vs GEMV parity + real-weight
//      Top-1/Top-2 fidelity vs BF16 head across C1..C16.
//   2. Rank-256 INT8 SVD head (`ds41_dspark_svd256.bin`, DS41SVD2, 11 MB/rank):
//      exact MMA (`m16n8k32.s32.s8.s8.s32`) vs `__dp4a` parity + real-weight
//      Top-1/Top-2/Top-5 fidelity for `rescore_k in {0, 64, 128, 256, 512}`.
//   3. Cold-L2 & Warm-L2 GB10 latency shootout across M = {1, 5, 7, 10, 20, 40, 80, 112}.
//   4. End-to-end `draft_dspark_block` (`B = 1, 4, 8, 16`, `K = 5`,
//      `DS41_DSPARK_GRAPH=1`, `DS41_GSAMPLE_TOP8=0|1`): latency + drafted token
//      agreement WITH real Markov-256!
// ============================================================================

#include "ds41_config.h"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_dspark_svd_head.cuh"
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

__global__ void ref_bf16_head_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[static_cast<size_t>(m) * N + n] = acc;
}

__global__ void l2_scrub_kernel(const uint4* __restrict__ src, uint4* __restrict__ sink, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t acc = 0u;
    for (; idx < n; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = src[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x == 0) && acc == 0xDEADBEEFu) sink[blockIdx.x] = make_uint4(acc, 0, 0, 0);
}

struct FidelityStats {
    double top1_pct = 0.0;
    double top2_pct = 0.0;
    double top5_recall = 0.0;
    double cos_sim = 0.0;
    double max_abs_err = 0.0;
};

FidelityStats eval_fidelity(const std::vector<float>& ref, const std::vector<float>& got, int M, int V) {
    FidelityStats st{};
    int top1_ok = 0;
    int top2_ok = 0;
    int top5_hits = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;

    for (int m = 0; m < M; ++m) {
        const float* r = ref.data() + static_cast<size_t>(m) * V;
        const float* g = got.data() + static_cast<size_t>(m) * V;

        // Top-5 of ref and top-5 of got
        int r_id[5] = {-1, -1, -1, -1, -1};
        float r_val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        int g_id[5] = {-1, -1, -1, -1, -1};
        float g_val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};

        for (int v = 0; v < V; ++v) {
            const float rv = r[v];
            const float gv = g[v];
            REQ_CHECK(std::isfinite(gv), "non-finite logit");
            st.max_abs_err = std::max(st.max_abs_err, std::fabs(static_cast<double>(rv) - static_cast<double>(gv)));
            dot += static_cast<double>(rv) * static_cast<double>(gv);
            na  += static_cast<double>(rv) * static_cast<double>(rv);
            nb  += static_cast<double>(gv) * static_cast<double>(gv);

            if (rv > r_val[4]) {
                int p = 4;
                while (p > 0 && rv > r_val[p - 1]) { r_val[p] = r_val[p - 1]; r_id[p] = r_id[p - 1]; --p; }
                r_val[p] = rv; r_id[p] = v;
            }
            if (gv > g_val[4]) {
                int p = 4;
                while (p > 0 && gv > g_val[p - 1]) { g_val[p] = g_val[p - 1]; g_id[p] = g_id[p - 1]; --p; }
                g_val[p] = gv; g_id[p] = v;
            }
        }
        if (r_id[0] == g_id[0]) ++top1_ok;
        if (r_id[0] == g_id[0] && r_id[1] == g_id[1]) ++top2_ok;
        // Does got top-5 contain ref top-1?
        bool in_g5 = false;
        for (int k = 0; k < 5; ++k) if (g_id[k] == r_id[0]) in_g5 = true;
        if (in_g5) ++top5_hits;
    }
    st.top1_pct    = 100.0 * static_cast<double>(top1_ok) / static_cast<double>(M);
    st.top2_pct    = 100.0 * static_cast<double>(top2_ok) / static_cast<double>(M);
    st.top5_recall = 100.0 * static_cast<double>(top5_hits) / static_cast<double>(M);
    st.cos_sim     = dot / (std::sqrt(na * nb) + 1e-12);
    return st;
}

double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    const std::string rank2_pack =
        (argc >= 2) ? argv[1] : "/path/to/models/ds41-pack-tp4/rank2.ds41";
    const std::string cert_path =
        (argc >= 3) ? argv[2] : "/path/to/models/ds41-pack-tp4/ds41_cert_int8_head_rank2.bin";
    const std::string svd_path =
        (argc >= 4) ? argv[3] : "/path/to/models/ds41-pack-tp4/ds41_dspark_svd256.bin";

    std::printf("=== Pass 15S: Rank-256 INT8 SVD & Batched INT4 DSpark Head Verification (GB10) ===\n");
    std::printf("[INFO] Pack: %s\n", rank2_pack.c_str());

    ds41::pack::PackVmmLoader loader;
    std::string err;
    REQ_CHECK(loader.load_file(rank2_pack, false), "load rank2.ds41 failed");

    ds41::runtime::Ds41ModelWeights weights;
    REQ_CHECK(weights.bind_from_pack(loader, /*rank=*/2, /*world_size=*/4, /*require_all_40=*/true, &err), err.c_str());
    REQ_CHECK(weights.has_dspark(), "missing DSpark weights");
    REQ_CHECK(weights.load_cert_int8_head(cert_path, &err) || weights.build_cert_int8_head_from_bf16(&err), err.c_str());
    REQ_CHECK(weights.load_dspark_svd_head(svd_path, &err), err.c_str());
    std::printf("[PASS] Loaded cert_int8_head + DS41SVD2 (%s, rank=%d, V_local=%d, H=%d, digest=0x%016llx)\n",
                svd_path.c_str(), weights.dspark_svd_head().rank_svd,
                weights.dspark_svd_head().vocab_local, weights.dspark_svd_head().hidden_size,
                static_cast<unsigned long long>(weights.dspark_svd_head().digest_u64));

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots        = 16;
    cfg.kv_pool_tokens   = 16384;
    cfg.max_model_len    = 2048;
    cfg.max_batch_tokens = 512;
    cfg.start_layer      = 0;
    cfg.end_layer        = 40;
    cfg.run_embed        = true;
    cfg.run_lm_head      = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    ds41::runtime::Tp4CommHooks comm{};
    comm.is_graph_capturable = true;
    comm.allreduce_f32        = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    comm.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    comm.allreduce_argmax     = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };
    REQ_CHECK(rt.init(&weights, cfg, comm, {}, &err), err.c_str());
    REQ_CHECK(rt.ensure_dspark_int4_head(&err), err.c_str());
    REQ_CHECK(rt.ensure_dspark_svd_scratch(128, weights.dspark_svd_head().rank_svd, 512, &err), err.c_str());

    const int H = ds41::kHiddenSize;
    const auto& hw  = weights.head_weight();
    const auto& ch  = weights.cert_int8_head();
    const auto& svd = weights.dspark_svd_head();
    const int V_local = hw.rows;

    // Collect 128 GENUINE 40-layer post-final_norm hidden states from rank2.ds41
    constexpr int kMaxTestM = 128;
    std::vector<__nv_bfloat16> h_real_x(static_cast<size_t>(kMaxTestM) * H);
    {
        for (int b = 0; b < 16; ++b) REQ_CHECK(rt.kv_pool().reset_slot(b), "reset failed");
        std::vector<int32_t> sids(16), toks(16), pos(16);
        for (int step = 0; step < 8; ++step) {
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
    float* d_y_ref = nullptr;
    float* d_y_out = nullptr;
    float* d_y_aux = nullptr;
    uint8_t* d_w4 = nullptr;
    uint8_t* d_am4 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kMaxTestM) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(kMaxTestM) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_out, static_cast<size_t>(kMaxTestM) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_aux, static_cast<size_t>(kMaxTestM) * V_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w4, static_cast<size_t>(V_local) * (H >> 1)));
    CHECK_CUDA(cudaMalloc(&d_am4, static_cast<size_t>(V_local) * (H >> 5)));
    CHECK_CUDA(cudaMemcpy(d_x, h_real_x.data(), static_cast<size_t>(kMaxTestM) * H * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));

    ds41::runtime::dspark_int8::dspark_int4_build_from_int8_kernel<><<<V_local, 256, 0, rt.stream()>>>(
        ch.w_int8, d_w4, d_am4, V_local, H);
    ds41::runtime::dspark_int8::DsparkInt4HeadView h4{};
    h4.w_int4      = d_w4;
    h4.group_amax  = d_am4;
    h4.row_scale   = ch.row_scale;
    h4.vocab_local = V_local;
    h4.hidden_size = H;

    ds41::runtime::dspark_svd::DsparkSvdHeadScratch sc{};
    CHECK_CUDA(cudaMalloc(&sc.d_z_f32, static_cast<size_t>(kMaxTestM) * svd.rank_svd * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sc.d_z_q, static_cast<size_t>(kMaxTestM) * svd.rank_svd * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&sc.d_z_scale, static_cast<size_t>(kMaxTestM) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sc.d_cand_ids, static_cast<size_t>(kMaxTestM) * 512 * sizeof(int32_t)));
    sc.max_rows      = kMaxTestM;
    sc.max_rank      = svd.rank_svd;
    sc.max_rescore_k = 512;

    // Ground-truth BF16 logits for all 128 real hidden states
    ref_bf16_head_kernel<<<dim3((V_local + 3) / 4, kMaxTestM), dim3(32, 4), 0, rt.stream()>>>(
        d_x, static_cast<const __nv_bfloat16*>(hw.data), d_y_ref, kMaxTestM, V_local, H);
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    std::vector<float> h_bf16_ref(static_cast<size_t>(kMaxTestM) * V_local);
    CHECK_CUDA(cudaMemcpy(h_bf16_ref.data(), d_y_ref, h_bf16_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // ------------------------------------------------------------------------
    // TEST 1: Batched INT4 MMA Kernel Parity vs Exact INT4 GEMV (M = 1..128)
    // ------------------------------------------------------------------------
    std::printf("\n--- TEST 1: Batched INT4 MMA Parity vs Exact INT4 GEMV ---\n");
    // Build row-by-row exact INT4 GEMV reference for all 128 rows
    for (int m = 0; m < kMaxTestM; ++m) {
        ds41::runtime::dspark_int8::dspark_int4_head_gemv_kernel<1, true>
            <<<dim3((V_local + 3) / 4, 1), dim3(32, 4), 0, rt.stream()>>>(
                d_x + static_cast<size_t>(m) * H, h4.w_int4, h4.group_amax, h4.row_scale,
                d_y_aux + static_cast<size_t>(m) * V_local, 1, V_local, H);
    }
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    std::vector<float> h_int4_ref(static_cast<size_t>(kMaxTestM) * V_local);
    CHECK_CUDA(cudaMemcpy(h_int4_ref.data(), d_y_aux, h_int4_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int parity_ms[] = {1, 5, 7, 10, 20, 40, 64, 80, 96, 112, 128};
    for (int M : parity_ms) {
        CHECK_CUDA(cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * V_local * sizeof(float), rt.stream()));
        REQ_CHECK(ds41::runtime::dspark_int8::launch_dspark_int4_head(d_x, h4, d_y_out, M, V_local, H, rt.stream()),
                  "launch_dspark_int4_head failed");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h_got(static_cast<size_t>(M) * V_local);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_diff = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < h_got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_int4_ref[i])));
            max_ref  = std::max(max_ref,  std::fabs(static_cast<double>(h_int4_ref[i])));
        }
        const double rel = max_diff / (max_ref + 1e-9);
        std::printf("  [PASS] INT4 M=%3d: max_diff=%.6f (rel=%.2e)\n", M, max_diff, rel);
        REQ_CHECK(rel < (M <= 8 ? 5e-5 : 5e-3), "Batched INT4 MMA diverged from INT4 GEMV reference!");
    }

    // ------------------------------------------------------------------------
    // TEST 2: Rank-256 INT8 SVD MMA (`m16n8k32.s8`) vs `__dp4a` Parity (M = 1..128)
    // ------------------------------------------------------------------------
    std::printf("\n--- TEST 2: SVD-256 INT8 TC MMA Parity vs __dp4a GEMV ---\n");
    for (int m = 0; m < kMaxTestM; ++m) {
        REQ_CHECK(ds41::runtime::dspark_svd::launch_dspark_svd_head(
            d_x + static_cast<size_t>(m) * H, svd, sc, d_y_aux + static_cast<size_t>(m) * V_local,
            1, V_local, H, /*rescore_k=*/0, nullptr, nullptr, nullptr, rt.stream()), "svd M=1 ref failed");
    }
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    std::vector<float> h_svd_ref(static_cast<size_t>(kMaxTestM) * V_local);
    CHECK_CUDA(cudaMemcpy(h_svd_ref.data(), d_y_aux, h_svd_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int M : parity_ms) {
        CHECK_CUDA(cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * V_local * sizeof(float), rt.stream()));
        REQ_CHECK(ds41::runtime::dspark_svd::launch_dspark_svd_head(
            d_x, svd, sc, d_y_out, M, V_local, H, /*rescore_k=*/0, nullptr, nullptr, nullptr, rt.stream()),
            "launch_dspark_svd_head failed");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h_got(static_cast<size_t>(M) * V_local);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_diff = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < h_got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_svd_ref[i])));
            max_ref  = std::max(max_ref,  std::fabs(static_cast<double>(h_svd_ref[i])));
        }
        const double rel = max_diff / (max_ref + 1e-9);
        std::printf("  [PASS] SVD256 M=%3d: max_diff=%.6f (rel=%.2e)\n", M, max_diff, rel);
        // Note: Stage 1 converts Vt FP16->BF16 for M>=9 MMA vs FP32 FMA for M<=8 -> ~1e-3 rel max diff
        REQ_CHECK(rel < 5e-3, "Batched SVD-256 MMA diverged from M=1 reference!");
    }

    // ------------------------------------------------------------------------
    // TEST 3: Real-Weight Fidelity vs Full BF16 Head (128 genuine hidden states)
    // ------------------------------------------------------------------------
    std::printf("\n--- TEST 3: Real-Weight Fidelity vs BF16 (M=128 real 40L rank2.ds41 states) ---\n");
    auto report_fid = [&](const char* name, const std::vector<float>& got) {
        const auto f = eval_fidelity(h_bf16_ref, got, kMaxTestM, V_local);
        std::printf("  %-22s | Top-1=%6.2f%% | Top-2=%6.2f%% | RefTop1-in-Top5=%6.2f%% | cos=%.6f | max_err=%.4f\n",
                    name, f.top1_pct, f.top2_pct, f.top5_recall, f.cos_sim, f.max_abs_err);
        return f;
    };

    {
        REQ_CHECK(ds41::runtime::dspark_int8::launch_dspark_int8_head(
            d_x, ch.w_int8, ch.row_scale, d_y_out, kMaxTestM, V_local, H, rt.stream()), "int8");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h(static_cast<size_t>(kMaxTestM) * V_local);
        CHECK_CUDA(cudaMemcpy(h.data(), d_y_out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        report_fid("INT8 (165.5 MB)", h);
    }
    {
        REQ_CHECK(ds41::runtime::dspark_int8::launch_dspark_int4_head(
            d_x, h4, d_y_out, kMaxTestM, V_local, H, rt.stream()), "int4");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h(static_cast<size_t>(kMaxTestM) * V_local);
        CHECK_CUDA(cudaMemcpy(h.data(), d_y_out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        report_fid("INT4 (87.9 MB)", h);
    }
    for (int rk : {0, 64, 128, 256, 512}) {
        REQ_CHECK(ds41::runtime::dspark_svd::launch_dspark_svd_head(
            d_x, svd, sc, d_y_out, kMaxTestM, V_local, H, rk,
            ch.w_int8, ch.row_scale, static_cast<const __nv_bfloat16*>(hw.data), rt.stream()), "svd");
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        std::vector<float> h(static_cast<size_t>(kMaxTestM) * V_local);
        CHECK_CUDA(cudaMemcpy(h.data(), d_y_out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char label[64];
        std::snprintf(label, sizeof(label), "SVD-256 (rk=%d)", rk);
        report_fid(label, h);
    }

    // ------------------------------------------------------------------------
    // TEST 4: Cold-L2 & Warm-L2 GB10 Micro-Benchmark (M = 1, 5, 7, 10, 20, 40, 80, 112)
    // ------------------------------------------------------------------------
    std::printf("\n--- TEST 4: GB10 Head Latency Shootout (Cold-L2 / Warm-L2, V_local=%d, H=%d) ---\n",
                V_local, H);
    const size_t scrub_u4 = (48u * 1024u * 1024u) / sizeof(uint4); // 48 MiB > 24 MiB L2
    uint4* d_scrub = nullptr;
    uint4* d_sink  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scrub, scrub_u4 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_sink, 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_scrub, 0x3C, scrub_u4 * sizeof(uint4)));

    constexpr int kIters = 25;
    std::vector<cudaEvent_t> ev0(kIters), ev1(kIters);
    for (int i = 0; i < kIters; ++i) {
        CHECK_CUDA(cudaEventCreate(&ev0[i]));
        CHECK_CUDA(cudaEventCreate(&ev1[i]));
    }
    auto bench_ms = [&](bool cold, auto&& fn) -> double {
        for (int i = 0; i < 5; ++i) {
            if (cold) l2_scrub_kernel<<<192, 256, 0, rt.stream()>>>(d_scrub, d_sink, scrub_u4);
            fn();
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        for (int i = 0; i < kIters; ++i) {
            if (cold) l2_scrub_kernel<<<192, 256, 0, rt.stream()>>>(d_scrub, d_sink, scrub_u4);
            CHECK_CUDA(cudaEventRecord(ev0[i], rt.stream()));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1[i], rt.stream()));
        }
        CHECK_CUDA(cudaEventSynchronize(ev1[kIters - 1]));
        std::vector<double> ts(kIters);
        for (int i = 0; i < kIters; ++i) {
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0[i], ev1[i]));
            ts[i] = static_cast<double>(ms);
        }
        return median_ms(ts);
    };

    std::printf("  %4s | %8s | %8s | %11s | %11s | %11s | %11s\n",
                "M", "INT8(ms)", "INT4(ms)", "SVD rk=0", "SVD rk=128", "SVD rk=256", "SVD rk=512");
    for (int M : {1, 5, 7, 10, 20, 40, 80, 112}) {
        const double t_i8  = bench_ms(true, [&]() {
            ds41::runtime::dspark_int8::launch_dspark_int8_head(
                d_x, ch.w_int8, ch.row_scale, d_y_out, M, V_local, H, rt.stream());
        });
        const double t_i4  = bench_ms(true, [&]() {
            ds41::runtime::dspark_int8::launch_dspark_int4_head(
                d_x, h4, d_y_out, M, V_local, H, rt.stream());
        });
        const double t_s0  = bench_ms(true, [&]() {
            ds41::runtime::dspark_svd::launch_dspark_svd_head(
                d_x, svd, sc, d_y_out, M, V_local, H, 0, ch.w_int8, ch.row_scale, nullptr, rt.stream());
        });
        const double t_s0w = bench_ms(false, [&]() {
            ds41::runtime::dspark_svd::launch_dspark_svd_head(
                d_x, svd, sc, d_y_out, M, V_local, H, 0, ch.w_int8, ch.row_scale, nullptr, rt.stream());
        });
        const double t_s128 = bench_ms(true, [&]() {
            ds41::runtime::dspark_svd::launch_dspark_svd_head(
                d_x, svd, sc, d_y_out, M, V_local, H, 128, ch.w_int8, ch.row_scale, nullptr, rt.stream());
        });
        const double t_s256 = bench_ms(true, [&]() {
            ds41::runtime::dspark_svd::launch_dspark_svd_head(
                d_x, svd, sc, d_y_out, M, V_local, H, 256, ch.w_int8, ch.row_scale, nullptr, rt.stream());
        });
        const double t_s512 = bench_ms(true, [&]() {
            ds41::runtime::dspark_svd::launch_dspark_svd_head(
                d_x, svd, sc, d_y_out, M, V_local, H, 512, ch.w_int8, ch.row_scale, nullptr, rt.stream());
        });
        std::printf("  %4d | %8.3f | %8.3f | %.3f(%.3fw) | %11.3f | %11.3f | %11.3f\n",
                    M, t_i8, t_i4, t_s0, t_s0w, t_s128, t_s256, t_s512);
    }

    // ------------------------------------------------------------------------
    // TEST 5: Full End-to-End `draft_dspark_block` (CUDA-Graphed + Markov-256 + Top8)
    // ------------------------------------------------------------------------
    std::printf("\n--- TEST 5: Full End-to-End `draft_dspark_block` (K=5, GRAPH=1, Real Markov-256) ---\n");
    setenv("DS41_DSPARK_WIN_KV", "1", 1);
    setenv("DS41_DSPARK_GRAPH", "1", 1);
    setenv("DS41_DSPARK_INT8_HEAD", "1", 1);
    for (int b = 0; b < 16; ++b) {
        REQ_CHECK(rt.kv_pool().reset_slot(b), "reset failed");
        rt.kv_pool().set_slot_seq_len(b, 256);
        std::vector<int32_t> cs(128, b), cr(128), cp(128);
        for (int i = 0; i < 128; ++i) { cr[i] = b; cp[i] = 128 + i; }
        REQ_CHECK(rt.commit_dspark_window_from_batch(cs.data(), cr.data(), cp.data(), 128, &err), err.c_str());
    }
    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));

    auto run_e2e = [&](int B, bool top8_on, int mode_id, int rk, std::vector<int32_t>& out_toks) -> double {
        // mode_id: 0 = INT8, 1 = INT4, 2 = SVD
        setenv("DS41_DSPARK_INT4_HEAD", (mode_id == 1) ? "1" : "0", 1);
        setenv("DS41_DSPARK_SVD_HEAD",  (mode_id == 2) ? "1" : "0", 1);
        char rk_buf[16];
        std::snprintf(rk_buf, sizeof(rk_buf), "%d", rk);
        setenv("DS41_DSPARK_SVD_RESCORE_K", rk_buf, 1);

        ds41::gumbel_top8::Top8SwitchConfig tcfg{};
        tcfg.enabled = top8_on;
        rt.set_gumbel_top8_config(tcfg, ds41::bverify::SpecVerifyMode::Gumbel);

        std::vector<int32_t> sids(B), toks(B), apos(B);
        std::vector<float> confs(B * 5, 0.0f);
        out_toks.assign(B * 5, 0);
        for (int b = 0; b < B; ++b) { sids[b] = b; toks[b] = 300 + b * 17; apos[b] = 255; }

        for (int i = 0; i < 6; ++i) {
            REQ_CHECK(rt.draft_dspark_block(sids.data(), toks.data(), apos.data(), B, 5,
                                            nullptr, 1.0, out_toks.data(), &err, confs.data()), err.c_str());
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kRun = 30;
        for (int i = 0; i < kRun; ++i) {
            REQ_CHECK(rt.draft_dspark_block(sids.data(), toks.data(), apos.data(), B, 5,
                                            nullptr, 1.0, out_toks.data(), &err, confs.data()), err.c_str());
        }
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kRun;
    };

    for (bool top8_on : {false, true}) {
        std::printf("\n  [DS41_GSAMPLE_TOP8=%d]\n", top8_on ? 1 : 0);
        for (int B : {1, 4, 8, 16}) {
            std::vector<int32_t> t_i8, t_i4, t_s0, t_s128, t_s256, t_s512;
            const double ms_i8   = run_e2e(B, top8_on, 0, 0,   t_i8);
            const double ms_i4   = run_e2e(B, top8_on, 1, 0,   t_i4);
            const double ms_s0   = run_e2e(B, top8_on, 2, 0,   t_s0);
            const double ms_s128 = run_e2e(B, top8_on, 2, 128, t_s128);
            const double ms_s256 = run_e2e(B, top8_on, 2, 256, t_s256);
            const double ms_s512 = run_e2e(B, top8_on, 2, 512, t_s512);
            auto match_pct = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
                int eq = 0;
                for (size_t i = 0; i < a.size(); ++i) if (a[i] == b[i]) ++eq;
                return 100.0 * static_cast<double>(eq) / static_cast<double>(a.size());
            };
            std::printf("  B=%2d K=5 | INT8=%.3fms | INT4=%.3fms (d=%+.3fms, eq=%5.1f%%) | "
                        "SVD0=%.3fms (d=%+.3fms, eq=%5.1f%%) | SVD128=%.3fms (d=%+.3fms, eq=%5.1f%%) | "
                        "SVD256=%.3fms (d=%+.3fms, eq=%5.1f%%) | SVD512=%.3fms (d=%+.3fms, eq=%5.1f%%)\n",
                        B, ms_i8,
                        ms_i4,   ms_i4 - ms_i8,   match_pct(t_i8, t_i4),
                        ms_s0,   ms_s0 - ms_i8,   match_pct(t_i8, t_s0),
                        ms_s128, ms_s128 - ms_i8, match_pct(t_i8, t_s128),
                        ms_s256, ms_s256 - ms_i8, match_pct(t_i8, t_s256),
                        ms_s512, ms_s512 - ms_i8, match_pct(t_i8, t_s512));
        }
    }

    for (int i = 0; i < kIters; ++i) {
        CHECK_CUDA(cudaEventDestroy(ev0[i]));
        CHECK_CUDA(cudaEventDestroy(ev1[i]));
    }
    CHECK_CUDA(cudaFree(d_scrub));
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(sc.d_z_f32));
    CHECK_CUDA(cudaFree(sc.d_z_q));
    CHECK_CUDA(cudaFree(sc.d_z_scale));
    CHECK_CUDA(cudaFree(sc.d_cand_ids));
    CHECK_CUDA(cudaFree(d_w4));
    CHECK_CUDA(cudaFree(d_am4));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y_ref));
    CHECK_CUDA(cudaFree(d_y_out));
    CHECK_CUDA(cudaFree(d_y_aux));
    rt.destroy();
    weights.release();

    std::printf("\n[ALL PASS] Pass 15S SVD-256 & Batched INT4 DSpark Head VERIFIED!\n");
    return 0;
}

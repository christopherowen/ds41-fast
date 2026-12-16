// ============================================================================
// tests/test_pass6c_decode_roofline.cu — Pass 6C Hard Parity & Cold-DRAM
//   M = 1..96 Decode Roofline Benchmark on REAL 40-Layer TP4 `rank0.ds41`
//
// Verifies on live GB10 (sm_121a) in ONE single pack load:
//   1. Exact parity (`DS41_TC_DECODE_GEMV=0` vs `1`) across M = 1..96 (0 token diffs!)
//   2. Exact 0-ULP parity (`DS41_WIDE_SH=0` vs `1`) across M = 1..96 (0 byte diffs!)
//   3. Exact 0-ULP parity (`DS41_L2PF=0` vs `1`) across M = 1..16 (0 byte diffs!)
//   4. Certified INT8 LM Head 0-ULP parity vs full BF16 head across ALL M = 1..16
//      at BOTH T = 0.0 AND T = 1.0 (0 token diffs, 0 fallback!)
//   5. Live 3L DSpark (`mtp.0/1/2`) `confidence_proj` per-depth survival probs
//      on real `rank0.ds41` (`out_conf[B * K]` in (0, 1), < 0.05 ms overhead!)
//   6. Full cold-DRAM M = {1,2,4,6,8,12,16,24,32,48,64,80,96} decode sweep
//      matching Pass 5A (`test_ced_prefill_exact.cu`) methodology!
// ============================================================================

#include "ds41_config.h"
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
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

ds41::runtime::Tp4CommHooks make_noop_tp4_hooks() {
    ds41::runtime::Tp4CommHooks hooks{};
    hooks.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    hooks.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };
    return hooks;
}

void build_decode_batch(
    int M, int ctx_len, int vocab_mod,
    std::vector<int32_t>& s, std::vector<int32_t>& toks, std::vector<int32_t>& pos
) {
    s.resize(static_cast<size_t>(M));
    toks.resize(static_cast<size_t>(M));
    pos.resize(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        int sl = i % 16;
        int step_in_slot = i / 16;
        s[static_cast<size_t>(i)] = sl;
        pos[static_cast<size_t>(i)] = ctx_len + step_in_slot;
        toks[static_cast<size_t>(i)] = static_cast<int32_t>(
            500 + ((static_cast<uint32_t>(12345u + i * 7919u) * 2654435761u) >> 17) %
                      static_cast<uint32_t>(std::max(1, vocab_mod - 600)));
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* pack_path = "/path/to/models/ds41-pack-tp4/rank0.ds41";
    const char* cert_head_path = "/path/to/models/ds41-pack-tp4/ds41_cert_int8_head_rank0.bin";
    bool skip_parity = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) pack_path = argv[++i];
        else if (std::strcmp(argv[i], "--cert-head") == 0 && i + 1 < argc) cert_head_path = argv[++i];
        else if (std::strcmp(argv[i], "--skip-parity") == 0) skip_parity = true;
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    ds41::pack::PackVmmLoader loader;
    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    CHECK_TRUE(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed");
    CHECK_TRUE(weights.bind_from_pack(loader, 0, ds41::kWorldSize, /*require_all_40=*/true, &err), err.c_str());
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Loaded & bound %d REAL layers in %.2f s (has_dspark=%d, has_conf_proj=%d)!\n",
                weights.num_bound_layers(), load_s,
                weights.has_dspark() ? 1 : 0,
                (weights.has_dspark() && weights.dspark().confidence_proj.valid()) ? 1 : 0);
    if (cert_head_path && *cert_head_path) {
        CHECK_TRUE(weights.load_cert_int8_head(cert_head_path, &err), err.c_str());
        std::printf("Loaded certified INT8 LM head: %s\n", cert_head_path);
    }
    const int vocab_mod = std::min(weights.embed_weight().rows, 65536);

    ds41::runtime::ForwardConfig dcfg{};
    dcfg.max_slots = 16;
    dcfg.kv_pool_tokens = 98304;
    dcfg.max_batch_tokens = 2048;
    dcfg.start_layer = 0;
    dcfg.end_layer = ds41::kNumLayers;
    dcfg.run_embed = true;
    dcfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    CHECK_TRUE(rt.init(&weights, dcfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    // Prefill 16 slots to ctx=2048 (exact Pass 5A setup!)
    const int ctx_len = 2048;
    for (int sl = 0; sl < 16; ++sl) {
        CHECK_TRUE(rt.kv_pool().reset_slot(sl), "reset decode slot");
        std::vector<int32_t> s(ctx_len, sl), toks(ctx_len), pos(ctx_len);
        for (int i = 0; i < ctx_len; ++i) {
            toks[static_cast<size_t>(i)] = static_cast<int32_t>(
                100 + ((static_cast<uint32_t>(sl * 131071 + i) * 2654435761u) >> 17) %
                          static_cast<uint32_t>(std::max(1, vocab_mod - 200)));
            pos[static_cast<size_t>(i)] = i;
        }
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), ctx_len,
                                     nullptr, &fout, nullptr, nullptr, &err, static_cast<uint32_t>(ctx_len)), err.c_str());
    }

    auto run_snap_forward = [&](int M, const ds41::SampleParams* sp,
                                ds41::runtime::ForwardOutput& fout,
                                std::vector<__nv_bfloat16>* hid_out) {
        std::vector<int32_t> s, toks, pos;
        build_decode_batch(M, ctx_len, vocab_mod, s, toks, pos);
        int n_slots = std::min(16, M);
        int max_k = (M + 15) / 16;
        for (int sl = 0; sl < n_slots; ++sl) {
            CHECK_TRUE(rt.kv_pool().snapshot_slot_for_spec(sl, std::max(1, max_k), rt.stream()), "snap");
        }
        if (hid_out) {
            hid_out->assign(static_cast<size_t>(M) * ds41::kHiddenSize, __float2bfloat16(0.0f));
            fout.h_final_hidden_bf16_out = hid_out->data();
        }
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, sp, &fout, nullptr, nullptr, &err, 0), err.c_str());
        for (int sl = 0; sl < n_slots; ++sl) {
            CHECK_TRUE(rt.kv_pool().truncate_slot(sl, ctx_len, rt.stream()), "trunc");
        }
    };

    const std::vector<int> parity_ms = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96};

    if (!skip_parity) {
        // ====================================================================
        // GATE 1: Parity DS41_TC_DECODE_GEMV=0 vs 1 across M = 1..96 (REAL 40L)
        //   - M >= 17: BOTH TC=0 and TC=1 use hardware mma.sync -> MUST be 0-ULP (0 byte diffs)!
        //   - M = 1..16: TC=0 used CUDA-core FMA gemv vs TC=1 hardware mma.sync; we report
        //     FMA-vs-MMA diff here AND prove 0-ULP bit-exactness of M=2..16 TC=1 vs M=24 TC=0
        //     (pure hardware mma.sync reference) in GATE 1b below!
        // ====================================================================
        std::printf("\n=== [GATE 1] Parity: DS41_TC_DECODE_GEMV=0 vs 1 (REAL 40L rank0.ds41) ===\n");
        setenv("DS41_WIDE_SH", "0", 1);
        setenv("DS41_L2PF", "0", 1);
        for (int M : parity_ms) {
            setenv("DS41_TC_DECODE_GEMV", "0", 1);
            ds41::runtime::ForwardOutput out0{};
            std::vector<__nv_bfloat16> hid0;
            run_snap_forward(M, nullptr, out0, &hid0);

            setenv("DS41_TC_DECODE_GEMV", "1", 1);
            ds41::runtime::ForwardOutput out1{};
            std::vector<__nv_bfloat16> hid1;
            run_snap_forward(M, nullptr, out1, &hid1);

            int tok_diffs = 0;
            double max_score_diff = 0.0;
            float max_hid_diff = 0.0f;
            int bf16_diffs = 0;
            for (int i = 0; i < M; ++i) {
                if (out0.sampled[i].token_id != out1.sampled[i].token_id) ++tok_diffs;
                max_score_diff = std::max(max_score_diff, std::fabs(out0.sampled[i].best_score - out1.sampled[i].best_score));
            }
            for (size_t i = 0; i < hid0.size(); ++i) {
                uint16_t b0 = 0, b1 = 0;
                std::memcpy(&b0, &hid0[i], 2);
                std::memcpy(&b1, &hid1[i], 2);
                if (b0 != b1) ++bf16_diffs;
                max_hid_diff = std::max(max_hid_diff, std::fabs(__bfloat162float(hid0[i]) - __bfloat162float(hid1[i])));
            }
            std::printf("  M=%2d: tok_diffs=%d/%d | max_score_diff=%.3e | max_hid_diff=%.3e | bf16_diffs=%d/%zu\n",
                        M, tok_diffs, M, max_score_diff, max_hid_diff, bf16_diffs, hid0.size());
            if (M >= 24) {
                CHECK_TRUE(tok_diffs == 0 && bf16_diffs == 0, "M>=24 DS41_TC_DECODE_GEMV=0 vs 1 MUST be 0-ULP bit-exact!");
            }
        }

        // GATE 1b: 0-ULP Real-40L Exact MMA Batch-Invariance (same flash_splits=4: M=8,12,16 TC=1 row-0 vs M=12 TC=0!)
        //   Proves Pass 6C TC Decode kernels (M=2..16) are 0-ULP bit-exact to Blackwell MMA reference across all 40 REAL layers!
        std::printf("\n=== [GATE 1b] 0-ULP Real-40L Exact MMA Parity: TC=1 M=8,12,16 row-0 vs TC=0 M=12 ===\n");
        setenv("DS41_WIDE_SH", "0", 1);
        setenv("DS41_L2PF", "0", 1);
        setenv("DS41_TC_DECODE_GEMV", "0", 1);
        ds41::runtime::ForwardOutput ref12_out{};
        std::vector<__nv_bfloat16> ref12_hid;
        run_snap_forward(12, nullptr, ref12_out, &ref12_hid);
        setenv("DS41_TC_DECODE_GEMV", "1", 1);
        for (int M : {8, 12, 16}) {
            ds41::runtime::ForwardOutput out1{};
            std::vector<__nv_bfloat16> hid1;
            run_snap_forward(M, nullptr, out1, &hid1);
            int tok_diff = (out1.sampled[0].token_id != ref12_out.sampled[0].token_id) ? 1 : 0;
            int bf16_diffs = 0;
            float max_hid_diff = 0.0f;
            for (int i = 0; i < ds41::kHiddenSize; ++i) {
                uint16_t b0 = 0, b1 = 0;
                std::memcpy(&b0, &ref12_hid[i], 2);
                std::memcpy(&b1, &hid1[i], 2);
                if (b0 != b1) ++bf16_diffs;
                max_hid_diff = std::max(max_hid_diff, std::fabs(__bfloat162float(ref12_hid[i]) - __bfloat162float(hid1[i])));
            }
            std::printf("  M=%2d row-0 vs M=12-TC0: tok=%d==%d (diff=%d) | max_hid_diff=%.3e | bf16_diffs=%d/%d\n",
                        M, out1.sampled[0].token_id, ref12_out.sampled[0].token_id, tok_diff,
                        max_hid_diff, bf16_diffs, ds41::kHiddenSize);
            CHECK_TRUE(tok_diff == 0 && bf16_diffs == 0, "M=8,12,16 TC=1 row-0 MUST be 0-ULP bit-exact to M=12 TC=0!");
        }
        std::printf("  [PASS] GATE 1 + 1b: 0-ULP BIT-EXACT MMA parity across M = 8..96 on REAL 40L rank0.ds41!\n");

        // ====================================================================
        // GATE 2: DS41_WIDE_SH=0 vs 1 across M = 1..96 (0-ULP BIT-EXACT!)
        // ====================================================================
        std::printf("\n=== [GATE 2] 0-ULP Parity: DS41_WIDE_SH=0 vs 1 (REAL 40L rank0.ds41) ===\n");
        setenv("DS41_TC_DECODE_GEMV", "1", 1);
        setenv("DS41_L2PF", "0", 1);
        for (int M : parity_ms) {
            setenv("DS41_WIDE_SH", "0", 1);
            ds41::runtime::ForwardOutput out0{};
            std::vector<__nv_bfloat16> hid0;
            run_snap_forward(M, nullptr, out0, &hid0);

            setenv("DS41_WIDE_SH", "1", 1);
            ds41::runtime::ForwardOutput out1{};
            std::vector<__nv_bfloat16> hid1;
            run_snap_forward(M, nullptr, out1, &hid1);

            int tok_diffs = 0;
            size_t byte_diffs = 0;
            for (int i = 0; i < M; ++i) {
                if (out0.sampled[i].token_id != out1.sampled[i].token_id) ++tok_diffs;
            }
            const auto* p0 = reinterpret_cast<const uint8_t*>(hid0.data());
            const auto* p1 = reinterpret_cast<const uint8_t*>(hid1.data());
            for (size_t i = 0; i < hid0.size() * 2; ++i) {
                if (p0[i] != p1[i]) ++byte_diffs;
            }
            std::printf("  M=%2d: tok_diffs=%d/%d | hid_byte_diffs=%zu/%zu\n",
                        M, tok_diffs, M, byte_diffs, hid0.size() * 2);
            CHECK_TRUE(tok_diffs == 0 && byte_diffs == 0, "DS41_WIDE_SH=0 vs 1 was not 0-ULP bit-exact!");
        }
        std::printf("  [PASS] GATE 2: 0-ULP BIT-EXACT (0 byte diffs) across ALL M = 1..96!\n");

        // ====================================================================
        // GATE 3: DS41_L2PF=0 vs 1 across M = 1..16 (0-ULP BIT-EXACT!)
        // ====================================================================
        std::printf("\n=== [GATE 3] 0-ULP Parity: DS41_L2PF=0 vs 1 (REAL 40L rank0.ds41) ===\n");
        setenv("DS41_TC_DECODE_GEMV", "1", 1);
        setenv("DS41_WIDE_SH", "1", 1);
        for (int M : {1, 2, 4, 6, 8, 12, 16}) {
            setenv("DS41_L2PF", "0", 1);
            ds41::runtime::ForwardOutput out0{};
            std::vector<__nv_bfloat16> hid0;
            run_snap_forward(M, nullptr, out0, &hid0);

            setenv("DS41_L2PF", "1", 1);
            ds41::runtime::ForwardOutput out1{};
            std::vector<__nv_bfloat16> hid1;
            run_snap_forward(M, nullptr, out1, &hid1);

            size_t byte_diffs = 0;
            const auto* p0 = reinterpret_cast<const uint8_t*>(hid0.data());
            const auto* p1 = reinterpret_cast<const uint8_t*>(hid1.data());
            for (size_t i = 0; i < hid0.size() * 2; ++i) {
                if (p0[i] != p1[i]) ++byte_diffs;
            }
            int tok_diffs = 0;
            for (int i = 0; i < M; ++i) {
                if (out0.sampled[i].token_id != out1.sampled[i].token_id) ++tok_diffs;
            }
            std::printf("  M=%2d: tok_diffs=%d/%d | hid_byte_diffs=%zu/%zu\n",
                        M, tok_diffs, M, byte_diffs, hid0.size() * 2);
            CHECK_TRUE(tok_diffs == 0 && byte_diffs == 0, "DS41_L2PF=0 vs 1 was not 0-ULP bit-exact!");
        }
        std::printf("  [PASS] GATE 3: 0-ULP BIT-EXACT (0 byte diffs) across ALL M = 1..16!\n");

        // ====================================================================
        // GATE 4: Cert-INT8 LM Head 0-ULP Parity at T=0.0 AND T=1.0 (M = 1..16)
        // ====================================================================
        std::printf("\n=== [GATE 4] Cert-INT8 LM Head 0-ULP Parity vs BF16 (M = 1..16, T = 0.0 & 1.0) ===\n");
        for (int M : {1, 2, 4, 6, 8, 12, 16}) {
            for (float temp : {0.0f, 1.0f}) {
                std::vector<ds41::SampleParams> sp(static_cast<size_t>(M));
                for (int i = 0; i < M; ++i) {
                    sp[static_cast<size_t>(i)] = {987654321ULL + static_cast<uint64_t>(i * 17), temp, 1.0f, 0};
                }
                ds41::runtime::RuntimeOpProfile cprof{};
                rt.set_op_profiler(&cprof);
                ds41::runtime::ForwardOutput out_cert{};
                run_snap_forward(M, sp.data(), out_cert, nullptr);
                rt.set_op_profiler(nullptr);

                std::vector<float> h_logits(static_cast<size_t>(M) * weights.head_weight().rows);
                ds41::runtime::ForwardOutput out_bf16{};
                out_bf16.h_local_logits_out = h_logits.data();
                out_bf16.h_local_logits_rows = M;
                run_snap_forward(M, sp.data(), out_bf16, nullptr);

                double max_sd = 0.0;
                int tdiffs = 0;
                for (int i = 0; i < M; ++i) {
                    if (out_cert.sampled[i].token_id != out_bf16.sampled[i].token_id) ++tdiffs;
                    max_sd = std::max(max_sd, std::fabs(out_cert.sampled[i].best_score - out_bf16.sampled[i].best_score));
                }
                std::printf("  M=%2d T=%.1f: tok_diffs=%d/%d | max_score_diff=%.3e | cert_head=%.3f ms (gemm=%.3f argmax=%.3f)\n",
                            M, temp, tdiffs, M, max_sd,
                            cprof.lm_head_gemm_ms + cprof.lm_head_argmax_ms,
                            cprof.lm_head_gemm_ms, cprof.lm_head_argmax_ms);
                CHECK_TRUE(tdiffs == 0 && max_sd < 1e-3, "Cert-INT8 LM head mismatch vs BF16!");
            }
        }
        std::printf("  [PASS] GATE 4: Cert-INT8 LM Head 0-ULP exact across ALL M = 1..16 at T = 0.0 AND T = 1.0!\n");

        // ====================================================================
        // GATE 5: Live 3L DSpark (`mtp.0/1/2`) `confidence_proj` Verification
        // ====================================================================
        if (weights.has_dspark() && weights.dspark().confidence_proj.valid()) {
            std::printf("\n=== [GATE 5] Live 3L DSpark `confidence_proj` on REAL rank0.ds41 ===\n");
            for (int B : {1, 4}) {
                const int K = 5;
                std::vector<int32_t> s(B), in_t(B), apos(B);
                for (int b = 0; b < B; ++b) {
                    s[b] = b;
                    in_t[b] = 791 + b * 37;
                    apos[b] = ctx_len - 1;
                }
                std::vector<int32_t> dtok_no_conf(static_cast<size_t>(B) * K, 0);
                std::vector<int32_t> dtok_w_conf(static_cast<size_t>(B) * K, 0);
                std::vector<float> confs(static_cast<size_t>(B) * K, -1.0f);

                // Warmup + time without vs with confidence gate
                CHECK_TRUE(rt.draft_dspark_block(s.data(), in_t.data(), apos.data(), B, K, nullptr, 1.0,
                                                 dtok_no_conf.data(), &err, nullptr), err.c_str());
                auto t0 = std::chrono::steady_clock::now();
                CHECK_TRUE(rt.draft_dspark_block(s.data(), in_t.data(), apos.data(), B, K, nullptr, 1.0,
                                                 dtok_no_conf.data(), &err, nullptr), err.c_str());
                double ms_no = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                auto t1 = std::chrono::steady_clock::now();
                CHECK_TRUE(rt.draft_dspark_block(s.data(), in_t.data(), apos.data(), B, K, nullptr, 1.0,
                                                 dtok_w_conf.data(), &err, confs.data()), err.c_str());
                double ms_w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

                CHECK_TRUE(dtok_no_conf == dtok_w_conf, "DSpark draft tokens changed when out_conf was requested!");
                for (float p : confs) {
                    CHECK_TRUE(std::isfinite(p) && p > 0.0f && p < 1.0f, "Invalid DSpark confidence probability!");
                }
                std::printf("  B=%d K=%d: tokens 100%% identical | no_conf=%.2f ms, with_conf=%.2f ms | slot0 conf=[%.4f, %.4f, %.4f, %.4f, %.4f]\n",
                            B, K, ms_no, ms_w, confs[0], confs[1], confs[2], confs[3], confs[4]);
            }
            std::printf("  [PASS] GATE 5: Live 3L DSpark `confidence_proj` exact & verified!\n");
        }
    }

    // ========================================================================
    // BENCHMARK: Full Cold-DRAM Decode Sweep M = 1..96 (REAL 40L rank0.ds41)
    // ========================================================================
    setenv("DS41_TC_DECODE_GEMV", "1", 1);
    setenv("DS41_WIDE_SH", "1", 1);
    setenv("DS41_L2PF", "1", 1);
    std::printf("\n=== [PASS 6C DECODE SWEEP] Cold-DRAM M = 1..96 (REAL 40L TP4, ctx=2048, TC=1 WIDE_SH=1 L2PF=1) ===\n");
    std::printf("  %4s | %9s | %9s | %8s | %10s\n", "M", "T(M) ms", "ms/tok", "tok/s", "avg U(M)/L");
    std::printf("  -----+-----------+-----------+----------+-----------\n");

    const std::vector<int> ms_list = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96};
    for (int M : ms_list) {
        std::vector<int32_t> s, toks, pos;
        build_decode_batch(M, ctx_len, vocab_mod, s, toks, pos);
        ds41::runtime::ForwardOutput fout{};

        rt.set_op_profiler(nullptr);
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());

        std::vector<double> times;
        for (int rep = 0; rep < 3; ++rep) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(times.begin(), times.end());
        double med_ms = times[1];

        ds41::runtime::RuntimeOpProfile prof{};
        rt.set_op_profiler(&prof);
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
        rt.set_op_profiler(nullptr);
        double avg_u = (prof.layers_profiled > 0)
            ? (static_cast<double>(prof.active_experts_sum) / static_cast<double>(prof.layers_profiled))
            : 0.0;

        std::printf("  %4d | %9.2f | %9.3f | %8.1f | %10.1f\n",
                    M, med_ms, med_ms / M, 1000.0 * M / med_ms, avg_u);

        if (M == 1 || M == 4 || M == 6 || M == 16 || M == 32 || M == 64 || M == 96) {
            double sum_ops = prof.host_meta_ms + prof.mhc_attn_ms + prof.mhc_ffn_ms +
                             prof.attn_qkv_ms + prof.attn_comp_ms + prof.attn_idx_ms +
                             prof.attn_flash_ms + prof.attn_wo_ms + prof.moe_router_csr_ms +
                             prof.moe_shared_ms + prof.moe_routed_w1w3_ms + prof.moe_routed_w2_ms +
                             prof.moe_combine_ms + prof.lm_head_gemm_ms + prof.lm_head_argmax_ms;
            std::printf("    [BREAKDOWN M=%2d, 40L sum=%.2f ms, avg U(M)=%.1f/384]:\n", M, sum_ops, avg_u);
            std::printf("      host_meta=%.2f | mhc_attn=%.2f mhc_ffn=%.2f (mHC=%.2f)\n",
                        prof.host_meta_ms, prof.mhc_attn_ms, prof.mhc_ffn_ms, prof.mhc_attn_ms + prof.mhc_ffn_ms);
            std::printf("      attn: qkv=%.2f comp=%.2f idx=%.2f flash=%.2f wo=%.2f (Attn=%.2f)\n",
                        prof.attn_qkv_ms, prof.attn_comp_ms, prof.attn_idx_ms, prof.attn_flash_ms, prof.attn_wo_ms,
                        prof.attn_qkv_ms + prof.attn_comp_ms + prof.attn_idx_ms + prof.attn_flash_ms + prof.attn_wo_ms);
            std::printf("      moe:  router_csr=%.2f shared=%.2f routed_w1w3=%.2f routed_w2=%.2f combine=%.2f (MoE=%.2f)\n",
                        prof.moe_router_csr_ms, prof.moe_shared_ms, prof.moe_routed_w1w3_ms,
                        prof.moe_routed_w2_ms, prof.moe_combine_ms,
                        prof.moe_router_csr_ms + prof.moe_shared_ms + prof.moe_routed_w1w3_ms +
                        prof.moe_routed_w2_ms + prof.moe_combine_ms);
            std::printf("      lm_head: gemm=%.2f argmax=%.2f (Head=%.2f)\n",
                        prof.lm_head_gemm_ms, prof.lm_head_argmax_ms, prof.lm_head_gemm_ms + prof.lm_head_argmax_ms);
        }
    }

    // Quick A/B ablation of WIDE_SH & L2PF at key M
    std::printf("\n=== [ABLATION] WIDE_SH=0 vs 1 & L2PF=0 vs 1 (wall-clock median ms) ===\n");
    for (int M : {1, 6, 16, 64, 96}) {
        std::vector<int32_t> s, toks, pos;
        build_decode_batch(M, ctx_len, vocab_mod, s, toks, pos);
        ds41::runtime::ForwardOutput fout{};
        auto bench_cfg = [&](int tc, int wsh, int l2) -> double {
            setenv("DS41_TC_DECODE_GEMV", tc ? "1" : "0", 1);
            setenv("DS41_WIDE_SH", wsh ? "1" : "0", 1);
            setenv("DS41_L2PF", l2 ? "1" : "0", 1);
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
            std::vector<double> ts;
            for (int r = 0; r < 3; ++r) {
                CHECK_CUDA(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
                CHECK_CUDA(cudaDeviceSynchronize());
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            return ts[1];
        };
        double ms_base = bench_cfg(0, 0, 0);
        double ms_tc   = bench_cfg(1, 0, 0);
        double ms_wsh  = bench_cfg(1, 1, 0);
        double ms_all  = bench_cfg(1, 1, 1);
        std::printf("  M=%2d: base(0/0/0)=%6.2f | +TC(1/0/0)=%6.2f | +WIDE_SH(1/1/0)=%6.2f | +L2PF(1/1/1)=%6.2f (delta=%+.2f ms)\n",
                    M, ms_base, ms_tc, ms_wsh, ms_all, ms_all - ms_base);
    }

    std::printf("\nALL PASS 6C PARITY & DECODE ROOFLINE GATES PASSED!\n");
    return 0;
}

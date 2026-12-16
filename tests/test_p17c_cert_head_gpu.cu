// ============================================================================
// tests/test_p17c_cert_head_gpu.cu — Pass 17C GB10 (sm_121a) 0-ULP Parity &
//                                    Cold-L2 Kill/Auto Gate Benchmark Suite
//
// Verifies on real NVIDIA DGX Spark GB10 (sm_121a) against libds41_fast.so:
//   1. 100% 0-ULP bit-exact parity (`0` token_id diffs, `0` FP64 score bit diffs)
//      across ALL 4 modes (Legacy, Stage 17C-1 TC+IntPhilox, Stage 17C-2A hi4->BF16,
//      Stage 17C-2B hi4->lo4->BF16), M in {1, 4, 6, 8, 12, 16, 24, 64},
//      T in {0.0, 1.0, mixed}, sharp/prose/flat/exact_tie logits, CUDA Graph
//      capture + 2x replay, and tiny surv_cap=16 overflow fallback!
//   2. Cold-L2 (48 MB flush before every iteration) GB10 latency benchmark at
//      full TP4 shard size `V_local = 32,320, K = 5,120` (165.5 MB INT8 / 82.7 MB hi4):
//      p50/p95 ms + survivor counts for Kill/Auto Gate decision.
// ============================================================================

#include "ds41_tp4_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    using ds41::runtime::P17cCertBenchStats;
    using ds41::runtime::debug_verify_p17c_cert_head_gpu;

    std::printf("=== Pass 17C Target Certified LM Head GPU 0-ULP Parity & GB10 Benchmark ===\n");
    int failures = 0;

    // ------------------------------------------------------------------------
    // 1. Exhaustive 0-ULP Parity Matrix (V=4096 fast sweep: all modes, dists,
    //    temps, M=1..16 + wide M=24,64, CUDA Graph capture/replay, surv_cap=16)
    // ------------------------------------------------------------------------
    const char* mode_names[4] = {"Legacy", "17C-1(TC+IntPh)", "17C-2A(hi4->BF16)", "17C-2B(hi4->lo4)"};
    const char* dist_names[4] = {"sharp", "prose", "flat", "exact_tie"};

    std::printf("\n[GPU Test 1] Exhaustive 0-ULP parity + CUDA Graph + overflow cap fallback (V=4096)...\n");
    int total_checks = 0;
    for (int mode = 1; mode <= 3; ++mode) {
        for (int M : {1, 4, 6, 8, 12, 16}) {
            for (int dist = 0; dist < 4; ++dist) {
                for (float T : {0.0f, 1.0f, -1.0f}) {
                    std::string err;
                    P17cCertBenchStats st{};
                    // Exercise CUDA Graph capture/replay on M=1,6,16 and overflow fallback on flat!
                    const bool do_graph = (M == 1 || M == 6 || M == 16) && (dist == 1 || dist == 2);
                    const int cap_ov = (dist == 2 && M == 6) ? 16 : 0;
                    if (!debug_verify_p17c_cert_head_gpu(
                            M, 4096, T, mode, dist, cap_ov, false, do_graph, &st, &err)) {
                        std::fprintf(stderr, "  [FAIL] mode=%s M=%d dist=%s T=%.1f cap=%d: %s\n",
                                     mode_names[mode], M, dist_names[dist], T, cap_ov, err.c_str());
                        ++failures;
                    }
                    ++total_checks;
                }
            }
        }
    }
    // Also verify wide M = 17, 20, 24, 32, 64 on Stage 17C-1 (Pass 25A fused M32!) and Split-Nibble mode 3 (with CUDA Graph & overflow cap!)
    for (int mode : {1, 3}) {
        for (int M : {17, 20, 24, 32, 64}) {
            for (int dist = 0; dist < 4; ++dist) {
                for (float T : {0.0f, 1.0f, -1.0f}) {
                    std::string err;
                    P17cCertBenchStats st{};
                    const int cap_ov = (M == 24 && dist == 1 && T == 1.0f) ? 16 : 0;
                    const bool do_graph = (M == 20 || M == 24 || M == 32 || M == 64) && (dist == 1 || dist == 2);
                    if (!debug_verify_p17c_cert_head_gpu(
                            M, 4096, T, mode, dist, cap_ov, false, do_graph, &st, &err)) {
                        std::fprintf(stderr, "  [FAIL] wide mode=%s M=%d dist=%s T=%.1f: %s\n",
                                     mode_names[mode], M, dist_names[dist], T, err.c_str());
                        ++failures;
                    }
                    ++total_checks;
                }
            }
        }
    }
    if (failures == 0) {
        std::printf("  [PASS] %d/%d GPU parity + CUDA Graph + overflow-cap checks passed with 0 bit diffs!\n",
                    total_checks, total_checks);
    }

    // ------------------------------------------------------------------------
    // 2. Full V_local = 32,320, K = 5,120 Cold-L2 GB10 Silicon Benchmark
    //    (Kill/Auto Gate: Legacy vs 17C-1 vs 17C-2A vs 17C-2B across sharp/prose/flat,
    //     T = 0.0 & T = 1.0, M in {1, 4, 6, 8, 12, 16})
    // ------------------------------------------------------------------------
    std::printf("\n[GPU Test 2] Full V_local=32,320 K=5,120 Cold-L2 GB10 Benchmark (25 iters, 48MB L2 flush):\n");
    for (int dist : {1, 0, 2}) { // prose, sharp, flat
        for (float T : {0.0f, 1.0f}) {
            std::printf("\n--- Distribution: %-5s | T = %.1f ---\n", dist_names[dist], T);
            std::printf("%-3s | %-15s | %-15s | %-15s | %-15s | %-7s | %-15s\n",
                        "M", "Legacy p50/p95", "17C-1 p50/p95", "17C-2A p50/p95", "17C-2B p50/p95",
                        "BF16p50", "Surv(1/2A/2B)");
            std::printf("----+-----------------+-----------------+-----------------+-----------------+---------+----------------\n");
            for (int M : {1, 4, 6, 8, 12, 16, 20, 32}) {
                P17cCertBenchStats st[4]{};
                bool ok_all = true;
                for (int mode = 0; mode <= 3; ++mode) {
                    std::string err;
                    const bool do_graph = (mode >= 1 && M == 6 && dist == 1);
                    if (!debug_verify_p17c_cert_head_gpu(
                            M, 32320, T, mode, dist, 0, true, do_graph, &st[mode], &err)) {
                        std::fprintf(stderr, "  [FAIL] V=32320 mode=%s M=%d dist=%s T=%.1f: %s\n",
                                     mode_names[mode], M, dist_names[dist], T, err.c_str());
                        ++failures;
                        ok_all = false;
                    }
                }
                if (ok_all) {
                    std::printf("%3d | %6.3f / %6.3f | %6.3f / %6.3f | %6.3f / %6.3f | %6.3f / %6.3f | %7.3f | %d / %d / %d->%d\n",
                                M,
                                st[0].p50_ms, st[0].p95_ms,
                                st[1].p50_ms, st[1].p95_ms,
                                st[2].p50_ms, st[2].p95_ms,
                                st[3].p50_ms, st[3].p95_ms,
                                st[1].bf16_p50_ms,
                                st[1].n_surv_stage1,
                                st[2].n_surv_stage1,
                                st[3].n_surv_stage1, st[3].n_surv_stage2);
                    std::fflush(stdout);
                }
            }
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "\n=== FAILED: %d failure(s) ===\n", failures);
        return 1;
    }
    std::printf("\n=== ALL PASS 17C GPU PARITY & BENCHMARK TESTS PASSED (0 bit diffs) ===\n");
    return 0;
}

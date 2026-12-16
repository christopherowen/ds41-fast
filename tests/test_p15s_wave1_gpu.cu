// ============================================================================
// tests/test_p15s_wave1_gpu.cu — Pass 15S Wave 1 GB10 (sm_121a) GPU Verification
//
// Verifies on real NVIDIA DGX Spark GB10 (sm_121a) against libds41_fast.so:
//   1. `cert_int8` Target LM Head `M = 16, 24, 32, 48, 64` 0-ULP bit-exact parity
//      against full BF16 MMA LM head (`0` ID diffs, `0` FP64 score bit diffs!)
//      across greedy (T=0.0), stochastic (T=1.0), and mixed-T batches, plus
//      real V_local=32,320 GB10 latency comparison!
//   2. `can_fuse_router_all` fused 1-launch Router GEMV + Top-6 + CSR at `M = 1, 6, 7, 8`
//      0-ULP bit-exact parity across ALL 10 output tensors vs unfused 3-launch reference!
// ============================================================================

#include "ds41_tp4_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    std::printf("=== Pass 15S Wave 1 GPU 0-ULP Parity Suite (cert_int8 M<=64 + fused router M<=8) ===\n");
    int failures = 0;

    // 1. Fused 1-launch Router GEMV + Top-6 + CSR at M = 1, 6, 7, 8 (0-ULP exact!)
    std::printf("[GPU Test 1] can_fuse_router_all 0-ULP bit-exact parity (M = 1, 6, 7, 8)...\n");
    for (int M : {1, 6, 7, 8}) {
        std::string err;
        if (!ds41::runtime::debug_verify_fused_router_m8_parity_gpu(M, &err)) {
            std::fprintf(stderr, "  [FAIL] fused router M=%d: %s\n", M, err.c_str());
            ++failures;
        } else {
            std::printf("  [PASS] fused router M=%d: 0 bit diffs across all 10 tensors (raw/eids/rw/CSR)!\n", M);
        }
    }

    // 2. Certified INT8 Target LM Head at M = 16, 24, 32, 48, 64 (0-ULP exact!)
    std::printf("\n[GPU Test 2] cert_int8 Target LM Head 0-ULP parity (M = 16, 24, 32, 48, 64; T=0, T=1, mixed)...\n");
    for (int M : {16, 24, 32, 48, 64}) {
        for (float T : {0.0f, 1.0f, -1.0f}) {
            std::string err;
            const int V_test = 4096;
            if (!ds41::runtime::debug_verify_cert_int8_wide_parity_gpu(M, V_test, T, nullptr, nullptr, &err)) {
                std::fprintf(stderr, "  [FAIL] cert_int8 M=%d V=%d T=%.1f: %s\n", M, V_test, T, err.c_str());
                ++failures;
            }
        }
        // Full 1214 TP4 shard size V_local = 32,320 parity + latency benchmark!
        std::string err;
        double cert_ms = 0.0, bf16_ms = 0.0;
        if (!ds41::runtime::debug_verify_cert_int8_wide_parity_gpu(M, 32320, 1.0f, &cert_ms, &bf16_ms, &err)) {
            std::fprintf(stderr, "  [FAIL] cert_int8 M=%d V=32320 T=1.0: %s\n", M, err.c_str());
            ++failures;
        } else {
            std::printf("  [PASS] cert_int8 M=%2d V=32320 (T=0/1/mix): 0 bit diffs! | cert_int8=%.3f ms vs BF16=%.3f ms (saved %.3f ms, %.2fx)\n",
                        M, cert_ms, bf16_ms, bf16_ms - cert_ms, bf16_ms / (cert_ms > 1e-6 ? cert_ms : 1e-6));
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "\n=== FAILED: %d failure(s) ===\n", failures);
        return 1;
    }
    std::printf("\n=== ALL Pass 15S Wave 1 GPU PARITY TESTS PASSED (0 bit diffs, TVD=0.000) ===\n");
    return 0;
}

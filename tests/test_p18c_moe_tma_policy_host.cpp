// ============================================================================
// tests/test_p18c_moe_tma_policy_host.cpp — Pass 18C Host Policy Unit Tests
//   Verifies host-only compilation (zero <cuda.h> leak), dispatch gates,
//   alignment/shape checks, contiguous-stack detector, and env defaults.
// ============================================================================

#include "ds41_prefill_moe_tma.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ds41::prefill_moe_tma;

int main() {
    // 1. Default env gate sanity (unset -> W1W3=-1 auto ON >= 4096, W2=-1 default OFF)
    {
        assert(kMoeTmaW1W3MinMAuto == 4096);
        assert(kMoeTmaW1W3MinMForce == 129);
        assert(kMoeTmaW2MinM == 129);
    }

    // 2. W1W3 TMA dispatch policy (auto ON for M >= 4096, forced ON for M >= 129, OFF when =0)
    {
        const uintptr_t aligned = 0x100000u;
        // Auto mode (env_mode = -1): ON for M=4096/4165/8192/16384, OFF for M<4096
        assert(can_use_moe_tma_w1w3(16384, 5120, 576, true, false, -1, aligned, aligned, 128));
        assert(can_use_moe_tma_w1w3(8192,  5120, 576, true, false, -1, aligned, aligned, 128));
        assert(can_use_moe_tma_w1w3(4097,  5120, 576, true, false, -1, aligned, aligned, 64));
        assert(can_use_moe_tma_w1w3(4096,  5120, 576, true, false, -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(4095, 5120, 576, true, false, -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(1024, 5120, 576, true, false, -1, aligned, aligned, 128));

        // Explicit force ON (env_mode = 1): allows M >= 129
        assert(can_use_moe_tma_w1w3(129,  5120, 576, true, false, 1, aligned, aligned, 128));
        assert(can_use_moe_tma_w1w3(4096, 5120, 576, true, false, 1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(128, 5120, 576, true, false, 1, aligned, aligned, 128));

        // Explicit OFF (env_mode = 0)
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, true, false, 0, aligned, aligned, 128));

        // Reject missing tmaps, zipf interleave, bad tile/shape, unaligned ptrs
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, false, false, -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, true,  true,  -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, true,  false, -1, aligned, aligned, 96));
        assert(!can_use_moe_tma_w1w3(16384, 5100, 576, true,  false, -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(16384, 5120, 500, true,  false, -1, aligned, aligned, 128));
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, true,  false, -1, aligned + 8u, aligned, 128));
        assert(!can_use_moe_tma_w1w3(16384, 5120, 576, true,  false, -1, aligned, aligned + 4u, 128));
    }

    // 3. W2 TMA dispatch policy (default OFF on non-contiguous packs, opt-in via env_mode=1)
    {
        const uintptr_t aligned = 0x200000u;
        assert(!can_use_moe_tma_w2(16384, 5120, 576, 128, true, -1, aligned));
        assert(!can_use_moe_tma_w2(16384, 5120, 576, 128, true,  0, aligned));
        assert(can_use_moe_tma_w2(16384,  5120, 576, 128, true,  1, aligned));
        assert(can_use_moe_tma_w2(129,    5120, 576, 128, true,  1, aligned));
        assert(!can_use_moe_tma_w2(128,   5120, 576, 128, true,  1, aligned));
        assert(!can_use_moe_tma_w2(16384, 5120, 576,  64, true,  1, aligned));
        assert(!can_use_moe_tma_w2(16384, 5120, 2304, 128, true, 1, aligned));
        assert(!can_use_moe_tma_w2(16384, 5120, 576, 128, false, 1, aligned));
        assert(!can_use_moe_tma_w2(16384, 5120, 576, 128, true,  1, aligned + 8u));
    }

    // 4. Contiguous expert stack detection
    {
        alignas(64) uint8_t buf[4 * 256]{};
        const uint8_t* ptrs_ok[4] = {buf, buf + 256, buf + 512, buf + 768};
        assert(check_contiguous_expert_stack(ptrs_ok, 4, 256));

        const uint8_t* ptrs_gap[4] = {buf, buf + 256, buf + 528, buf + 768};
        assert(!check_contiguous_expert_stack(ptrs_gap, 4, 256));

        const uint8_t* ptrs_unaligned[2] = {buf + 8, buf + 264};
        assert(!check_contiguous_expert_stack(ptrs_unaligned, 2, 256));

        assert(!check_contiguous_expert_stack(nullptr, 4, 256));
        assert(!check_contiguous_expert_stack(ptrs_ok, 0, 256));
    }

    std::printf("[PASS] test_p18c_moe_tma_policy_host: ALL checks passed.\n");
    return 0;
}

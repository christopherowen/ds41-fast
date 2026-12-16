#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_c1_decode.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_prefill_w2_dual_mb_plan.hpp"

#include <array>
#include <cassert>
#include <cstdio>

using namespace ds41;

static void test_wire_selection() {
    using Mode = pingpong::PingPongMode;
    constexpr size_t cap = 12u << 20;
    for (int m : {0, 40, 4096, 4162, 8192, 8193, 12287, 12288, 16125, 16384}) {
        for (Mode other : {Mode::kAuto, Mode::kSingleBatch, Mode::kAttnPingPongUnifiedMoe,
                           Mode::kFullPingPong})
            assert(!p35a::cdfp16_eligible(other, m));
        assert(p35a::cdfp16_eligible(Mode::kHybrid16kW1W3, m) == (m >= 12288));
    }
    for (int m : {4162, 8192}) {
        const int a = m == 4162 ? 2048 : 4096;
        const auto raw = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, cap, a, m - a);
        assert(raw.valid && raw.num_bands == (m == 4162 ? 5 : 10));
    }
    for (int m : {12288, 16125, 16384}) {
        const int a = m == 12288 ? 6144 : 9344;
        const auto p = prefill_p16l::plan_w2_direct_mr_cdfp16(
            m, kHiddenSize, cap, prefill_p16l::workspace_q_elems(cap), a, m - a);
        assert(p.valid && p.split_m_a == a && p.split_mb_sp == (m - a + 3) / 4);
        assert(p.cdfp16_bands + 2 == p.num_bands && p.max_slice_bytes <= cap);
        assert(p.q_rows == (m + 3) / 4 && p.pad_zero_rows == 4 * p.q_rows - m);
        const auto raw = prefill_dual_mb::plan(a, m - a, cap, true, 0);
        const auto wire = p35a::cdfp16_agreement(p);
        assert(wire != raw.agreement(a, m - a) && wire != 1);
        auto different = p;
        different.pad_zero_rows ^= 1;
        assert(p35a::cdfp16_agreement(different) != wire);
        different = p;
        ++different.num_bands;
        assert(p35a::cdfp16_agreement(different) != wire);
        assert(!prefill_p16l::plan_w2_direct_mr_cdfp16(m, kHiddenSize, cap, 0, a, m - a).valid);
    }
}

static void test_short_prompt() {
    for (int m : {1, 2, 32, 40, 48, 60, 96, 97, 128}) {
        for (int l = 0; l < kNumLayers; ++l) {
            assert(p35a::trim_final_moe(l, m, true, true, false, false) ==
                   (l == 39 && m > 1 && m <= 96));
            assert(!p35a::trim_final_moe(l, m, false, true, false, false));
            assert(!p35a::trim_final_moe(l, m, true, false, false, false));
            assert(!p35a::trim_final_moe(l, m, true, true, true, false));
            assert(!p35a::trim_final_moe(l, m, true, true, false, true));
        }
    }
    std::array<int32_t, kNumLayers> counts{};
    std::array<uint64_t, 2 * kNumLayers> stamps{};
    assert(p35a::moe_region_ms(stamps.data(), 0, 40) < 0);
    for (int l = 0; l < kNumLayers; ++l) {
        stamps[2*l] = 100 + l * 3000000;
        stamps[2*l + 1] = stamps[2*l] + 2000000;
    }
    assert(p35a::moe_region_ms(stamps.data(), 0, 40) == 80.0);
    assert(p35a::moe_region_ms(stamps.data(), 20, 40) == 40.0);
    counts.fill(104);
    assert(c1::summarize(counts.data(), 0, 40, 40).weight_ms_245() > 75.0);
    counts.back() = kTopK;
    const auto stats = c1::summarize(counts.data(), 0, 40, 40);
    assert(stats.layers == 40 && stats.total == 39 * 104 + kTopK);
}

static void test_prefetch() {
    using namespace engram_dpf;
    for (int b : {1, 2, 8, 16}) {
        assert(draft_l14_for_batch(nullptr, b) == (b == 1));
        assert(draft_l14_for_batch("", b) == (b == 1));
        assert(!draft_l14_for_batch("off", b) && !draft_l14_for_batch("0", b));
        assert(draft_l14_for_batch("1", b));
    }
    assert(!draft_forks_enabled(nullptr) && !draft_forks_enabled("0"));
    assert(draft_forks_enabled("1"));
    DsparkStreamMailbox box{};
    box.arm_host(1, 1, 5);
    const int64_t hist[] = {99, 98, 97};
    for (int j = 0; j < 5; ++j) {
        const int32_t tok = 101 + j;
        box.publish_step_host(j, &tok, 1);
        const int pub = static_cast<int>(box.load_published_acquire());
        assert(ready_l14_depths(1, pub, -1) == 0);
        assert(ready_l14_depths(1, pub, j) == j);
        assert(ready_l14_depths(4, pub, j) == 0);
        assert(ready_l14_depths(1, pub, 6) == pub);
        int64_t window[4];
        build_incremental_toks4(hist, 100, box.tokens, 1, 0, j, window);
        for (int i = 0; i < 4; ++i) assert(window[i] == tok - i);
    }
    box.arm_host(2, 1, 5);
    assert(ready_l14_depths(1, box.load_published_acquire(), 5) == 0);
}

int main() {
    test_wire_selection();
    test_short_prompt();
    test_prefetch();
    std::puts("Pass 35A host checks passed");
}

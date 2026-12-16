#include "ds41_decode_graph.hpp"
#include "ds41_gb10_affinity.hpp"
#include "ds41_gpu_direct_ring.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
using namespace ds41::comm;

void affinity() {
    using namespace ds41::gb10;
    const auto all = [](int) { return true; };
    assert(default_proxy_cpu(5) == 6);
    assert((rsag_helper_cpus(5, 6, all) == std::array<int, 3>{9, 15, 16}));
    // A restricted cpuset must leave a missing helper, never borrow L1 or L14.
    assert((rsag_helper_cpus(5, 6, [](int c) { return c < 10; }) ==
            std::array<int, 3>{9, -1, -1}));
    assert((rsag_helper_cpus(15, 16, [](int c) { return c >= 7; }) ==
            std::array<int, 3>{9, 17, 18}));
    for (int step = 0; step < 20; ++step) {
        const int proxy = default_proxy_cpu(step);
        assert(proxy != step && proxy != engram_prefetch_cpu(0) && proxy != engram_prefetch_cpu(1));
        const auto helpers = rsag_helper_cpus(step, proxy, all);
        int prev = -1;
        for (int cpu : helpers) {
            assert(cpu > prev && cpu != step && cpu != proxy);
            assert(cpu != engram_prefetch_cpu(0) && cpu != engram_prefetch_cpu(1));
            prev = cpu;
        }
    }
}

void profile() {
    using P = ds41::runtime::DsparkStepProfile;
    static_assert(P::body_stamp(ds41::kDsparkLayers - 1, P::MoeAr) + 1 == P::kStamps);
    for (int layers = 1; layers <= ds41::kDsparkLayers; ++layers) {
        std::array<uint64_t, P::kStamps> ns{};
        ns.fill(UINT64_MAX); // Unused layer slots must never be sampled.
        ns[0] = 9000000000ull;
        uint64_t t = ns[1] = ns[0] + 1000000;
        for (int m = 0; m < layers; ++m) {
            ns[P::body_stamp(m, P::AttnAr)] = (t += 1000000);
            ns[P::body_stamp(m, P::MoeStart)] = (t += 2000000);
            ns[P::body_stamp(m, P::MoeAr)] = (t += 3000000);
            t += 4000000;
            if (m + 1 < layers) ns[P::body_stamp(m, P::LayerEnd)] = t;
        }
        ns[2] = t;
        ns[3] = t + 2000000;
        ns[4] = t + 3000000;
        P draft{}, window{};
        draft.add_chunk(ns.data(), true, layers);
        draft.add_chunk(ns.data(), false, layers);
        assert(draft.attn_ms == layers && draft.moe_ms == 3 * layers && draft.ar_ms == 6 * layers);
        assert(draft.prep_ms == 1 && draft.head_ms == 4 && draft.roll_ms == 2);
        for (int i = 0; i < 16; ++i) window.add(draft);
        assert(window.body_ms == 160 * layers && window.chunks == 32);
        assert(window.body_ms == window.attn_ms + window.moe_ms + window.ar_ms);
    }
}

// Exercise the actual two-round proxy with four in-process ranks. CPU
// affinity itself is tested above without requiring Linux or a GB10.
void reductions(int threads) {
    constexpr size_t capacity = 32 * ds41::kHiddenSize;
    assert(setenv("DS41_RING_RSAG_THREADS", threads == 1 ? "1" : "4", 1) == 0);
    InProcessDirect4Fabric fabric(capacity * sizeof(float));
    std::array<GpuDirectRingAllocator, 4> slabs;
    std::array<std::unique_ptr<InProcessDirect4Transport>, 4> links;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<std::vector<float>, 4> input;
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig cfg{};
        cfg.rank = r;
        cfg.slot_tx_bytes = capacity * sizeof(float);
        cfg.slot_rx_bytes = cfg.slot_aux_bytes = capacity / 4 * sizeof(uint16_t);
        cfg.prefer_cu_mem_host_numa = cfg.allow_cuda_mapped_fallback = false;
        assert(slabs[r].allocate_ring_slab(cfg));
        links[r] = std::make_unique<InProcessDirect4Transport>(fabric, r);
        GpuDirectRingProxyConfig proxy_cfg{};
        proxy_cfg.rank = r;
        assert(proxies[r].start(slabs[r].control_host(), links[r].get(), proxy_cfg));
        input[r].resize(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            input[r][i] = (static_cast<int>((i * (11 + r) + 37 * r) % 997) - 498) * 0.0007f;
        }
    }

    RingDispatchConfig dispatch{};
    dispatch.ring_direct_enabled = dispatch.ring_proxy_running = true;
    dispatch.ring_rsag_min_elems = 65536 / sizeof(float); // Engine default, in full payload elements.
    uint64_t jobs = 0;
    for (int rows : {5, 12, 13, 20, 16, 32, 8, 5}) {
        const size_t n = rows * ds41::kHiddenSize;
        assert(select_ring_direct_mode(dispatch, n, true) == RingDispatchMode::RING_RS_F32_AG_BF16);
        const auto q = ring_make_quarter_partition(n);
        for (auto len : q.q_len) assert((len >= 16384) == (rows >= 13));
        std::vector<uint16_t> out(n), expected(n);
        for (int op = 0; op < 2 * ds41::kDsparkLayers; ++op) {
            input[0][op] += 1.0f; // Distinguish reuses of each of the three slots.
            for (size_t i = 0; i < n; ++i) {
                expected[i] = float_to_bf16_rn((input[0][i] + input[1][i]) + (input[2][i] + input[3][i]));
            }
            std::array<uint64_t, 4> seq{};
            for (int r = 0; r < 4; ++r) {
                assert(ring_host_try_stage_and_submit_f32(slabs[r].control_host(), input[r].data(),
                    GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, kRingFlagDefault, &seq[r]));
            }
            jobs += threads > 1 && rows >= 13;
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = slabs[r].control_host();
                assert(ring_host_wait_slot(ctrl, seq[r]));
                const auto& slot = ctrl->slots[ring_slot_index(seq[r], ctrl->initial_seq)];
                ring_host_unpack_bf16ag(slot, r, nullptr, out.data(), n);
                assert(out == expected);
                assert(proxies[r].stats().rsag_parallel_jobs == jobs);
            }
        }
    }
}
} // namespace

int main() {
    assert(unsetenv("DS41_PIN_CPU") == 0 && unsetenv("DS41_RING_PIN_CPU") == 0);
    assert(unsetenv("DS41_RING_RSAG_PAR_MIN_ELEMS") == 0);
    affinity();
    profile();
    reductions(1);
    reductions(4);
    std::puts("[PASS] 32A isolated RSAG helpers, DSpark profile and four-rank BF16 parity");
}

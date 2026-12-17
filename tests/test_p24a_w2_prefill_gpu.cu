// ============================================================================
// tests/test_p24a_w2_prefill_gpu.cu — Pass 24A Blackwell sm_121a Prefill W2
//   1. 0-ULP Bit-Exact Parity (loc_diff=0, tx_diff=0) across all 4 ranks for:
//      - Mode 4 Split Half A (`Ma=9344`, ext `shared_out`, 10x512)
//      - Mode 4 Split Half B (`Mb=7040`, `FUSE_SHARED=true`, 10x512)
//      - Multi-group `FUSE_SHARED=true` (`5x1024`, `forced_nt_group=2`, g_idx=0..1)
//      - Odd-M `Mb=6869` + `tok_sub_offset=9344` + compressed `s2` modes 0/1/2
//      - Mode 4 Unified Split-AB (`Ma=9344, Mb=7040`, `sh_ext_limit_tok=Ma`)
//   2. GPU Early-Reserve (`ds41_ring_reserve_tx_slot_kernel` `seq_offset=2`)
//      20-band consecutive A+B parity vs stock `seq_offset=1` (incl. pad zeroing)
//   3. `BINV=1` Exactness:
//      - `M=1` vs `M=16384` (0 bit diffs on token 0 across all 5,120 cols!)
//      - `8/8` repeated runs byte-identical!
//   4. Cold-L2 384-Expert Silicon Benchmark (`64 MiB` flush, `Ma=9344 + Mb=7040`,
//      Direct-MR 46 SMs, Zipf-0.85 & Uniform): exact before/after ms/L & TF!
//
// Compile on GB10 (spark-01):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        -Xptxas -v tests/test_p24a_w2_prefill_gpu.cu -o build/test_p24a_w2_prefill_gpu
// ============================================================================

#include "shared_w2_reference.cuh"

namespace ds41::runtime {
namespace {

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        uint4 v = buf[i];
        v.x += 1u;
        buf[i] = v;
    }
}

__global__ void mock_signal_step_kernel(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    uint64_t expected_seq,
    uint32_t expected_slot,
    int* err_flag
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    ds->gpu_seq_counter += 1ull;
    const uint64_t seq = ds->gpu_seq_counter;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    if (seq != expected_seq || sidx != expected_slot) {
        *err_flag = 1;
    }
    // Simulate proxy finishing NIC send immediately after signal_tx so credit advances!
    ctrl->slots[sidx].send_done_seq = seq;
}

} // namespace
} // namespace ds41::runtime

namespace {

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size(), "count_bit_diffs size mismatch");
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

void set_l2_pin_window(cudaStream_t st, void* ptr, size_t acc_bytes, size_t hw_pin_max, size_t hw_win_max, int cap_mb) {
    const auto plan = ds41::prefill_p24a::plan_p24a_l2_pin(acc_bytes, hw_pin_max, hw_win_max, cap_mb);
    cudaStreamAttrValue attr{};
    if (plan.active && ptr != nullptr) {
        attr.accessPolicyWindow.base_ptr  = ptr;
        attr.accessPolicyWindow.num_bytes = plan.win_bytes;
        attr.accessPolicyWindow.hitRatio  = plan.hit_ratio;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    } else {
        attr.accessPolicyWindow.num_bytes = 0u;
    }
    CHECK_CUDA(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr));
}

void test_early_reserve_gpu() {
    using namespace ds41::comm;
    std::printf("\n=== GPU Test: Early-Reserve `ds41_ring_reserve_tx_slot_kernel` (`seq_offset=2`, 20 bands A+B) ===\n");
    GpuDirectRingControl* d_ctrl = nullptr;
    GpuRingDevState* d_ds = nullptr;
    int* d_err = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(GpuDirectRingControl)));
    CHECK_CUDA(cudaMalloc(&d_ds, sizeof(GpuRingDevState)));
    CHECK_CUDA(cudaMalloc(&d_err, sizeof(int)));

    // Allocate 3 disjoint TX slots and per-band local buffers for odd-M pad_zero testing
    constexpr size_t kQElems = 4096u;
    constexpr size_t kPadStart = 4000u;
    constexpr size_t kPadCount = 96u;
    float* d_tx_slots[kGpuDirectRingSlots]{};
    for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
        CHECK_CUDA(cudaMalloc(&d_tx_slots[s], 3u * kQElems * sizeof(float)));
    }
    float* d_loc_ref = nullptr;
    float* d_loc_er  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_loc_ref, 10u * kQElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_loc_er,  10u * kQElems * sizeof(float)));

    auto run_schedule = [&](bool early_reserve, uint32_t self_rank,
                            std::vector<GpuRingDirectTxSlot>& out_descs,
                            std::vector<float>& out_loc_tail,
                            std::vector<float>& out_tx_tail) {
        out_descs.clear();
        GpuDirectRingControl h_ctrl{};
        h_ctrl.self_rank = self_rank;
        h_ctrl.initial_seq = 17ull;
        h_ctrl.direct_mr_enabled = 1u;
        for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
            h_ctrl.slots[s].tx_buf = reinterpret_cast<uint8_t*>(d_tx_slots[s]);
            h_ctrl.slots[s].send_done_seq = 17ull;
        }
        GpuRingDevState h_ds{};
        h_ds.self_rank = self_rank;
        h_ds.initial_seq = 17ull;
        h_ds.gpu_seq_counter = 17ull;
        h_ds.direct_mr_enabled = 1u;
        for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
            h_ds.tx_buf[s] = reinterpret_cast<uint8_t*>(d_tx_slots[s]);
        }
        CHECK_CUDA(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_err, 0, sizeof(int)));

        // Fill local and TX buffers with non-zero sentinel 0x3F800000 (1.0f) so pad_zero is verified!
        float* d_loc = early_reserve ? d_loc_er : d_loc_ref;
        std::vector<float> ones(10u * kQElems, 1.0f);
        CHECK_CUDA(cudaMemcpy(d_loc, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> tx_ones(3u * kQElems, 2.0f);
        for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
            CHECK_CUDA(cudaMemcpy(d_tx_slots[s], tx_ones.data(), tx_ones.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        uint64_t expected_seq = 17ull;
        for (int half = 0; half < 2; ++half) {
            constexpr int kBands = 10;
            ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                d_ctrl, d_ds, 0u, kQElems, kPadStart, kPadCount, d_loc, 100000u, (1u << 3u), 1ull);
            if (early_reserve) {
                ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                    d_ctrl, d_ds, 1u, kQElems, kPadStart, kPadCount, d_loc + kQElems, 100000u, (1u << 3u), 2ull);
            }
            for (int bd = 0; bd < kBands; ++bd) {
                // Capture descriptor BEFORE signal_tx(bd) (exact moment W2(bd) reads it!)
                GpuRingDevState snap{};
                CHECK_CUDA(cudaMemcpy(&snap, d_ds, sizeof(snap), cudaMemcpyDeviceToHost));
                out_descs.push_back(snap.direct_tx_slot[static_cast<uint32_t>(bd) % kGpuDirectRingSlots]);

                ++expected_seq;
                const uint32_t exp_slot = ring_slot_index(expected_seq, 17ull);
                ds41::runtime::mock_signal_step_kernel<<<1, 1>>>(d_ctrl, d_ds, expected_seq, exp_slot, d_err);

                if (early_reserve) {
                    if (bd + 2 < kBands) {
                        ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                            d_ctrl, d_ds, static_cast<uint32_t>(bd + 2), kQElems, kPadStart, kPadCount,
                            d_loc + static_cast<size_t>(bd + 2) * kQElems, 100000u, (1u << 3u), 2ull);
                    }
                } else {
                    if (bd + 1 < kBands) {
                        ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                            d_ctrl, d_ds, static_cast<uint32_t>(bd + 1), kQElems, kPadStart, kPadCount,
                            d_loc + static_cast<size_t>(bd + 1) * kQElems, 100000u, (1u << 3u), 1ull);
                    }
                }
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        int h_err = 0;
        CHECK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_TRUE(h_err == 0, "mock_signal_step_kernel sequence/slot mismatch");

        out_loc_tail.resize(10u * kQElems);
        CHECK_CUDA(cudaMemcpy(out_loc_tail.data(), d_loc, out_loc_tail.size() * sizeof(float), cudaMemcpyDeviceToHost));
        out_tx_tail.resize(3u * 3u * kQElems);
        for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
            CHECK_CUDA(cudaMemcpy(out_tx_tail.data() + s * 3u * kQElems, d_tx_slots[s],
                                  3u * kQElems * sizeof(float), cudaMemcpyDeviceToHost));
        }
    };

    for (uint32_t r = 0; r < 4; ++r) {
        std::vector<GpuRingDirectTxSlot> d_ref, d_er;
        std::vector<float> loc_ref, loc_er, tx_ref, tx_er;
        run_schedule(false, r, d_ref, loc_ref, tx_ref);
        run_schedule(true,  r, d_er,  loc_er,  tx_er);
        CHECK_TRUE(d_ref.size() == 20u && d_er.size() == 20u, "expected 20 band descriptors");
        for (size_t i = 0; i < 20u; ++i) {
            CHECK_TRUE(d_ref[i].ok == 1u && d_er[i].ok == 1u, "descriptor ok");
            CHECK_TRUE(d_ref[i].tx_base == d_er[i].tx_base, "tx_base match");
            CHECK_TRUE(d_ref[i].slot_idx == d_er[i].slot_idx, "slot_idx match");
            CHECK_TRUE(d_ref[i].target_seq == d_er[i].target_seq, "target_seq match");
            CHECK_TRUE(d_ref[i].self_rank == d_er[i].self_rank, "self_rank match");
        }
        CHECK_TRUE(count_bit_diffs(loc_ref, loc_er) == 0u, "early-reserve local pad_zero 0-ULP match");
        CHECK_TRUE(count_bit_diffs(tx_ref,  tx_er)  == 0u, "early-reserve tx pad_zero 0-ULP match");
        // Verify Rank-3 pad region actually zeroed!
        if (r == 3u) {
            for (int bd = 0; bd < 10; ++bd) {
                for (size_t k = kPadStart; k < kPadStart + kPadCount; ++k) {
                    CHECK_TRUE(loc_er[static_cast<size_t>(bd) * kQElems + k] == 0.0f, "rank-3 local pad zeroed");
                }
            }
        }
    }
    std::printf("  PASS: Early-Reserve seq_offset=2 matches seq_offset=1 bit-for-bit across all 4 ranks x 20 bands!\n");

    cudaFree(d_ctrl); cudaFree(d_ds); cudaFree(d_err);
    cudaFree(d_loc_ref); cudaFree(d_loc_er);
    for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) cudaFree(d_tx_slots[s]);
}

} // namespace

int main() {
    using namespace ds41::runtime;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    const int ovl_sm = std::max(1, sm_count - 2);
    const size_t hw_pin_max = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    const size_t hw_win_max = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    std::printf("Device: %s | SMs=%d (ovl=%d) | L2=%.1f MiB | persistMax=%.1f MiB | maxWin=%.1f MiB\n",
                prop.name, sm_count, ovl_sm,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                static_cast<double>(hw_pin_max) / (1024.0 * 1024.0),
                static_cast<double>(hw_win_max) / (1024.0 * 1024.0));

    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<true,  false>,            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, false>,            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<true,  true>,             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, true>,             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    // Pre-arm 13 MiB persisting L2 once for prefill tests/bench
    const size_t prearm = ds41::prefill_p24a::prearm_p24a_l2_pin_bytes(16384, hw_pin_max, hw_win_max, true, 13);
    if (prearm > 0u) CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prearm));

    // ---- 0. Early-Reserve GPU Schedule Test ----
    test_early_reserve_gpu();

    // ---- Allocate real 384-expert W2 weights (601.6 MB) + Shared W2 + Activations ----
    constexpr int kMa = 9344;
    constexpr int kMb = 7040;
    constexpr int kM  = kMa + kMb; // 16384
    const size_t w2_exp_bytes = static_cast<size_t>(kH) * (kI / 2);
    const size_t s2_exp_bytes = static_cast<size_t>(kH) * kKBlks;

    uint8_t *d_w2_slab = nullptr, *d_s2_slab = nullptr, *d_s2_comp_slab = nullptr;
    uint32_t *d_s2_comp_offs_slab = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w2_slab, static_cast<size_t>(kE) * w2_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_slab, static_cast<size_t>(kE) * s2_exp_bytes));

    std::mt19937 rng(20260424u);
    {
        std::vector<uint8_t> tmp(w2_exp_bytes * 8);
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<uint8_t>(rng());
        for (int e = 0; e < kE; e += 8) {
            CHECK_CUDA(cudaMemcpy(d_w2_slab + static_cast<size_t>(e) * w2_exp_bytes, tmp.data(),
                                  std::min(8, kE - e) * w2_exp_bytes, cudaMemcpyHostToDevice));
        }
    }
    std::vector<uint8_t> h_s2_raw, h_s2_comp;
    std::vector<uint32_t> h_s2_offs;
    std::vector<size_t> s2_exp_base;
    build_mixed_s2_modes(kE, h_s2_raw, h_s2_comp, h_s2_offs, s2_exp_base, rng);
    CHECK_CUDA(cudaMemcpy(d_s2_slab, h_s2_raw.data(), h_s2_raw.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s2_comp_slab, h_s2_comp.size()));
    CHECK_CUDA(cudaMemcpy(d_s2_comp_slab, h_s2_comp.data(), h_s2_comp.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_s2_comp_offs_slab, h_s2_offs.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_s2_comp_offs_slab, h_s2_offs.data(), h_s2_offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_w2p(kE), h_s2p(kE), h_s2cp(kE);
    std::vector<const uint32_t*> h_s2op(kE);
    for (int e = 0; e < kE; ++e) {
        h_w2p[e]  = d_w2_slab + static_cast<size_t>(e) * w2_exp_bytes;
        h_s2p[e]  = d_s2_slab + static_cast<size_t>(e) * s2_exp_bytes;
        h_s2cp[e] = d_s2_comp_slab + s2_exp_base[e];
        h_s2op[e] = d_s2_comp_offs_slab + static_cast<size_t>(e) * kH;
    }
    const uint8_t **d_w2p = nullptr, **d_s2p = nullptr, **d_s2cp = nullptr;
    const uint32_t **d_s2op = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w2p,  kE * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2p,  kE * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2cp, kE * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2op, kE * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_w2p,  h_w2p.data(),  kE * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2p,  h_s2p.data(),  kE * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2cp, h_s2cp.data(), kE * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2op, h_s2op.data(), kE * sizeof(void*), cudaMemcpyHostToDevice));

    // Routed activations (16384 * 6 * 576) + Shared activations & weights
    uint8_t *d_act_fp8 = nullptr, *d_act_sc = nullptr;
    uint8_t *d_sh_act = nullptr, *d_sh_asc = nullptr, *d_sh_w2 = nullptr, *d_sh_wsc = nullptr;
    const size_t act_bytes = static_cast<size_t>(kM) * kTopK * kI;
    const size_t asc_bytes = static_cast<size_t>(kM) * kTopK * kKBlks;
    const size_t sh_a_bytes = static_cast<size_t>(kM) * kI;
    const size_t sh_as_bytes = static_cast<size_t>(kM) * kKBlks;
    const size_t sh_w_bytes = static_cast<size_t>(kH) * kI;
    const size_t sh_ws_bytes = static_cast<size_t>(kH / 32) * kKBlks;
    CHECK_CUDA(cudaMalloc(&d_act_fp8, act_bytes));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  asc_bytes));
    CHECK_CUDA(cudaMalloc(&d_sh_act,  sh_a_bytes));
    CHECK_CUDA(cudaMalloc(&d_sh_asc,  sh_as_bytes));
    CHECK_CUDA(cudaMalloc(&d_sh_w2,   sh_w_bytes));
    CHECK_CUDA(cudaMalloc(&d_sh_wsc,  sh_ws_bytes));

    auto rand_fill_fp8 = [&](uint8_t* d_ptr, size_t n) {
        std::vector<uint8_t> h(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = static_cast<uint8_t>(rng() & 0x7Fu);
            if ((b & 0x78u) == 0x78u) b &= 0x6Fu; // avoid NaN/Inf FP8
            if (rng() & 1u) b |= 0x80u;
            h[i] = b;
        }
        CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n, cudaMemcpyHostToDevice));
    };
    auto rand_fill_sc = [&](uint8_t* d_ptr, size_t n) {
        std::vector<uint8_t> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = static_cast<uint8_t>(122u + (rng() % 10u));
        CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n, cudaMemcpyHostToDevice));
    };
    rand_fill_fp8(d_act_fp8, act_bytes);
    rand_fill_sc(d_act_sc, asc_bytes);
    rand_fill_fp8(d_sh_act, sh_a_bytes);
    rand_fill_sc(d_sh_asc, sh_as_bytes);
    rand_fill_fp8(d_sh_w2, sh_w_bytes);
    rand_fill_sc(d_sh_wsc, sh_ws_bytes);

    // Precomputed external shared_out (for Half A & Mode 4 Unified hybrid)
    float* d_sh_ext = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sh_ext, static_cast<size_t>(kM) * kH * sizeof(float)));
    {
        dim3 gr((kH + 127) / 128, (kM + 63) / 64);
        ref_shared_w2_band_kernel<<<gr, 256>>>(d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, d_sh_ext, kM, kH, 0, kH);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // Work buffers (band acc, tickets, ring_ds, local/TX outputs, L2 flush)
    // Use real cudaHostAllocMapped for Direct-MR TX slabs (matching GpuDirectRing + test_p16b_w2_gpu!)
    float *d_band_acc = nullptr, *d_loc_ref = nullptr, *d_loc_tst = nullptr;
    float *h_tx_ref = nullptr, *h_tx_tst = nullptr, *d_tx_ref = nullptr, *d_tx_tst = nullptr;
    uint32_t *d_ticket = nullptr, *d_ctr = nullptr;
    uint4* d_flush = nullptr;
    ds41::comm::GpuRingDevState *d_ring_ref = nullptr, *d_ring_tst = nullptr;
    const size_t max_q_elems = static_cast<size_t>((kM + 3) / 4) * 1024u; // covers 5x1024 @ 16K
    CHECK_CUDA(cudaMalloc(&d_band_acc, static_cast<size_t>(kM) * 1024u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ticket,   static_cast<size_t>(kM) * 4u * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ctr,      64u * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_loc_ref,  max_q_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_loc_tst,  max_q_elems * sizeof(float)));
    CHECK_CUDA(cudaHostAlloc(&h_tx_ref, 3u * max_q_elems * sizeof(float), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_tx_tst, 3u * max_q_elems * sizeof(float), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_tx_ref, h_tx_ref, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_tx_tst, h_tx_tst, 0));
    CHECK_CUDA(cudaMalloc(&d_ring_ref, sizeof(ds41::comm::GpuRingDevState)));
    CHECK_CUDA(cudaMalloc(&d_ring_tst, sizeof(ds41::comm::GpuRingDevState)));
    constexpr size_t kFlushU4 = (64u * 1024u * 1024u) / sizeof(uint4);
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_flush, 1, kFlushU4 * sizeof(uint4)));

    auto setup_ring = [&](ds41::comm::GpuRingDevState* d_rds, float* tx_buf, uint32_t rank) {
        ds41::comm::GpuRingDevState h{};
        h.self_rank = rank;
        h.fault_cached = 0u;
        for (uint32_t i = 0; i < ds41::comm::kGpuDirectRingSlots; ++i) {
            h.direct_tx_slot[i].tx_base   = tx_buf;
            h.direct_tx_slot[i].self_rank = rank;
            h.direct_tx_slot[i].slot_idx  = i;
            h.direct_tx_slot[i].ok        = 1u;
        }
        CHECK_CUDA(cudaMemcpy(d_rds, &h, sizeof(h), cudaMemcpyHostToDevice));
    };

    // ---- 1. 0-ULP Bit-Exact Parity Matrix across ALL 4 Ranks ----
    std::printf("\n=== GPU Test: 0-ULP Bit-Exact Parity Across All 4 Ranks ===\n");
    RoutingData rd_a = build_routing(kMa, true, 101u, 0);
    RoutingData rd_b = build_routing(kMb, true, 202u, 0);
    RoutingData rd_odd = build_routing(6869, true, 303u, 9344);
    RoutingData rd_u = build_routing(kM, true, 404u, 0);
    DevRouting dra, drb, drodd, dru;
    dra.upload(rd_a); drb.upload(rd_b); drodd.upload(rd_odd); dru.upload(rd_u);

    auto verify_case = [&](const char* name, const DevRouting& dr, int m_cur, int tok_sub,
                           int nt0, int nt_band, int forced_ng,
                           bool use_fused_sh, bool use_ext_sh, bool use_comp_s2,
                           int split_ma, int sh_ext_limit) {
        const int bcols = nt_band * 256;
        const int ma_sp = (split_ma > 0) ? ((split_ma + 3) / 4) : 0;
        const int mb_sp = (split_ma > 0) ? (((m_cur - split_ma) + 3) / 4) : 0;
        const int q_rows = (split_ma > 0) ? (ma_sp + mb_sp) : ((m_cur + 3) / 4);
        const size_t q_el = static_cast<size_t>(q_rows) * bcols;

        const uint8_t* const* s2p = use_comp_s2 ? d_s2cp : d_s2p;
        const uint32_t* const* s2op = use_comp_s2 ? d_s2op : nullptr;
        const float* sh_ext_ptr = use_ext_sh ? d_sh_ext : nullptr;

        for (uint32_t rank = 0; rank < 4u; ++rank) {
            setup_ring(d_ring_ref, d_tx_ref, rank);
            setup_ring(d_ring_tst, d_tx_tst, rank);
            CHECK_CUDA(cudaMemset(d_loc_ref, 0, q_el * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_loc_tst, 0, q_el * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_tx_ref,  0, 3u * q_el * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_tx_tst,  0, 3u * q_el * sizeof(float)));

            // Reference P16B (with ref_shared_w2_band_kernel when in-band!)
            CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(m_cur) * 4u * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 16u * sizeof(uint32_t)));
            bool ref_sh_inl = false;
            if (use_fused_sh) {
                // Multi-group reference: run per-group just like runtime sub_nt loop when forced_ng < nt_band
                for (int g0 = 0; g0 < nt_band; g0 += forced_ng) {
                    const int cur_nt = std::min(forced_ng, nt_band - g0);
                    dim3 gr((cur_nt * 256 + 127) / 128, (m_cur + 63) / 64);
                    ref_shared_w2_band_kernel<<<gr, 256>>>(
                        d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, d_band_acc,
                        m_cur, cur_nt * 256, (nt0 + g0) * 256, cur_nt * 256);
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<ovl_sm, 512, 65536>>>(
                        d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                        dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                        d_w2p, s2p, s2op, nullptr, d_band_acc, d_ticket, d_loc_ref, d_ctr + (g0 / forced_ng),
                        kH, nt0 + g0, cur_nt, bcols, nt0 * 256, true, cur_nt,
                        d_ring_ref, 0u, q_rows, split_ma, ma_sp, mb_sp,
                        0u, 0u, nullptr, nullptr, dr.d_ends, tok_sub, m_cur, -1, 0);
                }
            } else {
                if (sh_ext_limit > 0) {
                    ref_sh_inl = true;
                    const int mb_len = m_cur - sh_ext_limit;
                    dim3 gr((bcols + 127) / 128, (mb_len + 63) / 64);
                    ref_shared_w2_band_kernel<<<gr, 256>>>(
                        d_sh_act + static_cast<size_t>(sh_ext_limit) * kI,
                        d_sh_asc + static_cast<size_t>(sh_ext_limit) * kKBlks,
                        d_sh_w2, d_sh_wsc,
                        d_band_acc + static_cast<size_t>(sh_ext_limit) * bcols,
                        mb_len, bcols, nt0 * 256, bcols);
                }
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<ovl_sm, 512, 65536>>>(
                    d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                    dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                    d_w2p, s2p, s2op, sh_ext_ptr, d_band_acc, d_ticket, d_loc_ref, d_ctr,
                    kH, nt0, nt_band, bcols, nt0 * 256, ref_sh_inl, forced_ng,
                    d_ring_ref, 0u, q_rows, split_ma, ma_sp, mb_sp,
                    0u, 0u, nullptr, nullptr, dr.d_ends, tok_sub, m_cur, -1, sh_ext_limit);
            }

            // Pass 24A Kernel Under Test!
            CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(m_cur) * 4u * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 16u * sizeof(uint32_t)));
            if (use_fused_sh) {
                rt_prefill_moe_w2_p24a_kernel<true, true><<<ovl_sm, 512, 65536>>>(
                    d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                    dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                    d_w2p, s2p, s2op, nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr,
                    kH, nt0, nt_band, bcols, nt0 * 256, false, forced_ng,
                    d_ring_tst, 0u, q_rows, split_ma, ma_sp, mb_sp,
                    dr.d_ends, tok_sub, m_cur, -1, 0,
                    d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, m_cur);
            } else {
                if (sh_ext_limit > 0) {
                    const int mb_len = m_cur - sh_ext_limit;
                    dim3 gr((bcols + 127) / 128, (mb_len + 63) / 64);
                    ref_shared_w2_band_kernel<<<gr, 256>>>(
                        d_sh_act + static_cast<size_t>(sh_ext_limit) * kI,
                        d_sh_asc + static_cast<size_t>(sh_ext_limit) * kKBlks,
                        d_sh_w2, d_sh_wsc,
                        d_band_acc + static_cast<size_t>(sh_ext_limit) * bcols,
                        mb_len, bcols, nt0 * 256, bcols);
                }
                rt_prefill_moe_w2_p24a_kernel<true, false><<<ovl_sm, 512, 65536>>>(
                    d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                    dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                    d_w2p, s2p, s2op, sh_ext_ptr, d_band_acc, d_ticket, d_loc_tst, d_ctr,
                    kH, nt0, nt_band, bcols, nt0 * 256, (sh_ext_limit > 0), forced_ng,
                    d_ring_tst, 0u, q_rows, split_ma, ma_sp, mb_sp,
                    dr.d_ends, tok_sub, m_cur, -1, sh_ext_limit);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            // One terminal claim per worker CTA after all real jobs.
            int32_t routed_tiles = 0;
            uint32_t claims = 0;
            CHECK_CUDA(cudaMemcpy(&routed_tiles, dr.d_nt, sizeof(routed_tiles), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&claims, d_ctr, sizeof(claims), cudaMemcpyDeviceToHost));
            const int shared_tiles = use_fused_sh ? (m_cur + 127) / 128 : 0;
            const auto expected = static_cast<uint32_t>((routed_tiles + shared_tiles) * nt_band + ovl_sm);
            CHECK_TRUE(claims == expected, "P24A queue claimed padded jobs");

            std::vector<float> h_lref(q_el), h_ltst(q_el), h_tref(3u * q_el), h_ttst(3u * q_el);
            CHECK_CUDA(cudaMemcpy(h_lref.data(), d_loc_ref, q_el * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ltst.data(), d_loc_tst, q_el * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_tref.data(), d_tx_ref,  3u * q_el * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ttst.data(), d_tx_tst,  3u * q_el * sizeof(float), cudaMemcpyDeviceToHost));
            const size_t ldiff = count_bit_diffs(h_lref, h_ltst);
            const size_t tdiff = count_bit_diffs(h_tref, h_ttst);
            if (ldiff != 0u || tdiff != 0u) {
                std::fprintf(stderr, "FAIL %s rank=%u: loc_diff=%zu tx_diff=%zu\n", name, rank, ldiff, tdiff);
                std::exit(1);
            }
        }
        std::printf("  PASS [0-ULP 4/4 ranks]: %s (loc_diff=0, tx_diff=0)\n", name);
    };

    verify_case("Mode4-Split HalfA (Ma=9344, ext_sh, 10x512)",             dra,   kMa,  0,    4, 2, 2, false, true,  false, 0,   0);
    verify_case("Mode4-Split HalfB (Mb=7040, FUSE_SHARED, 10x512)",        drb,   kMb,  0,    6, 2, 2, true,  false, false, 0,   0);
    verify_case("Multi-Group FUSE_SHARED (Mb=7040, 5x1024, g_idx=0..1)",   drb,   kMb,  0,    4, 4, 2, true,  false, false, 0,   0);
    verify_case("Partial 3+1 fused group", drb, kMb, 0, 4, 4, 3, true, false, false, 0, 0);
    verify_case("Partial 3+1 external group", dra, kMa, 0, 4, 4, 3, false, true, false, 0, 0);
    verify_case("Odd-M + tok_sub + comp_s2 (Mb=6869, FUSE_SHARED, 10x512)",drodd, 6869, 9344, 2, 2, 2, true,  false, true,  0,   0);
    verify_case("Mode4-Unified Split-AB (M=16384, sh_ext_limit=Ma)",       dru,   kM,   0,    2, 2, 2, false, true,  true,  kMa, kMa);

    // ---- 2. BINV=1 Exactness (M=1 == M=16384 AND 8/8 Repeated Runs Byte-Identical!) ----
    std::printf("\n=== GPU Test: BINV=1 Determinism (M=1 == M=16384 & 8/8 Runs Byte-Identical) ===\n");
    {
        // Build M=16384 routing and extract token 0's exact 6 experts & activations into M=1!
        RoutingData rd_16k = build_routing(kM, true, 777u, 0);
        // Build M=1 routing containing ONLY token 0's exact 6 (expert, slot) entries
        RoutingData rd_1;
        rd_1.M = 1;
        rd_1.expert_offs.resize(kE + 1, 0);
        rd_1.expert_ends.resize(kE, 0);
        rd_1.active_exp.resize(kE);
        std::vector<int> tok0_src_rows;
        for (int e = 0; e < kE; ++e) {
            rd_1.active_exp[e] = e;
            rd_1.expert_offs[e] = static_cast<int32_t>(rd_1.expert_rows.size());
            for (int r = rd_16k.expert_offs[e]; r < rd_16k.expert_ends[e]; ++r) {
                if (rd_16k.expert_rows[r] == 0) {
                    rd_1.expert_rows.push_back(0);
                    rd_1.pair_slot.push_back(rd_16k.pair_slot[r]);
                    tok0_src_rows.push_back(r);
                }
            }
            rd_1.expert_ends[e] = static_cast<int32_t>(rd_1.expert_rows.size());
            if (rd_1.expert_ends[e] > rd_1.expert_offs[e]) {
                rd_1.tile_ei.push_back(e);
                rd_1.tile_moff.push_back(0);
            }
        }
        rd_1.expert_offs[kE] = static_cast<int32_t>(rd_1.expert_rows.size());
        rd_1.n_tiles = static_cast<int>(rd_1.tile_ei.size());
        CHECK_TRUE(tok0_src_rows.size() == kTopK, "token 0 must have 6 expert rows");

        uint8_t *d_act1 = nullptr, *d_asc1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_act1, kTopK * kI));
        CHECK_CUDA(cudaMalloc(&d_asc1, kTopK * kKBlks));
        for (int i = 0; i < kTopK; ++i) {
            CHECK_CUDA(cudaMemcpy(d_act1 + static_cast<size_t>(i) * kI,
                                  d_act_fp8 + static_cast<size_t>(tok0_src_rows[i]) * kI,
                                  kI, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_asc1 + static_cast<size_t>(i) * kKBlks,
                                  d_act_sc + static_cast<size_t>(tok0_src_rows[i]) * kKBlks,
                                  kKBlks, cudaMemcpyDeviceToDevice));
        }

        DevRouting dr16, dr1;
        dr16.upload(rd_16k);
        dr1.upload(rd_1);
        setup_ring(d_ring_ref, d_tx_ref, 0u); // rank 0 owns token 0!
        setup_ring(d_ring_tst, d_tx_tst, 0u);

        std::vector<float> tok0_m1(kH), tok0_m16k(kH);
        for (int bd = 0; bd < 10; ++bd) {
            const int nt0 = bd * 2;
            const int bcols = 512;
            CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kM) * 4u * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 16u * sizeof(uint32_t)));
            rt_prefill_moe_w2_p24a_kernel<true, true><<<ovl_sm, 512, 65536>>>(
                d_act1, d_asc1, dr1.d_rows, dr1.d_slot,
                dr1.d_offs, dr1.d_act, dr1.d_tei, dr1.d_tmo, dr1.d_nt,
                d_w2p, d_s2p, nullptr, nullptr, d_band_acc, d_ticket, d_loc_ref, d_ctr,
                kH, nt0, 2, bcols, nt0 * 256, false, 2,
                d_ring_ref, 0u, 1, 0, 0, 0, dr1.d_ends, 0, 1, -1, 0,
                d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, 1);

            CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kM) * 4u * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 16u * sizeof(uint32_t)));
            rt_prefill_moe_w2_p24a_kernel<true, true><<<ovl_sm, 512, 65536>>>(
                d_act_fp8, d_act_sc, dr16.d_rows, dr16.d_slot,
                dr16.d_offs, dr16.d_act, dr16.d_tei, dr16.d_tmo, dr16.d_nt,
                d_w2p, d_s2p, nullptr, nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr,
                kH, nt0, 2, bcols, nt0 * 256, false, 2,
                d_ring_tst, 0u, kM / 4, 0, 0, 0, dr16.d_ends, 0, kM, -1, 0,
                d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, kM);
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaMemcpy(&tok0_m1[bd * bcols],   d_loc_ref, bcols * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&tok0_m16k[bd * bcols], d_loc_tst, bcols * sizeof(float), cudaMemcpyDeviceToHost));
        }
        const size_t binv_diffs = count_bit_diffs(tok0_m1, tok0_m16k);
        CHECK_TRUE(binv_diffs == 0u, "BINV=1 M=1 vs M=16384 bit diff!");
        std::printf("  PASS [BINV=1]: M=1 == M=16384 token-0 exact across all %d cols (0 bit diffs)!\n", kH);

        // 8/8 repeated runs byte-identical at Mb=7040
        const int q_rows = (kMb + 3) / 4;
        const size_t q_el = static_cast<size_t>(q_rows) * 512u;
        std::vector<float> run0_loc(q_el), run0_tx(3u * q_el), cur_loc(q_el), cur_tx(3u * q_el);
        for (int rep = 0; rep < 8; ++rep) {
            CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kMb) * 4u * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 16u * sizeof(uint32_t)));
            rt_prefill_moe_w2_p24a_kernel<true, true><<<ovl_sm, 512, 65536>>>(
                d_act_fp8, d_act_sc, drb.d_rows, drb.d_slot,
                drb.d_offs, drb.d_act, drb.d_tei, drb.d_tmo, drb.d_nt,
                d_w2p, d_s2p, nullptr, nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr,
                kH, 4, 2, 512, 4 * 256, false, 2,
                d_ring_tst, 0u, q_rows, 0, 0, 0, drb.d_ends, 0, kMb, -1, 0,
                d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, kMb);
            CHECK_CUDA(cudaDeviceSynchronize());
            if (rep == 0) {
                CHECK_CUDA(cudaMemcpy(run0_loc.data(), d_loc_tst, q_el * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(run0_tx.data(),  d_tx_tst,  3u * q_el * sizeof(float), cudaMemcpyDeviceToHost));
            } else {
                CHECK_CUDA(cudaMemcpy(cur_loc.data(), d_loc_tst, q_el * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(cur_tx.data(),  d_tx_tst,  3u * q_el * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_TRUE(count_bit_diffs(run0_loc, cur_loc) == 0u, "8/8 repeated run loc diff");
                CHECK_TRUE(count_bit_diffs(run0_tx,  cur_tx)  == 0u, "8/8 repeated run tx diff");
            }
        }
        std::printf("  PASS [BINV=1]: 8/8 repeated runs byte-identical (loc_diff=0, tx_diff=0)!\n");
        cudaFree(d_act1); cudaFree(d_asc1);
        dr16.destroy(); dr1.destroy();
    }

    // ---- 3. Cold-L2 384-Expert Silicon Benchmark (64 MiB flush, Ma=9344 + Mb=7040 + shB, 46 SMs) ----
    std::printf("\n=== Cold-L2 384-Expert Silicon Benchmark (64 MiB Flush, Ma=9344 + Mb=7040 + shB, Direct-MR %d SMs) ===\n", ovl_sm);
    RoutingData rd_au = build_routing(kMa, false, 505u, 0);
    RoutingData rd_bu = build_routing(kMb, false, 606u, 0);
    DevRouting drau, drbu;
    drau.upload(rd_au); drbu.upload(rd_bu);

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    setup_ring(d_ring_tst, d_tx_tst, 0u);

    auto bench_half = [&](const DevRouting& dr, int m_cur, bool is_p24a, bool fused_sh,
                          bool with_ext_sh, bool with_inl_sh_ref, int n_bands, int l2_cap_mb) -> double {
        const int tpb = 20 / n_bands;
        const int bcols = tpb * 256;
        const int q_rows = (m_cur + 3) / 4;
        const size_t acc_bytes = static_cast<size_t>(m_cur) * 512u * sizeof(float); // nt_group=2 -> 512 cols

        const size_t cur_pin = (is_p24a && l2_cap_mb > 0)
            ? ds41::prefill_p24a::prearm_p24a_l2_pin_bytes(16384, hw_pin_max, hw_win_max, true, l2_cap_mb)
            : 0u;
        CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cur_pin));

        auto run_once = [&]() {
            flush_l2_kernel<<<(kFlushU4 + 255) / 256, 256, 0, st>>>(d_flush, kFlushU4);
            CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(m_cur) * 2u * sizeof(uint32_t), st));
            CHECK_CUDA(cudaMemsetAsync(d_ctr, 0, 32u * sizeof(uint32_t), st));
            if (is_p24a && cur_pin > 0u) {
                set_l2_pin_window(st, d_band_acc, acc_bytes, cur_pin, hw_win_max, l2_cap_mb);
            } else {
                set_l2_pin_window(st, nullptr, 0u, 0u, 0u, 0);
            }
            CHECK_CUDA(cudaEventRecord(ev0, st));
            int cidx = 0;
            for (int bd = 0; bd < n_bands; ++bd) {
                const int b_sm = (bd == 0) ? sm_count : ovl_sm;
                const int nt_begin = bd * tpb;
                if (is_p24a) {
                    if (fused_sh) {
                        rt_prefill_moe_w2_p24a_kernel<true, true><<<b_sm, 512, 65536, st>>>(
                            d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                            dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                            d_w2p, d_s2p, nullptr, nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr + (cidx++),
                            kH, nt_begin, tpb, bcols, nt_begin * 256, false, 2,
                            d_ring_tst, 0u, q_rows, 0, 0, 0, dr.d_ends, 0, m_cur, -1, 0,
                            d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, m_cur);
                    } else {
                        rt_prefill_moe_w2_p24a_kernel<true, false><<<b_sm, 512, 65536, st>>>(
                            d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                            dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                            d_w2p, d_s2p, nullptr, with_ext_sh ? d_sh_ext : nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr + (cidx++),
                            kH, nt_begin, tpb, bcols, nt_begin * 256, false, 2,
                            d_ring_tst, 0u, q_rows, 0, 0, 0, dr.d_ends, 0, m_cur);
                    }
                } else {
                    for (int nt0 = nt_begin; nt0 < nt_begin + tpb; nt0 += 2) {
                        const int cur_nt = std::min(2, nt_begin + tpb - nt0);
                        if (with_inl_sh_ref) {
                            dim3 gr((cur_nt * 256 + 127) / 128, (m_cur + 63) / 64);
                            ref_shared_w2_band_kernel<<<gr, 256, 0, st>>>(
                                d_sh_act, d_sh_asc, d_sh_w2, d_sh_wsc, d_band_acc,
                                m_cur, cur_nt * 256, nt0 * 256, cur_nt * 256);
                        }
                        rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<b_sm, 512, 65536, st>>>(
                            d_act_fp8, d_act_sc, dr.d_rows, dr.d_slot,
                            dr.d_offs, dr.d_act, dr.d_tei, dr.d_tmo, dr.d_nt,
                            d_w2p, d_s2p, nullptr, with_ext_sh ? d_sh_ext : nullptr, d_band_acc, d_ticket, d_loc_tst, d_ctr + (cidx++),
                            kH, nt0, cur_nt, bcols, nt_begin * 256, with_inl_sh_ref, cur_nt,
                            d_ring_tst, 0u, q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, dr.d_ends, 0, m_cur);
                    }
                }
            }
            CHECK_CUDA(cudaEventRecord(ev1, st));
            set_l2_pin_window(st, nullptr, 0u, 0u, 0u, 0);
            CHECK_CUDA(cudaStreamSynchronize(st));
        };

        // 2 warmup + 5 timed Cold-L2 runs (report median!)
        for (int w = 0; w < 2; ++w) run_once();
        std::vector<double> times;
        for (int r = 0; r < 5; ++r) {
            run_once();
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(static_cast<double>(ms));
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    // Total FLOPs per layer: routed W2 = 2 * 16384 * 6 * 576 * 5120 = 0.5800 TFLOP, shB = 2 * 7040 * 576 * 5120 = 0.0415 TFLOP
    constexpr double kRoutedFlopL = 2.0 * 16384.0 * 6.0 * 576.0 * 5120.0 * 1e-12;
    constexpr double kShBFlopL    = 2.0 * 7040.0 * 576.0 * 5120.0 * 1e-12;
    constexpr double kTotalFlopL  = kRoutedFlopL + kShBFlopL; // 0.6215 TFLOP/L

    for (int dist = 0; dist < 2; ++dist) {
        const char* dname = (dist == 0) ? "Zipf-0.85" : "Uniform";
        const DevRouting& ha = (dist == 0) ? dra : drau;
        const DevRouting& hb = (dist == 0) ? drb : drbu;

        const double base_a = bench_half(ha, kMa, false, false, true,  false, 10, 0);
        const double base_b = bench_half(hb, kMb, false, false, false, true,  10, 0);
        const double base_tot = base_a + base_b;

        const double p24_a10 = bench_half(ha, kMa, true,  false, true,  false, 10, 13);
        const double p24_b10 = bench_half(hb, kMb, true,  true,  false, false, 10, 13);
        const double p24_tot10 = p24_a10 + p24_b10;

        const double p24_a5 = bench_half(ha, kMa, true,  false, true,  false, 5, 13);
        const double p24_b5 = bench_half(hb, kMb, true,  true,  false, false, 5, 13);
        const double p24_tot5 = p24_a5 + p24_b5;

        std::printf("  [%s] Baseline P16B (10x512): A=%.3f + B(sh+rt)=%.3f = %.3f ms/L (%.1f ms/20L, %.1f TF)\n",
                    dname, base_a, base_b, base_tot, base_tot * 20.0, kTotalFlopL / (base_tot * 1e-3));
        std::printf("  [%s] Pass 24A      (10x512): A=%.3f + B(fused)=%.3f = %.3f ms/L (%.1f ms/20L, %.1f TF) | DELTA = %+.3f ms/L (%+.1f ms/20L)\n",
                    dname, p24_a10, p24_b10, p24_tot10, p24_tot10 * 20.0, kTotalFlopL / (p24_tot10 * 1e-3),
                    p24_tot10 - base_tot, (p24_tot10 - base_tot) * 20.0);
        std::printf("  [%s] Pass 24A      ( 5x1024): A=%.3f + B(fused)=%.3f = %.3f ms/L (%.1f ms/20L, %.1f TF) | DELTA = %+.3f ms/L (%+.1f ms/20L)\n",
                    dname, p24_a5, p24_b5, p24_tot5, p24_tot5 * 20.0, kTotalFlopL / (p24_tot5 * 1e-3),
                    p24_tot5 - base_tot, (p24_tot5 - base_tot) * 20.0);
    }

    // Reset persisting L2 limit to 0 before exit!
    if (prearm > 0u) CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u));

    std::printf("\nALL PASS 24A GPU 0-ULP, BINV=1, EARLY-RESERVE, AND COLD-L2 BENCHMARK CHECKS PASSED!\n");

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(st);
    dra.destroy(); drb.destroy(); drodd.destroy(); dru.destroy(); drau.destroy(); drbu.destroy();
    cudaFree(d_w2_slab); cudaFree(d_s2_slab); cudaFree(d_s2_comp_slab); cudaFree(d_s2_comp_offs_slab);
    cudaFree(d_w2p); cudaFree(d_s2p); cudaFree(d_s2cp); cudaFree(d_s2op);
    cudaFree(d_act_fp8); cudaFree(d_act_sc);
    cudaFree(d_sh_act); cudaFree(d_sh_asc); cudaFree(d_sh_w2); cudaFree(d_sh_wsc); cudaFree(d_sh_ext);
    cudaFree(d_band_acc); cudaFree(d_ticket); cudaFree(d_ctr);
    cudaFree(d_loc_ref); cudaFree(d_loc_tst); cudaFreeHost(h_tx_ref); cudaFreeHost(h_tx_tst);
    cudaFree(d_ring_ref); cudaFree(d_ring_tst); cudaFree(d_flush);
    return 0;
}

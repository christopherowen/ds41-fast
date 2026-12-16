// ============================================================================
// tests/bench_wormhole_roce.cu — Pass 15O Wormhole RoCE GB10 (sm_121a)
//   0-ULP Parity, Wave-Ordered shared_w2 Sync, Unpack/Reduce Parity, and
//   True Cold-DRAM Wave 0..3 Cut-Through Timing Benchmark
//
// Build on spark-02 (CUDA 13+ sm_121a):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -Iinclude tests/bench_wormhole_roce.cu -lpthread -o bench_wormhole_roce
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_wormhole_roce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#define CHECK_CUDA(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_e));                                 \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::wormhole;
using namespace ds41::decode_moe_opt;

constexpr int kH      = kHiddenSize;      // 5120
constexpr int kI      = kMoeInterPerRank; // 576
constexpr int kKBlks  = kI / 32;          // 18
constexpr int kW2RowB = kI / 2;           // 288
constexpr int kSMs    = 48;

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

__global__ void reset_u32_kernel(uint32_t* ptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *ptr = 0u;
}

__global__ void record_globaltimer_kernel(int64_t* out_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_ns = ds41::wormhole::detail::wh_globaltimer_ns();
    }
}

__global__ void baseline_stage_and_signal_f32_kernel(
    float* __restrict__ dst_tx,
    const float* __restrict__ src_f32,
    uint64_t elem_count,
    uint64_t* __restrict__ doorbell,
    uint64_t seq
) {
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t vec_n  = elem_count >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src_f32);
    float4* d4       = reinterpret_cast<float4*>(dst_tx);
    for (uint64_t i = tid; i < vec_n; i += stride) {
        __stcg(d4 + i, s4[i]);
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        ds41::comm::ds41_st_rel_sys_u64(doorbell, seq);
    }
}

// Mock wave-ordered `shared_w2` producer running on a concurrent `aux_stream`
// (writes `d_shared_out` wave-by-wave 0..3 and signals `shared_wave_ready[w]`)
__global__ void mock_shared_w2_wave_producer_kernel(
    const float* __restrict__ src_shared,
    float* __restrict__ dst_shared,
    WormholeSharedWaveSync* __restrict__ sync,
    int M,
    uint32_t delay_ns
) {
    constexpr int kCtasPerWave = 20; // 1280 / 64 = 20 CTAs/wave
    const int wave     = static_cast<int>(blockIdx.x) / kCtasPerWave;
    const int cta_in_w = static_cast<int>(blockIdx.x) - wave * kCtasPerWave;
    const int col0     = wave * kWormholeWaveCols + cta_in_w * 64;

    if (delay_ns > 0u && threadIdx.x == 0) {
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(delay_ns * static_cast<uint32_t>(wave + 1));
        #endif
    }
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        if (threadIdx.x < 64) {
            const size_t off = static_cast<size_t>(m) * kH + static_cast<size_t>(col0 + threadIdx.x);
            dst_shared[off] = src_shared[off];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        wormhole_shared_w2_signal_wave_cta_done(sync, wave, kCtasPerWave);
    }
}

// Realistic 384-expert W2 weight + hybrid-scale pool (> 566 MiB >> 24 MiB L2)
struct ExpertPoolW2 {
    uint8_t*  d_w2_blob  = nullptr;
    uint8_t*  d_s2_blob  = nullptr;
    uint32_t* d_s2_offs  = nullptr;

    uint8_t**  d_w2_ptrs = nullptr;
    uint8_t**  d_s2_ptrs = nullptr;
    uint32_t** d_s2_offs_ptrs = nullptr;

    size_t w2_bytes_per_exp = static_cast<size_t>(kH) * kW2RowB; // 1,474,560 B
    size_t s2_bytes_per_exp = 0;

    void init() {
        std::mt19937 rng(4242);
        // Build one template hybrid-scale table (~80% mode-1, ~19% mode-2, ~1% raw)
        std::vector<uint8_t> s2_tpl;
        std::vector<uint32_t> o2_tpl(kH, 0u);
        s2_tpl.reserve(static_cast<size_t>(kH) * 20u);
        for (int r = 0; r < kH; ++r) {
            o2_tpl[r] = static_cast<uint32_t>(s2_tpl.size());
            const int pct = static_cast<int>(rng() % 100u);
            if (pct < 80) {
                s2_tpl.push_back(1u);
                s2_tpl.push_back(static_cast<uint8_t>(122 + (rng() % 9u)));
                for (int b = 0; b < (kKBlks + 7) / 8; ++b) {
                    s2_tpl.push_back(static_cast<uint8_t>(rng() & 0xFFu));
                }
            } else if (pct < 99) {
                s2_tpl.push_back(2u);
                s2_tpl.push_back(static_cast<uint8_t>(121 + (rng() % 9u)));
                for (int b = 0; b < (kKBlks + 3) / 4; ++b) {
                    s2_tpl.push_back(static_cast<uint8_t>(rng() & 0xFFu));
                }
            } else {
                s2_tpl.push_back(0u);
                for (int k = 0; k < kKBlks; ++k) {
                    s2_tpl.push_back(static_cast<uint8_t>(120 + (rng() % 12u)));
                }
            }
        }
        while ((s2_tpl.size() & 15u) != 0u) s2_tpl.push_back(0u);
        s2_bytes_per_exp = s2_tpl.size();

        // Allocate full 384-expert pool (~566 MiB W2 weights -> 100% cold DRAM!)
        const size_t total_w2 = static_cast<size_t>(kNumRoutedExperts) * w2_bytes_per_exp;
        const size_t total_s2 = static_cast<size_t>(kNumRoutedExperts) * s2_bytes_per_exp;
        const size_t total_o2 = static_cast<size_t>(kNumRoutedExperts) * kH * sizeof(uint32_t);

        CHECK_CUDA(cudaMalloc(&d_w2_blob, total_w2));
        CHECK_CUDA(cudaMalloc(&d_s2_blob, total_s2));
        CHECK_CUDA(cudaMalloc(&d_s2_offs, total_o2));

        // Populate a 16-expert random tile and replicate across 384 experts with varied bytes
        std::vector<uint8_t> w2_chunk(16u * w2_bytes_per_exp);
        for (size_t i = 0; i < w2_chunk.size(); i += 4) {
            const uint32_t v = rng();
            std::memcpy(w2_chunk.data() + i, &v, 4);
        }
        for (int e0 = 0; e0 < kNumRoutedExperts; e0 += 16) {
            const int cnt = std::min(16, kNumRoutedExperts - e0);
            CHECK_CUDA(cudaMemcpy(d_w2_blob + static_cast<size_t>(e0) * w2_bytes_per_exp,
                                  w2_chunk.data(), static_cast<size_t>(cnt) * w2_bytes_per_exp,
                                  cudaMemcpyHostToDevice));
        }

        std::vector<uint8_t> s2_all(total_s2);
        std::vector<uint32_t> o2_all(static_cast<size_t>(kNumRoutedExperts) * kH);
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            std::memcpy(s2_all.data() + static_cast<size_t>(e) * s2_bytes_per_exp, s2_tpl.data(), s2_bytes_per_exp);
            std::memcpy(o2_all.data() + static_cast<size_t>(e) * kH, o2_tpl.data(), kH * sizeof(uint32_t));
        }
        CHECK_CUDA(cudaMemcpy(d_s2_blob, s2_all.data(), total_s2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_offs, o2_all.data(), total_o2, cudaMemcpyHostToDevice));

        std::vector<uint8_t*>  h_w2(kNumRoutedExperts);
        std::vector<uint8_t*>  h_s2(kNumRoutedExperts);
        std::vector<uint32_t*> h_o2(kNumRoutedExperts);
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            h_w2[e] = d_w2_blob + static_cast<size_t>(e) * w2_bytes_per_exp;
            h_s2[e] = d_s2_blob + static_cast<size_t>(e) * s2_bytes_per_exp;
            h_o2[e] = d_s2_offs + static_cast<size_t>(e) * kH;
        }
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, kNumRoutedExperts * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, kNumRoutedExperts * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_offs_ptrs, kNumRoutedExperts * sizeof(uint32_t*)));
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2.data(), kNumRoutedExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2.data(), kNumRoutedExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_offs_ptrs, h_o2.data(), kNumRoutedExperts * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_w2_blob);
        cudaFree(d_s2_blob);
        cudaFree(d_s2_offs);
        cudaFree(d_w2_ptrs);
        cudaFree(d_s2_ptrs);
        cudaFree(d_s2_offs_ptrs);
    }
};

struct RoutingCase {
    int M = 0;
    int n_act = 0;
    int32_t* d_expert_offs = nullptr;
    int32_t* d_active_exp  = nullptr;
    int32_t* d_num_active  = nullptr;
    int32_t* d_expert_rows = nullptr;
    uint8_t* d_pair_slot   = nullptr;
    uint8_t* d_act_fp8     = nullptr;
    uint8_t* d_act_scale   = nullptr;
    float*   d_shared_out  = nullptr;

    void init(int M_in, uint32_t seed, int exp_offset) {
        M = M_in;
        std::mt19937 rng(seed);
        // Generate realistic routing: 6 distinct experts per token (slots 0..5 in ascending expert ID order!)
        std::vector<std::vector<int>> exp_toks(kNumRoutedExperts);
        std::vector<std::vector<uint8_t>> exp_slots(kNumRoutedExperts);
        for (int tok = 0; tok < M; ++tok) {
            std::array<int, kTopK> eids{};
            int picked = 0;
            while (picked < kTopK) {
                const int e = (exp_offset + static_cast<int>(rng() % 128u)) % kNumRoutedExperts;
                bool dup = false;
                for (int j = 0; j < picked; ++j) if (eids[j] == e) dup = true;
                if (!dup) eids[picked++] = e;
            }
            std::sort(eids.begin(), eids.end());
            for (int s = 0; s < kTopK; ++s) {
                exp_toks[eids[s]].push_back(tok);
                exp_slots[eids[s]].push_back(static_cast<uint8_t>(s));
            }
        }

        std::vector<int32_t> h_active, h_offs, h_rows;
        std::vector<uint8_t> h_slots;
        h_offs.push_back(0);
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            if (exp_toks[e].empty()) continue;
            h_active.push_back(e);
            for (size_t i = 0; i < exp_toks[e].size(); ++i) {
                h_rows.push_back(exp_toks[e][i]);
                h_slots.push_back(exp_slots[e][i]);
            }
            h_offs.push_back(static_cast<int32_t>(h_rows.size()));
        }
        n_act = static_cast<int>(h_active.size());
        const int n_pairs = M * kTopK;

        std::vector<uint8_t> h_act_fp8(static_cast<size_t>(n_pairs) * kI);
        std::vector<uint8_t> h_act_sc(static_cast<size_t>(n_pairs) * kKBlks);
        std::vector<float>   h_shared(static_cast<size_t>(M) * kH);
        for (auto& v : h_act_fp8) {
            // Avoid NaN/Inf in E4M3 (0x7F / 0xFF)
            uint8_t b = static_cast<uint8_t>(rng() & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
            v = b;
        }
        for (auto& s : h_act_sc) s = static_cast<uint8_t>(122 + (rng() % 9u));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (auto& f : h_shared) f = dist(rng);

        CHECK_CUDA(cudaMalloc(&d_expert_offs, h_offs.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_active_exp,  h_active.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_active,  sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_rows, h_rows.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot,   h_slots.size() * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_act_fp8,     h_act_fp8.size()));
        CHECK_CUDA(cudaMalloc(&d_act_scale,   h_act_sc.size()));
        CHECK_CUDA(cudaMalloc(&d_shared_out,  h_shared.size() * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_expert_offs, h_offs.data(),   h_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_active_exp,  h_active.data(), h_active.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_active,  &n_act,          sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_rows, h_rows.data(),   h_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot,   h_slots.data(),  h_slots.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_fp8,     h_act_fp8.data(), h_act_fp8.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_scale,   h_act_sc.data(),  h_act_sc.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_shared_out,  h_shared.data(),  h_shared.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_expert_offs);
        cudaFree(d_active_exp);
        cudaFree(d_num_active);
        cudaFree(d_expert_rows);
        cudaFree(d_pair_slot);
        cudaFree(d_act_fp8);
        cudaFree(d_act_scale);
        cudaFree(d_shared_out);
    }
};

// ============================================================================
// 1. Verify 0-ULP GPU Parity for W2 Wormhole vs p13c + Shared-Wave Sync
// ============================================================================
void verify_w2_parity_and_shared_sync(const ExpertPoolW2& pool, cudaStream_t stream, cudaStream_t aux_stream) {
    std::printf("\n=== 1. GPU 0-ULP Parity: rt_moe_decode_w2_wormhole_p15o vs rt_moe_decode_w2_fast_p13c ===\n");

    WormholeSlabAllocator wh_alloc;
    WormholeSlabConfig scfg{};
    scfg.rank               = 0;
    scfg.world_size         = 4;
    scfg.slot_tx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_rx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_aux_bytes     = 1u * 1024u * 1024u;
    scfg.prefer_cuda_mapped = true;
    CHECK(wh_alloc.allocate(scfg), "WormholeSlabAllocator failed");
    const char* bname = (wh_alloc.backend() == ds41::comm::RingAllocBackend::CU_MEM_HOST_NUMA)
        ? "CU_MEM_HOST_NUMA"
        : ((wh_alloc.backend() == ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED)
            ? "CUDA_HOST_MAPPED" : "POSIX_MEMALIGN");
    std::printf("  Slab backend: %s\n", bname);

    WormholeSharedWaveSync* d_wave_sync = nullptr;
    CHECK_CUDA(cudaMalloc(&d_wave_sync, sizeof(WormholeSharedWaveSync)));
    CHECK_CUDA(cudaMemset(d_wave_sync, 0, sizeof(WormholeSharedWaveSync)));

    uint32_t* d_work_ctr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_work_ctr, sizeof(uint32_t)));

    for (int M : {1, 6, 16, 48, 64}) {
        RoutingCase rc;
        rc.init(M, 1000u + static_cast<uint32_t>(M), (M * 17) % 256);

        const size_t total = static_cast<size_t>(M) * kH;
        float* d_ref_out = nullptr;
        float* d_l2_scratch = nullptr;
        float* d_shared_live = nullptr;
        uint32_t* d_ticket = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ref_out, total * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_l2_scratch, total * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_shared_live, total * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(M) * (kH / 64) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * (kH / 64) * sizeof(uint32_t)));

        // Reference: rt_moe_decode_w2_fast_p13c_kernel
        CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, sizeof(uint32_t), stream));
        launch_decode_w2_fused_combine_p13c(
            rc.d_act_fp8, rc.d_act_scale,
            rc.d_expert_offs, rc.d_active_exp, rc.d_num_active,
            pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
            rc.d_expert_rows, rc.d_pair_slot, rc.d_shared_out,
            d_ref_out, d_ticket, d_work_ctr,
            M, kI, kH, kSMs, stream, /*pdl_override=*/0);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Wormhole direct-to-dev_tx_buf + wave-ordered shared_w2 on concurrent aux_stream!
        const WormholeMode mode = select_wormhole_mode(M, kH, true, true);
        const uint64_t expected_seq = wh_alloc.control_host()->gpu_seq_counter + 1ull;

        CHECK_CUDA(cudaMemsetAsync(d_shared_live, 0xFF, total * sizeof(float), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Launch wave-ordered shared_w2 on aux_stream (NO cudaStreamWaitEvent between aux_stream and stream!)
        mock_shared_w2_wave_producer_kernel<<<80, 64, 0, aux_stream>>>(
            rc.d_shared_out, d_shared_live, d_wave_sync, M, /*delay_ns=*/400u);

        ds41_wormhole_begin_op_kernel<false><<<1, 32, 0, stream>>>(
            wh_alloc.control_dev(), wh_alloc.dev_state(), mode, static_cast<uint32_t>(M));
        reset_u32_kernel<<<1, 1, 0, stream>>>(d_work_ctr);

        if (mode == WormholeMode::LOW_M_1HOP_AR) {
            launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_MAJOR>(
                rc.d_act_fp8, rc.d_act_scale,
                rc.d_expert_offs, rc.d_active_exp, rc.d_num_active,
                pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                rc.d_expert_rows, rc.d_pair_slot, d_shared_live,
                d_l2_scratch, d_ticket, d_work_ctr,
                M, kI, kH, kSMs, stream,
                wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                /*poll_shared_wave=*/true, nullptr, /*pdl_override=*/0);
        } else {
            launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                rc.d_act_fp8, rc.d_act_scale,
                rc.d_expert_offs, rc.d_active_exp, rc.d_num_active,
                pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                rc.d_expert_rows, rc.d_pair_slot, d_shared_live,
                d_l2_scratch, d_ticket, d_work_ctr,
                M, kI, kH, kSMs, stream,
                wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                /*poll_shared_wave=*/true, nullptr, /*pdl_override=*/0);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaStreamSynchronize(aux_stream));

        // Verify all 4 wave doorbells fired & wave_done self-reset to 0
        const uint32_t sidx = wormhole_slot_index(expected_seq, wh_alloc.control_host()->initial_seq);
        WormholeSlot& slot = wh_alloc.control_host()->slots[sidx];
        for (int w = 0; w < 4; ++w) {
            CHECK(slot.gpu_wave_ready_seq[w].seq == expected_seq,
                  "M=%d wave %d doorbell seq=%llu exp=%llu", M, w,
                  static_cast<unsigned long long>(slot.gpu_wave_ready_seq[w].seq),
                  static_cast<unsigned long long>(expected_seq));
        }
        WormholeSharedWaveSync h_sync{};
        CHECK_CUDA(cudaMemcpy(&h_sync, d_wave_sync, sizeof(h_sync), cudaMemcpyDeviceToHost));
        for (int w = 0; w < 4; ++w) {
            CHECK(h_sync.w2_wave_done[w] == 0u, "M=%d w2_wave_done[%d] did not self-reset!", M, w);
            CHECK(h_sync.shared_wave_ctas[w] == 0u, "M=%d shared_wave_ctas[%d] did not self-reset!", M, w);
        }

        // Compare EVERY single float bit-for-bit vs p13c reference!
        std::vector<float> h_ref(total);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref_out, total * sizeof(float), cudaMemcpyDeviceToHost));
        const auto* h_tx = reinterpret_cast<const float*>(slot.tx_buf);

        size_t diffs = 0u;
        for (int tok = 0; tok < M; ++tok) {
            for (int col = 0; col < kH; ++col) {
                const size_t ref_i = static_cast<size_t>(tok) * kH + static_cast<size_t>(col);
                const size_t tx_i  = (mode == WormholeMode::LOW_M_1HOP_AR)
                    ? wormhole_tx_index_low_m(M, tok, col)
                    : wormhole_tx_index_high_m(M, tok, col);
                if (f32_bits(h_tx[tx_i]) != f32_bits(h_ref[ref_i])) ++diffs;
            }
        }
        CHECK(diffs == 0u, "M=%d W2 Wormhole vs p13c bit diffs = %zu / %zu", M, diffs, total);
        std::printf("  [PASS] M=%2d (U=%3d exp, mode=%s, shared_wave_sync=ON): %zu / %zu bit diffs (0-ULP!)\n",
                    M, rc.n_act,
                    (mode == WormholeMode::LOW_M_1HOP_AR) ? "LOW_M_1HOP" : "HIGH_M_SUBQ",
                    diffs, total);

        // Release send credit so slot can rotate cleanly across >3 tests
        slot.send_done_seq = expected_seq;

        cudaFree(d_ref_out);
        cudaFree(d_l2_scratch);
        cudaFree(d_shared_live);
        cudaFree(d_ticket);
        rc.destroy();
    }

    cudaFree(d_work_ctr);
    cudaFree(d_wave_sync);
    wh_alloc.release();
}

// ============================================================================
// 2. Verify GPU `ds41_wormhole_unpack_bf16_reduce_kernel` (Low-M & High-M +
//    CUDA Graph Capture/Replay + POLL_PER_WAVE=true)
// ============================================================================
void verify_gpu_unpack_reduce_parity(cudaStream_t stream) {
    std::printf("\n=== 2. GPU 0-ULP Parity: ds41_wormhole_unpack_bf16_reduce_kernel (CUDA Graph Safe) ===\n");

    WormholeSlabAllocator wh_alloc;
    WormholeSlabConfig scfg{};
    scfg.rank               = 1; // Non-zero self_rank to verify K4 1-factorization mapping!
    scfg.world_size         = 4;
    scfg.slot_tx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_rx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_aux_bytes     = 1u * 1024u * 1024u;
    scfg.prefer_cuda_mapped = true;
    CHECK(wh_alloc.allocate(scfg), "WormholeSlabAllocator failed");
    const char* bname = (wh_alloc.backend() == ds41::comm::RingAllocBackend::CU_MEM_HOST_NUMA)
        ? "CU_MEM_HOST_NUMA"
        : ((wh_alloc.backend() == ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED)
            ? "CUDA_HOST_MAPPED" : "POSIX_MEMALIGN");
    std::printf("  Slab backend: %s\n", bname);
    wh_alloc.control_host()->direct_mr_enabled = 1u;
    wh_alloc.control_host()->rsbal_enabled     = 1u;
    CHECK(wh_alloc.sync_dev_state(), "sync_dev_state failed");

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    for (int M : {1, 6, 16, 48, 64}) {
        const WormholeMode mode = select_wormhole_mode(M, kH, true, true);
        const size_t total = static_cast<size_t>(M) * kH;
        const int self_rank = 1;

        std::array<std::vector<float>, 4> r_in;
        for (int r = 0; r < 4; ++r) {
            r_in[r].resize(total);
            for (size_t i = 0; i < total; ++i) r_in[r][i] = dist(rng);
        }
        std::vector<float> ref_f32(total);
        std::vector<uint16_t> ref_bf16(total);
        for (size_t i = 0; i < total; ++i) {
            ref_f32[i]  = (r_in[0][i] + r_in[1][i]) + (r_in[2][i] + r_in[3][i]);
            ref_bf16[i] = ds41::comm::float_to_bf16_rn(ref_f32[i]);
        }

        const uint64_t next_seq = wh_alloc.control_host()->gpu_seq_counter + 1ull;
        const uint32_t sidx = wormhole_slot_index(next_seq, wh_alloc.control_host()->initial_seq);
        WormholeSlot& slot = wh_alloc.control_host()->slots[sidx];

        // Populate coherent slot buffers exactly as RoCE proxy delivers them
        if (mode == WormholeMode::LOW_M_1HOP_AR) {
            for (int r = 0; r < 4; ++r) {
                float* dst = (r == self_rank)
                    ? reinterpret_cast<float*>(slot.tx_buf)
                    : reinterpret_cast<float*>(slot.rx_buf[ds41::comm::ring_peer_index(self_rank, r)]);
                for (int tok = 0; tok < M; ++tok) {
                    for (int col = 0; col < kH; ++col) {
                        dst[wormhole_tx_index_low_m(M, tok, col)] = r_in[r][static_cast<size_t>(tok) * kH + col];
                    }
                }
            }
        } else {
            for (int owner = 0; owner < 4; ++owner) {
                uint16_t* dst = (owner == self_rank)
                    ? reinterpret_cast<uint16_t*>(slot.aux_buf)
                    : reinterpret_cast<uint16_t*>(slot.rx_buf[ds41::comm::ring_peer_index(self_rank, owner)]);
                for (int w = 0; w < 4; ++w) {
                    for (int tok = 0; tok < M; ++tok) {
                        for (int c_in_q = 0; c_in_q < kWormholeSubQuarterCols; ++c_in_q) {
                            const int col = w * kWormholeWaveCols + owner * kWormholeSubQuarterCols + c_in_q;
                            dst[wormhole_subq_buf_index(M, tok, w, c_in_q)] =
                                ref_bf16[static_cast<size_t>(tok) * kH + col];
                        }
                    }
                }
            }
        }

        // Release all wave RX flags + local aux flags for `next_seq`
        for (int w = 0; w < 4; ++w) {
            slot.local_wave_aux_ready_seq[w].seq = next_seq;
            for (int k = 0; k < 3; ++k) {
                slot.peer_wave_rx_flag[k][w][0].seq = next_seq;
                slot.peer_wave_rx_flag[k][w][1].seq = next_seq;
            }
        }
        slot.send_done_seq = next_seq;

        __nv_bfloat16* d_out_bf16 = nullptr;
        float* d_out_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_out_bf16, total * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_f32,  total * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_out_bf16, 0, total * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_out_f32,  0, total * sizeof(float)));

        // Capture begin_op + wait + unpack into a CUDA Graph and execute!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ds41_wormhole_begin_op_kernel<false><<<1, 32, 0, stream>>>(
            wh_alloc.control_dev(), wh_alloc.dev_state(), mode, static_cast<uint32_t>(M));
        launch_wormhole_wait_and_unpack(
            wh_alloc.control_dev(), wh_alloc.dev_state(),
            d_out_bf16, (mode == WormholeMode::LOW_M_1HOP_AR) ? d_out_f32 : nullptr,
            M, stream, /*seq_lag=*/0ull, /*use_pdl=*/false);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_bf16(total);
        CHECK_CUDA(cudaMemcpy(h_bf16.data(), d_out_bf16, total * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        size_t bf16_diffs = 0u, f32_diffs = 0u;
        for (size_t i = 0; i < total; ++i) {
            if (h_bf16[i] != ref_bf16[i]) ++bf16_diffs;
        }
        if (mode == WormholeMode::LOW_M_1HOP_AR) {
            std::vector<float> h_f32(total);
            CHECK_CUDA(cudaMemcpy(h_f32.data(), d_out_f32, total * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < total; ++i) {
                if (f32_bits(h_f32[i]) != f32_bits(ref_f32[i])) ++f32_diffs;
            }
        }
        CHECK(bf16_diffs == 0u && f32_diffs == 0u,
              "M=%d GPU unpack/reduce diffs: bf16=%zu f32=%zu", M, bf16_diffs, f32_diffs);

        // Also test standalone POLL_PER_WAVE=true kernel directly!
        CHECK_CUDA(cudaMemsetAsync(d_out_bf16, 0, total * sizeof(__nv_bfloat16), stream));
        ds41_wormhole_unpack_bf16_reduce_kernel<false, true><<<dim3(4, 4), 256, 0, stream>>>(
            wh_alloc.control_dev(), wh_alloc.dev_state(), d_out_bf16, nullptr, 0ull);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_bf16.data(), d_out_bf16, total * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < total; ++i) {
            CHECK(h_bf16[i] == ref_bf16[i], "POLL_PER_WAVE mismatch M=%d i=%zu", M, i);
        }

        std::printf("  [PASS] M=%2d (rank=1, mode=%s, CUDA Graph + POLL_PER_WAVE): %zu / %zu BF16 diffs, %zu / %zu FP32 diffs\n",
                    M, (mode == WormholeMode::LOW_M_1HOP_AR) ? "LOW_M_1HOP" : "HIGH_M_SUBQ",
                    bf16_diffs, total, f32_diffs, total);

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_out_bf16);
        cudaFree(d_out_f32);
    }

    wh_alloc.release();
}

// ============================================================================
// 3. Cold-DRAM Multi-Layer CUDA Graph Latency & Exact Wave 0..3 Timestamps
//    (Plus Live Grace CPU NVLink-C2C Wave Arrival Latency!)
// ============================================================================
void bench_cold_dram_wave_cutthrough(const ExpertPoolW2& pool, cudaStream_t stream) {
    std::printf("\n=== 3. True Cold-DRAM W2 Latency & Exact Wave 0..3 Cut-Through Timing (GB10 sm_121a) ===\n");
    std::printf("  %-4s %-5s %-8s %-10s %-8s %-8s | %-42s | %-28s\n",
                "M", "U_exp", "p13c", "p13c+stg", "p15o", "vs+stg",
                "GPU Wave Arrival us (% of W2) [W0/W1/W2/W3]",
                "Grace CPU C2C Wave0..3 (us)");
    std::printf("  %s\n", std::string(126, '-').c_str());

    WormholeSlabAllocator wh_alloc;
    WormholeSlabConfig scfg{};
    scfg.rank               = 0;
    scfg.world_size         = 4;
    scfg.slot_tx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_rx_bytes      = 4u * 1024u * 1024u;
    scfg.slot_aux_bytes     = 1u * 1024u * 1024u;
    scfg.prefer_cuda_mapped = true;
    CHECK(wh_alloc.allocate(scfg), "WormholeSlabAllocator failed");
    const char* bname = (wh_alloc.backend() == ds41::comm::RingAllocBackend::CU_MEM_HOST_NUMA)
        ? "CU_MEM_HOST_NUMA"
        : ((wh_alloc.backend() == ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED)
            ? "CUDA_HOST_MAPPED" : "POSIX_MEMALIGN");
    std::printf("  Slab backend: %s\n", bname);

    WormholeSharedWaveSync* d_wave_sync = nullptr;
    CHECK_CUDA(cudaMalloc(&d_wave_sync, sizeof(WormholeSharedWaveSync)));
    CHECK_CUDA(cudaMemset(d_wave_sync, 0, sizeof(WormholeSharedWaveSync)));

    uint32_t* d_work_ctr = nullptr;
    int64_t*  d_t_start  = nullptr;
    int64_t*  d_w_clocks = nullptr;
    CHECK_CUDA(cudaMalloc(&d_work_ctr, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_t_start,  sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_w_clocks, 4 * sizeof(int64_t)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (int M : {1, 6, 16, 48, 64}) {
        const int n_layers = (M <= 6) ? 8 : 4;
        std::vector<RoutingCase> layers(n_layers);
        double avg_u = 0.0;
        for (int l = 0; l < n_layers; ++l) {
            layers[l].init(M, 5000u + static_cast<uint32_t>(M * 31 + l * 97), (l * 48) % kNumRoutedExperts);
            avg_u += layers[l].n_act;
        }
        avg_u /= n_layers;

        const size_t total = static_cast<size_t>(M) * kH;
        float* d_out = nullptr;
        uint32_t* d_ticket = nullptr;
        CHECK_CUDA(cudaMalloc(&d_out, total * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(M) * (kH / 64) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * (kH / 64) * sizeof(uint32_t)));

        const WormholeMode mode = select_wormhole_mode(M, kH, true, true);

        // --- Graph A: Baseline rt_moe_decode_w2_fast_p13c_kernel ---
        cudaGraph_t g_base = nullptr;
        cudaGraphExec_t e_base = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < n_layers; ++l) {
            reset_u32_kernel<<<1, 1, 0, stream>>>(d_work_ctr);
            launch_decode_w2_fused_combine_p13c(
                layers[l].d_act_fp8, layers[l].d_act_scale,
                layers[l].d_expert_offs, layers[l].d_active_exp, layers[l].d_num_active,
                pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                layers[l].d_expert_rows, layers[l].d_pair_slot, layers[l].d_shared_out,
                d_out, d_ticket, d_work_ctr,
                M, kI, kH, kSMs, stream, /*pdl_override=*/0);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_base));
        CHECK_CUDA(cudaGraphInstantiate(&e_base, g_base, nullptr, nullptr, 0));

        // --- Graph A2: Baseline p13c + stage_and_signal (actual pre-Wormhole GPU work!) ---
        cudaGraph_t g_base_stg = nullptr;
        cudaGraphExec_t e_base_stg = nullptr;
        float* tx_dev0 = reinterpret_cast<float*>(wh_alloc.control_host()->slots[0].dev_tx_buf);
        uint64_t* db_dev0 = &wh_alloc.control_dev()->slots[0].gpu_wave_ready_seq[0].seq;
        const int stg_grid = (M <= 6) ? 1 : 48;
        const int stg_blk  = (M <= 6) ? 1024 : 256;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < n_layers; ++l) {
            reset_u32_kernel<<<1, 1, 0, stream>>>(d_work_ctr);
            launch_decode_w2_fused_combine_p13c(
                layers[l].d_act_fp8, layers[l].d_act_scale,
                layers[l].d_expert_offs, layers[l].d_active_exp, layers[l].d_num_active,
                pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                layers[l].d_expert_rows, layers[l].d_pair_slot, layers[l].d_shared_out,
                d_out, d_ticket, d_work_ctr,
                M, kI, kH, kSMs, stream, /*pdl_override=*/0);
            baseline_stage_and_signal_f32_kernel<<<stg_grid, stg_blk, 0, stream>>>(
                tx_dev0, d_out, static_cast<uint64_t>(total), db_dev0, static_cast<uint64_t>(l + 1));
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_base_stg));
        CHECK_CUDA(cudaGraphInstantiate(&e_base_stg, g_base_stg, nullptr, nullptr, 0));

        // --- Graph B: Wormhole rt_moe_decode_w2_wormhole_p15o_kernel (direct-to-dev_tx_buf + doorbells!) ---
        // Note: direct_mr_enabled=0 so begin_op doesn't stall on a live NIC proxy during pure W2 timing.
        wh_alloc.control_host()->direct_mr_enabled = 0u;
        CHECK(wh_alloc.sync_dev_state(), "sync_dev_state");

        cudaGraph_t g_wh = nullptr;
        cudaGraphExec_t e_wh = nullptr;
        // Pre-arm once for pure W2 timing; in production `begin_op` runs before W1W3 (0 cost on W2!)
        ds41_wormhole_begin_op_kernel<false><<<1, 32, 0, stream>>>(
            wh_alloc.control_dev(), wh_alloc.dev_state(), mode, static_cast<uint32_t>(M));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < n_layers; ++l) {
            reset_u32_kernel<<<1, 1, 0, stream>>>(d_work_ctr);
            if (l == n_layers - 1) {
                record_globaltimer_kernel<<<1, 1, 0, stream>>>(d_t_start);
            }
            int64_t* clk_ptr = (l == n_layers - 1) ? d_w_clocks : nullptr;
            if (mode == WormholeMode::LOW_M_1HOP_AR) {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_MAJOR>(
                    layers[l].d_act_fp8, layers[l].d_act_scale,
                    layers[l].d_expert_offs, layers[l].d_active_exp, layers[l].d_num_active,
                    pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                    layers[l].d_expert_rows, layers[l].d_pair_slot, layers[l].d_shared_out,
                    d_out, d_ticket, d_work_ctr,
                    M, kI, kH, kSMs, stream,
                    wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                    /*poll_shared_wave=*/false, clk_ptr, /*pdl_override=*/0);
            } else {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                    layers[l].d_act_fp8, layers[l].d_act_scale,
                    layers[l].d_expert_offs, layers[l].d_active_exp, layers[l].d_num_active,
                    pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                    layers[l].d_expert_rows, layers[l].d_pair_slot, layers[l].d_shared_out,
                    d_out, d_ticket, d_work_ctr,
                    M, kI, kH, kSMs, stream,
                    wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                    /*poll_shared_wave=*/false, clk_ptr, /*pdl_override=*/0);
            }
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_wh));
        CHECK_CUDA(cudaGraphInstantiate(&e_wh, g_wh, nullptr, nullptr, 0));

        // Warmup
        for (int i = 0; i < 8; ++i) {
            CHECK_CUDA(cudaGraphLaunch(e_base, stream));
            CHECK_CUDA(cudaGraphLaunch(e_base_stg, stream));
            CHECK_CUDA(cudaGraphLaunch(e_wh, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        constexpr int kIters = 30;
        std::vector<double> base_us, base_stg_us, wh_us;
        std::array<std::vector<double>, 4> wave_gpu_us;

        for (int it = 0; it < kIters; ++it) {
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(e_base, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            base_us.push_back(static_cast<double>(ms) * 1000.0 / n_layers);

            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(e_base_stg, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            base_stg_us.push_back(static_cast<double>(ms) * 1000.0 / n_layers);

            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(e_wh, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            wh_us.push_back(static_cast<double>(ms) * 1000.0 / n_layers);

            int64_t h_t0 = 0;
            int64_t h_wc[4]{0, 0, 0, 0};
            CHECK_CUDA(cudaMemcpy(&h_t0, d_t_start, sizeof(int64_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_wc, d_w_clocks, 4 * sizeof(int64_t), cudaMemcpyDeviceToHost));
            for (int w = 0; w < 4; ++w) {
                wave_gpu_us[w].push_back(static_cast<double>(h_wc[w] - h_t0) / 1000.0);
            }
        }

        auto median_of = [](std::vector<double>& v) -> double {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double med_base     = median_of(base_us);
        const double med_base_stg = median_of(base_stg_us);
        const double med_wh       = median_of(wh_us);
        double med_w[4];
        for (int w = 0; w < 4; ++w) med_w[w] = median_of(wave_gpu_us[w]);

        // Live Grace CPU NVLink-C2C Wave 0..3 doorbell observation (measures true CPU wakeup delta!)
        double cpu_rel_us[4]{0.0, 0.0, 0.0, 0.0};
        {
            // Flush L2 with 1 full baseline graph pass first so the single W2 launch is cold DRAM
            CHECK_CUDA(cudaGraphLaunch(e_base, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const uint64_t target_seq = wh_alloc.control_host()->gpu_seq_counter + 1ull;
            const uint32_t sidx = wormhole_slot_index(target_seq, wh_alloc.control_host()->initial_seq);
            WormholeSlot& slot = wh_alloc.control_host()->slots[sidx];

            std::atomic<bool> poller_ready{false};
            std::chrono::steady_clock::time_point t_cpu_wave[4];
            std::thread poller([&]() {
                poller_ready.store(true, std::memory_order_release);
                bool seen[4]{false, false, false, false};
                int cnt = 0;
                while (cnt < 4) {
                    for (int w = 0; w < 4; ++w) {
                        if (!seen[w] && ds41::comm::ring_seq_reached(
                                ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq),
                                target_seq)) {
                            t_cpu_wave[w] = std::chrono::steady_clock::now();
                            seen[w] = true;
                            ++cnt;
                        }
                    }
                    ds41::comm::ring_cpu_pause();
                }
            });
            while (!poller_ready.load(std::memory_order_acquire)) {}

            ds41_wormhole_begin_op_kernel<false><<<1, 32, 0, stream>>>(
                wh_alloc.control_dev(), wh_alloc.dev_state(), mode, static_cast<uint32_t>(M));
            reset_u32_kernel<<<1, 1, 0, stream>>>(d_work_ctr);
            if (mode == WormholeMode::LOW_M_1HOP_AR) {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_MAJOR>(
                    layers[0].d_act_fp8, layers[0].d_act_scale,
                    layers[0].d_expert_offs, layers[0].d_active_exp, layers[0].d_num_active,
                    pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                    layers[0].d_expert_rows, layers[0].d_pair_slot, layers[0].d_shared_out,
                    d_out, d_ticket, d_work_ctr,
                    M, kI, kH, kSMs, stream,
                    wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                    false, nullptr, 0);
            } else {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                    layers[0].d_act_fp8, layers[0].d_act_scale,
                    layers[0].d_expert_offs, layers[0].d_active_exp, layers[0].d_num_active,
                    pool.d_w2_ptrs, pool.d_s2_ptrs, pool.d_s2_offs_ptrs,
                    layers[0].d_expert_rows, layers[0].d_pair_slot, layers[0].d_shared_out,
                    d_out, d_ticket, d_work_ctr,
                    M, kI, kH, kSMs, stream,
                    wh_alloc.control_dev(), wh_alloc.dev_state(), d_wave_sync,
                    false, nullptr, 0);
            }
            poller.join();
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int w = 0; w < 4; ++w) {
                cpu_rel_us[w] = std::chrono::duration<double, std::micro>(t_cpu_wave[w] - t_cpu_wave[0]).count();
            }
        }

        const double pct0 = 100.0 * med_w[0] / med_w[3];
        const double pct1 = 100.0 * med_w[1] / med_w[3];
        const double pct2 = 100.0 * med_w[2] / med_w[3];
        const double delta_stg_pct = 100.0 * (med_wh - med_base_stg) / med_base_stg;

        std::printf("  %-4d %-5.1f %-8.2f %-10.2f %-8.2f %+6.2f%% | %5.1f(%2.0f%%) / %5.1f(%2.0f%%) / %5.1f(%2.0f%%) / %5.1f | +0 / +%4.1f / +%5.1f / +%5.1f\n",
                    M, avg_u, med_base, med_base_stg, med_wh, delta_stg_pct,
                    med_w[0], pct0, med_w[1], pct1, med_w[2], pct2, med_w[3],
                    cpu_rel_us[1], cpu_rel_us[2], cpu_rel_us[3]);

        cudaGraphExecDestroy(e_base);
        cudaGraphDestroy(g_base);
        cudaGraphExecDestroy(e_base_stg);
        cudaGraphDestroy(g_base_stg);
        cudaGraphExecDestroy(e_wh);
        cudaGraphDestroy(g_wh);
        cudaFree(d_out);
        cudaFree(d_ticket);
        for (auto& l : layers) l.destroy();
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_work_ctr);
    cudaFree(d_t_start);
    cudaFree(d_w_clocks);
    cudaFree(d_wave_sync);
    wh_alloc.release();
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GB10 Wormhole RoCE Benchmark: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream = nullptr, aux_stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaStreamCreate(&aux_stream));

    ExpertPoolW2 pool;
    pool.init();

    verify_w2_parity_and_shared_sync(pool, stream, aux_stream);
    verify_gpu_unpack_reduce_parity(stream);
    bench_cold_dram_wave_cutthrough(pool, stream);

    pool.destroy();
    cudaStreamDestroy(stream);
    cudaStreamDestroy(aux_stream);
    std::printf("\nALL GB10 WORMHOLE ROCE CHECKS & BENCHMARKS PASSED!\n");
    return 0;
}

// ============================================================================
// tests/bench_p16m_pp_xray.cu — Pass 16M Real-Weights GB10 L0..L19 Ping-Pong
//   X-Ray Benchmark (Pure-GPU Compute + Realistic Dual-Stream 200G RoCE Sim
//   + Real Direct-MR Slot-5 TX Ring Slab!)
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_tp4_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(_e));                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,  \
                         (msg));                                                \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// Exact GPU-side non-blocking delay kernel on `comm_stream_` using globaltimer
// (1 ns resolution on Blackwell GB10!) to simulate realistic 4-Spark RoCE wire
// latency without stalling host launch or blocking `stream_`!
__global__ void sim_roce_delay_ns_kernel(uint64_t delay_ns) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (delay_ns == 0ull) return;
    uint64_t t0 = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (true) {
        uint64_t t1 = 0ull;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 >= delay_ns) break;
    }
}

__global__ void mock_dmr_reserve_kernel(
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t desc_idx
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || !ds) return;
    const uint32_t di = desc_idx % ds41::comm::kGpuDirectRingSlots;
    const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
    const uint32_t sidx = static_cast<uint32_t>((next_seq - ds->initial_seq - 1ull) % ds41::comm::kGpuDirectRingSlots);
    ds->direct_tx_slot[di].tx_base    = reinterpret_cast<float*>(ds->tx_buf[sidx]);
    ds->direct_tx_slot[di].self_rank  = ds->self_rank;
    ds->direct_tx_slot[di].slot_idx   = sidx;
    ds->direct_tx_slot[di].ok         = 1u;
    ds->direct_tx_slot[di].reserved0  = 0u;
    ds->direct_tx_slot[di].target_seq = next_seq;
}

__global__ void mock_dmr_signal_kernel(
    ds41::comm::GpuRingDevState* __restrict__ ds
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || !ds) return;
    ds->gpu_seq_counter += 1ull;
}

__global__ void mock_rs_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t q_elems
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < q_elems; i += stride) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

struct MockRoceComm {
    double roce_gbps = 0.0; // 0 = zero-wire-delay pure-GPU; e.g. 18.0 = 4-Spark dual-rail RoCE
    double lat_us    = 15.0;
    bool   dmr_on    = true;
    int    dmr_comm_blocks = 16;

    ds41::comm::GpuDirectRingAllocator ring_alloc;
    cudaStream_t wire_stream = nullptr;
    cudaEvent_t  sig_ev[ds41::comm::kGpuDirectRingSlots]{};
    cudaEvent_t  rx_ev[ds41::comm::kGpuDirectRingSlots]{};
    uint64_t     host_seq_counter = 0ull;

    void init(bool enable_dmr) {
        dmr_on = enable_dmr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&wire_stream, cudaStreamNonBlocking));
        for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
            CHECK_CUDA(cudaEventCreateWithFlags(&sig_ev[s], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&rx_ev[s], cudaEventDisableTiming));
        }
        if (dmr_on) {
            ds41::comm::GpuDirectRingSlabConfig scfg{};
            scfg.rank = 0;
            scfg.world_size = 4;
            scfg.prefer_cu_mem_host_numa = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback = false;
            CHECK_TRUE(ring_alloc.allocate_ring_slab(scfg), "allocate_ring_slab failed");
            // Initialize RX buffers to zero so reduce reads valid floats
            auto* ctrl = ring_alloc.control_host();
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                for (uint32_t p = 0; p < ds41::comm::kGpuDirectRingPeers; ++p) {
                    if (ctrl->slots[s].dev_rx_buf[p]) {
                        CHECK_CUDA(cudaMemset(ctrl->slots[s].dev_rx_buf[p], 0, scfg.slot_rx_bytes));
                    }
                }
            }
            CHECK_TRUE(ring_alloc.sync_dev_state(), "sync_dev_state failed");
        }
    }

    uint64_t wire_delay_ns(size_t peer_bytes_total) const noexcept {
        if (roce_gbps <= 0.0 || peer_bytes_total == 0u) return 0ull;
        const double ns = (static_cast<double>(peer_bytes_total) / roce_gbps) + lat_us * 1000.0;
        return static_cast<uint64_t>(ns);
    }

    ds41::runtime::Tp4CommHooks make_hooks() {
        ds41::runtime::Tp4CommHooks h{};
        h.sp_prefill_enabled = true;
        h.ring_direct_a2a_active = dmr_on;
        h.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) { return true; };
        h.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) { return true; };
        h.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) { return true; };
        h.allgather_bytes = [this](const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t) -> bool {
            // Replicate rank 0's quarter into quarters 1..3 so all ranks' slots have valid non-zero data!
            if (d_in_q && d_out_full && qb > 0u) {
                const uint8_t* src = static_cast<const uint8_t*>(d_in_q);
                uint8_t* dst = static_cast<uint8_t*>(d_out_full);
                for (int r = 0; r < 4; ++r) {
                    uint8_t* dr = dst + static_cast<size_t>(r) * qb;
                    if (dr != src) {
                        (void)cudaMemcpyAsync(dr, src, qb, cudaMemcpyDeviceToDevice, s);
                    }
                }
            }
            const uint64_t ns = wire_delay_ns(3u * qb);
            if (ns > 0ull) sim_roce_delay_ns_kernel<<<1, 1, 0, s>>>(ns);
            return true;
        };
        h.alltoall_bytes = [this](const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t) -> bool {
            if (d_in_4q && d_out_4q && qb > 0u && d_in_4q != d_out_4q) {
                (void)cudaMemcpyAsync(d_out_4q, d_in_4q, 4u * qb, cudaMemcpyDeviceToDevice, s);
            }
            const uint64_t ns = wire_delay_ns(3u * qb);
            if (ns > 0ull) sim_roce_delay_ns_kernel<<<1, 1, 0, s>>>(ns);
            return true;
        };
        h.reducescatter_f32_to_bf16 = [this](
            const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t
        ) -> bool {
            const size_t q = total_elems / 4u;
            const uint64_t ns = wire_delay_ns(3u * q * sizeof(float));
            if (ns > 0ull) sim_roce_delay_ns_kernel<<<1, 1, 0, s>>>(ns);
            if (d_in && d_out_bf16 && q > 0u) {
                mock_rs_f32_to_bf16_kernel<<<8, 256, 0, s>>>(d_in, reinterpret_cast<__nv_bfloat16*>(d_out_bf16), q);
            }
            return true;
        };
        if (dmr_on) {
            const size_t max_q = std::min(ds41::comm::kRingSlotTxBytes / 3u, ds41::comm::kRingSlotRxBytes);
            h.w2_direct_mr_enabled = true;
            h.w2_direct_mr_max_q_bytes = max_q;
            h.w2_direct_mr_ring_ds = static_cast<void*>(ring_alloc.dev_state());
            h.w2_direct_mr_reserve_tx = [this](
                uint32_t desc_idx, size_t, size_t, size_t, float*, cudaStream_t s, uint32_t
            ) -> bool {
                mock_dmr_reserve_kernel<<<1, 1, 0, s>>>(ring_alloc.dev_state(), desc_idx);
                return cudaGetLastError() == cudaSuccess;
            };
            h.w2_direct_mr_signal_tx = [this](size_t q_elems, cudaStream_t s, uint32_t) -> bool {
                mock_dmr_signal_kernel<<<1, 1, 0, s>>>(ring_alloc.dev_state());
                const uint64_t seq = ++host_seq_counter;
                const uint32_t sidx = static_cast<uint32_t>((seq - 1ull) % ds41::comm::kGpuDirectRingSlots);
                const uint64_t ns = wire_delay_ns(3u * q_elems * sizeof(float));
                (void)cudaEventRecord(sig_ev[sidx], s);
                (void)cudaStreamWaitEvent(wire_stream, sig_ev[sidx], 0);
                if (ns > 0ull) sim_roce_delay_ns_kernel<<<1, 1, 0, wire_stream>>>(ns);
                (void)cudaEventRecord(rx_ev[sidx], wire_stream);
                return cudaGetLastError() == cudaSuccess;
            };
            h.w2_direct_mr_wait_reduce = [this](
                const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
                size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
                int split_ma_sp, cudaStream_t s, uint64_t seq_lag
            ) -> bool {
                const uint64_t target_seq = host_seq_counter - seq_lag;
                const uint32_t sidx = static_cast<uint32_t>((target_seq - 1ull) % ds41::comm::kGpuDirectRingSlots);
                (void)cudaStreamWaitEvent(s, rx_ev[sidx], 0);
                // Run the REAL Pass 16B Direct-MR reduce kernel with exact production block count!
                const int red_blocks = std::max(1, dmr_comm_blocks);
                ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<red_blocks, 256, 0, s>>>(
                    ring_alloc.control_dev(), d_local_q_f32,
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
                    reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
                    static_cast<uint64_t>(q_elems),
                    dst_row_stride, band_cols, band_col_base, split_ma_sp, seq_lag,
                    ring_alloc.dev_state());
                return cudaGetLastError() == cudaSuccess;
            };
        }
        return h;
    }
};

} // namespace

int main(int argc, char** argv) {
    const char* pack_path = "/path/to/models/ds41-pack-tp4/rank0.ds41";
    int M = 16384;
    int chunks = 2; // Chunk 0: 0..16K, Chunk 1: 16K..32K (exercises CSA2 indexer!)
    double roce_gbps = 0.0;
    bool dmr_on = true;
    int dmr_blocks = 2;
    int end_layer = 20;

    bool do_sweep = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) pack_path = argv[++i];
        else if (std::strcmp(argv[i], "--M") == 0 && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--roce-gbps") == 0 && i + 1 < argc) roce_gbps = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--dmr") == 0 && i + 1 < argc) dmr_on = (std::atoi(argv[++i]) != 0);
        else if (std::strcmp(argv[i], "--dmr-blocks") == 0 && i + 1 < argc) dmr_blocks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--end-layer") == 0 && i + 1 < argc) end_layer = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--sweep") == 0) do_sweep = true;
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 16M Ping-Pong X-Ray (REAL weights L0..L%d, M=%d, chunks=%d, roce=%.1f GB/s, dmr=%d, dmr_blk=%d) ===\n",
                end_layer - 1, M, chunks, roce_gbps, int(dmr_on), dmr_blocks);
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    ds41::pack::PackVmmLoader loader;
    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    CHECK_TRUE(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed");
    CHECK_TRUE(weights.bind_from_pack(loader, 0, ds41::kWorldSize, /*require_all_40=*/false, &err), err.c_str());
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Loaded %s (%d layers) in %.2f s\n", pack_path, weights.num_bound_layers(), load_s);

    MockRoceComm comm;
    comm.roce_gbps = roce_gbps;
    comm.dmr_comm_blocks = dmr_blocks;
    comm.init(dmr_on);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = std::max(65536, M * chunks + 4096);
    cfg.max_batch_tokens = M;
    cfg.start_layer = 0;
    cfg.end_layer = end_layer;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    CHECK_TRUE(rt.init(&weights, cfg, comm.make_hooks(), {}, &err), err.c_str());

    const int vocab_mod = std::min(weights.embed_weight().rows, 65536);
    std::vector<int32_t> slots(M, 0), toks(M), pos(M);

    auto run_chunk_pair = [&](const char* label, int pp_mode, double r_gbps, int blk,
                              const char* dmr_tx_env, const char* dmr_bands_env,
                              const char* p16a_env, const char* wob_p2_env,
                              const char* disc_env, const char* smres_env,
                              int prof_lvl = 1) {
        comm.roce_gbps = r_gbps;
        comm.dmr_comm_blocks = blk;
        char mbuf[8];
        std::snprintf(mbuf, sizeof(mbuf), "%d", pp_mode);
        setenv("DS41_PREFILL_PINGPONG", mbuf, 1);
        setenv("DS41_PREFILL_HYBRID_16K_W1W3", (pp_mode == 4) ? "1" : "0", 1);
        setenv("DS41_W2_DIRECT_MR_TX", dmr_tx_env, 1);
        setenv("DS41_W2_DIRECT_MR_BANDS", dmr_bands_env, 1);
        setenv("DS41_PREFILL_W1W3_P16A", p16a_env, 1);
        setenv("DS41_WOB_PERSIST2CTA", wob_p2_env, 1);
        setenv("DS41_W2_BAND_DISCARD_L2", disc_env, 1);
        if (smres_env && smres_env[0]) setenv("DS41_W2_OVERLAP_SM_RESERVE", smres_env, 1);
        else unsetenv("DS41_W2_OVERLAP_SM_RESERVE");
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset slot 0");
        std::fprintf(stderr, "\n================ SWEEP: %s ================\n", label);
        for (int c = 0; c < chunks; ++c) {
            const int base_pos = c * M;
            for (int i = 0; i < M; ++i) {
                pos[static_cast<size_t>(i)] = base_pos + i;
                toks[static_cast<size_t>(i)] = static_cast<int32_t>(
                    100 + ((static_cast<uint32_t>(base_pos + i) * 2654435761u) >> 17) %
                              static_cast<uint32_t>(std::max(1, vocab_mod - 200)));
            }
            char pbuf[8];
            std::snprintf(pbuf, sizeof(pbuf), "%d", (c == chunks - 1) ? prof_lvl : 0);
            setenv("DS41_PP_PROFILE", pbuf, 1);
            ds41::runtime::ForwardOutput fout{};
            fout.skip_lm_head = true;
            CHECK_CUDA(cudaDeviceSynchronize());
            auto tc0 = std::chrono::steady_clock::now();
            CHECK_TRUE(rt.forward_tokens(
                slots.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err,
                static_cast<uint32_t>(M * chunks)), err.c_str());
            CHECK_CUDA(cudaDeviceSynchronize());
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            if (c == chunks - 1) {
                std::fprintf(stderr, "[SWEEP RESULT %s] total_20L=%.2f ms (%.3f ms/L)\n",
                             label, wall_ms, wall_ms / end_layer);
            }
        }
    };

    if (do_sweep) {
        // Pass 16M Final Before-vs-After Real-Weights GB10 Receipt Sweep!
        run_chunk_pair("BEFORE_LIVE_H16_blk2_p16a1_roce18",      4, 18.0,  2, "1", "10", "1", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_M2_DEFAULT_roce18",           2, 18.0, 16, "1", "10", "0", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_M2_DEFAULT_roce22",           2, 22.0, 16, "1", "10", "0", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_M2_DEFAULT_roce0 (PURE GPU)", 2,  0.0, 16, "1", "10", "0", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_H16_roce18",                  4, 18.0, 16, "1", "10", "0", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_H16_roce22",                  4, 22.0, 16, "1", "10", "0", "", "1", "2", 1);
        run_chunk_pair("AFTER_P16M_H16_roce0 (PURE GPU)",        4,  0.0, 16, "1", "10", "0", "", "1", "2", 1);
        return 0;
    }

    // Run chunks sequentially on slot 0 (Chunk 0 warms up kernels & fills 0..16K KV; Chunk 1..N are steady-state!)
    for (int c = 0; c < chunks; ++c) {
        const int base_pos = c * M;
        for (int i = 0; i < M; ++i) {
            pos[static_cast<size_t>(i)] = base_pos + i;
            toks[static_cast<size_t>(i)] = static_cast<int32_t>(
                100 + ((static_cast<uint32_t>(base_pos + i) * 2654435761u) >> 17) %
                          static_cast<uint32_t>(std::max(1, vocab_mod - 200)));
        }
        // Enable DS41_PP_PROFILE only on the last chunk (steady state, warm allocator & lazy CQSP64 gathered!)
        if (c == chunks - 1) {
            setenv("DS41_PP_PROFILE", "2", 1);
        } else {
            setenv("DS41_PP_PROFILE", "0", 1);
        }
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        CHECK_CUDA(cudaDeviceSynchronize());
        auto tc0 = std::chrono::steady_clock::now();
        CHECK_TRUE(rt.forward_tokens(
            slots.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err,
            static_cast<uint32_t>(M * chunks)), err.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        std::printf("[Chunk %d pos=%d..%d] wall = %.2f ms (%.3f ms/L, %.0f tok/s)\n",
                    c, base_pos, base_pos + M - 1, wall_ms, wall_ms / end_layer,
                    static_cast<double>(M) * 1000.0 / wall_ms);
        std::fflush(stdout);
    }

    return 0;
}

// ============================================================================
// tests/test_pass8b_sharded_reads.cu — Pass 8B TP4 Sharded Replicated Reads
//   Real 40-Layer `rank3.ds41` 0-ULP Parity + GPU Direct-MR Ring ALLGATHER_BF16
//   + Cold-DRAM GB10 Microbenchmark
//
// Verifies on live GB10 (`sm_121a`):
//   1. GPU `ALLGATHER_BF16_1HOP` ring kernels (`ds41_ring_stage_and_signal_bf16_kernel`,
//      `ds41_ring_stage_tx_bf16_kernel`, `ds41_ring_wait_and_unpack_allgather_bf16_kernel`)
//      over live `cuMemCreate(HOST_NUMA)` Direct-MR slabs + 4 proxy threads + CUDA Graph
//      capture/replay (M = 1, 6, 16, 64, 96 -> 0 BIT DIFFS!)
//   2. Real `rank3.ds41` 4-rank sharded vs replicated 0-BIT-DIFF parity for M = 1, 6, 16, 64:
//        - `engram.wkv` (L1 & L14: `[25600, 6144]` vs 4 x `[6400, 6144]`)
//        - `wq_a + wkv` (ALL 40 layers: `[1280, 5120] + [512, 5120]` vs 4 x `[320, 5120] + [128, 5120]`)
//        - `mtp.0.main_proj` (`[5120, 15360]` vs 4 x `[1280, 15360]`)
//   3. End-to-end `Ds41Tp4Runtime` parity (`DS41_SHARD_*=0` vs `1`) on L1 (Engram),
//      L14 (Engram), L20 (CSA2), and `commit_dspark_window_from_batch` (`main_proj`) -> 0 BIT DIFFS!
//   4. Cold-DRAM GB10 single-Spark microbenchmark (48 MB L2 flush between reps) measuring
//      exact ms/step saved per tensor on real `rank3.ds41` for M = 1, 6, 16, 64!
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_tp4_runtime.hpp"
#include "ds41_vmm_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

#define CHECK_TRUE(cond, ...)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            std::fprintf(stderr, __VA_ARGS__);                                      \
            std::fprintf(stderr, "\n");                                             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// Deterministic non-zero BF16 test pattern (avoids NaN/Inf, exercises full dynamic range).
void fill_deterministic_bf16(std::vector<__nv_bfloat16>& dst, uint64_t seed) {
    for (size_t i = 0; i < dst.size(); ++i) {
        uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull);
        x ^= (x >> 30);
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= (x >> 27);
        int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
        float val = static_cast<float>(s) * (1.0f / 16384.0f);
        dst[i] = __float2bfloat16_rn(val);
    }
}

size_t count_bf16_bit_diffs(
    const std::vector<__nv_bfloat16>& a,
    const std::vector<__nv_bfloat16>& b,
    size_t* first_idx_out = nullptr
) {
    CHECK_TRUE(a.size() == b.size(), "size mismatch %zu vs %zu", a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint16_t));
        std::memcpy(&ub, &b[i], sizeof(uint16_t));
        if (ua != ub) {
            if (diffs == 0 && first_idx_out) *first_idx_out = i;
            ++diffs;
        }
    }
    return diffs;
}

// ============================================================================
// In-process Direct-MR Fabric for live GB10 GPU-Polled Ring kernel testing
// ============================================================================
class GpuDirectMrTestFabric {
public:
    void attach_rank(int rank, uint8_t* slab_base, size_t slab_bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        base_[rank]  = slab_base;
        bytes_[rank] = slab_bytes;
    }

    bool post_write_with_flag(
        int src_rank, int peer_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || peer_rank < 0 || peer_rank >= 4 || rail >= 2u) {
            return false;
        }
        uint8_t* src_base = base_[src_rank];
        uint8_t* dst_base = base_[peer_rank];
        if (!src_base || !dst_base) return false;
        if (local_data_off + data_bytes > bytes_[src_rank] ||
            remote_data_off + data_bytes > bytes_[peer_rank] ||
            remote_flag_off + sizeof(uint64_t) > bytes_[peer_rank]) {
            return false;
        }
        if (data_bytes > 0u) {
            std::memcpy(dst_base + remote_data_off, src_base + local_data_off, data_bytes);
        }
        ds41::comm::ring_host_to_gpu_dma_fence();
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_base + remote_flag_off);
        ds41::comm::ring_host_store_release(flag_ptr, flag_val);

        std::lock_guard<std::mutex> lk(mtx_);
        cqe_q_[src_rank][peer_rank][rail].push_back(wr_id);
        return true;
    }

    int poll_send_cq(int src_rank, int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto& q = cqe_q_[src_rank][peer_rank][rail];
        int n = 0;
        while (!q.empty() && n < max_cqes) {
            wr_ids_out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

private:
    std::mutex mtx_;
    uint8_t* base_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   bytes_[4]{0u, 0u, 0u, 0u};
    std::vector<uint64_t> cqe_q_[4][4][2];
};

class GpuMockDirectMrLink {
public:
    GpuMockDirectMrLink(GpuDirectMrTestFabric& fab, int self_r, int peer_r, size_t cap)
        : fab_(fab), self_(self_r), peer_(peer_r), cap_(cap) {}

    size_t   direct_wire_capacity_bytes() const noexcept { return cap_; }
    size_t   stripe_threshold_bytes() const noexcept { return ds41::comm::kSingleRailThresholdBytes; }
    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    bool     post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool     wait_exchange_full_duplex() { return false; }
    bool     direct_slab_ready() const noexcept { return true; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_off, size_t remote_off, size_t nbytes,
        size_t flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fab_.post_write_with_flag(self_, peer_, rail, local_off, remote_off, nbytes, flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fab_.poll_send_cq(self_, peer_, rail, wr_ids_out, max_cqes);
    }

private:
    GpuDirectMrTestFabric& fab_;
    int self_ = 0;
    int peer_ = 0;
    size_t cap_ = 0;
};

// ============================================================================
// Test 1: Live GB10 GPU `ALLGATHER_BF16_1HOP` Ring Kernels + CUDA Graph Replay
// ============================================================================
void test_gpu_ring_allgather_bf16_1hop() {
    std::printf("\n[Test 1] Live GB10 GPU `ALLGATHER_BF16_1HOP` Direct-MR Ring + CUDA Graph Replay...\n");
    constexpr size_t kCap = 2u * 1024u * 1024u;
    GpuDirectMrTestFabric fab;
    std::array<ds41::comm::GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<GpuMockDirectMrLink>, 3>, 4> links;
    std::array<ds41::comm::RdmaDirect4MeshT<GpuMockDirectMrLink>, 4> meshes;
    std::array<ds41::comm::GpuDirectRingProxy, 4> proxies;
    std::array<cudaStream_t, 4> streams{};

    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
        ds41::comm::GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kCap;
        scfg.slot_rx_bytes = kCap;
        scfg.slot_aux_bytes = 256u * 1024u;
        scfg.prefer_cu_mem_host_numa = true;
        scfg.allow_cuda_mapped_fallback = true;
        scfg.allow_posix_fallback = false;
        CHECK_TRUE(allocs[r].allocate_ring_slab(scfg), "ring slab alloc failed rank=%d", r);
        fab.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
    }
    std::printf("  Allocated 4 coherent slabs via backend=%s (%.2f MiB/rank)\n",
                ds41::comm::GpuDirectRingAllocator::backend_name(allocs[0].backend()),
                static_cast<double>(allocs[0].slab_bytes()) / (1024.0 * 1024.0));

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<GpuMockDirectMrLink>(fab, r, ds41::comm::ring_peer_rank(r, k), kCap);
        }
        CHECK_TRUE(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "mesh init failed");
        ds41::comm::GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.enable_direct_mr = true;
        pcfg.rsbal_enabled = true;
        pcfg.rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;
        CHECK_TRUE(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "proxy start failed");
        CHECK_TRUE(proxies[r].direct_mr_active(), "direct_mr must be active on GB10");
    }

    const int test_Ms[]   = {1, 6, 16, 64, 96};
    const int test_cprs[] = {448, 1280, 6400};
    constexpr size_t kMaxElemsPerRank = 96u * 6400u;

    std::array<__nv_bfloat16*, 4> d_in{};
    std::array<__nv_bfloat16*, 4> d_out_flat{};
    std::array<__nv_bfloat16*, 4> d_out_rows{};
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaMalloc(&d_in[r], kMaxElemsPerRank * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_flat[r], 4u * kMaxElemsPerRank * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_rows[r], 4u * kMaxElemsPerRank * sizeof(__nv_bfloat16)));
    }

    uint64_t seed = 1000ull;
    for (int M : test_Ms) {
        for (int cpr : test_cprs) {
            ++seed;
            const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(cpr);
            std::array<std::vector<__nv_bfloat16>, 4> h_in;
            for (int r = 0; r < 4; ++r) {
                h_in[r].resize(elems);
                fill_deterministic_bf16(h_in[r], seed * 17ull + static_cast<uint64_t>(r));
                CHECK_CUDA(cudaMemcpyAsync(d_in[r], h_in[r].data(), elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, streams[r]));
            }
            const uint32_t flags = ds41::comm::kRingFlagDefault;
            // Launch ALL 4 ranks' stage+signal kernels first (on 1 GPU, launching rank 0's
            // wait before rank 1..3's stage can serialize on the single GPU compute queue;
            // on 4 separate Sparks each rank owns its own GPU).
            for (int r = 0; r < 4; ++r) {
                auto* d_ctrl = allocs[r].control_dev();
                if (elems <= 20480u) {
                    ds41::comm::ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, streams[r]>>>(
                        d_ctrl, d_in[r], ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                        static_cast<uint64_t>(elems), flags);
                } else {
                    const unsigned int sb = static_cast<unsigned int>(std::min<size_t>(48u, ((elems >> 3) + 255u) / 256u));
                    ds41::comm::ds41_ring_stage_tx_bf16_kernel<<<sb, 256, 0, streams[r]>>>(
                        d_ctrl, d_in[r], static_cast<uint64_t>(elems));
                    ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                        d_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                        static_cast<uint64_t>(elems), static_cast<uint32_t>(sizeof(uint16_t)), flags);
                }
            }
            // On 1 GPU simulating 4 ranks, ensure all 4 ranks' stage+signal kernels have retired
            // before launching 48-CTA polling wait kernels (otherwise rank 0's 48-CTA wait
            // occupies all 48 GB10 SMs before ranks 1..3's signal_ready kernels can be scheduled!).
            for (int r = 0; r < 4; ++r) {
                CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            }
            for (int r = 0; r < 4; ++r) {
                auto* d_ctrl = allocs[r].control_dev();
                const unsigned int wb = static_cast<unsigned int>(std::min<size_t>(48u, (((4u * elems) >> 3) + 255u) / 256u));
                ds41::comm::ds41_ring_wait_and_unpack_allgather_bf16_kernel<<<wb, 256, 0, streams[r]>>>(
                    d_ctrl, d_out_flat[r], static_cast<uint64_t>(elems), static_cast<uint64_t>(elems), 1ull, 0ull);
                // Also unpack into row-sharded [M, 4*cpr] via `rt_unpack_rowshard_bf16`
                ds41::sharded::launch_unpack_rowshard_bf16(d_out_flat[r], d_out_rows[r], M, cpr, streams[r]);
            }
            for (int r = 0; r < 4; ++r) {
                CHECK_CUDA(cudaStreamSynchronize(streams[r]));
                CHECK_TRUE(proxies[r].wait_direct_sends_drained(), "sends did not drain rank=%d", r);
                std::vector<__nv_bfloat16> h_flat(4u * elems), h_rows(4u * elems);
                CHECK_CUDA(cudaMemcpy(h_flat.data(), d_out_flat[r], 4u * elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_rows.data(), d_out_rows[r], 4u * elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                std::vector<__nv_bfloat16> ref_flat(4u * elems), ref_rows(4u * elems);
                for (int sr = 0; sr < 4; ++sr) {
                    std::memcpy(ref_flat.data() + static_cast<size_t>(sr) * elems,
                                h_in[sr].data(), elems * sizeof(__nv_bfloat16));
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(ref_rows.data() + static_cast<size_t>(m) * (4u * cpr) + static_cast<size_t>(sr) * cpr,
                                    h_in[sr].data() + static_cast<size_t>(m) * cpr,
                                    static_cast<size_t>(cpr) * sizeof(__nv_bfloat16));
                    }
                }
                CHECK_TRUE(count_bf16_bit_diffs(h_flat, ref_flat) == 0u,
                           "GPU ring flat AG bit diff M=%d cpr=%d r=%d", M, cpr, r);
                CHECK_TRUE(count_bf16_bit_diffs(h_rows, ref_rows) == 0u,
                           "GPU ring rowshard AG bit diff M=%d cpr=%d r=%d", M, cpr, r);
            }
        }
    }

    // CUDA Graph capture + 10 replays (3+ full 3-slot wraps!) for M=6, cpr=448 (wq_a+wkv!)
    // Captures all 4 ranks' stage+signal nodes followed by all 4 ranks' wait+unpack nodes
    // in ONE live CUDA Graph to prove dynamic `gpu_seq_counter` 3-slot rotation on replay!
    {
        constexpr int M_g = 6;
        constexpr int cpr_g = 448;
        constexpr size_t elems_g = M_g * cpr_g;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeRelaxed));
        for (int r = 0; r < 4; ++r) {
            ds41::comm::ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, streams[0]>>>(
                allocs[r].control_dev(), d_in[r], ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                static_cast<uint64_t>(elems_g), ds41::comm::kRingFlagDefault);
        }
        for (int r = 0; r < 4; ++r) {
            ds41::comm::ds41_ring_wait_and_unpack_allgather_bf16_kernel<<<6, 256, 0, streams[0]>>>(
                allocs[r].control_dev(), d_out_flat[r], static_cast<uint64_t>(elems_g),
                static_cast<uint64_t>(elems_g), 1ull, 0ull);
        }
        CHECK_CUDA(cudaStreamEndCapture(streams[0], &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 10; ++rep) {
            std::array<std::vector<__nv_bfloat16>, 4> h_in;
            for (int r = 0; r < 4; ++r) {
                h_in[r].resize(elems_g);
                fill_deterministic_bf16(h_in[r], 55500ull + static_cast<uint64_t>(rep) * 13ull + static_cast<uint64_t>(r));
                CHECK_CUDA(cudaMemcpyAsync(d_in[r], h_in[r].data(), elems_g * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, streams[0]));
            }
            CHECK_CUDA(cudaGraphLaunch(exec, streams[0]));
            CHECK_CUDA(cudaStreamSynchronize(streams[0]));
            for (int r = 0; r < 4; ++r) {
                CHECK_TRUE(proxies[r].wait_direct_sends_drained(), "graph replay drain failed");
                std::vector<__nv_bfloat16> h_flat(4u * elems_g), ref_flat(4u * elems_g);
                CHECK_CUDA(cudaMemcpy(h_flat.data(), d_out_flat[r], 4u * elems_g * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (int sr = 0; sr < 4; ++sr) {
                    std::memcpy(ref_flat.data() + static_cast<size_t>(sr) * elems_g,
                                h_in[sr].data(), elems_g * sizeof(__nv_bfloat16));
                }
                CHECK_TRUE(count_bf16_bit_diffs(h_flat, ref_flat) == 0u,
                           "GPU ring graph replay bit diff rep=%d r=%d", rep, r);
            }
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    for (int r = 0; r < 4; ++r) {
        proxies[r].stop();
        CHECK_CUDA(cudaFree(d_in[r]));
        CHECK_CUDA(cudaFree(d_out_flat[r]));
        CHECK_CUDA(cudaFree(d_out_rows[r]));
        CHECK_CUDA(cudaStreamDestroy(streams[r]));
    }
    std::printf("  [PASS] GPU Direct-MR `ALLGATHER_BF16_1HOP` (M=1,6,16,64,96 x {448,1280,6400} + 10x CUDA Graph replays): 0 BIT DIFFS!\n");
}

// ============================================================================
// Test 2 & 4: Real `rank3.ds41` 0-BIT-DIFF Parity + Cold-DRAM Microbenchmark
// ============================================================================
void test_real_pack_parity_and_microbench(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n[Test 2] Real 40-Layer `rank3.ds41` 4-Rank Sharded vs Replicated 0-BIT-DIFF Parity...\n");
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int test_Ms[] = {1, 6, 16, 64};
    constexpr int kMaxM = 64;
    constexpr int kMaxK = 15360; // main_proj K = 3 * 5120
    constexpr int kMaxN = 25600; // engram.wkv N = 25600

    __nv_bfloat16* d_x       = nullptr;
    uint8_t*       d_afp8    = nullptr;
    uint8_t*       d_asc     = nullptr;
    __nv_bfloat16* d_ref_a   = nullptr;
    __nv_bfloat16* d_ref_b   = nullptr;
    __nv_bfloat16* d_ag_buf  = nullptr;
    __nv_bfloat16* d_sh_a    = nullptr;
    __nv_bfloat16* d_sh_b    = nullptr;
    __nv_bfloat16* d_qr_loc  = nullptr;
    __nv_bfloat16* d_kv_loc  = nullptr;
    uint8_t*       d_l2flush = nullptr;
    constexpr size_t kL2FlushBytes = 48u * 1024u * 1024u; // 2x GB10 24 MiB L2

    CHECK_CUDA(cudaMalloc(&d_x,       static_cast<size_t>(kMaxM) * kMaxK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_afp8,    static_cast<size_t>(kMaxM) * kMaxK));
    CHECK_CUDA(cudaMalloc(&d_asc,     static_cast<size_t>(kMaxM) * (kMaxK / 32)));
    CHECK_CUDA(cudaMalloc(&d_ref_a,   static_cast<size_t>(kMaxM) * kMaxN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ref_b,   static_cast<size_t>(kMaxM) * ds41::kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ag_buf,  static_cast<size_t>(kMaxM) * kMaxN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sh_a,    static_cast<size_t>(kMaxM) * kMaxN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sh_b,    static_cast<size_t>(kMaxM) * ds41::kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qr_loc,  static_cast<size_t>(kMaxM) * (ds41::kQLoraRank / 4) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_loc,  static_cast<size_t>(kMaxM) * (ds41::kHeadDim / 4) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_l2flush, kL2FlushBytes));

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kMaxM) * kMaxK);
    fill_deterministic_bf16(h_x, 0xCAFEBABE12345678ull);
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 2a. Engram `wkv` (L1 & L14: `[25600, 6144]`) across M = 1, 6, 16, 64
    const int engram_layers[2] = {ds41::kEngramLayers[0], ds41::kEngramLayers[1]};
    for (int L : engram_layers) {
        const auto& wkv = weights.layer(L).engram.wkv;
        CHECK_TRUE(wkv.valid() && wkv.rows == ds41::runtime::kEngramKvOutDim &&
                   wkv.cols == ds41::runtime::kEngramFlatDim,
                   "Layer %d engram.wkv invalid or unexpected shape (%d x %d)", L, wkv.rows, wkv.cols);
        for (int M : test_Ms) {
            ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, ds41::runtime::kEngramFlatDim, stream);
            // Replicated reference
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, wkv, d_ref_a, true,
                M, ds41::runtime::kEngramKvOutDim, ds41::runtime::kEngramFlatDim, 0, 0, stream);
            // 4-rank sharded (each rank r computes 6400 rows into d_ag_buf + r * M * 6400)
            const int n_loc = ds41::runtime::kEngramKvOutDim / 4; // 6400
            for (int r = 0; r < 4; ++r) {
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, wkv,
                    d_ag_buf + static_cast<size_t>(r) * M * n_loc, true,
                    M, n_loc, ds41::runtime::kEngramFlatDim, r * n_loc, 0, stream);
            }
            if (M == 1) {
                CHECK_CUDA(cudaMemcpyAsync(d_sh_a, d_ag_buf,
                                           static_cast<size_t>(ds41::runtime::kEngramKvOutDim) * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream));
            } else {
                ds41::sharded::launch_unpack_rowshard_bf16(d_ag_buf, d_sh_a, M, n_loc, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const size_t tot = static_cast<size_t>(M) * ds41::runtime::kEngramKvOutDim;
            std::vector<__nv_bfloat16> h_ref(tot), h_sh(tot);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref_a, tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sh.data(),  d_sh_a,  tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            size_t bad_i = 0;
            const size_t diffs = count_bf16_bit_diffs(h_ref, h_sh, &bad_i);
            CHECK_TRUE(diffs == 0u, "engram.wkv L%d M=%d had %zu bit diffs (first=%zu)", L, M, diffs, bad_i);
        }
    }
    std::printf("  [PASS] engram.wkv (L1 & L14, [25600, 6144]) across M={1,6,16,64}: 0 BIT DIFFS!\n");

    // 2b. `wq_a + wkv` across ALL 40 layers (`L0..L39`) for M = 1, 6, 16, 64
    for (int M : test_Ms) {
        ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, ds41::kHiddenSize, stream);
        const int qr_loc = ds41::kQLoraRank / 4; // 320
        const int kv_loc = ds41::kHeadDim / 4;   // 128
        const size_t rank_elems = static_cast<size_t>(M) * (qr_loc + kv_loc);

        for (int L = 0; L < ds41::kNumLayers; ++L) {
            const auto& lw = weights.layer(L);
            // Replicated reference
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, lw.wq_a, d_ref_a, true, M, ds41::kQLoraRank, ds41::kHiddenSize, 0, 0, stream);
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, lw.wkv,  d_ref_b, true, M, ds41::kHeadDim,   ds41::kHiddenSize, 0, 0, stream);

            // 4-rank sharded (also exercises `rt_pack_qkv_shard_bf16` on rank 0 and direct offset on ranks 1..3!)
            for (int r = 0; r < 4; ++r) {
                __nv_bfloat16* r_dst = d_ag_buf + static_cast<size_t>(r) * rank_elems;
                if (r == 0) {
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wq_a, d_qr_loc, true, M, qr_loc, ds41::kHiddenSize, r * qr_loc, 0, stream);
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wkv,  d_kv_loc, true, M, kv_loc, ds41::kHiddenSize, r * kv_loc, 0, stream);
                    ds41::sharded::launch_pack_qkv_shard_bf16(d_qr_loc, d_kv_loc, r_dst, M, qr_loc, kv_loc, stream);
                } else if (M <= 32) {
                    CHECK_TRUE(ds41::sharded::launch_fused_qkv_shard_mxfp8(
                                   d_afp8, d_asc,
                                   lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                                   r_dst, M, qr_loc, kv_loc, ds41::kHiddenSize,
                                   r * qr_loc, r * kv_loc, stream),
                               "launch_fused_qkv_shard_mxfp8 failed");
                } else {
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wq_a, r_dst, true, M, qr_loc, ds41::kHiddenSize, r * qr_loc, 0, stream);
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wkv,  r_dst + static_cast<size_t>(M) * qr_loc, true,
                        M, kv_loc, ds41::kHiddenSize, r * kv_loc, 0, stream);
                }
            }
            ds41::sharded::launch_unpack_qkv_ag_bf16(d_ag_buf, d_sh_a, d_sh_b, M, qr_loc, kv_loc, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const size_t tot_qr = static_cast<size_t>(M) * ds41::kQLoraRank;
            const size_t tot_kv = static_cast<size_t>(M) * ds41::kHeadDim;
            std::vector<__nv_bfloat16> h_rqr(tot_qr), h_sqr(tot_qr), h_rkv(tot_kv), h_skv(tot_kv);
            CHECK_CUDA(cudaMemcpy(h_rqr.data(), d_ref_a, tot_qr * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sqr.data(), d_sh_a,  tot_qr * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_rkv.data(), d_ref_b, tot_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_skv.data(), d_sh_b,  tot_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_TRUE(count_bf16_bit_diffs(h_rqr, h_sqr) == 0u, "wq_a bit diff L%d M=%d", L, M);
            CHECK_TRUE(count_bf16_bit_diffs(h_rkv, h_skv) == 0u, "wkv  bit diff L%d M=%d", L, M);
        }
    }
    std::printf("  [PASS] wq_a + wkv (ALL 40 layers L0..L39, [1280,5120]+[512,5120]) across M={1,6,16,64}: 0 BIT DIFFS!\n");

    // 2c. `mtp.0.main_proj` (`[5120, 15360]`) across M = 1, 6, 16, 64
    CHECK_TRUE(weights.has_dspark() && weights.dspark().main_proj.valid(), "rank3.ds41 must have mtp.0.main_proj");
    {
        const auto& mp = weights.dspark().main_proj;
        const int tap_dim = mp.cols;
        CHECK_TRUE(mp.rows == ds41::kHiddenSize && tap_dim == 3 * ds41::kHiddenSize,
                   "unexpected main_proj shape %d x %d", mp.rows, mp.cols);
        const int n_loc = ds41::kHiddenSize / 4; // 1280
        for (int M : test_Ms) {
            ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, tap_dim, stream);
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, mp, d_ref_a, true, M, ds41::kHiddenSize, tap_dim, 0, 0, stream);
            for (int r = 0; r < 4; ++r) {
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, mp, d_ag_buf + static_cast<size_t>(r) * M * n_loc, true,
                    M, n_loc, tap_dim, r * n_loc, 0, stream);
            }
            if (M == 1) {
                CHECK_CUDA(cudaMemcpyAsync(d_sh_a, d_ag_buf,
                                           static_cast<size_t>(ds41::kHiddenSize) * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream));
            } else {
                ds41::sharded::launch_unpack_rowshard_bf16(d_ag_buf, d_sh_a, M, n_loc, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const size_t tot = static_cast<size_t>(M) * ds41::kHiddenSize;
            std::vector<__nv_bfloat16> h_ref(tot), h_sh(tot);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref_a, tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sh.data(),  d_sh_a,  tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_TRUE(count_bf16_bit_diffs(h_ref, h_sh) == 0u, "mtp.0.main_proj bit diff M=%d", M);
        }
    }
    std::printf("  [PASS] mtp.0.main_proj ([5120, 15360]) across M={1,6,16,64}: 0 BIT DIFFS!\n");

    // ========================================================================
    // Test 4: Cold-DRAM Single-Spark GB10 Microbenchmark on real `rank3.ds41`
    // ========================================================================
    std::printf("\n[Test 4] Real `rank3.ds41` Cold-DRAM Single-Spark GB10 Microbenchmark (48 MiB L2 flush):\n");
    std::printf("  %-4s | %-28s | %-28s | %-28s | %-18s\n",
                "M", "Engram wkv x2 (ms)", "wq_a+wkv x40L (ms)", "main_proj x1 (ms)", "Total Compute Saved");
    std::printf("  -----+------------------------------+------------------------------+------------------------------+-------------------\n");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto bench_cold_ms = [&](auto&& fn, int reps) -> double {
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(reps));
        // Warmup
        fn();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < reps; ++i) {
            CHECK_CUDA(cudaMemsetAsync(d_l2flush, i & 0xFF, kL2FlushBytes, stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    };

    const int rank_id = 3;
    for (int M : test_Ms) {
        // 1. Engram wkv x2 (L1 + L14)
        ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, ds41::runtime::kEngramFlatDim, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double eng_before = bench_cold_ms([&]() {
            for (int L : engram_layers) {
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, weights.layer(L).engram.wkv, d_ref_a, true,
                    M, ds41::runtime::kEngramKvOutDim, ds41::runtime::kEngramFlatDim, 0, 0, stream);
            }
        }, 7);
        const double eng_after = bench_cold_ms([&]() {
            const int n_loc = ds41::runtime::kEngramKvOutDim / 4;
            for (int L : engram_layers) {
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, weights.layer(L).engram.wkv, d_sh_a, true,
                    M, n_loc, ds41::runtime::kEngramFlatDim, rank_id * n_loc, 0, stream);
                if (M > 1) {
                    ds41::sharded::launch_unpack_rowshard_bf16(d_ag_buf, d_ref_a, M, n_loc, stream);
                }
            }
        }, 7);

        // 2. wq_a + wkv x 40 layers (cold across all 40 real layers!)
        ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, ds41::kHiddenSize, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double qkv_before = bench_cold_ms([&]() {
            for (int L = 0; L < ds41::kNumLayers; ++L) {
                const auto& lw = weights.layer(L);
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, lw.wq_a, d_ref_a, true, M, ds41::kQLoraRank, ds41::kHiddenSize, 0, 0, stream);
                ds41::runtime::debug_linear_fp8_prequant(
                    d_afp8, d_asc, lw.wkv,  d_ref_b, true, M, ds41::kHeadDim,   ds41::kHiddenSize, 0, 0, stream);
            }
        }, 5);
        const double qkv_after = bench_cold_ms([&]() {
            const int qr_loc = ds41::kQLoraRank / 4;
            const int kv_loc = ds41::kHeadDim / 4;
            for (int L = 0; L < ds41::kNumLayers; ++L) {
                const auto& lw = weights.layer(L);
                if (!ds41::sharded::launch_fused_qkv_shard_mxfp8(
                        d_afp8, d_asc, lw.wq_a.weight, lw.wq_a.scale, lw.wkv.weight, lw.wkv.scale,
                        d_sh_a, M, qr_loc, kv_loc, ds41::kHiddenSize, rank_id * qr_loc, rank_id * kv_loc, stream)) {
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wq_a, d_sh_a, true, M, qr_loc, ds41::kHiddenSize, rank_id * qr_loc, 0, stream);
                    ds41::runtime::debug_linear_fp8_prequant(
                        d_afp8, d_asc, lw.wkv,  d_sh_a + static_cast<size_t>(M) * qr_loc, true,
                        M, kv_loc, ds41::kHiddenSize, rank_id * kv_loc, 0, stream);
                }
                ds41::sharded::launch_unpack_qkv_ag_bf16(d_ag_buf, d_ref_a, d_ref_b, M, qr_loc, kv_loc, stream);
            }
        }, 5);

        // 3. mtp.0.main_proj x1
        const auto& mp = weights.dspark().main_proj;
        ds41::runtime::debug_act_quant_mxfp8(d_x, d_afp8, d_asc, M, mp.cols, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double mp_before = bench_cold_ms([&]() {
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, mp, d_ref_a, true, M, ds41::kHiddenSize, mp.cols, 0, 0, stream);
        }, 7);
        const double mp_after = bench_cold_ms([&]() {
            const int n_loc = ds41::kHiddenSize / 4;
            ds41::runtime::debug_linear_fp8_prequant(
                d_afp8, d_asc, mp, d_sh_a, true, M, n_loc, mp.cols, rank_id * n_loc, 0, stream);
            if (M > 1) {
                ds41::sharded::launch_unpack_rowshard_bf16(d_ag_buf, d_ref_a, M, n_loc, stream);
            }
        }, 7);

        const double eng_sav = eng_before - eng_after;
        const double qkv_sav = qkv_before - qkv_after;
        const double mp_sav  = mp_before  - mp_after;
        const double tot_sav = eng_sav + qkv_sav + mp_sav;
        std::printf("  M=%-2d | %5.3f -> %5.3f (%+6.3f) | %5.3f -> %5.3f (%+6.3f) | %5.3f -> %5.3f (%+6.3f) | %+6.3f ms/step\n",
                    M, eng_before, eng_after, -eng_sav,
                    qkv_before, qkv_after, -qkv_sav,
                    mp_before, mp_after, -mp_sav, -tot_sav);
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_afp8));
    CHECK_CUDA(cudaFree(d_asc));
    CHECK_CUDA(cudaFree(d_ref_a));
    CHECK_CUDA(cudaFree(d_ref_b));
    CHECK_CUDA(cudaFree(d_ag_buf));
    CHECK_CUDA(cudaFree(d_sh_a));
    CHECK_CUDA(cudaFree(d_sh_b));
    CHECK_CUDA(cudaFree(d_qr_loc));
    CHECK_CUDA(cudaFree(d_kv_loc));
    CHECK_CUDA(cudaFree(d_l2flush));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

// ============================================================================
// Test 3: End-to-End `Ds41Tp4Runtime` Parity (`DS41_SHARD_*=0` vs `1`)
//   Runs 4 `Ds41Tp4Runtime` instances (rank=0..3) sharing `rank3.ds41`'s full
//   replicated weights on L1 (Engram), L14 (Engram), and `main_proj` (DSpark)
//   exchanging via an exact 4-rank GPU `allgather_bf16` callback -> 0 BIT DIFFS!
// ============================================================================
void test_runtime_e2e_sharded_parity(const ds41::runtime::Ds41ModelWeights& base_weights) {
    std::printf("\n[Test 3] End-to-End `Ds41Tp4Runtime` Parity (DS41_SHARD_*=0 vs 1 on L1 Engram, L14 Engram, L20, main_proj)...\n");

    // Verify with a single-Spark 4-rank in-process GPU AllGather oracle that executes
    // ranks 0, 1, 2, 3 in lockstep on the exact same replicated weights!
    // For each rank r in 0..3, build a thin manual Ds41ModelWeights view pointing zero-copy
    // into `base_weights` (L1, L14, L20, dspark).
    std::array<ds41::runtime::Ds41ModelWeights, 4> rank_weights;
    for (int r = 0; r < 4; ++r) {
        rank_weights[r].set_manual_global(
            r, 4,
            base_weights.embed_weight(),
            base_weights.final_norm(),
            base_weights.head_weight(),
            base_weights.head_vocab_offset());
        rank_weights[r].set_manual_layer(1,  base_weights.layer(1));
        rank_weights[r].set_manual_layer(14, base_weights.layer(14));
        rank_weights[r].set_manual_layer(20, base_weights.layer(20));
        rank_weights[r].set_manual_dspark(base_weights.dspark());
    }

    // Shared in-process 4-rank GPU barrier-free sequential AllGather helper:
    // Because we test a single layer at a time, we run rank 0..3 with a custom
    // `allgather_bf16` backed by pre-recorded rank slices OR threaded 4-rank barrier!
    struct InProcGpuAg4 {
        std::mutex mtx;
        std::condition_variable cv;
        std::vector<__nv_bfloat16> slices[4];
        int enter_cnt = 0;
        int exit_cnt  = 0;
        uint32_t enter_gen = 0;
        uint32_t exit_gen  = 0;
        size_t cur_elems = 0;

        bool exchange(int r, const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t elems, cudaStream_t stream) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> local(elems);
            CHECK_CUDA(cudaMemcpy(local.data(), d_in, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            std::vector<__nv_bfloat16> gathered(4u * elems);
            {
                std::unique_lock<std::mutex> lk(mtx);
                const uint32_t my_enter = enter_gen;
                if (enter_cnt == 0) cur_elems = elems;
                CHECK_TRUE(cur_elems == elems, "allgather_bf16 elem_count mismatch across ranks");
                slices[r] = std::move(local);
                ++enter_cnt;
                if (enter_cnt == 4) {
                    enter_cnt = 0;
                    ++enter_gen;
                    cv.notify_all();
                } else {
                    cv.wait(lk, [&]() { return enter_gen != my_enter; });
                }

                // Copy all 4 ranks' slices while holding the exit barrier so no rank can
                // overwrite `slices[]` in a subsequent call before all 4 ranks have read!
                for (int sr = 0; sr < 4; ++sr) {
                    std::memcpy(gathered.data() + static_cast<size_t>(sr) * elems,
                                slices[sr].data(), elems * sizeof(__nv_bfloat16));
                }

                const uint32_t my_exit = exit_gen;
                ++exit_cnt;
                if (exit_cnt == 4) {
                    exit_cnt = 0;
                    ++exit_gen;
                    cv.notify_all();
                } else {
                    cv.wait(lk, [&]() { return exit_gen != my_exit; });
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(
                d_out, gathered.data(), 4u * elems * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, stream));
            return cudaStreamSynchronize(stream) == cudaSuccess;
        }
    };

    const int test_Ms[] = {1, 6, 16, 64};
    constexpr int kMaxM = 64;
    std::vector<__nv_bfloat16> h_engram_rows(static_cast<size_t>(kMaxM) * ds41::runtime::kEngramFlatDim);
    fill_deterministic_bf16(h_engram_rows, 0x1122334455667788ull);
    std::vector<__nv_bfloat16> h_h4_init(static_cast<size_t>(kMaxM) * ds41::kHcMult * ds41::kHiddenSize);
    fill_deterministic_bf16(h_h4_init, 0x8877665544332211ull);
    std::vector<float> h_pm_init(static_cast<size_t>(kMaxM) * ds41::kHcMult, 0.25f);

    setenv("DS41_SHARD_QKV_MAX_M", "64", 1);
    setenv("DS41_CUDA_GRAPH", "0", 1);

    auto run_config = [&](bool shard_on, int M, int layer_id,
                          std::vector<__nv_bfloat16>& h4_out_rank3,
                          std::vector<__nv_bfloat16>& dspark_kv_out_rank3) {
        setenv("DS41_SHARD_ENGRAM_WKV", shard_on ? "1" : "0", 1);
        setenv("DS41_SHARD_QKV",        shard_on ? "1" : "0", 1);
        setenv("DS41_SHARD_MAIN_PROJ",  shard_on ? "1" : "0", 1);

        InProcGpuAg4 ag;
        std::array<std::unique_ptr<ds41::runtime::Ds41Tp4Runtime>, 4> rts;
        for (int r = 0; r < 4; ++r) {
            rts[r] = std::make_unique<ds41::runtime::Ds41Tp4Runtime>();
            ds41::runtime::ForwardConfig fcfg{};
            fcfg.max_slots = 64;
            fcfg.kv_pool_tokens = 4096;
            fcfg.max_batch_tokens = 64;
            fcfg.start_layer = layer_id;
            fcfg.end_layer = layer_id + 1;
            fcfg.run_embed = false;
            fcfg.run_lm_head = false;

            ds41::runtime::Tp4CommHooks comm{};
            comm.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
            comm.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
            comm.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };
            comm.ring_decode_ag_enabled = true;
            comm.allgather_bf16 = [&ag, r](
                const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t elems, cudaStream_t st, uint32_t
            ) -> bool {
                return ag.exchange(r, d_in, d_out, elems, st);
            };

            ds41::runtime::EngramRuntimeProvider eng{};
            eng.fetch_rows = [&h_engram_rows](
                int, const int32_t*, const int32_t*, const int32_t*,
                int mc, __nv_bfloat16* d_dst, cudaStream_t st
            ) -> ds41::runtime::EngramFetchStatus {
                const size_t nbytes = static_cast<size_t>(mc) * ds41::runtime::kEngramFlatDim * sizeof(__nv_bfloat16);
                if (cudaMemcpyAsync(d_dst, h_engram_rows.data(), nbytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    return ds41::runtime::EngramFetchStatus::ERROR;
                }
                return ds41::runtime::EngramFetchStatus::READY;
            };

            std::string err;
            CHECK_TRUE(rts[r]->init(&rank_weights[r], fcfg, comm, eng, &err),
                       "runtime init failed rank=%d: %s", r, err.c_str());
        }

        std::vector<int32_t> sids(static_cast<size_t>(M));
        std::vector<int32_t> toks(static_cast<size_t>(M), 42);
        std::vector<int32_t> pos(static_cast<size_t>(M), 0);
        for (int i = 0; i < M; ++i) sids[static_cast<size_t>(i)] = i;

        std::array<std::thread, 4> threads;
        for (int r = 0; r < 4; ++r) {
            threads[r] = std::thread([&, r]() {
                const size_t h4_elems = static_cast<size_t>(M) * ds41::kHcMult * ds41::kHiddenSize;
                const size_t pm_elems = static_cast<size_t>(M) * ds41::kHcMult;
                __nv_bfloat16* d_h4 = nullptr;
                float* d_pm = nullptr;
                CHECK_CUDA(cudaMalloc(&d_h4, h4_elems * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&d_pm, pm_elems * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(d_h4, h_h4_init.data(), h4_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_pm, h_pm_init.data(), pm_elems * sizeof(float), cudaMemcpyHostToDevice));

                std::string err;
                ds41::runtime::ForwardOutput fout{};
                if (r == 3) {
                    h4_out_rank3.resize(h4_elems);
                    fout.h_streams4_bf16_out = h4_out_rank3.data();
                }
                CHECK_TRUE(rts[r]->forward_tokens(
                               sids.data(), toks.data(), pos.data(), M, nullptr, &fout,
                               d_h4, d_pm, &err),
                           "forward_tokens failed L%d r=%d: %s", layer_id, r, err.c_str());

                // Also test `commit_dspark_window_from_batch` (`main_proj`) when layer_id == 1!
                if (layer_id == 1) {
                    const int B_d = std::min(M, 4);
                    std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(B_d) * 3 * ds41::kHiddenSize);
                    fill_deterministic_bf16(h_taps, 0xFEEDFACE01020304ull);
                    CHECK_CUDA(cudaMemcpy(rts[r]->d_slot_taps_mut(), h_taps.data(),
                                          h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                    std::vector<int32_t> d_slots = {0, 1, 2, 3};
                    std::vector<int32_t> d_toks  = {10, 20, 30, 40};
                    std::vector<int32_t> d_apos  = {0, 0, 0, 0};
                    std::vector<int32_t> d_out(4 * 4, 0);
                    CHECK_TRUE(rts[r]->draft_dspark_block(
                                   d_slots.data(), d_toks.data(), d_apos.data(), B_d, 4,
                                   nullptr, 1.0, d_out.data(), &err),
                               "draft_dspark_block failed r=%d: %s", r, err.c_str());
                    if (r == 3) {
                        const size_t kv_elems = static_cast<size_t>(B_d) * ds41::kSwaWindow * ds41::kHeadDim;
                        dspark_kv_out_rank3.resize(kv_elems);
                        CHECK_CUDA(cudaMemcpy(dspark_kv_out_rank3.data(), rts[r]->d_dspark_win_kv(0),
                                              kv_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    }
                }

                CHECK_CUDA(cudaFree(d_h4));
                CHECK_CUDA(cudaFree(d_pm));
            });
        }
        for (auto& t : threads) t.join();
    };

    const int e2e_layers[] = {1, 14, 20};
    for (int L : e2e_layers) {
        for (int M : test_Ms) {
            std::vector<__nv_bfloat16> h4_rep, h4_sh, dkv_rep, dkv_sh;
            run_config(false, M, L, h4_rep, dkv_rep);
            run_config(true,  M, L, h4_sh,  dkv_sh);
            size_t bad_i = 0;
            const size_t h4_diffs = count_bf16_bit_diffs(h4_rep, h4_sh, &bad_i);
            CHECK_TRUE(h4_diffs == 0u,
                       "Runtime E2E L%d M=%d h4 bit diffs=%zu (first=%zu)", L, M, h4_diffs, bad_i);
            if (L == 1) {
                const size_t dk_diffs = count_bf16_bit_diffs(dkv_rep, dkv_sh, &bad_i);
                CHECK_TRUE(dk_diffs == 0u,
                           "Runtime E2E DSpark main_proj win_kv M=%d bit diffs=%zu (first=%zu)", M, dk_diffs, bad_i);
            }
        }
    }
    std::printf("  [PASS] `Ds41Tp4Runtime` E2E (L1 Engram + L14 Engram + L20 CSA2 + DSpark main_proj+attn) across M={1,6,16,64}: 0 BIT DIFFS!\n");
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* pack_path = "/path/to/models/ds41-pack-tp4/rank3.ds41";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) {
            pack_path = argv[++i];
        }
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 8B TP4 Sharded Replicated Reads Verification ===\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Live GPU Direct-MR Ring ALLGATHER_BF16_1HOP + CUDA Graph test (fast, no pack needed)
    test_gpu_ring_allgather_bf16_1hop();

    // 2. Load real 40-layer TP4 rank3.ds41 pack ONCE
    ds41::pack::PackVmmLoader loader;
    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    CHECK_TRUE(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed: %s", pack_path);
    CHECK_TRUE(weights.bind_from_pack(loader, 3, ds41::kWorldSize, /*require_all_40=*/true, &err),
               "bind_from_pack failed: %s", err.c_str());
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nLoaded real 40L pack %s in %.2f s (layers=%d, dspark=%d)\n",
                pack_path, load_s, weights.num_bound_layers(), weights.has_dspark() ? 1 : 0);

    // 3. Real pack per-tensor 0-BIT-DIFF parity + cold-DRAM microbenchmark
    test_real_pack_parity_and_microbench(weights);

    // 4. End-to-end `Ds41Tp4Runtime` parity (DS41_SHARD_*=0 vs 1)
    test_runtime_e2e_sharded_parity(weights);

    std::printf("\n=== ALL PASS 8B REAL-PACK PARITY & MICROBENCH CHECKS PASSED (0 BIT DIFFERENCES)! ===\n");
    return 0;
}

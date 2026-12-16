// ============================================================================
// tests/test_cdfp16_roce_wire_host.cpp — Pass 15M 4-Rank Simulated Loopback
//   Verification for CDFP-16 0-ULP Lossless ReduceScatter over RoCE Wire
//
// Exercises the exact 2-round (Round-1 fixed `PREFILL_RS_F32_TO_BF16` +
// Round-2a fixed `ALLGATHER_BYTES_1HOP` bitmap + Round-2b variable-length
// `ALLTOALL_VAR_BYTES_1HOP` sparse patch) protocol across 4 concurrent ranks
// using real `GpuDirectRingAllocator` + `GpuDirectRingProxy` on BOTH:
//   1. Simulated Direct-MR 1-sided RDMA_WRITE fabric (`RdmaDirect4MeshT`)
//   2. Legacy two-sided `InProcessDirect4Fabric` (`exchange_round` fallback)
// ============================================================================

#include "ds41_cdfp16_rs.hpp"
#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::cdfp16;
using namespace ds41::comm;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ============================================================================
// Lightweight 4-Rank Direct-MR Loopback Fabric (1-sided RDMA_WRITE + CQE)
// ============================================================================
class SimDirectMrFabric {
public:
    void attach_rank(int rank, uint8_t* slab_ptr, size_t slab_bytes) {
        slabs_[rank] = slab_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    bool post_write(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 ||
            src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slabs_[src_rank];
        uint8_t* dst_slab = slabs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) return false;
        if (data_bytes > 0u) {
            if (local_off + data_bytes > slab_bytes_[src_rank] ||
                remote_off + data_bytes > slab_bytes_[dst_rank]) {
                return false;
            }
            std::memcpy(dst_slab + remote_off, src_slab + local_off, data_bytes);
        }
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + remote_flag_off);
        ring_host_store_release(flag_ptr, flag_val);

        const int pidx = ring_peer_index(src_rank, dst_rank);
        {
            std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
            cq_[src_rank][pidx][rail].push_back(wr_id);
        }
        if (data_bytes > 0u) {
            total_data_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
            total_data_writes_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            total_flag_only_writes_.fetch_add(1u, std::memory_order_relaxed);
        }
        return true;
    }

    int poll_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* out, int max_n) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = cq_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_n && !q.empty()) {
            out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

    uint64_t total_data_bytes() const noexcept { return total_data_bytes_.load(std::memory_order_relaxed); }
    uint64_t total_flag_only_writes() const noexcept { return total_flag_only_writes_.load(std::memory_order_relaxed); }
    void reset_counters() noexcept {
        total_data_bytes_.store(0u, std::memory_order_relaxed);
        total_data_writes_.store(0u, std::memory_order_relaxed);
        total_flag_only_writes_.store(0u, std::memory_order_relaxed);
    }

private:
    uint8_t* slabs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> cq_[4][3][2];
    std::atomic<uint64_t> total_data_bytes_{0u};
    std::atomic<uint64_t> total_data_writes_{0u};
    std::atomic<uint64_t> total_flag_only_writes_{0u};
};

class SimDirectMrLink {
public:
    SimDirectMrLink(SimDirectMrFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}

    size_t direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool   direct_slab_ready() const noexcept { return true; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write(
            self_rank_, peer_rank_, rail, local_off, remote_off, data_bytes,
            remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

    // Unused on Direct-MR path, required by RdmaDirect4MeshT concept
    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    const uint8_t* direct_wire_recv_ptr() const noexcept { return nullptr; }
    bool post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool wait_exchange_full_duplex() { return false; }

private:
    SimDirectMrFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0u;
};

// ============================================================================
// 4-Rank Harness supporting BOTH Direct-MR and Legacy `exchange_round` Modes
// ============================================================================
struct FourRankWireHarness {
    bool use_direct_mr = true;
    size_t slot_rx_bytes = 0u;
    size_t slot_tx_bytes = 0u;

    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<GpuDirectRingProxy, 4>     proxies;

    // Direct-MR mode state
    SimDirectMrFabric mr_fabric;
    std::array<std::array<std::unique_ptr<SimDirectMrLink>, 3>, 4> mr_links;
    std::array<RdmaDirect4MeshT<SimDirectMrLink>, 4> mr_meshes;

    // Legacy `exchange_round` mode state
    std::unique_ptr<InProcessDirect4Fabric> legacy_fabric;
    std::array<std::unique_ptr<InProcessDirect4Transport>, 4> legacy_transports;

    bool init(bool direct_mr, size_t rx_bytes, bool rsbal_enabled = true, size_t pairwise_min_bytes = 4096u) {
        use_direct_mr = direct_mr;
        slot_rx_bytes = rx_bytes;
        slot_tx_bytes = 3u * rx_bytes;

        if (!use_direct_mr) {
            legacy_fabric = std::make_unique<InProcessDirect4Fabric>(
                std::min<size_t>(rx_bytes, 256u * 1024u), kGpuDirectRingRsbalMinBytes);
        }

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = slot_tx_bytes;
            scfg.slot_rx_bytes = slot_rx_bytes;
            scfg.slot_aux_bytes = 4096u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            if (!allocs[r].allocate_ring_slab(scfg)) return false;
            if (use_direct_mr) {
                mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()),
                                      allocs[r].slab_bytes());
            }
        }

        for (int r = 0; r < 4; ++r) {
            IRingTransport* tr = nullptr;
            if (use_direct_mr) {
                for (int k = 0; k < 3; ++k) {
                    mr_links[r][k] = std::make_unique<SimDirectMrLink>(
                        mr_fabric, r, ring_peer_rank(r, k), slot_rx_bytes);
                }
                if (!mr_meshes[r].init(r, mr_links[r][0].get(), mr_links[r][1].get(), mr_links[r][2].get())) {
                    return false;
                }
                mr_meshes[r].set_direct_mr_enabled(true);
                tr = &mr_meshes[r];
            } else {
                legacy_transports[r] = std::make_unique<InProcessDirect4Transport>(*legacy_fabric, r);
                tr = legacy_transports[r].get();
            }

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.pin_cpu = -1;
            pcfg.rsbal_enabled = rsbal_enabled;
            pcfg.rsbal_min_bytes = 256u; // Low threshold in tests to exercise dual-rail split!
            pcfg.inline_max_bytes = kGpuDirectRingInlineMaxBytes;
            pcfg.pairwise_min_bytes = pairwise_min_bytes;
            pcfg.enable_direct_mr = use_direct_mr;
            pcfg.idle_spin_ns = 1000000ull;
            if (!proxies[r].start(allocs[r].control_host(), tr, pcfg)) return false;
        }
        return true;
    }

    ~FourRankWireHarness() {
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        if (legacy_fabric) legacy_fabric->abort_all();
    }

    uint64_t total_tx_bytes_all_ranks() const noexcept {
        uint64_t sum = 0u;
        for (int r = 0; r < 4; ++r) {
            if (use_direct_mr) sum += mr_meshes[r].stats().total_tx_bytes;
            else if (legacy_transports[r]) sum += legacy_transports[r]->stats().total_tx_bytes;
        }
        return sum;
    }
};

// Host-side exact mirror of `launch_cdfp16_ring_reducescatter_f32_to_bf16`
// running one rank over the real `GpuDirectRingProxy` 3-op wire protocol!
struct RankWireMetrics {
    uint64_t r1_tx_bytes   = 0u;
    uint64_t bm_tx_bytes   = 0u;
    uint64_t r2_tx_bytes   = 0u;
    size_t   total_uncert  = 0u;
    size_t   total_esc32   = 0u;
    size_t   chunks_run    = 0u;
};

bool run_rank_cdfp16_roce_wire(
    GpuDirectRingControl* ctrl,
    int self_rank,
    const float* in_4q,
    size_t q_elems,
    size_t slot_cap_bytes,
    bool rsbal_enabled,
    uint16_t* out_bf16,
    RankWireMetrics& metrics
) {
    metrics = RankWireMetrics{};
    if (q_elems == 0u) return true;
    const size_t chunk_cap = max_chunk_elems_for_slot_cap(slot_cap_bytes);
    if (chunk_cap < kBlockSize) return false;

    const uint32_t r1_flags =
        (rsbal_enabled ? kRingFlagRsbalDualRail : kRingFlagNone) | kRingFlagInlineHint;
    const uint32_t r2_flags =
        (rsbal_enabled ? kRingFlagForceDualRail : kRingFlagNone) | kRingFlagInlineHint;

    for (size_t chunk_off = 0u; chunk_off < q_elems; chunk_off += chunk_cap) {
        const size_t cnt = std::min(chunk_cap, q_elems - chunk_off);
        const size_t nb = num_blocks(cnt);
        const size_t codes_bytes = r1_codes_bytes(cnt);
        const size_t r1_bytes = r1_wire_bytes(cnt);
        const size_t bmap_bytes = bitmap_bytes(cnt);
        const size_t patch_slot_stride = r2_max_patch_wire_bytes(cnt);
        ++metrics.chunks_run;

        // ---- Step 1: Encode 4 quarters -> Self HBM + Ring TX Slot (`PREFILL_RS_F32_TO_BF16`) ----
        std::vector<uint16_t> self_codes(cnt);
        std::vector<uint8_t>  self_emax(nb);
        std::vector<uint16_t> peer_tx_codes[3];
        std::vector<uint8_t>  peer_tx_emax[3];

        encode_host(in_4q + static_cast<size_t>(self_rank) * q_elems + chunk_off,
                    cnt, self_codes.data(), self_emax.data());

        const uint64_t next_r1_seq = ctrl->gpu_seq_counter + 1ull;
        if (!ring_host_wait_send_credit(ctrl, next_r1_seq)) return false;
        GpuDirectRingSlot& s0 = ctrl->slots[ring_slot_index(next_r1_seq, ctrl->initial_seq)];
        for (int k = 0; k < 3; ++k) {
            const int peer = ring_peer_rank(self_rank, k);
            peer_tx_codes[k].resize(cnt);
            peer_tx_emax[k].resize(nb);
            encode_host(in_4q + static_cast<size_t>(peer) * q_elems + chunk_off,
                        cnt, peer_tx_codes[k].data(), peer_tx_emax[k].data());
            uint8_t* dst = s0.tx_buf + static_cast<size_t>(k) * r1_bytes;
            std::memset(dst, 0, r1_bytes);
            std::memcpy(dst, peer_tx_codes[k].data(), cnt * sizeof(uint16_t));
            std::memcpy(dst + codes_bytes, peer_tx_emax[k].data(), nb * sizeof(uint8_t));
        }
        uint64_t r1_seq = 0ull;
        if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                                       static_cast<uint64_t>(r1_bytes / sizeof(float)),
                                       static_cast<uint32_t>(sizeof(float)), r1_flags, &r1_seq)) {
            return false;
        }
        if (!ring_host_wait_slot(ctrl, r1_seq)) return false;
        metrics.r1_tx_bytes += 3u * r1_bytes;

        // ---- Step 2: Copy RX Round-1 & Certify ----
        std::vector<uint16_t> rx_codes[3];
        std::vector<uint8_t>  rx_emax[3];
        const uint16_t* c_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        const uint8_t*  em_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        c_ptrs[self_rank]  = self_codes.data();
        em_ptrs[self_rank] = self_emax.data();
        for (int k = 0; k < 3; ++k) {
            const int peer = ring_peer_rank(self_rank, k);
            rx_codes[k].resize(cnt);
            rx_emax[k].resize(nb);
            std::memcpy(rx_codes[k].data(), s0.rx_buf[k], cnt * sizeof(uint16_t));
            std::memcpy(rx_emax[k].data(), s0.rx_buf[k] + codes_bytes, nb * sizeof(uint8_t));
            c_ptrs[peer]  = rx_codes[k].data();
            em_ptrs[peer] = rx_emax[k].data();
        }

        std::vector<uint32_t> self_bitmap(bitmap_words(cnt), 0u);
        std::vector<uint32_t> self_uncert_idx(cnt);
        const size_t n_uncert_self = certify_reduce4_host(
            c_ptrs, em_ptrs, cnt, out_bf16 + chunk_off, self_bitmap.data(), self_uncert_idx.data());
        metrics.total_uncert += n_uncert_self;

        // ---- Step 3: Round-2a Bitmap Broadcast (`ALLGATHER_BYTES_1HOP`) ----
        const uint64_t next_bm_seq = ctrl->gpu_seq_counter + 1ull;
        if (!ring_host_wait_send_credit(ctrl, next_bm_seq)) return false;
        GpuDirectRingSlot& s1 = ctrl->slots[ring_slot_index(next_bm_seq, ctrl->initial_seq)];
        std::memcpy(s1.tx_buf, self_bitmap.data(), bmap_bytes);
        uint64_t bm_seq = 0ull;
        if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                       static_cast<uint64_t>(bmap_bytes), 1u, r1_flags, &bm_seq)) {
            return false;
        }
        if (!ring_host_wait_slot(ctrl, bm_seq)) return false;
        metrics.bm_tx_bytes += 3u * bmap_bytes;

        std::vector<uint32_t> peer_bitmaps[3];
        for (int k = 0; k < 3; ++k) {
            peer_bitmaps[k].resize(bitmap_words(cnt));
            std::memcpy(peer_bitmaps[k].data(), s1.rx_buf[k], bmap_bytes);
        }

        // ---- Step 4: Pack 3 Peer Sparse Patches -> Variable TX (`ALLTOALL_VAR_BYTES_1HOP`) ----
        const uint64_t next_r2_seq = ctrl->gpu_seq_counter + 1ull;
        if (!ring_host_wait_send_credit(ctrl, next_r2_seq)) return false;
        GpuDirectRingSlot& s2 = ctrl->slots[ring_slot_index(next_r2_seq, ctrl->initial_seq)];

        std::vector<uint32_t> tmp_uncert_idx(cnt);
        for (int k = 0; k < 3; ++k) {
            const int peer = ring_peer_rank(self_rank, k);
            const size_t n_u = bitmap_to_uncert_idx_host(peer_bitmaps[k].data(), cnt, tmp_uncert_idx.data());
            const size_t low11_w = patch_low11_words(n_u);
            const size_t low11_pad = r2_low11_padded_bytes(n_u);
            std::vector<uint32_t> low11_buf(low11_w, 0u);
            std::vector<EscapePatch> esc_buf;
            pack_patch_host(in_4q + static_cast<size_t>(peer) * q_elems + chunk_off,
                            peer_tx_codes[k].data(), tmp_uncert_idx.data(), n_u,
                            low11_buf.data(), esc_buf);
            const size_t n_e = esc_buf.size();
            const size_t total_b = r2_patch_wire_bytes(n_u, n_e);
            if (total_b > patch_slot_stride) return false;

            uint8_t* dst = s2.tx_buf + static_cast<size_t>(k) * patch_slot_stride;
            RingVarSliceHeader hdr{};
            hdr.magic = kRingVarSliceMagic;
            hdr.total_bytes = static_cast<uint32_t>(total_b);
            hdr.meta0 = static_cast<uint32_t>(n_u);
            hdr.meta1 = static_cast<uint32_t>(n_e);
            std::memcpy(dst, &hdr, sizeof(hdr));
            if (low11_w > 0u) {
                std::memcpy(dst + kWirePatchHeaderBytes, low11_buf.data(), low11_w * sizeof(uint32_t));
            }
            if (low11_pad > low11_w * sizeof(uint32_t)) {
                std::memset(dst + kWirePatchHeaderBytes + low11_w * sizeof(uint32_t), 0,
                            low11_pad - low11_w * sizeof(uint32_t));
            }
            if (n_e > 0u) {
                std::memcpy(dst + kWirePatchHeaderBytes + low11_pad, esc_buf.data(),
                            n_e * sizeof(EscapePatch));
            }
            metrics.r2_tx_bytes += total_b;
        }

        uint64_t r2_seq = 0ull;
        if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
                                       static_cast<uint64_t>(patch_slot_stride), 1u, r2_flags, &r2_seq)) {
            return false;
        }

        // Overlap self patch packing while proxy executes Round-2b!
        std::vector<uint32_t> patch_low11_4r[4];
        std::vector<EscapePatch> patch_esc32_4r[4];
        patch_low11_4r[self_rank].resize(patch_low11_words(n_uncert_self), 0u);
        pack_patch_host(in_4q + static_cast<size_t>(self_rank) * q_elems + chunk_off,
                        self_codes.data(), self_uncert_idx.data(), n_uncert_self,
                        patch_low11_4r[self_rank].data(), patch_esc32_4r[self_rank]);
        metrics.total_esc32 += patch_esc32_4r[self_rank].size();

        if (!ring_host_wait_slot(ctrl, r2_seq)) return false;

        // ---- Step 5: Validate & Unpack 3 Peer Patches, Apply Exact Reduce4 ----
        for (int k = 0; k < 3; ++k) {
            const int peer = ring_peer_rank(self_rank, k);
            const uint8_t* src = s2.rx_buf[k];
            RingVarSliceHeader rx_hdr{};
            std::memcpy(&rx_hdr, src, sizeof(rx_hdr));
            if (rx_hdr.magic != kRingVarSliceMagic ||
                rx_hdr.meta0 != static_cast<uint32_t>(n_uncert_self) ||
                rx_hdr.meta1 > static_cast<uint32_t>(cnt)) {
                return false;
            }
            const size_t low11_w = patch_low11_words(rx_hdr.meta0);
            const size_t low11_pad = r2_low11_padded_bytes(rx_hdr.meta0);
            const size_t expected_b = r2_patch_wire_bytes(rx_hdr.meta0, rx_hdr.meta1);
            if (rx_hdr.total_bytes != static_cast<uint32_t>(expected_b) ||
                expected_b > patch_slot_stride) {
                return false;
            }
            patch_low11_4r[peer].resize(low11_w);
            if (low11_w > 0u) {
                std::memcpy(patch_low11_4r[peer].data(), src + kWirePatchHeaderBytes,
                            low11_w * sizeof(uint32_t));
            }
            patch_esc32_4r[peer].resize(rx_hdr.meta1);
            if (rx_hdr.meta1 > 0u) {
                std::memcpy(patch_esc32_4r[peer].data(), src + kWirePatchHeaderBytes + low11_pad,
                            rx_hdr.meta1 * sizeof(EscapePatch));
            }
            metrics.total_esc32 += rx_hdr.meta1;
        }

        const uint32_t* p_ptrs[4]{
            patch_low11_4r[0].data(), patch_low11_4r[1].data(),
            patch_low11_4r[2].data(), patch_low11_4r[3].data()};
        const EscapePatch* e_ptrs[4]{
            patch_esc32_4r[0].data(), patch_esc32_4r[1].data(),
            patch_esc32_4r[2].data(), patch_esc32_4r[3].data()};
        const size_t n_esc[4]{
            patch_esc32_4r[0].size(), patch_esc32_4r[1].size(),
            patch_esc32_4r[2].size(), patch_esc32_4r[3].size()};

        apply_patch_reduce4_host(
            c_ptrs, em_ptrs, p_ptrs, e_ptrs, n_esc,
            self_uncert_idx.data(), n_uncert_self, out_bf16 + chunk_off);
    }

    return true;
}

// Execute a 4-rank concurrent CDFP-16 ReduceScatter and verify 0 / N bit diffs!
struct FourRankVerifyResult {
    size_t   total_diffs  = 0u;
    uint64_t r1_tx_bytes  = 0u;
    uint64_t bm_tx_bytes  = 0u;
    uint64_t r2_tx_bytes  = 0u;
    size_t   total_uncert = 0u;
    size_t   chunks_per_r = 0u;
};

FourRankVerifyResult run_4rank_and_verify(
    FourRankWireHarness& h,
    const std::array<std::vector<float>, 4>& rank_inputs,
    size_t q_elems,
    bool rsbal_enabled
) {
    std::array<std::vector<uint16_t>, 4> out_bf16;
    std::array<RankWireMetrics, 4> m{};
    std::array<bool, 4> ok{false, false, false, false};
    for (int r = 0; r < 4; ++r) out_bf16[r].assign(q_elems, 0xDEADu);

    std::array<std::thread, 4> threads;
    for (int r = 0; r < 4; ++r) {
        threads[r] = std::thread([&, r]() {
            ok[r] = run_rank_cdfp16_roce_wire(
                h.allocs[r].control_host(), r,
                rank_inputs[r].data(), q_elems, h.slot_rx_bytes,
                rsbal_enabled, out_bf16[r].data(), m[r]);
        });
    }
    for (int r = 0; r < 4; ++r) threads[r].join();

    for (int r = 0; r < 4; ++r) {
        CHECK(ok[r], "4-rank CDFP-16 RoCE wire execution failed");
    }

    FourRankVerifyResult res{};
    for (int r = 0; r < 4; ++r) {
        res.r1_tx_bytes  += m[r].r1_tx_bytes;
        res.bm_tx_bytes  += m[r].bm_tx_bytes;
        res.r2_tx_bytes  += m[r].r2_tx_bytes;
        res.total_uncert += m[r].total_uncert;
        res.chunks_per_r  = m[r].chunks_run;

        // Verify exact canonical ((r0 + r1) + (r2 + r3)) -> RNE BF16 on rank r's owned quarter!
        const size_t q_off = static_cast<size_t>(r) * q_elems;
        for (size_t i = 0; i < q_elems; ++i) {
            const uint16_t ref = reduce4_exact_bf16_bits(
                rank_inputs[0][q_off + i], rank_inputs[1][q_off + i],
                rank_inputs[2][q_off + i], rank_inputs[3][q_off + i]);
            if (out_bf16[r][i] != ref) {
                ++res.total_diffs;
            }
        }
    }
    return res;
}

void fill_adversarial_quarter(std::array<std::vector<float>, 4>& in, int q, size_t q_elems, uint32_t seed) {
    const uint32_t pool[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x00008000u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
        0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC01234u,
    };
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, 15);
    const size_t base = static_cast<size_t>(q) * q_elems;
    for (size_t i = 0; i < q_elems; ++i) {
        if (i < 16u) {
            for (int r = 0; r < 4; ++r) in[r][base + i] = ((i >> r) & 1u) ? -0.0f : +0.0f;
        } else if ((i & 3u) == 0u) {
            // Exact BF16 tie midpoint forcing 100% uncertified!
            const uint32_t mid = 0x3F808000u + (static_cast<uint32_t>(i & 127u) << 16);
            const float t = u32_to_f32(mid);
            const float qv = t * 0.25f;
            in[0][base + i] = qv;
            in[1][base + i] = qv;
            in[2][base + i] = qv;
            in[3][base + i] = t - (qv + qv) - qv;
        } else {
            for (int r = 0; r < 4; ++r) in[r][base + i] = u32_to_f32(pool[pick(rng)]);
        }
    }
}

void fill_all_hard_escape_quarter(std::array<std::vector<float>, 4>& in, int q, size_t q_elems) {
    // 100% uncertified + 100% EscapePatch (all NaN / Inf / low-emax subnormals)!
    const uint32_t esc_vals[4] = {0x7FC00001u, 0x7F800000u, 0xFF800000u, 0x00000001u};
    const size_t base = static_cast<size_t>(q) * q_elems;
    for (size_t i = 0; i < q_elems; ++i) {
        for (int r = 0; r < 4; ++r) {
            in[r][base + i] = u32_to_f32(esc_vals[(i + static_cast<size_t>(r)) & 3u]);
        }
    }
}

void fill_zero_uncert_quarter(std::array<std::vector<float>, 4>& in, int q, size_t q_elems) {
    // Powers of 2 / exact zeros -> 0% uncertified (0 bits set in bitmap -> 16B Round-2b header only!)
    const size_t base = static_cast<size_t>(q) * q_elems;
    for (size_t i = 0; i < q_elems; ++i) {
        const float v = ((i & 7u) == 0u) ? 0.0f : static_cast<float>(1u << (i & 3u));
        for (int r = 0; r < 4; ++r) in[r][base + i] = v;
    }
}

void fill_normal_llm_quarter(std::array<std::vector<float>, 4>& in, int q, size_t q_elems, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const size_t base = static_cast<size_t>(q) * q_elems;
    for (size_t i = 0; i < q_elems; ++i) {
        const float ch_scale = ((i & 63u) == 7u) ? 4.0f : (((i & 15u) == 0u) ? 0.25f : 1.0f);
        const float shared = norm(rng) * ch_scale;
        for (int r = 0; r < 4; ++r) {
            in[r][base + i] = (uni(rng) < 0.02f) ? 0.0f : (shared + norm(rng) * (0.25f * ch_scale));
        }
    }
}

void test_transport_mode(bool direct_mr, bool rsbal) {
    const char* mode_name = direct_mr ? (rsbal ? "Direct-MR(dual-rail)" : "Direct-MR(single-rail)")
                                      : (rsbal ? "Legacy-ExchangeRound(dual-rail)" : "Legacy-ExchangeRound(single-rail)");

    // 1. 0%-uncertified, normal 5%-uncertified, 100%-adversarial, and asymmetric 4-rank mix!
    {
        FourRankWireHarness h;
        CHECK(h.init(direct_mr, 1024u * 1024u, rsbal, 4096u), "harness init failed");

        // 1a. 0%-uncertified (exact 16B headers only in Round-2b!)
        {
            const size_t q_elems = 8192u;
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) in[r].resize(4u * q_elems);
            for (int q = 0; q < 4; ++q) fill_zero_uncert_quarter(in, q, q_elems);

            const auto res = run_4rank_and_verify(h, in, q_elems, rsbal);
            CHECK(res.total_diffs == 0u, "0%-uncertified diffs != 0");
            CHECK(res.total_uncert == 0u, "0%-uncertified expected 0 uncertified elements");
            CHECK(res.r2_tx_bytes == 4u * 3u * kWirePatchHeaderBytes,
                  "0%-uncertified must send ONLY 16B headers in Round-2b");
        }

        // 1b. Normal LLM distribution (q_elems = 65536 = default DS41_CDFP16_RS threshold!)
        {
            const size_t q_elems = kMinElemsPerRankDefault; // 65536 elems/rank
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) in[r].resize(4u * q_elems);
            for (int q = 0; q < 4; ++q) fill_normal_llm_quarter(in, q, q_elems, 20261215u + static_cast<uint32_t>(q));

            const auto res = run_4rank_and_verify(h, in, q_elems, rsbal);
            CHECK(res.total_diffs == 0u, "normal LLM 65536 diffs != 0");
            const double fp32_bytes = 4.0 * 3.0 * static_cast<double>(q_elems) * 4.0;
            const double cdfp_bytes = static_cast<double>(res.r1_tx_bytes + res.bm_tx_bytes + res.r2_tx_bytes);
            const double wire_x = fp32_bytes / cdfp_bytes;
            CHECK(wire_x >= 1.70 && wire_x <= 1.90, "normal LLM wire reduction outside expected ~1.78x band");
            std::printf("  [%s] Normal LLM (q_elems=%zu): 0 / %zu diffs | wire=%.2fx (FP32=%.2f MiB -> CDFP16=%.2f MiB)\n",
                        mode_name, q_elems, 4u * q_elems, wire_x,
                        fp32_bytes / (1024.0 * 1024.0), cdfp_bytes / (1024.0 * 1024.0));
        }

        // 1c. 100%-uncertified + 100%-escape adversarial across ALL 4 ranks!
        {
            const size_t q_elems = 16384u;
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) in[r].resize(4u * q_elems);
            for (int q = 0; q < 4; ++q) fill_all_hard_escape_quarter(in, q, q_elems);

            const auto res = run_4rank_and_verify(h, in, q_elems, rsbal);
            CHECK(res.total_diffs == 0u, "100%-escape adversarial diffs != 0");
            CHECK(res.total_uncert == 4u * q_elems, "100%-escape adversarial must mark 100% uncertified");
        }

        // 1d. Asymmetric 4-rank mix (Rank 0: 0%, Rank 1: 5%, Rank 2: mixed adv, Rank 3: 100%+esc)!
        {
            const size_t q_elems = 12288u;
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) in[r].resize(4u * q_elems);
            fill_zero_uncert_quarter(in, 0, q_elems);
            fill_normal_llm_quarter(in, 1, q_elems, 777u);
            fill_adversarial_quarter(in, 2, q_elems, 888u);
            fill_all_hard_escape_quarter(in, 3, q_elems);

            const auto res = run_4rank_and_verify(h, in, q_elems, rsbal);
            CHECK(res.total_diffs == 0u, "asymmetric 4-rank mix diffs != 0");
        }
    }

    // 2. Odd lengths & forced multi-chunk 3-slot ring wraparound (small 256 KiB slot!)
    {
        FourRankWireHarness h;
        CHECK(h.init(direct_mr, 256u * 1024u, rsbal, 2048u), "small-slot harness init failed");
        const size_t odd_sizes[] = {1u, 31u, 33u, 1001u, 27936u + 19u, 65537u};
        for (size_t q_elems : odd_sizes) {
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) in[r].resize(4u * q_elems);
            fill_zero_uncert_quarter(in, 0, q_elems);
            fill_normal_llm_quarter(in, 1, q_elems, 100u + static_cast<uint32_t>(q_elems));
            fill_adversarial_quarter(in, 2, q_elems, 200u + static_cast<uint32_t>(q_elems));
            fill_all_hard_escape_quarter(in, 3, q_elems);

            const auto res = run_4rank_and_verify(h, in, q_elems, rsbal);
            CHECK(res.total_diffs == 0u, "odd-length / multi-chunk diffs != 0");
            if (q_elems == 65537u) {
                CHECK(res.chunks_per_r >= 3u, "65537 @ 256 KiB slot must exercise >= 3 chunks & ring wrap");
            }
        }
    }

    std::printf("[PASS] %s (0%%, 5%% LLM, 100%%-escape adv, asymmetric 4-rank mix, odd lengths 1..65537, multi-chunk wrap: 0 BIT DIFFS!)\n",
                mode_name);
}

void test_cluster_caps_and_fail_closed() {
    // 1. ClusterCollectiveCaps agreement for `kClusterCapCdfp16Rs`
    {
        ClusterCollectiveCaps caps[4]{};
        for (int r = 0; r < 4; ++r) {
            caps[r].magic = kClusterCapsMagic;
            caps[r].flags = kClusterCapValidMask;
            caps[r].ring_max_elems = 512u * 5120u;
        }
        ClusterCollectiveCaps agreed{};
        bool mismatch = false;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && !mismatch,
              "full caps agreement failed");
        CHECK((agreed.flags & kClusterCapCdfp16Rs) != 0u, "kClusterCapCdfp16Rs should stay enabled");

        // Single rank disables DS41_CDFP16_RS -> clears cluster-wide!
        caps[2].flags &= ~kClusterCapCdfp16Rs;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && mismatch,
              "single-rank cdfp16 opt-out agreement failed");
        CHECK((agreed.flags & kClusterCapCdfp16Rs) == 0u,
              "kClusterCapCdfp16Rs must clear cluster-wide when one rank opts out");
        CHECK((agreed.flags & kClusterCapRingPrefillRs) != 0u,
              "FP32 ring_prefill_rs fallback must remain enabled");

        // Disabling ring_prefill_rs must also clear kClusterCapCdfp16Rs!
        caps[2].flags |= kClusterCapCdfp16Rs;
        caps[1].flags &= ~kClusterCapRingPrefillRs;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && mismatch,
              "ring_prefill_rs clear agreement failed");
        CHECK((agreed.flags & kClusterCapCdfp16Rs) == 0u,
              "kClusterCapCdfp16Rs must clear when ring_prefill_rs clears");
    }

    // 2. Fail-closed header validation on `ALLTOALL_VAR_BYTES_1HOP`
    {
        FourRankWireHarness h;
        CHECK(h.init(/*direct_mr=*/true, 64u * 1024u, /*rsbal=*/true, 4096u), "fail-closed harness init failed");

        auto* ctrl0 = h.allocs[0].control_host();
        const uint64_t seq = ctrl0->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot0 = ctrl0->slots[ring_slot_index(seq, ctrl0->initial_seq)];
        // Write bogus magic into peer 0 slice header -> proxy must fail closed with kRingStatusInvalidBounds!
        RingVarSliceHeader bad_hdr{0xBAD0BEEFu, 16u, 0u, 0u};
        std::memcpy(slot0.tx_buf, &bad_hdr, sizeof(bad_hdr));
        uint64_t sub_seq = 0ull;
        CHECK(ring_host_try_submit_slot(ctrl0, GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
                                        4096u, 1u, kRingFlagForceDualRail, &sub_seq),
              "submit bad header failed");
        CHECK(!ring_host_wait_slot(ctrl0, sub_seq, 2000u),
              "bad header must fail closed instead of succeeding");
        CHECK((ring_host_load_acquire_u32(&ctrl0->fault) & kRingStatusInvalidBounds) != 0u,
              "bad header must latch kRingStatusInvalidBounds fault");
    }

    // 3. Slot chunk capacity math check at production 12 MiB ring slot!
    {
        const size_t prod_chunk = max_chunk_elems_for_slot_cap(kRingSlotRxBytes);
        CHECK(prod_chunk >= 1310720u, "12 MiB ring slot must fit >= 1,310,720 elems worst-case");
        CHECK((prod_chunk % kBlockSize) == 0u, "chunk cap must be multiple of 32");
        CHECK(r1_wire_bytes(prod_chunk) <= kRingSlotRxBytes, "Round-1 must fit in 12 MiB slot");
        CHECK(bitmap_bytes(prod_chunk) <= kRingSlotRxBytes, "Bitmap must fit in 12 MiB slot");
        CHECK(r2_max_patch_wire_bytes(prod_chunk) <= kRingSlotRxBytes,
              "Worst-case 100%-escape Round-2 patch must fit in 12 MiB slot");
        std::printf("[PASS] ClusterCollectiveCaps + fail-closed header check + 12 MiB slot chunk_cap=%zu (worst-case R2=%.2f MiB <= 12.00 MiB)\n",
                    prod_chunk, static_cast<double>(r2_max_patch_wire_bytes(prod_chunk)) / (1024.0 * 1024.0));
    }
}

}  // namespace

int main() {
    test_transport_mode(/*direct_mr=*/true,  /*rsbal=*/true);
    test_transport_mode(/*direct_mr=*/true,  /*rsbal=*/false);
    test_transport_mode(/*direct_mr=*/false, /*rsbal=*/true);
    test_transport_mode(/*direct_mr=*/false, /*rsbal=*/false);
    test_cluster_caps_and_fail_closed();
    std::printf("\nALL PASS 15M CDFP-16 ROCE WIRE 4-RANK LOOPBACK TESTS PASSED (0 BIT DIFFS)!\n");
    return 0;
}

#pragma once
// ============================================================================
// include/ds41_prefill_discard_stride.cuh — Pass 15O-MiaGems
//   Strictly 0-ULP Prefill Roofline Gems for 4x NVIDIA DGX Spark GB10 (sm_121a):
//
//   (a) Explicit `discard.global.L2 [ptr], 128;` (`DS41_PF_DISCARD_L2=1`):
//       Invalidates dirty dead L2 cache lines (`d_moe_out_band_`, `d_sub_out_f32_`,
//       `d_moe_act_fp8_`) immediately after consumption, avoiding ~1 GB / 4K chunk
//       of useless L2 writeback traffic to GB10's 240 GB/s LPDDR5X!
//       100% bounds-safe: strictly rounds start UP and end DOWN to interior
//       128-byte cache-line boundaries so live adjacent bytes are NEVER touched.
//
//   (b) Zipf Front/Back `tile_pos` Interleaver (`DS41_PF_ZIPF_TILE_ORDER=1`):
//       Sorts active MoE experts by descending row count (canonical ascending
//       expert-ID tie-break) and folds tile execution order `0, N-1, 1, N-2, ...`
//       so L2-hot compute-bound head experts execute concurrently with 1-tile
//       BW-bound tail experts. Strictly 0-ULP because W2 combines in ascending
//       slot order `0..5` via `d_moe_ticket_`!
//
//   (c) Strided Causal Encoder Indexer (`row = 4 * i + rank`, `DS41_PF_IDX_STRIDE=1`):
//       Eliminates the 7.0x causal scan skew between Rank 0 and Rank 3 on L < 20
//       encoder prefill indexers (slowest/mean drops from 1.75x -> 1.00x!), with
//       coalesced `uint4` gather & post-AllGather unpermute kernels. Strictly 0-ULP!
//
// Host-safe (compiles cleanly under clang++ -std=c++17 on macOS); CUDA device
// primitives and kernels live under `#ifdef __CUDACC__`.
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DS41_P15O_HD __host__ __device__ __forceinline__
#else
#define DS41_P15O_HD inline
#endif

namespace ds41 {
namespace prefill_p15o {

static constexpr size_t  kL2CacheLineBytes = 128u;
static constexpr int32_t kDefaultWorldSize = ds41::kWorldSize; // 4
static constexpr int32_t kMaxRoutedExperts = ds41::kNumRoutedExperts; // 384

// ============================================================================
// 0. Environment Gates (All Default ON, Zero-Overhead Disable Switches)
// ============================================================================

inline bool env_pf_discard_l2_enabled() noexcept {
    const char* v = std::getenv("DS41_PF_DISCARD_L2");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_pf_zipf_tile_order_enabled() noexcept {
    const char* v = std::getenv("DS41_PF_ZIPF_TILE_ORDER");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_pf_idx_stride_enabled() noexcept {
    const char* v = std::getenv("DS41_PF_IDX_STRIDE");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// ============================================================================
// 1. Pillar (a): Explicit `discard.global.L2 [ptr], 128;` (0-ULP L2 Eviction)
// ============================================================================

struct DiscardL2Range {
    uintptr_t aligned_addr    = 0;
    size_t    num_lines       = 0;
    size_t    discarded_bytes = 0;
};

// Computes the STRICT INTERIOR 128-byte aligned range within [addr, addr + bytes).
// Guarantees ZERO bytes outside [addr, addr + bytes) are ever invalidated!
DS41_P15O_HD DiscardL2Range compute_discard_l2_aligned_range(
    uintptr_t addr,
    size_t bytes
) noexcept {
    DiscardL2Range r{};
    if (addr == 0 || bytes < kL2CacheLineBytes) return r;
    const uintptr_t end = addr + bytes;
    if (end < addr) return r; // overflow guard
    const uintptr_t a_begin = (addr + (kL2CacheLineBytes - 1u)) & ~(kL2CacheLineBytes - 1u);
    const uintptr_t a_end   = end & ~(kL2CacheLineBytes - 1u);
    if (a_end <= a_begin) return r;
    r.aligned_addr    = a_begin;
    r.discarded_bytes = static_cast<size_t>(a_end - a_begin);
    r.num_lines       = r.discarded_bytes >> 7; // / 128
    return r;
}

#ifdef __CUDACC__

// Single 128-byte cache-line L2 discard primitive (guarded __CUDA_ARCH__ >= 900).
// Caller MUST ensure `ptr` is 128-byte aligned and all prior reads of this line
// have completed (e.g., after `__syncthreads()` or on a subsequent kernel in stream order).
__device__ __forceinline__ void p15o_discard_l2_128b(void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

// In-kernel block-cooperative helper: discards interior 128-byte L2 lines of a
// dead scratch slice [base_ptr, base_ptr + bytes) immediately after consumers sync.
__device__ __forceinline__ void p15o_discard_l2_block_range(
    void* base_ptr,
    size_t bytes,
    int tid,
    int nthreads
) noexcept {
    const DiscardL2Range r = compute_discard_l2_aligned_range(
        reinterpret_cast<uintptr_t>(base_ptr), bytes);
    uint8_t* p = reinterpret_cast<uint8_t*>(r.aligned_addr);
    for (size_t line = static_cast<size_t>(tid); line < r.num_lines; line += static_cast<size_t>(nthreads)) {
        p15o_discard_l2_128b(p + (line << 7));
    }
}

__global__ void p15o_discard_l2_range_kernel(
    uintptr_t aligned_addr,
    size_t num_lines
) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned_addr);
    for (size_t line = tid; line < num_lines; line += stride) {
        p15o_discard_l2_128b(base + (line << 7));
    }
}

// Standalone stream-ordered L2 discard launcher for dead prefill buffers:
//   - `d_moe_out_band_` (after W2 band reduce-scatter / combine)
//   - `d_sub_out_f32_`  (after mHC residual add / FP32 reduce-scatter)
//   - `d_moe_act_fp8_`  (after last W2 band consumes routed activations)
inline void launch_p15o_discard_l2_range(
    void* ptr,
    size_t bytes,
    cudaStream_t stream
) noexcept {
    if (!ptr || bytes < kL2CacheLineBytes) return;
    const DiscardL2Range r = compute_discard_l2_aligned_range(
        reinterpret_cast<uintptr_t>(ptr), bytes);
    if (r.num_lines == 0) return;
    constexpr int kThreads = 256;
    // Cap grid to 80 blocks (4 waves on 20-SM GB10) so tiny dispatch completes in ~2-4 us!
    const size_t blocks_needed = (r.num_lines + kThreads - 1u) / kThreads;
    const unsigned int grid = static_cast<unsigned int>(
        (blocks_needed < 80u) ? blocks_needed : 80u);
    p15o_discard_l2_range_kernel<<<grid, kThreads, 0, stream>>>(r.aligned_addr, r.num_lines);
}

// Convenience helper to invalidate the three major dead prefill MoE buffers
// (pass nullptr/0 for any buffer that is still live!).
inline void launch_p15o_discard_dead_moe_buffers(
    void* d_moe_out_band, size_t moe_out_band_bytes,
    void* d_sub_out_f32,  size_t sub_out_f32_bytes,
    void* d_moe_act_fp8,  size_t moe_act_fp8_bytes,
    cudaStream_t stream
) noexcept {
    if (d_moe_out_band && moe_out_band_bytes >= kL2CacheLineBytes) {
        launch_p15o_discard_l2_range(d_moe_out_band, moe_out_band_bytes, stream);
    }
    if (d_sub_out_f32 && sub_out_f32_bytes >= kL2CacheLineBytes) {
        launch_p15o_discard_l2_range(d_sub_out_f32, sub_out_f32_bytes, stream);
    }
    if (d_moe_act_fp8 && moe_act_fp8_bytes >= kL2CacheLineBytes) {
        launch_p15o_discard_l2_range(d_moe_act_fp8, moe_act_fp8_bytes, stream);
    }
}

#endif // __CUDACC__

// ============================================================================
// 2. Pillar (b): Zipf Front/Back `tile_pos` Interleaver (0-ULP MoE Scheduling)
//
// Given active experts `0..n_act-1` with row counts `cnt[ei] = expert_offs[ei+1] - expert_offs[ei]`:
//   1. Sort active experts by descending row count `cnt[ei]` (tie-break: ascending `ei`).
//   2. Enumerate tiles `src_idx = 0..N-1` in descending-count order (hottest multi-tile
//      experts at the front, coldest 1-tile tail experts at the back).
//   3. Apply the exact front/back bijection:
//        out_pos = 0 -> src = 0      (hottest head tile 0)
//        out_pos = 1 -> src = N - 1  (coldest tail tile)
//        out_pos = 2 -> src = 1      (hottest head tile 1)
//        out_pos = 3 -> src = N - 2  (2nd coldest tail tile)
//        ...
//      Closed-form bijection `src_idx -> dst_idx`:
//        dst_idx = (src_idx < (N + 1) / 2) ? (2 * src_idx) : (2 * (N - 1 - src_idx) + 1)
//      Inverse `dst_idx -> src_idx`:
//        src_idx = ((dst_idx & 1) == 0) ? (dst_idx >> 1) : (N - 1 - (dst_idx >> 1))
//
// Strictly 0-ULP: W2 accumulates routed slots in canonical ascending slot order
// `0..5` via `d_moe_ticket_`, completely invariant to tile execution order!
// ============================================================================

DS41_P15O_HD int32_t p15o_front_back_src_for_dst(int32_t dst_idx, int32_t N) noexcept {
    if (dst_idx < 0 || dst_idx >= N) return -1;
    return ((dst_idx & 1) == 0) ? (dst_idx >> 1) : (N - 1 - (dst_idx >> 1));
}

DS41_P15O_HD int32_t p15o_front_back_dst_for_src(int32_t src_idx, int32_t N) noexcept {
    if (src_idx < 0 || src_idx >= N) return -1;
    const int32_t half = (N + 1) >> 1;
    return (src_idx < half) ? (src_idx << 1) : (((N - 1 - src_idx) << 1) + 1);
}

// Host+Device Zipf Front/Back tile schedule builder.
// Produces exact `out_tile_ei[0..nt_tot-1]` and `out_tile_moff[0..nt_tot-1]`
// compatible with `rt_prefill_moe_w2_p13e_kernel` and `rt_prefill_moe_w2_c4_opt_kernel`.
// Returns total number of emitted tiles `nt_tot` (<= max_tiles).
inline int32_t p15o_zipf_interleave_tile_order(
    const int32_t* expert_offs, // [n_act + 1]
    int32_t n_act,
    int32_t m_tile_sz,
    int32_t* out_tile_ei,       // [max_tiles]
    int32_t* out_tile_moff,     // [max_tiles]
    int32_t max_tiles = 4096
) noexcept {
    if (!expert_offs || !out_tile_ei || !out_tile_moff || n_act <= 0 || m_tile_sz <= 0 || max_tiles <= 0) {
        return 0;
    }

    struct ExpCount {
        int32_t ei;
        int32_t cnt;
        int32_t ntiles;
    };
    std::vector<ExpCount> exps(static_cast<size_t>(n_act));
    int32_t total_tiles = 0;
    for (int32_t ei = 0; ei < n_act; ++ei) {
        const int32_t cnt = std::max<int32_t>(0, expert_offs[ei + 1] - expert_offs[ei]);
        const int32_t nt  = (cnt > 0) ? ((cnt + m_tile_sz - 1) / m_tile_sz) : 0;
        exps[static_cast<size_t>(ei)] = {ei, cnt, nt};
        total_tiles += nt;
    }
    if (total_tiles <= 0) return 0;
    if (total_tiles > max_tiles) total_tiles = max_tiles;

    // Sort active experts by descending row count (canonical ascending ei tie-break).
    std::sort(exps.begin(), exps.end(), [](const ExpCount& a, const ExpCount& b) {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        return a.ei < b.ei;
    });

    int32_t src_idx = 0;
    for (int32_t s = 0; s < n_act && src_idx < total_tiles; ++s) {
        const int32_t ei = exps[static_cast<size_t>(s)].ei;
        const int32_t nt = exps[static_cast<size_t>(s)].ntiles;
        for (int32_t t = 0; t < nt && src_idx < total_tiles; ++t) {
            const int32_t dst_idx = p15o_front_back_dst_for_src(src_idx, total_tiles);
            out_tile_ei[dst_idx]   = ei;
            out_tile_moff[dst_idx] = t * m_tile_sz;
            ++src_idx;
        }
    }
    return total_tiles;
}

#ifdef __CUDACC__

// 1-CTA (`<<<1, 384>>>`, ~4.5 KiB SMEM, ~2-3 us on GB10) GPU Zipf Front/Back
// tile-order builder. Drop right after `rt_moe_pack_csr_scan_kernel` (or replace
// its sequential tile loop!) to reorder `(d_moe_tile_ei_, d_moe_tile_moff_)` in
// place with ZERO extra global memory and ZERO host synchronization!
__global__ void p15o_zipf_interleave_tile_order_kernel(
    const int32_t* __restrict__ expert_offs,   // [385]
    const int32_t* __restrict__ d_num_active,  // [1]
    int32_t m_tile_sz,
    int32_t max_tiles,
    int32_t* __restrict__ out_tile_ei,         // [max_tiles]
    int32_t* __restrict__ out_tile_moff,       // [max_tiles]
    int32_t* __restrict__ out_num_tiles        // [1]
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..383
    __shared__ int32_t sm_n_act;
    __shared__ int32_t sm_cnt[kMaxRoutedExperts];
    __shared__ int32_t sm_order[kMaxRoutedExperts];
    __shared__ int32_t sm_tile_off[kMaxRoutedExperts + 1];

    if (tid == 0) {
        int32_t na = d_num_active ? d_num_active[0] : 0;
        if (na < 0) na = 0;
        if (na > kMaxRoutedExperts) na = kMaxRoutedExperts;
        sm_n_act = na;
    }
    __syncthreads();

    const int32_t n_act = sm_n_act;
    if (tid < kMaxRoutedExperts) {
        int32_t c = 0;
        if (tid < n_act && m_tile_sz > 0) {
            c = expert_offs[tid + 1] - expert_offs[tid];
            if (c < 0) c = 0;
        }
        sm_cnt[tid] = c;
        sm_order[tid] = tid;
    }
    __syncthreads();

    // Parallel rank-sort of active experts by (cnt desc, ei asc):
    // O(n_act) per thread across 384 threads -> 384 SMEM reads = ~0.6 us on GB10!
    // Exact canonical bijection because (cnt, -ei) is strictly unique for every ei!
    if (tid < n_act) {
        const int32_t my_cnt = sm_cnt[tid];
        int32_t rank = 0;
        for (int32_t j = 0; j < n_act; ++j) {
            const int32_t cj = sm_cnt[j];
            if (cj > my_cnt || (cj == my_cnt && j < tid)) {
                ++rank;
            }
        }
        sm_order[rank] = tid;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        sm_tile_off[0] = 0;
        for (int32_t s = 0; s < n_act; ++s) {
            const int32_t ei = sm_order[s];
            const int32_t c  = sm_cnt[ei];
            const int32_t nt = (c > 0 && m_tile_sz > 0) ? ((c + m_tile_sz - 1) / m_tile_sz) : 0;
            acc += nt;
            sm_tile_off[s + 1] = acc;
        }
        const int32_t total = (acc > max_tiles) ? max_tiles : acc;
        if (out_num_tiles) out_num_tiles[0] = total;
    }
    __syncthreads();

    const int32_t total_raw = sm_tile_off[n_act];
    const int32_t total     = (total_raw > max_tiles) ? max_tiles : total_raw;
    if (tid < n_act && total > 0) {
        const int32_t ei = sm_order[tid];
        const int32_t s0 = sm_tile_off[tid];
        const int32_t s1 = sm_tile_off[tid + 1];
        for (int32_t src = s0; src < s1 && src < total; ++src) {
            const int32_t dst = p15o_front_back_dst_for_src(src, total);
            out_tile_ei[dst]   = ei;
            out_tile_moff[dst] = (src - s0) * m_tile_sz;
        }
    }
}

inline void launch_p15o_zipf_interleave_tile_order(
    const int32_t* d_expert_offs,
    const int32_t* d_num_active,
    int32_t m_tile_sz,
    int32_t* d_moe_tile_ei,
    int32_t* d_moe_tile_moff,
    int32_t* d_moe_num_tiles,
    cudaStream_t stream,
    int32_t max_tiles = 4096
) noexcept {
    if (!d_expert_offs || !d_num_active || !d_moe_tile_ei || !d_moe_tile_moff || m_tile_sz <= 0) {
        return;
    }
    p15o_zipf_interleave_tile_order_kernel<<<1, kMaxRoutedExperts, 0, stream>>>(
        d_expert_offs, d_num_active, m_tile_sz, max_tiles,
        d_moe_tile_ei, d_moe_tile_moff, d_moe_num_tiles);
}

#endif // __CUDACC__

// ============================================================================
// 3. Pillar (c): Strided Causal Encoder Indexer (`row = 4 * i + rank`)
//
// In contiguous 4-rank sharding of causal encoder layers (L < 20, ratio = 2):
//   - Rank 0 owns rows [0 .. M/4 - 1], Rank 3 owns rows [3M/4 .. M - 1].
//   - In chunk 0 (base_pos = 0), Rank 3 scans ~7.0x more causal keys than Rank 0
//     (1.75x the cluster mean), stalling Ranks 0..2 at the indexer AllGather!
//
// With strided assignment (`DS41_PF_IDX_STRIDE=1`):
//   - Rank `r` owns `global_row = W * i + r` for `i = 0 .. M_local(r) - 1`.
//   - Every rank scans ~1.00x the mean causal keys (7.0x -> 1.001x ratio!).
//   - After the exact same AllGather of stride `M_stride = (M + W - 1) / W`,
//     `unperm` maps `packed[owner_rank * M_stride + local_idx]` -> `out[global_row]`.
//   - Strictly 0-ULP bit-identical!
// ============================================================================

DS41_P15O_HD int32_t p15o_strided_stride(
    int32_t M,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    if (M <= 0 || world_size <= 0) return 0;
    return (M + world_size - 1) / world_size;
}

DS41_P15O_HD int32_t p15o_strided_local_count(
    int32_t M,
    int32_t rank,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    if (M <= 0 || world_size <= 0 || rank < 0 || rank >= world_size || rank >= M) return 0;
    return ((M - 1 - rank) / world_size) + 1;
}

DS41_P15O_HD int32_t p15o_strided_global_row(
    int32_t local_i,
    int32_t rank,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    return local_i * world_size + rank;
}

DS41_P15O_HD int32_t p15o_strided_owner_rank(
    int32_t global_row,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    return global_row % world_size;
}

DS41_P15O_HD int32_t p15o_strided_local_idx(
    int32_t global_row,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    return global_row / world_size;
}

DS41_P15O_HD int32_t p15o_strided_packed_idx(
    int32_t global_row,
    int32_t m_stride,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    return p15o_strided_owner_rank(global_row, world_size) * m_stride +
           p15o_strided_local_idx(global_row, world_size);
}

// Analytical causal work balance diagnostic (for host verification & profiling).
struct CausalBalanceStats {
    uint64_t contig_work[4]{};
    uint64_t strided_work[4]{};
    double   contig_max_over_min  = 1.0;
    double   contig_max_over_mean = 1.0;
    double   strided_max_over_min = 1.0;
    double   strided_max_over_mean = 1.0;
    double   theoretical_speedup  = 1.0; // contig_max / strided_max
};

inline CausalBalanceStats p15o_compute_causal_balance_stats(
    int32_t M,
    int32_t base_pos,
    int32_t ratio = 2,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    CausalBalanceStats st{};
    if (M <= 0 || world_size <= 0 || world_size > 4) return st;
    const int32_t r_div = (ratio > 0) ? ratio : 1;

    // Contiguous balanced sharding: [r * base + min(r, rem) ..)
    const int32_t base_c = M / world_size;
    const int32_t rem_c  = M % world_size;
    for (int32_t r = 0; r < world_size; ++r) {
        const int32_t off = r * base_c + std::min(r, rem_c);
        const int32_t len = base_c + ((r < rem_c) ? 1 : 0);
        uint64_t w = 0;
        for (int32_t i = 0; i < len; ++i) {
            const int32_t pos = base_pos + off + i;
            const int32_t keys = (pos + 1 + r_div - 1) / r_div;
            w += static_cast<uint64_t>((keys > 0) ? keys : 1);
        }
        st.contig_work[r] = w;
    }

    // Strided sharding: row = W * i + r
    for (int32_t r = 0; r < world_size; ++r) {
        const int32_t len = p15o_strided_local_count(M, r, world_size);
        uint64_t w = 0;
        for (int32_t i = 0; i < len; ++i) {
            const int32_t row = p15o_strided_global_row(i, r, world_size);
            const int32_t pos = base_pos + row;
            const int32_t keys = (pos + 1 + r_div - 1) / r_div;
            w += static_cast<uint64_t>((keys > 0) ? keys : 1);
        }
        st.strided_work[r] = w;
    }

    uint64_t c_min = st.contig_work[0], c_max = st.contig_work[0], c_sum = 0;
    uint64_t s_min = st.strided_work[0], s_max = st.strided_work[0], s_sum = 0;
    for (int32_t r = 0; r < world_size; ++r) {
        if (st.contig_work[r] < c_min) c_min = st.contig_work[r];
        if (st.contig_work[r] > c_max) c_max = st.contig_work[r];
        c_sum += st.contig_work[r];
        if (st.strided_work[r] < s_min) s_min = st.strided_work[r];
        if (st.strided_work[r] > s_max) s_max = st.strided_work[r];
        s_sum += st.strided_work[r];
    }
    const double c_mean = static_cast<double>(c_sum) / static_cast<double>(world_size);
    const double s_mean = static_cast<double>(s_sum) / static_cast<double>(world_size);
    st.contig_max_over_min   = (c_min > 0) ? (static_cast<double>(c_max) / static_cast<double>(c_min)) : 1.0;
    st.contig_max_over_mean  = (c_mean > 0.0) ? (static_cast<double>(c_max) / c_mean) : 1.0;
    st.strided_max_over_min  = (s_min > 0) ? (static_cast<double>(s_max) / static_cast<double>(s_min)) : 1.0;
    st.strided_max_over_mean = (s_mean > 0.0) ? (static_cast<double>(s_max) / s_mean) : 1.0;
    st.theoretical_speedup   = (s_max > 0) ? (static_cast<double>(c_max) / static_cast<double>(s_max)) : 1.0;
    return st;
}

// Host CPU reference: gather rank's strided rows `row = W * i + rank` into contiguous local buffer.
inline void p15o_strided_gather_rows_cpu(
    const void* src_global, // [M, row_bytes]
    void* dst_local,        // [M_local, row_bytes]
    int32_t M,
    size_t row_bytes,
    int32_t rank,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    if (!src_global || !dst_local || M <= 0 || row_bytes == 0) return;
    const auto* src = static_cast<const uint8_t*>(src_global);
    auto*       dst = static_cast<uint8_t*>(dst_local);
    const int32_t m_local = p15o_strided_local_count(M, rank, world_size);
    for (int32_t i = 0; i < m_local; ++i) {
        const int32_t g_row = p15o_strided_global_row(i, rank, world_size);
        std::memcpy(dst + static_cast<size_t>(i) * row_bytes,
                    src + static_cast<size_t>(g_row) * row_bytes,
                    row_bytes);
    }
}

// Host CPU reference: unpermute post-AllGather packed buffer [W, m_stride, row_bytes]
// back into canonical row order [M, row_bytes] (0-ULP exact inverse!).
inline void p15o_strided_unperm_rows_cpu(
    const void* src_gathered, // [W * m_stride, row_bytes]
    void* dst_global,         // [M, row_bytes]
    int32_t M,
    int32_t m_stride,
    size_t row_bytes,
    int32_t world_size = kDefaultWorldSize
) noexcept {
    if (!src_gathered || !dst_global || M <= 0 || m_stride <= 0 || row_bytes == 0) return;
    const auto* src = static_cast<const uint8_t*>(src_gathered);
    auto*       dst = static_cast<uint8_t*>(dst_global);
    for (int32_t g_row = 0; g_row < M; ++g_row) {
        const int32_t packed = p15o_strided_packed_idx(g_row, m_stride, world_size);
        std::memcpy(dst + static_cast<size_t>(g_row) * row_bytes,
                    src + static_cast<size_t>(packed) * row_bytes,
                    row_bytes);
    }
}

#ifdef __CUDACC__

// Coalesced 16-byte (`uint4`) strided row gather kernel (`row = W * i + rank`):
// 1 CTA per local row (or strided grid), 128 threads/CTA -> full memory bandwidth!
__global__ void p15o_idx_strided_gather_u4_kernel(
    const uint8_t* __restrict__ src_global,
    uint8_t* __restrict__ dst_local,
    int32_t m_local,
    size_t row_bytes,
    int32_t rank,
    int32_t world_size
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= m_local) return;
    const int32_t g_row = i * world_size + rank;
    const uint8_t* src = src_global + static_cast<size_t>(g_row) * row_bytes;
    uint8_t*       dst = dst_local  + static_cast<size_t>(i) * row_bytes;

    const bool aligned16 = ((row_bytes & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (aligned16) {
        const size_t n_u4 = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (size_t k = threadIdx.x; k < n_u4; k += blockDim.x) {
            d4[k] = s4[k];
        }
    } else {
        for (size_t k = threadIdx.x; k < row_bytes; k += blockDim.x) {
            dst[k] = src[k];
        }
    }
}

// Single-launch metadata gather for `positions` + `slot_ids` (`row = W * i + rank`).
__global__ void p15o_idx_strided_gather_meta_kernel(
    const int32_t* __restrict__ src_pos,
    const int32_t* __restrict__ src_slot,
    int32_t* __restrict__ dst_pos,
    int32_t* __restrict__ dst_slot,
    int32_t m_local,
    int32_t rank,
    int32_t world_size
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= m_local) return;
    const int32_t g_row = i * world_size + rank;
    if (src_pos && dst_pos)   dst_pos[i]  = src_pos[g_row];
    if (src_slot && dst_slot) dst_slot[i] = src_slot[g_row];
}

// Coalesced 16-byte (`uint4`) post-AllGather strided unpermute kernel:
// Restores `d_comp_topk_` [M, 512 int32 = 2048 B] and `d_cand_blocks_` [M, 256 int32 = 1024 B]
// back to canonical row order `0..M-1` in ~8 us on GB10 (0-ULP exact!).
__global__ void p15o_idx_strided_unperm_u4_kernel(
    const uint8_t* __restrict__ src_gathered,
    uint8_t* __restrict__ dst_global,
    int32_t M,
    int32_t m_stride,
    size_t row_bytes,
    int32_t world_size
) {
    const int32_t g_row = static_cast<int32_t>(blockIdx.x);
    if (g_row >= M) return;
    const int32_t owner  = g_row % world_size;
    const int32_t loc_i  = g_row / world_size;
    const int32_t packed = owner * m_stride + loc_i;

    const uint8_t* src = src_gathered + static_cast<size_t>(packed) * row_bytes;
    uint8_t*       dst = dst_global   + static_cast<size_t>(g_row) * row_bytes;

    const bool aligned16 = ((row_bytes & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (aligned16) {
        const size_t n_u4 = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (size_t k = threadIdx.x; k < n_u4; k += blockDim.x) {
            d4[k] = s4[k];
        }
    } else {
        for (size_t k = threadIdx.x; k < row_bytes; k += blockDim.x) {
            dst[k] = src[k];
        }
    }
}

// Scalar per-row int32 unpermute kernel (for `d_comp_topk_n_` and `d_cand_count_`).
__global__ void p15o_idx_strided_unperm_i32_kernel(
    const int32_t* __restrict__ src_topk_n,
    const int32_t* __restrict__ src_cand_cnt,
    int32_t* __restrict__ dst_topk_n,
    int32_t* __restrict__ dst_cand_cnt,
    int32_t M,
    int32_t m_stride,
    int32_t world_size
) {
    const int32_t g_row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g_row >= M) return;
    const int32_t packed = (g_row % world_size) * m_stride + (g_row / world_size);
    if (src_topk_n && dst_topk_n)     dst_topk_n[g_row]   = src_topk_n[packed];
    if (src_cand_cnt && dst_cand_cnt) dst_cand_cnt[g_row] = src_cand_cnt[packed];
}

inline void launch_p15o_idx_strided_gather_bytes(
    const void* src_global,
    void* dst_local,
    int32_t M,
    size_t row_bytes,
    int32_t rank,
    int32_t world_size,
    cudaStream_t stream
) noexcept {
    const int32_t m_local = p15o_strided_local_count(M, rank, world_size);
    if (!src_global || !dst_local || m_local <= 0 || row_bytes == 0) return;
    p15o_idx_strided_gather_u4_kernel<<<static_cast<unsigned int>(m_local), 128, 0, stream>>>(
        static_cast<const uint8_t*>(src_global),
        static_cast<uint8_t*>(dst_local),
        m_local, row_bytes, rank, world_size);
}

inline void launch_p15o_idx_strided_gather_meta(
    const int32_t* src_pos,
    const int32_t* src_slot,
    int32_t* dst_pos,
    int32_t* dst_slot,
    int32_t M,
    int32_t rank,
    int32_t world_size,
    cudaStream_t stream
) noexcept {
    const int32_t m_local = p15o_strided_local_count(M, rank, world_size);
    if (m_local <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((m_local + 255) / 256);
    p15o_idx_strided_gather_meta_kernel<<<blocks, 256, 0, stream>>>(
        src_pos, src_slot, dst_pos, dst_slot, m_local, rank, world_size);
}

inline void launch_p15o_idx_strided_unperm_bytes(
    const void* src_gathered,
    void* dst_global,
    int32_t M,
    int32_t m_stride,
    size_t row_bytes,
    int32_t world_size,
    cudaStream_t stream
) noexcept {
    if (!src_gathered || !dst_global || M <= 0 || m_stride <= 0 || row_bytes == 0) return;
    p15o_idx_strided_unperm_u4_kernel<<<static_cast<unsigned int>(M), 128, 0, stream>>>(
        static_cast<const uint8_t*>(src_gathered),
        static_cast<uint8_t*>(dst_global),
        M, m_stride, row_bytes, world_size);
}

inline void launch_p15o_idx_strided_unperm_i32(
    const int32_t* src_topk_n,
    const int32_t* src_cand_cnt,
    int32_t* dst_topk_n,
    int32_t* dst_cand_cnt,
    int32_t M,
    int32_t m_stride,
    int32_t world_size,
    cudaStream_t stream
) noexcept {
    if (M <= 0 || m_stride <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((M + 255) / 256);
    p15o_idx_strided_unperm_i32_kernel<<<blocks, 256, 0, stream>>>(
        src_topk_n, src_cand_cnt, dst_topk_n, dst_cand_cnt, M, m_stride, world_size);
}

#endif // __CUDACC__

} // namespace prefill_p15o
} // namespace ds41

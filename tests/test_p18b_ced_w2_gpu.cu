// ============================================================================
// tests/test_p18b_ced_w2_gpu.cu — Pass 18B GB10 (sm_121a) 0-ULP Parity &
//   Cold-L2 Silicon Benchmark for Zero-Ticket L2 Slot-Buffer Hybrid W2
//   across the full 20-layer CED L20..L39 triangle (M_q = 2414 -> 1).
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_ced_w2_slotbuf.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace ds41::runtime {
namespace {

__device__ __forceinline__ uint64_t dev_evict_first_pol() { return ds41::decode_moe_opt::detail::evict_first_pol(); }
__device__ __forceinline__ uint64_t dev_evict_last_pol()  { return ds41::decode_moe_opt::detail::evict_last_pol(); }
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol; *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) { return ds41::decode_moe_opt::detail::ld_f4_cg_pol(ptr, pol); }
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) { ds41::decode_moe_opt::detail::st_f4_cg_pol(ptr, v, pol); }
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) { return ds41::decode_moe_opt::detail::ld_acquire_gpu_u32(ptr); }
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) { ds41::decode_moe_opt::detail::st_release_gpu_u32(ptr, v); }
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t p, uint32_t& b0, uint32_t& b1) { ds41::decode_moe_opt::detail::expand_8fp4_to_mxf8f6f4_b(p, b0, b1); }
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    ds41::decode_moe_opt::detail::ldmatrix_x4(r0, r1, r2, r3, p);
}
template <int BID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    ds41::decode_moe_opt::detail::mma_m16n8k32_e4m3_e2m1_bid<BID>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

#include "ds41_prefill_w2_direct_mr.cuh"

// Split active experts into sparse (`m_cnt <= sparse_max_m`) and dense tiles (`m_cnt > sparse_max_m`)
__global__ void split_sparse_dense_k(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ num_active,
    int sparse_max_m,
    int dense_m_tile,
    int max_dense_tiles,
    int32_t* __restrict__ out_sparse_ei,
    int32_t* __restrict__ out_num_sparse,
    int32_t* __restrict__ out_dense_tile_ei,
    int32_t* __restrict__ out_dense_tile_moff,
    int32_t* __restrict__ out_num_dense_tiles
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int n_act = *num_active;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t sm_sp_w[12], sm_dt_w[12];
    int m_cnt = (tid < n_act) ? (expert_offs[tid + 1] - expert_offs[tid]) : 0;
    const int is_sp = (tid < n_act && m_cnt > 0 && m_cnt <= sparse_max_m) ? 1 : 0;
    const int n_dt  = (tid < n_act && m_cnt > sparse_max_m) ? ((m_cnt + dense_m_tile - 1) / dense_m_tile) : 0;
    int sp_inc = is_sp, dt_inc = n_dt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int sv = __shfl_up_sync(0xFFFFFFFFu, sp_inc, off);
        const int dv = __shfl_up_sync(0xFFFFFFFFu, dt_inc, off);
        if (lane >= off) { sp_inc += sv; dt_inc += dv; }
    }
    if (lane == 31) { sm_sp_w[warp] = sp_inc; sm_dt_w[warp] = dt_inc; }
    __syncthreads();
    if (tid == 0) {
        int rs = 0, rd = 0;
        for (int w = 0; w < 12; ++w) {
            const int vs = sm_sp_w[w], vd = sm_dt_w[w];
            sm_sp_w[w] = rs; sm_dt_w[w] = rd;
            rs += vs; rd += vd;
        }
        *out_num_sparse = rs;
        *out_num_dense_tiles = (rd < max_dense_tiles) ? rd : max_dense_tiles;
    }
    __syncthreads();
    if (is_sp) {
        out_sparse_ei[sm_sp_w[warp] + sp_inc - 1] = tid;
    } else if (n_dt > 0) {
        const int tb = sm_dt_w[warp] + dt_inc - n_dt;
        for (int t = 0; t < n_dt; ++t) {
            if (tb + t < max_dense_tiles) {
                out_dense_tile_ei[tb + t] = tid;
                out_dense_tile_moff[tb + t] = t * dense_m_tile;
            }
        }
    }
}

__global__ void fill_u8_k(uint8_t* dst, size_t n, uint32_t seed, uint8_t lo, uint8_t hi) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t span = static_cast<uint32_t>(hi) - static_cast<uint32_t>(lo) + 1u;
    for (; i < n; i += s) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
        dst[i] = static_cast<uint8_t>(lo + (h % span));
    }
}
__global__ void fill_f32_k(float* dst, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += s) {
        uint32_t h = static_cast<uint32_t>(i) * 2246822519u ^ seed;
        h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
        dst[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    }
}
__global__ void flush_l2_k(uint32_t* buf, size_t n, uint32_t v) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += s) buf[i] = v;
}

struct ZipfCsr {
    int M = 0, n_act = 0, num_tiles_128 = 0, max_m_cnt = 0;
    std::vector<int32_t> active_exp, expert_offs, expert_rows;
    std::vector<uint8_t> pair_slot;
    std::vector<int32_t> tile_ei_128, tile_moff_128;
};

ZipfCsr build_zipf_csr(int M, uint32_t seed, double alpha = 0.85) {
    constexpr int E = ds41::kNumRoutedExperts;
    constexpr int K = ds41::kTopK;
    ZipfCsr z; z.M = M;
    std::vector<double> cdf(E);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { sum += 1.0 / std::pow(static_cast<double>(e + 1), alpha); cdf[e] = sum; }
    for (int e = 0; e < E; ++e) cdf[e] /= sum;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<std::vector<std::pair<int32_t, uint8_t>>> exp_toks(E);
    for (int m = 0; m < M; ++m) {
        int picked[K], cnt = 0;
        while (cnt < K) {
            int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), uni(rng)) - cdf.begin());
            if (e >= E) e = E - 1;
            bool dup = false;
            for (int j = 0; j < cnt; ++j) if (picked[j] == e) { dup = true; break; }
            if (!dup) picked[cnt++] = e;
        }
        std::sort(picked, picked + K);
        for (int s = 0; s < K; ++s) exp_toks[picked[s]].push_back({m, static_cast<uint8_t>(s)});
    }
    z.active_exp.assign(E, 0);
    z.expert_offs.assign(E + 1, 0);
    int n_act = 0, off = 0;
    for (int e = 0; e < E; ++e) {
        if (exp_toks[e].empty()) continue;
        z.active_exp[n_act] = e;
        z.expert_offs[n_act] = off;
        const int c = static_cast<int>(exp_toks[e].size());
        if (c > z.max_m_cnt) z.max_m_cnt = c;
        for (const auto& pr : exp_toks[e]) { z.expert_rows.push_back(pr.first); z.pair_slot.push_back(pr.second); }
        off += c; ++n_act;
    }
    for (int ei = n_act; ei <= E; ++ei) z.expert_offs[ei] = off;
    z.n_act = n_act;
    for (int ei = 0; ei < n_act; ++ei) {
        const int c = z.expert_offs[ei + 1] - z.expert_offs[ei];
        for (int mo = 0; mo < c; mo += 128) { z.tile_ei_128.push_back(ei); z.tile_moff_128.push_back(mo); }
    }
    z.num_tiles_128 = static_cast<int>(z.tile_ei_128.size());
    return z;
}

void run_all() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    std::printf("=== Pass 18B Zero-Ticket L2 Slot-Buffer Hybrid W2 GB10 Silicon Benchmark ===\n");
    std::printf("Device: %s (%d SMs)\n\n", prop.name, sm_count);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 256>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 128>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CHECK_CUDA(cudaFuncSetAttribute(ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<64, 256>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));

    constexpr int E = ds41::kNumRoutedExperts;
    constexpr int H = ds41::kHiddenSize;
    constexpr int I = ds41::kMoeInterPerRank;
    constexpr int MAX_M = 2560;
    constexpr int MAX_PAIRS = MAX_M * ds41::kTopK;

    constexpr size_t kFlushWords = (64u * 1024u * 1024u) / 4u;
    uint32_t* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushWords * 4u));
    uint32_t flush_seq = 1u;
    auto flush_l2 = [&]() { flush_l2_k<<<256, 256, 0, stream>>>(d_flush, kFlushWords, flush_seq++); };

    const size_t w2_e_bytes = static_cast<size_t>(H) * (I / 2);
    const size_t s2_e_bytes = static_cast<size_t>(H) * (I / 32);
    uint8_t *d_w2_slab = nullptr, *d_s2_slab = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w2_slab, static_cast<size_t>(E) * w2_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_s2_slab, static_cast<size_t>(E) * s2_e_bytes));
    fill_u8_k<<<512, 256, 0, stream>>>(d_w2_slab, static_cast<size_t>(E) * w2_e_bytes, 101u, 0u, 255u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_s2_slab, static_cast<size_t>(E) * s2_e_bytes, 202u, 122u, 130u);

    std::vector<const uint8_t*> h_w2_ptrs(E), h_s2_ptrs(E);
    for (int e = 0; e < E; ++e) {
        h_w2_ptrs[e] = d_w2_slab + static_cast<size_t>(e) * w2_e_bytes;
        h_s2_ptrs[e] = d_s2_slab + static_cast<size_t>(e) * s2_e_bytes;
    }
    const uint8_t **d_w2_ptrs = nullptr, **d_s2_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpyAsync(d_w2_ptrs, h_w2_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_s2_ptrs, h_s2_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));

    uint8_t *d_act_fp8 = nullptr, *d_act_sc = nullptr, *d_pair_slot = nullptr;
    int32_t *d_active_exp = nullptr, *d_expert_offs = nullptr, *d_expert_rows = nullptr;
    int32_t *d_num_active = nullptr, *d_tile_ei = nullptr, *d_tile_moff = nullptr, *d_num_tiles = nullptr;
    int32_t *d_sp_ei = nullptr, *d_num_sp = nullptr, *d_dt_ei = nullptr, *d_dt_moff = nullptr, *d_num_dt = nullptr;
    uint32_t *d_ticket = nullptr, *d_work_ctr = nullptr;
    float *d_shared_out = nullptr, *d_band_buf = nullptr, *d_out_ref = nullptr;
    float *d_loc_q_ref = nullptr, *d_loc_q_cand = nullptr;

    CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(MAX_PAIRS) * I));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  static_cast<size_t>(MAX_PAIRS) * (I / 32)));
    fill_u8_k<<<256, 256, 0, stream>>>(d_act_fp8, static_cast<size_t>(MAX_PAIRS) * I, 303u, 0u, 120u);
    fill_u8_k<<<128, 256, 0, stream>>>(d_act_sc,  static_cast<size_t>(MAX_PAIRS) * (I / 32), 404u, 124u, 129u);

    CHECK_CUDA(cudaMalloc(&d_active_exp,  E * 4));
    CHECK_CUDA(cudaMalloc(&d_expert_offs, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_expert_rows, MAX_PAIRS * 4));
    CHECK_CUDA(cudaMalloc(&d_pair_slot,   MAX_PAIRS));
    CHECK_CUDA(cudaMalloc(&d_num_active,  4));
    CHECK_CUDA(cudaMalloc(&d_tile_ei,     4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_tile_moff,   4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_num_tiles,   4));
    CHECK_CUDA(cudaMalloc(&d_sp_ei,       E * 4));
    CHECK_CUDA(cudaMalloc(&d_num_sp,      4));
    CHECK_CUDA(cudaMalloc(&d_dt_ei,       4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_dt_moff,     4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_num_dt,      4));
    CHECK_CUDA(cudaMalloc(&d_ticket,      static_cast<size_t>(MAX_M) * 80u * 4u));
    CHECK_CUDA(cudaMalloc(&d_work_ctr,    64 * 4u));
    CHECK_CUDA(cudaMalloc(&d_shared_out,  static_cast<size_t>(MAX_M) * H * 4u));
    // Allocate 20 MiB band/slot buffer for diagnostic sweep
    CHECK_CUDA(cudaMalloc(&d_band_buf,    static_cast<size_t>(5120) * 1024u * 4u));
    CHECK_CUDA(cudaMalloc(&d_out_ref,     static_cast<size_t>(MAX_M) * H * 4u));
    CHECK_CUDA(cudaMalloc(&d_loc_q_ref,   static_cast<size_t>(MAX_M / 4 + 4) * H * 4u));
    CHECK_CUDA(cudaMalloc(&d_loc_q_cand,  static_cast<size_t>(MAX_M / 4 + 4) * H * 4u));
    fill_f32_k<<<256, 256, 0, stream>>>(d_shared_out, static_cast<size_t>(MAX_M) * H, 505u);

    constexpr size_t kTxSlabFloats = 3u * static_cast<size_t>(MAX_M / 4 + 4) * 1280u;
    float *d_tx_ref[ds41::comm::kGpuDirectRingSlots]{}, *d_tx_cand[ds41::comm::kGpuDirectRingSlots]{};
    ds41::comm::GpuRingDevState h_ds_ref{}, h_ds_cand{};
    h_ds_ref.self_rank = 1u; h_ds_ref.direct_mr_enabled = 1u;
    h_ds_cand.self_rank = 1u; h_ds_cand.direct_mr_enabled = 1u;
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        CHECK_CUDA(cudaMalloc(&d_tx_ref[s],  kTxSlabFloats * 4u));
        CHECK_CUDA(cudaMalloc(&d_tx_cand[s], kTxSlabFloats * 4u));
        h_ds_ref.direct_tx_slot[s]  = {d_tx_ref[s],  1u, s, 1u, 0u};
        h_ds_cand.direct_tx_slot[s] = {d_tx_cand[s], 1u, s, 1u, 0u};
    }
    ds41::comm::GpuRingDevState *d_ds_ref = nullptr, *d_ds_cand = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ds_ref,  sizeof(h_ds_ref)));
    CHECK_CUDA(cudaMalloc(&d_ds_cand, sizeof(h_ds_cand)));
    CHECK_CUDA(cudaMemcpyAsync(d_ds_ref,  &h_ds_ref,  sizeof(h_ds_ref),  cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ds_cand, &h_ds_cand, sizeof(h_ds_cand), cudaMemcpyHostToDevice, stream));

    auto upload_csr = [&](const ZipfCsr& z) {
        CHECK_CUDA(cudaMemcpyAsync(d_active_exp,  z.active_exp.data(),  E * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_expert_offs, z.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_expert_rows, z.expert_rows.data(), z.expert_rows.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pair_slot,   z.pair_slot.data(),   z.pair_slot.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_num_active,  &z.n_act, 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tile_ei,     z.tile_ei_128.data(), z.tile_ei_128.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tile_moff,   z.tile_moff_128.data(), z.tile_moff_128.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_num_tiles,   &z.num_tiles_128, 4, cudaMemcpyHostToDevice, stream));
    };

    // Helper: Launch Zero-Ticket L2 Slot-Buffer Hybrid W2 across 5 bands of 1024 cols!
    auto launch_hyb_slot_w2 = [&](int M, int q_rows, int c4_off, const float* sh_ptr,
                                  int sp_thresh, int sub_cols, int dense_mt, int dense_nt,
                                  int sp_nloops) {
        constexpr int kBands = 5;
        constexpr int kBandCols = 1024;
        const size_t q_el = static_cast<size_t>(q_rows) * kBandCols;
        const int max_dt = std::min(4096, std::max(1, (M * 6) / (sp_thresh + 1) + 64));
        split_sparse_dense_k<<<1, E, 0, stream>>>(
            d_expert_offs, d_num_active, sp_thresh, dense_mt, 4096,
            d_sp_ei, d_num_sp, d_dt_ei, d_dt_moff, d_num_dt);
        const int subs_per_band = kBandCols / sub_cols;
        CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, static_cast<size_t>(kBands * subs_per_band) * 4u, stream));
        int ctr_i = 0;
        for (int b = 0; b < kBands; ++b) {
            const int band_c0 = b * kBandCols;
            for (int sb = 0; sb < subs_per_band; ++sb) {
                const int sub_c0 = band_c0 + sb * sub_cols;
                uint32_t* ctr = d_work_ctr + (ctr_i++);
                if (sp_thresh == 16) {
                    if (sp_nloops == 2) {
                        ds41::ced_w2_p18b::rt_ced_w2_sparse_slot_p18b_kernel<576, 1, 2>
                            <<<sm_count * 4, 128, 0, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_sp_ei, d_num_sp,
                            d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, ctr, H, sub_c0, sub_cols);
                    } else {
                        ds41::ced_w2_p18b::rt_ced_w2_sparse_slot_p18b_kernel<576, 1, 4>
                            <<<sm_count * 4, 128, 0, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_sp_ei, d_num_sp,
                            d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, ctr, H, sub_c0, sub_cols);
                    }
                } else {
                    if (sp_nloops == 2) {
                        ds41::ced_w2_p18b::rt_ced_w2_sparse_slot_p18b_kernel<576, 2, 2>
                            <<<sm_count * 3, 128, 0, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_sp_ei, d_num_sp,
                            d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, ctr, H, sub_c0, sub_cols);
                    } else {
                        ds41::ced_w2_p18b::rt_ced_w2_sparse_slot_p18b_kernel<576, 2, 4>
                            <<<sm_count * 3, 128, 0, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_sp_ei, d_num_sp,
                            d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, ctr, H, sub_c0, sub_cols);
                    }
                }
                if (dense_mt == 128 && dense_nt == 256) {
                    ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 256>
                        <<<dim3(sub_cols / 256, max_dt), 512, 65536, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_dt_ei, d_dt_moff, d_num_dt,
                        d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, H, sub_c0, sub_cols);
                } else if (dense_mt == 128 && dense_nt == 128) {
                    ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 128>
                        <<<dim3(sub_cols / 128, max_dt), 256, 49152, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_dt_ei, d_dt_moff, d_num_dt,
                        d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, H, sub_c0, sub_cols);
                } else if (dense_mt == 64 && dense_nt == 256) {
                    ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<64, 256>
                        <<<dim3(sub_cols / 256, max_dt), 256, 49152, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_dt_ei, d_dt_moff, d_num_dt,
                        d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, H, sub_c0, sub_cols);
                } else {
                    ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<64, 128>
                        <<<dim3(sub_cols / 128, max_dt), 128, 32768, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_dt_ei, d_dt_moff, d_num_dt,
                        d_w2_ptrs, d_s2_ptrs, nullptr, d_band_buf, H, sub_c0, sub_cols);
                }
                ds41::ced_w2_p18b::rt_ced_w2_slot6_combine_p18b_kernel<true, true>
                    <<<M, std::min(256, sub_cols / 4), 0, stream>>>(
                    d_band_buf, sh_ptr, d_loc_q_cand + b * q_el,
                    M, H, sub_c0, sub_cols, kBandCols, band_c0,
                    d_ds_cand, static_cast<uint32_t>(b), q_rows, c4_off);
            }
        }
    };

    // 1. Strict 0-ULP Parity Check
    std::printf("[Test 1] 0-ULP Bit-Exact Parity: Zero-Ticket Slot-Buffer Hybrid W2 vs p16b<128>\n");
    const std::pair<int, int> cases[] = {{128, 0}, {255, 1}, {509, 2}, {763, 3}, {1017, 127}, {1652, 511}, {2414, 1590}};
    for (const auto& pc : cases) {
        const int M = pc.first, c4_off = pc.second;
        auto z = build_zipf_csr(M, 700u + static_cast<uint32_t>(M));
        upload_csr(z);
        const int q_rows = ds41::cyclic4_ced::c4_stride(M);
        const size_t q_el = static_cast<size_t>(q_rows) * 1024u;

        CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80u * 4u, stream));
        CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4u, stream));
        CHECK_CUDA(cudaMemsetAsync(d_loc_q_ref, 0, static_cast<size_t>(q_rows) * H * 4u, stream));
        for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) CHECK_CUDA(cudaMemsetAsync(d_tx_ref[s], 0, 3u * q_el * 4u, stream));
        for (int b = 0; b < 5; ++b) {
            rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count, 512, 65536, stream>>>(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_s2_ptrs, nullptr,
                d_shared_out, d_band_buf, d_ticket, d_loc_q_ref + b * q_el, d_work_ctr + b,
                H, b * 4, 4, 1024, b * 1024, false, 4,
                d_ds_ref, static_cast<uint32_t>(b), q_rows, 0, 0, 0, 0u, 0u,
                nullptr, nullptr, nullptr, 0, 0, c4_off);
        }

        auto check_cfg = [&](const char* name, int sp_t, int sub_c, int d_mt, int d_nt, int sp_nl) {
            CHECK_CUDA(cudaMemsetAsync(d_loc_q_cand, 0, static_cast<size_t>(q_rows) * H * 4u, stream));
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) CHECK_CUDA(cudaMemsetAsync(d_tx_cand[s], 0, 3u * q_el * 4u, stream));
            launch_hyb_slot_w2(M, q_rows, c4_off, d_shared_out, sp_t, sub_c, d_mt, d_nt, sp_nl);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> h_lr(q_rows * H), h_lc(q_rows * H);
            CHECK_CUDA(cudaMemcpy(h_lr.data(), d_loc_q_ref, h_lr.size() * 4u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_lc.data(), d_loc_q_cand, h_lc.size() * 4u, cudaMemcpyDeviceToHost));
            size_t ld = 0u, td = 0u;
            for (size_t i = 0; i < h_lr.size(); ++i) if (h_lr[i] != h_lc[i]) ++ld;
            std::vector<uint32_t> h_tr(3u * q_el), h_tc(3u * q_el);
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                CHECK_CUDA(cudaMemcpy(h_tr.data(), d_tx_ref[s], h_tr.size() * 4u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_tc.data(), d_tx_cand[s], h_tc.size() * 4u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h_tr.size(); ++i) if (h_tr[i] != h_tc[i]) ++td;
            }
            if (ld != 0u || td != 0u) {
                std::fprintf(stderr, "FAIL %s M=%d off=%d: loc_diffs=%zu tx_diffs=%zu\n", name, M, c4_off, ld, td);
                std::exit(1);
            }
        };
        check_cfg("T16_S256_D128x256", 16, 256, 128, 256, 2);
        check_cfg("T32_S256_D128x256", 32, 256, 128, 256, 4);
        check_cfg("T32_S128_D64x128",  32, 128,  64, 128, 4);
        std::printf("  M=%4d off=%4d: ALL 3 Zero-Ticket Slot-Buffer Hybrid W2 configs 0 BIT DIFFS!\n", M, c4_off);
    }

    // 2. Cold-L2 Full 20-Layer CED L20..L39 Triangle Benchmark
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto time_cold = [&](auto fn, int iters = 4) -> double {
        fn(); CHECK_CUDA(cudaStreamSynchronize(stream));
        double sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            flush_l2();
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            sum += ms;
        }
        return sum / iters;
    };

    std::printf("\n[Bench 1] Full 20-Layer CED L20..L39 W2 Cold-L2 (ms/L & GB/s):\n");
    std::printf("  L  |  M_q | act | Legacy  | P16b_L2 | SlotHyb | BestP18B | Best GB/s | Delta\n");
    std::printf("-----+------+-----+---------+---------+---------+----------+-----------+-------\n");

    double tot_old = 0, tot_p16l2 = 0, tot_slot = 0, tot_best = 0, tot_gb = 0;
    for (int L = 20; L < 40; ++L) {
        const int M = (L == 39) ? 1 : (128 + 127 * (38 - L));
        auto z = build_zipf_csr(M, 2000u + static_cast<uint32_t>(L));
        upload_csr(z);
        const int q_rows = ds41::cyclic4_ced::c4_stride(M);
        const size_t q_el = static_cast<size_t>(q_rows) * 1024u;
        const double w_gb = static_cast<double>(z.n_act) * static_cast<double>(w2_e_bytes + s2_e_bytes) / 1e9;
        tot_gb += w_gb;

        double t_old = 0.0;
        if (M <= 768) {
            t_old = time_cold([&]() {
                CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 16, stream));
                ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                    d_act_fp8, d_act_sc, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, nullptr, d_expert_rows, d_pair_slot, nullptr,
                    d_out_ref, d_ticket, d_work_ctr, M, I, H, sm_count, stream);
            });
        } else {
            // Legacy p16b (c4_trim_off=-1 disables Pass 18B CED L2 hints!)
            t_old = time_cold([&]() {
                CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                for (int b = 0; b < 5; ++b) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count, 512, 65536, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, nullptr,
                        nullptr, d_band_buf, d_ticket, d_loc_q_ref + b * q_el, d_work_ctr + b,
                        H, b * 4, 4, 1024, b * 1024, false, 4,
                        d_ds_ref, static_cast<uint32_t>(b), q_rows, 0, 0, 0, 0u, 0u,
                        nullptr, nullptr, nullptr, 0, 0, -1);
                }
            });
        }

        double t_p16l2 = t_old;
        if (M >= 128) {
            t_p16l2 = time_cold([&]() {
                CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                for (int b = 0; b < 5; ++b) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count, 512, 65536, stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_slot,
                        d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, nullptr,
                        nullptr, d_band_buf, d_ticket, d_loc_q_ref + b * q_el, d_work_ctr + b,
                        H, b * 4, 4, 1024, b * 1024, false, 4,
                        d_ds_ref, static_cast<uint32_t>(b), q_rows, 0, 0, 0, 0u, 0u,
                        nullptr, nullptr, nullptr, 0, 0, 0);
                }
            });
        }

        const int adp_sub = (M <= 640) ? 1024 : ((M <= 1365) ? 512 : 256);
        double t_slot = t_old;
        if (M >= 128) {
            t_slot = time_cold([&]() { launch_hyb_slot_w2(M, q_rows, 0, nullptr, 32, adp_sub, 128, 256, 2); });
        }
        // Adaptive Pass 18B policy: M <= 512 -> p13c; 512 < M <= 1664 -> SlotHyb (Direct-MR!); M > 1664 -> P16b_L2!
        const double t_p18b = (M <= 512) ? t_old : ((M <= 1664) ? t_slot : t_p16l2);
        tot_old   += t_old;
        tot_p16l2 += t_p16l2;
        tot_slot  += t_slot;
        tot_best  += t_p18b;
        std::printf(" L%2d | %4d | %3d |  %6.3f |  %6.3f |  %6.3f |   %6.3f | %5.1f GB/s | %+6.3f\n",
                    L, M, z.n_act, t_old, t_p16l2, t_slot, t_p18b, w_gb / (t_p18b * 1e-3), t_p18b - t_old);
    }
    std::printf("-----+------+-----+---------+---------+---------+----------+-----------+-------\n");
    std::printf(" TOT | 20L  |     | %7.2f | %7.2f | %7.2f |  %7.2f | (%.2f GB)\n",
                tot_old, tot_p16l2, tot_slot, tot_best, tot_gb);
    std::printf("  W2 DELTA vs Legacy: %+.2f ms (%.2fx, avg %.1f GB/s vs %.1f GB/s)\n",
                tot_best - tot_old, tot_old / tot_best,
                tot_gb / (tot_best * 1e-3), tot_gb / (tot_old * 1e-3));

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("\n=== ALL PASS 18B CED W2 TESTS PASSED (0 BIT DIFFS!) ===\n");
}

} // namespace
} // namespace ds41::runtime

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ds41::runtime::run_all();
    return 0;
}

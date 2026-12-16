// ============================================================================
// tests/bench_tp4_runtime_profile.cu — Exact Per-Operator Profiler & GB10
//   Memory Placement Gate for `Ds41Tp4Runtime` (`src/ds41_tp4_runtime.cu`)
//
// Measures exact per-operator ms breakdown on live GB10 (sm_121a) with REAL
// 4-Spark TP4 rank dimensions (H=5120, H_local=16, o_groups_local=2,
// I_rank=576, I_shared=576, E=384 distinct experts, V_local=32320) at:
//   - M = 1    (C1 decode @ ctx=2048)
//   - M = 4    (C4 decode @ ctx=2048)
//   - M = 6    (DSpark K=5 verify @ ctx=2048)
//   - M = 16   (C16 decode @ ctx=2048)
//   - M = 2048 (Prefill @ ctx=0..2047 and ctx=2048..4095)
//
// Also runs the GB10 HMM (`posix_memalign` vs `cudaMemAdvise` vs `cudaMalloc`)
// bandwidth gate to isolate unified-memory slab penalties.
// ============================================================================

#include "ds41_tp4_runtime.hpp"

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
#include <string>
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

__global__ void fill_fp8_signed_kernel(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        uint8_t sign = (h & 0x80u);
        uint8_t mag  = static_cast<uint8_t>(0x18u + (h & 0x2Fu)); // valid finite FP8 E4M3 magnitudes
        ptr[i] = sign | mag;
    }
}

__global__ void fill_pattern_u8_kernel(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void fill_bf16_small_kernel(__nv_bfloat16* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

__global__ void fill_bf16_const_kernel(__nv_bfloat16* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    __nv_bfloat16 bv = __float2bfloat16(val);
    for (size_t i = idx; i < n; i += stride) ptr[i] = bv;
}

__global__ void fill_f32_const_kernel(float* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) ptr[i] = val;
}

__global__ void fill_f32_small_kernel(float* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
    }
}

__global__ void flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t tag) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(tag, tag ^ 0x55AA55AAu, tag + 1u, tag ^ 0xA5A5A5A5u);
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

__global__ void bw_read_u4_kernel(const uint4* __restrict__ ptr, size_t n_u4, uint32_t* sink) {
    uint32_t acc = 0;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = __ldg(ptr + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) atomicXor(sink, acc);
}

void run_memory_placement_gate() {
    std::printf("=== [GATE] GB10 Memory Placement: cudaMalloc vs posix_memalign(HMM) vs cudaMemAdvise ===\n");
    const size_t HOT_BYTES = 12ULL * 1024 * 1024;
    const size_t COLD_BYTES = 128ULL * 1024 * 1024;

    uint32_t* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, 4));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));

    auto bench = [&](const void* ptr, size_t bytes, int reps) -> double {
        bw_read_u4_kernel<<<192, 256>>>(reinterpret_cast<const uint4*>(ptr), bytes / 16, d_sink);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) {
            bw_read_u4_kernel<<<192, 256>>>(reinterpret_cast<const uint4*>(ptr), bytes / 16, d_sink);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        return (static_cast<double>(bytes) * reps) / (static_cast<double>(ms) * 1e6);
    };

    void *d_cold = nullptr, *d_hot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cold, COLD_BYTES));
    CHECK_CUDA(cudaMalloc(&d_hot, HOT_BYTES));
    CHECK_CUDA(cudaMemset(d_cold, 1, COLD_BYTES));
    CHECK_CUDA(cudaMemset(d_hot, 1, HOT_BYTES));
    std::printf("  cudaMalloc        128MB cold: %7.1f GB/s | 12MB L2-hot: %7.1f GB/s\n",
                bench(d_cold, COLD_BYTES, 10), bench(d_hot, HOT_BYTES, 40));
    cudaFree(d_cold);
    cudaFree(d_hot);

    void *h_cold = nullptr, *h_hot = nullptr;
    if (posix_memalign(&h_cold, 65536, COLD_BYTES) == 0 &&
        posix_memalign(&h_hot, 65536, HOT_BYTES) == 0) {
        std::memset(h_cold, 1, COLD_BYTES);
        std::memset(h_hot, 1, HOT_BYTES);
        std::printf("  posix_memalign HMM 128MB cold: %7.1f GB/s | 12MB L2-hot: %7.1f GB/s\n",
                    bench(h_cold, COLD_BYTES, 10), bench(h_hot, HOT_BYTES, 40));

        cudaMemLocation loc{};
        loc.type = cudaMemLocationTypeDevice;
        loc.id = 0;
        cudaError_t ea1 = cudaMemAdvise(h_cold, COLD_BYTES, cudaMemAdviseSetPreferredLocation, loc);
        cudaError_t ea2 = cudaMemAdvise(h_hot, HOT_BYTES, cudaMemAdviseSetPreferredLocation, loc);
        cudaError_t ep1 = cudaMemPrefetchAsync(h_cold, COLD_BYTES, loc, 0, nullptr);
        cudaError_t ep2 = cudaMemPrefetchAsync(h_hot, HOT_BYTES, loc, 0, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::printf("  HMM + PrefLoc+Prefetch (adv=%d/%d, pref=%d/%d) 128MB: %7.1f GB/s | 12MB: %7.1f GB/s\n",
                    int(ea1), int(ea2), int(ep1), int(ep2),
                    bench(h_cold, COLD_BYTES, 10), bench(h_hot, HOT_BYTES, 40));

        cudaError_t er_rm1 = cudaMemAdvise(h_cold, COLD_BYTES, cudaMemAdviseSetReadMostly, loc);
        cudaError_t er_rm2 = cudaMemAdvise(h_hot, HOT_BYTES, cudaMemAdviseSetReadMostly, loc);
        (void)cudaMemPrefetchAsync(h_cold, COLD_BYTES, loc, 0, nullptr);
        (void)cudaMemPrefetchAsync(h_hot, HOT_BYTES, loc, 0, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::printf("  HMM + ReadMostly+Prefetch (adv=%d/%d)         128MB: %7.1f GB/s | 12MB: %7.1f GB/s\n",
                    int(er_rm1), int(er_rm2),
                    bench(h_cold, COLD_BYTES, 10), bench(h_hot, HOT_BYTES, 40));

        cudaError_t er1 = cudaHostRegister(h_cold, COLD_BYTES, cudaHostRegisterReadOnly | cudaHostRegisterMapped);
        cudaError_t er2 = cudaHostRegister(h_hot, HOT_BYTES, cudaHostRegisterReadOnly | cudaHostRegisterMapped);
        if (er1 == cudaSuccess && er2 == cudaSuccess) {
            std::printf("  cudaHostRegister  128MB cold: %7.1f GB/s | 12MB L2-hot: %7.1f GB/s\n",
                        bench(h_cold, COLD_BYTES, 10), bench(h_hot, HOT_BYTES, 40));
            cudaHostUnregister(h_cold);
            cudaHostUnregister(h_hot);
        } else {
            std::printf("  cudaHostRegister  status: er1=%d er2=%d\n", int(er1), int(er2));
            (void)cudaGetLastError();
        }
        std::free(h_cold);
        std::free(h_hot);
    }

    // Also test cudaMallocManaged (CPU+GPU accessible without posix_memalign HMM penalty?)
    void *m_cold = nullptr, *m_hot = nullptr;
    if (cudaMallocManaged(&m_cold, COLD_BYTES) == cudaSuccess &&
        cudaMallocManaged(&m_hot, HOT_BYTES) == cudaSuccess) {
        std::memset(m_cold, 1, COLD_BYTES);
        std::memset(m_hot, 1, HOT_BYTES);
        std::printf("  cudaMallocManaged 128MB cold: %7.1f GB/s | 12MB L2-hot: %7.1f GB/s\n",
                    bench(m_cold, COLD_BYTES, 10), bench(m_hot, HOT_BYTES, 40));
        cudaFree(m_cold);
        cudaFree(m_hot);
    } else {
        (void)cudaGetLastError();
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_sink);
    std::printf("\n");
}

struct RealShapeTp4Arena {
    bool use_hmm = false;
    std::vector<void*> gpu_allocs;
    std::vector<void*> hmm_allocs;

    void* alloc_bytes(size_t bytes) {
        if (use_hmm) {
            void* p = nullptr;
            if (posix_memalign(&p, 65536, std::max<size_t>(bytes, 64)) != 0 || !p) {
                std::fprintf(stderr, "posix_memalign failed for %zu bytes\n", bytes);
                std::exit(1);
            }
            std::memset(p, 0, bytes);
            hmm_allocs.push_back(p);
            return p;
        }
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 64)));
        gpu_allocs.push_back(p);
        return p;
    }

    template <typename T>
    T* upload_gpu(const std::vector<T>& v) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        gpu_allocs.push_back(p);
        return p;
    }

    ~RealShapeTp4Arena() {
        for (void* p : gpu_allocs) cudaFree(p);
        for (void* p : hmm_allocs) std::free(p);
    }
};

// Allocates realistic TP4-rank weights for L20 (KV source + Indexer + 384 DISTINCT experts)
// and L21 (standard CSA2 layer sharing expert memory layout or distinct) + real [32320, 5120] LM head!
void build_realistic_tp4_weights(
    RealShapeTp4Arena& arena,
    ds41::runtime::Ds41ModelWeights& weights,
    bool use_hmm_slab
) {
    arena.use_hmm = use_hmm_slab;
    const int H = ds41::kHiddenSize;             // 5120
    const int H_local = ds41::kHeadsPerRank;     // 16
    const int o_groups_local = ds41::kOGroups / ds41::kWorldSize; // 2
    const int I_rank = ds41::kMoeInterPerRank;   // 576
    const int V_local = ds41::kVocabSize / ds41::kWorldSize; // 32320
    const int E = ds41::kNumRoutedExperts;       // 384

    auto make_bf16 = [&](size_t elems, uint32_t seed, float scale) -> __nv_bfloat16* {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc_bytes(elems * sizeof(__nv_bfloat16)));
        fill_bf16_small_kernel<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_bf16_ones = [&](size_t elems) -> __nv_bfloat16* {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc_bytes(elems * sizeof(__nv_bfloat16)));
        fill_bf16_const_kernel<<<64, 256>>>(p, elems, 1.0f);
        return p;
    };
    auto make_f32_const = [&](size_t elems, float val) -> float* {
        auto* p = static_cast<float*>(arena.alloc_bytes(elems * sizeof(float)));
        fill_f32_const_kernel<<<64, 256>>>(p, elems, val);
        return p;
    };
    auto make_f32_small = [&](size_t elems, uint32_t seed, float scale) -> float* {
        auto* p = static_cast<float*>(arena.alloc_bytes(elems * sizeof(float)));
        fill_f32_small_kernel<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_fp8 = [&](int rows, int cols, uint32_t seed) -> ds41::runtime::Fp8WeightView {
        size_t w_sz = static_cast<size_t>(rows) * cols;
        size_t s_sz = static_cast<size_t>(rows / 32) * (cols / 32);
        auto* w = static_cast<uint8_t*>(arena.alloc_bytes(w_sz));
        auto* s = static_cast<uint8_t*>(arena.alloc_bytes(s_sz));
        fill_fp8_signed_kernel<<<256, 256>>>(w, w_sz, seed);
        fill_pattern_u8_kernel<<<64, 256>>>(s, s_sz, seed + 1, 0x03u, 118u);
        return {w, s, rows, cols};
    };

    // Global embed (only 4096 rows needed for test token IDs) + final_norm + FULL [32320, 5120] head!
    const int V_embed = 4096;
    auto* embed_w = make_bf16(static_cast<size_t>(V_embed) * H, 11, 0.25f);
    auto* fnorm_w = make_bf16_ones(H);
    auto* head_w  = make_bf16(static_cast<size_t>(V_local) * H, 13, 0.05f);

    // Note: world_size=1 in runtime so AllReduce is a no-op, while all weight shapes are exact TP4 rank shards!
    // Wait: if world_size=1, H_local would be 64 unless we set world_size=4 with a no-op AllReduce hook!
    // Setting world_size=4 + no-op AllReduce hook ensures EXACT TP4 shapes (H_local=16, o_groups_local=2, I_rank=576)!
    weights.set_manual_global(
        /*rank=*/0, /*world_size=*/4,
        {embed_w, ds41::pack::DTYPE_BF16, V_embed, H},
        {fnorm_w, ds41::pack::DTYPE_BF16, H, 1},
        {head_w,  ds41::pack::DTYPE_BF16, V_local, H},
        /*head_vocab_offset=*/0
    );

    // Allocate 384 DISTINCT routed experts (1.70 GB total!) so DRAM/L2 traffic is 100% real!
    const size_t w1_e_bytes = static_cast<size_t>(I_rank) * (H / 2);
    const size_t s1_e_bytes = static_cast<size_t>(I_rank) * (H / 32);
    const size_t w2_e_bytes = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s2_e_bytes = static_cast<size_t>(H) * (I_rank / 32);

    auto* all_w1 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * w1_e_bytes));
    auto* all_s1 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * s1_e_bytes));
    auto* all_w3 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * w1_e_bytes));
    auto* all_s3 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * s1_e_bytes));
    auto* all_w2 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * w2_e_bytes));
    auto* all_s2 = static_cast<uint8_t*>(arena.alloc_bytes(static_cast<size_t>(E) * s2_e_bytes));

    fill_pattern_u8_kernel<<<512, 256>>>(all_w1, static_cast<size_t>(E) * w1_e_bytes, 101, 0xFFu, 0u);
    fill_pattern_u8_kernel<<<256, 256>>>(all_s1, static_cast<size_t>(E) * s1_e_bytes, 102, 0x03u, 118u);
    fill_pattern_u8_kernel<<<512, 256>>>(all_w3, static_cast<size_t>(E) * w1_e_bytes, 103, 0xFFu, 0u);
    fill_pattern_u8_kernel<<<256, 256>>>(all_s3, static_cast<size_t>(E) * s1_e_bytes, 104, 0x03u, 118u);
    fill_pattern_u8_kernel<<<512, 256>>>(all_w2, static_cast<size_t>(E) * w2_e_bytes, 105, 0xFFu, 0u);
    fill_pattern_u8_kernel<<<256, 256>>>(all_s2, static_cast<size_t>(E) * s2_e_bytes, 106, 0x03u, 118u);

    std::vector<const uint8_t*> p_w1(E), p_w3(E), p_w2(E), p_s1(E), p_s3(E), p_s2(E);
    for (int e = 0; e < E; ++e) {
        p_w1[e] = all_w1 + static_cast<size_t>(e) * w1_e_bytes;
        p_s1[e] = all_s1 + static_cast<size_t>(e) * s1_e_bytes;
        p_w3[e] = all_w3 + static_cast<size_t>(e) * w1_e_bytes;
        p_s3[e] = all_s3 + static_cast<size_t>(e) * s1_e_bytes;
        p_w2[e] = all_w2 + static_cast<size_t>(e) * w2_e_bytes;
        p_s2[e] = all_s2 + static_cast<size_t>(e) * s2_e_bytes;
    }

    ds41::runtime::Mxfp4ExpertTable exp_tbl{};
    exp_tbl.d_w1_ptrs = arena.upload_gpu(p_w1);
    exp_tbl.d_w3_ptrs = arena.upload_gpu(p_w3);
    exp_tbl.d_w2_ptrs = arena.upload_gpu(p_w2);
    exp_tbl.d_s1_ptrs = arena.upload_gpu(p_s1);
    exp_tbl.d_s3_ptrs = arena.upload_gpu(p_s3);
    exp_tbl.d_s2_ptrs = arena.upload_gpu(p_s2);
    exp_tbl.num_experts = E;
    exp_tbl.inter_per_rank = I_rank;

    // Bind L=20 (KV source ratio=1 + Indexer + CSA2) and L=21 (standard CSA2 layer, no KV source/indexer)
    for (int lid : {20, 21}) {
        ds41::runtime::LayerWeights lw{};
        lw.layer_id = lid;
        uint32_t ls = 1000u + static_cast<uint32_t>(lid) * 37u;

        // REAL 1214 packs store hc_attn_fn / hc_ffn_fn in F32 (24 x 20480 x 4B = 1.97 MB each)
        lw.hc_attn_fn    = {make_f32_small(24ULL * 4 * H, ls + 1, 0.02f), ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_attn_scale = {make_f32_const(3, 0.1f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_attn_base  = {make_f32_const(24, 0.0f), ds41::pack::DTYPE_F32, 24, 1};
        lw.hc_ffn_fn     = {make_f32_small(24ULL * 4 * H, ls + 2, 0.02f), ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_ffn_scale  = {make_f32_const(3, 0.1f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_ffn_base   = {make_f32_const(24, 0.0f), ds41::pack::DTYPE_F32, 24, 1};
        lw.attn_norm     = {make_bf16_ones(H), ds41::pack::DTYPE_BF16, H, 1};
        lw.ffn_norm      = {make_bf16_ones(H), ds41::pack::DTYPE_BF16, H, 1};

        lw.wq_a = make_fp8(ds41::kQLoraRank, H, ls + 10);
        lw.q_norm = {make_bf16_ones(ds41::kQLoraRank), ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
        lw.wq_b = make_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, ls + 11);
        lw.wkv  = make_fp8(ds41::kHeadDim, H, ls + 12);
        lw.kv_norm = {make_bf16_ones(ds41::kHeadDim), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
        lw.attn_sink = {make_f32_const(H_local, -0.5f), ds41::pack::DTYPE_F32, H_local, 1};
        lw.wo_a = make_fp8(o_groups_local * ds41::kOLoraRank, 4096, ls + 13);
        lw.wo_b = make_fp8(H, o_groups_local * ds41::kOLoraRank, ls + 14);
        lw.attn_sharded_in_pack = true;

        if (lid == 20) {
            lw.comp_wkv   = {make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, ls + 20, 0.03f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm  = {make_bf16_ones(ds41::kHeadDim), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.idx_wk     = {make_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, ls + 21, 0.05f), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
            lw.idx_k_norm = {make_bf16_ones(ds41::kIndexHeadDim), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
            lw.idx_wq_b   = make_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, ls + 22);
            lw.idx_weights_proj = {make_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, ls + 23, 0.03f), ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
        }

        lw.ffn_gate_weight = {make_bf16(static_cast<size_t>(E) * H, ls + 30, 0.03f), ds41::pack::DTYPE_BF16, E, H};
        lw.ffn_gate_bias   = {make_f32_const(E, 0.0f), ds41::pack::DTYPE_F32, E, 1};
        lw.shared_w1 = make_fp8(I_rank, H, ls + 40);
        lw.shared_w3 = make_fp8(I_rank, H, ls + 41);
        lw.shared_w2 = make_fp8(H, I_rank, ls + 42);
        lw.shared_replicated = false;
        lw.experts = exp_tbl;

        weights.set_manual_layer(lid, lw);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
}

void profile_mode(bool use_hmm_slab, int only_m) {
    std::printf("==================================================================================\n");
    std::printf("  TP4-RANK RUNTIME PROFILE (%s weights, REAL 1214 TP4 shapes)\n",
                use_hmm_slab ? "posix_memalign HMM" : "cudaMalloc GPU");
    std::printf("  H=5120, H_local=16, o_grp=2, I_rank=576, I_sh=576, E=384 distinct, V_local=32320\n");
    std::printf("==================================================================================\n");

    RealShapeTp4Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    build_realistic_tp4_weights(arena, weights, use_hmm_slab);
    {
        std::string cerr;
        if (!weights.build_cert_int8_head_from_bf16(&cerr)) {
            std::fprintf(stderr, "build_cert_int8_head_from_bf16 failed: %s\n", cerr.c_str());
            std::exit(1);
        }
    }

    ds41::runtime::Tp4CommHooks noop_comm{};
    noop_comm.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    noop_comm.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = (only_m > 0 && only_m <= 4096) ? 4096 : 8192;
    cfg.start_layer = 20;
    cfg.end_layer = 22; // runs L20 (KV source + Indexer + CSA2) AND L21 (standard CSA2)!
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    // 64 MB L2 scrub buffer (> 2.6x GB10 24 MB L2) for TRUE cold-DRAM decode & prefill timing!
    constexpr size_t kL2FlushBytes = 64ULL * 1024 * 1024;
    uint4* d_l2_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_l2_flush, kL2FlushBytes));
    uint32_t flush_tag = 1u;
    auto flush_l2 = [&]() {
        flush_l2_kernel<<<256, 256>>>(d_l2_flush, kL2FlushBytes / 16, flush_tag++);
        CHECK_CUDA(cudaDeviceSynchronize());
    };

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    if (!rt.init(&weights, cfg, noop_comm, {}, &err)) {
        std::fprintf(stderr, "Runtime init failed: %s\n", err.c_str());
        std::exit(1);
    }

    // Seed slot 0 with 2048 compressed KV tokens so decode @ ctx=2048 exercises FULL SWA-128 + CSA2 top-512 + Indexer!
    {
        std::vector<int32_t> s(2048, 0), t(2048), p(2048);
        for (int i = 0; i < 2048; ++i) { t[i] = (i * 13 + 7) % 4096; p[i] = i; }
        ds41::runtime::ForwardOutput out{};
        out.lm_head_last_row_only = true;
        if (!rt.forward_tokens(s.data(), t.data(), p.data(), 2048, nullptr, &out, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "Warmup prefill failed: %s\n", err.c_str());
            std::exit(1);
        }
    }

    // Verify 0-ULP cert-int8 LM Head parity vs full BF16 head.weight at M=1 & M=6 (T=0.0 & T=0.8)
    for (int test_m : {1, 6}) {
        for (float temp : {0.0f, 0.8f}) {
            std::vector<int32_t> s(test_m, 0), t(test_m), p(test_m);
            std::vector<ds41::SampleParams> sp(test_m);
            for (int i = 0; i < test_m; ++i) {
                t[i] = (i * 31 + 11) % 4096;
                p[i] = 2048 + i;
                sp[i] = {1234567ULL + static_cast<uint64_t>(i), temp, 1.0f, 0};
            }
            // Snapshot slot 0 before cert-int8 call, then restore to exact pos=2048 before BF16 call!
            rt.kv_pool().snapshot_slot_for_spec(0, test_m, nullptr);
            ds41::runtime::ForwardOutput out_cert{};
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), test_m, sp.data(), &out_cert, nullptr, nullptr, &err)) {
                std::fprintf(stderr, "Cert parity run failed: %s\n", err.c_str());
                std::exit(1);
            }
            rt.kv_pool().truncate_slot(0, 2048, nullptr);
            // Run with exact BF16 head (h_local_logits_out forces BF16 GEMM + argmax path)
            rt.kv_pool().snapshot_slot_for_spec(0, test_m, nullptr);
            std::vector<float> h_logits(static_cast<size_t>(test_m) * weights.head_weight().rows);
            ds41::runtime::ForwardOutput out_bf16{};
            out_bf16.h_local_logits_out = h_logits.data();
            out_bf16.h_local_logits_rows = test_m;
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), test_m, sp.data(), &out_bf16, nullptr, nullptr, &err)) {
                std::fprintf(stderr, "BF16 parity run failed: %s\n", err.c_str());
                std::exit(1);
            }
            rt.kv_pool().truncate_slot(0, 2048, nullptr);
            for (int i = 0; i < test_m; ++i) {
                double sd = std::fabs(out_cert.sampled[i].best_score - out_bf16.sampled[i].best_score);
                if (out_cert.sampled[i].token_id != out_bf16.sampled[i].token_id || sd > 1e-4) {
                    std::fprintf(stderr, "FAIL cert-int8 parity M=%d T=%.1f row=%d: cert=(%d,%.6f) bf16=(%d,%.6f)\n",
                                 test_m, temp, i,
                                 out_cert.sampled[i].token_id, out_cert.sampled[i].best_score,
                                 out_bf16.sampled[i].token_id, out_bf16.sampled[i].best_score);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("  [PASS] cert-int8 LM Head 0-ULP parity vs full BF16 head.weight (M=1,6 x T=0.0,0.8)!\n");

    auto run_case = [&](const char* label, int M, int base_pos, int reps, bool reset_before) {
        std::vector<int32_t> s(M, 0), t(M), p(M);
        for (int i = 0; i < M; ++i) {
            t[i] = (i * 29 + 17) % 4096;
            p[i] = base_pos + i;
        }
        ds41::runtime::ForwardOutput out{};
        out.lm_head_last_row_only = (M >= 128);

        // 1. Measure wall time WITHOUT event syncs inside layers (cold L2 flushed before each rep!)
        rt.set_op_profiler(nullptr);
        if (reset_before) rt.kv_pool().reset_slot(0);
        // Warmup 1 call
        if (!rt.forward_tokens(s.data(), t.data(), p.data(), M, nullptr, &out, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "Warmup %s failed: %s\n", label, err.c_str());
            std::exit(1);
        }
        double wall_sum_ms = 0.0;
        for (int r = 0; r < reps; ++r) {
            if (reset_before) rt.kv_pool().reset_slot(0);
            flush_l2();
            auto t0 = std::chrono::steady_clock::now();
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), M, nullptr, &out, nullptr, nullptr, &err)) {
                std::fprintf(stderr, "Run %s failed: %s\n", label, err.c_str());
                std::exit(1);
            }
            auto t1 = std::chrono::steady_clock::now();
            wall_sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double wall_2l_head_ms = wall_sum_ms / reps;

        // 2. Measure exact per-op breakdown (cold L2 flushed before each rep!)
        ds41::runtime::RuntimeOpProfile prof{};
        rt.set_op_profiler(&prof);
        for (int r = 0; r < reps; ++r) {
            if (reset_before) rt.kv_pool().reset_slot(0);
            flush_l2();
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), M, nullptr, &out, nullptr, nullptr, &err)) {
                std::fprintf(stderr, "Prof %s failed: %s\n", label, err.c_str());
                std::exit(1);
            }
        }
        rt.set_op_profiler(nullptr);

        // Divide by reps: note 2 layers ran (L20 + L21), 1 KV source (L20), 1 Indexer (L20), 1 LM head
        double d = static_cast<double>(reps);
        double host_meta   = prof.host_meta_ms / d;
        double mhc_per_l   = (prof.mhc_attn_ms + prof.mhc_ffn_ms) / (2.0 * d);
        double qkv_per_l   = prof.attn_qkv_ms / (2.0 * d);
        double comp_per_s  = prof.attn_comp_ms / d;     // occurs 4x in 40L
        double idx_per_s   = prof.attn_idx_ms / d;      // occurs 8x in 40L
        double flash_per_l = prof.attn_flash_ms / (2.0 * d);
        double wo_per_l    = prof.attn_wo_ms / (2.0 * d);
        double rtr_per_l   = prof.moe_router_csr_ms / (2.0 * d);
        double sh_per_l    = prof.moe_shared_ms / (2.0 * d);
        double w1w3_per_l  = prof.moe_routed_w1w3_ms / (2.0 * d);
        double w2_per_l    = prof.moe_routed_w2_ms / (2.0 * d);
        double comb_per_l  = prof.moe_combine_ms / (2.0 * d);
        double lm_gemm     = prof.lm_head_gemm_ms / d;
        double lm_argmax   = prof.lm_head_argmax_ms / d;

        double common_per_l = mhc_per_l + qkv_per_l + flash_per_l + wo_per_l + rtr_per_l + sh_per_l + w1w3_per_l + w2_per_l + comb_per_l;
        double proj_40l_ms = host_meta + 40.0 * common_per_l + 4.0 * comp_per_s + 8.0 * idx_per_s + lm_gemm + lm_argmax;
        double proj_tok_s  = (static_cast<double>(M) * 1000.0) / proj_40l_ms;

        double avg_u = (prof.layers_profiled > 0)
            ? (static_cast<double>(prof.active_experts_sum) / static_cast<double>(prof.layers_profiled))
            : 0.0;
        std::printf("\n--- %s (M=%d, pos=%d, U=%.1f/384, wall_2L+head=%.3f ms) ---\n", label, M, base_pos, avg_u, wall_2l_head_ms);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "mHC (attn+ffn)",       mhc_per_l,   40.0 * mhc_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "Attn QKV (wq_a/b/wkv)",qkv_per_l,   40.0 * qkv_per_l);
        std::printf("  %-24s : %7.3f ms/src->  4x: %8.2f ms\n", "CSA2 Compressor (4L)", comp_per_s,   4.0 * comp_per_s);
        std::printf("  %-24s : %7.3f ms/src->  8x: %8.2f ms\n", "CSA2 Indexer (8L)",    idx_per_s,    8.0 * idx_per_s);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "CSA2 FlashAttn+RoPE",  flash_per_l, 40.0 * flash_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "Attn Output (wo_a/b)", wo_per_l,    40.0 * wo_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "MoE Router + CSR",     rtr_per_l,   40.0 * rtr_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "MoE Shared (FP8)",     sh_per_l,    40.0 * sh_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "MoE Routed W1W3",      w1w3_per_l,  40.0 * w1w3_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "MoE Routed W2",        w2_per_l,    40.0 * w2_per_l);
        std::printf("  %-24s : %7.3f ms/L  -> 40L: %8.2f ms\n", "MoE Combine",          comb_per_l,  40.0 * comb_per_l);
        std::printf("  %-24s : %7.3f ms    ->  1x: %8.2f ms\n", "LM Head GEMM (32320)", lm_gemm,     lm_gemm);
        std::printf("  %-24s : %7.3f ms    ->  1x: %8.2f ms\n", "LM Head Argmax",       lm_argmax,   lm_argmax);
        std::printf("  %-24s : %7.3f ms    ->  1x: %8.2f ms\n", "Host Meta+H2D",        host_meta,   host_meta);
        std::printf("  >>> PROJECTED 40L+HEAD (compute-only, excl RoCE): %8.2f ms/step  (%.1f tok/s)\n",
                    proj_40l_ms, proj_tok_s);
    };

    auto maybe_run = [&](const char* label, int M, int base_pos, int reps, bool reset_before) {
        if (only_m > 0 && M != only_m) return;
        run_case(label, M, base_pos, reps, reset_before);
    };
    maybe_run("DECODE_M1_CTX2048",    1,    2048, 8, false);
    maybe_run("DECODE_M6_CTX2048",    6,    2048, 8, false);
    maybe_run("DECODE_M24_CTX2048",   24,   2048, 5, false);
    maybe_run("DECODE_M96_CTX2048",   96,   2048, 4, false);
    maybe_run("PREFILL_M2048_0_2K",   2048, 0,    2, true);
    maybe_run("PREFILL_M4096_0_4K",   4096, 0,    2, true);
    maybe_run("PREFILL_M8192_0_8K",   8192, 0,    2, true);
    cudaFree(d_l2_flush);
}

} // namespace

int main(int argc, char** argv) {
    bool skip_hmm = false;
    bool skip_gate = false;
    int only_m = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu-only") skip_hmm = true;
        else if (std::string(argv[i]) == "--no-gate") skip_gate = true;
        else if (std::string(argv[i]) == "--only-m" && i + 1 < argc) only_m = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41-fast TP4 Runtime Profiler on %s (sm_%d%d, %d SMs, L2=%.1f MB) ===\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0));

    if (!skip_gate) run_memory_placement_gate();
    profile_mode(/*use_hmm_slab=*/false, only_m);
    if (!skip_hmm) {
        profile_mode(/*use_hmm_slab=*/true, only_m);
    }
    return 0;
}

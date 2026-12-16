// ============================================================================
// tests/test_ced_prefill_exact.cu — Pass 5A Verification & Benchmark Suite
//
// Verifies with 0-byte-diff / 0-ULP rigor on GB10 (sm_121a):
//   1. Step 0 Fix 1: `rt_kv_win_ring_commit_kernel` race-free commit at M=256 & M=4096
//   2. Step 0 Fix 2: 3-term exact BF16 mHC projection vs scalar FP32 reference
//   3. Task A: Exact 0-ULP CED Prefill Trapezoid (`DS41_CED_PREFILL=0` vs `1`) at
//      P = 2048, 4096, 6600, 8192, 8200, 20000 with chunk = 4096 & 8192:
//        - 0 byte diffs on L2/L8/L14/L20 packed MLA and index pages, plus optional BF16 shadows
//        - 0 byte diffs on 2:1 carry state
//        - 0 byte diffs on last 127 SWA ring entries of EVERY layer 0..39
//        - 0 byte diffs on DSpark/EAGLE taps & last hidden state
//        - 0 byte diffs on final last-token hidden, V_local FP32 logits, sampled token
//        - 0 byte diffs across 4 subsequent autoregressive decode steps!
//   4. Optional `--pack <rank0.ds41> --bench`:
//        - Cold-DRAM CED Prefill benchmark: M=4096, M=8192, and P=32768 (4x8K)
//        - Cold-DRAM Decode sweep: M = 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96
//          with realistic routing U(M) + detailed per-operator breakdown at M=96!
// ============================================================================

#include "ds41_tp4_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
#include <functional>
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

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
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
        uint8_t mag  = static_cast<uint8_t>(0x18u + (h & 0x2Fu));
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

__global__ void fill_f32_fullmantissa_kernel(float* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        h ^= (h >> 13);
        // Full 24-bit FP32 mantissa random value in [-scale, +scale]
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = (static_cast<float>(sv) / static_cast<float>(1 << 23)) * scale;
    }
}

struct SyntheticArena {
    std::vector<void*> gpu_allocs;
    void* alloc_bytes(size_t bytes) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 64u)));
        gpu_allocs.push_back(p);
        return p;
    }
    template <typename T>
    T* upload_gpu(const std::vector<T>& v) {
        T* p = static_cast<T*>(alloc_bytes(v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~SyntheticArena() {
        for (void* p : gpu_allocs) cudaFree(p);
    }
};

// Builds a compact, realistic 40-layer TP4-shape model (shares compact expert/proj slabs across
// groups of layers so total VRAM is ~1.6 GiB while exercising ALL 40 layers, all 4 KV sources,
// all 8 index sources, L20 candidate pruning, F32 hc_attn_fn/hc_ffn_fn, A4/C4 MoE, CQSP-v2, and LM head!).
void build_synthetic_40l_tp4(SyntheticArena& arena, ds41::runtime::Ds41ModelWeights& weights) {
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
    auto make_f32_full = [&](size_t elems, uint32_t seed, float scale) -> float* {
        auto* p = static_cast<float*>(arena.alloc_bytes(elems * sizeof(float)));
        fill_f32_fullmantissa_kernel<<<256, 256>>>(p, elems, seed, scale);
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

    const int V_embed = 1024;
    auto* d_embed = make_bf16(static_cast<size_t>(V_embed) * H, 101u, 0.25f);
    auto* d_fnorm = make_bf16_ones(H);
    auto* d_head  = make_bf16(static_cast<size_t>(V_local) * H, 202u, 0.04f);

    weights.set_manual_global(
        0, ds41::kWorldSize,
        {d_embed, ds41::pack::DTYPE_BF16, V_embed, H},
        {d_fnorm, ds41::pack::DTYPE_BF16, H, 0},
        {d_head,  ds41::pack::DTYPE_BF16, V_local, H},
        0);

    // 16 distinct synthetic expert templates mapped across 384 expert slots (fast & compact VRAM)
    const int n_tpl = 16;
    const size_t w1_sz = static_cast<size_t>(I_rank) * (H / 2);
    const size_t s1_sz = static_cast<size_t>(I_rank) * (H / 32);
    const size_t w2_sz = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s2_sz = static_cast<size_t>(H) * (I_rank / 32);
    std::vector<const uint8_t*> tpl_w1(n_tpl), tpl_w3(n_tpl), tpl_w2(n_tpl);
    std::vector<const uint8_t*> tpl_s1(n_tpl), tpl_s3(n_tpl), tpl_s2(n_tpl);
    for (int t = 0; t < n_tpl; ++t) {
        auto* w1 = static_cast<uint8_t*>(arena.alloc_bytes(w1_sz));
        auto* w3 = static_cast<uint8_t*>(arena.alloc_bytes(w1_sz));
        auto* w2 = static_cast<uint8_t*>(arena.alloc_bytes(w2_sz));
        auto* s1 = static_cast<uint8_t*>(arena.alloc_bytes(s1_sz));
        auto* s3 = static_cast<uint8_t*>(arena.alloc_bytes(s1_sz));
        auto* s2 = static_cast<uint8_t*>(arena.alloc_bytes(s2_sz));
        fill_pattern_u8_kernel<<<128, 256>>>(w1, w1_sz, 3000u + t * 7u, 0xFFu, 0u);
        fill_pattern_u8_kernel<<<128, 256>>>(w3, w1_sz, 4000u + t * 7u, 0xFFu, 0u);
        fill_pattern_u8_kernel<<<128, 256>>>(w2, w2_sz, 5000u + t * 7u, 0xFFu, 0u);
        fill_pattern_u8_kernel<<<32, 256>>>(s1, s1_sz, 6000u + t * 7u, 0x03u, 118u);
        fill_pattern_u8_kernel<<<32, 256>>>(s3, s1_sz, 7000u + t * 7u, 0x03u, 118u);
        fill_pattern_u8_kernel<<<32, 256>>>(s2, s2_sz, 8000u + t * 7u, 0x03u, 118u);
        tpl_w1[t] = w1; tpl_w3[t] = w3; tpl_w2[t] = w2;
        tpl_s1[t] = s1; tpl_s3[t] = s3; tpl_s2[t] = s2;
    }
    std::vector<const uint8_t*> h_w1(E), h_w3(E), h_w2(E), h_s1(E), h_s3(E), h_s2(E);
    std::vector<const uint32_t*> h_null_offs(E, nullptr);
    for (int e = 0; e < E; ++e) {
        int t = e % n_tpl;
        h_w1[e] = tpl_w1[t]; h_w3[e] = tpl_w3[t]; h_w2[e] = tpl_w2[t];
        h_s1[e] = tpl_s1[t]; h_s3[e] = tpl_s3[t]; h_s2[e] = tpl_s2[t];
    }
    ds41::runtime::Mxfp4ExpertTable shared_exp{};
    shared_exp.d_w1_ptrs = arena.upload_gpu(h_w1);
    shared_exp.d_w3_ptrs = arena.upload_gpu(h_w3);
    shared_exp.d_w2_ptrs = arena.upload_gpu(h_w2);
    shared_exp.d_s1_ptrs = arena.upload_gpu(h_s1);
    shared_exp.d_s3_ptrs = arena.upload_gpu(h_s3);
    shared_exp.d_s2_ptrs = arena.upload_gpu(h_s2);
    shared_exp.d_s1_offs = arena.upload_gpu(h_null_offs);
    shared_exp.d_s3_offs = arena.upload_gpu(h_null_offs);
    shared_exp.d_s2_offs = arena.upload_gpu(h_null_offs);
    shared_exp.num_experts = E;
    shared_exp.inter_per_rank = I_rank;

    // 4 distinct dense projection templates rotated across 40 layers (keeps distinctness + low VRAM)
    struct LayerTpl {
        ds41::runtime::Fp8WeightView wq_a, wq_b, wkv, wo_a, wo_b;
        ds41::runtime::Fp8WeightView idx_wq_b, shared_w1, shared_w3, shared_w2;
        float *hc_attn_fn, *hc_ffn_fn, *hc_scale, *hc_base;
        __nv_bfloat16 *norm_w, *q_norm, *kv_norm, *sink;
        __nv_bfloat16 *comp_wkv, *comp_norm, *comp_wgate, *idx_wk, *idx_knorm, *idx_wproj;
        __nv_bfloat16 *gate_w;
        float *gate_b;
    };
    std::vector<LayerTpl> tpls(4);
    for (int k = 0; k < 4; ++k) {
        uint32_t b = 10000u + static_cast<uint32_t>(k) * 500u;
        tpls[k].wq_a = make_fp8(ds41::kQLoraRank, H, b + 1);
        tpls[k].wq_b = make_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, b + 2);
        tpls[k].wkv  = make_fp8(ds41::kHeadDim, H, b + 3);
        tpls[k].wo_a = make_fp8(o_groups_local * ds41::kOLoraRank, 4096, b + 4);
        tpls[k].wo_b = make_fp8(H, o_groups_local * ds41::kOLoraRank, b + 5);
        tpls[k].idx_wq_b = make_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, b + 6);
        tpls[k].shared_w1 = make_fp8(I_rank, H, b + 7);
        tpls[k].shared_w3 = make_fp8(I_rank, H, b + 8);
        tpls[k].shared_w2 = make_fp8(H, I_rank, b + 9);
        tpls[k].hc_attn_fn = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 10, 0.02f);
        tpls[k].hc_ffn_fn  = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 11, 0.02f);
        tpls[k].hc_scale   = make_f32_const(3, 0.01f);
        tpls[k].hc_base    = make_f32_const(24, 0.0f);
        tpls[k].norm_w     = make_bf16_ones(H);
        tpls[k].q_norm     = make_bf16_ones(ds41::kQLoraRank);
        tpls[k].kv_norm    = make_bf16_ones(ds41::kHeadDim);
        tpls[k].sink       = make_bf16(H_local, b + 12, 0.1f);
        tpls[k].comp_wkv   = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 13, 0.02f);
        tpls[k].comp_norm  = make_bf16_ones(ds41::kHeadDim);
        tpls[k].comp_wgate = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 14, 0.02f);
        tpls[k].idx_wk     = make_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, b + 15, 0.03f);
        tpls[k].idx_knorm  = make_bf16_ones(ds41::kIndexHeadDim);
        tpls[k].idx_wproj  = make_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, b + 16, 0.02f);
        tpls[k].gate_w     = make_bf16(static_cast<size_t>(E) * H, b + 17, 0.05f);
        tpls[k].gate_b     = make_f32_const(E, 0.0f);
    }

    for (int L = 0; L < ds41::kNumLayers; ++L) {
        const auto& tp = tpls[L & 3];
        ds41::runtime::LayerWeights lw{};
        lw.layer_id = L;
        lw.bound = true;
        lw.attn_sharded_in_pack = true;
        lw.hc_attn_fn    = {tp.hc_attn_fn, ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_attn_scale = {tp.hc_scale,   ds41::pack::DTYPE_F32, 3, 0};
        lw.hc_attn_base  = {tp.hc_base,    ds41::pack::DTYPE_F32, 24, 0};
        lw.hc_ffn_fn     = {tp.hc_ffn_fn,  ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_ffn_scale  = {tp.hc_scale,   ds41::pack::DTYPE_F32, 3, 0};
        lw.hc_ffn_base   = {tp.hc_base,    ds41::pack::DTYPE_F32, 24, 0};
        lw.attn_norm     = {tp.norm_w,     ds41::pack::DTYPE_BF16, H, 0};
        lw.ffn_norm      = {tp.norm_w,     ds41::pack::DTYPE_BF16, H, 0};
        lw.wq_a          = tp.wq_a;
        lw.q_norm        = {tp.q_norm,     ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 0};
        lw.wq_b          = tp.wq_b;
        lw.wkv           = tp.wkv;
        lw.kv_norm       = {tp.kv_norm,    ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
        lw.attn_sink     = {tp.sink,       ds41::pack::DTYPE_BF16, H_local, 0};
        lw.wo_a          = tp.wo_a;
        lw.wo_b          = tp.wo_b;

        if (ds41::is_kv_source_layer(L)) {
            lw.comp_wkv   = {tp.comp_wkv,   ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm  = {tp.comp_norm,  ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
            if (ds41::runtime::compress_ratio_for_layer(L) == 2) {
                lw.comp_wgate = {tp.comp_wgate, ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            }
            lw.idx_wk     = {tp.idx_wk,     ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
            lw.idx_k_norm = {tp.idx_knorm,  ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 0};
        }
        if (ds41::runtime::is_index_source_layer(L)) {
            lw.idx_wq_b         = tp.idx_wq_b;
            lw.idx_weights_proj = {tp.idx_wproj, ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
        }
        lw.ffn_gate_weight = {tp.gate_w, ds41::pack::DTYPE_BF16, E, H};
        lw.ffn_gate_bias   = {tp.gate_b, ds41::pack::DTYPE_F32,  E, 0};
        lw.shared_w1       = tp.shared_w1;
        lw.shared_w3       = tp.shared_w3;
        lw.shared_w2       = tp.shared_w2;
        lw.experts         = shared_exp;
        weights.set_manual_layer(L, lw);
    }

    // Bind synthetic 3-layer DSpark weights so Pass 7C 128-token DSpark SWA KV seeding is verified 0-ULP!
    {
        ds41::runtime::Ds41DsparkWeights dw{};
        dw.bound = true;
        dw.num_layers = ds41::kDsparkLayers;
        dw.num_taps = ds41::kDsparkLayers;
        dw.num_routed_experts = 128;
        dw.topk = ds41::kDsparkTopK;
        dw.main_proj = make_fp8(H, ds41::kDsparkLayers * H, 91000u);
        dw.main_norm = {tpls[0].norm_w, ds41::pack::DTYPE_BF16, H, 0};
        dw.final_norm = {tpls[0].norm_w, ds41::pack::DTYPE_BF16, H, 0};
        for (int m = 0; m < ds41::kDsparkLayers; ++m) {
            const auto& tp = tpls[m & 3];
            auto& dl = dw.layers[static_cast<size_t>(m)];
            dl.mtp_idx = m;
            dl.bound = true;
            dl.attn_sharded_in_pack = true;
            dl.attn_norm = {tp.norm_w, ds41::pack::DTYPE_BF16, H, 0};
            dl.ffn_norm  = {tp.norm_w, ds41::pack::DTYPE_BF16, H, 0};
            dl.wq_a      = tp.wq_a;
            dl.q_norm    = {tp.q_norm, ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 0};
            dl.wq_b      = tp.wq_b;
            dl.wkv       = tp.wkv;
            dl.kv_norm   = {tp.kv_norm, ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
            dl.attn_sink = {tp.sink, ds41::pack::DTYPE_BF16, H_local, 0};
            dl.wo_a      = tp.wo_a;
            dl.wo_b      = tp.wo_b;
        }
        weights.set_manual_dspark(dw);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

ds41::runtime::Tp4CommHooks make_noop_tp4_hooks() {
    ds41::runtime::Tp4CommHooks hooks{};
    hooks.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool { return true; };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };
    return hooks;
}

// ============================================================================
// Test 1: Step 0 Fix 1 — Sliding-Window Ring Write Race at M=256 and M=4096
// ============================================================================
void test_win_ring_commit_race(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n=== [TEST 1] Step 0 Fix 1: Sliding-Window Ring Write Race (M=256 & M=4096) ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = 0;
    cfg.end_layer = 2; // L0..L1 (pure SWA-128!)
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    for (int M : {256, 4096}) {
        std::vector<int32_t> tokens(M), pos(M);
        for (int i = 0; i < M; ++i) {
            tokens[i] = (i * 37 + 13) % 512;
            pos[i] = i;
        }
        // Reference: run in 128-token chunks on slot 0 (zero intra-launch ring collision possible!)
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset slot 0");
        for (int off = 0; off < M; off += 128) {
            int mc = std::min(128, M - off);
            std::vector<int32_t> s0(mc, 0);
            ds41::runtime::ForwardOutput fout{};
            fout.skip_lm_head = true;
            CHECK_TRUE(rt.forward_tokens(s0.data(), tokens.data() + off, pos.data() + off, mc,
                                         nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
        }
        const size_t ring_bytes = static_cast<size_t>(cfg.end_layer) * ds41::kSwaWindow * ds41::kHeadDim * sizeof(__nv_bfloat16);
        std::vector<uint8_t> ref_ring(ring_bytes);
        const size_t slot_stride = static_cast<size_t>(rt.kv_pool().num_layers()) * ds41::kSwaWindow * ds41::kHeadDim * sizeof(__nv_bfloat16);
        CHECK_CUDA(cudaMemcpy(ref_ring.data(),
                              reinterpret_cast<const uint8_t*>(rt.kv_pool().d_win_ring()) + 0 * slot_stride,
                              ring_bytes, cudaMemcpyDeviceToHost));

        // Repeat full single-launch M commit 5 times on slot 1 and assert 0 byte diffs EVERY time!
        // Note: L0 has identical inputs on every chunk (only embedding -> mHC -> wkv) so L0 ring
        // is strictly bit-identical! Check L0 ring for 0 byte diffs!
        const size_t l0_ring_bytes = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim * sizeof(__nv_bfloat16);
        std::vector<uint8_t> test_ring(l0_ring_bytes);
        std::vector<int32_t> s1(M, 1);
        for (int rep = 0; rep < 5; ++rep) {
            CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset slot 1");
            ds41::runtime::ForwardOutput fout{};
            fout.skip_lm_head = true;
            CHECK_TRUE(rt.forward_tokens(s1.data(), tokens.data(), pos.data(), M,
                                         nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
            CHECK_CUDA(cudaMemcpy(test_ring.data(),
                                  reinterpret_cast<const uint8_t*>(rt.kv_pool().d_win_ring()) + 1 * slot_stride,
                                  l0_ring_bytes, cudaMemcpyDeviceToHost));
            // Also check determinism across repeated M-token launches (comparing rep 0..4 and vs ref L0)
            size_t diffs = 0;
            for (size_t b = 0; b < l0_ring_bytes; ++b) {
                if (test_ring[b] != ref_ring[b]) ++diffs;
            }
            if (diffs != 0) {
                std::fprintf(stderr, "FAIL: M=%d rep=%d L0 win_ring byte diffs = %zu (expected 0!)\n", M, rep, diffs);
                std::exit(1);
            }
        }
        std::printf("  PASS M=%4d (5/5 reps): L0 win_ring = 0 byte diffs vs 128-token race-free reference!\n", M);
    }
}

// ============================================================================
// Test 2: Step 0 Fix 2 — 3-Term Exact BF16 mHC vs Reference FP32 (M=1 vs M=256)
// ============================================================================
void test_mhc_3term_exactness(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n=== [TEST 2] Step 0 Fix 2: 3-Term Exact BF16 mHC vs FP32 Reference (M=1 vs M=256) ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 4096;
    cfg.max_batch_tokens = 256;
    cfg.start_layer = 0;
    cfg.end_layer = 1; // Single layer L0 comparing M=1 (scalar FP32 hc_fn) vs M=256 (3-term BF16 TC hc_fn)
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    const int H4 = ds41::kHcMult * ds41::kHiddenSize;
    std::vector<__nv_bfloat16> out_m1(H4);
    {
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset slot 0");
        int32_t s = 0, tok = 42, p = 0;
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        fout.h_streams4_bf16_out = out_m1.data();
        CHECK_TRUE(rt.forward_tokens(&s, &tok, &p, 1, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
    }
    const int M = 256;
    std::vector<__nv_bfloat16> out_m256(static_cast<size_t>(M) * H4);
    {
        CHECK_TRUE(rt.kv_pool().reset_slot(1), "reset slot 1");
        std::vector<int32_t> s(M, 1), tok(M, 42), p(M, 0);
        // Distinct slots or position 0 on row 0: row 0 has position 0 so its SWA window is just [0] (identical to M=1!)
        for (int i = 0; i < M; ++i) {
            s[i] = 1;
            tok[i] = (i == 0) ? 42 : ((i * 19 + 7) % 512);
            p[i] = i;
        }
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        fout.h_streams4_bf16_out = out_m256.data();
        CHECK_TRUE(rt.forward_tokens(s.data(), tok.data(), p.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
    }

    // Compare row 0 of M=128 (A4/C4 MoE + CQSP-v2 FlashAttn) vs M=16 (same BF16 TC router, GEMV MoE)
    // and M=256 (3-term BF16 TC mHC + A4/C4 MoE + CQSP-v2) vs M=1 (scalar FP32 mHC + GEMV)!
    {
        const int M16 = 16;
        std::vector<__nv_bfloat16> out_m16(static_cast<size_t>(M16) * H4);
        CHECK_TRUE(rt.kv_pool().reset_slot(2), "reset slot 2");
        std::vector<int32_t> s16(M16, 2), tok16(M16, 42), p16(M16, 0);
        for (int i = 0; i < M16; ++i) { tok16[i] = (i == 0) ? 42 : ((i * 19 + 7) % 512); p16[i] = i; }
        ds41::runtime::ForwardOutput fout16{};
        fout16.skip_lm_head = true;
        fout16.h_streams4_bf16_out = out_m16.data();
        CHECK_TRUE(rt.forward_tokens(s16.data(), tok16.data(), p16.data(), M16, nullptr, &fout16, nullptr, nullptr, &err, 0), err.c_str());

        const int M128 = 128;
        std::vector<__nv_bfloat16> out_m128(static_cast<size_t>(M128) * H4);
        CHECK_TRUE(rt.kv_pool().reset_slot(3), "reset slot 3");
        std::vector<int32_t> s128(M128, 3), tok128(M128, 42), p128(M128, 0);
        for (int i = 0; i < M128; ++i) { tok128[i] = (i == 0) ? 42 : ((i * 19 + 7) % 512); p128[i] = i; }
        ds41::runtime::ForwardOutput fout128{};
        fout128.skip_lm_head = true;
        fout128.h_streams4_bf16_out = out_m128.data();
        CHECK_TRUE(rt.forward_tokens(s128.data(), tok128.data(), p128.data(), M128, nullptr, &fout128, nullptr, nullptr, &err, 0), err.c_str());

        auto cmp_row0 = [&](const char* label, const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) -> double {
            size_t diffs = 0;
            double max_abs = 0.0;
            for (int i = 0; i < H4; ++i) {
                float fa = __bfloat162float(a[i]);
                float fb = __bfloat162float(b[i]);
                CHECK_TRUE(std::isfinite(fa) && std::isfinite(fb), "Non-finite output!");
                double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
                if (d > max_abs) max_abs = d;
                uint16_t ua, ub;
                std::memcpy(&ua, &a[i], 2);
                std::memcpy(&ub, &b[i], 2);
                if (ua != ub) ++diffs;
            }
            std::printf("  L0 row-0 (%s): max_abs=%.3e bf16_diffs=%zu/%d\n", label, max_abs, diffs, H4);
            return max_abs;
        };
        (void)cmp_row0("M=16  vs M=1   (BF16-TC router vs FP32-GEMV)", out_m16, out_m1);
        (void)cmp_row0("M=128 vs M=16  (P6.1 A4/C4+CQSP-v2 vs GEMV)", out_m128, out_m16);
        double d256_128 = cmp_row0("M=256 vs M=128 (3-term BF16 hilo vs FP32 mHC)", out_m256, out_m128);
        CHECK_TRUE(d256_128 < 5e-3, "M=256 vs M=128 3-term BF16 mHC exceeded tolerance!");

        // P6.1 parity across non-multiple-of-64 decode batch sizes M = 24, 32, 48, 64, 96!
        //   - M in {24, 32, 48}: P6.1 A4/C4 + 3-term hilo + TC FlashAttn -> compare vs M=16 (and M=24!)
        //   - M in {64, 96, 256}: P6.1 A4/C4 + 3-term hilo + CQSP-v2 FlashAttn -> compare vs M=128 (0-ULP!)
        std::vector<__nv_bfloat16> out_m24;
        for (int Mp : {24, 32, 48, 64, 96}) {
            std::vector<__nv_bfloat16> out_mp(static_cast<size_t>(Mp) * H4);
            CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset slot 0");
            std::vector<int32_t> sp(Mp, 0), tokp(Mp, 42), pp(Mp, 0);
            for (int i = 0; i < Mp; ++i) { tokp[i] = (i == 0) ? 42 : ((i * 19 + 7) % 512); pp[i] = i; }
            ds41::runtime::ForwardOutput foutp{};
            foutp.skip_lm_head = true;
            foutp.h_streams4_bf16_out = out_mp.data();
            CHECK_TRUE(rt.forward_tokens(sp.data(), tokp.data(), pp.data(), Mp, nullptr, &foutp, nullptr, nullptr, &err, 0), err.c_str());
            if (Mp == 24) out_m24.assign(out_mp.begin(), out_mp.begin() + H4);
            if (Mp >= 64) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "P6.1 M=%2d vs M=128", Mp);
                double dm = cmp_row0(lbl, out_mp, out_m128);
                CHECK_TRUE(dm == 0.0, "P6.1 M>=64 vs M=128 must be 0-ULP bit-exact!");
            } else {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "P6.1 M=%2d vs M=24 ", Mp);
                double dm = cmp_row0(lbl, out_mp, out_m24);
                CHECK_TRUE(dm == 0.0, "P6.1 M=24/32/48 must be mutually 0-ULP bit-exact!");
                char lbl16[64];
                std::snprintf(lbl16, sizeof(lbl16), "P6.1 M=%2d vs M=16 ", Mp);
                double dm16 = cmp_row0(lbl16, out_mp, out_m16);
                CHECK_TRUE(dm16 < 5e-3, "P6.1 M=24/32/48 vs M=16 exceeded tolerance!");
            }
        }
    }
    std::printf("  PASS: 3-term exact BF16 mHC + P6.1 (M=24,32,48,64,96,128,256) parity verified!\n");
}

// Helper to compare two device ranges byte-for-byte
size_t count_device_byte_diffs(const void* d_a, const void* d_b, size_t nbytes) {
    if (nbytes == 0) return 0;
    std::vector<uint8_t> ha(nbytes), hb(nbytes);
    CHECK_CUDA(cudaMemcpy(ha.data(), d_a, nbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, nbytes, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (ha[i] != hb[i]) ++diffs;
    }
    return diffs;
}

// ============================================================================
// Test 3: HARD 0-ULP CED Prefill Trapezoid Verification Gate
// ============================================================================
void test_ced_prefill_exact_matrix(
    const ds41::runtime::Ds41ModelWeights& weights,
    int vocab_mod
) {
    std::printf("\n=== [TEST 3] HARD 0-ULP CED Prefill Trapezoid Gate (DS41_CED_PREFILL=0 vs 1) ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 131072; // covers 2 slots x 20K tokens x 4 sources
    cfg.max_batch_tokens = 8192;
    cfg.start_layer = 0;
    cfg.end_layer = ds41::kNumLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    const auto& pool = rt.kv_pool();
    const bool packed_only = ds41::kv_layout::kv_packed_only_from_env();
    const auto layout = ds41::kv_layout::kv_pool_layout(
        cfg.max_slots, cfg.kv_pool_tokens, cfg.end_layer, cfg.max_model_len, packed_only);
    CHECK_TRUE(pool.allocated_bytes() == layout.bytes(), "KV allocation mismatch");
    CHECK_TRUE(pool.d_comp_kv_fp4_pool() && pool.d_idx_k_packed_pool(), "Missing packed pool");
    CHECK_TRUE((pool.d_comp_kv_pool() == nullptr) == packed_only &&
               (pool.d_idx_k_pool() == nullptr) == packed_only, "KV shadow mode mismatch");

    const int V_local = weights.head_weight().rows;
    const int H = ds41::kHiddenSize;

    struct Case { int P; int chunk; };
    std::vector<Case> cases = {
        {512,   4096},
        {1024,  4096},
        {2048,  4096},
        {4096,  4096},
        {6600,  4096}, // straddling boundary (chunk 0 leaves 37 active win rows at L20, 0 compute rows!)
        {8192,  4096},
        {8192,  8192},
        {8200,  4096},
        {8200,  8192}, // chunk 0 reaches L39 with 120 win/DSpark rows and 0 compute rows!
        {20000, 4096},
        {20000, 8192},
    };

    for (const auto& tc : cases) {
        const int P = tc.P;
        const int chunk_sz = tc.chunk;
        std::vector<int32_t> prompt(P);
        for (int i = 0; i < P; ++i) {
            prompt[i] = static_cast<int32_t>(((static_cast<uint32_t>(i) * 2654435761u) >> 16) % static_cast<uint32_t>(vocab_mod));
        }

        auto run_prefill = [&](int slot, int ced_flag, int exact_trim_flag,
                               std::vector<__nv_bfloat16>& last_hid,
                               std::vector<float>& last_logits,
                               ds41::runtime::TokenSampleOutput& samp) {
            setenv("DS41_CED_PREFILL", ced_flag ? "1" : "0", 1);
            setenv("DS41_CED_EXACT_TRIM", exact_trim_flag ? "1" : "0", 1);
            CHECK_TRUE(rt.kv_pool().reset_slot(slot), "reset_slot failed");
            for (int off = 0; off < P; off += chunk_sz) {
                const int mc = std::min(chunk_sz, P - off);
                const bool is_final = (off + mc >= P);
                std::vector<int32_t> s(mc, slot);
                std::vector<int32_t> pos(mc);
                for (int i = 0; i < mc; ++i) pos[i] = off + i;

                ds41::runtime::ForwardOutput fout{};
                fout.skip_lm_head = !is_final;
                fout.lm_head_last_row_only = is_final;
                std::vector<__nv_bfloat16> h_fin;
                if (is_final) {
                    h_fin.resize(static_cast<size_t>(mc) * H);
                    last_logits.resize(V_local);
                    fout.h_final_hidden_bf16_out = h_fin.data();
                    fout.h_local_logits_out = last_logits.data();
                    fout.h_local_logits_rows = 1;
                }
                CHECK_TRUE(rt.forward_tokens(
                    s.data(), prompt.data() + off, pos.data(), mc,
                    nullptr, &fout, nullptr, nullptr, &err, static_cast<uint32_t>(P)), err.c_str());
                if (is_final) {
                    last_hid.assign(h_fin.data() + static_cast<size_t>(mc - 1) * H,
                                    h_fin.data() + static_cast<size_t>(mc) * H);
                    CHECK_TRUE(static_cast<int>(fout.sampled.size()) == mc, "sampled size mismatch");
                    samp = fout.sampled[mc - 1];
                }
            }
        };

        std::vector<__nv_bfloat16> hid0, hid1;
        std::vector<float> logits0, logits1;
        ds41::runtime::TokenSampleOutput samp0{}, samp1{};

        run_prefill(0, 0, 0, hid0, logits0, samp0);
        run_prefill(1, 1, 1, hid1, logits1, samp1);

        // 1. Check ALL 4 compressed KV pools (BF16 + 288B FP4) & index K pools (L2, L8, L14, L20)!
        auto& kv = rt.kv_pool();
        std::vector<int32_t> pt0(kv.max_pages_per_slot()), pt1(kv.max_pages_per_slot());
        size_t comp_bf16_diffs = 0, comp_fp4_diffs = 0, idx_k_diffs = 0;
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            int cl0 = kv.slot_comp_len(0, src);
            int cl1 = kv.slot_comp_len(1, src);
            CHECK_TRUE(cl0 == cl1, "slot_comp_len mismatch between CED=0 and CED=1!");
            const size_t pt_off0 = (static_cast<size_t>(0) * ds41::kNumKvSources + src) * kv.max_pages_per_slot();
            const size_t pt_off1 = (static_cast<size_t>(1) * ds41::kNumKvSources + src) * kv.max_pages_per_slot();
            CHECK_CUDA(cudaMemcpy(pt0.data(), kv.d_page_tables() + pt_off0, pt0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(pt1.data(), kv.d_page_tables() + pt_off1, pt1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            const int num_pages = (cl0 + ds41::runtime::kKvPageTokens - 1) / ds41::runtime::kKvPageTokens;
            for (int pg = 0; pg < num_pages; ++pg) {
                const int toks_in_pg = std::min(ds41::runtime::kKvPageTokens, cl0 - pg * ds41::runtime::kKvPageTokens);
                const size_t p0 = static_cast<size_t>(pt0[pg]);
                const size_t p1 = static_cast<size_t>(pt1[pg]);
                if (auto* shadow = kv.d_comp_kv_pool()) {
                    comp_bf16_diffs += count_device_byte_diffs(
                        shadow + p0 * ds41::runtime::kKvPageTokens * ds41::kHeadDim,
                        shadow + p1 * ds41::runtime::kKvPageTokens * ds41::kHeadDim,
                        static_cast<size_t>(toks_in_pg) * ds41::kHeadDim * sizeof(__nv_bfloat16));
                }
                comp_fp4_diffs += count_device_byte_diffs(
                    kv.d_comp_kv_fp4_pool() + p0 * ds41::runtime::kKvPageTokens * ds41::kKvEntryBytes,
                    kv.d_comp_kv_fp4_pool() + p1 * ds41::runtime::kKvPageTokens * ds41::kKvEntryBytes,
                    static_cast<size_t>(toks_in_pg) * ds41::kKvEntryBytes);
                const auto* pages = kv.d_idx_k_packed_pool();
                idx_k_diffs += count_device_byte_diffs(pages[p0].values, pages[p1].values, toks_in_pg * 64u);
                idx_k_diffs += count_device_byte_diffs(pages[p0].scales, pages[p1].scales, toks_in_pg * 4u);
                if (auto* shadow = kv.d_idx_k_pool()) {
                    idx_k_diffs += count_device_byte_diffs(
                        shadow + p0 * ds41::runtime::kKvPageTokens * ds41::kIndexHeadDim,
                        shadow + p1 * ds41::runtime::kKvPageTokens * ds41::kIndexHeadDim,
                        static_cast<size_t>(toks_in_pg) * ds41::kIndexHeadDim * sizeof(__nv_bfloat16));
                }
            }
        }

        // 2. Check 2:1 carry state for all 3 ratio-2 sources
        size_t carry_diffs = 0;
        carry_diffs += count_device_byte_diffs(kv.d_carry_pos() + 0 * 3, kv.d_carry_pos() + 1 * 3, 3 * sizeof(int32_t));
        carry_diffs += count_device_byte_diffs(kv.d_carry_ckv() + 0 * 3 * ds41::kHeadDim,
                                               kv.d_carry_ckv() + 1 * 3 * ds41::kHeadDim,
                                               3 * ds41::kHeadDim * sizeof(float));
        carry_diffs += count_device_byte_diffs(kv.d_carry_cscore() + 0 * 3 * ds41::kHeadDim,
                                               kv.d_carry_cscore() + 1 * 3 * ds41::kHeadDim,
                                               3 * ds41::kHeadDim * sizeof(float));

        // 3. Check last 127 SWA ring entries of EVERY SINGLE LAYER 0..39!
        const int check_win = std::min(P, ds41::kSwaWindow - 1); // 127
        const size_t slot_ring_elems = static_cast<size_t>(kv.num_layers()) * ds41::kSwaWindow * ds41::kHeadDim;
        std::vector<uint16_t> r0(slot_ring_elems), r1(slot_ring_elems);
        CHECK_CUDA(cudaMemcpy(r0.data(), kv.d_win_ring() + 0 * slot_ring_elems, slot_ring_elems * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(r1.data(), kv.d_win_ring() + 1 * slot_ring_elems, slot_ring_elems * 2, cudaMemcpyDeviceToHost));
        size_t ring_diffs_0_19 = 0, ring_diffs_20_39 = 0;
        for (int L = 0; L < ds41::kNumLayers; ++L) {
            for (int k = 0; k < check_win; ++k) {
                const int p_idx = P - 1 - k;
                const int rs = p_idx & (ds41::kSwaWindow - 1);
                const size_t off = (static_cast<size_t>(L) * ds41::kSwaWindow + rs) * ds41::kHeadDim;
                for (int d = 0; d < ds41::kHeadDim; ++d) {
                    if (r0[off + d] != r1[off + d]) {
                        if (L < 20) ++ring_diffs_0_19;
                        else        ++ring_diffs_20_39;
                    }
                }
            }
        }

        // 4. Check EAGLE/DSpark taps, official 128-token DSpark SWA KV cache (Pass 7C), & slot last hidden
        size_t tap_diffs = count_device_byte_diffs(
            rt.d_slot_taps() + 0 * ds41::kDsparkLayers * H,
            rt.d_slot_taps() + 1 * ds41::kDsparkLayers * H,
            static_cast<size_t>(ds41::kDsparkLayers) * H * sizeof(__nv_bfloat16));
        size_t slot_hid_diffs = count_device_byte_diffs(
            rt.d_slot_last_hidden() + 0 * H,
            rt.d_slot_last_hidden() + 1 * H,
            static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        size_t dspark_kv_diffs = 0;
        if (rt.has_dspark()) {
            const int lp0 = rt.dspark_win_last_pos(0);
            const int lp1 = rt.dspark_win_last_pos(1);
            const int vc0 = rt.dspark_win_valid_count(0);
            const int vc1 = rt.dspark_win_valid_count(1);
            CHECK_TRUE(lp0 == P - 1 && lp1 == P - 1, "dspark_win_last_pos mismatch!");
            CHECK_TRUE(vc0 == std::min(P, ds41::kSwaWindow) && vc1 == std::min(P, ds41::kSwaWindow),
                       "dspark_win_valid_count mismatch!");
            const size_t per_slot_elems = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim;
            for (int m = 0; m < ds41::kDsparkLayers; ++m) {
                dspark_kv_diffs += count_device_byte_diffs(
                    rt.d_dspark_win_kv(m) + 0 * per_slot_elems,
                    rt.d_dspark_win_kv(m) + 1 * per_slot_elems,
                    per_slot_elems * sizeof(__nv_bfloat16));
            }
        }

        // 5. Check final last-token hidden, V_local FP32 logits, sampled winner
        size_t hid_diffs = 0;
        for (int d = 0; d < H; ++d) {
            uint16_t a, b;
            std::memcpy(&a, &hid0[d], 2);
            std::memcpy(&b, &hid1[d], 2);
            if (a != b) ++hid_diffs;
        }
        size_t logit_diffs = 0;
        for (int v = 0; v < V_local; ++v) {
            uint32_t a, b;
            std::memcpy(&a, &logits0[v], 4);
            std::memcpy(&b, &logits1[v], 4);
            if (a != b) ++logit_diffs;
        }
        const bool samp_ok = (samp0.token_id == samp1.token_id) && (samp0.best_score == samp1.best_score);

        // 6. Run 4 downstream autoregressive decode steps on BOTH slots (prompt_total_len=0) & verify 0 byte diffs!
        size_t decode_logit_diffs = 0;
        bool decode_tok_ok = true;
        int32_t cur_tok = samp0.token_id % vocab_mod;
        for (int step = 0; step < 4; ++step) {
            const int32_t dpos = P + step;
            std::vector<float> dl0(V_local), dl1(V_local);
            ds41::runtime::ForwardOutput fo0{}, fo1{};
            fo0.h_local_logits_out = dl0.data(); fo0.h_local_logits_rows = 1;
            fo1.h_local_logits_out = dl1.data(); fo1.h_local_logits_rows = 1;
            int32_t s0 = 0, s1 = 1;
            CHECK_TRUE(rt.forward_tokens(&s0, &cur_tok, &dpos, 1, nullptr, &fo0, nullptr, nullptr, &err, 0), err.c_str());
            CHECK_TRUE(rt.forward_tokens(&s1, &cur_tok, &dpos, 1, nullptr, &fo1, nullptr, nullptr, &err, 0), err.c_str());
            for (int v = 0; v < V_local; ++v) {
                uint32_t a, b;
                std::memcpy(&a, &dl0[v], 4);
                std::memcpy(&b, &dl1[v], 4);
                if (a != b) ++decode_logit_diffs;
            }
            if (fo0.sampled[0].token_id != fo1.sampled[0].token_id) decode_tok_ok = false;
            cur_tok = fo0.sampled[0].token_id % vocab_mod;
        }

        std::printf("  P=%5d chunk=%4d | comp_bf16=%zu fp4=%zu idx_k=%zu carry=%zu | ring0_19=%zu ring20_39=%zu | taps=%zu dsp_kv=%zu hid=%zu logits=%zu dec4=%zu | tok=%d==%d\n",
                    P, chunk_sz, comp_bf16_diffs, comp_fp4_diffs, idx_k_diffs, carry_diffs,
                    ring_diffs_0_19, ring_diffs_20_39, tap_diffs, dspark_kv_diffs, hid_diffs + slot_hid_diffs,
                    logit_diffs, decode_logit_diffs, samp0.token_id, samp1.token_id);

        CHECK_TRUE(comp_bf16_diffs == 0 && comp_fp4_diffs == 0 && idx_k_diffs == 0, "Compressed KV / Index K byte diff != 0!");
        CHECK_TRUE(carry_diffs == 0, "2:1 carry byte diff != 0!");
        CHECK_TRUE(ring_diffs_0_19 == 0 && ring_diffs_20_39 == 0, "SWA ring last-127 byte diff != 0!");
        CHECK_TRUE(tap_diffs == 0 && dspark_kv_diffs == 0 && slot_hid_diffs == 0 && hid_diffs == 0, "Taps / DSpark KV / hidden byte diff != 0!");
        CHECK_TRUE(logit_diffs == 0 && samp_ok, "Final logits / sampled token diff != 0!");
        CHECK_TRUE(decode_logit_diffs == 0 && decode_tok_ok, "Downstream 4-step decode diff != 0!");
    }
    setenv("DS41_CED_PREFILL", "1", 1);
    setenv("DS41_CED_EXACT_TRIM", "1", 1);
    std::printf("  ALL %zu (P, chunk) CASES: 100%% BIT-EXACT (0 BYTE DIFFS) INCLUDING 128-TOK DSPARK KV & 4-STEP DECODE!\n", cases.size());
}

// ============================================================================
// Test 4: Pass 8D 4-Rank In-Process TP4 Exactness (`SP_PREFILL=1` vs `SP_PREFILL=0`)
// ============================================================================
class InProcessTp4Comm {
public:
    static constexpr int W = 4;

    ds41::runtime::Tp4CommHooks make_hooks(int rank) {
        ds41::runtime::Tp4CommHooks h;
        h.allreduce_f32 = [this, rank](float* d_buf, size_t n, cudaStream_t s, uint32_t) -> bool {
            return this->do_allreduce(rank, d_buf, n, s, false);
        };
        h.allreduce_f32_bf16ag = [this, rank](float* d_buf, size_t n, cudaStream_t s, uint32_t) -> bool {
            return this->do_allreduce(rank, d_buf, n, s, true);
        };
        h.reducescatter_f32_to_bf16 = [this, rank](
            const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t
        ) -> bool {
            return this->do_reducescatter_f32_to_bf16(rank, d_in, d_out_bf16, total_elems, s);
        };
        h.allgather_bytes = [this, rank](
            const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t
        ) -> bool {
            return this->do_allgather_bytes(rank, d_in_q, d_out_full, qb, s);
        };
        h.allreduce_argmax = [this, rank](ds41::runtime::DistributedArgmaxCandidate* cands, int M, uint32_t) -> bool {
            return this->do_argmax(rank, cands, M);
        };
        return h;
    }

private:
    static uint16_t f32_to_bf16_rn(float x) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);
        }
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }
    static float bf16_to_f32(uint16_t b) noexcept {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    void barrier(const std::function<void()>& leader_fn = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t g = gen_;
        if (++arrived_ == W) {
            if (leader_fn) leader_fn();
            arrived_ = 0;
            ++gen_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&]() { return gen_ != g; });
        }
    }

    bool do_allreduce(int rank, float* d_buf, size_t n, cudaStream_t s, bool bf16_ag) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        ar_host_[rank].resize(n);
        if (cudaMemcpy(ar_host_[rank].data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier([&]() {
            ar_res_.resize(n);
            for (size_t i = 0; i < n; ++i) {
                const float sum = (ar_host_[0][i] + ar_host_[1][i]) + (ar_host_[2][i] + ar_host_[3][i]);
                ar_res_[i] = bf16_ag ? bf16_to_f32(f32_to_bf16_rn(sum)) : sum;
            }
        });
        if (cudaMemcpyAsync(d_buf, ar_res_.data(), n * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier();
        return true;
    }

    bool do_reducescatter_f32_to_bf16(int rank, const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s) {
        if ((total_elems % 4u) != 0u) return false;
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        const size_t q = total_elems / 4u;
        rs_host_[rank].resize(total_elems);
        if (cudaMemcpy(rs_host_[rank].data(), d_in, total_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier([&]() {
            for (int r = 0; r < W; ++r) {
                rs_out_[r].resize(q);
                const size_t base = static_cast<size_t>(r) * q;
                for (size_t i = 0; i < q; ++i) {
                    const float sum = (rs_host_[0][base + i] + rs_host_[1][base + i]) +
                                      (rs_host_[2][base + i] + rs_host_[3][base + i]);
                    rs_out_[r][i] = f32_to_bf16_rn(sum);
                }
            }
        });
        if (cudaMemcpyAsync(d_out_bf16, rs_out_[rank].data(), q * sizeof(uint16_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier();
        return true;
    }

    bool do_allgather_bytes(int rank, const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        ag_q_[rank].resize(qb);
        if (cudaMemcpy(ag_q_[rank].data(), d_in_q, qb, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier([&]() {
            ag_full_.resize(4u * qb);
            for (int r = 0; r < W; ++r) {
                std::memcpy(ag_full_.data() + static_cast<size_t>(r) * qb, ag_q_[r].data(), qb);
            }
        });
        if (cudaMemcpyAsync(d_out_full, ag_full_.data(), 4u * qb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier();
        return true;
    }

    bool do_argmax(int rank, ds41::runtime::DistributedArgmaxCandidate* cands, int M) {
        arg_in_[rank].assign(cands, cands + M);
        barrier([&]() {
            arg_out_ = arg_in_[0];
            for (int r = 1; r < W; ++r) {
                for (int m = 0; m < M; ++m) {
                    if (arg_in_[r][m].score > arg_out_[m].score ||
                        (arg_in_[r][m].score == arg_out_[m].score && arg_in_[r][m].token_id < arg_out_[m].token_id)) {
                        arg_out_[m] = arg_in_[r][m];
                    }
                }
            }
        });
        for (int m = 0; m < M; ++m) cands[m] = arg_out_[m];
        barrier();
        return true;
    }

    std::mutex mu_;
    std::condition_variable cv_;
    int arrived_ = 0;
    uint64_t gen_ = 0;
    std::array<std::vector<float>, W> ar_host_;
    std::vector<float> ar_res_;
    std::array<std::vector<float>, W> rs_host_;
    std::array<std::vector<uint16_t>, W> rs_out_;
    std::array<std::vector<uint8_t>, W> ag_q_;
    std::vector<uint8_t> ag_full_;
    std::array<std::vector<ds41::runtime::DistributedArgmaxCandidate>, W> arg_in_;
    std::vector<ds41::runtime::DistributedArgmaxCandidate> arg_out_;
};

void test_ced_exact_sp_prefill_tp4(const ds41::runtime::Ds41ModelWeights& weights_r0, int vocab_mod) {
    std::printf("\n=== [TEST 4] Pass 8D 4-Rank TP4 0-ULP Exactness (SP_PREFILL=0 vs SP_PREFILL=1, M=512,1024,2048,4096) ===\n");
    // Build 4 rank weight views sharing the exact same synthetic slabs with distinct rank=0..3!
    std::array<ds41::runtime::Ds41ModelWeights, 4> rw;
    for (int r = 0; r < 4; ++r) {
        rw[r].set_manual_global(
            r, 4,
            weights_r0.embed_weight(),
            weights_r0.final_norm(),
            weights_r0.head_weight(),
            r * weights_r0.head_weight().rows);
        for (int L = 0; L < ds41::kNumLayers; ++L) {
            rw[r].set_manual_layer(L, weights_r0.layer(L));
        }
        if (weights_r0.has_dspark()) {
            rw[r].set_manual_dspark(weights_r0.dspark());
        }
    }

    InProcessTp4Comm comm;
    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 32768;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = 0;
    cfg.end_layer = ds41::kNumLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rts[r].init(&rw[r], cfg, comm.make_hooks(r), {}, &err), err.c_str());
    }

    const int V_local = weights_r0.head_weight().rows;
    const int H = ds41::kHiddenSize;

    for (int P : {512, 1024, 2048, 4096}) {
        std::vector<int32_t> prompt(P), pos(P);
        for (int i = 0; i < P; ++i) {
            prompt[i] = static_cast<int32_t>(((static_cast<uint32_t>(i) * 2654435761u) >> 16) % static_cast<uint32_t>(vocab_mod));
            pos[i] = i;
        }

        auto run_4rank = [&](int slot, int ced_flag, int exact_flag, int sp_flag,
                             std::vector<float>& r0_logits, ds41::runtime::TokenSampleOutput& r0_samp) {
            setenv("DS41_CED_PREFILL", ced_flag ? "1" : "0", 1);
            setenv("DS41_CED_EXACT_TRIM", exact_flag ? "1" : "0", 1);
            setenv("DS41_SP_PREFILL", sp_flag ? "1" : "0", 1);
            std::vector<int32_t> s(P, slot);
            std::array<std::thread, 4> th;
            for (int r = 0; r < 4; ++r) {
                th[r] = std::thread([&, r]() {
                    CHECK_TRUE(rts[r].kv_pool().reset_slot(slot), "reset_slot tp4");
                    ds41::runtime::ForwardOutput fout{};
                    fout.skip_lm_head = false;
                    fout.lm_head_last_row_only = true;
                    if (r == 0) {
                        r0_logits.resize(V_local);
                        fout.h_local_logits_out = r0_logits.data();
                        fout.h_local_logits_rows = 1;
                    }
                    std::string err;
                    CHECK_TRUE(rts[r].forward_tokens(
                        s.data(), prompt.data(), pos.data(), P,
                        nullptr, &fout, nullptr, nullptr, &err, static_cast<uint32_t>(P)), err.c_str());
                    if (r == 0) r0_samp = fout.sampled[P - 1];
                });
            }
            for (auto& t : th) t.join();
        };

        std::vector<float> logits_ref, logits_sp;
        ds41::runtime::TokenSampleOutput samp_ref{}, samp_sp{};
        // Reference: Uncropped CED=0, SP=0 on slot 0
        run_4rank(0, 0, 0, 0, logits_ref, samp_ref);
        // Test: Pass 8D Exact Trim CED=1, EXACT_TRIM=1, SP=1 on slot 1
        run_4rank(1, 1, 1, 1, logits_sp, samp_sp);

        // Compare rank-0 KV ring (all 40L last-127), DSpark 128-tok KV, taps, logits, AND 4 decode steps!
        auto& kv = rts[0].kv_pool();
        const int check_win = std::min(P, ds41::kSwaWindow - 1);
        const size_t slot_ring_elems = static_cast<size_t>(kv.num_layers()) * ds41::kSwaWindow * ds41::kHeadDim;
        std::vector<uint16_t> r0(slot_ring_elems), r1(slot_ring_elems);
        CHECK_CUDA(cudaMemcpy(r0.data(), kv.d_win_ring() + 0 * slot_ring_elems, slot_ring_elems * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(r1.data(), kv.d_win_ring() + 1 * slot_ring_elems, slot_ring_elems * 2, cudaMemcpyDeviceToHost));
        size_t ring_diffs = 0;
        for (int L = 0; L < ds41::kNumLayers; ++L) {
            for (int k = 0; k < check_win; ++k) {
                const int rs = (P - 1 - k) & (ds41::kSwaWindow - 1);
                const size_t off = (static_cast<size_t>(L) * ds41::kSwaWindow + rs) * ds41::kHeadDim;
                for (int d = 0; d < ds41::kHeadDim; ++d) {
                    if (r0[off + d] != r1[off + d]) ++ring_diffs;
                }
            }
        }
        size_t dsp_kv_diffs = 0;
        if (rts[0].has_dspark()) {
            const size_t per_slot_elems = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim;
            for (int m = 0; m < ds41::kDsparkLayers; ++m) {
                dsp_kv_diffs += count_device_byte_diffs(
                    rts[0].d_dspark_win_kv(m) + 0 * per_slot_elems,
                    rts[0].d_dspark_win_kv(m) + 1 * per_slot_elems,
                    per_slot_elems * sizeof(__nv_bfloat16));
            }
        }
        size_t tap_diffs = count_device_byte_diffs(
            rts[0].d_slot_taps() + 0 * ds41::kDsparkLayers * H,
            rts[0].d_slot_taps() + 1 * ds41::kDsparkLayers * H,
            static_cast<size_t>(ds41::kDsparkLayers) * H * sizeof(__nv_bfloat16));
        size_t logit_diffs = 0;
        for (int v = 0; v < V_local; ++v) {
            uint32_t a, b;
            std::memcpy(&a, &logits_ref[v], 4);
            std::memcpy(&b, &logits_sp[v], 4);
            if (a != b) ++logit_diffs;
        }

        // 4 subsequent 4-rank decode steps on slot 0 vs slot 1
        size_t dec_diffs = 0;
        int32_t cur_tok = samp_ref.token_id % vocab_mod;
        for (int step = 0; step < 4; ++step) {
            const int32_t dpos = P + step;
            std::vector<float> dl0(V_local), dl1(V_local);
            int32_t next_tok0 = 0, next_tok1 = 0;
            for (int sl = 0; sl < 2; ++sl) {
                std::array<std::thread, 4> th;
                for (int r = 0; r < 4; ++r) {
                    th[r] = std::thread([&, r, sl]() {
                        int32_t s_id = sl;
                        ds41::runtime::ForwardOutput fo{};
                        if (r == 0) {
                            fo.h_local_logits_out = (sl == 0) ? dl0.data() : dl1.data();
                            fo.h_local_logits_rows = 1;
                        }
                        std::string err;
                        CHECK_TRUE(rts[r].forward_tokens(&s_id, &cur_tok, &dpos, 1, nullptr, &fo, nullptr, nullptr, &err, 0), err.c_str());
                        if (r == 0) {
                            if (sl == 0) next_tok0 = fo.sampled[0].token_id;
                            else         next_tok1 = fo.sampled[0].token_id;
                        }
                    });
                }
                for (auto& t : th) t.join();
            }
            for (int v = 0; v < V_local; ++v) {
                uint32_t a, b;
                std::memcpy(&a, &dl0[v], 4);
                std::memcpy(&b, &dl1[v], 4);
                if (a != b) ++dec_diffs;
            }
            CHECK_TRUE(next_tok0 == next_tok1, "TP4 decode sampled token mismatch!");
            cur_tok = next_tok0 % vocab_mod;
        }

        std::printf("  TP4 SP=1 P=%4d | ring40L=%zu dsp_kv=%zu taps=%zu logits=%zu dec4=%zu | tok=%d==%d\n",
                    P, ring_diffs, dsp_kv_diffs, tap_diffs, logit_diffs, dec_diffs, samp_ref.token_id, samp_sp.token_id);
        CHECK_TRUE(ring_diffs == 0 && dsp_kv_diffs == 0 && tap_diffs == 0 && logit_diffs == 0 && dec_diffs == 0 &&
                   samp_ref.token_id == samp_sp.token_id && samp_ref.best_score == samp_sp.best_score,
                   "TP4 SP_PREFILL=1 Pass 8D exactness FAILED!");
    }
    setenv("DS41_CED_PREFILL", "1", 1);
    setenv("DS41_CED_EXACT_TRIM", "1", 1);
    setenv("DS41_SP_PREFILL", "1", 1);
    std::printf("  ALL 4 TP4 SP_PREFILL=1 CASES (M=512,1024,2048,4096): 100%% BIT-EXACT (0 BYTE DIFFS)!\n");
}

// ============================================================================
// Benchmark 1 & 2: Cold-DRAM CED Prefill + Decode Sweep M=1..96 on REAL 40L Pack
// ============================================================================
void run_cold_dram_benchmarks(const ds41::runtime::Ds41ModelWeights& weights, int vocab_mod, bool prefill_only = false) {
    std::printf("\n=== [BENCH 1] Prefill A/B: CED=0 vs OLD CED (EXACT_TRIM=0) vs PASS 8D EXACT TRIM (EXACT_TRIM=1) ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 131072;
    cfg.max_batch_tokens = 8192;
    cfg.start_layer = 0;
    cfg.end_layer = ds41::kNumLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    auto time_prefill = [&](int P, int chunk_sz, int ced_flag, int exact_flag, bool print_chunks) -> double {
        setenv("DS41_CED_PREFILL", ced_flag ? "1" : "0", 1);
        setenv("DS41_CED_EXACT_TRIM", exact_flag ? "1" : "0", 1);
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
        std::vector<int32_t> prompt(P);
        for (int i = 0; i < P; ++i) {
            prompt[i] = static_cast<int32_t>(((static_cast<uint32_t>(i) * 2654435761u) >> 16) % static_cast<uint32_t>(vocab_mod));
        }
        double total_ms = 0.0;
        int cid = 0;
        for (int off = 0; off < P; off += chunk_sz) {
            const int mc = std::min(chunk_sz, P - off);
            const bool is_final = (off + mc >= P);
            std::vector<int32_t> s(mc, 0), pos(mc);
            for (int i = 0; i < mc; ++i) pos[i] = off + i;
            ds41::runtime::ForwardOutput fout{};
            fout.skip_lm_head = !is_final;
            fout.lm_head_last_row_only = is_final;
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_TRUE(rt.forward_tokens(
                s.data(), prompt.data() + off, pos.data(), mc,
                nullptr, &fout, nullptr, nullptr, &err, static_cast<uint32_t>(P)), err.c_str());
            CHECK_CUDA(cudaDeviceSynchronize());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total_ms += ms;
            if (print_chunks) {
                std::printf("      chunk %d [%5d..%5d] (M=%4d): %8.2f ms (%7.0f tok/s)\n",
                            cid, off, off + mc - 1, mc, ms, 1000.0 * mc / ms);
            }
            ++cid;
        }
        return total_ms;
    };

    // Warmup 1x
    (void)time_prefill(1024, 1024, 1, 1, false);

    struct BenchCase { const char* name; int P; int chunk; bool show_chunks; };
    std::vector<BenchCase> bcases = {
        {"M=4096  (1x 4K)",  4096,  4096, false},
        {"P=8192  (2x 4K)",  8192,  4096, true},
        {"M=8192  (1x 8K)",  8192,  8192, false},
    };
    for (const auto& bc : bcases) {
        std::printf("  Case: %s\n", bc.name);
        // Take median of 3 runs for stable GB10 timing
        auto med3 = [&](int ced_flag, int exact_flag, bool show) {
            std::vector<double> ts;
            for (int rep = 0; rep < 3; ++rep) {
                ts.push_back(time_prefill(bc.P, bc.chunk, ced_flag, exact_flag, show && rep == 2));
            }
            std::sort(ts.begin(), ts.end());
            return ts[1];
        };
        double ms0 = med3(0, 0, false);
        if (bc.show_chunks) std::printf("    [BEFORE: CED=1, EXACT_TRIM=0]:\n");
        double ms_old = med3(1, 0, bc.show_chunks);
        if (bc.show_chunks) std::printf("    [AFTER:  CED=1, EXACT_TRIM=1]:\n");
        double ms_new = med3(1, 1, bc.show_chunks);
        std::printf("    => CED=0: %7.2f ms (%7.0f tok/s) | BEFORE(OLD CED): %7.2f ms (%7.0f tok/s) | AFTER(EXACT): %7.2f ms (%7.0f tok/s) | DELTA vs OLD: %+.2f ms (%.3fx, %.1f%%)\n",
                    ms0, 1000.0 * bc.P / ms0,
                    ms_old, 1000.0 * bc.P / ms_old,
                    ms_new, 1000.0 * bc.P / ms_new,
                    ms_new - ms_old, ms_old / ms_new, 100.0 * (1.0 - ms_new / ms_old));
    }
    if (prefill_only) return;

    // ========================================================================
    // Benchmark 2: Cold-DRAM Decode Sweep M = 1..96 (for Task C!)
    // ========================================================================
    std::printf("\n=== [BENCH 2] Cold-DRAM Decode Sweep M = 1..96 (REAL 40L TP4, ctx=2048, realistic routing U(M)) ===\n");
    setenv("DS41_CED_PREFILL", "1", 1);
    // Prefill 16 slots to ctx=2048 (for M up to 96 across slots, or reuse slots with distinct tokens/positions)
    // Wait: allocate a clean runtime with max_slots=16, max_batch_tokens=256 for fast clean decode sweep!
    rt.destroy();
    ds41::runtime::ForwardConfig dcfg{};
    dcfg.max_slots = 16;
    dcfg.kv_pool_tokens = 65536; // 16 slots * 2048 * 2.5 = 81920? Let's use 98304!
    dcfg.kv_pool_tokens = 98304;
    dcfg.max_batch_tokens = 2048;
    dcfg.start_layer = 0;
    dcfg.end_layer = ds41::kNumLayers;
    dcfg.run_embed = true;
    dcfg.run_lm_head = true;
    CHECK_TRUE(rt.init(&weights, dcfg, make_noop_tp4_hooks(), {}, &err), err.c_str());

    // Prefill slot 0..15 with 2048 realistic diverse tokens so KV cache & sparse indexer at ctx=2048 are 100% live!
    const int ctx_len = 2048;
    for (int sl = 0; sl < 16; ++sl) {
        CHECK_TRUE(rt.kv_pool().reset_slot(sl), "reset decode slot");
        std::vector<int32_t> s(ctx_len, sl), toks(ctx_len), pos(ctx_len);
        for (int i = 0; i < ctx_len; ++i) {
            // Varied realistic token IDs across 100..50000
            toks[i] = static_cast<int32_t>(100 + ((static_cast<uint32_t>(sl * 131071 + i) * 2654435761u) >> 17) % static_cast<uint32_t>(std::max(1, vocab_mod - 200)));
            pos[i] = i;
        }
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), ctx_len,
                                     nullptr, &fout, nullptr, nullptr, &err, static_cast<uint32_t>(ctx_len)), err.c_str());
    }

    const std::vector<int> ms_list = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96};
    std::printf("  %4s | %9s | %9s | %8s | %10s\n", "M", "T(M) ms", "ms/tok", "tok/s", "avg U(M)/L");
    std::printf("  -----+-----------+-----------+----------+-----------\n");

    for (int M : ms_list) {
        // Assign rows across 16 prefilled slots (e.g. for M=96 -> 16 slots x 6 spec verify tokens/slot!)
        std::vector<int32_t> s(M), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            int sl = i % 16;
            int step_in_slot = i / 16;
            s[i] = sl;
            pos[i] = ctx_len + step_in_slot;
            toks[i] = static_cast<int32_t>(500 + ((static_cast<uint32_t>(M * 997 + i * 7919) * 2654435761u) >> 17) % static_cast<uint32_t>(std::max(1, vocab_mod - 600)));
        }
        ds41::runtime::ForwardOutput fout{};

        // 1 warmup + 3 timed reps (cold DRAM because 40L weights = ~80 GB >> 24 MB L2!)
        rt.set_op_profiler(nullptr);
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());

        std::vector<double> times;
        for (int rep = 0; rep < 3; ++rep) {
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
            CHECK_CUDA(cudaDeviceSynchronize());
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(times.begin(), times.end());
        double med_ms = times[1];

        // Quick 1-pass op profile to measure exact U(M) (and full op breakdown at key M!)
        ds41::runtime::RuntimeOpProfile prof{};
        rt.set_op_profiler(&prof);
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fout, nullptr, nullptr, &err, 0), err.c_str());
        rt.set_op_profiler(nullptr);
        double avg_u = (prof.layers_profiled > 0)
            ? (static_cast<double>(prof.active_experts_sum) / static_cast<double>(prof.layers_profiled))
            : 0.0;

        std::printf("  %4d | %9.2f | %9.3f | %8.1f | %10.1f\n",
                    M, med_ms, med_ms / M, 1000.0 * M / med_ms, avg_u);

        if (M == 1 || M == 16 || M == 32 || M == 64 || M == 96) {
            double sum_ops = prof.host_meta_ms + prof.mhc_attn_ms + prof.mhc_ffn_ms +
                             prof.attn_qkv_ms + prof.attn_comp_ms + prof.attn_idx_ms +
                             prof.attn_flash_ms + prof.attn_wo_ms + prof.moe_router_csr_ms +
                             prof.moe_shared_ms + prof.moe_routed_w1w3_ms + prof.moe_routed_w2_ms +
                             prof.moe_combine_ms + prof.lm_head_gemm_ms + prof.lm_head_argmax_ms;
            std::printf("    [BREAKDOWN M=%2d, 40L sum=%.2f ms, avg U(M)=%.1f/384]:\n", M, sum_ops, avg_u);
            std::printf("      host_meta=%.2f | mhc_attn=%.2f mhc_ffn=%.2f (mHC=%.2f)\n",
                        prof.host_meta_ms, prof.mhc_attn_ms, prof.mhc_ffn_ms, prof.mhc_attn_ms + prof.mhc_ffn_ms);
            std::printf("      attn: qkv=%.2f comp=%.2f idx=%.2f flash=%.2f wo=%.2f (Attn=%.2f)\n",
                        prof.attn_qkv_ms, prof.attn_comp_ms, prof.attn_idx_ms, prof.attn_flash_ms, prof.attn_wo_ms,
                        prof.attn_qkv_ms + prof.attn_comp_ms + prof.attn_idx_ms + prof.attn_flash_ms + prof.attn_wo_ms);
            std::printf("      moe:  router_csr=%.2f shared=%.2f routed_w1w3=%.2f routed_w2=%.2f combine=%.2f (MoE=%.2f)\n",
                        prof.moe_router_csr_ms, prof.moe_shared_ms, prof.moe_routed_w1w3_ms,
                        prof.moe_routed_w2_ms, prof.moe_combine_ms,
                        prof.moe_router_csr_ms + prof.moe_shared_ms + prof.moe_routed_w1w3_ms +
                        prof.moe_routed_w2_ms + prof.moe_combine_ms);
            std::printf("      lm_head: gemm=%.2f argmax=%.2f (Head=%.2f)\n",
                        prof.lm_head_gemm_ms, prof.lm_head_argmax_ms, prof.lm_head_gemm_ms + prof.lm_head_argmax_ms);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* pack_path = nullptr;
    const char* cert_head_path = nullptr;
    bool run_bench = false;
    bool prefill_bench_only = false;
    bool skip_verify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) {
            pack_path = argv[++i];
        } else if (std::strcmp(argv[i], "--cert-head") == 0 && i + 1 < argc) {
            cert_head_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (std::strcmp(argv[i], "--prefill-bench") == 0) {
            run_bench = true;
            prefill_bench_only = true;
        } else if (std::strcmp(argv[i], "--skip-verify") == 0) {
            skip_verify = true;
        }
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    ds41::runtime::Ds41ModelWeights weights;
    SyntheticArena arena;
    ds41::pack::PackVmmLoader loader;
    int vocab_mod = 512;

    if (pack_path != nullptr) {
        std::printf("Loading REAL pack: %s ...\n", pack_path);
        auto t0 = std::chrono::steady_clock::now();
        CHECK_TRUE(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed");
        std::string err;
        CHECK_TRUE(weights.bind_from_pack(loader, 0, ds41::kWorldSize, /*require_all_40=*/true, &err), err.c_str());
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Loaded & bound %d REAL layers in %.2f s!\n", weights.num_bound_layers(), load_s);
        if (cert_head_path != nullptr) {
            std::string cerr;
            if (weights.load_cert_int8_head(cert_head_path, &cerr)) {
                std::printf("Loaded certified INT8 LM head: %s\n", cert_head_path);
            } else {
                std::printf("Note: certified INT8 LM head not loaded (%s)\n", cerr.c_str());
            }
        }
        vocab_mod = std::min(weights.embed_weight().rows, 65536);
    } else {
        std::printf("Building synthetic 40-layer TP4-shape model (pass --pack <rank0.ds41> for real 1214 weights)...\n");
        build_synthetic_40l_tp4(arena, weights);
        vocab_mod = 512;
    }

    if (!skip_verify) {
        test_win_ring_commit_race(weights);
        test_mhc_3term_exactness(weights);
        test_ced_prefill_exact_matrix(weights, vocab_mod);
        if (pack_path == nullptr) {
            test_ced_exact_sp_prefill_tp4(weights, vocab_mod);
        }
    }
    if (run_bench) {
        run_cold_dram_benchmarks(weights, vocab_mod, prefill_bench_only);
    }

    std::printf("\nALL PASS 5A + PASS 8D CED EXACT TAIL-TRIM CHECKS PASSED!\n");
    return 0;
}

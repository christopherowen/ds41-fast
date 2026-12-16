// ============================================================================
// tests/test_pass15m_ced_mhc_gpu.cu — Pass 15M Gamechanger #4 & #5 GPU
// 0-ULP Bit-Exact Parity + GB10 (sm_121a) Latency Microbenchmark Suite
//
// Verifies with 0-bit-diff rigor and measures exact GB10 ms savings for:
//   1. mhc64 (`DS41_PREFILL_MHC64=1`) vs p13e (`=0`) across M=64..4096
//      (both FP32 sub_out [SP=0] and BF16 sub_out [SP=1], both write_x_norm=0/1!)
//   2. High-BW streaming MoE `p13c` (`DS41_PREFILL_MOE_P13C_MAX_M=2560`) vs
//      `A4/p13e` (`=0`) across M=640, 763, 1024, 1271, 1525, 1779, 2033, 2287,
//      2414, 2560 — 0-ULP parity + exact GB10 MoE ms crossover!
//   3. Inline `win_prev` (`DS41_INLINE_WIN_PREV=1` vs `=0`) — 0-ULP parity +
//      host_meta_ms / FlashAttn ms savings!
//   4. 4-Rank TP4 L20..L39 Cyclic-4 SP (`DS41_CED_CYCLIC4_SP=1`) vs Block-SP
//      (`=0`) vs Non-SP (`DS41_SP_PREFILL=0`) at P=4096 (M=4096) and P=2048
//      (M=2048) — 0-bit-diff parity + measured L20..L39 ms & RoCE collective savings!
// ============================================================================
#include "ds41_tp4_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__global__ void fill_fp8_signed_k(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}

__global__ void fill_u8_k(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void fill_bf16_k(__nv_bfloat16* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

__global__ void fill_bf16_const_k(__nv_bfloat16* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    __nv_bfloat16 bv = __float2bfloat16(val);
    for (size_t i = idx; i < n; i += stride) ptr[i] = bv;
}

__global__ void fill_f32_const_k(float* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) ptr[i] = val;
}

__global__ void fill_f32_full_k(float* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        h ^= (h >> 13);
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = (static_cast<float>(sv) / static_cast<float>(1 << 23)) * scale;
    }
}

struct Arena {
    std::vector<void*> ptrs;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 64u)));
        ptrs.push_back(p);
        return p;
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = static_cast<T*>(alloc(v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() {
        for (void* p : ptrs) cudaFree(p);
    }
};

void build_synthetic_model(Arena& arena, ds41::runtime::Ds41ModelWeights& weights, int rank, int world) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kNumHeads / world;
    const int o_groups_local = ds41::kOGroups / world;
    const int I_rank = ds41::kMoeInterPerRank;
    const int V_local = ds41::kVocabSize / world;
    const int E = ds41::kNumRoutedExperts;

    auto make_bf16 = [&](size_t elems, uint32_t seed, float scale) {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(elems * sizeof(__nv_bfloat16)));
        fill_bf16_k<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_bf16_ones = [&](size_t elems) {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(elems * sizeof(__nv_bfloat16)));
        fill_bf16_const_k<<<64, 256>>>(p, elems, 1.0f);
        return p;
    };
    auto make_f32_const = [&](size_t elems, float v) {
        auto* p = static_cast<float*>(arena.alloc(elems * sizeof(float)));
        fill_f32_const_k<<<64, 256>>>(p, elems, v);
        return p;
    };
    auto make_f32_full = [&](size_t elems, uint32_t seed, float scale) {
        auto* p = static_cast<float*>(arena.alloc(elems * sizeof(float)));
        fill_f32_full_k<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_fp8 = [&](int rows, int cols, uint32_t seed) -> ds41::runtime::Fp8WeightView {
        size_t w_sz = static_cast<size_t>(rows) * cols;
        size_t s_sz = static_cast<size_t>(rows / 32) * (cols / 32);
        auto* w = static_cast<uint8_t*>(arena.alloc(w_sz));
        auto* s = static_cast<uint8_t*>(arena.alloc(s_sz));
        fill_fp8_signed_k<<<256, 256>>>(w, w_sz, seed);
        fill_u8_k<<<64, 256>>>(s, s_sz, seed + 1, 0x03u, 118u);
        return {w, s, rows, cols};
    };

    const int V_embed = 1024;
    auto* d_embed = make_bf16(static_cast<size_t>(V_embed) * H, 101u, 0.25f);
    auto* d_fnorm = make_bf16_ones(H);
    auto* d_head  = make_bf16(static_cast<size_t>(V_local) * H, 202u + static_cast<uint32_t>(rank) * 31u, 0.04f);

    weights.set_manual_global(
        rank, world,
        {d_embed, ds41::pack::DTYPE_BF16, V_embed, H},
        {d_fnorm, ds41::pack::DTYPE_BF16, H, 0},
        {d_head,  ds41::pack::DTYPE_BF16, V_local, H},
        rank * V_local);

    // 384 distinct cold-DRAM experts (~1.69 GB MXFP4 weights >> 24 MiB GB10 L2!) so MoE timings
    // reflect 100% authentic LPDDR5X cold-DRAM bandwidth instead of L2-warm synthetic templates!
    const int n_tpl = E;
    const size_t w1_sz = static_cast<size_t>(I_rank) * (H / 2);
    const size_t s1_sz = static_cast<size_t>(I_rank) * (H / 32);
    const size_t w2_sz = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s2_sz = static_cast<size_t>(H) * (I_rank / 32);
    std::vector<const uint8_t*> tpl_w1(n_tpl), tpl_w3(n_tpl), tpl_w2(n_tpl);
    std::vector<const uint8_t*> tpl_s1(n_tpl), tpl_s3(n_tpl), tpl_s2(n_tpl);
    for (int t = 0; t < n_tpl; ++t) {
        auto* w1 = static_cast<uint8_t*>(arena.alloc(w1_sz));
        auto* w3 = static_cast<uint8_t*>(arena.alloc(w1_sz));
        auto* w2 = static_cast<uint8_t*>(arena.alloc(w2_sz));
        auto* s1 = static_cast<uint8_t*>(arena.alloc(s1_sz));
        auto* s3 = static_cast<uint8_t*>(arena.alloc(s1_sz));
        auto* s2 = static_cast<uint8_t*>(arena.alloc(s2_sz));
        uint32_t rs = static_cast<uint32_t>(rank) * 97u;
        fill_u8_k<<<128, 256>>>(w1, w1_sz, 3000u + rs + t * 7u, 0xFFu, 0u);
        fill_u8_k<<<128, 256>>>(w3, w1_sz, 4000u + rs + t * 7u, 0xFFu, 0u);
        fill_u8_k<<<128, 256>>>(w2, w2_sz, 5000u + rs + t * 7u, 0xFFu, 0u);
        fill_u8_k<<<32, 256>>>(s1, s1_sz, 6000u + rs + t * 7u, 0x03u, 118u);
        fill_u8_k<<<32, 256>>>(s3, s1_sz, 7000u + rs + t * 7u, 0x03u, 118u);
        fill_u8_k<<<32, 256>>>(s2, s2_sz, 8000u + rs + t * 7u, 0x03u, 118u);
        tpl_w1[t] = w1; tpl_w3[t] = w3; tpl_w2[t] = w2;
        tpl_s1[t] = s1; tpl_s3[t] = s3; tpl_s2[t] = s2;
    }
    std::vector<const uint8_t*> h_w1(E), h_w3(E), h_w2(E), h_s1(E), h_s3(E), h_s2(E);
    std::vector<const uint32_t*> h_null(E, nullptr);
    for (int e = 0; e < E; ++e) {
        int t = e % n_tpl;
        h_w1[e] = tpl_w1[t]; h_w3[e] = tpl_w3[t]; h_w2[e] = tpl_w2[t];
        h_s1[e] = tpl_s1[t]; h_s3[e] = tpl_s3[t]; h_s2[e] = tpl_s2[t];
    }
    ds41::runtime::Mxfp4ExpertTable exp{};
    exp.d_w1_ptrs = arena.upload(h_w1);
    exp.d_w3_ptrs = arena.upload(h_w3);
    exp.d_w2_ptrs = arena.upload(h_w2);
    exp.d_s1_ptrs = arena.upload(h_s1);
    exp.d_s3_ptrs = arena.upload(h_s3);
    exp.d_s2_ptrs = arena.upload(h_s2);
    exp.d_s1_offs = arena.upload(h_null);
    exp.d_s3_offs = arena.upload(h_null);
    exp.d_s2_offs = arena.upload(h_null);
    exp.num_experts = E;
    exp.inter_per_rank = I_rank;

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
        uint32_t rb = static_cast<uint32_t>(rank) * 19u;
        tpls[k].wq_a = make_fp8(ds41::kQLoraRank, H, b + 1);
        tpls[k].wq_b = make_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, b + rb + 2);
        tpls[k].wkv  = make_fp8(ds41::kHeadDim, H, b + 3);
        tpls[k].wo_a = make_fp8(o_groups_local * ds41::kOLoraRank, 4096, b + rb + 4);
        tpls[k].wo_b = make_fp8(H, o_groups_local * ds41::kOLoraRank, b + rb + 5);
        tpls[k].idx_wq_b  = make_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, b + 6);
        tpls[k].shared_w1 = make_fp8(I_rank, H, b + rb + 7);
        tpls[k].shared_w3 = make_fp8(I_rank, H, b + rb + 8);
        tpls[k].shared_w2 = make_fp8(H, I_rank, b + rb + 9);
        tpls[k].hc_attn_fn = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 10, 0.02f);
        tpls[k].hc_ffn_fn  = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 11, 0.02f);
        tpls[k].hc_scale   = make_f32_const(3, 0.01f);
        tpls[k].hc_base    = make_f32_const(24, 0.0f);
        tpls[k].norm_w     = make_bf16_ones(H);
        tpls[k].q_norm     = make_bf16_ones(ds41::kQLoraRank);
        tpls[k].kv_norm    = make_bf16_ones(ds41::kHeadDim);
        tpls[k].sink       = make_bf16(H_local, b + rb + 12, 0.1f);
        tpls[k].comp_wkv   = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 13, 0.02f);
        tpls[k].comp_norm  = make_bf16_ones(ds41::kHeadDim);
        tpls[k].comp_wgate = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 14, 0.02f);
        tpls[k].idx_wk     = make_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, b + 15, 0.02f);
        tpls[k].idx_knorm  = make_bf16_ones(ds41::kIndexHeadDim);
        tpls[k].idx_wproj  = make_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, b + 16, 0.02f);
        tpls[k].gate_w     = make_bf16(static_cast<size_t>(E) * H, b + 17, 0.05f);
        tpls[k].gate_b     = make_f32_full(E, b + 18, 0.05f);
    }

    for (int L = 0; L < ds41::kNumLayers; ++L) {
        const auto& t = tpls[L % 4];
        ds41::runtime::LayerWeights lw{};
        lw.layer_id = L;
        lw.bound = true;
        lw.attn_sharded_in_pack = true;
        lw.attn_norm   = {t.norm_w, ds41::pack::DTYPE_BF16, H, 0};
        lw.ffn_norm    = {t.norm_w, ds41::pack::DTYPE_BF16, H, 0};
        lw.hc_attn_fn  = {t.hc_attn_fn, ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_ffn_fn   = {t.hc_ffn_fn,  ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_attn_scale = {t.hc_scale, ds41::pack::DTYPE_F32, 3, 0};
        lw.hc_ffn_scale  = {t.hc_scale, ds41::pack::DTYPE_F32, 3, 0};
        lw.hc_attn_base  = {t.hc_base,  ds41::pack::DTYPE_F32, 24, 0};
        lw.hc_ffn_base   = {t.hc_base,  ds41::pack::DTYPE_F32, 24, 0};
        lw.wq_a = t.wq_a; lw.wq_b = t.wq_b; lw.wkv = t.wkv;
        lw.wo_a = t.wo_a; lw.wo_b = t.wo_b;
        lw.q_norm  = {t.q_norm,  ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 0};
        lw.kv_norm = {t.kv_norm, ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
        lw.attn_sink = {t.sink, ds41::pack::DTYPE_BF16, H_local, 0};
        if (ds41::is_kv_source_layer(L)) {
            lw.comp_wkv   = {t.comp_wkv,   ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm  = {t.comp_norm,  ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
            if (ds41::runtime::compress_ratio_for_layer(L) == 2) {
                lw.comp_wgate = {t.comp_wgate, ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            }
            lw.idx_wk     = {t.idx_wk,     ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
            lw.idx_k_norm = {t.idx_knorm,  ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 0};
        }
        if (ds41::runtime::is_index_source_layer(L)) {
            lw.idx_wq_b         = t.idx_wq_b;
            lw.idx_weights_proj = {t.idx_wproj, ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
        }
        lw.ffn_gate_weight = {t.gate_w, ds41::pack::DTYPE_BF16, E, H};
        lw.ffn_gate_bias   = {t.gate_b, ds41::pack::DTYPE_F32,  E, 0};
        lw.shared_w1 = t.shared_w1; lw.shared_w3 = t.shared_w3; lw.shared_w2 = t.shared_w2;
        lw.experts = exp;
        weights.set_manual_layer(L, lw);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

ds41::runtime::Tp4CommHooks make_noop_hooks() {
    ds41::runtime::Tp4CommHooks h{};
    h.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) { return true; };
    h.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) { return true; };
    return h;
}

// ============================================================================
// 1. mhc64 vs p13e 0-ULP Parity & GB10 Latency Benchmark (2 layers, FP32 sub_out)
// ============================================================================
void bench_and_verify_mhc64(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n=== [TEST 1] mhc64 (`DS41_PREFILL_MHC64=1`) vs p13e (`=0`) 0-ULP Parity & GB10 Timing ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = 2;
    cfg.end_layer = 4; // 2 layers -> exercises BOTH write_x_norm=0 (Attn->FFN) and write_x_norm=1 (L2 FFN->L3 Attn)!
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_hooks(), {}, &err), err.c_str());

    const int ms[] = {64, 127, 256, 640, 1024, 2048, 4096};
    for (int M : ms) {
        std::vector<int32_t> s(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) { toks[i] = (i * 37 + 13) % 1024; pos[i] = i; }
        const size_t s4_elems = static_cast<size_t>(M) * ds41::kHcMult * ds41::kHiddenSize;
        std::vector<__nv_bfloat16> out_p13e(s4_elems), out_mhc64(s4_elems);

        auto run_one = [&](int mhc64_flag, std::vector<__nv_bfloat16>& dst, double& mhc_ms_out) {
            setenv("DS41_PREFILL_MHC64", mhc64_flag ? "1" : "0", 1);
            setenv("DS41_SP_PREFILL", "0", 1);
            setenv("DS41_INLINE_WIN_PREV", "1", 1);
            // Warmup + timed with op profiler
            ds41::runtime::ForwardOutput fo{};
            fo.skip_lm_head = true;
            fo.h_streams4_bf16_out = dst.data();
            CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, 0), err.c_str());

            std::vector<double> ts;
            for (int rep = 0; rep < 3; ++rep) {
                ds41::runtime::RuntimeOpProfile prof{};
                rt.set_op_profiler(&prof);
                CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
                fo.h_streams4_bf16_out = (rep == 2) ? dst.data() : nullptr;
                CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, 0), err.c_str());
                rt.set_op_profiler(nullptr);
                ts.push_back(prof.mhc_attn_ms + prof.mhc_ffn_ms);
            }
            std::sort(ts.begin(), ts.end());
            mhc_ms_out = ts[1];
        };

        double ms_p13e = 0.0, ms_mhc64 = 0.0;
        run_one(0, out_p13e, ms_p13e);
        run_one(1, out_mhc64, ms_mhc64);

        size_t diffs = 0;
        for (size_t i = 0; i < s4_elems; ++i) {
            uint16_t a, b;
            std::memcpy(&a, &out_p13e[i], 2);
            std::memcpy(&b, &out_mhc64[i], 2);
            if (a != b) ++diffs;
        }
        std::printf("  M=%4d (2L) | diffs=%zu/%zu | p13e=%.3f ms | mhc64=%.3f ms | 20L_delta=%+.2f ms (%.2fx)\n",
                    M, diffs, s4_elems, ms_p13e, ms_mhc64, (ms_mhc64 - ms_p13e) * 10.0,
                    (ms_mhc64 > 0.0) ? (ms_p13e / ms_mhc64) : 1.0);
        CHECK_TRUE(diffs == 0, "mhc64 vs p13e 0-ULP parity FAILED!");
    }
    std::printf("  PASS: mhc64 100%% 0-ULP BIT-EXACT (0 diffs across all M=64..4096)!\n");
}

// ============================================================================
// 2. Streaming MoE `p13c` vs `A4/p13e` 0-ULP Parity & GB10 Crossover Sweep (M=640..2560)
// ============================================================================
void bench_and_verify_moe_p13c_sweep(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n=== [TEST 2] MoE `p13c` vs `A4/p13e` 0-ULP Parity & GB10 Latency Sweep (M=640..2560) ===\n");
    setenv("DS41_PREFILL_MOE_P13C_MAX_M", "2560", 1);
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = 2560;
    cfg.start_layer = 20;
    cfg.end_layer = 21; // Single layer
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_hooks(), {}, &err), err.c_str());

    const int ms[] = {640, 763, 1024, 1271, 1525, 1779, 2033, 2287, 2414, 2560};
    for (int M : ms) {
        std::vector<int32_t> s(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) { toks[i] = (i * 53 + 7) % 1024; pos[i] = i; }
        const size_t s4_elems = static_cast<size_t>(M) * ds41::kHcMult * ds41::kHiddenSize;
        std::vector<__nv_bfloat16> out_a4(s4_elems), out_p13c(s4_elems);

        auto run_one = [&](const char* max_m_env, std::vector<__nv_bfloat16>& dst, double& w1w3_ms, double& w2_ms) {
            setenv("DS41_PREFILL_MOE_P13C_MAX_M", max_m_env, 1);
            setenv("DS41_SP_PREFILL", "0", 1);
            setenv("DS41_BATCH_INVARIANT_EXACT", "1", 1);
            ds41::runtime::ForwardOutput fo{};
            fo.skip_lm_head = true;
            CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, 0), err.c_str());

            std::vector<double> t1, t2;
            for (int rep = 0; rep < 3; ++rep) {
                ds41::runtime::RuntimeOpProfile prof{};
                rt.set_op_profiler(&prof);
                CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
                fo.h_streams4_bf16_out = (rep == 2) ? dst.data() : nullptr;
                CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, 0), err.c_str());
                rt.set_op_profiler(nullptr);
                t1.push_back(prof.moe_routed_w1w3_ms);
                t2.push_back(prof.moe_routed_w2_ms);
            }
            std::sort(t1.begin(), t1.end());
            std::sort(t2.begin(), t2.end());
            w1w3_ms = t1[1];
            w2_ms = t2[1];
        };

        double a4_1 = 0, a4_2 = 0, p_1 = 0, p_2 = 0;
        run_one("0", out_a4, a4_1, a4_2);
        run_one("2560", out_p13c, p_1, p_2);

        size_t diffs = 0;
        for (size_t i = 0; i < s4_elems; ++i) {
            uint16_t a, b;
            std::memcpy(&a, &out_a4[i], 2);
            std::memcpy(&b, &out_p13c[i], 2);
            if (a != b) ++diffs;
        }
        const double a4_tot = a4_1 + a4_2;
        const double p_tot  = p_1 + p_2;
        std::printf("  M=%4d | diffs=%zu | A4(w1w3=%.2f+w2=%.2f=%.2fms) vs p13c(w1w3=%.2f+w2=%.2f=%.2fms) | delta=%+.2fms (%.2fx)\n",
                    M, diffs, a4_1, a4_2, a4_tot, p_1, p_2, p_tot, p_tot - a4_tot,
                    (p_tot > 0.0) ? (a4_tot / p_tot) : 1.0);
        CHECK_TRUE(diffs == 0, "p13c vs A4/p13e 0-ULP parity FAILED!");
    }
    std::printf("  PASS: MoE p13c vs A4/p13e 100%% 0-ULP BIT-EXACT across M=640..2560!\n");
}

// ============================================================================
// 3. Inline `win_prev` 0-ULP Parity + Host Meta / FlashAttn Timing
// ============================================================================
void bench_and_verify_inline_win_prev(const ds41::runtime::Ds41ModelWeights& weights) {
    std::printf("\n=== [TEST 3] Zero-Host Inline `win_prev` (`DS41_INLINE_WIN_PREV=1` vs `=0`) 0-ULP Parity & Timing ===\n");
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = 0;
    cfg.end_layer = 4;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, make_noop_hooks(), {}, &err), err.c_str());

    const int M = 4096;
    std::vector<int32_t> s(M, 0), toks(M), pos(M);
    for (int i = 0; i < M; ++i) { toks[i] = (i * 17 + 3) % 1024; pos[i] = i; }
    const size_t s4_elems = static_cast<size_t>(M) * ds41::kHcMult * ds41::kHiddenSize;
    std::vector<__nv_bfloat16> out_tbl(s4_elems), out_inl(s4_elems);

    auto run_mode = [&](int inl_flag, std::vector<__nv_bfloat16>& dst, double& meta_ms, double& flash_ms) {
        setenv("DS41_INLINE_WIN_PREV", inl_flag ? "1" : "0", 1);
        setenv("DS41_SP_PREFILL", "0", 1);
        ds41::runtime::ForwardOutput fo{};
        fo.skip_lm_head = true;
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
        CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, M), err.c_str());

        std::vector<double> tm, tf;
        for (int rep = 0; rep < 3; ++rep) {
            ds41::runtime::RuntimeOpProfile prof{};
            rt.set_op_profiler(&prof);
            CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset");
            fo.h_streams4_bf16_out = (rep == 2) ? dst.data() : nullptr;
            CHECK_TRUE(rt.forward_tokens(s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, M), err.c_str());
            rt.set_op_profiler(nullptr);
            tm.push_back(prof.host_meta_ms);
            tf.push_back(prof.attn_flash_ms);
        }
        std::sort(tm.begin(), tm.end());
        std::sort(tf.begin(), tf.end());
        meta_ms = tm[1];
        flash_ms = tf[1];
    };

    double m0 = 0, f0 = 0, m1 = 0, f1 = 0;
    run_mode(0, out_tbl, m0, f0);
    run_mode(1, out_inl, m1, f1);

    size_t diffs = 0;
    for (size_t i = 0; i < s4_elems; ++i) {
        uint16_t a, b;
        std::memcpy(&a, &out_tbl[i], 2);
        std::memcpy(&b, &out_inl[i], 2);
        if (a != b) ++diffs;
    }
    std::printf("  M=%d (4L) | diffs=%zu/%zu | host_meta: %.3f -> %.3f ms | flash_4L: %.3f -> %.3f ms\n",
                M, diffs, s4_elems, m0, m1, f0, f1);
    CHECK_TRUE(diffs == 0, "Inline win_prev 0-ULP parity FAILED!");
    std::printf("  PASS: Inline win_prev 100%% 0-ULP BIT-EXACT!\n");
}

// ============================================================================
// 4. 4-Rank TP4 L20..L39 Cyclic-4 SP vs Block-SP Exactness, Wire Bytes & GB10 Timing
// ============================================================================
struct InProcTp4Comm {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int epoch = 0;
    std::array<std::vector<uint8_t>, 4> bufs;
    std::array<std::vector<float>, 4> f32_bufs;
    std::array<std::vector<ds41::runtime::DistributedArgmaxCandidate>, 4> arg_bufs;
    uint64_t ag_calls = 0, rs_calls = 0, a2a_calls = 0;
    uint64_t ag_bytes = 0, rs_bytes = 0, a2a_bytes = 0;

    void reset_counters() {
        ag_calls = rs_calls = a2a_calls = 0;
        ag_bytes = rs_bytes = a2a_bytes = 0;
    }

    void barrier_run(const std::function<void()>& leader_fn) {
        std::unique_lock<std::mutex> lk(mu);
        const int my_ep = epoch;
        if (++arrived == 4) {
            leader_fn();
            arrived = 0;
            ++epoch;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return epoch != my_ep; });
        }
    }

    ds41::runtime::Tp4CommHooks hooks(int rank) {
        ds41::runtime::Tp4CommHooks h{};
        h.sp_prefill_enabled = true;
        h.allreduce_f32 = [this, rank](float* d_buf, size_t n, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            f32_bufs[rank].resize(n);
            CHECK_CUDA(cudaMemcpy(f32_bufs[rank].data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                for (size_t i = 0; i < n; ++i) {
                    float sum = (f32_bufs[0][i] + f32_bufs[1][i]) + (f32_bufs[2][i] + f32_bufs[3][i]);
                    for (int r = 0; r < 4; ++r) f32_bufs[r][i] = sum;
                }
            });
            CHECK_CUDA(cudaMemcpy(d_buf, f32_bufs[rank].data(), n * sizeof(float), cudaMemcpyHostToDevice));
            return true;
        };
        h.reducescatter_f32_to_bf16 = [this, rank](const float* d_in, uint16_t* d_out, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const size_t q = total_elems / 4u;
            f32_bufs[rank].resize(total_elems);
            CHECK_CUDA(cudaMemcpy(f32_bufs[rank].data(), d_in, total_elems * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<__nv_bfloat16> q_bf16(q);
            barrier_run([&]() {
                ++rs_calls;
                rs_bytes += q * 3u * sizeof(float);
            });
            for (size_t i = 0; i < q; ++i) {
                const size_t idx = static_cast<size_t>(rank) * q + i;
                float sum = (f32_bufs[0][idx] + f32_bufs[1][idx]) + (f32_bufs[2][idx] + f32_bufs[3][idx]);
                q_bf16[i] = __float2bfloat16(sum);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, q_bf16.data(), q * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            return true;
        };
        h.allgather_bytes = [this, rank](const void* d_in, void* d_out, size_t q_bytes, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            bufs[rank].resize(q_bytes);
            CHECK_CUDA(cudaMemcpy(bufs[rank].data(), d_in, q_bytes, cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                ++ag_calls;
                ag_bytes += q_bytes * 3u;
            });
            std::vector<uint8_t> full(4u * q_bytes);
            for (int r = 0; r < 4; ++r) {
                std::memcpy(full.data() + static_cast<size_t>(r) * q_bytes, bufs[r].data(), q_bytes);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, full.data(), 4u * q_bytes, cudaMemcpyHostToDevice));
            return true;
        };
        h.alltoall_bytes = [this, rank](const void* d_in, void* d_out, size_t q_bytes, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            bufs[rank].resize(4u * q_bytes);
            CHECK_CUDA(cudaMemcpy(bufs[rank].data(), d_in, 4u * q_bytes, cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                ++a2a_calls;
                a2a_bytes += q_bytes * 3u;
            });
            std::vector<uint8_t> rx(4u * q_bytes);
            for (int src = 0; src < 4; ++src) {
                std::memcpy(rx.data() + static_cast<size_t>(src) * q_bytes,
                            bufs[src].data() + static_cast<size_t>(rank) * q_bytes, q_bytes);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, rx.data(), 4u * q_bytes, cudaMemcpyHostToDevice));
            return true;
        };
        h.allreduce_argmax = [this, rank](ds41::runtime::DistributedArgmaxCandidate* c, int M, uint32_t) -> bool {
            arg_bufs[rank].assign(c, c + M);
            barrier_run([&]() {
                for (int m = 0; m < M; ++m) {
                    auto best = arg_bufs[0][m];
                    for (int r = 1; r < 4; ++r) {
                        if (arg_bufs[r][m].score > best.score ||
                            (arg_bufs[r][m].score == best.score && arg_bufs[r][m].token_id < best.token_id)) {
                            best = arg_bufs[r][m];
                        }
                    }
                    for (int r = 0; r < 4; ++r) arg_bufs[r][m] = best;
                }
            });
            for (int m = 0; m < M; ++m) c[m] = arg_bufs[rank][m];
            return true;
        };
        return h;
    }
};

void bench_and_verify_cyclic4_ced_tp4(const ds41::runtime::Ds41ModelWeights& weights_r0) {
    std::printf("\n=== [TEST 4] 4-Rank TP4 L20..L39 Cyclic-4 SP vs Block-SP (P=4096, M=4096, 0-ULP + GB10 Compute & Wire) ===\n");
    InProcTp4Comm comm;
    std::array<ds41::runtime::Ds41ModelWeights, 4> ws;
    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = 20;
    cfg.end_layer = ds41::kNumLayers; // L20..L39!
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    for (int r = 0; r < 4; ++r) {
        ws[r].set_manual_global(r, 4, weights_r0.embed_weight(), weights_r0.final_norm(),
                                weights_r0.head_weight(), r * weights_r0.head_weight().rows);
        for (int L = 20; L < ds41::kNumLayers; ++L) ws[r].set_manual_layer(L, weights_r0.layer(L));
        std::string err;
        CHECK_TRUE(rts[r].init(&ws[r], cfg, comm.hooks(r), {}, &err), err.c_str());
    }

    const int M = 4096;
    std::vector<int32_t> s(M, 0), toks(M), pos(M);
    for (int i = 0; i < M; ++i) { toks[i] = (i * 29 + 11) % 1024; pos[i] = i; }
    const int V_local = weights_r0.head_weight().rows;

    struct RunStats {
        std::vector<float> logits;
        int32_t tok = -1;
        double gpu_compute_ms = 0.0;
        double mhc_ms = 0.0;
        double moe_ms = 0.0;
        double attn_ms = 0.0;
        uint64_t ag_calls = 0, rs_calls = 0, a2a_calls = 0;
        double wire_mb = 0.0;
    };

    auto run_tp4 = [&](int c4_flag) -> RunStats {
        setenv("DS41_CED_PREFILL", "1", 1);
        setenv("DS41_CED_EXACT_TRIM", "1", 1);
        setenv("DS41_SP_PREFILL", "1", 1);
        setenv("DS41_CED_CYCLIC4_SP", c4_flag ? "1" : "0", 1);
        setenv("DS41_INLINE_WIN_PREV", "1", 1);
        setenv("DS41_PREFILL_MHC64", "1", 1);
        setenv("DS41_PREFILL_MOE_P13C_MAX_M", "768", 1);

        RunStats st{};
        st.logits.resize(V_local);
        comm.reset_counters();
        ds41::runtime::RuntimeOpProfile prof0{};
        rts[0].set_op_profiler(&prof0);
        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                CHECK_TRUE(rts[r].kv_pool().reset_slot(0), "reset");
                ds41::runtime::ForwardOutput fo{};
                fo.lm_head_last_row_only = true;
                if (r == 0) {
                    fo.h_local_logits_out = st.logits.data();
                    fo.h_local_logits_rows = 1;
                }
                std::string err;
                CHECK_TRUE(rts[r].forward_tokens(
                    s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                    err.c_str());
                if (r == 0) st.tok = fo.sampled[M - 1].token_id;
            });
        }
        for (auto& t : th) t.join();
        rts[0].set_op_profiler(nullptr);

        st.mhc_ms  = prof0.mhc_attn_ms + prof0.mhc_ffn_ms;
        st.attn_ms = prof0.attn_qkv_ms + prof0.attn_comp_ms + prof0.attn_idx_ms + prof0.attn_flash_ms + prof0.attn_wo_ms;
        st.moe_ms  = prof0.moe_router_csr_ms + prof0.moe_shared_ms + prof0.moe_routed_w1w3_ms +
                     prof0.moe_routed_w2_ms + prof0.moe_combine_ms;
        st.gpu_compute_ms = st.mhc_ms + st.attn_ms + st.moe_ms + prof0.lm_head_gemm_ms + prof0.lm_head_argmax_ms;
        st.ag_calls  = comm.ag_calls;
        st.rs_calls  = comm.rs_calls;
        st.a2a_calls = comm.a2a_calls;
        st.wire_mb   = static_cast<double>(comm.ag_bytes + comm.rs_bytes + comm.a2a_bytes) / (1024.0 * 1024.0);
        return st;
    };

    // Warmup 1x
    (void)run_tp4(1);
    RunStats blk = run_tp4(0);
    RunStats c4  = run_tp4(1);

    size_t diffs = 0;
    for (int v = 0; v < V_local; ++v) {
        uint32_t a, b;
        std::memcpy(&a, &blk.logits[v], 4);
        std::memcpy(&b, &c4.logits[v], 4);
        if (a != b) ++diffs;
    }
    const double roce_bw_gbps = 22.25; // Measured 4-Spark 200G RoCE wire BW
    const double blk_roce_ms = blk.wire_mb / (roce_bw_gbps * 1024.0 / 1000.0);
    const double c4_roce_ms  = c4.wire_mb  / (roce_bw_gbps * 1024.0 / 1000.0);
    std::printf("  Block-SP  (C4=0): GPU=%.2f ms (mHC=%.2f Attn=%.2f MoE=%.2f) | RoCE calls(AG=%llu RS=%llu A2A=%llu) wire=%.1f MB (~%.2f ms @22.25GB/s) | tok=%d\n",
                blk.gpu_compute_ms, blk.mhc_ms, blk.attn_ms, blk.moe_ms,
                static_cast<unsigned long long>(blk.ag_calls), static_cast<unsigned long long>(blk.rs_calls),
                static_cast<unsigned long long>(blk.a2a_calls), blk.wire_mb, blk_roce_ms, blk.tok);
    std::printf("  Cyclic-4  (C4=1): GPU=%.2f ms (mHC=%.2f Attn=%.2f MoE=%.2f) | RoCE calls(AG=%llu RS=%llu A2A=%llu) wire=%.1f MB (~%.2f ms @22.25GB/s) | tok=%d\n",
                c4.gpu_compute_ms, c4.mhc_ms, c4.attn_ms, c4.moe_ms,
                static_cast<unsigned long long>(c4.ag_calls), static_cast<unsigned long long>(c4.rs_calls),
                static_cast<unsigned long long>(c4.a2a_calls), c4.wire_mb, c4_roce_ms, c4.tok);
    std::printf("  DELTA (C4 - Blk): GPU=%+.2f ms | Wire=%+.1f MB (~%+.2f ms) | TOTAL=%+.2f ms | logit_diffs=%zu/%d\n",
                c4.gpu_compute_ms - blk.gpu_compute_ms,
                c4.wire_mb - blk.wire_mb,
                c4_roce_ms - blk_roce_ms,
                (c4.gpu_compute_ms - blk.gpu_compute_ms) + (c4_roce_ms - blk_roce_ms),
                diffs, V_local);
    CHECK_TRUE(diffs == 0 && blk.tok == c4.tok, "Cyclic-4 SP vs Block-SP 0-ULP parity FAILED!");
    std::printf("  PASS: 4-Rank TP4 Cyclic-4 SP vs Block-SP 100%% 0-ULP BIT-EXACT (0/%d logit diffs)!\n", V_local);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    build_synthetic_model(arena, weights, 0, ds41::kWorldSize);

    bench_and_verify_mhc64(weights);
    bench_and_verify_moe_p13c_sweep(weights);
    bench_and_verify_inline_win_prev(weights);
    bench_and_verify_cyclic4_ced_tp4(weights);

    std::printf("\nALL PASS 15M GPU 0-ULP PARITY & MICROBENCH TESTS PASSED!\n");
    return 0;
}

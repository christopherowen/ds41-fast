// ============================================================================
// tests/test_pass15q_prefill_wire_gpu.cu — Pass 15Q GB10 GPU 0-ULP & Latency
//   Verification Suite for Wired Prefill Turbo Features
//
// Verifies ALL 5 wired features inside `Ds41Tp4Runtime`:
//   1. DS41_PREFILL_W2_L2PIN    (18 MiB Hardware Persisting L2 Pinning on W2)
//   2. DS41_PREFILL_W1W3_M96    (Zero-spill M96xN192 W1W3)
//   3. DS41_PREFILL_DISCARD_L2  (Native Blackwell discard.global.L2)
//   4. DS41_STRIDED_ENC_INDEXER (1.75x Strided Causal Encoder Indexer)
//   5. DS41_W2_ZIPF_INTERLEAVE  (Zipf Front/Back tile_pos Interleaver)
//
// Parts:
//   Part 1: 384-expert cold-L2 full-shape (H=5120, I_rank=576) 0-ULP + latency
//           per-toggle ablation at M = 1024 (BINV=1 & BINV=0), 4096, 8192.
//   Part 2: 4-rank TP4 SP prefill 0-ULP parity across CQSP64={0,1},
//           SP_W2_OVERLAP=1, PingPong={0,1}, + per-rank causal indexer timing!
//   Part 3: Real `rank0.ds41` pack (`/tmp/ds41_p11a_e2e/rank0.ds41`) 0-ULP
//           parity on real hybrid-scale weights across M = 1024, 4096!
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
#include <fstream>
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

static void set_p15q_envs(int l2pin, int m96, int discard, int strided, int zipf, int binv) {
    setenv("DS41_PREFILL_W2_L2PIN",    l2pin   ? "1" : "0", 1);
    setenv("DS41_PREFILL_W1W3_M96",    m96     ? "1" : "0", 1);
    setenv("DS41_PREFILL_DISCARD_L2",  discard ? "1" : "0", 1);
    setenv("DS41_STRIDED_ENC_INDEXER", strided ? "1" : "0", 1);
    setenv("DS41_W2_ZIPF_INTERLEAVE",  zipf    ? "1" : "0", 1);
    setenv("DS41_BATCH_INVARIANT_EXACT", binv  ? "1" : "0", 1);
}

__global__ void fill_fp8_kernel(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}

__global__ void fill_u8_kernel(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void fill_bf16_kernel(__nv_bfloat16* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

__global__ void fill_f32_kernel(float* ptr, size_t n, uint32_t seed, float scale) {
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

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(val, val + 1u, val + 2u, val + 3u);
    }
}

struct Arena {
    std::vector<void*> allocs;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 64u)));
        allocs.push_back(p);
        return p;
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = static_cast<T*>(alloc(v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (void* p : allocs) cudaFree(p); }
};

// Build realistic 384-expert cold-L2 TP4-shaped layer(s) (rank 0, W=1 for standalone bench)
// Includes Zipf-skewed gate bias so routing exercises realistic hot/cold expert distributions!
void build_cold384_single_rank(
    Arena& arena,
    ds41::runtime::Ds41ModelWeights& weights,
    int num_layers = 1
) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kNumHeads; // W=1 (full 64 heads)
    const int o_groups = ds41::kOGroups;
    const int I_rank = ds41::kMoeInterPerRank; // 576 (TP4 per-rank intermediate!)
    const int E = ds41::kNumRoutedExperts;
    const int V = 2048;

    auto mk_bf16 = [&](size_t n, uint32_t seed, float sc) -> __nv_bfloat16* {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(n * sizeof(__nv_bfloat16)));
        fill_bf16_kernel<<<256, 256>>>(p, n, seed, sc);
        return p;
    };
    auto mk_f32 = [&](size_t n, uint32_t seed, float sc) -> float* {
        auto* p = static_cast<float*>(arena.alloc(n * sizeof(float)));
        fill_f32_kernel<<<256, 256>>>(p, n, seed, sc);
        return p;
    };
    auto mk_fp8 = [&](int rows, int cols, uint32_t seed) -> ds41::runtime::Fp8WeightView {
        ds41::runtime::Fp8WeightView v{};
        v.rows = rows; v.cols = cols;
        auto* w = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * cols));
        auto* s = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows / 32) * (cols / 32)));
        fill_fp8_kernel<<<256, 256>>>(w, static_cast<size_t>(rows) * cols, seed);
        fill_u8_kernel<<<64, 256>>>(s, static_cast<size_t>(rows / 32) * (cols / 32), seed ^ 0x55u, 0x03u, 0x7Au);
        v.weight = w; v.scale = s;
        return v;
    };

    auto* embed_p = mk_bf16(static_cast<size_t>(V) * H, 0x110u, 0.25f);
    auto* fnorm_p = mk_bf16(H, 0x111u, 0.2f);
    auto* head_p  = mk_bf16(static_cast<size_t>(V) * H, 0x112u, 0.08f);
    weights.set_manual_global(
        0, 1,
        {embed_p, ds41::pack::DTYPE_BF16, V, H},
        {fnorm_p, ds41::pack::DTYPE_BF16, H, 1},
        {head_p,  ds41::pack::DTYPE_BF16, V, H},
        0);

    const size_t w1_eb = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_eb = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s1_eb = static_cast<size_t>(I_rank) * (H / 32);
    const size_t s2_eb = static_cast<size_t>(H) * (I_rank / 32);

    // Realistic Zipf-like bias distribution so experts span hot multi-tile (200..600 rows) to cold 1-tile!
    std::vector<float> h_gate_b(E, 0.0f);
    for (int e = 0; e < E; ++e) {
        const float rank = static_cast<float>((e * 73) % E) + 1.0f;
        h_gate_b[e] = 0.65f / std::pow(rank, 0.45f) - 0.15f;
    }
    float* gate_b_p = arena.upload(h_gate_b);

    for (int L = 0; L < num_layers; ++L) {
        const uint32_t ls = static_cast<uint32_t>(L + 1) * 0x1000u;
        // 384 DISTINCT cold experts per layer (~1.75 GB/layer -> 100% realistic cold L2 across layers!)
        auto* w1_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * w1_eb));
        auto* w3_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * w1_eb));
        auto* w2_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * w2_eb));
        auto* s1_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * s1_eb));
        auto* s3_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * s1_eb));
        auto* s2_all = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(E) * s2_eb));
        fill_u8_kernel<<<512, 256>>>(w1_all, static_cast<size_t>(E) * w1_eb, ls ^ 0xA11u, 0xFFu, 0u);
        fill_u8_kernel<<<512, 256>>>(w3_all, static_cast<size_t>(E) * w1_eb, ls ^ 0xA33u, 0xFFu, 0u);
        fill_u8_kernel<<<512, 256>>>(w2_all, static_cast<size_t>(E) * w2_eb, ls ^ 0xA22u, 0xFFu, 0u);
        fill_u8_kernel<<<256, 256>>>(s1_all, static_cast<size_t>(E) * s1_eb, ls ^ 0xB11u, 0x03u, 0x79u);
        fill_u8_kernel<<<256, 256>>>(s3_all, static_cast<size_t>(E) * s1_eb, ls ^ 0xB33u, 0x03u, 0x79u);
        fill_u8_kernel<<<256, 256>>>(s2_all, static_cast<size_t>(E) * s2_eb, ls ^ 0xB22u, 0x03u, 0x79u);

        std::vector<const uint8_t*> w1p(E), w3p(E), w2p(E), s1p(E), s3p(E), s2p(E);
        for (int e = 0; e < E; ++e) {
            w1p[e] = w1_all + static_cast<size_t>(e) * w1_eb;
            w3p[e] = w3_all + static_cast<size_t>(e) * w1_eb;
            w2p[e] = w2_all + static_cast<size_t>(e) * w2_eb;
            s1p[e] = s1_all + static_cast<size_t>(e) * s1_eb;
            s3p[e] = s3_all + static_cast<size_t>(e) * s1_eb;
            s2p[e] = s2_all + static_cast<size_t>(e) * s2_eb;
        }

        ds41::runtime::LayerWeights lw{};
        lw.layer_id = L;
        lw.bound = true;
        lw.hc_attn_fn    = {mk_f32(static_cast<size_t>(24) * 4 * H, ls ^ 0x501u, 0.05f), ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_attn_scale = {mk_f32(3, ls ^ 0x503u, 0.02f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_attn_base  = {mk_f32(24, ls ^ 0x504u, 0.1f), ds41::pack::DTYPE_F32, 24, 1};
        lw.hc_ffn_fn     = {mk_f32(static_cast<size_t>(24) * 4 * H, ls ^ 0x502u, 0.05f), ds41::pack::DTYPE_F32, 24, 4 * H};
        lw.hc_ffn_scale  = lw.hc_attn_scale;
        lw.hc_ffn_base   = lw.hc_attn_base;
        lw.attn_norm     = {mk_bf16(H, ls ^ 0x505u, 0.5f), ds41::pack::DTYPE_BF16, H, 1};
        lw.ffn_norm      = {mk_bf16(H, ls ^ 0x506u, 0.5f), ds41::pack::DTYPE_BF16, H, 1};
        lw.wq_a          = mk_fp8(ds41::kQLoraRank, H, ls ^ 0x201u);
        lw.q_norm        = {mk_bf16(ds41::kQLoraRank, ls ^ 0x204u, 0.5f), ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
        lw.wq_b          = mk_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, ls ^ 0x211u);
        lw.wkv           = mk_fp8(ds41::kHeadDim, H, ls ^ 0x202u);
        lw.kv_norm       = {mk_bf16(ds41::kHeadDim, ls ^ 0x205u, 0.5f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
        lw.attn_sink     = {mk_bf16(H_local, ls ^ 0x217u, 0.1f), ds41::pack::DTYPE_BF16, H_local, 1};
        lw.wo_a          = mk_fp8(o_groups * ds41::kOLoraRank, 4096, ls ^ 0x212u);
        lw.wo_b          = mk_fp8(H, o_groups * ds41::kOLoraRank, ls ^ 0x213u);
        lw.attn_sharded_in_pack = true;
        lw.comp_wkv      = {mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, ls ^ 0x206u, 0.08f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
        lw.comp_norm     = {mk_bf16(ds41::kHeadDim, ls ^ 0x207u, 0.5f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
        lw.comp_wgate    = {mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, ls ^ 0x208u, 0.05f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
        lw.idx_wk        = {mk_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, ls ^ 0x209u, 0.1f), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
        lw.idx_k_norm    = {mk_bf16(ds41::kIndexHeadDim, ls ^ 0x20Au, 0.5f), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
        lw.idx_wq_b      = mk_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, ls ^ 0x203u);
        lw.idx_weights_proj = {mk_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, ls ^ 0x20Bu, 0.05f), ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
        lw.ffn_gate_weight  = {mk_bf16(static_cast<size_t>(E) * H, ls ^ 0x20Cu, 0.12f), ds41::pack::DTYPE_BF16, E, H};
        lw.ffn_gate_bias    = {gate_b_p, ds41::pack::DTYPE_F32, E, 1};
        lw.shared_w1     = mk_fp8(I_rank, H, ls ^ 0x214u);
        lw.shared_w3     = mk_fp8(I_rank, H, ls ^ 0x215u);
        lw.shared_w2     = mk_fp8(H, I_rank, ls ^ 0x216u);
        lw.shared_replicated = false;
        lw.experts.d_w1_ptrs = arena.upload(w1p);
        lw.experts.d_w3_ptrs = arena.upload(w3p);
        lw.experts.d_w2_ptrs = arena.upload(w2p);
        lw.experts.d_s1_ptrs = arena.upload(s1p);
        lw.experts.d_s3_ptrs = arena.upload(s3p);
        lw.experts.d_s2_ptrs = arena.upload(s2p);
        lw.experts.num_experts = E;
        lw.experts.inter_per_rank = I_rank;
        weights.set_manual_layer(L, lw);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

// ============================================================================
// In-Process 4-Rank Lockstep GPU Collective Coordinator (with All-to-All!)
// ============================================================================
class InProcessTp4Comm {
public:
    static constexpr int W = 4;

    void set_serialize_ranks(bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        serialize_ = on;
        turn_ = 0;
        turn_epoch_ = 0;
        for (int r = 0; r < W; ++r) {
            seg_ms_[r].clear();
            seg_tag_[r].clear();
            has_t0_[r] = false;
        }
    }

    const std::vector<double>& rank_segs(int r) const { return seg_ms_[r]; }
    const std::vector<const char*>& rank_tags(int r) const { return seg_tag_[r]; }

    void begin_rank_turn(int rank) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!serialize_) return;
        cv_.wait(lk, [&]() { return turn_ == rank; });
        t0_[rank] = std::chrono::steady_clock::now();
        has_t0_[rank] = true;
    }

    void end_rank_turn(int rank) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!serialize_) return;
        if (has_t0_[rank]) {
            const auto t1 = std::chrono::steady_clock::now();
            seg_ms_[rank].push_back(std::chrono::duration<double, std::milli>(t1 - t0_[rank]).count());
            seg_tag_[rank].push_back("END");
            has_t0_[rank] = false;
        }
        if (turn_ == rank) {
            turn_ = (rank + 1) % W;
            cv_.notify_all();
        }
    }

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
        h.alltoall_bytes = [this, rank](
            const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t
        ) -> bool {
            return this->do_alltoall_bytes(rank, d_in_4q, d_out_4q, qb, s);
        };
        h.allreduce_argmax = [this, rank](ds41::runtime::DistributedArgmaxCandidate* cands, int M, uint32_t) -> bool {
            return this->do_argmax(rank, cands, M);
        };
        h.allgather_bf16 = [this, rank](
            const __nv_bfloat16* d_in_local, __nv_bfloat16* d_out_all, size_t elems_per_rank, cudaStream_t s, uint32_t
        ) -> bool {
            return this->do_allgather_bytes(rank, d_in_local, d_out_all, elems_per_rank * sizeof(__nv_bfloat16), s);
        };
        return h;
    }

private:
    void barrier(int rank, const std::function<void()>& leader_fn = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (serialize_ && turn_ == rank) {
            turn_ = (rank + 1) % W;
            cv_.notify_all();
        }
        const uint64_t g = gen_;
        if (++arrived_ == W) {
            if (leader_fn) leader_fn();
            arrived_ = 0;
            ++gen_;
            turn_ = 0;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&]() { return gen_ != g; });
        }
    }

    void record_seg(int rank, const char* tag) {
        if (!serialize_ || !has_t0_[rank]) return;
        const auto t1 = std::chrono::steady_clock::now();
        seg_ms_[rank].push_back(std::chrono::duration<double, std::milli>(t1 - t0_[rank]).count());
        seg_tag_[rank].push_back(tag);
        has_t0_[rank] = false;
    }

    void barrier_then_turn(int rank, const std::function<void()>& leader_fn = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t g = gen_;
        if (++arrived_ == W) {
            if (leader_fn) leader_fn();
            arrived_ = 0;
            ++gen_;
            turn_ = 0;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&]() { return gen_ != g; });
        }
        if (serialize_) {
            cv_.wait(lk, [&]() { return turn_ == rank; });
            t0_[rank] = std::chrono::steady_clock::now();
            has_t0_[rank] = true;
        }
    }

    bool do_allreduce(int rank, float* d_buf, size_t n, cudaStream_t s, bool bf16_ag) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        record_seg(rank, "AR");
        ar_host_[rank].resize(n);
        if (cudaMemcpy(ar_host_[rank].data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier(rank, [&]() {
            ar_res_.resize(n);
            for (size_t i = 0; i < n; ++i) {
                const float sum = (ar_host_[0][i] + ar_host_[1][i]) + (ar_host_[2][i] + ar_host_[3][i]);
                ar_res_[i] = bf16_ag ? ds41::comm::bf16_to_float(ds41::comm::float_to_bf16_rn(sum)) : sum;
            }
        });
        if (cudaMemcpyAsync(d_buf, ar_res_.data(), n * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier_then_turn(rank);
        return true;
    }

    bool do_reducescatter_f32_to_bf16(int rank, const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s) {
        if ((total_elems % 4u) != 0u) return false;
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        record_seg(rank, "RS");
        const size_t q = total_elems / 4u;
        rs_host_[rank].resize(total_elems);
        if (cudaMemcpy(rs_host_[rank].data(), d_in, total_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier(rank, [&]() {
            for (int r = 0; r < W; ++r) {
                rs_out_[r].resize(q);
                const size_t base = static_cast<size_t>(r) * q;
                for (size_t i = 0; i < q; ++i) {
                    const float sum = (rs_host_[0][base + i] + rs_host_[1][base + i]) +
                                      (rs_host_[2][base + i] + rs_host_[3][base + i]);
                    rs_out_[r][i] = ds41::comm::float_to_bf16_rn(sum);
                }
            }
        });
        if (cudaMemcpyAsync(d_out_bf16, rs_out_[rank].data(), q * sizeof(uint16_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier_then_turn(rank);
        return true;
    }

    bool do_allgather_bytes(int rank, const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        record_seg(rank, "AG");
        ag_q_[rank].resize(qb);
        if (cudaMemcpy(ag_q_[rank].data(), d_in_q, qb, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier(rank, [&]() {
            ag_full_.resize(4u * qb);
            for (int r = 0; r < W; ++r) {
                std::memcpy(ag_full_.data() + static_cast<size_t>(r) * qb, ag_q_[r].data(), qb);
            }
        });
        if (cudaMemcpyAsync(d_out_full, ag_full_.data(), 4u * qb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier_then_turn(rank);
        return true;
    }

    bool do_alltoall_bytes(int rank, const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        record_seg(rank, "A2A");
        a2a_in_[rank].resize(4u * qb);
        if (cudaMemcpy(a2a_in_[rank].data(), d_in_4q, 4u * qb, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier(rank, [&]() {
            for (int dst = 0; dst < W; ++dst) {
                a2a_out_[dst].resize(4u * qb);
                for (int src = 0; src < W; ++src) {
                    std::memcpy(a2a_out_[dst].data() + static_cast<size_t>(src) * qb,
                                a2a_in_[src].data()  + static_cast<size_t>(dst) * qb, qb);
                }
            }
        });
        if (cudaMemcpyAsync(d_out_4q, a2a_out_[rank].data(), 4u * qb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) return false;
        barrier_then_turn(rank);
        return true;
    }

    bool do_argmax(int rank, ds41::runtime::DistributedArgmaxCandidate* cands, int M) {
        record_seg(rank, "ARG");
        arg_in_[rank].assign(cands, cands + M);
        barrier(rank, [&]() {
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
        std::memcpy(cands, arg_out_.data(), static_cast<size_t>(M) * sizeof(ds41::runtime::DistributedArgmaxCandidate));
        barrier_then_turn(rank);
        return true;
    }

    std::mutex mu_;
    std::condition_variable cv_;
    int arrived_ = 0;
    uint64_t gen_ = 0;
    bool serialize_ = false;
    int turn_ = 0;
    uint64_t turn_epoch_ = 0;
    std::array<std::chrono::steady_clock::time_point, W> t0_{};
    std::array<bool, W> has_t0_{};
    std::array<std::vector<double>, W> seg_ms_;
    std::array<std::vector<const char*>, W> seg_tag_;
    std::array<std::vector<float>, W> ar_host_;
    std::vector<float> ar_res_;
    std::array<std::vector<float>, W> rs_host_;
    std::array<std::vector<uint16_t>, W> rs_out_;
    std::array<std::vector<uint8_t>, W> ag_q_;
    std::vector<uint8_t> ag_full_;
    std::array<std::vector<uint8_t>, W> a2a_in_;
    std::array<std::vector<uint8_t>, W> a2a_out_;
    std::array<std::vector<ds41::runtime::DistributedArgmaxCandidate>, W> arg_in_;
    std::vector<ds41::runtime::DistributedArgmaxCandidate> arg_out_;
};

void build_synthetic_4rank_tp4(
    Arena& arena,
    std::array<ds41::runtime::Ds41ModelWeights, 4>& weights,
    int num_layers
) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kHeadsPerRank;
    const int o_groups_local = ds41::kOGroups / 4;
    const int I_rank = ds41::kMoeInterPerRank;
    const int V_local = 2048;
    const int E = ds41::kNumRoutedExperts;

    auto mk_bf16 = [&](size_t n, uint32_t seed, float sc) -> __nv_bfloat16* {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(n * sizeof(__nv_bfloat16)));
        fill_bf16_kernel<<<256, 256>>>(p, n, seed, sc);
        return p;
    };
    auto mk_f32 = [&](size_t n, uint32_t seed, float sc) -> float* {
        auto* p = static_cast<float*>(arena.alloc(n * sizeof(float)));
        fill_f32_kernel<<<256, 256>>>(p, n, seed, sc);
        return p;
    };
    auto mk_fp8 = [&](int rows, int cols, uint32_t seed) -> ds41::runtime::Fp8WeightView {
        ds41::runtime::Fp8WeightView v{};
        v.rows = rows; v.cols = cols;
        auto* w = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * cols));
        auto* s = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows / 32) * (cols / 32)));
        fill_fp8_kernel<<<256, 256>>>(w, static_cast<size_t>(rows) * cols, seed);
        fill_u8_kernel<<<64, 256>>>(s, static_cast<size_t>(rows / 32) * (cols / 32), seed ^ 0x55u, 0x03u, 0x7Au);
        v.weight = w; v.scale = s;
        return v;
    };

    auto* embed_p = mk_bf16(static_cast<size_t>(V_local * 4) * H, 0x100u, 0.25f);
    auto* fnorm_p = mk_bf16(H, 0x101u, 0.2f);

    // Full unsharded wq_b / wo_a / wo_b / attn_sink so CQSP-64 works cleanly with 0 boot AllGather!
    auto wqb_full = mk_fp8(ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank, 0x301u);
    auto woa_full = mk_fp8(ds41::kOGroups * ds41::kOLoraRank, 4096, 0x302u);
    auto wob_full = mk_fp8(H, ds41::kOGroups * ds41::kOLoraRank, 0x303u);
    auto* sink_full = mk_bf16(ds41::kNumHeads, 0x304u, 0.1f);

    auto wqa = mk_fp8(ds41::kQLoraRank, H, 0x201u);
    auto wkv = mk_fp8(ds41::kHeadDim, H, 0x202u);
    auto idx_wqb = mk_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, 0x203u);
    auto* qn_p = mk_bf16(ds41::kQLoraRank, 0x204u, 0.5f);
    auto* kvn_p = mk_bf16(ds41::kHeadDim, 0x205u, 0.5f);
    auto* cwkv_p = mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, 0x206u, 0.08f);
    auto* cnorm_p = mk_bf16(ds41::kHeadDim, 0x207u, 0.5f);
    auto* cwgate_p = mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, 0x208u, 0.05f);
    auto* idx_wk_p = mk_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, 0x209u, 0.1f);
    auto* idx_kn_p = mk_bf16(ds41::kIndexHeadDim, 0x20Au, 0.5f);
    auto* idx_wp_p = mk_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, 0x20Bu, 0.05f);
    auto* gate_w_p = mk_bf16(static_cast<size_t>(E) * H, 0x20Cu, 0.12f);
    auto* gate_b_p = mk_f32(E, 0x20Du, 0.1f);

    std::array<ds41::runtime::Fp8WeightView, 4> sh1_r, sh3_r, sh2_r;
    std::array<ds41::runtime::Mxfp4ExpertTable, 4> exp_r;
    std::array<__nv_bfloat16*, 4> head_r;
    for (int r = 0; r < 4; ++r) {
        const uint32_t rseed = static_cast<uint32_t>(r + 1) * 0x10000u;
        sh1_r[r] = mk_fp8(I_rank, H, rseed ^ 4u);
        sh3_r[r] = mk_fp8(I_rank, H, rseed ^ 5u);
        sh2_r[r] = mk_fp8(H, I_rank, rseed ^ 6u);
        head_r[r] = mk_bf16(static_cast<size_t>(V_local) * H, rseed ^ 8u, 0.08f);

        constexpr int kPool = 8;
        std::vector<const uint8_t*> w1p(E), w3p(E), w2p(E), s1p(E), s3p(E), s2p(E);
        std::vector<uint8_t*> p_w1(kPool), p_w3(kPool), p_w2(kPool), p_s1(kPool), p_s3(kPool), p_s2(kPool);
        for (int k = 0; k < kPool; ++k) {
            const uint32_t es = rseed ^ static_cast<uint32_t>((k + 1) * 997u);
            p_w1[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(I_rank) * (H / 2)));
            p_w3[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(I_rank) * (H / 2)));
            p_w2[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(H) * (I_rank / 2)));
            p_s1[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(I_rank) * (H / 32)));
            p_s3[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(I_rank) * (H / 32)));
            p_s2[k] = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(H) * (I_rank / 32)));
            fill_u8_kernel<<<256, 256>>>(p_w1[k], static_cast<size_t>(I_rank) * (H / 2), es ^ 11u, 0xFFu, 0u);
            fill_u8_kernel<<<256, 256>>>(p_w3[k], static_cast<size_t>(I_rank) * (H / 2), es ^ 22u, 0xFFu, 0u);
            fill_u8_kernel<<<256, 256>>>(p_w2[k], static_cast<size_t>(H) * (I_rank / 2), es ^ 33u, 0xFFu, 0u);
            fill_u8_kernel<<<64, 256>>>(p_s1[k], static_cast<size_t>(I_rank) * (H / 32), es ^ 44u, 0x03u, 0x79u);
            fill_u8_kernel<<<64, 256>>>(p_s3[k], static_cast<size_t>(I_rank) * (H / 32), es ^ 55u, 0x03u, 0x79u);
            fill_u8_kernel<<<64, 256>>>(p_s2[k], static_cast<size_t>(H) * (I_rank / 32), es ^ 66u, 0x03u, 0x79u);
        }
        for (int e = 0; e < E; ++e) {
            const int k = e % kPool;
            w1p[e] = p_w1[k]; w3p[e] = p_w3[k]; w2p[e] = p_w2[k];
            s1p[e] = p_s1[k]; s3p[e] = p_s3[k]; s2p[e] = p_s2[k];
        }
        exp_r[r].d_w1_ptrs = arena.upload(w1p);
        exp_r[r].d_w3_ptrs = arena.upload(w3p);
        exp_r[r].d_w2_ptrs = arena.upload(w2p);
        exp_r[r].d_s1_ptrs = arena.upload(s1p);
        exp_r[r].d_s3_ptrs = arena.upload(s3p);
        exp_r[r].d_s2_ptrs = arena.upload(s2p);
        exp_r[r].num_experts = E;
        exp_r[r].inter_per_rank = I_rank;

        weights[r].set_manual_global(
            r, 4,
            {embed_p, ds41::pack::DTYPE_BF16, V_local * 4, H},
            {fnorm_p, ds41::pack::DTYPE_BF16, H, 1},
            {head_r[r], ds41::pack::DTYPE_BF16, V_local, H},
            r * V_local);
    }

    auto* hc_attn_fn_p = mk_f32(static_cast<size_t>(24) * 4 * H, 0x501u, 0.05f);
    auto* hc_ffn_fn_p  = mk_f32(static_cast<size_t>(24) * 4 * H, 0x502u, 0.05f);
    auto* hc_sc_p      = mk_f32(3, 0x503u, 0.02f);
    auto* hc_base_p    = mk_f32(24, 0x504u, 0.1f);
    auto* anorm_p      = mk_bf16(H, 0x505u, 0.5f);
    auto* ffnorm_p     = mk_bf16(H, 0x506u, 0.5f);

    for (int L : std::vector<int>{0, 1, 2, 20}) {
        if (L < 3 && L >= num_layers) continue;
        for (int r = 0; r < 4; ++r) {
            ds41::runtime::LayerWeights lw{};
            lw.layer_id = L;
            lw.bound = true;
            lw.hc_attn_fn    = {hc_attn_fn_p, ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_attn_scale = {hc_sc_p,      ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_attn_base  = {hc_base_p,    ds41::pack::DTYPE_F32, 24, 1};
            lw.hc_ffn_fn     = {hc_ffn_fn_p,  ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_ffn_scale  = {hc_sc_p,      ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_ffn_base   = {hc_base_p,    ds41::pack::DTYPE_F32, 24, 1};
            lw.attn_norm     = {anorm_p,      ds41::pack::DTYPE_BF16, H, 1};
            lw.ffn_norm      = {ffnorm_p,     ds41::pack::DTYPE_BF16, H, 1};
            lw.wq_a          = wqa;
            lw.q_norm        = {qn_p,         ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
            lw.wq_b          = wqb_full;
            lw.wkv           = wkv;
            lw.kv_norm       = {kvn_p,        ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.attn_sink     = {sink_full,    ds41::pack::DTYPE_BF16, ds41::kNumHeads, 1};
            lw.wo_a          = woa_full;
            lw.wo_b          = wob_full;
            lw.attn_sharded_in_pack = false;
            lw.comp_wkv      = {cwkv_p,       ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm     = {cnorm_p,      ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.comp_wgate    = {cwgate_p,     ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.idx_wk        = {idx_wk_p,     ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
            lw.idx_k_norm    = {idx_kn_p,     ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
            lw.idx_wq_b      = idx_wqb;
            lw.idx_weights_proj = {idx_wp_p,  ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
            lw.ffn_gate_weight = {gate_w_p,   ds41::pack::DTYPE_BF16, E, H};
            lw.ffn_gate_bias   = {gate_b_p,   ds41::pack::DTYPE_F32,  E, 1};
            lw.shared_w1     = sh1_r[r];
            lw.shared_w3     = sh3_r[r];
            lw.shared_w2     = sh2_r[r];
            lw.shared_replicated = false;
            lw.experts       = exp_r[r];
            weights[r].set_manual_layer(L, lw);
        }
    }
    (void)H_local; (void)o_groups_local;
    CHECK_CUDA(cudaDeviceSynchronize());
}

// ============================================================================
// Part 1: Interleaved A/B Cold-L2 384-Expert MoE Per-Toggle 0-ULP + Latency
// ============================================================================
void run_part1_cold384_ablation() {
    std::printf("\n================================================================================\n");
    std::printf("PART 1: Interleaved A/B Cold-L2 384-Expert (H=5120, I_rank=576) 0-ULP + Latency\n");
    std::printf("================================================================================\n");

    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    build_cold384_single_rank(arena, weights, 1);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 4;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = 1;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, {}, {}, &err), err.c_str());

    // 48 MiB L2 flush buffer (> 24 MiB GB10 L2!)
    constexpr size_t kFlushBytes = 48u * 1024u * 1024u;
    uint4* d_flush = static_cast<uint4*>(arena.alloc(kFlushBytes));

    struct CaseSpec {
        const char* name;
        int l2pin, m96, discard, zipf;
    };
    const CaseSpec cases[] = {
        {"ONLY W2_L2PIN=1",       1, 0, 0, 0},
        {"ONLY W1W3_M96=1",       0, 1, 0, 0},
        {"ONLY DISCARD_L2=1",     0, 0, 1, 0},
        {"ONLY W2_ZIPF=1",        0, 0, 0, 1},
        {"ALL 4 ON",              1, 1, 1, 1},
    };

    struct ShapeSpec { int M; int binv; int iters; };
    const ShapeSpec shapes[] = {
        {1024,  1, 3},
        {1024,  0, 5},
        {4096,  1, 5},
        {8192,  1, 5},
        {16384, 1, 4},
    };

    for (const auto& sh : shapes) {
        const int M = sh.M;
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            toks[i] = (i * 17 + 3) % 2048;
            pos[i]  = i;
        }
        const size_t h4_elems = static_cast<size_t>(M) * 4u * ds41::kHiddenSize;
        std::vector<uint16_t> ref_h4(h4_elems);
        std::vector<uint16_t> cur_h4(h4_elems);

        // Capture exact BASE reference once
        set_p15q_envs(0, 0, 0, 0, 0, sh.binv);
        rt.kv_pool().reset_slot(0);
        rt.set_op_profiler(nullptr);
        {
            ds41::runtime::ForwardOutput out{};
            out.skip_lm_head = true;
            out.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(ref_h4.data());
            CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &out,
                                         nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                       err.c_str());
        }

        std::printf("\n--- M=%d, BINV=%d (Interleaved A/B Cold-L2, 384 distinct experts, %d pairs) ---\n",
                    M, sh.binv, sh.iters);
        std::printf("  %-18s | w1w3 B->T (ms)  | w2 B->T (ms)    | moe B->T (ms)   | 20L delta | 40L delta | bit_diffs\n", "Toggle");

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto& cs = cases[ci];
            // 0-ULP check first
            set_p15q_envs(cs.l2pin, cs.m96, cs.discard, 0, cs.zipf, sh.binv);
            rt.kv_pool().reset_slot(0);
            rt.set_op_profiler(nullptr);
            {
                ds41::runtime::ForwardOutput out{};
                out.skip_lm_head = true;
                out.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(cur_h4.data());
                CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &out,
                                             nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                           err.c_str());
            }
            size_t bit_diffs = 0;
            for (size_t i = 0; i < h4_elems; ++i) {
                if (ref_h4[i] != cur_h4[i]) ++bit_diffs;
            }
            CHECK_TRUE(bit_diffs == 0, "NON-ZERO BIT DIFF in Part 1!");

            // Interleaved A/B pairs (zero thermal drift!)
            std::vector<double> bw1, tw1, bw2, tw2, btot, ttot, dtot;
            auto run_one = [&](int l2pin, int m96, int discard, int zipf, uint32_t seed, ds41::runtime::RuntimeOpProfile& prof) {
                set_p15q_envs(l2pin, m96, discard, 0, zipf, sh.binv);
                flush_l2_kernel<<<256, 256, 0, rt.stream()>>>(d_flush, kFlushBytes / 16u, seed);
                CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
                rt.kv_pool().reset_slot(0);
                rt.set_op_profiler(&prof);
                ds41::runtime::ForwardOutput tout{};
                tout.skip_lm_head = true;
                CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &tout,
                                             nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                           err.c_str());
                rt.set_op_profiler(nullptr);
            };
            for (int it = 0; it < sh.iters; ++it) {
                ds41::runtime::RuntimeOpProfile pb{}, pt{};
                if ((it & 1) == 0) {
                    run_one(0, 0, 0, 0, static_cast<uint32_t>(it * 17 + 1), pb);
                    run_one(cs.l2pin, cs.m96, cs.discard, cs.zipf, static_cast<uint32_t>(it * 17 + 2), pt);
                } else {
                    run_one(cs.l2pin, cs.m96, cs.discard, cs.zipf, static_cast<uint32_t>(it * 17 + 3), pt);
                    run_one(0, 0, 0, 0, static_cast<uint32_t>(it * 17 + 4), pb);
                }
                const double mb = pb.moe_router_csr_ms + pb.moe_shared_ms + pb.moe_routed_w1w3_ms + pb.moe_routed_w2_ms;
                const double mt = pt.moe_router_csr_ms + pt.moe_shared_ms + pt.moe_routed_w1w3_ms + pt.moe_routed_w2_ms;
                bw1.push_back(pb.moe_routed_w1w3_ms); tw1.push_back(pt.moe_routed_w1w3_ms);
                bw2.push_back(pb.moe_routed_w2_ms);   tw2.push_back(pt.moe_routed_w2_ms);
                btot.push_back(mb);                  ttot.push_back(mt);
                dtot.push_back(mt - mb);
            }
            auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double mw1b = med(bw1), mw1t = med(tw1);
            const double mw2b = med(bw2), mw2t = med(tw2);
            const double mtb  = med(btot), mtt = med(ttot);
            const double md   = med(dtot);
            std::printf("  %-18s | %6.3f -> %6.3f | %6.3f -> %6.3f | %6.3f -> %6.3f | %+8.2f | %+8.2f | %zu / %zu\n",
                        cs.name, mw1b, mw1t, mw2b, mw2t, mtb, mtt, md * 20.0, md * 40.0, bit_diffs, h4_elems);
            std::fflush(stdout);
        }
    }
    rt.destroy();
}

// ============================================================================
// Part 1B: 4-Layer Back-to-Back Cold-Weights Amortized Interleaved A/B
//          (W2_L2PIN, DISCARD_L2, W2_ZIPF, NO inter-layer flush!)
// ============================================================================
void run_part1b_4layer_discard_ab() {
    std::printf("\n================================================================================\n");
    std::printf("PART 1B: 4-Layer Back-to-Back Cold-Weights Interleaved A/B (L2PIN, DISCARD, ZIPF)\n");
    std::printf("================================================================================\n");

    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    build_cold384_single_rank(arena, weights, 4); // 4 distinct 384-expert layers (~7 GiB)

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = 4;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, {}, {}, &err), err.c_str());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    struct TSpec { const char* name; int l2pin, discard, zipf; };
    const TSpec tests[] = {
        {"ONLY W2_L2PIN=1",   1, 0, 0},
        {"ONLY DISCARD_L2=1", 0, 1, 0},
        {"ONLY W2_ZIPF=1",    0, 0, 1},
        {"L2PIN+DISC+ZIPF",   1, 1, 1},
    };

    for (int M : {4096, 8192, 16384}) {
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) { toks[i] = (i * 19 + 11) % 2048; pos[i] = i; }
        const int n_pairs = (M >= 16384) ? 3 : 5;

        auto run_4l = [&](int l2pin, int discard, int zipf, float& total_ms, double& moe_ms, double& w2_ms) {
            set_p15q_envs(l2pin, 0, discard, 0, zipf, 1);
            rt.kv_pool().reset_slot(0);
            ds41::runtime::RuntimeOpProfile prof{};
            rt.set_op_profiler(&prof);
            ds41::runtime::ForwardOutput out{};
            out.skip_lm_head = true;
            CHECK_CUDA(cudaEventRecord(ev0, rt.stream()));
            CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &out,
                                         nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                       err.c_str());
            CHECK_CUDA(cudaEventRecord(ev1, rt.stream()));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev0, ev1));
            rt.set_op_profiler(nullptr);
            moe_ms = prof.moe_router_csr_ms + prof.moe_shared_ms + prof.moe_routed_w1w3_ms + prof.moe_routed_w2_ms;
            w2_ms  = prof.moe_routed_w2_ms;
        };

        // Warmup
        float df = 0.0f; double dm = 0.0, dw = 0.0;
        run_4l(0, 0, 0, df, dm, dw);

        std::printf("\n  --- 4-Layer Back-to-Back M=%d (%d interleaved pairs) ---\n", M, n_pairs);
        for (const auto& ts : tests) {
            std::vector<double> b_tot, t_tot, d_tot, b_moe, t_moe, d_moe, b_w2, t_w2, d_w2;
            for (int it = 0; it < n_pairs; ++it) {
                float fb = 0.0f, ft = 0.0f; double mb = 0.0, mt = 0.0, wb = 0.0, wt = 0.0;
                if ((it & 1) == 0) { run_4l(0, 0, 0, fb, mb, wb); run_4l(ts.l2pin, ts.discard, ts.zipf, ft, mt, wt); }
                else               { run_4l(ts.l2pin, ts.discard, ts.zipf, ft, mt, wt); run_4l(0, 0, 0, fb, mb, wb); }
                b_tot.push_back(fb); t_tot.push_back(ft); d_tot.push_back(ft - fb);
                b_moe.push_back(mb); t_moe.push_back(mt); d_moe.push_back(mt - mb);
                b_w2.push_back(wb);  t_w2.push_back(wt);  d_w2.push_back(wt - wb);
            }
            auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double bt = med(b_tot), tt = med(t_tot), dt = med(d_tot);
            const double bm = med(b_moe), tm = med(t_moe), dmd = med(d_moe);
            const double bw = med(b_w2),  tw = med(t_w2),  dw2 = med(d_w2);
            std::printf("  %-18s | Wall4L: %7.2f->%7.2f (20L=%+6.2f) | MoE4L: %6.2f->%6.2f (20L=%+6.2f) | W2_4L: %6.2f->%6.2f (20L=%+6.2f)\n",
                        ts.name, bt, tt, dt * 5.0, bm, tm, dmd * 5.0, bw, tw, dw2 * 5.0);
            std::fflush(stdout);
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    rt.destroy();
}

// ============================================================================
// Part 2: 4-Rank TP4 SP Prefill 0-ULP Parity (CQSP64={0,1}, PingPong={0,1},
//         SP_W2_OVERLAP=1, Strided Causal Encoder Indexer + Per-Rank Skew!)
// ============================================================================
void run_part2_tp4_sp_and_strided_idx() {
    std::printf("\n================================================================================\n");
    std::printf("PART 2: 4-Rank TP4 SP Prefill 0-ULP Parity & Strided Causal Encoder Indexer\n");
    std::printf("================================================================================\n");

    Arena arena;
    std::array<ds41::runtime::Ds41ModelWeights, 4> weights;
    build_synthetic_4rank_tp4(arena, weights, 3); // L0, L1, L2 (L2 is KV+Index source ratio=2!)

    InProcessTp4Comm comm;
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 16384;
    cfg.max_batch_tokens = 8192;
    cfg.start_layer = 0;
    cfg.end_layer = 3;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rts[r].init(&weights[r], cfg, comm.make_hooks(r), {}, &err), err.c_str());
    }

    auto run_4rank = [&](int M, int cqsp64, int pingpong, int all_on, bool serialize_ranks,
                         std::vector<uint16_t>& out_h4_r0,
                         std::array<double, 4>* out_idx_ms = nullptr) {
        comm.set_serialize_ranks(serialize_ranks);
        setenv("DS41_SP_PREFILL", "1", 1);
        setenv("DS41_SP_W2_OVERLAP", "1", 1);
        setenv("DS41_ENC_CQSP64", cqsp64 ? "1" : "0", 1);
        setenv("DS41_PREFILL_PINGPONG", pingpong ? "1" : "0", 1);
        set_p15q_envs(all_on, all_on, all_on, all_on, all_on, /*binv=*/1);

        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            toks[i] = (i * 29 + 7) % (2048 * 4);
            pos[i]  = i;
        }
        out_h4_r0.assign(static_cast<size_t>(M) * 4u * ds41::kHiddenSize, 0u);
        std::array<std::thread, 4> ths;
        std::array<std::string, 4> errs;
        std::array<bool, 4> oks{};
        std::array<ds41::runtime::RuntimeOpProfile, 4> profs{};

        for (int r = 0; r < 4; ++r) {
            ths[r] = std::thread([&, r]() {
                comm.begin_rank_turn(r);
                rts[r].kv_pool().reset_slot(0);
                rts[r].set_op_profiler(out_idx_ms ? &profs[r] : nullptr);
                ds41::runtime::ForwardOutput fo{};
                fo.skip_lm_head = true;
                if (r == 0) {
                    fo.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(out_h4_r0.data());
                }
                oks[r] = rts[r].forward_tokens(
                    slots.data(), toks.data(), pos.data(), M, nullptr, &fo,
                    nullptr, nullptr, &errs[r], static_cast<uint32_t>(M));
                rts[r].set_op_profiler(nullptr);
                comm.end_rank_turn(r);
            });
        }
        for (int r = 0; r < 4; ++r) {
            ths[r].join();
            CHECK_TRUE(oks[r], errs[r].c_str());
            if (out_idx_ms) (*out_idx_ms)[r] = profs[r].attn_idx_ms;
        }
        comm.set_serialize_ranks(false);
    };

    const struct ModeSpec { const char* label; int M; int cqsp64; int pingpong; } modes[] = {
        {"SP SingleBatch (CQSP64=0, W2_OVERLAP=1)", 4096, 0, 0},
        {"SP SingleBatch (CQSP64=1, W2_OVERLAP=1)", 4096, 1, 0},
        {"SP PingPong    (CQSP64=0)",               4096, 0, 1},
        {"SP PingPong    (CQSP64=1)",               4096, 1, 1},
        {"SP SingleBatch (CQSP64=0, M=8192)",       8192, 0, 0},
        {"SP SingleBatch (CQSP64=1, M=8192)",       8192, 1, 0},
    };

    for (const auto& m : modes) {
        std::vector<uint16_t> ref_h4, new_h4;
        run_4rank(m.M, m.cqsp64, m.pingpong, 0, false, ref_h4, nullptr);
        run_4rank(m.M, m.cqsp64, m.pingpong, 1, false, new_h4, nullptr);
        size_t diffs = 0;
        for (size_t i = 0; i < ref_h4.size(); ++i) {
            if (ref_h4[i] != new_h4[i]) ++diffs;
        }
        std::printf("  %-42s | diffs=%zu / %zu\n", m.label, diffs, ref_h4.size());
        std::fflush(stdout);
        CHECK_TRUE(diffs == 0, "NON-ZERO BIT DIFF in Part 2 TP4 SP Prefill!");
    }

    // Uncontended single-Spark GPU timing of Strided Causal Encoder Indexer
    // on BOTH L2 (ratio=2, M=4K/8K/16K -> c_len=2K/4K/8K) and L20 (ratio=1, M=8K/16K -> c_len=8K/16K)!
    // Uses serialized rank turns so ONLY 1 rank executes GPU kernels at any instant (zero contention!).
    std::printf("\n  --- Uncontended Per-Rank GPU Indexer Timing (OFF vs ON, 0-ULP verified on L2 & L20!) ---\n");
    for (int r = 0; r < 4; ++r) rts[r].destroy();

    struct IdxBenchSpec { int layer; int M; int cqsp64; const char* tag; };
    const IdxBenchSpec idx_specs[] = {
        { 2,  4096, 0, "L2  (ratio=2, c_len=2048,  M=4096,  CQSP64=0)"},
        { 2,  8192, 1, "L2  (ratio=2, c_len=4096,  M=8192,  CQSP64=1)"},
        { 2, 16384, 1, "L2  (ratio=2, c_len=8192,  M=16384, CQSP64=1)"},
        {20,  8192, 0, "L20 (ratio=1, c_len=8192,  M=8192,  full+cand)"},
        {20, 16384, 0, "L20 (ratio=1, c_len=16384, M=16384, full+cand)"},
    };
    for (const auto& sp : idx_specs) {
        ds41::runtime::ForwardConfig lcfg{};
        lcfg.max_slots = 2;
        lcfg.kv_pool_tokens = 16384;
        lcfg.max_batch_tokens = sp.M;
        lcfg.start_layer = sp.layer;
        lcfg.end_layer = sp.layer + 1;
        lcfg.run_embed = true;
        lcfg.run_lm_head = false;
        std::array<ds41::runtime::Ds41Tp4Runtime, 4> lrts;
        for (int r = 0; r < 4; ++r) {
            std::string err;
            CHECK_TRUE(lrts[r].init(&weights[r], lcfg, comm.make_hooks(r), {}, &err), err.c_str());
        }

        auto run_one = [&](int strided, bool ser, std::vector<uint16_t>* out_h4,
                           std::array<double, 4>& idx_seg, double& crit_ms) {
            comm.set_serialize_ranks(ser);
            setenv("DS41_SP_PREFILL", "1", 1);
            setenv("DS41_SP_W2_OVERLAP", "1", 1);
            setenv("DS41_ENC_CQSP64", sp.cqsp64 ? "1" : "0", 1);
            setenv("DS41_PREFILL_PINGPONG", "0", 1);
            set_p15q_envs(0, 0, 0, strided, 0, 1);

            std::vector<int32_t> slots(sp.M, 0), toks(sp.M), pos(sp.M);
            for (int i = 0; i < sp.M; ++i) { toks[i] = (i * 29 + 7) % (2048 * 4); pos[i] = i; }
            if (out_h4) out_h4->assign(static_cast<size_t>(sp.M) * 4u * ds41::kHiddenSize, 0u);
            std::array<std::thread, 4> ths;
            std::array<std::string, 4> errs;
            std::array<bool, 4> oks{};
            for (int r = 0; r < 4; ++r) {
                ths[r] = std::thread([&, r]() {
                    comm.begin_rank_turn(r);
                    lrts[r].kv_pool().reset_slot(0);
                    ds41::runtime::ForwardOutput fo{};
                    fo.skip_lm_head = true;
                    if (r == 0 && out_h4) fo.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(out_h4->data());
                    oks[r] = lrts[r].forward_tokens(
                        slots.data(), toks.data(), pos.data(), sp.M, nullptr, &fo,
                        nullptr, nullptr, &errs[r], static_cast<uint32_t>(sp.M));
                    comm.end_rank_turn(r);
                });
            }
            for (int r = 0; r < 4; ++r) { ths[r].join(); CHECK_TRUE(oks[r], errs[r].c_str()); }

            crit_ms = 0.0;
            idx_seg = {0.0, 0.0, 0.0, 0.0};
            if (ser) {
                const size_t nseg = comm.rank_segs(0).size();
                double best_span = -1.0;
                for (size_t s = 0; s < nseg; ++s) {
                    double mx = 0.0;
                    for (int r = 0; r < 4; ++r) mx = std::max(mx, comm.rank_segs(r)[s]);
                    crit_ms += mx;
                    if (strided) {
                        if (s > 0 && std::strcmp(comm.rank_tags(0)[s - 1], "A2A") == 0 &&
                            (std::strcmp(comm.rank_tags(0)[s], "A2A") == 0 ||
                             std::strcmp(comm.rank_tags(0)[s], "AG") == 0)) {
                            for (int r = 0; r < 4; ++r) idx_seg[r] = comm.rank_segs(r)[s];
                            break;
                        }
                    } else {
                        const double skew = comm.rank_segs(3)[s] - comm.rank_segs(0)[s];
                        if (skew > best_span) {
                            best_span = skew;
                            for (int r = 0; r < 4; ++r) idx_seg[r] = comm.rank_segs(r)[s];
                        }
                    }
                }
            }
            comm.set_serialize_ranks(false);
        };

        // 0-ULP parity check on this exact layer + M!
        std::vector<uint16_t> h4_off, h4_on;
        std::array<double, 4> d0{}, d1{};
        double c0 = 0.0, c1 = 0.0;
        run_one(0, false, &h4_off, d0, c0);
        run_one(1, false, &h4_on,  d1, c1);
        size_t diffs = 0;
        for (size_t i = 0; i < h4_off.size(); ++i) if (h4_off[i] != h4_on[i]) ++diffs;
        CHECK_TRUE(diffs == 0, "NON-ZERO BIT DIFF in L2/L20 Strided Indexer check!");

        // Interleaved 3 pairs of uncontended GPU timing
        std::vector<double> off_max_v, on_max_v, delta_v;
        std::array<double, 4> last_off{}, last_on{};
        for (int it = 0; it < 3; ++it) {
            std::array<double, 4> io{}, in{};
            double co = 0.0, cn = 0.0;
            if ((it & 1) == 0) { run_one(0, true, nullptr, io, co); run_one(1, true, nullptr, in, cn); }
            else               { run_one(1, true, nullptr, in, cn); run_one(0, true, nullptr, io, co); }
            const double mo = std::max({io[0], io[1], io[2], io[3]});
            const double mn = std::max({in[0], in[1], in[2], in[3]});
            off_max_v.push_back(mo); on_max_v.push_back(mn); delta_v.push_back(mn - mo);
            last_off = io; last_on = in;
        }
        std::sort(off_max_v.begin(), off_max_v.end());
        std::sort(on_max_v.begin(), on_max_v.end());
        std::sort(delta_v.begin(), delta_v.end());
        const double med_off = off_max_v[1], med_on = on_max_v[1], med_d = delta_v[1];
        std::printf("  %s | diffs=0 | IdxMax: %6.2f -> %6.2f ms (delta=%+6.2f ms, speedup=%.2fx)\n",
                    sp.tag, med_off, med_on, med_d, (med_on > 0.0) ? (med_off / med_on) : 0.0);
        std::printf("      OFF R0..R3=[%.2f, %.2f, %.2f, %.2f]  ON R0..R3=[%.2f, %.2f, %.2f, %.2f]\n",
                    last_off[0], last_off[1], last_off[2], last_off[3],
                    last_on[0], last_on[1], last_on[2], last_on[3]);
        std::fflush(stdout);
        for (int r = 0; r < 4; ++r) lrts[r].destroy();
    }
}

// ============================================================================
// Part 3: Real `rank0.ds41` Pack 0-ULP Verification (Hybrid Scales + Real Wts!)
// ============================================================================
void run_part3_real_pack() {
    const char* path = "/tmp/ds41_p11a_e2e/rank0.ds41";
    std::ifstream probe(path, std::ios::binary);
    if (!probe.good()) {
        std::printf("\n[PART 3] Real rank0.ds41 not found at %s (skipping)\n", path);
        return;
    }
    probe.close();

    std::printf("\n================================================================================\n");
    std::printf("PART 3: Real rank0.ds41 Pack (%s) 0-ULP Parity (M=1024, 4096)\n", path);
    std::printf("================================================================================\n");

    ds41::pack::PackVmmLoader loader;
    std::string err;
    CHECK_TRUE(loader.load_file(path, false), "PackVmmLoader::load_file failed");

    ds41::runtime::Ds41ModelWeights weights;
    // Detect rank/world_size=1 vs 4 from pack (bind_from_pack with world_size=1 for single-GPU test!)
    CHECK_TRUE(weights.bind_from_pack(loader, 0, 1, /*require_all_40=*/false, &err), err.c_str());

    int first_l = -1, last_l = -1;
    for (int L = 0; L < ds41::kNumLayers; ++L) {
        if (weights.has_layer(L)) {
            if (first_l < 0) first_l = L;
            last_l = L;
        }
    }
    std::printf("  Bound real pack layers [%d..%d] (num_bound=%d, I_rank=%d, hybrid_s1=%d, hybrid_s2=%d)\n",
                first_l, last_l, weights.num_bound_layers(),
                weights.layer(first_l).experts.inter_per_rank,
                static_cast<int>(weights.layer(first_l).experts.is_hybrid_s1),
                static_cast<int>(weights.layer(first_l).experts.is_hybrid_s2));
    CHECK_TRUE(first_l >= 0, "No layers bound in real rank0.ds41!");

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = 4096;
    cfg.start_layer = first_l;
    cfg.end_layer = last_l + 1;
    cfg.run_embed = true;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    CHECK_TRUE(rt.init(&weights, cfg, {}, {}, &err), err.c_str());

    for (const auto& sc : std::vector<std::pair<int, int>>{{1024, 1}, {1024, 0}, {4096, 1}}) {
        const int M = sc.first;
        const int binv = sc.second;
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            toks[i] = (i * 31 + 5) % std::max(1, weights.embed_weight().rows);
            pos[i]  = i;
        }
        const size_t h4_elems = static_cast<size_t>(M) * 4u * ds41::kHiddenSize;
        std::vector<uint16_t> ref_h4(h4_elems), new_h4(h4_elems);

        set_p15q_envs(0, 0, 0, 0, 0, binv);
        rt.kv_pool().reset_slot(0);
        ds41::runtime::ForwardOutput o0{};
        o0.skip_lm_head = true;
        o0.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(ref_h4.data());
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &o0,
                                     nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                   err.c_str());

        // Check DEFAULT (unset envs) as well as ALL ON vs ALL OFF!
        unsetenv("DS41_PREFILL_W2_L2PIN");
        unsetenv("DS41_PREFILL_W1W3_M96");
        unsetenv("DS41_PREFILL_DISCARD_L2");
        unsetenv("DS41_STRIDED_ENC_INDEXER");
        unsetenv("DS41_W2_ZIPF_INTERLEAVE");
        setenv("DS41_BATCH_INVARIANT_EXACT", binv ? "1" : "0", 1);
        rt.kv_pool().reset_slot(0);
        ds41::runtime::ForwardOutput odef{};
        odef.skip_lm_head = true;
        odef.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(new_h4.data());
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &odef,
                                     nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                   err.c_str());
        size_t def_diffs = 0;
        for (size_t i = 0; i < h4_elems; ++i) {
            if (ref_h4[i] != new_h4[i]) ++def_diffs;
        }
        CHECK_TRUE(def_diffs == 0, "NON-ZERO BIT DIFF on REAL rank0.ds41 (DEFAULT)!");

        set_p15q_envs(1, 1, 1, 1, 1, binv);
        rt.kv_pool().reset_slot(0);
        ds41::runtime::ForwardOutput o1{};
        o1.skip_lm_head = true;
        o1.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(new_h4.data());
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M, nullptr, &o1,
                                     nullptr, nullptr, &err, static_cast<uint32_t>(M)),
                   err.c_str());

        size_t diffs = 0;
        for (size_t i = 0; i < h4_elems; ++i) {
            if (ref_h4[i] != new_h4[i]) ++diffs;
        }
        std::printf("  Real rank0.ds41 M=%4d BINV=%d | DEFAULT diffs=%zu, ALL ON diffs=%zu / %zu\n",
                    M, binv, def_diffs, diffs, h4_elems);
        std::fflush(stdout);
        CHECK_TRUE(diffs == 0, "NON-ZERO BIT DIFF on REAL rank0.ds41!");
    }
    rt.destroy();
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (SM %d.%d, SMs=%d, L2=%.1f MiB, persistL2=%.1f MiB, policyWin=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.persistingL2CacheMaxSize / (1024.0 * 1024.0),
                prop.accessPolicyMaxWindowSize / (1024.0 * 1024.0));

    const char* only = std::getenv("DS41_P15Q_TEST_PART");
    if (!only || std::strcmp(only, "1") == 0)  run_part1_cold384_ablation();
    if (!only || std::strcmp(only, "1b") == 0) run_part1b_4layer_discard_ab();
    if (!only || std::strcmp(only, "2") == 0)  run_part2_tp4_sp_and_strided_idx();
    if (!only || std::strcmp(only, "3") == 0)  run_part3_real_pack();

    std::printf("\n=== PASS 15Q PREFILL WIRE GPU SUITE: ALL 0-ULP CHECKS PASSED! ===\n");
    return 0;
}

// ============================================================================
// tests/test_pass15r_pf4k_gpu.cu — Pass 15R GB10 CUDA Verification & Benchmark
//
// Mode "--parity":
//   Full 4-rank in-process TP4/SP4 0-ULP bit-exact verification for arbitrary-M
//   (M % 4 in {1, 2, 3}: 4097, 4098, 4099, 4161, 8193, 16258 + 2-chunk odd-p0)
//   across SingleBatch (Mode 0) == Mode 1 == Mode 2 AND CQSP-64 in {0, 1}!
//
// Mode "--bench":
//   Real cold 384-expert 4-layer (L0..L3, 7.0 GiB cold DRAM weights) GB10
//   silicon benchmark with:
//     (a) Pure Compute (0-ns collectives) + full [ds41_ops] breakdown
//     (b) Realistic 200G ConnectX-7 RoCE + 8-CTA 32KB-SMEM `comm_stream_`
//         concurrent overlap simulation using Blackwell `%globaltimer`!
//   Compares SingleBatch (4-band, 2-band, non-overlapped, SM_RESERVE=0/4/8),
//   Ping-Pong Mode 1, and Ping-Pong Mode 2 at M=4096, 4161, 8192!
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

// ============================================================================
// Deterministic GPU Fill Kernels & Arena
// ============================================================================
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

// Realistic 200G ConnectX-7 RoCE comm-stream occupancy & wire-time emulator:
// Launches `comm_ctas` CTAs with 32 KB dynamic SMEM (matching GpuDirectRing!)
// burning exact `dur_ns` wall nanoseconds via Blackwell `%globaltimer`.
__global__ void roce_wire_emu_kernel(uint64_t dur_ns, volatile uint32_t* sink) {
    extern __shared__ uint8_t sm_comm[];
    if (threadIdx.x == 0) {
        sm_comm[0] = static_cast<uint8_t>(blockIdx.x);
        uint64_t t0 = 0, t1 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        } while (t1 - t0 < dur_ns);
        if (blockIdx.x == 0 && sink) {
            *sink = static_cast<uint32_t>(t1 - t0) + sm_comm[0];
        }
    }
}

__global__ void bench_rs_f32_to_bf16_q0_kernel(const float* __restrict__ in_f32, uint16_t* __restrict__ out_bf16, size_t q_elems) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < q_elems; i += stride) {
        __nv_bfloat16 b = __float2bfloat16(in_f32[i]);
        out_bf16[i] = *reinterpret_cast<uint16_t*>(&b);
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

// ============================================================================
// Part 1: In-Process 4-Rank Lockstep Comm + Unsharded CQSP-64 Capable Weights
// ============================================================================
class InProcessTp4CommFull {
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
        h.alltoall_bytes = [this, rank](
            const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t
        ) -> bool {
            return this->do_alltoall_bytes(rank, d_in_4q, d_out_4q, qb, s);
        };
        h.allreduce_argmax = [this, rank](ds41::runtime::DistributedArgmaxCandidate* cands, int M, uint32_t) -> bool {
            return this->do_argmax(rank, cands, M);
        };
        return h;
    }

private:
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
                ar_res_[i] = bf16_ag ? ds41::comm::bf16_to_float(ds41::comm::float_to_bf16_rn(sum)) : sum;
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
                    const float s01 = rs_host_[0][base + i] + rs_host_[1][base + i];
                    const float s23 = rs_host_[2][base + i] + rs_host_[3][base + i];
                    rs_out_[r][i] = ds41::comm::float_to_bf16_rn(s01 + s23);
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

    bool do_alltoall_bytes(int rank, const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s) {
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        a2a_in_[rank].resize(4u * qb);
        if (cudaMemcpy(a2a_in_[rank].data(), d_in_4q, 4u * qb, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        barrier([&]() {
            for (int dst = 0; dst < W; ++dst) {
                a2a_out_[dst].resize(4u * qb);
                for (int src = 0; src < W; ++src) {
                    std::memcpy(a2a_out_[dst].data() + static_cast<size_t>(src) * qb,
                                a2a_in_[src].data() + static_cast<size_t>(dst) * qb, qb);
                }
            }
        });
        if (cudaMemcpyAsync(d_out_4q, a2a_out_[rank].data(), 4u * qb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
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
        std::memcpy(cands, arg_out_.data(), static_cast<size_t>(M) * sizeof(ds41::runtime::DistributedArgmaxCandidate));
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
    std::array<std::vector<uint8_t>, W> a2a_in_;
    std::array<std::vector<uint8_t>, W> a2a_out_;
    std::array<std::vector<ds41::runtime::DistributedArgmaxCandidate>, W> arg_in_;
    std::vector<ds41::runtime::DistributedArgmaxCandidate> arg_out_;
};

void build_synthetic_4rank_unsharded_cqsp64(
    Arena& arena,
    std::array<ds41::runtime::Ds41ModelWeights, 4>& weights,
    int num_layers
) {
    const int H = ds41::kHiddenSize;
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
    auto wqa = mk_fp8(ds41::kQLoraRank, H, 0x201u);
    auto wkv = mk_fp8(ds41::kHeadDim, H, 0x202u);
    auto idx_wqb = mk_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, 0x203u);
    // Full unsharded wq_b [64*512, 1280], wo_a [8*1024, 4096], wo_b [5120, 8192], attn_sink [64]
    // -> activates BOTH CQSP-64=0 (TP4-16) AND CQSP-64=1 (64-head token-owner) with 0 boot AllGather!
    auto wqb_full = mk_fp8(ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank, 0x281u);
    auto woa_full = mk_fp8(ds41::kOGroups * ds41::kOLoraRank, 4096, 0x282u);
    auto wob_full = mk_fp8(H, 8192, 0x299u);
    auto* sink_full = mk_bf16(ds41::kNumHeads, 0x287u, 0.1f);
    auto* qn_p = mk_bf16(ds41::kQLoraRank, 0x204u, 0.5f);
    auto* kvn_p = mk_bf16(ds41::kHeadDim, 0x205u, 0.5f);
    auto* cwkv_p = mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, 0x206u, 0.08f);
    auto* cnorm_p = mk_bf16(ds41::kHeadDim, 0x207u, 0.5f);
    auto* cwgate_p = mk_bf16(static_cast<size_t>(ds41::kHeadDim) * H, 0x208u, 0.05f);
    auto* idx_wk_p = mk_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, 0x209u, 0.1f);
    auto* idx_kn_p = mk_bf16(ds41::kIndexHeadDim, 0x20Au, 0.5f);
    auto* idx_wp_p = mk_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, 0x20Bu, 0.05f);
    auto* gate_w_p = mk_bf16(static_cast<size_t>(E) * H, 0x20Cu, 0.08f);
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
        exp_r[r].d_w1_ptrs = arena.upload(w1p); exp_r[r].d_w3_ptrs = arena.upload(w3p); exp_r[r].d_w2_ptrs = arena.upload(w2p);
        exp_r[r].d_s1_ptrs = arena.upload(s1p); exp_r[r].d_s3_ptrs = arena.upload(s3p); exp_r[r].d_s2_ptrs = arena.upload(s2p);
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

    for (int L = 0; L < num_layers; ++L) {
        for (int r = 0; r < 4; ++r) {
            ds41::runtime::LayerWeights lw{};
            lw.layer_id = L; lw.bound = true;
            lw.hc_attn_fn    = {hc_attn_fn_p, ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_attn_scale = {hc_sc_p,      ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_attn_base  = {hc_base_p,    ds41::pack::DTYPE_F32, 24, 1};
            lw.hc_ffn_fn     = {hc_ffn_fn_p,  ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_ffn_scale  = {hc_sc_p,      ds41::pack::DTYPE_F32, 3, 1};
            lw.hc_ffn_base   = {hc_base_p,    ds41::pack::DTYPE_F32, 24, 1};
            lw.attn_norm     = {anorm_p,      ds41::pack::DTYPE_BF16, H, 1};
            lw.ffn_norm      = {ffnorm_p,     ds41::pack::DTYPE_BF16, H, 1};
            lw.wq_a = wqa; lw.q_norm = {qn_p, ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
            lw.wq_b = wqb_full; lw.wkv = wkv; lw.kv_norm = {kvn_p, ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.attn_sink = {sink_full, ds41::pack::DTYPE_BF16, ds41::kNumHeads, 1};
            lw.wo_a = woa_full; lw.wo_b = wob_full;
            lw.attn_sharded_in_pack = false;
            lw.comp_wkv = {cwkv_p, ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm = {cnorm_p, ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.comp_wgate = {cwgate_p, ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.idx_wk = {idx_wk_p, ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
            lw.idx_k_norm = {idx_kn_p, ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
            lw.idx_wq_b = idx_wqb;
            lw.idx_weights_proj = {idx_wp_p, ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
            lw.ffn_gate_weight = {gate_w_p, ds41::pack::DTYPE_BF16, E, H};
            lw.ffn_gate_bias = {gate_b_p, ds41::pack::DTYPE_F32, E, 1};
            lw.shared_w1 = sh1_r[r]; lw.shared_w3 = sh3_r[r]; lw.shared_w2 = sh2_r[r];
            lw.shared_replicated = false;
            lw.experts = exp_r[r];
            weights[r].set_manual_layer(L, lw);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

struct RunOut {
    std::array<std::vector<uint16_t>, 4> streams4;
    std::array<std::vector<uint16_t>, 4> win_ring;
    std::array<std::vector<float>, 4>    local_logits;
    std::array<int32_t, 4>               last_tok{};
    double                               wall_ms = 0.0;
};

RunOut run_parity_case(
    std::array<ds41::runtime::Ds41Tp4Runtime, 4>& rts,
    int M, int num_chunks, int pp_mode, int cqsp64
) {
    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_SP_MIN_M", "256", 1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
    setenv("DS41_ENC_CQSP64", cqsp64 ? "1" : "0", 1);
    char mbuf[8];
    std::snprintf(mbuf, sizeof(mbuf), "%d", pp_mode);
    setenv("DS41_PREFILL_PINGPONG", mbuf, 1);

    RunOut res;
    const int V_local = 2048;
    const size_t win_elems = static_cast<size_t>(rts[0].kv_pool().num_layers()) * ds41::kSwaWindow * ds41::kHeadDim;
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(rts[r].kv_pool().reset_slot(0), "reset_slot failed");
        res.streams4[r].assign(static_cast<size_t>(M) * 4u * ds41::kHiddenSize, 0u);
        res.win_ring[r].assign(win_elems, 0u);
        res.local_logits[r].assign(V_local, 0.0f);
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < num_chunks; ++ch) {
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int m = 0; m < M; ++m) {
            const int gpos = ch * M + m;
            toks[m] = (gpos * 131 + 17) % (V_local * 4);
            pos[m] = gpos;
        }
        std::array<std::thread, 4> threads;
        for (int r = 0; r < 4; ++r) {
            threads[r] = std::thread([&, r]() {
                ds41::runtime::ForwardOutput fout{};
                fout.lm_head_last_row_only = true;
                if (ch + 1 == num_chunks) {
                    fout.h_streams4_bf16_out = reinterpret_cast<__nv_bfloat16*>(res.streams4[r].data());
                    fout.h_local_logits_out = res.local_logits[r].data();
                    fout.h_local_logits_rows = 1;
                } else {
                    fout.skip_lm_head = true;
                }
                std::string err;
                const bool ok = rts[r].forward_tokens(
                    slots.data(), toks.data(), pos.data(), M, nullptr, &fout,
                    nullptr, nullptr, &err, 0u);
                if (!ok) {
                    std::fprintf(stderr, "Rank %d forward_tokens failed: %s\n", r, err.c_str());
                    std::exit(1);
                }
                if (ch + 1 == num_chunks) {
                    res.last_tok[r] = fout.sampled[static_cast<size_t>(M - 1)].token_id;
                }
            });
        }
        for (auto& t : threads) t.join();
    }
    res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaMemcpy(res.win_ring[r].data(), rts[r].kv_pool().d_win_ring(),
                              win_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    return res;
}

void check_exact(const RunOut& ref, const RunOut& got, const char* tag) {
    size_t h4_diffs = 0, win_diffs = 0, logit_diffs = 0;
    float max_abs_h4 = 0.0f, max_abs_logit = 0.0f;
    for (int r = 0; r < 4; ++r) {
        if (got.last_tok[r] != ref.last_tok[r]) {
            std::fprintf(stderr, "FAIL %s: rank %d tok %d != %d\n", tag, r, got.last_tok[r], ref.last_tok[r]);
            std::exit(1);
        }
        for (size_t i = 0; i < ref.streams4[r].size(); ++i) {
            if (got.streams4[r][i] != ref.streams4[r][i]) {
                ++h4_diffs;
                float a = ds41::comm::bf16_to_float(ref.streams4[r][i]);
                float b = ds41::comm::bf16_to_float(got.streams4[r][i]);
                max_abs_h4 = std::max(max_abs_h4, fabsf(a - b));
            }
        }
        for (size_t i = 0; i < ref.win_ring[r].size(); ++i) {
            if (got.win_ring[r][i] != ref.win_ring[r][i]) ++win_diffs;
        }
        for (size_t i = 0; i < ref.local_logits[r].size(); ++i) {
            uint32_t ua, ub;
            std::memcpy(&ua, &ref.local_logits[r][i], 4);
            std::memcpy(&ub, &got.local_logits[r][i], 4);
            if (ua != ub) {
                ++logit_diffs;
                max_abs_logit = std::max(max_abs_logit, fabsf(ref.local_logits[r][i] - got.local_logits[r][i]));
            }
        }
    }
    if (h4_diffs != 0 || win_diffs != 0 || logit_diffs != 0) {
        std::fprintf(stderr, "DIFF %s: h4=%zu (max=%.3e), win_ring=%zu, logits=%zu (max=%.3e)\n",
                     tag, h4_diffs, max_abs_h4, win_diffs, logit_diffs, max_abs_logit);
        std::exit(1);
    }
}

void run_part1_parity() {
    std::printf("\n=== PART 1: Pass 15R GB10 4-Rank Arbitrary-M Ping-Pong 0-ULP Parity ===\n");
    Arena arena;
    std::array<ds41::runtime::Ds41ModelWeights, 4> weights;
    constexpr int kTestLayers = 4; // L0, L1, L2 (2:1 CSA2 KV + Indexer!), L3
    build_synthetic_4rank_unsharded_cqsp64(arena, weights, kTestLayers);

    InProcessTp4CommFull comm;
    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 18000;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = kTestLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rts[r].init(&weights[r], cfg, comm.make_hooks(r), {}, &err), err.c_str());
    }

    struct Case { int M; int chunks; int cqsp64; const char* desc; };
    const Case cases[] = {
        {4097,  1, 0, "M=4097  (rem=1, CQSP64=0)"},
        {4097,  1, 1, "M=4097  (rem=1, CQSP64=1)"},
        {4098,  1, 1, "M=4098  (rem=2, CQSP64=1)"},
        {4099,  1, 1, "M=4099  (rem=3, CQSP64=1)"},
        {4161,  1, 0, "M=4161  (PF_4K exact, CQSP64=0)"},
        {4161,  1, 1, "M=4161  (PF_4K exact, CQSP64=1)"},
        {4161,  2, 1, "M=4161x2(odd p0=4161 CSA2 carry + active L2 idx, CQSP64=1)"},
        {8193,  1, 0, "M=8193  (mhc64 boundary 1025 vs 1022, CQSP64=0)"},
        {8193,  1, 1, "M=8193  (mhc64 boundary 1025 vs 1022, CQSP64=1)"},
        {16258, 1, 0, "M=16258 (PF_16K exact, CQSP64=0)"},
        {16258, 1, 1, "M=16258 (PF_16K exact, CQSP64=1)"},
    };
    for (const auto& tc : cases) {
        RunOut r0 = run_parity_case(rts, tc.M, tc.chunks, 0, tc.cqsp64);
        RunOut r1 = run_parity_case(rts, tc.M, tc.chunks, 1, tc.cqsp64);
        RunOut r2 = run_parity_case(rts, tc.M, tc.chunks, 2, tc.cqsp64);
        check_exact(r0, r1, "Mode 1 vs SingleBatch");
        check_exact(r0, r2, "Mode 2 vs SingleBatch");
        const size_t n_h4 = r0.streams4[0].size() * 4u;
        std::printf("  PASS [%-56s]: 0 / %zu bit diffs (M0==M1==M2; h4, win_ring, logits, tok=%d)\n",
                    tc.desc, n_h4, r0.last_tok[0]);
        std::fflush(stdout);
    }
    std::printf("ALL PART 1 4-RANK ARBITRARY-M 0-ULP PARITY CHECKS PASSED!\n");

    // Part 1B: 40-Layer CED 4-Rank 0-ULP Parity (verifies L0..L19 Ping-Pong + L20 Direct AB-SP->Cyclic-4 A2A + L20..L39 CED!)
    {
        std::printf("\n=== PART 1B: 40-Layer CED 4-Rank 0-ULP Parity (M=4161/4097 -> L20 Direct AB-SP->Cyclic-4 -> L39) ===\n");
        Arena arena40;
        std::array<ds41::runtime::Ds41ModelWeights, 4> weights40;
        build_synthetic_4rank_unsharded_cqsp64(arena40, weights40, 4);
        for (int r = 0; r < 4; ++r) {
            for (int L = 4; L < ds41::kNumLayers; ++L) {
                ds41::runtime::LayerWeights lw = weights40[r].layer(L % 4);
                lw.layer_id = L;
                weights40[r].set_manual_layer(L, lw);
            }
        }
        InProcessTp4CommFull comm40;
        ds41::runtime::ForwardConfig cfg40{};
        cfg40.max_slots = 2;
        cfg40.kv_pool_tokens = 4352;
        cfg40.max_batch_tokens = 4224;
        cfg40.start_layer = 0;
        cfg40.end_layer = ds41::kNumLayers;
        cfg40.run_embed = true;
        cfg40.run_lm_head = true;
        std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts40;
        for (int r = 0; r < 4; ++r) {
            std::string err;
            CHECK_TRUE(rts40[r].init(&weights40[r], cfg40, comm40.make_hooks(r), {}, &err), err.c_str());
        }
        auto run40 = [&](int M, int pp_mode) -> std::pair<std::array<std::vector<float>, 4>, std::array<int32_t, 4>> {
            setenv("DS41_SP_PREFILL", "1", 1);
            setenv("DS41_SP_MIN_M", "256", 1);
            setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
            setenv("DS41_ENC_CQSP64", "1", 1);
            setenv("DS41_CED_CYCLIC4_SP", "1", 1);
            setenv("DS41_CED_EXACT_TRIM", "1", 1);
            char b_pp[8];
            std::snprintf(b_pp, sizeof(b_pp), "%d", pp_mode);
            setenv("DS41_PREFILL_PINGPONG", b_pp, 1);
            std::vector<int32_t> slots(M, 0), toks(M), pos(M);
            for (int m = 0; m < M; ++m) { toks[m] = (m * 131 + 17) % 8192; pos[m] = m; }
            for (int r = 0; r < 4; ++r) CHECK_TRUE(rts40[r].kv_pool().reset_slot(0), "reset40");
            std::array<std::vector<float>, 4> logits_out;
            std::array<int32_t, 4> tok_out{};
            std::array<std::thread, 4> th;
            for (int r = 0; r < 4; ++r) {
                logits_out[r].resize(2048);
                th[r] = std::thread([&, r]() {
                    ds41::runtime::ForwardOutput fout{};
                    fout.skip_lm_head = false;
                    fout.lm_head_last_row_only = true;
                    fout.h_local_logits_out = logits_out[r].data();
                    fout.h_local_logits_rows = 1;
                    std::string ferr;
                    CHECK_TRUE(rts40[r].forward_tokens(slots.data(), toks.data(), pos.data(), M,
                                                       nullptr, &fout, nullptr, nullptr, &ferr,
                                                       static_cast<uint64_t>(M)),
                               ferr.c_str());
                    tok_out[r] = fout.sampled[static_cast<size_t>(M - 1)].token_id;
                });
            }
            for (auto& t : th) t.join();
            return {std::move(logits_out), tok_out};
        };
        for (int M40 : {4161, 4097}) {
            auto [l0, t0] = run40(M40, 0);
            auto [l1, t1] = run40(M40, 1);
            auto [l2, t2] = run40(M40, 2);
            for (int r = 0; r < 4; ++r) {
                CHECK_TRUE(t0[r] == t1[r] && t0[r] == t2[r], "40L CED token mismatch");
                size_t d1 = 0, d2 = 0;
                for (size_t i = 0; i < l0[r].size(); ++i) {
                    uint32_t u0, u1, u2;
                    std::memcpy(&u0, &l0[r][i], 4);
                    std::memcpy(&u1, &l1[r][i], 4);
                    std::memcpy(&u2, &l2[r][i], 4);
                    if (u0 != u1) ++d1;
                    if (u0 != u2) ++d2;
                }
                CHECK_TRUE(d1 == 0 && d2 == 0, "40L CED logits bit diff!");
            }
            std::printf("  PASS [40L CED M=%d (AB-SP->Cyclic-4 L20->L39)]: 0 / %zu logits bit diffs (M0==M1==M2, tok=%d)\n",
                        M40, l0[0].size() * 4u, t0[0]);
            std::fflush(stdout);
        }
    }
}

// ============================================================================
// Part 2: Cold 384-Expert 4-Layer GB10 Silicon Benchmark (Pure + 200G RoCE Sim)
// ============================================================================
struct RoceEmuState {
    bool enabled = false;
    int comm_ctas = 8;
    size_t comm_smem = 32768u;
    uint32_t* d_sink = nullptr;
    uint64_t total_comm_bytes = 0u;
    double total_comm_wire_ms = 0.0;
    int comm_calls = 0;

    void reset_stats() {
        total_comm_bytes = 0u;
        total_comm_wire_ms = 0.0;
        comm_calls = 0;
    }

    void emu_launch(size_t wire_bytes, double bw_gbs, double fixed_us, cudaStream_t s) {
        total_comm_bytes += wire_bytes;
        const double dur_us = fixed_us + (static_cast<double>(wire_bytes) / (bw_gbs * 1e9)) * 1e6;
        total_comm_wire_ms += dur_us * 1e-3;
        ++comm_calls;
        if (!enabled) return;
        const uint64_t dur_ns = static_cast<uint64_t>(std::max(1.0, dur_us * 1000.0));
        roce_wire_emu_kernel<<<comm_ctas, 256, comm_smem, s>>>(dur_ns, d_sink);
    }
};

void build_cold_384_expert_bench_weights(
    Arena& arena,
    ds41::runtime::Ds41ModelWeights& weights,
    int num_layers
) {
    const int H = ds41::kHiddenSize;
    const int I_rank = ds41::kMoeInterPerRank; // 576
    const int E = ds41::kNumRoutedExperts;     // 384
    const int V_local = 2048;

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

    auto* embed_p = mk_bf16(static_cast<size_t>(V_local * 4) * H, 0x110u, 0.25f);
    auto* fnorm_p = mk_bf16(H, 0x111u, 0.2f);
    auto* head_p  = mk_bf16(static_cast<size_t>(V_local) * H, 0x112u, 0.08f);
    // world_size = 4, rank = 0 so SP + Ping-Pong + CQSP-64 all activate identically to live 4-Spark!
    weights.set_manual_global(
        0, 4,
        {embed_p, ds41::pack::DTYPE_BF16, V_local * 4, H},
        {fnorm_p, ds41::pack::DTYPE_BF16, H, 1},
        {head_p,  ds41::pack::DTYPE_BF16, V_local, H},
        0);

    const size_t w1_eb = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_eb = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s1_eb = static_cast<size_t>(I_rank) * (H / 32);
    const size_t s2_eb = static_cast<size_t>(H) * (I_rank / 32);

    // Realistic Zipf router bias (tuned to hit ~240-260 active experts at M=4161 matching live PF_4K!)
    std::vector<float> h_gate_b(E, 0.0f);
    for (int e = 0; e < E; ++e) {
        const float rank = static_cast<float>((e * 73) % E) + 1.0f;
        h_gate_b[e] = 0.14f / std::pow(rank, 0.25f) - 0.02f;
    }
    float* gate_b_p = arena.upload(h_gate_b);

    for (int L = 0; L < num_layers; ++L) {
        const uint32_t ls = static_cast<uint32_t>(L + 1) * 0x1000u;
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
        lw.layer_id = L; lw.bound = true;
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
        lw.wq_b          = mk_fp8(ds41::kNumHeads * ds41::kHeadDim, ds41::kQLoraRank, ls ^ 0x211u);
        lw.wkv           = mk_fp8(ds41::kHeadDim, H, ls ^ 0x202u);
        lw.kv_norm       = {mk_bf16(ds41::kHeadDim, ls ^ 0x205u, 0.5f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
        lw.attn_sink     = {mk_bf16(ds41::kNumHeads, ls ^ 0x217u, 0.1f), ds41::pack::DTYPE_BF16, ds41::kNumHeads, 1};
        lw.wo_a          = mk_fp8(ds41::kOGroups * ds41::kOLoraRank, 4096, ls ^ 0x212u);
        lw.wo_b          = mk_fp8(H, 8192, ls ^ 0x213u);
        lw.attn_sharded_in_pack = false;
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

void run_part2_bench() {
    std::printf("\n=== PART 2: Pass 15R Cold 384-Expert 4-Layer GB10 Silicon Benchmark ===\n");
    std::printf("  (4 distinct layers L0..L3 x 384 cold MXFP4 experts = ~7.0 GiB cold DRAM weights)\n");
    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    constexpr int kBenchLayers = 4;
    build_cold_384_expert_bench_weights(arena, weights, kBenchLayers);

    RoceEmuState emu;
    emu.d_sink = static_cast<uint32_t*>(arena.alloc(64));

    ds41::runtime::Tp4CommHooks hooks{};
    hooks.sp_prefill_enabled = true;
    hooks.sp_w2_overlap_enabled = true;
    hooks.allreduce_f32 = [&](float*, size_t n, cudaStream_t s, uint32_t) -> bool {
        emu.emu_launch((n * 4u * 3u) / 2u, 22.25, 86.0, s);
        return true;
    };
    hooks.allreduce_f32_bf16ag = hooks.allreduce_f32;
    hooks.reducescatter_f32_to_bf16 = [&](const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
        // Convert quarter-0 FP32->BF16 so residual stream stays realistic across layers
        const size_t q = total_elems / 4u;
        bench_rs_f32_to_bf16_q0_kernel<<<256, 256, 0, s>>>(d_in, d_out_bf16, q);
        // 4-rank RS: each rank transmits 3/4 of total_elems FP32 = 3 * (total_elems/4) * 4 B at 22.25 GB/s + 86 us ring setup
        const size_t wire_b = q * 3u * sizeof(float);
        emu.emu_launch(wire_b, 22.25, 86.0, s);
        return true;
    };
    hooks.allgather_bytes = [&](const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t) -> bool {
        // Replicate rank 0's quarter into quarters 1..3 so all M tokens have real diverse router eids/activations!
        uint8_t* dst = static_cast<uint8_t*>(d_out_full);
        if (d_in_q != d_out_full) {
            (void)cudaMemcpyAsync(dst, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        }
        for (int q = 1; q < 4; ++q) {
            (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        }
        // 4-rank AG: 3 * qb wire bytes at calibrated ~12.5 GB/s effective + 180 us ring setup
        const size_t wire_b = 3u * qb;
        emu.emu_launch(wire_b, 12.5, 180.0, s);
        return true;
    };
    hooks.alltoall_bytes = [&](const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_4q);
        for (int q = 0; q < 4; ++q) {
            (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_4q, qb, cudaMemcpyDeviceToDevice, s);
        }
        const size_t wire_b = 3u * qb;
        emu.emu_launch(wire_b, 17.3, 200.0, s);
        return true;
    };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 18000;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = kBenchLayers;
    cfg.run_embed = false; // Pure 4-layer transformer body!
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, hooks, {}, &err), err.c_str());

    // Pre-allocate synthetic initial h4 [16384, 4, 5120]
    auto* d_init_h4 = static_cast<__nv_bfloat16*>(
        arena.alloc(static_cast<size_t>(16384) * 4u * ds41::kHiddenSize * sizeof(__nv_bfloat16)));
    fill_bf16_kernel<<<512, 256>>>(d_init_h4, static_cast<size_t>(16384) * 4u * ds41::kHiddenSize, 0xCAFEu, 0.25f);
    CHECK_CUDA(cudaDeviceSynchronize());

    struct BenchCfg {
        const char* name;
        int pp_mode;
        int cqsp64;
        int w2_overlap;
        int sm_reserve;
        int w2_l2_mib;
    };
    const BenchCfg configs[] = {
        {"SingleBatch 4-band (SM_RES=8, CQSP64=1) [BASE]", 0, 1, 1, 8,  0},
        {"SingleBatch 4-band (SM_RES=4, CQSP64=1)",        0, 1, 1, 4,  0},
        {"SingleBatch 4-band (SM_RES=0, CQSP64=1)",        0, 1, 1, 0,  0},
        {"SingleBatch 5-band (L2_16M, SM_RES=8, CQSP=1)",  0, 1, 1, 8, 16},
        {"SingleBatch NO-OVL (48SM 1-pass W2, CQSP64=1)",  0, 1, 0, 0,  0},
        {"SingleBatch 4-band (SM_RES=8, CQSP64=0)",        0, 0, 1, 8,  0},
        {"PingPong Mode 1    (SM_RES=8, CQSP64=1)",        1, 1, 1, 8,  0},
        {"PingPong Mode 1    (SM_RES=4, CQSP64=1)",        1, 1, 1, 4,  0},
        {"PingPong Mode 1    (SM_RES=0, CQSP64=1)",        1, 1, 1, 0,  0},
        {"PingPong Mode 1    (SM_RES=8, CQSP64=0)",        1, 0, 1, 8,  0},
        {"PingPong Mode 2    (48SM W2,  CQSP64=1)",        2, 1, 1, 8,  0},
        {"PingPong Mode 2    (48SM W2,  CQSP64=0)",        2, 0, 1, 8,  0},
    };

    // Note: `w2_overlap_sm_reserve` and `sp_w2_overlap_env` are static-local once-initialized inside
    // forward_prefill_pingpong_range / run_moe_sublayer unless passed via env before process start,
    // so read optional filter env vars `BENCH_M` / `BENCH_MODE` or run default sweep!
    const int test_ms[] = {4161, 4096, 8192};
    for (int M : test_ms) {
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int m = 0; m < M; ++m) { toks[m] = (m * 131 + 17) % 8192; pos[m] = m; }

        for (int sim_roce = 0; sim_roce <= 1; ++sim_roce) {
            emu.enabled = (sim_roce != 0);
            std::printf("\n--- M = %d | %s (projected 20L = 5x measured 4L) ---\n",
                        M, sim_roce ? "REALISTIC 200G RoCE + 8-CTA OVERLAP" : "PURE COMPUTE (0-ns collectives)");
            std::printf("  %-48s | %7s | %7s | %8s | %7s | %s\n",
                        "Configuration", "4L ms", "20L ms", "20L tps", "wire ms", "SingleBatch op_prof (20L eq)");

            for (const auto& bc : configs) {
                // Skip SM_RES != 8 and w2_overlap == 0 in single-process loop since static-local env caches first call!
                // We test SM_RES & w2_overlap via dedicated subprocess invocations below if requested via env.
                if (std::getenv("BENCH_SINGLE_CFG") == nullptr) {
                    if (bc.sm_reserve != 8 || bc.w2_overlap != 1 || bc.w2_l2_mib != 0) continue;
                }
                setenv("DS41_SP_PREFILL", "1", 1);
                setenv("DS41_SP_MIN_M", "256", 1);
                setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
                setenv("DS41_ENC_CQSP64", bc.cqsp64 ? "1" : "0", 1);
                setenv("DS41_SP_W2_OVERLAP", bc.w2_overlap ? "1" : "0", 1);
                char b_pp[8], b_sr[8], b_l2[8];
                std::snprintf(b_pp, sizeof(b_pp), "%d", bc.pp_mode);
                std::snprintf(b_sr, sizeof(b_sr), "%d", bc.sm_reserve);
                std::snprintf(b_l2, sizeof(b_l2), "%d", bc.w2_l2_mib);
                setenv("DS41_PREFILL_PINGPONG", b_pp, 1);
                setenv("DS41_W2_OVERLAP_SM_RESERVE", b_sr, 1);
                setenv("DS41_W2_L2_BUDGET_MIB", b_l2, 1);

                auto run_once = [&](bool prof) -> double {
                    CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
                    emu.reset_stats();
                    ds41::runtime::ForwardOutput fout{};
                    fout.skip_lm_head = true;
                    ds41::runtime::RuntimeOpProfile op_prof{};
                    if (prof) rt.set_op_profiler(&op_prof);
                    else      rt.set_op_profiler(nullptr);

                    CHECK_CUDA(cudaDeviceSynchronize());
                    auto t0 = std::chrono::steady_clock::now();
                    std::string ferr;
                    CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M,
                                                 nullptr, &fout, d_init_h4, nullptr, &ferr, 0u),
                               ferr.c_str());
                    CHECK_CUDA(cudaDeviceSynchronize());
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    rt.set_op_profiler(nullptr);
                    if (prof && bc.pp_mode == 0) {
                        std::printf("      [ops 20L eq] qkv=%.1f flash=%.1f wo=%.1f rtr=%.1f sh=%.1f w1w3=%.1f w2=%.1f exp=%.0f\n",
                                    op_prof.attn_qkv_ms * 5.0, op_prof.attn_flash_ms * 5.0, op_prof.attn_wo_ms * 5.0,
                                    op_prof.moe_router_csr_ms * 5.0, op_prof.moe_shared_ms * 5.0,
                                    op_prof.moe_routed_w1w3_ms * 5.0, op_prof.moe_routed_w2_ms * 5.0,
                                    (op_prof.layers_profiled > 0) ? (static_cast<double>(op_prof.active_experts_sum) / op_prof.layers_profiled) : 0.0);
                    }
                    return ms;
                };

                // 1 warmup + 3 timed (take min/median)
                (void)run_once(false);
                double best_ms = 1e9;
                for (int it = 0; it < 3; ++it) {
                    best_ms = std::min(best_ms, run_once(false));
                }
                const double ms20 = best_ms * 5.0;
                const double tps20 = static_cast<double>(M) / (ms20 * 1e-3);
                std::printf("  %-48s | %7.2f | %7.1f | %8.0f | %7.1f |\n",
                            bc.name, best_ms, ms20, tps20, emu.total_comm_wire_ms * 5.0);
                if (bc.pp_mode == 0 && !sim_roce) {
                    (void)run_once(true);
                }
                std::fflush(stdout);
            }
        }
    }
}

void run_single_cfg_bench(int M, int pp_mode, int cqsp64, int w2_ovl, int sm_res, int w2_l2_mib, int sim_roce) {
    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    constexpr int kBenchLayers = 4;
    build_cold_384_expert_bench_weights(arena, weights, kBenchLayers);

    RoceEmuState emu;
    emu.enabled = (sim_roce != 0);
    emu.d_sink = static_cast<uint32_t*>(arena.alloc(64));

    ds41::runtime::Tp4CommHooks hooks{};
    hooks.sp_prefill_enabled = true;
    hooks.sp_w2_overlap_enabled = true;
    hooks.allreduce_f32 = [&](float*, size_t n, cudaStream_t s, uint32_t) -> bool {
        emu.emu_launch((n * 4u * 3u) / 2u, 22.25, 86.0, s);
        return true;
    };
    hooks.allreduce_f32_bf16ag = hooks.allreduce_f32;
    hooks.reducescatter_f32_to_bf16 = [&](const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
        const size_t q = total_elems / 4u;
        bench_rs_f32_to_bf16_q0_kernel<<<256, 256, 0, s>>>(d_in, d_out_bf16, q);
        emu.emu_launch(q * 3u * sizeof(float), 22.25, 86.0, s);
        return true;
    };
    hooks.allgather_bytes = [&](const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_full);
        if (d_in_q != d_out_full) (void)cudaMemcpyAsync(dst, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        for (int q = 1; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 12.5, 180.0, s);
        return true;
    };
    hooks.alltoall_bytes = [&](const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_4q);
        for (int q = 0; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_4q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 17.3, 200.0, s);
        return true;
    };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };

    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_SP_MIN_M", "256", 1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
    setenv("DS41_ENC_CQSP64", cqsp64 ? "1" : "0", 1);
    setenv("DS41_SP_W2_OVERLAP", w2_ovl ? "1" : "0", 1);
    char b_pp[8], b_sr[8], b_l2[8];
    std::snprintf(b_pp, sizeof(b_pp), "%d", pp_mode);
    std::snprintf(b_sr, sizeof(b_sr), "%d", sm_res);
    std::snprintf(b_l2, sizeof(b_l2), "%d", w2_l2_mib);
    setenv("DS41_PREFILL_PINGPONG", b_pp, 1);
    setenv("DS41_W2_OVERLAP_SM_RESERVE", b_sr, 1);
    setenv("DS41_W2_L2_BUDGET_MIB", b_l2, 1);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 18000;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = kBenchLayers;
    cfg.run_embed = false;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, hooks, {}, &err), err.c_str());

    auto* d_init_h4 = static_cast<__nv_bfloat16*>(
        arena.alloc(static_cast<size_t>(M) * 4u * ds41::kHiddenSize * sizeof(__nv_bfloat16)));
    fill_bf16_kernel<<<512, 256>>>(d_init_h4, static_cast<size_t>(M) * 4u * ds41::kHiddenSize, 0xCAFEu, 0.25f);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> slots(M, 0), toks(M), pos(M);
    for (int m = 0; m < M; ++m) { toks[m] = (m * 131 + 17) % 8192; pos[m] = m; }

    auto run_once = [&](ds41::runtime::RuntimeOpProfile* p) -> double {
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
        emu.reset_stats();
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        rt.set_op_profiler(p);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        std::string ferr;
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M,
                                     nullptr, &fout, d_init_h4, nullptr, &ferr, 0u),
                   ferr.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        rt.set_op_profiler(nullptr);
        return ms;
    };

    (void)run_once(nullptr);
    double best_ms = 1e9;
    for (int it = 0; it < 3; ++it) best_ms = std::min(best_ms, run_once(nullptr));
    ds41::runtime::RuntimeOpProfile prof{};
    if (pp_mode == 0) (void)run_once(&prof);

    const double ms20 = best_ms * 5.0;
    const double tps20 = static_cast<double>(M) / (ms20 * 1e-3);
    std::printf("CFG M=%d pp=%d cq=%d ovl=%d smres=%d l2=%d roce=%d | 4L=%.2fms | 20L=%.1fms (%.0f tps) | wire20L=%.1fms",
                M, pp_mode, cqsp64, w2_ovl, sm_res, w2_l2_mib, sim_roce,
                best_ms, ms20, tps20, emu.total_comm_wire_ms * 5.0);
    if (pp_mode == 0) {
        std::printf(" | w1w3=%.1f w2=%.1f sh=%.1f rtr=%.1f qkv=%.1f fl=%.1f wo=%.1f exp=%.0f",
                    prof.moe_routed_w1w3_ms * 5.0, prof.moe_routed_w2_ms * 5.0, prof.moe_shared_ms * 5.0,
                    prof.moe_router_csr_ms * 5.0, prof.attn_qkv_ms * 5.0, prof.attn_flash_ms * 5.0,
                    prof.attn_wo_ms * 5.0,
                    (prof.layers_profiled > 0) ? (static_cast<double>(prof.active_experts_sum) / prof.layers_profiled) : 0.0);
    }
    std::printf("\n");
}

void run_bench20_single(int M, int pp_mode, int cqsp64, int w2_ovl, int sm_res, int w2_l2_mib, int sim_roce) {
    // Real 20-layer encoder L0..L19 (cycling across 8 distinct cold 384-expert weight banks = 14 GiB cold DRAM!)
    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    constexpr int kBanks = 8;
    constexpr int kLayers20 = 20;
    build_cold_384_expert_bench_weights(arena, weights, kBanks);
    for (int L = kBanks; L < kLayers20; ++L) {
        ds41::runtime::LayerWeights lw = weights.layer(L % kBanks);
        lw.layer_id = L;
        weights.set_manual_layer(L, lw);
    }

    RoceEmuState emu;
    emu.enabled = (sim_roce != 0);
    emu.d_sink = static_cast<uint32_t*>(arena.alloc(64));

    ds41::runtime::Tp4CommHooks hooks{};
    hooks.sp_prefill_enabled = true;
    hooks.sp_w2_overlap_enabled = true;
    hooks.allreduce_f32 = [&](float*, size_t n, cudaStream_t s, uint32_t) -> bool {
        emu.emu_launch((n * 4u * 3u) / 2u, 22.25, 86.0, s);
        return true;
    };
    hooks.allreduce_f32_bf16ag = hooks.allreduce_f32;
    hooks.reducescatter_f32_to_bf16 = [&](const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
        const size_t q = total_elems / 4u;
        bench_rs_f32_to_bf16_q0_kernel<<<256, 256, 0, s>>>(d_in, d_out_bf16, q);
        emu.emu_launch(q * 3u * sizeof(float), 22.25, 86.0, s);
        return true;
    };
    hooks.allgather_bytes = [&](const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_full);
        if (d_in_q != d_out_full) (void)cudaMemcpyAsync(dst, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        for (int q = 1; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 12.5, 180.0, s);
        return true;
    };
    hooks.alltoall_bytes = [&](const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_4q);
        for (int q = 0; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_4q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 17.3, 200.0, s);
        return true;
    };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };

    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_SP_MIN_M", "256", 1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
    setenv("DS41_ENC_CQSP64", cqsp64 ? "1" : "0", 1);
    setenv("DS41_SP_W2_OVERLAP", w2_ovl ? "1" : "0", 1);
    char b_pp[8], b_sr[8], b_l2[8];
    std::snprintf(b_pp, sizeof(b_pp), "%d", pp_mode);
    std::snprintf(b_sr, sizeof(b_sr), "%d", sm_res);
    std::snprintf(b_l2, sizeof(b_l2), "%d", w2_l2_mib);
    setenv("DS41_PREFILL_PINGPONG", b_pp, 1);
    setenv("DS41_W2_OVERLAP_SM_RESERVE", b_sr, 1);
    setenv("DS41_W2_L2_BUDGET_MIB", b_l2, 1);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 18000;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = kLayers20;
    cfg.run_embed = false;
    cfg.run_lm_head = false;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, hooks, {}, &err), err.c_str());

    auto* d_init_h4 = static_cast<__nv_bfloat16*>(
        arena.alloc(static_cast<size_t>(M) * 4u * ds41::kHiddenSize * sizeof(__nv_bfloat16)));
    fill_bf16_kernel<<<512, 256>>>(d_init_h4, static_cast<size_t>(M) * 4u * ds41::kHiddenSize, 0xCAFEu, 0.25f);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> slots(M, 0), toks(M), pos(M);
    for (int m = 0; m < M; ++m) { toks[m] = (m * 131 + 17) % 8192; pos[m] = m; }

    auto run_once = [&](ds41::runtime::RuntimeOpProfile* p) -> double {
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
        emu.reset_stats();
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = true;
        rt.set_op_profiler(p);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        std::string ferr;
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M,
                                     nullptr, &fout, d_init_h4, nullptr, &ferr, 0u),
                   ferr.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        rt.set_op_profiler(nullptr);
        return ms;
    };

    (void)run_once(nullptr); // warmup
    double best_ms = 1e9;
    for (int it = 0; it < 2; ++it) best_ms = std::min(best_ms, run_once(nullptr));
    ds41::runtime::RuntimeOpProfile prof{};
    if (pp_mode == 0) (void)run_once(&prof);

    const double tps20 = static_cast<double>(M) / (best_ms * 1e-3);
    std::printf("L20 M=%-5d pp=%d cq=%d ovl=%d smres=%d l2=%-2d roce=%d | 20L=%6.1fms (%6.0f tps) | wire=%5.1fms",
                M, pp_mode, cqsp64, w2_ovl, sm_res, w2_l2_mib, sim_roce,
                best_ms, tps20, emu.total_comm_wire_ms);
    if (pp_mode == 0) {
        std::printf(" | mhc=%.1f/%.1f qkv=%.1f cmp=%.1f idx=%.1f fl=%.1f wo=%.1f rtr=%.1f sh=%.1f w1w3=%.1f w2=%.1f exp=%.0f",
                    prof.mhc_attn_ms, prof.mhc_ffn_ms,
                    prof.attn_qkv_ms, prof.attn_comp_ms, prof.attn_idx_ms, prof.attn_flash_ms, prof.attn_wo_ms,
                    prof.moe_router_csr_ms, prof.moe_shared_ms,
                    prof.moe_routed_w1w3_ms, prof.moe_routed_w2_ms,
                    (prof.layers_profiled > 0) ? (static_cast<double>(prof.active_experts_sum) / prof.layers_profiled) : 0.0);
    }
    std::printf("\n");
}

void run_bench40_single(int M, int pp_mode, int cqsp64, int w2_ovl, int sm_res, int m1_bands, int shw2_ovl, int sim_roce) {
    // Full 40-layer DS41 (L0..L39) with REAL CED (prompt_total_len = M -> L20..L39 Cyclic-4 CED!)
    // Cycles across 8 distinct cold 384-expert weight banks = 14 GiB cold DRAM!
    Arena arena;
    ds41::runtime::Ds41ModelWeights weights;
    constexpr int kBanks = 8;
    build_cold_384_expert_bench_weights(arena, weights, kBanks);
    for (int L = kBanks; L < ds41::kNumLayers; ++L) {
        ds41::runtime::LayerWeights lw = weights.layer(L % kBanks);
        lw.layer_id = L;
        weights.set_manual_layer(L, lw);
    }

    RoceEmuState emu;
    emu.enabled = (sim_roce != 0);
    emu.d_sink = static_cast<uint32_t*>(arena.alloc(64));

    ds41::runtime::Tp4CommHooks hooks{};
    hooks.sp_prefill_enabled = true;
    hooks.sp_w2_overlap_enabled = true;
    hooks.allreduce_f32 = [&](float*, size_t n, cudaStream_t s, uint32_t) -> bool {
        emu.emu_launch((n * 4u * 3u) / 2u, 22.25, 86.0, s);
        return true;
    };
    hooks.allreduce_f32_bf16ag = hooks.allreduce_f32;
    hooks.reducescatter_f32_to_bf16 = [&](const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
        const size_t q = total_elems / 4u;
        bench_rs_f32_to_bf16_q0_kernel<<<256, 256, 0, s>>>(d_in, d_out_bf16, q);
        emu.emu_launch(q * 3u * sizeof(float), 22.25, 86.0, s);
        return true;
    };
    hooks.allgather_bytes = [&](const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_full);
        if (d_in_q != d_out_full) (void)cudaMemcpyAsync(dst, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        for (int q = 1; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 12.5, 180.0, s);
        return true;
    };
    hooks.alltoall_bytes = [&](const void* d_in_4q, void* d_out_4q, size_t qb, cudaStream_t s, uint32_t) -> bool {
        uint8_t* dst = static_cast<uint8_t*>(d_out_4q);
        for (int q = 0; q < 4; ++q) (void)cudaMemcpyAsync(dst + static_cast<size_t>(q) * qb, d_in_4q, qb, cudaMemcpyDeviceToDevice, s);
        emu.emu_launch(3u * qb, 17.3, 200.0, s);
        return true;
    };
    hooks.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool { return true; };

    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_SP_MIN_M", "256", 1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
    setenv("DS41_ENC_CQSP64", cqsp64 ? "1" : "0", 1);
    setenv("DS41_SP_W2_OVERLAP", w2_ovl ? "1" : "0", 1);
    setenv("DS41_CED_CYCLIC4_SP", "1", 1);
    setenv("DS41_CED_EXACT_TRIM", "1", 1);
    char b_pp[8], b_sr[8], b_bd[8], b_sh[8];
    std::snprintf(b_pp, sizeof(b_pp), "%d", pp_mode);
    std::snprintf(b_sr, sizeof(b_sr), "%d", sm_res);
    std::snprintf(b_bd, sizeof(b_bd), "%d", m1_bands);
    std::snprintf(b_sh, sizeof(b_sh), "%d", shw2_ovl);
    setenv("DS41_PREFILL_PINGPONG", b_pp, 1);
    setenv("DS41_W2_OVERLAP_SM_RESERVE", b_sr, 1);
    setenv("DS41_PP_M1_BANDS", b_bd, 1);
    setenv("DS41_PP_M1_SHW2_OVL", b_sh, 1);

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 18000;
    cfg.max_batch_tokens = 16384;
    cfg.start_layer = 0;
    cfg.end_layer = ds41::kNumLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, hooks, {}, &err), err.c_str());

    std::vector<int32_t> slots(M, 0), toks(M), pos(M);
    for (int m = 0; m < M; ++m) { toks[m] = (m * 131 + 17) % 8192; pos[m] = m; }

    auto run_once = [&](ds41::runtime::RuntimeOpProfile* p) -> double {
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "reset_slot");
        emu.reset_stats();
        ds41::runtime::ForwardOutput fout{};
        fout.skip_lm_head = false;
        rt.set_op_profiler(p);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        std::string ferr;
        CHECK_TRUE(rt.forward_tokens(slots.data(), toks.data(), pos.data(), M,
                                     nullptr, &fout, nullptr, nullptr, &ferr,
                                     static_cast<uint64_t>(M)),
                   ferr.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        rt.set_op_profiler(nullptr);
        return ms;
    };

    (void)run_once(nullptr);
    double best_ms = 1e9;
    for (int it = 0; it < 2; ++it) best_ms = std::min(best_ms, run_once(nullptr));
    ds41::runtime::RuntimeOpProfile prof{};
    if (pp_mode == 0) (void)run_once(&prof);

    const double tps40 = static_cast<double>(M) / (best_ms * 1e-3);
    std::printf("L40 M=%-5d pp=%d cq=%d ovl=%d smres=%d m1bd=%d sh2=%d roce=%d | 40L=%6.1fms (%6.0f tps) | wire=%5.1fms",
                M, pp_mode, cqsp64, w2_ovl, sm_res, m1_bands, shw2_ovl, sim_roce,
                best_ms, tps40, emu.total_comm_wire_ms);
    if (pp_mode == 0) {
        std::printf(" | w1w3=%.1f w2=%.1f sh=%.1f rtr=%.1f wo=%.1f exp=%.0f",
                    prof.moe_routed_w1w3_ms, prof.moe_routed_w2_ms, prof.moe_shared_ms,
                    prof.moe_router_csr_ms, prof.attn_wo_ms,
                    (prof.layers_profiled > 0) ? (static_cast<double>(prof.active_experts_sum) / prof.layers_profiled) : 0.0);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    bool do_parity = true, do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity") == 0) { do_parity = true; do_bench = false; }
        else if (std::strcmp(argv[i], "--bench") == 0) { do_parity = false; do_bench = true; }
        else if (std::strcmp(argv[i], "--single") == 0 && i + 7 < argc) {
            run_single_cfg_bench(
                std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]),
                std::atoi(argv[i + 4]), std::atoi(argv[i + 5]), std::atoi(argv[i + 6]),
                std::atoi(argv[i + 7]));
            return 0;
        } else if (std::strcmp(argv[i], "--bench20") == 0 && i + 7 < argc) {
            run_bench20_single(
                std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]),
                std::atoi(argv[i + 4]), std::atoi(argv[i + 5]), std::atoi(argv[i + 6]),
                std::atoi(argv[i + 7]));
            return 0;
        } else if (std::strcmp(argv[i], "--bench40") == 0 && i + 8 < argc) {
            run_bench40_single(
                std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]),
                std::atoi(argv[i + 4]), std::atoi(argv[i + 5]), std::atoi(argv[i + 6]),
                std::atoi(argv[i + 7]), std::atoi(argv[i + 8]));
            return 0;
        }
    }
    if (do_parity) run_part1_parity();
    if (do_bench)  run_part2_bench();
    return 0;
}

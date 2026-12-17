// ============================================================================
// tests/test_prefill_pingpong_gpu.cu — Pass 15H/15J GB10 CUDA 4-Rank 0-ULP
//   Exact Verification for Dual-Microbatch A/B Prefill Ping-Pong (Mode 1 & Mode 2)
//
// Runs 4 in-process TP4 `Ds41Tp4Runtime` ranks on GB10 with lockstep
// `alltoall_bytes`, `allgather_bytes`, and `reducescatter_f32_to_bf16` hooks
// with replicated wo_b. Compare unsplit prefill with modes 1 and 2 on cold
// and multi-chunk runs. Check final chunk streams, the SWA window ring,
// last-row local logits and the sampled token on each rank.
// ============================================================================

#include "ds41_tp4_runtime.hpp"
#include "prefill_mock_agreement.hpp"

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
        h.allgather_host_small = [this, rank](const void* in, void* out, size_t bytes, uint32_t seq) {
            return host_gather_.gather(rank, in, out, bytes, seq, [this]() { barrier(); });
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
    prefill_test::HostGather host_gather_;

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

void build_synthetic_4rank_tp4_full_wob(
    Arena& arena,
    std::array<ds41::runtime::Ds41ModelWeights, 4>& weights,
    int num_layers
) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kHeadsPerRank;
    const int o_groups_local = ds41::kOGroups / 4;
    const int I_rank = ds41::kMoeInterPerRank;
    const int V_local = 4096;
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
    // Full replicated wo_b [5120, 8192] matching production pack -> activates wo_a2a AND Pass 15H Ping-Pong!
    auto wob_full = mk_fp8(H, 8192, 0x299u);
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

    std::array<ds41::runtime::Fp8WeightView, 4> wqb_r, woa_r, sh1_r, sh3_r, sh2_r;
    std::array<ds41::runtime::Mxfp4ExpertTable, 4> exp_r;
    std::array<__nv_bfloat16*, 4> sink_r, head_r;

    for (int r = 0; r < 4; ++r) {
        const uint32_t rseed = static_cast<uint32_t>(r + 1) * 0x10000u;
        wqb_r[r] = mk_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, rseed ^ 1u);
        woa_r[r] = mk_fp8(o_groups_local * ds41::kOLoraRank, 4096, rseed ^ 2u);
        sh1_r[r] = mk_fp8(I_rank, H, rseed ^ 4u);
        sh3_r[r] = mk_fp8(I_rank, H, rseed ^ 5u);
        sh2_r[r] = mk_fp8(H, I_rank, rseed ^ 6u);
        sink_r[r] = mk_bf16(H_local, rseed ^ 7u, 0.1f);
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
            lw.wq_b = wqb_r[r]; lw.wkv = wkv; lw.kv_norm = {kvn_p, ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.attn_sink = {sink_r[r], ds41::pack::DTYPE_BF16, H_local, 1};
            lw.wo_a = woa_r[r]; lw.wo_b = wob_full;
            lw.attn_sharded_in_pack = true;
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

RunOut run_case(
    std::array<ds41::runtime::Ds41Tp4Runtime, 4>& rts,
    int M, int num_chunks, int pp_mode, int expected_a
) {
    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_SP_MIN_M", "256", 1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "256", 1);
    char mbuf[8];
    std::snprintf(mbuf, sizeof(mbuf), "%d", pp_mode);
    setenv("DS41_PREFILL_PINGPONG", mbuf, 1);

    RunOut res;
    const int V_local = 4096;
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
            toks[m] = (gpos * 131 + 17) % 16384;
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
        for (int r = 0; r < 4; ++r) prefill_test::check_dispatch(rts[r], r, M, pp_mode, expected_a);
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

} // namespace

int main() {
    setenv("DS41_LONGCTX_OPT", "1", 1);
    setenv("DS41_ENC_CQSP64", "0", 1);
    std::printf("=== Pass 15H/15J GB10 CUDA 4-Rank Prefill Ping-Pong 0-ULP Parity Test ===\n");
    Arena arena;
    std::array<ds41::runtime::Ds41ModelWeights, 4> weights;
    constexpr int kTestLayers = 4; // L0, L1, L2 (2:1 CSA2 KV + Indexer!), L3
    build_synthetic_4rank_tp4_full_wob(arena, weights, kTestLayers);

    InProcessTp4CommFull comm;
    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = 2304;
    cfg.start_layer = 0;
    cfg.end_layer = kTestLayers;
    cfg.run_embed = true;
    cfg.run_lm_head = true;
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rts[r].init(&weights[r], cfg, comm.make_hooks(r), {}, &err), err.c_str());
    }

    // Check both asymmetric splits at the 1024-row attention cutoff.
    struct TestCase { int M; int chunks; int expected_a; };
    const TestCase cases[] = {
        {256, 1, 128}, {512, 1, 256}, {1024, 2, 512}, {1025, 1, 512},
        {2048, 1, 1024}, {2048, 2, 1024}, {2049, 1, 1024},
        {2176, 1, 1152}, {2177, 1, 1152},
    };
    for (const auto& tc : cases) {
        // Batch-invariant decode deliberately bypasses SP for M <= 1024.
        setenv("DS41_BATCH_INVARIANT_EXACT", tc.M <= 1024 ? "0" : "1", 1);
        RunOut r0 = run_case(rts, tc.M, tc.chunks, 0, tc.expected_a);
        RunOut r1 = run_case(rts, tc.M, tc.chunks, 1, tc.expected_a);
        RunOut r2 = run_case(rts, tc.M, tc.chunks, 2, tc.expected_a);
        check_exact(r0, r1, "Mode 1 vs SingleBatch");
        check_exact(r0, r2, "Mode 2 vs SingleBatch");
        std::printf("  PASS [M=%d x%d BINV=%d]: 0 BYTE DIFFS (Mode 0 == Mode 1 == Mode 2; h4, win_ring, logits, tok=%d) | M0=%.1fms M1=%.1fms M2=%.1fms\n",
                    tc.M, tc.chunks, int(tc.M > 1024), r0.last_tok[0], r0.wall_ms, r1.wall_ms, r2.wall_ms);
        std::fflush(stdout);
    }

    std::printf("\nALL PASS 15H/15J GB10 CUDA 4-RANK PING-PONG 0-ULP CHECKS PASSED!\n");
    return 0;
}

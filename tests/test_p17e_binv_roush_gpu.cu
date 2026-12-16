// ============================================================================
// tests/test_p17e_binv_roush_gpu.cu — Pass 17E GB10 (sm_121a) Verification &
//   40-Layer Cold-L2 Silicon Benchmark:
//     Part 1: BINV=1 Exact 192-CTA Co-Scheduled Router (48C BF16-TC + Fused
//             TopK-6/CSR) + Shared W1W3 (144C MXFP8) for M in {1,4,6,7,8,12,16}
//             with 0-ULP parity vs standalone M=1 BINV=1 reference!
//     Part 2: Controlled Non-Blocking Early W2 Admission in LPT-1K across
//             M in {4, 6, 8, 12, 16, 32} (cold-L2 384 experts, RandomZipf /
//             TailHeavyZipf / Uniform) + 0-ULP & CUDA-Graph replay proof!
//     Part 3: Optional Z2B shared_w1/w3 cold-L2 GB10 timing check!
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_z2b_mxfp8.hpp"
#include "ds41_z2b_mxfp8_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41;

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e), static_cast<int>(_e));             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

constexpr int kSMs = 48;

static size_t count_bit_diffs(const void* a, const void* b, size_t bytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) ++d;
    }
    return d;
}

// Exact copy of production BINV=1 ascending-K BF16 TC router kernel
// (`src/ds41_tp4_runtime.cu: rt_linear_bf16_tc_decode_kernel<false, 2, 1>`)
__global__ __launch_bounds__(128, 4)
void ref_binv1_bf16_tc_router_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float* __restrict__ Y,               // [M, N]
    int M, int N, int K
) {
    constexpr int M_TILE   = 16;
    constexpr int N_TILE   = 8;
    constexpr int K16_STEP = 16;
    constexpr int K_U4     = 32;
    constexpr int THREADS  = 128;

    const int n_cta   = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M));
    if (m_valid <= 0 || n_cta >= N) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int k16_total = K >> 4;
    const uint64_t ef   = ds41::decode_fused::detail::evict_first_pol();
    const uint64_t el   = ds41::decode_fused::detail::evict_last_pol();

    __shared__ __align__(16) uint4 smA[2][M_TILE][K_U4];
    __shared__ __align__(16) uint4 smB[2][8][K_U4];

    if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            const int r = m_valid + (u >> 5);
            const int c = u & 31;
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_stage = [&](int k16_0, int buf) {
        const int tot_a = m_valid * K_U4;
        for (int u = tid; u < tot_a; u += THREADS) {
            const int r   = u >> 5;
            const int c16 = u & 31;
            ds41::decode_fused::detail::cp_async_16b_pol(
                &smA[buf][r][c16 ^ (r & 7)],
                X + static_cast<size_t>(r) * K + k16_0 * 16 + c16 * 8, el);
        }
        const int tot_b = 8 * K_U4;
        for (int u = tid; u < tot_b; u += THREADS) {
            const int r   = u >> 5;
            const int c16 = u & 31;
            const int gn  = n_cta + r;
            if (gn < N) {
                ds41::decode_fused::detail::cp_async_16b_pol(
                    &smB[buf][r][c16 ^ (r & 7)],
                    W + static_cast<size_t>(gn) * K + k16_0 * 16 + c16 * 8, ef);
            } else {
                smB[buf][r][c16 ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        ds41::decode_fused::detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = g;
    const int r1 = g + 8;
    const int n_steps = k16_total / K16_STEP;
    if (n_steps > 0) issue_stage(0, 0);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_stage((step + 1) * K16_STEP, nxt);
            ds41::decode_fused::detail::cp_async_wait_n<1>();
        } else {
            ds41::decode_fused::detail::cp_async_wait0();
        }
        __syncthreads();
        if (mw == 0) {
            #pragma unroll 2
            for (int ks = 0; ks < K16_STEP; ++ks) {
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 0) ^ (r0 & 7)])[t];
                const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 0) ^ (r1 & 7)])[t];
                const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)])[t];
                const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)])[t];
                ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (mw != 0) return;
    auto ep = [](float v) -> float {
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        return sqrtf(sp);
    };
    const int c0 = n_cta + t * 2;
    if (r0 < M) {
        if (c0 < N)     Y[static_cast<size_t>(r0) * N + c0]     = ep(d0);
        if (c0 + 1 < N) Y[static_cast<size_t>(r0) * N + c0 + 1] = ep(d1);
    }
    if (r1 < M) {
        if (c0 < N)     Y[static_cast<size_t>(r1) * N + c0]     = ep(d2);
        if (c0 + 1 < N) Y[static_cast<size_t>(r1) * N + c0 + 1] = ep(d3);
    }
}

// Lightweight dummy PDL producer (models preceding mHC post_update/act_quant kernel)
__global__ void dummy_pdl_producer_kernel(uint32_t* flag_out, uint32_t val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *flag_out = val;
    }
    ds41::decode_fused::detail::pdl_launch_dependents<true>();
}

__global__ void set_flag_kernel(uint32_t* p, uint32_t v) {
    if (threadIdx.x == 0) *p = v;
}

__global__ void fill_bytes_pattern_kernel(uint8_t* dst, size_t n, uint32_t seed, bool fp8_safe) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 13;
        h *= 1274126177u;
        uint8_t v = static_cast<uint8_t>(h >> 24);
        if (fp8_safe && ((v & 0x7Fu) >= 0x78u)) v = static_cast<uint8_t>((v & 0x80u) | 0x38u);
        dst[i] = v;
    }
}

template <typename Fn>
double time_graph_ring_us(int ring, int reps, cudaStream_t stream, Fn&& fn) {
    // Warmup
    for (int i = 0; i < ring; ++i) fn(i);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < ring; ++i) fn(i);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0, stream));
    for (int r = 0; r < reps; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaEventRecord(t1, stream));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(reps * ring);
}

static uint8_t f32_to_e4m3_host(float x) {
    if (x > 448.0f) x = 448.0f;
    if (x < -448.0f) x = -448.0f;
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

static void gen_fp8_weights(uint32_t N, uint32_t K, uint64_t seed, bool heavy_tail,
                            std::vector<uint8_t>& w, std::vector<uint8_t>& s) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    w.resize(static_cast<size_t>(N) * K);
    s.resize(static_cast<size_t>(N >> 5u) * (K >> 5u));
    std::vector<float> blk(32u * 32u);
    for (uint32_t nb = 0u; nb < (N >> 5u); ++nb) {
        for (uint32_t kb = 0u; kb < (K >> 5u); ++kb) {
            float amax = 1e-6f;
            for (int i = 0; i < 1024; ++i) {
                float v = nd(rng);
                if (heavy_tail) {
                    const float u = ud(rng);
                    if (u < 0.003f) v *= 6.0f;
                    else {
                        const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
                        v = sgn * std::pow(std::fabs(v), 1.35f) * 0.45f;
                    }
                }
                blk[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float raw = amax / 448.0f;
            int e = 0; (void)std::frexp(raw, &e);
            const int ue = std::max(1, std::min(254, 127 + e));
            s[static_cast<size_t>(nb) * (K >> 5u) + kb] = static_cast<uint8_t>(ue);
            const float inv_s = std::ldexp(1.0f, -(ue - 127));
            for (uint32_t lr = 0u; lr < 32u; ++lr) {
                for (uint32_t lc = 0u; lc < 32u; ++lc) {
                    w[static_cast<size_t>(nb * 32u + lr) * K + (kb * 32u + lc)] =
                        f32_to_e4m3_host(blk[lr * 32u + lc] * inv_s);
                }
            }
        }
    }
}

struct PackedHybridScales {
    std::vector<uint8_t>  blob;
    std::vector<uint32_t> offs;
};

static PackedHybridScales pack_hybrid_scales(int rows, int k_blks, uint32_t seed) {
    std::mt19937 rng(seed);
    PackedHybridScales out;
    out.offs.resize(static_cast<size_t>(rows));
    out.blob.reserve(static_cast<size_t>(rows) * (2u + static_cast<size_t>((k_blks + 3) / 4)));
    for (int r = 0; r < rows; ++r) {
        out.offs[static_cast<size_t>(r)] = static_cast<uint32_t>(out.blob.size());
        uint32_t roll = rng() % 100u;
        uint8_t base = static_cast<uint8_t>(122u + (rng() % 8u));
        if (roll < 80u) {
            out.blob.push_back(1u);
            out.blob.push_back(base);
            int nbytes = (k_blks + 7) / 8;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else if (roll < 99u) {
            out.blob.push_back(2u);
            out.blob.push_back(base);
            int nbytes = (k_blks + 3) / 4;
            for (int b = 0; b < nbytes; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else {
            out.blob.push_back(0u);
            for (int kb = 0; kb < k_blks; ++kb) out.blob.push_back(static_cast<uint8_t>(120u + (rng() % 12u)));
        }
    }
    return out;
}

struct CsrRouting {
    int M = 0;
    int E_act = 0;
    int max_m_cnt = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<int32_t> tok_to_pairs;
    std::vector<uint8_t> pair_slot;
};

enum class RoutingPattern { RandomZipf, TailHeavyZipf, Uniform };

static CsrRouting build_routing(
    int M, int target_e_act, RoutingPattern pat, uint32_t seed, int exp_offset, double zipf_alpha = 1.05
) {
    std::mt19937 rng(seed);
    const int E = kNumRoutedExperts;
    target_e_act = std::max(kTopK, std::min(target_e_act, std::min(M * kTopK, E)));
    std::vector<int> pool(static_cast<size_t>(target_e_act));
    for (int i = 0; i < target_e_act; ++i) pool[static_cast<size_t>(i)] = (exp_offset + i) % E;
    std::sort(pool.begin(), pool.end());

    std::vector<int> ranked_pool = pool;
    if (pat == RoutingPattern::RandomZipf) std::shuffle(ranked_pool.begin(), ranked_pool.end(), rng);
    else if (pat == RoutingPattern::TailHeavyZipf) std::reverse(ranked_pool.begin(), ranked_pool.end());

    std::vector<double> cdf(static_cast<size_t>(target_e_act));
    double sum = 0.0;
    for (int i = 0; i < target_e_act; ++i) {
        double w = (pat == RoutingPattern::Uniform) ? 1.0 : (1.0 / std::pow(static_cast<double>(i + 1), zipf_alpha));
        sum += w;
        cdf[static_cast<size_t>(i)] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::vector<std::vector<int>> tok_eids(static_cast<size_t>(M));
    std::vector<std::vector<float>> tok_rws(static_cast<size_t>(M), std::vector<float>(kTopK));
    int forced_tail_idx = target_e_act - 1;
    int remaining_forced = std::min(target_e_act, std::max(0, target_e_act - std::min(target_e_act, M * kTopK / 3)));
    for (int m = 0; m < M; ++m) {
        auto& v = tok_eids[static_cast<size_t>(m)];
        while (static_cast<int>(v.size()) < kTopK) {
            int cand;
            if (remaining_forced > 0 && forced_tail_idx >= 0 && (static_cast<int>(v.size()) >= 3 || M * kTopK - m * kTopK <= remaining_forced + 6)) {
                cand = ranked_pool[static_cast<size_t>(forced_tail_idx--)];
                --remaining_forced;
            } else {
                double u = static_cast<double>(rng()) / static_cast<double>(rng.max());
                int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (idx >= target_e_act) idx = target_e_act - 1;
                cand = ranked_pool[static_cast<size_t>(idx)];
            }
            if (std::find(v.begin(), v.end(), cand) == v.end()) v.push_back(cand);
        }
        std::sort(v.begin(), v.end());
        float rw_sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] = 0.05f + 0.35f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            rw_sum += tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
        }
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] =
                (tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] / rw_sum) * kRoutedScalingFactor;
        }
    }

    std::vector<int> cnt(static_cast<size_t>(E), 0);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < kTopK; ++k) ++cnt[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];

    CsrRouting r;
    r.M = M;
    std::vector<int> e_to_ei(static_cast<size_t>(E), -1);
    r.expert_offs.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (cnt[static_cast<size_t>(e)] > 0) {
            e_to_ei[static_cast<size_t>(e)] = static_cast<int>(r.active_exp.size());
            r.active_exp.push_back(e);
            r.expert_offs.push_back(r.expert_offs.back() + cnt[static_cast<size_t>(e)]);
            if (cnt[static_cast<size_t>(e)] > r.max_m_cnt) r.max_m_cnt = cnt[static_cast<size_t>(e)];
        }
    }
    r.E_act = static_cast<int>(r.active_exp.size());
    r.expert_rows.resize(static_cast<size_t>(M * kTopK));
    r.pair_rw.resize(static_cast<size_t>(M * kTopK));
    r.tok_to_pairs.resize(static_cast<size_t>(M * kTopK));
    r.pair_slot.resize(static_cast<size_t>(M * kTopK));
    std::vector<int> cursor(static_cast<size_t>(r.E_act));
    for (int ei = 0; ei < r.E_act; ++ei) cursor[static_cast<size_t>(ei)] = r.expert_offs[static_cast<size_t>(ei)];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            int ei = e_to_ei[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];
            int p = cursor[static_cast<size_t>(ei)]++;
            r.expert_rows[static_cast<size_t>(p)] = m;
            r.pair_rw[static_cast<size_t>(p)] = tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
            r.pair_slot[static_cast<size_t>(p)] = static_cast<uint8_t>(k);
            r.tok_to_pairs[static_cast<size_t>(m * kTopK + k)] = p;
        }
    }
    return r;
}

struct DeviceRoutingSlot {
    int32_t* d_active_exp = nullptr;
    int32_t* d_expert_offs = nullptr;
    int32_t* d_expert_rows = nullptr;
    float*   d_pair_rw = nullptr;
    int32_t* d_tok_to_pairs = nullptr;
    uint8_t* d_pair_slot = nullptr;
    int32_t* d_num_active = nullptr;
    int E_act = 0;
    int max_m_cnt = 0;

    void upload(const CsrRouting& r) {
        E_act = r.E_act;
        max_m_cnt = r.max_m_cnt;
        CHECK_CUDA(cudaMalloc(&d_active_exp, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_offs, (kNumRoutedExperts + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_rows, r.expert_rows.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_rw, r.pair_rw.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tok_to_pairs, r.tok_to_pairs.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, r.pair_slot.size() * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));

        CHECK_CUDA(cudaMemset(d_active_exp, 0, kNumRoutedExperts * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_active_exp, r.active_exp.data(), r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_offs, r.expert_offs.data(), r.expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_rows, r.expert_rows.data(), r.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_rw, r.pair_rw.data(), r.pair_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tok_to_pairs, r.tok_to_pairs.data(), r.tok_to_pairs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, r.pair_slot.data(), r.pair_slot.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        int32_t na = r.E_act;
        CHECK_CUDA(cudaMemcpy(d_num_active, &na, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void free_all() {
        if (d_active_exp) cudaFree(d_active_exp);
        if (d_expert_offs) cudaFree(d_expert_offs);
        if (d_expert_rows) cudaFree(d_expert_rows);
        if (d_pair_rw) cudaFree(d_pair_rw);
        if (d_tok_to_pairs) cudaFree(d_tok_to_pairs);
        if (d_pair_slot) cudaFree(d_pair_slot);
        if (d_num_active) cudaFree(d_num_active);
        *this = DeviceRoutingSlot{};
    }
};

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, SMEM/SM=%zu KiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024u);

    cudaStream_t stream = nullptr, s_aux = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaStreamCreate(&s_aux));
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    // Warm up GB10 boost clocks
    {
        uint8_t* d_warm = nullptr;
        CHECK_CUDA(cudaMalloc(&d_warm, 64u << 20));
        for (int i = 0; i < 40; ++i) CHECK_CUDA(cudaMemsetAsync(d_warm, i & 255, 64u << 20, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(d_warm);
    }

    // ------------------------------------------------------------------------
    // 0. Occupancy Report
    // ------------------------------------------------------------------------
    std::printf("\n[0] Kernel Occupancy Report (GB10 sm_121a, 48 SMs):\n");
    {
        auto show_occ = [](const char* name, auto fn) {
            int b = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, 128, 0);
            std::printf("    %-44s : %d CTAs/SM (%d total)\n", name, b, b * kSMs);
        };
        show_occ("Ref BINV=1 Router 48C",          ref_binv1_bf16_tc_router_kernel);
        show_occ("P12 SharedW1W3 144C <M8,PDL>",   ds41::decode_fused::rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, true, 8>);
        show_occ("P12 SharedW1W3 144C <M16,PDL>",  ds41::decode_fused::rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, true, 16>);
        show_occ("P17E CoSched 192C <M8,K16,S2,1L>",  ds41::decode_fused::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<8, 16, 2, true, true>);
        show_occ("P17E CoSched 192C <M16,K8,S3,1L>",  ds41::decode_fused::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<16, 8, 3, true, true>);
        show_occ("P17E CoSched 192C <M8,K16,S2,2L>",  ds41::decode_fused::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<8, 16, 2, true, false>);
        show_occ("P17E CoSched 192C <M16,K8,S3,2L>",  ds41::decode_fused::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<16, 8, 3, true, false>);
        show_occ("P17E LPT-1K Fused <576,C3-LF>",  ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, false, true, false>);
        show_occ("P17E LPT-1K Fused <576,C3-TK>",  ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, false, false, true, true>);
        show_occ("P17E LPT-1K Fused <576,H2-TK>",  ds41::decode_moe_lpt::rt_moe_decode_lpt_fused_kernel<576, true, true, false, true>);
    }

    int total_bit_diffs = 0;

    // ========================================================================
    // PART 1: BINV=1 Exact 192-CTA Co-Scheduled Router + Shared W1W3 (M=1..16)
    // ========================================================================
    {
        constexpr int H = kHiddenSize;           // 5120
        constexpr int I_sh = kMoeInterPerRank;   // 576
        constexpr int E = kNumRoutedExperts;     // 384
        constexpr int RING = 8;                  // 8 x (5.90 + 3.93) = 78.6 MB >> 24 MiB L2!

        std::mt19937 rng(170501u);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        std::vector<__nv_bfloat16> hX(16 * H);
        std::vector<uint8_t> hA(16 * H), hAs(16 * (H / 32));
        std::vector<float> hBias(E);
        for (int i = 0; i < 16 * H; ++i) hX[i] = __float2bfloat16(nd(rng));
        for (int i = 0; i < E; ++i) hBias[i] = nd(rng) * 0.1f;
        // Generate quantized A_fp8 / A_scale
        for (int m = 0; m < 16; ++m) {
            for (int kb = 0; kb < H / 32; ++kb) {
                float amax = 1e-4f;
                for (int c = 0; c < 32; ++c) amax = std::max(amax, std::fabs(__bfloat162float(hX[m * H + kb * 32 + c])));
                float raw = amax * (1.0f / 448.0f);
                uint32_t bits; std::memcpy(&bits, &raw, 4);
                uint32_t exp = (bits >> 23) & 0xFFu;
                if ((bits & 0x7FFFFFu) != 0u && exp < 254u) ++exp;
                if (exp == 0u) exp = 1u;
                uint8_t sc = static_cast<uint8_t>(exp);
                uint32_t inv_bits = (sc >= 254u ? 1u : (254u - sc)) << 23;
                float inv_s; std::memcpy(&inv_s, &inv_bits, 4);
                hAs[m * (H / 32) + kb] = sc;
                for (int c = 0; c < 32; ++c) {
                    hA[m * H + kb * 32 + c] = f32_to_e4m3_host(__bfloat162float(hX[m * H + kb * 32 + c]) * inv_s);
                }
            }
        }

        __nv_bfloat16* dX = nullptr;
        uint8_t *dA = nullptr, *dAs = nullptr;
        float* dBias = nullptr;
        CHECK_CUDA(cudaMalloc(&dX, hX.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMalloc(&dBias, hBias.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dBias, hBias.data(), hBias.size() * sizeof(float), cudaMemcpyHostToDevice));

        __nv_bfloat16* dWr[RING]{};
        uint8_t *dW1[RING]{}, *dW1s[RING]{}, *dW3[RING]{}, *dW3s[RING]{};
        std::vector<__nv_bfloat16> hWr(E * H);
        std::vector<uint8_t> hW1, hW1s, hW3, hW3s;
        for (int i = 0; i < RING; ++i) {
            for (size_t k = 0; k < hWr.size(); ++k) hWr[k] = __float2bfloat16(nd(rng) * 0.25f);
            gen_fp8_weights(I_sh, H, 1700u + static_cast<uint64_t>(i) * 2u, true, hW1, hW1s);
            gen_fp8_weights(I_sh, H, 1701u + static_cast<uint64_t>(i) * 2u, true, hW3, hW3s);
            CHECK_CUDA(cudaMalloc(&dWr[i], hWr.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&dW1[i], hW1.size()));
            CHECK_CUDA(cudaMalloc(&dW1s[i], hW1s.size()));
            CHECK_CUDA(cudaMalloc(&dW3[i], hW3.size()));
            CHECK_CUDA(cudaMalloc(&dW3s[i], hW3s.size()));
            CHECK_CUDA(cudaMemcpy(dWr[i], hWr.data(), hWr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW1[i], hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW1s[i], hW1s.data(), hW1s.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW3[i], hW3.data(), hW3.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW3s[i], hW3s.data(), hW3s.size(), cudaMemcpyHostToDevice));
        }

        // Reference & candidate output buffers
        float *dRawR, *dRawN, *dRwR, *dRwN, *dPrwR, *dPrwN, *dShScr;
        int32_t *dIdsR, *dIdsN, *dAeR, *dAeN, *dEoR, *dEoN, *dErR, *dErN, *dTpR, *dTpN, *dNaR, *dNaN;
        uint8_t *dPsR, *dPsN, *dShFp8R, *dShScR, *dShFp8N, *dShScN;
        uint32_t *dWcR, *dWcN, *dShCtr, *dDummyFlag;
        CHECK_CUDA(cudaMalloc(&dRawR, 16 * E * 4));  CHECK_CUDA(cudaMalloc(&dRawN, 16 * E * 4));
        CHECK_CUDA(cudaMalloc(&dIdsR, 16 * 6 * 4));  CHECK_CUDA(cudaMalloc(&dIdsN, 16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dRwR,  16 * 6 * 4));  CHECK_CUDA(cudaMalloc(&dRwN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dAeR,  E * 4));       CHECK_CUDA(cudaMalloc(&dAeN,  E * 4));
        CHECK_CUDA(cudaMalloc(&dEoR,  (E + 1) * 4)); CHECK_CUDA(cudaMalloc(&dEoN,  (E + 1) * 4));
        CHECK_CUDA(cudaMalloc(&dErR,  16 * 6 * 4));  CHECK_CUDA(cudaMalloc(&dErN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dPrwR, 16 * 6 * 4));  CHECK_CUDA(cudaMalloc(&dPrwN, 16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dTpR,  16 * 6 * 4));  CHECK_CUDA(cudaMalloc(&dTpN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dPsR,  16 * 6));      CHECK_CUDA(cudaMalloc(&dPsN,  16 * 6));
        CHECK_CUDA(cudaMalloc(&dNaR,  4));           CHECK_CUDA(cudaMalloc(&dNaN,  4));
        CHECK_CUDA(cudaMalloc(&dWcR,  32 * 4));      CHECK_CUDA(cudaMalloc(&dWcN,  32 * 4));
        CHECK_CUDA(cudaMalloc(&dShScr, 2 * 16 * I_sh * 4));
        CHECK_CUDA(cudaMalloc(&dShCtr, 32 * 4));
        CHECK_CUDA(cudaMalloc(&dShFp8R, 16 * I_sh)); CHECK_CUDA(cudaMalloc(&dShScR, 16 * (I_sh / 32)));
        CHECK_CUDA(cudaMalloc(&dShFp8N, 16 * I_sh)); CHECK_CUDA(cudaMalloc(&dShScN, 16 * (I_sh / 32)));
        CHECK_CUDA(cudaMalloc(&dDummyFlag, 4));
        CHECK_CUDA(cudaMemset(dWcR, 0, 32 * 4));
        CHECK_CUDA(cudaMemset(dWcN, 0, 32 * 4));
        CHECK_CUDA(cudaMemset(dShCtr, 0, 32 * 4));

        // Precompute standalone M=1 BINV=1 ground truth for EVERY row m = 0..15!
        std::vector<float>   m1_raw(16 * E);
        std::vector<int32_t> m1_ids(16 * 6);
        std::vector<float>   m1_rw(16 * 6);
        std::vector<uint8_t> m1_sh_fp8(16 * I_sh);
        std::vector<uint8_t> m1_sh_sc(16 * (I_sh / 32));
        for (int m = 0; m < 16; ++m) {
            ref_binv1_bf16_tc_router_kernel<<<48, 128, 0, stream>>>(dX + m * H, dWr[0], dRawR, 1, E, H);
            ds41::decode_fused::launch_router_topk6_csr_p15i(
                dRawR, dBias, ds41::pack::DTYPE_F32, dIdsR, dRwR,
                dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, 1, stream, 0);
            ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                dA + m * H, dAs + m * (H / 32), dW1[0], dW1s[0], dW3[0], dW3s[0],
                dShScr, dShCtr, dShFp8R, dShScR, 1, I_sh, H, stream, 0);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(&m1_raw[m * E], dRawR, E * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&m1_ids[m * 6], dIdsR, 6 * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&m1_rw[m * 6],  dRwR,  6 * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&m1_sh_fp8[m * I_sh], dShFp8R, I_sh, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&m1_sh_sc[m * (I_sh / 32)], dShScR, I_sh / 32, cudaMemcpyDeviceToHost));
        }

        std::printf("\n[1] Part 1: BINV=1 Exact 192-CTA Co-Scheduled Router+Shared W1W3 (M=1..16, 40L Cold-L2):\n");
        const int Ms[] = {1, 4, 6, 7, 8, 12, 16};
        for (int M : Ms) {
            // Run batched reference
            ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                dA, dAs, dW1[0], dW1s[0], dW3[0], dW3s[0], dShScr, dShCtr, dShFp8R, dShScR, M, I_sh, H, stream, 1);
            ref_binv1_bf16_tc_router_kernel<<<48, 128, 0, stream>>>(dX, dWr[0], dRawR, M, E, H);
            ds41::decode_fused::launch_router_topk6_csr_p15i(
                dRawR, dBias, ds41::pack::DTYPE_F32, dIdsR, dRwR,
                dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, stream, 1);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            auto check_variant = [&](bool fuse_topk, const char* tag) -> size_t {
                CHECK_CUDA(cudaMemset(dRawN, 0xCC, 16 * E * 4));
                CHECK_CUDA(cudaMemset(dIdsN, 0xCC, 16 * 6 * 4));
                CHECK_CUDA(cudaMemset(dRwN,  0xCC, 16 * 6 * 4));
                CHECK_CUDA(cudaMemset(dAeN,  0xCC, E * 4));
                CHECK_CUDA(cudaMemset(dEoN,  0xCC, (E + 1) * 4));
                CHECK_CUDA(cudaMemset(dErN,  0xCC, 16 * 6 * 4));
                CHECK_CUDA(cudaMemset(dPrwN, 0xCC, 16 * 6 * 4));
                CHECK_CUDA(cudaMemset(dTpN,  0xCC, 16 * 6 * 4));
                CHECK_CUDA(cudaMemset(dPsN,  0xCC, 16 * 6));
                CHECK_CUDA(cudaMemset(dShFp8N, 0xCC, 16 * I_sh));
                CHECK_CUDA(cudaMemset(dShScN,  0xCC, 16 * (I_sh / 32)));

                ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                    dA, dAs, dW1[0], dW1s[0], dW3[0], dW3s[0], dShScr, dShCtr,
                    dShFp8N, dShScN, I_sh, dX, dWr[0], dBias, ds41::pack::DTYPE_F32,
                    dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                    M, H, stream, 1, fuse_topk);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<float>   rawR(M * E), rawN(M * E), rwR(M * 6), rwN(M * 6), prwR(M * 6), prwN(M * 6);
                std::vector<int32_t> idsR(M * 6), idsN(M * 6), aeR(E), aeN(E), eoR(E + 1), eoN(E + 1);
                std::vector<int32_t> erR(M * 6), erN(M * 6), tpR(M * 6), tpN(M * 6);
                std::vector<uint8_t> psR(M * 6), psN(M * 6), fR(M * I_sh), fN(M * I_sh), sR(M * 18), sN(M * 18);
                int32_t naR = 0, naN = 0;
                CHECK_CUDA(cudaMemcpy(&naR, dNaR, 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(&naN, dNaN, 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(rawR.data(), dRawR, rawR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(rawN.data(), dRawN, rawN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(idsR.data(), dIdsR, idsR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(idsN.data(), dIdsN, idsN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(rwR.data(),  dRwR,  rwR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(rwN.data(),  dRwN,  rwN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(aeR.data(),  dAeR,  aeR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(aeN.data(),  dAeN,  aeN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(eoR.data(),  dEoR,  eoR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(eoN.data(),  dEoN,  eoN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(erR.data(),  dErR,  erR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(erN.data(),  dErN,  erN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(prwR.data(), dPrwR, prwR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(prwN.data(), dPrwN, prwN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(tpR.data(),  dTpR,  tpR.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(tpN.data(),  dTpN,  tpN.size() * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(psR.data(),  dPsR,  psR.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(psN.data(),  dPsN,  psN.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(fR.data(),   dShFp8R, fR.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(fN.data(),   dShFp8N, fN.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(sR.data(),   dShScR,  sR.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(sN.data(),   dShScN,  sN.size(), cudaMemcpyDeviceToHost));

                size_t diffs = (naR != naN ? 1u : 0u);
                diffs += count_bit_diffs(rawR.data(), rawN.data(), rawR.size() * 4);
                diffs += count_bit_diffs(idsR.data(), idsN.data(), idsR.size() * 4);
                diffs += count_bit_diffs(rwR.data(),  rwN.data(),  rwR.size() * 4);
                diffs += count_bit_diffs(aeR.data(),  aeN.data(),  aeR.size() * 4);
                diffs += count_bit_diffs(eoR.data(),  eoN.data(),  eoR.size() * 4);
                diffs += count_bit_diffs(erR.data(),  erN.data(),  erR.size() * 4);
                diffs += count_bit_diffs(prwR.data(), prwN.data(), prwR.size() * 4);
                diffs += count_bit_diffs(tpR.data(),  tpN.data(),  tpR.size() * 4);
                diffs += count_bit_diffs(psR.data(),  psN.data(),  psR.size());
                diffs += count_bit_diffs(fR.data(),   fN.data(),   fR.size());
                diffs += count_bit_diffs(sR.data(),   sN.data(),   sR.size());

                // Strict M=1 BINV=1 row-by-row check!
                size_t m1_diffs = 0;
                for (int m = 0; m < M; ++m) {
                    m1_diffs += count_bit_diffs(&m1_raw[m * E], &rawN[m * E], E * 4);
                    m1_diffs += count_bit_diffs(&m1_ids[m * 6], &idsN[m * 6], 6 * 4);
                    m1_diffs += count_bit_diffs(&m1_rw[m * 6],  &rwN[m * 6],  6 * 4);
                    m1_diffs += count_bit_diffs(&m1_sh_fp8[m * I_sh], &fN[m * I_sh], I_sh);
                    m1_diffs += count_bit_diffs(&m1_sh_sc[m * 18], &sN[m * 18], 18);
                }
                if (diffs != 0 || m1_diffs != 0) {
                    std::fprintf(stderr, "FAIL Part 1 M=%d (%s): ref_diffs=%zu m1_binv_diffs=%zu\n", M, tag, diffs, m1_diffs);
                }
                return diffs + m1_diffs;
            };

            const size_t d1l = check_variant(true,  "1-launch");
            const size_t d2l = check_variant(false, "2-launch");
            total_bit_diffs += static_cast<int>(d1l + d2l);

            // 5x CUDA-Graph replay determinism check (1-launch self-resetting counters!)
            {
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                    dA, dAs, dW1[0], dW1s[0], dW3[0], dW3s[0], dShScr, dShCtr,
                    dShFp8N, dShScN, I_sh, dX, dWr[0], dBias, ds41::pack::DTYPE_F32,
                    dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                    M, H, stream, 1, true);
                CHECK_CUDA(cudaStreamEndCapture(stream, &g));
                CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                std::vector<uint8_t> snap_ids(M * 6 * 4), snap_fp8(M * I_sh), cur_ids(M * 6 * 4), cur_fp8(M * I_sh);
                for (int rep = 0; rep < 5; ++rep) {
                    CHECK_CUDA(cudaGraphLaunch(ge, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    CHECK_CUDA(cudaMemcpy(cur_ids.data(), dIdsN, cur_ids.size(), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(cur_fp8.data(), dShFp8N, cur_fp8.size(), cudaMemcpyDeviceToHost));
                    if (rep == 0) { snap_ids = cur_ids; snap_fp8 = cur_fp8; }
                    else {
                        size_t gd = count_bit_diffs(snap_ids.data(), cur_ids.data(), snap_ids.size()) +
                                    count_bit_diffs(snap_fp8.data(), cur_fp8.data(), snap_fp8.size());
                        total_bit_diffs += static_cast<int>(gd);
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(ge));
                CHECK_CUDA(cudaGraphDestroy(g));
            }

            // Cold-L2 40L CUDA-Graph timing:
            // (A) Old BINV=1 dual-stream (exact current production path: fork s_aux_ shared_w1w3 + stream_ bf16_tc + topk6_csr + join)
            const double t_old_dual = time_graph_ring_us(RING, 30, stream, [&](int i) {
                dummy_pdl_producer_kernel<<<1, 32, 0, stream>>>(dDummyFlag, static_cast<uint32_t>(i));
                CHECK_CUDA(cudaEventRecord(ev_fork, stream));
                CHECK_CUDA(cudaStreamWaitEvent(s_aux, ev_fork, 0));
                ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr, dShFp8R, dShScR, M, I_sh, H, s_aux, 1);
                CHECK_CUDA(cudaEventRecord(ev_join, s_aux));
                ref_binv1_bf16_tc_router_kernel<<<48, 128, 0, stream>>>(dX, dWr[i], dRawR, M, E, H);
                ds41::decode_fused::launch_router_topk6_csr_p15i(
                    dRawR, dBias, ds41::pack::DTYPE_F32, dIdsR, dRwR,
                    dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, stream, 1);
                CHECK_CUDA(cudaStreamWaitEvent(stream, ev_join, 0));
            });

            // (B) Old BINV=1 sequential same-stream
            const double t_old_seq = time_graph_ring_us(RING, 30, stream, [&](int i) {
                dummy_pdl_producer_kernel<<<1, 32, 0, stream>>>(dDummyFlag, static_cast<uint32_t>(i));
                ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr, dShFp8R, dShScR, M, I_sh, H, stream, 1);
                ref_binv1_bf16_tc_router_kernel<<<48, 128, 0, stream>>>(dX, dWr[i], dRawR, M, E, H);
                ds41::decode_fused::launch_router_topk6_csr_p15i(
                    dRawR, dBias, ds41::pack::DTYPE_F32, dIdsR, dRwR,
                    dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, stream, 1);
            });

            // (C) P17E 192-CTA Co-Scheduled 2-launch
            const double t_p17e_2l = time_graph_ring_us(RING, 30, stream, [&](int i) {
                dummy_pdl_producer_kernel<<<1, 32, 0, stream>>>(dDummyFlag, static_cast<uint32_t>(i));
                ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr,
                    dShFp8N, dShScN, I_sh, dX, dWr[i], dBias, ds41::pack::DTYPE_F32,
                    dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                    M, H, stream, 1, false);
            });

            // (C2) P17E 192-CTA Co-Scheduled 2-launch with S3/K8 (M<=8 test too!)
            const double t_p17e_2l_s3 = time_graph_ring_us(RING, 30, stream, [&](int i) {
                dummy_pdl_producer_kernel<<<1, 32, 0, stream>>>(dDummyFlag, static_cast<uint32_t>(i));
                if (M <= 8) {
                    ds41::decode_fused::detail::launch_pdl_kernel<true>(
                        dim3(192), dim3(128), 0, stream,
                        ds41::decode_fused::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<8, 8, 3, true, false>,
                        dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr,
                        dShFp8N, dShScN, I_sh, dX, dWr[i], static_cast<const void*>(dBias), ds41::pack::DTYPE_F32,
                        dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN, M, H);
                    ds41::decode_fused::launch_router_topk6_csr_p15i(
                        dRawN, dBias, ds41::pack::DTYPE_F32, dIdsN, dRwN,
                        dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN, M, stream, 1);
                } else {
                    ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                        dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr,
                        dShFp8N, dShScN, I_sh, dX, dWr[i], dBias, ds41::pack::DTYPE_F32,
                        dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                        M, H, stream, 1, false);
                }
            });

            // (D) P17E 192-CTA Co-Scheduled 1-launch (Fused TopK-6+CSR!)
            const double t_p17e_1l = time_graph_ring_us(RING, 30, stream, [&](int i) {
                dummy_pdl_producer_kernel<<<1, 32, 0, stream>>>(dDummyFlag, static_cast<uint32_t>(i));
                ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr,
                    dShFp8N, dShScN, I_sh, dX, dWr[i], dBias, ds41::pack::DTYPE_F32,
                    dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                    M, H, stream, 1, true);
            });

            const double d40_vs_dual = (t_p17e_2l - t_old_dual) * 40.0 / 1000.0;
            const double d40_vs_seq  = (t_p17e_2l - t_old_seq)  * 40.0 / 1000.0;
            const double d40_s3_dual = (t_p17e_2l_s3 - t_old_dual) * 40.0 / 1000.0;
            std::printf("    M=%2d | old_dual=%6.2f old_seq=%6.2f | 2L_K16=%6.2f (%+6.3fms) 2L_S3=%6.2f (%+6.3fms) 1L=%6.2f | vs seq=%+6.3fms | diffs=%zu\n",
                        M, t_old_dual, t_old_seq, t_p17e_2l, d40_vs_dual, t_p17e_2l_s3, d40_s3_dual, t_p17e_1l, d40_vs_seq, d1l + d2l);
        }

        // ====================================================================
        // PART 3: Optional Z2B shared_w1/w3 Cold-L2 GB10 Check
        // ====================================================================
        std::printf("\n[3] Part 3: Z2B shared_w1/w3 [576x5120] x2 Cold-L2 GB10 Check:\n");
        {
            ds41::z2b::Z2bDeviceTensor zW1[RING]{}, zW3[RING]{};
            size_t raw_bytes_1 = static_cast<size_t>(I_sh) * H * 2u;
            size_t z2b_bytes_1 = 0u;
            ds41::z2b::Z2bEncodeOptions zopts{};
            zopts.threads = 8u;
            zopts.max_size_ratio = 0.0; // always encode so we can measure exact ratio & timing!
            zopts.weft_interleave = true;
            double bw_avg = 0.0;
            for (int i = 0; i < RING; ++i) {
                gen_fp8_weights(I_sh, H, 1700u + static_cast<uint64_t>(i) * 2u, true, hW1, hW1s);
                gen_fp8_weights(I_sh, H, 1701u + static_cast<uint64_t>(i) * 2u, true, hW3, hW3s);
                ds41::z2b::Z2bBlob enc1{}, enc3{};
                const bool ok1 = ds41::z2b::encode_mxfp8(
                    hW1.data(), hW1s.data(), I_sh, H, ds41::z2b::ScaleMode::Block32x32Raw8, zopts, enc1);
                const bool ok3 = ds41::z2b::encode_mxfp8(
                    hW3.data(), hW3s.data(), I_sh, H, ds41::z2b::ScaleMode::Block32x32Raw8, zopts, enc3);
                if (!ok1 || !ok3 || !enc1.compressed || !enc3.compressed) {
                    std::fprintf(stderr, "Z2B encode failed for shared_w1/w3 (ok=%d,%d comp=%d,%d)\n",
                                 ok1 ? 1 : 0, ok3 ? 1 : 0, enc1.compressed ? 1 : 0, enc3.compressed ? 1 : 0);
                    std::exit(1);
                }
                CHECK_CUDA(ds41::z2b::upload_z2b_tensor(enc1, zW1[i]));
                CHECK_CUDA(ds41::z2b::upload_z2b_tensor(enc3, zW3[i]));
                bw_avg += 0.5 * (enc1.stats.bits_per_weight + enc3.stats.bits_per_weight);
                if (i == 0) z2b_bytes_1 = zW1[i].bytes + zW3[i].bytes;
            }
            std::printf("    40L footprint (shared_w1+w3, %.2f b/w): raw=%.1f MiB, Z2B=%.1f MiB (ratio=%.3f)\n",
                        bw_avg / RING,
                        static_cast<double>(raw_bytes_1 * 40u) / (1024.0 * 1024.0),
                        static_cast<double>(z2b_bytes_1 * 40u) / (1024.0 * 1024.0),
                        static_cast<double>(z2b_bytes_1) / static_cast<double>(raw_bytes_1));

            ds41::z2b::Z2bDecodeLaunchConfig zcfg{};
            zcfg.out_bf16   = false;
            zcfg.enable_pdl = true;
            for (int M : {1, 6, 8, 16}) {
                const double t_raw_sh = time_graph_ring_us(RING, 30, stream, [&](int i) {
                    ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                        dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr, dShFp8R, dShScR, M, I_sh, H, stream, 1);
                });
                const double t_z2b_w1w3_only = time_graph_ring_us(RING, 30, stream, [&](int i) {
                    CHECK_CUDA(ds41::z2b::launch_linear_z2b_mxfp8_decode(
                        dA, dAs, zW1[i].view, dShScr, static_cast<uint32_t>(M), zcfg, stream));
                    CHECK_CUDA(ds41::z2b::launch_linear_z2b_mxfp8_decode(
                        dA, dAs, zW3[i].view, dShScr + M * I_sh, static_cast<uint32_t>(M), zcfg, stream));
                });
                const double t_raw_cosched = time_graph_ring_us(RING, 30, stream, [&](int i) {
                    ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(
                        dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr,
                        dShFp8N, dShScN, I_sh, dX, dWr[i], dBias, ds41::pack::DTYPE_F32,
                        dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN,
                        M, H, stream, 1, true);
                });
                std::printf("    M=%2d | raw_sh144C=%6.2f us | Z2B_w1+w3(no swiglu/rtr)=%6.2f us (delta=%+6.2f us/L) | P17E_192C(+router)=%6.2f us\n",
                            M, t_raw_sh, t_z2b_w1w3_only, t_z2b_w1w3_only - t_raw_sh, t_raw_cosched);
            }
            for (int i = 0; i < RING; ++i) {
                ds41::z2b::free_z2b_tensor(zW1[i]);
                ds41::z2b::free_z2b_tensor(zW3[i]);
            }
        }

        for (int i = 0; i < RING; ++i) {
            cudaFree(dWr[i]); cudaFree(dW1[i]); cudaFree(dW1s[i]); cudaFree(dW3[i]); cudaFree(dW3s[i]);
        }
        cudaFree(dX); cudaFree(dA); cudaFree(dAs); cudaFree(dBias);
        cudaFree(dRawR); cudaFree(dRawN); cudaFree(dIdsR); cudaFree(dIdsN);
        cudaFree(dRwR); cudaFree(dRwN); cudaFree(dAeR); cudaFree(dAeN);
        cudaFree(dEoR); cudaFree(dEoN); cudaFree(dErR); cudaFree(dErN);
        cudaFree(dPrwR); cudaFree(dPrwN); cudaFree(dTpR); cudaFree(dTpN);
        cudaFree(dPsR); cudaFree(dPsN); cudaFree(dNaR); cudaFree(dNaN);
        cudaFree(dWcR); cudaFree(dWcN); cudaFree(dShScr); cudaFree(dShCtr);
        cudaFree(dShFp8R); cudaFree(dShScR); cudaFree(dShFp8N); cudaFree(dShScN);
        cudaFree(dDummyFlag);
    }

    // ========================================================================
    // PART 2: LPT-1K Controlled Non-Blocking Early W2 Admission (384 Experts)
    // ========================================================================
    {
        constexpr int H = kHiddenSize;           // 5120
        constexpr int I_rank = kMoeInterPerRank; // 576
        constexpr int E = kNumRoutedExperts;     // 384
        constexpr int K_blks_H = H / 32;         // 160
        constexpr int K_blks_I = I_rank / 32;    // 18

        const size_t w1_exp_bytes = static_cast<size_t>(I_rank) * (H / 2);
        const size_t w2_exp_bytes = static_cast<size_t>(H) * (I_rank / 2);
        uint8_t *d_w1_pool = nullptr, *d_w3_pool = nullptr, *d_w2_pool = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes));
        CHECK_CUDA(cudaMalloc(&d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes));
        CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes));
        fill_bytes_pattern_kernel<<<256, 256>>>(d_w1_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x1111u, false);
        fill_bytes_pattern_kernel<<<256, 256>>>(d_w3_pool, static_cast<size_t>(E) * w1_exp_bytes, 0x3333u, false);
        fill_bytes_pattern_kernel<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2_exp_bytes, 0x2222u, false);

        std::vector<uint8_t> h_s1_all, h_s3_all, h_s2_all;
        std::vector<uint32_t> h_o1_all, h_o3_all, h_o2_all;
        std::vector<size_t> s1_off(E), s3_off(E), s2_off(E), o1_off(E), o3_off(E), o2_off(E);
        for (int e = 0; e < E; ++e) {
            auto p1 = pack_hybrid_scales(I_rank, K_blks_H, 1000u + static_cast<uint32_t>(e));
            auto p3 = pack_hybrid_scales(I_rank, K_blks_H, 2000u + static_cast<uint32_t>(e));
            auto p2 = pack_hybrid_scales(H,      K_blks_I, 3000u + static_cast<uint32_t>(e));
            s1_off[e] = h_s1_all.size(); o1_off[e] = h_o1_all.size();
            h_s1_all.insert(h_s1_all.end(), p1.blob.begin(), p1.blob.end());
            h_o1_all.insert(h_o1_all.end(), p1.offs.begin(), p1.offs.end());
            s3_off[e] = h_s3_all.size(); o3_off[e] = h_o3_all.size();
            h_s3_all.insert(h_s3_all.end(), p3.blob.begin(), p3.blob.end());
            h_o3_all.insert(h_o3_all.end(), p3.offs.begin(), p3.offs.end());
            s2_off[e] = h_s2_all.size(); o2_off[e] = h_o2_all.size();
            h_s2_all.insert(h_s2_all.end(), p2.blob.begin(), p2.blob.end());
            h_o2_all.insert(h_o2_all.end(), p2.offs.begin(), p2.offs.end());
        }

        uint8_t *d_s1_pool, *d_s3_pool, *d_s2_pool;
        uint32_t *d_o1_pool, *d_o3_pool, *d_o2_pool;
        CHECK_CUDA(cudaMalloc(&d_s1_pool, h_s1_all.size()));
        CHECK_CUDA(cudaMalloc(&d_s3_pool, h_s3_all.size()));
        CHECK_CUDA(cudaMalloc(&d_s2_pool, h_s2_all.size()));
        CHECK_CUDA(cudaMalloc(&d_o1_pool, h_o1_all.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_o3_pool, h_o3_all.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_o2_pool, h_o2_all.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_s1_pool, h_s1_all.data(), h_s1_all.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s3_pool, h_s3_all.data(), h_s3_all.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_pool, h_s2_all.data(), h_s2_all.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o1_pool, h_o1_all.data(), h_o1_all.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o3_pool, h_o3_all.data(), h_o3_all.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_o2_pool, h_o2_all.data(), h_o2_all.size() * 4, cudaMemcpyHostToDevice));

        std::vector<const uint8_t*> h_w1p(E), h_w3p(E), h_w2p(E), h_s1p(E), h_s3p(E), h_s2p(E);
        std::vector<const uint32_t*> h_o1p(E), h_o3p(E), h_o2p(E);
        for (int e = 0; e < E; ++e) {
            h_w1p[e] = d_w1_pool + static_cast<size_t>(e) * w1_exp_bytes;
            h_w3p[e] = d_w3_pool + static_cast<size_t>(e) * w1_exp_bytes;
            h_w2p[e] = d_w2_pool + static_cast<size_t>(e) * w2_exp_bytes;
            h_s1p[e] = d_s1_pool + s1_off[e]; h_o1p[e] = d_o1_pool + o1_off[e];
            h_s3p[e] = d_s3_pool + s3_off[e]; h_o3p[e] = d_o3_pool + o3_off[e];
            h_s2p[e] = d_s2_pool + s2_off[e]; h_o2p[e] = d_o2_pool + o2_off[e];
        }

        const uint8_t **d_w1p, **d_w3p, **d_w2p, **d_s1p, **d_s3p, **d_s2p;
        const uint32_t **d_o1p, **d_o3p, **d_o2p;
        CHECK_CUDA(cudaMalloc(&d_w1p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w1p, h_w1p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_w3p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w3p, h_w3p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_w2p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_w2p, h_w2p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_s1p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s1p, h_s1p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_s3p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s3p, h_s3p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_s2p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_s2p, h_s2p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_o1p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_o1p, h_o1p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_o3p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_o3p, h_o3p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_o2p, E * sizeof(void*))); CHECK_CUDA(cudaMemcpy(d_o2p, h_o2p.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        constexpr int MAX_M = 32;
        uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8_ref, *d_act_sc_ref, *d_act_fp8_new, *d_act_sc_new;
        float *d_shared_out, *d_pair_out, *d_moe_ref, *d_moe_new;
        uint32_t *d_tile_arr, *d_lpt_state, *d_sh_flag;
        CHECK_CUDA(cudaMalloc(&d_x_fp8, MAX_M * H));
        CHECK_CUDA(cudaMalloc(&d_x_sc,  MAX_M * K_blks_H));
        CHECK_CUDA(cudaMalloc(&d_act_fp8_ref, MAX_M * kTopK * I_rank));
        CHECK_CUDA(cudaMalloc(&d_act_sc_ref,  MAX_M * kTopK * K_blks_I));
        CHECK_CUDA(cudaMalloc(&d_act_fp8_new, MAX_M * kTopK * I_rank));
        CHECK_CUDA(cudaMalloc(&d_act_sc_new,  MAX_M * kTopK * K_blks_I));
        CHECK_CUDA(cudaMalloc(&d_shared_out,  MAX_M * H * 4));
        CHECK_CUDA(cudaMalloc(&d_pair_out,    MAX_M * kTopK * H * 4));
        CHECK_CUDA(cudaMalloc(&d_moe_ref,     MAX_M * H * 4));
        CHECK_CUDA(cudaMalloc(&d_moe_new,     MAX_M * H * 4));
        CHECK_CUDA(cudaMalloc(&d_tile_arr,    MAX_M * (H / 64) * 4));
        CHECK_CUDA(cudaMalloc(&d_lpt_state,   ds41::decode_moe_lpt::kLptStateU32Count * 4));
        CHECK_CUDA(cudaMalloc(&d_sh_flag,     4));
        fill_bytes_pattern_kernel<<<64, 256>>>(d_x_fp8, MAX_M * H, 0xAAAAu, true);
        std::vector<uint8_t> h_xsc(MAX_M * K_blks_H, 126u);
        std::vector<float> h_shout(MAX_M * H, 0.125f);
        CHECK_CUDA(cudaMemcpy(d_x_sc, h_xsc.data(), h_xsc.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_shared_out, h_shout.data(), h_shout.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_tile_arr, 0, MAX_M * (H / 64) * 4));
        CHECK_CUDA(cudaMemset(d_lpt_state, 0, ds41::decode_moe_lpt::kLptStateU32Count * 4));
        CHECK_CUDA(cudaMemset(d_sh_flag, 0, 4));
        CHECK_CUDA(cudaDeviceSynchronize());

        struct BenchCase { int M; int target_e_act; RoutingPattern pat; const char* pat_name; };
        const BenchCase cases[] = {
            { 4, 20, RoutingPattern::RandomZipf,    "RandZipf" },
            { 6, 26, RoutingPattern::RandomZipf,    "RandZipf" },
            { 8, 36, RoutingPattern::RandomZipf,    "RandZipf" },
            {12, 52, RoutingPattern::RandomZipf,    "RandZipf" },
            {16, 68, RoutingPattern::RandomZipf,    "RandZipf" },
            {32,128, RoutingPattern::RandomZipf,    "RandZipf" },
            { 8, 36, RoutingPattern::TailHeavyZipf, "TailZipf" },
            {16, 68, RoutingPattern::TailHeavyZipf, "TailZipf" },
            { 8, 36, RoutingPattern::Uniform,       "Uniform " },
            {16, 68, RoutingPattern::Uniform,       "Uniform " },
        };
        struct EarlyCfg { const char* name; int en; int kr; int fd; };
        const EarlyCfg cfgs[] = {
            {"Base(off)", 0, 0, 0},
            {"K4_F1/4",   1, 4, 4},
            {"K8_F1/4",   1, 8, 4},
            {"K12_F1/4",  1, 12, 4},
            {"K8_F1/3",   1, 8, 3},
            {"K12_F1/3",  1, 12, 3},
            {"K8_F1/2",   1, 8, 2},
        };

        std::printf("\n[2] Part 2: LPT-1K Non-Blocking Early W2 Admission (Cold-L2 384 Experts, 40L ms):\n");
        std::printf("    Case                | Base(off) |  K4_F1/4  |  K8_F1/4  | K12_F1/4  |  K8_F1/3  | K12_F1/3  |  K8_F1/2  | Best d40L | diffs\n");
        std::printf("    --------------------+-----------+-----------+-----------+-----------+-----------+-----------+-----------+-----------+------\n");

        constexpr int SLOTS = 6; // rotate across 384-expert cold ring
        for (const auto& bc : cases) {
            DeviceRoutingSlot slots[SLOTS];
            for (int s = 0; s < SLOTS; ++s) {
                int eoff = (s * 64) % E;
                auto r = build_routing(bc.M, bc.target_e_act, bc.pat, 17500u + static_cast<uint32_t>(bc.M * 31 + s), eoff);
                slots[s].upload(r);
            }

            // Reference: Base(off)
            CHECK_CUDA(cudaMemset(d_moe_ref, 0xCC, bc.M * H * 4));
            ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_w2p, d_s2p, d_o2p,
                d_act_fp8_ref, d_act_sc_ref, d_shared_out, d_pair_out, d_moe_ref,
                d_tile_arr, d_lpt_state, bc.M, H, I_rank, kSMs, stream, 0, nullptr, -1, {}, 0, 0, 0);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint8_t> h_moe_ref(bc.M * H * 4), h_moe_new(bc.M * H * 4);
            std::vector<uint8_t> h_act_ref(bc.M * kTopK * I_rank), h_act_new(bc.M * kTopK * I_rank);
            CHECK_CUDA(cudaMemcpy(h_moe_ref.data(), d_moe_ref, h_moe_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_act_ref.data(), d_act_fp8_ref, h_act_ref.size(), cudaMemcpyDeviceToHost));

            double ms40[7]{};
            size_t case_diffs = 0;
            for (int ci = 0; ci < 7; ++ci) {
                const auto& c = cfgs[ci];
                // Parity check (both without shared_done_flag and WITH shared_done_flag!)
                for (int use_shf : {0, 1}) {
                    CHECK_CUDA(cudaMemset(d_moe_new, 0xAA, bc.M * H * 4));
                    if (use_shf) set_flag_kernel<<<1, 1, 0, stream>>>(d_sh_flag, 1u);
                    ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                        d_x_fp8, d_x_sc, slots[0].d_expert_rows, slots[0].d_pair_rw, slots[0].d_pair_slot,
                        slots[0].d_expert_offs, slots[0].d_active_exp, slots[0].d_num_active,
                        d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_w2p, d_s2p, d_o2p,
                        d_act_fp8_new, d_act_sc_new, d_shared_out, d_pair_out, d_moe_new,
                        d_tile_arr, d_lpt_state, bc.M, H, I_rank, kSMs, stream, 0,
                        use_shf ? d_sh_flag : nullptr, -1, {}, c.en, c.kr, c.fd);
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    CHECK_CUDA(cudaMemcpy(h_moe_new.data(), d_moe_new, h_moe_new.size(), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_act_new.data(), d_act_fp8_new, h_act_new.size(), cudaMemcpyDeviceToHost));
                    case_diffs += count_bit_diffs(h_moe_ref.data(), h_moe_new.data(), h_moe_ref.size());
                    case_diffs += count_bit_diffs(h_act_ref.data(), h_act_new.data(), h_act_ref.size());
                }

                // Cold-L2 40L CUDA-Graph benchmark
                const double us = time_graph_ring_us(SLOTS, 20, stream, [&](int s) {
                    ds41::decode_moe_lpt::launch_decode_moe_lpt_fused(
                        d_x_fp8, d_x_sc, slots[s].d_expert_rows, slots[s].d_pair_rw, slots[s].d_pair_slot,
                        slots[s].d_expert_offs, slots[s].d_active_exp, slots[s].d_num_active,
                        d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_w2p, d_s2p, d_o2p,
                        d_act_fp8_new, d_act_sc_new, d_shared_out, d_pair_out, d_moe_new,
                        d_tile_arr, d_lpt_state, bc.M, H, I_rank, kSMs, stream, 0, nullptr, -1, {}, c.en, c.kr, c.fd);
                });
                ms40[ci] = us * 40.0 / 1000.0;
            }
            total_bit_diffs += static_cast<int>(case_diffs);

            double best_ms = ms40[1];
            for (int ci = 2; ci < 7; ++ci) best_ms = std::min(best_ms, ms40[ci]);
            std::printf("    M=%2d E=%3d %-8s | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %+7.3fms | %zu\n",
                        bc.M, slots[0].E_act, bc.pat_name,
                        ms40[0], ms40[1], ms40[2], ms40[3], ms40[4], ms40[5], ms40[6],
                        best_ms - ms40[0], case_diffs);

            for (int s = 0; s < SLOTS; ++s) slots[s].free_all();
        }

        cudaFree(d_w1_pool); cudaFree(d_w3_pool); cudaFree(d_w2_pool);
        cudaFree(d_s1_pool); cudaFree(d_s3_pool); cudaFree(d_s2_pool);
        cudaFree(d_o1_pool); cudaFree(d_o3_pool); cudaFree(d_o2_pool);
        cudaFree(d_w1p); cudaFree(d_w3p); cudaFree(d_w2p);
        cudaFree(d_s1p); cudaFree(d_s3p); cudaFree(d_s2p);
        cudaFree(d_o1p); cudaFree(d_o3p); cudaFree(d_o2p);
        cudaFree(d_x_fp8); cudaFree(d_x_sc);
        cudaFree(d_act_fp8_ref); cudaFree(d_act_sc_ref);
        cudaFree(d_act_fp8_new); cudaFree(d_act_sc_new);
        cudaFree(d_shared_out); cudaFree(d_pair_out);
        cudaFree(d_moe_ref); cudaFree(d_moe_new);
        cudaFree(d_tile_arr); cudaFree(d_lpt_state); cudaFree(d_sh_flag);
    }

    CHECK_CUDA(cudaEventDestroy(ev_fork));
    CHECK_CUDA(cudaEventDestroy(ev_join));
    CHECK_CUDA(cudaStreamDestroy(s_aux));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\n==========================================================================\n");
    std::printf("  PASS 17E TOTAL BIT DIFFS ACROSS ALL GPU TESTS: %d\n", total_bit_diffs);
    std::printf("==========================================================================\n");
    return (total_bit_diffs == 0) ? 0 : 1;
}

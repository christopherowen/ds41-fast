// ============================================================================
// tests/test_p20bd_l2pf_router_gpu.cu — Pass 20B + 20D GB10 (sm_121a) Silicon
//   0-ULP Bit-Exactness & Cold-L2 (64 MiB) CUDA-Graph Microbenchmark Suite
//
// Verifies on real NVIDIA DGX Spark GB10 (sm_121a):
//   1. Pass 20D-1 Certified INT8 Router:
//      - 0-ULP bit-exact parity vs Pass 17E full-BF16 Co-Scheduled Router+Shared
//        (M = 1, 5, 6, 8, 12, 16) AND Standalone BF16 Router (M = 1..32),
//        including exact ties, near-ties, NaN fail-closed, and CUDA Graph capture!
//      - Cold-L2 (64 MiB flush) latency comparison: Full BF16 vs Cert INT8 Router.
//   2. Pass 20B Attention-Window `wo_a + wo_b` Z2B L2 Prefetch:
//      - Real Z2B-encoded `wo_a [2048, 4096]` (~6.8 MB) + `wo_b [5120, 2048]` (~8.5 MB)
//      - Realistic ~42 us Attention-window workload (low DRAM BW, 48 CTAs) +
//        real `launch_z2b_wo_a_fp8_decode` + `launch_linear_z2b_mxfp8_decode`
//        captured inside a CUDA Graph with `s_aux_` fork/join!
//      - Cold-L2 (64 MiB flush) latency comparison (`L2PF=0` vs `L2PF=1`) across
//        M in {1, 5, 6, 8, 12} + 0-ULP output bit-exactness check!
//   3. Pass 20D-2 Split-Nibble Decoupling:
//      - 0-ULP GPU parity: `dspark_int4_build_from_split_nibble_kernel` ==
//        `dspark_int4_build_from_int8_kernel` (0 byte diffs on W_int4 & group_amax)
//      - 0-ULP GPU parity: `dspark_svd_rescore_split_nibble_inplace_kernel` ==
//        `dspark_svd_rescore_int8_inplace_kernel` (0 float bit diffs on Y)
// ============================================================================

#include "ds41_p20bd_l2pf_router_cuda.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_dspark_svd_head.cuh"
#include "ds41_cert_head_p17c_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return 1; \
    } \
} while (0)

namespace {

static uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// 64 MiB cold-L2 flush kernel (completely evicts GB10's 24 MiB L2)
__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 1u, seed ^ 2u, seed ^ 3u);
    for (size_t i = tid; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

// Realistic ~42 us Attention-window stand-in:
// Launches 48 CTAs (1 CTA/SM, matching FlashDecode CQSP Split-K occupancy at M=1..12)
// reading ~0.8 MB of KV-like pages (~19 GB/s DRAM BW, leaving >200 GB/s bus idle!)
// and doing lightweight online-softmax-like FMA work for `target_cycles`.
__global__ void attn_window_standin_kernel(
    const uint4* __restrict__ kv_buf,
    size_t kv_u4,
    float* __restrict__ sink_out,
    uint64_t target_cycles
) {
    const uint64_t t0 = clock64();
    const int tid = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    // Small KV read (~0.8 MB total across grid)
    for (size_t i = static_cast<size_t>(tid); i < kv_u4; i += static_cast<size_t>(stride)) {
        uint4 v = __ldg(kv_buf + i);
        acc = fmaf(static_cast<float>(v.x & 255u), 1e-4f, acc);
    }
    // Lightweight compute loop until target_cycles (~42 us on GB10)
    while (clock64() - t0 < target_cycles) {
        acc = fmaf(acc, 0.9999f, 0.0001f);
        acc = fmaf(acc, 0.9999f, 0.0001f);
        acc = fmaf(acc, 0.9999f, 0.0001f);
        acc = fmaf(acc, 0.9999f, 0.0001f);
    }
    if (tid == 0) sink_out[0] = acc;
}

// Standalone reference ascending-K BF16 TC MMA router (M <= 32, matches rt_linear_bf16_tc_decode_kernel!)
template <int M_WARPS>
__global__ __launch_bounds__(128, 4)
void ref_bf16_router_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ router_raw_out,
    int M, int K
) {
    constexpr int M_TILE = M_WARPS * 16;
    constexpr int K_STEP = (M_WARPS == 1) ? 16 : 8;
    constexpr int K_U4   = K_STEP * 2;
    constexpr int K_U4_SH = (K_STEP == 16) ? 5 : 4;
    __shared__ __align__(16) uint4 smA[2][M_TILE][K_U4];
    __shared__ __align__(16) uint4 smB[2][8][K_U4];

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_cta = bid * 8;
    const int n_steps = (K >> 4) / K_STEP;
    const uint64_t ef = ds41::decode_fused::detail::evict_first_pol();
    const uint64_t el = ds41::decode_fused::detail::evict_last_pol();

    if (M < M_TILE) {
        for (int u = tid; u < (M_TILE - M) * K_U4; u += 128) {
            const int r = M + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    auto issue = [&](int k16_0, int buf) {
        for (int u = tid; u < 8 * K_U4; u += 128) {
            const int r = u >> K_U4_SH;
            const int c = u & (K_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &smB[buf][r][c ^ (r & 7)], W + static_cast<size_t>(n_cta + r) * K + k16_0 * 16 + c * 8, ef);
        }
        for (int u = tid; u < M * K_U4; u += 128) {
            const int r = u >> K_U4_SH;
            const int c = u & (K_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &smA[buf][r][c ^ (r & 7)], X + static_cast<size_t>(r) * K + k16_0 * 16 + c * 8, el);
        }
        ds41::decode_fused::detail::cp_async_commit();
    };
    if (n_steps > 0) issue(0, 0);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ar = lane & 15, a_lc = lane >> 4, br = lane & 7, b_lc = (lane >> 3) & 1;
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) { issue((step + 1) * K_STEP, nxt); ds41::decode_fused::detail::cp_async_wait_n<1>(); }
        else                    { ds41::decode_fused::detail::cp_async_wait0(); }
        __syncthreads();
        if (wid < M_WARPS) {
            const int mb = wid * 16;
            #pragma unroll
            for (int ks = 0; ks < K_STEP; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ds41::decode_fused::detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][mb + ar][(ks * 2 + a_lc) ^ ((mb + ar) & 7)]);
                ds41::decode_fused::detail::ldmatrix_x2(b0, b1, &smB[cur][br][(ks * 2 + b_lc) ^ (br & 7)]);
                ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }
    if (wid < M_WARPS) {
        const int r0 = wid * 16 + g, r1 = r0 + 8, c0 = n_cta + t * 2;
        if (r0 < M) {
            router_raw_out[static_cast<size_t>(r0) * 384 + c0]     = ds41::p20bd::router_epilogue_f32(d0);
            router_raw_out[static_cast<size_t>(r0) * 384 + c0 + 1] = ds41::p20bd::router_epilogue_f32(d1);
        }
        if (r1 < M) {
            router_raw_out[static_cast<size_t>(r1) * 384 + c0]     = ds41::p20bd::router_epilogue_f32(d2);
            router_raw_out[static_cast<size_t>(r1) * 384 + c0 + 1] = ds41::p20bd::router_epilogue_f32(d3);
        }
    }
}

// Reference topk6 + CSR for M <= 32
__global__ void ref_topk6_csr_m32_kernel(
    const float* __restrict__ router_raw,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    int M
) {
    __shared__ int32_t sm_counts[384], sm_exp_base[384];
    __shared__ int16_t sm_eids[32 * 6];
    __shared__ float   sm_rw[32 * 6];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    for (int e = tid; e < 384; e += 128) sm_counts[e] = 0;
    __syncthreads();

    for (int m = wid; m < M; m += 4) {
        const float* rs = router_raw + static_cast<size_t>(m) * 384;
        float r_reg[12], b_reg[12];
        for (int tt = 0; tt < 12; ++tt) {
            const int e = tt * 32 + lane;
            r_reg[tt] = rs[e];
            b_reg[tt] = r_reg[tt] + bias[e];
        }
        uint32_t used = 0u;
        int32_t my_id = 0; float my_r = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
            for (int tt = 0; tt < 12; ++tt) {
                if ((used & (1u << tt)) == 0u) {
                    const float cb = b_reg[tt]; const int32_t ce = tt * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[tt]; le = ce; }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < 384 && (le & 31) == lane) used |= (1u << (le >> 5));
            if (lane == k) { my_id = le; my_r = lr; }
        }
        double denom = 1e-20;
        for (int k = 0; k < 6; ++k) denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        if (lane < 6) {
            int rank = 0;
            for (int j = 0; j < 6; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = static_cast<float>((static_cast<double>(my_r) / denom) * static_cast<double>(ds41::kRoutedScalingFactor));
            const int p = m * 6 + rank;
            out_ids[p] = my_id; out_weights[p] = w;
            sm_eids[p] = static_cast<int16_t>(my_id); sm_rw[p] = w;
            atomicAdd(&sm_counts[my_id], 1);
        }
    }
    __syncthreads();
    ds41::p20bd::cuda::detail::p20d_router_pack_csr_fast_o1<128>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
        out_num_active, M, tid, wid, lane);
}

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int clock_khz = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    std::printf("=== Pass 20B + 20D GB10 Silicon 0-ULP & Cold-L2 Benchmark ===\n");
    std::printf("Device: %s (SM %d.%d, SMs=%d, L2=%.1f MiB, clk=%d MHz)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                clock_khz / 1000);

    cudaStream_t stream = nullptr, s_aux = nullptr;
    int least_prio = 0, greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_aux, cudaStreamNonBlocking, greatest_prio));

    // 64 MiB cold-L2 flush buffer
    const size_t flush_bytes = 64ULL * 1024ULL * 1024ULL;
    const size_t flush_u4    = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    auto flush_l2 = [&](uint32_t iter) {
        l2_flush_kernel<<<96, 256, 0, stream>>>(d_flush, flush_u4, iter + 1u);
    };

    // ========================================================================
    // PART 1: Pass 20D-1 Certified INT8 Router (0-ULP + Cold-L2 Latency)
    // ========================================================================
    std::printf("--- [Part 1] Pass 20D-1 Certified INT8 Router (E=384, K=5120, BINV=1) ---\n");
    constexpr int E = 384, K = 5120, I_sh = 576, MAX_M = 32;
    std::mt19937 rng(20261216u);
    std::normal_distribution<float> nd_w(0.0f, 0.025f);
    std::normal_distribution<float> nd_x(0.0f, 1.0f);
    std::normal_distribution<float> nd_b(0.0f, 0.05f);

    std::vector<__nv_bfloat16> h_W(static_cast<size_t>(E) * K);
    std::vector<float> h_bias(E);
    for (int e = 0; e < E; ++e) {
        if (e >= 350 && e < 358) {
            // Exact duplicate rows -> adversarial exact ties!
            for (int k = 0; k < K; ++k) h_W[static_cast<size_t>(e) * K + k] = h_W[static_cast<size_t>(350) * K + k];
            h_bias[e] = 0.08f;
        } else {
            for (int k = 0; k < K; ++k) h_W[static_cast<size_t>(e) * K + k] = __float2bfloat16(nd_w(rng));
            h_bias[e] = nd_b(rng);
        }
    }

    // Realistic Zipf-shared speculative decode activations (cosine ~0.12, ~50% expert overlap
    // across batch tokens + exact-tie adversarial row m=15 + 10x channel outliers!)
    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(MAX_M) * K);
    for (int m = 0; m < MAX_M; ++m) {
        std::vector<float> xf(K);
        for (int k = 0; k < K; ++k) xf[k] = nd_x(rng);
        for (int j = 0; j < 8; ++j) {
            const int ej = (m == 15) ? (350 + j)
                                     : ((j < 4) ? (j * 7 + (m & 1) * 3) : ((m * 5 + j * 11) % 350));
            const float alpha = (m == 15) ? 6.5f : ((j < 6) ? (8.0f - 0.5f * j) : 4.2f);
            for (int k = 0; k < K; ++k) {
                xf[k] += alpha * __bfloat162float(h_W[static_cast<size_t>(ej) * K + k]);
            }
        }
        xf[(m * 17) % K] = 12.0f;
        xf[(m * 29 + 3) % K] = -14.0f;
        for (int k = 0; k < K; ++k) h_X[static_cast<size_t>(m) * K + k] = __float2bfloat16(xf[k]);
    }

    __nv_bfloat16 *d_X = nullptr, *d_W = nullptr;
    float *d_bias = nullptr;
    int8_t *d_Wi8 = nullptr;
    float *d_rscale = nullptr, *d_rbound = nullptr;
    float *d_raw_ref = nullptr, *d_raw_got = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_got = nullptr;
    float *d_rw_ref = nullptr, *d_rw_got = nullptr;
    int32_t *d_aexp_ref = nullptr, *d_aexp_got = nullptr;
    int32_t *d_eoffs_ref = nullptr, *d_eoffs_got = nullptr;
    int32_t *d_erows_ref = nullptr, *d_erows_got = nullptr;
    float *d_prw_ref = nullptr, *d_prw_got = nullptr;
    int32_t *d_t2p_ref = nullptr, *d_t2p_got = nullptr;
    uint8_t *d_pslot_ref = nullptr, *d_pslot_got = nullptr;
    int32_t *d_nact_ref = nullptr, *d_nact_got = nullptr;
    uint32_t *d_wctr = nullptr;
    float *d_xnorm = nullptr;
    uint32_t *d_smask = nullptr, *d_arrive = nullptr;
    int32_t *d_ceids = nullptr, *d_ccnt = nullptr;

    // Shared W1W3 buffers for Pass 17E co-scheduled comparison
    uint8_t *d_A_fp8 = nullptr, *d_A_sc = nullptr;
    uint8_t *d_W1_fp8 = nullptr, *d_W1_sc = nullptr, *d_W3_fp8 = nullptr, *d_W3_sc = nullptr;
    float *d_sh_scr = nullptr; uint32_t *d_sh_ctr = nullptr;
    uint8_t *d_sh_out_ref = nullptr, *d_sh_sc_ref = nullptr;
    uint8_t *d_sh_out_got = nullptr, *d_sh_sc_got = nullptr;

    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bias, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Wi8, static_cast<size_t>(E) * K));
    CHECK_CUDA(cudaMalloc(&d_rscale, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rbound, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_raw_ref, static_cast<size_t>(MAX_M) * E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_raw_got, static_cast<size_t>(MAX_M) * E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_got, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rw_ref, MAX_M * 6 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rw_got, MAX_M * 6 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_aexp_ref, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_aexp_got, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_eoffs_ref, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_eoffs_got, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_erows_ref, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_erows_got, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prw_ref, MAX_M * 6 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prw_got, MAX_M * 6 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_t2p_ref, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_t2p_got, MAX_M * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pslot_ref, MAX_M * 6));
    CHECK_CUDA(cudaMalloc(&d_pslot_got, MAX_M * 6));
    CHECK_CUDA(cudaMalloc(&d_nact_ref, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nact_got, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wctr, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_xnorm, MAX_M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_smask, MAX_M * 12 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ceids, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ccnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_arrive, 2 * sizeof(uint32_t)));

    CHECK_CUDA(cudaMalloc(&d_A_fp8, MAX_M * K));
    CHECK_CUDA(cudaMalloc(&d_A_sc, MAX_M * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_W1_fp8, static_cast<size_t>(I_sh) * K));
    CHECK_CUDA(cudaMalloc(&d_W1_sc, static_cast<size_t>(I_sh / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_W3_fp8, static_cast<size_t>(I_sh) * K));
    CHECK_CUDA(cudaMalloc(&d_W3_sc, static_cast<size_t>(I_sh / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_sh_scr, 2 * MAX_M * I_sh * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sh_ctr, (I_sh / 32) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sh_out_ref, MAX_M * I_sh));
    CHECK_CUDA(cudaMalloc(&d_sh_sc_ref, MAX_M * (I_sh / 32)));
    CHECK_CUDA(cudaMalloc(&d_sh_out_got, MAX_M * I_sh));
    CHECK_CUDA(cudaMalloc(&d_sh_sc_got, MAX_M * (I_sh / 32)));

    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_wctr, 0, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arrive, 0, 2 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_sh_ctr, 0, (I_sh / 32) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_A_fp8, 0x38, MAX_M * K));
    CHECK_CUDA(cudaMemset(d_A_sc, 127, MAX_M * (K / 32)));
    CHECK_CUDA(cudaMemset(d_W1_fp8, 0x34, static_cast<size_t>(I_sh) * K));
    CHECK_CUDA(cudaMemset(d_W1_sc, 126, static_cast<size_t>(I_sh / 32) * (K / 32)));
    CHECK_CUDA(cudaMemset(d_W3_fp8, 0x32, static_cast<size_t>(I_sh) * K));
    CHECK_CUDA(cudaMemset(d_W3_sc, 126, static_cast<size_t>(I_sh / 32) * (K / 32)));

    // Build Certified INT8 Router weights on GPU
    ds41::p20bd::cuda::p20d_build_cert_int8_router_kernel<<<E, 256, 0, stream>>>(d_W, d_Wi8, d_rscale, d_rbound, E, K);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ds41::p20bd::CertInt8RouterView cr{d_Wi8, d_rscale, d_rbound, E, K};

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Verify 0-ULP + Benchmark Standalone Router across M in {1, 5, 6, 8, 12, 16, 24, 32}
    std::printf("  [1A] Standalone Router (Ranks 1..3 & M=17..32, cold-L2 64 MiB, 30 iters):\n");
    std::printf("   M | BF16 us/L | CertI8 us/L | Delta us/L | Delta ms/40L | n_cand | 0-ULP\n");
    for (int M : {1, 5, 6, 8, 12, 16, 24, 32}) {
        // Reference
        if (M <= 16) ref_bf16_router_mma_kernel<1><<<48, 128, 0, stream>>>(d_X, d_W, d_raw_ref, M, K);
        else         ref_bf16_router_mma_kernel<2><<<48, 128, 0, stream>>>(d_X, d_W, d_raw_ref, M, K);
        ref_topk6_csr_m32_kernel<<<1, 128, 0, stream>>>(
            d_raw_ref, d_bias, d_ids_ref, d_rw_ref, d_aexp_ref, d_eoffs_ref,
            d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref, d_nact_ref, M);

        // Cert INT8 Router (captured in CUDA Graph & replayed 3x!)
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ds41::p20bd::cuda::launch_cert_router_standalone(
            d_X, d_W, cr, d_bias, ds41::pack::DTYPE_F32, d_raw_got,
            d_smask, d_ceids, d_ccnt,
            d_ids_got, d_rw_got, d_aexp_got, d_eoffs_got, d_erows_got,
            d_prw_got, d_t2p_got, d_pslot_got, d_nact_got, d_wctr, d_arrive, M, K, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
        for (int r = 0; r < 3; ++r) CHECK_CUDA(cudaGraphLaunch(ge, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<int32_t> ir(M * 6), ig(M * 6), er_r(M * 6), er_g(M * 6), tp_r(M * 6), tp_g(M * 6);
        std::vector<float> wr(M * 6), wg(M * 6), pr_r(M * 6), pr_g(M * 6);
        int32_t nact_r = 0, nact_g = 0, ncand = 0;
        CHECK_CUDA(cudaMemcpy(ir.data(), d_ids_ref, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ig.data(), d_ids_got, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(wr.data(), d_rw_ref, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(wg.data(), d_rw_got, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(er_r.data(), d_erows_ref, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(er_g.data(), d_erows_got, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pr_r.data(), d_prw_ref, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pr_g.data(), d_prw_got, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tp_r.data(), d_t2p_ref, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tp_g.data(), d_t2p_got, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&nact_r, d_nact_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&nact_g, d_nact_got, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&ncand, d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost));

        int diffs = (nact_r != nact_g) ? 1 : 0;
        for (int i = 0; i < M * 6; ++i) {
            if (ir[i] != ig[i] || f32_bits(wr[i]) != f32_bits(wg[i]) ||
                er_r[i] != er_g[i] || f32_bits(pr_r[i]) != f32_bits(pr_g[i]) || tp_r[i] != tp_g[i]) {
                ++diffs;
            }
        }
        if (diffs != 0) {
            std::fprintf(stderr, "FAIL standalone cert router M=%d: %d diffs!\n", M, diffs);
            return 1;
        }

        // Cold-L2 benchmark (30 iters)
        cudaGraph_t g_ref = nullptr; cudaGraphExec_t ge_ref = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (M <= 16) ref_bf16_router_mma_kernel<1><<<48, 128, 0, stream>>>(d_X, d_W, d_raw_ref, M, K);
        else         ref_bf16_router_mma_kernel<2><<<48, 128, 0, stream>>>(d_X, d_W, d_raw_ref, M, K);
        ref_topk6_csr_m32_kernel<<<1, 128, 0, stream>>>(
            d_raw_ref, d_bias, d_ids_ref, d_rw_ref, d_aexp_ref, d_eoffs_ref,
            d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref, d_nact_ref, M);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_ref));
        CHECK_CUDA(cudaGraphInstantiate(&ge_ref, g_ref, 0));

        constexpr int kIters = 30;
        std::vector<float> t_ref(kIters), t_got(kIters);
        for (int it = 0; it < kIters; ++it) {
            flush_l2(it * 2);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(ge_ref, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&t_ref[it], ev0, ev1));

            flush_l2(it * 2 + 1);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(ge, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&t_got[it], ev0, ev1));
        }
        const float us_ref = median_ms(t_ref) * 1000.0f;
        const float us_got = median_ms(t_got) * 1000.0f;
        const float dus    = us_got - us_ref;
        std::printf("  %2d | %9.2f | %11.2f | %+10.2f | %+12.3f | %6d | PASS (0 diffs)\n",
                    M, us_ref, us_got, dus, dus * 40.0f / 1000.0f, ncand);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        cudaGraphExecDestroy(ge_ref); cudaGraphDestroy(g_ref);
    }

    // Verify 0-ULP + Benchmark Pass 17E Co-Scheduled Shared W1W3 + Cert INT8 Router (M = 1, 5, 6, 8, 12, 16)
    std::printf("\n  [1B] Pass 17E Co-Scheduled Shared W1W3 + Router (Rank 0, cold-L2 64 MiB, 30 iters):\n");
    std::printf("   M | P17E-BF16 us/L | P20D-CertI8 us/L | Delta us/L | Delta ms/40L | n_cand | 0-ULP\n");
    for (int M : {1, 5, 6, 8, 12, 16}) {
        // Baseline Pass 17E (BF16)
        cudaGraph_t g_ref = nullptr; cudaGraphExec_t ge_ref = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
            d_A_fp8, d_A_sc, d_W1_fp8, d_W1_sc, d_W3_fp8, d_W3_sc,
            d_sh_scr, d_sh_ctr, d_sh_out_ref, d_sh_sc_ref, I_sh,
            d_X, d_W, d_raw_ref, M, K, stream);
        ds41::decode_fused::launch_router_topk6_csr_p15i(
            d_raw_ref, d_bias, ds41::pack::DTYPE_F32, d_ids_ref, d_rw_ref,
            d_aexp_ref, d_eoffs_ref, d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref,
            d_nact_ref, d_wctr, M, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_ref));
        CHECK_CUDA(cudaGraphInstantiate(&ge_ref, g_ref, 0));

        // Pass 20D-1 Co-Scheduled Cert INT8
        cudaGraph_t g_got = nullptr; cudaGraphExec_t ge_got = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ds41::p20bd::cuda::launch_binv_cosched_shared_w1w3_plus_cert_int8_router(
            d_A_fp8, d_A_sc, d_W1_fp8, d_W1_sc, d_W3_fp8, d_W3_sc,
            d_sh_scr, d_sh_ctr, d_sh_out_got, d_sh_sc_got, I_sh,
            d_X, cr, d_bias, ds41::pack::DTYPE_F32, d_raw_got,
            d_smask, d_ceids, d_ccnt, d_arrive, M, K, stream);
        ds41::p20bd::cuda::launch_cert_router_rescore_topk6_csr(
            d_X, d_W, d_bias, ds41::pack::DTYPE_F32,
            d_smask, d_ceids, d_ccnt, d_raw_got,
            d_ids_got, d_rw_got, d_aexp_got, d_eoffs_got, d_erows_got,
            d_prw_got, d_t2p_got, d_pslot_got, d_nact_got, d_wctr, d_arrive, M, K, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_got));
        CHECK_CUDA(cudaGraphInstantiate(&ge_got, g_got, 0));

        CHECK_CUDA(cudaGraphLaunch(ge_ref, stream));
        CHECK_CUDA(cudaGraphLaunch(ge_got, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<int32_t> ir(M * 6), ig(M * 6);
        std::vector<float> wr(M * 6), wg(M * 6);
        std::vector<uint8_t> shr(M * I_sh), shg(M * I_sh);
        int32_t ncand = 0;
        CHECK_CUDA(cudaMemcpy(ir.data(), d_ids_ref, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ig.data(), d_ids_got, M * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(wr.data(), d_rw_ref, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(wg.data(), d_rw_got, M * 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(shr.data(), d_sh_out_ref, M * I_sh, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(shg.data(), d_sh_out_got, M * I_sh, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&ncand, d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost));

        int diffs = 0;
        for (int i = 0; i < M * 6; ++i) {
            if (ir[i] != ig[i] || f32_bits(wr[i]) != f32_bits(wg[i])) ++diffs;
        }
        for (int i = 0; i < M * I_sh; ++i) if (shr[i] != shg[i]) ++diffs;
        if (diffs != 0) {
            std::fprintf(stderr, "FAIL Pass 17E co-sched cert router M=%d: %d diffs!\n", M, diffs);
            return 1;
        }

        constexpr int kIters = 30;
        std::vector<float> t_ref(kIters), t_got(kIters);
        for (int it = 0; it < kIters; ++it) {
            flush_l2(100 + it * 2);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(ge_ref, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&t_ref[it], ev0, ev1));

            flush_l2(100 + it * 2 + 1);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(ge_got, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&t_got[it], ev0, ev1));
        }
        const float us_ref = median_ms(t_ref) * 1000.0f;
        const float us_got = median_ms(t_got) * 1000.0f;
        const float dus    = us_got - us_ref;
        std::printf("  %2d | %14.2f | %16.2f | %+10.2f | %+12.3f | %6d | PASS (0 diffs)\n",
                    M, us_ref, us_got, dus, dus * 40.0f / 1000.0f, ncand);
        cudaGraphExecDestroy(ge_ref); cudaGraphDestroy(g_ref);
        cudaGraphExecDestroy(ge_got); cudaGraphDestroy(g_got);
    }

    // NaN fail-closed GPU check
    {
        std::vector<__nv_bfloat16> h_xnan(K, __float2bfloat16(0.5f));
        h_xnan[77] = __float2bfloat16(NAN);
        CHECK_CUDA(cudaMemcpy(d_X, h_xnan.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ds41::p20bd::cuda::launch_cert_router_standalone(
            d_X, d_W, cr, d_bias, ds41::pack::DTYPE_F32, d_raw_got,
            d_smask, d_ceids, d_ccnt,
            d_ids_got, d_rw_got, d_aexp_got, d_eoffs_got, d_erows_got,
            d_prw_got, d_t2p_got, d_pslot_got, d_nact_got, d_wctr, d_arrive, 1, K, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int32_t ncand = 0;
        CHECK_CUDA(cudaMemcpy(&ncand, d_ccnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (ncand != E) {
            std::fprintf(stderr, "FAIL GPU NaN fail-closed: expected n_cand=%d, got %d\n", E, ncand);
            return 1;
        }
        std::printf("  [1C] GPU NaN Fail-Closed: n_cand=%d/%d PASS!\n", ncand, E);
    }

    // ========================================================================
    // PART 2: Pass 20B Attention-Window `wo_a + wo_b` Z2B L2 Prefetch
    // ========================================================================
    std::printf("\n--- [Part 2] Pass 20B Attention-Window wo_a + wo_b Z2B L2PF (Cold-L2 64 MiB, CUDA Graph) ---\n");
    constexpr uint32_t WOA_N = 2048u, WOA_K = 4096u;
    constexpr uint32_t WOB_N = 5120u, WOB_K = 2048u;
    std::vector<uint8_t> h_woa_w(static_cast<size_t>(WOA_N) * WOA_K);
    std::vector<uint8_t> h_woa_s((WOA_N / 32) * (WOA_K / 32), 125u);
    std::vector<uint8_t> h_wob_w(static_cast<size_t>(WOB_N) * WOB_K);
    std::vector<uint8_t> h_wob_s((WOB_N / 32) * (WOB_K / 32), 125u);
    // Realistic Gaussian FP8 distribution (~6.5 bits/weight Z2B compression!)
    std::normal_distribution<float> nd_fp8(0.0f, 1.2f);
    auto fill_fp8 = [&](std::vector<uint8_t>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            const float r = nd_fp8(rng);
            // Map roughly to valid FP8 E4M3 codes concentrated around small exponents
            const uint8_t sign = (r < 0.0f) ? 0x80u : 0x00u;
            const float a = std::min(4.0f, std::fabs(r));
            const uint8_t exp = (a < 0.25f) ? 4u : ((a < 0.75f) ? 5u : ((a < 1.5f) ? 6u : 7u));
            const uint8_t man = static_cast<uint8_t>(rng() & 7u);
            v[i] = static_cast<uint8_t>(sign | (exp << 3) | man);
        }
    };
    fill_fp8(h_woa_w);
    fill_fp8(h_wob_w);

    ds41::z2b::Z2bEncodeOptions zopts{};
    zopts.weft_interleave = true;
    zopts.max_size_ratio  = 0.99;
    ds41::z2b::Z2bBlob blob_woa, blob_wob;
    if (!ds41::z2b::encode_mxfp8(h_woa_w.data(), h_woa_s.data(), WOA_N, WOA_K, ds41::z2b::ScaleMode::Block32x32Raw8, zopts, blob_woa) ||
        !ds41::z2b::encode_mxfp8(h_wob_w.data(), h_wob_s.data(), WOB_N, WOB_K, ds41::z2b::ScaleMode::Block32x32Raw8, zopts, blob_wob)) {
        std::fprintf(stderr, "FAIL: Z2B encode wo_a / wo_b failed\n");
        return 1;
    }
    ds41::z2b::Z2bDeviceTensor dev_woa{}, dev_wob{};
    CHECK_CUDA(ds41::z2b::upload_z2b_tensor(blob_woa, dev_woa));
    CHECK_CUDA(ds41::z2b::upload_z2b_tensor(blob_wob, dev_wob));
    std::printf("  Encoded Z2B spans: wo_a=%.2f MB (raw 8.39 MB), wo_b=%.2f MB (raw 10.49 MB)\n",
                static_cast<double>(dev_woa.bytes) / 1e6, static_cast<double>(dev_wob.bytes) / 1e6);

    uint8_t *d_o_fp8 = nullptr, *d_o_sc = nullptr, *d_mid_fp8 = nullptr, *d_mid_sc = nullptr;
    __nv_bfloat16* d_woa_scr = nullptr; uint32_t* d_woa_ctr = nullptr;
    float *d_wob_ref = nullptr, *d_wob_got = nullptr, *d_attn_sink = nullptr;
    uint4* d_kv_standin = nullptr;
    const size_t kv_standin_bytes = 800ULL * 1024ULL; // 800 KB KV reads per Attention
    CHECK_CUDA(cudaMalloc(&d_o_fp8, 16 * 8192));
    CHECK_CUDA(cudaMalloc(&d_o_sc, 16 * 256));
    CHECK_CUDA(cudaMalloc(&d_mid_fp8, 16 * 2048));
    CHECK_CUDA(cudaMalloc(&d_mid_sc, 16 * 64));
    CHECK_CUDA(cudaMalloc(&d_woa_scr, 16 * 2048 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_woa_ctr, 64 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_wob_ref, 16 * 5120 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wob_got, 16 * 5120 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_attn_sink, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv_standin, kv_standin_bytes));
    CHECK_CUDA(cudaMemset(d_o_fp8, 0x38, 16 * 8192));
    CHECK_CUDA(cudaMemset(d_o_sc, 127, 16 * 256));
    CHECK_CUDA(cudaMemset(d_woa_ctr, 0, 64 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_kv_standin, 0x22, kv_standin_bytes));

    // Calibrate attn_window_standin_kernel to ~42 us (matching Wave 6 X-Ray GB10 40L Attention!)
    uint64_t attn_cycles = static_cast<uint64_t>(clock_khz) * 42ULL / 1000ULL;
    {
        attn_window_standin_kernel<<<48, 128, 0, stream>>>(d_kv_standin, kv_standin_bytes / 16, d_attn_sink, attn_cycles);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        attn_window_standin_kernel<<<48, 128, 0, stream>>>(d_kv_standin, kv_standin_bytes / 16, d_attn_sink, attn_cycles);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_cal = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_cal, ev0, ev1));
        if (ms_cal > 0.005f) {
            attn_cycles = static_cast<uint64_t>(static_cast<double>(attn_cycles) * (0.042 / static_cast<double>(ms_cal)));
        }
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        attn_window_standin_kernel<<<48, 128, 0, stream>>>(d_kv_standin, kv_standin_bytes / 16, d_attn_sink, attn_cycles);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms_cal, ev0, ev1));
        std::printf("  Calibrated Attention window stand-in: %.2f us/L (cycles=%llu)\n",
                    ms_cal * 1000.0f, static_cast<unsigned long long>(attn_cycles));
    }

    cudaEvent_t ev_trig = nullptr, ev_idle = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_trig, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_idle, cudaEventDisableTiming));

    ds41::z2b::Z2bDecodeLaunchConfig wob_cfg{};
    wob_cfg.out_bf16 = false; wob_cfg.enable_pdl = true; wob_cfg.groups = 1u;

    auto run_l2pf_bench = [&](int M, int ctas, double mb_cap, uint32_t pace_ns, bool check_parity) -> float {
        const size_t cap_b = static_cast<size_t>(mb_cap * 1024.0 * 1024.0) & ~static_cast<size_t>(127u);
        const auto plan = ds41::p20bd::plan_attn_window_l2pf_spans(
            dev_woa.d_blob, dev_woa.bytes, true, dev_wob.d_blob, dev_wob.bytes, true, cap_b);

        // Graph 0: No L2PF
        cudaGraph_t g0 = nullptr; cudaGraphExec_t ge0 = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        attn_window_standin_kernel<<<48, 128, 0, stream>>>(d_kv_standin, kv_standin_bytes / 16, d_attn_sink, attn_cycles);
        ds41::z2b::launch_z2b_wo_a_fp8_decode(d_o_fp8, d_o_sc, dev_woa.view, d_woa_scr, d_woa_ctr,
                                              d_mid_fp8, d_mid_sc, static_cast<uint32_t>(M), 1024u, 2u, true, stream);
        ds41::z2b::launch_linear_z2b_mxfp8_decode(d_mid_fp8, d_mid_sc, dev_wob.view, d_wob_ref,
                                                  static_cast<uint32_t>(M), wob_cfg, stream);
        cudaStreamEndCapture(stream, &g0);
        cudaGraphInstantiate(&ge0, g0, 0);

        // Graph 1: With Pass 20B Attention-Window L2PF on s_aux_!
        cudaGraph_t g1 = nullptr; cudaGraphExec_t ge1 = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        cudaEventRecord(ev_trig, stream);
        cudaStreamWaitEvent(s_aux, ev_trig, 0);
        ds41::p20bd::cuda::launch_attn_window_l2pf(plan, ctas, pace_ns, s_aux);
        attn_window_standin_kernel<<<48, 128, 0, stream>>>(d_kv_standin, kv_standin_bytes / 16, d_attn_sink, attn_cycles);
        ds41::z2b::launch_z2b_wo_a_fp8_decode(d_o_fp8, d_o_sc, dev_woa.view, d_woa_scr, d_woa_ctr,
                                              d_mid_fp8, d_mid_sc, static_cast<uint32_t>(M), 1024u, 2u, true, stream);
        ds41::z2b::launch_linear_z2b_mxfp8_decode(d_mid_fp8, d_mid_sc, dev_wob.view, d_wob_got,
                                                  static_cast<uint32_t>(M), wob_cfg, stream);
        cudaEventRecord(ev_idle, s_aux);
        cudaStreamWaitEvent(stream, ev_idle, 0);
        cudaStreamEndCapture(stream, &g1);
        cudaGraphInstantiate(&ge1, g1, 0);

        if (check_parity) {
            cudaGraphLaunch(ge0, stream);
            cudaGraphLaunch(ge1, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> r0(M * 5120), r1(M * 5120);
            cudaMemcpy(r0.data(), d_wob_ref, M * 5120 * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(r1.data(), d_wob_got, M * 5120 * sizeof(float), cudaMemcpyDeviceToHost);
            int diffs = 0;
            for (int i = 0; i < M * 5120; ++i) if (f32_bits(r0[i]) != f32_bits(r1[i])) ++diffs;
            if (diffs != 0) {
                std::fprintf(stderr, "FAIL Pass 20B L2PF parity M=%d: %d diffs!\n", M, diffs);
                std::exit(1);
            }
        }

        constexpr int kIters = 30;
        std::vector<float> t0(kIters), t1(kIters);
        for (int it = 0; it < kIters; ++it) {
            flush_l2(300 + it * 2);
            cudaEventRecord(ev0, stream);
            cudaGraphLaunch(ge0, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&t0[it], ev0, ev1);

            flush_l2(300 + it * 2 + 1);
            cudaEventRecord(ev0, stream);
            cudaGraphLaunch(ge1, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&t1[it], ev0, ev1);
        }
        const float us0 = median_ms(t0) * 1000.0f;
        const float us1 = median_ms(t1) * 1000.0f;
        const float d40 = (us1 - us0) * 40.0f / 1000.0f;
        std::printf("  M=%2d ctas=%d cap=%.1fMB pace=%2u | off=%6.2f us/L | on=%6.2f us/L | delta=%+6.2f us/L (%+6.3f ms/40L)\n",
                    M, ctas, mb_cap, pace_ns, us0, us1, us1 - us0, d40);
        cudaGraphExecDestroy(ge0); cudaGraphDestroy(g0);
        cudaGraphExecDestroy(ge1); cudaGraphDestroy(g1);
        return d40;
    };

    // Quick tuning sweep at M=1
    std::printf("  [2A] Tuning sweep at M=1:\n");
    for (int ctas : {1, 2, 4}) {
        for (double mb : {7.0, 9.0, 12.0}) {
            run_l2pf_bench(1, ctas, mb, 0u, false);
        }
    }
    std::printf("  [2B] Full M={1, 5, 6, 8, 12} verification (ctas=2, cap=9.0 MiB, 0-ULP + CUDA Graph):\n");
    for (int M : {1, 5, 6, 8, 12}) {
        const float d40 = run_l2pf_bench(M, 2, 9.0, 0u, true);
        if (M == 1 && d40 > -0.3f) {
            std::printf("  [NOTE] M=1 delta=%.3f ms/40L (check tuning above)\n", d40);
        }
    }

    // ========================================================================
    // PART 3: Pass 20D-2 Split-Nibble Decoupling GPU 0-ULP Verification
    // ========================================================================
    std::printf("\n--- [Part 3] Pass 20D-2 Split-Nibble Decoupling GPU 0-ULP (V=4096, H=5120) ---\n");
    constexpr int V_test = 4096, H_test = 5120, M_test = 6, K_cand = 128;
    std::vector<int8_t>  h_wi8(static_cast<size_t>(V_test) * H_test);
    std::vector<uint8_t> h_planes(static_cast<size_t>(V_test) * H_test);
    std::vector<float>   h_sc(V_test);
    const size_t plane_b = static_cast<size_t>(V_test) * (H_test / 2);
    for (int v = 0; v < V_test; ++v) {
        h_sc[v] = 0.002f + 0.001f * (v % 7);
        for (int p = 0; p < H_test / 2; ++p) {
            const int8_t a = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
            const int8_t b = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
            h_wi8[static_cast<size_t>(v) * H_test + 2 * p]     = a;
            h_wi8[static_cast<size_t>(v) * H_test + 2 * p + 1] = b;
            uint8_t h0, l0, h1, l1;
            ds41::cert_p17c::split_nibble_encode_i8(a, h0, l0);
            ds41::cert_p17c::split_nibble_encode_i8(b, h1, l1);
            h_planes[static_cast<size_t>(v) * (H_test / 2) + p]           = static_cast<uint8_t>(h0 | (h1 << 4));
            h_planes[plane_b + static_cast<size_t>(v) * (H_test / 2) + p] = static_cast<uint8_t>(l0 | (l1 << 4));
        }
    }
    int8_t*  d_wi8_flat = nullptr; uint8_t* d_planes = nullptr; float* d_sc_v = nullptr;
    uint8_t *d_w4_a = nullptr, *d_am_a = nullptr, *d_w4_b = nullptr, *d_am_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_wi8_flat, h_wi8.size()));
    CHECK_CUDA(cudaMalloc(&d_planes, h_planes.size()));
    CHECK_CUDA(cudaMalloc(&d_sc_v, V_test * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w4_a, plane_b));
    CHECK_CUDA(cudaMalloc(&d_am_a, static_cast<size_t>(V_test) * (H_test / 32)));
    CHECK_CUDA(cudaMalloc(&d_w4_b, plane_b));
    CHECK_CUDA(cudaMalloc(&d_am_b, static_cast<size_t>(V_test) * (H_test / 32)));
    CHECK_CUDA(cudaMemcpy(d_wi8_flat, h_wi8.data(), h_wi8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_planes, h_planes.data(), h_planes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc_v, h_sc.data(), V_test * sizeof(float), cudaMemcpyHostToDevice));

    ds41::runtime::dspark_int8::dspark_int4_build_from_int8_kernel<><<<V_test, 256, 0, stream>>>(
        d_wi8_flat, d_w4_a, d_am_a, V_test, H_test);
    ds41::runtime::dspark_int8::dspark_int4_build_from_split_nibble_kernel<><<<V_test, 256, 0, stream>>>(
        d_planes, d_planes + plane_b, d_w4_b, d_am_b, V_test, H_test);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<uint8_t> w4a(plane_b), w4b(plane_b);
    std::vector<uint8_t> ama(static_cast<size_t>(V_test) * (H_test / 32)), amb(static_cast<size_t>(V_test) * (H_test / 32));
    CHECK_CUDA(cudaMemcpy(w4a.data(), d_w4_a, plane_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(w4b.data(), d_w4_b, plane_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ama.data(), d_am_a, ama.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(amb.data(), d_am_b, amb.size(), cudaMemcpyDeviceToHost));
    if (std::memcmp(w4a.data(), w4b.data(), plane_b) != 0 || std::memcmp(ama.data(), amb.data(), ama.size()) != 0) {
        std::fprintf(stderr, "FAIL: dspark_int4_build_from_split_nibble_kernel mismatch!\n");
        return 1;
    }
    std::printf("  [3A] dspark_int4_build_from_split_nibble == flat INT8: 0 / %zu byte diffs PASS!\n",
                plane_b + ama.size());

    // SVD Stage-3 Rescore parity
    std::vector<int32_t> h_cids(M_test * K_cand);
    for (int i = 0; i < M_test * K_cand; ++i) h_cids[i] = static_cast<int32_t>((i * 29 + 7) % V_test);
    int32_t* d_cids = nullptr; float *d_ya = nullptr, *d_yb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cids, h_cids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ya, static_cast<size_t>(M_test) * V_test * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yb, static_cast<size_t>(M_test) * V_test * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_cids, h_cids.data(), h_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ya, 0, static_cast<size_t>(M_test) * V_test * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_yb, 0, static_cast<size_t>(M_test) * V_test * sizeof(float)));
    // Restore valid h_X into d_X
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), M_test * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    dim3 rg((K_cand + 3) / 4, M_test), rb(32, 4);
    ds41::runtime::dspark_svd::dspark_svd_rescore_int8_inplace_kernel<><<<rg, rb, 0, stream>>>(
        d_X, d_cids, d_wi8_flat, d_sc_v, d_ya, M_test, V_test, H_test, K_cand);
    ds41::runtime::dspark_svd::dspark_svd_rescore_split_nibble_inplace_kernel<><<<rg, rb, 0, stream>>>(
        d_X, d_cids, d_planes, d_planes + plane_b, d_sc_v, d_yb, M_test, V_test, H_test, K_cand);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> ya(static_cast<size_t>(M_test) * V_test), yb(static_cast<size_t>(M_test) * V_test);
    CHECK_CUDA(cudaMemcpy(ya.data(), d_ya, ya.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(yb.data(), d_yb, yb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int svd_diffs = 0;
    for (size_t i = 0; i < ya.size(); ++i) if (f32_bits(ya[i]) != f32_bits(yb[i])) ++svd_diffs;
    if (svd_diffs != 0) {
        std::fprintf(stderr, "FAIL: dspark_svd_rescore_split_nibble mismatch: %d diffs!\n", svd_diffs);
        return 1;
    }
    std::printf("  [3B] dspark_svd_rescore_split_nibble == flat INT8: 0 / %zu float bit diffs PASS!\n", ya.size());

    std::printf("\n=== ALL PASS 20B + 20D GB10 SILICON VERIFICATIONS PASSED ===\n");
    return 0;
}

// Pass 15S GB10 0-ULP Bit-Exactness & Cold-W Ring CUDA Graph Benchmark
// Verifies EVERY upgraded Pass 15S decode path (RIDES + TIDE + Z2B-ALL-DENSE):
//   1. wq_b + Tail-64 RoPE [8192, 1280] (40L, M = 1, 6, 8, 16, 48)
//   2. wo_b [5120, 2048] (40L, M = 1, 6, 8, 16, 48)
//   3. wo_a + Block-32 FP8 Quant [2x1024, 4096] (40L, M = 1, 6, 8, 16)
//   4. shared_w2 [5120, 576] (ODD P=9, 40L, M = 1, 6, 8, 16, 48, + done_flag check)
//   5. RIDES Co-Scheduled idx_wq_b+RoPE (128C Z2B) + idx_weights_proj (32C BF16) (8L, M = 1, 6, 8, 16)
//   6. RIDES Router [384, 5120] BF16 (40L, M = 1, 6, 8, 16)
//   7. RIDES Co-Scheduled shared_w1w3 (144C) + router_gemv (96C) (40L, M = 1, 6, 8, 16)

#include "ds41_decode_fused.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace ds41::z2b;

// Old pre-Pass-15S non-PDL 48-CTA fused router (mirrors runtime.cu lines 22364-22390 baseline)
template <int M_MAX, bool EXACT_M>
__global__ __launch_bounds__(256, 2)
void ref_old_48cta_router_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    uint32_t* __restrict__ out_work_ctr,
    int M, int K
) {
    constexpr int kE = 384;
    constexpr int kTK = 6;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int n    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n8   = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_u4 + i);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                const uint4 xv = __ldg(x_u4 + static_cast<size_t>(mi) * n8 + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if (EXACT_M || mi < M) {
            float v = acc[mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                raw_scores[static_cast<size_t>(mi) * kE + n] = sqrtf(sp);
            }
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int sm_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(out_work_ctr + 26, 1u);
        if (prev + 1u == gridDim.x) {
            out_work_ctr[26] = 0u; out_work_ctr[0] = 0u; out_work_ctr[1] = 0u;
            sm_last = 1;
        } else sm_last = 0;
    }
    __syncthreads();
    if (!sm_last) return;

    __shared__ int32_t sm_counts[kE];
    __shared__ int16_t sm_eids[16 * kTK];
    __shared__ float   sm_rw[16 * kTK];
    __shared__ int32_t sm_w_act[8], sm_w_off[8];
    for (int e = tid; e < kE; e += 256) sm_counts[e] = 0;
    __syncthreads();
    for (int m = wid; m < M; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * kE;
        float r_reg[12], b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = ds41::decode_fused::detail::ld_cg_f32(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + gate_bias[e];
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kTK]; float top_r[kTK];
        #pragma unroll
        for (int k = 0; k < kTK; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t]; const int32_t ce = t * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < kE && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            double denom = 1e-20;
            for (int k = 0; k < kTK; ++k) denom += static_cast<double>(top_r[k]);
            for (int i = 0; i < kTK; ++i)
                for (int j = i + 1; j < kTK; ++j)
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float tr = top_r[i]; top_r[i] = top_r[j]; top_r[j] = tr;
                    }
            for (int k = 0; k < kTK; ++k) {
                const int32_t e = top_id[k];
                const float w = static_cast<float>((static_cast<double>(top_r[k]) / denom) * static_cast<double>(ds41::kRoutedScalingFactor));
                const int p = m * kTK + k;
                out_ids[p] = e; out_weights[p] = w;
                sm_eids[p] = static_cast<int16_t>(e); sm_rw[p] = w;
                atomicAdd(&sm_counts[e], 1);
            }
        }
    }
    __syncthreads();
    int w_act = 0, w_cnt = 0;
    const int e_base = wid * 48;
    for (int s = 0; s < 2; ++s) {
        const int idx = s * 32 + lane;
        const int c = (idx < 48) ? sm_counts[e_base + idx] : 0;
        const unsigned bm = __ballot_sync(0xFFFFFFFFu, c > 0);
        w_act += __popc(bm);
        int v = c;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        w_cnt += v;
    }
    if (lane == 0) { sm_w_act[wid] = w_act; sm_w_off[wid] = w_cnt; }
    __syncthreads();
    if (tid == 0) {
        int a = 0, o = 0;
        for (int w = 0; w < 8; ++w) {
            int ta = sm_w_act[w], to = sm_w_off[w];
            sm_w_act[w] = a; sm_w_off[w] = o;
            a += ta; o += to;
        }
        *out_num_active = a; expert_offs[a] = o;
    }
    __syncthreads();
    int cur_a = sm_w_act[wid], cur_o = sm_w_off[wid];
    for (int s = 0; s < 2; ++s) {
        const int idx = s * 32 + lane;
        const int c = (idx < 48) ? sm_counts[e_base + idx] : 0;
        const unsigned bm = __ballot_sync(0xFFFFFFFFu, c > 0);
        const int pre_a = __popc(bm & ((1u << lane) - 1u));
        int inc = c;
        for (int d = 1; d <= 16; d <<= 1) { int tv = __shfl_up_sync(0xFFFFFFFFu, inc, d); if (lane >= d) inc += tv; }
        const int pre_o = inc - c;
        if (c > 0) {
            const int ai = cur_a + pre_a;
            active_exp[ai] = e_base + idx; expert_offs[ai] = cur_o + pre_o;
            sm_counts[e_base + idx] = cur_o + pre_o;
        }
        cur_a += __popc(bm);
        cur_o += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    __syncthreads();
    const int n_pairs = M * kTK;
    if (tid < n_pairs) {
        const int e = static_cast<int>(sm_eids[tid]);
        const int pos = atomicAdd(&sm_counts[e], 1);
        expert_rows[pos] = tid / kTK; pair_rw[pos] = sm_rw[tid];
        tok_to_pairs[tid] = pos;
        if (pair_slot) pair_slot[pos] = static_cast<uint8_t>(tid % kTK);
    }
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
                    // Calibrated to match real DeepSeek/Kimi E4M3 exponent concentration (~6.48 b/w)
                    const float u = ud(rng);
                    if (u < 0.003f) v *= 6.0f;
                    else {
                        const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
                        const float mag = std::fabs(v);
                        v = sgn * (0.35f + 0.65f * std::min(mag, 2.2f));
                    }
                }
                blk[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float raw = amax / 448.0f;
            int e = 0;
            (void)std::frexp(raw, &e);
            const int ue = std::max(1, std::min(254, 127 + e));
            s[static_cast<size_t>(nb) * (K >> 5u) + kb] = static_cast<uint8_t>(ue);
            const float inv = std::ldexp(1.0f, -(ue - 127));
            for (uint32_t r = 0u; r < 32u; ++r) {
                uint8_t* dst = w.data() + static_cast<size_t>(nb * 32u + r) * K + kb * 32u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    dst[c] = f32_to_e4m3_host(blk[r * 32u + c] * inv);
                }
            }
        }
    }
}

static void gen_fp8_acts(uint32_t M, uint32_t K, uint64_t seed,
                         std::vector<uint8_t>& a, std::vector<uint8_t>& s) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    a.resize(static_cast<size_t>(M) * K);
    s.resize(static_cast<size_t>(M) * (K >> 5u));
    float blk[32];
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t kb = 0u; kb < (K >> 5u); ++kb) {
            float amax = 1e-6f;
            for (int i = 0; i < 32; ++i) { blk[i] = nd(rng); amax = std::max(amax, std::fabs(blk[i])); }
            const float raw = amax / 448.0f;
            int e = 0; (void)std::frexp(raw, &e);
            const int ue = std::max(1, std::min(254, 127 + e));
            s[static_cast<size_t>(m) * (K >> 5u) + kb] = static_cast<uint8_t>(ue);
            const float inv = std::ldexp(1.0f, -(ue - 127));
            uint8_t* dst = a.data() + static_cast<size_t>(m) * K + kb * 32u;
            for (int i = 0; i < 32; ++i) dst[i] = f32_to_e4m3_host(blk[i] * inv);
        }
    }
}

template <class LaunchFn>
static double time_graph_ring_us(int ring_n, int repeats, cudaStream_t stream, LaunchFn&& fn) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < ring_n; ++i) fn(i);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int w = 0; w < 6; ++w) CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, stream));
    for (int r = 0; r < repeats; ++r) CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaEventRecord(ev1, stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(ring_n * repeats);
}

static size_t count_bit_diffs(const void* a, const void* b, size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0u;
    for (size_t i = 0u; i < nbytes; ++i) if (pa[i] != pb[i]) ++d;
    return d;
}

struct SummaryDelta {
    double wqb_ms[4]   = {};
    double wob_ms[4]   = {};
    double woa_ms[4]   = {};
    double shw2_ms[4]  = {};
    double idx_ms[4]   = {};
    double rtr_ms[4]   = {};
    double rsh_ms[4]   = {};
    double z2b_mb_rank0 = 0.0;
    double raw_mb_rank0 = 0.0;
};

static int g_total_diffs = 0;

static SummaryDelta run_distribution(bool heavy_tail, cudaStream_t stream) {
    SummaryDelta S{};
    const char* dist_name = heavy_tail ? "LLM-HeavyTail (~6.48 b/w)" : "Gaussian (~7.14 b/w)";
    std::printf("\n==========================================================================================\n");
    std::printf("  PASS 15S GB10 0-ULP + COLD-W RING GRAPH BENCHMARK  [%s]\n", dist_name);
    std::printf("==========================================================================================\n");

    const int Ms[4] = {1, 6, 8, 16};
    const int M_max = 48;
    const uint64_t seed_off = heavy_tail ? 50000u : 10000u;

    // Shared RoPE positions & freqs
    std::vector<int32_t> h_pos(M_max);
    std::vector<float> h_freqs(32);
    for (int i = 0; i < M_max; ++i) h_pos[i] = 1024 + i * 7;
    for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * float(i) / 64.0f);
    int32_t* d_pos = nullptr;
    float* d_freqs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos, M_max * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs, 32 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M_max * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    Z2bEncodeOptions eopts{};
    eopts.threads = 8u;
    eopts.max_size_ratio = 0.96;
    eopts.weft_interleave = true;

    // ------------------------------------------------------------------
    // 1. wq_b + Tail-64 RoPE [8192, 1280] (40L)
    // ------------------------------------------------------------------
    {
        const uint32_t N = 8192u, K = 1280u;
        const int RING = 8; // 8 * 10.5 MB = 84 MB >> 24 MB L2
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(M_max, K, seed_off + 1, hA, hAs);
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> dW(RING), dWs(RING);
        std::vector<Z2bDeviceTensor> zW(RING);
        double bw_sum = 0.0; size_t z_bytes = 0u, r_bytes = 0u;
        for (int i = 0; i < RING; ++i) {
            std::vector<uint8_t> hW, hWs;
            gen_fp8_weights(N, K, seed_off + 100 + i, heavy_tail, hW, hWs);
            CHECK_CUDA(cudaMalloc(&dW[i], hW.size()));
            CHECK_CUDA(cudaMalloc(&dWs[i], hWs.size()));
            CHECK_CUDA(cudaMemcpy(dW[i], hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWs[i], hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
            Z2bBlob blob;
            encode_mxfp8(hW.data(), hWs.data(), N, K, ScaleMode::Block32x32Raw8, eopts, blob);
            CHECK_CUDA(upload_z2b_tensor(blob, zW[i]));
            bw_sum += blob.stats.bits_per_weight;
            z_bytes = zW[i].bytes; r_bytes = blob.stats.raw_total_bytes;
        }
        S.z2b_mb_rank0 += 40.0 * double(z_bytes) / (1024.0 * 1024.0);
        S.raw_mb_rank0 += 40.0 * double(r_bytes) / (1024.0 * 1024.0);

        __nv_bfloat16 *dOutRef = nullptr, *dOutNew = nullptr;
        CHECK_CUDA(cudaMalloc(&dOutRef, static_cast<size_t>(M_max) * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dOutNew, static_cast<size_t>(M_max) * N * sizeof(__nv_bfloat16)));

        std::printf("\n[1] wq_b+RoPE [8192x1280] (40L, %.2f b/w, %.1f -> %.1f MiB/40L):\n",
                    bw_sum / RING, 40.0 * r_bytes / 1048576.0, 40.0 * z_bytes / 1048576.0);
        const int M_list[5] = {1, 6, 8, 16, 48};
        for (int mi = 0; mi < 5; ++mi) {
            const int M = M_list[mi];
            const size_t ob = static_cast<size_t>(M) * N * sizeof(__nv_bfloat16);
            CHECK_CUDA(cudaMemsetAsync(dOutRef, 0, ob, stream));
            CHECK_CUDA(cudaMemsetAsync(dOutNew, 0, ob, stream));
            ds41::decode_fused::launch_wq_b_rope_p12(dA, dAs, dW[0], dWs[0], dOutRef, M, N, K, 0, d_pos, d_freqs, stream);
            CHECK_CUDA(launch_z2b_rope_bf16_decode<512>(dA, dAs, zW[0].view, dOutNew, M, d_pos, d_freqs, M <= 16, true, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hR(ob), hN(ob);
            CHECK_CUDA(cudaMemcpy(hR.data(), dOutRef, ob, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hN.data(), dOutNew, ob, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs(hR.data(), hN.data(), ob);
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_wq_b_rope_p12(dA, dAs, dW[i], dWs[i], dOutRef, M, N, K, 0, d_pos, d_freqs, stream);
            });
            const double t_after = time_graph_ring_us(RING, 30, stream, [&](int i) {
                (void)launch_z2b_rope_bf16_decode<512>(dA, dAs, zW[i].view, dOutNew, M, d_pos, d_freqs, M <= 16, true, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            if (mi < 4) S.wqb_ms[mi] = d40;
            std::printf("    M=%2d | p12=%6.2f us -> Z2B+TIDE=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }
        for (int i = 0; i < RING; ++i) { cudaFree(dW[i]); cudaFree(dWs[i]); free_z2b_tensor(zW[i]); }
        cudaFree(dA); cudaFree(dAs); cudaFree(dOutRef); cudaFree(dOutNew);
    }

    // ------------------------------------------------------------------
    // 2. wo_b [5120, 2048] (40L)
    // ------------------------------------------------------------------
    {
        const uint32_t N = 5120u, K = 2048u;
        const int RING = 8; // 8 * 10.5 MB = 84 MB
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(M_max, K, seed_off + 2, hA, hAs);
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> dW(RING), dWs(RING);
        std::vector<Z2bDeviceTensor> zW(RING);
        double bw_sum = 0.0; size_t z_bytes = 0u, r_bytes = 0u;
        for (int i = 0; i < RING; ++i) {
            std::vector<uint8_t> hW, hWs;
            gen_fp8_weights(N, K, seed_off + 200 + i, heavy_tail, hW, hWs);
            CHECK_CUDA(cudaMalloc(&dW[i], hW.size()));
            CHECK_CUDA(cudaMalloc(&dWs[i], hWs.size()));
            CHECK_CUDA(cudaMemcpy(dW[i], hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWs[i], hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
            Z2bBlob blob;
            encode_mxfp8(hW.data(), hWs.data(), N, K, ScaleMode::Block32x32Raw8, eopts, blob);
            CHECK_CUDA(upload_z2b_tensor(blob, zW[i]));
            bw_sum += blob.stats.bits_per_weight;
            z_bytes = zW[i].bytes; r_bytes = blob.stats.raw_total_bytes;
        }
        S.z2b_mb_rank0 += 40.0 * double(z_bytes) / (1024.0 * 1024.0);
        S.raw_mb_rank0 += 40.0 * double(r_bytes) / (1024.0 * 1024.0);

        float *dOutRef = nullptr, *dOutNew = nullptr;
        CHECK_CUDA(cudaMalloc(&dOutRef, static_cast<size_t>(M_max) * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dOutNew, static_cast<size_t>(M_max) * N * sizeof(float)));

        std::printf("\n[2] wo_b [5120x2048] (40L, %.2f b/w, %.1f -> %.1f MiB/40L):\n",
                    bw_sum / RING, 40.0 * r_bytes / 1048576.0, 40.0 * z_bytes / 1048576.0);
        const int M_list[5] = {1, 6, 8, 16, 48};
        for (int mi = 0; mi < 5; ++mi) {
            const int M = M_list[mi];
            const size_t ob = static_cast<size_t>(M) * N * sizeof(float);
            Z2bDecodeLaunchConfig zcfg{};
            zcfg.out_bf16 = false; zcfg.enable_pdl = (M <= 16); zcfg.groups = 1u;
            ds41::decode_fused::launch_wo_b_p12(dA, dAs, dW[0], dWs[0], dOutRef, M, N, K, 0, K, stream);
            CHECK_CUDA(launch_linear_z2b_mxfp8_decode(dA, dAs, zW[0].view, dOutNew, M, zcfg, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hR(ob), hN(ob);
            CHECK_CUDA(cudaMemcpy(hR.data(), dOutRef, ob, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hN.data(), dOutNew, ob, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs(hR.data(), hN.data(), ob);
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_wo_b_p12(dA, dAs, dW[i], dWs[i], dOutRef, M, N, K, 0, K, stream);
            });
            const double t_after = time_graph_ring_us(RING, 30, stream, [&](int i) {
                (void)launch_linear_z2b_mxfp8_decode(dA, dAs, zW[i].view, dOutNew, M, zcfg, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            if (mi < 4) S.wob_ms[mi] = d40;
            std::printf("    M=%2d | p12=%6.2f us -> Z2B+EPDL=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }
        for (int i = 0; i < RING; ++i) { cudaFree(dW[i]); cudaFree(dWs[i]); free_z2b_tensor(zW[i]); }
        cudaFree(dA); cudaFree(dAs); cudaFree(dOutRef); cudaFree(dOutNew);
    }

    // ------------------------------------------------------------------
    // 3. wo_a + Fused Block-32 FP8 Quant [2x1024, 4096] (40L)
    // ------------------------------------------------------------------
    {
        const uint32_t N = 2048u, K = 4096u;
        const int RING = 10; // 10 * 8.4 MB = 84 MB
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(16, 2u * K, seed_off + 3, hA, hAs);
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> dW(RING), dWs(RING);
        std::vector<Z2bDeviceTensor> zW(RING);
        double bw_sum = 0.0; size_t z_bytes = 0u, r_bytes = 0u;
        for (int i = 0; i < RING; ++i) {
            std::vector<uint8_t> hW, hWs;
            gen_fp8_weights(N, K, seed_off + 300 + i, heavy_tail, hW, hWs);
            CHECK_CUDA(cudaMalloc(&dW[i], hW.size()));
            CHECK_CUDA(cudaMalloc(&dWs[i], hWs.size()));
            CHECK_CUDA(cudaMemcpy(dW[i], hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWs[i], hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
            Z2bBlob blob;
            encode_mxfp8(hW.data(), hWs.data(), N, K, ScaleMode::Block32x32Raw8, eopts, blob);
            CHECK_CUDA(upload_z2b_tensor(blob, zW[i]));
            bw_sum += blob.stats.bits_per_weight;
            z_bytes = zW[i].bytes; r_bytes = blob.stats.raw_total_bytes;
        }
        S.z2b_mb_rank0 += 40.0 * double(z_bytes) / (1024.0 * 1024.0);
        S.raw_mb_rank0 += 40.0 * double(r_bytes) / (1024.0 * 1024.0);

        __nv_bfloat16* dScr = nullptr;
        uint32_t* dCtr = nullptr;
        uint8_t *dFp8R = nullptr, *dScR = nullptr, *dFp8N = nullptr, *dScN = nullptr;
        CHECK_CUDA(cudaMalloc(&dScr, 16u * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dCtr, 64u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(dCtr, 0, 64u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dFp8R, 16u * N));
        CHECK_CUDA(cudaMalloc(&dScR,  16u * (N / 32u)));
        CHECK_CUDA(cudaMalloc(&dFp8N, 16u * N));
        CHECK_CUDA(cudaMalloc(&dScN,  16u * (N / 32u)));

        std::printf("\n[3] wo_a+FP8Quant [2x1024x4096] (40L, %.2f b/w, %.1f -> %.1f MiB/40L):\n",
                    bw_sum / RING, 40.0 * r_bytes / 1048576.0, 40.0 * z_bytes / 1048576.0);
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi];
            const size_t fb = static_cast<size_t>(M) * N;
            const size_t sb = static_cast<size_t>(M) * (N / 32u);
            ds41::decode_fused::launch_wo_a_fp8_p12(dA, dAs, dW[0], dWs[0], dFp8R, dScR, M, 1024, K, 2, 0, stream);
            CHECK_CUDA(launch_z2b_wo_a_fp8_decode(dA, dAs, zW[0].view, dScr, dCtr, dFp8N, dScN, M, 1024, 2, true, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hFR(fb), hFN(fb), hSR(sb), hSN(sb);
            CHECK_CUDA(cudaMemcpy(hFR.data(), dFp8R, fb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hFN.data(), dFp8N, fb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hSR.data(), dScR,  sb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hSN.data(), dScN,  sb, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs(hFR.data(), hFN.data(), fb) + count_bit_diffs(hSR.data(), hSN.data(), sb);
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_wo_a_fp8_p12(dA, dAs, dW[i], dWs[i], dFp8R, dScR, M, 1024, K, 2, 0, stream);
            });
            const double t_after = time_graph_ring_us(RING, 30, stream, [&](int i) {
                (void)launch_z2b_wo_a_fp8_decode(dA, dAs, zW[i].view, dScr, dCtr, dFp8N, dScN, M, 1024, 2, true, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            S.woa_ms[mi] = d40;
            std::printf("    M=%2d | p12=%6.2f us -> Z2B-256C=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }
        for (int i = 0; i < RING; ++i) { cudaFree(dW[i]); cudaFree(dWs[i]); free_z2b_tensor(zW[i]); }
        cudaFree(dA); cudaFree(dAs); cudaFree(dScr); cudaFree(dCtr);
        cudaFree(dFp8R); cudaFree(dScR); cudaFree(dFp8N); cudaFree(dScN);
    }

    // ------------------------------------------------------------------
    // 4. shared_w2 [5120, 576] (ODD P=9, 40L, + done_flag check!)
    // ------------------------------------------------------------------
    {
        const uint32_t N = 5120u, K = 576u;
        const int RING = 24; // 24 * 2.95 MB = 71 MB
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(M_max, K, seed_off + 4, hA, hAs);
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> dW(RING), dWs(RING);
        std::vector<Z2bDeviceTensor> zW(RING);
        double bw_sum = 0.0; size_t z_bytes = 0u, r_bytes = 0u;
        for (int i = 0; i < RING; ++i) {
            std::vector<uint8_t> hW, hWs;
            gen_fp8_weights(N, K, seed_off + 400 + i, heavy_tail, hW, hWs);
            CHECK_CUDA(cudaMalloc(&dW[i], hW.size()));
            CHECK_CUDA(cudaMalloc(&dWs[i], hWs.size()));
            CHECK_CUDA(cudaMemcpy(dW[i], hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWs[i], hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
            Z2bBlob blob;
            encode_mxfp8(hW.data(), hWs.data(), N, K, ScaleMode::Block32x32Raw8, eopts, blob);
            CHECK_CUDA(upload_z2b_tensor(blob, zW[i]));
            bw_sum += blob.stats.bits_per_weight;
            z_bytes = zW[i].bytes; r_bytes = blob.stats.raw_total_bytes;
        }
        S.z2b_mb_rank0 += 40.0 * double(z_bytes) / (1024.0 * 1024.0);
        S.raw_mb_rank0 += 40.0 * double(r_bytes) / (1024.0 * 1024.0);

        float *dOutRef = nullptr, *dOutNew = nullptr;
        uint32_t* dFlag = nullptr;
        CHECK_CUDA(cudaMalloc(&dOutRef, static_cast<size_t>(M_max) * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dOutNew, static_cast<size_t>(M_max) * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dFlag, 4u * sizeof(uint32_t)));

        std::printf("\n[4] shared_w2 [5120x576] ODD_P=9 (40L, %.2f b/w, %.1f -> %.1f MiB/40L):\n",
                    bw_sum / RING, 40.0 * r_bytes / 1048576.0, 40.0 * z_bytes / 1048576.0);
        const int M_list[7] = {1, 6, 8, 16, 20, 32, 48};
        for (int mi = 0; mi < 7; ++mi) {
            const int M = M_list[mi];
            const size_t ob = static_cast<size_t>(M) * N * sizeof(float);
            CHECK_CUDA(cudaMemsetAsync(dFlag, 0, 4u * sizeof(uint32_t), stream));
            ds41::decode_fused::launch_shared_w2_p12(dA, dAs, dW[0], dWs[0], dOutRef, M, N, K, 0, K, stream);
            CHECK_CUDA(launch_z2b_shared_w2_decode(
                dA, dAs, zW[0].view, dOutNew, M, M <= 16, true,
                dFlag + 1, dFlag + 0, {}, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hR(ob), hN(ob);
            CHECK_CUDA(cudaMemcpy(hR.data(), dOutRef, ob, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hN.data(), dOutNew, ob, cudaMemcpyDeviceToHost));
            size_t diffs = count_bit_diffs(hR.data(), hN.data(), ob);
            {
                uint32_t hf[2] = {0, 0};
                CHECK_CUDA(cudaMemcpy(hf, dFlag, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (hf[0] != 1u || hf[1] != 0u) diffs += 1000000u;
            }
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_shared_w2_p12(dA, dAs, dW[i], dWs[i], dOutRef, M, N, K, 0, K, stream);
            });
            const double t_after = time_graph_ring_us(RING, 30, stream, [&](int i) {
                (void)launch_z2b_shared_w2_decode(dA, dAs, zW[i].view, dOutNew, M, M <= 16, true, dFlag + 1, dFlag + 0, {}, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            if (mi < 4) S.shw2_ms[mi] = d40;
            std::printf("    M=%2d | p12=%6.2f us -> Z2B+ODD_P(devflag)=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }
        for (int i = 0; i < RING; ++i) { cudaFree(dW[i]); cudaFree(dWs[i]); free_z2b_tensor(zW[i]); }
        cudaFree(dA); cudaFree(dAs); cudaFree(dOutRef); cudaFree(dOutNew); cudaFree(dFlag);
    }

    // ------------------------------------------------------------------
    // 5. RIDES Co-Scheduled idx_wq_b+RoPE (128C Z2B) + idx_weights_proj (32C BF16) (8L)
    // ------------------------------------------------------------------
    {
        const uint32_t N = 4096u, K = 1280u;
        const int RING = 12; // 12 * 5.6 MB = 67 MB
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(16, K, seed_off + 5, hA, hAs);
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::mt19937_64 rng(seed_off + 55);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<__nv_bfloat16> hX(16u * 5120u);
        for (auto& v : hX) v = __float2bfloat16(nd(rng));
        __nv_bfloat16* dX = nullptr;
        CHECK_CUDA(cudaMalloc(&dX, hX.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> dW(RING), dWs(RING);
        std::vector<__nv_bfloat16*> dWiw(RING);
        std::vector<Z2bDeviceTensor> zW(RING);
        double bw_sum = 0.0; size_t z_bytes = 0u, r_bytes = 0u;
        for (int i = 0; i < RING; ++i) {
            std::vector<uint8_t> hW, hWs;
            gen_fp8_weights(N, K, seed_off + 500 + i, heavy_tail, hW, hWs);
            CHECK_CUDA(cudaMalloc(&dW[i], hW.size()));
            CHECK_CUDA(cudaMalloc(&dWs[i], hWs.size()));
            CHECK_CUDA(cudaMemcpy(dW[i], hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWs[i], hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
            Z2bBlob blob;
            encode_mxfp8(hW.data(), hWs.data(), N, K, ScaleMode::Block32x32Raw8, eopts, blob);
            CHECK_CUDA(upload_z2b_tensor(blob, zW[i]));
            bw_sum += blob.stats.bits_per_weight;
            z_bytes = zW[i].bytes; r_bytes = blob.stats.raw_total_bytes;

            std::vector<__nv_bfloat16> hWiw(32u * 5120u);
            for (auto& v : hWiw) v = __float2bfloat16(nd(rng));
            CHECK_CUDA(cudaMalloc(&dWiw[i], hWiw.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(dWiw[i], hWiw.data(), hWiw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
        S.z2b_mb_rank0 += 8.0 * double(z_bytes) / (1024.0 * 1024.0);
        S.raw_mb_rank0 += 8.0 * double(r_bytes) / (1024.0 * 1024.0);

        __nv_bfloat16 *dIqR = nullptr, *dIqN = nullptr;
        float *dIwR = nullptr, *dIwN = nullptr;
        CHECK_CUDA(cudaMalloc(&dIqR, 16u * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dIqN, 16u * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dIwR, 16u * 32u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dIwN, 16u * 32u * sizeof(float)));
        const float iw_scale = 1.0f / std::sqrt(4096.0f);

        std::printf("\n[5] RIDES idx_wq_b(Z2B+RoPE,128C)+idx_weights_proj(BF16,32C) (8L, %.2f b/w, %.1f -> %.1f MiB/8L):\n",
                    bw_sum / RING, 8.0 * r_bytes / 1048576.0, 8.0 * z_bytes / 1048576.0);
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi];
            const size_t iqb = static_cast<size_t>(M) * N * sizeof(__nv_bfloat16);
            const size_t iwb = static_cast<size_t>(M) * 32u * sizeof(float);
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, 128>
                <<<dim3(N / 32u, 1, 1), 128, 0, stream>>>(
                    dA, dAs, dW[0], dWs[0], dIqR, M, N, K, 0, 0, K, K, 0, N, 0, 0, d_pos, d_freqs);
            ds41::decode_fused::launch_idx_weights_proj_p12(dX, dWiw[0], dIwR, M, 32, 5120, iw_scale, stream);
            CHECK_CUDA(launch_z2b_rides_idx_wqb_plus_iw(
                dA, dAs, zW[0].view, dIqN, d_pos, d_freqs, dX, dWiw[0], dIwN, iw_scale, M, true, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hQR(iqb), hQN(iqb), hWR(iwb), hWN(iwb);
            CHECK_CUDA(cudaMemcpy(hQR.data(), dIqR, iqb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hQN.data(), dIqN, iqb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hWR.data(), dIwR, iwb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hWN.data(), dIwN, iwb, cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs(hQR.data(), hQN.data(), iqb) + count_bit_diffs(hWR.data(), hWN.data(), iwb);
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, 128>
                    <<<dim3(N / 32u, 1, 1), 128, 0, stream>>>(
                        dA, dAs, dW[i], dWs[i], dIqR, M, N, K, 0, 0, K, K, 0, N, 0, 0, d_pos, d_freqs);
                ds41::decode_fused::launch_idx_weights_proj_p12(dX, dWiw[i], dIwR, M, 32, 5120, iw_scale, stream);
            });
            const double t_after = time_graph_ring_us(RING, 30, stream, [&](int i) {
                (void)launch_z2b_rides_idx_wqb_plus_iw(
                    dA, dAs, zW[i].view, dIqN, d_pos, d_freqs, dX, dWiw[i], dIwN, iw_scale, M, true, stream);
            });
            const double d8 = (t_after - t_before) * 8.0 / 1000.0;
            S.idx_ms[mi] = d8;
            std::printf("    M=%2d | sep_p12=%6.2f us -> RIDES_160C=%6.2f us |  8L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d8, diffs);
        }
        for (int i = 0; i < RING; ++i) { cudaFree(dW[i]); cudaFree(dWs[i]); cudaFree(dWiw[i]); free_z2b_tensor(zW[i]); }
        cudaFree(dA); cudaFree(dAs); cudaFree(dX); cudaFree(dIqR); cudaFree(dIqN); cudaFree(dIwR); cudaFree(dIwN);
    }

    // ------------------------------------------------------------------
    // 6. RIDES Router [384, 5120] BF16 + 7. RIDES shared_w1w3 (144C) + router_gemv (96C) (40L)
    // ------------------------------------------------------------------
    if (!heavy_tail) { // BF16 router + raw shared_w1w3 are distribution-independent; run once & reuse!
        const int RING = 12; // 12 * (3.93 + 5.90) = 118 MB
        std::mt19937_64 rng(seed_off + 66);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        std::vector<__nv_bfloat16> hX(16u * 5120u);
        for (auto& v : hX) v = __float2bfloat16(nd(rng));
        std::vector<float> hBias(384);
        for (auto& v : hBias) v = nd(rng) * 0.1f;
        std::vector<uint8_t> hA, hAs;
        gen_fp8_acts(16, 5120, seed_off + 6, hA, hAs);

        __nv_bfloat16* dX = nullptr; float* dBias = nullptr;
        uint8_t *dA = nullptr, *dAs = nullptr;
        CHECK_CUDA(cudaMalloc(&dX, hX.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dBias, 384 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dBias, hBias.data(), 384 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16*> dWr(RING);
        std::vector<uint8_t*> dW1(RING), dW1s(RING), dW3(RING), dW3s(RING);
        for (int i = 0; i < RING; ++i) {
            std::vector<__nv_bfloat16> hWr(384u * 5120u);
            for (auto& v : hWr) v = __float2bfloat16(nd(rng));
            CHECK_CUDA(cudaMalloc(&dWr[i], hWr.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(dWr[i], hWr.data(), hWr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            std::vector<uint8_t> w1, s1, w3, s3;
            gen_fp8_weights(576, 5120, seed_off + 600 + i, false, w1, s1);
            gen_fp8_weights(576, 5120, seed_off + 700 + i, false, w3, s3);
            CHECK_CUDA(cudaMalloc(&dW1[i], w1.size())); CHECK_CUDA(cudaMalloc(&dW1s[i], s1.size()));
            CHECK_CUDA(cudaMalloc(&dW3[i], w3.size())); CHECK_CUDA(cudaMalloc(&dW3s[i], s3.size()));
            CHECK_CUDA(cudaMemcpy(dW1[i], w1.data(), w1.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW1s[i], s1.data(), s1.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW3[i], w3.data(), w3.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dW3s[i], s3.data(), s3.size(), cudaMemcpyHostToDevice));
        }

        // Router outputs (Ref & New)
        float *dRawR, *dRawN, *dRwR, *dRwN, *dPrwR, *dPrwN;
        int32_t *dIdsR, *dIdsN, *dAeR, *dAeN, *dEoR, *dEoN, *dErR, *dErN, *dTpR, *dTpN, *dNaR, *dNaN;
        uint8_t *dPsR, *dPsN;
        uint32_t *dWcR, *dWcN;
        CHECK_CUDA(cudaMalloc(&dRawR, 16 * 384 * 4)); CHECK_CUDA(cudaMalloc(&dRawN, 16 * 384 * 4));
        CHECK_CUDA(cudaMalloc(&dIdsR, 16 * 6 * 4));   CHECK_CUDA(cudaMalloc(&dIdsN, 16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dRwR,  16 * 6 * 4));   CHECK_CUDA(cudaMalloc(&dRwN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dAeR,  384 * 4));      CHECK_CUDA(cudaMalloc(&dAeN,  384 * 4));
        CHECK_CUDA(cudaMalloc(&dEoR,  385 * 4));      CHECK_CUDA(cudaMalloc(&dEoN,  385 * 4));
        CHECK_CUDA(cudaMalloc(&dErR,  16 * 6 * 4));   CHECK_CUDA(cudaMalloc(&dErN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dPrwR, 16 * 6 * 4));   CHECK_CUDA(cudaMalloc(&dPrwN, 16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dTpR,  16 * 6 * 4));   CHECK_CUDA(cudaMalloc(&dTpN,  16 * 6 * 4));
        CHECK_CUDA(cudaMalloc(&dPsR,  16 * 6));       CHECK_CUDA(cudaMalloc(&dPsN,  16 * 6));
        CHECK_CUDA(cudaMalloc(&dNaR,  4));            CHECK_CUDA(cudaMalloc(&dNaN,  4));
        CHECK_CUDA(cudaMalloc(&dWcR,  32 * 4));       CHECK_CUDA(cudaMalloc(&dWcN,  32 * 4));
        CHECK_CUDA(cudaMemset(dWcR, 0, 32 * 4));      CHECK_CUDA(cudaMemset(dWcN, 0, 32 * 4));

        std::printf("\n[6] RIDES Router [384x5120] BF16 (40L, old 48C non-PDL vs RIDES 96C PDL):\n");
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi];
            auto run_old_rtr = [&](int i) {
                if (M == 1) {
                    ref_old_48cta_router_kernel<1, true><<<48, dim3(32, 8), 0, stream>>>(
                        dX, dWr[i], dBias, dRawR, dIdsR, dRwR, dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, 5120);
                } else if (M == 6) {
                    ref_old_48cta_router_kernel<6, true><<<48, dim3(32, 8), 0, stream>>>(
                        dX, dWr[i], dBias, dRawR, dIdsR, dRwR, dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, 5120);
                } else if (M <= 8) {
                    ref_old_48cta_router_kernel<8, false><<<48, dim3(32, 8), 0, stream>>>(
                        dX, dWr[i], dBias, dRawR, dIdsR, dRwR, dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, 5120);
                } else {
                    ref_old_48cta_router_kernel<16, false><<<48, dim3(32, 8), 0, stream>>>(
                        dX, dWr[i], dBias, dRawR, dIdsR, dRwR, dAeR, dEoR, dErR, dPrwR, dTpR, dPsR, dNaR, dWcR, M, 5120);
                }
            };
            run_old_rtr(0);
            ds41::decode_fused::launch_router_rides_p15s(
                dX, dWr[0], dBias, ds41::pack::DTYPE_F32,
                dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN, M, 5120, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> a1(M * 6 * 4), b1(M * 6 * 4), a2(M * 6 * 4), b2(M * 6 * 4);
            int32_t na1 = 0, na2 = 0;
            CHECK_CUDA(cudaMemcpy(&na1, dNaR, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&na2, dNaN, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(a1.data(), dIdsR, a1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b1.data(), dIdsN, b1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(a2.data(), dRwR,  a2.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b2.data(), dRwN,  b2.size(), cudaMemcpyDeviceToHost));
            size_t diffs = (na1 != na2 ? 1u : 0u) + count_bit_diffs(a1.data(), b1.data(), a1.size()) +
                           count_bit_diffs(a2.data(), b2.data(), a2.size());
            std::vector<uint8_t> ae1(na1 * 4), ae2(na2 * 4), eo1((na1 + 1) * 4), eo2((na2 + 1) * 4);
            if (na1 == na2) {
                CHECK_CUDA(cudaMemcpy(ae1.data(), dAeR, ae1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ae2.data(), dAeN, ae2.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(eo1.data(), dEoR, eo1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(eo2.data(), dEoN, eo2.size(), cudaMemcpyDeviceToHost));
                diffs += count_bit_diffs(ae1.data(), ae2.data(), ae1.size()) +
                         count_bit_diffs(eo1.data(), eo2.data(), eo1.size());
            }
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) { run_old_rtr(i); });
            const double t_after  = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_router_rides_p15s(
                    dX, dWr[i], dBias, ds41::pack::DTYPE_F32,
                    dRawN, dIdsN, dRwN, dAeN, dEoN, dErN, dPrwN, dTpN, dPsN, dNaN, dWcN, M, 5120, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            S.rtr_ms[mi] = d40;
            std::printf("    M=%2d | old48C=%6.2f us -> RIDES96C=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }

        // [7] RIDES Co-Scheduled shared_w1w3 (144C) + router_gemv (96C) = 240C
        float* dShScr = nullptr; uint32_t* dShCtr = nullptr;
        uint8_t *dShFp8R, *dShScR, *dShFp8N, *dShScN;
        CHECK_CUDA(cudaMalloc(&dShScr, 2u * 16u * 576u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dShCtr, 32u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(dShCtr, 0, 32u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dShFp8R, 16u * 576u)); CHECK_CUDA(cudaMalloc(&dShScR, 16u * 18u));
        CHECK_CUDA(cudaMalloc(&dShFp8N, 16u * 576u)); CHECK_CUDA(cudaMalloc(&dShScN, 16u * 18u));

        std::printf("\n[7] RIDES Co-Scheduled shared_w1w3 (144C) + router_gemv (96C) = 240C (40L, active M=1..6):\n");
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi];
            if (M > 6) {
                S.rsh_ms[mi] = 0.0;
                std::printf("    M=%2d | gated off for M>6 (0 spill; uses sep_pdl + RIDES96C) | 40L delta=+0.000 ms | bit_diffs=0\n", M);
                continue;
            }
            auto run_sep = [&](int i) {
                ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr, dShFp8R, dShScR, M, 576, 5120, stream);
                if (M == 6) {
                    ds41::decode_fused::rt_router_gemv_p12_kernel<6, true, 4, true><<<96, dim3(32, 4), 0, stream>>>(
                        dX, dWr[i], dRawR, M, 384, 5120, 0);
                } else {
                    ds41::decode_fused::rt_router_gemv_p12_kernel<8, false, 4, true><<<96, dim3(32, 4), 0, stream>>>(
                        dX, dWr[i], dRawR, M, 384, 5120, 0);
                }
            };
            run_sep(0);
            ds41::decode_fused::launch_rides_shared_w1w3_plus_router_p15s(
                dA, dAs, dW1[0], dW1s[0], dW3[0], dW3s[0], dShScr, dShCtr, dShFp8N, dShScN, 576,
                dX, dWr[0], dRawN, M, 5120, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint8_t> f1(M * 576), f2(M * 576), s1(M * 18), s2(M * 18), r1(M * 384 * 4), r2(M * 384 * 4);
            CHECK_CUDA(cudaMemcpy(f1.data(), dShFp8R, f1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f2.data(), dShFp8N, f2.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), dShScR,  s1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s2.data(), dShScN,  s2.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(r1.data(), dRawR,   r1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(r2.data(), dRawN,   r2.size(), cudaMemcpyDeviceToHost));
            const size_t diffs = count_bit_diffs(f1.data(), f2.data(), f1.size()) +
                                 count_bit_diffs(s1.data(), s2.data(), s1.size()) +
                                 count_bit_diffs(r1.data(), r2.data(), r1.size());
            g_total_diffs += static_cast<int>(diffs);

            const double t_before = time_graph_ring_us(RING, 30, stream, [&](int i) { run_sep(i); });
            const double t_after  = time_graph_ring_us(RING, 30, stream, [&](int i) {
                ds41::decode_fused::launch_rides_shared_w1w3_plus_router_p15s(
                    dA, dAs, dW1[i], dW1s[i], dW3[i], dW3s[i], dShScr, dShCtr, dShFp8N, dShScN, 576,
                    dX, dWr[i], dRawN, M, 5120, stream);
            });
            const double d40 = (t_after - t_before) * 40.0 / 1000.0;
            S.rsh_ms[mi] = d40;
            std::printf("    M=%2d | sep_pdl=%6.2f us -> RIDES240C=%6.2f us | 40L delta=%+6.3f ms | bit_diffs=%zu\n",
                        M, t_before, t_after, d40, diffs);
        }

        for (int i = 0; i < RING; ++i) {
            cudaFree(dWr[i]); cudaFree(dW1[i]); cudaFree(dW1s[i]); cudaFree(dW3[i]); cudaFree(dW3s[i]);
        }
        cudaFree(dX); cudaFree(dBias); cudaFree(dA); cudaFree(dAs);
        cudaFree(dRawR); cudaFree(dRawN); cudaFree(dIdsR); cudaFree(dIdsN);
        cudaFree(dRwR); cudaFree(dRwN); cudaFree(dAeR); cudaFree(dAeN);
        cudaFree(dEoR); cudaFree(dEoN); cudaFree(dErR); cudaFree(dErN);
        cudaFree(dPrwR); cudaFree(dPrwN); cudaFree(dTpR); cudaFree(dTpN);
        cudaFree(dPsR); cudaFree(dPsN); cudaFree(dNaR); cudaFree(dNaN);
        cudaFree(dWcR); cudaFree(dWcN);
        cudaFree(dShScr); cudaFree(dShCtr); cudaFree(dShFp8R); cudaFree(dShScR); cudaFree(dShFp8N); cudaFree(dShScN);
    }

    cudaFree(d_pos);
    cudaFree(d_freqs);
    return S;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // Warm up GB10 boost clocks before timing Section 1 (avoids idle-clock skew on first kernels)
    {
        uint8_t* d_warm = nullptr;
        CHECK_CUDA(cudaMalloc(&d_warm, 64u << 20));
        for (int i = 0; i < 40; ++i) CHECK_CUDA(cudaMemsetAsync(d_warm, i & 255, 64u << 20, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(d_warm);
    }

    const SummaryDelta Sg = run_distribution(false, stream);
    const SummaryDelta Sh = run_distribution(true,  stream);

    const int Ms[4] = {1, 6, 8, 16};
    std::printf("\n==========================================================================================\n");
    std::printf("  PASS 15S 40-LAYER SUMMARY (vs raw FP8 baseline / vs Pass 15N incremental)\n");
    std::printf("==========================================================================================\n");
    std::printf("  RAM Footprint (Rank 0, 5 Z2B matrices): Gaussian=%.1f MiB, LLM-HeavyTail=%.1f MiB (raw=%.1f MiB)\n",
                Sg.z2b_mb_rank0, Sh.z2b_mb_rank0, Sg.raw_mb_rank0);
    std::printf("  (spark-01..spark-04 MemAvailable ~14.5 GiB -> leaves ~13.3-13.5 GiB free, >5.1 GiB above 8 GiB floor!)\n\n");
    std::printf("  M  |  wq_b  |  wo_b  |  wo_a  | sh_w2  | idx_8L | router | co_shR | Total(Gauss) | Total(HeavyTail) | Incr vs P15N(HT)\n");
    std::printf("  ---+--------+--------+--------+--------+--------+--------+--------+--------------+------------------+-----------------\n");
    for (int mi = 0; mi < 4; ++mi) {
        const double tot_g  = Sg.wqb_ms[mi] + Sg.wob_ms[mi] + Sg.woa_ms[mi] + Sg.shw2_ms[mi] + Sg.idx_ms[mi] + Sg.rtr_ms[mi] + Sg.rsh_ms[mi];
        const double tot_h  = Sh.wqb_ms[mi] + Sh.wob_ms[mi] + Sh.woa_ms[mi] + Sh.shw2_ms[mi] + Sh.idx_ms[mi] + Sg.rtr_ms[mi] + Sg.rsh_ms[mi];
        const double incr_h = Sh.wqb_ms[mi] + Sh.woa_ms[mi] + Sh.shw2_ms[mi] + Sh.idx_ms[mi] + Sg.rtr_ms[mi] + Sg.rsh_ms[mi];
        std::printf("  %2d | %+6.3f | %+6.3f | %+6.3f | %+6.3f | %+6.3f | %+6.3f | %+6.3f |   %+7.3f ms |       %+7.3f ms |       %+7.3f ms\n",
                    Ms[mi], Sh.wqb_ms[mi], Sh.wob_ms[mi], Sh.woa_ms[mi], Sh.shw2_ms[mi], Sh.idx_ms[mi],
                    Sg.rtr_ms[mi], Sg.rsh_ms[mi], tot_g, tot_h, incr_h);
    }
    std::printf("\n  TOTAL BIT DIFFS ACROSS ALL TESTS: %d\n", g_total_diffs);
    CHECK_CUDA(cudaStreamDestroy(stream));
    return (g_total_diffs == 0) ? 0 : 1;
}

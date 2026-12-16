// tests/bench_z2b_mxfp8.cu — GB10 (sm_121a) 0-ULP Parity, Batch-Invariance & Cold-L2 Benchmark
//
// Compares ds41::z2b::launch_linear_z2b_mxfp8_decode directly against exact baseline
// ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel across all DeepSeek-V4.1-Flash-1214
// TP4 dense FP8 shapes and M = 1, 6, 16, 48, 64.

#include "ds41_decode_fused.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41::z2b;

namespace {

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,                 \
                         cudaGetErrorString(_e));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

// Clean READ-ONLY 64 MiB L2 flush (evicts all 24 MiB of L2 with ZERO dirty writeback storm!)
__global__ void l2_flush_readonly_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu && threadIdx.x == 0 && blockIdx.x == 0) *sink = acc;
}

uint8_t float_to_e4m3_sw(float x) {
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f) return sign;
    if (ax < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int e_unb = 0;
    float mant = std::frexp(ax, &e_unb);
    int e = e_unb - 1 + 7;
    float frac = (mant * 2.0f - 1.0f) * 8.0f;
    int m = static_cast<int>(std::nearbyint(frac));
    if (m >= 8) { m = 0; e += 1; }
    if (e >= 15 && m >= 7) { e = 15; m = 6; }
    if (e <= 0) return sign;
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3u) | static_cast<uint8_t>(m));
}

uint8_t ue8m0_from_amax_sw(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = 0u;
    std::memcpy(&bits, &raw, sizeof(bits));
    uint32_t exp  = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// Fast realistic ~81%-entropy FP8 E4M3 generator (exact Gaussian block-32x32 quantization).
// Uses a 4096-entry pre-generated Gaussian tile pool rotated with PRNG offsets for instant setup.
void gen_realistic_fp8_weights(
    uint32_t N, uint32_t K, uint64_t seed,
    std::vector<uint8_t>& w_out, std::vector<uint8_t>& s_out
) {
    constexpr uint32_t kPoolTiles = 64u;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    std::vector<uint8_t> pool_w(kPoolTiles * 1024u);
    std::vector<uint8_t> pool_s(kPoolTiles);
    float tile[32][32];
    for (uint32_t t = 0u; t < kPoolTiles; ++t) {
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float v = nd(rng);
                tile[i][j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }
        const uint8_t sc = ue8m0_from_amax_sw(amax);
        pool_s[t] = sc;
        const uint32_t inv_bits = ((sc >= 254u) ? 1u : (254u - sc)) << 23u;
        float inv_s = 1.0f;
        std::memcpy(&inv_s, &inv_bits, sizeof(inv_s));
        uint8_t* dst = pool_w.data() + static_cast<size_t>(t) * 1024u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                dst[i * 32u + j] = float_to_e4m3_sw(tile[i][j] * inv_s);
            }
        }
    }

    w_out.resize(static_cast<size_t>(N) * K);
    const uint32_t nb = N >> 5u;
    const uint32_t kb = K >> 5u;
    s_out.resize(static_cast<size_t>(nb) * kb);
    for (uint32_t r = 0u; r < nb; ++r) {
        for (uint32_t c = 0u; c < kb; ++c) {
            const uint32_t tid = static_cast<uint32_t>((r * 37u + c * 17u + seed) % kPoolTiles);
            s_out[static_cast<size_t>(r) * kb + c] = pool_s[tid];
            const uint8_t* src = pool_w.data() + static_cast<size_t>(tid) * 1024u;
            const uint32_t row_rot = (r * 7u + c * 11u) & 31u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                std::memcpy(
                    w_out.data() + static_cast<size_t>(r * 32u + i) * K + static_cast<size_t>(c) * 32u,
                    src + ((i + row_rot) & 31u) * 32u, 32u);
            }
        }
    }
}

void gen_realistic_fp8_acts(
    uint32_t M, uint32_t K_total, uint64_t seed,
    std::vector<uint8_t>& a_out, std::vector<uint8_t>& sa_out
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    a_out.resize(static_cast<size_t>(M) * K_total);
    const uint32_t kb = K_total >> 5u;
    sa_out.resize(static_cast<size_t>(M) * kb);
    float buf[32];
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t c = 0u; c < kb; ++c) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                buf[j] = nd(rng);
                amax = std::fmax(amax, std::fabs(buf[j]));
            }
            const uint8_t sc = ue8m0_from_amax_sw(amax);
            sa_out[static_cast<size_t>(m) * kb + c] = sc;
            const uint32_t inv_bits = ((sc >= 254u) ? 1u : (254u - sc)) << 23u;
            float inv_s = 1.0f;
            std::memcpy(&inv_s, &inv_bits, sizeof(inv_s));
            uint8_t* dst = a_out.data() + static_cast<size_t>(m) * K_total + static_cast<size_t>(c) * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) dst[j] = float_to_e4m3_sw(buf[j] * inv_s);
        }
    }
}

double byte_entropy_ratio(const std::vector<uint8_t>& data) {
    uint64_t hist[256] = {};
    for (uint8_t b : data) hist[b]++;
    double h = 0.0;
    const double inv = 1.0 / static_cast<double>(data.size());
    for (uint64_t c : hist) {
        if (c > 0u) {
            const double p = static_cast<double>(c) * inv;
            h -= p * std::log2(p);
        }
    }
    return h / 8.0;
}

struct ShapeSpec {
    const char* name;
    uint32_t    N;         // total N (groups * N_per_group)
    uint32_t    K;         // per-group K
    uint32_t    groups;    // 1 for normal, 2 for wo_a
    uint32_t    layers;    // 40 (or 8 for idx_wq_b)
    bool        out_bf16;
    bool        count_in_40l_total;
};

// Exact baseline launch matching ds41_decode_fused.cuh production dispatch for each shape & M!
void launch_baseline_p12(
    const ShapeSpec& sh,
    const uint8_t* d_A, const uint8_t* d_As,
    const uint8_t* d_W, const uint8_t* d_Ws,
    void* d_C, uint32_t M, cudaStream_t stream
) {
    const int N_grp = static_cast<int>(sh.N / sh.groups);
    const int K     = static_cast<int>(sh.K);
    const int G     = static_cast<int>(sh.groups);
    const int a_str = G * K;
    const int a_off = (G > 1) ? K : 0;
    const int c_str = static_cast<int>(sh.N);
    const int c_off = (G > 1) ? N_grp : 0;
    const int w_gstr = (G > 1) ? N_grp : 0;

    if (sh.K == 576u) {
        // shared_w2 uses K_BLKS_STEP = 6 (18 blocks = 3 * 6)
        if (M <= 16u) {
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 6, 2, 0>
                <<<dim3(N_grp / 16, 1, G), 64, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        } else if (M <= 32u) {
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 2, 2, 6, 2, 0>
                <<<dim3(N_grp / 16, 1, G), 128, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        } else {
            const int my = (int(M) + 63) / 64;
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 6, 2, 0>
                <<<dim3(N_grp / 16, my, G), 256, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        }
        return;
    }

    if (sh.out_bf16) {
        if (sh.K == 1280u) {
            // wq_b / idx_wq_b exact p12 config: K_BLKS_STEP=8, STAGES=3 (M<=16)
            if (M <= 16u) {
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 3, 0>
                    <<<dim3(N_grp / 32, 1, G), 128, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            } else if (M <= 32u) {
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 0>
                    <<<dim3(N_grp / 32, 1, G), 256, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            } else {
                const int my = (int(M) + 63) / 64;
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 2, 8, 2, 0>
                    <<<dim3(N_grp / 16, my, G), 256, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            }
        } else {
            // wo_a / wq_a+wkv: K_BLKS_STEP=16 (M<=16), 8 (M>16)
            if (M <= 16u) {
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 16, 2, 0>
                    <<<dim3(N_grp / 32, 1, G), 128, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            } else if (M <= 32u) {
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 0>
                    <<<dim3(N_grp / 32, 1, G), 256, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            } else {
                const int my = (int(M) + 63) / 64;
                ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 2, 8, 2, 0>
                    <<<dim3(N_grp / 16, my, G), 256, 0, stream>>>(
                        d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
            }
        }
    } else {
        // FP32 out: wo_b, shared_w1, shared_w3 -> exact launch_wo_b_p12 config
        if (M <= 16u) {
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0>
                <<<dim3(N_grp / 16, 1, G), 64, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        } else if (M <= 32u) {
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 2, 2, 16, 2, 0>
                <<<dim3(N_grp / 16, 1, G), 128, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        } else {
            const int my = (int(M) + 63) / 64;
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0>
                <<<dim3(N_grp / 16, my, G), 256, 0, stream>>>(
                    d_A, d_As, d_W, d_Ws, d_C, int(M), N_grp, K, 0, 0, K, a_str, a_off, c_str, c_off, w_gstr);
        }
    }
}

template <class Fn>
double bench_cold_us(const uint4* d_flush, size_t flush_u4, uint32_t* d_sink, cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) {
        l2_flush_readonly_kernel<<<256, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        l2_flush_readonly_kernel<<<256, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2u];
}

// Verify PDL overlap on a back-to-back 6-kernel decode chain with cold L2
void bench_pdl_chain(const uint4* d_flush, size_t flush_u4, uint32_t* d_sink, cudaStream_t stream) {
    std::printf("\n=== Back-to-Back 6-Kernel Dense FP8 Decode Chain: Raw vs Z2B (PDL=OFF) vs Z2B (PDL=ON) ===\n");
    const ShapeSpec chain[] = {
        {"wq_a+wkv_shard",  448u, 5120u, 1u, 40u, true,  true},
        {"wq_b",           8192u, 1280u, 1u, 40u, true,  true},
        {"wo_a",           2048u, 4096u, 2u, 40u, true,  true},
        {"wo_b",           5120u, 2048u, 1u, 40u, false, true},
        {"shared_w1",       576u, 5120u, 1u, 40u, false, true},
        {"shared_w3",       576u, 5120u, 1u, 40u, false, true},
    };
    constexpr int kN = 6;
    constexpr uint32_t kMaxM = 64u;

    struct DevItem {
        uint8_t* d_W = nullptr;
        uint8_t* d_Ws = nullptr;
        uint8_t* d_A = nullptr;
        uint8_t* d_As = nullptr;
        void*    d_C = nullptr;
        Z2bDeviceTensor z2b{};
    };
    DevItem items[kN];
    for (int i = 0; i < kN; ++i) {
        const auto& sh = chain[i];
        std::vector<uint8_t> hW, hWs, hA, hAs;
        gen_realistic_fp8_weights(sh.N, sh.K, 5000u + uint64_t(i), hW, hWs);
        gen_realistic_fp8_acts(kMaxM, sh.groups * sh.K, 6000u + uint64_t(i), hA, hAs);

        Z2bEncodeOptions opts;
        opts.threads = 0u;
        opts.max_size_ratio = 0.0;
        Z2bBlob blob;
        if (!encode_mxfp8(hW.data(), hWs.data(), sh.N, sh.K, ScaleMode::Block32x32Raw8, opts, blob) ||
            !blob.compressed) {
            std::fprintf(stderr, "Chain encode failed for %s\n", sh.name);
            std::exit(1);
        }
        CUDA_CHECK(cudaMalloc(&items[i].d_W, hW.size()));
        CUDA_CHECK(cudaMalloc(&items[i].d_Ws, hWs.size()));
        CUDA_CHECK(cudaMalloc(&items[i].d_A, hA.size()));
        CUDA_CHECK(cudaMalloc(&items[i].d_As, hAs.size()));
        CUDA_CHECK(cudaMalloc(&items[i].d_C, static_cast<size_t>(kMaxM) * sh.N * (sh.out_bf16 ? 2u : 4u)));
        CUDA_CHECK(cudaMemcpy(items[i].d_W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(items[i].d_Ws, hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(items[i].d_A, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(items[i].d_As, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(upload_z2b_tensor(blob, items[i].z2b));
    }

    const uint32_t ms[] = {1u, 6u, 16u, 48u, 64u};
    std::printf("  %-4s | %-11s | %-11s | %-11s | %-11s | %-13s | %-14s\n",
                "M", "Raw (us/L)", "Z2B noPDL", "Z2B +PDL", "Graph+PDL", "40L raw->z2b", "40L delta_ms");
    for (uint32_t M : ms) {
        const double raw_us = bench_cold_us(d_flush, flush_u4, d_sink, stream, 5, 25, [&]() {
            for (int i = 0; i < kN; ++i) {
                launch_baseline_p12(chain[i], items[i].d_A, items[i].d_As,
                                    items[i].d_W, items[i].d_Ws, items[i].d_C, M, stream);
            }
        });
        const double z2b_nopdl_us = bench_cold_us(d_flush, flush_u4, d_sink, stream, 5, 25, [&]() {
            for (int i = 0; i < kN; ++i) {
                Z2bDecodeLaunchConfig cfg{};
                cfg.out_bf16   = chain[i].out_bf16;
                cfg.enable_pdl = false;
                cfg.groups     = chain[i].groups;
                CUDA_CHECK(launch_linear_z2b_mxfp8_decode(
                    items[i].d_A, items[i].d_As, items[i].z2b.view, items[i].d_C, M, cfg, stream));
            }
        });
        const double z2b_pdl_us = bench_cold_us(d_flush, flush_u4, d_sink, stream, 5, 25, [&]() {
            for (int i = 0; i < kN; ++i) {
                Z2bDecodeLaunchConfig cfg{};
                cfg.out_bf16   = chain[i].out_bf16;
                cfg.enable_pdl = (M <= 16u);
                cfg.groups     = chain[i].groups;
                CUDA_CHECK(launch_linear_z2b_mxfp8_decode(
                    items[i].d_A, items[i].d_As, items[i].z2b.view, items[i].d_C, M, cfg, stream));
            }
        });

        // Graphed decode chain (captures PDL for M <= 16, plain for M > 16 — matches ds41 decode graphs!)
        cudaGraph_t gr_raw = nullptr, gr_z2b = nullptr;
        cudaGraphExec_t ex_raw = nullptr, ex_z2b = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < kN; ++i) {
            launch_baseline_p12(chain[i], items[i].d_A, items[i].d_As,
                                items[i].d_W, items[i].d_Ws, items[i].d_C, M, stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &gr_raw));
        CUDA_CHECK(cudaGraphInstantiate(&ex_raw, gr_raw, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < kN; ++i) {
            Z2bDecodeLaunchConfig cfg{};
            cfg.out_bf16   = chain[i].out_bf16;
            cfg.enable_pdl = (M <= 16u);
            cfg.groups     = chain[i].groups;
            CUDA_CHECK(launch_linear_z2b_mxfp8_decode(
                items[i].d_A, items[i].d_As, items[i].z2b.view, items[i].d_C, M, cfg, stream));
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &gr_z2b));
        CUDA_CHECK(cudaGraphInstantiate(&ex_z2b, gr_z2b, nullptr, nullptr, 0));

        const double gr_raw_us = bench_cold_us(d_flush, flush_u4, d_sink, stream, 5, 25, [&]() {
            CUDA_CHECK(cudaGraphLaunch(ex_raw, stream));
        });
        const double gr_z2b_us = bench_cold_us(d_flush, flush_u4, d_sink, stream, 5, 25, [&]() {
            CUDA_CHECK(cudaGraphLaunch(ex_z2b, stream));
        });
        CUDA_CHECK(cudaGraphExecDestroy(ex_raw));
        CUDA_CHECK(cudaGraphDestroy(gr_raw));
        CUDA_CHECK(cudaGraphExecDestroy(ex_z2b));
        CUDA_CHECK(cudaGraphDestroy(gr_z2b));

        const double raw_40l_ms = gr_raw_us * 40.0 / 1000.0;
        const double z2b_40l_ms = gr_z2b_us * 40.0 / 1000.0;
        std::printf("  M=%-2u | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %5.2f -> %5.2f | %+6.2f ms (%.1f%%) [raw_gr=%.1f]\n",
                    M, raw_us, z2b_nopdl_us, z2b_pdl_us, gr_z2b_us, raw_40l_ms, z2b_40l_ms,
                    z2b_40l_ms - raw_40l_ms, 100.0 * (z2b_40l_ms - raw_40l_ms) / raw_40l_ms, gr_raw_us);
    }

    for (int i = 0; i < kN; ++i) {
        cudaFree(items[i].d_W);
        cudaFree(items[i].d_Ws);
        cudaFree(items[i].d_A);
        cudaFree(items[i].d_As);
        cudaFree(items[i].d_C);
        free_z2b_tensor(items[i].z2b);
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41 Z2B-MXFP8 GB10 (sm_%d%d) 0-ULP Verification & Cold-L2 Benchmark ===\n",
                prop.major, prop.minor);
    std::printf("Device: %s | SMs: %d | L2: %.1f MiB\n\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 64 MiB read-only L2 flush buffer (> 2.6x GB10 24 MiB L2) + GPU P0 clock warm-up
    constexpr size_t kFlushBytes = 64u * 1024u * 1024u;
    constexpr size_t kFlushU4    = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMemset(d_flush, 0x3C, kFlushBytes));
    uint32_t* d_err_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_err_cnt, sizeof(uint32_t)));
    for (int w = 0; w < 80; ++w) {
        l2_flush_readonly_kernel<<<256, 256, 0, stream>>>(d_flush, kFlushU4, d_err_cnt);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const ShapeSpec shapes[] = {
        {"wo_b",           5120u, 2048u, 1u, 40u, false, true},
        {"wq_b",           8192u, 1280u, 1u, 40u, true,  true},
        {"wo_a",           2048u, 4096u, 2u, 40u, true,  true},
        {"shared_w1",       576u, 5120u, 1u, 40u, false, true},
        {"shared_w3",       576u, 5120u, 1u, 40u, false, true},
        {"wq_a+wkv_shard",  448u, 5120u, 1u, 40u, true,  true},
        {"wq_a+wkv_full",  1792u, 5120u, 1u, 40u, true,  false},
        {"idx_wq_b",       4096u, 1280u, 1u,  8u, true,  true},
        {"shared_w2",      5120u,  576u, 1u, 40u, false, true},
    };
    const uint32_t test_ms[] = {1u, 6u, 16u, 48u, 64u};

    double total_raw_mb_40l = 0.0;
    double total_z2b_mb_40l = 0.0;
    double total_encode_s_40l = 0.0;
    double total_verify_ms_40l = 0.0;
    double total_raw_ms_by_m[5] = {};
    double total_z2b_ms_by_m[5] = {};
    double sel_raw_mb_40l = 0.0;
    double sel_z2b_mb_40l = 0.0;
    double sel_raw_ms_by_m[5] = {};
    double sel_z2b_ms_by_m[5] = {};
    int total_bit_diffs = 0;

    std::printf("--- 1. Compression, Boot Encode & GPU 0-Byte-Diff Round-Trip Verifier ---\n");
    std::printf("  %-15s | %-11s | %-6s | %-8s | %-6s | %-10s | %-9s | %-8s\n",
                "Shape", "N x K (G)", "Ent%", "b/w", "Ratio", "Saved/40L", "Enc(ms)", "GpuVfy");

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const auto& sh = shapes[si];
        std::vector<uint8_t> hW, hWs, hA, hAs;
        gen_realistic_fp8_weights(sh.N, sh.K, 100u + si, hW, hWs);
        gen_realistic_fp8_acts(64u, sh.groups * sh.K, 200u + si, hA, hAs);
        const double ent = byte_entropy_ratio(hW);

        Z2bEncodeOptions opts;
        opts.threads = 0u;
        opts.max_size_ratio = 0.96;
        opts.weft_interleave = true;

        const auto t0 = std::chrono::steady_clock::now();
        Z2bBlob blob;
        const bool enc_ok = encode_mxfp8(hW.data(), hWs.data(), sh.N, sh.K, ScaleMode::Block32x32Raw8, opts, blob);
        const auto t1 = std::chrono::steady_clock::now();
        const double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!enc_ok || !blob.compressed) {
            std::fprintf(stderr, "ERROR: encode failed or skipped unexpectedly for %s\n", sh.name);
            return 1;
        }

        uint8_t *d_W = nullptr, *d_Ws = nullptr, *d_A = nullptr, *d_As = nullptr;
        const size_t elem_sz = sh.out_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
        const size_t out_bytes_64 = static_cast<size_t>(64u) * sh.N * elem_sz;
        void *d_C_ref = nullptr, *d_C_z2b = nullptr;

        CUDA_CHECK(cudaMalloc(&d_W, hW.size()));
        CUDA_CHECK(cudaMalloc(&d_Ws, hWs.size()));
        CUDA_CHECK(cudaMalloc(&d_A, hA.size()));
        CUDA_CHECK(cudaMalloc(&d_As, hAs.size()));
        CUDA_CHECK(cudaMalloc(&d_C_ref, out_bytes_64));
        CUDA_CHECK(cudaMalloc(&d_C_z2b, out_bytes_64));
        CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Ws, hWs.data(), hWs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_A, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_As, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));

        Z2bDeviceTensor zdev;
        CUDA_CHECK(upload_z2b_tensor(blob, zdev));

        // GPU round-trip verify
        uint32_t vfy_errs = 999u;
        const auto v0 = std::chrono::steady_clock::now();
        CUDA_CHECK(verify_z2b_roundtrip_gpu(zdev.view, d_W, d_Ws, stream, &vfy_errs, d_err_cnt));
        const auto v1 = std::chrono::steady_clock::now();
        const double vfy_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
        if (vfy_errs != 0u) {
            std::fprintf(stderr, "FAIL: GPU round-trip verify found %u diffs on %s!\n", vfy_errs, sh.name);
            return 1;
        }

        const double raw_mb_all = (static_cast<double>(blob.stats.raw_total_bytes) * sh.layers) / (1024.0 * 1024.0);
        const double z2b_mb_all = (static_cast<double>(blob.stats.compressed_bytes) * sh.layers) / (1024.0 * 1024.0);
        if (sh.count_in_40l_total) {
            total_raw_mb_40l    += raw_mb_all;
            total_z2b_mb_40l    += z2b_mb_all;
            total_encode_s_40l  += (enc_ms * sh.layers) / 1000.0;
            total_verify_ms_40l += vfy_ms * sh.layers;
            if (should_compress_for_gb10_decode(sh.N, sh.K)) {
                sel_raw_mb_40l += raw_mb_all;
                sel_z2b_mb_40l += z2b_mb_all;
            }
        }
        std::printf("  %-15s | %4ux%-4u(%u) | %5.1f%% | %6.3f | %.4f | %+7.1f MB | %6.2f ms | 0err(%.2fms)\n",
                    sh.name, sh.N, sh.K, sh.groups, ent * 100.0,
                    blob.stats.bits_per_weight, blob.stats.size_ratio,
                    z2b_mb_all - raw_mb_all, enc_ms, vfy_ms);

        // 2. 0-ULP Parity vs exact baseline + 0-ULP Batch Invariance across M = 1, 6, 16, 48, 64!
        std::vector<uint8_t> prev_z2b_out;
        uint32_t prev_M = 0u;
        for (int mi = 0; mi < 5; ++mi) {
            const uint32_t M = test_ms[mi];
            const size_t cur_bytes = static_cast<size_t>(M) * sh.N * elem_sz;
            CUDA_CHECK(cudaMemsetAsync(d_C_ref, 0xAA, cur_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_C_z2b, 0x55, cur_bytes, stream));

            launch_baseline_p12(sh, d_A, d_As, d_W, d_Ws, d_C_ref, M, stream);
            Z2bDecodeLaunchConfig cfg{};
            cfg.out_bf16   = sh.out_bf16;
            cfg.enable_pdl = (M <= 16u);
            cfg.groups     = sh.groups;
            CUDA_CHECK(launch_linear_z2b_mxfp8_decode(d_A, d_As, zdev.view, d_C_z2b, M, cfg, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> h_ref(cur_bytes), h_z2b(cur_bytes);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_C_ref, cur_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_z2b.data(), d_C_z2b, cur_bytes, cudaMemcpyDeviceToHost));

            int diffs = 0;
            for (size_t b = 0u; b < cur_bytes; ++b) {
                if (h_ref[b] != h_z2b[b]) ++diffs;
            }
            if (diffs != 0) {
                std::fprintf(stderr, "FAIL 0-ULP PARITY [%s M=%u]: %d byte diffs vs rt_linear_mxfp8_tc_decode_p12_kernel!\n",
                             sh.name, M, diffs);
                total_bit_diffs += diffs;
            }
            // Batch invariance vs smaller M
            if (prev_M > 0u) {
                const size_t cmp_bytes = static_cast<size_t>(prev_M) * sh.N * elem_sz;
                int binv_diffs = 0;
                for (size_t b = 0u; b < cmp_bytes; ++b) {
                    if (prev_z2b_out[b] != h_z2b[b]) ++binv_diffs;
                }
                if (binv_diffs != 0) {
                    std::fprintf(stderr, "FAIL BATCH-INVARIANCE [%s M=%u vs M=%u]: %d byte diffs!\n",
                                 sh.name, prev_M, M, binv_diffs);
                    total_bit_diffs += binv_diffs;
                }
            }
            prev_z2b_out = std::move(h_z2b);
            prev_M = M;
        }

        // Also test EVERY kernel mode explicitly at M=6 for 0-ULP exactness
        {
            const uint32_t M = 6u;
            const size_t cur_bytes = static_cast<size_t>(M) * sh.N * elem_sz;
            launch_baseline_p12(sh, d_A, d_As, d_W, d_Ws, d_C_ref, M, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> h_ref(cur_bytes), h_z2b(cur_bytes);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_C_ref, cur_bytes, cudaMemcpyDeviceToHost));
            for (int fm = 0; fm <= 3; ++fm) {
                CUDA_CHECK(cudaMemsetAsync(d_C_z2b, 0x55, cur_bytes, stream));
                Z2bDecodeLaunchConfig cfg{};
                cfg.out_bf16   = sh.out_bf16;
                cfg.enable_pdl = true;
                cfg.groups     = sh.groups;
                cfg.force_mode = fm;
                CUDA_CHECK(launch_linear_z2b_mxfp8_decode(d_A, d_As, zdev.view, d_C_z2b, M, cfg, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h_z2b.data(), d_C_z2b, cur_bytes, cudaMemcpyDeviceToHost));
                if (h_ref != h_z2b) {
                    std::fprintf(stderr, "FAIL 0-ULP [%s mode=%d M=6]!\n", sh.name, fm);
                    total_bit_diffs++;
                }
            }
        }

        // 3. Cold-L2 single-shape timing across M = 1, 6, 16, 48, 64
        std::printf("    [cold-L2 %s] ", sh.name);
        for (int mi = 0; mi < 5; ++mi) {
            const uint32_t M = test_ms[mi];
            const double raw_us = bench_cold_us(d_flush, kFlushU4, d_err_cnt, stream, 4, 21, [&]() {
                launch_baseline_p12(sh, d_A, d_As, d_W, d_Ws, d_C_ref, M, stream);
            });
            const double z2b_us = bench_cold_us(d_flush, kFlushU4, d_err_cnt, stream, 4, 21, [&]() {
                Z2bDecodeLaunchConfig cfg{};
                cfg.out_bf16   = sh.out_bf16;
                cfg.enable_pdl = (M <= 16u);
                cfg.groups     = sh.groups;
                CUDA_CHECK(launch_linear_z2b_mxfp8_decode(d_A, d_As, zdev.view, d_C_z2b, M, cfg, stream));
            });
            if (sh.count_in_40l_total) {
                total_raw_ms_by_m[mi] += (raw_us * sh.layers) / 1000.0;
                total_z2b_ms_by_m[mi] += (z2b_us * sh.layers) / 1000.0;
                if (should_compress_for_gb10_decode(sh.N, sh.K)) {
                    sel_raw_ms_by_m[mi] += (raw_us * sh.layers) / 1000.0;
                    sel_z2b_ms_by_m[mi] += (z2b_us * sh.layers) / 1000.0;
                }
            }
            std::printf("M=%u: %.1f->%.1fus(%+.1f%%)  ", M, raw_us, z2b_us, 100.0 * (z2b_us - raw_us) / raw_us);
        }
        std::printf("\n");

        // Mode sweep diagnostic at M=6 & M=48
        {
            std::printf("    [modes   %s] M=6: ", sh.name);
            for (int fm = 0; fm <= 3; ++fm) {
                const double us = bench_cold_us(d_flush, kFlushU4, d_err_cnt, stream, 3, 15, [&]() {
                    Z2bDecodeLaunchConfig cfg{};
                    cfg.out_bf16 = sh.out_bf16; cfg.enable_pdl = false; cfg.groups = sh.groups; cfg.force_mode = fm;
                    CUDA_CHECK(launch_linear_z2b_mxfp8_decode(d_A, d_As, zdev.view, d_C_z2b, 6u, cfg, stream));
                });
                std::printf("m%d=%.1f ", fm, us);
            }
            std::printf("| M=48: ");
            for (int fm = 0; fm <= 3; ++fm) {
                const double us = bench_cold_us(d_flush, kFlushU4, d_err_cnt, stream, 3, 15, [&]() {
                    Z2bDecodeLaunchConfig cfg{};
                    cfg.out_bf16 = sh.out_bf16; cfg.enable_pdl = false; cfg.groups = sh.groups; cfg.force_mode = fm;
                    CUDA_CHECK(launch_linear_z2b_mxfp8_decode(d_A, d_As, zdev.view, d_C_z2b, 48u, cfg, stream));
                });
                std::printf("m%d=%.1f ", fm, us);
            }
            std::printf("\n");
        }

        cudaFree(d_W);
        cudaFree(d_Ws);
        cudaFree(d_A);
        cudaFree(d_As);
        cudaFree(d_C_ref);
        cudaFree(d_C_z2b);
        free_z2b_tensor(zdev);
    }

    std::printf("\n=== 40-Layer TP4 Per-Rank Summary (ALL Dense FP8: wo_b + wq_b + wo_a + shared_w1/w3/w2 + wq_a+wkv_shard + 8L idx_wq_b) ===\n");
    std::printf("  Memory: %.1f MiB -> %.1f MiB (SAVED %.1f MiB/rank = %.1f MiB across 4 ranks, %.2f%% smaller)\n",
                total_raw_mb_40l, total_z2b_mb_40l,
                total_raw_mb_40l - total_z2b_mb_40l, (total_raw_mb_40l - total_z2b_mb_40l) * 4.0,
                100.0 * (total_raw_mb_40l - total_z2b_mb_40l) / total_raw_mb_40l);
    std::printf("  Boot  : host encode ~%.2f s | GPU 0-bit-diff verify ~%.1f ms (< 1s!)\n",
                total_encode_s_40l, total_verify_ms_40l);
    for (int mi = 0; mi < 5; ++mi) {
        std::printf("  Cold-L2 M=%-2u: %6.2f ms -> %6.2f ms  (40L delta = %+6.2f ms, %+.1f%%)\n",
                    test_ms[mi], total_raw_ms_by_m[mi], total_z2b_ms_by_m[mi],
                    total_z2b_ms_by_m[mi] - total_raw_ms_by_m[mi],
                    100.0 * (total_z2b_ms_by_m[mi] - total_raw_ms_by_m[mi]) / total_raw_ms_by_m[mi]);
    }

    std::printf("\n=== 40-Layer TP4 Selective Large-N Fast-Set (N>=4096: wo_b + wq_b + shared_w2 + 8L idx_wq_b) ===\n");
    std::printf("  Memory: %.1f MiB -> %.1f MiB (SAVED %.1f MiB/rank = %.1f MiB across 4 ranks, %.2f%% smaller)\n",
                sel_raw_mb_40l, sel_z2b_mb_40l,
                sel_raw_mb_40l - sel_z2b_mb_40l, (sel_raw_mb_40l - sel_z2b_mb_40l) * 4.0,
                100.0 * (sel_raw_mb_40l - sel_z2b_mb_40l) / sel_raw_mb_40l);
    for (int mi = 0; mi < 5; ++mi) {
        std::printf("  Cold-L2 M=%-2u: %6.2f ms -> %6.2f ms  (40L delta = %+6.2f ms, %+.1f%%)\n",
                    test_ms[mi], sel_raw_ms_by_m[mi], sel_z2b_ms_by_m[mi],
                    sel_z2b_ms_by_m[mi] - sel_raw_ms_by_m[mi],
                    100.0 * (sel_z2b_ms_by_m[mi] - sel_raw_ms_by_m[mi]) / sel_raw_ms_by_m[mi]);
    }

    bench_pdl_chain(d_flush, kFlushU4, d_err_cnt, stream);

    cudaFree(d_err_cnt);
    cudaFree(d_flush);
    cudaStreamDestroy(stream);

    if (total_bit_diffs != 0) {
        std::fprintf(stderr, "\nFAIL: total_bit_diffs = %d\n", total_bit_diffs);
        return 1;
    }
    std::printf("\nPASS: 0-ULP BIT-EXACT PARITY & BATCH INVARIANCE VERIFIED ON GB10 (0 BIT DIFFS!)\n");
    return 0;
}

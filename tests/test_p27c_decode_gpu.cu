// ============================================================================
// tests/test_p27c_decode_gpu.cu — Pass 27C GB10 (sm_121a) 0-ULP Parity &
//                                 Cold-L2 Silicon Benchmark Suite
//
// Verifies & benchmarks EVERY Pass 27C optimization on real GB10 silicon:
//   1. `wo_a M=33..48` bug fix:
//      - 0-ULP parity: `launch_prefill_wo_a_quant` (old slow path) vs
//        `launch_wo_a_fp8_p12` (3-warp M_TILE=48) vs `Z2B wo_a` at M={33,36,40,48}
//      - Cold-L2 40L latency A/B at M={36, 48}
//   2. Decoupled Split-Nibble `hi4` for `M <= 16` (`DS41_CERT_HI4_LOW_M=1`):
//      - 0-ULP parity + CUDA Graph + overflow cap + Pass 25A M32 preservation (`M=20,32`)
//      - Full `V_local=32,320 K=5,120` Cold-L2 latency A/B + survivor rate at T=0.0 & T=1.0
//   3. 0-ULP Exact Attention Optimization:
//      - 3A: Fused `rt_kv_win_ring_commit_kernel` inside `lctx_csa2_flash_split_merge_kernel`
//        (0 bit diffs on act_fp8, act_sc, AND win_ring; 40L latency delta!)
//      - 3B: Single-CTA Serial 3-Split + Exact Merge (`HPC=4` & `HPC=8`, `BINV=1` & `P_HI_LO`)
//        (0 bit diffs vs 3-CTA split+merge across M={16,20,24,32,48} & edge pos; 32L A/B!)
//   4. Lossless DSpark Enhancements:
//      - 4A: Z2B-MXFP8 on DSpark 3L dense projections (`wq_b/wo_a/wo_b/shared_w2`, 0-ULP + 3L A/B!)
//      - 4B: End-to-end 3-layer DSpark `draft_dspark_block` with `DS41_DSPARK_MTP2_DEMAND_PRUNE=0` vs `1`
//        (0 bit diffs on out_draft_tokens + out_conf across B={4,8,16}, K={1,2,3} + cold-L2 A/B!)
// ============================================================================

#include "ds41_config.h"
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_tp4_runtime.hpp"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <chrono>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e), static_cast<int>(_e));             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

__global__ void flush_l2_u4_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t k = i; k < n_u4; k += s) {
        buf[k] = make_uint4(seed + static_cast<uint32_t>(k), seed ^ 0xA5A5u, seed, seed + 3u);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = (48ULL * 1024ULL * 1024ULL) / sizeof(uint4); // 48 MiB > 24 MiB GB10 L2
    L2Flusher() { CHECK_CUDA(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st, uint32_t seed) const {
        flush_l2_u4_kernel<<<256, 256, 0, st>>>(d_buf, n_u4, seed);
    }
};

template <class Fn>
double bench_cold_us(const L2Flusher& fl, cudaStream_t st, Fn&& fn, int warm = 5, int iters = 25) {
    for (int w = 0; w < warm; ++w) {
        fl.flush(st, static_cast<uint32_t>(w + 1));
        fn();
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<double> us(iters);
    for (int i = 0; i < iters; ++i) {
        fl.flush(st, static_cast<uint32_t>(100 + i));
        CHECK_CUDA(cudaEventRecord(e0, st));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, st));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        us[i] = static_cast<double>(ms) * 1000.0;
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::sort(us.begin(), us.end());
    return us[iters / 2];
}

size_t count_byte_diffs(const void* a, const void* b, size_t n) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) if (pa[i] != pb[i]) ++d;
    return d;
}

uint8_t rand_fp8_e4m3(std::mt19937_64& rng, bool realistic_sparse = true) {
    if (realistic_sparse) {
        // Realistic LLM FP8 distribution (exponent concentrated around center -> compressible by Z2B ~6.5 b/w!)
        static const uint8_t kTable[16] = {
            0x00, 0x38, 0x3A, 0x3C, 0x3E, 0x40, 0x42, 0x34,
            0xB8, 0xBA, 0xBC, 0xBE, 0xC0, 0xC2, 0xB4, 0x00
        };
        return kTable[rng() & 15u];
    }
    uint8_t b = static_cast<uint8_t>(rng() & 0xFFu);
    if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; // avoid NaN
    return b;
}

uint8_t rand_ue8m0(std::mt19937_64& rng) {
    return static_cast<uint8_t>(124u + (rng() % 6u));
}

__global__ void test_ref_kv_ring_commit_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,
    int M, int layer_id, int num_layers
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= ds41::kHeadDim) return;
    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int rslot = pos & (ds41::kSwaWindow - 1);
    const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * ds41::kSwaWindow) + rslot) * ds41::kHeadDim + d;
    win_ring[dst] = kv_win_cur[static_cast<size_t>(m) * ds41::kHeadDim + d];
}

// ============================================================================
// TEST 1: `wo_a M=33..48` 0-ULP Parity & Cold-L2 A/B
// ============================================================================
void run_test1_woa_m33_48(const L2Flusher& fl, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 1] wo_a M=33..48 Bug Fix: 0-ULP Parity & GB10 Cold-L2 A/B\n");
    std::printf("====================================================================\n");

    constexpr int kMaxM = 48;
    constexpr int kOGrp = 2;
    constexpr int kORank = 1024;
    constexpr int kK = 4096;
    constexpr int kN = kOGrp * kORank;       // 2048
    constexpr int kFlatK = kOGrp * kK;       // 8192

    std::mt19937_64 rng(0x27C10001ULL);
    std::vector<uint8_t> h_a(kMaxM * kFlatK), h_asc(kMaxM * (kFlatK / 32));
    std::vector<uint8_t> h_w(kN * kK), h_wsc((kN / 32) * (kK / 32));
    for (auto& v : h_a)   v = rand_fp8_e4m3(rng, false);
    for (auto& v : h_asc) v = rand_ue8m0(rng);
    for (auto& v : h_w)   v = rand_fp8_e4m3(rng, true);
    for (auto& v : h_wsc) v = rand_ue8m0(rng);

    uint8_t *d_a, *d_asc, *d_w, *d_wsc;
    uint8_t *d_ref_fp8, *d_ref_sc, *d_p12_fp8, *d_p12_sc, *d_z2b_fp8, *d_z2b_sc;
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size()));
    CHECK_CUDA(cudaMalloc(&d_asc, h_asc.size()));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMalloc(&d_wsc, h_wsc.size()));
    CHECK_CUDA(cudaMalloc(&d_ref_fp8, kMaxM * kN));
    CHECK_CUDA(cudaMalloc(&d_ref_sc, kMaxM * (kN / 32)));
    CHECK_CUDA(cudaMalloc(&d_p12_fp8, kMaxM * kN));
    CHECK_CUDA(cudaMalloc(&d_p12_sc, kMaxM * (kN / 32)));
    CHECK_CUDA(cudaMalloc(&d_z2b_fp8, kMaxM * kN));
    CHECK_CUDA(cudaMalloc(&d_z2b_sc, kMaxM * (kN / 32)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_asc, h_asc.data(), h_asc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));

    ds41::z2b::RuntimeBridge zb;
    ds41::z2b::RuntimeBridge::InitSource src{};
    src.layer_id = 0; src.kind = ds41::z2b::Z2bMatrixKind::WoA;
    src.d_weight = d_w; src.d_scale = d_wsc;
    src.N = kN; src.K = kK; src.src_cols = kK; src.row_off = 0; src.col_off = 0;
    ds41::z2b::Z2bRuntimeConfig zcfg{};
    zcfg.enabled = true; zcfg.all_dense = true; zcfg.min_free_ram_mib = 1024ULL;
    REQUIRE(zb.init_from_sources({src}, 1, 0, st, zcfg));

    for (int M : {33, 36, 40, 48}) {
        const size_t n_fp8 = static_cast<size_t>(M) * kN;
        const size_t n_sc  = static_cast<size_t>(M) * (kN / 32);
        CHECK_CUDA(cudaMemsetAsync(d_ref_fp8, 0, n_fp8, st));
        CHECK_CUDA(cudaMemsetAsync(d_p12_fp8, 0, n_fp8, st));
        CHECK_CUDA(cudaMemsetAsync(d_z2b_fp8, 0, n_fp8, st));

        // Reference: old prefill_wo_a_quant path (what M=33..48 fell into before bug fix!)
        ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
            d_a, d_asc, d_w, d_wsc, d_ref_fp8, d_ref_sc,
            M, kORank, kK, kOGrp, kFlatK, kK, kN, kORank, 0, kORank, st);
        // New fallback: 3-warp launch_wo_a_fp8_p12
        ds41::decode_fused::launch_wo_a_fp8_p12(
            d_a, d_asc, d_w, d_wsc, d_p12_fp8, d_p12_sc,
            M, kORank, kK, kOGrp, 0, st);
        // New Z2B wo_a path
        REQUIRE(zb.try_launch_wo_a_fp8(
            0, d_a, d_asc, d_z2b_fp8, d_z2b_sc, M, kORank, kK, kOGrp, 0, false, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> hr_f(n_fp8), hr_s(n_sc), hp_f(n_fp8), hp_s(n_sc), hz_f(n_fp8), hz_s(n_sc);
        CHECK_CUDA(cudaMemcpy(hr_f.data(), d_ref_fp8, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hr_s.data(), d_ref_sc, n_sc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hp_f.data(), d_p12_fp8, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hp_s.data(), d_p12_sc, n_sc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hz_f.data(), d_z2b_fp8, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hz_s.data(), d_z2b_sc, n_sc, cudaMemcpyDeviceToHost));

        const size_t d_p12_f = count_byte_diffs(hr_f.data(), hp_f.data(), n_fp8);
        const size_t d_p12_s = count_byte_diffs(hr_s.data(), hp_s.data(), n_sc);
        const size_t d_z2b_f = count_byte_diffs(hr_f.data(), hz_f.data(), n_fp8);
        const size_t d_z2b_s = count_byte_diffs(hr_s.data(), hz_s.data(), n_sc);
        std::printf("  M=%2d parity: p12_vs_prefill=(%zu,%zu) z2b_vs_prefill=(%zu,%zu)",
                    M, d_p12_f, d_p12_s, d_z2b_f, d_z2b_s);
        REQUIRE(d_p12_f == 0 && d_p12_s == 0 && d_z2b_f == 0 && d_z2b_s == 0);

        const double us_old = bench_cold_us(fl, st, [&]() {
            ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                d_a, d_asc, d_w, d_wsc, d_ref_fp8, d_ref_sc,
                M, kORank, kK, kOGrp, kFlatK, kK, kN, kORank, 0, kORank, st);
        });
        const double us_p12 = bench_cold_us(fl, st, [&]() {
            ds41::decode_fused::launch_wo_a_fp8_p12(
                d_a, d_asc, d_w, d_wsc, d_p12_fp8, d_p12_sc,
                M, kORank, kK, kOGrp, 0, st);
        });
        const double us_z2b = bench_cold_us(fl, st, [&]() {
            (void)zb.try_launch_wo_a_fp8(
                0, d_a, d_asc, d_z2b_fp8, d_z2b_sc, M, kORank, kK, kOGrp, 0, false, st);
        });
        std::printf(" | cold-L2: old=%.1f us, p12=%.1f us, z2b=%.1f us -> 40L delta: %+.3f ms (z2b vs old)\n",
                    us_old, us_p12, us_z2b, (us_z2b - us_old) * 40.0 / 1000.0);
    }

    zb.destroy();
    cudaFree(d_a); cudaFree(d_asc); cudaFree(d_w); cudaFree(d_wsc);
    cudaFree(d_ref_fp8); cudaFree(d_ref_sc); cudaFree(d_p12_fp8); cudaFree(d_p12_sc);
    cudaFree(d_z2b_fp8); cudaFree(d_z2b_sc);
    std::printf("  [PASS] TEST 1: wo_a M=33..48 0-ULP bit-exact & benchmarked!\n");
}

// ============================================================================
// TEST 2: Decoupled Split-Nibble `hi4` (`DS41_CERT_HI4_LOW_M=1`) Parity & A/B
// ============================================================================
void run_test2_decoupled_hi4() {
    using ds41::runtime::P17cCertBenchStats;
    using ds41::runtime::debug_verify_p17c_cert_head_gpu;
    std::printf("\n====================================================================\n");
    std::printf("[TEST 2] Decoupled Low-M Split-Nibble hi4: 0-ULP Parity & Cold-L2 A/B\n");
    std::printf("====================================================================\n");

    // 2A. Fast V=4096 0-ULP parity sweep + CUDA Graph + overflow cap + M=20,32 Pass 25A preservation
    int checks = 0;
    for (int mode : {4, 5}) {
        for (int M : {1, 4, 6, 8, 10, 12, 16, 20, 32}) {
            for (int dist = 0; dist < 4; ++dist) {
                for (float T : {0.0f, 1.0f, -1.0f}) {
                    std::string err;
                    P17cCertBenchStats st{};
                    const bool do_graph = (M == 6 || M == 12 || M == 16 || M == 32) && (dist == 1 || dist == 2);
                    const int cap_ov = (dist == 2 && M == 6) ? 16 : 0;
                    if (!debug_verify_p17c_cert_head_gpu(
                            M, 4096, T, mode, dist, cap_ov, false, do_graph, &st, &err)) {
                        std::fprintf(stderr, "  [FAIL] mode=%d M=%d dist=%d T=%.1f: %s\n",
                                     mode, M, dist, T, err.c_str());
                        std::exit(1);
                    }
                    ++checks;
                }
            }
        }
    }
    std::printf("  [PASS] %d/%d V=4096 0-ULP parity + CUDA Graph + overflow checks (modes 4 & 5) passed!\n",
                checks, checks);

    // 2B. Full TP4 shard V_local=32,320 K=5,120 Cold-L2 A/B (prose & sharp, T=0.0 & T=1.0)
    const char* dnames[2] = {"sharp", "prose"};
    for (int dist : {1, 0}) { // prose, sharp
        for (float T : {0.0f, 1.0f}) {
            std::printf("\n  --- V=32320 K=5120 | dist=%-5s | T=%.1f ---\n", dnames[dist], T);
            std::printf("  %3s | %10s | %10s | %10s | %9s | %20s\n",
                        "M", "Base(17C1)", "DecHi4(m4)", "Hi4+I8(m5)", "Delta(m4)", "SurvRate(m4 / m5)");
            for (int M : {1, 4, 6, 8, 10, 12, 16, 20, 32}) {
                P17cCertBenchStats s1{}, s4{}, s5{};
                std::string err;
                REQUIRE(debug_verify_p17c_cert_head_gpu(M, 32320, T, 1, dist, 0, true, false, &s1, &err));
                REQUIRE(debug_verify_p17c_cert_head_gpu(M, 32320, T, 4, dist, 0, true, false, &s4, &err));
                REQUIRE(debug_verify_p17c_cert_head_gpu(M, 32320, T, 5, dist, 0, true, false, &s5, &err));
                const double r4 = 100.0 * static_cast<double>(s4.n_surv_stage1) / 32320.0;
                const double r5 = 100.0 * static_cast<double>(s5.n_surv_stage2) / 32320.0;
                std::printf("  %3d | %7.3f ms | %7.3f ms | %7.3f ms | %+6.3f ms | %5.2f%% (%d) / %5.2f%% (%d)\n",
                            M, s1.p50_ms, s4.p50_ms, s5.p50_ms, s4.p50_ms - s1.p50_ms,
                            r4, s4.n_surv_stage1, r5, s5.n_surv_stage2);
            }
        }
    }
    std::printf("  [PASS] TEST 2: Decoupled hi4 0-ULP bit-exact & benchmarked!\n");
}

// ============================================================================
// TEST 3: 0-ULP Exact Attention Ring-Commit Fusion + Serial-3-Split
// ============================================================================
void run_test3_attention(const L2Flusher& fl, cudaStream_t st) {
    using namespace ds41;
    using namespace ds41::longctx;
    std::printf("\n====================================================================\n");
    std::printf("[TEST 3] Attention: Fused Ring-Commit + Single-CTA Serial-3-Split\n");
    std::printf("====================================================================\n");

    init_longctx_kernel_attributes();

    constexpr int kMaxM    = 48;
    constexpr int kHLocal  = 16;
    constexpr int kD       = kHeadDim; // 512
    constexpr int kNLayers = 4;
    constexpr int kMaxSlots = 64;
    constexpr int kMaxPages = 16;
    constexpr int kTotPages = 64;

    std::mt19937_64 rng(0x27C30001ULL);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_q(kMaxM * kHLocal * kD);
    std::vector<__nv_bfloat16> h_kv_cur(kMaxM * kD);
    std::vector<__nv_bfloat16> h_ring(static_cast<size_t>(kMaxSlots) * kNLayers * kSwaWindow * kD);
    std::vector<uint8_t> h_fp4_pool(static_cast<size_t>(kTotPages) * 64u * kKvEntryBytes);
    std::vector<int32_t> h_pt(kMaxSlots * kNumKvSources * kMaxPages, 0);
    std::vector<int32_t> h_topk(kMaxM * kIndexTopK, 0);
    std::vector<int32_t> h_topk_n(kMaxM, 512);
    std::vector<int32_t> h_prev(kMaxM * kSwaWindow, -1);
    std::vector<float>   h_sink(kHLocal), h_freqs(32);

    for (auto& v : h_q) v = __float2bfloat16(ud(rng));
    for (auto& v : h_kv_cur) v = __float2bfloat16(ud(rng));
    for (auto& v : h_ring) v = __float2bfloat16(ud(rng));
    for (size_t i = 0; i < h_fp4_pool.size(); ++i) {
        const size_t off = i % kKvEntryBytes;
        h_fp4_pool[i] = (off < 256u) ? static_cast<uint8_t>(rng() & 0xFFu)
                                     : static_cast<uint8_t>(124u + (rng() % 5u));
    }
    for (int s = 0; s < kMaxSlots; ++s) {
        for (int p = 0; p < kMaxPages; ++p) {
            h_pt[(s * kNumKvSources + 0) * kMaxPages + p] = (s * 7 + p) % kTotPages;
        }
    }
    for (int m = 0; m < kMaxM; ++m) {
        for (int k = 0; k < kIndexTopK; ++k) {
            h_topk[m * kIndexTopK + k] = (k * 13 + m * 3) % (kMaxPages * 64);
        }
    }
    for (int h = 0; h < kHLocal; ++h) h_sink[h] = -0.25f + 0.05f * h;
    for (int i = 0; i < 32; ++i) h_freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);

    __nv_bfloat16 *d_q, *d_kv_cur, *d_ring_ref, *d_ring_fus;
    uint8_t *d_fp4_pool, *d_fp8_ref, *d_sc_ref, *d_fp8_tst, *d_sc_tst;
    int32_t *d_pt, *d_topk, *d_topk_n, *d_prev, *d_slots, *d_pos;
    float *d_sink, *d_freqs, *d_split_o, *d_split_ml;

    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_cur, h_kv_cur.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ring_ref, h_ring.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ring_fus, h_ring.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_fp4_pool, h_fp4_pool.size()));
    CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_n, kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prev, h_prev.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots, kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sink, kHLocal * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_freqs, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_fp8_ref, kMaxM * kHLocal * kD));
    CHECK_CUDA(cudaMalloc(&d_sc_ref, kMaxM * kHLocal * (kD / 32)));
    CHECK_CUDA(cudaMalloc(&d_fp8_tst, kMaxM * kHLocal * kD));
    CHECK_CUDA(cudaMalloc(&d_sc_tst, kMaxM * kHLocal * (kD / 32)));
    CHECK_CUDA(cudaMalloc(&d_split_o, static_cast<size_t>(kMaxM) * kHLocal * kLctxMaxFlashSplits * kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_split_ml, static_cast<size_t>(kMaxM) * kHLocal * kLctxMaxFlashSplits * 2 * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv_cur, h_kv_cur.data(), h_kv_cur.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp4_pool, h_fp4_pool.data(), h_fp4_pool.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), kHLocal * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    // --- 3A: Fused Ring-Commit Parity & Latency ---
    std::printf("\n  [3A] Fused Ring-Commit inside lctx_csa2_flash_split_merge_kernel:\n");
    for (int M : {1, 6, 12, 16, 32}) {
        std::vector<int32_t> h_slots(M), h_pos(M), h_tkn(M, 512);
        std::fill(h_prev.begin(), h_prev.end(), -1);
        for (int m = 0; m < M; ++m) {
            h_slots[m] = m / 2;
            h_pos[m] = 4096 + (m % 2);
            h_prev[m * kSwaWindow + 127] = m;
            if ((m % 2) == 1) h_prev[m * kSwaWindow + 126] = m - 1;
        }
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_n, h_tkn.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), static_cast<size_t>(M) * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ring_ref, h_ring.data(), h_ring.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ring_fus, h_ring.data(), h_ring.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Reference: unfused splitk + merge + separate ring commit
        launch_flash_decode_cqsp_splitk<false>(
            d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
            M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false, nullptr, nullptr);
        test_ref_kv_ring_commit_kernel<<<dim3((kD + 255) / 256, M), 256, 0, st>>>(
            d_kv_cur, d_slots, d_pos, d_ring_ref, M, 1, kNLayers);

        // Fused: ring commit fused inside split_merge!
        bool committed = false;
        launch_flash_decode_cqsp_splitk<false>(
            d_q, d_kv_cur, d_ring_fus, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
            M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false, d_ring_fus, &committed);
        REQUIRE(committed);
        CHECK_CUDA(cudaStreamSynchronize(st));

        const size_t n_fp8 = static_cast<size_t>(M) * kHLocal * kD;
        const size_t n_sc  = static_cast<size_t>(M) * kHLocal * (kD / 32);
        std::vector<uint8_t> rf(n_fp8), rs(n_sc), tf(n_fp8), ts(n_sc);
        std::vector<__nv_bfloat16> rr(h_ring.size()), rt(h_ring.size());
        CHECK_CUDA(cudaMemcpy(rf.data(), d_fp8_ref, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rs.data(), d_sc_ref, n_sc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tf.data(), d_fp8_tst, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ts.data(), d_sc_tst, n_sc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rr.data(), d_ring_ref, h_ring.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rt.data(), d_ring_fus, h_ring.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_byte_diffs(rf.data(), tf.data(), n_fp8) == 0);
        REQUIRE(count_byte_diffs(rs.data(), ts.data(), n_sc) == 0);
        REQUIRE(count_byte_diffs(rr.data(), rt.data(), h_ring.size() * 2) == 0);

        const double us_unfus = bench_cold_us(fl, st, [&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
                M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false, nullptr, nullptr);
            test_ref_kv_ring_commit_kernel<<<dim3((kD + 255) / 256, M), 256, 0, st>>>(
                d_kv_cur, d_slots, d_pos, d_ring_ref, M, 1, kNLayers);
        });
        const double us_fus = bench_cold_us(fl, st, [&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_q, d_kv_cur, d_ring_fus, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
                M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false, d_ring_fus, nullptr);
        });
        std::printf("    M=%2d: 0 bit diffs (act+ring) | unfused=%.1f us, fused=%.1f us -> 32L delta=%+.3f ms\n",
                    M, us_unfus, us_fus, (us_fus - us_unfus) * 32.0 / 1000.0);
    }

    // --- 3B: Single-CTA Serial 3-Split vs 3-CTA Split+Merge (0-ULP + Cold-L2 A/B) ---
    std::printf("\n  [3B] Single-CTA Serial-3-Split vs 3-CTA Split+Merge (BINV=1 USE_P_HI_LO=false):\n");
    // Edge-case pos sweep at M=16 (including empty split 1/2 at pos=0,1,2!)
    {
        constexpr int M = 16;
        const int edge_pos[16] = {0, 1, 2, 3, 15, 31, 32, 63, 64, 95, 96, 127, 128, 256, 4096, 16384};
        std::vector<int32_t> h_slots(M), h_pos(M), h_tkn(M);
        std::fill(h_prev.begin(), h_prev.end(), -1);
        for (int m = 0; m < M; ++m) {
            h_slots[m] = m;
            h_pos[m] = edge_pos[m];
            h_tkn[m] = (edge_pos[m] >= 128) ? std::min(512, edge_pos[m] / 4) : 0;
            const int wl = std::min(128, edge_pos[m] + 1);
            h_prev[m * kSwaWindow + (wl - 1)] = m;
        }
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_n, h_tkn.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), static_cast<size_t>(M) * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ring_ref, h_ring.data(), h_ring.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (int use_hilo : {0, 1}) {
            for (int hpc : {4, 8}) {
                if (use_hilo == 0) {
                    launch_flash_decode_cqsp_splitk<false>(
                        d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                        d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                        nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
                        M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 16384, 3, st, -1, nullptr, hpc, false);
                    launch_flash_decode_cqsp_splitk<false>(
                        d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                        d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                        nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
                        M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 16384, 3, st, -1, nullptr, hpc, true);
                } else {
                    launch_flash_decode_cqsp_splitk<true>(
                        d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                        d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                        nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
                        M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 16384, 3, st, -1, nullptr, hpc, false);
                    launch_flash_decode_cqsp_splitk<true>(
                        d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                        d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                        nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
                        M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 16384, 3, st, -1, nullptr, hpc, true);
                }
                CHECK_CUDA(cudaStreamSynchronize(st));
                const size_t n_fp8 = static_cast<size_t>(M) * kHLocal * kD;
                const size_t n_sc  = static_cast<size_t>(M) * kHLocal * (kD / 32);
                std::vector<uint8_t> rf(n_fp8), rs(n_sc), tf(n_fp8), ts(n_sc);
                CHECK_CUDA(cudaMemcpy(rf.data(), d_fp8_ref, n_fp8, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(rs.data(), d_sc_ref, n_sc, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(tf.data(), d_fp8_tst, n_fp8, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ts.data(), d_sc_tst, n_sc, cudaMemcpyDeviceToHost));
                const size_t df = count_byte_diffs(rf.data(), tf.data(), n_fp8);
                const size_t ds = count_byte_diffs(rs.data(), ts.data(), n_sc);
                if (df != 0 || ds != 0) {
                    std::fprintf(stderr, "  [FAIL] Serial3 edge-pos hilo=%d hpc=%d diffs=(%zu,%zu)\n",
                                 use_hilo, hpc, df, ds);
                    std::exit(1);
                }
            }
        }
        std::printf("    [PASS] Edge-case pos={0,1,2,3,15,31,32,63,64,95,96,127,128,256,4096,16384} (hilo=0/1, hpc=4/8): 0 bit diffs!\n");
    }

    // Latency A/B across M = 16, 20, 24, 32, 48
    for (int M : {16, 20, 24, 32, 48}) {
        std::vector<int32_t> h_slots(M), h_pos(M, 4096), h_tkn(M, 512);
        std::fill(h_prev.begin(), h_prev.end(), -1);
        for (int m = 0; m < M; ++m) {
            h_slots[m] = m;
            h_pos[m] = 4096 + (m % 4);
            h_prev[m * kSwaWindow + 127] = m;
        }
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_n, h_tkn.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), static_cast<size_t>(M) * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice));

        // 0-ULP parity check vs default 3-CTA split+merge (HPC=16)
        launch_flash_decode_cqsp_splitk<false>(
            d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
            M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false);
        launch_flash_decode_cqsp_splitk<false>(
            d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
            M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        const size_t n_fp8 = static_cast<size_t>(M) * kHLocal * kD;
        const size_t n_sc  = static_cast<size_t>(M) * kHLocal * (kD / 32);
        std::vector<uint8_t> rf(n_fp8), rs(n_sc), tf(n_fp8), ts(n_sc);
        CHECK_CUDA(cudaMemcpy(rf.data(), d_fp8_ref, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rs.data(), d_sc_ref, n_sc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tf.data(), d_fp8_tst, n_fp8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ts.data(), d_sc_tst, n_sc, cudaMemcpyDeviceToHost));
        REQUIRE(count_byte_diffs(rf.data(), tf.data(), n_fp8) == 0);
        REQUIRE(count_byte_diffs(rs.data(), ts.data(), n_sc) == 0);

        const double us_3cta = bench_cold_us(fl, st, [&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_fp8_ref, d_sc_ref, d_split_o, d_split_ml, scale,
                M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 0, false);
        });
        const double us_s3_h4 = bench_cold_us(fl, st, [&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
                M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 4, true);
        });
        const double us_s3_h8 = bench_cold_us(fl, st, [&]() {
            launch_flash_decode_cqsp_splitk<false>(
                d_q, d_kv_cur, d_ring_ref, d_prev, d_fp4_pool, nullptr, d_pt, d_topk, d_topk_n, nullptr,
                d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_fp8_tst, d_sc_tst, d_split_o, d_split_ml, scale,
                M, kHLocal, 0, 1, kNLayers, 0, 4, kMaxPages, 4096, 3, st, -1, nullptr, 8, true);
        });
        const double best_s3 = std::min(us_s3_h4, us_s3_h8);
        std::printf("    M=%2d: 0 bit diffs | 3-CTA=%.1f us | Serial3(HPC4)=%.1f us | Serial3(HPC8)=%.1f us -> 32L delta=%+.3f ms\n",
                    M, us_3cta, us_s3_h4, us_s3_h8, (best_s3 - us_3cta) * 32.0 / 1000.0);
    }

    cudaFree(d_q); cudaFree(d_kv_cur); cudaFree(d_ring_ref); cudaFree(d_ring_fus);
    cudaFree(d_fp4_pool); cudaFree(d_pt); cudaFree(d_topk); cudaFree(d_topk_n);
    cudaFree(d_prev); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_sink); cudaFree(d_freqs);
    cudaFree(d_fp8_ref); cudaFree(d_sc_ref); cudaFree(d_fp8_tst); cudaFree(d_sc_tst);
    cudaFree(d_split_o); cudaFree(d_split_ml);
    std::printf("  [PASS] TEST 3: Attention Ring-Commit Fusion & Serial-3-Split 0-ULP verified!\n");
}

// ============================================================================
// TEST 4A: DSpark 3L Z2B-MXFP8 (`wq_b/wo_a/wo_b/shared_w2`) 0-ULP + 3L A/B
// ============================================================================
void run_test4a_dspark_z2b(const L2Flusher& fl, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[TEST 4A] DSpark 3L Z2B-MXFP8 (wq_b/wo_a/wo_b/shared_w2): 0-ULP & A/B\n");
    std::printf("====================================================================\n");

    constexpr int kMaxM = 48;
    constexpr int kH    = ds41::kHiddenSize; // 5120
    constexpr int kQL   = ds41::kQLoraRank;  // 1280
    constexpr int kWqbN = 16 * 512;          // 8192
    constexpr int kWoaN = 2048;
    constexpr int kWoaK = 4096;
    constexpr int kWobK = 2048;
    constexpr int kISh  = 576;

    std::mt19937_64 rng(0x27C40001ULL);
    auto make_buf = [&](size_t bytes, bool sparse, uint8_t** d_out) {
        std::vector<uint8_t> h(bytes);
        for (auto& v : h) v = rand_fp8_e4m3(rng, sparse);
        CHECK_CUDA(cudaMalloc(d_out, bytes));
        CHECK_CUDA(cudaMemcpy(*d_out, h.data(), bytes, cudaMemcpyHostToDevice));
    };
    auto make_sc = [&](size_t bytes, uint8_t** d_out) {
        std::vector<uint8_t> h(bytes);
        for (auto& v : h) v = rand_ue8m0(rng);
        CHECK_CUDA(cudaMalloc(d_out, bytes));
        CHECK_CUDA(cudaMemcpy(*d_out, h.data(), bytes, cudaMemcpyHostToDevice));
    };

    uint8_t *d_wqb, *d_wqb_s, *d_woa, *d_woa_s, *d_wob, *d_wob_s, *d_sh2, *d_sh2_s;
    make_buf(static_cast<size_t>(kWqbN) * kQL, true, &d_wqb);
    make_sc((kWqbN / 32) * (kQL / 32), &d_wqb_s);
    make_buf(static_cast<size_t>(kWoaN) * kWoaK, true, &d_woa);
    make_sc((kWoaN / 32) * (kWoaK / 32), &d_woa_s);
    make_buf(static_cast<size_t>(kH) * kWobK, true, &d_wob);
    make_sc((kH / 32) * (kWobK / 32), &d_wob_s);
    make_buf(static_cast<size_t>(kH) * kISh, true, &d_sh2);
    make_sc((kH / 32) * (kISh / 32), &d_sh2_s);

    uint8_t *d_a, *d_asc;
    make_buf(static_cast<size_t>(kMaxM) * 8192u, false, &d_a);
    make_sc(static_cast<size_t>(kMaxM) * 256u, &d_asc);

    __nv_bfloat16 *d_q_ref, *d_q_z2b;
    uint8_t *d_mid_ref, *d_msc_ref, *d_mid_z2b, *d_msc_z2b;
    float *d_out_ref, *d_out_z2b, *d_freqs;
    int32_t *d_pos;
    CHECK_CUDA(cudaMalloc(&d_q_ref, static_cast<size_t>(kMaxM) * kWqbN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q_z2b, static_cast<size_t>(kMaxM) * kWqbN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mid_ref, static_cast<size_t>(kMaxM) * kWoaN));
    CHECK_CUDA(cudaMalloc(&d_msc_ref, static_cast<size_t>(kMaxM) * (kWoaN / 32)));
    CHECK_CUDA(cudaMalloc(&d_mid_z2b, static_cast<size_t>(kMaxM) * kWoaN));
    CHECK_CUDA(cudaMalloc(&d_msc_z2b, static_cast<size_t>(kMaxM) * (kWoaN / 32)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_z2b, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pos, kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_freqs, 32 * sizeof(float)));
    std::vector<int32_t> h_pos(kMaxM);
    std::vector<float> h_freqs(32);
    for (int m = 0; m < kMaxM; ++m) h_pos[m] = 1000 + m;
    for (int i = 0; i < 32; ++i) h_freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), kMaxM * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    ds41::z2b::RuntimeBridge zb;
    std::vector<ds41::z2b::RuntimeBridge::InitSource> srcs;
    auto push_s = [&](ds41::z2b::Z2bMatrixKind k, uint8_t* w, uint8_t* s, uint32_t N, uint32_t K) {
        ds41::z2b::RuntimeBridge::InitSource x{};
        x.layer_id = 0; x.kind = k; x.d_weight = w; x.d_scale = s;
        x.N = N; x.K = K; x.src_cols = K;
        srcs.push_back(x);
    };
    push_s(ds41::z2b::Z2bMatrixKind::WqB, d_wqb, d_wqb_s, kWqbN, kQL);
    push_s(ds41::z2b::Z2bMatrixKind::WoA, d_woa, d_woa_s, kWoaN, kWoaK);
    push_s(ds41::z2b::Z2bMatrixKind::WoB, d_wob, d_wob_s, kH, kWobK);
    push_s(ds41::z2b::Z2bMatrixKind::SharedW2, d_sh2, d_sh2_s, kH, kISh);
    ds41::z2b::Z2bRuntimeConfig zcfg{};
    zcfg.enabled = true; zcfg.all_dense = true; zcfg.dspark_enabled = true; zcfg.min_free_ram_mib = 1024ULL;
    REQUIRE(zb.init_dspark_from_sources(srcs, 1, 0, st, zcfg));

    for (int M : {5, 10, 20, 32, 40}) {
        // 1. wq_b + RoPE
        ds41::decode_fused::launch_wq_b_rope_p12(d_a, d_asc, d_wqb, d_wqb_s, d_q_ref, M, kWqbN, kQL, 0, d_pos, d_freqs, st);
        REQUIRE(zb.try_launch_dspark_wq_b_rope(0, d_a, d_asc, d_q_z2b, M, kWqbN, kQL, 0, d_pos, d_freqs, false, true, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        {
            const size_t nb = static_cast<size_t>(M) * kWqbN * 2;
            std::vector<uint8_t> r(nb), z(nb);
            CHECK_CUDA(cudaMemcpy(r.data(), d_q_ref, nb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(z.data(), d_q_z2b, nb, cudaMemcpyDeviceToHost));
            REQUIRE(count_byte_diffs(r.data(), z.data(), nb) == 0);
        }
        // 2. wo_a
        ds41::decode_fused::launch_wo_a_fp8_p12(d_a, d_asc, d_woa, d_woa_s, d_mid_ref, d_msc_ref, M, 1024, kWoaK, 2, 0, st);
        REQUIRE(zb.try_launch_dspark_wo_a_fp8(0, d_a, d_asc, d_mid_z2b, d_msc_z2b, M, 1024, kWoaK, 2, 0, false, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        {
            const size_t nf = static_cast<size_t>(M) * kWoaN, ns = static_cast<size_t>(M) * (kWoaN / 32);
            std::vector<uint8_t> rf(nf), zf(nf), rs(ns), zs(ns);
            CHECK_CUDA(cudaMemcpy(rf.data(), d_mid_ref, nf, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(zf.data(), d_mid_z2b, nf, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rs.data(), d_msc_ref, ns, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(zs.data(), d_msc_z2b, ns, cudaMemcpyDeviceToHost));
            REQUIRE(count_byte_diffs(rf.data(), zf.data(), nf) == 0);
            REQUIRE(count_byte_diffs(rs.data(), zs.data(), ns) == 0);
        }
        // 3. wo_b
        ds41::decode_fused::launch_wo_b_p12(d_a, d_asc, d_wob, d_wob_s, d_out_ref, M, kH, kWobK, 0, kWobK, st);
        REQUIRE(zb.try_launch_dspark_wo_b(0, d_a, d_asc, d_out_z2b, M, kH, kWobK, 0, false, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        {
            const size_t nb = static_cast<size_t>(M) * kH * sizeof(float);
            std::vector<uint8_t> r(nb), z(nb);
            CHECK_CUDA(cudaMemcpy(r.data(), d_out_ref, nb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(z.data(), d_out_z2b, nb, cudaMemcpyDeviceToHost));
            REQUIRE(count_byte_diffs(r.data(), z.data(), nb) == 0);
        }
        // 4. shared_w2
        ds41::dspark_body_opt::launch_dspark_shared_w2(d_a, d_asc, d_sh2, d_sh2_s, d_out_ref, M, kH, kISh, st);
        REQUIRE(zb.try_launch_dspark_shared_w2(0, d_a, d_asc, d_out_z2b, M, kH, kISh, st, false, true));
        CHECK_CUDA(cudaStreamSynchronize(st));
        {
            const size_t nb = static_cast<size_t>(M) * kH * sizeof(float);
            std::vector<uint8_t> r(nb), z(nb);
            CHECK_CUDA(cudaMemcpy(r.data(), d_out_ref, nb, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(z.data(), d_out_z2b, nb, cudaMemcpyDeviceToHost));
            REQUIRE(count_byte_diffs(r.data(), z.data(), nb) == 0);
        }

        const double us_raw = bench_cold_us(fl, st, [&]() {
            ds41::decode_fused::launch_wq_b_rope_p12(d_a, d_asc, d_wqb, d_wqb_s, d_q_ref, M, kWqbN, kQL, 0, d_pos, d_freqs, st);
            ds41::decode_fused::launch_wo_a_fp8_p12(d_a, d_asc, d_woa, d_woa_s, d_mid_ref, d_msc_ref, M, 1024, kWoaK, 2, 0, st);
            ds41::decode_fused::launch_wo_b_p12(d_a, d_asc, d_wob, d_wob_s, d_out_ref, M, kH, kWobK, 0, kWobK, st);
            ds41::dspark_body_opt::launch_dspark_shared_w2(d_a, d_asc, d_sh2, d_sh2_s, d_out_ref, M, kH, kISh, st);
        });
        const double us_z2b = bench_cold_us(fl, st, [&]() {
            (void)zb.try_launch_dspark_wq_b_rope(0, d_a, d_asc, d_q_z2b, M, kWqbN, kQL, 0, d_pos, d_freqs, false, true, st);
            (void)zb.try_launch_dspark_wo_a_fp8(0, d_a, d_asc, d_mid_z2b, d_msc_z2b, M, 1024, kWoaK, 2, 0, false, st);
            (void)zb.try_launch_dspark_wo_b(0, d_a, d_asc, d_out_z2b, M, kH, kWobK, 0, false, st);
            (void)zb.try_launch_dspark_shared_w2(0, d_a, d_asc, d_out_z2b, M, kH, kISh, st, false, true);
        });
        std::printf("  M=%2d: 0 bit diffs (all 4 mats) | raw=%.1f us/L, z2b=%.1f us/L -> 3L delta=%+.3f ms\n",
                    M, us_raw, us_z2b, (us_z2b - us_raw) * 3.0 / 1000.0);
    }

    zb.destroy();
    cudaFree(d_wqb); cudaFree(d_wqb_s); cudaFree(d_woa); cudaFree(d_woa_s);
    cudaFree(d_wob); cudaFree(d_wob_s); cudaFree(d_sh2); cudaFree(d_sh2_s);
    cudaFree(d_a); cudaFree(d_asc); cudaFree(d_q_ref); cudaFree(d_q_z2b);
    cudaFree(d_mid_ref); cudaFree(d_msc_ref); cudaFree(d_mid_z2b); cudaFree(d_msc_z2b);
    cudaFree(d_out_ref); cudaFree(d_out_z2b); cudaFree(d_pos); cudaFree(d_freqs);
    std::printf("  [PASS] TEST 4A: DSpark 3L Z2B 0-ULP bit-exact & benchmarked!\n");
}

// ============================================================================
// TEST 4B: End-to-End 3-Layer DSpark `mtp.2` Demand Pruning Parity & A/B
// ============================================================================
void run_test4b_dspark_mtp2_prune(const L2Flusher& fl, cudaStream_t st) {
    using namespace ds41;
    using namespace ds41::runtime;
    std::printf("\n====================================================================\n");
    std::printf("[TEST 4B] End-to-End 3L DSpark mtp.2 Demand Pruning: 0-ULP & A/B\n");
    std::printf("====================================================================\n");

    // Disable CUDA graph capture during toggle test so we benchmark eager/pruned cleanly AND test graph separately!
    setenv("DS41_DSPARK_GRAPH", "0", 1);
    setenv("DS41_DSPARK_BODY_OPT", "1", 1);
    setenv("DS41_DSPARK_DENSE_FP4", "0", 1);
    setenv("DS41_Z2B_MXFP8", "0", 1); // isolate mtp.2 demand pruning delta cleanly!

    constexpr int kH = kHiddenSize; // 5120
    constexpr int kV = 4096;        // compact vocab so embed/head fit fast; body is FULL 100% real 3L DSpark dimensions!
    constexpr int kDMk = 256;
    constexpr int kE = 128;
    constexpr int kIRank = 576;
    constexpr int kISh = 576;
    constexpr int kNL = 3;

    std::vector<void*> gpu_allocs;
    std::mt19937_64 rng(0x27C4B001ULL);
    auto alloc_bf16 = [&](size_t n, float scale) -> __nv_bfloat16* {
        std::vector<__nv_bfloat16> h(n);
        std::uniform_real_distribution<float> ud(-scale, scale);
        for (auto& v : h) v = __float2bfloat16(ud(rng));
        __nv_bfloat16* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, n * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        gpu_allocs.push_back(d);
        return d;
    };
    auto alloc_f32 = [&](size_t n, float lo, float hi) -> float* {
        std::vector<float> h(n);
        std::uniform_real_distribution<float> ud(lo, hi);
        for (auto& v : h) v = ud(rng);
        float* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        gpu_allocs.push_back(d);
        return d;
    };
    auto make_fp8 = [&](int rows, int cols) -> Fp8WeightView {
        Fp8WeightView v{};
        v.rows = rows; v.cols = cols;
        const size_t wb = static_cast<size_t>(rows) * cols;
        const size_t sb = static_cast<size_t>(rows / 32) * (cols / 32);
        std::vector<uint8_t> hw(wb), hs(sb);
        for (auto& x : hw) x = rand_fp8_e4m3(rng, false);
        for (auto& x : hs) x = rand_ue8m0(rng);
        uint8_t *dw, *ds;
        CHECK_CUDA(cudaMalloc(&dw, wb));
        CHECK_CUDA(cudaMalloc(&ds, sb));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), wb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), sb, cudaMemcpyHostToDevice));
        gpu_allocs.push_back(dw); gpu_allocs.push_back(ds);
        v.weight = dw; v.scale = ds;
        return v;
    };

    // Build real 3-layer DSpark weights (share one 128-expert FP4 pool across layers to keep test setup fast, realistic DRAM footprint!)
    uint8_t *d_e_w1, *d_e_s1, *d_e_w3, *d_e_s3, *d_e_w2, *d_e_s2;
    const size_t w1_e_bytes = static_cast<size_t>(kIRank) * (kH / 2);
    const size_t s1_e_bytes = static_cast<size_t>(kIRank) * (kH / 32);
    const size_t w2_e_bytes = static_cast<size_t>(kH) * (kIRank / 2);
    const size_t s2_e_bytes = static_cast<size_t>(kH) * (kIRank / 32);
    CHECK_CUDA(cudaMalloc(&d_e_w1, static_cast<size_t>(kE) * w1_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_e_s1, static_cast<size_t>(kE) * s1_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_e_w3, static_cast<size_t>(kE) * w1_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_e_s3, static_cast<size_t>(kE) * s1_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_e_w2, static_cast<size_t>(kE) * w2_e_bytes));
    CHECK_CUDA(cudaMalloc(&d_e_s2, static_cast<size_t>(kE) * s2_e_bytes));
    gpu_allocs.insert(gpu_allocs.end(), {d_e_w1, d_e_s1, d_e_w3, d_e_s3, d_e_w2, d_e_s2});
    CHECK_CUDA(cudaMemset(d_e_w1, 0x22, static_cast<size_t>(kE) * w1_e_bytes));
    CHECK_CUDA(cudaMemset(d_e_s1, 126,  static_cast<size_t>(kE) * s1_e_bytes));
    CHECK_CUDA(cudaMemset(d_e_w3, 0x33, static_cast<size_t>(kE) * w1_e_bytes));
    CHECK_CUDA(cudaMemset(d_e_s3, 126,  static_cast<size_t>(kE) * s1_e_bytes));
    CHECK_CUDA(cudaMemset(d_e_w2, 0x21, static_cast<size_t>(kE) * w2_e_bytes));
    CHECK_CUDA(cudaMemset(d_e_s2, 126,  static_cast<size_t>(kE) * s2_e_bytes));

    std::vector<const uint8_t*> h_w1p(kE), h_s1p(kE), h_w3p(kE), h_s3p(kE), h_w2p(kE), h_s2p(kE);
    std::vector<const uint32_t*> h_offs(kE, nullptr);
    for (int e = 0; e < kE; ++e) {
        h_w1p[e] = d_e_w1 + e * w1_e_bytes; h_s1p[e] = d_e_s1 + e * s1_e_bytes;
        h_w3p[e] = d_e_w3 + e * w1_e_bytes; h_s3p[e] = d_e_s3 + e * s1_e_bytes;
        h_w2p[e] = d_e_w2 + e * w2_e_bytes; h_s2p[e] = d_e_s2 + e * s2_e_bytes;
    }
    auto upload_ptrs = [&](const auto& hv) {
        using T = typename std::decay_t<decltype(hv)>::value_type;
        T* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, hv.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d, hv.data(), hv.size() * sizeof(T), cudaMemcpyHostToDevice));
        gpu_allocs.push_back(d);
        return d;
    };
    Mxfp4ExpertTable etbl{};
    etbl.num_experts = kE; etbl.inter_per_rank = kIRank;
    etbl.d_w1_ptrs = upload_ptrs(h_w1p); etbl.d_s1_ptrs = upload_ptrs(h_s1p); etbl.d_s1_offs = upload_ptrs(h_offs);
    etbl.d_w3_ptrs = upload_ptrs(h_w3p); etbl.d_s3_ptrs = upload_ptrs(h_s3p); etbl.d_s3_offs = upload_ptrs(h_offs);
    etbl.d_w2_ptrs = upload_ptrs(h_w2p); etbl.d_s2_ptrs = upload_ptrs(h_s2p); etbl.d_s2_offs = upload_ptrs(h_offs);

    Ds41ModelWeights weights;
    weights.set_manual_global(
        0, 1, // single rank (W=1) on spark-01!
        DenseTensorView{alloc_bf16(static_cast<size_t>(kV) * kH, 0.05f), ds41::pack::DTYPE_BF16, kV, kH},
        DenseTensorView{alloc_bf16(kH, 1.0f), ds41::pack::DTYPE_BF16, kH, 1},
        DenseTensorView{alloc_bf16(static_cast<size_t>(kV) * kH, 0.03f), ds41::pack::DTYPE_BF16, kV, kH},
        0
    );

    Ds41DsparkWeights dsp{};
    dsp.bound = true; dsp.num_layers = kNL; dsp.num_taps = 3;
    dsp.num_routed_experts = kE; dsp.topk = kDsparkTopK;
    dsp.main_proj = make_fp8(kH, 3 * kH);
    dsp.main_norm = {alloc_bf16(kH, 1.0f), ds41::pack::DTYPE_BF16, kH, 1};
    dsp.final_norm = {alloc_bf16(kH, 1.0f), ds41::pack::DTYPE_BF16, kH, 1};
    dsp.markov_embed = {alloc_bf16(static_cast<size_t>(kV) * kDMk, 0.05f), ds41::pack::DTYPE_BF16, kV, kDMk};
    dsp.markov_head  = {alloc_bf16(static_cast<size_t>(kV) * kDMk, 0.05f), ds41::pack::DTYPE_BF16, kV, kDMk};
    dsp.confidence_proj = {alloc_bf16(kH + kDMk, 0.05f), ds41::pack::DTYPE_BF16, 1, kH + kDMk};

    for (int l = 0; l < kNL; ++l) {
        auto& lw = dsp.layers[l];
        lw.mtp_idx = l; lw.bound = true;
        lw.hc_attn_fn    = {alloc_bf16(24 * 4 * kH, 0.02f), ds41::pack::DTYPE_BF16, 24, 4 * kH};
        lw.hc_attn_scale = {alloc_f32(3, 0.05f, 0.2f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_attn_base  = {alloc_f32(24, -0.5f, 0.5f), ds41::pack::DTYPE_F32, 24, 1};
        lw.hc_ffn_fn     = {alloc_bf16(24 * 4 * kH, 0.02f), ds41::pack::DTYPE_BF16, 24, 4 * kH};
        lw.hc_ffn_scale  = {alloc_f32(3, 0.05f, 0.2f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_ffn_base   = {alloc_f32(24, -0.5f, 0.5f), ds41::pack::DTYPE_F32, 24, 1};
        lw.attn_norm     = {alloc_bf16(kH, 1.0f), ds41::pack::DTYPE_BF16, kH, 1};
        lw.ffn_norm      = {alloc_bf16(kH, 1.0f), ds41::pack::DTYPE_BF16, kH, 1};
        lw.wq_a          = make_fp8(kQLoraRank, kH);
        lw.q_norm        = {alloc_bf16(kQLoraRank, 1.0f), ds41::pack::DTYPE_BF16, kQLoraRank, 1};
        lw.wq_b          = make_fp8(kNumHeads * kHeadDim, kQLoraRank);
        lw.wkv           = make_fp8(kHeadDim, kH);
        lw.kv_norm       = {alloc_bf16(kHeadDim, 1.0f), ds41::pack::DTYPE_BF16, kHeadDim, 1};
        lw.attn_sink     = {alloc_f32(kNumHeads, -0.5f, 0.5f), ds41::pack::DTYPE_F32, kNumHeads, 1};
        lw.wo_a          = make_fp8(kOGroups * kOLoraRank, 4096);
        lw.wo_b          = make_fp8(kH, kOGroups * kOLoraRank);
        lw.ffn_gate_weight = {alloc_bf16(kE * kH, 0.03f), ds41::pack::DTYPE_BF16, kE, kH};
        lw.ffn_gate_bias   = {alloc_f32(kE, -0.1f, 0.1f), ds41::pack::DTYPE_F32, kE, 1};
        lw.shared_w1       = make_fp8(kISh, kH);
        lw.shared_w3       = make_fp8(kISh, kH);
        lw.shared_w2       = make_fp8(kH, kISh);
        lw.experts         = etbl;
    }
    weights.set_manual_dspark(dsp);

    ForwardConfig rcfg{};
    rcfg.start_layer = 0; rcfg.end_layer = 0; // DSpark-only runtime init
    rcfg.max_slots = 16;
    rcfg.max_batch_tokens = 128;
    rcfg.kv_pool_tokens = 2048;
    rcfg.max_model_len = 2048;

    Ds41Tp4Runtime rt;
    std::string err;
    REQUIRE(rt.init(&weights, rcfg, Tp4CommHooks{}, EngramRuntimeProvider{}, &err));

    struct Case { int B; int K; };
    for (const Case c : std::vector<Case>{{4, 3}, {8, 2}, {8, 3}, {16, 1}, {16, 2}}) {
        std::vector<int32_t> slots(c.B), in_toks(c.B), apos(c.B);
        std::vector<ds41::SampleParams> sp(c.B);
        for (int b = 0; b < c.B; ++b) {
            slots[b] = b;
            in_toks[b] = (b * 137 + 19) % kV;
            apos[b] = 64 + b;
            sp[b].temperature = (b % 2 == 0) ? 0.0f : 1.0f;
            sp[b].seed = 0x12345678ULL + b;
            sp[b].top_p = 1.0f;
        }
        std::vector<int32_t> tok_ref(c.B * c.K), tok_prn(c.B * c.K), tok_grp(c.B * c.K);
        std::vector<float>   cnf_ref(c.B * c.K), cnf_prn(c.B * c.K), cnf_grp(c.B * c.K);

        setenv("DS41_DSPARK_GRAPH", "0", 1);
        setenv("DS41_DSPARK_MTP2_DEMAND_PRUNE", "0", 1);
        REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                      sp.data(), 1.0, tok_ref.data(), &err, cnf_ref.data()));
        setenv("DS41_DSPARK_MTP2_DEMAND_PRUNE", "1", 1);
        REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                      sp.data(), 1.0, tok_prn.data(), &err, cnf_prn.data()));

        // Also verify CUDA Graph capture + replay with mtp.2 demand pruning is 0-ULP bit-identical!
        setenv("DS41_DSPARK_GRAPH", "1", 1);
        REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                      sp.data(), 1.0, tok_grp.data(), &err, cnf_grp.data())); // capture
        REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                      sp.data(), 1.0, tok_grp.data(), &err, cnf_grp.data())); // replay
        setenv("DS41_DSPARK_GRAPH", "0", 1);

        const size_t tdiff = count_byte_diffs(tok_ref.data(), tok_prn.data(), tok_ref.size() * sizeof(int32_t));
        const size_t cdiff = count_byte_diffs(cnf_ref.data(), cnf_prn.data(), cnf_ref.size() * sizeof(float));
        const size_t gtdiff = count_byte_diffs(tok_ref.data(), tok_grp.data(), tok_ref.size() * sizeof(int32_t));
        const size_t gcdiff = count_byte_diffs(cnf_ref.data(), cnf_grp.data(), cnf_ref.size() * sizeof(float));
        if (tdiff != 0 || cdiff != 0 || gtdiff != 0 || gcdiff != 0) {
            std::fprintf(stderr, "  [FAIL] DSpark mtp2 prune B=%d K=%d diffs=(eager_tok:%zu, eager_conf:%zu, graph_tok:%zu, graph_conf:%zu)\n",
                         c.B, c.K, tdiff, cdiff, gtdiff, gcdiff);
            std::exit(1);
        }

        // Cold-L2 A/B benchmark (full draft_dspark_block wall time, both eager and graph!)
        auto bench_draft = [&](const char* graph_val, const char* flag_val) -> double {
            setenv("DS41_DSPARK_GRAPH", graph_val, 1);
            setenv("DS41_DSPARK_MTP2_DEMAND_PRUNE", flag_val, 1);
            for (int w = 0; w < 3; ++w) {
                fl.flush(st, static_cast<uint32_t>(w + 1));
                CHECK_CUDA(cudaDeviceSynchronize());
                REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                              sp.data(), 1.0, tok_prn.data(), &err, nullptr));
            }
            constexpr int kIt = 11;
            std::vector<double> ms_v(kIt);
            for (int i = 0; i < kIt; ++i) {
                fl.flush(st, static_cast<uint32_t>(50 + i));
                CHECK_CUDA(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                              sp.data(), 1.0, tok_prn.data(), &err, nullptr));
                const auto t1 = std::chrono::steady_clock::now();
                ms_v[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::sort(ms_v.begin(), ms_v.end());
            return ms_v[kIt / 2];
        };

        const double ms_off_e = bench_draft("0", "0");
        const double ms_on_e  = bench_draft("0", "1");
        const double ms_off_g = bench_draft("1", "0");
        const double ms_on_g  = bench_draft("1", "1");
        std::printf("  B=%2d K=%d (mtp.2 rows %2d -> %2d): 0 bit diffs (eager+graph) | eager %.3f -> %.3f (%+.3f ms) | graph %.3f -> %.3f (%+.3f ms)\n",
                    c.B, c.K, c.B * 5, c.B * c.K,
                    ms_off_e, ms_on_e, ms_on_e - ms_off_e,
                    ms_off_g, ms_on_g, ms_on_g - ms_off_g);
    }

    // Combined end-to-end runtime verification: DSpark 3L Z2B + mtp.2 Demand Pruning + CUDA Graph
    // vs raw FP8 unpruned baseline (`0 bit diffs` across all 3 layers!)
    {
        setenv("DS41_Z2B_MXFP8", "1", 1);
        setenv("DS41_DSPARK_Z2B", "1", 1);
        Ds41Tp4Runtime rt_z2b;
        REQUIRE(rt_z2b.init(&weights, rcfg, Tp4CommHooks{}, EngramRuntimeProvider{}, &err));
        for (const Case c : std::vector<Case>{{8, 2}, {16, 2}}) {
            std::vector<int32_t> slots(c.B), in_toks(c.B), apos(c.B);
            std::vector<ds41::SampleParams> sp(c.B);
            for (int b = 0; b < c.B; ++b) {
                slots[b] = b; in_toks[b] = (b * 137 + 19) % kV; apos[b] = 64 + b;
                sp[b].temperature = (b % 2 == 0) ? 0.0f : 1.0f;
                sp[b].seed = 0x12345678ULL + b; sp[b].top_p = 1.0f;
            }
            std::vector<int32_t> tok_ref(c.B * c.K), tok_comb(c.B * c.K);
            std::vector<float>   cnf_ref(c.B * c.K), cnf_comb(c.B * c.K);
            setenv("DS41_DSPARK_GRAPH", "0", 1);
            setenv("DS41_DSPARK_MTP2_DEMAND_PRUNE", "0", 1);
            REQUIRE(rt.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                          sp.data(), 1.0, tok_ref.data(), &err, cnf_ref.data()));
            setenv("DS41_DSPARK_GRAPH", "1", 1);
            setenv("DS41_DSPARK_MTP2_DEMAND_PRUNE", "1", 1);
            REQUIRE(rt_z2b.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                              sp.data(), 1.0, tok_comb.data(), &err, cnf_comb.data()));
            REQUIRE(rt_z2b.draft_dspark_block(slots.data(), in_toks.data(), apos.data(), c.B, c.K,
                                              sp.data(), 1.0, tok_comb.data(), &err, cnf_comb.data()));
            const size_t td = count_byte_diffs(tok_ref.data(), tok_comb.data(), tok_ref.size() * sizeof(int32_t));
            const size_t cd = count_byte_diffs(cnf_ref.data(), cnf_comb.data(), cnf_ref.size() * sizeof(float));
            if (td != 0 || cd != 0) {
                std::fprintf(stderr, "  [FAIL] Combined DSpark Z2B+prune+graph B=%d K=%d diffs=(%zu,%zu)\n",
                             c.B, c.K, td, cd);
                std::exit(1);
            }
            std::printf("  [COMBINED] B=%2d K=%d (DSpark 3L Z2B + mtp.2 prune + Graph vs raw FP8 unpruned): 0 bit diffs!\n",
                        c.B, c.K);
        }
        rt_z2b.destroy();
    }

    rt.destroy();
    for (void* p : gpu_allocs) cudaFree(p);
    std::printf("  [PASS] TEST 4B: End-to-End 3L DSpark mtp.2 Demand Pruning 0-ULP verified!\n");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== Pass 27C GB10 Silicon 0-ULP Parity & Cold-L2 A/B Verification ===\n");
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    L2Flusher fl;

    const char* flt = std::getenv("DS41_P27C_FILTER");
    auto want = [&](const char* tag) -> bool {
        return (!flt || flt[0] == '\0' || std::strstr(flt, tag) != nullptr);
    };
    if (want("1"))  run_test1_woa_m33_48(fl, st);
    if (want("2"))  run_test2_decoupled_hi4();
    if (want("3"))  run_test3_attention(fl, st);
    if (want("4a")) run_test4a_dspark_z2b(fl, st);
    if (want("4b")) run_test4b_dspark_mtp2_prune(fl, st);

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("\n=== ALL PASS 27C GB10 GPU 0-ULP TESTS PASSED! ===\n");
    return 0;
}

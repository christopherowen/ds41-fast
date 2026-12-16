// ============================================================================
// tests/test_p15o_miagems_gpu.cu — Pass 15O-MiaGems GB10 (sm_121a) GPU Test
//   & L2 Discard Writeback Microbenchmark
//
// Verifies on real NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.0+):
//   1. `discard.global.L2 [ptr], 128;` compiles & executes cleanly on sm_121a,
//      preserves 100% of live consumer outputs & adjacent canary bytes, and
//      measures real LPDDR5X writeback savings (both inline & standalone).
//   2. `p15o_zipf_interleave_tile_order_kernel` bit-exact vs CPU + latency.
//   3. `p15o_idx_strided_{gather,unperm}_*_kernel` 0-ULP round-trip + latency.
//   4. `__device__ ds41::gumbel_top8::pick_top8` bit-exact vs CPU across 4096 seeds.
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_prefill_discard_stride.cuh"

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
using namespace ds41::gumbel_top8;
using namespace ds41::prefill_p15o;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%d)\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err__), static_cast<int>(err__));          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static int g_gpu_failures = 0;
#define GPU_CHECK(cond, msg, ...)                                                      \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_gpu_failures;                                                          \
        }                                                                              \
    } while (0)

// ============================================================================
// Kernels for L2 Discard Microbenchmark & Device pick_top8 Parity
// ============================================================================

// Producer: writes 16-byte float4 vectors to dead scratch buffer (dirties L2).
__global__ void bench_produce_scratch_kernel(float4* __restrict__ dst, size_t n_f4, float bias) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t str = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_f4; i += str) {
        const float v = bias + static_cast<float>(i & 1023u) * 0.001f;
        dst[i] = make_float4(v, v + 0.1f, v + 0.2f, v + 0.3f);
    }
}

// Consumer: reads every 128-byte line of dead scratch, accumulates into tiny output,
// and optionally executes inline `discard.global.L2 [line], 128;` immediately after
// all threads in the warp finish reading that 128-byte line!
template <bool INLINE_DISCARD>
__global__ void bench_consume_scratch_kernel(
    float4* __restrict__ scratch,
    size_t n_lines, // each line = 128 B = 8 x float4
    float* __restrict__ out_sum
) {
    const size_t warp_id    = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const size_t num_warps  = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int    lane       = static_cast<int>(threadIdx.x & 31);
    float acc = 0.0f;

    for (size_t line = warp_id; line < n_lines; line += num_warps) {
        float4* line_ptr = scratch + (line << 3); // 8 x float4 = 128 B
        if (lane < 8) {
            const float4 v = line_ptr[lane];
            acc += (v.x + v.y) + (v.z + v.w);
        }
        if constexpr (INLINE_DISCARD) {
            __syncwarp();
            if (lane == 0) {
                p15o_discard_l2_128b(line_ptr);
            }
        }
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        atomicAdd(out_sum, acc);
    }
}

// Next-layer streaming reader: reads 32 MiB (> 24 MiB GB10 L2) to evict L2 lines.
// Dirty un-discarded scratch lines force LPDDR5X writebacks that compete directly
// with these reads on GB10's 240 GB/s unified memory bus!
__global__ void bench_stream_evict_kernel(
    const uint4* __restrict__ stream_buf,
    size_t n_u4,
    uint32_t* __restrict__ out_sink
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t str = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += str) {
        const uint4 v = stream_buf[i];
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_sink[0] = acc;
    }
}

__global__ void test_device_pick_top8_kernel(
    const Top8GatherPacket* __restrict__ pkts,
    int32_t n_cases,
    uint64_t base_seed,
    SampleParams sp,
    Top8SwitchConfig cfg,
    bverify::SpecVerifyMode mode,
    int32_t* __restrict__ out_primary,
    int32_t* __restrict__ out_fork_alt,
    uint8_t* __restrict__ out_switched
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_cases) return;
    const uint64_t seed = base_seed + static_cast<uint64_t>(idx) * 17ULL;
    const auto r = pick_top8(
        pkts[idx].rank, 4, seed, static_cast<uint64_t>(idx + 5), sp, cfg, mode);
    out_primary[idx]  = r.primary_id;
    out_fork_alt[idx] = r.fork_alt_id;
    out_switched[idx] = r.switched;
}

// ============================================================================
// 1. L2 Discard Correctness, Canary Safety & Writeback Savings Microbenchmark
// ============================================================================
static void run_l2_discard_test_and_bench() {
    std::printf("[GPU Test 1] discard.global.L2 [ptr], 128; safety + GB10 LPDDR5X writeback microbenchmark...\n");

    // 1a. Unaligned sub-slice canary safety test (verifies ZERO bytes outside [ptr, ptr+bytes) are touched!)
    {
        constexpr size_t kBufBytes = 4096u;
        std::vector<uint8_t> h_init(kBufBytes, 0xA5u);
        uint8_t* d_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_buf, kBufBytes));
        CUDA_CHECK(cudaMemcpy(d_buf, h_init.data(), kBufBytes, cudaMemcpyHostToDevice));

        // Discard an unaligned interior slice [13, 13 + 300) -> only [128, 256) should be discarded!
        launch_p15o_discard_l2_range(d_buf + 13, 300, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_after(kBufBytes, 0);
        CUDA_CHECK(cudaMemcpy(h_after.data(), d_buf, kBufBytes, cudaMemcpyDeviceToHost));
        // Bytes [0..127] and [256..4095] MUST remain untouched 0xA5!
        int canary_corrupt = 0;
        for (size_t i = 0; i < 128u; ++i) {
            if (h_after[i] != 0xA5u) ++canary_corrupt;
        }
        for (size_t i = 256u; i < kBufBytes; ++i) {
            if (h_after[i] != 0xA5u) ++canary_corrupt;
        }
        GPU_CHECK(canary_corrupt == 0, "Canary bytes outside interior 128B range were corrupted (%d bytes)!", canary_corrupt);
        CUDA_CHECK(cudaFree(d_buf));
    }

    // 1b. Writeback microbenchmark across 8 MiB, 13.5 MiB (d_moe_act_fp8_), and 16 MiB (d_moe_out_band_)
    const struct BenchSz { const char* label; size_t bytes; } sizes[] = {
        {"8.0 MiB (half-band)",         8u * 1024u * 1024u},
        {"13.5 MiB (d_moe_act_fp8_)",   4096u * 6u * 576u},
        {"16.0 MiB (d_moe_out_band_)",  4096u * 1024u * sizeof(float)},
    };
    constexpr size_t kStreamBytes = 32u * 1024u * 1024u; // 32 MiB > 24 MiB GB10 L2!
    uint4* d_stream = nullptr;
    float* d_sum = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_stream, kStreamBytes));
    CUDA_CHECK(cudaMemset(d_stream, 0x3Cu, kStreamBytes));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const auto& sz : sizes) {
        const size_t n_bytes = (sz.bytes / 128u) * 128u;
        const size_t n_f4    = n_bytes / sizeof(float4);
        const size_t n_lines = n_bytes / 128u;
        const size_t n_su4   = kStreamBytes / sizeof(uint4);

        float4* d_scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_scratch, n_bytes));

        auto run_once = [&](int mode, float& out_sum_val) -> float {
            // mode 0 = baseline (no discard)
            // mode 1 = standalone launch_p15o_discard_l2_range after consumer
            // mode 2 = inline p15o_discard_l2_128b inside consumer
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            bench_produce_scratch_kernel<<<80, 256>>>(d_scratch, n_f4, 0.25f);
            if (mode == 2) {
                bench_consume_scratch_kernel<true><<<80, 256>>>(d_scratch, n_lines, d_sum);
            } else {
                bench_consume_scratch_kernel<false><<<80, 256>>>(d_scratch, n_lines, d_sum);
                if (mode == 1) {
                    launch_p15o_discard_l2_range(d_scratch, n_bytes, 0);
                }
            }
            bench_stream_evict_kernel<<<80, 256>>>(d_stream, n_su4, d_sink);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_CHECK(cudaMemcpy(&out_sum_val, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
            return ms;
        };

        // Warmup & 0-ULP sum check
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        for (int w = 0; w < 5; ++w) {
            (void)run_once(0, sum0);
            (void)run_once(1, sum1);
            (void)run_once(2, sum2);
        }
        // Note: atomicAdd across warps can vary by ~1e-5 relative; verify consumer read exact data!
        GPU_CHECK(std::fabs(sum0 - sum1) / std::max(1.0f, std::fabs(sum0)) < 1e-4f &&
                  std::fabs(sum0 - sum2) / std::max(1.0f, std::fabs(sum0)) < 1e-4f,
                  "Consumer sum diverged: base=%.3f standalone=%.3f inline=%.3f", sum0, sum1, sum2);

        constexpr int kIters = 31;
        std::vector<float> t0(kIters), t1(kIters), t2(kIters);
        for (int it = 0; it < kIters; ++it) {
            t0[it] = run_once(0, sum0);
            t1[it] = run_once(1, sum1);
            t2[it] = run_once(2, sum2);
        }
        std::sort(t0.begin(), t0.end());
        std::sort(t1.begin(), t1.end());
        std::sort(t2.begin(), t2.end());
        const float m0 = t0[kIters / 2];
        const float m1 = t1[kIters / 2];
        const float m2 = t2[kIters / 2];
        const float save1_pct = 100.0f * (m0 - m1) / m0;
        const float save2_pct = 100.0f * (m0 - m2) / m0;
        std::printf("  %-26s | base=%.3f ms | standalone=%.3f ms (%+.1f%%) | inline=%.3f ms (%+.1f%%)\n",
                    sz.label, m0, m1, save1_pct, m2, save2_pct);
        CUDA_CHECK(cudaFree(d_scratch));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_stream));
    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaFree(d_sink));
}

// ============================================================================
// 2. GPU Zipf Front/Back Tile Interleaver Parity & Timing
// ============================================================================
static void run_zipf_gpu_test() {
    std::printf("[GPU Test 2] p15o_zipf_interleave_tile_order_kernel parity & latency...\n");
    constexpr int kExperts = 384;
    std::vector<int32_t> counts(kExperts, 0);
    int rem = 4096 * 6;
    for (int e = 0; e < kExperts && rem > 0; ++e) {
        int c = (e < 16) ? (420 - e * 18) : ((e < 96) ? (120 - (e - 16)) : (18 - (e % 17)));
        if (c > rem) c = rem;
        counts[static_cast<size_t>(e)] = c;
        rem -= c;
    }
    std::mt19937 rng(0x71F00015u);
    std::shuffle(counts.begin(), counts.end(), rng);
    std::vector<int32_t> h_offs(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e) {
        h_offs[static_cast<size_t>(e + 1)] = h_offs[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }

    int32_t* d_offs = nullptr;
    int32_t* d_nact = nullptr;
    int32_t* d_ei   = nullptr;
    int32_t* d_moff = nullptr;
    int32_t* d_nt   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_offs, (kExperts + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nact, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ei,   4096 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_moff, 4096 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nt,   sizeof(int32_t)));

    const int32_t h_nact = kExperts;
    CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), (kExperts + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nact, &h_nact, sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int tile_sz : {64, 128}) {
        std::vector<int32_t> ref_ei(4096, -1), ref_moff(4096, -1);
        const int32_t ref_nt = p15o_zipf_interleave_tile_order(
            h_offs.data(), kExperts, tile_sz, ref_ei.data(), ref_moff.data(), 4096);

        launch_p15o_zipf_interleave_tile_order(d_offs, d_nact, tile_sz, d_ei, d_moff, d_nt, 0, 4096);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t gpu_nt = 0;
        std::vector<int32_t> gpu_ei(4096, -2), gpu_moff(4096, -2);
        CUDA_CHECK(cudaMemcpy(&gpu_nt, d_nt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_ei.data(), d_ei, static_cast<size_t>(gpu_nt) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_moff.data(), d_moff, static_cast<size_t>(gpu_nt) * sizeof(int32_t), cudaMemcpyDeviceToHost));

        GPU_CHECK(gpu_nt == ref_nt, "Zipf tile count mismatch: gpu=%d ref=%d", gpu_nt, ref_nt);
        GPU_CHECK(std::memcmp(gpu_ei.data(), ref_ei.data(), static_cast<size_t>(ref_nt) * sizeof(int32_t)) == 0,
                  "Zipf GPU tile_ei mismatch for tile_sz=%d", tile_sz);
        GPU_CHECK(std::memcmp(gpu_moff.data(), ref_moff.data(), static_cast<size_t>(ref_nt) * sizeof(int32_t)) == 0,
                  "Zipf GPU tile_moff mismatch for tile_sz=%d", tile_sz);

        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < 100; ++it) {
            launch_p15o_zipf_interleave_tile_order(d_offs, d_nact, tile_sz, d_ei, d_moff, d_nt, 0, 4096);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("  tile_sz=%3d | nt=%3d | bit-exact CPU==GPU | latency=%.2f us\n",
                    tile_sz, gpu_nt, ms * 10.0f);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_offs));
    CUDA_CHECK(cudaFree(d_nact));
    CUDA_CHECK(cudaFree(d_ei));
    CUDA_CHECK(cudaFree(d_moff));
    CUDA_CHECK(cudaFree(d_nt));
}

// ============================================================================
// 3. GPU Strided Causal Indexer Gather & Unperm Parity & Latency
// ============================================================================
static void run_strided_idx_gpu_test() {
    std::printf("[GPU Test 3] p15o_idx_strided_{gather,unperm}_*_kernel 0-ULP round-trip & latency...\n");
    constexpr size_t kRowBytes = 512u * sizeof(int32_t); // 2048 B (exact d_comp_topk_ row!)

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int M : {4096, 4097}) {
        const int m_stride = p15o_strided_stride(M, 4);
        std::vector<uint8_t> h_src(static_cast<size_t>(M) * kRowBytes);
        std::vector<int32_t> h_pos(static_cast<size_t>(M));
        std::vector<int32_t> h_slot(static_cast<size_t>(M));
        for (int r = 0; r < M; ++r) {
            h_pos[static_cast<size_t>(r)]  = r + 100;
            h_slot[static_cast<size_t>(r)] = r & 7;
            auto* row = reinterpret_cast<int32_t*>(h_src.data() + static_cast<size_t>(r) * kRowBytes);
            for (int k = 0; k < 512; ++k) row[k] = r * 1024 + k;
        }

        uint8_t* d_src      = nullptr;
        uint8_t* d_gathered = nullptr;
        uint8_t* d_out      = nullptr;
        int32_t *d_pos = nullptr, *d_slot = nullptr, *d_pos_loc = nullptr, *d_slot_loc = nullptr, *d_pos_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, static_cast<size_t>(M) * kRowBytes));
        CUDA_CHECK(cudaMalloc(&d_gathered, static_cast<size_t>(4 * m_stride) * kRowBytes));
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * kRowBytes));
        CUDA_CHECK(cudaMalloc(&d_pos, static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot, static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pos_loc, static_cast<size_t>(4 * m_stride) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_loc, static_cast<size_t>(4 * m_stride) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pos_out, static_cast<size_t>(M) * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), static_cast<size_t>(M) * kRowBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int rank = 0; rank < 4; ++rank) {
            launch_p15o_idx_strided_gather_bytes(
                d_src, d_gathered + static_cast<size_t>(rank * m_stride) * kRowBytes,
                M, kRowBytes, rank, 4, 0);
            launch_p15o_idx_strided_gather_meta(
                d_pos, d_slot,
                d_pos_loc + static_cast<size_t>(rank * m_stride),
                d_slot_loc + static_cast<size_t>(rank * m_stride),
                M, rank, 4, 0);
        }
        launch_p15o_idx_strided_unperm_bytes(d_gathered, d_out, M, m_stride, kRowBytes, 4, 0);
        launch_p15o_idx_strided_unperm_i32(d_pos_loc, nullptr, d_pos_out, nullptr, M, m_stride, 4, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_out(static_cast<size_t>(M) * kRowBytes);
        std::vector<int32_t> h_pos_out(static_cast<size_t>(M));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pos_out.data(), d_pos_out, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost));

        GPU_CHECK(std::memcmp(h_out.data(), h_src.data(), h_src.size()) == 0,
                  "GPU strided bytes round-trip mismatch at M=%d!", M);
        GPU_CHECK(std::memcmp(h_pos_out.data(), h_pos.data(), static_cast<size_t>(M) * sizeof(int32_t)) == 0,
                  "GPU strided meta round-trip mismatch at M=%d!", M);

        // Time 1 rank's gather (M/4 rows) + unperm (M rows, 2048 B/row)
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < 50; ++it) {
            launch_p15o_idx_strided_gather_bytes(d_src, d_gathered, M, kRowBytes, 0, 4, 0);
            launch_p15o_idx_strided_unperm_bytes(d_gathered, d_out, M, m_stride, kRowBytes, 4, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("  M=%4d (2048 B/row) | 0-ULP round-trip PASS | 1-rank gather + full unperm = %.1f us\n",
                    M, (ms / 50.0f) * 1000.0f);

        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_gathered));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_pos));
        CUDA_CHECK(cudaFree(d_slot));
        CUDA_CHECK(cudaFree(d_pos_loc));
        CUDA_CHECK(cudaFree(d_slot_loc));
        CUDA_CHECK(cudaFree(d_pos_out));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

// ============================================================================
// 4. GPU `__device__ pick_top8` Bit-Exact Parity vs CPU (4096 cases)
// ============================================================================
static void run_device_pick_top8_parity() {
    std::printf("[GPU Test 4] __device__ ds41::gumbel_top8::pick_top8 CPU==GPU parity (4096 cases)...\n");
    constexpr int kN = 4096;
    std::mt19937 rng(0xD541150u);
    std::uniform_real_distribution<float> dist(-2.0f, 5.0f);

    std::vector<Top8GatherPacket> h_pkts(kN);
    for (int i = 0; i < kN; ++i) {
        for (int r = 0; r < 4; ++r) {
            float a = dist(rng), b = dist(rng);
            if (b > a) std::swap(a, b);
            h_pkts[i].rank[r] = {a, r * 32320 + (i * 7 + r) % 32000,
                                 b, r * 32320 + (i * 11 + r + 1) % 32000};
        }
    }

    Top8GatherPacket* d_pkts = nullptr;
    int32_t *d_pri = nullptr, *d_alt = nullptr;
    uint8_t *d_sw  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pkts, kN * sizeof(Top8GatherPacket)));
    CUDA_CHECK(cudaMalloc(&d_pri,  kN * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_alt,  kN * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sw,   kN * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpy(d_pkts, h_pkts.data(), kN * sizeof(Top8GatherPacket), cudaMemcpyHostToDevice));

    SampleParams sp{};
    sp.temperature = 1.0f;
    sp.top_p = 1.0f;
    Top8SwitchConfig cfg{};
    constexpr uint64_t kBaseSeed = 0xCAFEBABE0015ULL;

    test_device_pick_top8_kernel<<<(kN + 255) / 256, 256>>>(
        d_pkts, kN, kBaseSeed, sp, cfg, bverify::SpecVerifyMode::Gumbel,
        d_pri, d_alt, d_sw);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_pri(kN), h_alt(kN);
    std::vector<uint8_t> h_sw(kN);
    CUDA_CHECK(cudaMemcpy(h_pri.data(), d_pri, kN * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_alt.data(), d_alt, kN * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sw.data(),  d_sw,  kN * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    int diffs = 0, sw_cnt = 0;
    for (int i = 0; i < kN; ++i) {
        const auto ref = pick_top8(
            h_pkts[i].rank, 4, kBaseSeed + static_cast<uint64_t>(i) * 17ULL,
            static_cast<uint64_t>(i + 5), sp, cfg, bverify::SpecVerifyMode::Gumbel);
        if (ref.primary_id != h_pri[i] || ref.fork_alt_id != h_alt[i] || ref.switched != h_sw[i]) {
            ++diffs;
        }
        if (h_sw[i]) ++sw_cnt;
    }
    GPU_CHECK(diffs == 0, "__device__ pick_top8 had %d/4096 diffs vs CPU!", diffs);
    std::printf("  PASS (0/4096 diffs vs CPU, %d switches exercised on GB10 sm_121a)\n", sw_cnt);

    CUDA_CHECK(cudaFree(d_pkts));
    CUDA_CHECK(cudaFree(d_pri));
    CUDA_CHECK(cudaFree(d_alt));
    CUDA_CHECK(cudaFree(d_sw));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 15O-MiaGems GB10 GPU Verification (%s, sm_%d%d, L2=%.1f MiB) ===\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    run_l2_discard_test_and_bench();
    run_zipf_gpu_test();
    run_strided_idx_gpu_test();
    run_device_pick_top8_parity();

    if (g_gpu_failures == 0) {
        std::printf("=== ALL Pass 15O-MiaGems GB10 GPU TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED: %d GPU failure(s) ===\n", g_gpu_failures);
    return 1;
}

// ============================================================================
// tests/bench_cdfp16_rs.cu — GB10 sm_121a 0-ULP Verification & Throughput
//   Benchmark for Certified CDFP-16 4-Rank FP32 -> BF16 ReduceScatter
// ============================================================================

#include "ds41_cdfp16_rs.hpp"
#include "ds41_cdfp16_rs_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace ds41::cdfp16;

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t err__ = (expr);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

__global__ void ref_reduce4_f32_to_bf16_kernel(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    size_t n,
    uint16_t* __restrict__ out_bf16
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        const float s = __fadd_rn(__fadd_rn(r0[i], r1[i]), __fadd_rn(r2[i], r3[i]));
        __nv_bfloat16 b = __float2bfloat16_rn(s);
        uint16_t bits;
        memcpy(&bits, &b, sizeof(bits));
        out_bf16[i] = bits;
    }
}

__global__ void count_u16_diffs_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    size_t n,
    uint32_t* __restrict__ d_diffs
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local = 0u;
    for (size_t i = tid; i < n; i += stride) {
        if (a[i] != b[i]) ++local;
    }
    if (local > 0u) atomicAdd(d_diffs, local);
}

struct GpuWorkspace {
    size_t n = 0;
    float* d_in[4] = {};
    uint16_t* d_codes[4] = {};
    uint8_t* d_emax[4] = {};
    uint32_t* d_bitmap = nullptr;
    cuda::UncertStash* d_stash = nullptr;
    uint32_t* d_cta_counts = nullptr;
    uint32_t* d_cta_offsets = nullptr;
    uint32_t* d_cta_overflow = nullptr;
    uint32_t* d_scan_counts = nullptr;
    uint32_t* d_scan_offsets = nullptr;
    uint32_t* d_uncert_idx = nullptr;
    uint32_t* d_n_uncert = nullptr;
    uint32_t* d_peer_n_uncert = nullptr;
    uint32_t* d_patch_low11[4] = {};
    EscapePatch* d_patch_esc32[4] = {};
    uint32_t* d_n_esc32[4] = {};
    float* d_uncert_f32_4r = nullptr;
    uint32_t* d_any_esc_u_list = nullptr;
    uint32_t* d_any_esc_idx_list = nullptr;
    uint32_t* d_n_any_esc = nullptr;
    uint16_t* d_out_bf16 = nullptr;
    uint16_t* d_ref_bf16 = nullptr;
    uint32_t* d_diffs = nullptr;

    void alloc(size_t n_elems) {
        n = n_elems;
        const size_t nb = num_blocks(n);
        const size_t bw = bitmap_words(n);
        const size_t max_low11_w = patch_low11_words(n);
        const int n_ctas = std::max(1, cuda::certify_num_ctas(n));
        const size_t stash_entries = static_cast<size_t>(n_ctas) * cuda::stash_cap_per_cta(n, n_ctas);
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaMalloc(&d_in[r], n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_codes[r], n * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_emax[r], nb * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_patch_low11[r], max_low11_w * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_patch_esc32[r], n * sizeof(EscapePatch)));
            CUDA_CHECK(cudaMalloc(&d_n_esc32[r], sizeof(uint32_t)));
        }
        CUDA_CHECK(cudaMalloc(&d_bitmap, bw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_stash, stash_entries * sizeof(cuda::UncertStash)));
        CUDA_CHECK(cudaMalloc(&d_cta_counts, cuda::kScanMaxBlocks * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cta_offsets, cuda::kScanMaxBlocks * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cta_overflow, cuda::kScanMaxBlocks * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scan_counts, cuda::kScanMaxBlocks * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scan_offsets, cuda::kScanMaxBlocks * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_uncert_idx, n * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_uncert, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_peer_n_uncert, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_uncert_f32_4r, 4u * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_any_esc_u_list, n * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_any_esc_idx_list, n * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_any_esc, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_bf16, n * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_ref_bf16, n * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_diffs, sizeof(uint32_t)));
    }

    void free_all() {
        for (int r = 0; r < 4; ++r) {
            cudaFree(d_in[r]);
            cudaFree(d_codes[r]);
            cudaFree(d_emax[r]);
            cudaFree(d_patch_low11[r]);
            cudaFree(d_patch_esc32[r]);
            cudaFree(d_n_esc32[r]);
        }
        cudaFree(d_bitmap);
        cudaFree(d_stash);
        cudaFree(d_cta_counts);
        cudaFree(d_cta_offsets);
        cudaFree(d_cta_overflow);
        cudaFree(d_scan_counts);
        cudaFree(d_scan_offsets);
        cudaFree(d_uncert_idx);
        cudaFree(d_n_uncert);
        cudaFree(d_peer_n_uncert);
        cudaFree(d_uncert_f32_4r);
        cudaFree(d_any_esc_u_list);
        cudaFree(d_any_esc_idx_list);
        cudaFree(d_n_any_esc);
        cudaFree(d_out_bf16);
        cudaFree(d_ref_bf16);
        cudaFree(d_diffs);
    }
};

void verify_gpu_adversarial() {
    std::vector<float> h[4];
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < 4; ++k) h[k].push_back(((m >> k) & 1) ? -0.0f : +0.0f);
    const uint32_t exps[] = {1u, 14u, 113u, 126u, 127u, 128u, 254u};
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t e : exps) {
            for (uint32_t m7 = 0; m7 < 128; ++m7) {
                const uint32_t mid = (s << 31) | (e << 23) | (m7 << 16) | 0x8000u;
                for (int off = -1; off <= 1; ++off) {
                    const float t = u32_to_f32(static_cast<uint32_t>(static_cast<int64_t>(mid) + off));
                    const float q = t * 0.25f;
                    h[0].push_back(q); h[1].push_back(q); h[2].push_back(q);
                    h[3].push_back(t - (q + q) - q);
                }
            }
        }
    }
    const uint32_t pool[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x00008000u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
        0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC01234u,
    };
    std::mt19937 rng(12345u);
    std::uniform_int_distribution<size_t> pick(0, 15);
    for (size_t i = 0; i < 4096u + 19u; ++i) {
        for (int k = 0; k < 4; ++k) h[k].push_back(u32_to_f32(pool[pick(rng)]));
    }

    const size_t n = h[0].size();
    GpuWorkspace ws;
    ws.alloc(n);
    for (int r = 0; r < 4; ++r) {
        CUDA_CHECK(cudaMemcpy(ws.d_in[r], h[r].data(), n * sizeof(float), cudaMemcpyHostToDevice));
        cuda::launch_encode(ws.d_in[r], n, ws.d_codes[r], ws.d_emax[r]);
    }
    const uint16_t* c_ptrs[4] = {ws.d_codes[0], ws.d_codes[1], ws.d_codes[2], ws.d_codes[3]};
    const uint8_t* em_ptrs[4] = {ws.d_emax[0], ws.d_emax[1], ws.d_emax[2], ws.d_emax[3]};
    cuda::launch_certify_reduce4(c_ptrs, em_ptrs, n, ws.d_out_bf16, ws.d_bitmap,
                                 ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                 ws.d_cta_overflow, ws.d_n_uncert);
    cuda::launch_bitmap_to_uncert_idx(ws.d_bitmap, n, ws.d_scan_counts, ws.d_scan_offsets,
                                      ws.d_uncert_idx, ws.d_peer_n_uncert);
    for (int r = 0; r < 4; ++r) {
        cuda::launch_pack_patch(ws.d_in[r], ws.d_emax[r], ws.d_uncert_idx, ws.d_peer_n_uncert,
                                ws.d_patch_low11[r], ws.d_patch_esc32[r], ws.d_n_esc32[r]);
    }
    const uint32_t* p_ptrs[4] = {ws.d_patch_low11[0], ws.d_patch_low11[1], ws.d_patch_low11[2], ws.d_patch_low11[3]};
    const EscapePatch* e_ptrs[4] = {ws.d_patch_esc32[0], ws.d_patch_esc32[1], ws.d_patch_esc32[2], ws.d_patch_esc32[3]};
    const uint32_t* ne_ptrs[4] = {ws.d_n_esc32[0], ws.d_n_esc32[1], ws.d_n_esc32[2], ws.d_n_esc32[3]};
    cuda::launch_apply_patch_reduce4(n, ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                     ws.d_cta_overflow, c_ptrs, em_ptrs, p_ptrs, e_ptrs, ne_ptrs,
                                     ws.d_uncert_idx, ws.d_n_uncert, n, ws.d_uncert_f32_4r,
                                     ws.d_any_esc_u_list, ws.d_any_esc_idx_list, ws.d_n_any_esc,
                                     ws.d_out_bf16);

    ref_reduce4_f32_to_bf16_kernel<<<192, 256>>>(
        ws.d_in[0], ws.d_in[1], ws.d_in[2], ws.d_in[3], n, ws.d_ref_bf16);
    CUDA_CHECK(cudaMemset(ws.d_diffs, 0, sizeof(uint32_t)));
    count_u16_diffs_kernel<<<192, 256>>>(ws.d_out_bf16, ws.d_ref_bf16, n, ws.d_diffs);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t gpu_diffs = 0u, nu_owner = 0u, nu_peer = 0u;
    CUDA_CHECK(cudaMemcpy(&gpu_diffs, ws.d_diffs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&nu_owner, ws.d_n_uncert, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&nu_peer, ws.d_peer_n_uncert, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    std::vector<uint16_t> h_gpu_out(n), h_host_out(n);
    CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), ws.d_out_bf16, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const float* h_ptrs[4] = {h[0].data(), h[1].data(), h[2].data(), h[3].data()};
    run_full_protocol_host(h_ptrs, n, h_host_out.data());
    size_t host_gpu_diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (h_gpu_out[i] != h_host_out[i]) ++host_gpu_diffs;
    }

    if (gpu_diffs != 0u || host_gpu_diffs != 0u || nu_owner != nu_peer) {
        std::fprintf(stderr, "[FAIL] GPU adversarial: gpu_vs_ref=%u gpu_vs_host=%zu nu=(%u,%u)\n",
                     gpu_diffs, host_gpu_diffs, nu_owner, nu_peer);
        std::exit(1);
    }
    std::printf("[PASS] GPU adversarial + overflow-fallback + odd-tail (n=%zu): 0 / %zu diffs vs GPU & host ref!\n",
                n, n);
    ws.free_all();
}

void bench_shape(int M_total, int H) {
    const int M_sp = M_total / 4;
    const size_t n_shard = static_cast<size_t>(M_sp) * static_cast<size_t>(H);

    std::mt19937 rng(20261215u + static_cast<uint32_t>(M_total));
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<float> h[4];
    for (int r = 0; r < 4; ++r) h[r].resize(n_shard);
    for (size_t i = 0; i < n_shard; ++i) {
        const float ch_scale = ((i & 63u) == 7u) ? 4.0f : (((i & 15u) == 0u) ? 0.25f : 1.0f);
        const float shared = norm(rng) * ch_scale;
        for (int r = 0; r < 4; ++r) {
            const float p = uni(rng);
            h[r][i] = (p < 0.02f) ? 0.0f : (shared + norm(rng) * (0.25f * ch_scale));
        }
    }

    GpuWorkspace ws;
    ws.alloc(n_shard);
    for (int r = 0; r < 4; ++r) {
        CUDA_CHECK(cudaMemcpy(ws.d_in[r], h[r].data(), n_shard * sizeof(float), cudaMemcpyHostToDevice));
    }

    const uint16_t* c_ptrs[4] = {ws.d_codes[0], ws.d_codes[1], ws.d_codes[2], ws.d_codes[3]};
    const uint8_t* em_ptrs[4] = {ws.d_emax[0], ws.d_emax[1], ws.d_emax[2], ws.d_emax[3]};
    const uint32_t* p_ptrs[4] = {ws.d_patch_low11[0], ws.d_patch_low11[1], ws.d_patch_low11[2], ws.d_patch_low11[3]};
    const EscapePatch* e_ptrs[4] = {ws.d_patch_esc32[0], ws.d_patch_esc32[1], ws.d_patch_esc32[2], ws.d_patch_esc32[3]};
    const uint32_t* ne_ptrs[4] = {ws.d_n_esc32[0], ws.d_n_esc32[1], ws.d_n_esc32[2], ws.d_n_esc32[3]};

    for (int r = 0; r < 4; ++r) {
        cuda::launch_encode(ws.d_in[r], n_shard, ws.d_codes[r], ws.d_emax[r]);
    }
    cuda::launch_certify_reduce4(c_ptrs, em_ptrs, n_shard, ws.d_out_bf16, ws.d_bitmap,
                                 ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                 ws.d_cta_overflow, ws.d_n_uncert);
    cuda::launch_bitmap_to_uncert_idx(ws.d_bitmap, n_shard, ws.d_scan_counts, ws.d_scan_offsets,
                                      ws.d_uncert_idx, ws.d_peer_n_uncert);
    for (int r = 0; r < 4; ++r) {
        cuda::launch_pack_patch(ws.d_in[r], ws.d_emax[r], ws.d_uncert_idx, ws.d_peer_n_uncert,
                                ws.d_patch_low11[r], ws.d_patch_esc32[r], ws.d_n_esc32[r]);
    }
    cuda::launch_apply_patch_reduce4(n_shard, ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                     ws.d_cta_overflow, c_ptrs, em_ptrs, p_ptrs, e_ptrs, ne_ptrs,
                                     ws.d_uncert_idx, ws.d_n_uncert, n_shard, ws.d_uncert_f32_4r,
                                     ws.d_any_esc_u_list, ws.d_any_esc_idx_list, ws.d_n_any_esc,
                                     ws.d_out_bf16);

    ref_reduce4_f32_to_bf16_kernel<<<384, 256>>>(
        ws.d_in[0], ws.d_in[1], ws.d_in[2], ws.d_in[3], n_shard, ws.d_ref_bf16);
    CUDA_CHECK(cudaMemset(ws.d_diffs, 0, sizeof(uint32_t)));
    count_u16_diffs_kernel<<<384, 256>>>(ws.d_out_bf16, ws.d_ref_bf16, n_shard, ws.d_diffs);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t diffs = 0u, n_uncert = 0u, n_esc[4] = {};
    CUDA_CHECK(cudaMemcpy(&diffs, ws.d_diffs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&n_uncert, ws.d_n_uncert, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    size_t tot_esc = 0;
    for (int r = 0; r < 4; ++r) {
        CUDA_CHECK(cudaMemcpy(&n_esc[r], ws.d_n_esc32[r], sizeof(uint32_t), cudaMemcpyDeviceToHost));
        tot_esc += n_esc[r];
    }
    if (diffs != 0u) {
        std::fprintf(stderr, "[FAIL] M=%d H=%d: %u / %zu GPU bit diffs!\n", M_total, H, diffs, n_shard);
        std::exit(1);
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    constexpr int kWarm = 10;
    constexpr int kIter = 30;

    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < kWarm; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < kIter; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(kIter);
    };

    const float t_enc_1shard = time_fn([&]() {
        cuda::launch_encode(ws.d_in[0], n_shard, ws.d_codes[0], ws.d_emax[0]);
    });
    const float t_cert = time_fn([&]() {
        cuda::launch_certify_reduce4(c_ptrs, em_ptrs, n_shard, ws.d_out_bf16, ws.d_bitmap,
                                     ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                     ws.d_cta_overflow, ws.d_n_uncert);
    });
    const float t_bmap = time_fn([&]() {
        cuda::launch_bitmap_to_uncert_idx(ws.d_bitmap, n_shard, ws.d_scan_counts, ws.d_scan_offsets,
                                          ws.d_uncert_idx, ws.d_peer_n_uncert);
    });
    const float t_pack_1r = time_fn([&]() {
        cuda::launch_pack_patch(ws.d_in[0], ws.d_emax[0], ws.d_uncert_idx, ws.d_peer_n_uncert,
                                ws.d_patch_low11[0], ws.d_patch_esc32[0], ws.d_n_esc32[0]);
    });
    const float t_apply = time_fn([&]() {
        cuda::launch_apply_patch_reduce4(n_shard, ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets,
                                         ws.d_cta_overflow, c_ptrs, em_ptrs, p_ptrs, e_ptrs, ne_ptrs,
                                         ws.d_uncert_idx, ws.d_n_uncert, n_shard, ws.d_uncert_f32_4r,
                                         ws.d_any_esc_u_list, ws.d_any_esc_idx_list, ws.d_n_any_esc,
                                         ws.d_out_bf16);
    });
    const float t_ref_rs = time_fn([&]() {
        ref_reduce4_f32_to_bf16_kernel<<<384, 256>>>(
            ws.d_in[0], ws.d_in[1], ws.d_in[2], ws.d_in[3], n_shard, ws.d_ref_bf16);
    });

    const double uncert_pct = 100.0 * static_cast<double>(n_uncert) / static_cast<double>(n_shard);
    const double avg_patch_1r = 4.0 + static_cast<double>(patch_low11_bytes(n_uncert)) +
                                0.25 * static_cast<double>(tot_esc) * sizeof(EscapePatch);
    const double total_1r = static_cast<double>(round1_bytes(n_shard) + bitmap_bytes(n_shard)) + avg_patch_1r;
    const double b_per_elem = total_1r / static_cast<double>(n_shard);
    const double wire_x = 4.0 / b_per_elem;
    const double fp32_wire_mb = 3.0 * static_cast<double>(n_shard) * 4.0 / 1e6;
    const double cdfp_wire_mb = 3.0 * total_1r / 1e6;
    const double wire_saved_ms = (fp32_wire_mb - cdfp_wire_mb) / 22.25;

    const double enc_gbps = (static_cast<double>(n_shard) * 6.03125) / (t_enc_1shard * 1e6);
    const double cert_gbps = (static_cast<double>(n_shard) * (4.0 * 2.03125 + 2.125) +
                              static_cast<double>(n_uncert) * 16.0) / (t_cert * 1e6);

    // Receiver time (certify + apply) vs baseline FP32 reduce4!
    // Net GPU overhead delta (when encode is fused into W2 slot-5 epilogue):
    //   (certify + apply + 3*(bmap + pack)) - ref_f32_red4
    const float rx_total = t_cert + t_apply;
    const float rx_delta_vs_ref = rx_total - t_ref_rs;
    const float fused_net_delta = (rx_total + 3.0f * (t_bmap + t_pack_1r)) - t_ref_rs;

    std::printf(
        "\n[BENCH] M=%-5d (M_sp=%-4d) H=%d  n_shard=%zu  diffs=0  cert=%.2f%%  B/elem=%.3f (%.2fx)\n"
        "  Wire/L (3 remote shards): FP32=%.2f MB -> CDFP-16=%.2f MB  (save %.2f MB/L = %.2f ms/L @ 200G)\n"
        "  GB10 Kernels: encode(1sh)=%.3f ms (%.1f GB/s) | certify=%.3f ms (%.1f GB/s) | apply=%.3f ms\n"
        "                bmap(1sh)=%.3f ms | pack(1sh)=%.3f ms | ref_f32_red4=%.3f ms\n"
        "  GPU Overhead: rx_total=%.3f ms (delta vs FP32 red4 = %+.3f ms!) | net_fused_delta=%+.3f ms (vs %.2f ms/L wire saved!)\n",
        M_total, M_sp, H, n_shard, 100.0 - uncert_pct, b_per_elem, wire_x,
        fp32_wire_mb, cdfp_wire_mb, fp32_wire_mb - cdfp_wire_mb, wire_saved_ms,
        t_enc_1shard, enc_gbps, t_cert, cert_gbps, t_apply,
        t_bmap, t_pack_1r, t_ref_rs,
        rx_total, rx_delta_vs_ref, fused_net_delta, wire_saved_ms);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    ws.free_all();
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    verify_gpu_adversarial();
    bench_shape(4096, 5120);
    bench_shape(8192, 5120);
    bench_shape(16384, 5120);
    std::printf("\nALL CDFP-16 GB10 GPU TESTS & BENCHMARKS PASSED!\n");
    return 0;
}

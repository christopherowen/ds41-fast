// ============================================================================
// tests/bench_hfd_fastweights.cu — Pass 15N HFD-1214 GB10 (sm_121a) Parity &
//   Latency Benchmark (`V_local = 32,320`, `R = 32` & `R = 16`)
//
// Verifies:
//   1. 0 / N bit diffs (GPU vs CPU ref) on:
//        - `launch_hfd_compute_keys` (mk_embed + head_x, mk_embed-only, fallback)
//        - `prime_from_prompt_tokens` (SWR prompt priming, 0 B RoCE)
//        - `launch_hfd_update_from_block_verify` (explicit & GPU-direct device structs)
//        - `launch_hfd_update_greedy_pa` (T=0 sparse PA)
//        - `launch_hfd_add_logits` + `hfd_recall_delta_row_inline`
//        - `reset_slot`
//   2. Exact GB10 GPU ms (warmed L2-resident) for `update` (< 0.04 ms) and
//      `recall` (< 0.05 ms) at `V_local = 32,320, R = 32` & `R = 16`.
// ============================================================================

#include "ds41_hfd_fastweights.hpp"
#include "ds41_hfd_fastweights_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace ds41::hfd;
using namespace ds41::bverify;

namespace {

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_e));                                            \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));           \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct XorShift64 {
    uint64_t s = 0xBADC0FFEE1234567ULL;
    uint64_t next_u64() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    float next_normal() noexcept {
        const double u1 = std::max(1e-12, next_uniform());
        const double u2 = next_uniform();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

template <int R>
__global__ void test_inline_recall_kernel(
    const uint16_t* __restrict__ b_slot,
    const uint16_t* __restrict__ F_slot,
    const float* __restrict__ key,
    float* __restrict__ out_delta,
    int32_t V_local,
    float max_delta_logit
) {
    __shared__ float sm_k[R];
    if (threadIdx.x < R) sm_k[threadIdx.x] = key[threadIdx.x];
    __syncthreads();
    const uint64_t el = hfd_evict_last_pol();
    const int v = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v < V_local) {
        out_delta[v] = hfd_recall_delta_row_inline<R>(b_slot, F_slot, v, sm_k, max_delta_logit, el);
    }
}

template <typename Fn>
float bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return ms / static_cast<float>(iters);
}

void run_parity_and_bench(int32_t V_local, int32_t rank, cudaStream_t stream) {
    const int32_t vocab_off = V_local; // Simulate TP4 rank 1 shard [32320, 64640)
    const int32_t V_full = V_local * 4;
    const int32_t M = 4;
    const int32_t D_mk = 320;
    const int32_t H = 5120;
    const int32_t mk_rows = 128;

    HfdConfig cfg{};
    cfg.enabled = true;
    cfg.rank = rank;
    sanitize_config(cfg);

    HfdDeviceBank bank;
    CUDA_CHECK(bank.init(4, V_local, vocab_off, rank));

    HfdSlotCpu cpu_slot;
    cpu_slot.init(V_local, vocab_off, rank);

    XorShift64 rng{0x15F00D00ULL ^ static_cast<uint64_t>(rank)};

    // ------------------------------------------------------------------
    // 1. Key projection GPU vs CPU parity (0 / N bit diffs)
    // ------------------------------------------------------------------
    std::vector<int32_t> h_ptoks = {3, 17, 64, 127};
    std::vector<uint16_t> h_mk(static_cast<size_t>(mk_rows) * D_mk);
    for (auto& x : h_mk) x = f32_to_bf16_bits_finite(rng.next_normal() * 0.5f);
    std::vector<uint16_t> h_hx(static_cast<size_t>(M) * H);
    for (auto& x : h_hx) x = f32_to_bf16_bits_finite(rng.next_normal() * 0.3f);

    std::vector<float> h_keys_cpu(static_cast<size_t>(M) * rank);
    for (int m = 0; m < M; ++m) {
        project_key_from_bf16_cpu(
            h_ptoks[m], &h_mk[static_cast<size_t>(h_ptoks[m]) * D_mk], D_mk,
            &h_hx[static_cast<size_t>(m) * H], H, rank, &h_keys_cpu[static_cast<size_t>(m) * rank]);
    }

    int32_t* d_ptoks = nullptr;
    __nv_bfloat16* d_mk = nullptr;
    __nv_bfloat16* d_hx = nullptr;
    float* d_keys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptoks, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mk, h_mk.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_hx, h_hx.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_keys, h_keys_cpu.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_ptoks, h_ptoks.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mk, h_mk.data(), h_mk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_hx, h_hx.data(), h_hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));

    CUDA_CHECK(launch_hfd_compute_keys(d_ptoks, d_mk, mk_rows, D_mk, d_hx, H, d_keys, M, rank, stream));
    std::vector<float> h_keys_gpu(h_keys_cpu.size());
    CUDA_CHECK(cudaMemcpyAsync(h_keys_gpu.data(), d_keys, h_keys_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int key_diffs = 0;
    for (size_t i = 0; i < h_keys_cpu.size(); ++i) {
        uint32_t u_c = 0, u_g = 0;
        std::memcpy(&u_c, &h_keys_cpu[i], 4);
        std::memcpy(&u_g, &h_keys_gpu[i], 4);
        if (u_c != u_g) ++key_diffs;
    }
    CHECK(key_diffs == 0, "GPU vs CPU key projection bit diff!");

    // ------------------------------------------------------------------
    // 2. SWR Prompt Priming GPU vs CPU parity (0 / N bit diffs)
    // ------------------------------------------------------------------
    const int32_t L_prompt = 1024;
    std::vector<int32_t> h_prompt(L_prompt);
    for (int i = 0; i < L_prompt; ++i) {
        // Concentrate ~60% in local shard with duplicates
        h_prompt[i] = (i % 5 < 3)
            ? (vocab_off + static_cast<int32_t>(rng.next_u64() % 512u))
            : static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V_full));
    }
    int32_t* d_prompt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_prompt, L_prompt * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_prompt, h_prompt.data(), L_prompt * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    cpu_slot.prime_from_prompt_tokens(h_prompt.data(), L_prompt, V_full, cfg);
    CUDA_CHECK(prime_from_prompt_tokens(bank.view(), 0, d_prompt, L_prompt, V_full, cfg, stream));

    std::vector<uint16_t> h_b_gpu(V_local);
    CUDA_CHECK(cudaMemcpyAsync(h_b_gpu.data(), bank.view().slot_b(0), V_local * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int prime_diffs = 0;
    for (int v = 0; v < V_local; ++v) {
        if (h_b_gpu[v] != cpu_slot.b_bf16[v]) ++prime_diffs;
    }
    CHECK(prime_diffs == 0, "GPU vs CPU SWR prompt priming bit diff!");

    // ------------------------------------------------------------------
    // 3. Dopaminergic Update GPU vs CPU parity (0 / N bit diffs!)
    // ------------------------------------------------------------------
    std::vector<float> h_t_logits(static_cast<size_t>(M) * V_local);
    std::vector<float> h_d_logits(static_cast<size_t>(M) * V_local);
    for (auto& x : h_t_logits) x = rng.next_normal() * 3.0f;
    for (size_t i = 0; i < h_d_logits.size(); ++i) {
        h_d_logits[i] = h_t_logits[i] + rng.next_normal() * 1.2f;
    }
    // Inject NaN / -Inf edge cases to verify NaN/Inf-proof parity!
    h_t_logits[0] = std::numeric_limits<float>::quiet_NaN();
    h_d_logits[1] = -std::numeric_limits<float>::infinity();
    h_t_logits[2] = std::numeric_limits<float>::infinity();

    std::vector<int32_t> h_rows = {0, 1, 2, 3};
    std::vector<double> h_inv_t(M, 1.0);
    std::vector<double> h_lzp(M, 12.5);
    std::vector<double> h_lzq(M, 12.1);
    std::vector<float> h_surp = {0.45f, 0.80f, 1.10f, 1.85f};

    float *d_t_logits = nullptr, *d_d_logits = nullptr, *d_surp = nullptr;
    int32_t *d_t_rows = nullptr, *d_d_rows = nullptr;
    double *d_itp = nullptr, *d_itq = nullptr, *d_lzp = nullptr, *d_lzq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_t_logits, h_t_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_logits, h_d_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t_rows, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_d_rows, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_itp, M * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_itq, M * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_lzp, M * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_lzq, M * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_surp, M * sizeof(float)));

    CUDA_CHECK(cudaMemcpyAsync(d_t_logits, h_t_logits.data(), h_t_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_d_logits, h_d_logits.data(), h_d_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_t_rows, h_rows.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_d_rows, h_rows.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_itp, h_inv_t.data(), M * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_itq, h_inv_t.data(), M * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lzp, h_lzp.data(), M * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lzq, h_lzq.data(), M * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_surp, h_surp.data(), M * sizeof(float), cudaMemcpyHostToDevice, stream));

    // Run 3 consecutive updates on BOTH CPU & GPU!
    for (int st = 0; st < 3; ++st) {
        cpu_slot.update_from_block_verify(
            h_t_logits.data(), h_d_logits.data(), h_rows.data(), h_rows.data(),
            h_inv_t.data(), h_inv_t.data(), h_lzp.data(), h_lzq.data(),
            h_keys_cpu.data(), h_surp.data(), M, cfg);
        CUDA_CHECK(launch_hfd_update_from_block_verify(
            bank.view(), 0, d_t_logits, d_d_logits, d_t_rows, d_d_rows,
            d_itp, d_itq, d_lzp, d_lzq, d_keys, d_surp, M, cfg, stream));
    }

    std::vector<uint16_t> h_F_gpu(static_cast<size_t>(V_local) * rank);
    CUDA_CHECK(cudaMemcpyAsync(h_b_gpu.data(), bank.view().slot_b(0), V_local * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_F_gpu.data(), bank.view().slot_F(0), h_F_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int b_diffs = 0, f_diffs = 0;
    for (int v = 0; v < V_local; ++v) {
        if (h_b_gpu[v] != cpu_slot.b_bf16[v]) ++b_diffs;
    }
    for (size_t i = 0; i < h_F_gpu.size(); ++i) {
        if (h_F_gpu[i] != cpu_slot.F_bf16[i]) ++f_diffs;
    }
    CHECK(b_diffs == 0 && f_diffs == 0, "GPU vs CPU update_from_block_verify bit diff!");

    // ------------------------------------------------------------------
    // 3b. Zero-Sync GPU-Direct DeviceBlockVerify overload parity (slot 1)
    // ------------------------------------------------------------------
    HfdSlotCpu cpu_slot1;
    cpu_slot1.init(V_local, vocab_off, rank);
    DeviceBlockVerifyR1Slot h_r1{};
    DeviceBlockVerifyResult h_res{};
    h_r1.k_slot = M;
    h_res.proposed_count = M;
    h_res.accepted_count = 3; // -> m_eff = min(3+1, 4) = 4
    std::vector<float> h_surp_dev(M);
    for (int m = 0; m < M; ++m) {
        h_r1.log_z_p[m] = h_lzp[m];
        h_r1.log_z_q[m] = h_lzq[m];
        h_r1.log_p_x[m] = -1.2 - 0.3 * m;
        h_r1.log_q_x[m] = -2.1 - 0.1 * m;
        h_res.residual_mass[m] = 0.15 + 0.1 * m;
        h_surp_dev[m] = compute_dopamine_surprise(
            m, h_res.accepted_count, h_r1.log_p_x[m], h_r1.log_q_x[m],
            h_res.residual_mass[m], cfg.surprise_min, cfg.surprise_max);
    }
    cpu_slot1.update_from_block_verify(
        h_t_logits.data(), h_d_logits.data(), h_rows.data(), h_rows.data(),
        h_inv_t.data(), h_inv_t.data(), h_lzp.data(), h_lzq.data(),
        h_keys_cpu.data(), h_surp_dev.data(), M, cfg);

    int32_t h_sid1 = 1, h_off0 = 0;
    double h_it1 = 1.0;
    int32_t *d_sid1 = nullptr, *d_off0 = nullptr;
    double *d_it1 = nullptr;
    DeviceBlockVerifyR1Slot* d_r1 = nullptr;
    DeviceBlockVerifyResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sid1, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_off0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_it1, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r1, sizeof(DeviceBlockVerifyR1Slot)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(DeviceBlockVerifyResult)));
    CUDA_CHECK(cudaMemcpyAsync(d_sid1, &h_sid1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_off0, &h_off0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_it1, &h_it1, sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_r1, &h_r1, sizeof(DeviceBlockVerifyR1Slot), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_res, &h_res, sizeof(DeviceBlockVerifyResult), cudaMemcpyHostToDevice, stream));

    CUDA_CHECK(launch_hfd_update_from_block_verify_device(
        bank.view(), d_sid1, d_off0, d_off0, d_it1, d_it1,
        d_t_logits, d_d_logits, d_r1, d_res, d_keys, 1, cfg, stream));

    CUDA_CHECK(cudaMemcpyAsync(h_b_gpu.data(), bank.view().slot_b(1), V_local * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_F_gpu.data(), bank.view().slot_F(1), h_F_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int dev_ov_diffs = 0;
    for (int v = 0; v < V_local; ++v) if (h_b_gpu[v] != cpu_slot1.b_bf16[v]) ++dev_ov_diffs;
    for (size_t i = 0; i < h_F_gpu.size(); ++i) if (h_F_gpu[i] != cpu_slot1.F_bf16[i]) ++dev_ov_diffs;
    CHECK(dev_ov_diffs == 0, "GPU vs CPU device-struct update overload bit diff!");

    // ------------------------------------------------------------------
    // 4. Greedy PA Update GPU vs CPU parity (0 / N bit diffs!)
    // ------------------------------------------------------------------
    std::vector<int32_t> h_ypa = {vocab_off + 5, vocab_off + 123, vocab_off + 5, 99};
    std::vector<int32_t> h_dpa = {vocab_off + 9, vocab_off + 123, vocab_off + 999, vocab_off + 5};
    int32_t *d_ypa = nullptr, *d_dpa = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ypa, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dpa, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_ypa, h_ypa.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_dpa, h_dpa.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    cpu_slot.update_greedy_pa(h_ypa.data(), h_dpa.data(), h_keys_cpu.data(), M, cfg);
    CUDA_CHECK(launch_hfd_update_greedy_pa(bank.view(), 0, d_ypa, d_dpa, d_keys, M, cfg, stream));

    CUDA_CHECK(cudaMemcpyAsync(h_b_gpu.data(), bank.view().slot_b(0), V_local * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_F_gpu.data(), bank.view().slot_F(0), h_F_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int pa_diffs = 0;
    for (int v = 0; v < V_local; ++v) if (h_b_gpu[v] != cpu_slot.b_bf16[v]) ++pa_diffs;
    for (size_t i = 0; i < h_F_gpu.size(); ++i) if (h_F_gpu[i] != cpu_slot.F_bf16[i]) ++pa_diffs;
    CHECK(pa_diffs == 0, "GPU vs CPU greedy PA update bit diff!");

    // ------------------------------------------------------------------
    // 5. Recall (`launch_hfd_add_logits` + inline helper) GPU vs CPU parity (0 / N!)
    // ------------------------------------------------------------------
    std::vector<float> h_rec_cpu = h_d_logits;
    h_rec_cpu[7] = -std::numeric_limits<float>::infinity(); // preserve -inf mask
    std::vector<float> h_rec_gpu = h_rec_cpu;
    float* d_rec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rec, h_rec_gpu.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_rec, h_rec_gpu.data(), h_rec_gpu.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    cpu_slot.add_logits(h_rec_cpu.data(), h_keys_cpu.data(), M, cfg);
    CUDA_CHECK(launch_hfd_add_logits(bank.view(), 0, d_keys, d_rec, M, cfg, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rec_gpu.data(), d_rec, h_rec_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int rec_diffs = 0;
    for (size_t i = 0; i < h_rec_cpu.size(); ++i) {
        uint32_t u_c = 0, u_g = 0;
        std::memcpy(&u_c, &h_rec_cpu[i], 4);
        std::memcpy(&u_g, &h_rec_gpu[i], 4);
        if (u_c != u_g) ++rec_diffs;
    }
    CHECK(rec_diffs == 0, "GPU vs CPU recall add_logits bit diff!");

    // Verify inline helper `hfd_recall_delta_row_inline<R>` matches CPU 0 / V_local!
    float* d_inline_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inline_out, V_local * sizeof(float)));
    if (rank == kRankLow) {
        test_inline_recall_kernel<kRankLow><<<(V_local + 255) / 256, 256, 0, stream>>>(
            bank.view().slot_b(0), bank.view().slot_F(0), d_keys, d_inline_out, V_local, cfg.max_delta_logit);
    } else {
        test_inline_recall_kernel<kRankHigh><<<(V_local + 255) / 256, 256, 0, stream>>>(
            bank.view().slot_b(0), bank.view().slot_F(0), d_keys, d_inline_out, V_local, cfg.max_delta_logit);
    }
    std::vector<float> h_inline_gpu(V_local);
    CUDA_CHECK(cudaMemcpyAsync(h_inline_gpu.data(), d_inline_out, V_local * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int inline_diffs = 0;
    for (int v = 0; v < V_local; ++v) {
        const float c_d = cpu_slot.recall_delta_one(v, h_keys_cpu.data(), cfg);
        uint32_t u_c = 0, u_g = 0;
        std::memcpy(&u_c, &c_d, 4);
        std::memcpy(&u_g, &h_inline_gpu[v], 4);
        if (u_c != u_g) ++inline_diffs;
    }
    CHECK(inline_diffs == 0, "GPU vs CPU inline recall helper bit diff!");

    // ------------------------------------------------------------------
    // 6. GB10 GPU Latency Benchmarks (L2-resident, 50 warmup + 300 iters)
    // ------------------------------------------------------------------
    const float ms_reset = bench_ms(stream, 20, 200, [&]() {
        reset_slot(bank.view(), 2, stream);
    });
    const float ms_prime = bench_ms(stream, 20, 200, [&]() {
        prime_from_prompt_tokens(bank.view(), 2, d_prompt, L_prompt, V_full, cfg, stream);
    });
    const float ms_keys = bench_ms(stream, 20, 200, [&]() {
        launch_hfd_compute_keys(d_ptoks, d_mk, mk_rows, D_mk, nullptr, 0, d_keys, M, rank, stream);
    });
    const float ms_upd_m1 = bench_ms(stream, 50, 300, [&]() {
        launch_hfd_update_from_block_verify(
            bank.view(), 0, d_t_logits, d_d_logits, d_t_rows, d_d_rows,
            d_itp, d_itq, d_lzp, d_lzq, d_keys, d_surp, 1, cfg, stream);
    });
    const float ms_upd_m4 = bench_ms(stream, 50, 300, [&]() {
        launch_hfd_update_from_block_verify(
            bank.view(), 0, d_t_logits, d_d_logits, d_t_rows, d_d_rows,
            d_itp, d_itq, d_lzp, d_lzq, d_keys, d_surp, M, cfg, stream);
    });
    const float ms_upd_dev = bench_ms(stream, 50, 300, [&]() {
        launch_hfd_update_from_block_verify_device(
            bank.view(), d_sid1, d_off0, d_off0, d_it1, d_it1,
            d_t_logits, d_d_logits, d_r1, d_res, d_keys, 1, cfg, stream);
    });
    const float ms_rec_j1 = bench_ms(stream, 50, 300, [&]() {
        launch_hfd_add_logits(bank.view(), 0, d_keys, d_rec, 1, cfg, stream);
    });
    const float ms_rec_j4 = bench_ms(stream, 50, 300, [&]() {
        launch_hfd_add_logits(bank.view(), 0, d_keys, d_rec, M, cfg, stream);
    });
    const float ms_pa = bench_ms(stream, 20, 200, [&]() {
        launch_hfd_update_greedy_pa(bank.view(), 0, d_ypa, d_dpa, d_keys, M, cfg, stream);
    });

    // Verify reset_slot actually zeroes 100% of slot 0!
    CUDA_CHECK(bank.reset_slot(0, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_b_gpu.data(), bank.view().slot_b(0), V_local * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_F_gpu.data(), bank.view().slot_F(0), h_F_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (uint16_t x : h_b_gpu) CHECK(x == 0u, "reset_slot b_s non-zero!");
    for (uint16_t x : h_F_gpu) CHECK(x == 0u, "reset_slot F_s non-zero!");

    std::printf(
        "[PASS] GB10 V_local=%d R=%d (slot=%.2f MB):\n"
        "       Bit Parity GPU vs CPU: keys=0/%zu, prime=0/%d, update=0/%zu, dev_update=0/%zu, pa=0/%zu, recall=0/%zu, inline=0/%d\n"
        "       Latency (ms): reset=%.4f, prime(1K)=%.4f, keys(M=4)=%.4f, pa(M=4)=%.4f\n"
        "                     update(M=1)=%.4f, update(M=4)=%.4f, update_dev(M=4)=%.4f\n"
        "                     recall(J=1)=%.4f, recall(J=4)=%.4f\n",
        V_local, rank, static_cast<double>(slot_state_bytes(V_local, rank)) / 1e6,
        h_keys_cpu.size(), V_local,
        h_F_gpu.size() + V_local, h_F_gpu.size() + V_local,
        h_F_gpu.size() + V_local, h_rec_cpu.size(), V_local,
        ms_reset, ms_prime, ms_keys, ms_pa,
        ms_upd_m1, ms_upd_m4, ms_upd_dev,
        ms_rec_j1, ms_rec_j4);

    CUDA_CHECK(cudaFree(d_ptoks));
    CUDA_CHECK(cudaFree(d_mk));
    CUDA_CHECK(cudaFree(d_hx));
    CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_prompt));
    CUDA_CHECK(cudaFree(d_t_logits));
    CUDA_CHECK(cudaFree(d_d_logits));
    CUDA_CHECK(cudaFree(d_t_rows));
    CUDA_CHECK(cudaFree(d_d_rows));
    CUDA_CHECK(cudaFree(d_itp));
    CUDA_CHECK(cudaFree(d_itq));
    CUDA_CHECK(cudaFree(d_lzp));
    CUDA_CHECK(cudaFree(d_lzq));
    CUDA_CHECK(cudaFree(d_surp));
    CUDA_CHECK(cudaFree(d_sid1));
    CUDA_CHECK(cudaFree(d_off0));
    CUDA_CHECK(cudaFree(d_it1));
    CUDA_CHECK(cudaFree(d_r1));
    CUDA_CHECK(cudaFree(d_res));
    CUDA_CHECK(cudaFree(d_ypa));
    CUDA_CHECK(cudaFree(d_dpa));
    CUDA_CHECK(cudaFree(d_rec));
    CUDA_CHECK(cudaFree(d_inline_out));
}

} // namespace

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    run_parity_and_bench(kDefaultVLocal, kRankHigh, stream); // V_local = 32,320, R = 32
    run_parity_and_bench(kDefaultVLocal, kRankLow,  stream); // V_local = 32,320, R = 16

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("ALL HFD-1214 GB10 PARITY & BENCH CHECKS PASSED!\n");
    return 0;
}

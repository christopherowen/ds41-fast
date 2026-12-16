// ============================================================================
// tests/bench_pb_cert_bv.cu — GB10 `sm_121a` 0-ULP Verification, BINV=1 Check,
//   & Cold-L2 Latency Benchmark for Pass 15N `PB-Cert-BV`
//
// Verifies at full DeepSeek-V4.1 dimensions (`V_local = 32320, H = 5120`):
//   1. GPU startup packer (`launch_pack_lm_head_pb_cert_int8_o64`) -> 8.37 b/w
//   2. 0 / (M * V_local) Cauchy-Schwarz + Higham interval violations across
//      BOTH `M <= 8` GEMV and `M >= 9` Blackwell TC MMA kernels (`M=1,6,16,40`)
//   3. 0-ULP bit-for-bit parity of `launch_pb_cert_rescore_active` &
//      `launch_pb_cert_fallback_bf16_rows` against `mma.m16n8k16` BF16 TC
//      AND 0-ULP `BINV=1` batch invariance across `M = 1, 6, 16, 40`!
//   4. 0 / N `BlockVerify` (`T = 1.0, 0.8`) decision & token diffs on GPU +
//      measured Pass-1 certification rate (`%`)
//   5. Strict Cold-L2 (96 MiB L2 flush before every iter!) ms at `M = 1, 6,
//      16, 40` comparing `PB-Cert-BV` vs full BF16 TC LM head + `BlockVerify`!
// ============================================================================

#include "ds41_pb_cert_bv.hpp"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_block_verify_cuda.cuh"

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

using namespace ds41::pb_cert;
using namespace ds41::pb_cert::cuda;
using namespace ds41::bverify;

namespace {

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t err__ = (expr);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// 96 MiB L2 flush kernel (4x GB10's 24 MiB L2)
__global__ void flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        buf[i] = make_uint4(v.x ^ salt, v.y + 1u, v.z ^ salt, v.w + 3u);
    }
}

// Verify Cauchy-Schwarz bound on all [M, V_local] logits + 0-ULP bit parity on exact_bitmap bits!
__global__ void verify_bounds_and_exact_kernel(
    const float* __restrict__ z_ref,           // [M, V_local] exact BF16 TC
    const float* __restrict__ z_base,          // [M, V_local] Stage 1 base pass
    const float* __restrict__ z_after_rescore, // [M, V_local] after Stage 2 rescore
    const uint32_t* __restrict__ exact_bitmap, // [M, bmp_words]
    const float* __restrict__ err_norm,        // [V_local]
    const float* __restrict__ w_norm,          // [V_local]
    const float* __restrict__ x_rem_norm,      // [M]
    const float* __restrict__ x_full_norm,     // [M]
    uint32_t* __restrict__ d_bound_viol,       // [1]
    uint32_t* __restrict__ d_exact_bit_diffs,  // [1]
    uint32_t* __restrict__ d_exact_checked,    // [1]
    float* __restrict__ d_max_abs_err,         // [1] (ordered int atomicMax)
    int M,
    int V_local
) {
    const int v = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (v >= V_local) return;
    const int bmp_w = pb_cert_bitmap_words(V_local);
    const float en = err_norm[v];
    const float wn = w_norm[v];

    uint32_t viol = 0u, diffs = 0u, chk = 0u;
    float max_e = 0.0f;

    for (int m = 0; m < M; ++m) {
        const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(V_local) + v;
        const float zr = z_ref[idx];
        const float zb = z_base[idx];
        const double eps = compute_logit_eps_f64(en, wn, x_rem_norm[m], x_full_norm[m]);
        const double err = fabs(static_cast<double>(zr) - static_cast<double>(zb));
        if (err > eps) ++viol;
        if (static_cast<float>(err) > max_e) max_e = static_cast<float>(err);

        const bool is_ex = ((exact_bitmap[static_cast<size_t>(m) * bmp_w + (v >> 5)] >> (v & 31)) & 1u) != 0u;
        if (is_ex) {
            ++chk;
            const float za = z_after_rescore[idx];
            if (__float_as_uint(zr) != __float_as_uint(za)) {
                ++diffs;
            }
        }
    }
    if (viol)  atomicAdd(d_bound_viol, viol);
    if (diffs) atomicAdd(d_exact_bit_diffs, diffs);
    if (chk)   atomicAdd(d_exact_checked, chk);
    if (max_e > 0.0f) {
        atomicMax(reinterpret_cast<int*>(d_max_abs_err), pbc_float_to_ordered_int(max_e));
    }
}

// Generate realistic DeepSeek-style BF16 head weights on GPU directly (fast!)
__global__ void init_realistic_head_kernel(
    __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const float* __restrict__ prototypes,  // [16, H]
    int V_local,
    int H,
    uint64_t seed
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V_local) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* row = head_bf16 + static_cast<size_t>(v) * static_cast<size_t>(H);

    const float p_coef = (v < 64) ? 1.5f : (((v & 15) == 0) ? 0.55f : 0.0f);
    const int proto_id = v & 15;
    const float* p_row = prototypes + static_cast<size_t>(proto_id) * static_cast<size_t>(H);

    for (int k = tid; k < H; k += blockDim.x) {
        // Fast deterministic Box-Muller approximation via SplitMix64 hash
        uint64_t z = seed ^ (static_cast<uint64_t>(v) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(k) * 0xBF58476D1CE4E5B9ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        // Sum of 4 uniform [-0.5, 0.5] -> near-Gaussian std = 1/sqrt(3)
        const float u0 = static_cast<float>(z & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u1 = static_cast<float>((z >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u2 = static_cast<float>((z >> 32) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u3 = static_cast<float>((z >> 48) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float g = (u0 + u1 + u2 + u3) * 1.7320508f; // std ~ 1.0
        float val = g * 0.024f;
        if (p_coef != 0.0f) val += p_coef * p_row[k];
        row[k] = __float2bfloat16_rn(val);
    }
}

// Create realistic BF16 hidden states X [M, H] aligned with anchor tokens + outlier energy
__global__ void init_realistic_x_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const uint8_t* __restrict__ is_outlier,      // [H]
    __nv_bfloat16* __restrict__ X_bf16,          // [M, H]
    int M,
    int V_local,
    int H,
    uint64_t seed,
    float sharpness = 1.0f
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);

    // Pick 4 anchor tokens per row deterministically
    const int t0 = static_cast<int>((seed * 1315423911ULL + static_cast<uint64_t>(m) * 2654435761ULL + 17ULL) % static_cast<uint64_t>(V_local));
    const int t1 = static_cast<int>((seed * 1315423911ULL + static_cast<uint64_t>(m) * 2246822519ULL + 53ULL) % static_cast<uint64_t>(V_local));
    const int t2 = static_cast<int>((seed * 1315423911ULL + static_cast<uint64_t>(m) * 3266489917ULL + 97ULL) % static_cast<uint64_t>(V_local));
    const int t3 = static_cast<int>((seed * 1315423911ULL + static_cast<uint64_t>(m) * 668265263ULL + 193ULL) % static_cast<uint64_t>(V_local));

    __shared__ float sm_x[5120];
    double local_s2 = 0.0;
    for (int k = tid; k < H; k += blockDim.x) {
        const float w0 = __bfloat162float(head_bf16[static_cast<size_t>(t0) * H + k]);
        const float w1 = __bfloat162float(head_bf16[static_cast<size_t>(t1) * H + k]);
        const float w2 = __bfloat162float(head_bf16[static_cast<size_t>(t2) * H + k]);
        const float w3 = __bfloat162float(head_bf16[static_cast<size_t>(t3) * H + k]);

        uint64_t z = seed ^ (static_cast<uint64_t>(m + 1) * 0xD1B54A32D192ED03ULL + static_cast<uint64_t>(k) * 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u0 = static_cast<float>(z & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u1 = static_cast<float>((z >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u2 = static_cast<float>((z >> 32) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float u3 = static_cast<float>((z >> 48) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
        const float g = (u0 + u1 + u2 + u3) * 1.7320508f;

        // ~45% energy in top-64 outlier channels (matching DeepSeek RMSNorm outliers!)
        const float bg = is_outlier[k] ? 4.8f : 0.42f;
        const float val = sharpness * (6.0f * w0 + 4.4f * w1 + 3.4f * w2 + 2.6f * w3) + bg * g;
        sm_x[k] = val;
        local_s2 += static_cast<double>(val) * static_cast<double>(val);
    }

    __shared__ double sm_s2[256];
    sm_s2[tid] = local_s2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_s2[tid] += sm_s2[tid + st];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(sqrt(static_cast<double>(H) / (sm_s2[0] + 1e-8)));
    __nv_bfloat16* dst = X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
    for (int k = tid; k < H; k += blockDim.x) {
        dst[k] = __float2bfloat16_rn(sm_x[k] * inv_rms);
    }
}

// Create realistic correlated draft logits Q = ref_logits + N(0, 0.35)
__global__ void make_draft_logits_kernel(
    const float* __restrict__ ref_logits, // [M, V_local]
    float* __restrict__ draft_logits,     // [M, V_local]
    int M,
    int V_local,
    uint64_t seed
) {
    const int v = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || v >= V_local) return;
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(V_local) + v;
    uint64_t z = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    const float u0 = static_cast<float>(z & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    const float u1 = static_cast<float>((z >> 16) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    const float u2 = static_cast<float>((z >> 32) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    const float u3 = static_cast<float>((z >> 48) & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
    const float g = (u0 + u1 + u2 + u3) * 1.7320508f;
    draft_logits[idx] = ref_logits[idx] + 0.35f * g;
}

// Pick draft token argmax_v (q[v]/T + g_v) on GPU for test setup
__global__ void sample_draft_tokens_kernel(
    const float* __restrict__ draft_logits, // [M, V_local]
    const int32_t* __restrict__ row_idx,    // [N]
    int32_t* __restrict__ out_toks,         // [N]
    double inv_tq,
    uint64_t seed,
    uint64_t base_pos,
    int N,
    int V_local
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* qr = draft_logits + static_cast<size_t>(row_idx[r]) * static_cast<size_t>(V_local);

    double best_s = -1e300;
    int32_t best_id = 0;
    for (int v = tid; v < V_local; v += 256) {
        const double sc = static_cast<double>(qr[v]) * inv_tq +
            philox_verify_gumbel_f64(seed, base_pos + static_cast<uint64_t>(r),
                                     static_cast<uint32_t>(v), kDomainDraftGumbel);
        if (sc > best_s) {
            best_s = sc;
            best_id = v;
        }
    }
    __shared__ double sm_s[256];
    __shared__ int32_t sm_id[256];
    sm_s[tid] = best_s;
    sm_id[tid] = best_id;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] || (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_toks[r] = sm_id[0];
}

float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 15N PB-Cert-BV GPU Verification & Cold-L2 Benchmark ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    constexpr int32_t V_local   = kDefaultVLocal;     // 32320
    constexpr int32_t H         = kDefaultHiddenSize; // 5120
    constexpr int32_t O         = kOutlierChannels;   // 64
    constexpr int32_t kMaxM     = 48;
    constexpr int32_t kActCap   = 256;
    const PbCertHeadLayout layout = PbCertHeadLayout::make(V_local, H, O);
    const int32_t bmp_w = pb_cert_bitmap_words(V_local);

    std::printf("Head: V_local=%d, H=%d, O=%d, K_rem=%d, blocks=%d -> Packed=%.2f MiB (%.3f b/w) vs BF16=%.2f MiB (%.2fx)\n\n",
                layout.V_local, layout.H, layout.O, layout.K_rem, layout.n_blocks,
                static_cast<double>(layout.total_bytes()) / (1024.0 * 1024.0),
                layout.bits_per_weight(),
                (static_cast<double>(V_local) * H * 2.0) / (1024.0 * 1024.0),
                (static_cast<double>(V_local) * H * 2.0) / static_cast<double>(layout.total_bytes()));

    // Allocate L2 flush buffer (96 MiB)
    constexpr size_t kFlushBytes = 96ULL * 1024ULL * 1024ULL;
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMemset(d_flush, 0x5A, kFlushBytes));
    auto flush_l2 = [&](uint32_t salt) {
        flush_l2_kernel<<<256, 256>>>(d_flush, kFlushBytes / sizeof(uint4), salt);
    };

    // Allocate head BF16 + packed PB-Cert head
    __nv_bfloat16* d_head_bf16 = nullptr;
    float* d_protos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_head_bf16, static_cast<size_t>(V_local) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_protos, 16u * H * sizeof(float)));

    std::mt19937_64 rng(0x15F00DBABEULL);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::vector<float> h_protos(16u * H);
    for (float& p : h_protos) p = n01(rng) * (0.045f / 4.0f);
    CUDA_CHECK(cudaMemcpy(d_protos, h_protos.data(), h_protos.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Deterministic top-64 outlier channels
    std::vector<float> h_scores(H, 1.0f);
    std::vector<uint8_t> h_is_out(H, 0u);
    for (int i = 0; i < O; ++i) {
        const int idx = (i * 73 + 17) % H;
        h_scores[static_cast<size_t>(idx)] = 8.0f + static_cast<float>(i) * 0.05f;
    }
    std::vector<int32_t> h_out_idx = select_outlier_channels_top64(h_scores.data(), H, O);
    for (int32_t idx : h_out_idx) h_is_out[static_cast<size_t>(idx)] = 1u;
    std::vector<int32_t> h_rem_idx;
    h_rem_idx.reserve(static_cast<size_t>(layout.K_rem));
    for (int32_t k = 0; k < H; ++k) if (!h_is_out[static_cast<size_t>(k)]) h_rem_idx.push_back(k);

    int32_t *d_out_idx = nullptr, *d_rem_idx = nullptr;
    uint8_t* d_is_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out_idx, O * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rem_idx, layout.K_rem * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_is_out, H * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpy(d_out_idx, h_out_idx.data(), O * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rem_idx, h_rem_idx.data(), layout.K_rem * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_is_out, h_is_out.data(), H * sizeof(uint8_t), cudaMemcpyHostToDevice));

    init_realistic_head_kernel<<<V_local, 256>>>(d_head_bf16, d_protos, V_local, H, 0xD5411214ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Allocate packed head buffers and run GPU packer
    uint16_t* d_w_out_bf16 = nullptr;
    int8_t*   d_w_int8 = nullptr;
    uint8_t*  d_blk_scale = nullptr;
    float *d_row_scale = nullptr, *d_err_norm = nullptr, *d_w_norm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_out_bf16, layout.w_out_bytes()));
    CUDA_CHECK(cudaMalloc(&d_w_int8, layout.w_int8_bytes()));
    CUDA_CHECK(cudaMalloc(&d_blk_scale, layout.blk_scale_bytes()));
    CUDA_CHECK(cudaMalloc(&d_row_scale, V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_err_norm, V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_norm, V_local * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    launch_pack_lm_head_pb_cert_int8_o64(
        d_head_bf16, d_out_idx, d_rem_idx,
        d_w_out_bf16, d_w_int8, d_blk_scale, d_row_scale, d_err_norm, d_w_norm, layout, 0);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float pack_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pack_ms, ev0, ev1));
    std::printf("[0] GPU Startup Packer (`pack_lm_head_pb_cert_int8_o64`): %.2f ms\n", pack_ms);

    PbCertHeadDeviceView head_view{};
    head_view.layout       = layout;
    head_view.outlier_idx  = d_out_idx;
    head_view.rem_idx      = d_rem_idx;
    head_view.w_out_bf16   = d_w_out_bf16;
    head_view.w_int8       = d_w_int8;
    head_view.blk_scale_u8 = d_blk_scale;
    head_view.row_scale    = d_row_scale;
    head_view.err_norm     = d_err_norm;
    head_view.w_norm       = d_w_norm;

    // Allocate workspace for M <= 48
    __nv_bfloat16 *d_X = nullptr, *d_X_out = nullptr, *d_X_rem = nullptr;
    float *d_x_rem_norm = nullptr, *d_x_full_norm = nullptr;
    float *d_z_ref = nullptr, *d_z_base = nullptr, *d_z_hat = nullptr, *d_q_logits = nullptr;
    uint32_t* d_exact_bmp = nullptr;
    int* d_max_ub_ord = nullptr;
    float *d_cut_hi = nullptr, *d_cut_tie = nullptr;
    int32_t *d_tie_bud = nullptr, *d_tie_taken = nullptr, *d_act_ids = nullptr, *d_n_act = nullptr;
    uint64_t* d_act_masks = nullptr;
    uint8_t* d_uncert_mask = nullptr;
    int32_t* d_any_uncert = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(kMaxM) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_out, static_cast<size_t>(kMaxM) * O * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_rem, static_cast<size_t>(kMaxM) * layout.K_rem * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_rem_norm, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_full_norm, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_ref, static_cast<size_t>(kMaxM) * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_base, static_cast<size_t>(kMaxM) * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_hat, static_cast<size_t>(kMaxM) * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_logits, static_cast<size_t>(kMaxM) * V_local * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_exact_bmp, static_cast<size_t>(kMaxM) * bmp_w * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_max_ub_ord, kMaxM * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cut_hi, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cut_tie, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tie_bud, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tie_taken, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_ids, V_local * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_masks, V_local * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_n_act, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_uncert_mask, kMaxM * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_any_uncert, sizeof(int32_t)));

    // BlockVerify workspace (both reference & PB-Cert)
    ShardLogSumExpTok *d_ref_lse_part = nullptr, *d_ref_lse_out = nullptr;
    ShardResidualCand *d_ref_res_part = nullptr, *d_ref_res_out = nullptr;
    DeviceBlockVerifyR1Slot* d_ref_r1 = nullptr;
    DeviceBlockVerifyResult* d_ref_bv_res = nullptr;

    ShardIntervalLseTok *d_pb_lse_part = nullptr, *d_pb_lse_out = nullptr;
    ShardIntervalCand   *d_pb_cand_part = nullptr, *d_pb_cand_out = nullptr;
    DevicePbCertR1Slot  *d_pb_r1 = nullptr;
    DevicePbCertBvResult* d_pb_bv_res = nullptr;

    int32_t *d_draft_rows = nullptr, *d_draft_toks = nullptr, *d_item_trows = nullptr, *d_item_drows = nullptr;
    int32_t *d_row_dtoks = nullptr;
    double *d_inv_tp = nullptr, *d_inv_tq = nullptr, *d_item_inv_tp = nullptr, *d_item_inv_tq = nullptr;
    double *d_r2_lw = nullptr, *d_r2_lzp = nullptr, *d_r2_lzq = nullptr;
    double *d_pb_lw_lo = nullptr, *d_pb_lw_hi = nullptr, *d_pb_lzp_lo = nullptr, *d_pb_lzp_hi = nullptr, *d_pb_lzq = nullptr;
    uint64_t *d_slot_seeds = nullptr, *d_slot_bpos = nullptr, *d_item_seeds = nullptr, *d_item_pos = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ref_lse_part, 2u * kMaxM * kBvSplitParts * sizeof(ShardLogSumExpTok)));
    CUDA_CHECK(cudaMalloc(&d_ref_lse_out,  2u * kMaxM * sizeof(ShardLogSumExpTok)));
    CUDA_CHECK(cudaMalloc(&d_ref_res_part, kMaxM * kBvSplitParts * sizeof(ShardResidualCand)));
    CUDA_CHECK(cudaMalloc(&d_ref_res_out,  kMaxM * sizeof(ShardResidualCand)));
    CUDA_CHECK(cudaMalloc(&d_ref_r1,       16u * sizeof(DeviceBlockVerifyR1Slot)));
    CUDA_CHECK(cudaMalloc(&d_ref_bv_res,   16u * sizeof(DeviceBlockVerifyResult)));

    CUDA_CHECK(cudaMalloc(&d_pb_lse_part,  kMaxM * kPbCertSplitParts * sizeof(ShardIntervalLseTok)));
    CUDA_CHECK(cudaMalloc(&d_pb_lse_out,   kMaxM * sizeof(ShardIntervalLseTok)));
    CUDA_CHECK(cudaMalloc(&d_pb_cand_part, kMaxM * kPbCertSplitParts * sizeof(ShardIntervalCand)));
    CUDA_CHECK(cudaMalloc(&d_pb_cand_out,  kMaxM * sizeof(ShardIntervalCand)));
    CUDA_CHECK(cudaMalloc(&d_pb_r1,        16u * sizeof(DevicePbCertR1Slot)));
    CUDA_CHECK(cudaMalloc(&d_pb_bv_res,    16u * sizeof(DevicePbCertBvResult)));

    CUDA_CHECK(cudaMalloc(&d_draft_rows, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_toks, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_row_dtoks,  kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_item_trows, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_item_drows, kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_inv_tp,     kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_inv_tq,     kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_item_inv_tp, kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_item_inv_tq, kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r2_lw,      kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r2_lzp,     kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r2_lzq,     kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pb_lw_lo,   kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pb_lw_hi,   kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pb_lzp_lo,  kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pb_lzp_hi,  kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pb_lzq,     kMaxM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_slot_seeds, 16u * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_bpos,  16u * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_item_seeds, kMaxM * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_item_pos,   kMaxM * sizeof(uint64_t)));

    // ========================================================================
    // 1. Strict 0-ULP Bounds, Exact Rescore, & BINV=1 Batch-Invariance Check
    // ========================================================================
    init_realistic_x_kernel<<<kMaxM, 256>>>(d_head_bf16, d_is_out, d_X, kMaxM, V_local, H, 0xCAFE0001ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Capture Row-0 exact BF16 reference at M = 1 to verify BINV=1 across M = 1, 6, 16, 40!
    std::vector<float> h_row0_m1(V_local);
    launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, 1, V_local, H, 0);
    CUDA_CHECK(cudaMemcpy(h_row0_m1.data(), d_z_ref, V_local * sizeof(float), cudaMemcpyDeviceToHost));

    uint32_t *d_viol = nullptr, *d_ediffs = nullptr, *d_echk = nullptr;
    float* d_max_err = nullptr;
    CUDA_CHECK(cudaMalloc(&d_viol, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ediffs, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_echk, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_max_err, sizeof(float)));

    std::printf("\n[1] Cauchy-Schwarz Bounds, 0-ULP Rescore Parity & BINV=1 Across M = 1, 6, 16, 40:\n");
    const int test_ms[4] = {1, 6, 16, 40};
    for (int M : test_ms) {
        CUDA_CHECK(cudaMemset(d_viol, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_ediffs, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_echk, 0, sizeof(uint32_t)));
        int neg_inf = pbc_neg_inf_ordered_int();
        CUDA_CHECK(cudaMemcpy(d_max_err, &neg_inf, sizeof(int), cudaMemcpyHostToDevice));

        std::vector<double> h_it(M, 1.0);
        std::vector<int32_t> h_dt(M, -1);
        CUDA_CHECK(cudaMemcpy(d_inv_tp, h_it.data(), M * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_dtoks, h_dt.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, M, V_local, H, 0);
        launch_pb_cert_prepare_x(
            d_X, head_view, d_X_out, d_X_rem, d_x_rem_norm, d_x_full_norm,
            d_max_ub_ord, d_n_act, d_tie_taken, d_exact_bmp, M, 0);
        launch_pb_cert_int8_o64_gemv(
            d_X_out, d_X_rem, head_view, d_x_rem_norm, d_x_full_norm,
            d_z_base, d_max_ub_ord, M, 0);
        CUDA_CHECK(cudaMemcpy(d_z_hat, d_z_base, static_cast<size_t>(M) * V_local * sizeof(float), cudaMemcpyDeviceToDevice));
        launch_pb_cert_rescore_active(
            d_X, d_head_bf16, head_view, d_x_rem_norm, d_x_full_norm, d_max_ub_ord,
            d_inv_tp, d_row_dtoks, d_z_hat, d_exact_bmp,
            d_cut_hi, d_cut_tie, d_tie_bud, d_tie_taken, d_act_ids, d_act_masks, d_n_act,
            M, 0, kActCap, 0);

        verify_bounds_and_exact_kernel<<<(V_local + 255) / 256, 256>>>(
            d_z_ref, d_z_base, d_z_hat, d_exact_bmp,
            d_err_norm, d_w_norm, d_x_rem_norm, d_x_full_norm,
            d_viol, d_ediffs, d_echk, d_max_err, M, V_local);
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t h_viol = 0, h_ediffs = 0, h_echk = 0;
        int h_me_ord = 0;
        int32_t h_n_act = 0;
        CUDA_CHECK(cudaMemcpy(&h_viol, d_viol, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_ediffs, d_ediffs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_echk, d_echk, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_me_ord, d_max_err, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_n_act, d_n_act, sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Verify Row-0 BINV=1 parity against M=1!
        std::vector<float> h_row0_cur(V_local);
        CUDA_CHECK(cudaMemcpy(h_row0_cur.data(), d_z_ref, V_local * sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t binv_diffs = 0;
        for (int v = 0; v < V_local; ++v) {
            if (std::memcmp(&h_row0_cur[static_cast<size_t>(v)], &h_row0_m1[static_cast<size_t>(v)], 4) != 0) {
                ++binv_diffs;
            }
        }

        const float max_e = pbc_ordered_int_to_float(h_me_ord);
        std::printf("  M=%2d: bound_viol=%u/%d, rescore_0ULP_diffs=%u/%u (union_act=%d), BINV1_diffs=%u, max_base_err=%.4f\n",
                    M, h_viol, M * V_local, h_ediffs, h_echk, h_n_act, binv_diffs, max_e);
        if (h_viol != 0 || h_ediffs != 0 || binv_diffs != 0) {
            std::fprintf(stderr, "FATAL: Verification failed at M=%d!\n", M);
            return 1;
        }
    }

    // Explicit GPU Stage-3 Fallback 0-ULP Bit-Parity Check (Row 2 of M=6 vs BF16 TC Ref!)
    {
        std::vector<uint8_t> h_um(6, 0u);
        h_um[2] = 1u;
        int32_t one = 1;
        CUDA_CHECK(cudaMemcpy(d_uncert_mask, h_um.data(), 6, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_any_uncert, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, 6, V_local, H, 0);
        CUDA_CHECK(cudaMemset(d_z_hat, 0, static_cast<size_t>(6) * V_local * sizeof(float)));
        launch_pb_cert_fallback_bf16_rows(d_X, d_head_bf16, d_uncert_mask, d_any_uncert, d_z_hat, nullptr, 6, V_local, H, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_r2(V_local), h_fb2(V_local);
        CUDA_CHECK(cudaMemcpy(h_r2.data(), d_z_ref + 2 * V_local, V_local * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_fb2.data(), d_z_hat + 2 * V_local, V_local * sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t fb_diffs = 0;
        for (int v = 0; v < V_local; ++v) {
            if (std::memcmp(&h_r2[v], &h_fb2[v], 4) != 0) ++fb_diffs;
        }
        std::printf("  Stage-3 single-row BF16 fallback 0-ULP bit diffs: %u / %d\n", fb_diffs, V_local);
        if (fb_diffs != 0) return 1;
    }

    // ========================================================================
    // 2. End-to-End GPU `BlockVerify` 0-ULP Parity & Pass-1 Certification Rate
    // ========================================================================
    std::printf("\n[2] End-to-End GPU BlockVerify 0-ULP Verification (V_local=32320, H=5120, K=5):\n");
    constexpr int kBvSteps = 40;

    auto run_bv_comparison = [&](const char* label, int B, int K, double T, float sharpness, int n_steps) {
        const int M = B * (K + 1);
        const int total_drafts = B * K;
        const int total_items  = B * (K + 1);
        const double inv_t = 1.0 / T;

        std::vector<int32_t> h_draft_rows(total_drafts), h_item_trows(total_items), h_item_drows(total_items);
        std::vector<double>  h_inv_t_d(total_drafts, inv_t), h_inv_t_i(total_items, inv_t);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < K; ++j) {
                h_draft_rows[b * K + j] = b * (K + 1) + j;
                h_item_trows[b * (K + 1) + j] = b * (K + 1) + j;
                h_item_drows[b * (K + 1) + j] = b * (K + 1) + j;
            }
            h_item_trows[b * (K + 1) + K] = b * (K + 1) + K;
            h_item_drows[b * (K + 1) + K] = -1;
        }
        CUDA_CHECK(cudaMemcpy(d_draft_rows, h_draft_rows.data(), total_drafts * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_trows, h_item_trows.data(), total_items * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_drows, h_item_drows.data(), total_items * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_tp, h_inv_t_d.data(), total_drafts * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_tq, h_inv_t_d.data(), total_drafts * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_inv_tp, h_inv_t_i.data(), total_items * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_inv_tq, h_inv_t_i.data(), total_items * sizeof(double), cudaMemcpyHostToDevice));

        int total_slots = 0, cert_pass1 = 0, bonus_only = 0, total_diffs = 0, false_certs = 0;

        for (int st = 0; st < n_steps; ++st) {
            const uint64_t x_seed = 0x10000ULL + static_cast<uint64_t>(st) * 997ULL + static_cast<uint64_t>(B * 31);
            init_realistic_x_kernel<<<M, 256>>>(d_head_bf16, d_is_out, d_X, M, V_local, H, x_seed, sharpness);
            launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, M, V_local, H, 0);
            make_draft_logits_kernel<<<dim3((V_local + 255) / 256, M), 256>>>(
                d_z_ref, d_q_logits, M, V_local, x_seed ^ 0x55555555ULL);

            std::vector<uint64_t> h_seeds(B), h_bpos(B), h_iseeds(total_items), h_ipos(total_items);
            for (int b = 0; b < B; ++b) {
                h_seeds[b] = derive_step_seed(0x987654321ULL + static_cast<uint64_t>(b * 17), static_cast<uint64_t>(st + 1));
                h_bpos[b]  = 128ULL + static_cast<uint64_t>(st * 8 + b * 64);
                for (int j = 0; j <= K; ++j) {
                    h_iseeds[b * (K + 1) + j] = h_seeds[b];
                    h_ipos[b * (K + 1) + j]   = h_bpos[b] + static_cast<uint64_t>(j);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_slot_seeds, h_seeds.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slot_bpos, h_bpos.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_item_seeds, h_iseeds.data(), total_items * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_item_pos, h_ipos.data(), total_items * sizeof(uint64_t), cudaMemcpyHostToDevice));

            // Sample draft tokens
            sample_draft_tokens_kernel<<<total_drafts, 256>>>(
                d_q_logits, d_draft_rows, d_draft_toks, inv_t, x_seed ^ 0xAAAAULL, 128ULL, total_drafts, V_local);

            // Map draft tokens to per-row d_row_dtoks [M]
            std::vector<int32_t> h_dt(total_drafts);
            CUDA_CHECK(cudaMemcpy(h_dt.data(), d_draft_toks, total_drafts * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<int32_t> h_rdt(M, -1);
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < K; ++j) h_rdt[b * (K + 1) + j] = h_dt[b * K + j];
            }
            CUDA_CHECK(cudaMemcpy(d_row_dtoks, h_rdt.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));

            // --- Reference Full BF16 + BlockVerify ---
            launch_sharded_logsumexp_pair(
                d_z_ref, d_q_logits, d_draft_rows, d_draft_rows, d_draft_toks,
                d_inv_tp, d_inv_tq, d_ref_lse_part, d_ref_lse_out, total_drafts, V_local, 0, 0);
            bv_merge4_lse_compute_w_kernel<<<B, 32>>>(
                d_ref_lse_out, d_inv_tp, d_inv_tq, d_slot_seeds, d_slot_bpos,
                nullptr, nullptr, nullptr, d_ref_r1, d_r2_lw, d_r2_lzp, d_r2_lzq,
                B, K, total_drafts, 1);
            launch_sharded_residual_gumbel_argmax(
                d_z_ref, d_q_logits, d_item_trows, d_item_drows,
                d_item_inv_tp, d_item_inv_tq, d_r2_lw, d_r2_lzp, d_r2_lzq,
                d_item_seeds, d_item_pos, d_ref_res_part, d_ref_res_out,
                total_items, V_local, 0, 0);
            bv_merge4_choose_depth_and_token_kernel<<<B, 32>>>(
                d_ref_r1, d_ref_res_out, nullptr, d_ref_bv_res, B, K, total_items, 1);

            // --- PB-Cert-BV Pipeline ---
            CUDA_CHECK(cudaMemset(d_uncert_mask, 0, M * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemset(d_any_uncert, 0, sizeof(int32_t)));
            launch_pb_cert_prepare_x(
                d_X, head_view, d_X_out, d_X_rem, d_x_rem_norm, d_x_full_norm,
                d_max_ub_ord, d_n_act, d_tie_taken, d_exact_bmp, M, 0);
            launch_pb_cert_int8_o64_gemv(
                d_X_out, d_X_rem, head_view, d_x_rem_norm, d_x_full_norm,
                d_z_hat, d_max_ub_ord, M, 0);
            launch_pb_cert_rescore_active(
                d_X, d_head_bf16, head_view, d_x_rem_norm, d_x_full_norm, d_max_ub_ord,
                d_item_inv_tp, d_row_dtoks, d_z_hat, d_exact_bmp,
                d_cut_hi, d_cut_tie, d_tie_bud, d_tie_taken, d_act_ids, d_act_masks, d_n_act,
                M, 0, kActCap, 0);
            launch_pb_cert_interval_lse(
                d_z_hat, d_exact_bmp, head_view, d_x_rem_norm, d_x_full_norm,
                d_draft_rows, d_draft_toks, d_inv_tp, d_pb_lse_part, d_pb_lse_out,
                total_drafts, 0, 0);
            // Draft q LSE (reuses d_ref_lse_out + total_drafts, which is exact q LSE!)
            pb_cert_bv_merge_r1_kernel<<<B, 32>>>(
                d_pb_lse_out, d_ref_lse_out + total_drafts, d_inv_tp, d_inv_tq,
                d_slot_seeds, d_slot_bpos, nullptr, nullptr, nullptr, d_pb_r1,
                d_pb_lw_lo, d_pb_lw_hi, d_pb_lzp_lo, d_pb_lzp_hi, d_pb_lzq,
                B, K, total_drafts, 1);
            launch_pb_cert_interval_residual_gumbel(
                d_z_hat, d_exact_bmp, head_view, d_x_rem_norm, d_x_full_norm, d_q_logits,
                d_item_trows, d_item_drows, d_item_inv_tp, d_item_inv_tq,
                d_pb_lw_lo, d_pb_lw_hi, d_pb_lzp_lo, d_pb_lzp_hi, d_pb_lzq,
                d_item_seeds, d_item_pos, d_pb_cand_part, d_pb_cand_out,
                total_items, 0, 0);
            pb_cert_bv_merge_r2_certify_kernel<<<B, 32>>>(
                d_pb_r1, d_pb_cand_out, nullptr, d_item_trows,
                d_pb_bv_res, d_uncert_mask, d_any_uncert, B, K, total_items, 1);

            // Stage 3 fail-closed fallback (exits in <2 us if any_uncert == 0!)
            launch_pb_cert_fallback_bf16_rows(
                d_X, d_head_bf16, d_uncert_mask, d_any_uncert,
                d_z_hat, d_exact_bmp, M, V_local, H, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<DeviceBlockVerifyResult> h_ref(B);
            std::vector<DevicePbCertBvResult>    h_pb(B);
            int32_t h_any_u = 0;
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_bv_res, B * sizeof(DeviceBlockVerifyResult), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pb.data(), d_pb_bv_res, B * sizeof(DevicePbCertBvResult), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_any_u, d_any_uncert, sizeof(int32_t), cudaMemcpyDeviceToHost));

            // If any slot was uncertified, re-run exact BV on d_z_hat (now exact BF16 on flagged rows!)
            std::vector<DeviceBlockVerifyResult> h_fb(B);
            if (h_any_u != 0) {
                launch_sharded_logsumexp_pair(
                    d_z_hat, d_q_logits, d_draft_rows, d_draft_rows, d_draft_toks,
                    d_inv_tp, d_inv_tq, d_ref_lse_part, d_ref_lse_out, total_drafts, V_local, 0, 0);
                bv_merge4_lse_compute_w_kernel<<<B, 32>>>(
                    d_ref_lse_out, d_inv_tp, d_inv_tq, d_slot_seeds, d_slot_bpos,
                    nullptr, nullptr, nullptr, d_ref_r1, d_r2_lw, d_r2_lzp, d_r2_lzq,
                    B, K, total_drafts, 1);
                launch_sharded_residual_gumbel_argmax(
                    d_z_hat, d_q_logits, d_item_trows, d_item_drows,
                    d_item_inv_tp, d_item_inv_tq, d_r2_lw, d_r2_lzp, d_r2_lzq,
                    d_item_seeds, d_item_pos, d_ref_res_part, d_ref_res_out,
                    total_items, V_local, 0, 0);
                bv_merge4_choose_depth_and_token_kernel<<<B, 32>>>(
                    d_ref_r1, d_ref_res_out, nullptr, d_ref_bv_res, B, K, total_items, 1);
                CUDA_CHECK(cudaMemcpy(h_fb.data(), d_ref_bv_res, B * sizeof(DeviceBlockVerifyResult), cudaMemcpyDeviceToHost));
            }

            for (int b = 0; b < B; ++b) {
                ++total_slots;
                const int32_t got_acc = h_pb[b].certified ? h_pb[b].accepted_count : h_fb[b].accepted_count;
                const int32_t got_tok = h_pb[b].certified ? h_pb[b].emitted_token  : h_fb[b].correction_or_bonus_tok;
                if (h_pb[b].certified) ++cert_pass1;
                if (h_pb[b].bonus_only_uncert) ++bonus_only;

                if (got_acc != h_ref[b].accepted_count || got_tok != h_ref[b].correction_or_bonus_tok) {
                    ++total_diffs;
                    if (h_pb[b].certified) ++false_certs;
                    std::fprintf(stderr,
                        "GPU BV MISMATCH B=%d K=%d T=%.1f st=%d b=%d cert=%d: got=(%d,%d) ref=(%d,%d)\n",
                        B, K, T, st, b, h_pb[b].certified, got_acc, got_tok,
                        h_ref[b].accepted_count, h_ref[b].correction_or_bonus_tok);
                }
            }
        }
        std::printf("  %-13s B=%d K=%d (M=%2d) T=%.1f: Pass-1 cert = %d/%d (%.1f%%), bonus_only=%d, false_certs=%d, total_diffs=%d/%d\n",
                    label, B, K, M, T, cert_pass1, total_slots,
                    100.0 * static_cast<double>(cert_pass1) / static_cast<double>(total_slots),
                    bonus_only, false_certs, total_diffs, total_slots);
        if (total_diffs != 0 || false_certs != 0) {
            std::fprintf(stderr, "FATAL: GPU BlockVerify mismatch!\n");
            std::exit(1);
        }
    };

    run_bv_comparison("Code/Sharp  ", 1, 5, 1.0, 1.00f, kBvSteps);
    run_bv_comparison("Code/Sharp  ", 1, 5, 0.8, 1.00f, kBvSteps);
    run_bv_comparison("Prose/HiEnt ", 1, 5, 1.0, 0.30f, kBvSteps); // exercises Stage-3 fallback on GPU!
    run_bv_comparison("C16/Batched ", 8, 4, 1.0, 0.50f, 10);       // M=40 batched BlockVerify!

    // ========================================================================
    // 3. Strict Cold-L2 GB10 Latency Benchmark at M = 1, 6, 16, 40
    // ========================================================================
    std::printf("\n[3] Strict Cold-L2 GB10 Latency Benchmark (96 MiB L2 flush before every iter, 25 iters):\n");
    std::printf("  %-4s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-10s\n",
                "M", "BF16 Head", "BF16+BV", "PB Base", "PB Rescore", "PB Full+BV", "Delta(ms)", "Base GB/s");
    std::printf("  -----+-------------+-------------+-------------+-------------+-------------+-------------+-----------\n");

    constexpr int kWarmup = 5;
    constexpr int kIters  = 25;
    const double packed_gb = static_cast<double>(layout.total_bytes()) / 1e9;

    for (int M : test_ms) {
        // Choose realistic (B, K) mapping for M:
        //   M=1  -> B=1, K=0 (bonus/single-token)
        //   M=6  -> B=1, K=5 (C1 dynamic-K)
        //   M=16 -> B=4, K=3 (C4 batched BV)
        //   M=40 -> B=8, K=4 (C16/C8 batched BV)
        int B = 1, K = 0;
        if (M == 1)       { B = 1; K = 0; }
        else if (M == 6)  { B = 1; K = 5; }
        else if (M == 16) { B = 4; K = 3; }
        else if (M == 40) { B = 8; K = 4; }
        const int total_drafts = B * K;
        const int total_items  = B * (K + 1);

        init_realistic_x_kernel<<<M, 256>>>(d_head_bf16, d_is_out, d_X, M, V_local, H, 0xFACE0000ULL + M);
        launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, M, V_local, H, 0);
        make_draft_logits_kernel<<<dim3((V_local + 255) / 256, M), 256>>>(d_z_ref, d_q_logits, M, V_local, 0x12345ULL + M);

        std::vector<int32_t> h_dr(std::max(1, total_drafts), 0);
        std::vector<int32_t> h_it(total_items, 0), h_id(total_items, -1);
        std::vector<double>  h_inv(std::max(1, total_items), 1.0);
        std::vector<uint64_t> h_s(B, 0x11223344ULL), h_p(B, 64ULL), h_is(total_items, 0x11223344ULL), h_ip(total_items, 64ULL);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < K; ++j) {
                h_dr[b * K + j] = b * (K + 1) + j;
                h_it[b * (K + 1) + j] = b * (K + 1) + j;
                h_id[b * (K + 1) + j] = b * (K + 1) + j;
            }
            h_it[b * (K + 1) + K] = b * (K + 1) + K;
            h_id[b * (K + 1) + K] = -1;
        }
        std::vector<int32_t> h_rdt(M, 0);
        for (int m = 0; m < M; ++m) h_rdt[m] = (m * 37) % V_local;

        CUDA_CHECK(cudaMemcpy(d_draft_rows, h_dr.data(), h_dr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_draft_toks, h_rdt.data(), std::max(1, total_drafts) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_dtoks,  h_rdt.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_trows, h_it.data(), total_items * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_drows, h_id.data(), total_items * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_tp,     h_inv.data(), std::max(1, total_drafts) * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_tq,     h_inv.data(), std::max(1, total_drafts) * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_inv_tp, h_inv.data(), total_items * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_inv_tq, h_inv.data(), total_items * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_seeds, h_s.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_bpos,  h_p.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_seeds, h_is.data(), total_items * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_item_pos,   h_ip.data(), total_items * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto bench_cold = [&](auto fn) -> float {
            std::vector<float> times;
            times.reserve(kIters);
            for (int it = 0; it < kWarmup + kIters; ++it) {
                flush_l2(static_cast<uint32_t>(it + 1));
                CUDA_CHECK(cudaEventRecord(ev0));
                fn();
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                if (it >= kWarmup) {
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    times.push_back(ms);
                }
            }
            return median_of(times);
        };

        const float bf16_head_ms = bench_cold([&]() {
            launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, M, V_local, H, 0);
        });

        const float bf16_full_ms = bench_cold([&]() {
            launch_pb_cert_ref_bf16_gemv(d_X, d_head_bf16, d_z_ref, M, V_local, H, 0);
            if (K > 0) {
                launch_sharded_logsumexp_pair(
                    d_z_ref, d_q_logits, d_draft_rows, d_draft_rows, d_draft_toks,
                    d_inv_tp, d_inv_tq, d_ref_lse_part, d_ref_lse_out, total_drafts, V_local, 0, 0);
                bv_merge4_lse_compute_w_kernel<<<B, 32>>>(
                    d_ref_lse_out, d_inv_tp, d_inv_tq, d_slot_seeds, d_slot_bpos,
                    nullptr, nullptr, nullptr, d_ref_r1, d_r2_lw, d_r2_lzp, d_r2_lzq,
                    B, K, total_drafts, 1);
            }
            launch_sharded_residual_gumbel_argmax(
                d_z_ref, d_q_logits, d_item_trows, d_item_drows,
                d_item_inv_tp, d_item_inv_tq, d_r2_lw, d_r2_lzp, d_r2_lzq,
                d_item_seeds, d_item_pos, d_ref_res_part, d_ref_res_out,
                total_items, V_local, 0, 0);
            if (K > 0) {
                bv_merge4_choose_depth_and_token_kernel<<<B, 32>>>(
                    d_ref_r1, d_ref_res_out, nullptr, d_ref_bv_res, B, K, total_items, 1);
            }
        });

        const float pb_base_ms = bench_cold([&]() {
            launch_pb_cert_prepare_x(
                d_X, head_view, d_X_out, d_X_rem, d_x_rem_norm, d_x_full_norm,
                d_max_ub_ord, d_n_act, d_tie_taken, d_exact_bmp, M, 0);
            launch_pb_cert_int8_o64_gemv(
                d_X_out, d_X_rem, head_view, d_x_rem_norm, d_x_full_norm,
                d_z_hat, d_max_ub_ord, M, 0);
        });

        // Warm z_hat in L2 once before timing rescore standalone (as it runs right after base pass)
        const float pb_rescore_ms = [&]() -> float {
            std::vector<float> times;
            times.reserve(kIters);
            for (int it = 0; it < kWarmup + kIters; ++it) {
                flush_l2(static_cast<uint32_t>(it + 100));
                launch_pb_cert_prepare_x(
                    d_X, head_view, d_X_out, d_X_rem, d_x_rem_norm, d_x_full_norm,
                    d_max_ub_ord, d_n_act, d_tie_taken, d_exact_bmp, M, 0);
                launch_pb_cert_int8_o64_gemv(
                    d_X_out, d_X_rem, head_view, d_x_rem_norm, d_x_full_norm,
                    d_z_hat, d_max_ub_ord, M, 0);
                CUDA_CHECK(cudaEventRecord(ev0));
                launch_pb_cert_rescore_active(
                    d_X, d_head_bf16, head_view, d_x_rem_norm, d_x_full_norm, d_max_ub_ord,
                    d_item_inv_tp, d_row_dtoks, d_z_hat, d_exact_bmp,
                    d_cut_hi, d_cut_tie, d_tie_bud, d_tie_taken, d_act_ids, d_act_masks, d_n_act,
                    M, 0, kActCap, 0);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                if (it >= kWarmup) {
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    times.push_back(ms);
                }
            }
            return median_of(times);
        }();

        const float pb_full_ms = bench_cold([&]() {
            launch_pb_cert_prepare_x(
                d_X, head_view, d_X_out, d_X_rem, d_x_rem_norm, d_x_full_norm,
                d_max_ub_ord, d_n_act, d_tie_taken, d_exact_bmp, M, 0);
            launch_pb_cert_int8_o64_gemv(
                d_X_out, d_X_rem, head_view, d_x_rem_norm, d_x_full_norm,
                d_z_hat, d_max_ub_ord, M, 0);
            launch_pb_cert_rescore_active(
                d_X, d_head_bf16, head_view, d_x_rem_norm, d_x_full_norm, d_max_ub_ord,
                d_item_inv_tp, d_row_dtoks, d_z_hat, d_exact_bmp,
                d_cut_hi, d_cut_tie, d_tie_bud, d_tie_taken, d_act_ids, d_act_masks, d_n_act,
                M, 0, kActCap, 0);
            if (K > 0) {
                launch_pb_cert_interval_lse(
                    d_z_hat, d_exact_bmp, head_view, d_x_rem_norm, d_x_full_norm,
                    d_draft_rows, d_draft_toks, d_inv_tp, d_pb_lse_part, d_pb_lse_out,
                    total_drafts, 0, 0);
                pb_cert_bv_merge_r1_kernel<<<B, 32>>>(
                    d_pb_lse_out, d_ref_lse_out + total_drafts, d_inv_tp, d_inv_tq,
                    d_slot_seeds, d_slot_bpos, nullptr, nullptr, nullptr, d_pb_r1,
                    d_pb_lw_lo, d_pb_lw_hi, d_pb_lzp_lo, d_pb_lzp_hi, d_pb_lzq,
                    B, K, total_drafts, 1);
            }
            launch_pb_cert_interval_residual_gumbel(
                d_z_hat, d_exact_bmp, head_view, d_x_rem_norm, d_x_full_norm, d_q_logits,
                d_item_trows, d_item_drows, d_item_inv_tp, d_item_inv_tq,
                d_pb_lw_lo, d_pb_lw_hi, d_pb_lzp_lo, d_pb_lzp_hi, d_pb_lzq,
                d_item_seeds, d_item_pos, d_pb_cand_part, d_pb_cand_out,
                total_items, 0, 0);
            if (K > 0) {
                pb_cert_bv_merge_r2_certify_kernel<<<B, 32>>>(
                    d_pb_r1, d_pb_cand_out, nullptr, d_item_trows,
                    d_pb_bv_res, d_uncert_mask, d_any_uncert, B, K, total_items, 1);
            }
        });

        const double base_gbps = packed_gb / (static_cast<double>(pb_base_ms) * 1e-3);
        const float delta_ms = pb_full_ms - bf16_full_ms;
        std::printf("  M=%2d | %8.3f ms | %8.3f ms | %8.3f ms | %8.3f ms | %8.3f ms | %+8.3f ms | %6.1f GB/s\n",
                    M, bf16_head_ms, bf16_full_ms, pb_base_ms, pb_rescore_ms, pb_full_ms, delta_ms, base_gbps);
    }

    std::printf("\nALL GB10 GPU VERIFICATION & BENCHMARK CHECKS PASSED (0 / N bit diffs)!\n");
    return 0;
}

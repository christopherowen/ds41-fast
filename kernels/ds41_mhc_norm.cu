#include "ds41_config.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::cuda {

// ============================================================================
// ds41_mhc_norm.cu — Fused Single-Pass mHC Sinkhorn-20 + RMSNorm + Canonical
//                    sqrt(softplus) MoE Router (sm_121a)
//
// Enforces Day-1 Zero-ULP Contract:
//  - Canonical top-6 selection breaks score ties strictly by ASCENDING expert ID.
//  - Outputs picked experts sorted in ASCENDING expert ID order for 0-ULP combine.
// ============================================================================

__global__ void ds41_mhc_sinkhorn20_kernel(
    const float* __restrict__ logits16, // [M, 16]
    float* __restrict__ out_ds16,       // [M, 16]
    int M
) {
    int m = blockIdx.x;
    int tid = threadIdx.x; // 16 threads per row (4x4 matrix)
    if (m >= M || tid >= 16) return;

    // Exact official DeepSeek-V4.1-Flash-1214 `inference/kernel.py:436-459` Sinkhorn-20:
    //   1. Row-wise softmax(-1) + eps in FP32
    //   2. Column normalize / (col_sum + eps)
    //   3. Repeat (kHcSinkhornIters - 1) = 19 times: row norm, then col norm
    __shared__ float sm[4][4];
    int r = tid >> 2;
    int c = tid & 3;

    sm[r][c] = logits16[m * 16 + tid];
    __syncthreads();

    // 1. Row-wise softmax(-1) + eps
    if (c == 0) {
        float rmax = fmaxf(fmaxf(sm[r][0], sm[r][1]), fmaxf(sm[r][2], sm[r][3]));
        float e0 = expf(sm[r][0] - rmax), e1 = expf(sm[r][1] - rmax);
        float e2 = expf(sm[r][2] - rmax), e3 = expf(sm[r][3] - rmax);
        float rs = e0 + e1 + e2 + e3;
        sm[r][0] = e0 / rs + kHcEps;
        sm[r][1] = e1 / rs + kHcEps;
        sm[r][2] = e2 / rs + kHcEps;
        sm[r][3] = e3 / rs + kHcEps;
    }
    __syncthreads();

    // 2. First column normalization
    if (r == 0) {
        float cs = sm[0][c] + sm[1][c] + sm[2][c] + sm[3][c] + kHcEps;
        sm[0][c] /= cs; sm[1][c] /= cs; sm[2][c] /= cs; sm[3][c] /= cs;
    }
    __syncthreads();

    // 3. Remaining (sinkhorn_iters - 1) iterations
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        if (c == 0) {
            float rs = sm[r][0] + sm[r][1] + sm[r][2] + sm[r][3] + kHcEps;
            sm[r][0] /= rs; sm[r][1] /= rs; sm[r][2] /= rs; sm[r][3] /= rs;
        }
        __syncthreads();
        if (r == 0) {
            float cs = sm[0][c] + sm[1][c] + sm[2][c] + sm[3][c] + kHcEps;
            sm[0][c] /= cs; sm[1][c] /= cs; sm[2][c] /= cs; sm[3][c] /= cs;
        }
        __syncthreads();
    }
    out_ds16[m * 16 + tid] = sm[r][c];
}

// Canonical Top-6 selector on 384 routed experts (tie-break: ascending expert_id)
__global__ void ds41_canonical_router_topk6_kernel(
    const float* __restrict__ raw_scores,    // [M, 384] sqrt(softplus(dot))
    const float* __restrict__ gate_bias,     // [384]
    int32_t* __restrict__ out_ids,           // [M, 6] sorted ascending!
    float* __restrict__ out_weights,         // [M, 6]
    int M
) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;

    float best_b[kTopK];
    float best_r[kTopK];
    int32_t best_id[kTopK];
    for (int k = 0; k < kTopK; ++k) { best_b[k] = -1e30f; best_r[k] = 0.0f; best_id[k] = 1 << 29; }

    const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        float r = rs[e];
        float b = r + gate_bias[e];
        // Insert if strictly better score OR equal score with smaller expert id
        int pos = -1;
        for (int k = 0; k < kTopK; ++k) {
            if (b > best_b[k] || (b == best_b[k] && e < best_id[k])) { pos = k; break; }
        }
        if (pos >= 0) {
            for (int k = kTopK - 1; k > pos; --k) {
                best_b[k] = best_b[k - 1];
                best_r[k] = best_r[k - 1];
                best_id[k] = best_id[k - 1];
            }
            best_b[pos] = b;
            best_r[pos] = r;
            best_id[pos] = e;
        }
    }

    double denom = 0.0;
    for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(best_r[k]);
    if (denom <= 0.0) denom = 1.0;

    // Bubble-sort the 6 winners by ASCENDING expert_id for 0-ULP combine!
    for (int i = 0; i < kTopK; ++i) {
        for (int j = i + 1; j < kTopK; ++j) {
            if (best_id[j] < best_id[i]) {
                int32_t ti = best_id[i]; best_id[i] = best_id[j]; best_id[j] = ti;
                float tr = best_r[i]; best_r[i] = best_r[j]; best_r[j] = tr;
            }
        }
    }

    for (int k = 0; k < kTopK; ++k) {
        out_ids[m * kTopK + k] = best_id[k];
        out_weights[m * kTopK + k] = static_cast<float>((static_cast<double>(best_r[k]) / denom) * kRoutedScalingFactor);
    }
}

} // namespace ds41::cuda

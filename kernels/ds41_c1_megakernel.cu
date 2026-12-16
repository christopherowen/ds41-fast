// ============================================================================
// ds41_c1_megakernel.cu — Fable #D #6: C1 Per-Layer Fused Megakernel (sm_121a)
//
// For small decode batches M in {1..16} (especially C1 M=6), launching 4-5
// separate tiny per-layer kernels (Sinkhorn-20, RMSNorm BF16, MXFP8 quant,
// Canonical Top-6 Router, Device CSR Packer) x 40 layers = 160-200 launches
// plus 3 intermediate DRAM round-trips (d_xnorm, d_eids, d_rw).
//
// This megakernel fuses them into TWO 100% BIT-EXACT (0 bit diffs!) kernels:
//   Stage A (`ds41_c1_fused_mhc_rmsnorm_mxfp8_kernel`, grid = M, block = 256):
//     - Exact `kernel.py:436-459` mHC Sinkhorn-20 (matches ds41_mhc_sinkhorn20_kernel)
//     - Exact FP64-accumulated BF16 RMSNorm (matches ds41_rmsnorm_bf16_kernel)
//     - Exact dynamic block-32 UE8M0 MXFP8 quantizer (matches ds41_act_quant_mxfp8_kernel)
//     - Keeps `xnorm` in shared memory -> ZERO DRAM round-trip RMSNorm -> MXFP8!
//
//   Stage B (`ds41_c1_fused_router_csr_kernel`, grid = 1, block = 256, M <= 16):
//     - Warp-per-row Canonical Top-6 Router over 384 experts (matches
//       ds41_canonical_router_topk6_kernel with 0 bit diffs!)
//     - Parallel 6-warp prefix-scan Zero-Host-Bubble Device CSR Packer (matches
//       ds41_device_pack_routed_pairs_kernel / _devm_kernel with 0 bit diffs!)
//     - Keeps `eids` and `rw` in shared memory -> ZERO DRAM round-trip Router -> CSR!
// ============================================================================

#include "ds41_config.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ds41::cuda {

inline constexpr int kC1MaxM = 16;

namespace c1_detail {

// Identical bit-for-bit to ds41::cuda::dev_ue8m0_from_amax_fp8 in ds41_mxfp4_blackwell_mma.cu
__device__ __forceinline__ uint8_t ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// Identical bit-for-bit to ds41::cuda::dev_ue8m0_to_inv_float in ds41_mxfp4_blackwell_mma.cu
__device__ __forceinline__ float ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

} // namespace c1_detail

// ============================================================================
// Stage A: 1-CTA-per-row Fused mHC Sinkhorn-20 + RMSNorm BF16 + MXFP8 Quant
//          Grid = M, Block = 256 (8 warps).
//          Zero DRAM round-trip between RMSNorm and MXFP8 for H <= 5120!
// ============================================================================
__global__ __launch_bounds__(256, 2) void ds41_c1_fused_mhc_rmsnorm_mxfp8_kernel(
    const float* __restrict__ logits16,       // [M, 16] optional (nullptr skips Sinkhorn-20)
    float* __restrict__ out_ds16,             // [M, 16] optional
    const float* __restrict__ x,              // [M, H]
    const __nv_bfloat16* __restrict__ norm_w, // [H]
    float* __restrict__ out_xnorm,            // [M, H] optional (nullptr = zero DRAM xnorm write!)
    uint8_t* __restrict__ out_x_fp8,          // [M, H] optional (nullptr skips MXFP8)
    uint8_t* __restrict__ out_x_scale,        // [M, H/32] optional
    int M, int H, float eps
) {
    const int m = blockIdx.x;
    if (m >= M || H <= 0) return;

    const int tid = threadIdx.x;
    constexpr int kMaxSmemH = kHiddenSize; // 5120 floats = 20 KiB

    __shared__ float  sm_xnorm[kMaxSmemH];
    __shared__ double sm_red[256];
    __shared__ float  sm_hc[4][4];

    const float* xm = x + static_cast<size_t>(m) * H;

    // 1. Exact FP64 strided sum-of-squares (identical accumulation order to ds41_rmsnorm_bf16_kernel!)
    double sum_sq = 0.0;
    if (H <= kMaxSmemH) {
        for (int i = tid; i < H; i += 256) {
            const float xv = xm[i];
            sm_xnorm[i] = xv;
            const double v = static_cast<double>(xv);
            sum_sq += v * v;
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            const double v = static_cast<double>(xm[i]);
            sum_sq += v * v;
        }
    }

    sm_red[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_red[0] / static_cast<double>(H) + static_cast<double>(eps)));

    // 2. Exact BF16 RMSNorm -> sm_xnorm (plus optional out_xnorm) -> Zero-DRAM-RT MXFP8 Quant!
    float* ym = (out_xnorm != nullptr) ? (out_xnorm + static_cast<size_t>(m) * H) : nullptr;
    if (H <= kMaxSmemH) {
        for (int i = tid; i < H; i += 256) {
            const float yv = __fmul_rn(__fmul_rn(sm_xnorm[i], inv_rms), __bfloat162float(norm_w[i]));
            sm_xnorm[i] = yv;
            if (ym != nullptr) ym[i] = yv;
        }
        __syncthreads();

        if (out_x_fp8 != nullptr && out_x_scale != nullptr) {
            const int k_blocks = H >> 5;
            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            uint8_t* dst_fp8 = out_x_fp8 + static_cast<size_t>(m) * H;
            uint8_t* dst_sc  = out_x_scale + static_cast<size_t>(m) * k_blocks;
            for (int kb = warp_id; kb < k_blocks; kb += 8) {
                const float v = sm_xnorm[kb * 32 + lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const uint8_t s_ue8m0 = c1_detail::ue8m0_from_amax_fp8(amax);
                const float inv_s = c1_detail::ue8m0_to_inv_float(s_ue8m0);
                const float qf = fmaxf(-448.0f, fminf(448.0f, v * inv_s));
                __nv_fp8_e4m3 f8(qf);
                dst_fp8[kb * 32 + lane] = *reinterpret_cast<uint8_t*>(&f8);
                if (lane == 0) {
                    dst_sc[kb] = s_ue8m0;
                }
            }
        }
    } else {
        if (ym != nullptr) {
            for (int i = tid; i < H; i += 256) {
                ym[i] = __fmul_rn(__fmul_rn(xm[i], inv_rms), __bfloat162float(norm_w[i]));
            }
        }
        if (out_x_fp8 != nullptr && out_x_scale != nullptr) {
            const int k_blocks = H >> 5;
            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            uint8_t* dst_fp8 = out_x_fp8 + static_cast<size_t>(m) * H;
            uint8_t* dst_sc  = out_x_scale + static_cast<size_t>(m) * k_blocks;
            for (int kb = warp_id; kb < k_blocks; kb += 8) {
                const int idx = kb * 32 + lane;
                const float v = __fmul_rn(__fmul_rn(xm[idx], inv_rms), __bfloat162float(norm_w[idx]));
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const uint8_t s_ue8m0 = c1_detail::ue8m0_from_amax_fp8(amax);
                const float inv_s = c1_detail::ue8m0_to_inv_float(s_ue8m0);
                const float qf = fmaxf(-448.0f, fminf(448.0f, v * inv_s));
                __nv_fp8_e4m3 f8(qf);
                dst_fp8[idx] = *reinterpret_cast<uint8_t*>(&f8);
                if (lane == 0) {
                    dst_sc[kb] = s_ue8m0;
                }
            }
        }
    }

    // 3. Exact official 1214 `inference/kernel.py:436-459` mHC Sinkhorn-20 on warp 0 lanes 0..15!
    //    Runs at tail so warps 1..7 exit immediately with zero extra barrier wait.
    if (logits16 != nullptr && out_ds16 != nullptr && tid < 16) {
        const int r = tid >> 2;
        const int c = tid & 3;
        sm_hc[r][c] = logits16[m * 16 + tid];
        __syncwarp(0xFFFFu);

        // 3a. Row-wise softmax(-1) + eps
        if (c == 0) {
            float rmax = fmaxf(fmaxf(sm_hc[r][0], sm_hc[r][1]), fmaxf(sm_hc[r][2], sm_hc[r][3]));
            float e0 = expf(sm_hc[r][0] - rmax), e1 = expf(sm_hc[r][1] - rmax);
            float e2 = expf(sm_hc[r][2] - rmax), e3 = expf(sm_hc[r][3] - rmax);
            float rs = e0 + e1 + e2 + e3;
            sm_hc[r][0] = e0 / rs + kHcEps;
            sm_hc[r][1] = e1 / rs + kHcEps;
            sm_hc[r][2] = e2 / rs + kHcEps;
            sm_hc[r][3] = e3 / rs + kHcEps;
        }
        __syncwarp(0xFFFFu);

        // 3b. First column normalization
        if (r == 0) {
            float cs = sm_hc[0][c] + sm_hc[1][c] + sm_hc[2][c] + sm_hc[3][c] + kHcEps;
            sm_hc[0][c] /= cs; sm_hc[1][c] /= cs; sm_hc[2][c] /= cs; sm_hc[3][c] /= cs;
        }
        __syncwarp(0xFFFFu);

        // 3c. Remaining (kHcSinkhornIters - 1) = 19 alternating row/col normalizations
        for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
            if (c == 0) {
                float rs = sm_hc[r][0] + sm_hc[r][1] + sm_hc[r][2] + sm_hc[r][3] + kHcEps;
                sm_hc[r][0] /= rs; sm_hc[r][1] /= rs; sm_hc[r][2] /= rs; sm_hc[r][3] /= rs;
            }
            __syncwarp(0xFFFFu);
            if (r == 0) {
                float cs = sm_hc[0][c] + sm_hc[1][c] + sm_hc[2][c] + sm_hc[3][c] + kHcEps;
                sm_hc[0][c] /= cs; sm_hc[1][c] /= cs; sm_hc[2][c] /= cs; sm_hc[3][c] /= cs;
            }
            __syncwarp(0xFFFFu);
        }
        out_ds16[m * 16 + tid] = sm_hc[r][c];
    }
}

// ============================================================================
// Stage B: Single-CTA Persistent Fused Canonical Top-6 Router + Device CSR Packer
//          Grid = 1, Block = 256 (8 warps), supports M_bucket <= 16.
//          Zero DRAM round-trip for d_eids / d_rw between Router and CSR Packer!
//          Supports optional CUDA-Graph device scalar `d_active_m`.
// ============================================================================
__global__ __launch_bounds__(256, 1) void ds41_c1_fused_router_csr_kernel(
    const float* __restrict__ raw_scores,   // [M_bucket, 384]
    const float* __restrict__ gate_bias,    // [384]
    int M_bucket,                           // <= kC1MaxM (16)
    const int32_t* __restrict__ d_active_m, // optional device scalar active M (nullptr => M_bucket)
    int max_active_slots,
    int weight_slab_experts,
    int32_t* __restrict__ out_ids,          // [M_bucket, 6] optional (nullptr skips DRAM store)
    float* __restrict__ out_weights,        // [M_bucket, 6] optional (nullptr skips DRAM store)
    int32_t* __restrict__ active_exp,       // [max_active_slots]
    int32_t* __restrict__ expert_offs,      // [max_active_slots + 1]
    int32_t* __restrict__ expert_rows,      // [M_bucket * 6]
    float* __restrict__ pair_weights,       // [M_bucket * 6]
    int32_t* __restrict__ token_to_pairs    // [M_bucket, 6]
) {
    if (blockIdx.x != 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int M_b = (M_bucket < 0) ? 0 : ((M_bucket > kC1MaxM) ? kC1MaxM : M_bucket);
    int M_act = M_b;
    if (d_active_m != nullptr) {
        int dm = static_cast<int>(*d_active_m);
        M_act = (dm < 0) ? 0 : ((dm > M_b) ? M_b : dm);
    }

    __shared__ float   sm_bias[kNumRoutedExperts];
    __shared__ int32_t sm_eids[kC1MaxM * kTopK];
    __shared__ float   sm_rw[kC1MaxM * kTopK];
    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_pair_off[kNumRoutedExperts];
    __shared__ int32_t sm_warp_a[6];
    __shared__ int32_t sm_warp_c[6];
    __shared__ int32_t sm_total_active;
    __shared__ int32_t sm_total_pairs;

    // 1. Cooperative init of bias cache, expert histogram, and token_to_pairs sentinel (-1)
    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        sm_bias[e]     = gate_bias[e];
        sm_counts[e]   = 0;
        sm_pair_off[e] = -1;
    }
    for (int i = tid; i < M_b * kTopK; i += 256) {
        token_to_pairs[i] = -1;
    }
    __syncthreads();

    // 2. Warp-per-row Canonical Top-6 selection (384 experts = 12/lane, 6 warp-argmax rounds)
    //    Produces top_r[0..5] in EXACT descending-score (tie: ascending ID) order so FP64
    //    `denom` summation matches ds41_canonical_router_topk6_kernel bit-for-bit!
    for (int m = warp_id; m < M_act; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12];
        float b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = rs[e];
            r_reg[t] = r;
            b_reg[t] = r + sm_bias[e];
        }

        uint32_t used_mask = 0u;
        int32_t  top_id[kTopK];
        float    top_r[kTopK];

        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float   lb = -1e30f;
            float   lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t];
                    const int32_t ce = t * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) {
                        lb = cb;
                        lr = r_reg[t];
                        le = ce;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) {
                    lb = ob;
                    lr = or_;
                    le = oe;
                }
            }
            if (le < kNumRoutedExperts && (le & 31) == lane) {
                used_mask |= (1u << (le >> 5));
            }
            if (lane == 0) {
                top_id[k] = le;
                top_r[k]  = lr;
            }
        }

        if (lane == 0) {
            double denom = 0.0;
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                denom += static_cast<double>(top_r[k]);
            }
            if (denom <= 0.0) denom = 1.0;

            // Sort the 6 winners by ASCENDING expert_id for 0-ULP combine
            #pragma unroll
            for (int i = 0; i < kTopK; ++i) {
                for (int j = i + 1; j < kTopK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }

            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const float w = static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * kRoutedScalingFactor);
                const int idx = m * kTopK + k;
                sm_eids[idx] = top_id[k];
                sm_rw[idx]   = w;
                if (out_ids != nullptr)     out_ids[idx]     = top_id[k];
                if (out_weights != nullptr) out_weights[idx] = w;
            }
        }
    }
    __syncthreads();

    // 3. Parallel Zero-Host-Bubble CSR Packer directly from sm_eids / sm_rw!
    const int n_pairs = M_act * kTopK;
    if (tid < n_pairs) {
        const int32_t e = sm_eids[tid];
        if (e >= 0 && e < kNumRoutedExperts) {
            atomicAdd(&sm_counts[e], 1);
        }
    }
    __syncthreads();

    // 6-warp (192 threads x 2 experts = 384) exact ascending prefix scan
    int32_t c0 = 0, c1 = 0, a0 = 0, a1 = 0, va = 0, vc = 0;
    if (tid < 192) {
        const int e0 = tid * 2;
        const int e1 = e0 + 1;
        c0 = sm_counts[e0];
        c1 = sm_counts[e1];
        a0 = (c0 > 0) ? 1 : 0;
        a1 = (c1 > 0) ? 1 : 0;
        va = a0 + a1;
        vc = c0 + c1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t na = __shfl_up_sync(0xFFFFFFFFu, va, off);
            const int32_t nc = __shfl_up_sync(0xFFFFFFFFu, vc, off);
            if (lane >= off) {
                va += na;
                vc += nc;
            }
        }
        if (lane == 31) {
            sm_warp_a[warp_id] = va;
            sm_warp_c[warp_id] = vc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t pa = 0;
        int32_t pc = 0;
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            const int32_t wa = sm_warp_a[w];
            const int32_t wc = sm_warp_c[w];
            sm_warp_a[w] = pa;
            sm_warp_c[w] = pc;
            pa += wa;
            pc += wc;
        }
        sm_total_active = pa;
        sm_total_pairs  = pc;
        expert_offs[0]  = 0;
    }
    __syncthreads();

    if (tid < 192) {
        const int e0 = tid * 2;
        const int e1 = e0 + 1;
        const int32_t base_a = sm_warp_a[warp_id] + (va - (a0 + a1));
        const int32_t base_c = sm_warp_c[warp_id] + (vc - (c0 + c1));
        if (c0 > 0 && base_a < max_active_slots) {
            active_exp[base_a] = (weight_slab_experts > 0) ? (e0 % weight_slab_experts) : e0;
            expert_offs[base_a + 1] = base_c + c0;
            sm_pair_off[e0] = base_c;
        }
        const int32_t base_a1 = base_a + a0;
        const int32_t base_c1 = base_c + c0;
        if (c1 > 0 && base_a1 < max_active_slots) {
            active_exp[base_a1] = (weight_slab_experts > 0) ? (e1 % weight_slab_experts) : e1;
            expert_offs[base_a1 + 1] = base_c1 + c1;
            sm_pair_off[e1] = base_c1;
        }
    }

    const int32_t total_active = sm_total_active;
    const int32_t total_pairs  = sm_total_pairs;
    for (int ei = total_active + tid; ei < max_active_slots; ei += 256) {
        active_exp[ei] = 0;
        expert_offs[ei + 1] = total_pairs;
    }
    __syncthreads();

    // 4. Lock-free canonical scatter preserving ascending (m, k) order within each expert
    if (tid < n_pairs) {
        const int32_t e = sm_eids[tid];
        if (e >= 0 && e < kNumRoutedExperts) {
            const int32_t base_off = sm_pair_off[e];
            if (base_off >= 0) {
                int32_t rank = 0;
                for (int j = 0; j < tid; ++j) {
                    if (sm_eids[j] == e) ++rank;
                }
                const int32_t dst = base_off + rank;
                expert_rows[dst]    = tid / kTopK;
                pair_weights[dst]   = sm_rw[tid];
                token_to_pairs[tid] = dst;
            }
        }
    }
}

// Convenience launch helpers for C1 per-layer megakernel
inline void launch_c1_stage_a(
    const float* logits16, float* out_ds16,
    const float* x, const __nv_bfloat16* norm_w,
    float* out_xnorm, uint8_t* out_x_fp8, uint8_t* out_x_scale,
    int M, int H, float eps, cudaStream_t stream = 0
) {
    if (M <= 0 || H <= 0) return;
    ds41_c1_fused_mhc_rmsnorm_mxfp8_kernel<<<M, 256, 0, stream>>>(
        logits16, out_ds16, x, norm_w, out_xnorm, out_x_fp8, out_x_scale, M, H, eps);
}

inline void launch_c1_stage_b(
    const float* raw_scores, const float* gate_bias,
    int M_bucket, const int32_t* d_active_m,
    int max_active_slots, int weight_slab_experts,
    int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs,
    int32_t* expert_rows, float* pair_weights,
    int32_t* token_to_pairs, cudaStream_t stream = 0
) {
    ds41_c1_fused_router_csr_kernel<<<1, 256, 0, stream>>>(
        raw_scores, gate_bias, M_bucket, d_active_m,
        max_active_slots, weight_slab_experts,
        out_ids, out_weights,
        active_exp, expert_offs, expert_rows, pair_weights, token_to_pairs);
}

} // namespace ds41::cuda

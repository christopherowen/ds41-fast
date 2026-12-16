// ============================================================================
// ds41_layer_full.cu — Complete DeepSeek-V4.1-Flash-1214 Layer Operators (sm_121a)
//
// Completes the full per-layer GPU operator suite alongside MXFP4 MoE & Dense FP8:
//  1. 4-Stream Manifold Hyper-Connection (mHC) Pre-Mix & Post-Residual Update
//  2. Exact RoPE Rotation (qk_rope_head_dim = 64, 1M context)
//  3. Exact CSA2 Top-512 + SWA-128 + Learned attn_sink[64] FlashDecoding Attention
//  4. Fused Shared-Expert SwiGLU Clamp (pairs with ds41_dense_fp8_block32_gemv)
//  5. Device-Side Zero-Host-Bubble Router-to-Bucket Partitioner (for CUDA Graphs!)
// ============================================================================

#include "ds41_config.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace ds41::cuda {

// 1a. mHC Pre-Mix: mixes 4 residual streams x4 [M, 4, H] -> single sublayer input [M, H]
//     using H_pre[m, 0..3] (sigmoid-activated from hc_*_fn + hc_*_base).
__global__ void ds41_mhc_pre_mix_kernel(
    const float* __restrict__ x4,      // [M, 4, H]
    const float* __restrict__ h_pre,   // [M, 4]
    float* __restrict__ out,           // [M, H]
    int M, int H
) {
    const int m = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || h >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    float w0 = h_pre[m * 4 + 0];
    float w1 = h_pre[m * 4 + 1];
    float w2 = h_pre[m * 4 + 2];
    float w3 = h_pre[m * 4 + 3];
    float acc = __fmul_rn(w0, x4[base + 0 * H + h]);
    acc = __fadd_rn(acc, __fmul_rn(w1, x4[base + 1 * H + h]));
    acc = __fadd_rn(acc, __fmul_rn(w2, x4[base + 2 * H + h]));
    acc = __fadd_rn(acc, __fmul_rn(w3, x4[base + 3 * H + h]));
    out[static_cast<size_t>(m) * H + h] = acc;
}

// 1b. mHC Post-Residual: updates 4 streams x4_out[m, s, h] = sum_t ds16[m, s, t]*x4[m, t, h] + h_post[m, s]*sub_out[m, h]
__global__ void ds41_mhc_post_residual_kernel(
    const float* __restrict__ x4_in,    // [M, 4, H]
    const float* __restrict__ sub_out,  // [M, H]
    const float* __restrict__ ds16,     // [M, 16] doubly-stochastic 4x4 from Sinkhorn-20
    const float* __restrict__ h_post,   // [M, 4]
    float* __restrict__ x4_out,         // [M, 4, H]
    int M, int H
) {
    const int m = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || h >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    float s0 = x4_in[base + 0 * H + h];
    float s1 = x4_in[base + 1 * H + h];
    float s2 = x4_in[base + 2 * H + h];
    float s3 = x4_in[base + 3 * H + h];
    float sub = sub_out[static_cast<size_t>(m) * H + h];

    const float* ds = ds16 + m * 16;
    const float* hp = h_post + m * 4;
    // Exact official 1214 `model.py:967` orientation:
    //   y[r] = hp[r]*sub + sum_{i=0..3} comb[i*4 + r] * x4_in[i]  (Fixes Astra P1-04!)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = __fmul_rn(ds[0 * 4 + r], s0);
        acc = __fadd_rn(acc, __fmul_rn(ds[1 * 4 + r], s1));
        acc = __fadd_rn(acc, __fmul_rn(ds[2 * 4 + r], s2));
        acc = __fadd_rn(acc, __fmul_rn(ds[3 * 4 + r], s3));
        acc = __fadd_rn(acc, __fmul_rn(hp[r], sub));
        x4_out[base + r * H + h] = acc;
    }
}

// 2. Exact RoPE on qk_rope_head_dim = 64 (interleaved pair rotation)
__global__ void ds41_rope_qk_kernel(
    float* __restrict__ qk_rope,      // [M, num_heads, 64]
    const int32_t* __restrict__ pos,  // [M]
    float rope_theta,
    int M, int num_heads
) {
    const int m = blockIdx.y;
    const int hd = blockIdx.x;
    const int pair = threadIdx.x; // 0..31 (64 / 2)
    if (m >= M || hd >= num_heads || pair >= 32) return;

    float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * pair) / 64.0f);
    float angle = static_cast<float>(pos[m]) * freq;
    float cs = cosf(angle);
    float sn = sinf(angle);

    float* p = qk_rope + (static_cast<size_t>(m) * num_heads + hd) * 64;
    float x0 = p[2 * pair];
    float x1 = p[2 * pair + 1];
    p[2 * pair]     = __fadd_rn(__fmul_rn(x0, cs), -__fmul_rn(x1, sn));
    p[2 * pair + 1] = __fadd_rn(__fmul_rn(x0, sn),  __fmul_rn(x1, cs));
}

// 3. Zero-Barrier Warp-Shuffle FlashDecoding Attention over Top-512 CSA2 + SWA-128 + attn_sink[head]
//    One warp (32 lanes, ZERO shared memory, ZERO __syncthreads!) per (row m, head hd).
//    Each lane holds 16 dims (4 x float4) of Q and O in registers -> coalesced 128-bit K/V bursts!
__global__ void ds41_csa2_swa_flash_decode_kernel(
    const float* __restrict__ Q,             // [M, H_rank=16, D=512]
    const float* __restrict__ K_pool,        // [N_pool, D=512]
    const float* __restrict__ V_pool,        // [N_pool, D=512]
    const int32_t* __restrict__ kv_indices,  // [M, K_total]
    const int32_t* __restrict__ kv_counts,   // [M]
    const float* __restrict__ attn_sink,     // [H_rank=16] learned sink logit per head!
    float* __restrict__ O_out,               // [M, H_rank=16, D=512]
    float scale,                             // 1 / sqrt(512)
    int M, int H_rank, int D, int max_kv
) {
    const int m = blockIdx.y;
    const int hd = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M || hd >= H_rank) return;

    const int lane = threadIdx.x; // 0..31 -> 4 float4s = 16 floats/lane = 512 dims/warp!
    const int kv_len = min(max(0, kv_counts[m]), max_kv);
    const float4* q_v = reinterpret_cast<const float4*>(Q + (static_cast<size_t>(m) * H_rank + hd) * D);
    const int32_t* idx_ptr = kv_indices + static_cast<size_t>(m) * max_kv;

    float4 q_reg[4];
    float4 o_acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        q_reg[c] = __ldg(q_v + c * 32 + lane);
        o_acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Online softmax initialized with DeepSeek's learned attention sink logit!
    float m_max = attn_sink[hd];
    float l_sum = 1.0f;

    for (int j = 0; j < kv_len; ++j) {
        const int32_t kv_id = idx_ptr[j];
        if (kv_id < 0) continue; // Skip masked/padded sentinel KV slots before pointer arithmetic!
        const float4* k_v = reinterpret_cast<const float4*>(K_pool + static_cast<size_t>(kv_id) * D);
        const float4* v_v = reinterpret_cast<const float4*>(V_pool + static_cast<size_t>(kv_id) * D);

        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 kv = __ldg(k_v + c * 32 + lane);
            dot = fmaf(q_reg[c].x, kv.x, fmaf(q_reg[c].y, kv.y, fmaf(q_reg[c].z, kv.z, fmaf(q_reg[c].w, kv.w, dot))));
        }
        // Warp-wide butterfly reduction (5 register shuffles, ZERO barriers!)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float logit = dot * scale;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = expf(m_max - new_max);
        const float exp_new = expf(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 vv = __ldg(v_v + c * 32 + lane);
            o_acc[c].x = fmaf(o_acc[c].x, exp_old, exp_new * vv.x);
            o_acc[c].y = fmaf(o_acc[c].y, exp_old, exp_new * vv.y);
            o_acc[c].z = fmaf(o_acc[c].z, exp_old, exp_new * vv.z);
            o_acc[c].w = fmaf(o_acc[c].w, exp_old, exp_new * vv.w);
        }
        m_max = new_max;
    }

    const float inv_l = 1.0f / l_sum;
    float4* o_v = reinterpret_cast<float4*>(O_out + (static_cast<size_t>(m) * H_rank + hd) * D);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        o_v[c * 32 + lane] = make_float4(o_acc[c].x * inv_l, o_acc[c].y * inv_l,
                                         o_acc[c].z * inv_l, o_acc[c].w * inv_l);
    }
}

// 3b. Split-K Exact 1214 Shared-Latent FP4-KV (272B/entry) 16-Head Broadcast FlashDecoding!
//     Grid = (SPLIT_K, M) -> saturates ALL 48 GB10 SMs even at C1 (M=6 x SPLIT_K=8 = 48 CTAs!).
//     Each CTA decodes FP4 KV ONCE into shared mem and broadcasts across all 16 local heads!
__global__ void ds41_mla_fp4kv_splitk_kernel(
    const float* __restrict__ Q,             // [M, 16, 512]
    const uint8_t* __restrict__ KV_fp4,      // [N_pool, 256]
    const uint8_t* __restrict__ KV_scale,    // [N_pool, 16]
    const int32_t* __restrict__ kv_indices,  // [M, max_kv]
    const int32_t* __restrict__ kv_counts,   // [M]
    const float* __restrict__ attn_sink,     // [16]
    float* __restrict__ part_O,              // [M, SPLIT_K, 16, 512]
    float* __restrict__ part_m,              // [M, SPLIT_K, 16]
    float* __restrict__ part_l,              // [M, SPLIT_K, 16]
    float scale,
    int M, int max_kv, int split_k
) {
    const int sp = blockIdx.x;
    const int m  = blockIdx.y;
    if (m >= M || sp >= split_k) return;
    const int hd = threadIdx.y;   // 0..15
    const int lane = threadIdx.x; // 0..31
    const int tid = hd * 32 + lane;

    const int kv_len = min(max(0, kv_counts[m]), max_kv);
    const int chunk = (kv_len + split_k - 1) / split_k;
    const int j_start = sp * chunk;
    const int j_end = min(kv_len, j_start + chunk);

    const int32_t* idx_ptr = kv_indices + static_cast<size_t>(m) * max_kv;
    const float4* q_v = reinterpret_cast<const float4*>(Q + (static_cast<size_t>(m) * 16 + hd) * 512);

    float4 q_reg[4], o_acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        q_reg[c] = __ldg(q_v + c * 32 + lane);
        o_acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    // Only split 0 includes DeepSeek's learned attn_sink[hd]!
    float m_max = (sp == 0) ? attn_sink[hd] : -1e30f;
    float l_sum = (sp == 0) ? 1.0f : 0.0f;

    __shared__ float sm_kv[4][512];

    for (int j0 = j_start; j0 < j_end; j0 += 4) {
        const int batch = min(4, j_end - j0);
        if (tid < 256) {
            // Exact official 1214 `model.py:760`: Compressed KV uses groups of 16 with 32 E4M3 scales (288B)!
            // tid = 0..255 covers 2 dims each (512 dims) -> group of 16 dims = tid >> 3 (0..31)! (Fixes Astra P0-08!)
            const int blk = tid >> 3;
            for (int b = 0; b < batch; ++b) {
                const int32_t kv_id = idx_ptr[j0 + b];
                if (kv_id < 0) {
                    sm_kv[b][2 * tid]     = 0.0f;
                    sm_kv[b][2 * tid + 1] = 0.0f;
                    continue;
                }
                uint8_t s_byte = __ldg(KV_scale + static_cast<size_t>(kv_id) * 32 + blk);
                __nv_fp8_e4m3 f8;
                *reinterpret_cast<uint8_t*>(&f8) = s_byte;
                float sc = float(f8);
                uint8_t packed = __ldg(KV_fp4 + static_cast<size_t>(kv_id) * 256 + tid);
                float2 f2 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1)));
                sm_kv[b][2 * tid]     = f2.x * sc;
                sm_kv[b][2 * tid + 1] = f2.y * sc;
            }
        }
        __syncthreads();

        for (int b = 0; b < batch; ++b) {
            if (idx_ptr[j0 + b] < 0) continue; // Exclude masked/padded KV slots from softmax denominator!
            const float4* kv_v = reinterpret_cast<const float4*>(sm_kv[b]);
            float4 kv_reg[4];
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv_reg[c] = kv_v[c * 32 + lane];
                dot = fmaf(q_reg[c].x, kv_reg[c].x, fmaf(q_reg[c].y, kv_reg[c].y,
                      fmaf(q_reg[c].z, kv_reg[c].z, fmaf(q_reg[c].w, kv_reg[c].w, dot))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float logit = dot * scale;
            const float new_max = fmaxf(m_max, logit);
            const float exp_old = expf(m_max - new_max);
            const float exp_new = expf(logit - new_max);
            l_sum = fmaf(l_sum, exp_old, exp_new);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                o_acc[c].x = fmaf(o_acc[c].x, exp_old, exp_new * kv_reg[c].x);
                o_acc[c].y = fmaf(o_acc[c].y, exp_old, exp_new * kv_reg[c].y);
                o_acc[c].z = fmaf(o_acc[c].z, exp_old, exp_new * kv_reg[c].z);
                o_acc[c].w = fmaf(o_acc[c].w, exp_old, exp_new * kv_reg[c].w);
            }
            m_max = new_max;
        }
        __syncthreads();
    }

    const size_t p_idx = (static_cast<size_t>(m) * split_k + sp) * 16 + hd;
    float4* po_v = reinterpret_cast<float4*>(part_O + p_idx * 512);
    #pragma unroll
    for (int c = 0; c < 4; ++c) po_v[c * 32 + lane] = o_acc[c];
    if (lane == 0) {
        part_m[p_idx] = m_max;
        part_l[p_idx] = l_sum;
    }
}

// Stage 2: Exact log-sum-exp combine across SPLIT_K splits in canonical ascending split order!
__global__ void ds41_mla_splitk_reduce_kernel(
    const float* __restrict__ part_O, // [M, SPLIT_K, 16, 512]
    const float* __restrict__ part_m, // [M, SPLIT_K, 16]
    const float* __restrict__ part_l, // [M, SPLIT_K, 16]
    float* __restrict__ O_out,        // [M, 16, 512]
    int M, int split_k
) {
    const int hd = blockIdx.x;
    const int m  = blockIdx.y;
    const int d  = threadIdx.x; // 512 threads = 1 thread/dim!
    if (m >= M || hd >= 16 || d >= 512) return;

    float g_max = -1e30f;
    for (int sp = 0; sp < split_k; ++sp) {
        g_max = fmaxf(g_max, part_m[(static_cast<size_t>(m) * split_k + sp) * 16 + hd]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        const size_t p_idx = (static_cast<size_t>(m) * split_k + sp) * 16 + hd;
        float w = expf(part_m[p_idx] - g_max);
        g_l = fmaf(part_l[p_idx], w, g_l);
        g_o = fmaf(part_O[p_idx * 512 + d], w, g_o);
    }
    O_out[(static_cast<size_t>(m) * 16 + hd) * 512 + d] = g_o / g_l;
}

// 4. Shared-Expert SwiGLU clamp kernel (pairs with ds41_dense_fp8_block32_gemv)
__global__ void ds41_swiglu_clamp_kernel(
    const float* __restrict__ gate, // [M, I]
    const float* __restrict__ up,   // [M, I]
    float* __restrict__ act,        // [M, I]
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float g = fminf(gate[idx], kSwiGluLimit);
    float u = fmaxf(-kSwiGluLimit, fminf(up[idx], kSwiGluLimit));
    float silu_g = g / (1.0f + expf(-g));
    act[idx] = __fmul_rn(silu_g, u);
}

// 5. Zero-Host-Bubble Device-Side Router-to-Bucket Partitioner (for CUDA Graphs!)
//    Splits active routed experts (0..383) into Bucket 1 (m_cnt == 1, cold 240 GB/s)
//    and Bucket 2 (m_cnt >= 2, hot FP16-TC) purely on GPU with ZERO host sync!
__global__ void ds41_device_bucket_partition_kernel(
    const int32_t* __restrict__ expert_ids, // [M, top_k=6]
    int M, int top_k,
    int32_t* __restrict__ cold_experts,     // [384]
    int32_t* __restrict__ cold_rows,        // [384]
    int32_t* __restrict__ hot_experts,      // [384]
    int32_t* __restrict__ hot_offsets,      // [385]
    int32_t* __restrict__ hot_rows,         // [M * 6]
    int32_t* __restrict__ out_counts        // [2]: {num_cold, num_hot}
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t cnt[kNumRoutedExperts];
    for (int e = 0; e < kNumRoutedExperts; ++e) cnt[e] = 0;
    for (int i = 0; i < M * top_k; ++i) {
        int32_t e = expert_ids[i];
        if (e >= 0 && e < kNumRoutedExperts) cnt[e]++;
    }
    int32_t n_cold = 0, n_hot = 0, hot_cursor = 0;
    hot_offsets[0] = 0;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        if (cnt[e] == 1) {
            cold_experts[n_cold] = e;
            // Find the 1 row that selected expert e
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    if (expert_ids[m * top_k + k] == e) cold_rows[n_cold] = m;
                }
            }
            n_cold++;
        } else if (cnt[e] >= 2) {
            hot_experts[n_hot] = e;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    if (expert_ids[m * top_k + k] == e) hot_rows[hot_cursor++] = m;
                }
            }
            n_hot++;
            hot_offsets[n_hot] = hot_cursor;
        }
    }
    out_counts[0] = n_cold;
    out_counts[1] = n_hot;
}

// 6. Zero-Host-Bubble Device-Side Active-Expert CSR + Canonical `token_to_pairs` Packer!
//    Consumes dynamic router outputs `expert_ids[M_bucket, top_k]` and `router_weights[M_bucket, top_k]`
//    and populates fixed-grid CUDA-Graph-safe CSR arrays (`active_exp`, `expert_offs`,
//    `expert_rows`, `pair_weights`, `token_to_pairs`) in canonical ascending expert ID order.
//    Unused trailing slots have `expert_offs[ei+1] == expert_offs[ei]` -> instant CTA exit!
__device__ __forceinline__ void ds41_device_pack_routed_pairs_impl(
    const int32_t* __restrict__ expert_ids,     // [M_bucket, top_k]
    const float* __restrict__ router_weights,   // [M_bucket, top_k]
    int M_act, int M_bucket, int top_k, int max_active_slots, int weight_slab_experts,
    int32_t* __restrict__ active_exp,           // [max_active_slots]
    int32_t* __restrict__ expert_offs,          // [max_active_slots + 1]
    int32_t* __restrict__ expert_rows,          // [M_bucket * top_k]
    float* __restrict__ pair_weights,           // [M_bucket * top_k]
    int32_t* __restrict__ token_to_pairs        // [M_bucket, top_k]
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    M_act = min(M_bucket, max(0, M_act));

    int32_t counts[kNumRoutedExperts];
    for (int e = 0; e < kNumRoutedExperts; ++e) counts[e] = 0;
    for (int i = 0; i < M_act * top_k; ++i) {
        int32_t e = expert_ids[i];
        if (e >= 0 && e < kNumRoutedExperts) counts[e]++;
    }
    for (int i = 0; i < M_bucket * top_k; ++i) {
        token_to_pairs[i] = -1;
    }

    int32_t n_ae = 0;
    int32_t cursor = 0;
    expert_offs[0] = 0;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        if (counts[e] == 0) continue;
        if (n_ae < max_active_slots) {
            active_exp[n_ae] = (weight_slab_experts > 0) ? (e % weight_slab_experts) : e;
            for (int m = 0; m < M_act; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    if (expert_ids[m * top_k + k] == e) {
                        expert_rows[cursor] = m;
                        pair_weights[cursor] = router_weights[m * top_k + k];
                        token_to_pairs[m * top_k + k] = cursor;
                        cursor++;
                    }
                }
            }
            n_ae++;
            expert_offs[n_ae] = cursor;
        }
    }
    for (int ei = n_ae; ei < max_active_slots; ++ei) {
        active_exp[ei] = 0;
        expert_offs[ei + 1] = cursor;
    }
}

__global__ void ds41_device_pack_routed_pairs_kernel(
    const int32_t* __restrict__ expert_ids,     // [M, top_k]
    const float* __restrict__ router_weights,   // [M, top_k]
    int M, int top_k, int max_active_slots, int weight_slab_experts,
    int32_t* __restrict__ active_exp,           // [max_active_slots]
    int32_t* __restrict__ expert_offs,          // [max_active_slots + 1]
    int32_t* __restrict__ expert_rows,          // [M * top_k]
    float* __restrict__ pair_weights,           // [M * top_k]
    int32_t* __restrict__ token_to_pairs        // [M, top_k]
) {
    ds41_device_pack_routed_pairs_impl(
        expert_ids, router_weights, M, M, top_k, max_active_slots, weight_slab_experts,
        active_exp, expert_offs, expert_rows, pair_weights, token_to_pairs);
}

// Device-active-M variant for canonicalized CUDA Graph buckets:
// reads M_act = min(M_bucket, max(0, *d_active_m)) so padded rows >= M_act NEVER enter CSR or execute experts!
__global__ void ds41_device_pack_routed_pairs_devm_kernel(
    const int32_t* __restrict__ expert_ids,     // [M_bucket, top_k]
    const float* __restrict__ router_weights,   // [M_bucket, top_k]
    int M_bucket,
    const int32_t* __restrict__ d_active_m,     // device scalar active M
    int top_k, int max_active_slots, int weight_slab_experts,
    int32_t* __restrict__ active_exp,           // [max_active_slots]
    int32_t* __restrict__ expert_offs,          // [max_active_slots + 1]
    int32_t* __restrict__ expert_rows,          // [M_bucket * top_k]
    float* __restrict__ pair_weights,           // [M_bucket * top_k]
    int32_t* __restrict__ token_to_pairs        // [M_bucket, top_k]
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int M_act = d_active_m ? min(M_bucket, max(0, static_cast<int>(*d_active_m))) : M_bucket;
    ds41_device_pack_routed_pairs_impl(
        expert_ids, router_weights, M_act, M_bucket, top_k, max_active_slots, weight_slab_experts,
        active_exp, expert_offs, expert_rows, pair_weights, token_to_pairs);
}

} // namespace ds41::cuda

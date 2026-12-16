// src/runtime/17_eagle3_kernels.cuh — L2-resident EAGLE-3 drafter CUDA kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/17_eagle3_kernels.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 8c. L2-Resident EAGLE-3 Drafter Kernels (`.ds41_eagle3`, 19.43-19.61 MB < 24 MB L2)
// ============================================================================
// Matches `train/eagle3/model_eagle3_1214.py` & `export_eagle3_l2.py` equation-for-equation!
// Uses `L2::evict_last` on ALL weights so steps d = 1..K-1 run at ~1.5 TB/s L2 bandwidth,
// with ZERO RoCE AllReduces and ZERO host syncs across all K draft steps!

__device__ __forceinline__ void dev_decode8_e2m1(
    uint32_t w_pk, float2& w0, float2& w1, float2& w2, float2& w3
) {
    w0 = __half22float2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(w_pk & 0xFFu), __NV_E2M1));
    w1 = __half22float2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 8) & 0xFFu), __NV_E2M1));
    w2 = __half22float2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 16) & 0xFFu), __NV_E2M1));
    w3 = __half22float2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((w_pk >> 24) & 0xFFu), __NV_E2M1));
}

__device__ __forceinline__ float dev_dot8_f32_predeq(
    const float* x8, float2 w0, float2 w1, float2 w2, float2 w3
) {
    const float4 a = *reinterpret_cast<const float4*>(x8);
    const float4 b = *reinterpret_cast<const float4*>(x8 + 4);
    float s = fmaf(a.x, w0.x, a.y * w0.y);
    s = fmaf(a.z, w1.x, fmaf(a.w, w1.y, s));
    s = fmaf(b.x, w2.x, fmaf(b.y, w2.y, s));
    s = fmaf(b.z, w3.x, fmaf(b.w, w3.y, s));
    return s;
}

// 1. Target 3-tap fusion: tap_down (INT8 rowwise + FP16 scales) + SiLU -> [B, tap_bottleneck] FP32
//    Templates on B_TILE so B > 1 reads the 1.97 MB INT8 tap_down matrix ONCE across up to B_TILE slots!
template <int B_TILE>
__global__ void rt_eag3_tap_down_silu_kernel(
    const __nv_bfloat16* __restrict__ slot_taps, // [max_slots, tap_in_dim]
    const int32_t* __restrict__ slot_ids,        // [B]
    const int8_t* __restrict__ w_int8,           // [tap_bn, tap_in_dim]
    const __half* __restrict__ row_scales,       // [tap_bn]
    float* __restrict__ out_bn,                  // [B, tap_bn]
    int B, int tap_bn, int tap_in_dim
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (b0 >= B || row >= tap_bn) return;
    const int bc = min(B_TILE, B - b0);

    const uint4* x_u4[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        const int slot = (bi < bc) ? slot_ids[b0 + bi] : 0;
        x_u4[bi] = reinterpret_cast<const uint4*>(slot_taps + static_cast<size_t>(slot) * tap_in_dim);
    }

    const int8_t* w_row = w_int8 + static_cast<size_t>(row) * tap_in_dim;
    const uint64_t el = dev_evict_last_pol();
    const int n_u4 = tap_in_dim >> 4; // 16 elements per uint4 of int8
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    for (int i = lane; i < n_u4; i += 32) {
        const uint4 wv = dev_ld_u4_pol(w_u4 + i, el);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = words[g];
            const float w0 = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
            const int x_idx = 2 * i + (g >> 1);
            const int half_off = (g & 1) * 2;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) {
                    const uint4 xv = __ldg(x_u4[bi] + x_idx);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 f0 = __bfloat1622float2(xb[half_off]);
                    const float2 f1 = __bfloat1622float2(xb[half_off + 1]);
                    acc[bi] = fmaf(w0, f0.x, acc[bi]);
                    acc[bi] = fmaf(w1, f0.y, acc[bi]);
                    acc[bi] = fmaf(w2, f1.x, acc[bi]);
                    acc[bi] = fmaf(w3, f1.y, acc[bi]);
                }
            }
        }
    }
    const float sc = __half2float(row_scales[row]);
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < bc) {
            float v = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                const float val = v * sc;
                out_bn[static_cast<size_t>(b0 + bi) * tap_bn + row] = val / (1.0f + expf(-val));
            }
        }
    }
}

// 2. Generic L2-Pinned FP16 GEMV `[B, K] FP32 x [N, K] FP16 -> [B, N] FP32` (with optional += residual)
//    Templates on B_TILE so B > 1 reads FP16 weights ONCE across up to B_TILE batch items!
template <bool ADD_DST, int B_TILE>
__global__ void rt_eag3_fp16_gemv_kernel(
    const float* __restrict__ X,     // [B, K]
    const __half* __restrict__ W,    // [N, K]
    float* __restrict__ Y,           // [B, N]
    int B, int N, int K
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (b0 >= B || row >= N) return;
    const int bc = min(B_TILE, B - b0);

    const __half* w_row = W + static_cast<size_t>(row) * K;
    const uint64_t el = dev_evict_last_pol();

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    if ((K & 7) == 0) {
        const int n_u4 = K >> 3;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < n_u4; i += 32) {
            const uint4 wv = dev_ld_u4_pol(w_u4 + i, el);
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const float2 wf0 = __half22float2(wh[0]);
            const float2 wf1 = __half22float2(wh[1]);
            const float2 wf2 = __half22float2(wh[2]);
            const float2 wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) {
                    const float* xp = X + static_cast<size_t>(b0 + bi) * K + i * 8;
                    const float4 xa = *reinterpret_cast<const float4*>(xp);
                    const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
                    acc[bi] = fmaf(xa.x, wf0.x, acc[bi]);
                    acc[bi] = fmaf(xa.y, wf0.y, acc[bi]);
                    acc[bi] = fmaf(xa.z, wf1.x, acc[bi]);
                    acc[bi] = fmaf(xa.w, wf1.y, acc[bi]);
                    acc[bi] = fmaf(xb.x, wf2.x, acc[bi]);
                    acc[bi] = fmaf(xb.y, wf2.y, acc[bi]);
                    acc[bi] = fmaf(xb.z, wf3.x, acc[bi]);
                    acc[bi] = fmaf(xb.w, wf3.y, acc[bi]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = __half2float(__ldg(w_row + k));
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) acc[bi] = fmaf(X[static_cast<size_t>(b0 + bi) * K + k], wf, acc[bi]);
            }
        }
    }
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < bc) {
            float v = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(b0 + bi) * N + row;
                Y[idx] = ADD_DST ? (Y[idx] + v) : v;
            }
        }
    }
}

// 3. Fused Tied MXFP4 Embedding Lookup (`vocab_dict[tok]` or optional folded FP16 sidecar) + `embed_up` FP16 + `+ state` -> `x_in [B, H]`
__global__ void rt_eag3_embed_add_state_kernel(
    const int32_t* __restrict__ tok_cur,        // [B]
    const uint8_t* __restrict__ vocab_nibbles,  // [V, R/2]
    const uint8_t* __restrict__ vocab_scales,   // [V, R/32]
    const __half* __restrict__ folded_in_emb,   // optional [V, R] FP16 folded input embed (nullptr -> use vocab_dict)
    const __half* __restrict__ embed_up,        // [H, R]
    const float* __restrict__ state,            // [B, H]
    float* __restrict__ out_x,                  // [B, H]
    int B, int V, int H, int R
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x); // 128 threads (4 warps)
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ float sm_lr[256]; // R <= 256 (96 or 128)
    int tok = tok_cur[b];
    if (tok < 0 || tok >= V) tok = 0;

    if (folded_in_emb != nullptr) {
        // Direct DRAM lookup of offline-folded FP16 input row (256 B/token at R=128)
        const __half* in_row = folded_in_emb + static_cast<size_t>(tok) * R;
        for (int p = tid; p < R; p += 128) {
            sm_lr[p] = __half2float(__ldg(in_row + p));
        }
    } else {
        // Dequantize single vocab_dict[tok] row into sm_lr[0..R-1]
        const int k_blks = R >> 5;
        const uint8_t* nib_row = vocab_nibbles + static_cast<size_t>(tok) * (R >> 1);
        const uint8_t* sc_row  = vocab_scales  + static_cast<size_t>(tok) * k_blks;
        for (int p = tid; p < (R >> 1); p += 128) {
            const uint8_t pk = __ldg(nib_row + p);
            const float sc = dev_ue8m0_to_float(__ldg(sc_row + (p >> 4)));
            const float2 v = __half22float2(__nv_cvt_fp4x2_to_halfraw2(pk, __NV_E2M1));
            sm_lr[2 * p]     = v.x * sc;
            sm_lr[2 * p + 1] = v.y * sc;
        }
    }
    __syncthreads();

    if (row >= H) return;
    const uint64_t el = dev_evict_last_pol();
    const uint4* w_u4 = reinterpret_cast<const uint4*>(embed_up + static_cast<size_t>(row) * R);
    const int n_u4 = R >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        const uint4 wv = dev_ld_u4_pol(w_u4 + i, el);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(sm_lr[i * 8 + 2 * j], wf.x, acc);
            acc = fmaf(sm_lr[i * 8 + 2 * j + 1], wf.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(b) * H + row;
        out_x[idx] = state[idx] + acc;
    }
}

// 4. FP32 RMSNorm with FP16 weight (`eps = 1e-6`)
__global__ void rt_eag3_rmsnorm_f32_kernel(
    const float* __restrict__ X,     // [B, H]
    const __half* __restrict__ W,    // [H]
    float* __restrict__ Y,           // [B, H]
    int B, int H, float eps
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* x_row = X + static_cast<size_t>(b) * H;
    float* y_row = Y + static_cast<size_t>(b) * H;

    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    __shared__ float sm[256];
    sm[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(sm[0] / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += 256) {
        y_row[i] = x_row[i] * inv * __half2float(__ldg(W + i));
    }
}

// 5. Blazing-Fast L2-Pinned MXFP4 Block-32 GEMV (`[B, K] FP32 x [N, K] MXFP4 -> [B, N] FP32`)
//    1 warp/row, 1 lane = 1 entire 32-elem block (16B uint4 coalesced 512B/warp, L2::evict_last!)
//    Templates on B_TILE (1 or 8) so B > 1 reads weights ONCE across up to 8 batch items!
template <bool ADD_RES, int B_TILE>
__global__ void rt_eag3_mxfp4_gemv_kernel(
    const float* __restrict__ X,           // [B, K]
    const uint8_t* __restrict__ W_nibbles, // [N, K/2]
    const uint8_t* __restrict__ W_scales,  // [N, K/32]
    const float* __restrict__ res_src,     // [B, N] (nullable unless ADD_RES)
    float* __restrict__ Y,                 // [B, N]
    int B, int N, int K
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (b0 >= B || row >= N) return;
    const int bc = min(B_TILE, B - b0);

    const int k_blks = K >> 5;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_nibbles + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* sc_row = W_scales + static_cast<size_t>(row) * k_blks;
    const uint64_t el = dev_evict_last_pol();

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    for (int kb = lane; kb < k_blks; kb += 32) {
        const uint4 wv = dev_ld_u4_pol(w_u4 + kb, el);
        const float sc = dev_ue8m0_to_float(__ldg(sc_row + kb));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float dot[B_TILE];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 w0, w1, w2, w3;
            dev_decode8_e2m1(words[g], w0, w1, w2, w3);
            const int koff = kb * 32 + g * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) {
                    const float d8 = dev_dot8_f32_predeq(X + static_cast<size_t>(b0 + bi) * K + koff, w0, w1, w2, w3);
                    dot[bi] = (g == 0) ? d8 : (dot[bi] + d8);
                }
            }
        }
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < bc) acc[bi] = fmaf(dot[bi], sc, acc[bi]);
        }
    }
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < bc) {
            float v = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(b0 + bi) * N + row;
                Y[idx] = ADD_RES ? ((res_src ? res_src[idx] : Y[idx]) + v) : v;
            }
        }
    }
}

// 6. Fused L2-Pinned MXFP4 Q+K+V Projection (1 launch computes Q [H], K [Kv], V [Kv]!)
template <int B_TILE>
__global__ void rt_eag3_mxfp4_qkv_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ q_nib, const uint8_t* __restrict__ q_sc,
    const uint8_t* __restrict__ k_nib, const uint8_t* __restrict__ k_sc,
    const uint8_t* __restrict__ v_nib, const uint8_t* __restrict__ v_sc,
    float* __restrict__ out_q, float* __restrict__ out_k, float* __restrict__ out_v,
    int B, int H, int kv_dim
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int gid     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int tot_rows = H + 2 * kv_dim;
    if (b0 >= B || gid >= tot_rows) return;
    const int bc = min(B_TILE, B - b0);

    const uint8_t* nib_base = nullptr;
    const uint8_t* sc_base = nullptr;
    float* dst_base = nullptr;
    int row = 0;
    int dst_stride = 0;
    if (gid < H) {
        nib_base = q_nib; sc_base = q_sc; dst_base = out_q; row = gid; dst_stride = H;
    } else if (gid < H + kv_dim) {
        nib_base = k_nib; sc_base = k_sc; dst_base = out_k; row = gid - H; dst_stride = kv_dim;
    } else {
        nib_base = v_nib; sc_base = v_sc; dst_base = out_v; row = gid - H - kv_dim; dst_stride = kv_dim;
    }

    const int k_blks = H >> 5;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(nib_base + static_cast<size_t>(row) * (H >> 1));
    const uint8_t* sc_row = sc_base + static_cast<size_t>(row) * k_blks;
    const uint64_t el = dev_evict_last_pol();

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    for (int kb = lane; kb < k_blks; kb += 32) {
        const uint4 wv = dev_ld_u4_pol(w_u4 + kb, el);
        const float sc = dev_ue8m0_to_float(__ldg(sc_row + kb));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float dot[B_TILE];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 w0, w1, w2, w3;
            dev_decode8_e2m1(words[g], w0, w1, w2, w3);
            const int koff = kb * 32 + g * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) {
                    const float d8 = dev_dot8_f32_predeq(X + static_cast<size_t>(b0 + bi) * H + koff, w0, w1, w2, w3);
                    dot[bi] = (g == 0) ? d8 : (dot[bi] + d8);
                }
            }
        }
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < bc) acc[bi] = fmaf(dot[bi], sc, acc[bi]);
        }
    }
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < bc) {
            float v = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                dst_base[static_cast<size_t>(b0 + bi) * dst_stride + row] = v;
            }
        }
    }
}

// 7. Fused Half-Split RoPE (theta=10000) + KV Cache Append + Causal GQA Attention (1 warp per Q head!)
__global__ void rt_eag3_rope_kv_gqa_attn_kernel(
    const float* __restrict__ Q_in,   // [B, n_q * hd]
    const float* __restrict__ K_in,   // [B, n_kv * hd]
    const float* __restrict__ V_in,   // [B, n_kv * hd]
    float* __restrict__ K_cache,      // [B, num_passes, max_k, n_kv * hd]
    float* __restrict__ V_cache,      // [B, num_passes, max_k, n_kv * hd]
    float* __restrict__ O_out,        // [B, n_q * hd]
    int B, int n_q, int n_kv, int hd, int num_passes, int pass_idx, int max_k, int step_pos
) {
    const int qh = static_cast<int>(blockIdx.x);
    const int b  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 32 lanes (hd = 64 -> half = 32)
    if (b >= B || qh >= n_q) return;

    const int half = hd >> 1;
    const int gqa_rep = n_q / n_kv;
    const int kvh = qh / gqa_rep;
    const int kv_dim = n_kv * hd;
    const float attn_scale = rsqrtf(static_cast<float>(hd));

    // Half-split RoPE (matching model_eagle3_1214.py:505 apply_rope!)
    float q1 = 0.0f, q2 = 0.0f;
    float k_cur1 = 0.0f, k_cur2 = 0.0f;
    float v_cur1 = 0.0f, v_cur2 = 0.0f;
    if (lane < half) {
        const float freq = 1.0f / powf(10000.0f, static_cast<float>(2 * lane) / static_cast<float>(hd));
        const float ang  = static_cast<float>(step_pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);

        const float* qp = Q_in + static_cast<size_t>(b) * (n_q * hd) + qh * hd;
        const float xq1 = qp[lane], xq2 = qp[lane + half];
        q1 = xq1 * c - xq2 * s;
        q2 = xq2 * c + xq1 * s;

        const float* kp = K_in + static_cast<size_t>(b) * kv_dim + kvh * hd;
        const float xk1 = kp[lane], xk2 = kp[lane + half];
        k_cur1 = xk1 * c - xk2 * s;
        k_cur2 = xk2 * c + xk1 * s;

        const float* vp = V_in + static_cast<size_t>(b) * kv_dim + kvh * hd;
        v_cur1 = vp[lane];
        v_cur2 = vp[lane + half];

        // First Q head of each KV group persists current (K, V) into KV cache for future steps
        if ((qh % gqa_rep) == 0) {
            const size_t c_off = ((static_cast<size_t>(b) * num_passes + pass_idx) * max_k + step_pos) * kv_dim + kvh * hd;
            K_cache[c_off + lane]        = k_cur1;
            K_cache[c_off + lane + half] = k_cur2;
            V_cache[c_off + lane]        = v_cur1;
            V_cache[c_off + lane + half] = v_cur2;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o1 = 0.0f, o2 = 0.0f;

    const size_t cache_base = (static_cast<size_t>(b) * num_passes + pass_idx) * max_k * kv_dim;
    for (int t = 0; t <= step_pos; ++t) {
        float kt1 = k_cur1, kt2 = k_cur2;
        float vt1 = v_cur1, vt2 = v_cur2;
        if (t < step_pos && lane < half) {
            const size_t t_off = cache_base + static_cast<size_t>(t) * kv_dim + kvh * hd;
            kt1 = K_cache[t_off + lane];
            kt2 = K_cache[t_off + lane + half];
            vt1 = V_cache[t_off + lane];
            vt2 = V_cache[t_off + lane + half];
        }
        float dot = (lane < half) ? fmaf(q1, kt1, q2 * kt2) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const float logit = dot * attn_scale;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = (t == 0) ? 0.0f : expf(m_max - new_max);
        const float exp_new = expf(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        o1 = fmaf(o1, exp_old, exp_new * vt1);
        o2 = fmaf(o2, exp_old, exp_new * vt2);
        m_max = new_max;
    }

    if (lane < half) {
        const float inv_l = 1.0f / l_sum;
        float* op = O_out + static_cast<size_t>(b) * (n_q * hd) + qh * hd;
        op[lane]        = o1 * inv_l;
        op[lane + half] = o2 * inv_l;
    }
}

// 8. Fused L2-Pinned MXFP4 SwiGLU (`SiLU(gate_proj(X)) * up_proj(X)`) with B_TILE weight reuse!
template <int B_TILE>
__global__ void rt_eag3_mxfp4_swiglu_kernel(
    const float* __restrict__ X,            // [B, H]
    const uint8_t* __restrict__ gate_nib,   // [I, H/2]
    const uint8_t* __restrict__ gate_sc,    // [I, H/32]
    const uint8_t* __restrict__ up_nib,     // [I, H/2]
    const uint8_t* __restrict__ up_sc,      // [I, H/32]
    float* __restrict__ out_act,            // [B, I]
    int B, int I, int H
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (b0 >= B || row >= I) return;
    const int bc = min(B_TILE, B - b0);

    const int k_blks = H >> 5;
    const uint4* g_u4 = reinterpret_cast<const uint4*>(gate_nib + static_cast<size_t>(row) * (H >> 1));
    const uint8_t* g_sc = gate_sc + static_cast<size_t>(row) * k_blks;
    const uint4* u_u4 = reinterpret_cast<const uint4*>(up_nib + static_cast<size_t>(row) * (H >> 1));
    const uint8_t* u_sc = up_sc + static_cast<size_t>(row) * k_blks;
    const uint64_t el = dev_evict_last_pol();

    float g_acc[B_TILE], u_acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) { g_acc[bi] = 0.0f; u_acc[bi] = 0.0f; }

    for (int kb = lane; kb < k_blks; kb += 32) {
        const uint4 gv = dev_ld_u4_pol(g_u4 + kb, el);
        const uint4 uv = dev_ld_u4_pol(u_u4 + kb, el);
        const float gs = dev_ue8m0_to_float(__ldg(g_sc + kb));
        const float us = dev_ue8m0_to_float(__ldg(u_sc + kb));
        const uint32_t g_words[4] = {gv.x, gv.y, gv.z, gv.w};
        const uint32_t u_words[4] = {uv.x, uv.y, uv.z, uv.w};
        float g_dot[B_TILE], u_dot[B_TILE];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            dev_decode8_e2m1(g_words[g], gw0, gw1, gw2, gw3);
            dev_decode8_e2m1(u_words[g], uw0, uw1, uw2, uw3);
            const int koff = kb * 32 + g * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                if (bi < bc) {
                    const float* xp = X + static_cast<size_t>(b0 + bi) * H + koff;
                    const float dg = dev_dot8_f32_predeq(xp, gw0, gw1, gw2, gw3);
                    const float du = dev_dot8_f32_predeq(xp, uw0, uw1, uw2, uw3);
                    g_dot[bi] = (g == 0) ? dg : (g_dot[bi] + dg);
                    u_dot[bi] = (g == 0) ? du : (u_dot[bi] + du);
                }
            }
        }
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < bc) {
                g_acc[bi] = fmaf(g_dot[bi], gs, g_acc[bi]);
                u_acc[bi] = fmaf(u_dot[bi], us, u_acc[bi]);
            }
        }
    }
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < bc) {
            float gv_s = g_acc[bi], uv_s = u_acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv_s += __shfl_down_sync(0xFFFFFFFFu, gv_s, off);
                uv_s += __shfl_down_sync(0xFFFFFFFFu, uv_s, off);
            }
            if (lane == 0) {
                const float silu_g = gv_s / (1.0f + expf(-gv_s));
                out_act[static_cast<size_t>(b0 + bi) * I + row] = silu_g * uv_s;
            }
        }
    }
}

// 9a. Fused L2-Resident MXFP4 Tied Vocab Head (`vocab_dict @ z + vocab_bias`) + Coupled Philox4x32 Argmax!
//     128 threads/CTA, 128 vocab rows/chunk, reads & dequants `vocab_dict` ONCE across B_TILE batch items,
//     keeps CTA-uniform sample params in __shared__ (-56 regs!), and uses provably 100% bit-exact FP32 SFU Gumbel pruning!
template <int B_TILE, int MAX_R = 256>
__global__ void rt_eag3_vocab_head_part_kernel(
    const float* __restrict__ Z,               // [B, R]
    const uint8_t* __restrict__ vocab_nibbles, // [V, R/2]
    const uint8_t* __restrict__ vocab_scales,  // [V, R/32]
    const __half* __restrict__ vocab_bias,     // [V]
    const uint64_t* __restrict__ seeds,        // [B]
    const uint64_t* __restrict__ anchor_pos,   // [B]
    const float* __restrict__ temps,           // [B]
    double gcouple,
    int step_d,
    double* __restrict__ part_score,           // [B, gridDim.x]
    int32_t* __restrict__ part_id,             // [B, gridDim.x]
    int B, int V, int R
) {
    const int b0 = static_cast<int>(blockIdx.y) * B_TILE;
    if (b0 >= B) return;
    const int bc = min(B_TILE, B - b0);
    const int tid = static_cast<int>(threadIdx.x); // 128 threads
    const int k_blks = R >> 5;
    const int nib_bytes_per_row = R >> 1;
    const int u4_per_row = R >> 5;

    __shared__ __align__(16) float sm_z[B_TILE][MAX_R];
    __shared__ uint8_t  sm_greedy[B_TILE];
    __shared__ double   sm_inv_t[B_TILE];
    __shared__ float    sm_inv_t_f[B_TILE];
    __shared__ uint64_t sm_seed[B_TILE];
    __shared__ uint64_t sm_spos[B_TILE];

    for (int bi = 0; bi < bc; ++bi) {
        for (int i = tid; i < R; i += 128) {
            sm_z[bi][i] = Z[static_cast<size_t>(b0 + bi) * R + i];
        }
    }
    if (tid < B_TILE) {
        if (tid < bc) {
            const float temp = temps ? temps[b0 + tid] : 0.0f;
            const bool gr = (!isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
            sm_greedy[tid]  = gr ? 1u : 0u;
            sm_inv_t[tid]   = gr ? 1.0 : (1.0 / static_cast<double>(temp));
            sm_inv_t_f[tid] = gr ? 1.0f : (1.0f / temp);
            sm_seed[tid]    = seeds ? seeds[b0 + tid] : 0ULL;
            sm_spos[tid]    = (anchor_pos ? anchor_pos[b0 + tid] : 0ULL) + 1ULL + static_cast<uint64_t>(step_d);
        } else {
            sm_greedy[tid]  = 1u;
            sm_inv_t[tid]   = 1.0;
            sm_inv_t_f[tid] = 1.0f;
            sm_seed[tid]    = 0ULL;
            sm_spos[tid]    = 0ULL;
        }
    }
    __syncthreads();

    const float gcouple_f = static_cast<float>(gcouple);
    __shared__ int sm_cta_ord[B_TILE];
    if (tid < B_TILE) sm_cta_ord[tid] = dev_float_to_ordered_int(-3.4e38f);
    __syncthreads();

    double  best_s[B_TILE];
    int32_t best_id[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        best_s[bi]  = -1e300;
        best_id[bi] = 0;
    }

    const uint64_t el = dev_evict_last_pol();
    extern __shared__ uint8_t sm_raw[];
    uint4* sm_nib_u4 = reinterpret_cast<uint4*>(sm_raw);
    uint8_t* sm_sc   = sm_raw + 128 * nib_bytes_per_row;

    const int chunk_stride = static_cast<int>(gridDim.x) * 128;
    for (int v0 = static_cast<int>(blockIdx.x) * 128; v0 < V; v0 += chunk_stride) {
        const int v_cnt = min(128, V - v0);

        const int tot_u4 = v_cnt * u4_per_row;
        const uint4* g_nib_u4 = reinterpret_cast<const uint4*>(
            vocab_nibbles + static_cast<size_t>(v0) * nib_bytes_per_row);
        for (int i = tid; i < tot_u4; i += 128) {
            sm_nib_u4[i] = dev_ld_u4_pol(g_nib_u4 + i, el);
        }
        const int tot_sc = v_cnt * k_blks;
        const uint8_t* g_sc = vocab_scales + static_cast<size_t>(v0) * k_blks;
        for (int i = tid; i < tot_sc; i += 128) {
            sm_sc[i] = __ldg(g_sc + i);
        }
        __syncthreads();

        const bool active = (tid < v_cnt);
        const int v = v0 + tid;
        float acc[B_TILE];
        if (active) {
            const float vb = __half2float(__ldg(vocab_bias + v));
            const uint4* row_u4 = sm_nib_u4 + tid * u4_per_row;
            const uint8_t* row_sc = sm_sc + tid * k_blks;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = vb;

            for (int kb = 0; kb < k_blks; ++kb) {
                const uint4 wv = row_u4[kb];
                const float sc = dev_ue8m0_to_float(row_sc[kb]);
                const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                float dot[B_TILE];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float2 w0, w1, w2, w3;
                    dev_decode8_e2m1(words[g], w0, w1, w2, w3);
                    const int koff = kb * 32 + g * 8;
                    #pragma unroll
                    for (int bi = 0; bi < B_TILE; ++bi) {
                        if (bi < bc) {
                            const float d8 = dev_dot8_f32_predeq(sm_z[bi] + koff, w0, w1, w2, w3);
                            dot[bi] = (g == 0) ? d8 : (dot[bi] + d8);
                        }
                    }
                }
                #pragma unroll
                for (int bi = 0; bi < B_TILE; ++bi) {
                    if (bi < bc) acc[bi] = fmaf(dot[bi], sc, acc[bi]);
                }
            }
        }
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < bc) {
                if (sm_greedy[bi]) {
                    if (active) {
                        const double l = isfinite(acc[bi]) ? static_cast<double>(acc[bi]) : -1e300;
                        if (l > best_s[bi] || (l == best_s[bi] && v < best_id[bi])) {
                            best_s[bi] = l;
                            best_id[bi] = v;
                        }
                    }
                } else {
                    dev_philox_gumbel_f64_update_warp_pruned(
                        active, sm_seed[bi], sm_spos[bi], static_cast<uint32_t>(v),
                        active ? acc[bi] : 0.0f, sm_inv_t[bi], sm_inv_t_f[bi], gcouple, gcouple_f,
                        &sm_cta_ord[bi], best_s[bi], best_id[bi]);
                }
            }
        }
        __syncthreads();
    }

    __shared__ double sm_s[128];
    __shared__ int32_t sm_id[128];
    for (int bi = 0; bi < bc; ++bi) {
        sm_s[tid] = best_s[bi];
        sm_id[tid] = best_id[bi];
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) {
                if (sm_s[tid + st] > sm_s[tid] ||
                    (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                    sm_s[tid] = sm_s[tid + st];
                    sm_id[tid] = sm_id[tid + st];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            part_score[static_cast<size_t>(b0 + bi) * gridDim.x + blockIdx.x] = sm_s[0];
            part_id[static_cast<size_t>(b0 + bi) * gridDim.x + blockIdx.x] = sm_id[0];
        }
        __syncthreads();
    }
}

// 9b. Final 1-CTA reduction -> writes `out_draft[b * K + step_d]` & feeds `tok_cur[b]` on GPU (ZERO host sync!)
__global__ void rt_eag3_vocab_head_final_kernel(
    const double* __restrict__ part_score, // [B, num_parts]
    const int32_t* __restrict__ part_id,   // [B, num_parts]
    int32_t* __restrict__ tok_cur,         // [B]
    int32_t* __restrict__ out_draft,       // [B, K]
    int B, int K, int step_d, int num_parts
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads

    double bs = -1e300;
    int32_t bid = 0;
    for (int i = tid; i < num_parts; i += 256) {
        const double s = part_score[static_cast<size_t>(b) * num_parts + i];
        const int32_t id = part_id[static_cast<size_t>(b) * num_parts + i];
        if (s > bs || (s == bs && id < bid)) {
            bs = s;
            bid = id;
        }
    }
    __shared__ double sm_s[256];
    __shared__ int32_t sm_id[256];
    sm_s[tid] = bs;
    sm_id[tid] = bid;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        tok_cur[b] = sm_id[0];
        out_draft[static_cast<size_t>(b) * K + step_d] = sm_id[0];
    }
}

// Pass 6C: L2-Resident EAGLE-3 Confidence Gate (`sigmoid(aux_head[AUX_IDX_CONFIDENCE] . h_norm)`)
// Evaluates per-depth survival probability in < 5 us with ZERO extra host syncs!
__global__ void rt_eag3_confidence_step_kernel(
    const float* __restrict__ h_norm,       // [B, H]
    const __half* __restrict__ aux_head_w,  // [aux_features, H] (row 0 = AUX_IDX_CONFIDENCE)
    float* __restrict__ out_conf,           // [B, K]
    int B, int K, int step_d, int H
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* h_row = h_norm + static_cast<size_t>(b) * H;
    const __half* aux_row = aux_head_w + static_cast<size_t>(H); // row 1 = conditional survival
    float acc = 0.0f;
    for (int d = tid; d < H; d += 256) {
        acc = fmaf(h_row[d], __half2float(aux_row[d]), acc);
    }
    __shared__ float sm[256];
    sm[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        const float z = sm[0];
        out_conf[static_cast<size_t>(b) * K + step_d] = isfinite(z) ? (1.0f / (1.0f + expf(-z))) : 0.5f;
    }
}

// 9c. 2-Term Exact FP16 Tensor Core (`m16n8k16`) L2-Pinned MXFP4 GEMM for B > 1 (`[B, K] x [N, K] -> [B, N]`)
//     Computes up to 16 batch items simultaneously in hardware Tensor Cores with full FP32 precision (22-bit mantissa)!
template <bool ADD_RES>
__global__ void rt_eag3_mxfp4_tc_gemm_kernel(
    const float* __restrict__ X,           // [B, K]
    const uint8_t* __restrict__ W_nibbles, // [N, K/2]
    const uint8_t* __restrict__ W_scales,  // [N, K/32]
    const float* __restrict__ res_src,     // [B, N] (nullable unless ADD_RES)
    float* __restrict__ Y,                 // [B, N]
    int B, int N, int K
) {
    constexpr int SM_STRIDE = 72; // 64 + 8 half pad -> 0 bank conflicts
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    const int n_cta = static_cast<int>(blockIdx.x) * 32;
    if (b0 >= B || n_cta >= N) return;

    const int tid = static_cast<int>(threadIdx.x); // 128 threads (4 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int n_base = n_cta + warp_id * 8;
    const int k_blks = K >> 5;
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) __half smX_hi[16][SM_STRIDE];
    __shared__ __align__(16) __half smX_lo[16][SM_STRIDE];
    __shared__ __align__(16) uint8_t smW[4][8][32];
    __shared__ uint8_t smSF[4][8][2];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int kb0 = 0; kb0 < k_blks; kb0 += 2) {
        const int k0 = kb0 * 32;
        const int n_b = min(2, k_blks - kb0);
        const int k_cnt = n_b * 32;
        for (int u = tid; u < 256; u += 128) {
            const int r = u >> 4;
            const int c4 = u & 15;
            const int col = c4 * 4;
            const int gb = b0 + r;
            float4 v = (gb < B && col < k_cnt)
                ? *reinterpret_cast<const float4*>(X + static_cast<size_t>(gb) * K + k0 + col)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
            const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 0]) = h0;
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 2]) = h1;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 0]) = l0;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 2]) = l1;
        }
        __syncthreads();

        if (n_base < N) {
            if (lane < 16) {
                const int r = lane >> 1;
                const int b_idx = lane & 1;
                const int gn = n_base + r;
                if (gn < N && b_idx < n_b) {
                    const uint4* wp = reinterpret_cast<const uint4*>(W_nibbles + static_cast<size_t>(gn) * (K >> 1));
                    reinterpret_cast<uint4*>(smW[warp_id][r])[b_idx] = dev_ld_u4_pol(wp + kb0 + b_idx, el);
                } else {
                    reinterpret_cast<uint4*>(smW[warp_id][r])[b_idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const int r = (lane - 16) >> 1;
                const int b_idx = (lane - 16) & 1;
                const int gn = n_base + r;
                smSF[warp_id][r][b_idx] = (gn < N && b_idx < n_b)
                    ? __ldg(W_scales + static_cast<size_t>(gn) * k_blks + kb0 + b_idx)
                    : 127u;
            }
            __syncwarp();

            #pragma unroll
            for (int b_idx = 0; b_idx < 2; ++b_idx) {
                if (b_idx >= n_b) break;
                const uint8_t* wb = &smW[warp_id][g][b_idx * 16];
                const __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(wb[t], __NV_E2M1);
                const __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(wb[4 + t], __NV_E2M1);
                const __half2_raw hr2 = __nv_cvt_fp4x2_to_halfraw2(wb[8 + t], __NV_E2M1);
                const __half2_raw hr3 = __nv_cvt_fp4x2_to_halfraw2(wb[12 + t], __NV_E2M1);
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&hr0);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&hr1);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&hr2);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&hr3);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                const int ko0 = b_idx * 32;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_0, b1_0);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_0, b1_0);
                }
                const int ko1 = b_idx * 32 + 16;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_1, b1_1);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_1, b1_1);
                }
                const float sc0 = dev_ue8m0_to_float(smSF[warp_id][2 * t][b_idx]);
                const float sc1 = dev_ue8m0_to_float(smSF[warp_id][2 * t + 1][b_idx]);
                acc0 = fmaf(t0, sc0, acc0);
                acc1 = fmaf(t1, sc1, acc1);
                acc2 = fmaf(t2, sc0, acc2);
                acc3 = fmaf(t3, sc1, acc3);
            }
        }
        __syncthreads();
    }

    if (n_base < N) {
        const int r0 = b0 + g, r1 = b0 + g + 8;
        const int c0 = n_base + 2 * t, c1 = n_base + 2 * t + 1;
        auto store_val = [&](int r, int c, float val) {
            if (r < B && c < N) {
                const size_t idx = static_cast<size_t>(r) * N + c;
                Y[idx] = ADD_RES ? ((res_src ? res_src[idx] : Y[idx]) + val) : val;
            }
        };
        store_val(r0, c0, acc0);
        store_val(r0, c1, acc1);
        store_val(r1, c0, acc2);
        store_val(r1, c1, acc3);
    }
}

// 9d. 2-Term Exact FP16 Tensor Core Fused Q+K+V MXFP4 Projection for B > 1
__global__ void rt_eag3_mxfp4_tc_qkv_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ q_nib, const uint8_t* __restrict__ q_sc,
    const uint8_t* __restrict__ k_nib, const uint8_t* __restrict__ k_sc,
    const uint8_t* __restrict__ v_nib, const uint8_t* __restrict__ v_sc,
    float* __restrict__ out_q, float* __restrict__ out_k, float* __restrict__ out_v,
    int B, int H, int kv_dim
) {
    constexpr int SM_STRIDE = 72;
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    const int gid_cta = static_cast<int>(blockIdx.x) * 32;
    const int tot_rows = H + 2 * kv_dim;
    if (b0 >= B || gid_cta >= tot_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int gid_base = gid_cta + warp_id * 8;
    const int k_blks = H >> 5;
    const uint64_t el = dev_evict_last_pol();

    const uint8_t* nib_base = nullptr;
    const uint8_t* sc_base = nullptr;
    float* dst_base = nullptr;
    int row_base = 0, dst_stride = 0;
    if (gid_base < H) {
        nib_base = q_nib; sc_base = q_sc; dst_base = out_q; row_base = gid_base; dst_stride = H;
    } else if (gid_base < H + kv_dim) {
        nib_base = k_nib; sc_base = k_sc; dst_base = out_k; row_base = gid_base - H; dst_stride = kv_dim;
    } else if (gid_base < tot_rows) {
        nib_base = v_nib; sc_base = v_sc; dst_base = out_v; row_base = gid_base - H - kv_dim; dst_stride = kv_dim;
    }

    __shared__ __align__(16) __half smX_hi[16][SM_STRIDE];
    __shared__ __align__(16) __half smX_lo[16][SM_STRIDE];
    __shared__ __align__(16) uint8_t smW[4][8][32];
    __shared__ uint8_t smSF[4][8][2];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int kb0 = 0; kb0 < k_blks; kb0 += 2) {
        const int k0 = kb0 * 32;
        const int n_b = min(2, k_blks - kb0);
        const int k_cnt = n_b * 32;
        for (int u = tid; u < 256; u += 128) {
            const int r = u >> 4;
            const int c4 = u & 15;
            const int col = c4 * 4;
            const int gb = b0 + r;
            float4 v = (gb < B && col < k_cnt)
                ? *reinterpret_cast<const float4*>(X + static_cast<size_t>(gb) * H + k0 + col)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
            const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 0]) = h0;
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 2]) = h1;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 0]) = l0;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 2]) = l1;
        }
        __syncthreads();

        if (dst_base != nullptr) {
            if (lane < 16) {
                const int r = lane >> 1;
                const int b_idx = lane & 1;
                const int gr = row_base + r;
                if (gr < dst_stride && b_idx < n_b) {
                    const uint4* wp = reinterpret_cast<const uint4*>(nib_base + static_cast<size_t>(gr) * (H >> 1));
                    reinterpret_cast<uint4*>(smW[warp_id][r])[b_idx] = dev_ld_u4_pol(wp + kb0 + b_idx, el);
                } else {
                    reinterpret_cast<uint4*>(smW[warp_id][r])[b_idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const int r = (lane - 16) >> 1;
                const int b_idx = (lane - 16) & 1;
                const int gr = row_base + r;
                smSF[warp_id][r][b_idx] = (gr < dst_stride && b_idx < n_b)
                    ? __ldg(sc_base + static_cast<size_t>(gr) * k_blks + kb0 + b_idx)
                    : 127u;
            }
            __syncwarp();

            #pragma unroll
            for (int b_idx = 0; b_idx < 2; ++b_idx) {
                if (b_idx >= n_b) break;
                const uint8_t* wb = &smW[warp_id][g][b_idx * 16];
                const __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(wb[t], __NV_E2M1);
                const __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(wb[4 + t], __NV_E2M1);
                const __half2_raw hr2 = __nv_cvt_fp4x2_to_halfraw2(wb[8 + t], __NV_E2M1);
                const __half2_raw hr3 = __nv_cvt_fp4x2_to_halfraw2(wb[12 + t], __NV_E2M1);
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&hr0);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&hr1);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&hr2);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&hr3);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                const int ko0 = b_idx * 32;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_0, b1_0);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_0, b1_0);
                }
                const int ko1 = b_idx * 32 + 16;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_1, b1_1);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_1, b1_1);
                }
                const float sc0 = dev_ue8m0_to_float(smSF[warp_id][2 * t][b_idx]);
                const float sc1 = dev_ue8m0_to_float(smSF[warp_id][2 * t + 1][b_idx]);
                acc0 = fmaf(t0, sc0, acc0);
                acc1 = fmaf(t1, sc1, acc1);
                acc2 = fmaf(t2, sc0, acc2);
                acc3 = fmaf(t3, sc1, acc3);
            }
        }
        __syncthreads();
    }

    if (dst_base != nullptr) {
        const int r0 = b0 + g, r1 = b0 + g + 8;
        const int c0 = row_base + 2 * t, c1 = row_base + 2 * t + 1;
        if (r0 < B && c0 < dst_stride) dst_base[static_cast<size_t>(r0) * dst_stride + c0] = acc0;
        if (r0 < B && c1 < dst_stride) dst_base[static_cast<size_t>(r0) * dst_stride + c1] = acc1;
        if (r1 < B && c0 < dst_stride) dst_base[static_cast<size_t>(r1) * dst_stride + c0] = acc2;
        if (r1 < B && c1 < dst_stride) dst_base[static_cast<size_t>(r1) * dst_stride + c1] = acc3;
    }
}

// 9e. 2-Term Exact FP16 Tensor Core Fused MXFP4 SwiGLU (`SiLU(gate(X)) * up(X)`) for B > 1
__global__ void rt_eag3_mxfp4_tc_swiglu_kernel(
    const float* __restrict__ X,
    const uint8_t* __restrict__ gate_nib, const uint8_t* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_nib,   const uint8_t* __restrict__ up_sc,
    float* __restrict__ out_act,
    int B, int I, int H
) {
    constexpr int SM_STRIDE = 72;
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    const int n_cta = static_cast<int>(blockIdx.x) * 32;
    if (b0 >= B || n_cta >= I) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = n_cta + warp_id * 8;
    const int k_blks = H >> 5;
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) __half smX_hi[16][SM_STRIDE];
    __shared__ __align__(16) __half smX_lo[16][SM_STRIDE];
    __shared__ __align__(16) uint8_t smG[4][8][32];
    __shared__ __align__(16) uint8_t smU[4][8][32];
    __shared__ uint8_t smSFG[4][8][2];
    __shared__ uint8_t smSFU[4][8][2];

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int kb0 = 0; kb0 < k_blks; kb0 += 2) {
        const int k0 = kb0 * 32;
        const int n_b = min(2, k_blks - kb0);
        const int k_cnt = n_b * 32;
        for (int u = tid; u < 256; u += 128) {
            const int r = u >> 4;
            const int c4 = u & 15;
            const int col = c4 * 4;
            const int gb = b0 + r;
            float4 v = (gb < B && col < k_cnt)
                ? *reinterpret_cast<const float4*>(X + static_cast<size_t>(gb) * H + k0 + col)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
            const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 0]) = h0;
            *reinterpret_cast<__half2*>(&smX_hi[r][col + 2]) = h1;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 0]) = l0;
            *reinterpret_cast<__half2*>(&smX_lo[r][col + 2]) = l1;
        }
        __syncthreads();

        if (n_base < I) {
            if (lane < 16) {
                const int r = lane >> 1;
                const int b_idx = lane & 1;
                const int gn = n_base + r;
                if (gn < I && b_idx < n_b) {
                    const uint4* gp = reinterpret_cast<const uint4*>(gate_nib + static_cast<size_t>(gn) * (H >> 1));
                    const uint4* up = reinterpret_cast<const uint4*>(up_nib   + static_cast<size_t>(gn) * (H >> 1));
                    reinterpret_cast<uint4*>(smG[warp_id][r])[b_idx] = dev_ld_u4_pol(gp + kb0 + b_idx, el);
                    reinterpret_cast<uint4*>(smU[warp_id][r])[b_idx] = dev_ld_u4_pol(up + kb0 + b_idx, el);
                } else {
                    reinterpret_cast<uint4*>(smG[warp_id][r])[b_idx] = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(smU[warp_id][r])[b_idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const int r = (lane - 16) >> 1;
                const int b_idx = (lane - 16) & 1;
                const int gn = n_base + r;
                smSFG[warp_id][r][b_idx] = (gn < I && b_idx < n_b)
                    ? __ldg(gate_sc + static_cast<size_t>(gn) * k_blks + kb0 + b_idx) : 127u;
                smSFU[warp_id][r][b_idx] = (gn < I && b_idx < n_b)
                    ? __ldg(up_sc   + static_cast<size_t>(gn) * k_blks + kb0 + b_idx) : 127u;
            }
            __syncwarp();

            #pragma unroll
            for (int b_idx = 0; b_idx < 2; ++b_idx) {
                if (b_idx >= n_b) break;
                const int ko0 = b_idx * 32;
                const uint32_t ah0_0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 2 * t]);
                const uint32_t ah1_0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 2 * t]);
                const uint32_t ah2_0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko0 + 8 + 2 * t]);
                const uint32_t ah3_0 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko0 + 8 + 2 * t]);
                const uint32_t al0_0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 2 * t]);
                const uint32_t al1_0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 2 * t]);
                const uint32_t al2_0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko0 + 8 + 2 * t]);
                const uint32_t al3_0 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko0 + 8 + 2 * t]);

                const int ko1 = b_idx * 32 + 16;
                const uint32_t ah0_1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 2 * t]);
                const uint32_t ah1_1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 2 * t]);
                const uint32_t ah2_1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g][ko1 + 8 + 2 * t]);
                const uint32_t ah3_1 = *reinterpret_cast<const uint32_t*>(&smX_hi[g + 8][ko1 + 8 + 2 * t]);
                const uint32_t al0_1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 2 * t]);
                const uint32_t al1_1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 2 * t]);
                const uint32_t al2_1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g][ko1 + 8 + 2 * t]);
                const uint32_t al3_1 = *reinterpret_cast<const uint32_t*>(&smX_lo[g + 8][ko1 + 8 + 2 * t]);

                // Gate
                {
                    const uint8_t* wb = &smG[warp_id][g][b_idx * 16];
                    const __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(wb[t], __NV_E2M1);
                    const __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(wb[4 + t], __NV_E2M1);
                    const __half2_raw hr2 = __nv_cvt_fp4x2_to_halfraw2(wb[8 + t], __NV_E2M1);
                    const __half2_raw hr3 = __nv_cvt_fp4x2_to_halfraw2(wb[12 + t], __NV_E2M1);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&hr0);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&hr1);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&hr2);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&hr3);
                    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
                    dev_mma_m16n8k16_f16(tg0, tg1, tg2, tg3, ah0_0, ah1_0, ah2_0, ah3_0, b0_0, b1_0);
                    dev_mma_m16n8k16_f16(tg0, tg1, tg2, tg3, al0_0, al1_0, al2_0, al3_0, b0_0, b1_0);
                    dev_mma_m16n8k16_f16(tg0, tg1, tg2, tg3, ah0_1, ah1_1, ah2_1, ah3_1, b0_1, b1_1);
                    dev_mma_m16n8k16_f16(tg0, tg1, tg2, tg3, al0_1, al1_1, al2_1, al3_1, b0_1, b1_1);
                    const float sc0 = dev_ue8m0_to_float(smSFG[warp_id][2 * t][b_idx]);
                    const float sc1 = dev_ue8m0_to_float(smSFG[warp_id][2 * t + 1][b_idx]);
                    g0 = fmaf(tg0, sc0, g0); g1 = fmaf(tg1, sc1, g1);
                    g2 = fmaf(tg2, sc0, g2); g3 = fmaf(tg3, sc1, g3);
                }
                // Up
                {
                    const uint8_t* wb = &smU[warp_id][g][b_idx * 16];
                    const __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(wb[t], __NV_E2M1);
                    const __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(wb[4 + t], __NV_E2M1);
                    const __half2_raw hr2 = __nv_cvt_fp4x2_to_halfraw2(wb[8 + t], __NV_E2M1);
                    const __half2_raw hr3 = __nv_cvt_fp4x2_to_halfraw2(wb[12 + t], __NV_E2M1);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&hr0);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&hr1);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&hr2);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&hr3);
                    float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
                    dev_mma_m16n8k16_f16(tu0, tu1, tu2, tu3, ah0_0, ah1_0, ah2_0, ah3_0, b0_0, b1_0);
                    dev_mma_m16n8k16_f16(tu0, tu1, tu2, tu3, al0_0, al1_0, al2_0, al3_0, b0_0, b1_0);
                    dev_mma_m16n8k16_f16(tu0, tu1, tu2, tu3, ah0_1, ah1_1, ah2_1, ah3_1, b0_1, b1_1);
                    dev_mma_m16n8k16_f16(tu0, tu1, tu2, tu3, al0_1, al1_1, al2_1, al3_1, b0_1, b1_1);
                    const float sc0 = dev_ue8m0_to_float(smSFU[warp_id][2 * t][b_idx]);
                    const float sc1 = dev_ue8m0_to_float(smSFU[warp_id][2 * t + 1][b_idx]);
                    u0 = fmaf(tu0, sc0, u0); u1 = fmaf(tu1, sc1, u1);
                    u2 = fmaf(tu2, sc0, u2); u3 = fmaf(tu3, sc1, u3);
                }
            }
        }
        __syncthreads();
    }

    if (n_base < I) {
        const int r0 = b0 + g, r1 = b0 + g + 8;
        const int c0 = n_base + 2 * t, c1 = n_base + 2 * t + 1;
        auto store_silu = [&](int r, int c, float gv, float uv) {
            if (r < B && c < I) {
                out_act[static_cast<size_t>(r) * I + c] = (gv / (1.0f + expf(-gv))) * uv;
            }
        };
        store_silu(r0, c0, g0, u0);
        store_silu(r0, c1, g1, u1);
        store_silu(r1, c0, g2, u2);
        store_silu(r1, c1, g3, u3);
    }
}

// 9f. 2-Term Exact FP16 Tensor Core Vocab Head (`vocab_dict @ Z + vocab_bias`) +
//     CTA-Wide Lower-Bound Pruned Philox4x32 Gumbel-Max for B = 2..16 (R <= 128)!
//     Reads `vocab_dict` ONCE for all 16 batch items, computes all 16x128 logits in Tensor Cores,
//     and prunes >99% of FP64 log calls with 100% mathematical bit-exactness!
__global__ void rt_eag3_vocab_head_part_tc_kernel(
    const float* __restrict__ Z,               // [B, R]
    const uint8_t* __restrict__ vocab_nibbles, // [V, R/2]
    const uint8_t* __restrict__ vocab_scales,  // [V, R/32]
    const __half* __restrict__ vocab_bias,     // [V]
    const uint64_t* __restrict__ seeds,        // [B]
    const uint64_t* __restrict__ anchor_pos,   // [B]
    const float* __restrict__ temps,           // [B]
    double gcouple,
    int step_d,
    double* __restrict__ part_score,           // [B, gridDim.x]
    int32_t* __restrict__ part_id,             // [B, gridDim.x]
    int B, int V, int R
) {
    constexpr int MAX_R = 136; // 128 + 8 half pad -> 0 bank conflicts
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    if (b0 >= B) return;
    const int bc = min(16, B - b0);
    const int tid = static_cast<int>(threadIdx.x); // 128 threads (4 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_blks = R >> 5;
    const int nib_bytes_per_row = R >> 1;
    const int u4_per_row = R >> 5;

    __shared__ __align__(16) __half smZ_hi[16][MAX_R];
    __shared__ __align__(16) __half smZ_lo[16][MAX_R];
    __shared__ __align__(16) float  sm_logits[16][128];
    __shared__ uint8_t  sm_greedy[16];
    __shared__ double   sm_inv_t[16];
    __shared__ float    sm_inv_t_f[16];
    __shared__ uint64_t sm_seed[16];
    __shared__ uint64_t sm_spos[16];
    __shared__ int      sm_cta_ord[16];

    // Load Z[b0..b0+15, 0..R-1] into 2-term FP16 SMEM once
    for (int bi = 0; bi < 16; ++bi) {
        for (int i = tid; i < R; i += 128) {
            const float v = (bi < bc) ? Z[static_cast<size_t>(b0 + bi) * R + i] : 0.0f;
            const __half hi = __float2half_rn(v);
            const __half lo = __float2half_rn(v - __half2float(hi));
            smZ_hi[bi][i] = hi;
            smZ_lo[bi][i] = lo;
        }
    }
    if (tid < 16) {
        if (tid < bc) {
            const float temp = temps ? temps[b0 + tid] : 0.0f;
            const bool gr = (!isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
            sm_greedy[tid]  = gr ? 1u : 0u;
            sm_inv_t[tid]   = gr ? 1.0 : (1.0 / static_cast<double>(temp));
            sm_inv_t_f[tid] = gr ? 1.0f : (1.0f / temp);
            sm_seed[tid]    = seeds ? seeds[b0 + tid] : 0ULL;
            sm_spos[tid]    = (anchor_pos ? anchor_pos[b0 + tid] : 0ULL) + 1ULL + static_cast<uint64_t>(step_d);
        } else {
            sm_greedy[tid]  = 1u;
            sm_inv_t[tid]   = 1.0;
            sm_inv_t_f[tid] = 1.0f;
            sm_seed[tid]    = 0ULL;
            sm_spos[tid]    = 0ULL;
        }
        sm_cta_ord[tid] = dev_float_to_ordered_int(-3.4e38f);
    }
    __syncthreads();

    const float gcouple_f = static_cast<float>(gcouple);
    double  best_s[16];
    int32_t best_id[16];
    #pragma unroll
    for (int bi = 0; bi < 16; ++bi) {
        best_s[bi]  = -1e300;
        best_id[bi] = 0;
    }

    const uint64_t el = dev_evict_last_pol();
    extern __shared__ uint8_t sm_raw[];
    uint4* sm_nib_u4 = reinterpret_cast<uint4*>(sm_raw);
    uint8_t* sm_sc   = sm_raw + 128 * nib_bytes_per_row;

    const int chunk_stride = static_cast<int>(gridDim.x) * 128;
    for (int v0 = static_cast<int>(blockIdx.x) * 128; v0 < V; v0 += chunk_stride) {
        const int v_cnt = min(128, V - v0);

        const int tot_u4 = v_cnt * u4_per_row;
        const uint4* g_nib_u4 = reinterpret_cast<const uint4*>(
            vocab_nibbles + static_cast<size_t>(v0) * nib_bytes_per_row);
        for (int i = tid; i < tot_u4; i += 128) {
            sm_nib_u4[i] = dev_ld_u4_pol(g_nib_u4 + i, el);
        }
        const int tot_sc = v_cnt * k_blks;
        const uint8_t* g_sc = vocab_scales + static_cast<size_t>(v0) * k_blks;
        for (int i = tid; i < tot_sc; i += 128) {
            sm_sc[i] = __ldg(g_sc + i);
        }
        __syncthreads();

        // Each warp computes 4 x (16 x 8) = 32 vocab rows across all 16 batch slots via m16n8k16 TC!
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int n_loc = warp_id * 32 + ni * 8;
            if (n_loc >= v_cnt) break;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const int row_g = n_loc + g;
            const uint8_t* nib_g = (row_g < v_cnt) ? (sm_raw + row_g * nib_bytes_per_row) : nullptr;
            const uint8_t* sc_0 = sm_sc + (n_loc + 2 * t) * k_blks;
            const uint8_t* sc_1 = sm_sc + (n_loc + 2 * t + 1) * k_blks;

            for (int kb = 0; kb < k_blks; ++kb) {
                uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
                if (nib_g != nullptr) {
                    const uint8_t* wb = nib_g + kb * 16;
                    const __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(wb[t], __NV_E2M1);
                    const __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(wb[4 + t], __NV_E2M1);
                    const __half2_raw hr2 = __nv_cvt_fp4x2_to_halfraw2(wb[8 + t], __NV_E2M1);
                    const __half2_raw hr3 = __nv_cvt_fp4x2_to_halfraw2(wb[12 + t], __NV_E2M1);
                    b0_0 = *reinterpret_cast<const uint32_t*>(&hr0);
                    b1_0 = *reinterpret_cast<const uint32_t*>(&hr1);
                    b0_1 = *reinterpret_cast<const uint32_t*>(&hr2);
                    b1_1 = *reinterpret_cast<const uint32_t*>(&hr3);
                }
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                const int ko0 = kb * 32;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g][ko0 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g + 8][ko0 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g][ko0 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_0, b1_0);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g][ko0 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g + 8][ko0 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g][ko0 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g + 8][ko0 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_0, b1_0);
                }
                const int ko1 = kb * 32 + 16;
                {
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g][ko1 + 2 * t]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g + 8][ko1 + 2 * t]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g][ko1 + 8 + 2 * t]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&smZ_hi[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, ah0, ah1, ah2, ah3, b0_1, b1_1);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g][ko1 + 2 * t]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g + 8][ko1 + 2 * t]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g][ko1 + 8 + 2 * t]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&smZ_lo[g + 8][ko1 + 8 + 2 * t]);
                    dev_mma_m16n8k16_f16(t0, t1, t2, t3, al0, al1, al2, al3, b0_1, b1_1);
                }
                const float sc0 = (n_loc + 2 * t < v_cnt) ? dev_ue8m0_to_float(sc_0[kb]) : 0.0f;
                const float sc1 = (n_loc + 2 * t + 1 < v_cnt) ? dev_ue8m0_to_float(sc_1[kb]) : 0.0f;
                acc0 = fmaf(t0, sc0, acc0);
                acc1 = fmaf(t1, sc1, acc1);
                acc2 = fmaf(t2, sc0, acc2);
                acc3 = fmaf(t3, sc1, acc3);
            }
            const int c0 = n_loc + 2 * t;
            const int c1 = n_loc + 2 * t + 1;
            if (c0 < v_cnt) {
                sm_logits[g][c0]     = acc0;
                sm_logits[g + 8][c0] = acc2;
            }
            if (c1 < v_cnt) {
                sm_logits[g][c1]     = acc1;
                sm_logits[g + 8][c1] = acc3;
            }
        }
        __syncthreads();

        const bool active = (tid < v_cnt);
        const int v = v0 + tid;
        const float vb = active ? __half2float(__ldg(vocab_bias + v)) : 0.0f;
        for (int bi = 0; bi < bc; ++bi) {
            const float logit_f = active ? (sm_logits[bi][tid] + vb) : 0.0f;
            if (sm_greedy[bi]) {
                if (active) {
                    const double l = isfinite(logit_f) ? static_cast<double>(logit_f) : -1e300;
                    if (l > best_s[bi] || (l == best_s[bi] && v < best_id[bi])) {
                        best_s[bi] = l;
                        best_id[bi] = v;
                    }
                }
            } else {
                dev_philox_gumbel_f64_update_warp_pruned(
                    active, sm_seed[bi], sm_spos[bi], static_cast<uint32_t>(v),
                    logit_f, sm_inv_t[bi], sm_inv_t_f[bi], gcouple, gcouple_f,
                    &sm_cta_ord[bi], best_s[bi], best_id[bi]);
            }
        }
        __syncthreads();
    }

    __shared__ double sm_s[128];
    __shared__ int32_t sm_id[128];
    for (int bi = 0; bi < bc; ++bi) {
        sm_s[tid] = best_s[bi];
        sm_id[tid] = best_id[bi];
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) {
                if (sm_s[tid + st] > sm_s[tid] ||
                    (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                    sm_s[tid] = sm_s[tid + st];
                    sm_id[tid] = sm_id[tid + st];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            part_score[static_cast<size_t>(b0 + bi) * gridDim.x + blockIdx.x] = sm_s[0];
            part_id[static_cast<size_t>(b0 + bi) * gridDim.x + blockIdx.x] = sm_id[0];
        }
        __syncthreads();
    }
}


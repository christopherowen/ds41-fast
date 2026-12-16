// src/runtime/13_moe_decode.cuh — MoE decode GEMV and persistent MXFP8xMXFP4 decode kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/13_moe_decode.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Dedicated Cold-DRAM Coalesced Warp-Per-Row MXFP4 GEMV W1+W3 & W2 for Small/Medium M (M <= 96)
//   - 100% coalesced 512B (4 x 128B cache line) bursts per warp via uint4 + L2::evict_first!
//   - Exact FP16 __hmul2 (0 rounding error for E4M3 x E2M1!) -> FP32 block-32 accumulation!
//   - Exact 1214 SwiGLU * rw -> BF16 -> block-32 MXFP8 quant!
//   - Identical per-token reduction order across M = 1..96 -> 0-ULP BIT-EXACT M=6 == 6 x M=1!
// ============================================================================
__global__ __launch_bounds__(128, 4) void rt_moe_exact1214_w1w3_gemv_kernel(
    const uint8_t* __restrict__ x_fp8,         // [M, K=5120]
    const uint8_t* __restrict__ x_scale,       // [M, 160]
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,         // [M*6, N=I_rank]
    uint8_t* __restrict__ act_sc_out,          // [M*6, I_rank/32]
    int K, int N
) {
    // Grid: ((N + 31) / 32, max_active), Block: 128 (4 warps, each warp computes 8 rows -> 32 cols = 1 block-32!)
    const int ei = static_cast<int>(blockIdx.y);
    const int nb = static_cast<int>(blockIdx.x);
    const int n_tile = nb * 32;
    if (n_tile >= N) return;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int warp_id = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;    // 0..31
    const int k_blocks = K >> 5;
    const int n_blocks = N >> 5;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    __shared__ float smAct[4][32];

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

    if (m_cnt == 1) {
        // Ultra-lean M=1 fast path (covers ~90% of decode experts at M=1..24 -> minimal regs, peak 245 GB/s!)
        const int rid = expert_rows[p0];
        const float rw = pair_rw[p0];
        const uint4* x_row_u4 = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rid) * K);
        const uint8_t* xs_row = x_scale + static_cast<size_t>(rid) * k_blocks;

        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int local_n = warp_id * 8 + r;
            const int gn = n_tile + local_n;
            if (gn >= N) break;

            const uint4* w1_row = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn) * (K >> 1));
            const uint4* w3_row = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn) * (K >> 1));

            float acc1 = 0.0f, acc3 = 0.0f;
            if (lane < k_blocks) {
                uint4 w1_cur = dev_ld_u4_pol(w1_row + lane, evict_first);
                uint4 w3_cur = dev_ld_u4_pol(w3_row + lane, evict_first);
                uint8_t s1_cur = dev_read_1scale_u8(s1_e, o1_e, gn, lane, k_blocks);
                uint8_t s3_cur = dev_read_1scale_u8(s3_e, o3_e, gn, lane, k_blocks);
                uint4 a0_cur = __ldg(x_row_u4 + lane * 2 + 0);
                uint4 a1_cur = __ldg(x_row_u4 + lane * 2 + 1);
                uint8_t as_cur = __ldg(xs_row + lane);
                for (int kb = lane; kb < k_blocks; kb += 32) {
                    const int kb_n = kb + 32;
                    uint4 w1_nxt{}, w3_nxt{}, a0_nxt{}, a1_nxt{};
                    uint8_t s1_nxt = 127u, s3_nxt = 127u, as_nxt = 127u;
                    if (kb_n < k_blocks) {
                        w1_nxt = dev_ld_u4_pol(w1_row + kb_n, evict_first);
                        w3_nxt = dev_ld_u4_pol(w3_row + kb_n, evict_first);
                        s1_nxt = dev_read_1scale_u8(s1_e, o1_e, gn, kb_n, k_blocks);
                        s3_nxt = dev_read_1scale_u8(s3_e, o3_e, gn, kb_n, k_blocks);
                        a0_nxt = __ldg(x_row_u4 + kb_n * 2 + 0);
                        a1_nxt = __ldg(x_row_u4 + kb_n * 2 + 1);
                        as_nxt = __ldg(xs_row + kb_n);
                    }
                    const float ws1 = dev_ue8m0_to_float(s1_cur);
                    const float ws3 = dev_ue8m0_to_float(s3_cur);
                    const float as  = dev_ue8m0_to_float(as_cur);
                    const float d1 = dev_dot32_e4m3_e2m1_exact(a0_cur, a1_cur, w1_cur);
                    const float d3 = dev_dot32_e4m3_e2m1_exact(a0_cur, a1_cur, w3_cur);
                    acc1 = fmaf(d1, ws1 * as, acc1);
                    acc3 = fmaf(d3, ws3 * as, acc3);
                    w1_cur = w1_nxt; w3_cur = w3_nxt;
                    s1_cur = s1_nxt; s3_cur = s3_nxt;
                    a0_cur = a0_nxt; a1_cur = a1_nxt; as_cur = as_nxt;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
                acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
            }
            if (lane == 0) {
                smAct[0][local_n] = exact1214_swiglu_rw(acc1, acc3, rw);
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            const float v = (n_tile + lane < N) ? smAct[0][lane] : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            if (n_tile + lane < N) {
                act_fp8_out[static_cast<size_t>(p0) * N + n_tile + lane] = q;
            }
            if (lane == 0) act_sc_out[static_cast<size_t>(p0) * n_blocks + nb] = s;
        }
        return;
    }

    // Multi-token path (chunks of 4 tokens/iter, exact same reduction order as m_cnt == 1 -> 0-ULP!)
    for (int m_off = 0; m_off < m_cnt; m_off += 4) {
        const int m_blk = min(4, m_cnt - m_off);
        const uint64_t w_pol = (m_off + 4 >= m_cnt) ? evict_first : evict_last;
        int32_t rids[4];
        float rws[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            rids[mi] = (mi < m_blk) ? expert_rows[p0 + m_off + mi] : -1;
            rws[mi]  = (mi < m_blk) ? pair_rw[p0 + m_off + mi] : 0.0f;
        }

        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int local_n = warp_id * 8 + r;
            const int gn = n_tile + local_n;
            if (gn >= N) break;

            const uint4* w1_row = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn) * (K >> 1));
            const uint4* w3_row = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn) * (K >> 1));

            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kb = lane; kb < k_blocks; kb += 32) {
                const uint4 w1_v = dev_ld_u4_pol(w1_row + kb, w_pol);
                const uint4 w3_v = dev_ld_u4_pol(w3_row + kb, w_pol);
                const float ws1 = dev_ue8m0_to_float(dev_read_1scale_u8(s1_e, o1_e, gn, kb, k_blocks));
                const float ws3 = dev_ue8m0_to_float(dev_read_1scale_u8(s3_e, o3_e, gn, kb, k_blocks));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi < m_blk) {
                        const size_t rbase = static_cast<size_t>(rids[mi]);
                        const uint4* xr = reinterpret_cast<const uint4*>(x_fp8 + rbase * K);
                        const uint4 a0 = __ldg(xr + kb * 2 + 0);
                        const uint4 a1 = __ldg(xr + kb * 2 + 1);
                        const float as = dev_ue8m0_to_float(__ldg(x_scale + rbase * k_blocks + kb));
                        const float d1 = dev_dot32_e4m3_e2m1_exact(a0, a1, w1_v);
                        const float d3 = dev_dot32_e4m3_e2m1_exact(a0, a1, w3_v);
                        acc1[mi] = fmaf(d1, ws1 * as, acc1[mi]);
                        acc3[mi] = fmaf(d3, ws3 * as, acc3[mi]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < m_blk) {
                    float v1 = acc1[mi], v3 = acc3[mi];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
                        v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
                    }
                    if (lane == 0) {
                        smAct[mi][local_n] = exact1214_swiglu_rw(v1, v3, rws[mi]);
                    }
                }
            }
        }
        __syncthreads();

        if (warp_id < m_blk) {
            const float v = (n_tile + lane < N) ? smAct[warp_id][lane] : 0.0f;
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
            const size_t pid = static_cast<size_t>(p0 + m_off + warp_id);
            if (n_tile + lane < N) {
                act_fp8_out[pid * N + n_tile + lane] = q;
            }
            if (lane == 0) act_sc_out[pid * n_blocks + nb] = s;
        }
        __syncthreads();
    }
}

// Coalesced Half-Warp-Per-Row (16 lanes/row -> 256B burst + L1-cached tail 32B!) MXFP4 GEMV W2!
// Grid: ((N + 63) / 64, max_active), Block: 128 (8 half-warps x 8 rows = 64 consecutive rows/CTA!)
// Uses 6 CTAs/SM occupancy + loop-invariant SMEM-hoisted activations + 1-row software prefetch for K==576!
__global__ __launch_bounds__(128, 6) void rt_moe_exact1214_w2_gemv_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, K]
    const uint8_t* __restrict__ act_scale,     // [M*6, K/32]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,          // [M*6, N=5120] exact FP32
    int K, int N
) {
    const int ei = static_cast<int>(blockIdx.y);
    const int n_tile = static_cast<int>(blockIdx.x) * 64;
    if (n_tile >= N) return;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int k_blocks = K >> 5;
    const uint8_t* w2_e = w2_ptrs[e];
    const uint8_t* s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4; // 0..7 (8 half-warps)
    const int hl = tid & 15; // 0..15 (16 lanes/row)

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    __shared__ __align__(16) uint8_t smA[4][576];
    __shared__ uint8_t smSFA[4][18];
    const bool use_smem_a = (K <= 576);
    const int u4_per_row = K >> 4;

    if (m_cnt == 1) {
        if (use_smem_a) {
            for (int u = tid; u < u4_per_row; u += 128) {
                reinterpret_cast<uint4*>(smA[0])[u] = __ldg(reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0) * K) + u);
            }
            if (tid < k_blocks) smSFA[0][tid] = __ldg(act_scale + static_cast<size_t>(p0) * k_blocks + tid);
            __syncthreads();
        }
        const uint4* act_u4 = use_smem_a
            ? reinterpret_cast<const uint4*>(smA[0])
            : reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(p0) * K);
        const uint8_t* act_sc = use_smem_a
            ? smSFA[0]
            : (act_scale + static_cast<size_t>(p0) * k_blocks);

        if (k_blocks == 18 && use_smem_a) {
            // Fast software-pipelined K=576 path: hoist loop-invariant activations once & prefetch next row!
            const uint4 a0_0 = act_u4[hl * 2 + 0];
            const uint4 a1_0 = act_u4[hl * 2 + 1];
            const float as_0 = dev_ue8m0_to_float(act_sc[hl]);
            uint4 a0_1{}, a1_1{};
            float as_1 = 0.0f;
            if (hl < 2) {
                a0_1 = act_u4[(16 + hl) * 2 + 0];
                a1_1 = act_u4[(16 + hl) * 2 + 1];
                as_1 = dev_ue8m0_to_float(act_sc[16 + hl]);
            }
            const int gn0 = n_tile + hw;
            if (gn0 >= N) return;
            const uint4* w2_r = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(gn0) * 288);
            uint4 wv_cur0 = dev_ld_u4_pol(w2_r + hl, evict_first);
            uint8_t ws_cur0 = dev_read_1scale_u8(s2_e, o2_e, gn0, hl, 18);
            uint4 wv_cur1{};
            uint8_t ws_cur1 = 127u;
            if (hl < 2) {
                wv_cur1 = dev_ld_u4_pol(w2_r + 16 + hl, evict_first);
                ws_cur1 = dev_read_1scale_u8(s2_e, o2_e, gn0, 16 + hl, 18);
            }
            #pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int gn = n_tile + r * 8 + hw;
                if (gn >= N) break;
                const int gn_n = n_tile + (r + 1) * 8 + hw;
                uint4 wv_nxt0{}, wv_nxt1{};
                uint8_t ws_nxt0 = 127u, ws_nxt1 = 127u;
                if (r + 1 < 8 && gn_n < N) {
                    const uint4* w2_rn = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(gn_n) * 288);
                    wv_nxt0 = dev_ld_u4_pol(w2_rn + hl, evict_first);
                    ws_nxt0 = dev_read_1scale_u8(s2_e, o2_e, gn_n, hl, 18);
                    if (hl < 2) {
                        wv_nxt1 = dev_ld_u4_pol(w2_rn + 16 + hl, evict_first);
                        ws_nxt1 = dev_read_1scale_u8(s2_e, o2_e, gn_n, 16 + hl, 18);
                    }
                }
                float acc = dev_dot32_e4m3_e2m1_exact(a0_0, a1_0, wv_cur0) * (dev_ue8m0_to_float(ws_cur0) * as_0);
                if (hl < 2) {
                    acc = fmaf(dev_dot32_e4m3_e2m1_exact(a0_1, a1_1, wv_cur1),
                               dev_ue8m0_to_float(ws_cur1) * as_1, acc);
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
                if (hl == 0) pair_out_f32[static_cast<size_t>(p0) * N + gn] = acc;
                wv_cur0 = wv_nxt0; ws_cur0 = ws_nxt0;
                wv_cur1 = wv_nxt1; ws_cur1 = ws_nxt1;
            }
            return;
        }

        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int gn = n_tile + r * 8 + hw;
            if (gn >= N) break;
            const uint4* w2_row = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(gn) * (K >> 1));
            float acc = 0.0f;
            for (int kb = hl; kb < k_blocks; kb += 16) {
                const uint4 wv = dev_ld_u4_pol(w2_row + kb, evict_first);
                const float ws = dev_ue8m0_to_float(dev_read_1scale_u8(s2_e, o2_e, gn, kb, k_blocks));
                const uint4 a0 = use_smem_a ? act_u4[kb * 2 + 0] : __ldg(act_u4 + kb * 2 + 0);
                const uint4 a1 = use_smem_a ? act_u4[kb * 2 + 1] : __ldg(act_u4 + kb * 2 + 1);
                const float as = dev_ue8m0_to_float(use_smem_a ? act_sc[kb] : __ldg(act_sc + kb));
                acc = fmaf(dev_dot32_e4m3_e2m1_exact(a0, a1, wv), ws * as, acc);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (hl == 0) pair_out_f32[static_cast<size_t>(p0) * N + gn] = acc;
        }
        return;
    }

    for (int m_off = 0; m_off < m_cnt; m_off += 4) {
        const int m_blk = min(4, m_cnt - m_off);
        const uint64_t w_pol = (m_off + 4 >= m_cnt) ? evict_first : evict_last;
        if (use_smem_a) {
            const int tot_u4 = m_blk * u4_per_row;
            for (int u = tid; u < tot_u4; u += 128) {
                const int mi = u / u4_per_row;
                const int c16 = u - mi * u4_per_row;
                reinterpret_cast<uint4*>(smA[mi])[c16] = __ldg(reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mi) * K) + c16);
            }
            const int tot_sc = m_blk * k_blocks;
            for (int u = tid; u < tot_sc; u += 128) {
                const int mi = u / k_blocks;
                const int kb = u - mi * k_blocks;
                smSFA[mi][kb] = __ldg(act_scale + static_cast<size_t>(p0 + m_off + mi) * k_blocks + kb);
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int gn = n_tile + r * 8 + hw;
            if (gn >= N) break;
            const uint4* w2_row = reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(gn) * (K >> 1));
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kb = hl; kb < k_blocks; kb += 16) {
                const uint4 wv = dev_ld_u4_pol(w2_row + kb, w_pol);
                const float ws = dev_ue8m0_to_float(dev_read_1scale_u8(s2_e, o2_e, gn, kb, k_blocks));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi < m_blk) {
                        uint4 a0, a1;
                        float as;
                        if (use_smem_a) {
                            const uint4* au = reinterpret_cast<const uint4*>(smA[mi]);
                            a0 = au[kb * 2 + 0];
                            a1 = au[kb * 2 + 1];
                            as = dev_ue8m0_to_float(smSFA[mi][kb]);
                        } else {
                            const size_t pid = static_cast<size_t>(p0 + m_off + mi);
                            const uint4* au = reinterpret_cast<const uint4*>(act_fp8 + pid * K);
                            a0 = __ldg(au + kb * 2 + 0);
                            a1 = __ldg(au + kb * 2 + 1);
                            as = dev_ue8m0_to_float(__ldg(act_scale + pid * k_blocks + kb));
                        }
                        acc[mi] = fmaf(dev_dot32_e4m3_e2m1_exact(a0, a1, wv), ws * as, acc[mi]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < m_blk) {
                    float v = acc[mi];
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (hl == 0) pair_out_f32[static_cast<size_t>(p0 + m_off + mi) * N + gn] = v;
                }
            }
        }
        if (use_smem_a) __syncthreads();
    }
}

// ============================================================================
// Pass 6C: Single-Pass Contiguous-256B-Burst Blackwell MXFP8xMXFP4 Decode MoE
//   - W1+W3 (`rt_moe_tc_decode_w1w3_kernel`): M_TILE=16, N_TILE=32, K_STEP=512
//     Reads W1 & W3 ONCE for ALL M <= 16 tokens per expert via 256B contiguous
//     L2::evict_first bursts (eliminating 2-4x m_off+=4 DRAM re-reads!).
//   - W2 (`rt_moe_tc_decode_w2_kernel<M_SUB>`): M_TILE=16 or 32, N_TILE=64,
//     smA-resident for K<=576 + 256B+32B contiguous W2 bursts (220-235 GB/s!).
//   - 0-ULP BIT-EXACT to A4/C4/swiglu_quant/w2_resident (identical ascending K
//     mma.sync.m16n8k32.e4m3.e2m1 order!).
// ============================================================================
// Pass 7A-v2: Persistent Zero-Empty-CTA Contiguous-256B-Burst `dev_ld_u4_pol` Blackwell MXFP8xMXFP4 Decode W1+W3
// - M_SUB=1 (M<=24, 4 CTAs/SM) & M_SUB=2 (M=25..96, 3 CTAs/SM): reads W1+W3 via native 255+ GB/s `dev_ld_u4_pol`!
// - Compact persistent grid over `*d_num_active` eliminates 81% empty CTAs at M=17..96 (replaces cp.async A4 for decode)!
// - 0-ULP BIT-EXACT to A4/swiglu_quant (identical ascending-K mma.sync.m16n8k32.e4m3.e2m1 order!).
template <int M_SUB = 1>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void rt_moe_tc_decode_w1w3_kernel(
    const uint8_t* __restrict__ x_fp8,         // [M, K]
    const uint8_t* __restrict__ x_scale,       // [M, K/32]
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,         // [M*6, N=I_rank]
    uint8_t* __restrict__ act_sc_out,          // [M*6, I_rank/32]
    int K, int N,
    const int32_t* __restrict__ d_num_active = nullptr,
    uint32_t* __restrict__ work_ctr = nullptr
) {
    constexpr int M_TILE = M_SUB * 16;
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const bool persistent = (d_num_active != nullptr);
    const int total_tasks = persistent ? ((*d_num_active) * n_ntiles) : 1;
    if (persistent && total_tasks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int hw = lane >> 4;     // 0..1 (16 lanes x 16B = 256B contiguous burst!)
    const int hl = lane & 15;     // 0..15
    const int g  = lane >> 2;     // 0..7
    const int t  = lane & 3;      // 0..3
    const int k_blocks = K >> 5;

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32]; // 8 KB (M16) or 16 KB (M32)
            uint4 smW1[32][16];    // 8 KB
            uint4 smW3[32][16];    // 8 KB
        } p;
        float smAct[M_TILE][32];   // 2 KB or 4 KB
    } sm;
    __shared__ uint8_t  smSFA[M_TILE][16];
    __shared__ int32_t  sm_rids[M_TILE];
    __shared__ float    sm_rw[M_TILE];
    __shared__ int32_t  sm_task;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    int static_task = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int static_step = persistent ? static_cast<int>(gridDim.x) : 1;

    while (true) {
        int task;
        if (persistent && work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_step;
        }
        const int ei = persistent ? (task / n_ntiles) : static_cast<int>(blockIdx.y);
        const int nb = persistent ? (task - ei * n_ntiles) : static_cast<int>(blockIdx.x);
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e  = w1_ptrs[e];
        const uint8_t* s1_e  = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e  = w3_ptrs[e];
        const uint8_t* s3_e  = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;
        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);

        // Pass 7A-v3: Hoist hybrid s1/s3 row pointer + mode + base ONCE per task (eliminates 9x o_e->s_e chase!)
        const uint8_t* sp1_row = nullptr;
        const uint8_t* sp3_row = nullptr;
        uint8_t mode1_row = 0u, base1_row = 0u;
        uint8_t mode3_row = 0u, base3_row = 0u;
        if (gn_g_valid) {
            if (o1_e != nullptr) {
                sp1_row   = s1_e + __ldg(o1_e + gn_g);
                mode1_row = __ldg(sp1_row);
                if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
            } else {
                sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
            }
            if (o3_e != nullptr) {
                sp3_row   = s3_e + __ldg(o3_e + gn_g);
                mode3_row = __ldg(sp3_row);
                if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
            } else {
                sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
            }
        }
        auto read_hoisted_4s = [&](const uint8_t* sp, const uint32_t* oe, uint8_t mode, uint8_t base, int kb_s) -> uint32_t {
            if (oe == nullptr) {
                const uint8_t* p = sp + kb_s;
                if (kb_s + 4 <= k_blocks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                    return __ldg(reinterpret_cast<const uint32_t*>(p));
                }
                uint32_t s0 = (kb_s + 0 < k_blocks) ? __ldg(p + 0) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? __ldg(p + 1) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? __ldg(p + 2) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? __ldg(p + 3) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            if (mode == 1u) {
                const uint32_t b = base;
                const uint32_t bits = (__ldg(sp + 2 + (kb_s >> 3)) >> (kb_s & 7)) & 0x0Fu;
                uint32_t s0 = (kb_s + 0 < k_blocks) ? (b + ((bits >> 0) & 1u)) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? (b + ((bits >> 1) & 1u)) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? (b + ((bits >> 2) & 1u)) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? (b + ((bits >> 3) & 1u)) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            if (mode == 2u) {
                const uint32_t b = base;
                const uint32_t byte = __ldg(sp + 2 + (kb_s >> 2));
                uint32_t s0 = (kb_s + 0 < k_blocks) ? (b + ((byte >> 0) & 3u)) : 127u;
                uint32_t s1 = (kb_s + 1 < k_blocks) ? (b + ((byte >> 2) & 3u)) : 127u;
                uint32_t s2 = (kb_s + 2 < k_blocks) ? (b + ((byte >> 4) & 3u)) : 127u;
                uint32_t s3 = (kb_s + 3 < k_blocks) ? (b + ((byte >> 6) & 3u)) : 127u;
                return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
            const uint8_t* p = sp + 1 + kb_s;
            uint32_t s0 = (kb_s + 0 < k_blocks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb_s + 1 < k_blocks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb_s + 2 < k_blocks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb_s + 3 < k_blocks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? pair_rw[p0 + m_off + tid] : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int r = m_valid + (u >> 5);
                    const int c = u & 31;
                    sm.p.smA[r][c] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_sc = (M_TILE - m_valid) * 16;
                for (int u = tid; u < pad_sc; u += 128) {
                    const int r = m_valid + (u >> 4);
                    const int s = u & 15;
                    smSFA[r][s] = 127u;
                }
            }
            __syncthreads();

            float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
            float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
                u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
            }

            for (int kb0 = 0; kb0 < k_blocks; kb0 += 16) {
                const int rem = min(16, k_blocks - kb0);
                const int rem_a_u4 = rem * 2;

                // 1. Load active A rows [0..m_valid-1] x rem_a_u4 uint4
                const int tot_a = m_valid * rem_a_u4;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr  = (rem == 16) ? (u >> 5) : (u / rem_a_u4);
                    const int c16 = (rem == 16) ? (u & 31) : (u - mr * rem_a_u4);
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                const int tot_sc = m_valid * rem;
                for (int u = tid; u < tot_sc; u += 128) {
                    const int mr = (rem == 16) ? (u >> 4) : (u / rem);
                    const int s  = (rem == 16) ? (u & 15) : (u - mr * rem);
                    const int rid = sm_rids[mr];
                    smSFA[mr][s] = __ldg(x_scale + static_cast<size_t>(rid) * k_blocks + kb0 + s);
                }

                // 2. Load W1 & W3 with 256B contiguous dev_ld_u4_pol bursts per half-warp!
                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    const int lr = warp_id * 8 + r2 * 2 + hw;
                    const int gn = n_tile + lr;
                    if (hl < rem) {
                        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 v3 = make_uint4(0u, 0u, 0u, 0u);
                        if (gn < N) {
                            const uint4* w1r = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(gn) * (K >> 1));
                            const uint4* w3r = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(gn) * (K >> 1));
                            v1 = dev_ld_u4_pol(w1r + kb0 + hl, w_pol);
                            v3 = dev_ld_u4_pol(w3r + kb0 + hl, w_pol);
                        }
                        const int sw = hl ^ (lr & 7);
                        sm.p.smW1[lr][sw] = v1;
                        sm.p.smW3[lr][sw] = v3;
                    }
                }
                const uint32_t my_sf1 = (gn_g_valid && t * 4 < rem)
                    ? read_hoisted_4s(sp1_row, o1_e, mode1_row, base1_row, kb0 + t * 4)
                    : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = (gn_g_valid && t * 4 < rem)
                    ? read_hoisted_4s(sp3_row, o3_e, mode3_row, base3_row, kb0 + t * 4)
                    : 0x7F7F7F7Fu;
                __syncthreads();

                // 3. Exact ascending-K mma.sync.m16n8k32.e4m3.e2m1 (warp-register scales -> -1KB SMEM -> 4 CTAs/SM!)
                const uint32_t sf1_q0 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0);
                const uint32_t sf1_q1 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1);
                const uint32_t sf1_q2 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2);
                const uint32_t sf1_q3 = __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3);
                const uint32_t sf3_q0 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0);
                const uint32_t sf3_q1 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1);
                const uint32_t sf3_q2 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2);
                const uint32_t sf3_q3 = __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3);

                if (rem == 16) {
                    #pragma unroll
                    for (int kb_in = 0; kb_in < 16; ++kb_in) {
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                        const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                        const uint32_t pk1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)) << 16);
                        const uint32_t pk3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)) << 16);
                        uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                        dev_expand_8fp4_to_mxf8f6f4_b(pk1, w1_b0, w1_b1);
                        dev_expand_8fp4_to_mxf8f6f4_b(pk3, w3_b0, w3_b1);
                        const uint32_t sf1_w = (kb_in < 4) ? sf1_q0 : ((kb_in < 8) ? sf1_q1 : ((kb_in < 12) ? sf1_q2 : sf1_q3));
                        const uint32_t sf3_w = (kb_in < 4) ? sf3_q0 : ((kb_in < 8) ? sf3_q1 : ((kb_in < 12) ? sf3_q2 : sf3_q3));
                        const uint32_t sfb1 = (sf1_w >> ((kb_in & 3) * 8)) & 0xFFu;
                        const uint32_t sfb3 = (sf3_w >> ((kb_in & 3) * 8)) & 0xFFu;
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            const int ar = ms * 16 + a_lane_r;
                            const int ac = kb_in * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                            const int r0 = ms * 16 + g;
                            const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb_in];
                            dev_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                            dev_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                        }
                    }
                } else {
                    for (int kb_in = 0; kb_in < rem; ++kb_in) {
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                        const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                        const uint32_t pk1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)) << 16);
                        const uint32_t pk3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)) << 16);
                        uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                        dev_expand_8fp4_to_mxf8f6f4_b(pk1, w1_b0, w1_b1);
                        dev_expand_8fp4_to_mxf8f6f4_b(pk3, w3_b0, w3_b1);
                        const uint32_t sf1_w = (kb_in < 4) ? sf1_q0 : ((kb_in < 8) ? sf1_q1 : ((kb_in < 12) ? sf1_q2 : sf1_q3));
                        const uint32_t sf3_w = (kb_in < 4) ? sf3_q0 : ((kb_in < 8) ? sf3_q1 : ((kb_in < 12) ? sf3_q2 : sf3_q3));
                        const uint32_t sfb1 = (sf1_w >> ((kb_in & 3) * 8)) & 0xFFu;
                        const uint32_t sfb3 = (sf3_w >> ((kb_in & 3) * 8)) & 0xFFu;
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            const int ar = ms * 16 + a_lane_r;
                            const int ac = kb_in * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                            const int r0 = ms * 16 + g;
                            const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb_in];
                            dev_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                            dev_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                        }
                    }
                }
                __syncthreads();
            }

            // Exact 1214 SwiGLU * rw -> BF16 -> Block-32 MXFP8 Quant
            auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
                float g_bf = __bfloat162float(__float2bfloat16(ga));
                float u_bf = __bfloat162float(__float2bfloat16(ua));
                g_bf = fminf(g_bf, kSwiGluLimit);
                u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
                float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
                return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
            };

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int lr0 = ms * 16 + g;
                const int lr1 = lr0 + 8;
                if (lr0 < m_valid) {
                    const float rw = sm_rw[lr0];
                    sm.smAct[lr0][local_c0] = exact1214_swiglu_rw(g0[ms], u0[ms], rw);
                    sm.smAct[lr0][local_c1] = exact1214_swiglu_rw(g1[ms], u1[ms], rw);
                }
                if (lr1 < m_valid) {
                    const float rw = sm_rw[lr1];
                    sm.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2[ms], u2[ms], rw);
                    sm.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3[ms], u3[ms], rw);
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                const float inv_s = dev_ue8m0_to_inv_float(s);
                const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) {
                    act_fp8_out[pair_idx * N + n_tile + lane] = q;
                }
                if (lane == 0) act_sc_out[pair_idx * n_blocks + nb] = s;
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        if (persistent) __syncthreads();
    }
}

// Pass 6C: Contiguous-288B-Burst smA-Resident Blackwell MXFP8xMXFP4 Decode W2 (K <= 576, M <= 96)
// Grid: ((H + 63) / 64, max_active), Block: 128 (4 warps x 2 N8-loops = 64 rows/CTA -> 480..6848 CTAs!).
// Each warp loads 256B+32B contiguous L2::evict_first bursts into warp-private smB (ZERO inner __syncthreads()!).
template <int M_SUB>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void rt_moe_tc_decode_w2_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, K <= 576]
    const uint8_t* __restrict__ act_scale,     // [M*6, K/32 <= 18]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,          // [M*6, N=5120] exact FP32
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 16;
    const int ei = static_cast<int>(blockIdx.y);
    const int n_cta_base = static_cast<int>(blockIdx.x) * 64;
    if (n_cta_base >= N) return;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int hw = lane >> 4;     // 0..1 (256B contiguous burst per half-warp!)
    const int hl = lane & 15;     // 0..15
    const int g  = lane >> 2;     // 0..7
    const int t  = lane & 3;      // 0..3

    const int k_blocks = K >> 5;
    const int u4_per_row = K >> 4;
    const uint8_t* w2_e = w2_ptrs[e];
    const uint8_t* s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][40];   // 10 KB (M16) or 20 KB (M32); XOR (r&7) fits [0..39]!
    __shared__               uint8_t  smSFA[M_TILE][20];
    __shared__ __align__(16) uint4    smB[4][8][24];     // 12 KB warp-private; XOR (r&7) fits [0..23]!
    __shared__               uint32_t smSFB[4][8][5];    // 640 B (up to 20 k_blocks)

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

        // 1. Load ENTIRE act_fp8[m_valid][K] into XOR-swizzled smA ONCE!
        const int tot_a_u4 = m_valid * u4_per_row;
        for (int u = tid; u < tot_a_u4; u += 128) {
            const int mr  = u / u4_per_row;
            const int c16 = u - mr * u4_per_row;
            const uint4* src = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
            smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
        }
        if (m_valid < M_TILE) {
            const int pad_u4 = (M_TILE - m_valid) * 40;
            for (int u = tid; u < pad_u4; u += 128) {
                const int mr = m_valid + u / 40;
                const int c  = u - (mr - m_valid) * 40;
                smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int tot_sc = M_TILE * k_blocks;
        for (int u = tid; u < tot_sc; u += 128) {
            const int mr = u / k_blocks;
            const int kb = u - mr * k_blocks;
            smSFA[mr][kb] = (mr < m_valid)
                ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * k_blocks + kb)
                : 127u;
        }
        __syncthreads();

        // 2. Process 2 N32-tiles (64 output rows/CTA) with ZERO inner __syncthreads()!
        #pragma unroll 1
        for (int nl = 0; nl < 2; ++nl) {
            const int n_col_warp = n_cta_base + nl * 32 + warp_id * 8;
            if (n_cta_base + nl * 32 >= N) break;

            // Load 8 rows x (K/2) B into warp-private smB[warp_id] via 256B+32B contiguous bursts!
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                const int r  = r2 * 2 + hw;
                const int gn = n_col_warp + r;
                const uint4* w2r = (gn < N)
                    ? reinterpret_cast<const uint4*>(w2_e + static_cast<size_t>(gn) * (K >> 1))
                    : nullptr;
                if (hl < k_blocks) {
                    smB[warp_id][r][hl ^ (r & 7)] = w2r ? dev_ld_u4_pol(w2r + hl, w_pol) : make_uint4(0u, 0u, 0u, 0u);
                }
                if (16 + hl < k_blocks) {
                    smB[warp_id][r][(16 + hl) ^ (r & 7)] = w2r ? dev_ld_u4_pol(w2r + 16 + hl, w_pol) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int gn_g = n_col_warp + g;
            if (gn_g < N) {
                smSFB[warp_id][g][t] = (t * 4 < k_blocks)
                    ? dev_read_4scales_u32(s2_e, o2_e, gn_g, t * 4, k_blocks)
                    : 0x7F7F7F7Fu;
                if (t == 0) {
                    smSFB[warp_id][g][4] = (k_blocks > 16)
                        ? dev_read_4scales_u32(s2_e, o2_e, gn_g, 16, k_blocks)
                        : 0x7F7F7F7Fu;
                }
            } else {
                smSFB[warp_id][g][t] = 0x7F7F7F7Fu;
                if (t == 0) smSFB[warp_id][g][4] = 0x7F7F7F7Fu;
            }
            __syncwarp();

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            if (k_blocks == 18) {
                #pragma unroll 2
                for (int kb = 0; kb < 18; ++kb) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[warp_id][g][kb ^ (g & 7)]);
                    const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                      | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    const uint32_t sfb = (smSFB[warp_id][g][kb >> 2] >> ((kb & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r;
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb];
                        dev_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            } else {
                for (int kb = 0; kb < k_blocks; ++kb) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[warp_id][g][kb ^ (g & 7)]);
                    const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                      | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    const uint32_t sfb = (smSFB[warp_id][g][kb >> 2] >> ((kb & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r;
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb];
                        dev_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            const int c0 = n_col_warp + t * 2;
            if (c0 + 1 < N) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr0 = ms * 16 + g;
                    const int mr1 = mr0 + 8;
                    if (mr0 < m_valid) {
                        *reinterpret_cast<float2*>(pair_out_f32 + static_cast<size_t>(p0 + m_off + mr0) * N + c0) =
                            make_float2(d0[ms], d1[ms]);
                    }
                    if (mr1 < m_valid) {
                        *reinterpret_cast<float2*>(pair_out_f32 + static_cast<size_t>(p0 + m_off + mr1) * N + c0) =
                            make_float2(d2[ms], d3[ms]);
                    }
                }
            }
            __syncwarp();
        }
        if (m_off + M_TILE < m_cnt) __syncthreads();
    }
}

// Pass 7A-v2: Persistent Zero-Empty-CTA Native `dev_ld_u4_pol` (261 GB/s on GB10!) + Single-Buffer smB +
//             128-Thread Parallel Hybrid Scale Decode + 128B Full-Line Store Blackwell Decode W2 (K == 576, M <= 96)
// Key GB10 silicon discoveries applied:
//   1. Native `dev_ld_u4_pol` (`ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32`) beats `cp.async.cg` by +24%
//      on GB10 (261.3 vs 210.7 GB/s measured on DGX Spark)!
//   2. Single-buffered stride-19 `smB[32][19]` (9.7 KB vs 19.5 KB) boosts occupancy to 4 CTAs/SM (<1>) & 3 CTAs/SM (<2>)!
//   3. All 128 threads decode ALL 128 rows' hybrid s2 scales ONCE in parallel into `smSFB[128][5]` (zero Warp-0 stall)!
//   4. Coalesced 128B full-cache-line float4 epilogue stores via 2 KB `smOut` (zero RFO write amplification)!
// 100% 0-ULP BIT-EXACT to rt_moe_tc_decode_w2_kernel & C4!
template <int M_SUB>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void rt_moe_tc_decode_w2_fast576_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, 576]
    const uint8_t* __restrict__ act_scale,     // [M*6, 18]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,          // [M*6, N=5120] exact FP32
    int N,
    uint32_t* __restrict__ work_ctr = nullptr
) {
    constexpr int M_TILE  = M_SUB * 16;
    constexpr int N_CTA   = 128; // 4 x N32 tiles per CTA -> 4x less smA load & 128-thread parallel scale decode!
    constexpr int K       = 576;
    constexpr int K_BLKS  = 18;
    constexpr int U4_ROW  = 36;  // 576 / 16

    const int n_act = *d_num_active;
    if (n_act <= 0) return;
    const int n_ntiles    = (N + N_CTA - 1) / N_CTA;
    const int total_tasks = n_act * n_ntiles;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3; // 0..15
    const int ep_sub   = tid & 7;  // 0..7 (8 x float4 = 128B full cache line!)

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][40];   // 10 KB (M16) or 20 KB (M32)
    __shared__               uint8_t  smSFA[M_TILE][20]; // 320 B or 640 B
    __shared__ __align__(16) union {
        uint4 smB[32][19];                               // 9.7 KB single-buffered, ZERO bank conflicts!
        float smOut[16][32];                             // 2 KB epilogue staging (aliased -> <2> fits 3 CTAs/SM!)
    } smb;
    __shared__               uint32_t smSFB[128][5];     // 2.5 KB: all 128 rows decoded ONCE in parallel!
    __shared__               int32_t  sm_task;

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }
        const int ei = task / n_ntiles;
        const int nt = task - ei * n_ntiles;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) continue;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w2_e  = w2_ptrs[e];
        const uint8_t* s2_e  = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        // Decode ALL 128 rows' hybrid s2 scales ONCE in parallel across all 128 threads!
        {
            const int gn = n_cta_base + tid;
            uint32_t w0 = 0x7F7F7F7Fu, w1 = 0x7F7F7F7Fu, w2 = 0x7F7F7F7Fu, w3 = 0x7F7F7F7Fu, w4 = 0x7F7F7F7Fu;
            if (gn < N) {
                if (o2_e == nullptr) {
                    const uint8_t* p = s2_e + static_cast<size_t>(gn) * 18;
                    w0 = static_cast<uint32_t>(__ldg(p + 0))  | (static_cast<uint32_t>(__ldg(p + 1))  << 8)
                       | (static_cast<uint32_t>(__ldg(p + 2))  << 16) | (static_cast<uint32_t>(__ldg(p + 3))  << 24);
                    w1 = static_cast<uint32_t>(__ldg(p + 4))  | (static_cast<uint32_t>(__ldg(p + 5))  << 8)
                       | (static_cast<uint32_t>(__ldg(p + 6))  << 16) | (static_cast<uint32_t>(__ldg(p + 7))  << 24);
                    w2 = static_cast<uint32_t>(__ldg(p + 8))  | (static_cast<uint32_t>(__ldg(p + 9))  << 8)
                       | (static_cast<uint32_t>(__ldg(p + 10)) << 16) | (static_cast<uint32_t>(__ldg(p + 11)) << 24);
                    w3 = static_cast<uint32_t>(__ldg(p + 12)) | (static_cast<uint32_t>(__ldg(p + 13)) << 8)
                       | (static_cast<uint32_t>(__ldg(p + 14)) << 16) | (static_cast<uint32_t>(__ldg(p + 15)) << 24);
                    w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8)
                       | 0x7F7F0000u;
                } else {
                    const uint8_t* sp = s2_e + __ldg(o2_e + gn);
                    const uint8_t mode = __ldg(sp);
                    if (mode == 1u) {
                        const uint32_t base = __ldg(sp + 1);
                        const uint32_t b0 = __ldg(sp + 2);
                        const uint32_t b1 = __ldg(sp + 3);
                        const uint32_t b2 = __ldg(sp + 4);
                        auto p4_1 = [&](uint32_t bits) -> uint32_t {
                            return (base + ((bits >> 0) & 1u))
                                 | ((base + ((bits >> 1) & 1u)) << 8)
                                 | ((base + ((bits >> 2) & 1u)) << 16)
                                 | ((base + ((bits >> 3) & 1u)) << 24);
                        };
                        w0 = p4_1(b0);
                        w1 = p4_1(b0 >> 4);
                        w2 = p4_1(b1);
                        w3 = p4_1(b1 >> 4);
                        w4 = (base + (b2 & 1u)) | ((base + ((b2 >> 1) & 1u)) << 8) | 0x7F7F0000u;
                    } else if (mode == 2u) {
                        const uint32_t base = __ldg(sp + 1);
                        auto p4_2 = [&](uint32_t byte) -> uint32_t {
                            return (base + ((byte >> 0) & 3u))
                                 | ((base + ((byte >> 2) & 3u)) << 8)
                                 | ((base + ((byte >> 4) & 3u)) << 16)
                                 | ((base + ((byte >> 6) & 3u)) << 24);
                        };
                        w0 = p4_2(__ldg(sp + 2));
                        w1 = p4_2(__ldg(sp + 3));
                        w2 = p4_2(__ldg(sp + 4));
                        w3 = p4_2(__ldg(sp + 5));
                        const uint32_t b4 = __ldg(sp + 6);
                        w4 = (base + (b4 & 3u)) | ((base + ((b4 >> 2) & 3u)) << 8) | 0x7F7F0000u;
                    } else {
                        const uint8_t* p = sp + 1;
                        w0 = static_cast<uint32_t>(__ldg(p + 0))  | (static_cast<uint32_t>(__ldg(p + 1))  << 8)
                           | (static_cast<uint32_t>(__ldg(p + 2))  << 16) | (static_cast<uint32_t>(__ldg(p + 3))  << 24);
                        w1 = static_cast<uint32_t>(__ldg(p + 4))  | (static_cast<uint32_t>(__ldg(p + 5))  << 8)
                           | (static_cast<uint32_t>(__ldg(p + 6))  << 16) | (static_cast<uint32_t>(__ldg(p + 7))  << 24);
                        w2 = static_cast<uint32_t>(__ldg(p + 8))  | (static_cast<uint32_t>(__ldg(p + 9))  << 8)
                           | (static_cast<uint32_t>(__ldg(p + 10)) << 16) | (static_cast<uint32_t>(__ldg(p + 11)) << 24);
                        w3 = static_cast<uint32_t>(__ldg(p + 12)) | (static_cast<uint32_t>(__ldg(p + 13)) << 8)
                           | (static_cast<uint32_t>(__ldg(p + 14)) << 16) | (static_cast<uint32_t>(__ldg(p + 15)) << 24);
                        w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8)
                           | 0x7F7F0000u;
                    }
                }
            }
            smSFB[tid][0] = w0;
            smSFB[tid][1] = w1;
            smSFB[tid][2] = w2;
            smSFB[tid][3] = w3;
            smSFB[tid][4] = w4;
        }

        const int num_nl = min(4, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? evict_first : evict_last;

            // Load ENTIRE act_fp8[m_valid][576] into XOR-swizzled smA ONCE for all 128 output cols!
            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr  = u / U4_ROW;
                const int c16 = u - mr * U4_ROW;
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 40;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / 40;
                    const int c  = u - (mr - m_valid) * 40;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int tot_sc = M_TILE * K_BLKS;
            for (int u = tid; u < tot_sc; u += 128) {
                const int mr = u / K_BLKS;
                const int kb = u - mr * K_BLKS;
                smSFA[mr][kb] = (mr < m_valid)
                    ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + kb)
                    : 127u;
            }

            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * 288);
                const bool full32 = (n_tile + 32 <= N);

                // Native 261 GB/s dev_ld_u4_pol burst: 576 contiguous uint4s = 72 exact 128B full cache lines!
                uint4 wreg[5];
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r = (u * 3641) >> 16;
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? dev_ld_u4_pol(w2_tile_u4 + u, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (nl > 0) __syncthreads();
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * 18;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
                __syncthreads();

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0];
                const uint32_t sf1 = smSFB[sf_row][1];
                const uint32_t sf2 = smSFB[sf_row][2];
                const uint32_t sf3 = smSFB[sf_row][3];
                const uint32_t sf4 = smSFB[sf_row][4];

                #pragma unroll 2
                for (int kb = 0; kb < 18; ++kb) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                      | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    const uint32_t sf_w = (kb < 4) ? sf0 : ((kb < 8) ? sf1 : ((kb < 12) ? sf2 : ((kb < 16) ? sf3 : sf4)));
                    const uint32_t sfb  = (sf_w >> ((kb & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int ar = ms * 16 + a_lane_r;
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        const int r0 = ms * 16 + g;
                        const uint32_t sfa = smSFA[(t & 1) ? (r0 + 8) : r0][kb];
                        dev_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }

                // Coalesced 128B Full-Cache-Line float4 Epilogue via aliased 2 KB smb.smOut!
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                    smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    __syncthreads();
                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        *reinterpret_cast<float4*>(
                            pair_out_f32 + static_cast<size_t>(p0 + m_off + ms * 16 + ep_r) * N + n_tile + ep_sub * 4) = ov;
                    }
                }
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}


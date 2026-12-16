// src/runtime/15_moe_exact_shared.cuh — Exact-1214 MoE shared expert and combine kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/15_moe_exact_shared.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Fused Exact-1214 Native Blackwell sm_121a MXFP8xMXFP4 W1 + W3 + Clamped SwiGLU +
// Pre-Quant (rw * a) -> BF16 -> Block-32 MXFP8 Quant!
// Double-buffered XOR-swizzled smA + software-pipelined W1/W3 + L2 persistence!
// N_WARPS = 4 (128 thr, N_TILE=32) for small M; N_WARPS = 8 (256 thr, N_TILE=64) for large M!
template <int M_SUB, int N_WARPS>
__global__ void rt_moe_exact1214_w1w3_swiglu_quant_kernel(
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
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILE = N_WARPS * 8;        // 32 or 64
    constexpr int THREADS = N_WARPS * 32;      // 128 or 256
    constexpr int K_BLK_STEP = 4;

    const int ei = static_cast<int>(blockIdx.y);
    const int n_tile = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int n_col_warp = n_tile + warp_id * 8;
    const int g_n = n_col_warp + g;
    const bool n_valid = (g_n < N);
    const int k_blocks = K >> 5;
    const int k128 = k_blocks >> 2;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const int safe_n = n_valid ? g_n : 0;
    const uint4* w1_row_u4 = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(safe_n) * (K >> 1));
    const uint4* w3_row_u4 = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(safe_n) * (K >> 1));

    __shared__ __align__(16) union {
        uint8_t smA[2][M_TILE][128];
        float   smAct[M_TILE][64];
    } smem;
    __shared__ __align__(16) uint8_t smSFA[2][M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    auto swiz_smA = [](int row, int byte_col) -> int {
        int sec = (byte_col >> 4) ^ (row & 7);
        return (sec << 4) | (byte_col & 15);
    };

    auto load_a_stage = [&](int stage, int kb0) {
        const int total_u4 = M_TILE * 8;
        for (int u = static_cast<int>(threadIdx.x); u < total_u4; u += THREADS) {
            const int mr = u >> 3;
            const int c16 = u & 7;
            const int rid = sm_rids[mr];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rid >= 0) {
                v = dev_ld_u4_pol(reinterpret_cast<const uint4*>(
                    x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32) + c16, evict_last);
            }
            const int sw_c16 = c16 ^ (mr & 7);
            reinterpret_cast<uint4*>(smem.smA[stage][mr])[sw_c16] = v;
        }
        for (int mr = static_cast<int>(threadIdx.x); mr < M_TILE; mr += THREADS) {
            const int rid = sm_rids[mr];
            uint32_t sv = 0x7F7F7F7Fu;
            if (rid >= 0) {
                sv = __ldg(reinterpret_cast<const uint32_t*>(
                    x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
            }
            *reinterpret_cast<uint32_t*>(smSFA[stage][mr]) = sv;
        }
    };

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const bool is_last_m = (m_off + M_TILE >= m_cnt);
        const uint64_t w_pol = is_last_m ? evict_first : evict_last;

        for (int i = static_cast<int>(threadIdx.x); i < M_TILE; i += THREADS) {
            sm_rids[i] = (i < m_valid) ? expert_rows[p0 + m_off + i] : -1;
            sm_rw[i]   = (i < m_valid) ? pair_rw[p0 + m_off + i] : 0.0f;
        }
        __syncthreads();

        float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
        float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            g0[ms] = g1[ms] = g2[ms] = g3[ms] = 0.0f;
            u0[ms] = u1[ms] = u2[ms] = u3[ms] = 0.0f;
        }

        // Prologue: stage 0 (kc = 0)
        load_a_stage(0, 0);
        uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 w3_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s1_cur = 0x7F7F7F7Fu, s3_cur = 0x7F7F7F7Fu;
        if (n_valid) {
            w1_cur = dev_ld_u4_pol(w1_row_u4 + t, w_pol);
            w3_cur = dev_ld_u4_pol(w3_row_u4 + t, w_pol);
            if (t == 0) {
                s1_cur = dev_read_4scales_u32(s1_e, o1_e, safe_n, 0, k_blocks);
                s3_cur = dev_read_4scales_u32(s3_e, o3_e, safe_n, 0, k_blocks);
            }
        }
        __syncthreads();

        for (int kc = 0; kc < k128; ++kc) {
            const int cur = kc & 1;
            const int nxt = cur ^ 1;

            uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 w3_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s1_nxt = 0x7F7F7F7Fu, s3_nxt = 0x7F7F7F7Fu;
            if (kc + 1 < k128) {
                const int kb_next = (kc + 1) * K_BLK_STEP;
                load_a_stage(nxt, kb_next);
                if (n_valid) {
                    w1_nxt = dev_ld_u4_pol(w1_row_u4 + kb_next + t, w_pol);
                    w3_nxt = dev_ld_u4_pol(w3_row_u4 + kb_next + t, w_pol);
                    if (t == 0) {
                        s1_nxt = dev_read_4scales_u32(s1_e, o1_e, safe_n, kb_next, k_blocks);
                        s3_nxt = dev_read_4scales_u32(s3_e, o3_e, safe_n, kb_next, k_blocks);
                    }
                }
            }

            #pragma unroll
            for (int ks = 0; ks < K_BLK_STEP; ++ks) {
                uint32_t p1_w = dev_extract_blk_for_lane(w1_cur, g, t, ks);
                uint32_t p3_w = dev_extract_blk_for_lane(w3_cur, g, t, ks);
                uint32_t w1_b0, w1_b1, w3_b0, w3_b1;
                dev_expand_8fp4_to_mxf8f6f4_b(p1_w, w1_b0, w1_b1);
                dev_expand_8fp4_to_mxf8f6f4_b(p3_w, w3_b0, w3_b1);
                const uint32_t sfb1 = (s1_cur >> (ks * 8)) & 0xFFu;
                const uint32_t sfb3 = (s3_cur >> (ks * 8)) & 0xFFu;
                const int a_col = ks * 32;

                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + t * 4)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + t * 4)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r0][swiz_smA(r0, a_col + 16 + t * 4)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.smA[cur][r1][swiz_smA(r1, a_col + 16 + t * 4)]);
                    uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
                    dev_mma_m16n8k32_e4m3_e2m1(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, w1_b0, w1_b1, sfa, sfb1);
                    dev_mma_m16n8k32_e4m3_e2m1(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, w3_b0, w3_b1, sfa, sfb3);
                }
            }
            w1_cur = w1_nxt; w3_cur = w3_nxt;
            s1_cur = s1_nxt; s3_cur = s3_nxt;
            __syncthreads();
        }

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
            const int mr0 = ms * 16 + g;
            const int mr1 = mr0 + 8;
            if (mr0 < m_valid) {
                const float rw = sm_rw[mr0];
                smem.smAct[mr0][local_c0] = exact1214_swiglu_rw(g0[ms], u0[ms], rw);
                smem.smAct[mr0][local_c1] = exact1214_swiglu_rw(g1[ms], u1[ms], rw);
            }
            if (mr1 < m_valid) {
                const float rw = sm_rw[mr1];
                smem.smAct[mr1][local_c0] = exact1214_swiglu_rw(g2[ms], u2[ms], rw);
                smem.smAct[mr1][local_c1] = exact1214_swiglu_rw(g3[ms], u3[ms], rw);
            }
        }
        __syncthreads();

        const int n_blocks = N >> 5;
        const int sub_blk = warp_id >> 2;  // 0 (N_WARPS=4) or 0..1 (N_WARPS=8)
        const int w_in_sub = warp_id & 3;
        const int nb = (n_tile >> 5) + sub_blk;
        if (nb < n_blocks) {
            const int col_base = nb * 32;
            for (int mr = w_in_sub; mr < m_valid; mr += 4) {
                const float v = smem.smAct[mr][sub_blk * 32 + lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                const float inv_s = dev_ue8m0_to_inv_float(s);
                const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                act_fp8_out[pair_idx * N + col_base + lane] = q;
                if (lane == 0) {
                    act_sc_out[pair_idx * n_blocks + nb] = s;
                }
            }
        }
        __syncthreads();
    }
}

// Fast smA-Resident Exact-1214 Native Blackwell sm_121a MXFP8xMXFP4 W2 Kernel (K <= 576)!
// Loads ENTIRE act_fp8[M_TILE][K] ONCE into padded smA[M_TILE][592] (zero 8x reread,
// zero bank conflicts, zero inner __syncthreads(), software-pipelined W2 loads!).
template <int M_SUB, int N_LOOPS>
__global__ void rt_moe_exact1214_w2_resident_kernel(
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
    constexpr int SM_STRIDE = 592; // 576 + 16B pad (16B aligned, 0 bank conflicts!)

    const int ei = static_cast<int>(blockIdx.y);
    const int n_cta_base = static_cast<int>(blockIdx.x) * (N_LOOPS * 32);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int k_blocks = K >> 5;
    const int u4_per_row = K >> 4;
    const uint8_t* w2_e = w2_ptrs[e];
    const uint8_t* s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    __shared__ __align__(16) uint8_t smA[M_TILE][SM_STRIDE];
    __shared__ uint8_t smSFA[M_TILE][20];

    const uint64_t evict_first = dev_evict_first_pol();
    const uint64_t evict_last  = dev_evict_last_pol();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const bool is_last_m = (m_off + M_TILE >= m_cnt);
        const uint64_t w_pol = is_last_m ? evict_first : evict_last;

        // Load ENTIRE K-row into smA ONCE for ALL N_LOOPS!
        const int total_u4 = M_TILE * u4_per_row;
        for (int u = static_cast<int>(threadIdx.x); u < total_u4; u += 128) {
            const int mr = u / u4_per_row;
            const int c16 = u - mr * u4_per_row;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mr < m_valid) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K) + c16);
            }
            reinterpret_cast<uint4*>(smA[mr])[c16] = v;
        }
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * k_blocks; u += 128) {
            const int mr = u / k_blocks;
            const int kb = u - mr * k_blocks;
            smSFA[mr][kb] = (mr < m_valid)
                ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * k_blocks + kb)
                : 127u;
        }
        __syncthreads();

        #pragma unroll 1
        for (int nl = 0; nl < N_LOOPS; ++nl) {
            const int n_col_warp = n_cta_base + nl * 32 + warp_id * 8;
            if (n_cta_base + nl * 32 >= N) break;
            const int g_n = n_col_warp + g;
            const bool n_valid = (g_n < N);
            const int safe_n = n_valid ? g_n : 0;
            const uint4* w2_row_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(safe_n) * (K >> 1));

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            // Software-pipelined W2 streaming (ZERO __syncthreads() across all N_LOOPS!)
            uint4 wb_cur = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s4_cur = 0x7F7F7F7Fu;
            const int rem0 = min(4, k_blocks);
            if (n_valid) {
                if (t < rem0) wb_cur = dev_ld_u4_pol(w2_row_u4 + t, w_pol);
                if (t == 0) s4_cur = dev_read_4scales_u32(s2_e, o2_e, safe_n, 0, k_blocks);
            }

            for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
                const int rem = min(4, k_blocks - kb0);
                uint4 wb_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s4_nxt = 0x7F7F7F7Fu;
                const int kb_next = kb0 + 4;
                if (kb_next < k_blocks && n_valid) {
                    const int rem_n = min(4, k_blocks - kb_next);
                    if (t < rem_n) wb_nxt = dev_ld_u4_pol(w2_row_u4 + kb_next + t, w_pol);
                    if (t == 0) s4_nxt = dev_read_4scales_u32(s2_e, o2_e, safe_n, kb_next, k_blocks);
                }

                for (int ks = 0; ks < rem; ++ks) {
                    uint32_t p = dev_extract_blk_for_lane(wb_cur, g, t, ks);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(p, b0, b1);
                    const uint32_t sfb = (s4_cur >> (ks * 8)) & 0xFFu;
                    const int kb = kb0 + ks;
                    const int a_col = kb * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][kb];
                        dev_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                wb_cur = wb_nxt;
                s4_cur = s4_nxt;
            }

            const int c0 = n_col_warp + t * 2;
            if (c0 + 1 < N) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr0 = ms * 16 + g;
                    const int mr1 = mr0 + 8;
                    if (mr0 < m_valid) {
                        float* dst = pair_out_f32 + static_cast<size_t>(p0 + m_off + mr0) * N + c0;
                        dst[0] = d0[ms]; dst[1] = d1[ms];
                    }
                    if (mr1 < m_valid) {
                        float* dst = pair_out_f32 + static_cast<size_t>(p0 + m_off + mr1) * N + c0;
                        dst[0] = d2[ms]; dst[1] = d3[ms];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Generic chunked-K W2 kernel for K > 576 (e.g. TP1 I_rank = 2304 in parity tests)
template <int M_SUB, int N_LOOPS>
__global__ void rt_moe_exact1214_w2_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ pair_out_f32,
    int K, int N
) {
    constexpr int M_TILE = M_SUB * 16;

    const int ei = static_cast<int>(blockIdx.y);
    const int n_cta_base = static_cast<int>(blockIdx.x) * (N_LOOPS * 32);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int e = active_exp[ei];
    const int k_blocks = K >> 5;
    const uint8_t* w2_e = w2_ptrs[e];
    const uint8_t* s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

    __shared__ uint8_t smA[M_TILE][128];
    __shared__ uint8_t smSFA[M_TILE][4];

    const uint64_t evict_pol = dev_evict_first_pol();

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid = min(M_TILE, m_cnt - m_off);

        #pragma unroll 1
        for (int nl = 0; nl < N_LOOPS; ++nl) {
            if (n_cta_base + nl * 32 >= N) break;
            const int n_col_warp = n_cta_base + nl * 32 + warp_id * 8;
            const int g_n = n_col_warp + g;
            const bool n_valid = (g_n < N);
            const int safe_n = n_valid ? g_n : 0;
            const uint4* w2_row_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(safe_n) * (K >> 1));

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
                const int rem = min(4, k_blocks - kb0);
                const int u4_per_row = rem * 2;
                const int total_u4 = M_TILE * u4_per_row;
                for (int u = static_cast<int>(threadIdx.x); u < total_u4; u += 128) {
                    const int mr = u / u4_per_row;
                    const int c16 = u - mr * u4_per_row;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (mr < m_valid) {
                        v = __ldg(reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32) + c16);
                    }
                    reinterpret_cast<uint4*>(smA[mr])[c16] = v;
                }
                for (int mr = static_cast<int>(threadIdx.x); mr < M_TILE; mr += 128) {
                    for (int ks = 0; ks < 4; ++ks) {
                        smSFA[mr][ks] = (mr < m_valid && ks < rem)
                            ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * k_blocks + kb0 + ks)
                            : 127u;
                    }
                }
                __syncthreads();

                uint4 wb = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s4 = 0x7F7F7F7Fu;
                if (n_valid) {
                    if (t < rem) wb = dev_ld_u4_pol(w2_row_u4 + kb0 + t, evict_pol);
                    if (t == 0) s4 = dev_read_4scales_u32(s2_e, o2_e, safe_n, kb0, k_blocks);
                }

                for (int ks = 0; ks < rem; ++ks) {
                    uint32_t p = dev_extract_blk_for_lane(wb, g, t, ks);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(p, b0, b1);
                    const uint32_t sfb = (s4 >> (ks * 8)) & 0xFFu;
                    const int a_col = ks * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r0 = ms * 16 + g;
                        const int r1 = r0 + 8;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + t * 4]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + t * 4]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r0][a_col + 16 + t * 4]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r1][a_col + 16 + t * 4]);
                        uint32_t sfa = smSFA[(t & 1) ? r1 : r0][ks];
                        dev_mma_m16n8k32_e4m3_e2m1(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                __syncthreads();
            }

            const int c0 = n_col_warp + t * 2;
            if (c0 + 1 < N) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int mr0 = ms * 16 + g;
                    const int mr1 = mr0 + 8;
                    if (mr0 < m_valid) {
                        const size_t base = static_cast<size_t>(p0 + m_off + mr0) * N + c0;
                        pair_out_f32[base]     = d0[ms];
                        pair_out_f32[base + 1] = d1[ms];
                    }
                    if (mr1 < m_valid) {
                        const size_t base = static_cast<size_t>(p0 + m_off + mr1) * N + c0;
                        pair_out_f32[base]     = d2[ms];
                        pair_out_f32[base + 1] = d3[ms];
                    }
                }
            }
        }
    }
}

// Fused Blackwell MXFP8 Shared Expert W1 + W3 + Clamped SwiGLU + Block-32 MXFP8 Quant!
// 3-Stage cp.async M_TILE=128 x N_TILE=64 x K_STEP=64 (256T: 2 CTAs/SM, 49.9 KB SMEM, 2x less A reads!)
// Each warp owns 32 M-rows (2xM16) x 32 N-cols (1 exact block-32!) + coalesced 16B SMEM epilogue!
__global__ __launch_bounds__(256, 2) void rt_shared_w1w3_swiglu_quant_kernel(
    const uint8_t* __restrict__ A_fp8,      // [M, K]
    const uint8_t* __restrict__ A_scale,    // [M, K/32]
    const uint8_t* __restrict__ W1_fp8,     // [N, K]
    const uint8_t* __restrict__ W1_scale,   // [N/32, K/32]
    const uint8_t* __restrict__ W3_fp8,     // [N, K]
    const uint8_t* __restrict__ W3_scale,   // [N/32, K/32]
    uint8_t* __restrict__ out_fp8,          // [M, N]
    uint8_t* __restrict__ out_scale,        // [M, N/32]
    int M, int N, int K
) {
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 64;
    constexpr int N_BLKS = 2;
    constexpr int STAGES = 3;

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = (warp_id >> 1) * 32; // 0, 32, 64, 96
    const int nw = warp_id & 1;         // 0, 1
    const int wn = nw * 32;             // 0, 32 (1 exact block-32 per warp!)

    const int k_blocks = K >> 5;
    const int n_blocks = N >> 5;
    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4];  // 24,576 B
            uint4 smB1[STAGES][N_TILE][4]; // 12,288 B
            uint4 smB3[STAGES][N_TILE][4]; // 12,288 B
        } p;
        uint8_t smOut[M_TILE][N_TILE];     //  8,192 B
    } sm;
    __shared__ uint16_t smSFA[STAGES][M_TILE];
    __shared__ uint16_t smSFB1[STAGES][N_BLKS];
    __shared__ uint16_t smSFB3[STAGES][N_BLKS];

    float g0[2][4] = {}, g1[2][4] = {}, g2[2][4] = {}, g3[2][4] = {};
    float u0[2][4] = {}, u1[2][4] = {}, u2[2][4] = {}, u3[2][4] = {};

    auto issue_pair = [&](int kb0, int buf) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 4; u += 256) {
            const int r = u >> 2;
            const int c16 = u & 3;
            const int sw = c16 ^ (r & 3);
            const int gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b_pol(&sm.p.smA[buf][r][sw], A_fp8 + static_cast<size_t>(gm) * K + kb0 * 32 + c16 * 16, el);
            } else {
                sm.p.smA[buf][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int sw = c16 ^ (r & 3);
            const int gn = n_cta + r;
            if (gn < N) {
                dev_cp_async_16b_pol(&sm.p.smB1[buf][r][sw], W1_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + c16 * 16, el);
                dev_cp_async_16b_pol(&sm.p.smB3[buf][r][sw], W3_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + c16 * 16, el);
            } else {
                sm.p.smB1[buf][r][sw] = make_uint4(0u, 0u, 0u, 0u);
                sm.p.smB3[buf][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
        if (tid < M_TILE) {
            const int gmr = m_cta + tid;
            if (gmr < M) {
                const uint8_t* p = A_scale + static_cast<size_t>(gmr) * k_blocks + kb0;
                smSFA[buf][tid] = static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
            } else {
                smSFA[buf][tid] = 0x7F7Fu;
            }
        }
        if (tid < N_BLKS) {
            const int nb = (n_cta >> 5) + tid;
            if (nb < n_blocks) {
                const uint8_t* p1 = W1_scale + static_cast<size_t>(nb) * k_blocks + kb0;
                const uint8_t* p3 = W3_scale + static_cast<size_t>(nb) * k_blocks + kb0;
                smSFB1[buf][tid] = static_cast<uint16_t>(__ldg(p1)) | (static_cast<uint16_t>(__ldg(p1 + 1)) << 8);
                smSFB3[buf][tid] = static_cast<uint16_t>(__ldg(p3)) | (static_cast<uint16_t>(__ldg(p3 + 1)) << 8);
            } else {
                smSFB1[buf][tid] = 0x7F7Fu;
                smSFB3[buf][tid] = 0x7F7Fu;
            }
        }
    };

    const int n_pairs = k_blocks >> 1;
    if (0 < n_pairs) issue_pair(0, 0);
    if (1 < n_pairs) issue_pair(2, 1);

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    for (int step = 0; step < n_pairs; ++step) {
        const int cur = step % STAGES;
        const int pref = step + 2;
        if (pref < n_pairs) issue_pair(pref * 2, pref % STAGES);
        if (step + 2 < n_pairs)      dev_cp_async_wait_n<2>();
        else if (step + 1 < n_pairs) dev_cp_async_wait_n<1>();
        else                         dev_cp_async_wait0();
        __syncthreads();

        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb1_pk = smSFB1[cur][nw];
        const uint32_t sfb3_pk = smSFB3[cur][nw];

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa_v[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = ks * 2 + a_lane_c;
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[cur][ar][ac ^ (ar & 3)]);
                sfa_v[mi] = (sfa_pk[mi] >> (ks * 8)) & 0xFFu;
            }
            const uint32_t sfb1 = (sfb1_pk >> (ks * 8)) & 0xFFu;
            const uint32_t sfb3 = (sfb3_pk >> (ks * 8)) & 0xFFu;

            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int br = wn + ni2 * 16 + b_lane_r;
                const int bc = ks * 2 + b_lane_c;
                uint32_t b1_0, b1_1, b1_2, b1_3;
                uint32_t b3_0, b3_1, b3_2, b3_3;
                dev_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &sm.p.smB1[cur][br][bc ^ (br & 3)]);
                dev_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &sm.p.smB3[cur][br][bc ^ (br & 3)]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    dev_mma_m16n8k32_e4m3_e4m3(g0[mi][ni2*2+0], g1[mi][ni2*2+0], g2[mi][ni2*2+0], g3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_v[mi], sfb1);
                    dev_mma_m16n8k32_e4m3_e4m3(g0[mi][ni2*2+1], g1[mi][ni2*2+1], g2[mi][ni2*2+1], g3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b1_2, b1_3, sfa_v[mi], sfb1);
                    dev_mma_m16n8k32_e4m3_e4m3(u0[mi][ni2*2+0], u1[mi][ni2*2+0], u2[mi][ni2*2+0], u3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_v[mi], sfb3);
                    dev_mma_m16n8k32_e4m3_e4m3(u0[mi][ni2*2+1], u1[mi][ni2*2+1], u2[mi][ni2*2+1], u3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b3_2, b3_3, sfa_v[mi], sfb3);
                }
            }
        }
        __syncthreads();
    }

    auto swiglu_bf16 = [](float ga, float ua) -> float {
        float g_bf = __bfloat162float(__float2bfloat16_rn(ga));
        float u_bf = __bfloat162float(__float2bfloat16_rn(ua));
        float g_c = fminf(g_bf, kSwiGluLimit);
        float u_c = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float silu_g = g_c / (1.0f + expf(-g_c));
        return __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu_g, u_c)));
    };

    auto emit_row = [&](int lr, int mi, bool hi) {
        const int gm = m_cta + lr;
        float h[8];
        float amax = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            h[ni * 2 + 0] = swiglu_bf16(hi ? g2[mi][ni] : g0[mi][ni], hi ? u2[mi][ni] : u0[mi][ni]);
            h[ni * 2 + 1] = swiglu_bf16(hi ? g3[mi][ni] : g1[mi][ni], hi ? u3[mi][ni] : u1[mi][ni]);
            amax = fmaxf(amax, fmaxf(fabsf(h[ni * 2 + 0]), fabsf(h[ni * 2 + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s_u8);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 0] * inv_s))))
                              | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 1] * inv_s)))) << 8);
            *reinterpret_cast<uint16_t*>(&sm.smOut[lr][wn + ni * 8 + t * 2]) = pk;
        }
        if (t == 0 && gm < M) {
            out_scale[static_cast<size_t>(gm) * n_blocks + ((n_cta + wn) >> 5)] = s_u8;
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        emit_row(wm + mi * 16 + g,     mi, false);
        emit_row(wm + mi * 16 + g + 8, mi, true);
    }
    __syncthreads();
    const uint4* smO4 = reinterpret_cast<const uint4*>(&sm.smOut[0][0]);
    #pragma unroll
    for (int u = tid; u < M_TILE * 4; u += 256) {
        const int r = u >> 2, c16 = u & 3, gm = m_cta + r;
        if (gm < M) {
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(gm) * N + n_cta) + c16, smO4[u], ef);
        }
    }
}

// Pass 6C: Fused Small-M (M <= 96) Contiguous-256B-Burst Shared Expert W1 + W3 + SwiGLU + Block-32 FP8 Quant!
// Eliminates 3 kernel launches & d_shared_gate_/d_shared_up_/d_shared_act_ DRAM round-trips, AND uses
// zero-alias output buffers (d_shared_act_fp8_/sc_) so WIDE_SH=1 overlaps 100% safely on s_aux_!
template <int M_SUB>
__global__ __launch_bounds__(128, (M_SUB <= 2 ? 3 : 1)) void rt_shared_w1w3_swiglu_quant_decode_kernel(
    const uint8_t* __restrict__ A_fp8,      // [M, K]
    const uint8_t* __restrict__ A_scale,    // [M, K/32]
    const uint8_t* __restrict__ W1_fp8,     // [N, K]
    const uint8_t* __restrict__ W1_scale,   // [N/32, K/32]
    const uint8_t* __restrict__ W3_fp8,     // [N, K]
    const uint8_t* __restrict__ W3_scale,   // [N/32, K/32]
    uint8_t* __restrict__ out_fp8,          // [M, N]
    uint8_t* __restrict__ out_scale,        // [M, N/32]
    int M, int N, int K
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILE = 32; // 4 warps x 8 cols = 1 exact block-32!
    constexpr int K_BLKS_STEP = 4; // 128B full cache line per row, 2-stage cp.async!
    constexpr int K_U4 = K_BLKS_STEP * 2; // 8

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int nb      = static_cast<int>(blockIdx.x);
    const int n_cta   = nb * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane    = tid & 31;
    const int my_row  = tid >> 3; // 0..15 (16 rows in parallel x 8 lanes = 128B/row!)
    const int hl      = tid & 7;  // 0..7
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int k_blocks = K >> 5;
    const int n_blocks = N >> 5;
    const uint64_t w_pol = (M > M_TILE) ? dev_evict_last_pol() : dev_evict_first_pol();
    const uint64_t el    = dev_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][K_U4];
            uint4 smB1[2][32][K_U4];
            uint4 smB3[2][32][K_U4];
        } p;
        float smAct[M_TILE][32];
    } sm;
    __shared__ uint8_t smSFA[2][M_TILE][K_BLKS_STEP];
    __shared__ uint8_t smSFB1[2][K_BLKS_STEP];
    __shared__ uint8_t smSFB3[2][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += 128) {
            const int r = m_valid + (u >> 3);
            const int c = u & 7;
            sm.p.smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            sm.p.smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int pad_sc = (M_TILE - m_valid) * K_BLKS_STEP;
        for (int u = tid; u < pad_sc; u += 128) {
            const int r = m_valid + (u >> 2);
            const int s = u & 3;
            smSFA[0][r][s] = 127u;
            smSFA[1][r][s] = 127u;
        }
    }

    auto issue_stage = [&](int kb0, int buf) {
        const int rem    = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            const int tot_a = m_valid * K_U4;
            for (int u = tid; u < tot_a; u += 128) {
                const int r   = u >> 3;
                const int c16 = u & 7;
                dev_cp_async_16b_pol(
                    &sm.p.smA[buf][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32 + c16 * 16,
                    el);
            }
            #pragma unroll
            for (int r2 = 0; r2 < 2; ++r2) {
                const int lr = r2 * 16 + my_row;
                const int gn = n_cta + lr;
                const int sw = hl ^ (lr & 7);
                if (gn < N) {
                    dev_cp_async_16b_pol(&sm.p.smB1[buf][lr][sw], W1_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + hl * 16, w_pol);
                    dev_cp_async_16b_pol(&sm.p.smB3[buf][lr][sw], W3_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + hl * 16, w_pol);
                } else {
                    sm.p.smB1[buf][lr][sw] = make_uint4(0u, 0u, 0u, 0u);
                    sm.p.smB3[buf][lr][sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int tot_a = m_valid * rem_u4;
            for (int u = tid; u < tot_a; u += 128) {
                const int r   = u / rem_u4;
                const int c16 = u - r * rem_u4;
                dev_cp_async_16b_pol(
                    &sm.p.smA[buf][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32 + c16 * 16,
                    el);
            }
            if (hl < rem_u4) {
                #pragma unroll
                for (int r2 = 0; r2 < 2; ++r2) {
                    const int lr = r2 * 16 + my_row;
                    const int gn = n_cta + lr;
                    const int sw = hl ^ (lr & 7);
                    if (gn < N) {
                        dev_cp_async_16b_pol(&sm.p.smB1[buf][lr][sw], W1_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + hl * 16, w_pol);
                        dev_cp_async_16b_pol(&sm.p.smB3[buf][lr][sw], W3_fp8 + static_cast<size_t>(gn) * K + kb0 * 32 + hl * 16, w_pol);
                    } else {
                        sm.p.smB1[buf][lr][sw] = make_uint4(0u, 0u, 0u, 0u);
                        sm.p.smB3[buf][lr][sw] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        dev_cp_async_commit();
        const int tot_sc = m_valid * rem;
        for (int u = tid; u < tot_sc; u += 128) {
            const int r = (rem == K_BLKS_STEP) ? (u >> 2) : (u / rem);
            const int s = (rem == K_BLKS_STEP) ? (u & 3)  : (u - r * rem);
            smSFA[buf][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * k_blocks + kb0 + s);
        }
        if (tid < rem) {
            smSFB1[buf][tid] = __ldg(W1_scale + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
            smSFB3[buf][tid] = __ldg(W3_scale + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
        }
    };

    float g0[M_SUB], g1[M_SUB], g2[M_SUB], g3[M_SUB];
    float u0[M_SUB], u1[M_SUB], u2[M_SUB], u3[M_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        g0[mi] = g1[mi] = g2[mi] = g3[mi] = 0.0f;
        u0[mi] = u1[mi] = u2[mi] = u3[mi] = 0.0f;
    }

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    if (n_steps > 0) issue_stage(0, 0);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int kb0 = step * K_BLKS_STEP;
        const int rem = min(K_BLKS_STEP, k_blocks - kb0);

        if (step + 1 < n_steps) {
            issue_stage((step + 1) * K_BLKS_STEP, nxt);
            dev_cp_async_wait_n<1>();
        } else {
            dev_cp_async_wait0();
        }
        __syncthreads();

        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                const uint32_t b1_0 = reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b1_1 = reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t b3_0 = reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b3_1 = reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t sfb1 = smSFB1[cur][kb_in];
                const uint32_t sfb3 = smSFB3[cur][kb_in];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int ar = mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    uint32_t a0, a1, a2, a3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][ac ^ (ar & 7)]);
                    const int r0 = mi * 16 + g;
                    const uint32_t sfa = smSFA[cur][(t & 1) ? (r0 + 8) : r0][kb_in];
                    dev_mma_m16n8k32_e4m3_e4m3(g0[mi], g1[mi], g2[mi], g3[mi], a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
                    dev_mma_m16n8k32_e4m3_e4m3(u0[mi], u1[mi], u2[mi], u3[mi], a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
                }
            }
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                const uint32_t b1_0 = reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b1_1 = reinterpret_cast<const uint32_t*>(&sm.p.smB1[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t b3_0 = reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b3_1 = reinterpret_cast<const uint32_t*>(&sm.p.smB3[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t sfb1 = smSFB1[cur][kb_in];
                const uint32_t sfb3 = smSFB3[cur][kb_in];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int ar = mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    uint32_t a0, a1, a2, a3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][ac ^ (ar & 7)]);
                    const int r0 = mi * 16 + g;
                    const uint32_t sfa = smSFA[cur][(t & 1) ? (r0 + 8) : r0][kb_in];
                    dev_mma_m16n8k32_e4m3_e4m3(g0[mi], g1[mi], g2[mi], g3[mi], a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
                    dev_mma_m16n8k32_e4m3_e4m3(u0[mi], u1[mi], u2[mi], u3[mi], a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
                }
            }
        }
        __syncthreads();
    }

    auto swiglu_bf16 = [](float ga, float ua) -> float {
        float g_bf = __bfloat162float(__float2bfloat16_rn(ga));
        float u_bf = __bfloat162float(__float2bfloat16_rn(ua));
        float g_c = fminf(g_bf, kSwiGluLimit);
        float u_c = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float silu_g = g_c / (1.0f + expf(-g_c));
        return __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu_g, u_c)));
    };

    const int local_c0 = warp_id * 8 + t * 2;
    const int local_c1 = local_c0 + 1;
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        const int lr0 = mi * 16 + g;
        const int lr1 = lr0 + 8;
        if (lr0 < m_valid) {
            sm.smAct[lr0][local_c0] = swiglu_bf16(g0[mi], u0[mi]);
            sm.smAct[lr0][local_c1] = swiglu_bf16(g1[mi], u1[mi]);
        }
        if (lr1 < m_valid) {
            sm.smAct[lr1][local_c0] = swiglu_bf16(g2[mi], u2[mi]);
            sm.smAct[lr1][local_c1] = swiglu_bf16(g3[mi], u3[mi]);
        }
    }
    __syncthreads();

    for (int mr = warp_id; mr < m_valid; mr += 4) {
        const float v = (n_cta + lane < N) ? sm.smAct[mr][lane] : 0.0f;
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        const size_t gm = static_cast<size_t>(m_cta + mr);
        if (n_cta + lane < N) out_fp8[gm * N + n_cta + lane] = q;
        if (lane == 0) out_scale[gm * n_blocks + nb] = s;
    }
}

__global__ void rt_shared_swiglu_clamp_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ act_bf16,
    int total_elems
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_elems) return;
    const float g_bf = __bfloat162float(__float2bfloat16_rn(gate[idx]));
    const float u_bf = __bfloat162float(__float2bfloat16_rn(up[idx]));
    float g = fminf(g_bf, kSwiGluLimit);
    float u = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
    float silu_g = g / (1.0f + expf(-g));
    act_bf16[idx] = __float2bfloat16_rn(__fmul_rn(silu_g, u));
}

// Canonical ascending-expert-ID gather-reduce + shared expert add (vectorized float4, ZERO atomics!)
__global__ void rt_moe_canonical_combine_kernel(
    const float* __restrict__ pair_out_f32,          // [M*6, H] exact FP32
    const int32_t* __restrict__ tok_to_pairs,        // [M, 6] (already ascending expert ID order!)
    const float* __restrict__ shared_out,            // [M, H] (nullable)
    float* __restrict__ moe_out,                     // [M, H]
    int M, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int h = h4 * 4;
    if (m >= M || h >= H) return;

    float4 acc = shared_out
        ? __ldg(reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * H + h))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int32_t* pids = tok_to_pairs + static_cast<size_t>(m) * kTopK;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int p = pids[k];
        if (p >= 0) {
            const float4 pv = __ldg(reinterpret_cast<const float4*>(pair_out_f32 + static_cast<size_t>(p) * H + h));
            acc.x = __fadd_rn(acc.x, pv.x);
            acc.y = __fadd_rn(acc.y, pv.y);
            acc.z = __fadd_rn(acc.z, pv.z);
            acc.w = __fadd_rn(acc.w, pv.w);
        }
    }
    *reinterpret_cast<float4*>(moe_out + static_cast<size_t>(m) * H + h) = acc;
}


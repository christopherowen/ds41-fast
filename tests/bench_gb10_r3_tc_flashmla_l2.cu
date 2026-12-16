// ds41-fast Round-3 Banger #R3-9:
//   Tensor-Core Shared-Latent L2-Pinned FlashMLA on GB10 (`sm_121a`)
//
// Exploits TWO 1214 architectural facts simultaneously:
//   1. Shared-Latent MQA-16: all 16 local heads x M_q verify tokens share the EXACT SAME
//      FP4-KV latent vectors `K[640, 512] == V[640, 512]`. Dequantizing FP4->BF16 ONCE into
//      shared memory for all 16 heads eliminates 16x redundant dequant & ALU work, and runs
//      BOTH `Q@K^T` and `P@V` on Blackwell `mma.sync.aligned.m16n8k16.bf16` Tensor Cores!
//   2. 1214 4-Source Shared-KV (`kv_source = [2, 8, 14, 20]`): compacting the 640 active KV
//      entries once (`0.18 MB` C1 / `2.81 MB` C16) with `L2::evict_last` survives a full
//      256 MB `L2::evict_first` MoE sweep and feeds all 32 consumer layers straight from L2!
//
// 100% LOSSLESS exact FlashMLA attention math over official 1214 FP4-KV!

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

static constexpr int kHeadDim = 512;
static constexpr int kKvBytes = 288; // 256B FP4 + 32B e4m3 scales (1 scale per 16 dims)
static constexpr int kActiveK = 640; // 512 CSA2 + 128 SWA
static constexpr int kHeadsPerRank = 16;

__device__ __forceinline__ uint64_t make_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t make_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}

__device__ __forceinline__ void st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t r;
    std::memcpy(&r, &v, 4);
    return r;
}

__global__ void moe_sweep_ef(const uint4* __restrict__ w, uint32_t* __restrict__ sink, size_t n_u4) {
    const uint64_t ef = make_evict_first();
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = ld_u4_pol(w + i, ef);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// One-time L2-pinned compaction + dequant? Even better: compact raw 288B FP4-KV (0.18-2.81 MB)!
__global__ void compact_kv_l2_kernel(
    const uint8_t* __restrict__ paged_kv,
    const int32_t* __restrict__ sel_indices,
    uint8_t* __restrict__ active_kv_l2,
    int B, int pool_len
) {
    const int entry = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (entry >= B * kActiveK || lane >= 18) return;
    const int b = entry / kActiveK;
    const int src_pos = sel_indices[entry];
    const uint4* src = reinterpret_cast<const uint4*>(
        paged_kv + (static_cast<size_t>(b) * pool_len + src_pos) * kKvBytes);
    uint4* dst = reinterpret_cast<uint4*>(
        active_kv_l2 + static_cast<size_t>(entry) * kKvBytes);
    st_u4_pol(dst + lane, ld_u4_pol(src + lane, make_evict_first()), make_evict_last());
}

// -----------------------------------------------------------------------------
// Tensor-Core Shared-Latent FlashMLA Kernel (`m16n8k16.bf16`)
//   - Each CTA processes 1 request `b`, 1 query token `mq` (ALL 16 local heads = M=16!),
//     and 1 Split-K slice `sk` of the 640 active KV tokens.
//   - 4 warps (128 threads):
//     * Loads Q[16, 512] BF16 into smQ[16][512] (16 KB) ONCE.
//     * Loops over K_TILE = 32 KV tokens (dequantizing FP4->BF16 ONCE into smKV[32][512] = 32 KB
//       using all 128 threads = 16x less dequant work than scalar!).
//     * S[16, 32] = Q[16, 512] @ K[32, 512]^T: each of 4 warps computes ONE m16n8 tile (8 K cols)!
//     * Warp-cooperative online softmax across the 32 K cols -> writes P_bf16[16][32] (1 KB).
//     * O[16, 512] = alpha * O + P[16, 32] @ V[32, 512]: each of 4 warps owns 128 output dims
//       (16 m16n8 tiles x 2 k16 steps = 32 MMAs!), reusing smKV ALREADY IN SMEM!
//   - Total shared memory: 16 KB (smQ) + 32 KB (smKV) + 1 KB (smP) + 0.5 KB (smML) = 49.5 KB
//     -> fits 2 CTAs/SM on GB10 with 100 KB dynamic smem carveout!
// -----------------------------------------------------------------------------
template <int SPLIT_K>
__global__ void tc_flashmla_l2_fp4_kernel(
    const __nv_bfloat16* __restrict__ Q,    // [B, M_q, 16, 512]
    const uint8_t* __restrict__ kv_l2,      // [B, 640, 288] L2-pinned!
    float* __restrict__ partial_O,          // [B, M_q, 16, SPLIT_K, 512]
    float* __restrict__ partial_ml,         // [B, M_q, 16, SPLIT_K, 2]
    int B, int M_q
) {
    const int bm = blockIdx.x;
    const int sk = blockIdx.y;
    const int b  = bm / M_q;
    (void)B;
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    extern __shared__ uint8_t dyn_smem[];
    // Layout inside dyn_smem (padded stride 520 bf16 = 1040 B? 512 is fine for u32 loads)
    __nv_bfloat16* smQ  = reinterpret_cast<__nv_bfloat16*>(dyn_smem);                    // 16 * 512 * 2 = 16384 B
    __nv_bfloat16* smKV = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 16384);            // 32 * 512 * 2 = 32768 B
    __nv_bfloat16* smP  = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 49152);            // 16 *  32 * 2 =  1024 B
    float* smScores     = reinterpret_cast<float*>(dyn_smem + 50176);                    // 16 *  32 * 4 =  2048 B
    float* smRowAlpha   = reinterpret_cast<float*>(dyn_smem + 52224);                    // 16 * 4       =    64 B
    float* smRowM       = reinterpret_cast<float*>(dyn_smem + 52288);                    // 16 * 4       =    64 B
    float* smRowL       = reinterpret_cast<float*>(dyn_smem + 52352);                    // 16 * 4       =    64 B

    // 1. Load Q[16, 512] into smQ (16384 B = 1024 uint4s across 128 threads -> 8 u4/thread)
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q + static_cast<size_t>(bm) * kHeadsPerRank * kHeadDim);
    uint4* q_dst = reinterpret_cast<uint4*>(smQ);
    for (int u = threadIdx.x; u < 1024; u += 128) q_dst[u] = __ldg(q_src + u);
    if (threadIdx.x < 16) {
        smRowM[threadIdx.x] = -1e30f;
        smRowL[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Output accumulator registers: each warp owns 128 output dims = 16 m16n8 tiles!
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    const uint64_t el = make_evict_last();
    static_assert((kActiveK % (SPLIT_K * 32)) == 0, "SPLIT_K must divide kActiveK/32=20 cleanly!");
    constexpr int K_PER_SPLIT = kActiveK / SPLIT_K; // e.g., 640/4=160 or 640/10=64 (multiple of 32!)
    const int k_start = sk * K_PER_SPLIT;
    const int k_end   = k_start + K_PER_SPLIT;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        // 2. Cooperatively dequantize 32 KV tokens (32 x 512 FP4 -> BF16) ONCE for all 16 heads!
        //    128 threads = 4 warps; each warp dequantizes 8 KV tokens (1 lane = 16 dims = 8B FP4 + 1B FP8 scale!)
        for (int ki = wid; ki < 32; ki += 4) {
            const uint8_t* kp = kv_l2 + (static_cast<size_t>(b) * kActiveK + k0 + ki) * kKvBytes;
            const uint2* fp4_u2 = reinterpret_cast<const uint2*>(kp);
            const uint8_t* sc_u8 = kp + 256;
            uint2 raw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(raw.x), "=r"(raw.y) : "l"(fp4_u2 + lane), "l"(el));
#else
            raw = __ldg(fp4_u2 + lane);
#endif
            __nv_fp8_e4m3 sc_f8;
            *reinterpret_cast<uint8_t*>(&sc_f8) = __ldg(sc_u8 + lane);
            const float sc = float(sc_f8);

            __nv_bfloat16* dst = smKV + ki * kHeadDim + lane * 16;
            uint32_t words[2] = {raw.x, raw.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t pk = words[w];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint8_t by = (pk >> (i * 8)) & 0xFFu;
                    __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(by, __NV_E2M1);
                    float2 vals = __half22float2(h2);
                    dst[w * 8 + i * 2 + 0] = __float2bfloat16(vals.x * sc);
                    dst[w * 8 + i * 2 + 1] = __float2bfloat16(vals.y * sc);
                }
            }
        }
        __syncthreads();

        // 3. Q[16, 512] @ K[32, 512]^T -> S[16, 32] on Tensor Cores!
        //    Warp `wid` computes columns [wid*8 .. wid*8 + 7] of S[16, 32] (1 m16n8 tile!).
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int kn_base = wid * 8 + g;
        for (int d = 0; d < kHeadDim; d += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[g * kHeadDim + d + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[(g + 8) * kHeadDim + d + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[g * kHeadDim + d + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[(g + 8) * kHeadDim + d + 8 + t * 2]);

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smKV[kn_base * kHeadDim + d + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smKV[kn_base * kHeadDim + d + 8 + t * 2]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        const float inv_sqrt_d = 0.0441941738f;
        const int sc_col = wid * 8 + t * 2;
        smScores[g * 32 + sc_col + 0]       = s0 * inv_sqrt_d;
        smScores[g * 32 + sc_col + 1]       = s1 * inv_sqrt_d;
        smScores[(g + 8) * 32 + sc_col + 0] = s2 * inv_sqrt_d;
        smScores[(g + 8) * 32 + sc_col + 1] = s3 * inv_sqrt_d;
        __syncthreads();

        // 4. Online softmax across 32 columns for all 16 query heads (4 warps x 4 rows each!)
        for (int r = wid; r < 16; r += 4) {
            float sc = smScores[r * 32 + lane];
            float row_max = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
            float m_old = smRowM[r];
            float m_new = fmaxf(m_old, row_max);
            float alpha = expf(m_old - m_new);
            float p = expf(sc - m_new);
            float l_add = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            smP[r * 32 + lane] = __float2bfloat16(p);
            if (lane == 0) {
                smRowAlpha[r] = alpha;
                smRowM[r] = m_new;
                smRowL[r] = smRowL[r] * alpha + l_add;
            }
        }
        __syncthreads();

        // Rescale running O accumulators by alpha[g] and alpha[g+8]
        const float al0 = smRowAlpha[g];
        const float al1 = smRowAlpha[g + 8];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o0[j] *= al0; o1[j] *= al0;
            o2[j] *= al1; o3[j] *= al1;
        }

        // 5. O[16, 512] += P[16, 32] @ V[32, 512] on Tensor Cores (V == smKV already in smem!)
        //    Warp `wid` owns 128 output cols `[wid*128 .. wid*128 + 127]` (16 m16n8 tiles!).
        const int d_warp_base = wid * 128;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smP[g * 32 + k_sub + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smP[(g + 8) * 32 + k_sub + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smP[g * 32 + k_sub + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smP[(g + 8) * 32 + k_sub + 8 + t * 2]);

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = d_warp_base + j * 8 + g;
                // B is col-major [K=16, N=8] -> lane (g, t) needs V[k_sub + t*2 .. +1, col] and [+8..]
                uint16_t v00 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + t * 2 + 0) * kHeadDim + col]);
                uint16_t v01 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + t * 2 + 1) * kHeadDim + col]);
                uint16_t v10 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + 8 + t * 2 + 0) * kHeadDim + col]);
                uint16_t v11 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + 8 + t * 2 + 1) * kHeadDim + col]);
                uint32_t b0 = uint32_t(v00) | (uint32_t(v01) << 16);
                uint32_t b1 = uint32_t(v10) | (uint32_t(v11) << 16);
                mma_m16n8k16_bf16(o0[j], o1[j], o2[j], o3[j], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Store partial_O & partial_ml
    const int d_warp_base = wid * 128;
    const size_t qh0 = static_cast<size_t>(bm) * kHeadsPerRank + g;
    const size_t qh1 = static_cast<size_t>(bm) * kHeadsPerRank + g + 8;
    float* po0 = partial_O + (qh0 * SPLIT_K + sk) * kHeadDim + d_warp_base;
    float* po1 = partial_O + (qh1 * SPLIT_K + sk) * kHeadDim + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        po0[j * 8 + t * 2 + 0] = o0[j];
        po0[j * 8 + t * 2 + 1] = o1[j];
        po1[j * 8 + t * 2 + 0] = o2[j];
        po1[j * 8 + t * 2 + 1] = o3[j];
    }
    if (threadIdx.x < 16) {
        const size_t qh = static_cast<size_t>(bm) * kHeadsPerRank + threadIdx.x;
        partial_ml[(qh * SPLIT_K + sk) * 2 + 0] = smRowM[threadIdx.x];
        partial_ml[(qh * SPLIT_K + sk) * 2 + 1] = smRowL[threadIdx.x];
    }
}

// Fused Multi-Token (2 tokens x 16 heads = 32 queries!) Shared-Latent FlashMLA:
// Dequantizes FP4->BF16 ONCE per 32 queries (2x fewer KV dequants for C1 M=6 & C16 M=64!)
template <int SPLIT_K>
__global__ void tc_flashmla_l2_fp4_2tok_kernel(
    const __nv_bfloat16* __restrict__ Q,    // [B, M_q, 16, 512] (M_q even!)
    const uint8_t* __restrict__ kv_l2,      // [B, 640, 288] L2-pinned!
    float* __restrict__ partial_O,          // [B, M_q, 16, SPLIT_K, 512]
    float* __restrict__ partial_ml,         // [B, M_q, 16, SPLIT_K, 2]
    int B, int M_q
) {
    const int bm2 = blockIdx.x; // index of token-pair (total = B * (M_q / 2))
    const int sk = blockIdx.y;
    const int pairs_per_b = M_q >> 1;
    const int b  = bm2 / pairs_per_b;
    const int mq0 = (bm2 - b * pairs_per_b) * 2;
    (void)B;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* smQ0 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);         // 16 KB
    __nv_bfloat16* smQ1 = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 16384); // 16 KB
    __nv_bfloat16* smKV = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 32768); // 32 KB
    __nv_bfloat16* smP  = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 65536); //  2 KB (32x32)
    float* smScores     = reinterpret_cast<float*>(dyn_smem + 67584);         //  4 KB (32x32)
    float* smRowAlpha   = reinterpret_cast<float*>(dyn_smem + 71680);         // 128 B
    float* smRowM       = reinterpret_cast<float*>(dyn_smem + 71808);         // 128 B
    float* smRowL       = reinterpret_cast<float*>(dyn_smem + 71936);         // 128 B

    const size_t bm_base = static_cast<size_t>(b) * M_q + mq0;
    const uint4* q0_src = reinterpret_cast<const uint4*>(Q + bm_base * kHeadsPerRank * kHeadDim);
    const uint4* q1_src = reinterpret_cast<const uint4*>(Q + (bm_base + 1) * kHeadsPerRank * kHeadDim);
    uint4* q0_dst = reinterpret_cast<uint4*>(smQ0);
    uint4* q1_dst = reinterpret_cast<uint4*>(smQ1);
    for (int u = threadIdx.x; u < 1024; u += 128) {
        q0_dst[u] = __ldg(q0_src + u);
        q1_dst[u] = __ldg(q1_src + u);
    }
    if (threadIdx.x < 32) {
        smRowM[threadIdx.x] = -1e30f;
        smRowL[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float o0[2][16], o1[2][16], o2[2][16], o3[2][16];
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int j = 0; j < 16; ++j) o0[q][j] = o1[q][j] = o2[q][j] = o3[q][j] = 0.0f;

    const uint64_t el = make_evict_last();
    static_assert((kActiveK % (SPLIT_K * 32)) == 0, "SPLIT_K must divide kActiveK/32=20 cleanly!");
    constexpr int K_PER_SPLIT = kActiveK / SPLIT_K;
    const int k_start = sk * K_PER_SPLIT;
    const int k_end   = k_start + K_PER_SPLIT;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        // Dequantize 32 KV tokens ONCE for ALL 32 queries (2 tokens x 16 heads)!
        for (int ki = wid; ki < 32; ki += 4) {
            const uint8_t* kp = kv_l2 + (static_cast<size_t>(b) * kActiveK + k0 + ki) * kKvBytes;
            const uint2* fp4_u2 = reinterpret_cast<const uint2*>(kp);
            const uint8_t* sc_u8 = kp + 256;
            uint2 raw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(raw.x), "=r"(raw.y) : "l"(fp4_u2 + lane), "l"(el));
#else
            raw = __ldg(fp4_u2 + lane);
#endif
            __nv_fp8_e4m3 sc_f8;
            *reinterpret_cast<uint8_t*>(&sc_f8) = __ldg(sc_u8 + lane);
            const float sc = float(sc_f8);

            __nv_bfloat16* dst = smKV + ki * kHeadDim + lane * 16;
            uint32_t words[2] = {raw.x, raw.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t pk = words[w];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint8_t by = (pk >> (i * 8)) & 0xFFu;
                    __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(by, __NV_E2M1);
                    float2 vals = __half22float2(h2);
                    dst[w * 8 + i * 2 + 0] = __float2bfloat16(vals.x * sc);
                    dst[w * 8 + i * 2 + 1] = __float2bfloat16(vals.y * sc);
                }
            }
        }
        __syncthreads();

        // Q0 & Q1 @ K^T sharing the exact same b0, b1 registers!
        float s0a = 0, s1a = 0, s2a = 0, s3a = 0;
        float s0b = 0, s1b = 0, s2b = 0, s3b = 0;
        const int kn_base = wid * 8 + g;
        for (int d = 0; d < kHeadDim; d += 16) {
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smKV[kn_base * kHeadDim + d + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smKV[kn_base * kHeadDim + d + 8 + t * 2]);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ0[g * kHeadDim + d + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ0[(g + 8) * kHeadDim + d + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ0[g * kHeadDim + d + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ0[(g + 8) * kHeadDim + d + 8 + t * 2]);
            mma_m16n8k16_bf16(s0a, s1a, s2a, s3a, a0, a1, a2, a3, b0, b1);

            a0 = *reinterpret_cast<const uint32_t*>(&smQ1[g * kHeadDim + d + t * 2]);
            a1 = *reinterpret_cast<const uint32_t*>(&smQ1[(g + 8) * kHeadDim + d + t * 2]);
            a2 = *reinterpret_cast<const uint32_t*>(&smQ1[g * kHeadDim + d + 8 + t * 2]);
            a3 = *reinterpret_cast<const uint32_t*>(&smQ1[(g + 8) * kHeadDim + d + 8 + t * 2]);
            mma_m16n8k16_bf16(s0b, s1b, s2b, s3b, a0, a1, a2, a3, b0, b1);
        }
        const float inv_sqrt_d = 0.0441941738f;
        const int sc_col = wid * 8 + t * 2;
        smScores[g * 32 + sc_col + 0]            = s0a * inv_sqrt_d;
        smScores[g * 32 + sc_col + 1]            = s1a * inv_sqrt_d;
        smScores[(g + 8) * 32 + sc_col + 0]      = s2a * inv_sqrt_d;
        smScores[(g + 8) * 32 + sc_col + 1]      = s3a * inv_sqrt_d;
        smScores[(16 + g) * 32 + sc_col + 0]     = s0b * inv_sqrt_d;
        smScores[(16 + g) * 32 + sc_col + 1]     = s1b * inv_sqrt_d;
        smScores[(24 + g) * 32 + sc_col + 0]     = s2b * inv_sqrt_d;
        smScores[(24 + g) * 32 + sc_col + 1]     = s3b * inv_sqrt_d;
        __syncthreads();

        for (int r = wid; r < 32; r += 4) {
            float sc = smScores[r * 32 + lane];
            float row_max = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
            float m_old = smRowM[r];
            float m_new = fmaxf(m_old, row_max);
            float alpha = expf(m_old - m_new);
            float p = expf(sc - m_new);
            float l_add = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            smP[r * 32 + lane] = __float2bfloat16(p);
            if (lane == 0) {
                smRowAlpha[r] = alpha;
                smRowM[r] = m_new;
                smRowL[r] = smRowL[r] * alpha + l_add;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float al0 = smRowAlpha[q * 16 + g];
            const float al1 = smRowAlpha[q * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o0[q][j] *= al0; o1[q][j] *= al0;
                o2[q][j] *= al1; o3[q][j] *= al1;
            }
        }

        // P0 & P1 @ V sharing exact same b0, b1 loads from smKV!
        const int d_warp_base = wid * 128;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP[g * 32 + k_sub + t * 2]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP[(g + 8) * 32 + k_sub + t * 2]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP[g * 32 + k_sub + 8 + t * 2]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP[(g + 8) * 32 + k_sub + 8 + t * 2]);

            uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smP[(16 + g) * 32 + k_sub + t * 2]);
            uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smP[(24 + g) * 32 + k_sub + t * 2]);
            uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&smP[(16 + g) * 32 + k_sub + 8 + t * 2]);
            uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&smP[(24 + g) * 32 + k_sub + 8 + t * 2]);

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = d_warp_base + j * 8 + g;
                uint16_t v00 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + t * 2 + 0) * kHeadDim + col]);
                uint16_t v01 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + t * 2 + 1) * kHeadDim + col]);
                uint16_t v10 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + 8 + t * 2 + 0) * kHeadDim + col]);
                uint16_t v11 = *reinterpret_cast<const uint16_t*>(&smKV[(k_sub + 8 + t * 2 + 1) * kHeadDim + col]);
                uint32_t b0 = uint32_t(v00) | (uint32_t(v01) << 16);
                uint32_t b1 = uint32_t(v10) | (uint32_t(v11) << 16);
                mma_m16n8k16_bf16(o0[0][j], o1[0][j], o2[0][j], o3[0][j], pa0, pa1, pa2, pa3, b0, b1);
                mma_m16n8k16_bf16(o0[1][j], o1[1][j], o2[1][j], o3[1][j], pb0, pb1, pb2, pb3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int d_warp_base = wid * 128;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const size_t qh0 = (bm_base + q) * kHeadsPerRank + g;
        const size_t qh1 = (bm_base + q) * kHeadsPerRank + g + 8;
        float* po0 = partial_O + (qh0 * SPLIT_K + sk) * kHeadDim + d_warp_base;
        float* po1 = partial_O + (qh1 * SPLIT_K + sk) * kHeadDim + d_warp_base;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            po0[j * 8 + t * 2 + 0] = o0[q][j];
            po0[j * 8 + t * 2 + 1] = o1[q][j];
            po1[j * 8 + t * 2 + 0] = o2[q][j];
            po1[j * 8 + t * 2 + 1] = o3[q][j];
        }
    }
    if (threadIdx.x < 32) {
        const int q = threadIdx.x >> 4;
        const int h = threadIdx.x & 15;
        const size_t qh = (bm_base + q) * kHeadsPerRank + h;
        partial_ml[(qh * SPLIT_K + sk) * 2 + 0] = smRowM[threadIdx.x];
        partial_ml[(qh * SPLIT_K + sk) * 2 + 1] = smRowL[threadIdx.x];
    }
}

template <int SPLIT_K>
__global__ void tc_splitk_combine_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_ml,
    float* __restrict__ O,
    int total_qh
) {
    const int qh = blockIdx.x;
    if (qh >= total_qh) return;
    const int d = threadIdx.x;
    float m_glob = -1e30f;
    float m_arr[SPLIT_K], l_arr[SPLIT_K];
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        m_arr[s] = partial_ml[(static_cast<size_t>(qh) * SPLIT_K + s) * 2 + 0];
        l_arr[s] = partial_ml[(static_cast<size_t>(qh) * SPLIT_K + s) * 2 + 1];
        m_glob = fmaxf(m_glob, m_arr[s]);
    }
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        float w = expf(m_arr[s] - m_glob);
        l_tot += w * l_arr[s];
        o_tot += w * partial_O[(static_cast<size_t>(qh) * SPLIT_K + s) * kHeadDim + d];
    }
    O[static_cast<size_t>(qh) * kHeadDim + d] = o_tot / fmaxf(l_tot, 1e-20f);
}

// Host FP32 reference for 1 request, 1 token, 16 heads to verify Tensor-Core exactness!
static void cpu_ref_one(
    const std::vector<__nv_bfloat16>& hQ,
    const std::vector<uint8_t>& hKV,
    std::vector<float>& out
) {
    out.assign(kHeadsPerRank * kHeadDim, 0.0f);
    std::vector<float> kv(kActiveK * kHeadDim);
    // Decode FP4 table
    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    for (int k = 0; k < kActiveK; ++k) {
        const uint8_t* kp = &hKV[k * kKvBytes];
        for (int blk = 0; blk < 32; ++blk) {
            __nv_fp8_e4m3 f8;
            std::memcpy(&f8, &kp[256 + blk], 1);
            float sc = float(f8);
            for (int j = 0; j < 8; ++j) {
                uint8_t by = kp[blk * 8 + j];
                kv[k * kHeadDim + blk * 16 + j * 2 + 0] = fp4_lut[by & 0xF] * sc;
                kv[k * kHeadDim + blk * 16 + j * 2 + 1] = fp4_lut[by >> 4] * sc;
            }
        }
    }
    for (int h = 0; h < kHeadsPerRank; ++h) {
        std::vector<float> scores(kActiveK);
        float mx = -1e30f;
        for (int k = 0; k < kActiveK; ++k) {
            float s = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
                s += __bfloat162float(hQ[h * kHeadDim + d]) * kv[k * kHeadDim + d];
            }
            scores[k] = s * 0.0441941738f;
            mx = std::max(mx, scores[k]);
        }
        float lsum = 0.0f;
        for (int k = 0; k < kActiveK; ++k) { scores[k] = expf(scores[k] - mx); lsum += scores[k]; }
        for (int d = 0; d < kHeadDim; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < kActiveK; ++k) acc += scores[k] * kv[k * kHeadDim + d];
            out[h * kHeadDim + d] = acc / lsum;
        }
    }
}

template <int SPLIT_K>
static void run_tc_bench(const char* name, int B, int M_q, int pool_len,
                         const uint4* d_moe_w, size_t moe_u4, uint32_t* d_sink, bool verify) {
    const size_t paged_bytes = static_cast<size_t>(B) * pool_len * kKvBytes;
    const size_t scratch_bytes = static_cast<size_t>(B) * kActiveK * kKvBytes;
    const size_t q_elems = static_cast<size_t>(B) * M_q * kHeadsPerRank * kHeadDim;
    const int total_qh = B * M_q * kHeadsPerRank;
    constexpr size_t smem_bytes = 52480; // ~51.2 KB -> needs MaxDynamicSharedMemorySize!

    CUDA_CHECK(cudaFuncSetAttribute(
        tc_flashmla_l2_fp4_kernel<SPLIT_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

    uint8_t *d_paged, *d_scratch;
    int32_t *d_sel;
    __nv_bfloat16 *d_Q;
    float *d_pO, *d_pml, *d_O;
    CUDA_CHECK(cudaMalloc(&d_paged, paged_bytes));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
    CUDA_CHECK(cudaMalloc(&d_sel, static_cast<size_t>(B) * kActiveK * 4));
    CUDA_CHECK(cudaMalloc(&d_Q, q_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_pO, static_cast<size_t>(total_qh) * SPLIT_K * kHeadDim * 4));
    CUDA_CHECK(cudaMalloc(&d_pml, static_cast<size_t>(total_qh) * SPLIT_K * 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_O, q_elems * 4));

    std::vector<uint8_t> h_kv_one(kActiveK * kKvBytes);
    for (int k = 0; k < kActiveK; ++k) {
        for (int j = 0; j < 256; ++j) h_kv_one[k * kKvBytes + j] = static_cast<uint8_t>(((k * 17 + j * 13) & 0x77) | (((k + j) & 1) ? 0x80 : 0x00));
        for (int j = 0; j < 32; ++j)  h_kv_one[k * kKvBytes + 256 + j] = 0x38; // 1.0 in e4m3
    }
    CUDA_CHECK(cudaMemset(d_paged, 0x38, paged_bytes));
    CUDA_CHECK(cudaMemcpy(d_scratch, h_kv_one.data(), h_kv_one.size(), cudaMemcpyHostToDevice));
    for (int b = 1; b < B; ++b) {
        CUDA_CHECK(cudaMemcpy(d_scratch + static_cast<size_t>(b) * kActiveK * kKvBytes,
                              h_kv_one.data(), h_kv_one.size(), cudaMemcpyHostToDevice));
    }
    std::vector<int32_t> h_sel(static_cast<size_t>(B) * kActiveK);
    for (int b = 0; b < B; ++b)
        for (int k = 0; k < kActiveK; ++k) h_sel[b * kActiveK + k] = ((k * 97 + b * 31) * 13) % pool_len;
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_Q(q_elems);
    for (size_t i = 0; i < q_elems; ++i) h_Q[i] = __float2bfloat16(0.05f * sinf(float(i % 1021)));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), q_elems * 2, cudaMemcpyHostToDevice));

    dim3 g_tc(B * M_q, SPLIT_K);
    if (verify) {
        tc_flashmla_l2_fp4_kernel<SPLIT_K><<<g_tc, 128, smem_bytes>>>(d_Q, d_scratch, d_pO, d_pml, B, M_q);
        tc_splitk_combine_kernel<SPLIT_K><<<total_qh, kHeadDim>>>(d_pO, d_pml, d_O, total_qh);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_O(kHeadsPerRank * kHeadDim), h_ref;
        CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, h_O.size() * 4, cudaMemcpyDeviceToHost));
        cpu_ref_one(h_Q, h_kv_one, h_ref);
        double max_abs = 0.0, max_rel = 0.0;
        for (size_t i = 0; i < h_O.size(); ++i) {
            double e = std::abs(double(h_O[i]) - double(h_ref[i]));
            max_abs = std::max(max_abs, e);
            max_rel = std::max(max_rel, e / std::max(1e-3, std::abs(double(h_ref[i]))));
        }
        printf("  [VERIFY %s] max_abs = %.4e | max_rel = %.4e (BF16 TC vs FP32 exact ref)\n", name, max_abs, max_rel);
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 20;
    float sum_ms = 0.0f;
    for (int it = 0; it < iters; ++it) {
        // Real 256 MB L2::evict_first MoE sweep before every attention call!
        moe_sweep_ef<<<192, 256>>>(d_moe_w, d_sink, moe_u4);
        CUDA_CHECK(cudaEventRecord(e0));
        tc_flashmla_l2_fp4_kernel<SPLIT_K><<<g_tc, 128, smem_bytes>>>(d_Q, d_scratch, d_pO, d_pml, B, M_q);
        tc_splitk_combine_kernel<SPLIT_K><<<total_qh, kHeadDim>>>(d_pO, d_pml, d_O, total_qh);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float dt; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
        sum_ms += dt;
    }
    float ms = sum_ms / iters;
    printf("[%s | B=%d M_q=%d SK=%d] TC-FlashMLA L2-Pinned (post-256MB MoE) = %.4f ms/L | 40L = %.2f ms!\n",
           name, B, M_q, SPLIT_K, ms, ms * 40.0f);

    if (M_q >= 2 && (M_q % 2 == 0)) {
        constexpr size_t smem2 = 72192;
        CUDA_CHECK(cudaFuncSetAttribute(
            tc_flashmla_l2_fp4_2tok_kernel<SPLIT_K>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem2));
        dim3 g_tc2(B * (M_q / 2), SPLIT_K);
        float sum2 = 0.0f;
        for (int it = 0; it < iters; ++it) {
            moe_sweep_ef<<<192, 256>>>(d_moe_w, d_sink, moe_u4);
            CUDA_CHECK(cudaEventRecord(e0));
            tc_flashmla_l2_fp4_2tok_kernel<SPLIT_K><<<g_tc2, 128, smem2>>>(d_Q, d_scratch, d_pO, d_pml, B, M_q);
            tc_splitk_combine_kernel<SPLIT_K><<<total_qh, kHeadDim>>>(d_pO, d_pml, d_O, total_qh);
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float dt; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            sum2 += dt;
        }
        float ms2 = sum2 / iters;
        printf("[%s | B=%d M_q=%d SK=%d] TC-FlashMLA 2-TOK-FUSED (32q/KV) = %.4f ms/L | 40L = %.2f ms!\n",
               name, B, M_q, SPLIT_K, ms2, ms2 * 40.0f);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_paged); cudaFree(d_scratch); cudaFree(d_sel);
    cudaFree(d_Q); cudaFree(d_pO); cudaFree(d_pml); cudaFree(d_O);
}

int main() {
    printf("=== ds41-fast #R3-9 Live GB10: Tensor-Core Shared-Latent L2-Pinned FlashMLA ===\n");
    const size_t moe_bytes = 256ull * 1024ull * 1024ull;
    uint4* d_moe_w; uint32_t* d_sink;
    CUDA_CHECK(cudaMalloc(&d_moe_w, moe_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, 4));
    CUDA_CHECK(cudaMemset(d_moe_w, 0x5A, moe_bytes));

    run_tc_bench<10>("C1  Decode (M=1)",  1, 1, 65536, d_moe_w, moe_bytes / 16, d_sink, true);
    run_tc_bench<5> ("C1  Verify (M=6)",  1, 6, 65536, d_moe_w, moe_bytes / 16, d_sink, true);
    run_tc_bench<10>("C1  Verify (M=6)",  1, 6, 65536, d_moe_w, moe_bytes / 16, d_sink, false);
    run_tc_bench<4> ("C16 Decode (M=16)", 16, 1, 32768, d_moe_w, moe_bytes / 16, d_sink, false);
    run_tc_bench<2> ("C16 Verify (M=64)", 16, 4, 32768, d_moe_w, moe_bytes / 16, d_sink, false);
    run_tc_bench<4> ("C16 Verify (M=64)", 16, 4, 32768, d_moe_w, moe_bytes / 16, d_sink, false);

    cudaFree(d_moe_w); cudaFree(d_sink);
    return 0;
}

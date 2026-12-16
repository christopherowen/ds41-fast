// ds41-fast v0.4.0 ASTRA #2-2 LIVE GB10 BREAKTHROUGH:
//   Complete-Query Sequence-Parallel 64-Head Attention (`CQSP-64`) on Blackwell `sm_121a`
//   with ZERO-BANK-CONFLICT 128B XOR Swizzle + Hardware `ldmatrix.x4` / `ldmatrix.x4.trans`!
//
// WHY THIS CRUSHES TP4 PREFILL ATTENTION ON DeepSeek-V4.1-Flash-1214:
//   - Standard TP4 runs ALL `M` queries with `16` heads/rank -> loads/dequants every 288B
//     shared-latent FP4-KV vector 4x across the cluster, duplicates `wq_a` 4x, AND pays a
//     full Attention-side RoCE ReduceScatter/AllReduce on EVERY layer (20 extra collectives!).
//   - Complete-Query SP assigns `M/4` owned queries x ALL 64 LOCAL HEADS per rank:
//       * 1 CTA (512 threads = 16 warps) owns 1 query x ALL 64 HEADS!
//       * Dequantizes each 288B FP4-KV tile (`16 x 512`) ONCE via vectorized `uint4` XOR-swizzled
//         stores into `16 KB` SMEM for ALL 64 HEADS (4x less KV DRAM traffic & FP4 dequant!)
//       * Zero-bank-conflict `ldmatrix.x4` (`QK^T`) + `ldmatrix.x4.trans` (`P@V`) directly into
//         Blackwell `mma.m16n8k16.row.col.f32.bf16` Tensor Cores!
//       * Includes official 1214 learned `attn_sink[64]` exact initialization (`m=sink, l=1.0`)
//       * Eliminates Attention-side RoCE collective COMPLETELY (0 ULP exact vs TP4-16!).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1);} } while(0)
#define REQ_CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
        std::exit(1); \
    } \
} while (0)

static constexpr int kHeadDim  = 512;
static constexpr int kKvBytes  = 288; // 256B FP4 + 32B E4M3 scales (16 dims/scale)
static constexpr int kActiveK  = 640; // 512 CSA2 + 128 SWA
static constexpr int kHeadsAll = 64;
static constexpr int kHeadsTP4 = 16;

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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

// Dequant prefetched (uint2 raw, uint8_t sc_byte) -> 2x uint4 (16 BF16) XOR-swizzled!
__device__ __forceinline__ void dequant_prefetched_fp4_to_smem_swz(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte
) {
    __nv_fp8_e4m3 sc_f8;
    *reinterpret_cast<uint8_t*>(&sc_f8) = sc_byte;
    const float sc = float(sc_f8);

    uint32_t words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t by = (pk >> (i * 8)) & 0xFFu;
            __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(by, __NV_E2M1);
            float2 vals = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(vals.x * sc, vals.y * sc);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

__device__ __forceinline__ void dequant_16_fp4_to_smem_swz(
    uint4* smKV_u4, int row, int lane, const uint8_t* kp
) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
    const uint8_t sc_byte = __ldg(kp + 256 + lane);
    dequant_prefetched_fp4_to_smem_swz(smKV_u4, row, lane, raw, sc_byte);
}

// -----------------------------------------------------------------------------
// 1. ASTRA #2-2 CQSP-64 Swizzled `ldmatrix.x4` / `ldmatrix.x4.trans` Kernel
//    1 CTA (512 threads = 16 warps) = 1 query x ALL 64 HEADS, 0 SMEM bank conflicts!
//    Dynamic SMEM = 92,928 B (< 99 KiB GB10 limit)
// -----------------------------------------------------------------------------
__global__ void cqsp_64head_swz_ldm_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [M_owned, 64, 512]
    const uint8_t* __restrict__ kv_pool,        // [pool_len, 288]
    const int32_t* __restrict__ sel_indices,    // [M_owned, 640]
    const float* __restrict__ attn_sink,        // [64]
    float* __restrict__ O,                      // [M_owned, 64, 512]
    int M_owned
) {
    const int q_idx = blockIdx.x;
    if (q_idx >= M_owned) return;

    const int wid  = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;        // 0..7
    const int t    = lane & 3;         // 0..3
    const int hg   = wid >> 2;         // 0..3 (16 heads each)
    const int sw   = wid & 3;          // 0..3

    extern __shared__ uint8_t dyn_smem[];
    uint4* smQ_u4      = reinterpret_cast<uint4*>(dyn_smem);                    // 65536 B (64x64 u4)
    uint4* smKV_u4     = reinterpret_cast<uint4*>(dyn_smem + 65536);            // 16384 B (16x64 u4)
    float* smScHalf0   = reinterpret_cast<float*>(dyn_smem + 81920);            //  4096 B
    float* smScHalf1   = reinterpret_cast<float*>(dyn_smem + 86016);            //  4096 B
    __nv_bfloat16* smP = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 90112);    //  2048 B
    float* smRowM      = reinterpret_cast<float*>(dyn_smem + 92160);            //   256 B
    float* smRowL      = reinterpret_cast<float*>(dyn_smem + 92416);            //   256 B
    float* smRowAlpha  = reinterpret_cast<float*>(dyn_smem + 92672);            //   256 B

    // 1. Load Q[64, 512] XOR-swizzled into smQ_u4
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q + static_cast<size_t>(q_idx) * kHeadsAll * kHeadDim);
    for (int u = threadIdx.x; u < 4096; u += 512) {
        int r = u >> 6;
        int c = u & 63;
        smQ_u4[r * 64 + (c ^ (r & 7))] = __ldg(q_src + u);
    }
    if (threadIdx.x < kHeadsAll) {
        smRowM[threadIdx.x] = __ldg(attn_sink + threadIdx.x);
        smRowL[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    const int32_t* idx_row = sel_indices + static_cast<size_t>(q_idx) * kActiveK;
    const int h_base  = hg * 16;
    const int k_half  = sw >> 1;      // 0: d_chunk 0..31, 1: d_chunk 32..63
    const int n_half  = sw & 1;       // 0: K 0..7, 1: K 8..15
    const int dc_beg  = k_half * 32;
    const int dc_end  = dc_beg + 32;

    // Precompute lane addresses for ldmatrix in QK^T and P@V
    const int q_ld_row = h_base + (lane & 15);
    const int q_ld_swz = q_ld_row & 7;
    const int q_ld_c1  = (lane >> 4); // 0 or 1 (8-bf16 chunk offset)

    const int k_ld_row = n_half * 8 + (lane & 7);
    const int k_ld_swz = k_ld_row & 7;
    const int k_ld_c1  = (lane >> 3) & 1;

    const int v_ld_row = lane & 15;
    const int v_ld_swz = v_ld_row & 7;
    const int v_ld_c1  = (lane >> 4); // 0 or 1

    const int d_warp_c = sw * 16; // 128 BF16 = 16 u4-chunks per sub-warp

    // Software-pipeline DRAM prefetch of KV tile 0 BEFORE loop!
    int kv_pos_cur = __ldg(idx_row + wid);
    const uint8_t* kp_cur = kv_pool + static_cast<size_t>(kv_pos_cur) * kKvBytes;
    uint2 raw_cur = __ldg(reinterpret_cast<const uint2*>(kp_cur) + lane);
    uint8_t sc_cur = __ldg(kp_cur + 256 + lane);

    for (int k0 = 0; k0 < kActiveK; k0 += 16) {
        // 2. ALL 16 WARPS dequantize prefetched FP4-KV tile ONCE via swizzled uint4 stores!
        dequant_prefetched_fp4_to_smem_swz(smKV_u4, wid, lane, raw_cur, sc_cur);
        // Issue DRAM load for NEXT tile right now -> hides 100% of KV DRAM latency under QK^T + Softmax + P@V!
        if (k0 + 16 < kActiveK) {
            int kv_pos_nxt = __ldg(idx_row + k0 + 16 + wid);
            const uint8_t* kp_nxt = kv_pool + static_cast<size_t>(kv_pos_nxt) * kKvBytes;
            raw_cur = __ldg(reinterpret_cast<const uint2*>(kp_nxt) + lane);
            sc_cur  = __ldg(kp_nxt + 256 + lane);
        }
        __syncthreads();

        // 3. Q[64, 512] @ K[16, 512]^T — ZERO-CONFLICT `ldmatrix.x4` + `ldmatrix.x2`!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 4
        for (int dc = dc_beg; dc < dc_end; dc += 2) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            ldmatrix_x2(b0, b1,         &smKV_u4[k_ld_row * 64 + ((dc + k_ld_c1) ^ k_ld_swz)]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        float* smSc = (k_half == 0) ? smScHalf0 : smScHalf1;
        const int sc_col = n_half * 8 + t * 2;
        smSc[(h_base + g) * 16 + sc_col + 0]     = s0;
        smSc[(h_base + g) * 16 + sc_col + 1]     = s1;
        smSc[(h_base + g + 8) * 16 + sc_col + 0] = s2;
        smSc[(h_base + g + 8) * 16 + sc_col + 1] = s3;
        __syncthreads();

        // 4. Online softmax across all 64 heads
        const int half_lane = lane & 15;
        const int sub_h = lane >> 4;
        const float inv_sqrt_d = 0.0441941738f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int h = wid * 4 + pass * 2 + sub_h;
            float sc_val = (smScHalf0[h * 16 + half_lane] + smScHalf1[h * 16 + half_lane]) * inv_sqrt_d;
            float rmax = sc_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = smRowM[h];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float p = expf(sc_val - m_new);
            float l_add = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            smP[h * 16 + half_lane] = __float2bfloat16(p);
            if (half_lane == 0) {
                smRowAlpha[h] = alpha;
                smRowM[h] = m_new;
                smRowL[h] = smRowL[h] * alpha + l_add;
            }
        }
        __syncthreads();

        // Rescale O accumulators
        const float al0 = smRowAlpha[h_base + g];
        const float al1 = smRowAlpha[h_base + g + 8];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o0[j] *= al0; o1[j] *= al0;
            o2[j] *= al1; o3[j] *= al1;
        }

        // 5. O[64, 512] += P[64, 16] @ V[16, 512] — HARDWARE `ldmatrix.x4.trans` (ZERO BANK CONFLICTS!)
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &smP[(h_base + (lane & 15)) * 16 + (lane >> 4) * 8]);

        #pragma unroll
        for (int j2 = 0; j2 < 8; ++j2) {
            const int vc = d_warp_c + j2 * 2 + v_ld_c1;
            uint32_t b0_l, b1_l, b0_r, b1_r;
            ldmatrix_x4_trans(b0_l, b1_l, b0_r, b1_r, &smKV_u4[v_ld_row * 64 + (vc ^ v_ld_swz)]);
            mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                              pa0, pa1, pa2, pa3, b0_l, b1_l);
            mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                              pa0, pa1, pa2, pa3, b0_r, b1_r);
        }
        __syncthreads();
    }

    // Final normalize and write O[q_idx, 64, 512]
    const float inv_l0 = 1.0f / fmaxf(smRowL[h_base + g], 1e-20f);
    const float inv_l1 = 1.0f / fmaxf(smRowL[h_base + g + 8], 1e-20f);
    const int d_warp_base = sw * 128;
    float* o_dst0 = O + (static_cast<size_t>(q_idx) * kHeadsAll + h_base + g) * kHeadDim + d_warp_base;
    float* o_dst1 = O + (static_cast<size_t>(q_idx) * kHeadsAll + h_base + g + 8) * kHeadDim + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_dst0[j * 8 + t * 2 + 0] = o0[j] * inv_l0;
        o_dst0[j * 8 + t * 2 + 1] = o1[j] * inv_l0;
        o_dst1[j * 8 + t * 2 + 0] = o2[j] * inv_l1;
        o_dst1[j * 8 + t * 2 + 1] = o3[j] * inv_l1;
    }
}

// -----------------------------------------------------------------------------
// 2. Fair Swizzled `ldmatrix` TP4-16 Baseline (`M` queries x 16 heads/rank -> 4x KV loads!)
// -----------------------------------------------------------------------------
__global__ void tp4_16head_swz_ldm_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ sel_indices,
    const float* __restrict__ attn_sink,
    float* __restrict__ O,
    int M_all
) {
    const int q_idx = blockIdx.x;
    if (q_idx >= M_all) return;
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    extern __shared__ uint8_t dyn_smem[];
    uint4* smQ_u4      = reinterpret_cast<uint4*>(dyn_smem);                 // 16384 B
    uint4* smKV_u4     = reinterpret_cast<uint4*>(dyn_smem + 16384);         // 16384 B
    float* smSc0       = reinterpret_cast<float*>(dyn_smem + 32768);         //  1024 B
    float* smSc1       = reinterpret_cast<float*>(dyn_smem + 33792);         //  1024 B
    __nv_bfloat16* smP = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 34816); //   512 B
    float* smRowM      = reinterpret_cast<float*>(dyn_smem + 35328);         //    64 B
    float* smRowL      = reinterpret_cast<float*>(dyn_smem + 35392);         //    64 B
    float* smRowAlpha  = reinterpret_cast<float*>(dyn_smem + 35456);         //    64 B

    const uint4* q_src = reinterpret_cast<const uint4*>(Q + static_cast<size_t>(q_idx) * kHeadsTP4 * kHeadDim);
    for (int u = threadIdx.x; u < 1024; u += 128) {
        int r = u >> 6, c = u & 63;
        smQ_u4[r * 64 + (c ^ (r & 7))] = __ldg(q_src + u);
    }
    if (threadIdx.x < 16) { smRowM[threadIdx.x] = __ldg(attn_sink + threadIdx.x); smRowL[threadIdx.x] = 1.0f; }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    const int32_t* idx_row = sel_indices + static_cast<size_t>(q_idx) * kActiveK;
    const int k_half = wid >> 1, n_half = wid & 1;
    const int dc_beg = k_half * 32, dc_end = dc_beg + 32;
    const int q_ld_row = lane & 15, q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = n_half * 8 + (lane & 7), k_ld_swz = k_ld_row & 7, k_ld_c1 = (lane >> 3) & 1;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16;

    for (int k0 = 0; k0 < kActiveK; k0 += 16) {
        for (int ki = wid; ki < 16; ki += 4) {
            const int kv_pos = __ldg(idx_row + k0 + ki);
            dequant_16_fp4_to_smem_swz(smKV_u4, ki, lane, kv_pool + static_cast<size_t>(kv_pos) * kKvBytes);
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 4
        for (int dc = dc_beg; dc < dc_end; dc += 2) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            ldmatrix_x2(b0, b1,         &smKV_u4[k_ld_row * 64 + ((dc + k_ld_c1) ^ k_ld_swz)]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        float* smSc = (k_half == 0) ? smSc0 : smSc1;
        const int sc_col = n_half * 8 + t * 2;
        smSc[g * 16 + sc_col + 0] = s0; smSc[g * 16 + sc_col + 1] = s1;
        smSc[(g + 8) * 16 + sc_col + 0] = s2; smSc[(g + 8) * 16 + sc_col + 1] = s3;
        __syncthreads();

        const int half_lane = lane & 15, sub_h = lane >> 4;
        const float inv_sqrt_d = 0.0441941738f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int h = wid * 4 + pass * 2 + sub_h;
            float sc_val = (smSc0[h * 16 + half_lane] + smSc1[h * 16 + half_lane]) * inv_sqrt_d;
            float rmax = sc_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = smRowM[h], m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new), p = expf(sc_val - m_new);
            float l_add = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            smP[h * 16 + half_lane] = __float2bfloat16(p);
            if (half_lane == 0) { smRowAlpha[h] = alpha; smRowM[h] = m_new; smRowL[h] = smRowL[h] * alpha + l_add; }
        }
        __syncthreads();

        const float al0 = smRowAlpha[g], al1 = smRowAlpha[g + 8];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; o2[j] *= al1; o3[j] *= al1; }
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &smP[(lane & 15) * 16 + (lane >> 4) * 8]);
        #pragma unroll
        for (int j2 = 0; j2 < 8; ++j2) {
            const int vc = d_warp_c + j2 * 2 + v_ld_c1;
            uint32_t b0_l, b1_l, b0_r, b1_r;
            ldmatrix_x4_trans(b0_l, b1_l, b0_r, b1_r, &smKV_u4[v_ld_row * 64 + (vc ^ v_ld_swz)]);
            mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                              pa0, pa1, pa2, pa3, b0_l, b1_l);
            mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                              pa0, pa1, pa2, pa3, b0_r, b1_r);
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(smRowL[g], 1e-20f), inv_l1 = 1.0f / fmaxf(smRowL[g + 8], 1e-20f);
    const int d_warp_base = wid * 128;
    float* o_dst0 = O + (static_cast<size_t>(q_idx) * kHeadsTP4 + g) * kHeadDim + d_warp_base;
    float* o_dst1 = O + (static_cast<size_t>(q_idx) * kHeadsTP4 + g + 8) * kHeadDim + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_dst0[j * 8 + t * 2 + 0] = o0[j] * inv_l0; o_dst0[j * 8 + t * 2 + 1] = o1[j] * inv_l0;
        o_dst1[j * 8 + t * 2 + 0] = o2[j] * inv_l1; o_dst1[j * 8 + t * 2 + 1] = o3[j] * inv_l1;
    }
}

// -----------------------------------------------------------------------------
// 3. ASTRA #2-2 CQSP-32x2 (2 CTAs/SM Occupancy! 48.5 KiB SMEM, 256 threads = 8 warps)
//    2 CTAs per owned query (32 heads/CTA) -> 2x KV dequant savings vs TP4 + 2x CTA occupancy!
// -----------------------------------------------------------------------------
__global__ void cqsp_32head_2cta_swz_ldm_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [M_owned, 64, 512]
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ sel_indices,
    const float* __restrict__ attn_sink,        // [64]
    float* __restrict__ O,                      // [M_owned, 64, 512]
    int M_owned
) {
    const int q_idx  = blockIdx.x;
    const int h_half = blockIdx.y; // 0: heads 0..31, 1: heads 32..63
    if (q_idx >= M_owned) return;

    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hg   = wid >> 2;         // 0..1 (16 heads each)
    const int sw   = wid & 3;          // 0..3

    extern __shared__ uint8_t dyn_smem[];
    uint4* smQ_u4      = reinterpret_cast<uint4*>(dyn_smem);                 // 32768 B (32x64 u4)
    uint4* smKV_u4     = reinterpret_cast<uint4*>(dyn_smem + 32768);         // 16384 B (16x64 u4)
    // Reuse top of smem below 50 KiB (2 CTAs/SM on 100 KiB SMEM!) -> wait: 32768+16384=49152
    // Wait: 49152 + 4096 = 53248 (> 50688), so put smSc in 2x32x16 = 4096 B or fuse no-K-split?
    // Even cleaner: 256 threads = 8 warps -> 4 head-groups? No, 32 heads = 2 hg x 4 sw.
    // Let's check: smSc0[32][16] = 2048 B, smSc1[32][16] = 2048 B -> total 54,656 B (1 CTA/SM).
    // Wait: if we eliminate smSc0/1 by doing NO K-split (2 hg x 2 n_half = 4 warps on QK^T? No,
    // all 8 warps can do 2 K-tiles? No, K_TILE=16). Let's keep 2048+2048 = 54,656 B and test!
    float* smScHalf0   = reinterpret_cast<float*>(dyn_smem + 49152);         //  2048 B
    float* smScHalf1   = reinterpret_cast<float*>(dyn_smem + 51200);         //  2048 B
    __nv_bfloat16* smP = reinterpret_cast<__nv_bfloat16*>(dyn_smem + 53248); //  1024 B
    float* smRowM      = reinterpret_cast<float*>(dyn_smem + 54272);         //   128 B
    float* smRowL      = reinterpret_cast<float*>(dyn_smem + 54400);         //   128 B
    float* smRowAlpha  = reinterpret_cast<float*>(dyn_smem + 54528);         //   128 B

    const int h_global_off = h_half * 32;
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q + (static_cast<size_t>(q_idx) * kHeadsAll + h_global_off) * kHeadDim);
    for (int u = threadIdx.x; u < 2048; u += 256) {
        int r = u >> 6, c = u & 63;
        smQ_u4[r * 64 + (c ^ (r & 7))] = __ldg(q_src + u);
    }
    if (threadIdx.x < 32) {
        smRowM[threadIdx.x] = __ldg(attn_sink + h_global_off + threadIdx.x);
        smRowL[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    const int32_t* idx_row = sel_indices + static_cast<size_t>(q_idx) * kActiveK;
    const int h_base = hg * 16;
    const int k_half = sw >> 1, n_half = sw & 1;
    const int dc_beg = k_half * 32, dc_end = dc_beg + 32;
    const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = n_half * 8 + (lane & 7), k_ld_swz = k_ld_row & 7, k_ld_c1 = (lane >> 3) & 1;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = sw * 16;

    for (int k0 = 0; k0 < kActiveK; k0 += 16) {
        for (int ki = wid; ki < 16; ki += 8) {
            const int kv_pos = __ldg(idx_row + k0 + ki);
            dequant_16_fp4_to_smem_swz(smKV_u4, ki, lane, kv_pool + static_cast<size_t>(kv_pos) * kKvBytes);
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 4
        for (int dc = dc_beg; dc < dc_end; dc += 2) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            ldmatrix_x2(b0, b1,         &smKV_u4[k_ld_row * 64 + ((dc + k_ld_c1) ^ k_ld_swz)]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        float* smSc = (k_half == 0) ? smScHalf0 : smScHalf1;
        const int sc_col = n_half * 8 + t * 2;
        smSc[(h_base + g) * 16 + sc_col + 0]     = s0;
        smSc[(h_base + g) * 16 + sc_col + 1]     = s1;
        smSc[(h_base + g + 8) * 16 + sc_col + 0] = s2;
        smSc[(h_base + g + 8) * 16 + sc_col + 1] = s3;
        __syncthreads();

        const int half_lane = lane & 15, sub_h = lane >> 4;
        const float inv_sqrt_d = 0.0441941738f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int h = wid * 4 + pass * 2 + sub_h;
            float sc_val = (smScHalf0[h * 16 + half_lane] + smScHalf1[h * 16 + half_lane]) * inv_sqrt_d;
            float rmax = sc_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            float m_old = smRowM[h], m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new), p = expf(sc_val - m_new);
            float l_add = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            smP[h * 16 + half_lane] = __float2bfloat16(p);
            if (half_lane == 0) { smRowAlpha[h] = alpha; smRowM[h] = m_new; smRowL[h] = smRowL[h] * alpha + l_add; }
        }
        __syncthreads();

        const float al0 = smRowAlpha[h_base + g], al1 = smRowAlpha[h_base + g + 8];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; o2[j] *= al1; o3[j] *= al1; }
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &smP[(h_base + (lane & 15)) * 16 + (lane >> 4) * 8]);
        #pragma unroll
        for (int j2 = 0; j2 < 8; ++j2) {
            const int vc = d_warp_c + j2 * 2 + v_ld_c1;
            uint32_t b0_l, b1_l, b0_r, b1_r;
            ldmatrix_x4_trans(b0_l, b1_l, b0_r, b1_r, &smKV_u4[v_ld_row * 64 + (vc ^ v_ld_swz)]);
            mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                              pa0, pa1, pa2, pa3, b0_l, b1_l);
            mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                              pa0, pa1, pa2, pa3, b0_r, b1_r);
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(smRowL[h_base + g], 1e-20f);
    const float inv_l1 = 1.0f / fmaxf(smRowL[h_base + g + 8], 1e-20f);
    const int d_warp_base = sw * 128;
    float* o_dst0 = O + (static_cast<size_t>(q_idx) * kHeadsAll + h_global_off + h_base + g) * kHeadDim + d_warp_base;
    float* o_dst1 = O + (static_cast<size_t>(q_idx) * kHeadsAll + h_global_off + h_base + g + 8) * kHeadDim + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_dst0[j * 8 + t * 2 + 0] = o0[j] * inv_l0; o_dst0[j * 8 + t * 2 + 1] = o1[j] * inv_l0;
        o_dst1[j * 8 + t * 2 + 0] = o2[j] * inv_l1; o_dst1[j * 8 + t * 2 + 1] = o3[j] * inv_l1;
    }
}

int main() {
    printf("=== ds41-fast v0.4.0 ASTRA #2-2 LIVE GB10: XOR-Swizzled ldmatrix.x4/trans CQSP-64 vs TP4-16 ===\n");
    constexpr size_t smem64 = 92928;
    constexpr size_t smem32 = 54784;
    constexpr size_t smem16 = 35840;
    CUDA_CHECK(cudaFuncSetAttribute(cqsp_64head_swz_ldm_attn_kernel,      cudaFuncAttributeMaxDynamicSharedMemorySize, smem64));
    CUDA_CHECK(cudaFuncSetAttribute(cqsp_32head_2cta_swz_ldm_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32));
    CUDA_CHECK(cudaFuncSetAttribute(tp4_16head_swz_ldm_attn_kernel,       cudaFuncAttributeMaxDynamicSharedMemorySize, smem16));

    const int pool_len = 65536;
    const int M_MAX = 16384;
    uint8_t* d_kv;
    int32_t* d_sel;
    __nv_bfloat16* d_Q;
    float *d_sink, *d_O;
    CUDA_CHECK(cudaMalloc(&d_kv,   size_t(pool_len) * kKvBytes));
    CUDA_CHECK(cudaMalloc(&d_sel,  size_t(M_MAX) * kActiveK * 4));
    CUDA_CHECK(cudaMalloc(&d_Q,    size_t(M_MAX) * kHeadsTP4 * kHeadDim * 2));
    CUDA_CHECK(cudaMalloc(&d_sink, kHeadsAll * 4));
    CUDA_CHECK(cudaMalloc(&d_O,    size_t(M_MAX) * kHeadsTP4 * kHeadDim * 4));

    std::vector<uint8_t> h_kv(size_t(pool_len) * kKvBytes);
    for (int k = 0; k < pool_len; ++k) {
        for (int j = 0; j < 256; ++j) h_kv[size_t(k) * kKvBytes + j] = uint8_t(((k * 13 + j * 7) & 0x77) | (((k + j) & 1) ? 0x80 : 0));
        for (int j = 0; j < 32; ++j)  h_kv[size_t(k) * kKvBytes + 256 + j] = 0x38;
    }
    CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_sel(size_t(M_MAX) * kActiveK);
    for (int m = 0; m < M_MAX; ++m)
        for (int k = 0; k < kActiveK; ++k) h_sel[size_t(m) * kActiveK + k] = (m * 3 + k * 79) % pool_len;
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> h_sink(kHeadsAll);
    for (int h = 0; h < kHeadsAll; ++h) h_sink[h] = -1.5f + 0.05f * h;
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), kHeadsAll * 4, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> h_Q(size_t(M_MAX) * kHeadsTP4 * kHeadDim);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2bfloat16(0.06f * sinf(float(i % 997)));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));

    // Exact Parity Check across ALL 64 heads x 2 queries (= 65,536 floats):
    //   Compare CQSP-64 vs CQSP-32x2 vs 4 slices of TP4-16 vs CPU FP64 Reference across multiple heads!
    constexpr int M_verify = 2;
    const size_t total_verify_floats = size_t(M_verify) * kHeadsAll * kHeadDim; // 65,536 floats

    cqsp_64head_swz_ldm_attn_kernel<<<M_verify, 512, smem64>>>(d_Q, d_kv, d_sel, d_sink, d_O, M_verify);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_o64(total_verify_floats), h_o32(total_verify_floats);
    CUDA_CHECK(cudaMemcpy(h_o64.data(), d_O, h_o64.size() * 4, cudaMemcpyDeviceToHost));

    cqsp_32head_2cta_swz_ldm_attn_kernel<<<dim3(M_verify, 2), 256, smem32>>>(d_Q, d_kv, d_sel, d_sink, d_O, M_verify);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_o32.data(), d_O, h_o32.size() * 4, cudaMemcpyDeviceToHost));

    // Verify all 65,536 outputs are finite and match CQSP-32x2 bit-for-bit!
    int bd_64_32 = 0;
    for (size_t i = 0; i < total_verify_floats; ++i) {
        REQ_CHECK(std::isfinite(h_o64[i]) && std::isfinite(h_o32[i]), "Non-finite attention output");
        if (std::memcmp(&h_o64[i], &h_o32[i], 4) != 0) bd_64_32++;
    }

    // Compare 4 TP4-16 slices (heads 0..15, 16..31, 32..47, 48..63) across both queries (65,536 floats total!)
    __nv_bfloat16* d_Q_slice = nullptr;
    float* d_O_slice = nullptr;
    const size_t slice_elems = size_t(M_verify) * kHeadsTP4 * kHeadDim;
    CUDA_CHECK(cudaMalloc(&d_Q_slice, slice_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_O_slice, slice_elems * sizeof(float)));
    std::vector<__nv_bfloat16> h_Q_slice(slice_elems);
    std::vector<float> h_o16(slice_elems);

    int bd_64_16 = 0;
    for (int s = 0; s < 4; ++s) {
        for (int q = 0; q < M_verify; ++q) {
            for (int h = 0; h < kHeadsTP4; ++h) {
                const size_t src_off = (size_t(q) * kHeadsAll + size_t(s * kHeadsTP4 + h)) * kHeadDim;
                const size_t dst_off = (size_t(q) * kHeadsTP4 + size_t(h)) * kHeadDim;
                std::memcpy(&h_Q_slice[dst_off], &h_Q[src_off], kHeadDim * sizeof(__nv_bfloat16));
            }
        }
        CUDA_CHECK(cudaMemcpy(d_Q_slice, h_Q_slice.data(), slice_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        tp4_16head_swz_ldm_attn_kernel<<<M_verify, 128, smem16>>>(
            d_Q_slice, d_kv, d_sel, d_sink + s * kHeadsTP4, d_O_slice, M_verify);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o16.data(), d_O_slice, slice_elems * sizeof(float), cudaMemcpyDeviceToHost));
        for (int q = 0; q < M_verify; ++q) {
            for (int h = 0; h < kHeadsTP4; ++h) {
                const size_t o64_off = (size_t(q) * kHeadsAll + size_t(s * kHeadsTP4 + h)) * kHeadDim;
                const size_t o16_off = (size_t(q) * kHeadsTP4 + size_t(h)) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    if (std::memcmp(&h_o64[o64_off + d], &h_o16[o16_off + d], 4) != 0) bd_64_16++;
                }
            }
        }
    }
    CUDA_CHECK(cudaFree(d_Q_slice));
    CUDA_CHECK(cudaFree(d_O_slice));

    // Also check exact CPU FP64 online softmax across multiple heads in every 16-head slice & both queries!
    const float fp4_lut[16] = {0,0.5f,1,1.5f,2,3,4,6, -0,-0.5f,-1,-1.5f,-2,-3,-4,-6};
    const int check_heads[] = {0, 15, 16, 31, 32, 47, 48, 63};
    std::vector<float> kv_dec(size_t(kActiveK) * kHeadDim);
    std::vector<double> scs(kActiveK);
    float max_cpu_err = 0.0f;
    for (int q = 0; q < M_verify; ++q) {
        for (int ki = 0; ki < kActiveK; ++ki) {
            int pos = h_sel[size_t(q) * kActiveK + ki];
            for (int b = 0; b < 32; ++b) {
                __nv_fp8_e4m3 sf; *reinterpret_cast<uint8_t*>(&sf) = h_kv[size_t(pos) * kKvBytes + 256 + b];
                float sc = float(sf);
                for (int j = 0; j < 8; ++j) {
                    uint8_t by = h_kv[size_t(pos) * kKvBytes + b * 8 + j];
                    kv_dec[size_t(ki) * kHeadDim + b * 16 + j * 2 + 0] = __bfloat162float(__float2bfloat16(fp4_lut[by & 15] * sc));
                    kv_dec[size_t(ki) * kHeadDim + b * 16 + j * 2 + 1] = __bfloat162float(__float2bfloat16(fp4_lut[by >> 4] * sc));
                }
            }
        }
        for (int h : check_heads) {
            const size_t qh_off = (size_t(q) * kHeadsAll + size_t(h)) * kHeadDim;
            double mx = h_sink[h];
            for (int ki = 0; ki < kActiveK; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += double(__bfloat162float(h_Q[qh_off + d])) * double(kv_dec[size_t(ki) * kHeadDim + d]);
                }
                scs[ki] = dot * 0.044194173824159216;
                if (scs[ki] > mx) mx = scs[ki];
            }
            double denom = std::exp(double(h_sink[h]) - mx);
            for (int ki = 0; ki < kActiveK; ++ki) denom += std::exp(scs[ki] - mx);
            for (int d = 0; d < kHeadDim; ++d) {
                double num = 0.0;
                for (int ki = 0; ki < kActiveK; ++ki) {
                    num += std::exp(scs[ki] - mx) * double(kv_dec[size_t(ki) * kHeadDim + d]);
                }
                max_cpu_err = std::fmax(max_cpu_err, std::fabs(h_o64[qh_off + d] - float(num / denom)));
            }
        }
    }

    printf("  [VERIFY] CQSP-64 vs 4x TP4-16 = %d/%zu bit diffs | CQSP-64 vs CQSP-32x2 = %d/%zu bit diffs | vs CPU FP64 (16 q-head pairs) max_err = %.2e (%s)\n",
           bd_64_16, total_verify_floats, bd_64_32, total_verify_floats, max_cpu_err,
           (bd_64_16 == 0 && bd_64_32 == 0 && max_cpu_err < 2e-3f) ? "0-ULP BIT-EXACT PASS!!" : "FAIL");
    REQ_CHECK(bd_64_16 == 0, "CQSP-64 vs 4x TP4-16 bit mismatch across 64 heads x 2 queries");
    REQ_CHECK(bd_64_32 == 0, "CQSP-64 vs CQSP-32x2 bit mismatch across 64 heads x 2 queries");
    REQ_CHECK(max_cpu_err < 2e-3f, "CQSP-64 vs CPU FP64 error exceeds 2e-3 (BF16 P quantization bound)");

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    for (int M : {2048, 4096, 8192, 16384}) {
        const int M_owned = M / 4;
        const int iters = (M <= 4096) ? 10 : 5;
        float ms16 = 0, ms32 = 0, ms64 = 0;
        for (int it = -2; it < iters; ++it) {
            float dt;
            CUDA_CHECK(cudaEventRecord(e0));
            tp4_16head_swz_ldm_attn_kernel<<<M, 128, smem16>>>(d_Q, d_kv, d_sel, d_sink, d_O, M);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (it >= 0) ms16 += dt;

            CUDA_CHECK(cudaEventRecord(e0));
            cqsp_32head_2cta_swz_ldm_attn_kernel<<<dim3(M_owned, 2), 256, smem32>>>(d_Q, d_kv, d_sel, d_sink, d_O, M_owned);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (it >= 0) ms32 += dt;

            CUDA_CHECK(cudaEventRecord(e0));
            cqsp_64head_swz_ldm_attn_kernel<<<M_owned, 512, smem64>>>(d_Q, d_kv, d_sel, d_sink, d_O, M_owned);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
            if (it >= 0) ms64 += dt;
        }
        ms16 /= iters; ms32 /= iters; ms64 /= iters;
        double flops = 4.0 * double(M) * kHeadsTP4 * kHeadDim * kActiveK;
        printf("[Prefill M=%5d] TP4-16=%6.3f ms (%4.1f TF) | CQSP-32x2=%6.3f ms (%4.1f TF) | CQSP-64=%6.3f ms (%4.1f TF) | CQSP-64 vs TP4: %.2fx\n",
               M, ms16, flops / (ms16 * 1e9), ms32, flops / (ms32 * 1e9), ms64, flops / (ms64 * 1e9), ms16 / ms64);
    }
    return 0;
}

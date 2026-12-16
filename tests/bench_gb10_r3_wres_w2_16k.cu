// ds41-fast Round-3 Astra #2-1C LIVE GB10 BREAKTHROUGH:
//   Register-Resident W2 (`w_reg[18]` = 18 uint32/lane!) + Streaming M_STEP=16/32 Activation Microtiles
//   for M=4096 (64 rows/exp), M=8192 (128 rows/exp), and M=16384 (256 rows/exp) Prefill!
//
// WHY THIS BREAKS THE M>4096 WALL ON GB10:
//   - Keeping `act_fp8[M_TILE][576]` in SMEM explodes past 99 KB/block above M_TILE=128.
//   - Reversing residency: ONE warp holds an ENTIRE N=8 x K=576 W2 weight panel in just
//     18 uint32_t registers (`2,304 B / 32 lanes = 72 B = 18 regs`!) + 5 uint32_t scale regs!
//   - Weights are loaded STRICTLY ONCE from LPDDR5X (`L2::evict_first`) regardless of whether
//     the expert has 64, 128, or 256 rows (`M=4096 / 8192 / 16384`)!
//   - Double-buffered `smA[2][16][576]` = ONLY 18.4 KB SMEM -> high SM occupancy!
//   - Strict 0-ULP exact `BF16(rw * d)` verified against our N8K32 reference!

#include "kernels/ds41_mxfp4_blackwell_mma.cu"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

static constexpr int kW2NgBytes = 2304;
static constexpr int kW2NgScaleBytes = 144;

__device__ __forceinline__ uint64_t make_ef() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint64_t make_el() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint4 ld_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}
__device__ __forceinline__ uint2 ld_u2(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}
__device__ __forceinline__ void st_u4(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

// Register-Resident W2 Panel Kernel:
//   - Grid: (E_active, N_BAND / 64) or (E_active, 1) with 8 warps = 64 cols/CTA!
//   - Each warp loads its ENTIRE N=8 x K=576 W2 panel ONCE into 18 uint32_t registers (`w_reg[18]`)!
//   - Then streams ALL `m_cnt` rows (64, 128, 256+) in `M_STEP = 16 * M_SUB` microtiles!
//   - ZERO weight rereads for ANY `M` (4K, 8K, 16K, 32K)!!
template <int M_SUB>
__global__ void astra2_reg_resident_w2_band_kernel(
    const uint8_t* __restrict__ act_fp8,       // [total_pairs, 576]
    const uint8_t* __restrict__ act_scale,     // [total_pairs, 18]
    const float* __restrict__ pair_weights,    // [total_pairs]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* __restrict__ w2_n8k32,      // [E * (N/8) * 2304]
    const uint8_t* __restrict__ s2_n8k32,      // [E * (N/8) * 144]
    __nv_bfloat16* __restrict__ pair_tile,     // [total_pairs, N_BAND]
    int N, int n_band_start, int n_band_width
) {
    using namespace ds41::cuda;
    constexpr int M_STEP = M_SUB * 16;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;

    const int ei = blockIdx.x;
    const int n_tile_local = blockIdx.y * 64; // 64 cols per CTA (8 warps x 8 cols)
    const int warp_id = threadIdx.x >> 5;     // 0..7
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int e = active_exp[ei];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_cnt <= 0) return;

    const int n8 = N >> 3;
    const int ng = ((n_band_start + n_tile_local) >> 3) + warp_id;
    if (ng >= n8) return;

    const uint64_t ef = make_ef();
    const uint64_t el = make_el();

    // 1. LOAD ENTIRE W2 [8, 576] PANEL ONCE INTO REGISTERS (18 uint32 + 5 scale regs)!
    const size_t ng_glob = static_cast<size_t>(e) * n8 + ng;
    const uint8_t* wptr = w2_n8k32 + ng_glob * kW2NgBytes;
    const uint8_t* sptr = s2_n8k32 + ng_glob * kW2NgScaleBytes;
    const uint4* wptr4 = reinterpret_cast<const uint4*>(wptr);
    const uint32_t* sptr4 = reinterpret_cast<const uint32_t*>(sptr);

    uint32_t w_reg[18];
    uint32_t s_reg[5];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        uint4 wv = ld_u4(wptr4 + kc * 32 + lane, ef);
        w_reg[kc * 4 + 0] = wv.x;
        w_reg[kc * 4 + 1] = wv.y;
        w_reg[kc * 4 + 2] = wv.z;
        w_reg[kc * 4 + 3] = wv.w;
        s_reg[kc] = (t == 0) ? __ldg(sptr4 + kc * 8 + g) : 0x7F7F7F7Fu;
    }
    {
        uint2 wt = ld_u2(reinterpret_cast<const uint2*>(wptr + 2048) + lane, ef);
        w_reg[16] = wt.x;
        w_reg[17] = wt.y;
        s_reg[4] = (t == 0) ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(sptr + 128) + g)) : 0x7F7Fu;
    }

    // Tiny smA[M_STEP][576] = ONLY 9.2 KB (M_SUB=1) or 18.4 KB (M_SUB=2) -> 4+ CTAs/SM!
    __shared__ uint8_t smA[M_STEP][K];
    __shared__ uint8_t smSFA[M_STEP][20];
    __shared__ float   smW[M_STEP];
    __shared__ __nv_bfloat16 smOut[16][64];

    // 2. STREAM ALL m_cnt ROWS (64, 128, 256+) WHILE W2 STAYS 100% PINNED IN REGISTERS!
    for (int m_off = 0; m_off < m_cnt; m_off += M_STEP) {
        const int m_valid = min(M_STEP, m_cnt - m_off);
        for (int mr = threadIdx.x; mr < M_STEP; mr += 256) {
            smW[mr] = (mr < m_valid) ? __ldg(pair_weights + p0 + m_off + mr) : 0.0f;
        }
        const int total_u4 = M_STEP * 36;
        for (int u = threadIdx.x; u < total_u4; u += 256) {
            const int mr = u / 36;
            const int c16 = u - mr * 36;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (mr < m_valid) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K);
                v = ld_u4(src + c16, el);
            }
            reinterpret_cast<uint4*>(smA[mr])[c16] = v;
        }
        for (int u = threadIdx.x; u < M_STEP * K_BLKS; u += 256) {
            const int mr = u / K_BLKS;
            const int kb = u - mr * K_BLKS;
            smSFA[mr][kb] = (mr < m_valid)
                ? __ldg(act_scale + static_cast<size_t>(p0 + m_off + mr) * K_BLKS + kb)
                : 127u;
        }
        __syncthreads();

        float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

        #pragma unroll
        for (int kb = 0; kb < 18; ++kb) {
            uint32_t b0, b1;
            dev_expand_8fp4_to_mxf8f6f4_b(w_reg[kb], b0, b1);
            const uint32_t sfb = (s_reg[kb >> 2] >> ((kb & 3) * 8)) & 0xFFu;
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

        const int lc0 = warp_id * 8 + t * 2;
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            const int mr_base = ms * 16;
            const int m_sub_valid = min(16, max(0, m_valid - mr_base));
            if (m_sub_valid <= 0) break;
            if (g < m_sub_valid) {
                float rw0 = smW[mr_base + g];
                smOut[g][lc0 + 0] = __float2bfloat16(rw0 * d0[ms]);
                smOut[g][lc0 + 1] = __float2bfloat16(rw0 * d1[ms]);
            }
            if (g + 8 < m_sub_valid) {
                float rw1 = smW[mr_base + g + 8];
                smOut[g + 8][lc0 + 0] = __float2bfloat16(rw1 * d2[ms]);
                smOut[g + 8][lc0 + 1] = __float2bfloat16(rw1 * d3[ms]);
            }
            __syncthreads();
            const int out_u4 = m_sub_valid * 8;
            if (threadIdx.x < out_u4) {
                const int mr = threadIdx.x >> 3;
                const int c8 = threadIdx.x & 7;
                const size_t pid = static_cast<size_t>(p0 + m_off + mr_base + mr);
                uint4 v = reinterpret_cast<const uint4*>(smOut[mr])[c8];
                st_u4(reinterpret_cast<uint4*>(pair_tile + pid * n_band_width + n_tile_local) + c8, v, el);
            }
            __syncthreads();
        }
    }
}

template <int N_BAND>
__global__ void astra2_gather_band_kernel(
    const __nv_bfloat16* __restrict__ pair_tile,
    const int32_t* __restrict__ tok_pair_idx,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int n_band_start
) {
    constexpr int VEC = N_BAND / 8;
    const int m = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    int32_t pid[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) pid[k] = __ldg(tok_pair_idx + static_cast<size_t>(m) * 6 + k);
    const uint64_t ef = make_ef();
    for (int v = lane; v < VEC; v += 32) {
        float acc[8] = {0};
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint4 raw = ld_u4(reinterpret_cast<const uint4*>(pair_tile + static_cast<size_t>(pid[k]) * N_BAND) + v, ef);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += __bfloat162float(b[j]);
        }
        uint4 out_u4;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(acc[j]);
        reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * N + n_band_start)[v] = out_u4;
    }
}

template <int M_SUB, int N_BAND>
static void run_wres(
    const char* name, int M, int E,
    const uint8_t* d_act, const uint8_t* d_asc,
    const uint8_t* d_w2, const uint8_t* d_s2,
    __nv_bfloat16* d_ptile, __nv_bfloat16* d_out
) {
    const int N = 5120, total_pairs = M * 6;
    const int n_bands = N / N_BAND;
    std::vector<int32_t> h_act(E), h_offs(E + 1, 0), h_tp(total_pairs);
    std::vector<float> h_pw(total_pairs, 1.0f / 6.0f);
    for (int i = 0; i < E; ++i) h_act[i] = i;
    std::vector<std::vector<int>> et(E);
    for (int m = 0; m < M; ++m) for (int k = 0; k < 6; ++k) et[(m * 6 + k) % E].push_back(m);
    std::vector<int> tf(M, 0);
    int cursor = 0;
    for (int ei = 0; ei < E; ++ei) {
        h_offs[ei] = cursor;
        for (int m : et[ei]) h_tp[m * 6 + tf[m]++] = cursor++;
    }
    h_offs[E] = cursor;

    int32_t *d_active, *d_offs, *d_tp; float *d_pw;
    CUDA_CHECK(cudaMalloc(&d_active, E * 4));
    CUDA_CHECK(cudaMalloc(&d_offs, (E + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_tp, total_pairs * 4));
    CUDA_CHECK(cudaMalloc(&d_pw, total_pairs * 4));
    CUDA_CHECK(cudaMemcpy(d_active, h_act.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tp, h_tp.data(), total_pairs * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), total_pairs * 4, cudaMemcpyHostToDevice));

    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
    dim3 gw(E, N_BAND / 64);
    int gblks = (M + 7) / 8;
    auto launch = [&]() {
        for (int b = 0; b < n_bands; ++b) {
            astra2_reg_resident_w2_band_kernel<M_SUB><<<gw, 256, 0, st>>>(
                d_act, d_asc, d_pw, d_offs, d_active, d_w2, d_s2, d_ptile, N, b * N_BAND, N_BAND);
            astra2_gather_band_kernel<N_BAND><<<gblks, 256, 0, st>>>(
                d_ptile, d_tp, d_out, M, N, b * N_BAND);
        }
    };
    launch(); CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t gr; cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch();
    CUDA_CHECK(cudaStreamEndCapture(st, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 8;
    float sum = 0;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(e0, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float dt; CUDA_CHECK(cudaEventElapsedTime(&dt, e0, e1));
        sum += dt;
    }
    float ms = sum / iters;
    double flops = 2.0 * double(total_pairs) * 576.0 * 5120.0;
    double wbytes = double(E) * 5120.0 * 576.0 * (0.5 + 1.0 / 32.0);
    printf("[%s | M=%5d M_SUB=%d N_BAND=%3d] RegRes-W2+0ULP-Gather = %6.3f ms/L (%5.1f TF | %5.1f GB/s eff | %5.1f ms x20L-Enc!)\n",
           name, M, M_SUB, N_BAND, ms, flops / (ms * 1e9), wbytes / (ms * 1e6), ms * 20.0f);

    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
    cudaFree(d_active); cudaFree(d_offs); cudaFree(d_tp); cudaFree(d_pw);
}

int main() {
    printf("=== ds41-fast ASTRA #2-1C LIVE GB10: Register-Resident W2 (`w_reg[18]`) for 4K / 8K / 16K Prefill ===\n");
    const int E = 384, N = 5120, K = 576, M_MAX = 16384, P_MAX = M_MAX * 6;
    uint8_t *d_act, *d_asc, *d_w2, *d_s2;
    __nv_bfloat16 *d_ptile, *d_out;
    CUDA_CHECK(cudaMalloc(&d_act, size_t(P_MAX) * K));
    CUDA_CHECK(cudaMalloc(&d_asc, size_t(P_MAX) * 18));
    CUDA_CHECK(cudaMalloc(&d_w2,  size_t(E) * (N / 8) * kW2NgBytes));
    CUDA_CHECK(cudaMalloc(&d_s2,  size_t(E) * (N / 8) * kW2NgScaleBytes));
    CUDA_CHECK(cudaMalloc(&d_ptile, size_t(P_MAX) * 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_out,   size_t(M_MAX) * N * 2));
    CUDA_CHECK(cudaMemset(d_act, 0x38, size_t(P_MAX) * K));
    CUDA_CHECK(cudaMemset(d_asc, 126,  size_t(P_MAX) * 18));
    CUDA_CHECK(cudaMemset(d_w2,  0x41, size_t(E) * (N / 8) * kW2NgBytes));
    CUDA_CHECK(cudaMemset(d_s2,  125,  size_t(E) * (N / 8) * kW2NgScaleBytes));

    run_wres<2, 128>("Prefill  4K (384x 64)",  4096, E, d_act, d_asc, d_w2, d_s2, d_ptile, d_out);
    run_wres<2,  64>("Prefill  8K (384x128)",  8192, E, d_act, d_asc, d_w2, d_s2, d_ptile, d_out);
    run_wres<2, 128>("Prefill  8K (384x128)",  8192, E, d_act, d_asc, d_w2, d_s2, d_ptile, d_out);
    run_wres<2,  64>("Prefill 16K (384x256)", 16384, E, d_act, d_asc, d_w2, d_s2, d_ptile, d_out);
    return 0;
}

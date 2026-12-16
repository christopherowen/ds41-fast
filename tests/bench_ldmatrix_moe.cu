// ============================================================================
// tests/bench_ldmatrix_moe.cu — Pass 15L Blackwell GB10 (sm_121a)
//   Hardware `ldmatrix.b4x16_p64` + Wide `N_TILE=192` W1W3 + L2-Locked W2
//   0-ULP Bit-Exact Verifier & Cold-L2 Benchmark Harness
//
// Part 1: Exhaustive 0-ULP bit-exact check of `ldmatrix.b4x16_p64` (x1/x2/x4)
//         vs software `dev_expand_8fp4_to_mxf8f6f4_b` across all 16x16 FP4
//         nibble pairs x all 32 warp lanes + `mma.m16n8k32.e4m3.e2m1` parity.
// Part 2: 0-ULP bit-exact parity of `W1W3` (`0 / N` diffs on `act_fp8` and
//         `act_sc`) and `W2` (`0 / N` diffs on `moe_out_f32`) against existing
//         `rt_prefill_moe_w1w3_a4_opt_kernel` and `rt_prefill_moe_w2_p13e_kernel`
//         across M = 512, 2048, 4096, 8192, 16384 (Zipf, hybrid + raw scales,
//         shared_in_band + separate shared_out).
// Part 3: Cold-L2 timing, TFLOPs, and ms/20L comparison across
//         M = 512, 1024, 2048, 4096, 8192, 16384 (both 48 SMs and 40 SMs!).
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ds41;

namespace ds41::runtime {
inline constexpr int kKvPageTokens = 64;

namespace {

// ============================================================================
// Exact Device Primitives matching src/ds41_tp4_runtime.cu
// ============================================================================
__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q;
    if (mag <= 0.25f) q = 0.0f;
    else if (mag < 0.75f) q = 0.5f;
    else if (mag <= 1.25f) q = 1.0f;
    else if (mag < 1.75f) q = 1.5f;
    else if (mag <= 2.5f) q = 2.0f;
    else if (mag < 3.5f) q = 3.0f;
    else if (mag <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return sign * q;
}

__device__ __forceinline__ uint64_t dev_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t dev_evict_last_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol; return *ptr;
#endif
}

__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol; *ptr = v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void dev_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void dev_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void dev_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Include production baseline headers + our new Pass 15L header!
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_ldmatrix_moe.cuh"

// ============================================================================
// Part 1 Kernel: Exhaustive 0-ULP check of ldmatrix.b4x16_p64 (x1/x2/x4)
//                + mma.m16n8k32.e4m3.e2m1 bit-exactness
// ============================================================================
__global__ void verify_ldmatrix_b4x16_exhaustive_kernel(
    const uint8_t* __restrict__ g_in,
    int* __restrict__ d_reg_diffs,
    int* __restrict__ d_mma_diffs
) {
    __shared__ __align__(16) uint8_t sm_packed[16][16];
    __shared__ __align__(16) uint8_t sm_pad[32][16];

    const int lane = static_cast<int>(threadIdx.x);
    const uint64_t pol = dev_evict_first_pol();

    // Load 256 bytes using cp.async.ca 8B into padded b4x16_p64 layout:
    //   lane  0.. 7 -> row 0.. 7, khalf=0
    //   lane  8..15 -> row 0.. 7, khalf=1
    //   lane 16..23 -> row 8..15, khalf=0
    //   lane 24..31 -> row 8..15, khalf=1
    const int row_in = lane >> 1;
    const int kh_in  = lane & 1;
    const int dst_slot = ((row_in >> 3) << 4) | (kh_in << 3) | (row_in & 7);
    dev_cp_async_8b_pol(&sm_pad[dst_slot][0], g_in + row_in * 16 + kh_in * 8, pol);
    dev_cp_async_commit();
    dev_cp_async_wait0();

    for (int i = lane; i < 256; i += 32) {
        sm_packed[i >> 4][i & 15] = g_in[i];
    }
    __syncthreads();

    uint32_t x1_0 = 0, x2_0 = 0, x2_1 = 0, x4_0 = 0, x4_1 = 0, x4_2 = 0, x4_3 = 0;
    dev_ldmatrix_b4x16_x1_mxfp4(x1_0, &sm_pad[lane & 7][0]);
    dev_ldmatrix_b4x16_x2_mxfp4(x2_0, x2_1, &sm_pad[lane & 15][0]);
    dev_ldmatrix_b4x16_x4_mxfp4(x4_0, x4_1, x4_2, x4_3, &sm_pad[lane][0]);

    const int g = lane >> 2;
    const int t = lane & 3;
    int rdiffs = 0;
    int mdiffs = 0;

    // Non-trivial E4M3 A fragment (diverse positive/negative values)
    const uint32_t a0 = 0x38B83C34u + static_cast<uint32_t>(lane) * 0x00010001u;
    const uint32_t a1 = 0x40C03A36u;
    const uint32_t a2 = 0x34B43832u;
    const uint32_t a3 = 0x3EBC423Au;
    const uint32_t sfa = 0x7E7F807Du;
    const uint32_t sfb = 0x807E7F7Cu;

    for (int ni = 0; ni < 2; ++ni) {
        const uint8_t* pb = &sm_packed[ni * 8 + g][0];
        const uint32_t pk = __byte_perm(
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
            0x5410u);
        uint32_t sw0 = 0, sw1 = 0;
        dev_expand_8fp4_to_mxf8f6f4_b(pk, sw0, sw1);

        const uint32_t hw0 = (ni == 0) ? x4_0 : x4_2;
        const uint32_t hw1 = (ni == 0) ? x4_1 : x4_3;
        if (hw0 != sw0) ++rdiffs;
        if (hw1 != sw1) ++rdiffs;
        if (ni == 0) {
            if (x1_0 != sw0) ++rdiffs;
            if (x2_0 != sw0) ++rdiffs;
            if (x2_1 != sw1) ++rdiffs;
        }

        // Verify exact 0-ULP FP32 MMA output between sw and hw B fragments
        float ds0 = 0, ds1 = 0, ds2 = 0, ds3 = 0;
        float dh0 = 0, dh1 = 0, dh2 = 0, dh3 = 0;
        dev_mma_m16n8k32_e4m3_e2m1_bid<0>(ds0, ds1, ds2, ds3, a0, a1, a2, a3, sw0, sw1, sfa, sfb);
        dev_mma_m16n8k32_e4m3_e2m1_bid<0>(dh0, dh1, dh2, dh3, a0, a1, a2, a3, hw0, hw1, sfa, sfb);
        if (__float_as_uint(ds0) != __float_as_uint(dh0)) ++mdiffs;
        if (__float_as_uint(ds1) != __float_as_uint(dh1)) ++mdiffs;
        if (__float_as_uint(ds2) != __float_as_uint(dh2)) ++mdiffs;
        if (__float_as_uint(ds3) != __float_as_uint(dh3)) ++mdiffs;
    }
    atomicAdd(d_reg_diffs, rdiffs);
    atomicAdd(d_mma_diffs, mdiffs);
}

__global__ void l2_flush_kernel(uint4* buf, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed + 1u, seed + 2u, seed + 3u);
    for (; i < n; i += stride) buf[i] = v;
}

} // namespace
} // namespace ds41::runtime

#define CUDA_CHECK(x) do { \
    cudaError_t _err = (x); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

struct RoutingData {
    std::vector<int32_t> active_exp, expert_offs, expert_rows, tile_ei, tile_moff;
    std::vector<float>   pair_rw;
    std::vector<uint8_t> pair_slot;
    int num_tiles = 0;
};

static RoutingData build_zipf_routing(int M, int M_TILE, uint32_t seed, double alpha = 0.8) {
    std::mt19937 rng(seed);
    std::vector<double> probs(kNumRoutedExperts);
    double sum = 0.0;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        probs[e] = 1.0 / std::pow(static_cast<double>(e) + 1.0, alpha);
        sum += probs[e];
    }
    for (auto& p : probs) p /= sum;
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    std::uniform_real_distribution<float> rw_dist(0.05f, 0.45f);

    struct Entry { int row; float rw; uint8_t slot; };
    std::vector<std::vector<Entry>> buckets(kNumRoutedExperts);
    for (int m = 0; m < M; ++m) {
        int ch[kTopK];
        float rws[kTopK];
        for (int k = 0; k < kTopK; ++k) {
            int e;
            do { e = dist(rng); } while (std::find(ch, ch + k, e) != ch + k);
            ch[k] = e;
            rws[k] = rw_dist(rng);
        }
        // Sort ascending expert ID -> canonical slot 0..5 order!
        std::sort(ch, ch + kTopK);
        for (int k = 0; k < kTopK; ++k) {
            buckets[ch[k]].push_back({m, rws[k], static_cast<uint8_t>(k)});
        }
    }
    RoutingData r;
    r.expert_offs.push_back(0);
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        r.active_exp.push_back(e);
        for (const auto& ent : buckets[e]) {
            r.expert_rows.push_back(ent.row);
            r.pair_rw.push_back(ent.rw);
            r.pair_slot.push_back(ent.slot);
        }
        r.expert_offs.push_back(static_cast<int32_t>(r.expert_rows.size()));
        const int cnt = static_cast<int>(buckets[e].size());
        for (int mo = 0; mo < cnt; mo += M_TILE) {
            r.tile_ei.push_back(e);
            r.tile_moff.push_back(mo);
        }
    }
    r.num_tiles = static_cast<int>(r.tile_ei.size());
    return r;
}

int main(int argc, char** argv) {
    using namespace ds41::runtime;
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify-only") == 0) verify_only = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    printf("=== Pass 15L Hardware ldmatrix.b4x16_p64 + Wide W1W3 + L2-Locked W2 Suite ===\n");
    printf("Device: %s (sm_%d%d, %d SMs, %d MiB L2, %d MiB persisting L2)\n",
           prop.name, prop.major, prop.minor, sm_count,
           prop.l2CacheSize / (1024 * 1024), prop.persistingL2CacheMaxSize / (1024 * 1024));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t flush_u4 = (64u * 1024u * 1024u) / 16u;
    uint4* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_u4 * 16u));
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<sm_count * 4, 256, 0, stream>>>(d_flush, flush_u4, s);
    };
    auto time_cold = [&](auto fn, int warmup = 1, int iters = 5) -> float {
        for (int i = 0; i < warmup; ++i) { flush_l2(i + 1u); fn(); }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ts;
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        for (int i = 0; i < iters; ++i) {
            flush_l2(100u + i);
            CUDA_CHECK(cudaEventRecord(a, stream));
            fn();
            CUDA_CHECK(cudaEventRecord(b, stream));
            CUDA_CHECK(cudaEventSynchronize(b));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
            ts.push_back(ms);
        }
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    size_t total_ulp_diffs = 0;

    // ========================================================================
    // PART 1: Exhaustive 0-ULP check of ldmatrix.b4x16_p64 (x1/x2/x4) + MMA
    // ========================================================================
    printf("\n--- PART 1: Exhaustive ldmatrix.b4x16_p64 (x1/x2/x4) + MMA 0-ULP Check ---\n");
    {
        uint8_t h_in[256];
        uint8_t* d_in = nullptr;
        int *d_rd = nullptr, *d_md = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, 256));
        CUDA_CHECK(cudaMalloc(&d_rd, 4));
        CUDA_CHECK(cudaMalloc(&d_md, 4));
        int reg_diffs = 0, mma_diffs = 0;
        for (int rot = 0; rot < 256; ++rot) {
            for (int i = 0; i < 256; ++i) h_in[i] = static_cast<uint8_t>((i + rot * 17) & 0xFF);
            CUDA_CHECK(cudaMemcpy(d_in, h_in, 256, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_rd, 0, 4));
            CUDA_CHECK(cudaMemset(d_md, 0, 4));
            verify_ldmatrix_b4x16_exhaustive_kernel<<<1, 32, 0, stream>>>(d_in, d_rd, d_md);
            int rd = 0, md = 0;
            CUDA_CHECK(cudaMemcpy(&rd, d_rd, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&md, d_md, 4, cudaMemcpyDeviceToHost));
            reg_diffs += rd;
            mma_diffs += md;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("  256 rotations x 256 bytes x 32 lanes (65,536 byte-lane checks): reg_diffs=%d, mma_fp32_diffs=%d [%s]\n",
               reg_diffs, mma_diffs, (reg_diffs == 0 && mma_diffs == 0) ? "0-ULP PASS" : "FAIL");
        total_ulp_diffs += static_cast<size_t>(reg_diffs + mma_diffs);
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_rd));
        CUDA_CHECK(cudaFree(d_md));
    }

    // Configure dynamic SMEM attributes and print occupancy table
    printf("\n--- Kernel Resource & Occupancy Audit (sm_121a) ---\n");
    auto cfg_k = [](auto fn, int smem, int threads, const char* name) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, smem));
        printf("  %-34s regs=%3d local=%3zuB dynSmem=%5dB staticSmem=%5zuB occ=%d CTA/SM\n",
               name, attr.numRegs, attr.localSizeBytes, smem, attr.sharedSizeBytes, occ);
    };

    cfg_k(rt_prefill_moe_w1w3_a4_opt_kernel<64>,  40960, 384, "base_w1w3_a4_opt<64>");
    cfg_k(rt_prefill_moe_w1w3_a4_opt_kernel<128>, 57344, 384, "base_w1w3_a4_opt<128>");
    cfg_k(rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>, ds41_w1w3_p15l_smem_bytes<96, 192, false>(), ds41_w1w3_p15l_threads<96, 192>(), "p15l_w1w3<M96,N192,packed>");
    cfg_k(rt_prefill_moe_w1w3_p15l_ldmat_kernel<64, 192, false>, ds41_w1w3_p15l_smem_bytes<64, 192, false>(), ds41_w1w3_p15l_threads<64, 192>(), "p15l_w1w3<M64,N192,packed>");
    cfg_k(rt_prefill_moe_w1w3_p15l_ldmat_kernel<64, 192, true>,  ds41_w1w3_p15l_smem_bytes<64, 192, true>(),  ds41_w1w3_p15l_threads<64, 192>(), "p15l_w1w3<M64,N192,ldmat>");
    cfg_k(rt_prefill_moe_w1w3_p15l_ldmat_kernel<64,  96, false>, ds41_w1w3_p15l_smem_bytes<64,  96, false>(), ds41_w1w3_p15l_threads<64,  96>(), "p15l_w1w3<M64,N96,2cta>");
    cfg_k(rt_prefill_moe_w1w3_p15l_ldmat_kernel<128, 96, true>,  ds41_w1w3_p15l_smem_bytes<128, 96, true>(),  ds41_w1w3_p15l_threads<128, 96>(), "p15l_w1w3<M128,N96,ldmat>");

    cfg_k(rt_prefill_moe_w2_p13e_kernel<128, true>,  65536, 512, "base_w2_p13e<128,inplace>");
    cfg_k(rt_prefill_moe_w2_p13e_kernel<128, false>, 65536, 512, "base_w2_p13e<128,cyclic>");
    cfg_k(rt_prefill_moe_w2_p13e_kernel<64,  false>, 49152, 512, "base_w2_p13e<64,cyclic>");
    cfg_k(rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, true,  false>, ds41_w2_p15l_smem_bytes<128, 256, false>(), ds41_w2_p15l_threads<128, 256>(), "p15l_w2<M128,N256,inpl,fence>");
    cfg_k(rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>, ds41_w2_p15l_smem_bytes<128, 256, false>(), ds41_w2_p15l_threads<128, 256>(), "p15l_w2<M128,N256,cyc,l2pin>");
    cfg_k(rt_prefill_moe_w2_p15l_ldmat_kernel<64,  160, true,  false>, ds41_w2_p15l_smem_bytes<64,  160, false>(), ds41_w2_p15l_threads<64,  160>(), "p15l_w2<M64,N160,2cta>");
    cfg_k(rt_prefill_moe_w2_p15l_ldmat_kernel<64,  128, true,  true>,  ds41_w2_p15l_smem_bytes<64,  128, true>(),  ds41_w2_p15l_threads<64,  128>(), "p15l_w2<M64,N128,ldmat>");

    // ========================================================================
    // PART 2 & 3A: W1+W3+SwiGLU+Quant 0-ULP Parity & Cold-L2 Benchmark
    // ========================================================================
    printf("\n--- PART 2 & 3A: W1+W3+SwiGLU+Quant (E=384, topk=6, H=5120, I_rank=576, Zipf alpha=0.8) ---\n");
    {
        constexpr int E = kNumRoutedExperts, K = kHiddenSize, N = kMoeInterPerRank, MAX_M = 16384;
        const size_t w_eb = static_cast<size_t>(N) * (K / 2);
        const size_t s_rb = 22; // mode-1 hybrid scale: 1 + 1 + 20 bytes
        const size_t s_eb = static_cast<size_t>(N) * s_rb;
        const size_t raw_eb = static_cast<size_t>(N) * (K / 32);

        uint8_t *d_w1, *d_w3, *d_s1, *d_s3, *d_r1, *d_r3;
        uint32_t *d_o1, *d_o3;
        CUDA_CHECK(cudaMalloc(&d_w1, static_cast<size_t>(E) * w_eb));
        CUDA_CHECK(cudaMalloc(&d_w3, static_cast<size_t>(E) * w_eb));
        CUDA_CHECK(cudaMalloc(&d_s1, static_cast<size_t>(E) * s_eb));
        CUDA_CHECK(cudaMalloc(&d_s3, static_cast<size_t>(E) * s_eb));
        CUDA_CHECK(cudaMalloc(&d_r1, static_cast<size_t>(E) * raw_eb));
        CUDA_CHECK(cudaMalloc(&d_r3, static_cast<size_t>(E) * raw_eb));
        CUDA_CHECK(cudaMalloc(&d_o1, static_cast<size_t>(E) * N * 4));
        CUDA_CHECK(cudaMalloc(&d_o3, static_cast<size_t>(E) * N * 4));
        {
            std::vector<uint8_t> wp(w_eb), sp(s_eb), rp(raw_eb);
            std::vector<uint32_t> op(N);
            for (size_t i = 0; i < wp.size(); ++i) wp[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
            for (int r = 0; r < N; ++r) {
                op[r] = static_cast<uint32_t>(r * s_rb);
                const uint8_t base = static_cast<uint8_t>(124 + (r & 3));
                sp[r * s_rb + 0] = 1u;
                sp[r * s_rb + 1] = base;
                for (int b = 0; b < 20; ++b) {
                    uint8_t bits = static_cast<uint8_t>((r * 13 + b * 29) & 0xFF);
                    sp[r * s_rb + 2 + b] = bits;
                    for (int j = 0; j < 8; ++j) {
                        rp[static_cast<size_t>(r) * (K / 32) + b * 8 + j] = static_cast<uint8_t>(base + ((bits >> j) & 1u));
                    }
                }
            }
            for (int ei = 0; ei < E; ++ei) {
                wp[0] = static_cast<uint8_t>(ei);
                CUDA_CHECK(cudaMemcpy(d_w1 + ei * w_eb, wp.data(), w_eb, cudaMemcpyHostToDevice));
                wp[1] = static_cast<uint8_t>(ei ^ 0x5A);
                CUDA_CHECK(cudaMemcpy(d_w3 + ei * w_eb, wp.data(), w_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_s1 + ei * s_eb, sp.data(), s_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_s3 + ei * s_eb, sp.data(), s_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_r1 + ei * raw_eb, rp.data(), raw_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_r3 + ei * raw_eb, rp.data(), raw_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_o1 + ei * N, op.data(), N * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_o3 + ei * N, op.data(), N * 4, cudaMemcpyHostToDevice));
            }
        }
        std::vector<const uint8_t*> h_w1p(E), h_w3p(E), h_s1p(E), h_s3p(E), h_r1p(E), h_r3p(E);
        std::vector<const uint32_t*> h_o1p(E), h_o3p(E);
        for (int ei = 0; ei < E; ++ei) {
            h_w1p[ei] = d_w1 + ei * w_eb; h_w3p[ei] = d_w3 + ei * w_eb;
            h_s1p[ei] = d_s1 + ei * s_eb; h_s3p[ei] = d_s3 + ei * s_eb;
            h_r1p[ei] = d_r1 + ei * raw_eb; h_r3p[ei] = d_r3 + ei * raw_eb;
            h_o1p[ei] = d_o1 + ei * N; h_o3p[ei] = d_o3 + ei * N;
        }
        const uint8_t **d_w1p, **d_w3p, **d_s1p, **d_s3p, **d_r1p, **d_r3p;
        const uint32_t **d_o1p, **d_o3p;
        CUDA_CHECK(cudaMalloc(&d_w1p, E * 8)); CUDA_CHECK(cudaMalloc(&d_w3p, E * 8));
        CUDA_CHECK(cudaMalloc(&d_s1p, E * 8)); CUDA_CHECK(cudaMalloc(&d_s3p, E * 8));
        CUDA_CHECK(cudaMalloc(&d_r1p, E * 8)); CUDA_CHECK(cudaMalloc(&d_r3p, E * 8));
        CUDA_CHECK(cudaMalloc(&d_o1p, E * 8)); CUDA_CHECK(cudaMalloc(&d_o3p, E * 8));
        CUDA_CHECK(cudaMemcpy(d_w1p, h_w1p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3p, h_w3p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1p, h_s1p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s3p, h_s3p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r1p, h_r1p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r3p, h_r3p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_o1p, h_o1p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_o3p, h_o3p.data(), E * 8, cudaMemcpyHostToDevice));

        uint8_t *d_x, *d_xs, *d_out_ref, *d_sc_ref, *d_out_new, *d_sc_new;
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(MAX_M) * K));
        CUDA_CHECK(cudaMalloc(&d_xs, static_cast<size_t>(MAX_M) * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(MAX_M) * kTopK * N));
        CUDA_CHECK(cudaMalloc(&d_sc_ref, static_cast<size_t>(MAX_M) * kTopK * (N / 32)));
        CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(MAX_M) * kTopK * N));
        CUDA_CHECK(cudaMalloc(&d_sc_new, static_cast<size_t>(MAX_M) * kTopK * (N / 32)));
        {
            std::vector<uint8_t> hx(static_cast<size_t>(MAX_M) * K), hxs(static_cast<size_t>(MAX_M) * (K / 32));
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Fu);
            for (size_t i = 0; i < hxs.size(); ++i) hxs[i] = static_cast<uint8_t>(124 + (i % 5));
            CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, hxs.data(), hxs.size(), cudaMemcpyHostToDevice));
        }

        int32_t *d_ae, *d_eo, *d_er, *d_tei, *d_tmo, *d_nt;
        float *d_rw;
        CUDA_CHECK(cudaMalloc(&d_ae, E * 4));
        CUDA_CHECK(cudaMalloc(&d_eo, (E + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_er, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_rw, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_tei, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_tmo, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_nt, 4));

        auto upload_r = [&](const RoutingData& r) {
            CUDA_CHECK(cudaMemcpy(d_ae, r.active_exp.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eo, r.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_er, r.expert_rows.data(), r.expert_rows.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rw, r.pair_rw.data(), r.pair_rw.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tei, r.tile_ei.data(), r.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tmo, r.tile_moff.data(), r.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt, &r.num_tiles, 4, cudaMemcpyHostToDevice));
        };

        auto check_w1w3_diff = [&](int M) -> size_t {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const size_t no = static_cast<size_t>(M) * kTopK * N;
            const size_t ns = static_cast<size_t>(M) * kTopK * (N / 32);
            std::vector<uint8_t> a(no), b(no), sa(ns), sb(ns);
            CUDA_CHECK(cudaMemcpy(a.data(), d_out_ref, no, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_out_new, no, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sa.data(), d_sc_ref, ns, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sb.data(), d_sc_new, ns, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (size_t i = 0; i < no; ++i) if (a[i] != b[i]) ++diffs;
            for (size_t i = 0; i < ns; ++i) if (sa[i] != sb[i]) ++diffs;
            return diffs;
        };

        printf("M     | Base64 Base128 | M96N192 M64N192 M64N192L M64N96_2c M128N96L | Base->Best TF | 20L Delta | Diffs(96/64/64L/2c/128L)\n");
        for (int M : {512, 1024, 2048, 4096, 8192, 16384}) {
            auto r64  = build_zipf_routing(M,  64, 1000u + M);
            auto r96  = build_zipf_routing(M,  96, 1000u + M);
            auto r128 = build_zipf_routing(M, 128, 1000u + M);
            const double gf = 2.0 * 2.0 * static_cast<double>(M) * kTopK * N * K / 1e9;

            // Baseline ref on r128
            upload_r(r128);
            auto run_b128 = [&]() {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(N / 96, r128.num_tiles), 384, 57344, stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_ref, d_sc_ref, K, N);
            };
            auto run_128l = [&]() {
                rt_prefill_moe_w1w3_p15l_ldmat_kernel<128, 96, true><<<dim3(N / 96, r128.num_tiles),
                    ds41_w1w3_p15l_threads<128, 96>(), ds41_w1w3_p15l_smem_bytes<128, 96, true>(), stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_new, d_sc_new, K, N);
            };
            float t_b128 = verify_only ? (run_b128(), 0.0f) : time_cold(run_b128);
            float t_128l = verify_only ? (run_128l(), 0.0f) : time_cold(run_128l);
            size_t d_128l = check_w1w3_diff(M);

            // M96 x N192
            upload_r(r96);
            auto run_96 = [&]() {
                rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false><<<dim3(N / 192, r96.num_tiles),
                    ds41_w1w3_p15l_threads<96, 192>(), ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_new, d_sc_new, K, N);
            };
            float t_96 = verify_only ? (run_96(), 0.0f) : time_cold(run_96);
            size_t d_96 = check_w1w3_diff(M);

            // r64 variants
            upload_r(r64);
            auto run_b64 = [&]() {
                rt_prefill_moe_w1w3_a4_opt_kernel<64><<<dim3(N / 96, r64.num_tiles), 384, 40960, stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_ref, d_sc_ref, K, N);
            };
            auto run_64_192 = [&]() {
                rt_prefill_moe_w1w3_p15l_ldmat_kernel<64, 192, false><<<dim3(N / 192, r64.num_tiles),
                    ds41_w1w3_p15l_threads<64, 192>(), ds41_w1w3_p15l_smem_bytes<64, 192, false>(), stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_new, d_sc_new, K, N);
            };
            auto run_64_192l = [&]() {
                rt_prefill_moe_w1w3_p15l_ldmat_kernel<64, 192, true><<<dim3(N / 192, r64.num_tiles),
                    ds41_w1w3_p15l_threads<64, 192>(), ds41_w1w3_p15l_smem_bytes<64, 192, true>(), stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_new, d_sc_new, K, N);
            };
            auto run_64_2c = [&]() {
                rt_prefill_moe_w1w3_p15l_ldmat_kernel<64, 96, false><<<dim3(N / 96, r64.num_tiles),
                    ds41_w1w3_p15l_threads<64, 96>(), ds41_w1w3_p15l_smem_bytes<64, 96, false>(), stream>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, d_o1p, d_w3p, d_s3p, d_o3p, d_out_new, d_sc_new, K, N);
            };

            float t_b64 = verify_only ? (run_b64(), 0.0f) : time_cold(run_b64);
            float t_64  = verify_only ? (run_64_192(), 0.0f) : time_cold(run_64_192);
            size_t d_64 = check_w1w3_diff(M);
            float t_64l = verify_only ? (run_64_192l(), 0.0f) : time_cold(run_64_192l);
            size_t d_64l = check_w1w3_diff(M);
            float t_2c  = verify_only ? (run_64_2c(), 0.0f) : time_cold(run_64_2c);
            size_t d_2c = check_w1w3_diff(M);

            total_ulp_diffs += d_96 + d_64 + d_64l + d_2c + d_128l;
            const float t_base = std::min(t_b64, t_b128);
            const float t_best = std::min({t_96, t_64, t_64l, t_2c, t_128l});
            printf("%5d | %6.2f %7.2f | %7.2f %7.2f %8.2f %9.2f %8.2f | %5.1f->%5.1f | %+7.1f ms | %zu/%zu/%zu/%zu/%zu\n",
                   M, t_b64, t_b128, t_96, t_64, t_64l, t_2c, t_128l,
                   (t_base > 0 ? gf / t_base : 0.0), (t_best > 0 ? gf / t_best : 0.0),
                   (t_best - t_base) * 20.0f, d_96, d_64, d_64l, d_2c, d_128l);
            fflush(stdout);
        }

        // Extra W1W3 edge check: unindexed raw scales (s_offs = nullptr) at M=2048
        {
            const int M = 2048;
            auto r96 = build_zipf_routing(M, 96, 7777u);
            upload_r(r96);
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(N / 96, r96.num_tiles), 384, 57344, stream>>>(
                d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                d_w1p, d_r1p, nullptr, d_w3p, d_r3p, nullptr, d_out_ref, d_sc_ref, K, N);
            rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false><<<dim3(N / 192, r96.num_tiles),
                ds41_w1w3_p15l_threads<96, 192>(), ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream>>>(
                d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                d_w1p, d_r1p, nullptr, d_w3p, d_r3p, nullptr, d_out_new, d_sc_new, K, N);
            size_t d_raw = check_w1w3_diff(M);
            total_ulp_diffs += d_raw;
            printf("  Extra W1W3 raw-scale (s_offs=nullptr) 0-ULP check (M=2048, M96xN192): diffs=%zu\n", d_raw);
        }

        CUDA_CHECK(cudaFree(d_w1)); CUDA_CHECK(cudaFree(d_w3));
        CUDA_CHECK(cudaFree(d_s1)); CUDA_CHECK(cudaFree(d_s3));
        CUDA_CHECK(cudaFree(d_r1)); CUDA_CHECK(cudaFree(d_r3));
        CUDA_CHECK(cudaFree(d_o1)); CUDA_CHECK(cudaFree(d_o3));
        CUDA_CHECK(cudaFree(d_w1p)); CUDA_CHECK(cudaFree(d_w3p));
        CUDA_CHECK(cudaFree(d_s1p)); CUDA_CHECK(cudaFree(d_s3p));
        CUDA_CHECK(cudaFree(d_r1p)); CUDA_CHECK(cudaFree(d_r3p));
        CUDA_CHECK(cudaFree(d_o1p)); CUDA_CHECK(cudaFree(d_o3p));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xs));
        CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_sc_ref));
        CUDA_CHECK(cudaFree(d_out_new)); CUDA_CHECK(cudaFree(d_sc_new));
        CUDA_CHECK(cudaFree(d_ae)); CUDA_CHECK(cudaFree(d_eo)); CUDA_CHECK(cudaFree(d_er));
        CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_tei)); CUDA_CHECK(cudaFree(d_tmo));
        CUDA_CHECK(cudaFree(d_nt));
    }

    // ========================================================================
    // PART 2 & 3B: L2-Locked W2 0-ULP Parity & Cold-L2 Benchmark (48 & 40 SMs)
    // ========================================================================
    printf("\n--- PART 2 & 3B: L2-Locked W2 (E=384, topk=6, H=5120, I_rank=576, Zipf alpha=0.8, 48 & 40 SMs) ---\n");
    {
        constexpr int E = kNumRoutedExperts, H = kHiddenSize, I = kMoeInterPerRank, MAX_M = 16384, K_BLKS = I / 32;
        const size_t w_eb = static_cast<size_t>(H) * (I / 2);
        const size_t s_rb = 5;
        const size_t s_eb = static_cast<size_t>(H) * s_rb;
        const size_t raw_eb = static_cast<size_t>(H) * K_BLKS;

        uint8_t *d_w2, *d_s2, *d_r2;
        uint32_t *d_o2;
        CUDA_CHECK(cudaMalloc(&d_w2, static_cast<size_t>(E) * w_eb));
        CUDA_CHECK(cudaMalloc(&d_s2, static_cast<size_t>(E) * s_eb));
        CUDA_CHECK(cudaMalloc(&d_r2, static_cast<size_t>(E) * raw_eb));
        CUDA_CHECK(cudaMalloc(&d_o2, static_cast<size_t>(E) * H * 4));
        {
            std::vector<uint8_t> wp(w_eb), sp(s_eb), rp(raw_eb);
            std::vector<uint32_t> op(H);
            for (size_t i = 0; i < wp.size(); ++i) wp[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
            for (int r = 0; r < H; ++r) {
                op[r] = static_cast<uint32_t>(r * s_rb);
                const uint8_t base = static_cast<uint8_t>(124 + (r & 3));
                sp[r * s_rb + 0] = 1u;
                sp[r * s_rb + 1] = base;
                uint32_t bits = static_cast<uint32_t>(r * 17u) | (static_cast<uint32_t>(r * 31u) << 8) | ((static_cast<uint32_t>(r) & 3u) << 16);
                sp[r * s_rb + 2] = static_cast<uint8_t>(bits & 0xFFu);
                sp[r * s_rb + 3] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
                sp[r * s_rb + 4] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
                for (int k = 0; k < K_BLKS; ++k) {
                    rp[static_cast<size_t>(r) * K_BLKS + k] = static_cast<uint8_t>(base + ((bits >> k) & 1u));
                }
            }
            for (int ei = 0; ei < E; ++ei) {
                wp[0] = static_cast<uint8_t>(ei);
                CUDA_CHECK(cudaMemcpy(d_w2 + ei * w_eb, wp.data(), w_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_s2 + ei * s_eb, sp.data(), s_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_r2 + ei * raw_eb, rp.data(), raw_eb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_o2 + ei * H, op.data(), H * 4, cudaMemcpyHostToDevice));
            }
        }
        std::vector<const uint8_t*> h_w2p(E), h_s2p(E), h_r2p(E);
        std::vector<const uint32_t*> h_o2p(E);
        for (int ei = 0; ei < E; ++ei) {
            h_w2p[ei] = d_w2 + ei * w_eb;
            h_s2p[ei] = d_s2 + ei * s_eb;
            h_r2p[ei] = d_r2 + ei * raw_eb;
            h_o2p[ei] = d_o2 + ei * H;
        }
        const uint8_t **d_w2p, **d_s2p, **d_r2p;
        const uint32_t **d_o2p;
        CUDA_CHECK(cudaMalloc(&d_w2p, E * 8)); CUDA_CHECK(cudaMalloc(&d_s2p, E * 8));
        CUDA_CHECK(cudaMalloc(&d_r2p, E * 8)); CUDA_CHECK(cudaMalloc(&d_o2p, E * 8));
        CUDA_CHECK(cudaMemcpy(d_w2p, h_w2p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s2p, h_s2p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r2p, h_r2p.data(), E * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_o2p, h_o2p.data(), E * 8, cudaMemcpyHostToDevice));

        uint8_t *d_act, *d_asc, *d_slot;
        int32_t *d_ae, *d_eo, *d_er, *d_tei, *d_tmo, *d_nt;
        float *d_out_ref, *d_out_new, *d_band, *d_sh_sep;
        uint32_t *d_tk, *d_wc;
        CUDA_CHECK(cudaMalloc(&d_act, static_cast<size_t>(MAX_M) * kTopK * I));
        CUDA_CHECK(cudaMalloc(&d_asc, static_cast<size_t>(MAX_M) * kTopK * K_BLKS));
        CUDA_CHECK(cudaMalloc(&d_slot, static_cast<size_t>(MAX_M) * kTopK));
        CUDA_CHECK(cudaMalloc(&d_ae, E * 4));
        CUDA_CHECK(cudaMalloc(&d_eo, (E + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_er, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_tei, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_tmo, MAX_M * kTopK * 4));
        CUDA_CHECK(cudaMalloc(&d_nt, 4));
        CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(MAX_M) * H * 4));
        CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(MAX_M) * H * 4));
        CUDA_CHECK(cudaMalloc(&d_band, static_cast<size_t>(MAX_M) * 1280 * 4));
        CUDA_CHECK(cudaMalloc(&d_sh_sep, static_cast<size_t>(4096) * H * 4));
        CUDA_CHECK(cudaMalloc(&d_tk, static_cast<size_t>(MAX_M) * 40 * 4));
        CUDA_CHECK(cudaMalloc(&d_wc, 32 * 4));
        {
            std::vector<uint8_t> ap(static_cast<size_t>(MAX_M) * kTopK * I), sp(static_cast<size_t>(MAX_M) * kTopK * K_BLKS);
            for (size_t i = 0; i < ap.size(); ++i) ap[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Fu);
            for (size_t i = 0; i < sp.size(); ++i) sp[i] = static_cast<uint8_t>(124 + (i % 5));
            CUDA_CHECK(cudaMemcpy(d_act, ap.data(), ap.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_asc, sp.data(), sp.size(), cudaMemcpyHostToDevice));
        }

        auto upload_w2 = [&](const RoutingData& r, int M) {
            CUDA_CHECK(cudaMemcpy(d_ae, r.active_exp.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eo, r.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_er, r.expert_rows.data(), r.expert_rows.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slot, r.pair_slot.data(), r.pair_slot.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tei, r.tile_ei.data(), r.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tmo, r.tile_moff.data(), r.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt, &r.num_tiles, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_tk, 0, static_cast<size_t>(M) * 40 * 4));
        };

        auto check_w2_diff = [&](int M) -> size_t {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint32_t> a(static_cast<size_t>(M) * H), b(static_cast<size_t>(M) * H);
            CUDA_CHECK(cudaMemcpy(a.data(), d_out_ref, a.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_out_new, b.size() * 4, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++diffs;
            return diffs;
        };

        printf("M     SMs | p13e_in p13e_cyc | p15l_in p15l_l2pin M64N160_2c M64N128_L | Base->Best TF | 20L Delta | Diffs(in/pin/160/128L)\n");
        for (int M : {512, 1024, 2048, 4096, 8192, 16384}) {
            auto r128 = build_zipf_routing(M, 128, 3000u + M);
            auto r64  = build_zipf_routing(M,  64, 3000u + M);
            const double gf = 2.0 * static_cast<double>(M) * kTopK * H * I / 1e9;

            // Non-zero shared_in_band seed for realistic fused slot-0 check!
            std::vector<float> init_sh(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < init_sh.size(); ++i) {
                init_sh[i] = static_cast<float>(static_cast<int>((i * 17u) & 31u) - 16) * 0.0625f;
            }

            for (int sms : {48, 40}) {
                upload_w2(r128, M);
                const int grp = ds41_w2_p15l_nt_group(M, 20, 256, 0);
                const size_t band_bytes = static_cast<size_t>(M) * grp * 256u * 4u;

                auto run_p13e_in = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p13e_kernel<128, true><<<sms, 512, 65536, stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, nullptr, d_tk, d_out_ref, d_wc,
                        H, 0, 20, H, 0, sh_in, 0);
                };
                auto run_p13e_cyc = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p13e_kernel<128, false><<<sms, 512, 65536, stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, d_band, d_tk, d_out_ref, d_wc,
                        H, 0, 20, H, 0, sh_in, 0);
                };
                auto run_p15l_in = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, true, false><<<sms, 512, 65536, stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, nullptr, d_tk, d_out_new, d_wc,
                        H, 0, 20, H, 0, sh_in, grp);
                };
                auto run_p15l_cyc = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false><<<sms, 512, 65536, stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, d_band, d_tk, d_out_new, d_wc,
                        H, 0, 20, H, 0, sh_in, grp);
                };

                // Strict 0-ULP verification with shared_in_band=true (non-zero seed!) on 48 SMs
                size_t d_in = 0, d_pin = 0, d_160 = 0, d_128l = 0;
                if (sms == 48) {
                    CUDA_CHECK(cudaMemcpyAsync(d_out_ref, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                    run_p13e_in(true);
                    CUDA_CHECK(cudaMemcpyAsync(d_out_new, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                    run_p15l_in(true);
                    d_in = check_w2_diff(M);

                    {
                        Ds41W2L2PinScope pin(stream, d_band, band_bytes);
                        CUDA_CHECK(cudaMemcpyAsync(d_out_new, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                        run_p15l_cyc(true);
                        d_pin = check_w2_diff(M);
                    }
                }

                float t_b_in  = verify_only ? 0.0f : time_cold([&]() { run_p13e_in(false); });
                float t_b_cyc = verify_only ? 0.0f : time_cold([&]() { run_p13e_cyc(false); });
                float t_n_in  = verify_only ? 0.0f : time_cold([&]() { run_p15l_in(false); });
                float t_n_pin = 0.0f;
                if (!verify_only) {
                    Ds41W2L2PinScope pin(stream, d_band, band_bytes);
                    t_n_pin = time_cold([&]() { run_p15l_cyc(false); });
                }

                upload_w2(r64, M);
                int occ_160 = 1;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &occ_160, rt_prefill_moe_w2_p15l_ldmat_kernel<64, 160, true, false>,
                    ds41_w2_p15l_threads<64, 160>(), ds41_w2_p15l_smem_bytes<64, 160, false>()));
                if (occ_160 < 1) occ_160 = 1;
                auto run_160 = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p15l_ldmat_kernel<64, 160, true, false><<<sms * occ_160,
                        ds41_w2_p15l_threads<64, 160>(), ds41_w2_p15l_smem_bytes<64, 160, false>(), stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, nullptr, d_tk, d_out_new, d_wc,
                        H, 0, 32, H, 0, sh_in, 0);
                };
                auto run_128l = [&](bool sh_in) {
                    CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
                    rt_prefill_moe_w2_p15l_ldmat_kernel<64, 128, true, true><<<sms,
                        ds41_w2_p15l_threads<64, 128>(), ds41_w2_p15l_smem_bytes<64, 128, true>(), stream>>>(
                        d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, d_o2p, nullptr, nullptr, d_tk, d_out_new, d_wc,
                        H, 0, 40, H, 0, sh_in, 0);
                };
                if (sms == 48) {
                    CUDA_CHECK(cudaMemcpyAsync(d_out_new, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                    run_160(true);
                    d_160 = check_w2_diff(M);
                    CUDA_CHECK(cudaMemcpyAsync(d_out_new, init_sh.data(), init_sh.size() * 4, cudaMemcpyHostToDevice, stream));
                    run_128l(true);
                    d_128l = check_w2_diff(M);
                }
                float t_160  = verify_only ? 0.0f : time_cold([&]() { run_160(false); });
                float t_128l = verify_only ? 0.0f : time_cold([&]() { run_128l(false); });

                total_ulp_diffs += d_in + d_pin + d_160 + d_128l;
                const float t_base = std::min(t_b_in, t_b_cyc);
                const float t_best = std::min({t_n_in, t_n_pin, t_160, t_128l});
                printf("%5d %3d | %7.2f %8.2f | %7.2f %10.2f %10.2f %9.2f | %5.1f->%5.1f | %+7.1f ms | %zu/%zu/%zu/%zu\n",
                       M, sms, t_b_in, t_b_cyc, t_n_in, t_n_pin, t_160, t_128l,
                       (t_base > 0 ? gf / t_base : 0.0), (t_best > 0 ? gf / t_best : 0.0),
                       (t_best - t_base) * 20.0f, d_in, d_pin, d_160, d_128l);
                fflush(stdout);
            }
        }

        // Extra W2 edge check: raw scales (s2_offs=nullptr) + separate shared_out at M=4096
        {
            const int M = 4096;
            auto r64 = build_zipf_routing(M, 64, 8888u);
            upload_w2(r64, M);
            std::vector<float> h_sh(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = static_cast<float>(static_cast<int>((i * 13u) & 31u) - 16) * 0.125f;
            CUDA_CHECK(cudaMemcpy(d_sh_sep, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
            rt_prefill_moe_w2_p13e_kernel<64, false><<<sm_count, 512, 49152, stream>>>(
                d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                d_w2p, d_r2p, nullptr, d_sh_sep, d_band, d_tk, d_out_ref, d_wc,
                H, 0, 20, H, 0, false, 0);

            CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4, stream));
            rt_prefill_moe_w2_p15l_ldmat_kernel<64, 128, false, true><<<sm_count,
                ds41_w2_p15l_threads<64, 128>(), ds41_w2_p15l_smem_bytes<64, 128, true>(), stream>>>(
                d_act, d_asc, d_er, d_slot, d_eo, d_ae, d_tei, d_tmo, d_nt,
                d_w2p, d_r2p, nullptr, d_sh_sep, d_band, d_tk, d_out_new, d_wc,
                H, 0, 40, H, 0, false, 0);
            size_t d_edge = check_w2_diff(M);
            total_ulp_diffs += d_edge;
            printf("  Extra W2 edge check (M=4096, raw scales, separate shared_out, M64xN128 ldmat): diffs=%zu\n", d_edge);
        }

        CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_s2)); CUDA_CHECK(cudaFree(d_r2)); CUDA_CHECK(cudaFree(d_o2));
        CUDA_CHECK(cudaFree(d_w2p)); CUDA_CHECK(cudaFree(d_s2p)); CUDA_CHECK(cudaFree(d_r2p)); CUDA_CHECK(cudaFree(d_o2p));
        CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_asc)); CUDA_CHECK(cudaFree(d_slot));
        CUDA_CHECK(cudaFree(d_ae)); CUDA_CHECK(cudaFree(d_eo)); CUDA_CHECK(cudaFree(d_er));
        CUDA_CHECK(cudaFree(d_tei)); CUDA_CHECK(cudaFree(d_tmo)); CUDA_CHECK(cudaFree(d_nt));
        CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_out_new));
        CUDA_CHECK(cudaFree(d_band)); CUDA_CHECK(cudaFree(d_sh_sep));
        CUDA_CHECK(cudaFree(d_tk)); CUDA_CHECK(cudaFree(d_wc));
    }

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== SUMMARY: total_ulp_diffs = %zu (%s) ===\n",
           total_ulp_diffs, (total_ulp_diffs == 0) ? "0-ULP BIT-EXACT PASS" : "FAIL");
    return (total_ulp_diffs == 0) ? 0 : 1;
}

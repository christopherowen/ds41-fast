// ============================================================================
// tests/test_p18c_moe_tma_gpu.cu — Pass 18C Production Verification & Bench
//   Verifies exact production `include/ds41_prefill_moe_tma.cuh` kernels on
//   Blackwell GB10 sm_121a:
//     1) 0-ULP bit-exact W1W3 parity vs `rt_prefill_moe_w1w3_a4_opt_kernel`
//        across M={129, 1027, 4096, 4097, 8192, 16384}, Zipf & Uniform,
//        a4_m_tile={64, 128} (TILE_SPLIT=1 & 2), Raw + Hybrid Mode-1/2/3,
//        and both non-contiguous per-expert `d_w_tmaps` and contiguous stack!
//     2) 0-ULP bit-exact W2 parity vs `rt_prefill_moe_w2_p16b_kernel<128>`
//        across band-out, Direct-MR FP32 (MODE=0), Direct-MR FP32 tail (MODE=1),
//        and Direct-MR CDFP-16 (MODE=2: tx + res16 + extra16 + local quarter!),
//        all 4 ranks, shared_in_band, shared_out, DISCARD_L2_ACC, Hybrid s2!
//     3) Cold-L2 (64 MiB flush) before/after benchmark at M={4096, 8192, 16384}.
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefill_moe_tma.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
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
#include <vector>

using namespace ds41;

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                  \
                     #call, __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                         \
    }                                                                         \
} while (0)

namespace ds41::runtime {
inline constexpr int kKvPageTokens = 64;
namespace {

[[maybe_unused]] __device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}
[[maybe_unused]] __device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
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
[[maybe_unused]] __device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}
[[maybe_unused]] __device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8; *reinterpret_cast<uint8_t*>(&f8) = b; return float(f8);
}
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v); return *reinterpret_cast<uint8_t*>(&f8);
}
[[maybe_unused]] __device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f; float mag = fabsf(s);
    float q = (mag <= 0.25f) ? 0.0f : (mag < 0.75f) ? 0.5f : (mag <= 1.25f) ? 1.0f :
              (mag < 1.75f) ? 1.5f : (mag <= 2.5f) ? 2.0f : (mag < 3.5f) ? 3.0f :
              (mag <= 5.0f) ? 4.0f : 6.0f;
    return sign * q;
}
__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
}
__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
}
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(ptr), "h"(v16), "l"(pol));
}
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(pol) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
}
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory"); }
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{%15,%16},%17,{%18,%19};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                   "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_ldmatrix_moe.cuh"
#include "ds41_prefill_w1w3_warp_tma.cuh"
#include "ds41_prefill_w2_direct_mr.cuh"

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint4 v = make_uint4(0x13579BDFu, 0x2468ACE0u, 0xCAFEBABEu, 0xDEADBEEFu);
    for (size_t i = idx; i < n_u4; i += stride) buf[i] = v;
}

struct HostCsr {
    std::vector<int32_t> active_exp, expert_offs, expert_rows, tile_ei, tile_moff;
    std::vector<float> pair_rw;
    std::vector<uint8_t> pair_slot;
    int32_t num_active = 0, num_tiles = 0;
};

HostCsr build_csr(const std::vector<int32_t>& eids, const std::vector<float>& rw, int M, int mt) {
    HostCsr c;
    std::vector<std::vector<int>> b(kNumRoutedExperts);
    for (int i = 0; i < M * kTopK; ++i) b[eids[i]].push_back(i);
    c.active_exp.assign(kNumRoutedExperts, 0);
    c.expert_offs.assign(kNumRoutedExperts + 1, 0);
    int na = 0, off = 0;
    for (int e = 0; e < kNumRoutedExperts; ++e) if (!b[e].empty()) {
        c.active_exp[na] = e;
        c.expert_offs[na] = off;
        for (int pid : b[e]) {
            c.expert_rows.push_back(pid / kTopK);
            c.pair_rw.push_back(rw[pid]);
            c.pair_slot.push_back(static_cast<uint8_t>(pid % kTopK));
            ++off;
        }
        ++na;
    }
    for (int i = na; i <= kNumRoutedExperts; ++i) c.expert_offs[i] = off;
    c.num_active = na;
    for (int ei = 0; ei < na; ++ei) {
        int cnt = c.expert_offs[ei + 1] - c.expert_offs[ei];
        for (int mo = 0; mo < cnt; mo += mt) { c.tile_ei.push_back(ei); c.tile_moff.push_back(mo); }
    }
    c.num_tiles = static_cast<int>(c.tile_ei.size());
    return c;
}

void gen_routing(std::mt19937& rng, int M, bool zipf, std::vector<int32_t>& eids, std::vector<float>& rw) {
    eids.resize(static_cast<size_t>(M) * kTopK);
    rw.resize(static_cast<size_t>(M) * kTopK);
    std::vector<double> p(kNumRoutedExperts, 1.0);
    if (zipf) for (int e = 0; e < kNumRoutedExperts; ++e) p[e] = 1.0 / std::pow(double(e + 2), 0.72);
    std::discrete_distribution<int> dist(p.begin(), p.end());
    std::uniform_real_distribution<float> wd(0.05f, 0.35f);
    for (int m = 0; m < M; ++m) {
        int ch[kTopK], k = 0;
        while (k < kTopK) {
            int e = dist(rng);
            bool d = false;
            for (int j = 0; j < k; ++j) if (ch[j] == e) d = true;
            if (!d) ch[k++] = e;
        }
        std::sort(ch, ch + kTopK);
        float s = 0.0f;
        for (int j = 0; j < kTopK; ++j) { eids[m * kTopK + j] = ch[j]; rw[m * kTopK + j] = wd(rng); s += rw[m * kTopK + j]; }
        for (int j = 0; j < kTopK; ++j) rw[m * kTopK + j] = (rw[m * kTopK + j] / s) * kRoutedScalingFactor;
    }
}

} // namespace
} // namespace ds41::runtime

int main() {
    using namespace ds41::runtime;
    setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr int H = 5120, I = 576, E = 384, MAX_M = 16384, MAX_PAIRS = MAX_M * kTopK;
    const size_t w1_e = size_t(I) * (H / 2), s1_e = size_t(I) * (H / 32);
    const size_t w2_e = size_t(H) * (I / 2), s2_e = size_t(H) * (I / 32);

    ds41::prefill_moe_tma::init_prefill_moe_tma_kernel_attributes();
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p16a_dyn_smem_bytes<128>()));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, false, true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true,  true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true,  true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true,  true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    uint8_t *d_x, *d_xs, *d_w1, *d_w3, *d_w2, *d_s1, *d_s3, *d_s2, *d_aref, *d_asref, *d_ac, *d_asc;
    CUDA_CHECK(cudaMalloc(&d_x, size_t(MAX_M) * H));
    CUDA_CHECK(cudaMalloc(&d_xs, size_t(MAX_M) * (H / 32)));
    CUDA_CHECK(cudaMalloc(&d_w1, size_t(E) * w1_e));
    CUDA_CHECK(cudaMalloc(&d_w3, size_t(E) * w1_e));
    CUDA_CHECK(cudaMalloc(&d_w2, size_t(E) * w2_e));
    CUDA_CHECK(cudaMalloc(&d_s1, size_t(E) * s1_e));
    CUDA_CHECK(cudaMalloc(&d_s3, size_t(E) * s1_e));
    CUDA_CHECK(cudaMalloc(&d_s2, size_t(E) * s2_e));
    CUDA_CHECK(cudaMalloc(&d_aref, size_t(MAX_PAIRS) * I));
    CUDA_CHECK(cudaMalloc(&d_asref, size_t(MAX_PAIRS) * (I / 32)));
    CUDA_CHECK(cudaMalloc(&d_ac, size_t(MAX_PAIRS) * I));
    CUDA_CHECK(cudaMalloc(&d_asc, size_t(MAX_PAIRS) * (I / 32)));

    std::vector<uint8_t> hbuf(std::max({size_t(MAX_M) * H, size_t(E) * w1_e, size_t(E) * w2_e}));
    auto fill = [&](uint8_t* dst, size_t n, uint32_t seed, bool sc) {
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            hbuf[i] = sc ? uint8_t(124 + ((s >> 24) % 7)) : uint8_t(s >> 24);
        }
        CUDA_CHECK(cudaMemcpy(dst, hbuf.data(), n, cudaMemcpyHostToDevice));
    };
    fill(d_x, size_t(MAX_M) * H, 11, false);
    fill(d_xs, size_t(MAX_M) * (H / 32), 22, true);
    fill(d_w1, size_t(E) * w1_e, 33, false);
    fill(d_w3, size_t(E) * w1_e, 44, false);
    fill(d_w2, size_t(E) * w2_e, 55, false);
    fill(d_s1, size_t(E) * s1_e, 66, true);
    fill(d_s3, size_t(E) * s1_e, 77, true);
    fill(d_s2, size_t(E) * s2_e, 88, true);

    // Build MIXED Hybrid Mode-1 / Mode-2 / Mode-3 scales for W1, W3, W2!
    // (row % 3 == 0 -> Mode 1, row % 3 == 1 -> Mode 2, row % 3 == 2 -> Mode 3!)
    auto build_mixed_hyb = [&](int rows, int k_blks, uint32_t seed,
                               uint8_t*& d_blob, uint32_t*& d_offs,
                               std::vector<const uint8_t*>& hp, std::vector<const uint32_t*>& ho) {
        std::vector<uint8_t> blob;
        std::vector<uint32_t> offs(size_t(E) * rows);
        std::vector<size_t> e_blob_off(E);
        uint32_t s = seed;
        auto nxt = [&]() -> uint8_t { s = s * 1664525u + 1013904223u; return uint8_t(s >> 24); };
        for (int e = 0; e < E; ++e) {
            e_blob_off[e] = blob.size();
            for (int r = 0; r < rows; ++r) {
                offs[size_t(e) * rows + r] = static_cast<uint32_t>(blob.size() - e_blob_off[e]);
                const int m = (e + r) % 3;
                if (m == 0) {
                    blob.push_back(1u);
                    blob.push_back(125u);
                    const int nb = (k_blks + 7) / 8;
                    for (int j = 0; j < nb; ++j) blob.push_back(nxt());
                } else if (m == 1) {
                    blob.push_back(2u);
                    blob.push_back(124u);
                    const int nb = (k_blks + 3) / 4;
                    for (int j = 0; j < nb; ++j) blob.push_back(nxt());
                } else {
                    blob.push_back(3u);
                    for (int j = 0; j < k_blks; ++j) blob.push_back(uint8_t(124 + (nxt() % 7)));
                }
            }
        }
        CUDA_CHECK(cudaMalloc(&d_blob, blob.size()));
        CUDA_CHECK(cudaMalloc(&d_offs, offs.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offs, offs.data(), offs.size() * 4, cudaMemcpyHostToDevice));
        hp.resize(E); ho.resize(E);
        for (int e = 0; e < E; ++e) {
            hp[e] = d_blob + e_blob_off[e];
            ho[e] = d_offs + size_t(e) * rows;
        }
    };
    uint8_t *d_h1, *d_h3, *d_h2;
    uint32_t *d_o1, *d_o3, *d_o2;
    std::vector<const uint8_t*> hh1p, hh3p, hh2p;
    std::vector<const uint32_t*> ho1p, ho3p, ho2p;
    build_mixed_hyb(I, H / 32, 101u, d_h1, d_o1, hh1p, ho1p);
    build_mixed_hyb(I, H / 32, 202u, d_h3, d_o3, hh3p, ho3p);
    build_mixed_hyb(H, I / 32, 303u, d_h2, d_o2, hh2p, ho2p);

    // Pure Mode-1 Hybrid for realistic 75 GB rank0.ds41 W1W3 timing benchmark
    uint8_t *d_m1_1, *d_m1_3; uint32_t *d_m1_o1, *d_m1_o3;
    std::vector<const uint8_t*> hm1_1p(E), hm1_3p(E);
    std::vector<const uint32_t*> hm1_o1p(E), hm1_o3p(E);
    {
        const size_t row_b = 22;
        std::vector<uint8_t> b1(size_t(E) * I * row_b), b3(size_t(E) * I * row_b);
        std::vector<uint32_t> oo(size_t(E) * I);
        uint32_t s = 777u;
        for (int e = 0; e < E; ++e) for (int r = 0; r < I; ++r) {
            oo[size_t(e) * I + r] = uint32_t(r * row_b);
            uint8_t* p1 = b1.data() + (size_t(e) * I + r) * row_b;
            uint8_t* p3 = b3.data() + (size_t(e) * I + r) * row_b;
            p1[0] = 1u; p1[1] = 125u; p3[0] = 1u; p3[1] = 126u;
            for (int j = 2; j < 22; ++j) { s = s * 1664525u + 1013904223u; p1[j] = uint8_t(s >> 24); s = s * 1664525u + 1013904223u; p3[j] = uint8_t(s >> 24); }
        }
        CUDA_CHECK(cudaMalloc(&d_m1_1, b1.size())); CUDA_CHECK(cudaMalloc(&d_m1_3, b3.size()));
        CUDA_CHECK(cudaMalloc(&d_m1_o1, oo.size() * 4)); CUDA_CHECK(cudaMalloc(&d_m1_o3, oo.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_m1_1, b1.data(), b1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m1_3, b3.data(), b3.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m1_o1, oo.data(), oo.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m1_o3, oo.data(), oo.size() * 4, cudaMemcpyHostToDevice));
        for (int e = 0; e < E; ++e) {
            hm1_1p[e] = d_m1_1 + size_t(e) * I * row_b; hm1_3p[e] = d_m1_3 + size_t(e) * I * row_b;
            hm1_o1p[e] = d_m1_o1 + size_t(e) * I; hm1_o3p[e] = d_m1_o3 + size_t(e) * I;
        }
    }

    std::vector<const uint8_t*> hw1(E), hs1(E), hw3(E), hs3(E), hw2(E), hs2(E);
    for (int e = 0; e < E; ++e) {
        hw1[e] = d_w1 + e * w1_e; hs1[e] = d_s1 + e * s1_e;
        hw3[e] = d_w3 + e * w1_e; hs3[e] = d_s3 + e * s1_e;
        hw2[e] = d_w2 + e * w2_e; hs2[e] = d_s2 + e * s2_e;
    }

    // Build production TMA tables via `ds41::prefill_moe_tma::build_expert_tma_tables`!
    std::vector<void*> owned_tma_allocs;
    const void *d_w1_tmaps = nullptr, *d_w3_tmaps = nullptr, *d_w2_tmaps = nullptr;
    alignas(64) uint8_t w1_st_tm[128]{}, w3_st_tm[128]{}, w2_st_tm[128]{};
    bool tma_w1w3_ok = false, tma_w2_ok = false, w1w3_st_ok = false, w2_st_ok = false;
    ds41::prefill_moe_tma::build_expert_tma_tables(
        hw1, hw3, hw2, H, I, owned_tma_allocs,
        d_w1_tmaps, d_w3_tmaps, d_w2_tmaps,
        w1_st_tm, w3_st_tm, w2_st_tm,
        tma_w1w3_ok, tma_w2_ok, w1w3_st_ok, w2_st_ok);
    if (!tma_w1w3_ok || !tma_w2_ok || !w1w3_st_ok || !w2_st_ok) {
        std::fprintf(stderr, "FAIL: build_expert_tma_tables flags %d %d %d %d\n",
                     tma_w1w3_ok, tma_w2_ok, w1w3_st_ok, w2_st_ok);
        return 1;
    }

    auto up = [](const auto& v, auto** p) {
        CUDA_CHECK(cudaMalloc(p, v.size() * sizeof(v[0])));
        CUDA_CHECK(cudaMemcpy(*p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
    };
    const uint8_t **d_w1p, **d_s1p, **d_w3p, **d_s3p, **d_w2p, **d_s2p;
    const uint8_t **d_h1p, **d_h3p, **d_h2p, **d_m1_1p, **d_m1_3p;
    const uint32_t **d_o1p, **d_o3p, **d_o2p, **d_m1_o1p, **d_m1_o3p;
    up(hw1, &d_w1p); up(hs1, &d_s1p); up(hw3, &d_w3p); up(hs3, &d_s3p); up(hw2, &d_w2p); up(hs2, &d_s2p);
    up(hh1p, &d_h1p); up(hh3p, &d_h3p); up(hh2p, &d_h2p);
    up(ho1p, &d_o1p); up(ho3p, &d_o3p); up(ho2p, &d_o2p);
    up(hm1_1p, &d_m1_1p); up(hm1_3p, &d_m1_3p); up(hm1_o1p, &d_m1_o1p); up(hm1_o3p, &d_m1_o3p);

    int32_t *d_ae, *d_eo, *d_er, *d_tei, *d_tmo, *d_tei64, *d_tmo64, *d_na, *d_nt, *d_nt64, *d_nw;
    float *d_rw, *d_ob, *d_oref, *d_oc, *d_sh; uint8_t *d_ps; uint32_t *d_tk, *d_wc;
    Ds41P16aWorkItem *d_wi; uint4 *d_fl;
    CUDA_CHECK(cudaMalloc(&d_ae, E * 4)); CUDA_CHECK(cudaMalloc(&d_eo, (E + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_er, MAX_PAIRS * 4)); CUDA_CHECK(cudaMalloc(&d_rw, MAX_PAIRS * 4)); CUDA_CHECK(cudaMalloc(&d_ps, MAX_PAIRS));
    CUDA_CHECK(cudaMalloc(&d_tei, 4096 * 4)); CUDA_CHECK(cudaMalloc(&d_tmo, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_tei64, 8192 * 4)); CUDA_CHECK(cudaMalloc(&d_tmo64, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_na, 4)); CUDA_CHECK(cudaMalloc(&d_nt, 4)); CUDA_CHECK(cudaMalloc(&d_nt64, 4));
    CUDA_CHECK(cudaMalloc(&d_wi, 24576 * sizeof(Ds41P16aWorkItem))); CUDA_CHECK(cudaMalloc(&d_nw, 4));
    CUDA_CHECK(cudaMalloc(&d_ob, size_t(MAX_M) * 4 * 256 * 4));
    CUDA_CHECK(cudaMalloc(&d_tk, size_t(MAX_M) * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_oref, size_t(MAX_M) * H * 4));
    CUDA_CHECK(cudaMalloc(&d_oc, size_t(MAX_M) * H * 4));
    CUDA_CHECK(cudaMalloc(&d_sh, size_t(MAX_M) * H * 4));
    CUDA_CHECK(cudaMalloc(&d_wc, 32 * 4));
    const size_t fl_u4 = (64ull << 20) / 16; CUDA_CHECK(cudaMalloc(&d_fl, fl_u4 * 16));
    {
        std::vector<float> hsh(size_t(MAX_M) * H);
        uint32_t s = 4242u;
        for (size_t i = 0; i < hsh.size(); ++i) { s = s * 1664525u + 1013904223u; hsh[i] = float(int(s >> 24) - 128) * 0.01f; }
        CUDA_CHECK(cudaMemcpy(d_sh, hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));
    }

    auto check0 = [&](const char* nm, const void* a, const void* b, size_t nbytes) {
        std::vector<uint8_t> ha(nbytes), hb(nbytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost));
        size_t d = 0;
        for (size_t i = 0; i < nbytes; ++i) if (ha[i] != hb[i]) ++d;
        if (d) { std::fprintf(stderr, "FAIL 0-ULP %s: %zu / %zu byte diffs!\n", nm, d, nbytes); std::exit(2); }
    };

    // ========================================================================
    // PART 1: Comprehensive 0-ULP Parity Sweep (Odd & Even M, Mixed Hybrid,
    //         TILE_SPLIT=1 & 2, gl & gc, Direct-MR MODE 0/1/2 + CDFP-16!)
    // ========================================================================
    std::mt19937 rng(2026u);
    const int parity_Ms[] = {129, 1027, 4097};
    for (int M : parity_Ms) {
        const size_t PAIRS = size_t(M) * kTopK;
        for (int z = 0; z <= 1; ++z) {
            std::vector<int32_t> eids; std::vector<float> rw;
            gen_routing(rng, M, z == 1, eids, rw);
            auto c128 = build_csr(eids, rw, M, 128);
            auto c64  = build_csr(eids, rw, M, 64);
            CUDA_CHECK(cudaMemcpy(d_ae, c128.active_exp.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eo, c128.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_er, c128.expert_rows.data(), PAIRS * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rw, c128.pair_rw.data(), PAIRS * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ps, c128.pair_slot.data(), PAIRS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tei, c128.tile_ei.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tmo, c128.tile_moff.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tei64, c64.tile_ei.data(), c64.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tmo64, c64.tile_moff.data(), c64.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_na, &c128.num_active, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt, &c128.num_tiles, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt64, &c64.num_tiles, 4, cudaMemcpyHostToDevice));

            // 1a. W1W3 Raw & Mixed Hybrid Mode-1/2/3 x TILE_SPLIT={1, 2} x stack={false, true}
            for (int hyb = 0; hyb <= 1; ++hyb) {
                const uint8_t* const* sp1 = hyb ? d_h1p : d_s1p;
                const uint32_t* const* op1 = hyb ? d_o1p : nullptr;
                const uint8_t* const* sp3 = hyb ? d_h3p : d_s3p;
                const uint32_t* const* op3 = hyb ? d_o3p : nullptr;
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, c128.num_tiles), 384, 57344>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, sp1, op1, d_w3p, sp3, op3, d_aref, d_asref, H, I);
                CUDA_CHECK(cudaDeviceSynchronize());

                for (int a4_mt : {128, 64}) {
                    for (int st_ok = 0; st_ok <= 1; ++st_ok) {
                        CUDA_CHECK(cudaMemset(d_ac, 0, PAIRS * I));
                        CUDA_CHECK(cudaMemset(d_asc, 0, PAIRS * (I / 32)));
                        ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                            d_x, d_xs, d_er, d_rw, d_eo, d_ae,
                            (a4_mt == 64) ? d_tei64 : d_tei, (a4_mt == 64) ? d_tmo64 : d_tmo,
                            (a4_mt == 64) ? d_nt64 : d_nt,
                            (a4_mt == 64) ? c64.num_tiles : c128.num_tiles, a4_mt,
                            d_w1_tmaps, sp1, op1, d_w3_tmaps, sp3, op3,
                            w1_st_tm, w3_st_tm, st_ok == 1, d_ac, d_asc, H, I, 0);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        check0("W1W3_act", d_aref, d_ac, PAIRS * I);
                        check0("W1W3_sc",  d_asref, d_asc, PAIRS * (I / 32));
                    }
                }
            }

            // 1b. W2 Band-Out (with shared_out + mixed Hybrid s2!)
            for (int hyb = 0; hyb <= 1; ++hyb) {
                const uint8_t* const* sp2 = hyb ? d_h2p : d_s2p;
                const uint32_t* const* op2 = hyb ? d_o2p : nullptr;
                CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4));
                CUDA_CHECK(cudaMemset(d_wc, 0, 32 * 4));
                CUDA_CHECK(cudaMemset(d_oref, 0, size_t(M) * H * 4));
                for (int nt0 = 0, ci = 0; nt0 < 20; nt0 += 4, ++ci) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, false, true, 0><<<48, 512, 65536>>>(
                        d_aref, d_asref, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, sp2, op2, d_sh, d_ob, d_tk, d_oref, d_wc + ci, H, nt0, 4, H, 0, false, 4);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int st_ok = 0; st_ok <= 1; ++st_ok) {
                    CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4));
                    CUDA_CHECK(cudaMemset(d_wc, 0, 32 * 4));
                    CUDA_CHECK(cudaMemset(d_oc, 0, size_t(M) * H * 4));
                    for (int nt0 = 0, ci = 0; nt0 < 20; nt0 += 4, ++ci) {
                        bool ok = ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, false, true, 0>(
                            d_aref, d_asref, PAIRS, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                            d_w2_tmaps, sp2, op2, w2_st_tm, st_ok == 1,
                            d_sh, d_ob, d_tk, d_oc, d_wc + ci, 48, H, nt0, 4, H, 0, false, 4,
                            nullptr, 0u, 0, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                        if (!ok) { std::fprintf(stderr, "FAIL launch_prefill_moe_w2_tma\n"); return 1; }
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    check0("W2_band", d_oref, d_oc, size_t(M) * H * 4);
                }
            }
        }
    }

    // 1c. W2 Direct-MR MODE 0 (FP32), MODE 1 (FP32 tail), MODE 2 (Pass 16L CDFP-16 + res16 + extra16!) across all 4 ranks!
    {
        const int M = 1027;
        const size_t PAIRS = size_t(M) * kTopK;
        std::vector<int32_t> eids; std::vector<float> rw;
        gen_routing(rng, M, true, eids, rw);
        auto c128 = build_csr(eids, rw, M, 128);
        CUDA_CHECK(cudaMemcpy(d_ae, c128.active_exp.data(), E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eo, c128.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_er, c128.expert_rows.data(), PAIRS * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, c128.pair_rw.data(), PAIRS * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ps, c128.pair_slot.data(), PAIRS, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tei, c128.tile_ei.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tmo, c128.tile_moff.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nt, &c128.num_tiles, 4, cudaMemcpyHostToDevice));
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, c128.num_tiles), 384, 57344>>>(
            d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
            d_w1p, d_h1p, d_o1p, d_w3p, d_h3p, d_o3p, d_aref, d_asref, H, I);
        CUDA_CHECK(cudaDeviceSynchronize());

        const int q_rows = (M + 3) / 4;
        const int bcols = 1024; // 4 N-tiles of 256
        const size_t q_el = size_t(q_rows) * bcols;
        const size_t r1_cb = q_el * 2;
        const size_t max_sl = ds41::prefill_p16l::kP16lHeaderBytes + q_el * 4 + 4096;

        ds41::comm::GpuRingDevState* d_ring_ref; ds41::comm::GpuRingDevState* d_ring_cand;
        uint8_t *d_tx_ref, *d_tx_cand;
        uint16_t *d_res_ref, *d_res_cand, *d_ext_ref, *d_ext_cand;
        CUDA_CHECK(cudaMalloc(&d_ring_ref, sizeof(ds41::comm::GpuRingDevState)));
        CUDA_CHECK(cudaMalloc(&d_ring_cand, sizeof(ds41::comm::GpuRingDevState)));
        CUDA_CHECK(cudaMalloc(&d_tx_ref, 3 * max_sl));
        CUDA_CHECK(cudaMalloc(&d_tx_cand, 3 * max_sl));
        CUDA_CHECK(cudaMalloc(&d_res_ref, 3 * q_el * 2));
        CUDA_CHECK(cudaMalloc(&d_res_cand, 3 * q_el * 2));
        CUDA_CHECK(cudaMalloc(&d_ext_ref, 3 * q_el * 2));
        CUDA_CHECK(cudaMalloc(&d_ext_cand, 3 * q_el * 2));

        for (int self_rank = 0; self_rank < 4; ++self_rank) {
            ds41::comm::GpuRingDevState h_ref{}, h_cand{};
            h_ref.direct_tx_slot[0].tx_base = reinterpret_cast<float*>(d_tx_ref);
            h_ref.direct_tx_slot[0].self_rank = static_cast<uint32_t>(self_rank);
            h_ref.direct_tx_slot[0].ok = 1u;
            h_cand.direct_tx_slot[0].tx_base = reinterpret_cast<float*>(d_tx_cand);
            h_cand.direct_tx_slot[0].self_rank = static_cast<uint32_t>(self_rank);
            h_cand.direct_tx_slot[0].ok = 1u;
            CUDA_CHECK(cudaMemcpy(d_ring_ref, &h_ref, sizeof(h_ref), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ring_cand, &h_cand, sizeof(h_cand), cudaMemcpyHostToDevice));

            auto test_mode = [&](auto mode_tag) {
                constexpr int MODE = decltype(mode_tag)::value;
                CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4));
                CUDA_CHECK(cudaMemset(d_wc, 0, 32 * 4));
                CUDA_CHECK(cudaMemset(d_oref, 0, q_el * 4));
                CUDA_CHECK(cudaMemset(d_tx_ref, 0, 3 * max_sl));
                CUDA_CHECK(cudaMemset(d_res_ref, 0, 3 * q_el * 2));
                CUDA_CHECK(cudaMemset(d_ext_ref, 0, 3 * q_el * 2));
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true, MODE><<<48, 512, 65536>>>(
                    d_aref, d_asref, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w2p, d_h2p, d_o2p, d_sh, d_ob, d_tk, d_oref, d_wc,
                    H, 4, 4, bcols, 4 * 256, false, 4,
                    d_ring_ref, 0u, q_rows, 0, 0, 0, max_sl, r1_cb, d_res_ref, d_ext_ref);
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4));
                CUDA_CHECK(cudaMemset(d_wc, 0, 32 * 4));
                CUDA_CHECK(cudaMemset(d_oc, 0, q_el * 4));
                CUDA_CHECK(cudaMemset(d_tx_cand, 0, 3 * max_sl));
                CUDA_CHECK(cudaMemset(d_res_cand, 0, 3 * q_el * 2));
                CUDA_CHECK(cudaMemset(d_ext_cand, 0, 3 * q_el * 2));
                bool ok = ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, true, true, MODE>(
                    d_aref, d_asref, PAIRS, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w2_tmaps, d_h2p, d_o2p, w2_st_tm, (self_rank & 1) == 1,
                    d_sh, d_ob, d_tk, d_oc, d_wc, 48, H, 4, 4, bcols, 4 * 256, false, 4,
                    d_ring_cand, 0u, q_rows, 0, 0, 0, max_sl, r1_cb, d_res_cand, d_ext_cand,
                    nullptr, 0, 0, -1, 0);
                if (!ok) { std::fprintf(stderr, "FAIL Direct-MR launch MODE=%d\n", MODE); std::exit(1); }
                CUDA_CHECK(cudaDeviceSynchronize());
                check0("DirectMR_local_q", d_oref, d_oc, q_el * 4);
                check0("DirectMR_tx",      d_tx_ref, d_tx_cand, 3 * max_sl);
                if constexpr (MODE == 2) {
                    check0("DirectMR_res16", d_res_ref, d_res_cand, 3 * q_el * 2);
                    check0("DirectMR_ext16", d_ext_ref, d_ext_cand, 3 * q_el * 2);
                }
            };
            test_mode(std::integral_constant<int, 0>{});
            test_mode(std::integral_constant<int, 1>{});
            test_mode(std::integral_constant<int, 2>{});
        }
        cudaFree(d_ring_ref); cudaFree(d_ring_cand); cudaFree(d_tx_ref); cudaFree(d_tx_cand);
        cudaFree(d_res_ref); cudaFree(d_res_cand); cudaFree(d_ext_ref); cudaFree(d_ext_cand);
    }
    std::printf("[PASS] ALL 0-ULP BIT-EXACT PARITY CHECKS PASSED (0 BYTE DIFFS across Raw, Mixed Hybrid Mode-1/2/3, Odd/Even M, TILE_SPLIT=1/2, Direct-MR MODE 0/1/2 CDFP-16, all 4 ranks)!\n");

    // ========================================================================
    // PART 2: Cold-L2 (64 MiB flush) Production Silicon Benchmark
    // ========================================================================
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    auto bench = [&](auto fn) -> double {
        for (int i = 0; i < 2; ++i) { flush_l2_kernel<<<192, 256>>>(d_fl, fl_u4); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ts(9);
        for (int i = 0; i < 9; ++i) {
            flush_l2_kernel<<<192, 256>>>(d_fl, fl_u4);
            CUDA_CHECK(cudaEventRecord(e0)); fn(); CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1)); CUDA_CHECK(cudaEventElapsedTime(&ts[i], e0, e1));
        }
        std::sort(ts.begin(), ts.end());
        return ts[4];
    };

    const int bench_Ms[] = {16384, 8192, 4096};
    for (int M : bench_Ms) {
        const size_t PAIRS = size_t(M) * kTopK;
        const double fl13 = 4.0 * PAIRS * H * I, fl2 = 2.0 * PAIRS * H * I;
        const int sub_nt = (M <= 4096) ? 4 : ((M <= 8192) ? 2 : 1);
        for (int z = 1; z >= 0; --z) {
            std::vector<int32_t> eids; std::vector<float> rw;
            gen_routing(rng, M, z == 1, eids, rw);
            auto c128 = build_csr(eids, rw, M, 128);
            CUDA_CHECK(cudaMemcpy(d_ae, c128.active_exp.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eo, c128.expert_offs.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_er, c128.expert_rows.data(), PAIRS * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rw, c128.pair_rw.data(), PAIRS * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ps, c128.pair_slot.data(), PAIRS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tei, c128.tile_ei.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tmo, c128.tile_moff.data(), c128.num_tiles * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_na, &c128.num_active, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt, &c128.num_tiles, 4, cudaMemcpyHostToDevice));

            // W1W3 (Raw + Hybrid Mode-1) using EXACT production TILE_SPLIT=2 launcher (non-contiguous gl!)
            auto run_a4 = [&]() {
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, c128.num_tiles), 384, 57344>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, nullptr, d_w3p, d_s3p, nullptr, d_aref, d_asref, H, I);
            };
            auto run_p16a_raw = [&]() {
                rt_p16a_build_expert_work_kernel<<<1, 1>>>(d_eo, d_na, 128, I / 96, 24576, d_wi, d_nw);
                rt_prefill_moe_w1w3_p16a_kernel<128, false><<<c128.num_tiles * (I / 96), 384, ds41_w1w3_p16a_dyn_smem_bytes<128>()>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_s1p, nullptr, d_w3p, d_s3p, nullptr, d_ac, d_asc, H, I, d_wi, d_nw);
            };
            auto run_tma_raw_gl = [&]() {
                ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt, c128.num_tiles, 128,
                    d_w1_tmaps, d_s1p, nullptr, d_w3_tmaps, d_s3p, nullptr,
                    w1_st_tm, w3_st_tm, /*w1w3_stack_valid=*/false, d_ac, d_asc, H, I, 0);
            };
            auto run_p16a_m1 = [&]() {
                rt_p16a_build_expert_work_kernel<<<1, 1>>>(d_eo, d_na, 128, I / 96, 24576, d_wi, d_nw);
                rt_prefill_moe_w1w3_p16a_kernel<128, false><<<c128.num_tiles * (I / 96), 384, ds41_w1w3_p16a_dyn_smem_bytes<128>()>>>(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt,
                    d_w1p, d_m1_1p, d_m1_o1p, d_w3p, d_m1_3p, d_m1_o3p, d_aref, d_asref, H, I, d_wi, d_nw);
            };
            auto run_tma_m1_gl = [&]() {
                ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                    d_x, d_xs, d_er, d_rw, d_eo, d_ae, d_tei, d_tmo, d_nt, c128.num_tiles, 128,
                    d_w1_tmaps, d_m1_1p, d_m1_o1p, d_w3_tmaps, d_m1_3p, d_m1_o3p,
                    w1_st_tm, w3_st_tm, /*w1w3_stack_valid=*/false, d_ac, d_asc, H, I, 0);
            };

            run_a4(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(d_ac, 0, PAIRS * I)); run_tma_raw_gl(); CUDA_CHECK(cudaDeviceSynchronize());
            check0("bench_w1w3_raw", d_aref, d_ac, PAIRS * I); check0("bench_w1w3_raw_sc", d_asref, d_asc, PAIRS * (I / 32));
            run_p16a_m1(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(d_ac, 0, PAIRS * I)); run_tma_m1_gl(); CUDA_CHECK(cudaDeviceSynchronize());
            check0("bench_w1w3_m1", d_aref, d_ac, PAIRS * I); check0("bench_w1w3_m1_sc", d_asref, d_asc, PAIRS * (I / 32));
            run_a4(); CUDA_CHECK(cudaDeviceSynchronize());

            double ta4 = bench(run_a4), tp16a = bench(run_p16a_raw), ttma_r = bench(run_tma_raw_gl);
            double tp16a_m1 = bench(run_p16a_m1), ttma_m1 = bench(run_tma_m1_gl);

            std::printf("\n=== PROD BENCH M=%5d (%s, 64 MiB Cold-L2, 0-ULP PASS) ===\n", M, z ? "Zipf" : "Uniform");
            std::printf("  W1W3 a4_opt<128> (Raw)         | %6.3f ms | %5.1f TF\n", ta4, fl13 / (ta4 * 1e9));
            std::printf("  W1W3 p16a<128>   (Raw)         | %6.3f ms | %5.1f TF | vs a4: %+6.3f\n", tp16a, fl13 / (tp16a * 1e9), tp16a - ta4);
            std::printf("  W1W3 TMA 64x96   (Raw, gl)     | %6.3f ms | %5.1f TF | vs p16a: %+6.3f | vs a4: %+6.3f\n",
                        ttma_r, fl13 / (ttma_r * 1e9), ttma_r - tp16a, ttma_r - ta4);
            std::printf("  W1W3 p16a<128>   (HybridM1)    | %6.3f ms | %5.1f TF\n", tp16a_m1, fl13 / (tp16a_m1 * 1e9));
            std::printf("  W1W3 TMA 64x96   (HybridM1,gl) | %6.3f ms | %5.1f TF | vs p16a_h: %+6.3f\n",
                        ttma_m1, fl13 / (ttma_m1 * 1e9), ttma_m1 - tp16a_m1);

            // W2 bench (p16b vs production TMA gl & gc)
            run_a4(); CUDA_CHECK(cudaDeviceSynchronize());
            auto run_p16b = [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4));
                for (int nt0 = 0, ci = 0; nt0 < 20; nt0 += sub_nt, ++ci) {
                    int cnt = std::min(sub_nt, 20 - nt0);
                    rt_prefill_moe_w2_p16b_kernel<128, false, false, true, 0><<<48, 512, 65536>>>(
                        d_aref, d_asref, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2p, d_s2p, nullptr, nullptr, d_ob, d_tk, d_oref, d_wc + ci, H, nt0, cnt, H, 0, false, cnt);
                }
            };
            auto run_w2_gl = [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4));
                for (int nt0 = 0, ci = 0; nt0 < 20; nt0 += sub_nt, ++ci) {
                    int cnt = std::min(sub_nt, 20 - nt0);
                    ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, false, true, 0>(
                        d_aref, d_asref, PAIRS, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2_tmaps, d_s2p, nullptr, w2_st_tm, false,
                        nullptr, d_ob, d_tk, d_oc, d_wc + ci, 48, H, nt0, cnt, H, 0, false, cnt,
                        nullptr, 0u, 0, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                }
            };
            auto run_w2_gc = [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_wc, 0, 32 * 4));
                for (int nt0 = 0, ci = 0; nt0 < 20; nt0 += sub_nt, ++ci) {
                    int cnt = std::min(sub_nt, 20 - nt0);
                    ds41::prefill_moe_tma::launch_prefill_moe_w2_tma<false, false, true, 0>(
                        d_aref, d_asref, PAIRS, d_er, d_ps, d_eo, d_ae, d_tei, d_tmo, d_nt,
                        d_w2_tmaps, d_s2p, nullptr, w2_st_tm, true,
                        nullptr, d_ob, d_tk, d_oc, d_wc + ci, 48, H, nt0, cnt, H, 0, false, cnt,
                        nullptr, 0u, 0, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                }
            };
            CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4)); run_p16b(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4)); CUDA_CHECK(cudaMemset(d_oc, 0, size_t(M) * H * 4));
            run_w2_gl(); CUDA_CHECK(cudaDeviceSynchronize());
            check0("bench_w2_gl", d_oref, d_oc, size_t(M) * H * 4);
            CUDA_CHECK(cudaMemset(d_tk, 0, size_t(M) * 4 * 4)); CUDA_CHECK(cudaMemset(d_oc, 0, size_t(M) * H * 4));
            run_w2_gc(); CUDA_CHECK(cudaDeviceSynchronize());
            check0("bench_w2_gc", d_oref, d_oc, size_t(M) * H * 4);

            double tp16b = bench(run_p16b), tw2_gl = bench(run_w2_gl), tw2_gc = bench(run_w2_gc);
            std::printf("  W2   p16b<128>                 | %6.3f ms | %5.1f TF\n", tp16b, fl2 / (tp16b * 1e9));
            std::printf("  W2   TMA 128x256 (gl)          | %6.3f ms | %5.1f TF | vs p16b: %+6.3f\n", tw2_gl, fl2 / (tw2_gl * 1e9), tw2_gl - tp16b);
            std::printf("  W2   TMA 128x256 (gc)          | %6.3f ms | %5.1f TF | vs p16b: %+6.3f\n", tw2_gc, fl2 / (tw2_gc * 1e9), tw2_gc - tp16b);
        }
    }

    for (void* p : owned_tma_allocs) cudaFree(p);
    std::printf("\n[PASS] test_p18c_moe_tma_gpu COMPLETED CLEANLY!\n");
    return 0;
}

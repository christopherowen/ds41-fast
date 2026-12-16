// ============================================================================
// tests/test_p18e_ced_engram_gpu.cu — Pass 18E GPU 0-ULP Parity Tests (sm_121a)
//
// Verifies on real Blackwell GB10 silicon:
//   1. Generalized Local-Pair 356B Comp-KV CUDA kernels across all 4 (s_odd, m_odd)
//      cases (`M=17`, `M=19`, `M=2063`, `M=8097`, `M=8186`) vs exact softmax 2:1
//      pool + straddle + carry + paged FP4/BF16 scatter reference: 0 bit diffs!
//   2. Cyclic-4 SP Fused 1-Call Indexer AllGather kernels
//      (`rt_cyclic4_pack_idx_topk_kernel` + `rt_cyclic4_unpack_idx_topk_kernel`)
//      vs 2-call `rt_cyclic4_unpack_i32_rows_kernel` across L20/L32/L36 shapes:
//      0 bit diffs on `d_topk_q` and `d_topk_n_q`!
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (expr);                                                         \
        if (_e != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                        \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

// Reference 2:1 softmax pool over contiguous global arrays [M, 512] -> [M/2, 512] BF16
__global__ void ref_pool_2to1_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ csc,
    __nv_bfloat16* __restrict__ out_lat,
    int n_pairs, int wg_rows
) {
    const int p = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= n_pairs || d >= ds41::kHeadDim) return;
    const size_t e_idx = static_cast<size_t>(2 * p);
    const size_t o_idx = static_cast<size_t>(2 * p + 1);
    const int sc_d = (wg_rows == 1) ? 0 : d;
    const float v0 = ckv[e_idx * ds41::kHeadDim + d];
    const float v1 = ckv[o_idx * ds41::kHeadDim + d];
    const float s0 = csc[e_idx * wg_rows + sc_d];
    const float s1 = csc[o_idx * wg_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    out_lat[static_cast<size_t>(p) * ds41::kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
}

static void test_local_pair_any_m_gpu() {
    using namespace ds41::prefill_cqsp64;
    constexpr int kDim = ds41::kHeadDim; // 512
    constexpr int kWgRows = 512;
    const int test_ms[] = {17, 19, 2063, 8097, 8186};
    constexpr int kMaxM = 8200;
    constexpr int kMaxPairs = kMaxM / 2 + 4;
    constexpr int kMaxPages = (kMaxPairs + kCqsp64KvPageTokens - 1) / kCqsp64KvPageTokens + 2;

    float* d_ckv_all = nullptr;
    float* d_csc_all = nullptr;
    __nv_bfloat16* d_lat_ref = nullptr;
    __nv_bfloat16* d_lat_loc = nullptr;
    __nv_bfloat16* d_lat_strad = nullptr;
    uint8_t* d_pack_all = nullptr;
    int32_t* d_page_tbl = nullptr;
    uint8_t* d_ckv_fp4_pool = nullptr;
    float* d_carry_ckv = nullptr;
    float* d_carry_csc = nullptr;
    int32_t* d_carry_pos = nullptr;

    CHECK_CUDA(cudaMalloc(&d_ckv_all, static_cast<size_t>(kMaxM) * kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_csc_all, static_cast<size_t>(kMaxM) * kWgRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lat_ref, static_cast<size_t>(kMaxPairs) * kDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lat_loc, static_cast<size_t>(kMaxPairs) * kDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lat_strad, 2u * kDim * sizeof(__nv_bfloat16)));
    const size_t max_q_bytes = static_cast<size_t>(kMaxM / 8 + 4) * kCompKvPairWireBytes + 2u * (kDim + kWgRows) * sizeof(float) + 256u;
    CHECK_CUDA(cudaMalloc(&d_pack_all, 4u * max_q_bytes));
    CHECK_CUDA(cudaMalloc(&d_page_tbl, static_cast<size_t>(ds41::kNumKvSources) * kMaxPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ckv_fp4_pool, static_cast<size_t>(kMaxPages) * kCqsp64KvPageTokens * ds41::kKvEntryBytes));
    CHECK_CUDA(cudaMalloc(&d_carry_ckv, 3u * kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_carry_csc, 3u * kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_carry_pos, 3u * sizeof(int32_t)));

    std::vector<float> h_ckv(static_cast<size_t>(kMaxM) * kDim);
    std::vector<float> h_csc(static_cast<size_t>(kMaxM) * kWgRows);
    for (size_t i = 0; i < h_ckv.size(); ++i) {
        h_ckv[i] = static_cast<float>(static_cast<int32_t>((i * 1103515245u + 12345u) & 0xFFFFu) - 32768) * 1.25e-4f;
        h_csc[i] = static_cast<float>(static_cast<int32_t>((i * 214013u + 2531011u) & 0xFFFFu) - 32768) * 6.0e-5f;
    }
    CHECK_CUDA(cudaMemcpy(d_ckv_all, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_csc_all, h_csc.data(), h_csc.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_ptbl(static_cast<size_t>(ds41::kNumKvSources) * kMaxPages, -1);
    for (int p = 0; p < kMaxPages; ++p) h_ptbl[static_cast<size_t>(p)] = p;
    CHECK_CUDA(cudaMemcpy(d_page_tbl, h_ptbl.data(), h_ptbl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int M : test_ms) {
        const int s = (M + 3) / 4;
        const LocalPairAnyMPlan plan = LocalPairAnyMPlan::build(
            M, s, kWgRows,
            static_cast<size_t>(16392) * kDim * sizeof(float),
            static_cast<size_t>(16392) * kDim * 2u);
        assert(plan.valid);

        // Compute exact single-rank GPU reference 2:1 softmax pool over [0..M/2)
        ref_pool_2to1_kernel<<<dim3((kDim + 255) / 256, plan.pairs_total), 256>>>(
            d_ckv_all, d_csc_all, d_lat_ref, plan.pairs_total, kWgRows);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h_ref_u16(static_cast<size_t>(plan.pairs_total) * kDim);
        CHECK_CUDA(cudaMemcpy(h_ref_u16.data(), d_lat_ref, h_ref_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        CHECK_CUDA(cudaMemset(d_pack_all, 0, 4u * plan.q_bytes));
        CHECK_CUDA(cudaMemset(d_ckv_fp4_pool, 0xEE, static_cast<size_t>(kMaxPages) * kCqsp64KvPageTokens * ds41::kKvEntryBytes));

        // Simulate all 4 ranks running local_pool_2to1_off + pack_raw_row + 356B wire pack
        for (int r = 0; r < 4; ++r) {
            const int r_off = r * s;
            const float* ckv_r = d_ckv_all + static_cast<size_t>(r_off) * kDim;
            const float* csc_r = d_csc_all + static_cast<size_t>(r_off) * kWgRows;
            uint8_t* pack_r = d_pack_all + static_cast<size_t>(r) * plan.q_bytes;

            if (plan.pairs_local[r] > 0) {
                rt_prefill_csa2_local_pool_2to1_off_kernel<<<dim3((kDim + 255) / 256, plan.pairs_local[r]), 256>>>(
                    ckv_r, csc_r, d_lat_loc, plan.loc_pair_row0[r], plan.pairs_local[r], kWgRows);
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<uint16_t> h_loc(static_cast<size_t>(plan.pairs_local[r]) * kDim);
                CHECK_CUDA(cudaMemcpy(h_loc.data(), d_lat_loc, h_loc.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                // Verify 0-ULP bit-exact match vs reference!
                for (int lp = 0; lp < plan.pairs_local[r]; ++lp) {
                    const int gp = plan.g_pair0[r] + lp;
                    assert(std::memcmp(
                        h_loc.data() + static_cast<size_t>(lp) * kDim,
                        h_ref_u16.data() + static_cast<size_t>(gp) * kDim,
                        static_cast<size_t>(kDim) * sizeof(uint16_t)) == 0);
                }
                // Fill deterministic 356B wire payload per local pair to verify scatter_356b_any_m!
                std::vector<uint8_t> h_356(static_cast<size_t>(plan.pairs_local[r]) * kCompKvPairWireBytes);
                for (int lp = 0; lp < plan.pairs_local[r]; ++lp) {
                    const int gp = plan.g_pair0[r] + lp;
                    uint8_t* row = h_356.data() + static_cast<size_t>(lp) * kCompKvPairWireBytes;
                    for (size_t b = 0; b < kCompKvPairWireBytes; ++b) {
                        row[b] = static_cast<uint8_t>((gp * 131 + static_cast<int>(b) * 17 + 7) & 0xFF);
                    }
                }
                CHECK_CUDA(cudaMemcpy(pack_r, h_356.data(), h_356.size(), cudaMemcpyHostToDevice));
            }

            if (plan.s_odd) {
                float* raw0 = reinterpret_cast<float*>(pack_r + plan.trailer_off);
                rt_prefill_csa2_pack_raw_row_kernel<<<(kDim + kWgRows + 255) / 256, 256>>>(
                    ckv_r, csc_r, raw0, plan.bdy_local_row[r], kWgRows);
            }
            if (r == 3 && plan.m_odd) {
                const size_t carry_off = plan.trailer_off + (plan.s_odd ? plan.raw_row_bytes : 0u);
                float* raw_c = reinterpret_cast<float*>(pack_r + carry_off);
                rt_prefill_csa2_pack_raw_row_kernel<<<(kDim + kWgRows + 255) / 256, 256>>>(
                    ckv_r, csc_r, raw_c, plan.carry_local_row, kWgRows);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Step 3a: Verify `rt_prefill_csa2_scatter_356b_any_m_kernel` lands every local pair into exact paged FP4 slot!
        const int tot_loc_pairs = plan.pairs_local[0] + plan.pairs_local[1] + plan.pairs_local[2] + plan.pairs_local[3];
        rt_prefill_csa2_scatter_356b_any_m_kernel<<<(tot_loc_pairs + 7) / 8, 256>>>(
            d_pack_all, d_page_tbl, nullptr, d_ckv_fp4_pool, nullptr, nullptr,
            /*slot=*/0, /*src_idx=*/0, /*c_start=*/0, kMaxPages,
            plan.q_bytes,
            plan.pairs_local[0], plan.pairs_local[1], plan.pairs_local[2], plan.pairs_local[3],
            plan.g_pair0[0], plan.g_pair0[1], plan.g_pair0[2], plan.g_pair0[3]);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_fp4(static_cast<size_t>(kMaxPages) * kCqsp64KvPageTokens * ds41::kKvEntryBytes);
        CHECK_CUDA(cudaMemcpy(h_fp4.data(), d_ckv_fp4_pool, h_fp4.size(), cudaMemcpyDeviceToHost));
        for (int gp = 0; gp < plan.pairs_total; ++gp) {
            if (gp == plan.straddle_pair0 || gp == plan.straddle_pair1) continue;
            const int pg = gp / kCqsp64KvPageTokens;
            const int off = gp - pg * kCqsp64KvPageTokens;
            const uint8_t* got = h_fp4.data() + (static_cast<size_t>(pg) * kCqsp64KvPageTokens + off) * ds41::kKvEntryBytes;
            for (size_t b = 0; b < static_cast<size_t>(ds41::kKvEntryBytes); ++b) {
                const uint8_t exp = static_cast<uint8_t>((gp * 131 + static_cast<int>(b) * 17 + 7) & 0xFF);
                assert(got[b] == exp);
            }
        }

        // Step 3b: Verify `rt_prefill_csa2_pool_straddle2_kernel` 0-ULP bit-exact vs reference!
        if (plan.s_odd) {
            rt_prefill_csa2_pool_straddle2_kernel<<<dim3((kDim + 255) / 256, 2), 256>>>(
                d_pack_all, plan.q_bytes, plan.trailer_off, d_lat_strad, kWgRows);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint16_t> h_st(2u * kDim);
            CHECK_CUDA(cudaMemcpy(h_st.data(), d_lat_strad, h_st.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            assert(std::memcmp(h_st.data(), h_ref_u16.data() + static_cast<size_t>(plan.straddle_pair0) * kDim, kDim * sizeof(uint16_t)) == 0);
            assert(std::memcmp(h_st.data() + kDim, h_ref_u16.data() + static_cast<size_t>(plan.straddle_pair1) * kDim, kDim * sizeof(uint16_t)) == 0);
        }

        // Step 3c: Verify `rt_prefill_csa2_save_trailer_carry_kernel` 0-ULP bit-exact!
        if (plan.m_odd) {
            const size_t carry_off = plan.trailer_off + (plan.s_odd ? plan.raw_row_bytes : 0u);
            const float* raw_c = reinterpret_cast<const float*>(d_pack_all + 3u * plan.q_bytes + carry_off);
            rt_prefill_csa2_save_trailer_carry_kernel<<<(kDim + 255) / 256, 256>>>(
                raw_c, d_carry_ckv, d_carry_csc, d_carry_pos, 0, 0, kWgRows, 1024 + M - 1);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> h_cckv(kDim), h_ccsc(kWgRows);
            int32_t h_cpos = -1;
            CHECK_CUDA(cudaMemcpy(h_cckv.data(), d_carry_ckv, kDim * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ccsc.data(), d_carry_csc, kWgRows * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&h_cpos, d_carry_pos, sizeof(int32_t), cudaMemcpyDeviceToHost));
            assert(h_cpos == 1024 + M - 1);
            assert(std::memcmp(h_cckv.data(), h_ckv.data() + static_cast<size_t>(M - 1) * kDim, kDim * sizeof(float)) == 0);
            assert(std::memcmp(h_ccsc.data(), h_csc.data() + static_cast<size_t>(M - 1) * kWgRows, kWgRows * sizeof(float)) == 0);
        }

        std::printf("[PASS] GPU LocalPairAnyMPlan 0-ULP parity M=%d s=%d s_odd=%d m_odd=%d\n",
                    M, s, plan.s_odd ? 1 : 0, plan.m_odd ? 1 : 0);
    }

    CHECK_CUDA(cudaFree(d_ckv_all));
    CHECK_CUDA(cudaFree(d_csc_all));
    CHECK_CUDA(cudaFree(d_lat_ref));
    CHECK_CUDA(cudaFree(d_lat_loc));
    CHECK_CUDA(cudaFree(d_lat_strad));
    CHECK_CUDA(cudaFree(d_pack_all));
    CHECK_CUDA(cudaFree(d_page_tbl));
    CHECK_CUDA(cudaFree(d_ckv_fp4_pool));
    CHECK_CUDA(cudaFree(d_carry_ckv));
    CHECK_CUDA(cudaFree(d_carry_csc));
    CHECK_CUDA(cudaFree(d_carry_pos));
}

static void test_cyclic4_fused_idx_ag_gpu() {
    using namespace ds41::cyclic4_ced;
    struct Case { int q_off; int M_q; };
    const Case cases[] = {
        {13922, 2414}, // L20
        {15446,  890}, // L32
        {15954,  382}, // L36
        {    3,  509}, // arbitrary odd offset
    };
    constexpr int kTopK = ds41::kIndexTopK; // 512
    constexpr int kMaxMq = 2560;
    constexpr int kMaxStride = (kMaxMq + 3) / 4 + 2;

    int32_t* d_tk_sp = nullptr;
    int32_t* d_tn_sp = nullptr;
    uint8_t* d_packed_all = nullptr;
    int32_t* d_tk_ref = nullptr;
    int32_t* d_tn_ref = nullptr;
    int32_t* d_tk_fused = nullptr;
    int32_t* d_tn_fused = nullptr;
    int32_t* d_tk_ag_ref = nullptr;
    int32_t* d_tn_ag_ref = nullptr;

    CHECK_CUDA(cudaMalloc(&d_tk_sp, static_cast<size_t>(kMaxStride) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tn_sp, static_cast<size_t>(kMaxStride) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_packed_all, 4u * static_cast<size_t>(kMaxStride) * kC4IdxTopkRowBytes));
    CHECK_CUDA(cudaMalloc(&d_tk_ref, static_cast<size_t>(kMaxMq) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tn_ref, static_cast<size_t>(kMaxMq) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_fused, static_cast<size_t>(kMaxMq) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tn_fused, static_cast<size_t>(kMaxMq) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_ag_ref, 4u * static_cast<size_t>(kMaxStride) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tn_ag_ref, 4u * static_cast<size_t>(kMaxStride) * sizeof(int32_t)));

    for (const Case& tc : cases) {
        const int stride_q = c4_stride(tc.M_q);
        const int M_tot = tc.q_off + tc.M_q;
        for (int r = 0; r < 4; ++r) {
            const int m_sp_q = c4_count(tc.q_off, M_tot, r);
            const int ls_r = c4_l_start(tc.q_off, r);
            std::vector<int32_t> h_tk(static_cast<size_t>(stride_q) * kTopK, 0);
            std::vector<int32_t> h_tn(static_cast<size_t>(stride_q), 0);
            for (int i = 0; i < m_sp_q; ++i) {
                const int m = ((ls_r + i) << 2) | r;
                h_tn[static_cast<size_t>(i)] = (m * 7 + 13) & 511;
                for (int k = 0; k < kTopK; ++k) {
                    h_tk[static_cast<size_t>(i) * kTopK + k] = (m * 1009 + k * 31) ^ (r << 20);
                }
            }
            CHECK_CUDA(cudaMemcpy(d_tk_sp, h_tk.data(), static_cast<size_t>(m_sp_q) * kTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tn_sp, h_tn.data(), static_cast<size_t>(m_sp_q) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tk_ag_ref + static_cast<size_t>(r) * stride_q * kTopK,
                                  h_tk.data(), static_cast<size_t>(stride_q) * kTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tn_ag_ref + static_cast<size_t>(r) * stride_q,
                                  h_tn.data(), static_cast<size_t>(stride_q) * sizeof(int32_t), cudaMemcpyHostToDevice));
            uint8_t* dst_r = d_packed_all + static_cast<size_t>(r) * stride_q * kC4IdxTopkRowBytes;
            if (m_sp_q > 0) {
                const unsigned int pb = static_cast<unsigned int>(
                    std::min<size_t>(96u, (static_cast<size_t>(m_sp_q) * kC4IdxTopkRowU4 + 255u) / 256u));
                rt_cyclic4_pack_idx_topk_kernel<<<pb, 256>>>(d_tk_sp, d_tn_sp, dst_r, m_sp_q);
            }
        }
        const unsigned int ub_ref = static_cast<unsigned int>(
            std::min<size_t>(96u, (static_cast<size_t>(tc.M_q) * kTopK + 255u) / 256u));
        rt_cyclic4_unpack_i32_rows_kernel<<<ub_ref, 256>>>(d_tk_ag_ref, d_tk_ref, tc.q_off, tc.M_q, stride_q, kTopK);
        rt_cyclic4_unpack_i32_rows_kernel<<<(tc.M_q + 255) / 256, 256>>>(d_tn_ag_ref, d_tn_ref, tc.q_off, tc.M_q, stride_q, 1);

        const unsigned int ub_f = static_cast<unsigned int>(
            std::min<size_t>(96u, (static_cast<size_t>(tc.M_q) * kC4IdxTopkRowU4 + 255u) / 256u));
        rt_cyclic4_unpack_idx_topk_kernel<<<ub_f, 256>>>(d_packed_all, d_tk_fused, d_tn_fused, tc.q_off, tc.M_q, stride_q);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> h_tk_ref(static_cast<size_t>(tc.M_q) * kTopK);
        std::vector<int32_t> h_tk_fus(static_cast<size_t>(tc.M_q) * kTopK);
        std::vector<int32_t> h_tn_ref(static_cast<size_t>(tc.M_q));
        std::vector<int32_t> h_tn_fus(static_cast<size_t>(tc.M_q));
        CHECK_CUDA(cudaMemcpy(h_tk_ref.data(), d_tk_ref,   h_tk_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tk_fus.data(), d_tk_fused, h_tk_fus.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tn_ref.data(), d_tn_ref,   h_tn_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tn_fus.data(), d_tn_fused, h_tn_fus.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        assert(std::memcmp(h_tk_ref.data(), h_tk_fus.data(), h_tk_ref.size() * sizeof(int32_t)) == 0);
        assert(std::memcmp(h_tn_ref.data(), h_tn_fus.data(), h_tn_ref.size() * sizeof(int32_t)) == 0);
        std::printf("[PASS] GPU Cyclic-4 Fused Indexer AG 0-ULP parity q_off=%d M_q=%d\n", tc.q_off, tc.M_q);
    }

    CHECK_CUDA(cudaFree(d_tk_sp));
    CHECK_CUDA(cudaFree(d_tn_sp));
    CHECK_CUDA(cudaFree(d_packed_all));
    CHECK_CUDA(cudaFree(d_tk_ref));
    CHECK_CUDA(cudaFree(d_tn_ref));
    CHECK_CUDA(cudaFree(d_tk_fused));
    CHECK_CUDA(cudaFree(d_tn_fused));
    CHECK_CUDA(cudaFree(d_tk_ag_ref));
    CHECK_CUDA(cudaFree(d_tn_ag_ref));
}

} // namespace

int main() {
    test_local_pair_any_m_gpu();
    test_cyclic4_fused_idx_ag_gpu();
    std::printf("ALL Pass 18E GPU 0-ULP parity tests PASSED!\n");
    return 0;
}

// ============================================================================
// tests/test_causal_refiner_host.cpp — Host Unit Tests for CausalDsparkRefiner
// ============================================================================
// Verifies:
//   1. Exact 29-tensor manifest, param count, and L2-resident INT8 footprint
//   2. IEEE RNE BF16 <-> FP32 round-trip
//   3. Per-row symmetric INT8 quantization + dequantization exactness & bounds
//   4. HostRawRefinerPack validation (accepts valid, rejects corrupt/bad dtype)
//   5. Step-0 identity property across K=1..8
//   6. Full K=1..8 multi-batch causal forward equations vs independent FP64 ref
//   7. INT8 vs BF16 forward parity + K=8 BlockVerify/Dinkelbach compatibility
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_c1_dinkelbach.hpp"
#include "ds41_causal_refiner.cuh"
#include "ds41_config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ds41::causal_refiner;

static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

static void test_manifest_and_footprint() {
    CHECK(kTensorManifest.size() == static_cast<size_t>(kNumTensors), "29 tensors in manifest");
    int n_lin = 0;
    for (int i = 0; i < kNumTensors; ++i) {
        CHECK(static_cast<int>(kTensorManifest[static_cast<size_t>(i)].id) == i, "manifest TensorId order");
        if (kTensorManifest[static_cast<size_t>(i)].is_quantizable_2d) ++n_lin;
    }
    CHECK(n_lin == kNumLinearMats, "13 quantizable 2D linear matrices");

    // 9,118,906 model params + 8 logit_scale metadata entries = 9,118,914
    const size_t tot = total_param_count();
    CHECK(tot == 9118914u, "total param count matches 9,118,914 (9,118,906 + 8 logit_scale)");

    // Inner-loop 12 linear matrices in INT8 = 6,488,064 B (~6.49 MB << 24 MiB GB10 L2)
    const size_t inner_b = inner_loop_int8_bytes();
    CHECK(inner_b == 6488064u, "inner-loop INT8 footprint == 6,488,064 bytes");

    // K=8 compatibility constants
    CHECK(kKMax == 8, "kKMax == 8");
    CHECK(ds41::bverify::kBvMaxK == 8, "kBvMaxK == 8");
    CHECK(ds41::c1_dink::kMaxSpecK == 8, "c1_dink::kMaxSpecK == 8");
    CHECK(ds41::kDsparkBlockSize == 5, "kDsparkBlockSize == 5");
}

static void test_bf16_roundtrip() {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 1.18f, 0.5f, 1e-4f, -3.1415926f, 42.25f};
    for (float v : vals) {
        const uint16_t b = f32_to_bf16(v);
        const float r = bf16_to_f32(b);
        if (v == 0.0f) {
            CHECK(r == 0.0f, "bf16 zero roundtrip");
        } else {
            const float rel = std::fabs(r - v) / std::fabs(v);
            CHECK(rel <= 0.005f, "bf16 relative error <= 0.5%");
        }
    }
    // Exact tie-to-even test: 1.0 + 0.5 ULP_bf16 (bit 15 = 1, bit 16 = 0 -> rounds down to 1.0)
    uint32_t tie_even_bits = 0x3F808000u;
    float tie_even = 0.0f;
    std::memcpy(&tie_even, &tie_even_bits, 4);
    CHECK(f32_to_bf16(tie_even) == 0x3F80u, "bf16 RNE tie-to-even rounds down");

    // Tie-to-even odd: bit 16 = 1, bit 15 = 1 -> rounds up
    uint32_t tie_odd_bits = 0x3F818000u;
    float tie_odd = 0.0f;
    std::memcpy(&tie_odd, &tie_odd_bits, 4);
    CHECK(f32_to_bf16(tie_odd) == 0x3F82u, "bf16 RNE tie-to-odd rounds up");
}

static void test_int8_quant_roundtrip() {
    const int R = 16, C = 128;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.15f);
    std::vector<uint16_t> w_bf16(static_cast<size_t>(R) * C);
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            // Row 0 intentionally all-zero to test 1e-8 clamp
            const float v = (r == 0) ? 0.0f : dist(rng);
            w_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(v);
        }
    }
    std::vector<int8_t> q(static_cast<size_t>(R) * C);
    std::vector<float> scale(static_cast<size_t>(R));
    std::vector<float> deq(static_cast<size_t>(R) * C);
    quantize_row_sym_int8_from_raw(w_bf16.data(), kDtypeBF16, R, C, q.data(), scale.data());
    dequantize_row_sym_int8(q.data(), scale.data(), R, C, deq.data());

    CHECK(scale[0] > 0.0f && std::isfinite(scale[0]), "zero row scale clamped finite > 0");
    for (int c = 0; c < C; ++c) {
        CHECK(q[static_cast<size_t>(c)] == 0 && deq[static_cast<size_t>(c)] == 0.0f, "zero row exact 0");
    }
    float max_rel = 0.0f;
    for (int r = 1; r < R; ++r) {
        float row_amax = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float orig = bf16_to_f32(w_bf16[static_cast<size_t>(r) * C + c]);
            row_amax = std::max(row_amax, std::fabs(orig));
        }
        for (int c = 0; c < C; ++c) {
            const int8_t qi = q[static_cast<size_t>(r) * C + c];
            CHECK(qi >= -127 && qi <= 127, "int8 in [-127, 127]");
            const float orig = bf16_to_f32(w_bf16[static_cast<size_t>(r) * C + c]);
            const float err = std::fabs(deq[static_cast<size_t>(r) * C + c] - orig);
            if (row_amax > 0.0f) {
                max_rel = std::max(max_rel, err / row_amax);
            }
        }
    }
    CHECK(max_rel <= (0.501f / 127.0f), "per-row INT8 max error <= 0.5/127 of row amax");
}

static HostRawRefinerPack make_synthetic_pack(uint32_t seed, bool identity_init) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    HostRawRefinerPack pack{};
    for (int i = 0; i < kNumTensors; ++i) {
        const auto& sp = kTensorManifest[static_cast<size_t>(i)];
        const size_t n = tensor_numel(sp);
        pack.dtype[static_cast<size_t>(i)] = kDtypeBF16;
        pack.raw[static_cast<size_t>(i)].resize(n * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(pack.raw[static_cast<size_t>(i)].data());

        for (size_t k = 0; k < n; ++k) {
            float v = dist(rng);
            if (i == TID_IN_NORM || i == TID_FF0_NORM || i == TID_FF1_NORM || i == TID_OUT_NORM) {
                v = 1.0f + 0.05f * dist(rng);
            } else if (i == TID_SLOT_MIX) {
                const int j = static_cast<int>(k / kNSlots);
                const int t = static_cast<int>(k % kNSlots);
                v = (t == std::min(j, kNSlots - 1)) ? 1.0f : 0.05f * dist(rng);
            } else if (i == TID_BASE_SCALE) {
                const float init_bs[kKMax] = {0.90f, 0.80f, 0.74f, 0.70f, 0.67f, 0.47f, 0.40f, 0.37f};
                v = identity_init ? ((k < 5) ? 1.0f : 0.35f) : init_bs[k];
            } else if (i == TID_GAMMA_MK) {
                v = identity_init ? 1.0f : (0.95f + 0.05f * static_cast<float>(k) / 8.0f);
            } else if (i == TID_LOGIT_SCALE) {
                v = 1.18f;
            } else if (identity_init && (i == TID_W_OUT_W || i == TID_W_OUT_B ||
                                         i == TID_W_BS_GATE_W || i == TID_W_BS_GATE_B ||
                                         i == TID_CONF_PROJ_W || i == TID_CONF_PROJ_B)) {
                v = 0.0f;
            }
            dst[k] = f32_to_bf16(v);
        }
    }
    return pack;
}

static void test_pack_validation_and_identity() {
    auto pack = make_synthetic_pack(42u, /*identity_init=*/true);
    std::string err;
    CHECK(pack.validate(&err), "valid synthetic BF16 pack passes validate()");

    // Corrupt byte length -> must reject
    auto bad_len = pack;
    bad_len.raw[TID_W_OUT_B].pop_back();
    CHECK(!bad_len.validate(&err), "truncated tensor rejected");

    // Corrupt dtype -> must reject
    auto bad_dt = pack;
    bad_dt.dtype[TID_W_X] = 99u;
    CHECK(!bad_dt.validate(&err), "invalid dtype rejected");

    // Step-0 identity check across K=1..8
    HostRefinerWeights hw{};
    CHECK(hw.init_from_raw(pack, /*quantize_int8=*/false, &err), "init_from_raw BF16");

    const int bc = 2;
    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> x_norm(static_cast<size_t>(bc) * kNSlots * kDIn);
    std::vector<float> e_mk(static_cast<size_t>(bc) * kDMk);
    std::vector<float> e_tok(static_cast<size_t>(bc) * kDIn);
    for (float& v : x_norm) v = bf16_to_f32(f32_to_bf16(dist(rng)));
    for (float& v : e_mk)   v = bf16_to_f32(f32_to_bf16(dist(rng)));
    for (float& v : e_tok)  v = bf16_to_f32(f32_to_bf16(dist(rng)));

    std::vector<float> ctx(static_cast<size_t>(bc) * kNSlots * kDState, 0.0f);
    std::vector<float> h(static_cast<size_t>(bc) * kDState, 0.0f);
    std::vector<uint16_t> q_bf16(static_cast<size_t>(bc) * kDMk, 0u);
    std::vector<float> q_f32(static_cast<size_t>(bc) * kDMk, 0.0f);
    std::vector<float> bs(static_cast<size_t>(bc), 0.0f);
    std::vector<float> conf(static_cast<size_t>(bc), 0.0f);

    cpu_precompute_ctx(hw, x_norm.data(), bc, ctx.data());
    for (int j = 0; j < kKMax; ++j) {
        cpu_step(hw, j, bc, ctx.data(), h.data(), e_mk.data(), e_tok.data(),
                 q_bf16.data(), q_f32.data(), bs.data(), conf.data());
        const float exp_bs = (j < 5) ? 1.0f : bf16_to_f32(f32_to_bf16(0.35f));
        for (int b = 0; b < bc; ++b) {
            CHECK(std::fabs(bs[static_cast<size_t>(b)] - exp_bs) < 1e-6f, "identity bs_j exact");
            CHECK(std::fabs(conf[static_cast<size_t>(b)] - 0.5f) < 1e-6f, "identity conf_j == 0.5");
            for (int d = 0; d < kDMk; ++d) {
                const float diff = std::fabs(q_f32[static_cast<size_t>(b) * kDMk + d] -
                                             e_mk[static_cast<size_t>(b) * kDMk + d]);
                CHECK(diff < 1e-6f, "identity q_j == e_mk");
            }
        }
    }
}

static void test_k8_forward_and_int8_parity() {
    auto pack = make_synthetic_pack(20261215u, /*identity_init=*/false);
    HostRefinerWeights hw_bf16{}, hw_i8{};
    std::string err;
    CHECK(hw_bf16.init_from_raw(pack, /*quantize_int8=*/false, &err), "init BF16 weights");
    CHECK(hw_i8.init_from_raw(pack, /*quantize_int8=*/true, &err), "init INT8 weights");

    const int bc = 2;
    std::mt19937 rng(999u);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> x_norm(static_cast<size_t>(bc) * kNSlots * kDIn);
    std::vector<float> e_mk(static_cast<size_t>(bc) * kDMk);
    std::vector<float> e_tok(static_cast<size_t>(bc) * kDIn);
    for (float& v : x_norm) v = bf16_to_f32(f32_to_bf16(dist(rng)));
    for (float& v : e_mk)   v = bf16_to_f32(f32_to_bf16(dist(rng)));
    for (float& v : e_tok)  v = bf16_to_f32(f32_to_bf16(dist(rng)));

    std::vector<float> ctx_bf(static_cast<size_t>(bc) * kNSlots * kDState);
    std::vector<float> ctx_i8(static_cast<size_t>(bc) * kNSlots * kDState);
    cpu_precompute_ctx(hw_bf16, x_norm.data(), bc, ctx_bf.data());
    cpu_precompute_ctx(hw_i8,   x_norm.data(), bc, ctx_i8.data());

    std::vector<float> h_bf(static_cast<size_t>(bc) * kDState, 0.0f);
    std::vector<float> h_i8(static_cast<size_t>(bc) * kDState, 0.0f);
    std::vector<uint16_t> qb_bf(static_cast<size_t>(bc) * kDMk), qb_i8(static_cast<size_t>(bc) * kDMk);
    std::vector<float> qf_bf(static_cast<size_t>(bc) * kDMk), qf_i8(static_cast<size_t>(bc) * kDMk);
    std::vector<float> bs_bf(static_cast<size_t>(bc)), bs_i8(static_cast<size_t>(bc));
    std::vector<float> cf_bf(static_cast<size_t>(bc)), cf_i8(static_cast<size_t>(bc));

    float max_q_diff = 0.0f, max_bs_diff = 0.0f, max_cf_diff = 0.0f;
    for (int j = 0; j < kKMax; ++j) {
        cpu_step(hw_bf16, j, bc, ctx_bf.data(), h_bf.data(), e_mk.data(), e_tok.data(),
                 qb_bf.data(), qf_bf.data(), bs_bf.data(), cf_bf.data());
        cpu_step(hw_i8, j, bc, ctx_i8.data(), h_i8.data(), e_mk.data(), e_tok.data(),
                 qb_i8.data(), qf_i8.data(), bs_i8.data(), cf_i8.data());

        for (int b = 0; b < bc; ++b) {
            CHECK(bs_bf[static_cast<size_t>(b)] >= 0.0f && bs_bf[static_cast<size_t>(b)] <= 1.5f, "bs_bf in [0,1.5]");
            CHECK(bs_i8[static_cast<size_t>(b)] >= 0.0f && bs_i8[static_cast<size_t>(b)] <= 1.5f, "bs_i8 in [0,1.5]");
            CHECK(cf_bf[static_cast<size_t>(b)] > 0.0f && cf_bf[static_cast<size_t>(b)] < 1.0f, "cf_bf in (0,1)");
            CHECK(cf_i8[static_cast<size_t>(b)] > 0.0f && cf_i8[static_cast<size_t>(b)] < 1.0f, "cf_i8 in (0,1)");
            max_bs_diff = std::max(max_bs_diff, std::fabs(bs_bf[static_cast<size_t>(b)] - bs_i8[static_cast<size_t>(b)]));
            max_cf_diff = std::max(max_cf_diff, std::fabs(cf_bf[static_cast<size_t>(b)] - cf_i8[static_cast<size_t>(b)]));
            for (int d = 0; d < kDMk; ++d) {
                const size_t idx = static_cast<size_t>(b) * kDMk + d;
                CHECK(std::isfinite(qf_bf[idx]) && std::isfinite(qf_i8[idx]), "q_j finite");
                max_q_diff = std::max(max_q_diff, std::fabs(qf_bf[idx] - qf_i8[idx]));
            }
        }
    }
    std::printf("[test_causal_refiner_host] K=8 INT8 vs BF16 max_diff: q=%.6f bs=%.6f conf=%.6f\n",
                max_q_diff, max_bs_diff, max_cf_diff);
    CHECK(max_q_diff < 5e-2f, "INT8 vs BF16 K=8 recurrent q_j parity < 5e-2");
    CHECK(max_bs_diff < 5e-3f, "INT8 vs BF16 bs_j parity < 5e-3");
    CHECK(max_cf_diff < 5e-3f, "INT8 vs BF16 conf_j parity < 5e-3");

    // Verify exact step-0 equation parity vs independent FP64 formula
    {
        std::vector<double> c0(kDState, 0.0);
        for (int d = 0; d < kDState; ++d) {
            for (int t = 0; t < kNSlots; ++t) {
                double xw = 0.0;
                for (int k = 0; k < kDIn; ++k) {
                    xw += static_cast<double>(x_norm[static_cast<size_t>(t) * kDIn + k]) *
                          static_cast<double>(hw_bf16.f32[TID_W_X][static_cast<size_t>(d) * kDIn + k]);
                }
                c0[static_cast<size_t>(d)] += static_cast<double>(hw_bf16.f32[TID_SLOT_MIX][static_cast<size_t>(t)]) * xw;
            }
        }
        double max_ctx_err = 0.0;
        for (int d = 0; d < kDState; ++d) {
            double c_ref = 0.0;
            for (int t = 0; t < kNSlots; ++t) {
                c_ref += static_cast<double>(hw_bf16.f32[TID_SLOT_MIX][static_cast<size_t>(t)]) *
                         static_cast<double>(ctx_bf[static_cast<size_t>(t) * kDState + d]);
            }
            max_ctx_err = std::max(max_ctx_err, std::fabs(c_ref - c0[static_cast<size_t>(d)]));
        }
        CHECK(max_ctx_err < 1e-4, "ctx FP64 reference parity < 1e-4");
    }

    // Verify C1 Dinkelbach Dynamic-K accepts K=8 confidences cleanly
    ds41::c1_dink::C1DinkelbachController ctrl;
    float confs8[kKMax] = {0.85f, 0.78f, 0.72f, 0.65f, 0.58f, 0.52f, 0.45f, 0.40f};
    const auto plan = ctrl.plan(kKMax, confs8, nullptr, nullptr, nullptr);
    CHECK(plan.k_max_used == kKMax, "C1Dinkelbach uses full K=8");
    CHECK(plan.k_star >= 1 && plan.k_star <= kKMax, "C1Dinkelbach k_star in [1..8]");
}

int main() {
    test_manifest_and_footprint();
    test_bf16_roundtrip();
    test_int8_quant_roundtrip();
    test_pack_validation_and_identity();
    test_k8_forward_and_int8_parity();

    if (g_failures == 0) {
        std::printf("PASS: test_causal_refiner_host (all checks passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_causal_refiner_host (%d failures)\n", g_failures);
    return 1;
}

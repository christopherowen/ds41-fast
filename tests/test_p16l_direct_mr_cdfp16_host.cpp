// ============================================================================
// tests/test_p16l_direct_mr_cdfp16_host.cpp — Pass 16L Host Unit Test Suite
//   Verifies Strict 0-ULP Piggyback Certified Direct-MR CDFP-16 W2 Codec:
//     1. Exhaustive tagged residual FP32 bit-exact reconstruction (all exp/mant/specials)
//     2. Planner & bounds fallback guards (4K/8K/16K, Split-AB, odd-M, D1 20x256 FP32)
//     3. Fail-closed ClusterCollectiveCaps agreement for kClusterCapW2DirectMrCdfp16
//     4. End-to-end 4-rank piggyback protocol 0-ULP bit-exactness across realistic W2,
//        IID Gaussian, adversarial midpoints/cancellation/100%-hard-escape (sparse + dense),
//        odd-M padding (M % 4 != 0), and Mode 1 Split-AB!
//     5. Header ABI compatibility with RingVarSliceHeader and env defaults.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41::cdfp16;
using namespace ds41::prefill_p16b;
using namespace ds41::prefill_p16l;

static void test_tagged_residual_bit_exactness() {
    std::mt19937 rng(20261216u);
    size_t checked = 0u;
    size_t extra_count = 0u;

    auto verify_one = [&](uint32_t raw, uint8_t emax) {
        const uint16_t c16 = encode_elem(raw, emax);
        uint16_t rv = 0u, ev = 0u;
        const bool need_ex = encode_tagged_res16(raw, c16, rv, ev);
        if (need_ex) ++extra_count;
        const uint32_t got = reconstruct_exact_u32_tagged(c16, emax, rv, need_ex ? ev : static_cast<uint16_t>(0xBEEFu));
        if (got != raw) {
            std::fprintf(stderr,
                "[FAIL] tagged reconstruct mismatch raw=0x%08x emax=%u c16=0x%04x rv=0x%04x ev=0x%04x got=0x%08x\n",
                raw, static_cast<unsigned>(emax), c16, rv, ev, got);
            std::exit(1);
        }
        ++checked;
    };

    // 1. All edge patterns across representative emax values (0, 1, 7, 13, 14, 127, 200, 254)
    const uint8_t emaxes[] = {0u, 1u, 2u, 7u, 13u, 14u, 64u, 127u, 200u, 254u};
    const uint32_t mant_pats[] = {
        0x000000u, 0x000001u, 0x0007FFu, 0x000800u,
        0x003FFFu, 0x004000u, 0x3FFFFFu, 0x7FFFFFu,
        0x2A5A5Au, 0x55AA55u
    };
    for (uint8_t em : emaxes) {
        // Signed zeros, subnormals, Inf, NaN payloads
        verify_one(0x00000000u, em);
        verify_one(0x80000000u, em);
        for (uint32_t mp : mant_pats) {
            verify_one(mp, em);
            verify_one(0x80000000u | mp, em);
            verify_one(0x7F800000u | mp, em);
            verify_one(0xFF800000u | mp, em);
        }
        // Every valid exponent <= em (normals across delta 0..254)
        for (uint32_t exp = 1u; exp <= static_cast<uint32_t>(em); ++exp) {
            for (uint32_t mp : mant_pats) {
                verify_one((exp << 23) | mp, em);
                verify_one(0x80000000u | (exp << 23) | mp, em);
            }
        }
    }

    // 2. Random 500K block-32 encoded vectors
    for (size_t blk = 0; blk < 16384u; ++blk) {
        uint32_t vals[32];
        uint32_t em = 0u;
        for (int i = 0; i < 32; ++i) {
            vals[i] = rng();
            const uint32_t ex = (vals[i] >> 23) & 0xFFu;
            if (ex >= 1u && ex <= 254u && ex > em) em = ex;
        }
        for (int i = 0; i < 32; ++i) {
            verify_one(vals[i], static_cast<uint8_t>(em));
        }
    }
    std::printf("[PASS] test_tagged_residual_bit_exactness (checked=%zu, extras=%zu, diffs=0)\n",
                checked, extra_count);
}

static void test_planner_and_bounds() {
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr size_t k12MiB = 12u * 1024u * 1024u;
    constexpr size_t kCap1M = 1048576u;

    // 1. 16K contiguous -> 20 x 256 (18 CDFP-16 + 2 FP32, max_slice = 8.125 MiB <= 12 MiB!)
    {
        auto p16k = plan_w2_direct_mr_cdfp16(16384, H, k12MiB, kCap1M);
        assert(p16k.valid);
        assert(p16k.num_bands == 20);
        assert(p16k.cdfp16_bands == 18);
        assert(p16k.fp32_tail_bands == 2);
        assert(p16k.band_cols == 256);
        assert(p16k.sub_nt == 1);
        assert(p16k.q_rows == 4096);
        assert(p16k.q_elems == 1048576u);
        assert(p16k.max_slice_bytes <= k12MiB);
        assert(p16k.max_slice_bytes == p16l_max_slice_bytes(1048576u));
        assert(p16k.pad_zero_count == 0u);
    }
    // 2. 16K Mode 1 Split-AB (8192 + 8192) -> 20 x 256!
    {
        auto pm1 = plan_w2_direct_mr_cdfp16(16384, H, k12MiB, kCap1M, 8192, 8192);
        assert(pm1.valid);
        assert(pm1.num_bands == 20);
        assert(pm1.split_m_a == 8192);
        assert(pm1.split_ma_sp == 2048);
        assert(pm1.split_mb_sp == 2048);
        assert(pm1.q_elems == 1048576u);
        assert(pm1.max_slice_bytes <= k12MiB);
    }
    // 3. 8K & 4K contiguous
    {
        auto p8k = plan_w2_direct_mr_cdfp16(8192, H, k12MiB, kCap1M);
        assert(p8k.valid);
        assert(p8k.num_bands == 10);
        assert(p8k.band_cols == 512);
        assert(p8k.q_elems == 1048576u);
        assert(p8k.max_slice_bytes <= k12MiB);
    }
    {
        auto p4k = plan_w2_direct_mr_cdfp16(4096, H, k12MiB, kCap1M);
        assert(p4k.valid);
        assert(p4k.num_bands == 5);
        assert(p4k.band_cols == 1024);
        assert(p4k.q_elems == 1048576u);
        assert(p4k.max_slice_bytes <= k12MiB);
    }
    // 4. Design D1: Pass 16B FP32 planner now supports preferred_bands = 20 (20 x 256 @ 16K!)
    {
        auto d1 = plan_w2_direct_mr_bands(16384, H, k12MiB, 0, 0, 20);
        assert(d1.valid);
        assert(d1.num_bands == 20);
        assert(d1.band_cols == 256);
        assert(d1.sub_nt == 1);
        assert(d1.q_bytes == 4u * 1024u * 1024u);
    }
    // 5. Odd M padding math (16385..16387 fit when ws_cap_q_elems covers 4097*256)
    for (int odd_m : {4097, 4098, 4099, 8193, 8195}) {
        auto po = plan_w2_direct_mr_cdfp16(odd_m, H, k12MiB, kCap1M);
        assert(po.valid);
        const int qr = (odd_m + 3) / 4;
        const int pad = qr * 4 - odd_m;
        assert(po.q_rows == qr);
        assert(po.pad_zero_rows == pad);
        assert(po.pad_zero_start_elem + po.pad_zero_count == po.q_elems);
        assert((po.pad_zero_start_elem % 256u) == 0u);
        assert((po.pad_zero_count % 256u) == 0u);
    }
    // 6. Fail-closed bounds guards
    {
        auto p_small_mr = plan_w2_direct_mr_cdfp16(16384, H, 4u * 1024u * 1024u, kCap1M);
        assert(!p_small_mr.valid); // 8.125 MiB > 4 MiB -> fail closed!
        auto p_small_ws = plan_w2_direct_mr_cdfp16(16384, H, k12MiB, 524288u);
        assert(!p_small_ws.valid); // 1M > 512K ws cap -> fail closed!
        auto p_tiny_m = plan_w2_direct_mr_cdfp16(8, H, k12MiB, kCap1M);
        assert(!p_tiny_m.valid);
        auto p_bad_split = plan_w2_direct_mr_cdfp16(8192, H, k12MiB, kCap1M, 4094, 4098);
        assert(!p_bad_split.valid);
    }
    std::printf("[PASS] test_planner_and_bounds\n");
}

static void test_cluster_cap_agreement() {
    using namespace ds41::comm;
    ClusterCollectiveCaps caps[4]{};
    for (int r = 0; r < 4; ++r) {
        caps[r].magic = kClusterCapsMagic;
        caps[r].ring_max_elems = 1024u * 5120u;
        caps[r].flags = kClusterCapRingDirect | kClusterCapRingZeroCopy |
                        kClusterCapSpPrefill | kClusterCapRingPrefillRs |
                        kClusterCapW2DirectMrCdfp16;
    }
    ClusterCollectiveCaps agreed{};
    bool mismatch = false;
    assert(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    assert(!mismatch);
    assert((agreed.flags & kClusterCapW2DirectMrCdfp16) != 0u);

    // 1 rank turns off W2DirectMrCdfp16 -> all 4 ranks agree OFF!
    caps[2].flags &= ~kClusterCapW2DirectMrCdfp16;
    assert(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    assert(mismatch);
    assert((agreed.flags & kClusterCapW2DirectMrCdfp16) == 0u);

    // Full kClusterCapValidMask agrees cleanly with zero mismatch
    for (int r = 0; r < 4; ++r) {
        caps[r].flags = kClusterCapValidMask;
    }
    assert(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    assert(!mismatch);
    assert((agreed.flags & kClusterCapW2DirectMrCdfp16) != 0u);

    // Missing RingZeroCopy clears W2DirectMrCdfp16
    for (int r = 0; r < 4; ++r) {
        caps[r].flags = kClusterCapRingDirect | kClusterCapSpPrefill |
                        kClusterCapRingPrefillRs | kClusterCapW2DirectMrCdfp16;
    }
    assert(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    assert((agreed.flags & kClusterCapW2DirectMrCdfp16) == 0u);
    std::printf("[PASS] test_cluster_cap_agreement\n");
}

static void run_4rank_exact_case(
    const char* name,
    const std::vector<float> r_in[4],
    int M,
    int H,
    int split_ma = 0,
    int split_mb = 0,
    int preferred_bands = 20
) {
    auto plan = plan_w2_direct_mr_cdfp16(M, H, 12u * 1024u * 1024u, 1048576u, split_ma, split_mb, preferred_bands);
    assert(plan.valid);

    const float* in_ptrs[4]{r_in[0].data(), r_in[1].data(), r_in[2].data(), r_in[3].data()};
    std::vector<uint16_t> out_a[4], out_b[4];
    uint16_t* a_ptrs[4]{};
    uint16_t* b_ptrs[4]{};
    for (int r = 0; r < 4; ++r) {
        if (split_ma > 0) {
            out_a[r].assign(static_cast<size_t>(plan.split_ma_sp) * static_cast<size_t>(H), 0xBEEFu);
            out_b[r].assign(static_cast<size_t>(plan.split_mb_sp) * static_cast<size_t>(H), 0xBEEFu);
            a_ptrs[r] = out_a[r].data();
            b_ptrs[r] = out_b[r].data();
        } else {
            out_a[r].assign(static_cast<size_t>(plan.q_rows) * static_cast<size_t>(H), 0xBEEFu);
            a_ptrs[r] = out_a[r].data();
            b_ptrs[r] = nullptr;
        }
    }

    P16lSimStats st{};
    const bool ok = simulate_p16l_piggyback_4rank_host(in_ptrs, M, H, plan, a_ptrs, b_ptrs, &st);
    assert(ok);

    // Verify 0 / N BF16 bit diffs vs exact FP32 canonical tree across ALL 4 ranks & ALL rows!
    size_t diffs = 0u;
    size_t total_checked = 0u;
    for (int r = 0; r < 4; ++r) {
        for (int lr = 0; lr < plan.q_rows; ++lr) {
            int tok = -1;
            const uint16_t* got_row = nullptr;
            if (split_ma > 0) {
                if (lr < plan.split_ma_sp) {
                    tok = r * plan.split_ma_sp + lr;
                    got_row = out_a[r].data() + static_cast<size_t>(lr) * static_cast<size_t>(H);
                } else {
                    const int lb = lr - plan.split_ma_sp;
                    tok = split_ma + r * plan.split_mb_sp + lb;
                    got_row = out_b[r].data() + static_cast<size_t>(lb) * static_cast<size_t>(H);
                }
            } else {
                tok = r * plan.q_rows + lr;
                got_row = out_a[r].data() + static_cast<size_t>(lr) * static_cast<size_t>(H);
            }
            for (int c = 0; c < H; ++c) {
                float x[4]{0.0f, 0.0f, 0.0f, 0.0f};
                if (tok < M) {
                    for (int rr = 0; rr < 4; ++rr) {
                        x[rr] = r_in[rr][static_cast<size_t>(tok) * static_cast<size_t>(H) + static_cast<size_t>(c)];
                    }
                }
                const uint16_t exp = reduce4_exact_bf16_bits(x[0], x[1], x[2], x[3]);
                if (got_row[c] != exp) {
                    if (diffs < 8u) {
                        std::fprintf(stderr,
                            "[FAIL] %s rank=%d lr=%d tok=%d col=%d got=0x%04x exp=0x%04x\n",
                            name, r, lr, tok, c, got_row[c], exp);
                    }
                    ++diffs;
                }
                ++total_checked;
            }
        }
    }
    if (diffs != 0u) {
        std::fprintf(stderr, "[FAIL] %s: %zu / %zu bit diffs!\n", name, diffs, total_checked);
        std::exit(1);
    }
    // Tail reduction relative to Pass 16B's 10-band FP32 last band (2x q_elems when B=20)
    const double p16b_10b_tail_bytes = static_cast<double>(plan.q_elems) * 4.0 * 3.0 * plan.num_bands / 10.0;
    const double tail_vs_16b_pct = 100.0 * (1.0 - static_cast<double>(st.last_band_p16l_bytes) / p16b_10b_tail_bytes);
    std::printf("[PASS] %-30s M=%-4d B=%-2d diffs=0/%zu cert=%5.2f%% wire=-%4.1f%% tail_vs_10band=%+.1f%% dense_ex=%zu\n",
                name, M, plan.num_bands, total_checked, st.cert_rate * 100.0,
                st.wire_reduction_pct, -tail_vs_16b_pct, st.dense_extra_slices);
}

static void test_4rank_piggyback_0ulp() {
    constexpr int H = ds41::kHiddenSize; // 5120
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // 1. Realistic correlated MoE W2 (M=256, H=5120, 20x256 bands)
    {
        const int M = 256;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) r[k].resize(static_cast<size_t>(M) * H);
        for (size_t i = 0; i < static_cast<size_t>(M) * H; ++i) {
            const float ch_scale = ((i & 63u) == 7u) ? 4.0f : (((i & 15u) == 0u) ? 0.25f : 1.0f);
            const float shared = norm(rng) * ch_scale;
            for (int k = 0; k < 4; ++k) {
                const float p = uni(rng);
                r[k][i] = (p < 0.02f) ? ((p < 0.01f) ? 0.0f : -0.0f) : (shared + norm(rng) * (0.25f * ch_scale));
            }
        }
        run_4rank_exact_case("realistic_moe_w2_20x256", r, M, H, 0, 0, 20);
    }

    // 2. IID Gaussian (higher cancellation, M=128, H=5120, 20x256 bands)
    {
        const int M = 128;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < r[k].size(); ++i) r[k][i] = norm(rng);
        }
        run_4rank_exact_case("iid_gaussian_20x256", r, M, H, 0, 0, 20);
    }

    // 3. Adversarial: BF16 midpoints + exact cancellation + 100%-escape dense extra16 trigger!
    {
        const int M = 64;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) r[k].resize(static_cast<size_t>(M) * H);
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < H; ++col) {
                const size_t idx = static_cast<size_t>(row) * H + static_cast<size_t>(col);
                const int band = col / 256;
                if (band == 3) {
                    // Force 100% hard-escape / subnormal -> triggers DENSE extra16 path!
                    r[0][idx] = u32_to_f32(0x00000001u + static_cast<uint32_t>((idx & 0x7Fu)));
                    r[1][idx] = u32_to_f32(0x80000001u + static_cast<uint32_t>((idx & 0x3Fu)));
                    r[2][idx] = ((idx & 3u) == 0u) ? u32_to_f32(0x7F800000u) : u32_to_f32(0x00400000u);
                    r[3][idx] = ((idx & 7u) == 0u) ? u32_to_f32(0x7FC01234u) : u32_to_f32(0x80400000u);
                } else if (band == 5) {
                    // Exact cancellation + 1-ULP FP32 perturbation
                    r[0][idx] = -1.0f;
                    r[1][idx] = ((idx & 1u) == 0u) ? 1.0f : u32_to_f32(0x3F800001u);
                    r[2][idx] = 0.0f;
                    r[3][idx] = -0.0f;
                } else if (band == 7) {
                    // Exact BF16 midpoint boundary (0x3F808000 = 1.0 + 0.5 ULP_bf16)
                    r[0][idx] = 0.5f;
                    r[1][idx] = 0.5f;
                    r[2][idx] = u32_to_f32(0x37800000u); // 2^-16 = exact half-ULP of 1.0 in BF16!
                    r[3][idx] = ((idx & 1u) == 0u) ? u32_to_f32(0x33800000u) : u32_to_f32(0xB3800000u);
                } else {
                    // Huge intra-block dynamic range (1e6 + 1e-6 -> triggers kMantBoundedTiny!)
                    r[0][idx] = ((col & 31) == 0) ? 1.0e6f : 1.0e-6f * (1.0f + norm(rng));
                    r[1][idx] = norm(rng);
                    r[2][idx] = -r[1][idx] + 1.0e-5f * norm(rng);
                    r[3][idx] = ((col & 7) == 0) ? -0.0f : norm(rng) * 0.01f;
                }
            }
        }
        run_4rank_exact_case("adversarial_dense_cancel_nan", r, M, H, 0, 0, 20);
    }

    // 4. Odd M (M % 4 != 0 -> M = 129, 130, 131) verifying Rank-3 padding rows!
    for (int odd_m : {129, 130, 131}) {
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(static_cast<size_t>(odd_m) * H);
            for (size_t i = 0; i < r[k].size(); ++i) r[k][i] = norm(rng);
        }
        char tag[64];
        std::snprintf(tag, sizeof(tag), "odd_m_%d_10x512", odd_m);
        run_4rank_exact_case(tag, r, odd_m, H, 0, 0, 10);
    }

    // 5. Mode 1 Split-AB (Ma=64, Mb=96 -> Ma_sp=16, Mb_sp=24, q_rows=40)
    {
        const int Ma = 64, Mb = 96, M = Ma + Mb;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < r[k].size(); ++i) r[k][i] = norm(rng);
        }
        run_4rank_exact_case("mode1_split_ab_5x1024", r, M, H, Ma, Mb, 5);
        run_4rank_exact_case("mode1_split_ab_20x256", r, M, H, Ma, Mb, 20);
    }
}

static void test_abi_and_env() {
    static_assert(sizeof(P16lPiggybackHeader) == 128u, "128B piggyback header");
    static_assert(offsetof(P16lPiggybackHeader, magic) == offsetof(ds41::comm::RingVarSliceHeader, magic), "magic off");
    static_assert(offsetof(P16lPiggybackHeader, total_bytes) == offsetof(ds41::comm::RingVarSliceHeader, total_bytes), "total_bytes off");
    static_assert(offsetof(P16lPiggybackHeader, flags) == offsetof(ds41::comm::RingVarSliceHeader, meta0), "meta0 off");
    static_assert(offsetof(P16lPiggybackHeader, band_idx) == offsetof(ds41::comm::RingVarSliceHeader, meta1), "meta1 off");
    static_assert(kP16lVarSliceMagic == ds41::comm::kRingVarSliceMagic, "VAR1 magic match");

    unsetenv("DS41_W2_DIRECT_MR_CDFP16");
    assert(env_w2_direct_mr_cdfp16() == false); // Opt-in 0 by default!
    setenv("DS41_W2_DIRECT_MR_CDFP16", "1", 1);
    assert(env_w2_direct_mr_cdfp16() == true);
    setenv("DS41_W2_DIRECT_MR_CDFP16", "0", 1);
    assert(env_w2_direct_mr_cdfp16() == false);
    unsetenv("DS41_W2_DIRECT_MR_CDFP16");
    std::printf("[PASS] test_abi_and_env\n");
}

int main() {
    test_abi_and_env();
    test_tagged_residual_bit_exactness();
    test_planner_and_bounds();
    test_cluster_cap_agreement();
    test_4rank_piggyback_0ulp();
    std::printf("ALL PASS 16L DIRECT-MR CDFP-16 HOST TESTS PASSED (0 ULP)!\n");
    return 0;
}

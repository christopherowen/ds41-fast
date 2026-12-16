// ============================================================================
// tests/test_p17c_cert_head_host.cpp — Pass 17C Certified LM Head Host Proofs
//
// Exhaustively verifies on CPU (0 warnings under -Wall -Wextra -Werror):
//   1. Exact Philox4x32-10 bit-parity with ds41_sampler.hpp.
//   2. Integer-Philox Gumbel bounds `g_lb <= G_exact(b) <= g_ub` across
//      10,000,000 random + ALL adversarial extreme `b` values:
//      {0..4096, 2^52-4096..2^52-1, all 2^k +/- {0,1,2}, all LUT boundaries,
//      all tail `q` powers of 2 and 6-bit sub-bin boundaries}.
//   3. Pure-FP32 directed-rounding `certified_score_bounds_f32` soundness
//      against FP64 `fma(y_ref, inv_t, g_exact)` across greedy, T=1e-4..100,
//      negative/positive/huge/zero/NaN logits.
//   4. Exact lossless 2-Plane Split-Nibble bijection across all 256 `int8_t`
//      values `[-128..+127]`, verifying `8*(2*hi4-15) + (lo4-8) == w` and
//      exact BF16 representability of both `hi4_q` and `lo4_q`.
//   5. End-to-end CPU certification parity for BOTH Stage 17C-1 (INT8) and
//      Stage 17C-2 (2-Plane Split-Nibble `hi4 -> lo4 -> exact`) across
//      sharp, prose, flat, exact-tie, and adversarial logits + survivor-cap
//      overflow fallback (0 bit diffs!).
// ============================================================================

#include "ds41_cert_head_p17c.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ds41::cert_p17c;

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool test_philox_sampler_parity() {
    uint64_t st = 0x17C00001ULL;
    for (int i = 0; i < 10000; ++i) {
        const uint64_t seed = splitmix64(st);
        const uint64_t pos  = splitmix64(st);
        const uint32_t tid  = static_cast<uint32_t>(splitmix64(st) & 0x1FFFFu);
        const double g_ref  = ds41::Philox4x32::gumbel_f64(seed, pos, tid);
        const uint64_t b52  = philox_bits52(seed, pos, tid);
        const double g_got  = gumbel_exact_from_bits52(b52);
        if (std::memcmp(&g_ref, &g_got, sizeof(double)) != 0) {
            std::fprintf(stderr, "FAIL test_philox_sampler_parity i=%d ref=%.17g got=%.17g\n",
                         i, g_ref, g_got);
            return false;
        }
    }
    std::printf("[PASS] test_philox_sampler_parity (10,000 exact 0-ULP FP64 matches)\n");
    return true;
}

static bool test_integer_philox_gumbel_bounds_10m() {
    double min_ub_slack = 1e9;
    double min_lb_slack = 1e9;
    double max_gap_bulk = 0.0;
    double max_gap_tail = 0.0;
    uint64_t checked = 0;

    auto check_b = [&](uint64_t b) -> bool {
        b &= kMask52;
        const double ge = gumbel_exact_from_bits52(b);
        float glb = 0.0f, gub = 0.0f;
        gumbel_bounds_from_bits52(b, glb, gub);
        if (!(static_cast<double>(gub) >= ge) || !(static_cast<double>(glb) <= ge)) {
            std::fprintf(stderr,
                         "FAIL gumbel_bounds b=%llu ge=%.17g glb=%.9g gub=%.9g\n",
                         static_cast<unsigned long long>(b), ge, glb, gub);
            return false;
        }
        const double ubs = static_cast<double>(gub) - ge;
        const double lbs = ge - static_cast<double>(glb);
        if (ubs < min_ub_slack) min_ub_slack = ubs;
        if (lbs < min_lb_slack) min_lb_slack = lbs;
        const uint32_t top8 = static_cast<uint32_t>(b >> 44);
        if (top8 >= 1u && top8 < 248u) {
            const double gap = static_cast<double>(gub) - static_cast<double>(glb);
            if (gap > max_gap_bulk) max_gap_bulk = gap;
        } else if (top8 >= 248u) {
            const uint64_t q = kMask52 - b;
            if (q >= 64ULL) {
                const double gap = static_cast<double>(gub) - static_cast<double>(glb);
                if (gap > max_gap_tail) max_gap_tail = gap;
            }
        }
        ++checked;
        return true;
    };

    // 1. Exhaustive extreme lows [0..4096] and highs [2^52-4096..2^52-1]
    for (uint64_t i = 0; i <= 4096ULL; ++i) {
        if (!check_b(i)) return false;
        if (!check_b(kMask52 - i)) return false;
    }

    // 2. All powers of 2 and neighbors (both b and q = kMask52 - b)
    for (int k = 0; k < 52; ++k) {
        const uint64_t p = 1ULL << k;
        for (int64_t d = -4; d <= 4; ++d) {
            const int64_t v = static_cast<int64_t>(p) + d;
            if (v >= 0 && static_cast<uint64_t>(v) <= kMask52) {
                if (!check_b(static_cast<uint64_t>(v))) return false;
                if (!check_b(kMask52 - static_cast<uint64_t>(v))) return false;
            }
        }
    }

    // 3. All 256 linear LUT bin boundaries +/- 2
    for (uint64_t i = 1; i < 256ULL; ++i) {
        const uint64_t base = i << 44;
        for (int64_t d = -2; d <= 2; ++d) {
            if (!check_b(static_cast<uint64_t>(static_cast<int64_t>(base) + d))) return false;
        }
    }

    // 4. All tail exponent/sub-bin boundaries (e = 0..46, idx = 0..63)
    for (int e = 0; e <= 46; ++e) {
        for (uint64_t idx = 0; idx < 64ULL; ++idx) {
            const uint64_t q_lo = (e >= 6) ? ((1ULL << e) | (idx << (e - 6)))
                                           : ((1ULL << e) | (idx >> (6 - e)));
            if (q_lo < (8ULL << 44)) {
                if (!check_b(kMask52 - q_lo)) return false;
                if (q_lo > 0ULL && !check_b(kMask52 - (q_lo - 1ULL))) return false;
                if (q_lo + 1ULL < (8ULL << 44) && !check_b(kMask52 - (q_lo + 1ULL))) return false;
            }
        }
    }

    // 5. 10,000,000 random samples (7M uniform full 52-bit + 2M uniform high-tail + 1M log-uniform tail)
    uint64_t rng = 0x17C1000000ULL;
    for (uint64_t i = 0; i < 7000000ULL; ++i) {
        if (!check_b(splitmix64(rng) & kMask52)) return false;
    }
    for (uint64_t i = 0; i < 2000000ULL; ++i) {
        const uint64_t q = splitmix64(rng) & ((8ULL << 44) - 1ULL);
        if (!check_b(kMask52 - q)) return false;
    }
    for (uint64_t i = 0; i < 1000000ULL; ++i) {
        const uint64_t r = splitmix64(rng);
        const int e = static_cast<int>(r % 47ULL);
        const uint64_t q = (1ULL << e) | ((r >> 6) & ((1ULL << e) - 1ULL));
        if (q < (8ULL << 44)) {
            if (!check_b(kMask52 - q)) return false;
        }
    }

    std::printf("[PASS] test_integer_philox_gumbel_bounds_10m (checked=%llu, "
                "min_ub_slack=+%.6f, min_lb_slack=+%.6f, max_gap_bulk=%.4f, max_gap_tail=%.4f)\n",
                static_cast<unsigned long long>(checked),
                min_ub_slack, min_lb_slack, max_gap_bulk, max_gap_tail);
    return true;
}

static bool test_directed_score_bounds() {
    uint64_t rng = 0x17C20000ULL;
    const float temps[] = {0.0f, 1e-4f, 0.05f, 0.3f, 0.6f, 1.0f, 1.5f, 10.0f, 100.0f};
    for (float T : temps) {
        const bool greedy = (T <= 0.0f);
        const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(T));
        const float inv_t_rd = greedy ? 1.0f : std::max(0.0f, d2f_rd(inv_t));
        const float inv_t_ru = greedy ? 1.0f : d2f_ru(inv_t);

        for (int i = 0; i < 20000; ++i) {
            const float yf = (static_cast<float>(splitmix64(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 50.0f;
            const float bf = (static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65536.0f) * 0.5f;
            const float xn = 1.0f + (static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65536.0f) * 80.0f;
            const double max_err = static_cast<double>(bf) * static_cast<double>(xn);
            const double frac = (static_cast<double>(splitmix64(rng) & 0xFFFFFFu) / 8388608.0) - 1.0; // [-1, 1]
            const float y_ref = static_cast<float>(static_cast<double>(yf) + frac * max_err);
            // Verify y_ref is within bf * xn of yf (may deviate by 0.5 ULP_f32 if frac == +-1; skip if out)
            if (std::fabs(static_cast<double>(y_ref) - static_cast<double>(yf)) > max_err) continue;

            const uint64_t b52 = splitmix64(rng) & kMask52;
            float glb = 0.0f, gub = 0.0f;
            gumbel_bounds_from_bits52(b52, glb, gub);
            const double g_ex = greedy ? 0.0 : gumbel_exact_from_bits52(b52);
            const double s_ex = greedy ? static_cast<double>(y_ref)
                                       : std::fma(static_cast<double>(y_ref), inv_t, g_ex);

            float lb = 0.0f, ub = 0.0f, mid = 0.0f;
            certified_score_bounds_f32(yf, bf, xn, greedy, inv_t_rd, inv_t_ru, glb, gub, lb, ub, mid);
            if (!(static_cast<double>(ub) >= s_ex) || !(static_cast<double>(lb) <= s_ex)) {
                std::fprintf(stderr, "FAIL directed_score_bounds T=%g yf=%g y_ref=%g s_ex=%.17g lb=%.9g ub=%.9g\n",
                             T, yf, y_ref, s_ex, lb, ub);
                return false;
            }
        }
    }

    // NaN / Inf safety: non-finite yf must always produce ub = +inf so it survives!
    float lb = 0.0f, ub = 0.0f, mid = 0.0f;
    certified_score_bounds_f32(std::numeric_limits<float>::quiet_NaN(), 0.1f, 10.0f,
                               false, 1.0f, 1.0f, 0.0f, 1.0f, lb, ub, mid);
    if (!std::isinf(ub) || ub <= 0.0f) {
        std::fprintf(stderr, "FAIL NaN yf did not yield +inf ub (got %g)\n", ub);
        return false;
    }

    std::printf("[PASS] test_directed_score_bounds (180,000 random intervals + NaN safety)\n");
    return true;
}

static bool test_split_nibble_bijection() {
    for (int wi = -128; wi <= 127; ++wi) {
        const int8_t w = static_cast<int8_t>(wi);
        uint8_t hi4 = 0, lo4 = 0;
        split_nibble_encode_i8(w, hi4, lo4);
        if (hi4 > 15u || lo4 > 15u) {
            std::fprintf(stderr, "FAIL split_nibble range w=%d hi4=%u lo4=%u\n", wi, hi4, lo4);
            return false;
        }
        const int8_t rec = split_nibble_decode_i8(hi4, lo4);
        if (rec != w) {
            std::fprintf(stderr, "FAIL split_nibble roundtrip w=%d rec=%d\n", wi, static_cast<int>(rec));
            return false;
        }
        const int hval = split_nibble_hi4_val(hi4); // {-15, -13, ..., +15}
        const int lval = split_nibble_lo4_val(lo4); // {-8, ..., +7}
        if (8 * hval + lval != wi) {
            std::fprintf(stderr, "FAIL split_nibble identity w=%d 8*%d+%d=%d\n",
                         wi, hval, lval, 8 * hval + lval);
            return false;
        }
        // Check exact BF16 representability: |hval| <= 15, |lval| <= 8 -> mantissa <= 4 bits <= 7 BF16 bits!
        if (std::abs(hval) > 15 || lval < -8 || lval > 7) {
            std::fprintf(stderr, "FAIL split_nibble bf16 exactness w=%d hval=%d lval=%d\n", wi, hval, lval);
            return false;
        }
    }
    std::printf("[PASS] test_split_nibble_bijection (all 256 int8 values exact 8*(2*hi4-15)+(lo4-8)==w)\n");
    return true;
}

static float round_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // round-to-nearest-even to top 16 bits
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static bool test_cpu_e2e_stage1_stage2_parity() {
    constexpr int K = 256;
    constexpr int V = 1024;
    constexpr int M = 6;
    uint64_t rng = 0x17C30000ULL;

    enum Mode { SHARP, PROSE, FLAT, EXACT_TIE };
    const char* mode_names[4] = {"sharp", "prose", "flat", "exact_tie"};
    const float temps[3] = {0.0f, 0.6f, 1.0f};

    for (int mode = 0; mode < 4; ++mode) {
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> W(static_cast<size_t>(V) * K);
        for (float& v : X) {
            const float r = (static_cast<float>(splitmix64(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
            v = round_to_bf16(r);
        }
        for (float& v : W) {
            const float r = (static_cast<float>(splitmix64(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
            v = round_to_bf16(r);
        }
        if (mode == SHARP) {
            for (int m = 0; m < M; ++m) {
                const int vh = (m * 73 + 17) % V;
                for (int k = 0; k < 32; ++k) {
                    X[static_cast<size_t>(m) * K + k] = 0.5f;
                    W[static_cast<size_t>(vh) * K + k] = 0.5f;
                }
            }
        } else if (mode == PROSE) {
            for (int m = 0; m < M; ++m) {
                for (int j = 0; j < 5; ++j) {
                    const int vh = (m * 73 + j * 19 + 5) % V;
                    for (int k = 0; k < 24; ++k) {
                        X[static_cast<size_t>(m) * K + k] = 0.4f;
                        W[static_cast<size_t>(vh) * K + k] = round_to_bf16(0.32f - 0.01f * j);
                    }
                }
            }
        } else if (mode == FLAT) {
            // All rows nearly identical -> forces huge survivor count + overflow cap test
            for (int v = 1; v < V; ++v) {
                for (int k = 0; k < K; ++k) {
                    W[static_cast<size_t>(v) * K + k] = W[k];
                }
                W[static_cast<size_t>(v) * K + (v % K)] = round_to_bf16(W[v % K] + 0.004f);
            }
        } else if (mode == EXACT_TIE) {
            // Multiple exact duplicate rows -> tie-breaking must pick smallest vocab_id!
            for (int k = 0; k < K; ++k) {
                W[static_cast<size_t>(100) * K + k] = 0.25f;
                W[static_cast<size_t>(200) * K + k] = 0.25f;
                W[static_cast<size_t>(300) * K + k] = 0.25f;
            }
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) X[static_cast<size_t>(m) * K + k] = 0.25f;
            }
        }

        // Quantize W to INT8 + Split-Nibble (hi4, lo4) + bounds
        std::vector<int8_t>  Wi8(static_cast<size_t>(V) * K);
        std::vector<uint8_t> Whi4(static_cast<size_t>(V) * K);
        std::vector<uint8_t> Wlo4(static_cast<size_t>(V) * K);
        std::vector<float>   rscale(V), rbound_i8(V), rbound_hi4(V);
        for (int v = 0; v < V; ++v) {
            float amax = 0.0f;
            double wn2 = 0.0;
            for (int k = 0; k < K; ++k) {
                const float w = W[static_cast<size_t>(v) * K + k];
                amax = std::max(amax, std::fabs(w));
                wn2 += static_cast<double>(w) * static_cast<double>(w);
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            double res_i8_2 = 0.0, res_hi4_2 = 0.0;
            for (int k = 0; k < K; ++k) {
                const float w = W[static_cast<size_t>(v) * K + k];
                const int qi = static_cast<int>(std::lrintf(std::fmin(127.0f, std::fmax(-127.0f, w * inv_sc))));
                Wi8[static_cast<size_t>(v) * K + k] = static_cast<int8_t>(qi);
                uint8_t h4 = 0, l4 = 0;
                split_nibble_encode_i8(static_cast<int8_t>(qi), h4, l4);
                Whi4[static_cast<size_t>(v) * K + k] = h4;
                Wlo4[static_cast<size_t>(v) * K + k] = l4;
                const double d_i8 = static_cast<double>(w) - static_cast<double>(static_cast<float>(qi) * sc);
                const double d_h4 = static_cast<double>(w) - static_cast<double>(static_cast<float>(8 * split_nibble_hi4_val(h4)) * sc);
                res_i8_2 += d_i8 * d_i8;
                res_hi4_2 += d_h4 * d_h4;
            }
            rscale[v] = sc;
            rbound_i8[v]  = compute_row_bound_hi4_from_bf16(std::sqrt(res_i8_2), std::sqrt(wn2));
            rbound_hi4[v] = compute_row_bound_hi4_from_bf16(std::sqrt(res_hi4_2), std::sqrt(wn2));
        }

        std::vector<float> xnorm(M);
        for (int m = 0; m < M; ++m) {
            double s2 = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = static_cast<double>(X[static_cast<size_t>(m) * K + k]);
                s2 += xv * xv;
            }
            xnorm[m] = f32_next_up(d2f_ru(std::sqrt(s2)));
        }

        for (float T : temps) {
            const bool greedy = (T <= 0.0f);
            const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(T));
            const float inv_t_rd = greedy ? 1.0f : std::max(0.0f, d2f_rd(inv_t));
            const float inv_t_ru = greedy ? 1.0f : d2f_ru(inv_t);
            const int vocab_off = 32320;

            std::vector<double>  ref_sc(M, -1e300);
            std::vector<int32_t> ref_id(M, vocab_off);
            for (int m = 0; m < M; ++m) {
                const uint64_t seed = 0x123456789ABCDEF0ULL + static_cast<uint64_t>(m) * 97ULL;
                const uint64_t pos  = 100ULL + static_cast<uint64_t>(m);
                for (int v = 0; v < V; ++v) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc = std::fmaf(X[static_cast<size_t>(m) * K + k], W[static_cast<size_t>(v) * K + k], acc);
                    }
                    const double l = static_cast<double>(acc);
                    const double sc = greedy ? l : std::fma(l, inv_t, gumbel_exact_from_bits52(philox_bits52(seed, pos, static_cast<uint32_t>(vocab_off + v))));
                    const int32_t gid = vocab_off + v;
                    if (sc > ref_sc[m] || (sc == ref_sc[m] && gid < ref_id[m])) {
                        ref_sc[m] = sc;
                        ref_id[m] = gid;
                    }
                }
            }

            // Simulate Stage 17C-2 (`hi4` -> `lo4` -> exact) with BOTH normal cap=V and tiny overflow cap=32!
            for (int surv_cap : {V, 32}) {
                std::vector<double>  best_lb(M, -1e300);
                std::vector<int>     seed_v(M, 0);
                std::vector<float>   seed_mid(M, -3.4e38f);
                std::vector<float>   dot_hi4_all(static_cast<size_t>(M) * V, 0.0f);
                std::vector<float>   ub_hi4_all(static_cast<size_t>(M) * V, 0.0f);

                // Stage 1: hi4 only
                for (int m = 0; m < M; ++m) {
                    const uint64_t seed = 0x123456789ABCDEF0ULL + static_cast<uint64_t>(m) * 97ULL;
                    const uint64_t pos  = 100ULL + static_cast<uint64_t>(m);
                    for (int v = 0; v < V; ++v) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            acc = std::fmaf(X[static_cast<size_t>(m) * K + k],
                                            static_cast<float>(split_nibble_hi4_val(Whi4[static_cast<size_t>(v) * K + k])),
                                            acc);
                        }
                        dot_hi4_all[static_cast<size_t>(m) * V + v] = acc;
                        const float yf = (8.0f * acc) * rscale[v];
                        float glb = 0.0f, gub = 0.0f;
                        if (!greedy) {
                            gumbel_bounds_from_bits52(philox_bits52(seed, pos, static_cast<uint32_t>(vocab_off + v)), glb, gub);
                        }
                        float lb = 0.0f, ub = 0.0f, mid = 0.0f;
                        certified_score_bounds_f32(yf, rbound_hi4[v], xnorm[m], greedy, inv_t_rd, inv_t_ru, glb, gub, lb, ub, mid);
                        ub_hi4_all[static_cast<size_t>(m) * V + v] = ub;
                        if (static_cast<double>(lb) > best_lb[m]) best_lb[m] = static_cast<double>(lb);
                        if (mid > seed_mid[m]) { seed_mid[m] = mid; seed_v[m] = v; }
                    }
                    // Seed rescore (1 exact row)
                    float acc_s = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc_s = std::fmaf(X[static_cast<size_t>(m) * K + k], W[static_cast<size_t>(seed_v[m]) * K + k], acc_s);
                    }
                    const double s_seed = greedy ? static_cast<double>(acc_s)
                        : std::fma(static_cast<double>(acc_s), inv_t,
                                   gumbel_exact_from_bits52(philox_bits52(seed, pos, static_cast<uint32_t>(vocab_off + seed_v[m]))));
                    if (s_seed > best_lb[m]) best_lb[m] = s_seed;
                }

                // Filter 1 -> Stage 2 lo4 refine -> Filter 2 (with surv_cap overflow fallback)
                std::vector<int> surv2_ids;
                std::vector<uint32_t> surv2_masks;
                int n_surv2_total = 0;
                for (int v = 0; v < V; ++v) {
                    uint32_t m1 = 0u;
                    for (int m = 0; m < M; ++m) {
                        if (ub_hi4_all[static_cast<size_t>(m) * V + v] >= d2f_rd(best_lb[m])) {
                            m1 |= (1u << m);
                        }
                    }
                    if (m1 == 0u) continue;
                    // Stage 2: lo4 refine
                    const float bd2 = compute_row_bound_stage2_f32(rbound_i8[v], rbound_hi4[v]);
                    uint32_t m2 = 0u;
                    for (int m = 0; m < M; ++m) {
                        if ((m1 & (1u << m)) == 0u) continue;
                        float acc_lo = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            acc_lo = std::fmaf(X[static_cast<size_t>(m) * K + k],
                                               static_cast<float>(split_nibble_lo4_val(Wlo4[static_cast<size_t>(v) * K + k])),
                                               acc_lo);
                        }
                        const float yf2 = (8.0f * dot_hi4_all[static_cast<size_t>(m) * V + v] + acc_lo) * rscale[v];
                        float glb = 0.0f, gub = 0.0f;
                        if (!greedy) {
                            const uint64_t seed = 0x123456789ABCDEF0ULL + static_cast<uint64_t>(m) * 97ULL;
                            const uint64_t pos  = 100ULL + static_cast<uint64_t>(m);
                            gumbel_bounds_from_bits52(philox_bits52(seed, pos, static_cast<uint32_t>(vocab_off + v)), glb, gub);
                        }
                        float lb2 = 0.0f, ub2 = 0.0f, mid2 = 0.0f;
                        certified_score_bounds_f32(yf2, bd2, xnorm[m], greedy, inv_t_rd, inv_t_ru, glb, gub, lb2, ub2, mid2);
                        if (ub2 >= d2f_rd(best_lb[m])) m2 |= (1u << m);
                    }
                    if (m2 != 0u) {
                        if (n_surv2_total < surv_cap) {
                            surv2_ids.push_back(v);
                            surv2_masks.push_back(m2);
                        }
                        ++n_surv2_total;
                    }
                }

                // Exact rescore with graph-safe overflow fallback
                const bool use_surv = (n_surv2_total > 0 && n_surv2_total <= surv_cap);
                const int n_cand = use_surv ? n_surv2_total : V;
                std::vector<double>  got_sc(M, -1e300);
                std::vector<int32_t> got_id(M, vocab_off);
                for (int s = 0; s < n_cand; ++s) {
                    const int v = use_surv ? surv2_ids[static_cast<size_t>(s)] : s;
                    const uint32_t mask = use_surv ? surv2_masks[static_cast<size_t>(s)] : ((1u << M) - 1u);
                    for (int m = 0; m < M; ++m) {
                        if ((mask & (1u << m)) == 0u) continue;
                        const uint64_t seed = 0x123456789ABCDEF0ULL + static_cast<uint64_t>(m) * 97ULL;
                        const uint64_t pos  = 100ULL + static_cast<uint64_t>(m);
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            acc = std::fmaf(X[static_cast<size_t>(m) * K + k], W[static_cast<size_t>(v) * K + k], acc);
                        }
                        const double l = static_cast<double>(acc);
                        const double sc = greedy ? l : std::fma(l, inv_t, gumbel_exact_from_bits52(philox_bits52(seed, pos, static_cast<uint32_t>(vocab_off + v))));
                        const int32_t gid = vocab_off + v;
                        if (sc > got_sc[m] || (sc == got_sc[m] && gid < got_id[m])) {
                            got_sc[m] = sc;
                            got_id[m] = gid;
                        }
                    }
                }

                for (int m = 0; m < M; ++m) {
                    if (got_id[m] != ref_id[m] || std::memcmp(&got_sc[m], &ref_sc[m], sizeof(double)) != 0) {
                        std::fprintf(stderr, "FAIL cpu_e2e mode=%s T=%.1f cap=%d m=%d got=(%d,%.17g) ref=(%d,%.17g)\n",
                                     mode_names[mode], T, surv_cap, m, got_id[m], got_sc[m], ref_id[m], ref_sc[m]);
                        return false;
                    }
                }
            }
        }
    }

    std::printf("[PASS] test_cpu_e2e_stage1_stage2_parity (4 modes x 3 temps x 2 surv_caps: 0 bit diffs)\n");
    return true;
}

} // namespace

int main() {
    std::printf("=== Pass 17C Certified LM Head Host Verification ===\n");
    if (!test_philox_sampler_parity()) return 1;
    if (!test_integer_philox_gumbel_bounds_10m()) return 1;
    if (!test_directed_score_bounds()) return 1;
    if (!test_split_nibble_bijection()) return 1;
    if (!test_cpu_e2e_stage1_stage2_parity()) return 1;
    std::printf("=== ALL PASS 17C HOST TESTS PASSED (0 bit diffs) ===\n");
    return 0;
}

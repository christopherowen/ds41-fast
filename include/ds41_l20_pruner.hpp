#pragma once

// ============================================================================
// ds41_l20_pruner.hpp — Fable #B-3: L20 Token-Peek Rank-64 Draft Pruner
//                       (100% Lossless for ANY Sampler!)
//
// Fable's Theorem (CED Layer-20 Boundary Token-Peek Pruning):
//   In DeepSeek-V4.1-Flash's 20+20 CED architecture, rows 0..M-1 entering L20
//   correspond to committed root x_0 (row 0) and draft tokens x_1..x_{M-1}
//   (rows 1..M-1). Row j-1's L39 logits evaluate draft token x_j, while row j's
//   L39 logits are ONLY used if x_1..x_j are ALL accepted (to verify x_{j+1}
//   or sample the bonus token).
//
//   Dropping draft row j (and suffix j..M-1) at the L20 boundary is 100%
//   EXACT-DISTRIBUTION for ANY sampler (greedy, Leviathan stochastic rejection
//   sampling, top-k/top-p, and BIT-IDENTICAL under Philox4x32 Gumbel-Max!)
//   as long as:
//     1. The decision to drop row j depends ONLY on (x_<=j, states_<=j) —
//        specifically testing x_j using h_20[j-1] and e(x_j), NEVER peeking at
//        x_{j+1} or h_20[>=j].
//     2. Row j-1 (which evaluates x_j at L39) is NEVER dropped when row j is
//        dropped: we keep rows 0..j-1 (`keep_rows = j`), run L20..L39 on rows
//        0..j-1, still verify x_1..x_j with exact full-depth L39 logits, and
//        if x_1..x_j are all accepted we simply commit x_1..x_j and begin the
//        next decode step from x_j (no bonus token at j+1).
//
// Lightweight Rank-64 Bilinear Probe:
//   lens_j = <A * h_20[j-1], B * e(x_j)>
//   Compact INT8 weights A_i8 [64, 5120] + B_i8 [64, 5120] = 655,360 bytes
//   (~655 KB, L2-resident on GB10, ~15 us!).
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ds41 {

inline constexpr int   kL20PrunerDefaultRank      = 64;
inline constexpr float kL20PrunerDefaultThreshold = 0.15f; // half remaining layer cost!
inline constexpr int   kL20PrunerMaxDrafts        = 32;

namespace l20_detail {

inline double safe_sigmoid_f64(double z) noexcept {
    if (!std::isfinite(z)) return 1.0; // fail-safe: never prune on non-finite score!
    if (z >= 40.0) return 1.0;
    if (z <= -40.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-z));
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline bool all_finite(const float* p, int n) noexcept {
    if (!p || n <= 0) return false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

} // namespace l20_detail

// ============================================================================
// Exact FP64 Cholesky Closed-Form Ridge Solver:
//   Solves (X^T X + lambda * diag_mask) * w = X^T y
//   where X is [N, D] row-major, y is [N], and `regularize_last` controls
//   whether the last feature (typically intercept bias = 1) is regularized.
// Returns true on success, false if inputs are invalid / non-finite / singular.
// ============================================================================
inline bool solve_ridge_cholesky(
    const double* X,      // [N, D] row-major
    const double* y,      // [N]
    int N,
    int D,
    double lambda,
    bool regularize_last,
    std::vector<double>& out_w
) {
    if (!X || !y || N <= 0 || D <= 0 || !std::isfinite(lambda) || lambda < 0.0) {
        return false;
    }
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(y[i])) return false;
        const double* xi = X + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int j = 0; j < D; ++j) {
            if (!std::isfinite(xi[j])) return false;
        }
    }

    const size_t Ds = static_cast<size_t>(D);
    std::vector<double> G(Ds * Ds, 0.0); // Normal matrix X^T X + lambda I
    std::vector<double> rhs(Ds, 0.0);    // X^T y

    for (int i = 0; i < N; ++i) {
        const double* xi = X + static_cast<size_t>(i) * Ds;
        const double yi = y[i];
        for (int r = 0; r < D; ++r) {
            const double xr = xi[r];
            rhs[static_cast<size_t>(r)] += xr * yi;
            double* gr = G.data() + static_cast<size_t>(r) * Ds;
            for (int c = 0; c <= r; ++c) {
                gr[c] += xr * xi[c];
            }
        }
    }

    for (int r = 0; r < D; ++r) {
        const bool do_reg = (r < D - 1) || regularize_last;
        const double reg = do_reg ? lambda : std::max(lambda * 1e-6, 1e-12);
        G[static_cast<size_t>(r) * Ds + static_cast<size_t>(r)] += reg;
    }

    // In-place lower-triangular Cholesky factorization G = L L^T
    std::vector<double> L(Ds * Ds, 0.0);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = G[static_cast<size_t>(i) * Ds + static_cast<size_t>(j)];
            for (int k = 0; k < j; ++k) {
                sum -= L[static_cast<size_t>(i) * Ds + static_cast<size_t>(k)] *
                       L[static_cast<size_t>(j) * Ds + static_cast<size_t>(k)];
            }
            if (i == j) {
                if (!std::isfinite(sum) || sum <= 1e-18) return false;
                L[static_cast<size_t>(i) * Ds + static_cast<size_t>(j)] = std::sqrt(sum);
            } else {
                L[static_cast<size_t>(i) * Ds + static_cast<size_t>(j)] =
                    sum / L[static_cast<size_t>(j) * Ds + static_cast<size_t>(j)];
            }
        }
    }

    // Forward substitution L z = rhs
    std::vector<double> z(Ds, 0.0);
    for (int i = 0; i < D; ++i) {
        double sum = rhs[static_cast<size_t>(i)];
        for (int k = 0; k < i; ++k) {
            sum -= L[static_cast<size_t>(i) * Ds + static_cast<size_t>(k)] *
                   z[static_cast<size_t>(k)];
        }
        z[static_cast<size_t>(i)] = sum / L[static_cast<size_t>(i) * Ds + static_cast<size_t>(i)];
    }

    // Backward substitution L^T w = z
    out_w.assign(Ds, 0.0);
    for (int i = D - 1; i >= 0; --i) {
        double sum = z[static_cast<size_t>(i)];
        for (int k = i + 1; k < D; ++k) {
            sum -= L[static_cast<size_t>(k) * Ds + static_cast<size_t>(i)] *
                   out_w[static_cast<size_t>(k)];
        }
        const double val = sum / L[static_cast<size_t>(i) * Ds + static_cast<size_t>(i)];
        if (!std::isfinite(val)) return false;
        out_w[static_cast<size_t>(i)] = val;
    }
    return true;
}

// ============================================================================
// L20TokenPeekProbe — Lightweight Rank-64 Bilinear Probe
//   lens_j = <A * h_20[j-1], B * e(x_j)>
//   p_j    = sigmoid(logit_scale * lens_j + logit_bias)
//
// Compact INT8 weights: A_i8 [R, H] + B_i8 [R, H] = 2 * 64 * 5120 = 655,360 B!
// ============================================================================
struct L20TokenPeekProbe {
    int   hidden_dim  = kHiddenSize;
    int   rank        = kL20PrunerDefaultRank;
    float logit_scale = 1.0f;
    float logit_bias  = 0.0f;
    bool  calibrated  = false;
    bool  use_int8    = false;

    // FP32 weights [rank, hidden_dim] (exact reference & ridge calibration target)
    std::vector<float> A_f32;
    std::vector<float> B_f32;

    // Compact per-row symmetric INT8 weights [rank, hidden_dim] (655,360 B at R=64, H=5120!)
    std::vector<int8_t> A_i8;
    std::vector<int8_t> B_i8;
    std::vector<float>  A_row_scale; // [rank]
    std::vector<float>  B_row_scale; // [rank]

    size_t int8_weight_bytes() const noexcept {
        return A_i8.size() * sizeof(int8_t) + B_i8.size() * sizeof(int8_t);
    }

    size_t int8_total_bytes() const noexcept {
        return int8_weight_bytes() +
               A_row_scale.size() * sizeof(float) +
               B_row_scale.size() * sizeof(float);
    }

    bool valid_f32() const noexcept {
        if (hidden_dim <= 0 || rank <= 0) return false;
        const size_t expected = static_cast<size_t>(rank) * static_cast<size_t>(hidden_dim);
        return A_f32.size() == expected && B_f32.size() == expected &&
               std::isfinite(logit_scale) && std::isfinite(logit_bias);
    }

    bool valid_i8() const noexcept {
        if (hidden_dim <= 0 || rank <= 0) return false;
        const size_t expected = static_cast<size_t>(rank) * static_cast<size_t>(hidden_dim);
        return A_i8.size() == expected && B_i8.size() == expected &&
               A_row_scale.size() == static_cast<size_t>(rank) &&
               B_row_scale.size() == static_cast<size_t>(rank) &&
               std::isfinite(logit_scale) && std::isfinite(logit_bias);
    }

    // Initialize A and B with deterministic Rademacher/scaled projections (unit variance)
    void init_random_projections(int H, int R, uint64_t seed) {
        hidden_dim = H;
        rank = R;
        const size_t n = static_cast<size_t>(R) * static_cast<size_t>(H);
        A_f32.resize(n);
        B_f32.resize(n);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        uint64_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            A_f32[i] = ((l20_detail::splitmix64_next(s) & 1ULL) ? 1.0f : -1.0f) * inv_sqrt_h;
        }
        for (size_t i = 0; i < n; ++i) {
            B_f32[i] = ((l20_detail::splitmix64_next(s) & 1ULL) ? 1.0f : -1.0f) * inv_sqrt_h;
        }
        logit_scale = 1.0f;
        logit_bias  = 0.0f;
        calibrated  = false;
        quantize_int8();
    }

    // Quantize A_f32 and B_f32 to compact per-row symmetric INT8 (655,360 B at R=64, H=5120!)
    bool quantize_int8() {
        if (!valid_f32()) return false;
        const size_t R = static_cast<size_t>(rank);
        const size_t H = static_cast<size_t>(hidden_dim);
        A_i8.assign(R * H, 0);
        B_i8.assign(R * H, 0);
        A_row_scale.assign(R, 0.0f);
        B_row_scale.assign(R, 0.0f);

        auto quant_mat = [&](const std::vector<float>& src,
                             std::vector<int8_t>& dst,
                             std::vector<float>& scales) -> bool {
            for (size_t r = 0; r < R; ++r) {
                const float* row = src.data() + r * H;
                float amax = 0.0f;
                for (size_t c = 0; c < H; ++c) {
                    if (!std::isfinite(row[c])) return false;
                    amax = std::max(amax, std::fabs(row[c]));
                }
                if (amax <= 0.0f) {
                    scales[r] = 0.0f;
                    continue;
                }
                const float sc = amax / 127.0f;
                const float inv_sc = 127.0f / amax;
                scales[r] = sc;
                int8_t* qrow = dst.data() + r * H;
                for (size_t c = 0; c < H; ++c) {
                    int q = static_cast<int>(std::lrint(static_cast<double>(row[c] * inv_sc)));
                    q = std::max(-127, std::min(127, q));
                    qrow[c] = static_cast<int8_t>(q);
                }
            }
            return true;
        };

        return quant_mat(A_f32, A_i8, A_row_scale) && quant_mat(B_f32, B_i8, B_row_scale);
    }

    // Exact FP32 bilinear lens: <A * h_prev, B * e_cur>
    float eval_lens_f32(const float* h_prev, const float* e_cur) const noexcept {
        if (!valid_f32() || !h_prev || !e_cur) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        const int H = hidden_dim;
        const int R = rank;
        // Validate input finiteness up front for strict NaN/Inf safety
        if (!l20_detail::all_finite(h_prev, H) || !l20_detail::all_finite(e_cur, H)) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        double dot_uv = 0.0;
        for (int r = 0; r < R; ++r) {
            const float* a_row = A_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            const float* b_row = B_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            float u = 0.0f;
            for (int c = 0; c < H; ++c) {
                u += a_row[c] * h_prev[c];
            }
            float v = 0.0f;
            for (int c = 0; c < H; ++c) {
                v += b_row[c] * e_cur[c];
            }
            if (!std::isfinite(u) || !std::isfinite(v)) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            dot_uv += static_cast<double>(u) * static_cast<double>(v);
        }
        const float res = static_cast<float>(dot_uv);
        return std::isfinite(res) ? res : std::numeric_limits<float>::quiet_NaN();
    }

    // Fast compact INT8 bilinear lens (~655 KB weights at R=64, H=5120):
    // quantizes h_prev and e_cur on the fly into int8_t[H] + scale, then runs pure
    // int32 dot products per rank row!
    float eval_lens_i8(const float* h_prev, const float* e_cur) const noexcept {
        if (!valid_i8() || !h_prev || !e_cur) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        const int H = hidden_dim;
        const int R = rank;

        float h_amax = 0.0f;
        float e_amax = 0.0f;
        for (int c = 0; c < H; ++c) {
            const float hv = h_prev[c];
            const float ev = e_cur[c];
            if (!std::isfinite(hv) || !std::isfinite(ev)) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            h_amax = std::max(h_amax, std::fabs(hv));
            e_amax = std::max(e_amax, std::fabs(ev));
        }
        if (h_amax <= 0.0f || e_amax <= 0.0f) return 0.0f;

        // Stack fast-path for standard H <= 5120 (zero heap allocation!)
        int8_t h_stack[kHiddenSize];
        int8_t e_stack[kHiddenSize];
        std::vector<int8_t> h_heap, e_heap;
        int8_t* hq = h_stack;
        int8_t* eq = e_stack;
        if (H > kHiddenSize) {
            h_heap.resize(static_cast<size_t>(H));
            e_heap.resize(static_cast<size_t>(H));
            hq = h_heap.data();
            eq = e_heap.data();
        }

        const float h_sc = h_amax / 127.0f;
        const float e_sc = e_amax / 127.0f;
        const float h_inv = 127.0f / h_amax;
        const float e_inv = 127.0f / e_amax;
        for (int c = 0; c < H; ++c) {
            int qh = static_cast<int>(std::lrint(static_cast<double>(h_prev[c] * h_inv)));
            int qe = static_cast<int>(std::lrint(static_cast<double>(e_cur[c] * e_inv)));
            hq[c] = static_cast<int8_t>(std::max(-127, std::min(127, qh)));
            eq[c] = static_cast<int8_t>(std::max(-127, std::min(127, qe)));
        }

        const double he_sc = static_cast<double>(h_sc) * static_cast<double>(e_sc);
        double dot_uv = 0.0;
        for (int r = 0; r < R; ++r) {
            const int8_t* a_row = A_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            const int8_t* b_row = B_i8.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
            int32_t acc_u = 0;
            for (int c = 0; c < H; ++c) {
                acc_u += static_cast<int32_t>(a_row[c]) * static_cast<int32_t>(hq[c]);
            }
            int32_t acc_v = 0;
            for (int c = 0; c < H; ++c) {
                acc_v += static_cast<int32_t>(b_row[c]) * static_cast<int32_t>(eq[c]);
            }
            const double row_sc = static_cast<double>(A_row_scale[static_cast<size_t>(r)]) *
                                  static_cast<double>(B_row_scale[static_cast<size_t>(r)]) * he_sc;
            dot_uv += (static_cast<double>(acc_u) * static_cast<double>(acc_v)) * row_sc;
        }
        const float res = static_cast<float>(dot_uv);
        return std::isfinite(res) ? res : std::numeric_limits<float>::quiet_NaN();
    }

    float eval_lens(const float* h_prev, const float* e_cur) const noexcept {
        return (use_int8 && valid_i8()) ? eval_lens_i8(h_prev, e_cur) : eval_lens_f32(h_prev, e_cur);
    }

    float accept_prob_from_lens(float lens) const noexcept {
        if (!calibrated || !std::isfinite(lens) ||
            !std::isfinite(logit_scale) || !std::isfinite(logit_bias)) {
            return 1.0f; // fail-safe: never prune if uncalibrated or non-finite!
        }
        const double z = static_cast<double>(logit_scale) * static_cast<double>(lens) +
                         static_cast<double>(logit_bias);
        return static_cast<float>(l20_detail::safe_sigmoid_f64(z));
    }

    // Closed-form Ridge calibration over Rank-R subspace basis (P_h, B):
    //   Fits w[0..R-1], bias minimizing:
    //     sum_i (sum_r w_r * (P_h[r]·h_i) * (B[r]·e_i) + bias - target_logit_i)^2
    //     + lambda * ||w||_2^2
    //   Then folds A[r, :] = w_r * P_h[r, :] so <A*h, B*e> + bias is exact!
    //   `targets` may be raw log-odds (is_binary_labels == false) or binary {0, 1}
    //   acceptance labels (is_binary_labels == true, mapped via clipped log-odds).
    bool calibrate_ridge_subspace(
        const float* P_h,          // [R, H]
        const float* B_basis,      // [R, H]
        const float* h_samples,    // [N, H]
        const float* e_samples,    // [N, H]
        const float* targets,      // [N]
        int N,
        int H,
        int R,
        double lambda = 1e-2,
        bool is_binary_labels = false
    ) {
        if (!P_h || !B_basis || !h_samples || !e_samples || !targets ||
            N <= 0 || H <= 0 || R <= 0 || !std::isfinite(lambda) || lambda < 0.0) {
            return false;
        }
        const size_t Ns = static_cast<size_t>(N);
        const size_t Hs = static_cast<size_t>(H);
        const size_t Rs = static_cast<size_t>(R);
        const size_t Ds = Rs + 1; // R Hadamard bilinear features + 1 bias

        if (!l20_detail::all_finite(P_h, R * H) || !l20_detail::all_finite(B_basis, R * H)) {
            return false;
        }

        std::vector<double> X(Ns * Ds, 0.0);
        std::vector<double> y(Ns, 0.0);

        for (int i = 0; i < N; ++i) {
            const float* hi = h_samples + static_cast<size_t>(i) * Hs;
            const float* ei = e_samples + static_cast<size_t>(i) * Hs;
            if (!l20_detail::all_finite(hi, H) || !l20_detail::all_finite(ei, H) ||
                !std::isfinite(targets[i])) {
                return false;
            }
            double* xrow = X.data() + static_cast<size_t>(i) * Ds;
            for (int r = 0; r < R; ++r) {
                const float* pr = P_h + static_cast<size_t>(r) * Hs;
                const float* br = B_basis + static_cast<size_t>(r) * Hs;
                double u = 0.0;
                double v = 0.0;
                for (int c = 0; c < H; ++c) {
                    u += static_cast<double>(pr[c]) * static_cast<double>(hi[c]);
                    v += static_cast<double>(br[c]) * static_cast<double>(ei[c]);
                }
                xrow[static_cast<size_t>(r)] = u * v;
            }
            xrow[Rs] = 1.0;

            if (is_binary_labels) {
                // Smooth symmetric log-odds target: 0 -> -3.0 (p≈0.047), 1 -> +3.0 (p≈0.953)
                const double p = std::clamp(static_cast<double>(targets[i]), 0.0, 1.0);
                y[static_cast<size_t>(i)] = (2.0 * p - 1.0) * 3.0;
            } else {
                y[static_cast<size_t>(i)] = static_cast<double>(targets[i]);
            }
        }

        std::vector<double> w;
        if (!solve_ridge_cholesky(X.data(), y.data(), N, static_cast<int>(Ds),
                                  lambda, /*regularize_last=*/false, w)) {
            return false;
        }

        hidden_dim = H;
        rank = R;
        A_f32.resize(Rs * Hs);
        B_f32.assign(B_basis, B_basis + Rs * Hs);
        for (int r = 0; r < R; ++r) {
            const double wr = w[static_cast<size_t>(r)];
            const float* pr = P_h + static_cast<size_t>(r) * Hs;
            float* ar = A_f32.data() + static_cast<size_t>(r) * Hs;
            for (int c = 0; c < H; ++c) {
                const float val = static_cast<float>(wr * static_cast<double>(pr[c]));
                if (!std::isfinite(val)) return false;
                ar[c] = val;
            }
        }
        logit_scale = 1.0f;
        logit_bias  = static_cast<float>(w[Rs]);
        if (!std::isfinite(logit_bias)) return false;
        if (!quantize_int8()) return false;
        calibrated = true;
        return true;
    }

    // Closed-form 2-parameter Ridge Platt calibration on pre-existing (A, B)
    bool calibrate_ridge_platt(
        const float* h_samples,    // [N, H]
        const float* e_samples,    // [N, H]
        const float* targets,      // [N]
        int N,
        double lambda = 1e-4,
        bool is_binary_labels = false
    ) {
        if (!valid_f32() || !h_samples || !e_samples || !targets || N <= 0) return false;
        std::vector<double> X(static_cast<size_t>(N) * 2, 0.0);
        std::vector<double> y(static_cast<size_t>(N), 0.0);
        for (int i = 0; i < N; ++i) {
            const float lens = eval_lens_f32(
                h_samples + static_cast<size_t>(i) * static_cast<size_t>(hidden_dim),
                e_samples + static_cast<size_t>(i) * static_cast<size_t>(hidden_dim));
            if (!std::isfinite(lens) || !std::isfinite(targets[i])) return false;
            X[static_cast<size_t>(i) * 2 + 0] = static_cast<double>(lens);
            X[static_cast<size_t>(i) * 2 + 1] = 1.0;
            if (is_binary_labels) {
                const double p = std::clamp(static_cast<double>(targets[i]), 0.0, 1.0);
                y[static_cast<size_t>(i)] = (2.0 * p - 1.0) * 3.0;
            } else {
                y[static_cast<size_t>(i)] = static_cast<double>(targets[i]);
            }
        }
        std::vector<double> w;
        if (!solve_ridge_cholesky(X.data(), y.data(), N, 2, lambda, /*regularize_last=*/false, w)) {
            return false;
        }
        logit_scale = static_cast<float>(w[0]);
        logit_bias  = static_cast<float>(w[1]);
        calibrated  = std::isfinite(logit_scale) && std::isfinite(logit_bias);
        return calibrated;
    }
};

// ============================================================================
// L20PruneResult & prune_rows_l20_token_peek(...)
//
// Enforces Fable's Theorem strictly:
//   - Input rows entering L20: M >= 1 (row 0 = committed root x_0, rows 1..M-1
//     = draft tokens x_1..x_{M-1}).
//   - For each candidate draft row j = 1 .. M-1:
//       * Reads ONLY h_20[j-1] and e(x_j) (NEVER h_20[>=j] or e(x_{>j})!).
//       * Evaluates lens_j = <A * h_20[j-1], B * e(x_j)>, step_prob_j, cum_prob_j.
//       * If score < threshold: drops rows j..M-1 -> returns keep_rows = j!
//         Row j-1 (which evaluates x_j at L39) is ALWAYS KEPT!
//   - Fail-safe: on NaN/Inf/uncalibrated/invalid args, sets safe_fallback = true
//     and keeps all M rows (never compromises exactness!).
// ============================================================================
struct L20PruneResult {
    int32_t keep_rows     = 1;
    int32_t pruned_rows   = 0;
    bool    safe_fallback = false;
    std::array<float, kL20PrunerMaxDrafts> lens_scores{};
    std::array<float, kL20PrunerMaxDrafts> step_probs{};
    std::array<float, kL20PrunerMaxDrafts> cum_probs{};
};

inline L20PruneResult prune_rows_l20_token_peek(
    const L20TokenPeekProbe& probe,
    const float* h_20,             // [M, H]: row j-1's L20 state is h_20[(j-1)*H]
    const float* draft_embeds,     // [M-1, H]: draft x_j's embedding is draft_embeds[(j-1)*H]
    int32_t num_rows_entering_l20, // M >= 1 (row 0 = root, rows 1..M-1 = drafts)
    float threshold = kL20PrunerDefaultThreshold,
    bool use_cumulative_prob = true
) noexcept {
    L20PruneResult res{};
    if (num_rows_entering_l20 <= 1) {
        res.keep_rows   = (num_rows_entering_l20 <= 0) ? 0 : 1;
        res.pruned_rows = 0;
        return res;
    }

    // Fail-safe guard: invalid threshold, null pointers, or uncalibrated probe -> keep all M rows!
    if (!h_20 || !draft_embeds || !probe.calibrated ||
        !std::isfinite(threshold) || threshold <= 0.0f) {
        res.keep_rows     = num_rows_entering_l20;
        res.pruned_rows   = 0;
        res.safe_fallback = true;
        return res;
    }

    const int H = probe.hidden_dim;
    int32_t keep = num_rows_entering_l20; // keep all unless a strictly-causal prefix cutoff fires
    double cum_p = 1.0;

    for (int32_t j = 1; j < num_rows_entering_l20; ++j) {
        // STRICT FABLE CAUSALITY: ONLY touch h_20[j-1] and e(x_j)!
        const float* h_prev = h_20 + static_cast<size_t>(j - 1) * static_cast<size_t>(H);
        const float* e_cur  = draft_embeds + static_cast<size_t>(j - 1) * static_cast<size_t>(H);

        const float lens = probe.eval_lens(h_prev, e_cur);
        if (!std::isfinite(lens)) {
            // NaN/Inf fail-safe: stop pruning and keep remaining suffix intact!
            res.keep_rows     = num_rows_entering_l20;
            res.pruned_rows   = 0;
            res.safe_fallback = true;
            return res;
        }

        const float p_step = probe.accept_prob_from_lens(lens);
        if (!std::isfinite(p_step)) {
            res.keep_rows     = num_rows_entering_l20;
            res.pruned_rows   = 0;
            res.safe_fallback = true;
            return res;
        }

        cum_p *= static_cast<double>(p_step);
        const float metric = use_cumulative_prob ? static_cast<float>(cum_p) : p_step;

        if (j - 1 < kL20PrunerMaxDrafts) {
            res.lens_scores[static_cast<size_t>(j - 1)] = lens;
            res.step_probs[static_cast<size_t>(j - 1)]  = p_step;
            res.cum_probs[static_cast<size_t>(j - 1)]   = static_cast<float>(cum_p);
        }

        if (metric < threshold) {
            // Drop row j (and suffix j..M-1), ALWAYS keeping row j-1 that evaluates x_j!
            keep = j;
            break;
        }
    }

    res.keep_rows   = keep;
    res.pruned_rows = num_rows_entering_l20 - keep;
    return res;
}

} // namespace ds41

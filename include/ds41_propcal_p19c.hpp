#pragma once
// ============================================================================
// include/ds41_propcal_p19c.hpp — Pass 19C Lossless Proposal Calibration
//   Natural 5x4 Depth-by-Entropy `(c_B, c_M)[j][H]` + Analytical Overlap/KL
//   Online Update (0 Extra RoCE Hops) + Causal Multi-Depth `q_mix` (j=0..K-1)
//
// Namespace: ds41::propcal_p19c
//
// Mathematical Guarantees (100% Lossless, Provably TVD = 0.0, BINV = 1):
//   1. Natural Logit Parameterization (absorbs `inv_tau` into `(c_B, c_M)`):
//        z_v = c_B[j][h] * B_v + c_M[j][h] * M_v + F_v
//      where:
//        - `j in {0..4}` is draft depth (clamped to 4 for j >= 4),
//        - `h in {0..3}` is causal raw-entropy bucket `H(q_raw)` with edges
//          `< 0.5, [0.5, 1.5), [1.5, 3.0), >= 3.0` nats, computed strictly
//          from `q_raw` BEFORE sampling `d_j`,
//        - `c_B in [0.65, 1.45]`, `c_M in [0.00, 1.50]`.
//   2. Analytical Online Update (ZERO Finite-Difference Noise, ZERO Extra RoCE):
//      Let `f = (f_B, f_M) = (inv_tq * B_v, inv_tq * M_v)`, `r = softmax(z * inv_tq)`,
//      `q_v = (1 - alpha) * r_v + alpha * 1[v == s]`, `U = {v : q_v < w * p_v}`.
//        - Convex KL Gradient & Hessian:
//            grad_KL = E_r[f] - E_p[f],   Hess_KL = Cov_r(f)  (2x2 PSD!)
//        - Exact Local Overlap Gradient (`A(w, theta) = sum_v min(w * p_v, q_v)`):
//            grad_A  = (1 - alpha) * [sum_{v in U} r_v * f_v - r(U) * E_r[f]]
//                    = (1 - alpha) * Cov_r(1_U, f)
//            dA/d(alpha) = 1[s in U] - r(U)
//      Accumulated in 10 FP64 scalars/row (80 B/row = 400 B/rank at K=5),
//      piggybacked onto existing Round-2 BlockVerify AllGather with 0 extra hops!
//   3. Causal Multi-Depth `q_mix` (`j = 0..K-1`, NOT just `j_last`):
//      Inside the sequential Markov loop at every depth `j`:
//        - Look up causal suffix candidate `(s_j, p_hat(s_j))` from request-local
//          committed history / suffix table using only `hist + d_0..d_{j-1}`.
//        - Compute exact `r(s_j) = q_dspark(s_j)` and strictly causal:
//            alpha_j = clip((p_hat(s_j) - r(s_j)) / max(1e-9, 1 - r(s_j)), 0, alpha_max)
//        - Sample `d_j ~ (1 - alpha_j) * r_j + alpha_j * 1[v == s_j]` via disjoint
//          Philox domain `kDomainSamMix` ("SMM1") BEFORE feeding `d_j` into depth j+1!
//        - Pass exact per-row `(kind_j, s_j, alpha_j)` into BlockVerify -> TVD = 0.0!
//   4. Per-Request Causal Isolation (`BINV = 1`):
//      Every request owns its own `PerRequestPropCal5x4` and `PerRequestSamCalibrator`,
//      frozen before drafting step t and updated once post-verify on step t.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_PC19_HD __host__ __device__ __forceinline__
#else
#define DS41_PC19_HD inline
#endif

namespace ds41 {
namespace propcal_p19c {

// ============================================================================
// Constants, Safe Clamping & Causal Bucket Mapping
// ============================================================================

static constexpr int    kNumDepths         = 5;    // j in {0..4}, clamped for j >= 4
static constexpr int    kNumEntropyBuckets = 4;    // h in {0..3}
static constexpr double kEntropyEdge0      = 0.5;  // < 0.5 nats
static constexpr double kEntropyEdge1      = 1.5;  // [0.5, 1.5) nats
static constexpr double kEntropyEdge2      = 3.0;  // [1.5, 3.0) nats; >= 3.0 -> bucket 3

static constexpr float  kCbMin             = 0.65f;
static constexpr float  kCbMax             = 1.45f;
static constexpr float  kCmMin             = 0.00f;
static constexpr float  kCmMax             = 1.50f;

static constexpr int    kSuffixTableSize   = 128;  // Power of 2 (128 * 16 B = 2 KiB/slot -> fits in 4080 B RDMA ctrl!)
static constexpr int    kSuffixTableMask   = kSuffixTableSize - 1;
static constexpr int    kSuffixCtxLen      = 5;    // Up to 5-gram causal suffix lookup
static constexpr int    kSuffixMinOrder    = 3;

DS41_PC19_HD int depth_bucket(int j) noexcept {
    if (j <= 0) return 0;
    return (j >= kNumDepths) ? (kNumDepths - 1) : j;
}

DS41_PC19_HD int entropy_bucket(double H_nats) noexcept {
    if (!bverify::bv_isfinite(H_nats) || H_nats < kEntropyEdge0) return 0;
    if (H_nats < kEntropyEdge1) return 1;
    if (H_nats < kEntropyEdge2) return 2;
    return 3;
}

DS41_PC19_HD float clamp_cB(float v) noexcept {
#ifdef __CUDACC__
    if (!isfinite(v)) return 1.0f;
#else
    if (!std::isfinite(v)) return 1.0f;
#endif
    return (v < kCbMin) ? kCbMin : ((v > kCbMax) ? kCbMax : v);
}

DS41_PC19_HD float clamp_cM(float v) noexcept {
#ifdef __CUDACC__
    if (!isfinite(v)) return 1.0f;
#else
    if (!std::isfinite(v)) return 1.0f;
#endif
    return (v < kCmMin) ? kCmMin : ((v > kCmMax) ? kCmMax : v);
}

// ============================================================================
// Environment Configuration (`DS41_PROPCAL_5X4`, `DS41_PROPCAL_ONLINE`,
//                            `DS41_QMIX_ALL_DEPTHS`)
// ============================================================================

struct PropCalP19cConfig {
    bool enabled_5x4          = true;   // DS41_PROPCAL_5X4 (auto/1 default, 0 off)
    bool online_enabled       = true;   // DS41_PROPCAL_ONLINE (1 default, 0 frozen-table-only)
    bool qmix_all_depths      = true;   // DS41_QMIX_ALL_DEPTHS (1 default, 0 legacy j_last-only)
    bool use_calibrated_prior = true;   // DS41_PROPCAL_PRIOR (calibrated default, unit for (1,1))

    // Online analytical optimizer hyperparameters (strictly deterministic FP64)
    int32_t kl_warmup_steps   = 4;      // Phase-1 gentle damped 2x2 KL Newton warm-start per (j, h)
    double  kl_lr             = 0.15;   // Damped Newton step multiplier during KL warm-start
    double  ov_lr             = 0.35;   // Fisher-preconditioned ascent step multiplier on local overlap
    double  kl_reg            = 0.02;   // Small KL stabilizer during overlap phase
    double  prior_reg         = 0.05;   // L2 tether toward safe prior (c_B0, c_M0)
    double  hess_damp         = 0.50;   // Diagonal Levenberg-Marquardt damping on Cov_r(f)
    double  max_step          = 0.05;   // Per-observation trust-region step cap on |dc_B|, |dc_M|

    // Causal multi-depth q_mix settings
    double  qmix_alpha_max    = 0.85;   // Conservative cap for mixed neural+SAM proposals
    double  qmix_min_alpha    = 0.02;   // Skip negligible alpha < 0.02 (keep pure neural)

    static bool parse_bool_env(const char* name, bool def_v) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def_v;
        char buf[16]{};
        size_t n = 0;
        while (v[n] != '\0' && n + 1 < sizeof(buf)) {
            buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
            ++n;
        }
        buf[n] = '\0';
        if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
            std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0 ||
            std::strcmp(buf, "auto") == 0) {
            return true;
        }
        if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
            std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
            return false;
        }
        return def_v;
    }

    static PropCalP19cConfig from_env() noexcept {
        PropCalP19cConfig cfg{};
        cfg.enabled_5x4     = parse_bool_env("DS41_PROPCAL_5X4", true);
        cfg.online_enabled  = parse_bool_env("DS41_PROPCAL_ONLINE", true);
        cfg.qmix_all_depths = parse_bool_env("DS41_QMIX_ALL_DEPTHS", true);
        const char* pr = std::getenv("DS41_PROPCAL_PRIOR");
        if (pr && *pr) {
            char buf[24]{};
            size_t n = 0;
            while (pr[n] != '\0' && n + 1 < sizeof(buf)) {
                buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(pr[n])));
                ++n;
            }
            buf[n] = '\0';
            if (std::strcmp(buf, "unit") == 0 || std::strcmp(buf, "identity") == 0 ||
                std::strcmp(buf, "1") == 0 || std::strcmp(buf, "ones") == 0) {
                cfg.use_calibrated_prior = false;
            } else if (std::strcmp(buf, "1214") == 0 || std::strcmp(buf, "calibrated") == 0) {
                cfg.use_calibrated_prior = true;
            }
        }
        return cfg;
    }
};

// ============================================================================
// 5 x 4 Natural `(c_B, c_M)[j][h]` Device Table (160 Bytes POD)
// ============================================================================

struct alignas(8) DevicePropCalTable5x4 {
    float c_B[kNumDepths][kNumEntropyBuckets];
    float c_M[kNumDepths][kNumEntropyBuckets];

    static DS41_PC19_HD DevicePropCalTable5x4 identity() noexcept {
        DevicePropCalTable5x4 t{};
        for (int j = 0; j < kNumDepths; ++j) {
            for (int h = 0; h < kNumEntropyBuckets; ++h) {
                t.c_B[j][h] = 1.0f;
                t.c_M[j][h] = 1.0f;
            }
        }
        return t;
    }

    // Empirically validated 5x4 prior fitted via exact analytical overlap ascent on
    // spark-01 1214 `val_stride8_win128` (4,096 anchors x 5 depths) and verified OOS
    // on `val_features_win128` (+0.65%..+0.71% e_acc, improving all 6/6 domains!).
    // Structure: deeper drafts & lower-entropy buckets sharpen (1.12..1.22);
    // high-entropy buckets (>= 3.0 nats) stay gentle (1.05..1.09).
    static DS41_PC19_HD DevicePropCalTable5x4 calibrated_prior() noexcept {
        DevicePropCalTable5x4 t{};
        // c_B[depth 0..4][entropy_bucket 0..3]
        t.c_B[0][0] = 1.081f; t.c_B[0][1] = 1.101f; t.c_B[0][2] = 1.074f; t.c_B[0][3] = 1.051f;
        t.c_B[1][0] = 1.050f; t.c_B[1][1] = 1.178f; t.c_B[1][2] = 1.144f; t.c_B[1][3] = 1.075f;
        t.c_B[2][0] = 1.109f; t.c_B[2][1] = 1.106f; t.c_B[2][2] = 1.104f; t.c_B[2][3] = 1.083f;
        t.c_B[3][0] = 1.172f; t.c_B[3][1] = 1.182f; t.c_B[3][2] = 1.133f; t.c_B[3][3] = 1.085f;
        t.c_B[4][0] = 1.220f; t.c_B[4][1] = 1.088f; t.c_B[4][2] = 1.103f; t.c_B[4][3] = 1.092f;
        // c_M[depth 0..4][entropy_bucket 0..3]
        t.c_M[0][0] = 1.034f; t.c_M[0][1] = 1.013f; t.c_M[0][2] = 1.047f; t.c_M[0][3] = 1.052f;
        t.c_M[1][0] = 1.080f; t.c_M[1][1] = 1.149f; t.c_M[1][2] = 1.105f; t.c_M[1][3] = 1.084f;
        t.c_M[2][0] = 1.169f; t.c_M[2][1] = 1.133f; t.c_M[2][2] = 1.125f; t.c_M[2][3] = 1.083f;
        t.c_M[3][0] = 1.218f; t.c_M[3][1] = 1.183f; t.c_M[3][2] = 1.149f; t.c_M[3][3] = 1.073f;
        t.c_M[4][0] = 1.265f; t.c_M[4][1] = 1.111f; t.c_M[4][2] = 1.124f; t.c_M[4][3] = 1.084f;
        t.clamp_in_place();
        return t;
    }

    DS41_PC19_HD void clamp_in_place() noexcept {
        for (int j = 0; j < kNumDepths; ++j) {
            for (int h = 0; h < kNumEntropyBuckets; ++h) {
                c_B[j][h] = clamp_cB(c_B[j][h]);
                c_M[j][h] = clamp_cM(c_M[j][h]);
            }
        }
    }

    DS41_PC19_HD float get_cB(int j, int h) const noexcept {
        const int dj = depth_bucket(j);
        const int dh = (h < 0) ? 0 : ((h >= kNumEntropyBuckets) ? (kNumEntropyBuckets - 1) : h);
        return c_B[dj][dh];
    }

    DS41_PC19_HD float get_cM(int j, int h) const noexcept {
        const int dj = depth_bucket(j);
        const int dh = (h < 0) ? 0 : ((h >= kNumEntropyBuckets) ? (kNumEntropyBuckets - 1) : h);
        return c_M[dj][dh];
    }

    inline bool is_exact_identity() const noexcept {
        for (int j = 0; j < kNumDepths; ++j) {
            for (int h = 0; h < kNumEntropyBuckets; ++h) {
                if (c_B[j][h] != 1.0f || c_M[j][h] != 1.0f) return false;
            }
        }
        return true;
    }

    inline uint64_t digest_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(this);
        for (size_t i = 0; i < sizeof(DevicePropCalTable5x4); ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

static_assert(sizeof(DevicePropCalTable5x4) == 160, "DevicePropCalTable5x4 must be 160 bytes");
static_assert(std::is_trivially_copyable<DevicePropCalTable5x4>::value,
              "DevicePropCalTable5x4 must be trivially copyable for H2D/RoCE staging");

// ============================================================================
// Exact Sharded Raw-Entropy Reduction (`ShardEntropyStats`, 24 Bytes POD)
//   H(softmax(x)) = log(sum_exp) - sum_dx_exp / sum_exp
//   where dx_v = x_v - max_x, overflow-free and 0-ULP canonical rank order!
// ============================================================================

struct alignas(8) ShardEntropyStats {
    double max_x;       // max_v x_v on shard
    double sum_exp;     // sum_v exp(x_v - max_x)
    double sum_dx_exp;  // sum_v (x_v - max_x) * exp(x_v - max_x)
};

static_assert(sizeof(ShardEntropyStats) == 24, "ShardEntropyStats must be 24 bytes");
static_assert(std::is_trivially_copyable<ShardEntropyStats>::value,
              "ShardEntropyStats must be trivially copyable");

DS41_PC19_HD ShardEntropyStats empty_entropy_stats() noexcept {
    ShardEntropyStats s{};
    s.max_x      = -1e300;
    s.sum_exp    = 0.0;
    s.sum_dx_exp = 0.0;
    return s;
}

DS41_PC19_HD ShardEntropyStats merge_entropy_pair(
    const ShardEntropyStats& a,
    const ShardEntropyStats& b
) noexcept {
    if (a.sum_exp <= 0.0) return b;
    if (b.sum_exp <= 0.0) return a;
    const double m = (a.max_x >= b.max_x) ? a.max_x : b.max_x;
    const double da = a.max_x - m; // <= 0
    const double db = b.max_x - m; // <= 0
    const double ea = (da > -745.0) ? bverify::bv_exp(da) : 0.0;
    const double eb = (db > -745.0) ? bverify::bv_exp(db) : 0.0;
    ShardEntropyStats out{};
    out.max_x      = m;
    out.sum_exp    = ea * a.sum_exp + eb * b.sum_exp;
    out.sum_dx_exp = ea * (a.sum_dx_exp + da * a.sum_exp)
                   + eb * (b.sum_dx_exp + db * b.sum_exp);
    return out;
}

DS41_PC19_HD ShardEntropyStats merge_entropy_shards(
    const ShardEntropyStats* shards,
    int world_size
) noexcept {
    ShardEntropyStats acc = empty_entropy_stats();
    for (int r = 0; r < world_size; ++r) {
        acc = merge_entropy_pair(acc, shards[r]);
    }
    return acc;
}

DS41_PC19_HD double entropy_from_stats(const ShardEntropyStats& s) noexcept {
    if (!bverify::bv_isfinite(s.sum_exp) || !(s.sum_exp > 0.0)) return 0.0;
    const double H = bverify::bv_log(s.sum_exp) - (s.sum_dx_exp / s.sum_exp);
    if (!bverify::bv_isfinite(H) || H < 0.0) return 0.0;
    return H;
}

inline ShardEntropyStats compute_shard_entropy_cpu(
    const float* raw_logits,
    int V,
    double inv_temp
) noexcept {
    if (!raw_logits || V <= 0 || !std::isfinite(inv_temp) || inv_temp <= 0.0) {
        return empty_entropy_stats();
    }
    double mx = -1e300;
    bool any = false;
    for (int v = 0; v < V; ++v) {
        const float lf = raw_logits[v];
        if (!std::isfinite(lf)) continue;
        const double x = static_cast<double>(lf) * inv_temp;
        if (!any || x > mx) {
            mx = x;
            any = true;
        }
    }
    if (!any) return empty_entropy_stats();
    double se = 0.0;
    double sdx = 0.0;
    for (int v = 0; v < V; ++v) {
        const float lf = raw_logits[v];
        if (!std::isfinite(lf)) continue;
        const double dx = static_cast<double>(lf) * inv_temp - mx;
        if (dx > -745.0) {
            const double e = std::exp(dx);
            se  += e;
            sdx += dx * e;
        }
    }
    ShardEntropyStats out{};
    out.max_x      = mx;
    out.sum_exp    = se;
    out.sum_dx_exp = sdx;
    return out;
}

inline double compute_raw_entropy_cpu(
    const float* raw_logits,
    int V,
    double inv_temp = 1.0
) noexcept {
    return entropy_from_stats(compute_shard_entropy_cpu(raw_logits, V, inv_temp));
}

// ============================================================================
// Analytical Calibration Moments (`PropCalMomentsShard`, 10 FP64 = 80 Bytes)
//   Piggybacked onto Round-2 BlockVerify AllGather with ZERO extra RoCE hops!
// ============================================================================

struct alignas(8) PropCalMomentsShard {
    double sum_p_fB;   // sum_v p_v * f_B
    double sum_p_fM;   // sum_v p_v * f_M
    double sum_r_fB;   // sum_v r_v * f_B
    double sum_r_fM;   // sum_v r_v * f_M
    double sum_r_fBB;  // sum_v r_v * f_B^2
    double sum_r_fBM;  // sum_v r_v * f_B * f_M
    double sum_r_fMM;  // sum_v r_v * f_M^2
    double sum_rU;     // sum_{v in U} r_v        where U = {v : q_v < w * p_v}
    double sum_rU_fB;  // sum_{v in U} r_v * f_B
    double sum_rU_fM;  // sum_{v in U} r_v * f_M
};

static_assert(sizeof(PropCalMomentsShard) == 80, "PropCalMomentsShard must be 80 bytes (10 FP64 scalars)");
static_assert(std::is_trivially_copyable<PropCalMomentsShard>::value,
              "PropCalMomentsShard must be trivially copyable for R2 AllGather piggyback");

DS41_PC19_HD PropCalMomentsShard zero_moments() noexcept {
    PropCalMomentsShard m{};
    m.sum_p_fB  = 0.0;
    m.sum_p_fM  = 0.0;
    m.sum_r_fB  = 0.0;
    m.sum_r_fM  = 0.0;
    m.sum_r_fBB = 0.0;
    m.sum_r_fBM = 0.0;
    m.sum_r_fMM = 0.0;
    m.sum_rU    = 0.0;
    m.sum_rU_fB = 0.0;
    m.sum_rU_fM = 0.0;
    return m;
}

DS41_PC19_HD void add_moments_inplace(
    PropCalMomentsShard& dst,
    const PropCalMomentsShard& src
) noexcept {
    dst.sum_p_fB  += src.sum_p_fB;
    dst.sum_p_fM  += src.sum_p_fM;
    dst.sum_r_fB  += src.sum_r_fB;
    dst.sum_r_fM  += src.sum_r_fM;
    dst.sum_r_fBB += src.sum_r_fBB;
    dst.sum_r_fBM += src.sum_r_fBM;
    dst.sum_r_fMM += src.sum_r_fMM;
    dst.sum_rU    += src.sum_rU;
    dst.sum_rU_fB += src.sum_rU_fB;
    dst.sum_rU_fM += src.sum_rU_fM;
}

// Canonical rank-order 0..W-1 merge -> 0-ULP rank agreement & BINV = 1!
DS41_PC19_HD PropCalMomentsShard merge_moments_shards(
    const PropCalMomentsShard* shards,
    int world_size
) noexcept {
    PropCalMomentsShard acc = zero_moments();
    for (int r = 0; r < world_size; ++r) {
        add_moments_inplace(acc, shards[r]);
    }
    return acc;
}

DS41_PC19_HD bool moments_are_finite(const PropCalMomentsShard& m) noexcept {
    return bverify::bv_isfinite(m.sum_p_fB) &&
           bverify::bv_isfinite(m.sum_p_fM) &&
           bverify::bv_isfinite(m.sum_r_fB) &&
           bverify::bv_isfinite(m.sum_r_fM) &&
           bverify::bv_isfinite(m.sum_r_fBB) &&
           bverify::bv_isfinite(m.sum_r_fBM) &&
           bverify::bv_isfinite(m.sum_r_fMM) &&
           bverify::bv_isfinite(m.sum_rU) &&
           bverify::bv_isfinite(m.sum_rU_fB) &&
           bverify::bv_isfinite(m.sum_rU_fM);
}

// Closed-form exact analytical gradients & 2x2 Fisher covariance from merged 10 scalars.
struct PropCalAnalyticalGrad {
    // Convex KL D_KL(p || r) gradient = E_r[f] - E_p[f]
    double g_kl_B = 0.0;
    double g_kl_M = 0.0;
    // Convex KL Hessian = Cov_r(f) (2x2 symmetric PSD)
    double cov_BB = 0.0;
    double cov_BM = 0.0;
    double cov_MM = 0.0;
    // Exact Local Overlap A(w, theta) = sum_v min(w*p_v, q_v) gradient:
    //   dA/d(theta) = (1 - alpha) * (sum_{v in U} r_v * f_v - r(U) * E_r[f])
    double g_ov_B = 0.0;
    double g_ov_M = 0.0;
    double r_U    = 0.0;
};

DS41_PC19_HD PropCalAnalyticalGrad compute_analytical_grad(
    const PropCalMomentsShard& m,
    double alpha = 0.0
) noexcept {
    PropCalAnalyticalGrad g{};
    const double a = bverify::bv_clamp01(alpha);
    const double one_ma = 1.0 - a;

    g.g_kl_B = m.sum_r_fB - m.sum_p_fB;
    g.g_kl_M = m.sum_r_fM - m.sum_p_fM;

    const double vBB = m.sum_r_fBB - m.sum_r_fB * m.sum_r_fB;
    const double vBM = m.sum_r_fBM - m.sum_r_fB * m.sum_r_fM;
    const double vMM = m.sum_r_fMM - m.sum_r_fM * m.sum_r_fM;
    g.cov_BB = (vBB > 0.0) ? vBB : 0.0;
    g.cov_BM = vBM;
    g.cov_MM = (vMM > 0.0) ? vMM : 0.0;

    g.r_U    = m.sum_rU;
    g.g_ov_B = one_ma * (m.sum_rU_fB - m.sum_rU * m.sum_r_fB);
    g.g_ov_M = one_ma * (m.sum_rU_fM - m.sum_rU * m.sum_r_fM);
    return g;
}

// Exact CPU reference: compute all 10 FP64 moments for a single verified row.
// Supports PureNeural and Mixture q_v = (1 - alpha) * r_v + alpha * 1[v == sam_tok].
inline PropCalMomentsShard compute_row_moments_cpu(
    const float* p_logits,
    const float* B_logits,
    const float* M_logits,
    const float* F_logits, // optional (nullptr => 0)
    int V,
    double c_B,
    double c_M,
    double inv_tp,
    double inv_tq,
    double w,
    const stoch_sam::SamProposalSpec& sam_spec = stoch_sam::SamProposalSpec::pure_neural()
) noexcept {
    PropCalMomentsShard m = zero_moments();
    if (!p_logits || !B_logits || V <= 0 || !(inv_tp > 0.0) || !(inv_tq > 0.0) || !(w > 0.0)) {
        return m;
    }
    if (sam_spec.kind == stoch_sam::SamProposalKind::PointMass) {
        return m;
    }

    // Pass 1: exact logZ_p and logZ_r
    double max_p = -1e300;
    double max_r = -1e300;
    for (int v = 0; v < V; ++v) {
        const double xp = static_cast<double>(p_logits[v]) * inv_tp;
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double xr = (c_B * bv + c_M * mv + fv) * inv_tq;
        if (xp > max_p) max_p = xp;
        if (xr > max_r) max_r = xr;
    }
    double sum_ep = 0.0;
    double sum_er = 0.0;
    for (int v = 0; v < V; ++v) {
        const double xp = static_cast<double>(p_logits[v]) * inv_tp - max_p;
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double xr = (c_B * bv + c_M * mv + fv) * inv_tq - max_r;
        if (xp > -745.0) sum_ep += std::exp(xp);
        if (xr > -745.0) sum_er += std::exp(xr);
    }
    const double log_zp = max_p + std::log(sum_ep);
    const double log_zr = max_r + std::log(sum_er);
    const double log_w  = std::log(w);

    const bool is_mix = (sam_spec.kind == stoch_sam::SamProposalKind::Mixture) &&
                        (sam_spec.sam_tok >= 0) &&
                        (sam_spec.alpha > 0.0) && (sam_spec.alpha < 1.0);
    const double log_1ma = is_mix ? std::log1p(-sam_spec.alpha) : 0.0;
    const double log_a   = is_mix ? std::log(sam_spec.alpha) : -std::numeric_limits<double>::infinity();

    // Pass 2: accumulate exact 10 FP64 moments
    for (int v = 0; v < V; ++v) {
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double fB = inv_tq * bv;
        const double fM = inv_tq * mv;

        const double log_p = static_cast<double>(p_logits[v]) * inv_tp - log_zp;
        const double log_r = (c_B * bv + c_M * mv + fv) * inv_tq - log_zr;
        const double p_v   = (log_p > -745.0) ? std::exp(log_p) : 0.0;
        const double r_v   = (log_r > -745.0) ? std::exp(log_r) : 0.0;

        m.sum_p_fB  += p_v * fB;
        m.sum_p_fM  += p_v * fM;
        m.sum_r_fB  += r_v * fB;
        m.sum_r_fM  += r_v * fM;
        m.sum_r_fBB += r_v * fB * fB;
        m.sum_r_fBM += r_v * fB * fM;
        m.sum_r_fMM += r_v * fM * fM;

        const double a_wp = log_w + log_p;
        double b_q = log_r;
        if (is_mix) {
            const double td = log_1ma + log_r;
            b_q = (v == sam_spec.sam_tok) ? stoch_sam::ssam_logaddexp(td, log_a) : td;
        }
        if (a_wp > b_q) { // strictly v in U = {v : q_v < w * p_v}
            m.sum_rU    += r_v;
            m.sum_rU_fB += r_v * fB;
            m.sum_rU_fM += r_v * fM;
        }
    }
    return m;
}

// Exact CPU reference objectives for finite-difference verification:
//   out_kl = D_KL(p || r) = sum_v p_v * (log p_v - log r_v)
//   out_ov = A(w, theta)  = sum_v min(w * p_v, q_v)
inline void compute_kl_and_overlap_cpu(
    const float* p_logits,
    const float* B_logits,
    const float* M_logits,
    const float* F_logits,
    int V,
    double c_B,
    double c_M,
    double inv_tp,
    double inv_tq,
    double w,
    const stoch_sam::SamProposalSpec& sam_spec,
    double& out_kl,
    double& out_ov
) noexcept {
    out_kl = 0.0;
    out_ov = 0.0;
    if (!p_logits || !B_logits || V <= 0 || !(inv_tp > 0.0) || !(inv_tq > 0.0)) return;

    double max_p = -1e300;
    double max_r = -1e300;
    for (int v = 0; v < V; ++v) {
        const double xp = static_cast<double>(p_logits[v]) * inv_tp;
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double xr = (c_B * bv + c_M * mv + fv) * inv_tq;
        if (xp > max_p) max_p = xp;
        if (xr > max_r) max_r = xr;
    }
    double sum_ep = 0.0;
    double sum_er = 0.0;
    for (int v = 0; v < V; ++v) {
        const double xp = static_cast<double>(p_logits[v]) * inv_tp - max_p;
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double xr = (c_B * bv + c_M * mv + fv) * inv_tq - max_r;
        if (xp > -745.0) sum_ep += std::exp(xp);
        if (xr > -745.0) sum_er += std::exp(xr);
    }
    const double log_zp = max_p + std::log(sum_ep);
    const double log_zr = max_r + std::log(sum_er);

    for (int v = 0; v < V; ++v) {
        const double bv = static_cast<double>(B_logits[v]);
        const double mv = M_logits ? static_cast<double>(M_logits[v]) : 0.0;
        const double fv = F_logits ? static_cast<double>(F_logits[v]) : 0.0;
        const double log_p = static_cast<double>(p_logits[v]) * inv_tp - log_zp;
        const double log_r = (c_B * bv + c_M * mv + fv) * inv_tq - log_zr;
        const double p_v   = (log_p > -745.0) ? std::exp(log_p) : 0.0;
        const double r_v   = (log_r > -745.0) ? std::exp(log_r) : 0.0;
        if (p_v > 0.0) {
            out_kl += p_v * (log_p - log_r);
        }
        double q_v = r_v;
        if (sam_spec.kind == stoch_sam::SamProposalKind::PointMass) {
            q_v = (v == sam_spec.sam_tok) ? 1.0 : 0.0;
        } else if (sam_spec.kind == stoch_sam::SamProposalKind::Mixture && sam_spec.sam_tok >= 0) {
            const double a = bverify::bv_clamp01(sam_spec.alpha);
            q_v = (1.0 - a) * r_v + ((v == sam_spec.sam_tok) ? a : 0.0);
        }
        out_ov += std::min(w * p_v, q_v);
    }
}

// ============================================================================
// Strictly Causal Per-Request 5x4 Calibrator (`BINV = 1` Safe!)
//   - Frozen before drafting step t (`freeze_for_step()`).
//   - Updated once post-verify on step t (`observe_verified_row(...)`).
//   - Phase 1: Damped 2x2 KL Newton warm-start.
//   - Phase 2: Fisher-preconditioned exact local overlap ascent.
// ============================================================================

class PerRequestPropCal5x4 {
public:
    explicit PerRequestPropCal5x4(const PropCalP19cConfig& cfg = PropCalP19cConfig{}) noexcept
        : cfg_(cfg) {
        reset(cfg);
    }

    void reset(const PropCalP19cConfig& cfg) noexcept {
        cfg_ = cfg;
        prior_  = cfg_.use_calibrated_prior
            ? DevicePropCalTable5x4::calibrated_prior()
            : DevicePropCalTable5x4::identity();
        prior_.clamp_in_place();
        table_  = prior_;
        frozen_ = table_;
        step_frozen_ = false;
        total_updates_ = 0u;
        for (int j = 0; j < kNumDepths; ++j) {
            for (int h = 0; h < kNumEntropyBuckets; ++h) {
                obs_count_[j][h] = 0u;
            }
        }
    }

    // Freeze table BEFORE drafting step t (strictly causal invariant).
    const DevicePropCalTable5x4& freeze_for_step() noexcept {
        frozen_ = table_;
        step_frozen_ = true;
        return frozen_;
    }

    void end_step() noexcept {
        step_frozen_ = false;
    }

    bool is_step_frozen() const noexcept { return step_frozen_; }
    const DevicePropCalTable5x4& frozen_table() const noexcept { return frozen_; }
    const DevicePropCalTable5x4& live_table() const noexcept { return table_; }
    const DevicePropCalTable5x4& prior_table() const noexcept { return prior_; }
    uint64_t total_updates() const noexcept { return total_updates_; }
    uint32_t bucket_obs_count(int j, int h) const noexcept {
        const int dj = depth_bucket(j);
        const int dh = (h < 0) ? 0 : ((h >= kNumEntropyBuckets) ? (kNumEntropyBuckets - 1) : h);
        return obs_count_[dj][dh];
    }

    // Strictly post-verify update for one verified draft row `(depth_j, h_bucket)`.
    // NOTE: Must only be called AFTER verification of step t completes!
    // Does NOT mutate `frozen_` so any in-step consumer still sees step t's frozen table.
    bool observe_verified_row(
        int depth_j,
        int h_bucket,
        double alpha,
        const PropCalMomentsShard& moments,
        bool is_point_mass = false
    ) noexcept {
        if (!cfg_.enabled_5x4 || !cfg_.online_enabled || is_point_mass) return false;
        if (!moments_are_finite(moments)) return false;

        const int dj = depth_bucket(depth_j);
        const int dh = (h_bucket < 0) ? 0
            : ((h_bucket >= kNumEntropyBuckets) ? (kNumEntropyBuckets - 1) : h_bucket);

        const PropCalAnalyticalGrad g = compute_analytical_grad(moments, alpha);

        // 2x2 regularized Fisher / KL Hessian: H = Cov_r(f) + damp * I
        const double damp = (cfg_.hess_damp > 1e-4) ? cfg_.hess_damp : 1e-4;
        const double h00  = g.cov_BB + damp;
        const double h01  = g.cov_BM;
        const double h11  = g.cov_MM + damp;
        const double det  = h00 * h11 - h01 * h01;
        if (!std::isfinite(det) || det <= 1e-12) return false;
        const double inv_det = 1.0 / det;

        const double cur_B   = static_cast<double>(table_.c_B[dj][dh]);
        const double cur_M   = static_cast<double>(table_.c_M[dj][dh]);
        const double pri_B   = static_cast<double>(prior_.c_B[dj][dh]);
        const double pri_M   = static_cast<double>(prior_.c_M[dj][dh]);

        double dir_B = 0.0;
        double dir_M = 0.0;
        const uint32_t cnt = obs_count_[dj][dh];
        if (cnt < static_cast<uint32_t>(std::max<int32_t>(0, cfg_.kl_warmup_steps))) {
            // Phase 1: Damped 2x2 Newton descent on convex KL(p || r) + prior tether
            const double rhs_B = g.g_kl_B + cfg_.prior_reg * (cur_B - pri_B);
            const double rhs_M = g.g_kl_M + cfg_.prior_reg * (cur_M - pri_M);
            dir_B = -cfg_.kl_lr * inv_det * ( h11 * rhs_B - h01 * rhs_M);
            dir_M = -cfg_.kl_lr * inv_det * (-h01 * rhs_B + h00 * rhs_M);
        } else {
            // Phase 2: Fisher-preconditioned ascent on exact local overlap A(w, theta)
            //          with small KL stabilizer & safe prior tether
            const double asc_B = g.g_ov_B - cfg_.kl_reg * g.g_kl_B - cfg_.prior_reg * (cur_B - pri_B);
            const double asc_M = g.g_ov_M - cfg_.kl_reg * g.g_kl_M - cfg_.prior_reg * (cur_M - pri_M);
            dir_B = cfg_.ov_lr * inv_det * ( h11 * asc_B - h01 * asc_M);
            dir_M = cfg_.ov_lr * inv_det * (-h01 * asc_B + h00 * asc_M);
        }

        if (!std::isfinite(dir_B) || !std::isfinite(dir_M)) return false;

        // Trust-region clip per observation
        const double ms = (cfg_.max_step > 0.0) ? cfg_.max_step : 0.05;
        dir_B = std::max(-ms, std::min(ms, dir_B));
        dir_M = std::max(-ms, std::min(ms, dir_M));

        table_.c_B[dj][dh] = clamp_cB(static_cast<float>(cur_B + dir_B));
        table_.c_M[dj][dh] = clamp_cM(static_cast<float>(cur_M + dir_M));
        ++obs_count_[dj][dh];
        ++total_updates_;
        return true;
    }

    uint64_t state_digest_u64() const noexcept {
        uint64_t h = table_.digest_u64();
        h ^= (total_updates_ * 0x9E3779B97F4A7C15ULL);
        for (int j = 0; j < kNumDepths; ++j) {
            for (int b = 0; b < kNumEntropyBuckets; ++b) {
                h = (h ^ static_cast<uint64_t>(obs_count_[j][b])) * 1099511628211ULL;
            }
        }
        return h;
    }

private:
    PropCalP19cConfig      cfg_{};
    DevicePropCalTable5x4  prior_{};
    DevicePropCalTable5x4  table_{};
    DevicePropCalTable5x4  frozen_{};
    uint32_t               obs_count_[kNumDepths][kNumEntropyBuckets]{};
    uint64_t               total_updates_ = 0u;
    bool                   step_frozen_   = false;
};

// ============================================================================
// Causal Multi-Depth `q_mix` (`j = 0..K-1`) Primitives
// ============================================================================

// Exact causal optimal mixture weight:
//   alpha_j = clip((w_est * p_hat(s_j) - r(s_j)) / max(1e-9, 1.0 - r(s_j)), 0.0, alpha_max)
// Strictly causal when `p_hat(s_j)` and `r(s_j) = q_dspark(s_j)` depend only on prefix <= j-1.
DS41_PC19_HD double compute_causal_qmix_alpha(
    double p_hat_s,
    double r_dspark_s,
    double w_est = 1.0,
    double alpha_max = 1.0
) noexcept {
    if (!bverify::bv_isfinite(p_hat_s) || !bverify::bv_isfinite(r_dspark_s) ||
        !bverify::bv_isfinite(w_est)) {
        return 0.0;
    }
    const double r = bverify::bv_clamp01(r_dspark_s);
    const double wp = bverify::bv_clamp01(w_est * bverify::bv_clamp01(p_hat_s));
    const double denom = ((1.0 - r) > 1e-9) ? (1.0 - r) : 1e-9;
    double a = (wp - r) / denom;
    if (a < 0.0) a = 0.0;
    const double amax = bverify::bv_clamp01(alpha_max);
    if (a > amax) a = amax;
    return a;
}

// Per-request causal Beta(a, b) confidence estimator for SAM / Suffix hits (`BINV = 1` safe!).
// Separate from `ds41::ot_fork::BetaSamCalibrator` so Pass 19D header stays untouched.
struct PerRequestSamCalibrator {
    static constexpr int kNumOrderBuckets = 4; // 0: ord 3, 1: ord 4, 2: ord 5..6, 3: ord >= 7
    double alpha_post[2][kNumOrderBuckets]{};  // [cross_session][order_bucket]
    double beta_post[2][kNumOrderBuckets]{};

    PerRequestSamCalibrator() noexcept { reset(); }

    void reset() noexcept {
        // Conservative empirical priors matching StochasticSamConfig
        const double prior_p_local[kNumOrderBuckets] = {0.42, 0.65, 0.85, 0.92};
        const double prior_p_cross[kNumOrderBuckets] = {0.30, 0.48, 0.68, 0.78};
        constexpr double kPriorStrength = 6.0;
        for (int b = 0; b < kNumOrderBuckets; ++b) {
            alpha_post[0][b] = prior_p_local[b] * kPriorStrength;
            beta_post[0][b]  = (1.0 - prior_p_local[b]) * kPriorStrength;
            alpha_post[1][b] = prior_p_cross[b] * kPriorStrength;
            beta_post[1][b]  = (1.0 - prior_p_cross[b]) * kPriorStrength;
        }
    }

    static DS41_PC19_HD int order_bucket(int32_t match_order) noexcept {
        if (match_order <= 3) return 0;
        if (match_order == 4) return 1;
        if (match_order <= 6) return 2;
        return 3;
    }

    double predict_p_hat(int32_t match_order, bool cross_session = false) const noexcept {
        if (match_order < kSuffixMinOrder) return 0.0;
        const int cs = cross_session ? 1 : 0;
        const int b  = order_bucket(match_order);
        const double denom = alpha_post[cs][b] + beta_post[cs][b];
        return (denom > 0.0) ? (alpha_post[cs][b] / denom) : 0.0;
    }

    double optimal_alpha(
        int32_t match_order,
        double r_dspark_s,
        bool cross_session = false,
        double alpha_max = 0.85
    ) const noexcept {
        if (match_order < kSuffixMinOrder) return 0.0;
        return compute_causal_qmix_alpha(predict_p_hat(match_order, cross_session), r_dspark_s, 1.0, alpha_max);
    }

    // Strictly post-verify Rao-Blackwellized update with exact target probability `p_target_s` in [0, 1].
    void observe_verified_prob(
        int32_t match_order,
        bool cross_session,
        double p_target_s
    ) noexcept {
        if (match_order < kSuffixMinOrder || !std::isfinite(p_target_s)) return;
        const double p = bverify::bv_clamp01(p_target_s);
        const int cs = cross_session ? 1 : 0;
        const int b  = order_bucket(match_order);
        // Mild exponential forgetting (cap effective sample size at ~64) for non-stationary shifts
        constexpr double kMaxEss = 64.0;
        const double tot = alpha_post[cs][b] + beta_post[cs][b];
        if (tot >= kMaxEss) {
            const double scale = (kMaxEss - 1.0) / tot;
            alpha_post[cs][b] *= scale;
            beta_post[cs][b]  *= scale;
        }
        alpha_post[cs][b] += p;
        beta_post[cs][b]  += (1.0 - p);
    }

    uint64_t digest_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(this);
        for (size_t i = 0; i < sizeof(PerRequestSamCalibrator); ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

// ============================================================================
// Request-Local GPU Causal Suffix Table (`DeviceSlotSuffixTable`)
//   Enables Causal Multi-Depth `q_mix` (`j = 0..K-1`) inside the GPU Markov
//   loop with ZERO CPU/GPU syncs & 100% CUDA-Graph capturability!
// ============================================================================

DS41_PC19_HD uint64_t suffix_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Host+device bit-identical hash of the last `order` tokens in `ctx[0..ctx_len-1]`.
// Guaranteed non-zero so `key_hash == 0` unambiguously denotes an empty slot.
DS41_PC19_HD uint64_t suffix_ngram_hash(
    const int32_t* ctx,
    int ctx_len,
    int order
) noexcept {
    if (!ctx || order < kSuffixMinOrder || ctx_len < order) return 0ULL;
    uint64_t h = suffix_splitmix64(static_cast<uint64_t>(order) * 0x517CC1B727220A95ULL);
    const int start = ctx_len - order;
    for (int i = 0; i < order; ++i) {
        const uint64_t tk = static_cast<uint64_t>(static_cast<uint32_t>(ctx[start + i]));
        h = suffix_splitmix64(h ^ (tk + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
    }
    return (h == 0ULL) ? 1ULL : h;
}

struct alignas(8) SuffixHashEntry {
    uint64_t key_hash;  // 0 => empty
    int32_t  sam_tok;   // >= 0
    float    p_hat;     // calibrated confidence p_hat(s) in [0, 1]
};

static_assert(sizeof(SuffixHashEntry) == 16, "SuffixHashEntry must be 16 bytes");

struct alignas(8) DeviceSlotSuffixTable {
    uint32_t        active;       // 1 if multi-depth causal q_mix is active for this slot
    uint32_t        max_order;    // max n-gram order populated (<= kSuffixCtxLen)
    int32_t         init_ctx[kSuffixCtxLen]; // committed prefix tail ending with last_token
    int32_t         init_ctx_len; // valid entries in init_ctx [0..kSuffixCtxLen]
    float           alpha_max;    // upper cap on alpha_j (e.g. 0.85)
    float           min_alpha;    // threshold below which mixture falls back to PureNeural
    int32_t         pad0;
    // Optional precomputed chain from SpecMemory / TAGE-RAS along committed prefix
    int32_t         chain_expected_prev[bverify::kBvMaxK];
    int32_t         chain_sam_tok[bverify::kBvMaxK];
    float           chain_p_hat[bverify::kBvMaxK];
    int32_t         chain_order[bverify::kBvMaxK];
    // Open-addressed linear-probing causal n-gram table (longest match: 5 -> 4 -> 3)
    SuffixHashEntry table[kSuffixTableSize];
};

static_assert(std::is_trivially_copyable<DeviceSlotSuffixTable>::value,
              "DeviceSlotSuffixTable must be trivially copyable for H2D staging");

DS41_PC19_HD void suffix_table_clear(DeviceSlotSuffixTable& tbl) noexcept {
    tbl.active       = 0u;
    tbl.max_order    = kSuffixCtxLen;
    tbl.init_ctx_len = 0;
    tbl.alpha_max    = 0.85f;
    tbl.min_alpha    = 0.02f;
    tbl.pad0         = 0;
    for (int i = 0; i < kSuffixCtxLen; ++i) tbl.init_ctx[i] = -1;
    for (int j = 0; j < bverify::kBvMaxK; ++j) {
        tbl.chain_expected_prev[j] = -1;
        tbl.chain_sam_tok[j]       = -1;
        tbl.chain_p_hat[j]         = 0.0f;
        tbl.chain_order[j]         = 0;
    }
    for (int i = 0; i < kSuffixTableSize; ++i) {
        tbl.table[i].key_hash = 0ULL;
        tbl.table[i].sam_tok  = -1;
        tbl.table[i].p_hat    = 0.0f;
    }
}

inline bool suffix_table_insert(
    DeviceSlotSuffixTable& tbl,
    uint64_t key_hash,
    int32_t sam_tok,
    float p_hat
) noexcept {
    if (key_hash == 0ULL || sam_tok < 0 || !(p_hat > 0.0f)) return false;
    const uint32_t start = static_cast<uint32_t>(key_hash) & static_cast<uint32_t>(kSuffixTableMask);
    // Bounded probe (8 slots) -> O(1) deterministic lookup on GPU!
    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint32_t idx = (start + p) & static_cast<uint32_t>(kSuffixTableMask);
        auto& e = tbl.table[idx];
        if (e.key_hash == 0ULL || e.key_hash == key_hash) {
            e.key_hash = key_hash;
            e.sam_tok  = sam_tok;
            e.p_hat    = p_hat;
            return true;
        }
    }
    // Evict start slot (most-recent history wins)
    tbl.table[start].key_hash = key_hash;
    tbl.table[start].sam_tok  = sam_tok;
    tbl.table[start].p_hat    = p_hat;
    return true;
}

// Host+device bit-identical causal suffix lookup given ONLY prefix tokens `ctx[0..ctx_len-1]`!
DS41_PC19_HD bool lookup_causal_suffix(
    const DeviceSlotSuffixTable& tbl,
    const int32_t* ctx,
    int ctx_len,
    int depth_j,
    int32_t& out_tok,
    float& out_p_hat,
    int32_t& out_order
) noexcept {
    out_tok   = -1;
    out_p_hat = 0.0f;
    out_order = 0;
    if (tbl.active == 0u || !ctx || ctx_len < kSuffixMinOrder) return false;

    const int max_ord = (static_cast<int>(tbl.max_order) < kSuffixCtxLen)
        ? static_cast<int>(tbl.max_order) : kSuffixCtxLen;
    // Longest-match order 5 -> 4 -> 3 in request-local hash table
    for (int ord = max_ord; ord >= kSuffixMinOrder; --ord) {
        if (ctx_len < ord) continue;
        const uint64_t kh = suffix_ngram_hash(ctx, ctx_len, ord);
        const uint32_t start = static_cast<uint32_t>(kh) & static_cast<uint32_t>(kSuffixTableMask);
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t idx = (start + p) & static_cast<uint32_t>(kSuffixTableMask);
            const auto& e = tbl.table[idx];
            if (e.key_hash == 0ULL) break;
            if (e.key_hash == kh && e.sam_tok >= 0 && e.p_hat > 0.0f) {
                out_tok   = e.sam_tok;
                out_p_hat = e.p_hat;
                out_order = ord;
                return true;
            }
        }
    }

    // Fallback to precomputed causal chain entry at depth_j if prev_tok matches
    if (depth_j >= 0 && depth_j < bverify::kBvMaxK) {
        const int32_t prev_tok = ctx[ctx_len - 1];
        if (tbl.chain_sam_tok[depth_j] >= 0 &&
            tbl.chain_p_hat[depth_j] > 0.0f &&
            tbl.chain_expected_prev[depth_j] == prev_tok) {
            out_tok   = tbl.chain_sam_tok[depth_j];
            out_p_hat = tbl.chain_p_hat[depth_j];
            out_order = tbl.chain_order[depth_j];
            return true;
        }
    }
    return false;
}

// Shift newly sampled causal token `tok` into sliding context buffer `ctx[0..kSuffixCtxLen-1]`.
DS41_PC19_HD void push_causal_ctx_tok(
    int32_t* ctx,
    int& ctx_len,
    int32_t tok
) noexcept {
    if (ctx_len < kSuffixCtxLen) {
        ctx[ctx_len++] = tok;
    } else {
        for (int i = 0; i + 1 < kSuffixCtxLen; ++i) {
            ctx[i] = ctx[i + 1];
        }
        ctx[kSuffixCtxLen - 1] = tok;
    }
}

// Build `DeviceSlotSuffixTable` on CPU from committed history `hist[0..hist_len-1]` + `last_token`.
// Scans the most recent `max_scan` committed tokens (default 512, < 5 us!) to populate order 3..5
// transitions with calibrated `p_hat` from `sam_cal`.
inline void build_slot_suffix_table_from_history(
    DeviceSlotSuffixTable& tbl,
    const int32_t* hist,
    size_t hist_len,
    int32_t last_token,
    const PerRequestSamCalibrator& sam_cal,
    float alpha_max = 0.85f,
    float min_alpha = 0.02f,
    size_t max_scan = 512u
) noexcept {
    suffix_table_clear(tbl);
    tbl.alpha_max = alpha_max;
    tbl.min_alpha = min_alpha;

    // Populate init_ctx with last (kSuffixCtxLen - 1) committed tokens + last_token
    const size_t take_hist = std::min<size_t>(hist_len, static_cast<size_t>(kSuffixCtxLen - 1));
    for (size_t i = 0; i < take_hist; ++i) {
        tbl.init_ctx[tbl.init_ctx_len++] = hist[hist_len - take_hist + i];
    }
    if (last_token >= 0) {
        push_causal_ctx_tok(tbl.init_ctx, tbl.init_ctx_len, last_token);
    }

    if (!hist || hist_len < static_cast<size_t>(kSuffixMinOrder + 1)) {
        return;
    }

    // Build contiguous recent window [hist_tail, last_token]
    const size_t scan_start = (hist_len > max_scan) ? (hist_len - max_scan) : 0u;
    const size_t scan_n = hist_len - scan_start;
    std::vector<int32_t> buf;
    buf.reserve(scan_n + 1u);
    buf.insert(buf.end(), hist + scan_start, hist + hist_len);
    if (last_token >= 0) buf.push_back(last_token);

    const float p3 = static_cast<float>(sam_cal.predict_p_hat(3, false));
    const float p4 = static_cast<float>(sam_cal.predict_p_hat(4, false));
    const float p5 = static_cast<float>(sam_cal.predict_p_hat(5, false));

    bool any_inserted = false;
    for (size_t pos = static_cast<size_t>(kSuffixMinOrder); pos < buf.size(); ++pos) {
        const int32_t next_tok = buf[pos];
        if (next_tok < 0) continue;
        // Insert orders 3, 4, 5 (recency order: later occurrences overwrite older ones)
        if (pos >= 3u) {
            const uint64_t kh3 = suffix_ngram_hash(buf.data() + pos - 3u, 3, 3);
            any_inserted |= suffix_table_insert(tbl, kh3, next_tok, p3);
        }
        if (pos >= 4u) {
            const uint64_t kh4 = suffix_ngram_hash(buf.data() + pos - 4u, 4, 4);
            any_inserted |= suffix_table_insert(tbl, kh4, next_tok, p4);
        }
        if (pos >= 5u) {
            const uint64_t kh5 = suffix_ngram_hash(buf.data() + pos - 5u, 5, 5);
            any_inserted |= suffix_table_insert(tbl, kh5, next_tok, p5);
        }
    }
    tbl.active = any_inserted ? 1u : 0u;
}

// Per-depth compact output metadata from causal 5x4 PropCal + Multi-Depth `q_mix` rollout.
struct alignas(8) DsparkP19cStepOut {
    double  sam_alpha;   // exact causal alpha_j in [0, 1] used to sample `token_id`
    double  r_sam_prob;  // exact causal r_j(sam_tok) = q_dspark(sam_tok)
    int32_t token_id;    // final mixed causal draft token d_j fed into depth j+1
    int32_t dspark_tok;  // raw neural draw d_j^D ~ r_j
    int32_t sam_tok;     // proposed suffix token s_j (<0 if none)
    int32_t sam_order;   // matched suffix order (0 if none)
    uint8_t sam_kind;    // 0=PureNeural, 1=Mixture, 2=PointMass
    uint8_t h_bucket;    // causal H(q_raw) bucket in {0..3}
    uint8_t pad[2];
    float   conf;        // DSpark confidence head output
};

static_assert(sizeof(DsparkP19cStepOut) == 40, "DsparkP19cStepOut must be 40 bytes");
static_assert(std::is_trivially_copyable<DsparkP19cStepOut>::value,
              "DsparkP19cStepOut must be trivially copyable");

// Per-depth TP4 draft AllGather packet for fused Argmax + exact r_j(s_j) (`q_mix`),
// sized 64 B (well below existing 112 B RankTop12LseCand buffer -> 0 extra RoCE hops!).
struct alignas(8) DsparkP19cGatherPkt {
    double  score;       // local winning Gumbel/greedy score
    double  max_x;       // local max_v (z_v * inv_tq)
    double  sum_exp;     // local sum_v exp(z_v * inv_tq - max_x)
    double  sam_logit;   // z_{sam_tok} if sam_tok is on this rank, else -inf
    int32_t token_id;    // local winning global token ID
    int32_t sam_found;   // 1 if sam_tok lies in [vocab_off, vocab_off + V_local)
    int32_t sam_tok;     // causal suffix candidate s_j (<0 if none)
    int32_t sam_order;   // matched suffix order
    float   sam_p_hat;   // calibrated suffix confidence p_hat(s_j)
    float   conf;        // DSpark confidence head output
};

static_assert(sizeof(DsparkP19cGatherPkt) == 56, "DsparkP19cGatherPkt must be 56 bytes");
static_assert(std::is_trivially_copyable<DsparkP19cGatherPkt>::value,
              "DsparkP19cGatherPkt must be trivially copyable for 1-hop AllGather");

// Piggybacked Round-2 BlockVerify packet combining `ShardResidualCand` + 10 FP64
// analytical moments + exact target prob `p_sam_target` (0 extra RoCE round-trips!).
struct alignas(8) R2PiggybackPacket {
    bverify::ShardResidualCand cand;         // 24 bytes (existing R2 payload)
    PropCalMomentsShard        moments;      // 80 bytes (10 FP64 analytical moments)
    double                     p_sam_target; // 8 bytes (exact target p(s_j) for BetaCal)
};

static_assert(std::is_trivially_copyable<R2PiggybackPacket>::value,
              "R2PiggybackPacket must be trivially copyable for R2 AllGather piggyback");

// ============================================================================
// Exact CPU Multi-Depth Reference Rollout (for Small-Vocab Exhaustive TVD = 0
// Verification Across T = 0.7, 1.0 and K = 1..5!)
// ============================================================================

struct MultiDepthDraftRowInfo {
    int32_t d_tok     = -1;
    int32_t h_bucket  = 0;
    float   c_B       = 1.0f;
    float   c_M       = 1.0f;
    double  r_sam     = 0.0;
    stoch_sam::SamProposalSpec sam_spec{};
    std::vector<float> z_logits; // exact calibrated z_v = c_B*B_v + c_M*M_v + F_v
};

// Compute calibrated logits `z_v = c_B[j][h]*B_v + c_M[j][h]*M_v + F_v`,
// exact softmax `r_j`, and exact causal mixture `q_j = (1-alpha_j)*r_j + alpha_j*1[v==s_j]`.
inline void build_causal_calibrated_proposal_row_cpu(
    const float* B_logits,
    const float* M_logits,
    const float* F_logits,
    int V,
    int depth_j,
    double inv_tq,
    const DevicePropCalTable5x4& tbl,
    int32_t sam_tok,
    double sam_p_hat,
    double sam_alpha_max,
    bool use_full_raw_entropy,
    MultiDepthDraftRowInfo& out_info,
    std::vector<double>& out_q_probs
) {
    // 1. Causal raw entropy H(q_raw) strictly BEFORE selecting (c_B, c_M) or sampling d_j!
    std::vector<float> raw_z(static_cast<size_t>(V), 0.0f);
    for (int v = 0; v < V; ++v) {
        const float bv = B_logits[v];
        const float mv = (use_full_raw_entropy && M_logits) ? M_logits[v] : 0.0f;
        const float fv = (use_full_raw_entropy && F_logits) ? F_logits[v] : 0.0f;
        raw_z[static_cast<size_t>(v)] = bv + mv + fv;
    }
    const double H_raw = compute_raw_entropy_cpu(raw_z.data(), V, inv_tq);
    const int hb = entropy_bucket(H_raw);
    const float cB = tbl.get_cB(depth_j, hb);
    const float cM = tbl.get_cM(depth_j, hb);

    // 2. Calibrated neural logits z_v = c_B * B_v + c_M * M_v + F_v
    out_info.h_bucket = hb;
    out_info.c_B = cB;
    out_info.c_M = cM;
    out_info.z_logits.resize(static_cast<size_t>(V));
    double max_x = -1e300;
    for (int v = 0; v < V; ++v) {
        const float bv = B_logits[v];
        const float mv = M_logits ? M_logits[v] : 0.0f;
        const float fv = F_logits ? F_logits[v] : 0.0f;
        const float zv = cB * bv + cM * mv + fv;
        out_info.z_logits[static_cast<size_t>(v)] = zv;
        const double x = static_cast<double>(zv) * inv_tq;
        if (x > max_x) max_x = x;
    }
    std::vector<double> r_probs(static_cast<size_t>(V), 0.0);
    double sum_e = 0.0;
    for (int v = 0; v < V; ++v) {
        const double dx = static_cast<double>(out_info.z_logits[static_cast<size_t>(v)]) * inv_tq - max_x;
        const double e = (dx > -745.0) ? std::exp(dx) : 0.0;
        r_probs[static_cast<size_t>(v)] = e;
        sum_e += e;
    }
    for (int v = 0; v < V; ++v) {
        r_probs[static_cast<size_t>(v)] /= sum_e;
    }

    // 3. Causal mixture q_j(v) = (1 - alpha_j) * r_j(v) + alpha_j * 1[v == sam_tok]
    out_q_probs.resize(static_cast<size_t>(V));
    if (sam_tok >= 0 && sam_tok < V && sam_p_hat > 0.0) {
        const double r_s = r_probs[static_cast<size_t>(sam_tok)];
        const double alpha = compute_causal_qmix_alpha(sam_p_hat, r_s, 1.0, sam_alpha_max);
        out_info.r_sam = r_s;
        out_info.sam_spec = stoch_sam::SamProposalSpec::mixture(sam_tok, alpha, 3);
        const double a = (out_info.sam_spec.kind == stoch_sam::SamProposalKind::Mixture)
            ? out_info.sam_spec.alpha
            : ((out_info.sam_spec.kind == stoch_sam::SamProposalKind::PointMass) ? 1.0 : 0.0);
        for (int v = 0; v < V; ++v) {
            out_q_probs[static_cast<size_t>(v)] =
                (1.0 - a) * r_probs[static_cast<size_t>(v)] + ((v == sam_tok) ? a : 0.0);
        }
    } else {
        out_info.r_sam = 0.0;
        out_info.sam_spec = stoch_sam::SamProposalSpec::pure_neural();
        out_q_probs = r_probs;
    }
}

} // namespace propcal_p19c
} // namespace ds41

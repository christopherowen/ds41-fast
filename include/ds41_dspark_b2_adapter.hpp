#pragma once

// Pass 33B, DS41C16B v1. The adapter only scores an already gathered shortlist.
// Payload is row-major BF16, in the order below. All arithmetic is FP32.
#include "ds41_config.h"
#include "ds41_gumbel_top8_switch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define DS41_B2_HD __host__ __device__ __forceinline__
#else
#define DS41_B2_HD inline
#endif

namespace ds41::b2 {
constexpr int N = 16, C = 16, E = 6, F = 8, M = 16;
constexpr int H = kHiddenSize, V = kVocabSize;
constexpr int Projection = 0, Embedding = C * H, Context = Embedding + V * E;
constexpr int Hidden = Context + E * C, Bias = Hidden + M * (C + F);
constexpr int Output = Bias + M, Count = Output + M;
struct Header {
    char magic[8];
    uint32_t version, vocab, input, candidates, context, embedding, features, hidden;
    uint64_t digest;
};
static_assert(sizeof(Header) == 48 && sizeof(Header) + 2 * Count <= 2500000);

struct Adapter {
    std::vector<uint16_t> weights;
    std::vector<float> transpose;  // host microbench/reference only
    uint64_t digest = 0;
};

inline bool load(const std::string& path, Adapter& out, std::string* err = nullptr) {
    out = {};
    auto fail = [&](const char* reason) {
        if (err) *err = "DS41C16B " + path + ": " + reason;
        return false;
    };
    Header h{};
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        std::memcmp(h.magic, "DS41C16B", 8) || h.version != 1 ||
        h.vocab != V || h.input != H || h.candidates != N || h.context != C ||
        h.embedding != E || h.features != F || h.hidden != M)
        return fail("invalid header or dimensions");
    std::vector<uint16_t> data(Count);
    if (!in.read(reinterpret_cast<char*>(data.data()), 2 * Count) || in.peek() != EOF)
        return fail("invalid payload size");
    uint64_t digest = 14695981039346656037ULL;
    for (uint16_t v : data) {
        if ((v & 0x7fff) > 0x4280) return fail("non-finite or out-of-range weight");
        digest = (digest ^ (v & 255u)) * 1099511628211ULL;
        digest = (digest ^ (v >> 8)) * 1099511628211ULL;
    }
    if (digest != h.digest) return fail("payload digest mismatch");
    out.weights.swap(data);
    out.digest = digest;
    return true;
}

DS41_B2_HD float unpack(uint16_t b) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(static_cast<unsigned>(b) << 16);
#else
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

inline void prepare_host(Adapter& a) {
    a.transpose.resize(C * H);
    for (int h = 0; h < H; ++h)
        for (int c = 0; c < C; ++c)
            a.transpose[h*C+c] = unpack(a.weights[c*H+h]);
}

inline void project_host(const Adapter& a, const float* x, float* ctx) {
    float sums[4][C]{};
    for (int h = 0; h < H; h += 4)
        for (int i = 0; i < 4; ++i)
            for (int c = 0; c < C; ++c)
                sums[i][c] += x[h+i] * a.transpose[(h+i)*C+c];
    for (int c = 0; c < C; ++c)
        ctx[c] = tanhf((sums[0][c] + sums[1][c]) + (sums[2][c] + sums[3][c]));
}

// The context terms are identical across candidates. Compute each once,
// using the 22 lanes available in the existing reduction warp.
DS41_B2_HD float context_term(const uint16_t* w, const float* ctx, int i) {
    const bool bilinear = i < E;
    const uint16_t* row = w + (bilinear ? Context + i*C : Hidden + (i-E)*(C+F));
    float t = bilinear ? 0.f : unpack(w[Bias+i-E]);
    for (int c = 0; c < C; ++c) t += ctx[c] * unpack(row[c]);
    return t;
}

// Same function for the CPU fallback and one CUDA lane per candidate.
// p and entropy include the residual mass as one additional category.
DS41_B2_HD float residual(const uint16_t* w, const float* u, const float* bias, int token,
                          int i, float v, float first, float second, float p, float entropy, int depth) {
    if (static_cast<unsigned>(token) >= V) return 0.f;
    float score = 0.f;
    for (int e = 0; e < E; ++e) score += u[e] * unpack(w[Embedding+token*E+e]);
    const float f[F] = {fmaxf(v-first, -20.f)*0.25f, p, i/15.f,
                        fminf(15.f, fmaxf(-15.f, v-(i ? first : second)))*0.25f,
                        entropy, fminf(depth*0.25f, 1.f), i == 0 ? 1.f : 0.f,
                        fminf(first-second, 15.f)*0.25f};
    for (int m = 0; m < M; ++m) {
        const uint16_t* row = w + Hidden + m*(C+F);
        float t = bias[m];
        for (int k = 0; k < F; ++k) t += f[k] * unpack(row[C+k]);
        score += unpack(w[Output+m]) * fmaxf(0.f, t);
    }
    return tanhf(score);
}

inline void forward(const Adapter& a, const float* ctx, const gumbel_top8::Top8Cand* candidates,
                    int n, float lse, int depth, float* logits) {
    float terms[E+M];
    for (int i = 0; i < E+M; ++i) terms[i] = context_term(a.weights.data(), ctx, i);
    float p[N], sum = 0.f, ent = 0.f;
    for (int i = 0; i < n; ++i) {
        const float lp = fminf(0.f, fmaxf(-25.f, candidates[i].logit-lse));
        p[i] = expf(lp);
        sum += p[i];
        ent -= p[i] * lp;
    }
    const float tail = fmaxf(1e-7f, 1.f-sum);
    ent = (ent-tail*logf(tail))*0.2f;
    for (int i = 0; i < n; ++i) {
        const float v = candidates[i].logit;
        logits[i] = v + residual(a.weights.data(), terms, terms+E, candidates[i].id, i, v,
                                candidates[0].logit, candidates[n > 1 ? 1 : 0].logit, p[i], ent, depth);
    }
}

// Pass 36C. Host only, after either picker. The 17-way scores describe a
// realized proposal race, not P(target agrees | race, reached depth). Fit
// that event first, then each sibling conditional on earlier ranks missing.
// Fit on original ranks, BEFORE wrong-path reuse can replace a sibling.
struct TreeProbs {
    double primary, second, third;
};

inline double tree_logit(double x) noexcept {
    x = std::clamp(x, 1e-4, 1.-1e-4);
    return std::log(x / (1.-x));
}

// Y continuations expose neither sibling scores nor a ConfHead value.
inline double continuation_prob(int depth, double p) noexcept {
    if (!std::isfinite(p) || p <= 0.) return 0.;
    const double z = -.63445 + .62684*tree_logit(p) - .06428*std::clamp(depth, 0, 4);
    return 1. / (1. + std::exp(-z));
}

inline TreeProbs tree_probs(int depth, float conf, double p, double q, double r) noexcept {
    auto unit = [](double x) { return std::isfinite(x) ? std::clamp(x, 0., 1.) : 0.; };
    auto sigmoid = [](double x) { return 1. / (1. + std::exp(-x)); };
    p = unit(p);
    q = std::min(unit(q), 1.-p);
    r = std::min(unit(r), 1.-p-q);
    if (p == 0.) return {};
    const double b = q / std::max(1e-7, 1.-p);
    const double c = r / std::max(1e-7, 1.-p-q);
    const int d = std::clamp(depth, 0, 4);
    const bool has_conf = conf >= 0.f && conf <= 1.f;
    const double primary = sigmoid(has_conf
        ? -1.81113 + .53286*tree_logit(p) + 1.86994*conf + .10081*d + .68846*b
        : -1.25665 + .60016*tree_logit(p) - .05866*d + 1.20759*b);
    auto sibling = [&](double x) {
        if (x <= 0.) return 0.;
        return sigmoid(has_conf ? -1.33627 + .70282*tree_logit(x) + 1.24444*conf
                                : -.89111 + .77839*tree_logit(x));
    };
    const double second = (1.-primary)*sibling(b);
    return {primary, second, (1.-primary-second)*sibling(c)};
}

// Use the existing position/token Philox draws. The 17-way softmax is a
// planning heuristic only. It never enters the target sampler.
inline gumbel_top8::Top16PickResult pick(const Adapter& a, const float* ctx,
        const gumbel_top8::RankTop12LseCand* ranks, int world, uint64_t seed,
        uint64_t pos, int depth) {
    using namespace gumbel_top8;
    Top8Cand cand[kTop16MaxCands];
    double tail = gt8_neg_inf();
    const int n = gather_top16_lse_from_asym_ranks(ranks, world, cand, tail, 1.);
    Top16PickResult out{};
    if (n <= 0 || n > N) return out;
    const double mx = std::max<double>(cand[0].logit, tail);
    double z = std::exp(tail-mx);
    for (int i = 0; i < n; ++i) z += std::exp(cand[i].logit-mx);
    float s[N];
    forward(a, ctx, cand, n, static_cast<float>(mx+std::log(z)), depth, s);
    int order[N];
    for (int i = 0; i < n; ++i) {
        s[i] += static_cast<float>(philox_ds41_gumbel_f64(seed, pos, cand[i].id));
        int j = i;
        while (j && s[i] > s[order[j-1]]) {
            order[j] = order[j-1];
            --j;
        }
        order[j] = i;
    }
    const double m = std::max<double>(s[order[0]], tail);
    z = std::exp(tail-m);
    for (int i = 0; i < n; ++i) z += std::exp(s[i]-m);
    out.primary_id = cand[order[0]].id;
    out.fork_alt_id = n > 1 ? cand[order[1]].id : -1;
    out.fork2_alt_id = n > 2 ? cand[order[2]].id : -1;
    out.pi_primary = std::exp(s[order[0]]-m)/z;
    out.pi_alt = n > 1 ? std::exp(s[order[1]]-m)/z : 0.;
    out.pi_alt2 = n > 2 ? std::exp(s[order[2]]-m)/z : 0.;
    out.is_gumbel_posterior = 1;
    return out;
}

#ifdef __CUDACC__
// One launch for the entire [batch, K] block. No atomics, no dependencies
// across rows, and no new collective or per-depth projection launch.
template<int = 0>
__global__ void project(const uint16_t* w, const __nv_bfloat16* x, float* ctx) {
    const int row = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    float sum = 0.f;
    for (int h = t; h < H; h += 256)
        sum += __bfloat162float(x[row*H+h]) * unpack(w[c*H+h]);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ float part[8];
    if (!(t & 31)) part[t/32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = t < 8 ? part[t] : 0.f;
        for (int d = 4; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!t) ctx[row*C+c] = tanhf(sum);
    }
}
#endif
} // namespace ds41::b2
#undef DS41_B2_HD

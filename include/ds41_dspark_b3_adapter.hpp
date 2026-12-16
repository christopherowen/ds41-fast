#pragma once

// Pass 38B. DS41C16C v1 scores only T=1 shared-Gumbel proposals.
// No sampler state, verifier decisions or wall-clock inputs.
#include "ds41_block_verify.hpp"
#include "ds41_config.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define DS41_B3_HD __host__ __device__ __forceinline__
#else
#define DS41_B3_HD inline
#endif

namespace ds41::b3 {
constexpr int V = kVocabSize, H = kHiddenSize, N = 16, K = 5;
constexpr int C = 64, E = 16, F = 16, M = 16, P = 32, W = 32;
static_assert(E + M == 32 && W == 32 && F == 11 + K && P == 27 + K);

// Row-major binary16 payload. The scale is part of the agreed digest.
constexpr int Scale = 0, Projection = 1, Embedding = Projection + C*H;
constexpr int Context = Embedding + V*E, Hidden = Context + E*C;
constexpr int Bias = Hidden + M*(C+F), Output = Bias + M;
constexpr int Plan = Output + M, PlanBias = Plan + W*P;
constexpr int Classes = PlanBias + W, ClassBias = Classes + 4*W, Count = ClassBias + 4;
struct Header {
    char magic[8];
    uint32_t version, vocab, input, candidates, context, embedding, features, hidden, plan, width;
    uint64_t digest;
};
static_assert(sizeof(Header) == 56 && sizeof(Header) + 2*Count == 4799426);

struct Adapter {
    std::vector<uint16_t> weights;
    uint64_t digest = 0;
    bool enabled() const { return weights.size() == Count; }
};

inline bool load(const std::string& path, Adapter& out, std::string* err = nullptr) {
    out = {};
    if (err) err->clear();
    auto fail = [&](const char* reason) {
        if (err) *err = "DS41C16C " + path + ": " + reason;
        return false;
    };
    Header h{};
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        std::memcmp(h.magic, "DS41C16C", 8) || h.version != 1 || h.vocab != V ||
        h.input != H || h.candidates != N || h.context != C || h.embedding != E ||
        h.features != F || h.hidden != M || h.plan != P || h.width != W)
        return fail("invalid header or dimensions");
    std::vector<uint16_t> weights(Count);
    if (!in.read(reinterpret_cast<char*>(weights.data()), 2*Count) || in.peek() != EOF)
        return fail("invalid payload size");
    if (weights[Scale] == 0 || weights[Scale] > 0x4200) return fail("scale outside (0,3]");
    uint64_t digest = 14695981039346656037ULL;
    for (uint16_t w : weights) {
        if ((w & 0x7fff) > 0x5400) return fail("nonfinite or excessive weight");
        digest = (digest ^ (w & 255u))*1099511628211ULL;
        digest = (digest ^ (w >> 8))*1099511628211ULL;
    }
    if (digest != h.digest) return fail("digest mismatch");
    out.weights.swap(weights);
    out.digest = digest;
    return true;
}

// Startup only. An explicit but invalid selection must fail closed on every rank.
inline bool load_env(Adapter& out, std::string* err = nullptr) {
    out = {};
    if (err) err->clear();
    const char* path = std::getenv("DS41_DSPARK_B3_ADAPTER");
    if (!path || !*path) return true;
    const char* b2 = std::getenv("DS41_DSPARK_B2_ADAPTER");
    if (b2 && *b2) {
        if (err) *err = "select only one DSpark adapter (B2 or B3)";
        return false;
    }
    return load(path, out, err);
}

DS41_B3_HD float unpack(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t exp = (h >> 10) & 31u;
    if (!exp) return (h & 1023u) * ((h & 0x8000) ? -0x1p-24f : 0x1p-24f);
    const uint32_t bits = (uint32_t(h & 0x8000) << 16) |
        ((exp == 31 ? 255u : exp+112u) << 23) | (uint32_t(h & 1023) << 13);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

// Same FP32 FMA order on both paths. Round nonlinearities from binary64.
DS41_B3_HD float squash(float v) { return static_cast<float>(tanh(double(v))); }
DS41_B3_HD float ex(float v) { return static_cast<float>(exp(double(v))); }
DS41_B3_HD float clip(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }

template<int Size>
DS41_B3_HD float dot(const uint16_t* w, const float* x, float s) {
    for (int i = 0; i < Size; ++i) s = fmaf(unpack(w[i]), x[i], s);
    return s;
}

// Mirror the two-level projection kernel reduction exactly, including its stride.
inline void project_host(const uint16_t* w, const float* x, float* ctx) {
    for (int c = 0; c < C; ++c) {
        float sum[256]{};
        for (int h = 0; h < H; ++h)
            sum[h%256] = fmaf(unpack(w[Projection+c*H+h]), x[h], sum[h%256]);
        for (int i = 0; i < 256; i += 32) {
            for (int d = 16; d; d >>= 1)
                for (int j = 0; j < d; ++j) sum[i+j] += sum[i+j+d];
            sum[i/32] = sum[i];
        }
        for (int d = 4; d; d >>= 1)
            for (int j = 0; j < d; ++j) sum[j] += sum[j+d];
        ctx[c] = squash(sum[0]);
    }
}

// Sorted descending clean logits, distinct valid IDs, full-vocabulary clean LSE.
// Use absolute sequence position (including depth) and the request's seed.
struct Packet {
    uint64_t seed, pos;
    int n, prev, depth;
    float conf, lse;
    int id[N];
    float v[N];
};
struct Result {
    int id[3];       // primary, two siblings in proposal order
    float prob[4];   // unconditional masses given reach, including OTHER
};
struct Scratch {
    float term[E+M], p[N], lp[N], tail, logtail, entropy;
    float clean[N], noise[N], score[N], other[N];
    int order[N];
    float feature[P], hidden[W], logits[4];
};

DS41_B3_HD float confidence(const Packet& a) {
    return a.conf >= 0.f && a.conf <= 1.f ? a.conf : -1.f;
}
DS41_B3_HD int depth(const Packet& a) {
    return a.depth < 0 ? 0 : (a.depth < K ? a.depth : K-1);
}
DS41_B3_HD void prepare_lane(const uint16_t* w, const float* ctx, const Packet& a,
                             Scratch& s, int i) {
    if (i < E) s.term[i] = dot<C>(w + Context+i*C, ctx, 0.f);
    else s.term[i] = dot<C>(w + Hidden+(i-E)*(C+F), ctx, unpack(w[Bias+i-E]));
    if (i < a.n) {
        s.lp[i] = clip(a.v[i]-a.lse, -25.f, 0.f);
        s.p[i] = ex(s.lp[i]);
        s.noise[i] = static_cast<float>(bverify::philox_verify_gumbel_f64(
            a.seed, a.pos, a.id[i], bverify::kDomainDraftGumbel));
    }
}

DS41_B3_HD void distribution(const Packet& a, Scratch& s) {
    double sum = 0.;
    float ent = 0.f;
    for (int i = 0; i < a.n; ++i) {
        sum += s.p[i];
        ent = fmaf(-s.p[i], s.lp[i], ent);
    }
    s.tail = clip(float(1.-sum), 1e-7f, 1.f);
    s.logtail = float(log(double(s.tail)));
    s.entropy = fmaf(-s.tail, s.logtail, ent)*.2f;
}

DS41_B3_HD void correct(const uint16_t* w, const Packet& a, Scratch& s, int i) {
    const float v = a.v[i];
    float f[F] = {clip(v, -64.f, 64.f)/32, clip(v-a.v[0], -20.f, 0.f)*.25f,
                  s.p[i], s.entropy, i/15.f, float(a.id[i] == a.prev), confidence(a),
                  (a.lse+s.logtail)/32, s.tail, clip(a.v[0]-a.v[1], 0.f, 16.f)*.25f,
                  float(i == 0)};
    f[11+depth(a)] = 1.f;
    float raw = dot<E>(w+Embedding+a.id[i]*E, s.term, 0.f);
    for (int m = 0; m < M; ++m) {
        const float h = dot<F>(w+Hidden+m*(C+F)+C, f, s.term[E+m]);
        raw = fmaf(unpack(w[Output+m]), fmaxf(h, 0.f), raw);
    }
    s.clean[i] = fmaf(unpack(w[Scale]), squash(raw), v);
    s.score[i] = s.clean[i] + s.noise[i];
}

DS41_B3_HD void rank_lane(const Packet& a, Scratch& s, int i) {
    int rank = 0;
    for (int j = 0; j < a.n; ++j)
        rank += s.score[j] > s.score[i] || (s.score[j] == s.score[i] && j < i);
    s.order[rank] = i;
}

DS41_B3_HD void plan_lane(const Packet& a, Scratch& s, int r) {
    const int i = s.order[r];
    const float best = s.score[s.order[0]];
    if (r >= 3) {
        s.other[r] = ex(s.score[i]-best);
        return;
    }
    float* f = s.feature + 6*r;
    const float z = s.clean[i]-a.lse;
    f[0] = clip(z, -20.f, 4.f)*.25f;
    f[1] = s.noise[i]*.25f;
    f[2] = fminf(20.f, best-s.score[i])*.25f;
    f[3] = i/15.f;
    f[4] = (i-r)/15.f;
    f[5] = ex(clip(z, -25.f, 3.f));
    s.feature[18+r] = r+1 < a.n ? fminf(20.f, s.score[i]-s.score[s.order[r+1]])*.25f : 5.f;
}

DS41_B3_HD void plan_global(const Packet& a, Scratch& s) {
    float* f = s.feature;
    f[21] = s.tail;
    f[22] = s.logtail*.2f;
    f[23] = s.entropy;
    f[24] = confidence(a);
    f[25] = clip(s.score[s.order[0]]-a.lse-s.logtail, -20.f, 20.f)*.2f;
    f[26] = 0.f;
    for (int i = 3; i < a.n; ++i) f[26] += s.other[i];
    for (int d = 0; d < K; ++d) f[27+d] = float(d == depth(a));
}

DS41_B3_HD void plan_hidden(const uint16_t* w, Scratch& s, int i) {
    s.hidden[i] = fmaxf(0.f, dot<P>(w+Plan+i*P, s.feature, unpack(w[PlanBias+i])));
}
DS41_B3_HD void plan_output(const uint16_t* w, Scratch& s, int i) {
    s.logits[i] = dot<W>(w+Classes+i*W, s.hidden, unpack(w[ClassBias+i]));
}
DS41_B3_HD void finish(const Packet& a, const Scratch& s, Result& out) {
    for (int i = 0; i < 3; ++i) out.id[i] = a.id[s.order[i]];
    float mx = s.logits[0], sum = 0.f;
    for (int i = 1; i < 4; ++i) mx = fmaxf(mx, s.logits[i]);
    for (int i = 0; i < 4; ++i) {
        out.prob[i] = ex(s.logits[i]-mx);
        sum += out.prob[i];
    }
    for (int i = 0; i < 4; ++i) out.prob[i] /= sum;
}

DS41_B3_HD bool valid(const Packet& a) {
    if (a.n < 3 || a.n > N || !(fabsf(a.lse) < 1e8f)) return false;
    for (int i = 0; i < a.n; ++i)
        if (unsigned(a.id[i]) >= V || !(fabsf(a.v[i]) < 1e8f) ||
            (i && a.v[i] > a.v[i-1])) return false;
    return true;
}
DS41_B3_HD Result unavailable() { return {{-1,-1,-1}, {0.f,0.f,0.f,1.f}}; }

inline Result evaluate(const uint16_t* w, const float* ctx, const Packet& a, Scratch& s) {
    if (!valid(a)) return unavailable();
    for (int i = 0; i < 32; ++i) prepare_lane(w, ctx, a, s, i);
    distribution(a, s);
    for (int i = 0; i < a.n; ++i) correct(w, a, s, i);
    for (int i = 0; i < a.n; ++i) rank_lane(a, s, i);
    for (int i = 0; i < a.n; ++i) plan_lane(a, s, i);
    plan_global(a, s);
    for (int i = 0; i < W; ++i) plan_hidden(w, s, i);
    for (int i = 0; i < 4; ++i) plan_output(w, s, i);
    Result out;
    finish(a, s, out);
    return out;
}

#ifdef __CUDACC__
// Grid (64, batch*K), 256 threads. One projection launch per block of proposals.
template<int = 0>
__global__ void project(const uint16_t* w, const __nv_bfloat16* x, float* ctx) {
    const int t = threadIdx.x, row = blockIdx.y, c = blockIdx.x;
    float sum = 0.f;
    for (int h = t; h < H; h += 256)
        sum = fmaf(unpack(w[Projection+c*H+h]), __bfloat162float(x[row*H+h]), sum);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ float part[8];
    if (!(t & 31)) part[t/32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = t < 8 ? part[t] : 0.f;
        for (int d = 4; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!t) ctx[row*C+c] = squash(sum);
    }
}

// All 32 lanes participate. Supply one shared Scratch and shared/global Result per warp.
__device__ __forceinline__ void evaluate_warp(const uint16_t* w, const float* ctx,
                                             const Packet& a, Scratch& s, Result& out) {
    const int i = threadIdx.x & 31;
    if (!valid(a)) {
        if (!i) out = unavailable();
        __syncwarp();
        return;
    }
    prepare_lane(w, ctx, a, s, i);
    __syncwarp();
    if (!i) distribution(a, s);
    __syncwarp();
    if (i < a.n) correct(w, a, s, i);
    __syncwarp();
    if (i < a.n) rank_lane(a, s, i);
    __syncwarp();
    if (i < a.n) plan_lane(a, s, i);
    __syncwarp();
    if (!i) plan_global(a, s);
    __syncwarp();
    plan_hidden(w, s, i);
    __syncwarp();
    if (i < 4) plan_output(w, s, i);
    __syncwarp();
    if (!i) finish(a, s, out);
    __syncwarp();
}

template<int = 0>
__global__ void score_depth(const uint16_t* w, const float* ctx, const Packet* packets,
                            Result* out, int stride, int j) {
    __shared__ Scratch scratch;
    const int row = blockIdx.x*stride + j;
    evaluate_warp(w, ctx+row*C, packets[row], scratch, out[row]);
}
#endif
} // namespace ds41::b3
#undef DS41_B3_HD

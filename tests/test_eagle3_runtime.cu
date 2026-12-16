// ============================================================================
// tests/test_eagle3_runtime.cu — Verification & L2-Speed Benchmark for
//                                L2-Resident EAGLE-3 Drafter (`.ds41_eagle3`)
//
// Verifies on GB10 (sm_121a):
//   [Test 1] Exact `.ds41_eagle3` binary format loading + 100% BIT-EXACT
//            parity vs independent CPU FP32 reference of Ds41Eagle3ResidualDrafter
//            for BOTH num_passes=1 and num_passes=2 (+ session LoRA) at T=0.0 & T=0.8!
//   [Test 2] Full Production 19.43 MB (V=129280, R=96, H=1280, Q=20/KV=4, I=3328)
//            L2-resident `draft_eagle3_block` latency (< 2.0 ms for B=1, K=6!).
//   [Test 3] Full E2E Speculative Verify (EAGLE-3 K=5 vs Target-Only K=0)
//            across L0..L2 (SWA + CSA2 2:1 carry) — 100% BIT-EXACT at T=0.0 & T=0.8 (B=2)!
// ============================================================================

#include "ds41_fast.h"
#include "ds41_tp4_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do {                                                     \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                     cudaGetErrorString(err__));                                  \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

namespace {

// Deterministic splitmix64 PRNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

// Exact binary structs matching train/eagle3/export_eagle3_l2.py
struct Eagle3Hdr {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t vocab_size;
    uint32_t vocab_rank;
    uint32_t hidden_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_intermediate;
    uint32_t tap_bottleneck;
    uint32_t aux_features;
    uint32_t num_tensors;
    uint64_t payload_bytes;
    uint64_t file_bytes;
    uint8_t  payload_sha256[32];
    uint32_t engram_tap_dim;
    uint32_t num_passes;
    uint32_t engram_pool_spec_ver;
    uint8_t  reserved[12];
};

struct Eagle3Ent {
    char     name[56];
    uint32_t dtype_id;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
    uint8_t  sha256[32];
};

static_assert(sizeof(Eagle3Hdr) == 128);
static_assert(sizeof(Eagle3Ent) == 128);

static constexpr float kE2m1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Quantize FP32 [rows, cols] into packed MXFP4 bytes (nibbles + scales) and return dequantized FP32
std::vector<uint8_t> pack_mxfp4_synthetic(
    Rng& rng, int rows, int cols, float scale_range, std::vector<float>* deq_out = nullptr
) {
    const size_t n = static_cast<size_t>(rows) * cols;
    const size_t nib_bytes = n / 2;
    const size_t sc_bytes  = n / 32;
    std::vector<uint8_t> raw(nib_bytes + sc_bytes);
    if (deq_out) deq_out->resize(n);

    // Pick UE8M0 scale near scale_range (exponent 120..124 -> 2^-7..2^-3)
    const int base_exp = static_cast<int>(std::floor(std::log2(std::max(scale_range, 1e-4f)))) + 127;
    const uint8_t ue_lo = static_cast<uint8_t>(std::max(100, std::min(140, base_exp - 1)));

    for (size_t b = 0; b < sc_bytes; ++b) {
        uint8_t ue = static_cast<uint8_t>(ue_lo + (rng.next_u64() & 3u));
        raw[nib_bytes + b] = ue;
        float sc = std::ldexp(1.0f, static_cast<int>(ue) - 127);
        for (int p = 0; p < 16; ++p) {
            uint8_t c0 = static_cast<uint8_t>(rng.next_u64() & 15u);
            uint8_t c1 = static_cast<uint8_t>(rng.next_u64() & 15u);
            if ((c0 & 7u) == 0u) c0 = 0u;
            if ((c1 & 7u) == 0u) c1 = 0u;
            raw[b * 16 + p] = static_cast<uint8_t>(c0 | (c1 << 4));
            if (deq_out) {
                float v0 = ((c0 & 8u) ? -kE2m1Lut[c0 & 7u] : kE2m1Lut[c0 & 7u]) * sc;
                float v1 = ((c1 & 8u) ? -kE2m1Lut[c1 & 7u] : kE2m1Lut[c1 & 7u]) * sc;
                (*deq_out)[b * 32 + 2 * p]     = v0;
                (*deq_out)[b * 32 + 2 * p + 1] = v1;
            }
        }
    }
    return raw;
}

std::vector<uint8_t> pack_int8_rowwise_synthetic(
    Rng& rng, int rows, int cols, float scale, std::vector<float>* deq_out = nullptr
) {
    const size_t w_bytes = static_cast<size_t>(rows) * cols;
    const size_t s_bytes = static_cast<size_t>(rows) * 2;
    std::vector<uint8_t> raw(w_bytes + s_bytes);
    if (deq_out) deq_out->resize(w_bytes);

    __half* sc_ptr = reinterpret_cast<__half*>(raw.data() + w_bytes);
    for (int r = 0; r < rows; ++r) {
        __half hs = __float2half(scale * rng.uniform(0.5f, 1.5f));
        sc_ptr[r] = hs;
        float sf = __half2float(hs);
        for (int c = 0; c < cols; ++c) {
            int8_t qi = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255u) - 127);
            raw[static_cast<size_t>(r) * cols + c] = static_cast<uint8_t>(qi);
            if (deq_out) (*deq_out)[static_cast<size_t>(r) * cols + c] = static_cast<float>(qi) * sf;
        }
    }
    return raw;
}

std::vector<uint8_t> pack_fp16_synthetic(
    Rng& rng, size_t numel, float lo, float hi, std::vector<float>* deq_out = nullptr
) {
    std::vector<uint8_t> raw(numel * 2);
    __half* hp = reinterpret_cast<__half*>(raw.data());
    if (deq_out) deq_out->resize(numel);
    for (size_t i = 0; i < numel; ++i) {
        __half hv = __float2half(rng.uniform(lo, hi));
        hp[i] = hv;
        if (deq_out) (*deq_out)[i] = __half2float(hv);
    }
    return raw;
}

struct CpuEagle3Ref {
    int V, R, H, n_q, n_kv, hd, I, tap_bn, tap_in, aux_f, num_passes, lora_r;
    bool has_lora = false;
    std::vector<float> q_w, k_w, v_w, o_w, g_w, u_w, d_w, vdict_w, rec_w;
    std::vector<float> tap_down_w, tap_up_w, embed_up_w, lm_proj_w;
    std::vector<float> attn_norm_w, ffn_norm_w, final_norm_w, vbias_w, aux_w;
    std::vector<float> lora_a_w, lora_b_w;
};

// Write `.ds41_eagle3` binary matching export_eagle3_l2.py byte-for-byte
size_t write_synthetic_eagle3_file(
    const std::string& path,
    int V, int R, int H, int n_q, int n_kv, int hd, int I,
    int tap_bn, int tap_in, int num_passes, bool with_lora, uint64_t seed,
    CpuEagle3Ref* ref_out = nullptr
) {
    Rng rng(seed);
    struct Spec {
        std::string name;
        uint32_t dtype_id;
        std::vector<uint32_t> shape;
        std::vector<uint8_t> raw;
    };
    const int kv_dim = n_kv * hd;
    const int aux_f = 16;
    const int lora_r = 8;

    if (ref_out) {
        ref_out->V = V; ref_out->R = R; ref_out->H = H;
        ref_out->n_q = n_q; ref_out->n_kv = n_kv; ref_out->hd = hd;
        ref_out->I = I; ref_out->tap_bn = tap_bn; ref_out->tap_in = tap_in;
        ref_out->aux_f = aux_f; ref_out->num_passes = num_passes;
        ref_out->lora_r = lora_r; ref_out->has_lora = with_lora;
    }

    std::vector<Spec> specs;
    auto add_mxfp4 = [&](const char* nm, int r, int c, float sc, std::vector<float>* deq) {
        specs.push_back({nm, 0u, {static_cast<uint32_t>(r), static_cast<uint32_t>(c)},
                         pack_mxfp4_synthetic(rng, r, c, sc, deq)});
    };
    auto add_int8 = [&](const char* nm, int r, int c, float sc, std::vector<float>* deq) {
        specs.push_back({nm, 1u, {static_cast<uint32_t>(r), static_cast<uint32_t>(c)},
                         pack_int8_rowwise_synthetic(rng, r, c, sc, deq)});
    };
    auto add_fp16 = [&](const char* nm, std::vector<uint32_t> sh, float lo, float hi, std::vector<float>* deq) {
        size_t n = 1;
        for (uint32_t d : sh) n *= d;
        specs.push_back({nm, 2u, sh, pack_fp16_synthetic(rng, n, lo, hi, deq)});
    };

    add_mxfp4("block.q_proj.weight",    H, H, 0.015f, ref_out ? &ref_out->q_w : nullptr);
    add_mxfp4("block.k_proj.weight",    kv_dim, H, 0.015f, ref_out ? &ref_out->k_w : nullptr);
    add_mxfp4("block.v_proj.weight",    kv_dim, H, 0.015f, ref_out ? &ref_out->v_w : nullptr);
    add_mxfp4("block.o_proj.weight",    H, H, 0.015f, ref_out ? &ref_out->o_w : nullptr);
    add_mxfp4("block.gate_proj.weight", I, H, 0.015f, ref_out ? &ref_out->g_w : nullptr);
    add_mxfp4("block.up_proj.weight",   I, H, 0.015f, ref_out ? &ref_out->u_w : nullptr);
    add_mxfp4("block.down_proj.weight", H, I, 0.015f, ref_out ? &ref_out->d_w : nullptr);
    add_mxfp4("vocab_dict",             V, R, 0.04f,  ref_out ? &ref_out->vdict_w : nullptr);
    add_fp16("embed_up.weight",         {static_cast<uint32_t>(H), static_cast<uint32_t>(R)}, -0.1f, 0.1f, ref_out ? &ref_out->embed_up_w : nullptr);
    add_fp16("lm_proj.weight",          {static_cast<uint32_t>(R), static_cast<uint32_t>(H)}, -0.1f, 0.1f, ref_out ? &ref_out->lm_proj_w : nullptr);
    add_int8("tap_down.weight",         tap_bn, tap_in, 0.001f, ref_out ? &ref_out->tap_down_w : nullptr);
    add_fp16("tap_up.weight",           {static_cast<uint32_t>(H), static_cast<uint32_t>(tap_bn)}, -0.1f, 0.1f, ref_out ? &ref_out->tap_up_w : nullptr);
    add_mxfp4("rec_proj.weight",        H, H, 0.015f, ref_out ? &ref_out->rec_w : nullptr);
    add_fp16("block.attn_norm.weight",  {static_cast<uint32_t>(H)}, 0.8f, 1.2f, ref_out ? &ref_out->attn_norm_w : nullptr);
    add_fp16("block.ffn_norm.weight",   {static_cast<uint32_t>(H)}, 0.8f, 1.2f, ref_out ? &ref_out->ffn_norm_w : nullptr);
    add_fp16("final_norm.weight",       {static_cast<uint32_t>(H)}, 0.8f, 1.2f, ref_out ? &ref_out->final_norm_w : nullptr);
    add_fp16("vocab_bias",              {static_cast<uint32_t>(V)}, -0.2f, 0.2f, ref_out ? &ref_out->vbias_w : nullptr);
    add_fp16("aux_head.weight",         {static_cast<uint32_t>(aux_f), static_cast<uint32_t>(H)}, -0.05f, 0.05f, ref_out ? &ref_out->aux_w : nullptr);
    if (with_lora) {
        add_fp16("session_lora_A", {static_cast<uint32_t>(lora_r), static_cast<uint32_t>(H)}, -0.08f, 0.08f, ref_out ? &ref_out->lora_a_w : nullptr);
        add_fp16("session_lora_B", {static_cast<uint32_t>(R), static_cast<uint32_t>(lora_r)}, -0.08f, 0.08f, ref_out ? &ref_out->lora_b_w : nullptr);
    }

    uint64_t payload_bytes = 0;
    for (const auto& s : specs) payload_bytes += s.raw.size();
    const uint64_t data_start = 128ULL + static_cast<uint64_t>(specs.size()) * 128ULL;

    Eagle3Hdr hdr{};
    std::memcpy(hdr.magic, "DS41EAG3", 8);
    hdr.version = 1u;
    hdr.flags = with_lora ? 1u : 0u;
    hdr.vocab_size = static_cast<uint32_t>(V);
    hdr.vocab_rank = static_cast<uint32_t>(R);
    hdr.hidden_size = static_cast<uint32_t>(H);
    hdr.num_q_heads = static_cast<uint32_t>(n_q);
    hdr.num_kv_heads = static_cast<uint32_t>(n_kv);
    hdr.head_dim = static_cast<uint32_t>(hd);
    hdr.ffn_intermediate = static_cast<uint32_t>(I);
    hdr.tap_bottleneck = static_cast<uint32_t>(tap_bn);
    hdr.aux_features = static_cast<uint32_t>(aux_f);
    hdr.num_tensors = static_cast<uint32_t>(specs.size());
    hdr.payload_bytes = payload_bytes;
    hdr.file_bytes = data_start + payload_bytes;
    hdr.engram_tap_dim = 0u;
    hdr.num_passes = static_cast<uint32_t>(num_passes);
    hdr.engram_pool_spec_ver = 0u;

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    uint64_t cur_off = data_start;
    for (const auto& s : specs) {
        Eagle3Ent e{};
        std::memcpy(e.name, s.name.data(), std::min<size_t>(s.name.size(), sizeof(e.name)));
        e.dtype_id = s.dtype_id;
        e.ndim = static_cast<uint32_t>(s.shape.size());
        for (size_t i = 0; i < s.shape.size() && i < 4; ++i) e.shape[i] = s.shape[i];
        e.offset = cur_off;
        e.nbytes = s.raw.size();
        cur_off += s.raw.size();
        f.write(reinterpret_cast<const char*>(&e), sizeof(e));
    }
    for (const auto& s : specs) {
        f.write(reinterpret_cast<const char*>(s.raw.data()), static_cast<std::streamsize>(s.raw.size()));
    }
    f.close();
    return static_cast<size_t>(payload_bytes);
}

// Independent CPU FP32 reference matching model_eagle3_1214.py exactly!
std::vector<int32_t> cpu_eagle3_draft(
    const CpuEagle3Ref& m,
    const std::vector<std::vector<float>>& slot_taps_f32,
    const std::vector<int32_t>& slot_ids,
    const std::vector<int32_t>& input_tokens,
    const std::vector<int32_t>& anchor_positions,
    int K,
    const std::vector<ds41::SampleParams>& sps,
    double gcouple
) {
    const int B = static_cast<int>(slot_ids.size());
    const int kv_dim = m.n_kv * m.hd;
    const int gqa_rep = m.n_q / m.n_kv;

    auto matvec = [](const std::vector<float>& W, const std::vector<float>& x, int N, int K_dim) {
        std::vector<float> y(N, 0.0f);
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K_dim; ++c) acc += static_cast<double>(W[static_cast<size_t>(r) * K_dim + c]) * x[c];
            y[r] = static_cast<float>(acc);
        }
        return y;
    };
    auto rmsnorm = [](const std::vector<float>& x, const std::vector<float>& w) {
        int H = static_cast<int>(x.size());
        double sq = 0.0;
        for (int i = 0; i < H; ++i) sq += static_cast<double>(x[i]) * x[i];
        float inv = 1.0f / std::sqrt(static_cast<float>(sq / H) + 1e-6f);
        std::vector<float> y(H);
        for (int i = 0; i < H; ++i) y[i] = x[i] * inv * w[i];
        return y;
    };
    auto apply_rope = [](std::vector<float>& v, int n_h, int hd, int pos) {
        int half = hd / 2;
        for (int h = 0; h < n_h; ++h) {
            for (int i = 0; i < half; ++i) {
                float freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(hd));
                float ang = static_cast<float>(pos) * freq;
                float c = std::cos(ang), s = std::sin(ang);
                float x1 = v[h * hd + i], x2 = v[h * hd + i + half];
                v[h * hd + i]        = x1 * c - x2 * s;
                v[h * hd + i + half] = x2 * c + x1 * s;
            }
        }
    };

    std::vector<int32_t> out(static_cast<size_t>(B) * K, 0);
    for (int b = 0; b < B; ++b) {
        // 1. fuse_target_taps
        std::vector<float> bn = matvec(m.tap_down_w, slot_taps_f32[slot_ids[b]], m.tap_bn, m.tap_in);
        for (float& v : bn) v = v / (1.0f + std::exp(-v));
        std::vector<float> state = matvec(m.tap_up_w, bn, m.H, m.tap_bn);

        std::vector<std::vector<std::vector<float>>> k_cache(m.num_passes);
        std::vector<std::vector<std::vector<float>>> v_cache(m.num_passes);
        int32_t cur_tok = input_tokens[b];

        for (int d = 0; d < K; ++d) {
            std::vector<float> lr(m.R);
            for (int r = 0; r < m.R; ++r) lr[r] = m.vdict_w[static_cast<size_t>(cur_tok) * m.R + r];
            std::vector<float> x = matvec(m.embed_up_w, lr, m.H, m.R);
            for (int i = 0; i < m.H; ++i) x[i] += state[i];

            for (int p = 0; p < m.num_passes; ++p) {
                auto hn = rmsnorm(x, m.attn_norm_w);
                auto q = matvec(m.q_w, hn, m.H, m.H);
                auto k = matvec(m.k_w, hn, kv_dim, m.H);
                auto v = matvec(m.v_w, hn, kv_dim, m.H);
                apply_rope(q, m.n_q, m.hd, d);
                apply_rope(k, m.n_kv, m.hd, d);
                k_cache[p].push_back(k);
                v_cache[p].push_back(v);

                std::vector<float> ao(m.H, 0.0f);
                float scale = 1.0f / std::sqrt(static_cast<float>(m.hd));
                for (int qh = 0; qh < m.n_q; ++qh) {
                    int kvh = qh / gqa_rep;
                    std::vector<float> scores(d + 1);
                    float mx = -1e30f;
                    for (int t = 0; t <= d; ++t) {
                        float dot = 0.0f;
                        for (int i = 0; i < m.hd; ++i) dot += q[qh * m.hd + i] * k_cache[p][t][kvh * m.hd + i];
                        scores[t] = dot * scale;
                        mx = std::max(mx, scores[t]);
                    }
                    float ls = 0.0f;
                    for (int t = 0; t <= d; ++t) { scores[t] = std::exp(scores[t] - mx); ls += scores[t]; }
                    for (int i = 0; i < m.hd; ++i) {
                        float acc = 0.0f;
                        for (int t = 0; t <= d; ++t) acc += (scores[t] / ls) * v_cache[p][t][kvh * m.hd + i];
                        ao[qh * m.hd + i] = acc;
                    }
                }
                auto o_out = matvec(m.o_w, ao, m.H, m.H);
                for (int i = 0; i < m.H; ++i) x[i] += o_out[i];

                auto fn = rmsnorm(x, m.ffn_norm_w);
                auto g = matvec(m.g_w, fn, m.I, m.H);
                auto u = matvec(m.u_w, fn, m.I, m.H);
                std::vector<float> act(m.I);
                for (int i = 0; i < m.I; ++i) act[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                auto dn = matvec(m.d_w, act, m.H, m.I);
                for (int i = 0; i < m.H; ++i) x[i] += dn[i];
            }

            auto h = rmsnorm(x, m.final_norm_w);
            if (d + 1 < K) {
                auto rec = matvec(m.rec_w, h, m.H, m.H);
                for (int i = 0; i < m.H; ++i) state[i] = h[i] + rec[i];
            }
            auto z = matvec(m.lm_proj_w, h, m.R, m.H);
            if (m.has_lora) {
                auto la = matvec(m.lora_a_w, h, m.lora_r, m.H);
                auto lb = matvec(m.lora_b_w, la, m.R, m.lora_r);
                for (int i = 0; i < m.R; ++i) z[i] += lb[i];
            }

            auto logits = matvec(m.vdict_w, z, m.V, m.R);
            const float temp = sps[b].temperature;
            const bool greedy = (!std::isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
            const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
            const uint64_t spos = static_cast<uint64_t>(anchor_positions[b] + 1 + d);
            double best_s = -1e300;
            int32_t best_id = 0;
            for (int v = 0; v < m.V; ++v) {
                double lv = static_cast<double>(logits[v] + m.vbias_w[v]);
                double s = greedy ? lv : (lv * inv_t + gcouple * ds41::Philox4x32::gumbel_f64(sps[b].seed, spos, static_cast<uint32_t>(v)));
                if (s > best_s || (s == best_s && v < best_id)) {
                    best_s = s;
                    best_id = v;
                }
            }
            out[static_cast<size_t>(b) * K + d] = best_id;
            cur_tok = best_id;
        }
    }
    return out;
}

// Helper for Test 3 (E2E speculative verify bit-exactness on compact real L0..L2 model)
struct GpuArena {
    std::vector<void*> allocs;
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
        if (!v.empty()) CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        allocs.push_back(p);
        return p;
    }
    ~GpuArena() { for (void* p : allocs) cudaFree(p); }
};

void build_compact_target_model(GpuArena& arena, ds41::runtime::Ds41ModelWeights& weights, int V) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kNumHeads;
    const int I_rank = 576;
    const int E = ds41::kNumRoutedExperts;
    Rng rng(99887766ULL);

    auto make_bf16 = [&](size_t n, float lo, float hi) -> __nv_bfloat16* {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(rng.uniform(lo, hi));
        return arena.upload(v);
    };
    auto make_f32_const = [&](size_t n, float val) -> float* {
        std::vector<float> v(n, val);
        return arena.upload(v);
    };
    auto make_fp8 = [&](int rows, int cols) -> ds41::runtime::Fp8WeightView {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> s(static_cast<size_t>(rows / 32) * (cols / 32), 118u);
        for (size_t i = 0; i < w.size(); ++i) {
            uint8_t mag = static_cast<uint8_t>(rng.next_u64() & 0x3Fu);
            uint8_t sgn = static_cast<uint8_t>((rng.next_u64() & 1u) << 7);
            w[i] = sgn | mag;
        }
        return {arena.upload(w), arena.upload(s), rows, cols};
    };

    ds41::runtime::DenseTensorView embed_w{make_bf16(static_cast<size_t>(V) * H, -0.1f, 0.1f), ds41::pack::DTYPE_BF16, V, H};
    ds41::runtime::DenseTensorView final_nw{make_bf16(H, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, H, 1};
    // Realistic non-degenerate head.weight rows (prevents sub-0.01 random uniform ties across GEMV vs MMA)
    std::vector<__nv_bfloat16> head_v(static_cast<size_t>(V) * H);
    for (int v = 0; v < V; ++v) {
        const float row_amp = 0.08f + 0.06f * static_cast<float>(v % 7) / 6.0f;
        for (int c = 0; c < H; ++c) {
            head_v[static_cast<size_t>(v) * H + c] = __float2bfloat16(rng.uniform(-row_amp, row_amp));
        }
    }
    ds41::runtime::DenseTensorView head_w{arena.upload(head_v), ds41::pack::DTYPE_BF16, V, H};
    weights.set_manual_global(0, 1, embed_w, final_nw, head_w, 0);

    // Shared compact expert pool (2 distinct patterns replicated across 384 slots to keep Test 3 instant)
    auto w1_raw = pack_mxfp4_synthetic(rng, I_rank, H, 0.02f);
    auto w3_raw = pack_mxfp4_synthetic(rng, I_rank, H, 0.02f);
    auto w2_raw = pack_mxfp4_synthetic(rng, H, I_rank, 0.02f);
    const size_t w1_nib_b = static_cast<size_t>(I_rank) * (H / 2);
    const size_t w2_nib_b = static_cast<size_t>(H) * (I_rank / 2);
    uint8_t* d_w1 = arena.upload(w1_raw);
    uint8_t* d_w3 = arena.upload(w3_raw);
    uint8_t* d_w2 = arena.upload(w2_raw);
    std::vector<const uint8_t*> w1p(E, d_w1), s1p(E, d_w1 + w1_nib_b);
    std::vector<const uint8_t*> w3p(E, d_w3), s3p(E, d_w3 + w1_nib_b);
    std::vector<const uint8_t*> w2p(E, d_w2), s2p(E, d_w2 + w2_nib_b);

    ds41::runtime::Mxfp4ExpertTable et{};
    et.num_experts = E;
    et.inter_per_rank = I_rank;
    et.d_w1_ptrs = arena.upload(w1p); et.d_s1_ptrs = arena.upload(s1p);
    et.d_w3_ptrs = arena.upload(w3p); et.d_s3_ptrs = arena.upload(s3p);
    et.d_w2_ptrs = arena.upload(w2p); et.d_s2_ptrs = arena.upload(s2p);

    for (int L = 0; L < 3; ++L) {
        ds41::runtime::LayerWeights lw{};
        lw.layer_id = L;
        lw.hc_attn_fn    = {make_bf16(24 * 4 * H, -0.01f, 0.01f), ds41::pack::DTYPE_BF16, 24, 4 * H};
        lw.hc_attn_scale = {make_f32_const(3, 0.01f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_attn_base  = {make_f32_const(24, 0.0f), ds41::pack::DTYPE_F32, 24, 1};
        lw.hc_ffn_fn     = {make_bf16(24 * 4 * H, -0.01f, 0.01f), ds41::pack::DTYPE_BF16, 24, 4 * H};
        lw.hc_ffn_scale  = {make_f32_const(3, 0.01f), ds41::pack::DTYPE_F32, 3, 1};
        lw.hc_ffn_base   = {make_f32_const(24, 0.0f), ds41::pack::DTYPE_F32, 24, 1};
        lw.attn_norm     = {make_bf16(H, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, H, 1};
        lw.ffn_norm      = {make_bf16(H, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, H, 1};
        lw.wq_a = make_fp8(ds41::kQLoraRank, H);
        lw.q_norm = {make_bf16(ds41::kQLoraRank, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 1};
        lw.wq_b = make_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank);
        lw.wkv  = make_fp8(ds41::kHeadDim, H);
        lw.kv_norm = {make_bf16(ds41::kHeadDim, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
        lw.attn_sink = {make_f32_const(ds41::kNumHeads, 0.0f), ds41::pack::DTYPE_F32, ds41::kNumHeads, 1};
        lw.wo_a = make_fp8(ds41::kOGroups * ds41::kOLoraRank, H_local * ds41::kHeadDim);
        lw.wo_b = make_fp8(H, ds41::kOGroups * ds41::kOLoraRank);
        if (L == 2) {
            lw.comp_wkv   = {make_bf16(ds41::kHeadDim * H, -0.02f, 0.02f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.comp_norm  = {make_bf16(ds41::kHeadDim, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, 1};
            lw.comp_wgate = {make_bf16(ds41::kHeadDim * H, -0.02f, 0.02f), ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
            lw.idx_wk     = {make_bf16(ds41::kIndexHeadDim * H, -0.02f, 0.02f), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, H};
            lw.idx_k_norm = {make_bf16(ds41::kIndexHeadDim, 0.9f, 1.1f), ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 1};
            lw.idx_wq_b   = make_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank);
            lw.idx_weights_proj = {make_bf16(ds41::kIndexHeads * H, -0.02f, 0.02f), ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
        }
        lw.ffn_gate_weight = {make_bf16(E * H, -0.02f, 0.02f), ds41::pack::DTYPE_BF16, E, H};
        lw.ffn_gate_bias   = {make_f32_const(E, 0.0f), ds41::pack::DTYPE_F32, E, 1};
        lw.shared_w1 = make_fp8(I_rank, H);
        lw.shared_w3 = make_fp8(I_rank, H);
        lw.shared_w2 = make_fp8(H, I_rank);
        lw.experts = et;
        weights.set_manual_layer(L, lw);
    }
}

__global__ void eagle3_bench_flush_l2_kernel(uint32_t* buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] ^= 0x9e3779b9u;
}

} // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ds41-fast L2-Resident EAGLE-3 Runtime Verification on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    // Optional --bench-file <path.ds41_eagle3> mode for real trained model warm/cold-L2 sweep
    if (argc >= 3 && std::strcmp(argv[1], "--bench-file") == 0) {
        const std::string fpath = argv[2];
        GpuArena arena;
        ds41::runtime::Ds41ModelWeights weights;
        build_compact_target_model(arena, weights, 512);
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 16;
        cfg.kv_pool_tokens = 1024;
        cfg.max_batch_tokens = 64;
        cfg.start_layer = 0;
        cfg.end_layer = 3;
        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        if (!rt.init(&weights, cfg, {}, {}, &err)) {
            std::fprintf(stderr, "Runtime init failed: %s\n", err.c_str());
            return 1;
        }
        if (!rt.load_eagle3(fpath, &err)) {
            std::fprintf(stderr, "load_eagle3(%s) failed: %s\n", fpath.c_str(), err.c_str());
            return 1;
        }
        const auto& ew = rt.eagle3_weights();
        std::printf("Loaded %s: V=%d R=%d H=%d tap_bn=%d passes=%d inemb_sidecar=%d\n",
                    fpath.c_str(), ew.vocab_size, ew.vocab_rank, ew.hidden_size,
                    ew.tap_bottleneck, ew.num_passes, int(ew.has_folded_in_emb));

        const size_t flush_n = (64ULL * 1024ULL * 1024ULL) / sizeof(uint32_t);
        uint32_t* d_flush = nullptr;
        CHECK_CUDA(cudaMalloc(&d_flush, flush_n * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_flush, 1, flush_n * sizeof(uint32_t)));

        for (int cold : {0, 1}) {
            std::printf("\n=== %s L2 (64MB flush=%d) ===\n", cold ? "COLD" : "WARM", cold);
            std::printf("  B |   K=1    K=2    K=3    K=4    K=5    K=6  (ms median, 20 iters)\n");
            for (int B : {1, 2, 4, 8, 16}) {
                std::printf(" %2d |", B);
                std::vector<int32_t> slots(B), toks(B), apos(B);
                std::vector<ds41::SampleParams> sps(B);
                for (int b = 0; b < B; ++b) {
                    slots[b] = b;
                    toks[b] = (1000 + b * 73) % ew.vocab_size;
                    apos[b] = 64 + b;
                    sps[b] = {12345ULL + static_cast<uint64_t>(b), 1.0f, 1.0f, 0};
                }
                for (int K : {1, 2, 3, 4, 5, 6}) {
                    std::vector<int32_t> out(B * K);
                    for (int it = 0; it < 3; ++it) {
                        if (!rt.draft_eagle3_block(slots.data(), toks.data(), apos.data(), B, K, sps.data(), 1.0, out.data(), &err)) {
                            std::fprintf(stderr, "draft failed: %s\n", err.c_str());
                            return 1;
                        }
                    }
                    std::vector<double> times;
                    times.reserve(20);
                    for (int it = 0; it < 20; ++it) {
                        if (cold) {
                            eagle3_bench_flush_l2_kernel<<<256, 256>>>(d_flush, flush_n);
                            CHECK_CUDA(cudaDeviceSynchronize());
                        }
                        auto t0 = std::chrono::steady_clock::now();
                        if (!rt.draft_eagle3_block(slots.data(), toks.data(), apos.data(), B, K, sps.data(), 1.0, out.data(), &err)) {
                            std::fprintf(stderr, "draft failed: %s\n", err.c_str());
                            return 1;
                        }
                        CHECK_CUDA(cudaDeviceSynchronize());
                        auto t1 = std::chrono::steady_clock::now();
                        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                    std::sort(times.begin(), times.end());
                    std::printf(" %6.2f", times[times.size() / 2]);
                }
                std::printf("\n");
            }
        }
        cudaFree(d_flush);
        return 0;
    }

    // ------------------------------------------------------------------------
    // [Test 1] Exact `.ds41_eagle3` Binary Format + CPU FP32 Reference Parity
    // ------------------------------------------------------------------------
    std::printf("[Test 1] Exact .ds41_eagle3 binary load + CPU FP32 reference parity (num_passes=1 & 2, LoRA, B=1,4,8,16, T=0.0 & T=0.8)...\n");
    {
        GpuArena arena;
        ds41::runtime::Ds41ModelWeights weights;
        build_compact_target_model(arena, weights, 512);
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 16;
        cfg.kv_pool_tokens = 1024;
        cfg.max_batch_tokens = 64;
        cfg.start_layer = 0;
        cfg.end_layer = 3;
        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        if (!rt.init(&weights, cfg, {}, {}, &err)) {
            std::fprintf(stderr, "Runtime init failed: %s\n", err.c_str());
            return 1;
        }

        const int tap_in = 3 * ds41::kHiddenSize; // 15360
        Rng tap_rng(777ULL);
        std::vector<std::vector<float>> slot_taps_f32(16, std::vector<float>(tap_in));
        std::vector<__nv_bfloat16> h_slot_taps(static_cast<size_t>(16) * tap_in);
        for (int s = 0; s < 16; ++s) {
            for (int i = 0; i < tap_in; ++i) {
                __nv_bfloat16 bv = __float2bfloat16(tap_rng.uniform(-0.25f, 0.25f));
                h_slot_taps[static_cast<size_t>(s) * tap_in + i] = bv;
                slot_taps_f32[s][i] = __bfloat162float(bv);
            }
        }
        CHECK_CUDA(cudaMemcpy(rt.d_slot_taps_mut(), h_slot_taps.data(),
                              h_slot_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (int np : {1, 2}) {
            for (bool lora : {false, true}) {
                const std::string fpath = "/tmp/test_eag3_p" + std::to_string(np) + (lora ? "_lora" : "") + ".ds41_eagle3";
                CpuEagle3Ref ref{};
                write_synthetic_eagle3_file(fpath, 512, 96, 256, 4, 2, 64, 512, 64, tap_in, np, lora,
                                            1000ULL + np * 17 + (lora ? 3 : 0), &ref);
                if (!rt.load_eagle3(fpath, &err)) {
                    std::fprintf(stderr, "FAIL load_eagle3(%s): %s\n", fpath.c_str(), err.c_str());
                    return 1;
                }
                for (int B : {1, 4, 8, 16}) {
                    for (float temp : {0.0f, 0.8f}) {
                        std::vector<int32_t> slots(B), in_toks(B), apos(B);
                        std::vector<ds41::SampleParams> sps(B);
                        for (int b = 0; b < B; ++b) {
                            slots[b] = b;
                            in_toks[b] = (42 + b * 29) % 512;
                            apos[b] = 10 + b * 7;
                            sps[b] = {12345ULL + static_cast<uint64_t>(b) * 1009ULL, temp, 1.0f, 0};
                        }
                        const int K = 6;
                        std::vector<int32_t> gpu_out(B * K, -1);
                        if (!rt.draft_eagle3_block(slots.data(), in_toks.data(), apos.data(), B, K, sps.data(), 1.0, gpu_out.data(), &err)) {
                            std::fprintf(stderr, "FAIL draft_eagle3_block: %s\n", err.c_str());
                            return 1;
                        }
                        auto cpu_out = cpu_eagle3_draft(ref, slot_taps_f32, slots, in_toks, apos, K, sps, 1.0);
                        for (int i = 0; i < B * K; ++i) {
                            if (gpu_out[i] != cpu_out[i]) {
                                std::fprintf(stderr, "FAIL Test 1 parity np=%d lora=%d B=%d T=%.1f idx=%d: gpu=%d != cpu=%d\n",
                                             np, int(lora), B, temp, i, gpu_out[i], cpu_out[i]);
                                return 1;
                            }
                        }
                    }
                }
                std::remove(fpath.c_str());
            }
        }
        std::printf("  PASS: 100%% BIT-EXACT GPU == CPU FP32 ref across num_passes={1,2} x LoRA={off,on} x B={1,4,8,16} x T={0.0,0.8} (K=6)!\n");
    }

    // ------------------------------------------------------------------------
    // [Test 2] Full Production 19.43 MB L2-Resident Latency Benchmark on GB10
    // ------------------------------------------------------------------------
    std::printf("[Test 2] Full Production 19.43 MB (V=129280, R=96, H=1280, 20Q/4KV, I=3328) L2-resident speed...\n");
    {
        GpuArena arena;
        ds41::runtime::Ds41ModelWeights weights;
        build_compact_target_model(arena, weights, 512);
        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 16;
        cfg.kv_pool_tokens = 1024;
        cfg.max_batch_tokens = 64;
        cfg.start_layer = 0;
        cfg.end_layer = 3;
        ds41::runtime::Ds41Tp4Runtime rt;
        std::string err;
        if (!rt.init(&weights, cfg, {}, {}, &err)) {
            std::fprintf(stderr, "Runtime init failed: %s\n", err.c_str());
            return 1;
        }

        for (int np : {1, 2}) {
            const std::string fpath = "/tmp/test_eag3_prod_p" + std::to_string(np) + ".ds41_eagle3";
            size_t pbytes = write_synthetic_eagle3_file(
                fpath, 129280, 96, 1280, 20, 4, 64, 3328, 128, 15360, np, false, 5555ULL + np, nullptr);
            if (!rt.load_eagle3(fpath, &err)) {
                std::fprintf(stderr, "FAIL load_eagle3 prod: %s\n", err.c_str());
                return 1;
            }
            for (int B : {1, 4, 8, 16}) {
                const int K = 6;
                std::vector<int32_t> slots(B), in_toks(B), apos(B), out(B * K);
                std::vector<ds41::SampleParams> sps(B);
                for (int b = 0; b < B; ++b) {
                    slots[b] = b; in_toks[b] = 100 + b; apos[b] = 2048 + b;
                    sps[b] = {42ULL + b, 0.8f, 1.0f, 0};
                }
                // Warmup
                for (int w = 0; w < 3; ++w) {
                    if (!rt.draft_eagle3_block(slots.data(), in_toks.data(), apos.data(), B, K, sps.data(), 1.0, out.data(), &err)) {
                        std::fprintf(stderr, "FAIL warmup prod: %s\n", err.c_str());
                        return 1;
                    }
                }
                const int reps = 20;
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    if (!rt.draft_eagle3_block(slots.data(), in_toks.data(), apos.data(), B, K, sps.data(), 1.0, out.data(), &err)) {
                        std::fprintf(stderr, "FAIL bench prod: %s\n", err.c_str());
                        return 1;
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
                std::printf("  EAGLE-3 prod (%.2f MB, passes=%d, B=%2d, K=%d): %.3f ms/block (%.3f ms/draft-tok)\n",
                            pbytes / 1e6, np, B, K, ms, ms / K);
                if (B == 1 && np == 1 && ms >= 1.4) {
                    std::fprintf(stderr, "FAIL Test 2: B=1 K=6 passes=1 latency %.3f ms >= 1.4 ms target!\n", ms);
                    std::remove(fpath.c_str());
                    return 1;
                }
                if (B == 16 && np == 1 && ms >= 4.5) {
                    std::fprintf(stderr, "FAIL Test 2: B=16 K=6 passes=1 latency %.3f ms >= 4.5 ms target!\n", ms);
                    std::remove(fpath.c_str());
                    return 1;
                }
            }
            std::remove(fpath.c_str());
        }
        std::printf("  PASS: Production 19.43 MB L2-resident EAGLE-3 meets B=1 <= 1.4 ms & B=16 <= 4.5 ms targets!\n");
    }

    // ------------------------------------------------------------------------
    // [Test 3] Full E2E Speculative Verify: EAGLE-3 K=5 == Target-Only K=0 (BIT-EXACT!)
    // ------------------------------------------------------------------------
    std::printf("[Test 3] Full E2E Speculative Verify (EAGLE-3 K=5 == Target-Only K=0) at T=0.0 & T=0.8 (B=2, L0..L2)...\n");
    {
        const int V = 512;
        GpuArena arena;
        ds41::runtime::Ds41ModelWeights weights;
        build_compact_target_model(arena, weights, V);
        std::string cerr;
        if (!weights.build_cert_int8_head_from_bf16(&cerr)) {
            std::fprintf(stderr, "FAIL build_cert_int8_head: %s\n", cerr.c_str());
            return 1;
        }

        const std::string fpath = "/tmp/test_eag3_e2e.ds41_eagle3";
        write_synthetic_eagle3_file(fpath, V, 96, 256, 4, 2, 64, 512, 64, 3 * ds41::kHiddenSize, 1, false, 9999ULL, nullptr);

        ds41::runtime::ForwardConfig cfg{};
        cfg.max_slots = 4;
        cfg.kv_pool_tokens = 1024;
        cfg.max_batch_tokens = 64;
        cfg.start_layer = 0;
        cfg.end_layer = 3;

        ds41::runtime::Ds41Tp4Runtime rt_base, rt_spec;
        if (!rt_base.init(&weights, cfg, {}, {}, &cerr) ||
            !rt_spec.init(&weights, cfg, {}, {}, &cerr) ||
            !rt_spec.load_eagle3(fpath, &cerr)) {
            std::fprintf(stderr, "FAIL Test 3 init: %s\n", cerr.c_str());
            std::remove(fpath.c_str());
            return 1;
        }

        for (float temp : {0.0f, 0.8f}) {
            rt_base.kv_pool().reset_slot(0); rt_base.kv_pool().reset_slot(1);
            rt_spec.kv_pool().reset_slot(0); rt_spec.kv_pool().reset_slot(1);

            const int B = 2;
            const int prompt_len = 5;
            const int gen_steps = 16;
            const int K = 5;
            std::vector<ds41::SampleParams> sps = {{314159ULL, temp, 1.0f, 0}, {271828ULL, temp, 1.0f, 0}};

            std::vector<std::vector<int32_t>> seq_base(B), seq_spec(B);
            std::vector<int32_t> last_base(B), last_spec(B);
            std::vector<int32_t> pos_base(B, prompt_len), pos_spec(B, prompt_len);

            // Identical prefill on both runtimes
            for (int b = 0; b < B; ++b) {
                std::vector<int32_t> s(prompt_len, b), t(prompt_len), p(prompt_len);
                std::vector<ds41::SampleParams> psp(prompt_len, sps[b]);
                for (int i = 0; i < prompt_len; ++i) { t[i] = (b * 53 + i * 19 + 7) % V; p[i] = i; }
                ds41::runtime::ForwardOutput fb{}, fs{};
                fb.lm_head_last_row_only = true;
                fs.lm_head_last_row_only = true;
                if (!rt_base.forward_tokens(s.data(), t.data(), p.data(), prompt_len, psp.data(), &fb, nullptr, nullptr, &cerr) ||
                    !rt_spec.forward_tokens(s.data(), t.data(), p.data(), prompt_len, psp.data(), &fs, nullptr, nullptr, &cerr)) {
                    std::fprintf(stderr, "FAIL Test 3 prefill: %s\n", cerr.c_str());
                    return 1;
                }
                last_base[b] = fb.sampled[prompt_len - 1].token_id;
                last_spec[b] = fs.sampled[prompt_len - 1].token_id;
                seq_base[b].push_back(last_base[b]);
                seq_spec[b].push_back(last_spec[b]);
            }

            // Target-only K=0 baseline
            for (int step = 1; step < gen_steps; ++step) {
                std::vector<int32_t> s = {0, 1};
                ds41::runtime::ForwardOutput fb{};
                if (!rt_base.forward_tokens(s.data(), last_base.data(), pos_base.data(), B, sps.data(), &fb, nullptr, nullptr, &cerr)) {
                    std::fprintf(stderr, "FAIL Test 3 base decode: %s\n", cerr.c_str());
                    return 1;
                }
                for (int b = 0; b < B; ++b) {
                    last_base[b] = fb.sampled[b].token_id;
                    pos_base[b]++;
                    seq_base[b].push_back(last_base[b]);
                }
            }

            // Speculative EAGLE-3 K=5 loop until both slots have >= gen_steps tokens
            while (static_cast<int>(seq_spec[0].size()) < gen_steps ||
                   static_cast<int>(seq_spec[1].size()) < gen_steps) {
                std::vector<int32_t> sp_slots, sp_in, sp_apos;
                std::vector<ds41::SampleParams> sp_sps;
                for (int b = 0; b < B; ++b) {
                    if (static_cast<int>(seq_spec[b].size()) < gen_steps) {
                        sp_slots.push_back(b);
                        sp_in.push_back(last_spec[b]);
                        sp_apos.push_back(pos_spec[b] - 1);
                        sp_sps.push_back(sps[b]);
                    }
                }
                const int B_sp = static_cast<int>(sp_slots.size());
                std::vector<int32_t> drafts(static_cast<size_t>(B_sp) * K, 0);
                if (!rt_spec.draft_eagle3_block(sp_slots.data(), sp_in.data(), sp_apos.data(),
                                                B_sp, K, sp_sps.data(), 1.0, drafts.data(), &cerr)) {
                    std::fprintf(stderr, "FAIL Test 3 draft_eagle3_block: %s\n", cerr.c_str());
                    return 1;
                }
                for (int bi = 0; bi < B_sp; ++bi) {
                    rt_spec.kv_pool().snapshot_slot_for_spec(sp_slots[bi], K, nullptr);
                }
                std::vector<int32_t> vs, vt, vp;
                std::vector<ds41::SampleParams> vsp;
                std::vector<int> row_off(B_sp);
                for (int bi = 0; bi < B_sp; ++bi) {
                    const int b = sp_slots[bi];
                    row_off[bi] = static_cast<int>(vs.size());
                    vs.push_back(b); vt.push_back(last_spec[b]); vp.push_back(pos_spec[b]); vsp.push_back(sps[b]);
                    for (int j = 0; j < K; ++j) {
                        vs.push_back(b);
                        vt.push_back(drafts[static_cast<size_t>(bi) * K + j]);
                        vp.push_back(pos_spec[b] + 1 + j);
                        vsp.push_back(sps[b]);
                    }
                }
                ds41::runtime::ForwardOutput fs{};
                if (!rt_spec.forward_tokens(vs.data(), vt.data(), vp.data(), static_cast<int>(vs.size()),
                                            vsp.data(), &fs, nullptr, nullptr, &cerr)) {
                    std::fprintf(stderr, "FAIL Test 3 verify: %s\n", cerr.c_str());
                    return 1;
                }
                for (int bi = 0; bi < B_sp; ++bi) {
                    const int b = sp_slots[bi];
                    const int off = row_off[bi];
                    int accepted = 0;
                    int32_t emit_tok = fs.sampled[off].token_id;
                    for (int j = 0; j < K; ++j) {
                        int32_t target_j = fs.sampled[off + j].token_id;
                        if (target_j == drafts[static_cast<size_t>(bi) * K + j] &&
                            static_cast<int>(seq_spec[b].size()) < gen_steps) {
                            seq_spec[b].push_back(target_j);
                            accepted++;
                            emit_tok = fs.sampled[off + j + 1].token_id;
                        } else {
                            emit_tok = target_j;
                            break;
                        }
                    }
                    if (static_cast<int>(seq_spec[b].size()) < gen_steps) {
                        seq_spec[b].push_back(emit_tok);
                    }
                    const int new_len = pos_spec[b] + accepted + 1;
                    rt_spec.kv_pool().truncate_slot(b, new_len, nullptr);
                    rt_spec.commit_slot_tap_from_batch(b, off + accepted, &cerr);
                    last_spec[b] = seq_spec[b].back();
                    pos_spec[b] = new_len;
                }
            }

            for (int b = 0; b < B; ++b) {
                for (int i = 0; i < gen_steps; ++i) {
                    if (seq_spec[b][i] != seq_base[b][i]) {
                        std::fprintf(stderr, "FAIL Test 3 E2E bit-exact T=%.1f slot=%d step=%d: spec=%d != base=%d (seq_spec:",
                                     temp, b, i, seq_spec[b][i], seq_base[b][i]);
                        for (int k = 0; k < gen_steps; ++k) std::fprintf(stderr, " %d", seq_spec[b][k]);
                        std::fprintf(stderr, " | seq_base:");
                        for (int k = 0; k < gen_steps; ++k) std::fprintf(stderr, " %d", seq_base[b][k]);
                        std::fprintf(stderr, ")\n");
                        std::remove(fpath.c_str());
                        return 1;
                    }
                }
            }
        }
        std::remove(fpath.c_str());
        std::printf("  PASS: Full E2E Speculative Verify (EAGLE-3 K=5 == Target-Only K=0) 100%% BIT-EXACT at T=0.0 & T=0.8 (B=2)!\n");
    }

    // ------------------------------------------------------------------------
    // [Test 4] Full `libds41_fast.so` C ABI E2E with `DS41_EAGLE3_PATH` + `DS41_CERT_INT8_BUILD=1`
    // ------------------------------------------------------------------------
    struct stat st_pack{};
    struct stat st_so{};
    const char* pack_3l = "/tmp/ds41_dspark_spec_test/rank0_3l_dspark.ds41";
    const char* so_path = "./build/libds41_fast.so";
    if (::stat(pack_3l, &st_pack) == 0 && ::stat(so_path, &st_so) == 0) {
        std::printf("[Test 4] Full libds41_fast.so C ABI E2E (DS41_EAGLE3_PATH + DS41_CERT_INT8_BUILD=1, K=5 == K=0 at T=0.0 & T=0.8)...\n");
        void* h = ::dlopen(so_path, RTLD_NOW);
        if (!h) {
            std::fprintf(stderr, "FAIL dlopen(%s): %s\n", so_path, ::dlerror());
            return 1;
        }
        auto fn_create  = reinterpret_cast<decltype(&ds41_engine_create)>(::dlsym(h, "ds41_engine_create"));
        auto fn_destroy = reinterpret_cast<decltype(&ds41_engine_destroy)>(::dlsym(h, "ds41_engine_destroy"));
        auto fn_submit  = reinterpret_cast<decltype(&ds41_engine_submit)>(::dlsym(h, "ds41_engine_submit"));
        auto fn_step    = reinterpret_cast<decltype(&ds41_engine_step)>(::dlsym(h, "ds41_engine_step"));
        if (!fn_create || !fn_destroy || !fn_submit || !fn_step) {
            std::fprintf(stderr, "FAIL dlsym on %s\n", so_path);
            return 1;
        }

        // Write EAGLE-3 binary matching the 3-layer test pack's vocab size (512)
        const std::string e3_so_path = "/tmp/test_eag3_cabi.ds41_eagle3";
        write_synthetic_eagle3_file(e3_so_path, 512, 96, 256, 4, 2, 64, 512, 64, 3 * ds41::kHiddenSize, 1, false, 4242ULL, nullptr);

        auto run_cabi = [&](const char* spec_k_str, const char* e3_path, float temp) -> std::vector<int32_t> {
            ::setenv("DS41_SPEC_K", spec_k_str, 1);
            ::setenv("DS41_CERT_INT8_BUILD", "1", 1);
            if (e3_path) ::setenv("DS41_EAGLE3_PATH", e3_path, 1);
            else         ::unsetenv("DS41_EAGLE3_PATH");

            ds41_init_cfg_t cfg{};
            cfg.abi_version = DS41_ABI_VERSION;
            cfg.rank = 0;
            cfg.world_size = 1;
            cfg.max_slots = 4;
            cfg.max_model_len = 512;
            cfg.kv_pool_tokens = 2048;
            cfg.pack_path = pack_3l;

            ds41_engine_t* eng = nullptr;
            if (fn_create(&cfg, &eng) != DS41_OK || !eng) {
                std::fprintf(stderr, "FAIL ds41_engine_create (K=%s, e3=%s)\n", spec_k_str, e3_path ? e3_path : "none");
                std::exit(1);
            }
            std::vector<int32_t> prompt(24);
            for (int i = 0; i < 24; ++i) prompt[i] = (i * 17 + 5) % 512;
            ds41_req_params_t rp{};
            rp.request_id = 1ULL;
            rp.max_tokens = 14;
            rp.temperature = temp;
            rp.top_p = 1.0f;
            rp.top_k = 0;
            rp.seed = 20261215ULL;
            if (fn_submit(eng, &rp, prompt.data(), prompt.size()) != DS41_OK) {
                std::fprintf(stderr, "FAIL ds41_engine_submit\n");
                std::exit(1);
            }
            std::vector<int32_t> out;
            ds41_step_token_t buf[32];
            for (int iter = 0; iter < 64 && static_cast<int>(out.size()) < 14; ++iter) {
                size_t cnt = 0;
                if (fn_step(eng, buf, 32, &cnt) != DS41_OK) {
                    std::fprintf(stderr, "FAIL ds41_step\n");
                    std::exit(1);
                }
                for (size_t i = 0; i < cnt; ++i) {
                    out.push_back(buf[i].token_id);
                    if (buf[i].is_finished) break;
                }
            }
            fn_destroy(eng);
            return out;
        };

        for (float temp : {0.0f, 0.8f}) {
            auto seq_k0 = run_cabi("0", nullptr, temp);
            auto seq_e3 = run_cabi("5", e3_so_path.c_str(), temp);
            if (seq_k0.size() != 14u || seq_e3 != seq_k0) {
                std::fprintf(stderr, "FAIL Test 4 C ABI E2E T=%.1f: K0 len=%zu vs EAGLE3 K5 len=%zu mismatch!\n",
                             temp, seq_k0.size(), seq_e3.size());
                std::remove(e3_so_path.c_str());
                return 1;
            }
        }
        ::unsetenv("DS41_EAGLE3_PATH");
        ::unsetenv("DS41_SPEC_K");
        ::unsetenv("DS41_CERT_INT8_BUILD");
        ::dlclose(h);
        std::remove(e3_so_path.c_str());
        std::printf("  PASS: Full libds41_fast.so C ABI E2E (DS41_EAGLE3_PATH K=5 == K=0) 100%% BIT-EXACT at T=0.0 & T=0.8!\n");
    }

    std::printf("=== ALL EAGLE-3 RUNTIME TESTS PASSED (0 CUDA ERRORS) ===\n");
    return 0;
}

#include "ds41_cpu_ref.hpp"
#include "ds41_config.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ds41::ref {

static constexpr float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

float decode_fp4_e2m1(uint8_t nibble) {
    return kFp4Lut[nibble & 0x0Fu];
}

float decode_ue8m0(uint8_t exp_byte) {
    if (exp_byte == 255u) return 0.0f; // NaN sentinel -> 0
    return std::ldexp(1.0f, static_cast<int>(exp_byte) - 127);
}

ScaleHybridEncoded encode_ue8m0_scales_hybrid(const uint8_t* raw_scales, int rows, int cols) {
    ScaleHybridEncoded res;
    const int bit1_bytes = (cols + 7) / 8;
    const int bit2_bytes = (cols + 3) / 4;
    res.bytes.reserve(static_cast<size_t>(rows) * (2 + bit1_bytes));

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = raw_scales + static_cast<size_t>(r) * cols;
        uint8_t mn = 255, mx = 0;
        for (int c = 0; c < cols; ++c) {
            if (row[c] < mn) mn = row[c];
            if (row[c] > mx) mx = row[c];
        }
        int span = static_cast<int>(mx) - static_cast<int>(mn);
        if (span <= 1) {
            // Exact 1-bit coded row: [1][base][bit1_bytes...]
            res.bytes.push_back(1u);
            res.bytes.push_back(mn);
            size_t base_off = res.bytes.size();
            res.bytes.resize(base_off + bit1_bytes, 0u);
            for (int c = 0; c < cols; ++c) {
                if (row[c] != mn) {
                    res.bytes[base_off + (c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
                }
            }
            res.coded_1bit_rows++;
        } else if (span <= 3) {
            // Exact 2-bit coded row: [2][base][bit2_bytes...]
            res.bytes.push_back(2u);
            res.bytes.push_back(mn);
            size_t base_off = res.bytes.size();
            res.bytes.resize(base_off + bit2_bytes, 0u);
            for (int c = 0; c < cols; ++c) {
                uint8_t delta = static_cast<uint8_t>(row[c] - mn);
                res.bytes[base_off + (c >> 2)] |= static_cast<uint8_t>(delta << ((c & 3) * 2));
            }
            res.coded_2bit_rows++;
        } else {
            // Exact raw fallback: [0][cols raw bytes...]
            res.bytes.push_back(0u);
            res.bytes.insert(res.bytes.end(), row, row + cols);
            res.raw_rows++;
        }
    }
    return res;
}

std::vector<uint8_t> decode_ue8m0_scales_hybrid(const uint8_t* encoded, size_t nbytes, int rows, int cols) {
    std::vector<uint8_t> out(static_cast<size_t>(rows) * cols, 0u);
    const int bit1_bytes = (cols + 7) / 8;
    const int bit2_bytes = (cols + 3) / 4;
    size_t off = 0;
    for (int r = 0; r < rows; ++r) {
        if (off >= nbytes) throw std::runtime_error("Truncated hybrid scale stream");
        uint8_t mode = encoded[off++];
        uint8_t* dst = out.data() + static_cast<size_t>(r) * cols;
        if (mode == 1u) {
            if (off + 1 + bit1_bytes > nbytes) throw std::runtime_error("Truncated 1-bit scale row");
            uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit1_bytes;
            for (int c = 0; c < cols; ++c) {
                uint8_t bit = (bits[c >> 3] >> (c & 7)) & 1u;
                dst[c] = static_cast<uint8_t>(base + bit);
            }
        } else if (mode == 2u) {
            if (off + 1 + bit2_bytes > nbytes) throw std::runtime_error("Truncated 2-bit scale row");
            uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit2_bytes;
            for (int c = 0; c < cols; ++c) {
                uint8_t delta = (bits[c >> 2] >> ((c & 3) * 2)) & 3u;
                dst[c] = static_cast<uint8_t>(base + delta);
            }
        } else if (mode == 0u) {
            if (off + cols > nbytes) throw std::runtime_error("Truncated raw scale row");
            std::memcpy(dst, encoded + off, cols);
            off += cols;
        } else {
            throw std::runtime_error("Invalid hybrid scale row mode");
        }
    }
    return out;
}

void mhc_sinkhorn20(const float in_logits[16], float out_ds[16]) {
    // Exact official DeepSeek-V4.1-Flash-1214 `inference/kernel.py:436-459` Sinkhorn-20!
    float m[4][4];
    // 1. Row-wise softmax(-1) + eps
    for (int r = 0; r < 4; ++r) {
        float rmax = std::max({in_logits[r * 4 + 0], in_logits[r * 4 + 1],
                               in_logits[r * 4 + 2], in_logits[r * 4 + 3]});
        float rs = 0.0f;
        for (int c = 0; c < 4; ++c) {
            m[r][c] = std::exp(in_logits[r * 4 + c] - rmax);
            rs += m[r][c];
        }
        for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] / rs + kHcEps;
    }
    // 2. First column normalize
    for (int c = 0; c < 4; ++c) {
        float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + kHcEps;
        for (int r = 0; r < 4; ++r) m[r][c] /= cs;
    }
    // 3. Remaining (sinkhorn_iters - 1) = 19 iterations
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        for (int r = 0; r < 4; ++r) {
            float rs = m[r][0] + m[r][1] + m[r][2] + m[r][3] + kHcEps;
            for (int c = 0; c < 4; ++c) m[r][c] /= rs;
        }
        for (int c = 0; c < 4; ++c) {
            float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + kHcEps;
            for (int r = 0; r < 4; ++r) m[r][c] /= cs;
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out_ds[r * 4 + c] = m[r][c];
}

RouteResult route_sqrtsoftplus_canonical(
    const float* hidden,
    const float* gate_weight,
    const float* gate_bias,
    int E, int H, int top_k, float scaling_factor
) {
    struct Entry {
        float biased_score;
        float raw_score;
        int32_t id;
    };
    std::vector<Entry> entries(E);
    for (int e = 0; e < E; ++e) {
        const float* gw = gate_weight + static_cast<size_t>(e) * H;
        double dot = 0.0;
        for (int h = 0; h < H; ++h) dot += static_cast<double>(hidden[h]) * gw[h];
        // Stable softplus: log(1 + exp(x))
        double sp = (dot > 20.0) ? dot : std::log1p(std::exp(dot));
        float raw = static_cast<float>(std::sqrt(sp));
        float biased = raw + (gate_bias ? gate_bias[e] : 0.0f);
        entries[e] = {biased, raw, e};
    }
    // Canonical tie-break: descending biased_score, then ASCENDING expert id!
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.biased_score != b.biased_score) return a.biased_score > b.biased_score;
        return a.id < b.id;
    });

    RouteResult res;
    res.expert_ids.resize(top_k);
    res.weights.resize(top_k);
    double denom = 0.0;
    for (int k = 0; k < top_k; ++k) denom += static_cast<double>(entries[k].raw_score);
    if (denom <= 0.0) denom = 1.0;

    // Store in ASCENDING expert ID order for 0-ULP deterministic reduction!
    std::vector<std::pair<int32_t, float>> picked;
    picked.reserve(top_k);
    for (int k = 0; k < top_k; ++k) {
        float w = static_cast<float>((static_cast<double>(entries[k].raw_score) / denom) * scaling_factor);
        picked.push_back({entries[k].id, w});
    }
    std::sort(picked.begin(), picked.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    for (int k = 0; k < top_k; ++k) {
        res.expert_ids[k] = picked[k].first;
        res.weights[k] = picked[k].second;
    }
    return res;
}

static inline uint16_t float_to_bf16_bits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

static inline float round_to_bf16_f32(float x) {
    uint32_t bits = static_cast<uint32_t>(float_to_bf16_bits(x)) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline uint8_t ue8m0_from_amax_fp8(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits;
    std::memcpy(&bits, &raw, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

static inline uint8_t encode_fp8_e4m3_rn(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    float ax;
    std::memcpy(&ax, &abs_bits, 4);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    int f_exp = static_cast<int>((abs_bits >> 23) & 0xFFu);
    uint32_t f_mant = abs_bits & 0x7FFFFFu;
    if (f_exp >= 121) {
        uint32_t e4 = static_cast<uint32_t>(f_exp - 120);
        uint32_t m3 = f_mant >> 20;
        uint32_t rem = f_mant & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            m3 += 1u;
            if (m3 == 8u) { m3 = 0u; e4 += 1u; }
        }
        if (e4 > 15u || (e4 == 15u && m3 >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (e4 << 3) | m3);
    }
    if (f_exp < 117) return sign;
    uint32_t sig = 0x800000u | f_mant;
    int shift = 141 - f_exp;
    uint32_t q = sig >> shift;
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = sig & mask;
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) q += 1u;
    if (q == 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | q);
}

static inline float decode_fp8_e4m3(uint8_t code) {
    uint8_t sign = code >> 7;
    uint8_t exp  = (code >> 3) & 0x0Fu;
    uint8_t mant = code & 0x07u;
    if (exp == 15u && mant == 7u) return 0.0f;
    float val = (exp == 0u)
        ? std::ldexp(static_cast<float>(mant), -9)
        : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

static void quantize_dequantize_mxfp8_block32(const float* src, float* dst, int K) {
    const int blocks = K / 32;
    for (int b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::fmax(amax, std::fabs(src[b * 32 + j]));
        }
        uint8_t s_u8 = ue8m0_from_amax_fp8(amax);
        float sc = decode_ue8m0(s_u8);
        uint32_t inv_exp = (s_u8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s_u8));
        uint32_t inv_bits = inv_exp << 23;
        float inv_s;
        std::memcpy(&inv_s, &inv_bits, 4);
        for (int j = 0; j < 32; ++j) {
            float qf = std::fmax(-448.0f, std::fmin(448.0f, src[b * 32 + j] * inv_s));
            uint8_t code = encode_fp8_e4m3_rn(qf);
            dst[b * 32 + j] = decode_fp8_e4m3(code) * sc;
        }
    }
}

static void matvec_mxfp4(
    const float* x, int K,
    const uint8_t* w_packed, const uint8_t* w_scale,
    int N, float* y
) {
    const int k_blocks = K / 32;
    const int k_bytes = K / 2;
    for (int n = 0; n < N; ++n) {
        const uint8_t* wp = w_packed + static_cast<size_t>(n) * k_bytes;
        const uint8_t* ws = w_scale + static_cast<size_t>(n) * k_blocks;
        float acc = 0.0f;
        for (int b = 0; b < k_blocks; ++b) {
            float sc = decode_ue8m0(ws[b]);
            float blk_acc = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = wp[b * 16 + j];
                float w0 = decode_fp4_e2m1(byte & 0x0Fu) * sc;
                float w1 = decode_fp4_e2m1((byte >> 4) & 0x0Fu) * sc;
                blk_acc += x[b * 32 + 2 * j] * w0 + x[b * 32 + 2 * j + 1] * w1;
            }
            acc += blk_acc;
        }
        y[n] = acc;
    }
}

void moe_mxfp4_forward_0ulp(
    const float* hidden,
    const float* gate_weight,
    const float* gate_bias,
    const uint8_t* packed_w1,
    const uint8_t* scale_w1,
    const uint8_t* packed_w3,
    const uint8_t* scale_w3,
    const uint8_t* packed_w2,
    const uint8_t* scale_w2,
    int M, int E, int H, int I, int top_k,
    float* out
) {
    const size_t w1_stride = static_cast<size_t>(I) * (H / 2);
    const size_t s1_stride = static_cast<size_t>(I) * (H / 32);
    const size_t w2_stride = static_cast<size_t>(H) * (I / 2);
    const size_t s2_stride = static_cast<size_t>(H) * (I / 32);

    std::vector<float> x_q_buf(H), g_buf(I), u_buf(I), act_buf(I), act_q_buf(I), down_buf(H);

    // Official DeepSeek-V4.1-Flash-1214 `Expert.forward` (`model.py:844-853`):
    //   1. `x` quantized block-32 MXFP8 -> W1/W3 -> BF16
    //   2. Clamped SwiGLU (`gate <= 10.0`, `up in [-10.0, 10.0]`)
    //   3. `router_weight * a` -> BF16 -> block-32 UE8M0 + FP8 e4m3 BEFORE W2!
    //   4. W2 consumes `(q, s)` with ZERO router-weight multiply -> BF16
    //   5. Ascending-expert-ID FP32 accumulation independent of M -> 0-ULP wide == narrow!
    for (int m = 0; m < M; ++m) {
        const float* x = hidden + static_cast<size_t>(m) * H;
        float* y = out + static_cast<size_t>(m) * H;
        std::fill(y, y + H, 0.0f);

        RouteResult rr = route_sqrtsoftplus_canonical(x, gate_weight, gate_bias, E, H, top_k, kRoutedScalingFactor);
        quantize_dequantize_mxfp8_block32(x, x_q_buf.data(), H);
        for (int k = 0; k < top_k; ++k) {
            int e = rr.expert_ids[k]; // strictly ascending!
            float rw = rr.weights[k];
            matvec_mxfp4(x_q_buf.data(), H, packed_w1 + e * w1_stride, scale_w1 + e * s1_stride, I, g_buf.data());
            matvec_mxfp4(x_q_buf.data(), H, packed_w3 + e * w1_stride, scale_w3 + e * s1_stride, I, u_buf.data());
            for (int i = 0; i < I; ++i) {
                float g = round_to_bf16_f32(g_buf[i]);
                float u = round_to_bf16_f32(u_buf[i]);
                g = std::fmin(g, kSwiGluLimit);
                u = std::fmax(-kSwiGluLimit, std::fmin(u, kSwiGluLimit));
                float a = (g / (1.0f + std::exp(-g))) * u;
                float z = rw * a; // Official 1214: weights * x BEFORE BF16 -> e4m3 -> W2!
                act_buf[i] = round_to_bf16_f32(z);
            }
            quantize_dequantize_mxfp8_block32(act_buf.data(), act_q_buf.data(), I);
            matvec_mxfp4(act_q_buf.data(), I, packed_w2 + e * w2_stride, scale_w2 + e * s2_stride, H, down_buf.data());
            for (int h = 0; h < H; ++h) {
                y[h] += round_to_bf16_f32(down_buf[h]);
            }
        }
    }
}

} // namespace ds41::ref

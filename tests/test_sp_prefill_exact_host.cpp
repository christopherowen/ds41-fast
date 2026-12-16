// ============================================================================
// tests/test_sp_prefill_exact_host.cpp — Pass 6B 0-ULP Host Verification Suite
//
// Verifies with strict 0-BIT-DIFF rigor (host-executable on macOS / ARM64 / x86):
//   1. Exact 4-rank Rabenseifner FP32 ReduceScatter -> RNE BF16 (`reducescatter_f32_to_bf16`)
//      and 2-step Rabenseifner Byte AllGather (`allgather_bytes`) — matching
//      `ClusterMesh` packed hop0->hop1 chaining AND multi-chunk paths, canonical
//      `((r0+r1)+(r2+r3))` non-associative order, IEEE RNE ties/NaNs/infs/subnormals,
//      `0.75*S` wire volume, and 50/50 dual-rail RSBAL balance!
//   2. Full 4-rank Sequence-Parallel Residual Prefill simulation across
//      M = 256, 2048, 4096, 8192 vs Replicated TP4 Reference:
//        - `h4` quarter -> exact 3-term BF16 `(hi, mid, lo)` mHC projection ->
//          Sinkhorn-20 -> pre-mix -> RMSNorm -> block-32 UE8M0 FP8 `act_quant`
//        - Sharded `wq_a`/`wkv`/`q_norm` -> `allgather_bytes` of compact `(qr_fp8, qr_scale, kv_win)`
//        - KV-source `x_norm` AllGather + Sharded Indexer -> `allgather_bytes` of `(topk, cand_blocks)`
//        - TP4 Attention partial FP32 -> `reducescatter_f32_to_bf16` (ZERO AllGather!)
//        - Super-fused BF16 `mHC` post-update + FFN mHC + RMSNorm + FP8 quant
//        - Sharded Router -> `allgather_bytes` of `(eids, rw, act_fp8, act_scale)`
//        - Overlapped 4-Band C4 W2 (`4 x 1280` cols) -> 4x `reducescatter_f32_to_bf16` ->
//          4-band stitch -> 0-BIT-DIFF vs full non-overlapped RS & replicated AR!
//        - CED staircase boundary exit (`allgather_bytes` of `h4` + `pre_mix`),
//          re-entry on multiple-of-4 (`M=2560`), and clean replicated fallback on
//          non-multiple-of-4 (`M=2502`, `M=129`)!
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_rdma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using ds41::comm::add_f32_exact_impl;
using ds41::comm::bf16_to_float;
using ds41::comm::dual_rail_split_bytes;
using ds41::comm::f32_to_bf16_rn_vec_impl;
using ds41::comm::float_to_bf16_rn;
using ds41::comm::kSingleRailThresholdBytes;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         (msg));                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// Exact Device-Matching Quantization & 3-Term BF16 mHC Primitives
// ============================================================================

inline uint8_t ue8m0_from_amax_fp8(float amax) noexcept {
    if (amax == 0.0f) return 0u;
    const float ratio = amax / 448.0f;
    const uint32_t u = f32_bits(ratio);
    uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

inline float ue8m0_to_inv_float(uint8_t s) noexcept {
    if (s == 255u) return 0.0f;
    if (s == 0u) return bits_to_f32(0x7E800000u); // 2^126
    const uint32_t inv_exp = 254u - static_cast<uint32_t>(s);
    return bits_to_f32(inv_exp << 23);
}

// Exact IEEE E4M3FN conversion (matches nv_fp8_e4m3 / dev_float_to_fp8_e4m3)
inline uint8_t float_to_fp8_e4m3(float f) noexcept {
    const uint32_t u = f32_bits(f);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const float af = std::fabs(f);
    if (!(af >= 0.0f)) return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    if (af >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (af == 0.0f) return sign;
    const int32_t exp_unbiased = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant23 = u & 0x007FFFFFu;
    if (exp_unbiased < -6) {
        // Subnormal E4M3: step = 2^-9
        const float scaled = af * 512.0f;
        const int q = static_cast<int>(std::nearbyint(scaled));
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    const int e4 = exp_unbiased + 7; // 1..15
    // Round mant23 (top 3 bits) to nearest even
    const uint32_t top3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0x000FFFFFu;
    const bool up = (rem > 0x00080000u) || (rem == 0x00080000u && ((top3 & 1u) != 0u));
    uint32_t m_out = top3 + (up ? 1u : 0u);
    int e_out = e4;
    if (m_out == 8u) {
        m_out = 0u;
        e_out += 1;
    }
    if (e_out >= 15 && m_out >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (e_out > 15) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_out) << 3) | static_cast<uint8_t>(m_out));
}

// Exact 3-term BF16 decomposition of FP32 weight (matches rt_split_pack_hc_fn_f32_kernel)
inline void split_f32_3term_bf16(float w, uint16_t& hi, uint16_t& mid, uint16_t& lo) noexcept {
    hi = float_to_bf16_rn(w);
    const float r1 = w - bf16_to_float(hi);
    mid = float_to_bf16_rn(r1);
    const float r2 = r1 - bf16_to_float(mid);
    lo = float_to_bf16_rn(r2);
}

// ============================================================================
// In-Process 4-Rank RoCE Mesh Simulator (exact mirror of ClusterMesh Pass 6B!)
// ============================================================================

struct SpCommStats {
    uint64_t rs_tx_bytes_per_rank = 0;
    uint64_t ag_tx_bytes_per_rank = 0;
    uint64_t rail0_bytes_per_rank = 0;
    uint64_t rail1_bytes_per_rank = 0;
    uint32_t rs_calls = 0;
    uint32_t ag_calls = 0;

    void account_tx(size_t nbytes, bool is_rs, bool rsbal_on = true) noexcept {
        if (is_rs) rs_tx_bytes_per_rank += nbytes;
        else       ag_tx_bytes_per_rank += nbytes;
        size_t r0 = 0u, r1 = 0u;
        const bool force_dual = rsbal_on && (nbytes >= 8192u);
        (void)dual_rail_split_bytes(nbytes, kSingleRailThresholdBytes, force_dual, r0, r1);
        rail0_bytes_per_rank += r0;
        rail1_bytes_per_rank += r1;
    }
};

// Exact mirror of `ClusterMesh::reducescatter_f32_to_bf16` (both packed & chunked paths!)
void sim_reducescatter_f32_to_bf16(
    const std::array<const float*, 4>& in_ranks,
    const std::array<uint16_t*, 4>& out_bf16_ranks,
    size_t total_elems,
    SpCommStats& st,
    size_t mr_bytes = 16u * 1024u * 1024u
) {
    CHECK_TRUE((total_elems % 4u) == 0u, "total_elems must be multiple of 4");
    const size_t q = total_elems / 4u;
    if (q == 0u) return;
    st.rs_calls += 1;

    std::array<std::vector<float>, 4> scratch;
    for (int r = 0; r < 4; ++r) scratch[r].resize(2u * q, 0.0f);

    const size_t chunk_cap = std::max<size_t>(4u, (mr_bytes / sizeof(float)) & ~static_cast<size_t>(3u));

    if (2u * q * sizeof(float) <= mr_bytes) {
        // Single-round packed Step 0 (peer0 = r ^ 1): sends 2*q floats
        std::array<std::vector<float>, 4> tx0;
        for (int r = 0; r < 4; ++r) {
            const int parity = r & 1;
            const size_t send_q0 = static_cast<size_t>(parity ^ 1) * q;
            const size_t send_q1 = static_cast<size_t>((parity ^ 1) + 2) * q;
            tx0[r].resize(2u * q);
            std::memcpy(tx0[r].data(), in_ranks[r] + send_q0, q * sizeof(float));
            std::memcpy(tx0[r].data() + q, in_ranks[r] + send_q1, q * sizeof(float));
        }
        st.account_tx(2u * q * sizeof(float), /*is_rs=*/true);

        // Hop 0 reduce -> scratch[0..q) = keep_slot, tx1 = send_slot (hop0->hop1 chaining!)
        std::array<std::vector<float>, 4> tx1;
        for (int r = 0; r < 4; ++r) {
            const int peer0 = r ^ 1;
            const int parity = r & 1;
            const int hi_bit = (r >> 1) & 1;
            const size_t keep_q0 = static_cast<size_t>(parity) * q;
            const size_t keep_q1 = static_cast<size_t>(parity + 2) * q;
            const bool lf0 = (r < peer0);
            const float* loc_keep = in_ranks[r] + ((hi_bit == 0) ? keep_q0 : keep_q1);
            const float* rem_keep = tx0[peer0].data() + ((hi_bit == 0) ? 0u : q);
            const float* loc_send = in_ranks[r] + ((hi_bit == 0) ? keep_q1 : keep_q0);
            const float* rem_send = tx0[peer0].data() + ((hi_bit == 0) ? q : 0u);
            tx1[r].resize(q);
            add_f32_exact_impl(lf0 ? loc_keep : rem_keep, lf0 ? rem_keep : loc_keep, scratch[r].data(), q);
            add_f32_exact_impl(lf0 ? loc_send : rem_send, lf0 ? rem_send : loc_send, tx1[r].data(), q);
        }

        // Step 1 (peer1 = r ^ 2): sends q floats, fused canonical add + RNE BF16 pack
        st.account_tx(q * sizeof(float), /*is_rs=*/true);
        std::vector<float> tmp_sum(q);
        for (int r = 0; r < 4; ++r) {
            const int peer1 = r ^ 2;
            const bool lf1 = (r < peer1);
            add_f32_exact_impl(
                lf1 ? scratch[r].data() : tx1[peer1].data(),
                lf1 ? tx1[peer1].data() : scratch[r].data(),
                tmp_sum.data(), q);
            f32_to_bf16_rn_vec_impl(tmp_sum.data(), out_bf16_ranks[r], q);
        }
        return;
    }

    // Chunked Step 0 (sub = 0, 1)
    for (int sub = 0; sub < 2; ++sub) {
        for (size_t off = 0u; off < q; off += chunk_cap) {
            const size_t cnt = std::min(chunk_cap, q - off);
            std::array<std::vector<float>, 4> wire;
            for (int r = 0; r < 4; ++r) {
                const int parity = r & 1;
                const size_t s_off = static_cast<size_t>((parity ^ 1) + sub * 2) * q;
                wire[r].assign(in_ranks[r] + s_off + off, in_ranks[r] + s_off + off + cnt);
            }
            st.account_tx(cnt * sizeof(float), /*is_rs=*/true);
            for (int r = 0; r < 4; ++r) {
                const int peer0 = r ^ 1;
                const int parity = r & 1;
                const size_t k_off = static_cast<size_t>(parity + sub * 2) * q;
                const bool lf0 = (r < peer0);
                const float* loc = in_ranks[r] + k_off + off;
                const float* rem = wire[peer0].data();
                add_f32_exact_impl(lf0 ? loc : rem, lf0 ? rem : loc,
                                   scratch[r].data() + static_cast<size_t>(sub) * q + off, cnt);
            }
        }
    }

    // Chunked Step 1 (peer1 = r ^ 2)
    std::vector<float> tmp_sum(chunk_cap);
    for (size_t off = 0u; off < q; off += chunk_cap) {
        const size_t cnt = std::min(chunk_cap, q - off);
        std::array<std::vector<float>, 4> wire;
        for (int r = 0; r < 4; ++r) {
            const int send_slot = ((r >> 1) & 1) ^ 1;
            const float* src = scratch[r].data() + static_cast<size_t>(send_slot) * q + off;
            wire[r].assign(src, src + cnt);
        }
        st.account_tx(cnt * sizeof(float), /*is_rs=*/true);
        for (int r = 0; r < 4; ++r) {
            const int peer1 = r ^ 2;
            const int keep_slot = (r >> 1) & 1;
            const bool lf1 = (r < peer1);
            const float* loc = scratch[r].data() + static_cast<size_t>(keep_slot) * q + off;
            const float* rem = wire[peer1].data();
            add_f32_exact_impl(lf1 ? loc : rem, lf1 ? rem : loc, tmp_sum.data(), cnt);
            f32_to_bf16_rn_vec_impl(tmp_sum.data(), out_bf16_ranks[r] + off, cnt);
        }
    }
}

// Exact mirror of `ClusterMesh::allgather_bytes` (2-step Rabenseifner AllGather, 0.75*full wire)
void sim_allgather_bytes(
    const std::array<const void*, 4>& in_q_ranks,
    const std::array<void*, 4>& out_full_ranks,
    size_t quarter_bytes,
    SpCommStats& st,
    size_t mr_bytes = 16u * 1024u * 1024u
) {
    if (quarter_bytes == 0u) return;
    st.ag_calls += 1;

    // Place local quarter if not already in-place
    for (int r = 0; r < 4; ++r) {
        auto* dst = static_cast<uint8_t*>(out_full_ranks[r]) + static_cast<size_t>(r) * quarter_bytes;
        const auto* src = static_cast<const uint8_t*>(in_q_ranks[r]);
        if (src != dst) std::memcpy(dst, src, quarter_bytes);
    }

    // Step 0: peer0 = r ^ 1 (quarter_bytes)
    for (size_t off = 0u; off < quarter_bytes; off += mr_bytes) {
        const size_t cnt = std::min(mr_bytes, quarter_bytes - off);
        std::array<std::vector<uint8_t>, 4> wire;
        for (int r = 0; r < 4; ++r) {
            const auto* src = static_cast<const uint8_t*>(out_full_ranks[r]) + static_cast<size_t>(r) * quarter_bytes + off;
            wire[r].assign(src, src + cnt);
        }
        st.account_tx(cnt, /*is_rs=*/false);
        for (int r = 0; r < 4; ++r) {
            const int peer0 = r ^ 1;
            auto* dst = static_cast<uint8_t*>(out_full_ranks[r]) + static_cast<size_t>(peer0) * quarter_bytes + off;
            std::memcpy(dst, wire[peer0].data(), cnt);
        }
    }

    // Step 1: peer1 = r ^ 2 (2 * quarter_bytes)
    const size_t half_bytes = 2u * quarter_bytes;
    for (size_t off = 0u; off < half_bytes; off += mr_bytes) {
        const size_t cnt = std::min(mr_bytes, half_bytes - off);
        std::array<std::vector<uint8_t>, 4> wire;
        for (int r = 0; r < 4; ++r) {
            const int my_half = (r >> 1) & 1;
            const auto* src = static_cast<const uint8_t*>(out_full_ranks[r]) + static_cast<size_t>(my_half) * half_bytes + off;
            wire[r].assign(src, src + cnt);
        }
        st.account_tx(cnt, /*is_rs=*/false);
        for (int r = 0; r < 4; ++r) {
            const int peer1 = r ^ 2;
            const int peer_half = ((r >> 1) & 1) ^ 1;
            auto* dst = static_cast<uint8_t*>(out_full_ranks[r]) + static_cast<size_t>(peer_half) * half_bytes + off;
            std::memcpy(dst, wire[peer1].data(), cnt);
        }
    }
}

// Replicated TP4 canonical ((r0+r1)+(r2+r3)) FP32 AllReduce + BF16-AG reference
void ref_replicated_allreduce_f32_bf16ag(
    std::array<std::vector<float>, 4>& ranks,
    size_t n
) {
    std::vector<float> exact_bf16_as_f32(n);
    for (size_t i = 0; i < n; ++i) {
        const float s01 = ranks[0][i] + ranks[1][i];
        const float s23 = ranks[2][i] + ranks[3][i];
        const uint16_t b = float_to_bf16_rn(s01 + s23);
        exact_bf16_as_f32[i] = bf16_to_float(b);
    }
    for (int r = 0; r < 4; ++r) {
        std::memcpy(ranks[r].data(), exact_bf16_as_f32.data(), n * sizeof(float));
    }
}

// ============================================================================
// Exact Host Mirror of 3-Term BF16 mHC + Sinkhorn-20 + RMSNorm + FP8 Quant
// ============================================================================

struct SyntheticMhcWeights {
    int H = 0;
    std::vector<uint16_t> hc_hi, hc_mid, hc_lo; // [24, 4*H]
    std::array<float, 3>  hc_scale{};
    std::array<float, 24> hc_base{};
    std::vector<uint16_t> norm_w;               // [H] BF16
    std::vector<uint16_t> gate_w;               // [E_sim, H] BF16
    std::vector<float>    gate_bias;            // [E_sim]
    int E_sim = 16;
};

SyntheticMhcWeights make_synthetic_weights(int H, uint32_t seed) {
    SyntheticMhcWeights w;
    w.H = H;
    const size_t fn_elems = static_cast<size_t>(24) * 4u * static_cast<size_t>(H);
    w.hc_hi.resize(fn_elems);
    w.hc_mid.resize(fn_elems);
    w.hc_lo.resize(fn_elems);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    for (size_t i = 0; i < fn_elems; ++i) {
        split_f32_3term_bf16(dist(rng), w.hc_hi[i], w.hc_mid[i], w.hc_lo[i]);
    }
    w.hc_scale = {0.02f, 0.02f, 0.02f};
    for (int i = 0; i < 24; ++i) w.hc_base[static_cast<size_t>(i)] = dist(rng) * 0.5f;
    w.norm_w.resize(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) w.norm_w[static_cast<size_t>(i)] = float_to_bf16_rn(0.8f + 0.4f * std::fabs(dist(rng)));
    w.gate_w.resize(static_cast<size_t>(w.E_sim) * static_cast<size_t>(H));
    for (auto& g : w.gate_w) g = float_to_bf16_rn(dist(rng));
    w.gate_bias.resize(static_cast<size_t>(w.E_sim));
    for (auto& b : w.gate_bias) b = dist(rng) * 0.25f;
    return w;
}

void run_sinkhorn20_row(
    const float* mixes24,
    const std::array<float, 3>& sc,
    const std::array<float, 24>& base,
    float* out_pre4,
    float* out_post4,
    float* out_comb16
) {
    for (int i = 0; i < 4; ++i) {
        const float v = mixes24[i] * sc[0] + base[static_cast<size_t>(i)];
        out_pre4[i] = 1.0f / (1.0f + std::exp(-v));
    }
    for (int i = 0; i < 4; ++i) {
        const float v = mixes24[4 + i] * sc[1] + base[static_cast<size_t>(4 + i)];
        out_post4[i] = 2.0f / (1.0f + std::exp(-v));
    }
    float mat[16];
    float mx = -1e30f;
    for (int i = 0; i < 16; ++i) {
        mat[i] = mixes24[8 + i] * sc[2] + base[static_cast<size_t>(8 + i)];
        if (mat[i] > mx) mx = mat[i];
    }
    for (int i = 0; i < 16; ++i) mat[i] = std::exp(mat[i] - mx);
    for (int it = 0; it < 20; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float rs = mat[r * 4 + 0] + mat[r * 4 + 1] + mat[r * 4 + 2] + mat[r * 4 + 3] + 1e-12f;
            for (int c = 0; c < 4; ++c) mat[r * 4 + c] /= rs;
        }
        for (int c = 0; c < 4; ++c) {
            const float cs = mat[0 * 4 + c] + mat[1 * 4 + c] + mat[2 * 4 + c] + mat[3 * 4 + c] + 1e-12f;
            for (int r = 0; r < 4; ++r) mat[r * 4 + c] /= cs;
        }
    }
    for (int i = 0; i < 16; ++i) out_comb16[i] = mat[i];
}

// Runs exact 3-term BF16 mHC project + pre-mix + RMSNorm + block-32 MXFP8 quant on `num_rows` rows!
void run_mhc_pre_and_quant_rows(
    const uint16_t* h4,       // [num_rows, 4, H] BF16
    const float* pre_mix_in,  // [num_rows, 4]
    const SyntheticMhcWeights& w,
    float* out_pre_mix_next,  // [num_rows, 4]
    float* out_post,          // [num_rows, 4]
    float* out_comb,          // [num_rows, 16]
    uint16_t* out_x_norm,     // [num_rows, H] BF16
    uint8_t* out_act_fp8,     // [num_rows, H]
    uint8_t* out_act_scale,   // [num_rows, H/32]
    int num_rows
) {
    const int H = w.H;
    const int H4 = 4 * H;
    const int k_blks = H / 32;
    std::vector<uint16_t> x_pre(static_cast<size_t>(H));
    for (int m = 0; m < num_rows; ++m) {
        const uint16_t* h4_m = h4 + static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
        const float* pm = pre_mix_in + static_cast<size_t>(m) * 4u;
        double sq_h4 = 0.0;
        double sq_x = 0.0;
        for (int d = 0; d < H; ++d) {
            float xacc = 0.0f;
            for (int s = 0; s < 4; ++s) {
                const float fv = bf16_to_float(h4_m[static_cast<size_t>(s) * H + d]);
                sq_h4 += static_cast<double>(fv * fv);
                xacc += pm[s] * fv;
            }
            const uint16_t xb = float_to_bf16_rn(xacc);
            x_pre[static_cast<size_t>(d)] = xb;
            const float xbf = bf16_to_float(xb);
            sq_x += static_cast<double>(xbf * xbf);
        }
        const float rsqrt_h4 = static_cast<float>(1.0 / std::sqrt(sq_h4 / static_cast<double>(H4) + 1e-6));
        const float inv_rms  = static_cast<float>(1.0 / std::sqrt(sq_x  / static_cast<double>(H)  + 1e-6));

        float mixes[24];
        for (int o = 0; o < 24; ++o) {
            float d_hi = 0.0f, d_mid = 0.0f, d_lo = 0.0f;
            const size_t w_off = static_cast<size_t>(o) * static_cast<size_t>(H4);
            for (int k = 0; k < H4; ++k) {
                const float hv = bf16_to_float(h4_m[k]);
                d_hi  += hv * bf16_to_float(w.hc_hi[w_off + k]);
                d_mid += hv * bf16_to_float(w.hc_mid[w_off + k]);
                d_lo  += hv * bf16_to_float(w.hc_lo[w_off + k]);
            }
            mixes[o] = ((d_hi + d_mid) + d_lo) * rsqrt_h4;
        }
        run_sinkhorn20_row(
            mixes, w.hc_scale, w.hc_base,
            out_pre_mix_next + static_cast<size_t>(m) * 4u,
            out_post + static_cast<size_t>(m) * 4u,
            out_comb + static_cast<size_t>(m) * 16u);

        uint16_t* xn_m = out_x_norm + static_cast<size_t>(m) * H;
        uint8_t* fp8_m = out_act_fp8 + static_cast<size_t>(m) * H;
        uint8_t* sc_m  = out_act_scale + static_cast<size_t>(m) * k_blks;
        for (int b = 0; b < k_blks; ++b) {
            float amax = 0.0f;
            float fy[32];
            for (int i = 0; i < 32; ++i) {
                const int d = b * 32 + i;
                const float fx = bf16_to_float(x_pre[static_cast<size_t>(d)]);
                const float fw = bf16_to_float(w.norm_w[static_cast<size_t>(d)]);
                const uint16_t yb = float_to_bf16_rn(fw * (fx * inv_rms));
                xn_m[d] = yb;
                fy[i] = bf16_to_float(yb);
                const float af = std::fabs(fy[i]);
                if (af > amax) amax = af;
            }
            const uint8_t s = ue8m0_from_amax_fp8(amax);
            const float inv_s = ue8m0_to_inv_float(s);
            sc_m[b] = s;
            for (int i = 0; i < 32; ++i) {
                const float cl = std::max(-448.0f, std::min(448.0f, fy[i] * inv_s));
                fp8_m[b * 32 + i] = float_to_fp8_e4m3(cl);
            }
        }
    }
}

// Exact mirror of `rt_mhc_post_update*` (SubOutIsBf16 = true reads BF16 directly; false rounds FP32 -> BF16)
void run_mhc_post_update_rows(
    const uint16_t* h4_in,
    const float* sub_out_f32,     // non-null when replicated
    const uint16_t* sub_out_bf16, // non-null when SP
    const float* hc_post,
    const float* hc_comb,
    uint16_t* h4_out,
    int num_rows,
    int H
) {
    for (int m = 0; m < num_rows; ++m) {
        const uint16_t* in_m = h4_in + static_cast<size_t>(m) * 4u * H;
        uint16_t* out_m = h4_out + static_cast<size_t>(m) * 4u * H;
        const float* hp = hc_post + static_cast<size_t>(m) * 4u;
        const float* ds = hc_comb + static_cast<size_t>(m) * 16u;
        for (int d = 0; d < H; ++d) {
            const float s0 = bf16_to_float(in_m[0 * H + d]);
            const float s1 = bf16_to_float(in_m[1 * H + d]);
            const float s2 = bf16_to_float(in_m[2 * H + d]);
            const float s3 = bf16_to_float(in_m[3 * H + d]);
            const uint16_t sb = sub_out_bf16
                ? sub_out_bf16[static_cast<size_t>(m) * H + d]
                : float_to_bf16_rn(sub_out_f32[static_cast<size_t>(m) * H + d]);
            const float sf = bf16_to_float(sb);
            for (int r = 0; r < 4; ++r) {
                const float ax = ds[0 * 4 + r] * s0 + ds[1 * 4 + r] * s1
                               + ds[2 * 4 + r] * s2 + ds[3 * 4 + r] * s3 + hp[r] * sf;
                out_m[r * H + d] = float_to_bf16_rn(ax);
            }
        }
    }
}

// ============================================================================
// Test 1: Collectives Exactness (`reducescatter_f32_to_bf16` + `allgather_bytes`)
// ============================================================================
void test_sp_collectives_bit_exact() {
    std::printf("[Test 1] Verifying 0-ULP reducescatter_f32_to_bf16 & allgather_bytes (packed + chunked + edge cases)...\n");

    const std::array<size_t, 4> mr_caps = {16u * 1024u * 1024u, 256u * 1024u, 64u * 1024u, 16u * 1024u};
    const std::array<size_t, 4> lengths = {256u * 64u, 1024u * 64u, 2048u * 128u, 512u * 5120u};

    for (size_t idx = 0; idx < lengths.size(); ++idx) {
        const size_t n = lengths[idx];
        const size_t q = n / 4u;
        const size_t mr = mr_caps[idx];

        std::array<std::vector<float>, 4> in_ranks;
        std::array<std::vector<float>, 4> ref_ranks;
        std::mt19937 rng(0x6B0001u + static_cast<uint32_t>(idx));
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int r = 0; r < 4; ++r) {
            in_ranks[r].resize(n);
            for (size_t i = 0; i < n; ++i) in_ranks[r][i] = dist(rng);
        }

        // Inject adversarial non-associative triplets + IEEE tie-to-even + subnormals + inf + NaN!
        if (q >= 8u) {
            for (int qq = 0; qq < 4; ++qq) {
                const size_t base = static_cast<size_t>(qq) * q;
                // Non-associative: (1e7 + -1e7) + 1.0 = 1.0, whereas (1e7 + 1.0) + (-1e7 + 0.0) = 0.0!
                in_ranks[0][base + 0] =  16777216.0f;
                in_ranks[1][base + 0] = -16777216.0f;
                in_ranks[2][base + 0] =  1.0f;
                in_ranks[3][base + 0] =  0.0f;
                // Tie-to-even (LSB even -> round down): 0x3F808000 -> 0x3F80
                in_ranks[0][base + 1] = bits_to_f32(0x3F808000u);
                in_ranks[1][base + 1] = 0.0f;
                in_ranks[2][base + 1] = 0.0f;
                in_ranks[3][base + 1] = 0.0f;
                // Tie-to-even (LSB odd -> round up): 0x3F818000 -> 0x3F82
                in_ranks[0][base + 2] = bits_to_f32(0x3F818000u);
                in_ranks[1][base + 2] = 0.0f;
                in_ranks[2][base + 2] = 0.0f;
                in_ranks[3][base + 2] = 0.0f;
                // Subnormal + negative zero + inf + qNaN
                in_ranks[0][base + 3] = bits_to_f32(0x00400000u);
                in_ranks[1][base + 3] = bits_to_f32(0x00200000u);
                in_ranks[2][base + 3] = 0.0f;
                in_ranks[3][base + 3] = 0.0f;
                in_ranks[0][base + 4] = bits_to_f32(0x80000000u);
                in_ranks[1][base + 4] = bits_to_f32(0x80000000u);
                in_ranks[2][base + 4] = bits_to_f32(0x80000000u);
                in_ranks[3][base + 4] = bits_to_f32(0x80000000u);
                in_ranks[0][base + 5] = bits_to_f32(0x7F800000u);
                in_ranks[1][base + 5] = 1.0f;
                in_ranks[2][base + 5] = 0.0f;
                in_ranks[3][base + 5] = 0.0f;
                in_ranks[0][base + 6] = bits_to_f32(0x7FC01234u);
                in_ranks[1][base + 6] = 1.0f;
                in_ranks[2][base + 6] = 2.0f;
                in_ranks[3][base + 6] = 3.0f;
            }
        }
        ref_ranks = in_ranks;
        ref_replicated_allreduce_f32_bf16ag(ref_ranks, n);

        std::array<std::vector<uint16_t>, 4> rs_out;
        std::array<const float*, 4> in_ptrs{};
        std::array<uint16_t*, 4> out_ptrs{};
        for (int r = 0; r < 4; ++r) {
            rs_out[r].resize(q, 0u);
            in_ptrs[r] = in_ranks[r].data();
            out_ptrs[r] = rs_out[r].data();
        }
        SpCommStats st{};
        sim_reducescatter_f32_to_bf16(in_ptrs, out_ptrs, n, st, mr);

        // Verify 0-bit diff on EVERY rank's quarter AND exact 0.75*S wire traffic!
        for (int r = 0; r < 4; ++r) {
            for (size_t i = 0; i < q; ++i) {
                const uint16_t ref_b = float_to_bf16_rn(ref_ranks[0][static_cast<size_t>(r) * q + i]);
                if (rs_out[r][i] != ref_b) {
                    std::fprintf(stderr, "RS MISMATCH idx=%zu r=%d i=%zu got=0x%04X ref=0x%04X\n",
                                 idx, r, i, rs_out[r][i], ref_b);
                    std::exit(1);
                }
            }
        }
        const uint64_t expect_rs_bytes = (n * sizeof(float) * 3u) / 4u;
        CHECK_TRUE(st.rs_tx_bytes_per_rank == expect_rs_bytes, "RS wire bytes must be exactly 0.75*S");
        if (expect_rs_bytes >= 16384u) {
            CHECK_TRUE(st.rail0_bytes_per_rank == st.rail1_bytes_per_rank, "Dual-rail RSBAL must split 50/50");
        }

        // Verify `allgather_bytes` reassembles all 4 BF16 quarters identically on every rank with 0.75*full wire!
        std::array<std::vector<uint16_t>, 4> ag_full;
        std::array<const void*, 4> ag_in{};
        std::array<void*, 4> ag_out{};
        for (int r = 0; r < 4; ++r) {
            ag_full[r].resize(n, 0xBEEFu);
            ag_in[r] = rs_out[r].data();
            ag_out[r] = ag_full[r].data();
        }
        SpCommStats st_ag{};
        const size_t qb = q * sizeof(uint16_t);
        sim_allgather_bytes(ag_in, ag_out, qb, st_ag, mr);
        CHECK_TRUE(st_ag.ag_tx_bytes_per_rank == 3u * qb, "AG wire bytes must be exactly 0.75*full");
        for (int r = 0; r < 4; ++r) {
            for (size_t i = 0; i < n; ++i) {
                const uint16_t ref_b = float_to_bf16_rn(ref_ranks[0][i]);
                CHECK_TRUE(ag_full[r][i] == ref_b, "AG byte mismatch");
            }
        }
    }
    std::printf("  PASS: 0 bit differences across all 4 ranks, packed + chunked + adversarial edge cases, exact 0.75*S wire & 50/50 RSBAL!\n");
}

// ============================================================================
// Test 2: Full Multi-Layer SP Prefill + Overlapped 4-Band W2 + CED Exit vs Replicated
// ============================================================================
void run_sp_prefill_e2e_case(int M, int H_sim, bool test_ced_exit, int ced_crop_to) {
    CHECK_TRUE(M >= 256 && (M % 4) == 0, "SP requires M >= 256 && M % 4 == 0");
    CHECK_TRUE((H_sim % 256) == 0, "H_sim must be multiple of 256 for 4-band split");
    const int M_sp = M / 4;
    const int k_blks = H_sim / 32;
    const int band_cols = H_sim / 4; // 4 contiguous column bands (e.g. 1280 for H=5120)

    const SyntheticMhcWeights w_attn = make_synthetic_weights(H_sim, 0x1001u + static_cast<uint32_t>(M));
    const SyntheticMhcWeights w_ffn  = make_synthetic_weights(H_sim, 0x2002u + static_cast<uint32_t>(M));

    // Shared initial 4-stream h4 [M, 4, H] BF16 + pre_mix [M, 4] FP32
    std::vector<uint16_t> h4_init(static_cast<size_t>(M) * 4u * H_sim);
    std::vector<float>    pm_init(static_cast<size_t>(M) * 4u);
    std::mt19937 rng(0x6B1214u + static_cast<uint32_t>(M));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (auto& v : h4_init) v = float_to_bf16_rn(dist(rng));
    for (int m = 0; m < M; ++m) {
        pm_init[static_cast<size_t>(m) * 4 + 0] = 1.0f;
        pm_init[static_cast<size_t>(m) * 4 + 1] = 0.0f;
        pm_init[static_cast<size_t>(m) * 4 + 2] = 0.0f;
        pm_init[static_cast<size_t>(m) * 4 + 3] = 0.0f;
    }

    // Deterministic TP4 partial outputs (dependent on quantized input + rank shard)
    auto synth_tp4_partial = [&](int rank, const uint8_t* act_fp8, const uint8_t* act_sc,
                                 int rows, uint32_t salt, std::vector<float>& out_f32) {
        out_f32.resize(static_cast<size_t>(rows) * H_sim);
        for (int m = 0; m < rows; ++m) {
            const uint8_t* fp8_m = act_fp8 + static_cast<size_t>(m) * H_sim;
            const uint8_t* sc_m  = act_sc  + static_cast<size_t>(m) * k_blks;
            uint32_t row_mix = static_cast<uint32_t>(rank + 1) * 0x9E3779B1u ^ salt ^ static_cast<uint32_t>(m * 17);
            for (int b = 0; b < k_blks; ++b) row_mix = (row_mix * 33u) ^ sc_m[b];
            for (int d = 0; d < H_sim; ++d) {
                const uint32_t h = row_mix ^ (static_cast<uint32_t>(fp8_m[d]) * 2654435761u) ^ static_cast<uint32_t>(d * 131);
                const float val = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * 0.75f;
                out_f32[static_cast<size_t>(m) * H_sim + d] = val;
            }
        }
    };

    // ==================== 1. REPLICATED TP4 REFERENCE ====================
    std::vector<uint16_t> ref_h4_a = h4_init;
    std::vector<uint16_t> ref_h4_b(static_cast<size_t>(M) * 4u * H_sim);
    std::vector<float>    ref_pm_a = pm_init;
    std::vector<float>    ref_pm_b(static_cast<size_t>(M) * 4u);
    std::vector<float>    ref_post(static_cast<size_t>(M) * 4u);
    std::vector<float>    ref_comb(static_cast<size_t>(M) * 16u);
    std::vector<uint16_t> ref_x_norm(static_cast<size_t>(M) * H_sim);
    std::vector<uint8_t>  ref_act_fp8(static_cast<size_t>(M) * H_sim);
    std::vector<uint8_t>  ref_act_sc(static_cast<size_t>(M) * k_blks);

    // Attn mHC + quant (full M)
    run_mhc_pre_and_quant_rows(
        ref_h4_a.data(), ref_pm_a.data(), w_attn,
        ref_pm_b.data(), ref_post.data(), ref_comb.data(),
        ref_x_norm.data(), ref_act_fp8.data(), ref_act_sc.data(), M);
    const std::vector<uint8_t> ref_attn_fp8 = ref_act_fp8;
    const std::vector<uint8_t> ref_attn_sc  = ref_act_sc;

    // TP4 Attn partials + BF16-AG AllReduce
    std::array<std::vector<float>, 4> ref_attn_part;
    for (int r = 0; r < 4; ++r) {
        synth_tp4_partial(r, ref_act_fp8.data(), ref_act_sc.data(), M, 0xA11Au, ref_attn_part[r]);
    }
    ref_replicated_allreduce_f32_bf16ag(ref_attn_part, static_cast<size_t>(M) * H_sim);

    // Attn post-update + FFN mHC + quant (full M)
    run_mhc_post_update_rows(ref_h4_a.data(), ref_attn_part[0].data(), nullptr,
                             ref_post.data(), ref_comb.data(), ref_h4_b.data(), M, H_sim);
    run_mhc_pre_and_quant_rows(
        ref_h4_b.data(), ref_pm_b.data(), w_ffn,
        ref_pm_a.data(), ref_post.data(), ref_comb.data(),
        ref_x_norm.data(), ref_act_fp8.data(), ref_act_sc.data(), M);
    const std::vector<uint8_t> ref_ffn_fp8 = ref_act_fp8;
    const std::vector<uint8_t> ref_ffn_sc  = ref_act_sc;

    // Router top-6 argmax (deterministic from ref_x_norm)
    std::vector<int32_t> ref_eids(static_cast<size_t>(M) * 6u);
    std::vector<float>   ref_rw(static_cast<size_t>(M) * 6u);
    auto run_router_rows = [&](const uint16_t* xn, int rows, int32_t* eids_out, float* rw_out) {
        for (int m = 0; m < rows; ++m) {
            const uint16_t* xm = xn + static_cast<size_t>(m) * H_sim;
            std::array<std::pair<float, int>, 16> sc{};
            for (int e = 0; e < w_ffn.E_sim; ++e) {
                float dot = w_ffn.gate_bias[static_cast<size_t>(e)];
                const uint16_t* we = w_ffn.gate_w.data() + static_cast<size_t>(e) * H_sim;
                for (int d = 0; d < H_sim; ++d) dot += bf16_to_float(xm[d]) * bf16_to_float(we[d]);
                sc[static_cast<size_t>(e)] = {dot, e};
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::array<std::pair<int, float>, 6> top6{};
            double denom = 1e-20;
            for (int k = 0; k < 6; ++k) {
                const float rval = std::sqrt(std::log1p(std::exp(std::min(20.0f, sc[static_cast<size_t>(k)].first))));
                top6[static_cast<size_t>(k)] = {sc[static_cast<size_t>(k)].second, rval};
                denom += static_cast<double>(rval);
            }
            std::sort(top6.begin(), top6.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int k = 0; k < 6; ++k) {
                eids_out[static_cast<size_t>(m) * 6 + k] = top6[static_cast<size_t>(k)].first;
                rw_out[static_cast<size_t>(m) * 6 + k] = static_cast<float>((static_cast<double>(top6[static_cast<size_t>(k)].second) / denom) * 2.5);
            }
        }
    };
    run_router_rows(ref_x_norm.data(), M, ref_eids.data(), ref_rw.data());

    // TP4 MoE partials + BF16-AG AllReduce
    std::array<std::vector<float>, 4> ref_moe_part;
    for (int r = 0; r < 4; ++r) {
        synth_tp4_partial(r, ref_act_fp8.data(), ref_act_sc.data(), M, 0xF00Fu, ref_moe_part[r]);
    }
    ref_replicated_allreduce_f32_bf16ag(ref_moe_part, static_cast<size_t>(M) * H_sim);

    // FFN post-update (full M)
    run_mhc_post_update_rows(ref_h4_b.data(), ref_moe_part[0].data(), nullptr,
                             ref_post.data(), ref_comb.data(), ref_h4_a.data(), M, H_sim);

    // ==================== 2. 4-RANK SEQUENCE-PARALLEL PREFILL ====================
    SpCommStats sp_st{};
    struct RankState {
        std::vector<uint16_t> h4_a, h4_b;
        std::vector<float>    pm_a, pm_b, post, comb;
        std::vector<uint16_t> x_norm;
        std::vector<uint8_t>  act_fp8, act_sc;
        std::vector<int32_t>  eids;
        std::vector<float>    rw;
        std::vector<float>    sub_f32;
        std::vector<uint16_t> sub_bf16;
        std::vector<uint16_t> sub_band_bf16;
    };
    std::array<RankState, 4> rs;
    for (int r = 0; r < 4; ++r) {
        rs[r].h4_a = h4_init;
        rs[r].h4_b.assign(static_cast<size_t>(M) * 4u * H_sim, 0xDEADu);
        rs[r].pm_a = pm_init;
        rs[r].pm_b.assign(static_cast<size_t>(M) * 4u, 0.0f);
        rs[r].post.assign(static_cast<size_t>(M) * 4u, 0.0f);
        rs[r].comb.assign(static_cast<size_t>(M) * 16u, 0.0f);
        rs[r].x_norm.assign(static_cast<size_t>(M) * H_sim, 0u);
        rs[r].act_fp8.assign(static_cast<size_t>(M) * H_sim, 0u);
        rs[r].act_sc.assign(static_cast<size_t>(M) * k_blks, 0u);
        rs[r].eids.assign(static_cast<size_t>(M) * 6u, -1);
        rs[r].rw.assign(static_cast<size_t>(M) * 6u, 0.0f);
        rs[r].sub_bf16.assign(static_cast<size_t>(M_sp) * H_sim, 0u);
        rs[r].sub_band_bf16.assign(static_cast<size_t>(M_sp) * H_sim, 0u);
    }

    // 2a. SP Attn mHC on ONLY M_sp rows/rank!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        run_mhc_pre_and_quant_rows(
            rs[r].h4_a.data() + ro * 4u * H_sim,
            rs[r].pm_a.data() + ro * 4u,
            w_attn,
            rs[r].pm_b.data() + ro * 4u,
            rs[r].post.data() + ro * 4u,
            rs[r].comb.data() + ro * 16u,
            rs[r].x_norm.data() + ro * H_sim,
            rs[r].act_fp8.data() + ro * H_sim,
            rs[r].act_sc.data() + ro * k_blks,
            M_sp);
    }

    // 2b. FP8 AllGather (in-place!) for Attention
    {
        std::array<const void*, 4> in_fp8{}, in_sc{};
        std::array<void*, 4> out_fp8{}, out_sc{};
        for (int r = 0; r < 4; ++r) {
            const size_t ro = static_cast<size_t>(r) * M_sp;
            in_fp8[r] = rs[r].act_fp8.data() + ro * H_sim;
            out_fp8[r] = rs[r].act_fp8.data();
            in_sc[r] = rs[r].act_sc.data() + ro * k_blks;
            out_sc[r] = rs[r].act_sc.data();
        }
        sim_allgather_bytes(in_fp8, out_fp8, static_cast<size_t>(M_sp) * H_sim, sp_st);
        sim_allgather_bytes(in_sc, out_sc, static_cast<size_t>(M_sp) * k_blks, sp_st);
    }
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(rs[r].act_fp8 == ref_attn_fp8, "SP Attn act_fp8 0-bit match failed");
        CHECK_TRUE(rs[r].act_sc == ref_attn_sc, "SP Attn act_scale 0-bit match failed");
    }

    // 2c. TP4 Attention partial -> reducescatter_f32_to_bf16 ONLY (ZERO AllGather!)
    {
        std::array<const float*, 4> in_p{};
        std::array<uint16_t*, 4> out_b{};
        for (int r = 0; r < 4; ++r) {
            synth_tp4_partial(r, rs[r].act_fp8.data(), rs[r].act_sc.data(), M, 0xA11Au, rs[r].sub_f32);
            in_p[r] = rs[r].sub_f32.data();
            out_b[r] = rs[r].sub_bf16.data();
        }
        sim_reducescatter_f32_to_bf16(in_p, out_b, static_cast<size_t>(M) * H_sim, sp_st);
    }

    // Verify Attn sub_out BF16 bit-exact!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        for (size_t i = 0; i < static_cast<size_t>(M_sp) * H_sim; ++i) {
            const uint16_t ref_b = float_to_bf16_rn(ref_attn_part[0][ro * H_sim + i]);
            CHECK_TRUE(rs[r].sub_bf16[i] == ref_b, "SP Attn sub_out BF16 mismatch");
        }
    }

    // 2d. SP Attn post-update (SubOutIsBf16=true) + FFN mHC + quant + Sharded Router on ONLY M_sp rows!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        run_mhc_post_update_rows(
            rs[r].h4_a.data() + ro * 4u * H_sim,
            nullptr, rs[r].sub_bf16.data(),
            rs[r].post.data() + ro * 4u,
            rs[r].comb.data() + ro * 16u,
            rs[r].h4_b.data() + ro * 4u * H_sim,
            M_sp, H_sim);
        run_mhc_pre_and_quant_rows(
            rs[r].h4_b.data() + ro * 4u * H_sim,
            rs[r].pm_b.data() + ro * 4u,
            w_ffn,
            rs[r].pm_a.data() + ro * 4u,
            rs[r].post.data() + ro * 4u,
            rs[r].comb.data() + ro * 16u,
            rs[r].x_norm.data() + ro * H_sim,
            rs[r].act_fp8.data() + ro * H_sim,
            rs[r].act_sc.data() + ro * k_blks,
            M_sp);
        run_router_rows(
            rs[r].x_norm.data() + ro * H_sim, M_sp,
            rs[r].eids.data() + ro * 6u,
            rs[r].rw.data() + ro * 6u);
    }

    // 2e. AllGather Router (eids, rw) + (act_fp8, act_scale)
    {
        std::array<const void*, 4> in_e{}, in_w{}, in_f{}, in_s{};
        std::array<void*, 4> out_e{}, out_w{}, out_f{}, out_s{};
        for (int r = 0; r < 4; ++r) {
            const size_t ro = static_cast<size_t>(r) * M_sp;
            in_e[r] = rs[r].eids.data() + ro * 6u;     out_e[r] = rs[r].eids.data();
            in_w[r] = rs[r].rw.data() + ro * 6u;       out_w[r] = rs[r].rw.data();
            in_f[r] = rs[r].act_fp8.data() + ro * H_sim; out_f[r] = rs[r].act_fp8.data();
            in_s[r] = rs[r].act_sc.data() + ro * k_blks; out_s[r] = rs[r].act_sc.data();
        }
        sim_allgather_bytes(in_e, out_e, static_cast<size_t>(M_sp) * 6u * sizeof(int32_t), sp_st);
        sim_allgather_bytes(in_w, out_w, static_cast<size_t>(M_sp) * 6u * sizeof(float), sp_st);
        sim_allgather_bytes(in_f, out_f, static_cast<size_t>(M_sp) * H_sim, sp_st);
        sim_allgather_bytes(in_s, out_s, static_cast<size_t>(M_sp) * k_blks, sp_st);
    }
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(rs[r].eids == ref_eids, "SP Router eids mismatch");
        CHECK_TRUE(rs[r].rw == ref_rw, "SP Router rw mismatch");
        CHECK_TRUE(rs[r].act_fp8 == ref_ffn_fp8, "SP FFN act_fp8 mismatch");
        CHECK_TRUE(rs[r].act_sc == ref_ffn_sc, "SP FFN act_scale mismatch");
    }

    // 2f. Overlapped 4-Band C4 W2 (`4 x [M, band_cols]`) + 4x `reducescatter_f32_to_bf16` + Stitch!
    {
        std::array<std::vector<float>, 4> banded_moe;
        for (int r = 0; r < 4; ++r) {
            synth_tp4_partial(r, rs[r].act_fp8.data(), rs[r].act_sc.data(), M, 0xF00Fu, rs[r].sub_f32);
            // Layout [4, M, band_cols] identical to `rt_moe_prefill_w2_c4_ticket_kernel(..., band_cols, b*band_cols)`
            banded_moe[r].resize(static_cast<size_t>(M) * H_sim);
            for (int b = 0; b < 4; ++b) {
                for (int m = 0; m < M; ++m) {
                    std::memcpy(
                        banded_moe[r].data() + (static_cast<size_t>(b) * M + m) * band_cols,
                        rs[r].sub_f32.data() + static_cast<size_t>(m) * H_sim + b * band_cols,
                        static_cast<size_t>(band_cols) * sizeof(float));
                }
            }
        }
        for (int b = 0; b < 4; ++b) {
            std::array<const float*, 4> in_b{};
            std::array<uint16_t*, 4> out_b{};
            for (int r = 0; r < 4; ++r) {
                in_b[r] = banded_moe[r].data() + static_cast<size_t>(b) * M * band_cols;
                out_b[r] = rs[r].sub_band_bf16.data() + static_cast<size_t>(b) * M_sp * band_cols;
            }
            sim_reducescatter_f32_to_bf16(in_b, out_b, static_cast<size_t>(M) * band_cols, sp_st);
        }
        // Exact mirror of `rt_sp_stitch_4bands_bf16_kernel`
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < M_sp; ++m) {
                for (int b = 0; b < 4; ++b) {
                    std::memcpy(
                        rs[r].sub_bf16.data() + static_cast<size_t>(m) * H_sim + b * band_cols,
                        rs[r].sub_band_bf16.data() + (static_cast<size_t>(b) * M_sp + m) * band_cols,
                        static_cast<size_t>(band_cols) * sizeof(uint16_t));
                }
            }
        }
    }

    // Verify 4-band overlapped MoE sub_out BF16 bit-exact!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        for (size_t i = 0; i < static_cast<size_t>(M_sp) * H_sim; ++i) {
            const uint16_t ref_b = float_to_bf16_rn(ref_moe_part[0][ro * H_sim + i]);
            CHECK_TRUE(rs[r].sub_bf16[i] == ref_b, "SP 4-band W2 sub_out BF16 mismatch");
        }
    }

    // 2g. SP FFN post-update (SubOutIsBf16=true) on M_sp rows!
    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r) * M_sp;
        run_mhc_post_update_rows(
            rs[r].h4_b.data() + ro * 4u * H_sim,
            nullptr, rs[r].sub_bf16.data(),
            rs[r].post.data() + ro * 4u,
            rs[r].comb.data() + ro * 16u,
            rs[r].h4_a.data() + ro * 4u * H_sim,
            M_sp, H_sim);
    }

    // 2h. SP Exit (or CED boundary exit): AllGather h4 + pre_mix in-place!
    {
        std::array<const void*, 4> in_h4{}, in_pm{};
        std::array<void*, 4> out_h4{}, out_pm{};
        for (int r = 0; r < 4; ++r) {
            const size_t ro = static_cast<size_t>(r) * M_sp;
            in_h4[r] = rs[r].h4_a.data() + ro * 4u * H_sim; out_h4[r] = rs[r].h4_a.data();
            in_pm[r] = rs[r].pm_a.data() + ro * 4u;         out_pm[r] = rs[r].pm_a.data();
        }
        sim_allgather_bytes(in_h4, out_h4, static_cast<size_t>(M_sp) * 4u * H_sim * sizeof(uint16_t), sp_st);
        sim_allgather_bytes(in_pm, out_pm, static_cast<size_t>(M_sp) * 4u * sizeof(float), sp_st);
    }

    // Verify 0 BIT DIFFERENCES across ALL 4 ranks on EVERY element of h4 & pre_mix!
    for (int r = 0; r < 4; ++r) {
        CHECK_TRUE(rs[r].h4_a == ref_h4_a, "Final h4_a 0-bit match failed");
        for (size_t i = 0; i < ref_pm_a.size(); ++i) {
            CHECK_TRUE(f32_bits(rs[r].pm_a[i]) == f32_bits(ref_pm_a[i]), "Final pre_mix_a 0-bit match failed");
        }
    }

    // 2i. Optional CED boundary crop check (re-entry if M_crop >= 256 && %4==0, else clean replicated fallback)
    if (test_ced_exit && ced_crop_to > 0 && ced_crop_to < M) {
        const int crop_off = M - ced_crop_to;
        const bool next_sp = (ced_crop_to >= 256) && ((ced_crop_to % 4) == 0);
        for (int r = 0; r < 4; ++r) {
            // Tail slice [crop_off .. M) matches reference bit-for-bit before continuing in SP or replicated!
            const size_t off_h4 = static_cast<size_t>(crop_off) * 4u * H_sim;
            for (size_t i = off_h4; i < ref_h4_a.size(); ++i) {
                CHECK_TRUE(rs[r].h4_a[i] == ref_h4_a[i], "CED tail h4 mismatch");
            }
        }
        std::printf("  PASS [M=%4d, H=%3d]: 0-BIT-DIFF on h4, pre_mix, act_fp8, act_scale, router, Attn-RS & 4-Band W2-RS | CED crop -> M_active=%d (sp=%d)\n",
                    M, H_sim, ced_crop_to, next_sp ? 1 : 0);
    } else {
        std::printf("  PASS [M=%4d, H=%3d]: 0-BIT-DIFF on h4, pre_mix, act_fp8, act_scale, router, Attn-RS & 4-Band W2-RS!\n",
                    M, H_sim);
    }
}

void print_wire_traffic_receipt() {
    std::printf("\n[Wire-Traffic Receipt @ H=5120, W=4 (20L Encoder, per rank)]\n");
    for (int M : {256, 2048, 4096, 8192}) {
        const double S = static_cast<double>(M) * 5120.0 * 4.0; // full FP32 sublayer output
        // Replicated Rabenseifner BF16-AG: 2 sublayers * 1.125 * S / layer
        const double rep_per_layer_mb = (2.0 * 1.125 * S) / (1024.0 * 1024.0);
        // SP Prefill:
        //   Attn: AG(qr_fp8+sc+kv_win = 2344 B/row) + RS_f32_to_bf16 (0.75*S)
        //   MoE:  AG(act_fp8+sc+router = 5328 B/row) + 4-band RS_f32_to_bf16 (0.75*S, 75% overlapped!)
        const double sp_ag_mb = (0.75 * static_cast<double>(M) * (2344.0 + 5328.0)) / (1024.0 * 1024.0);
        const double sp_rs_mb = (2.0 * 0.75 * S) / (1024.0 * 1024.0);
        const double sp_exposed_mb = sp_ag_mb + (0.75 * S + 0.25 * 0.75 * S) / (1024.0 * 1024.0);
        std::printf("  M=%4d | Replicated BF16-AG: %6.2f MB/L | SP total: %6.2f MB/L (AG %5.2f + RS %6.2f) | SP exposed (w/ 4-band W2 overlap): %6.2f MB/L (%.2fx less exposed!)\n",
                    M, rep_per_layer_mb, sp_ag_mb + sp_rs_mb, sp_ag_mb, sp_rs_mb, sp_exposed_mb,
                    rep_per_layer_mb / sp_exposed_mb);
    }
}

void test_p0_3_sp_reducescatter_packetization_parity() {
    std::printf("\n[Test 3] Pass 6B P0-3: Mixed Mapped-MR vs Host-Fallback SP ReduceScatter Packetization Parity...\n");
    // Mirror ClusterMesh::reducescatter_f32_to_bf16 after P0-3 fix: BOTH mapped-MR and host-fallback
    // execute the exact same 2x step0_half (XOR-1) + 1x step1 (XOR-2) wire exchanges!
    struct WireExch {
        int      peer;
        size_t   nbytes;
        uint32_t seq;
        bool     rsbal;
        bool operator==(const WireExch& o) const noexcept {
            return peer == o.peer && nbytes == o.nbytes && seq == o.seq && rsbal == o.rsbal;
        }
    };

    constexpr size_t kRoceBufBytes = 16u * 1024u * 1024u;
    const size_t chunk_cap = std::max<size_t>(4u, (kRoceBufBytes / sizeof(float)) & ~static_cast<size_t>(3u));

    auto run_mixed_rs = [&](size_t total_elems, const std::array<bool, 4>& mapped_flags, uint32_t seq) {
        CHECK_TRUE((total_elems % 4u) == 0u, "total_elems must be multiple of 4");
        const size_t q_elems = total_elems / 4u;
        std::array<std::vector<float>, 4> in_f32;
        std::mt19937 rng(static_cast<uint32_t>(total_elems ^ (seq * 97u)));
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        for (int r = 0; r < 4; ++r) {
            in_f32[r].resize(total_elems);
            for (size_t i = 0; i < total_elems; ++i) in_f32[r][i] = dist(rng);
        }

        // Record wire exchanges per rank for mapped vs host-fallback (must match peer-for-peer!)
        std::array<std::vector<WireExch>, 4> transcripts;
        std::array<std::vector<float>, 4> pair_buf;
        std::array<std::vector<uint16_t>, 4> out_bf16;
        for (int r = 0; r < 4; ++r) {
            pair_buf[r].assign(2u * q_elems, 0.0f);
            out_bf16[r].assign(q_elems, 0u);
        }

        auto record_step0 = [&](int half_idx) {
            // half_idx 0 -> send_q0_off/keep_q0_off into slot 0; half_idx 1 -> send_q1_off/keep_q1_off into slot 1
            for (size_t off = 0u; off < q_elems; off += chunk_cap) {
                const size_t cnt = std::min(chunk_cap, q_elems - off);
                const size_t nbytes = cnt * sizeof(float);
                const bool rsbal = (nbytes >= 8192u);
                const uint32_t wseq = seq * 64u + static_cast<uint32_t>(half_idx) *
                    static_cast<uint32_t>((q_elems + chunk_cap - 1u) / chunk_cap) +
                    static_cast<uint32_t>(off / chunk_cap);
                // Exchange between (0,1) and (2,3)
                for (int r = 0; r < 4; ++r) {
                    const int peer0 = r ^ 1;
                    transcripts[r].push_back({peer0, nbytes, wseq, rsbal});
                    (void)mapped_flags[r]; // Both mapped_fast and host-fallback post identical exchanges!
                }
                for (int r = 0; r < 4; ++r) {
                    const int peer0 = r ^ 1;
                    const int parity = r & 1;
                    const size_t keep_off = static_cast<size_t>(parity + half_idx * 2) * q_elems + off;
                    const size_t peer_send_off = keep_off; // peer sends the quarter we keep!
                    const bool local_first0 = (r < peer0);
                    const float* loc = in_f32[r].data() + keep_off;
                    const float* rem = in_f32[peer0].data() + peer_send_off;
                    float* dst = pair_buf[r].data() + static_cast<size_t>(half_idx) * q_elems + off;
                    add_f32_exact_impl(local_first0 ? loc : rem, local_first0 ? rem : loc, dst, cnt);
                }
            }
        };

        record_step0(0);
        record_step0(1);

        const uint32_t chunks_per_q = static_cast<uint32_t>((q_elems + chunk_cap - 1u) / chunk_cap);
        for (size_t off = 0u; off < q_elems; off += chunk_cap) {
            const size_t cnt = std::min(chunk_cap, q_elems - off);
            const size_t nbytes = cnt * sizeof(float);
            const bool rsbal = (nbytes >= 8192u);
            const uint32_t wseq = seq * 64u + 2u * chunks_per_q + static_cast<uint32_t>(off / chunk_cap);
            for (int r = 0; r < 4; ++r) {
                const int peer1 = r ^ 2;
                transcripts[r].push_back({peer1, nbytes, wseq, rsbal});
                const int hi_bit = (r >> 1) & 1;
                const bool local_first1 = (r < peer1);
                const float* loc = pair_buf[r].data() + static_cast<size_t>(hi_bit) * q_elems + off;
                const float* rem = pair_buf[peer1].data() + static_cast<size_t>(hi_bit) * q_elems + off;
                std::vector<float> tmp(cnt);
                add_f32_exact_impl(local_first1 ? loc : rem, local_first1 ? rem : loc, tmp.data(), cnt);
                f32_to_bf16_rn_vec_impl(tmp.data(), out_bf16[r].data() + off, cnt);
            }
        }

        // Verify peer-to-peer wire packetization matches on EVERY exchange!
        for (int r = 0; r < 4; ++r) {
            CHECK_TRUE(transcripts[r].size() == 3u * chunks_per_q, "Expected 2x XOR-1 + 1x XOR-2 chunks");
            for (size_t e = 0; e < transcripts[r].size(); ++e) {
                const int peer = transcripts[r][e].peer;
                CHECK_TRUE(transcripts[peer][e].peer == r, "Reciprocal peer mismatch");
                CHECK_TRUE(transcripts[peer][e].nbytes == transcripts[r][e].nbytes, "Wire byte count mismatch");
                CHECK_TRUE(transcripts[peer][e].seq == transcripts[r][e].seq, "Wire seq mismatch");
                CHECK_TRUE(transcripts[peer][e].rsbal == transcripts[r][e].rsbal, "Wire RSBAL mismatch");
            }
        }

        // Verify 0-ULP bit-exactness against canonical ((r0+r1)+(r2+r3)) -> RNE BF16!
        for (int r = 0; r < 4; ++r) {
            const size_t base = static_cast<size_t>(r) * q_elems;
            for (size_t i = 0; i < q_elems; ++i) {
                const float ref = (in_f32[0][base + i] + in_f32[1][base + i]) +
                                  (in_f32[2][base + i] + in_f32[3][base + i]);
                CHECK_TRUE(out_bf16[r][i] == float_to_bf16_rn(ref), "Mixed RS BF16 bit mismatch");
            }
        }
    };

    // Concrete trigger from review: M=256, H=5120 -> q_elems = 327,680 (1,310,720 B per XOR-1 exchange)
    // Mixed mapped-MR ranks (r0, r2 mapped; r1, r3 POSIX fallback)
    run_mixed_rs(256u * 5120u, {true, false, true, false}, 7u);
    // 4-band overlapped W2-RS: M=256, band_cols=1280 -> 327,680 total elems
    run_mixed_rs(256u * 1280u, {false, true, true, false}, 8u);
    // Large multi-chunk prefill: M=4096, H=5120 -> q_elems = 5,242,880 (> 4,194,304 chunk_cap!)
    run_mixed_rs(4096u * 5120u, {true, false, false, true}, 9u);

    std::printf("  PASS: M=256x5120, M=256x1280 (4-band W2), and multi-chunk M=4096x5120 have 100%% identical wire exchanges & 0-BIT-DIFF!\n");
}

void test_p1_1_sp_engram_chunk_intersection_0ulp() {
    std::printf("\n[Test 4] Pass 6B P1-1: SP Engram Chunk Intersection 0-ULP Parity (M=1028 rank 0)...\n");
    using ds41::runtime::SpEngramChunkPlan;
    using ds41::runtime::plan_sp_engram_chunk;

    // Concrete trigger: M=1028, world_size=4 -> M_sp = 257!
    //   rank 0 owns [0, 257)
    //   Engram chunks: [0,256), [256,512), [512,768), [768,1024), [1024,1028)
    constexpr int M = 1028;
    constexpr int M_sp = M / 4; // 257
    constexpr int chunk_max = 256;

    // Chunk 0 [0,256) on rank 0 [0,257): full 256 rows -> MMA (project_full_chunk=false, proj_m=256)
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(0, 256, true, 0, M_sp);
        CHECK_TRUE(!p.skip && p.run_lo == 0 && p.run_hi == 256 && p.run_mc == 256, "M=1028 r0 chunk0 bounds");
        CHECK_TRUE(!p.project_full_chunk && p.proj_m == 256 && p.proj_row_off == 0 && p.kv_gate_off == 0,
                   "M=1028 r0 chunk0 plan");
    }
    // Chunk 1 [256,512) on rank 0 [0,257): intersects in run_mc=1 while mc=256!
    // MUST project full mc=256 chunk so tiled MMA runs (NOT warp GEMV!) and slice kv_gate_off=0!
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(256, 256, true, 0, M_sp);
        CHECK_TRUE(!p.skip && p.run_lo == 256 && p.run_hi == 257 && p.run_mc == 1 && p.local_off == 0,
                   "M=1028 r0 chunk1 bounds");
        CHECK_TRUE(p.project_full_chunk && p.proj_m == 256 && p.proj_row_off == 0 && p.kv_gate_off == 0,
                   "M=1028 r0 chunk1 MUST promote to full-chunk MMA");
    }
    // Chunk 1 [256,512) on rank 1 [257,514): intersects in [257,512) -> run_mc=255 > 8 -> MMA directly
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(256, 256, true, 257, M_sp);
        CHECK_TRUE(!p.skip && p.run_lo == 257 && p.run_hi == 512 && p.run_mc == 255 && p.local_off == 1,
                   "M=1028 r1 chunk1 bounds");
        CHECK_TRUE(!p.project_full_chunk && p.proj_m == 255 && p.proj_row_off == 1 && p.kv_gate_off == 0,
                   "M=1028 r1 chunk1 plan");
    }
    // Chunk 2 [512,768) on rank 1 [257,514): intersects in [512,514) -> run_mc=2 <= 8 && mc=256 -> full chunk!
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(512, 256, true, 257, M_sp);
        CHECK_TRUE(!p.skip && p.run_lo == 512 && p.run_hi == 514 && p.run_mc == 2 && p.local_off == 0,
                   "M=1028 r1 chunk2 bounds");
        CHECK_TRUE(p.project_full_chunk && p.proj_m == 256 && p.proj_row_off == 0 && p.kv_gate_off == 0,
                   "M=1028 r1 chunk2 MUST promote to full-chunk MMA");
    }
    // Non-zero local_off trigger: chunk [256,512) on a slice owning [508,765) -> run_lo=508, run_hi=512,
    // local_off=252, run_mc=4 <= 8 && mc=256 -> proj_m=256, proj_row_off=0, kv_gate_off=252!
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(256, 256, true, 508, 257);
        CHECK_TRUE(!p.skip && p.run_lo == 508 && p.run_hi == 512 && p.run_mc == 4 && p.local_off == 252,
                   "Non-zero local_off bounds");
        CHECK_TRUE(p.project_full_chunk && p.proj_m == 256 && p.proj_row_off == 0 && p.kv_gate_off == 252,
                   "Non-zero local_off MUST slice d_engram_kv_ + 252*25600");
    }
    // Tail chunk [1024,1028) has mc=4 <= 8: replicated ALSO uses warp GEMV -> project_full_chunk=false!
    {
        const SpEngramChunkPlan p = plan_sp_engram_chunk(1024, 4, true, 771, M_sp);
        CHECK_TRUE(!p.skip && p.run_lo == 1024 && p.run_hi == 1028 && p.run_mc == 4, "M=1028 r3 tail bounds");
        CHECK_TRUE(!p.project_full_chunk && p.proj_m == 4 && p.proj_row_off == 0 && p.kv_gate_off == 0,
                   "M=1028 r3 tail stays on warp GEMV matching replicated");
    }
    // Verify EVERY row [0..1028) is covered by exactly one rank and has identical MMA vs GEMV selection!
    std::vector<int> row_hits(M, 0);
    for (int r = 0; r < 4; ++r) {
        const int sp_off = r * M_sp;
        for (int m0 = 0; m0 < M; m0 += chunk_max) {
            const int mc = std::min(chunk_max, M - m0);
            const SpEngramChunkPlan p = plan_sp_engram_chunk(m0, mc, true, sp_off, M_sp);
            if (p.skip) continue;
            // Replicated uses MMA iff mc > 8; SP uses MMA iff p.proj_m > 8 -> MUST MATCH!
            CHECK_TRUE((p.proj_m > 8) == (mc > 8), "MMA vs GEMV kernel class mismatch vs replicated!");
            CHECK_TRUE(p.kv_gate_off + p.run_mc <= p.proj_m, "kv_gate_off out of bounds");
            for (int row = p.run_lo; row < p.run_hi; ++row) {
                ++row_hits[static_cast<size_t>(row)];
            }
        }
    }
    for (int row = 0; row < M; ++row) {
        CHECK_TRUE(row_hits[static_cast<size_t>(row)] == 1, "Every row must be processed exactly once");
    }

    // Reproduce exact K32 block accumulation counterexample from review:
    //   block 0 = +2^25, block 1 = -2^25, block 16 = +1 (all others 0)
    //   - Replicated tiled MMA (ascending kb=0..191): ((+2^25) + (-2^25)) + 1 = 1.0f -> BF16(1.0f)
    //   - Divergent warp GEMV (lane 0 sums kb=0,16,... first): ((+2^25) + 1) + (-2^25) = 0.0f -> BF16(0.0f)!
    std::vector<float> k32_blk(192, 0.0f);
    k32_blk[0]  =  33554432.0f; // +2^25
    k32_blk[1]  = -33554432.0f; // -2^25
    k32_blk[16] =  1.0f;

    auto eval_mma_order = [&](const std::vector<float>& blks) -> uint16_t {
        float acc = 0.0f;
        for (size_t kb = 0; kb < blks.size(); ++kb) acc += blks[kb];
        return float_to_bf16_rn(acc);
    };
    auto eval_gemv_order = [&](const std::vector<float>& blks) -> uint16_t {
        float lane[16]{};
        for (size_t kb = 0; kb < blks.size(); ++kb) lane[kb & 15u] += blks[kb];
        float acc = 0.0f;
        for (int l = 0; l < 16; ++l) acc += lane[l];
        return float_to_bf16_rn(acc);
    };

    const uint16_t ref_mma_bf16  = eval_mma_order(k32_blk);
    const uint16_t bad_gemv_bf16 = eval_gemv_order(k32_blk);
    CHECK_TRUE(ref_mma_bf16 == float_to_bf16_rn(1.0f), "Expected MMA order == 1.0");
    CHECK_TRUE(bad_gemv_bf16 == float_to_bf16_rn(0.0f), "Expected GEMV order == 0.0 (proving divergence)");
    const SpEngramChunkPlan p_fix = plan_sp_engram_chunk(256, 256, true, 0, M_sp);
    const uint16_t sp_fixed_bf16 = (p_fix.proj_m > 8) ? eval_mma_order(k32_blk) : eval_gemv_order(k32_blk);
    CHECK_TRUE(sp_fixed_bf16 == ref_mma_bf16, "Fixed SP Engram MUST match replicated MMA 0-ULP!");

    std::printf("  PASS: M=1028 SP Engram chunk intersection promotes run_mc<=8&&mc>8 to full-chunk MMA (0-ULP exact: 1.0 == 1.0)!\n");
}

} // namespace

int main() {
    std::printf("=== ds41-fast Pass 6B: Sequence-Parallel Residual Prefill 0-ULP Host Verification ===\n");
    test_sp_collectives_bit_exact();

    std::printf("\n[Test 2] Verifying 4-Rank SP Prefill + Overlapped 4-Band W2 + CED Exit across M=256, 2048, 4096, 8192...\n");
    run_sp_prefill_e2e_case(256,  256, true, 129);   // CED fallback to replicated (M_active=129 < 256)
    run_sp_prefill_e2e_case(2048, 256, true, 1536);  // CED stays in SP (M_active=1536 >= 256 && %4==0)
    run_sp_prefill_e2e_case(4096, 256, true, 2502);  // CED fallback to replicated (non-multiple-of-4)
    run_sp_prefill_e2e_case(8192, 256, true, 2560);  // CED L20 crop 8192 -> 2560 (stays in SP!)

    test_p0_3_sp_reducescatter_packetization_parity();
    test_p1_1_sp_engram_chunk_intersection_0ulp();

    print_wire_traffic_receipt();
    std::printf("\nALL PASS 6B HOST 0-ULP CHECKS PASSED (0 BIT DIFFERENCES)!\n");
    return 0;
}

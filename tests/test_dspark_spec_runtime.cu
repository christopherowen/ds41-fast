// ============================================================================
// tests/test_dspark_spec_runtime.cu — Live GB10 Verification of Strictly
//   Lossless Stock 3-Layer `DSpark` (`mtp.0/1/2`) Speculative Decoding &
//   Exact KV Rollback (`Ds41KvPool::truncate_slot`)
//
// Proves on live GB10 sm_121a hardware:
//   1. Exact `Ds41KvPool::truncate_slot` + SWA-128 ring wrap + L2 2:1 odd-token
//      carry restore across ALL accept lengths (a = 0, 1, 2, 3, 5) at BOTH
//      T = 0.0 and coupled Philox4x32 Gumbel-Max T = 0.8 (100% BIT-IDENTICAL).
//   2. Live Stock 3-Layer `DSpark` (`mtp.0/1/2` + `main_proj` 15360->5120 +
//      bidirectional DSparkAttention + 128-expert top-3 MXFP4 MoE + Markov head)
//      produces 100% BIT-IDENTICAL token sequences to target-only at K=3 & K=5.
//   3. Full `libds41_fast.so` C ABI (`dlopen`) E2E with `DS41_SPEC_K=0` vs
//      `DS41_SPEC_K=3` vs `DS41_SPEC_K=5` (single & concurrent B=2 requests),
//      verifying 100% identical outputs & real multi-token `metrics` counters.
// ============================================================================

#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_pack.h"
#include "ds41_sampler.hpp"
#include "ds41_tp4_runtime.hpp"
#include "ds41_vmm_loader.hpp"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define REQ_CHECK(cond, msg)                                                                  \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        size_t i = 0;
        if (buflen > 0) {
            while (i < len && buflen < 64) buf[buflen++] = data[i++];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
        while (i + 64 <= len) { transform(data + i); bitlen += 512; i += 64; }
        while (i < len) buf[buflen++] = data[i++];
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) / a * a;
}

struct PackTensorSpec {
    std::string name;
    uint32_t dtype;
    uint32_t section;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

// Builds a real SHA-256 verified 3-layer (`L0` SWA, `L1` SWA, `L2` CSA2 2:1 compressed KV + indexer!)
// + FULL Stock 3-Layer `DSpark` (`mtp.0, mtp.1, mtp.2`) `.ds41` pack!
void build_synthetic_3layer_plus_dspark_pack(
    const std::string& out_pack_path,
    bool align_dspark_with_target
) {
    const int H = ds41::kHiddenSize;      // 5120
    const int V = 256;                    // compact vocab for fast test
    const int H_local = ds41::kNumHeads;  // 64 (TP1)
    const int o_groups = ds41::kOGroups;  // 8
    const int I_rank = 64;                // valid multiple of 32 for MXFP4 MoE
    const int I_shared = 64;              // valid multiple of 32 for FP8 shared expert
    const int D_mk = 64;                  // Markov head rank

    std::vector<PackTensorSpec> specs;

    auto add_bf16 = [&](const std::string& name, uint32_t sec, std::vector<uint64_t> sh,
                        float fill_val, int pattern_seed = 0) {
        size_t n = 1;
        for (uint64_t d : sh) n *= static_cast<size_t>(d);
        std::vector<uint8_t> buf(n * 2);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        if (pattern_seed == 0) {
            uint16_t bv = f32_to_bf16(fill_val);
            for (size_t i = 0; i < n; ++i) p[i] = bv;
        } else {
            const size_t cols = (sh.size() >= 2) ? static_cast<size_t>(sh[1]) : 1u;
            const size_t rows = n / cols;
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    float s = std::sin(static_cast<float>((r + 1) * 13 + (c % 37) * 7 + pattern_seed));
                    p[r * cols + c] = f32_to_bf16(fill_val * s);
                }
            }
        }
        specs.push_back({name, ds41::pack::DTYPE_BF16, sec, std::move(sh), std::move(buf)});
    };

    auto add_f32 = [&](const std::string& name, uint32_t sec, std::vector<uint64_t> sh, float fill_val) {
        size_t n = 1;
        for (uint64_t d : sh) n *= static_cast<size_t>(d);
        std::vector<uint8_t> buf(n * 4);
        auto* p = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < n; ++i) p[i] = fill_val;
        specs.push_back({name, ds41::pack::DTYPE_F32, sec, std::move(sh), std::move(buf)});
    };

    auto add_fp8 = [&](const std::string& name_base, uint32_t sec, int rows, int cols, uint8_t wbyte, uint8_t sbyte) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols, wbyte);
        std::vector<uint8_t> s(static_cast<size_t>(rows / 32) * (cols / 32), sbyte);
        specs.push_back({name_base + ".weight", ds41::pack::DTYPE_F8_E4M3, sec,
                         {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)}, std::move(w)});
        specs.push_back({name_base + ".scale", ds41::pack::DTYPE_F8_E8M0, sec,
                         {static_cast<uint64_t>(rows / 32), static_cast<uint64_t>(cols / 32)}, std::move(s)});
    };

    // Global embed / norm / head (rich non-uniform rows so KV changes measurably change sampled tokens!)
    add_bf16("embed.weight", ds41::pack::SEC_EMBED_HEAD, {static_cast<uint64_t>(V), static_cast<uint64_t>(H)}, 0.45f, 11);
    add_bf16("norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
    {
        std::vector<uint8_t> buf(static_cast<size_t>(V) * H * 2);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (int r = 0; r < V; ++r) {
            // Zero out EOS (1) row so logit(EOS) == 0 while non-EOS tokens have positive peak logits!
            if (r == ds41::kEosTokenId) {
                for (int c = 0; c < H; ++c) p[static_cast<size_t>(r) * H + c] = f32_to_bf16(0.0f);
                continue;
            }
            for (int c = 0; c < H; ++c) {
                float v = 0.25f * std::cos(static_cast<float>((r + 3) * 17 + (c % 64) * 5));
                if (r >= 20 && r < 40 && (c % 16) == (r % 16)) v += 0.25f;
                p[static_cast<size_t>(r) * H + c] = f32_to_bf16(v);
            }
        }
        specs.push_back({"head.weight", ds41::pack::DTYPE_BF16, ds41::pack::SEC_EMBED_HEAD,
                         {static_cast<uint64_t>(V), static_cast<uint64_t>(H)}, std::move(buf)});
    }

    // 3 main layers: L0 (SWA), L1 (SWA), L2 (CSA2 2:1 compressed KV + odd-token carry + sparse indexer!)
    std::vector<uint8_t> ew1(static_cast<size_t>(I_rank) * (H / 2), 0x22u);
    std::vector<uint8_t> es1(static_cast<size_t>(I_rank) * (H / 32), 123u);
    std::vector<uint8_t> ew2(static_cast<size_t>(H) * (I_rank / 2), 0x22u);
    std::vector<uint8_t> es2(static_cast<size_t>(H) * (I_rank / 32), 123u);

    for (int L = 0; L < 3; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".";
        add_bf16(p + "hc_attn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f, 20 + L);
        add_f32(p + "hc_attn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_attn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "hc_ffn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f, 30 + L);
        add_f32(p + "hc_ffn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_ffn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "attn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
        add_bf16(p + "ffn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);

        const std::string ap = p + "attn.";
        add_fp8(ap + "wq_a", ds41::pack::SEC_DENSE_ATTN, ds41::kQLoraRank, H, 0x38u, 122u);
        add_bf16(ap + "q_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kQLoraRank)}, 1.0f);
        add_fp8(ap + "wq_b", ds41::pack::SEC_DENSE_ATTN, H_local * ds41::kHeadDim, ds41::kQLoraRank, 0x38u, 122u);
        add_fp8(ap + "wkv", ds41::pack::SEC_DENSE_ATTN, ds41::kHeadDim, H, 0x38u, 122u);
        add_bf16(ap + "kv_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim)}, 1.0f);
        add_f32(ap + "attn_sink", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(H_local)}, 0.0f);
        add_fp8(ap + "wo_a", ds41::pack::SEC_DENSE_ATTN, o_groups * ds41::kOLoraRank, 4096, 0x38u, 122u);
        add_fp8(ap + "wo_b", ds41::pack::SEC_DENSE_ATTN, H, o_groups * ds41::kOLoraRank, 0x38u, 122u);

        // L == 2: full CSA2 2:1 compressor + sparse indexer!
        if (L == 2) {
            add_bf16(ap + "compressor.wkv.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim), static_cast<uint64_t>(H)}, 0.04f, 41);
            add_bf16(ap + "compressor.norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim)}, 1.0f);
            add_bf16(ap + "compressor.wgate.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim), static_cast<uint64_t>(H)}, 0.02f, 42);
            add_bf16(ap + "indexer.wk.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kIndexHeadDim), static_cast<uint64_t>(ds41::kHeadDim)}, 0.05f, 43);
            add_bf16(ap + "indexer.k_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kIndexHeadDim)}, 1.0f);
            add_fp8(ap + "indexer.wq_b", ds41::pack::SEC_DENSE_ATTN, ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, 0x38u, 122u);
            add_bf16(ap + "indexer.weights_proj.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kIndexHeads), static_cast<uint64_t>(H)}, 0.05f, 44);
        }

        const std::string fp = p + "ffn.";
        add_bf16(fp + "gate.weight", ds41::pack::SEC_MOE_EXPERTS, {static_cast<uint64_t>(ds41::kNumRoutedExperts), static_cast<uint64_t>(H)}, 0.02f, 50 + L);
        add_f32(fp + "gate.bias", ds41::pack::SEC_MOE_EXPERTS, {static_cast<uint64_t>(ds41::kNumRoutedExperts)}, 0.0f);
        add_fp8(fp + "shared_experts.w1", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 122u);
        add_fp8(fp + "shared_experts.w3", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 122u);
        add_fp8(fp + "shared_experts.w2", ds41::pack::SEC_SHARED_FFN, H, I_shared, 0x38u, 122u);

        for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
            const std::string ep = fp + "experts." + std::to_string(e) + ".";
            specs.push_back({ep + "w1.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w1.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w3.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w3.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w2.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 2)}, ew2});
            specs.push_back({ep + "w2.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 32)}, es2});
        }
    }

    // Stock 3-Layer DSpark (`mtp.0, mtp.1, mtp.2`) matching official 1214 tensor names!
    add_fp8("mtp.0.main_proj", ds41::pack::SEC_DENSE_ATTN, H, 3 * H, 0x38u, 121u);
    add_bf16("mtp.0.main_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);

    for (int m = 0; m < ds41::kDsparkLayers; ++m) {
        const std::string p = "mtp." + std::to_string(m) + ".";
        add_bf16(p + "hc_attn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f, 70 + m);
        add_f32(p + "hc_attn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_attn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "hc_ffn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f, 80 + m);
        add_f32(p + "hc_ffn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_ffn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "attn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
        add_bf16(p + "ffn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);

        const std::string ap = p + "attn.";
        add_fp8(ap + "wq_a", ds41::pack::SEC_DENSE_ATTN, ds41::kQLoraRank, H, 0x38u, 122u);
        add_bf16(ap + "q_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kQLoraRank)}, 1.0f);
        add_fp8(ap + "wq_b", ds41::pack::SEC_DENSE_ATTN, H_local * ds41::kHeadDim, ds41::kQLoraRank, 0x38u, 122u);
        add_fp8(ap + "wkv", ds41::pack::SEC_DENSE_ATTN, ds41::kHeadDim, H, 0x38u, 122u);
        add_bf16(ap + "kv_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim)}, 1.0f);
        add_f32(ap + "attn_sink", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(H_local)}, 0.0f);
        add_fp8(ap + "wo_a", ds41::pack::SEC_DENSE_ATTN, o_groups * ds41::kOLoraRank, 4096, 0x38u, 122u);
        add_fp8(ap + "wo_b", ds41::pack::SEC_DENSE_ATTN, H, o_groups * ds41::kOLoraRank, 0x38u, 122u);

        const std::string fp = p + "ffn.";
        add_bf16(fp + "gate.weight", ds41::pack::SEC_MOE_EXPERTS,
                 {static_cast<uint64_t>(ds41::kDsparkRoutedExperts), static_cast<uint64_t>(H)}, 0.02f, 90 + m);
        add_f32(fp + "gate.bias", ds41::pack::SEC_MOE_EXPERTS, {static_cast<uint64_t>(ds41::kDsparkRoutedExperts)}, 0.0f);
        add_fp8(fp + "shared_experts.w1", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 122u);
        add_fp8(fp + "shared_experts.w3", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 122u);
        add_fp8(fp + "shared_experts.w2", ds41::pack::SEC_SHARED_FFN, H, I_shared, 0x38u, 122u);

        for (int e = 0; e < ds41::kDsparkRoutedExperts; ++e) {
            const std::string ep = fp + "experts." + std::to_string(e) + ".";
            specs.push_back({ep + "w1.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w1.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w3.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w3.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w2.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 2)}, ew2});
            specs.push_back({ep + "w2.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 32)}, es2});
        }
    }

    add_bf16("mtp.2.norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
    // Small Markov head (zero-ish when align_dspark_with_target so base_logits closely track target!)
    add_bf16("mtp.2.markov_head.embed.weight", ds41::pack::SEC_EMBED_HEAD,
             {static_cast<uint64_t>(V), static_cast<uint64_t>(D_mk)},
             align_dspark_with_target ? 0.01f : 0.35f, 101);
    add_bf16("mtp.2.markov_head.head.weight", ds41::pack::SEC_EMBED_HEAD,
             {static_cast<uint64_t>(V), static_cast<uint64_t>(D_mk)},
             align_dspark_with_target ? 0.01f : 0.35f, 102);

    // Serialize aligned .ds41 file
    const uint64_t table_off = sizeof(ds41::pack::PackHeader);
    const uint64_t table_bytes = specs.size() * sizeof(ds41::pack::TensorEntry);
    const uint64_t data_off = align_up(table_off + table_bytes, ds41::pack::kPackAlign);

    std::vector<ds41::pack::TensorEntry> entries(specs.size());
    uint64_t cur_off = data_off;
    for (size_t i = 0; i < specs.size(); ++i) {
        cur_off = align_up(cur_off, 256u);
        ds41::pack::TensorEntry te{};
        std::snprintf(te.name, sizeof(te.name), "%s", specs[i].name.c_str());
        te.dtype = specs[i].dtype;
        te.section = specs[i].section;
        te.ndim = static_cast<uint32_t>(specs[i].shape.size());
        te.flags = 0u;
        for (size_t d = 0; d < specs[i].shape.size() && d < 4; ++d) te.shape[d] = specs[i].shape[d];
        te.data_offset = cur_off;
        te.data_nbytes = specs[i].data.size();
        te.logical_nbytes = specs[i].data.size();
        Sha256 sh;
        sh.update(specs[i].data.data(), specs[i].data.size());
        sh.finish(te.sha256);
        entries[i] = te;
        cur_off += te.data_nbytes;
    }
    const uint64_t total_file_bytes = align_up(cur_off, ds41::pack::kPackAlign);

    ds41::pack::PackHeader hdr{};
    std::memcpy(hdr.magic, ds41::pack::kPackMagic, 8);
    hdr.version = ds41::pack::kPackVersion;
    hdr.rank = 0;
    hdr.world_size = 1;
    hdr.flags = ds41::pack::PACK_FLAG_ENGRAM_EXTERNAL;
    hdr.num_tensors = specs.size();
    hdr.table_offset = table_off;
    hdr.data_offset = data_off;
    hdr.total_file_bytes = total_file_bytes;
    for (int i = 0; i < 32; ++i) hdr.checkpoint_sha256[i] = static_cast<uint8_t>(0xD0 + i);

    std::ofstream fout(out_pack_path, std::ios::binary | std::ios::trunc);
    REQ_CHECK(fout.good(), "failed to open pack output file");
    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    fout.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(table_bytes));
    std::vector<char> zeros(65536, 0);
    auto write_pad = [&](uint64_t target) {
        uint64_t pos = static_cast<uint64_t>(fout.tellp());
        while (pos < target) {
            uint64_t step = std::min<uint64_t>(zeros.size(), target - pos);
            fout.write(zeros.data(), static_cast<std::streamsize>(step));
            pos += step;
        }
    };
    write_pad(data_off);
    for (size_t i = 0; i < specs.size(); ++i) {
        write_pad(entries[i].data_offset);
        fout.write(reinterpret_cast<const char*>(specs[i].data.data()),
                   static_cast<std::streamsize>(specs[i].data.size()));
    }
    write_pad(total_file_bytes);
    fout.close();
    REQ_CHECK(fout.good(), "failed to finalize pack file");
}

// Run target-only autoregressive generation directly via Ds41Tp4Runtime
std::vector<int32_t> run_target_only_direct(
    ds41::runtime::Ds41Tp4Runtime& rt,
    int slot_id,
    const std::vector<int32_t>& prompt,
    int num_gen,
    const ds41::SampleParams& sp
) {
    REQ_CHECK(rt.kv_pool().reset_slot(slot_id), "reset_slot failed");
    const int P = static_cast<int>(prompt.size());
    std::vector<int32_t> slots(static_cast<size_t>(P), slot_id);
    std::vector<int32_t> pos(static_cast<size_t>(P));
    std::vector<ds41::SampleParams> sps(static_cast<size_t>(P), sp);
    for (int i = 0; i < P; ++i) pos[static_cast<size_t>(i)] = i;

    ds41::runtime::ForwardOutput fout{};
    std::string err;
    REQ_CHECK(rt.forward_tokens(slots.data(), prompt.data(), pos.data(), P, sps.data(), &fout, nullptr, nullptr, &err),
              err.c_str());

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(num_gen));
    int32_t last_tok = fout.sampled[static_cast<size_t>(P - 1)].token_id;
    out.push_back(last_tok);
    int cur_pos = P;

    while (static_cast<int>(out.size()) < num_gen) {
        int32_t s1 = slot_id;
        int32_t t1 = last_tok;
        int32_t p1 = cur_pos;
        ds41::runtime::ForwardOutput step_out{};
        REQ_CHECK(rt.forward_tokens(&s1, &t1, &p1, 1, &sp, &step_out, nullptr, nullptr, &err), err.c_str());
        last_tok = step_out.sampled[0].token_id;
        out.push_back(last_tok);
        cur_pos++;
    }
    return out;
}

// Run controlled forced-accept-length verify test (a = 0, 1, 2, 3, 5) exercising SWA-128 wrap + L2 2:1 carry!
void test_forced_accept_patterns(
    ds41::runtime::Ds41Tp4Runtime& rt,
    const std::vector<int32_t>& prompt,
    const std::vector<int32_t>& golden,
    const ds41::SampleParams& sp,
    const char* label
) {
    const int slot_id = 0;
    const int P = static_cast<int>(prompt.size());
    const int num_gen = static_cast<int>(golden.size());
    REQ_CHECK(rt.kv_pool().reset_slot(slot_id), "reset_slot failed");

    std::vector<int32_t> slots(static_cast<size_t>(P), slot_id);
    std::vector<int32_t> pos(static_cast<size_t>(P));
    std::vector<ds41::SampleParams> sps(static_cast<size_t>(P), sp);
    for (int i = 0; i < P; ++i) pos[static_cast<size_t>(i)] = i;

    ds41::runtime::ForwardOutput fout{};
    std::string err;
    REQ_CHECK(rt.forward_tokens(slots.data(), prompt.data(), pos.data(), P, sps.data(), &fout, nullptr, nullptr, &err),
              err.c_str());

    std::vector<int32_t> got;
    got.push_back(fout.sampled[static_cast<size_t>(P - 1)].token_id);
    REQ_CHECK(got[0] == golden[0], "prefill first token mismatch");

    // Deliberately exercise a = 0 (odd base_pos), a = 1 (even base_pos, crosses 128!),
    // a = 2 (even base_pos), a = 3 (odd base_pos), a = 5 (full accept, odd base_pos), then a = 0!
    const int desired_accepts[] = {0, 1, 2, 3, 5, 0, 4};
    int pat_idx = 0;
    int cur_pos = P;
    const int K = 5;

    while (static_cast<int>(got.size()) < num_gen) {
        const int rem = num_gen - static_cast<int>(got.size());
        const int ks = std::min(K, std::max(0, rem - 1));
        if (ks == 0) {
            int32_t s1 = slot_id, t1 = got.back(), p1 = cur_pos;
            ds41::runtime::ForwardOutput so{};
            REQ_CHECK(rt.forward_tokens(&s1, &t1, &p1, 1, &sp, &so, nullptr, nullptr, &err), err.c_str());
            got.push_back(so.sampled[0].token_id);
            cur_pos++;
            break;
        }

        const int want_a = std::min(ks, desired_accepts[pat_idx % 7]);
        ++pat_idx;
        std::vector<int32_t> drafts(static_cast<size_t>(ks));
        const size_t base_g = got.size();
        for (int j = 0; j < ks; ++j) {
            int32_t true_tok = golden[base_g + static_cast<size_t>(j)];
            if (j < want_a) {
                drafts[static_cast<size_t>(j)] = true_tok;
            } else {
                // Force deliberate mismatch (distinct valid token ID!)
                drafts[static_cast<size_t>(j)] = (true_tok + 13) % 250 + 3;
            }
        }

        REQ_CHECK(rt.kv_pool().snapshot_slot_for_spec(slot_id, ks, rt.stream()), "snapshot_slot_for_spec failed");

        std::vector<int32_t> vs(static_cast<size_t>(ks + 1), slot_id);
        std::vector<int32_t> vt(static_cast<size_t>(ks + 1));
        std::vector<int32_t> vp(static_cast<size_t>(ks + 1));
        std::vector<ds41::SampleParams> vsp(static_cast<size_t>(ks + 1), sp);
        vt[0] = got.back();
        vp[0] = cur_pos;
        for (int j = 0; j < ks; ++j) {
            vt[static_cast<size_t>(j + 1)] = drafts[static_cast<size_t>(j)];
            vp[static_cast<size_t>(j + 1)] = cur_pos + 1 + j;
        }

        ds41::runtime::ForwardOutput vout{};
        REQ_CHECK(rt.forward_tokens(vs.data(), vt.data(), vp.data(), ks + 1, vsp.data(), &vout, nullptr, nullptr, &err),
                  err.c_str());

        int a = 0;
        while (a < ks && vout.sampled[static_cast<size_t>(a)].token_id == drafts[static_cast<size_t>(a)]) {
            ++a;
        }
        REQ_CHECK(a == want_a, "forced accept count did not match expected (indicates KV/carry drift!)");

        for (int j = 0; j <= a && static_cast<int>(got.size()) < num_gen; ++j) {
            got.push_back(vout.sampled[static_cast<size_t>(j)].token_id);
        }
        const int new_len = cur_pos + a + 1;
        REQ_CHECK(rt.commit_slot_tap_from_batch(slot_id, a, &err), err.c_str());
        REQ_CHECK(rt.kv_pool().truncate_slot(slot_id, new_len, rt.stream()), "truncate_slot failed");
        REQ_CHECK(rt.kv_pool().slot_seq_len(slot_id) == new_len, "slot_seq_len mismatch after truncate");
        REQ_CHECK(rt.kv_pool().slot_comp_len(slot_id, 0) == new_len / 2, "L2 2:1 comp_len mismatch after truncate");
        cur_pos = new_len;
    }

    REQ_CHECK(got == golden, "forced-accept token sequence diverged from target-only!");
    REQ_CHECK(rt.kv_pool().reset_slot(slot_id), "reset_slot failed");
    REQ_CHECK(rt.kv_pool().used_pages() == 0, "KV pages leaked after rollback + reset_slot");
    std::printf("[PASS] Forced-accept rollback stress (%s, prompt=%d crossing SWA-128 & L2 2:1 carry): %zu/%zu BIT-EXACT!\n",
                label, P, got.size(), golden.size());
}

// Run live Stock 3-Layer DSpark `draft_dspark_block` loop directly on Ds41Tp4Runtime
void test_live_dspark_direct(
    ds41::runtime::Ds41Tp4Runtime& rt,
    const std::vector<int32_t>& prompt,
    const std::vector<int32_t>& golden,
    int K,
    const ds41::SampleParams& sp,
    const char* label
) {
    const int slot_id = 0;
    const int P = static_cast<int>(prompt.size());
    const int num_gen = static_cast<int>(golden.size());
    REQ_CHECK(rt.kv_pool().reset_slot(slot_id), "reset_slot failed");

    std::vector<int32_t> slots(static_cast<size_t>(P), slot_id);
    std::vector<int32_t> pos(static_cast<size_t>(P));
    std::vector<ds41::SampleParams> sps(static_cast<size_t>(P), sp);
    for (int i = 0; i < P; ++i) pos[static_cast<size_t>(i)] = i;

    ds41::runtime::ForwardOutput fout{};
    std::string err;
    REQ_CHECK(rt.forward_tokens(slots.data(), prompt.data(), pos.data(), P, sps.data(), &fout, nullptr, nullptr, &err),
              err.c_str());

    std::vector<int32_t> got;
    got.push_back(fout.sampled[static_cast<size_t>(P - 1)].token_id);
    int cur_pos = P;
    int total_steps = 0;
    int total_drafts = 0;
    int total_accepted = 0;

    while (static_cast<int>(got.size()) < num_gen) {
        const int rem = num_gen - static_cast<int>(got.size());
        const int ks = std::min(K, std::max(0, rem - 1));
        if (ks == 0) {
            int32_t s1 = slot_id, t1 = got.back(), p1 = cur_pos;
            ds41::runtime::ForwardOutput so{};
            REQ_CHECK(rt.forward_tokens(&s1, &t1, &p1, 1, &sp, &so, nullptr, nullptr, &err), err.c_str());
            got.push_back(so.sampled[0].token_id);
            cur_pos++;
            total_steps++;
            break;
        }

        std::vector<int32_t> drafts(static_cast<size_t>(ks), 0);
        int32_t sid = slot_id;
        int32_t in_tok = got.back();
        int32_t anchor_p = cur_pos - 1;
        REQ_CHECK(rt.draft_dspark_block(&sid, &in_tok, &anchor_p, 1, ks, &sp, 1.0, drafts.data(), &err), err.c_str());
        REQ_CHECK(rt.kv_pool().snapshot_slot_for_spec(slot_id, ks, rt.stream()), "snapshot failed");

        std::vector<int32_t> vs(static_cast<size_t>(ks + 1), slot_id);
        std::vector<int32_t> vt(static_cast<size_t>(ks + 1));
        std::vector<int32_t> vp(static_cast<size_t>(ks + 1));
        std::vector<ds41::SampleParams> vsp(static_cast<size_t>(ks + 1), sp);
        vt[0] = in_tok;
        vp[0] = cur_pos;
        for (int j = 0; j < ks; ++j) {
            vt[static_cast<size_t>(j + 1)] = drafts[static_cast<size_t>(j)];
            vp[static_cast<size_t>(j + 1)] = cur_pos + 1 + j;
        }
        ds41::runtime::ForwardOutput vout{};
        REQ_CHECK(rt.forward_tokens(vs.data(), vt.data(), vp.data(), ks + 1, vsp.data(), &vout, nullptr, nullptr, &err),
                  err.c_str());

        int a = 0;
        while (a < ks && vout.sampled[static_cast<size_t>(a)].token_id == drafts[static_cast<size_t>(a)]) ++a;
        for (int j = 0; j <= a && static_cast<int>(got.size()) < num_gen; ++j) {
            got.push_back(vout.sampled[static_cast<size_t>(j)].token_id);
        }
        const int new_len = cur_pos + a + 1;
        REQ_CHECK(rt.commit_slot_tap_from_batch(slot_id, a, &err), err.c_str());
        REQ_CHECK(rt.kv_pool().truncate_slot(slot_id, new_len, rt.stream()), "truncate failed");
        cur_pos = new_len;
        total_steps++;
        total_drafts += ks;
        total_accepted += a;
    }

    REQ_CHECK(got == golden, "live DSpark draft+verify token sequence diverged from target-only!");
    REQ_CHECK(rt.kv_pool().reset_slot(slot_id), "reset_slot failed");
    REQ_CHECK(rt.kv_pool().used_pages() == 0, "KV pages leaked");
    std::printf("[PASS] Live 3L DSpark direct (%s, K=%d): %zu/%zu BIT-EXACT (steps=%d, accepted_drafts=%d/%d)!\n",
                label, K, got.size(), golden.size(), total_steps, total_accepted, total_drafts);
}

// Run full C ABI `libds41_fast.so` dlopen E2E with specified DS41_SPEC_K env var
struct EngineRunResult {
    std::vector<int32_t> r1;
    std::vector<int32_t> r2;
    ds41_metrics_t metrics{};
};

EngineRunResult run_so_engine_e2e(
    const std::string& so_path,
    const std::string& pack_path,
    int spec_k,
    const std::vector<int32_t>& prompt1,
    const std::vector<int32_t>& prompt2,
    int max_tokens,
    float temp1,
    float temp2
) {
    if (spec_k > 0) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%d", spec_k);
        setenv("DS41_SPEC_K", buf, 1);
    } else {
        setenv("DS41_SPEC_K", "0", 1);
    }

    void* h = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    REQ_CHECK(h != nullptr, dlerror());

    auto fn_create  = reinterpret_cast<decltype(&ds41_engine_create)>(dlsym(h, "ds41_engine_create"));
    auto fn_destroy = reinterpret_cast<decltype(&ds41_engine_destroy)>(dlsym(h, "ds41_engine_destroy"));
    auto fn_submit  = reinterpret_cast<decltype(&ds41_engine_submit)>(dlsym(h, "ds41_engine_submit"));
    auto fn_step    = reinterpret_cast<decltype(&ds41_engine_step)>(dlsym(h, "ds41_engine_step"));
    auto fn_health  = reinterpret_cast<decltype(&ds41_engine_health_generate)>(dlsym(h, "ds41_engine_health_generate"));
    auto fn_metrics = reinterpret_cast<decltype(&ds41_engine_metrics)>(dlsym(h, "ds41_engine_metrics"));
    REQ_CHECK(fn_create && fn_destroy && fn_submit && fn_step && fn_health && fn_metrics, "dlsym failed");

    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.rank = 0;
    cfg.world_size = 1;
    cfg.max_slots = 8;
    cfg.max_model_len = 2048;
    cfg.kv_pool_tokens = 8192;
    cfg.pack_path = pack_path.c_str();

    ds41_engine_t* eng = nullptr;
    REQ_CHECK(fn_create(&cfg, &eng) == DS41_OK && eng != nullptr, "ds41_engine_create failed");
    REQ_CHECK(fn_health(eng, 5000) == DS41_OK, "health_generate failed");

    ds41_req_params_t p1{1001, 42, temp1, 1.0f, 0, max_tokens, 50, 0};
    REQ_CHECK(fn_submit(eng, &p1, prompt1.data(), prompt1.size()) == DS41_OK, "submit r1 failed");
    bool use_r2 = !prompt2.empty();
    if (use_r2) {
        ds41_req_params_t p2{1002, 777, temp2, 1.0f, 0, max_tokens, 50, 0};
        REQ_CHECK(fn_submit(eng, &p2, prompt2.data(), prompt2.size()) == DS41_OK, "submit r2 failed");
    }

    EngineRunResult res{};
    bool d1 = false, d2 = !use_r2;
    ds41_step_token_t out[64];
    for (int iter = 0; iter < max_tokens * 4 + 16 && !(d1 && d2); ++iter) {
        size_t n = 0;
        REQ_CHECK(fn_step(eng, out, 64, &n) == DS41_OK, "ds41_engine_step failed");
        for (size_t i = 0; i < n; ++i) {
            if (out[i].request_id == 1001) {
                res.r1.push_back(out[i].token_id);
                if (out[i].is_finished) d1 = true;
            } else if (out[i].request_id == 1002) {
                res.r2.push_back(out[i].token_id);
                if (out[i].is_finished) d2 = true;
            }
        }
    }
    REQ_CHECK(d1 && d2, "requests did not finish");
    REQ_CHECK(fn_metrics(eng, &res.metrics) == DS41_OK, "metrics failed");
    REQ_CHECK(res.metrics.active_slots == 0, "active_slots not drained");

    fn_destroy(eng);
    dlclose(h);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    const std::string so_path = (argc >= 2) ? argv[1] : "./build/libds41_fast.so";
    const std::string work_dir = (argc >= 3) ? argv[2] : "/tmp/ds41_dspark_spec_test";
    ::mkdir(work_dir.c_str(), 0755);

    const std::string pack_path = work_dir + "/rank0_3l_dspark.ds41";
    std::printf("[INFO] Building 3-layer (L0/L1 SWA + L2 CSA2 2:1) + Stock 3L DSpark pack: %s\n",
                pack_path.c_str());
    build_synthetic_3layer_plus_dspark_pack(pack_path, /*align_dspark_with_target=*/true);

    // 1. Load pack & verify Ds41ModelWeights binds both 3 main layers AND 3 DSpark mtp layers!
    ds41::pack::PackVmmLoader loader;
    REQ_CHECK(loader.load_file(pack_path, true), "PackVmmLoader::load_file failed");

    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    REQ_CHECK(weights.bind_from_pack(loader, 0, 1, /*require_all_40=*/false, &err), err.c_str());
    REQ_CHECK(weights.num_bound_layers() == 3, "expected 3 main layers");
    REQ_CHECK(weights.has_dspark(), "expected DSpark mtp.0/1/2 bound");
    REQ_CHECK(weights.dspark().num_layers == 3, "expected 3 DSpark layers");
    REQ_CHECK(weights.dspark().num_taps == 3, "expected 3 target taps (15360 -> 5120)");
    REQ_CHECK(weights.dspark().num_routed_experts == ds41::kDsparkRoutedExperts, "expected 128 DSpark experts");
    std::printf("[PASS] Ds41ModelWeights bound 3 main layers + 3L DSpark (taps=%d, experts=%d, topk=%d)\n",
                weights.dspark().num_taps, weights.dspark().num_routed_experts, weights.dspark().topk);

    ds41::runtime::Ds41Tp4Runtime rt;
    ds41::runtime::ForwardConfig fcfg{};
    fcfg.max_slots = 4;
    fcfg.kv_pool_tokens = 4096;
    fcfg.max_batch_tokens = 256;
    fcfg.max_model_len = 1024;
    fcfg.start_layer = 0;
    fcfg.end_layer = 3;
    REQ_CHECK(rt.init(&weights, fcfg, {}, {}, &err), err.c_str());
    REQ_CHECK(rt.has_dspark(), "runtime.has_dspark() must be true");

    // Prompt of length 125 so decode positions [125..144] cross BOTH:
    //   - odd/even L2 2:1 compressor carry transitions
    //   - SWA-128 ring buffer wrap at pos = 128!
    std::vector<int32_t> prompt_125(125);
    for (int i = 0; i < 125; ++i) prompt_125[static_cast<size_t>(i)] = (i * 19 + 7) % 240 + 4;

    const int num_gen = 20;
    const ds41::SampleParams sp_t0{0ULL, 0.0f, 1.0f, 0};
    const ds41::SampleParams sp_t08{1337ULL, 0.8f, 1.0f, 0};

    const std::vector<int32_t> golden_t0  = run_target_only_direct(rt, 0, prompt_125, num_gen, sp_t0);
    const std::vector<int32_t> golden_t08 = run_target_only_direct(rt, 0, prompt_125, num_gen, sp_t08);

    // 2. Forced-accept rollback stress (exercises a=0,1,2,3,5 across SWA-128 wrap & L2 2:1 carry!)
    test_forced_accept_patterns(rt, prompt_125, golden_t0, sp_t0, "T=0.0 greedy");
    test_forced_accept_patterns(rt, prompt_125, golden_t08, sp_t08, "T=0.8 coupled-Philox");

    // 3. Live Stock 3L DSpark draft + lossless verify direct on runtime (K=5 and K=3)
    test_live_dspark_direct(rt, prompt_125, golden_t0, 5, sp_t0, "T=0.0 greedy");
    test_live_dspark_direct(rt, prompt_125, golden_t0, 3, sp_t0, "T=0.0 greedy");
    test_live_dspark_direct(rt, prompt_125, golden_t08, 5, sp_t08, "T=0.8 coupled-Philox");

    rt.destroy();
    weights.release();

    // 4. Full `libds41_fast.so` C ABI E2E: DS41_SPEC_K=0 vs DS41_SPEC_K=5 vs DS41_SPEC_K=3
    std::vector<int32_t> empty_p;
    const int e2e_gen = 18;
    const EngineRunResult r_k0 = run_so_engine_e2e(so_path, pack_path, 0, prompt_125, empty_p, e2e_gen, 0.0f, 0.0f);
    const EngineRunResult r_k5 = run_so_engine_e2e(so_path, pack_path, 5, prompt_125, empty_p, e2e_gen, 0.0f, 0.0f);
    const EngineRunResult r_k3 = run_so_engine_e2e(so_path, pack_path, 3, prompt_125, empty_p, e2e_gen, 0.0f, 0.0f);

    REQ_CHECK(r_k0.r1.size() >= 10, "k0 generated unexpectedly few tokens");
    REQ_CHECK(r_k5.r1 == r_k0.r1, "DS41_SPEC_K=5 diverged from DS41_SPEC_K=0 at T=0.0!");
    REQ_CHECK(r_k3.r1 == r_k0.r1, "DS41_SPEC_K=3 diverged from DS41_SPEC_K=0 at T=0.0!");
    REQ_CHECK(r_k5.metrics.emitted_tokens_total == static_cast<uint64_t>(r_k0.r1.size()),
              "DS41_SPEC_K=5 emitted_tokens_total mismatch");
    REQ_CHECK(r_k5.metrics.accepted_tokens_total < r_k5.metrics.emitted_tokens_total,
              "DS41_SPEC_K=5 accepted_tokens_total must exclude target bonus/correction tokens");
    REQ_CHECK(r_k5.metrics.draft_tokens_total > r_k0.metrics.draft_tokens_total,
              "DS41_SPEC_K=5 draft_tokens_total did not reflect K=5 drafts");
    std::printf("[PASS] C ABI E2E T=0.0 (B=1, prompt=125, gen=%zu): K=0 == K=3 == K=5 (100%% BIT-EXACT)! "
                "K=5 metrics: steps=%llu, accepted=%llu, draft=%llu (tok/step=%.2f)\n",
                r_k0.r1.size(),
                static_cast<unsigned long long>(r_k5.metrics.steps_total),
                static_cast<unsigned long long>(r_k5.metrics.accepted_tokens_total),
                static_cast<unsigned long long>(r_k5.metrics.draft_tokens_total),
                static_cast<double>(r_k5.metrics.accepted_tokens_total) /
                    std::max<double>(1.0, static_cast<double>(r_k5.metrics.steps_total)));

    // 5. C ABI E2E at T=0.8 coupled Philox4x32 (B=1)
    const EngineRunResult r_t08_k0 = run_so_engine_e2e(so_path, pack_path, 0, prompt_125, empty_p, e2e_gen, 0.8f, 0.0f);
    const EngineRunResult r_t08_k5 = run_so_engine_e2e(so_path, pack_path, 5, prompt_125, empty_p, e2e_gen, 0.8f, 0.0f);
    REQ_CHECK(r_t08_k5.r1 == r_t08_k0.r1, "DS41_SPEC_K=5 diverged from DS41_SPEC_K=0 at T=0.8 coupled Philox!");
    std::printf("[PASS] C ABI E2E T=0.8 coupled Philox (B=1): K=0 == K=5 (100%% BIT-EXACT)!\n");

    // 6. C ABI Concurrent B=2 E2E (mixed T=0.0 & T=0.8)
    std::vector<int32_t> prompt_b2(33);
    for (int i = 0; i < 33; ++i) prompt_b2[static_cast<size_t>(i)] = (i * 11 + 29) % 240 + 4;
    const EngineRunResult b2_k0 = run_so_engine_e2e(so_path, pack_path, 0, prompt_125, prompt_b2, 12, 0.0f, 0.8f);
    const EngineRunResult b2_k5 = run_so_engine_e2e(so_path, pack_path, 5, prompt_125, prompt_b2, 12, 0.0f, 0.8f);
    REQ_CHECK(b2_k5.r1.size() == 12 && b2_k5.r2.size() == 12, "B=2 output lengths wrong");
    REQ_CHECK(b2_k5.r1 == b2_k0.r1, "B=2 req1 T=0.0 diverged between K=0 and K=5!");
    REQ_CHECK(b2_k5.r2 == b2_k0.r2, "B=2 req2 T=0.8 diverged between K=0 and K=5!");
    std::printf("[PASS] C ABI Concurrent B=2 E2E (T=0.0 + T=0.8): K=0 == K=5 (100%% BIT-EXACT)! "
                "K=5 metrics: steps=%llu, accepted=%llu, draft=%llu\n",
                static_cast<unsigned long long>(b2_k5.metrics.steps_total),
                static_cast<unsigned long long>(b2_k5.metrics.accepted_tokens_total),
                static_cast<unsigned long long>(b2_k5.metrics.draft_tokens_total));

    std::printf("\n[ALL PASS] Strictly Lossless Stock 3-Layer DSpark Speculative Decoding VERIFIED!\n");
    return 0;
}

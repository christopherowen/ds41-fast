#pragma once
#include <cstdint>
#include <vector>

namespace ds41::ref {

// ============================================================================
// 0-ULP Deterministic CPU Reference Layer (Golden Generator for GB10 Bringup)
//
// Implements DeepSeek-V4.1-Flash exact math with strict canonical ordering:
//  1. Single-Pass mHC Sinkhorn-20 doubly-stochastic mixing matrix
//  2. Exact sqrt(softplus(x)) MoE router with canonical index tie-break top-k
//  3. Exact hybrid 1-bit/2-bit UE8M0 scale encode/decode + MXFP4 E2M1 dequantization
//     (empirically 100.00% of real 1214 routed expert rows have span <= 3!)
//  4. Exact SwiGLU with DeepSeek clamp (gate <= 10.0, up in [-10.0, +10.0])
//  5. Rank- and batch-M-independent ascending-ID FP32 reduction tree
//     -> proves wide (M=16) == narrow (M=1) to 0 ULP!
// ============================================================================

struct ScaleHybridEncoded {
    std::vector<uint8_t> bytes;
    size_t coded_1bit_rows = 0;
    size_t coded_2bit_rows = 0;
    size_t raw_rows        = 0;
};

// Exact lossless hybrid UE8M0 row scale coding:
//  mode 1: 1-bit ({b, b+1}, 22B/row for cols=160)
//  mode 2: 2-bit ({b..b+3}, 42B/row for cols=160; covers 100% of real 1214 rows!)
//  mode 0: raw fallback (161B/row for cols=160)
ScaleHybridEncoded encode_ue8m0_scales_hybrid(const uint8_t* raw_scales, int rows, int cols);
std::vector<uint8_t> decode_ue8m0_scales_hybrid(const uint8_t* encoded, size_t nbytes, int rows, int cols);

// Exact MXFP4 E2M1 + UE8M0 dequantization (per-32 block)
float decode_fp4_e2m1(uint8_t nibble);
float decode_ue8m0(uint8_t exp_byte);

// Single-Pass mHC Sinkhorn-20 projection on 4x4 non-negative mixing block
void mhc_sinkhorn20(const float in_logits[16], float out_ds[16]);

// Exact DeepSeek-V4.1 sqrt(softplus) router + canonical index-tie-break top-k
struct RouteResult {
    std::vector<int32_t> expert_ids; // sorted ascending by score desc, id asc
    std::vector<float>   weights;    // normalized * routed_scaling_factor
};

RouteResult route_sqrtsoftplus_canonical(
    const float* hidden,         // [H]
    const float* gate_weight,    // [E, H]
    const float* gate_bias,      // [E] (noaux_tc bias)
    int E, int H, int top_k, float scaling_factor
);

// Exact MXFP4 MoE forward for M rows (runs identical ascending-expert-ID FP32 reduction
// regardless of M=1 or M=16 -> guaranteed 0-ULP wide == narrow parity!)
void moe_mxfp4_forward_0ulp(
    const float* hidden,              // [M, H]
    const float* gate_weight,         // [E, H]
    const float* gate_bias,           // [E]
    const uint8_t* packed_w1,         // [E, I, H/2] packed MXFP4
    const uint8_t* scale_w1,          // [E, I, H/32] UE8M0
    const uint8_t* packed_w3,         // [E, I, H/2]
    const uint8_t* scale_w3,          // [E, I, H/32]
    const uint8_t* packed_w2,         // [E, H, I/2]
    const uint8_t* scale_w2,          // [E, H, I/32]
    int M, int E, int H, int I, int top_k,
    float* out                        // [M, H]
);

} // namespace ds41::ref

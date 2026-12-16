#pragma once
// Included inside the runtime kernel namespace. The gathered variant
// changes only BF16 source addresses, preserving the block-32 conversion.
// Vectorized Block-32 MXFP8 Activation Quantizer (8 threads/block-32: 8B uint2 load -> 4B uint32 store!)
template <bool Gather>
__global__ void rt_act_quant_mxfp8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    uint8_t* __restrict__ x_fp8,         // [M, K]
    uint8_t* __restrict__ x_scale,       // [M, K/32]
    int M, int K, const int32_t* __restrict__ rows
) {
    const int k_blocks = K >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 3)
                         + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7; // 0..7 (4 elems each = 32 elems!)
    if (blk_global >= M * k_blocks) return;

    const int m = blk_global / k_blocks;
    const int kb = blk_global - m * k_blocks;
    const int col = kb * 32 + sub * 4;
    const int src = Gather ? rows[m] : m;
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(src) * K + col));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
    const float inv_s = dev_ue8m0_to_inv_float(s);
    const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
    const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
    const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
    const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * K + col) =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) {
        x_scale[static_cast<size_t>(m) * k_blocks + kb] = s;
    }
}

inline void launch_act_quant_mxfp8(
    const __nv_bfloat16* d_x, uint8_t* d_fp8, uint8_t* d_sc, int M, int K, cudaStream_t stream
) {
    const int total_blks = M * (K >> 5);
    rt_act_quant_mxfp8_bf16_kernel<false><<<(total_blks + 15) / 16, 128, 0, stream>>>(
        d_x, d_fp8, d_sc, M, K, nullptr);
}

// Gather persistent per-slot taps `[num_taps * 5120]` for `B` active decode slots (vectorized uint4!)
__global__ void rt_gather_slot_taps_kernel(
    const __nv_bfloat16* __restrict__ slot_taps, // [max_slots, tap_dim]
    const int32_t* __restrict__ slot_ids,        // [B]
    __nv_bfloat16* __restrict__ out_main_in,     // [B, tap_dim]
    int B, int tap_dim
) {
    const int b = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B) return;
    const int slot = slot_ids[b];
    if ((tap_dim & 7) == 0) {
        const int n8 = tap_dim >> 3;
        if (idx >= n8) return;
        const uint4* s4 = reinterpret_cast<const uint4*>(slot_taps + static_cast<size_t>(slot) * tap_dim);
        uint4* d4 = reinterpret_cast<uint4*>(out_main_in + static_cast<size_t>(b) * tap_dim);
        d4[idx] = __ldg(s4 + idx);
    } else {
        if (idx >= tap_dim) return;
        out_main_in[static_cast<size_t>(b) * tap_dim + idx] =
            slot_taps[static_cast<size_t>(slot) * tap_dim + idx];
    }
}

inline void launch_gather_quant_taps(
    const __nv_bfloat16* taps, const int32_t* rows, uint8_t* fp8, uint8_t* sc,
    int M, int K, cudaStream_t stream
) {
    const int blocks = M * (K >> 5);
    rt_act_quant_mxfp8_bf16_kernel<true><<<(blocks + 15) / 16, 128, 0, stream>>>(
        taps, fp8, sc, M, K, rows);
}

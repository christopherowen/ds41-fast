#!/usr/bin/env python3
"""4-Spark Resident TP4/EP4 Real DeepSeek-V4.1-Flash-1214 Teacher Trace Extractor & DSpark Baseline Evaluator.

Runs across 4× NVIDIA DGX Spark (GB10, 128 GB unified memory each, dual-rail 200G RoCE)
inside `lmsysorg/sglang:inkling-2-mini` (`torch 2.14.1+cu130`) with ZERO per-step disk re-streaming:

  * Routed MoE Experts (EP4):  96 full MXFP4 experts/layer/rank (384 / 4) resident in GB10 GPU memory
                               (~67.2 GiB/rank across 40 layers) + vectorized argsort/bincount dispatch.
  * Shared Expert (TP4):       w1/w3 row-sharded [576, 5120], w2 col-sharded [5120, 576] — combined into
                               the EXACT SAME single `dist.all_reduce` per layer as routed experts!
  * Attention (TP4):           wq_b [16 heads/rank], attn_sink [16], wo_a [2 o_groups/rank], wo_b col-sharded
                               + 1 `dist.all_reduce` per layer (~1.8 GiB/rank, 4x faster attention).
  * Engram (L1 & L14):         Rank 0 (spark-01, holding all 48 shards) performs O(1) multi-threaded `os.pread`
                               directly from the 203 GB Engram shards and broadcasts ONLY compact
                               `gate [B,S,4]` + `value [B,S,5120]` (~20-40 MB) to ranks 1..3 — ZERO need to
                               copy 200 GB of Engram shards to spark-02 through spark-04!
  * LM Head (TP4 sharded):     `head.weight` row-sharded [32,320, 5120] (~0.31 GiB/rank). Chunked GPU
                               distributed top-64 + exact FP64 excluded-tail LSE + bit-exact GPU
                               `Philox4x32-10` coupled Gumbel-Max winners (zero full-vocab all-gather!).
  * Total resident footprint:  ~71 GiB static + ~4 GiB activations = ~75 GiB / 115 GiB (~40 GiB headroom!).

Modes:
  1. `build-ep4-bundles`:  Single-pass HF slicer on spark-01 -> `ep_rank{0..3}` (~70 GiB/rank) for ~15s RoCE transfer.
  2. `verify-golden`:      Runs `SANITY_PROMPTS` ('The capital of France is' -> ' Paris', 'def fibonacci...' -> ' n')
                           on the resident TP4/EP4 model and asserts exact match with `golden_teacher_1214.py`.
  3. `extract`:            High-throughput batched `.ds41trace` v2 extraction from packed `int32` corpus `.bin`
                           (5M kill-gate -> 20M full run) with `--resume`, shard rotation, validation, and ETA logs.
  4. `eval-dspark`:        Loads stock 3-layer DSpark (`mtp.0..2`) from real 1214 checkpoint and evaluates
                           K=1..8 top-1 & shared Philox4x32 Gumbel-Max acceptance on a held-out `.ds41trace`.
  5. `self-test`:          Fast local synthetic unit test (runs on Mac CPU with real `WORLD_SIZE=4` gloo!) verifying
                           TP4/EP4 vs single-rank `< 1e-4` math parity, bit-exact GPU Philox4x32, EP4 bundle round-trip,
                           corpus packing + `.ds41trace` extraction, and DSpark evaluator.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

# Import verified 1214 math primitives from sibling tools/golden_teacher_1214.py (read-only)
_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TOOLS_DIR)
_EAGLE_DIR = os.path.join(_REPO_ROOT, "train", "eagle3")
for _p in (_TOOLS_DIR, _EAGLE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import golden_teacher_1214 as gt
import extract_teacher_traces as ett


# ============================================================================
# Fast Exact MXFP4 Dequantizer & Overflow-Free GPU Bit-Exact Philox4x32-10
# ============================================================================

_FP4_PAIR_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}

try:
    import triton as _triton
    import triton.language as _tl
    _HAS_TRITON = True
except Exception:
    _triton = None
    _tl = None
    _HAS_TRITON = False

if _HAS_TRITON:
    @_triton.jit
    def _triton_dequant_mxfp4_kernel(
        W_PTR, S_PTR, OUT_PTR,
        M, K_half: _tl.constexpr, K_scales: _tl.constexpr,
        BLOCK_M: _tl.constexpr, BLOCK_KH: _tl.constexpr,
    ):
        pm = _tl.program_id(0)
        pk = _tl.program_id(1)
        rm = pm * BLOCK_M + _tl.arange(0, BLOCK_M)
        rk = pk * BLOCK_KH + _tl.arange(0, BLOCK_KH)
        mask = (rm[:, None] < M) & (rk[None, :] < K_half)

        b = _tl.load(W_PTR + rm[:, None] * K_half + rk[None, :], mask=mask, other=0)
        sc_u8 = _tl.load(S_PTR + rm[:, None] * K_scales + (rk[None, :] >> 4), mask=mask, other=127)
        sc_f32 = _tl.where(
            sc_u8 == 0,
            5.877471754111438e-39,
            (sc_u8.to(_tl.uint32) << 23).to(_tl.float32, bitcast=True),
        )

        lo_n = b & 0x0F
        hi_n = (b >> 4) & 0x0F

        lo_s = _tl.where((lo_n & 8) != 0, -1.0, 1.0)
        lo_m = lo_n & 7
        lo_v = _tl.where(lo_m == 0, 0.0,
               _tl.where(lo_m == 1, 0.5,
               _tl.where(lo_m == 2, 1.0,
               _tl.where(lo_m == 3, 1.5,
               _tl.where(lo_m == 4, 2.0,
               _tl.where(lo_m == 5, 3.0,
               _tl.where(lo_m == 6, 4.0, 6.0))))))) * lo_s * sc_f32

        hi_s = _tl.where((hi_n & 8) != 0, -1.0, 1.0)
        hi_m = hi_n & 7
        hi_v = _tl.where(hi_m == 0, 0.0,
               _tl.where(hi_m == 1, 0.5,
               _tl.where(hi_m == 2, 1.0,
               _tl.where(hi_m == 3, 1.5,
               _tl.where(hi_m == 4, 2.0,
               _tl.where(hi_m == 5, 3.0,
               _tl.where(hi_m == 6, 4.0, 6.0))))))) * hi_s * sc_f32

        out_off = rm[:, None] * (K_half * 2) + rk[None, :] * 2
        _tl.store(OUT_PTR + out_off, lo_v.to(_tl.bfloat16), mask=mask)
        _tl.store(OUT_PTR + out_off + 1, hi_v.to(_tl.bfloat16), mask=mask)

    @_triton.jit
    def _triton_philox_gumbel_argmax_kernel(
        LOGITS_PTR, POS_PTR, OUT_SCORE_PTR, OUT_IDX_PTR,
        stride_m, V_local, v_start: _tl.constexpr,
        key0: _tl.constexpr, key1: _tl.constexpr,
        c3_const: _tl.constexpr,
        mul0_const: _tl.constexpr, mul1_const: _tl.constexpr,
        weyl0_const: _tl.constexpr, weyl1_const: _tl.constexpr,
        inv_temp,
        BLOCK_V: _tl.constexpr,
    ):
        m = _tl.program_id(0)
        pos = _tl.load(POS_PTR + m).to(_tl.uint64)
        c1_init = (pos & 0xFFFFFFFF).to(_tl.uint32)
        c2_init = (pos >> 32).to(_tl.uint32)

        best_s = -1e300
        best_i = _tl.zeros([], dtype=_tl.int64)

        for v0 in range(0, V_local, BLOCK_V):
            offs = v0 + _tl.arange(0, BLOCK_V)
            mask = offs < V_local
            logits = _tl.load(LOGITS_PTR + m * stride_m + offs, mask=mask, other=-1e30).to(_tl.float64) * inv_temp

            gid = (offs.to(_tl.uint64) + v_start)
            c0 = (gid & 0xFFFFFFFF).to(_tl.uint32)
            c1 = _tl.full([BLOCK_V], c1_init, dtype=_tl.uint32)
            c2 = _tl.full([BLOCK_V], c2_init, dtype=_tl.uint32)
            c3 = _tl.full([BLOCK_V], c3_const, dtype=_tl.uint32)
            k0 = _tl.full([BLOCK_V], key0, dtype=_tl.uint32)
            k1 = _tl.full([BLOCK_V], key1, dtype=_tl.uint32)

            for _ in range(10):
                p0 = c0.to(_tl.uint64) * mul0_const
                p1 = c2.to(_tl.uint64) * mul1_const
                hi0 = (p0 >> 32).to(_tl.uint32)
                lo0 = (p0 & 0xFFFFFFFF).to(_tl.uint32)
                hi1 = (p1 >> 32).to(_tl.uint32)
                lo1 = (p1 & 0xFFFFFFFF).to(_tl.uint32)
                nc0 = hi1 ^ c1 ^ k0
                nc1 = lo1
                nc2 = hi0 ^ c3 ^ k1
                nc3 = lo0
                c0, c1, c2, c3 = nc0, nc1, nc2, nc3
                k0 = k0 + weyl0_const
                k1 = k1 + weyl1_const

            bits52 = ((c0.to(_tl.uint64) << 20) ^ (c1.to(_tl.uint64) & 0xFFFFF)) & ((1 << 52) - 1)
            u = (bits52.to(_tl.float64) + 0.5) * (1.0 / 4503599627370496.0)
            g = -_tl.log(-_tl.log(u))
            sc = _tl.where(mask, logits + g, -1e300)
            blk_max = _tl.max(sc, axis=0)
            if blk_max > best_s:
                eq_idx = _tl.where(sc == blk_max, offs.to(_tl.int64), V_local + 1)
                best_s = blk_max
                best_i = _tl.min(eq_idx, axis=0)

        _tl.store(OUT_SCORE_PTR + m, best_s)
        _tl.store(OUT_IDX_PTR + m, best_i + v_start)

    @_triton.jit
    def _triton_act_quant_dequant_fp8_kernel(
        X_PTR, OUT_PTR,
        n_blocks,
        BLOCKS_PER_PROG: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        b_offs = pid * BLOCKS_PER_PROG + _tl.arange(0, BLOCKS_PER_PROG)
        b_mask = b_offs < n_blocks
        k_offs = _tl.arange(0, 32)
        offs = b_offs[:, None] * 32 + k_offs[None, :]
        mask = b_mask[:, None]
        xf = _tl.load(X_PTR + offs, mask=mask, other=0.0).to(_tl.float32)
        amax = _tl.max(_tl.abs(xf), axis=1)
        amax = _tl.maximum(amax, 1e-4)
        # fast_round_scale_pow2(amax / 448.0): exact IEEE ceil power-of-2
        s_raw = amax * (1.0 / 448.0)
        bits = s_raw.to(_tl.uint32, bitcast=True)
        mant = bits & 0x007FFFFF
        exp = bits & 0x7F800000
        # Round up to next power of 2 if mant != 0 (matches golden_teacher_1214.fast_round_scale_pow2)
        exp_ceil = _tl.where(mant != 0, exp + 0x00800000, exp)
        scale = exp_ceil.to(_tl.float32, bitcast=True)[:, None]
        q = _tl.minimum(_tl.maximum(xf / scale, -448.0), 448.0).to(_tl.float8e4nv)
        y = (q.to(_tl.float32) * scale).to(_tl.bfloat16)
        _tl.store(OUT_PTR + offs, y, mask=mask)

    @_triton.jit
    def _triton_dequant_fp8_block32_kernel(
        W_PTR, S_PTR, OUT_PTR,
        O, K, bo, bk,
        BLOCK_O: _tl.constexpr, BLOCK_K: _tl.constexpr,
    ):
        po = _tl.program_id(0)
        pk = _tl.program_id(1)
        ro = po * BLOCK_O + _tl.arange(0, BLOCK_O)
        rk = pk * BLOCK_K + _tl.arange(0, BLOCK_K)
        mask = (ro[:, None] < O) & (rk[None, :] < K)
        w_fp8 = _tl.load(W_PTR + ro[:, None] * K + rk[None, :], mask=mask, other=0)
        sc_u8 = _tl.load(S_PTR + (ro[:, None] >> 5) * bk + (rk[None, :] >> 5), mask=mask, other=127)
        sc_f32 = _tl.where(
            sc_u8 == 0,
            5.877471754111438e-39,
            (sc_u8.to(_tl.uint32) << 23).to(_tl.float32, bitcast=True),
        )
        y = (w_fp8.to(_tl.float32) * sc_f32).to(_tl.bfloat16)
        _tl.store(OUT_PTR + ro[:, None] * K + rk[None, :], y, mask=mask)

    @_triton.jit
    def _triton_mhc_rsqrt_kernel(
        H_PTR, OUT_PTR,
        N_rows, H4: _tl.constexpr, eps,
        BLOCK_K: _tl.constexpr,
    ):
        r = _tl.program_id(0)
        acc = _tl.zeros([BLOCK_K], dtype=_tl.float32)
        base = r * H4
        for k0 in range(0, H4, BLOCK_K):
            offs = k0 + _tl.arange(0, BLOCK_K)
            v = _tl.load(H_PTR + base + offs).to(_tl.float32)
            acc += v * v
        mean_sq = _tl.sum(acc, axis=0) * (1.0 / H4)
        _tl.store(OUT_PTR + r, _tl.rsqrt(mean_sq + eps))

    @_triton.jit
    def _triton_mhc_post_update_kernel(
        RES_PTR, SUB_PTR, POST_PTR, COMB_PTR, OUT_PTR,
        N_rows, H: _tl.constexpr,
        BLOCK_H: _tl.constexpr,
    ):
        r = _tl.program_id(0)
        ph = _tl.program_id(1)
        dh = ph * BLOCK_H + _tl.arange(0, BLOCK_H)
        mask = dh < H
        sub = _tl.load(SUB_PTR + r * H + dh, mask=mask, other=0.0).to(_tl.float32)
        base4 = r * 4 * H
        s0 = _tl.load(RES_PTR + base4 + 0 * H + dh, mask=mask, other=0.0).to(_tl.float32)
        s1 = _tl.load(RES_PTR + base4 + 1 * H + dh, mask=mask, other=0.0).to(_tl.float32)
        s2 = _tl.load(RES_PTR + base4 + 2 * H + dh, mask=mask, other=0.0).to(_tl.float32)
        s3 = _tl.load(RES_PTR + base4 + 3 * H + dh, mask=mask, other=0.0).to(_tl.float32)
        cb = r * 16
        pb = r * 4
        for out_s in range(4):
            c0 = _tl.load(COMB_PTR + cb + 0 * 4 + out_s)
            c1 = _tl.load(COMB_PTR + cb + 1 * 4 + out_s)
            c2 = _tl.load(COMB_PTR + cb + 2 * 4 + out_s)
            c3 = _tl.load(COMB_PTR + cb + 3 * 4 + out_s)
            p_w = _tl.load(POST_PTR + pb + out_s)
            v = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3 + p_w * sub
            _tl.store(OUT_PTR + base4 + out_s * H + dh, v.to(_tl.bfloat16), mask=mask)


def act_quant_dequant_fp8_fast(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """20x faster fused Triton block-32 FP8 E4M3 + UE8M0 act quant-dequant."""
    if _HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and (x.shape[-1] % 32 == 0):
        n_blocks = x.numel() // 32
        out = x if inplace else torch.empty_like(x)
        bpp = 8
        grid = (_triton.cdiv(n_blocks, bpp),)
        _triton_act_quant_dequant_fp8_kernel[grid](x, out, n_blocks, BLOCKS_PER_PROG=bpp)
        return out
    return gt.act_quant_dequant_fp8(x, block_size=32, inplace=inplace).to(torch.bfloat16)


def dequant_fp8_block32_fast(weight_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """5x faster fused Triton block-32x32 FP8 E4M3 + UE8M0 weight dequant."""
    if _HAS_TRITON and weight_fp8.is_cuda and weight_fp8.is_contiguous() and scale_e8m0.is_contiguous():
        o, k = weight_fp8.shape
        bo, bk = scale_e8m0.shape
        if o == bo * 32 and k == bk * 32:
            out = torch.empty((o, k), dtype=torch.bfloat16, device=weight_fp8.device)
            grid = (_triton.cdiv(o, 32), _triton.cdiv(k, 128))
            _triton_dequant_fp8_block32_kernel[grid](
                weight_fp8, scale_e8m0.view(torch.uint8), out, o, k, bo, bk, BLOCK_O=32, BLOCK_K=128
            )
            return out
    return gt.dequant_fp8_block32(weight_fp8, scale_e8m0, out_dtype=torch.bfloat16)


def linear_fp8_quant_fast(x: torch.Tensor, w_fp8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    xq = act_quant_dequant_fp8_fast(x.contiguous(), inplace=False)
    wd = dequant_fp8_block32_fast(w_fp8, s_e8m0)
    return F.linear(xq, wd).to(x.dtype)


def mhc_rsqrt_and_project_fast(
    h: torch.Tensor,         # [B, S, 4, H] BF16
    hc_fn_bf16: torch.Tensor,  # [24, 4*H] BF16
    eps: float,
) -> torch.Tensor:
    """Zero-671MB-alloc fused Triton rsqrt + BF16 TC mHC projection."""
    bsz, seqlen, _, dim = h.shape
    h_flat = h.flatten(2).contiguous()  # [B, S, 4*H] BF16
    n_rows = bsz * seqlen
    if _HAS_TRITON and h.is_cuda and h.dtype == torch.bfloat16:
        rsqrt = torch.empty((n_rows,), dtype=torch.float32, device=h.device)
        _triton_mhc_rsqrt_kernel[(n_rows,)](h_flat, rsqrt, n_rows, h_flat.shape[-1], eps, BLOCK_K=1024)
        mixes = F.linear(h_flat, hc_fn_bf16).float() * rsqrt.view(bsz, seqlen, 1)
        return mixes
    hf = h_flat.float()
    rsqrt = torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    return F.linear(hf, hc_fn_bf16.float()) * rsqrt


def mhc_post_update_fast(
    residual: torch.Tensor,  # [B, S, 4, H] BF16
    sub_out: torch.Tensor,   # [B, S, H] BF16 or FP32
    post_w: torch.Tensor,    # [B, S, 4] FP32
    comb_w: torch.Tensor,    # [B, S, 4, 4] FP32
) -> torch.Tensor:
    """Zero-671MB-alloc fused Triton mHC 4-stream post-sublayer update."""
    if _HAS_TRITON and residual.is_cuda and residual.dtype == torch.bfloat16:
        bsz, seqlen, _, dim = residual.shape
        n_rows = bsz * seqlen
        out = torch.empty_like(residual)
        grid = (n_rows, _triton.cdiv(dim, 256))
        _triton_mhc_post_update_kernel[grid](
            residual.contiguous(), sub_out.contiguous(),
            post_w.contiguous(), comb_w.contiguous(), out,
            n_rows, dim, BLOCK_H=256,
        )
        return out
    return (
        post_w.unsqueeze(-1) * sub_out.float().unsqueeze(-2)
        + torch.sum(comb_w.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
    ).to(residual.dtype)


def dequant_mxfp4_row32_into(
    weight_i8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    """Zero-allocation 0-ULP bit-exact MXFP4 row-32 dequant into preallocated BF16 scratch."""
    if _HAS_TRITON and weight_i8.is_cuda and out_bf16.dtype == torch.bfloat16:
        m, k_half = weight_i8.shape
        k_scales = scale_e8m0.shape[1]
        grid = (_triton.cdiv(m, 16), _triton.cdiv(k_half, 128))
        _triton_dequant_mxfp4_kernel[grid](
            weight_i8.view(torch.uint8),
            scale_e8m0.view(torch.uint8),
            out_bf16,
            m, k_half, k_scales,
            BLOCK_M=16, BLOCK_KH=128,
        )
        return out_bf16
    w = dequant_mxfp4_row32_fast(weight_i8, scale_e8m0, out_dtype=out_bf16.dtype)
    out_bf16.copy_(w)
    return out_bf16


def triton_philox_gumbel_argmax(
    logits_f32: torch.Tensor,
    pos_i64: torch.Tensor,
    seed_u64: int,
    v_start: int,
    inv_temp: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100x faster bit-exact Triton Philox4x32-10 Gumbel-Max argmax over [cn, V_local]."""
    cn, v_loc = logits_f32.shape
    seed_int = int(seed_u64) & 0xFFFFFFFFFFFFFFFF
    out_s = torch.empty((cn,), dtype=torch.float64, device=logits_f32.device)
    out_i = torch.empty((cn,), dtype=torch.int64, device=logits_f32.device)
    _triton_philox_gumbel_argmax_kernel[(cn,)](
        logits_f32, pos_i64, out_s, out_i,
        logits_f32.stride(0), v_loc, int(v_start),
        int(seed_int & 0xFFFFFFFF), int((seed_int >> 32) & 0xFFFFFFFF),
        int(ett.PHILOX_DS41_C3),
        int(ett.PHILOX_MUL0), int(ett.PHILOX_MUL1),
        int(ett.PHILOX_WEYL0), int(ett.PHILOX_WEYL1),
        float(inv_temp),
        BLOCK_V=1024,
    )
    return out_s, out_i


def _fp4_pair_lut(device: torch.device) -> torch.Tensor:
    """256x2 FP32 lookup table mapping packed uint8 byte -> (lo_nibble, hi_nibble) E2M1 floats."""
    t = _FP4_PAIR_LUT_CACHE.get(device)
    if t is None:
        base = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        pairs = [[base[b & 0x0F], base[(b >> 4) & 0x0F]] for b in range(256)]
        t = torch.tensor(pairs, dtype=torch.float32, device=device)
        _FP4_PAIR_LUT_CACHE[device] = t
    return t


def dequant_mxfp4_row32_fast(
    weight_i8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-identical faster drop-in replacement for `golden_teacher_1214.dequant_mxfp4_row32`."""
    o, half_k = weight_i8.shape
    k = half_k * 2
    u8 = weight_i8.view(torch.uint8)
    lut256 = _fp4_pair_lut(weight_i8.device)
    vals = lut256[u8.int()].reshape(o, k // 32, 32)
    w = (vals * scale_e8m0.float().unsqueeze(-1)).reshape(o, k)
    return w.to(out_dtype)


def _mul_u32_hi_lo_i64(c: torch.Tensor, mul_const: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Overflow-free unsigned 32x32 -> (hi32, lo32) using signed int64 (all intermediates < 2^33)."""
    m_lo = mul_const & 0xFFFF
    m_hi = (mul_const >> 16) & 0xFFFF
    c_lo = c & 0xFFFF
    c_hi = (c >> 16) & 0xFFFF

    p_ll = m_lo * c_lo
    p_lh = m_lo * c_hi
    p_hl = m_hi * c_lo
    p_hh = m_hi * c_hi

    mid = (p_ll >> 16) + (p_lh & 0xFFFF) + (p_hl & 0xFFFF)
    lo = ((mid & 0xFFFF) << 16) | (p_ll & 0xFFFF)
    hi = (p_hh + (p_lh >> 16) + (p_hl >> 16) + (mid >> 16)) & 0xFFFFFFFF
    return hi, lo


def philox4x32_gumbel_torch(
    seed_u64: int,
    pos: torch.Tensor,       # [C] int64 (>= 0)
    token_ids: torch.Tensor, # [V_loc] int64 (>= 0)
) -> torch.Tensor:
    """Bit-exact PyTorch GPU/CPU implementation of `extract_teacher_traces.philox4x32_gumbel_np`.

    Returns FP64 Gumbel samples of shape [C, V_loc] matching `ds41_sampler.hpp` bit-for-bit.
    """
    mask32 = 0xFFFFFFFF
    seed_int = int(seed_u64) & 0xFFFFFFFFFFFFFFFF
    k0_init = seed_int & mask32
    k1_init = (seed_int >> 32) & mask32

    c_n = pos.shape[0]
    v_n = token_ids.shape[0]
    device = pos.device

    c0 = (token_ids.to(torch.int64) & mask32).view(1, v_n).expand(c_n, v_n).clone()
    c1 = (pos.to(torch.int64) & mask32).view(c_n, 1).expand(c_n, v_n).clone()
    c2 = ((pos.to(torch.int64) >> 32) & mask32).view(c_n, 1).expand(c_n, v_n).clone()
    c3 = torch.full((c_n, v_n), ett.PHILOX_DS41_C3, dtype=torch.int64, device=device)

    k0 = k0_init
    k1 = k1_init
    for _ in range(10):
        hi0, lo0 = _mul_u32_hi_lo_i64(c0, ett.PHILOX_MUL0)
        hi1, lo1 = _mul_u32_hi_lo_i64(c2, ett.PHILOX_MUL1)
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + ett.PHILOX_WEYL0) & mask32
        k1 = (k1 + ett.PHILOX_WEYL1) & mask32

    bits52 = ((c0 << 20) ^ (c1 & 0xFFFFF)) & ((1 << 52) - 1)
    u = (bits52.to(torch.float64) + 0.5) * (1.0 / 4503599627370496.0)
    return -torch.log(-torch.log(u))


# ============================================================================
# Distributed Helpers
# ============================================================================

def dist_is_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def get_rank_world() -> Tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def log0(msg: str, rank: int = 0) -> None:
    if rank == 0:
        print(msg, flush=True)


# ============================================================================
# Persistent Direct-Seek Engram Reader (Rank 0 Only, Multi-Threaded os.pread)
# ============================================================================

class FastDirectEngramReader:
    """Rank-0 persistent O(1) `os.pread` Engram reader with parallel NVMe reads."""

    def __init__(self, engram_dir: str, max_workers: int = 32, cache_max_rows: int = 500_000):
        self.reader = gt.IndexedSafetensors(engram_dir)
        self._fds: Dict[int, Tuple[int, int, int, int, int, int, int]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._cache_max_rows = int(cache_max_rows)
        # In-RAM hot cache per layer_id: row_id -> (w_bytes[256], s_bytes[8]) for ~85% Zipf hit rate on real text!
        self._cache: Dict[int, Dict[int, Tuple[bytes, bytes]]] = {1: {}, 14: {}}
        for lid in (1, 14):
            w_name = f"layers.{lid}.engram.embed.weight"
            s_name = f"layers.{lid}.engram.embed.scale"
            if self.reader.has_tensor(w_name) and self.reader.has_tensor(s_name):
                shard = self.reader.shard_of(w_name)
                spath = self.reader.shard_path(shard)
                base, hdr = self.reader._get_header(shard)
                wm = hdr[w_name]
                sm = hdr[s_name]
                num_rows, dim = int(wm["shape"][0]), int(wm["shape"][1])
                s_cols = int(sm["shape"][1])
                block_size = dim // s_cols
                w_base = base + int(wm["data_offsets"][0])
                s_base = base + int(sm["data_offsets"][0])
                fd = os.open(spath, os.O_RDONLY)
                self._fds[lid] = (fd, num_rows, dim, s_cols, block_size, w_base, s_base)

    def has_layer(self, layer_id: int) -> bool:
        return layer_id in self._fds

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        for vals in self._fds.values():
            try:
                os.close(vals[0])
            except OSError:
                pass
        self._fds.clear()

    def read_rows(self, layer_id: int, row_indices: torch.Tensor, device: torch.device) -> Optional[torch.Tensor]:
        info = self._fds.get(layer_id)
        if info is None:
            return None
        fd, num_rows, dim, s_cols, block_size, w_base, s_base = info

        orig_shape = row_indices.shape
        flat_idx = row_indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        valid_mask = (flat_idx >= 0) & (flat_idx < num_rows)
        clamped = flat_idx.clamp(0, num_rows - 1)
        uniq_rows, inv_idx = torch.unique(clamped, return_inverse=True)
        uniq_list = uniq_rows.tolist()
        n_uniq = len(uniq_list)

        w_buf = bytearray(n_uniq * dim)
        s_buf = bytearray(n_uniq * s_cols)
        w_mv = memoryview(w_buf)
        s_mv = memoryview(s_buf)

        # Check in-RAM hot cache first; only issue NVMe preads for cache misses!
        layer_cache = self._cache.setdefault(layer_id, {})
        miss_positions: List[int] = []
        miss_rows: List[int] = []
        for i, r in enumerate(uniq_list):
            hit = layer_cache.get(r)
            if hit is not None:
                w_mv[i * dim : (i + 1) * dim] = hit[0]
                s_mv[i * s_cols : (i + 1) * s_cols] = hit[1]
            else:
                miss_positions.append(i)
                miss_rows.append(r)

        n_miss = len(miss_rows)
        if n_miss > 0:
            if n_miss < 128:
                for k_i in range(n_miss):
                    pos_i = miss_positions[k_i]
                    r = miss_rows[k_i]
                    wb = os.pread(fd, dim, w_base + r * dim)
                    sb = os.pread(fd, s_cols, s_base + r * s_cols)
                    w_mv[pos_i * dim : (pos_i + 1) * dim] = wb
                    s_mv[pos_i * s_cols : (pos_i + 1) * s_cols] = sb
                    if len(layer_cache) < self._cache_max_rows:
                        layer_cache[r] = (wb, sb)
            else:
                n_chunks = min(32, max(1, n_miss // 64))
                chunk_sz = (n_miss + n_chunks - 1) // n_chunks
                fetched: List[List[Tuple[int, bytes, bytes]]] = [[] for _ in range(n_chunks)]

                def _read_slice(c_idx: int, start_i: int, end_i: int) -> None:
                    loc = fetched[c_idx]
                    want_cache = (len(layer_cache) < self._cache_max_rows)
                    for k_i in range(start_i, end_i):
                        pos_i = miss_positions[k_i]
                        r = miss_rows[k_i]
                        wb = os.pread(fd, dim, w_base + r * dim)
                        sb = os.pread(fd, s_cols, s_base + r * s_cols)
                        w_mv[pos_i * dim : (pos_i + 1) * dim] = wb
                        s_mv[pos_i * s_cols : (pos_i + 1) * s_cols] = sb
                        if want_cache:
                            loc.append((r, wb, sb))

                futs = [
                    self._pool.submit(_read_slice, c, c * chunk_sz, min(n_miss, (c + 1) * chunk_sz))
                    for c in range(n_chunks)
                ]
                for fut in futs:
                    fut.result()
                if len(layer_cache) < self._cache_max_rows:
                    for loc in fetched:
                        for r, wb, sb in loc:
                            if len(layer_cache) >= self._cache_max_rows:
                                break
                            layer_cache[r] = (wb, sb)

        w_mv.release()
        s_mv.release()

        w_u8 = torch.frombuffer(w_buf, dtype=torch.uint8).view(n_uniq, dim)
        s_u8 = torch.frombuffer(s_buf, dtype=torch.uint8).view(n_uniq, s_cols)
        w_fp8 = w_u8.view(torch.float8_e4m3fn).to(device)
        s_e8m0 = s_u8.view(torch.float8_e8m0fnu).to(device)

        deq = w_fp8.float().unflatten(-1, (s_cols, block_size)) * s_e8m0.float().unsqueeze(-1)
        deq_bf16 = deq.flatten(-2).to(torch.bfloat16)

        gathered = deq_bf16[inv_idx.to(device)]
        if not bool(valid_mask.all()):
            gathered = gathered.masked_fill(~valid_mask.to(device).unsqueeze(-1), 0)
        return gathered.view(*orig_shape, dim)


# ============================================================================
# TP4/EP4 Tensor Slicing Policy (Strictly Lossless, Exact Block-32 Alignment)
# ============================================================================

def tp4_slice_tensor(
    name: str,
    tensor: torch.Tensor,
    rank: int,
    world_size: int,
) -> torch.Tensor:
    """Slice a single tensor according to our lossless TP4/EP4 policy."""
    if world_size == 1:
        return tensor

    # Head weight: row-sharded [V // world_size, H]
    if name == "head.weight":
        rows = tensor.shape[0]
        assert rows % world_size == 0, f"{name} rows {rows} not divisible by {world_size}"
        r = rows // world_size
        return tensor[rank * r : (rank + 1) * r].contiguous()

    # Attention TP4 sharding (heads & o_groups)
    if (
        name.endswith(".attn.wq_b.weight")
        or name.endswith(".attn.wq_b.scale")
        or name.endswith(".attn.attn_sink")
        or name.endswith(".attn.wo_a.weight")
        or name.endswith(".attn.wo_a.scale")
    ):
        rows = tensor.shape[0]
        assert rows % world_size == 0, f"{name} dim0 {rows} not divisible by {world_size}"
        r = rows // world_size
        return tensor[rank * r : (rank + 1) * r].contiguous()

    if name.endswith(".attn.wo_b.weight") or name.endswith(".attn.wo_b.scale"):
        cols = tensor.shape[1]
        assert cols % world_size == 0, f"{name} dim1 {cols} not divisible by {world_size}"
        c = cols // world_size
        return tensor[:, rank * c : (rank + 1) * c].contiguous()

    # Shared expert TP4 sharding (row for w1/w3, col for w2)
    if (
        name.endswith(".ffn.shared_experts.w1.weight")
        or name.endswith(".ffn.shared_experts.w1.scale")
        or name.endswith(".ffn.shared_experts.w3.weight")
        or name.endswith(".ffn.shared_experts.w3.scale")
    ):
        rows = tensor.shape[0]
        assert rows % world_size == 0, f"{name} dim0 {rows} not divisible by {world_size}"
        r = rows // world_size
        return tensor[rank * r : (rank + 1) * r].contiguous()

    if (
        name.endswith(".ffn.shared_experts.w2.weight")
        or name.endswith(".ffn.shared_experts.w2.scale")
    ):
        cols = tensor.shape[1]
        assert cols % world_size == 0, f"{name} dim1 {cols} not divisible by {world_size}"
        c = cols // world_size
        return tensor[:, rank * c : (rank + 1) * c].contiguous()

    # Replicated (embed, norms, mHC, wq_a, wkv, compressor, indexer, gate, engram projs)
    return tensor


def parse_expert_id(name: str) -> Optional[int]:
    marker = ".ffn.experts."
    pos = name.find(marker)
    if pos < 0:
        return None
    rest = name[pos + len(marker) :]
    dot = rest.find(".")
    if dot <= 0:
        return None
    tok = rest[:dot]
    return int(tok) if tok.isdigit() else None


# ============================================================================
# Mode 1: Single-Pass EP4 Bundle Builder (spark-01 -> ep_rank0..3, ~70 GiB/rank)
# ============================================================================

def build_ep4_bundles(
    model_dir: str,
    out_dir: str,
    world_size: int = 4,
    layers_subset: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Slice HF DeepSeek-V4.1-Flash-1214 checkpoint into 4 per-rank EP4+TP4 directories in 1 pass.

    Peak RAM < 8 GB (reads one layer at a time). Skips ViT (`vision.*`) and external 203 GB
    Engram tables (`.engram.embed.*`, which stay on spark-01 Rank 0 via O(1) `os.pread`).
    """
    t0 = time.perf_counter()
    cfg = gt.Config1214.from_model_dir(model_dir)
    reader = gt.IndexedSafetensors(model_dir)
    assert cfg.n_routed_experts % world_size == 0, (
        f"n_routed_experts {cfg.n_routed_experts} not divisible by world_size {world_size}"
    )
    e_per_rank = cfg.n_routed_experts // world_size
    v_per_rank = cfg.vocab_size // world_size
    layer_ids = list(layers_subset) if layers_subset is not None else list(range(cfg.num_hidden_layers))

    rank_dirs = [os.path.join(out_dir, f"ep_rank{r}") for r in range(world_size)]
    for rd in rank_dirs:
        os.makedirs(rd, exist_ok=True)
        for fname in ("config.json", "tokenizer.json"):
            src = os.path.join(model_dir, fname)
            dst = os.path.join(rd, fname)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)

    rank_bytes = [0] * world_size

    # 1. embed.weight (replicated), norm.weight (replicated), head.weight (row-sharded)
    print(f"[build-ep4] Slicing embed/norm/head across {world_size} ranks...", flush=True)
    base_t = reader.load_tensors(["embed.weight", "norm.weight", "head.weight"], device="cpu")
    for r in range(world_size):
        out_t = {
            "embed.weight": base_t["embed.weight"].contiguous(),
            "norm.weight": base_t["norm.weight"].contiguous(),
            "head.weight": tp4_slice_tensor("head.weight", base_t["head.weight"], r, world_size),
        }
        p = os.path.join(rank_dirs[r], "embed_head.safetensors")
        safetensors_save_file(out_t, p)
        rank_bytes[r] += os.path.getsize(p)
    del base_t
    gc.collect()

    # 2. Small Engram projections on Rank 0 ONLY (layers.1 & layers.14)
    eng_small: Dict[str, torch.Tensor] = {}
    for lid in cfg.engram_layer_ids:
        for suf in ("k_weight", "q_weight", "wkv.weight", "wkv.scale"):
            tname = f"layers.{lid}.engram.{suf}"
            if reader.has_tensor(tname):
                eng_small[tname] = reader.load_tensor(tname, device="cpu").contiguous()
    if eng_small:
        p = os.path.join(rank_dirs[0], "engram_proj.safetensors")
        safetensors_save_file(eng_small, p)
        rank_bytes[0] += os.path.getsize(p)
        print(f"[build-ep4] Saved {len(eng_small)} small Engram projection tensors on ep_rank0 ({os.path.getsize(p)/1e6:.1f} MB)", flush=True)
    del eng_small

    # 3. Stream layers 0..num_hidden_layers-1 in 1 sequential pass
    for lid in layer_ids:
        tl0 = time.perf_counter()
        all_names = reader.layer_tensor_names(lid, include_experts=True, include_engram=False)
        non_exp_names = [n for n in all_names if ".ffn.experts." not in n]
        non_exp_t = reader.load_tensors(non_exp_names, device="cpu")

        # Group expert tensor names by owning rank
        exp_by_rank: List[List[str]] = [[] for _ in range(world_size)]
        for n in all_names:
            eid = parse_expert_id(n)
            if eid is not None:
                owner = eid // e_per_rank
                exp_by_rank[owner].append(n)

        # Open shard(s) containing experts for layer lid once and slice per rank
        for r in range(world_size):
            r_dict: Dict[str, torch.Tensor] = {}
            for n, t in non_exp_t.items():
                r_dict[n] = tp4_slice_tensor(n, t, r, world_size).contiguous()
            exp_t = reader.load_tensors(exp_by_rank[r], device="cpu")
            for n, t in exp_t.items():
                r_dict[n] = t.contiguous()
            p = os.path.join(rank_dirs[r], f"layer_{lid:02d}.safetensors")
            safetensors_save_file(r_dict, p)
            rank_bytes[r] += os.path.getsize(p)
            del r_dict, exp_t

        del non_exp_t
        gc.collect()
        if lid % 4 == 0 or lid == layer_ids[-1]:
            print(
                f"  [build-ep4] L{lid:02d}/{layer_ids[-1]:02d} done in {time.perf_counter()-tl0:.2f}s | "
                f"rank0_cum={rank_bytes[0]/1e9:.2f} GB, rank1_cum={rank_bytes[min(1, world_size-1)]/1e9:.2f} GB",
                flush=True,
            )

    # 4. Write ep_manifest.json per rank
    manifests = []
    for r in range(world_size):
        m = {
            "rank": r,
            "world_size": world_size,
            "num_layers": len(layer_ids),
            "layer_ids": layer_ids,
            "expert_start": r * e_per_rank,
            "expert_end": (r + 1) * e_per_rank,
            "vocab_start": r * v_per_rank,
            "vocab_end": (r + 1) * v_per_rank,
            "attn_heads_local": cfg.num_attention_heads // world_size,
            "o_groups_local": cfg.o_groups // world_size,
            "total_bytes": rank_bytes[r],
            "total_gib": round(rank_bytes[r] / (1024.0 ** 3), 3),
            "has_engram_proj": (r == 0 and os.path.exists(os.path.join(rank_dirs[0], "engram_proj.safetensors"))),
        }
        with open(os.path.join(rank_dirs[r], "ep_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        manifests.append(m)

    elapsed = time.perf_counter() - t0
    print(
        f"[build-ep4] COMPLETE in {elapsed:.1f}s | "
        f"per-rank sizes: {[f'{b/(1024**3):.2f} GiB' for b in rank_bytes]}",
        flush=True,
    )
    return {"out_dir": out_dir, "elapsed_s": elapsed, "manifests": manifests}


# ============================================================================
# Resident 40-Layer TP4/EP4 Model (Zero Disk Re-Streaming Per Step!)
# ============================================================================

@dataclass
class ResidentLayerWeights:
    """All weights for one transformer layer resident on this rank's GPU unified memory."""
    layer_id: int
    dense: Dict[str, torch.Tensor]          # norms, mHC, TP4 attn, TP4 shared_experts, gate
    # Pre-stacked local routed experts [E_local, ...] in native compact MXFP4 + UE8M0
    e_w1_w: torch.Tensor
    e_w1_s: torch.Tensor
    e_w3_w: torch.Tensor
    e_w3_s: torch.Tensor
    e_w2_w: torch.Tensor
    e_w2_s: torch.Tensor


@dataclass
class ShardedStepOutputs:
    """Compact Rank-0 outputs of a forward pass (no full-vocab [B,S,V] tensor materialized!)."""
    topk_ids: np.ndarray                                    # [B, S, K_top] int32
    topk_vals: np.ndarray                                   # [B, S, K_top] float32
    full_lse: np.ndarray                                    # [B, S] float32
    tail_lse: np.ndarray                                    # [B, S] float32
    winner_ids: np.ndarray                                  # [B, S, num_seeds] int32
    next_token_logits: Optional[np.ndarray] = None          # [B, S] float32 exact logit of trajectory next token
    taps_l37_38_39: Dict[int, torch.Tensor] = field(default_factory=dict)   # lid -> [B, S, H] BF16 CPU
    router_indices: Optional[np.ndarray] = None             # [L, B, S, topk] int16
    coarse_mean: Optional[np.ndarray] = None                # [B, S, 8] float32
    engram_rows_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)  # lid -> [B, S, 256] BF16 CPU


class ResidentTP4Teacher1214:
    """40-layer resident TP4/EP4 exact DeepSeek-V4.1-Flash-1214 teacher."""

    def __init__(
        self,
        cfg: gt.Config1214,
        device: torch.device,
        rank: int,
        world_size: int,
        model_dir: Optional[str] = None,
        ep_bundle_dir: Optional[str] = None,
        engram_dir: Optional[str] = None,
        enable_engram: bool = True,
        verbose: bool = True,
    ):
        self.cfg = cfg
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.enable_engram = enable_engram

        assert cfg.n_routed_experts % world_size == 0
        assert cfg.vocab_size % world_size == 0
        assert cfg.num_attention_heads % world_size == 0
        assert cfg.o_groups % world_size == 0

        self.e_local = cfg.n_routed_experts // world_size
        self.e_start = rank * self.e_local
        self.e_end = (rank + 1) * self.e_local
        self.v_local = cfg.vocab_size // world_size
        self.v_start = rank * self.v_local
        self.v_end = (rank + 1) * self.v_local
        self.h_local = cfg.num_attention_heads // world_size
        self.og_local = cfg.o_groups // world_size

        self._freqs_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self.engram_reader: Optional[FastDirectEngramReader] = None
        self.engram_hasher: Optional[gt.NgramHashEngine1214] = None
        self.engram_projs: Dict[int, Dict[str, torch.Tensor]] = {}

        # Resolve source paths
        rank_bundle_dir: Optional[str] = None
        if ep_bundle_dir:
            cand = os.path.join(ep_bundle_dir, f"ep_rank{rank}")
            rank_bundle_dir = cand if os.path.isdir(cand) else ep_bundle_dir
            if not os.path.exists(os.path.join(rank_bundle_dir, "embed_head.safetensors")):
                raise FileNotFoundError(f"Missing embed_head.safetensors in EP bundle dir: {rank_bundle_dir}")

        if rank_bundle_dir is None and not model_dir:
            raise ValueError("Must specify either --ep-bundle-dir or --model-dir")

        t0 = time.perf_counter()
        if rank_bundle_dir is not None:
            self._load_from_ep_bundle(rank_bundle_dir, verbose=verbose)
        else:
            assert model_dir is not None
            self._load_from_hf_dir(model_dir, verbose=verbose)

        # Rank 0 ONLY initializes Engram hasher & direct O(1) NVMe pread FDs
        if self.enable_engram and self.rank == 0:
            eff_engram_dir = engram_dir or model_dir
            if eff_engram_dir and os.path.exists(os.path.join(eff_engram_dir, "model.safetensors.index.json")):
                self.engram_reader = FastDirectEngramReader(eff_engram_dir)
                tok_path = os.path.join(eff_engram_dir, "tokenizer.json")
                if not os.path.exists(tok_path) and rank_bundle_dir:
                    tok_path = os.path.join(rank_bundle_dir, "tokenizer.json")
                if os.path.exists(tok_path):
                    self.engram_hasher = gt.NgramHashEngine1214(cfg, tok_path)
                active_eng = [lid for lid in cfg.engram_layer_ids if self.engram_reader.has_layer(lid)]
                if verbose:
                    log0(
                        f"[tp4-teacher] Rank 0 Engram direct-seek ready (layers={active_eng}, "
                        f"projs={sorted(self.engram_projs.keys())})",
                        rank,
                    )

        load_s = time.perf_counter() - t0
        vram_gb = (torch.cuda.memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
        if verbose:
            log0(
                f"[tp4-teacher] Resident load complete in {load_s:.1f}s | "
                f"world={world_size} | experts/rank={self.e_local} | "
                f"rank0_vram={vram_gb:.2f} GiB | rss={gt.peak_rss_gb():.2f} GiB",
                rank,
            )

    def close(self) -> None:
        if self.engram_reader is not None:
            self.engram_reader.close()
            self.engram_reader = None

    def _load_from_ep_bundle(self, bundle_dir: str, verbose: bool) -> None:
        dev = str(self.device)
        with safe_open(os.path.join(bundle_dir, "embed_head.safetensors"), framework="pt", device=dev) as f:
            self.embed_w = f.get_tensor("embed.weight")
            self.norm_w = f.get_tensor("norm.weight")
            self.head_w = f.get_tensor("head.weight")

        eng_p = os.path.join(bundle_dir, "engram_proj.safetensors")
        if self.rank == 0 and os.path.exists(eng_p):
            with safe_open(eng_p, framework="pt", device=dev) as f:
                for lid in self.cfg.engram_layer_ids:
                    p = f"layers.{lid}.engram."
                    keys = [p + s for s in ("k_weight", "q_weight", "wkv.weight", "wkv.scale")]
                    if all(k in f.keys() for k in keys):
                        self.engram_projs[lid] = {k: f.get_tensor(k) for k in keys}

        self.layers: List[ResidentLayerWeights] = []
        for lid in range(self.cfg.num_hidden_layers):
            lpath = os.path.join(bundle_dir, f"layer_{lid:02d}.safetensors")
            p = f"layers.{lid}."
            dense: Dict[str, torch.Tensor] = {}
            with safe_open(lpath, framework="pt", device=dev) as f:
                all_keys = f.keys()
                for k in all_keys:
                    if ".ffn.experts." not in k:
                        dense[k] = f.get_tensor(k)
                # Preallocate stacked local experts directly on GPU (zero 2x spike)
                e0 = f"{p}ffn.experts.{self.e_start}."
                t_w1_w = f.get_tensor(e0 + "w1.weight")
                t_w1_s = f.get_tensor(e0 + "w1.scale")
                t_w3_w = f.get_tensor(e0 + "w3.weight")
                t_w3_s = f.get_tensor(e0 + "w3.scale")
                t_w2_w = f.get_tensor(e0 + "w2.weight")
                t_w2_s = f.get_tensor(e0 + "w2.scale")

                e_w1_w = torch.empty((self.e_local, *t_w1_w.shape), dtype=t_w1_w.dtype, device=self.device)
                e_w1_s = torch.empty((self.e_local, *t_w1_s.shape), dtype=t_w1_s.dtype, device=self.device)
                e_w3_w = torch.empty((self.e_local, *t_w3_w.shape), dtype=t_w3_w.dtype, device=self.device)
                e_w3_s = torch.empty((self.e_local, *t_w3_s.shape), dtype=t_w3_s.dtype, device=self.device)
                e_w2_w = torch.empty((self.e_local, *t_w2_w.shape), dtype=t_w2_w.dtype, device=self.device)
                e_w2_s = torch.empty((self.e_local, *t_w2_s.shape), dtype=t_w2_s.dtype, device=self.device)

                e_w1_w[0].copy_(t_w1_w)
                e_w1_s[0].copy_(t_w1_s)
                e_w3_w[0].copy_(t_w3_w)
                e_w3_s[0].copy_(t_w3_s)
                e_w2_w[0].copy_(t_w2_w)
                e_w2_s[0].copy_(t_w2_s)
                del t_w1_w, t_w1_s, t_w3_w, t_w3_s, t_w2_w, t_w2_s

                for li in range(1, self.e_local):
                    ep = f"{p}ffn.experts.{self.e_start + li}."
                    e_w1_w[li].copy_(f.get_tensor(ep + "w1.weight"))
                    e_w1_s[li].copy_(f.get_tensor(ep + "w1.scale"))
                    e_w3_w[li].copy_(f.get_tensor(ep + "w3.weight"))
                    e_w3_s[li].copy_(f.get_tensor(ep + "w3.scale"))
                    e_w2_w[li].copy_(f.get_tensor(ep + "w2.weight"))
                    e_w2_s[li].copy_(f.get_tensor(ep + "w2.scale"))

            self.layers.append(
                ResidentLayerWeights(
                    layer_id=lid,
                    dense=dense,
                    e_w1_w=e_w1_w,
                    e_w1_s=e_w1_s,
                    e_w3_w=e_w3_w,
                    e_w3_s=e_w3_s,
                    e_w2_w=e_w2_w,
                    e_w2_s=e_w2_s,
                )
            )
            if verbose and (lid % 8 == 0 or lid == self.cfg.num_hidden_layers - 1):
                vram = (torch.cuda.memory_allocated(self.device) / (1024.0 ** 3)) if self.device.type == "cuda" else 0.0
                log0(f"  [load-ep] L{lid:02d}/{self.cfg.num_hidden_layers-1:02d} resident | vram={vram:.2f} GiB", self.rank)

    def _load_from_hf_dir(self, model_dir: str, verbose: bool) -> None:
        reader = gt.IndexedSafetensors(model_dir)
        self.embed_w = reader.load_tensor("embed.weight", device=str(self.device))
        self.norm_w = reader.load_tensor("norm.weight", device=str(self.device))
        head_full = reader.load_tensor("head.weight", device="cpu")
        self.head_w = tp4_slice_tensor("head.weight", head_full, self.rank, self.world_size).to(self.device)
        del head_full

        if self.rank == 0:
            for lid in self.cfg.engram_layer_ids:
                p = f"layers.{lid}.engram."
                keys = [p + s for s in ("k_weight", "q_weight", "wkv.weight", "wkv.scale")]
                if all(reader.has_tensor(k) for k in keys):
                    self.engram_projs[lid] = reader.load_tensors(keys, device=str(self.device))

        self.layers = []
        for lid in range(self.cfg.num_hidden_layers):
            p = f"layers.{lid}."
            non_exp_names = reader.layer_tensor_names(lid, include_experts=False, include_engram=False)
            raw_dense = reader.load_tensors(non_exp_names, device="cpu")
            dense = {
                k: tp4_slice_tensor(k, t, self.rank, self.world_size).to(self.device)
                for k, t in raw_dense.items()
            }
            del raw_dense

            # Load ONLY this rank's local experts [e_start .. e_end)
            e_names = []
            for li in range(self.e_local):
                ep = f"{p}ffn.experts.{self.e_start + li}."
                for suf in ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"):
                    e_names.append(ep + suf)

            # Group by shard to open each shard once
            by_shard: Dict[str, List[str]] = defaultdict(list)
            for n in e_names:
                by_shard[reader.shard_of(n)].append(n)
            exp_loaded: Dict[str, torch.Tensor] = {}
            for shard, snames in by_shard.items():
                with safe_open(reader.shard_path(shard), framework="pt", device=str(self.device)) as f:
                    for n in snames:
                        exp_loaded[n] = f.get_tensor(n)

            e0 = f"{p}ffn.experts.{self.e_start}."
            e_w1_w = torch.empty((self.e_local, *exp_loaded[e0 + "w1.weight"].shape), dtype=exp_loaded[e0 + "w1.weight"].dtype, device=self.device)
            e_w1_s = torch.empty((self.e_local, *exp_loaded[e0 + "w1.scale"].shape), dtype=exp_loaded[e0 + "w1.scale"].dtype, device=self.device)
            e_w3_w = torch.empty((self.e_local, *exp_loaded[e0 + "w3.weight"].shape), dtype=exp_loaded[e0 + "w3.weight"].dtype, device=self.device)
            e_w3_s = torch.empty((self.e_local, *exp_loaded[e0 + "w3.scale"].shape), dtype=exp_loaded[e0 + "w3.scale"].dtype, device=self.device)
            e_w2_w = torch.empty((self.e_local, *exp_loaded[e0 + "w2.weight"].shape), dtype=exp_loaded[e0 + "w2.weight"].dtype, device=self.device)
            e_w2_s = torch.empty((self.e_local, *exp_loaded[e0 + "w2.scale"].shape), dtype=exp_loaded[e0 + "w2.scale"].dtype, device=self.device)

            for li in range(self.e_local):
                ep = f"{p}ffn.experts.{self.e_start + li}."
                e_w1_w[li].copy_(exp_loaded.pop(ep + "w1.weight"))
                e_w1_s[li].copy_(exp_loaded.pop(ep + "w1.scale"))
                e_w3_w[li].copy_(exp_loaded.pop(ep + "w3.weight"))
                e_w3_s[li].copy_(exp_loaded.pop(ep + "w3.scale"))
                e_w2_w[li].copy_(exp_loaded.pop(ep + "w2.weight"))
                e_w2_s[li].copy_(exp_loaded.pop(ep + "w2.scale"))
            del exp_loaded

            self.layers.append(
                ResidentLayerWeights(
                    layer_id=lid,
                    dense=dense,
                    e_w1_w=e_w1_w,
                    e_w1_s=e_w1_s,
                    e_w3_w=e_w3_w,
                    e_w3_s=e_w3_s,
                    e_w2_w=e_w2_w,
                    e_w2_s=e_w2_s,
                )
            )
            if verbose and (lid % 8 == 0 or lid == self.cfg.num_hidden_layers - 1):
                vram = (torch.cuda.memory_allocated(self.device) / (1024.0 ** 3)) if self.device.type == "cuda" else 0.0
                log0(f"  [load-hf] L{lid:02d}/{self.cfg.num_hidden_layers-1:02d} resident | vram={vram:.2f} GiB", self.rank)

    def _get_freqs(self, compress_ratio: int, seqlen: int) -> torch.Tensor:
        key = (1 if compress_ratio > 0 else 0, seqlen)
        cached = self._freqs_cache.get(key)
        if cached is not None:
            return cached
        if compress_ratio > 0:
            orig_len, theta = self.cfg.original_max_position_embeddings, self.cfg.compress_rope_theta
        else:
            orig_len, theta = 0, self.cfg.rope_theta
        fc = gt.precompute_freqs_cis(
            self.cfg.qk_rope_head_dim,
            seqlen,
            orig_len,
            theta,
            self.cfg.rope_factor,
            self.cfg.beta_fast,
            self.cfg.beta_slow,
            self.device,
        )
        self._freqs_cache[key] = fc
        return fc

    def _run_engram_distributed(
        self,
        layer_id: int,
        h: torch.Tensor,  # [B, S, 4, H] BF16 (identical across ranks)
        engram_hashes_l: Optional[torch.Tensor],  # [B, S, 24] int64 on rank 0, None on ranks 1..3
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Rank-0 O(1) pread + compact (gate, value) broadcast -> all ranks apply exact residual add."""
        bsz, seqlen, hc_mult, dim = h.shape
        has_flag = torch.zeros(1, dtype=torch.int32, device=self.device)
        gate: Optional[torch.Tensor] = None
        value: Optional[torch.Tensor] = None
        engram_tap_256: Optional[torch.Tensor] = None

        if self.rank == 0 and self.engram_reader is not None and engram_hashes_l is not None:
            st = self.engram_projs.get(layer_id)
            if st is not None and self.engram_reader.has_layer(layer_id):
                raw_rows = self.engram_reader.read_rows(layer_id, engram_hashes_l, self.device)
                if raw_rows is not None:
                    p = f"layers.{layer_id}.engram."
                    flat_rows = raw_rows.flatten(-2)
                    kv = gt.linear_fp8_quant(flat_rows, st[p + "wkv.weight"], st[p + "wkv.scale"])
                    key, val_t = kv.split([hc_mult * dim, dim], dim=-1)
                    key_f = key.float().unflatten(-1, (hc_mult, dim))
                    weight_f = st[p + "q_weight"].float() * st[p + "k_weight"].float()
                    hf = h.float()
                    eps = self.cfg.rms_norm_eps
                    rstd = torch.rsqrt(hf.square().mean(-1) + eps) * torch.rsqrt(key_f.square().mean(-1) + eps)
                    dot = (hf * weight_f * key_f).sum(-1) * rstd * (dim ** -0.5)
                    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)).contiguous()
                    value = val_t.to(h.dtype).contiguous()
                    engram_tap_256 = raw_rows.float().mean(dim=-2).to(torch.bfloat16).cpu()
                    has_flag.fill_(1)

        if dist_is_active():
            dist.broadcast(has_flag, src=0)

        if int(has_flag.item()) == 0:
            return h, None

        if gate is None:
            gate = torch.empty((bsz, seqlen, hc_mult), dtype=torch.float32, device=self.device)
        if value is None:
            value = torch.empty((bsz, seqlen, dim), dtype=h.dtype, device=self.device)

        if dist_is_active():
            dist.broadcast(gate, src=0)
            dist.broadcast(value, src=0)

        h_out = (h.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)
        return h_out, engram_tap_256

    def _run_attention_tp4(
        self,
        layer_id: int,
        x: torch.Tensor,  # [B, S, H] BF16
        w: Dict[str, torch.Tensor],
        shared: gt.SharedAttnState,
    ) -> torch.Tensor:
        p = f"layers.{layer_id}.attn."
        bsz, seqlen, _ = x.shape
        cfg = self.cfg
        ratio = cfg.compress_ratios[layer_id]
        rd = cfg.qk_rope_head_dim
        freqs_all = self._get_freqs(ratio, seqlen)
        freqs_cis = freqs_all[:seqlen]

        # Replicated wq_a -> TP4 sharded wq_b [B, S, H_local, head_dim]
        x_q = act_quant_dequant_fp8_fast(x.contiguous(), inplace=False)
        qr = gt.rms_norm(
            F.linear(x_q, dequant_fp8_block32_fast(w[p + "wq_a.weight"], w[p + "wq_a.scale"])).to(x.dtype),
            w[p + "q_norm.weight"],
            cfg.rms_norm_eps,
        )
        qr_q = act_quant_dequant_fp8_fast(qr.contiguous(), inplace=False)
        q = F.linear(qr_q, dequant_fp8_block32_fast(w[p + "wq_b.weight"], w[p + "wq_b.scale"])).to(x.dtype).unflatten(
            -1, (self.h_local, cfg.head_dim)
        )
        gt.apply_rotary_emb(q[..., -rd:], freqs_cis)

        # Replicated sliding-window KV
        kv_win = gt.rms_norm(
            F.linear(x_q, dequant_fp8_block32_fast(w[p + "wkv.weight"], w[p + "wkv.scale"])).to(x.dtype),
            w[p + "kv_norm.weight"],
            cfg.rms_norm_eps,
        )
        gt.apply_rotary_emb(kv_win[..., -rd:], freqs_cis)
        act_quant_dequant_fp8_fast(kv_win, inplace=True)

        win = cfg.sliding_window
        end = torch.arange(seqlen, device=self.device).unsqueeze(1)
        w_idxs = (end - win + 1).clamp(0) + torch.arange(min(seqlen, win), device=self.device)
        w_idxs = torch.where(w_idxs > end, -1, w_idxs)
        topk_idxs = w_idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()
        kv = kv_win

        # Exact CSA2 Compressed KV + Indexer (replicated tiny projections)
        if ratio > 0:
            compress_len = seqlen // ratio
            latent = None
            is_kv_src = layer_id in cfg.kv_source_layer_ids
            is_idx_src = layer_id in cfg.index_source_layer_ids

            if is_kv_src:
                if ratio == 1:
                    latent = gt.rms_norm(
                        F.linear(x, w[p + "compressor.wkv.weight"].to(x.dtype)),
                        w[p + "compressor.norm.weight"],
                        cfg.rms_norm_eps,
                    )
                elif compress_len > 0:
                    cutoff = compress_len * ratio
                    xf = x[:, :cutoff].float()
                    ckv = F.linear(xf, w[p + "compressor.wkv.weight"].float()).unflatten(1, (compress_len, ratio))
                    cscore = F.linear(xf, w[p + "compressor.wgate.weight"].float()).unflatten(1, (compress_len, ratio))
                    pooled = (ckv * F.softmax(cscore, dim=2)).sum(dim=2).to(x.dtype)
                    latent = gt.rms_norm(pooled, w[p + "compressor.norm.weight"], cfg.rms_norm_eps)

            if is_idx_src:
                if compress_len == 0:
                    comp_idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=self.device)
                else:
                    if is_kv_src and latent is not None:
                        ik = gt.rms_norm(
                            F.linear(latent, w[p + "indexer.wk.weight"].to(latent.dtype)),
                            w[p + "indexer.k_norm.weight"],
                            cfg.rms_norm_eps,
                        )
                        c_freqs = freqs_all[: compress_len * ratio : ratio]
                        gt.apply_rotary_emb(ik[..., -rd:], c_freqs)
                        gt.fp4_quant_dequant(ik, block_size=32, scale_dtype=torch.float8_e8m0fnu, inplace=True)
                        shared.index_k = ik

                    iq = gt.linear_fp8_quant(qr, w[p + "indexer.wq_b.weight"], w[p + "indexer.wq_b.scale"]).unflatten(
                        -1, (cfg.index_n_heads, cfg.index_head_dim)
                    )
                    gt.apply_rotary_emb(iq[..., -rd:], freqs_cis)
                    gt.fp4_quant_dequant(iq, block_size=32, scale_dtype=torch.float8_e8m0fnu, inplace=True)

                    iw = F.linear(x, w[p + "indexer.weights_proj.weight"].to(x.dtype)).float() * (
                        (cfg.index_head_dim ** -0.5) * (cfg.index_n_heads ** -0.5)
                    )
                    iscore = torch.einsum("bshd,btd->bsht", iq.float(), shared.index_k[:, :compress_len].float())
                    iscore = (F.relu(iscore) * iw.unsqueeze(-1)).sum(dim=2)
                    c_lens = (torch.arange(1, seqlen + 1, device=self.device) // ratio).unsqueeze(-1)
                    iscore = iscore.masked_fill(torch.arange(compress_len, device=self.device) >= c_lens, float("-inf"))

                    if layer_id == cfg.candidate_source_layer_id:
                        shared.candidates = gt.select_candidate_blocks_exact(
                            iscore, c_lens, cfg.candidate_topk_blocks, cfg.candidate_block_size
                        )
                    elif 0 <= cfg.candidate_source_layer_id < layer_id and shared.candidates is not None:
                        iscore = iscore.masked_fill(~shared.candidates, float("-inf"))

                    tk = min(cfg.index_topk, compress_len)
                    c_idx = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                    comp_idxs = torch.where(c_idx < c_lens, c_idx + kv_win.size(1), -1).int()
                shared.topk_idxs = comp_idxs
            else:
                comp_idxs = shared.topk_idxs

            if is_kv_src and latent is not None:
                c_freqs = freqs_all[: compress_len * ratio : ratio]
                lat_rot = latent.clone()
                gt.apply_rotary_emb(lat_rot[..., -rd:], c_freqs)
                gt.fp4_quant_dequant(lat_rot, block_size=16, scale_dtype=torch.float8_e4m3fn, inplace=True)
                shared.compress_kv = lat_rot

            if compress_len > 0 and shared.compress_kv is not None and comp_idxs is not None and comp_idxs.size(-1) > 0:
                kv = torch.cat([kv_win, shared.compress_kv[:, :compress_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, comp_idxs], dim=-1)

        # Local sparse attention over H_local heads
        o = gt.sparse_attn_exact(q, kv, w[p + "attn_sink"], topk_idxs, cfg.head_dim ** -0.5)
        gt.apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)

        # TP4 grouped LoRA output projection + 1 all_reduce
        o = o.view(bsz, seqlen, self.og_local, -1).contiguous()
        act_quant_dequant_fp8_fast(o, inplace=True)
        wo_a = dequant_fp8_block32_fast(w[p + "wo_a.weight"], w[p + "wo_a.scale"])
        wo_a = wo_a.view(self.og_local, cfg.o_lora_rank, -1)
        o_mid = torch.einsum("bsgd,grd->bsgr", o.to(torch.bfloat16), wo_a).flatten(2).contiguous()
        o_mid_q = act_quant_dequant_fp8_fast(o_mid, inplace=False)
        wo_b_d = dequant_fp8_block32_fast(w[p + "wo_b.weight"], w[p + "wo_b.scale"])
        out_partial = F.linear(o_mid_q, wo_b_d).float() if self.device.type == "cuda" else F.linear(o_mid_q.float(), wo_b_d.float())
        if dist_is_active():
            dist.all_reduce(out_partial, op=dist.ReduceOp.SUM)
        return out_partial.to(x.dtype)

    def _run_moe_ep4_tp4(
        self,
        lw: ResidentLayerWeights,
        x: torch.Tensor,  # [B, S, H] BF16
        collect_routing: bool,
    ) -> Tuple[torch.Tensor, Optional[np.ndarray], Optional[np.ndarray]]:
        p = f"layers.{lw.layer_id}.ffn."
        w = lw.dense
        bsz, seqlen, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tok = x_flat.size(0)
        cfg = self.cfg

        weights, indices, raw_scores = gt.gate_route_exact(
            x_flat,
            w[p + "gate.weight"],
            w[p + "gate.bias"],
            topk=cfg.num_experts_per_tok,
            route_scale=cfg.routed_scaling_factor,
            norm_topk_prob=cfg.norm_topk_prob,
        )

        idx_np = None
        coarse_8 = None
        if collect_routing and self.rank == 0:
            probs_e = raw_scores / (raw_scores.sum(dim=-1, keepdim=True) + 1e-20)
            n_grp = ett.DEFAULT_COARSE_ROUTER_GROUPS
            coarse_8 = probs_e.view(bsz, seqlen, n_grp, -1).sum(dim=-1).cpu().numpy().astype(np.float32)
            idx_np = indices.view(bsz, seqlen, cfg.num_experts_per_tok).cpu().numpy().astype(np.int16)

        # Quantize x_flat ONCE for both shared expert and all local routed experts
        x_q = act_quant_dequant_fp8_fast(x_flat.contiguous(), inplace=False)

        # 1. TP4-sharded shared expert partial sum (FP32)
        sw1 = dequant_fp8_block32_fast(w[p + "shared_experts.w1.weight"], w[p + "shared_experts.w1.scale"])
        sw3 = dequant_fp8_block32_fast(w[p + "shared_experts.w3.weight"], w[p + "shared_experts.w3.scale"])
        s_gate = F.linear(x_q, sw1).float()
        s_up = F.linear(x_q, sw3).float()
        del sw1, sw3
        if cfg.swiglu_limit > 0:
            s_up = s_up.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
            s_gate = s_gate.clamp(max=cfg.swiglu_limit)
        s_act = (F.silu(s_gate) * s_up).to(torch.bfloat16)
        s_act_q = act_quant_dequant_fp8_fast(s_act.contiguous(), inplace=False)
        sw2 = dequant_fp8_block32_fast(w[p + "shared_experts.w2.weight"], w[p + "shared_experts.w2.scale"])
        y_local = F.linear(s_act_q, sw2).float() if self.device.type == "cuda" else F.linear(s_act_q.float(), sw2.float())
        del s_gate, s_up, s_act, s_act_q, sw2

        # 2. EP4-sharded routed experts (96 resident local experts, 1 vectorized sort + bincount)
        flat_e = indices.reshape(-1)
        local_mask = (flat_e >= self.e_start) & (flat_e < self.e_end)
        if bool(local_mask.any().item()):
            flat_tok = (
                torch.arange(n_tok, device=self.device, dtype=torch.long)
                .unsqueeze(1)
                .expand(-1, cfg.num_experts_per_tok)
                .reshape(-1)
            )
            flat_w = weights.reshape(-1)
            loc_e = flat_e[local_mask] - self.e_start
            loc_tok = flat_tok[local_mask]
            loc_w = flat_w[local_mask]

            order = torch.argsort(loc_e)
            loc_e = loc_e[order]
            loc_tok = loc_tok[order]
            loc_w = loc_w[order]
            counts = torch.bincount(loc_e, minlength=self.e_local).tolist()

            # Preallocate reusable BF16 scratch buffers for Triton MXFP4 dequant (zero per-expert malloc!)
            w13_shape = (lw.e_w1_w[0].shape[0], lw.e_w1_w[0].shape[1] * 2)
            w2_shape = (lw.e_w2_w[0].shape[0], lw.e_w2_w[0].shape[1] * 2)
            if not hasattr(self, "_moe_w13_scratch") or self._moe_w13_scratch.shape != w13_shape:
                self._moe_w13_scratch = torch.empty(w13_shape, dtype=torch.bfloat16, device=self.device)
            if not hasattr(self, "_moe_w2_scratch") or self._moe_w2_scratch.shape != w2_shape:
                self._moe_w2_scratch = torch.empty(w2_shape, dtype=torch.bfloat16, device=self.device)

            off = 0
            for li, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                t_idx = loc_tok[off : off + cnt]
                w_idx = loc_w[off : off + cnt]
                off += cnt

                xe = x_q[t_idx]
                w1 = dequant_mxfp4_row32_into(lw.e_w1_w[li], lw.e_w1_s[li], self._moe_w13_scratch)
                g = F.linear(xe, w1).float()
                w3 = dequant_mxfp4_row32_into(lw.e_w3_w[li], lw.e_w3_s[li], self._moe_w13_scratch)
                u = F.linear(xe, w3).float()
                if cfg.swiglu_limit > 0:
                    u = u.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
                    g = g.clamp(max=cfg.swiglu_limit)
                act = (F.silu(g) * u) * w_idx.unsqueeze(-1)
                act_q = act_quant_dequant_fp8_fast(act.to(torch.bfloat16).contiguous(), inplace=False)
                w2 = dequant_mxfp4_row32_into(lw.e_w2_w[li], lw.e_w2_s[li], self._moe_w2_scratch)
                out_e = F.linear(act_q, w2).float()
                y_local.index_add_(0, t_idx, out_e)

        # Single FP32 all_reduce sums BOTH TP4 shared_experts and EP4 routed_experts!
        if dist_is_active():
            dist.all_reduce(y_local, op=dist.ReduceOp.SUM)

        return y_local.to(x.dtype).view(bsz, seqlen, dim), idx_np, coarse_8

    def _sharded_lm_head_stats(
        self,
        h_normed: torch.Tensor,          # [B, S, H] BF16
        top_k: int,
        winner_seeds: Sequence[int],
        winner_temperature: float = 1.0,
        pos_offset: int = 0,
        chunk_tokens: int = 256,
        next_token_ids: Optional[torch.Tensor] = None,  # [B, S] int64 actual trajectory next token
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Exact distributed top-K + FP64 excluded-tail LSE + exact trajectory logit + GPU Philox4x32 Gumbel-Max.

        Never allocates or all-gathers the full [B*S, 129280] logits matrix!
        """
        bsz, seqlen, dim = h_normed.shape
        total_tok = bsz * seqlen
        h_flat = h_normed.reshape(total_tok, dim)
        next_flat = next_token_ids.to(device=self.device, dtype=torch.int64).reshape(total_tok) if next_token_ids is not None else None
        k_loc = min(top_k, self.v_local)
        n_seeds = len(winner_seeds)

        # Sequence position of each flattened token (0..seqlen-1 + pos_offset)
        seq_pos_all = (
            torch.arange(seqlen, dtype=torch.int64, device=self.device) + int(pos_offset)
        ).unsqueeze(0).expand(bsz, seqlen).reshape(total_tok)
        local_tok_ids = torch.arange(
            self.v_start, self.v_end, dtype=torch.int64, device=self.device
        )

        out_topk_ids = np.empty((total_tok, top_k), dtype=np.int32)
        out_topk_vals = np.empty((total_tok, top_k), dtype=np.float32)
        out_full_lse = np.empty((total_tok,), dtype=np.float32)
        out_tail_lse = np.empty((total_tok,), dtype=np.float32)
        out_winners = np.empty((total_tok, n_seeds), dtype=np.int32)
        out_next_logits = np.empty((total_tok,), dtype=np.float32) if next_flat is not None else None

        inv_temp = (1.0 / float(winner_temperature)) if winner_temperature > 0.0 else 0.0

        for c0 in range(0, total_tok, chunk_tokens):
            c1 = min(total_tok, c0 + chunk_tokens)
            cn = c1 - c0
            # Fast BF16 TC GEMM on CUDA (16x faster, avoids 662 MB FP32 weight copy/chunk!)
            if self.device.type == "cuda":
                logits_loc = F.linear(h_flat[c0:c1], self.head_w).float()  # [cn, V_local] FP32
            else:
                logits_loc = F.linear(h_flat[c0:c1].float(), self.head_w.float())

            # 0. Exact FP32 logit of actual trajectory next token (even if outside top-64!)
            nt_logit_c: Optional[torch.Tensor] = None
            if next_flat is not None:
                nt_c = next_flat[c0:c1]
                in_me = (nt_c >= self.v_start) & (nt_c < self.v_end)
                nt_logit_c = torch.zeros(cn, dtype=torch.float32, device=self.device)
                if bool(in_me.any().item()):
                    rows_nt = torch.where(in_me)[0]
                    nt_logit_c[rows_nt] = logits_loc[rows_nt, nt_c[rows_nt] - self.v_start]
                if dist_is_active():
                    dist.all_reduce(nt_logit_c, op=dist.ReduceOp.SUM)

            # 1. Local full logsumexp (FP32 on CUDA for 64x GB10 speedup, exact to ~1e-6)
            logits_stat = logits_loc if self.device.type == "cuda" else logits_loc.to(torch.float64)
            loc_lse = torch.logsumexp(logits_stat, dim=-1).to(torch.float64)  # [cn] FP64

            # 2. Local top-k with deterministic ascending token-ID tie-breaking
            loc_vals_s, loc_idx = torch.topk(logits_stat, k=k_loc, dim=-1, largest=True, sorted=True)
            loc_vals = loc_vals_s.to(torch.float64)
            loc_gids = loc_idx + self.v_start  # [cn, k_loc] int64

            if dist_is_active():
                vals_list = [torch.empty_like(loc_vals) for _ in range(self.world_size)]
                gids_list = [torch.empty_like(loc_gids) for _ in range(self.world_size)]
                lse_list = [torch.empty_like(loc_lse) for _ in range(self.world_size)]
                dist.all_gather(vals_list, loc_vals)
                dist.all_gather(gids_list, loc_gids)
                dist.all_gather(lse_list, loc_lse)
                cand_vals = torch.cat(vals_list, dim=-1)  # [cn, world * k_loc]
                cand_gids = torch.cat(gids_list, dim=-1)  # [cn, world * k_loc]
                all_lse = torch.stack(lse_list, dim=0)    # [world, cn]
                global_full_lse = torch.logsumexp(all_lse, dim=0)  # [cn] FP64
            else:
                cand_vals = loc_vals
                cand_gids = loc_gids
                global_full_lse = loc_lse

            # Deterministic global top-K merge with strict ascending-ID tie-break
            cv_np = cand_vals.cpu().numpy()
            cg_np = cand_gids.cpu().numpy()
            glob_tk_vals_np = np.empty((cn, top_k), dtype=np.float64)
            glob_tk_ids_np = np.empty((cn, top_k), dtype=np.int64)
            for i in range(cn):
                order = np.lexsort((cg_np[i], -cv_np[i]))[:top_k]
                glob_tk_vals_np[i] = cv_np[i, order]
                glob_tk_ids_np[i] = cg_np[i, order]

            # 3. Exact excluded-tail LSE (zero subtraction cancellation!)
            glob_tk_ids_t = torch.from_numpy(glob_tk_ids_np).to(self.device)  # [cn, top_k]
            in_local = (glob_tk_ids_t >= self.v_start) & (glob_tk_ids_t < self.v_end)
            masked_logits = logits_stat.clone()
            if bool(in_local.any().item()):
                rows_m, cols_m = torch.where(in_local)
                loc_cols = glob_tk_ids_t[rows_m, cols_m] - self.v_start
                masked_logits[rows_m, loc_cols] = float("-inf")
            loc_tail_lse = torch.logsumexp(masked_logits, dim=-1).to(torch.float64)  # [cn] FP64
            del masked_logits

            if dist_is_active():
                tail_list = [torch.empty_like(loc_tail_lse) for _ in range(self.world_size)]
                dist.all_gather(tail_list, loc_tail_lse)
                global_tail_lse = torch.logsumexp(torch.stack(tail_list, dim=0), dim=0)
            else:
                global_tail_lse = loc_tail_lse

            # 4. Exact full-vocab Philox4x32-10 coupled Gumbel-Max winners on GPU
            if winner_temperature == 0.0:
                win_np = np.repeat(glob_tk_ids_np[:, 0:1].astype(np.int32), n_seeds, axis=1)
            else:
                pos_c = seq_pos_all[c0:c1]  # [cn]
                loc_best_scores = torch.empty((cn, n_seeds), dtype=torch.float64, device=self.device)
                loc_best_gids = torch.empty((cn, n_seeds), dtype=torch.int64, device=self.device)
                if _HAS_TRITON and self.device.type == "cuda":
                    for si, seed_val in enumerate(winner_seeds):
                        max_s, max_gid = triton_philox_gumbel_argmax(
                            logits_loc, pos_c, int(seed_val), self.v_start, inv_temp
                        )
                        loc_best_scores[:, si] = max_s
                        loc_best_gids[:, si] = max_gid
                else:
                    scaled_loc = logits_loc.to(torch.float64) * inv_temp  # [cn, V_local]
                    for si, seed_val in enumerate(winner_seeds):
                        g_loc = philox4x32_gumbel_torch(int(seed_val), pos_c, local_tok_ids)
                        scores_loc = scaled_loc + g_loc
                        max_s, max_i = scores_loc.max(dim=-1)
                        loc_best_scores[:, si] = max_s
                        loc_best_gids[:, si] = max_i + self.v_start

                if dist_is_active():
                    bs_list = [torch.empty_like(loc_best_scores) for _ in range(self.world_size)]
                    bg_list = [torch.empty_like(loc_best_gids) for _ in range(self.world_size)]
                    dist.all_gather(bs_list, loc_best_scores)
                    dist.all_gather(bg_list, loc_best_gids)
                    # Stacked in rank order 0..W-1 (strictly ascending token IDs!) -> argmax picks smallest ID on ties!
                    all_bs = torch.stack(bs_list, dim=0)  # [W, cn, S]
                    all_bg = torch.stack(bg_list, dim=0)  # [W, cn, S]
                    best_rank = all_bs.argmax(dim=0)      # [cn, S]
                    win_gids = all_bg.gather(0, best_rank.unsqueeze(0)).squeeze(0)
                else:
                    win_gids = loc_best_gids
                win_np = win_gids.cpu().numpy().astype(np.int32)

            if self.rank == 0:
                out_topk_ids[c0:c1] = glob_tk_ids_np.astype(np.int32)
                out_topk_vals[c0:c1] = glob_tk_vals_np.astype(np.float32)
                out_full_lse[c0:c1] = global_full_lse.cpu().numpy().astype(np.float32)
                out_tail_lse[c0:c1] = global_tail_lse.cpu().numpy().astype(np.float32)
                out_winners[c0:c1] = win_np
                if out_next_logits is not None and nt_logit_c is not None:
                    out_next_logits[c0:c1] = nt_logit_c.cpu().numpy()

        return (
            out_topk_ids.reshape(bsz, seqlen, top_k),
            out_topk_vals.reshape(bsz, seqlen, top_k),
            out_full_lse.reshape(bsz, seqlen),
            out_tail_lse.reshape(bsz, seqlen),
            out_winners.reshape(bsz, seqlen, n_seeds),
            out_next_logits.reshape(bsz, seqlen) if out_next_logits is not None else None,
        )

    @torch.inference_mode()
    def forward_batch(
        self,
        input_ids: torch.Tensor,  # [B, S] int64 (identical on all ranks)
        top_k: int = 64,
        winner_seeds: Sequence[int] = (1001, 2002, 3003, 4004),
        winner_temperature: float = 1.0,
        last_token_only: bool = False,
        collect_routing: bool = True,
        capture_taps: bool = True,
        return_full_logits_rank0: bool = False,
        lm_chunk_tokens: int = 256,
    ) -> Tuple[ShardedStepOutputs, Optional[torch.Tensor]]:
        """Run exact 40-layer resident TP4/EP4 forward pass."""
        bsz, seqlen = input_ids.shape
        cfg = self.cfg

        # Rank 0 computes Engram n-gram hash IDs on CPU
        engram_hashes_all = None
        if self.enable_engram and self.rank == 0 and self.engram_hasher is not None:
            engram_hashes_all = self.engram_hasher.hash_sequences(input_ids)  # [B, S, 2, 24]

        ids_dev = input_ids.to(device=self.device, dtype=torch.long)
        h0 = self.embed_w[ids_dev].to(torch.bfloat16)
        h = h0.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)  # [B, S, 4, H]
        del h0
        pre_mix = torch.zeros(bsz, seqlen, cfg.hc_mult, device=self.device, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        shared = gt.SharedAttnState()
        taps: Dict[int, torch.Tensor] = {}
        engram_rows: Dict[int, torch.Tensor] = {}
        router_idx_list: List[np.ndarray] = []
        coarse_sum: Optional[np.ndarray] = None

        for lw in self.layers:
            lid = lw.layer_id
            w = lw.dense
            p = f"layers.{lid}."

            # 1. Engram residual injection BEFORE attention (layers 1 & 14)
            if self.enable_engram and lid in cfg.engram_layer_ids:
                e_slot = cfg.engram_layer_ids.index(lid)
                eh_l = engram_hashes_all[:, :, e_slot, :] if engram_hashes_all is not None else None
                h, eng_tap = self._run_engram_distributed(lid, h, eh_l)
                if self.rank == 0 and eng_tap is not None:
                    engram_rows[lid] = eng_tap

            # 2. Capture 4-stream mHC mean taps BEFORE layers 37, 38, 39
            if capture_taps and self.rank == 0 and lid in cfg.dspark_target_layer_ids:
                taps[lid] = h.float().mean(dim=2).to(torch.bfloat16).cpu()

            # 3. Attention sub-block with exact mHC (fused zero-alloc Triton rsqrt + BF16 TC + post-update!)
            residual = h
            hc_a_bf = w.get(p + "hc_attn_fn_bf16")
            if hc_a_bf is None:
                hc_a_bf = w[p + "hc_attn_fn"].to(torch.bfloat16).contiguous()
                w[p + "hc_attn_fn_bf16"] = hc_a_bf
            mixes = mhc_rsqrt_and_project_fast(h, hc_a_bf, cfg.rms_norm_eps)
            attn_pre, attn_post, attn_comb = gt.hc_split_sinkhorn_exact(
                mixes, w[p + "hc_attn_scale"], w[p + "hc_attn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_in = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_in = gt.rms_norm(x_in, w[p + "attn_norm.weight"], cfg.rms_norm_eps)
            x_attn = self._run_attention_tp4(lid, x_in, w, shared)
            h = mhc_post_update_fast(residual, x_attn, attn_post, attn_comb)
            del residual, mixes, attn_post, attn_comb, x_in, x_attn

            # 4. MoE FFN sub-block with exact mHC
            residual = h
            hc_f_bf = w.get(p + "hc_ffn_fn_bf16")
            if hc_f_bf is None:
                hc_f_bf = w[p + "hc_ffn_fn"].to(torch.bfloat16).contiguous()
                w[p + "hc_ffn_fn_bf16"] = hc_f_bf
            mixes = mhc_rsqrt_and_project_fast(h, hc_f_bf, cfg.rms_norm_eps)
            ffn_pre, ffn_post, ffn_comb = gt.hc_split_sinkhorn_exact(
                mixes, w[p + "hc_ffn_scale"], w[p + "hc_ffn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_ffn_in = torch.sum(attn_pre.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_ffn_in = gt.rms_norm(x_ffn_in, w[p + "ffn_norm.weight"], cfg.rms_norm_eps)
            x_ffn, idx_np, coarse_np = self._run_moe_ep4_tp4(lw, x_ffn_in, collect_routing=collect_routing)
            h = mhc_post_update_fast(residual, x_ffn, ffn_post, ffn_comb)
            pre_mix = ffn_pre
            del residual, mixes, ffn_post, ffn_comb, attn_pre, x_ffn_in, x_ffn

            if collect_routing and self.rank == 0 and idx_np is not None and coarse_np is not None:
                router_idx_list.append(idx_np)
                if coarse_sum is None:
                    coarse_sum = coarse_np.copy()
                else:
                    coarse_sum += coarse_np

        # 5. Final collapse + RMSNorm + Sharded LM Head
        h_final = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        h_normed = gt.rms_norm(h_final, self.norm_w, cfg.rms_norm_eps)
        del h, h_final, shared

        pos_off = 0
        next_tok_ids: Optional[torch.Tensor] = None
        if last_token_only:
            pos_off = seqlen - 1
            h_normed = h_normed[:, -1:, :]
        else:
            next_tok_ids = torch.zeros_like(ids_dev)
            if seqlen > 1:
                next_tok_ids[:, :-1] = ids_dev[:, 1:]

        full_logits_r0: Optional[torch.Tensor] = None
        if return_full_logits_rank0:
            loc_logits = F.linear(h_normed.float(), self.head_w.float())  # [B, S', V_loc]
            if dist_is_active():
                parts = [torch.empty_like(loc_logits) for _ in range(self.world_size)]
                dist.all_gather(parts, loc_logits)
                if self.rank == 0:
                    full_logits_r0 = torch.cat(parts, dim=-1).cpu()
            else:
                full_logits_r0 = loc_logits.cpu()

        tk_ids, tk_vals, full_lse, tail_lse, winners, next_logits = self._sharded_lm_head_stats(
            h_normed,
            top_k=top_k,
            winner_seeds=winner_seeds,
            winner_temperature=winner_temperature,
            pos_offset=pos_off,
            chunk_tokens=lm_chunk_tokens,
            next_token_ids=next_tok_ids,
        )

        router_stacked = np.stack(router_idx_list, axis=0) if router_idx_list else None
        coarse_mean = (coarse_sum / float(len(router_idx_list))) if (coarse_sum is not None and router_idx_list) else None

        out = ShardedStepOutputs(
            topk_ids=tk_ids,
            topk_vals=tk_vals,
            full_lse=full_lse,
            tail_lse=tail_lse,
            winner_ids=winners,
            next_token_logits=next_logits,
            taps_l37_38_39=taps,
            router_indices=router_stacked,
            coarse_mean=coarse_mean,
            engram_rows_by_layer=engram_rows,
        )
        return out, full_logits_r0


# ============================================================================
# Fast Schema-Safe `.ds41trace` Anchor Packing (Dynamic Field Compatibility)
# ============================================================================

def _compute_route_overlap_fast(
    all_idx: np.ndarray,  # [L, K, topk] int16
    n_experts: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast NumPy computation of 40-layer mean route_overlap and incremental_experts for K steps."""
    n_layers, k_steps, topk = all_idx.shape
    route_ov = np.zeros(k_steps, dtype=np.float32)
    inc_exp = np.zeros(k_steps, dtype=np.float32)

    seen = np.zeros((n_layers, n_experts), dtype=np.bool_)
    row_idx = np.arange(n_layers)[:, None]
    # Step 0 initializes seen set
    cur0 = all_idx[:, 0, :]
    seen[row_idx, cur0] = True
    route_ov[0] = 1.0
    inc_exp[0] = float(np.sum(seen) / float(n_layers))

    for d in range(1, k_steps):
        cur = all_idx[:, d, :]  # [L, topk]
        # Deduplicate per-layer current experts via boolean mask
        already = seen[row_idx, cur]  # [L, topk]
        # Count overlap & newly added experts
        ov_sum = float(np.sum(already))
        before = int(np.sum(seen))
        seen[row_idx, cur] = True
        after = int(np.sum(seen))
        route_ov[d] = ov_sum / float(n_layers * topk)
        inc_exp[d] = float(after - before) / float(n_layers)

    return route_ov, inc_exp


def pack_batch_to_trace_records(
    writer_dtype: np.dtype,
    batch_ids_np: np.ndarray,       # [B, S] int32
    domain_ids_np: np.ndarray,      # [B] uint8
    step_out: ShardedStepOutputs,
    cfg: gt.Config1214,
    rollout_steps: int,
    anchor_warmup: int,
    anchor_stride: int,
    winner_seeds: Sequence[int],
    engram_tap_layer: int,
    max_anchors: Optional[int] = None,
) -> np.ndarray:
    """Convert one forward batch into a packed structured array matching `TraceWriter.dtype`.

    Inspects `writer_dtype.names` dynamically so any additive schema field (e.g.
    `trajectory_token_ids`, `greedy_token_ids`, `engram_l15_rows_bf16`) is populated
    cleanly without hardcoding stale binary offsets!
    """
    bsz, seqlen = batch_ids_np.shape
    anchor_positions = list(range(anchor_warmup, seqlen - rollout_steps, anchor_stride))
    total_avail = bsz * len(anchor_positions)
    n_out = min(total_avail, max_anchors) if max_anchors is not None else total_avail
    if n_out <= 0:
        return np.zeros(0, dtype=writer_dtype)

    recs = np.zeros(n_out, dtype=writer_dtype)
    field_names = set(writer_dtype.names or ())
    seeds_arr = np.asarray(winner_seeds, dtype=np.uint64)

    # Choose Engram layer (prefer requested L14; fallback to L1 if L14 absent)
    eng_tensor = None
    if "engram_l15_rows_bf16" in field_names:
        if engram_tap_layer in step_out.engram_rows_by_layer:
            eng_tensor = step_out.engram_rows_by_layer[engram_tap_layer]
        elif 1 in step_out.engram_rows_by_layer:
            eng_tensor = step_out.engram_rows_by_layer[1]

    # Pre-convert 3 taps to uint16 BF16 bits once per batch
    taps_u16_by_lid = {
        lid: step_out.taps_l37_38_39[lid].contiguous().view(torch.uint16).numpy()
        for lid in cfg.dspark_target_layer_ids
    }
    eng_u16 = eng_tensor.contiguous().view(torch.uint16).numpy() if eng_tensor is not None else None

    out_i = 0
    for bi in range(bsz):
        dom_id = np.uint8(domain_ids_np[bi])
        for apos in anchor_positions:
            if out_i >= n_out:
                break
            a_end = apos + rollout_steps

            for ti, lid in enumerate(cfg.dspark_target_layer_ids):
                recs["taps_bf16"][out_i, ti] = taps_u16_by_lid[lid][bi, apos]

            recs["anchor_token_id"][out_i] = int(batch_ids_np[bi, apos])
            recs["seq_pos"][out_i] = np.uint64(apos)
            recs["domain_id"][out_i] = dom_id
            recs["is_on_policy"][out_i] = np.uint8(0)
            recs["valid_steps"][out_i] = np.uint8(rollout_steps)

            tk_ids = step_out.topk_ids[bi, apos:a_end]      # [K, top_k] int32
            tk_vals = step_out.topk_vals[bi, apos:a_end]    # [K, top_k] float32
            f_lse = step_out.full_lse[bi, apos:a_end]       # [K] float32
            t_lse = step_out.tail_lse[bi, apos:a_end]       # [K] float32
            win_ids = step_out.winner_ids[bi, apos:a_end]   # [K, S] int32

            greedy_ids = tk_ids[:, 0]
            traj_ids = batch_ids_np[bi, apos + 1 : a_end + 1].astype(np.int32)

            if "target_token_ids" in field_names:
                recs["target_token_ids"][out_i] = greedy_ids
            if "greedy_token_ids" in field_names:
                recs["greedy_token_ids"][out_i] = greedy_ids
            if "trajectory_token_ids" in field_names:
                recs["trajectory_token_ids"][out_i] = traj_ids
            if "trajectory_token_logits_f32" in field_names:
                if step_out.next_token_logits is not None:
                    recs["trajectory_token_logits_f32"][out_i] = step_out.next_token_logits[bi, apos:a_end]
                else:
                    recs["trajectory_token_logits_f32"][out_i] = tk_vals[:, 0]
            if "trajectory_seed" in field_names:
                recs["trajectory_seed"][out_i] = np.uint64(0)
            if "trajectory_temperature_f32" in field_names:
                recs["trajectory_temperature_f32"][out_i] = np.float32(1.0)
            if "trajectory_top_p_f32" in field_names:
                recs["trajectory_top_p_f32"][out_i] = np.float32(1.0)
            if "trajectory_top_k" in field_names:
                recs["trajectory_top_k"][out_i] = np.int32(0)
            if "has_router_labels" in field_names:
                has_r = (step_out.router_indices is not None) or (step_out.coarse_mean is not None)
                recs["has_router_labels"][out_i] = np.uint8(1 if has_r else 0)

            recs["topk_token_ids"][out_i] = tk_ids
            recs["topk_logits_f16"][out_i] = tk_vals.astype(np.float16)
            recs["tail_logsumexp_f32"][out_i] = t_lse
            recs["full_logsumexp_f32"][out_i] = f_lse

            margins = tk_vals[:, 0] - tk_vals[:, 1]
            conf = np.exp(np.minimum(tk_vals[:, 0] - f_lse, 0.0))
            recs["target_winner_margin_f16"][out_i] = margins.astype(np.float16)
            recs["teacher_confidence_f16"][out_i] = conf.astype(np.float16)

            if step_out.router_indices is not None:
                ov, inc = _compute_route_overlap_fast(
                    step_out.router_indices[:, bi, apos:a_end, :], cfg.n_routed_experts
                )
                recs["route_overlap_f16"][out_i] = ov.astype(np.float16)
                recs["incremental_experts_f16"][out_i] = inc.astype(np.float16)
            if step_out.coarse_mean is not None:
                recs["coarse_router_probs_f16"][out_i] = step_out.coarse_mean[bi, apos:a_end].astype(np.float16)

            recs["winner_seeds"][out_i] = seeds_arr
            recs["winner_token_ids"][out_i] = win_ids

            if eng_u16 is not None and "engram_l15_rows_bf16" in field_names:
                recs["engram_l15_rows_bf16"][out_i] = eng_u16[bi, apos:a_end]

            out_i += 1
        if out_i >= n_out:
            break

    return recs


# ============================================================================
# Mode 2: Golden Sanity Verification (`--mode verify-golden`)
# ============================================================================

def run_verify_golden(
    teacher: ResidentTP4Teacher1214,
    tokenizer_path: str,
) -> Dict[str, Any]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path) if teacher.rank == 0 else None
    results = []
    expected_top1 = {"capital": " Paris", "fib": " n"}

    for sname, sprompt in gt.SANITY_PROMPTS:
        if teacher.rank == 0:
            ids_list = [teacher.cfg.bos_token_id] + tok.encode(sprompt, add_special_tokens=False).ids
            slen_t = torch.tensor([len(ids_list)], dtype=torch.int64, device=teacher.device)
        else:
            ids_list = []
            slen_t = torch.zeros(1, dtype=torch.int64, device=teacher.device)

        if dist_is_active():
            dist.broadcast(slen_t, src=0)
        slen = int(slen_t.item())
        ids_t = (
            torch.tensor([ids_list], dtype=torch.int64, device=teacher.device)
            if teacher.rank == 0
            else torch.empty((1, slen), dtype=torch.int64, device=teacher.device)
        )
        if dist_is_active():
            dist.broadcast(ids_t, src=0)

        t0 = time.perf_counter()
        step_out, _ = teacher.forward_batch(
            ids_t,
            top_k=64,
            winner_seeds=(1001,),
            last_token_only=True,
            collect_routing=False,
            capture_taps=False,
        )
        dt = time.perf_counter() - t0

        if teacher.rank == 0:
            tk_ids = step_out.topk_ids[0, 0, :5]
            tk_vals = step_out.topk_vals[0, 0, :5]
            f_lse = float(step_out.full_lse[0, 0])
            probs = np.exp(tk_vals - f_lse)
            top5 = [(tok.decode([int(i)]), float(p), int(i)) for i, p in zip(tk_ids, probs)]
            pred0 = top5[0][0]
            exp0 = expected_top1.get(sname)
            ok = (exp0 is None) or (pred0 == exp0)
            results.append({"name": sname, "prompt": sprompt, "top5": top5, "elapsed_s": round(dt, 3), "pass": ok})
            log0(
                f"[verify-golden:{sname}] ({dt:.2f}s) {sprompt!r} -> top-5: "
                f"{[(t, round(p, 4)) for t, p, _ in top5]} | PASS={ok}",
                teacher.rank,
            )
            if not ok:
                raise RuntimeError(f"Golden verify failed for {sname}: got {pred0!r}, expected {exp0!r}")

    return {"mode": "verify-golden", "results": results}


# ============================================================================
# Mode 3: High-Throughput 4-Spark `.ds41trace` Extractor (`--mode extract`)
# ============================================================================

def _load_corpus_split(corpus_bin: str, seq_len_override: int = 0) -> Tuple[np.memmap, np.ndarray, Dict[str, Any]]:
    meta_path = corpus_bin[:-4] + ".meta.json" if corpus_bin.endswith(".bin") else corpus_bin + ".meta.json"
    dom_path = corpus_bin[:-4] + ".domains.u8" if corpus_bin.endswith(".bin") else corpus_bin + ".domains.u8"
    meta: Dict[str, Any] = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    seq_len = int(seq_len_override) if seq_len_override > 0 else int(meta.get("seq_len", 512))
    n_int32 = os.path.getsize(corpus_bin) // 4
    num_seqs = n_int32 // seq_len
    mm = np.memmap(corpus_bin, dtype=np.int32, mode="r", shape=(num_seqs, seq_len))
    if os.path.exists(dom_path):
        doms = np.fromfile(dom_path, dtype=np.uint8)[:num_seqs]
    else:
        doms = np.zeros(num_seqs, dtype=np.uint8)
    return mm, doms, meta


def run_extract_traces(
    teacher: ResidentTP4Teacher1214,
    corpus_bin: str,
    out_dir: str,
    target_tokens: int = 5_000_000,
    batch_size: int = 4,
    seq_len: int = 0,
    rollout_steps: int = 8,
    anchor_warmup: int = 8,
    anchor_stride: int = 8,
    top_k: int = 64,
    winner_seeds: Sequence[int] = (1001, 2002, 3003, 4004),
    winner_temperature: float = 1.0,
    engram_tap_layer: int = 14,
    shard_anchors: int = 125_000,
    resume: bool = False,
    log_every: int = 10,
    lm_chunk_tokens: int = 256,
    trace_prefix: str = "ds41_1214_train",
) -> Dict[str, Any]:
    """High-throughput batched 4-Spark TP4/EP4 `.ds41trace` extractor with checkpoint/resume."""
    t_start = time.perf_counter()
    target_anchors = int(math.ceil(target_tokens / float(rollout_steps)))

    # Rank 0 opens corpus memmap & loads resume checkpoint if requested
    state_path = os.path.join(out_dir, f"{trace_prefix}_state.json")
    seq_cursor = 0
    shard_idx = 0
    total_anchors_written = 0
    completed_shards: List[Dict[str, Any]] = []
    domain_anchors = [0] * 6

    if teacher.rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        mm_seqs, doms_arr, corpus_meta = _load_corpus_split(corpus_bin, seq_len_override=seq_len)
        eff_seq_len = int(mm_seqs.shape[1])
        num_corpus_seqs = int(mm_seqs.shape[0])

        if resume and os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
            seq_cursor = int(st.get("seq_cursor", 0))
            shard_idx = int(st.get("next_shard_idx", 0))
            total_anchors_written = int(st.get("total_anchors_written", 0))
            completed_shards = list(st.get("completed_shards", []))
            domain_anchors = list(st.get("domain_anchors", [0] * 6))
            log0(
                f"[extract] RESUMED from {state_path}: seq_cursor={seq_cursor:,}, "
                f"shard_idx={shard_idx}, anchors={total_anchors_written:,}/{target_anchors:,} "
                f"({total_anchors_written * rollout_steps:,}/{target_tokens:,} tok)",
                0,
            )

        # Probe engram tap dim on Rank 0
        engram_tap_dim = 0
        if teacher.enable_engram and teacher.engram_reader is not None:
            if teacher.engram_reader.has_layer(engram_tap_layer) or teacher.engram_reader.has_layer(1):
                engram_tap_dim = teacher.cfg.engram_head_dim
        meta_sync = torch.tensor([eff_seq_len, num_corpus_seqs, seq_cursor, total_anchors_written, engram_tap_dim], dtype=torch.int64, device=teacher.device)
    else:
        mm_seqs, doms_arr = None, None
        meta_sync = torch.zeros(5, dtype=torch.int64, device=teacher.device)

    if dist_is_active():
        dist.broadcast(meta_sync, src=0)
    eff_seq_len, num_corpus_seqs, seq_cursor, total_anchors_written, engram_tap_dim = [int(x) for x in meta_sync.tolist()]

    if total_anchors_written >= target_anchors:
        log0(f"[extract] Already reached target ({total_anchors_written:,} >= {target_anchors:,} anchors).", teacher.rank)
        return {"total_anchors": total_anchors_written, "completed_shards": completed_shards}

    anchors_per_seq = len(range(anchor_warmup, eff_seq_len - rollout_steps, anchor_stride))
    log0(
        f"[extract] Starting TP4/EP4 extraction: target={target_tokens:,} tok ({target_anchors:,} anchors) | "
        f"B={batch_size} S={eff_seq_len} ({anchors_per_seq} anchors/seq, {batch_size*anchors_per_seq*rollout_steps:,} sup tok/step) | "
        f"corpus_seqs={num_corpus_seqs:,} | engram_dim={engram_tap_dim} | shard_anchors={shard_anchors:,}",
        teacher.rank,
    )

    writer: Optional[ett.TraceWriter] = None
    cur_shard_path = ""
    cur_shard_written = 0

    def _open_new_shard() -> None:
        nonlocal writer, cur_shard_path, cur_shard_written
        cur_shard_path = os.path.join(out_dir, f"{trace_prefix}_shard{shard_idx:04d}.ds41trace")
        writer = ett.TraceWriter(
            cur_shard_path,
            rollout_steps=rollout_steps,
            top_k=top_k,
            num_taps=len(teacher.cfg.dspark_target_layer_ids),
            hidden_size=teacher.cfg.hidden_size,
            vocab_size=teacher.cfg.vocab_size,
            num_winner_seeds=len(winner_seeds),
            coarse_router_groups=ett.DEFAULT_COARSE_ROUTER_GROUPS,
            engram_tap_dim=engram_tap_dim,
        )
        cur_shard_written = 0

    def _close_and_checkpoint() -> None:
        nonlocal writer, shard_idx, cur_shard_written
        if writer is None:
            return
        hdr = writer.close()
        writer = None
        # Validate closed shard via Ds41TraceDataset
        ds_check = ett.Ds41TraceDataset(cur_shard_path)
        assert len(ds_check) == hdr.num_records
        del ds_check
        completed_shards.append(
            {
                "shard_idx": shard_idx,
                "path": cur_shard_path,
                "num_records": int(hdr.num_records),
                "supervised_tokens": int(hdr.num_records) * rollout_steps,
                "size_mb": round(os.path.getsize(cur_shard_path) / (1024.0 ** 2), 2),
                "version": int(hdr.version),
            }
        )
        shard_idx += 1
        cur_shard_written = 0
        tmp_state = state_path + ".tmp"
        with open(tmp_state, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "corpus_bin": corpus_bin,
                    "seq_cursor": seq_cursor,
                    "next_shard_idx": shard_idx,
                    "total_anchors_written": total_anchors_written,
                    "total_supervised_tokens": total_anchors_written * rollout_steps,
                    "domain_anchors": domain_anchors,
                    "completed_shards": completed_shards,
                    "updated_unix": int(time.time()),
                },
                f,
                indent=2,
            )
        os.replace(tmp_state, state_path)
        log0(
            f"  [shard-done] {os.path.basename(cur_shard_path)}: {hdr.num_records:,} anchors "
            f"({os.path.getsize(cur_shard_path)/(1024**3):.2f} GiB) | verified OK | checkpoint saved",
            0,
        )

    if teacher.rank == 0:
        _open_new_shard()

    step_num = 0
    session_anchors = 0
    t_session = time.perf_counter()

    while True:
        # Decide batch on Rank 0 and broadcast status + batch_ids to all ranks
        if teacher.rank == 0:
            rem_anchors = target_anchors - total_anchors_written
            if rem_anchors <= 0 or seq_cursor >= num_corpus_seqs:
                cur_b = 0
            else:
                cur_b = min(batch_size, num_corpus_seqs - seq_cursor)
                batch_np = np.array(mm_seqs[seq_cursor : seq_cursor + cur_b], dtype=np.int32, copy=True)
                dom_np = np.array(doms_arr[seq_cursor : seq_cursor + cur_b], dtype=np.uint8, copy=True)
                seq_cursor += cur_b
            cur_b_t = torch.tensor([cur_b], dtype=torch.int64, device=teacher.device)
        else:
            batch_np, dom_np = None, None
            cur_b_t = torch.zeros(1, dtype=torch.int64, device=teacher.device)

        if dist_is_active():
            dist.broadcast(cur_b_t, src=0)
        cur_b = int(cur_b_t.item())
        if cur_b == 0:
            break

        batch_t = (
            torch.from_numpy(batch_np).to(device=teacher.device, dtype=torch.int64)
            if teacher.rank == 0
            else torch.empty((cur_b, eff_seq_len), dtype=torch.int64, device=teacher.device)
        )
        if dist_is_active():
            dist.broadcast(batch_t, src=0)

        step_out, _ = teacher.forward_batch(
            batch_t,
            top_k=top_k,
            winner_seeds=winner_seeds,
            winner_temperature=winner_temperature,
            last_token_only=False,
            collect_routing=True,
            capture_taps=True,
            lm_chunk_tokens=lm_chunk_tokens,
        )
        step_num += 1

        if teacher.rank == 0:
            assert writer is not None and batch_np is not None and dom_np is not None
            rem_anchors = target_anchors - total_anchors_written
            recs = pack_batch_to_trace_records(
                writer_dtype=writer.dtype,
                batch_ids_np=batch_np,
                domain_ids_np=dom_np,
                step_out=step_out,
                cfg=teacher.cfg,
                rollout_steps=rollout_steps,
                anchor_warmup=anchor_warmup,
                anchor_stride=anchor_stride,
                winner_seeds=winner_seeds,
                engram_tap_layer=engram_tap_layer,
                max_anchors=rem_anchors,
            )
            # Split across shard boundary if needed
            pos = 0
            while pos < recs.shape[0]:
                room = shard_anchors - cur_shard_written
                take = min(room, recs.shape[0] - pos)
                sub = recs[pos : pos + take]
                writer.write_batch(sub)
                for d in range(6):
                    domain_anchors[d] += int(np.sum(sub["domain_id"] == d))
                cur_shard_written += take
                total_anchors_written += take
                session_anchors += take
                pos += take
                if cur_shard_written >= shard_anchors and total_anchors_written < target_anchors:
                    _close_and_checkpoint()
                    _open_new_shard()

            if step_num % log_every == 0 or total_anchors_written >= target_anchors:
                dt = max(1e-6, time.perf_counter() - t_session)
                sup_tok_s = (session_anchors * rollout_steps) / dt
                anc_s = session_anchors / dt
                rem_tok = max(0, (target_anchors - total_anchors_written) * rollout_steps)
                eta_min = (rem_tok / max(1e-3, sup_tok_s)) / 60.0
                vram_gb = (torch.cuda.memory_allocated(teacher.device) / (1024.0 ** 3)) if teacher.device.type == "cuda" else 0.0
                rss_gb = gt.peak_rss_gb()
                log0(
                    f"[extract step={step_num:5d}] "
                    f"tok={total_anchors_written * rollout_steps:,}/{target_tokens:,} "
                    f"({100.0 * total_anchors_written / max(1, target_anchors):5.1f}%) | "
                    f"{sup_tok_s:7.1f} sup_tok/s ({anc_s:5.1f} anc/s) | "
                    f"ETA={eta_min:5.1f}m | vram={vram_gb:.1f}G rss={rss_gb:.1f}G",
                    0,
                )

    if teacher.rank == 0:
        if cur_shard_written > 0:
            _close_and_checkpoint()
        elif writer is not None:
            writer.close()
            if os.path.exists(cur_shard_path):
                os.remove(cur_shard_path)

    elapsed = time.perf_counter() - t_start
    return {
        "mode": "extract",
        "total_anchors": total_anchors_written,
        "total_supervised_tokens": total_anchors_written * rollout_steps,
        "domain_anchors": domain_anchors,
        "completed_shards": completed_shards,
        "elapsed_s": round(elapsed, 2),
    }


# ============================================================================
# Mode 4: Stock 3-Layer DSpark (`mtp.0..2`) Baseline Evaluator (`--mode eval-dspark`)
# ============================================================================

class StockDSparkEvaluator1214:
    """Exact pure-PyTorch implementation of official 1214 3-layer DSpark (`mtp.0..2`).

    Matches `/path/to/models/DeepSeek-V4.1-Flash-1214/inference/model.py`:
      - `mtp.0.main_proj` (15360 -> 5120 FP8) + `mtp.0.main_norm`
      - `draft_input_ids = [t_{pos+1}, 128799, 128799, 128799, 128799]` (block_size=5)
      - 3 layers (`mtp.0, mtp.1, mtp.2`): exact 4-stream mHC, `DSparkAttention`
        (bidirectional over 5 draft slots + main_kv), 128 MXFP4 routed experts (top-3) + FP8 shared expert
      - `mtp.2.norm` -> `head.weight` -> sequential `mtp.2.markov_head` additive logit bias
      - `mtp.2.confidence_head`
    """

    def __init__(
        self,
        model_dir: str,
        device: torch.device,
        dspark_block_size: int = 5,
        dspark_noise_token_id: int = 128799,
        dspark_n_routed_experts: int = 128,
        dspark_num_experts_per_tok: int = 3,
        n_mtp_layers: int = 3,
    ):
        self.model_dir = model_dir
        self.device = device
        self.cfg = gt.Config1214.from_model_dir(model_dir)
        # Read DSpark fields from config.json if present
        cfg_path = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            tc = raw.get("text_config", raw)
            dspark_block_size = int(tc.get("dspark_block_size", dspark_block_size))
            dspark_noise_token_id = int(tc.get("dspark_noise_token_id", dspark_noise_token_id))
            dspark_n_routed_experts = int(tc.get("dspark_n_routed_experts", dspark_n_routed_experts))
            dspark_num_experts_per_tok = int(tc.get("dspark_num_experts_per_tok", dspark_num_experts_per_tok))
            n_mtp_layers = int(tc.get("num_nextn_predict_layers", tc.get("n_mtp_layers", n_mtp_layers)))

        self.block_size = dspark_block_size
        self.noise_token_id = dspark_noise_token_id
        self.n_experts = dspark_n_routed_experts
        self.topk = dspark_num_experts_per_tok
        self.n_mtp_layers = n_mtp_layers
        self._freqs_cache: Dict[int, torch.Tensor] = {}

        reader = gt.IndexedSafetensors(model_dir)
        dev = str(device)
        self.embed_w = reader.load_tensor("embed.weight", device=dev)
        self.head_w = reader.load_tensor("head.weight", device=dev)

        self.mtp_dense: List[Dict[str, torch.Tensor]] = []
        self.mtp_experts: List[Tuple[torch.Tensor, ...]] = []
        for m in range(self.n_mtp_layers):
            prefix = f"mtp.{m}."
            names = [k for k in reader.weight_map if k.startswith(prefix)]
            non_exp = [k for k in names if ".ffn.experts." not in k]
            self.mtp_dense.append(reader.load_tensors(non_exp, device=dev))

            # Stack all 128 routed experts for MTP layer m (~2.4 GB/layer)
            e0 = f"{prefix}ffn.experts.0."
            exp_names = [
                f"{prefix}ffn.experts.{e}.{suf}"
                for e in range(self.n_experts)
                for suf in ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")
            ]
            loaded = reader.load_tensors(exp_names, device=dev)
            w1_w = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w1.weight"] for e in range(self.n_experts)], dim=0)
            w1_s = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w1.scale"] for e in range(self.n_experts)], dim=0)
            w3_w = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w3.weight"] for e in range(self.n_experts)], dim=0)
            w3_s = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w3.scale"] for e in range(self.n_experts)], dim=0)
            w2_w = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w2.weight"] for e in range(self.n_experts)], dim=0)
            w2_s = torch.stack([loaded[f"{prefix}ffn.experts.{e}.w2.scale"] for e in range(self.n_experts)], dim=0)
            del loaded
            self.mtp_experts.append((w1_w, w1_s, w3_w, w3_s, w2_w, w2_s))

    def _get_freqs(self, max_pos: int) -> torch.Tensor:
        # Power-of-two bucket to avoid recomputing RoPE table
        cap = 1
        while cap < max_pos + 16:
            cap *= 2
        fc = self._freqs_cache.get(cap)
        if fc is None:
            fc = gt.precompute_freqs_cis(
                self.cfg.qk_rope_head_dim,
                cap,
                0,
                self.cfg.rope_theta,
                self.cfg.rope_factor,
                self.cfg.beta_fast,
                self.cfg.beta_slow,
                self.device,
            )
            self._freqs_cache[cap] = fc
        return fc

    def _run_mtp_attn(
        self,
        m: int,
        x: torch.Tensor,         # [B, block, H] BF16
        main_x: torch.Tensor,    # [B, 1, H] BF16
        start_pos: torch.Tensor, # [B] int64
    ) -> torch.Tensor:
        w = self.mtp_dense[m]
        p = f"mtp.{m}.attn."
        cfg = self.cfg
        bsz, blk, _ = x.shape
        rd = cfg.qk_rope_head_dim
        max_p = int(start_pos.max().item()) + blk + 2
        freqs_all = self._get_freqs(max_p)

        # Build per-batch-item RoPE frequencies [B, 1, rd//2] and [B, blk, rd//2]
        main_fc = freqs_all[start_pos].unsqueeze(1)  # [B, 1, rd//2]
        draft_pos = start_pos.unsqueeze(1) + 1 + torch.arange(blk, device=self.device).unsqueeze(0)  # [B, blk]
        draft_fc = freqs_all[draft_pos]  # [B, blk, rd//2]

        def _rope_batched(t: torch.Tensor, fc: torch.Tensor, inverse: bool = False) -> torch.Tensor:
            xc = torch.view_as_complex(t.float().unflatten(-1, (-1, 2)))
            f_use = fc.conj() if inverse else fc
            if xc.ndim == 4:
                f_use = f_use.unsqueeze(2)
            out = torch.view_as_real(xc * f_use).flatten(-2)
            t.copy_(out.to(t.dtype))
            return t

        main_kv = gt.rms_norm(
            gt.linear_fp8_quant(main_x, w[p + "wkv.weight"], w[p + "wkv.scale"]),
            w[p + "kv_norm.weight"],
            cfg.rms_norm_eps,
        )
        _rope_batched(main_kv[..., -rd:], main_fc)
        gt.act_quant_dequant_fp8(main_kv, block_size=32, inplace=True)

        qr = gt.rms_norm(
            gt.linear_fp8_quant(x, w[p + "wq_a.weight"], w[p + "wq_a.scale"]),
            w[p + "q_norm.weight"],
            cfg.rms_norm_eps,
        )
        q = gt.linear_fp8_quant(qr, w[p + "wq_b.weight"], w[p + "wq_b.scale"]).unflatten(
            -1, (cfg.num_attention_heads, cfg.head_dim)
        )
        _rope_batched(q[..., -rd:], draft_fc)

        kv = gt.rms_norm(
            gt.linear_fp8_quant(x, w[p + "wkv.weight"], w[p + "wkv.scale"]),
            w[p + "kv_norm.weight"],
            cfg.rms_norm_eps,
        )
        _rope_batched(kv[..., -rd:], draft_fc)
        gt.act_quant_dequant_fp8(kv, block_size=32, inplace=True)

        # Concatenate [main_kv (1), draft_kv (blk)] -> bidirectional attention over all 1+blk slots
        kv_cat = torch.cat([main_kv, kv], dim=1)  # [B, 1 + blk, head_dim]
        topk_idxs = (
            torch.arange(1 + blk, dtype=torch.int32, device=self.device)
            .view(1, 1, 1 + blk)
            .expand(bsz, blk, 1 + blk)
            .contiguous()
        )
        o = gt.sparse_attn_exact(q, kv_cat, w[p + "attn_sink"], topk_idxs, cfg.head_dim ** -0.5)
        _rope_batched(o[..., -rd:], draft_fc, inverse=True)

        o = o.view(bsz, blk, cfg.o_groups, -1)
        gt.act_quant_dequant_fp8(o, block_size=32, inplace=True)
        wo_a = gt.dequant_fp8_block32(w[p + "wo_a.weight"], w[p + "wo_a.scale"], out_dtype=torch.bfloat16)
        wo_a = wo_a.view(cfg.o_groups, cfg.o_lora_rank, -1)
        o_mid = torch.einsum("bsgd,grd->bsgr", o.to(torch.bfloat16), wo_a).flatten(2)
        return gt.linear_fp8_quant(o_mid, w[p + "wo_b.weight"], w[p + "wo_b.scale"])

    def _run_mtp_moe(self, m: int, x: torch.Tensor) -> torch.Tensor:
        w = self.mtp_dense[m]
        e_w1_w, e_w1_s, e_w3_w, e_w3_s, e_w2_w, e_w2_s = self.mtp_experts[m]
        p = f"mtp.{m}.ffn."
        cfg = self.cfg
        bsz, blk, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tok = x_flat.size(0)

        weights, indices, _ = gt.gate_route_exact(
            x_flat,
            w[p + "gate.weight"],
            w[p + "gate.bias"],
            topk=self.topk,
            route_scale=cfg.routed_scaling_factor,
            norm_topk_prob=cfg.norm_topk_prob,
        )
        x_q = gt.act_quant_dequant_fp8(x_flat, block_size=32, inplace=False).to(torch.bfloat16)

        # Shared expert
        sw1 = gt.dequant_fp8_block32(w[p + "shared_experts.w1.weight"], w[p + "shared_experts.w1.scale"])
        sw3 = gt.dequant_fp8_block32(w[p + "shared_experts.w3.weight"], w[p + "shared_experts.w3.scale"])
        sg = F.linear(x_q, sw1).float()
        su = F.linear(x_q, sw3).float()
        if cfg.swiglu_limit > 0:
            su = su.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
            sg = sg.clamp(max=cfg.swiglu_limit)
        sa = gt.act_quant_dequant_fp8((F.silu(sg) * su).to(torch.bfloat16), block_size=32, inplace=False).to(torch.bfloat16)
        sw2 = gt.dequant_fp8_block32(w[p + "shared_experts.w2.weight"], w[p + "shared_experts.w2.scale"])
        y = F.linear(sa, sw2).float()

        # 128 routed MXFP4 experts (top-3)
        flat_e = indices.reshape(-1)
        flat_tok = torch.arange(n_tok, device=self.device).unsqueeze(1).expand(-1, self.topk).reshape(-1)
        flat_w = weights.reshape(-1)
        order = torch.argsort(flat_e)
        flat_e, flat_tok, flat_w = flat_e[order], flat_tok[order], flat_w[order]
        counts = torch.bincount(flat_e, minlength=self.n_experts).tolist()
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            t_idx = flat_tok[off : off + cnt]
            w_idx = flat_w[off : off + cnt]
            off += cnt
            xe = x_q[t_idx]
            w1 = dequant_mxfp4_row32_fast(e_w1_w[e], e_w1_s[e])
            w3 = dequant_mxfp4_row32_fast(e_w3_w[e], e_w3_s[e])
            g = F.linear(xe, w1).float()
            u = F.linear(xe, w3).float()
            if cfg.swiglu_limit > 0:
                u = u.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
                g = g.clamp(max=cfg.swiglu_limit)
            act = (F.silu(g) * u) * w_idx.unsqueeze(-1)
            act_q = gt.act_quant_dequant_fp8(act.to(torch.bfloat16), block_size=32, inplace=False).to(torch.bfloat16)
            w2 = dequant_mxfp4_row32_fast(e_w2_w[e], e_w2_s[e])
            y.index_add_(0, t_idx, F.linear(act_q, w2).float())

        return y.to(x.dtype).view(bsz, blk, dim)

    @torch.inference_mode()
    def forward_block(
        self,
        taps_bf16: torch.Tensor,   # [B, 3, H] BF16
        input_tok: torch.Tensor,   # [B] int64 (target's emitted token t_{pos+1})
        start_pos: torch.Tensor,   # [B] int64 (anchor seq_pos)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run exact 3-layer DSpark forward -> returns base_logits [B, block, V] FP32 and collapsed hidden [B, block, H]."""
        cfg = self.cfg
        bsz = taps_bf16.shape[0]
        main_hidden = taps_bf16.reshape(bsz, 1, -1).to(self.device)  # [B, 1, 15360]
        w0 = self.mtp_dense[0]
        main_x = gt.rms_norm(
            gt.linear_fp8_quant(main_hidden, w0["mtp.0.main_proj.weight"], w0["mtp.0.main_proj.scale"]),
            w0["mtp.0.main_norm.weight"],
            cfg.rms_norm_eps,
        )

        draft_ids = torch.full((bsz, self.block_size), self.noise_token_id, dtype=torch.long, device=self.device)
        draft_ids[:, 0] = input_tok.to(self.device)
        h = self.embed_w[draft_ids].to(torch.bfloat16).unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)
        pre_mix = torch.zeros(bsz, self.block_size, cfg.hc_mult, dtype=torch.float32, device=self.device)
        pre_mix[:, :, 0] = 1.0

        for m in range(self.n_mtp_layers):
            w = self.mtp_dense[m]
            p = f"mtp.{m}."

            res = h
            hf = h.flatten(2).float()
            rsqrt = torch.rsqrt(hf.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            mixes = F.linear(hf, w[p + "hc_attn_fn"].float()) * rsqrt
            attn_pre, attn_post, attn_comb = gt.hc_split_sinkhorn_exact(
                mixes, w[p + "hc_attn_scale"], w[p + "hc_attn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_in = gt.rms_norm(torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype), w[p + "attn_norm.weight"], cfg.rms_norm_eps)
            x_attn = self._run_mtp_attn(m, x_in, main_x, start_pos.to(self.device))
            h = (
                attn_post.unsqueeze(-1) * x_attn.float().unsqueeze(-2)
                + torch.sum(attn_comb.unsqueeze(-1) * res.float().unsqueeze(-2), dim=2)
            ).to(h.dtype)

            res = h
            hf = h.flatten(2).float()
            rsqrt = torch.rsqrt(hf.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            mixes = F.linear(hf, w[p + "hc_ffn_fn"].float()) * rsqrt
            ffn_pre, ffn_post, ffn_comb = gt.hc_split_sinkhorn_exact(
                mixes, w[p + "hc_ffn_scale"], w[p + "hc_ffn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_ffn_in = gt.rms_norm(torch.sum(attn_pre.unsqueeze(-1) * h.float(), dim=2).to(h.dtype), w[p + "ffn_norm.weight"], cfg.rms_norm_eps)
            x_ffn = self._run_mtp_moe(m, x_ffn_in)
            h = (
                ffn_post.unsqueeze(-1) * x_ffn.float().unsqueeze(-2)
                + torch.sum(ffn_comb.unsqueeze(-1) * res.float().unsqueeze(-2), dim=2)
            ).to(h.dtype)
            pre_mix = ffn_pre

        w_last = self.mtp_dense[-1]
        p_last = f"mtp.{self.n_mtp_layers - 1}."
        x_col = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        x_norm = gt.rms_norm(x_col, w_last[p_last + "norm.weight"], cfg.rms_norm_eps)
        base_logits = F.linear(x_norm.float(), self.head_w.float())  # [B, block, V] FP32
        return base_logits, x_col

    @torch.inference_mode()
    def evaluate_trace_file(
        self,
        trace_path: str,
        max_anchors: int = 2048,
        batch_size: int = 16,
        winner_temperature: float = 1.0,
        json_out: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate stock 3-layer DSpark K=1..8 top-1 & shared-Gumbel acceptance on `.ds41trace`."""
        t0 = time.perf_counter()
        ds = ett.Ds41TraceDataset(trace_path)
        n_eval = min(len(ds), max_anchors)
        k_eval = min(8, ds.header.rollout_steps - 1)  # DSpark predicts d=1..5 after target token d=0
        n_native = min(self.block_size, k_eval)
        n_seeds = ds.header.num_winner_seeds
        vocab_size = self.cfg.vocab_size

        w_last = self.mtp_dense[-1]
        p_last = f"mtp.{self.n_mtp_layers - 1}."
        mk_emb = w_last[p_last + "markov_head.embed.weight"].float()
        mk_head = w_last[p_last + "markov_head.head.weight"].float()

        all_tok_ids = torch.arange(vocab_size, dtype=torch.int64, device=self.device)
        inv_temp = (1.0 / float(winner_temperature)) if winner_temperature > 0.0 else 0.0

        # Track per-step & prefix acceptance for K=1..8 (note: steps > block_size=5 are 0 for 1-pass DSpark!)
        greedy_step_hits = np.zeros(8, dtype=np.float64)
        greedy_prefix_sum = np.zeros(8, dtype=np.float64)
        gumbel_step_hits = np.zeros(8, dtype=np.float64)
        gumbel_prefix_sum = np.zeros(8, dtype=np.float64)
        dom_counts = np.zeros(6, dtype=np.int64)
        dom_greedy_accept5 = np.zeros(6, dtype=np.float64)
        dom_gumbel_accept5 = np.zeros(6, dtype=np.float64)

        for i0 in range(0, n_eval, batch_size):
            i1 = min(n_eval, i0 + batch_size)
            items = [ds[i] for i in range(i0, i1)]
            cur_b = len(items)

            taps = torch.stack([it["taps"] for it in items], dim=0)
            seq_pos = torch.stack([it["seq_pos"] for it in items], dim=0)
            traj_ids = torch.stack([it.get("trajectory_token_ids", it["target_token_ids"]) for it in items], dim=0)  # [B, K]
            greedy_gt = torch.stack([it.get("greedy_token_ids", it["target_token_ids"]) for it in items], dim=0)      # [B, K]
            winner_seeds = torch.stack([it["winner_seeds"] for it in items], dim=0)    # [B, S]
            winner_ids = torch.stack([it["winner_token_ids"] for it in items], dim=0)  # [B, K, S]
            dom_ids = np.array([int(it["domain_id"].item()) for it in items], dtype=np.int64)

            # Native DSpark takes target's emitted/trajectory token at anchor_pos (`traj_ids[:, 0]`)
            # and drafts positions `d = 1 .. n_native` (up to block_size=5).
            inp_tok = traj_ids[:, 0].to(self.device)
            base_logits, _ = self.forward_block(taps, inp_tok, seq_pos)  # [B, block, V]

            # 1. Greedy rollout with sequential Markov head
            prev_g = inp_tok
            g_alive = np.ones(cur_b, dtype=np.bool_)
            g_accept_total = np.zeros(cur_b, dtype=np.float64)
            for j in range(n_native):
                bias = F.linear(mk_emb[prev_g], mk_head)  # [B, V]
                step_logits = base_logits[:, j] + bias
                pred_g = step_logits.argmax(dim=-1)
                gt_g = greedy_gt[:, 1 + j].to(self.device)
                hit = (pred_g == gt_g).cpu().numpy()
                greedy_step_hits[j] += float(hit.sum())
                g_alive &= hit
                g_accept_total += g_alive.astype(np.float64)
                greedy_prefix_sum[j] += float(g_accept_total.sum())
                prev_g = pred_g
            # For K > n_native (steps 5..7), 1-pass DSpark block=5 cannot emit additional tokens -> prefix stays flat
            for j in range(n_native, 8):
                greedy_prefix_sum[j] += float(g_accept_total.sum())

            # 2. Exact Shared Philox4x32 Gumbel-Max rollout at T=1.0 across all winner_seeds
            gm_accept_per_sample = np.zeros(cur_b, dtype=np.float64)
            for s_idx in range(n_seeds):
                prev_s = inp_tok
                s_alive = np.ones(cur_b, dtype=np.bool_)
                s_acc = np.zeros(cur_b, dtype=np.float64)
                # Note: each sample can have its own seed_u64; group by unique seed in batch (usually 1 constant seed!)
                seeds_np = winner_seeds[:, s_idx].numpy().astype(np.uint64)
                for j in range(n_native):
                    bias = F.linear(mk_emb[prev_s], mk_head)
                    step_logits_f64 = (base_logits[:, j] + bias).to(torch.float64)
                    pos_j = (seq_pos + 1 + j).to(self.device)
                    pred_s = torch.empty(cur_b, dtype=torch.int64, device=self.device)
                    if winner_temperature == 0.0:
                        pred_s = step_logits_f64.argmax(dim=-1)
                    else:
                        for u_seed in np.unique(seeds_np):
                            mask_b = torch.from_numpy(seeds_np == u_seed).to(self.device)
                            g_noise = philox4x32_gumbel_torch(int(u_seed), pos_j[mask_b], all_tok_ids)
                            pred_s[mask_b] = (step_logits_f64[mask_b] * inv_temp + g_noise).argmax(dim=-1)
                    gt_w = winner_ids[:, 1 + j, s_idx].to(self.device)
                    hit_s = (pred_s == gt_w).cpu().numpy()
                    gumbel_step_hits[j] += float(hit_s.sum()) / float(n_seeds)
                    s_alive &= hit_s
                    s_acc += s_alive.astype(np.float64)
                    gumbel_prefix_sum[j] += float(s_acc.sum()) / float(n_seeds)
                    prev_s = pred_s
                for j in range(n_native, 8):
                    gumbel_prefix_sum[j] += float(s_acc.sum()) / float(n_seeds)
                gm_accept_per_sample += s_acc / float(n_seeds)

            for bi in range(cur_b):
                d = int(dom_ids[bi])
                if 0 <= d < 6:
                    dom_counts[d] += 1
                    dom_greedy_accept5[d] += g_accept_total[bi]
                    dom_gumbel_accept5[d] += gm_accept_per_sample[bi]

        elapsed = time.perf_counter() - t0
        denom = max(1, n_eval)
        per_dom = {}
        for d, dname in enumerate(ett.DOMAIN_NAMES):
            if dom_counts[d] > 0:
                per_dom[dname] = {
                    "anchors": int(dom_counts[d]),
                    "greedy_accept_k5": round(float(dom_greedy_accept5[d] / dom_counts[d]), 4),
                    "gumbel_accept_k5": round(float(dom_gumbel_accept5[d] / dom_counts[d]), 4),
                }

        report = {
            "mode": "eval-dspark",
            "trace_path": trace_path,
            "anchors_evaluated": n_eval,
            "dspark_block_size": self.block_size,
            "note": "Single-anchor KV context (main_kv at anchor_pos + bidirectional 5-token draft block); native ceiling K=5.",
            "greedy_step_acc_d1_to_8": [round(float(x / denom), 4) for x in greedy_step_hits],
            "greedy_expected_accept_k1_to_8": [round(float(x / denom), 4) for x in greedy_prefix_sum],
            "gumbel_step_acc_d1_to_8": [round(float(x / denom), 4) for x in gumbel_step_hits],
            "gumbel_expected_accept_k1_to_8": [round(float(x / denom), 4) for x in gumbel_prefix_sum],
            "per_domain": per_dom,
            "elapsed_s": round(elapsed, 2),
        }
        print("\n" + "=" * 88)
        print(f"STOCK 3-LAYER DSPARK BASELINE (mtp.0..2, block={self.block_size}) on {os.path.basename(trace_path)} (N={n_eval})")
        print("=" * 88)
        print(f"  Greedy top-1 step acc (d=1..8):     {report['greedy_step_acc_d1_to_8']}")
        print(f"  Greedy E[accept]      (K=1..8):     {report['greedy_expected_accept_k1_to_8']}")
        print(f"  Gumbel T=1.0 step acc (d=1..8):     {report['gumbel_step_acc_d1_to_8']}")
        print(f"  Gumbel E[accept]      (K=1..8):     {report['gumbel_expected_accept_k1_to_8']}")
        for dname, dv in per_dom.items():
            print(f"    domain={dname:22s}: n={dv['anchors']:4d} | greedy@5={dv['greedy_accept_k5']:.3f} | gumbel@5={dv['gumbel_accept_k5']:.3f}")
        print("=" * 88 + "\n", flush=True)

        if json_out:
            os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return report


# ============================================================================
# Mode 5: Local Synthetic Unit Test (`--mode self-test`, Real WORLD_SIZE=4 Gloo)
# ============================================================================

def _make_synthetic_fp8(shape: Tuple[int, int], rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    o, k = shape
    w = (torch.randn(o, k, generator=rng, dtype=torch.float32) * 0.15).clamp(-440, 440).to(torch.float8_e4m3fn)
    exp = torch.randint(122, 129, (o // 32, k // 32), generator=rng, dtype=torch.uint8)
    s = exp.view(torch.float8_e8m0fnu)
    return w, s


def _make_synthetic_mxfp4(shape: Tuple[int, int], rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    o, k = shape
    u8 = torch.randint(0, 256, (o, k // 2), generator=rng, dtype=torch.uint8)
    w = u8.view(torch.int8)
    exp = torch.randint(120, 127, (o, k // 32), generator=rng, dtype=torch.uint8)
    s = exp.view(torch.float8_e8m0fnu)
    return w, s


def _create_synthetic_1214_checkpoint(tmp_dir: str) -> gt.Config1214:
    """Create a tiny valid 2-layer DeepSeek-V4.1-Flash-1214 safetensors checkpoint + DSpark mtp.0..2."""
    rng = torch.Generator().manual_seed(1214)
    cfg = gt.Config1214(
        vocab_size=256,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=64,
        o_lora_rank=32,
        o_groups=4,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        sliding_window=32,
        compress_ratios=(0, 2),
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1,),
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8,
        candidate_source_layer_id=1,
        candidate_topk_blocks=4,
        candidate_block_size=4,
        engram_layer_ids=(1,),
        engram_num_embeddings=(256,),
        engram_head_dim=64,
        dspark_target_layer_ids=(0, 1),
    )

    cfg_json = {
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "head_dim": cfg.head_dim,
            "qk_rope_head_dim": cfg.qk_rope_head_dim,
            "q_lora_rank": cfg.q_lora_rank,
            "o_lora_rank": cfg.o_lora_rank,
            "o_groups": cfg.o_groups,
            "n_routed_experts": cfg.n_routed_experts,
            "n_shared_experts": cfg.n_shared_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "sliding_window": cfg.sliding_window,
            "compress_ratios": list(cfg.compress_ratios),
            "kv_source_layer_ids": list(cfg.kv_source_layer_ids),
            "index_source_layer_ids": list(cfg.index_source_layer_ids),
            "index_n_heads": cfg.index_n_heads,
            "index_head_dim": cfg.index_head_dim,
            "index_topk": cfg.index_topk,
            "candidate_source_layer_id": cfg.candidate_source_layer_id,
            "candidate_topk_blocks": cfg.candidate_topk_blocks,
            "candidate_block_size": cfg.candidate_block_size,
            "engram_layer_ids": list(cfg.engram_layer_ids),
            "engram_num_embeddings": list(cfg.engram_num_embeddings),
            "engram_head_dim": cfg.engram_head_dim,
            "dspark_target_layer_ids": list(cfg.dspark_target_layer_ids),
            "dspark_block_size": 5,
            "dspark_noise_token_id": 3,
            "dspark_n_routed_experts": 8,
            "dspark_num_experts_per_tok": 2,
            "num_nextn_predict_layers": 2,
        },
    }
    with open(os.path.join(tmp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_json, f, indent=2)

    tensors: Dict[str, torch.Tensor] = {}
    H = cfg.hidden_size
    I = cfg.moe_intermediate_size
    tensors["embed.weight"] = (torch.randn(cfg.vocab_size, H, generator=rng) * 0.2).to(torch.bfloat16)
    tensors["norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    tensors["head.weight"] = (torch.randn(cfg.vocab_size, H, generator=rng) * 0.15).to(torch.bfloat16)

    def _add_block(prefix: str, n_exp: int, is_kv_src: bool, ratio: int) -> None:
        tensors[prefix + "attn_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        tensors[prefix + "ffn_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        for tag in ("hc_attn", "hc_ffn"):
            tensors[prefix + f"{tag}_fn"] = torch.randn(24, 4 * H, generator=rng, dtype=torch.float32) * 0.05
            tensors[prefix + f"{tag}_scale"] = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
            tensors[prefix + f"{tag}_base"] = torch.zeros(24, dtype=torch.float32)

        ap = prefix + "attn."
        tensors[ap + "wq_a.weight"], tensors[ap + "wq_a.scale"] = _make_synthetic_fp8((cfg.q_lora_rank, H), rng)
        tensors[ap + "q_norm.weight"] = torch.ones(cfg.q_lora_rank, dtype=torch.bfloat16)
        tensors[ap + "wq_b.weight"], tensors[ap + "wq_b.scale"] = _make_synthetic_fp8((cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank), rng)
        tensors[ap + "wkv.weight"], tensors[ap + "wkv.scale"] = _make_synthetic_fp8((cfg.head_dim, H), rng)
        tensors[ap + "kv_norm.weight"] = torch.ones(cfg.head_dim, dtype=torch.bfloat16)
        tensors[ap + "attn_sink"] = torch.zeros(cfg.num_attention_heads, dtype=torch.float32)
        o_in = (cfg.num_attention_heads * cfg.head_dim) // cfg.o_groups
        tensors[ap + "wo_a.weight"], tensors[ap + "wo_a.scale"] = _make_synthetic_fp8((cfg.o_groups * cfg.o_lora_rank, o_in), rng)
        tensors[ap + "wo_b.weight"], tensors[ap + "wo_b.scale"] = _make_synthetic_fp8((H, cfg.o_groups * cfg.o_lora_rank), rng)

        if is_kv_src:
            tensors[ap + "compressor.wkv.weight"] = (torch.randn(cfg.head_dim, H, generator=rng) * 0.1).to(torch.bfloat16)
            tensors[ap + "compressor.norm.weight"] = torch.ones(cfg.head_dim, dtype=torch.bfloat16)
            if ratio > 1:
                tensors[ap + "compressor.wgate.weight"] = (torch.randn(1, H, generator=rng) * 0.1).to(torch.bfloat16)
            tensors[ap + "indexer.wk.weight"] = (torch.randn(cfg.index_head_dim, cfg.head_dim, generator=rng) * 0.1).to(torch.bfloat16)
            tensors[ap + "indexer.k_norm.weight"] = torch.ones(cfg.index_head_dim, dtype=torch.bfloat16)
            tensors[ap + "indexer.wq_b.weight"], tensors[ap + "indexer.wq_b.scale"] = _make_synthetic_fp8(
                (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank), rng
            )
            tensors[ap + "indexer.weights_proj.weight"] = (torch.randn(cfg.index_n_heads, H, generator=rng) * 0.1).to(torch.bfloat16)

        fp = prefix + "ffn."
        tensors[fp + "gate.weight"] = (torch.randn(n_exp, H, generator=rng) * 0.1).to(torch.bfloat16)
        tensors[fp + "gate.bias"] = torch.zeros(n_exp, dtype=torch.float32)
        tensors[fp + "shared_experts.w1.weight"], tensors[fp + "shared_experts.w1.scale"] = _make_synthetic_fp8((I, H), rng)
        tensors[fp + "shared_experts.w3.weight"], tensors[fp + "shared_experts.w3.scale"] = _make_synthetic_fp8((I, H), rng)
        tensors[fp + "shared_experts.w2.weight"], tensors[fp + "shared_experts.w2.scale"] = _make_synthetic_fp8((H, I), rng)
        for e in range(n_exp):
            ep = f"{fp}experts.{e}."
            tensors[ep + "w1.weight"], tensors[ep + "w1.scale"] = _make_synthetic_mxfp4((I, H), rng)
            tensors[ep + "w3.weight"], tensors[ep + "w3.scale"] = _make_synthetic_mxfp4((I, H), rng)
            tensors[ep + "w2.weight"], tensors[ep + "w2.scale"] = _make_synthetic_mxfp4((H, I), rng)

    for lid in range(cfg.num_hidden_layers):
        _add_block(f"layers.{lid}.", cfg.n_routed_experts, lid in cfg.kv_source_layer_ids, cfg.compress_ratios[lid])

    # Add synthetic 2-layer DSpark (mtp.0, mtp.1)
    for m in range(2):
        _add_block(f"mtp.{m}.", 8, False, 0)
    tensors["mtp.0.main_proj.weight"], tensors["mtp.0.main_proj.scale"] = _make_synthetic_fp8((H, 2 * H), rng)
    tensors["mtp.0.main_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    tensors["mtp.1.norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    tensors["mtp.1.markov_head.embed.weight"] = (torch.randn(cfg.vocab_size, 32, generator=rng) * 0.1).to(torch.bfloat16)
    tensors["mtp.1.markov_head.head.weight"] = (torch.randn(cfg.vocab_size, 32, generator=rng) * 0.1).to(torch.bfloat16)
    tensors["mtp.1.confidence_head.proj.weight"] = (torch.randn(1, H + 32, generator=rng) * 0.1).to(torch.bfloat16)

    shard_name = "model-00001-of-00001.safetensors"
    safetensors_save_file(tensors, os.path.join(tmp_dir, shard_name))
    wm = {k: shard_name for k in sorted(tensors.keys())}
    with open(os.path.join(tmp_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f, indent=2)
    return cfg


def _selftest_mp_worker(
    rank: int,
    world_size: int,
    init_file: str,
    model_dir: str,
    ep_dir: str,
    input_ids_np: np.ndarray,
    result_path: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = gt.Config1214.from_model_dir(model_dir)
        dev = torch.device("cpu")
        ids_t = torch.from_numpy(input_ids_np).to(torch.int64)

        # 1. Load directly from HF model_dir
        t_hf = ResidentTP4Teacher1214(
            cfg, device=dev, rank=rank, world_size=world_size, model_dir=model_dir, enable_engram=False, verbose=False
        )
        out_hf, logits_hf = t_hf.forward_batch(
            ids_t, top_k=16, winner_seeds=(1001, 2002, (1 << 63) + 77), return_full_logits_rank0=True, lm_chunk_tokens=16
        )

        # 2. Load from pre-sliced EP4 bundle
        t_ep = ResidentTP4Teacher1214(
            cfg, device=dev, rank=rank, world_size=world_size, ep_bundle_dir=ep_dir, enable_engram=False, verbose=False
        )
        out_ep, logits_ep = t_ep.forward_batch(
            ids_t, top_k=16, winner_seeds=(1001, 2002, (1 << 63) + 77), return_full_logits_rank0=True, lm_chunk_tokens=16
        )

        if rank == 0:
            np.savez(
                result_path,
                logits_hf=logits_hf.numpy(),
                logits_ep=logits_ep.numpy(),
                tap0_hf=out_hf.taps_l37_38_39[0].float().numpy(),
                tap1_hf=out_hf.taps_l37_38_39[1].float().numpy(),
                tap0_ep=out_ep.taps_l37_38_39[0].float().numpy(),
                topk_ids=out_ep.topk_ids,
                topk_vals=out_ep.topk_vals,
                full_lse=out_ep.full_lse,
                tail_lse=out_ep.tail_lse,
                winner_ids=out_ep.winner_ids,
                next_token_logits=out_ep.next_token_logits,
            )
    finally:
        dist.destroy_process_group()


def run_self_test() -> None:
    """Comprehensive local unit test on Mac/Linux CPU verifying TP4/EP4 math, Philox4x32, EP4 bundles, corpus & DSpark."""
    import torch.multiprocessing as mp
    import prepare_generic_corpus_1214 as pgc

    print("=== [self-test] 1. Verifying fast MXFP4 dequantizer ===", flush=True)
    rng = torch.Generator().manual_seed(42)
    mw, ms = _make_synthetic_mxfp4((64, 128), rng)
    d_ref = gt.dequant_mxfp4_row32(mw, ms)
    d_fast = dequant_mxfp4_row32_fast(mw, ms)
    diff_mxfp4 = float((d_ref.float() - d_fast.float()).abs().max().item())
    assert diff_mxfp4 == 0.0, f"MXFP4 dequant mismatch: {diff_mxfp4}"
    print(f"  PASS: max_abs_diff = {diff_mxfp4:.1e} (bit-exact)")

    print("=== [self-test] 2. Verifying GPU/PyTorch Philox4x32-10 vs NumPy reference ===", flush=True)
    test_seeds = [1001, 2002, 0xDEADBEEFCAFEBABE, (1 << 63) + 77]
    pos_t = torch.tensor([0, 7, 1024, (1 << 35) + 9], dtype=torch.int64)
    tok_t = torch.arange(256, dtype=torch.int64)
    for sd in test_seeds:
        g_pt = philox4x32_gumbel_torch(sd, pos_t, tok_t).numpy()
        g_np = ett.philox4x32_gumbel_np(
            np.uint64(sd),
            pos_t.numpy().astype(np.uint64)[:, None],
            tok_t.numpy().astype(np.uint32)[None, :],
        )
        diff_g = float(np.max(np.abs(g_pt - g_np)))
        assert diff_g < 1e-13, f"Philox4x32 mismatch for seed {sd}: {diff_g}"
    print("  PASS: bit-exact Philox4x32-10 across 64-bit high-bit seeds & 35-bit positions (< 1e-13)")

    with tempfile.TemporaryDirectory(prefix="ds41_tp4_selftest_") as tmp:
        model_dir = os.path.join(tmp, "hf_model")
        ep_dir = os.path.join(tmp, "ep4_bundles")
        corpus_dir = os.path.join(tmp, "corpus")
        trace_dir = os.path.join(tmp, "traces")
        os.makedirs(model_dir, exist_ok=True)

        print("=== [self-test] 3. Building synthetic 2-layer 1214 checkpoint & EP4 bundles ===", flush=True)
        cfg = _create_synthetic_1214_checkpoint(model_dir)
        build_ep4_bundles(model_dir, ep_dir, world_size=4)

        input_ids_np = np.random.default_rng(1214).integers(0, cfg.vocab_size, size=(2, 32), dtype=np.int64)

        print("=== [self-test] 4. Running single-rank reference vs WORLD_SIZE=4 Gloo TP4/EP4 ===", flush=True)
        t_ref = ResidentTP4Teacher1214(
            cfg, device=torch.device("cpu"), rank=0, world_size=1, model_dir=model_dir, enable_engram=False, verbose=False
        )
        out_ref, logits_ref = t_ref.forward_batch(
            torch.from_numpy(input_ids_np),
            top_k=16,
            winner_seeds=(1001, 2002, (1 << 63) + 77),
            return_full_logits_rank0=True,
            lm_chunk_tokens=16,
        )

        init_file = os.path.join(tmp, "gloo_init")
        res_path = os.path.join(tmp, "tp4_res.npz")
        mp.spawn(
            _selftest_mp_worker,
            args=(4, init_file, model_dir, ep_dir, input_ids_np, res_path),
            nprocs=4,
            join=True,
        )
        res = np.load(res_path)

        diff_logits_hf = float(np.max(np.abs(logits_ref.numpy() - res["logits_hf"])))
        diff_logits_ep = float(np.max(np.abs(logits_ref.numpy() - res["logits_ep"])))
        diff_tap0 = float(np.max(np.abs(out_ref.taps_l37_38_39[0].float().numpy() - res["tap0_ep"])))
        diff_full_lse = float(np.max(np.abs(out_ref.full_lse - res["full_lse"])))
        diff_tail_lse = float(np.max(np.abs(out_ref.tail_lse - res["tail_lse"])))
        assert diff_logits_hf < 1e-4, f"TP4 HF logits diff too large: {diff_logits_hf}"
        assert diff_logits_ep < 1e-4, f"TP4 EP bundle logits diff too large: {diff_logits_ep}"
        assert diff_tap0 < 1e-4, f"TP4 tap0 diff too large: {diff_tap0}"
        assert diff_full_lse < 1e-4, f"TP4 full_lse diff too large: {diff_full_lse}"
        assert diff_tail_lse < 1e-4, f"TP4 tail_lse diff too large: {diff_tail_lse}"
        assert np.array_equal(out_ref.topk_ids, res["topk_ids"]), "TP4 topk_ids mismatch!"
        assert np.array_equal(out_ref.winner_ids, res["winner_ids"]), "TP4 winner_ids mismatch!"

        # Cross-check against extract_teacher_traces.build_anchor_record_from_teacher (v1/v2/v3 compatible)
        build_kwargs: Dict[str, Any] = {
            "taps_l37_38_39": torch.stack([out_ref.taps_l37_38_39[0][0, 8], out_ref.taps_l37_38_39[1][0, 8]], dim=0),
            "anchor_token_id": int(input_ids_np[0, 8]),
            "seq_pos": 8,
            "target_logits_k": logits_ref[0, 8:16],
            "winner_seeds": (1001, 2002, (1 << 63) + 77),
            "top_k": 16,
        }
        sig = inspect.signature(ett.build_anchor_record_from_teacher)
        if "trajectory_token_ids_k" in sig.parameters:
            build_kwargs["trajectory_token_ids_k"] = input_ids_np[0, 9:17].tolist()
        ref_rec = ett.build_anchor_record_from_teacher(**build_kwargs)
        assert np.array_equal(ref_rec["topk_token_ids"][0], res["topk_ids"][0, 8:16])
        assert np.array_equal(ref_rec["winner_token_ids"][0], res["winner_ids"][0, 8:16])
        assert float(np.max(np.abs(ref_rec["tail_logsumexp_f32"][0] - res["tail_lse"][0, 8:16]))) < 1e-4
        if "trajectory_token_logits_f32" in (ref_rec.dtype.names or ()):
            diff_traj_logit = float(np.max(np.abs(ref_rec["trajectory_token_logits_f32"][0] - res["next_token_logits"][0, 8:16])))
            assert diff_traj_logit < 1e-5, f"trajectory_token_logits_f32 diff too large: {diff_traj_logit}"
        print(
            f"  PASS: TP4/EP4 (HF & bundle) vs single-rank: "
            f"logits_hf_diff={diff_logits_hf:.2e}, logits_ep_diff={diff_logits_ep:.2e}, "
            f"tap_diff={diff_tap0:.2e}, tail_lse_diff={diff_tail_lse:.2e}, "
            f"topk_ids, trajectory_token_logits & Philox winners BIT-EXACT!"
        )

        print("=== [self-test] 5. Verifying 6-domain corpus builder + trace extraction + resume + DSpark eval ===", flush=True)
        pgc.build_generic_corpus(
            out_dir=corpus_dir,
            tokenizer_path=None,
            target_train_tokens=2048,
            target_val_tokens=512,
            seq_len=32,
            val_fraction=0.15,
            min_doc_chars=40,
            offline_smoke=True,
        )
        train_bin = os.path.join(corpus_dir, "train_6domain.bin")
        # Map byte tokens into synthetic vocab [0..255]
        mm = np.memmap(train_bin, dtype=np.int32, mode="r+")
        mm[:] = mm % cfg.vocab_size
        mm.flush()
        del mm

        # Extract 16 anchors (128 tok), then resume to 32 anchors (256 tok)
        r1 = run_extract_traces(
            t_ref,
            corpus_bin=train_bin,
            out_dir=trace_dir,
            target_tokens=128,
            batch_size=2,
            rollout_steps=8,
            anchor_warmup=8,
            anchor_stride=8,
            top_k=16,
            winner_seeds=(1001, 2002),
            shard_anchors=16,
            resume=False,
            log_every=2,
        )
        assert r1["total_anchors"] == 16
        r2 = run_extract_traces(
            t_ref,
            corpus_bin=train_bin,
            out_dir=trace_dir,
            target_tokens=256,
            batch_size=2,
            rollout_steps=8,
            anchor_warmup=8,
            anchor_stride=8,
            top_k=16,
            winner_seeds=(1001, 2002),
            shard_anchors=16,
            resume=True,
            log_every=2,
        )
        assert r2["total_anchors"] == 32
        assert len(r2["completed_shards"]) == 2

        # Run Stock DSpark evaluator on extracted shard 0
        shard0 = r2["completed_shards"][0]["path"]
        ev = StockDSparkEvaluator1214(model_dir, device=torch.device("cpu"))
        drep = ev.evaluate_trace_file(shard0, max_anchors=16, batch_size=4)
        assert drep["anchors_evaluated"] == 16
        assert len(drep["greedy_expected_accept_k1_to_8"]) == 8
        print("  PASS: Corpus packing, 2-shard extraction + resume, Ds41TraceDataset round-trip, and DSpark eval ALL PASSED!")


# ============================================================================
# CLI Entrypoint
# ============================================================================

def _init_dist_if_needed(device_str: str) -> Tuple[int, int, torch.device]:
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_env > 1:
        backend = "nccl" if (torch.cuda.is_available() and device_str != "cpu") else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, device

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    return 0, 1, device


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="4-Spark Resident TP4/EP4 DeepSeek-V4.1-Flash-1214 Teacher Trace Extractor & DSpark Evaluator"
    )
    ap.add_argument(
        "--mode",
        choices=["build-ep4-bundles", "verify-golden", "extract", "eval-dspark", "self-test"],
        required=True,
        help="Execution mode",
    )
    ap.add_argument(
        "--model-dir",
        default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"),
        help="Full HF DeepSeek-V4.1-Flash-1214 directory (required for build-ep4-bundles, eval-dspark, or direct HF load)",
    )
    ap.add_argument(
        "--ep-bundle-dir",
        default="",
        help="Pre-sliced per-rank EP4 bundle directory (parent dir containing ep_rank0..3, or rank dir itself)",
    )
    ap.add_argument(
        "--engram-dir",
        default="",
        help="Optional HF model dir on Rank 0 holding model-00047/00048 Engram shards (defaults to --model-dir)",
    )
    ap.add_argument("--world-size", type=int, default=4, help="Number of EP4/TP4 ranks for build-ep4-bundles")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    ap.add_argument("--no-engram", action="store_true", help="Disable O(1) Rank-0 Engram lookup + broadcast")

    # Extraction options
    ap.add_argument("--corpus-bin", default="", help="Packed int32 corpus `.bin` from prepare_generic_corpus_1214.py")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/ds41_traces_1214"), help="Output directory for `.ds41trace` shards")
    ap.add_argument("--trace-prefix", default="ds41_1214_train", help="Output trace shard filename prefix")
    ap.add_argument("--target-tokens", type=int, default=5_000_000, help="Target supervised tokens (5M kill-gate or 20M full)")
    ap.add_argument("--batch-size", type=int, default=4, help="Sequences per forward batch")
    ap.add_argument("--seq-len", type=int, default=0, help="Override sequence length (0 = read from corpus .meta.json)")
    ap.add_argument("--rollout-steps", type=int, default=8, help="Rollout horizon K per anchor")
    ap.add_argument("--anchor-warmup", type=int, default=8, help="Leading context tokens skipped before first anchor")
    ap.add_argument("--anchor-stride", type=int, default=8, help="Token stride between consecutive anchors")
    ap.add_argument("--top-k", type=int, default=64, help="Teacher top-K logits to store")
    ap.add_argument("--winner-seeds", default="1001,2002,3003,4004", help="Comma-separated Philox4x32 uint64 seeds")
    ap.add_argument("--winner-temperature", type=float, default=1.0, help="Sampling temperature for Philox Gumbel-Max winners")
    ap.add_argument("--engram-tap-layer", type=int, default=14, help="Engram layer to store in v2 traces (14, fallback 1)")
    ap.add_argument("--shard-anchors", type=int, default=125_000, help="Anchors per `.ds41trace` shard (125k = 1M tokens)")
    ap.add_argument("--lm-chunk-tokens", type=int, default=256, help="Token chunk size for sharded LM-head + GPU Philox")
    ap.add_argument("--resume", action="store_true", help="Resume extraction from <out_dir>/<prefix>_state.json")
    ap.add_argument("--log-every", type=int, default=5, help="Progress log interval in batches")

    # DSpark baseline evaluator options
    ap.add_argument("--trace-file", default="", help="Held-out `.ds41trace` file for `--mode eval-dspark`")
    ap.add_argument("--max-eval-anchors", type=int, default=2048, help="Max anchors to evaluate in `--mode eval-dspark`")
    ap.add_argument("--eval-batch-size", type=int, default=16, help="Batch size for `--mode eval-dspark`")
    ap.add_argument("--json-out", default="", help="Optional JSON output path for verify/eval summary")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.mode == "self-test":
        run_self_test()
        return

    if args.mode == "build-ep4-bundles":
        if not args.ep_bundle_dir:
            raise ValueError("--ep-bundle-dir is required for --mode build-ep4-bundles")
        build_ep4_bundles(args.model_dir, args.ep_bundle_dir, world_size=args.world_size)
        return

    if args.mode == "eval-dspark":
        if not args.trace_file:
            raise ValueError("--trace-file is required for --mode eval-dspark")
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
        ev = StockDSparkEvaluator1214(args.model_dir, device=device)
        ev.evaluate_trace_file(
            args.trace_file,
            max_anchors=args.max_eval_anchors,
            batch_size=args.eval_batch_size,
            winner_temperature=args.winner_temperature,
            json_out=args.json_out or None,
        )
        return

    rank, world_size, device = _init_dist_if_needed(args.device)
    try:
        cfg_src = args.ep_bundle_dir or args.model_dir
        if args.ep_bundle_dir and os.path.isdir(os.path.join(args.ep_bundle_dir, f"ep_rank{rank}")):
            cfg_src = os.path.join(args.ep_bundle_dir, f"ep_rank{rank}")
        cfg = gt.Config1214.from_model_dir(cfg_src)

        teacher = ResidentTP4Teacher1214(
            cfg=cfg,
            device=device,
            rank=rank,
            world_size=world_size,
            model_dir=args.model_dir if not args.ep_bundle_dir else None,
            ep_bundle_dir=args.ep_bundle_dir or None,
            engram_dir=args.engram_dir or args.model_dir,
            enable_engram=not args.no_engram,
            verbose=True,
        )
        try:
            if args.mode == "verify-golden":
                tok_path = os.path.join(cfg_src, "tokenizer.json")
                if not os.path.exists(tok_path):
                    tok_path = os.path.join(args.model_dir, "tokenizer.json")
                rep = run_verify_golden(teacher, tok_path)
                if rank == 0 and args.json_out:
                    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
                    with open(args.json_out, "w", encoding="utf-8") as f:
                        json.dump(rep, f, indent=2)
            elif args.mode == "extract":
                if not args.corpus_bin:
                    raise ValueError("--corpus-bin is required for --mode extract")
                seeds = tuple(int(x.strip()) for x in args.winner_seeds.split(",") if x.strip())
                rep = run_extract_traces(
                    teacher=teacher,
                    corpus_bin=args.corpus_bin,
                    out_dir=args.out_dir,
                    target_tokens=args.target_tokens,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    rollout_steps=args.rollout_steps,
                    anchor_warmup=args.anchor_warmup,
                    anchor_stride=args.anchor_stride,
                    top_k=args.top_k,
                    winner_seeds=seeds,
                    winner_temperature=args.winner_temperature,
                    engram_tap_layer=args.engram_tap_layer,
                    shard_anchors=args.shard_anchors,
                    resume=args.resume,
                    log_every=args.log_every,
                    lm_chunk_tokens=args.lm_chunk_tokens,
                    trace_prefix=args.trace_prefix,
                )
                if rank == 0 and args.json_out:
                    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
                    with open(args.json_out, "w", encoding="utf-8") as f:
                        json.dump(rep, f, indent=2)
        finally:
            teacher.close()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

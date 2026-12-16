"""Overnight 4-Spark DDP Training Suite for 19.43-19.61 MB L2-Resident EAGLE-3 Drafter.

Implements Astra 6.3 High + Astra #H pre-training breakthroughs for Ds41Eagle3ResidualDrafter:
  * Configurable multi-step causal rollout schedule up to K=16 (default `1,4,8,16`):
      0-5%    Warm-up           (K = 1, teacher forcing)
      5-30%   Causal rollout    (K = 4, recurrent residual state + divergence masking)
      30-60%  Deep rollout      (K = 8, recurrent state + divergence masking + prefix aux)
      60-75%  Long rollout      (K = 16, deep prefix & rejection-boundary training)
      75-85%  Failure-focused   (K = 16, low-margin / rejected-prefix upweighting)
      85-100% QAT               (K = 16, block-32 MXFP4 + row-wise INT8 STE w/ weight cache)
  * Astra #H P0.1: Separate `trajectory_token_ids` (true sampled/consumed continuation)
    and `greedy_token_ids` (`argmax` of target logits), with exact shared-Gumbel coupled
    draft winner aligned to `include/ds41_sampler.hpp` (`gcouple = 0.8`).
  * Astra #H P0.2: Frozen deterministic `layers.14` (L15) 24x256 -> 256-D Engram pooling
    (`pool_engram_l15_rows`) + optional `--engram-dropout` for NVMe cache-miss robustness.
  * Astra #H #2: Analytical Shared-Gumbel conditional agreement loss (`--gumbel-loss-weight`,
    default `0.25`, `0.0` for ablation) computed in exact FP32 log-space over top-K + y +
    excluded tail LSE (`0 B` extra weights), plus direct expected-prefix objective via C_y^LB.
  * Astra #H §4: Optional weight-tied 2nd L2 pass (`--num-passes 1|2`, `0 B` extra weights).
  * BF16 autocast, FP32 optimizer state (AdamW lr=3e-4, wd=0.05, grad clip 1.0,
    cosine schedule), multi-Spark DDP (`torchrun`) with `no_sync()` on non-final microbatches,
    checkpointing, and `--smoke-test` GPU verification mode (< 30s E2E including MXFP4 export!).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from export_eagle3_l2 import (
    export_model_to_l2_binary,
    inemb_sidecar_path,
    verify_exported_l2_binary,
    verify_folded_input_embed_sidecar,
)
from extract_teacher_traces import (
    DEFAULT_GCOUPLE,
    Ds41TraceDataset,
    FastTraceBatchDataset,
    PHILOX_DS41_C3,
    PHILOX_MUL0,
    PHILOX_MUL1,
    PHILOX_WEYL0,
    PHILOX_WEYL1,
    TRACE_VERSION_V3,
    generate_synthetic_trace_file,
    passthrough_trace_collate,
    philox4x32_gumbel_np,
)
from model_eagle3_1214 import (
    AUX_IDX_COARSE_ROUTER_END,
    AUX_IDX_COARSE_ROUTER_START,
    AUX_IDX_CONFIDENCE,
    AUX_IDX_INC_EXPERTS,
    AUX_IDX_ROUTE_OVERLAP,
    AUX_IDX_SURVIVAL,
    Ds41Eagle3ResidualDrafter,
    ENGRAM_L15_POOL_SPEC_ID,
    ENGRAM_ROW_DIM,
    ENGRAM_ROWS_PER_LAYER,
    Eagle3Config,
    init_vocab_dict_from_svd,
    load_state_dict_with_migration,
    load_target_embed_tensor,
    pool_engram_l15_rows,
)


# ============================================================================
# Fused Triton Philox4x32-10 Gumbel-Max Argmax (ported from tp4_teacher_extract_1214.py)
# ============================================================================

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
    def _triton_philox_gumbel_argmax_kernel(
        LOGITS_PTR,
        POS_PTR,
        OUT_SCORE_PTR,
        OUT_IDX_PTR,
        stride_m,
        V_local,
        v_start: _tl.constexpr,
        key0: _tl.constexpr,
        key1: _tl.constexpr,
        c3_const: _tl.constexpr,
        mul0_const: _tl.constexpr,
        mul1_const: _tl.constexpr,
        weyl0_const: _tl.constexpr,
        weyl1_const: _tl.constexpr,
        inv_temp,
        gcouple,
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
            logits = (
                _tl.load(LOGITS_PTR + m * stride_m + offs, mask=mask, other=-1e30).to(_tl.float64)
                * inv_temp
            )

            gid = offs.to(_tl.uint64) + v_start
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
            sc = _tl.where(mask, logits + gcouple * g, -1e300)
            blk_max = _tl.max(sc, axis=0)
            if blk_max > best_s:
                eq_idx = _tl.where(sc == blk_max, offs.to(_tl.int64), V_local + 1)
                best_s = blk_max
                best_i = _tl.min(eq_idx, axis=0)

        _tl.store(OUT_SCORE_PTR + m, best_s)
        _tl.store(OUT_IDX_PTR + m, best_i + v_start)


def triton_philox_gumbel_argmax(
    logits_f32: torch.Tensor,
    pos_i64: torch.Tensor,
    seed_u64: int,
    v_start: int = 0,
    inv_temp: float = 1.0,
    gcouple: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100x faster bit-exact Triton Philox4x32-10 Gumbel-Max argmax over [cn, V_local].

    Matches ``tools/tp4_teacher_extract_1214.py::triton_philox_gumbel_argmax`` and
    ``ds41::sample_coupled_draft_token`` with exact ascending token-ID tie-breaking.
    Falls back cleanly to the exact PyTorch reference when running on CPU or without Triton.
    """
    cn, v_loc = logits_f32.shape
    seed_int = int(seed_u64) & 0xFFFFFFFFFFFFFFFF
    if _HAS_TRITON and logits_f32.is_cuda:
        logits_c = logits_f32.contiguous().float()
        pos_c = pos_i64.contiguous().to(device=logits_f32.device, dtype=torch.int64)
        out_s = torch.empty((cn,), dtype=torch.float64, device=logits_f32.device)
        out_i = torch.empty((cn,), dtype=torch.int64, device=logits_f32.device)
        _triton_philox_gumbel_argmax_kernel[(cn,)](
            logits_c,
            pos_c,
            out_s,
            out_i,
            logits_c.stride(0),
            v_loc,
            int(v_start),
            int(seed_int & 0xFFFFFFFF),
            int((seed_int >> 32) & 0xFFFFFFFF),
            int(PHILOX_DS41_C3),
            int(PHILOX_MUL0),
            int(PHILOX_MUL1),
            int(PHILOX_WEYL0),
            int(PHILOX_WEYL1),
            float(inv_temp),
            float(gcouple),
            BLOCK_V=1024,
        )
        return out_s, out_i

    # Exact PyTorch reference fallback (CPU or no Triton)
    device = logits_f32.device
    seed_signed = seed_int if seed_int < (1 << 63) else seed_int - (1 << 64)
    seeds_t = torch.full((cn, 1), seed_signed, device=device, dtype=torch.int64)
    pos_t = pos_i64.to(device=device, dtype=torch.int64).unsqueeze(-1)
    best_scores = torch.full((cn,), float("-inf"), device=device, dtype=torch.float64)
    best_ids = torch.zeros((cn,), device=device, dtype=torch.int64)
    chunk_size = 16384
    inv_t_f64 = float(inv_temp)
    gc_f64 = float(gcouple)
    for start in range(0, v_loc, chunk_size):
        end = min(v_loc, start + chunk_size)
        tok_ids = torch.arange(v_start + start, v_start + end, device=device, dtype=torch.int64).unsqueeze(0)
        g_chunk = philox4x32_gumbel_torch(seeds_t, pos_t, tok_ids)
        scores = logits_f32[:, start:end].double() * inv_t_f64 + gc_f64 * g_chunk
        chunk_max, chunk_arg = scores.max(dim=-1)
        chunk_ids = chunk_arg + (v_start + start)
        better = chunk_max > best_scores
        best_scores = torch.where(better, chunk_max, best_scores)
        best_ids = torch.where(better, chunk_ids, best_ids)
    return best_scores, best_ids


# ============================================================================
# GPU-Vectorized Bit-Exact Philox4x32-10 Gumbel Noise (matches ds41_sampler.hpp)
# ============================================================================


def _mul_u32_hi_lo_i64(c: torch.Tensor, mul_const: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Overflow-free 4-op unsigned 32x32 -> (hi32, lo32) using signed int64.

    Since PHILOX_MUL0 (0xD2511F53) and PHILOX_MUL1 (0xCD9E8D57) satisfy
    m_neg = 2^32 - mul_const < 2^30, q = c * m_neg < 2^62 < 2^63 - 1 never overflows
    signed int64, cutting eager Philox ops ~3.5x vs 16-bit limb splitting.
    """
    mul_u = mul_const & 0xFFFFFFFF
    if mul_u < (1 << 31):
        p = c * mul_u
        return (p >> 32) & 0xFFFFFFFF, p & 0xFFFFFFFF
    if mul_u == (1 << 31):
        return (c >> 1) & 0xFFFFFFFF, ((c & 1) << 31) & 0xFFFFFFFF
    m_neg = (1 << 32) - mul_u
    q = c * m_neg
    lo = (-q) & 0xFFFFFFFF
    hi = (c - ((q + 0xFFFFFFFF) >> 32)) & 0xFFFFFFFF
    return hi, lo


def philox4x32_gumbel_torch(
    seed: torch.Tensor, pos: torch.Tensor, token_id: torch.Tensor
) -> torch.Tensor:
    """Bit-exact PyTorch GPU/CPU implementation of ds41::Philox4x32::gumbel_f64.

    Inputs must be broadcastable integer tensors (int64). Returns float64 Gumbel
    samples guaranteed finite (u strictly in [2^-53, 1 - 2^-53]).
    """
    mask32 = 0xFFFFFFFF
    # Reinterpret int64 bit pattern for unsigned upper 32 bits cleanly
    k0 = seed & mask32
    k1 = (seed >> 32) & mask32
    c0 = token_id & mask32
    c1 = pos & mask32
    c2 = (pos >> 32) & mask32
    c3 = torch.full_like(c0, PHILOX_DS41_C3)

    c0, c1, c2, c3, k0, k1 = torch.broadcast_tensors(c0, c1, c2, c3, k0, k1)
    c0 = c0.clone()
    c1 = c1.clone()
    c2 = c2.clone()
    c3 = c3.clone()
    k0 = k0.clone()
    k1 = k1.clone()

    for _ in range(10):
        hi0, lo0 = _mul_u32_hi_lo_i64(c0, PHILOX_MUL0)
        hi1, lo1 = _mul_u32_hi_lo_i64(c2, PHILOX_MUL1)
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + PHILOX_WEYL0) & mask32
        k1 = (k1 + PHILOX_WEYL1) & mask32

    bits52 = ((c0 << 20) ^ (c1 & 0xFFFFF)) & ((1 << 52) - 1)
    u = (bits52.to(torch.float64) + 0.5) * (1.0 / 4503599627370496.0)
    return -torch.log(-torch.log(u))


# ============================================================================
# Configurable Multi-Stage Rollout Schedule (up to K=16, Astra #H)
# ============================================================================

DEFAULT_ROLLOUT_SCHEDULE = (1, 4, 8, 16)


def parse_rollout_schedule(spec: str) -> Tuple[int, ...]:
    """Parse comma-separated rollout depths (e.g. '1,4,8,16' or '1,4,8')."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--rollout-schedule must be non-empty, got {spec!r}")
    vals = []
    for p in parts:
        try:
            k = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {p!r} in --rollout-schedule={spec!r}") from exc
        if k <= 0 or k > 76:
            raise ValueError(
                f"Rollout depth {k} in --rollout-schedule={spec!r} must be in [1, 76]"
            )
        vals.append(k)
    return tuple(vals)


@dataclass
class PhaseConfig:
    name: str
    rollout_k: int
    teacher_force_ratio: float  # fraction of batch using GT trajectory tokens for deep hidden-drift training
    failure_focus: bool
    qat_enabled: bool
    prefix_aux_weight: float


def get_phase_config(
    progress: float,
    rollout_schedule: Sequence[int] = DEFAULT_ROLLOUT_SCHEDULE,
    offline_kd_fast: bool = False,
    qat_frac: float = 0.20,
) -> PhaseConfig:
    """Map normalized training progress in [0, 1] to curriculum + failure-focus + QAT.

    For the Astra overnight K=1->2->4->6 curriculum (or 4-stage schedule in offline-kd-fast
    mode):
      0-10%   K=k0 (1), teacher-forced, QAT off
      10-35%  K=k1 (2), teacher-forced, QAT off
      35-65%  K=k2 (4), teacher-forced, QAT off
      65-80%  K=k3 (6), teacher-forced, QAT off
      80-100% K=k3 (6), teacher-forced, QAT on
    """
    sched = tuple(int(k) for k in rollout_schedule)
    if not sched:
        raise ValueError("rollout_schedule must be non-empty")

    if len(sched) == 4 and (sched == (1, 2, 4, 6) or offline_kd_fast):
        k0, k1, k2, k3 = sched
        qat_start = max(0.0, min(1.0, 1.0 - float(qat_frac)))
        if progress >= qat_start:
            return PhaseConfig(f"qat_k{k3}", rollout_k=k3, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.0)
        if progress < 0.10 * (qat_start / 0.80):
            return PhaseConfig(f"warmup_k{k0}", rollout_k=k0, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        if progress < 0.35 * (qat_start / 0.80):
            return PhaseConfig(f"rollout_k{k1}", rollout_k=k1, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        if progress < 0.65 * (qat_start / 0.80):
            return PhaseConfig(f"rollout_k{k2}", rollout_k=k2, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        return PhaseConfig(f"rollout_k{k3}", rollout_k=k3, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)

    if len(sched) == 4:
        k0, k1, k2, k3 = sched
        if progress < 0.05:
            return PhaseConfig(f"warmup_k{k0}", rollout_k=k0, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        if progress < 0.30:
            return PhaseConfig(f"causal_k{k1}", rollout_k=k1, teacher_force_ratio=0.75, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.02 if k1 >= 2 else 0.0)
        if progress < 0.60:
            return PhaseConfig(f"deep_k{k2}", rollout_k=k2, teacher_force_ratio=0.60, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.05 if k2 >= 2 else 0.0)
        if progress < 0.75:
            return PhaseConfig(f"long_k{k3}", rollout_k=k3, teacher_force_ratio=0.50, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.10 if k3 >= 2 else 0.0)
        if progress < 0.85:
            return PhaseConfig(f"failure_focus_k{k3}", rollout_k=k3, teacher_force_ratio=0.50, failure_focus=True, qat_enabled=False, prefix_aux_weight=0.10 if k3 >= 2 else 0.0)
        return PhaseConfig(f"qat_k{k3}", rollout_k=k3, teacher_force_ratio=0.50, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.10 if k3 >= 2 else 0.0)

    if len(sched) == 3:
        k0, k1, k2 = sched
        if offline_kd_fast:
            if progress < 0.15:
                return PhaseConfig(f"warmup_k{k0}", rollout_k=k0, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
            if progress < 0.50:
                return PhaseConfig(f"rollout_k{k1}", rollout_k=k1, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
            if progress < 0.80:
                return PhaseConfig(f"rollout_k{k2}", rollout_k=k2, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
            return PhaseConfig(f"qat_k{k2}", rollout_k=k2, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.0)
        if progress < 0.15:
            return PhaseConfig(f"warmup_k{k0}", rollout_k=k0, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        if progress < 0.50:
            return PhaseConfig(f"causal_k{k1}", rollout_k=k1, teacher_force_ratio=0.60, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.02 if k1 >= 2 else 0.0)
        if progress < 0.80:
            return PhaseConfig(f"deep_k{k2}", rollout_k=k2, teacher_force_ratio=0.50, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.05 if k2 >= 2 else 0.0)
        if progress < 0.90:
            return PhaseConfig(f"failure_focus_k{k2}", rollout_k=k2, teacher_force_ratio=0.50, failure_focus=True, qat_enabled=False, prefix_aux_weight=0.05 if k2 >= 2 else 0.0)
        return PhaseConfig(f"qat_k{k2}", rollout_k=k2, teacher_force_ratio=0.50, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.05 if k2 >= 2 else 0.0)

    k_max = sched[-1]
    if offline_kd_fast:
        if progress < 0.80:
            n_stages = len(sched)
            idx = min(n_stages - 1, int((progress / 0.80) * n_stages))
            k_cur = sched[idx]
            return PhaseConfig(f"stage{idx}_k{k_cur}", rollout_k=k_cur, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=False, prefix_aux_weight=0.0)
        return PhaseConfig(f"qat_k{k_max}", rollout_k=k_max, teacher_force_ratio=1.0, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.0)
    if progress < 0.75:
        n_stages = len(sched)
        idx = min(n_stages - 1, int((progress / 0.75) * n_stages))
        k_cur = sched[idx]
        tf = 1.0 if idx == 0 else max(0.50, 1.0 - 0.50 * float(idx) / float(max(1, n_stages - 1)))
        pw = 0.0 if k_cur < 2 else (0.02 + 0.08 * float(idx) / float(max(1, n_stages - 1)))
        return PhaseConfig(f"stage{idx}_k{k_cur}", rollout_k=k_cur, teacher_force_ratio=tf, failure_focus=False, qat_enabled=False, prefix_aux_weight=pw)
    if progress < 0.85:
        return PhaseConfig(f"failure_focus_k{k_max}", rollout_k=k_max, teacher_force_ratio=0.50, failure_focus=True, qat_enabled=False, prefix_aux_weight=0.10 if k_max >= 2 else 0.0)
    return PhaseConfig(f"qat_k{k_max}", rollout_k=k_max, teacher_force_ratio=0.50, failure_focus=False, qat_enabled=True, prefix_aux_weight=0.10 if k_max >= 2 else 0.0)


def build_smoke_phase_anchors(
    rollout_schedule: Sequence[int] = DEFAULT_ROLLOUT_SCHEDULE,
    offline_kd_fast: bool = False,
) -> List[float]:
    """Return representative progress values hitting EVERY curriculum stage + QAT."""
    sched = tuple(int(k) for k in rollout_schedule)
    if len(sched) == 4 and (sched == (1, 2, 4, 6) or offline_kd_fast):
        return [0.05, 0.22, 0.50, 0.72, 0.90]
    if len(sched) == 4:
        return [0.02, 0.18, 0.45, 0.68, 0.80, 0.92]
    if len(sched) == 3:
        return [0.05, 0.30, 0.65, 0.85, 0.95]
    n_stages = len(sched)
    anchors = [(i + 0.5) * (0.75 / float(n_stages)) for i in range(n_stages)]
    anchors.extend([0.80, 0.92])
    return anchors


# ============================================================================
# Live-Runtime 1-Position Alignment Shift (P0 Correctness Fix)
# ============================================================================

_STEP_SLICE_KEYS = (
    "trajectory_token_ids",
    "target_token_ids",
    "greedy_token_ids",
    "trajectory_token_logits",
    "topk_token_ids",
    "topk_logits",
    "tail_logsumexp",
    "full_logsumexp",
    "winner_token_ids",
    "dspark_topk_logits",
    "target_winner_margin",
    "draft_winner_margin",
    "teacher_confidence",
    "route_overlap",
    "incremental_experts",
    "coarse_router_probs",
    "engram_l15_rows",
)


def align_batch_to_live_offset(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Shift a trace batch by +1 position to match live EAGLE-3 & Stock DSpark contracts.

    Trace files store taps & anchor_token_id at position ``p``, and ``trajectory_token_ids``
    starting at ``p + 1`` (column 0). Both live EAGLE-3 (``src/ds41_engine.cu:3945`` /
    ``src/ds41_tp4_runtime.cu:10048``) and Stock DSpark (``tp4_teacher_extract_1214.py:2619``)
    feed ``x[p+1]`` (``traj_ids[:, 0]``) with taps from ``p`` and predict ``x[p+2]``
    (column 1, Philox position ``p + 1``). Relative RoPE ``step_pos=d`` remains ``0, 1, ...``.
    """
    traj_ids = batch.get("trajectory_token_ids", batch["target_token_ids"])
    if traj_ids.ndim < 2 or traj_ids.shape[1] < 2:
        raise ValueError(
            f"align_batch_to_live_offset requires rollout_steps >= 2, got shape {tuple(traj_ids.shape)}"
        )
    out = dict(batch)
    # Preserve original taps at position p; advance initial token to x[p+1] and Philox pos to p+1
    out["anchor_token_id"] = traj_ids[:, 0]
    out["seq_pos"] = batch["seq_pos"] + 1
    out["valid_steps"] = (batch["valid_steps"] - 1).clamp_min(0)
    for k in _STEP_SLICE_KEYS:
        if k in batch and batch[k] is not None:
            out[k] = batch[k][:, 1:]
    return out


# ============================================================================
# Exact Shared-Gumbel Draft Sampler & Analytical Agreement Loss (Astra #H)
# ============================================================================


@torch.no_grad()
def _sample_coupled_draft_tokens_exact(
    eff_logits_full: torch.Tensor,  # [B, V] FP32
    traj_seed: torch.Tensor,        # [B] int64
    pos_d: torch.Tensor,            # [B] int64
    traj_temp: torch.Tensor,        # [B] FP32
    gcouple: float,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Exact full-vocabulary coupled draft winner matching ds41::sample_coupled_draft_token.

    * For greedy rows (traj_temp <= 0 or gcouple <= 0): argmax_v(eff_logits_full[v]).
    * For sampled rows (traj_temp > 0 and gcouple > 0):
        argmax_v(eff_logits_full[v].double() / T + gcouple * Philox4x32(seed, pos, v))
      Uses the fused Triton Philox kernel on CUDA (grouped by `(seed, temp)`) and exact
      chunked PyTorch fallback on CPU, preserving strict ascending token-ID tie-breaking.
    """
    bsz, vocab_size = eff_logits_full.shape
    pred_tok = eff_logits_full.argmax(dim=-1)
    if gcouple <= 0.0:
        return pred_tok

    sampled_mask = traj_temp > 0.0
    if not bool(sampled_mask.any()):
        return pred_tok

    s_idx = torch.nonzero(sampled_mask, as_tuple=False).squeeze(-1)
    gc = float(min(max(gcouple, 0.0), 1.0))

    # Fast fused Triton path on CUDA (100x+ faster than eager PyTorch)
    if _HAS_TRITON and eff_logits_full.is_cuda:
        s_logits = eff_logits_full.index_select(0, s_idx).contiguous().float()
        s_seeds_np = traj_seed.index_select(0, s_idx).detach().cpu().numpy().view(np.uint64)
        s_temps_np = traj_temp.index_select(0, s_idx).detach().cpu().numpy().astype(np.float64)
        s_pos = pos_d.index_select(0, s_idx).contiguous()
        best_ids = torch.empty((int(s_idx.shape[0]),), device=eff_logits_full.device, dtype=torch.int64)
        # Group by unique (seed, temp) — typically 1 group for constant-seed evaluation!
        groups: Dict[Tuple[int, float], List[int]] = {}
        for i in range(int(s_idx.shape[0])):
            key = (int(s_seeds_np[i]), float(s_temps_np[i]))
            groups.setdefault(key, []).append(i)
        if len(groups) == 1:
            (seed_u64, temp_f), _ = next(iter(groups.items()))
            _, best_ids = triton_philox_gumbel_argmax(
                s_logits, s_pos, seed_u64, v_start=0, inv_temp=1.0 / temp_f, gcouple=gc
            )
        else:
            for (seed_u64, temp_f), loc_list in groups.items():
                loc_t = torch.tensor(loc_list, device=eff_logits_full.device, dtype=torch.long)
                _, g_ids = triton_philox_gumbel_argmax(
                    s_logits.index_select(0, loc_t),
                    s_pos.index_select(0, loc_t),
                    seed_u64,
                    v_start=0,
                    inv_temp=1.0 / temp_f,
                    gcouple=gc,
                )
                best_ids.index_copy_(0, loc_t, g_ids)
        pred_tok = pred_tok.clone()
        pred_tok.index_copy_(0, s_idx, best_ids)
        return pred_tok

    s_logits = eff_logits_full.index_select(0, s_idx)                # [Ns, V]
    s_seeds = traj_seed.index_select(0, s_idx).unsqueeze(-1)         # [Ns, 1]
    s_pos = pos_d.index_select(0, s_idx).unsqueeze(-1)               # [Ns, 1]
    s_inv_temp = (1.0 / traj_temp.index_select(0, s_idx).double()).unsqueeze(-1)  # [Ns, 1]

    n_s = int(s_idx.shape[0])
    device = eff_logits_full.device
    best_scores = torch.full((n_s,), float("-inf"), device=device, dtype=torch.float64)
    best_ids = torch.zeros((n_s,), device=device, dtype=torch.long)

    for start in range(0, vocab_size, chunk_size):
        end = min(vocab_size, start + chunk_size)
        tok_ids = torch.arange(start, end, device=device, dtype=torch.int64).unsqueeze(0)  # [1, C]
        g_chunk = philox4x32_gumbel_torch(s_seeds, s_pos, tok_ids)  # [Ns, C] float64
        scores = s_logits[:, start:end].double() * s_inv_temp + gc * g_chunk
        chunk_max, chunk_arg = scores.max(dim=-1)
        chunk_ids = chunk_arg + start
        better = chunk_max > best_scores  # strict '>' preserves smallest token ID on exact ties
        best_scores = torch.where(better, chunk_max, best_scores)
        best_ids = torch.where(better, chunk_ids, best_ids)

    pred_tok = pred_tok.clone()
    pred_tok.index_copy_(0, s_idx, best_ids)
    return pred_tok


# ============================================================================
# Memory-Efficient Exact Chunked Full-Vocab Tail LogSumExp (0 [N, V] Clones!)
# ============================================================================


def _mask_ids_inplace_syncfree(
    buf: torch.Tensor, ids: torch.Tensor, c0: int, c1: int
) -> None:
    """Mask entries whose global token ID falls in [c0, c1) to -inf IN-PLACE with 0 GPU syncs."""
    col0_orig = buf[:, 0].clone()
    if ids.ndim == 2:
        in_c = (ids >= c0) & (ids < c1)
        hits_0 = (ids == c0).any(dim=-1)
        local_idx = torch.where(in_c, ids - c0, torch.zeros_like(ids))
    else:
        in_c = (ids >= c0) & (ids < c1)
        hits_0 = ids == c0
        local_idx = torch.where(in_c, ids - c0, torch.zeros_like(ids)).unsqueeze(-1)
    buf.scatter_(1, local_idx, float("-inf"))
    buf[:, 0] = torch.where(hits_0, float("-inf"), col0_orig)


class _VocabTailLogSumExpFn(torch.autograd.Function):
    """Exact chunked full-vocab excluded-tail LogSumExp + greedy argmax with zero [N, V] clones.

    Computes exact:
      * ``log_z_tail   = logsumexp_{v not in tk_ids}(scale_1 * L_v)``
      * ``log_z_q_tail = logsumexp_{v not in tk_ids U {y_tok}}(scale_1 * draft_inv_t * L_v)``
      * ``greedy_pred  = argmax_v(eff_logits[v])`` (no_grad, while chunks are hot in L2)

    Never allocates or saves a full ``[N, V]`` tensor for backward; recomputes small L2-resident
    chunks in backward and accumulates ``grad_z``, ``grad_vdict``, ``grad_vbias``, ``grad_gate``
    analytically with exact gradient parity against eager full-vocab PyTorch.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,                        # [N, R] compute dtype (BF16/FP32)
        vdict: torch.Tensor,                    # [V, R] compute dtype (BF16/FP32)
        vbias: torch.Tensor,                    # [V] compute dtype (BF16/FP32)
        tk_ids: torch.Tensor,                   # [N, K_top] int64
        y_tok: Optional[torch.Tensor],          # [N] int64 (needed only when need_q_tail)
        draft_inv_t: Optional[torch.Tensor],    # [N, 1] FP32 (needed only when need_q_tail)
        gate: Optional[torch.Tensor],           # [N, 1] FP32 (optional DSpark cascade)
        dspark_cand: Optional[torch.Tensor],    # [N, K_top] FP32 (optional cascade greedy)
        need_q_tail: bool,
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = int(z.shape[0])
        v_size = int(vdict.shape[0])
        device = z.device

        log_z_tail = torch.full((n_rows, 1), float("-inf"), device=device, dtype=torch.float32)
        log_z_q_tail = (
            torch.full((n_rows, 1), float("-inf"), device=device, dtype=torch.float32)
            if need_q_tail
            else torch.zeros((n_rows, 1), device=device, dtype=torch.float32)
        )
        best_val = torch.full((n_rows,), float("-inf"), device=device, dtype=torch.float32)
        best_id = torch.zeros((n_rows,), device=device, dtype=torch.long)

        with torch.no_grad():
            for c0 in range(0, v_size, chunk_size):
                c1 = min(v_size, c0 + chunk_size)
                logits_c = F.linear(z, vdict[c0:c1], vbias[c0:c1]).float()
                if gate is not None:
                    logits_c.mul_(gate)

                # Track exact greedy argmax on the tail (and full vocab when cascade is off)
                if dspark_cand is None:
                    c_max, c_arg = logits_c.max(dim=-1)
                    better = c_max > best_val
                    best_val = torch.where(better, c_max, best_val)
                    best_id = torch.where(better, c_arg + c0, best_id)

                _mask_ids_inplace_syncfree(logits_c, tk_ids, c0, c1)

                if dspark_cand is not None:
                    c_max, c_arg = logits_c.max(dim=-1)
                    better = c_max > best_val
                    best_val = torch.where(better, c_max, best_val)
                    best_id = torch.where(better, c_arg + c0, best_id)

                chunk_lse = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                log_z_tail = torch.logaddexp(log_z_tail, chunk_lse)

                if need_q_tail:
                    if y_tok is not None:
                        _mask_ids_inplace_syncfree(logits_c, y_tok, c0, c1)
                    logits_c.mul_(draft_inv_t)
                    chunk_qlse = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                    log_z_q_tail = torch.logaddexp(log_z_q_tail, chunk_qlse)

            if dspark_cand is not None:
                cand_max, cand_col = dspark_cand.max(dim=-1)
                cand_id = torch.gather(tk_ids, dim=-1, index=cand_col.unsqueeze(-1)).squeeze(-1)
                better = (cand_max > best_val) | ((cand_max == best_val) & (cand_id < best_id))
                best_id = torch.where(better, cand_id, best_id)

        ctx.need_q_tail = need_q_tail
        ctx.chunk_size = chunk_size
        ctx.has_gate = gate is not None
        ctx.has_y_tok = y_tok is not None
        ctx.save_for_backward(
            z,
            vdict,
            vbias,
            tk_ids,
            y_tok if y_tok is not None else torch.empty(0, device=device, dtype=torch.long),
            draft_inv_t if draft_inv_t is not None else torch.empty(0, device=device, dtype=torch.float32),
            gate if gate is not None else torch.empty(0, device=device, dtype=torch.float32),
            log_z_tail,
            log_z_q_tail,
        )
        ctx.mark_non_differentiable(best_id)
        return log_z_tail, log_z_q_tail, best_id

    @staticmethod
    def backward(ctx, grad_log_z_tail, grad_log_z_q_tail, _grad_best_id):
        z, vdict, vbias, tk_ids, y_tok, draft_inv_t, gate, log_z_tail, log_z_q_tail = ctx.saved_tensors
        need_q_tail = ctx.need_q_tail
        chunk_size = ctx.chunk_size
        has_gate = ctx.has_gate
        has_y_tok = ctx.has_y_tok

        need_z = ctx.needs_input_grad[0]
        need_vdict = ctx.needs_input_grad[1]
        need_vbias = ctx.needs_input_grad[2]
        need_gate = has_gate and ctx.needs_input_grad[6]

        v_size = int(vdict.shape[0])
        comp_dtype = z.dtype

        grad_z_f32 = torch.zeros(z.shape, device=z.device, dtype=torch.float32) if need_z else None
        grad_vdict = torch.empty_like(vdict) if need_vdict else None
        grad_vbias = torch.empty_like(vbias) if need_vbias else None
        grad_gate = torch.zeros_like(gate, dtype=torch.float32) if need_gate else None

        tail_finite = torch.isfinite(log_z_tail)
        safe_lzt = torch.where(tail_finite, log_z_tail, torch.zeros_like(log_z_tail))
        g_tail = torch.where(tail_finite, grad_log_z_tail.float(), torch.zeros_like(grad_log_z_tail, dtype=torch.float32))

        if need_q_tail:
            q_finite = torch.isfinite(log_z_q_tail)
            safe_lzqt = torch.where(q_finite, log_z_q_tail, torch.zeros_like(log_z_q_tail))
            g_qtail = torch.where(
                q_finite,
                grad_log_z_q_tail.float() * draft_inv_t,
                torch.zeros_like(grad_log_z_q_tail, dtype=torch.float32),
            )
        else:
            safe_lzqt = None
            g_qtail = None

        with torch.no_grad():
            for c0 in range(0, v_size, chunk_size):
                c1 = min(v_size, c0 + chunk_size)
                vdict_c = vdict[c0:c1]
                raw_c = F.linear(z, vdict_c, vbias[c0:c1]).float()
                if has_gate:
                    logits_c = raw_c * gate
                else:
                    logits_c = raw_c

                _mask_ids_inplace_syncfree(logits_c, tk_ids, c0, c1)
                g_c = torch.exp(logits_c - safe_lzt).mul_(g_tail)

                if need_q_tail:
                    if has_y_tok:
                        _mask_ids_inplace_syncfree(logits_c, y_tok, c0, c1)
                    q_contrib = torch.exp(logits_c * draft_inv_t - safe_lzqt).mul_(g_qtail)
                    g_c.add_(q_contrib)

                if has_gate:
                    if need_gate:
                        grad_gate.add_((g_c * raw_c).sum(dim=-1, keepdim=True))
                    g_c.mul_(gate)

                g_c_dt = g_c.to(dtype=comp_dtype)
                if need_z:
                    grad_z_f32.add_((g_c_dt @ vdict_c).float())
                if need_vdict:
                    grad_vdict[c0:c1] = g_c_dt.t().mm(z)
                if need_vbias:
                    grad_vbias[c0:c1] = g_c.sum(dim=0).to(dtype=vbias.dtype)

        grad_z = grad_z_f32.to(dtype=z.dtype) if need_z else None
        return grad_z, grad_vdict, grad_vbias, None, None, None, grad_gate, None, None, None


def _select_vocab_chunk_size(n_rows: int, vocab_size: int) -> int:
    """Bound temporary chunk buffer to ~32 MiB FP32 (L2-friendly on GB10 and low RAM on CPU)."""
    target_elems = 8_388_608  # 32 MiB in FP32
    raw = max(4096, target_elems // max(1, n_rows))
    # Round down to a multiple of 4096, cap at 32768
    cs = min(32768, max(4096, (raw // 4096) * 4096))
    return min(vocab_size, cs)


def compute_analytical_gumbel_agreement_loss(
    eff_logits_full: torch.Tensor,  # [B, V] FP32
    tk_ids: torch.Tensor,           # [B, K] int64 in [0, V-1]
    tk_t_logits: torch.Tensor,      # [B, K] FP32 teacher top-K logits
    tail_lse: torch.Tensor,         # [B, 1] FP32 exact excluded-tail LSE (T=1)
    full_lse: torch.Tensor,         # [B, 1] FP32 exact full-vocab LSE (T=1)
    y_tok: torch.Tensor,            # [B] int64 trajectory token ID in [0, V-1]
    y_t_logit: torch.Tensor,        # [B, 1] FP32 exact teacher logit of y_tok
    temp_eff: torch.Tensor,         # [B, 1] FP32 effective temperature (> 0)
    gcouple: float = DEFAULT_GCOUPLE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 log-space analytical Shared-Gumbel conditional agreement lower bound (Astra #H #2).

    Computes C_y^LB = P(D = y | T = y) lower bound over S = top-K U {y} plus exact excluded tail:
      C_y^LB = q_y / (sum_{j in S} max(p_j q_y, q_j p_y) + p_R q_y + q_R p_y)
    where p = softmax(L_T / T) and q = softmax(L_D / (a * T)), a = gcouple (0.8 default).

    Evaluated strictly in FP32 log-space via:
      -log C_y^LB = logsumexp([max(log p_j, log q_j + delta_y) for j in S,
                               log p_R, log q_R + delta_y])
    where delta_y = log p_y - log q_y, eliminating underflow/overflow and NaN/Inf even
    when q_y ~ 1e-35 early in training.

    Returns:
      (neg_log_cy [B] FP32 >= 0, c_y_lb [B] FP32 in [1e-8, 1.0])
    """
    bsz, vocab_size = eff_logits_full.shape
    top_k = tk_ids.shape[-1]
    t_safe = temp_eff.clamp_min(1e-4)
    inv_t = 1.0 / t_safe
    is_t1 = (t_safe - 1.0).abs() < 1e-4

    # 1. Teacher distribution p on S = top-K U {y} and remaining tail p_R
    m_tail = tk_t_logits[:, -1:]  # smallest logit in top-K (>= every excluded tail logit)
    # Any token strictly outside top-K cannot have a teacher logit exceeding the K-th top-K logit.
    y_t_logit_capped = torch.minimum(y_t_logit, m_tail)
    tk_t_scaled = tk_t_logits * inv_t
    y_t_scaled = y_t_logit_capped * inv_t
    log_rem_vocab = math.log(float(max(vocab_size - top_k, 1)))
    # Exact at T=1; strict upper bound for 0 < T < 1 and T > 1
    tail_lse_sub1 = tail_lse + m_tail * (inv_t - 1.0)
    tail_lse_gt1 = m_tail * inv_t + log_rem_vocab
    tail_lse_non1 = torch.where(t_safe < 1.0, tail_lse_sub1, tail_lse_gt1)
    tail_lse_t = torch.where(is_t1, tail_lse, tail_lse_non1)
    log_z_tk_t = torch.logsumexp(tk_t_scaled, dim=-1, keepdim=True)
    full_lse_t = torch.where(is_t1, full_lse, torch.logaddexp(log_z_tk_t, tail_lse_t))

    matches_y = tk_ids == y_tok.unsqueeze(-1)                 # [B, K]
    in_topk_y = matches_y.any(dim=-1, keepdim=True)           # [B, 1]
    tk_col_y = matches_y.to(torch.int64).argmax(dim=-1, keepdim=True)  # [B, 1]

    log_p_tk = (tk_t_scaled - full_lse_t).clamp(min=-80.0, max=0.0)    # [B, K]
    log_p_y_in = torch.gather(log_p_tk, dim=-1, index=tk_col_y)        # [B, 1]
    log_p_y_out = (y_t_scaled - full_lse_t).clamp(min=-80.0, max=0.0)  # [B, 1]
    log_p_y = torch.where(in_topk_y, log_p_y_in, log_p_y_out)          # [B, 1]

    tail_finite = torch.isfinite(tail_lse_t)
    safe_tail_diff = torch.where(
        tail_finite, (tail_lse_t - full_lse_t).clamp(min=-80.0, max=0.0), torch.full_like(tail_lse_t, -80.0)
    )
    p_tail_orig = torch.where(tail_finite, torch.exp(safe_tail_diff), torch.zeros_like(safe_tail_diff))
    p_y_val = torch.exp(log_p_y)
    # Remove y's probability mass from excluded tail when y is outside top-K
    p_tail = torch.where(in_topk_y, p_tail_orig, (p_tail_orig - p_y_val).clamp_min(0.0))
    has_p_tail = p_tail > 1e-38
    log_p_tail = torch.where(
        has_p_tail,
        torch.log(p_tail.clamp_min(1e-38)),
        torch.full_like(p_tail, float("-inf")),
    )

    # 2. Draft distribution q = softmax(L_D / (a * T)) on the EXACT same partition S vs V \ S
    a_eff = float(gcouple) if gcouple > 0.0 else 1.0
    draft_inv_t = 1.0 / (a_eff * t_safe).clamp_min(1e-4)
    draft_scaled_full = eff_logits_full * draft_inv_t  # [B, V]
    draft_scaled_tk = torch.gather(draft_scaled_full, dim=-1, index=tk_ids)              # [B, K]
    draft_scaled_y = torch.gather(draft_scaled_full, dim=-1, index=y_tok.unsqueeze(-1))  # [B, 1]

    # Exclude BOTH top-K and y from q_tail so S and V\S are strictly disjoint
    q_tail_logits = draft_scaled_full.scatter(
        dim=-1, index=tk_ids, value=float("-inf")
    ).scatter(
        dim=-1, index=y_tok.unsqueeze(-1), value=float("-inf")
    )
    log_z_q_tail = torch.logsumexp(q_tail_logits, dim=-1, keepdim=True)  # [B, 1]
    draft_scaled_extra = torch.where(
        in_topk_y,
        torch.full_like(draft_scaled_y, float("-inf")),
        draft_scaled_y,
    )
    draft_scaled_s = torch.cat([draft_scaled_tk, draft_scaled_extra], dim=-1)  # [B, K+1]
    log_z_q_s = torch.logsumexp(draft_scaled_s, dim=-1, keepdim=True)
    log_z_q_full = torch.logaddexp(log_z_q_s, log_z_q_tail)

    log_q_tk = (draft_scaled_tk - log_z_q_full).clamp(max=0.0)     # [B, K]
    log_q_y = (draft_scaled_y - log_z_q_full).clamp(max=0.0)       # [B, 1]
    q_tail_finite = torch.isfinite(log_z_q_tail)
    log_q_tail = torch.where(
        q_tail_finite,
        (log_z_q_tail - log_z_q_full).clamp(max=0.0),
        torch.full_like(log_z_q_tail, float("-inf")),
    )

    # 3. Exact log-space -log(C_y^LB) = logsumexp([a_tk, a_extra, a_tail_p, a_tail_q])
    delta_y = (log_p_y - log_q_y).clamp(-120.0, 120.0)  # strictly finite FP32
    a_tk = torch.maximum(log_p_tk, log_q_tk + delta_y)  # [B, K]
    # For y outside top-K: max(log_p_y, log_q_y + (log_p_y - log_q_y)) == log_p_y
    a_extra = torch.where(in_topk_y, torch.full_like(log_p_y, float("-inf")), log_p_y)
    a_tail_p = log_p_tail
    a_tail_q = torch.where(
        q_tail_finite,
        log_q_tail + delta_y,
        torch.full_like(log_q_tail, float("-inf")),
    )

    terms = torch.cat([a_tk, a_extra, a_tail_p, a_tail_q], dim=-1)  # [B, K + 3]
    neg_log_cy = torch.logsumexp(terms, dim=-1).clamp_min(0.0)      # [B]
    c_y_lb = torch.exp(-neg_log_cy).clamp(1e-8, 1.0)                # [B]
    return neg_log_cy, c_y_lb


def compute_analytical_gumbel_agreement_from_stats(
    draft_tk_logits: torch.Tensor,  # [B, K] FP32 effective draft logits at tk_ids
    draft_y_logit: torch.Tensor,    # [B, 1] FP32 effective draft logit at y_tok
    log_z_q_tail: torch.Tensor,     # [B, 1] FP32 exact logsumexp_{v not in tk U {y}}(L_D[v] / (a*T))
    vocab_size: int,
    tk_ids: torch.Tensor,           # [B, K] int64 in [0, V-1]
    tk_t_logits: torch.Tensor,      # [B, K] FP32 teacher top-K logits
    tail_lse: torch.Tensor,         # [B, 1] FP32 exact excluded-tail LSE (T=1)
    full_lse: torch.Tensor,         # [B, 1] FP32 exact full-vocab LSE (T=1)
    y_tok: torch.Tensor,            # [B] int64 trajectory token ID in [0, V-1]
    y_t_logit: torch.Tensor,        # [B, 1] FP32 exact teacher logit of y_tok
    temp_eff: torch.Tensor,         # [B, 1] FP32 effective temperature (> 0)
    gcouple: float = DEFAULT_GCOUPLE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 log-space analytical Shared-Gumbel agreement using precomputed tail LSE (0 [B, V] clones)."""
    top_k = tk_ids.shape[-1]
    t_safe = temp_eff.clamp_min(1e-4)
    inv_t = 1.0 / t_safe
    is_t1 = (t_safe - 1.0).abs() < 1e-4

    # 1. Teacher distribution p on S = top-K U {y} and remaining tail p_R
    m_tail = tk_t_logits[:, -1:]
    y_t_logit_capped = torch.minimum(y_t_logit, m_tail)
    tk_t_scaled = tk_t_logits * inv_t
    y_t_scaled = y_t_logit_capped * inv_t
    log_rem_vocab = math.log(float(max(vocab_size - top_k, 1)))
    tail_lse_sub1 = tail_lse + m_tail * (inv_t - 1.0)
    tail_lse_gt1 = m_tail * inv_t + log_rem_vocab
    tail_lse_non1 = torch.where(t_safe < 1.0, tail_lse_sub1, tail_lse_gt1)
    tail_lse_t = torch.where(is_t1, tail_lse, tail_lse_non1)
    log_z_tk_t = torch.logsumexp(tk_t_scaled, dim=-1, keepdim=True)
    full_lse_t = torch.where(is_t1, full_lse, torch.logaddexp(log_z_tk_t, tail_lse_t))

    matches_y = tk_ids == y_tok.unsqueeze(-1)
    in_topk_y = matches_y.any(dim=-1, keepdim=True)
    tk_col_y = matches_y.to(torch.int64).argmax(dim=-1, keepdim=True)

    log_p_tk = (tk_t_scaled - full_lse_t).clamp(min=-80.0, max=0.0)
    log_p_y_in = torch.gather(log_p_tk, dim=-1, index=tk_col_y)
    log_p_y_out = (y_t_scaled - full_lse_t).clamp(min=-80.0, max=0.0)
    log_p_y = torch.where(in_topk_y, log_p_y_in, log_p_y_out)

    tail_finite = torch.isfinite(tail_lse_t)
    safe_tail_diff = torch.where(
        tail_finite, (tail_lse_t - full_lse_t).clamp(min=-80.0, max=0.0), torch.full_like(tail_lse_t, -80.0)
    )
    p_tail_orig = torch.where(tail_finite, torch.exp(safe_tail_diff), torch.zeros_like(safe_tail_diff))
    p_y_val = torch.exp(log_p_y)
    p_tail = torch.where(in_topk_y, p_tail_orig, (p_tail_orig - p_y_val).clamp_min(0.0))
    has_p_tail = p_tail > 1e-38
    log_p_tail = torch.where(
        has_p_tail,
        torch.log(p_tail.clamp_min(1e-38)),
        torch.full_like(p_tail, float("-inf")),
    )

    # 2. Draft distribution q = softmax(L_D / (a * T)) on S vs V \ S
    a_eff = float(gcouple) if gcouple > 0.0 else 1.0
    draft_inv_t = 1.0 / (a_eff * t_safe).clamp_min(1e-4)
    draft_scaled_tk = draft_tk_logits * draft_inv_t
    draft_scaled_y = draft_y_logit * draft_inv_t

    draft_scaled_extra = torch.where(
        in_topk_y,
        torch.full_like(draft_scaled_y, float("-inf")),
        draft_scaled_y,
    )
    draft_scaled_s = torch.cat([draft_scaled_tk, draft_scaled_extra], dim=-1)
    log_z_q_s = torch.logsumexp(draft_scaled_s, dim=-1, keepdim=True)
    log_z_q_full = torch.logaddexp(log_z_q_s, log_z_q_tail)

    log_q_tk = (draft_scaled_tk - log_z_q_full).clamp(max=0.0)
    log_q_y = (draft_scaled_y - log_z_q_full).clamp(max=0.0)
    q_tail_finite = torch.isfinite(log_z_q_tail)
    log_q_tail = torch.where(
        q_tail_finite,
        (log_z_q_tail - log_z_q_full).clamp(max=0.0),
        torch.full_like(log_z_q_tail, float("-inf")),
    )

    # 3. Exact log-space -log(C_y^LB) = logsumexp([a_tk, a_extra, a_tail_p, a_tail_q])
    delta_y = (log_p_y - log_q_y).clamp(-120.0, 120.0)
    a_tk = torch.maximum(log_p_tk, log_q_tk + delta_y)
    a_extra = torch.where(in_topk_y, torch.full_like(log_p_y, float("-inf")), log_p_y)
    a_tail_p = log_p_tail
    a_tail_q = torch.where(
        q_tail_finite,
        log_q_tail + delta_y,
        torch.full_like(log_q_tail, float("-inf")),
    )

    terms = torch.cat([a_tk, a_extra, a_tail_p, a_tail_q], dim=-1)
    neg_log_cy = torch.logsumexp(terms, dim=-1).clamp_min(0.0)
    c_y_lb = torch.exp(-neg_log_cy).clamp(1e-8, 1.0)
    return neg_log_cy, c_y_lb


# ============================================================================
# Composite Multi-Step Rollout Loss & Fast Offline KD Path
# ============================================================================


def _synthesize_engram_l15_row(
    prev_tok: torch.Tensor, cur_tok: torch.Tensor, dim: int, dtype: torch.dtype
) -> torch.Tensor:
    """Deterministic token-ID-only Engram L15 row fallback (smoke tests / v1 traces).

    Mirrors Fable #D's key invariant: the prefetched 203 GB Engram L15 row depends
    STRICTLY on token IDs (zero target hidden-state dependency).
    """
    gram = (
        prev_tok.to(torch.float32) * 1.000003
        + cur_tok.to(torch.float32) * 0.61803398875
    ).unsqueeze(-1)
    freqs = torch.arange(1, dim + 1, device=cur_tok.device, dtype=torch.float32).unsqueeze(0)
    angles = gram * (freqs * 0.0174532925) + (cur_tok.to(torch.float32).unsqueeze(-1) * 0.137)
    return (torch.sin(angles) * 0.25).to(dtype=dtype)


def _gather_candidate_logits(
    z: torch.Tensor,      # [N, R] compute dtype
    vdict: torch.Tensor,  # [V, R] compute dtype
    vbias: torch.Tensor,  # [V] compute dtype
    cand_ids: torch.Tensor,  # [N, C] int64
) -> torch.Tensor:
    """Exact differentiable candidate-shortlist logits [N, C] FP32."""
    cand_w = F.embedding(cand_ids, vdict)  # [N, C, R]
    cand_b = vbias[cand_ids]               # [N, C]
    # Matmul [N, 1, R] x [N, R, C] -> [N, C] (fast on both CUDA Tensor Cores & CPU)
    dots = torch.bmm(cand_w, z.unsqueeze(-1)).squeeze(-1)
    return (dots + cand_b).float()


def _metrics_dict_from_tensor(
    vec: List[float], k_steps: int, engram_gate: Optional[float] = None
) -> Dict[str, float]:
    out = {
        "loss": vec[0],
        "l_token": vec[1],
        "l_kd": vec[2],
        "l_winner": vec[3],
        "l_gumbel": vec[4],
        "l_survival": vec[5],
        "l_router": vec[6],
        "l_conf": vec[7],
        "l_prefix": vec[8],
        "acc_d0": vec[9],
        "acc_mean": vec[10],
        "greedy_acc_d0": vec[11],
        "greedy_acc_mean": vec[12],
        "gumbel_cy_mean": vec[13],
        "k_steps": k_steps,
    }
    if engram_gate is not None:
        out["engram_gate"] = engram_gate
    return out


def compute_eagle3_offline_kd_loss(
    model: Ds41Eagle3ResidualDrafter,
    batch: Dict[str, torch.Tensor],
    phase: PhaseConfig,
    use_dspark_cascade: bool = False,
    device: torch.device = torch.device("cuda"),
    allow_synthetic_engram: bool = False,
    engram_dropout: float = 0.0,
    align_live_offset: bool = True,
    depth_decay: float = 0.75,
    return_device_metrics: bool = False,
) -> Tuple[torch.Tensor, object]:
    """Fast Astra overnight offline KD+CE training path (ZERO online Philox, ONE batched vocab pass!).

    Runs pure teacher-forced recurrent trajectory inputs through ``model.step(..., compute_logits=False)``
    preserving full recurrent hidden-state & KV-cache gradient flow, then executes ONE batched
    ``[B*K, R] @ [R, V]`` chunked vocab projection via ``_VocabTailLogSumExpFn`` and computes:

        per_row_loss = 0.70 * L_KD65 + 0.20 * L_greedyCE + 0.10 * L_winnerCE

    reusing the exact KD full-vocab normalizer ``log_z_eff = logaddexp(log_z_tk, log_z_tail)``
    for all three terms with depth weighting ``eff_w = valid_d * (0.75 ** d)``.
    """
    if not math.isfinite(engram_dropout) or not (0.0 <= engram_dropout < 1.0):
        raise ValueError(f"engram_dropout must be in [0, 1), got {engram_dropout}")
    if align_live_offset:
        batch = align_batch_to_live_offset(batch)

    taps_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    taps = batch["taps"].to(device, dtype=taps_dtype, non_blocking=True)
    anchor_tok = batch["anchor_token_id"].to(device, dtype=torch.long, non_blocking=True)
    valid_steps = batch["valid_steps"].to(device, dtype=torch.long, non_blocking=True)
    traj_ids = batch.get("trajectory_token_ids", batch["target_token_ids"]).to(
        device, dtype=torch.long, non_blocking=True
    )
    topk_ids = batch["topk_token_ids"].to(device, dtype=torch.long, non_blocking=True)
    greedy_ids = (
        batch["greedy_token_ids"].to(device, dtype=torch.long, non_blocking=True)
        if "greedy_token_ids" in batch
        else topk_ids[:, :, 0]
    )
    topk_logits = batch["topk_logits"].to(device, dtype=torch.float32, non_blocking=True)
    tail_lse = batch["tail_logsumexp"].to(device, dtype=torch.float32, non_blocking=True)
    full_lse = batch["full_logsumexp"].to(device, dtype=torch.float32, non_blocking=True)
    winner_ids = batch["winner_token_ids"].to(device, dtype=torch.long, non_blocking=True)
    dspark_topk = (
        batch["dspark_topk_logits"].to(device, dtype=torch.float32, non_blocking=True)
        if (use_dspark_cascade and "dspark_topk_logits" in batch)
        else None
    )
    engram_rows = (
        batch["engram_l15_rows"].to(device, non_blocking=True)
        if (model.cfg.engram_tap_dim > 0 and "engram_l15_rows" in batch)
        else None
    )

    if model.cfg.engram_tap_dim > 0:
        if engram_rows is None and not allow_synthetic_engram:
            raise ValueError(
                "engram_tap_dim > 0 requires real 'engram_l15_rows' in the trace batch "
                "(synthetic Engram fallback is forbidden outside explicit smoke mode)"
            )
        if engram_rows is not None:
            if engram_rows.ndim == 4:
                engram_rows = pool_engram_l15_rows(engram_rows)
            if engram_rows.shape[-1] != model.cfg.engram_tap_dim:
                raise ValueError(
                    f"engram_l15_rows last dim ({engram_rows.shape[-1]}) != "
                    f"model.cfg.engram_tap_dim ({model.cfg.engram_tap_dim})"
                )

    bsz = int(taps.shape[0])
    vocab_size = model.cfg.vocab_size
    k_steps = min(phase.rollout_k, int(traj_ids.shape[1]))
    top_k = int(topk_ids.shape[-1])
    num_seeds = int(winner_ids.shape[-1])

    # Slice all teacher tensors up to k_steps once
    d_idx = torch.arange(k_steps, device=device, dtype=torch.long).unsqueeze(0)  # [1, K]
    valid_bool = d_idx < valid_steps.unsqueeze(1)                                # [B, K]
    valid_f = valid_bool.float()                                                 # [B, K]

    traj_k = torch.where(valid_bool, traj_ids[:, :k_steps], torch.zeros_like(traj_ids[:, :k_steps])).clamp(0, vocab_size - 1)
    greedy_k = torch.where(valid_bool, greedy_ids[:, :k_steps], torch.zeros_like(greedy_ids[:, :k_steps])).clamp(0, vocab_size - 1)
    pad_tk = torch.arange(top_k, device=device, dtype=torch.long).view(1, 1, top_k).expand(bsz, k_steps, -1)
    tk_ids_k = torch.where(valid_bool.unsqueeze(-1), topk_ids[:, :k_steps], pad_tk).clamp(0, vocab_size - 1)
    tk_logits_k = torch.where(valid_bool.unsqueeze(-1), topk_logits[:, :k_steps], torch.zeros_like(topk_logits[:, :k_steps]))
    full_lse_k = torch.where(valid_bool, full_lse[:, :k_steps], torch.zeros_like(full_lse[:, :k_steps]))
    tail_lse_k = torch.where(valid_bool, tail_lse[:, :k_steps], torch.full_like(tail_lse[:, :k_steps], float("-inf")))
    win_ids_k = torch.where(valid_bool.unsqueeze(-1), winner_ids[:, :k_steps], torch.zeros_like(winner_ids[:, :k_steps])).clamp(0, vocab_size - 1)

    z_list: List[torch.Tensor] = []
    gate_list: List[torch.Tensor] = []

    with model.cache_qat_weights():
        state = model.fuse_target_taps(taps)
        kv_cache = None
        cur_tok = anchor_tok.clamp(0, vocab_size - 1)
        prev_tok = cur_tok

        for d in range(k_steps):
            engram_row_d = None
            if model.cfg.engram_tap_dim > 0:
                if engram_rows is not None:
                    engram_row_d = engram_rows[:, d] if engram_rows.ndim == 3 else engram_rows
                else:
                    engram_row_d = _synthesize_engram_l15_row(
                        prev_tok, cur_tok, model.cfg.engram_tap_dim, state.dtype
                    )
                if engram_dropout > 0.0 and model.training:
                    keep = (torch.rand(bsz, 1, device=device) >= engram_dropout).to(dtype=engram_row_d.dtype)
                    engram_row_d = engram_row_d * keep

            out = model.step(
                token_ids=cur_tok,
                recurrent_state=state,
                kv_cache=kv_cache,
                step_pos=d,
                dspark_logits=None,
                compute_logits=False,
                engram_l15_row=engram_row_d,
            )
            z_list.append(out.vocab_latent)
            if use_dspark_cascade:
                gate_list.append(out.residual_gate.float())
            state = out.next_hidden
            kv_cache = out.kv_cache
            prev_tok = cur_tok
            cur_tok = traj_k[:, d]

        # ONE batched vocabulary head pass across ALL N = B * K tokens!
        z_all = torch.stack(z_list, dim=1).reshape(bsz * k_steps, -1)  # [N, R]
        comp_dtype = z_all.dtype
        vdict_eff = model._effective_vocab_dict(dtype=comp_dtype)
        vbias_eff = model.vocab_bias.to(dtype=comp_dtype)

        n_rows = bsz * k_steps
        tk_ids_flat = tk_ids_k.reshape(n_rows, top_k)
        greedy_flat = greedy_k.reshape(n_rows)
        win_flat = win_ids_k.reshape(n_rows, num_seeds)

        # Tiny shortlist gather for [top-K, greedy, S winners] (0 full [N, V] allocations!)
        cand_ids = torch.cat([tk_ids_flat, greedy_flat.unsqueeze(-1), win_flat], dim=-1)  # [N, K+1+S]
        cand_raw = _gather_candidate_logits(z_all, vdict_eff, vbias_eff, cand_ids)
        raw_tk = cand_raw[:, :top_k]
        raw_greedy = cand_raw[:, top_k]
        raw_win = cand_raw[:, top_k + 1 :]

        if use_dspark_cascade and dspark_topk is not None:
            gate_flat = torch.stack(gate_list, dim=1).reshape(n_rows, 1)
            ds_tk_flat = torch.where(
                valid_bool.unsqueeze(-1), dspark_topk[:, :k_steps], torch.zeros_like(dspark_topk[:, :k_steps])
            ).reshape(n_rows, top_k)
            cand_logits = ds_tk_flat + gate_flat * raw_tk
            # Effective greedy & winner logits under cascade (if in top-K, include dspark_topk)
            greedy_m = tk_ids_flat == greedy_flat.unsqueeze(-1)
            greedy_in = greedy_m.any(dim=-1)
            greedy_col = greedy_m.to(torch.long).argmax(dim=-1, keepdim=True)
            eff_greedy = torch.where(
                greedy_in,
                torch.gather(cand_logits, -1, greedy_col).squeeze(-1),
                gate_flat.squeeze(-1) * raw_greedy,
            )
            win_m = tk_ids_flat.unsqueeze(1) == win_flat.unsqueeze(-1)
            win_in = win_m.any(dim=-1)
            win_col = win_m.to(torch.long).argmax(dim=-1)
            eff_win = torch.where(
                win_in,
                torch.gather(cand_logits, -1, win_col),
                gate_flat * raw_win,
            )
            cascade_cand_for_argmax = cand_logits.detach()
        else:
            gate_flat = None
            cand_logits = raw_tk
            eff_greedy = raw_greedy
            eff_win = raw_win
            cascade_cand_for_argmax = None

        chunk_size = _select_vocab_chunk_size(n_rows, vocab_size)
        log_z_tail, _, greedy_pred_flat = _VocabTailLogSumExpFn.apply(
            z_all,
            vdict_eff,
            vbias_eff,
            tk_ids_flat,
            None,
            None,
            gate_flat,
            cascade_cand_for_argmax,
            False,
            chunk_size,
        )

    # Exact full-vocab normalizer reused across KD, greedy CE, and winner CE!
    log_z_tk = torch.logsumexp(cand_logits, dim=-1, keepdim=True)  # [N, 1]
    log_z_eff = torch.logaddexp(log_z_tk, log_z_tail)              # [N, 1]
    log_z_flat = log_z_eff.squeeze(-1)                             # [N]

    # 1. Exact 65-way teacher KD (top-64 + exact excluded tail)
    q_log_tk = cand_logits - log_z_eff
    q_log_tail = log_z_tail - log_z_eff
    tk_t_flat = tk_logits_k.reshape(n_rows, top_k)
    full_lse_flat = full_lse_k.reshape(n_rows, 1)
    tail_lse_flat = tail_lse_k.reshape(n_rows, 1)
    log_p_t_tk = (tk_t_flat - full_lse_flat).clamp(max=0.0)
    log_p_t_tail = (tail_lse_flat - full_lse_flat).clamp(max=0.0)
    p_t_65 = torch.exp(torch.cat([log_p_t_tk, log_p_t_tail], dim=-1))
    p_t_65 = p_t_65 / p_t_65.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    q_log_65 = torch.cat([q_log_tk, q_log_tail], dim=-1)
    pos_mask = p_t_65 > 0.0
    p_t_safe = torch.where(pos_mask, p_t_65, torch.ones_like(p_t_65))
    q_log_safe = torch.where(pos_mask, q_log_65, torch.zeros_like(q_log_65))
    kd_per_row = torch.where(
        pos_mask,
        p_t_65 * (torch.log(p_t_safe) - q_log_safe),
        torch.zeros_like(q_log_65),
    ).sum(dim=-1)

    # 2. Exact full-vocab greedy CE & 4-winner CE (ZERO extra full-vocab logsumexp!)
    greedy_ce_per_row = log_z_flat - eff_greedy
    winner_ce_per_row = log_z_flat - eff_win.mean(dim=-1)

    # Depth weighting: eff_w = valid_d * (0.75 ** d)
    dw = torch.tensor([depth_decay ** d for d in range(k_steps)], device=device, dtype=torch.float32).unsqueeze(0)
    eff_w = (valid_f * dw).reshape(n_rows)
    denom = eff_w.sum().clamp(min=1e-6)

    l_kd = (kd_per_row * eff_w).sum() / denom
    l_greedy_ce = (greedy_ce_per_row * eff_w).sum() / denom
    l_winner_ce = (winner_ce_per_row * eff_w).sum() / denom
    total_loss = 0.70 * l_kd + 0.20 * l_greedy_ce + 0.10 * l_winner_ce

    with torch.no_grad():
        greedy_pred = greedy_pred_flat.view(bsz, k_steps)
        g_hits = (greedy_pred == greedy_k).float() * valid_f
        per_d_denom = valid_f.sum(dim=0).clamp(min=1.0)
        g_acc_per_d = g_hits.sum(dim=0) / per_d_denom
        g_acc_d0 = g_acc_per_d[0]
        g_acc_mean = g_acc_per_d.mean()
        zero_s = torch.zeros((), device=device, dtype=torch.float32)
        metrics_t = torch.stack(
            [
                total_loss.detach(),
                l_greedy_ce.detach(),
                l_kd.detach(),
                l_winner_ce.detach(),
                zero_s,
                zero_s,
                zero_s,
                zero_s,
                zero_s,
                g_acc_d0,
                g_acc_mean,
                g_acc_d0,
                g_acc_mean,
                zero_s,
            ]
        )

    if return_device_metrics:
        return total_loss, (metrics_t, k_steps)

    vec = metrics_t.cpu().tolist()
    eg = float(model.engram_gate.detach().item()) if model.engram_gate is not None else None
    return total_loss, _metrics_dict_from_tensor(vec, k_steps, eg)


def compute_eagle3_rollout_loss(
    model: Ds41Eagle3ResidualDrafter,
    batch: Dict[str, torch.Tensor],
    phase: PhaseConfig,
    winner_temperature: float = 1.0,
    winner_tau: float = 0.5,
    gcouple: float = DEFAULT_GCOUPLE,
    gumbel_loss_weight: float = 0.25,
    use_dspark_cascade: bool = False,
    device: torch.device = torch.device("cuda"),
    allow_synthetic_engram: bool = False,
    engram_dropout: float = 0.0,
    align_live_offset: bool = False,
    return_device_metrics: bool = False,
) -> Tuple[torch.Tensor, object]:
    """Run K-step recurrent causal rollout with divergence masking & composite loss (on-policy/legacy).

    Loss formula (Astra 6.3 High + Astra #H upgrades):
      0.35 * L_token (on aligned `trajectory_token_ids`, reusing KD log_z_eff!)
      + 0.25 * L_KD (top-64 + exact excluded tail via chunked _VocabTailLogSumExpFn)
      + 0.20 * L_winner (Philox4x32-10 Gumbel-Max with `gcouple`)
      + gumbel_loss_weight * L_gumbel_agree (exact analytical Shared-Gumbel C_y^LB)
      + 0.10 * L_survival (calibrated continuation survival BCE)
      + 0.05 * L_router (masked by `has_router_labels`)
      + 0.05 * L_confidence
      + phase.prefix_aux_weight * L_prefix (only when analytical Gumbel is enabled)
    """
    if not math.isfinite(winner_tau) or winner_tau <= 0.0:
        raise ValueError(f"winner_tau must be finite and > 0, got {winner_tau}")
    if not math.isfinite(winner_temperature) or winner_temperature < 0.0:
        raise ValueError(
            f"winner_temperature must be finite and >= 0, got {winner_temperature}"
        )
    if not math.isfinite(gcouple) or not (0.0 <= gcouple <= 1.0):
        raise ValueError(f"gcouple must be finite and in [0, 1], got {gcouple}")
    if not math.isfinite(gumbel_loss_weight) or gumbel_loss_weight < 0.0:
        raise ValueError(
            f"gumbel_loss_weight must be finite and >= 0, got {gumbel_loss_weight}"
        )
    if not math.isfinite(engram_dropout) or not (0.0 <= engram_dropout < 1.0):
        raise ValueError(f"engram_dropout must be in [0, 1), got {engram_dropout}")

    if align_live_offset:
        batch = align_batch_to_live_offset(batch)

    taps_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    taps = batch["taps"].to(device, dtype=taps_dtype, non_blocking=True)                           # [B, 3, 5120]
    anchor_tok = batch["anchor_token_id"].to(device, dtype=torch.long, non_blocking=True)
    seq_pos = batch["seq_pos"].to(device, dtype=torch.int64, non_blocking=True)
    valid_steps = batch["valid_steps"].to(device, dtype=torch.long, non_blocking=True)
    traj_ids = batch.get("trajectory_token_ids", batch["target_token_ids"]).to(
        device, dtype=torch.long, non_blocking=True
    )
    topk_ids = batch["topk_token_ids"].to(device, dtype=torch.long, non_blocking=True)
    greedy_ids = (
        batch["greedy_token_ids"].to(device, dtype=torch.long, non_blocking=True)
        if "greedy_token_ids" in batch
        else topk_ids[:, :, 0]
    )
    topk_logits = batch["topk_logits"].to(device, dtype=torch.float32, non_blocking=True)
    traj_logits = (
        batch["trajectory_token_logits"].to(device, dtype=torch.float32, non_blocking=True)
        if "trajectory_token_logits" in batch
        else topk_logits[:, :, 0]
    )
    bsz = taps.shape[0]
    traj_seed = (
        batch["trajectory_seed"].to(device, dtype=torch.int64, non_blocking=True)
        if "trajectory_seed" in batch
        else torch.zeros(bsz, device=device, dtype=torch.int64)
    )
    traj_temp = (
        batch["trajectory_temperature"].to(device, dtype=torch.float32, non_blocking=True)
        if "trajectory_temperature" in batch
        else torch.zeros(bsz, device=device, dtype=torch.float32)
    )
    has_router_labels = (
        batch["has_router_labels"].to(device, non_blocking=True).float()
        if "has_router_labels" in batch
        else torch.ones(bsz, device=device, dtype=torch.float32)
    )
    tail_lse = batch["tail_logsumexp"].to(device, dtype=torch.float32, non_blocking=True)
    full_lse = batch["full_logsumexp"].to(device, dtype=torch.float32, non_blocking=True)
    dspark_topk = (
        batch["dspark_topk_logits"].to(device, dtype=torch.float32, non_blocking=True)
        if "dspark_topk_logits" in batch
        else torch.zeros_like(topk_logits)
    )
    target_margin = (
        batch["target_winner_margin"].to(device, dtype=torch.float32, non_blocking=True)
        if "target_winner_margin" in batch
        else torch.ones_like(full_lse)
    )
    teacher_conf = (
        batch["teacher_confidence"].to(device, dtype=torch.float32, non_blocking=True)
        if "teacher_confidence" in batch
        else torch.zeros_like(full_lse)
    )
    route_overlap = (
        batch["route_overlap"].to(device, dtype=torch.float32, non_blocking=True)
        if "route_overlap" in batch
        else torch.zeros_like(full_lse)
    )
    inc_experts = (
        batch["incremental_experts"].to(device, dtype=torch.float32, non_blocking=True)
        if "incremental_experts" in batch
        else torch.zeros_like(full_lse)
    )
    coarse_router = (
        batch["coarse_router_probs"].to(device, dtype=torch.float32, non_blocking=True)
        if "coarse_router_probs" in batch
        else torch.full((bsz, traj_ids.shape[1], 8), 0.125, device=device, dtype=torch.float32)
    )
    winner_seeds = batch["winner_seeds"].to(device, dtype=torch.int64, non_blocking=True)
    winner_ids = batch["winner_token_ids"].to(device, dtype=torch.long, non_blocking=True)
    engram_rows = (
        batch["engram_l15_rows"].to(device, non_blocking=True)
        if "engram_l15_rows" in batch
        else None
    )

    if model.cfg.engram_tap_dim > 0:
        if engram_rows is None and not allow_synthetic_engram:
            raise ValueError(
                "engram_tap_dim > 0 requires real 'engram_l15_rows' in the trace batch "
                "(synthetic Engram fallback is forbidden outside explicit smoke mode)"
            )
        if engram_rows is not None:
            if engram_rows.ndim == 4:
                engram_rows = pool_engram_l15_rows(engram_rows)
            if engram_rows.shape[-1] != model.cfg.engram_tap_dim:
                raise ValueError(
                    f"engram_l15_rows last dim ({engram_rows.shape[-1]}) != "
                    f"model.cfg.engram_tap_dim ({model.cfg.engram_tap_dim})"
                )

    vocab_size = model.cfg.vocab_size
    k_steps = min(phase.rollout_k, traj_ids.shape[1])
    top_k = topk_ids.shape[-1]
    pad_tk_ids = torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    fallback_t = float(winner_temperature) if winner_temperature > 0.0 else 1.0
    agree_temp = torch.where(
        traj_temp > 0.0,
        traj_temp,
        torch.full_like(traj_temp, fallback_t),
    ).unsqueeze(-1)  # [B, 1]
    a_eff = float(gcouple) if gcouple > 0.0 else 1.0
    draft_inv_t = 1.0 / (a_eff * agree_temp.clamp_min(1e-4)).clamp_min(1e-4)

    # Check once per batch whether any row requires coupled Philox sampling (0 per-depth syncs!)
    is_on_policy_mask = (
        batch["is_on_policy"].to(device, dtype=torch.bool, non_blocking=True)
        if "is_on_policy" in batch
        else torch.ones(bsz, device=device, dtype=torch.bool)
    )
    eff_traj_temp = torch.where(is_on_policy_mask, traj_temp, torch.zeros_like(traj_temp))
    sampled_idx_batch = (
        torch.nonzero(eff_traj_temp > 0.0, as_tuple=False).squeeze(-1)
        if gcouple > 0.0
        else torch.empty(0, device=device, dtype=torch.long)
    )
    has_sampled_rows = int(sampled_idx_batch.numel()) > 0

    if phase.teacher_force_ratio >= 1.0:
        use_tf_token = torch.ones(bsz, device=device, dtype=torch.bool)
    elif phase.teacher_force_ratio <= 0.0:
        use_tf_token = torch.zeros(bsz, device=device, dtype=torch.bool)
    else:
        use_tf_token = torch.rand(bsz, device=device) < phase.teacher_force_ratio

    label_alive = torch.ones(bsz, device=device, dtype=torch.float32)
    causal_alive = torch.ones(bsz, device=device, dtype=torch.float32)
    depth_weights = [0.92 ** d for d in range(k_steps)]

    loss_token_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_kd_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_winner_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_gumbel_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_surv_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_router_acc = torch.zeros((), device=device, dtype=torch.float32)
    loss_conf_acc = torch.zeros((), device=device, dtype=torch.float32)
    weight_norm = torch.zeros((), device=device, dtype=torch.float32)
    surv_norm = torch.zeros((), device=device, dtype=torch.float32)
    router_norm = torch.zeros((), device=device, dtype=torch.float32)

    step_agreement_probs: List[torch.Tensor] = []
    step_prefix_masks: List[torch.Tensor] = []
    step_acc_tensors: List[torch.Tensor] = []
    step_greedy_acc_tensors: List[torch.Tensor] = []
    step_cy_tensors: List[torch.Tensor] = []

    # Fix Bug B: --gumbel-loss-weight 0 genuinely disables the second full-vocab analytical distribution!
    need_analytical_gumbel = gumbel_loss_weight > 0.0
    chunk_size = _select_vocab_chunk_size(bsz, vocab_size)

    with model.cache_qat_weights():
        state = model.fuse_target_taps(taps)
        kv_cache = None
        cur_tok = anchor_tok.clamp(0, vocab_size - 1)
        prev_tok = cur_tok

        for d in range(k_steps):
            engram_row_d = None
            if model.cfg.engram_tap_dim > 0:
                if engram_rows is not None:
                    engram_row_d = engram_rows[:, d] if engram_rows.ndim == 3 else engram_rows
                else:
                    engram_row_d = _synthesize_engram_l15_row(
                        prev_tok, cur_tok, model.cfg.engram_tap_dim, state.dtype
                    )
                if engram_dropout > 0.0 and model.training:
                    keep = (torch.rand(bsz, 1, device=device) >= engram_dropout).to(
                        dtype=engram_row_d.dtype
                    )
                    engram_row_d = engram_row_d * keep

            out = model.step(
                token_ids=cur_tok,
                recurrent_state=state,
                kv_cache=kv_cache,
                step_pos=d,
                dspark_logits=None,
                compute_logits=False,
                engram_l15_row=engram_row_d,
            )
            z_d = out.vocab_latent
            comp_dtype = z_d.dtype
            vdict_eff = model._effective_vocab_dict(dtype=comp_dtype)
            vbias_eff = model.vocab_bias.to(dtype=comp_dtype)
            aux = out.aux.float()               # [B, 16]
            gate_d = out.residual_gate.float()  # [B, 1]

            valid_d_bool = d < valid_steps
            valid_d = valid_d_bool.float()
            mask_d = label_alive * valid_d

            y_d_safe = torch.where(
                valid_d_bool, traj_ids[:, d], torch.zeros_like(traj_ids[:, d])
            ).clamp(0, vocab_size - 1)
            greedy_d_safe = torch.where(
                valid_d_bool, greedy_ids[:, d], torch.zeros_like(greedy_ids[:, d])
            ).clamp(0, vocab_size - 1)
            y_t_logit_d = torch.where(
                valid_d_bool.unsqueeze(-1),
                traj_logits[:, d : d + 1],
                torch.zeros_like(traj_logits[:, d : d + 1]),
            )
            tk_ids_d_safe = torch.where(
                valid_d_bool.unsqueeze(-1), topk_ids[:, d], pad_tk_ids
            ).clamp(0, vocab_size - 1)
            win_tok_d_safe = torch.where(
                valid_d_bool.unsqueeze(-1), winner_ids[:, d], torch.zeros_like(winner_ids[:, d])
            ).clamp(0, vocab_size - 1)

            tk_t_logits_d = torch.where(
                valid_d_bool.unsqueeze(-1), topk_logits[:, d], torch.zeros_like(topk_logits[:, d])
            )
            full_lse_d = torch.where(
                valid_d_bool.unsqueeze(-1), full_lse[:, d : d + 1], torch.zeros_like(full_lse[:, d : d + 1])
            )
            tail_lse_d = torch.where(
                valid_d_bool.unsqueeze(-1),
                tail_lse[:, d : d + 1],
                torch.full_like(tail_lse[:, d : d + 1], float("-inf")),
            )
            dspark_tk_d = torch.where(
                valid_d_bool.unsqueeze(-1), dspark_topk[:, d], torch.zeros_like(dspark_topk[:, d])
            )
            target_margin_d = torch.where(
                valid_d_bool, target_margin[:, d], torch.zeros_like(target_margin[:, d])
            )
            teacher_conf_d = torch.where(
                valid_d_bool, teacher_conf[:, d], torch.zeros_like(teacher_conf[:, d])
            )
            route_overlap_d = torch.where(
                valid_d_bool, route_overlap[:, d], torch.zeros_like(route_overlap[:, d])
            )
            inc_experts_d = torch.where(
                valid_d_bool, inc_experts[:, d], torch.zeros_like(inc_experts[:, d])
            )
            coarse_router_d = torch.where(
                valid_d_bool.unsqueeze(-1),
                coarse_router[:, d],
                torch.full_like(coarse_router[:, d], 1.0 / float(coarse_router.shape[-1])),
            )

            sample_w = torch.ones(bsz, device=device, dtype=torch.float32)
            if phase.failure_focus:
                low_margin = (target_margin_d < 1.0).float()
                sample_w = 1.0 + 1.5 * low_margin

            eff_w = mask_d * sample_w * depth_weights[d]
            eff_sum = eff_w.sum()

            seeds_b = winner_seeds
            num_seeds = seeds_b.shape[1]
            pos_d = seq_pos + d
            if winner_temperature > 0.0:
                win_tok_d_eff = win_tok_d_safe
            else:
                win_tok_d_eff = greedy_d_safe.unsqueeze(1).expand(bsz, num_seeds)

            # Gather exact candidate logits [top-K, y, S winners] in one tiny shortlist matmul
            cand_ids = torch.cat([tk_ids_d_safe, y_d_safe.unsqueeze(-1), win_tok_d_eff], dim=-1)
            cand_raw = _gather_candidate_logits(z_d, vdict_eff, vbias_eff, cand_ids)
            draft_tk_logits = cand_raw[:, :top_k]
            raw_y_logit = cand_raw[:, top_k : top_k + 1]
            raw_win_logits = cand_raw[:, top_k + 1 :]

            if use_dspark_cascade:
                cand_logits = dspark_tk_d + gate_d * draft_tk_logits
                y_m = tk_ids_d_safe == y_d_safe.unsqueeze(-1)
                y_in = y_m.any(dim=-1, keepdim=True)
                y_col = y_m.to(torch.long).argmax(dim=-1, keepdim=True)
                eff_y_logit = torch.where(y_in, torch.gather(cand_logits, -1, y_col), gate_d * raw_y_logit)
                w_m = tk_ids_d_safe.unsqueeze(1) == win_tok_d_eff.unsqueeze(-1)
                w_in = w_m.any(dim=-1)
                w_col = w_m.to(torch.long).argmax(dim=-1)
                extra_win_logit = torch.where(w_in, torch.gather(cand_logits, -1, w_col), gate_d * raw_win_logits)
                gate_arg = gate_d
                cascade_cand_arg = cand_logits.detach()
            else:
                cand_logits = draft_tk_logits
                eff_y_logit = raw_y_logit
                extra_win_logit = raw_win_logits
                gate_arg = None
                cascade_cand_arg = None

            # Exact chunked full-vocab tail LSEs + greedy argmax (0 [B, V] scatter clones or backward saves!)
            log_z_tail, log_z_q_tail, greedy_pred_tok = _VocabTailLogSumExpFn.apply(
                z_d,
                vdict_eff,
                vbias_eff,
                tk_ids_d_safe,
                y_d_safe if need_analytical_gumbel else None,
                draft_inv_t if need_analytical_gumbel else None,
                gate_arg,
                cascade_cand_arg,
                need_analytical_gumbel,
                chunk_size,
            )

            # ---- 1 & 2. L_token + L_KD (sharing exact log_z_eff — zero duplicate full-vocab pass!) ----
            log_z_tk = torch.logsumexp(cand_logits, dim=-1, keepdim=True)
            log_z_eff = torch.logaddexp(log_z_tk, log_z_tail)
            ce_per_sample = log_z_eff.squeeze(-1) - eff_y_logit.squeeze(-1)
            loss_token_acc = loss_token_acc + (ce_per_sample * eff_w).sum()

            q_log_tk = cand_logits - log_z_eff
            q_log_tail = log_z_tail - log_z_eff
            log_p_t_tk = (tk_t_logits_d - full_lse_d).clamp(max=0.0)
            log_p_t_tail = (tail_lse_d - full_lse_d).clamp(max=0.0)
            p_t_65 = torch.exp(torch.cat([log_p_t_tk, log_p_t_tail], dim=-1))
            p_t_65 = p_t_65 / p_t_65.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            q_log_65 = torch.cat([q_log_tk, q_log_tail], dim=-1)
            pos_mask = p_t_65 > 0.0
            p_t_safe = torch.where(pos_mask, p_t_65, torch.ones_like(p_t_65))
            q_log_safe = torch.where(pos_mask, q_log_65, torch.zeros_like(q_log_65))
            kd_per_sample = torch.where(
                pos_mask,
                p_t_65 * (torch.log(p_t_safe) - q_log_safe),
                torch.zeros_like(q_log_65),
            ).sum(dim=-1)
            loss_kd_acc = loss_kd_acc + (kd_per_sample * eff_w).sum()

            # ---- 3. L_winner (Philox4x32-10 Gumbel-Max winner loss) ----
            matches = tk_ids_d_safe.unsqueeze(1) == win_tok_d_eff.unsqueeze(-1)
            in_topk = matches.any(dim=-1)

            if winner_temperature > 0.0:
                g_tk = philox4x32_gumbel_torch(
                    seeds_b.unsqueeze(-1),
                    pos_d.view(bsz, 1, 1),
                    tk_ids_d_safe.unsqueeze(1),
                ).to(torch.float32)
                g_extra = philox4x32_gumbel_torch(
                    seeds_b,
                    pos_d.view(bsz, 1),
                    win_tok_d_eff,
                ).to(torch.float32)
                scores_tk = (cand_logits.unsqueeze(1) / winner_temperature + gcouple * g_tk) / winner_tau
                score_extra = (extra_win_logit / winner_temperature + gcouple * g_extra) / winner_tau
            else:
                scores_tk = (cand_logits.unsqueeze(1) / winner_tau).expand(bsz, num_seeds, top_k)
                score_extra = extra_win_logit / winner_tau

            score_extra_masked = torch.where(
                in_topk,
                torch.full_like(score_extra, float("-inf")),
                score_extra,
            ).unsqueeze(-1)
            race_scores = torch.cat([scores_tk, score_extra_masked], dim=-1)
            log_win_probs = F.log_softmax(race_scores, dim=-1)

            tk_win_col = matches.to(torch.int64).argmax(dim=-1)
            win_col = torch.where(in_topk, tk_win_col, torch.full_like(tk_win_col, top_k))
            picked_lp = torch.gather(log_win_probs, dim=-1, index=win_col.unsqueeze(-1)).squeeze(-1)
            win_loss_per_sample = -picked_lp.mean(dim=-1)
            loss_winner_acc = loss_winner_acc + (win_loss_per_sample * eff_w).sum()

            # ---- 3b. Analytical Shared-Gumbel Agreement Loss ----
            if need_analytical_gumbel:
                neg_log_cy, c_y_lb = compute_analytical_gumbel_agreement_from_stats(
                    draft_tk_logits=cand_logits,
                    draft_y_logit=eff_y_logit,
                    log_z_q_tail=log_z_q_tail,
                    vocab_size=vocab_size,
                    tk_ids=tk_ids_d_safe,
                    tk_t_logits=tk_t_logits_d,
                    tail_lse=tail_lse_d,
                    full_lse=full_lse_d,
                    y_tok=y_d_safe,
                    y_t_logit=y_t_logit_d,
                    temp_eff=agree_temp,
                    gcouple=gcouple,
                )
                loss_gumbel_acc = loss_gumbel_acc + (neg_log_cy * eff_w).sum()
                step_agreement_probs.append(c_y_lb)
                step_prefix_masks.append(mask_d)
                with torch.no_grad():
                    step_cy_tensors.append((c_y_lb * valid_d).sum() / valid_d.sum().clamp(min=1.0))

            # ---- 4. L_survival (only run full-vocab Philox on genuinely on-policy sampled rows!) ----
            with torch.no_grad():
                if has_sampled_rows:
                    z_s = z_d.detach().index_select(0, sampled_idx_batch)
                    s_logits = F.linear(z_s, vdict_eff.detach(), vbias_eff.detach()).float()
                    if use_dspark_cascade:
                        g_s = gate_d.detach().index_select(0, sampled_idx_batch)
                        s_logits = (g_s * s_logits).scatter(
                            dim=-1,
                            index=tk_ids_d_safe.index_select(0, sampled_idx_batch),
                            src=cand_logits.detach().index_select(0, sampled_idx_batch),
                        )
                    s_pred = _sample_coupled_draft_tokens_exact(
                        eff_logits_full=s_logits,
                        traj_seed=traj_seed.index_select(0, sampled_idx_batch),
                        pos_d=pos_d.index_select(0, sampled_idx_batch),
                        traj_temp=eff_traj_temp.index_select(0, sampled_idx_batch),
                        gcouple=gcouple,
                    )
                    pred_tok = greedy_pred_tok.clone()
                    pred_tok.index_copy_(0, sampled_idx_batch, s_pred)
                else:
                    pred_tok = greedy_pred_tok
                matched_d = (pred_tok == y_d_safe).float() * valid_d
                greedy_matched_d = (greedy_pred_tok == greedy_d_safe).float() * valid_d
                valid_denom = valid_d.sum().clamp(min=1.0)
                step_acc_tensors.append(matched_d.sum() / valid_denom)
                step_greedy_acc_tensors.append(greedy_matched_d.sum() / valid_denom)
                surv_target_d = causal_alive * matched_d

            surv_logit = aux[:, AUX_IDX_SURVIVAL]
            surv_mask = causal_alive * valid_d
            surv_bce = F.binary_cross_entropy_with_logits(surv_logit, surv_target_d, reduction="none")
            loss_surv_acc = loss_surv_acc + (surv_bce * surv_mask * depth_weights[d]).sum()
            surv_norm = surv_norm + (surv_mask * depth_weights[d]).sum()

            # ---- 5. L_router ----
            ov_loss = F.mse_loss(torch.sigmoid(aux[:, AUX_IDX_ROUTE_OVERLAP]), route_overlap_d, reduction="none")
            inc_loss = F.mse_loss(torch.sigmoid(aux[:, AUX_IDX_INC_EXPERTS]), inc_experts_d, reduction="none")
            grp_logp = F.log_softmax(aux[:, AUX_IDX_COARSE_ROUTER_START:AUX_IDX_COARSE_ROUTER_END], dim=-1)
            grp_t = coarse_router_d.clamp(min=1e-7)
            grp_t = grp_t / grp_t.sum(dim=-1, keepdim=True)
            grp_kl = (grp_t * (torch.log(grp_t) - grp_logp)).sum(dim=-1)
            router_per_sample = 0.35 * ov_loss + 0.35 * inc_loss + 0.30 * grp_kl
            router_w = eff_w * has_router_labels
            loss_router_acc = loss_router_acc + (router_per_sample * router_w).sum()
            router_norm = router_norm + router_w.sum()

            # ---- 6. L_confidence ----
            conf_target = 0.5 * matched_d + 0.5 * teacher_conf_d.clamp(0.0, 1.0)
            conf_bce = F.binary_cross_entropy_with_logits(aux[:, AUX_IDX_CONFIDENCE], conf_target, reduction="none")
            loss_conf_acc = loss_conf_acc + (conf_bce * eff_w).sum()

            weight_norm = weight_norm + eff_sum

            state = out.next_hidden
            kv_cache = out.kv_cache
            next_tok_causal = pred_tok.detach()
            prev_tok = cur_tok
            cur_tok = torch.where(use_tf_token, y_d_safe, next_tok_causal)

            causal_alive = causal_alive * matched_d
            diverged_causal = (~use_tf_token) & (next_tok_causal != y_d_safe)
            label_alive = label_alive * (~diverged_causal).float() * valid_d

    denom = weight_norm.clamp(min=1e-6)
    surv_denom = surv_norm.clamp(min=1e-6)
    router_denom = router_norm.clamp(min=1e-6)

    l_token = loss_token_acc / denom
    l_kd = loss_kd_acc / denom
    l_winner = loss_winner_acc / denom
    l_gumbel = (loss_gumbel_acc / denom) if need_analytical_gumbel else torch.zeros((), device=device)
    l_survival = loss_surv_acc / surv_denom
    l_router = loss_router_acc / router_denom
    l_conf = loss_conf_acc / denom

    total_loss = (
        0.35 * l_token
        + 0.25 * l_kd
        + 0.20 * l_winner
        + gumbel_loss_weight * l_gumbel
        + 0.10 * l_survival
        + 0.05 * l_router
        + 0.05 * l_conf
    )

    l_prefix = torch.zeros((), device=device, dtype=torch.float32)
    if need_analytical_gumbel and phase.prefix_aux_weight > 0.0 and len(step_agreement_probs) >= 2:
        cum_p = torch.ones(bsz, device=device, dtype=torch.float32)
        exp_prefix = torch.zeros(bsz, device=device, dtype=torch.float32)
        prefix_norm = torch.zeros(bsz, device=device, dtype=torch.float32)
        for p_j, m_j in zip(step_agreement_probs, step_prefix_masks):
            cum_p = cum_p * (p_j * m_j)
            exp_prefix = exp_prefix + cum_p * m_j
            prefix_norm = prefix_norm + m_j
        active_steps = prefix_norm.sum().clamp(min=1.0)
        l_prefix = -exp_prefix.sum() / active_steps
        total_loss = total_loss + phase.prefix_aux_weight * l_prefix

    # Pack all scalar metrics into ONE device tensor (single transfer or deferred to log interval!)
    with torch.no_grad():
        zero_s = torch.zeros((), device=device, dtype=torch.float32)
        acc_stack = torch.stack(step_acc_tensors) if step_acc_tensors else zero_s.unsqueeze(0)
        g_stack = torch.stack(step_greedy_acc_tensors) if step_greedy_acc_tensors else zero_s.unsqueeze(0)
        cy_mean = torch.stack(step_cy_tensors).mean() if step_cy_tensors else zero_s
        metrics_t = torch.stack(
            [
                total_loss.detach(),
                l_token.detach(),
                l_kd.detach(),
                l_winner.detach(),
                l_gumbel.detach(),
                l_survival.detach(),
                l_router.detach(),
                l_conf.detach(),
                l_prefix.detach(),
                acc_stack[0],
                acc_stack.mean(),
                g_stack[0],
                g_stack.mean(),
                cy_mean,
            ]
        )

    if return_device_metrics:
        return total_loss, (metrics_t, k_steps)

    vec = metrics_t.cpu().tolist()
    eg = float(model.engram_gate.detach().item()) if model.engram_gate is not None else None
    return total_loss, _metrics_dict_from_tensor(vec, k_steps, eg)


class Eagle3RolloutTrainWrapper(nn.Module):
    """Wraps Ds41Eagle3ResidualDrafter so DDP tracks all recurrent steps cleanly."""

    def __init__(self, drafter: Ds41Eagle3ResidualDrafter):
        super().__init__()
        self.drafter = drafter

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        phase: PhaseConfig,
        winner_temperature: float,
        winner_tau: float,
        gcouple: float,
        gumbel_loss_weight: float,
        use_dspark_cascade: bool,
        device: torch.device,
        allow_synthetic_engram: bool = False,
        engram_dropout: float = 0.0,
        align_live_offset: bool = False,
        offline_kd_fast: bool = False,
        return_device_metrics: bool = False,
    ) -> Tuple[torch.Tensor, object]:
        if offline_kd_fast:
            return compute_eagle3_offline_kd_loss(
                model=self.drafter,
                batch=batch,
                phase=phase,
                use_dspark_cascade=use_dspark_cascade,
                device=device,
                allow_synthetic_engram=allow_synthetic_engram,
                engram_dropout=engram_dropout,
                align_live_offset=align_live_offset,
                return_device_metrics=return_device_metrics,
            )
        return compute_eagle3_rollout_loss(
            model=self.drafter,
            batch=batch,
            phase=phase,
            winner_temperature=winner_temperature,
            winner_tau=winner_tau,
            gcouple=gcouple,
            gumbel_loss_weight=gumbel_loss_weight,
            use_dspark_cascade=use_dspark_cascade,
            device=device,
            allow_synthetic_engram=allow_synthetic_engram,
            engram_dropout=engram_dropout,
            align_live_offset=align_live_offset,
            return_device_metrics=return_device_metrics,
        )


# ============================================================================
# Fast Autoregressive Acceptance Evaluator (Greedy + 4-Seed Shared-Gumbel)
# ============================================================================


@torch.inference_mode()
def evaluate_drafter(
    model: Ds41Eagle3ResidualDrafter,
    val_loader: DataLoader,
    device: torch.device,
    *,
    eval_k: int = 6,
    max_batches: int = 32,
    use_bf16: bool = False,
    use_dspark_cascade: bool = False,
    align_live_offset: bool = True,
    eval_gcouple: float = 1.0,
    eval_temperature: float = 1.0,
    allow_synthetic_engram: bool = False,
    packed_mxfp4: bool = False,
    world_size: int = 1,
) -> Dict[str, object]:
    """Evaluate exact autoregressive prefix acceptance (greedy & 4-seed coupled Gumbel).

    Aligned identically to Stock 3L DSpark (`tools/tp4_teacher_extract_1214.py:2619-2672`)
    when ``align_live_offset=True``. Runs under ``torch.inference_mode()`` with:
      * Shared step-0 logits between greedy and all Gumbel seeds
      * Fused Triton Philox4x32-10 Gumbel-Max argmax on CUDA
      * Optional exact simulated packed MXFP4/INT8/FP16 evaluation (``packed_mxfp4=True``)
      * Exact DDP all-reduce of integer/float sums across non-overlapping sharded ranks.
    """
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()

    max_report_k = max(8, int(eval_k))
    greedy_step_hits = torch.zeros(max_report_k, device=device, dtype=torch.float64)
    greedy_step_den = torch.zeros(max_report_k, device=device, dtype=torch.float64)
    greedy_prefix_sum = torch.zeros(max_report_k, device=device, dtype=torch.float64)

    gumbel_step_hits = torch.zeros(max_report_k, device=device, dtype=torch.float64)
    gumbel_step_den = torch.zeros(max_report_k, device=device, dtype=torch.float64)
    gumbel_prefix_sum = torch.zeros(max_report_k, device=device, dtype=torch.float64)

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    loss_den = torch.zeros((), device=device, dtype=torch.float64)
    anchors_total = torch.zeros((), device=device, dtype=torch.float64)

    vocab_size = model.cfg.vocab_size
    inv_temp = 1.0 / max(float(eval_temperature), 1e-4)
    gc = float(min(max(eval_gcouple, 0.0), 1.0))

    packed_ctx = model.simulated_packed_weights() if packed_mxfp4 else contextlib.nullcontext()
    with packed_ctx, model.cache_qat_weights():
        for b_i, batch in enumerate(val_loader):
            if max_batches > 0 and b_i >= max_batches:
                break
            if align_live_offset:
                batch = align_batch_to_live_offset(batch)

            taps_dtype = torch.bfloat16 if (device.type == "cuda" and use_bf16) else torch.float32
            taps = batch["taps"].to(device, dtype=taps_dtype, non_blocking=True)
            anchor_tok = batch["anchor_token_id"].to(device, dtype=torch.long, non_blocking=True)
            seq_pos = batch["seq_pos"].to(device, dtype=torch.int64, non_blocking=True)
            valid_steps = batch["valid_steps"].to(device, dtype=torch.long, non_blocking=True)
            topk_ids = batch["topk_token_ids"].to(device, dtype=torch.long, non_blocking=True)
            greedy_gt = (
                batch["greedy_token_ids"].to(device, dtype=torch.long, non_blocking=True)
                if "greedy_token_ids" in batch
                else topk_ids[:, :, 0]
            )
            winner_seeds = batch["winner_seeds"].to(device, dtype=torch.int64, non_blocking=True)
            winner_ids = batch["winner_token_ids"].to(device, dtype=torch.long, non_blocking=True)
            dspark_topk = (
                batch["dspark_topk_logits"].to(device, dtype=torch.float32, non_blocking=True)
                if (use_dspark_cascade and "dspark_topk_logits" in batch)
                else None
            )
            engram_rows = (
                batch["engram_l15_rows"].to(device, non_blocking=True)
                if (model.cfg.engram_tap_dim > 0 and "engram_l15_rows" in batch)
                else None
            )
            if engram_rows is not None and engram_rows.ndim == 4:
                engram_rows = pool_engram_l15_rows(engram_rows)

            bsz = int(taps.shape[0])
            avail_k = int(greedy_gt.shape[1])
            k_cur = min(int(eval_k), avail_k)
            if k_cur <= 0:
                continue
            n_seeds = int(winner_ids.shape[-1])
            anchors_total += float(bsz)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                state0_in = model.fuse_target_taps(taps)
                cur_tok0 = anchor_tok.clamp(0, vocab_size - 1)

                # Helper to compute effective logits [B_cur, V] FP32 from vocab_latent
                def _step_logits(out_step, d_step: int, row_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
                    z = out_step.vocab_latent
                    vdict = model._effective_vocab_dict(dtype=z.dtype)
                    vbias = model.vocab_bias.to(dtype=z.dtype)
                    lg = F.linear(z, vdict, vbias).float()
                    if use_dspark_cascade and dspark_topk is not None:
                        tk_d = topk_ids[:, d_step].clamp(0, vocab_size - 1)
                        ds_d = dspark_topk[:, d_step]
                        if row_idx is not None:
                            tk_d = tk_d.index_select(0, row_idx)
                            ds_d = ds_d.index_select(0, row_idx)
                        g = out_step.residual_gate.float()
                        cand = ds_d + g * torch.gather(lg, dim=-1, index=tk_d)
                        lg = (g * lg).scatter(dim=-1, index=tk_d, src=cand)
                    return lg

                def _engram_for(d_step: int, prev_t: torch.Tensor, cur_t: torch.Tensor, ref_dtype: torch.dtype, row_idx: Optional[torch.Tensor] = None):
                    if model.cfg.engram_tap_dim <= 0:
                        return None
                    if engram_rows is not None:
                        er = engram_rows[:, d_step] if engram_rows.ndim == 3 else engram_rows
                        return er.index_select(0, row_idx) if row_idx is not None else er
                    if allow_synthetic_engram:
                        return _synthesize_engram_l15_row(prev_t, cur_t, model.cfg.engram_tap_dim, ref_dtype)
                    return None

                # ---- Step d=0 shared across greedy AND all S Gumbel seeds! ----
                out0 = model.step(
                    token_ids=cur_tok0,
                    recurrent_state=state0_in,
                    kv_cache=None,
                    step_pos=0,
                    compute_logits=False,
                    engram_l15_row=_engram_for(0, cur_tok0, cur_tok0, state0_in.dtype),
                )
                logits0 = _step_logits(out0, 0)  # [B, V] FP32

                # Compute clean validation CE loss at d=0 on greedy target
                valid0 = 0 < valid_steps
                gt0 = torch.where(valid0, greedy_gt[:, 0], torch.zeros_like(greedy_gt[:, 0])).clamp(0, vocab_size - 1)
                ce0 = F.cross_entropy(logits0, gt0, reduction="none")
                loss_sum += (ce0 * valid0.float()).sum().to(torch.float64)
                loss_den += valid0.float().sum().to(torch.float64)

                # ---- Pass A: Autoregressive Greedy Rollout (d = 0..k_cur-1) ----
                g_alive = torch.ones(bsz, device=device, dtype=torch.bool)
                g_acc = torch.zeros(bsz, device=device, dtype=torch.float64)

                pred_g = logits0.argmax(dim=-1)
                hit0 = (pred_g == gt0) & valid0
                greedy_step_hits[0] += hit0.sum().to(torch.float64)
                greedy_step_den[0] += valid0.sum().to(torch.float64)
                g_alive &= hit0
                g_acc += g_alive.to(torch.float64)
                greedy_prefix_sum[0] += g_acc.sum()

                g_state = out0.next_hidden
                g_kv = out0.kv_cache
                g_prev = cur_tok0
                g_cur = pred_g

                for d in range(1, k_cur):
                    out_d = model.step(
                        token_ids=g_cur,
                        recurrent_state=g_state,
                        kv_cache=g_kv,
                        step_pos=d,
                        compute_logits=False,
                        engram_l15_row=_engram_for(d, g_prev, g_cur, g_state.dtype),
                    )
                    logits_d = _step_logits(out_d, d)
                    pred_g = logits_d.argmax(dim=-1)
                    valid_d = d < valid_steps
                    gt_d = torch.where(valid_d, greedy_gt[:, d], torch.zeros_like(greedy_gt[:, d])).clamp(0, vocab_size - 1)
                    hit_d = (pred_g == gt_d) & valid_d
                    greedy_step_hits[d] += hit_d.sum().to(torch.float64)
                    greedy_step_den[d] += valid_d.sum().to(torch.float64)
                    g_alive &= hit_d
                    g_acc += g_alive.to(torch.float64)
                    greedy_prefix_sum[d] += g_acc.sum()

                    # Accumulate multi-step CE on alive prefix for informative val_loss
                    ce_d = F.cross_entropy(logits_d, gt_d, reduction="none")
                    loss_sum += (ce_d * valid_d.float()).sum().to(torch.float64)
                    loss_den += valid_d.float().sum().to(torch.float64)

                    g_state = out_d.next_hidden
                    g_kv = out_d.kv_cache
                    g_prev = g_cur
                    g_cur = pred_g

                # Hold prefix sum flat beyond k_cur (matches eval-dspark for K > native block)
                for d in range(k_cur, max_report_k):
                    greedy_prefix_sum[d] += g_acc.sum()

                # ---- Pass B: Exact Shared-Gumbel Autoregressive Rollout across all S seeds ----
                def _sample_seed_batch(
                    lg_f32: torch.Tensor, pos_vec: torch.Tensor, seeds_vec: torch.Tensor
                ) -> torch.Tensor:
                    if gc <= 0.0:
                        return lg_f32.argmax(dim=-1)
                    seeds_np = seeds_vec.detach().cpu().numpy().view(np.uint64)
                    uniq = np.unique(seeds_np)
                    if uniq.size == 1:
                        _, idx = triton_philox_gumbel_argmax(
                            lg_f32, pos_vec, int(uniq[0]), v_start=0, inv_temp=inv_temp, gcouple=gc
                        )
                        return idx
                    out_idx = torch.empty((int(lg_f32.shape[0]),), device=device, dtype=torch.int64)
                    for u_seed in uniq.tolist():
                        loc = torch.from_numpy(np.flatnonzero(seeds_np == u_seed)).to(device=device, dtype=torch.long)
                        _, idx = triton_philox_gumbel_argmax(
                            lg_f32.index_select(0, loc),
                            pos_vec.index_select(0, loc),
                            int(u_seed),
                            v_start=0,
                            inv_temp=inv_temp,
                            gcouple=gc,
                        )
                        out_idx.index_copy_(0, loc, idx)
                    return out_idx

                inv_s = 1.0 / float(max(1, n_seeds))
                for s_idx in range(n_seeds):
                    seeds_s = winner_seeds[:, s_idx]
                    s_alive = torch.ones(bsz, device=device, dtype=torch.bool)
                    s_acc = torch.zeros(bsz, device=device, dtype=torch.float64)

                    # Reuse logits0 from shared step d=0!
                    pred_s = _sample_seed_batch(logits0, seq_pos, seeds_s)
                    gt_w0 = torch.where(valid0, winner_ids[:, 0, s_idx], torch.zeros_like(winner_ids[:, 0, s_idx])).clamp(0, vocab_size - 1)
                    hit_s0 = (pred_s == gt_w0) & valid0
                    gumbel_step_hits[0] += hit_s0.sum().to(torch.float64) * inv_s
                    gumbel_step_den[0] += valid0.sum().to(torch.float64) * inv_s
                    s_alive &= hit_s0
                    s_acc += s_alive.to(torch.float64)
                    gumbel_prefix_sum[0] += s_acc.sum() * inv_s

                    s_state = out0.next_hidden
                    s_kv = out0.kv_cache
                    s_prev = cur_tok0
                    s_cur = pred_s

                    for d in range(1, k_cur):
                        out_d = model.step(
                            token_ids=s_cur,
                            recurrent_state=s_state,
                            kv_cache=s_kv,
                            step_pos=d,
                            compute_logits=False,
                            engram_l15_row=_engram_for(d, s_prev, s_cur, s_state.dtype),
                        )
                        logits_d = _step_logits(out_d, d)
                        pred_s = _sample_seed_batch(logits_d, seq_pos + d, seeds_s)
                        valid_d = d < valid_steps
                        gt_wd = torch.where(valid_d, winner_ids[:, d, s_idx], torch.zeros_like(winner_ids[:, d, s_idx])).clamp(0, vocab_size - 1)
                        hit_sd = (pred_s == gt_wd) & valid_d
                        gumbel_step_hits[d] += hit_sd.sum().to(torch.float64) * inv_s
                        gumbel_step_den[d] += valid_d.sum().to(torch.float64) * inv_s
                        s_alive &= hit_sd
                        s_acc += s_alive.to(torch.float64)
                        gumbel_prefix_sum[d] += s_acc.sum() * inv_s

                        s_state = out_d.next_hidden
                        s_kv = out_d.kv_cache
                        s_prev = s_cur
                        s_cur = pred_s

                    for d in range(k_cur, max_report_k):
                        gumbel_prefix_sum[d] += s_acc.sum() * inv_s

    # Exact DDP all-reduce across sharded ranks
    if world_size > 1 and dist.is_initialized():
        pack = torch.cat(
            [
                greedy_step_hits,
                greedy_step_den,
                greedy_prefix_sum,
                gumbel_step_hits,
                gumbel_step_den,
                gumbel_prefix_sum,
                loss_sum.unsqueeze(0),
                loss_den.unsqueeze(0),
                anchors_total.unsqueeze(0),
            ]
        )
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
        k_len = max_report_k
        greedy_step_hits = pack[0:k_len]
        greedy_step_den = pack[k_len : 2 * k_len]
        greedy_prefix_sum = pack[2 * k_len : 3 * k_len]
        gumbel_step_hits = pack[3 * k_len : 4 * k_len]
        gumbel_step_den = pack[4 * k_len : 5 * k_len]
        gumbel_prefix_sum = pack[5 * k_len : 6 * k_len]
        loss_sum = pack[6 * k_len]
        loss_den = pack[6 * k_len + 1]
        anchors_total = pack[6 * k_len + 2]

    n_anc = max(float(anchors_total.item()), 1.0)
    val_loss = float((loss_sum / loss_den.clamp(min=1.0)).item()) if float(loss_den.item()) > 0.0 else float("inf")
    g_step_acc = (greedy_step_hits / greedy_step_den.clamp(min=1.0)).cpu().tolist()
    gm_step_acc = (gumbel_step_hits / gumbel_step_den.clamp(min=1.0)).cpu().tolist()
    g_pref = (greedy_prefix_sum / n_anc).cpu().tolist()
    gm_pref = (gumbel_prefix_sum / n_anc).cpu().tolist()

    if was_training:
        model.train()

    elapsed = time.perf_counter() - t0
    res: Dict[str, object] = {
        "val_loss": val_loss,
        "val_acc_d0": gm_step_acc[0],
        "val_greedy_d0": g_step_acc[0],
        "val_greedy_step_acc": [round(float(x), 4) for x in g_step_acc[:6]],
        "val_gumbel_step_acc": [round(float(x), 4) for x in gm_step_acc[:6]],
        "val_greedy_accept_k1": float(g_pref[0]),
        "val_greedy_accept_k2": float(g_pref[1]),
        "val_greedy_accept_k3": float(g_pref[2]),
        "val_greedy_accept_k4": float(g_pref[3]),
        "val_greedy_accept_k5": float(g_pref[4]),
        "val_greedy_accept_k6": float(g_pref[5]),
        "val_greedy_accept_k8": float(g_pref[7]),
        "val_gumbel_accept_k1": float(gm_pref[0]),
        "val_gumbel_accept_k2": float(gm_pref[1]),
        "val_gumbel_accept_k3": float(gm_pref[2]),
        "val_gumbel_accept_k4": float(gm_pref[3]),
        "val_gumbel_accept_k5": float(gm_pref[4]),
        "val_gumbel_accept_k6": float(gm_pref[5]),
        "val_gumbel_accept_k8": float(gm_pref[7]),
        "val_greedy_expected_accept": [round(float(x), 4) for x in g_pref[:8]],
        "val_gumbel_expected_accept": [round(float(x), 4) for x in gm_pref[:8]],
        "eval_anchors": int(round(float(anchors_total.item()))),
        "eval_k": int(eval_k),
        "eval_gcouple": gc,
        "eval_temperature": float(eval_temperature),
        "packed_mxfp4": bool(packed_mxfp4),
        "eval_elapsed_s": round(elapsed, 2),
    }
    for d_i in range(6):
        res[f"val_greedy_d{d_i}"] = float(g_step_acc[d_i])
        res[f"val_gumbel_d{d_i}"] = float(gm_step_acc[d_i])
    return res


def _verify_finite_grads(model: nn.Module, loss_val: float, grad_norm: float, step: int) -> None:
    if not math.isfinite(loss_val) or not math.isfinite(grad_norm):
        raise RuntimeError(
            f"Non-finite training state at step {step}: loss={loss_val}, grad_norm={grad_norm}"
        )
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient detected on {name} at step {step}")


def _verify_finite_params(model: nn.Module, step: int) -> None:
    params = [p for p in model.parameters()]
    if hasattr(torch, "_foreach_norm") and params:
        norms = torch._foreach_norm(params)
        total = torch.stack(norms).sum()
        if not bool(torch.isfinite(total).item()):
            for name, p in model.named_parameters():
                if not torch.isfinite(p).all():
                    raise RuntimeError(f"Non-finite parameter detected on {name} at step {step}")
        return
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise RuntimeError(f"Non-finite parameter detected on {name} at step {step}")


def _build_optimizer(
    drafter: Ds41Eagle3ResidualDrafter,
    *,
    lr: float,
    weight_decay: float,
    vocab_lr_mult: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Create AdamW with separate dictionary LR multiplier and zero weight decay on norms/biases."""
    vocab_params: List[nn.Parameter] = []
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, p in drafter.named_parameters():
        if not p.requires_grad:
            continue
        if name == "vocab_dict":
            vocab_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    param_groups = []
    if vocab_params:
        param_groups.append(
            {
                "params": vocab_params,
                "lr": lr * vocab_lr_mult,
                "lr_multiplier": float(vocab_lr_mult),
                "weight_decay": float(weight_decay),
            }
        )
    if decay_params:
        param_groups.append(
            {
                "params": decay_params,
                "lr": lr,
                "lr_multiplier": 1.0,
                "weight_decay": float(weight_decay),
            }
        )
    if no_decay_params:
        param_groups.append(
            {
                "params": no_decay_params,
                "lr": lr,
                "lr_multiplier": 1.0,
                "weight_decay": 0.0,
            }
        )

    kwargs = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(param_groups, **kwargs)


def _format_eval_report(
    step_label: str,
    vm: Dict[str, object],
    packed_vm: Optional[Dict[str, object]] = None,
) -> str:
    g_d = ", ".join(f"{x:.4f}" for x in vm["val_greedy_step_acc"])
    gm_d = ", ".join(f"{x:.4f}" for x in vm["val_gumbel_step_acc"])
    g_k16 = " ".join(f"@{k}={vm[f'val_greedy_accept_k{k}']:.4f}" for k in range(1, 7))
    gm_k16 = " ".join(f"@{k}={vm[f'val_gumbel_accept_k{k}']:.4f}" for k in range(1, 7))
    lines = [
        (
            f"  [eval {step_label} K={vm['eval_k']} N={vm['eval_anchors']}] "
            f"val_loss={vm['val_loss']:.4f} val_acc_d0={vm['val_acc_d0']:.4f} "
            f"val_greedy_d0={vm['val_greedy_d0']:.4f} ({vm['eval_elapsed_s']:.2f}s)"
        ),
        (
            f"    greedy  E[accept]: {g_k16} (@8={vm['val_greedy_accept_k8']:.4f}) "
            f"| d0..d5=[{g_d}]"
        ),
        (
            f"    gumbel  E[accept]: {gm_k16} (@8={vm['val_gumbel_accept_k8']:.4f}) "
            f"| d0..d5=[{gm_d}] (T={vm['eval_temperature']:.1f}, gc={vm['eval_gcouple']:.2f})"
        ),
    ]
    if packed_vm is not None:
        pg_k16 = " ".join(f"@{k}={packed_vm[f'val_greedy_accept_k{k}']:.4f}" for k in range(1, 7))
        pgm_k16 = " ".join(f"@{k}={packed_vm[f'val_gumbel_accept_k{k}']:.4f}" for k in range(1, 7))
        lines.append(
            f"    packed  greedy   : {pg_k16} (@8={packed_vm['val_greedy_accept_k8']:.4f}) "
            f"| d0={packed_vm['val_greedy_d0']:.4f}"
        )
        lines.append(
            f"    packed  gumbel   : {pgm_k16} (@8={packed_vm['val_gumbel_accept_k8']:.4f}) "
            f"| d0={packed_vm['val_acc_d0']:.4f} (MXFP4/INT8/FP16, {packed_vm['eval_elapsed_s']:.2f}s)"
        )
    return "\n".join(lines)


# ============================================================================
# Cosine Schedule, Checkpointing & DDP Helpers
# ============================================================================


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_decay)


def init_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        if torch.cuda.is_available():
            n_gpus = max(1, torch.cuda.device_count())
            gpu_idx = local_rank % n_gpus
            torch.cuda.set_device(gpu_idx)
            # Use NCCL when each local rank has its own GPU (e.g. 4-Spark --nproc_per_node=1);
            # fall back to Gloo when multiple local ranks share 1 GPU (e.g. single-node 2-rank DDP smoke).
            backend = "nccl" if local_world_size <= n_gpus else "gloo"
        else:
            backend = "gloo"
        dist.init_process_group(backend=backend)
        return rank, world_size, local_rank
    return 0, 1, 0


def save_checkpoint(
    path: str,
    model: Ds41Eagle3ResidualDrafter,
    optimizer: torch.optim.Optimizer,
    step: int,
    metrics: Dict[str, float],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "metrics": metrics,
        },
        path,
    )


# ============================================================================
# Smoke-Test Suite (Live GPU Verification in < 30s)
# ============================================================================


def run_smoke_test(args: argparse.Namespace) -> None:
    """E2E verification: Philox + P0.2 Engram + 1-pos align + offline KD + eval E[accept] + MXFP4 export."""
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    rollout_schedule = parse_rollout_schedule(args.rollout_schedule)
    max_k = max(rollout_schedule)
    trace_k = max(max_k + (1 if args.align_live_offset else 0), 9 if args.align_live_offset else 8)
    smoke_offline = True if args.offline_kd_fast is None else bool(args.offline_kd_fast)

    engram_tap_dim = 256 if args.engram_tap else 0
    print("=== DS4.1 EAGLE-3 L2-Resident Overnight Suite (Astra #H v0.7) — LIVE SMOKE TEST ===")
    print(f"  Device           : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  BF16 autocast    : {use_bf16}")
    print(f"  Vocab rank       : {args.vocab_rank}")
    print(f"  Num passes       : {args.num_passes} (0 B extra packed L2 weights)")
    print(f"  Rollout schedule : {rollout_schedule} (max K={max_k}, align_live_offset={args.align_live_offset}, offline_kd_fast={smoke_offline})")
    print(f"  Gumbel coupling  : gcouple={args.gcouple} | eval_gcouple={args.eval_gcouple} | analytical_weight={args.gumbel_loss_weight}")
    print(f"  Engram tap       : {engram_tap_dim} ({ENGRAM_L15_POOL_SPEC_ID if engram_tap_dim > 0 else 'disabled'})")

    # 1. Verify PyTorch Philox4x32-10, Triton/CPU argmax parity, P0.2 Engram pool, and analytical Gumbel
    test_seeds = np.array([1214, 999999999999, (1 << 61) + 7], dtype=np.uint64)
    test_pos = np.array([0, 42, 1048575], dtype=np.uint64)
    test_tok = np.array([0, 128799, 129279], dtype=np.uint32)
    g_np = philox4x32_gumbel_np(test_seeds[:, None], test_pos[:, None], test_tok[None, :])
    g_pt = philox4x32_gumbel_torch(
        torch.from_numpy(test_seeds.astype(np.int64)).to(device).unsqueeze(-1),
        torch.from_numpy(test_pos.astype(np.int64)).to(device).unsqueeze(-1),
        torch.from_numpy(test_tok.astype(np.int64)).to(device).unsqueeze(0),
    ).cpu().numpy()
    philox_err = float(np.max(np.abs(g_np - g_pt)))
    if not (philox_err < 1e-12):
        raise RuntimeError(f"Philox4x32 mismatch: {philox_err}")

    # Verify triton_philox_gumbel_argmax bit-exact parity vs NumPy reference (incl. gcouple=1.0 and 0.8)
    g_arg = torch.Generator(device="cpu").manual_seed(123)
    lg_par = torch.randn((4, 2048), generator=g_arg, dtype=torch.float32) * 1.5
    pos_par = torch.tensor([0, 7, 1024, 99999], dtype=torch.int64)
    for test_gc in (1.0, 0.8):
        _, idx_fast = triton_philox_gumbel_argmax(
            lg_par.to(device), pos_par.to(device), 0x11111111, v_start=0, inv_temp=1.0, gcouple=test_gc
        )
        g_ref_np = philox4x32_gumbel_np(
            np.uint64(0x11111111),
            pos_par.numpy().astype(np.uint64)[:, None],
            np.arange(2048, dtype=np.uint32)[None, :],
        )
        idx_ref = np.argmax(lg_par.numpy().astype(np.float64) + test_gc * g_ref_np, axis=-1)
        if not np.array_equal(idx_fast.cpu().numpy(), idx_ref):
            raise RuntimeError(f"triton_philox_gumbel_argmax mismatch at gc={test_gc}: {idx_fast.cpu().numpy()} != {idx_ref}")

    # Verify frozen P0.2 Engram L15 pooling bit-exactness (24x256 -> 256 BF16 + partial mask + 0/24 fallback)
    rng_eng = torch.Generator(device="cpu").manual_seed(1214)
    raw_24 = torch.randn((4, ENGRAM_ROWS_PER_LAYER, ENGRAM_ROW_DIM), generator=rng_eng, dtype=torch.bfloat16)
    pooled_full = pool_engram_l15_rows(raw_24)
    ref_full = raw_24.float().mean(dim=-2).to(torch.bfloat16)
    if not torch.equal(pooled_full, ref_full):
        raise RuntimeError("Frozen P0.2 Engram L15 pooling mismatch against golden_teacher reference")
    all_true_mask = torch.ones((4, ENGRAM_ROWS_PER_LAYER), dtype=torch.bool)
    if not torch.equal(pool_engram_l15_rows(raw_24, present_mask=all_true_mask), ref_full):
        raise RuntimeError("Frozen P0.2 Engram L15 all-True mask mismatch")
    zero_mask = torch.zeros((4, ENGRAM_ROWS_PER_LAYER), dtype=torch.bool)
    if not torch.equal(pool_engram_l15_rows(raw_24, present_mask=zero_mask), torch.zeros_like(ref_full)):
        raise RuntimeError("Frozen P0.2 Engram L15 0/24 cache-miss fallback failed")

    # Verify analytical Shared-Gumbel agreement log-space vs linear-space exact equivalence
    v_test, k_test = 256, 16
    g_test = torch.Generator(device="cpu").manual_seed(42)
    t_logits_test = torch.randn((4, v_test), generator=g_test, dtype=torch.float32) * 2.0
    d_logits_test = torch.randn((4, v_test), generator=g_test, dtype=torch.float32) * 2.0
    t_logits_test[3, 0] = 45.0
    d_logits_test[3, 5] = 45.0
    tk_vals_t, tk_ids_t = torch.topk(t_logits_test, k_test, dim=-1)
    full_lse_t = torch.logsumexp(t_logits_test, dim=-1, keepdim=True)
    excl_t = t_logits_test.scatter(-1, tk_ids_t, float("-inf"))
    tail_lse_t = torch.logsumexp(excl_t, dim=-1, keepdim=True)
    out_id = int(torch.nonzero(excl_t[1] > -1e30, as_tuple=False)[0].item())
    y_test = torch.tensor([int(tk_ids_t[0, 0]), out_id, int(tk_ids_t[2, 3]), int(tk_ids_t[3, 0])], dtype=torch.long)
    y_t_logit_test = t_logits_test[torch.arange(4), y_test].unsqueeze(-1)
    neg_log_cy_t, cy_t = compute_analytical_gumbel_agreement_loss(
        eff_logits_full=d_logits_test.to(device),
        tk_ids=tk_ids_t.to(device),
        tk_t_logits=tk_vals_t.to(device),
        tail_lse=tail_lse_t.to(device),
        full_lse=full_lse_t.to(device),
        y_tok=y_test.to(device),
        y_t_logit=y_t_logit_test.to(device),
        temp_eff=torch.ones((4, 1), device=device),
        gcouple=args.gcouple,
    )
    if not (torch.isfinite(neg_log_cy_t).all() and torch.isfinite(cy_t).all()):
        raise RuntimeError(f"Non-finite analytical Gumbel loss in self-check: {neg_log_cy_t}, {cy_t}")
    a_ref = args.gcouple if args.gcouple > 0.0 else 1.0
    p_full_ref = torch.softmax(t_logits_test.double(), dim=-1)
    q_full_ref = torch.softmax(d_logits_test.double() / a_ref, dim=-1)
    max_cy_err = 0.0
    for r_i in range(3):
        s_set = set(tk_ids_t[r_i].tolist())
        y_i = int(y_test[r_i].item())
        s_set.add(y_i)
        s_idx = sorted(s_set)
        p_s = p_full_ref[r_i, s_idx]
        q_s = q_full_ref[r_i, s_idx]
        p_y = p_full_ref[r_i, y_i]
        q_y = q_full_ref[r_i, y_i]
        p_r = (1.0 - p_s.sum()).clamp_min(0.0)
        q_r = (1.0 - q_s.sum()).clamp_min(0.0)
        cy_ref = float((q_y / (torch.maximum(p_s * q_y, q_s * p_y).sum() + p_r * q_y + q_r * p_y)).item())
        max_cy_err = max(max_cy_err, abs(float(cy_t[r_i].item()) - cy_ref))
    if not (max_cy_err < 1e-5):
        raise RuntimeError(f"Analytical Gumbel log-space vs FP64 linear mismatch: {max_cy_err}")
    print(
        f"  [1/5] Philox4x32 err={philox_err:.2e} | Triton/CPU argmax bit-exact | P0.2 Engram pool bit-exact | "
        f"Analytical Gumbel C_y^LB err={max_cy_err:.2e} (PASS)"
    )

    # 2. Build model & verify exact L2 byte budget
    tap_bottleneck = int(getattr(args, "tap_bottleneck", 128))
    target_embed_path = str(getattr(args, "target_embed_path", "") or "")
    cfg = Eagle3Config(
        vocab_rank=args.vocab_rank,
        tap_bottleneck=tap_bottleneck,
        dspark_residual_cascade=args.dspark_cascade,
        enable_session_lora=args.session_lora,
        engram_tap_dim=engram_tap_dim,
        num_passes=args.num_passes,
        use_target_embed_adapter=bool(target_embed_path),
    )
    model = Ds41Eagle3ResidualDrafter(cfg).to(device)
    target_embed_t: Optional[torch.Tensor] = None
    if target_embed_path:
        target_embed_t = load_target_embed_tensor(
            target_embed_path,
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.target_hidden_size,
            device=device,
        )
        model.set_target_embed(target_embed_t)
    if args.init_vocab_svd:
        svd_info = init_vocab_dict_from_svd(model, args.init_vocab_svd)
        print(f"        SVD vocab_dict init: {svd_info['source_rank']}->{svd_info['target_rank']} rms={svd_info['target_rms']:.5f}")
    budget = model.verify_l2_budget_bytes(include_session_lora=False)
    print(
        f"  [2/5] Model L2 Budget (passes={cfg.num_passes}): {budget['total_packed_bytes']:,} bytes "
        f"({budget['total_packed_bytes'] / 1e6:.6f} MB < 20 MB: {bool(budget['fits_20mb_target'])}, "
        f"engram_tap={budget['engram_tap_bytes']:,} B, kv16={budget['kv_cache_16_streams_bytes']:,} B, "
        f"trainable={budget['trainable_params_base']:,} params) (PASS)"
    )

    # 3. Generate synthetic v3 .ds41trace dataset on disk & verify FastTraceBatchDataset + alignment
    with tempfile.TemporaryDirectory(prefix="ds41_eagle3_smoke_") as tmpdir:
        trace_path = os.path.join(tmpdir, "smoke.ds41trace")
        ckpt_path = os.path.join(tmpdir, "smoke_eagle3.pt")
        export_path = args.export_out or os.path.join(tmpdir, "smoke_eagle3.ds41_eagle3")

        trace_engram_dim = (
            0 if (args.engram_tap and args.allow_synthetic_engram_smoke) else engram_tap_dim
        )
        generate_synthetic_trace_file(
            out_path=trace_path,
            num_anchors=128,
            rollout_steps=trace_k,
            seed=1214,
            active_vocab_pool=128,
            engram_tap_dim=trace_engram_dim,
            version=TRACE_VERSION_V3,
            sampled_fraction=0.35,
            sampled_temperature=1.0,
        )
        ds = Ds41TraceDataset(trace_path)
        sampled_anchors = 0
        diverged_tokens = 0
        for i in range(len(ds)):
            s_i = ds[i]
            if float(s_i["trajectory_temperature"].item()) > 0.0:
                sampled_anchors += 1
                diverged_tokens += int((s_i["trajectory_token_ids"] != s_i["greedy_token_ids"]).sum().item())
        if sampled_anchors == 0 or diverged_tokens == 0:
            raise RuntimeError(
                f"Expected sampled v3 trajectories with trajectory_token_ids != greedy_token_ids, "
                f"got sampled_anchors={sampled_anchors}, diverged_tokens={diverged_tokens}"
            )
        batch_ds = FastTraceBatchDataset(
            [ds],
            include_aux_fields=not smoke_offline,
            include_dspark=args.dspark_cascade,
            include_engram=(trace_engram_dim > 0),
            compact=True,
        )
        loader = DataLoader(batch_ds, batch_size=32, shuffle=True, drop_last=True, collate_fn=passthrough_trace_collate)
        val_loader = DataLoader(batch_ds, batch_size=32, shuffle=False, drop_last=False, collate_fn=passthrough_trace_collate)
        print(
            f"  [3/5] Synthetic .ds41trace v{ds.header.version} generated & fast-batched "
            f"(K={ds.header.rollout_steps}, engram_dim={ds.header.engram_tap_dim}, "
            f"epool=v{ds.header.engram_pool_spec_version}): "
            f"{len(ds)} anchors ({len(ds) * trace_k} tokens, sampled={sampled_anchors}, "
            f"traj!=greedy={diverged_tokens}, {os.path.getsize(trace_path) / 1e6:.2f} MB) (PASS)"
        )

        # 4. Run miniature multi-stage training across EVERY stage of rollout_schedule + QAT
        vocab_lr_mult = args.vocab_lr_mult if args.vocab_lr_mult is not None else (0.5 if args.init_vocab_svd else 1.0)
        optimizer = _build_optimizer(
            model, lr=2e-3, weight_decay=0.05, vocab_lr_mult=vocab_lr_mult, device=device
        )
        total_steps = args.smoke_steps
        phase_anchors = build_smoke_phase_anchors(rollout_schedule, offline_kd_fast=smoke_offline)
        losses: List[float] = []
        data_iter = iter(loader)
        model.train()
        metrics: Dict[str, float] = {}
        for step in range(total_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            phase_idx = min(len(phase_anchors) - 1, (step * len(phase_anchors)) // total_steps)
            phase = get_phase_config(
                phase_anchors[phase_idx], rollout_schedule=rollout_schedule, offline_kd_fast=smoke_offline
            )
            model.set_qat(phase.qat_enabled)

            lr = cosine_lr(step, total_steps, peak_lr=2e-3, warmup_steps=max(2, total_steps // 6))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_multiplier", 1.0)

            optimizer.zero_grad(set_to_none=True)
            with model.cache_qat_step():
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if smoke_offline:
                        loss, metrics = compute_eagle3_offline_kd_loss(
                            model=model,
                            batch=batch,
                            phase=phase,
                            use_dspark_cascade=args.dspark_cascade,
                            device=device,
                            allow_synthetic_engram=args.allow_synthetic_engram_smoke,
                            engram_dropout=args.engram_dropout,
                            align_live_offset=args.align_live_offset,
                        )
                    else:
                        loss, metrics = compute_eagle3_rollout_loss(
                            model=model,
                            batch=batch,
                            phase=phase,
                            winner_temperature=args.winner_temperature,
                            winner_tau=args.winner_tau,
                            gcouple=args.gcouple,
                            gumbel_loss_weight=args.gumbel_loss_weight,
                            use_dspark_cascade=args.dspark_cascade,
                            device=device,
                            allow_synthetic_engram=args.allow_synthetic_engram_smoke,
                            engram_dropout=args.engram_dropout,
                            align_live_offset=args.align_live_offset,
                        )
                loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item()
            )
            _verify_finite_params(model, step)
            optimizer.step()
            losses.append(metrics["loss"])

            if step in (0, total_steps // 4, total_steps // 2, (3 * total_steps) // 4, total_steps - 1):
                print(
                    f"        step {step + 1:02d}/{total_steps} [{phase.name:16s} K={phase.rollout_k:2d} qat={int(phase.qat_enabled)}] "
                    f"loss={metrics['loss']:.4f} (tok={metrics['l_token']:.3f} kd={metrics['l_kd']:.3f} "
                    f"win={metrics['l_winner']:.3f} gumb={metrics['l_gumbel']:.3f} surv={metrics['l_survival']:.3f}) "
                    f"acc_d0={metrics['acc_d0']:.3f} g_acc={metrics['greedy_acc_d0']:.3f} grad={grad_norm:.2f}"
                )

        # Verify loss dropped cleanly from step 0 (accounts for short <10-step K=1->Kmax curriculum jumps)
        init_loss = losses[0]
        final_loss = losses[-1] if total_steps < 10 else float(np.mean(losses[-3:]))
        drop_thresh = 1.0 if total_steps < 10 else 0.85
        if not (final_loss < init_loss * drop_thresh):
            raise RuntimeError(
                f"Expected loss to decrease significantly: init={init_loss:.4f} -> final={final_loss:.4f}"
            )
        print(
            f"  [4/5] Multi-Stage K={max_k} + MXFP4 QAT Training: "
            f"loss {init_loss:.4f} -> {final_loss:.4f} "
            f"({(1.0 - final_loss / init_loss) * 100:.1f}% drop) (PASS)"
        )

        # Run exact acceptance evaluation (greedy_accept@5/6/8 + gumbel_accept@5/6/8 + packed MXFP4)
        eval_k_smoke = min(8, trace_k - (1 if args.align_live_offset else 0))
        vm = evaluate_drafter(
            model,
            val_loader,
            device,
            eval_k=eval_k_smoke,
            max_batches=1,
            use_bf16=use_bf16,
            use_dspark_cascade=args.dspark_cascade,
            align_live_offset=args.align_live_offset,
            eval_gcouple=args.eval_gcouple,
            eval_temperature=args.winner_temperature if args.winner_temperature > 0.0 else 1.0,
            allow_synthetic_engram=args.allow_synthetic_engram_smoke,
            packed_mxfp4=False,
        )
        p_vm = (
            evaluate_drafter(
                model,
                val_loader,
                device,
                eval_k=eval_k_smoke,
                max_batches=1,
                use_bf16=use_bf16,
                use_dspark_cascade=args.dspark_cascade,
                align_live_offset=args.align_live_offset,
                eval_gcouple=args.eval_gcouple,
                eval_temperature=args.winner_temperature if args.winner_temperature > 0.0 else 1.0,
                allow_synthetic_engram=args.allow_synthetic_engram_smoke,
                packed_mxfp4=True,
            )
            if args.eval_packed_mxfp4
            else None
        )
        print(_format_eval_report("smoke", vm, p_vm))

        # 5. Save checkpoint & export to L2-resident MXFP4 .ds41_eagle3 binary + verify
        save_checkpoint(ckpt_path, model, optimizer, total_steps, {**metrics, **vm})
        exp_manifest = export_model_to_l2_binary(
            model, export_path, include_session_lora=args.session_lora, target_embed=target_embed_t
        )
        ver = verify_exported_l2_binary(export_path, ref_model=model)
        if exp_manifest.get("inemb_sidecar") is not None:
            verify_folded_input_embed_sidecar(
                inemb_sidecar_path(export_path),
                expected_vocab_size=cfg.vocab_size,
                expected_vocab_rank=cfg.vocab_rank,
            )
        if not ver["fits_24mb_gb10_l2"]:
            raise RuntimeError(f"Export exceeds 24 MB GB10 L2: {ver['payload_bytes']}")
        if ver["num_passes"] != args.num_passes:
            raise RuntimeError(f"Export num_passes mismatch: {ver['num_passes']} != {args.num_passes}")
        if args.engram_tap:
            if not (ver["has_engram_tap"] and ver["engram_tap_dim"] == 256):
                raise RuntimeError(f"Engram tap export mismatch: {ver}")
            if model.engram_gate is None or not math.isfinite(float(model.engram_gate.item())):
                raise RuntimeError("Invalid engram_gate after smoke training")
        if args.vocab_rank == 96 and tap_bottleneck == 128:
            if not ver["fits_20mb_target"]:
                raise RuntimeError(f"Export exceeds 20 MB target: {ver['payload_bytes']}")
            expected_payload = 19_608_578 if args.engram_tap else 19_434_496
            if ver["payload_bytes"] != expected_payload and not args.session_lora:
                raise RuntimeError(
                    f"Unexpected payload_bytes={ver['payload_bytes']} (expected {expected_payload})"
                )
        elapsed = time.perf_counter() - t_start
        gate_str = (
            f", engram_gate={float(model.engram_gate.item()):+.4e}"
            if model.engram_gate is not None
            else ""
        )
        print(
            f"  [5/5] Packed L2 MXFP4 Export (passes={ver['num_passes']}): {ver['payload_bytes']:,} B "
            f"({ver['payload_bytes'] / 1e6:.6f} MB), file={ver['file_bytes']:,} B, "
            f"SQNR={ver['aggregate_sqnr_db']:.2f} dB, SHA256={ver['payload_sha256'][:16]}...{gate_str} (PASS)"
        )
        print(f"=== SMOKE TEST COMPLETE IN {elapsed:.2f}s — ALL CHECKS PASSED ===")


# ============================================================================
# Full Overnight Multi-Spark Training Loop
# ============================================================================


def run_training(args: argparse.Namespace) -> None:
    if args.allow_synthetic_engram_smoke:
        raise ValueError("--allow-synthetic-engram-smoke is only valid with --smoke-test")
    if args.init_vocab_svd and args.resume_weights:
        raise ValueError("Pass only one of --init-vocab-svd or --resume-weights (not both)")
    if not math.isfinite(args.winner_tau) or args.winner_tau <= 0.0:
        raise ValueError(f"--winner-tau must be finite and > 0, got {args.winner_tau}")
    if not math.isfinite(args.winner_temperature) or args.winner_temperature < 0.0:
        raise ValueError(
            f"--winner-temperature must be finite and >= 0, got {args.winner_temperature}"
        )
    if not math.isfinite(args.gcouple) or not (0.0 <= args.gcouple <= 1.0):
        raise ValueError(f"--gcouple must be finite and in [0, 1], got {args.gcouple}")
    if not math.isfinite(args.eval_gcouple) or not (0.0 <= args.eval_gcouple <= 1.0):
        raise ValueError(f"--eval-gcouple must be finite and in [0, 1], got {args.eval_gcouple}")
    if not math.isfinite(args.gumbel_loss_weight) or args.gumbel_loss_weight < 0.0:
        raise ValueError(
            f"--gumbel-loss-weight must be finite and >= 0, got {args.gumbel_loss_weight}"
        )
    if not math.isfinite(args.engram_dropout) or not (0.0 <= args.engram_dropout < 1.0):
        raise ValueError(f"--engram-dropout must be in [0, 1), got {args.engram_dropout}")
    if args.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")
    if args.micro_batch_size < 1:
        raise ValueError(f"--micro-batch-size must be >= 1, got {args.micro_batch_size}")
    rollout_schedule = parse_rollout_schedule(args.rollout_schedule)

    rank, world_size, local_rank = init_distributed()
    is_main = rank == 0
    if torch.cuda.is_available():
        gpu_idx = local_rank % max(1, torch.cuda.device_count())
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
    use_bf16 = device.type == "cuda"

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    def _resolve_trace_paths(spec: str) -> List[str]:
        paths: List[str] = []
        for part in [p.strip() for p in spec.split(",") if p.strip()]:
            if os.path.isdir(part):
                paths.extend(sorted(glob.glob(os.path.join(part, "*.ds41trace"))))
            elif any(ch in part for ch in ("*", "?", "[")):
                paths.extend(sorted(glob.glob(part)))
            else:
                paths.append(part)
        if not paths:
            raise FileNotFoundError(f"No .ds41trace files matched '{spec}'")
        return paths

    train_paths = _resolve_trace_paths(args.trace_file)
    first_ds = Ds41TraceDataset(train_paths[0])
    engram_tap_dim = 256 if args.engram_tap else 0
    if engram_tap_dim > 0 and first_ds.header.engram_tap_dim != engram_tap_dim:
        raise ValueError(
            f"--engram-tap requires real Engram L15 rows (engram_tap_dim={engram_tap_dim}) in "
            f"{train_paths[0]}, but trace header has engram_tap_dim={first_ds.header.engram_tap_dim} "
            f"(version={first_ds.header.version})"
        )
    if args.align_live_offset and first_ds.header.rollout_steps < 2:
        raise ValueError(
            f"--align-live-offset requires rollout_steps >= 2 in trace header, got {first_ds.header.rollout_steps}"
        )

    if args.val_trace_file:
        val_paths = _resolve_trace_paths(args.val_trace_file)
        train_shards = [Ds41TraceDataset(p) for p in train_paths]
        val_shards = [Ds41TraceDataset(p) for p in val_paths]
    elif len(train_paths) == 1:
        total_anchors = len(first_ds)
        val_anchors_n = max(1, int(total_anchors * args.val_fraction))
        train_anchors_n = total_anchors - val_anchors_n
        train_shards = [Ds41TraceDataset(train_paths[0], start_idx=0, end_idx=train_anchors_n)]
        val_shards = [Ds41TraceDataset(train_paths[0], start_idx=train_anchors_n, end_idx=total_anchors)]
    else:
        all_shards = [Ds41TraceDataset(p) for p in train_paths]
        last_ds = all_shards[-1]
        val_anchors_n = max(1, int(sum(len(s) for s in all_shards) * args.val_fraction))
        val_anchors_n = min(val_anchors_n, max(1, len(last_ds) - 1))
        train_shards = all_shards[:-1] + [
            Ds41TraceDataset(train_paths[-1], start_idx=0, end_idx=len(last_ds) - val_anchors_n)
        ]
        val_shards = [
            Ds41TraceDataset(train_paths[-1], start_idx=len(last_ds) - val_anchors_n, end_idx=len(last_ds))
        ]

    # Auto-enable --offline-kd-fast on offline corpus traces (is_on_policy == 0)!
    total_on_policy = sum(int(s.header.on_policy_records) for s in train_shards)
    if args.offline_kd_fast is None:
        use_offline_kd_fast = (total_on_policy == 0)
    else:
        use_offline_kd_fast = bool(args.offline_kd_fast)

    train_ds = FastTraceBatchDataset(
        train_shards,
        include_aux_fields=not use_offline_kd_fast,
        include_dspark=args.dspark_cascade,
        include_engram=(engram_tap_dim > 0),
        compact=True,
    )
    val_total_avail = sum(len(s) for s in val_shards)
    max_val_anchors = (
        min(val_total_avail, args.max_eval_batches * args.micro_batch_size)
        if args.max_eval_batches > 0
        else val_total_avail
    )
    # Partition fixed validation anchors cleanly across DDP ranks (zero duplicates!)
    val_rank_indices = list(range(rank, max_val_anchors, world_size)) if world_size > 1 else list(range(max_val_anchors))
    val_ds = FastTraceBatchDataset(
        val_shards,
        include_aux_fields=False,
        include_dspark=args.dspark_cascade,
        include_engram=(engram_tap_dim > 0),
        compact=True,
        subset_indices=val_rank_indices,
    )

    train_anchors = len(train_ds)
    val_anchors = max_val_anchors
    full_ds = first_ds
    if train_anchors < world_size * args.micro_batch_size:
        raise ValueError(
            f"Insufficient training anchors ({train_anchors}) for world_size={world_size} "
            f"* micro_batch_size={args.micro_batch_size}"
        )

    if args.dspark_cascade:
        probe_n = min(64, len(train_ds))
        has_nonzero_dspark = False
        for i in range(probe_n):
            ds_arr = train_ds[i]["dspark_topk_logits"]
            if not torch.isfinite(ds_arr).all():
                raise ValueError(f"Non-finite dspark_topk_logits at record {i} in {args.trace_file}")
            if torch.any(ds_arr != 0.0):
                has_nonzero_dspark = True
        if not has_nonzero_dspark:
            raise ValueError(
                f"--dspark-cascade requires actual non-zero DSpark base logits in {args.trace_file}"
            )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader_kw: Dict[str, object] = {}
    if args.num_workers > 0:
        train_loader_kw["persistent_workers"] = True
        train_loader_kw["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=passthrough_trace_collate,
        **train_loader_kw,
    )
    if len(train_loader) == 0:
        raise ValueError(
            f"train_loader has 0 batches (train_anchors={train_anchors}, "
            f"world_size={world_size}, micro_batch_size={args.micro_batch_size})"
        )
    val_workers = max(0, args.num_workers // 2)
    val_loader_kw: Dict[str, object] = {}
    if val_workers > 0:
        val_loader_kw["persistent_workers"] = True
        val_loader_kw["prefetch_factor"] = 2
    val_loader = DataLoader(
        val_ds,
        batch_size=args.micro_batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=passthrough_trace_collate,
        **val_loader_kw,
    )

    tap_bottleneck = int(getattr(args, "tap_bottleneck", 128))
    target_embed_path = str(getattr(args, "target_embed_path", "") or "")
    cfg = Eagle3Config(
        vocab_rank=args.vocab_rank,
        tap_bottleneck=tap_bottleneck,
        dspark_residual_cascade=args.dspark_cascade,
        enable_session_lora=args.session_lora,
        engram_tap_dim=engram_tap_dim,
        num_passes=args.num_passes,
        use_target_embed_adapter=bool(target_embed_path),
    )
    drafter = Ds41Eagle3ResidualDrafter(cfg).to(device)

    target_embed_t: Optional[torch.Tensor] = None
    if target_embed_path:
        target_embed_t = load_target_embed_tensor(
            target_embed_path,
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.target_hidden_size,
            device=device,
        )
        drafter.set_target_embed(target_embed_t)

    svd_info: Optional[Dict[str, object]] = None
    resume_info: Optional[str] = None
    resume_audit: Optional[Dict[str, object]] = None
    if args.init_vocab_svd:
        svd_info = init_vocab_dict_from_svd(drafter, args.init_vocab_svd)
    elif args.resume_weights:
        ckpt = torch.load(args.resume_weights, map_location="cpu", weights_only=False)
        if ckpt.get("config", {}).get("use_target_embed_adapter", False) and not target_embed_path:
            raise ValueError(
                f"Checkpoint {args.resume_weights} was trained with use_target_embed_adapter=True; "
                "pass --target-embed-path to preserve pretrained target embedding adapter!"
            )
        resume_audit = load_state_dict_with_migration(drafter, ckpt["model_state_dict"])
        resume_info = f"{args.resume_weights} (loaded step={ckpt.get('step', '?')})"

    budget = drafter.verify_l2_budget_bytes(include_session_lora=args.session_lora)

    wrapper: nn.Module = Eagle3RolloutTrainWrapper(drafter)
    if world_size > 1:
        ddp_device_ids = [device.index] if device.type == "cuda" else None
        wrapper = DDP(
            wrapper,
            device_ids=ddp_device_ids,
            find_unused_parameters=True,
        )

    vocab_lr_mult = args.vocab_lr_mult if args.vocab_lr_mult is not None else (0.5 if args.init_vocab_svd else 1.0)
    optimizer = _build_optimizer(
        drafter,
        lr=args.lr,
        weight_decay=args.weight_decay,
        vocab_lr_mult=vocab_lr_mult,
        device=device,
    )

    num_batches_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(num_batches_per_epoch / float(args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.03 * total_steps))
    usable_trace_k = full_ds.header.rollout_steps - (1 if args.align_live_offset else 0)
    eval_k = min(args.eval_k if args.eval_k > 0 else max(6, max(rollout_schedule)), usable_trace_k)

    if is_main:
        print("=== DS4.1 EAGLE-3 Overnight Training (Astra #H v0.7) ===")
        print(f"  World size       : {world_size} | device: {device} | triton_philox={_HAS_TRITON and device.type == 'cuda'}")
        print(
            f"  Trace file       : {args.trace_file} (v{full_ds.header.version}, K={full_ds.header.rollout_steps}, "
            f"usable_K={usable_trace_k}, on_policy={total_on_policy}, {train_anchors:,} train / {val_anchors:,} val anchors)"
        )
        print(
            f"  Mode             : align_live_offset={args.align_live_offset} | offline_kd_fast={use_offline_kd_fast} | "
            f"eval_k={eval_k} | eval_gcouple={args.eval_gcouple} | eval_packed_mxfp4={args.eval_packed_mxfp4}"
        )
        print(
            f"  Rollout schedule : {rollout_schedule} | num_passes={cfg.num_passes} | vocab_rank={cfg.vocab_rank} | "
            f"tap_bottleneck={cfg.tap_bottleneck} | vocab_lr_mult={vocab_lr_mult}"
        )
        if target_embed_path:
            print(
                f"  Target Embed Adp : {target_embed_path} ({cfg.vocab_size}x{cfg.target_hidden_size} BF16 local, "
                f"target_input_proj={cfg.target_hidden_size}->{cfg.vocab_rank}, 0 B extra L2 via offline fold)"
            )
        if svd_info is not None:
            print(
                f"  SVD Vocab Init   : {svd_info['svd_path']} (R={svd_info['source_rank']}->{svd_info['target_rank']}, "
                f"rms={svd_info['orig_rms']:.4f}->{svd_info['target_rms']:.5f}, sha={str(svd_info['payload_sha256'])[:16]}...)"
            )
        if resume_info is not None:
            print(f"  Warm-Start Ckpt  : {resume_info} (fresh optimizer & cosine schedule)")
            if resume_audit is not None:
                if resume_audit["migrated"]:
                    for mig in resume_audit["migrated"]:
                        print(
                            f"    [migrate] {mig['key']}: {mig['src_shape']} -> {mig['dst_shape']} ({mig['strategy']})"
                        )
                if resume_audit["newly_initialized"]:
                    print(f"    [new-init] newly initialized keys (zero-init): {resume_audit['newly_initialized']}")
        print(f"  Engram L15 tap   : dim={engram_tap_dim} ({budget['engram_tap_bytes']:,} B, dropout={args.engram_dropout})")
        print(f"  Packed L2 budget : {budget['total_packed_bytes']:,} bytes ({budget['total_packed_bytes'] / 1e6:.4f} MB)")
        print(
            f"  Total opt steps  : {total_steps:,} (micro_bs={args.micro_batch_size}, "
            f"accum={args.grad_accum}, batches/epoch={num_batches_per_epoch}, epochs={args.epochs})"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    global_step = 0
    best_accept_score = -1.0
    best_ckpt_path = os.path.join(args.out_dir, "best.pt")
    epoch = 0
    t_log = time.perf_counter()
    last_metrics: Dict[str, float] = {}
    prev_qat_enabled = False

    while global_step < total_steps:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch += 1

        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        cur_accum_target = min(args.grad_accum, num_batches_per_epoch)
        step_qat_ctx = None
        last_dev_metrics: Optional[Tuple[torch.Tensor, int]] = None

        for batch_idx, batch in enumerate(train_loader):
            if global_step >= total_steps:
                break

            if accum_count == 0:
                cur_accum_target = min(args.grad_accum, num_batches_per_epoch - batch_idx)
                progress = float(global_step) / float(max(1, total_steps))
                phase = get_phase_config(
                    progress,
                    rollout_schedule=rollout_schedule,
                    offline_kd_fast=use_offline_kd_fast,
                    qat_frac=float(getattr(args, "qat_frac", 0.20)),
                )
                drafter.set_qat(phase.qat_enabled)
                if phase.qat_enabled and not prev_qat_enabled:
                    _verify_finite_params(drafter, global_step)
                prev_qat_enabled = phase.qat_enabled
                step_qat_ctx = drafter.cache_qat_step()
                step_qat_ctx.__enter__()

            is_sync_step = (accum_count + 1 == cur_accum_target)
            sync_ctx = (
                wrapper.no_sync()
                if (world_size > 1 and not is_sync_step)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss, dev_metrics = wrapper(
                        batch=batch,
                        phase=phase,
                        winner_temperature=args.winner_temperature,
                        winner_tau=args.winner_tau,
                        gcouple=args.gcouple,
                        gumbel_loss_weight=args.gumbel_loss_weight,
                        use_dspark_cascade=args.dspark_cascade,
                        device=device,
                        allow_synthetic_engram=False,
                        engram_dropout=args.engram_dropout,
                        align_live_offset=args.align_live_offset,
                        offline_kd_fast=use_offline_kd_fast,
                        return_device_metrics=True,
                    )
                    scaled_loss = loss / float(cur_accum_target)

                scaled_loss.backward()
            accum_count += 1
            last_dev_metrics = dev_metrics

            if accum_count == cur_accum_target:
                if step_qat_ctx is not None:
                    step_qat_ctx.__exit__(None, None, None)
                    step_qat_ctx = None

                lr = cosine_lr(global_step, total_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * pg.get("lr_multiplier", 1.0)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    drafter.parameters(), args.grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1

                need_log = (global_step % args.log_every == 0) or (global_step == 1) or (global_step == total_steps)
                need_eval = args.eval_every > 0 and (global_step % args.eval_every == 0 or global_step == total_steps)

                if need_log or need_eval:
                    _verify_finite_params(drafter, global_step)
                    if last_dev_metrics is not None:
                        m_vec = last_dev_metrics[0].cpu().tolist()
                        eg = float(drafter.engram_gate.detach().item()) if drafter.engram_gate is not None else None
                        last_metrics = _metrics_dict_from_tensor(m_vec, last_dev_metrics[1], eg)
                    if is_main and need_log:
                        grad_norm = float(grad_norm_t.item())
                        dt = time.perf_counter() - t_log
                        t_log = time.perf_counter()
                        print(
                            f"[step {global_step:06d}/{total_steps:06d} | {phase.name:16s} K={phase.rollout_k:2d} qat={int(phase.qat_enabled)}] "
                            f"lr={lr:.2e} loss={last_metrics['loss']:.4f} "
                            f"(tok={last_metrics['l_token']:.3f} kd={last_metrics['l_kd']:.3f} "
                            f"win={last_metrics['l_winner']:.3f} gumb={last_metrics['l_gumbel']:.3f} surv={last_metrics['l_survival']:.3f}) "
                            f"acc_d0={last_metrics['acc_d0']:.3f} g_acc={last_metrics['greedy_acc_d0']:.3f} "
                            f"grad={grad_norm:.2f} ({dt:.2f}s)"
                        )

                if need_eval:
                    eval_temp = args.winner_temperature if args.winner_temperature > 0.0 else 1.0
                    vm = evaluate_drafter(
                        drafter,
                        val_loader,
                        device,
                        eval_k=eval_k,
                        max_batches=0,  # val_ds is already capped to fixed validation anchors
                        use_bf16=use_bf16,
                        use_dspark_cascade=args.dspark_cascade,
                        align_live_offset=args.align_live_offset,
                        eval_gcouple=args.eval_gcouple,
                        eval_temperature=eval_temp,
                        allow_synthetic_engram=False,
                        packed_mxfp4=False,
                        world_size=world_size,
                    )
                    packed_vm: Optional[Dict[str, object]] = None
                    if args.eval_packed_mxfp4:
                        packed_vm = evaluate_drafter(
                            drafter,
                            val_loader,
                            device,
                            eval_k=eval_k,
                            max_batches=0,
                            use_bf16=use_bf16,
                            use_dspark_cascade=args.dspark_cascade,
                            align_live_offset=args.align_live_offset,
                            eval_gcouple=args.eval_gcouple,
                            eval_temperature=eval_temp,
                            allow_synthetic_engram=False,
                            packed_mxfp4=True,
                            world_size=world_size,
                        )
                    drafter.train()

                    # Select best.pt by packed greedy_accept@5 or packed gumbel_accept@5
                    best_key = (
                        "val_gumbel_accept_k5"
                        if getattr(args, "best_metric", "greedy") == "gumbel"
                        else "val_greedy_accept_k5"
                    )
                    sel_score = (
                        float(packed_vm[best_key])
                        if packed_vm is not None
                        else float(vm[best_key])
                    )
                    ckpt_metrics: Dict[str, object] = {**last_metrics, **vm}
                    if packed_vm is not None:
                        packed_fields: Dict[str, object] = {
                            "packed_greedy_d0": packed_vm["val_greedy_d0"],
                            "packed_gumbel_d0": packed_vm["val_acc_d0"],
                            "packed_greedy_step_acc": packed_vm["val_greedy_step_acc"],
                            "packed_gumbel_step_acc": packed_vm["val_gumbel_step_acc"],
                            "packed_greedy_expected_accept": packed_vm["val_greedy_expected_accept"],
                            "packed_gumbel_expected_accept": packed_vm["val_gumbel_expected_accept"],
                            "packed_greedy_accept_k8": packed_vm["val_greedy_accept_k8"],
                            "packed_gumbel_accept_k8": packed_vm["val_gumbel_accept_k8"],
                        }
                        for k_i in range(1, 7):
                            packed_fields[f"packed_greedy_accept_k{k_i}"] = packed_vm[
                                f"val_greedy_accept_k{k_i}"
                            ]
                            packed_fields[f"packed_gumbel_accept_k{k_i}"] = packed_vm[
                                f"val_gumbel_accept_k{k_i}"
                            ]
                        ckpt_metrics.update(packed_fields)

                    if is_main:
                        print(_format_eval_report(f"step {global_step:06d}", vm, packed_vm))
                        save_checkpoint(
                            os.path.join(args.out_dir, f"ckpt_step_{global_step:06d}.pt"),
                            drafter,
                            optimizer,
                            global_step,
                            ckpt_metrics,
                        )
                        if sel_score > best_accept_score:
                            best_accept_score = sel_score
                            save_checkpoint(
                                best_ckpt_path,
                                drafter,
                                optimizer,
                                global_step,
                                ckpt_metrics,
                            )
                            print(
                                f"    [best] New best.pt at step {global_step:06d}: "
                                f"{'packed_' if packed_vm is not None else ''}{getattr(args, 'best_metric', 'greedy')}_accept@5={best_accept_score:.4f}"
                            )

        if step_qat_ctx is not None:
            step_qat_ctx.__exit__(None, None, None)
            step_qat_ctx = None

    if is_main:
        final_ckpt = os.path.join(args.out_dir, "final.pt")
        save_checkpoint(final_ckpt, drafter, optimizer, global_step, last_metrics)
        # Export best.pt (selected by greedy_accept@5 / packed_greedy_accept@5) when available!
        export_model = drafter
        export_src = "final.pt"
        if os.path.exists(best_ckpt_path):
            best_blob = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            export_model = Ds41Eagle3ResidualDrafter(Eagle3Config.from_dict(best_blob["config"]))
            export_model.load_state_dict(best_blob["model_state_dict"], strict=True)
            export_src = f"best.pt (step={best_blob.get('step', '?')}, accept@5={best_accept_score:.4f})"
        export_path = args.export_out or os.path.join(args.out_dir, f"eagle3_r{args.vocab_rank}.ds41_eagle3")
        exp_manifest = export_model_to_l2_binary(
            export_model,
            export_path,
            include_session_lora=args.session_lora,
            target_embed=target_embed_t,
        )
        ver = verify_exported_l2_binary(export_path, ref_model=export_model)
        inemb_ver = None
        if exp_manifest.get("inemb_sidecar") is not None:
            inemb_ver = verify_folded_input_embed_sidecar(
                inemb_sidecar_path(export_path),
                expected_vocab_size=export_model.cfg.vocab_size,
                expected_vocab_rank=export_model.cfg.vocab_rank,
            )
        manifest_dump = {k: v for k, v in ver.items() if k != "tensors"}
        if inemb_ver is not None:
            manifest_dump["inemb_sidecar"] = inemb_ver
        with open(os.path.join(args.out_dir, "export_manifest.json"), "w") as f:
            json.dump(manifest_dump, f, indent=2)
        print(
            f"[done] Exported L2 binary from {export_src} -> {export_path} "
            f"({ver['payload_bytes']:,} B = {ver['payload_bytes'] / 1e6:.4f} MB, "
            f"SQNR={ver['aggregate_sqnr_db']:.2f} dB, SHA256={ver['payload_sha256']})"
        )
        if inemb_ver is not None:
            print(
                f"[done] Exported folded FP16 input sidecar -> {inemb_ver['path']} "
                f"({inemb_ver['file_bytes']:,} B = {inemb_ver['file_bytes'] / 1e6:.2f} MB DRAM, "
                f"0 B L2, SHA256={inemb_ver['payload_sha256']})"
            )

    if world_size > 1:
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DS4.1 19.43 MB L2-Resident EAGLE-3 Overnight Trainer")
    ap.add_argument("--smoke-test", action="store_true", help="Run E2E GPU smoke test (extract -> multi-stage+QAT train -> eval -> MXFP4 export)")
    ap.add_argument("--smoke-steps", type=int, default=20, help="Optimizer steps for --smoke-test")
    ap.add_argument("--trace-file", type=str, default="", help="Path, glob, directory, or comma-separated list of .ds41trace dataset shards")
    ap.add_argument("--val-trace-file", type=str, default="", help="Optional separate held-out validation .ds41trace file/glob")
    ap.add_argument("--out-dir", type=str, default="./runs/eagle3_r96", help="Checkpoint & output directory")
    ap.add_argument("--export-out", type=str, default="", help="Optional explicit path for packed .ds41_eagle3 export")
    ap.add_argument("--init-vocab-svd", type=str, default="", help="Path to DS41SVD2 binary (e.g. ds41_dspark_svd256.bin) to initialize vocab_dict")
    ap.add_argument("--resume-weights", type=str, default="", help="Path to .pt checkpoint to warm-start model weights with fresh optimizer/schedule")
    ap.add_argument("--vocab-rank", type=int, default=96, choices=[96, 128], help="Tied vocabulary rank (96=19.43MB exact, 128=21.80MB ablation)")
    ap.add_argument("--tap-bottleneck", type=int, default=128, choices=[128, 192, 224], help="Target 3-tap fusion bottleneck width (128 default; 192 -> 22.943 MB < 24 MB L2 at R=128)")
    ap.add_argument("--target-embed-path", type=str, default="", help="Optional path to frozen target_embed_bf16.pt ([129280, 5120] BF16) for zero-init pretrained input residual adapter (0 B extra L2 via offline .inemb.bin fold)")
    ap.add_argument("--num-passes", type=int, default=1, choices=[1, 2, 3], help="Weight-tied transformer passes per draft step (1=default, 2-3=0B-extra-weight recurrence)")
    ap.add_argument("--rollout-schedule", type=str, default="1,4,8,16", help="Comma-separated rollout depth curriculum (e.g. '1,2,4,6' or '1,4,8,16')")
    ap.add_argument("--align-live-offset", action=argparse.BooleanOptionalAction, default=True, help="Shift trace by +1 position to match live EAGLE-3 & Stock DSpark alignment (default: True)")
    ap.add_argument("--offline-kd-fast", action=argparse.BooleanOptionalAction, default=None, help="Fast offline KD+CE training path with zero online Philox (default: auto True when is_on_policy==0)")
    ap.add_argument("--eval-packed-mxfp4", action=argparse.BooleanOptionalAction, default=True, help="Also evaluate simulated packed MXFP4/INT8/FP16 precision during validation (default: True)")
    ap.add_argument("--eval-gcouple", type=float, default=1.0, help="Shared-Gumbel coupling for validation rollout (default: 1.0 matching eval-dspark)")
    ap.add_argument("--eval-k", type=int, default=6, help="Autoregressive rollout depth K during validation (default: 6; reports @5/@6/@8)")
    ap.add_argument("--best-metric", type=str, default="greedy", choices=["greedy", "gumbel"], help="Validation metric used to select best.pt for export (default: greedy; use gumbel for T=1.0 prose)")
    ap.add_argument("--qat-frac", type=float, default=0.20, help="Fraction of final training steps spent in MXFP4 QAT (default: 0.20; use 0.35 for longer QAT or 1.0 for pure-QAT warm polish)")
    ap.add_argument("--dspark-cascade", action="store_true", help="Enable DSpark Residual Cascade mode (L'_d = L_dspark + g_d * delta_d)")
    ap.add_argument("--session-lora", action="store_true", help="Enable 22 KB per-session Rank-8 LoRA adapter")
    ap.add_argument("--engram-tap", action="store_true", help="Enable Fable #D Engram L15 Tap (engram_tap_dim=256, +174,082 B -> 19.61 MB < 20 MB L2)")
    ap.add_argument("--engram-dropout", type=float, default=0.0, help="Per-sample Engram L15 feature dropout during training (e.g. 0.2 for NVMe cache-miss robustness)")
    ap.add_argument(
        "--allow-synthetic-engram-smoke",
        action="store_true",
        help="Allow synthetic sinusoidal Engram L15 fallback strictly inside --smoke-test",
    )
    ap.add_argument("--epochs", type=int, default=2, help="Training epochs (blueprint default: 2)")
    ap.add_argument("--max-steps", type=int, default=0, help="Override total optimizer steps if > 0")
    ap.add_argument("--micro-batch-size", type=int, default=64, help="Per-GPU anchor batch size (64 anchors = 512 tokens at K=8, 1024 at K=16)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate (blueprint: 3e-4)")
    ap.add_argument("--vocab-lr-mult", type=float, default=None, help="LR multiplier for vocab_dict (default: 0.5 with --init-vocab-svd, else 1.0)")
    ap.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay on 2D+ matrices (norms/biases use 0.0)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip (blueprint: 1.0)")
    ap.add_argument("--winner-temperature", type=float, default=1.0, help="Temperature T for Philox4x32 Gumbel-Max winner & agreement loss")
    ap.add_argument("--winner-tau", type=float, default=0.5, help="Softmax sharpness tau for L_winner")
    ap.add_argument("--gcouple", type=float, default=DEFAULT_GCOUPLE, help="Shared-Gumbel draft coupling coefficient (default 0.8; pass 1.0 for Astra full-strength coupling)")
    ap.add_argument("--gumbel-loss-weight", type=float, default=0.25, help="Weight for analytical Shared-Gumbel conditional agreement loss (0.0 disables for ablation)")
    ap.add_argument("--val-fraction", type=float, default=0.02, help="Held-out validation fraction")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes")
    ap.add_argument("--log-every", type=int, default=25, help="Logging interval in optimizer steps")
    ap.add_argument("--eval-every", type=int, default=250, help="Validation & checkpoint interval")
    ap.add_argument("--max-eval-batches", type=int, default=32, help="Max validation batches per eval")
    ap.add_argument("--seed", type=int, default=1214, help="Base PRNG seed")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
    else:
        if not args.trace_file:
            raise SystemExit("Error: --trace-file is required unless --smoke-test is set.")
        run_training(args)


if __name__ == "__main__":
    main()

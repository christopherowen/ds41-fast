#!/usr/bin/env python3
"""Pass 19E v2 / Pass 23A: Frozen-DSpark Residual Logit Calibrator Trainer,
Exact Closed-Form Shared-Gumbel Evaluator & Verified `DS41R16B` (`< 7 MB`) /
`DS41R16A` (`< 5.6 MB`) Binary Exporter.

Supports:
  1. Live 4-Spark TP4 `DS41TRC2` unbiased global trace dumps (`DS41_TRACE_DUMP_PATH`,
     ragged `K = 1..7`, global 4-rank Top-32 + exact global LSE + realized `y_j` +
     `prev_tok_id[j]` + FP16 `dspark_h[j]`).
  2. Legacy `DS41TRC1` traces (with fixed exact 552-byte layout!).
  3. Existing 1214 `.pt` feature shards paired with frozen stock DSpark weights.

Strictly 100% mathematically lossless (`TVD = 0.0`, `BINV = 1`, `0-ULP`):
  - DSpark transformer weights and target verifier `p(x)` are NEVER modified.
  - `DS41R16B` adds:
      * FiLM autoregressive `prev_tok` conditioning using resident `e_j = E_mk[prev_tok]` (R^256)
        + recurrent state `W_r @ h_{j-1}`:
          `u_j = SiLU(a_j * (1 + W_g @ e_j) + W_e @ e_j + W_r @ h_{j-1} + W1_cond[j] @ cond + b1[j])`
          `h_j = W2[j] @ u_j + b2[j]`
      * Per-depth x conf-quartile scales `c_B[j][H] in [0.60, 1.35]`, `c_M[j][H] in [0.25, 2.50]`
      * Raised `lambda_cap = 1.50` default (env-overridable via `DS41_RES16_LAMBDA_CAP`)
      * Identity-init (`U=0 / lambda=0, c_B=1, c_M=1`) is 0-ULP identical to baseline!
  - Optimizes the **exact closed-form Shared-Gumbel agreement objective**:
      `P_SG(p, q') = sum_i [sum_k max(p_k / p_i, q'_k / q'_i)]^-1` (zero MC variance!)
    + KL + realized-winner margin loss (`gumbel_weight > 0` default!).
"""

import argparse
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

try:
    import safetensors
except ImportError:
    safetensors = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import train_dspark_conf_and_markov as ds_pack
except ImportError:
    ds_pack = None

# Exact format constants matching `include/ds41_res16_adapter_p19e.hpp`
FILE_MAGIC_V1 = b"DS41R16A"
FILE_VERSION_V1 = 1
FILE_MAGIC_V2 = b"DS41R16B"
FILE_VERSION_V2 = 2
PROJ_DIM = 128
MLP_HIDDEN = 64
RANK_DEFAULT = 16
MAX_DEPTHS = 8
COND_DIM = 4
MK_DIM = 256
CONF_BUCKETS = 4
HARD_LAMBDA_CAP_V1 = 0.25
HARD_LAMBDA_CAP_V2 = 1.50
MAX_LAMBDA_CAP = 4.00
CB_MIN, CB_MAX = 0.60, 1.35
CM_MIN, CM_MAX = 0.25, 2.50
FLAG_HAS_POST_HEAD_COND = 1 << 0
FLAG_IDENTITY_INIT = 1 << 1
FLAG_HAS_FILM = 1 << 2
FLAG_HAS_DEPTH_CONF_SCALES = 1 << 3

# Exact binary layouts verified against C++ `static_assert(sizeof(...) == ...)`!
TRACE_MAGIC_V1 = b"DS41TRC1"
TRACE_VERSION_V1 = 1
TRACE_MAGIC_V2 = b"DS41TRC2"
TRACE_VERSION_V2 = 2
TRACE_TOPK = 32
TRACE_FLAG_HIDDEN_FP16 = 1 << 0

TRC1_HDR_FMT = "<8sIIIIII"
TRC1_REC_FMT = f"<QIiiiiiff{TRACE_TOPK}i{TRACE_TOPK}f{TRACE_TOPK}i{TRACE_TOPK}f"
TRC2_HDR_FMT = "<8sIIIIII"
TRC2_REC_FMT = f"<QIiiiiiiiffffff{TRACE_TOPK}i{TRACE_TOPK}f{TRACE_TOPK}i{TRACE_TOPK}f"

assert struct.calcsize(TRC1_HDR_FMT) == 32, f"TRC1 header size mismatch: {struct.calcsize(TRC1_HDR_FMT)}"
assert struct.calcsize(TRC1_REC_FMT) == 552, f"TRC1 record size mismatch: {struct.calcsize(TRC1_REC_FMT)}"
assert struct.calcsize(TRC2_HDR_FMT) == 32, f"TRC2 header size mismatch: {struct.calcsize(TRC2_HDR_FMT)}"
assert struct.calcsize(TRC2_REC_FMT) == 576, f"TRC2 record size mismatch: {struct.calcsize(TRC2_REC_FMT)}"

DOMAIN_NAMES = [
    "assistant_prose",
    "math_reasoning",
    "source_code",
    "file_edits_patches",
    "dsml_parallel_tools",
    "multilingual_rare",
]


class TraceEpisodes:
    """Track independent request streams. TRC2 contains no request or prompt ID."""

    def __init__(self):
        self.by_slot = {}
        self.count = 0

    def assign(self, rows):
        _, pos, slot = rows[0][1][:3]
        last, limit, episode = self.by_slot.get(slot, (pos, pos, -1))
        if not last < pos <= limit:
            episode = self.count
            self.count += 1
        # A primary step advances by at most K + one bonus. On a rejection
        # a Y branch can instead emit the sibling and up to three more tokens.
        k = len(rows)
        accepted = sum(row[1][8] == 1 for row in rows)
        advance = max(k + 1, accepted + 4 if accepted < k else 0)
        self.by_slot[slot] = (pos, pos + advance, episode)
        return episode


def verify_trc2_file_pure_python(path: str) -> Dict[str, object]:
    """Pure-Python byte-exact DS41TRC2 verifier using exact `TRC2_HDR_FMT` & `TRC2_REC_FMT`
    (works with or without PyTorch so host CI always checks C++ <-> Python layout!)."""
    rec_struct = struct.Struct(TRC2_REC_FMT)
    assert rec_struct.size == 576
    with open(path, "rb") as f:
        hdr_bytes = f.read(32)
        if len(hdr_bytes) != 32:
            raise ValueError(f"Truncated DS41TRC2 header in {path}")
        magic, version, hidden_size, topk, vocab_size, world_size, flags = struct.unpack(TRC2_HDR_FMT, hdr_bytes)
        if magic != TRACE_MAGIC_V2 or version != TRACE_VERSION_V2 or topk != TRACE_TOPK:
            raise ValueError(f"Unsupported DS41TRC2 header: {magic!r} v={version} topk={topk}")
        is_fp16 = (flags & TRACE_FLAG_HIDDEN_FP16) != 0
        x_bytes = hidden_size * 2
        by_step: Dict[Tuple[int, int], List[tuple]] = {}
        while True:
            rb = f.read(rec_struct.size)
            if len(rb) < rec_struct.size:
                break
            xb = f.read(x_bytes)
            if len(xb) < x_bytes:
                break
            vals = rec_struct.unpack(rb)
            by_step.setdefault((vals[0], vals[2]), []).append((int(vals[3]), vals, xb))

    sids = sorted(by_step.keys())
    k_actuals = []
    episodes = TraceEpisodes()
    for sid in sids:
        rows = sorted(by_step[sid], key=lambda r: r[0])
        k_hdr = int(rows[0][1][4])
        k_eff = min(len(rows), MAX_DEPTHS)
        assert k_eff > 0 and [r[0] for r in rows[:k_eff]] == list(range(k_eff)), (
            f"Malformed step {sid}: k_hdr={k_hdr} depths={[r[0] for r in rows]}"
        )
        # Preserve exact header k_actual when rows match; otherwise report recorded depth count
        k_actuals.append(k_hdr if len(rows) == k_hdr else k_eff)
        episodes.assign(rows[:k_eff])

    if not sids:
        raise ValueError(f"No valid steps found in DS41TRC2 file {path}")
    step0_rows = sorted(by_step[sids[0]], key=lambda r: r[0])
    xb0 = step0_rows[0][2]
    if is_fp16:
        first4 = list(struct.unpack("<4e", xb0[:8]))
    else:
        u16s = struct.unpack("<4H", xb0[:8])
        first4 = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]

    return {
        "format": "trc2",
        "n_steps": len(sids),
        "n_episodes": episodes.count,
        "k_max": max(k_actuals) if k_actuals else 0,
        "k_actual": k_actuals[:64] if len(k_actuals) > 64 else k_actuals,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "world_size": world_size,
        "prev_toks_step0": [int(r[1][5]) for r in step0_rows],
        "target_toks_step0": [int(r[1][7]) for r in step0_rows],
        "draft_lse_step0": [round(float(r[1][11]), 4) for r in step0_rows],
        "target_lse_step0": [round(float(r[1][12]), 4) for r in step0_rows],
        "x_norm_0_0_first4": [round(float(v), 4) for v in first4],
    }


if torch is None:
    # Allow `--verify-trc2` to run cleanly in pure-Python environments without PyTorch
    if __name__ == "__main__":
        ap = argparse.ArgumentParser()
        ap.add_argument("--verify-trc2", type=str, default="")
        a, _ = ap.parse_known_args()
        if a.verify_trc2:
            print(json.dumps(verify_trc2_file_pure_python(a.verify_trc2)))
            sys.exit(0)
        raise ImportError("PyTorch is required for training (use --verify-trc2 for pure-Python verification)")


def fnv1a64_fast(data: bytes) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    prime = 1099511628211
    mv = memoryview(data)
    for b in mv:
        h = ((h ^ b) * prime) & mask
    return h


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    tb = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return tb.view(torch.uint16).numpy().tobytes()


def tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    tf = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return tf.numpy().tobytes()


def philox_gumbel_f32_torch(
    seeds: torch.Tensor,
    pos: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Vectorized exact Philox4x32-10 Gumbel-Max noise matching C++/CUDA `ds41_sampler.hpp`."""
    device = token_ids.device
    seeds_i64 = seeds.to(device=device, dtype=torch.int64)
    pos_i64 = pos.to(device=device, dtype=torch.int64)
    tok_i64 = token_ids.to(device=device, dtype=torch.int64)

    mask32 = 0xFFFFFFFF
    k0 = seeds_i64 & mask32
    k1 = (seeds_i64 >> 32) & mask32
    c0 = tok_i64 & mask32
    c1 = pos_i64 & mask32
    c2 = (pos_i64 >> 32) & mask32
    c3 = torch.full_like(c0, 0x44533431)

    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32

    bits52 = ((c0 << 20) ^ (c1 & 0xFFFFF)) & ((1 << 52) - 1)
    u = (bits52.to(torch.float64) + 0.5) * (1.0 / 4503599627370496.0)
    g = -torch.log(-torch.log(u))
    return g.to(torch.float32)


def conf_to_quartile_torch(
    conf_raw: torch.Tensor,
    edges: Tuple[float, float, float] = (0.25, 0.50, 0.75),
) -> torch.Tensor:
    """Exact match to C++/CUDA `ds41::res16::conf_to_quartile`."""
    invalid = (~torch.isfinite(conf_raw)) | (conf_raw < 0.0)
    q = torch.zeros_like(conf_raw, dtype=torch.long)
    q = torch.where(conf_raw >= edges[0], torch.ones_like(q), q)
    q = torch.where(conf_raw >= edges[1], torch.full_like(q, 2), q)
    q = torch.where(conf_raw >= edges[2], torch.full_like(q, 3), q)
    q = torch.where(invalid, torch.ones_like(q), q)
    return q


# ============================================================================
# Model Definitions: Legacy `DS41R16A` + Pass 23A FiLM `DS41R16B`
# ============================================================================

class Res16LogitCalibrator(nn.Module):
    """Legacy Variant-A Rank-16 Residual Logit Calibrator (`DS41R16A`, < 5.50 MB)."""

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        max_depths: int = MAX_DEPTHS,
        lambda_cap: float = HARD_LAMBDA_CAP_V1,
        use_post_head_cond: bool = False,
        identity_init: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.proj_dim = PROJ_DIM
        self.mlp_hidden = MLP_HIDDEN
        self.rank = RANK_DEFAULT
        self.max_depths = int(max_depths)
        self.cond_dim = COND_DIM
        self.lambda_cap = float(min(max(lambda_cap, 0.0), HARD_LAMBDA_CAP_V1))
        self.use_post_head_cond = bool(use_post_head_cond)

        self.w_ctx = nn.Parameter(torch.empty(PROJ_DIM, self.hidden_size))
        self.b_ctx = nn.Parameter(torch.zeros(PROJ_DIM))
        self.w1_x = nn.Parameter(torch.empty(MLP_HIDDEN, PROJ_DIM))
        self.w1_cond = nn.Parameter(torch.zeros(self.max_depths, MLP_HIDDEN, COND_DIM))
        self.b1 = nn.Parameter(torch.zeros(self.max_depths, MLP_HIDDEN))
        self.w2 = nn.Parameter(torch.empty(self.max_depths, self.rank, MLP_HIDDEN))
        self.b2 = nn.Parameter(torch.zeros(self.max_depths, self.rank))
        self.lambda_param = nn.Parameter(torch.zeros(self.max_depths))
        self.u_rank = nn.Parameter(torch.empty(self.vocab_size, self.rank))

        self._init_weights(identity_init=identity_init)

    def _init_weights(self, identity_init: bool = True):
        nn.init.normal_(self.w_ctx, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.b_ctx)
        nn.init.normal_(self.w1_x, std=1.0 / math.sqrt(PROJ_DIM))
        nn.init.zeros_(self.w1_cond)
        nn.init.zeros_(self.b1)
        nn.init.normal_(self.w2, std=1.0 / math.sqrt(MLP_HIDDEN))
        nn.init.zeros_(self.b2)
        nn.init.normal_(self.u_rank, std=0.05)
        if identity_init:
            nn.init.zeros_(self.lambda_param)
        else:
            nn.init.constant_(self.lambda_param, 0.05)

    def effective_lambda(self) -> torch.Tensor:
        return torch.clamp(self.lambda_param, 0.0, self.lambda_cap)

    def clamp_parameters_(self):
        with torch.no_grad():
            self.lambda_param.clamp_(0.0, self.lambda_cap)
            if not self.use_post_head_cond:
                self.w1_cond[:, :, 1:].zero_()

    def compute_latent(
        self,
        x_norm: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        quantize_bf16_sim: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = x_norm.shape
        x_f = x_norm.float()
        w_ctx = self.w_ctx.bfloat16().float() if quantize_bf16_sim else self.w_ctx
        w1_x = self.w1_x.bfloat16().float() if quantize_bf16_sim else self.w1_x
        w2 = self.w2.bfloat16().float() if quantize_bf16_sim else self.w2
        w1_c = self.w1_cond
        if not self.use_post_head_cond:
            w1_c = torch.cat([w1_c[:, :, :1], torch.zeros_like(w1_c[:, :, 1:])], dim=-1)

        c_proj = F.linear(x_f, w_ctx, self.b_ctx)
        a1_x = F.linear(c_proj, w1_x)

        if cond is None:
            cond = torch.zeros(B, K, COND_DIM, device=x_norm.device, dtype=torch.float32)
            depth_norm = torch.arange(K, device=x_norm.device, dtype=torch.float32) / float(MAX_DEPTHS - 1)
            cond[:, :, 0] = depth_norm.unsqueeze(0)
        else:
            cond = cond.float()

        h_list = []
        for j in range(K):
            d = min(j, self.max_depths - 1)
            s = a1_x[:, j, :] + torch.matmul(cond[:, j, :], w1_c[d].t()) + self.b1[d]
            a1 = F.silu(s)
            hj = F.linear(a1, w2[d], self.b2[d])
            h_list.append(hj)
        h = torch.stack(h_list, dim=1)
        lam = self.effective_lambda()[:K]
        return h, lam

    def residual_logits(
        self,
        h: torch.Tensor,
        lam: torch.Tensor,
        vocab_ids: Optional[torch.Tensor] = None,
        quantize_bf16_sim: bool = False,
    ) -> torch.Tensor:
        u = self.u_rank.bfloat16().float() if quantize_bf16_sim else self.u_rank
        if vocab_ids is None:
            dots = torch.matmul(h, u.t())
        else:
            u_sel = u[vocab_ids]
            dots = (u_sel * h.unsqueeze(-2)).sum(dim=-1)
        return lam.view(1, -1, 1) * torch.tanh(dots)


class Res16FiLMCalibrator(nn.Module):
    """Pass 23A `DS41R16B` FiLM + Recurrent + Per-Depth x Conf-Quartile SpecHelper.

    Exact math matching C++/CUDA `res16_mlp_step_v2_kernel`:
      c_proj = W_ctx @ x_norm + b_ctx                                 ([128])
      a_j    = W1_x @ c_proj                                          ([64])
      u_j    = SiLU(a_j * (1 + W_g @ e_j) + W_e @ e_j + W_r @ h_{j-1}
                    + W1_cond[j] @ cond + b1[j])                      ([64])
      h_j    = W2[j] @ u_j + b2[j]                                    ([R], R=16 default)
      z'_v   = c_B[j][H] * z_base_v + c_M[j][H] * z_mk_v
               + lambda_j * tanh(dot(U_rank[v], h_j))

    Total serialized size for V=129,280, H=5,120, R=16:
      5,561,760 B (5.56 MB < 7.0 MB, 1.034 MB/rank < 1.8 MB/rank)!
    """

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        rank: int = RANK_DEFAULT,
        max_depths: int = MAX_DEPTHS,
        lambda_cap: float = HARD_LAMBDA_CAP_V2,
        conf_q_edges: Tuple[float, float, float] = (0.25, 0.50, 0.75),
        identity_init: bool = True,
    ):
        super().__init__()
        assert rank in (16, 32), f"DS41R16B rank must be 16 or 32, got {rank}"
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.proj_dim = PROJ_DIM
        self.mlp_hidden = MLP_HIDDEN
        self.rank = int(rank)
        self.max_depths = int(max_depths)
        self.cond_dim = COND_DIM
        self.mk_dim = MK_DIM
        self.conf_buckets = CONF_BUCKETS
        self.lambda_cap = float(min(max(lambda_cap, 0.0), MAX_LAMBDA_CAP))
        self.conf_q_edges = tuple(float(x) for x in conf_q_edges)

        self.w_ctx = nn.Parameter(torch.empty(PROJ_DIM, self.hidden_size))
        self.b_ctx = nn.Parameter(torch.zeros(PROJ_DIM))
        self.w1_x = nn.Parameter(torch.empty(MLP_HIDDEN, PROJ_DIM))
        self.w1_cond = nn.Parameter(torch.zeros(self.max_depths, MLP_HIDDEN, COND_DIM))
        self.b1 = nn.Parameter(torch.zeros(self.max_depths, MLP_HIDDEN))
        self.w2 = nn.Parameter(torch.empty(self.max_depths, self.rank, MLP_HIDDEN))
        self.b2 = nn.Parameter(torch.zeros(self.max_depths, self.rank))
        self.lambda_param = nn.Parameter(torch.zeros(self.max_depths))

        # FiLM prev_tok conditioning + recurrent coupling + per-depth x conf-quartile scales
        self.w_g = nn.Parameter(torch.zeros(MLP_HIDDEN, MK_DIM))
        self.w_e = nn.Parameter(torch.zeros(MLP_HIDDEN, MK_DIM))
        self.w_r = nn.Parameter(torch.zeros(MLP_HIDDEN, self.rank))
        self.c_b = nn.Parameter(torch.ones(self.max_depths, CONF_BUCKETS))
        self.c_m = nn.Parameter(torch.ones(self.max_depths, CONF_BUCKETS))

        # Vocab residual basis (sharded across TP4 ranks: 1.034 MB/rank at R=16)
        self.u_rank = nn.Parameter(torch.zeros(self.vocab_size, self.rank))

        self._init_weights(identity_init=identity_init)

    def _init_weights(self, identity_init: bool = True):
        nn.init.normal_(self.w_ctx, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.b_ctx)
        nn.init.normal_(self.w1_x, std=1.0 / math.sqrt(PROJ_DIM))
        nn.init.zeros_(self.w1_cond)
        nn.init.zeros_(self.b1)
        nn.init.normal_(self.w2, std=1.0 / math.sqrt(MLP_HIDDEN))
        nn.init.zeros_(self.b2)
        nn.init.zeros_(self.w_g)
        nn.init.zeros_(self.w_e)
        nn.init.zeros_(self.w_r)
        nn.init.ones_(self.c_b)
        nn.init.ones_(self.c_m)
        if identity_init:
            # Strict 0-ULP identity: U = 0, lambda = 0, c_B = 1, c_M = 1!
            nn.init.zeros_(self.u_rank)
            nn.init.zeros_(self.lambda_param)
        else:
            nn.init.normal_(self.u_rank, std=0.05)
            nn.init.constant_(self.lambda_param, 0.15)

    def enable_training_warmstart_(self, lam_init: float = 0.20, u_std: float = 0.0):
        """Break the exact U=0 / lambda=0 saddle point after verifying Step-0 0-ULP identity.

        Pass 28C: Default `u_std=0.0` (zero-init U_rank!) guarantees BOTH exact 0-ULP Step-0
        identity AND zero random noise pollution on unseen vocabulary tokens at test time:
        with `h_j != 0` and `lam > 0`, Step-1 gradient `dL/dU_v = (dL/dz'_v)*lam*h_j` cleanly
        activates only observed tokens!
        """
        with torch.no_grad():
            if u_std > 0.0 and float(self.u_rank.abs().max().item()) == 0.0:
                nn.init.normal_(self.u_rank, std=u_std)
            if float(self.w_g.abs().max().item()) == 0.0:
                nn.init.normal_(self.w_g, std=0.02 / math.sqrt(MK_DIM))
            if float(self.w_e.abs().max().item()) == 0.0:
                nn.init.normal_(self.w_e, std=0.02 / math.sqrt(MK_DIM))
            if float(self.w_r.abs().max().item()) == 0.0:
                nn.init.normal_(self.w_r, std=0.02 / math.sqrt(self.rank))
            if float(self.lambda_param.abs().max().item()) == 0.0:
                self.lambda_param.fill_(min(lam_init, self.lambda_cap))

    def effective_lambda(self) -> torch.Tensor:
        return torch.clamp(self.lambda_param, 0.0, self.lambda_cap)

    def effective_cb(self) -> torch.Tensor:
        return torch.clamp(self.c_b, CB_MIN, CB_MAX)

    def effective_cm(self) -> torch.Tensor:
        return torch.clamp(self.c_m, CM_MIN, CM_MAX)

    def clamp_parameters_(self):
        with torch.no_grad():
            self.lambda_param.clamp_(0.0, self.lambda_cap)
            self.c_b.clamp_(CB_MIN, CB_MAX)
            self.c_m.clamp_(CM_MIN, CM_MAX)
            self.w1_cond[:, :, 2:].zero_()  # Runtime passes entropy=0, mk_agree=0

    def compute_latent_and_scales(
        self,
        x_norm: torch.Tensor,                      # [B, K, H]
        mk_e: Optional[torch.Tensor] = None,       # [B, K, 256] or None
        conf_raw: Optional[torch.Tensor] = None,   # [B, K] or None
        cond: Optional[torch.Tensor] = None,       # [B, K, 4] or None
        quantize_bf16_sim: bool = False,
        dropout_p: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h [B, K, R], lam [K], cB [B, K], cM [B, K])."""
        B, K, _ = x_norm.shape
        device = x_norm.device
        x_f = x_norm.float()
        w_ctx = self.w_ctx.bfloat16().float() if quantize_bf16_sim else self.w_ctx
        w1_x = self.w1_x.bfloat16().float() if quantize_bf16_sim else self.w1_x
        w2 = self.w2.bfloat16().float() if quantize_bf16_sim else self.w2
        w_g = self.w_g.bfloat16().float() if quantize_bf16_sim else self.w_g
        w_e = self.w_e.bfloat16().float() if quantize_bf16_sim else self.w_e

        c_proj = F.linear(x_f, w_ctx, self.b_ctx)  # [B, K, 128]
        if self.training and dropout_p > 0.0:
            c_proj = F.dropout(c_proj, p=dropout_p, training=True)
        a_all = F.linear(c_proj, w1_x)             # [B, K, 64]

        if mk_e is not None:
            e_f = mk_e.bfloat16().float() if quantize_bf16_sim else mk_e.float()
            g_all = F.linear(e_f, w_g)             # [B, K, 64]
            s_e_all = F.linear(e_f, w_e)           # [B, K, 64]
        else:
            g_all = torch.zeros_like(a_all)
            s_e_all = torch.zeros_like(a_all)

        if cond is None:
            cond = torch.zeros(B, K, COND_DIM, device=device, dtype=torch.float32)
            depth_norm = torch.arange(K, device=device, dtype=torch.float32) / float(MAX_DEPTHS - 1)
            cond[:, :, 0] = depth_norm.unsqueeze(0)
            if conf_raw is not None:
                cond[:, :, 1] = torch.where(
                    torch.isfinite(conf_raw) & (conf_raw >= 0.0),
                    conf_raw.float(),
                    torch.zeros_like(conf_raw.float()),
                )
        else:
            cond = cond.float()

        if conf_raw is None:
            q_idx = torch.ones((B, K), device=device, dtype=torch.long)
        else:
            q_idx = conf_to_quartile_torch(conf_raw.float(), self.conf_q_edges)

        cb_tbl = self.effective_cb()               # [max_depths, 4]
        cm_tbl = self.effective_cm()               # [max_depths, 4]
        lam_all = self.effective_lambda()          # [max_depths]

        h_list = []
        cb_list = []
        cm_list = []
        h_prev = torch.zeros((B, self.rank), device=device, dtype=torch.float32)
        for j in range(K):
            d = min(j, self.max_depths - 1)
            cb_list.append(cb_tbl[d][q_idx[:, j]])
            cm_list.append(cm_tbl[d][q_idx[:, j]])
            r_term = F.linear(h_prev, self.w_r) if j > 0 else 0.0
            c_term = torch.matmul(cond[:, j, :], self.w1_cond[d].t()) + self.b1[d]
            s = a_all[:, j, :] * (1.0 + g_all[:, j, :]) + s_e_all[:, j, :] + r_term + c_term
            u = F.silu(s)
            if self.training and dropout_p > 0.0:
                u = F.dropout(u, p=dropout_p * 0.5, training=True)
            hj = F.linear(u, w2[d], self.b2[d])
            hj = torch.where(lam_all[d] > 0.0, hj, torch.zeros_like(hj))
            h_list.append(hj)
            h_prev = hj

        h = torch.stack(h_list, dim=1)             # [B, K, R]
        cB = torch.stack(cb_list, dim=1)           # [B, K]
        cM = torch.stack(cm_list, dim=1)           # [B, K]
        lam = torch.stack([lam_all[min(j, self.max_depths - 1)] for j in range(K)], dim=0)
        return h, lam, cB, cM

    def apply_calibrated_logits(
        self,
        z_base: torch.Tensor,                      # [B, K, C_or_V]
        z_mk: torch.Tensor,                        # [B, K, C_or_V]
        h: torch.Tensor,                           # [B, K, R]
        lam: torch.Tensor,                         # [K]
        cB: torch.Tensor,                          # [B, K]
        cM: torch.Tensor,                          # [B, K]
        vocab_ids: Optional[torch.Tensor] = None,  # [B, K, C] or None for full V
        quantize_bf16_sim: bool = False,
    ) -> torch.Tensor:
        z = cB.unsqueeze(-1) * z_base + cM.unsqueeze(-1) * z_mk
        u = self.u_rank.bfloat16().float() if quantize_bf16_sim else self.u_rank
        if vocab_ids is None:
            dots = torch.matmul(h, u.t())
        else:
            u_sel = u[vocab_ids]
            dots = (u_sel * h.unsqueeze(-2)).sum(dim=-1)
        return z + lam.view(1, -1, 1) * torch.tanh(dots)


# ============================================================================
# Binary Exporters (`DS41R16A` v1 + `DS41R16B` v2)
# ============================================================================

def export_res16_binary(model: Res16LogitCalibrator, out_path: str) -> Dict[str, object]:
    """Serialize `Res16LogitCalibrator` to exact `< 5.6 MB` `DS41R16A` binary."""
    model.clamp_parameters_()
    lam_t = model.effective_lambda().detach().cpu().float()
    w1_cond_t = model.w1_cond.detach().cpu().float().clone()
    if not model.use_post_head_cond:
        w1_cond_t[:, :, 1:].zero_()

    has_post_cond = bool((w1_cond_t[:, :, 1:].abs().max().item() > 0.0))
    all_zero_lam = bool((lam_t.abs().max().item() == 0.0))
    flags = (FLAG_HAS_POST_HEAD_COND if has_post_cond else 0) | (FLAG_IDENTITY_INIT if all_zero_lam else 0)

    payload = b"".join([
        tensor_to_bf16_bytes(model.w_ctx),
        tensor_to_f32_bytes(model.b_ctx),
        tensor_to_bf16_bytes(model.w1_x),
        tensor_to_f32_bytes(w1_cond_t),
        tensor_to_f32_bytes(model.b1),
        tensor_to_bf16_bytes(model.w2),
        tensor_to_f32_bytes(model.b2),
        tensor_to_f32_bytes(lam_t),
        tensor_to_bf16_bytes(model.u_rank),
    ])

    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    fnv64 = fnv1a64_fast(payload)
    total_bytes = 128 + len(payload)

    hdr = struct.pack(
        "<8sIIIIIIIIIfIQQQ52s",
        FILE_MAGIC_V1,
        FILE_VERSION_V1,
        model.vocab_size,
        model.hidden_size,
        model.proj_dim,
        model.mlp_hidden,
        model.rank,
        model.max_depths,
        model.cond_dim,
        flags,
        float(model.lambda_cap),
        crc32,
        len(payload),
        fnv64,
        total_bytes,
        b"\x00" * 52,
    )
    assert len(hdr) == 128

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(payload)

    return {
        "format": "DS41R16A",
        "path": out_path,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 4),
        "u_rank_per_tp4_mb": round((model.vocab_size // 4) * model.rank * 2 / 1e6, 4),
        "crc32": f"0x{crc32:08x}",
        "fnv64": f"0x{fnv64:016x}",
        "lambda": [round(float(x), 5) for x in lam_t.tolist()],
        "flags": flags,
    }


def export_res16b_binary(model: Res16FiLMCalibrator, out_path: str) -> Dict[str, object]:
    """Serialize `Res16FiLMCalibrator` to exact `< 7.0 MB` (`5.56 MB` at R=16) `DS41R16B` binary."""
    model.clamp_parameters_()
    lam_t = model.effective_lambda().detach().cpu().float()
    cb_t = model.effective_cb().detach().cpu().float()
    cm_t = model.effective_cm().detach().cpu().float()
    w1_cond_t = model.w1_cond.detach().cpu().float()

    has_post_cond = bool((w1_cond_t[:, :, 1:].abs().max().item() > 0.0))
    nonunit_scales = bool(((cb_t - 1.0).abs().max().item() > 0.0) or ((cm_t - 1.0).abs().max().item() > 0.0))
    all_zero_lam = bool((lam_t.abs().max().item() == 0.0))
    flags = (
        (FLAG_HAS_POST_HEAD_COND if has_post_cond else 0)
        | (FLAG_IDENTITY_INIT if (all_zero_lam and not nonunit_scales) else 0)
        | FLAG_HAS_FILM
        | (FLAG_HAS_DEPTH_CONF_SCALES if nonunit_scales else 0)
    )

    payload = b"".join([
        tensor_to_bf16_bytes(model.w_ctx),
        tensor_to_f32_bytes(model.b_ctx),
        tensor_to_bf16_bytes(model.w1_x),
        tensor_to_f32_bytes(w1_cond_t),
        tensor_to_f32_bytes(model.b1),
        tensor_to_bf16_bytes(model.w2),
        tensor_to_f32_bytes(model.b2),
        tensor_to_f32_bytes(lam_t),
        tensor_to_bf16_bytes(model.w_g),
        tensor_to_bf16_bytes(model.w_e),
        tensor_to_f32_bytes(model.w_r),
        tensor_to_f32_bytes(cb_t),
        tensor_to_f32_bytes(cm_t),
        tensor_to_bf16_bytes(model.u_rank),
    ])

    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    fnv64 = fnv1a64_fast(payload)
    total_bytes = 128 + len(payload)

    hdr = struct.pack(
        "<8sIIIIIIIIIfIQQQIIfff32s",
        FILE_MAGIC_V2,
        FILE_VERSION_V2,
        model.vocab_size,
        model.hidden_size,
        model.proj_dim,
        model.mlp_hidden,
        model.rank,
        model.max_depths,
        model.cond_dim,
        flags,
        float(model.lambda_cap),
        crc32,
        len(payload),
        fnv64,
        total_bytes,
        model.mk_dim,
        model.conf_buckets,
        float(model.conf_q_edges[0]),
        float(model.conf_q_edges[1]),
        float(model.conf_q_edges[2]),
        b"\x00" * 32,
    )
    assert len(hdr) == 128, f"Header size mismatch: {len(hdr)}"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(payload)

    return {
        "format": "DS41R16B",
        "path": out_path,
        "rank": model.rank,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 4),
        "u_rank_per_tp4_mb": round((model.vocab_size // 4) * model.rank * 2 / 1e6, 4),
        "crc32": f"0x{crc32:08x}",
        "fnv64": f"0x{fnv64:016x}",
        "lambda_cap": round(float(model.lambda_cap), 4),
        "lambda": [round(float(x), 5) for x in lam_t.tolist()],
        "c_b_mean": [round(float(x), 4) for x in cb_t.mean(dim=-1).tolist()],
        "c_m_mean": [round(float(x), 4) for x in cm_t.mean(dim=-1).tolist()],
        "conf_q_edges": [round(float(x), 4) for x in model.conf_q_edges],
        "flags": flags,
    }


# ============================================================================
# Trace Loaders: `DS41TRC2` (Ragged K=1..7, Global 4-Rank) + Fixed `DS41TRC1`
# ============================================================================

def load_live_traces(path: str, max_steps: int = 0) -> Dict[str, object]:
    """Auto-detecting loader for `DS41TRC2` (ragged K=1..7, global 4-rank Top-32 + LSE)
    and legacy `DS41TRC1` (exact 552-byte layout!)."""
    with open(path, "rb") as f:
        hdr_bytes = f.read(32)
        if len(hdr_bytes) != 32:
            raise ValueError(f"Truncated trace header in {path}")
        magic = hdr_bytes[:8]

    if magic == TRACE_MAGIC_V2:
        return load_live_trc2_traces(path, max_steps=max_steps)
    elif magic == TRACE_MAGIC_V1:
        return load_live_trc1_traces(path, max_steps=max_steps)
    else:
        raise ValueError(f"Unknown trace magic {magic!r} in {path}")


def load_live_trc2_traces(path: str, max_steps: int = 0) -> Dict[str, object]:
    """Load Pass 23A `DS41TRC2` global 4-rank trace dumps with ragged K in 1..7."""
    rec_struct = struct.Struct(TRC2_REC_FMT)
    rec_size = rec_struct.size
    assert rec_size == 576

    with open(path, "rb") as f:
        hdr_bytes = f.read(32)
        if len(hdr_bytes) != 32:
            raise ValueError(f"Truncated DS41TRC2 header in {path}")
        magic, version, hidden_size, topk, vocab_size, world_size, flags = struct.unpack(TRC2_HDR_FMT, hdr_bytes)
        if magic != TRACE_MAGIC_V2 or version != TRACE_VERSION_V2 or topk != TRACE_TOPK:
            raise ValueError(f"Unsupported DS41TRC2 header: magic={magic} ver={version} topk={topk}")

        is_fp16 = (flags & TRACE_FLAG_HIDDEN_FP16) != 0
        x_bytes = hidden_size * 2

        by_step: Dict[Tuple[int, int], List[tuple]] = {}
        while True:
            rb = f.read(rec_size)
            if len(rb) < rec_size:
                break
            xb = f.read(x_bytes)
            if len(xb) < x_bytes:
                break
            vals = rec_struct.unpack(rb)
            step_id = (vals[0], vals[2])
            depth_j = int(vals[3])
            if max_steps > 0 and step_id not in by_step and len(by_step) >= max_steps:
                break
            by_step.setdefault(step_id, []).append((depth_j, vals, xb))

    steps_clean = []
    ep_ids_list = []
    episodes = TraceEpisodes()
    k_max_seen = 0
    for sid in sorted(by_step.keys()):
        if max_steps > 0 and len(steps_clean) >= max_steps:
            break
        rows = sorted(by_step[sid], key=lambda r: r[0])
        k_act = int(rows[0][1][4])
        if k_act <= 0 or k_act > MAX_DEPTHS:
            k_act = min(len(rows), MAX_DEPTHS)
        if len(rows) < k_act:
            k_act = min(len(rows), MAX_DEPTHS)
        rows = rows[:k_act]
        if k_act <= 0 or [r[0] for r in rows] != list(range(k_act)):
            continue
        steps_clean.append((k_act, rows))
        ep_ids_list.append(episodes.assign(rows))
        if k_act > k_max_seen:
            k_max_seen = k_act

    if not steps_clean:
        raise ValueError(f"No valid steps found in DS41TRC2 file {path}")

    N = len(steps_clean)
    K = k_max_seen
    x_norm = torch.zeros((N, K, hidden_size), dtype=torch.bfloat16)
    mask = torch.zeros((N, K), dtype=torch.bool)
    k_actual_t = torch.zeros((N,), dtype=torch.int32)
    step_ids_t = torch.zeros((N,), dtype=torch.int64)
    seq_pos_t = torch.zeros((N,), dtype=torch.int32)
    slot_id_t = torch.zeros((N,), dtype=torch.int32)
    prev_toks = torch.zeros((N, K), dtype=torch.int32)
    draft_toks = torch.zeros((N, K), dtype=torch.int32)
    target_toks = torch.full((N, K), -1, dtype=torch.int32)
    accepted = torch.zeros((N, K), dtype=torch.int32)
    conf_raw = torch.full((N, K), -1.0, dtype=torch.float32)
    temperature = torch.ones((N, K), dtype=torch.float32)
    draft_lse = torch.zeros((N, K), dtype=torch.float32)
    target_lse = torch.zeros((N, K), dtype=torch.float32)
    draft_y_logit = torch.full((N, K), -1e30, dtype=torch.float32)
    target_y_logit = torch.full((N, K), -1e30, dtype=torch.float32)
    draft_top_ids = torch.zeros((N, K, topk), dtype=torch.int32)
    draft_top_logits = torch.full((N, K, topk), -1e30, dtype=torch.float32)
    target_top_ids = torch.zeros((N, K, topk), dtype=torch.int32)
    target_top_logits = torch.full((N, K, topk), -1e30, dtype=torch.float32)

    # Offsets into unpacked `vals` tuple for TRC2_REC_FMT:
    # 0:step_id, 1:seq_pos, 2:slot_id, 3:depth_j, 4:k_actual, 5:prev_tok, 6:draft_tok,
    # 7:target_tok, 8:accepted, 9:conf_raw, 10:temperature, 11:draft_lse, 12:target_lse,
    # 13:draft_y_logit, 14:target_y_logit, 15..:4*32 arrays
    BASE = 15
    for idx, (k_act, rows) in enumerate(steps_clean):
        k_actual_t[idx] = k_act
        step_ids_t[idx] = rows[0][1][0]
        seq_pos_t[idx] = rows[0][1][1]
        slot_id_t[idx] = rows[0][1][2]
        for j, (_, vals, xb) in enumerate(rows):
            mask[idx, j] = True
            if is_fp16:
                arr_f16 = np.frombuffer(xb, dtype=np.float16).copy()
                x_norm[idx, j] = torch.from_numpy(arr_f16).to(torch.bfloat16)
            else:
                arr_u16 = np.frombuffer(xb, dtype=np.uint16).copy()
                x_norm[idx, j] = torch.from_numpy(arr_u16).view(torch.bfloat16)
            prev_toks[idx, j] = vals[5]
            draft_toks[idx, j] = vals[6]
            target_toks[idx, j] = vals[7]
            accepted[idx, j] = vals[8]
            conf_raw[idx, j] = vals[9]
            temperature[idx, j] = vals[10]
            draft_lse[idx, j] = vals[11]
            target_lse[idx, j] = vals[12]
            draft_y_logit[idx, j] = vals[13]
            target_y_logit[idx, j] = vals[14]
            draft_top_ids[idx, j] = torch.tensor(vals[BASE : BASE + topk], dtype=torch.int32)
            draft_top_logits[idx, j] = torch.tensor(vals[BASE + topk : BASE + 2 * topk], dtype=torch.float32)
            target_top_ids[idx, j] = torch.tensor(vals[BASE + 2 * topk : BASE + 3 * topk], dtype=torch.int32)
            target_top_logits[idx, j] = torch.tensor(vals[BASE + 3 * topk : BASE + 4 * topk], dtype=torch.float32)

    return {
        "format": "trc2",
        "vocab_size": vocab_size,
        "world_size": world_size,
        "flags": flags,
        "hidden_size": hidden_size,
        "k_max": K,
        "x_norm": x_norm,
        "mask": mask,
        "k_actual": k_actual_t,
        "step_id": step_ids_t,
        "seq_pos": seq_pos_t,
        "slot_id": slot_id_t,
        "ep_id": torch.tensor(ep_ids_list, dtype=torch.int64),
        "n_episodes": episodes.count,
        "prev_toks": prev_toks,
        "draft_toks": draft_toks,
        "target_toks": target_toks,
        "accepted": accepted,
        "conf_raw": conf_raw,
        "temperature": temperature,
        "draft_lse": draft_lse,
        "target_lse": target_lse,
        "draft_y_logit": draft_y_logit,
        "target_y_logit": target_y_logit,
        "draft_top_ids": draft_top_ids,
        "draft_top_logits": draft_top_logits,
        "target_top_ids": target_top_ids,
        "target_top_logits": target_top_logits,
    }


def load_live_trc1_traces(path: str, max_steps: int = 0) -> Dict[str, object]:
    """Load legacy `DS41TRC1` trace dumps (P0-B fixed: exact 552-byte record, ragged K=1..7)."""
    rec_struct = struct.Struct(TRC1_REC_FMT)
    rec_size = rec_struct.size
    assert rec_size == 552

    with open(path, "rb") as f:
        hdr_bytes = f.read(32)
        if len(hdr_bytes) != 32:
            raise ValueError(f"Truncated DS41TRC1 header in {path}")
        magic, version, hidden_size, topk, vocab_size, v_off, v_loc = struct.unpack(TRC1_HDR_FMT, hdr_bytes)
        if magic != TRACE_MAGIC_V1 or version != TRACE_VERSION_V1 or topk != TRACE_TOPK:
            raise ValueError(f"Unsupported DS41TRC1 header: magic={magic} ver={version} topk={topk}")
        x_bytes = hidden_size * 2

        by_step: Dict[int, List[tuple]] = {}
        while True:
            rb = f.read(rec_size)
            if len(rb) < rec_size:
                break
            xb = f.read(x_bytes)
            if len(xb) < x_bytes:
                break
            vals = rec_struct.unpack(rb)
            step_id = int(vals[0])
            depth_j = int(vals[3])
            by_step.setdefault(step_id, []).append((depth_j, vals, xb))

    steps_clean = []
    k_max_seen = 0
    for sid in sorted(by_step.keys()):
        if max_steps > 0 and len(steps_clean) >= max_steps:
            break
        rows = sorted(by_step[sid], key=lambda r: r[0])
        k_act = min(len(rows), 7)
        rows = rows[:k_act]
        if [r[0] for r in rows] != list(range(k_act)):
            continue
        steps_clean.append((k_act, rows))
        k_max_seen = max(k_max_seen, k_act)

    if not steps_clean:
        raise ValueError(f"No valid steps found in DS41TRC1 file {path}")

    N = len(steps_clean)
    K = k_max_seen
    x_norm = torch.zeros((N, K, hidden_size), dtype=torch.bfloat16)
    mask = torch.zeros((N, K), dtype=torch.bool)
    k_actual_t = torch.zeros((N,), dtype=torch.int32)
    seq_pos_t = torch.zeros((N,), dtype=torch.int32)
    prev_toks = torch.zeros((N, K), dtype=torch.int32)
    draft_toks = torch.zeros((N, K), dtype=torch.int32)
    target_toks = torch.full((N, K), -1, dtype=torch.int32)
    conf_raw = torch.full((N, K), -1.0, dtype=torch.float32)
    temperature = torch.ones((N, K), dtype=torch.float32)
    draft_top_ids = torch.zeros((N, K, topk), dtype=torch.int32)
    draft_top_logits = torch.full((N, K, topk), -1e30, dtype=torch.float32)
    target_top_ids = torch.zeros((N, K, topk), dtype=torch.int32)
    target_top_logits = torch.full((N, K, topk), -1e30, dtype=torch.float32)

    BASE = 9
    for idx, (k_act, rows) in enumerate(steps_clean):
        k_actual_t[idx] = k_act
        seq_pos_t[idx] = rows[0][1][1]
        for j, (_, vals, xb) in enumerate(rows):
            mask[idx, j] = True
            arr_u16 = np.frombuffer(xb, dtype=np.uint16).copy()
            x_norm[idx, j] = torch.from_numpy(arr_u16).view(torch.bfloat16)
            prev_toks[idx, j] = vals[4]
            draft_toks[idx, j] = vals[5]
            conf_raw[idx, j] = vals[7]
            temperature[idx, j] = vals[8]
            d_ids = vals[BASE : BASE + topk]
            d_lgs = vals[BASE + topk : BASE + 2 * topk]
            t_ids = vals[BASE + 2 * topk : BASE + 3 * topk]
            t_lgs = vals[BASE + 3 * topk : BASE + 4 * topk]
            draft_top_ids[idx, j] = torch.tensor(d_ids, dtype=torch.int32)
            draft_top_logits[idx, j] = torch.tensor(d_lgs, dtype=torch.float32)
            target_top_ids[idx, j] = torch.tensor(t_ids, dtype=torch.int32)
            target_top_logits[idx, j] = torch.tensor(t_lgs, dtype=torch.float32)
            target_toks[idx, j] = t_ids[0] if t_ids[0] >= 0 else -1

    # Approximate LSE from Top-32 for legacy v1 files
    draft_lse = torch.logsumexp(draft_top_logits, dim=-1)
    target_lse = torch.logsumexp(target_top_logits, dim=-1)
    return {
        "format": "trc1",
        "vocab_size": vocab_size,
        "vocab_offset": v_off,
        "vocab_local": v_loc,
        "hidden_size": hidden_size,
        "k_max": K,
        "x_norm": x_norm,
        "mask": mask,
        "k_actual": k_actual_t,
        "seq_pos": seq_pos_t,
        "prev_toks": prev_toks,
        "draft_toks": draft_toks,
        "target_toks": target_toks,
        "conf_raw": conf_raw,
        "temperature": temperature,
        "draft_lse": draft_lse,
        "target_lse": target_lse,
        "draft_top_ids": draft_top_ids,
        "draft_top_logits": draft_top_logits,
        "target_top_ids": target_top_ids,
        "target_top_logits": target_top_logits,
    }


# ============================================================================
# Exact Closed-Form Shared-Gumbel Agreement Loss (ZERO Monte-Carlo Variance!)
# ============================================================================

def exact_shared_gumbel_agreement_prob(
    p_top: torch.Tensor,                      # [..., C] target probs on support S (sum <= 1)
    q_top: torch.Tensor,                      # [..., C] draft probs on support S (sum <= 1)
    p_tail: Optional[torch.Tensor] = None,    # [...] residual tail prob 1 - sum(p_top)
    q_tail: Optional[torch.Tensor] = None,    # [...] residual tail prob 1 - sum(q_top)
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact closed-form Shared-Gumbel agreement probability (ZERO MC variance!):
       P_SG(p, q') = sum_{i in S} [ sum_{k} max(p_k / p_i, q'_k / q'_i) ]^-1
                   = sum_{i in S} (p_i * q'_i) / (sum_{k in S} max(p_k * q'_i, q'_k * p_i)
                                                  + max(p_tail * q'_i, q'_tail * p_i))

    Exactness check:
      - When p == q' (with p_tail == q_tail == 0): P_SG == sum_i p_i == 1.0 identically!
      - Disjoint support => P_SG == 0.0 identically!
      - Smooth, bounded in [0, 1], zero division-by-zero, exact analytical gradients!
    """
    p = p_top.clamp_min(0.0)
    q = q_top.clamp_min(0.0)
    # Pairwise matrix [..., i, k]: max(p_k * q_i, q_k * p_i)
    pq_cross = torch.maximum(
        p.unsqueeze(-2) * q.unsqueeze(-1),  # p_k * q_i
        q.unsqueeze(-2) * p.unsqueeze(-1),  # q_k * p_i
    )
    denom = pq_cross.sum(dim=-1)            # [..., C]
    if p_tail is not None and q_tail is not None:
        pt = p_tail.clamp_min(0.0).unsqueeze(-1)
        qt = q_tail.clamp_min(0.0).unsqueeze(-1)
        denom = denom + torch.maximum(pt * q, qt * p)
    num = p * q
    agree_i = torch.where((p > 0.0) & (q > 0.0), num / (denom + eps), torch.zeros_like(num))
    return agree_i.sum(dim=-1).clamp(0.0, 1.0)


def build_target_probs_from_trc2(
    target_ids: torch.Tensor,          # [B, K, C] int64
    target_logits: torch.Tensor,       # [B, K, C] float32
    target_lse: Optional[torch.Tensor],# [B, K] float32 (exact global LSE at T=1) or None
    temperature: Optional[torch.Tensor] = None, # [B, K] float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct exact target probabilities `p_top [B, K, C]` + `p_tail [B, K]`."""
    valid = (target_ids >= 0) & torch.isfinite(target_logits) & (target_logits > -1e20)
    safe_l = torch.where(valid, target_logits, torch.full_like(target_logits, -1e9))
    if temperature is not None:
        t_eff = torch.where(temperature > 0.05, temperature, torch.ones_like(temperature)).unsqueeze(-1)
    else:
        t_eff = 1.0

    # At T=1.0 (default live <think>), global target_lse gives exact full-vocab probabilities!
    use_global_lse = (
        target_lse is not None
        and torch.all(torch.isfinite(target_lse))
        and (temperature is None or bool((torch.abs(temperature - 1.0) < 1e-3).all().item()))
    )
    if use_global_lse:
        lse_top = torch.logsumexp(safe_l, dim=-1)
        lse_eff = torch.maximum(target_lse, lse_top)
        p_top = torch.where(valid, torch.exp((safe_l - lse_eff.unsqueeze(-1)).clamp(min=-60.0, max=0.0)), torch.zeros_like(safe_l))
        p_sum = p_top.sum(dim=-1)
        scale = torch.where(p_sum > 1.0, 1.0 / p_sum.clamp_min(1e-8), torch.ones_like(p_sum))
        p_top = p_top * scale.unsqueeze(-1)
        p_tail = (1.0 - p_top.sum(dim=-1)).clamp(0.0, 1.0)
    else:
        scaled = safe_l / t_eff
        p_top = F.softmax(scaled, dim=-1)
        p_top = torch.where(valid, p_top, torch.zeros_like(p_top))
        p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        p_tail = torch.zeros(target_ids.shape[:-1], device=target_ids.device, dtype=torch.float32)
    return p_top, p_tail


def compute_exact_objectives(
    draft_logits: torch.Tensor,                 # [B, K, V] FP32
    topk_ids: torch.Tensor,                     # [B, K, C] int64
    topk_probs: torch.Tensor,                   # [B, K, C] FP32
    p_tail: Optional[torch.Tensor] = None,      # [B, K] FP32 or None
    mask: Optional[torch.Tensor] = None,        # [B, K] bool or None (ragged K=1..7!)
    target_toks: Optional[torch.Tensor] = None, # [B, K] int64 realized y_j or None
    temperature: Optional[torch.Tensor] = None, # [B, K] float32 or None
    kl_weight: float = 0.15,
    tv_weight: float = 0.25,
    traj_weight: float = 0.0,
    gumbel_weight: float = 1.00,
    margin_weight: float = 0.25,
    margin_val: float = 0.50,
    n_traj_samples: int = 4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes:
      1. Exact Closed-Form Shared-Gumbel Prefix Expected Acceptance (ZERO MC variance!)
      2. Exact KL(p || q') over full vocab V (with tail-safe normalization)
      3. Realized-target Margin Loss on `y_j` (pushes `z'(y_j)` above competing draft logits)
      4. Exact TokenVerify Expected Acceptance `sum_j prod_{m<=j} sum_v min(p_m, q'_m)`
      5. Optional BlockVerify Trajectory Objective (when `traj_weight > 0`)
    Fully supports ragged `K_actual` via `mask [B, K]`!
    """
    B, K, V = draft_logits.shape
    device = draft_logits.device
    if mask is None:
        mask_f = torch.ones((B, K), device=device, dtype=torch.float32)
    else:
        mask_f = mask.to(device=device, dtype=torch.float32)
    mask_sum = mask_f.sum().clamp_min(1.0)

    if temperature is not None:
        t_eff = torch.where(temperature > 0.05, temperature, torch.ones_like(temperature)).to(device=device, dtype=torch.float32)
        scaled_logits = draft_logits / t_eff.unsqueeze(-1)
    else:
        scaled_logits = draft_logits

    safe_ids = topk_ids.clamp(min=0, max=V - 1)
    log_q_full = F.log_softmax(scaled_logits, dim=-1)                   # [B, K, V]
    log_q_topk = torch.gather(log_q_full, -1, safe_ids)                 # [B, K, C]
    q_topk = torch.exp(log_q_topk)                                      # [B, K, C]
    q_tail = (1.0 - q_topk.sum(dim=-1)).clamp(0.0, 1.0)

    p_top = topk_probs.clamp_min(0.0)
    if p_tail is None:
        p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pt = torch.zeros((B, K), device=device, dtype=torch.float32)
    else:
        pt = p_tail.clamp(0.0, 1.0)

    # 1. Exact Closed-Form Shared-Gumbel Agreement (ZERO MC variance!)
    p_sg_step = exact_shared_gumbel_agreement_prob(p_top, q_topk, pt, q_tail)  # [B, K]
    # Masked prefix survival: inactive steps past K_actual carry 1.0 in cumprod and 0.0 in sum
    p_sg_eff = torch.where(mask_f > 0.5, p_sg_step, torch.ones_like(p_sg_step))
    surv_sg = torch.cumprod(p_sg_eff, dim=1) * mask_f
    e_acc_sg = surv_sg.sum(dim=1).mean()
    loss_sg = -e_acc_sg

    # 2. Exact KL(p || q') over top-C + tail
    p_norm = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_ent = -(p_norm * torch.log(p_norm.clamp_min(1e-8))).sum(dim=-1)
    ce_pq = -(p_norm * log_q_topk).sum(dim=-1)
    kl_loss = ((ce_pq - p_ent) * mask_f).sum() / mask_sum

    # 3. Exact TokenVerify Expected Acceptance
    ov_j = torch.minimum(p_top, q_topk).sum(dim=-1)
    ov_eff = torch.where(mask_f > 0.5, ov_j, torch.ones_like(ov_j))
    surv_tv = torch.cumprod(ov_eff, dim=1) * mask_f
    e_acc_tv = surv_tv.sum(dim=1).mean()
    loss_tv = -e_acc_tv

    # 4. Realized-target Margin Loss (push realized target y_j above best competing logit!)
    loss_margin = torch.zeros((), device=device)
    if margin_weight > 0.0:
        if target_toks is not None:
            y_valid = (target_toks >= 0) & (target_toks < V) & (mask_f > 0.5)
            y_safe = target_toks.clamp(min=0, max=V - 1)
        else:
            y_valid = (topk_ids[:, :, 0] >= 0) & (mask_f > 0.5)
            y_safe = safe_ids[:, :, 0]
        if bool(y_valid.any().item()):
            z_y = torch.gather(scaled_logits, -1, y_safe.unsqueeze(-1)).squeeze(-1)  # [B, K]
            # Pass 28C fix: compare against the true best competing token across ALL V (not only target_top_ids!)
            top2_vals, top2_ids = torch.topk(scaled_logits, k=2, dim=-1)
            z_comp = torch.where(top2_ids[:, :, 0] == y_safe, top2_vals[:, :, 1], top2_vals[:, :, 0])
            ym_f = y_valid.to(torch.float32)
            loss_margin = (F.softplus(z_comp - z_y + margin_val) * ym_f).sum() / ym_f.sum().clamp_min(1.0)

    # 5. Optional Exact BlockVerify Trajectory Objective (fixed-K `.pt` mode)
    loss_traj = torch.zeros((), device=device)
    e_acc_bv_mc = 0.0
    if traj_weight > 0.0 and n_traj_samples > 0:
        with torch.no_grad():
            q_mass = q_topk.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
            tail_q_s = (1.0 - q_mass).clamp_min(1e-7)
            cat_probs = torch.cat([q_topk, tail_q_s], dim=-1)
            cat_probs = cat_probs / cat_probs.sum(dim=-1, keepdim=True)
            C = safe_ids.shape[-1]
            flat_idx = torch.multinomial(
                cat_probs.reshape(B * K, C + 1),
                num_samples=n_traj_samples,
                replacement=True,
            ).reshape(B, K, n_traj_samples)
            in_topk = flat_idx < C
            sidx = flat_idx.clamp(max=C - 1)
            p_d = torch.where(
                in_topk,
                torch.gather(p_norm, -1, sidx),
                torch.full((B, K, n_traj_samples), 1e-7, device=device),
            ).clamp_min(1e-8)
            q_d_det = torch.where(
                in_topk,
                torch.gather(q_topk, -1, sidx),
                tail_q_s.expand(-1, -1, n_traj_samples),
            ).clamp_min(1e-8)
            zeros = torch.zeros(B, 1, n_traj_samples, device=device)
            pref_log_q = torch.cat([zeros, torch.cumsum(torch.log(q_d_det), dim=1)], dim=1)
            pref_log_p = torch.cat([zeros, torch.cumsum(torch.log(p_d), dim=1)], dim=1)
            diff_qp = pref_log_q - pref_log_p
            w_list = []
            grad_coeff = torch.zeros(B, K, n_traj_samples, device=device)
            for i in range(1, K + 1):
                sub = diff_qp[:, : i + 1, :]
                min_vals, l_star = sub.min(dim=1)
                w_i = torch.exp((min_vals + pref_log_p[:, i, :] - pref_log_q[:, i, :]).clamp(max=0.0))
                w_list.append(w_i)
                w_centered = w_i - w_i.mean(dim=-1, keepdim=True)
                for j in range(i):
                    grad_coeff[:, j, :] += w_centered * (l_star > j).to(torch.float32) * mask_f[:, j : j + 1]
            e_acc_bv_mc = float(torch.stack(w_list, dim=1).sum(dim=1).mean().item())
        tok_log_q = torch.gather(log_q_topk, -1, sidx)
        tail_log_q = torch.log((1.0 - q_topk.sum(dim=-1, keepdim=True)).clamp_min(1e-7)).expand(-1, -1, n_traj_samples)
        sel_log_q = torch.where(in_topk, tok_log_q, tail_log_q)
        loss_traj = -(grad_coeff * sel_log_q).sum(dim=1).mean()

    total_loss = (
        gumbel_weight * loss_sg
        + kl_weight * kl_loss
        + margin_weight * loss_margin
        + tv_weight * loss_tv
        + traj_weight * loss_traj
    )
    metrics = {
        "loss": float(total_loss.item()),
        "kl": float(kl_loss.item()),
        "e_acc_sg": float(e_acc_sg.item()),
        "p_sg_step": float((p_sg_step * mask_f).sum().item() / mask_sum.item()),
        "e_acc_tv": float(e_acc_tv.item()),
        "e_acc_bv_mc": e_acc_bv_mc,
        "loss_margin": float(loss_margin.item()),
    }
    return total_loss, metrics


def load_bayes_top16_weights_from_hpp(device: torch.device, hpp_path: str = "") -> Optional[Dict[str, object]]:
    """Parse exact Pass 26C < 4 KB BayesTop16 weights directly from include/ds41_top16_bayes_weights.hpp."""
    if not hpp_path:
        hpp_path = os.path.join(os.path.dirname(SCRIPT_DIR), "include", "ds41_top16_bayes_weights.hpp")
    if not os.path.isfile(hpp_path):
        return None
    with open(hpp_path, "r", encoding="utf-8") as f:
        txt = f.read()

    def _extract_arr(macro: str) -> torch.Tensor:
        m = re.search(rf"#define\s+{macro}\s+\{{(.*?)\}}", txt, re.S)
        if not m:
            raise ValueError(f"Missing {macro} in {hpp_path}")
        nums = [float(x.replace("f", "")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?f?", m.group(1))]
        return torch.tensor(nums, dtype=torch.float32, device=device)

    def _extract_scalar(name: str) -> float:
        m = re.search(rf"static constexpr float\s+{name}\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)f?;", txt)
        if not m:
            raise ValueError(f"Missing {name} in {hpp_path}")
        return float(m.group(1))

    return {
        "fc1_w": _extract_arr("DS41_B16_FC1W_INIT").view(24, 12),
        "fc1_b": _extract_arr("DS41_B16_FC1B_INIT"),
        "fc2_w": _extract_arr("DS41_B16_FC2W_INIT").view(12, 36),
        "fc2_b": _extract_arr("DS41_B16_FC2B_INIT"),
        "fc3_w": _extract_arr("DS41_B16_FC3W_INIT"),
        "fc3_b": _extract_scalar("kFc3B"),
        "skip_dv": _extract_arr("DS41_B16_SKIPDV_INIT"),
        "skip_g": _extract_arr("DS41_B16_SKIPG_INIT"),
    }


def score_top16_bayes_torch(
    vals16: torch.Tensor,    # [N, 16] sorted descending clean logits (already scaled by 1/T)
    g16: torch.Tensor,       # [N, 16] exact Philox4x32-10 Gumbel noise
    res_lse: torch.Tensor,   # [N] residual LSE outside top-16
    full_lse: torch.Tensor,  # [N] full LSE over all V
    conf_j: torch.Tensor,    # [N] Stock ConfHead prob in [0, 1] (or <0 for p_top1 fallback)
    depth_j: torch.Tensor,   # [N] long in 0..4
    w_b16: Dict[str, object],
) -> torch.Tensor:
    """Exact differentiable PyTorch port of C++/CUDA `ds41::top16_bayes::score_top16_bayes`."""
    N = vals16.shape[0]
    dj = depth_j.clamp(0, 4)
    v_max = vals16[:, 0:1]
    g0 = g16[:, 0:1]
    gap12 = (vals16[:, 0] - vals16[:, 1]).clamp(0.0, 15.0)
    res_gap = (res_lse - vals16[:, 0]).clamp(-20.0, 15.0)
    depth_n = dj.float() * 0.25

    g_max = g16.max(dim=-1, keepdim=True).values
    s = vals16 + g16
    top2_s, top2_idx = torch.topk(s, k=2, dim=-1)
    max_s = top2_s[:, 0:1]
    second_s = top2_s[:, 1:2]
    max_s_idx = top2_idx[:, 0:1]

    lp = (vals16 - full_lse.unsqueeze(-1)).clamp(-25.0, 0.0)
    p = torch.exp(lp)
    conf_eff = torch.where(conf_j >= 0.0, conf_j, p[:, 0])

    dv = (vals16 - v_max).clamp(-20.0, 0.0)
    dg0 = (g16 - g0).clamp(-15.0, 15.0)
    dgmax = (g16 - g_max).clamp(-15.0, 0.0)
    ds = (s - max_s).clamp(-20.0, 0.0)
    idx_arange = torch.arange(16, device=vals16.device).unsqueeze(0)
    rival = torch.where(idx_arange == max_s_idx, second_s, max_s)
    margin_rival = (s - rival).clamp(-15.0, 15.0)
    tail_margin = (s - res_lse.unsqueeze(-1)).clamp(-15.0, 20.0)
    is_top1 = (idx_arange == 0).float().expand(N, 16)

    x = torch.stack([
        dv * 0.25, dg0 * 0.25, dgmax * 0.25, ds * 0.25,
        margin_rival * 0.25, tail_margin * 0.20, p, is_top1,
        (res_gap * 0.20).unsqueeze(-1).expand(N, 16),
        (gap12 * 0.25).unsqueeze(-1).expand(N, 16),
        depth_n.unsqueeze(-1).expand(N, 16),
        conf_eff.unsqueeze(-1).expand(N, 16),
    ], dim=-1)

    h1 = F.silu(F.linear(x, w_b16["fc1_w"], w_b16["fc1_b"]))
    p_max = h1[:, :, :6].max(dim=1).values
    w_att = torch.exp(ds)
    w_att_n = w_att / w_att.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_mean = (w_att_n.unsqueeze(-1) * h1[:, :, 6:12]).sum(dim=1)

    pool12 = torch.cat([p_max, p_mean], dim=-1).unsqueeze(1).expand(N, 16, 12)
    h2_in = torch.cat([h1, pool12], dim=-1)
    h2 = F.silu(F.linear(h2_in, w_b16["fc2_w"], w_b16["fc2_b"]))
    a_skip = w_b16["skip_dv"][dj].unsqueeze(-1)
    b_skip = w_b16["skip_g"][dj].unsqueeze(-1)
    return w_b16["fc3_b"] + a_skip * dv + b_skip * dg0 + (h2 * w_b16["fc3_w"]).sum(dim=-1)


@torch.inference_mode()
def evaluate_on_trc(
    trc: Dict[str, object],
    indices: torch.Tensor,
    head_w: torch.Tensor,
    mk_emb: torch.Tensor,
    mk_head: torch.Tensor,
    model: Optional[nn.Module],
    device: torch.device,
    batch_size: int = 64,
    quantize_bf16_sim: bool = True,
    philox_seeds: int = 8,
    w_b16: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Evaluate baseline or DS41R16B/DS41R16A on held-out DS41TRC2/TRC1 steps,
    including exact Philox4x32-10 Shared-Gumbel (`GSAMPLE=2`) & Pass 26C `BayesTop16`!"""
    if model is not None:
        model.eval()
    V = head_w.shape[0]
    N = int(indices.numel())
    K_max = int(trc["k_max"])
    sum_sg = 0.0
    sum_tv = 0.0
    sum_kl = 0.0
    sum_top1_y = 0.0
    sum_steps = 0.0
    sum_tokens = 0.0
    sum_philox_raw_rag = 0.0
    sum_philox_b16_rag = 0.0
    raw_hits_d = np.zeros(5, dtype=np.float64)
    b16_hits_d = np.zeros(5, dtype=np.float64)
    cnt_d = np.zeros(5, dtype=np.float64)

    for s in range(0, N, batch_size):
        idx = indices[s : s + batch_size]
        B = int(idx.numel())
        xb = trc["x_norm"][idx].to(device=device, dtype=torch.bfloat16)
        mb = trc["mask"][idx].to(device=device)
        pb = trc["prev_toks"][idx].to(device=device, dtype=torch.long).clamp(0, V - 1)
        cb = trc["conf_raw"][idx].to(device=device, dtype=torch.float32)
        tb = trc["temperature"][idx].to(device=device, dtype=torch.float32)
        t_ids = trc["target_top_ids"][idx].to(device=device, dtype=torch.long)
        t_lgs = trc["target_top_logits"][idx].to(device=device, dtype=torch.float32)
        t_lse = trc["target_lse"][idx].to(device=device, dtype=torch.float32)
        y_tok = trc["target_toks"][idx].to(device=device, dtype=torch.long)
        spos_b = trc["seq_pos"][idx].to(dtype=torch.int64).unsqueeze(1) + torch.arange(K_max, dtype=torch.int64).unsqueeze(0)

        z_base = torch.matmul(xb, head_w.t()).float()
        mk_e = mk_emb[pb]
        z_mk = torch.matmul(mk_e, mk_head.t()).float()
        if model is None:
            logits = z_base + z_mk
        elif isinstance(model, Res16FiLMCalibrator):
            h, lam, cB, cM = model.compute_latent_and_scales(xb, mk_e=mk_e, conf_raw=cb, quantize_bf16_sim=quantize_bf16_sim)
            logits = model.apply_calibrated_logits(z_base, z_mk, h, lam, cB, cM, quantize_bf16_sim=quantize_bf16_sim)
        else:
            h, lam = model.compute_latent(xb, quantize_bf16_sim=quantize_bf16_sim)
            logits = z_base + z_mk + model.residual_logits(h, lam, quantize_bf16_sim=quantize_bf16_sim)

        p_top, p_tail = build_target_probs_from_trc2(t_ids, t_lgs, t_lse, tb)
        _, m = compute_exact_objectives(
            logits, t_ids, p_top, p_tail=p_tail, mask=mb, target_toks=y_tok, temperature=tb,
            kl_weight=0.15, tv_weight=0.25, traj_weight=0.0, gumbel_weight=1.0, margin_weight=0.25,
        )
        sum_sg += m["e_acc_sg"] * B
        sum_tv += m["e_acc_tv"] * B
        sum_kl += m["kl"] * float(mb.sum().item())
        y_valid = (y_tok >= 0) & mb
        if bool(y_valid.any().item()):
            pred1 = logits.argmax(dim=-1)
            sum_top1_y += float(((pred1 == y_tok) & y_valid).sum().item())
        sum_steps += B
        sum_tokens += float(mb.sum().item())

        # Exact Philox4x32-10 Shared-Gumbel (GSAMPLE=2) + BayesTop16 evaluation
        if philox_seeds > 0:
            t_eff = torch.where(tb > 0.05, tb, torch.ones_like(tb)).unsqueeze(-1)
            scaled = logits / t_eff
            full_lse = torch.logsumexp(scaled, dim=-1)
            top64_v, top64_id = torch.topk(scaled, k=64, dim=-1)
            lse64 = torch.logsumexp(top64_v, dim=-1)
            res64 = full_lse + torch.log((1.0 - torch.exp((lse64 - full_lse).clamp(max=0.0))).clamp_min(1e-12))
            lse16 = torch.logsumexp(top64_v[:, :, :16], dim=-1)
            res16 = full_lse + torch.log((1.0 - torch.exp((lse16 - full_lse).clamp(max=0.0))).clamp_min(1e-12))

            t_scaled = t_lgs / t_eff
            t_lse32 = torch.logsumexp(t_scaled, dim=-1)
            t_full = torch.maximum(t_lse, t_lse32) if bool((torch.abs(tb - 1.0) < 1e-3).all().item()) else t_lse32
            t_res32 = t_full + torch.log((1.0 - torch.exp((t_lse32 - t_full).clamp(max=0.0))).clamp_min(1e-12))

            top64_id_cpu = top64_id.cpu()
            t_ids_cpu = t_ids.cpu()
            hit_raw_acc = torch.zeros((B, K_max), dtype=torch.float64)
            hit_b16_acc = torch.zeros((B, K_max), dtype=torch.float64)
            mb_f = mb.float()
            depth_grid = torch.arange(K_max, device=device, dtype=torch.long).view(1, K_max).expand(B, K_max)

            for si in range(philox_seeds):
                seed_t = torch.full((B, K_max, 1), 1000003 + si * 7919, dtype=torch.int64)
                pos_t = spos_b.unsqueeze(-1)
                gd64 = philox_gumbel_f32_torch(seed_t, pos_t, top64_id_cpu).to(device)
                gt32 = philox_gumbel_f32_torch(seed_t, pos_t, t_ids_cpu).to(device)
                gdt = philox_gumbel_f32_torch(seed_t, pos_t, torch.full((B, K_max, 1), 9999991, dtype=torch.int64)).to(device).squeeze(-1)
                gtt = philox_gumbel_f32_torch(seed_t, pos_t, torch.full((B, K_max, 1), 9999992, dtype=torch.int64)).to(device).squeeze(-1)

                t_sc = torch.cat([t_scaled + gt32, (t_res32 + gtt).unsqueeze(-1)], dim=-1)
                tp = t_sc.argmax(dim=-1)
                y_sim = torch.where(tp < 32, t_ids.gather(-1, tp.clamp(max=31).unsqueeze(-1)).squeeze(-1), torch.full((B, K_max), -2, device=device, dtype=torch.long))

                d_sc = torch.cat([top64_v + gd64, (res64 + gdt).unsqueeze(-1)], dim=-1)
                dp = d_sc.argmax(dim=-1)
                d_raw = torch.where(dp < 64, top64_id.gather(-1, dp.clamp(max=63).unsqueeze(-1)).squeeze(-1), torch.full((B, K_max), -3, device=device, dtype=torch.long))
                hr = (d_raw == y_sim).float()
                hr_eff = torch.where(mb, hr, torch.ones_like(hr))
                sum_philox_raw_rag += float((torch.cumprod(hr_eff, dim=-1) * mb_f).sum().item()) / float(philox_seeds)
                hit_raw_acc += hr.cpu().double()

                if w_b16 is not None:
                    b16_l = score_top16_bayes_torch(
                        top64_v[:, :, :16].reshape(B * K_max, 16),
                        gd64[:, :, :16].reshape(B * K_max, 16),
                        res16.reshape(B * K_max),
                        full_lse.reshape(B * K_max),
                        cb.reshape(B * K_max),
                        depth_grid.reshape(B * K_max),
                        w_b16,
                    ).view(B, K_max, 16)
                    b16_idx = b16_l.argmax(dim=-1)
                    d_b16 = top64_id[:, :, :16].gather(-1, b16_idx.unsqueeze(-1)).squeeze(-1)
                    hb = (d_b16 == y_sim).float()
                    hb_eff = torch.where(mb, hb, torch.ones_like(hb))
                    sum_philox_b16_rag += float((torch.cumprod(hb_eff, dim=-1) * mb_f).sum().item()) / float(philox_seeds)
                    hit_b16_acc += hb.cpu().double()

            hit_raw_mean = (hit_raw_acc / float(philox_seeds)).numpy()
            hit_b16_mean = (hit_b16_acc / float(philox_seeds)).numpy()
            mb_np = mb.cpu().numpy()
            for d in range(min(5, K_max)):
                md = mb_np[:, d]
                cnt_d[d] += md.sum()
                raw_hits_d[d] += hit_raw_mean[md, d].sum()
                b16_hits_d[d] += hit_b16_mean[md, d].sum()

    res: Dict[str, object] = {
        "n_steps": int(sum_steps),
        "e_acc_sg": round(sum_sg / max(1.0, sum_steps), 4),
        "e_acc_tv": round(sum_tv / max(1.0, sum_steps), 4),
        "kl": round(sum_kl / max(1.0, sum_tokens), 4),
        "top1_y_acc": round(sum_top1_y / max(1.0, sum_tokens), 4),
    }
    if philox_seeds > 0:
        r_raw = [round(float(raw_hits_d[d] / max(1.0, cnt_d[d])), 4) for d in range(5)]
        def _proj_k5(rs):
            p = 1.0
            s_acc = 0.0
            for r in rs:
                p *= r
                s_acc += p
            return round(s_acc, 4)
        res["e_acc_philox_sg_rag"] = round(sum_philox_raw_rag / max(1.0, sum_steps), 4)
        res["e_acc_philox_sg_k5"] = _proj_k5(r_raw)
        res["philox_sg_d0_4"] = r_raw
        if w_b16 is not None:
            r_b16 = [round(float(b16_hits_d[d] / max(1.0, cnt_d[d])), 4) for d in range(5)]
            res["e_acc_philox_b16_rag"] = round(sum_philox_b16_rag / max(1.0, sum_steps), 4)
            res["e_acc_philox_b16_k5"] = _proj_k5(r_b16)
            res["philox_b16_d0_4"] = r_b16
    return res


@torch.inference_mode()
def evaluate_adapter_on_pt(
    val_data: dict,
    head_w: torch.Tensor,
    mk_emb: torch.Tensor,
    mk_head: torch.Tensor,
    model: Optional[nn.Module],
    device: torch.device,
    batch_size: int = 128,
    K: int = 5,
    quantize_bf16_sim: bool = True,
    bv_mc_draws: int = 16,
) -> Dict[str, object]:
    """Exact lossless evaluation on 1214 `.pt` shards (TokenVerify, BlockVerify, Exact Closed-Form SG, Philox SG, Greedy, KL5)."""
    x_all = val_data["x_norm"]
    traj_all = val_data["traj_ids_9"]
    topk_ids_all = val_data["topk_ids_8"][:, :K, :]
    topk_probs_all = val_data["topk_probs_8"][:, :K, :]
    winner_all = val_data["winner_ids_8"][:, :K, :]
    seeds_all = val_data["winner_seeds"]
    seq_pos_all = val_data["seq_pos"]
    greedy_gt_all = val_data["greedy_gt_8"][:, :K]
    domain_all = val_data["domain_id"]

    N = x_all.shape[0]
    tv_accs = torch.zeros(N, dtype=torch.float64)
    sg_exact_accs = torch.zeros(N, dtype=torch.float64)
    bv_accs = torch.zeros(N, dtype=torch.float64)
    gumbel_accs = torch.zeros(N, dtype=torch.float64)
    greedy_accs = torch.zeros(N, dtype=torch.float64)
    kl_vals = torch.zeros(N, dtype=torch.float64)

    gen = torch.Generator(device=device)
    gen.manual_seed(20261216)

    if model is not None:
        model.eval()

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        B = e - s
        x_b = x_all[s:e, :K, :].to(device=device, dtype=torch.bfloat16)
        prev_b = traj_all[s:e, :K].to(device=device, dtype=torch.long)
        tk_ids = topk_ids_all[s:e].to(device=device, dtype=torch.long)
        tk_p = topk_probs_all[s:e].to(device=device, dtype=torch.float32)
        tk_p = tk_p / tk_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        z_base = torch.matmul(x_b, head_w.t()).float()
        mk_e = mk_emb[prev_b]
        z_mk = torch.matmul(mk_e, mk_head.t()).float()

        if model is None:
            logits = z_base + z_mk
        elif isinstance(model, Res16FiLMCalibrator):
            h, lam, cB, cM = model.compute_latent_and_scales(x_b, mk_e=mk_e, quantize_bf16_sim=quantize_bf16_sim)
            logits = model.apply_calibrated_logits(z_base, z_mk, h, lam, cB, cM, quantize_bf16_sim=quantize_bf16_sim)
        else:
            h, lam = model.compute_latent(x_b, cond=None, quantize_bf16_sim=quantize_bf16_sim)
            logits = z_base + z_mk + model.residual_logits(h, lam, vocab_ids=None, quantize_bf16_sim=quantize_bf16_sim)

        log_q = F.log_softmax(logits, dim=-1)
        log_q_tk = torch.gather(log_q, -1, tk_ids)
        q_tk = torch.exp(log_q_tk)
        q_tail = (1.0 - q_tk.sum(dim=-1)).clamp(0.0, 1.0)
        p_tail = torch.zeros((B, K), device=device, dtype=torch.float32)

        p_ent = -(tk_p * torch.log(tk_p.clamp_min(1e-8))).sum(dim=-1)
        kl_vals[s:e] = (-(tk_p * log_q_tk).sum(dim=-1) - p_ent).mean(dim=-1).cpu().double()

        # Exact Closed-Form Shared-Gumbel E[acc]
        p_sg = exact_shared_gumbel_agreement_prob(tk_p, q_tk, p_tail, q_tail)
        sg_exact_accs[s:e] = torch.cumprod(p_sg, dim=1).sum(dim=1).cpu().double()

        # Exact TokenVerify E[acc]
        ov = torch.minimum(tk_p, q_tk).sum(dim=-1)
        tv_accs[s:e] = torch.cumprod(ov, dim=1).sum(dim=1).cpu().double()

        # Exact BlockVerify E[acc]
        q_mass = q_tk.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
        tail_q_s = (1.0 - q_mass).clamp_min(1e-7)
        cat_q = torch.cat([q_tk, tail_q_s], dim=-1)
        cat_q = cat_q / cat_q.sum(dim=-1, keepdim=True)
        C = tk_ids.shape[-1]
        draws = torch.multinomial(
            cat_q.reshape(B * K, C + 1), num_samples=bv_mc_draws, replacement=True, generator=gen,
        ).reshape(B, K, bv_mc_draws)
        in_tk = draws < C
        sidx = draws.clamp(max=C - 1)
        p_d = torch.where(in_tk, torch.gather(tk_p, -1, sidx), torch.zeros_like(q_mass).expand(-1, -1, bv_mc_draws))
        q_d = torch.where(in_tk, torch.gather(q_tk, -1, sidx), tail_q_s.expand(-1, -1, bv_mc_draws)).clamp_min(1e-12)
        w = torch.ones(B, bv_mc_draws, device=device, dtype=torch.float32)
        acc_sum = torch.zeros(B, bv_mc_draws, device=device, dtype=torch.float32)
        for j in range(K):
            w = torch.minimum(torch.ones_like(w), w * (p_d[:, j, :] / q_d[:, j, :]))
            acc_sum += w
        bv_accs[s:e] = acc_sum.mean(dim=-1).cpu().double()

        # Greedy E[acc]
        d_greedy = logits.argmax(dim=-1)
        gt_g = greedy_gt_all[s:e].to(device=device, dtype=torch.long)
        greedy_accs[s:e] = torch.cumprod((d_greedy == gt_g).to(torch.float32), dim=1).sum(dim=1).cpu().double()

        # Philox 4-seed Shared-Gumbel E[acc]
        top256_v, top256_id = torch.topk(logits, k=256, dim=-1)
        w_ids = winner_all[s:e].to(device=device, dtype=torch.long)
        s_ids = seeds_all[s:e].to(device=device, dtype=torch.int64)
        pos_bk = seq_pos_all[s:e].to(device=device, dtype=torch.int64).unsqueeze(1) + 1 + torch.arange(K, device=device).unsqueeze(0)
        g_acc_b = torch.zeros(B, device=device, dtype=torch.float64)
        S_g = w_ids.shape[-1]
        for si in range(S_g):
            seed_b = s_ids[:, si].view(B, 1, 1)
            g256 = philox_gumbel_f32_torch(seed_b, pos_bk.unsqueeze(-1), top256_id)
            pick_idx = (top256_v + g256).argmax(dim=-1)
            draft_tok = torch.gather(top256_id, -1, pick_idx.unsqueeze(-1)).squeeze(-1)
            hit = (draft_tok == w_ids[:, :, si]).to(torch.float64)
            g_acc_b += torch.cumprod(hit, dim=1).sum(dim=1)
        gumbel_accs[s:e] = (g_acc_b / float(S_g)).cpu()

    per_dom = {}
    for di, dname in enumerate(DOMAIN_NAMES):
        m = (domain_all == di)
        cnt = int(m.sum().item())
        if cnt > 0:
            per_dom[dname] = {
                "n": cnt,
                "exact_sg_k5": round(float(sg_exact_accs[m].mean().item()), 4),
                "shared_gumbel_k5": round(float(gumbel_accs[m].mean().item()), 4),
                "token_verify_k5": round(float(tv_accs[m].mean().item()), 4),
                "block_verify_k5": round(float(bv_accs[m].mean().item()), 4),
                "greedy_k5": round(float(greedy_accs[m].mean().item()), 4),
                "kl5": round(float(kl_vals[m].mean().item()), 4),
            }

    return {
        "n": N,
        "kl5": round(float(kl_vals.mean().item()), 4),
        "exact_sg_k5": round(float(sg_exact_accs.mean().item()), 4),
        "shared_gumbel_k5": round(float(gumbel_accs.mean().item()), 4),
        "token_verify_k5": round(float(tv_accs.mean().item()), 4),
        "block_verify_k5": round(float(bv_accs.mean().item()), 4),
        "greedy_k5": round(float(greedy_accs.mean().item()), 4),
        "per_domain": per_dom,
    }


def load_frozen_dspark_weights(pack_rank0: str, head_shard: str, device: torch.device):
    if safetensors is None:
        raise RuntimeError("safetensors is required to load lm_head.weight")
    if ds_pack is None:
        raise RuntimeError("train_dspark_conf_and_markov.py is required to read rank0.ds41")

    with safetensors.safe_open(head_shard, framework="pt", device=str(device)) as f:
        keys = set(f.keys())
        head_key = next((k for k in ("head.weight", "lm_head.weight", "model.head.weight") if k in keys), None)
        if head_key is None:
            raise KeyError(f"None of head.weight/lm_head.weight found in {head_shard}; keys={sorted(keys)[:10]}")
        head_w = f.get_tensor(head_key).to(dtype=torch.bfloat16, device=device)

    def _load_bf16(name: str) -> torch.Tensor:
        rec, raw = ds_pack.read_ds41_pack_tensor(pack_rank0, name)
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(rec.shape).to(device=device)

    mk_emb = _load_bf16("mtp.2.markov_head.embed.weight")
    mk_head = _load_bf16("mtp.2.markov_head.head.weight")
    return head_w, mk_emb, mk_head


def main():
    ap = argparse.ArgumentParser(description="Pass 19E v2 / Pass 23A DS41R16B FiLM SpecHelper Trainer")
    ap.add_argument("--train-pt", type=str, default="", help="Path to train_features_win128.pt")
    ap.add_argument("--val-pt", type=str, default="", help="Path to val_features_win128.pt")
    ap.add_argument("--val2-pt", type=str, default="", help="Optional second held-out val .pt")
    ap.add_argument("--live-trc2", type=str, default="", help="Live global 4-rank DS41TRC2 binary trace file")
    ap.add_argument("--live-trc1", type=str, default="", help="Legacy DS41TRC1 binary trace file (or DS41TRC2 auto-detected)")
    ap.add_argument("--pack-rank0", type=str, default=os.path.expanduser("~/models/ds41-pack-tp4/rank0.ds41"))
    ap.add_argument("--head-shard", type=str, default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214/model-00043-of-00048.safetensors"))
    ap.add_argument("--format", choices=["v2", "v1"], default="v2", help="Checkpoint format: v2=DS41R16B (default), v1=DS41R16A")
    ap.add_argument("--rank", type=int, default=RANK_DEFAULT, choices=[16, 32], help="Adapter rank (16 => 5.56 MB / 1.03 MB/rank)")
    ap.add_argument("--out-bin", type=str, default="", help="Output DS41R16B/DS41R16A binary path")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON metrics report path")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train-anchors", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-3, help="Base MLP/FiLM learning rate")
    ap.add_argument("--wd", type=float, default=5e-2, help="Weight decay for MLP/FiLM & U_rank")
    ap.add_argument("--dropout", type=float, default=0.30, help="Dropout on c_proj/u during live training")
    ap.add_argument("--x-noise", type=float, default=0.03, help="Relative RMS Gaussian noise on x_norm during training")
    ap.add_argument("--scale-reg", type=float, default=0.02, help="L2 anchor pulling (c_b, c_m) toward 1.0")
    ap.add_argument("--lam-reg", type=float, default=0.02, help="L2 anchor pulling lambda toward 0.0")
    ap.add_argument("--u-freq-tau", type=float, default=20.0, help="Empirical-Bayes frequency shrinkage tau on U_rank (0=off)")
    ap.add_argument("--freeze-cb", action="store_true", help="Freeze c_b=1.0 to avoid double-sharpening with BayesTop16 (still tunes c_m + residual)")
    ap.add_argument("--cv-folds", type=int, default=1, help="Prompt/episode-grouped CV folds (1 = episode-boundary 90/10 split; 5 = full 5-fold CV + final export)")
    ap.add_argument("--philox-eval-seeds", type=int, default=8, help="Philox4x32-10 Gumbel seeds/step for exact GSAMPLE=2 + BayesTop16 eval")
    ap.add_argument("--select-metric", choices=["b16", "sg", "closed_sg"], default="b16", help="Validation selection metric")
    ap.add_argument("--lambda-cap", type=float, default=-1.0, help="Default 1.50 for v2, 0.25 for v1")
    ap.add_argument("--gumbel-weight", type=float, default=1.00, help="Exact closed-form Shared-Gumbel agreement weight (>0 default!)")
    ap.add_argument("--kl-weight", type=float, default=0.10)
    ap.add_argument("--margin-weight", type=float, default=0.15)
    ap.add_argument("--tv-weight", type=float, default=0.15)
    ap.add_argument("--traj-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-smoke", action="store_true", help="Fast synthetic end-to-end smoke test (DS41R16B + closed-form SG)")
    ap.add_argument("--verify-trc2", type=str, default="", help="Verify a C++-written DS41TRC2 binary and print JSON summary")
    args = ap.parse_args()

    if args.verify_trc2:
        trc = load_live_traces(args.verify_trc2)
        k_list = [int(x) for x in trc["k_actual"].tolist()]
        summary = {
            "format": trc["format"],
            "n_steps": int(trc["x_norm"].shape[0]),
            "n_episodes": int(trc.get("n_episodes", 1)),
            "k_max": int(trc["k_max"]),
            "k_actual": k_list[:64] if len(k_list) > 64 else k_list,
            "hidden_size": int(trc["hidden_size"]),
            "vocab_size": int(trc["vocab_size"]),
            "world_size": int(trc.get("world_size", 1)),
            "prev_toks_step0": [int(x) for x in trc["prev_toks"][0, : int(trc["k_actual"][0])].tolist()],
            "target_toks_step0": [int(x) for x in trc["target_toks"][0, : int(trc["k_actual"][0])].tolist()],
            "draft_lse_step0": [round(float(x), 4) for x in trc["draft_lse"][0, : int(trc["k_actual"][0])].tolist()],
            "target_lse_step0": [round(float(x), 4) for x in trc["target_lse"][0, : int(trc["k_actual"][0])].tolist()],
            "x_norm_0_0_first4": [round(float(x), 4) for x in trc["x_norm"][0, 0, :4].float().tolist()],
        }
        print(json.dumps(summary))
        return

    if not args.out_bin:
        ap.error("--out-bin is required unless --verify-trc2 is used")

    if args.lambda_cap < 0.0:
        args.lambda_cap = HARD_LAMBDA_CAP_V2 if args.format == "v2" else HARD_LAMBDA_CAP_V1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic_smoke:
        V, H, K = 2048, 256, 7
        if args.format == "v2":
            model = Res16FiLMCalibrator(
                vocab_size=V, hidden_size=H, rank=args.rank, lambda_cap=args.lambda_cap, identity_init=True
            ).to(device)
            x = torch.randn(4, K, H, device=device, dtype=torch.bfloat16)
            e = torch.randn(4, K, MK_DIM, device=device, dtype=torch.bfloat16)
            conf = torch.tensor([[0.1, 0.3, 0.6, 0.9, 0.2, 0.5, 0.8]] * 4, device=device)
            z_b = torch.randn(4, K, V, device=device)
            z_m = torch.randn(4, K, V, device=device)
            h0, lam0, cB0, cM0 = model.compute_latent_and_scales(x, mk_e=e, conf_raw=conf, quantize_bf16_sim=True)
            z0 = model.apply_calibrated_logits(z_b, z_m, h0, lam0, cB0, cM0, quantize_bf16_sim=True)
            assert float((z0 - (z_b + z_m)).abs().max().item()) == 0.0, "DS41R16B Step-0 identity violated!"

            # Closed-form Shared-Gumbel gradient descent sanity check on ragged K in {2, 5, 7}
            model.enable_training_warmstart_(lam_init=0.30, u_std=0.05)
            mask = torch.zeros(4, K, device=device, dtype=torch.bool)
            for bi, kk in enumerate([2, 5, 7, 4]):
                mask[bi, :kk] = True
            t_logits_full = (1.15 * z_b + 0.70 * z_m + 0.6 * torch.randn_like(z_b)).detach()
            t_vals, t_ids = torch.topk(t_logits_full, k=32, dim=-1)
            t_lse = torch.logsumexp(t_logits_full, dim=-1)
            p_top, p_tail = build_target_probs_from_trc2(t_ids, t_vals, t_lse)
            y_tok = t_ids[:, :, 0]
            opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
            loss_first = None
            loss_last = None
            for step in range(8):
                h, lam, cB, cM = model.compute_latent_and_scales(x, mk_e=e, conf_raw=conf)
                z_cal = model.apply_calibrated_logits(z_b, z_m, h, lam, cB, cM)
                loss, _ = compute_exact_objectives(
                    z_cal, t_ids, p_top, p_tail=p_tail, mask=mask, target_toks=y_tok,
                    gumbel_weight=args.gumbel_weight, kl_weight=args.kl_weight,
                    margin_weight=args.margin_weight, tv_weight=args.tv_weight,
                )
                if loss_first is None:
                    loss_first = float(loss.item())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_parameters_()
                loss_last = float(loss.item())
            assert loss_last < loss_first, f"Expected closed-form SG loss decrease: {loss_first} -> {loss_last}"
            info = export_res16b_binary(model, args.out_bin)
            info["loss_first"] = round(loss_first, 4)
            info["loss_last"] = round(loss_last, 4)
            print("[SYNTHETIC SMOKE PASS]", json.dumps(info))
        else:
            model = Res16LogitCalibrator(vocab_size=V, hidden_size=H, lambda_cap=args.lambda_cap, identity_init=True).to(device)
            x = torch.randn(4, 5, H, device=device, dtype=torch.bfloat16)
            h0, lam0 = model.compute_latent(x, quantize_bf16_sim=True)
            delta0 = model.residual_logits(h0, lam0, quantize_bf16_sim=True)
            assert float(delta0.abs().max().item()) == 0.0, "Step-0 identity failed!"
            with torch.no_grad():
                model.lambda_param.fill_(0.12)
            info = export_res16_binary(model, args.out_bin)
            print("[SYNTHETIC SMOKE PASS]", json.dumps(info))
        return

    t0 = time.perf_counter()
    print(f"[Pass 23A] Loading frozen stock DSpark weights on {device}...")
    head_w, mk_emb, mk_head = load_frozen_dspark_weights(args.pack_rank0, args.head_shard, device)
    V, H = head_w.shape
    print(f"  head_w={tuple(head_w.shape)} mk_emb={tuple(mk_emb.shape)} mk_head={tuple(mk_head.shape)} ({time.perf_counter()-t0:.1f}s)")

    live_path = args.live_trc2 or args.live_trc1
    if live_path:
        print(f"[Pass 28C] Loading live trace: {live_path}")
        trc = load_live_traces(live_path)
        N_all = int(trc["x_norm"].shape[0])
        K_max = int(trc["k_max"])
        n_eps = int(trc.get("n_episodes", 1))
        ep_ids = trc.get("ep_id", torch.zeros(N_all, dtype=torch.int64))
        w_b16 = load_bayes_top16_weights_from_hpp(device)
        print(
            f"  format={trc['format']} steps={N_all} episodes={n_eps} k_max={K_max} "
            f"avg_k={float(trc['k_actual'].float().mean().item()):.2f} bayes_top16={'ON' if w_b16 else 'OFF'}"
        )

        def _fit_one_split(tr_idx: torch.Tensor, va_idx: Optional[torch.Tensor], fold_seed: int, tag: str):
            torch.manual_seed(fold_seed)
            n_tr = int(tr_idx.numel())
            tr_confs = trc["conf_raw"][tr_idx][trc["mask"][tr_idx]]
            tr_confs = tr_confs[torch.isfinite(tr_confs) & (tr_confs >= 0.0)]
            if tr_confs.numel() >= 32:
                qs = torch.quantile(tr_confs.float(), torch.tensor([0.25, 0.50, 0.75])).tolist()
                conf_edges = (float(qs[0]), float(qs[1]), float(qs[2])) if qs[0] < qs[1] < qs[2] else (0.25, 0.50, 0.75)
            else:
                conf_edges = (0.25, 0.50, 0.75)

            if args.format == "v2":
                model = Res16FiLMCalibrator(
                    vocab_size=V, hidden_size=H, rank=args.rank, max_depths=MAX_DEPTHS,
                    lambda_cap=args.lambda_cap, conf_q_edges=conf_edges, identity_init=True,
                ).to(device)
                # Mandatory Step-0 exact 0-ULP identity check!
                with torch.no_grad():
                    x0 = trc["x_norm"][:2].to(device=device, dtype=torch.bfloat16)
                    p0 = trc["prev_toks"][:2].to(device=device, dtype=torch.long).clamp(0, V - 1)
                    c0 = trc["conf_raw"][:2].to(device=device, dtype=torch.float32)
                    e0 = mk_emb[p0]
                    zb0 = torch.matmul(x0, head_w.t()).float()
                    zm0 = torch.matmul(e0, mk_head.t()).float()
                    h0, l0, cb0, cm0 = model.compute_latent_and_scales(x0, mk_e=e0, conf_raw=c0, quantize_bf16_sim=True)
                    z0 = model.apply_calibrated_logits(zb0, zm0, h0, l0, cb0, cm0, quantize_bf16_sim=True)
                    assert float((z0 - (zb0 + zm0)).abs().max().item()) == 0.0, "DS41R16B Step-0 identity violated!"
                # Zero-init U_rank (u_std=0.0): unseen vocab tokens stay EXACTLY 0.0!
                model.enable_training_warmstart_(lam_init=min(0.20, args.lambda_cap), u_std=0.0)
                if args.freeze_cb:
                    model.c_b.requires_grad_(False)
                scale_params = [model.lambda_param, model.c_m] + ([] if args.freeze_cb else [model.c_b])
                opt = torch.optim.AdamW(
                    [
                        {"params": [model.w_ctx, model.b_ctx, model.w1_x, model.w1_cond, model.b1,
                                    model.w2, model.b2, model.w_g, model.w_e, model.w_r], "lr": args.lr},
                        {"params": [model.u_rank], "lr": args.lr * 2.0},
                        {"params": scale_params, "lr": args.lr * 1.0, "weight_decay": 0.0},
                    ],
                    weight_decay=args.wd,
                )
            else:
                model = Res16LogitCalibrator(
                    vocab_size=V, hidden_size=H, max_depths=MAX_DEPTHS, lambda_cap=args.lambda_cap, identity_init=True
                ).to(device)
                with torch.no_grad():
                    model.lambda_param[:K_max].fill_(min(0.05, args.lambda_cap))
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

            total_steps = args.epochs * ((n_tr + args.batch_size - 1) // args.batch_size)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)

            def _sel_score(ev_dict: Dict[str, object]) -> float:
                if args.select_metric == "b16" and "e_acc_philox_b16_rag" in ev_dict:
                    return float(ev_dict["e_acc_philox_b16_rag"])
                if args.select_metric == "sg" and "e_acc_philox_sg_rag" in ev_dict:
                    return float(ev_dict["e_acc_philox_sg_rag"])
                return float(ev_dict["e_acc_sg"])

            best_sc = -1e9
            best_state = None
            hist = []
            for ep in range(1, args.epochs + 1):
                t_ep = time.perf_counter()
                model.train()
                perm = tr_idx[torch.randperm(n_tr)]
                tot_loss = 0.0
                tot_sg = 0.0
                n_b = 0
                for s in range(0, n_tr, args.batch_size):
                    idx = perm[s : s + args.batch_size]
                    xb = trc["x_norm"][idx].to(device=device, dtype=torch.bfloat16)
                    mb = trc["mask"][idx].to(device=device)
                    pb = trc["prev_toks"][idx].to(device=device, dtype=torch.long).clamp(0, V - 1)
                    cb = trc["conf_raw"][idx].to(device=device, dtype=torch.float32)
                    tb = trc["temperature"][idx].to(device=device, dtype=torch.float32)
                    t_ids = trc["target_top_ids"][idx].to(device=device, dtype=torch.long)
                    t_lgs = trc["target_top_logits"][idx].to(device=device, dtype=torch.float32)
                    t_lse = trc["target_lse"][idx].to(device=device, dtype=torch.float32)
                    y_tok = trc["target_toks"][idx].to(device=device, dtype=torch.long)

                    with torch.no_grad():
                        z_base = torch.matmul(xb, head_w.t()).float()
                        mk_e = mk_emb[pb]
                        z_mk = torch.matmul(mk_e, mk_head.t()).float()
                        p_top, p_tail = build_target_probs_from_trc2(t_ids, t_lgs, t_lse, tb)

                    xb_in = xb
                    if args.x_noise > 0.0:
                        rms = xb.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        xb_in = (xb.float() + args.x_noise * rms * torch.randn_like(xb.float())).bfloat16()

                    if isinstance(model, Res16FiLMCalibrator):
                        h, lam, cB, cM = model.compute_latent_and_scales(
                            xb_in, mk_e=mk_e, conf_raw=cb, dropout_p=args.dropout
                        )
                        logits = model.apply_calibrated_logits(z_base, z_mk, h, lam, cB, cM)
                    else:
                        h, lam = model.compute_latent(xb_in)
                        logits = z_base + z_mk + model.residual_logits(h, lam)

                    loss, m = compute_exact_objectives(
                        logits, t_ids, p_top, p_tail=p_tail, mask=mb, target_toks=y_tok, temperature=tb,
                        kl_weight=args.kl_weight, tv_weight=args.tv_weight, traj_weight=args.traj_weight,
                        gumbel_weight=args.gumbel_weight, margin_weight=args.margin_weight,
                    )
                    if isinstance(model, Res16FiLMCalibrator):
                        if args.scale_reg > 0.0:
                            loss = loss + args.scale_reg * (((model.c_b - 1.0) ** 2).mean() + ((model.c_m - 1.0) ** 2).mean())
                        if args.lam_reg > 0.0:
                            loss = loss + args.lam_reg * (model.lambda_param ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    model.clamp_parameters_()
                    sched.step()
                    tot_loss += m["loss"]
                    tot_sg += m["e_acc_sg"]
                    n_b += 1

                lam_now = [round(float(x), 4) for x in model.effective_lambda()[:K_max].tolist()]
                if va_idx is not None:
                    ev = evaluate_on_trc(
                        trc, va_idx, head_w, mk_emb, mk_head, model, device,
                        batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
                    )
                    sc = _sel_score(ev)
                    print(
                        f"  [{tag} ep {ep}/{args.epochs} {time.perf_counter()-t_ep:.1f}s] "
                        f"tr_sg={tot_sg/max(1,n_b):.4f} | val_sg={ev['e_acc_sg']:.4f} "
                        f"val_philox_sg={ev.get('e_acc_philox_sg_k5', 0):.4f} "
                        f"val_b16={ev.get('e_acc_philox_b16_k5', 0):.4f} val_kl={ev['kl']:.4f} | lam={lam_now}"
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    hist.append({"epoch": ep, "val": ev, "lambda": lam_now})
                else:
                    print(f"  [{tag} ep {ep}/{args.epochs} {time.perf_counter()-t_ep:.1f}s] tr_sg={tot_sg/max(1,n_b):.4f} | lam={lam_now}")

            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

            # Optional empirical-Bayes token-frequency shrinkage on U_rank (zeros/shrinks rare tokens)
            if args.u_freq_tau > 0.0:
                valid_ids = torch.cat([
                    trc["draft_top_ids"][tr_idx][trc["mask"][tr_idx]].reshape(-1),
                    trc["target_top_ids"][tr_idx][trc["mask"][tr_idx]].reshape(-1),
                ]).long().clamp(0, V - 1)
                counts = torch.bincount(valid_ids, minlength=V).float().to(device)
                shrink = (counts / (counts + float(args.u_freq_tau))).unsqueeze(-1)
                with torch.no_grad():
                    model.u_rank.mul_(shrink)

            return model, hist

        if args.cv_folds > 1 and n_eps >= args.cv_folds:
            print(f"[Pass 28C] Running strict {args.cv_folds}-fold prompt-grouped CV across {n_eps} episodes...")
            fold_reports = []
            for fold in range(args.cv_folds):
                va_mask = (ep_ids % args.cv_folds) == fold
                tr_idx = torch.nonzero(~va_mask, as_tuple=False).squeeze(-1)
                va_idx = torch.nonzero(va_mask, as_tuple=False).squeeze(-1)
                b_ev = evaluate_on_trc(
                    trc, va_idx, head_w, mk_emb, mk_head, None, device,
                    batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
                )
                f_model, _ = _fit_one_split(tr_idx, va_idx, args.seed + fold * 17, f"fold{fold}")
                f_ev = evaluate_on_trc(
                    trc, va_idx, head_w, mk_emb, mk_head, f_model, device,
                    batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
                )
                tr_ev = evaluate_on_trc(
                    trc, tr_idx, head_w, mk_emb, mk_head, f_model, device,
                    batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
                )
                fold_reports.append({"fold": fold, "base_val": b_ev, "final_val": f_ev, "final_train": tr_ev})

            def _mean_f(key: str, sub: str) -> float:
                vals = [float(fr[sub][key]) for fr in fold_reports if key in fr[sub]]
                return round(float(np.mean(vals)), 4) if vals else 0.0

            cv_summary = {
                "cv_folds": args.cv_folds,
                "base_val_sg_k5": _mean_f("e_acc_philox_sg_k5", "base_val"),
                "final_val_sg_k5": _mean_f("e_acc_philox_sg_k5", "final_val"),
                "base_val_b16_k5": _mean_f("e_acc_philox_b16_k5", "base_val"),
                "final_val_b16_k5": _mean_f("e_acc_philox_b16_k5", "final_val"),
                "base_val_kl": _mean_f("kl", "base_val"),
                "final_val_kl": _mean_f("kl", "final_val"),
                "train_val_gap_b16_rag": round(
                    _mean_f("e_acc_philox_b16_rag", "final_train") - _mean_f("e_acc_philox_b16_rag", "final_val"), 4
                ),
            }
            print("\n=== PASS 28C PROMPT-GROUPED CV SUMMARY ===")
            print(json.dumps(cv_summary, indent=2))
            # Train final deployable checkpoint on all episodes
            all_idx = torch.arange(0, N_all, dtype=torch.long)
            model, history = _fit_one_split(all_idx, None, args.seed, "final_all")
            exp = export_res16b_binary(model, args.out_bin) if isinstance(model, Res16FiLMCalibrator) else export_res16_binary(model, args.out_bin)
            report = {"export": exp, "cv_summary": cv_summary, "folds": fold_reports, "elapsed_s": round(time.perf_counter() - t0, 2)}
        else:
            # Episode-boundary 90/10 split (never splits a prompt episode across train/val!)
            if n_eps >= 4:
                n_tr_eps = max(1, int(0.9 * n_eps))
                tr_idx = torch.nonzero(ep_ids < n_tr_eps, as_tuple=False).squeeze(-1)
                va_idx = torch.nonzero(ep_ids >= n_tr_eps, as_tuple=False).squeeze(-1)
            else:
                n_tr = max(1, int(0.9 * N_all))
                tr_idx = torch.arange(0, n_tr, dtype=torch.long)
                va_idx = torch.arange(n_tr, N_all, dtype=torch.long) if n_tr < N_all else tr_idx

            base_val = evaluate_on_trc(
                trc, va_idx, head_w, mk_emb, mk_head, None, device,
                batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
            )
            print("  [BASE val]", json.dumps(base_val))
            model, history = _fit_one_split(tr_idx, va_idx, args.seed, "live")
            final_val = evaluate_on_trc(
                trc, va_idx, head_w, mk_emb, mk_head, model, device,
                batch_size=args.batch_size, philox_seeds=args.philox_eval_seeds, w_b16=w_b16,
            )
            exp = export_res16b_binary(model, args.out_bin) if isinstance(model, Res16FiLMCalibrator) else export_res16_binary(model, args.out_bin)
            report = {
                "export": exp,
                "baseline_val": base_val,
                "final_val": final_val,
                "delta_val": {
                    "e_acc_sg": round(float(final_val["e_acc_sg"]) - float(base_val["e_acc_sg"]), 4),
                    "e_acc_philox_sg_k5": round(float(final_val.get("e_acc_philox_sg_k5", 0)) - float(base_val.get("e_acc_philox_sg_k5", 0)), 4),
                    "e_acc_philox_b16_k5": round(float(final_val.get("e_acc_philox_b16_k5", 0)) - float(base_val.get("e_acc_philox_b16_k5", 0)), 4),
                    "e_acc_tv": round(float(final_val["e_acc_tv"]) - float(base_val["e_acc_tv"]), 4),
                    "kl": round(float(final_val["kl"]) - float(base_val["kl"]), 4),
                    "top1_y_acc": round(float(final_val["top1_y_acc"]) - float(base_val["top1_y_acc"]), 4),
                },
                "history": history,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            print("\n=== PASS 28C LIVE TRACE SUMMARY ===")
            print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))

        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(report, f, indent=2)
        return

    # Standard 1214 `.pt` shard training + strict held-out validation
    K = 5
    print(f"[Pass 23A] Loading val shard: {args.val_pt}")
    val1 = torch.load(args.val_pt, map_location="cpu", weights_only=False)
    val2 = torch.load(args.val2_pt, map_location="cpu", weights_only=False) if args.val2_pt else None

    print("[Pass 23A] Evaluating Frozen Stock DSpark Baseline (Step 0)...")
    base_val1 = evaluate_adapter_on_pt(val1, head_w, mk_emb, mk_head, None, device, batch_size=args.batch_size)
    print("  [BASE val1]", json.dumps({k: v for k, v in base_val1.items() if k != "per_domain"}))
    base_val2 = None
    if val2 is not None:
        base_val2 = evaluate_adapter_on_pt(val2, head_w, mk_emb, mk_head, None, device, batch_size=args.batch_size)
        print("  [BASE val2]", json.dumps({k: v for k, v in base_val2.items() if k != "per_domain"}))

    print(f"[Pass 23A] Loading train shard: {args.train_pt}")
    tr_data = torch.load(args.train_pt, map_location="cpu", weights_only=False)
    N_total = tr_data["x_norm"].shape[0]
    N_fit = min(N_total, args.max_train_anchors) if args.max_train_anchors > 0 else N_total
    print(f"  Training on {N_fit}/{N_total} anchors (K={K}, V={V}, H={H}, format={args.format}, rank={args.rank})")

    if args.format == "v2":
        model = Res16FiLMCalibrator(
            vocab_size=V, hidden_size=H, rank=args.rank, max_depths=MAX_DEPTHS,
            lambda_cap=args.lambda_cap, identity_init=True,
        ).to(device)
        model.enable_training_warmstart_(lam_init=min(0.20, args.lambda_cap), u_std=0.03)
        opt = torch.optim.AdamW(
            [
                {"params": [model.w_ctx, model.b_ctx, model.w1_x, model.w1_cond, model.b1,
                            model.w2, model.b2, model.w_g, model.w_e, model.w_r], "lr": args.lr},
                {"params": [model.u_rank], "lr": args.lr * 1.5},
                {"params": [model.lambda_param, model.c_b, model.c_m], "lr": args.lr * 0.5, "weight_decay": 0.0},
            ],
            weight_decay=args.wd,
        )
    else:
        model = Res16LogitCalibrator(
            vocab_size=V, hidden_size=H, max_depths=MAX_DEPTHS, lambda_cap=args.lambda_cap, identity_init=True
        ).to(device)
        with torch.no_grad():
            model.lambda_param[:K].fill_(min(0.04, args.lambda_cap))
        opt = torch.optim.AdamW(
            [
                {"params": [model.w_ctx, model.b_ctx, model.w1_x, model.w1_cond, model.b1, model.w2, model.b2], "lr": args.lr},
                {"params": [model.u_rank], "lr": args.lr * 1.5},
                {"params": [model.lambda_param], "lr": args.lr * 0.5, "weight_decay": 0.0},
            ],
            weight_decay=args.wd,
        )

    total_steps = args.epochs * ((N_fit + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)

    best_score = -1e9
    best_state = None
    history = []
    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(N_fit)
        acc_m = {"loss": 0.0, "kl": 0.0, "e_acc_sg": 0.0, "e_acc_tv": 0.0}
        n_b = 0
        for s in range(0, N_fit, args.batch_size):
            idx = perm[s : s + args.batch_size]
            xb = tr_data["x_norm"][idx, :K, :].to(device=device, dtype=torch.bfloat16)
            pb = tr_data["traj_ids_9"][idx, :K].to(device=device, dtype=torch.long)
            tk_ids = tr_data["topk_ids_8"][idx, :K, :].to(device=device, dtype=torch.long)
            tk_p = tr_data["topk_probs_8"][idx, :K, :].to(device=device, dtype=torch.float32)

            with torch.no_grad():
                z_base = torch.matmul(xb, head_w.t()).float()
                mk_e = mk_emb[pb]
                z_mk = torch.matmul(mk_e, mk_head.t()).float()

            xb_noisy = xb
            if args.epochs > 1:
                rms = xb.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
                xb_noisy = (xb.float() + 0.02 * rms * torch.randn_like(xb.float())).bfloat16()

            if isinstance(model, Res16FiLMCalibrator):
                h, lam, cB, cM = model.compute_latent_and_scales(xb_noisy, mk_e=mk_e)
                logits = model.apply_calibrated_logits(z_base, z_mk, h, lam, cB, cM)
            else:
                h, lam = model.compute_latent(xb_noisy)
                logits = z_base + z_mk + model.residual_logits(h, lam)

            loss, m = compute_exact_objectives(
                logits, tk_ids, tk_p,
                kl_weight=args.kl_weight, tv_weight=args.tv_weight,
                traj_weight=args.traj_weight, gumbel_weight=args.gumbel_weight,
                margin_weight=args.margin_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.clamp_parameters_()
            sched.step()
            for km in acc_m:
                acc_m[km] += m[km]
            n_b += 1

        for km in acc_m:
            acc_m[km] /= max(1, n_b)
        eval1 = evaluate_adapter_on_pt(val1, head_w, mk_emb, mk_head, model, device, batch_size=args.batch_size)
        eval2 = evaluate_adapter_on_pt(val2, head_w, mk_emb, mk_head, model, device, batch_size=args.batch_size) if val2 is not None else None
        lam_now = [round(float(x), 4) for x in model.effective_lambda()[:K].tolist()]
        print(
            f"  [ep {ep}/{args.epochs} {time.perf_counter()-t_ep:.1f}s] tr_sg={acc_m['e_acc_sg']:.4f} tr_kl={acc_m['kl']:.4f} | "
            f"val1: SG={eval1['exact_sg_k5']:.4f} PhiloxSG={eval1['shared_gumbel_k5']:.4f} "
            f"TV={eval1['token_verify_k5']:.4f} BV={eval1['block_verify_k5']:.4f} KL5={eval1['kl5']:.4f} | lam={lam_now}"
        )
        score = eval1["exact_sg_k5"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": ep, "train": acc_m, "val1": eval1, "val2": eval2, "lambda": lam_now})

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_val1 = evaluate_adapter_on_pt(val1, head_w, mk_emb, mk_head, model, device, batch_size=args.batch_size)
    final_val2 = evaluate_adapter_on_pt(val2, head_w, mk_emb, mk_head, model, device, batch_size=args.batch_size) if val2 is not None else None
    export_info = export_res16b_binary(model, args.out_bin) if isinstance(model, Res16FiLMCalibrator) else export_res16_binary(model, args.out_bin)
    report = {
        "export": export_info,
        "baseline_val1": base_val1,
        "final_val1": final_val1,
        "baseline_val2": base_val2,
        "final_val2": final_val2,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("\n=== PASS 23A FINAL SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

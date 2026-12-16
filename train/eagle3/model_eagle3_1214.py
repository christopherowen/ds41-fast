"""L2-Resident Causal Residual EAGLE-3 Drafter for DeepSeek-V4.1-Flash-1214.

Implements the exact 19.43 MB (19,434,496 bytes packed) recurrent causal
residual drafter designed to reside inside NVIDIA GB10's 24 MB L2 cache:

  * Target 3-tap fusion: mean over 4 mHC streams before layers {37, 38, 39}
    -> concat 15,360 -> 128 (INT8 row-wise + FP16 scales) -> 1,280 (FP16)
  * 1 Transformer block: H = 1280, GQA 20 Q / 4 KV heads (head_dim = 64),
    RoPE, SwiGLU intermediate 3328, RMSNorm (eps = 1e-6), attention window 76
  * Recurrent residual projection: 1280 -> 1280 (MXFP4 block-32 UE8M0)
  * Tied low-rank factorized vocabulary: 129,280 x vocab_rank (96 default,
    128 ablation) in MXFP4 + FP16 input/output projections + FP16 vocab bias
  * 16-feature FP16 auxiliary head (confidence, continuation survival,
    DSpark residual cascade gate, coarse MoE routing overlap & expert count)
  * Optional DSpark Residual Cascade: L'_d = L_dspark + g_d * delta_d
  * Optional Fable #D Engram L15 Tap: engram_proj (256 -> 1280 MXFP4, 174,080 B)
    + learned scalar gate engram_gate (FP16, 2 B, init 0.0 -> identical start to
    baseline), fusing the frozen deterministic layers.14 24x256 -> 256-D pooled
    Engram L15 feature (token-ID-only) directly into the EAGLE-3 drafter residual
    stream (~19.61 MB < 20 MB L2)
  * Optional Weight-Tied 2nd L2 Pass (Astra #H): num_passes=2 applies the same
    Transformer block twice with two independent sliding-window KV caches (0 B
    extra packed L2 weights)
  * Optional 22 KB per-session Rank-8 LoRA adapter (A_s: [8, 1280],
    B_s: [vocab_rank, 8])
  * Built-in QAT Straight-Through Estimator for OCP MXFP4 (E2M1 + block-32
    UE8M0) and row-wise INT8 target fusion, with per-rollout weight caching.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import math
import struct
from dataclasses import dataclass, asdict
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.empty((1, 2, 1, 4))
        k = torch.empty((1, 1, 1, 4))
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _probe_sdpa_gqa()
_E2M1_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_e2m1_lut(device: torch.device) -> torch.Tensor:
    t = _E2M1_LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(E2M1_POS_VALUES, device=device, dtype=torch.float32)
        _E2M1_LUT_CACHE[device] = t
    return t


# ============================================================================
# OCP MXFP4 (E2M1 + block-32 UE8M0) & INT8 Row-Wise Quantization Primitives
# ============================================================================

# Positive E2M1 magnitudes in ascending order (3-bit magnitude index 0..7):
#   000 -> 0.0, 001 -> 0.5, 010 -> 1.0, 011 -> 1.5,
#   100 -> 2.0, 101 -> 3.0, 110 -> 4.0, 111 -> 6.0
E2M1_POS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
UE8M0_BIAS = 127
UE8M0_MAX_EXP = 254  # 255 is NaN in OCP MX UE8M0


def quantize_mxfp4_block32(
    w: torch.Tensor, block_size: int = 32, *, check_finite: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize tensor along last dimension into OCP MXFP4 (E2M1 + UE8M0).

    Returns:
      dequant: FP32 dequantized tensor matching w.shape
      codes:   uint8 tensor of shape (*w.shape[:-1], w.shape[-1]) in [0..15]
               where bit 3 is sign and bits 2..0 are E2M1 magnitude index.
      ue8m0:   uint8 tensor of shape (*w.shape[:-1], w.shape[-1] // block_size)
               holding biased power-of-two scales (scale = 2**(ue8m0 - 127)).
    """
    if w.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dim {w.shape[-1]} must be divisible by MXFP4 block_size={block_size}"
        )

    orig_shape = w.shape
    w_f32 = w.float()
    if check_finite and not torch.isfinite(w_f32).all():
        raise ValueError("quantize_mxfp4_block32 received non-finite tensor values")
    blocks = w_f32.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)

    # Compute exact power-of-two UE8M0 scale >= amax / 6.0 using frexp in FP64
    # so FP32 log2 rounding right above a power of two never under-selects the exponent.
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    amax_f64 = amax.to(torch.float64)
    raw_f64 = amax_f64 / float(E2M1_MAX)
    mant, exp_i32 = torch.frexp(raw_f64)
    exp_unbiased = torch.where(
        raw_f64 <= 0.0,
        torch.full_like(exp_i32, -UE8M0_BIAS),
        torch.where(mant > 0.5, exp_i32, exp_i32 - 1),
    )
    ue8m0_i32 = torch.clamp(exp_unbiased + UE8M0_BIAS, 0, UE8M0_MAX_EXP)
    scale_f64 = torch.ldexp(torch.ones_like(raw_f64), ue8m0_i32 - UE8M0_BIAS)
    under = (scale_f64 * float(E2M1_MAX) < amax_f64) & (ue8m0_i32 < UE8M0_MAX_EXP)
    ue8m0_i32 = ue8m0_i32 + under.to(ue8m0_i32.dtype)
    scale = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), ue8m0_i32 - UE8M0_BIAS)
    ue8m0_u8 = ue8m0_i32.squeeze(-1).to(torch.uint8)

    # Normalize into [-6.0, 6.0]
    u = blocks / scale
    sign = (u < 0).to(torch.uint8)
    mag = u.abs()

    # Exact nearest-neighbor quantization to {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    # Midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    # Using >= / > ties-to-even for exact midpoints matches OCP rounding well.
    idx = (
        (mag > 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag > 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag > 2.50).to(torch.uint8)
        + (mag >= 3.50).to(torch.uint8)
        + (mag > 5.00).to(torch.uint8)
    )
    # Zero out sign bit on quantized zero so +0 is canonical
    sign = sign & (idx > 0).to(torch.uint8)
    codes = (sign << 3) | idx

    lut = _get_e2m1_lut(w.device)
    q_mag = lut[idx.to(torch.long)]
    q_signed = torch.where(sign.bool(), -q_mag, q_mag)
    dequant = (q_signed * scale).reshape(orig_shape)

    return dequant, codes.reshape(orig_shape), ue8m0_u8


def mxfp4_ste(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """MXFP4 block-32 UE8M0 Straight-Through Estimator for QAT."""
    with torch.no_grad():
        w_q, _, _ = quantize_mxfp4_block32(w, block_size=block_size, check_finite=False)
        w_q = w_q.to(dtype=w.dtype)
    return w + (w_q - w).detach()


def quantize_int8_rowwise(
    w: torch.Tensor, *, check_finite: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-row symmetric INT8 quantization with FP16 row scales.

    Returns: (dequant_f32, int8_weights, fp16_row_scales)
    """
    w_f32 = w.float()
    if check_finite and not torch.isfinite(w_f32).all():
        raise ValueError("quantize_int8_rowwise received non-finite tensor values")
    amax = w_f32.abs().amax(dim=-1, keepdim=True)
    scales_f16 = torch.clamp(amax / 127.0, min=1e-7).to(torch.float16)
    if check_finite and not torch.isfinite(scales_f16).all():
        raise ValueError("quantize_int8_rowwise FP16 row scale overflowed to non-finite")
    scales_f32 = scales_f16.float()
    q_int8 = torch.clamp(torch.round(w_f32 / scales_f32), -127, 127).to(torch.int8)
    dequant = q_int8.float() * scales_f32
    return dequant, q_int8, scales_f16.squeeze(-1)


def int8_rowwise_ste(w: torch.Tensor) -> torch.Tensor:
    """Row-wise INT8 + FP16 scale Straight-Through Estimator for QAT."""
    with torch.no_grad():
        w_q, _, _ = quantize_int8_rowwise(w, check_finite=False)
        w_q = w_q.to(dtype=w.dtype)
    return w + (w_q - w).detach()


def pack_mxfp4_bytes(w: torch.Tensor, block_size: int = 32) -> Tuple[bytes, bytes]:
    """Pack a 2D weight matrix into (e2m1_nibbles_bytes, ue8m0_scales_bytes).

    Layout:
      * e2m1_nibbles: N/2 bytes, low nibble = even index, high nibble = odd index
      * ue8m0_scales: N/32 bytes, 1 UE8M0 scale byte per 32 elements
    Total packed size = N * 17 // 32 bytes (exact 17 bytes per 32-element block).
    """
    _, codes, scales = quantize_mxfp4_block32(w.detach().cpu(), block_size=block_size)
    codes_np = codes.numpy().reshape(-1)
    if codes_np.size % 2 != 0:
        raise ValueError(f"MXFP4 codes count {codes_np.size} must be even")
    scales_np = scales.numpy().astype(np.uint8)
    if np.any(scales_np > UE8M0_MAX_EXP):
        raise ValueError("Invalid UE8M0 scale byte > 254 during MXFP4 packing")
    packed = (codes_np[0::2] & 0x0F) | ((codes_np[1::2] & 0x0F) << 4)
    return packed.astype(np.uint8).tobytes(), scales_np.tobytes()


def unpack_mxfp4_bytes(
    nibbles_bytes: bytes,
    scales_bytes: bytes,
    shape: Tuple[int, ...],
    block_size: int = 32,
) -> torch.Tensor:
    """Dequantize packed MXFP4 nibbles + UE8M0 scales back to FP32 tensor."""
    if block_size <= 0:
        raise ValueError(f"Invalid MXFP4 block_size={block_size}")
    if not shape or any(int(s) <= 0 for s in shape):
        raise ValueError(f"Invalid MXFP4 tensor shape={shape}")
    if int(shape[-1]) % block_size != 0:
        raise ValueError(
            f"Last dim {shape[-1]} must be divisible by MXFP4 block_size={block_size}"
        )
    packed = np.frombuffer(nibbles_bytes, dtype=np.uint8)
    scales = np.frombuffer(scales_bytes, dtype=np.uint8)
    numel = int(np.prod(shape))
    if packed.size * 2 != numel:
        raise ValueError(
            f"MXFP4 nibble byte length mismatch: {packed.size} * 2 != {numel}"
        )
    if scales.size * block_size != numel:
        raise ValueError(
            f"MXFP4 scale byte length mismatch: {scales.size} * {block_size} != {numel}"
        )
    if np.any(scales > UE8M0_MAX_EXP):
        raise ValueError("Invalid UE8M0 scale byte 255 (NaN) in MXFP4 payload")

    codes = np.empty(numel, dtype=np.uint8)
    codes[0::2] = packed & 0x0F
    codes[1::2] = (packed >> 4) & 0x0F

    sign = (codes >> 3) & 1
    idx = codes & 0x07
    lut = np.array(E2M1_POS_VALUES, dtype=np.float32)
    vals = lut[idx]
    vals = np.where(sign == 1, -vals, vals)

    scale_f32 = np.ldexp(
        np.ones(scales.size, dtype=np.float32),
        scales.astype(np.int32) - UE8M0_BIAS,
    )
    blocks = vals.reshape(-1, block_size) * scale_f32[:, None]
    out = torch.from_numpy(blocks.reshape(shape).copy())
    if not torch.isfinite(out).all():
        raise ValueError("Unpacked MXFP4 tensor contains non-finite values")
    return out


# ============================================================================
# Frozen Engram L15 Tap Pooling Spec (Astra #H P0.2, Spec v1)
# ============================================================================
# Exact bit-for-bit contract shared across trace extraction, training, export,
# and C++/CUDA inference for DeepSeek-V4.1-Flash-1214:
#   * Source layer : zero-based `layers.14` (1-based Layer 15 / "L15").
#     (See include/ds41_config.h: kEngramLayers = {1, 14}.)
#   * Physical rows: 24 rows per token = 3 n-gram orders {2, 3, 4} x 8 hash
#     heads per order, ordered canonically as row_idx = (order - 2) * 8 + head.
#   * Row encoding : 256 FP8 E4M3 elements + 8 UE8M0 block-32 scales (264 B).
#     Each physical row is dequantized to FP32 (element * 2**(ue8m0 - 127))
#     and cast to BF16 prior to pooling (matching golden_teacher_1214.py:303).
#   * Pooling op   : exact FP32 arithmetic mean across the 24 rows (dim=-2)
#     followed by round-to-nearest-even BF16 cast -> [..., 256] BF16.
#     Matches tools/golden_teacher_1214.py:1280 bit-for-bit!
#   * Cache-miss   : if a subset of the 24 rows is missing from hot RAM, never
#     block draft rollout on NVMe; take the FP32 mean over available rows
#     (present_mask == True), or exact zeros when 0/24 rows are available.

ENGRAM_L15_POOL_SPEC_VERSION = 1
ENGRAM_L15_LAYER_IDX = 14
ENGRAM_NGRAM_ORDERS = (2, 3, 4)
ENGRAM_HASH_HEADS = 8
ENGRAM_ROWS_PER_LAYER = len(ENGRAM_NGRAM_ORDERS) * ENGRAM_HASH_HEADS  # 24
ENGRAM_ROW_DIM = 256
ENGRAM_POOL_METHOD = "mean_fp32_to_bf16"
ENGRAM_L15_POOL_SPEC_ID = "ds41_engram_l14_24x256_mean_fp32_bf16_v1"


def pool_engram_l15_rows(
    raw_rows: torch.Tensor,
    present_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Frozen deterministic pooling from layers.14 24x256 Engram rows -> 256-D BF16.

    Args:
      raw_rows:     Tensor of shape (..., 24, 256) containing dequantized layers.14
                    Engram rows ordered by row_idx = (order - 2) * 8 + head for
                    order in {2, 3, 4}, head in 0..7.
      present_mask: Optional bool tensor of shape (..., 24) marking hot-cache hits.
                    When None (all 24 rows present), computes exact
                    `raw_rows.float().mean(dim=-2).to(torch.bfloat16)`, matching
                    tools/golden_teacher_1214.py:1280 bit-for-bit. When provided,
                    averages only present rows (zero vector if 0/24 present).

    Returns:
      BF16 tensor of shape (..., 256).
    """
    if raw_rows.ndim < 2:
        raise ValueError(
            f"raw_rows must have shape (..., {ENGRAM_ROWS_PER_LAYER}, {ENGRAM_ROW_DIM}), "
            f"got {tuple(raw_rows.shape)}"
        )
    if (
        int(raw_rows.shape[-2]) != ENGRAM_ROWS_PER_LAYER
        or int(raw_rows.shape[-1]) != ENGRAM_ROW_DIM
    ):
        raise ValueError(
            f"raw_rows trailing shape must be ({ENGRAM_ROWS_PER_LAYER}, {ENGRAM_ROW_DIM}), "
            f"got {tuple(raw_rows.shape[-2:])}"
        )
    rows_f32 = raw_rows.float()
    if present_mask is None:
        if not torch.isfinite(rows_f32).all():
            raise ValueError("pool_engram_l15_rows received non-finite values")
        return rows_f32.mean(dim=-2).to(torch.bfloat16)

    if present_mask.shape != raw_rows.shape[:-1]:
        raise ValueError(
            f"present_mask shape {tuple(present_mask.shape)} != raw_rows[:-1] {tuple(raw_rows.shape[:-1])}"
        )
    mask_bool = present_mask.to(device=raw_rows.device, dtype=torch.bool)
    if bool(mask_bool.all()):
        if not torch.isfinite(rows_f32).all():
            raise ValueError("pool_engram_l15_rows received non-finite values")
        return rows_f32.mean(dim=-2).to(torch.bfloat16)

    # Zero out absent rows before finiteness check so uninitialized miss slots are ignored safely.
    rows_clean = torch.where(mask_bool.unsqueeze(-1), rows_f32, torch.zeros_like(rows_f32))
    if not torch.isfinite(rows_clean).all():
        raise ValueError("pool_engram_l15_rows received non-finite values in present rows")
    count = mask_bool.to(dtype=torch.float32).sum(dim=-1, keepdim=True)  # (..., 1)
    summed = rows_clean.sum(dim=-2)  # (..., 256)
    pooled = torch.where(
        count > 0.0,
        summed / count.clamp_min(1.0),
        torch.zeros_like(summed),
    )
    return pooled.to(torch.bfloat16)


# ============================================================================
# Model Configuration & Auxiliary Output Index Constants
# ============================================================================

AUX_IDX_CONFIDENCE = 0
AUX_IDX_SURVIVAL = 1
AUX_IDX_RESIDUAL_GATE = 2
AUX_IDX_ROUTE_OVERLAP = 3
AUX_IDX_INC_EXPERTS = 4
AUX_IDX_COARSE_ROUTER_START = 5
AUX_IDX_COARSE_ROUTER_END = 13  # 8 coarse expert groups (384 / 8 = 48 experts each)
AUX_IDX_MARGIN_PRED = 13
AUX_IDX_ENTROPY_PRED = 14
AUX_IDX_HALT_SCORE = 15


@dataclass
class Eagle3Config:
    """Architecture configuration matching Astra 6.3 High's 19.43 MB blueprint."""

    target_hidden_size: int = 5120
    num_target_taps: int = 3
    tap_layers: Tuple[int, int, int] = (37, 38, 39)
    mhc_streams: int = 4
    tap_bottleneck: int = 128

    hidden_size: int = 1280
    num_q_heads: int = 20
    num_kv_heads: int = 4
    head_dim: int = 64
    ffn_intermediate: int = 3328

    vocab_size: int = 129280
    vocab_rank: int = 96  # 96 -> 19.43 MB exact; 128 -> 21.80 MB ablation
    aux_features: int = 16

    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_window_len: int = 76  # 64 committed states + 12 candidate ancestors
    mxfp4_block_size: int = 32

    # Optional runtime & adaptation modes
    enable_qat: bool = False
    dspark_residual_cascade: bool = False
    enable_session_lora: bool = False
    lora_rank: int = 8
    engram_tap_dim: int = 0  # 0 = disabled; 256 = Fable #D Engram L15 Tap (+174,082 B -> 19.61 MB)
    num_passes: int = 1      # 1 = standard single pass; 2 = weight-tied 2-pass L2 recurrence (0 B extra weights)
    use_target_embed_adapter: bool = False  # Pretrained target embedding residual adapter (0 B extra L2 via offline fold)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tap_layers"] = list(self.tap_layers)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Eagle3Config":
        d = dict(d)
        if "tap_layers" in d:
            d["tap_layers"] = tuple(d["tap_layers"])
        d.setdefault("num_passes", 1)
        d.setdefault("use_target_embed_adapter", False)
        return cls(**d)


KvCacheSingle = Tuple[torch.Tensor, torch.Tensor]
KvCacheState = Union[KvCacheSingle, Tuple[KvCacheSingle, KvCacheSingle]]


@dataclass
class Eagle3StepOutput:
    """Outputs of one recurrent draft step."""

    logits: Optional[torch.Tensor]          # [B, V] or [B, C] (cascaded if enabled)
    delta_logits: Optional[torch.Tensor]    # [B, V] or [B, C] raw drafter logits
    hidden: torch.Tensor                    # [B, H] post-final-norm hidden state h_d
    next_hidden: torch.Tensor               # [B, H] recurrent residual state for step d+1
    vocab_latent: torch.Tensor              # [B, vocab_rank] z_d (post session LoRA if active)
    aux: torch.Tensor                       # [B, 16] auxiliary feature logits
    residual_gate: torch.Tensor             # [B, 1] sigmoid(aux[:, 2])
    kv_cache: KvCacheState                  # (k, v) for 1-pass or ((k1, v1), (k2, v2)) for 2-pass


# ============================================================================
# Building Blocks
# ============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_f * inv_rms).to(orig_dtype) * self.weight.to(orig_dtype)
        return out


class QuantLinear(nn.Module):
    """Linear layer supporting optional MXFP4 or row-wise INT8 QAT STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quant_mode: str = "mxfp4",  # "mxfp4" | "int8_row" | "fp16"
        block_size: int = 32,
        bias: bool = False,
    ):
        super().__init__()
        if quant_mode == "mxfp4" and (in_features % block_size != 0):
            raise ValueError(
                f"QuantLinear(mxfp4) requires in_features ({in_features}) % {block_size} == 0"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.quant_mode = quant_mode
        self.block_size = block_size
        self.qat_enabled = False
        self._cache: Dict[str, Optional[object]] = {
            "qat_w": None,
            "cast_w": None,
            "cast_dtype": None,
            "detached_qat_w": None,
        }
        self._use_qat_cache = False
        self._use_step_qat_cache = False

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def effective_weight(self) -> torch.Tensor:
        w = self.weight
        if self.qat_enabled and self.quant_mode in ("mxfp4", "int8_row"):
            cached = self._cache["qat_w"]
            if self._use_qat_cache and cached is not None:
                return cached  # type: ignore[return-value]
            if self._use_step_qat_cache:
                det_q = self._cache["detached_qat_w"]
                if det_q is None:
                    with torch.no_grad():
                        if self.quant_mode == "mxfp4":
                            wq, _, _ = quantize_mxfp4_block32(
                                w, block_size=self.block_size, check_finite=False
                            )
                        else:
                            wq, _, _ = quantize_int8_rowwise(w, check_finite=False)
                        det_q = wq.to(dtype=w.dtype)
                        self._cache["detached_qat_w"] = det_q
                w = w + (det_q - w).detach()  # type: ignore[operator]
            else:
                if self.quant_mode == "mxfp4":
                    w = mxfp4_ste(w, block_size=self.block_size)
                else:
                    w = int8_rowwise_ste(w)
            if self._use_qat_cache:
                self._cache["qat_w"] = w
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._use_qat_cache
            and self._cache["cast_dtype"] == x.dtype
            and self._cache["cast_w"] is not None
        ):
            w = self._cache["cast_w"]  # type: ignore[assignment]
        else:
            w = self.effective_weight()
            if w.dtype != x.dtype:
                w = w.to(dtype=x.dtype)
            if self._use_qat_cache:
                self._cache["cast_w"] = w
                self._cache["cast_dtype"] = x.dtype
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cosine/sine cache for head_dim=64."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self, positions: torch.Tensor, max_pos_hint: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if max_pos_hint is not None:
            max_pos = int(max_pos_hint)
        else:
            max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        if max_pos > self.cos_cached.shape[0]:
            self._build_cache(max(max_pos, self.cos_cached.shape[0] * 2))
        return self.cos_cached[positions], self.sin_cached[positions]


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape [B, n_heads, T, D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    cos = cos.unsqueeze(1).to(dtype=x.dtype)  # [B, 1, T, D]
    sin = sin.unsqueeze(1).to(dtype=x.dtype)
    return (x * cos) + (rotated * sin)


class Eagle3GqaBlock(nn.Module):
    """Single Transformer block: GQA (20Q/4KV, d=64, RoPE) + SwiGLU (3328)."""

    def __init__(self, cfg: Eagle3Config):
        super().__init__()
        self.cfg = cfg
        self.n_q = cfg.num_q_heads
        self.n_kv = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.gqa_rep = self.n_q // self.n_kv
        if self.n_q * self.head_dim != cfg.hidden_size:
            raise ValueError(
                f"num_q_heads ({self.n_q}) * head_dim ({self.head_dim}) != hidden_size ({cfg.hidden_size})"
            )
        if self.n_q % self.n_kv != 0:
            raise ValueError(
                f"num_q_heads ({self.n_q}) must be divisible by num_kv_heads ({self.n_kv})"
            )

        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = QuantLinear(cfg.hidden_size, self.n_q * self.head_dim, "mxfp4", cfg.mxfp4_block_size)
        self.k_proj = QuantLinear(cfg.hidden_size, self.n_kv * self.head_dim, "mxfp4", cfg.mxfp4_block_size)
        self.v_proj = QuantLinear(cfg.hidden_size, self.n_kv * self.head_dim, "mxfp4", cfg.mxfp4_block_size)
        self.o_proj = QuantLinear(self.n_q * self.head_dim, cfg.hidden_size, "mxfp4", cfg.mxfp4_block_size)

        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.gate_proj = QuantLinear(cfg.hidden_size, cfg.ffn_intermediate, "mxfp4", cfg.mxfp4_block_size)
        self.up_proj = QuantLinear(cfg.hidden_size, cfg.ffn_intermediate, "mxfp4", cfg.mxfp4_block_size)
        self.down_proj = QuantLinear(cfg.ffn_intermediate, cfg.hidden_size, "mxfp4", cfg.mxfp4_block_size)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max(1024, cfg.max_window_len * 4), theta=cfg.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        max_pos_hint: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass for [B, T, H] with optional KV cache (sliding window <= max_window_len)."""
        bsz, seq_len, _ = x.shape

        # Pre-norm GQA Attention
        h = self.attn_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_q, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(positions, max_pos_hint=max_pos_hint)  # [B, T, D]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            l_prev = k_prev.shape[2]
            k_all = torch.cat([k_prev, k], dim=2)
            v_all = torch.cat([v_prev, v], dim=2)
        else:
            l_prev = 0
            k_all, v_all = k, v

        kv_len = k_all.shape[2]
        window = self.cfg.max_window_len

        # Apply offset-aware causal sliding-window mask BEFORE trimming the returned KV cache
        # so multi-token calls (cached or uncached) never attend to future keys or lose early window keys.
        if seq_len == 1:
            if kv_len > window:
                k_attn = k_all[:, :, -window:, :]
                v_attn = v_all[:, :, -window:, :]
            else:
                k_attn, v_attn = k_all, v_all
            if _SDPA_SUPPORTS_GQA and self.gqa_rep > 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, is_causal=False, enable_gqa=True
                )
            else:
                k_exp = k_attn.repeat_interleave(self.gqa_rep, dim=1)
                v_exp = v_attn.repeat_interleave(self.gqa_rep, dim=1)
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, is_causal=False
                )
        else:
            q_pos = torch.arange(l_prev, l_prev + seq_len, device=q.device)[:, None]
            k_pos = torch.arange(kv_len, device=q.device)[None, :]
            attn_mask = (k_pos <= q_pos) & ((q_pos - k_pos) < window)
            if _SDPA_SUPPORTS_GQA and self.gqa_rep > 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=attn_mask, is_causal=False, enable_gqa=True
                )
            else:
                k_exp = k_all.repeat_interleave(self.gqa_rep, dim=1)
                v_exp = v_all.repeat_interleave(self.gqa_rep, dim=1)
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False
                )

        # Trim returned KV cache to sliding window (64 committed states + 12 candidate ancestors = 76)
        if kv_len > window:
            new_kv = (k_all[:, :, -window:, :], v_all[:, :, -window:, :])
        else:
            new_kv = (k_all, v_all)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.cfg.hidden_size)
        x = x + self.o_proj(attn_out)

        # Pre-norm SwiGLU FFN
        f = self.ffn_norm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(f)) * self.up_proj(f))
        x = x + ffn_out
        return x, new_kv


# ============================================================================
# Ds41Eagle3ResidualDrafter (19.43 MB L2-Resident Drafter)
# ============================================================================


class Ds41Eagle3ResidualDrafter(nn.Module):
    """19.43 MB L2-Resident Causal Residual EAGLE-3 Drafter for DS4.1-Flash-1214."""

    def __init__(self, cfg: Optional[Eagle3Config] = None):
        super().__init__()
        self.cfg = cfg or Eagle3Config()
        c = self.cfg

        if c.vocab_rank % c.mxfp4_block_size != 0:
            raise ValueError(
                f"vocab_rank ({c.vocab_rank}) must be a multiple of mxfp4_block_size ({c.mxfp4_block_size})"
            )
        if c.engram_tap_dim < 0:
            raise ValueError(f"engram_tap_dim must be >= 0, got {c.engram_tap_dim}")
        if c.engram_tap_dim > 0 and (c.engram_tap_dim % c.mxfp4_block_size != 0):
            raise ValueError(
                f"engram_tap_dim ({c.engram_tap_dim}) must be a multiple of mxfp4_block_size ({c.mxfp4_block_size})"
            )
        if c.num_passes not in (1, 2, 3):
            raise ValueError(f"num_passes must be 1, 2, or 3, got {c.num_passes}")
        if c.tap_bottleneck <= 0 or (c.tap_bottleneck % 8 != 0):
            raise ValueError(
                f"tap_bottleneck ({c.tap_bottleneck}) must be positive and divisible by 8"
            )

        # 1. Target 3-tap fusion: 15,360 -> 128 (INT8 rowwise) -> 1,280 (FP16)
        tap_in_dim = c.num_target_taps * c.target_hidden_size
        self.tap_down = QuantLinear(tap_in_dim, c.tap_bottleneck, "int8_row")
        self.tap_up = QuantLinear(c.tap_bottleneck, c.hidden_size, "fp16")

        # 2. Single Transformer block (GQA 20Q/4KV d=64 + SwiGLU 3328)
        self.block = Eagle3GqaBlock(c)

        # 3. Output RMSNorm (3rd RMSNorm vector alongside attn_norm & ffn_norm)
        self.final_norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

        # 4. Learned recurrent residual projection: 1280 -> 1280 (MXFP4)
        self.rec_proj = QuantLinear(c.hidden_size, c.hidden_size, "mxfp4", c.mxfp4_block_size)

        # 5. Tied low-rank factorized vocabulary:
        #    vocab_dict: [129280, vocab_rank] (MXFP4)
        #    embed_up:   [1280, vocab_rank]   (FP16)  maps rank -> H
        #    lm_proj:    [vocab_rank, 1280]   (FP16)  maps H -> rank
        #    vocab_bias: [129280]             (FP16)
        self.vocab_dict = nn.Parameter(torch.empty(c.vocab_size, c.vocab_rank))
        nn.init.normal_(self.vocab_dict, mean=0.0, std=1.0 / math.sqrt(c.vocab_rank))
        self.embed_up = QuantLinear(c.vocab_rank, c.hidden_size, "fp16")
        self.lm_proj = QuantLinear(c.hidden_size, c.vocab_rank, "fp16")
        self.vocab_bias = nn.Parameter(torch.zeros(c.vocab_size))

        # 6. Auxiliary 16-feature head (FP16): confidence, survival, residual gate, router
        self.aux_head = QuantLinear(c.hidden_size, c.aux_features, "fp16")

        # 7. Optional 22 KB per-session Rank-8 LoRA adapter on vocab latent:
        #    z'_t = z_t + B_s (A_s h_t), A_s: [8, 1280], B_s: [vocab_rank, 8]
        self.session_lora_A = nn.Parameter(
            torch.empty(c.lora_rank, c.hidden_size),
            requires_grad=c.enable_session_lora,
        )
        self.session_lora_B = nn.Parameter(
            torch.zeros(c.vocab_rank, c.lora_rank),
            requires_grad=c.enable_session_lora,
        )
        nn.init.normal_(self.session_lora_A, mean=0.0, std=1.0 / math.sqrt(c.hidden_size))
        nn.init.zeros_(self.session_lora_B)

        # 8. Optional Fable #D Engram L15 Tap:
        #    Fuses already-prefetched 203 GB Engram L15 row (token-ID-only) directly
        #    into the EAGLE-3 residual stream via MXFP4 projection + zero-init scalar gate.
        #    At engram_tap_dim=256: 174,080 B (MXFP4) + 2 B (FP16) = 174,082 B (0.17 MB).
        if c.engram_tap_dim > 0:
            self.engram_proj: Optional[QuantLinear] = QuantLinear(
                c.engram_tap_dim, c.hidden_size, "mxfp4", c.mxfp4_block_size, bias=False
            )
            self.engram_gate: Optional[nn.Parameter] = nn.Parameter(torch.zeros(1))
        else:
            self.engram_proj = None
            self.register_parameter("engram_gate", None)

        # 9. Optional Frozen Pretrained Target Embedding Residual Adapter (Astra v2 Upgrade 1):
        #    target_input_proj: learned [vocab_rank, 5120] initialized to EXACT ZERO so warm-starting
        #    preserves the exact step-0 function. Folded offline into <out>.inemb.bin (0 B extra L2!).
        #    _target_embed & _folded_input_embed are stored as plain Python attributes (NOT parameters
        #    or registered buffers) so they stay local per GPU and are excluded from state_dict(),
        #    optimizer, checkpoints, and DDP broadcast_buffers.
        if c.use_target_embed_adapter:
            self.target_input_proj: Optional[nn.Linear] = nn.Linear(
                c.target_hidden_size, c.vocab_rank, bias=False
            )
            nn.init.zeros_(self.target_input_proj.weight)
        else:
            self.target_input_proj = None
        self._target_embed: Optional[torch.Tensor] = None
        self._folded_input_embed: Optional[torch.Tensor] = None

        self.qat_enabled = False
        self._use_qat_cache = False
        self._use_step_qat_cache = False
        self._vocab_cache: Dict[str, Optional[object]] = {
            "qat_w": None,
            "cast_w": None,
            "cast_dtype": None,
            "detached_qat_w": None,
        }
        self._qlinears: List[QuantLinear] = [
            m for m in self.modules() if isinstance(m, QuantLinear)
        ]
        if c.enable_qat:
            self.set_qat(True)

    # ------------------------------------------------------------------------
    # QAT & Adaptation Controls
    # ------------------------------------------------------------------------

    def set_qat(self, enabled: bool) -> None:
        """Enable or disable MXFP4 + INT8 straight-through QAT across all quantized ops."""
        self.qat_enabled = enabled
        self.cfg.enable_qat = enabled
        self._vocab_cache["qat_w"] = None
        self._vocab_cache["cast_w"] = None
        self._vocab_cache["cast_dtype"] = None
        self._vocab_cache["detached_qat_w"] = None
        for m in self._qlinears:
            m.qat_enabled = enabled
            m._cache["qat_w"] = None
            m._cache["cast_w"] = None
            m._cache["cast_dtype"] = None
            m._cache["detached_qat_w"] = None

    @contextmanager
    def cache_qat_step(self) -> Iterator[None]:
        """Cache detached fake-quantized weights across grad-accum microbatches.

        Master weights are unchanged across microbatches of one optimizer step, so MXFP4/INT8
        quantization runs once per step while each microbatch reconstructs a fresh STE graph
        ``w + (w_q - w).detach()`` for autograd.
        """
        if not self.qat_enabled:
            yield
            return
        self._use_step_qat_cache = True
        self._vocab_cache["detached_qat_w"] = None
        for m in self._qlinears:
            m._use_step_qat_cache = True
            m._cache["detached_qat_w"] = None
        try:
            yield
        finally:
            self._use_step_qat_cache = False
            self._vocab_cache["detached_qat_w"] = None
            for m in self._qlinears:
                m._use_step_qat_cache = False
                m._cache["detached_qat_w"] = None

    @contextmanager
    def cache_qat_weights(self) -> Iterator[None]:
        """Cache fake-quantized STE weights AND differentiable dtype casts across K rollout steps.

        Preserves exact autograd connectivity to master parameters (gradients accumulate
        identically across all K steps) while avoiding redundant MXFP4 quantizations and
        redundant FP32->BF16 casts of the 129,280 x R vocabulary dictionary and transformer
        block weights per depth.
        """
        self._use_qat_cache = True
        self._vocab_cache["qat_w"] = None
        self._vocab_cache["cast_w"] = None
        self._vocab_cache["cast_dtype"] = None
        for m in self._qlinears:
            m._use_qat_cache = True
            m._cache["qat_w"] = None
            m._cache["cast_w"] = None
            m._cache["cast_dtype"] = None
        try:
            yield
        finally:
            self._use_qat_cache = False
            self._vocab_cache["qat_w"] = None
            self._vocab_cache["cast_w"] = None
            self._vocab_cache["cast_dtype"] = None
            for m in self._qlinears:
                m._use_qat_cache = False
                m._cache["qat_w"] = None
                m._cache["cast_w"] = None
                m._cache["cast_dtype"] = None

    @contextmanager
    def simulated_packed_weights(self) -> Iterator[None]:
        """Temporarily swap weights to exact exported MXFP4/INT8/FP16 dequantized precision for eval.

        Matches ``export_eagle3_l2.py`` packing precision bit-for-bit without mutating master
        parameters (restores exact original FP32 parameters on exit).
        """
        saved: Dict[str, torch.Tensor] = {}
        prev_qat = self.qat_enabled
        self.set_qat(False)
        with torch.no_grad():
            bs = self.cfg.mxfp4_block_size
            mxfp4_params = [
                ("block.q_proj.weight", self.block.q_proj.weight),
                ("block.k_proj.weight", self.block.k_proj.weight),
                ("block.v_proj.weight", self.block.v_proj.weight),
                ("block.o_proj.weight", self.block.o_proj.weight),
                ("block.gate_proj.weight", self.block.gate_proj.weight),
                ("block.up_proj.weight", self.block.up_proj.weight),
                ("block.down_proj.weight", self.block.down_proj.weight),
                ("vocab_dict", self.vocab_dict),
                ("rec_proj.weight", self.rec_proj.weight),
            ]
            if self.engram_proj is not None:
                mxfp4_params.append(("engram_proj.weight", self.engram_proj.weight))
            int8_params = [("tap_down.weight", self.tap_down.weight)]
            fp16_params = [
                ("embed_up.weight", self.embed_up.weight),
                ("lm_proj.weight", self.lm_proj.weight),
                ("tap_up.weight", self.tap_up.weight),
                ("block.attn_norm.weight", self.block.attn_norm.weight),
                ("block.ffn_norm.weight", self.block.ffn_norm.weight),
                ("final_norm.weight", self.final_norm.weight),
                ("vocab_bias", self.vocab_bias),
                ("aux_head.weight", self.aux_head.weight),
            ]
            if self.engram_gate is not None:
                fp16_params.append(("engram_gate", self.engram_gate))
            if self.cfg.enable_session_lora:
                fp16_params.extend([
                    ("session_lora_A", self.session_lora_A),
                    ("session_lora_B", self.session_lora_B),
                ])

            try:
                for name, p in mxfp4_params:
                    saved[name] = p.data.clone()
                    deq, _, _ = quantize_mxfp4_block32(p.data, block_size=bs, check_finite=False)
                    p.data.copy_(deq.to(dtype=p.dtype))
                for name, p in int8_params:
                    saved[name] = p.data.clone()
                    deq, _, _ = quantize_int8_rowwise(p.data, check_finite=False)
                    p.data.copy_(deq.to(dtype=p.dtype))
                for name, p in fp16_params:
                    saved[name] = p.data.clone()
                    p.data.copy_(p.data.to(torch.float16).to(dtype=p.dtype))
                prev_folded = self._folded_input_embed
                if self.target_input_proj is not None and self._target_embed is not None:
                    folded_fp16 = self.compute_folded_input_embed_fp16(
                        target_embed=self._target_embed,
                        dequant_vocab_dict=self.vocab_dict.data,
                    )
                    self._folded_input_embed = folded_fp16.to(
                        device=self.vocab_dict.device, dtype=self.vocab_dict.dtype
                    )
                yield
            finally:
                self._folded_input_embed = prev_folded if "prev_folded" in locals() else None
                all_map = dict(mxfp4_params + int8_params + fp16_params)
                for name, orig in saved.items():
                    all_map[name].data.copy_(orig)
                self.set_qat(prev_qat)

    def set_target_embed(self, target_embed: Optional[torch.Tensor]) -> None:
        """Attach frozen pretrained target embedding table locally (excluded from state_dict/DDP)."""
        if target_embed is None:
            self._target_embed = None
            return
        expected = (self.cfg.vocab_size, self.cfg.target_hidden_size)
        if tuple(target_embed.shape) != expected:
            raise ValueError(
                f"target_embed shape {tuple(target_embed.shape)} != expected {expected}"
            )
        if not torch.isfinite(target_embed).all():
            raise ValueError("target_embed contains non-finite values")
        self._target_embed = (
            target_embed.detach()
            .to(device=self.vocab_dict.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self._target_embed.requires_grad_(False)

    @torch.no_grad()
    def compute_folded_input_embed_fp16(
        self,
        target_embed: Optional[torch.Tensor] = None,
        *,
        dequant_vocab_dict: Optional[torch.Tensor] = None,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        """Fold pretrained target input adapter offline into a [V, vocab_rank] FP16 table.

        Formula (chunked over vocab_size to avoid materializing [V, 5120] FP32):
          folded_in = (dequant_mxfp4(vocab_dict).float()
                       + target_input_proj(rms_norm(target_embed)).float()).to(torch.float16)
        """
        if self.target_input_proj is None:
            raise ValueError("compute_folded_input_embed_fp16 requires target_input_proj")
        te = target_embed if target_embed is not None else self._target_embed
        if te is None:
            raise ValueError(
                "compute_folded_input_embed_fp16 requires target_embed (pass explicitly or call set_target_embed)"
            )
        expected = (self.cfg.vocab_size, self.cfg.target_hidden_size)
        if tuple(te.shape) != expected:
            raise ValueError(f"target_embed shape {tuple(te.shape)} != expected {expected}")

        if dequant_vocab_dict is None:
            vdict_deq, _, _ = quantize_mxfp4_block32(
                self.vocab_dict.detach(), block_size=self.cfg.mxfp4_block_size, check_finite=True
            )
        else:
            vdict_deq = dequant_vocab_dict.detach()
            if tuple(vdict_deq.shape) != (self.cfg.vocab_size, self.cfg.vocab_rank):
                raise ValueError(
                    f"dequant_vocab_dict shape {tuple(vdict_deq.shape)} != {(self.cfg.vocab_size, self.cfg.vocab_rank)}"
                )

        proj_w = self.target_input_proj.weight.detach().float()
        compute_dev = proj_w.device
        v_size = self.cfg.vocab_size
        out = torch.empty((v_size, self.cfg.vocab_rank), device=compute_dev, dtype=torch.float16)
        eps = float(self.cfg.rms_norm_eps)
        for s in range(0, v_size, chunk_size):
            e = min(s + chunk_size, v_size)
            tgt = te[s:e].to(device=compute_dev, dtype=torch.float32)
            tgt = tgt * torch.rsqrt(tgt.pow(2).mean(dim=-1, keepdim=True) + eps)
            delta = F.linear(tgt, proj_w)
            row = vdict_deq[s:e].to(device=compute_dev, dtype=torch.float32) + delta
            out[s:e] = row.to(torch.float16)
        if not torch.isfinite(out).all():
            raise ValueError("Folded FP16 input embedding table contains non-finite values")
        return out

    def set_session_lora(self, enabled: bool, freeze_base: bool = False) -> None:
        """Toggle 22 KB per-session Rank-8 LoRA adapter."""
        self.cfg.enable_session_lora = enabled
        if freeze_base:
            for p in self.parameters():
                p.requires_grad = False
        self.session_lora_A.requires_grad = enabled
        self.session_lora_B.requires_grad = enabled

    def reset_session_lora(self) -> None:
        """Reset session LoRA to exact zero residual (identity)."""
        with torch.no_grad():
            nn.init.normal_(
                self.session_lora_A, mean=0.0, std=1.0 / math.sqrt(self.cfg.hidden_size)
            )
            nn.init.zeros_(self.session_lora_B)

    def _effective_vocab_dict(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if (
            dtype is not None
            and self._use_qat_cache
            and self._vocab_cache["cast_dtype"] == dtype
            and self._vocab_cache["cast_w"] is not None
        ):
            return self._vocab_cache["cast_w"]  # type: ignore[return-value]
        w = self.vocab_dict
        if self.qat_enabled:
            cached = self._vocab_cache["qat_w"]
            if self._use_qat_cache and cached is not None:
                w = cached  # type: ignore[assignment]
            else:
                if self._use_step_qat_cache:
                    det_q = self._vocab_cache["detached_qat_w"]
                    if det_q is None:
                        with torch.no_grad():
                            wq, _, _ = quantize_mxfp4_block32(
                                w, block_size=self.cfg.mxfp4_block_size, check_finite=False
                            )
                            det_q = wq.to(dtype=w.dtype)
                            self._vocab_cache["detached_qat_w"] = det_q
                    w = w + (det_q - w).detach()  # type: ignore[operator]
                else:
                    w = mxfp4_ste(w, block_size=self.cfg.mxfp4_block_size)
                if self._use_qat_cache:
                    self._vocab_cache["qat_w"] = w
        if dtype is not None and w.dtype != dtype:
            w = w.to(dtype=dtype)
            if self._use_qat_cache:
                self._vocab_cache["cast_w"] = w
                self._vocab_cache["cast_dtype"] = dtype
        return w

    # ------------------------------------------------------------------------
    # Core Forward Operations
    # ------------------------------------------------------------------------

    def fuse_target_taps(self, target_taps: torch.Tensor) -> torch.Tensor:
        """Fuse 3 target taps from layers {37, 38, 39} into [B, 1280] initial state.

        Accepts:
          * [B, 3, 4, 5120] (raw 4-stream mHC states -> averaged over stream dim)
          * [B, 3, 5120]    (already mHC-averaged)
          * [B, 15360]      (pre-concatenated)
        """
        c = self.cfg
        if target_taps.ndim == 4:
            # Mean over the 4 mHC streams (dim=2)
            if (
                target_taps.shape[1] != c.num_target_taps
                or target_taps.shape[2] != c.mhc_streams
                or target_taps.shape[3] != c.target_hidden_size
            ):
                raise ValueError(f"Invalid 4D target_taps shape: {tuple(target_taps.shape)}")
            taps = target_taps.mean(dim=2).reshape(target_taps.shape[0], -1)
        elif target_taps.ndim == 3:
            if (
                target_taps.shape[1] != c.num_target_taps
                or target_taps.shape[2] != c.target_hidden_size
            ):
                raise ValueError(f"Invalid 3D target_taps shape: {tuple(target_taps.shape)}")
            taps = target_taps.reshape(target_taps.shape[0], -1)
        elif target_taps.ndim == 2:
            if target_taps.shape[1] != c.num_target_taps * c.target_hidden_size:
                raise ValueError(f"Invalid 2D target_taps shape: {tuple(target_taps.shape)}")
            taps = target_taps
        else:
            raise ValueError(f"Unsupported target_taps shape: {tuple(target_taps.shape)}")

        bottleneck = F.silu(self.tap_down(taps))
        return self.tap_up(bottleneck)

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Tied low-rank embedding lookup (+ optional pretrained target residual adapter) -> embed_up -> [..., H]."""
        if self._folded_input_embed is not None:
            if self._folded_input_embed.device != token_ids.device:
                self._folded_input_embed = self._folded_input_embed.to(device=token_ids.device)
            return self.embed_up(F.embedding(token_ids, self._folded_input_embed))
        vdict = self._effective_vocab_dict()
        original = F.embedding(token_ids, vdict)
        if self._target_embed is not None and self.target_input_proj is not None:
            if self._target_embed.device != token_ids.device:
                self._target_embed = self._target_embed.to(device=token_ids.device)
            tgt = F.embedding(token_ids, self._target_embed).float()
            tgt = tgt * torch.rsqrt(tgt.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
            delta = self.target_input_proj(tgt.to(dtype=original.dtype))
            original = original + delta
        return self.embed_up(original)

    def project_vocab_logits(
        self,
        vocab_latent: torch.Tensor,
        candidate_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project [B, vocab_rank] latent to full [B, V] or shortlist [B, C] logits."""
        vdict = self._effective_vocab_dict(dtype=vocab_latent.dtype)
        vbias = self.vocab_bias.to(dtype=vocab_latent.dtype)
        if candidate_ids is None:
            return F.linear(vocab_latent, vdict, vbias)
        # Candidate shortlist projection: candidate_ids [B, C]
        cand_w = F.embedding(candidate_ids, vdict)          # [B, C, R]
        cand_b = F.embedding(candidate_ids, vbias.unsqueeze(-1)).squeeze(-1)  # [B, C]
        return torch.einsum("br,bcr->bc", vocab_latent, cand_w) + cand_b

    def step(
        self,
        token_ids: torch.Tensor,
        recurrent_state: torch.Tensor,
        kv_cache: Optional[KvCacheState] = None,
        step_pos: int = 0,
        dspark_logits: Optional[torch.Tensor] = None,
        candidate_ids: Optional[torch.Tensor] = None,
        compute_logits: bool = True,
        engram_l15_row: Optional[torch.Tensor] = None,
    ) -> Eagle3StepOutput:
        """Execute a single autoregressive causal residual draft step.

        Args:
          token_ids:       [B] int64 token IDs entering this step
          recurrent_state: [B, 1280] fused target tap (step 0) or prev next_hidden
          kv_cache:        optional (k, v) cache tuple (1-pass) or ((k1, v1), (k2, v2)) (2-pass)
          step_pos:        integer relative position for RoPE (0..max_window_len-1)
          dspark_logits:   optional [B, V] or [B, C] DSpark base logits for cascade
          candidate_ids:   optional [B, C] shortlist IDs (if None, computes full V)
          compute_logits:  if False, skips vocab matmul (useful for prefix warm-up)
          engram_l15_row:  optional [B, engram_tap_dim] pooled Engram L15 feature or
                           raw [B, 24, 256] layers.14 rows (auto-pooled via frozen P0.2 spec)
        """
        bsz = token_ids.shape[0]
        tok_emb = self.embed_tokens(token_ids).to(dtype=recurrent_state.dtype)
        x_in = tok_emb + recurrent_state
        if self.engram_proj is not None and self.engram_gate is not None and engram_l15_row is not None:
            if engram_l15_row.ndim == 3:
                engram_l15_row = pool_engram_l15_rows(engram_l15_row)
            engram_delta = self.engram_proj(engram_l15_row.to(dtype=x_in.dtype))
            x_in = x_in + self.engram_gate.to(dtype=x_in.dtype) * engram_delta
        x = x_in.unsqueeze(1)  # [B, 1, H]

        positions = torch.full(
            (bsz, 1), step_pos, device=token_ids.device, dtype=torch.long
        )
        max_pos_hint = step_pos + 1
        if self.cfg.num_passes == 1:
            block_out, new_kv = self.block(
                x, positions=positions, kv_cache=kv_cache, max_pos_hint=max_pos_hint
            )
        elif self.cfg.num_passes in (2, 3):
            # Weight-tied multi-pass L2 recurrence (Astra #H §4): 0 B extra weights,
            # independent sliding-window KV caches per pass at identical token positions.
            caches = list(kv_cache) if kv_cache is not None else [None] * self.cfg.num_passes
            cur = x
            new_kvs = []
            for p_idx in range(self.cfg.num_passes):
                cur, kv_p = self.block(
                    cur, positions=positions, kv_cache=caches[p_idx], max_pos_hint=max_pos_hint
                )
                new_kvs.append(kv_p)
            block_out = cur
            new_kv = tuple(new_kvs)
        else:
            raise ValueError(f"Unsupported num_passes={self.cfg.num_passes}")
        h = self.final_norm(block_out.squeeze(1))  # [B, H]

        # Learned residual recurrent state for next draft step
        next_hidden = h + self.rec_proj(h)

        # Low-rank output latent (+ optional 22 KB session LoRA)
        z = self.lm_proj(h)  # [B, R]
        if self.cfg.enable_session_lora:
            a = self.session_lora_A.to(dtype=h.dtype)
            b = self.session_lora_B.to(dtype=h.dtype)
            z = z + F.linear(F.linear(h, a), b)

        # 16-feature auxiliary head
        aux = self.aux_head(h)  # [B, 16]
        residual_gate = torch.sigmoid(aux[:, AUX_IDX_RESIDUAL_GATE : AUX_IDX_RESIDUAL_GATE + 1])

        delta_logits = None
        logits = None
        if compute_logits:
            delta_logits = self.project_vocab_logits(z, candidate_ids=candidate_ids)
            if self.cfg.dspark_residual_cascade and dspark_logits is not None:
                logits = dspark_logits.to(dtype=delta_logits.dtype) + (
                    residual_gate.to(dtype=delta_logits.dtype) * delta_logits
                )
            else:
                logits = delta_logits

        return Eagle3StepOutput(
            logits=logits,
            delta_logits=delta_logits,
            hidden=h,
            next_hidden=next_hidden,
            vocab_latent=z,
            aux=aux,
            residual_gate=residual_gate,
            kv_cache=new_kv,
        )

    def forward(
        self,
        target_taps: torch.Tensor,
        input_token_ids: torch.Tensor,
        dspark_logits: Optional[torch.Tensor] = None,
        candidate_ids: Optional[torch.Tensor] = None,
        engram_l15_rows: Optional[torch.Tensor] = None,
    ) -> List[Eagle3StepOutput]:
        """Teacher-forced K-step recurrent rollout.

        Args:
          target_taps:     [B, 3, 4, 5120] or [B, 3, 5120] or [B, 15360]
          input_token_ids: [B, K] token IDs entering each step d = 0..K-1
          dspark_logits:   optional [B, K, V] or [B, K, C]
          candidate_ids:   optional [B, K, C]
          engram_l15_rows: optional [B, K, engram_tap_dim] prefetched Engram L15 rows (Fable #D)
        """
        k_steps = input_token_ids.shape[1]
        state = self.fuse_target_taps(target_taps)
        kv_cache = None
        outputs: List[Eagle3StepOutput] = []
        for d in range(k_steps):
            ds_d = dspark_logits[:, d] if dspark_logits is not None else None
            cand_d = candidate_ids[:, d] if candidate_ids is not None else None
            engram_d = engram_l15_rows[:, d] if engram_l15_rows is not None else None
            out = self.step(
                token_ids=input_token_ids[:, d],
                recurrent_state=state,
                kv_cache=kv_cache,
                step_pos=d,
                dspark_logits=ds_d,
                candidate_ids=cand_d,
                compute_logits=True,
                engram_l15_row=engram_d,
            )
            outputs.append(out)
            state = out.next_hidden
            kv_cache = out.kv_cache
        return outputs

    # ------------------------------------------------------------------------
    # Exact Packed L2 Weight & KV-Cache Budget Verification
    # ------------------------------------------------------------------------

    @staticmethod
    def _mxfp4_bytes(numel: int, block_size: int = 32) -> int:
        if numel % block_size != 0:
            raise ValueError(f"MXFP4 numel ({numel}) not divisible by block_size ({block_size})")
        return (numel // block_size) * (block_size // 2 + 1)  # 17 bytes per 32 weights

    def verify_l2_budget_bytes(
        self, include_session_lora: bool = False
    ) -> Dict[str, int]:
        """Compute exact packed MXFP4/INT8/FP16 byte budget directly from parameters.

        For default vocab_rank=96 (without session LoRA), verifies exact match to
        Astra 6.3 High's 19,434,496-byte (19.43 MB) budget (< 20 MB < 24 MB GB10 L2).
        """
        c = self.cfg
        bs = c.mxfp4_block_size

        attn_ffn_numel = (
            self.block.q_proj.weight.numel()
            + self.block.k_proj.weight.numel()
            + self.block.v_proj.weight.numel()
            + self.block.o_proj.weight.numel()
            + self.block.gate_proj.weight.numel()
            + self.block.up_proj.weight.numel()
            + self.block.down_proj.weight.numel()
        )
        attn_ffn_bytes = self._mxfp4_bytes(attn_ffn_numel, bs)

        vocab_dict_bytes = self._mxfp4_bytes(self.vocab_dict.numel(), bs)
        io_proj_bytes = (
            self.embed_up.weight.numel() + self.lm_proj.weight.numel()
        ) * 2  # FP16

        # Target fusion: tap_down INT8 (1B) + FP16 row scales (2B * rows) + tap_up FP16 (2B)
        tap_fusion_bytes = (
            self.tap_down.weight.numel() * 1
            + self.tap_down.out_features * 2
            + self.tap_up.weight.numel() * 2
        )

        rec_proj_bytes = self._mxfp4_bytes(self.rec_proj.weight.numel(), bs)

        norms_bytes = (
            self.block.attn_norm.weight.numel()
            + self.block.ffn_norm.weight.numel()
            + self.final_norm.weight.numel()
        ) * 2  # FP16

        vocab_bias_bytes = self.vocab_bias.numel() * 2  # FP16
        aux_head_bytes = self.aux_head.weight.numel() * 2  # FP16

        if self.engram_proj is not None and self.engram_gate is not None:
            engram_proj_bytes = self._mxfp4_bytes(self.engram_proj.weight.numel(), bs)
            engram_gate_bytes = self.engram_gate.numel() * 2  # FP16
            engram_tap_bytes = engram_proj_bytes + engram_gate_bytes
        else:
            engram_proj_bytes = 0
            engram_gate_bytes = 0
            engram_tap_bytes = 0

        session_lora_bytes = (
            (self.session_lora_A.numel() + self.session_lora_B.numel()) * 2
            if include_session_lora
            else 0
        )

        total_bytes = (
            attn_ffn_bytes
            + vocab_dict_bytes
            + io_proj_bytes
            + tap_fusion_bytes
            + rec_proj_bytes
            + norms_bytes
            + vocab_bias_bytes
            + aux_head_bytes
            + engram_tap_bytes
            + session_lora_bytes
        )

        # 76-position BF16 GQA KV cache per stream: 76 * 2(K,V) * 4(KV heads) * 64 * 2(BF16) * num_passes
        kv_per_stream_bytes = c.max_window_len * 2 * c.num_kv_heads * c.head_dim * 2 * c.num_passes
        kv_16_streams_bytes = kv_per_stream_bytes * 16

        gb10_l2_bytes = 24_000_000  # 24 MB GB10 L2
        target_20mb_bytes = 20_000_000

        if c.vocab_rank == 96 and c.tap_bottleneck == 128 and not include_session_lora:
            if c.engram_tap_dim == 0 and total_bytes != 19_434_496:
                raise ValueError(
                    f"Expected exact 19,434,496 bytes for vocab_rank=96, tap_bottleneck=128, got {total_bytes}"
                )
            elif c.engram_tap_dim == 256 and total_bytes != 19_608_578:
                raise ValueError(
                    f"Expected exact 19,608,578 bytes for vocab_rank=96, tap_bottleneck=128 + engram_tap_dim=256, got {total_bytes}"
                )
            if not (total_bytes < target_20mb_bytes < gb10_l2_bytes):
                raise ValueError(f"L2 byte budget exceeded: {total_bytes}")

        if c.tap_bottleneck not in (128, 192, 224):
            raise ValueError(
                f"Unsupported tap_bottleneck={c.tap_bottleneck}; expected one of (128, 192, 224)"
            )
        if not (total_bytes < gb10_l2_bytes):
            raise ValueError(
                f"Packed L2 byte budget exceeded 24 MB GB10 L2: {total_bytes:,} >= {gb10_l2_bytes:,}"
            )

        return {
            "qkv_o_ffn_bytes": attn_ffn_bytes,
            "vocab_dict_bytes": vocab_dict_bytes,
            "io_proj_fp16_bytes": io_proj_bytes,
            "target_fusion_bytes": tap_fusion_bytes,
            "recurrent_proj_bytes": rec_proj_bytes,
            "rmsnorm_bytes": norms_bytes,
            "vocab_bias_fp16_bytes": vocab_bias_bytes,
            "aux_head_fp16_bytes": aux_head_bytes,
            "engram_proj_bytes": engram_proj_bytes,
            "engram_gate_fp16_bytes": engram_gate_bytes,
            "engram_tap_bytes": engram_tap_bytes,
            "session_lora_fp16_bytes": session_lora_bytes,
            "total_packed_bytes": total_bytes,
            "num_passes": int(c.num_passes),
            "kv_cache_per_stream_bytes": kv_per_stream_bytes,
            "kv_cache_16_streams_bytes": kv_16_streams_bytes,
            "total_with_16_streams_bytes": total_bytes + kv_16_streams_bytes,
            "fits_20mb_target": int(total_bytes < target_20mb_bytes),
            "fits_24mb_gb10_l2": int(total_bytes < gb10_l2_bytes),
            "trainable_params_base": int(
                sum(
                    p.numel()
                    for n, p in self.named_parameters()
                    if not n.startswith("session_lora_")
                )
            ),
            "session_lora_params": int(
                self.session_lora_A.numel() + self.session_lora_B.numel()
            ),
        }


# ============================================================================
# SVD Vocabulary Dictionary Initialization (`ds41_dspark_svd256.bin`, DS41SVD2)
# ============================================================================

SVD256_MAGIC = b"DS41SVD2"
SVD256_VERSION = 1
SVD256_HDR_FMT = "<8sIIIIIQQQQ32s36s"
SVD256_HDR_SIZE = 128


@torch.no_grad()
def init_vocab_dict_from_svd(
    model: Ds41Eagle3ResidualDrafter,
    svd_path: str,
) -> Dict[str, object]:
    """Initialize ``model.vocab_dict`` from a verified ``DS41SVD2`` export (e.g. ``ds41_dspark_svd256.bin``).

    Reads ``U_q`` (INT8 ``[V, R_svd]``) and ``U_scale`` (FP32 ``[V]``) exported by
    ``pack/export_aux_tables_1214.py``, verifies exact payload SHA-256, dequantizes the
    leading ``vocab_rank`` columns ``D = U_q[:, :r] * U_scale[:, None]`` (which already
    incorporate the singular values ``U_r * S_r``), and RMS-matches ``D`` to ``1/sqrt(r)``
    (matching the baseline Gaussian initialization scale).
    """
    with open(svd_path, "rb") as f:
        hdr_raw = f.read(SVD256_HDR_SIZE)
        if len(hdr_raw) != SVD256_HDR_SIZE:
            raise ValueError(f"SVD file header too short ({len(hdr_raw)} < {SVD256_HDR_SIZE}): {svd_path}")
        (
            magic,
            ver,
            v_dim,
            h_dim,
            r_svd,
            _world,
            vt_off,
            uq_off,
            sc_off,
            total_bytes,
            sha,
            _res,
        ) = struct.unpack(SVD256_HDR_FMT, hdr_raw)
        if magic != SVD256_MAGIC or ver != SVD256_VERSION:
            raise ValueError(
                f"Invalid DS41SVD2 header in {svd_path}: magic={magic!r}, version={ver}"
            )
        if v_dim != model.cfg.vocab_size:
            raise ValueError(
                f"SVD vocab_size ({v_dim}) != model.cfg.vocab_size ({model.cfg.vocab_size})"
            )
        if h_dim != model.cfg.target_hidden_size:
            raise ValueError(
                f"SVD hidden_size ({h_dim}) != model.cfg.target_hidden_size ({model.cfg.target_hidden_size})"
            )
        r = model.cfg.vocab_rank
        if r_svd < r:
            raise ValueError(f"SVD rank ({r_svd}) < model.cfg.vocab_rank ({r})")

        f.seek(vt_off)
        vt_raw = f.read(r_svd * h_dim * 2)
        f.seek(uq_off)
        uq_raw = f.read(v_dim * r_svd)
        f.seek(sc_off)
        sc_raw = f.read(v_dim * 4)

    if len(vt_raw) != r_svd * h_dim * 2 or len(uq_raw) != v_dim * r_svd or len(sc_raw) != v_dim * 4:
        raise ValueError(f"Truncated DS41SVD2 payload in {svd_path}")
    actual_sha = hashlib.sha256(vt_raw + uq_raw + sc_raw).digest()
    if actual_sha != sha:
        raise ValueError(
            f"DS41SVD2 payload SHA-256 mismatch in {svd_path}: {actual_sha.hex()} != {sha.hex()}"
        )

    uq = np.frombuffer(uq_raw, dtype=np.int8).reshape(v_dim, r_svd)
    sc = np.frombuffer(sc_raw, dtype="<f4")
    d_np = uq[:, :r].astype(np.float32) * sc[:, None]
    d_t = torch.from_numpy(d_np)
    if not torch.isfinite(d_t).all():
        raise ValueError(f"Non-finite values in dequantized SVD dictionary from {svd_path}")

    orig_rms = float(d_t.square().mean().sqrt().item())
    if not math.isfinite(orig_rms) or orig_rms <= 0.0:
        raise ValueError(f"Degenerate SVD dictionary RMS ({orig_rms}) in {svd_path}")
    target_rms = 1.0 / math.sqrt(float(r))
    d_t.mul_(target_rms / orig_rms)
    if not torch.isfinite(d_t).all():
        raise ValueError("Non-finite values after RMS normalization in init_vocab_dict_from_svd")

    model.vocab_dict.copy_(d_t.to(device=model.vocab_dict.device, dtype=model.vocab_dict.dtype))
    row_norm_mean = float(d_t.norm(dim=-1).mean().item())
    return {
        "svd_path": svd_path,
        "source_rank": int(r_svd),
        "target_rank": int(r),
        "vocab_size": int(v_dim),
        "hidden_size": int(h_dim),
        "orig_rms": orig_rms,
        "target_rms": target_rms,
        "row_norm_mean": row_norm_mean,
        "total_bytes": int(total_bytes),
        "payload_sha256": actual_sha.hex(),
    }


# ============================================================================
# Pretrained Target Embedding Loader & Shape-Aware Checkpoint Migration
# ============================================================================


@torch.no_grad()
def load_target_embed_tensor(
    path: str,
    vocab_size: int = 129280,
    hidden_size: int = 5120,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Load frozen target embedding table (`[V, H]` BF16) from a `.pt` file.

    Accepts either a raw `torch.Tensor` saved directly via `torch.save(t, path)` or a
    single-tensor / keyed dict (`weight`, `embed`, `target_embed`, `embed_tokens.weight`).
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tensor: Optional[torch.Tensor] = None
    if isinstance(obj, torch.Tensor):
        tensor = obj
    elif isinstance(obj, dict):
        for k in ("target_embed", "weight", "embed", "embed_tokens.weight", "model.embed_tokens.weight"):
            if k in obj and isinstance(obj[k], torch.Tensor):
                tensor = obj[k]
                break
        if tensor is None and len(obj) == 1:
            only_v = next(iter(obj.values()))
            if isinstance(only_v, torch.Tensor):
                tensor = only_v
    if tensor is None:
        raise ValueError(f"Could not locate target embedding tensor in {path} (type={type(obj).__name__})")
    expected = (int(vocab_size), int(hidden_size))
    if tuple(tensor.shape) != expected:
        raise ValueError(
            f"Target embedding shape mismatch in {path}: got {tuple(tensor.shape)}, expected {expected}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Target embedding tensor in {path} contains non-finite values")
    out = tensor.detach().to(dtype=torch.bfloat16).contiguous()
    if device is not None:
        out = out.to(device=device)
    out.requires_grad_(False)
    return out


@torch.no_grad()
def load_state_dict_with_migration(
    model: Ds41Eagle3ResidualDrafter,
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, object]:
    """Load checkpoint weights with clean zero-preserving migration and fail-closed auditing.

    Supported migrations:
      * `tap_bottleneck` growth (e.g. 128 -> 192 or 224):
          - copies `tap_down.weight[:old_bn]` and keeps `tap_down.weight[old_bn:]` randomly initialized
          - copies `tap_up.weight[:, :old_bn]` and zeros `tap_up.weight[:, old_bn:]`
            (guarantees exact 0.0 diff at step 0!)
      * Newly added `target_input_proj.weight` (zero-initialized):
          - allowed as a missing key only when `model.target_input_proj is not None`
          - verified to remain exact zero (0.0 diff at step 0!)

    Fails closed (raises `ValueError`) on any unexpected keys, disallowed missing keys,
    inconsistent tap migration dimensions, or non-migrated shape mismatches.
    """
    model_sd = model.state_dict()
    unexpected = sorted(k for k in state_dict.keys() if k not in model_sd)
    if unexpected:
        raise ValueError(f"Unexpected keys in checkpoint state_dict: {unexpected}")

    missing = sorted(k for k in model_sd.keys() if k not in state_dict)
    allowed_new = set()
    if model.target_input_proj is not None:
        allowed_new.add("target_input_proj.weight")
    disallowed_missing = sorted(k for k in missing if k not in allowed_new)
    if disallowed_missing:
        raise ValueError(
            f"Missing required keys in checkpoint state_dict (not allowed for migration): {disallowed_missing}"
        )

    # Validate shapes and plan copies BEFORE mutating any model tensor (atomic fail-closed).
    exact_keys: List[str] = []
    tap_down_mig: Optional[Tuple[int, int]] = None
    tap_up_mig: Optional[Tuple[int, int]] = None

    for key, dst in model_sd.items():
        if key not in state_dict:
            continue
        src = state_dict[key]
        if tuple(src.shape) == tuple(dst.shape):
            exact_keys.append(key)
        elif (
            key == "tap_down.weight"
            and src.ndim == 2
            and dst.ndim == 2
            and src.shape[1] == dst.shape[1]
            and 0 < src.shape[0] < dst.shape[0]
        ):
            tap_down_mig = (int(src.shape[0]), int(dst.shape[0]))
        elif (
            key == "tap_up.weight"
            and src.ndim == 2
            and dst.ndim == 2
            and src.shape[0] == dst.shape[0]
            and 0 < src.shape[1] < dst.shape[1]
        ):
            tap_up_mig = (int(src.shape[1]), int(dst.shape[1]))
        else:
            raise ValueError(
                f"Shape mismatch on non-migrated parameter '{key}': "
                f"ckpt={tuple(src.shape)} vs model={tuple(dst.shape)}"
            )

    if (tap_down_mig is None) != (tap_up_mig is None) or (tap_down_mig != tap_up_mig):
        raise ValueError(
            f"Inconsistent tap_bottleneck migration between tap_down ({tap_down_mig}) and tap_up ({tap_up_mig})"
        )

    # Apply exact copies
    for key in exact_keys:
        dst = model_sd[key]
        src = state_dict[key]
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    # Apply zero-preserving tap_bottleneck growth migration
    migrated: List[Dict[str, object]] = []
    if tap_down_mig is not None:
        old_bn, new_bn = tap_down_mig
        src_down = state_dict["tap_down.weight"]
        dst_down = model.tap_down.weight
        dst_down[:old_bn].copy_(src_down.to(device=dst_down.device, dtype=dst_down.dtype))
        # dst_down[old_bn:] intentionally kept at random init so new rows can learn!

        src_up = state_dict["tap_up.weight"]
        dst_up = model.tap_up.weight
        dst_up[:, :old_bn].copy_(src_up.to(device=dst_up.device, dtype=dst_up.dtype))
        dst_up[:, old_bn:].zero_()

        migrated.append(
            {
                "key": "tap_down.weight",
                "src_shape": tuple(src_down.shape),
                "dst_shape": tuple(dst_down.shape),
                "strategy": f"copy[:{old_bn}], keep[{old_bn}:{new_bn}] random init",
            }
        )
        migrated.append(
            {
                "key": "tap_up.weight",
                "src_shape": tuple(src_up.shape),
                "dst_shape": tuple(dst_up.shape),
                "strategy": f"copy[:, :{old_bn}], zero[:, {old_bn}:{new_bn}]",
            }
        )

    # Ensure newly added target_input_proj.weight is exact zero
    if "target_input_proj.weight" in missing and model.target_input_proj is not None:
        model.target_input_proj.weight.zero_()

    return {
        "loaded_exact_count": len(exact_keys),
        "migrated": migrated,
        "newly_initialized": missing,
    }


if __name__ == "__main__":
    model = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96))
    budget = model.verify_l2_budget_bytes(include_session_lora=False)
    budget_lora = model.verify_l2_budget_bytes(include_session_lora=True)
    model_engram = Ds41Eagle3ResidualDrafter(Eagle3Config(vocab_rank=96, engram_tap_dim=256))
    budget_engram = model_engram.verify_l2_budget_bytes(include_session_lora=False)
    print("=== Ds41Eagle3ResidualDrafter Exact L2 Budget (vocab_rank=96) ===")
    for k, v in budget.items():
        print(f"  {k:30s}: {v:>12,}")
    print(f"  Total decimal MB (base)       : {budget['total_packed_bytes'] / 1e6:.6f} MB")
    print(f"  Total decimal MB (+22KB LoRA) : {budget_lora['total_packed_bytes'] / 1e6:.6f} MB")
    print(
        f"  Total decimal MB (+Engram L15): {budget_engram['total_packed_bytes'] / 1e6:.6f} MB "
        f"({budget_engram['total_packed_bytes']:,} B, +{budget_engram['engram_tap_bytes']:,} B)"
    )

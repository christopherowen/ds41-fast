"""Pack and verify a trained Ds41Eagle3ResidualDrafter into `.ds41_eagle3` binary format.

Packs body + tied vocabulary weights into OCP MXFP4 (E2M1 + block-32 UE8M0,
17 bytes / 32 elements), target tap bottleneck into row-wise INT8 + FP16 scales,
and norms / I/O projections / vocab bias / aux head into IEEE-754 FP16.

Verifies:
  * Exact SHA-256 over packed payload and every tensor entry
  * Packed weight payload == 19,434,496 bytes (19.43 MB) base or 19,608,578 bytes
    (19.61 MB) with Fable #D Engram L15 Tap (engram_tap_dim=256), both < 20.0 MB < 24 MB GB10 L2
    for default vocab_rank=96
  * Full dequantization roundtrip reconstruction error (RMSE, cosine sim, SQNR dB)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from model_eagle3_1214 import (
    Ds41Eagle3ResidualDrafter,
    ENGRAM_L15_POOL_SPEC_VERSION,
    Eagle3Config,
    load_target_embed_tensor,
    pack_mxfp4_bytes,
    quantize_int8_rowwise,
    unpack_mxfp4_bytes,
)

EAGLE3_MAGIC = b"DS41EAG3"
EAGLE3_VERSION = 1
EAGLE3_HEADER_SIZE = 128
EAGLE3_ENTRY_SIZE = 128

# Offline-folded FP16 input embedding sidecar (<out>.inemb.bin, 0 B extra L2 footprint)
INEMB_MAGIC = b"DS41E3IE"
INEMB_VERSION = 1
INEMB_HEADER_SIZE = 64
# Header: magic(8s) + version(I) + vocab_size(I) + vocab_rank(I) + flags(I) + payload_bytes(Q) + payload_sha256(32s) = 64 B
INEMB_HEADER_FMT = "<8sIIIIQ32s"
if struct.calcsize(INEMB_HEADER_FMT) != INEMB_HEADER_SIZE:
    raise RuntimeError(
        f"INEMB_HEADER_FMT size mismatch: {struct.calcsize(INEMB_HEADER_FMT)} != {INEMB_HEADER_SIZE}"
    )

FLAG_HAS_SESSION_LORA = 1 << 0
FLAG_DSPARK_RESIDUAL_CASCADE = 1 << 1
FLAG_HAS_ENGRAM_TAP = 1 << 2

DTYPE_MXFP4_BLK32_UE8M0 = 0
DTYPE_INT8_ROWWISE_FP16SCALE = 1
DTYPE_FP16 = 2

DTYPE_NAMES = {
    DTYPE_MXFP4_BLK32_UE8M0: "MXFP4_BLK32_UE8M0",
    DTYPE_INT8_ROWWISE_FP16SCALE: "INT8_ROW_FP16SCALE",
    DTYPE_FP16: "FP16",
}

# Header: 8s + 12*I + 2*Q + 32s + I(engram_tap_dim) + I(num_passes) + I(engram_pool_spec_version) + 12s = 128 bytes
HEADER_FMT = "<8sIIIIIIIIIIIIQQ32sIII12s"
# Entry: 56s + 2*I + 4*I + 2*Q + 32s = 56 + 8 + 16 + 16 + 32 = 128 bytes
ENTRY_FMT = "<56sIIIIIIQQ32s"
if struct.calcsize(HEADER_FMT) != EAGLE3_HEADER_SIZE:
    raise RuntimeError(
        f"HEADER_FMT size mismatch: {struct.calcsize(HEADER_FMT)} != {EAGLE3_HEADER_SIZE}"
    )
if struct.calcsize(ENTRY_FMT) != EAGLE3_ENTRY_SIZE:
    raise RuntimeError(
        f"ENTRY_FMT size mismatch: {struct.calcsize(ENTRY_FMT)} != {EAGLE3_ENTRY_SIZE}"
    )

KNOWN_FLAGS_MASK = (
    FLAG_HAS_SESSION_LORA | FLAG_DSPARK_RESIDUAL_CASCADE | FLAG_HAS_ENGRAM_TAP
)
DEFAULT_TAP_IN_DIM = 3 * 5120
DEFAULT_LORA_RANK = 8


@dataclass
class PackedTensorSpec:
    name: str
    dtype_id: int
    shape: Tuple[int, ...]
    raw_bytes: bytes
    sha256: bytes


def _expected_packed_nbytes(
    dtype_id: int, shape: Tuple[int, ...], block_size: int = 32
) -> int:
    if not shape or any(int(s) <= 0 for s in shape):
        raise ValueError(f"Invalid tensor shape {shape}")
    numel = int(np.prod(shape))
    if dtype_id == DTYPE_MXFP4_BLK32_UE8M0:
        if int(shape[-1]) % block_size != 0 or numel % block_size != 0:
            raise ValueError(
                f"MXFP4 tensor shape {shape} last dim not divisible by block_size={block_size}"
            )
        return (numel // block_size) * (block_size // 2 + 1)
    if dtype_id == DTYPE_INT8_ROWWISE_FP16SCALE:
        if len(shape) != 2:
            raise ValueError(
                f"INT8 rowwise tensor must be 2D, got shape {shape}"
            )
        return numel + int(shape[0]) * 2
    if dtype_id == DTYPE_FP16:
        return numel * 2
    raise ValueError(f"Unknown dtype_id={dtype_id}")


def _pack_tensor(
    name: str, tensor: torch.Tensor, dtype_id: int, block_size: int = 32
) -> PackedTensorSpec:
    t_cpu = tensor.detach().float().cpu().contiguous()
    if not torch.isfinite(t_cpu).all():
        raise ValueError(f"Cannot export non-finite parameter tensor: {name}")
    shape = tuple(int(s) for s in t_cpu.shape)
    if dtype_id == DTYPE_MXFP4_BLK32_UE8M0:
        nibbles, scales = pack_mxfp4_bytes(t_cpu, block_size=block_size)
        raw = nibbles + scales
    elif dtype_id == DTYPE_INT8_ROWWISE_FP16SCALE:
        _, q_i8, scales_f16 = quantize_int8_rowwise(t_cpu)
        scales_np = scales_f16.numpy().astype("<f2")
        if not np.isfinite(scales_np).all():
            raise ValueError(f"FP16 row scale overflowed to non-finite in tensor: {name}")
        raw = q_i8.numpy().astype(np.int8).tobytes() + scales_np.tobytes()
    elif dtype_id == DTYPE_FP16:
        arr_f16 = t_cpu.numpy().astype("<f2")
        if not np.isfinite(arr_f16).all():
            raise ValueError(f"FP16 conversion overflowed to non-finite in tensor: {name}")
        raw = arr_f16.tobytes()
    else:
        raise ValueError(f"Unknown dtype_id={dtype_id}")

    expected_len = _expected_packed_nbytes(dtype_id, shape, block_size=block_size)
    if len(raw) != expected_len:
        raise ValueError(
            f"Packed byte length mismatch for {name}: {len(raw)} != {expected_len}"
        )
    return PackedTensorSpec(
        name=name,
        dtype_id=dtype_id,
        shape=shape,
        raw_bytes=raw,
        sha256=hashlib.sha256(raw).digest(),
    )


def _unpack_tensor(
    dtype_id: int, shape: Tuple[int, ...], raw: bytes, block_size: int = 32
) -> torch.Tensor:
    expected_len = _expected_packed_nbytes(dtype_id, shape, block_size=block_size)
    if len(raw) != expected_len:
        raise ValueError(
            f"Packed tensor byte length mismatch for dtype={dtype_id}, shape={shape}: "
            f"{len(raw)} != {expected_len}"
        )
    numel = int(np.prod(shape))
    if dtype_id == DTYPE_MXFP4_BLK32_UE8M0:
        nibble_bytes = numel // 2
        out = unpack_mxfp4_bytes(
            raw[:nibble_bytes], raw[nibble_bytes:], shape, block_size=block_size
        )
    elif dtype_id == DTYPE_INT8_ROWWISE_FP16SCALE:
        w_bytes = numel
        q_i8 = np.frombuffer(raw[:w_bytes], dtype=np.int8).reshape(shape).astype(np.float32)
        scales_f16 = np.frombuffer(raw[w_bytes:], dtype="<f2")
        if not np.isfinite(scales_f16).all():
            raise ValueError("Non-finite FP16 row scales in INT8 packed tensor")
        scales = scales_f16.astype(np.float32)
        out = torch.from_numpy((q_i8 * scales[:, None]).copy())
    elif dtype_id == DTYPE_FP16:
        arr_f16 = np.frombuffer(raw, dtype="<f2").reshape(shape)
        if not np.isfinite(arr_f16).all():
            raise ValueError("Non-finite values in FP16 packed tensor")
        out = torch.from_numpy(arr_f16.astype(np.float32).copy())
    else:
        raise ValueError(f"Unknown dtype_id={dtype_id}")

    if not torch.isfinite(out).all():
        raise ValueError(f"Reconstructed tensor contains non-finite values (dtype={dtype_id}, shape={shape})")
    return out


def build_expected_manifest(
    *,
    vocab_size: int,
    vocab_rank: int,
    hidden_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ffn_intermediate: int,
    tap_bottleneck: int,
    aux_features: int,
    engram_tap_dim: int,
    has_session_lora: bool,
    tap_in_dim: int = DEFAULT_TAP_IN_DIM,
    lora_rank: int = DEFAULT_LORA_RANK,
) -> List[Tuple[str, int, Tuple[int, ...]]]:
    """Build exact canonical expected tensor manifest (name, dtype_id, shape) from header."""
    manifest: List[Tuple[str, int, Tuple[int, ...]]] = [
        ("block.q_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (num_q_heads * head_dim, hidden_size)),
        ("block.k_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (num_kv_heads * head_dim, hidden_size)),
        ("block.v_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (num_kv_heads * head_dim, hidden_size)),
        ("block.o_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (hidden_size, num_q_heads * head_dim)),
        ("block.gate_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (ffn_intermediate, hidden_size)),
        ("block.up_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (ffn_intermediate, hidden_size)),
        ("block.down_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (hidden_size, ffn_intermediate)),
        ("vocab_dict", DTYPE_MXFP4_BLK32_UE8M0, (vocab_size, vocab_rank)),
        ("embed_up.weight", DTYPE_FP16, (hidden_size, vocab_rank)),
        ("lm_proj.weight", DTYPE_FP16, (vocab_rank, hidden_size)),
        ("tap_down.weight", DTYPE_INT8_ROWWISE_FP16SCALE, (tap_bottleneck, tap_in_dim)),
        ("tap_up.weight", DTYPE_FP16, (hidden_size, tap_bottleneck)),
        ("rec_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (hidden_size, hidden_size)),
        ("block.attn_norm.weight", DTYPE_FP16, (hidden_size,)),
        ("block.ffn_norm.weight", DTYPE_FP16, (hidden_size,)),
        ("final_norm.weight", DTYPE_FP16, (hidden_size,)),
        ("vocab_bias", DTYPE_FP16, (vocab_size,)),
        ("aux_head.weight", DTYPE_FP16, (aux_features, hidden_size)),
    ]
    if engram_tap_dim > 0:
        manifest.extend(
            [
                ("engram_proj.weight", DTYPE_MXFP4_BLK32_UE8M0, (hidden_size, engram_tap_dim)),
                ("engram_gate", DTYPE_FP16, (1,)),
            ]
        )
    if has_session_lora:
        manifest.extend(
            [
                ("session_lora_A", DTYPE_FP16, (lora_rank, hidden_size)),
                ("session_lora_B", DTYPE_FP16, (vocab_rank, lora_rank)),
            ]
        )
    return manifest


def collect_model_packed_tensors(
    model: Ds41Eagle3ResidualDrafter,
    include_session_lora: bool = False,
) -> List[PackedTensorSpec]:
    """Pack all model weights in deterministic canonical order."""
    bs = model.cfg.mxfp4_block_size
    plan: List[Tuple[str, torch.Tensor, int]] = [
        # Q/K/V/O + SwiGLU FFN (8,878,080 bytes)
        ("block.q_proj.weight", model.block.q_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.k_proj.weight", model.block.k_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.v_proj.weight", model.block.v_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.o_proj.weight", model.block.o_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.gate_proj.weight", model.block.gate_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.up_proj.weight", model.block.up_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        ("block.down_proj.weight", model.block.down_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        # Tied low-rank vocabulary dictionary (6,593,280 bytes at rank 96)
        ("vocab_dict", model.vocab_dict, DTYPE_MXFP4_BLK32_UE8M0),
        # Input/output projections FP16 (491,520 bytes at rank 96)
        ("embed_up.weight", model.embed_up.weight, DTYPE_FP16),
        ("lm_proj.weight", model.lm_proj.weight, DTYPE_FP16),
        # Target 3-tap fusion + scales (2,294,016 bytes)
        ("tap_down.weight", model.tap_down.weight, DTYPE_INT8_ROWWISE_FP16SCALE),
        ("tap_up.weight", model.tap_up.weight, DTYPE_FP16),
        # Recurrent residual projection (870,400 bytes)
        ("rec_proj.weight", model.rec_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
        # Three RMSNorm vectors FP16 (7,680 bytes)
        ("block.attn_norm.weight", model.block.attn_norm.weight, DTYPE_FP16),
        ("block.ffn_norm.weight", model.block.ffn_norm.weight, DTYPE_FP16),
        ("final_norm.weight", model.final_norm.weight, DTYPE_FP16),
        # Vocabulary bias FP16 (258,560 bytes)
        ("vocab_bias", model.vocab_bias, DTYPE_FP16),
        # 16-feature auxiliary head FP16 (40,960 bytes)
        ("aux_head.weight", model.aux_head.weight, DTYPE_FP16),
    ]
    if model.engram_proj is not None and model.engram_gate is not None:
        # Fable #D Engram L15 Tap: engram_proj MXFP4 (174,080 B) + engram_gate FP16 (2 B)
        plan.extend(
            [
                ("engram_proj.weight", model.engram_proj.weight, DTYPE_MXFP4_BLK32_UE8M0),
                ("engram_gate", model.engram_gate, DTYPE_FP16),
            ]
        )
    if include_session_lora:
        plan.extend(
            [
                ("session_lora_A", model.session_lora_A, DTYPE_FP16),
                ("session_lora_B", model.session_lora_B, DTYPE_FP16),
            ]
        )

    return [_pack_tensor(name, tensor, dt, block_size=bs) for name, tensor, dt in plan]


def inemb_sidecar_path(l2_path: str) -> str:
    """Canonical sidecar path for offline-folded FP16 input embedding table."""
    return f"{l2_path}.inemb.bin"


def export_folded_input_embed_sidecar(
    model: Ds41Eagle3ResidualDrafter,
    out_path: str,
    target_embed: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Fold pretrained target input adapter offline and write `<out>.inemb.bin` (64B hdr + FP16 [V, R])."""
    c = model.cfg
    folded_fp16 = model.compute_folded_input_embed_fp16(target_embed=target_embed).detach().cpu().contiguous()
    arr_f16 = folded_fp16.numpy().astype("<f2", copy=False)
    if arr_f16.shape != (c.vocab_size, c.vocab_rank):
        raise ValueError(f"Folded input table shape {arr_f16.shape} != {(c.vocab_size, c.vocab_rank)}")
    if not np.isfinite(arr_f16).all():
        raise ValueError("Folded FP16 input embedding table contains non-finite values")

    raw_payload = arr_f16.tobytes()
    payload_bytes = len(raw_payload)
    expected_bytes = int(c.vocab_size) * int(c.vocab_rank) * 2
    if payload_bytes != expected_bytes:
        raise ValueError(f"Folded input table byte mismatch: {payload_bytes} != {expected_bytes}")

    payload_sha256 = hashlib.sha256(raw_payload).digest()
    hdr_bin = struct.pack(
        INEMB_HEADER_FMT,
        INEMB_MAGIC,
        INEMB_VERSION,
        int(c.vocab_size),
        int(c.vocab_rank),
        0,
        payload_bytes,
        payload_sha256,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr_bin)
        f.write(raw_payload)

    return {
        "out_path": out_path,
        "vocab_size": int(c.vocab_size),
        "vocab_rank": int(c.vocab_rank),
        "payload_bytes": payload_bytes,
        "file_bytes": INEMB_HEADER_SIZE + payload_bytes,
        "payload_sha256": payload_sha256.hex(),
    }


def load_folded_input_embed_sidecar(
    path: str,
    *,
    expected_vocab_size: Optional[int] = None,
    expected_vocab_rank: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Read and strictly verify `<out>.inemb.bin`, returning `(table_fp16, metadata)`."""
    with open(path, "rb") as f:
        raw_file = f.read()
    if len(raw_file) < INEMB_HEADER_SIZE:
        raise ValueError(f"Sidecar file too small ({len(raw_file)} < {INEMB_HEADER_SIZE}): {path}")

    magic, version, vocab_size, vocab_rank, flags, payload_bytes, payload_sha256 = struct.unpack(
        INEMB_HEADER_FMT, raw_file[:INEMB_HEADER_SIZE]
    )
    if magic != INEMB_MAGIC:
        raise ValueError(f"Bad inemb sidecar magic: {magic!r} (expected {INEMB_MAGIC!r})")
    if version != INEMB_VERSION:
        raise ValueError(f"Unsupported inemb sidecar version: {version}")
    if flags != 0:
        raise ValueError(f"Unknown inemb sidecar flags: 0x{flags:x}")
    if vocab_size <= 0 or vocab_rank <= 0 or (vocab_rank % 32 != 0):
        raise ValueError(f"Invalid inemb sidecar dims: vocab=({vocab_size}, {vocab_rank})")
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(f"Sidecar vocab_size ({vocab_size}) != expected ({expected_vocab_size})")
    if expected_vocab_rank is not None and vocab_rank != expected_vocab_rank:
        raise ValueError(f"Sidecar vocab_rank ({vocab_rank}) != expected ({expected_vocab_rank})")

    expected_bytes = int(vocab_size) * int(vocab_rank) * 2
    if payload_bytes != expected_bytes:
        raise ValueError(f"Sidecar payload_bytes ({payload_bytes}) != expected ({expected_bytes})")
    if len(raw_file) != INEMB_HEADER_SIZE + payload_bytes:
        raise ValueError(
            f"Sidecar file length mismatch: {len(raw_file)} != {INEMB_HEADER_SIZE + payload_bytes}"
        )

    payload = raw_file[INEMB_HEADER_SIZE:]
    actual_sha = hashlib.sha256(payload).digest()
    if actual_sha != payload_sha256:
        raise ValueError(
            f"Sidecar payload SHA-256 mismatch: {actual_sha.hex()} != {payload_sha256.hex()}"
        )

    arr_f16 = np.frombuffer(payload, dtype="<f2").reshape(vocab_size, vocab_rank)
    if not np.isfinite(arr_f16).all():
        raise ValueError(f"Sidecar FP16 payload contains non-finite values: {path}")

    table = torch.from_numpy(arr_f16.copy())
    meta: Dict[str, object] = {
        "path": path,
        "vocab_size": int(vocab_size),
        "vocab_rank": int(vocab_rank),
        "payload_bytes": int(payload_bytes),
        "file_bytes": len(raw_file),
        "payload_sha256": actual_sha.hex(),
    }
    return table, meta


def verify_folded_input_embed_sidecar(
    path: str,
    *,
    expected_vocab_size: Optional[int] = None,
    expected_vocab_rank: Optional[int] = None,
    ref_table_fp16: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Verify `<out>.inemb.bin` integrity and optional exact match against reference table."""
    table, meta = load_folded_input_embed_sidecar(
        path,
        expected_vocab_size=expected_vocab_size,
        expected_vocab_rank=expected_vocab_rank,
    )
    if ref_table_fp16 is not None:
        ref = ref_table_fp16.detach().cpu().to(torch.float16)
        if tuple(table.shape) != tuple(ref.shape):
            raise ValueError(f"Sidecar shape {tuple(table.shape)} != ref {tuple(ref.shape)}")
        max_abs_err = float((table.float() - ref.float()).abs().max().item())
        meta["max_abs_err"] = max_abs_err
        meta["bit_exact"] = bool(torch.equal(table, ref))
    return meta


def export_model_to_l2_binary(
    model: Ds41Eagle3ResidualDrafter,
    out_path: str,
    include_session_lora: bool = False,
    target_embed: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Export Ds41Eagle3ResidualDrafter to `.ds41_eagle3` binary (+ optional `.inemb.bin` sidecar)."""
    c = model.cfg
    budget = model.verify_l2_budget_bytes(include_session_lora=include_session_lora)
    specs = collect_model_packed_tensors(model, include_session_lora=include_session_lora)

    payload_bytes = sum(len(s.raw_bytes) for s in specs)
    if payload_bytes != budget["total_packed_bytes"]:
        raise ValueError(
            f"Packed payload mismatch: {payload_bytes} != {budget['total_packed_bytes']}"
        )

    flags = 0
    if include_session_lora:
        flags |= FLAG_HAS_SESSION_LORA
    if c.dspark_residual_cascade:
        flags |= FLAG_DSPARK_RESIDUAL_CASCADE
    if c.engram_tap_dim > 0:
        flags |= FLAG_HAS_ENGRAM_TAP

    data_start = EAGLE3_HEADER_SIZE + len(specs) * EAGLE3_ENTRY_SIZE
    file_bytes = data_start + payload_bytes

    payload_hasher = hashlib.sha256()
    entries_bin = bytearray()
    cur_off = data_start
    for s in specs:
        name_b = s.name.encode("utf-8")
        if len(name_b) > 56:
            raise ValueError(f"Tensor name exceeds 56 bytes: {s.name}")
        sh4 = list(s.shape) + [0] * (4 - len(s.shape))
        entries_bin.extend(
            struct.pack(
                ENTRY_FMT,
                name_b.ljust(56, b"\x00"),
                s.dtype_id,
                len(s.shape),
                sh4[0], sh4[1], sh4[2], sh4[3],
                cur_off,
                len(s.raw_bytes),
                s.sha256,
            )
        )
        payload_hasher.update(s.raw_bytes)
        cur_off += len(s.raw_bytes)

    if c.num_passes not in (1, 2, 3):
        raise ValueError(f"Unsupported num_passes={c.num_passes} (expected 1, 2, or 3)")
    engram_pool_spec_version = ENGRAM_L15_POOL_SPEC_VERSION if c.engram_tap_dim > 0 else 0

    payload_sha256 = payload_hasher.digest()
    header_bin = struct.pack(
        HEADER_FMT,
        EAGLE3_MAGIC,
        EAGLE3_VERSION,
        flags,
        c.vocab_size,
        c.vocab_rank,
        c.hidden_size,
        c.num_q_heads,
        c.num_kv_heads,
        c.head_dim,
        c.ffn_intermediate,
        c.tap_bottleneck,
        c.aux_features,
        len(specs),
        payload_bytes,
        file_bytes,
        payload_sha256,
        c.engram_tap_dim,
        c.num_passes,
        engram_pool_spec_version,
        b"\x00" * 12,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bin)
        f.write(entries_bin)
        for s in specs:
            f.write(s.raw_bytes)

    inemb_manifest: Optional[Dict[str, object]] = None
    if model.target_input_proj is not None:
        te = target_embed if target_embed is not None else model._target_embed
        if te is not None:
            inemb_manifest = export_folded_input_embed_sidecar(
                model, inemb_sidecar_path(out_path), target_embed=te
            )
        elif bool(torch.any(model.target_input_proj.weight != 0).item()):
            raise ValueError(
                "Model has non-zero target_input_proj weights but no target_embed was provided; "
                "pass target_embed / --target-embed-path to fold offline <out>.inemb.bin"
            )

    return {
        "out_path": out_path,
        "payload_bytes": payload_bytes,
        "file_bytes": file_bytes,
        "payload_sha256": payload_sha256.hex(),
        "num_tensors": len(specs),
        "num_passes": int(c.num_passes),
        "tap_bottleneck": int(c.tap_bottleneck),
        "engram_tap_dim": c.engram_tap_dim,
        "engram_pool_spec_version": engram_pool_spec_version,
        "has_engram_tap": c.engram_tap_dim > 0,
        "fits_20mb_target": payload_bytes < 20_000_000,
        "fits_24mb_gb10_l2": payload_bytes < 24_000_000,
        "inemb_sidecar": inemb_manifest,
        "budget": budget,
    }


def verify_exported_l2_binary(
    path: str,
    ref_model: Optional[Ds41Eagle3ResidualDrafter] = None,
) -> Dict[str, object]:
    """Read `.ds41_eagle3`, verify SHA-256 + L2 budget, and compute dequant error."""
    with open(path, "rb") as f:
        raw_file = f.read()

    if len(raw_file) < EAGLE3_HEADER_SIZE:
        raise ValueError("File smaller than header")

    hdr = struct.unpack(HEADER_FMT, raw_file[:EAGLE3_HEADER_SIZE])
    (
        magic, version, flags, vocab_size, vocab_rank, hidden_size,
        num_q_heads, num_kv_heads, head_dim, ffn_intermediate,
        tap_bottleneck, aux_features, num_tensors, payload_bytes,
        file_bytes, payload_sha256, engram_tap_dim, num_passes_raw,
        engram_pool_spec_version, _,
    ) = hdr

    if magic != EAGLE3_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != EAGLE3_VERSION:
        raise ValueError(f"Bad version: {version}")
    if flags & ~KNOWN_FLAGS_MASK:
        raise ValueError(f"Unknown header flags: 0x{flags:x}")

    # Legacy exports wrote 0 in reserved bytes -> interpret 0 as 1 pass for full backward compat
    num_passes = 1 if num_passes_raw == 0 else int(num_passes_raw)
    if num_passes not in (1, 2, 3):
        raise ValueError(f"Unsupported num_passes in header: {num_passes_raw}")

    has_engram = bool(flags & FLAG_HAS_ENGRAM_TAP)
    has_lora = bool(flags & FLAG_HAS_SESSION_LORA)
    if has_engram and engram_tap_dim <= 0:
        raise ValueError(f"FLAG_HAS_ENGRAM_TAP set but engram_tap_dim={engram_tap_dim}")
    if (not has_engram) and engram_tap_dim != 0:
        raise ValueError(f"FLAG_HAS_ENGRAM_TAP clear but engram_tap_dim={engram_tap_dim}")
    if (not has_engram) and engram_pool_spec_version != 0:
        raise ValueError(
            f"Non-zero engram_pool_spec_version={engram_pool_spec_version} without FLAG_HAS_ENGRAM_TAP"
        )
    if has_engram and engram_pool_spec_version not in (0, ENGRAM_L15_POOL_SPEC_VERSION):
        raise ValueError(
            f"Unsupported engram_pool_spec_version={engram_pool_spec_version} "
            f"(expected 0 or {ENGRAM_L15_POOL_SPEC_VERSION})"
        )

    if (
        vocab_size <= 0
        or vocab_rank <= 0
        or vocab_rank % 32 != 0
        or hidden_size <= 0
        or hidden_size % 32 != 0
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or head_dim <= 0
        or num_q_heads * head_dim != hidden_size
        or num_q_heads % num_kv_heads != 0
        or ffn_intermediate <= 0
        or ffn_intermediate % 32 != 0
        or tap_bottleneck <= 0
        or aux_features <= 0
        or (engram_tap_dim > 0 and engram_tap_dim % 32 != 0)
    ):
        raise ValueError(
            f"Invalid architectural dimensions in header: vocab=({vocab_size},{vocab_rank}), "
            f"H={hidden_size}, Q/KV=({num_q_heads},{num_kv_heads}), D={head_dim}, "
            f"FFN={ffn_intermediate}, tap={tap_bottleneck}, aux={aux_features}, engram={engram_tap_dim}"
        )

    if len(raw_file) != file_bytes:
        raise ValueError(f"File length mismatch: {len(raw_file)} != {file_bytes}")

    data_start = EAGLE3_HEADER_SIZE + num_tensors * EAGLE3_ENTRY_SIZE
    if data_start > len(raw_file):
        raise ValueError(
            f"Entry table exceeds file length: data_start={data_start} > file_bytes={len(raw_file)}"
        )
    actual_payload = raw_file[data_start:]
    if len(actual_payload) != payload_bytes:
        raise ValueError(f"Payload length mismatch: {len(actual_payload)} != {payload_bytes}")

    actual_sha = hashlib.sha256(actual_payload).digest()
    if actual_sha != payload_sha256:
        raise ValueError(
            f"Payload SHA-256 mismatch: {actual_sha.hex()} != {payload_sha256.hex()}"
        )

    ref_params: Dict[str, torch.Tensor] = {}
    tap_in_dim = DEFAULT_TAP_IN_DIM
    lora_rank = DEFAULT_LORA_RANK
    if ref_model is not None:
        rc = ref_model.cfg
        if (
            vocab_size != rc.vocab_size
            or vocab_rank != rc.vocab_rank
            or hidden_size != rc.hidden_size
            or num_q_heads != rc.num_q_heads
            or num_kv_heads != rc.num_kv_heads
            or head_dim != rc.head_dim
            or ffn_intermediate != rc.ffn_intermediate
            or tap_bottleneck != rc.tap_bottleneck
            or aux_features != rc.aux_features
            or engram_tap_dim != rc.engram_tap_dim
            or num_passes != rc.num_passes
            or bool(flags & FLAG_DSPARK_RESIDUAL_CASCADE) != bool(rc.dspark_residual_cascade)
        ):
            raise ValueError("Exported binary header metadata does not match ref_model.cfg")
        tap_in_dim = rc.num_target_taps * rc.target_hidden_size
        lora_rank = rc.lora_rank
        ref_params = {k: v.detach().float().cpu() for k, v in ref_model.named_parameters()}

    expected_manifest = build_expected_manifest(
        vocab_size=vocab_size,
        vocab_rank=vocab_rank,
        hidden_size=hidden_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        ffn_intermediate=ffn_intermediate,
        tap_bottleneck=tap_bottleneck,
        aux_features=aux_features,
        engram_tap_dim=engram_tap_dim,
        has_session_lora=has_lora,
        tap_in_dim=tap_in_dim,
        lora_rank=lora_rank,
    )
    if num_tensors != len(expected_manifest):
        raise ValueError(
            f"Tensor count mismatch: header has {num_tensors}, expected {len(expected_manifest)}"
        )
    expected_by_name = {name: (dt, sh) for name, dt, sh in expected_manifest}

    tensor_reports = []
    seen_names: set[str] = set()
    intervals: List[Tuple[int, int, str]] = []
    sq_err_sum = 0.0
    sq_sig_sum = 0.0
    max_abs_err = 0.0

    for i in range(num_tensors):
        e_off = EAGLE3_HEADER_SIZE + i * EAGLE3_ENTRY_SIZE
        (
            name_b, dtype_id, ndim, s0, s1, s2, s3,
            t_off, t_nbytes, t_sha,
        ) = struct.unpack(ENTRY_FMT, raw_file[e_off : e_off + EAGLE3_ENTRY_SIZE])
        try:
            name = name_b.rstrip(b"\x00").decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 tensor name at entry {i}") from exc
        if not name:
            raise ValueError(f"Empty tensor name at entry {i}")
        if name in seen_names:
            raise ValueError(f"Duplicate tensor name in manifest: {name}")
        seen_names.add(name)

        if dtype_id not in DTYPE_NAMES:
            raise ValueError(f"Unknown dtype_id={dtype_id} on tensor {name}")
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Invalid ndim={ndim} on tensor {name}")
        all_dims = (s0, s1, s2, s3)
        if any(d != 0 for d in all_dims[ndim:]):
            raise ValueError(f"Non-zero trailing dims {all_dims[ndim:]} on tensor {name}")
        shape = tuple(int(d) for d in all_dims[:ndim])

        if name not in expected_by_name:
            raise ValueError(f"Unexpected tensor in manifest: {name}")
        exp_dtype, exp_shape = expected_by_name[name]
        if dtype_id != exp_dtype:
            raise ValueError(
                f"Dtype mismatch on {name}: got {dtype_id}, expected {exp_dtype}"
            )
        if shape != exp_shape:
            raise ValueError(
                f"Shape mismatch on {name}: got {shape}, expected {exp_shape}"
            )

        exp_nbytes = _expected_packed_nbytes(dtype_id, shape)
        if t_nbytes != exp_nbytes:
            raise ValueError(
                f"Byte length mismatch on {name}: entry={t_nbytes} != expected={exp_nbytes}"
            )
        if t_off < data_start or t_nbytes <= 0 or t_off + t_nbytes > file_bytes:
            raise ValueError(
                f"Out-of-bounds payload range on {name}: [{t_off}, {t_off + t_nbytes}) "
                f"outside [{data_start}, {file_bytes})"
            )
        intervals.append((t_off, t_off + t_nbytes, name))

        blob = raw_file[t_off : t_off + t_nbytes]
        if hashlib.sha256(blob).digest() != t_sha:
            raise ValueError(f"Per-tensor SHA-256 mismatch on {name}")

        deq = _unpack_tensor(dtype_id, shape, blob)
        rep: Dict[str, object] = {
            "name": name,
            "dtype": DTYPE_NAMES[dtype_id],
            "shape": shape,
            "bytes": t_nbytes,
        }
        if ref_model is not None:
            if name not in ref_params:
                raise ValueError(f"Manifest tensor {name} missing from ref_model")
            ref = ref_params[name]
            if tuple(ref.shape) != shape:
                raise ValueError(f"Ref shape mismatch on {name}: {tuple(ref.shape)} != {shape}")
            if not torch.isfinite(ref).all():
                raise ValueError(f"Reference model parameter {name} contains non-finite values")
            deq_f64 = deq.double().reshape(-1)
            ref_f64 = ref.double().reshape(-1)
            diff = deq_f64 - ref_f64
            rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
            sig_pow = float(torch.sum(ref_f64 * ref_f64).item())
            err_pow = float(torch.sum(diff * diff).item())
            sqnr_db = 10.0 * np.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))
            denom_norm = float(torch.linalg.vector_norm(deq_f64).item() * torch.linalg.vector_norm(ref_f64).item())
            cos = float(torch.dot(deq_f64, ref_f64).item() / max(denom_norm, 1e-12))
            if not (np.isfinite(rmse) and np.isfinite(sqnr_db) and np.isfinite(cos)):
                raise ValueError(f"Non-finite verification metric on tensor {name}")
            sq_err_sum += err_pow
            sq_sig_sum += sig_pow
            max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
            rep.update({"rmse": rmse, "cos": cos, "sqnr_db": float(sqnr_db)})
        tensor_reports.append(rep)

    missing_names = set(expected_by_name.keys()) - seen_names
    if missing_names:
        raise ValueError(f"Missing expected tensors in manifest: {sorted(missing_names)}")

    # Verify exact non-overlapping contiguous payload coverage of [data_start, file_bytes)
    intervals.sort(key=lambda item: item[0])
    cursor = data_start
    for start_off, end_off, t_name in intervals:
        if start_off < cursor:
            raise ValueError(
                f"Overlapping payload range on tensor {t_name}: starts at {start_off} < previous end {cursor}"
            )
        if start_off > cursor:
            raise ValueError(
                f"Uncovered payload gap before tensor {t_name}: [{cursor}, {start_off})"
            )
        cursor = end_off
    if cursor != file_bytes:
        raise ValueError(
            f"Uncovered trailing payload bytes: [{cursor}, {file_bytes})"
        )

    agg_sqnr_db = (
        float(10.0 * np.log10(max(sq_sig_sum, 1e-12) / max(sq_err_sum, 1e-12)))
        if ref_model is not None
        else None
    )

    return {
        "path": path,
        "vocab_size": vocab_size,
        "vocab_rank": vocab_rank,
        "hidden_size": hidden_size,
        "tap_bottleneck": tap_bottleneck,
        "num_passes": num_passes,
        "engram_tap_dim": engram_tap_dim,
        "engram_pool_spec_version": int(engram_pool_spec_version),
        "has_engram_tap": bool(flags & FLAG_HAS_ENGRAM_TAP),
        "num_tensors": num_tensors,
        "payload_bytes": payload_bytes,
        "file_bytes": file_bytes,
        "payload_sha256": payload_sha256.hex(),
        "fits_20mb_target": payload_bytes < 20_000_000,
        "fits_24mb_gb10_l2": payload_bytes < 24_000_000,
        "aggregate_sqnr_db": agg_sqnr_db,
        "max_abs_err": max_abs_err if ref_model is not None else None,
        "tensors": tensor_reports,
    }


def load_model_from_checkpoint(ckpt_path: str) -> Ds41Eagle3ResidualDrafter:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Eagle3Config.from_dict(ckpt["config"])
    model = Ds41Eagle3ResidualDrafter(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Ds41Eagle3ResidualDrafter to L2-resident MXFP4 .ds41_eagle3 binary")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--out", type=str, required=True, help="Output .ds41_eagle3 file path")
    ap.add_argument("--include-session-lora", action="store_true", help="Also pack 22 KB Rank-8 session LoRA weights")
    ap.add_argument(
        "--target-embed-path",
        type=str,
        default="",
        help="Path to frozen target_embed_bf16.pt ([V, 5120] BF16) to fold offline <out>.inemb.bin when target_input_proj is present",
    )
    args = ap.parse_args()

    model = load_model_from_checkpoint(args.checkpoint)
    target_embed = None
    if args.target_embed_path:
        target_embed = load_target_embed_tensor(
            args.target_embed_path,
            vocab_size=model.cfg.vocab_size,
            hidden_size=model.cfg.target_hidden_size,
        )
        model.set_target_embed(target_embed)

    manifest = export_model_to_l2_binary(
        model,
        args.out,
        include_session_lora=args.include_session_lora,
        target_embed=target_embed,
    )
    ver = verify_exported_l2_binary(args.out, ref_model=model)
    inemb_ver = None
    if manifest.get("inemb_sidecar") is not None:
        ref_folded = model.compute_folded_input_embed_fp16(target_embed=target_embed)
        inemb_ver = verify_folded_input_embed_sidecar(
            inemb_sidecar_path(args.out),
            expected_vocab_size=model.cfg.vocab_size,
            expected_vocab_rank=model.cfg.vocab_rank,
            ref_table_fp16=ref_folded,
        )

    print("=== DS4.1 EAGLE-3 L2 MXFP4 Export & Verification ===")
    print(f"  Output file       : {ver['path']}")
    print(f"  Vocab rank        : {ver['vocab_rank']} | tap_bottleneck={ver['tap_bottleneck']}")
    print(f"  Transformer passes: {ver['num_passes']} (0 B extra packed weights)")
    print(f"  Engram L15 tap dim: {ver['engram_tap_dim']} (enabled={ver['has_engram_tap']}, pool_spec=v{ver['engram_pool_spec_version']})")
    print(f"  Packed payload    : {ver['payload_bytes']:,} bytes ({ver['payload_bytes'] / 1e6:.6f} MB)")
    print(f"  Total file size   : {ver['file_bytes']:,} bytes ({ver['file_bytes'] / 1e6:.6f} MB)")
    print(f"  Payload SHA-256   : {ver['payload_sha256']}")
    print(f"  Fits <20 MB gate  : {ver['fits_20mb_target']} (<24 MB GB10 L2: {ver['fits_24mb_gb10_l2']})")
    print(f"  Aggregate SQNR    : {ver['aggregate_sqnr_db']:.2f} dB (max abs err: {ver['max_abs_err']:.5f})")
    if inemb_ver is not None:
        print(
            f"  Folded input table: {inemb_ver['path']} ({inemb_ver['file_bytes']:,} B = "
            f"{inemb_ver['file_bytes'] / 1e6:.2f} MB DRAM sidecar, 0 B L2, "
            f"bit_exact={inemb_ver['bit_exact']}, SHA256={inemb_ver['payload_sha256'][:16]}...)"
        )
    print("  Per-tensor verification:")
    for t in ver["tensors"]:
        print(
            f"    {t['name']:24s} | {t['dtype']:18s} | {t['bytes']:>10,} B | "
            f"SQNR={t['sqnr_db']:6.2f} dB | cos={t['cos']:.6f}"
        )


if __name__ == "__main__":
    main()

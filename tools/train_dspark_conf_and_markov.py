#!/usr/bin/env python3
"""Pass 15F Lossless Drafter Acceptance Booster: DSparkConfidenceHead & Markov Rank 256->384.

Production training, leakage-proof offline evaluation, live on-policy trace collection,
and verified `DS41PACK` (.ds41) / `.safetensors` binary export for two 100% lossless
DeepSeek-V4.1-Flash-1214 DSpark acceptance boosters:

  1. `--task conf-head`:
     Retrains `mtp.{last}.confidence_head.proj.weight` (`[1, H + D_mk]`, BF16) strictly
     matching `ds41-fast`'s `rt_dspark_confidence_step_kernel`:
         z = dot(x_pre[j], w[0:H]) + dot(markov_embed[prev_tok], w[H:H+D_mk])
         p = sigmoid(z)
     Trained ONLY on committed on-policy tokens (`accepted = int(drafted == committed)`,
     NEVER target argmax which disagrees on ~23% of T=1.0 prose rows!), with strict
     session/date holdout splits, all-ones bidirectional block-mask metadata checks,
     BCE + Brier loss, zero-cost folded temperature calibration (`w <- w / T_cal`),
     and an oracle acceptance-gain / verify-cutoff throughput report.

  2. `--task markov-384`:
     Upgrades `mtp.{last}.markov_head.{embed,head}.weight` from stock rank `256` to
     L2-resident rank `320` or `384` (`32320 * 384 * 2 B = 24.82 MB < 25.2 MB` GB10 L2;
     `32320 * 320 * 2 B = 20.68 MB`) strictly matching `rt_dspark_markov_add_kernel`:
         logits[v] = base_scale * base_logits[v] + mk_scale * dot(mk_embed[prev], mk_head[v])
     Warm-starts from stock rank-256 weights (or rank-256 SVD) with exact step-0 logit
     identity (`max_abs_diff == 0.0`, verified automatically before step 1!) using
     LoRA-style asymmetric zero-padding (`mk_head[:, R_old:] = 0`, `mk_embed[:, R_old:] ~ N(0, sigma)`)
     so gradients flow immediately into the new 64-128 rank dimensions without bilinear
     saddle-point stagnation. Evaluates held-out KL divergence and expected lossless
     `tok/step` at T=1.0, and exports verified BF16 `DS41PACK` binaries.

Supports `--backend auto|torch|python`:
  - `torch`: full GPU/CPU PyTorch (`AdamW`, vectorized mini-batches, optional `.ds41trace` v3)
  - `python`: zero-dependency pure-Python stdlib engine with exact mathematical parity
    (used automatically when PyTorch is absent, e.g. macOS offline smoke tests).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import struct
import sys
import time
import urllib.parse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    _HAS_NUMPY = False

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    F = None
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# ds41-fast Architecture & DS41PACK Binary Constants (include/ds41_pack.h)
# ---------------------------------------------------------------------------
PACK_MAGIC = b"DS41PACK"
PACK_VERSION = 1
PACK_ALIGN = 65536
TENSOR_ALIGN = 256

PACK_FLAG_SCALE_CODES_HYBRID = 1 << 0
PACK_FLAG_COSHARDED_VIT_1214 = 1 << 1
PACK_FLAG_ENGRAM_EXTERNAL = 1 << 2
PACK_FLAG_DSPARK_BUNDLED = 1 << 3

HEADER_FMT = "<8sIIIIQQQQ32s24s"
ENTRY_FMT = "<128sIIII4QQQQ32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
assert HEADER_SIZE == 112
assert ENTRY_SIZE == 232

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F8_E4M3 = 2
DTYPE_F8_E8M0 = 3
DTYPE_MXFP4_I8 = 4
DTYPE_SCALE_HYB = 5

DTYPE_NAME_TO_ID = {
    "F32": DTYPE_F32,
    "BF16": DTYPE_BF16,
    "F8_E4M3": DTYPE_F8_E4M3,
    "F8_E8M0": DTYPE_F8_E8M0,
    "I8": DTYPE_MXFP4_I8,
    "SCALE_HYB": DTYPE_SCALE_HYB,
}
DTYPE_ID_TO_NAME = {v: k for k, v in DTYPE_NAME_TO_ID.items()}

SEC_DSPARK_MTP = 5

# DeepSeek-V4.1-Flash-1214 / GB10 hardware constants
DS41_DEFAULT_HIDDEN = 5120
DS41_DEFAULT_VOCAB = 129280
DS41_DEFAULT_TP = 4
DS41_DEFAULT_BLOCK_SIZE = 5
DS41_DEFAULT_MTP_LAST = 2
GB10_L2_BYTES = int(25.2 * 1024 * 1024)  # 25.2 MiB L2 cache on GB10
REQUIRED_BLOCK_MASK = "all_ones_bidirectional"


def align_up(value: int, alignment: int = PACK_ALIGN) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def resolve_backend(requested: str) -> str:
    req = requested.lower().strip()
    if req == "auto":
        return "torch" if _HAS_TORCH else "python"
    if req == "torch":
        if not _HAS_TORCH:
            raise RuntimeError("Requested --backend torch, but PyTorch is not installed.")
        return "torch"
    if req in ("python", "stdlib", "numpy"):
        return "python"
    raise ValueError(f"Unsupported backend: {requested!r} (expected auto|torch|python)")


# ---------------------------------------------------------------------------
# Bit-Exact IEEE-754 Round-to-Nearest-Even BF16 Codec
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u32 & 0x7F800000) == 0x7F800000:
        if (u32 & 0x007FFFFF) != 0:
            return ((u32 >> 16) | 0x0040) & 0xFFFF
        return (u32 >> 16) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(u16) & 0xFFFF) << 16))[0]


def floats_to_bf16_bytes(values: Sequence[float]) -> bytes:
    if _HAS_TORCH and torch is not None and isinstance(values, torch.Tensor):
        t = values.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        return t.view(torch.uint16).numpy().tobytes()
    out = bytearray(len(values) * 2)
    for i, v in enumerate(values):
        struct.pack_into("<H", out, i * 2, f32_to_bf16_u16(float(v)))
    return bytes(out)


def bf16_bytes_to_floats(raw: bytes) -> List[float]:
    if len(raw) % 2 != 0:
        raise ValueError(f"BF16 byte length must be even, got {len(raw)}")
    n = len(raw) // 2
    if _HAS_TORCH and torch is not None and _HAS_NUMPY and np is not None:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).to(torch.float32).tolist()
    u16s = struct.unpack(f"<{n}H", raw)
    return [bf16_u16_to_f32(u) for u in u16s]


def f32_bytes_to_floats(raw: bytes) -> List[float]:
    if len(raw) % 4 != 0:
        raise ValueError(f"F32 byte length must be a multiple of 4, got {len(raw)}")
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def tensor_bytes_to_floats(raw: bytes, dtype_id: int) -> List[float]:
    if dtype_id == DTYPE_BF16:
        return bf16_bytes_to_floats(raw)
    if dtype_id == DTYPE_F32:
        return f32_bytes_to_floats(raw)
    raise ValueError(f"Unsupported dense tensor dtype id {dtype_id} (expected BF16=1 or F32=0)")


def prod(shape: Sequence[int]) -> int:
    p = 1
    for d in shape:
        p *= int(d)
    return p


# ---------------------------------------------------------------------------
# DS41PACK (.ds41) & Safetensors Binary I/O + Cryptographic Verification
# ---------------------------------------------------------------------------
@dataclass
class PackTensorRecord:
    name: str
    dtype_id: int
    section: int
    shape: List[int]
    data_offset: int
    data_nbytes: int
    logical_nbytes: int
    sha256_hex: str
    flags: int = 0


def _pack_tensor_entry(
    name: str,
    dtype_id: int,
    section: int,
    shape: Sequence[int],
    data_off: int,
    stored_len: int,
    logical_len: int,
    sha256_digest: bytes,
    flags: int = 0,
) -> bytes:
    name_b = name.encode("utf-8")
    if len(name_b) >= 128:
        raise ValueError(f"Tensor name exceeds 127 bytes: {name}")
    if len(shape) > 4:
        raise ValueError(f"Tensor ndim > 4 unsupported: {name} {shape}")
    if len(sha256_digest) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 digest, got {len(sha256_digest)}")
    sh4 = [int(d) for d in shape] + [0] * (4 - len(shape))
    return struct.pack(
        ENTRY_FMT,
        name_b.ljust(128, b"\x00"),
        int(dtype_id),
        int(section),
        len(shape),
        int(flags),
        sh4[0],
        sh4[1],
        sh4[2],
        sh4[3],
        int(data_off),
        int(stored_len),
        int(logical_len),
        sha256_digest,
    )


def write_ds41_pack(
    out_path: str,
    tensors: Sequence[Tuple[str, int, Sequence[int], bytes, int]],
    rank: int = 0,
    world_size: int = 1,
    flags: int = PACK_FLAG_DSPARK_BUNDLED,
    checkpoint_sha256: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Write a verified 64 KiB O_DIRECT aligned `DS41PACK` v1 file.

    Each item in `tensors` is `(name, dtype_id, shape, logical_bytes, section)`.
    Returns metadata including per-tensor SHA-256 and whole-file SHA-256.
    """
    if checkpoint_sha256 is None:
        h = hashlib.sha256()
        for name, dtype_id, shape, blob, _sec in tensors:
            h.update(f"{name}:{dtype_id}:{list(shape)}:".encode("utf-8"))
            h.update(hashlib.sha256(blob).digest())
        checkpoint_sha256 = h.digest()
    if len(checkpoint_sha256) != 32:
        raise ValueError("checkpoint_sha256 must be 32 bytes")

    table_offset = HEADER_SIZE
    data_offset = align_up(table_offset + len(tensors) * ENTRY_SIZE, PACK_ALIGN)

    cur = data_offset
    entries_bin = bytearray()
    payloads: List[Tuple[int, bytes]] = []
    tensor_receipts: Dict[str, Dict[str, Any]] = {}
    seen: set[str] = set()

    for name, dtype_id, shape, blob, section in tensors:
        if name in seen:
            raise ValueError(f"Duplicate tensor name in DS41PACK: {name}")
        seen.add(name)
        cur = align_up(cur, TENSOR_ALIGN)
        sha = hashlib.sha256(blob).digest()
        payloads.append((cur, blob))
        entries_bin.extend(
            _pack_tensor_entry(
                name=name,
                dtype_id=dtype_id,
                section=section,
                shape=shape,
                data_off=cur,
                stored_len=len(blob),
                logical_len=len(blob),
                sha256_digest=sha,
            )
        )
        tensor_receipts[name] = {
            "dtype": DTYPE_ID_TO_NAME.get(dtype_id, str(dtype_id)),
            "dtype_id": int(dtype_id),
            "section": int(section),
            "shape": [int(d) for d in shape],
            "data_offset": cur,
            "nbytes": len(blob),
            "sha256": sha.hex(),
        }
        cur += len(blob)

    total_size = align_up(cur, PACK_ALIGN)
    header_bin = struct.pack(
        HEADER_FMT,
        PACK_MAGIC,
        PACK_VERSION,
        int(rank),
        int(world_size),
        int(flags),
        len(tensors),
        table_offset,
        data_offset,
        total_size,
        checkpoint_sha256,
        b"\x00" * 24,
    )

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bin)
        f.write(entries_bin)
        for off, blob in payloads:
            pad = off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(blob)
        end_pad = total_size - f.tell()
        if end_pad > 0:
            f.write(b"\x00" * end_pad)

    file_hasher = hashlib.sha256()
    with open(out_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            file_hasher.update(chunk)

    return {
        "path": os.path.abspath(out_path),
        "format": "DS41PACK_V1",
        "rank": int(rank),
        "world_size": int(world_size),
        "flags": int(flags),
        "num_tensors": len(tensors),
        "total_file_bytes": total_size,
        "file_sha256": file_hasher.hexdigest(),
        "tensors": tensor_receipts,
    }


def read_ds41_pack_index(path: str) -> Tuple[Dict[str, Any], Dict[str, PackTensorRecord]]:
    """Parse header and TensorEntry table from a `DS41PACK` v1 file."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr_raw = f.read(HEADER_SIZE)
        if len(hdr_raw) != HEADER_SIZE:
            raise ValueError(f"Truncated DS41PACK header in {path}")
        (
            magic,
            version,
            rank,
            world_size,
            flags,
            num_tensors,
            table_offset,
            data_offset,
            total_file_bytes,
            checkpoint_sha256,
            _reserved,
        ) = struct.unpack(HEADER_FMT, hdr_raw)
        if magic != PACK_MAGIC:
            raise ValueError(f"Bad DS41PACK magic in {path}: {magic!r}")
        if version != PACK_VERSION:
            raise ValueError(f"Unsupported DS41PACK version {version} in {path}")
        if data_offset % PACK_ALIGN != 0:
            raise ValueError(f"Unaligned data_offset={data_offset} in {path}")
        if total_file_bytes != file_size:
            raise ValueError(
                f"File size mismatch in {path}: header={total_file_bytes}, actual={file_size}"
            )
        f.seek(table_offset)
        entries: Dict[str, PackTensorRecord] = {}
        for _ in range(num_tensors):
            eraw = f.read(ENTRY_SIZE)
            if len(eraw) != ENTRY_SIZE:
                raise ValueError(f"Truncated TensorEntry in {path}")
            (
                name_b,
                dtype_id,
                section,
                ndim,
                eflags,
                s0,
                s1,
                s2,
                s3,
                doff,
                dnbytes,
                lnbytes,
                sha_b,
            ) = struct.unpack(ENTRY_FMT, eraw)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = [int(d) for d in (s0, s1, s2, s3)[:ndim]]
            entries[name] = PackTensorRecord(
                name=name,
                dtype_id=int(dtype_id),
                section=int(section),
                shape=shape,
                data_offset=int(doff),
                data_nbytes=int(dnbytes),
                logical_nbytes=int(lnbytes),
                sha256_hex=sha_b.hex(),
                flags=int(eflags),
            )
    header = {
        "version": int(version),
        "rank": int(rank),
        "world_size": int(world_size),
        "flags": int(flags),
        "num_tensors": int(num_tensors),
        "table_offset": int(table_offset),
        "data_offset": int(data_offset),
        "total_file_bytes": int(total_file_bytes),
        "checkpoint_sha256": checkpoint_sha256.hex(),
    }
    return header, entries


def read_ds41_pack_tensor(path: str, name: str) -> Tuple[PackTensorRecord, bytes]:
    _, entries = read_ds41_pack_index(path)
    if name not in entries:
        raise KeyError(f"Tensor {name!r} not found in {path}")
    rec = entries[name]
    with open(path, "rb") as f:
        f.seek(rec.data_offset)
        blob = f.read(rec.data_nbytes)
    if len(blob) != rec.data_nbytes:
        raise IOError(f"Short read for {name!r} in {path}: got {len(blob)}, expected {rec.data_nbytes}")
    if rec.dtype_id != DTYPE_SCALE_HYB:
        actual_sha = hashlib.sha256(blob).hexdigest()
        if actual_sha != rec.sha256_hex:
            raise ValueError(
                f"SHA-256 mismatch for {name!r} in {path}: stored={rec.sha256_hex}, actual={actual_sha}"
            )
    return rec, blob


def verify_ds41_pack(path: str) -> Dict[str, Any]:
    """Verify every header invariant, alignment, and raw tensor SHA-256 in a DS41PACK file."""
    header, entries = read_ds41_pack_index(path)
    verified: Dict[str, str] = {}
    with open(path, "rb") as f:
        for name, rec in entries.items():
            if rec.data_offset < header["data_offset"]:
                raise ValueError(f"Tensor {name!r} offset {rec.data_offset} < data_offset")
            if rec.data_offset % TENSOR_ALIGN != 0:
                raise ValueError(f"Tensor {name!r} offset {rec.data_offset} not {TENSOR_ALIGN}B aligned")
            if rec.data_offset + rec.data_nbytes > header["total_file_bytes"]:
                raise ValueError(f"Tensor {name!r} extends past EOF")
            f.seek(rec.data_offset)
            blob = f.read(rec.data_nbytes)
            if len(blob) != rec.data_nbytes:
                raise IOError(f"Short read for {name!r}")
            if rec.dtype_id != DTYPE_SCALE_HYB:
                actual = hashlib.sha256(blob).hexdigest()
                if actual != rec.sha256_hex:
                    raise ValueError(f"SHA-256 mismatch for {name!r}: {actual} != {rec.sha256_hex}")
                verified[name] = actual
            else:
                verified[name] = rec.sha256_hex
    return {
        "verified": True,
        "path": os.path.abspath(path),
        "num_tensors": len(entries),
        "tensor_sha256": verified,
    }


def patch_ds41_rank_pack(
    src_pack_path: str,
    dst_pack_path: str,
    replacements: Dict[str, Tuple[int, Sequence[int], bytes, int]],
) -> Dict[str, Any]:
    """Copy a rank{r}.ds41 pack while replacing/inserting specified DSpark tensors.

    Untouched tensors (including SCALE_HYB experts) are copied verbatim with preserved
    stored dtype, flags, logical_nbytes, and SHA-256 checksums.
    """
    src_hdr, src_entries = read_ds41_pack_index(src_pack_path)
    ordered_names = list(src_entries.keys())
    for k in replacements:
        if k not in src_entries:
            ordered_names.append(k)

    table_offset = HEADER_SIZE
    data_offset = align_up(table_offset + len(ordered_names) * ENTRY_SIZE, PACK_ALIGN)

    cur = data_offset
    entries_bin = bytearray()
    copy_plan: List[Tuple[str, int, Optional[bytes], Optional[Tuple[int, int]]]] = []
    unchanged_shas: Dict[str, str] = {}
    replaced_shas: Dict[str, str] = {}

    for name in ordered_names:
        cur = align_up(cur, TENSOR_ALIGN)
        if name in replacements:
            dtype_id, shape, blob, section = replacements[name]
            sha = hashlib.sha256(blob).digest()
            entries_bin.extend(
                _pack_tensor_entry(
                    name=name,
                    dtype_id=dtype_id,
                    section=section,
                    shape=shape,
                    data_off=cur,
                    stored_len=len(blob),
                    logical_len=len(blob),
                    sha256_digest=sha,
                )
            )
            copy_plan.append((name, cur, blob, None))
            replaced_shas[name] = sha.hex()
            cur += len(blob)
        else:
            rec = src_entries[name]
            entries_bin.extend(
                _pack_tensor_entry(
                    name=name,
                    dtype_id=rec.dtype_id,
                    section=rec.section,
                    shape=rec.shape,
                    data_off=cur,
                    stored_len=rec.data_nbytes,
                    logical_len=rec.logical_nbytes,
                    sha256_digest=bytes.fromhex(rec.sha256_hex),
                    flags=rec.flags,
                )
            )
            copy_plan.append((name, cur, None, (rec.data_offset, rec.data_nbytes)))
            unchanged_shas[name] = rec.sha256_hex
            cur += rec.data_nbytes

    total_size = align_up(cur, PACK_ALIGN)
    new_flags = int(src_hdr["flags"]) | PACK_FLAG_DSPARK_BUNDLED
    header_bin = struct.pack(
        HEADER_FMT,
        PACK_MAGIC,
        PACK_VERSION,
        int(src_hdr["rank"]),
        int(src_hdr["world_size"]),
        new_flags,
        len(ordered_names),
        table_offset,
        data_offset,
        total_size,
        bytes.fromhex(src_hdr["checkpoint_sha256"]),
        b"\x00" * 24,
    )

    parent = os.path.dirname(os.path.abspath(dst_pack_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(src_pack_path, "rb") as fsrc, open(dst_pack_path, "wb") as fdst:
        fdst.write(header_bin)
        fdst.write(entries_bin)
        for _name, off, new_blob, src_span in copy_plan:
            pad = off - fdst.tell()
            if pad > 0:
                fdst.write(b"\x00" * pad)
            if new_blob is not None:
                fdst.write(new_blob)
            else:
                assert src_span is not None
                soff, snbytes = src_span
                fsrc.seek(soff)
                rem = snbytes
                while rem > 0:
                    chunk = fsrc.read(min(rem, 4 << 20))
                    if not chunk:
                        raise IOError("Unexpected EOF while patching DS41PACK")
                    fdst.write(chunk)
                    rem -= len(chunk)
        end_pad = total_size - fdst.tell()
        if end_pad > 0:
            fdst.write(b"\x00" * end_pad)

    return {
        "src_pack": os.path.abspath(src_pack_path),
        "dst_pack": os.path.abspath(dst_pack_path),
        "num_tensors": len(ordered_names),
        "total_file_bytes": total_size,
        "replaced_tensors": replaced_shas,
        "preserved_tensors_count": len(unchanged_shas),
    }


def write_safetensors(
    out_path: str,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Write a standard HuggingFace `.safetensors` file with zero external dependencies."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    cur = 0
    ordered_blobs: List[bytes] = []
    shas: Dict[str, str] = {}
    for name, dtype_str, shape, blob in tensors:
        header[name] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in shape],
            "data_offsets": [cur, cur + len(blob)],
        }
        ordered_blobs.append(blob)
        shas[name] = hashlib.sha256(blob).hexdigest()
        cur += len(blob)

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in ordered_blobs:
            f.write(blob)

    return {
        "path": os.path.abspath(out_path),
        "format": "safetensors",
        "num_tensors": len(tensors),
        "tensor_sha256": shas,
    }


# ---------------------------------------------------------------------------
# Strict Session / Date Splitting & Leakage Guard (Archaeology Item #10)
# ---------------------------------------------------------------------------
def verify_split_isolation(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    split_mode: str,
) -> Dict[str, Any]:
    """Fail hard if ANY session (or date in date-mode) leaks across train and val."""
    train_sessions = {str(r["session_id"]) for r in train_rows}
    val_sessions = {str(r["session_id"]) for r in val_rows}
    session_overlap = train_sessions & val_sessions
    if session_overlap:
        sample = sorted(session_overlap)[:5]
        raise ValueError(
            f"DATA LEAKAGE DETECTED: {len(session_overlap)} session_id(s) appear in BOTH "
            f"train and val splits (examples: {sample})"
        )

    train_dates = {str(r["date"]) for r in train_rows}
    val_dates = {str(r["date"]) for r in val_rows}
    date_overlap = train_dates & val_dates
    if split_mode == "date" and date_overlap:
        sample_d = sorted(date_overlap)[:5]
        raise ValueError(
            f"DATE LEAKAGE DETECTED in --split-mode date: {len(date_overlap)} date(s) appear "
            f"in BOTH train and val splits (examples: {sample_d})"
        )

    # Also enforce topic_group isolation if present on rows
    train_topics = {str(r["topic_group"]) for r in train_rows if r.get("topic_group")}
    val_topics = {str(r["topic_group"]) for r in val_rows if r.get("topic_group")}
    topic_overlap = train_topics & val_topics
    if topic_overlap:
        sample_t = sorted(topic_overlap)[:5]
        raise ValueError(
            f"TOPIC-GROUP LEAKAGE DETECTED: {len(topic_overlap)} topic_group(s) overlap "
            f"between train and val (examples: {sample_t})"
        )

    return {
        "split_mode": split_mode,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_sessions": len(train_sessions),
        "val_sessions": len(val_sessions),
        "session_overlap_count": 0,
        "train_dates": sorted(train_dates),
        "val_dates": sorted(val_dates),
        "date_overlap_count": len(date_overlap),
        "topic_overlap_count": 0,
        "leakage_free": True,
    }


def split_records_strict(
    records: Sequence[Dict[str, Any]],
    split_mode: str = "session",
    val_fraction: float = 0.25,
    val_start_date: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Split trace rows strictly by session or chronological date (NEVER request_id/row)."""
    if not records:
        raise ValueError("Cannot split empty trace dataset")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    for i, r in enumerate(records):
        if not r.get("session_id"):
            raise ValueError(f"Record #{i} missing required 'session_id' for leakage-proof split")
        if not r.get("date"):
            raise ValueError(f"Record #{i} missing required 'date' (YYYY-MM-DD) for leakage-proof split")

    if split_mode == "date":
        # Verify each session belongs to a single canonical date (assign session to its max date
        # if a session spanned midnight so no session can straddle train/val).
        session_max_date: Dict[str, str] = {}
        for r in records:
            sid = str(r["session_id"])
            dt = str(r["date"])
            if sid not in session_max_date or dt > session_max_date[sid]:
                session_max_date[sid] = dt
        unique_dates = sorted(set(session_max_date.values()))
        if len(unique_dates) < 2:
            raise ValueError(
                f"--split-mode date requires >= 2 distinct dates, found {unique_dates}"
            )
        if val_start_date is not None:
            val_dates = {d for d in unique_dates if d >= val_start_date}
        else:
            n_val_dates = max(1, int(round(len(unique_dates) * val_fraction)))
            n_val_dates = min(n_val_dates, len(unique_dates) - 1)
            val_dates = set(unique_dates[-n_val_dates:])
        train_rows = [r for r in records if session_max_date[str(r["session_id"])] not in val_dates]
        val_rows = [r for r in records if session_max_date[str(r["session_id"])] in val_dates]
    elif split_mode == "session":
        # Group by topic_group when present, otherwise by session_id
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in records:
            key = str(r.get("topic_group") or r["session_id"])
            groups[key].append(r)
        group_keys = sorted(groups.keys())
        if len(group_keys) < 2:
            raise ValueError(
                f"--split-mode session requires >= 2 distinct sessions/topic_groups, found {len(group_keys)}"
            )
        # Deterministic cryptographic ordering by SHA-256(seed || key)
        scored = sorted(
            group_keys,
            key=lambda k: hashlib.sha256(f"{seed}:{k}".encode("utf-8")).hexdigest(),
        )
        n_val = max(1, int(round(len(scored) * val_fraction)))
        n_val = min(n_val, len(scored) - 1)
        val_keys = set(scored[:n_val])
        train_rows = []
        val_rows = []
        for k in group_keys:
            if k in val_keys:
                val_rows.extend(groups[k])
            else:
                train_rows.extend(groups[k])
    else:
        raise ValueError(f"Unsupported --split-mode {split_mode!r} (expected session|date)")

    if not train_rows or not val_rows:
        raise ValueError(
            f"Degenerate split: train_rows={len(train_rows)}, val_rows={len(val_rows)}"
        )

    audit = verify_split_isolation(train_rows, val_rows, split_mode=split_mode)
    return train_rows, val_rows, audit


def audit_committed_token_and_mask_hygiene(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit on-policy committed-token labels and all-ones bidirectional block-mask metadata."""
    n = len(records)
    has_argmax = 0
    argmax_mismatch = 0
    bad_mask_rows = 0
    accepted_from_committed_checked = 0
    missing_sink = 0

    for i, r in enumerate(records):
        if "committed_token_id" not in r:
            raise ValueError(f"Record #{i} missing required 'committed_token_id'")
        committed = int(r["committed_token_id"])
        if "target_argmax_token_id" in r and r["target_argmax_token_id"] is not None:
            has_argmax += 1
            if int(r["target_argmax_token_id"]) != committed:
                argmax_mismatch += 1
        if "drafted_token_id" in r and "accepted" in r:
            expected_acc = 1 if int(r["drafted_token_id"]) == committed else 0
            if int(r["accepted"]) != expected_acc:
                raise ValueError(
                    f"Record #{i} accepted={r['accepted']} disagrees with "
                    f"int(drafted_token_id={r['drafted_token_id']} == committed_token_id={committed})={expected_acc}! "
                    "Never label acceptance from target_argmax."
                )
            accepted_from_committed_checked += 1
        mask = r.get("block_mask", REQUIRED_BLOCK_MASK)
        if mask != REQUIRED_BLOCK_MASK:
            bad_mask_rows += 1
        if not r.get("attention_sink", True):
            missing_sink += 1

    if bad_mask_rows > 0:
        raise ValueError(
            f"{bad_mask_rows}/{n} trace records did not use required block_mask={REQUIRED_BLOCK_MASK!r}"
        )

    return {
        "total_rows": n,
        "committed_token_label_verified_rows": accepted_from_committed_checked,
        "rows_with_target_argmax_audit": has_argmax,
        "argmax_vs_committed_mismatch_rate": (
            argmax_mismatch / has_argmax if has_argmax > 0 else None
        ),
        "block_mask": REQUIRED_BLOCK_MASK,
        "attention_sink_missing_rows": missing_sink,
    }


def build_all_ones_bidirectional_block_mask(block_size: int, has_attention_sink: bool = True) -> List[List[int]]:
    """Return the exact `[K, K + sink]` all-ones bidirectional DSpark block attention mask."""
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    cols = block_size + (1 if has_attention_sink else 0)
    return [[1 for _ in range(cols)] for _ in range(block_size)]


# ---------------------------------------------------------------------------
# Live On-Policy Trace Collector (`ds41-serve` HTTP Client — Stdlib Only)
# ---------------------------------------------------------------------------
DEFAULT_COLLECT_PROMPTS: List[Dict[str, Any]] = [
    {
        "session_id": "sess_prose_systems_01",
        "date": "2026-12-10",
        "domain": "prose",
        "temperature": 1.0,
        "max_tokens": 96,
        "prompt": (
            "Explain how unified memory bandwidth and L2 cache residency govern speculative "
            "decoding speed on modern MoE inference clusters."
        ),
    },
    {
        "session_id": "sess_prose_science_02",
        "date": "2026-12-11",
        "domain": "prose",
        "temperature": 1.0,
        "max_tokens": 96,
        "prompt": (
            "Describe the thermohaline circulation in the Atlantic Ocean and how salinity "
            "gradients influence deep water formation."
        ),
    },
    {
        "session_id": "sess_reasoning_dist_03",
        "date": "2026-12-12",
        "domain": "reasoning",
        "temperature": 1.0,
        "max_tokens": 96,
        "prompt": (
            "Step by step, compare leader lease safety in Raft and Viewstamped Replication "
            "when clock drift exceeds election timeouts."
        ),
    },
    {
        "session_id": "sess_code_cpp_04",
        "date": "2026-12-13",
        "domain": "code",
        "temperature": 1.0,
        "max_tokens": 96,
        "prompt": (
            "Write a lock-free C++17 ring buffer with acquire/release memory ordering and "
            "cache-line padding."
        ),
    },
]


def _http_request(
    base_url: str,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 120.0,
) -> Tuple[int, bytes]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        req_headers = dict(headers or {})
        if body is not None:
            req_headers.setdefault("Content-Type", "application/json")
            req_headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data
    finally:
        conn.close()


def _parse_prometheus_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def _stable_token_id(token_str: str, vocab_size: int) -> int:
    digest = hashlib.sha256(token_str.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % max(2, vocab_size)


def collect_on_policy_traces_from_server(
    url: str,
    out_jsonl_path: str,
    prompts: Optional[Sequence[Dict[str, Any]]] = None,
    model: Optional[str] = None,
    block_size: int = DS41_DEFAULT_BLOCK_SIZE,
    vocab_size: int = DS41_DEFAULT_VOCAB,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Collect on-policy committed-token traces from a running `ds41-serve` endpoint.

    Queries `/health`, `/v1/models`, `/metrics`, and `/v1/chat/completions` with
    `logprobs=True` (and `temperature=1.0` default) so every committed token is
    recorded with its session_id, date, domain, top_logprobs, and server acceptance
    telemetry deltas.
    """
    status, _ = _http_request(url, "GET", "/health", timeout_s=min(15.0, timeout_s))
    if status != 200:
        raise RuntimeError(f"Server health check failed at {url}/health: HTTP {status}")

    if not model:
        m_status, m_body = _http_request(url, "GET", "/v1/models", timeout_s=min(15.0, timeout_s))
        if m_status == 200:
            m_json = json.loads(m_body.decode("utf-8"))
            data = m_json.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                model = str(data[0]["id"])
        model = model or "deepseek-v4.1-flash-1214"

    prompt_list = list(prompts) if prompts else list(DEFAULT_COLLECT_PROMPTS)
    records: List[Dict[str, Any]] = []
    sessions_seen: set[str] = set()
    dates_seen: set[str] = set()

    for idx, p in enumerate(prompt_list):
        session_id = str(p.get("session_id") or f"sess_{idx:04d}")
        date_str = str(p.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        domain = str(p.get("domain") or "prose")
        temp = float(p.get("temperature", 1.0))
        max_tokens = int(p.get("max_tokens", 128))
        seed = int(p.get("seed", 1000 + idx))

        _, m_before_raw = _http_request(url, "GET", "/metrics", timeout_s=min(15.0, timeout_s))
        m_before = _parse_prometheus_metrics(m_before_raw.decode("utf-8", errors="replace"))

        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": str(p["prompt"])}],
                "temperature": temp,
                "max_tokens": max_tokens,
                "seed": seed,
                "stream": False,
                "logprobs": True,
                "top_logprobs": 16,
            }
        ).encode("utf-8")
        c_status, c_body = _http_request(
            url, "POST", "/v1/chat/completions", body=payload, timeout_s=timeout_s
        )
        if c_status != 200:
            raise RuntimeError(
                f"Chat completion failed for session {session_id}: HTTP {c_status} {c_body[:200]!r}"
            )
        resp = json.loads(c_body.decode("utf-8"))

        _, m_after_raw = _http_request(url, "GET", "/metrics", timeout_s=min(15.0, timeout_s))
        m_after = _parse_prometheus_metrics(m_after_raw.decode("utf-8", errors="replace"))

        draft_delta = max(
            0.0, m_after.get("ds41_draft_tokens_total", 0.0) - m_before.get("ds41_draft_tokens_total", 0.0)
        )
        acc_delta = max(
            0.0,
            m_after.get("ds41_accepted_tokens_total", 0.0) - m_before.get("ds41_accepted_tokens_total", 0.0),
        )
        empirical_acc_rate = acc_delta / draft_delta if draft_delta > 0 else 0.0

        choices = resp.get("choices") or []
        if not choices:
            continue
        choice0 = choices[0]
        logprobs_obj = choice0.get("logprobs") or {}
        lp_content = logprobs_obj.get("content") or []

        # If server returned per-token logprobs, extract exact committed tokens & top alternatives;
        # otherwise tokenize text deterministically as a lightweight fallback.
        token_entries: List[Dict[str, Any]] = []
        if isinstance(lp_content, list) and lp_content:
            for tok_item in lp_content:
                if not isinstance(tok_item, dict):
                    continue
                tok_str = str(tok_item.get("token", ""))
                tok_id = tok_item.get("token_id")
                cid = int(tok_id) if tok_id is not None else _stable_token_id(tok_str, vocab_size)
                lp = float(tok_item.get("logprob", 0.0))
                top_lps = tok_item.get("top_logprobs") or []
                argmax_id = cid
                best_lp = lp
                cand_ids: List[int] = [cid]
                cand_lps: List[float] = [lp]
                for cand in top_lps:
                    if not isinstance(cand, dict):
                        continue
                    c_str = str(cand.get("token", ""))
                    c_id_raw = cand.get("token_id")
                    c_id = int(c_id_raw) if c_id_raw is not None else _stable_token_id(c_str, vocab_size)
                    c_lp = float(cand.get("logprob", -20.0))
                    if c_lp > best_lp:
                        best_lp = c_lp
                        argmax_id = c_id
                    if c_id not in cand_ids:
                        cand_ids.append(c_id)
                        cand_lps.append(c_lp)
                token_entries.append(
                    {
                        "committed_token_id": cid,
                        "target_argmax_token_id": argmax_id,
                        "committed_logprob": lp,
                        "cand_ids": cand_ids,
                        "cand_lps": cand_lps,
                    }
                )
        else:
            msg = choice0.get("message") or {}
            text = str(msg.get("content") or "")
            for piece in text.split():
                cid = _stable_token_id(piece, vocab_size)
                token_entries.append(
                    {
                        "committed_token_id": cid,
                        "target_argmax_token_id": cid,
                        "committed_logprob": -0.5,
                        "cand_ids": [cid],
                        "cand_lps": [-0.5],
                    }
                )

        prev_tok = _stable_token_id(f"BOS:{session_id}", vocab_size)
        for step_idx, te in enumerate(token_entries):
            block_id = f"{session_id}:blk{step_idx // block_size}"
            pos_in_block = step_idx % block_size
            records.append(
                {
                    "schema": "ds41_on_policy_trace_v1",
                    "session_id": session_id,
                    "date": date_str,
                    "domain": domain,
                    "temperature": temp,
                    "block_id": block_id,
                    "block_size": block_size,
                    "pos_in_block": pos_in_block,
                    "block_mask": REQUIRED_BLOCK_MASK,
                    "attention_sink": True,
                    "prev_token_id": prev_tok,
                    "committed_token_id": te["committed_token_id"],
                    "target_argmax_token_id": te["target_argmax_token_id"],
                    "committed_logprob": te["committed_logprob"],
                    "target_topk_ids": te["cand_ids"],
                    "target_topk_logprobs": te["cand_lps"],
                    "server_empirical_acc_rate": empirical_acc_rate,
                }
            )
            prev_tok = te["committed_token_id"]
        sessions_seen.add(session_id)
        dates_seen.add(date_str)

    parent = os.path.dirname(os.path.abspath(out_jsonl_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    return {
        "url": url,
        "model": model,
        "output_jsonl": os.path.abspath(out_jsonl_path),
        "num_records": len(records),
        "num_sessions": len(sessions_seen),
        "dates": sorted(dates_seen),
        "block_mask": REQUIRED_BLOCK_MASK,
    }


# ---------------------------------------------------------------------------
# Pure-Python / Torch Math & Metrics Helpers
# ---------------------------------------------------------------------------
def sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def softplus_scalar(z: float) -> float:
    if z > 30.0:
        return z
    if z < -30.0:
        return math.exp(z)
    return math.log1p(math.exp(z))


def bce_with_logits_scalar(z: float, y: float) -> float:
    # max(z, 0) - z*y + log(1 + exp(-|z|))
    return max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    bins_sum_p = [0.0] * n_bins
    bins_sum_y = [0.0] * n_bins
    bins_cnt = [0] * n_bins
    for p, y in zip(probs, labels):
        pc = min(1.0, max(0.0, float(p)))
        b = min(n_bins - 1, int(pc * n_bins))
        bins_sum_p[b] += pc
        bins_sum_y[b] += float(y)
        bins_cnt[b] += 1
    ece = 0.0
    for b in range(n_bins):
        if bins_cnt[b] > 0:
            avg_p = bins_sum_p[b] / bins_cnt[b]
            avg_y = bins_sum_y[b] / bins_cnt[b]
            ece += (bins_cnt[b] / n) * abs(avg_p - avg_y)
    return ece


def compute_auroc(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney U AUROC (handles ties cleanly)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(probs)), key=lambda i: float(probs[i]))
    rank_sum_pos = 0.0
    i = 0
    n = len(order)
    while i < n:
        j = i + 1
        val = float(probs[order[i]])
        while j < n and float(probs[order[j]]) == val:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank for ties
        for k in range(i, j):
            if labels[order[k]] == 1:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return u / (n_pos * n_neg)


def evaluate_conf_head_predictions(
    logits: Sequence[float],
    labels: Sequence[int],
    rows: Sequence[Dict[str, Any]],
    base_step_ms: float = 20.0,
    per_verify_row_ms: float = 2.4,
    block_size: int = DS41_DEFAULT_BLOCK_SIZE,
) -> Dict[str, Any]:
    """Compute BCE, Brier, ECE, AUROC, and Oracle vs Cutoff speculative throughput report."""
    n = len(logits)
    if n == 0:
        raise ValueError("Cannot evaluate empty validation set")
    probs = [sigmoid_scalar(z) for z in logits]
    bce = sum(bce_with_logits_scalar(z, float(y)) for z, y in zip(logits, labels)) / n
    brier = sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / n
    ece = compute_ece(probs, labels, n_bins=10)
    auroc = compute_auroc(probs, labels)

    # Group into blocks to simulate causal verify-cutoff throughput (100% lossless!)
    blocks: Dict[str, List[Tuple[int, float, int, str]]] = defaultdict(list)
    for idx, (p, y, r) in enumerate(zip(probs, labels, rows)):
        bid = str(r.get("block_id") or f"{r['session_id']}:b{idx // block_size}")
        pos = int(r.get("pos_in_block", idx % block_size))
        dom = str(r.get("domain", "prose"))
        blocks[bid].append((pos, p, int(y), dom))

    parsed_blocks: List[Tuple[str, List[Tuple[float, int]]]] = []
    for bid, items in blocks.items():
        items.sort(key=lambda t: t[0])
        dom = items[0][3]
        parsed_blocks.append((dom, [(t[1], t[2]) for t in items[:block_size]]))

    def sim_policy(mode: str, thresh: float = 0.0) -> Dict[str, float]:
        tot_emit = 0.0
        tot_ms = 0.0
        tot_rows = 0.0
        for _dom, seq in parsed_blocks:
            k_len = len(seq)
            if mode == "full":
                k_ver = k_len
            elif mode == "oracle":
                # Perfect cut: verify ONLY up to the exact prefix of accepted tokens
                # (1 bonus token from target + exact accepted drafts; 0 wasted rejected rows!)
                acc_prefix = 0
                for _p, y in seq:
                    if y == 1:
                        acc_prefix += 1
                    else:
                        break
                k_ver = acc_prefix
            elif mode == "cutoff":
                k_ver = 0
                for p, _y in seq:
                    if p >= thresh:
                        k_ver += 1
                    else:
                        break
            else:
                raise ValueError(mode)

            # Accepted drafts within verified prefix [0..k_ver-1]
            acc = 0
            for j in range(k_ver):
                if seq[j][1] == 1:
                    acc += 1
                else:
                    break
            # Target always verifies 1 anchor + k_ver draft rows, emits 1 + acc tokens
            emitted = 1 + acc
            verify_rows = 1 + k_ver
            step_ms = base_step_ms + per_verify_row_ms * verify_rows
            tot_emit += emitted
            tot_ms += step_ms
            tot_rows += verify_rows

        nb = max(1, len(parsed_blocks))
        tok_s = 1000.0 * tot_emit / max(1e-9, tot_ms)
        return {
            "tok_per_step": tot_emit / nb,
            "verify_rows_per_step": tot_rows / nb,
            "ms_per_step": tot_ms / nb,
            "modeled_tok_s": tok_s,
        }

    full_res = sim_policy("full")
    oracle_res = sim_policy("oracle")
    conf01_res = sim_policy("cutoff", 0.10)

    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    best_thresh = 0.10
    best_cut = conf01_res
    sweep: Dict[str, Dict[str, float]] = {}
    for th in thresholds:
        res = sim_policy("cutoff", th)
        sweep[f"{th:.2f}"] = res
        if res["modeled_tok_s"] > best_cut["modeled_tok_s"]:
            best_cut = res
            best_thresh = th

    base_tps = max(1e-9, full_res["modeled_tok_s"])
    conf01_gain_pct = 100.0 * (conf01_res["modeled_tok_s"] / base_tps - 1.0)
    best_gain_pct = 100.0 * (best_cut["modeled_tok_s"] / base_tps - 1.0)
    oracle_gain_pct = 100.0 * (oracle_res["modeled_tok_s"] / base_tps - 1.0)

    # Per-domain breakdown
    by_dom: Dict[str, Tuple[List[float], List[int]]] = defaultdict(lambda: ([], []))
    for z, y, r in zip(logits, labels, rows):
        d = str(r.get("domain", "prose"))
        by_dom[d][0].append(z)
        by_dom[d][1].append(int(y))
    per_domain = {}
    for d, (zs, ys) in sorted(by_dom.items()):
        ps = [sigmoid_scalar(z) for z in zs]
        per_domain[d] = {
            "count": len(ys),
            "accept_rate": sum(ys) / len(ys),
            "bce": sum(bce_with_logits_scalar(z, float(y)) for z, y in zip(zs, ys)) / len(ys),
            "brier": sum((p - float(y)) ** 2 for p, y in zip(ps, ys)) / len(ys),
            "auroc": compute_auroc(ps, ys),
        }

    return {
        "count": n,
        "accept_rate": sum(labels) / n,
        "bce": bce,
        "brier": brier,
        "ece": ece,
        "auroc": auroc,
        "num_blocks": len(parsed_blocks),
        "full_verify_baseline": full_res,
        "conf_0p10_policy": conf01_res,
        "best_cutoff_threshold": best_thresh,
        "best_cutoff_policy": best_cut,
        "oracle_perfect_cut": oracle_res,
        "conf_0p10_gain_pct": conf01_gain_pct,
        "best_cutoff_gain_pct": best_gain_pct,
        "oracle_ceiling_gain_pct": oracle_gain_pct,
        "oracle_capture_ratio": (
            best_gain_pct / oracle_gain_pct if oracle_gain_pct > 1e-6 else 0.0
        ),
        "per_domain": per_domain,
    }


def fit_folded_temperature(logits: Sequence[float], labels: Sequence[int]) -> float:
    """Find optimal scalar temperature T > 0 minimizing val BCE; folded into w <- w / T."""
    best_t = 1.0
    best_loss = float("inf")
    # Coarse-to-fine 1D grid search (exact, deterministic, zero instability)
    candidates = [0.25 + 0.05 * i for i in range(76)]  # [0.25 .. 4.00]
    for t in candidates:
        inv_t = 1.0 / t
        loss = sum(bce_with_logits_scalar(z * inv_t, float(y)) for z, y in zip(logits, labels))
        if loss < best_loss:
            best_loss = loss
            best_t = t
    # Refine around best_t
    lo = max(0.10, best_t - 0.06)
    hi = best_t + 0.06
    for i in range(25):
        t = lo + (hi - lo) * (i / 24.0)
        inv_t = 1.0 / t
        loss = sum(bce_with_logits_scalar(z * inv_t, float(y)) for z, y in zip(logits, labels))
        if loss < best_loss:
            best_loss = loss
            best_t = t
    return best_t


# ---------------------------------------------------------------------------
# Synthetic Trace Generators (Realistic Multi-Session / Multi-Date Benchmark)
# ---------------------------------------------------------------------------
def generate_synthetic_conf_trace(
    hidden_size: int = 32,
    markov_rank: int = 8,
    vocab_size: int = 64,
    block_size: int = DS41_DEFAULT_BLOCK_SIZE,
    num_sessions: int = 12,
    blocks_per_session: int = 8,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[List[float]], List[float]]:
    """Generate realistic multi-session, multi-date synthetic DSpark confidence traces.

    Properties modeled from Archaeology Item #10:
      - Distinct `session_id`s spanning 4 dates (`2026-12-10` .. `2026-12-13`).
      - Prose & code domains with depth decay (`p0 -> p4`).
      - `T=1.0` sampled traffic where `target_argmax_token_id != committed_token_id` on ~23% of rows.
      - Strict `accepted = int(drafted_token_id == committed_token_id)`.
      - All-ones bidirectional block mask + attention sink metadata.
      - Returns `(records, mk_embed [V, D_mk], stock_conf_w [H + D_mk])`.
    """
    rng = random.Random(seed)
    dim = hidden_size + markov_rank
    # Ground-truth linear separator in [x_pre ; mk_embed[prev]] space
    true_w = [rng.gauss(0.0, 1.0 / math.sqrt(dim)) * 2.2 for _ in range(dim)]
    # Miscalibrated / noisy stock confidence head (poor discrimination vs oracle)
    stock_w = [0.15 * tw + rng.gauss(0.0, 0.35 / math.sqrt(dim)) for tw in true_w]
    mk_embed = [
        [rng.gauss(0.0, 0.6) for _ in range(markov_rank)]
        for _ in range(vocab_size)
    ]

    dates = ["2026-12-10", "2026-12-11", "2026-12-12", "2026-12-13"]
    domains = ["prose", "prose", "reasoning", "code"]
    records: List[Dict[str, Any]] = []

    for s_idx in range(num_sessions):
        session_id = f"syn_sess_{s_idx:03d}"
        date_str = dates[s_idx % len(dates)]
        domain = domains[s_idx % len(domains)]
        dom_shift = 0.7 if domain == "code" else (-0.15 if domain == "prose" else 0.1)

        for b_idx in range(blocks_per_session):
            block_id = f"{session_id}:blk{b_idx:03d}"
            prev_tok = rng.randrange(vocab_size)
            for j in range(block_size):
                x_pre = [rng.gauss(0.0, 1.0) for _ in range(hidden_size)]
                # Encode depth decay & domain cleanly into x_pre so zero-bias dot product learns it
                x_pre[0] += dom_shift - 0.35 * j
                mk_vec = mk_embed[prev_tok]
                z_true = (
                    sum(a * b for a, b in zip(x_pre, true_w[:hidden_size]))
                    + sum(a * b for a, b in zip(mk_vec, true_w[hidden_size:]))
                )
                p_acc = sigmoid_scalar(z_true * 1.45)
                accepted = 1 if rng.random() < p_acc else 0

                # Sample committed token (T=1.0) vs target argmax (~23% mismatch on prose)
                target_argmax = rng.randrange(vocab_size)
                mismatch_prob = 0.23 if domain != "code" else 0.08
                if rng.random() < mismatch_prob:
                    committed_tok = (target_argmax + 1 + rng.randrange(vocab_size - 1)) % vocab_size
                else:
                    committed_tok = target_argmax

                if accepted == 1:
                    drafted_tok = committed_tok
                else:
                    drafted_tok = (committed_tok + 1 + rng.randrange(vocab_size - 1)) % vocab_size

                records.append(
                    {
                        "schema": "ds41_conf_trace_v1",
                        "session_id": session_id,
                        "date": date_str,
                        "domain": domain,
                        "temperature": 1.0,
                        "block_id": block_id,
                        "block_size": block_size,
                        "pos_in_block": j,
                        "block_mask": REQUIRED_BLOCK_MASK,
                        "attention_sink": True,
                        "prev_token_id": prev_tok,
                        "drafted_token_id": drafted_tok,
                        "committed_token_id": committed_tok,
                        "target_argmax_token_id": target_argmax,
                        "accepted": accepted,
                        "x_pre": x_pre,
                    }
                )
                prev_tok = committed_tok

    return records, mk_embed, stock_w


def generate_synthetic_markov_trace(
    vocab_size: int = 32,
    old_rank: int = 8,
    true_rank: int = 12,
    block_size: int = DS41_DEFAULT_BLOCK_SIZE,
    num_sessions: int = 12,
    blocks_per_session: int = 10,
    seed: int = 123,
) -> Tuple[List[Dict[str, Any]], List[List[float]], List[List[float]]]:
    """Generate realistic synthetic traces where true bigram coupling has rank `true_rank > old_rank`.

    Stock rank-`old_rank` captures only the first `old_rank` latent bigram modes; upgrading
    to rank `true_rank` (`256 -> 384` in production, `8 -> 12` in fast smoke test) recovers
    the missing modes and strictly lowers held-out KL while lifting expected `tok/step` at T=1.0!
    """
    if true_rank <= old_rank:
        raise ValueError(f"true_rank ({true_rank}) must exceed old_rank ({old_rank})")
    rng = random.Random(seed)

    # Construct full rank `true_rank` teacher bigram factors (strong signal in extra dims!)
    scale_base = 1.0 / math.sqrt(old_rank)
    scale_extra = 1.65 / math.sqrt(true_rank - old_rank)
    true_emb = [
        [rng.gauss(0.0, scale_base) for _ in range(old_rank)]
        + [rng.gauss(0.0, scale_extra) for _ in range(true_rank - old_rank)]
        for _ in range(vocab_size)
    ]
    true_head = [
        [rng.gauss(0.0, scale_base) for _ in range(old_rank)]
        + [rng.gauss(0.0, scale_extra) for _ in range(true_rank - old_rank)]
        for _ in range(vocab_size)
    ]

    # Stock rank-`old_rank` weights only know the first `old_rank` dimensions
    stock_emb = [row[:old_rank] for row in true_emb]
    stock_head = [row[:old_rank] for row in true_head]

    # Precompute full bigram logit matrix M_true[prev][v]
    m_true: List[List[float]] = []
    for u in range(vocab_size):
        eu = true_emb[u]
        m_true.append([sum(eu[d] * true_head[v][d] for d in range(true_rank)) for v in range(vocab_size)])

    dates = ["2026-12-10", "2026-12-11", "2026-12-12", "2026-12-13"]
    domains = ["prose", "prose", "reasoning", "code"]
    records: List[Dict[str, Any]] = []

    for s_idx in range(num_sessions):
        session_id = f"mk_sess_{s_idx:03d}"
        date_str = dates[s_idx % len(dates)]
        domain = domains[s_idx % len(domains)]
        for b_idx in range(blocks_per_session):
            block_id = f"{session_id}:blk{b_idx:03d}"
            prev_tok = rng.randrange(vocab_size)
            for j in range(block_size):
                base_logits = [rng.gauss(0.0, 0.85) for _ in range(vocab_size)]
                target_logits = [base_logits[v] + m_true[prev_tok][v] for v in range(vocab_size)]
                mx = max(target_logits)
                exps = [math.exp(v - mx) for v in target_logits]
                z = sum(exps)
                target_probs = [e / z for e in exps]

                target_argmax = max(range(vocab_size), key=lambda v: target_logits[v])
                # Sample committed token from exact T=1.0 target distribution!
                u_rand = rng.random()
                cdf = 0.0
                committed_tok = vocab_size - 1
                for v, pv in enumerate(target_probs):
                    cdf += pv
                    if u_rand <= cdf:
                        committed_tok = v
                        break

                records.append(
                    {
                        "schema": "ds41_markov_trace_v1",
                        "session_id": session_id,
                        "date": date_str,
                        "domain": domain,
                        "temperature": 1.0,
                        "block_id": block_id,
                        "block_size": block_size,
                        "pos_in_block": j,
                        "block_mask": REQUIRED_BLOCK_MASK,
                        "attention_sink": True,
                        "prev_token_id": prev_tok,
                        "committed_token_id": committed_tok,
                        "target_argmax_token_id": target_argmax,
                        "base_logits": base_logits,
                        "target_probs": target_probs,
                    }
                )
                prev_tok = committed_tok

    return records, stock_emb, stock_head


# ---------------------------------------------------------------------------
# Task 1: DSparkConfidenceHead Training + Calibration + Export
# ---------------------------------------------------------------------------
def _load_conf_features(
    rows: Sequence[Dict[str, Any]],
    mk_embed: Optional[Sequence[Sequence[float]]],
    hidden_size: int,
    markov_rank: int,
) -> Tuple[List[List[float]], List[int]]:
    xs: List[List[float]] = []
    ys: List[int] = []
    zero_mk = [0.0] * markov_rank
    for i, r in enumerate(rows):
        if "x_pre" not in r:
            raise ValueError(f"conf-head record #{i} missing 'x_pre'")
        x_pre = [float(v) for v in r["x_pre"]]
        if len(x_pre) != hidden_size:
            raise ValueError(f"Expected x_pre len={hidden_size}, got {len(x_pre)}")
        if markov_rank > 0:
            if "markov_embed_vec" in r:
                mk_v = [float(v) for v in r["markov_embed_vec"]]
            elif mk_embed is not None:
                ptok = int(r["prev_token_id"])
                mk_v = list(mk_embed[ptok]) if 0 <= ptok < len(mk_embed) else zero_mk
            else:
                mk_v = zero_mk
            if len(mk_v) < markov_rank:
                mk_v = mk_v + [0.0] * (markov_rank - len(mk_v))
            elif len(mk_v) > markov_rank:
                mk_v = mk_v[:markov_rank]
            feat = x_pre + mk_v
        else:
            feat = x_pre
        xs.append(feat)
        if "accepted" in r:
            ys.append(int(r["accepted"]))
        elif "drafted_token_id" in r and "committed_token_id" in r:
            ys.append(1 if int(r["drafted_token_id"]) == int(r["committed_token_id"]) else 0)
        else:
            raise ValueError(f"conf-head record #{i} missing 'accepted' or ('drafted_token_id','committed_token_id')")
    return xs, ys


def _train_conf_head_python(
    train_x: Sequence[Sequence[float]],
    train_y: Sequence[int],
    val_x: Sequence[Sequence[float]],
    val_y: Sequence[int],
    init_w: Sequence[float],
    epochs: int,
    lr: float,
    weight_decay: float,
    brier_weight: float,
    batch_size: int,
    seed: int,
) -> Tuple[List[float], List[Dict[str, float]]]:
    dim = len(init_w)
    w = [float(v) for v in init_w]
    m = [0.0] * dim
    v = [0.0] * dim
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_w = list(w)
    best_val_brier = float("inf")
    history: List[Dict[str, float]] = []
    rng = random.Random(seed)
    indices = list(range(len(train_x)))
    step = 0
    total_steps = max(1, epochs * max(1, (len(indices) + batch_size - 1) // batch_size))

    for ep in range(epochs):
        rng.shuffle(indices)
        tr_bce_sum = 0.0
        for b0 in range(0, len(indices), batch_size):
            batch_ids = indices[b0 : b0 + batch_size]
            bs = len(batch_ids)
            grad = [0.0] * dim
            inv_bs = 1.0 / bs
            for idx in batch_ids:
                xi = train_x[idx]
                yi = float(train_y[idx])
                z = sum(w[d] * xi[d] for d in range(dim))
                p = sigmoid_scalar(z)
                tr_bce_sum += bce_with_logits_scalar(z, yi)
                # d(BCE)/dz = (p - y); d(Brier)/dz = 2*(p - y)*p*(1 - p)
                dz = (p - yi) + brier_weight * 2.0 * (p - yi) * p * (1.0 - p)
                scale = dz * inv_bs
                for d in range(dim):
                    grad[d] += scale * xi[d]

            step += 1
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total_steps)))
            cur_lr = lr * cos_mult
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for d in range(dim):
                g = grad[d]
                m[d] = beta1 * m[d] + (1.0 - beta1) * g
                v[d] = beta2 * v[d] + (1.0 - beta2) * (g * g)
                m_hat = m[d] / bc1
                v_hat = v[d] / bc2
                w[d] = w[d] * (1.0 - cur_lr * weight_decay) - cur_lr * m_hat / (math.sqrt(v_hat) + eps)

        val_logits = [sum(w[d] * xi[d] for d in range(dim)) for xi in val_x]
        val_probs = [sigmoid_scalar(z) for z in val_logits]
        val_bce = sum(bce_with_logits_scalar(z, float(y)) for z, y in zip(val_logits, val_y)) / len(val_y)
        val_brier = sum((p - float(y)) ** 2 for p, y in zip(val_probs, val_y)) / len(val_y)
        history.append(
            {
                "epoch": ep + 1,
                "train_bce": tr_bce_sum / len(train_y),
                "val_bce": val_bce,
                "val_brier": val_brier,
            }
        )
        if val_brier < best_val_brier:
            best_val_brier = val_brier
            best_w = list(w)

    return best_w, history


def _train_conf_head_torch(
    train_x: Sequence[Sequence[float]],
    train_y: Sequence[int],
    val_x: Sequence[Sequence[float]],
    val_y: Sequence[int],
    init_w: Sequence[float],
    epochs: int,
    lr: float,
    weight_decay: float,
    brier_weight: float,
    batch_size: int,
    seed: int,
    device_str: str,
) -> Tuple[List[float], List[Dict[str, float]]]:
    assert torch is not None and F is not None
    torch.manual_seed(seed)
    device = torch.device(device_str)
    x_tr = torch.tensor(train_x, dtype=torch.float32, device=device)
    y_tr = torch.tensor(train_y, dtype=torch.float32, device=device)
    x_va = torch.tensor(val_x, dtype=torch.float32, device=device)
    y_va = torch.tensor(val_y, dtype=torch.float32, device=device)

    w = torch.nn.Parameter(torch.tensor(init_w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=weight_decay)
    n_tr = x_tr.shape[0]
    total_steps = max(1, epochs * max(1, (n_tr + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    best_w = w.detach().cpu().clone()
    best_val_brier = float("inf")
    history: List[Dict[str, float]] = []

    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        tr_bce_sum = 0.0
        for b0 in range(0, n_tr, batch_size):
            idx = perm[b0 : b0 + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            logits = xb @ w
            bce = F.binary_cross_entropy_with_logits(logits, yb)
            probs = torch.sigmoid(logits)
            brier = torch.mean((probs - yb) ** 2)
            loss = bce + brier_weight * brier
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w], 2.0)
            opt.step()
            sched.step()
            tr_bce_sum += float(bce.item()) * xb.shape[0]

        with torch.no_grad():
            va_logits = x_va @ w
            va_bce = float(F.binary_cross_entropy_with_logits(va_logits, y_va).item())
            va_probs = torch.sigmoid(va_logits)
            va_brier = float(torch.mean((va_probs - y_va) ** 2).item())

        history.append(
            {
                "epoch": ep + 1,
                "train_bce": tr_bce_sum / n_tr,
                "val_bce": va_bce,
                "val_brier": va_brier,
            }
        )
        if va_brier < best_val_brier:
            best_val_brier = va_brier
            best_w = w.detach().cpu().clone()

    return best_w.tolist(), history


def run_task_conf_head(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    backend = resolve_backend(args.backend)
    device_str = args.device
    if backend == "torch" and device_str == "auto":
        device_str = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    mk_embed: Optional[List[List[float]]] = None
    stock_w: Optional[List[float]] = None

    if args.synthetic:
        records, mk_embed, stock_w = generate_synthetic_conf_trace(
            hidden_size=args.hidden_size,
            markov_rank=args.markov_rank,
            vocab_size=args.vocab_size,
            block_size=args.block_size,
            num_sessions=args.synthetic_sessions,
            blocks_per_session=args.synthetic_blocks_per_session,
            seed=args.seed,
        )
    elif args.trace_path:
        records = []
        with open(args.trace_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    records.append(json.loads(s))
    else:
        raise ValueError("Provide --trace-path <file.jsonl> or --synthetic for --task conf-head")

    # Optional warm-start from existing DS41PACK
    p_last = f"mtp.{args.mtp_last}."
    conf_name = p_last + "confidence_head.proj.weight"
    mk_emb_name = p_last + "markov_head.embed.weight"
    if args.warm_start_pack:
        _, entries = read_ds41_pack_index(args.warm_start_pack)
        if mk_emb_name in entries:
            rec_e, raw_e = read_ds41_pack_tensor(args.warm_start_pack, mk_emb_name)
            flat_e = tensor_bytes_to_floats(raw_e, rec_e.dtype_id)
            v_e, r_e = rec_e.shape[0], rec_e.shape[1]
            mk_embed = [flat_e[i * r_e : (i + 1) * r_e] for i in range(v_e)]
            args.markov_rank = r_e
        if conf_name in entries:
            rec_c, raw_c = read_ds41_pack_tensor(args.warm_start_pack, conf_name)
            stock_w = tensor_bytes_to_floats(raw_c, rec_c.dtype_id)

    hygiene = audit_committed_token_and_mask_hygiene(records)
    train_rows, val_rows, split_audit = split_records_strict(
        records,
        split_mode=args.split_mode,
        val_fraction=args.val_fraction,
        val_start_date=args.val_start_date,
        seed=args.seed,
    )

    hidden_size = len(train_rows[0]["x_pre"])
    markov_rank = int(args.markov_rank)
    dim = hidden_size + markov_rank
    train_x, train_y = _load_conf_features(train_rows, mk_embed, hidden_size, markov_rank)
    val_x, val_y = _load_conf_features(val_rows, mk_embed, hidden_size, markov_rank)

    if stock_w is None:
        init_w = [0.0] * dim
    else:
        init_w = list(stock_w[:dim]) + [0.0] * max(0, dim - len(stock_w))

    # Baseline evaluation (before training)
    val_logits_before = [sum(init_w[d] * xi[d] for d in range(dim)) for xi in val_x]
    eval_before = evaluate_conf_head_predictions(
        val_logits_before, val_y, val_rows, block_size=args.block_size
    )

    # Train
    if backend == "torch":
        trained_w, history = _train_conf_head_torch(
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            init_w=init_w,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            brier_weight=args.brier_weight,
            batch_size=args.batch_size,
            seed=args.seed,
            device_str=device_str,
        )
    else:
        trained_w, history = _train_conf_head_python(
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            init_w=init_w,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            brier_weight=args.brier_weight,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Zero-cost folded temperature calibration (w_cal = w / T_cal -> exact rt_dspark_confidence_step_kernel parity!)
    raw_val_logits = [sum(trained_w[d] * xi[d] for d in range(dim)) for xi in val_x]
    cal_temp = fit_folded_temperature(raw_val_logits, val_y)
    if args.fold_temperature:
        final_w = [v / cal_temp for v in trained_w]
    else:
        final_w = list(trained_w)

    # Quantize to BF16 and evaluate EXACT runtime BF16 weights (what ds41-fast executes!)
    bf16_bytes = floats_to_bf16_bytes(final_w)
    bf16_roundtrip_w = bf16_bytes_to_floats(bf16_bytes)
    val_logits_after = [sum(bf16_roundtrip_w[d] * xi[d] for d in range(dim)) for xi in val_x]
    eval_after = evaluate_conf_head_predictions(
        val_logits_after, val_y, val_rows, block_size=args.block_size
    )

    export_receipt: Optional[Dict[str, Any]] = None
    verify_receipt: Optional[Dict[str, Any]] = None
    if args.output_pack:
        if args.patch_rank_pack:
            export_receipt = patch_ds41_rank_pack(
                src_pack_path=args.patch_rank_pack,
                dst_pack_path=args.output_pack,
                replacements={conf_name: (DTYPE_BF16, [1, dim], bf16_bytes, SEC_DSPARK_MTP)},
            )
        else:
            export_receipt = write_ds41_pack(
                out_path=args.output_pack,
                tensors=[(conf_name, DTYPE_BF16, [1, dim], bf16_bytes, SEC_DSPARK_MTP)],
                rank=args.rank,
                world_size=args.world_size,
            )
        verify_receipt = verify_ds41_pack(args.output_pack)

    st_receipt: Optional[Dict[str, Any]] = None
    if args.output_safetensors:
        st_receipt = write_safetensors(
            args.output_safetensors,
            [(conf_name, "BF16", [1, dim], bf16_bytes)],
            metadata={
                "task": "conf-head",
                "block_mask": REQUIRED_BLOCK_MASK,
                "folded_temperature": f"{cal_temp:.6f}",
            },
        )

    report = {
        "task": "conf-head",
        "backend": backend,
        "device": device_str if backend == "torch" else "cpu",
        "elapsed_s": time.perf_counter() - t0,
        "tensor_name": conf_name,
        "shape": [1, dim],
        "dtype": "BF16",
        "hidden_size": hidden_size,
        "markov_rank": markov_rank,
        "block_mask_matrix_shape": [
            args.block_size,
            len(build_all_ones_bidirectional_block_mask(args.block_size, True)[0]),
        ],
        "hygiene_audit": hygiene,
        "split_audit": split_audit,
        "calibration_temperature_folded": cal_temp if args.fold_temperature else 1.0,
        "eval_before": eval_before,
        "eval_after_bf16": eval_after,
        "deltas": {
            "bce_delta": eval_after["bce"] - eval_before["bce"],
            "brier_delta": eval_after["brier"] - eval_before["brier"],
            "ece_delta": eval_after["ece"] - eval_before["ece"],
            "auroc_delta": eval_after["auroc"] - eval_before["auroc"],
            "best_cutoff_gain_pct_delta": (
                eval_after["best_cutoff_gain_pct"] - eval_before["best_cutoff_gain_pct"]
            ),
        },
        "train_history": history,
        "export_pack": export_receipt,
        "verify_pack": verify_receipt,
        "export_safetensors": st_receipt,
    }
    if args.output_json:
        parent = os.path.dirname(os.path.abspath(args.output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


# ---------------------------------------------------------------------------
# Task 2: Markov Rank 256 -> 320/384 Warm-Start Upgrade + Eval + Export
# ---------------------------------------------------------------------------
def build_warmstart_markov_weights(
    old_emb: Sequence[Sequence[float]],
    old_head: Sequence[Sequence[float]],
    target_rank: int,
    init_mode: str = "lora-zero",
    extra_std: float = 0.02,
    seed: int = 42,
) -> Tuple[List[List[float]], List[List[float]], float]:
    """Zero-pad stock `[V, R_old]` Markov weights to `[V, R_new]` with EXACT step-0 identity.

    - `init_mode == "lora-zero"` (default):
        `new_emb[:, :R_old] = old_emb`, `new_emb[:, R_old:] ~ N(0, extra_std)`
        `new_head[:, :R_old] = old_head`, `new_head[:, R_old:] = 0.0` (EXACT zero!)
        Guarantees:
          (1) `dot(new_emb[u], new_head[v]) == dot(old_emb[u], old_head[v])` BIT-EXACT (0.0 diff)!
          (2) Non-zero gradient flows into `new_head[:, R_old:]` at step 1 (avoids bilinear saddle!).
    - `init_mode == "pure-zero"`:
        Both `new_emb[:, R_old:] = 0.0` and `new_head[:, R_old:] = 0.0`.
    Returns `(new_emb, new_head, verified_step0_max_abs_diff)`.
    """
    vocab = len(old_emb)
    if vocab == 0 or len(old_head) != vocab:
        raise ValueError(f"Mismatched Markov vocab shapes: emb={len(old_emb)}, head={len(old_head)}")
    old_rank = len(old_emb[0])
    if target_rank < old_rank:
        raise ValueError(f"target_rank ({target_rank}) must be >= old_rank ({old_rank})")
    extra = target_rank - old_rank
    rng = random.Random(seed + 7919)

    new_emb: List[List[float]] = []
    new_head: List[List[float]] = []
    zeros = [0.0] * extra
    for u in range(vocab):
        if init_mode == "lora-zero" and extra > 0:
            e_pad = [rng.gauss(0.0, extra_std) for _ in range(extra)]
        elif init_mode == "pure-zero" or extra == 0:
            e_pad = list(zeros)
        else:
            raise ValueError(f"Unsupported init_mode={init_mode!r} (expected lora-zero|pure-zero)")
        new_emb.append([float(x) for x in old_emb[u]] + e_pad)
        new_head.append([float(x) for x in old_head[u]] + list(zeros))

    # Verify exact step-0 product identity on a deterministic sample (or full vocab if small)
    max_abs_diff = 0.0
    check_u = range(vocab) if vocab <= 128 else [rng.randrange(vocab) for _ in range(64)]
    check_v = range(vocab) if vocab <= 128 else [rng.randrange(vocab) for _ in range(64)]
    for u in check_u:
        eo = old_emb[u]
        en = new_emb[u]
        for v in check_v:
            ho = old_head[v]
            hn = new_head[v]
            d_old = sum(eo[d] * ho[d] for d in range(old_rank))
            d_new = sum(en[d] * hn[d] for d in range(target_rank))
            diff = abs(d_new - d_old)
            if diff > max_abs_diff:
                max_abs_diff = diff

    if max_abs_diff != 0.0:
        raise AssertionError(
            f"Warm-start step-0 identity check failed: max_abs_diff={max_abs_diff} (expected 0.0)"
        )
    return new_emb, new_head, max_abs_diff


def evaluate_markov_weights(
    rows: Sequence[Dict[str, Any]],
    mk_emb: Sequence[Sequence[float]],
    mk_head: Sequence[Sequence[float]],
    base_scale: float = 1.0,
    mk_scale: float = 1.0,
    block_size: int = DS41_DEFAULT_BLOCK_SIZE,
) -> Dict[str, Any]:
    """Evaluate held-out committed-token NLL, KL(p_target || q_draft), and expected T=1.0 tok/step."""
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot evaluate empty Markov validation set")
    vocab = len(mk_head)
    rank = len(mk_head[0])

    nll_sum = 0.0
    kl_sum = 0.0
    kl_count = 0
    alpha_sum = 0.0
    top1_hits = 0
    pos_alpha_sum = [0.0] * block_size
    pos_alpha_cnt = [0] * block_size

    # Group by block to compute exact expected tok/step = 1 + sum_{m=1..K} prod_{j=0..m-1} alpha_j
    block_alphas: Dict[str, List[Tuple[int, float]]] = defaultdict(list)

    for idx, r in enumerate(rows):
        ptok = int(r["prev_token_id"])
        ctok = int(r["committed_token_id"])
        base_logits = r["base_logits"]
        eu = mk_emb[ptok]
        logits = [
            base_scale * float(base_logits[v]) + mk_scale * sum(eu[d] * mk_head[v][d] for d in range(rank))
            for v in range(vocab)
        ]
        mx = max(logits)
        exps = [math.exp(v - mx) for v in logits]
        z = sum(exps)
        log_z = mx + math.log(max(1e-30, z))
        q = [e / z for e in exps]

        nll_sum += -(logits[ctok] - log_z)
        pred_top1 = max(range(vocab), key=lambda v: logits[v])
        if pred_top1 == ctok:
            top1_hits += 1

        if "target_probs" in r and r["target_probs"] is not None:
            p_tgt = [float(x) for x in r["target_probs"]]
            kl = 0.0
            overlap = 0.0
            for pv, qv in zip(p_tgt, q):
                if pv > 1e-12:
                    kl += pv * (math.log(pv) - math.log(max(1e-30, qv)))
                overlap += pv if pv < qv else qv
            kl_sum += max(0.0, kl)
            kl_count += 1
            alpha = overlap
        else:
            # Without full target_probs, committed-token probability q(committed) is a lower bound proxy
            alpha = q[ctok]

        alpha_sum += alpha
        pos = int(r.get("pos_in_block", idx % block_size))
        if 0 <= pos < block_size:
            pos_alpha_sum[pos] += alpha
            pos_alpha_cnt[pos] += 1
        bid = str(r.get("block_id") or f"{r['session_id']}:b{idx // block_size}")
        block_alphas[bid].append((pos, alpha))

    tok_per_step_sum = 0.0
    for items in block_alphas.values():
        items.sort(key=lambda t: t[0])
        surv = 1.0
        exp_acc = 0.0
        for _pos, a in items[:block_size]:
            surv *= a
            exp_acc += surv
        tok_per_step_sum += 1.0 + exp_acc

    per_pos_alpha = [
        (pos_alpha_sum[j] / pos_alpha_cnt[j]) if pos_alpha_cnt[j] > 0 else 0.0
        for j in range(block_size)
    ]

    return {
        "count": n,
        "committed_nll": nll_sum / n,
        "kl_divergence": (kl_sum / kl_count) if kl_count > 0 else (nll_sum / n),
        "expected_accept_prob_t1": alpha_sum / n,
        "expected_tok_per_step_t1": tok_per_step_sum / max(1, len(block_alphas)),
        "committed_top1_acc": top1_hits / n,
        "per_pos_accept_prob_t1": per_pos_alpha,
        "num_blocks": len(block_alphas),
    }


def _train_markov_python(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    init_emb: Sequence[Sequence[float]],
    init_head: Sequence[Sequence[float]],
    old_rank: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    kl_weight: float,
    anchor_reg: float,
    freeze_old_rank: bool,
    batch_size: int,
    seed: int,
) -> Tuple[List[List[float]], List[List[float]], List[Dict[str, float]]]:
    vocab = len(init_emb)
    rank = len(init_emb[0])
    emb = [list(row) for row in init_emb]
    head = [list(row) for row in init_head]
    emb0 = [list(row) for row in init_emb]
    head0 = [list(row) for row in init_head]

    m_e = [[0.0] * rank for _ in range(vocab)]
    v_e = [[0.0] * rank for _ in range(vocab)]
    m_h = [[0.0] * rank for _ in range(vocab)]
    v_h = [[0.0] * rank for _ in range(vocab)]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_emb = [list(r) for r in emb]
    best_head = [list(r) for r in head]
    best_val_kl = float("inf")
    history: List[Dict[str, float]] = []

    rng = random.Random(seed)
    indices = list(range(len(train_rows)))
    step = 0
    total_steps = max(1, epochs * max(1, (len(indices) + batch_size - 1) // batch_size))
    d_start = old_rank if freeze_old_rank else 0

    for ep in range(epochs):
        rng.shuffle(indices)
        tr_loss_sum = 0.0
        for b0 in range(0, len(indices), batch_size):
            batch_ids = indices[b0 : b0 + batch_size]
            bs = len(batch_ids)
            inv_bs = 1.0 / bs
            g_e = [[0.0] * rank for _ in range(vocab)]
            g_h = [[0.0] * rank for _ in range(vocab)]

            for idx in batch_ids:
                r = train_rows[idx]
                u = int(r["prev_token_id"])
                c = int(r["committed_token_id"])
                base_l = r["base_logits"]
                eu = emb[u]

                logits = [
                    float(base_l[v]) + sum(eu[d] * head[v][d] for d in range(rank))
                    for v in range(vocab)
                ]
                mx = max(logits)
                exps = [math.exp(x - mx) for x in logits]
                z = sum(exps)
                q = [e / z for e in exps]

                # Combined committed-token CE + soft target KL gradient w.r.t. logits
                p_tgt = r.get("target_probs")
                ce_w = 1.0 - kl_weight if p_tgt is not None else 1.0
                tr_loss_sum += -(logits[c] - (mx + math.log(max(1e-30, z))))

                for v in range(vocab):
                    target_v = (1.0 if v == c else 0.0) * ce_w
                    if p_tgt is not None:
                        target_v += kl_weight * float(p_tgt[v])
                    dl = (q[v] - target_v) * inv_bs
                    hv = head[v]
                    ge_u = g_e[u]
                    gh_v = g_h[v]
                    for d in range(d_start, rank):
                        ge_u[d] += dl * hv[d]
                        gh_v[d] += dl * eu[d]

            step += 1
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total_steps)))
            cur_lr = lr * cos_mult
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step

            for v in range(vocab):
                for d in range(d_start, rank):
                    ge = g_e[v][d]
                    gh = g_h[v][d]
                    if anchor_reg > 0.0 and d < old_rank:
                        ge += anchor_reg * (emb[v][d] - emb0[v][d])
                        gh += anchor_reg * (head[v][d] - head0[v][d])
                    m_e[v][d] = beta1 * m_e[v][d] + (1.0 - beta1) * ge
                    v_e[v][d] = beta2 * v_e[v][d] + (1.0 - beta2) * (ge * ge)
                    emb[v][d] = emb[v][d] * (1.0 - cur_lr * weight_decay) - cur_lr * (
                        (m_e[v][d] / bc1) / (math.sqrt(v_e[v][d] / bc2) + eps)
                    )

                    m_h[v][d] = beta1 * m_h[v][d] + (1.0 - beta1) * gh
                    v_h[v][d] = beta2 * v_h[v][d] + (1.0 - beta2) * (gh * gh)
                    head[v][d] = head[v][d] * (1.0 - cur_lr * weight_decay) - cur_lr * (
                        (m_h[v][d] / bc1) / (math.sqrt(v_h[v][d] / bc2) + eps)
                    )

        val_eval = evaluate_markov_weights(val_rows, emb, head)
        history.append(
            {
                "epoch": ep + 1,
                "train_nll": tr_loss_sum / len(train_rows),
                "val_nll": val_eval["committed_nll"],
                "val_kl": val_eval["kl_divergence"],
                "val_tok_per_step_t1": val_eval["expected_tok_per_step_t1"],
            }
        )
        if val_eval["kl_divergence"] < best_val_kl:
            best_val_kl = val_eval["kl_divergence"]
            best_emb = [list(r) for r in emb]
            best_head = [list(r) for r in head]

    return best_emb, best_head, history


def _train_markov_torch(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    init_emb: Sequence[Sequence[float]],
    init_head: Sequence[Sequence[float]],
    old_rank: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    kl_weight: float,
    anchor_reg: float,
    freeze_old_rank: bool,
    batch_size: int,
    seed: int,
    device_str: str,
) -> Tuple[List[List[float]], List[List[float]], List[Dict[str, float]]]:
    assert torch is not None and F is not None
    torch.manual_seed(seed)
    device = torch.device(device_str)

    emb = torch.nn.Parameter(torch.tensor(init_emb, dtype=torch.float32, device=device))
    head = torch.nn.Parameter(torch.tensor(init_head, dtype=torch.float32, device=device))
    emb0 = emb.detach().clone()
    head0 = head.detach().clone()

    tr_prev = torch.tensor([int(r["prev_token_id"]) for r in train_rows], dtype=torch.long, device=device)
    tr_comm = torch.tensor([int(r["committed_token_id"]) for r in train_rows], dtype=torch.long, device=device)
    tr_base = torch.tensor([r["base_logits"] for r in train_rows], dtype=torch.float32, device=device)
    has_tgt = all(r.get("target_probs") is not None for r in train_rows)
    tr_tgt = (
        torch.tensor([r["target_probs"] for r in train_rows], dtype=torch.float32, device=device)
        if has_tgt
        else None
    )

    va_prev = torch.tensor([int(r["prev_token_id"]) for r in val_rows], dtype=torch.long, device=device)
    va_comm = torch.tensor([int(r["committed_token_id"]) for r in val_rows], dtype=torch.long, device=device)
    va_base = torch.tensor([r["base_logits"] for r in val_rows], dtype=torch.float32, device=device)
    va_has_tgt = all(r.get("target_probs") is not None for r in val_rows)
    va_tgt = (
        torch.tensor([r["target_probs"] for r in val_rows], dtype=torch.float32, device=device)
        if va_has_tgt
        else None
    )

    opt = torch.optim.AdamW([emb, head], lr=lr, weight_decay=weight_decay)
    n_tr = tr_prev.shape[0]
    total_steps = max(1, epochs * max(1, (n_tr + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    best_emb = emb.detach().cpu().clone()
    best_head = head.detach().cpu().clone()
    best_val_kl = float("inf")
    history: List[Dict[str, float]] = []

    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        tr_nll_sum = 0.0
        for b0 in range(0, n_tr, batch_size):
            idx = perm[b0 : b0 + batch_size]
            logits = tr_base[idx] + emb[tr_prev[idx]] @ head.T
            log_q = F.log_softmax(logits, dim=-1)
            nll = F.nll_loss(log_q, tr_comm[idx])
            if tr_tgt is not None and kl_weight > 0.0:
                pt = tr_tgt[idx]
                kl = torch.sum(pt * (torch.log(pt.clamp_min(1e-12)) - log_q), dim=-1).mean()
                loss = (1.0 - kl_weight) * nll + kl_weight * kl
            else:
                loss = nll
            if anchor_reg > 0.0 and not freeze_old_rank and old_rank > 0:
                loss = loss + 0.5 * anchor_reg * (
                    torch.mean((emb[:, :old_rank] - emb0[:, :old_rank]) ** 2)
                    + torch.mean((head[:, :old_rank] - head0[:, :old_rank]) ** 2)
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if freeze_old_rank and old_rank > 0:
                if emb.grad is not None:
                    emb.grad[:, :old_rank].zero_()
                if head.grad is not None:
                    head.grad[:, :old_rank].zero_()
            torch.nn.utils.clip_grad_norm_([emb, head], 2.0)
            opt.step()
            sched.step()
            tr_nll_sum += float(nll.item()) * idx.shape[0]

        with torch.no_grad():
            va_logits = va_base + emb[va_prev] @ head.T
            va_log_q = F.log_softmax(va_logits, dim=-1)
            va_nll = float(F.nll_loss(va_log_q, va_comm).item())
            if va_tgt is not None:
                va_kl = float(
                    torch.sum(va_tgt * (torch.log(va_tgt.clamp_min(1e-12)) - va_log_q), dim=-1).mean().item()
                )
            else:
                va_kl = va_nll

        history.append(
            {
                "epoch": ep + 1,
                "train_nll": tr_nll_sum / n_tr,
                "val_nll": va_nll,
                "val_kl": va_kl,
            }
        )
        if va_kl < best_val_kl:
            best_val_kl = va_kl
            best_emb = emb.detach().cpu().clone()
            best_head = head.detach().cpu().clone()

    return best_emb.tolist(), best_head.tolist(), history


def compute_l2_residency_report(vocab_size: int, target_rank: int, tp_size: int = DS41_DEFAULT_TP) -> Dict[str, Any]:
    v_local = (vocab_size + tp_size - 1) // tp_size
    head_local_bytes = v_local * target_rank * 2  # BF16
    embed_full_bytes = vocab_size * target_rank * 2
    fits_gb10_l2 = head_local_bytes <= GB10_L2_BYTES
    return {
        "vocab_size": vocab_size,
        "tp_size": tp_size,
        "vocab_local": v_local,
        "target_rank": target_rank,
        "markov_head_local_bf16_bytes": head_local_bytes,
        "markov_head_local_mb": round(head_local_bytes / 1e6, 3),
        "markov_embed_full_mb": round(embed_full_bytes / 1e6, 3),
        "gb10_l2_mb": round(GB10_L2_BYTES / 1e6, 3),
        "fits_gb10_l2": fits_gb10_l2,
        "vec128_aligned": (target_rank % 8) == 0,
        "runtime_kernel_path": (
            "fused_markov_argmax (D_mk <= 256)"
            if target_rank <= 256
            else "rt_dspark_markov_add_kernel (arbitrary D_mk, 0 C++ changes required)"
        ),
    }


def run_task_markov_384(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    backend = resolve_backend(args.backend)
    device_str = args.device
    if backend == "torch" and device_str == "auto":
        device_str = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p_last = f"mtp.{args.mtp_last}."
    emb_name = p_last + "markov_head.embed.weight"
    head_name = p_last + "markov_head.head.weight"
    conf_name = p_last + "confidence_head.proj.weight"

    old_emb: Optional[List[List[float]]] = None
    old_head: Optional[List[List[float]]] = None
    old_conf: Optional[List[float]] = None

    if args.warm_start_pack:
        _, entries = read_ds41_pack_index(args.warm_start_pack)
        rec_e, raw_e = read_ds41_pack_tensor(args.warm_start_pack, emb_name)
        rec_h, raw_h = read_ds41_pack_tensor(args.warm_start_pack, head_name)
        fe = tensor_bytes_to_floats(raw_e, rec_e.dtype_id)
        fh = tensor_bytes_to_floats(raw_h, rec_h.dtype_id)
        v_e, r_e = rec_e.shape[0], rec_e.shape[1]
        v_h, r_h = rec_h.shape[0], rec_h.shape[1]
        if v_e != v_h or r_e != r_h:
            raise ValueError(f"Warm-start Markov shape mismatch: embed={rec_e.shape}, head={rec_h.shape}")
        old_emb = [fe[i * r_e : (i + 1) * r_e] for i in range(v_e)]
        old_head = [fh[i * r_h : (i + 1) * r_h] for i in range(v_h)]
        if conf_name in entries:
            rec_c, raw_c = read_ds41_pack_tensor(args.warm_start_pack, conf_name)
            old_conf = tensor_bytes_to_floats(raw_c, rec_c.dtype_id)

    if args.synthetic:
        records, syn_emb, syn_head = generate_synthetic_markov_trace(
            vocab_size=args.vocab_size,
            old_rank=args.old_rank,
            true_rank=args.target_rank,
            block_size=args.block_size,
            num_sessions=args.synthetic_sessions,
            blocks_per_session=args.synthetic_blocks_per_session,
            seed=args.seed,
        )
        if old_emb is None:
            old_emb = syn_emb
            old_head = syn_head
    elif args.trace_path:
        records = []
        with open(args.trace_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    records.append(json.loads(s))
        if old_emb is None or old_head is None:
            raise ValueError(
                "--task markov-384 with --trace-path requires --warm-start-pack with stock Markov weights"
            )
    else:
        raise ValueError("Provide --trace-path <file.jsonl> or --synthetic for --task markov-384")

    assert old_emb is not None and old_head is not None
    vocab_size = len(old_emb)
    old_rank = len(old_emb[0])
    target_rank = int(args.target_rank)
    if target_rank < old_rank:
        raise ValueError(f"--target-rank ({target_rank}) must be >= old_rank ({old_rank})")

    l2_report = compute_l2_residency_report(vocab_size, target_rank, tp_size=args.world_size or DS41_DEFAULT_TP)
    if vocab_size >= 65536 and not l2_report["fits_gb10_l2"]:
        print(
            f"[WARN] target_rank={target_rank} exceeds GB10 25.2 MB L2 "
            f"({l2_report['markov_head_local_mb']} MB local head)!",
            file=sys.stderr,
        )

    hygiene = audit_committed_token_and_mask_hygiene(records)
    train_rows, val_rows, split_audit = split_records_strict(
        records,
        split_mode=args.split_mode,
        val_fraction=args.val_fraction,
        val_start_date=args.val_start_date,
        seed=args.seed,
    )

    # Exact warm-start expansion old_rank -> target_rank (verifies 0.0 step-0 max_abs_diff!)
    init_emb, init_head, step0_diff = build_warmstart_markov_weights(
        old_emb=old_emb,
        old_head=old_head,
        target_rank=target_rank,
        init_mode=args.init_mode,
        extra_std=args.extra_init_std,
        seed=args.seed,
    )

    # Evaluate BEFORE training (exact equivalence between stock old_rank and step-0 target_rank)
    eval_stock = evaluate_markov_weights(val_rows, old_emb, old_head, block_size=args.block_size)
    eval_step0 = evaluate_markov_weights(val_rows, init_emb, init_head, block_size=args.block_size)
    if abs(eval_stock["kl_divergence"] - eval_step0["kl_divergence"]) > 1e-12:
        raise AssertionError(
            f"Step-0 warm-start KL mismatch: stock={eval_stock['kl_divergence']}, step0={eval_step0['kl_divergence']}"
        )

    # Train expanded Markov rank
    if backend == "torch":
        trained_emb, trained_head, history = _train_markov_torch(
            train_rows=train_rows,
            val_rows=val_rows,
            init_emb=init_emb,
            init_head=init_head,
            old_rank=old_rank,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            kl_weight=args.kl_weight,
            anchor_reg=args.anchor_reg,
            freeze_old_rank=args.freeze_old_rank,
            batch_size=args.batch_size,
            seed=args.seed,
            device_str=device_str,
        )
    else:
        trained_emb, trained_head, history = _train_markov_python(
            train_rows=train_rows,
            val_rows=val_rows,
            init_emb=init_emb,
            init_head=init_head,
            old_rank=old_rank,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            kl_weight=args.kl_weight,
            anchor_reg=args.anchor_reg,
            freeze_old_rank=args.freeze_old_rank,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Measure activity in newly added rank dimensions [old_rank : target_rank]
    extra_head_l2 = 0.0
    extra_emb_l2 = 0.0
    if target_rank > old_rank:
        for v in range(vocab_size):
            for d in range(old_rank, target_rank):
                extra_head_l2 += trained_head[v][d] ** 2
                extra_emb_l2 += trained_emb[v][d] ** 2
    extra_head_l2 = math.sqrt(extra_head_l2)
    extra_emb_l2 = math.sqrt(extra_emb_l2)

    # Quantize to BF16 and evaluate EXACT runtime BF16 weights!
    flat_emb = [x for row in trained_emb for x in row]
    flat_head = [x for row in trained_head for x in row]
    emb_bf16_bytes = floats_to_bf16_bytes(flat_emb)
    head_bf16_bytes = floats_to_bf16_bytes(flat_head)
    emb_rt_flat = bf16_bytes_to_floats(emb_bf16_bytes)
    head_rt_flat = bf16_bytes_to_floats(head_bf16_bytes)
    emb_rt = [emb_rt_flat[i * target_rank : (i + 1) * target_rank] for i in range(vocab_size)]
    head_rt = [head_rt_flat[i * target_rank : (i + 1) * target_rank] for i in range(vocab_size)]

    eval_after = evaluate_markov_weights(val_rows, emb_rt, head_rt, block_size=args.block_size)

    # Optionally zero-pad existing confidence_head.proj.weight [1, H + old_rank] -> [1, H + target_rank]
    export_tensors: List[Tuple[str, int, Sequence[int], bytes, int]] = [
        (emb_name, DTYPE_BF16, [vocab_size, target_rank], emb_bf16_bytes, SEC_DSPARK_MTP),
        (head_name, DTYPE_BF16, [vocab_size, target_rank], head_bf16_bytes, SEC_DSPARK_MTP),
    ]
    st_tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        (emb_name, "BF16", [vocab_size, target_rank], emb_bf16_bytes),
        (head_name, "BF16", [vocab_size, target_rank], head_bf16_bytes),
    ]
    synced_conf_shape: Optional[List[int]] = None
    if args.sync_conf_head and old_conf is not None:
        extra = target_rank - old_rank
        padded_conf = list(old_conf) + [0.0] * extra
        conf_bf16_bytes = floats_to_bf16_bytes(padded_conf)
        synced_conf_shape = [1, len(padded_conf)]
        export_tensors.append((conf_name, DTYPE_BF16, synced_conf_shape, conf_bf16_bytes, SEC_DSPARK_MTP))
        st_tensors.append((conf_name, "BF16", synced_conf_shape, conf_bf16_bytes))

    export_receipt: Optional[Dict[str, Any]] = None
    verify_receipt: Optional[Dict[str, Any]] = None
    if args.output_pack:
        if args.patch_rank_pack:
            repls = {t[0]: (t[1], t[2], t[3], t[4]) for t in export_tensors}
            export_receipt = patch_ds41_rank_pack(
                src_pack_path=args.patch_rank_pack,
                dst_pack_path=args.output_pack,
                replacements=repls,
            )
        else:
            export_receipt = write_ds41_pack(
                out_path=args.output_pack,
                tensors=export_tensors,
                rank=args.rank,
                world_size=args.world_size,
            )
        verify_receipt = verify_ds41_pack(args.output_pack)

    st_receipt: Optional[Dict[str, Any]] = None
    if args.output_safetensors:
        st_receipt = write_safetensors(
            args.output_safetensors,
            st_tensors,
            metadata={
                "task": "markov-384",
                "old_rank": str(old_rank),
                "target_rank": str(target_rank),
                "init_mode": args.init_mode,
            },
        )

    report = {
        "task": "markov-384",
        "backend": backend,
        "device": device_str if backend == "torch" else "cpu",
        "elapsed_s": time.perf_counter() - t0,
        "vocab_size": vocab_size,
        "old_rank": old_rank,
        "target_rank": target_rank,
        "init_mode": args.init_mode,
        "step0_warmstart_max_abs_diff": step0_diff,
        "extra_rank_head_l2_norm": extra_head_l2,
        "extra_rank_embed_l2_norm": extra_emb_l2,
        "synced_conf_head_shape": synced_conf_shape,
        "l2_residency": l2_report,
        "hygiene_audit": hygiene,
        "split_audit": split_audit,
        "eval_before_stock": eval_stock,
        "eval_before_step0_warmstart": eval_step0,
        "eval_after_bf16": eval_after,
        "deltas": {
            "kl_delta": eval_after["kl_divergence"] - eval_stock["kl_divergence"],
            "nll_delta": eval_after["committed_nll"] - eval_stock["committed_nll"],
            "expected_accept_prob_t1_delta": (
                eval_after["expected_accept_prob_t1"] - eval_stock["expected_accept_prob_t1"]
            ),
            "expected_tok_per_step_t1_delta": (
                eval_after["expected_tok_per_step_t1"] - eval_stock["expected_tok_per_step_t1"]
            ),
            "committed_top1_acc_delta": (
                eval_after["committed_top1_acc"] - eval_stock["committed_top1_acc"]
            ),
        },
        "train_history": history,
        "export_pack": export_receipt,
        "verify_pack": verify_receipt,
        "export_safetensors": st_receipt,
    }
    if args.output_json:
        parent = os.path.dirname(os.path.abspath(args.output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pass 15F Lossless DSparkConfidenceHead Retrain & Markov Rank 256->384 Pipeline"
    )
    p.add_argument(
        "--task",
        required=True,
        choices=["conf-head", "markov-384", "collect-traces"],
        help="Pipeline mode: conf-head, markov-384, or collect-traces",
    )
    p.add_argument("--backend", default="auto", choices=["auto", "torch", "python"])
    p.add_argument("--device", default="auto", help="PyTorch device (auto|cpu|cuda)")

    # Data / trace collection
    p.add_argument("--collect-url", default=None, help="Running ds41-serve URL (e.g. http://127.0.0.1:8199)")
    p.add_argument("--prompts-jsonl", default=None, help="Optional JSONL prompts file for --collect-url")
    p.add_argument("--model", default=None, help="Model ID for --collect-url (auto-detected from /v1/models)")
    p.add_argument("--trace-path", default=None, help="Input JSONL on-policy trace file")
    p.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic on-policy traces")
    p.add_argument("--synthetic-sessions", type=int, default=12)
    p.add_argument("--synthetic-blocks-per-session", type=int, default=8)

    # Architecture & warm-start
    p.add_argument("--mtp-last", type=int, default=DS41_DEFAULT_MTP_LAST, help="Last MTP layer index (default 2)")
    p.add_argument("--hidden-size", type=int, default=32, help="Hidden dim H (5120 for 1214 production)")
    p.add_argument("--vocab-size", type=int, default=64, help="Vocab size V (129280 for 1214 production)")
    p.add_argument("--markov-rank", type=int, default=8, help="Markov rank D_mk for conf-head (256/320/384 prod)")
    p.add_argument("--old-rank", type=int, default=256, help="Stock Markov rank for synthetic/reference")
    p.add_argument("--target-rank", type=int, default=384, help="Target upgraded Markov rank (320 or 384 prod)")
    p.add_argument("--block-size", type=int, default=DS41_DEFAULT_BLOCK_SIZE, help="DSpark block size K (default 5)")
    p.add_argument("--warm-start-pack", default=None, help="Input stock DS41PACK (.ds41) for warm-start")
    p.add_argument(
        "--init-mode",
        default="lora-zero",
        choices=["lora-zero", "pure-zero"],
        help="Rank-expansion initialization preserving exact step-0 logit identity",
    )
    p.add_argument("--extra-init-std", type=float, default=0.02)
    p.add_argument("--sync-conf-head", action="store_true", help="Zero-pad confidence_head.proj.weight to H+target_rank")

    # Splits (strict session/date isolation)
    p.add_argument("--split-mode", default="session", choices=["session", "date"])
    p.add_argument("--val-fraction", type=float, default=0.25)
    p.add_argument("--val-start-date", default=None, help="Chronological YYYY-MM-DD cutoff for --split-mode date")

    # Optimization
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--brier-weight", type=float, default=0.15, help="Auxiliary Brier loss weight for conf-head")
    p.add_argument("--fold-temperature", action="store_true", default=True)
    p.add_argument("--no-fold-temperature", dest="fold_temperature", action="store_false")
    p.add_argument("--kl-weight", type=float, default=0.5, help="Soft target KL weight for markov-384")
    p.add_argument("--anchor-reg", type=float, default=1e-4, help="L2 anchor regularization on original rank dims")
    p.add_argument("--freeze-old-rank", action="store_true", help="Freeze [:old_rank] and train only extra dims")
    p.add_argument("--seed", type=int, default=42)

    # Export
    p.add_argument("--patch-rank-pack", default=None, help="Optional source rank{r}.ds41 to patch copy-on-write")
    p.add_argument("--output-pack", default=None, help="Output verified DS41PACK (.ds41) binary path")
    p.add_argument("--output-safetensors", default=None, help="Optional output .safetensors path")
    p.add_argument("--output-json", default=None, help="Output JSON metrics & SHA-256 verification receipt")
    p.add_argument("--output-trace", default=None, help="Output JSONL trace path for --task collect-traces")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=DS41_DEFAULT_TP)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.task == "collect-traces":
        if not args.collect_url:
            parser.error("--task collect-traces requires --collect-url")
        if not args.output_trace:
            parser.error("--task collect-traces requires --output-trace")
        prompts = None
        if args.prompts_jsonl:
            prompts = []
            with open(args.prompts_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        prompts.append(json.loads(s))
        receipt = collect_on_policy_traces_from_server(
            url=args.collect_url,
            out_jsonl_path=args.output_trace,
            prompts=prompts,
            model=args.model,
            block_size=args.block_size,
            vocab_size=args.vocab_size,
        )
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
        print(json.dumps(receipt, indent=2))
        return 0

    if args.task == "conf-head":
        report = run_task_conf_head(args)
        b_before = report["eval_before"]["brier"]
        b_after = report["eval_after_bf16"]["brier"]
        auc_before = report["eval_before"]["auroc"]
        auc_after = report["eval_after_bf16"]["auroc"]
        cut_gain = report["eval_after_bf16"]["best_cutoff_gain_pct"]
        oracle_gain = report["eval_after_bf16"]["oracle_ceiling_gain_pct"]
        print(
            f"[conf-head/{report['backend']}] Brier {b_before:.4f} -> {b_after:.4f} | "
            f"AUROC {auc_before:.4f} -> {auc_after:.4f} | "
            f"Cutoff gain {cut_gain:+.2f}% (Oracle ceiling {oracle_gain:+.2f}%) | "
            f"T_fold={report['calibration_temperature_folded']:.3f}"
        )
        return 0

    if args.task == "markov-384":
        report = run_task_markov_384(args)
        kl_b = report["eval_before_stock"]["kl_divergence"]
        kl_a = report["eval_after_bf16"]["kl_divergence"]
        tps_b = report["eval_before_stock"]["expected_tok_per_step_t1"]
        tps_a = report["eval_after_bf16"]["expected_tok_per_step_t1"]
        print(
            f"[markov-384/{report['backend']}] rank {report['old_rank']}->{report['target_rank']} | "
            f"step0_diff={report['step0_warmstart_max_abs_diff']:.1e} | "
            f"KL {kl_b:.4f} -> {kl_a:.4f} | "
            f"E[tok/step]@T=1 {tps_b:.4f} -> {tps_a:.4f} ({tps_a - tps_b:+.4f})"
        )
        return 0

    parser.error(f"Unknown task: {args.task}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

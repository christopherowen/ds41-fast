"""Teacher trace extraction schema, memory-mapped `.ds41trace` dataset, and synthetic demo generator.

Stores 1 anchor record per K-token rollout window (K=8 or K=16):
  * K=8 (20M tokens / 2.5M anchors): 76.80 GB of BF16 3-tap anchor features
  * K=16 (20M tokens / 1.25M anchors): 38.40 GB of BF16 3-tap anchor features (~60.2 GB full v3 trace)
plus compact per-step teacher labels:
  * Separate `trajectory_token_ids` (actual sampled/consumed teacher continuation)
    and `greedy_token_ids` (`argmax` of target logits) + exact FP32
    `trajectory_token_logits_f32` (Astra #H P0.1, `.ds41trace` v3)
  * Top-64 logit IDs & values + exact excluded-tail & full log-sum-exp
  * DSpark base logits, confidence, coarse MoE routing features (with presence flag)
  * Philox4x32 coupled Gumbel-Max target winners (aligned with `ds41_sampler.hpp` gcouple=0.8)
  * Optional frozen `layers.14` (L15) 24x256 -> 256-D pooled Engram feature (`pool_engram_l15_rows`, Astra #H P0.2).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import time
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from model_eagle3_1214 import (
    ENGRAM_L15_LAYER_IDX,
    ENGRAM_L15_POOL_SPEC_ID,
    ENGRAM_L15_POOL_SPEC_VERSION,
    ENGRAM_ROW_DIM,
    ENGRAM_ROWS_PER_LAYER,
    pool_engram_l15_rows,
)


TRACE_MAGIC = b"DS41TRAC"
TRACE_VERSION = 1
TRACE_VERSION_V2 = 2
TRACE_VERSION_V3 = 3
SUPPORTED_TRACE_VERSIONS = (TRACE_VERSION, TRACE_VERSION_V2, TRACE_VERSION_V3)
TRACE_HEADER_SIZE = 256

DEFAULT_ROLLOUT_STEPS = 8
DEFAULT_TOP_K = 64
DEFAULT_NUM_TAPS = 3
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_VOCAB_SIZE = 129280
DEFAULT_NUM_WINNER_SEEDS = 4
DEFAULT_COARSE_ROUTER_GROUPS = 8
DEFAULT_GCOUPLE = 0.8  # Aligned with include/ds41_sampler.hpp::sample_coupled_draft_token

DOMAIN_NAMES = (
    "assistant_prose",     # 25% (5M)
    "math_reasoning",      # 25% (5M)
    "source_code",         # 15% (3M)
    "file_edits_patches",  # 15% (3M)
    "dsml_parallel_tools", # 15% (3M)
    "multilingual_rare",   #  5% (1M)
)
DOMAIN_TARGET_SHARES = (0.25, 0.25, 0.15, 0.15, 0.15, 0.05)


def make_record_dtype(
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
    top_k: int = DEFAULT_TOP_K,
    num_taps: int = DEFAULT_NUM_TAPS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    num_winner_seeds: int = DEFAULT_NUM_WINNER_SEEDS,
    coarse_router_groups: int = DEFAULT_COARSE_ROUTER_GROUPS,
    engram_tap_dim: int = 0,
    version: int = TRACE_VERSION_V3,
) -> np.dtype:
    """Exact packed binary record layout for one K-token anchor (v1/v2 backward-compatible + v3)."""
    if version not in SUPPORTED_TRACE_VERSIONS:
        raise ValueError(f"Unsupported trace version: {version}")
    if rollout_steps <= 0:
        raise ValueError(f"rollout_steps must be > 0, got {rollout_steps}")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if num_taps <= 0:
        raise ValueError(f"num_taps must be > 0, got {num_taps}")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be > 0, got {hidden_size}")
    if num_winner_seeds <= 0:
        raise ValueError(f"num_winner_seeds must be > 0, got {num_winner_seeds}")
    if coarse_router_groups <= 0:
        raise ValueError(f"coarse_router_groups must be > 0, got {coarse_router_groups}")
    if engram_tap_dim < 0:
        raise ValueError(f"engram_tap_dim must be >= 0, got {engram_tap_dim}")
    if version == TRACE_VERSION and engram_tap_dim != 0:
        raise ValueError(f"Trace version 1 cannot carry non-zero engram_tap_dim={engram_tap_dim}")

    fields = [
        # 3 x BF16 [5120] target hidden taps (mean over 4 mHC streams before layers 37,38,39)
        # Stored as raw uint16 BF16 bits: 3 * 5120 * 2 = 30,720 bytes per anchor
        ("taps_bf16", np.uint16, (num_taps, hidden_size)),
        # Anchor metadata
        ("anchor_token_id", np.int32),
        ("seq_pos", np.uint64),
        ("domain_id", np.uint8),
        ("is_on_policy", np.uint8),
        ("valid_steps", np.uint8),
        ("_pad0", np.uint8),
    ]
    if version >= TRACE_VERSION_V3:
        # Astra #H P0.1: separate actual teacher trajectory vs greedy argmax + exact trajectory logit
        fields.extend(
            [
                ("trajectory_token_ids", np.int32, (rollout_steps,)),
                ("greedy_token_ids", np.int32, (rollout_steps,)),
                ("trajectory_token_logits_f32", np.float32, (rollout_steps,)),
                ("trajectory_seed", np.uint64),
                ("trajectory_temperature_f32", np.float32),
                ("trajectory_top_p_f32", np.float32),
                ("trajectory_top_k", np.int32),
                ("has_router_labels", np.uint8),
            ]
        )
    else:
        # Legacy v1/v2: single target_token_ids field (greedy argmax)
        fields.append(("target_token_ids", np.int32, (rollout_steps,)))

    fields.extend(
        [
            # Teacher top-64 logit IDs & FP16 values + exact full/tail log-sum-exp
            ("topk_token_ids", np.int32, (rollout_steps, top_k)),
            ("topk_logits_f16", np.float16, (rollout_steps, top_k)),
            ("tail_logsumexp_f32", np.float32, (rollout_steps,)),
            ("full_logsumexp_f32", np.float32, (rollout_steps,)),
            # DSpark base logits aligned to topk_token_ids (for Residual Cascade mode)
            ("dspark_topk_logits_f16", np.float16, (rollout_steps, top_k)),
            # Margins, conditional confidence, and coarse MoE route features
            ("target_winner_margin_f16", np.float16, (rollout_steps,)),
            ("draft_winner_margin_f16", np.float16, (rollout_steps,)),
            ("teacher_confidence_f16", np.float16, (rollout_steps,)),
            ("route_overlap_f16", np.float16, (rollout_steps,)),
            ("incremental_experts_f16", np.float16, (rollout_steps,)),
            ("coarse_router_probs_f16", np.float16, (rollout_steps, coarse_router_groups)),
            # Philox4x32 coupled Gumbel-Max seeds & target winners (T=1.0)
            ("winner_seeds", np.uint64, (num_winner_seeds,)),
            ("winner_token_ids", np.int32, (rollout_steps, num_winner_seeds)),
        ]
    )
    if engram_tap_dim > 0:
        # Real Fable #D / Astra #H P0.2 pooled layers.14 Engram L15 rows per step (BF16 raw uint16 bits)
        fields.append(("engram_l15_rows_bf16", np.uint16, (rollout_steps, engram_tap_dim)))
    return np.dtype(fields, align=False)


@dataclass
class TraceHeader:
    num_records: int
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS
    top_k: int = DEFAULT_TOP_K
    num_taps: int = DEFAULT_NUM_TAPS
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    vocab_size: int = DEFAULT_VOCAB_SIZE
    num_winner_seeds: int = DEFAULT_NUM_WINNER_SEEDS
    coarse_router_groups: int = DEFAULT_COARSE_ROUTER_GROUPS
    record_stride_bytes: int = 0
    domain_counts: Tuple[int, ...] = (0, 0, 0, 0, 0, 0)
    on_policy_records: int = 0
    schema_sha256: bytes = b"\x00" * 32
    engram_tap_dim: int = 0
    version: int = TRACE_VERSION_V3
    engram_pool_spec_version: int = 0

    # Header struct: 8s + 8*I + 2*Q + 6*Q + Q + 32s + I(engram_tap_dim) + I(engram_pool_spec_version) + 104s = 256 bytes
    _FMT = "<8sIIIIIIIIQQ6QQ32sII104s"

    def compute_expected_schema_sha256(self) -> bytes:
        if self.version == TRACE_VERSION:
            desc = (
                f"v{TRACE_VERSION}:K={self.rollout_steps}:topk={self.top_k}:"
                f"taps={self.num_taps}:H={self.hidden_size}:V={self.vocab_size}:"
                f"seeds={self.num_winner_seeds}:rg={self.coarse_router_groups}:"
                f"stride={self.record_stride_bytes}"
            )
        elif self.version == TRACE_VERSION_V2:
            desc = (
                f"v{TRACE_VERSION_V2}:K={self.rollout_steps}:topk={self.top_k}:"
                f"taps={self.num_taps}:H={self.hidden_size}:V={self.vocab_size}:"
                f"seeds={self.num_winner_seeds}:rg={self.coarse_router_groups}:"
                f"engram={self.engram_tap_dim}:stride={self.record_stride_bytes}"
            )
        elif self.version == TRACE_VERSION_V3:
            desc = (
                f"v{TRACE_VERSION_V3}:K={self.rollout_steps}:topk={self.top_k}:"
                f"taps={self.num_taps}:H={self.hidden_size}:V={self.vocab_size}:"
                f"seeds={self.num_winner_seeds}:rg={self.coarse_router_groups}:"
                f"engram={self.engram_tap_dim}:epool={self.engram_pool_spec_version}:"
                f"stride={self.record_stride_bytes}"
            )
        else:
            raise ValueError(f"Unsupported trace version: {self.version}")
        return hashlib.sha256(desc.encode("utf-8")).digest()

    def __post_init__(self) -> None:
        if self.engram_tap_dim > 0 and self.version == TRACE_VERSION and self.schema_sha256 == b"\x00" * 32:
            self.version = TRACE_VERSION_V2
        if (
            self.version >= TRACE_VERSION_V3
            and self.engram_tap_dim > 0
            and self.engram_pool_spec_version == 0
            and self.schema_sha256 == b"\x00" * 32
        ):
            self.engram_pool_spec_version = ENGRAM_L15_POOL_SPEC_VERSION
        if self.record_stride_bytes == 0:
            self.record_stride_bytes = make_record_dtype(
                self.rollout_steps,
                self.top_k,
                self.num_taps,
                self.hidden_size,
                self.num_winner_seeds,
                self.coarse_router_groups,
                self.engram_tap_dim,
                version=self.version,
            ).itemsize
        if self.schema_sha256 == b"\x00" * 32:
            self.schema_sha256 = self.compute_expected_schema_sha256()

    def validate(self) -> None:
        if self.version not in SUPPORTED_TRACE_VERSIONS:
            raise ValueError(f"Unsupported trace version: {self.version}")
        if self.rollout_steps <= 0 or self.top_k <= 0 or self.num_taps <= 0:
            raise ValueError(
                f"Invalid trace dimensions: rollout_steps={self.rollout_steps}, "
                f"top_k={self.top_k}, num_taps={self.num_taps}"
            )
        if self.hidden_size <= 0 or self.vocab_size <= 0:
            raise ValueError(
                f"Invalid trace model dimensions: hidden_size={self.hidden_size}, vocab_size={self.vocab_size}"
            )
        if self.top_k > self.vocab_size:
            raise ValueError(f"top_k ({self.top_k}) exceeds vocab_size ({self.vocab_size})")
        if self.num_winner_seeds <= 0 or self.coarse_router_groups <= 0:
            raise ValueError(
                f"Invalid winner/router dims: seeds={self.num_winner_seeds}, "
                f"coarse_router_groups={self.coarse_router_groups}"
            )
        if self.engram_tap_dim < 0:
            raise ValueError(f"Invalid engram_tap_dim={self.engram_tap_dim}")
        if self.version == TRACE_VERSION and self.engram_tap_dim != 0:
            raise ValueError(
                f"Trace version 1 cannot carry non-zero engram_tap_dim={self.engram_tap_dim}"
            )
        if self.engram_tap_dim == 0 and self.engram_pool_spec_version != 0:
            raise ValueError(
                f"Non-zero engram_pool_spec_version={self.engram_pool_spec_version} with engram_tap_dim=0"
            )
        if self.version >= TRACE_VERSION_V3 and self.engram_tap_dim > 0:
            if self.engram_pool_spec_version != ENGRAM_L15_POOL_SPEC_VERSION:
                raise ValueError(
                    f"Unsupported engram_pool_spec_version={self.engram_pool_spec_version} "
                    f"(expected {ENGRAM_L15_POOL_SPEC_VERSION})"
                )
        if self.num_records < 0:
            raise ValueError(f"Invalid num_records={self.num_records}")
        if self.on_policy_records < 0 or self.on_policy_records > self.num_records:
            raise ValueError(
                f"Invalid on_policy_records={self.on_policy_records} for num_records={self.num_records}"
            )
        if any(c < 0 for c in self.domain_counts) or sum(self.domain_counts) > self.num_records:
            raise ValueError(
                f"Invalid domain_counts={self.domain_counts} for num_records={self.num_records}"
            )
        expected_stride = make_record_dtype(
            self.rollout_steps,
            self.top_k,
            self.num_taps,
            self.hidden_size,
            self.num_winner_seeds,
            self.coarse_router_groups,
            self.engram_tap_dim,
            version=self.version,
        ).itemsize
        if self.record_stride_bytes != expected_stride:
            raise ValueError(
                f"Trace record stride mismatch: header={self.record_stride_bytes} != expected={expected_stride}"
            )
        expected_sha = self.compute_expected_schema_sha256()
        if self.schema_sha256 != expected_sha:
            raise ValueError(
                f"Trace schema SHA-256 mismatch: header={self.schema_sha256.hex()} != expected={expected_sha.hex()}"
            )

    def pack(self) -> bytes:
        if struct.calcsize(self._FMT) != TRACE_HEADER_SIZE:
            raise ValueError(
                f"Internal TraceHeader format size mismatch: {struct.calcsize(self._FMT)} != {TRACE_HEADER_SIZE}"
            )
        self.validate()
        dc = tuple(self.domain_counts) + (0,) * max(0, 6 - len(self.domain_counts))
        return struct.pack(
            self._FMT,
            TRACE_MAGIC,
            self.version,
            self.rollout_steps,
            self.top_k,
            self.num_taps,
            self.hidden_size,
            self.vocab_size,
            self.num_winner_seeds,
            self.coarse_router_groups,
            self.num_records,
            self.record_stride_bytes,
            dc[0], dc[1], dc[2], dc[3], dc[4], dc[5],
            self.on_policy_records,
            self.schema_sha256,
            self.engram_tap_dim,
            self.engram_pool_spec_version,
            b"\x00" * 104,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "TraceHeader":
        if len(buf) < TRACE_HEADER_SIZE:
            raise ValueError(f"Header too short: {len(buf)} < {TRACE_HEADER_SIZE}")
        vals = struct.unpack(cls._FMT, buf[:TRACE_HEADER_SIZE])
        magic, version = vals[0], vals[1]
        if magic != TRACE_MAGIC:
            raise ValueError(f"Bad trace magic: {magic!r} != {TRACE_MAGIC!r}")
        if version not in SUPPORTED_TRACE_VERSIONS:
            raise ValueError(f"Unsupported trace version: {version}")
        hdr = cls(
            rollout_steps=vals[2],
            top_k=vals[3],
            num_taps=vals[4],
            hidden_size=vals[5],
            vocab_size=vals[6],
            num_winner_seeds=vals[7],
            coarse_router_groups=vals[8],
            num_records=vals[9],
            record_stride_bytes=vals[10],
            domain_counts=tuple(vals[11:17]),
            on_policy_records=vals[17],
            schema_sha256=vals[18],
            engram_tap_dim=vals[19],
            version=version,
            engram_pool_spec_version=vals[20],
        )
        hdr.validate()
        return hdr


# ============================================================================
# Exact Philox4x32-10 Gumbel Noise (matches include/ds41_sampler.hpp bit-exact)
# ============================================================================

PHILOX_MUL0 = 0xD2511F53
PHILOX_MUL1 = 0xCD9E8D57
PHILOX_WEYL0 = 0x9E3779B9
PHILOX_WEYL1 = 0xBB67AE85
PHILOX_DS41_C3 = 0x44533431  # "DS41"


def philox4x32_gumbel_np(
    seed: np.ndarray, pos: np.ndarray, token_id: np.ndarray
) -> np.ndarray:
    """Bit-exact NumPy implementation of ds41::Philox4x32::gumbel_f64."""
    seed_u64 = np.asarray(seed, dtype=np.uint64)
    pos_u64 = np.asarray(pos, dtype=np.uint64)
    tok_u32 = np.asarray(token_id, dtype=np.uint32)

    k0 = (seed_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    k1 = (seed_u64 >> np.uint64(32)).astype(np.uint32)
    c0 = tok_u32
    c1 = (pos_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c2 = (pos_u64 >> np.uint64(32)).astype(np.uint32)
    c3 = np.full_like(c0, PHILOX_DS41_C3, dtype=np.uint32)

    c0, c1, c2, c3, k0, k1 = np.broadcast_arrays(c0, c1, c2, c3, k0, k1)
    c0, c1, c2, c3 = c0.copy(), c1.copy(), c2.copy(), c3.copy()
    k0, k1 = k0.copy(), k1.copy()

    mul0 = np.uint64(PHILOX_MUL0)
    mul1 = np.uint64(PHILOX_MUL1)
    weyl0 = np.uint32(PHILOX_WEYL0)
    weyl1 = np.uint32(PHILOX_WEYL1)
    mask32 = np.uint64(0xFFFFFFFF)

    for _ in range(10):
        p0 = mul0 * c0.astype(np.uint64)
        p1 = mul1 * c2.astype(np.uint64)
        hi0 = (p0 >> np.uint64(32)).astype(np.uint32)
        lo0 = (p0 & mask32).astype(np.uint32)
        hi1 = (p1 >> np.uint64(32)).astype(np.uint32)
        lo1 = (p1 & mask32).astype(np.uint32)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + weyl0).astype(np.uint32)
        k1 = (k1 + weyl1).astype(np.uint32)

    bits52 = (
        (c0.astype(np.uint64) << np.uint64(20))
        ^ (c1.astype(np.uint64) & np.uint64(0xFFFFF))
    ) & np.uint64((1 << 52) - 1)
    u = (bits52.astype(np.float64) + 0.5) * (1.0 / 4503599627370496.0)
    return -np.log(-np.log(u))


# ============================================================================
# TraceWriter & Memory-Mapped PyTorch Dataset
# ============================================================================


class TraceWriter:
    """Streaming writer for `.ds41trace` memory-mapped binary datasets."""

    def __init__(
        self,
        path: str,
        rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
        top_k: int = DEFAULT_TOP_K,
        num_taps: int = DEFAULT_NUM_TAPS,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        num_winner_seeds: int = DEFAULT_NUM_WINNER_SEEDS,
        coarse_router_groups: int = DEFAULT_COARSE_ROUTER_GROUPS,
        engram_tap_dim: int = 0,
        version: int = TRACE_VERSION_V3,
        engram_pool_spec_version: Optional[int] = None,
    ):
        self.path = path
        if version == TRACE_VERSION and engram_tap_dim > 0:
            version = TRACE_VERSION_V2
        if engram_pool_spec_version is None:
            engram_pool_spec_version = (
                ENGRAM_L15_POOL_SPEC_VERSION
                if (version >= TRACE_VERSION_V3 and engram_tap_dim > 0)
                else 0
            )
        self.dtype = make_record_dtype(
            rollout_steps, top_k, num_taps, hidden_size,
            num_winner_seeds, coarse_router_groups,
            engram_tap_dim=engram_tap_dim,
            version=version,
        )
        self.header = TraceHeader(
            num_records=0,
            rollout_steps=rollout_steps,
            top_k=top_k,
            num_taps=num_taps,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_winner_seeds=num_winner_seeds,
            coarse_router_groups=coarse_router_groups,
            record_stride_bytes=self.dtype.itemsize,
            engram_tap_dim=engram_tap_dim,
            version=version,
            engram_pool_spec_version=engram_pool_spec_version,
        )
        self.domain_counts = [0] * 6
        self.on_policy_records = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fp = open(path, "wb")
        self._fp.write(self.header.pack())

    def write_batch(self, records: np.ndarray) -> None:
        if records.dtype != self.dtype:
            raise ValueError(f"Record dtype mismatch: {records.dtype} != {self.dtype}")
        self._fp.write(records.tobytes())
        self.header.num_records += int(records.shape[0])
        for d in range(6):
            self.domain_counts[d] += int(np.sum(records["domain_id"] == d))
        self.on_policy_records += int(np.sum(records["is_on_policy"] != 0))

    def close(self) -> TraceHeader:
        self.header.domain_counts = tuple(self.domain_counts)
        self.header.on_policy_records = self.on_policy_records
        self._fp.seek(0)
        self._fp.write(self.header.pack())
        self._fp.flush()
        self._fp.close()
        return self.header

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class Ds41TraceDataset(Dataset):
    """Zero-copy memory-mapped `.ds41trace` dataset for EAGLE-3 training."""

    def __init__(self, path: str, start_idx: int = 0, end_idx: Optional[int] = None):
        self.path = path
        with open(path, "rb") as f:
            self.header = TraceHeader.unpack(f.read(TRACE_HEADER_SIZE))

        self.header.validate()
        self.dtype = make_record_dtype(
            self.header.rollout_steps,
            self.header.top_k,
            self.header.num_taps,
            self.header.hidden_size,
            self.header.num_winner_seeds,
            self.header.coarse_router_groups,
            engram_tap_dim=self.header.engram_tap_dim,
            version=self.header.version,
        )
        if self.dtype.itemsize != self.header.record_stride_bytes:
            raise ValueError(
                f"Trace stride mismatch for {path}: dtype={self.dtype.itemsize} != header={self.header.record_stride_bytes}"
            )

        expected_bytes = TRACE_HEADER_SIZE + self.header.num_records * self.dtype.itemsize
        actual_bytes = os.path.getsize(path)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Trace file size mismatch {path}: actual={actual_bytes} != expected={expected_bytes}"
            )

        if start_idx < 0:
            raise ValueError(f"start_idx must be >= 0, got {start_idx}")
        self._mm = np.memmap(
            path,
            dtype=self.dtype,
            mode="r",
            offset=TRACE_HEADER_SIZE,
            shape=(self.header.num_records,),
        )
        self.start_idx = start_idx
        self.end_idx = self.header.num_records if end_idx is None else min(end_idx, self.header.num_records)

    def __len__(self) -> int:
        return max(0, self.end_idx - self.start_idx)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self._mm[self.start_idx + idx]
        # Zero-copy BF16 view from uint16 raw bits
        taps_u16 = torch.from_numpy(np.array(rec["taps_bf16"], copy=True))
        taps_bf16 = taps_u16.view(torch.bfloat16)

        topk_ids_np = np.array(rec["topk_token_ids"], dtype=np.int64)
        topk_logits_np = np.array(rec["topk_logits_f16"], dtype=np.float32)

        if self.header.version >= TRACE_VERSION_V3:
            traj_ids_np = np.array(rec["trajectory_token_ids"], dtype=np.int64)
            greedy_ids_np = np.array(rec["greedy_token_ids"], dtype=np.int64)
            traj_logits_np = np.array(rec["trajectory_token_logits_f32"], dtype=np.float32)
            # Resilient fallback if an external v3 writer (e.g. tp4_teacher_extract_1214.py)
            # populated trajectory_token_ids/topk_logits_f16 without trajectory_token_logits_f32.
            if not np.any(traj_logits_np != 0.0) and np.any(topk_logits_np != 0.0):
                traj_logits_np = topk_logits_np[:, -1].copy()
                matches_tk = topk_ids_np == traj_ids_np[:, None]
                in_tk = np.any(matches_tk, axis=-1)
                if np.any(in_tk):
                    col_tk = np.argmax(matches_tk, axis=-1)
                    rows_in = np.flatnonzero(in_tk)
                    traj_logits_np[rows_in] = topk_logits_np[rows_in, col_tk[rows_in]]
            traj_seed = int(rec["trajectory_seed"])
            traj_temp = float(rec["trajectory_temperature_f32"])
            raw_top_p = float(rec["trajectory_top_p_f32"])
            traj_top_p = raw_top_p if (0.0 < raw_top_p <= 1.0) else 1.0
            traj_top_k = int(rec["trajectory_top_k"])
            has_router = bool(
                int(rec["has_router_labels"]) != 0
                or np.any(rec["coarse_router_probs_f16"] != 0)
                or np.any(rec["route_overlap_f16"] != 0)
                or np.any(rec["incremental_experts_f16"] != 0)
            )
        else:
            # Backward-compatible v1/v2 view: target_token_ids was greedy argmax
            traj_ids_np = np.array(rec["target_token_ids"], dtype=np.int64)
            greedy_ids_np = topk_ids_np[:, 0].copy()
            traj_logits_np = topk_logits_np[:, 0].copy()
            traj_seed = 0
            traj_temp = 0.0
            traj_top_p = 1.0
            traj_top_k = 0
            has_router = bool(
                np.any(rec["coarse_router_probs_f16"] != 0)
                or np.any(rec["route_overlap_f16"] != 0)
                or np.any(rec["incremental_experts_f16"] != 0)
            )

        traj_tensor = torch.from_numpy(traj_ids_np)
        greedy_tensor = torch.from_numpy(greedy_ids_np)

        item = {
            "taps": taps_bf16,
            "anchor_token_id": torch.tensor(int(rec["anchor_token_id"]), dtype=torch.long),
            "seq_pos": torch.tensor(int(rec["seq_pos"]), dtype=torch.int64),
            "domain_id": torch.tensor(int(rec["domain_id"]), dtype=torch.long),
            "is_on_policy": torch.tensor(int(rec["is_on_policy"]), dtype=torch.bool),
            "valid_steps": torch.tensor(int(rec["valid_steps"]), dtype=torch.long),
            "trajectory_token_ids": traj_tensor,
            "greedy_token_ids": greedy_tensor,
            "target_token_ids": traj_tensor,  # backward-compatible alias -> aligned trajectory
            "trajectory_token_logits": torch.from_numpy(traj_logits_np),
            "trajectory_seed": torch.tensor(traj_seed, dtype=torch.int64),
            "trajectory_temperature": torch.tensor(traj_temp, dtype=torch.float32),
            "trajectory_top_p": torch.tensor(traj_top_p, dtype=torch.float32),
            "trajectory_top_k": torch.tensor(traj_top_k, dtype=torch.int64),
            "has_router_labels": torch.tensor(has_router, dtype=torch.bool),
            "topk_token_ids": torch.from_numpy(topk_ids_np),
            "topk_logits": torch.from_numpy(topk_logits_np),
            "tail_logsumexp": torch.from_numpy(np.array(rec["tail_logsumexp_f32"], dtype=np.float32)),
            "full_logsumexp": torch.from_numpy(np.array(rec["full_logsumexp_f32"], dtype=np.float32)),
            "dspark_topk_logits": torch.from_numpy(np.array(rec["dspark_topk_logits_f16"], dtype=np.float32)),
            "target_winner_margin": torch.from_numpy(np.array(rec["target_winner_margin_f16"], dtype=np.float32)),
            "draft_winner_margin": torch.from_numpy(np.array(rec["draft_winner_margin_f16"], dtype=np.float32)),
            "teacher_confidence": torch.from_numpy(np.array(rec["teacher_confidence_f16"], dtype=np.float32)),
            "route_overlap": torch.from_numpy(np.array(rec["route_overlap_f16"], dtype=np.float32)),
            "incremental_experts": torch.from_numpy(np.array(rec["incremental_experts_f16"], dtype=np.float32)),
            "coarse_router_probs": torch.from_numpy(np.array(rec["coarse_router_probs_f16"], dtype=np.float32)),
            "winner_seeds": torch.from_numpy(np.array(rec["winner_seeds"], dtype=np.int64)),
            "winner_token_ids": torch.from_numpy(np.array(rec["winner_token_ids"], dtype=np.int64)),
        }
        if self.header.engram_tap_dim > 0:
            eng_u16 = torch.from_numpy(np.array(rec["engram_l15_rows_bf16"], copy=True))
            item["engram_l15_rows"] = eng_u16.view(torch.bfloat16)
        return item

    def get_batch(
        self,
        indices: Sequence[int],
        *,
        include_aux_fields: bool = True,
        include_dspark: bool = True,
        include_engram: bool = True,
        compact: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized batched record retrieval (1 fancy-index gather + 1 tensor conversion per field).

        When ``compact=True``, keeps integer token IDs as int32 and FP16 teacher fields as
        float16 until GPU transfer, cutting CPU conversion & pinned-memory copy overhead.
        """
        idx_arr = np.asarray(indices, dtype=np.int64) + int(self.start_idx)
        recs = self._mm[idx_arr]

        def _acopy(arr: np.ndarray, dtype=None) -> np.ndarray:
            return np.array(arr, dtype=dtype, copy=True, order="C")

        taps_bf16 = torch.from_numpy(_acopy(recs["taps_bf16"])).view(torch.bfloat16)
        idx_dt = np.int32 if compact else np.int64
        f16_dt = np.float16 if compact else np.float32

        topk_ids_np = _acopy(recs["topk_token_ids"], dtype=idx_dt)
        topk_logits_np = _acopy(recs["topk_logits_f16"], dtype=f16_dt)

        if self.header.version >= TRACE_VERSION_V3:
            traj_ids_np = _acopy(recs["trajectory_token_ids"], dtype=idx_dt)
            greedy_ids_np = _acopy(recs["greedy_token_ids"], dtype=idx_dt)
            traj_logits_np = _acopy(recs["trajectory_token_logits_f32"], dtype=np.float32)
            # Vectorized fallback if an external v3 writer left trajectory_token_logits_f32 as zeros
            zero_rows = ~np.any(traj_logits_np != 0.0, axis=1) & np.any(recs["topk_logits_f16"] != 0, axis=(1, 2))
            if np.any(zero_rows):
                zr = np.flatnonzero(zero_rows)
                tk_l_f32 = recs["topk_logits_f16"][zr].astype(np.float32)
                t_out = tk_l_f32[:, :, -1].copy()
                matches = recs["topk_token_ids"][zr] == recs["trajectory_token_ids"][zr, :, None]
                in_tk = np.any(matches, axis=-1)
                if np.any(in_tk):
                    col_tk = np.argmax(matches, axis=-1)
                    b_i, k_i = np.nonzero(in_tk)
                    t_out[b_i, k_i] = tk_l_f32[b_i, k_i, col_tk[b_i, k_i]]
                traj_logits_np[zr] = t_out
            traj_seed_np = _acopy(recs["trajectory_seed"]).view(np.int64)
            traj_temp_np = _acopy(recs["trajectory_temperature_f32"], dtype=np.float32)
            raw_top_p = _acopy(recs["trajectory_top_p_f32"], dtype=np.float32)
            traj_top_p_np = np.where((raw_top_p > 0.0) & (raw_top_p <= 1.0), raw_top_p, np.float32(1.0))
            traj_top_k_np = _acopy(recs["trajectory_top_k"], dtype=np.int64)
            if include_aux_fields:
                has_router_np = (
                    (recs["has_router_labels"] != 0)
                    | np.any(recs["coarse_router_probs_f16"] != 0, axis=(1, 2))
                    | np.any(recs["route_overlap_f16"] != 0, axis=1)
                    | np.any(recs["incremental_experts_f16"] != 0, axis=1)
                )
            else:
                has_router_np = recs["has_router_labels"] != 0
        else:
            traj_ids_np = _acopy(recs["target_token_ids"], dtype=idx_dt)
            greedy_ids_np = _acopy(topk_ids_np[:, :, 0])
            traj_logits_np = _acopy(recs["topk_logits_f16"][:, :, 0], dtype=np.float32)
            bsz = len(indices)
            traj_seed_np = np.zeros(bsz, dtype=np.int64)
            traj_temp_np = np.zeros(bsz, dtype=np.float32)
            traj_top_p_np = np.ones(bsz, dtype=np.float32)
            traj_top_k_np = np.zeros(bsz, dtype=np.int64)
            if include_aux_fields:
                has_router_np = (
                    np.any(recs["coarse_router_probs_f16"] != 0, axis=(1, 2))
                    | np.any(recs["route_overlap_f16"] != 0, axis=1)
                    | np.any(recs["incremental_experts_f16"] != 0, axis=1)
                )
            else:
                has_router_np = np.zeros(bsz, dtype=np.bool_)

        traj_t = torch.from_numpy(traj_ids_np)
        batch: Dict[str, torch.Tensor] = {
            "taps": taps_bf16,
            "anchor_token_id": torch.from_numpy(_acopy(recs["anchor_token_id"], dtype=idx_dt)),
            "seq_pos": torch.from_numpy(_acopy(recs["seq_pos"]).view(np.int64)),
            "domain_id": torch.from_numpy(_acopy(recs["domain_id"], dtype=np.int64)),
            "is_on_policy": torch.from_numpy(_acopy(recs["is_on_policy"] != 0)),
            "valid_steps": torch.from_numpy(_acopy(recs["valid_steps"], dtype=np.int64)),
            "trajectory_token_ids": traj_t,
            "greedy_token_ids": torch.from_numpy(greedy_ids_np),
            "target_token_ids": traj_t,
            "trajectory_token_logits": torch.from_numpy(traj_logits_np),
            "trajectory_seed": torch.from_numpy(traj_seed_np),
            "trajectory_temperature": torch.from_numpy(traj_temp_np),
            "trajectory_top_p": torch.from_numpy(traj_top_p_np),
            "trajectory_top_k": torch.from_numpy(traj_top_k_np),
            "has_router_labels": torch.from_numpy(_acopy(has_router_np, dtype=np.bool_)),
            "topk_token_ids": torch.from_numpy(topk_ids_np),
            "topk_logits": torch.from_numpy(topk_logits_np),
            "tail_logsumexp": torch.from_numpy(_acopy(recs["tail_logsumexp_f32"], dtype=np.float32)),
            "full_logsumexp": torch.from_numpy(_acopy(recs["full_logsumexp_f32"], dtype=np.float32)),
            "winner_seeds": torch.from_numpy(_acopy(recs["winner_seeds"]).view(np.int64)),
            "winner_token_ids": torch.from_numpy(_acopy(recs["winner_token_ids"], dtype=idx_dt)),
        }
        if include_dspark:
            batch["dspark_topk_logits"] = torch.from_numpy(
                _acopy(recs["dspark_topk_logits_f16"], dtype=f16_dt)
            )
        if include_aux_fields:
            batch["target_winner_margin"] = torch.from_numpy(
                _acopy(recs["target_winner_margin_f16"], dtype=f16_dt)
            )
            batch["draft_winner_margin"] = torch.from_numpy(
                _acopy(recs["draft_winner_margin_f16"], dtype=f16_dt)
            )
            batch["teacher_confidence"] = torch.from_numpy(
                _acopy(recs["teacher_confidence_f16"], dtype=f16_dt)
            )
            batch["route_overlap"] = torch.from_numpy(
                _acopy(recs["route_overlap_f16"], dtype=f16_dt)
            )
            batch["incremental_experts"] = torch.from_numpy(
                _acopy(recs["incremental_experts_f16"], dtype=f16_dt)
            )
            batch["coarse_router_probs"] = torch.from_numpy(
                _acopy(recs["coarse_router_probs_f16"], dtype=f16_dt)
            )
        if include_engram and self.header.engram_tap_dim > 0:
            batch["engram_l15_rows"] = torch.from_numpy(
                _acopy(recs["engram_l15_rows_bf16"])
            ).view(torch.bfloat16)
        return batch


class FastTraceBatchDataset(Dataset):
    """Multi-shard batched trace dataset using `__getitems__` + vectorized NumPy reads.

    Pair with ``collate_fn=passthrough_trace_collate`` in ``DataLoader`` to eliminate
    per-sample dict construction and ``torch.stack`` collation overhead.
    """

    def __init__(
        self,
        shards: Sequence[Ds41TraceDataset],
        *,
        include_aux_fields: bool = True,
        include_dspark: bool = True,
        include_engram: bool = True,
        compact: bool = True,
        subset_indices: Optional[Sequence[int]] = None,
    ):
        if not shards:
            raise ValueError("FastTraceBatchDataset requires at least one Ds41TraceDataset shard")
        self.shards = list(shards)
        self.include_aux_fields = bool(include_aux_fields)
        self.include_dspark = bool(include_dspark)
        self.include_engram = bool(include_engram)
        self.compact = bool(compact)
        cum = []
        total = 0
        for s in self.shards:
            total += len(s)
            cum.append(total)
        self.cumulative_sizes = np.asarray(cum, dtype=np.int64)
        self.total_len = total
        self.subset_indices = (
            np.asarray(subset_indices, dtype=np.int64) if subset_indices is not None else None
        )

    def __len__(self) -> int:
        return int(len(self.subset_indices)) if self.subset_indices is not None else self.total_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g_idx = int(self.subset_indices[idx]) if self.subset_indices is not None else int(idx)
        shard_idx = int(np.searchsorted(self.cumulative_sizes, g_idx, side="right"))
        prev = int(self.cumulative_sizes[shard_idx - 1]) if shard_idx > 0 else 0
        return self.shards[shard_idx][g_idx - prev]

    def __getitems__(self, indices: Sequence[int]) -> Dict[str, torch.Tensor]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if self.subset_indices is not None:
            idx_arr = self.subset_indices[idx_arr]
        if len(self.shards) == 1:
            return self.shards[0].get_batch(
                idx_arr,
                include_aux_fields=self.include_aux_fields,
                include_dspark=self.include_dspark,
                include_engram=self.include_engram,
                compact=self.compact,
            )

        shard_ids = np.searchsorted(self.cumulative_sizes, idx_arr, side="right")
        uniq_shards = np.unique(shard_ids)
        if uniq_shards.size == 1:
            s_i = int(uniq_shards[0])
            prev = int(self.cumulative_sizes[s_i - 1]) if s_i > 0 else 0
            return self.shards[s_i].get_batch(
                idx_arr - prev,
                include_aux_fields=self.include_aux_fields,
                include_dspark=self.include_dspark,
                include_engram=self.include_engram,
                compact=self.compact,
            )

        n_total = int(idx_arr.shape[0])
        out: Dict[str, torch.Tensor] = {}
        for s_i in uniq_shards.tolist():
            pos = np.flatnonzero(shard_ids == s_i)
            prev = int(self.cumulative_sizes[s_i - 1]) if s_i > 0 else 0
            sub = self.shards[s_i].get_batch(
                idx_arr[pos] - prev,
                include_aux_fields=self.include_aux_fields,
                include_dspark=self.include_dspark,
                include_engram=self.include_engram,
                compact=self.compact,
            )
            pos_t = torch.from_numpy(pos)
            for k, v in sub.items():
                if k == "target_token_ids":
                    continue
                if k not in out:
                    out[k] = torch.empty((n_total,) + tuple(v.shape[1:]), dtype=v.dtype)
                out[k].index_copy_(0, pos_t, v)
        if "trajectory_token_ids" in out:
            out["target_token_ids"] = out["trajectory_token_ids"]
        return out


def passthrough_trace_collate(batch):
    """Collate function for FastTraceBatchDataset (already returns a collated batch dict)."""
    if isinstance(batch, dict):
        return batch
    from torch.utils.data._utils.collate import default_collate

    return default_collate(batch)


# ============================================================================
# Live Target Teacher Trace Extraction Helper (4x Spark TP4 Deployment)
# ============================================================================


def _exact_logsumexp_1d(vals_f64: np.ndarray) -> float:
    """Exact log-sum-exp directly over a 1D float64 array (no subtraction cancellation)."""
    if vals_f64.size == 0:
        return float("-inf")
    m = float(np.max(vals_f64))
    if not np.isfinite(m):
        return m
    return float(m + np.log(np.sum(np.exp(vals_f64 - m))))


def _topk_deterministic_ascending_id(
    logits_f64: np.ndarray, top_k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Select top-k logits descending with strict deterministic ascending token-ID tie-breaking."""
    vocab = logits_f64.shape[0]
    if top_k <= 0 or top_k > vocab:
        raise ValueError(f"top_k ({top_k}) must be in [1, {vocab}]")
    if top_k == vocab:
        ids = np.arange(vocab, dtype=np.int64)
        order = np.lexsort((ids, -logits_f64))
        sel_ids = ids[order]
        return logits_f64[sel_ids], sel_ids

    # Exact O(V) selection with deterministic tie-breaking at the k-th threshold
    thresh = float(np.partition(logits_f64, vocab - top_k)[vocab - top_k])
    gt_ids = np.flatnonzero(logits_f64 > thresh)
    eq_ids = np.flatnonzero(logits_f64 == thresh)  # ascending token IDs
    need = top_k - gt_ids.size
    cand_ids = np.concatenate([gt_ids, eq_ids[:need]])
    cand_vals = logits_f64[cand_ids]
    order = np.lexsort((cand_ids, -cand_vals))
    sel_ids = cand_ids[order].astype(np.int64)
    return cand_vals[order], sel_ids


def build_anchor_record_from_teacher(
    taps_l37_38_39: torch.Tensor,  # [3, 4, 5120] or [3, 5120]
    anchor_token_id: int,
    seq_pos: int,
    target_logits_k: torch.Tensor,  # [K, V] FP32/BF16 exact teacher logits
    dspark_logits_k: Optional[torch.Tensor] = None,  # [K, V] optional DSpark logits
    route_overlap_k: Optional[torch.Tensor] = None,  # [K]
    inc_experts_k: Optional[torch.Tensor] = None,    # [K]
    coarse_router_k: Optional[torch.Tensor] = None,  # [K, 8]
    engram_l15_rows_k: Optional[torch.Tensor] = None,  # [K, 256] pooled or [K, 24, 256] raw layers.14 rows
    domain_id: int = 0,
    is_on_policy: bool = False,
    valid_steps: Optional[int] = None,
    winner_seeds: Sequence[int] = (1001, 2002, 3003, 4004),
    winner_temperature: float = 1.0,
    top_k: int = DEFAULT_TOP_K,
    trajectory_token_ids_k: Optional[Sequence[int]] = None,
    trajectory_seed: int = 0,
    trajectory_temperature: float = 0.0,
    trajectory_top_p: float = 1.0,
    trajectory_top_k: int = 0,
    engram_present_mask_k: Optional[torch.Tensor] = None,
    version: int = TRACE_VERSION_V3,
) -> np.ndarray:
    """Convert one live K-step teacher rollout into a packed `.ds41trace` record.

    Astra #H P0.1 / P0.2 guarantees:
      * Stores `trajectory_token_ids` (actual tokens consumed by teacher) separately
        from `greedy_token_ids` (`argmax` of target logits), plus the exact FP32
        teacher logit of each trajectory token (`trajectory_token_logits_f32`).
      * If `engram_l15_rows_k` is passed as raw `[K, 24, 256]` layers.14 Engram rows,
        applies the frozen deterministic `pool_engram_l15_rows()` reduction
        (`ds41_engram_l14_24x256_mean_fp32_bf16_v1`) to produce `[K, 256]` BF16.
    """
    if target_logits_k.ndim != 2:
        raise ValueError(f"target_logits_k must be 2D [K, V], got {tuple(target_logits_k.shape)}")
    k_steps, vocab_size = int(target_logits_k.shape[0]), int(target_logits_k.shape[1])
    if top_k < 2 or top_k > vocab_size:
        raise ValueError(f"top_k ({top_k}) must be in [2, {vocab_size}]")
    if not np.isfinite(winner_temperature) or winner_temperature < 0.0:
        raise ValueError(f"winner_temperature must be finite and >= 0, got {winner_temperature}")
    if not np.isfinite(trajectory_temperature) or trajectory_temperature < 0.0:
        raise ValueError(
            f"trajectory_temperature must be finite and >= 0, got {trajectory_temperature}"
        )
    if not np.isfinite(trajectory_top_p) or not (0.0 < trajectory_top_p <= 1.0):
        raise ValueError(f"trajectory_top_p must be in (0, 1], got {trajectory_top_p}")
    if trajectory_top_k < 0:
        raise ValueError(f"trajectory_top_k must be >= 0, got {trajectory_top_k}")

    if taps_l37_38_39.ndim == 3:
        taps_mean = taps_l37_38_39.float().mean(dim=1)  # mean over 4 mHC streams
    elif taps_l37_38_39.ndim == 2:
        taps_mean = taps_l37_38_39.float()
    else:
        raise ValueError(f"taps_l37_38_39 must be 2D or 3D, got {tuple(taps_l37_38_39.shape)}")
    if not torch.isfinite(taps_mean).all():
        raise ValueError("taps_l37_38_39 contains non-finite values")

    taps_bf16_u16 = (
        taps_mean.to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy()
    )

    logits_f64 = target_logits_k.detach().to(dtype=torch.float64, device="cpu").numpy()
    if not np.isfinite(logits_f64).all():
        raise ValueError("target_logits_k contains non-finite values")

    topk_ids_np = np.zeros((k_steps, top_k), dtype=np.int64)
    topk_vals_np = np.zeros((k_steps, top_k), dtype=np.float64)
    full_lse_np = np.zeros(k_steps, dtype=np.float64)
    tail_lse_np = np.zeros(k_steps, dtype=np.float64)

    for d in range(k_steps):
        row = logits_f64[d]
        full_lse_np[d] = _exact_logsumexp_1d(row)
        vals_d, ids_d = _topk_deterministic_ascending_id(row, top_k=top_k)
        topk_vals_np[d] = vals_d
        topk_ids_np[d] = ids_d
        # Exact excluded-tail logsumexp directly over excluded vocabulary entries (no 1e-6 floor)
        excl_mask = np.ones(vocab_size, dtype=bool)
        excl_mask[ids_d] = False
        tail_lse_np[d] = _exact_logsumexp_1d(row[excl_mask])

    greedy_ids_np = topk_ids_np[:, 0]
    if trajectory_token_ids_k is not None:
        traj_ids_np = np.asarray(trajectory_token_ids_k, dtype=np.int64)
        if traj_ids_np.shape != (k_steps,):
            raise ValueError(
                f"trajectory_token_ids_k shape {traj_ids_np.shape} != ({k_steps},)"
            )
        if np.any(traj_ids_np < 0) or np.any(traj_ids_np >= vocab_size):
            raise ValueError(
                f"trajectory_token_ids_k contains token IDs outside [0, {vocab_size})"
            )
    else:
        traj_ids_np = greedy_ids_np.copy()

    traj_logits_np = logits_f64[np.arange(k_steps), traj_ids_np].astype(np.float32)
    margins_np = topk_vals_np[:, 0] - topk_vals_np[:, 1]
    conf_np = np.exp(np.minimum(topk_vals_np[:, 0] - full_lse_np, 0.0))

    if dspark_logits_k is not None:
        ds_cpu = dspark_logits_k.detach().to(dtype=torch.float64, device="cpu").numpy()
        if ds_cpu.shape != (k_steps, vocab_size):
            raise ValueError(
                f"dspark_logits_k shape {ds_cpu.shape} != {(k_steps, vocab_size)}"
            )
        if not np.isfinite(ds_cpu).all():
            raise ValueError("dspark_logits_k contains non-finite values")
        ds_topk_np = np.take_along_axis(ds_cpu, topk_ids_np, axis=-1)
        ds_sorted = np.sort(ds_topk_np, axis=-1)
        ds_margins_np = ds_sorted[:, -1] - ds_sorted[:, -2]
    else:
        ds_topk_np = np.zeros_like(topk_vals_np)
        ds_margins_np = np.zeros_like(margins_np)

    # Compute EXACT full-vocabulary Philox4x32 Gumbel-Max winners across all [0..V-1] tokens
    # with deterministic ascending token-ID tie-breaking (np.argmax returns first/smallest ID).
    seeds_arr = np.asarray(winner_seeds, dtype=np.uint64)
    winner_ids = np.zeros((k_steps, len(seeds_arr)), dtype=np.int32)
    if winner_temperature == 0.0:
        winner_ids[:] = greedy_ids_np[:, None].astype(np.int32)
    else:
        all_tok_ids = np.arange(vocab_size, dtype=np.uint32)
        inv_temp = 1.0 / float(winner_temperature)
        for d in range(k_steps):
            pos_d = np.uint64(seq_pos + d)
            scaled_logits = logits_f64[d] * inv_temp  # [V]
            for s_idx, seed_val in enumerate(seeds_arr):
                g_full = philox4x32_gumbel_np(seed_val, pos_d, all_tok_ids)  # [V]
                scores_full = scaled_logits + g_full
                winner_ids[d, s_idx] = int(np.argmax(scores_full))

    engram_tap_dim = 0
    engram_bf16_u16 = None
    if engram_l15_rows_k is not None:
        eng_t = engram_l15_rows_k.detach().cpu()
        if eng_t.ndim == 3:
            if int(eng_t.shape[0]) != k_steps:
                raise ValueError(
                    f"engram_l15_rows_k raw shape must be [{k_steps}, {ENGRAM_ROWS_PER_LAYER}, {ENGRAM_ROW_DIM}], "
                    f"got {tuple(eng_t.shape)}"
                )
            eng_bf16 = pool_engram_l15_rows(eng_t, present_mask=engram_present_mask_k)
        elif eng_t.ndim == 2 and int(eng_t.shape[0]) == k_steps:
            eng_f32 = eng_t.float()
            if not torch.isfinite(eng_f32).all():
                raise ValueError("engram_l15_rows_k contains non-finite values")
            eng_bf16 = eng_f32.to(torch.bfloat16)
        else:
            raise ValueError(
                f"engram_l15_rows_k must have shape [{k_steps}, D] or "
                f"[{k_steps}, {ENGRAM_ROWS_PER_LAYER}, {ENGRAM_ROW_DIM}], got {tuple(eng_t.shape)}"
            )
        engram_tap_dim = int(eng_bf16.shape[1])
        engram_bf16_u16 = eng_bf16.contiguous().view(torch.uint16).numpy()

    if version == TRACE_VERSION and engram_tap_dim > 0:
        version = TRACE_VERSION_V2

    dtype = make_record_dtype(
        rollout_steps=k_steps,
        top_k=top_k,
        num_taps=int(taps_mean.shape[0]),
        hidden_size=int(taps_mean.shape[1]),
        num_winner_seeds=len(seeds_arr),
        engram_tap_dim=engram_tap_dim,
        version=version,
    )
    rec = np.zeros(1, dtype=dtype)
    rec["taps_bf16"][0] = taps_bf16_u16
    rec["anchor_token_id"][0] = int(anchor_token_id)
    rec["seq_pos"][0] = np.uint64(seq_pos)
    rec["domain_id"][0] = np.uint8(domain_id)
    rec["is_on_policy"][0] = np.uint8(1 if is_on_policy else 0)
    rec["valid_steps"][0] = np.uint8(k_steps if valid_steps is None else valid_steps)
    if version >= TRACE_VERSION_V3:
        rec["trajectory_token_ids"][0] = traj_ids_np.astype(np.int32)
        rec["greedy_token_ids"][0] = greedy_ids_np.astype(np.int32)
        rec["trajectory_token_logits_f32"][0] = traj_logits_np
        rec["trajectory_seed"][0] = np.uint64(trajectory_seed)
        rec["trajectory_temperature_f32"][0] = np.float32(trajectory_temperature)
        rec["trajectory_top_p_f32"][0] = np.float32(trajectory_top_p)
        rec["trajectory_top_k"][0] = np.int32(trajectory_top_k)
        has_router = (
            route_overlap_k is not None
            or inc_experts_k is not None
            or coarse_router_k is not None
        )
        rec["has_router_labels"][0] = np.uint8(1 if has_router else 0)
    else:
        rec["target_token_ids"][0] = traj_ids_np.astype(np.int32)
    rec["topk_token_ids"][0] = topk_ids_np.astype(np.int32)
    rec["topk_logits_f16"][0] = topk_vals_np.astype(np.float16)
    rec["tail_logsumexp_f32"][0] = tail_lse_np.astype(np.float32)
    rec["full_logsumexp_f32"][0] = full_lse_np.astype(np.float32)
    rec["dspark_topk_logits_f16"][0] = ds_topk_np.astype(np.float16)
    rec["target_winner_margin_f16"][0] = margins_np.astype(np.float16)
    rec["draft_winner_margin_f16"][0] = ds_margins_np.astype(np.float16)
    rec["teacher_confidence_f16"][0] = conf_np.astype(np.float16)
    if route_overlap_k is not None:
        rec["route_overlap_f16"][0] = route_overlap_k.float().cpu().numpy().astype(np.float16)
    if inc_experts_k is not None:
        rec["incremental_experts_f16"][0] = inc_experts_k.float().cpu().numpy().astype(np.float16)
    if coarse_router_k is not None:
        rec["coarse_router_probs_f16"][0] = coarse_router_k.float().cpu().numpy().astype(np.float16)
    rec["winner_seeds"][0] = seeds_arr
    rec["winner_token_ids"][0] = winner_ids
    if engram_bf16_u16 is not None:
        rec["engram_l15_rows_bf16"][0] = engram_bf16_u16
    return rec


# ============================================================================
# Synthetic Demo Generator (for immediate E2E extract -> train -> export test)
# ============================================================================


def generate_synthetic_trace_file(
    out_path: str,
    num_anchors: int = 512,
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
    top_k: int = DEFAULT_TOP_K,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    seed: int = 1214,
    active_vocab_pool: int = 512,
    engram_tap_dim: int = 0,
    version: int = TRACE_VERSION_V3,
    sampled_fraction: float = 0.35,
    sampled_temperature: float = 1.0,
) -> TraceHeader:
    """Generate a learnable synthetic `.ds41trace` dataset with real low-rank dynamics.

    A compact latent teacher projects a 64-dim latent state into 3x5120 BF16
    hidden taps and evolves causally over K steps (8 or 16) so the EAGLE-3
    drafter can genuinely learn to predict next tokens, top-64 logits, DSpark
    residuals, Philox4x32 Gumbel-Max winners, analytical Shared-Gumbel agreement,
    frozen layers.14 Engram L15 features, and MoE router features.

    For v3 traces, `sampled_fraction` of anchors follow a genuine Philox4x32 T=1
    sampled trajectory so `trajectory_token_ids` and `greedy_token_ids` diverge
    realistically while remaining causally aligned with subsequent teacher logits
    and Engram L15 rows (Astra #H P0.1).
    """
    if version == TRACE_VERSION and engram_tap_dim > 0:
        version = TRACE_VERSION_V2
    rng = np.random.default_rng(seed)
    latent_dim = 64

    # Fixed synthetic teacher projections (deterministic given seed)
    w_tap = rng.standard_normal((latent_dim, 3 * hidden_size), dtype=np.float32) * (1.0 / np.sqrt(latent_dim))
    w_step = rng.standard_normal((latent_dim, latent_dim), dtype=np.float32) * (0.85 / np.sqrt(latent_dim))
    w_tok_emb = rng.standard_normal((active_vocab_pool, latent_dim), dtype=np.float32) * 0.4
    w_vocab = rng.standard_normal((latent_dim, active_vocab_pool), dtype=np.float32) * (2.5 / np.sqrt(latent_dim))
    w_router = rng.standard_normal((latent_dim, DEFAULT_COARSE_ROUTER_GROUPS), dtype=np.float32) * 0.6

    # When engram_tap_dim == 256, simulate 24 physical layers.14 rows (3 orders x 8 heads)
    # and reduce through the frozen pool_engram_l15_rows() spec bit-for-bit!
    engram_raw_24_table = (
        rng.standard_normal((active_vocab_pool, ENGRAM_ROWS_PER_LAYER, ENGRAM_ROW_DIM), dtype=np.float32) * 0.25
        if engram_tap_dim == ENGRAM_ROW_DIM
        else None
    )
    engram_table = (
        rng.standard_normal((active_vocab_pool, engram_tap_dim), dtype=np.float32) * 0.25
        if (engram_tap_dim > 0 and engram_tap_dim != ENGRAM_ROW_DIM)
        else None
    )

    # Map compact active pool onto real 129,280 DS4.1 vocab IDs in sorted ascending order
    pool_token_ids = np.sort(
        rng.choice(vocab_size, size=active_vocab_pool, replace=False).astype(np.int32)
    )

    dtype = make_record_dtype(
        rollout_steps=rollout_steps,
        top_k=top_k,
        num_taps=3,
        hidden_size=hidden_size,
        num_winner_seeds=DEFAULT_NUM_WINNER_SEEDS,
        engram_tap_dim=engram_tap_dim,
        version=version,
    )

    domain_probs = np.array(DOMAIN_TARGET_SHARES, dtype=np.float64)
    batch_size = min(64, num_anchors)

    with TraceWriter(
        out_path,
        rollout_steps=rollout_steps,
        top_k=top_k,
        num_taps=3,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        engram_tap_dim=engram_tap_dim,
        version=version,
    ) as writer:
        written = 0
        while written < num_anchors:
            cur_b = min(batch_size, num_anchors - written)
            recs = np.zeros(cur_b, dtype=dtype)

            z = rng.standard_normal((cur_b, latent_dim), dtype=np.float32)
            # Project z -> 3x5120 BF16 taps
            taps_f32 = (z @ w_tap).reshape(cur_b, 3, hidden_size)
            taps_u16 = torch.from_numpy(taps_f32).to(torch.bfloat16).view(torch.uint16).numpy()
            recs["taps_bf16"] = taps_u16

            anchor_local = rng.integers(0, active_vocab_pool, size=cur_b)
            recs["anchor_token_id"] = pool_token_ids[anchor_local]
            recs["seq_pos"] = rng.integers(16, 8192, size=cur_b, dtype=np.uint64)
            recs["domain_id"] = rng.choice(6, size=cur_b, p=domain_probs).astype(np.uint8)
            is_sampled = (rng.random(cur_b) < sampled_fraction) if version >= TRACE_VERSION_V3 else np.zeros(cur_b, dtype=bool)
            recs["is_on_policy"] = (
                is_sampled.astype(np.uint8)
                if version >= TRACE_VERSION_V3
                else (rng.random(cur_b) < 0.20).astype(np.uint8)
            )
            recs["valid_steps"] = np.full(cur_b, rollout_steps, dtype=np.uint8)

            seeds = rng.integers(1, 2**62, size=(cur_b, DEFAULT_NUM_WINNER_SEEDS), dtype=np.uint64)
            recs["winner_seeds"] = seeds

            traj_seeds = np.where(is_sampled, seeds[:, 0], np.uint64(0)).astype(np.uint64)
            traj_temps = np.where(is_sampled, np.float32(sampled_temperature), np.float32(0.0)).astype(np.float32)
            if version >= TRACE_VERSION_V3:
                recs["trajectory_seed"] = traj_seeds
                recs["trajectory_temperature_f32"] = traj_temps
                recs["trajectory_top_p_f32"] = np.ones(cur_b, dtype=np.float32)
                recs["trajectory_top_k"] = np.zeros(cur_b, dtype=np.int32)
                recs["has_router_labels"] = np.ones(cur_b, dtype=np.uint8)

            cur_tok = anchor_local
            cur_z = z
            for d in range(rollout_steps):
                if engram_raw_24_table is not None:
                    raw_24 = torch.from_numpy(engram_raw_24_table[cur_tok])  # [B, 24, 256]
                    pooled_bf16 = pool_engram_l15_rows(raw_24)               # [B, 256] BF16 (frozen P0.2 spec)
                    recs["engram_l15_rows_bf16"][:, d] = pooled_bf16.view(torch.uint16).numpy()
                elif engram_table is not None:
                    eng_f32 = engram_table[cur_tok]
                    recs["engram_l15_rows_bf16"][:, d] = (
                        torch.from_numpy(eng_f32).to(torch.bfloat16).view(torch.uint16).numpy()
                    )
                cur_z = np.tanh(cur_z @ w_step + w_tok_emb[cur_tok])
                logits_pool = (cur_z @ w_vocab).astype(np.float64)  # [B, active_vocab_pool]

                topk_local = np.zeros((cur_b, top_k), dtype=np.int64)
                topk_vals = np.zeros((cur_b, top_k), dtype=np.float64)
                tail_lse = np.zeros(cur_b, dtype=np.float64)
                full_lse = np.zeros(cur_b, dtype=np.float64)
                rest_vocab = vocab_size - active_vocab_pool
                rest_lse = (-8.0 + np.log(float(rest_vocab))) if rest_vocab > 0 else float("-inf")

                for b_i in range(cur_b):
                    vals_b, local_b = _topk_deterministic_ascending_id(logits_pool[b_i], top_k=top_k)
                    topk_vals[b_i] = vals_b
                    topk_local[b_i] = local_b
                    excl_mask = np.ones(active_vocab_pool, dtype=bool)
                    excl_mask[local_b] = False
                    excl_pool_lse = _exact_logsumexp_1d(logits_pool[b_i, excl_mask])
                    tail_lse[b_i] = float(np.logaddexp(excl_pool_lse, rest_lse))
                    topk_lse_b = _exact_logsumexp_1d(vals_b)
                    full_lse[b_i] = float(np.logaddexp(topk_lse_b, tail_lse[b_i]))

                topk_global = pool_token_ids[topk_local]

                # Simulated noisy DSpark base logits (correlated with teacher, lower sharpness)
                dspark_vals = 0.65 * topk_vals.astype(np.float32) + rng.normal(0.0, 0.7, size=topk_vals.shape).astype(np.float32)

                # Exact Philox4x32 Gumbel-Max winners at T=1.0 over active pool (sorted ascending ID for deterministic tie-break)
                pos_d = recs["seq_pos"] + np.uint64(d)
                g = philox4x32_gumbel_np(
                    seeds[:, :, None],                            # [B, S, 1]
                    pos_d[:, None, None],                         # [B, 1, 1]
                    pool_token_ids[None, None, :].astype(np.uint32),  # [1, 1, pool] ascending IDs
                )
                scores = logits_pool[:, None, :] + g
                win_col = np.argmax(scores, axis=-1)  # [B, S] deterministic ascending ID tie-break
                recs["winner_token_ids"][:, d] = pool_token_ids[win_col]

                # Sampled trajectory follows actual Philox4x32 sampled token (seed 0 at sampled_temperature);
                # greedy trajectory follows topk_local[:, 0].
                if version >= TRACE_VERSION_V3 and sampled_temperature > 0.0 and np.any(is_sampled):
                    if abs(sampled_temperature - 1.0) < 1e-6:
                        sampled_local = win_col[:, 0]
                    else:
                        s_scores = logits_pool / float(sampled_temperature) + g[:, 0, :]
                        sampled_local = np.argmax(s_scores, axis=-1)
                    traj_local = np.where(is_sampled, sampled_local, topk_local[:, 0])
                else:
                    traj_local = topk_local[:, 0]

                traj_global = pool_token_ids[traj_local]
                traj_logit_vals = logits_pool[np.arange(cur_b), traj_local].astype(np.float32)

                if version >= TRACE_VERSION_V3:
                    recs["trajectory_token_ids"][:, d] = traj_global
                    recs["greedy_token_ids"][:, d] = topk_global[:, 0]
                    recs["trajectory_token_logits_f32"][:, d] = traj_logit_vals
                else:
                    recs["target_token_ids"][:, d] = topk_global[:, 0]
                recs["topk_token_ids"][:, d] = topk_global
                recs["topk_logits_f16"][:, d] = topk_vals.astype(np.float16)
                recs["tail_logsumexp_f32"][:, d] = tail_lse.astype(np.float32)
                recs["full_logsumexp_f32"][:, d] = full_lse.astype(np.float32)
                recs["dspark_topk_logits_f16"][:, d] = dspark_vals.astype(np.float16)
                recs["target_winner_margin_f16"][:, d] = (topk_vals[:, 0] - topk_vals[:, 1]).astype(np.float16)
                ds_s = np.sort(dspark_vals, axis=-1)
                recs["draft_winner_margin_f16"][:, d] = (ds_s[:, -1] - ds_s[:, -2]).astype(np.float16)
                recs["teacher_confidence_f16"][:, d] = np.exp(np.minimum(topk_vals[:, 0] - full_lse, 0.0)).astype(np.float16)

                # Coarse router targets
                r_logits = cur_z @ w_router
                r_logits = r_logits - r_logits.max(axis=-1, keepdims=True)
                r_probs = np.exp(r_logits)
                r_probs /= r_probs.sum(axis=-1, keepdims=True)
                recs["coarse_router_probs_f16"][:, d] = r_probs.astype(np.float16)
                recs["route_overlap_f16"][:, d] = np.clip(0.5 + 0.35 * r_probs.max(axis=-1), 0.0, 1.0).astype(np.float16)
                recs["incremental_experts_f16"][:, d] = np.clip(1.0 - recs["route_overlap_f16"][:, d].astype(np.float32), 0.0, 1.0).astype(np.float16)

                # Advance teacher state along the TRUE trajectory token (Astra #H P0.1!)
                cur_tok = traj_local

            writer.write_batch(recs)
            written += cur_b

    return writer.header


def print_dataset_budget_summary(
    num_tokens: int = 20_000_000,
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
    engram_tap_dim: int = 0,
) -> None:
    dt = make_record_dtype(rollout_steps=rollout_steps, engram_tap_dim=engram_tap_dim, version=TRACE_VERSION_V3)
    anchors = num_tokens // rollout_steps
    taps_bytes = anchors * (DEFAULT_NUM_TAPS * DEFAULT_HIDDEN_SIZE * 2)
    total_bytes = TRACE_HEADER_SIZE + anchors * dt.itemsize
    print(f"=== .ds41trace v3 Storage Budget ({num_tokens:,} tokens / {anchors:,} anchors, K={rollout_steps}, engram_dim={engram_tap_dim}) ===")
    print(f"  Record stride             : {dt.itemsize:,} bytes")
    print(f"  3-tap BF16 anchor features: {taps_bytes / 1e9:.2f} GB ({taps_bytes:,} bytes)")
    print(f"  Full .ds41trace w/ labels : {total_bytes / 1e9:.2f} GB ({total_bytes:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="DS4.1 EAGLE-3 Teacher Trace Extractor & Synthetic Demo")
    ap.add_argument("--synthetic-demo", action="store_true", help="Generate synthetic .ds41trace file for E2E verification")
    ap.add_argument("--out", type=str, default="/tmp/ds41_eagle3_demo.ds41trace", help="Output .ds41trace path")
    ap.add_argument("--num-anchors", type=int, default=512, help="Number of K-token anchors to generate")
    ap.add_argument("--rollout-steps", type=int, default=DEFAULT_ROLLOUT_STEPS, help="Rollout length K per anchor (e.g., 8 or 16)")
    ap.add_argument("--seed", type=int, default=1214, help="PRNG seed")
    ap.add_argument("--engram-tap-dim", type=int, default=0, help="Optional Engram L15 tap dim (256 for frozen layers.14 24x256->256 pooling)")
    ap.add_argument("--budget-info", action="store_true", help="Print 20M-token storage budget")
    args = ap.parse_args()

    if args.budget_info or not args.synthetic_demo:
        print_dataset_budget_summary(
            20_000_000, rollout_steps=args.rollout_steps, engram_tap_dim=args.engram_tap_dim
        )

    if args.synthetic_demo:
        t0 = time.perf_counter()
        hdr = generate_synthetic_trace_file(
            out_path=args.out,
            num_anchors=args.num_anchors,
            rollout_steps=args.rollout_steps,
            seed=args.seed,
            engram_tap_dim=args.engram_tap_dim,
        )
        dt = time.perf_counter() - t0
        ds = Ds41TraceDataset(args.out)
        sample = ds[0]
        print(
            f"[extract_teacher_traces] Wrote {hdr.num_records} anchors "
            f"(v{hdr.version}, K={hdr.rollout_steps}, engram_dim={hdr.engram_tap_dim}, "
            f"epool_spec=v{hdr.engram_pool_spec_version}, "
            f"{hdr.num_records * hdr.rollout_steps:,} supervised tokens) -> {args.out} "
            f"({os.path.getsize(args.out) / 1e6:.2f} MB) in {dt:.2f}s"
        )
        print(
            f"  Verified memmap read: taps={tuple(sample['taps'].shape)} ({sample['taps'].dtype}), "
            f"traj={tuple(sample['trajectory_token_ids'].shape)}, "
            f"greedy={tuple(sample['greedy_token_ids'].shape)}, "
            f"topk={tuple(sample['topk_token_ids'].shape)}, "
            f"winners={tuple(sample['winner_token_ids'].shape)}"
        )


if __name__ == "__main__":
    main()

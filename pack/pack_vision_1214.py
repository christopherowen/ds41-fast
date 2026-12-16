#!/usr/bin/env python3
"""Clean-room Vision Packer for DeepSeek-V4.1-Flash-1214 -> vision_1214.ds41 (rank 0).

Extracts ONLY the 266 native BF16 ViT + 3x3 Aligner + delimiter tensors
(~963.1 MiB total) from a DeepSeek-V4.1-Flash-1214 Hugging Face checkpoint,
natively handling 1214's co-sharded ViT layout (vision.blocks.0..31 spread across
model-00003..00034-of-00048.safetensors alongside layers.0..31) by seeking directly
to each tensor's byte span via model.safetensors.index.json weight_map.

Output format is standard DS41PACK v1 (64 KiB O_DIRECT aligned, 256 B tensor aligned,
per-tensor SHA-256 digests, SEC_VISION_VIT = 6).

Usage:
  # Audit vision tensors from index.json without reading weights:
  python3 pack/pack_vision_1214.py --model-dir ~/models/DeepSeek-V4.1-Flash-1214 --dry-run

  # Pack vision_1214.ds41 from local HF checkpoint and verify:
  python3 pack/pack_vision_1214.py --model-dir ~/models/DeepSeek-V4.1-Flash-1214 \
      --out ~/models/ds41-pack-tp4/vision_1214.ds41 --verify

  # Generate a small synthetic deterministic vision_1214.ds41 for unit tests:
  python3 pack/pack_vision_1214.py --synthetic --out /tmp/vision_synth.ds41 --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp

# Exact DeepSeek-V4.1-Flash-1214 vision_config constants
VISION_NUM_LAYERS = 32
VISION_HIDDEN = 1024
VISION_NUM_HEADS = 16
VISION_HEAD_DIM = 64
VISION_INTER = 2816
VISION_PATCH_SIZE = 14
VISION_PATCH_DIM = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 588
VISION_DOWNSAMPLE_RATIO = 3
ALIGNER_IN_DIM = VISION_HIDDEN * VISION_DOWNSAMPLE_RATIO * VISION_DOWNSAMPLE_RATIO  # 9216
TEXT_HIDDEN = 5120
EXPECTED_NUM_TENSORS = 266


def expected_vision_tensor_specs() -> List[Tuple[str, Tuple[int, ...]]]:
    """Canonical ordered list of all 266 BF16 tensors in DeepSeek-V4.1-Flash-1214 vision."""
    specs: List[Tuple[str, Tuple[int, ...]]] = [
        ("vision.patch_embed.proj.weight", (VISION_HIDDEN, VISION_PATCH_DIM)),
        ("vision.patch_embed.proj.bias", (VISION_HIDDEN,)),
    ]
    for i in range(VISION_NUM_LAYERS):
        b = f"vision.blocks.{i}."
        specs.extend(
            [
                (b + "norm1.weight", (VISION_HIDDEN,)),
                (b + "attn.wqkv.weight", (3 * VISION_HIDDEN, VISION_HIDDEN)),
                (b + "attn.wqkv.bias", (3 * VISION_HIDDEN,)),
                (b + "attn.wo.weight", (VISION_HIDDEN, VISION_HIDDEN)),
                (b + "attn.wo.bias", (VISION_HIDDEN,)),
                (b + "norm2.weight", (VISION_HIDDEN,)),
                (b + "mlp.w1.weight", (2 * VISION_INTER, VISION_HIDDEN)),
                (b + "mlp.w2.weight", (VISION_HIDDEN, VISION_INTER)),
            ]
        )
    specs.extend(
        [
            ("vision.norm.weight", (VISION_HIDDEN,)),
            ("aligner.w1.weight", (TEXT_HIDDEN, ALIGNER_IN_DIM)),
            ("aligner.w1.bias", (TEXT_HIDDEN,)),
            ("aligner.w2.weight", (TEXT_HIDDEN, TEXT_HIDDEN)),
            ("aligner.w2.bias", (TEXT_HIDDEN,)),
            ("image_start", (TEXT_HIDDEN,)),
            ("image_newline", (TEXT_HIDDEN,)),
            ("image_end", (TEXT_HIDDEN,)),
        ]
    )
    assert len(specs) == EXPECTED_NUM_TENSORS
    return specs


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for d in shape:
        p *= int(d)
    return p


def expected_total_bf16_bytes() -> int:
    return sum(_prod(sh) * 2 for _, sh in expected_vision_tensor_specs())


def _read_safetensors_header(path: str) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        hl_raw = f.read(8)
        if len(hl_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hl = struct.unpack("<Q", hl_raw)[0]
        hdr_raw = f.read(hl)
        if len(hdr_raw) != hl:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
        return 8 + hl, json.loads(hdr_raw.decode("utf-8"))


def _read_exact(f, nbytes: int, context: str) -> bytes:
    buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise IOError(f"Short read for {context}: got {len(buf)} bytes, expected {nbytes}")
    return buf


def audit_vision_checkpoint(model_dir: str) -> dict:
    """Validate all 266 vision tensors via index.json + safetensors JSON headers only."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        raise FileNotFoundError(f"Missing {idx_path}")
    with open(idx_path, "rb") as f:
        idx_raw = f.read()
    idx_sha = hashlib.sha256(idx_raw).digest()
    wm: Dict[str, str] = json.loads(idx_raw.decode("utf-8"))["weight_map"]
    cosharded = dp.detect_1214_cosharded_vit(wm)

    specs = expected_vision_tensor_specs()
    spec_map = dict(specs)
    missing = [name for name, _ in specs if name not in wm]
    if missing:
        raise KeyError(f"Missing {len(missing)} vision tensors in index.json (first: {missing[0]})")

    by_shard: Dict[str, List[str]] = defaultdict(list)
    for name, _ in specs:
        by_shard[wm[name]].append(name)

    shard_plan: List[Tuple[str, int, List[Tuple[str, Tuple[int, ...], int, int]]]] = []
    total_bytes = 0
    for shard in sorted(by_shard.keys()):
        spath = os.path.join(model_dir, shard)
        if not os.path.isfile(spath):
            raise FileNotFoundError(f"Missing shard {spath}")
        data_base, hdr = _read_safetensors_header(spath)
        entries: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for name in by_shard[shard]:
            meta = hdr.get(name)
            if meta is None:
                raise KeyError(f"Tensor '{name}' missing in header of {shard}")
            dt = meta["dtype"]
            if dt != "BF16":
                raise ValueError(f"Expected BF16 for '{name}', got {dt}")
            sh = tuple(int(x) for x in meta["shape"])
            if sh != spec_map[name]:
                raise ValueError(f"Shape mismatch for '{name}': got {sh}, expected {spec_map[name]}")
            s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            exp_len = _prod(sh) * 2
            if s1 - s0 != exp_len:
                raise ValueError(f"Byte length mismatch for '{name}': {s1 - s0} != {exp_len}")
            entries.append((name, sh, s0, s1))
            total_bytes += exp_len
        entries.sort(key=lambda e: e[2])
        shard_plan.append((shard, data_base, entries))

    assert total_bytes == expected_total_bf16_bytes()
    return {
        "index_sha256": idx_sha,
        "cosharded_vit": cosharded,
        "num_tensors": len(specs),
        "num_shards": len(shard_plan),
        "total_bf16_bytes": total_bytes,
        "shard_plan": shard_plan,
    }


def pack_vision_from_checkpoint(
    model_dir: str,
    out_path: str,
    verify: bool = False,
) -> dict:
    """Stream ONLY the 266 vision tensors from shards #01..#34 into vision_1214.ds41."""
    t0 = time.monotonic()
    audit = audit_vision_checkpoint(model_dir)
    specs = expected_vision_tensor_specs()
    # Read per-shard sequentially (opening each shard once) into a map of small blobs or stream directly.
    # Peak RAM if writing in shard order: <= 90 MiB (single largest tensor aligner.w1.weight).
    writer = dp.StreamingPackWriter(
        out_path=out_path,
        rank=0,
        world_size=1,
        expected_num_tensors=audit["num_tensors"],
        checkpoint_sha256=audit["index_sha256"],
        use_scale_hybrid=False,
        cosharded_vit=audit["cosharded_vit"],
    )
    with writer:
        for shard, data_base, entries in audit["shard_plan"]:
            spath = os.path.join(model_dir, shard)
            with open(spath, "rb") as sf:
                for name, sh, s0, s1 in entries:
                    sf.seek(data_base + s0)
                    raw = _read_exact(sf, s1 - s0, f"{shard}:{name}")
                    writer.add_tensor(name, "BF16", list(sh), raw)

    summary = {
        "out_path": out_path,
        "num_tensors": audit["num_tensors"],
        "num_shards_read": audit["num_shards"],
        "logical_bf16_bytes": audit["total_bf16_bytes"],
        "file_bytes": os.path.getsize(out_path),
        "cosharded_vit": audit["cosharded_vit"],
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    if verify:
        verify_vision_pack(out_path)
        summary["verified"] = True
    return summary


def _deterministic_bf16_tensor(name: str, shape: Tuple[int, ...], seed: int) -> bytes:
    """Fast deterministic synthetic BF16 payload (small values ~[-0.05, 0.05], 1.0 for norms)."""
    n = _prod(shape)
    is_norm = name.endswith(".norm1.weight") or name.endswith(".norm2.weight") or name == "vision.norm.weight"
    if is_norm:
        # BF16 1.0 = 0x3F80
        return struct.pack("<H", 0x3F80) * n
    # Pattern of 64 small non-zero BF16 values derived from SHA-256(name, seed)
    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
    lut = bytearray(128)
    for k in range(64):
        b = digest[k & 31] ^ ((k * 73) & 0xFF)
        # Map to [-0.04, +0.04] in FP32 -> round to BF16
        val = ((b / 255.0) - 0.5) * 0.08
        bits = struct.unpack("<I", struct.pack("<f", val))[0]
        bf16 = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        struct.pack_into("<H", lut, k * 2, bf16 & 0xFFFF)
    reps = (n + 63) // 64
    return (bytes(lut) * reps)[: n * 2]


def pack_synthetic_vision(out_path: str, seed: int = 1214, verify: bool = False) -> dict:
    """Create a valid 266-tensor synthetic vision_1214.ds41 for unit/smoke testing."""
    t0 = time.monotonic()
    specs = expected_vision_tensor_specs()
    ckpt_sha = hashlib.sha256(f"synthetic-vision-1214-seed-{seed}".encode("utf-8")).digest()
    writer = dp.StreamingPackWriter(
        out_path=out_path,
        rank=0,
        world_size=1,
        expected_num_tensors=len(specs),
        checkpoint_sha256=ckpt_sha,
        use_scale_hybrid=False,
        cosharded_vit=True,
    )
    with writer:
        for name, sh in specs:
            raw = _deterministic_bf16_tensor(name, sh, seed)
            writer.add_tensor(name, "BF16", list(sh), raw)
    summary = {
        "out_path": out_path,
        "synthetic": True,
        "seed": seed,
        "num_tensors": len(specs),
        "logical_bf16_bytes": expected_total_bf16_bytes(),
        "file_bytes": os.path.getsize(out_path),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    if verify:
        verify_vision_pack(out_path)
        summary["verified"] = True
    return summary


def read_pack_index(pack_path: str) -> Tuple[dict, List[dict]]:
    """Read DS41PACK header and entry table."""
    with open(pack_path, "rb") as f:
        hraw = _read_exact(f, dp.HEADER_SIZE, f"{pack_path}:header")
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
            ckpt_sha,
            _reserved,
        ) = struct.unpack(dp.HEADER_FMT, hraw)
        if magic != dp.PACK_MAGIC:
            raise ValueError(f"Bad pack magic: {magic!r}")
        hdr = {
            "version": version,
            "rank": rank,
            "world_size": world_size,
            "flags": flags,
            "num_tensors": num_tensors,
            "table_offset": table_offset,
            "data_offset": data_offset,
            "total_file_bytes": total_file_bytes,
            "checkpoint_sha256": ckpt_sha,
        }
        f.seek(table_offset)
        entries: List[dict] = []
        for i in range(num_tensors):
            eraw = _read_exact(f, dp.ENTRY_SIZE, f"{pack_path}:entry[{i}]")
            (
                name_b,
                dtype,
                section,
                ndim,
                eflags,
                s0,
                s1,
                s2,
                s3,
                data_off,
                stored_len,
                logical_len,
                sha,
            ) = struct.unpack(dp.ENTRY_FMT, eraw)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            entries.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "section": section,
                    "ndim": ndim,
                    "flags": eflags,
                    "shape": [s0, s1, s2, s3][:ndim],
                    "data_offset": data_off,
                    "stored_len": stored_len,
                    "logical_len": logical_len,
                    "sha256": sha,
                }
            )
    return hdr, entries


def verify_vision_pack(pack_path: str) -> dict:
    """Fail-closed verifier: checks DS41PACK header, all 266 tensor names/shapes/BF16, and SHA-256."""
    hdr, entries = read_pack_index(pack_path)
    if hdr["version"] != dp.PACK_VERSION:
        raise ValueError(f"Unsupported pack version {hdr['version']}")
    if hdr["num_tensors"] != EXPECTED_NUM_TENSORS:
        raise ValueError(f"Expected {EXPECTED_NUM_TENSORS} vision tensors, got {hdr['num_tensors']}")
    if hdr["data_offset"] % dp.PACK_ALIGN != 0:
        raise ValueError(f"data_offset {hdr['data_offset']} not 64 KiB aligned")

    spec_map = dict(expected_vision_tensor_specs())
    seen = set()
    total_logical = 0
    with open(pack_path, "rb") as f:
        for e in entries:
            name = e["name"]
            if name not in spec_map:
                raise ValueError(f"Unexpected tensor in vision pack: {name}")
            if name in seen:
                raise ValueError(f"Duplicate tensor in vision pack: {name}")
            seen.add(name)
            if e["dtype"] != dp.DTYPE_MAP["BF16"]:
                raise ValueError(f"Tensor '{name}' dtype={e['dtype']} != BF16")
            if e["section"] != 6:
                raise ValueError(f"Tensor '{name}' section={e['section']} != SEC_VISION_VIT(6)")
            if tuple(e["shape"]) != spec_map[name]:
                raise ValueError(f"Tensor '{name}' shape={e['shape']} != {spec_map[name]}")
            exp_len = _prod(spec_map[name]) * 2
            if e["stored_len"] != exp_len or e["logical_len"] != exp_len:
                raise ValueError(f"Tensor '{name}' byte length mismatch: {e['stored_len']}/{e['logical_len']} != {exp_len}")
            if e["data_offset"] % dp.TENSOR_ALIGN != 0:
                raise ValueError(f"Tensor '{name}' offset {e['data_offset']} not 256B aligned")
            f.seek(e["data_offset"])
            raw = _read_exact(f, exp_len, f"{pack_path}:{name}")
            digest = hashlib.sha256(raw).digest()
            if digest != e["sha256"]:
                raise ValueError(f"SHA-256 mismatch for tensor '{name}'")
            total_logical += exp_len

    if len(seen) != EXPECTED_NUM_TENSORS:
        missing = sorted(set(spec_map.keys()) - seen)
        raise ValueError(f"Missing {len(missing)} vision tensors (first: {missing[0]})")
    return {
        "num_tensors": len(seen),
        "logical_bf16_bytes": total_logical,
        "file_bytes": os.path.getsize(pack_path),
        "verified": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1-Flash-1214 native vision weights -> vision_1214.ds41")
    ap.add_argument("--model-dir", type=str, default=None, help="Path to HF DeepSeek-V4.1-Flash-1214 directory")
    ap.add_argument("--out", type=str, default=None, help="Output vision_1214.ds41 path")
    ap.add_argument("--dry-run", action="store_true", help="Audit checkpoint index/headers only")
    ap.add_argument("--verify", action="store_true", help="Verify output pack SHA-256 after packing (or verify --out alone)")
    ap.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic 266-tensor pack")
    ap.add_argument("--seed", type=int, default=1214, help="Seed for --synthetic mode")
    args = ap.parse_args(argv)

    if args.synthetic:
        if not args.out:
            ap.error("--synthetic requires --out")
        res = pack_synthetic_vision(args.out, seed=args.seed, verify=args.verify)
        print(json.dumps(res, indent=2))
        return 0

    if args.verify and not args.model_dir and args.out:
        res = verify_vision_pack(args.out)
        print(json.dumps(res, indent=2))
        return 0

    if not args.model_dir:
        ap.error("--model-dir is required unless using --synthetic or standalone --verify --out")

    if args.dry_run:
        audit = audit_vision_checkpoint(args.model_dir)
        out = {
            "num_tensors": audit["num_tensors"],
            "num_shards": audit["num_shards"],
            "logical_bf16_bytes": audit["total_bf16_bytes"],
            "logical_bf16_mib": round(audit["total_bf16_bytes"] / (1024 * 1024), 2),
            "cosharded_vit": audit["cosharded_vit"],
            "index_sha256": audit["index_sha256"].hex(),
        }
        print(json.dumps(out, indent=2))
        return 0

    if not args.out:
        ap.error("--out is required when packing")
    res = pack_vision_from_checkpoint(args.model_dir, args.out, verify=args.verify)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

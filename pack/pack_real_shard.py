"""Pack a real DeepSeek-V4.1-Flash-1214 .safetensors shard into 64 KiB O_DIRECT .ds41 format.

Reads safetensors header + tensor payloads directly with Python stdlib (zero extra deps),
applies exact hybrid 1-bit/2-bit/raw UE8M0 scale coding to 2D F8_E8M0 scale tensors,
and emits per-tensor SHA-256 checksums verified by C++ pack_reader.cpp.
"""

import hashlib
import json
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp


def pack_safetensors_shard(shard_path: str, out_path: str, rank: int = 0, world_size: int = 4) -> None:
    t0 = time.perf_counter()
    with open(shard_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        tensors = []
        raw_scale_bytes = 0
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            if dtype not in dp.DTYPE_MAP:
                continue
            shape = meta["shape"]
            b0, b1 = meta["data_offsets"]
            f.seek(data_base + b0)
            blob = f.read(b1 - b0)
            if dtype == "F8_E8M0" and len(shape) == 2:
                raw_scale_bytes += len(blob)
            tensors.append((name, dtype, shape, blob))

    ckpt_sha = hashlib.sha256(os.path.basename(shard_path).encode("utf-8")).digest()
    stats = dp.write_pack_file(
        out_path,
        rank=rank,
        world_size=world_size,
        tensors=tensors,
        checkpoint_sha256=ckpt_sha,
        use_scale_hybrid=True,
        cosharded_vit=True,
    )
    dt = time.perf_counter() - t0
    print(
        f"[PACK] {os.path.basename(shard_path)} -> {out_path}: "
        f"{stats['num_tensors']} tensors, {stats['total_file_bytes'] / 1e6:.2f} MB "
        f"(64KiB aligned), 1b={stats['coded_1bit_rows']}, 2b={stats['coded_2bit_rows']}, "
        f"raw={stats['raw_scale_rows']} in {dt:.2f}s"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <shard.safetensors> <out.ds41>", file=sys.stderr)
        sys.exit(1)
    pack_safetensors_shard(sys.argv[1], sys.argv[2])

#!/usr/bin/env python3
"""Export the 1214 Engram lookup table without opening model weights.

python3 -B pack/export_engram_hash_1214.py --tokenizer /model/tokenizer.json --out-dir /pack
Requires the golden teacher's numpy, torch, safetensors and tokenizers packages.
--self-test alone never writes production metadata. On a bare host it replays a
frozen teacher fixture. With dependencies it also runs the teacher from source.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

NAME = "engram_hash_meta_1214.bin"
VOCAB, COMPRESSED, PAD = 129280, 99092, 2
HEADER = struct.Struct("<8s6I")  # magic, version, raw/compressed sizes, mapped pad, layers
TABLES = struct.Struct("<8Q48I48I")  # layer-major multipliers, primes, offsets
LOOKUP = struct.Struct(f"<{VOCAB}I")
CONSTANTS_SHA = "0c5426a30305e39b18b2032489a73354da3c403f03e4cb59a7e366ae424ff36a"


def serialize(lookup, pad, multipliers, primes, offsets):
    if len(lookup) != VOCAB or pad != lookup[PAD]:
        raise ValueError("wrong tokenizer vocabulary size or pad mapping")
    next_id = 0
    for value in lookup:
        if not 0 <= value <= next_id:
            raise ValueError("noncanonical compressed vocabulary")
        next_id += value == next_id
    if next_id != COMPRESSED:
        raise ValueError(f"expected {COMPRESSED} distinct compressed IDs, got {next_id}")
    tables = TABLES.pack(*multipliers, *primes, *offsets)
    if hashlib.sha256(tables).hexdigest() != CONSTANTS_SHA:
        raise ValueError("1214 multipliers, primes or offsets differ from the golden teacher")
    data = HEADER.pack(b"DS41EGH1", 1, VOCAB, COMPRESSED, pad, 1, 14) + tables + LOOKUP.pack(*lookup)
    return data + hashlib.sha256(data).digest()


def export(tokenizer):
    # Reuse the teacher itself, including replacement-character handling,
    # normalization order and NumPy default_rng(10007 * layer) sampling.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from golden_teacher_1214 import Config1214, NgramHashEngine1214
    teacher = NgramHashEngine1214(Config1214(), str(tokenizer))
    data = serialize(teacher.token_map.tolist(), teacher.pad_id,
                     teacher.multipliers.flatten().tolist(), teacher.primes.flatten().tolist(),
                     teacher.offsets.flatten().tolist())
    return data, teacher


# Full-size WordLevel fixture. V0 merges with v0 *before* raw pad 2, so the
# compressed pad is 1. High raw IDs alias earlier tokens via lowercasing.
def synthetic_vocab():
    yield "v0"
    yield "V0"
    for i in range(1, COMPRESSED):
        yield f"v{i}"
    for i in range(1, VOCAB - COMPRESSED):
        yield f"V{i}"


def frozen_fixture():
    # NgramHashEngine1214(Config1214(), synthetic_tokenizer) at e716051.
    mult = [76632096046245, 4839876093313, 35959672319349, 73987337458391,
            67716810739261, 51510806800915, 30921347202721, 82619226485591]
    primes = [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ]
    offsets = [sum(primes[i // 24 * 24:i]) for i in range(48)]
    return serialize([int(word[1:]) for word in synthetic_vocab()], 1, mult, primes, offsets)


def self_test(data, teacher, host_test, directory):
    # Decode the wire bytes independently and reproduce the scalar C++ lookup.
    if hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError("bad SHA-256 footer")
    tables = TABLES.unpack_from(data, HEADER.size)
    lookup = LOOKUP.unpack_from(data, HEADER.size + TABLES.size)
    seq = [99092, 1, 54321, 129279, 0, PAD, 128799, 129264, 32320, 42]
    rows = bytearray()
    cases = bytearray()
    for prefix in (None, 0, 2, 4):
        if teacher is not None:
            import torch
            golden = teacher.hash_sequences(torch.tensor([seq]), sibling_prefix_len=prefix)[0]
        for pos, current in enumerate(seq):
            end = pos if prefix is None else min(pos, prefix)
            toks = [current] + [seq[end - i] if i <= end else PAD for i in range(1, 4)]
            ids = []
            for layer in range(2):
                rolling = 0
                for shift, raw in enumerate(toks):
                    rolling ^= lookup[raw] * tables[4 * layer + shift]
                    if shift:
                        start = 24 * layer + 8 * (shift - 1)
                        for h in range(start, start + 8):
                            ids.append(rolling % tables[8 + h] + tables[56 + h])
            if teacher is not None and ids != golden[pos].flatten().tolist():
                raise ValueError(f"teacher row mismatch at {prefix=}, {pos=}")
            rows.extend(struct.pack("<48I", *ids))
            cases.extend(struct.pack("<4q48I", *toks, *ids))
    # SHA-256 of concatenated teacher.hash_sequences(...).numpy().astype('<u4')
    # for the four prefix modes above, including both layers and all 24 heads.
    if teacher is None and hashlib.sha256(rows).hexdigest() != (
            "39d93c7a773120c47c9ac9be71cdbe3890c41105b271d19a13d8bd6d656c6c75"):
        raise ValueError("frozen teacher row mismatch")
    if host_test:
        meta, vectors = directory / NAME, directory / "rows.bin"
        meta.write_bytes(data)
        vectors.write_bytes(cases)
        run = subprocess.run([host_test.resolve(), meta, vectors], stderr=subprocess.PIPE, text=True)
        if run.returncode or run.stderr.count("DS41_ENGRAM_LEGACY_HASH=1") != 1:
            raise RuntimeError(f"host test or legacy diagnostic check failed: {run.stderr}")
    mode = "live" if teacher is not None else "frozen"
    print(f"PASS {mode} golden_teacher_1214.py: 48/48 row IDs per token, 40 cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="1214 tokenizer.json")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--host-test", type=Path, help="also check a compiled host test against these vectors")
    args = parser.parse_args()
    if args.host_test and not args.self_test:
        parser.error("--host-test requires --self-test")
    if not args.tokenizer and (not args.self_test or args.out_dir):
        parser.error("--tokenizer is required for export")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.tokenizer:
            data, teacher = export(args.tokenizer)
        else:
            data, teacher = frozen_fixture(), None
            if data[-32:].hex() != "916583d3785cb736379c7b150dd66df864c4fab65c926e0ec28e19f78c366a6b":
                raise ValueError("frozen teacher metadata mismatch")
            if all(importlib.util.find_spec(m) for m in ("torch", "numpy", "safetensors", "tokenizers")):
                from tokenizers import Tokenizer, models
                path = directory / "tokenizer.json"
                Tokenizer(models.WordLevel({w: i for i, w in enumerate(synthetic_vocab())})).save(str(path))
                actual, teacher = export(path)
                if data != actual:
                    raise ValueError("serialized fixture differs from live teacher")
        if args.self_test:
            self_test(data, teacher, args.host_test, directory)
        if args.tokenizer and (args.out_dir or not args.self_test):
            output = (args.out_dir or Path.cwd()) / NAME
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as stage:
                staged = Path(stage) / NAME
                staged.write_bytes(data)
                staged.replace(output)
            print(f"{output} ({len(data)} bytes) SHA-256 payload {data[-32:].hex()}")


if __name__ == "__main__":
    main()

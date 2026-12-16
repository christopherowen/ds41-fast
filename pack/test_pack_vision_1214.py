#!/usr/bin/env python3
"""Unit tests for pack/pack_vision_1214.py (synthetic & mock co-sharded checkpoint tests)."""

import hashlib
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp
import pack_vision_1214 as pv


def _write_safetensors(path: str, tensors: dict) -> None:
    """Write a minimal safetensors file: tensors[name] = (dtype_str, shape_list, raw_bytes)."""
    hdr = {}
    body = bytearray()
    for name, (dt, sh, raw) in tensors.items():
        s0 = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [s0, len(body)]}
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def test_expected_specs_inventory():
    specs = pv.expected_vision_tensor_specs()
    assert len(specs) == 266
    names = [n for n, _ in specs]
    assert len(set(names)) == 266
    assert pv.expected_total_bf16_bytes() == 970536960  # 925.58 MiB exact
    for n, _ in specs:
        assert dp.classify_section(n) == 6, f"{n} must classify as SEC_VISION_VIT (6)"


def test_synthetic_pack_and_corrupt_detection():
    # Override small shapes? No — synthetic 963 MiB takes ~1.5s, or let's test the real 266-tensor
    # checkpoint audit + roundtrip using real dimensions with sparse/fast payload?
    # Actually 1 GB write in /tmp on APFS is ~0.3s, let's check; or better, test full 266-tensor
    # audit + mock packer with a helper! Wait — let's test real pack_vision_from_checkpoint
    # on a full 266-tensor synthetic safetensors dir? No, 1 GB in every make test-pack is wasteful
    # on CI disks; instead test:
    # 1. Inventory & section classification for all 266 real 1214 tensors.
    # 2. Full safetensors -> StreamingPackWriter -> verify_vision_pack roundtrip on a patched
    #    mini-config (same 266 tensor names & co-sharded layout across 34 shards!) PLUS corruption tests!
    orig_h = pv.VISION_HIDDEN
    orig_inter = pv.VISION_INTER
    orig_patch = pv.VISION_PATCH_DIM
    orig_ain = pv.ALIGNER_IN_DIM
    orig_th = pv.TEXT_HIDDEN
    try:
        # Shrink dims 64x for lightning-fast (<50ms) unit testing while keeping ALL 266 tensor names & 34 co-sharded files!
        pv.VISION_HIDDEN = 16
        pv.VISION_INTER = 32
        pv.VISION_PATCH_DIM = 12
        pv.ALIGNER_IN_DIM = 16 * 9
        pv.TEXT_HIDDEN = 32

        specs = pv.expected_vision_tensor_specs()
        assert len(specs) == 266

        with tempfile.TemporaryDirectory() as td:
            wm = {}
            shard_tensors = {}
            # Replicate 1214 co-sharded layout:
            # shard 01: patch_embed, vision.norm, aligner
            # shard 02: image_start/newline/end
            # shards 03..34: vision.blocks.{0..31} co-sharded with layers.{0..31}.attn_norm.weight
            for name, sh in specs:
                if name.startswith("vision.blocks."):
                    blk = int(name.split(".")[2])
                    shname = f"model-{blk + 3:05d}-of-00048.safetensors"
                elif name in ("image_start", "image_newline", "image_end"):
                    shname = "model-00002-of-00048.safetensors"
                else:
                    shname = "model-00001-of-00048.safetensors"
                wm[name] = shname
                raw = pv._deterministic_bf16_tensor(name, sh, seed=77)
                shard_tensors.setdefault(shname, {})[name] = ("BF16", sh, raw)

            # Add dummy text tensors to prove packer ignores them and detects co-sharded layout!
            wm["layers.0.attn_norm.weight"] = "model-00003-of-00048.safetensors"
            shard_tensors["model-00003-of-00048.safetensors"]["layers.0.attn_norm.weight"] = (
                "BF16",
                (pv.TEXT_HIDDEN,),
                b"\x80\x3f" * pv.TEXT_HIDDEN,
            )

            for shname, tdict in shard_tensors.items():
                _write_safetensors(os.path.join(td, shname), tdict)
            with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"weight_map": wm}, f)

            # 1. Audit
            audit = pv.audit_vision_checkpoint(td)
            assert audit["num_tensors"] == 266
            assert audit["num_shards"] == 34
            assert audit["cosharded_vit"] is True

            # 2. Pack + verify
            out_pack = os.path.join(td, "vision_1214.ds41")
            res = pv.pack_vision_from_checkpoint(td, out_pack, verify=True)
            assert res["verified"] is True
            assert res["num_tensors"] == 266
            assert res["num_shards_read"] == 34

            # 3. Verify bit-exact tensor roundtrip
            hdr, entries = pv.read_pack_index(out_pack)
            assert hdr["flags"] & dp.PACK_FLAG_COSHARDED_VIT_1214
            by_name = {e["name"]: e for e in entries}
            with open(out_pack, "rb") as f:
                for name, sh in specs:
                    e = by_name[name]
                    f.seek(e["data_offset"])
                    got = f.read(e["stored_len"])
                    exp = pv._deterministic_bf16_tensor(name, sh, seed=77)
                    assert got == exp, f"Mismatch for {name}"

            # 4. Fail-closed on 1-bit payload corruption
            data = bytearray(open(out_pack, "rb").read())
            first_off = entries[0]["data_offset"]
            data[first_off] ^= 0x01
            bad_pack = os.path.join(td, "vision_bad.ds41")
            with open(bad_pack, "wb") as f:
                f.write(data)
            try:
                pv.verify_vision_pack(bad_pack)
                raise AssertionError("verify_vision_pack should fail on corrupted payload")
            except ValueError as exc:
                assert "SHA-256 mismatch" in str(exc)

            # 5. Synthetic pack helper
            syn_pack = os.path.join(td, "vision_syn.ds41")
            syn = pv.pack_synthetic_vision(syn_pack, seed=99, verify=True)
            assert syn["verified"] is True
            assert syn["num_tensors"] == 266
    finally:
        pv.VISION_HIDDEN = orig_h
        pv.VISION_INTER = orig_inter
        pv.VISION_PATCH_DIM = orig_patch
        pv.ALIGNER_IN_DIM = orig_ain
        pv.TEXT_HIDDEN = orig_th


if __name__ == "__main__":
    test_expected_specs_inventory()
    test_synthetic_pack_and_corrupt_detection()
    print("[PASS] test_pack_vision_1214: 266-tensor inventory, co-sharded pack/verify, SHA-256 corruption check")

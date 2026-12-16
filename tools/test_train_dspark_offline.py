#!/usr/bin/env python3
"""Fast offline CPU smoke test suite for tools/train_dspark_conf_and_markov.py.

Verifies BOTH `--task conf-head` and `--task markov-384` (plus `--task collect-traces`
against an in-process mock `ds41-serve` server) end-to-end on tiny synthetic data:
  1. Strict session & date split isolation (including negative leakage-rejection tests)
     and committed-token vs target-argmax label hygiene.
  2. `--task conf-head`: Brier/BCE/AUROC improvement on held-out date split, folded
     temperature calibration, oracle acceptance-gain report, verified BF16 DS41PACK
     + safetensors binary round-trip SHA-256.
  3. `--task markov-384`: exact step-0 warm-start logit identity (`max_abs_diff == 0.0`)
     from rank 8 -> 12 (scaling proxy for 256 -> 384), non-zero learning in new rank
     dims, held-out KL drop + expected T=1.0 tok/step lift, `--sync-conf-head`,
     copy-on-write `--patch-rank-pack` preserving untouched tensors byte-for-byte,
     and GB10 L2 residency math (320/384 fit < 25.2 MB; 448 spills).
  4. `--task collect-traces`: live HTTP trace capture against mock ds41-serve.
  5. Cross-compatibility with `pack/ds41_pack.py` and IEEE-754 BF16 round-to-nearest-even.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List


TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
TRAIN_SCRIPT = os.path.join(TOOLS_DIR, "train_dspark_conf_and_markov.py")

sys.path.insert(0, TOOLS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "pack"))

import train_dspark_conf_and_markov as tr  # noqa: E402
import ds41_pack as dp  # noqa: E402


def _run_cli(args: List[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, TRAIN_SCRIPT] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def test_bf16_and_pack_interop() -> None:
    # 1. Exact IEEE-754 BF16 round-to-nearest-even edge cases
    assert tr.f32_to_bf16_u16(0.0) == 0x0000
    assert tr.f32_to_bf16_u16(-0.0) == 0x8000
    assert tr.f32_to_bf16_u16(1.0) == 0x3F80
    assert tr.f32_to_bf16_u16(-1.0) == 0xBF80
    assert tr.f32_to_bf16_u16(float("inf")) == 0x7F80
    assert tr.f32_to_bf16_u16(float("-inf")) == 0xFF80
    assert math.isnan(tr.bf16_u16_to_f32(tr.f32_to_bf16_u16(float("nan"))))
    # Round-trip exact BF16 values
    sample = [0.0, 1.0, -2.5, 0.125, -0.0625, 3.5]
    raw = tr.floats_to_bf16_bytes(sample)
    back = tr.bf16_bytes_to_floats(raw)
    assert back == sample, f"BF16 round-trip mismatch: {back} != {sample}"

    # 2. Cross-check DS41PACK header/entry layout against pack/ds41_pack.py
    assert tr.HEADER_SIZE == dp.HEADER_SIZE == 112
    assert tr.ENTRY_SIZE == dp.ENTRY_SIZE == 232
    assert tr.PACK_MAGIC == dp.PACK_MAGIC == b"DS41PACK"
    assert tr.PACK_ALIGN == dp.PACK_ALIGN == 65536
    assert tr.TENSOR_ALIGN == dp.TENSOR_ALIGN == 256

    with tempfile.TemporaryDirectory() as td:
        pack_path = os.path.join(td, "interop.ds41")
        blob = tr.floats_to_bf16_bytes([0.25 * i for i in range(64)])
        dp.write_pack_file(
            out_path=pack_path,
            rank=0,
            world_size=4,
            tensors=[("mtp.2.confidence_head.proj.weight", "BF16", [1, 64], blob)],
            checkpoint_sha256=b"\x11" * 32,
            use_scale_hybrid=False,
            cosharded_vit=True,
        )
        ver = tr.verify_ds41_pack(pack_path)
        assert ver["verified"] is True
        rec, read_blob = tr.read_ds41_pack_tensor(pack_path, "mtp.2.confidence_head.proj.weight")
        assert rec.shape == [1, 64]
        assert rec.dtype_id == tr.DTYPE_BF16
        assert read_blob == blob
        assert rec.sha256_hex == hashlib.sha256(blob).hexdigest()

    # 3. GB10 L2 residency math (129280 vocab, TP4 -> 32320 local rows)
    l2_256 = tr.compute_l2_residency_report(129280, 256, tp_size=4)
    l2_320 = tr.compute_l2_residency_report(129280, 320, tp_size=4)
    l2_384 = tr.compute_l2_residency_report(129280, 384, tp_size=4)
    l2_448 = tr.compute_l2_residency_report(129280, 448, tp_size=4)
    assert l2_256["fits_gb10_l2"] is True
    assert l2_320["fits_gb10_l2"] is True
    assert l2_384["fits_gb10_l2"] is True
    assert l2_448["fits_gb10_l2"] is False, "Rank 448 must be flagged as spilling GB10 25.2 MB L2"
    print("[PASS] test_bf16_and_pack_interop")


def test_split_isolation_and_hygiene_guards() -> None:
    records, _mk, _sw = tr.generate_synthetic_conf_trace(
        hidden_size=16, markov_rank=4, vocab_size=32, num_sessions=12, blocks_per_session=4, seed=7
    )
    # Hygiene check: committed tokens used, ~23% argmax mismatch present on T=1.0 traffic
    hyg = tr.audit_committed_token_and_mask_hygiene(records)
    assert hyg["committed_token_label_verified_rows"] == len(records)
    assert hyg["block_mask"] == tr.REQUIRED_BLOCK_MASK
    assert hyg["argmax_vs_committed_mismatch_rate"] is not None
    assert 0.05 < hyg["argmax_vs_committed_mismatch_rate"] < 0.45

    # Session split isolation
    tr_s, va_s, aud_s = tr.split_records_strict(records, split_mode="session", val_fraction=0.25, seed=7)
    assert aud_s["leakage_free"] is True
    assert aud_s["session_overlap_count"] == 0
    assert {r["session_id"] for r in tr_s}.isdisjoint({r["session_id"] for r in va_s})

    # Date split isolation
    tr_d, va_d, aud_d = tr.split_records_strict(records, split_mode="date", val_fraction=0.25, seed=7)
    assert aud_d["leakage_free"] is True
    assert aud_d["session_overlap_count"] == 0
    assert aud_d["date_overlap_count"] == 0
    assert max(aud_d["train_dates"]) < min(aud_d["val_dates"])

    # Negative test 1: session leakage MUST raise ValueError
    leaked_val = list(va_s) + [dict(tr_s[0])]
    try:
        tr.verify_split_isolation(tr_s, leaked_val, split_mode="session")
        raise AssertionError("Expected ValueError on session leakage")
    except ValueError as exc:
        assert "DATA LEAKAGE" in str(exc)

    # Negative test 2: date leakage in date-mode MUST raise ValueError
    bad_date_row = dict(va_d[0])
    bad_date_row["session_id"] = "brand_new_session"
    bad_date_row["date"] = tr_d[0]["date"]
    try:
        tr.verify_split_isolation(tr_d, list(va_d) + [bad_date_row], split_mode="date")
        raise AssertionError("Expected ValueError on date leakage")
    except ValueError as exc:
        assert "DATE LEAKAGE" in str(exc)

    # Negative test 3: labeling accepted from target_argmax instead of committed_token MUST raise ValueError
    mismatched = next(r for r in records if r["committed_token_id"] != r["target_argmax_token_id"])
    corrupted = dict(mismatched)
    corrupted["drafted_token_id"] = corrupted["target_argmax_token_id"]
    corrupted["accepted"] = 1  # WRONG! Drafted == argmax != committed!
    try:
        tr.audit_committed_token_and_mask_hygiene([corrupted])
        raise AssertionError("Expected ValueError when accepted label uses target_argmax instead of committed")
    except ValueError as exc:
        assert "Never label acceptance from target_argmax" in str(exc)

    # All-ones bidirectional block mask + attention sink check
    mask = tr.build_all_ones_bidirectional_block_mask(5, has_attention_sink=True)
    assert len(mask) == 5 and all(len(row) == 6 and all(v == 1 for v in row) for row in mask)
    print("[PASS] test_split_isolation_and_hygiene_guards")


def test_task_conf_head_end_to_end(backend: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        out_pack = os.path.join(td, "conf_head.ds41")
        out_st = os.path.join(td, "conf_head.safetensors")
        out_json = os.path.join(td, "conf_report.json")

        _run_cli(
            [
                "--task", "conf-head",
                "--backend", backend,
                "--device", "cpu",
                "--synthetic",
                "--hidden-size", "24",
                "--markov-rank", "8",
                "--vocab-size", "48",
                "--synthetic-sessions", "16",
                "--synthetic-blocks-per-session", "8",
                "--split-mode", "date",
                "--epochs", "35",
                "--batch-size", "64",
                "--lr", "0.04",
                "--brier-weight", "0.15",
                "--seed", "42",
                "--output-pack", out_pack,
                "--output-safetensors", out_st,
                "--output-json", out_json,
            ]
        )

        with open(out_json, "r", encoding="utf-8") as f:
            rep = json.load(f)

        assert rep["task"] == "conf-head"
        assert rep["split_audit"]["leakage_free"] is True
        assert rep["split_audit"]["date_overlap_count"] == 0
        assert rep["split_audit"]["session_overlap_count"] == 0
        assert rep["shape"] == [1, 32]

        # Strict validation Brier, BCE, and AUROC improvement
        b0 = rep["eval_before"]["brier"]
        b1 = rep["eval_after_bf16"]["brier"]
        bce0 = rep["eval_before"]["bce"]
        bce1 = rep["eval_after_bf16"]["bce"]
        auc0 = rep["eval_before"]["auroc"]
        auc1 = rep["eval_after_bf16"]["auroc"]
        assert b1 < b0 - 0.03, f"Expected substantial Brier drop: {b0:.4f} -> {b1:.4f}"
        assert bce1 < bce0 - 0.08, f"Expected substantial BCE drop: {bce0:.4f} -> {bce1:.4f}"
        assert auc1 > auc0 and auc1 > 0.78, f"Expected strong AUROC lift: {auc0:.4f} -> {auc1:.4f}"

        # Oracle acceptance-gain report checks
        ora = rep["eval_after_bf16"]["oracle_ceiling_gain_pct"]
        cut_after = rep["eval_after_bf16"]["best_cutoff_gain_pct"]
        cut_before = rep["eval_before"]["best_cutoff_gain_pct"]
        assert ora > 0.0, f"Expected positive oracle ceiling gain, got {ora}"
        assert ora + 1e-6 >= cut_after, f"Cutoff gain {cut_after} cannot exceed oracle {ora}"
        assert cut_after >= cut_before, f"Retrained cutoff {cut_after:.2f}% < baseline {cut_before:.2f}%"

        # Binary round-trip SHA-256 verification
        ver = tr.verify_ds41_pack(out_pack)
        assert ver["verified"] is True
        tname = "mtp.2.confidence_head.proj.weight"
        assert ver["tensor_sha256"][tname] == rep["export_pack"]["tensors"][tname]["sha256"]
        rec, blob = tr.read_ds41_pack_tensor(out_pack, tname)
        assert rec.shape == [1, 32]
        assert rec.dtype_id == tr.DTYPE_BF16
        assert len(blob) == 32 * 2
        assert os.path.exists(out_st) and os.path.getsize(out_st) > 64

        print(
            f"[PASS] test_task_conf_head_end_to_end ({backend}): "
            f"Brier {b0:.4f}->{b1:.4f}, AUROC {auc0:.4f}->{auc1:.4f}, "
            f"cutoff {cut_after:+.2f}% / oracle {ora:+.2f}%"
        )


def test_task_markov_384_end_to_end(backend: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        # Build a realistic warm-start stock rank-8 rank0.ds41 pack containing an untouched
        # dummy weight tensor + stock mtp.2.{markov_head.{embed,head}, confidence_head.proj}.weight
        vocab = 24
        old_rank = 8
        target_rank = 12  # 1.5x rank expansion (scaling proxy for 256 -> 384)
        hidden = 16

        records, stock_emb, stock_head = tr.generate_synthetic_markov_trace(
            vocab_size=vocab,
            old_rank=old_rank,
            true_rank=target_rank,
            num_sessions=16,
            blocks_per_session=10,
            seed=123,
        )
        trace_path = os.path.join(td, "markov_trace.jsonl")
        with open(trace_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")

        untouched_name = "norm.weight"
        untouched_blob = tr.floats_to_bf16_bytes([1.0 + 0.01 * i for i in range(hidden)])
        untouched_sha = hashlib.sha256(untouched_blob).hexdigest()

        stock_emb_blob = tr.floats_to_bf16_bytes([x for row in stock_emb for x in row])
        stock_head_blob = tr.floats_to_bf16_bytes([x for row in stock_head for x in row])
        stock_conf_blob = tr.floats_to_bf16_bytes([0.1 * ((i % 5) - 2) for i in range(hidden + old_rank)])

        src_pack = os.path.join(td, "stock_rank0.ds41")
        tr.write_ds41_pack(
            out_path=src_pack,
            tensors=[
                (untouched_name, tr.DTYPE_BF16, [hidden], untouched_blob, 0),
                ("mtp.2.markov_head.embed.weight", tr.DTYPE_BF16, [vocab, old_rank], stock_emb_blob, 5),
                ("mtp.2.markov_head.head.weight", tr.DTYPE_BF16, [vocab, old_rank], stock_head_blob, 5),
                ("mtp.2.confidence_head.proj.weight", tr.DTYPE_BF16, [1, hidden + old_rank], stock_conf_blob, 5),
            ],
            rank=0,
            world_size=4,
        )

        out_pack = os.path.join(td, "upgraded_rank0.ds41")
        out_st = os.path.join(td, "upgraded_markov.safetensors")
        out_json = os.path.join(td, "markov_report.json")

        _run_cli(
            [
                "--task", "markov-384",
                "--backend", backend,
                "--device", "cpu",
                "--trace-path", trace_path,
                "--warm-start-pack", src_pack,
                "--patch-rank-pack", src_pack,
                "--sync-conf-head",
                "--target-rank", str(target_rank),
                "--split-mode", "session",
                "--epochs", "40",
                "--batch-size", "64",
                "--lr", "0.06",
                "--kl-weight", "0.5",
                "--seed", "42",
                "--output-pack", out_pack,
                "--output-safetensors", out_st,
                "--output-json", out_json,
            ]
        )

        with open(out_json, "r", encoding="utf-8") as f:
            rep = json.load(f)

        assert rep["task"] == "markov-384"
        assert rep["old_rank"] == old_rank
        assert rep["target_rank"] == target_rank
        assert rep["split_audit"]["leakage_free"] is True

        # 1. EXACT step-0 warm-start identity!
        assert rep["step0_warmstart_max_abs_diff"] == 0.0
        assert abs(
            rep["eval_before_stock"]["kl_divergence"]
            - rep["eval_before_step0_warmstart"]["kl_divergence"]
        ) < 1e-12
        assert abs(
            rep["eval_before_stock"]["expected_tok_per_step_t1"]
            - rep["eval_before_step0_warmstart"]["expected_tok_per_step_t1"]
        ) < 1e-12

        # 2. Expanded rank dims actually learned (non-zero head L2 norm — no saddle trap!)
        assert rep["extra_rank_head_l2_norm"] > 0.1, (
            f"Expanded rank dims failed to learn: head L2={rep['extra_rank_head_l2_norm']}"
        )

        # 3. Held-out KL strictly drops AND expected tok/step at T=1.0 strictly lifts!
        kl0 = rep["eval_before_stock"]["kl_divergence"]
        kl1 = rep["eval_after_bf16"]["kl_divergence"]
        tps0 = rep["eval_before_stock"]["expected_tok_per_step_t1"]
        tps1 = rep["eval_after_bf16"]["expected_tok_per_step_t1"]
        assert kl1 < kl0 - 0.10, f"Expected strong held-out KL drop: {kl0:.4f} -> {kl1:.4f}"
        assert tps1 > tps0 + 0.08, f"Expected T=1.0 tok/step lift: {tps0:.4f} -> {tps1:.4f}"

        # 4. Binary round-trip SHA-256 + untouched tensor preservation!
        ver = tr.verify_ds41_pack(out_pack)
        assert ver["verified"] is True
        assert ver["tensor_sha256"][untouched_name] == untouched_sha

        rec_e, blob_e = tr.read_ds41_pack_tensor(out_pack, "mtp.2.markov_head.embed.weight")
        rec_h, blob_h = tr.read_ds41_pack_tensor(out_pack, "mtp.2.markov_head.head.weight")
        rec_c, blob_c = tr.read_ds41_pack_tensor(out_pack, "mtp.2.confidence_head.proj.weight")
        assert rec_e.shape == [vocab, target_rank] and len(blob_e) == vocab * target_rank * 2
        assert rec_h.shape == [vocab, target_rank] and len(blob_h) == vocab * target_rank * 2
        assert rec_c.shape == [1, hidden + target_rank] and len(blob_c) == (hidden + target_rank) * 2

        # Verify synced confidence head preserved old dims bit-for-bit and zero-padded extra dims!
        synced_c = tr.bf16_bytes_to_floats(blob_c)
        orig_c = tr.bf16_bytes_to_floats(stock_conf_blob)
        assert synced_c[: hidden + old_rank] == orig_c
        assert all(v == 0.0 for v in synced_c[hidden + old_rank :])
        assert os.path.exists(out_st) and os.path.getsize(out_st) > 64

        print(
            f"[PASS] test_task_markov_384_end_to_end ({backend}): "
            f"step0_diff=0.0, KL {kl0:.4f}->{kl1:.4f}, "
            f"E[tok/step]@T=1 {tps0:.4f}->{tps1:.4f} ({tps1 - tps0:+.4f})"
        )


def test_collect_traces_mock_server() -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        req_count = 0

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, "application/json", b'{"status":"ok"}')
            elif self.path == "/v1/models":
                self._send(
                    200,
                    "application/json",
                    b'{"object":"list","data":[{"id":"deepseek-v4.1-flash-1214"}]}',
                )
            elif self.path == "/metrics":
                n = _Handler.req_count
                text = (
                    f"ds41_draft_tokens_total {n * 15}\n"
                    f"ds41_accepted_tokens_total {n * 10}\n"
                ).encode("utf-8")
                self._send(200, "text/plain", text)
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send(404, "text/plain", b"not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            _Handler.req_count += 1
            # Return 6 committed tokens with 1 intentional argmax!=committed row (T=1.0 sampled!)
            lp_content = [
                {
                    "token": f"tok_{i}",
                    "token_id": 10 + i,
                    "logprob": -0.35 if i != 2 else -1.10,
                    "top_logprobs": [
                        {"token": f"tok_{i}", "token_id": 10 + i, "logprob": -0.35 if i != 2 else -1.10},
                        {"token": f"alt_{i}", "token_id": 40 + i, "logprob": -1.50 if i != 2 else -0.40},
                    ],
                }
                for i in range(6)
            ]
            body = json.dumps(
                {
                    "id": f"cmpl-{_Handler.req_count}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "tok_0 tok_1 tok_2 tok_3 tok_4 tok_5"},
                            "logprobs": {"content": lp_content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self._send(200, "application/json", body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            out_trace = os.path.join(td, "live_trace.jsonl")
            out_json = os.path.join(td, "live_receipt.json")
            _run_cli(
                [
                    "--task", "collect-traces",
                    "--collect-url", f"http://127.0.0.1:{port}",
                    "--output-trace", out_trace,
                    "--output-json", out_json,
                ]
            )
            with open(out_trace, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            assert len(rows) == 4 * 6  # 4 default prompts x 6 tokens
            hyg = tr.audit_committed_token_and_mask_hygiene(rows)
            assert hyg["block_mask"] == tr.REQUIRED_BLOCK_MASK
            assert hyg["argmax_vs_committed_mismatch_rate"] is not None
            assert abs(hyg["argmax_vs_committed_mismatch_rate"] - (1.0 / 6.0)) < 1e-6
            # Verify strict date split works directly on collected trace
            _, _, split_aud = tr.split_records_strict(rows, split_mode="date", val_fraction=0.25)
            assert split_aud["leakage_free"] is True
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] test_collect_traces_mock_server")


def main() -> int:
    test_bf16_and_pack_interop()
    test_split_isolation_and_hygiene_guards()

    backends = ["python"]
    if tr._HAS_TORCH:
        backends.append("torch")
    for bk in backends:
        test_task_conf_head_end_to_end(bk)
        test_task_markov_384_end_to_end(bk)

    test_collect_traces_mock_server()
    print(f"ALL PASS (tested backends: {', '.join(backends)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline mock-server unit test for bench_full_suite.py and calibrate_dspark_proposal.py.

Spins up an in-process ThreadingHTTPServer on 127.0.0.1:0 implementing the
ds41-serve OpenAI streaming/JSON API, /health, /v1/models, and Prometheus /metrics,
then invokes both CLI tools as subprocesses and validates exit codes, JSON receipts,
SSE parsing, /metrics deltas, and qualification gates. If loopback binding is
denied, run the same CLIs in process over socket pairs with the same handler.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import http.client
import http.server
import io
import json
import os
import runpy
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Set, Tuple
from unittest.mock import patch


TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_SCRIPT = os.path.join(TOOLS_DIR, "bench_full_suite.py")
CAL_SCRIPT = os.path.join(TOOLS_DIR, "calibrate_dspark_proposal.py")
MODEL_ID = "deepseek-v4.1-flash-1214"


class MockEngineState:
    def __init__(self, force_nondet: bool = False) -> None:
        self.lock = threading.Lock()
        self.force_nondet = force_nondet
        self.req_counter = 0
        self.steps_total = 0
        self.draft_tokens_total = 0
        self.accepted_tokens_total = 0
        self.emitted_tokens_total = 0
        self.spec_slot_steps_total = 0
        self.sam_accepted_total = 0
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.active_slots = 0
        self.kv_used_tokens = 0
        self.seen_prefixes: Set[str] = set()

    def prometheus_text(self) -> str:
        with self.lock:
            avg_acc = (
                self.accepted_tokens_total / self.spec_slot_steps_total
                if self.spec_slot_steps_total > 0
                else 0.0
            )
            avg_emit = (
                self.emitted_tokens_total / self.steps_total
                if self.steps_total > 0
                else 0.0
            )
            return (
                f"# TYPE ds41_steps_total counter\nds41_steps_total {self.steps_total}\n"
                f"# TYPE ds41_draft_tokens_total counter\nds41_draft_tokens_total {self.draft_tokens_total}\n"
                f"# TYPE ds41_accepted_tokens_total counter\nds41_accepted_tokens_total {self.accepted_tokens_total}\n"
                f"# TYPE ds41_emitted_tokens_total counter\nds41_emitted_tokens_total {self.emitted_tokens_total}\n"
                f"# TYPE ds41_spec_slot_steps_total counter\nds41_spec_slot_steps_total {self.spec_slot_steps_total}\n"
                f"# TYPE ds41_sam_accepted_total counter\nds41_sam_accepted_total {self.sam_accepted_total}\n"
                f"# TYPE ds41_prefix_cache_hits counter\nds41_prefix_cache_hits {self.prefix_cache_hits}\n"
                f"# TYPE ds41_prefix_cache_misses counter\nds41_prefix_cache_misses {self.prefix_cache_misses}\n"
                f"# TYPE ds41_avg_accepted_drafts_per_step gauge\nds41_avg_accepted_drafts_per_step {avg_acc:.6f}\n"
                f"# TYPE ds41_avg_emitted_tokens_per_step gauge\nds41_avg_emitted_tokens_per_step {avg_emit:.6f}\n"
                f"# TYPE ds41_active_slots gauge\nds41_active_slots {self.active_slots}\n"
                f"# TYPE ds41_kv_used_tokens gauge\nds41_kv_used_tokens {self.kv_used_tokens}\n"
            )


def _estimate_prompt_tokens(text: str) -> int:
    # Approximate DeepSeek-V4.1-Flash BPE token count for structured telemetry (~2.56 tok/word, min 4).
    words = len(text.split())
    return max(4, int(round(words * 2.56)))


def _make_deterministic_pieces(prompt: str, seed: int, max_tokens: int, req_num: int, nondet: bool) -> Tuple[List[str], List[str]]:
    base_key = f"{prompt[:256]}|seed={seed}|max={max_tokens}"
    if nondet:
        base_key += f"|req={req_num}"
    digest = hashlib.sha256(base_key.encode("utf-8")).hexdigest()
    # Split into short reasoning + content chunks that cleanly sum up to max_tokens.
    if max_tokens <= 1:
        return ([], [f"OK-{digest[:6]}"])
    n_chunks = min(12, max(2, max_tokens // 16))
    r_chunks = max(1, n_chunks // 3)
    c_chunks = max(1, n_chunks - r_chunks)
    reasoning = [f"step{i}_{digest[i:i+6]} " for i in range(r_chunks)]
    content = [f"tok{i}_{digest[i+4:i+10]} " for i in range(c_chunks)]
    return reasoning, content


def make_handler(state: MockEngineState):
    class MockDs41Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Silence verbose HTTP request logs during unit tests.
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path in ("/health", "/health_generate"):
                self._send_bytes(200, "application/json", b'{"status":"ok"}')
            elif self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": MODEL_ID, "object": "model"}],
                }).encode("utf-8")
                self._send_bytes(200, "application/json", body)
            elif self.path == "/metrics":
                body = state.prometheus_text().encode("utf-8")
                self._send_bytes(200, "text/plain", body)
            else:
                self._send_bytes(404, "text/plain", b"Not Found")

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_bytes(404, "text/plain", b"Not Found")
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                err = json.dumps({"error": f"bad json: {exc}"}).encode("utf-8")
                self._send_bytes(400, "application/json", err)
                return

            msgs = req.get("messages") or []
            user_prompt = ""
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    user_prompt += m["content"]

            stream = bool(req.get("stream", False))
            max_tokens = max(1, int(req.get("max_tokens", 64)))
            temperature = float(req.get("temperature", 1.0))
            seed = int(req.get("seed", 42))
            want_logprobs = bool(req.get("logprobs", False))

            prompt_tokens = _estimate_prompt_tokens(user_prompt)
            prefix_key = user_prompt[:64]

            with state.lock:
                state.req_counter += 1
                req_num = state.req_counter
                state.active_slots += 1
                state.kv_used_tokens += prompt_tokens
                if prefix_key in state.seen_prefixes:
                    state.prefix_cache_hits += 1
                else:
                    state.seen_prefixes.add(prefix_key)
                    state.prefix_cache_misses += 1

            try:
                # Simulate realistic prefill work briefly.
                time.sleep(0.001 + min(0.006, prompt_tokens / 10_000_000.0))

                reasoning_pieces, content_pieces = _make_deterministic_pieces(
                    user_prompt,
                    seed=seed,
                    max_tokens=max_tokens,
                    req_num=req_num,
                    nondet=state.force_nondet,
                )
                # Speculative metrics math: ~3.5 tokens emitted per step (1 + 2.5 accepted drafts, K=5).
                steps = max(1, (max_tokens + 3) // 4)
                spec_steps = steps
                draft_toks = spec_steps * 5
                acc_toks = max(0, max_tokens - steps)
                sam_acc = acc_toks // 4
                created = int(time.time())
                cid = f"chatcmpl-mock-{req_num}"

                if not stream:
                    with state.lock:
                        state.steps_total += steps
                        state.spec_slot_steps_total += spec_steps
                        state.draft_tokens_total += draft_toks
                        state.accepted_tokens_total += acc_toks
                        state.emitted_tokens_total += max_tokens
                        state.sam_accepted_total += sam_acc

                    choice: Dict[str, Any] = {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "".join(reasoning_pieces),
                            "content": "".join(content_pieces),
                        },
                        "finish_reason": "length",
                    }
                    if want_logprobs:
                        choice["logprobs"] = {
                            "content": [{"token": "OK", "logprob": -0.05, "top_logprobs": []}]
                        }
                    resp_obj = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": max_tokens,
                            "total_tokens": prompt_tokens + max_tokens,
                        },
                    }
                    self._send_bytes(200, "application/json", json.dumps(resp_obj).encode("utf-8"))
                    return

                # Streaming SSE path matching front/src/main.rs
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                events: List[Dict[str, Any]] = []
                sent_role = False
                for piece in reasoning_pieces:
                    delta: Dict[str, Any] = {"reasoning_content": piece}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    events.append({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })
                for piece in content_pieces:
                    delta = {"content": piece}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    events.append({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })

                per_chunk_sleep = 0.004 if max_tokens >= 500 else 0.0005
                for ev in events:
                    chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    time.sleep(per_chunk_sleep)

                tail_finish = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
                tail_usage = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens,
                        "total_tokens": prompt_tokens + max_tokens,
                    },
                }
                tail = (
                    f"data: {json.dumps(tail_finish)}\n\n"
                    f"data: {json.dumps(tail_usage)}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.wfile.write(tail)
                self.wfile.flush()

                with state.lock:
                    state.steps_total += steps
                    state.spec_slot_steps_total += spec_steps
                    state.draft_tokens_total += draft_toks
                    state.accepted_tokens_total += acc_toks
                    state.emitted_tokens_total += max_tokens
                    state.sam_accepted_total += sam_acc
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Simulated client disconnect mid-stream: exit cleanly so finally decrements active_slots.
                return
            finally:
                with state.lock:
                    state.active_slots = max(0, state.active_slots - 1)
                    state.kv_used_tokens = max(0, state.kv_used_tokens - prompt_tokens)

    return MockDs41Handler


class MockServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128  # Accept a full C64 burst.


class MockServerContext:
    def __init__(self, force_nondet: bool = False) -> None:
        self.state = MockEngineState(force_nondet=force_nondet)
        address = ("127.0.0.1", 0)
        handler = make_handler(self.state)
        try:
            self.server = MockServer(address, handler)
        except PermissionError:
            self.server = MockServer(address, handler, bind_and_activate=False)
            self._thread = None
            self.url = "http://127.0.0.1:8199"
            print("Loopback bind denied. Running mock HTTP over socket pairs.")
        else:
            self.url = f"http://127.0.0.1:{self.server.server_port}"
            self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "MockServerContext":
        if self._thread:
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._thread:
            self.server.shutdown()
            self._thread.join(timeout=5.0)
        self.server.server_close()

    def run_cmd(self, cmd: List[str], expect_rc: int = 0) -> subprocess.CompletedProcess:
        if self._thread:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        else:
            def connect(conn: http.client.HTTPConnection) -> None:
                assert f"http://{conn.host}:{conn.port}" == self.url
                conn.sock, peer = socket.socketpair()
                conn.sock.settimeout(conn.timeout)
                self.server.process_request(peer, ("127.0.0.1", 0))

            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(http.client.HTTPConnection, "connect", connect), \
                    patch.object(sys, "argv", cmd[1:]), redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    runpy.run_path(cmd[1], run_name="__main__")
                except SystemExit as exc:
                    code = exc.code
                else:
                    code = 0
            proc = subprocess.CompletedProcess(cmd, code, stdout.getvalue(), stderr.getvalue())
        if proc.returncode != expect_rc:
            raise AssertionError(
                f"Command {cmd} exited with rc={proc.returncode} (expected {expect_rc})\n"
                f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
            )
        return proc


def test_bench_quick(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_quick.json")
    proc = srv.run_cmd([
        sys.executable, BENCH_SCRIPT,
        "--url", srv.url,
        "--mode", "quick",
        "--output-json", out_json,
    ])
    assert os.path.isfile(out_json), "quick JSON receipt not created"
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["schema_version"] == "ds41_bench_full_suite_v1"
    assert data["mode"] == "quick"
    assert data["model"] == MODEL_ID
    assert data["all_requests_ok"] is True
    assert data["cold_prefill_zero_reuse"] is True

    names = [r["name"] for r in data["results"]]
    expected = [
        "C1_code", "C1_prose", "C2", "C4", "C8", "C16",
        "PF_4K", "PF_8K", "PF_16K", "PF_32K",
    ]
    assert names == expected, f"Expected {expected}, got {names}"

    for r in data["results"]:
        assert r["requests_ok"] == r["requests_total"], f"{r['name']} had failed requests"
        assert r["agg_tok_s"] > 0.0, f"{r['name']} agg_tok_s <= 0"
        assert r["dec_tok_s"] > 0.0, f"{r['name']} dec_tok_s <= 0"
        assert r["ms_per_step"] > 0.0, f"{r['name']} ms_per_step <= 0"
        assert r["avg_k"] > 0.0, f"{r['name']} avg_k <= 0"
        if r["kind"] == "prefill":
            assert r["prefix_hits_delta"] == 0, f"{r['name']} had non-zero prefix reuse!"
            assert r["prompt_tokens_total"] >= 3500, f"{r['name']} prompt too short: {r['prompt_tokens_total']}"

    header = next(line for line in proc.stdout.splitlines() if line.startswith("Test "))
    assert header.split() == [
        "Test", "ok/req", "tok", "ttft_avg", "ttft_p50", "ttft_max", "wall",
        "agg_tok/s", "dec_tok/s", "acc/step", "avg_K", "ms/step", "reused",
    ]
    print("[PASS] test_bench_quick (10/10 cases, cold PF reused=0, metrics and JSON valid)")


def test_bench_concurrencies(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_concurrencies.json")
    for args, levels in ((["--mode", "full"], [2, 4, 8, 16, 32, 64]),
                         (["--mode", "quick", "--concurrencies", "32,64"], [32, 64])):
        srv.run_cmd([sys.executable, BENCH_SCRIPT, "--url", srv.url, *args, "--output-json", out_json])
        with open(out_json, encoding="utf-8") as fh:
            data = json.load(fh)
        assert data["all_requests_ok"] and data["cold_prefill_zero_reuse"]
        rows = [r for r in data["results"] if r["concurrency"] > 1]
        assert [(r["name"], r["requests_ok"]) for r in rows] == [(f"C{c}", c) for c in levels]
    for value in ("0", "65", "32,32", "32,", "abc"):
        proc = srv.run_cmd([sys.executable, BENCH_SCRIPT, "--concurrencies", value], expect_rc=2)
        assert "argument --concurrencies" in proc.stderr
    print("[PASS] test_bench_concurrencies (full C2–C64, custom sweep and input validation)")


def test_bench_qualify_pass(srv: MockServerContext, tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_qualify.json")
    proc = srv.run_cmd([
        sys.executable, BENCH_SCRIPT,
        "--url", srv.url,
        "--mode", "qualify",
        "--output-json", out_json,
    ])
    assert os.path.isfile(out_json), "qualify JSON receipt not created"
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    qual = data["qualification"]
    assert qual["overall_pass"] is True, f"Qualify failed: {qual}"
    gates = qual["gates"]

    det = gates["determinism_8x8"]
    assert det["pass"] is True
    assert det["matched"] == 8 and det["total"] == 8
    assert det["unique_digests"] == 1 and len(det["sha256"]) == 64

    st = gates["streaming_usage"]
    assert st["pass"] is True
    assert st["done_received"] is True
    assert st["usage_present"] is True
    assert st["total_tokens"] == st["prompt_tokens"] + st["completion_tokens"]

    lp = gates["logprobs_and_json_usage"]
    assert lp["pass"] is True
    assert lp["logprobs_status"] == "returned"

    dc = gates["disconnect_cleanup"]
    assert dc["pass"] is True
    assert dc["slots_after"] == 0
    assert dc["post_health_ok"] is True

    rd = gates["rdma_counters"]
    assert rd["skipped"] is True and rd["pass"] is True

    assert "OVERALL QUALIFICATION: PASS" in proc.stdout
    print("[PASS] test_bench_qualify_pass (8/8 determinism PASS, SSE [DONE]+usage, disconnect slot=0)")


def test_bench_qualify_catches_nondeterminism(tmpdir: str) -> None:
    out_json = os.path.join(tmpdir, "bench_qualify_nondet.json")
    with MockServerContext(force_nondet=True) as srv:
        proc = srv.run_cmd(
            [
                sys.executable, BENCH_SCRIPT,
                "--url", srv.url,
                "--mode", "qualify",
                "--output-json", out_json,
            ],
            expect_rc=1,
        )
    with open(out_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    qual = data["qualification"]
    assert qual["overall_pass"] is False
    assert qual["gates"]["determinism_8x8"]["pass"] is False
    assert qual["gates"]["determinism_8x8"]["unique_digests"] == 8
    assert "OVERALL QUALIFICATION: FAIL" in proc.stdout
    print("[PASS] test_bench_qualify_catches_nondeterminism (correctly failed 8 divergent outputs)")


def test_calibrate_dry_run_and_live_eval(srv: MockServerContext, tmpdir: str) -> None:
    dry_json = os.path.join(tmpdir, "cal_dry.json")
    proc_dry = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--dry-run",
        "--output-json", dry_json,
    ])
    assert "DS41_SPEC_GCOUPLE=" in proc_dry.stdout
    assert "DS41_DSPARK_BASE_SCALE=" in proc_dry.stdout
    assert "DS41_DSPARK_MK_SCALE=" in proc_dry.stdout
    with open(dry_json, "r", encoding="utf-8") as fh:
        dry_data = json.load(fh)
    assert dry_data["mode"] == "dry_run"
    assert len(dry_data["planned_points"]) >= 10
    assert len(dry_data["prompts"]) == 6

    ledger_json = os.path.join(tmpdir, "cal_ledger.json")
    cal_out1 = os.path.join(tmpdir, "cal_eval1.json")
    proc_live1 = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--live-eval",
        "--url", srv.url,
        "--label", "mock-baseline",
        "--gcouple", "1.0",
        "--base-scale", "1.0",
        "--mk-scale", "1.0",
        "--append-json", ledger_json,
        "--output-json", cal_out1,
    ])
    with open(cal_out1, "r", encoding="utf-8") as fh:
        c1 = json.load(fh)
    assert c1["mode"] == "live_eval"
    assert len(c1["points"]) == 1
    pt1 = c1["points"][0]
    assert pt1["label"] == "mock-baseline"
    assert pt1["prompts_ok"] == 6 and pt1["prompts_total"] == 6
    assert pt1["acc_per_step"] > 0.0
    assert pt1["tok_per_step"] > 0.0
    assert pt1["decode_tok_s"] > 0.0
    assert pt1["ms_per_step"] > 0.0
    assert "| Rank | Label |" in proc_live1.stdout
    assert "BEST" in proc_live1.stdout

    # Evaluate a second point into the same ledger to confirm ranking across multiple points
    proc_live2 = srv.run_cmd([
        sys.executable, CAL_SCRIPT,
        "--live-eval",
        "--url", srv.url,
        "--label", "mock-coupled-0.8",
        "--gcouple", "0.8",
        "--base-scale", "0.92",
        "--mk-scale", "1.08",
        "--append-json", ledger_json,
    ])
    with open(ledger_json, "r", encoding="utf-8") as fh:
        ledger = json.load(fh)
    assert len(ledger["points"]) == 2
    assert ledger["best"] is not None
    assert "Recommended lossless calibration point:" in proc_live2.stdout
    print("[PASS] test_calibrate_dry_run_and_live_eval (dry-run + 2-point live-eval ledger ranked)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ds41_tools_test_") as tmpdir:
        with MockServerContext(force_nondet=False) as srv:
            test_bench_quick(srv, tmpdir)
            test_bench_concurrencies(srv, tmpdir)
            test_bench_qualify_pass(srv, tmpdir)
            test_calibrate_dry_run_and_live_eval(srv, tmpdir)
            assert srv.state.active_slots == 0, f"Leaked active_slots={srv.state.active_slots}"
        test_bench_qualify_catches_nondeterminism(tmpdir)

    print("\nALL OFFLINE TOOL TESTS PASSED (5/5 suites, 0 leaked slots)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

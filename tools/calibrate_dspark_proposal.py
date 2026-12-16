#!/usr/bin/env python3
"""Automated DSpark Block-Verify Proposal Calibration Suite.

Sweeps `(DS41_SPEC_GCOUPLE, DS41_DSPARK_BASE_SCALE, DS41_DSPARK_MK_SCALE)` points
or evaluates a single live endpoint over a fixed 6-prompt diverse prose+code
benchmark, measuring `acc/step`, `tok/step`, `decode tok/s`, and `ms/step` from
exact `/metrics` deltas and printing a ranked Markdown table identifying the
highest-throughput lossless calibration point.

Zero external dependencies (Python 3 stdlib only).

Usage examples:
  # Preview the calibration grid and commands without touching any server:
  python3 tools/calibrate_dspark_proposal.py --dry-run

  # Evaluate an already-running endpoint and write JSON receipt:
  python3 tools/calibrate_dspark_proposal.py --live-eval \\
      --url http://127.0.0.1:8199 --label baseline-1.0-1.0-1.0 \\
      --output-json build/ds41_cal.json

  # Accumulate multiple manual evaluations into one ranked ledger:
  python3 tools/calibrate_dspark_proposal.py --live-eval \\
      --url http://127.0.0.1:8199 --label g0.8-b0.92-m1.08 \\
      --gcouple 0.8 --base-scale 0.92 --mk-scale 1.08 \\
      --append-json build/ds41_cal_ledger.json

  # Fully automated sweep using a restart command (receives DS41_* env vars):
  python3 tools/calibrate_dspark_proposal.py --url http://127.0.0.1:8199 \\
      --restart-cmd "./scripts/restart_cluster.sh" \\
      --output-json build/ds41_cal_sweep.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Default Calibration Grid: (gcouple, base_scale, mk_scale)
# ---------------------------------------------------------------------------
DEFAULT_SWEEP_POINTS: List[Tuple[float, float, float]] = [
    (1.00, 1.00, 1.00),  # Lossless default baseline (exact shared Gumbel)
    (0.80, 1.00, 1.00),  # Mia/Pico-style Gumbel coupling
    (0.90, 1.00, 1.00),  # Moderate Gumbel coupling
    (0.95, 1.00, 1.00),  # Tight Gumbel coupling
    (1.00, 0.85, 1.00),  # Sharper base proposal temperature
    (1.00, 0.92, 1.00),  # Mildly sharper base proposal
    (1.00, 1.08, 1.00),  # Mildly flatter base proposal
    (1.00, 1.15, 1.00),  # Flatter base proposal
    (1.00, 1.00, 0.85),  # Sharper multi-token MK proposal scale
    (1.00, 1.00, 1.15),  # Flatter multi-token MK proposal scale
    (0.80, 0.92, 1.08),  # Joint coupled + calibrated scale candidate
]


# ---------------------------------------------------------------------------
# Fixed 6-Prompt Diverse Prose + Code Calibration Panel
# ---------------------------------------------------------------------------
CALIBRATION_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "prose_1_systems",
        "category": "prose",
        "temperature": 1.0,
        "max_tokens": 256,
        "prompt": (
            "Explain how unified-memory GPU clusters balance LPDDR5X bandwidth, L2 cache "
            "residency, and RDMA all-reduce latency during speculative decoding of MoE models."
        ),
    },
    {
        "id": "prose_2_science",
        "category": "prose",
        "temperature": 1.0,
        "max_tokens": 256,
        "prompt": (
            "Describe the physical and chemical processes driving hydrothermal vent ecosystems "
            "along mid-ocean ridges, including chemosynthesis and mineral chimney formation."
        ),
    },
    {
        "id": "prose_3_analysis",
        "category": "prose",
        "temperature": 1.0,
        "max_tokens": 256,
        "prompt": (
            "Compare Raft, Multi-Paxos, and Viewstamped Replication under asymmetric network "
            "partitions, highlighting leader lease safety and recovery latency trade-offs."
        ),
    },
    {
        "id": "code_1_cpp_spsc",
        "category": "code",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt": (
            "Write a concise C++17 lock-free single-producer single-consumer ring buffer "
            "template with acquire/release atomics, cache-line alignment, and try_push/try_pop."
        ),
    },
    {
        "id": "code_2_py_sse",
        "category": "code",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt": (
            "Write a clean Python 3 incremental Server-Sent Events (SSE) parser class that "
            "handles partial TCP reads, multi-line data fields, comments, and [DONE] termination."
        ),
    },
    {
        "id": "code_3_rust_lru",
        "category": "code",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt": (
            "Implement a bounded generic LRU cache in safe Rust using an arena Vec and HashMap "
            "with O(1) get/put operations and no unsafe pointer manipulation."
        ),
    },
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class PromptEvalResult:
    prompt_id: str
    category: str
    temperature: float
    ok: bool
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    ttft_s: float
    agg_tok_s: float
    dec_tok_s: float
    steps_delta: int
    spec_slot_steps_delta: int
    draft_tokens_delta: int
    accepted_tokens_delta: int
    emitted_tokens_delta: int
    acc_per_step: float
    tok_per_step: float
    avg_k: float
    ms_per_step: float
    error: Optional[str] = None


@dataclass
class CalibrationPointResult:
    label: str
    gcouple: float
    base_scale: float
    mk_scale: float
    prompts_ok: int
    prompts_total: int
    total_completion_tokens: int
    total_wall_s: float
    acc_per_step: float
    tok_per_step: float
    avg_k: float
    decode_tok_s: float
    agg_tok_s: float
    ms_per_step: float
    prose_decode_tok_s: float
    code_decode_tok_s: float
    prose_acc_per_step: float
    code_acc_per_step: float
    steps_delta: int
    spec_slot_steps_delta: int
    draft_tokens_delta: int
    accepted_tokens_delta: int
    emitted_tokens_delta: int
    timestamp_utc: str
    per_prompt: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Self-contained HTTP / SSE / Prometheus Client (stdlib only)
# ---------------------------------------------------------------------------
_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9eE.+NaNInf]+)")


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        try:
            val = float(m.group(2))
            if math.isfinite(val):
                out[m.group(1)] = val
        except ValueError:
            continue
    return out


def metrics_delta(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, int]:
    keys = (
        "ds41_steps_total",
        "ds41_draft_tokens_total",
        "ds41_accepted_tokens_total",
        "ds41_emitted_tokens_total",
        "ds41_spec_slot_steps_total",
        "ds41_sam_accepted_total",
        "ds41_prefix_cache_hits",
        "ds41_prefix_cache_misses",
    )
    return {k: max(0, int(round(after.get(k, 0.0) - before.get(k, 0.0)))) for k in keys}


class SimpleOpenAIClient:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid --url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout

    def _connect(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _path(self, suffix: str) -> str:
        return f"{self.base_path}{suffix}"

    def get_text(self, suffix: str, timeout: float = 10.0) -> Tuple[int, str]:
        conn = self._connect(timeout=timeout)
        try:
            conn.request("GET", self._path(suffix), headers={"Connection": "close"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
        finally:
            conn.close()

    def wait_healthy(self, timeout_s: float = 180.0) -> Tuple[bool, str]:
        deadline = time.perf_counter() + timeout_s
        last_err = "no response"
        while time.perf_counter() < deadline:
            try:
                code, body = self.get_text("/health", timeout=5.0)
                if code == 200:
                    return True, body.strip()
                last_err = f"HTTP {code}: {body.strip()[:120]}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.5)
        return False, last_err

    def detect_model(self, fallback: str = "deepseek-v4.1-flash-1214") -> str:
        try:
            code, body = self.get_text("/v1/models", timeout=10.0)
            if code == 200:
                data = json.loads(body)
                items = data.get("data") or []
                if items and isinstance(items[0], dict) and items[0].get("id"):
                    return str(items[0]["id"])
        except Exception:
            pass
        return fallback

    def get_metrics(self) -> Dict[str, float]:
        code, body = self.get_text("/metrics", timeout=10.0)
        if code != 200:
            raise RuntimeError(f"GET /metrics failed HTTP {code}: {body[:200]}")
        return parse_prometheus_metrics(body)

    def stream_chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        seed: int = 42,
        reasoning_effort: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort

        body_bytes = json.dumps(payload).encode("utf-8")
        conn = self._connect()
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        prompt_tokens = 0
        completion_tokens = 0
        usage_present = False
        text_chunks = 0
        try:
            conn.request(
                "POST",
                self._path("/v1/chat/completions"),
                body=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read().decode("utf-8", errors="replace")
                wall_s = max(time.perf_counter() - t0, 1e-9)
                return {
                    "ok": False,
                    "wall_s": wall_s,
                    "ttft_s": wall_s,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "error": f"HTTP {resp.status}: {err[:240]}",
                }
            done_received = False
            finish_reason = None
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    done_received = True
                    break
                ev = json.loads(data_str)
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    usage_present = True
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or 0)
                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    fr = choices[0].get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)
                    delta = choices[0].get("delta")
                    if isinstance(delta, dict):
                        if delta.get("reasoning_content") or delta.get("content"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            text_chunks += 1
            wall_s = max(time.perf_counter() - t0, 1e-9)
            ttft_s = max((t_first - t0) if t_first is not None else wall_s, 1e-9)
            stream_err = None
            if not done_received:
                stream_err = "SSE stream ended (EOF) before [DONE]"
            elif finish_reason not in ("stop", "length"):
                stream_err = f"Missing/invalid finish_reason={finish_reason!r}"
            elif not usage_present or completion_tokens <= 0:
                stream_err = f"Missing/invalid usage (usage_present={usage_present}, completion_tokens={completion_tokens})"
            return {
                "ok": stream_err is None,
                "wall_s": wall_s,
                "ttft_s": ttft_s,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "error": stream_err,
            }
        except Exception as exc:
            wall_s = max(time.perf_counter() - t0, 1e-9)
            return {
                "ok": False,
                "wall_s": wall_s,
                "ttft_s": wall_s,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "error": str(exc),
            }
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Grid Parsing & Live Evaluation
# ---------------------------------------------------------------------------
def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def build_sweep_grid(args: argparse.Namespace) -> List[Tuple[float, float, float]]:
    if args.points:
        grid: List[Tuple[float, float, float]] = []
        for item in args.points.split(";"):
            item = item.strip()
            if not item:
                continue
            parts = [float(x.strip()) for x in item.split(",")]
            if len(parts) != 3:
                raise ValueError(f"Expected gcouple,base_scale,mk_scale triple, got {item!r}")
            grid.append((parts[0], parts[1], parts[2]))
        if not grid:
            raise ValueError("--points yielded an empty grid")
        return grid

    if args.gcouple_list or args.base_scale_list or args.mk_scale_list:
        gcs = parse_float_list(args.gcouple_list) if args.gcouple_list else [0.8, 0.9, 1.0]
        bs = parse_float_list(args.base_scale_list) if args.base_scale_list else [0.9, 1.0, 1.1]
        mks = parse_float_list(args.mk_scale_list) if args.mk_scale_list else [0.9, 1.0, 1.1]
        return [(g, b, m) for g in gcs for b in bs for m in mks]

    return list(DEFAULT_SWEEP_POINTS)


def format_point_label(gcouple: float, base_scale: float, mk_scale: float) -> str:
    return f"g{gcouple:.2f}_b{base_scale:.2f}_m{mk_scale:.2f}"


def evaluate_live_point(
    client: SimpleOpenAIClient,
    model: str,
    label: str,
    gcouple: float,
    base_scale: float,
    mk_scale: float,
    max_tokens_override: Optional[int],
    seed: int,
    reasoning_effort: Optional[int],
    use_salt: bool,
    run_warmup: bool,
) -> CalibrationPointResult:
    if run_warmup:
        salt = f"[CAL-WARMUP:{secrets.token_hex(6)}] " if use_salt else ""
        client.stream_chat(
            model=model,
            prompt=f"{salt}Give a one-sentence definition of speculative decoding.",
            max_tokens=24,
            temperature=0.0,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )

    per_prompt: List[PromptEvalResult] = []
    errors: List[str] = []

    for idx, spec in enumerate(CALIBRATION_PROMPTS):
        salt = f"[CAL:{label}:{spec['id']}:{secrets.token_hex(8)}] " if use_salt else ""
        prompt_text = f"{salt}{spec['prompt']}"
        max_tok = max_tokens_override if max_tokens_override is not None else int(spec["max_tokens"])

        m0 = client.get_metrics()
        res = client.stream_chat(
            model=model,
            prompt=prompt_text,
            max_tokens=max_tok,
            temperature=float(spec["temperature"]),
            seed=seed + idx,
            reasoning_effort=reasoning_effort,
        )
        m1 = client.get_metrics()
        dm = metrics_delta(m0, m1)

        wall_s = float(res["wall_s"])
        ttft_s = float(res["ttft_s"])
        comp_tok = int(res["completion_tokens"])
        agg_tok_s = (comp_tok / wall_s) if res["ok"] and comp_tok > 0 else 0.0
        dec_window = wall_s - ttft_s
        if res["ok"] and comp_tok > 1 and dec_window > 1e-6:
            dec_tok_s = (comp_tok - 1) / dec_window
        else:
            dec_tok_s = agg_tok_s

        d_steps = dm["ds41_steps_total"]
        d_spec = dm["ds41_spec_slot_steps_total"]
        d_draft = dm["ds41_draft_tokens_total"]
        d_acc = dm["ds41_accepted_tokens_total"]
        d_emit = dm["ds41_emitted_tokens_total"]

        acc_per_step = (d_acc / d_spec) if d_spec > 0 else 0.0
        tok_per_step = (d_emit / d_steps) if d_steps > 0 else 0.0
        avg_k = (d_draft / d_spec) if d_spec > 0 else 0.0
        ms_per_step = ((wall_s * 1000.0) / d_steps) if d_steps > 0 else 0.0

        pr = PromptEvalResult(
            prompt_id=str(spec["id"]),
            category=str(spec["category"]),
            temperature=float(spec["temperature"]),
            ok=bool(res["ok"]),
            prompt_tokens=int(res["prompt_tokens"]),
            completion_tokens=comp_tok,
            wall_s=wall_s,
            ttft_s=ttft_s,
            agg_tok_s=agg_tok_s,
            dec_tok_s=dec_tok_s,
            steps_delta=d_steps,
            spec_slot_steps_delta=d_spec,
            draft_tokens_delta=d_draft,
            accepted_tokens_delta=d_acc,
            emitted_tokens_delta=d_emit,
            acc_per_step=acc_per_step,
            tok_per_step=tok_per_step,
            avg_k=avg_k,
            ms_per_step=ms_per_step,
            error=res["error"],
        )
        per_prompt.append(pr)
        if not pr.ok and pr.error:
            errors.append(f"{pr.prompt_id}: {pr.error}")

    ok_items = [p for p in per_prompt if p.ok]
    total_comp = sum(p.completion_tokens for p in ok_items)
    total_wall = sum(p.wall_s for p in ok_items)
    total_dec_toks = sum(max(p.completion_tokens - 1, 0) for p in ok_items)
    total_dec_win = sum(max(p.wall_s - p.ttft_s, 0.0) for p in ok_items)

    d_steps_all = sum(p.steps_delta for p in ok_items)
    d_spec_all = sum(p.spec_slot_steps_delta for p in ok_items)
    d_draft_all = sum(p.draft_tokens_delta for p in ok_items)
    d_acc_all = sum(p.accepted_tokens_delta for p in ok_items)
    d_emit_all = sum(p.emitted_tokens_delta for p in ok_items)

    agg_tok_s = (total_comp / total_wall) if total_wall > 1e-9 else 0.0
    decode_tok_s = (total_dec_toks / total_dec_win) if (total_dec_toks > 0 and total_dec_win > 1e-6) else agg_tok_s
    acc_per_step = (d_acc_all / d_spec_all) if d_spec_all > 0 else 0.0
    tok_per_step = (d_emit_all / d_steps_all) if d_steps_all > 0 else 0.0
    avg_k = (d_draft_all / d_spec_all) if d_spec_all > 0 else 0.0
    ms_per_step = ((total_wall * 1000.0) / d_steps_all) if d_steps_all > 0 else 0.0

    def _cat_stats(cat: str) -> Tuple[float, float]:
        sub = [p for p in ok_items if p.category == cat]
        if not sub:
            return 0.0, 0.0
        dtok = sum(max(p.completion_tokens - 1, 0) for p in sub)
        dwin = sum(max(p.wall_s - p.ttft_s, 0.0) for p in sub)
        twall = sum(p.wall_s for p in sub)
        tcomp = sum(p.completion_tokens for p in sub)
        rate = (dtok / dwin) if (dtok > 0 and dwin > 1e-6) else ((tcomp / twall) if twall > 1e-9 else 0.0)
        s_spec = sum(p.spec_slot_steps_delta for p in sub)
        s_acc = sum(p.accepted_tokens_delta for p in sub)
        acc = (s_acc / s_spec) if s_spec > 0 else 0.0
        return rate, acc

    prose_dec, prose_acc = _cat_stats("prose")
    code_dec, code_acc = _cat_stats("code")

    return CalibrationPointResult(
        label=label,
        gcouple=gcouple,
        base_scale=base_scale,
        mk_scale=mk_scale,
        prompts_ok=len(ok_items),
        prompts_total=len(per_prompt),
        total_completion_tokens=total_comp,
        total_wall_s=total_wall,
        acc_per_step=acc_per_step,
        tok_per_step=tok_per_step,
        avg_k=avg_k,
        decode_tok_s=decode_tok_s,
        agg_tok_s=agg_tok_s,
        ms_per_step=ms_per_step,
        prose_decode_tok_s=prose_dec,
        code_decode_tok_s=code_dec,
        prose_acc_per_step=prose_acc,
        code_acc_per_step=code_acc,
        steps_delta=d_steps_all,
        spec_slot_steps_delta=d_spec_all,
        draft_tokens_delta=d_draft_all,
        accepted_tokens_delta=d_acc_all,
        emitted_tokens_delta=d_emit_all,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        per_prompt=[asdict(p) for p in per_prompt],
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Ranking & Markdown Output
# ---------------------------------------------------------------------------
def rank_points(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def _sort_key(pt: Dict[str, Any]) -> Tuple[int, float, float, float]:
        healthy = 1 if int(pt.get("prompts_ok", 0)) == int(pt.get("prompts_total", 6)) else 0
        dec = float(pt.get("decode_tok_s", 0.0))
        tps = float(pt.get("tok_per_step", 0.0))
        ms = float(pt.get("ms_per_step", 1e9))
        return (-healthy, -dec, -tps, ms)

    return sorted(points, key=_sort_key)


def render_ranked_markdown(points: List[Dict[str, Any]]) -> str:
    ranked = rank_points(points)
    lines = [
        "### DSpark Block-Verify Proposal Calibration (Ranked, 100% Lossless)",
        "",
        "| Rank | Label | `GCOUPLE` | `BASE_SCALE` | `MK_SCALE` | `acc/step` | `tok/step` | `avg_K` | `decode tok/s` | `prose tok/s` | `code tok/s` | `ms/step` | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, pt in enumerate(ranked, start=1):
        ok = int(pt.get("prompts_ok", 0))
        tot = int(pt.get("prompts_total", 6))
        if ok < tot:
            status = f"ERR ({ok}/{tot})"
        elif idx == 1:
            status = "BEST"
        else:
            best_dec = float(ranked[0].get("decode_tok_s", 0.0))
            cur_dec = float(pt.get("decode_tok_s", 0.0))
            delta_pct = ((cur_dec - best_dec) / best_dec * 100.0) if best_dec > 0 else 0.0
            status = f"{delta_pct:+.1f}% vs #1"
        lines.append(
            f"| {idx} | `{pt['label']}` | `{pt['gcouple']:.2f}` | `{pt['base_scale']:.2f}` | "
            f"`{pt['mk_scale']:.2f}` | `{pt['acc_per_step']:.3f}` | `{pt['tok_per_step']:.3f}` | "
            f"`{pt['avg_k']:.2f}` | **`{pt['decode_tok_s']:.1f}`** | `{pt['prose_decode_tok_s']:.1f}` | "
            f"`{pt['code_decode_tok_s']:.1f}` | `{pt['ms_per_step']:.2f} ms` | {status} |"
        )
    if ranked:
        best = ranked[0]
        lines.append("")
        lines.append(
            f"**Recommended lossless calibration point:** `{best['label']}` -> "
            f"`DS41_SPEC_GCOUPLE={best['gcouple']:.2f} "
            f"DS41_DSPARK_BASE_SCALE={best['base_scale']:.2f} "
            f"DS41_DSPARK_MK_SCALE={best['mk_scale']:.2f}` "
            f"(`decode={best['decode_tok_s']:.1f} tok/s`, `acc/step={best['acc_per_step']:.3f}`, "
            f"`tok/step={best['tok_per_step']:.3f}`, `ms/step={best['ms_per_step']:.2f} ms`)."
        )
    return "\n".join(lines)


def write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Automated DSpark Block-Verify proposal calibration sweep & live evaluator."
    )
    p.add_argument("--url", default="http://127.0.0.1:8199", help="Target OpenAI-compatible server URL")
    p.add_argument("--dry-run", action="store_true", help="Print sweep grid & commands without running requests")
    p.add_argument("--live-eval", action="store_true", help="Evaluate an already-running live endpoint")
    p.add_argument("--rank-json", default="", help="Re-render ranked Markdown table from an existing calibration JSON")
    p.add_argument("--label", default="", help="Label for --live-eval point (default: derived from scales)")
    p.add_argument("--gcouple", type=float, default=None, help="Tag DS41_SPEC_GCOUPLE for --live-eval")
    p.add_argument("--base-scale", type=float, default=None, help="Tag DS41_DSPARK_BASE_SCALE for --live-eval")
    p.add_argument("--mk-scale", type=float, default=None, help="Tag DS41_DSPARK_MK_SCALE for --live-eval")
    p.add_argument("--points", default="", help="Explicit sweep triples: '1.0,1.0,1.0;0.8,0.92,1.08'")
    p.add_argument("--gcouple-list", default="", help="Comma-separated DS41_SPEC_GCOUPLE sweep values")
    p.add_argument("--base-scale-list", default="", help="Comma-separated DS41_DSPARK_BASE_SCALE sweep values")
    p.add_argument("--mk-scale-list", default="", help="Comma-separated DS41_DSPARK_MK_SCALE sweep values")
    p.add_argument(
        "--restart-cmd",
        default="",
        help=(
            "Shell command to restart server per sweep point. Receives DS41_SPEC_GCOUPLE, "
            "DS41_DSPARK_BASE_SCALE, DS41_DSPARK_MK_SCALE in env and supports "
            "{gcouple}, {base_scale}, {mk_scale} placeholders."
        ),
    )
    p.add_argument("--health-timeout", type=float, default=180.0, help="Seconds to wait for /health after restart")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout seconds")
    p.add_argument("--model", default="", help="Override model ID (default: auto-detect via /v1/models)")
    p.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens for all 6 prompts (default: 256)")
    p.add_argument("--seed", type=int, default=42, help="Base seed (default: 42)")
    p.add_argument("--reasoning-effort", type=int, default=None, help="Optional reasoning_effort (0..100)")
    p.add_argument("--no-salt", action="store_true", help="Disable per-prompt cold prefix salt")
    p.add_argument("--no-warmup", action="store_true", help="Skip warmup request before evaluation")
    p.add_argument("--output-json", default="", help="Write calibration JSON receipt to this path")
    p.add_argument("--append-json", default="", help="Append --live-eval result into a cumulative ledger JSON")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.rank_json:
        with open(args.rank_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        points = data.get("points") or []
        if not points:
            print(f"No calibration points found in {args.rank_json}", file=sys.stderr)
            return 1
        print(render_ranked_markdown(points))
        return 0

    if args.dry_run:
        grid = build_sweep_grid(args)
        print(f"DSpark Proposal Calibration DRY-RUN ({len(grid)} points, {len(CALIBRATION_PROMPTS)} prompts/point)")
        print(f"Target URL: {args.url}")
        print("")
        print("| # | Label | Env Assignment |")
        print("|---:|---|---|")
        plan_points: List[Dict[str, Any]] = []
        for idx, (gc, bs, mk) in enumerate(grid, start=1):
            lbl = format_point_label(gc, bs, mk)
            env_str = (
                f"DS41_SPEC_GCOUPLE={gc:.2f} "
                f"DS41_DSPARK_BASE_SCALE={bs:.2f} "
                f"DS41_DSPARK_MK_SCALE={mk:.2f}"
            )
            print(f"| {idx} | `{lbl}` | `{env_str}` |")
            plan_points.append({
                "index": idx,
                "label": lbl,
                "gcouple": gc,
                "base_scale": bs,
                "mk_scale": mk,
                "env": {
                    "DS41_SPEC_GCOUPLE": f"{gc:.2f}",
                    "DS41_DSPARK_BASE_SCALE": f"{bs:.2f}",
                    "DS41_DSPARK_MK_SCALE": f"{mk:.2f}",
                },
            })
        print("")
        print("Fixed 6-prompt panel:")
        for p in CALIBRATION_PROMPTS:
            mt = args.max_tokens if args.max_tokens is not None else p["max_tokens"]
            print(f"  - {p['id']} ({p['category']}, T={p['temperature']}, max_tokens={mt})")
        if args.restart_cmd:
            sample = args.restart_cmd.format(gcouple="1.00", base_scale="1.00", mk_scale="1.00")
            print(f"\nRestart command template: {sample}")
        if args.output_json:
            write_json_atomic(args.output_json, {
                "schema_version": "ds41_dspark_calibration_v1",
                "mode": "dry_run",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "url": args.url,
                "planned_points": plan_points,
                "prompts": [
                    {"id": p["id"], "category": p["category"], "temperature": p["temperature"]}
                    for p in CALIBRATION_PROMPTS
                ],
            })
            print(f"\nSaved dry-run plan to {args.output_json}")
        return 0

    client = SimpleOpenAIClient(args.url, timeout=args.timeout)

    if args.live_eval:
        ok_h, msg_h = client.wait_healthy(timeout_s=10.0)
        if not ok_h:
            print(f"ERROR: Live endpoint {args.url} is not healthy: {msg_h}", file=sys.stderr)
            return 2
        model = args.model or client.detect_model()
        gc = args.gcouple if args.gcouple is not None else env_float("DS41_SPEC_GCOUPLE", 1.0)
        bs = args.base_scale if args.base_scale is not None else env_float("DS41_DSPARK_BASE_SCALE", 1.0)
        mk = args.mk_scale if args.mk_scale is not None else env_float("DS41_DSPARK_MK_SCALE", 1.0)
        label = args.label or format_point_label(gc, bs, mk)

        print(
            f"Evaluating live endpoint {args.url} | model={model} | label={label} "
            f"(GCOUPLE={gc:.2f}, BASE_SCALE={bs:.2f}, MK_SCALE={mk:.2f})"
        )
        pt = evaluate_live_point(
            client=client,
            model=model,
            label=label,
            gcouple=gc,
            base_scale=bs,
            mk_scale=mk,
            max_tokens_override=args.max_tokens,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            use_salt=not args.no_salt,
            run_warmup=not args.no_warmup,
        )
        pt_dict = asdict(pt)

        all_points: List[Dict[str, Any]] = []
        if args.append_json and os.path.exists(args.append_json):
            with open(args.append_json, "r", encoding="utf-8") as fh:
                prev = json.load(fh)
            all_points = list(prev.get("points") or [])
        all_points.append(pt_dict)

        ranked = rank_points(all_points)
        md = render_ranked_markdown(ranked)
        print("\n" + md)

        receipt = {
            "schema_version": "ds41_dspark_calibration_v1",
            "mode": "live_eval",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "url": args.url,
            "model": model,
            "points": ranked,
            "best": ranked[0] if ranked else None,
        }
        if args.append_json:
            write_json_atomic(args.append_json, receipt)
            print(f"\nUpdated calibration ledger: {args.append_json}")
        if args.output_json:
            write_json_atomic(args.output_json, receipt)
            print(f"Saved JSON receipt to {args.output_json}")
        return 0 if pt.prompts_ok == pt.prompts_total else 1

    # Full automated sweep mode
    if not args.restart_cmd:
        print(
            "ERROR: Sweep mode requires --restart-cmd (or use --dry-run / --live-eval).",
            file=sys.stderr,
        )
        return 2

    grid = build_sweep_grid(args)
    results: List[Dict[str, Any]] = []
    any_failed = False

    for idx, (gc, bs, mk) in enumerate(grid, start=1):
        label = format_point_label(gc, bs, mk)
        cmd = args.restart_cmd.format(
            gcouple=f"{gc:.2f}",
            base_scale=f"{bs:.2f}",
            mk_scale=f"{mk:.2f}",
        )
        env = os.environ.copy()
        env["DS41_SPEC_GCOUPLE"] = f"{gc:.2f}"
        env["DS41_DSPARK_BASE_SCALE"] = f"{bs:.2f}"
        env["DS41_DSPARK_MK_SCALE"] = f"{mk:.2f}"

        print(f"\n[{idx}/{len(grid)}] Restarting for {label}: {cmd}")
        proc = subprocess.run(cmd, shell=True, env=env, check=False)
        if proc.returncode != 0:
            print(f"ERROR: Restart command failed (rc={proc.returncode}) for {label}", file=sys.stderr)
            any_failed = True
            continue

        ok_h, msg_h = client.wait_healthy(timeout_s=args.health_timeout)
        if not ok_h:
            print(f"ERROR: Server did not become healthy for {label}: {msg_h}", file=sys.stderr)
            any_failed = True
            continue

        model = args.model or client.detect_model()
        pt = evaluate_live_point(
            client=client,
            model=model,
            label=label,
            gcouple=gc,
            base_scale=bs,
            mk_scale=mk,
            max_tokens_override=args.max_tokens,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            use_salt=not args.no_salt,
            run_warmup=not args.no_warmup,
        )
        results.append(asdict(pt))
        if pt.prompts_ok < pt.prompts_total:
            any_failed = True

    ranked = rank_points(results)
    if ranked:
        print("\n" + render_ranked_markdown(ranked))
    if args.output_json:
        write_json_atomic(args.output_json, {
            "schema_version": "ds41_dspark_calibration_v1",
            "mode": "sweep",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "url": args.url,
            "points": ranked,
            "best": ranked[0] if ranked else None,
        })
        print(f"\nSaved sweep receipt to {args.output_json}")

    return 0 if (results and not any_failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())

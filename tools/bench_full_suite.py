#!/usr/bin/env python3
"""Benchmark throughput, latency and lossless qualification on four DGX Sparks.

Zero external dependencies (Python 3 stdlib only) so it runs identically on
DGX Spark (Ubuntu ARM64) and macOS administration workstations.

Usage examples:
  python3 tools/bench_full_suite.py --url http://127.0.0.1:8199 --mode quick --output-json build/ds41_bench.json
  python3 tools/bench_full_suite.py --url http://127.0.0.1:8199 --mode full --output-json build/ds41_full.json
  python3 tools/bench_full_suite.py --url http://127.0.0.1:8199 --mode longctx --output-json build/ds41_longctx.json
  python3 tools/bench_full_suite.py --url http://127.0.0.1:8199 --mode qualify \\
      --check-rdma-hosts spark-01,spark-02,spark-03,spark-04 --output-json build/ds41_qualify.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import http.client
import json
import math
import os
import random
import re
import secrets
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Diverse Prompt Bank (16 distinct prose + code + realistic cold long-ctx)
# ---------------------------------------------------------------------------
PROSE_PROMPTS: List[str] = [
    "Explain how distributed consensus protocols like Raft and Paxos handle network partitions, leader election split-votes, and log compaction under heavy write pressure.",
    "Compare memory bandwidth rooflines and cache-hierarchy bottlenecks across modern unified-memory ARM+GPU architectures versus discrete PCIe accelerators during autoregressive LLM decoding.",
    "Describe the evolutionary history and biochemical mechanisms of nitrogen fixation in root-nodule bacteria, highlighting energetic costs and oxygen-protection strategies.",
    "Analyze the trade-offs between LSM-trees and B+Trees in high-throughput transactional storage engines, covering write amplification, point lookups, range scans, and compaction stalls.",
    "Explain how RoCEv2 lossless Ethernet fabrics achieve low-latency RDMA transport using Priority Flow Control, Explicit Congestion Notification, and DCQCN rate control.",
    "Discuss the mathematical foundations of speculative decoding with rejection sampling and why exact target distribution equivalence holds across arbitrary temperature settings.",
    "Walk through the life cycle of a massive star from main-sequence hydrogen fusion to core-collapse supernova, detailing nuclear burning shells and neutrino shock revival.",
    "Explain how modern optimizing compilers combine SSA form, global value numbering, polyhedral loop transformations, and register allocation to eliminate memory spills.",
    "Compare public-key lattice-based cryptography (ML-KEM and ML-DSA) against classical elliptic-curve schemes in terms of key size, side-channel resistance, and handshake latency.",
    "Analyze how urban transit networks balance hub-and-spoke trunk corridors against grid-based feeder lines to minimize transfer penalties and peak-hour congestion.",
    "Describe the physics of liquid-metal fast breeder reactors, including neutron economy, sodium void coefficients, thermal hydraulics, and passive decay-heat removal.",
    "Explain how modern audio codecs combine psychoacoustic masking models, MDCT filterbanks, and entropy coding to achieve transparent compression at low bitrates.",
    "Discuss how central banks transmit monetary policy through repo markets, reserve balances, yield curves, and credit spreads during periods of elevated inflation.",
    "Detail how autonomous legged robots fuse IMU measurements, joint encoders, and LiDAR odometry in factor-graph SLAM while running real-time whole-body MPC.",
    "Explain the geological processes that create porphyry copper deposits, hydrothermal alteration zones, and supergene enrichment blankets in subduction arcs.",
    "Compare event-driven epoll/io_uring network servers with thread-per-core shared-nothing designs, focusing on tail latency, NUMA locality, and head-of-line blocking.",
]

CODE_PROMPT = (
    "Write a self-contained, production-grade C++17 lock-free single-producer "
    "single-consumer (SPSC) ring buffer with power-of-two capacity, cache-line "
    "padding to avoid false sharing, explicit acquire/release memory ordering, "
    "batch push/pop methods, and a small verification test harness in main()."
)

DETERMINISM_PROMPT = (
    "Provide a clear, structured technical explanation of how IEEE-754 floating-point "
    "rounding modes affect parallel sum reductions across four ranks, and why fixed "
    "rank-ordered accumulation guarantees bit-identical results."
)

# Realistic varied vocabulary pools for cold prefill / long-context document generation.
_CORPUS_DOMAINS = [
    ("telemetry", "packet_scheduler", "egress_queue", "congestion_window", "ring_buffer"),
    ("storage", "wal_segment", "compaction_worker", "manifest_epoch", "page_cache"),
    ("compiler", "ssa_block", "dominator_tree", "register_spill", "loop_unroll"),
    ("physics", "plasma_flux", "magnetic_coil", "thermal_shield", "neutron_cross_section"),
    ("oceanography", "salinity_probe", "thermocline_depth", "eddy_current", "acoustic_buoy"),
    ("aerospace", "gimbal_actuator", "propellant_valve", "attitude_kalman", "stage_telemetry"),
    ("genomics", "contig_assembly", "kmer_index", "methylation_site", "splice_junction"),
    ("powergrid", "inverter_phase", "substation_relay", "frequency_droop", "reactive_reserve"),
]

_CORPUS_VERBS = [
    "recorded", "verified", "recalibrated", "synchronized", "partitioned",
    "aggregated", "throttled", "validated", "checkpointed", "rebalanced",
    "profiled", "stabilized", "interpolated", "instrumented", "audited",
]

_CORPUS_OBSERVATIONS = [
    "within nominal tolerance after thermal stabilization",
    "showing monotonic convergence across consecutive epochs",
    "triggering bounded backpressure without dropping frames",
    "preserving deterministic ordering across all active shards",
    "exhibiting sub-millisecond jitter under sustained load",
    "confirming zero checksum mismatches during replay",
    "maintaining balanced utilization across independent lanes",
    "completing full verification ahead of the scheduled window",
]


def make_salt(tag: str) -> str:
    return f"[COLD-SALT:{tag}:{secrets.token_hex(12)}]"


def build_cold_long_prompt(target_tokens: int, tag: str, question: str) -> str:
    """Build a unique-salted, high-entropy technical log prompt near target_tokens.

    Uses a fresh random salt at byte 0 so prefix cache reuse is guaranteed 0,
    and varied sentences (not repeated boilerplate) to avoid artificial SAM hits.
    """
    salt = make_salt(tag)
    rng = random.Random(int(hashlib.sha256(salt.encode("utf-8")).hexdigest()[:16], 16))
    # Empirical DeepSeek-V4.1-Flash BPE ratio for structured technical telemetry lines is ~2.56 tokens/word.
    target_words = max(64, int(target_tokens / 2.56))
    lines: List[str] = [
        f"{salt} Cold-Context Technical Dossier (target_tokens={target_tokens})",
        "Analyze the following multi-subsystem telemetry archive carefully before answering.",
    ]
    word_count = sum(len(x.split()) for x in lines)
    entry_idx = 1
    while word_count < target_words:
        dom_name, c1, c2, c3, c4 = _CORPUS_DOMAINS[rng.randrange(len(_CORPUS_DOMAINS))]
        verb = _CORPUS_VERBS[rng.randrange(len(_CORPUS_VERBS))]
        obs = _CORPUS_OBSERVATIONS[rng.randrange(len(_CORPUS_OBSERVATIONS))]
        metric_a = rng.randint(10, 9999)
        metric_b = rng.randint(100, 999) / 10.0
        node_id = rng.randint(1, 64)
        line = (
            f"Record {entry_idx:05d} [{dom_name}/node-{node_id:02d}]: subsystem {c1} "
            f"{verb} {c2} (delta={metric_a}, ratio={metric_b:.1f}) and updated {c3} "
            f"via {c4}, {obs}."
        )
        lines.append(line)
        word_count += len(line.split())
        entry_idx += 1

    lines.append(f"\nFinal question ({salt}): {question}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class RequestResult:
    ok: bool
    status_code: int
    content_type: str
    wall_s: float
    ttft_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    usage_present: bool
    done_received: bool
    finish_reason: Optional[str]
    reasoning_content: str
    content: str
    chunks_received: int
    error: Optional[str] = None
    logprobs_present: bool = False

    def canonical_digest(self) -> str:
        payload = json.dumps(
            {
                "reasoning_content": self.reasoning_content,
                "content": self.content,
                "finish_reason": self.finish_reason,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass
class BenchmarkCaseResult:
    name: str
    kind: str  # "decode" | "prefill" | "longctx_decode"
    concurrency: int
    temperature: float
    max_tokens: int
    requests_ok: int
    requests_total: int
    prompt_tokens_total: int
    completion_tokens_total: int
    tok: int  # primary token count shown in table (completion for decode, prompt for PF)
    ttft_avg_s: float
    ttft_p50_s: float
    ttft_max_s: float
    wall_s: float
    agg_tok_s: float
    dec_tok_s: float
    acc_per_step: float
    tok_per_step: float
    avg_k: float
    ms_per_step: float
    steps_delta: int
    spec_slot_steps_delta: int
    draft_tokens_delta: int
    accepted_tokens_delta: int
    emitted_tokens_delta: int
    sam_accepted_delta: int
    prefix_hits_delta: int
    prefix_misses_delta: int
    active_slots_after: int
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# HTTP / SSE / Metrics Client (stdlib only)
# ---------------------------------------------------------------------------
class OpenAIClient:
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

    def get_text(self, suffix: str, timeout: float = 15.0) -> Tuple[int, str, str]:
        conn = self._connect(timeout=timeout)
        try:
            conn.request("GET", self._path(suffix), headers={"Connection": "close"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            ctype = resp.getheader("Content-Type", "")
            return resp.status, ctype, body
        finally:
            conn.close()

    def check_health(self) -> Tuple[bool, str]:
        try:
            code, _, body = self.get_text("/health", timeout=10.0)
            return code == 200, f"HTTP {code}: {body.strip()}"
        except Exception as exc:
            return False, str(exc)

    def detect_model(self, fallback: str = "deepseek-v4.1-flash-1214") -> str:
        try:
            code, _, body = self.get_text("/v1/models", timeout=10.0)
            if code == 200:
                data = json.loads(body)
                items = data.get("data") or []
                if items and isinstance(items[0], dict) and items[0].get("id"):
                    return str(items[0]["id"])
        except Exception:
            pass
        return fallback

    def get_metrics(self) -> Dict[str, float]:
        code, _, body = self.get_text("/metrics", timeout=10.0)
        if code != 200:
            raise RuntimeError(f"GET /metrics failed with HTTP {code}: {body[:200]}")
        return parse_prometheus_metrics(body)

    def chat_completion_stream(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        seed: Optional[int] = 42,
        reasoning_effort: Optional[int] = None,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> RequestResult:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if seed is not None:
            payload["seed"] = seed
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if extra_fields:
            payload.update(extra_fields)

        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "close",
        }

        conn = self._connect()
        t_start = time.perf_counter()
        t_first_tok: Optional[float] = None
        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        usage_present = False
        done_received = False
        finish_reason: Optional[str] = None
        chunks_received = 0
        logprobs_present = False
        status_code = 0
        content_type = ""

        try:
            conn.request("POST", self._path("/v1/chat/completions"), body=body_bytes, headers=headers)
            resp = conn.getresponse()
            status_code = resp.status
            content_type = resp.getheader("Content-Type", "")
            if status_code != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                wall_s = time.perf_counter() - t_start
                return RequestResult(
                    ok=False,
                    status_code=status_code,
                    content_type=content_type,
                    wall_s=wall_s,
                    ttft_s=wall_s,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    usage_present=False,
                    done_received=False,
                    finish_reason=None,
                    reasoning_content="",
                    content="",
                    chunks_received=0,
                    error=f"HTTP {status_code}: {err_body[:300]}",
                )

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    done_received = True
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Malformed SSE JSON chunk: {exc}: {data_str[:160]}")

                chunks_received += 1
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    usage_present = True
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or 0)
                    total_tokens = int(usage.get("total_tokens", total_tokens) or 0)

                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    if c0.get("logprobs") is not None:
                        logprobs_present = True
                    fr = c0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)
                    delta = c0.get("delta")
                    if isinstance(delta, dict):
                        rc = delta.get("reasoning_content")
                        if isinstance(rc, str) and rc:
                            if t_first_tok is None:
                                t_first_tok = time.perf_counter()
                            reasoning_parts.append(rc)
                        ct = delta.get("content")
                        if isinstance(ct, str) and ct:
                            if t_first_tok is None:
                                t_first_tok = time.perf_counter()
                            content_parts.append(ct)

            t_end = time.perf_counter()
            wall_s = max(t_end - t_start, 1e-9)
            ttft_s = max((t_first_tok - t_start) if t_first_tok is not None else wall_s, 1e-9)
            stream_err = ""
            if not done_received:
                stream_err = "SSE stream ended (EOF) before [DONE]"
            elif finish_reason not in ("stop", "length"):
                stream_err = f"Missing/invalid terminal finish_reason={finish_reason!r}"
            elif not usage_present or completion_tokens <= 0:
                stream_err = f"Missing/invalid usage payload (usage_present={usage_present}, completion_tokens={completion_tokens})"
            return RequestResult(
                ok=(stream_err == ""),
                status_code=status_code,
                content_type=content_type,
                wall_s=wall_s,
                ttft_s=ttft_s,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens or (prompt_tokens + completion_tokens),
                usage_present=usage_present,
                done_received=done_received,
                finish_reason=finish_reason,
                reasoning_content="".join(reasoning_parts),
                content="".join(content_parts),
                chunks_received=chunks_received,
                logprobs_present=logprobs_present,
                error=stream_err,
            )
        except Exception as exc:
            wall_s = max(time.perf_counter() - t_start, 1e-9)
            return RequestResult(
                ok=False,
                status_code=status_code,
                content_type=content_type,
                wall_s=wall_s,
                ttft_s=wall_s,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                usage_present=usage_present,
                done_received=done_received,
                finish_reason=finish_reason,
                reasoning_content="".join(reasoning_parts),
                content="".join(content_parts),
                chunks_received=chunks_received,
                error=str(exc),
                logprobs_present=logprobs_present,
            )
        finally:
            conn.close()

    def chat_completion_json(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = 42,
        reasoning_effort: Optional[int] = None,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> RequestResult:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if extra_fields:
            payload.update(extra_fields)

        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "close"}
        conn = self._connect()
        t_start = time.perf_counter()
        status_code = 0
        content_type = ""
        try:
            conn.request("POST", self._path("/v1/chat/completions"), body=body_bytes, headers=headers)
            resp = conn.getresponse()
            status_code = resp.status
            content_type = resp.getheader("Content-Type", "")
            raw = resp.read().decode("utf-8", errors="replace")
            wall_s = max(time.perf_counter() - t_start, 1e-9)
            if status_code != 200:
                return RequestResult(
                    ok=False,
                    status_code=status_code,
                    content_type=content_type,
                    wall_s=wall_s,
                    ttft_s=wall_s,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    usage_present=False,
                    done_received=False,
                    finish_reason=None,
                    reasoning_content="",
                    content="",
                    chunks_received=0,
                    error=f"HTTP {status_code}: {raw[:300]}",
                )
            data = json.loads(raw)
            usage = data.get("usage")
            usage_present = isinstance(usage, dict)
            pt = int(usage.get("prompt_tokens", 0) or 0) if usage_present else 0
            ct = int(usage.get("completion_tokens", 0) or 0) if usage_present else 0
            tt = int(usage.get("total_tokens", 0) or 0) if usage_present else 0
            choices = data.get("choices") or []
            c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
            msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
            rc = str(msg.get("reasoning_content") or "")
            content = str(msg.get("content") or "")
            fr = c0.get("finish_reason")
            logprobs_present = c0.get("logprobs") is not None
            return RequestResult(
                ok=True,
                status_code=status_code,
                content_type=content_type,
                wall_s=wall_s,
                ttft_s=wall_s,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=tt,
                usage_present=usage_present,
                done_received=True,
                finish_reason=str(fr) if fr is not None else None,
                reasoning_content=rc,
                content=content,
                chunks_received=1,
                logprobs_present=logprobs_present,
            )
        except Exception as exc:
            wall_s = max(time.perf_counter() - t_start, 1e-9)
            return RequestResult(
                ok=False,
                status_code=status_code,
                content_type=content_type,
                wall_s=wall_s,
                ttft_s=wall_s,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                usage_present=False,
                done_received=False,
                finish_reason=None,
                reasoning_content="",
                content="",
                chunks_received=0,
                error=str(exc),
            )
        finally:
            conn.close()

    def abort_mid_stream(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        chunks_before_abort: int = 2,
    ) -> Tuple[bool, int, str]:
        """Open a streaming request, read a few SSE chunks, then forcibly close the TCP socket."""
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "stream": True,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        conn = self._connect(timeout=60.0)
        seen = 0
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
                return False, 0, f"HTTP {resp.status}: {err[:200]}"
            saw_done = False
            while seen < chunks_before_abort:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    seen += 1
            # Abruptly shut down & close socket mid-stream to exercise server cancel path.
            if conn.sock is not None:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            conn.close()
            ok = (seen >= chunks_before_abort) and (not saw_done)
            detail = (
                f"aborted mid-stream after {seen}/{chunks_before_abort} SSE chunk(s)"
                if ok
                else f"premature stream end before abort target ({seen}/{chunks_before_abort}, done={saw_done})"
            )
            return ok, seen, detail
        except Exception as exc:
            return False, seen, str(exc)
        finally:
            try:
                conn.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Prometheus Metrics Parsing & Deltas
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
        name, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
            if math.isfinite(val):
                out[name] = val
        except ValueError:
            continue
    return out


def metrics_delta(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, int]:
    keys = [
        "ds41_steps_total",
        "ds41_draft_tokens_total",
        "ds41_accepted_tokens_total",
        "ds41_emitted_tokens_total",
        "ds41_spec_slot_steps_total",
        "ds41_sam_accepted_total",
        "ds41_prefix_cache_hits",
        "ds41_prefix_cache_misses",
    ]
    out: Dict[str, int] = {}
    for k in keys:
        d = int(round(after.get(k, 0.0) - before.get(k, 0.0)))
        out[k] = max(0, d)
    out["ds41_active_slots_after"] = int(round(after.get("ds41_active_slots", 0.0)))
    out["ds41_kv_used_tokens_after"] = int(round(after.get("ds41_kv_used_tokens", 0.0)))
    return out


# ---------------------------------------------------------------------------
# RDMA Counter Snapshotter (packet_seq_err)
# ---------------------------------------------------------------------------
def read_rdma_packet_seq_err(
    hosts: List[str],
    ssh_cmd: str = "ssh -o BatchMode=yes -o ConnectTimeout=5",
) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
    """Read /sys/class/infiniband/*/ports/*/hw_counters/packet_seq_err per host."""
    readings: Dict[str, Dict[str, int]] = {}
    errors: List[str] = []
    remote_script = (
        'for f in /sys/class/infiniband/*/ports/*/hw_counters/packet_seq_err; do '
        'if [ -r "$f" ]; then printf "%s=%s\\n" "$f" "$(cat "$f")"; fi; done'
    )
    ssh_parts = shlex.split(ssh_cmd)
    for host in hosts:
        host = host.strip()
        if not host:
            continue
        readings[host] = {}
        try:
            if host in ("local", "localhost", "127.0.0.1"):
                paths = sorted(glob.glob("/sys/class/infiniband/*/ports/*/hw_counters/packet_seq_err"))
                for p in paths:
                    with open(p, "r", encoding="utf-8") as fh:
                        readings[host][p] = int(fh.read().strip())
            else:
                proc = subprocess.run(
                    ssh_parts + [host, remote_script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode != 0:
                    errors.append(f"{host}: ssh rc={proc.returncode} stderr={proc.stderr.strip()[:160]}")
                    continue
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    try:
                        readings[host][k] = int(v.strip())
                    except ValueError:
                        errors.append(f"{host}: non-integer counter {line!r}")
        except Exception as exc:
            errors.append(f"{host}: {exc}")
    return readings, errors


def diff_rdma_counters(
    before: Dict[str, Dict[str, int]],
    after: Dict[str, Dict[str, int]],
    errors_before: List[str],
    errors_after: List[str],
) -> Dict[str, Any]:
    all_errors = list(errors_before) + list(errors_after)
    per_host: Dict[str, Dict[str, Any]] = {}
    total_delta = 0
    counters_found = 0
    for host in sorted(set(before.keys()) | set(after.keys())):
        b_map = before.get(host, {})
        a_map = after.get(host, {})
        if not b_map or not a_map:
            all_errors.append(f"{host}: empty RDMA counter snapshot (before={len(b_map)}, after={len(a_map)})")
        if set(b_map.keys()) != set(a_map.keys()):
            all_errors.append(
                f"{host}: mismatched RDMA counter keys (before={len(b_map)}, after={len(a_map)})"
            )
        dev_entries: Dict[str, Dict[str, int]] = {}
        for path in sorted(set(b_map.keys()) | set(a_map.keys())):
            if path not in b_map or path not in a_map:
                continue
            b_val = b_map[path]
            a_val = a_map[path]
            delta = a_val - b_val
            if delta < 0:
                all_errors.append(f"{host}: counter reset/decreased on {path} ({b_val} -> {a_val})")
            # Short display key like rocep1s0f0:p1
            parts = path.split("/")
            label = path
            if len(parts) >= 7:
                label = f"{parts[4]}:p{parts[6]}"
            dev_entries[label] = {"before": b_val, "after": a_val, "delta": delta, "path": path}
            total_delta += max(0, delta)
            counters_found += 1
        per_host[host] = dev_entries
    passed = (len(all_errors) == 0) and (counters_found > 0) and (total_delta == 0)
    return {
        "pass": passed,
        "total_delta": total_delta,
        "counters_found": counters_found,
        "per_host": per_host,
        "errors": all_errors,
    }


# ---------------------------------------------------------------------------
# Benchmark Execution Helpers
# ---------------------------------------------------------------------------
def run_benchmark_case(
    client: OpenAIClient,
    model: str,
    name: str,
    kind: str,
    prompts: List[str],
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: Optional[int],
) -> BenchmarkCaseResult:
    concurrency = len(prompts)
    m_before = client.get_metrics()

    barrier = threading.Barrier(concurrency)
    results: List[Optional[RequestResult]] = [None] * concurrency

    def _worker(idx: int) -> RequestResult:
        barrier.wait()
        return client.chat_completion_stream(
            model=model,
            prompt=prompts[idx],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
            seed=seed + idx,
            reasoning_effort=reasoning_effort,
        )

    t0 = time.perf_counter()
    if concurrency == 1:
        results[0] = client.chat_completion_stream(
            model=model,
            prompt=prompts[0],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {pool.submit(_worker, i): i for i in range(concurrency)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
    wall_s = max(time.perf_counter() - t0, 1e-9)

    m_after = client.get_metrics()
    dm = metrics_delta(m_before, m_after)

    res_list = [r for r in results if r is not None]
    ok_res = [r for r in res_list if r.ok]
    errors = [r.error for r in res_list if not r.ok and r.error]

    prompt_tok_total = sum(r.prompt_tokens for r in ok_res)
    comp_tok_total = sum(r.completion_tokens for r in ok_res)
    ttfts = [r.ttft_s for r in ok_res] if ok_res else [wall_s]
    ttft_avg_s = statistics.mean(ttfts)
    ttft_p50_s = statistics.median(ttfts)
    ttft_max_s = max(ttfts)

    if kind == "prefill":
        # Cold prefill throughput: prompt tokens / TTFT (pure prefill + 1st token latency)
        primary_tok = prompt_tok_total
        agg_tok_s = (prompt_tok_total / max(ttft_avg_s, 1e-9)) if ok_res else 0.0
        dec_tok_s = (prompt_tok_total / wall_s) if ok_res else 0.0
    else:
        primary_tok = comp_tok_total
        agg_tok_s = (comp_tok_total / wall_s) if ok_res else 0.0
        # Pure post-TTFT decode throughput summed across active streams.
        stream_dec_rates: List[float] = []
        for r in ok_res:
            dec_window = r.wall_s - r.ttft_s
            if r.completion_tokens > 1 and dec_window > 1e-6:
                stream_dec_rates.append((r.completion_tokens - 1) / dec_window)
            elif r.completion_tokens > 0:
                stream_dec_rates.append(r.completion_tokens / max(r.wall_s, 1e-9))
        dec_tok_s = sum(stream_dec_rates) if stream_dec_rates else agg_tok_s

    d_steps = dm["ds41_steps_total"]
    d_spec = dm["ds41_spec_slot_steps_total"]
    d_draft = dm["ds41_draft_tokens_total"]
    d_acc = dm["ds41_accepted_tokens_total"]
    d_emit = dm["ds41_emitted_tokens_total"]
    d_sam = dm["ds41_sam_accepted_total"]

    acc_per_step = (d_acc / d_spec) if d_spec > 0 else 0.0
    tok_per_step = (d_emit / d_steps) if d_steps > 0 else 0.0
    avg_k = (d_draft / d_spec) if d_spec > 0 else 0.0
    ms_per_step = ((wall_s * 1000.0) / d_steps) if d_steps > 0 else 0.0

    return BenchmarkCaseResult(
        name=name,
        kind=kind,
        concurrency=concurrency,
        temperature=temperature,
        max_tokens=max_tokens,
        requests_ok=len(ok_res),
        requests_total=concurrency,
        prompt_tokens_total=prompt_tok_total,
        completion_tokens_total=comp_tok_total,
        tok=primary_tok,
        ttft_avg_s=ttft_avg_s,
        ttft_p50_s=ttft_p50_s,
        ttft_max_s=ttft_max_s,
        wall_s=wall_s,
        agg_tok_s=agg_tok_s,
        dec_tok_s=dec_tok_s,
        acc_per_step=acc_per_step,
        tok_per_step=tok_per_step,
        avg_k=avg_k,
        ms_per_step=ms_per_step,
        steps_delta=d_steps,
        spec_slot_steps_delta=d_spec,
        draft_tokens_delta=d_draft,
        accepted_tokens_delta=d_acc,
        emitted_tokens_delta=d_emit,
        sam_accepted_delta=d_sam,
        prefix_hits_delta=dm["ds41_prefix_cache_hits"],
        prefix_misses_delta=dm["ds41_prefix_cache_misses"],
        active_slots_after=dm["ds41_active_slots_after"],
        errors=errors,
    )


def run_warmup(client: OpenAIClient, model: str, reasoning_effort: Optional[int]) -> Dict[str, Any]:
    prompt = f"{make_salt('warmup')} Briefly summarize what TCP flow control does in two sentences."
    r = client.chat_completion_stream(
        model=model,
        prompt=prompt,
        max_tokens=32,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        reasoning_effort=reasoning_effort,
    )
    return {
        "ok": r.ok,
        "wall_s": round(r.wall_s, 4),
        "ttft_s": round(r.ttft_s, 4),
        "completion_tokens": r.completion_tokens,
        "error": r.error,
    }


def build_suite_cases(
    mode: str, concurrencies: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    def add_decode_and_prefill() -> None:
        cases.append({
            "name": "C1_code",
            "kind": "decode",
            "prompts": [f"{make_salt('C1_code')} {CODE_PROMPT}"],
            "max_tokens": 384,
            "temperature": 0.0,
        })
        cases.append({
            "name": "C1_prose",
            "kind": "decode",
            "prompts": [f"{make_salt('C1_prose')} {PROSE_PROMPTS[0]}"],
            "max_tokens": 384,
            "temperature": 1.0,
        })
        levels = concurrencies
        if levels is None:
            levels = [2, 4, 8, 16, 32, 64] if mode == "full" else [2, 4, 8, 16]
        for c in levels:
            prompts = [
                f"{make_salt(f'C{c}_{i}')} {PROSE_PROMPTS[i % len(PROSE_PROMPTS)]}"
                for i in range(c)
            ]
            cases.append({
                "name": f"C{c}",
                "kind": "decode",
                "prompts": prompts,
                "max_tokens": 256,
                "temperature": 1.0,
            })
        for label, ntok in (("PF_4K", 4096), ("PF_8K", 8192), ("PF_16K", 16384), ("PF_32K", 32768)):
            cases.append({
                "name": label,
                "kind": "prefill",
                "prompts": [
                    build_cold_long_prompt(
                        ntok,
                        label,
                        "State the first and last record IDs and summarize the main anomaly in one sentence.",
                    )
                ],
                "max_tokens": 1,
                "temperature": 0.0,
            })

    def add_longctx() -> None:
        for label, ntok in (("PF_64K", 65536), ("PF_128K", 131072)):
            cases.append({
                "name": label,
                "kind": "prefill",
                "prompts": [
                    build_cold_long_prompt(
                        ntok,
                        label,
                        "Identify the highest record index and summarize the dominant trend in one sentence.",
                    )
                ],
                "max_tokens": 1,
                "temperature": 0.0,
            })
        for label, ntok in (("LongCtx_16K_decode", 16384), ("LongCtx_64K_decode", 65536)):
            cases.append({
                "name": label,
                "kind": "longctx_decode",
                "prompts": [
                    build_cold_long_prompt(
                        ntok,
                        label,
                        "Synthesize a structured engineering report highlighting patterns across the subsystems.",
                    )
                ],
                "max_tokens": 192,
                "temperature": 1.0,
            })

    if mode == "quick":
        add_decode_and_prefill()
    elif mode == "longctx":
        add_longctx()
    elif mode == "full":
        add_decode_and_prefill()
        add_longctx()
    else:
        raise ValueError(f"Unsupported benchmark mode: {mode}")
    return cases


def run_t1_determinism_gate(
    client: OpenAIClient,
    model: str,
    seed: int,
    reasoning_effort: Optional[int],
    max_tokens: int = 128,
) -> Dict[str, Any]:
    """Pass 19A: T=1.0 Thinking-ON 8/8 concurrent + solo-vs-C8 byte-identical determinism gate."""
    n_det = 8
    det_prompt = f"{make_salt('qualify_det8_t1')} {DETERMINISM_PROMPT}"

    # 1. Solo C1 reference request (temperature=1.0, top_p=1.0, seed=seed, thinking ON)
    t_solo0 = time.perf_counter()
    solo_res = client.chat_completion_stream(
        model=model,
        prompt=det_prompt,
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    solo_wall_s = time.perf_counter() - t_solo0
    solo_ok = bool(solo_res.ok and (solo_res.content or solo_res.reasoning_content) and solo_res.completion_tokens > 0)
    solo_digest = solo_res.canonical_digest() if solo_ok else ""

    # 2. 8x concurrent C8 barrier batch with identical prompt + seed + T=1.0
    barrier = threading.Barrier(n_det)
    det_results: List[Optional[RequestResult]] = [None] * n_det

    def _det_t1_worker(i: int) -> RequestResult:
        barrier.wait()
        return client.chat_completion_stream(
            model=model,
            prompt=det_prompt,
            max_tokens=max_tokens,
            temperature=1.0,
            top_p=1.0,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )

    t_det0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_det) as pool:
        futs = {pool.submit(_det_t1_worker, i): i for i in range(n_det)}
        for fut in concurrent.futures.as_completed(futs):
            det_results[futs[fut]] = fut.result()
    det_wall_s = time.perf_counter() - t_det0

    det_list = [r for r in det_results if r is not None]
    det_ok = [r for r in det_list if r.ok and (r.content or r.reasoning_content) and r.completion_tokens > 0]
    digests = [r.canonical_digest() for r in det_ok]
    unique_digests = sorted(set(digests))
    ref_digest = digests[0] if digests else ""
    matched = sum(1 for d in digests if d == ref_digest) if ref_digest else 0
    solo_matches_c8 = bool(solo_ok and ref_digest and (solo_digest == ref_digest))
    det_t1_pass = (len(det_ok) == n_det) and (len(unique_digests) == 1) and solo_matches_c8
    errors: List[str] = []
    if solo_res.error:
        errors.append(f"solo: {solo_res.error}")
    for r in det_list:
        if r.error:
            errors.append(r.error)

    return {
        "pass": det_t1_pass,
        "matched": matched,
        "total": n_det,
        "requests_ok": len(det_ok),
        "unique_digests": len(unique_digests),
        "solo_ok": solo_ok,
        "solo_matches_c8": solo_matches_c8,
        "solo_sha256": solo_digest,
        "sha256": ref_digest,
        "temperature": 1.0,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
        "solo_wall_s": round(solo_wall_s, 4),
        "wall_s": round(det_wall_s, 4),
        "solo_completion_tokens": solo_res.completion_tokens,
        "completion_tokens": [r.completion_tokens for r in det_list],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Qualification Gates (--mode qualify)
# ---------------------------------------------------------------------------
def run_qualification_suite(
    client: OpenAIClient,
    model: str,
    seed: int,
    reasoning_effort: Optional[int],
    rdma_hosts: List[str],
    ssh_cmd: str,
) -> Dict[str, Any]:
    gates: Dict[str, Any] = {}

    rdma_before: Dict[str, Dict[str, int]] = {}
    rdma_err_before: List[str] = []
    if rdma_hosts:
        rdma_before, rdma_err_before = read_rdma_packet_seq_err(rdma_hosts, ssh_cmd=ssh_cmd)

    # Gate 1: 8/8 Concurrent Determinism (T=0.0, seed=42, max_tokens=128)
    n_det = 8
    det_prompt = f"{make_salt('qualify_det8')} {DETERMINISM_PROMPT}"
    barrier = threading.Barrier(n_det)
    det_results: List[Optional[RequestResult]] = [None] * n_det

    def _det_worker(i: int) -> RequestResult:
        barrier.wait()
        return client.chat_completion_stream(
            model=model,
            prompt=det_prompt,
            max_tokens=128,
            temperature=0.0,
            top_p=1.0,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )

    t_det0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_det) as pool:
        futs = {pool.submit(_det_worker, i): i for i in range(n_det)}
        for fut in concurrent.futures.as_completed(futs):
            det_results[futs[fut]] = fut.result()
    det_wall_s = time.perf_counter() - t_det0

    det_list = [r for r in det_results if r is not None]
    det_ok = [r for r in det_list if r.ok and (r.content or r.reasoning_content) and r.completion_tokens > 0]
    digests = [r.canonical_digest() for r in det_ok]
    unique_digests = sorted(set(digests))
    ref_digest = digests[0] if digests else ""
    matched = sum(1 for d in digests if d == ref_digest) if ref_digest else 0
    det_pass = (len(det_ok) == n_det) and (len(unique_digests) == 1)
    gates["determinism_8x8"] = {
        "pass": det_pass,
        "matched": matched,
        "total": n_det,
        "requests_ok": len(det_ok),
        "unique_digests": len(unique_digests),
        "sha256": ref_digest,
        "wall_s": round(det_wall_s, 4),
        "completion_tokens": [r.completion_tokens for r in det_list],
        "errors": [r.error for r in det_list if r.error],
    }

    # Gate 1b (Pass 19A): 8/8 Concurrent + Solo-vs-C8 Determinism (T=1.0, Thinking ON, seed=42)
    gates["determinism_8x8_t1"] = run_t1_determinism_gate(
        client=client,
        model=model,
        seed=seed,
        reasoning_effort=reasoning_effort,
        max_tokens=128,
    )

    # Gate 2a: Streaming SSE [DONE] + OpenAI Usage Contract
    stream_res = client.chat_completion_stream(
        model=model,
        prompt=f"{make_salt('qualify_sse')} List three key properties of a lock-free queue.",
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    usage_valid = (
        stream_res.usage_present
        and stream_res.prompt_tokens > 0
        and stream_res.completion_tokens > 0
        and stream_res.total_tokens == (stream_res.prompt_tokens + stream_res.completion_tokens)
    )
    sse_ctype_ok = "text/event-stream" in stream_res.content_type.lower()
    stream_pass = (
        stream_res.ok
        and sse_ctype_ok
        and stream_res.done_received
        and stream_res.chunks_received > 0
        and bool(stream_res.content or stream_res.reasoning_content)
        and stream_res.finish_reason in ("stop", "length")
        and usage_valid
    )
    gates["streaming_usage"] = {
        "pass": stream_pass,
        "status_code": stream_res.status_code,
        "content_type": stream_res.content_type,
        "done_received": stream_res.done_received,
        "chunks_received": stream_res.chunks_received,
        "finish_reason": stream_res.finish_reason,
        "usage_present": stream_res.usage_present,
        "prompt_tokens": stream_res.prompt_tokens,
        "completion_tokens": stream_res.completion_tokens,
        "total_tokens": stream_res.total_tokens,
        "error": stream_res.error,
    }

    # Gate 2b: Non-streaming JSON + Logprobs Probe
    lp_res = client.chat_completion_json(
        model=model,
        prompt=f"{make_salt('qualify_lp')} Reply with the single word: READY.",
        max_tokens=24,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
        reasoning_effort=reasoning_effort,
        extra_fields={"logprobs": True, "top_logprobs": 3},
    )
    lp_usage_ok = (
        lp_res.usage_present
        and lp_res.prompt_tokens > 0
        and lp_res.completion_tokens > 0
        and lp_res.total_tokens == (lp_res.prompt_tokens + lp_res.completion_tokens)
    )
    lp_pass = lp_res.ok and lp_usage_ok and bool(lp_res.content or lp_res.reasoning_content)
    gates["logprobs_and_json_usage"] = {
        "pass": lp_pass,
        "status_code": lp_res.status_code,
        "logprobs_status": "returned" if lp_res.logprobs_present else "ignored_gracefully",
        "usage_valid": lp_usage_ok,
        "prompt_tokens": lp_res.prompt_tokens,
        "completion_tokens": lp_res.completion_tokens,
        "total_tokens": lp_res.total_tokens,
        "error": lp_res.error,
    }

    # Gate 2c: Mid-Stream Client Disconnect / Slot Cleanup
    metrics_before = client.get_metrics()
    has_slots_before = "ds41_active_slots" in metrics_before
    slots_before = int(round(metrics_before["ds41_active_slots"])) if has_slots_before else -1
    aborted_ok, chunks_before_abort, abort_msg = client.abort_mid_stream(
        model=model,
        prompt=f"{make_salt('qualify_cancel')} Write a detailed 400-word essay on distributed systems fault tolerance.",
        max_tokens=512,
        chunks_before_abort=2,
    )
    deadline = time.perf_counter() + 10.0
    slots_after = -1
    has_slots_after = False
    while time.perf_counter() < deadline:
        m_now = client.get_metrics()
        if "ds41_active_slots" in m_now:
            has_slots_after = True
            slots_after = int(round(m_now["ds41_active_slots"]))
            if has_slots_before and slots_after <= slots_before and slots_after == 0:
                break
        time.sleep(0.1)
    post_health_ok, post_health_msg = client.check_health()
    cancel_pass = (
        aborted_ok
        and has_slots_before
        and has_slots_after
        and (slots_after == 0)
        and post_health_ok
    )
    gates["disconnect_cleanup"] = {
        "pass": cancel_pass,
        "slots_before": slots_before,
        "chunks_before_abort": chunks_before_abort,
        "slots_after": slots_after,
        "post_health_ok": post_health_ok,
        "detail": abort_msg if post_health_ok else f"{abort_msg}; post-health={post_health_msg}",
    }

    # Gate 3: Optional RDMA packet_seq_err Counter Check
    if rdma_hosts:
        rdma_after, rdma_err_after = read_rdma_packet_seq_err(rdma_hosts, ssh_cmd=ssh_cmd)
        rdma_report = diff_rdma_counters(rdma_before, rdma_after, rdma_err_before, rdma_err_after)
        rdma_report["skipped"] = False
        gates["rdma_counters"] = rdma_report
    else:
        gates["rdma_counters"] = {
            "pass": True,
            "skipped": True,
            "total_delta": 0,
            "detail": "Skipped (pass --check-rdma-hosts spark-01,spark-02,spark-03,spark-04 to enable)",
        }

    overall_pass = all(bool(g.get("pass")) for g in gates.values())
    return {
        "overall_pass": overall_pass,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Rich Console Reporting
# ---------------------------------------------------------------------------
def print_bench_table(rows: List[BenchmarkCaseResult]) -> None:
    hdr = (
        f"{'Test':<20} {'ok/req':>6} {'tok':>7} {'ttft_avg':>8} {'ttft_p50':>8} {'ttft_max':>8} {'wall':>7} "
        f"{'agg_tok/s':>10} {'dec_tok/s':>10} {'acc/step':>8} {'avg_K':>6} "
        f"{'ms/step':>8} {'reused':>6}"
    )
    sep = "-" * len(hdr)
    print("\n" + sep)
    print(hdr)
    print(sep)
    for r in rows:
        requests = f"{r.requests_ok}/{r.requests_total}"
        print(
            f"{r.name:<20} {requests:>6} {r.tok:>7d} {r.ttft_avg_s:>7.3f}s "
            f"{r.ttft_p50_s:>7.3f}s {r.ttft_max_s:>7.3f}s "
            f"{r.wall_s:>6.2f}s {r.agg_tok_s:>10.1f} {r.dec_tok_s:>10.1f} "
            f"{r.acc_per_step:>8.2f} {r.avg_k:>6.2f} {r.ms_per_step:>7.2f}ms "
            f"{r.prefix_hits_delta:>6d}"
        )
    print(sep)

    pf_reused = [r for r in rows if r.kind == "prefill" and r.prefix_hits_delta > 0]
    if pf_reused:
        names = ", ".join(f"{r.name}(reused={r.prefix_hits_delta})" for r in pf_reused)
        print(f"WARNING: Non-zero prefix reuse detected during cold PF tests: {names}")


def print_qualify_report(qual: Dict[str, Any]) -> None:
    print("\n=== Lossless Qualification Suite Report ===")
    gates = qual["gates"]
    det = gates["determinism_8x8"]
    print(
        f"[{'PASS' if det['pass'] else 'FAIL'}] 8/8 Concurrent Determinism (T=0, seed): "
        f"{det['matched']}/{det['total']} byte-identical (unique={det['unique_digests']}, "
        f"sha256={det['sha256'][:16] or 'none'}, wall={det['wall_s']:.2f}s)"
    )
    if "determinism_8x8_t1" in gates:
        dt1 = gates["determinism_8x8_t1"]
        print(
            f"[{'PASS' if dt1['pass'] else 'FAIL'}] 8/8 + Solo-vs-C8 Determinism (T=1.0, thinking ON, seed={dt1['seed']}): "
            f"{dt1['matched']}/{dt1['total']} byte-identical, solo_matches_c8={dt1['solo_matches_c8']} "
            f"(unique={dt1['unique_digests']}, sha256={dt1['sha256'][:16] or 'none'}, "
            f"solo={dt1['solo_wall_s']:.2f}s, c8={dt1['wall_s']:.2f}s)"
        )
    st = gates["streaming_usage"]
    print(
        f"[{'PASS' if st['pass'] else 'FAIL'}] Streaming SSE [DONE] & Usage: "
        f"http={st['status_code']}, done={st['done_received']}, chunks={st['chunks_received']}, "
        f"finish={st['finish_reason']}, usage=({st['prompt_tokens']}+{st['completion_tokens']}={st['total_tokens']})"
    )
    lp = gates["logprobs_and_json_usage"]
    print(
        f"[{'PASS' if lp['pass'] else 'FAIL'}] Non-Streaming JSON & Logprobs Probe: "
        f"http={lp['status_code']}, logprobs={lp['logprobs_status']}, usage_valid={lp['usage_valid']}"
    )
    dc = gates["disconnect_cleanup"]
    print(
        f"[{'PASS' if dc['pass'] else 'FAIL'}] Mid-Stream Client Disconnect Slot Cleanup: "
        f"slots_before={dc['slots_before']} -> aborted({dc['chunks_before_abort']} chunks) -> "
        f"slots_after={dc['slots_after']}, post_health={dc['post_health_ok']}"
    )
    rd = gates["rdma_counters"]
    if rd.get("skipped"):
        print(f"[SKIP] RDMA packet_seq_err Counter Check: {rd['detail']}")
    else:
        print(
            f"[{'PASS' if rd['pass'] else 'FAIL'}] RDMA packet_seq_err Counter Check: "
            f"total_delta={rd['total_delta']}, counters_checked={rd['counters_found']}, errors={len(rd['errors'])}"
        )
        for host, devs in rd.get("per_host", {}).items():
            summary = ", ".join(
                f"{dev}:{vals['before']}->{vals['after']} (d={vals['delta']})"
                for dev, vals in devs.items()
            )
            print(f"       {host}: {summary or '(no readable counters)'}")
        for err in rd.get("errors", []):
            print(f"       ERROR: {err}")
    print(f"OVERALL QUALIFICATION: {'PASS' if qual['overall_pass'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_concurrencies(value: str) -> List[int]:
    try:
        levels = [int(item) for item in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from None
    if len(set(levels)) != len(levels) or any(c < 2 or c > 64 for c in levels):
        raise argparse.ArgumentTypeError("use distinct concurrency levels from 2 to 64")
    return levels


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live 4-Spark ds41-fast benchmark & lossless qualification suite."
    )
    p.add_argument("--url", default="http://127.0.0.1:8199", help="Target OpenAI-compatible server URL")
    p.add_argument(
        "--mode",
        choices=("quick", "full", "qualify", "longctx"),
        default="quick",
        help="Suite mode: quick | full | qualify | longctx",
    )
    p.add_argument(
        "--concurrencies", type=parse_concurrencies, metavar="N,N,...",
        help="Concurrent decode levels (quick: 2,4,8,16, full: 2,4,8,16,32,64). Keeps C1 and prefill cases.",
    )
    p.add_argument("--output-json", default="", help="Optional path to write structured JSON receipt")
    p.add_argument("--model", default="", help="Override model ID (default: auto-detect via /v1/models)")
    p.add_argument("--seed", type=int, default=42, help="Base deterministic seed (default: 42)")
    p.add_argument(
        "--reasoning-effort",
        type=int,
        default=None,
        help="Optional reasoning_effort (0..100); omit to use server default (thinking on)",
    )
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout seconds")
    p.add_argument(
        "--check-rdma-hosts",
        default="",
        help="Comma-separated SSH host list for packet_seq_err delta check (e.g. spark-01,spark-02,spark-03,spark-04)",
    )
    p.add_argument(
        "--check-t1-det",
        action="store_true",
        help="Run Pass 19A T=1.0 thinking-ON 8/8 + solo-vs-C8 determinism gate (also always run in --mode qualify)",
    )
    p.add_argument(
        "--ssh-cmd",
        default="ssh -o BatchMode=yes -o ConnectTimeout=5",
        help="SSH command template for --check-rdma-hosts",
    )
    args = p.parse_args(argv)
    if args.concurrencies is not None and args.mode not in ("quick", "full"):
        p.error("--concurrencies requires --mode quick or full")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    client = OpenAIClient(args.url, timeout=args.timeout)

    ok_health, health_detail = client.check_health()
    if not ok_health:
        print(f"ERROR: Server health check failed at {args.url}: {health_detail}", file=sys.stderr)
        return 2

    model = args.model or client.detect_model()
    rdma_hosts = [h.strip() for h in args.check_rdma_hosts.split(",") if h.strip()]

    print(f"ds41-fast bench_full_suite | url={args.url} | mode={args.mode} | model={model}")

    receipt: Dict[str, Any] = {
        "schema_version": "ds41_bench_full_suite_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "mode": args.mode,
        "model": model,
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
    }

    exit_code = 0

    if args.mode == "qualify":
        qual = run_qualification_suite(
            client=client,
            model=model,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            rdma_hosts=rdma_hosts,
            ssh_cmd=args.ssh_cmd,
        )
        receipt["qualification"] = qual
        print_qualify_report(qual)
        if not qual["overall_pass"]:
            exit_code = 1
    else:
        rdma_before: Dict[str, Dict[str, int]] = {}
        rdma_err_before: List[str] = []
        if rdma_hosts:
            rdma_before, rdma_err_before = read_rdma_packet_seq_err(rdma_hosts, ssh_cmd=args.ssh_cmd)

        warmup = run_warmup(client, model, args.reasoning_effort)
        receipt["warmup"] = warmup
        if not warmup["ok"]:
            print(f"WARNING: Warmup request failed: {warmup['error']}", file=sys.stderr)

        suite_cases = build_suite_cases(args.mode, args.concurrencies)
        rows: List[BenchmarkCaseResult] = []
        for idx, spec in enumerate(suite_cases):
            row = run_benchmark_case(
                client=client,
                model=model,
                name=spec["name"],
                kind=spec["kind"],
                prompts=spec["prompts"],
                max_tokens=spec["max_tokens"],
                temperature=spec["temperature"],
                seed=args.seed + idx * 100,
                reasoning_effort=args.reasoning_effort,
            )
            rows.append(row)
            if row.requests_ok < row.requests_total:
                exit_code = 1

        print_bench_table(rows)
        receipt["results"] = [asdict(r) for r in rows]

        if rdma_hosts:
            rdma_after, rdma_err_after = read_rdma_packet_seq_err(rdma_hosts, ssh_cmd=args.ssh_cmd)
            rdma_report = diff_rdma_counters(rdma_before, rdma_after, rdma_err_before, rdma_err_after)
            receipt["rdma_counters"] = rdma_report
            print(
                f"RDMA packet_seq_err delta: total={rdma_report['total_delta']} "
                f"({'PASS' if rdma_report['pass'] else 'FAIL'})"
            )
            if not rdma_report["pass"]:
                exit_code = 1

        # Verify all cold prefill cases had zero prefix reuse
        receipt["cold_prefill_zero_reuse"] = all(
            r.prefix_hits_delta == 0 for r in rows if r.kind == "prefill"
        )
        receipt["all_requests_ok"] = all(r.requests_ok == r.requests_total for r in rows)

        if args.check_t1_det:
            dt1 = run_t1_determinism_gate(
                client=client,
                model=model,
                seed=args.seed,
                reasoning_effort=args.reasoning_effort,
                max_tokens=128,
            )
            receipt["determinism_8x8_t1"] = dt1
            print(
                f"[{'PASS' if dt1['pass'] else 'FAIL'}] 8/8 + Solo-vs-C8 Determinism "
                f"(T=1.0, thinking ON, seed={dt1['seed']}): "
                f"{dt1['matched']}/{dt1['total']} byte-identical, solo_matches_c8={dt1['solo_matches_c8']} "
                f"(unique={dt1['unique_digests']}, sha256={dt1['sha256'][:16] or 'none'})"
            )
            if not dt1["pass"]:
                exit_code = 1

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_path = f"{args.output_json}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp_path, args.output_json)
        print(f"Saved JSON receipt to {args.output_json}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

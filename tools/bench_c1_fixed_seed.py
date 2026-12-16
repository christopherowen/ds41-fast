#!/usr/bin/env python3
"""Deterministic fixed-seed 12-prompt C1 T=1.0 speculation A/B harness (zero UUID-salt variance).

Uses 8 prose/reasoning prompts (seed base 42, seeds 42..49) and 4 code prompts
(seed base 142, seeds 142..145), temperature=1.0, top_p=1.0, thinking ON, so A/B
comparisons of lossless speculation settings (BlockVerify vs Shared-Gumbel,
Pass 26C micro-calibrator, WPR-v2, Pass 25B, tree parameters) measure true
acceptance & tok/s deltas without single-prompt random-salt noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple


PROSE_PROMPTS: List[str] = [
    "Explain in detail how TCP congestion control transitions from slow start to congestion avoidance, and compare CUBIC against BBR on high bandwidth-delay product links.",
    "Discuss the thermodynamic limits of heat engines, why Carnot efficiency cannot be exceeded, and how real combined-cycle gas turbines approach theoretical bounds.",
    "Compare the fiscal and monetary policy responses to the 1970s stagflation versus the 2008 financial crisis, focusing on central bank credibility.",
    "Trace the biochemical pathway of oxidative phosphorylation in mitochondria, explaining how the proton motive force drives ATP synthase.",
    "Explain why modern out-of-order superscalar CPUs use register renaming, reorder buffers, and speculative branch prediction, and where each bottleneck appears.",
    "Analyze the architectural trade-offs between LSM-trees and B+ trees in distributed storage engines under write-heavy versus range-scan workloads.",
    "Describe how error-correcting codes such as Reed-Solomon and LDPC protect high-speed serial links and flash memory against burst and random bit errors.",
    "Explain the difference between cooperative multitasking, preemptive kernel threads, and work-stealing async runtimes in latency-sensitive servers.",
]

CODE_PROMPTS: List[str] = [
    "Write a self-contained C++17 lock-free single-producer single-consumer ring buffer template with proper acquire/release memory ordering, cache-line padding, and a small test main().",
    "Implement a Python 3.12 async HTTP rate limiter using a token bucket with per-key fairness, burst allowance, and unit tests using asyncio.",
    "Write a Rust module implementing an arena-allocated radix tree (compact trie) supporting insert, exact lookup, and longest-prefix match without unsafe code.",
    "Implement a CUDA C++ kernel and host launcher for a numerically stable block-level row-wise softmax over FP32 inputs using warp shuffles and shared memory.",
]


def http_json(url: str, payload: Dict[str, Any] | None = None, timeout: float = 120.0) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_metrics(base_url: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=15.0) as resp:
        for line in resp.read().decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def run_suite(
    base_url: str,
    model: str,
    prompts: List[str],
    seed_base: int,
    max_tokens: int,
    temperature: float,
    tag: str,
) -> Dict[str, Any]:
    m0 = get_metrics(base_url)
    t_wall0 = time.perf_counter()
    total_tok = 0
    total_ttft = 0.0
    per_prompt: List[Dict[str, Any]] = []

    for i, prompt in enumerate(prompts):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": f"[{tag}#{i}] {prompt}"}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": seed_base + i,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttft = None
        tok_cnt = 0
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            for raw in resp:
                s = raw.decode("utf-8", errors="replace").strip()
                if not s.startswith("data:"):
                    continue
                payload_str = s[5:].strip()
                if payload_str == "[DONE]":
                    break
                obj = json.loads(payload_str)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        tok_cnt += 1
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens"):
                    tok_cnt = int(usage["completion_tokens"])
        dt = time.perf_counter() - t0
        ttft = dt if ttft is None else ttft
        dec_dt = max(1e-6, dt - ttft)
        total_tok += tok_cnt
        total_ttft += ttft
        per_prompt.append({
            "idx": i,
            "seed": seed_base + i,
            "tok": tok_cnt,
            "ttft_ms": round(ttft * 1000.0, 2),
            "wall_s": round(dt, 3),
            "dec_tok_s": round(max(0, tok_cnt - 1) / dec_dt, 2),
        })

    wall = time.perf_counter() - t_wall0
    m1 = get_metrics(base_url)

    def delta(k: str) -> float:
        return m1.get(k, 0.0) - m0.get(k, 0.0)

    steps = delta("ds41_spec_slot_steps_total") or delta("ds41_steps_total")
    drafts = delta("ds41_draft_tokens_total")
    acc = delta("ds41_accepted_tokens_total")
    dec_wall = max(1e-6, wall - total_ttft)
    return {
        "n_prompts": len(prompts),
        "total_tok": total_tok,
        "wall_s": round(wall, 3),
        "ttft_avg_ms": round((total_ttft / max(1, len(prompts))) * 1000.0, 2),
        "agg_tok_s": round(total_tok / max(1e-6, wall), 2),
        "dec_tok_s": round(max(0, total_tok - len(prompts)) / dec_wall, 2),
        "steps": int(steps),
        "acc_per_step": round(acc / max(1.0, steps), 3),
        "avg_k": round(drafts / max(1.0, steps), 3),
        "accept_pct": round(100.0 * acc / max(1.0, drafts), 2),
        "ms_per_step": round(1000.0 * dec_wall / max(1.0, steps), 2),
        "per_prompt": per_prompt,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tag", default="fixed_ab_v1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    prose = run_suite(args.url, args.model, PROSE_PROMPTS, 42, args.max_tokens, args.temperature, f"{args.tag}_prose")
    code = run_suite(args.url, args.model, CODE_PROMPTS, 142, args.max_tokens, args.temperature, f"{args.tag}_code")
    res = {"tag": args.tag, "temperature": args.temperature, "max_tokens": args.max_tokens, "prose": prose, "code": code}
    print(
        f"PROSE (8x{args.max_tokens} T={args.temperature}): "
        f"dec={prose['dec_tok_s']:.2f} agg={prose['agg_tok_s']:.2f} | "
        f"acc/st={prose['acc_per_step']:.3f} K={prose['avg_k']:.2f} ({prose['accept_pct']:.1f}%) "
        f"ms/st={prose['ms_per_step']:.2f} ttft={prose['ttft_avg_ms']:.1f}ms",
        flush=True,
    )
    print(
        f"CODE  (4x{args.max_tokens} T={args.temperature}): "
        f"dec={code['dec_tok_s']:.2f} agg={code['agg_tok_s']:.2f} | "
        f"acc/st={code['acc_per_step']:.3f} K={code['avg_k']:.2f} ({code['accept_pct']:.1f}%) "
        f"ms/st={code['ms_per_step']:.2f} ttft={code['ttft_avg_ms']:.1f}ms",
        flush=True,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

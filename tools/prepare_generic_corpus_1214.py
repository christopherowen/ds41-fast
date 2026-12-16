#!/usr/bin/env python3
"""6-Domain Generic Corpus Builder for DeepSeek-V4.1-Flash-1214 Teacher Trace Extraction.

Builds a clean, diverse, 100% generic 6-domain tokenized corpus aligned with
`train/eagle3/extract_teacher_traces.py` (`DOMAIN_NAMES` / `DOMAIN_TARGET_SHARES`):

  domain_id=0  assistant_prose      (25%)  Web / Wikipedia / assistant prose
  domain_id=1  math_reasoning       (25%)  Math / CoT / step-by-step reasoning
  domain_id=2  source_code          (15%)  Multi-language source code
  domain_id=3  file_edits_patches   (15%)  Code diffs / commits / unified patches
  domain_id=4  dsml_parallel_tools  (15%)  JSON tool calls & DeepSeek DSML invocations
  domain_id=5  multilingual_rare    ( 5%)  Polish, German, French, Spanish, CJK, etc.

Key properties:
  - Uses ONLY public, ungated Hugging Face datasets (zero HF token / auth required).
  - Dual fetch engine: fast `datasets` streaming when available, with automatic stdlib
    `urllib` fallback to the Hugging Face Datasets Server REST API (`/rows`), plus
    automatic source cascading if any individual dataset is unreachable or rate-limited.
  - Strict document-hash train/validation split BEFORE packing (zero prefix leakage).
  - Exact normalized content-hash deduplication across documents.
  - Packs into fixed-length `int32` sequences `[num_seqs, seq_len]` (each beginning with
    `bos_token_id`) interleaved across all 6 domains in exact 25/25/15/15/15/5 proportions
    so ANY prefix slice (e.g., first 5M tokens for early kill-gate, then resuming to 20M)
    maintains exact domain balance!
  - Outputs:
      <out_dir>/train_6domain.bin          int32 [N_train, seq_len]
      <out_dir>/train_6domain.domains.u8   uint8 [N_train]
      <out_dir>/train_6domain.meta.json    metadata & source receipts
      <out_dir>/val_6domain.bin            int32 [N_val, seq_len]
      <out_dir>/val_6domain.domains.u8     uint8 [N_val]
      <out_dir>/val_6domain.meta.json      validation metadata
  - Includes `--offline-smoke` mode (zero network) for fast local unit testing.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Import canonical domain names & shares from train/eagle3/extract_teacher_traces.py
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EAGLE_DIR = os.path.join(_REPO_ROOT, "train", "eagle3")
if _EAGLE_DIR not in sys.path:
    sys.path.insert(0, _EAGLE_DIR)

try:
    from extract_teacher_traces import DOMAIN_NAMES, DOMAIN_TARGET_SHARES
except Exception:
    DOMAIN_NAMES = (
        "assistant_prose",
        "math_reasoning",
        "source_code",
        "file_edits_patches",
        "dsml_parallel_tools",
        "multilingual_rare",
    )
    DOMAIN_TARGET_SHARES = (0.25, 0.25, 0.15, 0.15, 0.15, 0.05)


# ============================================================================
# Public Ungated Hugging Face Dataset Catalog (6 Domains, Redundant Fallbacks)
# ============================================================================

@dataclass(frozen=True)
class HFSourceSpec:
    dataset: str
    config: Optional[str]
    split: str
    formatter: str
    note: str = ""


DOMAIN_SOURCES: Dict[int, List[HFSourceSpec]] = {
    # 0: assistant_prose (25%) — prose, web, wiki, general assistant
    0: [
        HFSourceSpec("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text_field", "FineWeb-Edu 10BT sample"),
        HFSourceSpec("wikimedia/wikipedia", "20231101.en", "train", "wiki_field", "English Wikipedia"),
        HFSourceSpec("HuggingFaceH4/ultrachat_200k", "default", "train_sft", "messages_field", "UltraChat 200k"),
        HFSourceSpec("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text_field", "WikiText-103"),
    ],
    # 1: math_reasoning (25%) — math, CoT, step-by-step reasoning
    1: [
        HFSourceSpec("AI-MO/NuminaMath-CoT", "default", "train", "problem_solution", "NuminaMath CoT"),
        HFSourceSpec("meta-math/MetaMathQA", "default", "train", "query_response", "MetaMathQA"),
        HFSourceSpec("open-r1/OpenR1-Math-220k", "default", "train", "openr1_math", "OpenR1 Math 220k"),
        HFSourceSpec("openai/gsm8k", "main", "train", "gsm8k_field", "GSM8K"),
    ],
    # 2: source_code (15%) — multi-language source code
    2: [
        HFSourceSpec("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", "problem_solution", "Magicoder OSS 75K"),
        HFSourceSpec("nickrosh/Evol-Instruct-Code-80k-v1", "default", "train", "inst_output", "Evol-Instruct-Code 80k"),
        HFSourceSpec("bigcode/the-stack-smol", "default", "train", "code_content", "The Stack Smol"),
        HFSourceSpec("iamtarun/python_code_instructions_18k_alpaca", "default", "train", "inst_output", "Python Code Alpaca"),
    ],
    # 3: file_edits_patches (15%) — commits, unified diffs, file edits
    3: [
        HFSourceSpec("bigcode/commitpackft", "python", "train", "commitpack_diff", "CommitPackFT Python"),
        HFSourceSpec("bigcode/commitpackft", "javascript", "train", "commitpack_diff", "CommitPackFT JavaScript"),
        HFSourceSpec("bigcode/commitpackft", "cpp", "train", "commitpack_diff", "CommitPackFT C++"),
        HFSourceSpec("bigcode/commitpackft", "rust", "train", "commitpack_diff", "CommitPackFT Rust"),
        HFSourceSpec("bigcode/commitpackft", "go", "train", "commitpack_diff", "CommitPackFT Go"),
        HFSourceSpec("princeton-nlp/SWE-bench_Lite", "default", "test", "swebench_patch", "SWE-bench Lite patches"),
        HFSourceSpec("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", "code_to_diff_fallback", "Unified-diff transform fallback"),
    ],
    # 4: dsml_parallel_tools (15%) — JSON tool calls + DeepSeek DSML format
    4: [
        HFSourceSpec("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", "hermes_tools_dsml", "Hermes Function Calling"),
        HFSourceSpec("glaiveai/glaive-function-calling-v2", "default", "train", "glaive_tools_dsml", "Glaive Function Calling v2"),
        HFSourceSpec("interstellarninja/hermes_reasoning_tool_use", "default", "train", "hermes_tools_dsml", "Hermes Reasoning Tool Use"),
        HFSourceSpec("NousResearch/hermes-function-calling-v1", "glaive_func_calling_v2", "train", "hermes_tools_dsml", "Hermes Glaive v2"),
        HFSourceSpec("BitAgent/tool_calling", "default", "train", "generic_json_dsml", "BitAgent Tool Calling"),
    ],
    # 5: multilingual_rare (5%) — Polish + major European/CJK languages
    5: [
        HFSourceSpec("wikimedia/wikipedia", "20231101.pl", "train", "wiki_field", "Polish Wikipedia"),
        HFSourceSpec("wikimedia/wikipedia", "20231101.de", "train", "wiki_field", "German Wikipedia"),
        HFSourceSpec("wikimedia/wikipedia", "20231101.fr", "train", "wiki_field", "French Wikipedia"),
        HFSourceSpec("wikimedia/wikipedia", "20231101.es", "train", "wiki_field", "Spanish Wikipedia"),
        HFSourceSpec("wikimedia/wikipedia", "20231101.zh", "train", "wiki_field", "Chinese Wikipedia"),
        HFSourceSpec("OpenAssistant/oasst1", "default", "train", "oasst_multilingual", "OASST1 Multilingual"),
    ],
}


# ============================================================================
# Document Formatters (Clean Text, Unified Diffs, JSON & 1214 DSML Tool Calls)
# ============================================================================

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FUNCTIONCALL_RE = re.compile(r"<functioncall>\s*(\{.*?\})\s*(?:<\|endoftext\|>)?", re.DOTALL)


def _format_as_dsml_invoke(call_obj: Dict[str, Any]) -> str:
    name = str(call_obj.get("name", "call_tool"))
    args = call_obj.get("arguments", call_obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"input": args}
    if not isinstance(args, dict):
        args = {"value": args}
    lines = [f'<｜DSML｜invoke name="{name}">']
    for k, v in args.items():
        if isinstance(v, str):
            lines.append(f'<｜DSML｜parameter name="{k}" string="true">{v}</｜DSML｜parameter>')
        else:
            val_json = json.dumps(v, ensure_ascii=False)
            lines.append(f'<｜DSML｜parameter name="{k}" string="false">{val_json}</｜DSML｜parameter>')
    lines.append("</｜DSML｜invoke>")
    return "\n".join(lines)


def _convert_tool_text_to_dsml_or_json(text: str, doc_counter: int) -> str:
    """Convert tool-call markup to DeepSeek-V4.1 DSML on 50% of docs, keep clean JSON on 50%."""
    if doc_counter % 2 == 0:
        return text

    def _repl(m: re.Match) -> str:
        raw = m.group(1)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                return "<｜DSML｜function_calls>\n" + _format_as_dsml_invoke(obj) + "\n</｜DSML｜function_calls>"
        except Exception:
            pass
        return m.group(0)

    out = _TOOL_CALL_RE.sub(_repl, text)
    out = _FUNCTIONCALL_RE.sub(_repl, out)
    return out


def _make_unified_diff(old_code: str, new_code: str, filename: str = "file.py", subject: str = "") -> str:
    old_lines = old_code.splitlines(keepends=True)
    new_lines = new_code.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=3,
        )
    )
    if not diff_lines:
        return ""
    header = f"Commit: {subject.strip()}\n" if subject.strip() else ""
    return header + "".join(diff_lines)


def _synthesize_diff_from_code(code_text: str, idx: int) -> str:
    """Fallback diff formatter if commit datasets are unreachable: creates a clean refactor diff."""
    lines = code_text.splitlines()
    if len(lines) < 8:
        return ""
    new_lines = list(lines)
    # Apply deterministic small structural edits (rename variable/guard/comment) to form a valid patch
    edited = False
    for i, ln in enumerate(new_lines):
        if ln.strip().startswith("def ") and ":" in ln and not edited:
            indent = ln[: len(ln) - len(ln.lstrip())]
            new_lines.insert(i + 1, f"{indent}    # Refactored guard check (rev {idx % 97})")
            edited = True
            break
    if not edited:
        mid = len(new_lines) // 2
        new_lines.insert(mid, f"// Patch hunk {idx % 97}: preserve invariant")
    return _make_unified_diff("\n".join(lines) + "\n", "\n".join(new_lines) + "\n", filename="src/module.py", subject="Apply code edit")


def format_row(row: Dict[str, Any], fmt: str, doc_counter: int) -> str:
    if not isinstance(row, dict):
        return ""
    if fmt == "text_field":
        return str(row.get("text") or "")
    if fmt == "wiki_field":
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        return f"# {title}\n\n{text}" if title and text else text
    if fmt == "messages_field":
        msgs = row.get("messages") or row.get("conversations") or []
        parts = []
        for m in msgs:
            if isinstance(m, dict):
                role = m.get("role") or m.get("from") or "user"
                content = m.get("content") or m.get("value") or ""
                if content:
                    parts.append(f"### {role}\n{content}")
        return "\n\n".join(parts)
    if fmt == "problem_solution":
        prob = str(row.get("problem") or row.get("prompt") or "").strip()
        sol = str(row.get("solution") or row.get("completion") or "").strip()
        return f"Problem:\n{prob}\n\nSolution:\n{sol}" if prob and sol else (prob or sol)
    if fmt == "openr1_math":
        prob = str(row.get("problem") or "").strip()
        gens = row.get("generations")
        if isinstance(gens, list) and gens:
            sol = str(gens[0]).strip()
        else:
            sol = str(row.get("solution") or "").strip()
        return f"Problem:\n{prob}\n\nReasoning:\n{sol}" if prob and sol else ""
    if fmt == "query_response":
        q = str(row.get("query") or "").strip()
        r = str(row.get("response") or "").strip()
        return f"Question:\n{q}\n\nStep-by-step Solution:\n{r}" if q and r else ""
    if fmt == "gsm8k_field":
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        return f"Question:\n{q}\n\nAnswer:\n{a}" if q and a else ""
    if fmt == "inst_output":
        inst = str(row.get("instruction") or row.get("prompt") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or row.get("response") or "").strip()
        if inp:
            return f"Instruction:\n{inst}\n\nInput:\n{inp}\n\nOutput:\n{out}"
        return f"Instruction:\n{inst}\n\nOutput:\n{out}" if inst and out else ""
    if fmt == "code_content":
        lang = str(row.get("lang") or row.get("language") or "").strip()
        path = str(row.get("path") or "").strip()
        content = str(row.get("content") or row.get("code") or "").strip()
        if not content:
            return ""
        hdr = f"// File: {path} ({lang})\n" if path else ""
        return hdr + content
    if fmt == "commitpack_diff":
        old_c = str(row.get("old_contents") or "")
        new_c = str(row.get("new_contents") or "")
        fname = str(row.get("new_file") or row.get("old_file") or "source.txt")
        subj = str(row.get("subject") or row.get("message") or "")
        if not old_c or not new_c:
            return ""
        return _make_unified_diff(old_c, new_c, filename=fname, subject=subj)
    if fmt == "swebench_patch":
        prob = str(row.get("problem_statement") or "").strip()
        patch = str(row.get("patch") or "").strip()
        repo = str(row.get("repo") or "").strip()
        if not patch:
            return ""
        return f"Repository: {repo}\nIssue:\n{prob[:2000]}\n\nPatch:\n```diff\n{patch}\n```"
    if fmt == "code_to_diff_fallback":
        sol = str(row.get("solution") or row.get("output") or "")
        return _synthesize_diff_from_code(sol, doc_counter)
    if fmt == "hermes_tools_dsml":
        convs = row.get("conversations") or row.get("messages") or []
        parts = []
        for m in convs:
            if isinstance(m, dict):
                role = m.get("from") or m.get("role") or "user"
                val = str(m.get("value") or m.get("content") or "")
                if val:
                    parts.append(f"<{role}>\n{val}")
        joined = "\n\n".join(parts)
        return _convert_tool_text_to_dsml_or_json(joined, doc_counter)
    if fmt == "glaive_tools_dsml":
        sys_txt = str(row.get("system") or "").strip()
        chat = str(row.get("chat") or "").strip()
        joined = f"{sys_txt}\n\n{chat}" if sys_txt else chat
        return _convert_tool_text_to_dsml_or_json(joined, doc_counter)
    if fmt == "generic_json_dsml":
        # Generic fallback: serialize structured record as JSON or DSML invocation
        if "conversations" in row or "messages" in row:
            return format_row(row, "hermes_tools_dsml", doc_counter)
        try:
            s = json.dumps(row, ensure_ascii=False)
            if doc_counter % 2 == 1 and "name" in row:
                return "<｜DSML｜function_calls>\n" + _format_as_dsml_invoke(row) + "\n</｜DSML｜function_calls>\n" + s
            return s
        except Exception:
            return ""
    if fmt == "oasst_multilingual":
        lang = str(row.get("lang") or "en")
        if lang == "en":
            return ""
        txt = str(row.get("text") or "").strip()
        return f"[{lang}] {txt}" if txt else ""
    return str(row.get("text") or "")


# ============================================================================
# Resilient Public HF Streaming Fetcher (datasets + HF Datasets Server REST)
# ============================================================================

def _try_import_datasets():
    try:
        import datasets  # type: ignore
        return datasets
    except Exception:
        return None


def _iter_hf_datasets_lib(spec: HFSourceSpec, max_rows: int) -> Iterator[Dict[str, Any]]:
    ds_mod = _try_import_datasets()
    if ds_mod is None:
        return
    kwargs: Dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.config and spec.config != "default":
        ds = ds_mod.load_dataset(spec.dataset, spec.config, **kwargs)
    else:
        ds = ds_mod.load_dataset(spec.dataset, **kwargs)
    count = 0
    for row in ds:
        yield row
        count += 1
        if count >= max_rows:
            break


def _iter_hf_rest_api(spec: HFSourceSpec, max_rows: int, timeout_s: float = 20.0) -> Iterator[Dict[str, Any]]:
    """Zero-dependency fallback via public Hugging Face Datasets Server REST API."""
    cfg = spec.config or "default"
    offset = 0
    page_size = 100
    yielded = 0
    while yielded < max_rows:
        length = min(page_size, max_rows - yielded)
        params = urllib.parse.urlencode(
            {
                "dataset": spec.dataset,
                "config": cfg,
                "split": spec.split,
                "offset": offset,
                "length": length,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "ds41-fast-corpus-builder/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows") or []
        if not rows:
            break
        for item in rows:
            r = item.get("row")
            if isinstance(r, dict):
                yield r
                yielded += 1
        offset += len(rows)
        if len(rows) < length:
            break


def iter_hf_source(spec: HFSourceSpec, max_rows: int, prefer_rest: bool = False) -> Iterator[Dict[str, Any]]:
    """Stream rows from a public HF dataset; gracefully falls back between `datasets` and REST API."""
    backends: List[Tuple[str, Callable[[], Iterator[Dict[str, Any]]]]] = []
    if prefer_rest:
        backends.append(("rest", lambda: _iter_hf_rest_api(spec, max_rows)))
        if _try_import_datasets() is not None:
            backends.append(("datasets", lambda: _iter_hf_datasets_lib(spec, max_rows)))
    else:
        if _try_import_datasets() is not None:
            backends.append(("datasets", lambda: _iter_hf_datasets_lib(spec, max_rows)))
        backends.append(("rest", lambda: _iter_hf_rest_api(spec, max_rows)))

    last_err: Optional[Exception] = None
    for bname, fn in backends:
        got_any = False
        try:
            for row in fn():
                got_any = True
                yield row
            if got_any:
                return
        except Exception as e:
            last_err = e
            print(f"  [warn] {spec.dataset} ({spec.config}/{spec.split}) via {bname} failed: {type(e).__name__}: {e}", flush=True)
            if got_any:
                return
    if last_err is not None:
        print(f"  [skip] Exhausted backends for {spec.dataset} ({spec.config}/{spec.split})", flush=True)


# ============================================================================
# Offline Smoke / Emergency Procedural Fallback Generator (6 Domains)
# ============================================================================

def _iter_offline_domain_docs(domain_id: int, count: int = 2000) -> Iterator[str]:
    """Deterministic diverse 6-domain generator for `--offline-smoke` and zero-block unit tests."""
    topics = [
        "distributed memory bandwidth", "celestial navigation", "compiler register allocation",
        "numerical linear algebra", "hydrodynamics", "cryptographic hash functions",
        "botanical taxonomy", "orbital mechanics", "operating system schedulers", "acoustics",
    ]
    langs = ["python", "cpp", "rust", "typescript", "go"]
    polish_topics = [
        "algorytmy numeryczne", "architektura komputerów", "historia nawigacji morskiej",
        "kryptografia asymetryczna", "mechanika kwantowa", "teoria grafów",
    ]
    for i in range(count):
        t = topics[i % len(topics)]
        k = (i * 37 + 13) % 997
        if domain_id == 0:
            yield (
                f"# Article {i}: Advances in {t}\n\n"
                f"In modern studies of {t}, researchers examine scaling laws across {k + 12} independent "
                f"experimental configurations. Empirical observations demonstrate that locality, bandwidth "
                f"utilization, and structured decomposition govern sustained throughput more strongly than "
                f"peak theoretical capacity. Consider scenario #{i}: when workload parameter alpha equals "
                f"{(k % 89) / 10.0:.1f}, the equilibrium shifts smoothly toward balanced latency and stability. "
                f"Historical benchmarks from 199{i % 10} through 202{i % 7} confirm that systematic profiling "
                f"identifies dominant bottlenecks before architectural modifications are introduced.\n"
            )
        elif domain_id == 1:
            a = 3 + (i % 41)
            b = 5 + ((i * 7) % 53)
            c = a * b + (i % 19)
            yield (
                f"Problem #{i}: Solve for integer x satisfying {a} * x + {b} = {a * (k % 29) + b}, "
                f"and verify the modular remainder of {c} modulo {a}.\n\n"
                f"Step-by-step Solution:\n"
                f"1. Subtract {b} from both sides: {a} * x = {a * (k % 29)}.\n"
                f"2. Divide both sides by {a} > 0: x = {k % 29}.\n"
                f"3. Check substitution: {a} * {k % 29} + {b} = {a * (k % 29) + b}, exact match.\n"
                f"4. For the remainder, {c} = {a} * {b} + {i % 19}, so {c} mod {a} = {(i % 19) % a}.\n"
                f"Final Answer: x = {k % 29}, remainder = {(i % 19) % a}.\n"
            )
        elif domain_id == 2:
            lang = langs[i % len(langs)]
            yield (
                f"// File: src/mod_{i % 64}.{lang}\n"
                f"def compute_metric_{i}(values: list[float], scale: float = {(k % 17) + 1}.0) -> float:\n"
                f"    \"\"\"Compute clipped weighted RMS over input window #{i}.\"\"\"\n"
                f"    if not values:\n"
                f"        return 0.0\n"
                f"    total = 0.0\n"
                f"    for idx, v in enumerate(values):\n"
                f"        w = 1.0 / (1.0 + 0.05 * ((idx + {i % 7}) % 11))\n"
                f"        total += w * (v * scale) ** 2\n"
                f"    return (total / len(values)) ** 0.5\n"
            )
        elif domain_id == 3:
            old_src = (
                f"def process_batch_{i}(items, limit={(k % 32) + 8}):\n"
                f"    out = []\n"
                f"    for x in items:\n"
                f"        if x > 0:\n"
                f"            out.append(x * 2)\n"
                f"    return out[:limit]\n"
            )
            new_src = (
                f"def process_batch_{i}(items, limit={(k % 32) + 8}, offset={i % 5}):\n"
                f"    if limit <= 0:\n"
                f"        return []\n"
                f"    out = [x * 2 + offset for x in items if x > 0]\n"
                f"    return out[:limit]\n"
            )
            yield _make_unified_diff(
                old_src,
                new_src,
                filename=f"pkg/batch_{i % 32}.py",
                subject=f"Add zero-limit guard and offset parameter in process_batch_{i}",
            )
        elif domain_id == 4:
            call1 = {
                "name": "query_telemetry",
                "arguments": {"node": f"node_{i % 8}", "window_s": 60 + (i % 120), "metrics": ["bw", "lat", "rss"]},
            }
            call2 = {
                "name": "schedule_job",
                "arguments": {"job_id": f"job_{i:05d}", "priority": (i % 5) + 1, "dry_run": (i % 2 == 0)},
            }
            if i % 2 == 0:
                yield (
                    f"User: Collect telemetry on node_{i % 8} and schedule job_{i:05d}.\n"
                    f"Assistant:\n<｜DSML｜function_calls>\n"
                    f"{_format_as_dsml_invoke(call1)}\n"
                    f"{_format_as_dsml_invoke(call2)}\n"
                    f"</｜DSML｜function_calls>\n"
                    f"ToolResult: {json.dumps({'status': 'ok', 'job_id': f'job_{i:05d}', 'bw_gb_s': 210.5 + (i % 25)})}\n"
                )
            else:
                yield (
                    f"User: Return structured JSON tool calls for job_{i:05d}.\n"
                    f"Assistant:\n{json.dumps({'tool_calls': [call1, call2], 'trace_id': i}, ensure_ascii=False)}\n"
                )
        else:
            pt = polish_topics[i % len(polish_topics)]
            yield (
                f"# [pl] {pt.capitalize()} — notatka #{i}\n\n"
                f"Współczesne badania nad zagadnieniem takim jak {pt} pokazują, że równoległe "
                f"przetwarzanie danych oraz precyzyjne zarządzanie pamięcią podręczną znacząco "
                f"przyspieszają obliczenia dla próbki nr {k}. W języku niemieckim (Zusammenfassung): "
                f"Effiziente Speicherverwaltung reduziert Latenzen um {(i % 35) + 10} Prozent. "
                f"En français: la stabilité numérique reste essentielle pour les calculs à grande échelle. "
                f"日本語メモ: 並列処理の最適化によりスループットが向上します（ケース {i}）。\n"
            )


# ============================================================================
# Document Splitting, Tokenization & Exact Balanced Interleaving Packer
# ============================================================================

def _normalize_for_hash(text: str) -> bytes:
    collapsed = " ".join(text.strip().lower().split())
    return collapsed.encode("utf-8", errors="ignore")


def _doc_hash_u64(text: str) -> Tuple[bytes, int]:
    digest = hashlib.sha256(_normalize_for_hash(text)).digest()
    bucket = int.from_bytes(digest[:8], "little") % 10000
    return digest[:16], bucket


class SimpleByteFallbackTokenizer:
    """Fallback tokenizer ONLY for local `--offline-smoke` tests when `tokenizer.json` is absent."""

    def __init__(self, vocab_size: int = 129280, bos_token_id: int = 0, eos_token_id: int = 1):
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        out: List[List[int]] = []
        for t in texts:
            # Deterministic UTF-8 byte + bigram hash into [3 .. vocab_size-1]
            b = t.encode("utf-8", errors="ignore")
            ids = [3 + (int(x) % max(1, self.vocab_size - 4)) for x in b]
            out.append(ids)
        return out


class RealTokenizerWrapper:
    """Fast Rust `tokenizers.Tokenizer` wrapper for real DeepSeek-V4.1-Flash-1214 `tokenizer.json`."""

    def __init__(self, tokenizer_path: str):
        from tokenizers import Tokenizer

        self.tokenizer_path = tokenizer_path
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.vocab_size = int(self.tok.get_vocab_size())
        # Detect BOS/EOS from tokenizer or default 1214 values (0 / 1)
        bos = self.tok.token_to_id("<｜begin▁of▁sentence｜>")
        eos = self.tok.token_to_id("<｜end▁of▁sentence｜>")
        self.bos_token_id = int(bos) if bos is not None else 0
        self.eos_token_id = int(eos) if eos is not None else 1

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        encs = self.tok.encode_batch(list(texts), add_special_tokens=False)
        return [e.ids for e in encs]


def _pack_token_buffer_to_seqs(
    buf: List[int],
    seq_len: int,
    bos_id: int,
) -> List[np.ndarray]:
    """Pack token stream into fixed-length `int32` sequences starting with `bos_id`."""
    payload_len = seq_len - 1
    seqs: List[np.ndarray] = []
    pos = 0
    n = len(buf)
    while pos + payload_len <= n:
        arr = np.empty(seq_len, dtype=np.int32)
        arr[0] = bos_id
        arr[1:] = buf[pos : pos + payload_len]
        seqs.append(arr)
        pos += payload_len
    del buf[:pos]
    return seqs


def _interleave_domain_sequences(
    per_domain_seqs: Dict[int, List[np.ndarray]],
    shares: Sequence[float],
    seed: int = 1214,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interleave sequences across all 6 domains in exact target share proportions.

    Using deterministic Bresenham / deficit-proportional scheduling inside shuffled
    per-domain pools ensures EVERY prefix slice (e.g., 5M kill-gate or 20M full run)
    has the exact 25/25/15/15/15/5 domain ratio!
    """
    rng = np.random.default_rng(seed)
    shuffled: Dict[int, List[np.ndarray]] = {}
    cursors: Dict[int, int] = {}
    for d in range(len(shares)):
        lst = list(per_domain_seqs.get(d, []))
        if lst:
            perm = rng.permutation(len(lst))
            lst = [lst[int(idx)] for idx in perm]
        shuffled[d] = lst
        cursors[d] = 0

    total = sum(len(v) for v in shuffled.values())
    if total == 0:
        return np.zeros((0, 0), dtype=np.int32), np.zeros((0,), dtype=np.uint8)

    seq_len = int(next(v[0].shape[0] for v in shuffled.values() if v))
    out_seqs = np.empty((total, seq_len), dtype=np.int32)
    out_doms = np.empty((total,), dtype=np.uint8)

    counts = np.zeros(len(shares), dtype=np.float64)
    shares_arr = np.asarray(shares, dtype=np.float64)
    shares_arr = shares_arr / shares_arr.sum()

    for out_i in range(total):
        # Pick domain with largest positive deficit (target_count - actual_count) among non-empty domains
        best_d = -1
        best_def = -1e18
        for d in range(len(shares)):
            if cursors[d] >= len(shuffled[d]):
                continue
            deficit = shares_arr[d] * (out_i + 1) - counts[d]
            if deficit > best_def:
                best_def = deficit
                best_d = d
        out_seqs[out_i] = shuffled[best_d][cursors[best_d]]
        out_doms[out_i] = np.uint8(best_d)
        cursors[best_d] += 1
        counts[best_d] += 1.0

    return out_seqs, out_doms


def _save_split(
    out_dir: str,
    prefix: str,
    seqs: np.ndarray,
    doms: np.ndarray,
    meta: Dict[str, Any],
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, f"{prefix}.bin")
    dom_path = os.path.join(out_dir, f"{prefix}.domains.u8")
    meta_path = os.path.join(out_dir, f"{prefix}.meta.json")

    np.ascontiguousarray(seqs, dtype=np.int32).tofile(bin_path)
    np.ascontiguousarray(doms, dtype=np.uint8).tofile(dom_path)

    seq_len = int(seqs.shape[1]) if seqs.ndim == 2 and seqs.shape[0] > 0 else int(meta["seq_len"])
    dom_seq_counts = [int(np.sum(doms == d)) for d in range(len(DOMAIN_NAMES))]
    dom_tok_counts = [c * seq_len for c in dom_seq_counts]

    full_meta = dict(meta)
    full_meta.update(
        {
            "bin_file": os.path.basename(bin_path),
            "domains_file": os.path.basename(dom_path),
            "num_seqs": int(seqs.shape[0]),
            "seq_len": seq_len,
            "total_tokens": int(seqs.shape[0]) * seq_len,
            "domain_names": list(DOMAIN_NAMES),
            "domain_target_shares": list(DOMAIN_TARGET_SHARES),
            "domain_seq_counts": dom_seq_counts,
            "domain_token_counts": dom_tok_counts,
        }
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(full_meta, f, indent=2)
    return {"bin": bin_path, "domains": dom_path, "meta": meta_path}


def build_generic_corpus(
    out_dir: str,
    tokenizer_path: Optional[str],
    target_train_tokens: int = 22_000_000,
    target_val_tokens: int = 512_000,
    seq_len: int = 512,
    val_fraction: float = 0.03,
    min_doc_chars: int = 128,
    max_doc_chars: int = 32768,
    encode_batch_size: int = 256,
    offline_smoke: bool = False,
    prefer_rest: bool = False,
    seed: int = 1214,
) -> Dict[str, Any]:
    """Fetch, deduplicate, hash-split, tokenize, and pack the 6-domain corpus."""
    t0 = time.perf_counter()
    if seq_len < 32:
        raise ValueError(f"seq_len must be >= 32, got {seq_len}")

    tok_sha256 = "offline_byte_fallback"
    if tokenizer_path and os.path.exists(tokenizer_path):
        tok = RealTokenizerWrapper(tokenizer_path)
        with open(tokenizer_path, "rb") as f:
            tok_sha256 = hashlib.sha256(f.read()).hexdigest()
        print(
            f"[corpus] Loaded real tokenizer {tokenizer_path} "
            f"(vocab={tok.vocab_size}, bos={tok.bos_token_id}, eos={tok.eos_token_id})",
            flush=True,
        )
    elif offline_smoke:
        tok = SimpleByteFallbackTokenizer()
        print("[corpus] Using SimpleByteFallbackTokenizer (--offline-smoke, no tokenizer.json)", flush=True)
    else:
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Pass --tokenizer /path/to/tokenizer.json (or --offline-smoke)."
        )

    val_threshold = max(1, min(5000, int(round(val_fraction * 10000))))
    train_seqs_by_dom: Dict[int, List[np.ndarray]] = {d: [] for d in range(len(DOMAIN_NAMES))}
    val_seqs_by_dom: Dict[int, List[np.ndarray]] = {d: [] for d in range(len(DOMAIN_NAMES))}
    sources_report: Dict[str, List[Dict[str, Any]]] = {}

    seen_hashes: set[bytes] = set()
    dup_skipped = 0

    for dom_id, dom_name in enumerate(DOMAIN_NAMES):
        share = DOMAIN_TARGET_SHARES[dom_id]
        need_train_seqs = max(1, int(math.ceil((target_train_tokens * share) / seq_len)))
        need_val_seqs = max(1, int(math.ceil((target_val_tokens * share) / seq_len)))

        print(
            f"\n[corpus] Domain {dom_id} ({dom_name}, {share*100:.0f}%): "
            f"target train={need_train_seqs:,} seqs ({need_train_seqs * seq_len:,} tok), "
            f"val={need_val_seqs:,} seqs ({need_val_seqs * seq_len:,} tok)",
            flush=True,
        )

        train_buf: List[int] = []
        val_buf: List[int] = []
        train_pending_docs: List[str] = []
        val_pending_docs: List[str] = []
        dom_source_logs: List[Dict[str, Any]] = []
        doc_counter = 0

        def _flush_pending() -> None:
            if train_pending_docs:
                encoded = tok.encode_batch(train_pending_docs)
                train_pending_docs.clear()
                for ids in encoded:
                    if ids:
                        train_buf.extend(ids)
                        train_buf.append(tok.eos_token_id)
                new_s = _pack_token_buffer_to_seqs(train_buf, seq_len, tok.bos_token_id)
                if new_s:
                    rem = need_train_seqs - len(train_seqs_by_dom[dom_id])
                    if rem > 0:
                        train_seqs_by_dom[dom_id].extend(new_s[:rem])
            if val_pending_docs:
                encoded = tok.encode_batch(val_pending_docs)
                val_pending_docs.clear()
                for ids in encoded:
                    if ids:
                        val_buf.extend(ids)
                        val_buf.append(tok.eos_token_id)
                new_v = _pack_token_buffer_to_seqs(val_buf, seq_len, tok.bos_token_id)
                if new_v:
                    rem = need_val_seqs - len(val_seqs_by_dom[dom_id])
                    if rem > 0:
                        val_seqs_by_dom[dom_id].extend(new_v[:rem])

        def _ingest_text(text: str) -> bool:
            nonlocal dup_skipped, doc_counter
            if not text:
                return False
            t = text.strip()
            if len(t) < min_doc_chars:
                return False
            if len(t) > max_doc_chars:
                t = t[:max_doc_chars]
            h, bucket = _doc_hash_u64(t)
            if h in seen_hashes:
                dup_skipped += 1
                return False
            seen_hashes.add(h)
            doc_counter += 1

            is_val = bucket < val_threshold
            if is_val:
                if len(val_seqs_by_dom[dom_id]) < need_val_seqs:
                    val_pending_docs.append(t)
            else:
                if len(train_seqs_by_dom[dom_id]) < need_train_seqs:
                    train_pending_docs.append(t)

            if len(train_pending_docs) >= encode_batch_size or len(val_pending_docs) >= encode_batch_size:
                _flush_pending()
            return (
                len(train_seqs_by_dom[dom_id]) >= need_train_seqs
                and len(val_seqs_by_dom[dom_id]) >= need_val_seqs
            )

        if offline_smoke:
            est_docs = max(400, (need_train_seqs + need_val_seqs) * 20)
            used = 0
            for text in _iter_offline_domain_docs(dom_id, count=est_docs):
                used += 1
                if _ingest_text(text):
                    break
            _flush_pending()
            dom_source_logs.append({"source": "offline_smoke_generator", "docs_read": used})
        else:
            max_rows_per_source = max(25_000, (need_train_seqs + need_val_seqs) * 16)
            for spec in DOMAIN_SOURCES[dom_id]:
                if (
                    len(train_seqs_by_dom[dom_id]) >= need_train_seqs
                    and len(val_seqs_by_dom[dom_id]) >= need_val_seqs
                ):
                    break
                print(
                    f"  [fetch] {spec.dataset} (config={spec.config}, split={spec.split}) ...",
                    flush=True,
                )
                src_rows = 0
                src_kept = 0
                t_src = time.perf_counter()
                for row in iter_hf_source(spec, max_rows=max_rows_per_source, prefer_rest=prefer_rest):
                    src_rows += 1
                    txt = format_row(row, spec.formatter, doc_counter)
                    if not txt:
                        continue
                    src_kept += 1
                    done = _ingest_text(txt)
                    if src_rows % 5000 == 0:
                        _flush_pending()
                        print(
                            f"    progress: rows={src_rows:,} train={len(train_seqs_by_dom[dom_id]):,}/{need_train_seqs:,} "
                            f"val={len(val_seqs_by_dom[dom_id]):,}/{need_val_seqs:,}",
                            flush=True,
                        )
                    if done:
                        break
                _flush_pending()
                dom_source_logs.append(
                    {
                        "dataset": spec.dataset,
                        "config": spec.config,
                        "split": spec.split,
                        "rows_read": src_rows,
                        "docs_formatted": src_kept,
                        "elapsed_s": round(time.perf_counter() - t_src, 2),
                    }
                )

            # Last-resort graceful fallback if ALL network sources failed for a domain:
            # never crash the entire run — log a loud warning and top up deterministically.
            if len(train_seqs_by_dom[dom_id]) < need_train_seqs or len(val_seqs_by_dom[dom_id]) < need_val_seqs:
                print(
                    f"  [WARN] Domain {dom_id} ({dom_name}) short after public HF cascade "
                    f"(train={len(train_seqs_by_dom[dom_id])}/{need_train_seqs}, "
                    f"val={len(val_seqs_by_dom[dom_id])}/{need_val_seqs}); topping up with procedural fallback.",
                    flush=True,
                )
                need_extra = (need_train_seqs - len(train_seqs_by_dom[dom_id])) + (
                    need_val_seqs - len(val_seqs_by_dom[dom_id])
                )
                for text in _iter_offline_domain_docs(dom_id, count=max(500, need_extra * 25)):
                    if _ingest_text(text):
                        break
                _flush_pending()
                dom_source_logs.append({"source": "procedural_emergency_fallback", "reason": "hf_sources_short"})

        sources_report[dom_name] = dom_source_logs
        print(
            f"  [done] {dom_name}: train={len(train_seqs_by_dom[dom_id]):,} seqs "
            f"({len(train_seqs_by_dom[dom_id]) * seq_len:,} tok), "
            f"val={len(val_seqs_by_dom[dom_id]):,} seqs ({len(val_seqs_by_dom[dom_id]) * seq_len:,} tok)",
            flush=True,
        )

    train_seqs, train_doms = _interleave_domain_sequences(train_seqs_by_dom, DOMAIN_TARGET_SHARES, seed=seed)
    val_seqs, val_doms = _interleave_domain_sequences(val_seqs_by_dom, DOMAIN_TARGET_SHARES, seed=seed + 1)

    common_meta = {
        "seq_len": seq_len,
        "vocab_size": tok.vocab_size,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "val_fraction": val_fraction,
        "dedup_skipped_docs": dup_skipped,
        "unique_docs_hashed": len(seen_hashes),
        "tokenizer_sha256": tok_sha256,
        "offline_smoke": offline_smoke,
        "sources": sources_report,
        "created_unix": int(time.time()),
    }

    train_files = _save_split(out_dir, "train_6domain", train_seqs, train_doms, common_meta)
    val_files = _save_split(out_dir, "val_6domain", val_seqs, val_doms, common_meta)

    elapsed = time.perf_counter() - t0
    summary = {
        "out_dir": out_dir,
        "train_files": train_files,
        "val_files": val_files,
        "train_seqs": int(train_seqs.shape[0]),
        "train_tokens": int(train_seqs.shape[0]) * seq_len,
        "val_seqs": int(val_seqs.shape[0]),
        "val_tokens": int(val_seqs.shape[0]) * seq_len,
        "seq_len": seq_len,
        "dedup_skipped_docs": dup_skipped,
        "elapsed_s": round(elapsed, 2),
    }
    print(
        f"\n[corpus] COMPLETE in {elapsed:.1f}s | "
        f"train={summary['train_tokens']:,} tok ({summary['train_seqs']:,} seqs) | "
        f"val={summary['val_tokens']:,} tok ({summary['val_seqs']:,} seqs) | "
        f"out_dir={out_dir}",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build 6-Domain Generic Tokenized Corpus for DeepSeek-V4.1-Flash-1214 Trace Extraction"
    )
    ap.add_argument(
        "--tokenizer",
        default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214/tokenizer.json"),
        help="Path to DeepSeek-V4.1-Flash-1214 tokenizer.json",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/ds41_corpus_6domain"),
        help="Output directory for train_6domain.bin & val_6domain.bin",
    )
    ap.add_argument(
        "--target-tokens",
        type=int,
        default=22_000_000,
        help="Target training tokens to pack (22M gives comfortable margin for 20M supervised positions)",
    )
    ap.add_argument(
        "--val-tokens",
        type=int,
        default=512_000,
        help="Target held-out validation tokens (strictly separated by document content hash)",
    )
    ap.add_argument("--seq-len", type=int, default=512, help="Packed sequence length (512 or 1024)")
    ap.add_argument("--val-fraction", type=float, default=0.03, help="Hash-split fraction routed to validation")
    ap.add_argument("--min-doc-chars", type=int, default=128, help="Minimum document character length")
    ap.add_argument("--max-doc-chars", type=int, default=32768, help="Maximum characters retained per document")
    ap.add_argument("--encode-batch-size", type=int, default=256, help="Batch size for Rust tokenizer.encode_batch")
    ap.add_argument("--prefer-rest", action="store_true", help="Prefer HF Datasets Server REST API over `datasets` lib")
    ap.add_argument("--offline-smoke", action="store_true", help="Generate deterministic 6-domain local smoke corpus (zero network)")
    ap.add_argument("--seed", type=int, default=1214, help="Deterministic shuffle seed")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    build_generic_corpus(
        out_dir=args.out_dir,
        tokenizer_path=args.tokenizer,
        target_train_tokens=args.target_tokens,
        target_val_tokens=args.val_tokens,
        seq_len=args.seq_len,
        val_fraction=args.val_fraction,
        min_doc_chars=args.min_doc_chars,
        max_doc_chars=args.max_doc_chars,
        encode_batch_size=args.encode_batch_size,
        offline_smoke=args.offline_smoke,
        prefer_rest=args.prefer_rest,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

# `tools/` — Out-of-Core Single-Spark 1214 Golden Teacher & Real `U(M)` Profiler

**Fable #D Breakthrough #0:** Run exact 40-layer `DeepSeek-V4.1-Flash-1214` routing profiling, full contextualized golden forward passes, and `.ds41trace` v2 teacher trace extraction on a **single DGX Spark (`GB10`, 128 GB unified memory)** against the real `47/48` (or `48/48`) safetensors checkpoint — with **`1.18 GB` peak RSS** in streaming router mode and **`3.79 GB` peak GPU VRAM / `8.44 GB` peak host RSS** in full 40-layer golden-forward mode!

---

## Tool: `tools/golden_teacher_1214.py`

Self-contained pure-PyTorch CUDA/CPU implementation (zero `tilelang` or `transformers` dependency; runs directly inside `nvcr.io/nvidia/pytorch:26.07-py3` with `safetensors` + `tokenizers`).

### Capabilities

1. **`--mode profile-routing` (Fast Streaming Gate/Router Profiler — `< 2 GB` RAM, `~1.6s`)**
   - Tokenizes real multi-domain prompts (`prose`, `reasoning`, `code`, `dsml_tools`) using `tokenizer.json`.
   - Loads `embed.weight`, slices only active token rows, frees the 1.32 GB embedding table immediately, then streams `layers.L.{ffn_norm.weight, ffn.gate.weight, ffn.gate.bias}` across all 40 layers `L = 0..39`.
   - Applies exact 1214 `RMSNorm` (`eps=1e-20`) + `sqrtsoftplus` + `bias` top-6 routing (`route_scale=1.5`).

2. **`--mode golden-forward` (Exact 40-Layer Out-of-Core Forward — `~3.8 GB` VRAM, `~8.4 GB` RSS)**
   - Streams **1 transformer layer at a time** across all 40 layers `L = 0..39` on GB10 GPU:
     - Exact 4-stream mHC (`hc_mixes`, Sinkhorn-20 with `hc_eps=1e-6`, `hc_pre`, `hc_post`).
     - Exact O(1) direct-seek (`os.pread`) **Engram** lookup from the 101.5 GB shard (`model-00047-of-00048.safetensors` for `L1`, and `model-00048` for `L14` when present) using `< 1 MB` of disk I/O instead of loading 101.5 GB into RAM, with exact compressed-vocab `NgramHashEngine1214` (`99,092` compressed vocab).
     - Exact CSA2 Attention (`wq_a/q_norm/wq_b`, YaRN RoPE, FP8 sliding-window KV `W=128`, `Compressor` ratio `2` at `L2/8/14` & ratio `1` at `L20` with FP4-E4M3 KV, `Indexer` FP4-E8M0 with L20 two-level `select_candidate_blocks`, `sparse_attn` with `attn_sink`, grouped `wo_a` einsum, `wo_b`).
     - Exact `Gate` (`sqrtsoftplus + bias`, top-6) + FP8 shared expert + MXFP4 SwiGLU (`swiglu_limit=10.0`) routed experts (`--load-mode selective` loads only active experts; `--load-mode full-layer` preloads all 384 packed experts per layer).
   - Measures **TRUE 40-layer contextualized `U(1), U(6), U(16), U(32), U(64), U(128)`** across mixed distinct requests, single-sequence contiguous windows, per-domain batches, AND **shared-KV sibling-vs-sibling draft trees** (`K=8` candidate continuation tokens attending to the exact same prefix KV cache at the same position!).
   - Verifies 40-layer mathematical fidelity via next-token LM-head top-5 sanity checks.

3. **`--mode capture-traces` (Out-of-Core Single-Spark `.ds41trace` Exporter)**
   - Runs 1 layer at a time on GB10 GPU and writes verified `.ds41trace` v1/v2 records directly via `train/eagle3/extract_teacher_traces.py` (`TraceWriter`, `build_anchor_record_from_teacher`, `Ds41TraceDataset`):
     - Real `L37/L38/L39` 4-stream mHC means (`taps_bf16`, `[3, 5120]`) captured right before layers 37, 38, 39 attention.
     - Real top-64 teacher logits + exact excluded-tail and full `logsumexp`.
     - Real full-vocab `Philox4x32` coupled Gumbel-Max winners (bit-exact with `include/ds41_sampler.hpp`).
     - Real 40-layer `route_overlap`, `incremental_experts`, and 8-group `coarse_router_probs`.
     - Real direct-seek Engram rows (`L14/L15` from `model-00048` when present; auto-fallback to live `L1` Engram rows from `model-00047`).

---

## Live `spark-01` Receipts (Real `DeepSeek-V4.1-Flash-1214`, 47/48 Shards on Disk)

Executed inside `nvcr.io/nvidia/pytorch:26.07-py3` (PyTorch `2.13.0a0`, CUDA `13.3`, NVIDIA GB10) against `$HOME/models/DeepSeek-V4.1-Flash-1214` (read-only mount, `layers.0..39` + `embed` + `norm/head` + `model-00047` L1 Engram active; `model-00048` L14 Engram absent and cleanly skipped).

### 1. 40-Layer Mathematical Fidelity Sanity Check (`--mode golden-forward`)
- `'The capital of France is'` → top-1 **`' Paris'` (`p = 0.7424`)**, `' a'` (`0.0552`), `' one'` (`0.0180`)
- `'def fibonacci(n):\n    if n <= 1:\n        return'` → top-1 **`' n'` (`p = 0.9870`)**, `' '` (`0.0104`), `' ['` (`0.0019`)

### 2. Real 40-Layer Contextualized `U(M)` Union Curve (`E = 384, k = 6`)

| Workload / Slice | `U(1)` | `U(6)` | `U(16)` | `U(32)` | `U(64)` | `U(128)` |
|---|---:|---:|---:|---:|---:|---:|
| **Uniform Baseline** `384·(1-(378/384)^M)` | `6.00` | `34.62` | `85.53` | `152.01` | `243.85` | `332.85` |
| **Streaming Embed-Only (`profile-routing`, Mixed)** | `6.00` | `31.89` | `70.74` | `113.74` | `166.56` | `221.36` |
| **Streaming Embed-Only (`profile-routing`, Contig)** | `6.00` | `30.15` | `61.01` | `93.28` | `127.60` | `169.56` |
| **TRUE 40L Golden Forward — Mixed Distinct (4 domains)** | **`6.00`** | **`29.61`** | **`62.33`** | **`96.92`** | **`139.69`** *(±16.33)* | **`185.24`** *(±21.96)* |
| **TRUE 40L Golden Forward — Contiguous Seq (C1 spec)** | **`6.00`** | **`21.40`** | **`40.51`** | **`61.99`** | **`89.64`** | **`124.13`** |
| ↳ Domain: `prose` (contextualized) | `6.00` | `25.36` | `49.04` | `72.50` | `99.80` | `128.33` |
| ↳ Domain: `reasoning` (contextualized) | `6.00` | `26.42` | `50.55` | `74.95` | `103.78` | `135.04` |
| ↳ Domain: `code` (contextualized) | `6.00` | `24.70` | `47.35` | `69.96` | `96.82` | `125.96` |
| ↳ Domain: `dsml_tools` (contextualized) | `6.00` | `25.27` | `47.43` | `68.49` | `93.44` | `119.75` |

### 3. Shared-KV Sibling-vs-Sibling Draft Overlap (TRUE 40L Golden Forward)

| Pair / Group Type | Mean Shared Experts (of 6) | Mean Jaccard | Union `U(8)` | vs Uniform `U(8) = 45.46` |
|---|---:|---:|---:|---:|
| **Shared-KV Sibling Drafts (`K=8` at same pos)** | **`3.526 / 6` (58.8%)** | **`0.487`** | **`16.19`** | **`2.81×` fewer unique experts!** |
| **Adjacent Sequence Tokens `(t, t+1)`** | **`2.131 / 6` (35.5%)** | — | — | — |
| **Cross-Domain Distinct Tokens** | **`0.574 / 6` (9.6%)** | — | — | — |

### 4. Fable #D Takeaway
- **Both regimes are now grounded on real 40-layer 1214 weights:**
  - **Single-domain / contiguous C1 (`U(64) = 89.64–103.78`)** sits right around the **`~95`** regime.
  - **Heterogeneous 4-domain C16/C32 distinct serving (`U(64) = 139.69`, `U(16) = 62.33`, `U(32) = 96.92`)** sits slightly above **`130`** — still **`42.7%` below uniform (`243.85`)**!
  - **Shared-KV sibling draft trees are dramatically cheaper than independent rows:** `K=8` siblings share **`3.53/6`** experts (`U_sib(8) = 16.19`, only **`~1.46` marginal experts per additional sibling leaf**, vs `~3.08` for linear adjacent chain tokens and `~4.7` for unrelated cross-domain tokens!).

---

## Usage Commands on `spark-01`

```bash
# 1. Fast streaming router profiler (< 2 GB RAM, ~1.6s)
docker run --rm --gpus all \
  -v "$HOME/models/DeepSeek-V4.1-Flash-1214:/model:ro" \
  -v "$PWD":/work \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 /work/tools/golden_teacher_1214.py \
    --model-dir /model --mode profile-routing --json-out /work/profile_routing.json

# 2. Full 40-layer out-of-core contextualized golden forward (~3.8 GB VRAM, ~8.4 GB RSS)
docker run --rm --gpus all --ipc=host \
  -v "$HOME/models/DeepSeek-V4.1-Flash-1214:/model:ro" \
  -v "$PWD":/work \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 -u /work/tools/golden_teacher_1214.py \
    --model-dir /model --mode golden-forward --seq-len 136 --json-out /work/golden_forward.json

# 3. Single-Spark out-of-core `.ds41trace` v2 golden trace exporter
docker run --rm --gpus all --ipc=host \
  -v "$HOME/models/DeepSeek-V4.1-Flash-1214:/model:ro" \
  -v "$PWD":/work \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 -u /work/tools/golden_teacher_1214.py \
    --model-dir /model --mode capture-traces \
    --seq-len 64 --rollout-steps 8 --engram-tap-layer 14 \
    --trace-out /work/golden_1214.ds41trace
```

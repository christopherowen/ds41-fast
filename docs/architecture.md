# ds41-fast Architecture Blueprint

Designed specifically for **DeepSeek-V4.1-Flash-1214** on **4× NVIDIA DGX Spark (GB10, `sm_121a`, 2200 MHz cap, 200G ConnectX-7 RoCE via CRS812)**.

## 1. Exact Hardware & Model Invariants

| Parameter | Value | Impact on Engine Design |
|---|---:|---|
| Nodes / TP | `4` (TP4) | Single-hop full-mesh RDMA over CRS812; zero relay hops |
| Sustained / Peak DRAM BW | `235` / `273 GB/s` per rank | C1 decode is strictly memory-bandwidth bound (~6.2–7.4 GB/rank @ 6 rows) |
| GPU Clock Cap | `2200 MHz` | All roofline & simulator timings calibrated at 2200 MHz |
| Layers | `40` (`20` CED enc + `20` dec) | Prefill activates 8B; decode activates 16B |
| Routed Experts | `384` (top-6, `I/rank = 576`) | Native MXFP4 `e2m1` + `ue8m0` per-32 scales (`4.70 MB` / expert / rank) |
| KV Sources / Compression | Layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` | `890 B/tok/rank`; **2:1 compression requires pending odd-token carry on rollback!** |
| SWA Window | `128` tokens | SWA Bounded Replay on partial accept and prefix reuse |
| Engram | Layers `[1, 14]`, `~203 GB` FP8 | Must issue `io_uring` prefetch **at draft time** + 25 ms NVMe APST keepalive |
| DSpark (`mtp.0/1/2`) | `3` layers, `128` experts (top-3), `block=5` | Intra-block attention is **bidirectional**; each tree branch costs a full pass |
| 1214 ViT Sharding | `vision.blocks.0..31` in shards `03..34` | Packer resolves every tensor via `model.safetensors.index.json` `weight_map` |

## 2. Zero-ULP Determinism Contract (Day-1 Rules)

1. **Canonical Top-K:** Both MoE router (`sqrt(softplus)`, `routed_scaling=1.5`, top-6) and CSA2 sparse indexer (top-512) break equal-value ties strictly by **ascending index**.
2. **Row- & Rank-Independent Reduction:** MoE expert combine sums routed experts in **ascending expert ID order** (never atomic race order!), and TP4 collectives sum partials in fixed **rank `0 → 1 → 2 → 3` FP32 order** using a 2-kernel CUDA-graph-safe sequence (`publish_and_wait<<<1,1>>>` + `reduce_fp32`, device-resident `ctrl->step_seq`, signed wraparound compare, bounded spin watchdog). Wide (`M > 1`) and narrow (`M = 1`) decode paths execute identical per-row reduction trees.
3. **Rank-Invariant Scheduler:** Every batch plan, row allocation (with hard `total_row_budget` cap and marginal-cost cutoff `p^k <= 0.10`), traffic-invariant fixed even long-prompt prefill chunking, KV page reclaim, and LRU eviction is computed identically across all 4 ranks using deterministic `(request_id, slot_id, node_id)` tie-breakers.
4. **Exact FP64 Philox4x32 Gumbel-Max Sampler:** Uses exact 52-bit `u ∈ [2^-53, 1 - 2^-53]` clamped strictly away from `0` and `1` so `-log(-log(u))` never overflows to `+inf` at `top_p = 1.0`, and `std::nth_element` O(V) `top_k` selection. Guarantees identical draws on ARM64 and x86_64.
5. **KV 2:1 Compression Pending-Carry Rollback & `REUSE_EXACT`:**
   - Layers `2, 8, 14` emit one compressed KV slot per **2 committed tokens** (`ratio = 2`).
   - A speculative verify step that accepts an odd number of tokens leaves `pending_carry = 1` (exact uncompressed residual hidden/KV state).
   - Every rollback enforces `lineage_gen_id` matching (rejecting stale sibling-branch snapshots even at equal token length) and restores `(committed_pos, compressed_len, pending_carry, swa_ring_head)`; `REUSE_EXACT=1` is mandatory so cached prefixes landing on odd positions replay through the identical boundary path.
6. **Exact UE8M0 & Higham-Certified CSA2 Math:**
   - UE8M0 `exp_byte == 0` decodes to `2^-127` (`0x00400000`, never `0.0`); `exp_byte == 255` is NaN sentinel (`0.0`).
   - Empirically verified on real `1214` routed expert scale tensors (`L00/L19/L20/L39`, 2304 rows): `span <= 1` covers 70.4%–94.6% of rows, while **`span <= 3` covers 100.00% (2304/2304 rows)**! Our hybrid **1-bit (22B) / 2-bit (42B) / raw (161B)** scale format eliminates all raw fallbacks and cuts L00 scales from 39.5% (1-bit-only) to **17.5%**.
   - Certified CSA2 sub-page pruning uses Higham's exact FP32 dot cancellation bound $\gamma_D \sum |q_d| \max |k_d|$, `std::nextafter` upward rounding of `radius`/`q_norm`, GPU-matched FP32 dot order, and a `finalized` guard so open streaming sub-pages are never pruned.

## 3. Explicit Feature Kill Criteria (Simulator-Gated)

No optimization enters the GPU critical path unless `sim/ds41sim` (calibrated within **±5%** across 12 measured reference points) predicts a net win exceeding its complexity floor:

| Candidate Feature | Target Metric | Kill Criterion |
|---|---|---|
| **Hybrid 1b/2b Expert Scale Codes** | C1 step time & RAM | **Empirically verified on real 1214 (100% span ≤ 3 → 17.5% size on L00)**; kill only if GPU decode overhead > BW saved |
| **Grace-CPU O(1) Skeleton SAM (Baker + Prose Fork)** | Code/tools & prose C1 | **KEEP (+34.8% code/tools; gated prose 2nd-branch fork at 0 ms DSpark cost)**; fixed immutable literal set + stop-on-unmapped |
| **Bidirectional 2-Branch DSpark SpecTree** | Prose C1 tok/s | **KILLED (-5.0%)** — 2nd bidirectional DSpark forward (~3.1 ms) outweighs prose gain |
| **Z2B-MXFP8 Dense Bit-Plane Compression** | C1 prose tok/s | **KILLED (-1.64%)** — unpack cost exceeds DRAM savings at GB10 2200 MHz |
| **Certified CSA2 Sub-Page Pruning (Higham)** | 512K-ctx C1 tok/s | **KEEP (+16.6%, 0/512 diffs)** — Higham bound + `finalized` guard |
| **Confidence-Scored Row Alloc (`C=2..16`)** | C8/C16 aggregate tok/s | **KEEP (+16.2% @ fixed B=64)** with hard budget cap & marginal-cost stop |
| **Traffic-Invariant Interleaved Short Prefill** | C16 p50/p95 TTFT | **KEEP (-79.9% p50 TTFT)** — dedicated short micro-turns preserve fixed even long chunks |
| **Prefill-Only Replicated Shared Expert** | Cold prefill tok/s | **KEEP (worst-rank free 23.37 GiB ≥ 8.0 GiB hard floor)** |
| **Draft-Time Engram `io_uring` Prefetch** | C1 Layer-1 stall ms | **KEEP (+3.35%)** — hides 1.25 ms Layer-1 NVMe stall + 25 ms APST keepalive |

## 4. Explicitly Excluded from v0.6 (and Planned for v0.7+)

- `--turbo` lossy modes (W4A8/W6A8 dense, OEA expert rerouting)
- GPU-initiated RDMA doorbell (risk of GB10 node reset; v1 uses CPU proxy + direct-4 one-shot RDMA)
- `W6A8` DSpark drafter layers (risk of 3–5% acceptance drop)
- `Z2B-MXFP8` dense bit-plane compression (benchmarked in `sim/` first; only built if proven net positive on GB10 compute vs DRAM)
- Live ViT inference (deferred to v0.7)

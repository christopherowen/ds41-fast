# Precision & Verification Contract

`ds41-fast` v0.6 is **strictly lossless**: no lossy quantization of target weights, no expert dropping (`OEA`), and no approximate attention.

## 1. Bit-Exact (`0 ULP`) Invariants

1. **Canonical Top-K Ordering:** Both the `sqrt(softplus)` MoE router (384 experts, top-6, `routed_scaling_factor = 1.5`) and the CSA2 sparse indexer (top-512) break equal-value ties strictly by **ascending index**.
2. **Batch-`M`- and Rank-Independent Reductions:**
   - Routed experts are combined in **strictly ascending expert ID order** using explicit IEEE `__fmul_rn` / `__fadd_rn` (no atomic accumulation races, no `__expf` approximations).
   - TP4 collectives sum rank partials in fixed **`0 → 1 → 2 → 3`** FP32 order via a CUDA-graph-safe 2-kernel sequence (`publish_and_wait<<<1,1>>>` + `reduce_fp32`).
   - Verified on live GB10 (`spark-01`): `Wide (M=6) == Narrow (M=1)` matches with `0` differing bits across all active experts.
3. **Exact Hybrid UE8M0 Scale Coding:**
   - Every row of `H/32 = 160` UE8M0 block scales is stored in mode `1` (`span ≤ 1`, 22 B), mode `2` (`span ≤ 3`, 42 B), or mode `0` (raw fallback, 161 B).
   - `exp_byte == 0` decodes to exact `2^-127` (`0x00400000`, never `0.0`); `exp_byte == 255` is the NaN sentinel (`0.0`).
   - Verified bit-exact (`0 ULP`) against raw UE8M0 on both CPU and live GB10 GPU, and verified `100.00%` coded (`0` raw fallbacks) across 2,304 real `1214` expert rows (`L00/L19/L20/L39`).
4. **Exact FP64 `Philox4x32` Gumbel-Max Sampler:**
   - Maps 52 exact counter-RNG bits to `u ∈ [2^-53, 1 - 2^-53]` so `-log(-log(u))` never overflows to `+inf` at `T > 0, top_p = 1.0`.
   - Regression-tested across 50,000 draws (`0` corruptions) with identical results on ARM64 and x86_64.
5. **Higham-Certified CSA2 Sub-Page Pruning:**
   - Uses Higham's FP32 dot-product cancellation bound $\gamma_D \sum |q_d| \max |k_d|$ ($\gamma_D = (D+2)u / (1-(D+2)u), u = 2^{-24}$), strict upward `std::nextafter` rounding on `radius` and `q_norm`, GPU-matched FP32 dot order, and a `finalized` guard so open streaming sub-pages are never pruned.
6. **KV 2:1 Pending-Carry Rollback & `REUSE_EXACT`:**
   - Layers `[2, 8, 14]` compress KV 2:1; odd committed lengths carry exact uncompressed pending state.
   - Rollback checks `lineage_gen_id` (rejecting stale sibling-branch snapshots even at equal token length) and restores `(committed_len, compressed_lens, has_pending, swa_tail)`.

## 2. Exact-Distribution Speculative Invariants (`T ≥ 0`)

- **Dinkelbach Adaptive-K:** Because DSpark is masked bidirectional (`[root, MASK×5]`), `mtp_2_confidence_head` scores depend only on the committed prefix and never on sampled draft tokens. Choosing `K(conf)` before target verify is mathematically unbiased at all `T ≥ 0` with zero replay.
- **Strictly-Causal CED Layer-20 Pruning:** Deciding whether to prune `x_j` before layers `20..39` uses **only `H_20(x_0..x_{j-1})`** (never peeking at `x_j`), preserving Leviathan rejection sampling identically at all `T ≥ 0` with zero replay.
- **Drafter-Side Accelerations (Skeleton SAM, SVD LM-Head Screen, Token Recycling, EAGLE-3):** Affect only proposal distributions; full target verification guarantees identical output distribution (`0.000%` quality loss).

## 3. Prompt & Tool-Call Parity (`1214`)

- Control-token injection in user messages and `tool_result` blocks is blocked via `special_spans` tracking; the 8 grounding tokens are preserved only in assistant turns.
- Streaming and full DSML parsers ignore fake `<｜DSML｜ invoke>` tags inside `<think>` and unclosed trailing invokes, guaranteeing exact streaming == full parity.

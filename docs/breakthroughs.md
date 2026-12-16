# ds41-fast Lossless Breakthrough Roadmap (v1.5 / v2)

Derived from real Shannon entropy measurements on `DeepSeek-V4.1-Flash-1214` weights, calibrated ±5% GB10 roofline physics (`235 GB/s` sustained, `2200 MHz` cap), and architecture review.

All items below are **100% lossless** (exact target distribution via lossless rejection sampling or mathematically exact arithmetic; zero lossy target weight quantization, zero OEA/expert dropping).

---

## 1. Fundamental GB10 Physics Constraint

- **1 unique routed expert across 40 layers** = `40 × 4.48 MB / 235 GB/s` = **`0.763 ms`**.
- Adding 1 verification row at C1 (`M=2..8`) adds `~3.2–4.5` unique experts → **`2.8–3.6 ms` marginal cost**, vs average `12.2 ms/tok` (`λ ≈ 0.082–0.10 tok/ms`).
- **Optimal Dinkelbach marginal-utility cutoff:** add row `j` iff `P(n ≥ j | conf) > c_j · λ ≈ 0.27–0.35` (previous `0.10` cutoff was 3× too low!).

---

## 2. Empirical Entropy of Real `DeepSeek-V4.1-Flash-1214` Weights (Kills Weight Compression)

| Real 1214 Tensor | Format | Exact Shannon Entropy | Lossless Verdict |
|---|---|---:|---|
| `experts.0.w1.weight` (L00/19/20/39) | MXFP4 E2M1 | **`3.890–3.896 / 4.000 b` (97.4%)** | **KILLED** (≤2.65% ceiling; variable-length decode cannot sustain 235 GB/s) |
| `experts.0.w1.scale` (L00/19/20/39) | UE8M0 | **`0.828–0.992 / 8.000 b` (10.4–12.4%)** | **ALREADY CAPTURED** by hybrid 1b/2b LUT (`100.00%` of rows have `span <= 3` → `16.8–17.5%` size, 0 raw!) |
| `attn.wq_a.weight` (L00/19/20/39) | FP8 E4M3 | **`6.476–6.485 / 8.000 b` (81.0%)** | **KILLED** (≤1.10 ms gross, eaten by 2200 MHz unpack) |
| `head.weight` & `ffn.gate.weight` | BF16 | **`H(hi)=2.75, H(lo)=7.97` (67.0%)** | **KILLED** for target; **SOLVED FOR DRAFTER** by #3 Rank-256 Int8 SVD screen (`331 MB -> 34.3 MB`!) |

---

## 3. Ranked 100% Lossless Breakthroughs

| # | Breakthrough | Exactness Proof | Projected Impact |
|---|---|---|---|
| **#1** | **Dinkelbach Adaptive-K Row Controller** (`cutoff ≈ 0.27–0.35` via calibrated `mtp_2_confidence_head` + `K=0` DSpark skip on high-entropy root + `M=20..32` SAM Super-Block) | DSpark `[root, MASK×5]` confidence is independent of sampled draft tokens → **100% exact at all `T ≥ 0` with zero replay** | C1 prose `82 → 95–99 tok/s`; C1 code `200 → 235–250 tok/s` |
| **#2** | **Blackwell Tensor Core Grouped MoE (`M ≥ 16`)** via exact BF16-dequant `mma.m16n8k16` / `tcgen05` / native FP4 MMA | Every MXFP4 weight (`e2m1 × 2^(exp-127)`) is **100% mathematically exact in BF16** (only 2 mantissa bits + pure power-of-2 scale); FP32 accumulation eliminates `50.6 ms` scalar GEMV compute wall | **C16 `382 → 515–550 tok/s`; C32 `650–750 tok/s`** |
| **#3** | **Rank-256 Int8 SVD LM-Head Screen ONLY Inside Drafter** (`331 MB → 33 MB` Int8 factors + `1.3 MB` exact top-512 rescore) | Drafter needs zero certificate — target rejection sampling guarantees **exact target distribution** | **`-1.26 ms` EVERY step** (+4% C1, +2.8% C16) AND enables **#7** (`0.3 ms/step` causal drafter!) |
| **#4** | **Target-Logit Token Recycling** (cache rejected/alt row target top-k `(prev, tok) → next` to feed conditional forks into #1) | Strictly drafter-side hint verified by exact target rejection sampling | Est. `+5–8%` prose tokens (offline trace gate first) |
| **#5** | **Strictly-Causal CED Layer-20 Suffix Pruning** (drop `x_j` before layers `20..39` using **ONLY `H_20(x_0..x_{j-1})`**) | Never peeking at `x_j` makes pruning independent of `x_j` → **100% exact at all `T ≥ 0` with ZERO replay!** | `+3–4%` incremental on top of #1 (`~1.5 ms/pruned row`) |
| **#6** | **LPDDR5X Bus-Bubble Filling via Async L2 Expert Prefetch** (stream `~20 MB` into 24 MB L2 during `112 µs` attn + `27 µs` RDMA idle bus bubbles) | Pure hardware cache prefetch — **strictly 0 ULP** | `+1.2–1.6 ms` (+3–4% C1; gated on spark-01 L2 retention bench) |
| **#7** | **1214-Specialized Causal EAGLE-3 Drafter** (layers `[37,38,39]` + #3 33 MB SVD head screen → `0.3 ms/step`, 5-step rollout/tree in `~1.5 ms`) | Target rejection sampling guarantees **100.000% exact distribution** | **C1 prose `118–128 tok/s` (`α=0.78`) up to `143–160 tok/s` (`α=0.86`)!** |
| **#8** | **Native Blackwell `sm_121a` Block-Scaled `MXFP8 × MXFP4` MMA** (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`, `214.0 TFLOPS / GB10` = `856 TF ×4`) | **100% native lossless to official `1214` `inference/model.py::linear()`** (verified `rel_err = 2.18e-7` vs CPU `act_quant(32,ue8m0)+fp4_gemm`!) | **`11.15 ms/L` live `M=2048` (`1.88×` vs cuBLAS); unlocks `14–17.5K tok/s` Cold Prefill!** |
| **#9** | **Hardware `L2::evict_first` + `L2::evict_last` L2 Pinning** (`createpolicy.fractional.L2::evict_first` on streaming routed MoE + `evict_last` on `12.8 MB` Shared Expert + Router Gate) | Pure hardware cache eviction hint — **strictly `0 ULP`** | **`2.93×` live GB10 retention (`330.5 → 969.5 GB/s` after `64 MB` MoE stream)** |
| **#10** | **Split-K=8 Shared-Latent FP4-KV FlashDecoding + Draft-Time `QD=12` NVMe Engram Prefetch** | Exact native `1214` FP4-KV & `attn_sink` (`err=3.17e-8`); bit-exact `O_DIRECT` NVMe read | **`6.68×` attention (`13.95 → 2.09 ms` × 40L); `99.7%` Engram stall hidden (`3.408 → 0.011 ms`)** |

---

## 4. Historical Simulator Projections (Superseded — See README for Live v0.6.0 Measurements)

> **Note:** The table below records early pre-implementation simulator projections from design studies. For live, verified end-to-end 4× DGX Spark numbers, see [README.md](../README.md#-performance).

| Workload | Live-Grounded (`spark-01 and spark-02` receipts) | Round-2 Zero-Train (`232 GB/s` W2) | Full Stack (+ #7 EAGLE-3, `α=0.78–0.86`) |
|---|---:|---:|---:|
| **C1 Prose** | **`103.3 tok/s`** (`27.3 ms`) | **`103–106 tok/s`** | **`118–143 tok/s`** |
| **C1 Code / Tools** | **`254.1 tok/s`** (`M=14` SAM) | **`254–260 tok/s`** | **`265–290 tok/s`** |
| **C1 512K Prose** | **`101.0 tok/s`** (CSA2 `7.36×`) | **`101–103 tok/s`** | **`115–138 tok/s`** |
| **C16 Distinct** | **`433.6 tok/s`** (live `2.34 ms/L`) | **`527–590 tok/s`** | **`540–605 tok/s`** |
| **C32 Distinct** | **`624.5 tok/s`** (`M=96`) | **`662–688 tok/s`** | **`680–750 tok/s`** |
| **Cold Prefill (`20L`)** | **`9,366 tok/s`** (live `M=4096`) | **`14,200–17,500 tok/s`** (`M=8192` RS+AG) | — |

## 5. Killed Ideas (Hard Proof / Live Silicon Kill-Gates — Do Not Build)
- **R5c Higham-Certified Target LM Head Argmax (`T=0`):** Empirically killed on real `1214` `embed.weight` (`[129280, 5120]`) on `spark-01` — Rank-256 leaves `75.3%` residual L2 norm (`||r_v|| = 6.24`), certifying only `18.8%` peaked / `0.0%` mixed (`< 80%` kill threshold). (Rank-256 SVD stays KEPT for the *drafter* head!)
- **`tcgen05` / TMEM on `sm_121a`:** Datacenter `sm_100a`/`sm_103a` only; GB10 (`sm_121a`) uses warp-level `mma.sync.aligned.*`.
- **`cudaHostRegister` for Weights / KV Cache on GB10:** Live Gate 2 proved `438.6 GB/s` vs `1,524.4 GB/s` `cudaMalloc` L2-hot (`3.5×` Tegra uncached penalty).
- **GPU-Polling RoCE inside CUDA Graphs:** Known hard-reset hazard (`spark-02`); always use segmented CUDA Graphs between RoCE boundaries + Grace CPU `cudaEventQuery`.
- **Single-Buffer Dual-Rail RoCE Striping:** Adds `~12 µs` CQ/doorbell overhead on a shared ConnectX-7 NIC (`67.65 µs` vs `55.62 µs`); use peer-sharded 1-rail-per-peer in TP4.
- MXFP4/FP8/BF16 target weight entropy compression (`H=97.4%` on MXFP4; bit-serial Huffman cannot sustain 235 GB/s).
- EP4 / PP4 / DP2×TP2 (EP4 binomial straggler costs 1.36× DRAM at C1 and 1.18× at C16 + 4.6× RDMA bytes; DP2×TP2 OOMs at 144.8 GB/rank; PP4 2.27× worse at C16).
- Unconditional top-2 fork leaf (`P≈0.12 < 0.30` cutoff), static `M=16` prose, Grace-CPU neural drafter (shares same LPDDR5X bus), cross-request affinity micro-batching (concave `U(M)`), static L2 pinning of experts/gates, non-causal L20 pruning at `T>0`, and L20 replay.

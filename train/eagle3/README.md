# DS4.1-Flash-1214 — 19.43 MB L2-Resident Causal Residual EAGLE-3 Training Suite

Overnight training, trace extraction, and MXFP4 L2 packing suite for **`Ds41Eagle3ResidualDrafter`**, a replicated **19.43 MB** (`19,434,496` bytes packed) recurrent causal residual speculative drafter designed to reside inside each NVIDIA GB10's **24 MB L2 cache** with zero serial TP4 collectives during draft rollouts.

## Architecture & Exact L2 Weight Budget

| Component | Specification | Packed Bytes (`rank=96`) | Packed Bytes (`rank=128`) |
|---|---|---:|---:|
| Target 3-tap fusion | Mean over 4 mHC streams before layers `{37, 38, 39}` (`15,360 -> 128` INT8 + FP16 scales `-> 1,280` FP16) | 2,294,016 | 2,294,016 |
| Transformer block (1×) | `H=1280`, GQA `20Q/4KV` (`d=64`), RoPE, SwiGLU `3328`, MXFP4 block-32 UE8M0 | 8,878,080 | 8,878,080 |
| Recurrent projection | `1280 -> 1280` learned residual projection, MXFP4 block-32 UE8M0 | 870,400 | 870,400 |
| Tied vocabulary dict | `129,280 × vocab_rank`, MXFP4 block-32 UE8M0 | 6,593,280 | 8,791,040 |
| Input/output projections | `embed_up [1280, R]` + `lm_proj [R, 1280]`, FP16 | 491,520 | 655,360 |
| Three RMSNorm vectors | `attn_norm`, `ffn_norm`, `final_norm` (`eps=1e-6`), FP16 | 7,680 | 7,680 |
| Vocabulary bias | `129,280`, FP16 | 258,560 | 258,560 |
| Auxiliary head | `16 × 1280` (confidence, survival, residual gate, coarse routing), FP16 | 40,960 | 40,960 |
| **Base Total** | **< 20 MB target (`rank=96`) / < 24 MB GB10 L2** | **19,434,496 (19.43 MB)** | **21,796,096 (21.80 MB)** |
| Optional Engram L15 Tap | `engram_proj [1280, 256]` MXFP4 (`174,080 B`) + `engram_gate [1]` FP16 (`2 B`, init `0.0`), frozen `layers.14` `24×256 → 256` FP32-mean→BF16 pooling | +174,082 → **19,608,578 (19.61 MB)** | +174,082 → **21,970,178 (21.97 MB)** |
| Optional Weight-Tied 2nd Pass | `--num-passes 2`: runs same Transformer block twice with 2 independent KV caches (`num_passes=2` in export header) | **+0 B** | **+0 B** |
| Optional Session LoRA | Rank-8 `A_s: [8, 1280]`, `B_s: [R, 8]` FP16 (`z' = z + B_s A_s h`) | +22,016 (22.0 KB) | +22,528 (22.5 KB) |
| KV Cache (76-pos BF16) | `76 × 2 × 4 × 64 × 2 = 77,824 B/stream/pass` (16 streams: `1.25 MB` 1-pass / `2.49 MB` 2-pass) | +1,245,184 | +1,245,184 |

Optional **Engram L15 Tap** (`--engram-tap`, `engram_tap_dim=256`, spec `ds41_engram_l14_24x256_mean_fp32_bf16_v1`):
Fuses the frozen deterministic `layers.14` (1-based L15) 24-row (`3` n-gram orders `{2,3,4}` × `8` hash heads, `row_idx = (order - 2) * 8 + head`, `256-D` FP8+UE8M0 dequantized) FP32-mean→BF16 pooled feature directly into the EAGLE-3 drafter residual stream:
`x_in = tok_emb + recurrent_state + engram_gate * engram_proj(engram_l15_row)`.
`engram_gate` is initialized to `0.0` so training starts identically to baseline, while total packed L2 payload stays **`19,608,578 B` (`19.61 MB < 20 MB < 24 MB` GB10 L2)**. On hot-cache partial misses, `pool_engram_l15_rows(raw_rows, present_mask)` averages only present rows (falling back to exact zero if 0/24 hit) so drafting never blocks on NVMe.

Optional **DSpark Residual Cascade** mode (`--dspark-cascade`):
`L'_d = L_dspark + g_d * delta_d`, where `g_d = sigmoid(aux[:, 2])` requires zero additional parameters.

## Files

- `model_eagle3_1214.py` — `Ds41Eagle3ResidualDrafter`, OCP MXFP4 (E2M1 + block-32 UE8M0) & INT8 row-wise QAT STEs, Engram L15 Tap (`engram_tap_dim=256`), session LoRA, DSpark Residual Cascade, and exact `verify_l2_budget_bytes()`.
- `extract_teacher_traces.py` — Zero-copy memory-mapped `.ds41trace` binary dataset format (1 anchor per 8 tokens -> `76.80 GB` of BF16 3-tap anchor features for 20M supervised positions), live 4-Spark teacher record builder, and `--synthetic-demo` generator.
- `train_eagle3_1214.py` — 5-phase multi-step causal rollout trainer (`K=1 -> 4 -> 8 -> failure-focused -> MXFP4 QAT`) with divergence masking, bit-exact GPU Philox4x32-10 Gumbel-Max winner loss (`L_winner`), BF16 autocast, `torchrun` DDP, and `--smoke-test`.
- `export_eagle3_l2.py` — Packs `.pt` checkpoints into `.ds41_eagle3` MXFP4/INT8/FP16 binaries with payload + per-tensor SHA-256 verification, `< 20 MB` L2 gate check, and dequantization SQNR/cosine error report.

---

## Step 0: Live GPU Smoke Test (< 30 seconds)

Run inside NVIDIA's GB10 PyTorch container (`nvcr.io/nvidia/pytorch:26.07-py3`) on `spark-01` (or any single Spark):

```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -v ~/ds41-fast:/workspace/ds41-fast -w /workspace/ds41-fast/train/eagle3 \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 -O train_eagle3_1214.py --smoke-test --engram-tap \
    --gumbel-loss-weight 0.25 --gcouple 0.8 --rollout-schedule 1,4,8,16 --num-passes 1
```

This verifies in one shot:
1. Bit-exact GPU vs NumPy `Philox4x32-10` Gumbel noise matching `include/ds41_sampler.hpp`.
2. Exact L2 weight budget (`19,434,496 B` base, or `19,608,578 B` / `19.61 MB` with `--engram-tap`).
3. Synthetic `.ds41trace` generation and zero-copy `memmap` loading.
4. All 5 rollout phases (`K=1`, `K=4`, `K=8`, failure-focused, and block-32 MXFP4 QAT) with finite gradients and significant loss reduction.
5. Packed `.ds41_eagle3` export, SHA-256 check, `< 20 MB` L2 check, and dequantization SQNR report.

---

## Step 1: Teacher Trace Extraction (20M Supervised Positions)

Extract **2.5M 8-token anchors** (`20M` supervised positions) from the 4x Spark TP4 DeepSeek-V4.1-Flash-1214 target deployment using `build_anchor_record_from_teacher()` and `TraceWriter` in `extract_teacher_traces.py`.

Target domain mix (hold out complete repositories, templates, and conversation families for validation):

| Domain (`domain_id`) | Share | Tokens | Anchors |
|---|---:|---:|---:|
| `0`: General assistant prose | 25% | 5M | 625,000 |
| `1`: Mathematical & long reasoning | 25% | 5M | 625,000 |
| `2`: Source code | 15% | 3M | 375,000 |
| `3`: File editing & patches | 15% | 3M | 375,000 |
| `4`: DSML & parallel tools | 15% | 3M | 375,000 |
| `5`: Multilingual & uncommon syntax | 5% | 1M | 125,000 |

- Include **~4M on-policy token positions** (`is_on_policy=1`) generated by the target across greedy (`T=0`) and sampled (`T=1.0`) decoding.
- Storage footprint for 20M tokens: `76.80 GB` BF16 3-tap features (`88.24 GB` total `.ds41trace` including top-64 logits, exact tail LSE, DSpark logits, router targets, and 4-seed Philox4x32 winners).

To generate an immediate local demo trace file:
```bash
python3 extract_teacher_traces.py --synthetic-demo --num-anchors 2048 --out /data/eagle3_demo.ds41trace
```

---

## Step 2: Overnight 4-Spark DDP Training

Training objective:
```
L = 0.35 * L_token (on aligned `trajectory_token_ids`)
  + 0.25 * L_KD (top-64 + exact aggregated tail)
  + 0.20 * L_winner (Philox4x32-10 Gumbel-Max at T=1.0, gcouple=0.8, 4 seeds)
  + 0.25 * L_gumbel (exact FP32 log-space analytical Shared-Gumbel C_y^LB, --gumbel-loss-weight)
  + 0.10 * L_survival (censored continuation survival BCE on true trajectory match)
  + 0.05 * L_router (masked by has_router_labels; overlap + inc_experts + 8-group KL)
  + 0.05 * L_confidence
  + w_prefix * L_prefix (direct expected prefix acceptance via prod C_y^LB)
```

Multi-stage rollout schedule (configurable via `--rollout-schedule 1,4,8,16`):
- `0–5%`: Warm-up (`K=1`, teacher forcing)
- `5–30%`: Causal rollout (`K=4`, recurrent residual feedback + divergence masking)
- `30–60%`: Deep rollout (`K=8`, recurrent feedback + divergence masking + expected-prefix aux)
- `60–75%`: Long rollout (`K=16`, deep prefix & rejection-boundary training)
- `75–85%`: Failure-focused training (`K=16`, upweighting low-margin races `< 1.0`)
- `85–100%`: QAT (`K=16`, block-32 MXFP4 + row-wise INT8 STE with per-rollout weight cache)

### 4x DGX Spark `torchrun` Launch (Global Batch = 8,192 supervised tokens at K=16)

Per node (`NODE_RANK=0..3` on `spark-01..spark-04`, with master on `198.51.100.11` over ConnectX-7 RoCEv2):

```bash
docker run --rm --gpus all --ipc=host --network=host --ulimit memlock=-1 \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  -v /data/ds41_traces:/data:ro \
  -v ~/ds41-fast:/workspace/ds41-fast \
  -w /workspace/ds41-fast/train/eagle3 \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  torchrun \
    --nnodes=4 --nproc_per_node=1 \
    --node_rank=${NODE_RANK} \
    --master_addr=198.51.100.11 --master_port=29500 \
    train_eagle3_1214.py \
      --trace-file /data/ds41_20m_k16.ds41trace \
      --out-dir /workspace/ds41-fast/train/eagle3/runs/eagle3_r96_engram_k16 \
      --vocab-rank 96 \
      --engram-tap \
      --engram-dropout 0.2 \
      --num-passes 1 \
      --rollout-schedule 1,4,8,16 \
      --gcouple 0.8 \
      --gumbel-loss-weight 0.25 \
      --micro-batch-size 64 \
      --grad-accum 2 \
      --epochs 2 \
      --lr 3e-4 \
      --weight-decay 0.05 \
      --grad-clip 1.0 \
      --eval-every 250
```

Global batch check: `4 Sparks × 64 anchors × 2 grad_accum × 16 tokens/anchor = 8,192 supervised tokens/step`.

### Recommended Ablation Before Full 20M Scale-Up

Run the **5M-token early gate** comparing `vocab_rank=96` vs `vocab_rank=128` (and optionally `--dspark-cascade`):

```bash
# Rank-96 (19.43 MB) vs Rank-96 + Engram L15 Tap (19.61 MB) vs Rank-128 (21.80 MB) on 5M-token slice
--vocab-rank 96  --out-dir runs/gate5m_r96
--vocab-rank 96  --engram-tap --out-dir runs/gate5m_r96_engram_tap
--vocab-rank 128 --out-dir runs/gate5m_r128
--vocab-rank 96  --dspark-cascade --out-dir runs/gate5m_r96_cascade
```

---

## Step 3: Export & Verify Packed L2 Binary

```bash
python3 export_eagle3_l2.py \
  --checkpoint runs/eagle3_r96_20m/best.pt \
  --out runs/eagle3_r96_20m/eagle3_r96.ds41_eagle3
```

Confirms:
- `payload_bytes == 19,434,496` (`19.43 MB`) base or `19,608,578` (`19.61 MB`) with `--engram-tap` (both `< 20.0 MB < 24 MB GB10 L2`)
- Header + per-tensor SHA-256 checksums
- Aggregate and per-tensor MXFP4/INT8/FP16 dequantization SQNR (dB) and cosine similarity.

---

## Kill Criteria & Runtime Gates

### 5M-Token Early Kill Gate (Run Before Full 20M Investment)
**STOP scaling this architecture if after 5 million supervised positions:**
1. Held-out fixed-width acceptance length improves by **`< 0.3` tokens** over the built-in DSpark baseline; OR
2. The `rank=96` tied vocabulary bottleneck causes materially worse **top-1 / Philox winner recall** than the DSpark baseline (if `rank=128` recovers winner recall while staying `< 24 MB`, adopt `rank=128` or shortlist rescoring before investing in the full 20M dataset).

### Runtime Latency Gates (Complete Rollout on GB10)
| Operation | Gate |
|---|---|
| Cold initialization (3-tap fusion + step 0) | `<= 0.20 ms` |
| Warm recurrent step | `<= 0.12 ms` |
| Complete 6-token rollout | `<= 0.85 ms` |
| Complete 12-token rollout | `<= 1.60 ms` |

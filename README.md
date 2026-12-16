# ds41-fast ⚡

**Run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) across four NVIDIA DGX Sparks — 100% lossless, original weights, one tensor-parallel rank per node.**

There is no framework underneath: a custom C++/CUDA engine for GB10 (`sm_121a`), raw ConnectX-7 200G RoCE RDMA, lossless speculative decoding (`BINV=1`), and a small Rust server speaking both OpenAI and Anthropic APIs.

**Current version · v0.7.3** (2026-12-16) ·
[Run it](#-from-hugging-face-to-the-first-request) · [Operations](docs/running.md) · [Tuning](docs/tuning.md) · [Architecture](docs/architecture.md) · [Design notes](docs/design-notes.md) · [Quality](docs/quality.md) · [Vision](docs/vision.md) · [GLP](docs/glp.md) · [Switchless guide](docs/switchless-ring.md) · [Changelog](CHANGELOG.md)

## ✨ What you get

- **92.2 tok/s** geomean single-stream decode across `speedbench` (**116.9 ms** median TTFT; **113.9 tok/s** agentic, **104.2 tok/s** structured, **100.1 tok/s** code, **100.1 tok/s** @ 64K long context), with thinking on
- **344.2 tok/s** total with 16 concurrent streams (**286 ms** TTFT), scaling to **547.1 tok/s** with 64 concurrent streams (**989 ms** TTFT)
- **15,713 tok/s** cold prompt processing at 64K (**15,690 tok/s** at 128K, **15,277 tok/s** at 256K, **14,814 tok/s** at 16K, **13,547 tok/s** at 8K)
- **Opt-in multi-turn prefix caching** (`DS41_PREFIX_PARK=1`) — a 64K prompt with 301 new tokens drops from **4,344 ms** to **270 ms**, bit-exact against a cold run. [Turn it on](docs/running.md#multi-turn-prefix-caching) for coding agents
- **100% lossless** original `DeepSeek-V4.1-Flash-1214` weights — lossless speculative decoding (`BINV=1`), byte-identical determinism under load, **1,533.2 (Grade A · 98.4%)** `RealMark` quick, **71/75** `qeval`
- **1M tokens** of context per request, backed by a **20,971,520-token** shared lossless KV pool, **64** concurrent slots, and **8 GiB/rank** Engram cache (4.68–5.25 GiB free RAM per node post-peak)
- **OpenAI & Anthropic APIs** (`/v1/chat/completions` and `/v1/messages`, including Claude Code `/v1/messages?beta=true`) with live incremental SSE streaming for thinking, prose, and tool-call arguments, thinking control, and tool calling
- **Opt-in [native Vision](docs/vision.md)** (`--vision`) and **[Weightless GLP steering](docs/glp.md)** (`--glp`) — no repacking from v0.6.0, and zero overhead while off (the default). Needs a **200G RoCE switch**; a [switchless ring](docs/switchless-ring.md) is still planned and community-guided

## 📊 Performance

Measured on rank 0 (`127.0.0.1:8199`) across four DGX Sparks with the [example configuration](scripts/cluster.conf.example) and profiling off. The `speedbench` quick table and prefix caching results are from v0.7.2, and the live checks table is from v0.7.0. All other figures are from the v0.6.0 release run.

### speedbench

**Single-stream decode:** `speedbench run --mode quick`, 30 prompts × 3 seeds, `T=1.0`, `top_p=1.0`, thinking on

| Category | Prompts | Geomean | tok/step |
| :--- | ---: | ---: | ---: |
| **ALL** | **30** | **92.2&nbsp;tok/s** | **2.95** |
| Agentic | 4 | 113.9&nbsp;tok/s | 3.88 |
| Structured | 4 | 104.2&nbsp;tok/s | 3.54 |
| Code | 6 | 100.1&nbsp;tok/s | 3.35 |
| Long context | 4 | 90.3&nbsp;tok/s | 2.95 |
| Multilingual | 4 | 79.8&nbsp;tok/s | 2.31 |
| Prose | 8 | 79.6&nbsp;tok/s | 2.36 |

All 90 requests gave a valid decode measurement (`0` failed, `0` buffered tool-call spikes). Median is **91.4&nbsp;tok/s**, aggregate **90.2&nbsp;tok/s** and median TTFT **116.9&nbsp;ms**. Both sentinels were byte-identical, with 0.334% drift. Tool calls now stream live: `agentic-01` runs at 135–190&nbsp;tok/s with about 500&nbsp;ms TTFT.

**`speedbench longctx` (cold):** **99.0 tok/s** at 16K (`18,572` tok, `1.53 s` TTFT) and **100.1 tok/s** at 64K (`73,936` tok, `5.27 s` TTFT).

### Multi-turn prefix caching

`DS41_PREFIX_PARK=1` with `BINV=1`, compared with cold runs at `DS41_PREFIX_PARK=0`

| Prompt | Cold TTFT | Cached TTFT | Speedup |
| :--- | ---: | ---: | ---: |
| 18K | 1,592&nbsp;ms | **82.8&nbsp;ms** | **19.2×** |
| 57.5K | 3,939&nbsp;ms | **92.5&nbsp;ms** | **42.6×** |
| 20K + 301 new tokens | 1,628&nbsp;ms | **257&nbsp;ms** | **6.3×** |
| 64K + 301 new tokens | 4,344&nbsp;ms | **270&nbsp;ms** | **16.1×** |

Output is `0-ULP` bit-exact against the cold runs. The example configuration leaves caching off so cold-prefill benchmarks stay uncached. [Enable it](docs/running.md#multi-turn-prefix-caching) for interactive multi-turn sessions.

### Quality & Qualification (RealMark, qeval, qualify)

| Check | Result | Scope |
| :--- | :--- | :--- |
| RealMark (quick) | **1,533.2&nbsp;·&nbsp;98.4%&nbsp;(A)** | 1 lane, 3 tool-calling tasks, 21K ctx, thinking off, 47.8&nbsp;s, 0% leak |
| qeval (75 tasks) | **71/75&nbsp;(94.7%)** | code&nbsp;24/25 · format&nbsp;7/7 · json&nbsp;6/8 · math&nbsp;13/14 · prose&nbsp;5/5 · reason&nbsp;16/16 |
| Determinism | **PASS&nbsp;(8/8&nbsp;+&nbsp;solo=C8)** | T=0 and T=1.0 thinking on, BINV=1, byte-identical |
| RDMA counters | **PASS&nbsp;(delta=0)** | 16/16 ConnectX-7 `packet_seq_err` counters across 4 nodes |
| Needle retrieval | **PASS&nbsp;(118K&nbsp;&&nbsp;457K)** | 118,752&nbsp;tok&nbsp;(14.5k&nbsp;t/s) and 459,951&nbsp;tok&nbsp;(14.3k&nbsp;t/s) |
| C64 isolation | **PASS&nbsp;(0&nbsp;leaks)** | 64 concurrent slots, 4.68–5.25&nbsp;GiB free RAM post-peak |
| SSE & disconnect | **PASS** | `[DONE]` + usage, mid-stream abort reaps slot to 0 |

**v0.7.0 live checks** on four Sparks, with RDMA `delta=0` on 16/16 counters in every mode:

| Mode | Result | Free RAM per node |
| :--- | :--- | ---: |
| Default (Vision and GLP off) | **PASS&nbsp;(6/6)** `qualify`, 0&nbsp;B extra VRAM, 0 extra kernels | 5.80–6.64&nbsp;GiB |
| `--vision` | **PASS** OpenAI PNG OCR and shapes · Anthropic JPEG in 0.74&nbsp;s · 9.5K-token context with a late PNG in 2.03&nbsp;s | 5.27–6.37&nbsp;GiB |
| `--vision`, text-only requests | **0-ULP** match vs stock | — |
| `--glp` | **PASS** alpha 0.0 is a 0-ULP no-op · alpha 1.0 steering active, alone and with `--vision` | 5.2–6.3&nbsp;GiB |

Vision adds 0.00&nbsp;MiB of weight RAM and a 211.30&nbsp;MiB workspace.

**Two separate claims:**

- **Internal determinism** means the engine agrees with itself. With `BINV=1`, results are `0-ULP` identical at any batch size or concurrency.
- **Reference parity** means the engine agrees with DeepSeek's official `inference/model.py`. The evidence is an [operator test on real checkpoint tensors](tests/test_real_1214_golden_layer.cu), a [40-layer PyTorch reference](tools/golden_teacher_1214.py), and the RealMark and qeval task scores above.

[Quality](docs/quality.md) explains what each one proves.

### sparkDash

**Decode:** prose, `temperature=1.0`, thinking on, `max_tokens=400`

| Concurrency | Aggregate | Per stream | TTFT |
| :--- | ---: | ---: | ---: |
| ×1<sup>1</sup> | **88.6&nbsp;tok/s** | 88.6&nbsp;tok/s | 128&nbsp;ms |
| ×2 | **125.5&nbsp;tok/s** | 63.1&nbsp;tok/s | 172&nbsp;ms |
| ×4 | **175.4&nbsp;tok/s** | 44.0&nbsp;tok/s | 224&nbsp;ms |
| ×8 | **248.9&nbsp;tok/s** | 31.2&nbsp;tok/s | 331&nbsp;ms |
| ×16 | **344.2&nbsp;tok/s** | 21.6&nbsp;tok/s | 286&nbsp;ms |
| ×32 | **386.2&nbsp;tok/s** | 12.1&nbsp;tok/s | 548&nbsp;ms |
| ×64 | **547.1&nbsp;tok/s** | 8.6&nbsp;tok/s | 989&nbsp;ms |

<sup>1</sup> 10-run `×1` stability check (`T=1.0`, thinking on): **88.4&nbsp;tok/s** median (**87.3&nbsp;tok/s** mean, range `76.7–97.2`), **126&nbsp;ms** median TTFT.

**Prefill:** cold, unique prompts (official `sparkDash` 16-token overhead calibration, `98.6 ms`)

| Context | Prefill | TTFT | Tokens |
| :--- | ---: | ---: | ---: |
| 4K | **9,701.8&nbsp;tok/s** | 523&nbsp;ms | 4,119 |
| 8K | **13,546.5&nbsp;tok/s** | 705&nbsp;ms | 8,210 |
| 16K | **14,814.4&nbsp;tok/s** | 1.21&nbsp;s | 16,402 |
| 32K | **15,307.9&nbsp;tok/s** | 2.24&nbsp;s | 32,789 |
| 64K | **15,713.5&nbsp;tok/s** | 4.27&nbsp;s | 65,559 |
| 128K | **15,690.0&nbsp;tok/s** | 8.45&nbsp;s | 131,092 |
| 256K | **15,276.9&nbsp;tok/s** | 17.26&nbsp;s | 262,165 |

See [quality checks](docs/quality.md) for the method and [historical benchmarks](docs/benchmarks.md) for individual GPU kernels and simulator calibration.

## 🧱 Verified stack

| Component | Version or configuration |
| --- | --- |
| Hardware | 4 × NVIDIA DGX Spark GB10, one TP4 rank per node |
| OS | NVIDIA DGX OS 7.5.0 (Ubuntu 24.04.3 LTS, ARM64) |
| Kernel | 6.17.0-1032-nvidia |
| GPU driver | 595.91.07 |
| CUDA Toolkit | 13.0.88 (nvcc V13.0.88, sm_121a) |
| RDMA / RoCE | rdma-core 50.0 / ConnectX-7 200G RoCEv2 |
| Compilers and Python | g++ 13.3.0, rustc 1.100.0, Python 3.12.3 |

## 🚀 From Hugging Face to the first request

Run every block in order, in one Bash session, at the repository root on **rank 0**.

**Upgrading from v0.6.0 or v0.7.x?** Keep your packs. [Rebuild and deploy the binary and library](docs/running.md#upgrading-from-v060-or-v07x) together on all four nodes, then relaunch.

**Before you start:**

- Use the same software stack on all four nodes.
- Set up noninteractive SSH from rank 0 to all four aliases, including itself. The examples use `spark-01` to `spark-04` in rank order.
- Start with empty model and pack directories for a new revision.
- Check free disk space against these planning allowances:

| Data | Node | Allow |
| :--- | :--- | ---: |
| 48 source shards | Rank 0 | 510&nbsp;GB |
| Four packs and tables | Rank 0 | 600&nbsp;GB |
| One rank's share | Each worker | 150&nbsp;GB |

### 1. Build on GB10

Install the CUDA and Rust toolchains from the table above first. Every node also needs `rsync`, `curl`, `util-linux`, `rdma-core` and `ibverbs-utils`. The host tests use Clang by default.

```bash
set -euo pipefail
umask 077
sudo apt-get update
sudo apt-get install -y build-essential clang libibverbs-dev python3-venv \
  rsync curl util-linux rdma-core ibverbs-utils
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install huggingface_hub numpy torch safetensors tokenizers
mkdir -p receipts "$HOME/ds41-run"
python3 -m pip freeze > receipts/python.txt
if [[ -e .git ]]; then git rev-parse HEAD > receipts/source-revision.txt; fi
make test-all
python3 -B scripts/test_cluster_4x.py
make cuda-check
make -B lib-cuda
cargo build --locked --release --manifest-path front/Cargo.toml
install -m 755 front/target/release/ds41-serve "$HOME/ds41-run/"
install -m 644 build/libds41_fast.so "$HOME/ds41-run/"
(cd "$HOME/ds41-run" && sha256sum ds41-serve libds41_fast.so) > receipts/runtime.sha256
```

### 2. Pin the checkpoint and pack all four ranks

The first run records the resolved Hugging Face commit, and later runs reuse it. To choose a snapshot, set `HF_REVISION` to its full commit hash first. Keep embedding weights replicated.

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp4"
if [[ -z ${HF_REVISION:-} && -s receipts/hf-revision.txt ]]; then
  HF_REVISION=$(cat receipts/hf-revision.txt)
fi
if [[ -z ${HF_REVISION:-} ]]; then
  HF_REVISION=$(python3 -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$REPO")
fi
[[ $HF_REVISION =~ ^[0-9a-f]{40}$ ]] || exit 1
printf '%s\n' "$HF_REVISION" > receipts/hf-revision.txt
hf download "$REPO" --revision "$HF_REVISION" --local-dir "$MODEL"
test "$(find "$MODEL" -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l)" -eq 48
python3 pack/pack_model_1214.py --model-dir "$MODEL" \
  --all-ranks --world-size 4 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" \
  --world-size 4 --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
du -sh "$MODEL" "$PACK"
```

### 3. Distribute and verify each rank

Rank 0 keeps the full pack. Each worker gets the shared runtime files plus its own weights, Engram tables and INT8 head. Use a fresh destination for each release.

```bash
hosts=(spark-01 spark-02 spark-03 spark-04)
for r in 0 1 2 3; do
  host=${hosts[r]}
  files=(pack_manifest.json tokenizer.json engram_manifest.json cert_int8_manifest.json
         engram_hash_meta_1214.bin "rank$r.ds41" "engram_L1_rank$r.bin" "engram_L14_rank$r.bin"
         "ds41_cert_int8_head_rank$r.bin")
  (cd "$PACK" && sha256sum "${files[@]}") > "receipts/rank$r.sha256"
  if (( r > 0 )); then
    ssh "$host" 'mkdir -p ds41-run models/ds41-pack-tp4'
    rsync -a "$HOME/ds41-run/"{ds41-serve,libds41_fast.so} "$host:ds41-run/"
    (cd "$PACK" && rsync -a "${files[@]}" "$host:models/ds41-pack-tp4/")
  fi
  ssh "$host" 'cd models/ds41-pack-tp4 && sha256sum -c -' < "receipts/rank$r.sha256"
done
```

### 4. Configure RoCE and launch

Edit `cluster.conf` when the block opens it:

| Setting | Set it to |
| :--- | :--- |
| `DS41_HOSTS` | Your SSH aliases, in rank order |
| `DS41_PEERS` | Your RoCE addresses, replacing `198.51.100.11` to `.14` |
| `DS41_VERBS` | Your RDMA device names and GID index |

The engine uses the first GID index for both devices. The memory settings, including `DS41_MIN_FREE_MIB=3072`, are already in the template.

```bash
if [[ ! -e cluster.conf ]]; then cp scripts/cluster.conf.example cluster.conf; fi
"${EDITOR:-vi}" cluster.conf
scripts/cluster_4x_start.sh --config cluster.conf --dry-run
scripts/cluster_4x_start.sh --config cluster.conf
curl -fsS http://127.0.0.1:8199/health_generate
curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":64}'
```

Rank 0 serves HTTP on `127.0.0.1:8199` only. Workers have no HTTP listener. Before benchmarking, [check the Engram attachments and effective settings](docs/running.md#what-to-check-before-measuring) on every rank.

To turn on the opt-in features, stop the cluster and add flags to the launch command:

| Flag | Enables |
| :--- | :--- |
| `--vision` | [PNG and JPEG input](docs/vision.md) |
| `--glp FILE` | [Steering](docs/glp.md) from a GGUF vector file you supply |
| `--glp-alpha A` | Steering strength, `0.0` to `8.0` |

## ✅ Qualify and measure

Run on rank 0 with profiling off and no other clients. Keep the four SSH targets so the suite can check RDMA counters, and keep raw receipts private.

```bash
rdma_hosts=$(IFS=,; echo "${hosts[*]}")
python3 tools/bench_full_suite.py --mode qualify --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/qualify.json
python3 tools/bench_c1_fixed_seed.py --out receipts/c1.json
python3 tools/bench_full_suite.py --mode full --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/full.json
```

The full suite covers C2–C64 decode, cold prefill and long-context decode. Add `--concurrencies 32,64` to limit the concurrent decode sweep to those levels.

Stop the cluster from rank 0 when finished, including after a failed benchmark:

```bash
scripts/cluster_4x_stop.sh --config cluster.conf
```

## 📚 Further reading

| Topic | Document |
| :--- | :--- |
| Operations | [docs/running.md](docs/running.md) |
| Configuration and tuning | [docs/tuning.md](docs/tuning.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Quality and verification | [docs/quality.md](docs/quality.md) |
| Native Vision | [docs/vision.md](docs/vision.md) |
| Weightless GLP steering | [docs/glp.md](docs/glp.md) |
| Switchless ring port | [docs/switchless-ring.md](docs/switchless-ring.md) |
| Golden teacher and routing traces | [tools/README.md](tools/README.md) |

## 🙏 Credits and license

See [Credits](CREDITS.md) for contributors and upstream work. The code uses the [MIT License](LICENSE). Model weights are a separate download under their upstream terms.

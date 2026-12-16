# Credits & Acknowledgments

`ds41-fast` is independently implemented from scratch in C++17, CUDA (`sm_121a`), `libibverbs`, and zero-dependency Rust for running **DeepSeek-V4.1-Flash-1214** on four NVIDIA DGX Sparks. No code was copied from other community engines; it builds on the following open weights, specifications, research papers, community insights, and benchmarking tools.

## Models, Formats & Platform

- **DeepSeek AI** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) — Creators of the DeepSeek-V4.1-Flash-1214 weights, tokenizer, official DSML tool-calling & thinking chat encoding (`encoding/encoding.py`), and architecture (CED MoE, CSA2 sparse attention, mHC, Engram N-gram lookup tables, and native DSpark multi-token prediction). Weights are downloaded by the user directly from Hugging Face and are not distributed here.
- **NVIDIA** ([DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/), [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)) — Creators of the DGX Spark (Blackwell GB10 `sm_121a`) unified-memory platform, CUDA Toolkit, ConnectX-7 RoCE networking stack, and `hyperflare-inference`, which demonstrated zero-Python Rust serving over pre-compiled GB10 CUDA engines.
- **`kimi-fast` & `kimi-sim-v2`** ([`knapcio/kimi-fast`](https://github.com/knapcio/kimi-fast)) — Prior custom GB10 engine and cycle simulator that informed `ds41-fast`'s aligned rank-pack format, Rust frontend design, unified-memory budgeting across TP ranks, direct `io_uring` slab streaming, and hardware-calibrated simulator workflow.

## DGX Spark Community & Prior Work

We are grateful to the DGX Spark builders whose open implementations, architecture notes, and published measurements pushed 4-Spark DeepSeek serving forward:

- **Andy Shu (`@blaesus`)** ([`blaesus/dsgb10`](https://github.com/blaesus/dsgb10)) — Pioneered standalone native C++/CUDA serving of DeepSeek-V4.1-Flash on 4× DGX Spark over raw ConnectX-7 RoCE, inspiring the zero-framework standalone engine direction, RoCE ring collectives, and unified-memory serving layout.
- **Patrick Moorhead (`@Picom-code`)** ([`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)) — Extended 4× DGX Spark DeepSeek serving to multi-user concurrency, 1M context, wide-step batching, copy/carryover drafting, and exact batch-invariant serving. Twelve public kernel and step timings from `pico-dgx-ds4` were also used to calibrate the offline simulator (`sim/ds41sim`).
- **MiaAI-Lab** ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) — Authored **sparkDash**, the multi-concurrency prose decode and cold prefill benchmark suite used for our `×1`–`×64` decode and `4K`–`256K` prefill numbers, and published 4× DGX Spark serving recipes and community benchmarks.
- **Christopher Owen (`@christopherowen`)** ([`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)) — Built an independent DGX Spark DeepSeek-V4.1-Flash engine and the Apache-2.0 **`dgx-spark-networking`** (`sparknet`) switchless 4-node RoCE ring library and fabric probe, which serves as the direct networking reference for our [switchless ring contributor guide](docs/switchless-ring.md).
- **Nick Harris** ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)) — Developed the **certhead** algorithm (rigorous error-bounded low-precision LM-head screening with exact BF16 rescoring of certified candidates), inspiring our 0-ULP certified INT8 / split-nibble LM-head screening (`include/ds41_cert_head_p17c.hpp`, `include/ds41_pb_cert_bv.hpp`).
- **Matt Suiche & the weightless project** ([`msuiche/weightless`](https://github.com/msuiche/weightless)) — Creators of the **GLP (GGUF Layer Projection)** steering-vector format and projective intervention specification, implemented clean-room in `include/ds41_glp.hpp` and `src/ds41_glp.cpp` (opt-in via `--glp` / `--glp-alpha` in `v0.7.0`).

## Algorithmic & Systems Foundations

- **DFlash / DSpark** ([`z-lab/dflash`](https://github.com/z-lab/dflash)) — Block-diffusion multi-token speculative drafting behind DeepSeek-V4.1-Flash's native DSpark draft head.
- **SpecInfer (Miao et al.)** — Tree-attention speculative decoding and distribution-preserving residual rejection sampling (`TVD = 0.0` relative to the target model).
- **Philox4x32-10 (Salmon et al., SC11)** — Counter-based parallel PRNG used for bit-identical FP64 Gumbel-Max verification across solo and batched decode (`include/ds41_sampler.hpp`, `include/ds41_dspark_gumbel_1ag.hpp`).
- **RadixAttention (SGLang)** — Prefix-tree KV sharing design studied in standalone `include/ds41_kv_database.hpp` (prefix parking is `DS41_PREFIX_PARK=0` in the `v0.6.0` configuration).
- **Suffix Automaton (SAM) & Corpus Suffix Trees** — Exact prompt and context n-gram draft augmentation (`include/ds41_stochastic_sam.hpp`, `include/ds41_corpus_suffix_p28b.hpp`).
- **Directional ablation (Arditi et al.)** — Inference-time residual-stream direction projection implemented in `src/ds41_glp.cpp` (opt-in via `--glp` / `--glp-alpha` in `v0.7.0`).

## Benchmarking, Evaluation & Runtime Stack

- **[`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)** — Multi-concurrency decode (`×1`–`×64`) and cold prefill (`4K`–`256K`) benchmark suite.
- **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** — Paired OpenAI-compatible inference speed benchmark (`quick` 30 prompts × 3 seeds across 6 categories, plus `longctx` 16K and 64K).
- **[`kindlingai/realmark`](https://github.com/kindlingai/realmark)** (Kindling AI) — Multi-turn agentic tool-calling and reasoning evaluation harness (`RealMark` quick).
- **Linux `rdma-core` (`libibverbs`) & Rust `std`** — Raw ConnectX-7 RoCEv2 RDMA transport and zero-external-crate Rust HTTP/SSE server (`front/src/`).

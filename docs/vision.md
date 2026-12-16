# Native Vision (`--vision`)

`ds41-fast` v0.7.0 adds opt-in image input for DeepSeek-V4.1-Flash-1214. It runs the model's own 32-layer BF16 ViT and 3×3 aligner in CUDA, with learned span delimiters, MoE `bias_vl` routing and Engram image-boundary masking.

**Upgrading from v0.6.0 needs no repacking.** Existing `rank0.ds41`..`rank3.ds41` packs already contain every tensor Vision needs.

Vision is **off by default**, and text-only deployments pay nothing for it:

- `0 B` extra VRAM and `0` extra kernels
- `libcublas` is never loaded (it loads through `dlopen` only with `--vision`)
- Image requests get HTTP `400` before base64 decoding

## Live 4-Spark Verification

| Check | Result |
| :--- | :--- |
| Extra weight RAM (266 tensors, zero-copy) | **0.00&nbsp;MiB** |
| Encoder workspace, reserved at startup | **211.30&nbsp;MiB** |
| Free RAM per node with Vision on | **5.27–6.37&nbsp;GiB** |
| OpenAI PNG, OCR and shapes | **PASS** |
| Anthropic JPEG | **PASS** in 0.74&nbsp;s |
| 9.5K-token context with a late PNG | **PASS** in 2.03&nbsp;s |
| Text-only requests with `--vision` on | **0-ULP** match vs stock |
| ConnectX-7 `packet_seq_err` | **16/16** counters at `delta=0` |

## Enable Vision

Use the launcher, which passes the flag to all four ranks:

```bash
scripts/cluster_4x_start.sh --config cluster.conf --vision
```

If you run `ds41-serve` directly, pass `--vision` on **all four ranks**:

```bash
ds41-serve --lib libds41_fast.so --rank 0 --world-size 4 --pack rank0.ds41 --vision ...
```

At startup:

- **Rank 0** binds the 266 BF16 vision tensors (`vision.*`, `aligner.*`, `image_start/newline/end`) directly from the loaded `rank0.ds41`. It reserves the encoder workspace before the Engram cache is sized.
- **All ranks** check that `layers.*.ffn.gate.bias_vl` is present on all 40 layers and agree on `(vision_enabled, has_bias_vl)`. Any mismatch stops the launch.

### External vision pack

You only need this if your pack had its vision tensors stripped. Rank 0 can load them from a separate file:

```bash
scripts/cluster_4x_start.sh --config cluster.conf --vision-pack ~/models/ds41-pack-tp4/vision_1214.ds41
```

- `--vision-pack` implies `--vision`. Without it, the engine falls back to `<pack_dir>/vision_1214.ds41` when the main pack has no vision tensors.
- The file's `checkpoint_sha256` must match the loaded model pack.
- Synthetic packs are rejected unless `DS41_ALLOW_SYNTHETIC_VISION_PACK=1` is set for unit tests.

## Send an Image

Images must be inline base64 PNG or JPEG. Remote and file URLs are rejected to prevent SSRF.

**OpenAI** `/v1/chat/completions`:

```json
{
  "type": "image_url",
  "image_url": { "url": "data:image/png;base64,..." }
}
```

**Anthropic** `/v1/messages` and `/v1/messages/count_tokens`:

```json
{
  "type": "image",
  "source": { "type": "base64", "media_type": "image/jpeg", "data": "..." }
}
```

Resizing uses a pure-Rust version of PIL's separable antialiased bicubic algorithm, equivalent to `PIL.ImageOps.pad(..., method=Image.Resampling.BICUBIC, color=(127, 127, 127))`. Output stays within 1 LSB of PIL (`91.69 dB` PSNR).

## Guardrails & Limits

| Limit | Value | Enforced by |
| :--- | ---: | :--- |
| Images per request | `16` | Frontend + engine |
| Input image size | `32 MP`, max side `16,384` | Frontend (`192 MiB` decoder budget) |
| Tokens per image span | `1,024` | Grid planner + engine |
| Image tokens per request | `4,096` | Frontend + engine |
| ViT grid side | `3,072` (max `16,384` patches) | Frontend + engine |
| Concurrent image decodes | `2` | Frontend, held through decode and resize |
| Outstanding vision buffers | `256 MiB` total | Frontend + engine |
| Free RAM needed to admit an image | `min_free_ram_mib + 4 × slab + 64 MiB` | Checked before encoding |

Requests with images are never parked in the prefix cache, so image embeddings cannot leak into text-only prefixes.

See the [architecture spec](vision_1214_spec.md) for tensor shapes and encoder math, and [quality.md](quality.md#3-opt-in-feature-contracts-v070) for the verification contract.

# v0.2.12 — ERNIE-5.5 memory savings: AITER and table-free RoPE

ERNIE no longer loads AITER through the flash-attention import by default and skips the Qwen-only HC overlay. The original investigation estimated 300–400 MiB of host RAM savings from avoiding AITER; it did not measure AITER alone in a matched serving run. AITER remains in the shared image.

Separately, at 1,048,576 context, the ERNIE target and DSpark draft no longer need about 640 MiB of position-indexed sine/cosine tables. Two shared 256-byte frequency vectors replace those tables. This is table storage avoided, not a claim of 640 MiB more available host RAM for every workload.

The native gfx1151 attention and FlashIndexer paths compute the rotary phase in FP64 and use hardware FP32 sine and cosine. There is no extra BF16 rounding in the indexer. The result is not bitwise equivalent to the old lookup tables; `-e ERNIE_TABLE_FREE_ROPE=0` selects the table-backed path for comparison.

The 1M NVFP4 profile served chunked prefill and streamed chat with FlashIndexer and DSpark-5. This was not a full million-token prompt or a new quality or speed benchmark. No checkpoint, quantization, tokenizer, or Qwen kernel update is required; Qwen was not re-benchmarked for this release.

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:9969a126168d1a01a210b2dce6842184714a21fe161a6383a97fb73897faaaf6
```

Version alias: `ghcr.io/hawgauto/vllm-htr:v0.2.12`. For source builds, run `docker build -f htr_runtime/Dockerfile.v0.2.12 -t vllm-htr:local .` from the repository root. The [payload manifest](payload.json) identifies the files in the published image.

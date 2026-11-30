# vLLM HTR v0.2.10 — Zero-Config ERNIE-5.5 Auto-Defaults

- **Container image:** `ghcr.io/hawgauto/vllm-htr@sha256:de9dffb6b3640c7b15a8dde6203006525fe71b0f456668e13de3857706503363`
- **Version alias:** `ghcr.io/hawgauto/vllm-htr:v0.2.10`
- **Target hardware:** AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GB unified LPDDR5X)
- **Scope:** Zero-config ERNIE-5.5 auto-defaults layered on `v0.2.9` (`+2.27 GiB` unified-memory reclamation & `3.1x` faster cold boot). Strictly gated to ERNIE-5.5 (`Qwen3.8` untouched); explicit user flags and env vars always take precedence.

## What's New in v0.2.10

When serving an ERNIE-5.5-Flash-HTR checkpoint, `vllm-htr` now automatically configures the optimal Strix Halo settings out of the box (no manual `--hf-overrides`, `-cc.*`, or `-e` boilerplate required):

1. **Auto-Enable FlashIndexer `H=8`:** Automatically sets `enable_flashindexer: true` whenever `<model_dir>/flashindexer/*.safetensors` is present (override with `--hf-overrides '{"enable_flashindexer": false}'`).
2. **Auto `-cc.mode=none` (`CompilationMode.NONE`):** Disables `torch.compile` by default on ERNIE-5.5 since all 686 hot-path kernels are native Wave32 HIP `.so` binaries (override with `-cc.mode=...`).
3. **Auto Right-Sized `cudagraph_capture_sizes`:** Automatically matches HIP graph capture sizes to `(max_num_seqs, speculative_config)` when unset (override with `-cc.cudagraph_capture_sizes=...` or `--enforce-eager`):
   - `mns=1, dspark5` -> `[1, 5, 6]`
   - `mns=2, dspark5` -> `[1, 2, 5, 6, 12]`
   - `mns=1, adaptive dspark7` -> `[1, 2, 3, 4, 5, 6, 7, 8]`
   - `target-only` -> powers of 2 up to `max_num_seqs`
4. **Baked Strix Halo Runtime Env Defaults** (all overridable via `-e`):
   - `PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.6"`
   - `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`
   - `ERNIE_DSPARK_DRAFT_FILTER=1`
   - `ERNIE_FLASHINDEXER_DECODE=1`
   - `VLLM_ENABLE_V1_MULTIPROCESSING=0` (from `v0.2.9`; opt out via `-e VLLM_ENABLE_V1_MULTIPROCESSING=1`)
   - Set `-e ERNIE55_AUTO_DEFAULTS=0` to disable all automatic ERNIE-5.5 arg defaults.

## Minimal Launch Example (1M NVFP4 + DSpark-5)

```bash
docker run -d --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt seccomp=unconfined --memory=117g --memory-swap=117g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/ERNIE-5.5-Flash-Preview-HTR:/model:ro \
  -v /path/to/workspace:/workspace \
  ghcr.io/hawgauto/vllm-htr:v0.2.10 /model \
  --host 0.0.0.0 --port 8000 --trust-remote-code \
  --max-model-len 1048576 --kv-cache-dtype nvfp4_ds_mla \
  --kv-cache-memory-bytes 4026531840 --max-num-batched-tokens 2048 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser ernie55 --reasoning-parser ernie55 \
  --speculative-config '{"method":"dspark","model":"/model/draft","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'
```

## Verification
- **Bare-flags live `1M NVFP4` boot** (zero `-e`, zero `--hf-overrides`, zero `-cc.*`): logged `ERNIE55_AUTO_DEFAULTS {"cc_mode": 0, "cudagraph_capture_sizes": [1, 5, 6], "enable_flashindexer": true}`, loaded FlashIndexer `H=8` (`topk=8/64`), `1,069,855` KV tokens (`1.02x` @ 1M), `0.16 GiB` HIP graphs in `2 s`, `/health 200 OK`, `/v1/chat/completions 200 OK`.
- **Unit & isolation suite:** 5/5 auto-default / override-respect / non-ERNIE (Qwen3.8) isolation tests PASS + `23/23` existing GDN/MTP/packaging CPU tests PASS + `verify_installation()` PASS.

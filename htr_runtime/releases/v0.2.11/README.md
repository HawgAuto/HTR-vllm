# vLLM HTR v0.2.11 — Deep Unified-Memory Lean Pass & 0.5% Idle CPU

- **Immutable image:** `ghcr.io/hawgauto/vllm-htr@sha256:4b4b47ab7fbc9b8210ef6a525805c7e4c3601c88b729d28cb5ea37eb7faf8a7c`
- **Tag alias:** `ghcr.io/hawgauto/vllm-htr:v0.2.11`
- **Built on:** `v0.2.10` (preserves all ERNIE-5.5 auto-defaults, `v0.2.9` single-process `AsyncInprocClient`, `v0.2.8` 686 Wave32 HIP kernels, and `v0.2.7` Qwen3.8 stack intact)

## What's new

1. **Baked `ENV ROCPROFILER_REGISTER_ENABLED=0` (`~100% -> 0.50%` idle CPU):**
   - Stops the ROCm profiler registration background thread from continuously polling for events when no requests are active, cutting container idle CPU from ~100% of one core to **0.50% of one core** (verified over 10 idle seconds post-inference).
   - Override with `-e ROCPROFILER_REGISTER_ENABLED=1` whenever you want ROCprofiler tracing.
2. **Baked `ENV MALLOC_ARENA_MAX=2`:**
   - Caps glibc per-thread malloc arenas so Python/vLLM/ROCm thread pools no longer hold multiple fragmented 64 MiB `[anon]` arenas.
3. **Shared HCA `_compress_scratch` (`vllm/models/deepseek_v4/compressor.py`, `-144 MiB` DRM GTT):**
   - All 37 HCA layers execute sequentially and now share a single `4.0 MiB` FP32 scratch buffer instead of allocating 37 separate `4.0 MiB` buffers (`148 MiB -> 4 MiB`), also collapsing allocator segment fragmentation.
4. **ERNIE-5.5 Quark overlay gating (`htr_native_policy.py` + `htr/vllm_plugin.py`):**
   - Automatically sets `HTR_SKIP_QUARK_OVERLAY=1` for non-Qwen (`ERNIE-5.5`) models; `Qwen3.8` (`qwen4_exp` / `Qwen4Exp*`) is 100% untouched. Override with `-e HTR_SKIP_QUARK_OVERLAY=0`.
5. **Post-load memory hygiene (`vllm_ernie_htr/model.py`):**
   - Releases the 65K-entry `hf_config.quantization_config["modules"]` metadata dictionary after weights load, runs `gc.collect()` + `libc.malloc_trim(0)` + `torch.cuda.empty_cache()`.

## Verified live `1M NVFP4` A/B on Strix Halo 128 GB (`ERNIE-5.5` + DSpark-5 + FlashIndexer, `4 GiB` KV)

| Metric | `v0.2.8` | `v0.2.9 / v0.2.10` | **`v0.2.11`** | Total delta vs `v0.2.8` |
|---|---:|---:|---:|---:|
| **Host `available` RAM (idle)** | `1.65 GiB` | `3.76 GiB` | **`4.22 GiB`** | **`+2.57 GiB` (`2.56×`)** |
| **Host `available` RAM (post-5.8K prefill)** | `0.94 GiB` | `3.21 GiB` | **`3.45 GiB`** | **`+2.51 GiB` (`3.67×`)** |
| **Idle DRM total (`GTT + VRAM`)** | `114.85 GiB` | `114.48 GiB` | **`113.63 GiB`** | **`-1.22 GiB`** |
| **Container CPU `Private_Dirty`** | `3.85 GiB` | `2.24 GiB` | **`2.10 GiB`** | **`-1.75 GiB` (`-45%`)** |
| **Idle CPU (10s post-inference)** | `~100%` of 1 core | `~100%` of 1 core | **`0.50%` of 1 core** | **`-99.5%` idle CPU** |
| **Short greedy (`160 tok`)** | `43.7 tok/s` | `44.5 tok/s` | **`43.9 tok/s`** | Parity |
| **5,818-tok chunked prefill + needle** | `12.49 s` | `12.50 s` | **`12.47 s`** | Parity (exact Record 142) |
| **SSE streaming TTFT** | `0.38 s` | `0.379 s` | **`0.380 s`** | Parity |

All `23/23` GDN/MTP/packaging CPU tests, `3/3` Qwen3.8/ERNIE-5.5 plugin & Quark isolation tests, and `htr_native_policy.verify_installation()` pass.

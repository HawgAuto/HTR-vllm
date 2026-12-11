> [!WARNING]
> **DEPRECATED.** This repository is no longer actively developed.
> ERNIE-5.5 serving on Strix Halo has moved to **[HawgAuto/HTR-Loom-Serve](https://github.com/HawgAuto/HTR-Loom-Serve)**, a native C++ server (no Docker/PyTorch) with faster prefill, about 4x faster boot and lower RAM use.
> Note: HTR-Loom-Serve's decode at B=4/B=8 is currently still slower than this vLLM fork, so this code remains here for reference and for decode-heavy batch workloads.

# vLLM HTR — v0.3.2

Unified zero-overlay native HTR serving for **AMD Strix Halo / `gfx1151` (Radeon 8060S, 128 GB unified memory)**, serving both **[ERNIE-5.5-Flash-Preview-HTR v3](https://huggingface.co/hstolte/ERNIE-5.5-Flash-Preview-HTR)** (`558.4 GiB -> 101.87 GiB` + `5.14 GiB` K2 DSpark `draft/`) and **[Qwen3.8-Flash-Next-HTR](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR)** — paired with **[HTR v0.3.0](https://github.com/HawgAuto/HTR/releases/tag/v0.3.0)**.

[v0.3.2 release notes](htr_runtime/releases/v0.3.2/README.md) · [v0.3.1 ERNIE speed notes](htr_runtime/releases/v0.3.1/README.md) · [v0.3.0 release notes](htr_runtime/releases/v0.3.0/README.md) · [Serving guide](htr_runtime/docs/optimized-serving.md) · [Release history](RELEASES.md)

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:726a2b2618141c3986a29a2aef589cffee8221905ede6f6c4fe805d4ac3b99a6
```

Version aliases: `ghcr.io/hawgauto/vllm-htr:v0.3.2`, `ghcr.io/hawgauto/vllm-htr:latest`.

## What's new in v0.3.2

Hotfix release over `v0.3.1` restoring strict zero-overlay parity and `PIECEWISE` CUDA graph capture for **Qwen3.8-Flash-Next-HTR** while preserving the entire **ERNIE-5.5-Flash-Preview-HTR** `v0.3.1` stack byte-for-byte:

- **Reconciled all Qwen3.8 zero-overlay manifests & SHA guards (fixes #17):** Reconciled `grouped-bindings.json` (18/18, `binding_sha256=ccd65d079d1e421d...`), `ops/qsa.py` `_HTR_QSA_CE_SHA256`, both copies of `htr_qsa.py` `QSA_OPS_SHA256`, `quantized-kv-bindings.json` (5/5), `native-policy-bindings.json` + `NATIVE-POLICY-REVISION`, base manifest, and `installed-files.json`.
- **Hardened `htr_moe_router_fused.so` for `PIECEWISE` CUDA graph capture:** Fixed an out-of-bounds `topk_ids = 512` emission when `PIECEWISE` dummy capture feeds uninitialized/NaN activations (which tripped `htr_moe_serve/plugin.py`'s `< 512` device assertion). Verified 100% bit-exact vs `v0.3.1` across 32 finite cases, 0 OOB/NaN across 28 non-finite cases, and identical `gfx1151` ISA metrics (`V=71/91/55/55`, `w=32`, `0` spills, `0` `v_div_*`, `0` scratch).
- **Permanent in-build zero-overlay parity gate:** Extended `htr_runtime/tests/installed/test_release_bindings.py` to enforce every binding and hardcoded SHA check with `HTR_ALLOW_OVERLAY` unset during `docker build`. Verified live on `hawg` with the documented Qwen3.8 128k `int8_per_token_head` profile (zero custom flags).

Full details: [v0.3.2 Release Notes](htr_runtime/releases/v0.3.2/README.md) · [GitHub Release `htr-v0.3.2`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.3.2).

---

## Preserved v0.3.1 baseline (ERNIE-5.5 Speed Optimization & Probabilistic Sampling Fix)

Apples-to-apples zero-overlay `v0.3.0 -> v0.3.1` on `hawg` (128 GB Strix Halo, `nvfp4_ds_mla`, FlashIndexer `H=8`, DSpark-5 probabilistic, `max-num-seqs=4`, `mbt=2048` / `1M` + `mbt=4096` / `128K`):

| Workload | `v0.3.0` (`mbt=2048`) | **`v0.3.1+` (`mbt=2048`)** | **`v0.3.1+` (`mbt=4096`, `128K`)** | Gain vs `v0.3.0` |
|---|---:|---:|---:|---:|
| **Cold Prefill 8K / 16K / 32K** | `583.9 / 538.3 / 560.0 tok/s` | **`599.0 / 588.0 / 568.9 tok/s`** | **`619.8 / 617.5 / 605.8 tok/s`** | **`+1.6%` to `+14.7%`** (3/3 needle PASS) |
| **B=1 `baidu_math` / `baidu_prose`** | `33.42 / 17.36 tok/s` | **`39.58 / 27.85 tok/s`** | — | **`+18.4%` / `+60.4%`** |
| **B=1 `top_k=40` (no penalties, fixes #16)** | `10.39 tok/s` (`acc=1.00`) | **`30.71 tok/s`** (`acc=2.75`) | — | **`+195.6%` (`2.96x`)** |
| **B=2 `greedy` / `baidu` (auto Dynamic SD `k=3`)** | `38.99 / 25.77 tok/s` | **`44.22 / 42.23 tok/s`** | — | **`+13.4%` / `+63.9%`** |
| **B=4 `greedy` / `baidu` (auto Dynamic SD `k=2`)** | `29.44 / 40.45 tok/s` | **`50.63 / 52.33 tok/s`** | — | **`+72.0%` / `+29.4%`** |
| **Multi-turn 6K** (4 turns, prefix-cached) | `34.75 s` | **`30.66 s`** | — | **`-11.8%` wall** |

- **5 upgraded `gfx1151` Wave32 native libraries:** Adaptive dual-bucket `hpf5_ernie.so`, `bs=256` NVFP4 DSA `v28` WMMA (`ernie_dsa_attn.so`), zero-JIT `prepare_dflash_inputs_hip` (fixes #16) + MALL-resident INT4 DSpark Markov (`29.0 MB`) + `T=12..24` absorb/UV (`ernie_fast_ops.so`), `M=17..24` K=5 GEMV (`ernie_k5_sp_prefill.so`), and exact `top_p`-only sparse rejection `v31` (`htr_spec_sample.so`, `0` SGPR spills).
- **Runtime upgrades:** Auto concurrency-aware Dynamic SD (`k=5/3/2` for `B=1/2/3+`), debounced `5.0s` idle cache trim (`HTR_IDLE_TRIM_DELAY_S=5.0`), and `OMP_NUM_THREADS=1`.

Full details: [v0.3.1 Release Notes](htr_runtime/releases/v0.3.1/README.md) · [ERNIE55-MANIFEST.json](htr_runtime/ERNIE55-MANIFEST.json) · [GitHub Release `htr-v0.3.1`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.3.1).

---

## Preserved v0.3.0 baseline

### 1. Qwen3.8-Flash-Next-HTR — Wave 1–9 RDNA 3.5 Overhaul (`-2.57 GiB` GTT, `+8–13%` Prefill, `+4–31%` Decode)
Verified E2E Gate #9 (`1M int8_per_token_head KV + MTP-3 + mbt=4096, AITER=0, 4/4 needles PASS`):
- **Unified-Memory GTT (idle / post-107K):** `84.98 / 84.98 GiB` -> **`82.72 / 82.41 GiB`** (**`-2.27 / -2.57 GiB`**, `32.9 GiB` host RAM free) via table-free RoPE (`HTR_ROPE_TABLE_FREE=1`), `spad_dn=0` fast arena (`htr_fast_arena_v30`), Direct GDN V-view (`-1.8 GB/chunk` copy), deferred GDN commit, and global `VLLM_ROCM_USE_AITER=0`.
- **Prefill (`20K` / `52K` / `107K`):** `992–1,062` -> **`1,080–1,121 tok/s`** (**`+8.1%` to `+13.0%`**) via XOR-swizzled `qsa_tau_v5_kv8_i8` (`-60.5 ms/12L`, `1.294x`), 3-bucket persistent `hpf5_v2_moe_prefill` (`-32 to -67 ms/48L`), fused QSA `o_proj` `sigmoid_mul_linear` (`1.52x` @ `T=4096`), and upgraded GDN/QSA/HC AOT Wave32 kernels (`0` spills, `0` scratch, `0` `v_div`).
- **Decode & Multi-seq (`c=1` / `c=4`):** Greedy `48.69 -> 51.12`, 20K `63.20 -> 66.48`, **52K `50.08 -> 60.37` (`+20.5%`)**, **107K `47.49 -> 62.00 tok/s` (`+30.6%`)**; `c=4x6.2K` wall **`-8.0%`** (`29.32 -> 26.99 s`); pure `c=4` decode **`106.95 sum_dc / 92.62 agg_wall tok/s`**.

### 2. ERNIE-5.5-Flash-Preview-HTR v3 — Baidu Published Defaults & Lean 1M NVFP4
- **Preserves `v0.2.13` `1M NVFP4` footprint:** **`111.83 GiB` GTT** (`-4.78 GiB` total footprint vs `v0.2.8`, `5.8 GiB` host RAM free, `0.50%` idle CPU, 100% table-free RoPE, all 8 ERNIE Wave32 `.so` / `686` kernels intact).
- **Baidu published sampling defaults:** `htr_runtime/serve_ernie55.sh` drops the `v1` `--override-generation-config` loop-prevention profile and runs `ERNIE-5.5 v3` natively on Baidu's `generation_config.json` (`temperature=1.0`, `top_p=0.95`, `do_sample=true`) at `1M NVFP4` by default.
- **Live `v3` DSpark-5 verified:** `34.44 tok/s` aggregate decode (`3.08` tok/step) with `draft/` (`5.14 GiB` K2) at `111.87 GiB` idle GTT on `1M NVFP4`.

Full details: [v0.3.0 Release Notes](htr_runtime/releases/v0.3.0/README.md) · [GitHub Release `htr-v0.3.0`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.3.0).

---

## Preserved v0.2.13 baseline

- **1M NVFP4 GTT (`ERNIE-5.5`):** `114.68 GiB` (`v0.2.8`) -> `111.83 GiB` (`-4.78 GiB` total container footprint, `6.2x` post-prefill host RAM headroom, `0.50%` idle CPU, table-free RoPE, right-sized decode/c128a/block-table buffers, weight-segment compaction, idle-only cache trim, baked `GLIBC_TUNABLES`). Full notes: [v0.2.13 README](htr_runtime/releases/v0.2.13/README.md).

---

## Preserved v0.2.11 baseline

### Deep Unified-Memory Lean Pass (`+2.57 GiB` Total Headroom vs `v0.2.8`) & `0.50%` Idle CPU
- **Baked `ENV ROCPROFILER_REGISTER_ENABLED=0`:** Eliminates the ROCm idle profiler polling thread — container idle CPU drops from **`~100%` of 1 core to `0.50%` of 1 core** (override with `-e ROCPROFILER_REGISTER_ENABLED=1` for ROCprofiler tracing).
- **Baked `ENV MALLOC_ARENA_MAX=2` + post-load hygiene (`model.py`):** Caps glibc malloc arena bloat, frees the 65K-entry `quantization_config["modules"]` dict post-load, and runs `gc.collect()` + `malloc_trim(0)` + `torch.cuda.empty_cache()` (`Private_Dirty` down to **`2.10 GiB`**, `-45%` vs `v0.2.8`).
- **Shared HCA `_compress_scratch` (`compressor.py`, `-144 MiB` DRM GTT) + ERNIE-5.5 Quark overlay gating:** All 37 sequential HCA layers share one `4 MiB` scratch buffer (`113.63 GiB` total DRM idle at `1M NVFP4`, **`4.22 GiB` idle / `3.45 GiB` post-5.8K prefill** host `available` RAM — **`3.67×` headroom** over `v0.2.8`). Qwen3.8 stack 100% untouched.

Full manifests & notes: [v0.2.11 README](htr_runtime/releases/v0.2.11/README.md) · [V0211-LEAN-MANIFEST.json](htr_runtime/V0211-LEAN-MANIFEST.json) · [GitHub Release `htr-v0.2.11`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.11).

---

## Preserved v0.2.10 baseline

### Zero-Config ERNIE-5.5 Auto-Defaults (on top of v0.2.9's +2.27 GiB Reclamation)
- **Zero boilerplate for ERNIE-5.5:** Automatically enables **FlashIndexer `H=8`** when `<model>/flashindexer/` exists, sets **`-cc.mode=none`**, right-sizes **`cudagraph_capture_sizes`** to `(max_num_seqs, dspark)` (`[1,5,6]`, `[1,2,5,6,12]`, `[1..8]`), and bakes Strix Halo env defaults (`PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.6`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, `ERNIE_DSPARK_DRAFT_FILTER=1`, `ERNIE_FLASHINDEXER_DECODE=1`). Explicit user flags always win; strictly isolated from Qwen3.8.

Full manifests & notes: [v0.2.10 README](htr_runtime/releases/v0.2.10/README.md) · [V0210-DEFAULTS-MANIFEST.json](htr_runtime/V0210-DEFAULTS-MANIFEST.json) · [GitHub Release `htr-v0.2.10`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.10).

---

## Preserved v0.2.9 baseline

### +2.27 GiB Unified-Memory Reclamation & 3.1x Faster Cold Boot (Strix Halo 128 GB)
- **Default single-process `AsyncInprocClient` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`):** Runs `EngineCore` on a dedicated thread inside `APIServer` for single-GPU (`DP=1`, `client_count=1`) serving — removing the duplicate `~1.32 GiB` Python/Torch/ROCm/vLLM/Aiter process and ZMQ IPC. Pass `-e VLLM_ENABLE_V1_MULTIPROCESSING=1` to opt out back to multi-process `AsyncMPClient`.
- **Single-lock tokenizer & lazy `.pth` hooks:** Eliminates `TokenizerPool`'s `4x` `copy.deepcopy()` clones of 201K-vocab tokenizers (`-130 to -300 MiB`) and defers GDN/MTP pin imports until `triton_heuristics` loads (`resource_tracker` `451 -> 9.3 MiB`).
- **GPU scratch & RoPE trim (`-381 MiB` DRM GTT):** Unifies HPF5/wo_a/indexer prefill scratch in `WorkspaceManager`, right-sizes decode & split-KV scratch, and fixes DSpark-to-DSA RoPE deduplication.
- **Verified live `1M NVFP4` A/B (`ERNIE-5.5` + DSpark-5 + FlashIndexer):** Post-prefill host `available` RAM **`0.94 -> 3.21 GiB` (`+2.27 GiB`, `3.4x` headroom)**, idle `available` **`1.65 -> 3.76 GiB`**, cold boot **`270 s -> 88 s` (`3.1x`)**, full greedy/chunked-prefill/SSE-streaming parity, `23/23` unit tests PASS.

Full manifests & notes: [v0.2.9 README](htr_runtime/releases/v0.2.9/README.md) · [V029-MEMTRIM-MANIFEST.json](htr_runtime/V029-MEMTRIM-MANIFEST.json) · [GitHub Release `htr-v0.2.9`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.9).

---

## Preserved v0.2.8 baseline

### ERNIE-5.5-Flash-Preview-HTR — 2.1× Roofline Prefill, FlashIndexer H=8 & Built-in Parsers
- **686 native `gfx1151` Wave32 HIP kernels** across 8 `.so` libraries (`0` VGPR spills, `0` SGPR spills, `0` integer divOps, `0` scratchOps), strictly auto-gated from Qwen3.8 (`_serving_ernie5`).
- **2.1× faster cold prefill (`0.00 GiB` extra VRAM):**
  - 3-barrier separate-LDS 2-WG/WGP HCA prefill (`96.5%` of 85W Strix Halo BF16 WMMA peak), 2-WG/WGP DSA FP8/NVFP4 prefill, fused split-plane K=5 & `wo_a`+VHA WMMA prefill, `hpf5_ernie` MoE prefill, skip redundant mixed-precision KV block zeroing, and `1.24–1.33×` bit-identical `H=64` shared-K indexer score fallback (credit `@boxwrench`, #13).
  - **FlashIndexer `H=8`** (`--hf-overrides '{"enable_flashindexer": true}'`) cuts indexer prefill ~`7×` (`4.77 ms` @ 16K).
- **Faster decode & filtered DSpark-5 speculation:** Zero-in-loop-barrier `1r4w`/`2r2w` BF16 GEMV (`1.32–2.14×`), LDS-only barriers & GL2-cached partials in `htr_wo_a_ernie` / `htr_moe_ernie`, plus exact `top_k` & full-vocab `logsumexp` `top_p`-only filtered DSpark drafting (`htr_spec_sample.so`).
- **Built-in `ernie55` & `ernie5` parsers + launcher fixes (#14, #11):** Both `ernie55` and `ernie5` reasoning/tool-call parsers registered at import time (no `--reasoning-parser-plugin` needed) and enabled by default in `htr_runtime/serve_ernie55.sh`, plus automatic numeric host `render` GID detection. *(Note: vLLM `0.29.x` exposes parsed thinking text on `message.reasoning` / `delta.reasoning`, not `reasoning_content`.)*

### Verified Zero-Overlay E2E Gate — v0.2.8 (`gfx1151`, AMD Strix Halo 128 GB)

| ERNIE-5.5 Benchmark (`nvfp4_ds_mla`, FlashIndexer + DSpark-5, `mbt=4096`) | `v0.2.7` | **`v0.2.8` Zero-Overlay** | Result |
|---|---:|---:|---|
| **Cold Prefill 8K** | `328.4 tok/s` | **`669.0 tok/s`** (`12.00 s`) | **2.04×** · Needle PASS |
| **Cold Prefill 16K** | `319.1 tok/s` | **`666.2 tok/s`** (`24.24 s`) | **2.09×** · Needle PASS |
| **Cold Prefill 32K** | `308.6 tok/s` | **`658.4 tok/s`** (`49.19 s`) | **2.13×** · Needle PASS |
| **B=1 `code` / `primes` (`tk40/tp95`)** | — | **`61.41` / `60.78 tok/s`** dec | `acc = 5.35 / 5.27` |
| **B=1 `prose` / `code (top_p-only)`** | — | **`31.44` / `31.31 tok/s`** dec | `acc = 2.75 / 2.84` |
| **B=2 Concurrent (`T=12`)** | — | **`42.83 tok/s`** agg (`21.42/user`) | `acc = 3.13`, `0` restarts |
| **`ernie55` Reasoning Parser (blocking & streaming)** | unparsed by default | **PASS** | `content == "OK"`, `reasoning` separated |

Full manifests & notes: [v0.2.8 README](htr_runtime/releases/v0.2.8/README.md) · [V028-NATIVE-MANIFEST.json](htr_runtime/V028-NATIVE-MANIFEST.json) · [ERNIE55-MANIFEST.json](htr_runtime/ERNIE55-MANIFEST.json) · [GitHub Release `htr-v0.2.8`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.8).

---

## Preserved v0.2.7 baseline (Qwen3.8 + ERNIE-5.5 1M/2M KV)


### Unified ERNIE-5.5-Flash-Preview-HTR (280B MoE) + DSpark-5 on 128 GB Strix Halo
- **472 native `gfx1151` Wave32 HIP kernels** across 8 `.so` libraries (`0` VGPR spills, `0` SGPR spills, `0` integer divOps), strictly auto-gated from Qwen3.8 (`_serving_ernie5`).
- **Native Wave32 HIP quantized KV caches:**
  - **1M Pure FP8 (`--kv-cache-dtype fp8`, `5.40 GiB` KV):** **`1,058,592` GPU KV tokens (`1.01×` at 1M)**, `57.6 tok/s` primes, `31.7 tok/s` code, 8K Needle-in-a-Haystack **PASS** (`30.3 s`), DSpark-5 `3.74` mean accept, `2.1 GiB` host RAM free (`cos = 0.99966` vs BF16).
  - **2M+ NVFP4 Pool (`--kv-cache-dtype nvfp4_ds_mla` + MXFP4 Indexer, `6.55 GiB` KV, `--max-num-seqs 2`):** **`2,118,842` GPU KV tokens (`2.02×` concurrency at 1M)**, `37.6–39.5 tok/s` 2-way parallel, `43.5 tok/s` single, 8K Needle-in-a-Haystack **PASS** (`27.5 s`), DSpark-5 `3.63` mean accept (`cos = 0.99550` DSA / `0.99946` MXFP4 Indexer, **1.66× faster** indexer decode).
  - **1M NVFP4 Comfort (`3.40 GiB` KV):** **`1,099,854` tokens (`1.05×` at 1M)**, `59.2 tok/s` primes, `37.1 tok/s` code, ~4 GiB free host RAM.
- **Long-context allocator & workspace fixes:** Eliminated a `4,096 MiB` upstream `_max_decode_logits_rows` workspace blowup (`4,096 → 132 MiB`), fixed `SlidingWindowSpec` KV anchor inflation (`293 → 158 KiB/block`), added per-shard `POSIX_FADV_DONTNEED` streaming weight load, added `empty_cache()` after `profile_run()` in the `--kv-cache-memory-bytes` path, and bitwise-exact `cos_sin_cache` sharing.

### Qwen3.8-Flash-Next-HTR — Fast Boot & Decode Upgrades
- **2.32× faster cold empty-workspace boot:** `388.2 s → 167.3 s` (**−221 s**), warm BF16 boot **1.24× faster** (`114.7 s → 92.6 s`), and KV8 config-change boot **1.52× faster** (`309.8 s → 204.3 s`).
- **Faster decode across BF16 and INT8 KV (`int8_per_token_head`, MTP-3):** KV8 greedy `c=1` **`45.16 → 48.45 tok/s` (+7.3%)**, KV8 13K warm decode **`44.55 → 54.15 tok/s` (+21.5%)**, 13K cold prefill **`14.30 → 12.08 s` (1.18×)**, BF16 `c=4` stochastic **`63.15 / 95.48 → 69.96 / 107.49 tok/s` (+10.8% / +12.6%)**, **`0`** mid-inference Triton JIT warnings.

### Verified Zero-Overlay E2E Gates (AMD Strix Halo `gfx1151`, 128 GB)

#### ERNIE-5.5-Flash-Preview-HTR + DSpark-5 (`1M` Native Context)

| Serving Profile | KV Format | KV Size | GPU KV Tokens | Concurrency @ 1M | Throughput | 8K Needle | DSpark-5 Mean Accept |
|---|---|---:|---:|---:|---|---:|---:|
| **1M Pure FP8** | `fp8` | 5.40 GiB | **1,058,592** | **1.01×** | **57.6 tok/s** primes · **31.7 tok/s** code | **PASS** (`30.3 s`) | **3.74** |
| **2M+ NVFP4 Pool** | `nvfp4_ds_mla` + MXFP4 | 6.55 GiB | **2,118,842** | **2.02×** | **37.6–39.5 tok/s** 2-way · **43.5 tok/s** single | **PASS** (`27.5 s`) | **3.63** |
| **1M NVFP4 Comfort** | `nvfp4_ds_mla` + MXFP4 | 3.40 GiB | **1,099,854** | **1.05×** | **59.2 tok/s** primes · **37.1 tok/s** code | **PASS** | **4.86** |
| **128K Pure FP8** | `fp8` | 1.30 GiB | **162,429** | — | **60.5 tok/s** primes · **39.2 tok/s** code | **PASS** | **4.93** |

#### Qwen3.8-Flash-Next-HTR (`int8_per_token_head`, MTP-3, `seqs=16`)

| Workload | `v0.2.6` KV8 | **`v0.2.7` KV8 Zero-Overlay** | Delta |
|---|---:|---:|---:|
| **Config-change boot** | `309.8 s` | **`204.3 s`** | **1.52× faster (−105.5 s)** |
| **Greedy `c=1`** | `45.16 tok/s` | **`48.45 tok/s`** | **+7.3%** |
| **13K cold prefill / decode** | `14.30 s (910.5)` / `54.50` | **`12.08 s (1,077.8)` / `60.11`** | **1.18× / +10.3%** |
| **13K warm prefill / decode** | `11.44 s (1,137.7)` / `44.55` | **`11.69 s (1,113.6)` / `54.15`** | **−2.1% / +21.5%** |
| **`c=4 × 4K` (`wall` / `sum_dec`)** | `21.77 s` / `61.65 tok/s` | **`21.46 s` / `62.82 tok/s`** | **1.01× / +1.9%** |
| **`c=8` (`wall` / `agg` / `sum_dec`)** | `15.51 s` / `66.01` / `90.39` | **`15.23 s` / `67.25` / `91.20`** | **1.02× / +1.9% / +0.9%** |

> **Strix Halo 128 GB Host Tuning (Ubuntu HWE Kernel 7.0+):** Ubuntu 7.0+ enables `CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y`, silently reserving ~9 GiB as `MIGRATE_CMA` (unusable by ROCm/TTM while `CmaTotal` reports `0 kB`). Add `kho=off` to `GRUB_CMDLINE_LINUX_DEFAULT`, run `sudo update-grub`, and reboot (and optionally lower `user.slice` `MemoryMin=512M`) to unlock the full ~118 GiB GPU unified-memory ceiling for ERNIE-5.5 1M Pure FP8 and 2M+ NVFP4.

Full manifests & notes: [v0.2.7 README](htr_runtime/releases/v0.2.7/README.md) · [V027-NATIVE-MANIFEST.json](htr_runtime/V027-NATIVE-MANIFEST.json) · [ERNIE55-MANIFEST.json](htr_runtime/ERNIE55-MANIFEST.json) · [GitHub Release `htr-v0.2.7`](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.7).

## Preserved v0.2.6 release

Native HTR serving for **AMD Strix Halo / gfx1151** — now with **2× faster long-context prefill**, **zero mid-inference Triton JIT pauses**, and **RDNA 3.5 ISA decode upgrades**. All model weights, tokenizers, configs, and sampling defaults are unchanged — just pull the new image.

[Run v0.2.13](htr_runtime/docs/optimized-serving.md) · [Htr5Core model](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR) · [Exact results and release notes](htr_runtime/releases/v0.2.6/README.md) · [Release history](RELEASES.md)

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:dc11916549c534b207bb45048fe2f9b2177117995931f5aff5b384b274ea0fe8
```

Version alias: `ghcr.io/hawgauto/vllm-htr:v0.2.6`. Standard `vllm serve` enables every v0.2.6 optimization automatically via `runtime-env.json` with no extra `-e` flags required.

## What's new in v0.2.6

- **2× faster long-context prefill:** 13K-token warm prefill drops from **23.58 s → 11.44 s** (**551.9 → 1,137.7 tok/s**), and cold 13K prefill reaches **14.30 s** (**910.5 tok/s**, **1.65×** faster).
- **Zero Triton JIT on the serving hot path:** **20 new ahead-of-time (AOT) zero-spill HIP kernels** compiled specifically for `gfx1151` Wave32 replace the remaining Triton hot-path kernels across QSA attention, GDN, `causal_conv1d`, W4A16 MoE, HyperConnection, dense prefill, PLE transpose, and Gumbel sampling (**`0`** mid-inference Triton JIT warnings).
- **Full-INT8 WMMA attention prefill (with instant BF16 fallback):** Uses RDNA 3.5 `v_wmma_i32_16x16x16_iu8` (`qsa_tau_v5_kv8_i8`) for **1.66–1.70× faster** QSA attention prefill (**−865 ms** on 13K prompts) with verified parity (`cos = 0.999994`, exact 200/200-char greedy match, `63.45%` MTP-3 spec acceptance). Pass `-e HTR_QSA_TAU_V5_I8=0` to revert to BF16 WMMA at any time.
- **Faster multi-request concurrency & strided-cache fix:** `c=8` wall time improves **19.03 s → 15.51 s** (**1.23× faster**, `66.01 tok/s` aggregate) and `c=4 × 4K` long-context concurrency improves **23.82 s → 21.77 s** (**+7.7% sum decode** to `61.65 tok/s`), including a bit-exact fix for strided-1D `causal_conv1d` cache indexing under high concurrency.
- **RDNA 3.5 (`gfx1151`) ISA decode upgrades:** Unlocks the hidden dual-issue `v_dual_dot2acc_f32_bf16` instruction (4 BF16 FMAs/lane/cycle), single-cycle `v_perm_b32` BF16 packing, and bank-staggered VOPD pairing across `htr_bf16_gemv.so`, `htr_moe_k6_shx.so`, and `htr_kernels.so`.

### Verified zero-overlay E2E results (`v0.2.6` vs `v0.2.5`)

Measured zero-overlay on exclusive AMD Strix Halo (`gfx1151`), Htr5Core, MTP3, `max-model-len=32768`, `--kv-cache-dtype int8_per_token_head`:

| Workload | `v0.2.5` KV8 | **`v0.2.6` Zero-Overlay Gate** | **Change vs v0.2.5** |
|---|---:|---:|---:|
| `13K` warm prefill (`13,018 tok`) | `551.9 tok/s` (`23.58 s`) | **`1,137.7 tok/s`** (`11.44 s`) | **2.06× faster** |
| `13K` cold prefill (`13,017 tok`) | `551.9 tok/s` (`23.58 s`) | **`910.5 tok/s`** (`14.30 s`) | **1.65× faster** |
| Greedy `c=1` decode (`128 tok`) | `45.05 tok/s` | **`45.16 tok/s`** | **+0.2%** |
| `c=4 × 4K` (`16,702` ctx) — wall / sum decode | `23.82 s` / `57.25 tok/s` | **`21.77 s`** / **`61.65 tok/s`** | **1.09× wall / +7.7% dec** |
| `c=8` high-concurrency — wall / agg (`8×128`) | `19.03 s` / `53.80 tok/s` | **`15.51 s`** / **`66.01 tok/s`** | **1.23× wall** |
| Mid-inference Triton JIT warnings | multiple | **`0`** | **eliminated** |

Executable source: [`00f0b8c0caf7d85fee9232ecf600e0317408b1ab`](https://github.com/HawgAuto/vllm-htr/tree/00f0b8c0caf7d85fee9232ecf600e0317408b1ab).
Full manifest & notes: [v0.2.6 README](htr_runtime/releases/v0.2.6/README.md) · [V026-NATIVE-MANIFEST.json](htr_runtime/V026-NATIVE-MANIFEST.json).

## Preserved v0.2.5 release

Native HTR serving for **AMD Strix Halo / gfx1151**, shipping the full clean-slate
Wave32 HIP/HSACO optimization stack (**18 new native binaries** + **38 runtime updates**):
**K6 routed-MoE `rows=1..16` with zero-realloc shared-expert folding (`T<=4`)**,
**HPF4 MoE prefill**, **nontemporal `global_load_b128` K4 `lm_head`**, **dense WMMA**,
**fused GDN MTP spec decode**, **`hiphc_v2` fused HyperConnection**, **QSA native decode
union (BF16 / INT8 / INT4 KV) & fused canon-expand**, **`ple_gather_v25` + native PLE
short-conv/gate-norm**, **MTP DDN v2/WMMA + BF16 GEMV**, and **native Q38 filter +
Gumbel + sparse rejection sampling**. Weights, tokenizer/configuration and checkpoint
sampling defaults are unchanged.

[Run v0.2.5](htr_runtime/docs/optimized-serving.md) · [Htr5Core model](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR) · [Exact results and release notes](htr_runtime/releases/v0.2.5/README.md) · [Release history](RELEASES.md)

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:daa6b2847bf9678e2de39b8b216105ffe13313e50db889f002f5f918e581d193
```

Version alias: `ghcr.io/hawgauto/vllm-htr:v0.2.5`. Ordinary `vllm serve` receives all
v0.2.5 optimizations by default via `runtime-env.json` with zero extra `-e` flags.

## What v0.2.5 brings

Verified back-to-back on exclusive AMD Strix Halo (`gfx1151`), Htr5Core, MTP3, `max-model-len=32768`, `4 GiB` KV cache:

### BF16 KV (`--max-num-seqs 4`, `--max-num-batched-tokens 3200`)
| Workload | Stock v0.2.4 | **v0.2.5 (ARM 7g)** | **v0.2.5 Zero-Overlay Gate** | **Change vs v0.2.4** |
|---|---:|---:|---:|---:|
| Greedy `c=1` decode (`128 tok`) | 42.21 tok/s (`55.7 ms/st`) | **44.60 tok/s** (`51.8 ms/st`) | 43.05 tok/s | **+5.7% tok/s / +7.6% step** |
| `c=1` decode step latency (`256 tok`) | 58.0–58.4 ms/st | **54.6–55.0 ms/st** | — | **+6.2%–+6.3% step speed** |
| `4K` decode (`5,812` ctx, `128 tok`) | 54.59 tok/s | 59.21 tok/s | **59.56 tok/s** | **+8.5%–+9.1%** |
| `4K` prefill (`5,812 tok`) | 977.7 tok/s | **983.9 tok/s** | 907.0 tok/s | **+0.6%** |
| `c=4` concurrent (`t=0.7`, `4×256`) — sum decode | 71.33 tok/s | 91.61 tok/s | **100.50 tok/s** | **+28.4%–+40.9%** |
| `c=4` concurrent (`t=0.7`, `4×256`) — wall agg | 51.44 tok/s (`19.91 s`) | **69.99 tok/s** (`14.63 s`) | 68.66 tok/s (`14.91 s`) | **+33.5%–+36.1%** |
| `c=4` greedy (`t=0.0`, `4×256`) — sum decode | 80.37 tok/s (`15.59 s`) | 97.94 tok/s (`12.73 s`) | **109.90 tok/s** (`11.68 s`) | **+21.9%–+36.7%** |
| MTP3 acceptance rate | 69.96% (`3.10 tok/st`) | **73.80%** (`3.21 tok/st`) | 71.60% (`3.15 tok/st`) | **+1.6–+3.8 pp** |

### INT8 KV Long-Context & High-Concurrency (`--kv-cache-dtype int8_per_token_head`, `--max-num-seqs 8`)
| Workload | v0.2.4 KV8 | **v0.2.5 KV8 (+ V5-Q4)** | **Change** |
|---|---:|---:|---:|
| Greedy `c=1` decode (`128 tok`) | 43.18 tok/s | **45.05 tok/s** | **+4.3%** |
| `13K` long-context prefill (`13,017 tok`) | 409.6 tok/s (`31.78 s`) | **551.9 tok/s** (`23.58 s`) | **+34.7%** |
| `13K` long-context decode (`13,017` ctx) | 43.39 tok/s | **63.92 tok/s** | **+47.3%** |
| `c=4 × 4K` (`16,702` ctx) — wall time / agg | 33.99 s (`15.06 tok/s`) | **23.82 s** (`21.49 tok/s`) | **+42.7%** |
| `c=8` high-concurrency — sum decode (`8×128`) | 103.96 tok/s | **132.18 tok/s** | **+27.1%** |
| `c=8` high-concurrency — wall agg (`8×128`) | 44.76 tok/s (`22.88 s`) | **53.80 tok/s** (`19.03 s`) | **+20.2%** |

Executable source: [`c427a3851ac6e84177a236c17e9ed38303504814`](https://github.com/HawgAuto/vllm-htr/tree/c427a3851ac6e84177a236c17e9ed38303504814).
Full manifest & notes: [v0.2.5 README](htr_runtime/releases/v0.2.5/README.md) · [V025-NATIVE-MANIFEST.json](htr_runtime/V025-NATIVE-MANIFEST.json).

## Preserved v0.2.4 release

Native HTR serving for **AMD Strix Halo / gfx1151**, with **K6 routed-MoE decode**,
**dense WMMA at eligible 9–15 rows**, and the **PLE zero-row startup repair**.
Weights, tokenizer/configuration and checkpoint sampling defaults are unchanged.

[Run v0.2.4](htr_runtime/docs/optimized-serving.md) · [Htr5Core model](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR) · [Exact results and limitations](htr_runtime/releases/v0.2.4/README.md) · [Release history](RELEASES.md)

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:cbd537589cc7f2e6e9d73940d5da49a9d956ffbfd795277f54b15787284eeab5
```

Version alias: `ghcr.io/hawgauto/vllm-htr:v0.2.4`. Ordinary `vllm serve` receives
the optimizations by default; native flags and explicit disable controls remain
available. No forced evaluation seed, persistent unpacked-weight shadow or
mandatory compiler-cache download. PLE hot rows remain off by default.

## What v0.2.4 brings

The retained selected-stack screens used Htr5Core, MTP3, maximum four sequences,
40,960 configured context and two mirrored visits per arm:

| Single-stream metric | v0.2.3 | Selected v0.2.4 stack | Change |
|---|---:|---:|---:|
| Steady aggregate output | 48.05 tok/s | 55.35 tok/s | +15.19% |
| Mixed prompts, output / full wall | 34.08 tok/s | 36.41 tok/s | +6.82% |
| Mixed prompts, per-request decode p50 | 48.10 tok/s | 53.83 tok/s | +11.91% |

Multi-stream changes varied: steady 2/3/4-stream −5.60% / +2.44% / +4.14%;
mixed-prompt +1.77% / +4.46% / +0.96%. There is no established multi-stream or
prefill win, and two visits do not establish statistical noise bounds.

Separate task screens (262K configured context, INT8 KV, MTP3, thinking on,
temperature1.0/top-p0.95/top-k20, optional2GiB PLE hot rows) recorded HumanEval+
159 → 162 / 164, ToolEval125 / 138 both, and Hermes20 1850 → 1950 / 2000.
These selected-stack performance/quality screens were not rerun on the packaged
image. HumanEval/157 still looped at evaluation seed42 (reproduced twice), but not
at seeds1–3 or101–140; this finite screen is not a population loop-rate estimate.
[All visits, exact conditions and limitations](htr_runtime/releases/v0.2.4/README.md).
The historical throughput targets remain unmet.

Qualification covered five real-model starts (three final-image, two reference),
matched token IDs and logprobs
against the selected stack in MTP0/MTP3, concurrent-request delivery, native
route/self-checks and a documented-command cold-start/tool round trip. Empty
workspace MTP3 readiness took436.1s; first start and new shapes can compile.
This is short-request delivery/packaging qualification, not whole-model bitwise
or maximum-context validation. [Qualification](htr_runtime/releases/v0.2.4/QUALIFICATION.json).

Executable source: [`62cb02413de66042cb11c6dc853922618c368887`](https://github.com/HawgAuto/vllm-htr/tree/62cb02413de66042cb11c6dc853922618c368887).
The release tag adds documentation/evidence only. Historical sections below retain
their original pins and scope; use the current guide above for v0.2.4.

## Preserved v0.2.3 release

Native HTR serving for **AMD Strix Halo / gfx1151**, now with the retained
concurrency stack: **grouped MoE**, **selected dense WMMA**, and **expanded
asynchronous PLE**. This update also repairs the stale quantized-KV binding
manifest that could block the INT8/INT4 compatibility launcher. Model weights,
quantization, supported KV formats and sampling defaults are unchanged.

[Run v0.2.3](htr_runtime/docs/optimized-serving.md) · [Htr5Core model](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR) · [Release history](RELEASES.md)

```sh
docker pull ghcr.io/hawgauto/vllm-htr:v0.2.3-coldstart.1
```

This image is v0.2.3 plus the cold-start fix; the v0.2.3 qualification measurements were made on the v0.2.3 image and were not re-run.

Use native vLLM flags to choose KV dtype/budget, concurrency, context and MTP.
The new paths are on by default with guarded fallback and explicit disable
controls. PLE hot-row caching remains off. No persistent unpacked-weight shadow
or mandatory downloaded compile seed is introduced.

The retained stack was selected through cumulative model screens, not by adding
isolated speedups together. High-concurrency wins do not imply a single-stream
speedup, broad accuracy or newly validated maximum context. The historical
throughput targets remain unmet. Rejected candidates and unfinished concurrency
work are excluded. [Final-image qualification and raw timing rows](htr_runtime/releases/v0.2.3/README.md) document the exact exercised scope.

The following v0.2.2 and earlier sections retain their original measurements,
image pins and qualification scope; use the current guide above for v0.2.3.

## Preserved v0.2.2 release

Native `vllm serve` for the HTR Qwen3.8 runtime on **AMD Strix Halo / gfx1151**. This serving update combines the accepted kernels, optional Octave KV and bounded PLE caching without changing checkpoint weights.

[Run v0.2.2](htr_runtime/docs/native-serving.md) · [Htr5Core model](https://huggingface.co/hstolte/Qwen3.8-Flash-Next-HTR) · [Release](https://github.com/HawgAuto/vllm-htr/releases/tag/htr-v0.2.2) · [Release history](RELEASES.md)

## What changed

- Ordinary **`vllm serve`**, with native control of sampling, context, KV bytes/format, concurrency and prefill budget. No mandatory profile launcher.
- **Three optional Octave KV formats:** `octave_k3v4`, `octave_k3v3`, `octave_k3v3_compact`, with native gfx1151 kernels, deterministic window compaction and the masked-unused-slot NaN fix.
- Accepted sampler/draft improvements, **wave32 GDN**, and **bit-exact QSA preparation**, with packed-KV routing kept separate.
- The accepted **exact HIP draft filter** is on by default; unsupported cases retain the original fallback and `HTR_Q38F=off` remains available.
- Optional **bounded CPU-RAM PLE hot-row cache**, off by default. The large PLE tables remain SSD-backed.
- Persistent per-configuration compiler-cache reuse. No persistent expanded 16-bit weight shadow and no old seed silently reused as a new-image seed.

## Get the image

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:034898ebd182a240fa403ad5ea24bea3f647d933571e43420a27daf9af079d1c
```

Version alias: `ghcr.io/hawgauto/vllm-htr:v0.2.2`. See the [native guide](htr_runtime/docs/native-serving.md) for the complete loopback-only Docker command, API calls, flags and source build. Existing Htr5Core downloads remain valid; no requantization is required.

The native path inherits checkpoint sampling defaults unless you override them. The predecessor's forced temperature1.0/top-p0.95 profile is no longer injected. Thinking/template settings are unchanged.

## Qualification

**18 configurations**, comprising16 new-image loads and2 unchanged controls; **324 requests**, including **90 reconstructed SSE streams**. Five matched pairs retained exact streamed/legacy tokens, text and finish reasons and exact teacher-probe logprobs. PLE off/on, native fresh/seeded startup, tools, all three Octave formats and retained INT8/INT4 KV were exercised. [Complete results and timing rows](htr_runtime/releases/v0.2.2/README.md).

Scope: Htr5Core, one sequence, configured32768 context and2GiB KV. This is not a new broad-accuracy, filled-window, concurrency or multimodal qualification. The native controls remain user-configurable; the tested envelope is not a parser restriction. Earlier context/accuracy results below retain their original image/version scope.

## Historical v0.2.1 context profiles

| KV cache | MTP | Max context | YaRN | KV pool |
|---|---:|---:|---:|---:|
| Scaled 8-bit per-token/head KV (`int8_per_token_head`) | 0 | **2,000,000** | ×8 | 27.75 GiB |
| Scaled 8-bit per-token/head KV (`int8_per_token_head`) | 3 | **2,000,000** | ×8 | 27.75 GiB |
| Rotated 4-bit per-token/head KV (`int4_per_token_head`) | 0 | **4,000,000** | ×16 | 26.875 GiB |
| Rotated 4-bit per-token/head KV (`int4_per_token_head`) | 3 | **3,000,000** | ×16 | 22.375 GiB |

One sequence, prefill chunks2048. Profiles passed allocation, API readiness and generation. BF16 defaults/concurrency remain available separately. [Copyable commands](htr_runtime/docs/QUANTIZED-KV.md).

## Historical v0.2.1 accuracy retention versus BF16 KV

| KV cache | MTP | BF16 prediction agreement | Prediction disagreement | Tie-aware agreement |
|---|---:|---:|---:|---:|
| Scaled 8-bit | 0 | **98.18%** (486/495) | **1.82%** | 99.80% |
| Rotated 4-bit | 0 | **98.18%** (486/495) | **1.82%** | 99.39% |
| Scaled 8-bit | 3 | **98.79%** (489/495) | **1.21%** | 99.80% |
| Rotated 4-bit | 3 | **98.38%** (487/495) | **1.62%** | 99.60% |

These are495-position teacher-forced prediction-agreement measurements, not general answer-accuracy percentages. [Metric definitions, raw counts and logprob deltas](htr_runtime/releases/v0.2.1-qualification.json).

These measurements and capacity recipes belong to the unchanged v0.2.1 image, not a requalification of those capacities on v0.2.2. [Pinned predecessor instructions](htr_runtime/docs/QUANTIZED-KV.md).

## Source and lineage

Executable source: [`9a4917f41101926c8cb23d630018b8e5e4aec44c`](https://github.com/HawgAuto/vllm-htr/tree/9a4917f41101926c8cb23d630018b8e5e4aec44c). Release documentation is a documentation-only successor; the image retains this exact executable source. HTR preserves upstream [vLLM](https://github.com/vllm-project/vllm) ancestry and licenses. Octave is the upstream ROCm Octave work adapted for gfx1151, with the correctness fixes described above.

[HTR format and quantizer](https://github.com/HawgAuto/HTR) · [Methodology](https://github.com/HawgAuto/HTR/blob/main/docs/METHODOLOGY.md) · [Acknowledgments and exlr8 → ExLlamaV3/EXL3 → QTIP lineage](https://github.com/HawgAuto/HTR/blob/main/docs/LINEAGE.md). Model weights retain their Qwen Community License.

[Preserved v0.2.0 qualification and speed rows](htr_runtime/releases/v0.2.0-qualification.md). FP8 KV and unrelated deferred research are not claimed by this release.

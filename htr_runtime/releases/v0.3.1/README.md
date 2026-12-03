# vLLM HTR v0.3.1 — ERNIE-5.5 Speed Optimization & Probabilistic Sampling Fix Release

> **Note:** Superseded by [`v0.3.2`](../v0.3.2/README.md) (`:latest`), which preserves the entire `v0.3.1` ERNIE-5.5 stack byte-for-byte while fixing Qwen3.8 zero-overlay manifest drift (#17) and `PIECEWISE` graph-capture NaN handling in `htr_moe_router_fused.so`.


Zero-overlay RDNA 3.5 (`gfx1151`, AMD Strix Halo) performance & reliability release over `v0.3.0`, targeting **ERNIE-5.5-Flash-Preview-HTR v3** decode, prefill, multi-request concurrency, and sequential/multi-turn serving while keeping the `1M NVFP4` footprint (`1,069,855` KV tokens, `1.02x @ 1M`) and **Qwen3.8** compatibility 100% intact.

## Immutable Container Image

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:ecb15ba086dcfcf394bc4dccc9174d89b8a7f6af6f212c2d67e0cf6e74b47a08
```

Alias: `ghcr.io/hawgauto/vllm-htr:v0.3.1` (superseded as `:latest` by `v0.3.2`).

## Highlights & Live Zero-Overlay Benchmarks (`hawg`, 128 GB Strix Halo)

Apples-to-apples zero-overlay `v0.3.0` → `v0.3.1` (`nvfp4_ds_mla`, FlashIndexer H=8, DSpark-5 probabilistic, `max-num-seqs=4`, `max-num-batched-tokens=2048`, plus `mbt=4096` prefill at `128K` context):

| Workload | `v0.3.0` (`mbt=2048`) | **`v0.3.1` (`mbt=2048`)** | **`v0.3.1` (`mbt=4096`, `128K`)** | Gain vs `v0.3.0` |
|---|---:|---:|---:|---:|
| **Cold Prefill 8K** (`12K` tok) | `583.9 tok/s` (PASS) | **`599.0 tok/s`** (PASS) | **`619.8 tok/s`** (PASS) | **`+2.6%` (`+6.1%` @ 4K)** |
| **Cold Prefill 16K** (`24K` tok) | `538.3 tok/s` (PASS) | **`588.0 tok/s`** (PASS) | **`617.5 tok/s`** (PASS) | **`+9.2%` (`+14.7%` @ 4K)** |
| **Cold Prefill 32K** (`48K` tok) | `560.0 tok/s` (FAIL) | **`568.9 tok/s`** (PASS) | **`605.8 tok/s`** (PASS) | **`+1.6%` (`+8.2%` @ 4K) + needle PASS** |
| **B=1 `baidu_math`** (`temp=1.0, top_p=0.95`) | `33.42 tok/s` | **`39.58 tok/s`** (`86.4 ms/step`) | — | **`+18.4%`** |
| **B=1 `baidu_prose`** (`temp=1.0, top_p=0.95`) | `17.36 tok/s` | **`27.85 tok/s`** | — | **`+60.4%`** |
| **B=1 `top_k=40` (no penalties)** | `10.39 tok/s` (`acc=1.00`) | **`30.71 tok/s`** (`acc=2.75`) | — | **`+195.6%` (`2.96x`, fixes #16)** |
| **B=1 `lc16k_greedy`** (`25.6K` ctx) | `32.30 tok/s` | **`34.56 tok/s`** | — | **`+7.0%`** |
| **B=2 `greedy`** (auto Dynamic SD `k=3`) | `38.99 tok/s` | **`44.22 tok/s`** (`22.11/usr`) | — | **`+13.4%`** |
| **B=2 `baidu`** (auto Dynamic SD `k=3`) | `25.77 tok/s` | **`42.23 tok/s`** (`21.12/usr`) | — | **`+63.9%`** |
| **B=4 `greedy`** (auto Dynamic SD `k=2`) | `29.44 tok/s` | **`50.63 tok/s`** (`12.66/usr`) | — | **`+72.0%`** |
| **B=4 `baidu`** (auto Dynamic SD `k=2`) | `40.45 tok/s` | **`52.33 tok/s`** (`13.08/usr`) | — | **`+29.4%`** |
| **Sequential `seq_6x_short`** | `28.65 tok/s` | **`29.42 tok/s`** | — | **`+2.7%`** |
| **Multi-turn 6K** (4 turns, prefix-cached) | `34.75 s` | **`30.66 s`** | — | **`-11.8%` wall** |

## What's New

### 1. Native `gfx1151` Wave32 Kernel Upgrades (5 updated `.so` + matching `.hip` sources)
- **`hpf5_ernie.so` (Adaptive Dual-Bucket MoE Prefill `dual_k16`):** Splits active expert blocks into `small` (`nblk <= 4`, `<=64` tok → 256-thread `1x4_k16` with `sw4_8` 0-bank-conflict XOR swizzle, `V <= 124`, 5 WGs/WGP) and `big` (`nblk > 4` → 512-thread `1x8_fused`, `V=118`) with zero extra VRAM and bit-exact (`0.000e+00`) output (`9/9` ABBA wins across `T=512/2048/4096` × uniform/zipf; opt-out `ERNIE_HPF5_DUAL=0`).
- **`ernie_dsa_attn.so` (`bs=256` NVFP4 Sparse MLA `v28` WMMA):** Extends `k_ernie_dsa_sparse_mla_quant_512_v28` to `block_size=256` (`BLK_SHIFT=8`, `20.15 TFLOP/s`, bit-exact `0.000e+00`, `-173 ms` @ 4K vs `v0.3.0`'s fallback).
- **`ernie_fast_ops.so` (Zero-JIT DFlash Prep + MALL-Resident INT4 Markov + `T=12..24` DSA Absorb/UV):**
  - `prepare_dflash_inputs_hip` (`V=20`): Replaces Triton JIT `prepare_dflash_inputs` and atomically syncs `sampling_states.top_k`/`top_p` into `DSparkSpeculator` every decode step inside the HIP graph — **fixing the `v0.3.0` bug where `top_k <= 64` without penalties collapsed probabilistic DSpark acceptance to `1.00`** (#16).
  - `dspark_markov_q4_pack` + `dspark_markov_q4_bias_multimax`: Packs the full `201,216`-vocab DSpark Markov table into `29.0 MB` (`< 32 MiB` MALL) per-32 symmetric INT4 (`cos=0.9993`, `0.00` greedy loss, `2.96–3.41x` faster @ B=1, `2.48x` @ B=2, `1.85x` @ B=4; opt-out `ERNIE_DSPARK_MARKOV_Q4=0`).
  - `k_dsa_q_absorb_cat_big<12/16/24>` + `k_dsa_uv_proj_big<12/16/24>`: `1.34–1.63x` faster across `T=12..24`.
- **`ernie_k5_sp_prefill.so` (`M=17..24` K=5 GEMV):** 3-subpass `M_CAP=20, 24` + split `epi8_big_c8` (`V=191 <= 192`), `1.10–1.81x` faster for multi-request decode (`B=2..4`).
- **`htr_spec_sample.so` (Exact `top_p`-only Sparse Rejection `v31`):** Adds `target_sample_sparse_v31_native` + `sparse_rejection_sample_v31_native` with a 2-pass 1024-bin LDS mass-histogram zoom fallback (`4.15x` faster worst-case fallback, `7.4–12.6x` faster than `torch.sort`), eliminates all `112` SGPR spills from `v0.3.0` (`maxV=118, sSpill=0, vSpill=0`), and preserves all Qwen3.8 exports verbatim. Includes exact `top_k >= vocab_size` guard in `rejection_sampler.py` so intermediate `64 < top_k < vocab` cleanly uses dense exact filtering.

### 2. Runtime & Concurrency Improvements
- **Auto Concurrency-Aware Dynamic SD (`max-num-seqs >= 2`):** Automatically applies `num_speculative_tokens_per_batch_size` (`[[1,1,5],[2,2,3],[3,mns,2]]`) and matching `cudagraph_capture_sizes` for multi-request DSpark serving (opt-out `ERNIE_DYNAMIC_DSPARK=0`; leaves `max-num-seqs=1` `1M NVFP4` untouched).
- **Debounced Idle Unified-Memory Trim (`HTR_IDLE_TRIM_DELAY_S=5.0`):** Prevents back-to-back sequential and multi-turn requests from stalling on `empty_cache()` + `malloc_trim(0)` while still reclaiming memory when truly idle.
- **`OMP_NUM_THREADS=1` default:** Prevents PyTorch CPU thread contention during short host ops on unified memory.

## Verification
- Built from `ghcr.io/hawgauto/vllm-htr:v0.3.0` with in-image `gfx1151` ELF/ISA audit across all `8` ERNIE libraries (`756` kernels) + `htr_spec_sample.so` (`58` kernels) = **`814` Wave32 kernels, `0` VGPR spills, `0` SGPR spills, `0` scratch ops, `0` `v_div` on all ERNIE kernels**.
- All `347` `installed-files.json` entries and `203` `native-policy-bindings.json` entries refreshed and verified (`NATIVE-POLICY-REVISION`: `c6a1026847a68ca0`).
- Live zero-overlay `1M NVFP4` production gate (`mns=1`, `mbt=2048`, `KV=3.75 GiB`, `1,069,855` KV tokens / `1.02x @ 1M`) verified clean with zero overlay/JIT/OOM warnings.
- Qwen3.8 isolation verified (`test_q38_filter.py` & `test_runtime_packaging.py` PASS; all Qwen3.8 binaries and exports preserved verbatim).

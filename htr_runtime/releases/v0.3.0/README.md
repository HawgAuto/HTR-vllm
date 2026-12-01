# vLLM HTR v0.3.0 — The Big Three Release

Coordinated release uniting **The Big Three** for 128 GB AMD Strix Halo (`gfx1151`, Radeon 8060S):
1. **[HTR v0.3.0](https://github.com/HawgAuto/HTR/releases/tag/v0.3.0)** — Open-source trellis quantization & Multi-Scale (`2K/4K/8K`) BF16 Self-Gen calibration toolkit (`MaCa`, `softp_sq_blend`, `CurveTQ`).
2. **[ERNIE-5.5-Flash-Preview-HTR v3](https://huggingface.co/hstolte/ERNIE-5.5-Flash-Preview-HTR)** — Flagship `HTR v0.3.0` quantization (`558.4 GiB -> 101.87 GiB`, `-18.2%` expert proxy error vs `v2`) with dual 3-layer DSpark drafters (`draft/` K2 `5.14 GiB` + NEW `draft-k3/` All-K3 `7.39 GiB`).
3. **`vLLM HTR v0.3.0`** (this release) — Unified zero-overlay ROCm/RDNA 3.5 serving runtime uniting **Qwen3.8 Wave 1–9 kernel engineering** and **ERNIE-5.5 v3 Baidu-default / `draft-k3` serving**.

## Immutable Container Image

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:ab797be6cca6d85c6d17064a4b0688895d6934487eff89f7b20b5c5abc410553
```

Aliases: `ghcr.io/hawgauto/vllm-htr:v0.3.0`, `ghcr.io/hawgauto/vllm-htr:latest`.

## 1. Qwen3.8-Flash-Next-HTR — Wave 1–9 RDNA 3.5 Overhaul

Targeted `Qwen3.8-Flash-Next-HTR` on Strix Halo (`1M int8_per_token_head KV + MTP-3 + mbt=4096, AITER=0, 4/4 needles PASS`):

| Metric (`qwen-ovl9` vs `v0.2.13`) | `v0.2.13` Base | **`v0.3.0`** | Delta |
|---|---:|---:|---:|
| **Idle GTT / Post-107K GTT** | `84.98 / 84.98 GiB` | **`82.72 / 82.41 GiB`** | **`-2.27 / -2.57 GiB`** |
| **Prefill 20K cold / 20K warm** | `996.7 / 998.2 tok/s` | **`1,114.1 / 1,079.5 tok/s`** | **`+11.8% / +8.1%`** |
| **Prefill 52K warm / 107K warm** | `992.3 / 1,062.3 tok/s` | **`1,121.0 / 1,093.0 tok/s`** | **`+13.0% / +2.9%`** |
| **Decode `c=1` Greedy / 20K cold / 20K warm** | `48.69 / 63.20 / 63.27 tok/s` | **`51.12 / 66.48 / 65.92 tok/s`** | **`+5.0% / +5.2% / +4.2%`** |
| **Decode `c=1` 52K warm / 107K warm** | `50.08 / 47.49 tok/s` | **`60.37 / 62.00 tok/s`** | **`+20.5% / +30.6%`** |
| **Multi-seq `c=4 x 6.2K` wall / `sum_dc`** | `29.32 s / 57.43 tok/s` | **`26.99 s / 60.58 tok/s`** | **`-8.0% wall / +5.5%`** |
| **Pure `c=4` decode** | — | **`106.95 sum_dc / 92.62 agg_wall tok/s`** | `5.53 s` |

Key baked kernels & runtime upgrades (all `gfx1151` Wave32, `0` spills, `0` scratch, `0` `v_div`):
- **Memory & zero-AITER:** Table-free RoPE (`HTR_ROPE_TABLE_FREE=1`), `spad_dn=0` fast arena (`htr_fast_arena_v30`), shared `topk_indices_buffer`, `VLLM_ROCM_USE_AITER=0` baked globally, Direct GDN V-view (`DIRECT_GDN_VVIEW=1`, eliminating `1.8 GB/chunk` copy), deferred GDN commit (`HTR_GDN_DEFER_COMMIT=1`), and `POSIX_FADV_DONTNEED` (`> 2 GiB`).
- **Prefill:** `qsa_tau_v5_kv8_i8` (v5c XOR-swizzled V transpose + WMMA overlap, `-60.5 ms/12L`, `1.294x`), `hpf5_v2_moe_prefill` (v38 3-bucket adaptive wave planner + persistent SGPR work-queue + `NT_Y=1` MALL hygiene, `-32 to -67 ms/48L`), fused QSA `o_proj` `sigmoid_mul_linear` prologue (`1.52x` @ `T=4096`), upgraded GDN/conv1d/QSA-indexer/HyperConnection AOT kernels.
- **Decode & Multi-seq:** `K5_UNSPLIT_DECODE` unlocked at `M=2..4`, fused MoE router (`htr_moe_router_fused`), BF16 GEMV + `fold_finish`, `K=4 lm_head` (`htr_lmhead_k4_v30`), W4A16 MTP MoE decode (`moe_w4a16_decode_v27`), `htr_mtp_ddn_v2`, `HTR_QSA_FUSED_DRAFT=1`, `qsa_decode_union_kv8`, and `htr_moe_k6_shx`.

## 2. ERNIE-5.5-Flash-Preview-HTR v3 — Baidu Defaults & All-K3 `draft-k3/`

- **Preserves `v0.2.13` `1M NVFP4` unified-memory footprint:** **`111.83 GiB` GTT** (`-4.78 GiB` total footprint vs `v0.2.8`, `5.8 GiB` host RAM free, `0.50%` idle CPU, 100% table-free RoPE, all 8 ERNIE Wave32 `.so` / 686 kernels verified).
- **Baidu published sampling defaults baked into `htr_runtime/serve_ernie55.sh`:** Drops the `v1` `--override-generation-config` loop-prevention override so `ERNIE-5.5-Flash-Preview-HTR v3` runs natively on Baidu's `generation_config.json` (`temperature=1.0`, `top_p=0.95`, `do_sample=true`).
- **Drop-in All-K3 DSpark drafter (`DRAFT_SUBDIR=draft-k3`):** `serve_ernie55.sh` supports selecting either the default K2 drafter (`draft/`, `5.14 GiB`) or `v3`'s new All-K3 3-layer DSpark drafter (`draft-k3/`, `7.39 GiB`, `+2.25 GiB` fitting cleanly inside the `-4.78 GiB` GTT headroom at 1M NVFP4).

## Verification
- Built from `ghcr.io/hawgauto/vllm-htr:v0.2.13` via `htr_runtime/Dockerfile.v0.3.0`.
- All `164` `native-policy-bindings.json` SHA entries and `314` `installed-files.json` entries refreshed and verified (`htr_native_policy.py`, `direct_mamba_ckpt_v1.py`, `direct_moe_reduction.py` verified byte-identical in both `/opt/vllm-htr/python/` and `site-packages/`).
- `verify_ernie55_cpu.py`: PASS (`8/8` `.so`, `686` kernels, `0` spills, `0` divOps, `ernie5`/`ernie55` parsers, Qwen3.8 isolation verified).
- Qwen3.8 E2E Gate #9 (`e2e_ovl9_v030.json`): `4/4` needles PASS across 20K / 52K / 107K contexts.

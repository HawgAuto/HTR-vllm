# vLLM HTR v0.3.2 — Qwen3.8 Zero-Overlay Manifest & PIECEWISE Capture Hotfix

Hotfix release over `v0.3.1` restoring strict zero-overlay parity and `PIECEWISE` CUDA graph capture for **Qwen3.8-Flash-Next-HTR** while preserving the entire **ERNIE-5.5-Flash-Preview-HTR** `v0.3.1` stack byte-for-byte.

## Immutable Container Image

```sh
docker pull ghcr.io/hawgauto/vllm-htr@sha256:726a2b2618141c3986a29a2aef589cffee8221905ede6f6c4fe805d4ac3b99a6
```

Aliases: `ghcr.io/hawgauto/vllm-htr:v0.3.2`, `ghcr.io/hawgauto/vllm-htr:latest`.

## What's Fixed

1. **Reconciled `grouped-bindings.json` (fixes #17):** `v0.3.0`'s minimal `refresh_manifests.py` updated `native-policy-bindings.json` and `installed-files.json` after copying Wave 1–9 Qwen3.8 files, but missed `/opt/vllm-htr/python/htr_moe_serve/grouped-bindings.json` (leaving 6/18 entries stale), and `v0.3.1` inherited the stale manifest. Reconciled all 18/18 bound hashes (`binding_sha256=ccd65d079d1e421d...`).
2. **Reconciled all secondary zero-overlay SHA guards:**
   - Updated `_HTR_QSA_CE_SHA256` in `vllm/models/qwen4_exp/amd/ops/qsa.py` to match the shipped `qsa_canon_expand_fused.hsaco` (`8ee1fa9d...`).
   - Updated `QSA_OPS_SHA256` in both `/opt/vllm-htr/python/htr_qsa.py` and `site-packages/htr_qsa.py` (`87ccd6c1...`) so BF16 QSA paths pass zero-overlay checks.
   - Reconciled `quantized-kv-bindings.json` (5/5), `/opt/haloloom/qwen38/data/installed-files.json`, `native-policy-bindings.json` (205/205), `NATIVE-POLICY-REVISION` (`bc29d2c6d9bf5ee6...`), and `installed-files.json` (348/348).
3. **Hardened `htr_moe_router_fused.so` against non-finite dummy activations during `PIECEWISE` CUDA graph capture:** In `epilogue_softmax_topk`, `bi` defaulted to `512` and only updated on `v[p] > -1.0f`. When `PIECEWISE` dummy capture passed uninitialized/NaN activations, `v[p]` became `NaN`, emitting `topk_ids = 512` and tripping `htr_moe_serve/plugin.py:244`'s `topk_ids < 512` device assertion (`HSA_STATUS_ERROR_EXCEPTION`). Sanitized non-finite normalized probabilities to `0.0f` and clamped output indices to `[0, 511]` — 100% bit-exact vs `v0.3.1` on all finite inputs (32/32 cases), zero OOB/NaN weights on non-finite inputs (28/28 cases), identical `gfx1151` ISA metrics (`V=71/91/55/55`, `w=32`, `0` spills, `0` `v_div_*`, `0` scratch).
4. **Permanent zero-overlay build gate:** Extended `/opt/vllm-htr/tests/installed/test_release_bindings.py` to verify `grouped-bindings.json`, `QSA_OPS_SHA256`, `_HTR_QSA_CE_SHA256`, `_HTR_QSA_TCE_SHA256`, `MOE2_SHA256`, `htr_q38f/payload.json`, `mtp_dense.KERNEL_SHA`, `quantized-kv-bindings.json`, `NATIVE-POLICY-REVISION`, `native-policy-bindings.json`, `installed-files.json`, and the base manifest with `HTR_ALLOW_OVERLAY` unset during `docker build`.

## Verification (`hawg`, AMD Strix Halo `gfx1151`)

- **In-build zero-overlay parity gate:** `htr_native_policy.verify_installation()`, `htr_moe_serve.grouped.verify_sources()` (18/18), and `test_release_bindings.py` (3/3) all PASS without `HTR_ALLOW_OVERLAY`.
- **Live Qwen3.8 128k zero-overlay smoke test** (`/model --trust-remote-code --max-model-len 131072 --kv-cache-dtype int8_per_token_head --kv-cache-memory-bytes 8589934592`, zero custom flags): `HTR_MOE_GROUPED_ACTIVE` (18/18), `PIECEWISE` graph capture 5/5 + `FULL` 1/1, `/health` 200, greedy & stochastic `/v1/chat/completions` PASS.
- **ERNIE-5.5 parity:** All 8 ERNIE native `.so` binaries, `htr_spec_sample.so`, and `vllm_ernie_htr` Python files verified byte-identical to `v0.3.1` against `ERNIE55-MANIFEST.json`.

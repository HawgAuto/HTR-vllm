# SPDX-License-Identifier: Apache-2.0
"""Minimal vLLM hooks for ERNIE-5.5-Flash HTR-W1 + DSpark (leaves Qwen3.8 untouched)."""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Literal, get_args

from vllm.logger import init_logger

logger = init_logger(__name__)

ERNIE5_MODEL_TYPE = "ernie5_5_moe"
ERNIE5_MTP_MODEL_TYPE = "ernie5_5_moe_mtp"
ERNIE5_MTP_ARCH = "Ernie5_5MoeMTPModel"
ERNIE5_DSPARK_ARCH = "Ernie5_5_MoeDSparkDraftModel"
ERNIE5_TOKENIZER_MODE = "ernie5_5"
_applied = False
_serving_ernie5 = False


def _patch_config_registry() -> None:
    import os
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from .config import Ernie5_5Config

    orig_init = Ernie5_5Config.__init__
    if not getattr(orig_init, "_ernie5_ple_guard", False):
        @functools.wraps(orig_init)
        def _init_with_ple_guard(self, *args, **kwargs):
            os.environ["VLLM_QWEN4_PLE_SSD"] = "0"
            os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
            # Enable zero-materialization K=5 dense prefill WMMA strictly for ERNIE-5.5
            # (eliminates ~160 GB BF16 weight round-trip per prefill chunk across 43 layers!)
            if os.environ.get("ERNIE_DENSE_PREFILL_WMMA", "1") == "1":
                try:
                    import htr.ops as _htr_ops
                    _htr_ops.DENSE_PREFILL_WMMA = True
                    _htr_ops.DENSE_PREFILL_WMMA_MIN_M = int(
                        os.environ.get("ERNIE_DENSE_PREFILL_WMMA_MIN_M", "33")
                    )
                    _htr_ops.DENSE_PREFILL_WMMA_MAX_M = int(
                        os.environ.get("ERNIE_DENSE_PREFILL_WMMA_MAX_M", "4096")
                    )
                except Exception:
                    pass
            return orig_init(self, *args, **kwargs)
        _init_with_ple_guard._ernie5_ple_guard = True  # type: ignore[attr-defined]
        Ernie5_5Config.__init__ = _init_with_ple_guard

    _CONFIG_REGISTRY.setdefault(ERNIE5_MODEL_TYPE, Ernie5_5Config)


# Wave 45: thread-local handoff from Ernie5_5HcaAttention._fused_qnorm_rope_kv_insert (pad_to=0) -> hca_prefill FUSE_QNR
_HCA_UNNORMED_Q_CTX: list = [None]


def _patch_rocm_paged_mqa_logits_triton() -> None:
    """Enable graph-safe Split-KV Triton paged MQA logits on gfx1151 (Strix Halo)."""
    try:
        import vllm.v1.attention.ops.rocm_aiter_mla_sparse as rmod
    except Exception:
        return
    orig = getattr(rmod, "rocm_fp8_paged_mqa_logits", None)
    triton_fn = getattr(rmod, "rocm_fp8_paged_mqa_logits_triton", None)
    if orig is None or triton_fn is None or getattr(orig, "_ernie5_gfx1151_triton", False):
        return

    @functools.wraps(orig)
    def _rocm_fp8_paged_mqa_logits_fast(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        *,
        compress_ratio: int = 1,
    ):
        if (
            not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
            and kv_cache_fp8.shape[1] >= 16
            and kv_cache_fp8.shape[1] % 16 == 0
        ):
            if q_fp8.is_cuda and q_fp8.dim() == 4 and q_fp8.shape[2] == 64 and q_fp8.shape[3] == 128:
                from .fast_ops import get_dsa_attn
                ext = get_dsa_attn()
                if ext is not None and hasattr(ext, "fp8_paged_mqa_logits_decode"):
                    import torch
                    from vllm.v1.worker.workspace import current_workspace_manager
                    B_dec, next_n_dec = q_fp8.shape[0], q_fp8.shape[1]
                    rows = B_dec * next_n_dec
                    if os.environ.get("ERNIE_FLASHINDEXER_DECODE", "1") == "1":
                        from .flashindexer import (
                            flashindexer_select_heads_rocm,
                            get_active_flashindexer,
                            slice_hidden_for_weights,
                        )
                        fi_ctx = get_active_flashindexer()
                        if fi_ctx is not None and weights.shape[-1] == 64 and weights.numel() == rows * 64:
                            fi_indexer, fi_hidden, fi_base_weights = fi_ctx
                            if getattr(fi_indexer, "linear_gate", None) is not None and fi_hidden.shape[0] >= rows:
                                w_2d = weights.reshape(rows, 64)
                                if w_2d.untyped_storage().data_ptr() == fi_base_weights.untyped_storage().data_ptr():
                                    h_dec = slice_hidden_for_weights(fi_hidden, fi_base_weights, w_2d)
                                else:
                                    h_dec = fi_hidden[:rows]
                                q_sel, w_sel = flashindexer_select_heads_rocm(
                                    q_fp8.reshape(rows, 64, 128),
                                    w_2d,
                                    fi_indexer.linear_gate.weight,
                                    fi_indexer.flashindexer_bias,
                                    h_dec,
                                    topk_heads=getattr(fi_indexer, "flashindexer_topk", 8),
                                )
                                q_fp8 = q_sel.view(B_dec, next_n_dec, -1, 128)
                                weights = w_sel
                    (out_logits,) = current_workspace_manager().get_simultaneous(
                        ((rows, max_model_len), torch.float32),
                    )
                    if kv_cache_fp8.shape[-1] == 68 and hasattr(ext, "fp8_mxfp4_paged_mqa_logits_decode"):
                        ext.fp8_mxfp4_paged_mqa_logits_decode(
                            q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                            out_logits, int(max_model_len),
                        )
                        return out_logits
                    is_shuffle = (kv_cache_fp8.shape[1] > 1) and (compress_ratio != 4)
                    ext.fp8_paged_mqa_logits_decode(
                        q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                        out_logits, int(max_model_len), bool(is_shuffle),
                    )
                    return out_logits
            if kv_cache_fp8.shape[1] >= 64 and kv_cache_fp8.shape[1] % 64 == 0 and compress_ratio == 4:
                return triton_fn(
                    q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
                )
        return orig(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            compress_ratio=compress_ratio,
        )

    _rocm_fp8_paged_mqa_logits_fast._ernie5_gfx1151_triton = True  # type: ignore[attr-defined]
    rmod.rocm_fp8_paged_mqa_logits = _rocm_fp8_paged_mqa_logits_fast

    # Opt-in ERNIE_INDEXER_NOBIN0=1: 2-pass sampled-anchor nobin0 radix top-K (K<=2048)
    # Replaces aiter top_k_per_row_{decode,prefill} + eliminates separate _localize_aiter_prefill_topk!
    # Silicon-gated on rows >= 32 (40-CU saturation: 1.57x-3.28x win) or W <= 48000 (2.03x win at 16K)!
    if os.environ.get("ERNIE_INDEXER_NOBIN0", "0") == "1":
        orig_tk_dec = getattr(rmod, "_launch_aiter_top_k_per_row_decode", None)
        if orig_tk_dec is not None and not getattr(orig_tk_dec, "_ernie5_nobin0", False):
            @functools.wraps(orig_tk_dec)
            def _launch_topk_decode_nobin0(top_k_per_row_decode, logits, seq_lens, indices, topk_tokens):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and logits.is_cuda
                    and logits.dtype == torch.float32
                    and indices.dtype == torch.int32
                    and 1 <= int(topk_tokens) <= 2048
                    and (logits.shape[0] >= 32 or logits.shape[1] <= 48000)
                ):
                    from .fast_ops import get_dsa_attn
                    ext = get_dsa_attn()
                    if ext is not None and hasattr(ext, "dsa_topk_per_row_decode"):
                        ext.dsa_topk_per_row_decode(logits, seq_lens, indices, int(topk_tokens))
                        return
                return orig_tk_dec(top_k_per_row_decode, logits, seq_lens, indices, topk_tokens)

            _launch_topk_decode_nobin0._ernie5_nobin0 = True  # type: ignore[attr-defined]
            rmod._launch_aiter_top_k_per_row_decode = _launch_topk_decode_nobin0

        orig_tk_pref = getattr(rmod, "_launch_aiter_top_k_per_row_prefill", None)
        if orig_tk_pref is not None and not getattr(orig_tk_pref, "_ernie5_nobin0", False):
            @functools.wraps(orig_tk_pref)
            def _launch_topk_prefill_nobin0(top_k_per_row_prefill, logits, row_starts, row_ends, indices, topk_tokens):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and logits.is_cuda
                    and logits.dtype == torch.float32
                    and indices.dtype == torch.int32
                    and 1 <= int(topk_tokens) <= 2048
                    and (logits.shape[0] >= 32 or logits.shape[1] <= 48000)
                ):
                    from .fast_ops import get_dsa_attn
                    ext = get_dsa_attn()
                    if ext is not None and hasattr(ext, "dsa_topk_per_row_prefill"):
                        ext.dsa_topk_per_row_prefill(
                            logits, row_starts, row_ends, indices, int(topk_tokens), True
                        )
                        return
                return orig_tk_pref(top_k_per_row_prefill, logits, row_starts, row_ends, indices, topk_tokens)

            _launch_topk_prefill_nobin0._ernie5_nobin0 = True  # type: ignore[attr-defined]
            rmod._launch_aiter_top_k_per_row_prefill = _launch_topk_prefill_nobin0

    _orig_max_dec = getattr(rmod, "_max_decode_logits_rows", None)
    if _orig_max_dec is not None and not getattr(_orig_max_dec, "_ernie5_max_decode_rows_patched", False):
        @functools.wraps(_orig_max_dec)
        def _max_decode_logits_rows_fixed(num_batched_tokens: int) -> int:
            res = _orig_max_dec(num_batched_tokens)
            cached = getattr(rmod, "_ernie5_max_decode_rows", None)
            if cached and cached > 0:
                return min(int(res), int(cached))
            return res
        _max_decode_logits_rows_fixed._ernie5_max_decode_rows_patched = True  # type: ignore[attr-defined]
        rmod._max_decode_logits_rows = _max_decode_logits_rows_fixed

    # Also replace slow fp8_mqa_logits_torch prefill fallback on gfx1151 with native WMMA HIP kernel
    orig_pref = getattr(rmod, "rocm_fp8_mqa_logits", None)
    if orig_pref is not None and not getattr(orig_pref, "_ernie5_gfx1151_hip", False):
        @functools.wraps(orig_pref)
        def _rocm_fp8_mqa_logits_hip(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
            from .flashindexer import (
                flashindexer_select_heads_rocm,
                get_active_flashindexer,
                slice_hidden_for_weights,
            )
            fi_ctx = get_active_flashindexer()
            if fi_ctx is not None and q.dim() == 3 and q.shape[1] == 64:
                fi_indexer, fi_hidden, fi_base_weights = fi_ctx
                if getattr(fi_indexer, "linear_gate", None) is not None:
                    h_chunk = slice_hidden_for_weights(fi_hidden, fi_base_weights, weights)
                    q, weights = flashindexer_select_heads_rocm(
                        q,
                        weights,
                        fi_indexer.linear_gate.weight,
                        fi_indexer.flashindexer_bias,
                        h_chunk,
                        topk_heads=getattr(fi_indexer, "flashindexer_topk", 8),
                    )
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and q.is_cuda
                and q.dim() == 3
                and q.shape[1] in (64, 8)
                and q.shape[2] == 128
            ):
                from .fast_ops import get_dsa_attn
                ext = get_dsa_attn()
                if ext is not None:
                    k_fp8, k_scale = kv
                    return ext.fp8_mqa_logits_prefill(
                        q, k_fp8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke
                    )
            return orig_pref(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)

        _rocm_fp8_mqa_logits_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.rocm_fp8_mqa_logits = _rocm_fp8_mqa_logits_hip

    # Also replace Triton indexer_k_quant_and_cache_triton (6x/tok) with Wave32 HIP
    orig_ikq = getattr(rmod, "indexer_k_quant_and_cache_triton", None)
    if orig_ikq is not None and not getattr(orig_ikq, "_ernie5_gfx1151_hip", False):
        @functools.wraps(orig_ikq)
        def _indexer_k_quant_and_cache_hip(
            k, kv_cache, slot_mapping, quant_block_size, scale_fmt,
            block_tile_size=16, head_tile_size=16,
        ):
            import torch
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and k.is_cuda
                and k.dim() == 2
                and k.shape[1] == 128
                and k.dtype == torch.bfloat16
                and block_tile_size == 16
                and head_tile_size == 16
                and kv_cache.dtype == torch.uint8
            ):
                from .fast_ops import get_fast_ops
                fops = get_fast_ops()
                if fops is not None and hasattr(fops, "indexer_k_quant_and_cache"):
                    if kv_cache.shape[-1] == 68 and hasattr(fops, "indexer_k_quant_and_cache_mxfp4"):
                        fops.indexer_k_quant_and_cache_mxfp4(
                            k, kv_cache, slot_mapping, int(kv_cache.shape[1])
                        )
                        return
                    fops.indexer_k_quant_and_cache(
                        k, kv_cache, slot_mapping, int(kv_cache.shape[1]), scale_fmt == "ue8m0"
                    )
                    return
            return orig_ikq(
                k, kv_cache, slot_mapping, quant_block_size, scale_fmt,
                block_tile_size=block_tile_size, head_tile_size=head_tile_size,
            )

        _indexer_k_quant_and_cache_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.indexer_k_quant_and_cache_triton = _indexer_k_quant_and_cache_hip

    # Also replace Triton cp_gather_indexer_k_quant_cache_triton (6x/prefill) with 128-bit Wave32 HIP
    orig_cpg = getattr(rmod, "cp_gather_indexer_k_quant_cache_triton", None)
    if orig_cpg is not None and not getattr(orig_cpg, "_ernie5_gfx1151_hip", False):
        @functools.wraps(orig_cpg)
        def _cp_gather_indexer_hip(
            k_cache, k_fp8, k_fp8_scale, block_table, cu_seqlen, token_to_seq,
            block_tile_size=16, head_tile_size=16, cache_layout=None,
        ):
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and k_cache.is_cuda
                and k_fp8.is_cuda
                and k_fp8.dim() == 2
                and k_fp8.shape[1] == 128
                and block_tile_size == 16
                and head_tile_size == 16
            ):
                from .fast_ops import get_fast_ops
                fops = get_fast_ops()
                if fops is not None and hasattr(fops, "cp_gather_indexer_k_quant_cache"):
                    bs = int(k_cache.shape[1])
                    if k_cache.shape[-1] == 68 and hasattr(fops, "cp_gather_indexer_k_mxfp4_to_fp8"):
                        fops.cp_gather_indexer_k_mxfp4_to_fp8(
                            k_cache, k_fp8, k_fp8_scale, block_table, cu_seqlen, token_to_seq, bs,
                        )
                        return
                    layout = ("NORMAL" if bs == 1 else "SHUFFLE") if cache_layout is None else cache_layout
                    fops.cp_gather_indexer_k_quant_cache(
                        k_cache, k_fp8, k_fp8_scale, block_table, cu_seqlen, token_to_seq,
                        bs, layout == "SHUFFLE",
                    )
                    return
            return orig_cpg(
                k_cache, k_fp8, k_fp8_scale, block_table, cu_seqlen, token_to_seq,
                block_tile_size=block_tile_size, head_tile_size=head_tile_size,
                cache_layout=cache_layout,
            )

        _cp_gather_indexer_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.cp_gather_indexer_k_quant_cache_triton = _cp_gather_indexer_hip

    # Also route HCA sparse decode (448 nope + 64 rope) to native Wave32 WMMA Split-KV HIP kernel
    # (fixes missing inv-RoPE + 90% idle CUs + 37x redundant FP32 alloc/copy on gfx1151!)
    orig_dec = getattr(rmod, "rocm_sparse_attn_decode", None)
    if orig_dec is not None and not getattr(orig_dec, "_ernie5_gfx1151_hip", False):
        def _get_hca_scratch(dev, T, H):
            from .fast_ops import get_split_kv_scratch
            return get_split_kv_scratch(dev, T, H=H, S=20 if T <= 2 else 8, D=512)

        @functools.wraps(orig_dec)
        def _rocm_sparse_attn_decode_hip(
            q,
            kv_cache,
            swa_k_cache,
            swa_only,
            topk_indices,
            topk_lens,
            swa_indices,
            swa_lens,
            swa_ragged_indices,
            swa_ragged_indptr,
            topk_ragged_indices,
            topk_ragged_indptr,
            attn_sink,
            scale,
            head_dim,
            nope_head_dim,
            rope_head_dim,
            output,
            extra_cache_nan_free=False,
            adaptive_splits=False,
            inv_rope_positions=None,
            inv_rope_cos_sin_cache=None,
        ):
            import torch
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and q.is_cuda
                and q.dtype == torch.bfloat16
                and output.dtype == torch.bfloat16
                and swa_k_cache.dtype == torch.uint8
                and head_dim == 512
                and nope_head_dim == 448
                and rope_head_dim == 64
            ):
                from .fast_ops import get_hca_attn
                ext = get_hca_attn()
                if ext is not None:
                    m_idx, m_ip = swa_ragged_indices, swa_ragged_indptr
                    if m_idx is None or m_ip is None:
                        main_in = swa_indices.reshape(swa_indices.shape[0], -1)
                        m_idx, m_ip = rmod.build_ragged_indices_from_dense(
                            main_in,
                            swa_lens if swa_lens is not None else (main_in >= 0).sum(dim=-1, dtype=torch.int32),
                            num_rows=swa_k_cache.shape[0] * swa_k_cache.shape[1],
                        )
                    e_cache = None
                    e_idx, e_ip = None, None
                    if not swa_only and kv_cache is not None:
                        e_cache = kv_cache
                        e_idx, e_ip = topk_ragged_indices, topk_ragged_indptr
                        if (e_idx is None or e_ip is None) and topk_indices is not None:
                            ext_in = topk_indices.reshape(topk_indices.shape[0], -1)
                            e_idx, e_ip = rmod.build_ragged_indices_from_dense(
                                ext_in,
                                topk_lens if topk_lens is not None else (ext_in >= 0).sum(dim=-1, dtype=torch.int32),
                                num_rows=kv_cache.shape[0] * kv_cache.shape[1],
                            )
                    T, H = q.shape[0], q.shape[1]
                    po, pm, pl = _get_hca_scratch(q.device, T, H)
                    sink_arg = None if attn_sink is None else attn_sink[:H].contiguous()
                    is_fnuz = getattr(rmod.current_platform, "is_fp8_fnuz", lambda: False)()
                    ext.hca_decode(
                        q, swa_k_cache, m_idx, m_ip,
                        e_cache, e_idx, e_ip,
                        sink_arg, inv_rope_positions, inv_rope_cos_sin_cache,
                        output, po, pm, pl, float(scale), bool(is_fnuz),
                    )
                    return output.shape[0] if inv_rope_positions is not None else 0
            return orig_dec(
                q, kv_cache, swa_k_cache, swa_only,
                topk_indices, topk_lens, swa_indices, swa_lens,
                swa_ragged_indices, swa_ragged_indptr, topk_ragged_indices, topk_ragged_indptr,
                attn_sink, scale, head_dim, nope_head_dim, rope_head_dim, output,
                extra_cache_nan_free=extra_cache_nan_free, adaptive_splits=adaptive_splits,
                inv_rope_positions=inv_rope_positions, inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
            )

        _rocm_sparse_attn_decode_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.rocm_sparse_attn_decode = _rocm_sparse_attn_decode_hip

    # Wave 18A: Route HCA sparse prefill (D=512 BF16 KV) to dim3(512) 64-head Wave32 WMMA HIP
    # with fused register GPT-J inverse RoPE (eliminates standalone inv_rope_gptj_inplace = -47..54 ms / 37L!)
    _pref_rope_ctx = [None]   # active [base_ptr, row_bytes, positions, cs_cache, fused_rows]
    _pref_rot_done = [None]   # completed (base_ptr, row_bytes, num_rows) awaiting rocm_inverse_rope_rows_ skip

    orig_pref_attn = getattr(rmod, "rocm_sparse_attn_prefill", None)
    if orig_pref_attn is not None and not getattr(orig_pref_attn, "_ernie5_gfx1151_hip", False):
        def _get_hca_pref_scratch(dev, T, H):
            from .fast_ops import get_split_kv_scratch
            return get_split_kv_scratch(dev, T, H=H, S=8, D=512)

        @functools.wraps(orig_pref_attn)
        def _rocm_sparse_attn_prefill_hip(
            q,
            kv,
            indices,
            scale,
            head_dim,
            nope_head_dim,
            rope_head_dim,
            output,
            attn_sink=None,
            topk_length=None,
        ):
            import torch
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and q.is_cuda
                and q.dtype == torch.bfloat16
                and kv.dtype == torch.bfloat16
                and output.dtype == torch.bfloat16
                and head_dim == 512
                and nope_head_dim == 448
                and rope_head_dim == 64
            ):
                from .fast_ops import get_hca_attn
                ext = get_hca_attn()
                if ext is not None:
                    T, H = q.shape[0], q.shape[1]
                    po = pm = pl = None
                    if T <= 16 and T > 0:
                        po, pm, pl = _get_hca_pref_scratch(q.device, T, H)
                    sink_arg = None if attn_sink is None else attn_sink[:H].contiguous()
                    tl_arg = None if topk_length is None else topk_length.to(torch.int32).contiguous()
                    idx_arg = indices.to(torch.int32).contiguous() if (indices.dtype != torch.int32 or indices.stride(-1) != 1) else indices
                    rope_pos = None
                    rope_cs = None
                    ctx = _pref_rope_ctx[0]
                    if ctx is not None and H <= 64 and T > 0:
                        base_ptr, row_bytes, pos_all, cs_cache = ctx[0], ctx[1], ctx[2], ctx[3]
                        off_bytes = output.data_ptr() - base_ptr
                        if row_bytes > 0 and off_bytes >= 0 and (off_bytes % row_bytes) == 0:
                            r0 = off_bytes // row_bytes
                            if r0 + T <= pos_all.shape[0]:
                                rope_pos = pos_all[r0 : r0 + T]
                                rope_cs = cs_cache
                                ctx[4] += T
                    qnr_eps = -1.0
                    if ctx is not None and len(ctx) >= 6 and ctx[5] is not None and rope_pos is not None:
                        qb_ptr, q_rb, q_nr, q_eps = ctx[5]
                        q_off = q.data_ptr() - qb_ptr
                        if q_rb > 0 and q_off >= 0 and (q_off % q_rb) == 0:
                            qr0 = q_off // q_rb
                            if qr0 + T <= q_nr:
                                qnr_eps = q_eps
                    if rope_pos is not None:
                        if qnr_eps >= 0.0:
                            ext.hca_prefill(
                                q, kv, idx_arg, tl_arg, sink_arg, output, po, pm, pl, float(scale),
                                rope_pos, rope_cs, float(qnr_eps),
                            )
                        else:
                            ext.hca_prefill(
                                q, kv, idx_arg, tl_arg, sink_arg, output, po, pm, pl, float(scale),
                                rope_pos, rope_cs,
                            )
                    else:
                        ext.hca_prefill(
                            q, kv, idx_arg, tl_arg, sink_arg, output, po, pm, pl, float(scale)
                        )
                    return output
            return orig_pref_attn(
                q=q, kv=kv, indices=indices, scale=scale, head_dim=head_dim,
                nope_head_dim=nope_head_dim, rope_head_dim=rope_head_dim,
                output=output, attn_sink=attn_sink, topk_length=topk_length,
            )

        _rocm_sparse_attn_prefill_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.rocm_sparse_attn_prefill = _rocm_sparse_attn_prefill_hip

    # Hook DeepseekV4ROCMAiterMLAAttention._forward_prefill so prefill fuses inv_rope into hca_prefill
    try:
        import vllm.models.deepseek_v4.amd.rocm as _dsv4_rocm_pref
        _attn_cls = getattr(_dsv4_rocm_pref, "DeepseekV4ROCMAiterMLAAttention", None)
        _orig_fwd_pref = getattr(_attn_cls, "_forward_prefill", None) if _attn_cls is not None else None
        if _orig_fwd_pref is not None and not getattr(_orig_fwd_pref, "_ernie5_gfx1151_hip", False):
            @functools.wraps(_orig_fwd_pref)
            def _forward_prefill_fused_rope(
                self,
                q,
                positions,
                compressed_k_cache,
                swa_k_cache,
                output,
                attn_metadata,
                swa_metadata,
            ):
                _pref_rot_done[0] = None
                cs = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
                can_fuse = (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and getattr(self, "_wo_a_fp8_weight", None) is None
                    and getattr(self, "rope_head_dim", 0) == 64
                    and positions is not None
                    and cs is not None
                    and output is not None
                    and output.shape[0] > 0
                    and q.shape[1] <= 64
                )
                if not can_fuse:
                    return _orig_fwd_pref(
                        self, q, positions, compressed_k_cache, swa_k_cache,
                        output, attn_metadata, swa_metadata,
                    )
                row_bytes = output.stride(0) * output.element_size()
                qnr_ctx = _HCA_UNNORMED_Q_CTX[0]
                _HCA_UNNORMED_Q_CTX[0] = None
                if qnr_ctx is not None and q.data_ptr() != qnr_ctx[0]:
                    qnr_ctx = None
                ctx = [output.data_ptr(), row_bytes, positions, cs, 0, qnr_ctx]
                _pref_rope_ctx[0] = ctx
                try:
                    ret = _orig_fwd_pref(
                        self, q, positions, compressed_k_cache, swa_k_cache,
                        output, attn_metadata, swa_metadata,
                    )
                finally:
                    _pref_rope_ctx[0] = None
                if ctx[4] == output.shape[0]:
                    _pref_rot_done[0] = (ctx[0], row_bytes, output.shape[0])
                return ret

            _forward_prefill_fused_rope._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            _attn_cls._forward_prefill = _forward_prefill_fused_rope
            # Ensure rocm module's bound reference to rocm_sparse_attn_prefill also points to our HIP wrapper
            if getattr(_dsv4_rocm_pref, "rocm_sparse_attn_prefill", None) is not rmod.rocm_sparse_attn_prefill:
                _dsv4_rocm_pref.rocm_sparse_attn_prefill = rmod.rocm_sparse_attn_prefill
    except Exception:
        pass

    # Replace in-place inverse GPT-J RoPE Triton kernel (which copied 448 unchanged NoPE dims = 87.5% wasted traffic)
    orig_inv_rope = getattr(rmod, "rocm_inverse_rope_rows_", None)
    if orig_inv_rope is not None and not getattr(orig_inv_rope, "_ernie5_gfx1151_hip", False):
        @functools.wraps(orig_inv_rope)
        def _rocm_inverse_rope_rows_hip(o, positions, cos_sin_cache, rope_head_dim):
            import torch
            done = _pref_rot_done[0]
            _pref_rot_done[0] = None
            if o.shape[0] == 0:
                return
            if done is not None:
                pref_ptr, row_bytes, pref_rows = done
                o_ptr = o.data_ptr()
                o_rb = o.stride(0) * o.element_size()
                if o_rb == row_bytes and o_ptr <= pref_ptr:
                    o_end = o_ptr + o.shape[0] * o_rb
                    pref_end = pref_ptr + pref_rows * row_bytes
                    if o_end == pref_end:
                        unfused = (pref_ptr - o_ptr) // o_rb
                        if unfused == 0:
                            return
                        o = o[:unfused]
                        positions = positions[:unfused]
            if (
                not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                and o.is_cuda
                and o.dtype == torch.bfloat16
                and o.stride(-1) == 1
                and rope_head_dim == 64
            ):
                from .fast_ops import get_fast_ops
                fops = get_fast_ops()
                if fops is not None:
                    fops.inv_rope_gptj_inplace(o, positions, cos_sin_cache, int(rope_head_dim))
                    return
            return orig_inv_rope(o, positions, cos_sin_cache, rope_head_dim)

        _rocm_inverse_rope_rows_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
        rmod.rocm_inverse_rope_rows_ = _rocm_inverse_rope_rows_hip
        try:
            import vllm.models.deepseek_v4.amd.rocm as _dsv4_rocm_inv
            _dsv4_rocm_inv.rocm_inverse_rope_rows_ = _rocm_inverse_rope_rows_hip
        except Exception:
            pass

    # Replace Triton dequantize_and_gather_k_cache (74x/prefill across 37 HCA layers) with Wave32 HIP
    try:
        import vllm.models.deepseek_v4.amd.rocm as dsv4_rocm
        orig_dqg = getattr(dsv4_rocm, "dequantize_and_gather_k_cache", None)
        if orig_dqg is not None and not getattr(orig_dqg, "_ernie5_gfx1151_hip", False):
            @functools.wraps(orig_dqg)
            def _dq_gather_hip(
                out, k_cache, seq_lens, block_table,
                gather_lens=None, block_size=64, offset=0, use_fnuz=False,
            ):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and out.is_cuda
                    and out.dim() == 3
                    and out.shape[2] == 512
                    and out.dtype == torch.bfloat16
                    and k_cache.dtype == torch.uint8
                ):
                    from .fast_ops import get_hca_attn
                    ext = get_hca_attn()
                    if ext is not None and hasattr(ext, "dequant_gather_ue8m0_kv"):
                        ext.dequant_gather_ue8m0_kv(
                            out, k_cache, seq_lens, block_table, gather_lens,
                            int(block_size), int(offset), bool(use_fnuz),
                        )
                        return
                return orig_dqg(
                    out, k_cache, seq_lens=seq_lens, gather_lens=gather_lens,
                    block_table=block_table, block_size=block_size,
                    offset=offset, use_fnuz=use_fnuz,
                )

            _dq_gather_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            dsv4_rocm.dequantize_and_gather_k_cache = _dq_gather_hip

        # Replace torch.full + Triton _combine_topk_swa_indices_kernel (37x/prefill) with 1-pass Wave32 HIP
        orig_comb = getattr(dsv4_rocm, "combine_topk_swa_indices", None)
        if orig_comb is not None and not getattr(orig_comb, "_ernie5_gfx1151_hip", False):
            align = int(getattr(dsv4_rocm, "_SPARSE_PREFILL_TOPK_ALIGNMENT", 128))

            @functools.wraps(orig_comb)
            def _combine_topk_swa_hip(
                topk_indices, query_start_loc, seq_lens, gather_lens,
                window_size, compress_ratio, topk, M, N,
                max_image_tokens=0, left_visible=None, right_visible=None,
            ):
                if (left_visible is None) != (right_visible is None):
                    raise ValueError("left_visible and right_visible must be provided together")
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and topk_indices.is_cuda
                ):
                    from .fast_ops import get_hca_attn
                    ext = get_hca_attn()
                    if ext is not None and hasattr(ext, "combine_topk_swa_indices"):
                        swa_width = int(window_size) + int(max_image_tokens)
                        combined_topk = ((int(topk) + swa_width + align - 1) // align) * align
                        out = ext.combine_topk_swa_indices(
                            topk_indices, query_start_loc, seq_lens, gather_lens,
                            left_visible, right_visible,
                            int(window_size), int(compress_ratio), int(topk),
                            int(M), int(N), swa_width, combined_topk,
                        )
                        return out[0], out[1]
                return orig_comb(
                    topk_indices, query_start_loc, seq_lens, gather_lens,
                    window_size, compress_ratio, topk, M, N,
                    max_image_tokens=max_image_tokens,
                    left_visible=left_visible, right_visible=right_visible,
                )

            _combine_topk_swa_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            dsv4_rocm.combine_topk_swa_indices = _combine_topk_swa_hip

        # Replace 2 Triton kernels + cumsum in compute_global_topk_ragged_indices_and_indptr (decode metadata)
        orig_gtr = getattr(dsv4_rocm, "compute_global_topk_ragged_indices_and_indptr", None)
        if orig_gtr is not None and not getattr(orig_gtr, "_ernie5_gfx1151_hip", False):
            @functools.wraps(orig_gtr)
            def _compute_global_topk_ragged_hip(
                topk_indices, token_to_req_indices, block_table, block_size, is_valid_token,
            ):
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and topk_indices.is_cuda
                ):
                    from .fast_ops import get_hca_attn
                    ext = get_hca_attn()
                    if ext is not None and hasattr(ext, "compute_global_topk_ragged"):
                        out = ext.compute_global_topk_ragged(
                            topk_indices, token_to_req_indices, block_table,
                            int(block_size), is_valid_token,
                        )
                        return out[0], out[1], out[2]
                return orig_gtr(
                    topk_indices, token_to_req_indices, block_table, block_size, is_valid_token,
                )

            _compute_global_topk_ragged_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            dsv4_rocm.compute_global_topk_ragged_indices_and_indptr = _compute_global_topk_ragged_hip
    except Exception:
        pass

    # Also patch DeepseekCompressor's _SAVE_PARTIAL_STATES_KERNEL to native HIP (supports BF16 input directly!)
    try:
        import vllm.models.deepseek_v4.compressor as comp_mod
        orig_sps = getattr(comp_mod, "_SAVE_PARTIAL_STATES_KERNEL", None)
        if orig_sps is not None and not getattr(orig_sps, "_ernie5_gfx1151_hip", False):
            def _save_partial_states_hip(
                *, kv, score, ape, positions, state_cache, slot_mapping,
                block_size, state_width, compress_ratio, pdl_kwargs=None,
            ):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and kv.is_cuda
                    and kv.stride(1) == 1
                    and score.stride(1) == 1
                    and (kv.shape[1] % 4 == 0)
                    and ape.dtype == torch.float32
                    and state_cache.dtype == torch.float32
                ):
                    from .fast_ops import get_fast_ops
                    fops = get_fast_ops()
                    if fops is not None:
                        fops.save_partial_states(
                            kv, score, ape, positions, state_cache, slot_mapping,
                            int(block_size), int(state_width), int(compress_ratio),
                        )
                        return
                return orig_sps(
                    kv=kv.float() if kv.dtype != torch.float32 else kv,
                    score=score.float() if score.dtype != torch.float32 else score,
                    ape=ape, positions=positions, state_cache=state_cache,
                    slot_mapping=slot_mapping, block_size=block_size,
                    state_width=state_width, compress_ratio=compress_ratio,
                    pdl_kwargs=pdl_kwargs or {},
                )

            _save_partial_states_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            # Preserve register_warmup attribute if called during model init
            if hasattr(orig_sps, "register_warmup"):
                _save_partial_states_hip.register_warmup = orig_sps.register_warmup  # type: ignore[attr-defined]
            comp_mod._SAVE_PARTIAL_STATES_KERNEL = _save_partial_states_hip

        # Also replace Triton compress_norm_rope_store_triton (37x/tok inside FULL HIP graphs!)
        orig_comp = getattr(comp_mod, "compress_norm_rope_store_triton", None)
        if orig_comp is not None and not getattr(orig_comp, "_ernie5_gfx1151_hip", False):
            @functools.wraps(orig_comp)
            def _compress_norm_rope_store_hip(
                state_cache, num_actual, token_to_req_indices, positions, slot_mapping,
                block_table, block_size, state_width, cos_sin_cache, kv_cache,
                k_cache_metadata, pdl_kwargs, head_dim, rope_head_dim, compress_ratio,
                overlap, use_fp4_cache, rms_norm_weight, rms_norm_eps,
                quant_block, token_stride, scale_dim,
            ):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and head_dim == 512
                    and rope_head_dim == 64
                    and compress_ratio == 128
                    and not overlap
                    and not use_fp4_cache
                    and state_cache.is_cuda
                    and state_cache.dtype == torch.float32
                    and kv_cache.dtype == torch.uint8
                ):
                    from .fast_ops import get_fast_ops
                    fops = get_fast_ops()
                    if fops is not None and hasattr(fops, "compress_norm_rope_store_c128"):
                        fops.compress_norm_rope_store_c128(
                            state_cache, int(num_actual), token_to_req_indices, positions,
                            slot_mapping, block_table, int(block_size), int(state_width),
                            rms_norm_weight, float(rms_norm_eps), cos_sin_cache,
                            kv_cache, k_cache_metadata.slot_mapping, int(kv_cache.shape[1]),
                        )
                        return
                return orig_comp(
                    state_cache=state_cache, num_actual=num_actual,
                    token_to_req_indices=token_to_req_indices, positions=positions,
                    slot_mapping=slot_mapping, block_table=block_table,
                    block_size=block_size, state_width=state_width,
                    cos_sin_cache=cos_sin_cache, kv_cache=kv_cache,
                    k_cache_metadata=k_cache_metadata, pdl_kwargs=pdl_kwargs,
                    head_dim=head_dim, rope_head_dim=rope_head_dim,
                    compress_ratio=compress_ratio, overlap=overlap,
                    use_fp4_cache=use_fp4_cache, rms_norm_weight=rms_norm_weight,
                    rms_norm_eps=rms_norm_eps, quant_block=quant_block,
                    token_stride=token_stride, scale_dim=scale_dim,
                )

            _compress_norm_rope_store_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            comp_mod.compress_norm_rope_store_triton = _compress_norm_rope_store_hip

        # Also replace prefill 2-stage Triton compressor (37x/chunk!) with single-pass Wave32 HIP
        orig_comp2 = getattr(comp_mod, "compress_norm_rope_store_two_stage_triton", None)
        if orig_comp2 is not None and not getattr(orig_comp2, "_ernie5_gfx1151_hip", False):
            @functools.wraps(orig_comp2)
            def _compress_norm_rope_store_two_stage_hip(
                state_cache, num_actual, token_to_req_indices, positions, slot_mapping,
                block_table, block_size, state_width, cos_sin_cache, kv_cache,
                k_cache_metadata, pdl_kwargs, head_dim, rope_head_dim, compress_ratio,
                overlap, use_fp4_cache, rms_norm_weight, rms_norm_eps,
                quant_block, token_stride, scale_dim, num_decode_tokens, compress_scratch,
            ):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and head_dim == 512
                    and rope_head_dim == 64
                    and compress_ratio == 128
                    and not overlap
                    and not use_fp4_cache
                    and state_cache.is_cuda
                    and state_cache.dtype == torch.float32
                    and kv_cache.dtype == torch.uint8
                ):
                    from .fast_ops import get_fast_ops
                    fops = get_fast_ops()
                    if fops is not None and hasattr(fops, "compress_norm_rope_store_c128"):
                        fops.compress_norm_rope_store_c128(
                            state_cache, int(num_actual), token_to_req_indices, positions,
                            slot_mapping, block_table, int(block_size), int(state_width),
                            rms_norm_weight, float(rms_norm_eps), cos_sin_cache,
                            kv_cache, k_cache_metadata.slot_mapping, int(kv_cache.shape[1]),
                        )
                        return
                return orig_comp2(
                    state_cache=state_cache, num_actual=num_actual,
                    token_to_req_indices=token_to_req_indices, positions=positions,
                    slot_mapping=slot_mapping, block_table=block_table,
                    block_size=block_size, state_width=state_width,
                    cos_sin_cache=cos_sin_cache, kv_cache=kv_cache,
                    k_cache_metadata=k_cache_metadata, pdl_kwargs=pdl_kwargs,
                    head_dim=head_dim, rope_head_dim=rope_head_dim,
                    compress_ratio=compress_ratio, overlap=overlap,
                    use_fp4_cache=use_fp4_cache, rms_norm_weight=rms_norm_weight,
                    rms_norm_eps=rms_norm_eps, quant_block=quant_block,
                    token_stride=token_stride, scale_dim=scale_dim,
                    num_decode_tokens=num_decode_tokens, compress_scratch=compress_scratch,
                )

            _compress_norm_rope_store_two_stage_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            comp_mod.compress_norm_rope_store_two_stage_triton = _compress_norm_rope_store_two_stage_hip
    except Exception:
        pass

    # Replace Triton fused_q_kv_rmsnorm (40x/tok: 37 HCA + 3 DSpark!) with Wave32 HIP
    try:
        import vllm.models.deepseek_v4.attention as dsv4_attn_mod
        orig_qkv_norm = getattr(dsv4_attn_mod, "fused_q_kv_rmsnorm", None)
        if orig_qkv_norm is not None and not getattr(orig_qkv_norm, "_ernie5_gfx1151_hip", False):
            @functools.wraps(orig_qkv_norm)
            def _fused_q_kv_rmsnorm_hip(qr, kv, q_weight, kv_weight, eps):
                import torch
                if (
                    not (getattr(rmod, "_ON_GFX950", False) or getattr(rmod, "_ON_GFX942", False))
                    and qr.is_cuda
                    and qr.dim() == 2
                    and kv.dim() == 2
                    and qr.shape[1] == 1024
                    and kv.shape[1] == 512
                    and qr.dtype == torch.bfloat16
                    and kv.dtype == torch.bfloat16
                    and q_weight.dtype == torch.bfloat16
                    and kv_weight.dtype == torch.bfloat16
                    and qr.stride(-1) == 1
                    and kv.stride(-1) == 1
                ):
                    from .fast_ops import get_fast_ops
                    fops = get_fast_ops()
                    if fops is not None and hasattr(fops, "fused_q_kv_rmsnorm"):
                        out = fops.fused_q_kv_rmsnorm(qr, kv, q_weight, kv_weight, float(eps))
                        return out[0], out[1]
                return orig_qkv_norm(qr, kv, q_weight, kv_weight, eps)

            _fused_q_kv_rmsnorm_hip._ernie5_gfx1151_hip = True  # type: ignore[attr-defined]
            dsv4_attn_mod.fused_q_kv_rmsnorm = _fused_q_kv_rmsnorm_hip
    except Exception:
        pass


def _patch_breakable_cudagraph() -> None:
    import vllm.config.vllm as vllm_config_mod

    vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset(
        vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
        | {"Ernie5_5_MoeForCausalLM", ERNIE5_DSPARK_ARCH}
    )
    vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()


def _patch_arch_config_convertors() -> None:
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
        ModelArchConfigConvertorBase,
    )

    class Ernie5_5ModelArchConfigConvertor(ModelArchConfigConvertorBase):
        def is_deepseek_mla(self) -> bool:
            if hasattr(self.hf_text_config, "compress_ratios"):
                return getattr(self.hf_text_config, "head_dim", None) is not None
            return getattr(self.hf_text_config, "kv_lora_rank", None) is not None

    MODEL_ARCH_CONFIG_CONVERTORS.setdefault(
        ERNIE5_MODEL_TYPE, Ernie5_5ModelArchConfigConvertor
    )


def _undo_dspark_rewrite(spec_config) -> None:
    """Restore ERNIE-5.5 DSpark draft arch, mask token & quantization after SpeculativeConfig.__post_init__."""
    from .config import Ernie5_5Config

    draft = spec_config.draft_model_config
    hf_config = draft.hf_config
    if spec_config.method != "dspark" or hf_config.architectures != ["DSparkDraftModel"]:
        return
    if ERNIE5_DSPARK_ARCH not in draft.architectures:
        if not isinstance(hf_config, Ernie5_5Config):
            return
        if hf_config.bundles_dspark_draft:
            hf_config.to_bundled_dspark_draft()
    hf_config.model_type = ERNIE5_MODEL_TYPE
    hf_config.architectures = [ERNIE5_DSPARK_ARCH]
    hf_config.first_k_dense_replace = 0
    if getattr(hf_config, "mask_token_id", None) is None:
        hf_config.mask_token_id = getattr(hf_config, "dspark_noise_token_id", 1024)
    if getattr(hf_config, "enable_confidence_head", None) is None:
        hf_config.enable_confidence_head = True
    # Keep draft's own HTR quantization_config
    draft.quantization = spec_config.quantization
    draft._verify_quantization()


def _patch_speculative_config() -> None:
    import vllm.config.speculative as spec_mod
    from vllm.config.speculative import SpeculativeConfig

    if ERNIE5_MTP_MODEL_TYPE not in get_args(spec_mod.MTPModelTypes):
        spec_mod.MTPModelTypes = Literal[  # type: ignore[misc]
            (*get_args(spec_mod.MTPModelTypes), ERNIE5_MTP_MODEL_TYPE)
        ]

    orig_update_arch = SpeculativeConfig.update_arch_
    if not getattr(orig_update_arch, "_ernie5_dspark", False):
        @functools.wraps(orig_update_arch)
        def update_arch_(self):
            _undo_dspark_rewrite(self)
            orig_update_arch(self)
        update_arch_._ernie5_dspark = True  # type: ignore[attr-defined]
        SpeculativeConfig.update_arch_ = update_arch_


def _patch_dspark_attention_backend() -> None:
    """Ensure DSpark draft model for ernie5_5_moe inherits target attention backend like deepseek_v4."""
    try:
        import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils
    except Exception:
        return
    orig = getattr(dspark_utils, "_resolve_dspark_attention_backend", None)
    if orig is None or getattr(orig, "_ernie5_dspark", False):
        return

    @functools.wraps(orig)
    def _resolve_wrapped(draft_model_config, spec_backend, target_backend):
        if (
            spec_backend is None
            and getattr(draft_model_config.hf_config, "model_type", None) == ERNIE5_MODEL_TYPE
        ):
            return target_backend
        return orig(draft_model_config, spec_backend, target_backend)

    _resolve_wrapped._ernie5_dspark = True  # type: ignore[attr-defined]
    dspark_utils._resolve_dspark_attention_backend = _resolve_wrapped


def _patch_htr_native_policy_for_dspark() -> None:
    """Allow method='dspark' through htr_native_policy.prepare_engine (Qwen3.8 MTP0/MTP3 untouched)."""
    try:
        import htr_native_policy as hnp
    except Exception:
        return
    orig = getattr(hnp, "prepare_engine", None)
    if orig is None or getattr(orig, "_ernie5_dspark", False):
        return

    def _is_ernie55_args(args) -> bool:
        import os as _os
        model = getattr(args, "model", None) or getattr(args, "model_tag", None) or ""
        if not isinstance(model, str) or not model:
            return False
        cfg_path = _os.path.join(model, "config.json")
        if _os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "rb") as _f:
                    raw = _f.read()
                return (b'"ernie5_5_moe"' in raw) or (b'"Ernie5_5_MoeForCausalLM"' in raw)
            except OSError:
                return False
        return "ernie-5.5" in model.lower() or "ernie5_5" in model.lower()

    def _apply_ernie55_auto_defaults(args) -> None:
        import json as _json
        import os as _os
        if _os.environ.get("ERNIE55_AUTO_DEFAULTS", "1") == "0":
            return
        if not _is_ernie55_args(args):
            return

        applied = {}
        # 1. Safe runtime env defaults (never override explicit user env)
        for _ek, _ev in (
            ("ERNIE_FLASHINDEXER_DECODE", "1"),
            ("ERNIE_DSPARK_DRAFT_FILTER", "1"),
            ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "128"),
            ("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.6"),
            ("OMP_NUM_THREADS", "1"),
            ("ERNIE_DSPARK_MARKOV_Q4", "1"),
            ("HTR_IDLE_TRIM_DELAY_S", "5.0"),
        ):
            if _ek not in _os.environ:
                _os.environ[_ek] = _ev
                applied[_ek] = _ev

        # 2. Auto-enable FlashIndexer H=8 when <model>/flashindexer/ weights exist on disk
        model = getattr(args, "model", None) or ""
        fi_dir = _os.path.join(model, "flashindexer") if isinstance(model, str) and model else ""
        has_fi = bool(
            fi_dir
            and _os.path.isdir(fi_dir)
            and any(fn.endswith(".safetensors") for fn in _os.listdir(fi_dir))
        )
        if has_fi:
            hfo = getattr(args, "hf_overrides", None)
            if hfo is None:
                args.hf_overrides = {"enable_flashindexer": True}
                applied["enable_flashindexer"] = True
            elif isinstance(hfo, dict) and "enable_flashindexer" not in hfo:
                hfo = dict(hfo)
                hfo["enable_flashindexer"] = True
                args.hf_overrides = hfo
                applied["enable_flashindexer"] = True

        # 2b. Auto concurrency-aware Dynamic SD for multi-request DSpark (mns >= 2 only;
        # leaves mns=1 1M NVFP4 production untouched; opt-out via ERNIE_DYNAMIC_DSPARK=0).
        mns = int(getattr(args, "max_num_seqs", None) or 1)
        spec = getattr(args, "speculative_config", None)
        if (
            mns >= 2
            and isinstance(spec, dict)
            and spec.get("method") == "dspark"
            and _os.environ.get("ERNIE_DYNAMIC_DSPARK", "1") != "0"
            and "num_speculative_tokens_per_batch_size" not in spec
            and not spec.get("enable_adaptive_verification")
        ):
            k = int(spec.get("num_speculative_tokens") or 5)
            tiers = None
            _tiers_env = _os.environ.get("ERNIE_DYNAMIC_DSPARK_TIERS")
            if _tiers_env:
                tiers = _json.loads(_tiers_env)
            elif k >= 4:
                tiers = [[1, 1, k], [2, 2, min(3, k)]]
                if mns >= 3:
                    tiers.append([3, mns, min(2, k)])
            elif k >= 3 and mns >= 3:
                tiers = [[1, 2, k], [3, mns, min(2, k)]]
            if tiers:
                spec = dict(spec)
                spec["num_speculative_tokens_per_batch_size"] = tiers
                args.speculative_config = spec
                applied["num_speculative_tokens_per_batch_size"] = tiers

        # 3. Default compilation_config.mode = 0 (NONE) & right-sized cudagraph_capture_sizes
        cc = getattr(args, "compilation_config", None)
        if cc is not None:
            if getattr(cc, "mode", None) is None:
                cc.mode = 0
                applied["cc_mode"] = 0
            if (
                getattr(cc, "cudagraph_capture_sizes", None) is None
                and not getattr(args, "enforce_eager", False)
            ):
                spec = getattr(args, "speculative_config", None)
                if isinstance(spec, dict) and spec.get("method") == "dspark":
                    k = int(spec.get("num_speculative_tokens") or 5)
                    dyn_tiers = spec.get("num_speculative_tokens_per_batch_size")
                    if spec.get("enable_adaptive_verification"):
                        base = set(range(1, k + 2))
                        if mns > 1:
                            base |= {mns, mns * (k + 1)}
                        sizes = sorted(base)
                    elif isinstance(dyn_tiers, list) and dyn_tiers:
                        base = {1, k, k + 1}
                        for row in dyn_tiers:
                            if isinstance(row, (list, tuple)) and len(row) == 3:
                                lo, hi, tk = int(row[0]), int(row[1]), int(row[2])
                                for b in range(max(1, lo), min(mns, hi) + 1):
                                    if b * (tk + 1) <= 48:
                                        base.add(b * (tk + 1))
                                    if tk > 0 and b * tk <= 48:
                                        base.add(b * tk)
                        sizes = sorted(base)
                    elif mns <= 1:
                        sizes = sorted({1, k, k + 1})
                    else:
                        sizes = sorted({1, mns, k, k + 1, mns * (k + 1)})
                else:
                    sizes = [s for s in (1, 2, 4, 8, 16) if s <= mns]
                    if mns not in sizes and mns <= 32:
                        sizes.append(mns)
                    sizes = sorted(sizes) or [1]
                cc.cudagraph_capture_sizes = sizes
                applied["cudagraph_capture_sizes"] = sizes

        if applied:
            print("ERNIE55_AUTO_DEFAULTS " + _json.dumps(applied, sort_keys=True), flush=True)

    @functools.wraps(orig)
    def prepare_engine_wrapped(args):
        _apply_ernie55_auto_defaults(args)
        spec = args.speculative_config
        if isinstance(spec, dict) and spec.get("method") == "dspark":
            args.speculative_config = None
            try:
                res = orig(args)
            finally:
                args.speculative_config = spec
            return res
        return orig(args)

    prepare_engine_wrapped._ernie5_dspark = True  # type: ignore[attr-defined]
    hnp.prepare_engine = prepare_engine_wrapped


_TEMP_PTR_TO_TOPKP: dict[int, tuple] = {}
_DSPARK_DUMMY_DEPTH = 0


def _dspark_dynamic_prune_enabled() -> bool:
    import os
    return os.environ.get("ERNIE_DSPARK_DYNAMIC_PRUNE", "1") == "1"


def _dspark_active_k(spec_obj, num_reqs: int) -> int:
    """Resolve active DSpark draft depth K for num_reqs from dynamic SD tiers."""
    n_spec = int(getattr(spec_obj, "num_speculative_steps", 0) or 0)
    vc = getattr(spec_obj, "vllm_config", None)
    sc = getattr(vc, "speculative_config", None) if vc is not None else None
    tiers = getattr(sc, "num_speculative_tokens_per_batch_size", None) if sc is not None else None
    if isinstance(tiers, list) and tiers:
        for row in tiers:
            if isinstance(row, (list, tuple)) and len(row) == 3:
                lo, hi, tk = int(row[0]), int(row[1]), int(row[2])
                if lo <= num_reqs <= hi:
                    return max(0, min(n_spec, tk))
    return n_spec


def _dspark_draft_filter_enabled() -> bool:
    import os
    env = os.environ.get("ERNIE_DSPARK_DRAFT_FILTER")
    if env is not None:
        return env == "1"
    return os.environ.get("Q38SPEC_DRAFT_FILTER") == "1"


def _ensure_dspark_q38_bufs(spec_obj):
    import torch
    tk = getattr(spec_obj, "_q38_topk", None)
    tp = getattr(spec_obj, "_q38_topp", None)
    n = spec_obj.temperature.shape[0]
    if tk is None or tp is None or tk.shape[0] != n:
        tk = torch.full((n,), 1 << 30, dtype=torch.int32, device=spec_obj.temperature.device)
        tp = torch.ones((n,), dtype=torch.float32, device=spec_obj.temperature.device)
        spec_obj._q38_topk = tk
        spec_obj._q38_topp = tp
    _TEMP_PTR_TO_TOPKP[spec_obj.temperature.data_ptr()] = (tk, tp)
    return tk, tp


def _dspark_sample_filtered_or_orig(self, logits, idx_map, sample_pos, step, orig_fn):
    """Apply request top_k / exact top_p-only filtering + sparse cache on DSpark probabilistic draft."""
    import os
    import torch

    if (
        not _dspark_draft_filter_enabled()
        or self.draft_logits is None
        or self._d2t_scatter_index is not None
        or self.draft_watermarker is not None
        or getattr(self, "use_acceptance_estimator", False)
        or logits.dim() != 2
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or logits.shape[1] < 256
    ):
        return orig_fn(self, logits, idx_map, sample_pos, step)

    import q38spec

    tk, tp = _ensure_dspark_q38_bufs(self)

    if logits.is_cuda and os.environ.get("HTR_Q38_FILTER_GUMBEL_FUSED", "1") == "1":
        max_reqs, num_steps = self.draft_logits.shape[0], self.draft_logits.shape[1]
        sp = getattr(self, "_q38_sparse_bufs", None)
        if sp is None or sp[0].shape[0] != max_reqs or sp[0].shape[1] != num_steps:
            dev = self.draft_logits.device
            sp = (
                torch.full((max_reqs, num_steps, q38spec.KC), -1, dtype=torch.int32, device=dev),
                torch.full((max_reqs, num_steps, q38spec.KC), float("-inf"), dtype=torch.float32, device=dev),
                torch.zeros((max_reqs, num_steps), dtype=torch.int32, device=dev),
            )
            self._q38_sparse_bufs = sp
        q38spec._STATE["draft_sparse"][self.draft_logits.data_ptr()] = sp

        step_cols_i64 = getattr(self, "_step_cols_i64", None)
        if step_cols_i64 is None or step_cols_i64.shape[0] != self._step_cols.shape[0]:
            step_cols_i64 = self._step_cols.to(torch.int64)
            self._step_cols_i64 = step_cols_i64

        write_dense = os.environ.get("HTR_SPARSE_REJECTION_ZERO_DENSE") != "1"
        sampled = q38spec._spec_sample_ext().q38_filter_gumbel_sample_native(
            logits.contiguous(),
            self.draft_logits if write_dense else None,
            step_cols_i64[step],
            sp[0],
            sp[1],
            sp[2],
            idx_map,
            self.temperature,
            tk,
            tp,
            self.seeds,
            sample_pos - 1,
            int(num_steps),
            bool(write_dense),
            bool(self.use_fp64_gumbel),
        )
        n_logged = getattr(self, "_ernie_dspark_filter_logged", 0)
        if n_logged < 2:
            self._ernie_dspark_filter_logged = n_logged + 1
            capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            logger.info(
                "ERNIE_DSPARK_DRAFT_FILTER fused_v28 rows=%d step=%d capturing=%s write_dense=%s",
                logits.shape[0], int(step), capturing, write_dense,
            )
        return sampled

    # Pure-PyTorch fallback (graph-safe, supports both top_k<=64 and exact top_p-only)
    logits = q38spec.q38_filter_logits(logits, idx_map, self.temperature, tk, tp, in_place=True)
    return orig_fn(self, logits, idx_map, sample_pos, step)


def patch_dspark_sample_logits() -> None:
    """Apply ERNIE-5.5 MultiMax + filtered predictive drafting + fused NT-streaming Markov sampling inside DSparkSpeculator."""
    import os
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if _dspark_draft_filter_enabled():
        try:
            import q38spec
            q38spec._patch_mrv2()
        except Exception as exc:
            logger.warning("ERNIE_DSPARK_DRAFT_FILTER failed to init q38spec mrv2 buffers: %r", exc)

    orig = DSparkSpeculator._sample_logits
    if not getattr(orig, "_ernie5_draft_logits", False):
        @functools.wraps(orig)
        def _sample_logits(self, logits, idx_map, sample_pos, step):
            postprocess = getattr(self.model, "postprocess_draft_logits", None)
            if postprocess is not None:
                logits = postprocess(logits)
            return _dspark_sample_filtered_or_orig(self, logits, idx_map, sample_pos, step, orig)

        _sample_logits._ernie5_draft_logits = True  # type: ignore[attr-defined]
        DSparkSpeculator._sample_logits = _sample_logits

    # Fuse the 7x sequential Markov loop (markov_w2 @ emb + base_logits + multimax + argmax)
    # with non-temporal streaming loads so the 103 MB markov_w2 doesn't thrash the 32 MB Infinity Cache!
    orig_seq = getattr(DSparkSpeculator, "_sample_sequential", None)
    if (
        orig_seq is not None
        and not getattr(orig_seq, "_ernie5_markov_hip", False)
        and os.environ.get("ERNIE_DSPARK_MARKOV_HIP", "1") == "1"
    ):
        @functools.wraps(orig_seq)
        def _sample_sequential_fast(self, num_reqs: int, head_hidden):
            import torch
            if self._draft_topk is not None or self.use_acceptance_estimator:
                return orig_seq(self, num_reqs, head_hidden)
            mhead = getattr(getattr(self.model, "model", None), "markov_head", None)
            lm_head = getattr(self.model, "lm_head", None)
            w2 = getattr(getattr(mhead, "markov_w2", None), "weight", None)
            if (
                w2 is not None
                and w2.is_cuda
                and w2.dim() == 2
                and w2.shape[1] == 256
                and w2.shape[0] == self.vocab_size
                and w2.dtype == torch.bfloat16
                and hasattr(self.model, "postprocess_draft_logits")
            ):
                from .fast_ops import get_fast_ops
                fops = get_fast_ops()
                if fops is not None and hasattr(fops, "dspark_markov_greedy"):
                    n_spec = self.num_speculative_steps
                    dyn_q = int(getattr(self, "_ernie_dyn_q", 0) or 0)
                    if dyn_q > 0:
                        n_loop = dyn_q
                        num_sample = num_reqs * n_loop
                        si = self.sample_indices[:num_sample]
                        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_loop)
                        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_loop)
                        acache = getattr(self, "_ernie_dyn_anchor_cache", None)
                        if acache is None:
                            acache = {}
                            self._ernie_dyn_anchor_cache = acache
                        aidx = acache.get(n_loop)
                        if aidx is None or aidx.shape[0] < self.max_num_reqs:
                            aidx = torch.arange(self.max_num_reqs, dtype=torch.int64, device=w2.device) * n_loop
                            acache[n_loop] = aidx
                        prev = self.input_buffers.input_ids[aidx[:num_reqs]]
                    else:
                        n_active = _dspark_active_k(self, num_reqs) if _dspark_dynamic_prune_enabled() else n_spec
                        if n_active <= 0:
                            if _DSPARK_DUMMY_DEPTH > 0:
                                n_active = n_spec
                            else:
                                return
                        num_sample_full = num_reqs * n_spec
                        if n_active < n_spec and not self.use_confidence_head:
                            n_loop = n_active
                            si = self.sample_indices[:num_sample_full].view(num_reqs, n_spec)[:, :n_loop].reshape(-1)
                            idx_map = self.sample_idx_mapping[:num_sample_full].view(num_reqs, n_spec)[:, :n_loop]
                            sample_pos = self.sample_pos[:num_sample_full].view(num_reqs, n_spec)[:, :n_loop]
                            if not getattr(self, "_ernie_dyn_prune_logged", False):
                                self._ernie_dyn_prune_logged = True
                                logger.info("ERNIE_DSPARK_DYNAMIC_PRUNE active: num_reqs=%d n_loop=%d/%d (bit-exact)", num_reqs, n_loop, n_spec)
                        else:
                            n_loop = n_spec
                            si = self.sample_indices[:num_sample_full]
                            idx_map = self.sample_idx_mapping[:num_sample_full].view(num_reqs, n_spec)
                            sample_pos = self.sample_pos[:num_sample_full].view(num_reqs, n_spec)
                        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
                    sample_hidden = head_hidden[si]
                    base_logits = self.model.compute_draft_logits(sample_hidden)
                    vocab_size = base_logits.shape[-1]
                    if base_logits.dtype not in (torch.float32, torch.bfloat16):
                        base_logits = base_logits.float()
                    base_logits = base_logits.view(num_reqs, n_loop, vocab_size)
                    ranges = getattr(lm_head, "multimax_ranges", None)
                    ts = getattr(lm_head, "multimax_ts", None)
                    if ranges is not None and ranges.dtype != torch.float32:
                        ranges = ranges.float()
                    if ts is not None and ts.dtype != torch.float32:
                        ts = ts.float()
                    confidence_markov_embeds = []

                    if self.draft_logits is None:
                        # Greedy fast path: 2 tiny NT-streaming HIP kernels per step, ZERO full-vocab buffers!
                        scratch = getattr(self, "_ernie_markov_scratch", None)
                        if scratch is None or scratch[0].shape[0] < self.max_num_reqs:
                            pv = torch.empty((self.max_num_reqs, 256), dtype=torch.float32, device=w2.device)
                            pi = torch.empty((self.max_num_reqs, 256), dtype=torch.int32, device=w2.device)
                            oi = torch.empty((self.max_num_reqs,), dtype=torch.int64, device=w2.device)
                            scratch = (pv, pi, oi)
                            self._ernie_markov_scratch = scratch
                        pv, pi, oi = scratch[0][:num_reqs], scratch[1][:num_reqs], scratch[2][:num_reqs]
                        for i in range(n_loop):
                            markov_embed = self.model.markov_embed(prev)
                            if self.use_confidence_head:
                                confidence_markov_embeds.append(markov_embed)
                            fops.dspark_markov_greedy(
                                w2, markov_embed.to(torch.bfloat16), base_logits[:, i],
                                ranges, ts, pv, pi, oi,
                            )
                            draft_sampled_i = self.model.map_draft_to_target(oi)
                            self.draft_tokens[:num_reqs, i] = draft_sampled_i
                            prev = draft_sampled_i
                    else:
                        # v0.3.1: Single-launch fused Top-K Markov + MultiMax + Filter + Gumbel (10-16x faster!)
                        _mk_topk = int(os.environ.get("ERNIE_DSPARK_MARKOV_TOPK", "0"))
                        _w1 = getattr(getattr(mhead, "markov_w1", None), "weight", None)
                        _use_mk_v31 = (
                            n_loop == n_spec
                            and _mk_topk in (256, 512)
                            and _dspark_draft_filter_enabled()
                            and self._d2t_scatter_index is None
                            and self.draft_watermarker is None
                            and _w1 is not None
                            and _w1.is_cuda
                            and _w1.is_contiguous()
                            and _w1.dtype == torch.bfloat16
                            and _w1.shape == (self.vocab_size, 256)
                        )
                        if _use_mk_v31:
                            try:
                                import q38spec
                                _sext = q38spec._spec_sample_ext()
                                if hasattr(_sext, "dspark_markov_topk_sample_v31_native"):
                                    tk, tp = _ensure_dspark_q38_bufs(self)
                                    max_reqs_d, num_steps_d = self.draft_logits.shape[0], self.draft_logits.shape[1]
                                    sp = getattr(self, "_q38_sparse_bufs", None)
                                    if sp is None or sp[0].shape[0] != max_reqs_d or sp[0].shape[1] != num_steps_d:
                                        dev = self.draft_logits.device
                                        sp = (
                                            torch.full((max_reqs_d, num_steps_d, q38spec.KC), -1, dtype=torch.int32, device=dev),
                                            torch.full((max_reqs_d, num_steps_d, q38spec.KC), float("-inf"), dtype=torch.float32, device=dev),
                                            torch.zeros((max_reqs_d, num_steps_d), dtype=torch.int32, device=dev),
                                        )
                                        self._q38_sparse_bufs = sp
                                    q38spec._STATE["draft_sparse"][self.draft_logits.data_ptr()] = sp
                                    write_dense = os.environ.get("HTR_SPARSE_REJECTION_ZERO_DENSE") != "1"
                                    out_emb = None
                                    if self.use_confidence_head:
                                        _ebuf = getattr(self, "_ernie_mk_emb_buf", None)
                                        if _ebuf is None or _ebuf.shape[0] < self.max_num_reqs or _ebuf.shape[1] != n_spec:
                                            _ebuf = torch.empty((self.max_num_reqs, n_spec, 256), dtype=torch.bfloat16, device=w2.device)
                                            self._ernie_mk_emb_buf = _ebuf
                                        out_emb = _ebuf[:num_reqs]
                                    _sext.dspark_markov_topk_sample_v31_native(
                                        _w1, w2, base_logits.contiguous(), prev,
                                        ranges, ts, idx_map.contiguous(),
                                        self.temperature, tk, tp, self.seeds,
                                        sample_pos.contiguous(),
                                        self.draft_tokens[:num_reqs],
                                        self.draft_logits if write_dense else None,
                                        sp[0], sp[1], sp[2],
                                        out_emb,
                                        int(num_steps_d), int(_mk_topk),
                                        bool(write_dense), bool(self.use_fp64_gumbel),
                                    )
                                    if not getattr(self, "_ernie_mk_v31_logged", False):
                                        self._ernie_mk_v31_logged = True
                                        logger.info(
                                            "ERNIE_DSPARK_MARKOV_TOPK_V31 active cand_k=%d rows=%d n_spec=%d write_dense=%s",
                                            _mk_topk, num_reqs, n_spec, write_dense,
                                        )
                                    if self.use_confidence_head:
                                        confidence = self.model.compute_confidence(
                                            sample_hidden, out_emb.flatten(0, 1)
                                        )
                                        self.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, n_spec)
                                    return
                            except Exception as _exc:
                                logger.warning("ERNIE_DSPARK_MARKOV_TOPK_V31 fallback: %r", _exc)
                        # v0.3.1: Full-vocab 29.0 MB MALL-resident per-32 INT4 Markov (cos=0.9987, 0 vocab truncation, 3.0-3.4x faster!)
                        if (
                            os.environ.get("ERNIE_DSPARK_MARKOV_Q4", "1") == "1"
                            and hasattr(fops, "dspark_markov_q4_pack")
                            and hasattr(fops, "dspark_markov_q4_bias_multimax")
                        ):
                            q4p = getattr(mhead, "_ernie_markov_q4", None)
                            if q4p is None:
                                q4p = fops.dspark_markov_q4_pack(w2)
                                mhead._ernie_markov_q4 = q4p
                            qw_q4, qsc_q4 = q4p
                            lbuf_bf = getattr(self, "_ernie_markov_logits_bf16_buf", None)
                            if lbuf_bf is None or lbuf_bf.shape[0] < self.max_num_reqs or lbuf_bf.shape[1] != vocab_size:
                                lbuf_bf = torch.empty((self.max_num_reqs, vocab_size), dtype=torch.bfloat16, device=w2.device)
                                self._ernie_markov_logits_bf16_buf = lbuf_bf
                            out_lg_bf = lbuf_bf[:num_reqs]
                            use_nt_q4 = (num_reqs >= 4)
                            if not getattr(self, "_ernie_mk_q4_logged", False):
                                self._ernie_mk_q4_logged = True
                                logger.info(
                                    "ERNIE_DSPARK_MARKOV_Q4_V31 active (29.0MB MALL-resident g=32 INT4, full-vocab=%d, out=bf16)",
                                    vocab_size,
                                )
                            for i in range(n_loop):
                                markov_embed = self.model.markov_embed(prev)
                                if self.use_confidence_head:
                                    confidence_markov_embeds.append(markov_embed)
                                fops.dspark_markov_q4_bias_multimax(
                                    qw_q4, qsc_q4, markov_embed.to(torch.bfloat16), base_logits[:, i],
                                    ranges, ts, out_lg_bf, use_nt_q4,
                                )
                                draft_sampled_i = _dspark_sample_filtered_or_orig(
                                    self, out_lg_bf, idx_map[:, i], sample_pos[:, i], i, orig
                                )
                                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                                prev = draft_sampled_i
                            if self.use_confidence_head:
                                confidence = self.model.compute_confidence(
                                    sample_hidden,
                                    torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
                                )
                                self.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, n_spec)
                            return
                        # Probabilistic fast path: fuse markov_w2 @ emb + base_logits + multimax into 1 NT kernel
                        lbuf = getattr(self, "_ernie_markov_logits_buf", None)
                        if lbuf is None or lbuf.shape[0] < self.max_num_reqs or lbuf.shape[1] != vocab_size:
                            lbuf = torch.empty((self.max_num_reqs, vocab_size), dtype=torch.float32, device=w2.device)
                            self._ernie_markov_logits_buf = lbuf
                        out_lg = lbuf[:num_reqs]
                        for i in range(n_loop):
                            markov_embed = self.model.markov_embed(prev)
                            if self.use_confidence_head:
                                confidence_markov_embeds.append(markov_embed)
                            fops.dspark_markov_bias_multimax(
                                w2, markov_embed.to(torch.bfloat16), base_logits[:, i],
                                ranges, ts, out_lg,
                            )
                            # MultiMax already applied inline -> filtered predictive drafting (or orig)
                            draft_sampled_i = _dspark_sample_filtered_or_orig(
                                self, out_lg, idx_map[:, i], sample_pos[:, i], i, orig
                            )
                            self.draft_tokens[:num_reqs, i] = draft_sampled_i
                            prev = draft_sampled_i

                    if self.use_confidence_head:
                        confidence = self.model.compute_confidence(
                            sample_hidden,
                            torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
                        )
                        self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                            num_reqs, n_spec
                        )
                    return
            return orig_seq(self, num_reqs, head_hidden)

        _sample_sequential_fast._ernie5_markov_hip = True  # type: ignore[attr-defined]
        DSparkSpeculator._sample_sequential = _sample_sequential_fast

    # Wave 62: ERNIE-5.5 DSpark prefill fastpath:
    # 1. Uses combine_hidden_states_list (zero-cat 3x mm/addmm_: -3.07ms/4K, -100.66 MiB peak VRAM).
    # 2. On pure intermediate chunked-prefill batches where NO request produces a sampled token
    #    (old_computed + num_scheduled < prefill_len for every request, matching vLLM's own
    #    pp_utils.compute_need_sampled_mask), still populates DSpark's context KV cache (100%
    #    prefix-cache exact) but skips the dead 3-layer draft forward + 5x Markov sampling
    #    (-9.36ms per intermediate 4K chunk, ~-65.5ms on 32K prefill!).
    # Strictly scoped to Ernie5_5DSparkForCausalLM (has combine_hidden_states_list) & T > 16
    # (eager prefill only — decode & HIP graphs untouched). Opt-out: ERNIE_DSPARK_PREFILL_FAST=0.
    # v0.3.1: Zero-JIT HIP prepare_dflash_inputs + fused per-request top_k/top_p copy for DSpark!
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as _dflash_mod
    _orig_prep = getattr(_dflash_mod, "prepare_dflash_inputs", None)
    if (
        _orig_prep is not None
        and not getattr(_orig_prep, "_ernie5_hip_v31", False)
        and os.environ.get("ERNIE_PREPARE_DFLASH_HIP", "1") == "1"
    ):
        _PAD_SLOT_ID = int(getattr(_dflash_mod, "PAD_SLOT_ID", -1))

        @functools.wraps(_orig_prep)
        def _prepare_dflash_inputs_v31(
            input_buffers,
            query_slot_mapping,
            context_positions,
            context_slot_mapping,
            sample_indices,
            sample_pos,
            sample_idx_mapping,
            temperature,
            seeds,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            input_temperature,
            input_seeds,
            block_table,
            block_size,
            cp_rank,
            cp_size,
            cp_interleave,
            parallel_drafting_token_id,
            num_query_per_req,
            num_speculative_steps,
            max_num_reqs,
            max_num_tokens,
            max_model_len,
            sample_from_anchor=False,
        ):
            from .fast_ops import get_fast_ops
            fops = get_fast_ops()
            if cp_size == 1 and fops is not None and hasattr(fops, "prepare_dflash_inputs_hip"):
                out_tk = out_tp = in_tk = in_tp = None
                if _DSPARK_DUMMY_DEPTH == 0 and _dspark_draft_filter_enabled():
                    dst_pair = _TEMP_PTR_TO_TOPKP.get(temperature.data_ptr())
                    if dst_pair is not None:
                        import q38spec
                        ss = q38spec._STATE.get("sampling_states")
                        if ss is not None:
                            out_tk, out_tp = dst_pair
                            in_tk, in_tp = ss.top_k.gpu, ss.top_p.gpu
                num_reqs = input_batch.num_reqs
                max_target_query_len = int(input_batch.num_scheduled_tokens.max())
                max_tokens_per_req = max_target_query_len + int(num_query_per_req)
                import torch as _torch
                _tpos = input_batch.positions
                if _tpos.dtype != _torch.int64:
                    _tpos = _tpos.to(_torch.int64)
                _tqsl = input_batch.query_start_loc
                if _tqsl.dtype != _torch.int32:
                    _tqsl = _tqsl.to(_torch.int32)
                _idx_map = input_batch.idx_mapping
                if _idx_map.dtype != _torch.int32:
                    _idx_map = _idx_map.to(_torch.int32)
                _ls = last_sampled if last_sampled.dtype == _torch.int64 else last_sampled.to(_torch.int64)
                _npt = next_prefill_tokens if next_prefill_tokens.dtype == _torch.int32 else next_prefill_tokens.to(_torch.int32)
                _ns = num_sampled if num_sampled.dtype == _torch.int32 else num_sampled.to(_torch.int32)
                _nr = num_rejected if num_rejected.dtype == _torch.int32 else num_rejected.to(_torch.int32)
                _bt = block_table if block_table.dtype == _torch.int32 else block_table.to(_torch.int32)
                fops.prepare_dflash_inputs_hip(
                    input_buffers.input_ids,
                    input_buffers.positions,
                    input_buffers.is_padding,
                    input_buffers.query_start_loc,
                    input_buffers.seq_lens,
                    query_slot_mapping,
                    context_positions,
                    context_slot_mapping,
                    sample_indices,
                    sample_pos,
                    sample_idx_mapping,
                    temperature,
                    seeds,
                    out_tk,
                    out_tp,
                    _tpos,
                    _tqsl,
                    _idx_map,
                    _ls,
                    _npt,
                    _ns,
                    _nr,
                    input_temperature,
                    input_seeds,
                    in_tk,
                    in_tp,
                    _bt,
                    int(block_size),
                    int(parallel_drafting_token_id),
                    int(num_query_per_req),
                    int(num_speculative_steps),
                    int(max_num_reqs),
                    int(max_num_tokens),
                    int(max_model_len),
                    int(num_reqs),
                    int(max_tokens_per_req),
                    bool(sample_from_anchor),
                    _PAD_SLOT_ID,
                )
                return
            _orig_prep(
                input_buffers, query_slot_mapping, context_positions, context_slot_mapping,
                sample_indices, sample_pos, sample_idx_mapping, temperature, seeds, input_batch,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                input_temperature, input_seeds, block_table, block_size,
                cp_rank, cp_size, cp_interleave, parallel_drafting_token_id,
                num_query_per_req, num_speculative_steps, max_num_reqs, max_num_tokens,
                max_model_len, sample_from_anchor,
            )
            if _DSPARK_DUMMY_DEPTH == 0 and _dspark_draft_filter_enabled():
                dst_pair = _TEMP_PTR_TO_TOPKP.get(temperature.data_ptr())
                if dst_pair is not None:
                    import q38spec
                    ss = q38spec._STATE.get("sampling_states")
                    if ss is not None:
                        dst_pair[0].copy_(ss.top_k.gpu[: dst_pair[0].shape[0]], non_blocking=True)
                        dst_pair[1].copy_(ss.top_p.gpu[: dst_pair[1].shape[0]], non_blocking=True)

        _prepare_dflash_inputs_v31._ernie5_hip_v31 = True  # type: ignore[attr-defined]
        _dflash_mod.prepare_dflash_inputs = _prepare_dflash_inputs_v31
        logger.info("ERNIE_PREPARE_DFLASH_HIP v0.3.1 active (zero-JIT + fused top_k/top_p copy)")

    orig_propose = getattr(DSparkSpeculator, "propose", None)
    if (
        orig_propose is not None
        and not getattr(orig_propose, "_ernie5_prefill_fast", False)
    ):

        @functools.wraps(orig_propose)
        def _propose_fast(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync=None,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=None,
            is_profile=False,
        ):
            global _DSPARK_DUMMY_DEPTH
            if _dspark_draft_filter_enabled():
                _ensure_dspark_q38_bufs(self)
            combine_list = getattr(self.model, "combine_hidden_states_list", None)
            num_target_tokens = input_batch.num_tokens
            # Dynamic-K tier pruning: K=0 skips draft 3L+lm_head+Markov (keeps context KV synced!),
            # and opt-in ERNIE_DSPARK_DYNAMIC_QUERY=1 shrinks 3L query block from 5 -> K slots/req.
            _dyn_ok = (
                _dspark_dynamic_prune_enabled()
                and not dummy_run
                and not is_profile
                and dp_sync is None
                and not getattr(self, "use_acceptance_estimator", False)
            )
            _n_active = _dspark_active_k(self, input_batch.num_reqs) if _dyn_ok else int(self.num_speculative_steps)
            if _dyn_ok and _n_active == 0:
                num_reqs = input_batch.num_reqs
                max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
                self.draft_max_seq_len = min(max_seq_len + self.num_query_per_req, self.max_model_len)
                if aux_hidden_states:
                    if combine_list is not None and num_target_tokens > 16:
                        hidden_states = combine_list(aux_hidden_states)
                    else:
                        import torch as _tk0
                        hidden_states = self.model.combine_hidden_states(_tk0.cat(aux_hidden_states, dim=-1))
                else:
                    hidden_states = last_hidden_states
                self.hidden_states[:num_target_tokens].copy_(hidden_states[:num_target_tokens])
                if self.pcp_manager is not None:
                    self.block_tables.gather_block_tables(input_batch.idx_mapping, num_reqs_padded=num_reqs)
                assert self.draft_kv_cache_group_id >= 0
                for i, gid in enumerate(self.draft_kv_cache_group_ids):
                    _dflash_mod.prepare_dflash_inputs(
                        self.input_buffers, self.block_tables.slot_mappings[gid], self.context_positions,
                        self._context_slot_mappings[i], self.sample_indices, self.sample_pos,
                        self.sample_idx_mapping, self.temperature, self.seeds, input_batch,
                        num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                        temperature, seeds, self.block_tables.input_block_tables[gid],
                        self.block_tables.kernel_block_sizes[gid], self.block_tables.cp_rank,
                        self.block_tables.cp_size, self.block_tables.cp_interleave,
                        self.parallel_drafting_token_id, self.num_query_per_req, self.num_speculative_steps,
                        self.max_num_reqs, self.max_num_tokens, self.max_model_len, self.sample_from_anchor,
                    )
                if self._layer_group_idx is not None:
                    context_slots = [self._context_slot_mappings[gidx][:num_target_tokens] for gidx in self._layer_group_idx]
                else:
                    context_slots = self._context_slot_mappings[0][:num_target_tokens]
                self.model.precompute_and_store_context_kv(
                    self.hidden_states[:num_target_tokens], self.context_positions[:num_target_tokens], context_slots
                )
                return self.draft_tokens[:num_reqs]
            if (
                _dyn_ok
                and os.environ.get("ERNIE_DSPARK_DYNAMIC_QUERY", "0") == "1"
                and 0 < _n_active < int(self.num_speculative_steps)
                and bool(getattr(self, "sample_from_anchor", False))
                and not getattr(self, "use_confidence_head", False)
            ):
                # Check intermediate prefill skip first so chunked prefill still skips draft_3L!
                if (
                    os.environ.get("ERNIE_DSPARK_PREFILL_FAST", "1") == "1"
                    and num_target_tokens > 16
                    and input_batch.num_draft_tokens == 0
                    and not bool((input_batch.num_computed_tokens_np + input_batch.num_scheduled_tokens >= input_batch.prefill_len_np).any())
                ):
                    pass  # fall through to prefill context-KV-only fastpath below
                else:
                    import torch as _tdq
                    num_reqs = input_batch.num_reqs
                    n_q = _n_active
                    num_query_tokens = num_reqs * n_q
                    max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
                    self.draft_max_seq_len = min(max_seq_len + n_q, self.max_model_len)
                    if aux_hidden_states:
                        if combine_list is not None and num_target_tokens > 16:
                            hidden_states = combine_list(aux_hidden_states)
                        else:
                            hidden_states = self.model.combine_hidden_states(_tdq.cat(aux_hidden_states, dim=-1))
                    else:
                        hidden_states = last_hidden_states
                    self.hidden_states[:num_target_tokens].copy_(hidden_states[:num_target_tokens])
                    if self.pcp_manager is not None:
                        self.block_tables.gather_block_tables(input_batch.idx_mapping, num_reqs_padded=num_reqs)
                    assert self.draft_kv_cache_group_id >= 0
                    for i, gid in enumerate(self.draft_kv_cache_group_ids):
                        _dflash_mod.prepare_dflash_inputs(
                            self.input_buffers, self.block_tables.slot_mappings[gid], self.context_positions,
                            self._context_slot_mappings[i], self.sample_indices, self.sample_pos,
                            self.sample_idx_mapping, self.temperature, self.seeds, input_batch,
                            num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                            temperature, seeds, self.block_tables.input_block_tables[gid],
                            self.block_tables.kernel_block_sizes[gid], self.block_tables.cp_rank,
                            self.block_tables.cp_size, self.block_tables.cp_interleave,
                            self.parallel_drafting_token_id, n_q, n_q,
                            self.max_num_reqs, self.max_num_tokens, self.max_model_len, self.sample_from_anchor,
                        )
                    if self._layer_group_idx is not None:
                        context_slots = [self._context_slot_mappings[gidx][:num_target_tokens] for gidx in self._layer_group_idx]
                    else:
                        context_slots = self._context_slot_mappings[0][:num_target_tokens]
                    self.model.precompute_and_store_context_kv(
                        self.hidden_states[:num_target_tokens], self.context_positions[:num_target_tokens], context_slots
                    )
                    batch_desc, _ = _dflash_mod.dispatch_cg_and_sync_dp(
                        self.query_cudagraph_manager, num_reqs, num_query_tokens,
                        uniform_token_count=n_q, dp_size=self.dp_size, dp_rank=self.dp_rank,
                        need_eager=True, dp_sync=None,
                    )
                    num_tokens_padded = batch_desc.num_tokens
                    draft_attn_metadata = self._build_uniform_attn_metadata(
                        num_reqs=num_reqs, batch_desc=batch_desc, num_query_per_req=n_q,
                        seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                        step=n_q, causal=self._group_causal,
                    )
                    draft_slot_mappings_by_layer = _dflash_mod.build_slot_mappings_by_layer(
                        self.block_tables.slot_mappings[:, :num_tokens_padded], self.kv_cache_config,
                    )
                    self._prepare_eplb_forward(num_query_tokens)
                    self._ernie_dyn_q = n_q
                    try:
                        self._generate_draft(
                            num_reqs, num_tokens_padded, draft_attn_metadata,
                            draft_slot_mappings_by_layer, num_tokens_across_dp=None,
                            cudagraph_runtime_mode=batch_desc.cg_mode,
                        )
                    finally:
                        self._ernie_dyn_q = 0
                    if not getattr(self, "_ernie_dyn_q_logged", False):
                        self._ernie_dyn_q_logged = True
                        logger.info("ERNIE_DSPARK_DYNAMIC_QUERY active: num_reqs=%d n_q=%d/%d (T=%d)", num_reqs, n_q, self.num_speculative_steps, num_query_tokens)
                    return self.draft_tokens[:num_reqs]
            if (
                os.environ.get("ERNIE_DSPARK_PREFILL_FAST", "1") != "1"
                or combine_list is None
                or dummy_run
                or is_profile
                or dp_sync is not None
                or num_target_tokens <= 16
                or getattr(self, "use_acceptance_estimator", False)
            ):
                if dummy_run or is_profile:
                    _DSPARK_DUMMY_DEPTH += 1
                    try:
                        return orig_propose(
                            self,
                            input_batch,
                            attn_metadata,
                            slot_mappings,
                            last_hidden_states,
                            aux_hidden_states,
                            num_sampled,
                            num_rejected,
                            last_sampled,
                            next_prefill_tokens,
                            temperature,
                            seeds,
                            dp_sync=dp_sync,
                            dummy_run=dummy_run,
                            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                            mm_inputs=mm_inputs,
                            is_profile=is_profile,
                        )
                    finally:
                        _DSPARK_DUMMY_DEPTH -= 1
                return orig_propose(
                    self,
                    input_batch,
                    attn_metadata,
                    slot_mappings,
                    last_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                    dp_sync=dp_sync,
                    dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )

            # Check on CPU (zero GPU sync!) whether ANY request produces a sample this step.
            produces_sample = (
                input_batch.num_computed_tokens_np + input_batch.num_scheduled_tokens
                >= input_batch.prefill_len_np
            )
            skip_draft_fwd = (
                input_batch.num_draft_tokens == 0
                and not bool(produces_sample.any())
            )

            if not skip_draft_fwd:
                # Final prefill chunk or mixed prefill+decode: use zero-cat combine_hidden_states_list
                # and delegate the rest to orig_propose with aux_hidden_states=None!
                if aux_hidden_states:
                    combined = combine_list(aux_hidden_states)
                    return orig_propose(
                        self,
                        input_batch,
                        attn_metadata,
                        slot_mappings,
                        combined,
                        None,
                        num_sampled,
                        num_rejected,
                        last_sampled,
                        next_prefill_tokens,
                        temperature,
                        seeds,
                        dp_sync=dp_sync,
                        dummy_run=dummy_run,
                        skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                        mm_inputs=mm_inputs,
                        is_profile=is_profile,
                    )
                return orig_propose(
                    self,
                    input_batch,
                    attn_metadata,
                    slot_mappings,
                    last_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                    dp_sync=dp_sync,
                    dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )

            # Pure intermediate chunked-prefill batch (num_sampled == 0 for every request):
            # Populate DSpark's context KV cache verbatim (prefix-cache safe), skip dead draft forward!
            num_reqs = input_batch.num_reqs
            max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
            self.draft_max_seq_len = min(
                max_seq_len + self.num_query_per_req, self.max_model_len
            )
            if aux_hidden_states:
                hidden_states = combine_list(aux_hidden_states)
            else:
                hidden_states = last_hidden_states
            self.hidden_states[:num_target_tokens].copy_(hidden_states[:num_target_tokens])

            if self.pcp_manager is not None:
                self.block_tables.gather_block_tables(
                    input_batch.idx_mapping, num_reqs_padded=num_reqs
                )
            assert self.draft_kv_cache_group_id >= 0
            for i, gid in enumerate(self.draft_kv_cache_group_ids):
                _dflash_mod.prepare_dflash_inputs(
                    self.input_buffers,
                    self.block_tables.slot_mappings[gid],
                    self.context_positions,
                    self._context_slot_mappings[i],
                    self.sample_indices,
                    self.sample_pos,
                    self.sample_idx_mapping,
                    self.temperature,
                    self.seeds,
                    input_batch,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                    self.block_tables.input_block_tables[gid],
                    self.block_tables.kernel_block_sizes[gid],
                    self.block_tables.cp_rank,
                    self.block_tables.cp_size,
                    self.block_tables.cp_interleave,
                    self.parallel_drafting_token_id,
                    self.num_query_per_req,
                    self.num_speculative_steps,
                    self.max_num_reqs,
                    self.max_num_tokens,
                    self.max_model_len,
                    self.sample_from_anchor,
                )
            if self._layer_group_idx is not None:
                context_slots = [
                    self._context_slot_mappings[gidx][:num_target_tokens]
                    for gidx in self._layer_group_idx
                ]
            else:
                context_slots = self._context_slot_mappings[0][:num_target_tokens]
            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
                context_slots,
            )
            return self.draft_tokens[:num_reqs]

        _propose_fast._ernie5_prefill_fast = True  # type: ignore[attr-defined]
        DSparkSpeculator.propose = _propose_fast


# ------------------------------------------------------------------ In-Place K=5 Split-Plane (0 Extra VRAM!)
_REPACKED_K5_PTRS: set[int] = set()
_K5_SP_LINEAR_PATCHED = False


_K5SP_CFG: tuple[int, bool, int, int] | None = None
import os as _os_k5u
_USE_K5_UNSPLIT_FAST = _os_k5u.environ.get("ERNIE_K5_UNSPLIT_FAST", "1") == "1" 


def _get_k5sp_cfg() -> tuple[int, bool, int, int]:
    global _K5SP_CFG
    if _K5SP_CFG is None:
        import os
        _K5SP_CFG = (
            int(os.environ.get("ERNIE_K5_SP_WMMA_MIN_M", "9")),
            os.environ.get("ERNIE_K5_SP_NS1", "0") == "1",
            int(os.environ.get("ERNIE_K5_SP_NS1_MIN_MT", "512")),
            int(os.environ.get("ERNIE_K5_SP_M4_MAX_NS", "0")),
        )
    return _K5SP_CFG



def _use_k5_unsplit_gemv(M: int, mt: int) -> bool:
    """Empirically optimal gfx1151 crossover between K=5 unsplit GEMV and WMMA.
    - M == 1: gemv_k5_unsplit_epi beats htr_ops.gemv_epi on small (mt<=128, 1.53x) and lm_head (mt>=4096, 236 GB/s).
    - 2 <= M <= 16: with optimal ns=8/16 (_k5_unsplit_nsplit), gemv_k5_unsplit_epi beats WMMA across ALL
      ERNIE-5.5 shapes (1.9-2.3x faster at T=9..16, saving -20.5 ms/step on B=2 concurrent decode!).
    """
    if M == 1:
        return mt <= 128 or mt >= 4096
    if 2 <= M <= 20:
        return True
    if 21 <= M <= 24:
        return mt <= 1024
    return False


def _k5_unsplit_nsplit(mt: int, nt: int, M: int) -> int:
    """Empirically optimal K-split for gemv_k5_unsplit_epi on real ERNIE-5.5 (H=4096) gfx1151 shapes:
    - Tall projections (mt >= 512: wq_b_hca 2048x64, wq_b_dsa 1024x64, lm_head 12576x256): ns=8
      (2.0-2.1x faster than WMMA at T=12, avoids ns=16/32 partial-buffer overhead).
    - Narrow-K projections (nt <= 64: wo_b 256x64): ns=16.
    - Wide-K projections (mt <= 256, nt >= 256: wq_a, fc1_lt, sh_gu): ns=32.
    - Mid-K projections (mt <= 256, nt == 128: sh_dn, fc2_lt): ns=32 (M<=8) / ns=16 (M>8).
    """
    if nt < 16:
        return max(1, nt)
    if mt >= 512:
        return 8
    if nt <= 64:
        return 16
    if nt >= 256:
        return 32
    return 32 if M <= 8 else 16

def htr_k5sp_linear_pre_prologued(xt, xs, tok, qweight, scales, sv, bias=None, accum_out=None):
    """Execute an ERNIE-5.5 K=5 linear (unsplit or repacked) using pre-computed (xt, xs, tok)."""
    import torch
    import htr.ops as htr_ops
    M = tok.shape[0]
    mt, nt = qweight.shape[0], qweight.shape[1]
    if M == 0:
        return xt.new_empty((0, mt * 16), dtype=torch.bfloat16)
    wmma_min_m, use_ns1_tall, ns1_min_mt, m4_max_ns = _get_k5sp_cfg()
    from .fast_ops import get_k5_sp_prefill
    sp_ext = get_k5_sp_prefill()
    if htr_ops.K5_W32SOA and mt >= 4096 and nt >= 160 and qweight.shape[2] == 40:
        htr_ops.maybe_repack_k5_w32soa(qweight)
    if (
        htr_ops.is_k5_w32soa(qweight)
        and sp_ext is not None
        and hasattr(sp_ext, "gemv_k5_w32soa_epi")
        and qweight.shape[2] == 40
        and (mt % 8) == 0
        and (nt % 4) == 0
    ):
        out_w32 = sp_ext.gemv_k5_w32soa_epi(
            qweight, xt, xs, tok, scales, float(htr_ops.CB), sv, bias
        )
        if accum_out is not None:
            accum_out.add_(out_w32)
            return accum_out
        return out_w32
    if qweight.data_ptr() not in _REPACKED_K5_PTRS:
        # Unsplit qw [mt, nt, 40]: zero-repack full-speed decode + concurrent T=9..16 GEMV + v28 4x4 WMMA prefill!
        if (
            _USE_K5_UNSPLIT_FAST
            and (mt % 8) == 0
            and sp_ext is not None
            and hasattr(sp_ext, "gemv_k5_unsplit_epi")
            and _use_k5_unsplit_gemv(M, mt)
        ):
            cnt = htr_ops.counters(xt.device)
            ns = _k5_unsplit_nsplit(mt, nt, M)
            _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
            out_g = sp_ext.gemv_k5_unsplit_epi(
                qweight, xt, xs, tok, scales, float(htr_ops.CB), sv, bias, cnt, ns, _e8
            )
            return out_g + accum_out if accum_out is not None else out_g
        if M < wmma_min_m and M <= htr_ops.GEMV_MAX_M:
            cnt = htr_ops.counters(xt.device)
            ns = htr_ops.nsplit_for(mt, nt, M)
            _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
            return htr_ops.ext().gemv_epi(
                qweight, xt, xs, tok, scales, htr_ops.CB, sv, bias, cnt, ns, 0, _e8
            )
        if sp_ext is not None and hasattr(sp_ext, "dense_prefill_wmma_unsplit") and (mt % 8) == 0:
            if accum_out is not None and getattr(sp_ext, "SUPPORTS_UNSPLIT_ACCUM_OUT", False):
                return sp_ext.dense_prefill_wmma_unsplit(qweight, xt, tok, scales, float(htr_ops.CB), sv, bias, 0, accum_out)
            out_u = sp_ext.dense_prefill_wmma_unsplit(qweight, xt, tok, scales, float(htr_ops.CB), sv, bias, 0)
            return out_u + accum_out if accum_out is not None else out_u
        xt_2d = xt.permute(0, 2, 1, 3).reshape(-1, nt * 16)[:M].contiguous() if xt.dim() == 4 else xt
        return htr_ops._dpw_ext().dense_prefill_wmma(qweight, xt_2d, tok, scales, htr_ops.CB, sv, bias)
    flat = qweight.view(-1)
    n16 = mt * nt * 32
    p16 = flat[:n16].view(mt, nt, 32)
    p4 = flat[n16:].view(mt, nt, 8)
    if M < wmma_min_m:
        if use_ns1_tall and mt >= ns1_min_mt and M <= 8 and sp_ext is not None and hasattr(sp_ext, "gemv_k5_sp16_ns1"):
            return sp_ext.gemv_k5_sp16_ns1(p16, p4, xt, xs, tok, scales, float(htr_ops.CB), sv, bias)
        cnt = htr_ops.counters(xt.device)
        k5sp = htr_ops._k5sp_ext()
        ns = htr_ops.nsplit_for(mt, nt, M)
        if m4_max_ns > 0 and M >= 4 and mt >= 64 and ns > m4_max_ns:
            ns = m4_max_ns
        _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
        return k5sp.gemv_k5_sp16_epi(
            p16, p4, xt, xs, tok, scales, htr_ops.CB, sv, bias, cnt, ns, 0, _e8
        )
    return sp_ext.dense_prefill_wmma_sp16(p16, p4, xt, tok, scales, float(htr_ops.CB), sv, bias, 0)


def _patch_htr_linear_for_repacked_k5() -> None:
    """Route in-place repacked ERNIE-5.5 K=5 weights through aligned b128+SAD_HI GEMV (M<=16) & WMMA (M>=17)."""
    global _K5_SP_LINEAR_PATCHED
    if _K5_SP_LINEAR_PATCHED:
        return
    try:
        import htr.ops as htr_ops
    except Exception:
        return
    orig_impl = getattr(htr_ops, "_linear_impl", None)
    if orig_impl is None or getattr(orig_impl, "_ernie5_k5sp_inplace", False):
        _K5_SP_LINEAR_PATCHED = True
        return

    import os
    # Route M >= 9 directly to single-pass split-plane WMMA (NB=1 at M=9..16 reads weights 1x instead of 2x chunked GEMV!)
    wmma_min_m = int(os.environ.get("ERNIE_K5_SP_WMMA_MIN_M", "9"))
    use_ns1_tall = os.environ.get("ERNIE_K5_SP_NS1", "0") == "1"
    # mt >= 512 covers o_gate (46x/step, 64 WGs=1.6 WGs/CU), wq_b (40x), q_b_proj/kv_b_proj (12x), and lm_head (2x)
    ns1_min_mt = int(os.environ.get("ERNIE_K5_SP_NS1_MIN_MT", "512"))
    # Optional cap on split-K ns for M>=4 ERNIE-5.5 mt>=256 linears (0 = default htr_ops.nsplit_for)
    m4_max_ns = int(os.environ.get("ERNIE_K5_SP_M4_MAX_NS", "0"))

    wmma_unsplit_max_m = int(os.environ.get("ERNIE_K5_UNSPLIT_WMMA_MAX_M", "8192"))

    @functools.wraps(orig_impl)
    def _linear_impl_k5sp(x2, qweight, scales, su, sv, bias):
        if qweight.data_ptr() not in _REPACKED_K5_PTRS:
            import torch
            M = x2.shape[0]
            if (
                _serving_ernie5
                and x2.dtype == torch.bfloat16
                and qweight.dim() == 3
                and qweight.shape[2] == 40
                and (qweight.shape[0] % 8) == 0
            ):
                mt = qweight.shape[0]
                nt = qweight.shape[1]
                if htr_ops.K5_W32SOA and mt >= 4096 and nt >= 160:
                    htr_ops.maybe_repack_k5_w32soa(qweight)
                if htr_ops.is_k5_w32soa(qweight) and (nt % 4) == 0:
                    from .fast_ops import get_k5_sp_prefill
                    sp_ext = get_k5_sp_prefill()
                    if sp_ext is not None and hasattr(sp_ext, "gemv_k5_w32soa_epi"):
                        xt, xs, tok = htr_ops.ext().prologue(x2, su)
                        return sp_ext.gemv_k5_w32soa_epi(
                            qweight, xt, xs, tok, scales, float(htr_ops.CB), sv, bias
                        )
                if _USE_K5_UNSPLIT_FAST and _use_k5_unsplit_gemv(M, mt):
                    from .fast_ops import get_k5_sp_prefill
                    sp_ext = get_k5_sp_prefill()
                    if sp_ext is not None and hasattr(sp_ext, "gemv_k5_unsplit_epi"):
                        if not getattr(_linear_impl_k5sp, "_w24_logged", False):
                            _linear_impl_k5sp._w24_logged = True
                            print(f"ERNIE_WAVE24_K5_UNSPLIT_ACTIVE first_shape={tuple(qweight.shape)} M={M}", flush=True)
                        nt = qweight.shape[1]
                        xt, xs, tok = htr_ops.ext().prologue(x2, su)
                        cnt = htr_ops.counters(x2.device)
                        ns = htr_ops.nsplit_for(mt, nt, min(M, 8))
                        if nt >= 32:
                            ns = min(32, max(8, ((ns + 7) // 8) * 8))
                            # Wave 20: ensure ns_eff % 8 == 0 (e8=1)! Specifically nt=96 (K=1536) with ns=16
                            # rounds to ns_eff=12 (e8=0!), collapsing BW to 58-132 GB/s; ns=8 gives ns_eff=8 (e8=1)!
                            if nt == 96:
                                ns = 8
                            elif nt == 256 and mt <= 256 and M >= 4:
                                ns = 16
                            elif htr_ops._ns_eff(mt, nt, ns) % 8 != 0:
                                for _c in (8, 16, 24, 32):
                                    if _c <= nt and htr_ops._ns_eff(mt, nt, _c) % 8 == 0:
                                        ns = _c
                                        break
                        _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
                        return sp_ext.gemv_k5_unsplit_epi(
                            qweight, xt, xs, tok, scales, float(htr_ops.CB), sv, bias, cnt, ns, _e8
                        )
                if wmma_min_m <= M <= wmma_unsplit_max_m:
                    from .fast_ops import get_k5_sp_prefill
                    sp_ext = get_k5_sp_prefill()
                    if sp_ext is not None and hasattr(sp_ext, "dense_prefill_wmma_unsplit"):
                        if M >= 256 and mt >= 64 and qweight.shape[1] >= 64 and x2.dtype == torch.bfloat16 and hasattr(sp_ext, "prologue_b16_m256"):
                            xt, tok = sp_ext.prologue_b16_m256(x2, su)
                            return sp_ext.dense_prefill_wmma_unsplit(
                                qweight, xt, tok, scales, float(htr_ops.CB), sv, bias, 256
                            )
                        xt, xs, tok = htr_ops.ext().prologue(x2, su)
                        return sp_ext.dense_prefill_wmma_unsplit(
                            qweight, xt, tok, scales, float(htr_ops.CB), sv, bias, 0
                        )
            return orig_impl(x2, qweight, scales, su, sv, bias)
        import torch
        M = x2.shape[0]
        mt, nt = qweight.shape[0], qweight.shape[1]
        if M == 0:
            return x2.new_empty((0, mt * 16))
        flat = qweight.view(-1)
        n16 = mt * nt * 32
        p16 = flat[:n16].view(mt, nt, 32)
        p4 = flat[n16:].view(mt, nt, 8)
        E = htr_ops.ext()
        if M < wmma_min_m:
            od = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[x2.dtype]
            xt, xs, tok = E.prologue(x2, su)
            # Zero-partial, zero-atomic single-pass ns=1 for tall matrices (o_gate 8192x1024, wq_b 32768x1024, q_b/kv_b, lm_head)
            if use_ns1_tall and mt >= ns1_min_mt and M <= 8 and od == 0:
                from .fast_ops import get_k5_sp_prefill
                sp_ext = get_k5_sp_prefill()
                if sp_ext is not None and hasattr(sp_ext, "gemv_k5_sp16_ns1"):
                    return sp_ext.gemv_k5_sp16_ns1(p16, p4, xt, xs, tok, scales, float(htr_ops.CB), sv, bias)
            cnt = htr_ops.counters(x2.device)
            k5sp = htr_ops._k5sp_ext()
            if M <= htr_ops.GEMV_MAX_M:
                ns = htr_ops.nsplit_for(mt, nt, M)
                if m4_max_ns > 0 and M >= 4 and mt >= 64 and ns > m4_max_ns:
                    ns = m4_max_ns
                _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
                return k5sp.gemv_k5_sp16_epi(
                    p16, p4, xt, xs, tok, scales, htr_ops.CB, sv, bias, cnt, ns, od, _e8
                )
            outs = []
            for r0 in range(0, M, htr_ops.GEMV_MAX_M):
                r1 = min(M, r0 + htr_ops.GEMV_MAX_M)
                ns = htr_ops.nsplit_for(mt, nt, r1 - r0)
                _e8 = int(htr_ops.EPI8 and htr_ops._ns_eff(mt, nt, ns) % 8 == 0)
                outs.append(
                    k5sp.gemv_k5_sp16_epi(
                        p16, p4, xt[r0:r1], xs[r0:r1], tok[r0:r1],
                        scales, htr_ops.CB, sv, bias, cnt, ns, od, _e8,
                    )
                )
            return torch.cat(outs)
        from .fast_ops import get_k5_sp_prefill
        sp_ext = get_k5_sp_prefill()
        x_in = x2 if x2.dtype == torch.bfloat16 else x2.to(torch.bfloat16)
        if M >= 256 and mt >= 64 and nt >= 64 and hasattr(sp_ext, "prologue_b16_m256"):
            xt, tok = sp_ext.prologue_b16_m256(x_in, su)
            y = sp_ext.dense_prefill_wmma_sp16(p16, p4, xt, tok, scales, float(htr_ops.CB), sv, bias, 256)
        else:
            xt, xs, tok = E.prologue(x_in, su)
            y = sp_ext.dense_prefill_wmma_sp16(p16, p4, xt, tok, scales, float(htr_ops.CB), sv, bias, 0)
        return y if x2.dtype == torch.bfloat16 else y.to(x2.dtype)

    _linear_impl_k5sp._ernie5_k5sp_inplace = True  # type: ignore[attr-defined]
    htr_ops._linear_impl = _linear_impl_k5sp
    _K5_SP_LINEAR_PATCHED = True


def repack_ernie_k5_splitplane_inplace(model) -> None:
    """Repack ERNIE-5.5 K=5 dense weights into 16B+4B split-plane layout in-place (0 extra VRAM)."""
    global _serving_ernie5
    _serving_ernie5 = True
    import os
    import torch
    if os.environ.get("ERNIE_K5_SP_INPLACE", "0") != "1":
        _patch_htr_linear_for_repacked_k5()
        return
        return
    from .fast_ops import get_k5_sp_prefill
    sp_ext = get_k5_sp_prefill()
    if sp_ext is None:
        return
    # Verify k5_splitplane.so is loadable too
    try:
        import htr.ops as htr_ops
        htr_ops._k5sp_ext()
    except Exception as exc:
        logger.warning("ERNIE K5 split-plane disabled (k5_splitplane.so unavailable: %r)", exc)
        return
    _patch_htr_linear_for_repacked_k5()

    # Collect wo_a_groups parameter pointers so we never touch them (htr_wo_a_ernie.so owns them!)
    skip_ptrs: set[int] = set()
    for mod in model.modules():
        if hasattr(mod, "wo_a_groups"):
            for g in mod.wo_a_groups:
                qw = getattr(g, "htr_qweight", None)
                if qw is not None:
                    skip_ptrs.add(qw.data_ptr())

    n_repacked = 0
    total_bytes = 0
    for name, mod in model.named_modules():
        qw = getattr(mod, "htr_qweight", None)
        if qw is None or not isinstance(qw, torch.Tensor):
            continue
        if not qw.is_cuda or qw.dim() != 3 or qw.shape[2] != 40 or qw.dtype != torch.int32:
            continue
        if (qw.shape[0] % 8) != 0:
            continue
        ptr = qw.data_ptr()
        if ptr in skip_ptrs or ptr in _REPACKED_K5_PTRS:
            continue
        packed = sp_ext.repack_k5_packed(qw.data.contiguous())
        qw.data = packed
        _REPACKED_K5_PTRS.add(qw.data_ptr())
        n_repacked += 1
        total_bytes += qw.numel() * 4
    if n_repacked > 0:
        logger.info(
            "ERNIE-5.5 K=5 in-place split-plane repack complete: %d matrices (%.2f GiB, 0.00 GiB extra VRAM)",
            n_repacked,
            total_bytes / (1024 ** 3),
        )


def _register_parsers() -> None:
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    for name in ("ernie5", "ernie55"):
        ReasoningParserManager.register_lazy_module(
            name,
            "vllm_ernie_htr.reasoning_parser",
            "Ernie5ParserReasoningAdapter",
        )
        ToolParserManager.register_lazy_module(
            name,
            "vllm_ernie_htr.tool_parser",
            "Ernie5ToolParser",
        )


def _register_renderer() -> None:
    from vllm.renderers.registry import RENDERER_REGISTRY, RendererRegistry
    from vllm.tokenizers.registry import TokenizerRegistry

    TokenizerRegistry.register(
        ERNIE5_TOKENIZER_MODE, "vllm.tokenizers.hf", "CachedHfTokenizer"
    )
    RENDERER_REGISTRY.register(
        ERNIE5_TOKENIZER_MODE,
        "vllm_ernie_htr.renderer",
        "Ernie5_5Renderer",
    )

    orig = RendererRegistry.load_renderer
    if getattr(orig, "_ernie5_default_renderer", False):
        return

    @functools.wraps(orig)
    def load_renderer(self, renderer_mode, config, tokenizer):
        global _serving_ernie5
        if config.model_config.hf_config.model_type == ERNIE5_MODEL_TYPE:
            _serving_ernie5 = True
            if renderer_mode == "hf":
                renderer_mode = ERNIE5_TOKENIZER_MODE
        return orig(self, renderer_mode, config, tokenizer)

    load_renderer._ernie5_default_renderer = True  # type: ignore[attr-defined]
    RendererRegistry.load_renderer = load_renderer


def _without_injected_enable_thinking(orig):
    if getattr(orig, "_ernie5_enable_thinking", False):
        return orig

    @functools.wraps(orig)
    def build_chat_params(self, *args, **kwargs):
        params = orig(self, *args, **kwargs)
        template_kwargs = params.chat_template_kwargs
        if (
            not _serving_ernie5
            or "enable_thinking" not in template_kwargs
            or "enable_thinking" in (self.chat_template_kwargs or {})
        ):
            return params
        return dataclasses.replace(
            params,
            chat_template_kwargs={
                k: v for k, v in template_kwargs.items() if k != "enable_thinking"
            },
        )

    build_chat_params._ernie5_enable_thinking = True  # type: ignore[attr-defined]
    return build_chat_params


def _patch_enable_thinking() -> None:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

    for cls in (ChatCompletionRequest, ResponsesRequest):
        cls.build_chat_params = _without_injected_enable_thinking(cls.build_chat_params)



def _patch_kv_block_zeroer() -> None:
    """Wave 50B: Replace Triton _zero_kv_blocks_kernel with native 233.5 GB/s NT u4v HIP zeroer."""
    try:
        from vllm.v1.worker import utils as _wu
        from vllm.utils.torch_utils import async_tensor_h2d
    except Exception:
        return
    cls = getattr(_wu, "KVBlockZeroer", None)
    if cls is None:
        return
    orig = getattr(cls, "zero_block_ids", None)
    if orig is None or getattr(orig, "_ernie5_nt_hip", False):
        return

    @functools.wraps(orig)
    def _zero_block_ids_hip(self, block_ids):
        if not block_ids or self._meta is None:
            return
        from .fast_ops import get_fast_ops
        fops = get_fast_ops()
        if fops is not None and hasattr(fops, "zero_kv_blocks_nt"):
            seg_addrs, seg_block_strides, seg_page_sizes, _mc, _bs, _ns = self._meta
            if seg_addrs.is_cuda:
                import torch
                idx = async_tensor_h2d(block_ids, device=self.device, dtype=torch.int64)
                fops.zero_kv_blocks_nt(seg_addrs, seg_block_strides, seg_page_sizes, idx)
                return
        return orig(self, block_ids)

    _zero_block_ids_hip._ernie5_nt_hip = True  # type: ignore[attr-defined]
    cls.zero_block_ids = _zero_block_ids_hip


def _patch_skip_ernie_mixed_kv_zeroing() -> None:
    """Wave 58: Skip redundant mixed-precision KV block zeroing for ERNIE-5.5 HCA/DSA.

    vLLM enables KVBlockZeroer whenever ``has_mamba_layers or has_mixed_precision_kv_cache``.
    ERNIE-5.5 has ZERO Mamba layers, but triggers ``has_mixed_precision_kv_cache`` because
    its HCA compressor ``state_cache`` is FP32 while HCA/DSA/Indexer KV caches are uint8.
    Every ERNIE-5.5 KV-reading kernel (HCA prefill/decode, DSA sparse MLA, FP8/MXFP4
    indexer prefill/decode, c128 gather, save_partial_states/compress_c128) strictly
    bounds-checks ``slot >= 0`` / ``pos < seq_len`` before loading DRAM and overwrites
    before reading, so zeroing all 52 segments per allocated block (~3.6 GB/4K chunk,
    -84 ms Phase A / -22 ms Phase B / ~-220 ms per 32K prefill) is completely redundant.

    Strictly scoped:
      - NEVER disables zeroing when ``has_mamba_layers`` is True (Qwen3.8/GDN safe).
      - ONLY skips for ERNIE-5.5 HCA/DSA configs (detected by compressor/indexer layers).
      - Opt-out via ``ERNIE_SKIP_MIXED_KV_ZERO=0`` (falls back to native NT HIP zeroer).
    """
    try:
        from vllm.v1.kv_cache_interface import KVCacheConfig
    except Exception:
        return
    prop = getattr(KVCacheConfig, "needs_kv_cache_zeroing", None)
    if not isinstance(prop, property) or prop.fget is None:
        return
    if getattr(prop.fget, "_ernie5_skip_mixed_zero", False):
        return
    orig_fget = prop.fget

    @functools.wraps(orig_fget)
    def _needs_kv_cache_zeroing_ernie(self) -> bool:
        if self.has_mamba_layers:
            return True
        if os.environ.get("ERNIE_SKIP_MIXED_KV_ZERO", "1") == "0":
            return bool(orig_fget(self))
        groups = getattr(self, "kv_cache_groups", None) or ()
        is_ernie_hca_dsa = any(
            (".compressor" in ln or ".indexer" in ln)
            for g in groups
            for ln in getattr(g, "layer_names", ())
        )
        if is_ernie_hca_dsa:
            return False
        return bool(orig_fget(self))

    _needs_kv_cache_zeroing_ernie._ernie5_skip_mixed_zero = True  # type: ignore[attr-defined]
    KVCacheConfig.needs_kv_cache_zeroing = property(
        _needs_kv_cache_zeroing_ernie, prop.fset, prop.fdel, prop.__doc__
    )



def _patch_rocm_ragged_graph_buffers() -> None:
    """Fix ROCm DeepSeek-V4/ERNIE-5.5 ragged graph buffer sizing for max_num_seqs >= 5 + DSpark.

    Upstream rocm.py allocates `max_tokens = max(32, max_num_seqs * (1 + num_spec))`, whereas
    warmup_kernels() schedules `1 + decode_query_len = 2 + num_spec` tokens per request
    (e.g., mns=8, k=5 -> 56 decode tokens -> 57 indptr entries > 49 buffer!), crashing on boot.
    """
    try:
        import torch
        import vllm.models.deepseek_v4.amd.rocm as dsv4_rocm
    except Exception:
        return

    def _needed_tokens(builder) -> int:
        sc = builder.vllm_config.scheduler_config
        sp = builder.vllm_config.speculative_config
        ns = int(getattr(sp, "num_speculative_tokens", 0) or 0) if sp is not None else 0
        # Cover warmup_kernels (2 + ns per seq) + mixed short-prompt batches cleanly
        return min(
            int(sc.max_num_batched_tokens),
            max(64, int(sc.max_num_seqs) * (2 + ns)),
        )

    swa_cls = getattr(dsv4_rocm, "DeepseekV4ROCMAiterSparseSWAMetadataBuilder", None)
    if swa_cls is not None and not getattr(swa_cls.__init__, "_ernie5_ragged_fix", False):
        orig_swa_init = swa_cls.__init__

        @functools.wraps(orig_swa_init)
        def _swa_init_wrapped(self, *args, **kwargs):
            orig_swa_init(self, *args, **kwargs)
            need = _needed_tokens(self)
            cur = int(self.decode_swa_ragged_indptr_buffer.shape[0]) - 1
            if need > cur:
                w = max(int(self.window_size), int(self.noncausal_index_width))
                self.decode_swa_ragged_indices_buffer = torch.empty(
                    need * w, dtype=torch.int32, device=self.device
                )
                self.decode_swa_ragged_indptr_buffer = torch.empty(
                    need + 1, dtype=torch.int32, device=self.device
                )

        _swa_init_wrapped._ernie5_ragged_fix = True  # type: ignore[attr-defined]
        swa_cls.__init__ = _swa_init_wrapped

    mla_cls = getattr(dsv4_rocm, "DeepseekV4ROCMAiterMLASparseMetadataBuilder", None)
    if mla_cls is not None and not getattr(mla_cls.__init__, "_ernie5_ragged_fix", False):
        orig_mla_init = mla_cls.__init__

        @functools.wraps(orig_mla_init)
        def _mla_init_wrapped(self, *args, **kwargs):
            orig_mla_init(self, *args, **kwargs)
            if getattr(self, "compress_ratio", 0) == 128:
                need = _needed_tokens(self)
                c128a_w = int(self.c128a_max_compressed)
                gbuf = getattr(self, "c128a_global_decode_buffer", None)
                if gbuf is not None and need > int(gbuf.shape[0]):
                    self.c128a_global_decode_buffer = torch.empty(
                        (need, c128a_w), dtype=torch.int32, device=self.device
                    )
                    self.c128a_decode_lens_buffer = torch.empty(
                        need, dtype=torch.int32, device=self.device
                    )
                if self.c128a_decode_topk_ragged_indptr_buffer is not None:
                    cur = int(self.c128a_decode_topk_ragged_indptr_buffer.shape[0]) - 1
                    if need > cur:
                        self.c128a_decode_topk_ragged_indices_buffer = torch.empty(
                            need * c128a_w, dtype=torch.int32, device=self.device
                        )
                        self.c128a_decode_topk_ragged_indptr_buffer = torch.empty(
                            need + 1, dtype=torch.int32, device=self.device
                        )

        _mla_init_wrapped._ernie5_ragged_fix = True  # type: ignore[attr-defined]
        mla_cls.__init__ = _mla_init_wrapped


def apply_patches() -> None:
    global _applied
    if _applied:
        return
    _applied = True
    _patch_config_registry()
    _patch_breakable_cudagraph()
    _patch_arch_config_convertors()
    _patch_speculative_config()
    _patch_dspark_attention_backend()
    _patch_htr_native_policy_for_dspark()
    _register_parsers()
    _register_renderer()
    _patch_enable_thinking()
    _patch_rocm_paged_mqa_logits_triton()
    _patch_kv_block_zeroer()
    _patch_skip_ernie_mixed_kv_zeroing()
    _patch_rocm_ragged_graph_buffers()
    if _dspark_draft_filter_enabled():
        try:
            import q38spec
            q38spec._patch_mrv2()
        except Exception as exc:
            logger.warning("ERNIE_DSPARK_DRAFT_FILTER early q38spec init failed: %r", exc)


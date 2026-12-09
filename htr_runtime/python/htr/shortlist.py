# SPDX-License-Identifier: Apache-2.0
"""0-RAM Adaptive Vocab Shortlist for HTR-W1 Draft LM Heads (DSpark-5 & Qwen3.8 MTP-3).

Cross-ports htr-xdna-server's Wave 36B/73C zero-RAM adaptive vocab shortlist to vLLM-HTR:
  - Because HTR-W1 applies independent H128 Hadamard rotations to each 128-row output block,
    slicing `lm_head` to `[0 .. vocab_cap)` (with `vocab_cap % 128 == 0`, default 65,536) plus
    aligned special-token tail blocks `[tail_v0 .. tail_v1)` requires ZERO extra VRAM and
    produces mathematically identical logits on every scored row!
  - Unscored rows are filled with `-inf` so downstream MultiMax, Markov bias, top-k/top-p
    draft filtering, and speculative rejection sampling remain 100% LOSSLESS (target
    verification always computes full-vocab `p(x)`, so any mass outside the shortlist is
    recovered exactly on rejection).
  - Mirrors SO4's 32-token sliding `mtp_hi_mask` per request: whenever >= `hi_thresh` (default 3)
    of the last 32 non-special tokens fall in `[vocab_cap, tail_v0)` (e.g., CJK / multilingual),
    eager steps seamlessly fall back to the full vocabulary.
"""

from __future__ import annotations

import os
from collections.abc import Iterable


def align_shortlist_bounds(
    vocab_size: int,
    padded_vocab: int,
    vocab_cap: int = 65536,
    tail_rows: int = 512,
) -> tuple[int, int, int]:
    """Compute exact 128-row-aligned `(vcap, tail_v0, tail_v1)` bounds.

    Guarantees:
      - `vcap % 128 == 0`, `tail_v0 % 128 == 0`, `tail_v1 % 128 == 0`
      - `tail_v0 >= vcap` and `tail_v1 <= padded_vocab`
      - All special tokens in `[max(vcap, vocab_size - tail_rows), vocab_size)` are covered.
    Returns `(0, 0, 0)` if `vocab_cap <= 0` or `vocab_cap + tail_rows >= vocab_size` (shortlist disabled).
    """
    if vocab_size <= 0 or padded_vocab < vocab_size or (padded_vocab % 128) != 0:
        return 0, 0, 0
    if vocab_cap <= 0:
        return 0, 0, 0
    vcap = (int(vocab_cap) // 128) * 128
    if vcap < 128 or vcap >= vocab_size:
        return 0, 0, 0
    t_rows = max(128, ((int(tail_rows) + 127) // 128) * 128)
    raw_t0 = max(vcap, vocab_size - t_rows)
    tail_v0 = (raw_t0 // 128) * 128
    if tail_v0 < vcap:
        tail_v0 = vcap
    tail_v1 = min(padded_vocab, ((vocab_size + 127) // 128) * 128)
    if tail_v1 <= tail_v0:
        tail_v0 = tail_v1 = 0
    # Require meaningful DRAM savings (at least 25% of rows skipped)
    scored = vcap + max(0, tail_v1 - tail_v0)
    if scored * 4 >= vocab_size * 3:
        return 0, 0, 0
    return vcap, tail_v0, tail_v1


class AdaptiveVocabShortlistPolicy:
    """Per-request 32-token sliding `hi_mask` policy (direct port of SO4 Wave 36B/73C)."""

    def __init__(
        self,
        vocab_size: int,
        padded_vocab: int | None = None,
        vocab_cap: int = 65536,
        tail_rows: int = 512,
        hi_thresh: int = 3,
        graph_enabled: bool = True,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.padded_vocab = int(padded_vocab) if padded_vocab is not None else ((self.vocab_size + 127) // 128) * 128
        self.hi_thresh = max(1, int(hi_thresh))
        self.graph_enabled = bool(graph_enabled)
        self.vcap, self.tail_v0, self.tail_v1 = align_shortlist_bounds(
            self.vocab_size, self.padded_vocab, vocab_cap, tail_rows
        )
        self.enabled = self.vcap > 0
        self._req_masks: dict[int, int] = {}
        self._global_mask: int = 0
        self.stats = {"shortlist_calls": 0, "full_fallback_calls": 0}

    def is_special_tail(self, token_id: int) -> bool:
        return self.tail_v0 > 0 and self.tail_v0 <= token_id < self.vocab_size

    def observe_token(self, req_id: int | None, token_id: int) -> None:
        """Update 32-bit sliding window for `req_id` (special tail tokens never set hi bit!)."""
        if not self.enabled or token_id < 0 or token_id >= self.vocab_size:
            return
        if self.is_special_tail(token_id):
            return
        bit = 1 if token_id >= self.vcap else 0
        self._global_mask = ((self._global_mask << 1) & 0xFFFFFFFF) | bit
        if req_id is not None:
            prev = self._req_masks.get(int(req_id), 0)
            self._req_masks[int(req_id)] = ((prev << 1) & 0xFFFFFFFF) | bit

    def observe_batch(self, req_ids: Iterable[int] | None, token_ids: Iterable[int]) -> None:
        if not self.enabled:
            return
        if req_ids is None:
            for tid in token_ids:
                self.observe_token(None, int(tid))
        else:
            for rid, tid in zip(req_ids, token_ids):
                self.observe_token(int(rid), int(tid))

    def clear_req(self, req_id: int) -> None:
        self._req_masks.pop(int(req_id), None)

    def req_hi_count(self, req_id: int | None = None) -> int:
        mask = self._global_mask if req_id is None else self._req_masks.get(int(req_id), 0)
        return mask.bit_count()

    def should_use_shortlist(
        self,
        active_req_ids: Iterable[int] | None = None,
        *,
        capturing: bool = False,
    ) -> bool:
        if not self.enabled:
            return False
        if capturing:
            return self.graph_enabled
        if active_req_ids is not None:
            for rid in active_req_ids:
                if self._req_masks.get(int(rid), 0).bit_count() >= self.hi_thresh:
                    return False
            return True
        return self._global_mask.bit_count() < self.hi_thresh


def htr_shortlist_linear(
    x2,
    qweight,
    scales,
    su,
    sv,
    bias,
    vcap: int,
    tail_v0: int,
    tail_v1: int,
    vocab_size: int,
    *,
    pad_value: float = float("-inf"),
):
    """0-RAM HTR-W1 shortlist linear projection (`[0..vcap)` + `[tail_v0..tail_v1)` -> `[M, vocab_size]`).

    Uses exact 0-copy slices of H128-aligned 128-row blocks in `qweight`/`scales`/`sv` and
    fills unscored logits with `-inf` (100% lossless under speculative rejection sampling).
    """
    import torch
    from . import ops as htr_ops

    M = x2.shape[0]
    # If HTR_K5_W32SOA=1, repack full base lm_head qweight BEFORE slicing so full & shortlist share layout
    try:
        import htr.ops as _htr_ops
        if _htr_ops.K5_W32SOA:
            _htr_ops.maybe_repack_k5_w32soa(qweight)
    except Exception:
        pass
    mt_cap = vcap // 16
    y_head = htr_ops._linear_impl(
        x2,
        qweight[:mt_cap],
        scales[:vcap],
        su,
        sv[: vcap // 8],
        None if bias is None else bias[:vcap],
    )
    out = torch.full((M, vocab_size), pad_value, dtype=y_head.dtype, device=x2.device)
    out[:, :vcap] = y_head
    if tail_v1 > tail_v0:
        mt_t0 = tail_v0 // 16
        mt_t1 = tail_v1 // 16
        y_tail = htr_ops._linear_impl(
            x2,
            qweight[mt_t0:mt_t1],
            scales[tail_v0:tail_v1],
            su,
            sv[tail_v0 // 8 : tail_v1 // 8],
            None if bias is None else bias[tail_v0:tail_v1],
        )
        end_v = min(vocab_size, tail_v1)
        out[:, tail_v0:end_v] = y_tail[:, : end_v - tail_v0]
    return out


def compute_shortlist_logits(
    lm_head,
    hidden_states,
    policy: AdaptiveVocabShortlistPolicy,
    *,
    active_req_ids: Iterable[int] | None = None,
    vocab_size: int | None = None,
    logit_scale: float = 1.0,
):
    """Compute draft logits via 0-RAM shortlist if eligible, else return `None` (caller runs full head)."""
    import torch
    import torch.nn.functional as F

    if lm_head is None or not policy.enabled:
        return None
    if getattr(lm_head, "tp_size", 1) != 1:
        return None
    capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
    if not policy.should_use_shortlist(active_req_ids, capturing=capturing):
        policy.stats["full_fallback_calls"] += 1
        return None

    V = int(vocab_size) if vocab_size is not None else policy.vocab_size
    x2 = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
    qw = getattr(lm_head, "htr_qweight", None)
    if qw is not None and qw.dim() == 3:
        padded_v = int(qw.shape[0]) * 16
        if policy.vcap <= padded_v and policy.tail_v1 <= padded_v:
            out = htr_shortlist_linear(
                x2,
                qw,
                lm_head.htr_scales,
                lm_head.htr_su,
                lm_head.htr_sv,
                getattr(lm_head, "bias", None),
                policy.vcap,
                policy.tail_v0,
                policy.tail_v1,
                V,
            )
            if logit_scale != 1.0:
                out = out * logit_scale
            policy.stats["shortlist_calls"] += 1
            return out

    w = getattr(lm_head, "weight", None)
    if w is not None and w.dim() == 2 and w.shape[0] >= V:
        bias = getattr(lm_head, "bias", None)
        y_head = F.linear(x2, w[: policy.vcap], None if bias is None else bias[: policy.vcap])
        out = torch.full((x2.shape[0], V), float("-inf"), dtype=y_head.dtype, device=x2.device)
        out[:, : policy.vcap] = y_head
        if policy.tail_v1 > policy.tail_v0:
            end_v = min(V, policy.tail_v1)
            y_tail = F.linear(
                x2, w[policy.tail_v0 : end_v], None if bias is None else bias[policy.tail_v0 : end_v]
            )
            out[:, policy.tail_v0 : end_v] = y_tail
        if logit_scale != 1.0:
            out = out * logit_scale
        policy.stats["shortlist_calls"] += 1
        return out

    return None


def make_policy_from_env(
    vocab_size: int,
    prefix: str = "HTR_MTP",
    default_cap: int = 65536,
    default_tail: int = 512,
    padded_vocab: int | None = None,
) -> AdaptiveVocabShortlistPolicy | None:
    """Construct an `AdaptiveVocabShortlistPolicy` when `<prefix>_SHORTLIST=1`."""
    if os.environ.get(f"{prefix}_SHORTLIST", "0") != "1":
        return None
    cap = int(os.environ.get(f"{prefix}_VOCAB_CAP", str(default_cap)))
    tail = int(os.environ.get(f"{prefix}_TAIL_ROWS", str(default_tail)))
    hi_th = int(os.environ.get(f"{prefix}_HI_THRESH", "3"))
    graph_ok = os.environ.get("HTR_SHORTLIST_GRAPH", "1") == "1"
    pol = AdaptiveVocabShortlistPolicy(
        vocab_size=vocab_size,
        padded_vocab=padded_vocab,
        vocab_cap=cap,
        tail_rows=tail,
        hi_thresh=hi_th,
        graph_enabled=graph_ok,
    )
    return pol if pol.enabled else None

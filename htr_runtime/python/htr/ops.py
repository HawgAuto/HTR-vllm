"""Python entry points for the HTR-W1 GPU kernels (torch extension built on first use) + torch custom op htr::linear."""
import os
import torch
from . import wire
from . import dense_wmma
DENSE_WMMA = dense_wmma.enabled()

_EXT = None
CB = wire.cbscale()
_COUNTERS = {}


def ext():
    global _EXT
    if _EXT is None and os.environ.get("HTR_NATIVE_DIR"):
        from htr_native import load_native
        _EXT = load_native("htr_kernels")
    if _EXT is None:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
        bd = os.environ.get("HTR_BUILD_DIR") or os.path.join(d, "build_" + ("rocm" if torch.version.hip else "cuda"))
        os.makedirs(bd, exist_ok=True)
        flags = ["-O3"] + (["--offload-arch=" + os.environ.get("HTR_ARCH", "gfx1151")] if torch.version.hip else [])
        _EXT = load("htr_kernels", [os.path.join(d, "htr_kernels.cpp"), os.path.join(d, "htr_kernels.cu")],
                    build_directory=bd, extra_cuda_cflags=flags, verbose=bool(os.environ.get("HTR_VERBOSE")))
    return _EXT


def counters(device):
    key = str(device)
    if key not in _COUNTERS:
        _COUNTERS[key] = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    return _COUNTERS[key]


_NSPLIT_EPI8 = os.environ.get("HTR_NSPLIT_EPI8", "0") == "1"


def nsplit_for(mt, nt, M=1):
    # E10 T2 sweep (bench_kernels_K*.json): best split is ~nt/8 capped at 32; for M>=4 tall shapes want fewer splits
    # (mt=1536 -> 8). The old target_waves//mt rule chose ns=1-6 for tall/wide shapes (+90 us on 24576x4096).
    cap = 32 if M < 4 else max(4, min(32, 12288 // max(1, mt)))
    ns = max(1, min((nt + 3) // 4, cap, max(2, nt // 8)))
    if _NSPLIT_EPI8 and EPI8 and mt >= 128 and nt == 160 and ns > 8:
        # nt=160: ns=8 -> tps=20 -> ns_eff=8 -> _e8=1 (in-WG 8-way reduction, 1x part vs 13-20x part!)
        return 8
    return ns


def use_fused(m, n, M):
    # E10 T2 bench_policy.json: the fused single-launch kernel wins only where launch overhead dominates
    # (2560x640 M<=4, 1280x2560 M=1); it is 1.1-2x slower than prologue+GEMV+epilogue on larger weights.
    return FUSED and ((M <= 4 and m * n <= FUSED_MAX_ELEMS_M4) or (M == 1 and m * n <= FUSED_MAX_ELEMS_M1))


def fused_nsplit(m, n, target_wgs=int(os.environ.get("HTR_FUSED_WGS", "240"))):
    return max(1, min(n // 128, -(-target_wgs // (m // 128))))


GEMV_MAX_M = int(os.environ.get("HTR_GEMV_MAX_M", "8"))
FUSED = os.environ.get("HTR_FUSED", "1") == "1"
FUSED_MAX_ELEMS_M1 = int(os.environ.get("HTR_FUSED_MAX_ELEMS_M1", str(1280 * 2560)))
FUSED_MAX_ELEMS_M4 = int(os.environ.get("HTR_FUSED_MAX_ELEMS_M4", str(2560 * 640)))
# M > GEMV_MAX_M (prefill): "w" = dequantize to the original basis (bf16 W, k_dequant_w) + stock bf16 GEMM (default, E10 19:30);
# "rot" = v1 path prologue -> dequant_f16 -> mm(f16, out fp32) -> epilogue (6x slower: hipBLASLt fp32-output GEMM, bench_prefill_K4.json)
PREFILL = os.environ.get("HTR_PREFILL", "w")
# v2 (2026-10-16): decode GEMV with the epilogue fused in (k_gemv_epi; bitwise == gemv_partials + epilogue). HTR_EPI=0 -> v1 path.
EPI = os.environ.get("HTR_EPI", "1") == "1"
# v3: in-WG split reduction (k_gemv_epi8) when the effective split count is a multiple of 8. HTR_EPI8=0 -> plain k_gemv_epi.
EPI8 = os.environ.get("HTR_EPI8", "1") == "1"
# v4: 8 < M <= GEMV_LOOP_MAX uses the chunked decode GEMV (dev/bench_smallm.json: 3-6x faster than dequant_w+GEMM at M 9-32,
# break-even ~M 96 on MiMo shapes). 0 disables.
GEMV_LOOP_MAX = int(os.environ.get("HTR_GEMV_LOOP_MAX", "64"))
# V5-W3: opt-in K5 16B+4B split-plane aligned global_load_b128 GEMV (bit-exact vs gemv_epi, 0 extra weight bytes).
K5_SPLITPLANE = os.environ.get("HTR_K5_SPLITPLANE") == "1"
K4_B128 = os.environ.get("HTR_K4_B128") == "1"
_K5SP_MOD = None
_K5SP_CACHE = {}
# V5-W4: opt-in fused on-the-fly K4/K5 prefill WMMA (0 BF16 weight materialization, 91 VGPRs, 16w/SIMD)
DENSE_PREFILL_WMMA = os.environ.get("HTR_DENSE_PREFILL_WMMA", "0") == "1"
DENSE_PREFILL_WMMA_MIN_M = int(os.environ.get("HTR_DENSE_PREFILL_WMMA_MIN_M", "65"))
DENSE_PREFILL_WMMA_MAX_M = int(os.environ.get("HTR_DENSE_PREFILL_WMMA_MAX_M", "256"))
_DPW_MOD = None



DENSE_PREFILL_V2 = os.environ.get("HTR_DENSE_PREFILL_V2", "0") == "1"
DENSE_PREFILL_V2_MIN_M = int(os.environ.get("HTR_DENSE_PREFILL_V2_MIN_M", "65"))
DENSE_PREFILL_V2_MAX_M = int(os.environ.get("HTR_DENSE_PREFILL_V2_MAX_M", "16384"))
_DPW_V2_MOD = None



# v0.3.0: 4x4 PAD=12 + v_alignbit + lds_barrier() K=5 unsplit WMMA prefill (1.06-1.19x vs dequant_w+rocBLAS, 0 BF16 weight spike!)
K5_4X4_PREFILL = os.environ.get("HTR_K5_4X4_PREFILL", "1") == "1"
K5_UNSPLIT_DECODE = os.environ.get("HTR_K5_UNSPLIT_DECODE", "1") == "1"
LMHEAD_K4_NS1 = os.environ.get("HTR_LMHEAD_K4_NS1", "1") == "1"
# Opt-in: single-pass K=5 F16-WMMA for M=5..16 + 4-col MALL swizzle for bm<=128
LMHEAD_K5_NS1 = os.environ.get("HTR_LMHEAD_K5_NS1", "0") == "1"
MALL_SWIZZLE_COLS = int(os.environ.get("HTR_MALL_SWIZZLE", "0"))
K5_W32SOA = os.environ.get("HTR_K5_W32SOA", "0") == "1"
# Byte ranges [base_ptr, end_ptr) of K=5 tensors repacked in-place to Wave32-SoA [mt, nt/4, 5, 32]
# so both full tensors (e.g. lm_head) and zero-copy mt-slices (e.g. shortlist [:4096]) auto-dispatch.
_W32SOA_RANGES: list[tuple[int, int]] = []


def is_k5_w32soa(qweight: torch.Tensor) -> bool:
    if not _W32SOA_RANGES:
        return False
    p = qweight.data_ptr()
    e = p + qweight.numel() * qweight.element_size()
    for lo, hi in _W32SOA_RANGES:
        if lo <= p and e <= hi:
            return True
    return False


def maybe_repack_k5_w32soa(qweight: torch.Tensor, *, min_mt: int = 4096, min_nt: int = 160) -> bool:
    """In-place bit-exact repack of eligible K=5 tensors (K_in >= 2560) to Wave32-SoA [mt, nt/4, 5, 32]."""
    if not K5_W32SOA:
        return False
    if os.environ.get("HTR_K5_W32SOA_FORCE", "0") != "1":
        try:
            from vllm.config import get_current_vllm_config_or_none
            _vc = get_current_vllm_config_or_none()
            if _vc is not None and int(getattr(_vc.scheduler_config, "max_num_seqs", 1) or 1) > 1:
                return False
        except Exception:
            pass
    if is_k5_w32soa(qweight):
        return True
    if (
        not qweight.is_cuda
        or not qweight.is_contiguous()
        or qweight.storage_offset() != 0
        or qweight._base is not None
        or qweight.dim() != 3
        or qweight.shape[2] != 40
        or qweight.shape[0] < min_mt
        or qweight.shape[1] < min_nt
        or (qweight.shape[0] % 8) != 0
        or (qweight.shape[1] % 4) != 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    _k5m = _get_k5_4x4_mod()
    if _k5m is None or not hasattr(_k5m, "repack_k5_w32soa_inplace"):
        return False
    _k5m.repack_k5_w32soa_inplace(qweight, 0)
    lo = qweight.data_ptr()
    hi = lo + qweight.numel() * qweight.element_size()
    _W32SOA_RANGES.append((lo, hi))
    print(f"HTR_K5_W32SOA_ACTIVE shape={tuple(qweight.shape)} (in-place, 0 extra VRAM)", flush=True)
    return True
_LMHEAD_K4_MOD = False
K5_4X4_MIN_M = int(os.environ.get("HTR_K5_4X4_MIN_M", "257"))
K5_4X4_MAX_M = int(os.environ.get("HTR_K5_4X4_MAX_M", "8192"))
_K5_4X4_MOD = False


def _get_k5_4x4_mod():
    global _K5_4X4_MOD
    if _K5_4X4_MOD is not False:
        return _K5_4X4_MOD
    import importlib.util
    for cand in (
        os.environ.get("HTR_K5_4X4_SO", ""),
        os.path.join(os.environ.get("HTR_NATIVE_DIR", "/opt/vllm-htr/native-bin"), "ernie_k5_sp_prefill.so"),
    ):
        if cand and os.path.isfile(cand):
            try:
                sp = importlib.util.spec_from_file_location("ernie_k5_sp_prefill", cand)
                m = importlib.util.module_from_spec(sp)
                sp.loader.exec_module(m)
                if hasattr(m, "dense_prefill_wmma_unsplit") and hasattr(m, "prologue_b16_m256"):
                    _K5_4X4_MOD = m
                    return _K5_4X4_MOD
            except Exception:
                pass
    _K5_4X4_MOD = None
    return None

def _get_dpw_v2():
    global _DPW_V2_MOD
    if _DPW_V2_MOD is None:
        for cand in (
            os.environ.get("HTR_DENSE_PREFILL_V2_HSACO", ""),
            os.path.join(os.environ.get("HTR_NATIVE_DIR", "/opt/vllm-htr/native-bin"), "htr_dense_prefill_v2.hsaco"),
            "/opt/vllm-htr/native-v026/htr_dense_prefill_v2.hsaco",
        ):
            if cand and os.path.isfile(cand):
                import direct_hip_module_v1 as _hm
                _DPW_V2_MOD = (_hm, _hm.Module(cand))
                break
        if _DPW_V2_MOD is None:
            _DPW_V2_MOD = False
    return _DPW_V2_MOD

def _dpw_ext():
    global _DPW_MOD
    if _DPW_MOD is None:
        import importlib.util
        path = os.environ.get("HTR_DENSE_PREFILL_WMMA_SO") or os.path.join(
            os.environ.get("HTR_NATIVE_DIR", "/opt/vllm-htr/native-bin"), "htr_dense_prefill_wmma.so"
        )
        spec = importlib.util.spec_from_file_location("htr_dense_prefill_wmma", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DPW_MOD = mod
    return _DPW_MOD


def _k5sp_ext():
    global _K5SP_MOD
    if _K5SP_MOD is None:
        import importlib.util
        path = os.environ.get("HTR_K5_SPLITPLANE_SO") or os.path.join(
            os.environ.get("HTR_NATIVE_DIR", "/opt/vllm-htr/native-bin"), "k5_splitplane.so"
        )
        spec = importlib.util.spec_from_file_location("k5_splitplane", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _K5SP_MOD = mod
    return _K5SP_MOD


def _k5sp_planes(qweight):
    key = (qweight.data_ptr(), qweight.shape, str(qweight.device))
    planes = _K5SP_CACHE.get(key)
    if planes is None:
        assert not torch.cuda.is_current_stream_capturing(), "HTR_K5_SPLITPLANE: repack must occur during eager warmup before graph capture"
        planes = tuple(_k5sp_ext().repack_k5(qweight))
        _K5SP_CACHE[key] = planes
    return planes


def _get_lmhead_k4_mod():
    global _LMHEAD_K4_MOD
    if _LMHEAD_K4_MOD is not False:
        return _LMHEAD_K4_MOD
    import importlib.util
    for cand in (
        os.environ.get("HTR_LMHEAD_K4_SO", ""),
        os.path.join(os.environ.get("HTR_NATIVE_DIR", "/opt/vllm-htr/native-bin"), "htr_lmhead_k4_v30.so"),
    ):
        if cand and os.path.isfile(cand):
            try:
                sp = importlib.util.spec_from_file_location("htr_lmhead_k4_v30", cand)
                m = importlib.util.module_from_spec(sp)
                sp.loader.exec_module(m)
                _LMHEAD_K4_MOD = m
                return _LMHEAD_K4_MOD
            except Exception:
                pass
    _LMHEAD_K4_MOD = None
    return None


def _ns_eff(mt, nt, nsplit):
    tps = ((nt + nsplit - 1) // nsplit + 3) // 4 * 4
    return (nt + tps - 1) // tps


def _linear_impl(x2, qweight, scales, su, sv, bias):
    E = ext()
    M = x2.shape[0]
    mt, nt = qweight.shape[0], qweight.shape[1]
    if M == 0:
        return x2.new_empty((0, mt * 16))
    if K5_W32SOA and qweight.shape[2] == 40 and mt >= 4096 and nt >= 160:
        maybe_repack_k5_w32soa(qweight)
    if (
        is_k5_w32soa(qweight)
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] == 40
        and (mt % 8) == 0
        and (nt % 4) == 0
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _k5m = _get_k5_4x4_mod()
        if _k5m is not None and hasattr(_k5m, "gemv_k5_w32soa_epi"):
            xt, xs, tok = E.prologue(x2, su)
            return _k5m.gemv_k5_w32soa_epi(qweight, xt, xs, tok, scales, float(CB), sv, bias)
    if (
        LMHEAD_K5_NS1
        and 5 <= M <= 16
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] == 40
        and mt >= 512
        and (mt % 8) == 0
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _k5m = _get_k5_4x4_mod()
        if _k5m is not None and hasattr(_k5m, "lmhead_k5_wmma_ns1"):
            xt, xs, tok = E.prologue(x2, su)
            return _k5m.lmhead_k5_wmma_ns1(qweight, xt, xs, tok, scales, float(CB), sv, bias)
    if (
        K5_UNSPLIT_DECODE
        and 2 <= M <= 16
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] == 40
        and (mt % 8) == 0
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _k5m = _get_k5_4x4_mod()
        if _k5m is not None and hasattr(_k5m, "gemv_k5_unsplit_epi"):
            xt, xs, tok = E.prologue(x2, su)
            ns = nsplit_for(mt, nt, min(M, 8))
            if nt >= 32 and _ns_eff(mt, nt, ns) % 8 != 0:
                for _c in (8, 16, 24, 32):
                    if _c <= nt and _ns_eff(mt, nt, _c) % 8 == 0:
                        ns = _c
                        break
            _e8 = int(EPI8 and _ns_eff(mt, nt, ns) % 8 == 0)
            return _k5m.gemv_k5_unsplit_epi(qweight, xt, xs, tok, scales, float(CB), sv, bias, counters(x2.device), ns, _e8)
    if (
        LMHEAD_K4_NS1
        and 5 <= M <= 16
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] == 32
        and mt >= 4096
        and (mt % 8) == 0
        and (nt % 2) == 0
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _lmm = _get_lmhead_k4_mod()
        if _lmm is not None:
            xt, xs, tok = E.prologue(x2, su)
            return _lmm.lmhead_k4_wmma_ns1(qweight, xt, xs, tok, scales, float(CB), sv, bias)
    if DENSE_WMMA and dense_wmma.eligible(M, mt, nt, qweight.shape[2] // 8, x2.dtype):
        return dense_wmma.linear(E, x2, qweight, scales, su, sv, bias, CB, counters(x2.device))
    if M <= GEMV_MAX_M and x2.dtype in (torch.bfloat16, torch.float16) and use_fused(mt * 16, nt * 16, M):
        return E.gemv_fused(qweight, x2, su, sv, scales, CB, bias, counters(x2.device), fused_nsplit(mt * 16, nt * 16))
    if GEMV_MAX_M < M <= GEMV_LOOP_MAX and EPI and x2.dtype in (torch.bfloat16, torch.float16, torch.float32):
        # v4: short prompts run the decode GEMV over 8-row chunks (reads W ceil(M/8) times) instead of k_dequant_w + GEMM
        od = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[x2.dtype]
        xt, xs, tok = E.prologue(x2, su)
        cnt = counters(x2.device)
        outs = []
        for r0 in range(0, M, GEMV_MAX_M):
            r1 = min(M, r0 + GEMV_MAX_M)
            ns = nsplit_for(mt, nt, r1 - r0)
            _e8 = int(EPI8 and _ns_eff(mt, nt, ns) % 8 == 0)
            if K5_SPLITPLANE and qweight.shape[2] == 40:
                p16, p4 = _k5sp_planes(qweight)
                outs.append(_k5sp_ext().gemv_k5_sp16_epi(p16, p4, xt[r0:r1], xs[r0:r1], tok[r0:r1], scales, CB, sv, bias, cnt, ns, od, _e8))
            elif K4_B128 and qweight.shape[2] == 32:
                outs.append(_k5sp_ext().gemv_k4_b128_epi(qweight, xt[r0:r1], xs[r0:r1], tok[r0:r1], scales, CB, sv, bias, cnt, ns, od, _e8))
            else:
                outs.append(E.gemv_epi(qweight, xt[r0:r1], xs[r0:r1], tok[r0:r1], scales, CB, sv, bias, cnt, ns, od, _e8))
        return torch.cat(outs)
    if (
        DENSE_PREFILL_V2
        and DENSE_PREFILL_V2_MIN_M <= M <= DENSE_PREFILL_V2_MAX_M
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] in (32, 40)
        and (mt % 8) == 0
        and (nt % 2) == 0
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _dpv2 = _get_dpw_v2()
        if _dpv2:
            import ctypes as _ct
            _hm, _m = _dpv2
            I32, I64, F32 = _ct.c_int32, _ct.c_int64, _ct.c_float
            xt, xs, tok = E.prologue(x2, su)
            Y = x2.new_empty((M, mt * 16), dtype=torch.bfloat16)
            _K = qweight.shape[2] // 8
            if M <= 256:
                _fn = f"dense_prefill_k{_K}_bm64"
                _grid = (mt // 8, (M + 63) // 64, 1)
                _blk = (128, 1, 1)
            else:
                _fn = f"dense_prefill_k{_K}_bm128"
                _grid = (mt // 8, (M + 127) // 128, 1)
                _blk = (256, 1, 1)
            with torch.cuda.device(x2.device):
                _m.launch(
                    _fn, _grid, _blk,
                    [
                        _hm.ptr(qweight), _hm.ptr(xt), _hm.ptr(xs), _hm.ptr(tok),
                        _hm.ptr(scales), _hm.ptr(sv),
                        _hm.ptr(bias) if bias is not None else I64(0),
                        _hm.ptr(Y), I32(M), I32(mt), I32(nt), F32(float(CB)),
                    ],
                )
            return Y
    if (
        DENSE_PREFILL_WMMA
        and DENSE_PREFILL_WMMA_MIN_M <= M <= DENSE_PREFILL_WMMA_MAX_M
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] in (32, 40)
        and (mt % 8) == 0
    ):
        xt, xs, tok = E.prologue(x2, su)
        return _dpw_ext().dense_prefill_wmma(qweight, xt, tok, scales, CB, sv, bias)
    if (
        K5_4X4_PREFILL
        and K5_4X4_MIN_M <= M <= K5_4X4_MAX_M
        and x2.dtype == torch.bfloat16
        and qweight.shape[2] == 40
        and mt >= 160 and nt >= 160 and (mt * nt) >= 40000
        and (mt % 8) == 0 and (nt % 8) == 0
    ):
        _k5m = _get_k5_4x4_mod()
        if _k5m is not None:
            _xt, _tok = _k5m.prologue_b16_m256(x2, su)
            _bm = 128 if M > 3584 else 256
            if MALL_SWIZZLE_COLS > 0:
                return _k5m.dense_prefill_wmma_unsplit(
                    qweight, _xt, _tok, scales, float(CB), sv, bias, _bm, None, MALL_SWIZZLE_COLS
                )
            return _k5m.dense_prefill_wmma_unsplit(qweight, _xt, _tok, scales, float(CB), sv, bias, _bm)
    if M > GEMV_MAX_M and PREFILL == "w":
        # Prefill: dequantize this weight to BF16 for the duration of the call, then the vendor BF16 GEMM. No
        # persistent BF16 copy is kept (a process-lifetime cache gave the same tokens but held ~4-6 GiB).
        W = E.dequant_w(qweight, scales, CB, su, sv)
        if x2.dtype != torch.bfloat16:
            W = W.to(x2.dtype)
        return torch.nn.functional.linear(x2, W, bias)
    od = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[x2.dtype]
    xt, xs, tok = E.prologue(x2, su)
    if M <= GEMV_MAX_M and EPI:
        ns = nsplit_for(mt, nt, M)
        _e8 = int(EPI8 and _ns_eff(mt, nt, ns) % 8 == 0)
        if K5_SPLITPLANE and qweight.shape[2] == 40:
            p16, p4 = _k5sp_planes(qweight)
            return _k5sp_ext().gemv_k5_sp16_epi(p16, p4, xt, xs, tok, scales, CB, sv, bias, counters(x2.device), ns, od, _e8)
        if K4_B128 and qweight.shape[2] == 32:
            return _k5sp_ext().gemv_k4_b128_epi(qweight, xt, xs, tok, scales, CB, sv, bias, counters(x2.device), ns, od, _e8)
        return E.gemv_epi(qweight, xt, xs, tok, scales, CB, sv, bias, counters(x2.device), ns, od, _e8)
    if M <= GEMV_MAX_M:
        part = E.gemv_partials(qweight, xt, nsplit_for(mt, nt, M))
        return E.epilogue(part, xs, tok, scales, CB, sv, bias, 0, od)
    Q = E.dequant_f16(qweight, scales, CB)
    Y = torch.mm(xt, Q.t(), out_dtype=torch.float32)
    return E.epilogue(Y, xs, tok, scales, CB, sv, bias, 1, od)


@torch.library.custom_op("htr::linear", mutates_args=())
def htr_linear_op(x2: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, su: torch.Tensor, sv: torch.Tensor,
                  bias: torch.Tensor | None) -> torch.Tensor:
    return _linear_impl(x2.contiguous(), qweight, scales, su, sv, bias)


@htr_linear_op.register_fake
def _(x2, qweight, scales, su, sv, bias):
    return x2.new_empty((x2.shape[0], qweight.shape[0] * 16))


def linear(x, qweight, scales, su, sv, bias=None):
    """y = x @ W^T (+bias) for an HTR-W1 weight. x [..., n] -> [..., m] in x.dtype."""
    shp = x.shape
    y = htr_linear_op(x.reshape(-1, shp[-1]), qweight, scales, su, sv, bias)
    return y.reshape(*shp[:-1], qweight.shape[0] * 16)


def _sigmoid_mul_linear_impl(o2, g2, qweight, scales, su, sv, bias):
    M = o2.shape[0]
    mt, nt = qweight.shape[0], qweight.shape[1]
    if M == 0:
        return o2.new_empty((0, mt * 16))
    D = o2.shape[1]
    if (
        o2.is_cuda
        and o2.dtype == torch.bfloat16
        and g2.dtype == torch.bfloat16
        and o2.stride(1) == 1
        and g2.stride(1) == 1
        and qweight.dim() == 3
        and qweight.shape[2] == 40
        and (mt % 8) == 0
        and (D % 128) == 0
        and D <= 16384
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        _k5m = _get_k5_4x4_mod()
        if _k5m is not None and hasattr(_k5m, "sigmoid_mul_htr_prologue"):
            if (
                K5_4X4_PREFILL
                and K5_4X4_MIN_M <= M <= K5_4X4_MAX_M
                and M >= 256
                and D >= 1024
                and mt >= 160 and nt >= 160 and (mt * nt) >= 40000
                and (nt % 8) == 0
            ):
                xt, _xs, tok = _k5m.sigmoid_mul_htr_prologue(o2, g2, su)
                return _k5m.dense_prefill_wmma_unsplit(qweight, xt, tok, scales, float(CB), sv, bias, 256)
            if K5_UNSPLIT_DECODE and 2 <= M <= 16 and hasattr(_k5m, "gemv_k5_unsplit_epi"):
                xt, xs, tok = _k5m.sigmoid_mul_htr_prologue(o2, g2, su)
                ns = nsplit_for(mt, nt, min(M, 8))
                if nt >= 32 and _ns_eff(mt, nt, ns) % 8 != 0:
                    for _c in (8, 16, 24, 32):
                        if _c <= nt and _ns_eff(mt, nt, _c) % 8 == 0:
                            ns = _c
                            break
                _e8 = int(EPI8 and _ns_eff(mt, nt, ns) % 8 == 0)
                return _k5m.gemv_k5_unsplit_epi(qweight, xt, xs, tok, scales, float(CB), sv, bias, counters(o2.device), ns, _e8)
            if M == 1 and EPI:
                E = ext()
                xt, xs, tok = _k5m.sigmoid_mul_htr_prologue(o2, g2, su)
                ns = nsplit_for(mt, nt, 1)
                _e8 = int(EPI8 and _ns_eff(mt, nt, ns) % 8 == 0)
                return E.gemv_epi(qweight, xt, xs, tok, scales, float(CB), sv, bias, counters(o2.device), ns, 0, _e8)
    return _linear_impl((o2 * torch.sigmoid(g2)).contiguous(), qweight, scales, su, sv, bias)


@torch.library.custom_op("htr::sigmoid_mul_linear", mutates_args=())
def htr_sigmoid_mul_linear_op(
    o2: torch.Tensor, g2: torch.Tensor, qweight: torch.Tensor,
    scales: torch.Tensor, su: torch.Tensor, sv: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return _sigmoid_mul_linear_impl(o2, g2, qweight, scales, su, sv, bias)


@htr_sigmoid_mul_linear_op.register_fake
def _(o2, g2, qweight, scales, su, sv, bias):
    return o2.new_empty((o2.shape[0], qweight.shape[0] * 16))


def sigmoid_mul_linear(o, gate, qweight, scales, su, sv, bias=None):
    """Fused y = (o * sigmoid(gate)) @ W^T (+bias) via sigmoid_mul_htr_prologue."""
    shp = o.shape
    o2 = o.reshape(-1, shp[-1])
    g2 = gate.reshape(-1, shp[-1])
    if o2.stride(1) != 1:
        o2 = o2.contiguous()
    if g2.stride(1) != 1:
        g2 = g2.contiguous()
    y = htr_sigmoid_mul_linear_op(o2, g2, qweight, scales, su, sv, bias)
    return y.reshape(*shp[:-1], qweight.shape[0] * 16)

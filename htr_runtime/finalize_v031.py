#!/usr/bin/env python3
"""In-image v0.3.1 manifest refresher, gfx1151 ISA auditor, and packaging verifier."""
import hashlib
import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/opt/vllm-htr")
SITE = Path("/opt/venv/lib/python3.14/site-packages")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_so(so_path: Path, allow_div: bool = False) -> dict:
    so = so_path.name
    fat = f"/tmp/audit_{so}.hipfb"
    hsaco = f"/tmp/audit_{so}.hsaco"
    subprocess.check_call(
        ["/opt/rocm/llvm/bin/llvm-objcopy", "--dump-section", f".hip_fatbin={fat}", str(so_path)],
        stdout=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [
            "/opt/rocm/llvm/bin/clang-offload-bundler",
            "-type=o",
            "-targets=hipv4-amdgcn-amd-amdhsa--gfx1151",
            f"-input={fat}",
            f"-output={hsaco}",
            "-unbundle",
        ],
        stdout=subprocess.DEVNULL,
    )
    note = subprocess.check_output(
        ["/opt/rocm/llvm/bin/llvm-readobj", "--notes", hsaco], text=True, errors="ignore"
    )
    dis = subprocess.check_output(
        ["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--mcpu=gfx1151", hsaco], text=True, errors="ignore"
    )
    os.remove(fat)
    os.remove(hsaco)

    vgprs = [int(x) for x in re.findall(r"\.vgpr_count:\s*(\d+)", note)]
    waves = [int(x) for x in re.findall(r"\.wavefront_size:\s*(\d+)", note)]
    vspills = sum(int(x) for x in re.findall(r"\.vgpr_spill_count:\s*(\d+)", note))
    sspills = sum(int(x) for x in re.findall(r"\.sgpr_spill_count:\s*(\d+)", note))
    divs = len(re.findall(r"v_div_scale|v_div_fmas|v_div_fixup", dis))
    scrs = len(re.findall(r"scratch_load|scratch_store", dis))

    assert len(vgprs) > 0, f"{so}: 0 kernels found"
    assert all(w == 32 for w in waves), f"{so}: non-Wave32 kernel found: {set(waves)}"
    assert vspills == 0, f"{so}: vSpill={vspills}"
    assert sspills == 0, f"{so}: sSpill={sspills}"
    assert scrs == 0, f"{so}: scrOps={scrs}"
    if not allow_div:
        assert divs == 0, f"{so}: divOps={divs}"

    print(
        f"  ISA OK {so:24s}: kernels={len(vgprs):3d} maxV={max(vgprs):3d} "
        f"w32=True vSpill={vspills} sSpill={sspills} divOps={divs} scrOps={scrs}"
    )
    return {
        "sha256": sha256_file(so_path),
        "bytes": so_path.stat().st_size,
        "kernels": len(vgprs),
        "max_vgpr": max(vgprs),
        "vgpr_spills": vspills,
        "sgpr_spills": sspills,
        "div_ops": divs,
        "scratch_ops": scrs,
    }


def main() -> None:
    # 1. Clean stale __pycache__ in modified directories
    for d in [
        ROOT / "python/vllm_ernie_htr/__pycache__",
        SITE / "vllm/v1/worker/gpu/spec_decode/__pycache__",
        SITE / "vllm/v1/engine/__pycache__",
        SITE / "vllm/v1/worker/gpu/__pycache__",
    ]:
        if d.exists():
            shutil.rmtree(d)

    # 2. Syntax-check all modified Python files
    mod_vllm_py = [
        SITE / "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py",
        SITE / "vllm/v1/engine/core.py",
        SITE / "vllm/v1/engine/core_client.py",
        SITE / "vllm/v1/worker/gpu/model_runner.py",
        SITE / "vllm/v1/worker/gpu/cudagraph_utils.py",
    ]
    for p in mod_vllm_py + sorted((ROOT / "python/vllm_ernie_htr").glob("*.py")):
        assert p.is_file(), f"Missing {p}"
        py_compile.compile(str(p), doraise=True)
    # Remove any __pycache__ created by py_compile
    for d in [
        ROOT / "python/vllm_ernie_htr/__pycache__",
        SITE / "vllm/v1/worker/gpu/spec_decode/__pycache__",
        SITE / "vllm/v1/engine/__pycache__",
        SITE / "vllm/v1/worker/gpu/__pycache__",
    ]:
        if d.exists():
            shutil.rmtree(d)

    # 3. Update build_ernie55.sh to prefer htr_spec_sample_v31.hip
    bsh = ROOT / "native-source/ernie55/build_ernie55.sh"
    btxt = bsh.read_text()
    old_spec = (
        'if [ -f "$SRC_DIR/../spec_sample/htr_spec_sample_v28.hip" ]; then\n'
        '  hipcc $COMMON "$SRC_DIR/../spec_sample/htr_spec_sample_v28.hip" -o "$OUT_DIR/htr_spec_sample.so" &\n'
        'fi'
    )
    new_spec = (
        'if [ -f "$SRC_DIR/../spec_sample/htr_spec_sample_v31.hip" ]; then\n'
        '  hipcc $COMMON "$SRC_DIR/../spec_sample/htr_spec_sample_v31.hip" -o "$OUT_DIR/htr_spec_sample.so" &\n'
        'elif [ -f "$SRC_DIR/../spec_sample/htr_spec_sample_v28.hip" ]; then\n'
        '  hipcc $COMMON "$SRC_DIR/../spec_sample/htr_spec_sample_v28.hip" -o "$OUT_DIR/htr_spec_sample.so" &\n'
        'fi'
    )
    if old_spec in btxt:
        bsh.write_text(btxt.replace(old_spec, new_spec, 1))

    # 4. Update VERSION
    (ROOT / "VERSION").write_text("0.3.1\n")

    # 5. Update runtime-env.json
    renv_path = ROOT / "runtime-env.json"
    renv = json.loads(renv_path.read_text())
    renv["OMP_NUM_THREADS"] = "1"
    renv["ERNIE_DSPARK_MARKOV_Q4"] = "1"
    renv["HTR_IDLE_TRIM_DELAY_S"] = "5.0"
    renv_path.write_text(json.dumps(dict(sorted(renv.items())), indent=2) + "\n")

    # 6. Strict gfx1151 ISA audit & ERNIE55-MANIFEST.json refresh
    print("=== Auditing gfx1151 ISA on all ERNIE-5.5 & shared spec binaries ===")
    ernie_libs = [
        "ernie_dsa_attn.so",
        "ernie_fast_ops.so",
        "ernie_hca_attn.so",
        "ernie_k5_sp_prefill.so",
        "hpf5_ernie.so",
        "htr_moe_ernie.so",
        "htr_wo_a_ernie.so",
        "mhc_ernie.so",
    ]
    native_bins = {}
    total_k = 0
    for lib in ernie_libs:
        info = audit_so(ROOT / "native-bin" / lib, allow_div=False)
        native_bins[lib] = info
        total_k += info["kernels"]

    spec_info = audit_so(ROOT / "native-bin/htr_spec_sample.so", allow_div=True)

    py_files = {}
    for p in sorted((ROOT / "python/vllm_ernie_htr").glob("*.py")):
        rel = f"vllm_ernie_htr/{p.name}"
        py_files[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    em = {
        "package": "vllm-ernie-htr",
        "version": "0.3.1",
        "target_image": "ghcr.io/hawgauto/vllm-htr:v0.3.1",
        "base_image": "ghcr.io/hawgauto/vllm-htr:v0.3.0",
        "arch": "gfx1151",
        "wave": "v0.3.1-ernie55-decode-prefill-multireq-speed",
        "total_kernels": total_k,
        "native_bins": native_bins,
        "shared_spec_bin": {"htr_spec_sample.so": spec_info},
        "python_files": py_files,
    }
    (ROOT / "ERNIE55-MANIFEST.json").write_text(json.dumps(em, indent=2) + "\n")

    # 7. Verify symbol exports on all modified .so binaries (CPU-only dlopen!)
    print("=== Verifying pybind symbol exports (CPU-only) ===")
    import torch  # noqa: F401 - required for libc10/libtorch_python symbols

    expected_syms = {
        "hpf5_ernie.so": ["hpf5_ernie_forward"],
        "ernie_dsa_attn.so": ["dsa_sparse_mla_quant", "dsa_sparse_mla"],
        "ernie_fast_ops.so": [
            "prepare_dflash_inputs_hip",
            "dsa_q_absorb_cat",
            "dsa_uv_proj",
            "dspark_markov_q4_pack",
            "dspark_markov_q4_bias_multimax",
            "bf16_gemm_f32_out",
        ],
        "ernie_k5_sp_prefill.so": [
            "dense_prefill_wmma_unsplit",
            "gemv_k5_unsplit_epi",
            "rmsnorm_htr_prologue",
            "prologue_b16_m256",
        ],
        "htr_spec_sample.so": [
            # v0.3.0 / Qwen3.8 exports (MUST stay intact!)
            "target_sample_sparse_native",
            "sparse_rejection_sample_native",
            "q38_filter_gumbel_sample_native",
            "spec_cnt_max",
            # v0.3.1 exports
            "target_sample_sparse_v31_native",
            "sparse_rejection_sample_v31_native",
        ],
    }
    for lib, syms in expected_syms.items():
        so_p = ROOT / "native-bin" / lib
        mod_name = so_p.stem
        spec = importlib.util.spec_from_file_location(mod_name, str(so_p))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for s in syms:
            assert hasattr(mod, s), f"{lib} missing symbol {s}!"
        print(f"  SYM OK {lib:24s}: verified {len(syms)} symbols")

    # 8. Refresh native-policy-bindings.json & NATIVE-POLICY-REVISION
    npb_path = ROOT / "native-policy-bindings.json"
    bindings = json.loads(npb_path.read_text())
    for k in list(bindings.keys()):
        kp = Path(k)
        if kp.is_file():
            bindings[k] = sha256_file(kp)
    for p in mod_vllm_py:
        bindings[str(p)] = sha256_file(p)
    for tree in (ROOT / "python", ROOT / "native-bin"):
        for p in sorted(tree.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                bindings[str(p)] = sha256_file(p)
    bindings = dict(sorted(bindings.items()))
    npb_path.write_text(json.dumps(bindings, indent=2) + "\n")
    revision = hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest()
    (ROOT / "NATIVE-POLICY-REVISION").write_text(revision + "\n")

    # 9. Refresh installed-files.json
    files = {}
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.name != "installed-files.json" and "__pycache__" not in p.parts:
            files[str(p.relative_to(ROOT))] = sha256_file(p)
    (ROOT / "installed-files.json").write_text(json.dumps(files, indent=2) + "\n")

    print(f"FINALIZE_V031_COMPLETE version=0.3.1 total_ernie_kernels={total_k} bindings={len(bindings)} files={len(files)} rev={revision[:16]}")


if __name__ == "__main__":
    main()

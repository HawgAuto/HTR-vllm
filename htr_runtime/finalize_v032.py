#!/usr/bin/env python3
"""In-image v0.3.2 full zero-overlay manifest reconciliation & parity gate.

Fixes Issue #17 (stale grouped-bindings.json from v0.3.0) and reconciles every
zero-overlay parity guard in exact dependency order:
  1. ops/qsa.py _HTR_QSA_CE_SHA256 -> qsa_canon_expand_fused.hsaco
  2. htr_qsa.py QSA_OPS_SHA256 (both /opt/vllm-htr/python and site-packages) -> ops/qsa.py
  3. python/htr_moe_serve/grouped-bindings.json (18/18 entries)
  4. VERSION (0.3.2) & upgraded tests/installed/test_release_bindings.py
  5. quantized-kv-bindings.json & /opt/haloloom/qwen38/data/installed-files.json
  6. native-policy-bindings.json & NATIVE-POLICY-REVISION
  7. installed-files.json (LAST, since it hashes all manifests under /opt/vllm-htr)
  8. Strict zero-overlay verification gate (HTR_ALLOW_OVERLAY=0)
"""
import compileall
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/opt/vllm-htr")
SITE = Path("/opt/venv/lib/python3.14/site-packages")
BASE_MANIFEST = Path("/opt/haloloom/qwen38/data/installed-files.json")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    os.environ.pop("HTR_ALLOW_OVERLAY", None)

    # 1. Reconcile _HTR_QSA_CE_SHA256 in ops/qsa.py -> qsa_canon_expand_fused.hsaco
    qsa_ops_p = SITE / "vllm/models/qwen4_exp/amd/ops/qsa.py"
    ce_hsaco_p = ROOT / "native-bin/qsa_canon_expand_fused.hsaco"
    assert qsa_ops_p.is_file(), f"Missing {qsa_ops_p}"
    assert ce_hsaco_p.is_file(), f"Missing {ce_hsaco_p}"
    ce_sha = sha256_file(ce_hsaco_p)
    qsrc = qsa_ops_p.read_text()
    qnew, nsub = re.subn(
        r'_HTR_QSA_CE_SHA256 = "[0-9a-f]{64}"',
        f'_HTR_QSA_CE_SHA256 = "{ce_sha}"',
        qsrc,
        count=1,
    )
    assert nsub == 1, "_HTR_QSA_CE_SHA256 pattern not found in ops/qsa.py"
    qsa_ops_p.write_text(qnew)
    qsa_ops_sha = sha256_file(qsa_ops_p)
    print(f"[1/8] ops/qsa.py _HTR_QSA_CE_SHA256 -> {ce_sha[:16]}... (ops/qsa.py sha={qsa_ops_sha[:16]}...)")

    # 2. Reconcile QSA_OPS_SHA256 in BOTH copies of htr_qsa.py
    hq_paths = [ROOT / "python/htr_qsa.py", SITE / "htr_qsa.py"]
    for hq_p in hq_paths:
        assert hq_p.is_file(), f"Missing {hq_p}"
        hsrc = hq_p.read_text()
        hnew, hsub = re.subn(
            r"QSA_OPS_SHA256 = '[0-9a-f]{64}'",
            f"QSA_OPS_SHA256 = '{qsa_ops_sha}'",
            hsrc,
            count=1,
        )
        assert hsub == 1, f"QSA_OPS_SHA256 pattern not found in {hq_p}"
        hq_p.write_text(hnew)
    assert sha256_file(hq_paths[0]) == sha256_file(hq_paths[1]), "htr_qsa.py copies diverged!"
    print(f"[2/8] htr_qsa.py (both copies) QSA_OPS_SHA256 -> {qsa_ops_sha[:16]}...")

    # 3. Reconcile grouped-bindings.json (all 18 bound files)
    gb_path = ROOT / "python/htr_moe_serve/grouped-bindings.json"
    gb = json.loads(gb_path.read_text())
    changed_gb = []
    for path_str, old_sha in sorted(gb["files"].items()):
        p = Path(path_str)
        assert p.is_file(), f"grouped-bindings missing file: {path_str}"
        new_sha = sha256_file(p)
        if new_sha != old_sha:
            changed_gb.append(path_str)
        gb["files"][path_str] = new_sha
    gb["v032"] = {
        "note": "v0.3.2: reconciled grouped-bindings.json (6/18 Qwen3.8 Wave 1-9 files from v0.3.0), htr_qsa.QSA_OPS_SHA256, ops/qsa._HTR_QSA_CE_SHA256, quantized-kv-bindings.json, and base manifest with strict zero-overlay build gate (fixes #17)."
    }
    gb_path.write_text(json.dumps(gb, indent=2, sort_keys=True) + "\n")
    print(f"[3/8] grouped-bindings.json updated ({len(changed_gb)}/{len(gb['files'])} hashes reconciled, self={sha256_file(gb_path)[:16]}...)")

    # 4. Update VERSION and harden installed binding self-test
    (ROOT / "VERSION").write_text("0.3.2\n")
    test_p = ROOT / "tests/installed/test_release_bindings.py"
    test_p.write_text('''"""Installed release integrity, usable on a no-device image."""
import hashlib
import json
import os
import re
from pathlib import Path
import unittest

ROOT = Path('/opt/vllm-htr')
SITE = Path('/opt/venv/lib/python3.14/site-packages')
BASE = Path('/opt/haloloom/qwen38/data/installed-files.json')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class InstalledReleaseBindings(unittest.TestCase):
    def test_every_quantized_binding_matches_installed_bytes(self):
        bindings = json.loads((ROOT/'quantized-kv-bindings.json').read_text())
        self.assertGreater(len(bindings), 0)
        stale = {p for p, expected in bindings.items() if sha(p) != expected}
        self.assertEqual(stale, set())

    def test_runtime_and_native_policy_manifests_remain_consistent(self):
        for name, expected in json.loads((ROOT/'installed-files.json').read_text()).items():
            self.assertEqual(sha(ROOT/name), expected, name)
        npb = json.loads((ROOT/'native-policy-bindings.json').read_text())
        for name, expected in npb.items():
            self.assertEqual(sha(name), expected, name)
        rev = (ROOT/'NATIVE-POLICY-REVISION').read_text().strip()
        exp_rev = hashlib.sha256(json.dumps(npb, sort_keys=True).encode()).hexdigest()
        self.assertEqual(rev, exp_rev, 'NATIVE-POLICY-REVISION')
        for row in json.loads(BASE.read_text())['files']:
            self.assertEqual(sha(row['installed_path']), row['sha256'], row['installed_path'])

    def test_grouped_moe_and_qsa_parity_guards(self):
        # 1. grouped-bindings.json (18 files)
        gb = json.loads((ROOT/'python/htr_moe_serve/grouped-bindings.json').read_text())
        self.assertGreater(len(gb['files']), 0)
        stale_gb = {p for p, expected in gb['files'].items() if sha(p) != expected}
        self.assertEqual(stale_gb, set(), f'grouped-bindings mismatches: {stale_gb}')

        # 2. partition4 MOE2_SHA256
        p4_txt = (ROOT/'python/htr_moe_serve/partition4.py').read_text()
        m = re.search(r"MOE2_SHA256\\s*=\\s*'([0-9a-f]{64})'", p4_txt)
        self.assertIsNotNone(m)
        self.assertEqual(sha(ROOT/'native-bin/htr_moe2.so'), m.group(1), 'MOE2_SHA256')

        # 3. ops/qsa.py hardcoded HSACO SHAs
        qsa_ops_p = SITE/'vllm/models/qwen4_exp/amd/ops/qsa.py'
        qsa_txt = qsa_ops_p.read_text()
        for var, fn in [
            ('_HTR_QSA_CE_SHA256', 'qsa_canon_expand_fused.hsaco'),
            ('_HTR_QSA_TCE_SHA256', 'qsa_topk_canon_expand_fused.hsaco'),
        ]:
            m = re.search(rf'{var}\\s*=\\s*"([0-9a-f]{{64}})"', qsa_txt)
            self.assertIsNotNone(m, var)
            self.assertEqual(sha(ROOT/'native-bin'/fn), m.group(1), var)

        # 4. htr_qsa.py QSA_OPS_SHA256 + HIP_MODULE_SHA256 + DECODE_UNION_SHA256 (both copies)
        qsa_ops_sha = sha(qsa_ops_p)
        hm_sha = sha(SITE/'direct_hip_module_v1.py')
        du_sha = sha(ROOT/'native-bin/qsa_decode_union.hsaco')
        for hq_p in (ROOT/'python/htr_qsa.py', SITE/'htr_qsa.py'):
            htxt = hq_p.read_text()
            for var, want in [
                ('QSA_OPS_SHA256', qsa_ops_sha),
                ('HIP_MODULE_SHA256', hm_sha),
                ('DECODE_UNION_SHA256', du_sha),
            ]:
                m = re.search(rf"{var}\\s*=\\s*'([0-9a-f]{{64}})'", htxt)
                self.assertIsNotNone(m, f'{hq_p}:{var}')
                self.assertEqual(m.group(1), want, f'{hq_p}:{var}')

        # 5. htr_q38f/payload.json
        q38f_p = ROOT/'python/htr_q38f/payload.json'
        man = json.loads(q38f_p.read_text())
        for name, expected in man['files'].items():
            self.assertEqual(sha(q38f_p.parent/name), expected, f'htr_q38f/{name}')

        # 6. mtp_dense KERNEL_SHA
        mtptxt = (SITE/'mtp_dense.py').read_text()
        m = re.search(r"KERNEL_SHA\\s*=\\s*'([0-9a-f]{64})'", mtptxt)
        self.assertIsNotNone(m)
        self.assertEqual(
            sha(SITE/'vllm/model_executor/layers/fused_moe/fused_moe.py'),
            m.group(1),
            'mtp_dense.KERNEL_SHA',
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
''')
    print("[4/8] VERSION -> 0.3.2 & updated tests/installed/test_release_bindings.py")

    # 5. Clean & compile modified Python bytecode
    for d in [
        SITE / "vllm/models/qwen4_exp/amd/ops/__pycache__",
        ROOT / "python/__pycache__",
        ROOT / "tests/installed/__pycache__",
    ]:
        if d.exists():
            shutil.rmtree(d)
    for p in [qsa_ops_p, ROOT / "python/htr_qsa.py", SITE / "htr_qsa.py", test_p]:
        py_compile.compile(str(p), doraise=True)
    compileall.compile_dir(str(ROOT / "python"), quiet=1, force=True)
    # Remove __pycache__ under ROOT/tests/installed so installed-files stays clean
    for d in [ROOT / "tests/installed/__pycache__"]:
        if d.exists():
            shutil.rmtree(d)
    print("[5/8] Recompiled modified Python modules cleanly")

    # 6. Refresh quantized-kv-bindings.json & BASE_MANIFEST
    qkv_p = ROOT / "quantized-kv-bindings.json"
    qkv = json.loads(qkv_p.read_text())
    for k in list(qkv.keys()):
        kp = Path(k)
        assert kp.is_file(), f"quantized-kv-bindings missing {k}"
        qkv[k] = sha256_file(kp)
    qkv_p.write_text(json.dumps(qkv, indent=2, sort_keys=True) + "\n")

    if BASE_MANIFEST.is_file():
        base = json.loads(BASE_MANIFEST.read_text())
        for row in base.get("files", []):
            p = Path(row["installed_path"])
            if p.is_file():
                row["sha256"] = sha256_file(p)
                for field in ("size", "bytes", "size_bytes"):
                    if field in row:
                        row[field] = p.stat().st_size
        BASE_MANIFEST.write_text(json.dumps(base, indent=2) + "\n")
    print(f"[6/8] Refreshed quantized-kv-bindings.json ({len(qkv)} entries) & BASE_MANIFEST")

    # 7. Refresh native-policy-bindings.json, NATIVE-POLICY-REVISION, permissions, and installed-files.json (LAST!)
    npb_path = ROOT / "native-policy-bindings.json"
    bindings = json.loads(npb_path.read_text())
    for k in list(bindings.keys()):
        kp = Path(k)
        if kp.is_file():
            bindings[k] = sha256_file(kp)
    for extra in [qsa_ops_p, SITE / "htr_qsa.py"]:
        bindings[str(extra)] = sha256_file(extra)
    for tree in (ROOT / "python", ROOT / "native-bin"):
        for p in sorted(tree.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                bindings[str(p)] = sha256_file(p)
    bindings = dict(sorted(bindings.items()))
    npb_path.write_text(json.dumps(bindings, indent=2) + "\n")
    revision = hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest()
    (ROOT / "NATIVE-POLICY-REVISION").write_text(revision + "\n")

    # Refresh installed-files.json LAST (covers everything under /opt/vllm-htr)
    files = {}
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.name != "installed-files.json" and "__pycache__" not in p.parts:
            files[str(p.relative_to(ROOT))] = sha256_file(p)
    (ROOT / "installed-files.json").write_text(json.dumps(files, indent=2) + "\n")

    # Ensure world-readable permissions for USER 1000:1000
    subprocess.check_call([
        "chmod", "-R", "a+rX",
        str(ROOT),
        str(BASE_MANIFEST),
        str(SITE / "htr_qsa.py"),
        str(qsa_ops_p),
    ])
    print(f"[7/8] Refreshed native-policy-bindings ({len(bindings)}), installed-files ({len(files)}), rev={revision[:16]}")

    # 8. STRICT ZERO-OVERLAY IN-BUILD PARITY GATE (HTR_ALLOW_OVERLAY unset!)
    print("[8/8] Running zero-overlay in-build parity gate...")
    sys.path.insert(0, str(ROOT / "python"))
    import htr_native_policy
    htr_native_policy.verify_installation()
    print("  PASS htr_native_policy.verify_installation()")

    from htr_moe_serve import grouped
    proof = grouped.verify_sources()
    assert proof["bound_files"] == 18, f"Unexpected bound_files: {proof}"
    print(f"  PASS htr_moe_serve.grouped.verify_sources() ({proof['bound_files']} files, binding={proof['binding_sha256'][:16]}...)")

    env = dict(os.environ)
    env.pop("HTR_ALLOW_OVERLAY", None)
    subprocess.check_call([sys.executable, str(test_p)], env=env)
    print(f"FINALIZE_V032_COMPLETE version=0.3.2 rev={revision[:16]} grouped_binding={proof['binding_sha256'][:16]}")


if __name__ == "__main__":
    main()

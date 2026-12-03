"""Installed release integrity, usable on a no-device image."""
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
        m = re.search(r"MOE2_SHA256\s*=\s*'([0-9a-f]{64})'", p4_txt)
        self.assertIsNotNone(m)
        self.assertEqual(sha(ROOT/'native-bin/htr_moe2.so'), m.group(1), 'MOE2_SHA256')

        # 3. ops/qsa.py hardcoded HSACO SHAs
        qsa_ops_p = SITE/'vllm/models/qwen4_exp/amd/ops/qsa.py'
        qsa_txt = qsa_ops_p.read_text()
        for var, fn in [
            ('_HTR_QSA_CE_SHA256', 'qsa_canon_expand_fused.hsaco'),
            ('_HTR_QSA_TCE_SHA256', 'qsa_topk_canon_expand_fused.hsaco'),
        ]:
            m = re.search(rf'{var}\s*=\s*"([0-9a-f]{{64}})"', qsa_txt)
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
                m = re.search(rf"{var}\s*=\s*'([0-9a-f]{{64}})'", htxt)
                self.assertIsNotNone(m, f'{hq_p}:{var}')
                self.assertEqual(m.group(1), want, f'{hq_p}:{var}')

        # 5. htr_q38f/payload.json
        q38f_p = ROOT/'python/htr_q38f/payload.json'
        man = json.loads(q38f_p.read_text())
        for name, expected in man['files'].items():
            self.assertEqual(sha(q38f_p.parent/name), expected, f'htr_q38f/{name}')

        # 6. mtp_dense KERNEL_SHA
        mtptxt = (SITE/'mtp_dense.py').read_text()
        m = re.search(r"KERNEL_SHA\s*=\s*'([0-9a-f]{64})'", mtptxt)
        self.assertIsNotNone(m)
        self.assertEqual(
            sha(SITE/'vllm/model_executor/layers/fused_moe/fused_moe.py'),
            m.group(1),
            'mtp_dense.KERNEL_SHA',
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)

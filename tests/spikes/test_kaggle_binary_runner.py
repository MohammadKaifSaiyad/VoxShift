import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'scripts/spikes/kaggle_binary_audit/run_comparison.py'


class BinaryRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('binary_runner', PATH)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def test_refuses_local_execution(self):
        with self.assertRaises(self.runner.AuditError):
            self.runner.require_remote('Darwin', Path('/tmp'))

    def test_torch_member_requires_unique_expected_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'test.whl'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr(self.runner.TORCH_MEMBER,b'ELF fixture')
                z.writestr('unrelated.so',b'not selected')
            sha = hashlib.sha256(b'ELF fixture').hexdigest()
            self.assertEqual(self.runner.wheel_member(p,sha),b'ELF fixture')
            with self.assertRaises(self.runner.AuditError): self.runner.wheel_member(p,'0'*64)

    def test_member_refuses_missing_or_oversized(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.whl'
            with zipfile.ZipFile(p,'w') as z: z.writestr('other',b'x')
            with self.assertRaises(self.runner.AuditError): self.runner.wheel_member(p,'0'*64)
            with zipfile.ZipFile(p,'w') as z: z.writestr(self.runner.TORCH_MEMBER,b'x'*(2*1024**2+1))
            with self.assertRaises(self.runner.AuditError): self.runner.wheel_member(p,'0'*64)

    def test_no_existing_output_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';p.write_text('preserve')
            with self.assertRaises(FileExistsError): self.runner.write_new_json(p,{'a':1})
            self.assertEqual(p.read_text(),'preserve')

    def test_archive_identity_pins_match_previous_evidence(self):
        run=json.loads((ROOT/'scripts/spikes/kaggle_env_audit/out/run2/voxshift-env-audit/run.json').read_text())
        torch=next(p for p in run['artifacts'] if p['name']=='torch')
        rpm=json.loads((ROOT/'docs/audits/2026-11-07-q51-torch-rpm-header.json').read_text())
        self.assertEqual(self.runner.ARTIFACTS[0]['sha256'],torch['sha256'])
        self.assertEqual(self.runner.ARTIFACTS[1]['sha256'],rpm['repository_metadata']['packages'][0]['checksum'])


if __name__ == '__main__': unittest.main()

"""Private, source-only packaging for the bounded environment audit."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/kaggle_env_audit/package_run.py'


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('env_package', MODULE)
        cls.package = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.package)

    def sources(self):
        return {'run_audit.py': 'print("runner")\n',
                'collect_env.py': 'print("collector")\n',
                'd94-evidence.json': (ROOT / 'docs/audits/2026-11-02-runtime-license-evidence.json').read_text()}

    def test_private_metadata_and_embedded_sources_match_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'submission'
            sources = self.sources()
            receipt = self.package.prepare(target, 'testowner', sources)
            code = (target / 'run.py').read_text()
            tree = ast.parse(code)
            embedded = next(ast.literal_eval(n.value) for n in tree.body
                            if isinstance(n, ast.Assign) and n.targets[0].id == 'SOURCES')
            self.assertEqual(embedded, sources)
            self.assertEqual(receipt['source_sha256'], hashlib.sha256(code.encode()).hexdigest())
            self.assertEqual(receipt['modules'], {k: hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()})
            meta = json.loads((target / 'kernel-metadata.json').read_text())
            self.assertTrue(meta['is_private']); self.assertTrue(meta['enable_gpu'])
            self.assertFalse(meta['enable_tpu'])
            for key in ('dataset_sources','kernel_sources','model_sources','competition_sources'):
                self.assertEqual(meta[key], [])
            self.assertEqual(meta['id'], 'testowner/voxshift-env-audit')
            self.assertEqual(set(p.name for p in target.iterdir()), {'run.py','kernel-metadata.json','source-receipt.json'})
            compile(code, 'run.py', 'exec')

    def test_refuses_extra_source_or_unapproved_policy_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'submission'
            sources = self.sources(); sources['secrets.txt'] = 'private'
            with self.assertRaises(ValueError): self.package.prepare(target, 'testowner', sources)
            self.assertFalse(target.exists())
            sources = self.sources(); policy = json.loads(sources['d94-evidence.json'])
            policy['packages'][0]['policy_exception_approved'] = False
            sources['d94-evidence.json'] = json.dumps(policy)
            with self.assertRaises(ValueError): self.package.prepare(target, 'testowner', sources)
            self.assertFalse(target.exists())

    def test_refuses_invalid_owner_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'submission'
            with self.assertRaises(ValueError): self.package.prepare(target, '../private', self.sources())
            target.mkdir(); (target / 'keep.txt').write_text('preserved')
            with self.assertRaises(FileExistsError): self.package.prepare(target, 'testowner', self.sources())
            self.assertEqual((target / 'keep.txt').read_text(), 'preserved')


if __name__ == '__main__': unittest.main()

"""Local-only packaging checks; no Kaggle submission or package import."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class EnvironmentPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('qwen_environment_package_test',
            ROOT/'scripts/spikes/kaggle_qwen_probe/package_environment.py')
        cls.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.m)

    def test_prepare_draft_is_private_has_no_inputs_and_remains_disabled(self):
        sources = self.m.load_sources()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'bundle'
            receipt = self.m.prepare(target, 'exampleowner', sources)
            metadata = json.loads((target/'kernel-metadata.json').read_text())
            self.assertTrue(metadata['is_private'])
            self.assertTrue(metadata['enable_gpu'])
            self.assertFalse(metadata['enable_tpu'])
            for name in ('dataset_sources','competition_sources','model_sources','kernel_sources'):
                self.assertEqual(metadata[name], [])
            self.assertFalse(receipt['execution_authorized'])
            self.assertEqual(receipt['planned_download_bytes'], 3031977435)
            self.assertEqual(set(p.name for p in target.iterdir()),
                             {'run.py','kernel-metadata.json','source-receipt.json'})
            compile((target/'run.py').read_text(), 'bundle', 'exec')
            with self.assertRaises(FileExistsError): self.m.prepare(target, 'exampleowner', sources)

    def test_mutated_or_added_sources_and_baseline_are_rejected(self):
        sources = self.m.load_sources()
        for name in ('run_environment.py','environment_contract.py','collect_env.py','probe.py',
                     'baseline.json','overlay/qwen_tts/__init__.py'):
            bad = dict(sources); bad[name] += '\n'
            with self.subTest(name=name), self.assertRaises(ValueError): self.m.validate(bad)
        bad = dict(sources); bad['extra.py'] = 'pass'
        with self.assertRaises(ValueError): self.m.validate(bad)

    def test_approval_flags_without_review_cannot_make_executable_bundle(self):
        sources = self.m.load_sources(); profile = json.loads(sources['profile.json'])
        profile.update(owner_approved=True, owner_decision='D-999')
        profile['runtime']['executable_now'] = True
        bad = dict(sources); bad['profile.json'] = json.dumps(profile)
        with self.assertRaises(ValueError): self.m.validate(bad)

    def test_baseline_rebuild_is_deterministic_and_contains_63_distributions(self):
        first = self.m.baseline_bytes()
        self.assertEqual(first, self.m.baseline_bytes())
        self.assertEqual(len(json.loads(first)['distributions']), 63)
        self.assertFalse(json.loads(first)['license_cleared'])

    def test_invalid_owner_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'bundle'
            with self.assertRaises(ValueError): self.m.prepare(target, '../wrong', {})
            self.assertFalse(target.exists())


if __name__ == '__main__': unittest.main()

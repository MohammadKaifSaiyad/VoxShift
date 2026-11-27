"""Dry packaging only; never submit or execute the generated notebook."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'scripts/spikes/kaggle_qwen_probe/package_static.py'


class StaticPackageTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('qwen_static_package_test', SOURCE)
        self.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.m)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.target = Path(self.temp.name).resolve()/'bundle'
        self.sources = self.m.load_sources()
        # Exercise draft behavior independently of the live operational approval.
        profile = json.loads(self.sources['profile.json'])
        profile['static_review']['owner_approved'] = False
        self.sources['profile.json'] = json.dumps(profile)

    def test_draft_packages_privately_without_enabling_gpu_or_runtime(self):
        receipt = self.m.prepare(self.target, 'review-owner', self.sources)
        metadata = json.loads((self.target/'kernel-metadata.json').read_text())
        self.assertTrue(metadata['is_private'])
        self.assertIs(metadata['enable_gpu'], False)
        self.assertIs(metadata['enable_tpu'], False)
        for name in ('dataset_sources', 'kernel_sources', 'competition_sources', 'model_sources'):
            self.assertEqual(metadata[name], [])
        self.assertEqual(metadata['id'], 'review-owner/voxshift-qwen-wheel-audit')
        code = (self.target/'run.py').read_bytes()
        self.assertEqual(receipt['source_sha256'], hashlib.sha256(code).hexdigest())
        self.assertEqual(set(receipt['modules']), {'run_static_audit.py','inspect_wheels.py','profile.json'})
        ast.parse(code)
        self.assertNotIn('probe.py', receipt['modules'])
        self.assertIn('DEVNULL', code.decode())
        self.assertIn('start_new_session=True', code.decode())
        self.assertIn("'-S'", code.decode())
        self.assertIs(receipt['execution_authorized'], False)

    def test_source_scope_and_bad_profile_rejected_before_writing(self):
        for extra in ('probe.py','payload.whl','../outside.py'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.m.prepare(self.target, 'review-owner', dict(self.sources, **{extra: 'pass'}))
            self.assertFalse(self.target.exists())
        sources = dict(self.sources)
        profile = json.loads(sources['profile.json']); profile['static_review']['enable_gpu'] = True
        sources['profile.json'] = json.dumps(profile)
        with self.assertRaises(ValueError): self.m.prepare(self.target, 'review-owner', sources)
        self.assertFalse(self.target.exists())

    def test_existing_destination_and_bad_owner_rejected(self):
        for owner in ('../owner','Owner','a/b','owner;command'):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                self.m.prepare(self.target, owner, self.sources)
        self.m.prepare(self.target, 'review-owner', self.sources)
        before = {p.name: p.read_bytes() for p in self.target.iterdir()}
        with self.assertRaises(FileExistsError): self.m.prepare(self.target, 'review-owner', self.sources)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.target.iterdir()})

    def test_stale_reviewed_source_identity_is_rejected(self):
        sources = dict(self.sources)
        profile = json.loads(sources['profile.json'])
        profile['static_review']['source_files']['inspect_wheels.py'] = '0'*64
        sources['profile.json'] = json.dumps(profile)
        with self.assertRaises(ValueError): self.m.prepare(self.target, 'review-owner', sources)
        self.assertFalse(self.target.exists())


if __name__ == '__main__': unittest.main()

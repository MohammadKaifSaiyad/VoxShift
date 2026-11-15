"""Model-free boundary checks for the remote resumable batch experiment."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'scripts/spikes/kaggle_batch/run_batch.py'
sys.path.insert(0, str(RUNNER.parent))
spec = importlib.util.spec_from_file_location('smoke', ROOT / 'scripts/spikes/kaggle_smoke/run_smoke.py')
smoke = importlib.util.module_from_spec(spec)
sys.modules['smoke'] = smoke
spec.loader.exec_module(smoke)
spec = importlib.util.spec_from_file_location('run_batch', RUNNER)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_fixture_is_one_pinned_builtin_voice_with_twelve_unique_items(self):
        job = batch.synthetic_job()
        batch.protocol.validate_job(job)
        self.assertEqual(len(job['items']), 12)
        self.assertEqual(len({i['id'] for i in job['items']}), 12)
        self.assertEqual(len({i['text'] for i in job['items']}), 12)
        self.assertEqual(len({i['seed'] for i in job['items']}), 1)
        self.assertEqual(job['voice']['conditioning_sha256'], smoke.KNOWN_HASHES['conds.pt'])
        self.assertEqual(job['model']['source_revision'], smoke.SOURCE_REVISION)
        self.assertEqual(job['model']['revision'], smoke.MODEL_REVISION)
        self.assertEqual(job, batch.synthetic_job())

    def test_execution_refuses_local_host_before_gpu_or_setup(self):
        with mock.patch.object(smoke, 'gpu_inventory') as gpu, mock.patch.object(smoke, 'run_command') as run:
            with self.assertRaises(smoke.SmokeError):
                batch.launch(self.root / 'out')
        gpu.assert_not_called()
        run.assert_not_called()
        self.assertFalse((self.root / 'out').exists())

    def test_stop_budget_refuses_unbounded_or_invalid_inputs(self):
        for value in (0, -1, 13, True, 1.5):
            with self.subTest(value=value), self.assertRaises(batch.BatchRunError):
                batch.validate_options(value, None, None)
        batch.validate_options(6, None, None)
        batch.validate_options(12, None, None)

    def test_resume_requires_hash_and_bundle_together(self):
        for bundle, digest in ((self.root / 'x.zip', None), (None, 'a' * 64),
                               (self.root / 'x.zip', 'not-a-hash')):
            with self.subTest(bundle=bundle, digest=digest), self.assertRaises(batch.BatchRunError):
                batch.validate_options(6, bundle, digest)

    def test_wrong_external_hash_refused_before_gpu_setup_and_output_creation(self):
        bundle = self.root / 'checkpoint.zip'
        bundle.write_bytes(b'untrusted')
        with mock.patch.object(smoke, 'require_kaggle'), mock.patch.object(smoke, 'gpu_inventory') as gpu, mock.patch.object(smoke, 'run_command') as run:
            with self.assertRaises(batch.BatchRunError):
                batch.launch(self.root / 'out', resume_bundle=bundle, expected_bundle_sha256='0' * 64)
        gpu.assert_not_called()
        run.assert_not_called()
        self.assertFalse((self.root / 'out').exists())

    def test_valid_external_hash_does_not_replace_schema_validation(self):
        bundle = self.root / 'checkpoint.zip'
        bundle.write_bytes(b'not a zip')
        with mock.patch.object(smoke, 'require_kaggle'), mock.patch.object(smoke, 'gpu_inventory') as gpu:
            with self.assertRaises(Exception):
                batch.launch(self.root / 'out', resume_bundle=bundle,
                             expected_bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest())
        gpu.assert_not_called()
        self.assertFalse((self.root / 'out').exists())

    def test_existing_output_is_preserved_before_download(self):
        output = self.root / 'out'
        output.mkdir()
        sentinel = output / 'keep.txt'
        sentinel.write_text('existing result')
        with mock.patch.object(smoke, 'require_kaggle'), mock.patch.object(smoke, 'gpu_inventory', return_value=[]), mock.patch.object(smoke, 'run_command') as run:
            with self.assertRaises(FileExistsError):
                batch.launch(output)
        run.assert_not_called()
        self.assertEqual(sentinel.read_text(), 'existing result')

    def test_reports_do_not_serialize_exception_content(self):
        try:
            raise RuntimeError('secret transcript content')
        except RuntimeError as error:
            report = batch.failure_record(error)
        self.assertEqual(report['error_type'], 'RuntimeError')
        self.assertNotIn('secret', str(report))
        self.assertNotIn('transcript', str(report))


if __name__ == '__main__':
    unittest.main()

"""Synthetic guard/integrity tests; do not import Torch or run model code."""
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'scripts/spikes/kaggle_eager_trial/worker.py'


class EagerWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('eager_worker', PATH)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_network_attempt_is_counted_and_restored(self):
        original = socket.getaddrinfo
        with self.m.offline_guard() as state:
            with self.assertRaisesRegex(self.m.WorkerError, '^hidden_network_attempt$'):
                socket.getaddrinfo('private-dialogue-not-logged', 443)
            self.assertEqual(state['blocked_calls'], 1)
        self.assertIs(socket.getaddrinfo, original)

    def test_compiler_entry_is_blocked_counted_and_restored(self):
        original = lambda: 'must not execute'
        module = types.ModuleType('torch'); module.compile = original
        with mock.patch.dict(sys.modules, {'torch': module}):
            with self.m.eager_guard() as state:
                with self.assertRaisesRegex(self.m.WorkerError, '^compiler_execution_attempt$'):
                    module.compile()
                self.assertEqual(state['compiler_attempts'], 1)
            self.assertIs(module.compile, original)

    def test_triton_absence_check_is_not_compiler_execution(self):
        with mock.patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop('triton', None)
            with self.m.eager_guard() as state:
                self.assertIsNone(importlib.util.find_spec('triton'))
                with self.assertRaises(ModuleNotFoundError): __import__('triton')
                self.assertEqual(state['compiler_attempts'], 0)
                self.assertEqual(state['triton_absence_checks'], 1)

    def test_lazy_compiler_module_is_patched_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'torch').mkdir()
            (root/'torch/__init__.py').write_text('')
            (root/'torch/compiler.py').write_text('def compile(*a, **kw):\n    return 42\n')
            with mock.patch.dict(sys.modules, {}, clear=False), mock.patch.object(sys, 'path', [str(root)] + sys.path):
                for name in list(sys.modules):
                    if name == 'torch' or name.startswith('torch.'): del sys.modules[name]
                with self.m.eager_guard() as state:
                    module = __import__('torch.compiler', fromlist=['compile'])
                    with self.assertRaises(self.m.WorkerError): module.compile()
                    self.assertEqual(state['compiler_attempts'], 1)
                self.assertEqual(module.compile(), 42)

    def test_source_hash_set_and_path_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'__init__.py').write_bytes(b'')
            wanted={'__init__.py':hashlib.sha256(b'').hexdigest()}
            self.assertEqual(self.m.verify_source(root,wanted), wanted)
            (root/'extra.py').write_text('different')
            with self.assertRaisesRegex(self.m.WorkerError,'source_file_set_mismatch'):
                self.m.verify_source(root,wanted)
            (root/'extra.py').unlink();(root/'__init__.py').write_text('changed')
            with self.assertRaisesRegex(self.m.WorkerError,'source_hash_mismatch'):
                self.m.verify_source(root,wanted)
            with self.assertRaises(self.m.WorkerError): self.m.verify_source(root,{'../outside.py':'0'*64})

    def test_source_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'target').write_bytes(b'');(root/'__init__.py').symlink_to(root/'target')
            with self.assertRaises(self.m.WorkerError):
                self.m.verify_source(root,{'__init__.py':hashlib.sha256(b'').hexdigest()})

    def test_model_hash_and_size_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'weight.bin').write_bytes(b'fixture')
            files={'weight.bin':{'sha256':hashlib.sha256(b'fixture').hexdigest(),'bytes':7}}
            self.assertEqual(self.m.verify_model(root,files)['weight.bin']['bytes'],7)
            (root/'weight.bin').write_bytes(b'altered')
            with self.assertRaisesRegex(self.m.WorkerError,'model_hash_mismatch'):
                self.m.verify_model(root,files)
            files['../bad']={'sha256':'0'*64,'bytes':1}
            with self.assertRaises(self.m.WorkerError): self.m.verify_model(root,files)

    def test_dependency_inventory_requires_exact_unexcluded_set(self):
        profile={'runtime':{'artifacts':[{'name':'torch','version':'2.6.0'}],
                            'bootstrap_artifacts':[{'name':'pip','version':'26.3'}]}}
        def dist(name,version):
            return types.SimpleNamespace(metadata={'Name':name},version=version)
        good=[dist('torch','2.6.0'),dist('pip','26.3'),dist('chatterbox-tts','0.1.7')]
        with mock.patch.object(self.m.importlib.metadata,'distributions',return_value=good):
            self.assertEqual(self.m.verify_distributions(profile)['torch'],'2.6.0')
        for altered in (good+[dist('triton','3.2.0')], good[:-1], good+[dist('torch','2.6.0')],
                        [dist('torch','9.9')]+good[1:]):
            with mock.patch.object(self.m.importlib.metadata,'distributions',return_value=altered):
                with self.assertRaises(self.m.WorkerError): self.m.verify_distributions(profile)

    def test_fixture_and_owner_scope_pins(self):
        p=json.loads((ROOT/'docs/proposals/2026-11-07-eager-tts-trial.json').read_text())
        self.m.validate_profile(p)
        p['owner_approved']=False
        with self.assertRaises(self.m.WorkerError): self.m.validate_profile(p)

    def test_watermark_baseline_is_separate_from_finite_score(self):
        row={}
        self.m.record_watermark(row,1.0,1.0)
        self.assertEqual(row['watermark']['status'],'baseline_matched')
        for score in (0.0,.9,float('nan')):
            row={}
            with self.assertRaises(self.m.WorkerError): self.m.record_watermark(row,score,1.0)
            self.assertNotEqual(row['watermark']['status'],'baseline_matched')

    def test_failure_reports_never_copy_exception_text(self):
        self.assertEqual(self.m.failure_code(ValueError('secret dialogue')), 'worker_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.WorkerError('secret dialogue')), 'worker_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.WorkerError('source_hash_mismatch')), 'source_hash_mismatch')

    def test_failure_details_keep_bounded_frames_without_exception_text(self):
        def failing_call():
            raise ValueError('SECRET_TOKEN private dialogue')
        try:
            failing_call()
        except ValueError as error:
            detail=self.m.failure_details(error)
        self.assertEqual(detail['error'], 'worker_unexpected_failure')
        self.assertEqual(detail['error_type'],'ValueError')
        self.assertTrue(detail['frames'])
        self.assertLessEqual(len(detail['frames']),8)
        self.assertEqual(detail['frames'][-1]['function'],'failing_call')
        self.assertEqual(detail['frames'][-1]['file'],Path(__file__).name)
        self.assertIsInstance(detail['frames'][-1]['line'],int)
        raw=json.dumps(detail)
        self.assertNotIn('SECRET_TOKEN',raw)
        self.assertNotIn('private dialogue',raw)
        self.assertNotIn(str(ROOT),raw)

    def test_output_is_new_and_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'probe.json';self.m.write_json(p,{'status':'completed'})
            with self.assertRaises(FileExistsError): self.m.write_json(p,{'status':'changed'})
            self.assertEqual(json.loads(p.read_text())['status'],'completed')


if __name__=='__main__': unittest.main()

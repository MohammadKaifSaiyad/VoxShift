"""Model-free checks for the future Qwen environment-only probe; doubles stay here."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'scripts/spikes/kaggle_qwen_probe/probe.py'


def candidate_profile():
    evidence = json.loads((ROOT / 'docs/audits/2026-11-20-qwen-runtime-preparation.json').read_text())
    artifacts = [{'name': p['name'], 'version': p['version']} for p in evidence['candidate']['packages']]
    return {
        'schema_version': 1, 'kind': 'qwen-environment-probe',
        'owner_approved': True, 'owner_decision': 'D-999',
        'static_review': {'owner_approved': True},
        'policy': {'triton_omission_approved': True,
                   'additional_gcc_components': [{'owner_scope_approved': True} for _ in range(4)]},
        'scope': {name: False for name in ('qwen_model_download', 'model_loading', 'synthesis',
                                          'reference_upload', 'perth_construction')},
        'runtime': {'python_version': '3.11.16', 'executable_now': True, 'artifacts': artifacts,
                    'bootstrap_artifacts': [{'name': 'pip', 'version': '26.3'},
                                            {'name': 'setuptools', 'version': '80.10.2'}],
                    'changed_artifact_review': {'complete': True}},
        'source': {'revision': '022e286b98fbec7e1e916cb940cdf532cd9f488e',
                   'overlay': {'files': {'qwen_tts/__init__.py': hashlib.sha256(b'').hexdigest()}}},
    }


class QwenProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('qwen_probe_test', PROBE)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_static_permission_does_not_authorize_future_probe(self):
        profile = candidate_profile()
        profile['scope'].update(runtime_probe=True, source_import_only=True)
        self.m.validate_profile(profile)
        for mutate in (
            lambda p: p.update(owner_approved=False),
            lambda p: p.update(owner_decision=None),
            lambda p: p['policy'].update(triton_omission_approved=False),
            lambda p: p['policy']['additional_gcc_components'][0].update(owner_scope_approved=False),
            lambda p: p['runtime']['changed_artifact_review'].update(complete=False),
            lambda p: p['runtime'].update(executable_now=False),
            lambda p: p['scope'].update(synthesis=True),
            lambda p: p['source'].update(revision='main'),
        ):
            changed = copy.deepcopy(profile); mutate(changed)
            with self.subTest(changed=changed['owner_approved']), self.assertRaises(self.m.ProbeError):
                self.m.validate_profile(changed)

    def test_actual_annex_is_rejected_even_with_static_approval(self):
        profile = json.loads((ROOT / 'docs/proposals/2026-11-21-qwen-environment-probe.json').read_text())
        profile['static_review']['owner_approved'] = True
        with self.assertRaisesRegex(self.m.ProbeError, '^owner_profile_invalid$'):
            self.m.validate_profile(profile)
        self.assertEqual(set(profile['scope']) & set(self.m.SCOPE), set(self.m.SCOPE))
        self.assertEqual(len(profile['source']['overlay']['files']), 14)

    def test_duplicate_artifact_names_are_rejected(self):
        profile = candidate_profile()
        profile['runtime']['artifacts'].append(profile['runtime']['artifacts'][0])
        with self.assertRaises(self.m.ProbeError): self.m.expected_distributions(profile)

    def test_exact_dependency_inventory_and_exclusions(self):
        profile = candidate_profile()
        wanted = {a['name']: a['version'] for a in profile['runtime']['artifacts'] + profile['runtime']['bootstrap_artifacts']}
        dist = lambda n, v: types.SimpleNamespace(metadata={'Name': n}, version=v)
        good = [dist(n, v) for n, v in wanted.items()]
        with patch.object(self.m.importlib.metadata, 'distributions', return_value=good):
            self.assertEqual(self.m.verify_distributions(profile), wanted)
        for bad in (good[:-1], good + [good[0]], good + [dist('triton', '3.2.0')],
                    good + [dist('unreviewed', '1')], [dist(good[0].metadata['Name'], '0')] + good[1:]):
            with patch.object(self.m.importlib.metadata, 'distributions', return_value=bad):
                with self.assertRaises(self.m.ProbeError): self.m.verify_distributions(profile)

    def test_overlay_requires_all_files_and_exact_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); (root / 'qwen_tts').mkdir()
            member = root / 'qwen_tts/__init__.py'; member.write_bytes(b'')
            wanted = {'qwen_tts/__init__.py': hashlib.sha256(b'').hexdigest()}
            self.assertEqual(self.m.verify_overlay(root, wanted), wanted)
            for name, data in [('extra.bin', b'x'), ('qwen_tts/__init__.py', b'changed')]:
                (root / name).write_bytes(data)
                with self.assertRaises(self.m.ProbeError): self.m.verify_overlay(root, wanted)
                (root / name).unlink(); member.write_bytes(b'')
            with self.assertRaises(self.m.ProbeError): self.m.verify_overlay(root, {'../bad': '0' * 64})

    def test_overlay_rejects_symlinks_and_special_files_without_opening(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); target = root / 'source'; target.mkdir()
            member = target / 'file'; member.write_bytes(b'x')
            wanted = {'file': hashlib.sha256(b'x').hexdigest()}
            linked = root / 'link'; linked.symlink_to(target, target_is_directory=True)
            with self.assertRaises(self.m.ProbeError): self.m.verify_overlay(linked, wanted)
            member.unlink(); member.symlink_to(root / 'elsewhere')
            with self.assertRaises(self.m.ProbeError): self.m.verify_overlay(target, wanted)
            member.unlink(); os.mkfifo(member)
            with self.assertRaises(self.m.ProbeError): self.m.verify_overlay(target, wanted)

    def test_network_guard_sets_offline_before_calls_and_restores(self):
        original = socket.getaddrinfo
        with patch.dict(os.environ, {'HF_HUB_OFFLINE': 'previous'}):
            with self.m.offline_guard() as state:
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')
                with self.assertRaisesRegex(self.m.ProbeError, '^hidden_network_attempt$'):
                    socket.getaddrinfo('DO_NOT_LOG', 443)
                self.assertEqual(state['blocked_calls'], 1)
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], 'previous')
        self.assertIs(socket.getaddrinfo, original)

    def test_compiler_hub_model_and_perth_construction_are_blocked(self):
        torch = types.ModuleType('torch'); torch.compile = lambda: 'bad'; torch.load = lambda: 'bad'
        hub = types.ModuleType('huggingface_hub'); hub.hf_hub_download = lambda: 'bad'
        perth = types.ModuleType('perth')
        class Watermarker:
            def __init__(self): raise AssertionError('constructor ran')
        perth.PerthImplicitWatermarker = Watermarker
        before = Watermarker.__init__
        with patch.dict(sys.modules, {'torch': torch, 'huggingface_hub': hub, 'perth': perth}):
            with self.m.execution_guard() as (state, refresh):
                for fn in (torch.compile, torch.load, hub.hf_hub_download, Watermarker):
                    with self.assertRaises(self.m.ProbeError): fn()
                self.assertEqual(state['compiler_attempts'], 1)
                self.assertEqual(state['model_load_attempts'], 2)
                self.assertEqual(state['hub_calls'], 1)
            self.assertIs(Watermarker.__init__, before)

    def test_triton_absence_checks_are_separate_from_execution(self):
        with self.m.execution_guard() as (state, refresh):
            self.assertIsNone(importlib.util.find_spec('triton'))
            with self.assertRaises(ModuleNotFoundError): __import__('triton')
            self.assertEqual(state['triton_absence_checks'], 2)
            self.assertEqual(state['compiler_attempts'], 0)

    def test_optional_excluded_packages_look_absent_to_try_import_fallbacks(self):
        # D-100 run regression: Transformers 4.57.3 integrations/hub_kernels.py does
        # `try: from kernels import (...) except ImportError:` when Qwen imports it.
        with self.m.execution_guard() as (state, refresh):
            namespace = {}
            exec('try:\n    from kernels import Device\n    available = True\n'
                 'except ImportError:\n    available = False\n', namespace)
            self.assertFalse(namespace['available'])
            for name in ('flash_attn', 'gradio', 'pykakasi', 'spacy_pkuseg', 'pkuseg', 'kernels.layer'):
                with self.subTest(name=name):
                    with self.assertRaises(ModuleNotFoundError): importlib.import_module(name)
                    self.assertIsNone(importlib.util.find_spec(name))
            self.assertEqual(state['excluded_absence_checks'], 13)
            self.assertNotIn('excluded_imports', state)
            for key in ('compiler_attempts', 'model_load_attempts', 'hub_calls'):
                self.assertEqual(state[key], 0)

    def test_lazy_compiler_is_patched_before_caller_receives_module(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'torch').mkdir()
            (root / 'torch/__init__.py').write_text('')
            (root / 'torch/compiler.py').write_text('def compile():\n    return "executed"\n')
            with patch.dict(sys.modules, {}, clear=False), patch.object(sys, 'path', [str(root)] + sys.path):
                for name in list(sys.modules):
                    if name == 'torch' or name.startswith('torch.'): del sys.modules[name]
                with self.m.execution_guard() as (state, refresh):
                    module = __import__('torch.compiler', fromlist=['compile'])
                    with self.assertRaises(self.m.ProbeError): module.compile()
                    self.assertEqual(state['compiler_attempts'], 1)

    def test_denied_calls_are_named_with_bounded_caller_modules(self):
        # D-101 run reported compiler_attempts=1 without saying which entry or caller.
        torch = types.ModuleType('torch'); torch.compile = lambda *a: 'bad'
        library = types.ModuleType('fakepkg.config')
        exec('import subprocess\ndef probe_cpu():\n    return subprocess.Popen(["/usr/bin/uname", "-p"])\n'
             'def weird():\n    return subprocess.Popen([b"\\x00bad name"])\n', library.__dict__)
        library.__dict__['__name__'] = 'fakepkg.config'
        with patch.dict(sys.modules, {'torch': torch}):
            with self.m.execution_guard() as (state, refresh):
                with self.assertRaises(FileNotFoundError): library.probe_cpu()
                with self.assertRaises(self.m.ProbeError): torch.compile(None)
                with self.assertRaises(FileNotFoundError): library.weird()
                denials = refresh.denials
        self.assertEqual(denials[0]['entry'], 'subprocess.Popen')
        self.assertEqual(denials[0]['program'], 'uname')
        self.assertEqual(denials[0]['callers'][0], 'fakepkg.config')
        self.assertLessEqual(len(denials[0]['callers']), 3)
        self.assertEqual(denials[1]['entry'], 'torch.compile')
        self.assertNotIn('program', denials[1])
        self.assertEqual(denials[2]['program'], 'unrecognized')
        for row in denials:
            for name in row['callers']: self.assertRegex(name, r'^[A-Za-z0-9_.]{1,100}$')
        json.dumps(denials)

    def test_denial_list_is_bounded(self):
        with self.m.execution_guard() as (state, refresh):
            for _ in range(20):
                self.assertEqual(os.system('x'), 127)
            self.assertEqual(len(refresh.denials), 8)
            self.assertEqual(state['compiler_attempts'], 20)

    def test_subprocess_cannot_escape_compiler_guard(self):
        with self.m.execution_guard() as (state, refresh):
            with self.assertRaises(FileNotFoundError): self.m.subprocess.Popen(['must-not-run'])
            with self.assertRaises(FileNotFoundError): subprocess.run(['must-not-run'])
            self.assertEqual(os.system('must-not-run'), 127)
            self.assertEqual(state['compiler_attempts'], 3)
            self.assertEqual([d['program'] for d in refresh.denials], ['must-not-run'] * 3)

    def test_only_numpys_exact_lscpu_check_is_answered_as_absent(self):
        # D-102: numpy 1.26.4 numpy/testing/_private/utils.py check_support_sve() runs
        # subprocess.run('lscpu', capture_output=True, text=True) at import, except OSError.
        def module(name):
            library = types.ModuleType(name)
            exec('import subprocess\n'
                 'def check(cmd="lscpu"):\n'
                 '    try:\n'
                 '        output = subprocess.run(cmd, capture_output=True, text=True)\n'
                 '        return "sve" in output.stdout\n'
                 '    except OSError:\n'
                 '        return False\n', library.__dict__)
            library.__dict__['__name__'] = name
            return library
        numpy_utils = module('numpy.testing._private.utils')
        with patch.object(self.m.subprocess, 'Popen', side_effect=AssertionError('executed')) as real:
            with self.m.execution_guard() as (state, refresh):
                self.assertIs(numpy_utils.check(), False)
                self.assertEqual(state['subprocess_absence_checks'], 1)
                self.assertEqual(state['compiler_attempts'], 0)
                self.assertEqual(refresh.denials, [])
                # Arguments, another program or another caller are still attempts.
                self.assertIs(numpy_utils.check(['lscpu', '-J']), False)
                self.assertIs(numpy_utils.check('gcc'), False)
                self.assertIs(module('otherpkg.cpu').check(), False)
                self.assertEqual(state['compiler_attempts'], 3)
                self.assertEqual(state['subprocess_absence_checks'], 1)
                self.assertEqual([d['program'] for d in refresh.denials], ['lscpu', 'gcc', 'lscpu'])
            real.assert_not_called()

    def test_unhandled_denied_subprocess_reports_compiler_attempt(self):
        self.assertEqual(self.m.failure_code(FileNotFoundError('x')), 'probe_unexpected_failure')
        self.assertEqual(self.m.failure_code(FileNotFoundError('x'), denied=True), 'compiler_execution_attempt')
        self.assertEqual(self.m.failure_code(self.m.ProbeError('probe_timeout'), denied=True), 'probe_timeout')

    def test_cuda_probe_uses_fp16_and_math_sdpa_without_model(self):
        torch, events = fake_torch()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}):
            result = self.m.cuda_probe(torch)
        self.assertEqual(result['dtype'], 'float16')
        self.assertEqual(result['sdpa_backend'], 'math')
        self.assertTrue(result['finite_cuda_tensor'] and result['finite_cuda_sdpa'])
        self.assertIn(('arange', 64, 'cuda', 'half'), events)
        self.assertIn(('sdpa', 0.0), events)
        self.assertIn(('backend', 'math'), events)
        self.assertIn('synchronize', events)

    def test_cuda_probe_rejects_wrong_reference_and_nonfinite(self):
        for change in ('gpu', 'count', 'capability', 'finite'):
            torch, events = fake_torch()
            if change == 'gpu': torch.cuda.get_device_name = lambda _: 'other'
            if change == 'count': torch.cuda.device_count = lambda: 2
            if change == 'capability': torch.cuda.get_device_capability = lambda _: (8, 0)
            if change == 'finite': torch.isfinite = lambda _: types.SimpleNamespace(all=lambda: types.SimpleNamespace(item=lambda: False))
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), self.subTest(change=change):
                with self.assertRaises(self.m.ProbeError): self.m.cuda_probe(torch)

    def test_import_contract_checks_real_perth_without_constructing_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            modules, constructed = fake_import_modules(root, self.m.PERTH_MODULE)
            with patch.object(self.m.importlib, 'import_module', side_effect=lambda name: modules[name]):
                torch, names = self.m.import_runtime(root, lambda: None)
            self.assertIs(torch, modules['torch'])
            self.assertIn(self.m.PERTH_MODULE, names)
            self.assertEqual(constructed, [])
            modules['perth'].PerthImplicitWatermarker = None
            with patch.object(self.m.importlib, 'import_module', side_effect=lambda name: modules[name]):
                with self.assertRaisesRegex(self.m.ProbeError, '^real_perth_required$'):
                    self.m.import_runtime(root, lambda: None)

    def test_import_contract_rejects_missing_qwen_classes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            modules, constructed = fake_import_modules(root, self.m.PERTH_MODULE)
            del modules['qwen_tts.core'].Qwen3TTSTokenizerV2Model
            with patch.object(self.m.importlib, 'import_module', side_effect=lambda name: modules[name]):
                with self.assertRaisesRegex(self.m.ProbeError, '^import_contract_invalid$'):
                    self.m.import_runtime(root, lambda: None)
            self.assertEqual(constructed, [])

    def test_quiet_stdio_discards_python_and_native_output(self):
        script = '''import importlib.util, os
spec=importlib.util.spec_from_file_location('probe', %r)
probe=importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
with probe.quiet_stdio():
 print('PRIVATE_TEST_TEXT')
 os.write(1, b'PRIVATE_NATIVE_OUT')
 os.write(2, b'PRIVATE_NATIVE_ERROR')
print('restored')
''' % str(PROBE)
        result = subprocess.run([sys.executable, '-S', '-c', script], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, 'restored\n')
        self.assertEqual(result.stderr, '')

    def test_invalid_cli_does_not_echo_arguments(self):
        result = subprocess.run([sys.executable, '-S', str(PROBE), '--PRIVATE_TEST_ARGUMENT'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')
        self.assertEqual(result.stderr, '')

    def test_fixed_diagnostics_never_copy_exception_text(self):
        self.assertEqual(self.m.failure_code(ValueError('PRIVATE')), 'probe_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.ProbeError('PRIVATE')), 'probe_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.ProbeError('overlay_hash_mismatch')), 'overlay_hash_mismatch')

    def test_result_writer_is_bounded_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'probe.json'
            self.m.write_json(out, {'status': 'completed'})
            with self.assertRaises(FileExistsError): self.m.write_json(out, {'status': 'changed'})
            with self.assertRaises(self.m.ProbeError): self.m.write_json(Path(temp) / 'large', {'value': 'x' * 65536})

    def test_worker_checks_approval_before_runtime_import_and_sanitizes_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); profile_path = root / 'profile.json'
            profile = candidate_profile(); profile['owner_approved'] = False
            profile_path.write_text(json.dumps(profile))
            args = types.SimpleNamespace(profile=profile_path, overlay=root / 'overlay', output=root / 'result')
            with patch.object(self.m, 'WORKING', root), \
                 patch.object(self.m.platform, 'system', return_value='Linux'), \
                 patch.object(self.m.platform, 'machine', return_value='x86_64'), \
                 patch.object(self.m.platform, 'python_version', return_value='3.11.16'), \
                 patch.object(self.m, 'import_runtime') as imports:
                self.assertEqual(self.m.run(args), 1)
                imports.assert_not_called()
            result = json.loads((args.output / 'probe.json').read_text())
            self.assertEqual(result['error'], 'owner_profile_invalid')
            self.assertIs(result['model_loaded'], False)

    def test_worker_success_uses_only_import_and_tensor_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); profile_path = root / 'profile.json'
            profile = candidate_profile(); profile['scope'].update(runtime_probe=True, source_import_only=True)
            profile_path.write_text(json.dumps(profile))
            overlay = root / 'overlay'; (overlay / 'qwen_tts').mkdir(parents=True)
            (overlay / 'qwen_tts/__init__.py').write_bytes(b'')
            args = types.SimpleNamespace(profile=profile_path, overlay=overlay, output=root / 'result')
            torch, events = fake_torch()
            def fake_imports(path, refresh):
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertIs(sys.dont_write_bytecode, True)
                return torch, ['test-double']
            with patch.object(self.m, 'WORKING', root), \
                 patch.object(self.m.platform, 'system', return_value='Linux'), \
                 patch.object(self.m.platform, 'machine', return_value='x86_64'), \
                 patch.object(self.m.platform, 'python_version', return_value='3.11.16'), \
                 patch.object(self.m, 'verify_distributions', return_value={}), \
                 patch.object(self.m, 'import_runtime', side_effect=fake_imports), \
                 patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}):
                self.assertEqual(self.m.run(args), 0)
            result = json.loads((args.output / 'probe.json').read_text())
            self.assertEqual(result['status'], 'completed')
            for key in ('model_loaded', 'inference_run', 'perth_constructed', 'watermark_verified', 'production_cleared'):
                self.assertIs(result[key], False)
            self.assertEqual(result['network']['blocked_calls'], 0)


def fake_torch():
    events = []
    class Tensor:
        dtype = 'half'; device = types.SimpleNamespace(type='cuda')
        def reshape(self, *shape): events.append(('reshape', shape)); return self
        def __truediv__(self, value): return self
        def transpose(self, *args): return self
        def __matmul__(self, value): events.append('matmul'); return self
    @contextlib.contextmanager
    def backend(choice):
        events.append(('backend', choice)); yield
    def arange(count, *, device, dtype):
        events.append(('arange', count, device, dtype)); return Tensor()
    def sdpa(q, k, v, *, dropout_p):
        events.append(('sdpa', dropout_p)); return Tensor()
    cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
        get_device_name=lambda _: 'Tesla T4', get_device_capability=lambda _: (7, 5),
        get_device_properties=lambda _: types.SimpleNamespace(total_memory=15 * 1024**3),
        synchronize=lambda: events.append('synchronize'), max_memory_allocated=lambda: 512)
    torch = types.SimpleNamespace(cuda=cuda, float16='half', arange=arange,
        inference_mode=contextlib.nullcontext, version=types.SimpleNamespace(cuda='12.4'),
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(scaled_dot_product_attention=sdpa),
            attention=types.SimpleNamespace(sdpa_kernel=backend, SDPBackend=types.SimpleNamespace(MATH='math'))),
        isfinite=lambda _: types.SimpleNamespace(all=lambda: types.SimpleNamespace(item=lambda: True)))
    return torch, events


def fake_import_modules(root, perth_module):
    constructed = []
    names = ('huggingface_hub', 'torch', 'torch.nn.attention', 'torchaudio', 'transformers',
             'accelerate', 'numpy', 'librosa', 'soundfile', 'einops', 'scipy', 'yaml',
             'pkg_resources', 'safetensors.torch', 'qwen_tts', 'qwen_tts.core',
             'qwen_tts.core.models', 'qwen_tts.voxshift_watermark', 'perth', perth_module)
    modules = {name: types.ModuleType(name) for name in names}
    for name in ('hf_hub_download', 'snapshot_download'):
        setattr(modules['huggingface_hub'], name, lambda: None)
    for name, attributes in {
        'qwen_tts': ('Qwen3TTSModel', 'Qwen3TTSTokenizer'),
        'qwen_tts.core': ('Qwen3TTSTokenizerV2Config', 'Qwen3TTSTokenizerV2Model'),
        'qwen_tts.core.models': ('Qwen3TTSConfig', 'Qwen3TTSForConditionalGeneration', 'Qwen3TTSProcessor'),
        'transformers': ('AutoModel', 'AutoProcessor', 'AutoFeatureExtractor'),
    }.items():
        modules[name].__file__ = str(root / name.replace('.', '/') / '__init__.py')
        for attribute in attributes: setattr(modules[name], attribute, type(attribute, (), {}))
    class PerthImplicitWatermarker:
        def __init__(self): constructed.append('constructed')
    PerthImplicitWatermarker.__module__ = perth_module
    modules['perth'].PerthImplicitWatermarker = PerthImplicitWatermarker
    modules[perth_module].PerthImplicitWatermarker = PerthImplicitWatermarker
    return modules, constructed


if __name__ == '__main__': unittest.main()

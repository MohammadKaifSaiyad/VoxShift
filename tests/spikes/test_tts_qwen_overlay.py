"""Model-free tests. Synthetic snapshot bytes and provider doubles live here only."""
import ast
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/tts_qualification/qwen_overlay.py'


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QwenOverlayTests(unittest.TestCase):
    def setUp(self):
        self.q = load_file(MODULE, 'qwen_overlay_test')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def fixture(self):
        root = self.root / 'snapshot'
        root.mkdir()
        files = []
        for item in self.q.MODEL_FILES[self.q.REVISIONS[0]]['files']:
            path = root / item['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            data = b'synthetic test-only bytes'
            path.write_bytes(data)
            files.append(dict(item, bytes=len(data), upstream_lfs_sha256=hashlib.sha256(data).hexdigest()))
        return root, {self.q.REVISIONS[0]: {'files': files}}

    def test_build_preserves_source_and_rejects_existing_destination(self):
        before = {p: p.read_bytes() for p in self.q.SOURCE_ROOT.rglob('*') if p.is_file()}
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        with self.assertRaises(FileExistsError):
            self.q.prepare_overlay(out)

    def test_source_tampering_fails_without_output(self):
        source = self.root / 'source'
        shutil.copytree(self.q.SOURCE_ROOT, source)
        (source / 'qwen_tts/core/__init__.py').write_text('# changed\n')
        with patch.object(self.q, 'SOURCE_ROOT', source), self.assertRaises(ValueError):
            self.q.prepare_overlay(self.root / 'bad')
        self.assertFalse((self.root / 'bad').exists())

    def test_extra_source_is_rejected(self):
        source = self.root / 'source'
        shutil.copytree(self.q.SOURCE_ROOT, source)
        (source / 'extra.py').write_text('')
        with patch.object(self.q, 'SOURCE_ROOT', source), self.assertRaises(ValueError):
            self.q.prepare_overlay(self.root / 'bad')

    def test_generated_subset_parses_and_has_no_unused_imports(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        self.assertFalse((out / 'qwen_tts/core/tokenizer_25hz').exists())
        self.assertFalse((out / 'qwen_tts/cli').exists())
        for path in out.rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [x.name for x in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ''] + [x.name for x in node.names]
                else:
                    continue
                self.assertFalse(any(any(x in n for x in ('tokenizer_25hz', 'TokenizerV1', 'gradio', 'onnxruntime')) or n == 'sox' for n in names), (path, names))

    def test_snapshot_verified_without_importing_ml(self):
        root, catalog = self.fixture()
        with patch.object(self.q, 'MODEL_FILES', catalog):
            self.assertEqual(self.q.preflight_snapshot(root, self.q.REVISIONS[0]), str(root))

    def test_missing_snapshot_member_rejected(self):
        root, catalog = self.fixture()
        (root / 'speech_tokenizer/preprocessor_config.json').unlink()
        with patch.object(self.q, 'MODEL_FILES', catalog), self.assertRaises(ValueError):
            self.q.preflight_snapshot(root, self.q.REVISIONS[0])

    def test_changed_snapshot_member_rejected(self):
        root, catalog = self.fixture()
        (root / 'generation_config.json').write_bytes(b'other synthetic test only')
        with patch.object(self.q, 'MODEL_FILES', catalog), self.assertRaises(ValueError):
            self.q.preflight_snapshot(root, self.q.REVISIONS[0])

    def test_snapshot_rejects_remote_relative_and_unpinned_revision(self):
        for path, revision in [('Qwen/repo', self.q.REVISIONS[0]), ('https://example.test/model', self.q.REVISIONS[0]), (str(self.root), 'main')]:
            with self.subTest(path=path, revision=revision), self.assertRaises(ValueError):
                self.q.preflight_snapshot(path, revision)

    def test_snapshot_symlink_rejected(self):
        root, catalog = self.fixture()
        member = root / 'vocab.json'
        data = member.read_bytes()
        member.unlink()
        other = self.root / 'other'
        other.write_bytes(data)
        member.symlink_to(other)
        with patch.object(self.q, 'MODEL_FILES', catalog), self.assertRaises(ValueError):
            self.q.preflight_snapshot(root, self.q.REVISIONS[0])

    def test_auxiliary_loads_are_local_and_revision_bound(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        core = (out / 'qwen_tts/core/models/modeling_qwen3_tts.py').read_text()
        tree = ast.parse(core)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen3TTSForConditionalGeneration')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'from_pretrained')
        code = ast.get_source_segment(core, method)
        self.assertNotIn('cached_file(', code)
        self.assertNotIn('download_weights_from_hf_specific(', code)
        self.assertIn('revision=revision', code)
        self.assertIn('local_files_only=True', code)
        for path in ('inference/qwen3_tts_model.py', 'inference/qwen3_tts_tokenizer.py'):
            source = (out / 'qwen_tts' / path).read_text()
            calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'from_pretrained']
            for call in calls:
                if isinstance(call.func.value, ast.Name) and call.func.value.id in ('AutoProcessor', 'AutoFeatureExtractor'):
                    kw = {n.arg: n.value for n in call.keywords}
                    self.assertTrue(kw['local_files_only'].value)
                    self.assertIn('revision', kw)

    def test_url_reference_paths_are_rejected_before_urlopen(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        for path in ('inference/qwen3_tts_model.py', 'inference/qwen3_tts_tokenizer.py'):
            source = (out / 'qwen_tts' / path).read_text()
            self.assertNotIn('urlopen(', source)
            self.assertIn('URL audio references are disabled', source)

    def test_generation_and_tokenizer_algorithms_unchanged(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        for rel, names in [('inference/qwen3_tts_model.py', ['generate_voice_clone', '_merge_generate_kwargs']), ('inference/qwen3_tts_tokenizer.py', ['encode', 'decode'])]:
            old = ast.parse((self.q.SOURCE_ROOT / 'qwen_tts' / rel).read_text())
            new = ast.parse((out / 'qwen_tts' / rel).read_text())
            for name in names:
                old_node = next(n for n in ast.walk(old) if isinstance(n, ast.FunctionDef) and n.name == name)
                new_node = next(n for n in ast.walk(new) if isinstance(n, ast.FunctionDef) and n.name == name)
                self.assertEqual(ast.dump(old_node), ast.dump(new_node))

    def test_modified_sources_have_notices_and_keep_original_headers(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        for rel in self.q.EDITS:
            original = (self.q.SOURCE_ROOT / rel).read_text()
            generated = (out / rel).read_text()
            self.assertIn('Modified by VoxShift', generated.splitlines()[0])
            original_header = '\n'.join(itertools.takewhile(lambda line: line.startswith('#'), original.splitlines()))
            self.assertIn(original_header, generated)
        for rel in ('qwen_tts/voxshift_snapshot.py', WATERMARK_REL):
            self.assertNotIn('SPDX-License-Identifier', (out / rel).read_text())

    def runtime_helper(self):
        out = self.root / 'overlay'
        self.q.prepare_overlay(out)
        helper = load_file(out / 'qwen_tts/voxshift_snapshot.py', 'qwen_snapshot_test')
        return out, helper

    def test_generated_helper_is_standalone_and_has_only_pinned_catalog(self):
        # Replacing generator globals cannot replace the verified emitted catalog.
        with patch.object(self.q, 'MODEL_FILES', {'caller replacement': {}}):
            out, helper = self.runtime_helper()
        self.assertEqual(helper.MODEL_FILES, self.q._load_model_files())
        source = (out / 'qwen_tts/voxshift_snapshot.py').read_text()
        self.assertNotIn(str(ROOT), source)
        self.assertNotIn('MODEL_FILES_MANIFEST', source)
        self.assertEqual(list(inspect.signature(helper.preflight_snapshot).parameters),
                         ['path', 'revision'])
        imports = {n.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import) for n in n.names}
        self.assertLessEqual(imports, {'hashlib', 'json', 'os', 'stat'})

    def extracted_loader(self, out, helper, kind, calls):
        """Execute the actual generated loader body against test-only Transformers doubles."""
        rel, name = {
            'model': ('inference/qwen3_tts_model.py', 'Qwen3TTSModel'),
            'tokenizer': ('inference/qwen3_tts_tokenizer.py', 'Qwen3TTSTokenizer'),
            'core': ('core/models/modeling_qwen3_tts.py', 'Qwen3TTSForConditionalGeneration'),
        }[kind]
        tree = ast.parse((out / 'qwen_tts' / rel).read_text())
        source_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        method = next(n for n in source_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'from_pretrained')
        method.returns = None
        for arg in method.args.args + method.args.kwonlyargs:
            arg.annotation = None

        class Loaded:
            config = object()
            device = 'test-device'
            generate_config = {}

            def load_speech_tokenizer(self, value):
                calls.append(('attach_tokenizer', value))

            def load_generate_config(self, value):
                calls.append(('attach_generation_config', value))

        class Base:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

            @classmethod
            def from_pretrained(cls, path, *args, **kwargs):
                calls.append(('core_weights', str(path), kwargs))
                return Loaded()

        class Config:
            def __init__(self, attention='eager'):
                self._attn_implementation = attention

        def loader(label):
            class Auto:
                @classmethod
                def register(cls, *args):
                    pass

                @classmethod
                def from_pretrained(cls, path, **kwargs):
                    calls.append((label, str(path), kwargs))
                    return Loaded()
            return Auto

        namespace = dict(vars(helper), os=os, json=json, Base=Base,
                         AutoModel=loader('model_weights'), AutoProcessor=loader('processor'),
                         AutoFeatureExtractor=loader('feature_extractor'), AutoConfig=loader('config'),
                         Qwen3TTSTokenizer=loader('embedded_tokenizer'),
                         Qwen3TTSForConditionalGeneration=Loaded,
                         Qwen3TTSTokenizerV2Config=object, Qwen3TTSTokenizerV2Model=object,
                         Qwen3TTSConfig=Config, Qwen3TTSProcessor=object)
        cls = ast.ClassDef(name='TestLoader', bases=[ast.Name(id='Base', ctx=ast.Load())],
                           keywords=[], body=[method], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        exec(compile(module, '<generated-loader-test>', 'exec'), namespace)
        return namespace['TestLoader']

    def test_actual_loaders_reject_invalid_snapshots_before_any_ml_load(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        pristine = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
        for case in ('changed', 'missing', 'extra', 'symlink', 'wrong_revision', 'other_pinned_revision'):
            with self.subTest(case=case):
                member = root / 'vocab.json'
                if case == 'changed':
                    member.write_bytes(b'x' * len(pristine[member]))
                elif case == 'missing':
                    member.unlink()
                elif case == 'extra':
                    (root / 'unexpected').mkdir()
                elif case == 'symlink':
                    target = self.root / 'target'
                    target.write_bytes(pristine[member])
                    member.unlink()
                    member.symlink_to(target)
                revision = 'main' if case == 'wrong_revision' else self.q.REVISIONS[0]
                if case == 'other_pinned_revision':
                    revision = self.q.REVISIONS[1]
                with patch.object(helper, 'MODEL_FILES', catalog):
                    for kind in ('model', 'tokenizer', 'core'):
                        calls = []
                        loader = self.extracted_loader(out, helper, kind, calls)
                        path = root / 'speech_tokenizer' if kind == 'tokenizer' else root
                        with self.subTest(kind=kind), self.assertRaises(ValueError):
                            loader.from_pretrained(str(path), revision=revision)
                        self.assertEqual(calls, [], (kind, calls))
                if member.is_symlink():
                    member.unlink()
                member.write_bytes(pristine[member])
                if (root / 'unexpected').exists():
                    (root / 'unexpected').rmdir()

    def test_mutation_after_first_loader_prevents_next_loader(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        for kind in ('model', 'tokenizer'):
            calls = []
            with patch.object(helper, 'MODEL_FILES', catalog):
                loader = self.extracted_loader(out, helper, kind, calls)
                namespace = loader.from_pretrained.__func__.__globals__
                first = namespace['AutoModel' if kind == 'model' else 'AutoFeatureExtractor']
                original = first.from_pretrained

                def mutate(path, **kwargs):
                    value = original(path, **kwargs)
                    (root / 'unverified').write_bytes(b'changed after first load')
                    return value

                first.from_pretrained = mutate
                path = root / 'speech_tokenizer' if kind == 'tokenizer' else root
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    loader.from_pretrained(str(path), revision=self.q.REVISIONS[0])
                self.assertEqual(len(calls), 1)
                (root / 'unverified').unlink()

    def test_core_accepts_transformers_config_handoff_without_forwarding_internals(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        (root / 'generation_config.json').write_bytes(b'{}')
        item = next(i for i in catalog[self.q.REVISIONS[0]]['files'] if i['path'] == 'generation_config.json')
        item.update(bytes=2, upstream_lfs_sha256=hashlib.sha256(b'{}').hexdigest())
        calls = []
        with patch.object(helper, 'MODEL_FILES', catalog):
            loader = self.extracted_loader(out, helper, 'core', calls)
            config = loader.from_pretrained.__func__.__globals__['Qwen3TTSConfig']()
            loader.from_pretrained(str(root), revision=self.q.REVISIONS[0], config=config,
                                   _from_auto=True, _commit_hash=None, adapter_kwargs=None,
                                   trust_remote_code=False, torch_dtype='test-dtype', device_map='cuda:0')
        core_kwargs = calls[0][2]
        self.assertIs(core_kwargs['config'], config)
        self.assertEqual(core_kwargs['attn_implementation'], 'eager')
        embedded_kwargs = calls[1][2]
        self.assertEqual(embedded_kwargs, dict(revision=self.q.REVISIONS[0], local_files_only=True,
                                             torch_dtype='test-dtype', device_map='cuda:0'))

    def test_core_rejects_file_replacement_before_super_loader(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        with patch.object(helper, 'MODEL_FILES', catalog):
            for options in ({'state_dict': {}}, {'subfolder': 'other'}, {'force_download': True},
                            {'ignore_mismatched_sizes': True}, {'weights_only': False},
                            {'use_safetensors': False}, {'adapter_kwargs': {'adapter': 'other'}},
                            {'trust_remote_code': True}):
                calls = []
                loader = self.extracted_loader(out, helper, 'core', calls)
                with self.subTest(options=options), self.assertRaises(ValueError):
                    loader.from_pretrained(str(root), revision=self.q.REVISIONS[0], **options)
                self.assertEqual(calls, [])

    def test_core_rejects_config_path_and_foreign_object_before_loading(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        with patch.object(helper, 'MODEL_FILES', catalog):
            for config in ('other/repository', str(root / 'config.json'),
                           types.SimpleNamespace(_attn_implementation='eager')):
                calls = []
                loader = self.extracted_loader(out, helper, 'core', calls)
                with self.subTest(config=config), self.assertRaises(ValueError):
                    loader.from_pretrained(str(root), revision=self.q.REVISIONS[0],
                                           config=config, attn_implementation='eager')
                self.assertEqual(calls, [])

    def test_generation_revalidates_original_catalog_bytes(self):
        catalog = self.root / 'model-files.json'
        catalog.write_text('{}')
        with patch.object(self.q, 'MODEL_FILES_MANIFEST', catalog), self.assertRaises(ValueError):
            self.q.prepare_overlay(self.root / 'bad')
        self.assertFalse((self.root / 'bad').exists())

    def test_actual_loaders_accept_verified_snapshot_and_force_offline(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        # Core reads this config after loading; synthetic bytes must be valid JSON.
        (root / 'generation_config.json').write_bytes(b'{}')
        item = next(i for i in catalog[self.q.REVISIONS[0]]['files'] if i['path'] == 'generation_config.json')
        item.update(bytes=2, upstream_lfs_sha256=hashlib.sha256(b'{}').hexdigest())
        with patch.object(helper, 'MODEL_FILES', catalog):
            for kind in ('model', 'tokenizer', 'core'):
                calls = []
                loader = self.extracted_loader(out, helper, kind, calls)
                path = root / 'speech_tokenizer' if kind == 'tokenizer' else root
                loader.from_pretrained(str(path), revision=self.q.REVISIONS[0])
                loads = [c for c in calls if not c[0].startswith('attach_')]
                self.assertEqual(len(loads), 2)
                for _, _, kwargs in loads:
                    self.assertIs(kwargs['local_files_only'], True)
                    self.assertEqual(kwargs['revision'], self.q.REVISIONS[0])

    def test_public_loaders_reject_replacement_and_redirect_options(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        with patch.object(helper, 'MODEL_FILES', catalog):
            for kind in ('model', 'tokenizer'):
                for key, value in [('subfolder', 'other'), ('config', object()), ('state_dict', {}),
                                   ('trust_remote_code', True), ('force_download', True),
                                   ('manifest', {}), ('revision', 'main')]:
                    calls = []
                    loader = self.extracted_loader(out, helper, kind, calls)
                    path = root / 'speech_tokenizer' if kind == 'tokenizer' else root
                    options = dict(revision=self.q.REVISIONS[0], **{key: value}) if key != 'revision' else {key: value}
                    with self.subTest(kind=kind, key=key), self.assertRaises(ValueError):
                        loader.from_pretrained(str(path), **options)
                    self.assertEqual(calls, [])

    def test_tokenizer_requires_the_embedded_path_in_a_complete_snapshot(self):
        out, helper = self.runtime_helper()
        root, catalog = self.fixture()
        with patch.object(helper, 'MODEL_FILES', catalog):
            calls = []
            loader = self.extracted_loader(out, helper, 'tokenizer', calls)
            with self.assertRaises(ValueError):
                loader.from_pretrained(str(root), revision=self.q.REVISIONS[0])
            self.assertEqual(calls, [])


WATERMARK_REL = 'qwen_tts/voxshift_watermark.py'
REAL_MODULE = 'perth.perth_net.perth_net_implicit.perth_watermarker'
NAN, INF = float('nan'), float('inf')


class FakeArray:
    """Test-only stand-in for a numpy array: just the attributes the wrapper reads."""

    def __init__(self, ndim=1, size=8, lo=-0.5, hi=0.5, dtype='f'):
        self.ndim, self.size, self._lo, self._hi = ndim, size, lo, hi
        self.dtype = types.SimpleNamespace(kind=dtype)

    def min(self):
        return self._lo

    def max(self):
        return self._hi


class FakeModel:
    def __init__(self, result):
        self.result, self.calls = result, []

    def generate_voice_clone(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def fake_perth(module_name=REAL_MODULE, apply=None, get=None):
    """Test-only double of the ``perth`` package; returns (module, class, call log)."""
    log = []

    class PerthImplicitWatermarker:
        def apply_watermark(self, wav, sample_rate=None):
            log.append(('apply', wav, sample_rate))
            return apply(wav) if apply else FakeArray()

        def get_watermark(self, wav, sample_rate=None, round=True):
            log.append(('get', wav, sample_rate))
            if round is not False:
                raise AssertionError('detector must explicitly request unrounded scores')
            return get(wav) if get else 1.0

    PerthImplicitWatermarker.__module__ = module_name
    module = types.ModuleType('perth')
    module.PerthImplicitWatermarker = PerthImplicitWatermarker
    return module, PerthImplicitWatermarker, log


def boom(_wav):
    raise RuntimeError('test-only failure')


class QwenWatermarkWrapperTests(unittest.TestCase):
    def setUp(self):
        self.q = load_file(MODULE, 'qwen_overlay_wm_test')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'overlay'
        self.q.prepare_overlay(self.out)
        self.path = self.out / WATERMARK_REL
        self.w = load_file(self.path, 'voxshift_watermark_under_test')

    def use(self, module):
        """Inject a fake ``perth`` (or None for 'not installed'); removed after the test."""
        patcher = patch.dict(sys.modules, {'perth': module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_failing(self, result, **perth_kwargs):
        module, cls, log = fake_perth(**perth_kwargs)
        self.use(module)
        model = FakeModel(result)
        with self.assertRaises(self.w.WatermarkError) as caught:
            self.w.generate_voice_clone_watermarked(model, cls(), text='x')
        return caught.exception, log, model

    def test_receipt_records_wrapper_without_claiming_runtime(self):
        receipt = json.loads((self.out / self.q.RECEIPT_NAME).read_text())
        self.assertIs(receipt['watermark_integrated'], False)
        self.assertIs(receipt['qualified_runtime'], False)
        self.assertIs(receipt['watermark_wrapper_included'], True)
        self.assertIs(receipt['watermark_runtime_verified'], False)
        self.assertEqual(receipt['added_files'], ['qwen_tts/voxshift_snapshot.py', WATERMARK_REL])
        self.assertEqual(receipt['files'][WATERMARK_REL], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertNotIn(WATERMARK_REL, receipt['modified_files'])
        self.assertNotIn(WATERMARK_REL, receipt['source_sha256'])
        on_disk = {p.relative_to(self.out).as_posix() for p in self.out.rglob('*') if p.is_file()}
        self.assertEqual(on_disk, set(receipt['files']) | {self.q.RECEIPT_NAME})

    def test_generator_self_checks_cover_wrapper(self):
        for bad, error in [(self.q.WATERMARK_SOURCE + '\n# urllib.request\n', ValueError),
                           (self.q.WATERMARK_SOURCE + '\ndef broken(:\n', SyntaxError)]:
            target = Path(self.temp.name) / 'bad'
            with self.subTest(error=error), patch.object(self.q, 'WATERMARK_SOURCE', bad), self.assertRaises(error):
                self.q.prepare_overlay(target)
            self.assertFalse(target.exists())
        self.assertEqual(self.path.read_text(), self.q.WATERMARK_SOURCE)

    def test_header_marks_file_as_unqualified_voxshift_addition(self):
        head = self.path.read_text().split('\n\n', 1)[0]
        self.assertTrue(all(line.startswith('#') for line in head.splitlines()), head)
        for phrase in ('VoxShift addition', 'not upstream Qwen', 'unqualified'):
            self.assertIn(phrase.lower(), head.lower())

    def test_no_module_level_third_party_imports(self):
        tree = ast.parse(self.path.read_text())
        top, anywhere = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {x.name.split('.')[0] for x in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                names = {(node.module or '').split('.')[0]}
            else:
                continue
            anywhere |= names
            if node in tree.body:
                top |= names
        self.assertEqual(top, {'math'})
        self.assertEqual(anywhere, {'math', 'perth'})

    def test_no_substitute_watermarker_in_module(self):
        source = self.path.read_text()
        tree = ast.parse(source)
        classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        self.assertEqual([c.name for c in classes], ['WatermarkError'])
        self.assertEqual([ast.dump(b) for b in classes[0].bases], [ast.dump(ast.parse('RuntimeError').body[0].value)])
        self.assertFalse([n for n in ast.walk(classes[0]) if isinstance(n, (ast.FunctionDef, ast.Lambda, ast.Assign))])
        self.assertFalse([n for n in ast.walk(tree) if isinstance(n, (ast.Lambda, ast.AsyncFunctionDef))])
        functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertFalse(functions & {'apply_watermark', 'get_watermark'})
        self.assertEqual({n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith('_')},
                         {'load_real_watermarker', 'generate_voice_clone_watermarked'})
        for word in ('Dummy', 'fallback', 'noop', 'no_op', 'except ImportError'):
            self.assertNotIn(word, source)
        # The only uses of the watermark methods are attribute calls on the passed-in object.
        for attr in ('apply_watermark', 'get_watermark'):
            uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == attr]
            self.assertEqual(len(uses), 1)
            self.assertEqual(uses[0].value.id, 'watermarker')
            self.assertEqual(source.count(attr), 1)

    def test_load_real_watermarker_returns_real_class_instance(self):
        for name in (REAL_MODULE,):
            module, cls, _ = fake_perth(module_name=name)
            with self.subTest(name=name), patch.dict(sys.modules, {'perth': module}):
                self.assertIs(type(self.w.load_real_watermarker()), cls)

    def test_load_real_watermarker_fails_closed(self):
        broken, cls, _ = fake_perth()
        cls.__init__ = lambda self: boom(None)
        absent = types.ModuleType('perth')
        none_class = types.ModuleType('perth')
        none_class.PerthImplicitWatermarker = None  # what real perth exposes when its own import fails
        function = types.ModuleType('perth')
        function.PerthImplicitWatermarker = lambda: object()
        cases = {'missing': None, 'no attribute': absent, 'None class': none_class, 'not a class': function,
                 'constructor raises': broken,
                 'other module': fake_perth(module_name='chatterbox.fake')[0],
                 'package root': fake_perth(module_name='perth')[0],
                 'other perth submodule': fake_perth(module_name='perth.unreviewed')[0],
                 'prefix look-alike': fake_perth(module_name='perthx.impl')[0],
                 'tests module': fake_perth(module_name=__name__)[0]}
        for label, module in cases.items():
            with self.subTest(label), patch.dict(sys.modules, {'perth': module}):
                with self.assertRaises(self.w.WatermarkError):
                    self.w.load_real_watermarker()

    def test_happy_path_applies_then_reads_each_item(self):
        originals = [FakeArray(size=10), FakeArray(size=20)]
        marked = [FakeArray(size=11), FakeArray(size=20)]  # length is deliberately not required to match
        raw_scores = iter([0.25, -3.5])  # recorded raw; no threshold is applied
        pairs = dict(zip(map(id, originals), marked))
        module, cls, log = fake_perth(apply=lambda wav: pairs[id(wav)], get=lambda wav: next(raw_scores))
        self.use(module)
        model = FakeModel((list(originals), 24000))
        kwargs = dict(text=['a', 'b'], language='English', voice_clone_prompt='p')
        result = self.w.generate_voice_clone_watermarked(model, self.w.load_real_watermarker(), **kwargs)
        self.assertEqual(model.calls, [kwargs])
        self.assertEqual(len(result), 3)
        out, fs, scores = result
        self.assertEqual([id(x) for x in out], [id(x) for x in marked])
        self.assertFalse({id(x) for x in out} & {id(x) for x in originals})
        self.assertEqual((fs, scores), (24000, [0.25, -3.5]))
        self.assertTrue(all(type(s) is float for s in scores))
        self.assertEqual([(step, id(wav), sr) for step, wav, sr in log],
                         [('apply', id(originals[0]), 24000), ('get', id(marked[0]), 24000),
                          ('apply', id(originals[1]), 24000), ('get', id(marked[1]), 24000)])

    def test_non_real_watermarker_rejected_before_generation(self):
        module, cls, log = fake_perth()
        self.use(module)

        class Subclass(cls):
            pass

        Subclass.__module__ = REAL_MODULE
        lookalike = fake_perth(module_name='tests.lookalike')[1]
        same_name_real_module = fake_perth()[1]  # right name and module string, but not perth's class object
        for label, candidate in [('subclass', Subclass()), ('look-alike', lookalike()),
                                 ('other class object', same_name_real_module()), ('none', None),
                                 ('class not instance', cls), ('object', object())]:
            model = FakeModel(([FakeArray()], 24000))
            with self.subTest(label), self.assertRaises(self.w.WatermarkError):
                self.w.generate_voice_clone_watermarked(model, candidate, text='x')
            self.assertEqual(model.calls, [])
        self.assertEqual(log, [])

    def test_unusable_perth_rejected_before_generation(self):
        wrong_module, wrong_cls, _ = fake_perth(module_name='tests.lookalike')
        for label, module, watermarker in [('missing', None, fake_perth()[1]()), ('wrong module', wrong_module, wrong_cls())]:
            model = FakeModel(([FakeArray()], 24000))
            with self.subTest(label), patch.dict(sys.modules, {'perth': module}):
                with self.assertRaises(self.w.WatermarkError):
                    self.w.generate_voice_clone_watermarked(model, watermarker, text='x')
            self.assertEqual(model.calls, [])

    def test_apply_failures_raise_and_skip_detection(self):
        cases = {'raises': boom, 'none': lambda w: None, 'empty': lambda w: FakeArray(size=0),
                 '2-D': lambda w: FakeArray(ndim=2), '0-D': lambda w: FakeArray(ndim=0, size=1),
                 'nan': lambda w: FakeArray(lo=NAN, hi=NAN), '+inf': lambda w: FakeArray(hi=INF),
                 '-inf': lambda w: FakeArray(lo=-INF), 'list': lambda w: [0.0, 0.1],
                 'silent': lambda w: FakeArray(lo=0.0, hi=0.0),
                 'object dtype': lambda w: FakeArray(dtype='O'),
                 'bool ndim': lambda w: FakeArray(ndim=True), 'float size': lambda w: FakeArray(size=8.0)}
        for label, apply in cases.items():
            with self.subTest(label):
                _, log, model = self.run_failing(([FakeArray()], 24000), apply=apply)
                self.assertEqual([step for step, _, _ in log], ['apply'])
                self.assertEqual(len(model.calls), 1)

    def test_detection_failures_raise(self):
        cases = {'raises': boom, 'nan': lambda w: NAN, 'inf': lambda w: INF, '-inf': lambda w: -INF,
                 'none': lambda w: None, 'string': lambda w: '1.0', 'bytes': lambda w: b'1', 'bool': lambda w: True,
                 'list': lambda w: [1.0], 'object': lambda w: object()}
        for label, get in cases.items():
            with self.subTest(label):
                _, log, _ = self.run_failing(([FakeArray()], 24000), get=get)
                self.assertEqual([step for step, _, _ in log], ['apply', 'get'])

    def test_bad_generation_results_raise_before_any_watermark_call(self):
        wav = FakeArray()
        cases = {'empty list': ([], 24000), 'none list': (None, 24000), 'tuple not list': ((wav,), 24000),
                 'bare array': (wav, 24000), 'none': None, 'list not pair': [wav], 'triple': ([wav], 24000, 1),
                 'fs 0': ([wav], 0), 'fs negative': ([wav], -24000), 'fs float': ([wav], 24000.0),
                 'fs bool': ([wav], True), 'fs none': ([wav], None), 'fs string': ([wav], '24000'),
                 'item 2-D': ([FakeArray(ndim=2)], 24000), 'item empty': ([FakeArray(size=0)], 24000),
                 'item none': ([None], 24000)}
        cases.update({label: ([wav], 24000) for label, wav in {
            'item nan': FakeArray(lo=NAN), 'item inf': FakeArray(hi=INF),
            'item silent': FakeArray(lo=0.0, hi=0.0),
            'item integer': FakeArray(dtype='i'), 'item bool': FakeArray(dtype='b'),
            'item complex': FakeArray(dtype='c'), 'item object': FakeArray(dtype='O'),
        }.items()})
        for label, result in cases.items():
            with self.subTest(label):
                _, log, _ = self.run_failing(result)
                self.assertEqual(log, [])

    def test_later_item_failure_does_not_attach_output_arrays_to_wrapper_error(self):
        originals = [FakeArray(), FakeArray(), FakeArray()]
        first_marked = FakeArray()
        calls = []

        def apply(wav):
            calls.append(wav)
            if len(calls) == 2:
                raise RuntimeError('test-only failure')
            return first_marked

        error, log, _ = self.run_failing((originals, 24000), apply=apply)
        self.assertEqual(len(calls), 2)  # stopped at the failing item
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        self.assertTrue(all(isinstance(a, str) for a in error.args), error.args)
        audio = {id(x) for x in originals + [first_marked]}
        held = [vars(error)]
        tb = error.__traceback__
        while tb is not None:
            held.append(tb.tb_frame.f_locals)
            tb = tb.tb_next
        for namespace in held:
            for value in namespace.values():
                members = value if isinstance(value, (list, tuple)) else [value]
                self.assertFalse(audio & {id(m) for m in members}, namespace.keys())

    def test_generation_error_propagates_and_no_watermark_call(self):
        module, cls, log = fake_perth()
        self.use(module)
        failure = MemoryError('test-only generation failure')
        with self.assertRaises(MemoryError) as caught:
            self.w.generate_voice_clone_watermarked(FakeModel(failure), cls(), text='x')
        self.assertIs(caught.exception, failure)
        self.assertEqual(log, [])


if __name__ == '__main__':
    unittest.main()

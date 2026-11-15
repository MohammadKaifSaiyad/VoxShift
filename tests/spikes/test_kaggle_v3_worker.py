"""Synthetic guard/integrity tests for the D-96 V3 worker; no Torch import and no model code runs.

Every stand-in for Torch, Chatterbox, soundfile or Perth below is a test double that lives only here.
"""
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
import types
import unicodedata
import unittest
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'scripts/spikes/kaggle_v3_trial/worker.py'
RUNTIME_PROFILE = ROOT / 'docs/proposals/2026-11-07-eager-tts-trial.json'
UPSTREAM = ROOT / 'scripts/spikes/tts_qualification/upstream/chatterbox'
TURKISH = '3bbaae835ba086d154f65d23a2dea029cfe21606ab97b32b3c4dfb7f8ab511f9'
T3 = 't3_mtl23ls_v3.safetensors'
VOCAB = 'grapheme_mtl_merged_expanded_v1.json'
WAVS = ['en_line_000.wav', 'en_line_001.wav', 'en_line_002.wav',
        'tr_line_000.wav', 'tr_line_001.wav', 'tr_line_002.wav']


def git_blob(raw):
    return hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()


class FakeAudio:
    """Enough of a 1-D float array for the worker's checks."""
    def __init__(self, samples): self.samples = list(samples)
    def reshape(self, *_): return self
    def __len__(self): return len(self.samples)
    def __abs__(self): return FakeAudio(abs(x) for x in self.samples)
    def max(self): return max(self.samples)


class FakeWave:
    def __init__(self, samples, finite=True):
        self.audio = FakeAudio(samples); self.finite = finite
        self.ndim = 2; self.shape = (1, len(self.audio))
    def numel(self): return len(self.audio)
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.audio


class FakeTokens:
    def __init__(self, ids): self.ids = ids
    def reshape(self, *_): return self
    def tolist(self): return list(self.ids)


class FakeTorch:
    def __init__(self):
        self.seeds = []
        self.cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                          max_memory_allocated=lambda: 4096)
    def manual_seed(self, seed): self.seeds.append(seed)
    def inference_mode(self): return contextlib.nullcontext()
    def isfinite(self, wav):
        return types.SimpleNamespace(all=lambda: types.SimpleNamespace(item=lambda: wav.finite))


class FakePerth(types.ModuleType):
    def __init__(self, scores):
        super().__init__('perth')
        class PerthImplicitWatermarker:
            def get_watermark(inner, audio, sample_rate):
                value = scores.pop(0)
                if isinstance(value, Exception): raise value
                return value
        PerthImplicitWatermarker.__module__ = 'perth.perth_net.perth_net_implicit.perth_watermarker'
        self.PerthImplicitWatermarker = PerthImplicitWatermarker


def fake_soundfile():
    module = types.ModuleType('soundfile')
    def write(target, audio, rate, subtype):
        assert subtype == 'PCM_16'
        with wave.open(str(target), 'wb') as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
            out.writeframes(b'\x01\x00' * len(audio))
    module.write = write
    return module


class V3WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('v3_worker', PATH)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)
        cls.base = json.loads(RUNTIME_PROFILE.read_text())
        cls.base_sha = hashlib.sha256(RUNTIME_PROFILE.read_bytes()).hexdigest()
        cls.profile = json.loads((ROOT/'docs/proposals/2026-11-15-v3-offline-trial.json').read_text())
        cls.profile['fixture']['turkish']['text_set_sha256'] = TURKISH

    def code(self, call, *args, **kwargs):
        with self.assertRaises(self.m.WorkerError) as caught: call(*args, **kwargs)
        return str(caught.exception)

    # --- guards carried over from D-95 ------------------------------------
    def test_network_attempt_is_counted_and_restored(self):
        original = socket.getaddrinfo
        with self.m.offline_guard() as state:
            with self.assertRaisesRegex(self.m.WorkerError, '^hidden_network_attempt$'):
                socket.getaddrinfo('private-dialogue-not-logged', 443)
            self.assertEqual(state['blocked_calls'], 1)
            self.assertEqual(self.m.os.environ['HF_HUB_OFFLINE'], '1')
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
            with mock.patch.dict(sys.modules, {}, clear=False), mock.patch.object(sys, 'path', [str(root)] + sys.path), \
                    mock.patch.object(sys, 'dont_write_bytecode', True):
                for name in list(sys.modules):
                    if name == 'torch' or name.startswith('torch.'): del sys.modules[name]
                with self.m.eager_guard() as state:
                    module = __import__('torch.compiler', fromlist=['compile'])
                    with self.assertRaises(self.m.WorkerError): module.compile()
                    self.assertEqual(state['compiler_attempts'], 1)
                self.assertEqual(module.compile(), 42)

    # --- hub / Cangjie / pkuseg guard --------------------------------------
    def test_hub_and_cangjie_entries_are_refused_counted_and_restored(self):
        hub = types.ModuleType('fixture_hub'); tokenizer = types.ModuleType('fixture_tokenizer')
        download = lambda *a, **k: 'must not run'
        class ChineseCangjieConverter: pass
        hub.hf_hub_download = hub.snapshot_download = tokenizer.hf_hub_download = download
        tokenizer.ChineseCangjieConverter = ChineseCangjieConverter
        with self.m.call_guard() as (state, protect):
            protect(hub, ('hf_hub_download', 'snapshot_download'), 'hub_calls', 'hub_call_attempt')
            protect(tokenizer, ('hf_hub_download',), 'hub_calls', 'hub_call_attempt')
            protect(tokenizer, ('ChineseCangjieConverter',), 'cangjie_calls', 'cangjie_call_attempt')
            self.assertEqual(state, {'hub_calls': 0, 'cangjie_calls': 0, 'pkuseg_imports': 0})
            self.assertEqual(self.code(hub.snapshot_download, repo_id='private/repo'), 'hub_call_attempt')
            self.assertEqual(self.code(tokenizer.hf_hub_download, 'x', filename='Cangjie5_TC.json'), 'hub_call_attempt')
            self.assertEqual(self.code(tokenizer.ChineseCangjieConverter, Path('/model')), 'cangjie_call_attempt')
            self.assertEqual(state, {'hub_calls': 2, 'cangjie_calls': 1, 'pkuseg_imports': 0})
            self.assertEqual(self.code(protect, hub, ('absent_entry',), 'hub_calls', 'hub_call_attempt'),
                             'guard_target_missing')
        self.assertIs(hub.hf_hub_download, download); self.assertIs(hub.snapshot_download, download)
        self.assertIs(tokenizer.ChineseCangjieConverter, ChineseCangjieConverter)

    def test_pkuseg_import_attempt_is_refused_and_counted(self):
        original = __import__; original_module = importlib.import_module
        with self.m.call_guard() as (state, _protect):
            for attempt in (lambda: __import__('spacy_pkuseg'), lambda: __import__('pkuseg.models'),
                            lambda: importlib.import_module('spacy_pkuseg')):
                self.assertEqual(self.code(attempt), 'pkuseg_call_attempt')
            self.assertEqual(state['pkuseg_imports'], 3)
            self.assertIs(__import__('json'), json)       # unrelated imports are untouched
            self.assertEqual(state['pkuseg_imports'], 3)
        self.assertIs(__builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__, original)
        self.assertIs(importlib.import_module, original_module)

    def test_guards_stack_and_unwind_cleanly(self):
        original = __import__
        with self.m.offline_guard(), self.m.eager_guard() as compiler, self.m.call_guard() as (state, _):
            with self.assertRaises(ModuleNotFoundError): __import__('triton')
            self.assertEqual(self.code(__import__, 'spacy_pkuseg'), 'pkuseg_call_attempt')
            self.assertEqual((compiler['triton_absence_checks'], state['pkuseg_imports']), (1, 1))
        self.assertIs(__builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__, original)

    # --- source identity and the single overlay difference ------------------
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

    def test_overlay_is_the_only_accepted_source_difference(self):
        manifest=json.loads((ROOT/'scripts/spikes/kaggle_eager_trial/source-manifest.json').read_text())
        spec=self.profile['runtime']['tokenizer_overlay']
        expected=self.m.overlay_manifest(manifest,spec)
        changed={name for name in manifest if manifest[name]!=expected[name]}
        self.assertEqual(changed,{'models/tokenizers/tokenizer.py'})
        self.assertEqual(set(expected),set(manifest));self.assertEqual(len(expected),50)
        self.assertEqual(expected['models/tokenizers/tokenizer.py'],spec['overlay_sha256'])
        self.assertEqual(manifest['models/tokenizers/tokenizer.py'],spec['required_installed_sha256_before_replacement'])
        self.assertEqual(manifest['mtl_tts.py'],hashlib.sha256((UPSTREAM/'mtl_tts.py.txt').read_bytes()).hexdigest())
        for mutate in (lambda m,s: m.update({'models/tokenizers/tokenizer.py':'0'*64}),
                       lambda m,s: m.pop('models/tokenizers/tokenizer.py'),
                       lambda m,s: s.update(installed_target='chatterbox/mtl_tts.py'),
                       lambda m,s: s.update(overlay_sha256='bad')):
            m,s=dict(manifest),dict(spec);mutate(m,s)
            self.assertEqual(self.code(self.m.overlay_manifest,m,s),'tokenizer_overlay_invalid')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'models/tokenizers').mkdir(parents=True)
            small={'models/tokenizers/tokenizer.py':hashlib.sha256(b'upstream').hexdigest(),
                   'mtl_tts.py':hashlib.sha256(b'loader').hexdigest()}
            small_spec={'installed_target':'chatterbox/models/tokenizers/tokenizer.py',
                        'required_installed_sha256_before_replacement':small['models/tokenizers/tokenizer.py'],
                        'overlay_sha256':hashlib.sha256(b'overlay').hexdigest()}
            wanted=self.m.overlay_manifest(small,small_spec)
            (root/'mtl_tts.py').write_bytes(b'loader');(root/'models/tokenizers/tokenizer.py').write_bytes(b'overlay')
            self.assertEqual(self.m.verify_source(root,wanted),wanted)
            (root/'models/tokenizers/tokenizer.py').write_bytes(b'upstream')    # no fallback to the unpatched file
            self.assertEqual(self.code(self.m.verify_source,root,wanted),'source_hash_mismatch')
            (root/'models/tokenizers/tokenizer.py').write_bytes(b'overlay');(root/'mtl_tts.py').write_bytes(b'other')
            self.assertEqual(self.code(self.m.verify_source,root,wanted),'source_hash_mismatch')

    def test_tokenizer_reference_check_on_real_overlay_and_upstream_without_executing_them(self):
        spec=importlib.util.spec_from_file_location('v3_overlay_generator',ROOT/'scripts/spikes/tts_qualification/v3_overlay.py')
        generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
        self.assertEqual(self.m.FORBIDDEN_TOKENIZER_NAMES,generator.FORBIDDEN_NAMES|{'cangjie_converter'})
        with tempfile.TemporaryDirectory() as tmp:
            overlay=generator.prepare_overlay(UPSTREAM,Path(tmp)/'overlay').read_text()
        self.assertEqual(hashlib.sha256(overlay.encode()).hexdigest(),self.profile['runtime']['tokenizer_overlay']['overlay_sha256'])
        def class_code(text):
            module=compile(text,'tokenizer.py','exec',dont_inherit=True)
            return next(c for c in module.co_consts if isinstance(c,types.CodeType) and c.co_name=='MTLTokenizer')
        self.assertEqual(self.m.code_references(class_code(overlay)),[])
        upstream=self.m.code_references(class_code((UPSTREAM/'tokenizer.py.txt').read_text()))
        for name in ('ChineseCangjieConverter','cangjie_converter','hiragana_normalize'):
            self.assertIn(name,upstream)

    def test_tokenizer_reference_check_on_classes(self):
        class Clean:
            def __init__(self, path): self.tokenizer = path
            def encode(self, text, language_id=None): return [len(text)]
        class Unpatched:
            def __init__(self, path): self.cangjie_converter = ChineseCangjieConverter(path)   # noqa: F821
        class Nested:
            def __init__(self, path): pass
            def encode(self, text):
                def inner(): return hf_hub_download('repo')     # noqa: F821
                return inner
            @staticmethod
            def helper(text): return add_russian_stress(text)   # noqa: F821
        self.assertEqual(self.m.tokenizer_references(Clean),[])
        self.assertEqual(self.m.tokenizer_references(Unpatched),['ChineseCangjieConverter','cangjie_converter'])
        self.assertEqual(self.m.tokenizer_references(Nested),['add_russian_stress','hf_hub_download'])
        self.assertEqual(self.code(self.m.tokenizer_references,type('Empty',(),{})),'tokenizer_overlay_invalid')

    def test_probe_tokenizer_check_requires_the_overlay_file_and_the_v3_selector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'models/tokenizers').mkdir(parents=True)
            origin=root/'models/tokenizers/tokenizer.py';origin.write_text('# overlay fixture\n')
            def build(cls=None,selector=T3,origin=origin,resolver=True,share=True):
                class MTLTokenizer:
                    def __init__(inner,path):inner.tokenizer=path
                cls=cls or MTLTokenizer
                tokenizer=types.ModuleType('tokenizer');tokenizer.MTLTokenizer=cls;tokenizer.__file__=str(origin)
                module=types.ModuleType('mtl_tts');module.MTLTokenizer=cls if share else type('Other',(),{})
                module.MULTILINGUAL_T3_MODELS={'v3':selector}
                if resolver:module._resolve_multilingual_t3_model=lambda name:module.MULTILINGUAL_T3_MODELS[name]
                return module,tokenizer,root,{'tokenizer_overlay':{'overlay_active':False}}
            args=build();self.m.check_tokenizer(*args)
            self.assertEqual(args[3]['tokenizer_overlay'],{'overlay_active':True,'converter_references':[]})
            self.assertEqual(args[3]['t3_selector_file'],T3)
            class Unpatched:
                def __init__(inner,path):inner.cangjie_converter=ChineseCangjieConverter(path)   # noqa: F821
            args=build(cls=Unpatched)
            self.assertEqual(self.code(self.m.check_tokenizer,*args),'tokenizer_reference_present')
            self.assertEqual(args[3]['tokenizer_overlay'],{'overlay_active':False,
                'converter_references':['ChineseCangjieConverter','cangjie_converter']})
            other=root/'elsewhere.py';other.write_text('')
            self.assertEqual(self.code(self.m.check_tokenizer,*build(origin=other)),'tokenizer_overlay_invalid')
            self.assertEqual(self.code(self.m.check_tokenizer,*build(share=False)),'tokenizer_overlay_invalid')
            self.assertEqual(self.code(self.m.check_tokenizer,*build(selector='t3_mtl23ls_v2.safetensors')),'model_selector_mismatch')
            self.assertEqual(self.code(self.m.check_tokenizer,*build(resolver=False)),'model_selector_mismatch')

    def test_guard_targets_exist_in_the_pinned_sources(self):
        loader=(UPSTREAM/'mtl_tts.py.txt').read_text();tokenizer=(UPSTREAM/'tokenizer.py.txt').read_text()
        for needle in ('from safetensors.torch import load_file as load_safetensors',
                       't3_state = load_safetensors(ckpt_dir / t3_model)','from huggingface_hub import snapshot_download',
                       '"v3": "t3_mtl23ls_v3.safetensors"','def _resolve_multilingual_t3_model(',
                       'from .models.tokenizers import MTLTokenizer','def punc_norm(','audio_prompt_path=None',
                       'str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json")','ckpt_dir / "s3gen.pt"',
                       'ckpt_dir / "ve.pt"','ckpt_dir / "conds.pt"','t3_model: str | None = None'):
            self.assertIn(needle,loader,needle)
        self.assertEqual(loader.count('load_safetensors('),1)       # the only safetensors load is the T3 file
        self.assertNotIn('s3gen_v3',loader)
        for needle in ('from huggingface_hub import hf_hub_download','class ChineseCangjieConverter:',
                       'from spacy_pkuseg import pkuseg','def text_to_tokens(self, text: str, language_id: str = None'):
            self.assertIn(needle,tokenizer,needle)
        source=PATH.read_text()
        for needle in ("from_local(model_dir,device='cuda',t3_model='v3')","model.generate(text,language_id=language)",
                       "import chatterbox.mtl_tts as module"):
            self.assertIn(needle,source,needle)
        for forbidden in ('from_pretrained','snapshot_download(','audio_prompt_path=str','tts_turbo','nano=True','pip install'):
            self.assertNotIn(forbidden,source,forbidden)

    # --- model file gates ----------------------------------------------------
    def test_model_records_follow_the_profile_gate(self):
        records=self.m.model_records(self.profile)
        self.assertEqual(set(records),{'conds.pt',VOCAB,'s3gen.pt',T3,'ve.pt'})
        self.assertEqual(records[VOCAB],{'bytes':69989,'git_blob_sha1':'d27fb3f2fd38ca39b7bbfbf83a13b3c617e551df'})
        self.assertEqual(records[T3],{'bytes':2143989928,'sha256':'5abca8321ede76f8e61f1cc0d19aea6c946b28871017ce8726f8a69203f05953'})
        self.assertEqual(sum(r['bytes'] for r in records.values()),3207031761)
        for name in ('Cangjie5_TC.json','s3gen_v3.safetensors','t3_mtl23ls_v2.safetensors'):
            profile=copy.deepcopy(self.profile)
            profile['model']['files'].append({'path':name,'bytes':1,'git_blob_sha1':'a'*40,'upstream_lfs_sha256':'b'*64})
            self.assertEqual(self.code(self.m.model_records,profile),'model_manifest_invalid')
        profile=copy.deepcopy(self.profile);profile['model']['files'][0]['upstream_lfs_sha256']=None
        self.assertEqual(self.code(self.m.model_records,profile),'model_manifest_invalid')

    def test_model_hash_size_and_git_blob_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'weight.bin').write_bytes(b'fixture');vocab=b'{"vocab":1}';(root/'vocab.json').write_bytes(vocab)
            files={'weight.bin':{'sha256':hashlib.sha256(b'fixture').hexdigest(),'bytes':7},
                   'vocab.json':{'git_blob_sha1':git_blob(vocab),'bytes':len(vocab)}}
            verified=self.m.verify_model(root,files)
            self.assertEqual(verified['weight.bin'],{'bytes':7,'sha256':files['weight.bin']['sha256'],'identity':'sha256'})
            self.assertEqual(verified['vocab.json'],{'bytes':len(vocab),'sha256':hashlib.sha256(vocab).hexdigest(),
                'git_blob_sha1':git_blob(vocab),'identity':'size_and_git_blob_sha1','sha256_recorded_not_pinned':True})
            (root/'vocab.json').write_bytes(b'{"vocab":2}')
            self.assertEqual(self.code(self.m.verify_model,root,files),'model_hash_mismatch')
            (root/'vocab.json').write_bytes(vocab);(root/'weight.bin').write_bytes(b'altered')
            self.assertEqual(self.code(self.m.verify_model,root,files),'model_hash_mismatch')
            (root/'weight.bin').write_bytes(b'fixture');(root/'Cangjie5_TC.json').write_text('{}')
            self.assertEqual(self.code(self.m.verify_model,root,files),'model_file_set_mismatch')
            (root/'Cangjie5_TC.json').unlink()
            bad=dict(files);bad['../bad']={'sha256':'0'*64,'bytes':1}
            self.assertEqual(self.code(self.m.verify_model,root,bad),'model_manifest_invalid')
            both=dict(files);both['vocab.json']={'git_blob_sha1':git_blob(vocab),'sha256':'0'*64,'bytes':len(vocab)}
            self.assertEqual(self.code(self.m.verify_model,root,both),'model_manifest_invalid')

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

    # --- fixture and owner scope ---------------------------------------------
    def test_fixture_languages_seeds_and_hashes(self):
        plan=self.m.FIXTURE
        self.assertEqual([(lang,seeds) for lang,seeds,_ in plan],[('en',(1001,1002,1003)),('tr',(2001,2002,2003))])
        texts={lang:lines for lang,_,lines in plan}
        self.assertEqual(self.m.text_set_sha256(texts['en']),self.profile['fixture']['english']['text_set_sha256'])
        self.assertEqual(self.m.text_set_sha256(texts['tr']),TURKISH)
        self.assertEqual(self.m.text_set_sha256(texts['tr']),hashlib.sha256('\n'.join(texts['tr']).encode('utf-8')).hexdigest())
        self.assertEqual(hashlib.sha256(self.m.WARMUP.encode()).hexdigest(),self.base['fixture']['warmup_text_sha256'])
        smoke=(ROOT/'scripts/spikes/kaggle_smoke/run_smoke.py').read_text()
        for line in texts['en']+(self.m.WARMUP,):self.assertIn(line,smoke)
        for line in texts['tr']:
            self.assertEqual(len(texts['tr']),3)
            self.assertTrue(unicodedata.is_normalized('NFC',line))
            self.assertTrue(any(ord(c)>127 for c in line))
        self.assertEqual(self.m.clip_plan(),[('warmup','en',None,1000)]+[('en','en',i,1001+i) for i in range(3)]
                         +[('tr','tr',i,2001+i) for i in range(3)])

    def test_fixture_and_owner_scope_pins(self):
        self.m.validate_profile(self.profile,self.base,self.base_sha)
        cases=[(lambda p,b:p.update(owner_approved=False),'owner_profile_invalid'),
               (lambda p,b:p.update(owner_decision='D-95'),'owner_profile_invalid'),
               (lambda p,b:b.update(owner_decision='D-96'),'owner_profile_invalid'),
               (lambda p,b:p['model'].update(revision='a'*40),'owner_profile_invalid'),
               (lambda p,b:p['model'].update(loader='ChatterboxMultilingualTTS.from_pretrained'),'owner_profile_invalid'),
               (lambda p,b:p['fixture'].update(cloning=True),'owner_profile_invalid'),
               (lambda p,b:p['runtime']['tokenizer_overlay'].update(languages=['en']),'owner_profile_invalid'),
               (lambda p,b:p['fixture']['turkish'].update(text_set_sha256=None),'fixture_identity_mismatch'),
               (lambda p,b:p['fixture']['turkish'].update(text_set_sha256='0'*64),'fixture_identity_mismatch'),
               (lambda p,b:p['fixture']['english'].update(text_set_sha256='0'*64),'fixture_identity_mismatch'),
               (lambda p,b:p['fixture']['turkish'].update(measured_seeds=[2001,2002]),'fixture_identity_mismatch'),
               (lambda p,b:p['fixture'].update(warmup_seed=7),'fixture_identity_mismatch'),
               (lambda p,b:p['fixture'].update(watermark_baseline=[1.0]),'fixture_identity_mismatch'),
               (lambda p,b:b['fixture'].update(warmup_text_sha256='0'*64),'fixture_identity_mismatch')]
        for mutate,expected in cases:
            p,b=copy.deepcopy(self.profile),copy.deepcopy(self.base);mutate(p,b)
            self.assertEqual(self.code(self.m.validate_profile,p,b,self.base_sha),expected)
        self.assertEqual(self.code(self.m.validate_profile,self.profile,self.base,'0'*64),'owner_profile_invalid')

    # --- measurements ---------------------------------------------------------
    def test_watermark_is_recorded_without_inventing_a_baseline(self):
        row={};self.m.record_watermark(row,1.0)
        self.assertEqual(row['watermark'],{'status':'finite_recorded','raw_score':1.0,'equals_one':True,
            'baseline_available':False,'production_threshold_established':False})
        for score in (0.0,0.37,0.999999):
            row={};self.m.record_watermark(row,score)      # not a failure: there is no V3 baseline
            self.assertEqual(row['watermark']['status'],'finite_recorded')
            self.assertEqual(row['watermark']['raw_score'],score);self.assertIs(row['watermark']['equals_one'],False)
        for score in (float('nan'),float('inf'),-float('inf')):
            row={}
            self.assertEqual(self.code(self.m.record_watermark,row,score),'watermark_nonfinite')
            self.assertEqual(row['watermark'],{'status':'nonfinite'})
        self.assertNotIn('watermark_baseline_mismatch',self.m.ERRORS)

    def test_token_sequence_digest_reports_only_count_and_hash(self):
        digest=self.m.token_digest([5,17,255,2])
        self.assertEqual(digest,{'token_count':4,'token_ids_sha256':hashlib.sha256(b'5,17,255,2').hexdigest()})
        self.assertNotEqual(digest,self.m.token_digest([5,17,2,255]))
        for bad in ([],[1.5],[True],[-1],['7'],list(range(5000))):
            self.assertEqual(self.code(self.m.token_digest,bad),'token_sequence_invalid')

    def test_safetensors_recorder_proves_the_selected_t3_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'model';root.mkdir();other=Path(tmp)/'other';other.mkdir();loads=[]
            load=self.m.record_loads(lambda path,*a,**k:{'loaded':Path(path).name},root,loads)
            self.assertEqual(load(root/T3),{'loaded':T3});self.assertEqual(loads,[T3])
            self.assertEqual(self.code(load,root/T3),'model_selector_mismatch')         # a second load is not expected
            for path in (root/'t3_mtl23ls_v2.safetensors',other/T3,root/'s3gen_v3.safetensors',str(root/'nested'/T3)):
                loads=[];load=self.m.record_loads(lambda *a,**k:self.fail('wrong weights reached the loader'),root,loads)
                self.assertEqual(self.code(load,path),'model_selector_mismatch')
                self.assertNotEqual(loads,[T3])

    # --- whole inference path against test doubles -----------------------------
    def harness(self, tmp, scores=None, loader=None, selector=None, tokenizer_extra=None, finite=True, silent=False):
        m=self.m;model_dir=Path(tmp)/'model';model_dir.mkdir();output=Path(tmp)/'out';output.mkdir()
        vocab=b'{"synthetic":"vocab"}';profile=copy.deepcopy(self.profile)
        for item in profile['model']['files']:
            raw=vocab if item['path']==VOCAB else item['path'].encode()
            (model_dir/item['path']).write_bytes(raw);item['bytes']=len(raw)
            if item['upstream_lfs_sha256'] is None:item['git_blob_sha1']=git_blob(raw)
            else:item['upstream_lfs_sha256']=hashlib.sha256(raw).hexdigest()
        calls={'generate':[],'from_local':[],'tokens':[]}
        torch=FakeTorch();perth=FakePerth(list(scores if scores is not None else [1.0,0.5,1.0,0.25,1.0,1.0]))
        tokenizer_module=types.ModuleType('chatterbox.models.tokenizers.tokenizer')
        class MTLTokenizer:
            def __init__(inner,path):inner.path=path
            def text_to_tokens(inner,text,language_id=None):
                calls['tokens'].append((text,language_id))
                return FakeTokens([len(text),len(language_id),sum(map(ord,text))%997])
        tokenizer_module.MTLTokenizer=MTLTokenizer
        module=types.ModuleType('chatterbox.mtl_tts')
        module.MULTILINGUAL_T3_MODELS={'v2':'t3_mtl23ls_v2.safetensors','v3':selector or T3}
        module.load_safetensors=lambda path:{'weights':Path(path).name}
        module.punc_norm=lambda text:text.strip()
        class Model:
            sr=24000
            def __init__(inner):
                inner.conds=object();inner.watermarker=perth.PerthImplicitWatermarker()
                inner.tokenizer=MTLTokenizer(str(model_dir/VOCAB))
                for key,value in (tokenizer_extra or {}).items():setattr(inner.tokenizer,key,value)
            def prepare_conditionals(inner,path,exaggeration=0.5):raise AssertionError('cloning path reached')
            def generate(inner,text,language_id,audio_prompt_path=None,exaggeration=0.5,cfg_weight=0.5,
                         temperature=0.8,repetition_penalty=1.2,min_p=0.05,top_p=1.0):
                calls['generate'].append((text,language_id,audio_prompt_path,torch.seeds[-1]))
                return FakeWave([0.0 if silent else 0.25]*(2400+len(calls['generate'])),finite=finite)
        class ChatterboxMultilingualTTS:
            @classmethod
            def from_local(cls,ckpt_dir,device,t3_model=None):
                calls['from_local'].append((Path(ckpt_dir),device,t3_model))
                (loader or (lambda d:module.load_safetensors(d/module.MULTILINGUAL_T3_MODELS[t3_model])))(Path(ckpt_dir))
                return Model()
        module.ChatterboxMultilingualTTS=ChatterboxMultilingualTTS
        result={'lines':[]}
        def run():
            with mock.patch.dict(sys.modules,{'soundfile':fake_soundfile(),'perth':perth}):
                m.infer(torch,module,tokenizer_module,model_dir,output,profile,result)
            return result
        return run,calls,torch,output,result,module

    def test_inference_uses_v3_selector_built_in_voice_and_fixed_tr_en_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,torch,output,result,module=self.harness(tmp);original=module.load_safetensors
            run()
            self.assertEqual(calls['from_local'],[(Path(tmp)/'model','cuda','v3')])
            self.assertEqual(result['loaded_t3_file'],T3);self.assertEqual(result['t3_selector'],'v3')
            self.assertEqual(result['safetensors_loads'],[T3])
            self.assertIs(module.load_safetensors,original)
            texts={lang:lines for lang,_,lines in self.m.FIXTURE}
            expected=[(self.m.WARMUP,'en',None,1000)]+[(t,'en',None,1001+i) for i,t in enumerate(texts['en'])] \
                     +[(t,'tr',None,2001+i) for i,t in enumerate(texts['tr'])]
            self.assertEqual(calls['generate'],expected)
            self.assertEqual(torch.seeds,[1000,1001,1002,1003,2001,2002,2003])
            self.assertEqual([(l,) for _,l in calls['tokens']],[('en',)]*4+[('tr',)]*3)
            self.assertEqual(result['voice'],'built-in conds.pt');self.assertIs(result['reference_audio_used'],False)
            self.assertIsNone(result['generation_defaults']['audio_prompt_path'])
            self.assertEqual(result['generation_defaults']['temperature'],0.8)
            self.assertEqual(result['effective_settings'],{'device':'cuda','t3_model':'v3','language_ids':['en','tr'],
                'audio_prompt_path':None,'overrides':{}})
            lines=result['lines']
            self.assertEqual([(r['language'],r['index'],r['seed']) for r in lines],
                             [('en',0,1001),('en',1,1002),('en',2,1003),('tr',0,2001),('tr',1,2002),('tr',2,2003)])
            self.assertEqual([r['file']['name'] for r in lines],WAVS)
            self.assertEqual(sorted(p.name for p in output.iterdir()),WAVS)        # exactly six; no warmup audio kept
            self.assertEqual(result['warmup_excluded']['seed'],1000);self.assertNotIn('file',result['warmup_excluded'])
            for row in lines:
                self.assertEqual(row['label'],'AI-generated TTS test')
                self.assertEqual(row['file']['sha256'],hashlib.sha256((output/row['file']['name']).read_bytes()).hexdigest())
                self.assertEqual((row['file']['channels'],row['file']['sample_rate'],row['file']['subtype']),(1,24000,'PCM_16'))
                self.assertEqual(row['token_count'],3);self.assertRegex(row['token_ids_sha256'],'^[0-9a-f]{64}$')
                for key in ('audio_s','generation_s','rtf'):self.assertTrue(math.isfinite(row[key]) and row[key]>0)
            self.assertEqual(len({r['token_ids_sha256'] for r in lines}),6)
            self.assertEqual([r['watermark']['raw_score'] for r in lines],[1.0,0.5,1.0,0.25,1.0,1.0])
            self.assertEqual([r['watermark']['equals_one'] for r in lines],[True,False,True,False,True,True])
            self.assertTrue(all(r['watermark']['status']=='finite_recorded' for r in lines))
            self.assertEqual(result['watermark_summary'],{'baseline_available':False,'measured':6,'equal_to_one':4,
                'acceptance':'open_for_owner_review'})
            self.assertEqual(set(result['languages']),{'en','tr'})
            for lang in ('en','tr'):
                stats=result['languages'][lang];rows=[r for r in lines if r['language']==lang]
                self.assertEqual(stats['lines'],3)
                self.assertAlmostEqual(stats['generation_s'],sum(r['generation_s'] for r in rows))
                self.assertAlmostEqual(stats['audio_s'],sum(r['audio_s'] for r in rows))
            self.assertGreater(result['load_s'],0)
            self.assertEqual(result['model_files'][VOCAB]['identity'],'size_and_git_blob_sha1')
            self.assertEqual(result['watermarker_class'].split('.')[0],'perth')

    def test_no_fixture_text_reaches_any_result_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,_,_,output,result,_=self.harness(tmp);run()
            raw=json.dumps(result,ensure_ascii=False,allow_nan=False)
            raw+=json.dumps(result,ensure_ascii=True)
            for _,_,lines in self.m.FIXTURE:
                for line in lines+(self.m.WARMUP,):
                    self.assertNotIn(line,raw);self.assertNotIn(json.dumps(line)[1:-1],raw)
                    for word in line.rstrip('.').replace(',','').split():
                        if len(word)>4:self.assertNotIn(word,raw,word)
            def strings(value):
                if isinstance(value,dict):
                    for k,v in value.items():yield k;yield from strings(v)
                elif isinstance(value,list):
                    for v in value:yield from strings(v)
                elif isinstance(value,str):yield value
            for value in strings(result):
                self.assertLessEqual(len(value),100)
                self.assertNotIn(tmp,value)        # no scratch paths either

    def test_wrong_or_unproven_t3_weights_fail_before_any_generation(self):
        cases=[dict(loader=lambda d:None),                                         # nothing recorded
               dict(selector='t3_mtl23ls_v2.safetensors')]                         # pinned table changed
        for options in cases:
            with tempfile.TemporaryDirectory() as tmp:
                run,calls,_,output,result,_=self.harness(tmp,**options)
                self.assertEqual(self.code(run),'model_selector_mismatch')
                self.assertEqual(calls['generate'],[]);self.assertEqual(list(output.iterdir()),[])
                self.assertNotIn('loaded_t3_file',result)
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,module=self.harness(tmp)                               # loader ignores the selector
            module.ChatterboxMultilingualTTS.from_local=classmethod(
                lambda cls,ckpt_dir,device,t3_model=None:module.load_safetensors(Path(ckpt_dir)/'t3_mtl23ls_v2.safetensors'))
            self.assertEqual(self.code(run),'model_selector_mismatch');self.assertEqual(calls['generate'],[])
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,module=self.harness(tmp);del module.load_safetensors
            self.assertEqual(self.code(run),'model_selector_mismatch');self.assertEqual(calls['from_local'],[])

    def test_unpatched_tokenizer_or_reference_audio_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,_=self.harness(tmp,tokenizer_extra={'cangjie_converter':object()})
            self.assertEqual(self.code(run),'tokenizer_overlay_invalid');self.assertEqual(calls['generate'],[])
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,module=self.harness(tmp)
            real=module.ChatterboxMultilingualTTS.from_local.__func__
            def no_voice(cls,ckpt_dir,device,t3_model=None):
                model=real(cls,ckpt_dir,device,t3_model);model.conds=None;return model
            module.ChatterboxMultilingualTTS.from_local=classmethod(no_voice)
            self.assertEqual(self.code(run),'model_conditioning_invalid');self.assertEqual(calls['generate'],[])
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,module=self.harness(tmp)
            real=module.ChatterboxMultilingualTTS.from_local.__func__
            def cloning(cls,ckpt_dir,device,t3_model=None):
                model=real(cls,ckpt_dir,device,t3_model)
                def generate(text,language_id,audio_prompt_path=None):
                    model.prepare_conditionals('/reference.wav')
                model.generate=generate;return model
            module.ChatterboxMultilingualTTS.from_local=classmethod(cloning)
            self.assertEqual(self.code(run),'reference_audio_attempt')

    def test_model_directory_with_excluded_file_is_refused_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,_=self.harness(tmp);(Path(tmp)/'model/Cangjie5_TC.json').write_text('{}')
            self.assertEqual(self.code(run),'model_file_set_mismatch');self.assertEqual(calls['from_local'],[])

    def test_watermark_and_audio_failures_keep_fixed_codes(self):
        nan=float('nan')
        for options,expected,status in ((dict(scores=[1.0,nan]),'watermark_nonfinite','nonfinite'),
                                        (dict(scores=[RuntimeError('private detail')]),'watermark_unavailable','unavailable')):
            with tempfile.TemporaryDirectory() as tmp:
                run,_,_,_,result,_=self.harness(tmp,**options)
                self.assertEqual(self.code(run),expected)
                self.assertEqual(result['lines'][-1]['watermark'],{'status':status})
                self.assertNotIn('private detail',json.dumps(result))
        for options in (dict(finite=False),dict(silent=True)):
            with tempfile.TemporaryDirectory() as tmp:
                run,_,_,output,_,_=self.harness(tmp,**options)
                self.assertEqual(self.code(run),'audio_invalid');self.assertEqual(list(output.iterdir()),[])
        with tempfile.TemporaryDirectory() as tmp:
            run,calls,_,_,_,module=self.harness(tmp)
            real=module.ChatterboxMultilingualTTS.from_local.__func__
            def dummy(cls,ckpt_dir,device,t3_model=None):
                model=real(cls,ckpt_dir,device,t3_model);model.watermarker=object();return model
            module.ChatterboxMultilingualTTS.from_local=classmethod(dummy)
            self.assertEqual(self.code(run),'real_perth_required');self.assertEqual(calls['generate'],[])

    # --- failure reporting ------------------------------------------------------
    def test_failure_reports_never_copy_exception_text(self):
        self.assertEqual(self.m.failure_code(ValueError('secret dialogue')), 'worker_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.WorkerError('secret dialogue')), 'worker_unexpected_failure')
        self.assertEqual(self.m.failure_code(self.m.WorkerError('source_hash_mismatch')), 'source_hash_mismatch')
        for code in ('model_selector_mismatch','hub_call_attempt','cangjie_call_attempt','pkuseg_call_attempt',
                     'tokenizer_overlay_invalid','tokenizer_reference_present','reference_audio_attempt',
                     'token_sequence_invalid','guard_target_missing','watermark_nonfinite','watermark_unavailable'):
            self.assertEqual(self.m.failure_code(self.m.WorkerError(code)),code)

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

    def test_local_run_is_refused_without_importing_ml(self):
        before=set(sys.modules)
        with tempfile.TemporaryDirectory() as tmp, mock.patch('builtins.print') as printed:
            args=types.SimpleNamespace(mode='infer',output=Path(tmp)/'out',profile=Path(tmp)/'p.json',
                runtime_profile=Path(tmp)/'r.json',source_manifest=Path(tmp)/'m.json',model_dir=Path(tmp)/'model')
            self.assertEqual(self.m.run(args),1)
            self.assertEqual(list(Path(tmp).iterdir()),[])
        self.assertEqual(json.loads(printed.call_args[0][0]),{'mode':'infer','status':'failed','error':'kaggle_python_required'})
        self.assertFalse({n for n in set(sys.modules)-before if n.split('.')[0] in ('torch','chatterbox','perth','numpy')})


if __name__=='__main__': unittest.main()

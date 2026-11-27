#!/usr/bin/env python3
"""Future Q-50 environment-only subprocess probe; no model loading or synthesis.

Source preparation is not run approval. A static wheel-review approval does not
authorize this worker. The coordinator must verify the approved profile, complete
artifact/installed audit and isolate Python before invoking it. Python-level
guards cover the inspected paths; they are not a general OS sandbox.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import errno
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import stat
import subprocess
import sys
import time

SOURCE_REVISION = '022e286b98fbec7e1e916cb940cdf532cd9f488e'
PERTH_MODULE = 'perth.perth_net.perth_net_implicit.perth_watermarker'
WORKING = Path('/kaggle/working')
EXCLUDED = frozenset(('triton', 'gradio', 'pykakasi', 'spacy-pkuseg', 'flash-attn', 'kernels'))
SCOPE = ('qwen_model_download', 'model_loading', 'synthesis', 'reference_upload', 'perth_construction')
REQUIRED_VERSIONS = {'torch': '2.6.0', 'torchaudio': '2.6.0', 'transformers': '4.57.3',
                     'accelerate': '1.12.0', 'huggingface-hub': '0.36.0', 'resemble-perth': '1.0.1'}
ERRORS = frozenset('''owner_profile_invalid changed_artifact_review_required
overlay_manifest_invalid overlay_path_invalid overlay_file_set_mismatch overlay_hash_mismatch
dependency_inventory_mismatch dependency_duplicate excluded_dependency_present
kaggle_python_required fresh_output_required unexpected_preloaded_ml triton_importable
hidden_network_attempt compiler_execution_attempt model_load_attempt hub_call_attempt
excluded_import_attempt import_contract_invalid real_perth_required cuda_reference_mismatch
cuda_probe_invalid guard_attempt_detected probe_timeout output_budget_exceeded
probe_unexpected_failure'''.split())


class ProbeError(Exception):
    """Only allowlisted fixed codes are returned to the coordinator."""


def failure_code(error, denied=False):
    if type(error) is ProbeError and str(error) in ERRORS:
        return str(error)
    # A denied subprocess is answered as "not found"; if a library did not handle that,
    # the denial (recorded in denied_calls) is the cause, not an unexpected failure.
    return 'compiler_execution_attempt' if denied else 'probe_unexpected_failure'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if len(raw) > 65536:
        raise ProbeError('output_budget_exceeded')
    with Path(path).open('xb') as stream:
        stream.write(raw)


def normalize(name):
    return re.sub('[-_.]+', '-', name).lower()


def expected_distributions(profile):
    expected = {}
    for group in ('artifacts', 'bootstrap_artifacts'):
        seen = set()
        for item in profile['runtime'][group]:
            name, version = normalize(item['name']), item['version']
            if name in seen or (name in expected and expected[name] != version):
                raise ProbeError('dependency_inventory_mismatch')
            seen.add(name)
            expected[name] = version
    return expected


def validate_profile(profile):
    try:
        expected = expected_distributions(profile)
        valid = (profile['schema_version'] == 1 and profile['kind'] == 'qwen-environment-probe'
                 and profile['owner_approved'] is True
                 and re.fullmatch(r'D-[1-9][0-9]*', profile['owner_decision'])
                 and profile['policy']['triton_omission_approved'] is True
                 and len(profile['policy']['additional_gcc_components']) == 4
                 and all(c['owner_scope_approved'] is True for c in profile['policy']['additional_gcc_components'])
                 and all(profile['scope'][key] is False for key in SCOPE)
                 and profile['scope']['runtime_probe'] is True
                 and profile['scope']['source_import_only'] is True
                 and profile['runtime']['python_version'] == '3.11.16'
                 and profile['runtime']['executable_now'] is True
                 and len(profile['runtime']['artifacts']) == 62
                 and not (set(expected) & EXCLUDED)
                 and all(expected.get(k) == v for k, v in REQUIRED_VERSIONS.items())
                 and profile['source']['revision'] == SOURCE_REVISION)
        reviewed = profile['runtime']['changed_artifact_review']['complete'] is True
    except (KeyError, TypeError, ValueError, AttributeError):
        valid = reviewed = False
    if not valid:
        raise ProbeError('owner_profile_invalid')
    if not reviewed:
        raise ProbeError('changed_artifact_review_required')


def verify_distributions(profile):
    expected = expected_distributions(profile)
    actual = {}
    for dist in importlib.metadata.distributions():
        name = normalize(dist.metadata['Name'])
        if name in EXCLUDED:
            raise ProbeError('excluded_dependency_present')
        if name in actual:
            raise ProbeError('dependency_duplicate')
        actual[name] = dist.version
    if actual != expected:
        raise ProbeError('dependency_inventory_mismatch')
    return actual


def verify_overlay(root, manifest):
    root = Path(root)
    if (not isinstance(manifest, dict) or not 1 <= len(manifest) <= 128
            or any(not isinstance(n, str) or not n or '\\' in n or n.startswith('/')
                   or any(p in ('', '.', '..') for p in n.split('/'))
                   or not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h)
                   for n, h in manifest.items())):
        raise ProbeError('overlay_manifest_invalid')
    if not root.is_absolute() or root.resolve() != root or not root.is_dir():
        raise ProbeError('overlay_path_invalid')
    members = list(root.rglob('*'))
    if root.is_symlink() or any(p.is_symlink() or not (p.is_dir() or stat.S_ISREG(p.lstat().st_mode)) for p in members):
        raise ProbeError('overlay_path_invalid')
    files = {p.relative_to(root).as_posix(): p for p in members if p.is_file()}
    directories = {p.relative_to(root).as_posix() for p in members if p.is_dir()}
    expected_dirs = {str(parent) for name in manifest for parent in Path(name).parents if str(parent) != '.'}
    if set(files) != set(manifest) or directories != expected_dirs:
        raise ProbeError('overlay_file_set_mismatch')
    if sum(p.stat().st_size for p in files.values()) > 4 * 1024**2:
        raise ProbeError('overlay_manifest_invalid')
    hashes = {name: digest(path) for name, path in files.items()}
    if hashes != manifest:
        raise ProbeError('overlay_hash_mismatch')
    return hashes


@contextlib.contextmanager
def offline_guard():
    state, saved = {'blocked_calls': 0}, []
    def deny(*args, **kwargs):
        state['blocked_calls'] += 1
        raise ProbeError('hidden_network_attempt')
    def replace(owner, name, value):
        saved.append((owner, name, getattr(owner, name))); setattr(owner, name, value)
    keys = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY', 'HF_DATASETS_OFFLINE')
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update({key: '1' for key in keys})
        for name in ('getaddrinfo', 'gethostbyname', 'gethostbyname_ex', 'create_connection'):
            replace(socket, name, deny)
        for name in ('connect', 'connect_ex', 'sendto', 'sendmsg', 'send', 'sendall'):
            if hasattr(socket.socket, name):
                original = getattr(socket.socket, name)
                def guarded(sock, *args, _original=original, **kwargs):
                    return deny() if sock.family in (socket.AF_INET, socket.AF_INET6) else _original(sock, *args, **kwargs)
                replace(socket.socket, name, guarded)
        yield state
    finally:
        for owner, name, value in reversed(saved): setattr(owner, name, value)
        for key, value in previous.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value


COMPILER_ENTRIES = {
    'torch': ('compile',), 'torch.compiler': ('compile',),
    'torch._dynamo': ('optimize', 'optimize_assert', 'export', 'explain'),
    'torch._dynamo.eval_frame': ('optimize', 'optimize_assert', 'export', 'explain'),
    'torch._inductor': ('compile', 'aot_compile'),
    'torch._inductor.compile_fx': ('compile_fx', 'compile_fx_inner', 'compile_fx_aot'),
    'torch._library.triton': ('wrap_triton',),
    'torch.utils.cpp_extension': ('load', 'load_inline', '_jit_compile'),
    'torch.jit': ('script', 'trace', 'trace_module'),
}
LOAD_ENTRIES = {'torch': ('load',), 'torch.serialization': ('load',),
                'safetensors.torch': ('load_file', 'load_model'),
                'torch.hub': ('load', 'load_state_dict_from_url', 'download_url_to_file')}
HUB_ENTRIES = {'huggingface_hub': ('hf_hub_download', 'snapshot_download'),
               'huggingface_hub.file_download': ('hf_hub_download',),
               'huggingface_hub._snapshot_download': ('snapshot_download',)}
CLASS_ENTRIES = {
    'transformers.modeling_utils': {'PreTrainedModel': ('from_pretrained',)},
    'transformers.models.auto.auto_factory': {'_BaseAutoModelClass': ('from_pretrained', 'from_config')},
    'qwen_tts.inference.qwen3_tts_model': {'Qwen3TTSModel': ('__init__', 'from_pretrained', 'generate_voice_clone', 'generate_custom_voice', 'generate_voice_design')},
    'qwen_tts.inference.qwen3_tts_tokenizer': {'Qwen3TTSTokenizer': ('__init__', 'from_pretrained', 'encode', 'decode')},
    'qwen_tts.core.models.modeling_qwen3_tts': {'Qwen3TTSForConditionalGeneration': ('__init__', 'from_pretrained')},
    'qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2': {'Qwen3TTSTokenizerV2Model': ('__init__',)},
    'perth': {'PerthImplicitWatermarker': ('__init__',)},
    PERTH_MODULE: {'PerthImplicitWatermarker': ('__init__',)},
}


SKIPPED_CALLERS = ('importlib', 'runpy', 'subprocess', 'contextlib', 'functools')


def caller_modules(limit=3, depth=2):
    """Names of the first modules outside the probe/import machinery that led to a denied call."""
    names, frame = [], sys._getframe(depth)
    while frame is not None and len(names) < limit:
        name = frame.f_globals.get('__name__', '')
        if (frame.f_code.co_filename != __file__ and isinstance(name, str)
                and name.split('.')[0] not in SKIPPED_CALLERS and name not in ('__main__',)
                and not name.startswith('_frozen_importlib')):
            clean = name if re.fullmatch(r'[A-Za-z0-9_.]{1,100}', name) else 'unrecognized'
            if not names or names[-1] != clean: names.append(clean)
        frame = frame.f_back
    return names


@contextlib.contextmanager
def execution_guard():
    """Patch inspected import paths before callers receive them; no fake providers."""
    state = {'compiler_attempts': 0, 'model_load_attempts': 0, 'hub_calls': 0,
             'excluded_absence_checks': 0, 'triton_absence_checks': 0,
             'subprocess_absence_checks': 0}
    saved, patched = [], set()
    outer_import, outer_module, outer_find = builtins.__import__, importlib.import_module, importlib.util.find_spec
    denials = []
    def record(entry, args):
        # Fixed-format diagnostics only: guarded entry, program basename, caller module names.
        if len(denials) >= 8: return
        row = {'entry': entry, 'callers': caller_modules()}
        if entry in ('subprocess.Popen', 'os.system'):
            first = args[0] if args else None
            if isinstance(first, (list, tuple)): first = first[0] if first else None
            if isinstance(first, str) and first.strip():
                first = os.path.basename(first.strip().split()[0])
            row['program'] = first if isinstance(first, str) and re.fullmatch(r'[A-Za-z0-9._+-]{1,40}', first) else 'unrecognized'
        denials.append(row)
    def denier(key, code):
        def labelled(entry):
            def deny(*args, **kwargs):
                state[key] += 1
                record(entry, args)
                raise ProbeError(code)
            return deny
        return labelled
    compiler = denier('compiler_attempts', 'compiler_execution_attempt')
    def program_of(args):
        first = args[0] if args else None
        if isinstance(first, (list, tuple)): first = first[0] if first else None
        if isinstance(first, str) and first.strip(): first = os.path.basename(first.strip().split()[0])
        return first if isinstance(first, str) and re.fullmatch(r'[A-Za-z0-9._+-]{1,40}', first) else 'unrecognized'
    def guarded_popen(*args, **kwargs):
        # Nothing is ever executed. NumPy 1.26.4's import-time SVE check
        # (numpy/testing/_private/utils.py: subprocess.run('lscpu'), except OSError) is the
        # one exact call answered as absent (D-102 evidence). Everything else is a recorded
        # attempt, also answered as "not found" so later denials are collected in one run.
        command = args[0] if args else kwargs.get('args')
        exact = command in ('lscpu', ['lscpu'], ('lscpu',)) and len(args) <= 1
        if exact and caller_modules(limit=1, depth=1) == ['numpy.testing._private.utils']:
            state['subprocess_absence_checks'] += 1
        else:
            state['compiler_attempts'] += 1
            record('subprocess.Popen', (command,))
        raise FileNotFoundError(errno.ENOENT, 'program unavailable in this probe', program_of((command,)))
    def guarded_system(command):
        state['compiler_attempts'] += 1
        record('os.system', (command,))
        return 127  # the shell's "command not found" status; nothing is executed
    model = denier('model_load_attempts', 'model_load_attempt')
    hub = denier('hub_calls', 'hub_call_attempt')
    def replace(owner, name, value):
        identity = (id(owner), name)
        if identity in patched or name not in vars(owner): return
        original = vars(owner)[name]
        if not (callable(original) or isinstance(original, (classmethod, staticmethod))): return
        saved.append((owner, name, original)); patched.add(identity); setattr(owner, name, value)
    def refresh():
        for entries, deny in ((COMPILER_ENTRIES, compiler), (LOAD_ENTRIES, model), (HUB_ENTRIES, hub)):
            for name, functions in entries.items():
                module = sys.modules.get(name)
                if module is not None:
                    for function in functions: replace(module, function, deny(name + '.' + function))
        for module_name, classes in CLASS_ENTRIES.items():
            module = sys.modules.get(module_name)
            if module is None: continue
            for name, functions in classes.items():
                cls = vars(module).get(name)
                if isinstance(cls, type):
                    for function in functions: replace(cls, function, model(name + '.' + function))
    refresh.denials = denials
    def check(name, find=False):
        if name == 'triton' or name.startswith('triton.'):
            state['triton_absence_checks'] += 1
            if find: return True
            raise ModuleNotFoundError('triton is excluded from this probe', name='triton')
        top = name.split('.')[0]
        if top in ('gradio', 'pykakasi', 'spacy_pkuseg', 'pkuseg', 'flash_attn', 'kernels'):
            # Absent, exactly like Triton: libraries probe these optional packages inside
            # `try ... except ImportError` (Transformers 4.57.3 hub_kernels.py does), so a
            # non-ImportError would break their fallback. Their code is never loaded.
            state['excluded_absence_checks'] += 1
            if find: return True
            raise ModuleNotFoundError('excluded from this probe', name=top)
        return False
    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0: check(name)
        value = outer_import(name, globals, locals, fromlist, level); refresh(); return value
    def guarded_module(name, package=None):
        check(name)
        value = outer_module(name, package); refresh(); return value
    def guarded_find(name, package=None):
        return None if check(name, find=True) else outer_find(name, package)
    try:
        replace(subprocess, 'Popen', guarded_popen)
        replace(os, 'system', guarded_system)
        builtins.__import__, importlib.import_module, importlib.util.find_spec = guarded_import, guarded_module, guarded_find
        refresh()
        yield state, refresh
    finally:
        builtins.__import__, importlib.import_module, importlib.util.find_spec = outer_import, outer_module, outer_find
        for owner, name, value in reversed(saved): setattr(owner, name, value)


def cuda_probe(torch):
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'Tesla T4'
            or tuple(torch.cuda.get_device_capability(0)) != (7, 5)):
        raise ProbeError('cuda_reference_mismatch')
    with torch.inference_mode():
        x = torch.arange(64, device='cuda', dtype=torch.float16).reshape(1, 1, 4, 16) / 64
        product = x @ x.transpose(-1, -2)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            output = torch.nn.functional.scaled_dot_product_attention(x, x, x, dropout_p=0.0)
    torch.cuda.synchronize()
    if any(t.dtype != torch.float16 or t.device.type != 'cuda' or not torch.isfinite(t).all().item() for t in (product, output)):
        raise ProbeError('cuda_probe_invalid')
    return {'gpu': 'Tesla T4', 'visible_devices': 1, 'compute_capability': [7, 5],
            'dtype': 'float16', 'sdpa_backend': 'math', 'torch_cuda_version': torch.version.cuda,
            'vram_bytes': int(torch.cuda.get_device_properties(0).total_memory),
            'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'finite_cuda_tensor': True, 'finite_cuda_sdpa': True}


def import_runtime(overlay, refresh):
    hub = importlib.import_module('huggingface_hub')
    # Materialize lazy public download attributes, then guard them before Qwen imports.
    getattr(hub, 'hf_hub_download'); getattr(hub, 'snapshot_download'); refresh()
    names = ('torch', 'torch.nn.attention', 'torchaudio', 'transformers', 'accelerate', 'numpy', 'librosa',
             'soundfile', 'einops', 'scipy', 'yaml', 'pkg_resources', 'safetensors.torch',
             'qwen_tts', 'qwen_tts.core', 'qwen_tts.core.models', 'qwen_tts.voxshift_watermark',
             'perth', PERTH_MODULE)
    modules = {name: importlib.import_module(name) for name in names}
    refresh()
    expected = {
        'qwen_tts': ('Qwen3TTSModel', 'Qwen3TTSTokenizer'),
        'qwen_tts.core': ('Qwen3TTSTokenizerV2Config', 'Qwen3TTSTokenizerV2Model'),
        'qwen_tts.core.models': ('Qwen3TTSConfig', 'Qwen3TTSForConditionalGeneration', 'Qwen3TTSProcessor'),
        'transformers': ('AutoModel', 'AutoProcessor', 'AutoFeatureExtractor'),
    }
    for name, attributes in expected.items():
        module = modules[name]
        if name.startswith('qwen_tts') and Path(module.__file__).resolve().relative_to(overlay).parts[0] != 'qwen_tts':
            raise ProbeError('import_contract_invalid')
        if any(not isinstance(getattr(module, attribute, None), type) for attribute in attributes):
            raise ProbeError('import_contract_invalid')
    real = getattr(modules['perth'], 'PerthImplicitWatermarker', None)
    if (not isinstance(real, type) or real.__name__ != 'PerthImplicitWatermarker'
            or real.__module__ != PERTH_MODULE
            or real is not getattr(modules[PERTH_MODULE], 'PerthImplicitWatermarker', None)):
        raise ProbeError('real_perth_required')
    return modules['torch'], sorted(names)


@contextlib.contextmanager
def quiet_stdio():
    """Discard Python and native-library output; the result is a bounded JSON file."""
    with open(os.devnull, 'w') as sink:
        copies = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2): os.dup2(sink.fileno(), fd)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink): yield
        finally:
            for fd, copy in zip((1, 2), copies): os.dup2(copy, fd); os.close(copy)


def run(args):
    result = {'schema_version': 1, 'kind': 'voxshift-qwen-environment-probe', 'status': 'failed',
              'source_revision': SOURCE_REVISION, 'model_loaded': False, 'inference_run': False,
              'perth_constructed': False, 'watermark_verified': False, 'production_cleared': False}
    started = time.monotonic(); output = Path(args.output)
    if (not output.is_absolute() or output.parent != WORKING or output.resolve() != output
            or output.exists()):
        return 1
    output.mkdir()
    original_path, original_bytecode = list(sys.path), sys.dont_write_bytecode
    with quiet_stdio():
        try:
            if (platform.system() != 'Linux' or platform.machine() != 'x86_64'
                    or platform.python_version() != '3.11.16' or not WORKING.is_dir()):
                raise ProbeError('kaggle_python_required')
            profile = json.loads(Path(args.profile).read_bytes())
            validate_profile(profile)
            result['profile_sha256'] = digest(args.profile)
            result['probe_sha256'] = digest(__file__)
            result['owner_decision'] = profile['owner_decision']
            result['versions'] = verify_distributions(profile)
            overlay = Path(args.overlay)
            result['overlay_files'] = verify_overlay(overlay, profile['source']['overlay']['files'])
            if any(name.split('.')[0] in ('torch', 'qwen_tts', 'perth', 'transformers', 'triton') for name in sys.modules):
                raise ProbeError('unexpected_preloaded_ml')
            if importlib.util.find_spec('triton') is not None:
                raise ProbeError('triton_importable')
            sys.dont_write_bytecode = True
            sys.path.insert(0, str(overlay))
            with offline_guard() as network, execution_guard() as (execution, refresh):
                result['network'], result['execution'] = network, execution
                result['denied_calls'] = refresh.denials
                torch, imported = import_runtime(overlay, refresh)
                result['imported_modules'] = imported
                result['hardware'] = cuda_probe(torch)
                if network['blocked_calls'] or any(v for k, v in execution.items() if k not in
                                                   ('triton_absence_checks', 'excluded_absence_checks',
                                                    'subprocess_absence_checks')):
                    raise ProbeError('guard_attempt_detected')
            verify_overlay(overlay, profile['source']['overlay']['files'])
            result['status'] = 'completed'
        except Exception as error:
            result['error'] = failure_code(error, denied=bool(result.get('denied_calls')))
        finally:
            sys.path[:] = original_path
            sys.dont_write_bytecode = original_bytecode
    result['total_seconds'] = round(time.monotonic() - started, 6)
    write_json(output / 'probe.json', result)
    return 0 if result['status'] == 'completed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--overlay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    with quiet_stdio():
        try:
            args = parser.parse_args()
        except SystemExit as error:
            return 0 if error.code == 0 else 1
    def timeout(signum, frame): raise ProbeError('probe_timeout')
    signal.signal(signal.SIGALRM, timeout); signal.alarm(120)
    try:
        return run(args)
    except Exception:
        return 1  # Do not emit child exception messages or traceback locals.
    finally:
        signal.alarm(0)


if __name__ == '__main__': raise SystemExit(main())

#!/usr/bin/env python3
"""Package the reviewed D-95 sources for one bounded private Kaggle trial."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit

SOURCE_NAMES = frozenset(('run_trial.py', 'worker.py', 'collect_env.py',
                          'profile.json', 'interpreter.json', 'source-manifest.json',
                          'supplemental-notices.json'))
EXCLUDED = frozenset(('triton', 'pykakasi', 'gradio', 'spacy-pkuseg'))
MODEL_FILES = frozenset(('t3_nano_v1.safetensors', 's3gen_meanflow.safetensors',
                         've.safetensors', 'conds.pt', 'added_tokens.json',
                         'merges.txt', 'special_tokens_map.json',
                         'tokenizer_config.json', 'vocab.json'))


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def _relative(value):
    return (isinstance(value, str) and bool(value) and '\\' not in value
            and all(32 <= ord(c) <= 126 for c in value)
            and not PurePosixPath(value).is_absolute()
            and PurePosixPath(value).as_posix() == value
            and all(x not in ('', '.', '..') for x in value.split('/')))


def _https(value, host):
    if not isinstance(value, str):
        return False
    parsed = urlsplit(value)
    return (parsed.scheme == 'https' and parsed.hostname == host
            and not parsed.username and not parsed.password and not parsed.query
            and not parsed.fragment and parsed.port in (None, 443))


def _validate(sources):
    _require(set(sources) == SOURCE_NAMES, 'unexpected_source_files')
    _require(all(isinstance(s, str) for s in sources.values()), 'source_text_required')
    _require(sum(len(s.encode()) for s in sources.values()) <= 512*1024, 'source_size_exceeded')
    for name in ('run_trial.py', 'worker.py', 'collect_env.py'):
        compile(sources[name], name, 'exec')
    profile = json.loads(sources['profile.json'])
    _require(profile.get('owner_approved') is True and profile.get('owner_decision') == 'D-95',
             'd95_approval_required')
    policy = profile.get('policy', {})
    components = policy.get('additional_gcc_components', [])
    _require(len(components) == 4 and all(x.get('owner_scope_approved') is True for x in components)
             and policy.get('triton_omission_approved') is True, 'component_approval_required')
    _require(sorted(x.get('package', '') for x in components) == ['scikit-learn', 'scipy', 'scipy', 'torch']
             and len({x.get('path') for x in components}) == 4
             and all(_relative(x.get('path')) and _sha(x.get('sha256')) and _sha(x.get('artifact_sha256'))
                     for x in components), 'component_inventory_invalid')
    limits = profile.get('limits', {})
    expected = {'private': True, 'personal_use_only': True, 'visible_gpu_count': 1,
                'gpu': 'Tesla T4', 'cuda_visible_devices': '0', 'outer_session_seconds': 1200,
                'explicit_download_limit_bytes': 6*1024**3,
                'minimum_initial_free_scratch_bytes': 16*1024**3,
                'minimum_remaining_free_scratch_bytes': 2*1024**3,
                'maximum_returned_bytes': 32*1024**2,
                'local_model_download_or_execution': False, 'driver_installation': False,
                'interpreter_download_limit_bytes': 512*1024**2}
    _require(all(type(limits.get(k)) is type(v) and limits[k] == v for k,v in expected.items()),
             'trial_limits_changed')
    runtime = profile.get('runtime', {})
    artifacts = runtime.get('artifacts', [])
    names = [x.get('name', '') for x in artifacts]
    _require(len(artifacts) == runtime.get('artifact_count') == 93 and len(set(names)) == 93
             and not EXCLUDED.intersection(names)
             and set(runtime.get('excluded_distributions', [])) == EXCLUDED
             and runtime.get('resolver_enabled') is False
             and runtime.get('python_version') == '3.11.16', 'runtime_inventory_invalid')
    _require(sum(x.get('kind') == 'wheel' for x in artifacts) == 92
             and sum(x.get('kind') == 'sdist' for x in artifacts) == 1,
             'runtime_artifact_kinds_invalid')
    for item in artifacts:
        _require(re.fullmatch(r'[a-z0-9][a-z0-9-]*', item['name']) is not None
                 and _sha(item.get('sha256')) and type(item.get('bytes')) is int and item['bytes'] > 0
                 and _relative(item.get('filename')) and '/' not in item['filename']
                 and _https(item.get('url'), 'files.pythonhosted.org'), 'artifact_identity_invalid')
    _require(sum(x['bytes'] for x in artifacts) == runtime.get('artifact_bytes'), 'artifact_total_invalid')
    model = profile.get('model', {})
    _require(model.get('model_id') == 'ResembleAI/chatterbox-nano'
             and model.get('revision') == '71ccd1d0081b430592cea481f4307e764e07bc64'
             and set(model.get('files', {})) == MODEL_FILES, 'model_identity_changed')
    for name,item in model['files'].items():
        _require(_sha(item.get('sha256')) and type(item.get('bytes')) is int and item['bytes'] > 0
                 and item.get('url') == f"https://huggingface.co/{model['model_id']}/resolve/{model['revision']}/{name}",
                 'model_file_invalid')
    interpreter = json.loads(sources['interpreter.json'])
    _require(interpreter.get('version') == '3.11.16'
             and interpreter.get('sha256') == '64427febea27864d136db46c8efe968eb6fa5ca2813ce1dca4bb95aec31cb2e4'
             and _sha(interpreter.get('expected_executable_sha256'))
             and type(interpreter.get('bytes')) is int and 0 < interpreter['bytes'] <= 512*1024**2
             and interpreter.get('executable_relpath') == 'python/bin/python3.11'
             and interpreter.get('archive_topdir') == 'python'
             and _https(interpreter.get('url'), 'github.com'), 'interpreter_pin_invalid')
    manifest = json.loads(sources['source-manifest.json'])
    _require(isinstance(manifest, dict) and len(manifest) == 50
             and all(_relative(n) and n.endswith('.py') and _sha(v) for n,v in manifest.items()),
             'source_manifest_invalid')
    supplemental = json.loads(sources['supplemental-notices.json'])
    files = supplemental.get('files', [])
    _require(supplemental.get('schema_version') == 1 and 1 <= len(files) <= 64
             and len({x.get('filename') for x in files}) == len(files), 'notice_inventory_invalid')
    total = 0
    for item in files:
        name, text = item.get('filename'), item.get('text')
        _require(_relative(name) and '/' not in name and name.endswith(('.txt', '.json'))
                 and isinstance(text, str), 'notice_content_invalid')
        raw = text.encode(); total += len(raw)
        _require(item.get('bytes') == len(raw) and item.get('sha256') == hashlib.sha256(raw).hexdigest()
                 and isinstance(item.get('source_url'), str) and item['source_url'].startswith('https://'),
                 'notice_hash_invalid')
    _require(total <= 256*1024, 'notice_budget_exceeded')


def prepare(target, owner, sources):
    _require(isinstance(owner, str) and re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,49}', owner) is not None,
             'notebook_owner_invalid')
    _validate(sources)
    code = '''import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile

SOURCES = __SOURCES__

def main():
    if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('kaggle_required')
    output = Path('/kaggle/working/voxshift-eager-trial')
    if output.exists() or output.is_symlink():
        raise RuntimeError('fresh_output_required')
    root = Path(tempfile.mkdtemp(prefix='voxshift-eager-source-', dir='/tmp'))
    result = {'schema_version':1, 'kind':'voxshift-eager-trial-launcher', 'decision':'D-95',
              'modules':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()},
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'returncode':1}
    try:
        for name, source in SOURCES.items():
            (root/name).write_text(source)
        command = [sys.executable, '-S', str(root/'run_trial.py'),
                   '--profile', str(root/'profile.json'),
                   '--interpreter', str(root/'interpreter.json'),
                   '--collector', str(root/'collect_env.py'),
                   '--worker', str(root/'worker.py'),
                   '--source-manifest', str(root/'source-manifest.json'),
                   '--supplemental-notices', str(root/'supplemental-notices.json'),
                   '--output', str(output)]
        process = subprocess.Popen(command, start_new_session=True)
        try:
            result['returncode'] = process.wait(timeout=1150)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            result.update(returncode=1, error='launcher_timeout')
    except Exception as error:
        result.update(returncode=1, error='launcher_failed', error_type=type(error).__name__)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        result['source_scratch_removed'] = not root.exists()
        if not result['source_scratch_removed']:
            result.update(returncode=1, error='source_cleanup_failed')
        if output.is_symlink():
            raise RuntimeError('output_symlink_rejected')
        output.mkdir(parents=True, exist_ok=True)
        with (output/'launcher.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\\n')
    return result['returncode']

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'failed', 'error_type':type(error).__name__}))
        raise SystemExit(1)
'''.replace('__SOURCES__', repr(sources))
    compile(code, 'run.py', 'exec')
    metadata = {'id':owner+'/voxshift-eager-trial', 'title':'voxshift-eager-trial',
                'code_file':'run.py', 'language':'python', 'kernel_type':'script',
                'is_private':True, 'enable_gpu':True, 'enable_tpu':False, 'enable_internet':True,
                'dataset_sources':[], 'competition_sources':[], 'model_sources':[], 'kernel_sources':[]}
    receipt = {'notebook':metadata['id'], 'decision':'D-95',
               'source_sha256':hashlib.sha256(code.encode()).hexdigest(),
               'modules':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target/'run.py').write_text(code)
    (target/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (target/'source-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sources = {name:(root/name).read_text() for name in SOURCE_NAMES
               if name not in ('profile.json', 'collect_env.py')}
    sources['profile.json'] = (root.parents[2]/'docs/proposals/2026-11-07-eager-tts-trial.json').read_text()
    sources['collect_env.py'] = (root.parent/'kaggle_env_audit/collect_env.py').read_text()
    print(json.dumps(prepare(args.output, args.owner, sources)))


if __name__ == '__main__':
    main()

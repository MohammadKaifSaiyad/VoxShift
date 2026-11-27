#!/usr/bin/env python3
"""Dry-package the CPU-only Qwen wheel inspection; never submit it."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parents[2]/'docs/proposals/2026-11-21-qwen-environment-probe.json'
SOURCE_NAMES = {'run_static_audit.py', 'inspect_wheels.py', 'profile.json'}


def load_sources():
    return {'run_static_audit.py': (HERE/'run_static_audit.py').read_text(),
            'inspect_wheels.py': (HERE/'inspect_wheels.py').read_text(),
            'profile.json': PROFILE.read_text()}


def validate(sources):
    if set(sources) != SOURCE_NAMES or any(type(value) is not str for value in sources.values()):
        raise ValueError('static_source_scope_changed')
    if sum(len(value.encode()) for value in sources.values()) > 1024**2:
        raise ValueError('static_source_budget_exceeded')
    for name in ('run_static_audit.py', 'inspect_wheels.py'):
        compile(sources[name], name, 'exec')
        if sources[name] != (HERE/name).read_text():
            raise ValueError('package_only_current_reviewed_sources')
    profile = json.loads(sources['profile.json'])
    reviewed = profile.get('static_review', {}).get('source_files', {})
    expected_names = {'run_static_audit.py', 'inspect_wheels.py', 'package_static.py'}
    if (set(reviewed) != expected_names
            or profile['static_review'].get('source_review_complete') is not True
            or any(reviewed[name] != hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                   for name in expected_names)):
        raise ValueError('reviewed_source_identity_changed')
    spec = importlib.util.spec_from_file_location('static_package_validator', HERE/'run_static_audit.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    try: module.validate_profile(profile, require_approval=False)
    except module.AuditError: raise ValueError('static_profile_rejected') from None
    return profile


LAUNCHER = '''import hashlib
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
        raise RuntimeError('kaggle_linux_required')
    output = Path('/kaggle/working/voxshift-qwen-wheel-audit')
    if output.exists() or output.is_symlink():
        raise RuntimeError('fresh_output_required')
    root = Path(tempfile.mkdtemp(prefix='voxshift-qwen-audit-source-', dir='/tmp'))
    result = {'schema_version': 1, 'kind': 'qwen-static-audit-launcher',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'modules': {name: hashlib.sha256(value.encode()).hexdigest() for name,value in SOURCES.items()},
              'returncode': 1, 'source_scratch_removed': False}
    process = None
    try:
        for name, value in SOURCES.items(): (root/name).write_text(value)
        command = [sys.executable, '-S', str(root/'run_static_audit.py'),
                   '--profile', str(root/'profile.json'), '--output', str(output)]
        env = {key: os.environ[key] for key in ('PATH','LANG','LC_ALL') if key in os.environ}
        env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        process = subprocess.Popen(command, cwd=str(root), env=env, start_new_session=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            result['returncode'] = process.wait(timeout=550)
        except subprocess.TimeoutExpired:
            result['error'] = 'static_launcher_timeout'
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    except Exception:
        result['error'] = 'static_launcher_failed'
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        shutil.rmtree(root, ignore_errors=True)
        result['source_scratch_removed'] = not root.exists()
        if not result['source_scratch_removed']:
            result.update(returncode=1, error='static_source_cleanup_failed')
        if output.is_symlink(): raise RuntimeError('output_path_rejected')
        output.mkdir(exist_ok=True)
        raw = (json.dumps(result, indent=2, sort_keys=True)+'\\n').encode()
        if len(raw) > 8192: raise RuntimeError('launcher_receipt_budget_exceeded')
        with (output/'launcher.json').open('xb') as stream: stream.write(raw)
    print(json.dumps({'returncode': result['returncode'], 'source_scratch_removed': result['source_scratch_removed']}))
    return result['returncode']

if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception:
        print('{"status":"failed","error":"static_launcher_failed"}')
        raise SystemExit(1)
'''


def prepare(target, owner, sources):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,49}', owner):
        raise ValueError('notebook_owner_invalid')
    profile = validate(sources)
    code = LAUNCHER.replace('__SOURCES__', repr(sources))
    compile(code, 'run.py', 'exec')
    metadata = {'id': owner+'/voxshift-qwen-wheel-audit', 'title': 'voxshift-qwen-wheel-audit',
                'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': False, 'enable_tpu': False,
                'enable_internet': True, 'dataset_sources': [], 'competition_sources': [],
                'model_sources': [], 'kernel_sources': []}
    receipt = {'schema_version': 1, 'notebook': metadata['id'],
               'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
               'modules': {name: hashlib.sha256(value.encode()).hexdigest() for name,value in sources.items()},
               'execution_authorized': profile['static_review']['owner_approved'] is True,
               'session_seconds': 600, 'runtime_probe_included': False}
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
    print(json.dumps(prepare(args.output, args.owner, load_sources())))


if __name__ == '__main__': main()

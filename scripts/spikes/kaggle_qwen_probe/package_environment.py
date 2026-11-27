#!/usr/bin/env python3
"""Prepare a reviewable environment-only notebook locally; never submit it."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROFILE = ROOT/'docs/proposals/2026-11-27-qwen-environment-only-trial.json'
MODULES = {'run_environment.py': HERE/'run_environment.py',
           'environment_contract.py': HERE/'environment_contract.py',
           'probe.py': HERE/'probe.py',
           'collect_env.py': HERE.parent/'kaggle_env_audit/collect_env.py'}
ORIGINAL = 'docs/proposals/2026-11-21-qwen-environment-probe.json'
PREVIOUS = 'scripts/spikes/kaggle_v3_longform/out/run1/voxshift-v3-longform/environment.json'
CHANGED_ROOT = 'scripts/spikes/kaggle_qwen_probe/out/run1/voxshift-qwen-wheel-audit/'
EVIDENCE = {
    ORIGINAL: 'ab7be70fe439c429fa9eefd3204f40a4765ce806dac096560b0b76abb2b70ae0',
    PREVIOUS: 'f13c14b483570ee86e22a6ea34f3dc98dc02b07bb04adb9aa46cb76c41559f6d',
    CHANGED_ROOT+'transformers.json': '98bafc7b4598b589395aecab43a03929af1b4854c108a6e5aacdc68e11796f4c',
    CHANGED_ROOT+'accelerate.json': '2096061d2ad9341aee0d4d8bdda808bb497402f58c80f0877d7739032a2612bf',
    CHANGED_ROOT+'huggingface-hub.json': 'f96fc8ac461a1bcfcc0b2239f00862411460d638d7976abce0632ed8c397f15c'}
OVERLAY_HELPER = HERE.parent/'tts_qualification/qwen_overlay.py'
OVERLAY_HELPER_SHA256 = '1feff5fc8938f28ede5b79661ddbd782f1c71858ac4b22b0f28291dc8bd6cc47'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, expected):
    raw = Path(path).read_bytes()
    if sha(raw) != expected:
        raise ValueError('evidence_identity_changed')
    return raw


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def baseline_bytes():
    inputs = {p: json.loads(read_pinned(ROOT/p, h)) for p,h in EVIDENCE.items()}
    contract = module(HERE/'environment_contract.py', 'qwen_packager_contract')
    result = contract.build_baseline(inputs[ORIGINAL], inputs[PREVIOUS],
        {n: inputs[CHANGED_ROOT+n+'.json'] for n in contract.CHANGED})
    result['evidence_inputs'] = EVIDENCE
    return (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()


def safe_relative(path):
    return (isinstance(path, str) and path and not path.startswith('/') and '\\' not in path
            and PurePosixPath(path).as_posix() == path
            and all(p not in ('', '.', '..') for p in path.split('/'))
            and all(32 <= ord(c) <= 126 for c in path))


def load_sources(profile_path=PROFILE):
    sources = {name: p.read_text() for name,p in MODULES.items()}
    sources['profile.json'] = Path(profile_path).read_text()
    profile = json.loads(sources['profile.json'])
    sources['baseline.json'] = baseline_bytes().decode()
    read_pinned(OVERLAY_HELPER, OVERLAY_HELPER_SHA256)
    generator = module(OVERLAY_HELPER, 'qwen_packager_overlay')
    sources.update({'overlay/'+p: raw.decode() for p,raw in generator._generate().items()})
    for name, row in profile['environment_preparation']['notice_files'].items():
        if not safe_relative(name) or not name.startswith('notices/') or not safe_relative(row['path']):
            raise ValueError('notice_path_invalid')
        path = ROOT/row['path']
        if path.resolve() != path or not path.is_file():
            raise ValueError('notice_path_invalid')
        sources[name] = read_pinned(path, row['sha256']).decode()
    return sources


def validate(sources):
    if not isinstance(sources, dict) or any(not safe_relative(k) or type(v) is not str
                                           for k,v in sources.items()):
        raise ValueError('source_scope_invalid')
    if sum(len(v.encode()) for v in sources.values()) > 2*1024**2:
        raise ValueError('source_budget_exceeded')
    profile = json.loads(sources['profile.json'])
    prep = profile['environment_preparation']
    expected = set(MODULES) | {'profile.json','baseline.json'} | {
        'overlay/'+p for p in profile['source']['overlay']['files']} | set(prep['notice_files'])
    if set(sources) != expected or set(prep['source_files']) != set(MODULES):
        raise ValueError('source_scope_changed')
    for name, path in MODULES.items():
        raw = sources[name].encode()
        if raw != path.read_bytes() or sha(raw) != prep['source_files'][name]:
            raise ValueError('reviewed_source_identity_changed')
        compile(sources[name], name, 'exec')
    if (sources['baseline.json'].encode() != baseline_bytes()
            or sha(sources['baseline.json'].encode()) != prep['baseline_sha256']):
        raise ValueError('baseline_identity_changed')
    for name, expected_hash in profile['source']['overlay']['files'].items():
        if sha(sources['overlay/'+name].encode()) != expected_hash:
            raise ValueError('overlay_identity_changed')
    for name, row in prep['notice_files'].items():
        if not safe_relative(name) or not name.startswith('notices/') or sha(sources[name].encode()) != row['sha256']:
            raise ValueError('notice_identity_changed')
    contract = module(HERE/'environment_contract.py', 'qwen_package_validation')
    contract.validate_profile(profile, require_approval=False)
    flags = [profile['owner_approved'], profile['runtime']['executable_now'],
             profile['policy']['triton_omission_approved'],
             *[r['owner_scope_approved'] for r in profile['policy']['additional_gcc_components']]]
    if any(x is not False for x in flags):
        contract.validate_profile(profile)
    return profile


# The runner is called in this process so its launcher owns child termination and
# cleanup. A second detached supervisor could otherwise orphan its process group.
LAUNCHER = '''import hashlib
import json
from pathlib import Path
import platform
import runpy
import shutil
import sys
import tempfile

SOURCES = __SOURCES__

def main():
    if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('kaggle_linux_required')
    output = Path('/kaggle/working/voxshift-qwen-environment')
    if output.exists() or output.is_symlink():
        raise RuntimeError('fresh_output_required')
    root = Path(tempfile.mkdtemp(prefix='voxshift-qwen-environment-source-', dir='/tmp'))
    receipt = {'schema_version': 1, 'kind': 'qwen-environment-launcher', 'returncode': 1,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'modules': {p:hashlib.sha256(v.encode()).hexdigest() for p,v in SOURCES.items()},
               'source_scratch_removed': False, 'production_cleared': False}
    try:
        for name, value in SOURCES.items():
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(value)
        sys.argv = [str(root/'run_environment.py'), '--profile', str(root/'profile.json'),
                    '--baseline', str(root/'baseline.json'), '--collector', str(root/'collect_env.py'),
                    '--probe', str(root/'probe.py'), '--overlay', str(root/'overlay'), '--output', str(output)]
        try:
            runpy.run_path(str(root/'run_environment.py'), run_name='__main__')
            receipt['returncode'] = 0
        except SystemExit as error:
            receipt['returncode'] = 0 if error.code in (None, 0) else 1
        except BaseException:
            receipt['error'] = 'environment_launcher_failed'
    finally:
        shutil.rmtree(root, ignore_errors=True)
        receipt['source_scratch_removed'] = not root.exists()
        if not receipt['source_scratch_removed']:
            receipt.update(returncode=1, error='source_cleanup_failed')
        if output.is_symlink(): raise RuntimeError('output_path_rejected')
        output.mkdir(exist_ok=True)
        raw = (json.dumps(receipt, indent=2, sort_keys=True)+'\\n').encode()
        if len(raw) > 16384: raise RuntimeError('launcher_receipt_budget_exceeded')
        used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if used + len(raw) > 32*1024**2: raise RuntimeError('output_budget_exceeded')
        with (output/'launcher.json').open('xb') as stream: stream.write(raw)
    print(json.dumps({'returncode': receipt['returncode'], 'source_scratch_removed': receipt['source_scratch_removed']}))
    return receipt['returncode']

if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception:
        print('{"status":"failed","error":"environment_launcher_failed"}')
        raise SystemExit(1)
'''


def prepare(target, owner, sources):
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{2,49}', owner):
        raise ValueError('notebook_owner_invalid')
    profile = validate(sources)
    code = LAUNCHER.replace('__SOURCES__', repr(sources)); compile(code, 'run.py', 'exec')
    metadata = dict(id=owner+'/voxshift-qwen-environment', title='voxshift-qwen-environment',
                    code_file='run.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], competition_sources=[], model_sources=[], kernel_sources=[])
    receipt = dict(schema_version=1, notebook=metadata['id'], source_sha256=sha(code.encode()),
                   modules={name:sha(value.encode()) for name,value in sources.items()},
                   execution_authorized=profile['owner_approved'] is True,
                   session_seconds=1200, gpu='one visible Tesla T4', retry_count=0,
                   planned_download_bytes=profile['limits']['planned_download_bytes'],
                   model_download=False, synthesis=False, submitted=False)
    target = Path(target); target.mkdir(parents=True, exist_ok=False)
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

#!/usr/bin/env python3
"""Package the reviewed D-98 sources for one bounded private Kaggle V3 long-form timing trial.

Adapted from the D-96/D-97 packager (kaggle_v3_trial). Packaging is local and stdlib-only; it submits nothing.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[3]
SOURCE_NAMES = frozenset(('run_trial.py', 'worker.py', 'collect_env.py',
                          'profile.json', 'runtime-profile.json', 'interpreter.json', 'source-manifest.json',
                          'supplemental-notices.json', 'tokenizer_overlay.py', 'chatterbox-LICENSE.txt',
                          'fixture_en.txt'))
# Reused unchanged from the reviewed, completed D-95 run (its source receipt); read in place, never copied or edited.
REUSED = {'runtime-profile.json': 'docs/proposals/2026-11-07-eager-tts-trial.json',
          'interpreter.json': 'scripts/spikes/kaggle_eager_trial/interpreter.json',
          'source-manifest.json': 'scripts/spikes/kaggle_eager_trial/source-manifest.json',
          'supplemental-notices.json': 'scripts/spikes/kaggle_eager_trial/supplemental-notices.json',
          'collect_env.py': 'scripts/spikes/kaggle_env_audit/collect_env.py'}
REUSED_SHA256 = {'runtime-profile.json': 'b2d4ffdd0cecff1df339c2d25c60370f080ec082b5faee6a9e861f0f9b7b496d',
                 'interpreter.json': '466b4ba852023f97885403a694c580c9e49c853943c531b4586003810c482b40',
                 'source-manifest.json': 'e6c1cfc9e3bdb205f3f8b3fa178ceab7add594eb35d1f713408e3edb7d546cd2',
                 'supplemental-notices.json': 'a0319e16953da8173bbe334313dec5ebdd03c824ec609b1e262fb2f4a35e4cae',
                 'collect_env.py': '20ad48207fc43a78c703dff59051e72e03688ceb6e6bfb108a2f19bcb38ac3bf'}
PROFILE = 'docs/proposals/2026-11-16-v3-longform-timing.json'
OVERLAY_GENERATOR = 'scripts/spikes/tts_qualification/v3_overlay.py'
OVERLAY_SOURCES = 'scripts/spikes/tts_qualification/upstream/chatterbox'
OVERLAY_TARGET = 'chatterbox/models/tokenizers/tokenizer.py'
EXCLUDED = frozenset(('triton', 'pykakasi', 'gradio', 'spacy-pkuseg'))
MODEL_ID = 'ResembleAI/chatterbox'
MODEL_REVISION = '5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18'
MODEL_BYTES = 3207031761
LOADER = 'ChatterboxMultilingualTTS.from_local(path, device="cuda", t3_model="v3")'
VOCAB_FILE = 'grapheme_mtl_merged_expanded_v1.json'
MODEL_FILES = frozenset(('conds.pt', VOCAB_FILE, 's3gen.pt', 't3_mtl23ls_v3.safetensors', 've.pt'))
# Hash only: SHA256 of the UTF-8 fixture lines joined by one newline (the D-91/D-95 scheme).
# The text itself is embedded as its own reviewed source, read in place from FIXTURE_PATH.
FIXTURE_PATH = 'scripts/spikes/kaggle_v3_longform/fixture_en.txt'
FIXTURE_SHA256 = '339a43a868baf7302594a9f129f62e0b80610576095482a6e21d2babd0fc3a73'
FIXTURE_LINES = 80
SEED_RULE = 'seed = 3000 + zero-based line index'
GENERATION_DEADLINE_S = 700
RETURNED_WAV_INDICES = [0, 13, 26, 39, 52, 65, 79]


def generate_overlay():
    """Run the reviewed generator on the pinned upstream sources; return (overlay text, MIT LICENSE text)."""
    spec = importlib.util.spec_from_file_location('voxshift_v3_overlay', REPO/OVERLAY_GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as scratch:
        path = module.prepare_overlay(REPO/OVERLAY_SOURCES, Path(scratch)/'overlay')
        return (path.read_bytes().decode('utf-8'),
                (path.parent/module.OUTPUT_LICENSE).read_bytes().decode('utf-8'))


def load_sources():
    """The eleven reviewed text sources, read from their reviewed locations."""
    root = Path(__file__).resolve().parent
    sources = {name:(root/name).read_bytes().decode('utf-8') for name in ('run_trial.py', 'worker.py')}
    sources.update({name:(REPO/path).read_bytes().decode('utf-8') for name,path in REUSED.items()})
    sources['profile.json'] = (REPO/PROFILE).read_bytes().decode('utf-8')
    sources['fixture_en.txt'] = (REPO/FIXTURE_PATH).read_bytes().decode('utf-8')
    sources['tokenizer_overlay.py'], sources['chatterbox-LICENSE.txt'] = generate_overlay()
    return sources


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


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


def _validate_v3(own, sources):
    """D-98 additions: evidence identities, model files, tokenizer overlay and long-form fixture pins."""
    evidence = {x.get('path'):x.get('sha256') for x in own.get('evidence_inputs', []) if isinstance(x, dict)}
    _require(evidence.get(REUSED['runtime-profile.json']) == _digest(sources['runtime-profile.json'])
             and evidence.get(OVERLAY_GENERATOR) == hashlib.sha256((REPO/OVERLAY_GENERATOR).read_bytes()).hexdigest()
             and evidence.get(OVERLAY_SOURCES+'/manifest.json')
                 == hashlib.sha256((REPO/OVERLAY_SOURCES/'manifest.json').read_bytes()).hexdigest()
             and sum(isinstance(x, dict) and x.get('path') == FIXTURE_PATH for x in own['evidence_inputs']) == 1
             and evidence.get(FIXTURE_PATH) == hashlib.sha256((REPO/FIXTURE_PATH).read_bytes()).hexdigest(),
             'evidence_identity_mismatch')
    _require(own.get('policy', {}).get('new_runtime_components') == [], 'runtime_scope_changed')
    model = own.get('model', {})
    files = model.get('files', [])
    _require(model.get('model_id') == MODEL_ID and model.get('revision') == MODEL_REVISION
             and model.get('loader') == LOADER and isinstance(files, list) and len(files) == 5
             and all(isinstance(x, dict) for x in files)
             and {x.get('path') for x in files} == MODEL_FILES, 'model_identity_changed')
    for item in files:
        lfs = item.get('upstream_lfs_sha256')
        # Four LFS files: full SHA256. The one non-LFS vocabulary: byte size and git blob SHA-1.
        _require(type(item.get('bytes')) is int and 0 < item['bytes'] <= 2*1024**3
                 and isinstance(item.get('git_blob_sha1'), str)
                 and re.fullmatch(r'[a-f0-9]{40}', item['git_blob_sha1']) is not None
                 and (lfs is None if item['path'] == VOCAB_FILE else _sha(lfs)), 'model_file_invalid')
    _require(sum(x['bytes'] for x in files) == model.get('model_bytes') == MODEL_BYTES, 'model_file_invalid')
    overlay = own.get('runtime', {}).get('tokenizer_overlay', {})
    _require(overlay.get('installed_target') == OVERLAY_TARGET and overlay.get('languages') == ['tr', 'en'],
             'overlay_scope_changed')
    generated, notice = generate_overlay()
    manifest = json.loads((REPO/OVERLAY_SOURCES/'manifest.json').read_text())['files']
    # The embedded overlay must equal what the reviewed generator produces from the pinned sources
    # AND the profile value; the profile's "before" hash must be the pinned upstream tokenizer.
    _require(sources['tokenizer_overlay.py'] == generated
             and _digest(generated) == overlay.get('overlay_sha256')
             and overlay.get('required_installed_sha256_before_replacement') == manifest['tokenizer.py.txt']['sha256']
             and json.loads(sources['source-manifest.json']).get('models/tokenizers/tokenizer.py')
                 == manifest['tokenizer.py.txt']['sha256'], 'overlay_identity_mismatch')
    _require(sources['chatterbox-LICENSE.txt'] == notice and _digest(notice) == manifest['LICENSE']['sha256']
             and 'MIT License' in notice, 'overlay_license_mismatch')
    fixture = own.get('fixture', {})
    pinned = fixture.get('english_longform')
    _require(fixture.get('voice') == 'built-in conds.pt' and fixture.get('cloning') is False
             and fixture.get('external_media') is False and fixture.get('warmup_seed') == 1000
             and fixture.get('labels') == ['AI-generated TTS test'] and fixture.get('watermark_baseline') is None
             and fixture.get('language') == 'en' and isinstance(pinned, dict)
             and pinned.get('path') == FIXTURE_PATH and pinned.get('lines') == FIXTURE_LINES
             and pinned.get('seed_rule') == SEED_RULE and pinned.get('text_set_sha256') == FIXTURE_SHA256
             and type(fixture.get('generation_deadline_seconds')) is int
             and fixture['generation_deadline_seconds'] == GENERATION_DEADLINE_S
             and fixture.get('returned_wav_line_indices') == RETURNED_WAV_INDICES, 'fixture_identity_mismatch')
    # The embedded fixture source must be the repository file, byte for byte, and hash to the pinned set:
    # exactly 80 lines (one final newline is not a line), SHA256 of the lines joined by one newline.
    text = sources['fixture_en.txt']
    lines = text.split('\n')
    if lines[-1] == '':
        lines.pop()
    _require(text.encode('utf-8') == (REPO/FIXTURE_PATH).read_bytes() and len(lines) == FIXTURE_LINES
             and all(line and line == line.strip() and all(ord(c) >= 32 for c in line) for line in lines)
             and _digest('\n'.join(lines)) == FIXTURE_SHA256, 'fixture_identity_mismatch')


def _validate(sources):
    _require(set(sources) == SOURCE_NAMES, 'unexpected_source_files')
    _require(all(isinstance(s, str) for s in sources.values()), 'source_text_required')
    _require(sum(len(s.encode('utf-8')) for s in sources.values()) <= 512*1024, 'source_size_exceeded')
    for name in ('run_trial.py', 'worker.py', 'collect_env.py', 'tokenizer_overlay.py'):
        compile(sources[name], name, 'exec', dont_inherit=True)
    _require(all(_digest(sources[name]) == digest for name,digest in REUSED_SHA256.items()),
             'reused_evidence_changed')
    own = json.loads(sources['profile.json'])
    _require(own.get('owner_approved') is True and own.get('owner_decision') == 'D-98',
             'd98_approval_required')
    _validate_v3(own, sources)
    # Everything below validates the reused D-95 runtime profile exactly as the D-95 packager did;
    # only the limits come from the D-98 profile (8 GiB aggregate, model bytes, seven returned WAVs).
    profile = json.loads(sources['runtime-profile.json'])
    _require(profile.get('owner_approved') is True and profile.get('owner_decision') == 'D-95',
             'd95_runtime_profile_required')
    policy = profile.get('policy', {})
    components = policy.get('additional_gcc_components', [])
    _require(len(components) == 4 and all(x.get('owner_scope_approved') is True for x in components)
             and policy.get('triton_omission_approved') is True, 'component_approval_required')
    _require(sorted(x.get('package', '') for x in components) == ['scikit-learn', 'scipy', 'scipy', 'torch']
             and len({x.get('path') for x in components}) == 4
             and all(_relative(x.get('path')) and _sha(x.get('sha256')) and _sha(x.get('artifact_sha256'))
                     for x in components), 'component_inventory_invalid')
    limits = own.get('limits', {})
    expected = {'private': True, 'personal_use_only': True, 'visible_gpu_count': 1,
                'gpu': 'Tesla T4', 'cuda_visible_devices': '0', 'outer_session_seconds': 1200,
                'explicit_download_limit_bytes': 8*1024**3, 'model_bytes': MODEL_BYTES,
                'minimum_initial_free_scratch_bytes': 16*1024**3,
                'minimum_remaining_free_scratch_bytes': 2*1024**3,
                'maximum_returned_bytes': 32*1024**2, 'maximum_returned_wavs': len(RETURNED_WAV_INDICES),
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
    reuse = own.get('runtime', {})
    _require(reuse.get('artifact_count') == 93 and reuse.get('artifact_bytes') == runtime['artifact_bytes']
             and reuse.get('python_version') == '3.11.16'
             and reuse.get('chatterbox_source') == runtime.get('chatterbox_source')
             and reuse.get('omitted_artifact') == runtime.get('omitted_artifact')
             and set(reuse.get('excluded_distributions', [])) == EXCLUDED, 'runtime_reuse_mismatch')
    known = (runtime['artifact_bytes'] + runtime['chatterbox_source']['bytes'] + MODEL_BYTES
             + sum(x['bytes'] for x in runtime['bootstrap_artifacts'] if x['name'] not in names))
    _require(limits.get('known_unique_artifact_and_model_bytes') == known
             and known + 512*1024**2 <= 8*1024**3, 'download_accounting_invalid')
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

def write_launcher_receipt(output, result):
    # The coordinator reserves these bytes within the unchanged 32 MiB output cap.
    raw = (json.dumps(result, indent=2, allow_nan=False)+'\\n').encode('utf-8')
    if len(raw) > 8192:
        raise RuntimeError('launcher_receipt_budget')
    with (output/'launcher.json').open('xb') as stream:
        stream.write(raw)

def main():
    if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('kaggle_required')
    output = Path('/kaggle/working/voxshift-v3-longform')
    if output.exists() or output.is_symlink():
        raise RuntimeError('fresh_output_required')
    root = Path(tempfile.mkdtemp(prefix='voxshift-v3-source-', dir='/tmp'))
    result = {'schema_version':1, 'kind':'voxshift-v3-longform-launcher', 'decision':'D-98',
              'modules':{k:hashlib.sha256(v.encode('utf-8')).hexdigest() for k,v in SOURCES.items()},
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'returncode':1}
    try:
        for name, source in SOURCES.items():
            (root/name).write_bytes(source.encode('utf-8'))
        command = [sys.executable, '-S', str(root/'run_trial.py'),
                   '--profile', str(root/'profile.json'),
                   '--runtime-profile', str(root/'runtime-profile.json'),
                   '--interpreter', str(root/'interpreter.json'),
                   '--collector', str(root/'collect_env.py'),
                   '--worker', str(root/'worker.py'),
                   '--source-manifest', str(root/'source-manifest.json'),
                   '--supplemental-notices', str(root/'supplemental-notices.json'),
                   '--overlay', str(root/'tokenizer_overlay.py'),
                   '--overlay-license', str(root/'chatterbox-LICENSE.txt'),
                   '--fixture', str(root/'fixture_en.txt'),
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
        write_launcher_receipt(output, result)
    return result['returncode']

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status':'failed', 'error_type':type(error).__name__}))
        raise SystemExit(1)
'''.replace('__SOURCES__', repr(sources))
    compile(code, 'run.py', 'exec')
    metadata = {'id':owner+'/voxshift-v3-longform', 'title':'voxshift-v3-longform',
                'code_file':'run.py', 'language':'python', 'kernel_type':'script',
                'is_private':True, 'enable_gpu':True, 'enable_tpu':False, 'enable_internet':True,
                'dataset_sources':[], 'competition_sources':[], 'model_sources':[], 'kernel_sources':[]}
    receipt = {'notebook':metadata['id'], 'decision':'D-98',
               'source_sha256':hashlib.sha256(code.encode('utf-8')).hexdigest(),
               'modules':{k:_digest(v) for k,v in sources.items()}}
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target/'run.py').write_bytes(code.encode('utf-8'))
    (target/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (target/'source-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.owner, load_sources())))


if __name__ == '__main__':
    main()

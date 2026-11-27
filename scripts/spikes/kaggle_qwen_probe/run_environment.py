#!/usr/bin/env python3
"""Disabled-until-approved Q-50 environment-only Kaggle coordinator.

Adapted from the reviewed V3 coordinator's stdlib isolation/download mechanisms.
No model files, synthesis, source builds, package resolver or binary exports.
The launcher owns every temporary runtime path and all child process lifetimes.
Python audit hooks cover inspected Python network paths, not an OS sandbox.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

GIB = 1024 ** 3
MAX_DOWNLOAD = 4 * GIB
MAX_OUTPUT = 32 * 1024 ** 2
LAUNCHER_RESERVE = 16384
MAX_LOG = 8 * 1024 ** 2
MIN_FREE = 2 * GIB
TIMEOUT = 1150  # Reserve 50 s inside the proposed 1,200 s platform session.
WORKING = Path('/kaggle/working')
SITE_PACKAGES = 'lib/python3.11/site-packages'
SOURCES = frozenset(('run_environment.py', 'environment_contract.py', 'collect_env.py', 'probe.py'))
IDENTITY_KEYS = ('name', 'version', 'filename', 'url', 'bytes', 'sha256')


class RunnerError(Exception):
    """Internal fixed codes; arbitrary exceptions/child logs are never exported."""


FIXED_CODE = re.compile(r'[a-z0-9_]{1,64}')


def failure_code(error):
    """Export only fixed internal codes; anything else becomes a generic label."""
    code = str(error)
    if (isinstance(error, RunnerError) or type(error).__name__ == 'ContractError') and FIXED_CODE.fullmatch(code):
        return code
    return 'unexpected_exception'


def normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def _require(condition, code):
    if not condition:
        raise RunnerError(code)


def read_json(path, limit=28 * 1024 ** 2):
    path = Path(path)
    _require(not path.is_symlink() and path.is_file() and path.stat().st_size <= limit, 'input_file_invalid')
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'duplicate_json_key')
            result[key] = value
        return result
    def invalid(value):
        raise RunnerError('nonfinite_json')
    return json.loads(path.read_bytes(), object_pairs_hook=pairs, parse_constant=invalid)


def write_json(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    _require(len(raw) <= MAX_OUTPUT - 65536, 'json_budget_exceeded')
    Path(path).write_bytes(raw)


def verify_file(path, expected=None):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), 'artifact_file_invalid')
    digest = hashlib.sha256(); size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            size += len(block)
            _require(size <= 2 * GIB, 'artifact_size_exceeded')
            digest.update(block)
    receipt = {'sha256': digest.hexdigest(), 'bytes': size, 'full_hash_verified': expected is not None}
    if expected:
        _require(all(receipt[key] == expected[key] for key in ('sha256', 'bytes')), 'artifact_identity_mismatch')
    return receipt


def _identity(row):
    _require(isinstance(row.get('sha256'), str) and re.fullmatch('[a-f0-9]{64}', row['sha256'])
             and type(row.get('bytes')) is int and 0 < row['bytes'] <= 2 * GIB, 'artifact_identity_invalid')


def check_download_url(url, kind='artifact', redirect=False):
    try:
        parsed = urlsplit(url)
        allowed = {'artifact': {'files.pythonhosted.org'},
                   'interpreter': {'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com'}}[kind]
        _require(parsed.scheme == 'https' and parsed.hostname in allowed and parsed.port in (None, 443)
                 and not parsed.username and not parsed.password and not parsed.fragment
                 and (not parsed.query or redirect), 'download_origin_rejected')
    except (ValueError, KeyError):
        raise RunnerError('download_origin_rejected') from None


class CheckedRedirect(HTTPRedirectHandler):
    def __init__(self, kind):
        self.kind = kind

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_download_url(newurl, self.kind, redirect=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def artifact_plan(profile):
    found = {}; filenames = set()
    for group in ('artifacts', 'bootstrap_artifacts'):
        names = set()
        for row in profile['runtime'][group]:
            name = normalize(row['name'])
            _identity(row); check_download_url(row['url'])
            _require(name not in names and row.get('kind', 'wheel') == 'wheel'
                     and re.fullmatch(r'[A-Za-z0-9_.+%-]+\.whl', row['filename']), 'artifact_plan_invalid')
            names.add(name)
            if name in found:
                _require(name == 'setuptools' and all(row[k] == found[name][k] for k in IDENTITY_KEYS),
                         'artifact_identity_conflict')
            else:
                _require(row['filename'] not in filenames, 'artifact_identity_conflict')
                found[name] = row; filenames.add(row['filename'])
    return list(found.values())


def _archive_path(name):
    _require(isinstance(name, str) and bool(name) and not name.startswith('/') and '\\' not in name
             and len(name) <= 4096 and all(ord(x) >= 32 for x in name), 'interpreter_archive_path_invalid')
    parts = PurePosixPath(name).parts
    _require(bool(parts) and parts[0] == 'python' and '..' not in parts, 'interpreter_archive_path_invalid')
    return Path(*parts)


def safe_extract_python(path, destination, max_bytes=GIB, resource_check=None):
    """Extract pinned CPython TAR after rejecting devices, escapes and huge members."""
    destination.mkdir(exist_ok=False)
    root = destination.resolve(); entries = []; seen = set(); expanded = 0
    with tarfile.open(path, 'r:gz') as archive:
        for item in archive:
            if resource_check: resource_check()
            relative = _archive_path(item.name)
            _require(relative not in seen and len(entries) < 30000, 'interpreter_archive_duplicate_or_count')
            seen.add(relative)
            _require(item.isfile() or item.isdir() or item.issym() or item.islnk(), 'interpreter_archive_type_invalid')
            _require(item.size >= 0, 'interpreter_archive_size_invalid')
            expanded += item.size
            _require(expanded <= max_bytes, 'interpreter_expansion_budget')
            entries.append((item, relative))
        for item, relative in entries:
            if resource_check: resource_check()
            target = root / relative
            if item.isdir(): target.mkdir(parents=True, exist_ok=True)
            elif item.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as source, target.open('xb') as output:
                    remaining = item.size
                    while remaining:
                        if resource_check: resource_check()
                        chunk = source.read(min(1024 ** 2, remaining))
                        _require(bool(chunk), 'interpreter_archive_truncated')
                        output.write(chunk); remaining -= len(chunk)
                target.chmod(0o755 if item.mode & 0o111 else 0o644)
        for item, relative in entries:
            if resource_check: resource_check()
            if not (item.issym() or item.islnk()): continue
            target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
            _require(bool(item.linkname) and not item.linkname.startswith('/') and '\\' not in item.linkname,
                     'interpreter_link_invalid')
            referent = target.parent / item.linkname if item.issym() else root / _archive_path(item.linkname)
            try: referent.resolve().relative_to(root)
            except (ValueError, RuntimeError): raise RunnerError('interpreter_link_escape') from None
            if item.issym(): target.symlink_to(item.linkname)
            elif referent.is_file() and not referent.is_symlink(): os.link(referent, target)
            else: raise RunnerError('interpreter_hardlink_invalid')
        for item, relative in entries:
            if item.issym():
                try: (root / relative).resolve(strict=True).relative_to(root)
                except (ValueError, RuntimeError, OSError): raise RunnerError('interpreter_link_invalid') from None
    return {'member_count': len(entries), 'expanded_bytes': expanded}


SETUP_GUARD = '''import os, socket, sys
def _audit(event, args):
    blocked = event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr")
    if event in ("socket.connect", "socket.sendto") and args:
        blocked = getattr(args[0], "family", None) in (socket.AF_INET, socket.AF_INET6)
    if blocked:
        with open(os.environ["VOXSHIFT_NETWORK_GUARD_LOG"], "a") as stream: stream.write("blocked\\n")
        raise RuntimeError("setup_network_blocked")
sys.addaudithook(_audit)
'''


def subprocess_environment(scratch, inherited):
    env = {key: inherited[key] for key in ('PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if key in inherited}
    env.update(HOME=str(scratch / 'home'), TMPDIR=str(scratch / 'tmp'),
               XDG_CACHE_HOME=str(scratch / 'cache'), PIP_CACHE_DIR=str(scratch / 'pip-cache'),
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX='1', PIP_NO_INPUT='1',
               PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HOME=str(scratch / 'hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', CUDA_VISIBLE_DEVICES='0', TOKENIZERS_PARALLELISM='false',
               UV_OFFLINE='1', UV_PYTHON_DOWNLOADS='never',
               VOXSHIFT_NETWORK_GUARD_LOG=str(scratch / 'network-attempts.txt'))
    return env


class Session:
    def __init__(self, scratch, deadline):
        self.scratch = scratch; self.deadline = deadline; self.downloaded_bytes = 0; self.stages = []
        self.env = subprocess_environment(scratch, os.environ)
        for name in ('home', 'tmp', 'cache', 'pip-cache', 'hf', 'artifacts'):
            (scratch / name).mkdir(exist_ok=True)

    def remaining(self):
        left = self.deadline - time.monotonic()
        _require(left > 0, 'session_deadline_exceeded')
        return left

    def space(self):
        _require(shutil.disk_usage(self.scratch).free >= MIN_FREE, 'scratch_headroom_exhausted')

    def run(self, label, command, capture=False):
        self.remaining(); self.space(); started = time.monotonic()
        log = self.scratch / 'stage.log'
        with log.open('wb') as stream:
            # Deliberately remain in launcher's child group: timeout kills descendants too.
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                     env=self.env, cwd=self.scratch, start_new_session=False)
            try:
                while child.poll() is None:
                    self.remaining(); self.space()
                    _require(log.stat().st_size <= MAX_LOG, 'child_log_budget_exceeded')
                    time.sleep(min(.2, self.remaining()))
            except BaseException:
                child.kill(); child.wait(); raise
        self.stages.append({'stage': label, 'seconds': round(time.monotonic() - started, 3),
                            'exit_code': child.returncode})
        _require(not (self.scratch / 'network-attempts.txt').exists(), 'hidden_setup_network_attempt')
        _require(child.returncode == 0, 'child_stage_failed')
        _require(log.stat().st_size <= MAX_LOG, 'child_log_budget_exceeded')
        if capture:
            _require(log.stat().st_size <= 65536, 'child_capture_budget_exceeded')
            text = log.read_text(); log.unlink(); return child.returncode, text
        log.unlink(); return child.returncode

    def fetch(self, row, target, kind='artifact'):
        self.remaining(); self.space(); _identity(row); check_download_url(row['url'], kind)
        _require(self.downloaded_bytes + row['bytes'] <= MAX_DOWNLOAD, 'download_budget_exceeded')
        _require(not target.exists(), 'artifact_already_present')
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(); size = 0
        opener = build_opener(CheckedRedirect(kind))
        try:
            request = Request(row['url'], headers={'User-Agent': 'VoxShift-Q50-environment/1'})
            with opener.open(request, timeout=min(30, self.remaining())) as response, target.open('xb') as stream:
                check_download_url(response.url, kind, redirect=True)
                while True:
                    self.remaining(); self.space(); chunk = response.read(1024 ** 2)
                    if not chunk: break
                    size += len(chunk); self.downloaded_bytes += len(chunk)
                    _require(size <= row['bytes'] and self.downloaded_bytes <= MAX_DOWNLOAD, 'download_budget_exceeded')
                    digest.update(chunk); stream.write(chunk)
            _require(size == row['bytes'] and digest.hexdigest() == row['sha256'], 'download_identity_mismatch')
        except BaseException:
            target.unlink(missing_ok=True); raise
        return {'sha256': digest.hexdigest(), 'bytes': size, 'full_hash_verified': True}


def output_budget(root, limit=MAX_OUTPUT):
    """Safe to call while a child is still writing JSON; no partial-file parsing."""
    total = 0
    for number, path in enumerate(root.rglob('*')):
        _require(number < 10000 and not path.is_symlink(), 'output_path_rejected')
        if path.is_dir(): continue
        _require(path.is_file(), 'output_path_rejected')
        total += path.stat().st_size
        _require(total <= limit, 'output_budget_exceeded')
        _require(path.suffix in ('.txt', '.json'), 'output_format_rejected')
    return total


def validate_outputs(root, limit=MAX_OUTPUT):
    total = output_budget(root, limit)
    for path in root.rglob('*'):
        if not path.is_file(): continue
        try:
            raw = path.read_text(encoding='utf-8')
            _require('\x00' not in raw, 'output_text_invalid')
            if path.suffix == '.json': read_json(path)
        except (UnicodeError, ValueError): raise RunnerError('output_text_invalid') from None
    return total


def verify_overlay(root, manifest):
    root = Path(root)
    _require(root.is_absolute() and root.resolve() == root and root.is_dir(), 'overlay_root_invalid')
    actual = {}
    for path in root.rglob('*'):
        _require(not path.is_symlink(), 'overlay_path_invalid')
        if path.is_dir(): continue
        _require(path.is_file() and path.stat().st_size <= 1024 ** 2, 'overlay_file_invalid')
        actual[path.relative_to(root).as_posix()] = verify_file(path)['sha256']
    _require(actual == manifest, 'overlay_identity_changed')
    return actual


def verify_notices(profile):
    root = Path(__file__).resolve().parent
    notices = profile['environment_preparation'].get('notice_files', {})
    result = {}; total = 0
    _require(isinstance(notices, dict) and len(notices) <= 128, 'notice_manifest_invalid')
    for name, expected in notices.items():
        _require(re.fullmatch(r'notices/[A-Za-z0-9_.-]+\.txt', name) is not None, 'notice_path_invalid')
        path = root / name
        _require(path.resolve() == path, 'notice_path_invalid')
        receipt = verify_file(path, expected)
        total += receipt['bytes']
        _require(total <= 4 * 1024 ** 2, 'notice_budget_exceeded')
        text = path.read_text(encoding='utf-8')
        _require('\x00' not in text, 'notice_text_invalid')
        result[name] = receipt
    return result


def verify_bound_inputs(args, profile):
    prepared = profile['environment_preparation']; expected = prepared['source_files']
    _require(set(expected) == SOURCES, 'source_manifest_changed')
    source_root = Path(__file__).resolve().parent
    paths = {'runner': Path(__file__), 'contract': source_root / 'environment_contract.py',
             'collector': Path(args.collector), 'probe': Path(args.probe),
             'baseline': Path(args.baseline), 'profile': Path(args.profile)}
    result = {}
    for label, path in paths.items():
        _require(path.is_absolute() and path.resolve() == path, 'input_path_invalid')
        result[label] = verify_file(path)
        if label in ('runner', 'contract', 'collector', 'probe'):
            _require(result[label]['sha256'] == expected[path.name], 'source_identity_changed')
    _require(result['baseline']['sha256'] == prepared['baseline_sha256'], 'baseline_identity_changed')
    verify_overlay(args.overlay, profile['source']['overlay']['files'])
    result['notices'] = verify_notices(profile)
    return result


def load_contract():
    path = Path(__file__).resolve().parent / 'environment_contract.py'
    spec = importlib.util.spec_from_file_location('qwen_environment_contract', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def install_environment(session, profile, result):
    runtime = profile['runtime']; interpreter = runtime['interpreter']
    archive = session.scratch / 'artifacts' / interpreter['filename']
    def resources(): session.remaining(); session.space()
    extracted = safe_extract_python(archive, session.scratch / 'interpreter', resource_check=resources)
    base = session.scratch / 'interpreter' / _archive_path(interpreter['executable_relpath'])
    executable = verify_file(base)
    _require(executable['sha256'] == interpreter['expected_executable_sha256'], 'interpreter_executable_changed')
    prefix = session.scratch / 'venv'
    session.run('create_environment', [str(base), '-I', '-S', '-B', '-c', SETUP_GUARD +
                '\nimport venv; venv.EnvBuilder(with_pip=False).create(sys.argv[1])', str(prefix)])
    python = prefix / 'bin/python'
    _, version = session.run('check_python', [str(python), '-I', '-S', '-B', '-c',
                'import sys;print(".".join(map(str,sys.version_info[:3])))'], capture=True)
    _require(version.strip() == '3.11.16', 'python_version_changed')
    rows = artifact_plan(profile)
    pip = next(row for row in rows if row['name'] == 'pip')
    command = SETUP_GUARD + '\nimport runpy; wheel=sys.argv.pop(1);sys.path.insert(0,wheel);runpy.run_module("pip",run_name="__main__")'
    session.run('install_offline_wheels', [str(python), '-I', '-S', '-B', '-c', command,
        str(session.scratch / 'artifacts' / pip['filename']), 'install', '--prefix', str(prefix),
        '--ignore-installed', '--no-index', '--no-deps', '--no-compile', '--only-binary=:all:',
        '--disable-pip-version-check', *[str(session.scratch / 'artifacts' / row['filename']) for row in rows]])
    result['interpreter'] = {'version': '3.11.16', 'executable': executable, 'extraction': extracted,
                             'system_libraries_covered': False}
    return python


def verify_installed_tree(root, report, profile, artifact_root):
    """RECORD alone cannot detect unrecorded Python/startup files; scan the site too.

    No site hooks are executed: all later processes also use -S and explicit paths.
    Bind generated direct_url metadata to the exact locally hash-verified wheel.
    """
    root = Path(root); site = root / SITE_PACKAGES
    recorded = set(); verified_bytecode = set()
    wheels = {normalize(row['name']): row for row in artifact_plan(profile)}
    for dist in report['distributions']:
        for row in dist['record']['entries']:
            path = PurePosixPath(row['path'])
            _require(not path.is_absolute() and '..' not in path.parts, 'installed_path_invalid')
            if path.as_posix().startswith(SITE_PACKAGES + '/'): recorded.add(path.as_posix())
            # A wheel may ship bytecode in its own RECORD (numpy 1.26.4 does); the
            # collector has hash-verified it and the baseline pins it.
            if path.suffix == '.pyc' and row.get('status') == 'verified':
                verified_bytecode.add(path.as_posix())
        metadata = root / dist['metadata_directory']; wheel = wheels[normalize(dist['name'])]
        direct = read_json(metadata / 'direct_url.json', 65536)
        archive = direct.get('archive_info', {})
        _require(set(direct) == {'archive_info', 'url'} and set(archive) <= {'hash', 'hashes'}
                 and archive.get('hashes') == {'sha256': wheel['sha256']}
                 and archive.get('hash', 'sha256=' + wheel['sha256']) == 'sha256=' + wheel['sha256']
                 and direct.get('url') == (artifact_root / wheel['filename']).as_uri(), 'installed_direct_source_changed')
    observed = set()
    for index, path in enumerate(site.rglob('*')):
        _require(index < 200000 and not path.is_symlink(), 'installed_tree_invalid')
        if path.is_dir(): continue
        _require(path.is_file(), 'installed_tree_invalid')
        relative = path.relative_to(root).as_posix(); observed.add(relative)
        _require(path.name not in ('sitecustomize.py', 'usercustomize.py')
                 and (path.suffix != '.pyc' or relative in verified_bytecode),
                 'installed_startup_or_bytecode_rejected')
    _require(observed == recorded, 'installed_unrecorded_or_missing_file')
    return {'site_file_count': len(observed), 'unrecorded_files': 0,
            'recorded_bytecode_files': len(verified_bytecode & observed),
            'site_initialization_disabled': True, 'direct_sources_verified': len(wheels)}


DEPENDENCY_CHECK = '''import hashlib, importlib.metadata as md, json, re
from packaging.requirements import Requirement
from packaging.markers import default_environment
norm=lambda name:re.sub(r"[-_.]+","-",name).lower()
items=list(md.distributions()); installed={norm(d.metadata["Name"]):d.version for d in items}
result={"status":"completed","missing":[],"conflicts":[],"invalid":[],"direct_url_requirements":[]}
environment=default_environment(); environment["extra"]=""
for dist in items:
    name=norm(dist.metadata["Name"])
    for raw in dist.requires or []:
        try:
            req=Requirement(raw)
            if req.marker and not req.marker.evaluate(environment):continue
            dependency=norm(req.name); row={"package":name,"dependency":dependency}
            if dependency not in installed:result["missing"].append(row)
            elif req.specifier and not req.specifier.contains(installed[dependency],prereleases=True):
                result["conflicts"].append({**row,"installed_version":installed[dependency],"specifier":str(req.specifier)})
            if req.url:result["direct_url_requirements"].append({**row,"requirement_sha256":hashlib.sha256(raw.encode()).hexdigest()})
        except Exception:result["invalid"].append({"package":name,"requirement_sha256":hashlib.sha256(raw.encode()).hexdigest()})
with open(sys.argv[1],"w") as stream:json.dump(result,stream,indent=2,allow_nan=False)
'''


def validate_probe(report, profile, inputs):
    versions = {normalize(row['name']): row['version'] for row in artifact_plan(profile)}
    _require(report.get('schema_version') == 1 and report.get('kind') == 'voxshift-qwen-environment-probe'
             and report.get('status') == 'completed' and report.get('profile_sha256') == inputs['profile']['sha256']
             and report.get('probe_sha256') == inputs['probe']['sha256']
             and report.get('owner_decision') == profile['owner_decision']
             and report.get('source_revision') == profile['source']['revision']
             and report.get('versions') == versions
             and report.get('overlay_files') == profile['source']['overlay']['files'], 'probe_identity_changed')
    for key in ('model_loaded', 'inference_run', 'perth_constructed', 'watermark_verified', 'production_cleared'):
        _require(report.get(key) is False, 'probe_scope_changed')
    _require(report.get('network') == {'blocked_calls': 0}, 'probe_guard_attempt')
    execution = report.get('execution', {})
    _require(report.get('denied_calls') == [], 'probe_guard_attempt')
    absence = {'triton_absence_checks': 10000, 'excluded_absence_checks': 10000, 'subprocess_absence_checks': 10}
    _require(set(execution) == {'compiler_attempts', 'model_load_attempts', 'hub_calls', *absence}
             and all(type(value) is int and (0 <= value <= absence[key] if key in absence else value == 0)
                     for key, value in execution.items()), 'probe_guard_attempt')
    hardware = report.get('hardware', {})
    expected = {'gpu': 'Tesla T4', 'visible_devices': 1, 'compute_capability': [7, 5], 'dtype': 'float16',
                'sdpa_backend': 'math', 'finite_cuda_tensor': True, 'finite_cuda_sdpa': True}
    _require(all(hardware.get(key) == value for key, value in expected.items()), 'probe_gpu_changed')
    seconds = report.get('total_seconds')
    _require(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds <= 120, 'probe_timing_invalid')


def return_probe_failure(probe_output, output, result):
    """Keep a failed probe's bounded fixed-code report; never raises or masks the original error."""
    try:
        _require({p.name for p in Path(probe_output).iterdir()} == {'probe.json'}, 'probe_report_unavailable')
        validate_outputs(probe_output, 65536)
        report = read_json(Path(probe_output) / 'probe.json', 65536)
    except Exception:
        result['probe_error'] = 'probe_report_unavailable'
        return
    error = report.get('error') if isinstance(report, dict) else None
    if (report.get('kind') == 'voxshift-qwen-environment-probe' and report.get('status') == 'failed'
            and isinstance(error, str) and FIXED_CODE.fullmatch(error)):
        result['probe_error'] = error
        try: shutil.copyfile(Path(probe_output) / 'probe.json', output / 'probe-failure.json')
        except OSError: result['probe_error_copy_failed'] = True
    else:
        result['probe_error'] = 'unexpected_probe_report'


def execute_environment(args, profile, baseline, contract, session, probe_output, output, inputs, result):
    notice_bytes = 0
    for name, receipt in inputs.get('notices', {}).items():
        target = output / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).resolve().parent / name, target)
        notice_bytes += receipt['bytes']
    result['supplemental_notices'] = inputs.get('notices', {})
    _, gpu = session.run('gpu_inventory', ['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version',
                                         '--format=csv,noheader,nounits'], capture=True)
    rows = [line.split(',') for line in gpu.strip().splitlines()]
    _require(bool(rows) and all(len(row) == 4 and row[1].strip() == 'Tesla T4' for row in rows)
             and rows[0][0].strip() == '0', 'gpu_reference_changed')
    result['allocated_gpus'] = [{'index': int(row[0]), 'name': row[1].strip(), 'memory_mib': int(row[2]),
                                'driver': row[3].strip()} for row in rows]
    result['visible_gpu_index'] = 0
    interpreter = profile['runtime']['interpreter']; _identity(interpreter)
    receipt = session.fetch(interpreter, session.scratch / 'artifacts' / interpreter['filename'], 'interpreter')
    result['interpreter_archive'] = receipt
    for row in artifact_plan(profile):
        receipt = session.fetch(row, session.scratch / 'artifacts' / row['filename'])
        result['artifacts'].append({key: row[key] for key in ('name', 'version', 'filename')})
        result['artifacts'][-1].update(receipt)
    python = install_environment(session, profile, result)
    site = session.scratch / 'venv' / SITE_PACKAGES
    audit = output / 'installed-audit'
    session.run('collect_environment', [str(python), '-I', '-S', '-B', str(args.collector),
        '--env-root', str(session.scratch / 'venv'), '--site-packages', str(site), '--output', str(audit),
        '--max-output-bytes', str(MAX_OUTPUT - 2 * 1024 ** 2 - notice_bytes)])
    report = read_json(audit / 'environment.json')
    result['installed_audit'] = contract.validate_environment(report, profile, baseline)
    result['installed_tree'] = verify_installed_tree(session.scratch / 'venv', report, profile,
                                                    session.scratch / 'artifacts')
    result['environment_verified'] = True
    dep_code = SETUP_GUARD + '\nsys.path.insert(0,sys.argv.pop(1))\n' + DEPENDENCY_CHECK
    session.run('dependency_audit', [str(python), '-I', '-S', '-B', '-c', dep_code, str(site),
                                   str(output / 'dependencies.json')])
    dependencies = read_json(output / 'dependencies.json')
    contract.validate_dependencies(dependencies, profile)
    result['dependencies_verified'] = True
    verify_overlay(args.overlay, profile['source']['overlay']['files'])
    # -S prevents .pth/sitecustomize from running; explicit audited site path still lets
    # importlib.metadata find exactly the audited distributions. Guard before runpy.
    probe_code = SETUP_GUARD + '\nimport runpy;sys.path.insert(0,sys.argv.pop(1));p=sys.argv.pop(1);sys.argv[0]=p;runpy.run_path(p,run_name="__main__")'
    try:
        session.run('environment_probe', [str(python), '-I', '-S', '-B', '-c', probe_code, str(site), str(args.probe),
            '--profile', str(args.profile), '--overlay', str(args.overlay), '--output', str(probe_output)])
    except BaseException:
        if probe_output.is_dir(): return_probe_failure(probe_output, output, result)
        raise
    _require({path.name for path in probe_output.iterdir()} == {'probe.json'}, 'probe_output_changed')
    validate_outputs(probe_output, 65536)
    probe = read_json(probe_output / 'probe.json', 65536)
    validate_probe(probe, profile, inputs)
    shutil.copyfile(probe_output / 'probe.json', output / 'probe.json')
    result['probe_passed'] = True


def require_remote():
    _require(platform.system() == 'Linux' and platform.machine() == 'x86_64'
             and WORKING == Path('/kaggle/working') and WORKING.is_dir(), 'kaggle_linux_x86_64_required')


def supervise_child(command, env, scratch, deadline):
    log = scratch / 'launcher-child.log'
    with log.open('wb') as stream:
        child = subprocess.Popen(command, env=env, cwd=scratch, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                _require(time.monotonic() < deadline, 'session_deadline_exceeded')
                _require(log.stat().st_size <= MAX_LOG, 'child_log_budget_exceeded')
                if (scratch / 'returned').is_dir(): output_budget(scratch / 'returned', MAX_OUTPUT - 65536)
                time.sleep(.2)
            _require(child.returncode == 0, 'environment_child_failed')
            return child.returncode
        finally:
            # Also kill descendants if their immediate parent exited first.
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()


def _child(args):
    scratch = Path(args.owned_scratch); output = scratch / 'returned'; started = time.monotonic()
    result = {'schema_version': 1, 'kind': 'voxshift-qwen-environment-run', 'status': 'failed',
              'artifacts': [], 'environment_verified': False, 'probe_passed': False,
              'model_loaded': False, 'inference_run': False, 'production_cleared': False}
    session = None
    try:
        require_remote()
        _require(scratch.is_absolute() and scratch.resolve() == scratch and scratch.parent == Path('/tmp').resolve()
                 and scratch.name.startswith('voxshift-qwen-env-') and scratch.is_dir(), 'owned_scratch_invalid')
        marker = read_json(scratch / 'owner.json', 4096)
        _require(marker['parent_pid'] == os.getppid() and marker['probe_output'] == str(args.probe_output)
                 and marker['deadline'] == args.deadline, 'scratch_owner_changed')
        _require(args.probe_output == WORKING / (scratch.name + '-probe') and not args.probe_output.exists(),
                 'probe_output_not_fresh')
        output.mkdir()
        profile = read_json(args.profile); inputs = verify_bound_inputs(args, profile)
        contract = load_contract(); contract.validate_profile(profile)
        baseline = read_json(args.baseline)
        session = Session(scratch, args.deadline)
        execute_environment(args, profile, baseline, contract, session, args.probe_output, output, inputs, result)
        result.update(status='completed', profile_sha256=inputs['profile']['sha256'],
                      owner_decision=profile['owner_decision'])
    except BaseException as error:
        result['error'] = 'environment_stage_failed'
        result['error_code'] = failure_code(error)
    finally:
        if output.is_dir():
            result['seconds'] = round(time.monotonic() - started, 3)
            if session: result.update(downloaded_bytes=session.downloaded_bytes, stages=session.stages)
            write_json(output / 'run.json', result)
    return 0 if result['status'] == 'completed' else 1


def run_environment(args):
    started = time.monotonic(); output = Path(args.output)
    if not output.is_absolute() or output.parent != WORKING or output.resolve() != output or output.exists():
        return 1
    output.mkdir()
    result = {'schema_version': 1, 'kind': 'voxshift-qwen-environment-run', 'status': 'failed',
              'model_loaded': False, 'inference_run': False, 'production_cleared': False,
              'scratch_removed': True, 'probe_output_removed': True}
    scratch = None; probe_output = None; gate_passed = False
    try:
        require_remote(); profile = read_json(args.profile)
        inputs = verify_bound_inputs(args, profile)
        contract = load_contract(); contract.validate_profile(profile)
        read_json(args.baseline)  # Validate before creating runtime scratch.
        gate_passed = True
        scratch = Path(tempfile.mkdtemp(prefix='voxshift-qwen-env-', dir='/tmp')).resolve()
        probe_output = WORKING / (scratch.name + '-probe')
        _require(not probe_output.exists(), 'probe_output_not_fresh')
        deadline = started + TIMEOUT
        write_json(scratch / 'owner.json', {'parent_pid': os.getpid(), 'probe_output': str(probe_output), 'deadline': deadline})
        command = [sys.executable, '-I', '-S', '-B', str(Path(__file__).resolve()),
                   '--profile', str(args.profile), '--baseline', str(args.baseline),
                   '--collector', str(args.collector), '--probe', str(args.probe), '--overlay', str(args.overlay),
                   '--output', str(output), '--owned-scratch', str(scratch),
                   '--probe-output', str(probe_output), '--deadline', str(deadline)]
        supervise_child(command, subprocess_environment(scratch, os.environ), scratch, deadline)
        returned = scratch / 'returned'; validate_outputs(returned, MAX_OUTPUT - 65536)
        result = read_json(returned / 'run.json')
        _require(result.get('status') == 'completed' and result.get('environment_verified') is True
                 and result.get('probe_passed') is True and result.get('profile_sha256') == inputs['profile']['sha256'],
                 'child_receipt_invalid')
        shutil.copytree(returned, output, dirs_exist_ok=True)
    except BaseException:
        # A failed stage can still supply bounded audit evidence and fixed stage
        # labels. Child logs and package binaries are never copied out.
        if scratch and (scratch / 'returned/run.json').is_file():
            try:
                validate_outputs(scratch / 'returned', MAX_OUTPUT - 65536)
                result = read_json(scratch / 'returned/run.json')
                shutil.copytree(scratch / 'returned', output, dirs_exist_ok=True)
            except Exception:
                pass
        result.update(status='failed', error='environment_run_failed' if gate_passed else 'profile_or_input_gate_failed')
    finally:
        if scratch: shutil.rmtree(scratch, ignore_errors=True)
        if probe_output: shutil.rmtree(probe_output, ignore_errors=True)
        result.update(scratch_removed=scratch is None or not scratch.exists(),
                      probe_output_removed=probe_output is None or not probe_output.exists(),
                      launcher_seconds=round(time.monotonic() - started, 3))
        if not result['scratch_removed'] or not result['probe_output_removed']:
            result.update(status='failed', error='cleanup_failed')
        write_json(output / 'run.json', result)
        validate_outputs(output, MAX_OUTPUT - LAUNCHER_RESERVE)
    return 0 if result['status'] == 'completed' else 1


def termination_handler(signum, frame):
    raise RunnerError('launcher_terminated')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'baseline', 'collector', 'probe', 'overlay', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--owned-scratch', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--probe-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    saved = {sig: signal.signal(sig, termination_handler) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return _child(args) if args.owned_scratch else run_environment(args)
    except BaseException:
        return 1
    finally:
        for sig, handler in saved.items(): signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())

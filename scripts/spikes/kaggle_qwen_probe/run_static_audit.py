#!/usr/bin/env python3
"""Q-50: inspect three pinned wheels as ZIP data on private Kaggle CPU scratch.

No package installation/import, model load, inference or license clearance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import stat
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ARTIFACT_ROWS_SHA256 = '85b1f488c6352ffdc87732c3a483fdf2ce10895481d1d078fb6d17ca159cf961'
OUTPUT_NAME = 'voxshift-qwen-wheel-audit'
LIMITS = {
    'session_seconds': 600, 'worker_timeout_seconds': 500,
    'download_limit_bytes': 16*1024**2, 'output_limit_bytes': 32*1024**2,
    'launcher_reserve_bytes': 8192, 'initial_free_bytes': 1024**3,
    'minimum_free_bytes': 512*1024**2, 'export_text_limit_bytes': 16*1024**2,
    'max_expanded_bytes_per_wheel': 128*1024**2, 'max_member_bytes': 8*1024**2,
    'max_entries_per_wheel': 20000, 'gpu_count': 0, 'retry_count': 0,
}


class AuditError(Exception):
    """Fixed diagnostic code only; never return exception/request text."""


def canonical_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_profile(profile, require_approval=True):
    try:
        stage = profile['static_review']
        if profile['kind'] != 'qwen-environment-probe': raise ValueError
        if require_approval and stage.get('owner_approved') is not True:
            raise AuditError('static_execution_authorization_required')
        if (type(stage['run_count']) is not int or stage['run_count'] != 1
                or stage['notebook_slug'] != OUTPUT_NAME or stage['limits'] != LIMITS):
            raise ValueError
        for flag in ('package_installation', 'package_import', 'model_inference', 'enable_gpu', 'enable_tpu'):
            if stage.get(flag) is not False: raise ValueError
        rows = stage['artifacts']
        if canonical_hash(rows) != ARTIFACT_ROWS_SHA256: raise ValueError
        for item in rows: checked_url(item['wheel']['url'])
        return rows
    except AuditError:
        raise
    except (KeyError, TypeError, ValueError):
        raise AuditError('static_profile_scope_changed') from None


def require_remote(system, working):
    if (system != 'Linux' or working != Path('/kaggle/working')
            or not working.is_dir() or working.is_symlink()):
        raise AuditError('kaggle_linux_required')


def source_root(profile_path):
    root = profile_path.parent
    if (not profile_path.is_absolute() or profile_path.name != 'profile.json'
            or profile_path.is_symlink() or not profile_path.is_file()
            or root.resolve() != root or root.parent != Path('/tmp').resolve()
            or not root.name.startswith('voxshift-qwen-audit-source-')):
        raise AuditError('launcher_owned_source_required')
    return root


def checked_url(url):
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != 'https' or parsed.hostname != 'files.pythonhosted.org'
                or parsed.port not in (None, 443) or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError
    except (TypeError, ValueError):
        raise AuditError('download_origin_rejected') from None
    return url


class CheckedRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        # Exact immutable PyPI file URLs need no redirect. Reject before urllib
        # reads a redirect body outside the archive-byte accounting loop.
        raise AuditError('download_redirect_rejected')


def open_response(url):
    request = Request(checked_url(url), headers={'User-Agent': 'VoxShift-Phase0-StaticQwenAudit/1'})
    return build_opener(CheckedRedirect()).open(request, timeout=20)


def check_space(path, minimum=None):
    if shutil.disk_usage(path).free < (minimum or LIMITS['minimum_free_bytes']):
        raise AuditError('scratch_headroom_exhausted')


def check_deadline(deadline):
    if time.monotonic() >= deadline: raise AuditError('static_audit_deadline_exceeded')


def download(item, scratch, deadline, counter):
    check_deadline(deadline)
    checked_url(item['url'])
    target = scratch / item['filename']
    size = 0
    digest = hashlib.sha256()
    with open_response(item['url']) as response, target.open('xb') as stream:
        checked_url(response.url)
        while True:
            check_deadline(deadline)
            raw = response.read(1024**2)
            if not raw: break
            size += len(raw); counter[0] += len(raw)
            if size > item['bytes'] or counter[0] > LIMITS['download_limit_bytes']:
                raise AuditError('download_size_exceeded')
            check_space(scratch)
            digest.update(raw); stream.write(raw)
    if size != item['bytes'] or digest.hexdigest() != item['sha256']:
        raise AuditError('archive_identity_mismatch')
    return target


def write_new_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    if len(raw) > 8*1024**2: raise AuditError('report_size_exceeded')
    with path.open('xb') as stream: stream.write(raw)


def validate_outputs(root, limit=None):
    if root.is_symlink() or not root.is_dir(): raise AuditError('output_path_rejected')
    if limit is None: limit = LIMITS['output_limit_bytes']-LIMITS['launcher_reserve_bytes']
    total = 0
    for index, path in enumerate(root.rglob('*')):
        if index >= 30000 or path.is_symlink(): raise AuditError('output_path_rejected')
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode): continue
        if not stat.S_ISREG(mode) or path.suffix not in ('.json', '.txt'):
            raise AuditError('output_type_rejected')
        total += path.stat().st_size
        if total > limit: raise AuditError('output_size_exceeded')
    return total


def publish_evidence(evidence, output, limit=None):
    # Keep room for run.json and the outer launcher's final receipt. Inspectors
    # write only in /tmp; failed/oversized collections never reach saved output.
    if limit is None: limit = LIMITS['output_limit_bytes']-LIMITS['launcher_reserve_bytes']-8192
    validate_outputs(evidence, limit)
    if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
        raise AuditError('fresh_output_required')
    for source in sorted(evidence.rglob('*')):
        destination = output/source.relative_to(evidence)
        if source.is_dir(): destination.mkdir(exist_ok=False)
        else:
            with source.open('rb') as incoming, destination.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024**2)


def run(profile_path, output):
    require_remote(platform.system(), Path('/kaggle/working'))
    if output != Path('/kaggle/working')/OUTPUT_NAME:
        raise AuditError('output_location_rejected')
    owned_root = source_root(profile_path)
    profile_bytes = profile_path.read_bytes()
    if len(profile_bytes) > 1024**2: raise AuditError('profile_size_exceeded')
    rows = validate_profile(json.loads(profile_bytes))
    return collect(rows, owned_root, output, hashlib.sha256(profile_bytes).hexdigest())


def collect(rows, owned_root, output, profile_sha256):
    """Collect validated rows; the CLI establishes host/profile authorization first."""
    # Local stdlib inspector only. None of the inspected wheels enters sys.path.
    from inspect_wheels import inspect_wheel
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    deadline = started + LIMITS['worker_timeout_seconds']
    result = {'schema_version': 1, 'kind': 'qwen-static-wheel-audit', 'status': 'running',
              'profile_sha256': profile_sha256,
              'package_installation': False, 'package_import': False, 'model_inference': False,
              'runtime_approved': False, 'license_cleared': False, 'requires_main_review': True,
              'scratch_cleanup_completed': False, 'artifacts': []}
    scratch = None; counter = [0]
    try:
        check_space(owned_root, LIMITS['initial_free_bytes'])
        # Outer timeout cleanup owns every downloaded/staged byte even when a
        # killed worker cannot execute this function's finally block.
        scratch = Path(tempfile.mkdtemp(prefix='payload-', dir=str(owned_root)))
        evidence = scratch/'evidence'; evidence.mkdir()
        (evidence/'notices').mkdir()
        for row in rows:
            check_deadline(deadline)
            path = download(row['wheel'], scratch, deadline, counter)
            report = inspect_wheel(path, row, evidence/'notices'/row['name'])
            check_deadline(deadline)
            check_space(scratch)
            text_bytes = sum(p.stat().st_size for p in (evidence/'notices').rglob('*.txt'))
            if text_bytes > LIMITS['export_text_limit_bytes']:
                raise AuditError('aggregate_notice_budget_exceeded')
            report_name = row['name']+'.json'
            write_new_json(evidence/report_name, report)
            result['artifacts'].append({'name': row['name'], 'filename': row['wheel']['filename'],
                                        'bytes': row['wheel']['bytes'], 'sha256': row['wheel']['sha256'],
                                        'report': report_name, 'full_hash_verified': True})
            validate_outputs(evidence)
            path.unlink()
        publish_evidence(evidence, output)
        result['status'] = 'collected_requires_review'
    except Exception:
        # Inspector/network/package text is untrusted; retain only a fixed code.
        result.update(status='failed', error='static_collection_failed')
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
            result['scratch_cleanup_completed'] = not scratch.exists()
            if not result['scratch_cleanup_completed']:
                result.update(status='failed', error='scratch_cleanup_failed')
        result['download_bytes'] = counter[0]
        result['elapsed_seconds'] = round(time.monotonic()-started, 3)
        write_new_json(output/'run.json', result)
        validate_outputs(output)
    return 0 if result['status'] == 'collected_requires_review' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args.profile, args.output)
    except Exception:
        print('{"status":"failed","error":"static_audit_failed"}')
        return 1


if __name__ == '__main__': raise SystemExit(main())

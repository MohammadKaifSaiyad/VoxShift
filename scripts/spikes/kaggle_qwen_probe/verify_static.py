#!/usr/bin/env python3
"""Verify a returned CPU collection against its trusted profile/source receipt.

This checks the saved evidence and collector assertions. Wheel bytes were deleted
remotely, so it cannot independently repeat the archive/RECORD inspection or
establish license clearance, runtime qualification, or platform erasure.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat

HERE = Path(__file__).resolve().parent


def _helper(name):
    spec = importlib.util.spec_from_file_location('verify_static_'+name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


INSPECTOR = _helper('inspect_wheels')
COLLECTOR = _helper('run_static_audit')
HASH = re.compile(r'[0-9a-f]{64}')


class VerificationError(ValueError):
    """Fixed verification failure; never carry evidence text or private paths."""


def _require(condition):
    if not condition:
        raise VerificationError('static_result_verification_failed')


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _integer(value, maximum, minimum=0):
    return type(value) is int and minimum <= value <= maximum


def _digest(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def _checked_path(value, directory=False):
    path = Path(os.path.abspath(value))
    for item in (path, *path.parents):
        _require(not item.is_symlink())
    mode = path.lstat().st_mode
    _require(stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode))
    return path


def _read(path, limit):
    path = _checked_path(path)
    _require(path.stat().st_size <= limit)
    with path.open('rb') as stream:
        data = stream.read(limit+1)
    _require(len(data) <= limit and len(data) == path.stat().st_size)
    return data


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result)
        result[key] = value
    return result


def _json(data):
    def invalid_number(_):
        raise VerificationError('static_result_verification_failed')
    result = json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid_number)
    _require(type(result) is dict)
    return result


def _inventory(root):
    files, directories, canonical, total, count = {}, set(), {}, 0, 0
    for current, dirs, names in os.walk(root, followlinks=False):
        for name in dirs+names:
            count += 1; _require(count <= 30000)
            path = Path(current)/name
            relative = path.relative_to(root).as_posix()
            INSPECTOR._path(relative)
            _require(relative.lower() not in canonical)
            canonical[relative.lower()] = relative
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                directories.add(relative)
            else:
                _require(stat.S_ISREG(mode) and path.suffix in ('.json', '.txt'))
                size = path.stat().st_size
                total += size
                _require(total <= COLLECTOR.LIMITS['output_limit_bytes'])
                files[relative] = {'bytes': size}
    return files, directories, total


def _report(report, row, root, files):
    bounds = INSPECTOR.DEFAULT_LIMITS
    name, version = row['name'], row['version']
    dist = name.replace('-', '_')+'-'+version+'.dist-info'
    _require(report['schema_version'] == 1 and report['status'] == 'requires_main_review'
             and report['license_cleared'] is False and report['candidate_code_executed'] is False
             and report['distribution'] == name and report['version'] == version
             and report['record_validation'] == 'verified' and report['limits'] == bounds)
    _require(report['wheel'] == {k: row['wheel'][k] for k in ('filename', 'bytes', 'sha256')})
    metadata = report['metadata']
    _require(metadata['name'] == name and metadata['version'] == version)
    for key in ('bytes', 'sha256', 'requires_python', 'requires_dist', 'license_expression'):
        _require(metadata[key] == row['metadata'][key])
    _require(metadata['license'] == row['metadata']['license_field'])
    wheel = report['wheel_metadata']
    _require(wheel['wheel_version'] == '1.0' and wheel['root_is_purelib'] is True
             and wheel['tags'] == ['py3-none-any'])
    members, canonical = {}, {}
    _require(isinstance(report['members'], list)
             and 0 < len(report['members']) <= bounds['max_members'])
    for item in report['members']:
        path = item['path']; parts = INSPECTOR._path(path)
        _require(path not in members and item['kind'] in ('file', 'directory')
                 and _integer(item['bytes'], bounds['max_member_bytes'])
                 and _integer(item['compressed_bytes'], row['wheel']['bytes'])
                 and _digest(item['sha256'])
                 and item['bytes'] <= bounds['max_ratio']*max(1,item['compressed_bytes']))
        for index in range(len(parts)):
            prefix = '/'.join(parts[:index+1]); key = prefix.lower()
            _require(key not in canonical or canonical[key] == prefix)
            canonical[key] = prefix
        if item['kind'] == 'directory':
            _require(path.endswith('/') and item['bytes'] == 0 and item['sha256'] == _hash(b''))
        else:
            _require(not path.endswith('/') and not path.lower().endswith(INSPECTOR.FORBIDDEN_SUFFIXES)
                     and parts[-1].lower() not in ('sitecustomize.py','usercustomize.py'))
        members[path] = item
    file_members = {p: v for p,v in members.items() if v['kind'] == 'file'}
    for path in members:
        parents = Path(path.rstrip('/')).parents
        _require(all(str(parent) not in file_members for parent in parents)
                 and not (path.endswith('/') and path[:-1] in file_members))
    _require(_integer(report['member_count'], bounds['max_members'], 1)
             and report['member_count'] == len(members)
             and _integer(report['expanded_bytes'], bounds['max_total_bytes'])
             and report['expanded_bytes'] == sum(x['bytes'] for x in members.values()))
    for part in ('METADATA','WHEEL','RECORD'):
        _require(dist+'/'+part in file_members)
    _require(file_members[dist+'/METADATA']['bytes'] == row['metadata']['bytes']
             and file_members[dist+'/METADATA']['sha256'] == row['metadata']['sha256'])
    expected, evidence_members, header_members, notice_members = set(), set(), set(), set()
    evidence_bytes = 0
    _require(isinstance(report['evidence'],list) and len(report['evidence']) <= len(members))
    for item in report['evidence']:
        kind, member = item['kind'], item['member']
        _require(kind in ('source_header','license_or_notice') and member in file_members
                 and member not in evidence_members)
        evidence_members.add(member)
        out = kind+'/'+_hash(member.encode())+'.txt'
        _require(item['output_path'] == out)
        relative = 'notices/'+name+'/'+out
        _require(relative in files and _digest(item['sha256']))
        cap = bounds['max_header_bytes'] if kind == 'source_header' else bounds['max_text_bytes']
        _require(_integer(item['bytes'],cap) and files[relative]['bytes'] == item['bytes'])
        data = _read(root/relative, cap); INSPECTOR._text(data,cap)
        _require(_hash(data) == item['sha256'])
        if kind == 'source_header':
            _require(member.endswith('.py') and len(data) <= file_members[member]['bytes']
                     and INSPECTOR._source_header(data,cap) == data)
            header_members.add(member)
        else:
            _require(not member.endswith('.py') and len(data) == file_members[member]['bytes']
                     and item['sha256'] == file_members[member]['sha256'])
            notice_members.add(member)
        evidence_bytes += len(data); expected.add(relative)
    declared = metadata['license_files']
    _require(isinstance(declared,list) and len(declared) == len(set(declared)))
    expected_notices = {p for p in file_members if INSPECTOR._notice_path(p)}
    for path in declared:
        INSPECTOR._path(path)
        choices = {dist+'/'+path,dist+'/licenses/'+path} & set(file_members)
        _require(len(choices) == 1); expected_notices |= choices
    _require(notice_members == expected_notices)
    missing = report['sources_without_header_notice']
    _require(isinstance(missing,list) and len(missing) == len(set(missing))
             and not (set(missing) & header_members)
             and set(missing) | header_members == {p for p in file_members if p.endswith('.py')})
    _require(_integer(report['evidence_bytes'], bounds['max_output_bytes'])
             and report['evidence_bytes'] == evidence_bytes
             and evidence_bytes+files[name+'.json']['bytes'] <= bounds['max_output_bytes'])
    return expected, evidence_bytes


def _verify(results, profile_path, source_receipt):
    root = _checked_path(results, directory=True)
    profile_raw = _read(profile_path, 1024**2); profile = _json(profile_raw)
    rows = COLLECTOR.validate_profile(profile)
    receipt_raw = _read(source_receipt,8192); receipt = _json(receipt_raw)
    stage = profile['static_review']; reviewed = stage['source_files']
    _require(stage['source_review_complete'] is True
             and set(reviewed) == {'run_static_audit.py','inspect_wheels.py','package_static.py'}
             and all(_digest(value) for value in reviewed.values()))
    modules = {'profile.json': _hash(profile_raw),
               **{name: reviewed[name] for name in ('run_static_audit.py','inspect_wheels.py')}}
    _require(receipt['schema_version'] == 1 and receipt['execution_authorized'] is True
             and receipt['runtime_probe_included'] is False and receipt['session_seconds'] == 600
             and _digest(receipt['source_sha256']) and receipt['modules'] == modules
             and re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,49}/'+stage['notebook_slug'],receipt['notebook']))
    files, directories, total = _inventory(root)
    _require({'run.json','launcher.json'} <= set(files))
    run = _json(_read(root/'run.json',8192)); launcher = _json(_read(root/'launcher.json',8192))
    _require(run['schema_version'] == 1 and run['kind'] == 'qwen-static-wheel-audit'
             and run['status'] == 'collected_requires_review' and 'error' not in run
             and run['profile_sha256'] == modules['profile.json']
             and run['scratch_cleanup_completed'] is True and run['requires_main_review'] is True)
    for name in ('package_installation','package_import','model_inference','runtime_approved','license_cleared'):
        _require(run[name] is False)
    _require(type(run['elapsed_seconds']) in (int,float) and math.isfinite(run['elapsed_seconds'])
             and 0 <= run['elapsed_seconds'] <= stage['limits']['session_seconds']
             and _integer(run['download_bytes'],stage['limits']['download_limit_bytes'])
             and run['download_bytes'] == sum(row['wheel']['bytes'] for row in rows))
    _require(launcher['schema_version'] == 1 and launcher['kind'] == 'qwen-static-audit-launcher'
             and type(launcher['returncode']) is int and launcher['returncode'] == 0
             and launcher['source_scratch_removed'] is True and 'error' not in launcher
             and launcher['source_sha256'] == receipt['source_sha256'] and launcher['modules'] == modules)
    expected_artifacts = [{'name':row['name'],**{k:row['wheel'][k] for k in ('filename','bytes','sha256')},
                           'report':row['name']+'.json','full_hash_verified':True} for row in rows]
    _require(run['artifacts'] == expected_artifacts)
    expected = {'run.json','launcher.json'}; text_bytes = 0
    expected_dirs = {'notices'} | {'notices/'+row['name'] for row in rows}
    for row in rows:
        name = row['name']+'.json'; _require(name in files)
        report = _json(_read(root/name,8*1024**2))
        evidence, size = _report(report,row,root,files)
        expected.add(name); expected |= evidence; text_bytes += size
    for path in expected:
        expected_dirs |= {p.as_posix() for p in Path(path).parents if p != Path('.')}
    _require(set(files) == expected and directories == expected_dirs
             and text_bytes <= stage['limits']['export_text_limit_bytes'])
    inventory = []
    for name in sorted(files):
        data = _read(root/name,COLLECTOR.LIMITS['output_limit_bytes'])
        _require(len(data) == files[name]['bytes'])
        inventory.append({'path':name,'bytes':len(data),'sha256':_hash(data)})
    return {'schema_version':1,'kind':'qwen-static-result-verification',
        'status':'collection_verified_requires_review','license_cleared':False,'runtime_approved':False,
        'requires_main_review':True,'profile_sha256':_hash(profile_raw),
        'source_receipt_sha256':_hash(receipt_raw),'submitted_source_sha256':receipt['source_sha256'],
        'artifact_count':len(rows),'notice_file_count':len(expected)-5,'notice_bytes':text_bytes,
        'file_count':len(files),'output_bytes':total,'download_bytes':run['download_bytes'],
        'collector_elapsed_seconds':run['elapsed_seconds'],'files':inventory,
        'limitations':['Verifies returned evidence against a trusted submission receipt; archives are not retained locally.',
                       'RECORD/archive checks and scratch removal are collector assertions, not independent byte replay or platform erasure.',
                       'License, embedded notices, environment and runtime review remain separate.']}


def verify(results, profile_path, source_receipt):
    try:
        return _verify(results,profile_path,source_receipt)
    except Exception:
        raise VerificationError('static_result_verification_failed') from None


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise VerificationError('static_result_verification_failed')
    parser = Parser(description=__doc__)
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--profile',required=True,type=Path)
    parser.add_argument('--source-receipt',required=True,type=Path)
    try:
        args = parser.parse_args(argv)
        result = verify(args.results,args.profile,args.source_receipt)
    except Exception:
        print('{"status":"failed","error":"static_result_verification_failed"}')
        return 1
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0


if __name__ == '__main__': raise SystemExit(main())

"""Stdlib contracts for the future, separately approved Qwen environment probe.

The compact baseline binds immutable installed files to the D-98 collection and
the three verified wheel inventories. It is an integrity comparison, not a new
license clearance. The coordinator additionally inventories unrecorded files.
"""
import hashlib
import json
import re

SITE = 'lib/python3.11/site-packages'
CANDIDATE_SHA256 = '6f129fe1839143a0b14e72a7310c2b4dbbc9a3251d26123b7059f364f07a5f4a'
CHANGED = frozenset(('transformers', 'accelerate', 'huggingface-hub'))
NATIVE = re.compile(r'(?:\.so(?:\.[0-9]+)*|\.dylib|\.dll|\.pyd|\.a)\Z', re.I)
NOTICE = re.compile(r'(?:^|/)(?:licen[cs]e[^/]*|copying[^/]*|notice[^/]*|third.party[^/]*)\Z', re.I)


class ContractError(ValueError):
    """Fixed codes only; never expose paths or package metadata in failures."""


def require(value, code):
    if not value:
        raise ContractError(code)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def candidate_identity(profile):
    keys = ('name', 'version', 'filename', 'url', 'bytes', 'sha256')
    runtime = profile['runtime']
    return {'artifacts': [[r[k] for k in keys] + [r['expected_metadata_sha256']]
                          for r in runtime['artifacts']],
            'bootstrap': [[r[k] for k in keys] for r in runtime['bootstrap_artifacts']],
            'interpreter': runtime['interpreter'], 'limits': profile['limits'],
            'scope': profile['scope'], 'source_revision': profile['source']['revision'],
            'overlay': profile['source']['overlay']['files'],
            'gcc': [[r[k] for k in ('path', 'bytes', 'sha256')]
                    for r in profile['policy']['additional_gcc_components']]}


def validate_profile(profile, require_approval=True):
    try:
        require(profile['schema_version'] == 1 and profile['kind'] == 'qwen-environment-probe'
                and canonical_sha(candidate_identity(profile)) == CANDIDATE_SHA256,
                'candidate_identity_changed')
        require(profile['runtime']['python_version'] == '3.11.16'
                and len(expected_distributions(profile)) == 63, 'candidate_identity_changed')
        if require_approval:
            review = profile['runtime']['changed_artifact_review']
            prep = profile['environment_preparation']
            require(profile['owner_approved'] is True
                    and isinstance(profile['owner_decision'], str)
                    and re.fullmatch(r'D-[1-9][0-9]*', profile['owner_decision'])
                    and profile['runtime']['executable_now'] is True
                    and profile['policy']['triton_omission_approved'] is True
                    and all(r['owner_scope_approved'] is True
                            for r in profile['policy']['additional_gcc_components']), 'owner_approval_required')
            require(review['complete'] is True and review['report']
                    and set(review['reviewed_artifact_sha256']) == {
                        r['sha256'] for r in profile['runtime']['artifacts'] if r['name'] in CHANGED}
                    and prep['main_review_complete'] is True
                    and prep['notice_review_complete'] is True, 'preparation_review_required')
            require(set(prep['source_files']) == {'run_environment.py', 'environment_contract.py',
                                                  'collect_env.py', 'probe.py'}
                    and all(is_sha(v) for v in prep['source_files'].values())
                    and is_sha(prep['baseline_sha256']), 'bound_inputs_required')
    except (KeyError, TypeError, AttributeError):
        raise ContractError('profile_invalid') from None


def expected_distributions(profile):
    result = {}
    for group in ('artifacts', 'bootstrap_artifacts'):
        seen = set()
        for row in profile['runtime'][group]:
            name = row['name']
            require(name not in seen and (name not in result or result[name] == row['version']),
                    'distribution_inventory_changed')
            seen.add(name)
            result[name] = row['version']
    return result


def is_sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def identities(rows, path_key='path'):
    result = sorted([[r[path_key], r['bytes'], r['sha256']] for r in rows])
    require(len({r[0] for r in result}) == len(result), 'duplicate_installed_path')
    for path, size, sha in result:
        require(isinstance(path, str) and not path.startswith('/') and '\\' not in path
                and all(p not in ('', '.', '..') for p in path.split('/'))
                and all(32 <= ord(c) <= 126 for c in path)
                and type(size) is int and size >= 0 and is_sha(sha), 'installed_identity_invalid')
    return result


def file_summary(rows, path_key='path'):
    values = identities(rows, path_key)
    return {'count': len(values), 'sha256': canonical_sha(values)}


def generated_paths(metadata_directory, scripts):
    return {metadata_directory+'/RECORD': 16*1024**2,
            metadata_directory+'/direct_url.json': 4096,
            **{name: 65536 for name in scripts}}


def _baseline_distribution(dist, origin):
    entries = dist['record']['entries']
    generated = generated_paths(dist['metadata_directory'],
                                [r['path'] for r in entries if r['path'].startswith('bin/')])
    fixed = [r for r in entries if r['path'] not in generated]
    return {'version': dist['version'], 'origin': origin,
            'metadata_directory': dist['metadata_directory'],
            'metadata_sha256': dist['metadata_sha256'],
            'fixed_files': file_summary(fixed), 'generated_paths': generated,
            'native_files': file_summary(dist['native_files']),
            'source_files': file_summary(dist['source_files']),
            'license_files': file_summary(dist['license_files'], 'installed_path'),
            'review_flags': dist['review_flags']}


def build_baseline(profile, previous, changed):
    """Local preparation only; inputs must be independently hash-bound by packager.

    RECORD and direct_url.json contain installation-specific paths; console
    script shebangs vary with the owned scratch root. These exact named files
    retain bounded, hashed audit entries but are excluded from immutable hashes.
    No nested vendored metadata is excluded. INSTALLER/REQUESTED stay pinned.
    """
    wanted = expected_distributions(profile)
    old = {d['name']: d for d in previous['distributions']}
    result = {}
    for name, version in wanted.items():
        if name not in changed:
            d = old[name]
            require(d['version'] == version and not d['errors'], 'baseline_identity_changed')
            result[name] = _baseline_distribution(d, 'D-98_installed_audit')
            continue
        wheel = changed[name]
        require(wheel['distribution'] == name and wheel['version'] == version
                and wheel['status'] == 'requires_main_review'
                and wheel['wheel_metadata']['root_is_purelib'] is True, 'changed_wheel_invalid')
        entries = [dict(path=SITE+'/'+r['path'], bytes=r['bytes'], sha256=r['sha256'])
                   for r in wheel['members'] if r['kind'] == 'file']
        meta = next(r['path'].rsplit('/', 1)[0] for r in entries if r['path'].endswith('.dist-info/METADATA'))
        scripts = ['bin/'+s for s in wheel['entry_points'].get('console_scripts', {})]
        for filename, raw in [('INSTALLER', b'pip\n'), ('REQUESTED', b'')]:
            entries.append(dict(path=meta+'/'+filename, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        d = dict(version=version, metadata_directory=meta,
                 metadata_sha256=wheel['metadata']['sha256'], record={'entries': entries},
                 native_files=[r for r in entries if NATIVE.search(r['path'])],
                 source_files=[r for r in entries if r['path'].endswith('.py')],
                 license_files=[dict(installed_path=r['path'], bytes=r['bytes'], sha256=r['sha256'])
                                for r in entries if NOTICE.search(r['path']) or '/licenses/' in r['path'].lower()],
                 review_flags=[])
        # Changed pure-Python wheels have a single Apache license and no native
        # code. Additional source attributions are retained in a separate review.
        require(not d['native_files'] and len(d['license_files']) == 1, 'changed_wheel_scope_changed')
        entry = _baseline_distribution(d, 'verified_changed_wheel')
        entry['generated_paths'] = generated_paths(meta, scripts)
        result[name] = entry
    return dict(schema_version=1, kind='qwen-installed-baseline', license_cleared=False,
                production_cleared=False, distributions=result)


def validate_environment(report, profile, baseline):
    try:
        require(report['schema_version'] == 1 and report['kind'] == 'voxshift-environment-audit'
                and report['status'] == 'completed' and report['production_cleared'] is False
                and report['site_packages'] == SITE and not report['errors']
                and not report['excluded_present'] and not report['unrecorded_native_files'], 'environment_audit_failed')
        wanted = expected_distributions(profile)
        require(baseline['schema_version'] == 1 and baseline['kind'] == 'qwen-installed-baseline'
                and set(baseline['distributions']) == set(wanted), 'baseline_invalid')
        rows = report['distributions']
        require(len(rows) == len(wanted) and {d['name']:d['version'] for d in rows} == wanted,
                'distribution_inventory_changed')
        for dist in rows:
            expected = baseline['distributions'][dist['name']]
            require(not dist['errors'] and dist['version'] == expected['version']
                    and dist['metadata_sha256'] == expected['metadata_sha256']
                    and dist['metadata_directory'] == expected['metadata_directory']
                    and dist['review_flags'] == expected['review_flags'], 'distribution_metadata_changed')
            record = dist['record']; entries = record['entries']
            identities(entries)
            require(all(record[k] == 0 for k in ('invalid','mismatched','missing','missing_generated')),
                    'record_validation_failed')
            generated = expected['generated_paths']
            require({r['path'] for r in entries if r['path'] in generated} == set(generated),
                    'generated_file_set_changed')
            require(file_summary([r for r in entries if r['path'] not in generated]) == expected['fixed_files'],
                    'immutable_installed_files_changed')
            for row in entries:
                require(row['status'] == ('unhashed_observed' if row['path'] ==
                        dist['metadata_directory']+'/RECORD' else 'verified'), 'record_validation_failed')
                if row['path'] in generated:
                    require(row['bytes'] <= generated[row['path']], 'generated_file_budget_exceeded')
            require(record['unhashed'] == 1 and record['verified'] == len(entries)-1, 'record_validation_failed')
            for key in ('native_files', 'source_files', 'license_files'):
                require(file_summary(dist[key], 'installed_path' if key == 'license_files' else 'path')
                        == expected[key], 'installed_inventory_changed')
            require(dist['source_manifest_sha256'] == hashlib.sha256(
                json.dumps(dist['source_files'], sort_keys=True).encode()).hexdigest(), 'source_manifest_invalid')
        native = {r['path']:r for d in rows for r in d['native_files']}
        for component in profile['policy']['additional_gcc_components']:
            require(component['path'] in native and all(native[component['path']][k] == component[k]
                    for k in ('bytes','sha256')), 'gcc_component_identity_changed')
    except (KeyError, TypeError, AttributeError, StopIteration):
        raise ContractError('environment_report_invalid') from None
    return dict(status='verified', distributions=len(rows), production_cleared=False,
                license_cleared=False, method='pinned immutable files; bounded installer-generated exclusions')


def validate_dependencies(report, profile):
    require(report.get('status') == 'completed' and report.get('conflicts') == []
            and report.get('invalid') == [] and report.get('direct_url_requirements') == []
            and report.get('missing') == [{'package':'torch', 'dependency':'triton'}],
            'unexpected_dependency_result')

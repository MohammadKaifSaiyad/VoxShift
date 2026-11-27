"""Fail-closed checks for the unapproved environment-only Qwen preparation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / 'docs/proposals/2026-11-21-qwen-environment-probe.json'


class EnvironmentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('qwen_environment_contract_test',
            ROOT / 'scripts/spikes/kaggle_qwen_probe/environment_contract.py')
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_original_candidate_is_inspectable_but_not_executable(self):
        p = json.loads(PROFILE.read_text())
        self.m.validate_profile(p, require_approval=False)
        with self.assertRaises(self.m.ContractError): self.m.validate_profile(p)

    def test_candidate_identity_and_scope_cannot_drift(self):
        for mutate in (
            lambda p: p['runtime']['artifacts'][0].update(sha256='a'*64),
            lambda p: p['runtime']['artifacts'][0].update(url='https://example.org/x'),
            lambda p: p['runtime']['bootstrap_artifacts'][0].update(version='999'),
            lambda p: p['runtime']['interpreter'].update(sha256='a'*64),
            lambda p: p['source']['overlay']['files'].update({'extra.py': 'a'*64}),
            lambda p: p['scope'].update(synthesis=True),
            lambda p: p['limits'].update(retry_count=1),
            lambda p: p['policy']['additional_gcc_components'][0].update(sha256='a'*64),
        ):
            p = json.loads(PROFILE.read_text()); mutate(p)
            with self.subTest(mutate=mutate), self.assertRaises(self.m.ContractError):
                self.m.validate_profile(p, require_approval=False)

    def test_runtime_requires_both_complete_preparation_and_separate_owner_decision(self):
        p = json.loads(PROFILE.read_text())
        p.update(owner_approved=True, owner_decision='D-999')
        p['runtime']['executable_now'] = True
        p['policy']['triton_omission_approved'] = True
        for row in p['policy']['additional_gcc_components']: row['owner_scope_approved'] = True
        p['runtime']['changed_artifact_review'].update(complete=True, report='test-only-reviewed-report',
            reviewed_artifact_sha256=[r['sha256'] for r in p['runtime']['artifacts'] if r['name'] in self.m.CHANGED])
        p['environment_preparation'] = dict(main_review_complete=True, notice_review_complete=True,
            baseline_sha256='a'*64, source_files={name:'a'*64 for name in
                ('run_environment.py','environment_contract.py','collect_env.py','probe.py')})
        self.m.validate_profile(p)
        for mutate in (lambda p:p.update(owner_approved=False),
                       lambda p:p['environment_preparation'].update(notice_review_complete=False),
                       lambda p:p['environment_preparation'].update(main_review_complete=False),
                       lambda p:p['runtime']['changed_artifact_review'].update(reviewed_artifact_sha256=[])):
            bad = copy.deepcopy(p); mutate(bad)
            with self.assertRaises(self.m.ContractError): self.m.validate_profile(bad)

    def test_exact_dependency_omission_only(self):
        p = json.loads(PROFILE.read_text())
        good = dict(status='completed', missing=[{'package': 'torch', 'dependency': 'triton'}],
                    conflicts=[], invalid=[], direct_url_requirements=[])
        self.m.validate_dependencies(good, p)
        for key, value in [('missing', []), ('missing', good['missing']*2),
                           ('missing', [{'package':'other','dependency':'triton'}]),
                           ('conflicts', [{}]), ('invalid', [{}]),
                           ('direct_url_requirements', [{}])]:
            bad = copy.deepcopy(good); bad[key] = value
            with self.subTest(key=key), self.assertRaises(self.m.ContractError):
                self.m.validate_dependencies(bad, p)

    def fixture(self):
        site = 'lib/python3.11/site-packages'
        meta = site + '/demo-1.dist-info'
        row = lambda path, raw, status='verified': dict(path=path, bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(), status=status)
        entries = [row(site+'/demo.py', b'pass\n'), row(meta+'/METADATA', b'metadata'),
                   row(meta+'/LICENSE', b'license'), row(meta+'/RECORD', b'record', 'unhashed_observed'),
                   row(meta+'/INSTALLER', b'pip\n'), row(meta+'/REQUESTED', b''),
                   row(meta+'/direct_url.json', b'{}'), row('bin/demo', b'#!old\npass\n')]
        source = {k:entries[0][k] for k in ('path','bytes','sha256')}
        d = dict(name='demo', version='1', metadata_directory=meta,
                 metadata_sha256=entries[1]['sha256'], errors=[], review_flags=[],
                 record=dict(entries=entries, verified=7, unhashed=1, missing_generated=0,
                             missing=0, mismatched=0, invalid=0),
                 native_files=[], source_files=[source],
                 source_manifest_sha256=hashlib.sha256(json.dumps([source], sort_keys=True).encode()).hexdigest(),
                 license_files=[dict(installed_path=meta+'/LICENSE', output_path='licenses/x.txt',
                                     bytes=7, sha256=entries[2]['sha256'])])
        p = {'runtime': {'artifacts':[{'name':'demo','version':'1', 'sha256':'a'*64,
                                      'expected_metadata_sha256':entries[1]['sha256']}],
                         'bootstrap_artifacts':[]}, 'policy': {'additional_gcc_components':[]}}
        report = dict(schema_version=1, kind='voxshift-environment-audit', status='completed',
                      production_cleared=False, errors=[], excluded_present=[], unrecorded_native_files=[],
                      site_packages=site, distributions=[d])
        baseline = self.m.build_baseline(p, report, {})
        return p, report, baseline

    def test_verified_file_inventory_passes(self):
        p,r,b = self.fixture()
        result = self.m.validate_environment(r,p,b)
        self.assertEqual(result['status'], 'verified')
        self.assertFalse(result['production_cleared'])

    def test_rewriting_record_hash_does_not_hide_modified_code(self):
        p,r,b = self.fixture()
        r['distributions'][0]['record']['entries'][0]['sha256'] = 'a'*64
        with self.assertRaises(self.m.ContractError): self.m.validate_environment(r,p,b)

    def test_unexpected_python_or_startup_file_in_record_is_rejected(self):
        for filename in ['extra.py','sitecustomize.py','extra.pth']:
            p,r,b = self.fixture()
            r['distributions'][0]['record']['entries'].append(dict(
                path=r['site_packages']+'/'+filename,bytes=1,sha256='a'*64,status='verified'))
            with self.subTest(filename=filename), self.assertRaises(self.m.ContractError):
                self.m.validate_environment(r,p,b)

    def test_missing_duplicate_bad_record_and_extra_dist_are_rejected(self):
        for mutate in (
            lambda r: r['distributions'].append(copy.deepcopy(r['distributions'][0])),
            lambda r: r['distributions'][0]['record']['entries'].pop(),
            lambda r: r['distributions'][0]['record']['entries'].append(r['distributions'][0]['record']['entries'][0]),
            lambda r: r['distributions'][0]['record']['entries'][0].update(status='unhashed_observed'),
            lambda r: r['distributions'][0]['record'].update(mismatched=1),
            lambda r: r.update(unrecorded_native_files=[{}]),
            lambda r: r['distributions'][0].update(metadata_sha256='a'*64),
            lambda r: r['distributions'][0].update(review_flags=['new']),
            lambda r: r['distributions'][0]['license_files'][0].update(sha256='a'*64),
            lambda r: r['distributions'][0].update(native_files=[{}]),
            lambda r: r['distributions'][0].update(source_manifest_sha256='a'*64),
        ):
            p,r,b = self.fixture(); mutate(r)
            with self.subTest(mutate=mutate), self.assertRaises(self.m.ContractError):
                self.m.validate_environment(r,p,b)

    def test_only_named_installer_generated_files_may_vary(self):
        p,r,b = self.fixture()
        for row in r['distributions'][0]['record']['entries']:
            if row['path'].endswith(('/RECORD','/direct_url.json')) or row['path']=='bin/demo':
                row.update(sha256='a'*64,bytes=10)
        self.m.validate_environment(r,p,b)
        r['distributions'][0]['record']['entries'][4].update(sha256='a'*64)
        with self.assertRaises(self.m.ContractError): self.m.validate_environment(r,p,b)

    def test_all_real_candidate_evidence_builds_compact_baseline(self):
        p = json.loads(PROFILE.read_text())
        previous = json.loads((ROOT/'scripts/spikes/kaggle_v3_longform/out/run1/voxshift-v3-longform/environment.json').read_text())
        changed = {n: json.loads((ROOT/'scripts/spikes/kaggle_qwen_probe/out/run1/voxshift-qwen-wheel-audit'/f'{n}.json').read_text())
                   for n in ('transformers','accelerate','huggingface-hub')}
        b = self.m.build_baseline(p, previous, changed)
        self.assertEqual(len(b['distributions']), 63)
        self.assertLess(len(json.dumps(b)), 128*1024)
        self.assertEqual(b['distributions']['transformers']['origin'], 'verified_changed_wheel')
        self.assertEqual(b['distributions']['torch']['origin'], 'D-98_installed_audit')
        self.assertFalse(b['license_cleared'])

        # The 60 reused distributions must compare against their actual saved
        # installed audit, including all native/source files and vendor notices.
        p['runtime']['artifacts'] = [r for r in p['runtime']['artifacts'] if r['name'] not in changed]
        wanted = self.m.expected_distributions(p)
        previous['distributions'] = [d for d in previous['distributions'] if d['name'] in wanted]
        reused = self.m.build_baseline(p, previous, {})
        self.assertEqual(self.m.validate_environment(previous,p,reused)['distributions'], 60)


if __name__ == '__main__': unittest.main()

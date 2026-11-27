"""Synthetic returned reports only; no candidate imports, wheels or network."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'scripts/spikes/kaggle_qwen_probe/verify_static.py'
PROFILE = ROOT/'docs/proposals/2026-11-21-qwen-environment-probe.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class StaticVerificationTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('qwen_static_verification_test', SOURCE)
        self.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.m)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.results = self.root/'results'; self.results.mkdir()
        self.profile_path = self.root/'profile.json'
        self.receipt_path = self.root/'receipt.json'
        self.profile = json.loads(PROFILE.read_text())
        self.profile['static_review']['owner_approved'] = True
        self.write(self.profile_path, self.profile)
        self.receipt = {'schema_version': 1, 'notebook': 'test-owner/voxshift-qwen-wheel-audit',
            'source_sha256': 'a'*64, 'execution_authorized': True, 'session_seconds': 600,
            'runtime_probe_included': False,
            'modules': {'profile.json': sha(self.profile_path.read_bytes()), **{
                name: self.profile['static_review']['source_files'][name]
                for name in ('run_static_audit.py', 'inspect_wheels.py')}}}
        self.write(self.receipt_path, self.receipt)
        self.run = {'schema_version': 1, 'kind': 'qwen-static-wheel-audit',
            'status': 'collected_requires_review', 'profile_sha256': self.receipt['modules']['profile.json'],
            'package_installation': False, 'package_import': False, 'model_inference': False,
            'runtime_approved': False, 'license_cleared': False, 'requires_main_review': True,
            'scratch_cleanup_completed': True, 'artifacts': [], 'download_bytes': 12940492,
            'elapsed_seconds': 12.5}
        self.launcher = {'schema_version': 1, 'kind': 'qwen-static-audit-launcher',
            'source_sha256': self.receipt['source_sha256'], 'modules': self.receipt['modules'],
            'returncode': 0, 'source_scratch_removed': True}
        self.reports = {}
        for row in self.profile['static_review']['artifacts']:
            name, version = row['name'], row['version']; stem = name.replace('-', '_')+'-'+version
            dist = stem+'.dist-info'; header = b'# Copyright synthetic fixture\n'
            notice = b'Synthetic license evidence.\n'; member = name.replace('-', '_')+'/__init__.py'
            members = [
                {'path': dist+'/METADATA', 'kind': 'file', 'bytes': row['metadata']['bytes'],
                 'compressed_bytes': row['metadata']['bytes'], 'sha256': row['metadata']['sha256']},
                {'path': dist+'/WHEEL', 'kind': 'file', 'bytes': 10, 'compressed_bytes': 10, 'sha256': 'b'*64},
                {'path': dist+'/RECORD', 'kind': 'file', 'bytes': 10, 'compressed_bytes': 10, 'sha256': 'c'*64},
                {'path': member, 'kind': 'file', 'bytes': 100, 'compressed_bytes': 50, 'sha256': 'd'*64},
                {'path': dist+'/LICENSE', 'kind': 'file', 'bytes': len(notice),
                 'compressed_bytes': len(notice), 'sha256': sha(notice)}]
            evidence = []
            for kind, path, data in [('source_header', member, header), ('license_or_notice', dist+'/LICENSE', notice)]:
                out = kind+'/'+sha(path.encode())+'.txt'
                target = self.results/'notices'/name/out; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                evidence.append({'kind': kind, 'member': path, 'output_path': out,
                                 'bytes': len(data), 'sha256': sha(data)})
            report = {'schema_version': 1, 'status': 'requires_main_review', 'license_cleared': False,
                'candidate_code_executed': False, 'distribution': name, 'version': version,
                'wheel': {key: row['wheel'][key] for key in ('filename', 'bytes', 'sha256')},
                'metadata': {'name': name, 'version': version, **{key: row['metadata'][key] for key in
                    ('bytes', 'sha256', 'requires_python', 'requires_dist', 'license_expression')},
                    'license': row['metadata']['license_field'], 'license_files': ['LICENSE'], 'license_classifiers': []},
                'wheel_metadata': {'wheel_version': '1.0', 'root_is_purelib': True,
                    'tags': ['py3-none-any'], 'generator': 'synthetic'},
                'entry_points': {}, 'record_validation': 'verified', 'members': sorted(members,key=lambda x:x['path']),
                'member_count': len(members), 'expanded_bytes': sum(x['bytes'] for x in members),
                'evidence': evidence, 'evidence_bytes': len(header)+len(notice),
                'sources_without_header_notice': [], 'limits': dict(self.m.INSPECTOR.DEFAULT_LIMITS),
                'limitations': ['Synthetic receipt fixture, no real archive.']}
            self.reports[name] = report
            self.write(self.results/(name+'.json'), report)
            self.run['artifacts'].append({'name': name, **report['wheel'], 'report': name+'.json', 'full_hash_verified': True})
        self.write(self.results/'run.json', self.run); self.write(self.results/'launcher.json', self.launcher)

    def write(self, path, value):
        path.write_text(json.dumps(value,indent=2)+'\n')

    def verify(self):
        return self.m.verify(self.results, self.profile_path, self.receipt_path)

    def test_complete_collection_verifies_without_granting_clearance(self):
        result = self.verify()
        self.assertEqual(result['status'], 'collection_verified_requires_review')
        self.assertEqual(result['artifact_count'], 3)
        self.assertEqual(result['notice_file_count'], 6)
        self.assertEqual(result['file_count'], 11)
        self.assertIs(result['license_cleared'], False)
        self.assertIs(result['runtime_approved'], False)
        self.assertEqual(result['profile_sha256'], sha(self.profile_path.read_bytes()))
        self.assertEqual({x['path'] for x in result['files']},
            {str(p.relative_to(self.results)) for p in self.results.rglob('*') if p.is_file()})

    def test_incomplete_runs_cleanup_and_identity_mismatch_fail(self):
        for key, value in [('status','failed'), ('scratch_cleanup_completed',False), ('download_bytes',1),
                           ('elapsed_seconds',601), ('elapsed_seconds',float('nan')),
                           ('profile_sha256','0'*64), ('package_import',True), ('license_cleared',True)]:
            changed = copy.deepcopy(self.run); changed[key] = value; self.write(self.results/'run.json',changed)
            with self.subTest(key=key), self.assertRaises(self.m.VerificationError): self.verify()
        self.write(self.results/'run.json',self.run)
        for key,value in [('returncode',1),('source_scratch_removed',False),('source_sha256','0'*64)]:
            changed=copy.deepcopy(self.launcher);changed[key]=value;self.write(self.results/'launcher.json',changed)
            with self.subTest(key=key), self.assertRaises(self.m.VerificationError):self.verify()

    def test_approval_and_trusted_receipt_scope_are_required(self):
        for key,value in [('execution_authorized',False),('runtime_probe_included',True),('notebook','owner/wrong')]:
            changed=copy.deepcopy(self.receipt);changed[key]=value;self.write(self.receipt_path,changed)
            with self.subTest(key=key),self.assertRaises(self.m.VerificationError):self.verify()
        self.write(self.receipt_path,self.receipt)
        self.profile['static_review']['owner_approved']=False;self.write(self.profile_path,self.profile)
        with self.assertRaises(self.m.VerificationError):self.verify()

    def test_report_artifact_metadata_record_and_member_corruption_fail(self):
        name='transformers';path=self.results/(name+'.json');original=self.reports[name]
        changes=[lambda r:r['wheel'].update(sha256='0'*64),lambda r:r['metadata'].update(bytes=1),
                 lambda r:r.update(record_validation='unchecked'),lambda r:r['members'].append(r['members'][0]),
                 lambda r:r['members'].pop(),lambda r:r['members'][0].update(path='../escape'),
                 lambda r:r.update(expanded_bytes=1),lambda r:r.update(candidate_code_executed=True)]
        for mutate in changes:
            changed=copy.deepcopy(original);mutate(changed);self.write(path,changed)
            with self.assertRaises(self.m.VerificationError):self.verify()

    def test_notice_hash_path_binding_and_completeness_fail(self):
        name='transformers';report=self.reports[name];item=report['evidence'][0]
        path=self.results/'notices'/name/item['output_path'];original=path.read_bytes()
        path.write_bytes(b'changed')
        with self.assertRaises(self.m.VerificationError):self.verify()
        path.write_bytes(original)
        changes=[lambda r:r['evidence'][0].update(output_path='../outside.txt'),
                 lambda r:r['evidence'][0].update(member='unknown.py'),
                 lambda r:r['evidence'].pop(),lambda r:r['evidence'].append(r['evidence'][0]),
                 lambda r:r.update(evidence_bytes=0),lambda r:r.update(sources_without_header_notice=['unknown.py'])]
        for mutate in changes:
            changed=copy.deepcopy(report);mutate(changed);self.write(self.results/(name+'.json'),changed)
            with self.assertRaises(self.m.VerificationError):self.verify()

    def test_extra_missing_binary_directory_and_symlink_outputs_fail(self):
        for name in ('extra.json','payload.whl','notice.txt'):
            target=self.results/name;target.write_text('{}')
            with self.subTest(name=name),self.assertRaises(self.m.VerificationError):self.verify()
            target.unlink()
        target=self.results/'unused';target.mkdir()
        with self.assertRaises(self.m.VerificationError):self.verify()
        target.rmdir()
        target=self.results/'link.txt';target.symlink_to(self.profile_path)
        with self.assertRaises(self.m.VerificationError):self.verify()
        target.unlink()
        (self.results/'accelerate.json').unlink()
        with self.assertRaises(self.m.VerificationError):self.verify()

    def test_duplicate_json_keys_and_oversized_files_fail(self):
        target=self.results/'run.json';saved=target.read_bytes()
        target.write_text('{"status":"failed","status":"collected_requires_review"}')
        with self.assertRaises(self.m.VerificationError):self.verify()
        target.write_bytes(saved)
        with target.open('wb') as stream:stream.truncate(32*1024**2+1)
        with self.assertRaises(self.m.VerificationError):self.verify()

    def test_cli_failure_is_machine_readable_and_does_not_echo_paths(self):
        result=subprocess.run([sys.executable,'-B','-S',str(SOURCE),'--results',str(self.root/'PRIVATE_MISSING'),
            '--profile',str(self.profile_path),'--source-receipt',str(self.receipt_path)],capture_output=True,text=True)
        self.assertEqual(result.returncode,1)
        self.assertEqual(result.stderr,'')
        self.assertNotIn('PRIVATE',result.stdout)
        self.assertEqual(json.loads(result.stdout)['error'],'static_result_verification_failed')


if __name__ == '__main__': unittest.main()

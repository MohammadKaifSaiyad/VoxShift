"""Model-free boundaries for the remote package audit launcher."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'scripts/spikes/kaggle_env_audit/run_audit.py'
spec = importlib.util.spec_from_file_location('env_audit_runner', PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def approved():
    return {'packages': [{'name': 'numpy', 'version': '1.26.4',
        'policy_exception_approved': True,
        'wheel': {'filename': 'numpy-1.26.4-test.whl', 'upstream_sha256': 'a'*64}},
        {'name': 'nvidia-cuda-runtime-cu12', 'version': '12.4.127',
        'policy_exception_approved': True,
        'wheel': {'filename': 'nvidia_cuda_runtime_cu12-12.4.127-test.whl',
                  'upstream_sha256': 'b'*64}}]}


def resolution():
    return {'version': '1', 'install': [
        {'metadata': {'name': p['name'], 'version': p['version']},
         'download_info': {'url': 'https://files.pythonhosted.org/pkg/'+p['wheel']['filename'],
                           'archive_info': {'hashes': {'sha256': p['wheel']['upstream_sha256']}}}}
        for p in approved()['packages']]}


class Boundaries(unittest.TestCase):
    def test_local_execution_refused_before_setup(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(runner.AuditError):
                runner.require_kaggle('Darwin', Path(d))
            with self.assertRaises(runner.AuditError):
                runner.require_kaggle('Linux', Path(d)/'missing')

    def test_reviewed_resolution_retains_exact_receipts(self):
        rows = runner.validate_resolution(resolution(), approved())
        self.assertEqual({r['name'] for r in rows}, {'numpy','nvidia-cuda-runtime-cu12'})
        self.assertEqual(rows[0]['sha256'], 'a'*64)
        self.assertNotIn('metadata', rows[0])

    def test_unapproved_exception_refused(self):
        evidence = approved(); evidence['packages'][0]['policy_exception_approved'] = False
        with self.assertRaises(runner.AuditError):
            runner.validate_resolution(resolution(), evidence)

    def test_changed_exception_artifact_refused(self):
        for change in ('version', 'filename', 'sha256'):
            report = resolution(); item = report['install'][0]
            if change == 'version': item['metadata']['version'] = '2.0.0'
            elif change == 'filename': item['download_info']['url'] = 'https://files.pythonhosted.org/pkg/other.whl'
            else: item['download_info']['archive_info']['hashes']['sha256'] = 'c'*64
            with self.subTest(change=change), self.assertRaises(runner.AuditError):
                runner.validate_resolution(report, approved())

    def test_missing_exception_package_refused(self):
        report = resolution(); report['install'].pop()
        with self.assertRaises(runner.AuditError): runner.validate_resolution(report, approved())

    def test_ordinary_gpl_application_stops_before_install_lgpl_does_not(self):
        for declaration in ('GPL-3.0-only', 'AGPL-3.0-or-later'):
            report = resolution()
            item = json.loads(json.dumps(report['install'][0]))
            item['metadata'].update(name='application', license_expression=declaration)
            report['install'].append(item)
            with self.subTest(declaration=declaration), self.assertRaises(runner.AuditError):
                runner.validate_resolution(report, approved())
        report = resolution()
        item = json.loads(json.dumps(report['install'][0]))
        item['metadata'].update(name='lgpl-library', license_expression='LGPL-2.1-or-later')
        report['install'].append(item)
        self.assertEqual(len(runner.validate_resolution(report, approved())), 3)

    def test_installed_pin_is_not_treated_as_approval_for_new_gpl_application(self):
        report = resolution()
        item = json.loads(json.dumps(report['install'][0]))
        item['metadata'].update(name='application', classifiers=['License :: OSI Approved :: GNU General Public License v3 (GPLv3)'])
        report['install'].append(item)
        with self.assertRaises(runner.AuditError): runner.validate_resolution(report, approved())

    def test_new_nvidia_and_excluded_package_refused(self):
        for name in ('nvidia-new-cu12','pykakasi','Gradio','spacy_pkuseg'):
            report = resolution(); item = json.loads(json.dumps(report['install'][0]))
            item['metadata']['name'] = name
            report['install'].append(item)
            with self.subTest(name=name), self.assertRaises(runner.AuditError):
                runner.validate_resolution(report, approved())

    def test_duplicate_normalized_distribution_refused(self):
        report = resolution(); report['install'].append(report['install'][0])
        with self.assertRaises(runner.AuditError): runner.validate_resolution(report, approved())

    def test_untrusted_origin_and_missing_hash_refused(self):
        for url in ('http://files.pythonhosted.org/pkg/a.whl',
                    'https://user:secret@files.pythonhosted.org/pkg/a.whl',
                    'https://files.pythonhosted.org/pkg/a.whl?token=secret',
                    'https://example.com/pkg/a.whl'):
            report = resolution(); report['install'][0]['download_info']['url'] = url
            with self.subTest(url=url), self.assertRaises(runner.AuditError):
                runner.validate_resolution(report, approved())
        report = resolution(); report['install'][0]['download_info']['archive_info'] = {}
        with self.assertRaises(runner.AuditError): runner.validate_resolution(report, approved())

    def test_artifact_bytes_verified_and_partial_removed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'package.whl'; path.write_bytes(b'wheel')
            wanted = hashlib.sha256(b'wheel').hexdigest()
            self.assertEqual(runner.verify_artifact(path, wanted)['bytes'], 5)
            with self.assertRaises(runner.AuditError): runner.verify_artifact(path, '0'*64)

    def test_computed_digest_is_distinct_from_publisher_verification(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'artifact'; path.write_bytes(b'evidence')
            receipt = runner.verify_artifact(path, None)
            self.assertTrue(receipt['sha256_computed'])
            self.assertFalse(receipt['full_hash_verified'])

    def test_rejected_resolution_summary_never_exports_download_credentials(self):
        report = resolution()
        report['install'][0]['download_info']['url'] = 'https://user:SECRET@host.test/x?token=SECRET'
        report['install'][0]['metadata']['license_expression'] = 'GPL-3.0-only'
        summary = runner.resolution_summary(report)
        self.assertNotIn('SECRET', json.dumps(summary))
        self.assertEqual(summary[0]['license_expression'], 'GPL-3.0-only')

    def test_environment_drops_secrets_and_redirects_caches(self):
        env = runner.audit_environment(Path('/tmp/audit'), {'PATH':'/bin','HF_TOKEN':'secret',
            'KAGGLE_KEY':'secret','AWS_ACCESS_KEY_ID':'secret','HOME':'/private/user',
            'PIP_INDEX_URL':'https://user:secret@example.com','PYTHONPATH':'/sensitive'})
        self.assertNotIn('HF_TOKEN',env)
        self.assertNotIn('KAGGLE_KEY',env)
        self.assertNotIn('AWS_ACCESS_KEY_ID',env)
        self.assertNotIn('PYTHONPATH',env)
        self.assertEqual(env['HOME'], '/tmp/audit/home')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0')
        self.assertEqual(env['PIP_INDEX_URL'],'https://pypi.org/simple')

    def test_environment_preserves_host_driver_path_without_preload_or_python_path(self):
        driver_path = '/usr/local/nvidia/lib:/usr/local/nvidia/lib64'
        env = runner.audit_environment(Path('/tmp/audit'), {
            'PATH': '/usr/bin', 'LD_LIBRARY_PATH': driver_path,
            'LD_PRELOAD': '/private/injected.so', 'PYTHONPATH': '/private/modules',
            'KAGGLE_KEY': 'secret', 'HF_TOKEN': 'secret'})
        self.assertEqual(env.get('LD_LIBRARY_PATH'), driver_path)
        for key in ('LD_PRELOAD', 'PYTHONPATH', 'KAGGLE_KEY', 'HF_TOKEN'):
            self.assertNotIn(key, env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        absent = runner.audit_environment(Path('/tmp/audit'), {'PATH': '/usr/bin'})
        self.assertNotIn('LD_LIBRARY_PATH', absent)

    def test_output_refuses_binary_symlink_and_oversize(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'results.json').write_text('{}')
            self.assertEqual(runner.validate_outputs(root, 100),2)
            (root/'payload.so').write_bytes(b'ELF')
            with self.assertRaises(runner.AuditError): runner.validate_outputs(root,100)
            (root/'payload.so').unlink(); (root/'outside.json').symlink_to('/etc/hosts')
            with self.assertRaises(runner.AuditError): runner.validate_outputs(root,100)
            (root/'outside.json').unlink()
            with self.assertRaises(runner.AuditError): runner.validate_outputs(root,1)

    def test_t4_preflight_rejects_wrong_device(self):
        self.assertEqual(runner.parse_gpu_inventory('0, Tesla T4, 15360, 580.0\n1, Tesla T4, 15360, 580.0')[0]['name'],'Tesla T4')
        for inventory in ('', '0, NVIDIA A100, 40960, 580.0', '0, Tesla T4, NaN, 580.0'):
            with self.subTest(inventory=inventory), self.assertRaises(runner.AuditError):
                runner.parse_gpu_inventory(inventory)

    def test_template_is_private_without_attached_inputs(self):
        d=json.loads((PATH.parent/'kernel-metadata.template.json').read_text())
        self.assertTrue(d['is_private']); self.assertTrue(d['enable_gpu'])
        self.assertFalse(d['enable_tpu'])
        for key in ('dataset_sources','competition_sources','kernel_sources','model_sources'):
            self.assertEqual(d[key],[])


if __name__ == '__main__': unittest.main()

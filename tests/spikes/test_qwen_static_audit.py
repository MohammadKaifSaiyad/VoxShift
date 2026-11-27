"""Static audit coordinator checks; all archive/network doubles stay in tests."""
import hashlib
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'scripts/spikes/kaggle_qwen_probe/run_static_audit.py'


def load():
    spec = importlib.util.spec_from_file_location('qwen_static_test', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StaticAuditTests(unittest.TestCase):
    def setUp(self):
        self.m = load()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def profile(self):
        rows = json.loads((ROOT / 'docs/audits/2026-11-20-qwen-runtime-preparation.json').read_text())['packages']
        return {'kind': 'qwen-environment-probe', 'owner_approved': False,
                'static_review': {'owner_approved': False, 'run_count': 1,
                                  'notebook_slug': 'voxshift-qwen-wheel-audit',
                                  'artifacts': rows, 'limits': dict(self.m.LIMITS),
                                  'package_installation': False, 'package_import': False,
                                  'model_inference': False, 'enable_gpu': False, 'enable_tpu': False}}

    def test_unapproved_profile_is_reviewable_but_not_executable(self):
        p = self.profile()
        self.assertEqual(len(self.m.validate_profile(p, require_approval=False)), 3)
        with self.assertRaises(self.m.AuditError): self.m.validate_profile(p)
        p['owner_approved'] = True
        with self.assertRaises(self.m.AuditError): self.m.validate_profile(p)
        p['static_review']['owner_approved'] = True
        p['owner_approved'] = False  # CPU inspection never approves the runtime annex.
        self.assertEqual(len(self.m.validate_profile(p)), 3)

    def test_scope_and_artifact_changes_are_rejected(self):
        mutations = [lambda s: s.update(run_count=2), lambda s: s.update(enable_gpu=True),
                     lambda s: s.update(package_installation=True), lambda s: s.update(package_import=True),
                     lambda s: s.update(model_inference=True), lambda s: s['artifacts'].pop(),
                     lambda s: s['artifacts'].append(s['artifacts'][0]),
                     lambda s: s['artifacts'][0]['wheel'].update(sha256='0'*64),
                     lambda s: s['artifacts'][0]['wheel'].update(bytes=1),
                     lambda s: s['artifacts'][0]['wheel'].update(url='https://example.com/payload.whl'),
                     lambda s: s['artifacts'][0]['metadata'].update(sha256='0'*64),
                     lambda s: s['limits'].update(download_limit_bytes=2**30)]
        for mutate in mutations:
            p = self.profile(); mutate(p['static_review'])
            with self.subTest(mutation=mutate), self.assertRaises(self.m.AuditError):
                self.m.validate_profile(p, require_approval=False)

    def test_remote_check_rejects_local_and_noncanonical_output(self):
        with self.assertRaises(self.m.AuditError): self.m.require_remote('Darwin', self.root)
        with self.assertRaises(self.m.AuditError): self.m.require_remote('Linux', self.root)

    def test_payload_scratch_must_be_owned_by_launcher_outside_saved_outputs(self):
        with tempfile.TemporaryDirectory(prefix='voxshift-qwen-audit-source-', dir='/tmp') as name:
            root = Path(name).resolve(); profile = root/'profile.json'; profile.write_text('{}')
            self.assertEqual(self.m.source_root(profile), root)
            alias = root/'alias.json'; alias.symlink_to(profile)
            with self.assertRaises(self.m.AuditError): self.m.source_root(alias)
        bad = self.root/'profile.json'; bad.write_text('{}')
        with self.assertRaises(self.m.AuditError): self.m.source_root(bad)

    def test_download_origin_rejects_before_open(self):
        for url in ('http://files.pythonhosted.org/a', 'https://files.pythonhosted.org.evil/a',
                    'https://user@files.pythonhosted.org/a', 'https://files.pythonhosted.org/a?q=1',
                    'https://files.pythonhosted.org:444/a', 'https://files.pythonhosted.org/a#fragment'):
            with self.subTest(url=url), self.assertRaises(self.m.AuditError): self.m.checked_url(url)

    def test_redirects_cannot_receive_uncounted_response_bodies(self):
        handler = self.m.CheckedRedirect()
        with self.assertRaises(self.m.AuditError):
            handler.redirect_request(self.m.Request('https://files.pythonhosted.org/first'), None,
                                     302, 'Found', {}, 'https://files.pythonhosted.org/other')

    def test_download_hash_size_total_deadline_and_sanitized_failure(self):
        raw = b'test-only archive bytes'
        item = {'filename': 'fixture.whl', 'url': 'https://files.pythonhosted.org/fixture.whl',
                'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}

        class Response(io.BytesIO):
            url = item['url']

        def run(data=raw, counter=None, deadline=100, expected=None):
            path = self.root / 'fixture.whl'
            if path.exists(): path.unlink()
            with patch.object(self.m, 'open_response', return_value=Response(data)), \
                 patch.object(self.m.time, 'monotonic', return_value=1), \
                 patch.object(self.m, 'check_space'):
                return self.m.download(expected or item, self.root, deadline, counter or [0])

        self.assertEqual(run().read_bytes(), raw)
        for options in ({'data': raw+b'x'}, {'data': raw[:-1]}, {'data': b'x'*len(raw)},
                        {'counter': [self.m.LIMITS['download_limit_bytes']]}, {'deadline': 0}):
            with self.subTest(options=options), self.assertRaises(self.m.AuditError): run(**options)

    def test_output_rules_reject_binary_symlink_and_excess(self):
        out = self.root / 'out'; out.mkdir()
        (out / 'run.json').write_text('{}')
        self.assertGreater(self.m.validate_outputs(out), 0)
        (out / 'payload.whl').write_bytes(b'x')
        with self.assertRaises(self.m.AuditError): self.m.validate_outputs(out)
        (out / 'payload.whl').unlink()
        (out / 'link.txt').symlink_to(out / 'run.json')
        with self.assertRaises(self.m.AuditError): self.m.validate_outputs(out)
        (out / 'link.txt').unlink()
        with self.assertRaises(self.m.AuditError): self.m.validate_outputs(out, limit=1)

    def test_evidence_is_bounded_before_any_saved_output_copy(self):
        evidence = self.root / 'scratch-evidence'; evidence.mkdir()
        output = self.root / 'saved'; output.mkdir()
        (evidence / 'report.json').write_text('{"status":"requires_main_review"}')
        with self.assertRaises(self.m.AuditError):
            self.m.publish_evidence(evidence, output, limit=1)
        self.assertEqual(list(output.iterdir()), [])
        self.m.publish_evidence(evidence, output)
        self.assertEqual((output/'report.json').read_bytes(), (evidence/'report.json').read_bytes())
        with self.assertRaises(self.m.AuditError): self.m.publish_evidence(evidence, output)

    def test_cli_sanitizes_unexpected_error(self):
        stdout = io.StringIO()
        with patch.object(self.m, 'run', side_effect=RuntimeError('SECRET fixture')), contextlib.redirect_stdout(stdout):
            code = self.m.main(['--profile', 'profile.json', '--output', str(self.root)])
        self.assertEqual(code, 1)
        self.assertNotIn('SECRET', stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())['error'], 'static_audit_failed')

    def test_collection_stages_evidence_and_cleans_archives_on_success_or_failure(self):
        rows = self.profile()['static_review']['artifacts']
        for fail in (False, True):
            owned = self.root/('failure' if fail else 'success'); owned.mkdir()
            output = owned/'saved'
            def download(item, scratch, deadline, counter):
                path = scratch/item['filename']; path.write_bytes(b'test-only inert bytes')
                counter[0] += 21
                return path
            def inspect(path, row, target):
                self.assertTrue(target.parent.is_dir())
                target.mkdir(); (target/'notice.txt').write_text('test notice')
                if fail: raise RuntimeError('SECRET fixture')
                return {'status': 'requires_main_review', 'license_cleared': False}
            fake = types.ModuleType('inspect_wheels'); fake.inspect_wheel = inspect
            with patch.dict('sys.modules', {'inspect_wheels': fake}), patch.object(self.m, 'download', download), \
                 patch.object(self.m, 'check_space'):
                code = self.m.collect(rows, owned, output, 'a'*64)
            result = json.loads((output/'run.json').read_text())
            self.assertEqual(code, 1 if fail else 0)
            self.assertTrue(result['scratch_cleanup_completed'])
            self.assertFalse(list(owned.glob('payload-*')))
            self.assertFalse(result['license_cleared'])
            self.assertTrue(result['requires_main_review'])
            self.assertNotIn('SECRET', (output/'run.json').read_text())
            if fail: self.assertEqual([p.name for p in output.iterdir()], ['run.json'])
            else: self.assertEqual(len(result['artifacts']), 3)


if __name__ == '__main__':
    unittest.main()

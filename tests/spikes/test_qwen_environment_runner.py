"""Model-free Qwen coordinator tests; downloads and child execution are doubles only."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/kaggle_qwen_probe/run_environment.py'
PROFILE = ROOT / 'docs/proposals/2026-11-21-qwen-environment-probe.json'


class Response(io.BytesIO):
    url = 'https://files.pythonhosted.org/packages/test.whl'
    def __enter__(self): return self
    def __exit__(self, *args): return False


def archive(path, entries):
    with tarfile.open(path, 'w:gz') as stream:
        for name, value, kind in entries:
            item = tarfile.TarInfo(name)
            if kind == 'link':
                item.type = tarfile.SYMTYPE; item.linkname = value
                stream.addfile(item)
            else:
                raw = value.encode(); item.size = len(raw); item.mode = 0o755
                stream.addfile(item, io.BytesIO(raw))


class EnvironmentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('qwen_environment_runner', MODULE)
        cls.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.m)
        cls.profile = json.loads(PROFILE.read_bytes())

    def test_artifact_plan_deduplicates_setuptools_and_accounts_every_byte(self):
        rows = self.m.artifact_plan(self.profile)
        self.assertEqual(len(rows), 63)
        self.assertEqual(sum(r['name'] == 'setuptools' for r in rows), 1)
        self.assertEqual(sum(r['bytes'] for r in rows) + self.profile['runtime']['interpreter']['bytes'],
                         self.profile['limits']['planned_download_bytes'])
        broken = copy.deepcopy(self.profile)
        broken['runtime']['bootstrap_artifacts'][1]['sha256'] = '0' * 64
        with self.assertRaisesRegex(self.m.RunnerError, 'artifact_identity_conflict'):
            self.m.artifact_plan(broken)

    def test_no_builds_or_non_wheels_in_download_plan(self):
        for field, value in [('kind', 'sdist'), ('filename', '../escape.whl'),
                             ('url', 'http://files.pythonhosted.org/test.whl')]:
            profile = copy.deepcopy(self.profile); profile['runtime']['artifacts'][0][field] = value
            with self.subTest(field=field), self.assertRaises(self.m.RunnerError):
                self.m.artifact_plan(profile)

    def test_draft_gate_runs_before_scratch_child_or_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            working = Path(temporary).resolve(); output = working / 'result'
            args = types.SimpleNamespace(profile=PROFILE, output=output)
            contract = mock.Mock()
            contract.validate_profile.side_effect = ValueError('secret should not appear')
            with mock.patch.object(self.m, 'WORKING', working), \
                 mock.patch.object(self.m, 'require_remote'), \
                 mock.patch.object(self.m, 'load_contract', return_value=contract), \
                 mock.patch.object(self.m, 'verify_bound_inputs', return_value={}), \
                 mock.patch.object(self.m.tempfile, 'mkdtemp') as scratch, \
                 mock.patch.object(self.m.subprocess, 'Popen') as child:
                self.assertEqual(self.m.run_environment(args), 1)
            scratch.assert_not_called(); child.assert_not_called()
            result = json.loads((output / 'run.json').read_bytes())
            self.assertEqual(result['error'], 'profile_or_input_gate_failed')
            self.assertNotIn('secret', json.dumps(result))

    def test_safe_extraction_rejects_traversal_escaping_links_and_expansion(self):
        cases = [[('../escape', 'bad', 'file')], [('python/link', '/etc/passwd', 'link')],
                 [('python/link', '../../../escape', 'link')], [('python/a', 'xxxx', 'file')]]
        for number, entries in enumerate(cases):
            with self.subTest(number=number), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); source = root / 'python.tar.gz'; archive(source, entries)
                with self.assertRaises(self.m.RunnerError):
                    self.m.safe_extract_python(source, root / 'extracted', max_bytes=3)

    def test_safe_extraction_accepts_internal_interpreter_link(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'python.tar.gz'
            archive(source, [('python/bin/python3.11', 'tiny', 'file'),
                             ('python/bin/python3', 'python3.11', 'link')])
            receipt = self.m.safe_extract_python(source, root / 'extracted')
            self.assertEqual(receipt['expanded_bytes'], 4)
            self.assertEqual((root / 'extracted/python/bin/python3').read_text(), 'tiny')

    def test_fetch_hash_failure_removes_partial_and_never_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); session = self.m.Session(root, time.monotonic() + 20)
            row = {'bytes': 4, 'sha256': hashlib.sha256(b'good').hexdigest(), 'url': Response.url}
            opener = mock.Mock(); opener.open.return_value = Response(b'evil')
            with mock.patch.object(self.m, 'build_opener', return_value=opener), \
                 mock.patch.object(session, 'space'):
                with self.assertRaisesRegex(self.m.RunnerError, 'download_identity_mismatch'):
                    session.fetch(row, root / 'artifacts/test.whl')
            self.assertEqual(opener.open.call_count, 1)
            self.assertEqual(session.downloaded_bytes, 4)
            self.assertFalse((root / 'artifacts/test.whl').exists())

    def test_fetch_enforces_aggregate_budget_and_origin_before_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); session = self.m.Session(root, time.monotonic() + 20)
            row = {'bytes': 4, 'sha256': hashlib.sha256(b'good').hexdigest(), 'url': Response.url}
            session.downloaded_bytes = self.m.MAX_DOWNLOAD - 3
            opener = mock.Mock(); opener.open.return_value = Response(b'good')
            with mock.patch.object(self.m, 'build_opener', return_value=opener), \
                 mock.patch.object(session, 'space'):
                with self.assertRaisesRegex(self.m.RunnerError, 'download_budget_exceeded'):
                    session.fetch(row, root / 'artifacts/test.whl')
                row['url'] = 'https://example.test/not-reviewed.whl'
                with self.assertRaisesRegex(self.m.RunnerError, 'download_origin_rejected'):
                    session.fetch(row, root / 'artifacts/test.whl')
            self.assertEqual(opener.open.call_count, 0)

    def test_environment_drops_secrets_pythonpath_and_global_caches(self):
        root = Path('/tmp/owned')
        env = self.m.subprocess_environment(root, {'PATH': '/usr/bin', 'LD_LIBRARY_PATH': '/driver',
                                                  'PYTHONPATH': '/untrusted', 'KAGGLE_KEY': 'secret'})
        self.assertNotIn('KAGGLE_KEY', env)
        self.assertNotEqual(env.get('PYTHONPATH'), '/untrusted')
        self.assertEqual(env['LD_LIBRARY_PATH'], '/driver')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        for name in ('HOME', 'TMPDIR', 'HF_HOME', 'XDG_CACHE_HOME', 'PIP_CACHE_DIR'):
            self.assertTrue(Path(env[name]).is_relative_to(root))

    def test_output_validation_rejects_binary_symlink_nan_and_budget(self):
        for name, raw, cap in [('binary.whl', b'wheel', 20), ('null.txt', b'a\0b', 20),
                               ('nan.json', b'{"x": NaN}', 20), ('big.txt', b'aaaa', 3)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); (root / name).write_bytes(raw)
                with self.assertRaises(self.m.RunnerError): self.m.validate_outputs(root, cap)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / 'link.txt').symlink_to('/etc/passwd')
            with self.assertRaises(self.m.RunnerError): self.m.validate_outputs(root)

    def test_probe_validation_binds_profile_source_guards_and_gpu(self):
        profile = self.profile; inputs = {'profile': {'sha256': 'a' * 64}, 'probe': {'sha256': 'b' * 64}}
        result = self.good_probe(profile, inputs)
        self.m.validate_probe(result, profile, inputs)
        changes = [('model_loaded', True), ('status', 'failed'), ('profile_sha256', 'c' * 64),
                   ('watermark_verified', True), ('production_cleared', True)]
        for key, value in changes:
            changed = copy.deepcopy(result); changed[key] = value
            with self.subTest(key=key), self.assertRaises(self.m.RunnerError):
                self.m.validate_probe(changed, profile, inputs)
        for field, key, value in [('execution', 'hub_calls', 1), ('network', 'blocked_calls', 1),
                                  ('hardware', 'visible_devices', 2), ('execution', 'excluded_imports', 0),
                                  ('execution', 'excluded_absence_checks', 10001),
                                  ('execution', 'excluded_absence_checks', -1),
                                  ('execution', 'subprocess_absence_checks', 11)]:
            changed = copy.deepcopy(result); changed[field][key] = value
            with self.assertRaises(self.m.RunnerError): self.m.validate_probe(changed, profile, inputs)
        changed = copy.deepcopy(result); changed['denied_calls'] = [{'entry': 'os.system', 'callers': ['x']}]
        with self.assertRaisesRegex(self.m.RunnerError, 'probe_guard_attempt'):
            self.m.validate_probe(changed, profile, inputs)

    @staticmethod
    def good_probe(profile, inputs):
        versions = {r['name']: r['version'] for group in ('artifacts', 'bootstrap_artifacts')
                    for r in profile['runtime'][group]}
        return {'schema_version': 1, 'kind': 'voxshift-qwen-environment-probe', 'status': 'completed',
                'profile_sha256': inputs['profile']['sha256'], 'probe_sha256': inputs['probe']['sha256'],
                'owner_decision': profile['owner_decision'], 'source_revision': profile['source']['revision'],
                'versions': versions, 'overlay_files': profile['source']['overlay']['files'],
                'model_loaded': False, 'inference_run': False, 'perth_constructed': False,
                'watermark_verified': False, 'production_cleared': False,
                'network': {'blocked_calls': 0},
                'execution': {'compiler_attempts': 0, 'model_load_attempts': 0, 'hub_calls': 0,
                              'excluded_absence_checks': 1, 'triton_absence_checks': 2,
                              'subprocess_absence_checks': 1},
                'denied_calls': [],
                'hardware': {'gpu': 'Tesla T4', 'visible_devices': 1, 'compute_capability': [7, 5],
                             'dtype': 'float16', 'sdpa_backend': 'math', 'finite_cuda_tensor': True,
                             'finite_cuda_sdpa': True}, 'total_seconds': 1.0}

    def exercise_stages(self, rejected=None, probe_failure=None):
        """Real coordinator flow with doubles replacing downloads, interpreter and subprocesses."""
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve(); scratch = root / 'scratch'; scratch.mkdir()
        output = scratch / 'returned'; output.mkdir(); probe_output = root / 'probe'
        args = types.SimpleNamespace(profile=PROFILE, baseline=root / 'baseline.json',
                                     collector=root / 'collect_env.py', probe=root / 'probe.py',
                                     overlay=root / 'overlay', output=output)
        inputs = {'profile': {'sha256': 'a' * 64}, 'probe': {'sha256': 'b' * 64}}
        events = []; commands = []
        session = mock.Mock(scratch=scratch, downloaded_bytes=0)
        def fetch(row, target, kind='artifact'):
            events.append('fetch'); return {'sha256': row['sha256'], 'bytes': row['bytes'], 'full_hash_verified': True}
        session.fetch.side_effect = fetch
        def run(label, command, **kwargs):
            events.append(label); commands.append((label, command))
            if label == 'gpu_inventory': return 0, '0, Tesla T4, 15360, 550.90.07\n'
            if label == 'collect_environment':
                target = Path(command[command.index('--output') + 1]); target.mkdir()
                (target / 'environment.json').write_text('{"status":"completed"}')
            if label == 'dependency_audit':
                (output / 'dependencies.json').write_text(json.dumps({'status': 'completed',
                    'missing': [{'package': 'torch', 'dependency': 'triton'}], 'conflicts': [],
                    'invalid': [], 'direct_url_requirements': []}))
            if label == 'environment_probe':
                probe_output.mkdir()
                if probe_failure:
                    (probe_output / 'probe.json').write_text(json.dumps(probe_failure))
                    raise self.m.RunnerError('child_stage_failed')   # as Session.run does on exit 1
                (probe_output / 'probe.json').write_text(json.dumps(self.good_probe(self.profile, inputs)))
            return 0
        session.run.side_effect = run
        contract = mock.Mock()
        def audit(*args):
            events.append('audit_passed')
            if rejected == 'audit': raise ValueError('audit rejected')
            return {'verified': True}
        def dependencies(*args):
            events.append('dependencies_passed')
            if rejected == 'dependencies': raise ValueError('dependencies rejected')
        contract.validate_environment.side_effect = audit
        contract.validate_dependencies.side_effect = dependencies
        def install(*args): events.append('install'); return scratch / 'venv/bin/python'
        result = {'artifacts': []}
        with mock.patch.object(self.m, 'install_environment', side_effect=install), \
             mock.patch.object(self.m, 'verify_overlay', return_value={}), \
             mock.patch.object(self.m, 'verify_installed_tree', return_value={'unrecorded_files': 0}):
            if rejected:
                with self.assertRaises(ValueError):
                    self.m.execute_environment(args, self.profile, {}, contract, session, probe_output, output, inputs, result)
            else:
                self.m.execute_environment(args, self.profile, {}, contract, session, probe_output, output, inputs, result)
        return events, commands, result

    def test_installed_audit_and_dependencies_gate_probe_after_all_downloads(self):
        events, commands, result = self.exercise_stages()
        self.assertEqual(events.count('fetch'), 64)  # 63 unique wheels plus CPython
        self.assertLess(max(i for i, label in enumerate(events) if label == 'fetch'), events.index('install'))
        self.assertLess(events.index('collect_environment'), events.index('audit_passed'))
        self.assertLess(events.index('audit_passed'), events.index('dependency_audit'))
        self.assertLess(events.index('dependencies_passed'), events.index('environment_probe'))
        self.assertTrue(result['environment_verified']); self.assertTrue(result['probe_passed'])
        for label, command in commands:
            if label in ('collect_environment', 'dependency_audit', 'environment_probe'):
                self.assertIn('-S', command); self.assertIn('-I', command); self.assertIn('-B', command)

    def test_probe_failure_returns_its_fixed_code_before_cleanup(self):
        # D-100 run 1 lost the probe's own result: it was deleted with the probe directory.
        failure = {'schema_version': 1, 'kind': 'voxshift-qwen-environment-probe', 'status': 'failed',
                   'error': 'excluded_import_attempt', 'model_loaded': False, 'total_seconds': 3.5}
        with self.assertRaisesRegex(self.m.RunnerError, 'child_stage_failed'):
            self.exercise_stages(probe_failure=failure)
        for bad, expected in ((dict(failure, error='Traceback /secret/path'), 'unexpected_probe_report'),
                              (dict(failure, kind='other'), 'unexpected_probe_report')):
            with self.subTest(expected=expected):
                result = {}
                temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
                root = Path(temporary.name); probe = root / 'probe'; out = root / 'out'
                probe.mkdir(); out.mkdir(); (probe / 'probe.json').write_text(json.dumps(bad))
                self.m.return_probe_failure(probe, out, result)
                self.assertEqual(result['probe_error'], expected)
        result = {}
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        root = Path(temporary.name); probe = root / 'probe'; out = root / 'out'
        probe.mkdir(); out.mkdir(); (probe / 'probe.json').write_text(json.dumps(failure))
        self.m.return_probe_failure(probe, out, result)
        self.assertEqual(result['probe_error'], 'excluded_import_attempt')
        self.assertEqual(json.loads((out / 'probe-failure.json').read_text()), failure)
        # Absent, oversized or extra files never raise and never copy anything.
        for prepare in (lambda p: None, lambda p: (p / 'extra.txt').write_text('x'),
                        lambda p: (p / 'probe.json').write_text('{' + ' ' * 70000 + '}')):
            result = {}
            temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
            root = Path(temporary.name); probe = root / 'probe'; out = root / 'out'; probe.mkdir(); out.mkdir()
            if prepare is not None: prepare(probe)
            self.m.return_probe_failure(probe, out, result)
            self.assertFalse((out / 'probe-failure.json').exists())
            self.assertEqual(result['probe_error'], 'probe_report_unavailable')

    def test_audit_or_dependency_failure_never_starts_probe(self):
        for stage in ('audit', 'dependencies'):
            with self.subTest(stage=stage):
                events, commands, result = self.exercise_stages(stage)
                self.assertNotIn('environment_probe', events)
                if stage == 'audit': self.assertNotIn('dependency_audit', events)

    def test_timeout_kills_entire_child_group_before_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); process = mock.Mock(pid=12345)
            process.poll.return_value = None
            with mock.patch.object(self.m.subprocess, 'Popen', return_value=process), \
                 mock.patch.object(self.m.os, 'killpg') as kill, \
                 mock.patch.object(self.m.time, 'monotonic', return_value=20):
                with self.assertRaisesRegex(self.m.RunnerError, 'session_deadline_exceeded'):
                    self.m.supervise_child(['python', 'child.py'], {}, root, 10)
            kill.assert_called_once_with(12345, self.m.signal.SIGKILL)
            process.wait.assert_called_once()

    def installed_fixture(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve(); env = root / 'venv'; site = env / self.m.SITE_PACKAGES
        meta = site / 'demo-1.dist-info'; meta.mkdir(parents=True)
        artifacts = root / 'artifacts'; artifacts.mkdir()
        wheel = dict(name='demo', version='1', filename='demo-1-py3-none-any.whl',
                     bytes=4, sha256='a'*64, url='https://files.pythonhosted.org/demo.whl')
        direct = {'archive_info': {'hash':'sha256='+'a'*64, 'hashes':{'sha256':'a'*64}},
                  'url':(artifacts / wheel['filename']).as_uri()}
        (meta / 'direct_url.json').write_text(json.dumps(direct))
        (site / 'demo.py').write_text('pass\n')
        report = {'distributions':[{'name':'demo', 'metadata_directory':meta.relative_to(env).as_posix(),
                    'record':{'entries':[{'path':p.relative_to(env).as_posix()}
                                        for p in site.rglob('*') if p.is_file()]}}]}
        profile = {'runtime':{'artifacts':[wheel], 'bootstrap_artifacts':[]}}
        return env, site, meta, artifacts, report, profile

    def test_unrecorded_files_are_rejected_before_site_is_added(self):
        env,site,meta,artifacts,report,profile = self.installed_fixture()
        self.assertEqual(self.m.verify_installed_tree(env,report,profile,artifacts)['unrecorded_files'],0)
        for name in ('hidden.py','extra.pth','sitecustomize.py','cached.pyc'):
            with self.subTest(name=name):
                path = site / name; path.write_text('pass\n')
                with self.assertRaises(self.m.RunnerError):
                    self.m.verify_installed_tree(env,report,profile,artifacts)
                path.unlink()

    def test_recorded_and_verified_wheel_bytecode_is_allowed(self):
        # D-99 run 1 regression: numpy 1.26.4 ships one RECORD-hashed .pyc
        # (numpy/distutils/__pycache__/conv_template.cpython-311.pyc).
        env,site,meta,artifacts,report,profile = self.installed_fixture()
        cached = site / 'demo/__pycache__/conv_template.cpython-311.pyc'
        cached.parent.mkdir(parents=True); cached.write_bytes(b'wheel bytecode')
        entry = {'path': cached.relative_to(env).as_posix(), 'status': 'verified'}
        report['distributions'][0]['record']['entries'].append(entry)
        self.assertEqual(self.m.verify_installed_tree(env,report,profile,artifacts)['recorded_bytecode_files'], 1)
        for status in ('mismatch', 'unhashed_observed', None):
            with self.subTest(status=status):
                entry['status'] = status
                with self.assertRaisesRegex(self.m.RunnerError, 'installed_startup_or_bytecode_rejected'):
                    self.m.verify_installed_tree(env,report,profile,artifacts)
        entry['status'] = 'verified'
        hook = site / 'sitecustomize.py'; hook.write_text('pass\n')
        report['distributions'][0]['record']['entries'].append(
            {'path': hook.relative_to(env).as_posix(), 'status': 'verified'})
        with self.assertRaisesRegex(self.m.RunnerError, 'installed_startup_or_bytecode_rejected'):
            self.m.verify_installed_tree(env,report,profile,artifacts)

    def test_failure_code_exports_only_fixed_codes(self):
        self.assertEqual(self.m.failure_code(self.m.RunnerError('input_file_invalid')), 'input_file_invalid')
        contract_error = type('ContractError', (ValueError,), {})
        self.assertEqual(self.m.failure_code(contract_error('baseline_invalid')), 'baseline_invalid')
        for error in (ValueError('/private/path'), self.m.RunnerError('Has /path'), KeyError('x'),
                      contract_error('a'*80), OSError('disk')):
            with self.subTest(error=type(error).__name__):
                self.assertEqual(self.m.failure_code(error), 'unexpected_exception')

    def test_child_failure_records_its_fixed_error_code(self):
        import os
        with tempfile.TemporaryDirectory() as working:
            scratch = Path(tempfile.mkdtemp(prefix='voxshift-qwen-env-', dir='/tmp')).resolve()
            self.addCleanup(lambda: __import__('shutil').rmtree(scratch, ignore_errors=True))
            working = Path(working).resolve(); probe = working / (scratch.name + '-probe')
            (scratch / 'owner.json').write_text(json.dumps(
                {'parent_pid': os.getppid(), 'probe_output': str(probe), 'deadline': 99.0}))
            args = types.SimpleNamespace(owned_scratch=scratch, probe_output=probe, deadline=99.0,
                                         profile=scratch / 'missing-profile.json')
            with mock.patch.object(self.m, 'WORKING', working), \
                 mock.patch.object(self.m, 'require_remote', return_value=None):
                self.assertEqual(self.m._child(args), 1)
            result = json.loads((scratch / 'returned/run.json').read_text())
            self.assertEqual(result['error'], 'environment_stage_failed')
            self.assertEqual(result['error_code'], 'input_file_invalid')

    def test_generated_direct_url_must_name_exact_reviewed_local_wheel(self):
        env,site,meta,artifacts,report,profile = self.installed_fixture()
        path = meta / 'direct_url.json'; original = json.loads(path.read_text())
        for mutate in (lambda x: x.update(url='https://example.test/wheel'),
                       lambda x: x['archive_info']['hashes'].update(sha256='b'*64),
                       lambda x: x.update(dir_info={'editable':True})):
            bad=copy.deepcopy(original); mutate(bad); path.write_text(json.dumps(bad))
            with self.assertRaises(self.m.RunnerError):
                self.m.verify_installed_tree(env,report,profile,artifacts)

    def test_direct_url_accepts_current_hashes_without_deprecated_hash(self):
        env,site,meta,artifacts,report,profile = self.installed_fixture()
        path=meta/'direct_url.json'; value=json.loads(path.read_text())
        del value['archive_info']['hash']; path.write_text(json.dumps(value))
        self.m.verify_installed_tree(env,report,profile,artifacts)

    def test_progress_monitor_does_not_parse_incomplete_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'environment.json').write_text('{"distributions":[')
            self.m.output_budget(root, 100)
            with self.assertRaises(self.m.RunnerError): self.m.validate_outputs(root, 100)
            (root/'bad.whl').write_text('binary')
            with self.assertRaises(self.m.RunnerError): self.m.output_budget(root, 100)

    def test_input_hashes_and_overlay_are_bound_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve(); overlay=root/'overlay'; overlay.mkdir()
            (overlay/'safe.py').write_text('pass\n')
            for name in self.m.SOURCES: (root/name).write_text('# reviewed\n')
            (root/'baseline.json').write_text('{}'); (root/'profile.json').write_text('{}')
            profile={'environment_preparation':{
                'source_files':{n:self.m.verify_file(root/n)['sha256'] for n in self.m.SOURCES},
                'baseline_sha256':self.m.verify_file(root/'baseline.json')['sha256']},
                'source':{'overlay':{'files':{'safe.py':self.m.verify_file(overlay/'safe.py')['sha256']}}}}
            args=types.SimpleNamespace(profile=root/'profile.json',baseline=root/'baseline.json',
                                       collector=root/'collect_env.py',probe=root/'probe.py',overlay=overlay)
            with mock.patch.object(self.m,'__file__',str(root/'run_environment.py')):
                self.m.verify_bound_inputs(args,profile)
                (root/'collect_env.py').write_text('# changed\n')
                with self.assertRaisesRegex(self.m.RunnerError,'source_identity_changed'):
                    self.m.verify_bound_inputs(args,profile)

    def test_supplemental_notices_must_match_before_setup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve(); (root/'notices').mkdir()
            (root/'notices/license.txt').write_text('reviewed notice\n')
            row=self.m.verify_file(root/'notices/license.txt')
            profile={'environment_preparation':{'notice_files':{'notices/license.txt':row}}}
            with mock.patch.object(self.m,'__file__',str(root/'run_environment.py')):
                self.m.verify_notices(profile)
                (root/'notices/license.txt').write_text('changed notice\n')
                with self.assertRaises(self.m.RunnerError): self.m.verify_notices(profile)

    def test_offline_installer_uses_only_pinned_wheels_without_site_initialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve(); session=mock.Mock(scratch=root)
            session.run.side_effect=lambda label,args,**kw: (0,'3.11.16\n') if label=='check_python' else 0
            receipt={'sha256':self.profile['runtime']['interpreter']['expected_executable_sha256']}
            with mock.patch.object(self.m,'safe_extract_python',return_value={}), \
                 mock.patch.object(self.m,'verify_file',return_value=receipt):
                self.m.install_environment(session,self.profile,{})
            commands={call.args[0]:call.args[1] for call in session.run.call_args_list}
            command=commands['install_offline_wheels']
            for flag in ('-I','-S','-B','--no-index','--no-deps','--no-compile','--only-binary=:all:','--ignore-installed'):
                self.assertIn(flag,command)
            self.assertEqual(len([x for x in command if str(x).endswith('.whl')]),64)
            self.assertIn('sys.addaudithook',command[command.index('-c')+1])

    def test_probe_allows_variable_absence_checks_but_no_attempted_execution(self):
        inputs={'profile':{'sha256':'a'*64},'probe':{'sha256':'b'*64}}
        result=self.good_probe(self.profile,inputs)
        result['execution']['triton_absence_checks']=7
        self.m.validate_probe(result,self.profile,inputs)
        result['execution']['triton_absence_checks']=True
        with self.assertRaises(self.m.RunnerError): self.m.validate_probe(result,self.profile,inputs)

    def test_signal_handler_enters_cleanup_path(self):
        with self.assertRaisesRegex(self.m.RunnerError,'launcher_terminated'):
            self.m.termination_handler(self.m.signal.SIGTERM,None)


if __name__ == '__main__': unittest.main()

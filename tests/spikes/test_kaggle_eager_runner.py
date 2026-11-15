"""Model-free orchestration tests; all downloads and binaries are synthetic."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/kaggle_eager_trial/run_trial.py'


def archive(path, entries):
    with tarfile.open(path, 'w:gz') as out:
        for name, value, kind in entries:
            item = tarfile.TarInfo(name)
            if kind == 'link':
                item.type = tarfile.SYMTYPE; item.linkname = value
                out.addfile(item)
            else:
                raw = value.encode(); item.size = len(raw); item.mode = 0o755
                out.addfile(item, io.BytesIO(raw))


class EagerRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('eager_runner', MODULE)
        cls.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.m)
        cls.profile = json.loads((ROOT/'docs/proposals/2026-11-07-eager-tts-trial.json').read_text())

    def test_approved_profile_and_changed_scope(self):
        self.m.validate_profile(self.profile)
        for mutate in (lambda d: d.update(owner_approved=False),
                       lambda d: d['runtime']['artifacts'].append(d['runtime']['artifacts'][0]),
                       lambda d: d['limits'].update(explicit_download_limit_bytes=7*1024**3),
                       lambda d: d['policy']['additional_gcc_components'][0].update(owner_scope_approved=False)):
            item=copy.deepcopy(self.profile);mutate(item)
            with self.assertRaises(self.m.TrialError): self.m.validate_profile(item)

    def test_local_execution_is_rejected(self):
        with self.assertRaises(self.m.TrialError): self.m.require_remote('Darwin', 'arm64', Path('/tmp'))

    def test_download_hosts_query_and_credentials(self):
        self.m.check_download_url('https://huggingface.co/a/b/resolve/hash/file', 'model')
        self.m.check_download_url('https://cas-bridge.xethub.hf.co/a?token=redacted', 'model', redirect=True)
        for url in ('http://files.pythonhosted.org/a', 'https://u:p@files.pythonhosted.org/a',
                    'https://files.pythonhosted.org.evil.test/a', 'https://127.0.0.1/a',
                    'https://files.pythonhosted.org/a?secret=private'):
            with self.assertRaises(self.m.TrialError): self.m.check_download_url(url, 'artifact')

    def test_file_hash_and_size_are_both_required(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'artifact';p.write_bytes(b'abc')
            expected={'sha256':hashlib.sha256(b'abc').hexdigest(),'bytes':3}
            self.assertTrue(self.m.verify_file(p,expected)['full_hash_verified'])
            for wrong in ({**expected,'bytes':4},{**expected,'sha256':'0'*64}):
                with self.assertRaises(self.m.TrialError): self.m.verify_file(p,wrong)

    def test_interpreter_tar_preserves_only_safe_relative_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'input.tar.gz'
            archive(p,[('python/bin/python3.11','fixture','file'),('python/bin/python3','python3.11','link')])
            self.m.safe_extract_python(p,root/'out',1024)
            self.assertEqual((root/'out/python/bin/python3').read_text(),'fixture')
            self.assertTrue((root/'out/python/bin/python3').is_symlink())

    def test_interpreter_tar_rejects_traversal_duplicates_and_expansion(self):
        cases=[[('../escape','x','file')], [('python/a','x','file'),('python/a','y','file')],
               [('python/link','../../outside','link')], [('python/a','too long','file')]]
        for entries in cases:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);p=root/'input.tar.gz';archive(p,entries)
                with self.assertRaises(self.m.TrialError): self.m.safe_extract_python(p,root/'out',4)

    def test_interpreter_unpack_obeys_live_resource_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'input.tar.gz';archive(p,[('python/a','content','file')])
            def exhausted():raise self.m.TrialError('scratch_headroom_exhausted')
            with self.assertRaises(self.m.TrialError):
                self.m.safe_extract_python(p,root/'out',1024,resource_check=exhausted)
            self.assertFalse((root/'out/python/a').exists())

    def test_environment_drops_secrets_and_preserves_driver_path(self):
        result=self.m.subprocess_environment(Path('/tmp/synthetic'),{'PATH':'/usr/bin','LD_LIBRARY_PATH':'/host/driver',
            'TOKEN':'private','PYTHONPATH':'/untrusted','LD_PRELOAD':'/untrusted.so'})
        self.assertEqual(result['LD_LIBRARY_PATH'],'/host/driver')
        for key in ('TOKEN','LD_PRELOAD'): self.assertNotIn(key,result)
        self.assertEqual(result['PYTHONPATH'],'/tmp/synthetic/network-guard')
        self.assertNotIn('/untrusted',result.values())
        self.assertEqual(result['PIP_NO_INDEX'],'1');self.assertEqual(result['UV_PYTHON_DOWNLOADS'],'never')

    def test_setup_guard_blocks_synthetic_network_without_logging_host_or_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);guard=root/'network-guard';guard.mkdir()
            (guard/'sitecustomize.py').write_text(self.m.SETUP_GUARD)
            env=self.m.subprocess_environment(root,{'PATH':os.environ.get('PATH',''),
                'TOKEN':'secret-marker','PYTHONPATH':'/untrusted'})
            # If guard registration is broken, this asserts before any socket call.
            code='''import os, sitecustomize, socket, sys
assert os.environ.get("TOKEN") is None
assert sitecustomize._audit is not None
try:
    sys.audit("socket.getaddrinfo", "private-host-marker", 443, 0, 0, 0)
except RuntimeError as error:
    assert str(error)=="setup_network_blocked"
    print("guarded")
else:
    raise AssertionError("network guard absent")
'''
            result=subprocess.run([sys.executable,'-s','-c',code],env=env,
                cwd=root,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout,'guarded\n');self.assertEqual(result.stderr,'')
            self.assertEqual((root/'network-attempts.txt').read_text(),'blocked\n')
            for p in root.rglob('*'):
                if p.is_file() and p.name!='sitecustomize.py':
                    self.assertNotIn(b'private-host-marker',p.read_bytes())
                    self.assertNotIn(b'secret-marker',p.read_bytes())

    def test_dependency_report_only_permits_exact_known_missing_pairs(self):
        valid={'status':'completed','missing':[{'package':'torch','dependency':'triton'},
            {'package':'chatterbox-tts','dependency':'gradio'}],'conflicts':[],'invalid':[]}
        self.m.validate_dependency_report(valid)
        for changed in ({**valid,'missing':[{'package':'other','dependency':'triton'}]},
                        {**valid,'conflicts':[{'package':'torch','dependency':'sympy'}]}):
            with self.assertRaises(self.m.TrialError):self.m.validate_dependency_report(changed)

    def test_collected_inventory_must_be_exact_and_native_components_match(self):
        profile=copy.deepcopy(self.profile)
        rows=[{'name':x['name'],'version':x['version'],'errors':[],'native_files':[]} for x in profile['runtime']['artifacts']]
        rows += [{'name':'pip','version':'26.3','errors':[],'native_files':[]},
                 {'name':'chatterbox-tts','version':'0.1.7','errors':[],'native_files':[]}]
        for c in profile['policy']['additional_gcc_components']:
            row=next(x for x in rows if x['name']==c['package']);row['native_files'].append({k:c[k] for k in ('path','sha256','bytes')})
        report={'status':'completed','errors':[],'excluded_present':[],'unrecorded_native_files':[],'distributions':rows}
        self.m.validate_collected(report,profile)
        bad=copy.deepcopy(report);bad['distributions'].append({'name':'triton','version':'3.2.0','errors':[],'native_files':[]})
        with self.assertRaises(self.m.TrialError):self.m.validate_collected(bad,profile)
        bad=copy.deepcopy(report);next(x for x in bad['distributions'] if x['name']=='torch')['native_files'][0]['sha256']='0'*64
        with self.assertRaises(self.m.TrialError):self.m.validate_collected(bad,profile)

    def test_output_rejects_binary_and_escaping_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'report.json').write_text('{}')
            self.assertEqual(self.m.validate_outputs(root),2)
            (root/'model.safetensors').write_bytes(b'payload')
            with self.assertRaises(self.m.TrialError):self.m.validate_outputs(root)
            (root/'model.safetensors').unlink();(root/'link.json').symlink_to('/tmp/outside')
            with self.assertRaises(self.m.TrialError):self.m.validate_outputs(root)

    def test_invalid_saved_output_is_removed_before_failure_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'output';output.mkdir()
            preserved=root/'private';preserved.write_bytes(b'preserve')
            (output/'runtime.so').write_bytes(b'executable payload')
            (output/'escape.txt').symlink_to(preserved)
            result={'status':'completed','cleanup_completed':True}
            self.m.finalize_outputs(output,result)
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['error'],'output_validation_failed')
            self.assertEqual([p.name for p in output.iterdir()],['run.json'])
            self.assertEqual(preserved.read_bytes(),b'preserve')

    def test_interpreter_executable_hash_checked_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'fixture.tar.gz'
            archive(p,[('python/bin/python3.11','not an executable','file')])
            item={'url':'https://github.com/astral-sh/python-build-standalone/releases/download/pin/python.tar.gz',
                  'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                  'version':'3.11.16','executable_relpath':'python/bin/python3.11',
                  'expected_executable_sha256':'0'*64}
            class SyntheticSession:
                scratch=root
                def remaining(inner):return 100
                def space(inner):pass
                def fetch(inner,item,target,kind):
                    target.write_bytes(p.read_bytes());return self.m.verify_file(target,item)
                def run(inner,*args,**kwargs):self.fail('interpreter ran before its hash matched')
            with self.assertRaises(self.m.TrialError):
                self.m.bootstrap(SyntheticSession(),self.profile,item,root,{})

    def test_probe_failure_prevents_model_download(self):
        class FailedProbe:
            def run(inner,*args,**kwargs):raise self.m.TrialError('probe_failed')
            def fetch(inner,*args,**kwargs):self.fail('model downloaded before passing probe')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaises(self.m.TrialError):
                self.m.qualify_model(FailedProbe(),Path('/python'),Path('/worker.py'),Path('/profile.json'),
                    Path('/manifest.json'),root,root/'model',self.profile,{})

    def test_unsuccessful_probe_report_prevents_model_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            class FailedProbeReport:
                def run(inner,*args,**kwargs):(root/'probe.json').write_text('{"status":"failed"}')
                def fetch(inner,*args,**kwargs):self.fail('download occurred after failed probe report')
            with self.assertRaises(self.m.TrialError):
                self.m.qualify_model(FailedProbeReport(),Path('/python'),Path('/worker.py'),Path('/profile.json'),
                    Path('/manifest.json'),root,root/'model',self.profile,{})


if __name__=='__main__': unittest.main()

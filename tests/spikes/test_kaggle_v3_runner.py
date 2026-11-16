"""Model-free orchestration tests for the D-96 V3 trial; all downloads and binaries are synthetic."""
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
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'scripts/spikes/kaggle_v3_trial'
MODULE = BASE / 'run_trial.py'
RUNTIME_PROFILE = ROOT / 'docs/proposals/2026-11-07-eager-tts-trial.json'
TURKISH = '3bbaae835ba086d154f65d23a2dea029cfe21606ab97b32b3c4dfb7f8ab511f9'
SITE = 'lib/python3.11/site-packages/'
TARGET = 'chatterbox/models/tokenizers/tokenizer.py'
WAVS = ['en_line_000.wav', 'en_line_001.wav', 'en_line_002.wav',
        'tr_line_000.wav', 'tr_line_001.wav', 'tr_line_002.wav']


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


def synthetic_wav(path, rate=24000):
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate); out.writeframes(b'\x01\x00'*8)


def git_blob(raw):
    return hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()


class Response(io.BytesIO):
    url = 'https://huggingface.co/synthetic/resolve/pin/file'
    def __enter__(self): return self
    def __exit__(self, *args): return False


class V3RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('v3_runner', MODULE)
        cls.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.m)
        cls.base = json.loads(RUNTIME_PROFILE.read_text())
        cls.base_sha = hashlib.sha256(RUNTIME_PROFILE.read_bytes()).hexdigest()
        cls.profile = json.loads((ROOT/'docs/proposals/2026-11-15-v3-offline-trial.json').read_text())
        cls.profile['fixture']['turkish']['text_set_sha256'] = TURKISH
        cls.overlay = cls.profile['runtime']['tokenizer_overlay']

    def code(self, call, *args):
        with self.assertRaises(self.m.TrialError) as caught: call(*args)
        return str(caught.exception)

    # --- approved scope -------------------------------------------------
    def test_approved_profile_and_changed_scope(self):
        self.m.validate_profile(self.profile, self.base, self.base_sha)
        cases = [(lambda p,b: p.update(owner_approved=False), 'd96_approval_required'),
                 (lambda p,b: p.update(owner_decision='D-95'), 'd96_approval_required'),
                 (lambda p,b: b.update(owner_approved=False), 'd95_runtime_profile_required'),
                 (lambda p,b: b['runtime']['artifacts'].append(b['runtime']['artifacts'][0]), 'runtime_inventory_invalid'),
                 (lambda p,b: p['limits'].update(explicit_download_limit_bytes=6*1024**3), 'trial_limits_changed'),
                 (lambda p,b: p['limits'].update(explicit_download_limit_bytes=9*1024**3), 'trial_limits_changed'),
                 (lambda p,b: p['limits'].update(outer_session_seconds=1800), 'trial_limits_changed'),
                 (lambda p,b: p['limits'].update(model_bytes=1), 'trial_limits_changed'),
                 (lambda p,b: p['limits'].update(known_unique_artifact_and_model_bytes=1), 'download_accounting_invalid'),
                 (lambda p,b: b['policy']['additional_gcc_components'][0].update(owner_scope_approved=False), 'gcc_scope_unapproved'),
                 (lambda p,b: p['policy'].update(new_runtime_components=['triton']), 'runtime_scope_changed'),
                 (lambda p,b: p['runtime'].update(artifact_bytes=1), 'runtime_reuse_mismatch'),
                 (lambda p,b: p['runtime']['chatterbox_source'].update(sha256='0'*64), 'runtime_reuse_mismatch'),
                 (lambda p,b: p['model'].update(revision='a'*40), 'model_scope_changed'),
                 (lambda p,b: p['model'].update(loader='from_pretrained'), 'model_scope_changed'),
                 (lambda p,b: p['model']['files'].pop(0), 'model_scope_changed'),
                 (lambda p,b: p['runtime']['tokenizer_overlay'].update(languages=['tr']), 'overlay_scope_changed'),
                 (lambda p,b: p['runtime']['tokenizer_overlay'].update(overlay_sha256='short'), 'overlay_scope_changed'),
                 (lambda p,b: p['fixture']['turkish'].update(text_set_sha256=None), 'turkish_fixture_unpinned'),
                 (lambda p,b: p['fixture']['turkish'].update(text_set_sha256='0'*64), 'fixture_identity_mismatch'),
                 (lambda p,b: p['fixture']['english'].update(measured_seeds=[1,2,3]), 'fixture_identity_mismatch'),
                 (lambda p,b: p['fixture'].update(watermark_baseline=1.0), 'fixture_identity_mismatch'),
                 (lambda p,b: p['fixture'].update(voice='cloned'), 'fixture_identity_mismatch'),
                 (lambda p,b: p.pop('model'), 'profile_invalid')]
        for mutate, expected in cases:
            profile=copy.deepcopy(self.profile);base=copy.deepcopy(self.base);mutate(profile,base)
            self.assertEqual(self.code(self.m.validate_profile,profile,base,self.base_sha),expected)
        self.assertEqual(self.code(self.m.validate_profile,self.profile,self.base,'0'*64),
                         'runtime_profile_identity_mismatch')

    def test_unpinned_repository_profile_is_refused_until_the_hash_is_pinned(self):
        profile=copy.deepcopy(self.profile);profile['fixture']['turkish']['text_set_sha256']=None
        self.assertEqual(self.code(self.m.validate_profile,profile,self.base,self.base_sha),'turkish_fixture_unpinned')
        self.assertEqual(self.m.FIXTURE_SHA256,{'en':self.profile['fixture']['english']['text_set_sha256'],'tr':TURKISH})

    def test_local_execution_is_rejected(self):
        with self.assertRaises(self.m.TrialError): self.m.require_remote('Darwin', 'arm64', Path('/tmp'))

    def test_download_hosts_query_and_credentials(self):
        self.m.check_download_url('https://huggingface.co/a/b/resolve/hash/file', 'model')
        self.m.check_download_url('https://cas-bridge.xethub.hf.co/a?token=redacted', 'model', redirect=True)
        for url in ('http://files.pythonhosted.org/a', 'https://u:p@files.pythonhosted.org/a',
                    'https://files.pythonhosted.org.evil.test/a', 'https://127.0.0.1/a',
                    'https://files.pythonhosted.org/a?secret=private'):
            with self.assertRaises(self.m.TrialError): self.m.check_download_url(url, 'artifact')

    # --- model identity gates -------------------------------------------
    def test_model_items_are_exactly_the_five_pinned_files(self):
        items=self.m.model_items(self.profile)
        self.assertEqual([x['filename'] for x in items],['conds.pt','grapheme_mtl_merged_expanded_v1.json',
            's3gen.pt','t3_mtl23ls_v3.safetensors','ve.pt'])
        self.assertEqual(sum(x['bytes'] for x in items),3207031761)
        prefix='https://huggingface.co/ResembleAI/chatterbox/resolve/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18/'
        for item in items:
            self.assertEqual(item['url'],prefix+item['filename'])
        blob=[x for x in items if 'git_blob_sha1' in x]
        self.assertEqual([x['filename'] for x in blob],['grapheme_mtl_merged_expanded_v1.json'])
        self.assertNotIn('sha256',blob[0])
        self.assertEqual(blob[0]['git_blob_sha1'],'d27fb3f2fd38ca39b7bbfbf83a13b3c617e551df')
        self.assertTrue(all('sha256' in x and 'git_blob_sha1' not in x for x in items if x not in blob))
        for name in ('Cangjie5_TC.json','s3gen_v3.safetensors','s3gen_v3.pt','t3_mtl23ls_v2.safetensors'):
            profile=copy.deepcopy(self.profile)
            profile['model']['files'].append({'path':name,'bytes':1,'git_blob_sha1':'a'*40,'upstream_lfs_sha256':'b'*64})
            self.assertEqual(self.code(self.m.model_items,profile),'model_scope_changed')
        for mutate in (lambda f: f[0].update(upstream_lfs_sha256=None),   # LFS file may not use the weaker gate
                       lambda f: f[1].update(git_blob_sha1='z'*40),
                       lambda f: f[1].update(upstream_lfs_sha256='c'*64),
                       lambda f: f[2].update(bytes=0), lambda f: f[3].update(upstream_lfs_sha256='wrong')):
            profile=copy.deepcopy(self.profile);mutate(profile['model']['files'])
            with self.assertRaises(self.m.TrialError): self.m.model_items(profile)

    def test_file_hash_and_size_are_both_required(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'artifact';p.write_bytes(b'abc')
            expected={'sha256':hashlib.sha256(b'abc').hexdigest(),'bytes':3}
            self.assertTrue(self.m.verify_file(p,expected)['full_hash_verified'])
            for wrong in ({**expected,'bytes':4},{**expected,'sha256':'0'*64}):
                with self.assertRaises(self.m.TrialError): self.m.verify_file(p,wrong)

    def test_git_blob_identity_requires_size_and_sha1_and_records_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            raw=b'{"synthetic":"vocabulary"}';p=Path(directory)/'vocab.json';p.write_bytes(raw)
            self.assertEqual(git_blob(b'hello\n'),'ce013625030ba8dba906f756967f9e9ca394464a')
            expected={'git_blob_sha1':git_blob(raw),'bytes':len(raw)}
            receipt=self.m.verify_file(p,expected)
            self.assertEqual(receipt['sha256'],hashlib.sha256(raw).hexdigest())
            self.assertIs(receipt['git_blob_sha1_verified'],True)
            self.assertIs(receipt['full_hash_verified'],False)
            self.assertIs(receipt['sha256_recorded_not_pinned'],True)
            for wrong in ({**expected,'bytes':len(raw)+1},{**expected,'git_blob_sha1':hashlib.sha1(raw).hexdigest()}):
                self.assertEqual(self.code(self.m.verify_file,p,wrong),'artifact_identity_mismatch')

    def session(self, root):
        with mock.patch.object(self.m.shutil,'disk_usage',return_value=mock.Mock(free=64*1024**3)):
            session=self.m.Session(root,self.m.time.monotonic()+60)
        session.space=lambda:None
        return session

    def fetch(self, session, item, target, payload, kind='model'):
        opener=mock.Mock();opener.open.return_value=Response(payload)
        with mock.patch.object(self.m,'build_opener',return_value=opener):
            return session.fetch(item,target,kind)

    def test_fetch_git_blob_and_lfs_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session=self.session(root);raw=b'synthetic vocabulary bytes'
            url='https://huggingface.co/synthetic/resolve/pin/file'
            item={'url':url,'bytes':len(raw),'git_blob_sha1':git_blob(raw)}
            receipt=self.fetch(session,item,root/'vocab.json',raw)
            self.assertEqual(receipt['sha256'],hashlib.sha256(raw).hexdigest())
            self.assertIs(receipt['git_blob_sha1_verified'],True);self.assertIs(receipt['full_hash_verified'],False)
            self.assertEqual(session.downloaded_bytes,len(raw))
            bad={**item,'git_blob_sha1':'0'*40}
            with self.assertRaises(self.m.TrialError) as caught:self.fetch(session,bad,root/'bad.json',raw)
            self.assertEqual(str(caught.exception),'download_identity_mismatch')
            self.assertFalse((root/'bad.json').exists())
            lfs={'url':url,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            self.assertIs(self.fetch(session,lfs,root/'weights.pt',raw)['full_hash_verified'],True)
            with self.assertRaises(self.m.TrialError):self.fetch(session,{**lfs,'sha256':'0'*64},root/'w2.pt',raw)
            # The weaker git-blob gate is never available to runtime artifacts.
            artifact={'url':'https://files.pythonhosted.org/packages/x.whl','bytes':len(raw),'git_blob_sha1':git_blob(raw)}
            with self.assertRaises((self.m.TrialError,KeyError)):self.fetch(session,artifact,root/'x.whl',raw,'artifact')
            self.assertFalse((root/'x.whl').exists())

    def test_aggregate_download_cap_is_eight_gib_and_enforced(self):
        self.assertEqual(self.m.MAX_DOWNLOAD,8589934592)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session=self.session(root);raw=b'x'*64
            item={'url':'https://huggingface.co/synthetic/resolve/pin/file','bytes':64,'sha256':hashlib.sha256(raw).hexdigest()}
            session.downloaded_bytes=self.m.MAX_DOWNLOAD-63
            with self.assertRaises(self.m.TrialError) as caught:self.fetch(session,item,root/'over',raw)
            self.assertEqual(str(caught.exception),'download_budget_exceeded')
            self.assertFalse((root/'over').exists())
            session.downloaded_bytes=self.m.MAX_DOWNLOAD-64
            self.fetch(session,item,root/'exact',raw)
            self.assertEqual(session.downloaded_bytes,self.m.MAX_DOWNLOAD)

    def test_planned_download_accounting(self):
        interpreter=json.loads((ROOT/'scripts/spikes/kaggle_eager_trial/interpreter.json').read_text())
        planned=self.m.planned_download_bytes(self.profile,self.base,interpreter)
        # 93 artifacts + pip + Chatterbox source + interpreter + five model files (setuptools is fetched once).
        self.assertEqual(planned,3030480462+1950951+1432683+30778779+3207031761)
        self.assertLessEqual(planned,8*1024**3)
        # The profile's reasoning for 8 GiB reserves the whole 512 MiB interpreter sub-budget on top of known bytes.
        known=self.profile['limits']['known_unique_artifact_and_model_bytes']
        self.assertEqual(known,6260874094)
        self.assertGreater(known+512*1024**2,6*1024**3)
        self.assertLessEqual(known+512*1024**2,8*1024**3)
        big=dict(interpreter,bytes=513*1024**2)
        self.assertEqual(self.code(self.m.planned_download_bytes,self.profile,self.base,big),'interpreter_scope_invalid')
        profile=copy.deepcopy(self.profile);profile['model']['files'][2]['bytes']=2*1024**3
        profile['model']['files'][3]['bytes']=2*1024**3;profile['model']['files'][4]['bytes']=2*1024**3
        with mock.patch.object(self.m,'MODEL_BYTES',sum(x['bytes'] for x in profile['model']['files'])):
            self.assertEqual(self.code(self.m.planned_download_bytes,profile,self.base,interpreter),
                             'download_plan_exceeds_limit')

    # --- interpreter / environment (unchanged from D-95) ------------------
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
            'TOKEN':'private','HF_TOKEN':'private','PYTHONPATH':'/untrusted','LD_PRELOAD':'/untrusted.so'})
        self.assertEqual(result['LD_LIBRARY_PATH'],'/host/driver')
        for key in ('TOKEN','HF_TOKEN','LD_PRELOAD'): self.assertNotIn(key,result)
        self.assertEqual(result['PYTHONPATH'],'/tmp/synthetic/network-guard')
        self.assertNotIn('/untrusted',result.values())
        self.assertEqual(result['PIP_NO_INDEX'],'1');self.assertEqual(result['UV_PYTHON_DOWNLOADS'],'never')
        self.assertEqual(result['HF_HUB_OFFLINE'],'1');self.assertEqual(result['CUDA_VISIBLE_DEVICES'],'0')

    def test_setup_guard_blocks_synthetic_network_without_logging_host_or_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);guard=root/'network-guard';guard.mkdir()
            (guard/'sitecustomize.py').write_text(self.m.SETUP_GUARD)
            env=self.m.subprocess_environment(root,{'PATH':os.environ.get('PATH',''),
                'TOKEN':'secret-marker','PYTHONPATH':'/untrusted'})
            env['PYTHONDONTWRITEBYTECODE']='1'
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

    def report(self):
        rows=[{'name':x['name'],'version':x['version'],'errors':[],'native_files':[],'metadata_sha256':'a'*64,
               'record':{'sha256':'b'*64,'entries':[{'path':SITE+x['name']+'/__init__.py','status':'verified',
                                                     'sha256':'c'*64,'bytes':1}]}}
              for x in self.base['runtime']['artifacts']]
        rows += [{'name':'pip','version':'26.3','errors':[],'native_files':[],'metadata_sha256':'a'*64,
                  'record':{'sha256':'b'*64,'entries':[]}},
                 {'name':'chatterbox-tts','version':'0.1.7','errors':[],'native_files':[],'metadata_sha256':'a'*64,
                  'record':{'sha256':'d'*64,'entries':[
                      {'path':SITE+TARGET,'status':'verified','bytes':10202,'record_algorithm':'sha256',
                       'record_digest':'upstream','sha256':self.overlay['required_installed_sha256_before_replacement']},
                      {'path':SITE+'chatterbox/mtl_tts.py','status':'verified','sha256':'e'*64,'bytes':11721},
                      {'path':SITE+'chatterbox/__pycache__/mtl_tts.cpython-311.pyc','status':'missing_generated'}]}}]
        for c in self.base['policy']['additional_gcc_components']:
            row=next(x for x in rows if x['name']==c['package']);row['native_files'].append({k:c[k] for k in ('path','sha256','bytes')})
        return {'status':'completed','errors':[],'excluded_present':[],'unrecorded_native_files':[],'distributions':rows}

    def test_collected_inventory_must_be_exact_and_native_components_match(self):
        report=self.report()
        self.m.validate_collected(report,self.base)
        bad=copy.deepcopy(report);bad['distributions'].append({'name':'triton','version':'3.2.0','errors':[],'native_files':[]})
        with self.assertRaises(self.m.TrialError):self.m.validate_collected(bad,self.base)
        bad=copy.deepcopy(report);next(x for x in bad['distributions'] if x['name']=='torch')['native_files'][0]['sha256']='0'*64
        with self.assertRaises(self.m.TrialError):self.m.validate_collected(bad,self.base)

    # --- tokenizer overlay ------------------------------------------------
    def overlay_fixture(self, root):
        upstream=b'upstream tokenizer fixture\n';patched='# overlay fixture\n';notice=b'MIT License fixture\n'
        site=root/'site';(site/'chatterbox/models/tokenizers').mkdir(parents=True)
        (site/TARGET).write_bytes(upstream)
        (root/'tokenizer_overlay.py').write_text(patched);(root/'LICENSE').write_bytes(notice)
        spec={'installed_target':TARGET,'languages':['tr','en'],
              'required_installed_sha256_before_replacement':hashlib.sha256(upstream).hexdigest(),
              'overlay_sha256':hashlib.sha256(patched.encode()).hexdigest()}
        output=root/'output';output.mkdir()
        return site,spec,output,hashlib.sha256(notice).hexdigest()

    def test_overlay_replaces_only_the_verified_upstream_file_and_keeps_the_notice(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);site,spec,output,notice=self.overlay_fixture(root)
            with mock.patch.object(self.m,'LICENSE_SHA256',notice):
                receipt=self.m.apply_overlay(site,root/'tokenizer_overlay.py',root/'LICENSE',spec,output)
            self.assertEqual((site/TARGET).read_text(),'# overlay fixture\n')
            self.assertEqual(receipt['installed_sha256_before_replacement'],spec['required_installed_sha256_before_replacement'])
            self.assertEqual(receipt['installed_sha256_after_replacement'],spec['overlay_sha256'])
            self.assertEqual(receipt['license_sha256'],notice)
            self.assertEqual(receipt['license'],'MIT');self.assertIs(receipt['modified_upstream_file'],True)
            self.assertIs(receipt['redistributed'],False)
            self.assertEqual((output/'tokenizer-overlay/chatterbox-LICENSE.txt').read_bytes(),b'MIT License fixture\n')
            self.assertEqual(json.loads((output/'tokenizer-overlay/receipt.json').read_text()),receipt)
            self.assertEqual(sorted(p.name for p in (output/'tokenizer-overlay').iterdir()),
                             ['chatterbox-LICENSE.txt','receipt.json'])
            self.m.validate_outputs(output)

    def test_overlay_refuses_unexpected_installed_or_embedded_bytes(self):
        def attempt(prepare,expected,license_hash=None):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);site,spec,output,notice=self.overlay_fixture(root)
                before=(site/TARGET).read_bytes();prepare(root,site,spec)
                current=(site/TARGET).read_bytes() if (site/TARGET).is_file() else None
                with mock.patch.object(self.m,'LICENSE_SHA256',license_hash or notice):
                    self.assertEqual(self.code(self.m.apply_overlay,site,root/'tokenizer_overlay.py',root/'LICENSE',spec,output),expected)
                self.assertFalse((output/'tokenizer-overlay').exists())
                if current is not None:self.assertEqual((site/TARGET).read_bytes(),current)
                return before
        attempt(lambda r,s,p:(s/TARGET).write_text('already changed'),'overlay_upstream_hash_mismatch')
        attempt(lambda r,s,p:(r/'tokenizer_overlay.py').write_text('different overlay'),'overlay_source_identity_mismatch')
        attempt(lambda r,s,p:None,'overlay_source_identity_mismatch',license_hash='0'*64)
        attempt(lambda r,s,p:p.update(installed_target='chatterbox/mtl_tts.py'),'overlay_scope_changed')
        attempt(lambda r,s,p:(s/TARGET).unlink(),'overlay_target_rejected')
        def link(r,s,p):
            (r/'elsewhere.py').write_bytes((s/TARGET).read_bytes());(s/TARGET).unlink();(s/TARGET).symlink_to(r/'elsewhere.py')
        attempt(link,'overlay_target_rejected')
        def bytecode(r,s,p):
            cache=(s/TARGET).parent/'__pycache__';cache.mkdir();(cache/'tokenizer.cpython-311.pyc').write_bytes(b'stale')
        attempt(bytecode,'overlay_stale_bytecode')

    def audited(self):
        before=self.report();after=copy.deepcopy(before)
        dist=next(x for x in after['distributions'] if x['name']=='chatterbox-tts')
        dist['errors']=['record_hash_mismatch','record_size_mismatch']
        dist['record']['entries'][0].update(status='mismatch',sha256=self.overlay['overlay_sha256'],bytes=11000)
        after.update(status='failed',errors=['record_hash_mismatch','record_size_mismatch'])
        return before,after

    def test_record_audit_expects_exactly_the_one_deliberate_difference(self):
        before,after=self.audited()
        summary=self.m.validate_overlay_audit(before,after,self.overlay)
        self.assertEqual(summary['changed_record_paths'],[SITE+TARGET])
        self.assertEqual(summary['distribution'],'chatterbox-tts')
        self.assertEqual(summary['sha256_before'],self.overlay['required_installed_sha256_before_replacement'])
        self.assertEqual(summary['sha256_after'],self.overlay['overlay_sha256'])
        self.assertEqual(summary['record_entries_compared'],96)
        self.assertEqual(summary['unexpected_differences'],0)
        # Same-size overlay would report only the hash error; that is still the one difference.
        only_hash=copy.deepcopy(after);only_hash['errors']=['record_hash_mismatch']
        next(x for x in only_hash['distributions'] if x['name']=='chatterbox-tts')['errors']=['record_hash_mismatch']
        self.m.validate_overlay_audit(before,only_hash,self.overlay)

    def test_record_audit_allows_a_path_recorded_by_several_distributions(self):
        # Run 1 regression: twelve NVIDIA wheels each record nvidia/__init__.py; that is not a difference.
        def shared(report):
            row={'path':SITE+'nvidia/__init__.py','status':'verified','sha256':'e'*64,'bytes':0}
            for name in ('torch','chatterbox-tts'):
                next(x for x in report['distributions'] if x['name']==name)['record']['entries'].append(dict(row))
        before,after=self.audited();shared(before);shared(after)
        summary=self.m.validate_overlay_audit(before,after,self.overlay)
        self.assertEqual(summary['changed_record_paths'],[SITE+TARGET])
        self.assertEqual(summary['record_entries_compared'],98)
        # A shared path still counts per distribution: changing it in one of them fails.
        next(x for x in after['distributions'] if x['name']=='torch')['record']['entries'][-1].update(sha256='f'*64)
        self.assertEqual(self.code(self.m.validate_overlay_audit,before,after,self.overlay),
                         'overlay_audit_unexpected_difference')
        # The same distribution listing one path twice is still rejected.
        before,after=self.audited()
        for report in (before,after):
            entries=next(x for x in report['distributions'] if x['name']=='torch')['record']['entries']
            entries.append(dict(entries[0]))
        self.assertEqual(self.code(self.m.validate_overlay_audit,before,after,self.overlay),
                         'overlay_audit_unexpected_difference')

    def test_audit_difference_is_reported_for_diagnosis_and_never_raises(self):
        # Run 1 returned no second-audit evidence; the difference summary is written before validation.
        before,after=self.audited()
        found=self.m.overlay_audit_difference(before,after)
        self.assertEqual(found['changed_row_count'],1)
        self.assertEqual(found['changed_rows'][0]['path'],SITE+TARGET)
        self.assertEqual(found['changed_rows'][0]['distribution'],'chatterbox-tts')
        self.assertEqual(found['changed_rows'][0]['before']['status'],'verified')
        self.assertEqual(found['changed_rows'][0]['after']['sha256'],self.overlay['overlay_sha256'])
        self.assertEqual(found['after_status'],'failed')
        self.assertEqual(found['after_errors'],['record_hash_mismatch','record_size_mismatch'])
        self.assertEqual(found['distribution_errors'],{'chatterbox-tts':['record_hash_mismatch','record_size_mismatch']})
        self.assertEqual(found['changed_distributions'],[])
        self.assertIsNone(found['problem'])
        json.dumps(found)
        # Many differences are counted in full but listed only up to the cap.
        for dist in after['distributions']:
            for row in dist['record']['entries']:row['sha256']='f'*64
        found=self.m.overlay_audit_difference(before,after)
        self.assertEqual(found['changed_row_count'],96)
        self.assertEqual(len(found['changed_rows']),50)
        # Malformed or duplicate input is described, not raised.
        for broken in ({}, {'distributions':[{'name':'x'}]}, None):
            self.assertIsInstance(self.m.overlay_audit_difference(before,broken)['problem'],str)
        twice=copy.deepcopy(before);entries=twice['distributions'][0]['record']['entries'];entries.append(dict(entries[0]))
        self.assertEqual(self.m.overlay_audit_difference(before,twice)['problem'],'duplicate_row_or_distribution')

    def test_record_audit_fails_on_any_other_difference(self):
        def chatterbox(report):return next(x for x in report['distributions'] if x['name']=='chatterbox-tts')
        def torch(report):return next(x for x in report['distributions'] if x['name']=='torch')
        cases=[lambda b,a: chatterbox(a)['record']['entries'][1].update(status='mismatch',sha256='f'*64),
               lambda b,a: torch(a)['record']['entries'][0].update(sha256='f'*64),
               lambda b,a: torch(a).update(errors=['record_hash_mismatch']),
               lambda b,a: torch(a)['native_files'][0].update(sha256='0'*64),
               lambda b,a: torch(a).update(metadata_sha256='0'*64),
               lambda b,a: chatterbox(a)['record'].update(sha256='0'*64),      # RECORD itself must stay untouched
               lambda b,a: chatterbox(a)['record']['entries'].append({'path':SITE+'chatterbox/new.py','status':'verified','sha256':'a'*64,'bytes':1}),
               lambda b,a: chatterbox(a)['record']['entries'].pop(),
               lambda b,a: chatterbox(a)['record']['entries'][0].update(sha256='0'*64),
               lambda b,a: chatterbox(a)['record']['entries'][0].update(status='verified'),
               lambda b,a: chatterbox(b)['record']['entries'][0].update(sha256='0'*64),
               lambda b,a: a.update(errors=a['errors']+['record_file_missing']),
               lambda b,a: chatterbox(a).update(errors=['record_file_missing','record_hash_mismatch']),
               lambda b,a: a.update(unrecorded_native_files=[{'path':'x.so','sha256':'0'*64,'bytes':1}]),
               lambda b,a: a.update(excluded_present=['gradio']),
               lambda b,a: a['distributions'].pop(0),
               lambda b,a: a['distributions'][0].update(version='0.0.0')]
        for number,mutate in enumerate(cases):
            before,after=self.audited();mutate(before,after)
            self.assertEqual(self.code(self.m.validate_overlay_audit,before,after,self.overlay),
                             'overlay_audit_unexpected_difference',number)
        before,_=self.audited()   # an audit that sees no difference means the overlay was not applied
        self.assertEqual(self.code(self.m.validate_overlay_audit,before,copy.deepcopy(before),self.overlay),
                         'overlay_audit_unexpected_difference')

    # --- returned outputs -------------------------------------------------
    def test_output_rejects_binary_and_escaping_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'report.json').write_text('{}')
            self.assertEqual(self.m.validate_outputs(root),2)
            (root/'model.safetensors').write_bytes(b'payload')
            with self.assertRaises(self.m.TrialError):self.m.validate_outputs(root)
            (root/'model.safetensors').unlink();(root/'link.json').symlink_to('/tmp/outside')
            with self.assertRaises(self.m.TrialError):self.m.validate_outputs(root)

    def test_exactly_six_labelled_language_wavs(self):
        self.assertEqual(sorted(self.m.WAV_NAMES),WAVS)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in WAVS:synthetic_wav(root/name)
            self.m.validate_outputs(root);self.m.require_wav_set(root)
            (root/WAVS[-1]).unlink()
            self.m.validate_outputs(root)     # partial sets are structurally valid on failure paths...
            self.assertEqual(self.code(self.m.require_wav_set,root),'wav_set_mismatch')   # ...but never a pass
            for extra in ('line_000.wav','tr_line_003.wav','warmup.wav','en_line_000.py','voice.pt'):
                synthetic_wav(root/extra)
                self.assertEqual(self.code(self.m.validate_outputs,root),'output_format_rejected')
                (root/extra).unlink()
            synthetic_wav(root/WAVS[-1],rate=16000)
            self.assertEqual(self.code(self.m.validate_outputs,root),'wav_format_rejected')
            synthetic_wav(root/WAVS[-1]);(root/'nested').mkdir();synthetic_wav(root/'nested'/WAVS[0])
            self.assertEqual(self.code(self.m.validate_outputs,root),'output_format_rejected')

    def test_output_cap_is_thirty_two_mib(self):
        self.assertEqual(self.m.MAX_OUTPUT,33554432)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'a.txt').write_text('x'*20)
            self.assertEqual(self.code(self.m.validate_outputs,root,19),'output_budget_exceeded')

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
                self.m.bootstrap(SyntheticSession(),self.base,item,root,{})

    # --- probe → download → inference ordering ------------------------------
    def qualify(self, session, root, result=None):
        return self.m.qualify_model(session,Path('/python'),Path('/worker.py'),Path('/profile.json'),
            Path('/runtime-profile.json'),Path('/manifest.json'),root,root/'model',self.profile,
            {} if result is None else result)

    def test_probe_failure_prevents_model_download(self):
        class FailedProbe:
            def run(inner,*args,**kwargs):raise self.m.TrialError('probe_failed')
            def fetch(inner,*args,**kwargs):self.fail('model downloaded before passing probe')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(self.m.TrialError):self.qualify(FailedProbe(),Path(directory))

    def test_unsuccessful_or_incomplete_probe_report_prevents_model_download(self):
        good={'status':'completed','tokenizer_overlay':{'converter_references':[],'overlay_active':True},'t3_selector_file':'t3_mtl23ls_v3.safetensors'}
        for report in ({'status':'failed'},{'status':'completed'},
                       {**good,'tokenizer_overlay':{'converter_references':['ChineseCangjieConverter'],'overlay_active':True}},
                       {**good,'tokenizer_overlay':{'converter_references':[],'overlay_active':False}},
                       {**good,'t3_selector_file':'t3_mtl23ls_v2.safetensors'}):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                class FailedProbeReport:
                    def run(inner,*args,**kwargs):(root/'probe.json').write_text(json.dumps(report))
                    def fetch(inner,*args,**kwargs):self.fail('download occurred after failed probe report')
                self.assertEqual(self.code(self.qualify,FailedProbeReport(),root),'model_free_probe_rejected')

    def passing_session(self, root, worker_report=None, wavs=WAVS, vocab_sha='9'*64):
        events=[]
        report={'status':'completed','loaded_t3_file':'t3_mtl23ls_v3.safetensors',
                'model_files':{'grapheme_mtl_merged_expanded_v1.json':{'sha256':'9'*64}},
                'guarded_calls':{'hub_calls':0,'cangjie_calls':0,'pkuseg_imports':0}}
        report.update(worker_report or {})
        class Passing:
            def run(inner,label,args,**kwargs):
                events.append(('run',label,list(args)))
                if label=='model_free_probe':
                    (root/'probe.json').write_text(json.dumps({'status':'completed','t3_selector_file':'t3_mtl23ls_v3.safetensors',
                        'tokenizer_overlay':{'converter_references':[],'overlay_active':True}}))
                else:
                    (root/'worker.json').write_text(json.dumps(report))
                    for name in wavs:synthetic_wav(root/name)
            def fetch(inner,item,target,kind):
                events.append(('fetch',item['filename'],kind))
                target.write_bytes(b'x')
                return {'sha256':vocab_sha,'bytes':item['bytes'],'full_hash_verified':'sha256' in item}
        return Passing(),events

    def test_passing_probe_then_five_files_then_one_offline_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session,events=self.passing_session(root);result={}
            self.qualify(session,root,result)
            self.assertEqual([e[:2] for e in events],[('run','model_free_probe'),('fetch','conds.pt'),
                ('fetch','grapheme_mtl_merged_expanded_v1.json'),('fetch','s3gen.pt'),
                ('fetch','t3_mtl23ls_v3.safetensors'),('fetch','ve.pt'),('run','v3_inference')])
            self.assertTrue(all(e[2]=='model' for e in events if e[0]=='fetch'))
            probe,infer=events[0][2],events[-1][2]
            self.assertEqual(probe[probe.index('--mode')+1],'probe');self.assertNotIn('--model-dir',probe)
            self.assertEqual(infer[infer.index('--mode')+1],'infer')
            self.assertEqual(infer[infer.index('--model-dir')+1],str(root/'model'))
            self.assertEqual(infer[infer.index('--runtime-profile')+1],'/runtime-profile.json')
            self.assertIs(result['model_free_probe_passed'],True);self.assertIs(result['model_downloaded'],True)
            self.assertIs(result['inference_passed'],True)
            self.assertEqual(len(result['model_files']),5)
            for key in ('model_free_probe_s','model_fetch_s','inference_stage_s'):
                self.assertIsInstance(result['timing'][key],float)
            self.assertEqual(sorted(p.name for p in (root/'model').iterdir()),sorted(self.m.MODEL_FILES))

    def test_inference_report_must_prove_v3_and_six_wavs(self):
        cases=[(dict(worker_report={'status':'failed'}),'v3_inference_rejected'),
               (dict(worker_report={'loaded_t3_file':'t3_mtl23ls_v2.safetensors'}),'model_selector_mismatch'),
               (dict(worker_report={'loaded_t3_file':None}),'model_selector_mismatch'),
               (dict(worker_report={'guarded_calls':{'hub_calls':1,'cangjie_calls':0,'pkuseg_imports':0}}),'guarded_call_reported'),
               (dict(worker_report={'guarded_calls':None}),'guarded_call_reported'),
               (dict(vocab_sha='8'*64),'model_identity_inconsistent'),
               (dict(wavs=WAVS[:5]),'wav_set_mismatch'),(dict(wavs=WAVS[:3]),'wav_set_mismatch')]
        for options,expected in cases:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);session,_=self.passing_session(root,**options);result={}
                self.assertEqual(self.code(self.qualify,session,root,result),expected)
                self.assertFalse(result.get('inference_passed',False))

    def test_coordinator_holds_no_fixture_text_and_no_ml_imports(self):
        source=MODULE.read_text()
        for marker in ('morning train','blue folder','drawing after lunch','warm up','Bugün','Işıklar','Öğleden'):
            self.assertNotIn(marker,source)
        for line in source.splitlines():
            self.assertNotRegex(line,r'^\s*(import|from)\s+(torch|chatterbox|perth|numpy|safetensors|transformers|huggingface_hub)\b')
        self.assertNotIn('kaggle_eager',source)


if __name__=='__main__': unittest.main()

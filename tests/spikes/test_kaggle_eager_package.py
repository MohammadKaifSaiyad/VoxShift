import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/kaggle_eager_trial/package_run.py'


class EagerPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('eager_package', MODULE)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def sources(self):
        base = ROOT / 'scripts/spikes/kaggle_eager_trial'
        return {'run_trial.py': 'raise SystemExit(0)\n', 'worker.py': 'pass\n',
                'collect_env.py': 'pass\n',
                'profile.json': (ROOT/'docs/proposals/2026-11-07-eager-tts-trial.json').read_text(),
                'interpreter.json': (base/'interpreter.json').read_text(),
                'source-manifest.json': json.dumps({f'fixture_{n}.py': 'a'*64 for n in range(50)}),
                'supplemental-notices.json': json.dumps({'schema_version':1,'files':[
                    {'filename':'fixture.txt','sha256':hashlib.sha256(b'Notice\n').hexdigest(),
                     'bytes':7,'text':'Notice\n','source_url':'https://github.com/example/repo/blob/pin/LICENSE'}]})}

    def rejected(self, sources, owner='testowner'):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'submission'
            with self.assertRaises((ValueError, SyntaxError)):
                self.m.prepare(target, owner, sources)
            self.assertFalse(target.exists())

    def test_private_metadata_and_identity_receipt(self):
        sources = self.sources()
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'submission'
            receipt = self.m.prepare(target, 'testowner', sources)
            metadata = json.loads((target/'kernel-metadata.json').read_text())
            self.assertEqual(metadata['id'], 'testowner/voxshift-eager-trial')
            for key in ('is_private', 'enable_gpu', 'enable_internet'):
                self.assertIs(metadata[key], True)
            self.assertIs(metadata['enable_tpu'], False)
            for key in ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources'):
                self.assertEqual(metadata[key], [])
            code = (target/'run.py').read_bytes()
            self.assertEqual(receipt['source_sha256'], hashlib.sha256(code).hexdigest())
            self.assertEqual(receipt['modules'], {n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()})
            tree = ast.parse(code)
            embedded = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id=='SOURCES' for t in n.targets))
            self.assertEqual(embedded, sources)
            text = code.decode()
            self.assertIn('timeout=1150', text)
            self.assertIn('os.killpg', text)
            for option in ('--profile', '--interpreter', '--collector', '--worker', '--source-manifest', '--supplemental-notices'):
                self.assertIn(option, text)
            self.assertEqual(json.loads((target/'source-receipt.json').read_text()), receipt)

    def test_false_or_missing_owner_scope_rejected(self):
        changes = [('owner_approved', False), ('owner_decision', 'D-94')]
        for key,value in changes:
            sources=self.sources(); p=json.loads(sources['profile.json']);p[key]=value
            sources['profile.json']=json.dumps(p); self.rejected(sources)
        sources=self.sources();p=json.loads(sources['profile.json'])
        p['policy']['additional_gcc_components'][0]['owner_scope_approved']=False
        sources['profile.json']=json.dumps(p);self.rejected(sources)
        sources=self.sources();p=json.loads(sources['profile.json']);p['policy']['triton_omission_approved']=False
        sources['profile.json']=json.dumps(p);self.rejected(sources)

    def test_expanded_limits_rejected(self):
        for key,value in [('outer_session_seconds',1201),('visible_gpu_count',2),
                          ('explicit_download_limit_bytes',7*1024**3),('private',False),
                          ('gpu','Tesla P100'),('local_model_download_or_execution',True)]:
            sources=self.sources();p=json.loads(sources['profile.json']);p['limits'][key]=value
            sources['profile.json']=json.dumps(p);self.rejected(sources)

    def test_duplicate_and_excluded_runtime_rejected(self):
        for badname in ('triton','pykakasi','gradio','spacy-pkuseg','setuptools'):
            sources=self.sources();p=json.loads(sources['profile.json']);p['runtime']['artifacts'][1]['name']=badname
            sources['profile.json']=json.dumps(p);self.rejected(sources)

    def test_model_identity_hash_and_path_rejected(self):
        for change in ('revision','hash','path'):
            sources=self.sources();p=json.loads(sources['profile.json'])
            if change=='revision':p['model']['revision']='a'*40
            elif change=='hash':next(iter(p['model']['files'].values()))['sha256']='wrong'
            else:p['model']['files']['../outside']=p['model']['files'].pop(next(iter(p['model']['files'])))
            sources['profile.json']=json.dumps(p);self.rejected(sources)

    def test_interpreter_pin_and_bounds_rejected(self):
        for key,value in [('version','3.12.0'),('sha256','invalid'),('bytes',513*1024**2),
                          ('executable_relpath','../python'),('url','http://example.com/python.tar.gz')]:
            sources=self.sources();p=json.loads(sources['interpreter.json']);p[key]=value
            sources['interpreter.json']=json.dumps(p);self.rejected(sources)

    def test_source_inventory_paths_and_hashes_rejected(self):
        for name,digest in [('../outside.py','a'*64),('/outside.py','a'*64),('fixture.py','invalid')]:
            sources=self.sources();p=json.loads(sources['source-manifest.json']);p.pop('fixture_0.py');p[name]=digest
            sources['source-manifest.json']=json.dumps(p);self.rejected(sources)

    def test_source_name_size_syntax_and_owner_rejected(self):
        s=self.sources();s['../outside.py']='pass';self.rejected(s)
        s=self.sources();s['worker.py']='x'*(512*1024);self.rejected(s)
        s=self.sources();s['worker.py']='def :';self.rejected(s)
        self.rejected(self.sources(),'../owner')

    def test_supplemental_notice_identity_paths_and_duplicates_rejected(self):
        for field,value in [('filename','../outside.txt'),('sha256','0'*64),('bytes',8)]:
            s=self.sources();d=json.loads(s['supplemental-notices.json']);d['files'][0][field]=value
            s['supplemental-notices.json']=json.dumps(d);self.rejected(s)
        s=self.sources();d=json.loads(s['supplemental-notices.json']);d['files']*=2
        s['supplemental-notices.json']=json.dumps(d);self.rejected(s)

    def test_existing_submission_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'submission';target.mkdir();p=target/'keep';p.write_text('original')
            with self.assertRaises(FileExistsError): self.m.prepare(target,'testowner',self.sources())
            self.assertEqual(p.read_text(),'original')


if __name__=='__main__': unittest.main()

"""Packaging tests for the D-98 long-form V3 timing trial; temp dirs only, nothing is submitted."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'scripts/spikes/kaggle_v3_longform'
MODULE = BASE / 'package_run.py'
FIXTURE = BASE / 'fixture_en.txt'
TEXT_SET = '339a43a868baf7302594a9f129f62e0b80610576095482a6e21d2babd0fc3a73'


class V3PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('v3_package', MODULE)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)
        cls.loaded = cls.m.load_sources()

    def sources(self):
        """The loaded sources with a profile copy marked approved (independent of when D-98 is recorded)."""
        sources = dict(self.loaded)
        profile = json.loads(sources['profile.json'])
        profile.update(owner_approved=True, owner_decision='D-98',
                       status='owner-approved-awaiting-runner-and-runtime-qualification')
        profile.pop('open_question', None)
        sources['profile.json'] = json.dumps(profile)
        return sources

    def change(self, name, mutate):
        sources = self.sources(); data = json.loads(sources[name]); mutate(data)
        sources[name] = json.dumps(data); return sources

    def rejected(self, sources, owner='testowner', code=None):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'submission'
            with self.assertRaises((ValueError, SyntaxError)) as caught:
                self.m.prepare(target, owner, sources)
            self.assertFalse(target.exists())
        if code:
            self.assertEqual(str(caught.exception), code)

    def test_private_metadata_and_identity_receipt(self):
        sources = self.sources()
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'submission'
            receipt = self.m.prepare(target, 'testowner', sources)
            metadata = json.loads((target/'kernel-metadata.json').read_text())
            self.assertEqual(metadata['id'], 'testowner/voxshift-v3-longform')
            self.assertEqual(metadata['title'], 'voxshift-v3-longform')
            for key in ('is_private', 'enable_gpu', 'enable_internet'):
                self.assertIs(metadata[key], True)
            self.assertIs(metadata['enable_tpu'], False)
            for key in ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources'):
                self.assertEqual(metadata[key], [])
            code = (target/'run.py').read_bytes()
            self.assertEqual(receipt['decision'], 'D-98')
            self.assertEqual(receipt['notebook'], 'testowner/voxshift-v3-longform')
            self.assertEqual(receipt['source_sha256'], hashlib.sha256(code).hexdigest())
            self.assertEqual(receipt['modules'], {n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()})
            tree = ast.parse(code)
            embedded = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id=='SOURCES' for t in n.targets))
            self.assertEqual(embedded, sources)
            text = code.decode()
            self.assertIn('timeout=1150', text)
            self.assertIn('os.killpg', text)
            launcher = text.replace(repr(sources), '')
            self.assertIn("Path('/kaggle/working/voxshift-v3-longform')", launcher)
            self.assertIn("'kind':'voxshift-v3-longform-launcher', 'decision':'D-98'", launcher)
            for stale in ('voxshift-v3-trial', 'D-96', 'D-97'):
                self.assertNotIn(stale, launcher)
            # Sources must reach scratch as the hashed UTF-8 bytes.
            self.assertIn("write_bytes(source.encode('utf-8'))", text)
            # The fixture is embedded as its own reviewed text source, byte-identical to the repository file,
            # and handed to the coordinator; no Python source carries its text.
            self.assertEqual(embedded['fixture_en.txt'].encode('utf-8'), FIXTURE.read_bytes())
            self.assertIn("'--fixture', str(root/'fixture_en.txt')", launcher)
            for line in embedded['fixture_en.txt'].split('\n')[:-1]:
                if len(line.split()) >= 4:
                    self.assertNotIn(line, launcher)
                    for name in ('run_trial.py', 'worker.py', 'collect_env.py', 'tokenizer_overlay.py'):
                        self.assertNotIn(line, embedded[name])
            self.assertNotIn('eager', text.replace(repr(sources), ''))
            self.assertNotIn('kaggle kernels', text.replace(repr(sources), ''))
            for option in ('--profile', '--runtime-profile', '--interpreter', '--collector', '--worker',
                           '--source-manifest', '--supplemental-notices', '--overlay', '--overlay-license', '--fixture'):
                self.assertIn(option, text)
            self.assertEqual(json.loads((target/'source-receipt.json').read_text()), receipt)
            self.assertEqual(sorted(p.name for p in target.iterdir()),
                             ['kernel-metadata.json', 'run.py', 'source-receipt.json'])

    def test_launcher_receipt_is_bounded_within_the_reserved_output_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'submission'
            self.m.prepare(target,'testowner',self.sources())
            tree=ast.parse((target/'run.py').read_text())
            functions=[node for node in tree.body if isinstance(node,ast.FunctionDef)
                       and node.name=='write_launcher_receipt']
            self.assertEqual(len(functions),1)
            namespace={'json':json}
            exec(compile(ast.Module(body=functions,type_ignores=[]),'launcher-helper','exec'),namespace)
            output=Path(directory)/'output';output.mkdir()
            write=namespace['write_launcher_receipt']
            record={'returncode':0,'source_scratch_removed':True,'modules':{'worker.py':'a'*64}}
            write(output,record)
            self.assertEqual(json.loads((output/'launcher.json').read_text()),record)
            self.assertLessEqual((output/'launcher.json').stat().st_size,8192)
            (output/'launcher.json').unlink()
            with self.assertRaisesRegex(RuntimeError,'launcher_receipt_budget'):
                write(output,{'oversized':'x'*8192})
            self.assertFalse((output/'launcher.json').exists())

    def test_source_set_is_the_reviewed_eleven(self):
        self.assertEqual(set(self.loaded), {'run_trial.py', 'worker.py', 'collect_env.py', 'profile.json',
            'runtime-profile.json', 'interpreter.json', 'source-manifest.json', 'supplemental-notices.json',
            'tokenizer_overlay.py', 'chatterbox-LICENSE.txt', 'fixture_en.txt'})
        self.assertLessEqual(sum(len(v.encode()) for v in self.loaded.values()), 512*1024)
        self.assertEqual(self.m.PROFILE, 'docs/proposals/2026-11-16-v3-longform-timing.json')
        self.assertEqual(self.loaded['profile.json'].encode(), (ROOT/self.m.PROFILE).read_bytes())
        for name in ('run_trial.py', 'worker.py'):
            self.assertEqual(self.loaded[name].encode(), (BASE/name).read_bytes())

    def test_fixture_source_identity_is_verified_at_package_time(self):
        text = self.loaded['fixture_en.txt']
        lines = text.split('\n')[:-1]
        self.assertEqual(len(lines), 80)
        self.assertEqual(hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest(), TEXT_SET)
        self.assertEqual(self.m.FIXTURE_SHA256, TEXT_SET)
        self.assertEqual(ROOT/self.m.FIXTURE_PATH, FIXTURE)
        first, rest = text.split('\n', 1)
        for changed in (text + 'extra\n', rest, rest + first + '\n', text.upper(), text.replace('\n', '\r\n'),
                        text + '\n', text.replace('\n', ' \n', 1), ''):
            sources = self.sources(); sources['fixture_en.txt'] = changed
            self.rejected(sources, code='fixture_identity_mismatch')
        # A profile that vouches for different text does not help: the pinned set hash must agree too.
        changed = text + 'extra\n'
        def vouch(p, evidence=False):
            p['fixture']['english_longform'].update(lines=81,
                text_set_sha256=hashlib.sha256('\n'.join(changed.split('\n')[:-1]).encode()).hexdigest())
            if evidence:
                p['evidence_inputs'][-1].update(sha256=hashlib.sha256(changed.encode()).hexdigest())
        sources = self.change('profile.json', vouch); sources['fixture_en.txt'] = changed
        self.rejected(sources, code='fixture_identity_mismatch')
        sources = self.change('profile.json', lambda p: vouch(p, True)); sources['fixture_en.txt'] = changed
        self.rejected(sources, code='evidence_identity_mismatch')       # the repository file is the reference
        # The profile's evidence list pins the file bytes as well as the set hash.
        self.rejected(self.change('profile.json', lambda p: p['evidence_inputs'][-1].update(sha256='0'*64)),
                      code='evidence_identity_mismatch')
        self.rejected(self.change('profile.json', lambda p: p['evidence_inputs'].pop()),
                      code='evidence_identity_mismatch')

    def test_reused_d95_evidence_is_byte_identical(self):
        eager = ROOT/'scripts/spikes/kaggle_eager_trial'
        originals = {'interpreter.json': eager/'interpreter.json',
                     'source-manifest.json': eager/'source-manifest.json',
                     'supplemental-notices.json': eager/'supplemental-notices.json',
                     'collect_env.py': ROOT/'scripts/spikes/kaggle_env_audit/collect_env.py',
                     'runtime-profile.json': ROOT/'docs/proposals/2026-11-07-eager-tts-trial.json'}
        for name, path in originals.items():
            self.assertEqual(self.loaded[name].encode(), path.read_bytes(), name)
            self.assertEqual(self.m.REUSED_SHA256[name], hashlib.sha256(path.read_bytes()).hexdigest(), name)
        receipt = json.loads((eager/'submissions/run1/source-receipt.json').read_text())['modules'] \
            if (eager/'submissions/run1/source-receipt.json').exists() else None
        if receipt:
            for name in ('interpreter.json', 'source-manifest.json', 'supplemental-notices.json', 'collect_env.py'):
                self.assertEqual(self.m.REUSED_SHA256[name], receipt[name])
            self.assertEqual(self.m.REUSED_SHA256['runtime-profile.json'], receipt['profile.json'])
        for name in originals:
            sources = self.sources(); sources[name] += '\n'
            self.rejected(sources, code='reused_evidence_changed')

    def test_overlay_matches_generator_and_profile(self):
        overlay, notice = self.m.generate_overlay()
        profile = json.loads(self.loaded['profile.json'])
        self.assertEqual(self.loaded['tokenizer_overlay.py'], overlay)
        self.assertEqual(hashlib.sha256(overlay.encode()).hexdigest(),
                         profile['runtime']['tokenizer_overlay']['overlay_sha256'])
        self.assertEqual(self.loaded['chatterbox-LICENSE.txt'], notice)
        self.assertIn('MIT License', notice)
        self.assertIn('MODIFIED copy', overlay)
        sources = self.sources(); sources['tokenizer_overlay.py'] += '# reviewed elsewhere\n'
        self.rejected(sources, code='overlay_identity_mismatch')
        # A profile that vouches for different bytes does not help: the generator must agree too.
        changed = sources['tokenizer_overlay.py']
        sources = self.change('profile.json', lambda p: p['runtime']['tokenizer_overlay'].update(
            overlay_sha256=hashlib.sha256(changed.encode()).hexdigest()))
        sources['tokenizer_overlay.py'] = changed
        self.rejected(sources, code='overlay_identity_mismatch')
        self.rejected(self.change('profile.json', lambda p: p['runtime']['tokenizer_overlay'].update(
            overlay_sha256='0'*64)), code='overlay_identity_mismatch')
        self.rejected(self.change('profile.json', lambda p: p['runtime']['tokenizer_overlay'].update(
            required_installed_sha256_before_replacement='0'*64)), code='overlay_identity_mismatch')
        sources = self.sources(); sources['chatterbox-LICENSE.txt'] += 'extra\n'
        self.rejected(sources, code='overlay_license_mismatch')

    def test_approval_gates(self):
        code = 'd98_approval_required'
        self.rejected(self.change('profile.json', lambda p: p.update(owner_approved=False)), code=code)
        self.rejected(self.change('profile.json', lambda p: p.update(owner_approved='true')), code=code)
        self.rejected(self.change('profile.json', lambda p: p.update(owner_decision='D-96')), code=code)
        self.rejected(self.change('profile.json', lambda p: p.update(owner_decision='D-97')), code=code)
        self.rejected(self.change('profile.json', lambda p: p.update(owner_decision='D-95')), code=code)
        self.rejected(self.change('profile.json', lambda p: p.pop('owner_decision')), code=code)
        # The proposal exactly as drafted (unapproved, Q-53 open) cannot be packaged.
        def draft(p):
            p.update(owner_approved=False, status='proposed-awaiting-owner-decision', open_question='Q-53')
            p.pop('owner_decision')
        self.rejected(self.change('profile.json', draft), code=code)
        self.rejected(self.change('profile.json', lambda p: p['policy'].update(new_runtime_components=['triton'])))
        # The D-96/D-97 profile is not accepted in its place.
        sources = self.sources()
        sources['profile.json'] = (ROOT/'docs/proposals/2026-11-15-v3-offline-trial.json').read_text()
        self.rejected(sources, code=code)

    def test_fixture_scope_must_match_the_approved_profile(self):
        code = 'fixture_identity_mismatch'
        for mutate in (lambda p: p['fixture']['english_longform'].update(text_set_sha256='0'*64),
                       lambda p: p['fixture']['english_longform'].update(text_set_sha256=None),
                       lambda p: p['fixture']['english_longform'].update(lines=79),
                       lambda p: p['fixture']['english_longform'].update(path='scripts/other.txt'),
                       lambda p: p['fixture']['english_longform'].update(seed_rule='seed = 1001 + index'),
                       lambda p: p['fixture'].pop('english_longform'),
                       lambda p: p['fixture'].update(language='tr'),
                       lambda p: p['fixture'].update(generation_deadline_seconds=1000),
                       lambda p: p['fixture'].update(generation_deadline_seconds=700.0),
                       lambda p: p['fixture'].update(returned_wav_line_indices=list(range(80))),
                       lambda p: p['fixture'].update(returned_wav_line_indices=[0, 13, 26, 39, 52, 65]),
                       lambda p: p['fixture'].update(warmup_seed=3000),
                       lambda p: p['fixture'].update(cloning=True),
                       lambda p: p['fixture'].update(voice='reference.wav'),
                       lambda p: p['fixture'].update(watermark_baseline=[1.0]*80)):
            self.rejected(self.change('profile.json', mutate), code=code)

    def test_expanded_limits_rejected(self):
        for key,value in [('outer_session_seconds',1201),('visible_gpu_count',2),
                          ('explicit_download_limit_bytes',9*1024**3),('explicit_download_limit_bytes',6*1024**3),
                          ('private',False),('gpu','Tesla P100'),('local_model_download_or_execution',True),
                          ('maximum_returned_bytes',64*1024**2),('interpreter_download_limit_bytes',1024**3),
                          ('model_bytes',3207031762),('driver_installation',True),
                          ('maximum_returned_wavs',8),('maximum_returned_wavs',80),('maximum_returned_wavs',7.0)]:
            self.rejected(self.change('profile.json', lambda p: p['limits'].update({key:value})),
                          code='trial_limits_changed')

    def test_model_identity_files_and_hashes_rejected(self):
        def add(name):
            def mutate(p):
                p['model']['files'].append({'path':name,'bytes':1,'git_blob_sha1':'a'*40,'upstream_lfs_sha256':'b'*64})
            return mutate
        cases = [lambda p: p['model'].update(revision='a'*40),
                 lambda p: p['model'].update(model_id='ResembleAI/chatterbox-nano'),
                 lambda p: p['model'].update(loader='ChatterboxMultilingualTTS.from_local(path, device="cuda")'),
                 add('Cangjie5_TC.json'), add('s3gen_v3.safetensors'), add('t3_mtl23ls_v2.safetensors'),
                 lambda p: p['model']['files'].pop(),
                 lambda p: p['model']['files'][0].update(upstream_lfs_sha256='wrong'),
                 lambda p: p['model']['files'][0].update(upstream_lfs_sha256=None),
                 lambda p: p['model']['files'][1].update(git_blob_sha1='wrong'),
                 lambda p: p['model']['files'][1].update(upstream_lfs_sha256='c'*64),
                 lambda p: p['model']['files'][3].update(bytes=2143989929),
                 lambda p: p['model']['files'][3].update(path='../t3_mtl23ls_v3.safetensors')]
        for mutate in cases:
            self.rejected(self.change('profile.json', mutate))

    def test_runtime_reuse_must_match_the_d95_profile(self):
        for mutate in (lambda p: p['runtime'].update(artifact_bytes=1),
                       lambda p: p['runtime'].update(python_version='3.12.0'),
                       lambda p: p['runtime']['chatterbox_source'].update(revision='a'*40),
                       lambda p: p['runtime']['excluded_distributions'].remove('triton'),
                       lambda p: p['evidence_inputs'][0].update(sha256='0'*64),
                       lambda p: p['runtime']['tokenizer_overlay'].update(languages=['tr','en','zh']),
                       lambda p: p['runtime']['tokenizer_overlay'].update(installed_target='chatterbox/mtl_tts.py')):
            self.rejected(self.change('profile.json', mutate))

    def test_source_name_size_syntax_and_owner_rejected(self):
        s=self.sources();s['../outside.py']='pass';self.rejected(s)
        s=self.sources();s.pop('tokenizer_overlay.py');self.rejected(s)
        s=self.sources();s['worker.py']='x'*(512*1024);self.rejected(s)
        s=self.sources();s['worker.py']='def :';self.rejected(s)
        self.rejected(self.sources(),'../owner')

    def test_existing_submission_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'submission';target.mkdir();p=target/'keep';p.write_text('original')
            with self.assertRaises(FileExistsError): self.m.prepare(target,'testowner',self.sources())
            self.assertEqual(p.read_text(),'original')


if __name__=='__main__': unittest.main()

#!/usr/bin/env python3
"""D-98 fixed-artifact private Chatterbox Multilingual V3 long-form timing trial (English, built-in voice).

Adapted from the passing D-97 V3 coordinator (kaggle_v3_trial); no ML imports in this coordinator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import wave

GIB = 1024**3
MAX_DOWNLOAD = 8*GIB          # D-96: aggregate, including the unchanged 512 MiB interpreter sub-budget
MAX_INTERPRETER = 512*1024**2
MAX_OUTPUT = 32*1024**2
MIN_FREE = 2*GIB
TIMEOUT = 1120
EXCLUDED = {'triton', 'pykakasi', 'gradio', 'spacy-pkuseg'}
KNOWN_MISSING = {('torch', 'triton'), ('chatterbox-tts', 'pykakasi'),
                 ('chatterbox-tts', 'gradio'), ('chatterbox-tts', 'spacy-pkuseg')}
RUNTIME_PROFILE_PATH = 'docs/proposals/2026-11-07-eager-tts-trial.json'
SOURCE_REVISION = '5de7a54aa4e5e2baadb0182dde554908b48b85c2'
MODEL_ID = 'ResembleAI/chatterbox'
MODEL_REVISION = '5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18'
MODEL_BYTES = 3207031761
LOADER = 'ChatterboxMultilingualTTS.from_local(path, device="cuda", t3_model="v3")'
T3_FILE = 't3_mtl23ls_v3.safetensors'
VOCAB_FILE = 'grapheme_mtl_merged_expanded_v1.json'
MODEL_FILES = frozenset(('conds.pt', VOCAB_FILE, 's3gen.pt', T3_FILE, 've.pt'))
OVERLAY_TARGET = 'chatterbox/models/tokenizers/tokenizer.py'
SITE_PACKAGES = 'lib/python3.11/site-packages'
# MIT LICENSE of the pinned Chatterbox source (v3_overlay.PINNED_SHA256['LICENSE']); checked again at packaging.
LICENSE_SHA256 = '4248e910a928849fe5815a0f9236e17fa07768d95b9193212752c464b93d6caa'
# Hashes and numbers only; the fixture text is a separate reviewed source read by the worker, never logged or returned.
FIXTURE_PATH = 'scripts/spikes/kaggle_v3_longform/fixture_en.txt'
FIXTURE_SHA256 = '339a43a868baf7302594a9f129f62e0b80610576095482a6e21d2babd0fc3a73'
FIXTURE_LINES = 80
SEED_BASE = 3000
SEED_RULE = 'seed = 3000 + zero-based line index'
GENERATION_DEADLINE_S = 700
RETURNED_WAV_INDICES = (0, 13, 26, 39, 52, 65, 79)
LABEL = 'AI-generated TTS test'
WAV_NAMES = frozenset(f'en_line_{index:03}.wav' for index in RETURNED_WAV_INDICES)


class TrialError(Exception):
    """Only fixed codes are emitted; no child output or exception text."""


def normalize_name(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def write_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    if len(raw) > 28*1024**2:
        raise TrialError('json_budget_exceeded')
    path.write_bytes(raw)


def require_remote(system, machine, working):
    if system != 'Linux' or machine != 'x86_64' or working != Path('/kaggle/working') or not working.is_dir():
        raise TrialError('kaggle_linux_x86_64_required')


def check_download_url(url, kind, redirect=False):
    try:
        p = urlsplit(url)
        host = p.hostname or ''
        hosts = {'artifact': {'files.pythonhosted.org'}, 'source': {'codeload.github.com'},
                 'interpreter': {'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com'},
                 'model': {'huggingface.co'}}[kind]
        allowed = host in hosts or (kind == 'model' and redirect and
                   (host.endswith('.hf.co') or host in {'cdn-lfs.huggingface.co', 'cdn-lfs-us-1.huggingface.co'}))
        if (not allowed or p.scheme != 'https' or p.port not in (None,443) or p.username or p.password
                or p.fragment or (p.query and not redirect)):
            raise ValueError
    except (ValueError, KeyError):
        raise TrialError('download_origin_rejected') from None
    return url


class CheckedRedirect(HTTPRedirectHandler):
    def __init__(self, kind): self.kind = kind
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_download_url(newurl, self.kind, redirect=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _git_blob(size):
    """git blob SHA-1 = sha1(b"blob <len>\\0" + data)."""
    return hashlib.sha1(b'blob %d\0' % size)


def _blob_receipt(actual, size):
    # The non-LFS vocabulary has no upstream SHA256: size and git blob SHA-1 are the gate, SHA256 is recorded.
    return {'sha256':actual, 'bytes':size, 'full_hash_verified':False, 'git_blob_sha1_verified':True,
            'sha256_recorded_not_pinned':True}


def verify_file(path, expected=None):
    blob = expected is not None and 'sha256' not in expected
    digest = hashlib.sha256(); size = 0
    other = _git_blob(path.stat().st_size) if blob else None
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2), b''):
            size += len(block)
            if size > 2*GIB: raise TrialError('artifact_size_exceeded')
            digest.update(block)
            if other: other.update(block)
    actual = digest.hexdigest()
    if blob:
        if other.hexdigest() != expected['git_blob_sha1'] or size != expected['bytes']:
            raise TrialError('artifact_identity_mismatch')
        return _blob_receipt(actual, size)
    if expected is not None and (actual != expected['sha256'] or size != expected['bytes']):
        raise TrialError('artifact_identity_mismatch')
    return {'sha256':actual, 'bytes':size, 'full_hash_verified':expected is not None}


def _identity(item, blob=False):
    key, pattern = ('git_blob_sha1', r'[a-f0-9]{40}') if blob else ('sha256', r'[a-f0-9]{64}')
    if (not isinstance(item[key], str) or not re.fullmatch(pattern, item[key]) or type(item['bytes']) is not int
            or not 0 < item['bytes'] <= 2*GIB):
        raise TrialError('profile_artifact_invalid')


def model_items(profile):
    """Exactly the five pinned V3 files. LFS files: full SHA256; the one non-LFS vocabulary: size + git blob SHA-1."""
    model = profile['model']; rows = []
    for item in model['files']:
        name = item['path']
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise TrialError('model_filename_invalid')
        row = {'filename':name, 'bytes':item['bytes'],
               'url':f"https://huggingface.co/{model['model_id']}/resolve/{model['revision']}/{name}"}
        if item['upstream_lfs_sha256'] is None:
            if name != VOCAB_FILE: raise TrialError('model_identity_invalid')
            row['git_blob_sha1'] = item['git_blob_sha1']
        else:
            if name == VOCAB_FILE: raise TrialError('model_identity_invalid')
            row['sha256'] = item['upstream_lfs_sha256']
        _identity(row, blob='sha256' not in row); check_download_url(row['url'], 'model')
        rows.append(row)
    if len(rows) != 5 or {r['filename'] for r in rows} != MODEL_FILES:
        raise TrialError('model_scope_changed')     # never Cangjie5_TC.json, s3gen_v3.* or another T3 file
    return rows


def planned_download_bytes(profile, base, interpreter):
    """Every explicit download of this run, each file once; must fit the 8 GiB aggregate cap."""
    if type(interpreter['bytes']) is not int or not 0 < interpreter['bytes'] <= MAX_INTERPRETER:
        raise TrialError('interpreter_scope_invalid')
    runtime = base['runtime']; boot = {r['name']:r for r in runtime['bootstrap_artifacts']}
    files = {r['filename']:r['bytes'] for r in runtime['artifacts']}
    files.update({boot[name]['filename']:boot[name]['bytes'] for name in ('pip', 'setuptools')})
    total = (sum(files.values()) + runtime['chatterbox_source']['bytes'] + interpreter['bytes']
             + sum(r['bytes'] for r in model_items(profile)))
    if total > MAX_DOWNLOAD:
        raise TrialError('download_plan_exceeds_limit')
    return total


def fixture_file_sha256(profile):
    """The fixture source's file hash, from the profile's evidence list (exactly one entry for its path)."""
    found = [x['sha256'] for x in profile['evidence_inputs'] if x['path'] == FIXTURE_PATH]
    if len(found) != 1 or not isinstance(found[0], str) or not re.fullmatch(r'[a-f0-9]{64}', found[0]):
        raise TrialError('fixture_identity_mismatch')
    return found[0]


def _validate_scope(profile, base, base_sha256):
    """D-98 additions: approval, runtime reuse by hash, model, overlay and fixture pins."""
    if profile['owner_approved'] is not True or profile.get('owner_decision') != 'D-98':
        raise TrialError('d98_approval_required')
    if base['owner_approved'] is not True or base['owner_decision'] != 'D-95':
        raise TrialError('d95_runtime_profile_required')
    evidence = profile['evidence_inputs'][0]
    if evidence['path'] != RUNTIME_PROFILE_PATH or evidence['sha256'] != base_sha256:
        raise TrialError('runtime_profile_identity_mismatch')
    if profile['policy']['new_runtime_components'] != []:
        raise TrialError('runtime_scope_changed')
    own = profile['runtime']; runtime = base['runtime']
    if (own['artifact_count'] != 93 or own['artifact_bytes'] != runtime['artifact_bytes']
            or own['python_version'] != '3.11.16' or runtime['python_version'] != '3.11.16'
            or own['chatterbox_source'] != runtime['chatterbox_source']
            or own['omitted_artifact'] != runtime['omitted_artifact']
            or set(own['excluded_distributions']) != EXCLUDED
            or set(runtime['excluded_distributions']) != EXCLUDED):
        raise TrialError('runtime_reuse_mismatch')
    model = profile['model']
    if (model['model_id'] != MODEL_ID or model['revision'] != MODEL_REVISION or model['loader'] != LOADER
            or len(model['files']) != 5 or {x['path'] for x in model['files']} != MODEL_FILES
            or model['model_bytes'] != MODEL_BYTES):
        raise TrialError('model_scope_changed')
    if sum(r['bytes'] for r in model_items(profile)) != MODEL_BYTES:
        raise TrialError('model_scope_changed')
    overlay = own['tokenizer_overlay']
    if (overlay['installed_target'] != OVERLAY_TARGET or overlay['languages'] != ['tr', 'en']
            or any(not isinstance(overlay[k], str) or not re.fullmatch(r'[a-f0-9]{64}', overlay[k])
                   for k in ('required_installed_sha256_before_replacement', 'overlay_sha256'))
            or overlay['required_installed_sha256_before_replacement'] == overlay['overlay_sha256']):
        raise TrialError('overlay_scope_changed')
    fixture = profile['fixture']; pinned = fixture['english_longform']
    if (fixture['voice'] != 'built-in conds.pt' or fixture['cloning'] is not False
            or fixture['external_media'] is not False or fixture['warmup_seed'] != 1000
            or fixture['labels'] != [LABEL] or fixture.get('watermark_baseline') is not None
            or fixture['language'] != 'en' or pinned['path'] != FIXTURE_PATH
            or pinned['lines'] != FIXTURE_LINES or pinned['seed_rule'] != SEED_RULE
            or pinned['text_set_sha256'] != FIXTURE_SHA256
            or type(fixture['generation_deadline_seconds']) is not int
            or fixture['generation_deadline_seconds'] != GENERATION_DEADLINE_S
            or fixture['returned_wav_line_indices'] != list(RETURNED_WAV_INDICES)):
        raise TrialError('fixture_identity_mismatch')
    fixture_file_sha256(profile)
    limits = profile['limits']
    names = {r['name'] for r in runtime['artifacts']}
    known = (runtime['artifact_bytes'] + runtime['chatterbox_source']['bytes'] + MODEL_BYTES
             + sum(r['bytes'] for r in runtime['bootstrap_artifacts'] if r['name'] not in names))
    if (limits['model_bytes'] != MODEL_BYTES or limits['cuda_visible_devices'] != '0'
            or type(limits['maximum_returned_wavs']) is not int
            or limits['maximum_returned_wavs'] != len(RETURNED_WAV_INDICES)):
        raise TrialError('trial_limits_changed')
    if limits['known_unique_artifact_and_model_bytes'] != known or known > MAX_DOWNLOAD - MAX_INTERPRETER:
        raise TrialError('download_accounting_invalid')


def validate_profile(profile, base, base_sha256):
    """profile: the D-98 long-form profile. base: the D-95 profile whose runtime it reuses unchanged, by SHA256."""
    try:
        _validate_scope(profile, base, base_sha256)
        runtime = base['runtime']; rows = runtime['artifacts']; limits = profile['limits']
        names = [r['name'] for r in rows]
        if len(rows) != 93 or len(set(names)) != 93 or set(names)&EXCLUDED:
            raise TrialError('runtime_inventory_invalid')
        if (sum(r['kind']=='wheel' for r in rows) != 92
                or [r['name'] for r in rows if r['kind'] != 'wheel'] != ['antlr4-python3-runtime']):
            raise TrialError('runtime_build_scope_invalid')
        for row in rows + runtime['bootstrap_artifacts']:
            _identity(row); check_download_url(row['url'],'artifact')
            if not re.fullmatch(r'[A-Za-z0-9_.+-]+',row['filename']):
                raise TrialError('artifact_filename_invalid')
        if sum(r['bytes'] for r in rows) != runtime['artifact_bytes']:
            raise TrialError('runtime_byte_total_invalid')
        if (limits['explicit_download_limit_bytes'] != MAX_DOWNLOAD or limits['outer_session_seconds'] != 1200
                or limits['visible_gpu_count'] != 1 or limits['gpu'] != 'Tesla T4'
                or limits['private'] is not True or limits['personal_use_only'] is not True
                or limits['local_model_download_or_execution'] is not False
                or limits['driver_installation'] is not False
                or limits['minimum_initial_free_scratch_bytes'] != 16*GIB
                or limits['minimum_remaining_free_scratch_bytes'] != MIN_FREE
                or limits['maximum_returned_bytes'] != MAX_OUTPUT
                or limits['interpreter_download_limit_bytes'] != MAX_INTERPRETER):
            raise TrialError('trial_limits_changed')
        # D-98 re-extends D-95's four GCC components and Triton omission unchanged; they stay in the D-95 profile.
        components = base['policy']['additional_gcc_components']
        if len(components) != 4 or any(c['owner_scope_approved'] is not True for c in components):
            raise TrialError('gcc_scope_unapproved')
        if base['policy']['triton_omission_approved'] is not True:
            raise TrialError('triton_omission_unapproved')
        actual = {r['name']:r for r in rows}
        for component in components:
            _identity(component)
            if component['artifact_sha256'] != actual[component['package']]['sha256']:
                raise TrialError('gcc_artifact_changed')
        source=runtime['chatterbox_source'];_identity(source);check_download_url(source['url'],'source')
        if source['revision'] != SOURCE_REVISION:
            raise TrialError('source_revision_changed')
    except (KeyError, TypeError, ValueError):
        raise TrialError('profile_invalid') from None


def _archive_path(name):
    if (not name or name.startswith('/') or '\\' in name or len(name)>4096
            or any(ord(x)<32 for x in name)):
        raise TrialError('interpreter_archive_path_invalid')
    parts=PurePosixPath(name).parts
    if '..' in parts or not parts: raise TrialError('interpreter_archive_path_invalid')
    return Path(*parts)


def safe_extract_python(path, destination, max_bytes=GIB, resource_check=None):
    """Extract a pinned TAR without traversals, devices or escaping links."""
    destination.mkdir(exist_ok=False)
    root=destination.resolve();entries=[];seen=set();expanded=0
    with tarfile.open(path,'r:gz') as archive:
        for item in archive:
            if resource_check:resource_check()
            relative=_archive_path(item.name)
            if relative in seen or len(entries)>=30000:
                raise TrialError('interpreter_archive_duplicate_or_count')
            seen.add(relative)
            if not (item.isfile() or item.isdir() or item.issym() or item.islnk()):
                raise TrialError('interpreter_archive_type_invalid')
            if item.size<0: raise TrialError('interpreter_archive_size_invalid')
            expanded+=item.size
            if expanded>max_bytes: raise TrialError('interpreter_expansion_budget')
            entries.append((item,relative))
        for item,relative in entries:
            if resource_check:resource_check()
            target=root/relative
            if item.isdir(): target.mkdir(parents=True,exist_ok=True)
            elif item.isfile():
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(item) as source,target.open('xb') as out:
                    remaining=item.size
                    while remaining:
                        if resource_check:resource_check()
                        chunk=source.read(min(1024**2,remaining))
                        if not chunk:raise TrialError('interpreter_archive_truncated')
                        out.write(chunk);remaining-=len(chunk)
                target.chmod(0o755 if item.mode&0o111 else 0o644)
        for item,relative in entries:
            if resource_check:resource_check()
            if not (item.issym() or item.islnk()):continue
            target=root/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if not item.linkname or item.linkname.startswith('/') or '\\' in item.linkname:
                raise TrialError('interpreter_link_invalid')
            referent=(target.parent/item.linkname) if item.issym() else root/_archive_path(item.linkname)
            try: referent.resolve().relative_to(root)
            except (ValueError,RuntimeError):raise TrialError('interpreter_link_escape') from None
            if item.issym():target.symlink_to(item.linkname)
            elif referent.is_file() and not referent.is_symlink():os.link(referent,target)
            else:raise TrialError('interpreter_hardlink_invalid')
        for item,relative in entries:
            if item.issym():
                try:(root/relative).resolve(strict=True).relative_to(root)
                except (ValueError,RuntimeError,OSError):raise TrialError('interpreter_link_invalid') from None
    return {'member_count':len(entries),'expanded_bytes':expanded}


SETUP_GUARD = '''import os
import socket
import sys
def _audit(event, args):
    blocked = event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr")
    if event in ("socket.connect", "socket.sendto") and args:
        blocked = getattr(args[0], "family", None) in (socket.AF_INET, socket.AF_INET6)
    if blocked:
        with open(os.environ["VOXSHIFT_NETWORK_GUARD_LOG"], "a") as stream:
            stream.write("blocked\\n")
        raise RuntimeError("setup_network_blocked")
sys.addaudithook(_audit)
'''


def subprocess_environment(scratch, inherited):
    env={k:inherited[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH') if k in inherited}
    env.update(HOME=str(scratch/'home'),TMPDIR=str(scratch/'tmp'),XDG_CACHE_HOME=str(scratch/'cache'),
               PIP_CACHE_DIR=str(scratch/'pip-cache'),PIP_CONFIG_FILE=os.devnull,PIP_NO_INDEX='1',
               PIP_NO_INPUT='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HOME=str(scratch/'hf'),
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
               CUDA_VISIBLE_DEVICES='0',TOKENIZERS_PARALLELISM='false',UV_PYTHON_DOWNLOADS='never',
               UV_OFFLINE='1',PYTHONPATH=str(scratch/'network-guard'),
               VOXSHIFT_NETWORK_GUARD_LOG=str(scratch/'network-attempts.txt'))
    return env


class Session:
    def __init__(self,scratch,deadline):
        self.scratch=scratch;self.deadline=deadline;self.downloaded_bytes=0;self.stages=[]
        self.env=subprocess_environment(scratch,os.environ)
        for name in ('home','tmp','artifacts','built','network-guard'):(scratch/name).mkdir()
        (scratch/'network-guard/sitecustomize.py').write_text(SETUP_GUARD)
    def remaining(self):
        left=self.deadline-time.monotonic()
        if left<=0:raise TrialError('trial_deadline_exceeded')
        return left
    def space(self):
        if shutil.disk_usage(self.scratch).free<MIN_FREE:raise TrialError('scratch_headroom_exhausted')
    def run(self,label,args,capture=False,allowed=(0,)):
        started=time.monotonic();self.remaining();self.space()
        print(json.dumps({'stage':label,'status':'started'}),flush=True)
        log=self.scratch/'child.log'
        with log.open('wb') as stream:
            process=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,env=self.env,
                                     cwd=self.scratch,start_new_session=True)
            try:
                while process.poll() is None:
                    self.remaining();self.space()
                    if log.stat().st_size>8*1024**2:raise TrialError('child_log_budget_exceeded')
                    time.sleep(min(.2,self.remaining()))
            except BaseException:
                os.killpg(process.pid,signal.SIGKILL);process.wait();raise
        row={'stage':label,'seconds':round(time.monotonic()-started,3),'exit_code':process.returncode}
        self.stages.append(row)
        if (self.scratch/'network-attempts.txt').exists():raise TrialError('hidden_setup_network_attempt')
        if process.returncode not in allowed:raise TrialError(label+'_failed')
        print(json.dumps({**row,'status':'completed'}),flush=True)
        if capture:
            if log.stat().st_size>65536:raise TrialError('child_capture_budget_exceeded')
            return process.returncode,log.read_text()
        log.unlink(missing_ok=True)
        return process.returncode
    def fetch(self,item,target,kind='artifact'):
        # Only a model file without an upstream SHA256 (the non-LFS vocabulary) may use the git-blob gate.
        blob=kind=='model' and 'sha256' not in item
        self.remaining();self.space();_identity(item,blob);check_download_url(item['url'],kind)
        if target.exists():return verify_file(target,item)
        digest=hashlib.sha256();size=0;other=_git_blob(item['bytes']) if blob else None
        opener=build_opener(CheckedRedirect(kind))
        try:
            request=Request(item['url'],headers={'User-Agent':'VoxShift-D98-Phase0/1'})
            with opener.open(request,timeout=min(30,self.remaining())) as response,target.open('xb') as output:
                check_download_url(response.url,kind,redirect=True)
                while True:
                    self.remaining();self.space();chunk=response.read(1024**2)
                    if not chunk:break
                    size+=len(chunk);self.downloaded_bytes+=len(chunk)
                    if size>item['bytes'] or self.downloaded_bytes>MAX_DOWNLOAD:raise TrialError('download_budget_exceeded')
                    digest.update(chunk);output.write(chunk)
                    if other:other.update(chunk)
            actual=other.hexdigest()==item['git_blob_sha1'] if blob else digest.hexdigest()==item['sha256']
            if size!=item['bytes'] or not actual:raise TrialError('download_identity_mismatch')
        except BaseException:
            target.unlink(missing_ok=True);raise
        if blob:return _blob_receipt(digest.hexdigest(),size)
        return {'sha256':digest.hexdigest(),'bytes':size,'full_hash_verified':True}


def validate_outputs(root,limit=MAX_OUTPUT):
    total=0
    for number,path in enumerate(root.rglob('*')):
        if number>10000 or path.is_symlink():raise TrialError('output_path_rejected')
        if not path.is_file():continue
        total+=path.stat().st_size
        if total>limit:raise TrialError('output_budget_exceeded')
        if path.suffix=='.wav' and path.name in WAV_NAMES and path.parent==root:
            with wave.open(str(path),'rb') as audio:
                if audio.getnchannels()!=1 or audio.getsampwidth()!=2 or not 0<audio.getnframes()<=24000*120 or audio.getframerate()!=24000:
                    raise TrialError('wav_format_rejected')
        elif path.suffix in ('.json','.txt'):
            try:
                text=path.read_text(encoding='utf-8')
                if '\x00' in text:raise ValueError
                if path.suffix=='.json':json.loads(text)
            except (UnicodeError,ValueError):raise TrialError('output_text_invalid') from None
        else:raise TrialError('output_format_rejected')
    return total


def require_wav_set(root,names):
    """Exactly the pinned sample clips of the completed lines (all seven for a complete run); no warmup audio."""
    names=set(names)
    if not names<=WAV_NAMES or {p.name for p in root.rglob('*.wav')}!=names or {p.name for p in root.glob('*.wav')}!=names:
        raise TrialError('wav_set_mismatch')


# The three aggregate helpers repeat the worker's definitions so that its summary is re-derived independently.
def median(values):
    """Middle of the ascending values; the mean of the two middle values when the count is even."""
    ordered=sorted(values);middle=len(ordered)//2
    return ordered[middle] if len(ordered)%2 else (ordered[middle-1]+ordered[middle])/2


def percentile(values,percent):
    """Nearest-rank: the value at 1-based rank ceil(percent/100*n) of the ascending values; no interpolation."""
    ordered=sorted(values)
    return ordered[max(1,-(-percent*len(ordered)//100))-1]


def returned_names(completed):
    """WAVs a run with this many completed lines returns: the pinned indices below that count."""
    return [f'en_line_{index:03}.wav' for index in RETURNED_WAV_INDICES if index<completed]


def summarize(rows,planned,stopped):
    """D-98 aggregates over the completed lines, None where nothing completed. No pass/fail threshold."""
    count=len(rows);rtf=[row['rtf'] for row in rows];token=[row['audio_s']/row['token_count'] for row in rows]
    audio=sum(row['audio_s'] for row in rows);seconds=sum(row['generation_s'] for row in rows)
    pick=lambda function,values:function(values) if values else None
    mean=lambda values:sum(values)/len(values)
    return {'lines_planned':planned,'lines_completed':count,'deadline_reached':stopped,'partial':count<planned,
            'total_audio_s':audio,'total_generation_s':seconds,'rtf_overall':seconds/audio if count else None,
            'rtf_median':pick(median,rtf),'rtf_p90':pick(lambda values:percentile(values,90),rtf),
            'rtf_p90_method':'nearest_rank',
            'rtf_first_ten_mean':pick(mean,rtf[:10]),'rtf_last_ten_mean':pick(mean,rtf[-10:]),
            'rtf_window_lines':min(10,count),
            'cuda_peak_bytes_after_first_line':rows[0]['cuda_peak_bytes'] if count else None,
            'cuda_peak_bytes_after_last_line':rows[-1]['cuda_peak_bytes'] if count else None,
            'audio_s_per_token_min':pick(min,token),'audio_s_per_token_median':pick(median,token),
            'audio_s_per_token_max':pick(max,token),
            'watermark_scores_equal_to_one':sum(row['watermark']['equals_one'] for row in rows)}


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _same(left,right):
    if type(left) is float or type(right) is float:
        return _number(left) and _number(right) and math.isclose(left,right,rel_tol=1e-9,abs_tol=1e-12)
    return type(left) is type(right) and left==right


def check_longform(inferred,output):
    """Re-derive the worker's long-form result from its per-line rows and the returned WAVs.

    A deadline stop (partial result) is accepted as a completed run. Wall-clock
    boundaries include tokenization, scoring and output work, unlike generation-only RTF:
    every line started below the deadline, and a run that stopped early reached it.
    """
    rows=inferred.get('lines')
    if not isinstance(rows,list) or len(rows)>FIXTURE_LINES:
        raise TrialError('longform_result_inconsistent')
    count=len(rows);partial=count<FIXTURE_LINES;names=returned_names(count)
    require_wav_set(output,names)
    try:
        wall=inferred['generation_wall_s'];previous_end=0.0
        valid=(inferred['text_set_sha256']=={'en':FIXTURE_SHA256} and inferred['fixture_lines']==FIXTURE_LINES
               and inferred['lines_completed']==count and inferred['partial'] is partial
               and inferred['deadline_reached'] is partial and inferred['returned_wavs']==names
               and inferred['generation_deadline_seconds']==GENERATION_DEADLINE_S
               and _number(wall) and 0<=wall<TIMEOUT)
        for index,row in enumerate(rows):
            mark=row['watermark'];start=row['generation_wall_start_s'];end=row['generation_wall_end_s']
            valid=(valid and row['index']==index and row['seed']==SEED_BASE+index and row['language']=='en'
                   and row['label']==LABEL
                   and all(_number(row[key]) and row[key]>0 for key in ('audio_s','generation_s','rtf'))
                   and _number(start) and _number(end) and previous_end<=start<GENERATION_DEADLINE_S
                   and start<end<=wall
                   and (end-start>=row['generation_s'] or _same(float(end-start),row['generation_s']))
                   and _same(float(row['rtf']),row['generation_s']/row['audio_s'])
                   and type(row['token_count']) is int and row['token_count']>0
                   and isinstance(row['token_ids_sha256'],str)
                   and re.fullmatch(r'[a-f0-9]{64}',row['token_ids_sha256']) is not None
                   and all(type(row[key]) is int and row[key]>=0
                           for key in ('cuda_peak_bytes','cuda_allocated_bytes','cuda_reserved_bytes'))
                   # A finite real-detector score per measured clip, returned or discarded; never judged here.
                   and mark['status']=='finite_recorded' and _number(mark['raw_score'])
                   and mark['detector_round'] is False and _number(mark['rounded_score'])
                   and mark['rounded_score']==float(round(mark['raw_score']))
                   and mark['equals_one'] is (mark['raw_score']==1.0)
                   and ('file' in row)==(index in RETURNED_WAV_INDICES))
            previous_end=end
            if valid and 'file' in row:
                name=f'en_line_{index:03}.wav';saved=verify_file(output/name)
                valid=(row['file']['name']==name and row['file']['label']==LABEL
                       and row['file']['sha256']==saved['sha256'] and row['file']['bytes']==saved['bytes'])
        if valid:
            expected=summarize(rows,FIXTURE_LINES,partial);summary=inferred['summary']
            valid=((not partial or wall>=GENERATION_DEADLINE_S)
                   and set(summary)==set(expected) and all(_same(summary[key],expected[key]) for key in expected))
    except (KeyError,TypeError,ValueError,AttributeError,ZeroDivisionError,OSError):
        valid=False
    if not valid:
        raise TrialError('longform_result_inconsistent')
    return {'lines_planned':FIXTURE_LINES,'lines_completed':count,'partial':partial,'deadline_reached':partial,
            'generation_deadline_seconds':GENERATION_DEADLINE_S,'generation_wall_s':wall,
            'returned_wavs':names,'summary':expected}


def finalize_outputs(output,result):
    """Never export a rejected tree; reserve 8 KiB for the launcher's bounded final receipt."""
    write_json(output/'run.json',result)
    try:
        validate_outputs(output,MAX_OUTPUT-8192)
    except Exception:
        # This is the dedicated fresh run output, never an input/user directory.
        # rmtree does not follow descendant symlinks outside this tree.
        shutil.rmtree(output)
        output.mkdir()
        result.update(status='failed',error='output_validation_failed')
        write_json(output/'run.json',result)
        validate_outputs(output,MAX_OUTPUT-8192)


def copy_supplemental(envelope,output):
    if envelope.stat().st_size>1024**2:raise TrialError('supplemental_envelope_budget')
    data=json.loads(envelope.read_text());items=data['files'];total=0;seen=set();receipt=[]
    if data['schema_version']!=1 or len(items)>32:raise TrialError('supplemental_envelope_invalid')
    folder=output/'supplemental-notices';folder.mkdir()
    for item in items:
        name=item['filename'];raw=item['text'].encode('utf-8');total+=len(raw)
        if (not re.fullmatch(r'[A-Za-z0-9_.-]+\.(?:txt|json)',name) or name in seen
                or '\x00' in item['text'] or len(raw)>2*1024**2 or total>256*1024
                or len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']):
            raise TrialError('supplemental_notice_invalid')
        seen.add(name);(folder/name).write_bytes(raw)
        receipt.append({k:item[k] for k in ('filename','sha256','bytes','source_url')})
    write_json(folder/'receipt.json',{'schema_version':1,'files':receipt})


def validate_collected(report,profile):
    if report['status']!='completed' or report['errors'] or report['excluded_present'] or report['unrecorded_native_files']:
        raise TrialError('environment_audit_failed')
    rows=report['distributions'];actual={normalize_name(r['name']):r['version'] for r in rows}
    wanted={r['name']:r['version'] for r in profile['runtime']['artifacts']}
    wanted.update(pip=next(r['version'] for r in profile['runtime']['bootstrap_artifacts'] if r['name']=='pip'))
    wanted['chatterbox-tts']='0.1.7'
    if len(rows)!=95 or len(actual)!=95 or actual!=wanted or set(actual)&EXCLUDED or any(r['errors'] for r in rows):
        raise TrialError('installed_inventory_changed')
    native={n['path']:n for r in rows for n in r['native_files']}
    for component in profile['policy']['additional_gcc_components']:
        found=native.get(component['path'])
        if not found or any(found[k]!=component[k] for k in ('sha256','bytes')):
            raise TrialError('gcc_installed_identity_changed')


def apply_overlay(site,overlay,notice,spec,output):
    """Replace the one pinned, verified upstream tokenizer file with the reviewed tr/en overlay (MIT, modified)."""
    raw=overlay.read_bytes();license_text=notice.read_bytes()
    if (hashlib.sha256(raw).hexdigest()!=spec['overlay_sha256']
            or hashlib.sha256(license_text).hexdigest()!=LICENSE_SHA256 or len(license_text)>65536):
        raise TrialError('overlay_source_identity_mismatch')
    if spec['installed_target']!=OVERLAY_TARGET:
        raise TrialError('overlay_scope_changed')
    target=site;linked=site.is_symlink()
    for part in PurePosixPath(OVERLAY_TARGET).parts:
        target=target/part;linked=linked or target.is_symlink()
    if linked or not target.is_file():
        raise TrialError('overlay_target_rejected')
    if any((target.parent/'__pycache__').glob('tokenizer.*')):
        raise TrialError('overlay_stale_bytecode')
    before=verify_file(target)
    if before['sha256']!=spec['required_installed_sha256_before_replacement']:
        raise TrialError('overlay_upstream_hash_mismatch')      # no fallback: stop before model download
    target.write_bytes(raw)
    after=verify_file(target)
    if after['sha256']!=spec['overlay_sha256'] or after['bytes']!=len(raw):
        raise TrialError('overlay_hash_mismatch')
    receipt={'schema_version':1,'installed_target':OVERLAY_TARGET,'languages':['tr','en'],
             'installed_sha256_before_replacement':before['sha256'],'installed_bytes_before_replacement':before['bytes'],
             'installed_sha256_after_replacement':after['sha256'],'installed_bytes_after_replacement':after['bytes'],
             'license':'MIT','license_file':'chatterbox-LICENSE.txt','license_sha256':LICENSE_SHA256,
             'source_revision':SOURCE_REVISION,'modified_upstream_file':True,
             'modification_stated_in_file_header':True,'redistributed':False}
    folder=output/'tokenizer-overlay';folder.mkdir()
    (folder/'chatterbox-LICENSE.txt').write_bytes(license_text)
    write_json(folder/'receipt.json',receipt)
    return receipt


def _record_view(report):
    """Everything the audit recorded per distribution and per RECORD row, for an exact before/after comparison."""
    dists={};rows={}
    for dist in report['distributions']:
        name=normalize_name(dist['name'])
        if name in dists:raise TrialError('overlay_audit_unexpected_difference')
        dists[name]=(dist['version'],dist['metadata_sha256'],dist['record'].get('sha256'),
                     json.dumps(dist['native_files'],sort_keys=True))
        for row in dist['record']['entries']:
            # Keyed per distribution: several wheels may record one shared path (nvidia/__init__.py).
            key=(name,row['path'])
            if key in rows:raise TrialError('overlay_audit_unexpected_difference')
            rows[key]=(name,row['status'],row.get('sha256'),row.get('bytes'))
    return dists,rows


def overlay_audit_difference(before,after,cap=50):
    """Bounded, content-free summary of how the second audit differs from the first. Never raises:
    it is written to the returned evidence before validation, so a failure can be diagnosed."""
    found={'after_status':None,'after_errors':None,'distribution_errors':{},'changed_distributions':[],
           'changed_row_count':0,'changed_rows':[],'rows_listed_cap':cap,'problem':None}
    try:
        found['after_status']=after['status'];found['after_errors']=sorted(after['errors'])[:20]
        found['distribution_errors']={normalize_name(d['name']):sorted(d['errors'])[:20]
                                      for d in after['distributions'] if d['errors']}
        try:
            old_dists,old=_record_view(before);new_dists,new=_record_view(after)
        except TrialError:
            found['problem']='duplicate_row_or_distribution';return found
        found['changed_distributions']=sorted(n for n in set(old_dists)|set(new_dists) if old_dists.get(n)!=new_dists.get(n))[:cap]
        changed=sorted(key for key in set(old)|set(new) if old.get(key)!=new.get(key))
        side=lambda row:None if row is None else {'status':row[1],'sha256':row[2],'bytes':row[3]}
        found['changed_row_count']=len(changed)
        found['changed_rows']=[{'distribution':key[0],'path':key[1],'before':side(old.get(key)),'after':side(new.get(key))}
                               for key in changed[:cap]]
    except (KeyError,TypeError,AttributeError):
        found['problem']='audit_report_malformed'
    return found


def validate_overlay_audit(before,after,spec):
    """Second RECORD audit, after the overlay: exactly one deliberate difference, anything else fails."""
    allowed={'record_hash_mismatch','record_size_mismatch'};target=('chatterbox-tts',SITE_PACKAGES+'/'+OVERLAY_TARGET)
    try:
        expected=lambda errors:'record_hash_mismatch' in errors and set(errors)<=allowed and len(set(errors))==len(errors)
        valid=(before['status']=='completed' and not before['errors'] and after['status']=='failed'
               and expected(after['errors']) and not after['excluded_present'] and not after['unrecorded_native_files']
               and all(expected(d['errors']) if normalize_name(d['name'])=='chatterbox-tts' else d['errors']==[]
                       for d in after['distributions']))
        old_dists,old=_record_view(before);new_dists,new=_record_view(after)
        changed=sorted(key for key in set(old)|set(new) if old.get(key)!=new.get(key))
        valid=(valid and old_dists==new_dists and changed==[target]
               and old[target]==('chatterbox-tts','verified',spec['required_installed_sha256_before_replacement'],old[target][3])
               and new[target][:3]==('chatterbox-tts','mismatch',spec['overlay_sha256']))
    except (KeyError,TypeError,AttributeError):
        valid=False
    if not valid:
        raise TrialError('overlay_audit_unexpected_difference')
    return {'distribution':'chatterbox-tts','changed_record_paths':[key[1] for key in changed],'sha256_before':old[target][2],
            'sha256_after':new[target][2],'record_entries_compared':len(old),'distributions_compared':len(old_dists),
            'unexpected_differences':0,'record_file_unchanged':True}


def validate_dependency_report(report):
    if report.get('status')!='completed' or report.get('conflicts') or report.get('invalid'):
        raise TrialError('unexpected_dependency_conflict')
    for row in report.get('missing',[]):
        if (row.get('package'),row.get('dependency')) not in KNOWN_MISSING:
            raise TrialError('unexpected_missing_dependency')


DEPENDENCY_CHECK = '''import hashlib, importlib.metadata as md, json, re, sys
from packaging.requirements import Requirement
from packaging.markers import default_environment
norm=lambda name:re.sub(r"[-_.]+","-",name).lower()
items=list(md.distributions()); installed={norm(d.metadata["Name"]):d.version for d in items}
result={"status":"completed","missing":[],"conflicts":[],"invalid":[],"direct_url_requirements":[]}
environment=default_environment();environment["extra"]=""
for dist in items:
    name=norm(dist.metadata["Name"])
    for raw in dist.requires or []:
        try:
            req=Requirement(raw)
            if req.marker and not req.marker.evaluate(environment):continue
            dependency=norm(req.name); row={"package":name,"dependency":dependency}
            if dependency not in installed:result["missing"].append(row)
            elif req.specifier and not req.specifier.contains(installed[dependency],prereleases=True):
                result["conflicts"].append({**row,"installed_version":installed[dependency],"specifier":str(req.specifier)})
            if req.url:result["direct_url_requirements"].append({**row,"requirement_sha256":hashlib.sha256(raw.encode()).hexdigest()})
        except Exception:result["invalid"].append({"package":name,"requirement_sha256":hashlib.sha256(raw.encode()).hexdigest()})
with open(sys.argv[1],"w") as stream:json.dump(result,stream,indent=2)
'''


def bootstrap(session,profile,interpreter,output,result):
    _identity(interpreter);check_download_url(interpreter['url'],'interpreter')
    if interpreter['version']!='3.11.16' or interpreter['bytes']>MAX_INTERPRETER:
        raise TrialError('interpreter_scope_invalid')
    archive=session.scratch/'python.tar.gz';receipt=session.fetch(interpreter,archive,'interpreter')
    def check_resources():session.remaining();session.space()
    expanded=safe_extract_python(archive,session.scratch/'interpreter',GIB,check_resources)
    relative=_archive_path(interpreter['executable_relpath']);base=session.scratch/'interpreter'/relative
    executable=verify_file(base)
    if executable['sha256']!=interpreter['expected_executable_sha256']:raise TrialError('interpreter_executable_changed')
    session.run('create_environment',[str(base),'-s','-m','venv','--without-pip',str(session.scratch/'venv')])
    python=session.scratch/'venv/bin/python'
    _,version=session.run('check_python',[str(python),'-s','-c','import sys;print(".".join(map(str,sys.version_info[:3])))'],capture=True)
    if version.strip()!='3.11.16':raise TrialError('python_version_changed')
    result['interpreter']={'artifact':receipt,'executable':executable,'extraction':expanded,'version':'3.11.16',
                           'publisher_archive_verified':True,'system_libraries_covered':False}
    items={r['name']:r for r in profile['runtime']['bootstrap_artifacts']};paths=[]
    for name in ('pip','setuptools'):
        row=items[name];target=session.scratch/'artifacts'/row['filename']
        result['bootstrap_artifacts'].append({**row,**session.fetch(row,target)})
        paths.append(target)
    code='import runpy,sys;wheel=sys.argv.pop(1);sys.path.insert(0,wheel);runpy.run_module("pip",run_name="__main__")'
    session.run('bootstrap_pip',[str(python),'-s','-c',code,str(paths[0]),'install','--no-index','--no-deps','--no-compile',*[str(p) for p in paths]])
    result['unused_bootstrap_candidates']=['uv'];return python


def qualify_model(session,python,worker,profile_path,base_path,manifest,fixture,output,model_dir,profile,result):
    common=[str(python),'-s',str(worker),'--profile',str(profile_path),'--runtime-profile',str(base_path),
            '--output',str(output),'--source-manifest',str(manifest),'--fixture',str(fixture)]
    timing=result.setdefault('timing',{});started=time.monotonic()
    session.run('model_free_probe',common+['--mode','probe'])
    timing['model_free_probe_s']=round(time.monotonic()-started,3)
    probe=json.loads((output/'probe.json').read_text());overlay=probe.get('tokenizer_overlay')
    # The probe must also have imported the overlay tokenizer and found no converter reference (model-free).
    if (probe.get('status')!='completed' or not isinstance(overlay,dict) or overlay.get('converter_references')!=[]
            or overlay.get('overlay_active') is not True or probe.get('t3_selector_file')!=T3_FILE):
        raise TrialError('model_free_probe_rejected')
    result['model_free_probe_passed']=True;model_dir.mkdir();started=time.monotonic();fetched={}
    for item in model_items(profile):
        fetched[item['filename']]=session.fetch(item,model_dir/item['filename'],'model')
        result.setdefault('model_files',[]).append({'filename':item['filename'],**fetched[item['filename']]})
    timing['model_fetch_s']=round(time.monotonic()-started,3)
    result['model_downloaded']=True;started=time.monotonic()
    session.run('v3_inference',common+['--mode','infer','--model-dir',str(model_dir)])
    timing['inference_stage_s']=round(time.monotonic()-started,3)
    inferred=json.loads((output/'worker.json').read_text())
    if inferred.get('status')!='completed':raise TrialError('v3_inference_rejected')
    if inferred.get('loaded_t3_file')!=T3_FILE:raise TrialError('model_selector_mismatch')
    calls=inferred.get('guarded_calls')
    if not isinstance(calls,dict) or set(calls)!={'hub_calls','cangjie_calls','pkuseg_imports'} or any(calls.values()):
        raise TrialError('guarded_call_reported')
    try:recorded=inferred['model_files'][VOCAB_FILE]['sha256']
    except (KeyError,TypeError):recorded=None
    if recorded!=fetched[VOCAB_FILE]['sha256']:raise TrialError('model_identity_inconsistent')
    result['vocabulary_sha256_recorded']=recorded
    longform=check_longform(inferred,output)
    # Convenience copies of the worker's own measurements; worker.json stays the record.
    timing['model_load_s']=inferred.get('load_s');timing['measured_generation_s']=longform['summary']['total_generation_s']
    timing['generation_wall_s']=longform['generation_wall_s']
    # A partial result (generation deadline reached) is a completed run, recorded as partial; never a failure.
    result.update(longform=longform,partial=longform['partial'],lines_completed=longform['lines_completed'])
    result['inference_passed']=True


def run_trial(args):
    require_remote(platform.system(),platform.machine(),Path('/kaggle/working'))
    output=args.output.absolute()
    if output.parent!=Path('/kaggle/working') or output.exists() or output.is_symlink():
        raise TrialError('dedicated_new_output_required')
    output.mkdir();started=time.monotonic();scratch=None;session=None
    result={'schema_version':1,'kind':'voxshift-d98-v3-longform-timing-trial','status':'running','owner_decision':'D-98',
            'production_cleared':False,'model_downloaded':False,'inference_passed':False,
            'partial':None,'lines_completed':None,
            'model_free_probe_passed':False,'artifacts':[],'bootstrap_artifacts':[],'cleanup_completed':False,
            'model_id':MODEL_ID,'model_revision':MODEL_REVISION,'languages':['en'],'voice':'built-in conds.pt',
            'labels':[LABEL],'timing':{},
            'limits':{'session_seconds':1200,'aggregate_download_bytes':MAX_DOWNLOAD,
                      'interpreter_download_bytes':MAX_INTERPRETER,'returned_bytes':MAX_OUTPUT,
                      'returned_wavs':len(RETURNED_WAV_INDICES),'generation_seconds':GENERATION_DEADLINE_S},
            'limitations':['Eighty isolated built-in-voice English sentences in one session: a TTS-only timing sample; no cloning, production selection or full-pipeline acceptance.',
                           'Reaching the generation deadline yields a partial result (fewer lines), which is not a failure; the session is never extended and no line is retried.',
                           'Only seven pinned sample clips are returned; the others are measured and discarded.',
                           'No V3 watermark baseline exists: detector scores are recorded, not judged; acceptance stays open for owner review.',
                           'Queue and transfer time are observed outside this session and are not in these timings.',
                           'Host driver/system libraries and forced platform termination remain outside scratch erasure proof.']}
    try:
        inputs=('profile','runtime_profile','interpreter','collector','worker','source_manifest','supplemental_notices','overlay','overlay_license','fixture')
        result['input_files']={name:verify_file(getattr(args,name)) for name in inputs}
        profile=json.loads(args.profile.read_bytes());base=json.loads(args.runtime_profile.read_bytes())
        validate_profile(profile,base,result['input_files']['runtime_profile']['sha256'])
        if result['input_files']['fixture']['sha256']!=fixture_file_sha256(profile):raise TrialError('fixture_identity_mismatch')
        interpreter=json.loads(args.interpreter.read_text())
        result['planned_download_bytes']=planned_download_bytes(profile,base,interpreter)
        if shutil.disk_usage('/tmp').free<16*GIB:raise TrialError('sixteen_gib_free_scratch_required')
        copy_supplemental(args.supplemental_notices,output)
        scratch=Path(tempfile.mkdtemp(prefix='voxshift-v3-',dir='/tmp'));session=Session(scratch,started+TIMEOUT)
        _,inventory=session.run('gpu_inventory',['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader,nounits'],capture=True)
        gpus=[]
        for line in inventory.strip().splitlines():
            index,name,memory,driver=[s.strip() for s in line.split(',')]
            if not index.isdecimal() or name!='Tesla T4' or not memory.isdecimal() or int(memory)<14000 or not re.fullmatch(r'[0-9.]+',driver):raise TrialError('tesla_t4_required')
            gpus.append({'index':int(index),'name':name,'memory_mib':int(memory),'driver':driver})
        if not gpus or gpus[0]['index']!=0:raise TrialError('tesla_t4_required')
        result.update(allocated_gpus=gpus,cuda_visible_devices='0',host_driver_library_path_preserved='LD_LIBRARY_PATH' in session.env)
        python=bootstrap(session,base,interpreter,output,result);pip=[str(python),'-s','-m','pip']
        install=[];result['built_wheels']=[]
        for row in base['runtime']['artifacts']:
            target=scratch/'artifacts'/row['filename'];result['artifacts'].append({**row,**session.fetch(row,target)})
            if row['kind']=='wheel':install.append(str(target))
            else:
                build=scratch/'built'/row['name'];build.mkdir()
                session.run('build_antlr',[*pip,'wheel','--no-index','--no-deps','--no-build-isolation','--wheel-dir',str(build),str(target)])
                files=list(build.glob('*.whl'))
                if len(files)!=1:raise TrialError('antlr_build_ambiguous')
                result['built_wheels'].append({'source_name':row['name'],'source_sha256':row['sha256'],**verify_file(files[0])});install.append(str(files[0]))
        session.run('install_runtime',[*pip,'install','--no-index','--no-deps','--no-build-isolation','--no-compile',*install])
        source=base['runtime']['chatterbox_source'];source_path=scratch/'chatterbox.tar.gz'
        result['source_archive']={**source,**session.fetch(source,source_path,'source')}
        build=scratch/'built/chatterbox';build.mkdir()
        session.run('build_chatterbox',[*pip,'wheel','--no-index','--no-deps','--no-build-isolation','--wheel-dir',str(build),str(source_path)])
        files=list(build.glob('*.whl'))
        if len(files)!=1:raise TrialError('chatterbox_build_ambiguous')
        result['built_wheels'].append({'source_name':'chatterbox-tts','source_sha256':source['sha256'],**verify_file(files[0])})
        session.run('install_chatterbox',[*pip,'install','--no-index','--no-deps','--no-compile',str(files[0])])
        collected=scratch/'collected';site=scratch/'venv'/SITE_PACKAGES
        def collect(label,target,allowed):
            session.run(label,[str(python),'-S',str(args.collector),'--env-root',str(scratch/'venv'),
                        '--site-packages',str(site),'--output',str(target),'--max-output-bytes',str(28*1024**2)],allowed=allowed)
            validate_outputs(target,28*1024**2)
            return json.loads((target/'environment.json').read_text())
        # First audit: the unmodified installation, exactly as in D-95 (every RECORD row must verify).
        report=collect('collect_environment',collected,(0,));validate_collected(report,base)
        for item in collected.rglob('*'):
            if item.is_file():
                target=output/item.relative_to(collected);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item,target)
        result['environment_verified']=True
        check=scratch/'dependency_check.py';check.write_text(DEPENDENCY_CHECK)
        session.run('dependency_audit',[str(python),'-s',str(check),str(output/'dependencies.json')])
        dependencies=json.loads((output/'dependencies.json').read_text());validate_dependency_report(dependencies)
        returncode,pip_text=session.run('pip_check',[*pip,'check'],capture=True,allowed=(0,1))
        result['pip_check']={'returncode':returncode,'output_sha256':hashlib.sha256(pip_text.encode()).hexdigest(),
                             'known_missing':dependencies['missing'],'clean':returncode==0}
        if returncode!=1 or not any(r['package']=='torch' and r['dependency']=='triton' for r in dependencies['missing']):
            raise TrialError('expected_triton_conflict_missing')
        # Tokenizer overlay: after the runtime is installed and audited, before any ML import.
        spec=profile['runtime']['tokenizer_overlay']
        result['tokenizer_overlay']=apply_overlay(site,args.overlay,args.overlay_license,spec,output)
        # Second audit: the collector must now fail (exit 1) with exactly the one deliberate RECORD difference.
        second=collect('collect_overlay_environment',scratch/'collected-overlay',(1,))
        # Returned before validation so that a failing comparison can be diagnosed from the evidence.
        write_json(output/'tokenizer-overlay'/'audit-difference.json',overlay_audit_difference(report,second))
        result['tokenizer_overlay']['record_audit']=validate_overlay_audit(report,second,spec)
        result['timing']['setup_s']=round(time.monotonic()-started,3)
        qualify_model(session,python,args.worker,args.profile,args.runtime_profile,args.source_manifest,args.fixture,output,
                      scratch/'model',profile,result)
        result['status']='completed'
    except TrialError as error:result.update(status='failed',error=str(error))
    except Exception as error:result.update(status='failed',error='trial_unexpected_failure',error_type=type(error).__name__)
    finally:
        if session:
            result['stages']=session.stages;result['explicit_download_bytes']=session.downloaded_bytes
            result['setup_network_attempts']=0 if not (scratch/'network-attempts.txt').exists() else 1
        if scratch:
            shutil.rmtree(scratch,ignore_errors=True);result['cleanup_completed']=not scratch.exists()
            if not result['cleanup_completed']:result.update(status='failed',error='scratch_cleanup_failed')
        result['total_seconds']=round(time.monotonic()-started,3)
        finalize_outputs(output,result)
    print(json.dumps({'status':result['status'],'error':result.get('error'),'seconds':result['total_seconds']}),flush=True)
    return 0 if result['status']=='completed' else 1


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    names=('profile','runtime-profile','interpreter','collector','worker','source-manifest','supplemental-notices',
           'overlay','overlay-license','fixture')
    for name in names:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/voxshift-v3-longform'))
    args=parser.parse_args(argv)
    for name in names:
        name=name.replace('-','_');setattr(args,name,getattr(args,name).absolute())
    try:return run_trial(args)
    except Exception as error:
        print(json.dumps({'status':'failed','error_type':type(error).__name__}));return 1


if __name__=='__main__':raise SystemExit(main())

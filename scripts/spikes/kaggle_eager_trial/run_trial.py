#!/usr/bin/env python3
"""D-95 fixed-artifact private Nano trial; no ML imports in this coordinator."""
from __future__ import annotations

import argparse
import hashlib
import json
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
MAX_DOWNLOAD = 6*GIB
MAX_OUTPUT = 32*1024**2
MIN_FREE = 2*GIB
TIMEOUT = 1120
EXCLUDED = {'triton', 'pykakasi', 'gradio', 'spacy-pkuseg'}
KNOWN_MISSING = {('torch', 'triton'), ('chatterbox-tts', 'pykakasi'),
                 ('chatterbox-tts', 'gradio'), ('chatterbox-tts', 'spacy-pkuseg')}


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


def verify_file(path, expected=None):
    digest = hashlib.sha256(); size = 0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2), b''):
            size += len(block)
            if size > 2*GIB: raise TrialError('artifact_size_exceeded')
            digest.update(block)
    actual = digest.hexdigest()
    if expected is not None and (actual != expected['sha256'] or size != expected['bytes']):
        raise TrialError('artifact_identity_mismatch')
    return {'sha256':actual, 'bytes':size, 'full_hash_verified':expected is not None}


def _identity(item):
    if (not re.fullmatch(r'[a-f0-9]{64}', item['sha256']) or type(item['bytes']) is not int
            or not 0 < item['bytes'] <= 2*GIB):
        raise TrialError('profile_artifact_invalid')


def validate_profile(profile):
    try:
        if profile['owner_approved'] is not True or profile['owner_decision'] != 'D-95':
            raise TrialError('d95_approval_required')
        runtime = profile['runtime']; rows = runtime['artifacts']; limits = profile['limits']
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
                or limits['interpreter_download_limit_bytes'] != 512*1024**2):
            raise TrialError('trial_limits_changed')
        components = profile['policy']['additional_gcc_components']
        if len(components) != 4 or any(c['owner_scope_approved'] is not True for c in components):
            raise TrialError('gcc_scope_unapproved')
        if profile['policy']['triton_omission_approved'] is not True:
            raise TrialError('triton_omission_unapproved')
        actual = {r['name']:r for r in rows}
        for component in components:
            _identity(component)
            if component['artifact_sha256'] != actual[component['package']]['sha256']:
                raise TrialError('gcc_artifact_changed')
        model = profile['model']
        if (model['model_id'] != 'ResembleAI/chatterbox-nano'
                or model['revision'] != '71ccd1d0081b430592cea481f4307e764e07bc64'
                or len(model['files']) != 9):
            raise TrialError('model_scope_changed')
        for name,item in model['files'].items():
            _identity(item); check_download_url(item['url'],'model')
            if not re.fullmatch(r'[A-Za-z0-9_.-]+',name): raise TrialError('model_filename_invalid')
        source=runtime['chatterbox_source'];_identity(source);check_download_url(source['url'],'source')
        if source['revision'] != '5de7a54aa4e5e2baadb0182dde554908b48b85c2':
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
        self.remaining();self.space();_identity(item);check_download_url(item['url'],kind)
        if target.exists():return verify_file(target,item)
        digest=hashlib.sha256();size=0
        opener=build_opener(CheckedRedirect(kind))
        try:
            request=Request(item['url'],headers={'User-Agent':'VoxShift-D95-Phase0/1'})
            with opener.open(request,timeout=min(30,self.remaining())) as response,target.open('xb') as output:
                check_download_url(response.url,kind,redirect=True)
                while True:
                    self.remaining();self.space();chunk=response.read(1024**2)
                    if not chunk:break
                    size+=len(chunk);self.downloaded_bytes+=len(chunk)
                    if size>item['bytes'] or self.downloaded_bytes>MAX_DOWNLOAD:raise TrialError('download_budget_exceeded')
                    digest.update(chunk);output.write(chunk)
            if size!=item['bytes'] or digest.hexdigest()!=item['sha256']:raise TrialError('download_identity_mismatch')
        except BaseException:
            target.unlink(missing_ok=True);raise
        return {'sha256':digest.hexdigest(),'bytes':size,'full_hash_verified':True}


def validate_outputs(root,limit=MAX_OUTPUT):
    total=0
    for number,path in enumerate(root.rglob('*')):
        if number>10000 or path.is_symlink():raise TrialError('output_path_rejected')
        if not path.is_file():continue
        total+=path.stat().st_size
        if total>limit:raise TrialError('output_budget_exceeded')
        if path.suffix=='.wav' and path.name in {'line_000.wav','line_001.wav','line_002.wav'}:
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


def finalize_outputs(output,result):
    """Never leave a rejected output tree available for platform export."""
    write_json(output/'run.json',result)
    try:
        validate_outputs(output)
    except Exception:
        # This is the dedicated fresh run output, never an input/user directory.
        # rmtree does not follow descendant symlinks outside this tree.
        shutil.rmtree(output)
        output.mkdir()
        result.update(status='failed',error='output_validation_failed')
        write_json(output/'run.json',result)
        validate_outputs(output)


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
    if interpreter['version']!='3.11.16' or interpreter['bytes']>512*1024**2:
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


def qualify_model(session,python,worker,profile_path,manifest,output,model_dir,profile,result):
    common=[str(python),'-s',str(worker),'--profile',str(profile_path),'--output',str(output),'--source-manifest',str(manifest)]
    session.run('model_free_probe',common+['--mode','probe'])
    probe=json.loads((output/'probe.json').read_text())
    if probe.get('status')!='completed':raise TrialError('model_free_probe_rejected')
    result['model_free_probe_passed']=True;model_dir.mkdir()
    for name,item in profile['model']['files'].items():
        result.setdefault('model_files',[]).append({'filename':name,**session.fetch(item,model_dir/name,'model')})
    result['model_downloaded']=True
    session.run('nano_inference',common+['--mode','infer','--model-dir',str(model_dir)])
    inferred=json.loads((output/'worker.json').read_text())
    if inferred.get('status')!='completed':raise TrialError('nano_inference_rejected')
    result['inference_passed']=True


def run_trial(args):
    require_remote(platform.system(),platform.machine(),Path('/kaggle/working'))
    output=args.output.absolute()
    if output.parent!=Path('/kaggle/working') or output.exists() or output.is_symlink():
        raise TrialError('dedicated_new_output_required')
    output.mkdir();started=time.monotonic();scratch=None;session=None
    result={'schema_version':1,'kind':'voxshift-d95-eager-nano-trial','status':'running','owner_decision':'D-95',
            'production_cleared':False,'model_downloaded':False,'inference_passed':False,
            'model_free_probe_passed':False,'artifacts':[],'bootstrap_artifacts':[],'cleanup_completed':False,
            'limits':{'session_seconds':1200,'aggregate_download_bytes':MAX_DOWNLOAD,'returned_bytes':MAX_OUTPUT},
            'limitations':['Short English built-in-voice qualification only; no production selection or full-pipeline acceptance.',
                           'Host driver/system libraries and forced platform termination remain outside scratch erasure proof.']}
    try:
        profile=json.loads(args.profile.read_text());validate_profile(profile)
        interpreter=json.loads(args.interpreter.read_text())
        result['input_files']={name:verify_file(getattr(args,name)) for name in ('profile','interpreter','collector','worker','source_manifest','supplemental_notices')}
        if shutil.disk_usage('/tmp').free<16*GIB:raise TrialError('sixteen_gib_free_scratch_required')
        copy_supplemental(args.supplemental_notices,output)
        scratch=Path(tempfile.mkdtemp(prefix='voxshift-eager-',dir='/tmp'));session=Session(scratch,started+TIMEOUT)
        _,inventory=session.run('gpu_inventory',['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader,nounits'],capture=True)
        gpus=[]
        for line in inventory.strip().splitlines():
            index,name,memory,driver=[s.strip() for s in line.split(',')]
            if not index.isdecimal() or name!='Tesla T4' or not memory.isdecimal() or int(memory)<14000 or not re.fullmatch(r'[0-9.]+',driver):raise TrialError('tesla_t4_required')
            gpus.append({'index':int(index),'name':name,'memory_mib':int(memory),'driver':driver})
        if not gpus or gpus[0]['index']!=0:raise TrialError('tesla_t4_required')
        result.update(allocated_gpus=gpus,cuda_visible_devices='0',host_driver_library_path_preserved='LD_LIBRARY_PATH' in session.env)
        python=bootstrap(session,profile,interpreter,output,result);pip=[str(python),'-s','-m','pip']
        install=[];result['built_wheels']=[]
        for row in profile['runtime']['artifacts']:
            target=scratch/'artifacts'/row['filename'];result['artifacts'].append({**row,**session.fetch(row,target)})
            if row['kind']=='wheel':install.append(str(target))
            else:
                build=scratch/'built'/row['name'];build.mkdir()
                session.run('build_antlr',[*pip,'wheel','--no-index','--no-deps','--no-build-isolation','--wheel-dir',str(build),str(target)])
                files=list(build.glob('*.whl'))
                if len(files)!=1:raise TrialError('antlr_build_ambiguous')
                result['built_wheels'].append({'source_name':row['name'],'source_sha256':row['sha256'],**verify_file(files[0])});install.append(str(files[0]))
        session.run('install_runtime',[*pip,'install','--no-index','--no-deps','--no-build-isolation','--no-compile',*install])
        source=profile['runtime']['chatterbox_source'];source_path=scratch/'chatterbox.tar.gz'
        result['source_archive']={**source,**session.fetch(source,source_path,'source')}
        build=scratch/'built/chatterbox';build.mkdir()
        session.run('build_chatterbox',[*pip,'wheel','--no-index','--no-deps','--no-build-isolation','--wheel-dir',str(build),str(source_path)])
        files=list(build.glob('*.whl'))
        if len(files)!=1:raise TrialError('chatterbox_build_ambiguous')
        result['built_wheels'].append({'source_name':'chatterbox-tts','source_sha256':source['sha256'],**verify_file(files[0])})
        session.run('install_chatterbox',[*pip,'install','--no-index','--no-deps','--no-compile',str(files[0])])
        collected=scratch/'collected'
        session.run('collect_environment',[str(python),'-S',str(args.collector),'--env-root',str(scratch/'venv'),
                    '--site-packages',str(scratch/'venv/lib/python3.11/site-packages'),'--output',str(collected),'--max-output-bytes',str(28*1024**2)])
        validate_outputs(collected,28*1024**2)
        report=json.loads((collected/'environment.json').read_text());validate_collected(report,profile)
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
        qualify_model(session,python,args.worker,args.profile,args.source_manifest,output,scratch/'model',profile,result)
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
    for name in ('profile','interpreter','collector','worker','source-manifest','supplemental-notices'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/voxshift-eager-trial'))
    args=parser.parse_args(argv)
    for name in ('profile','interpreter','collector','worker','source_manifest','supplemental_notices'):
        setattr(args,name,getattr(args,name).absolute())
    try:return run_trial(args)
    except Exception as error:
        print(json.dumps({'status':'failed','error_type':type(error).__name__}));return 1


if __name__=='__main__':raise SystemExit(main())

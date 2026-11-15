#!/usr/bin/env python3
"""D-95 offline eager Nano worker. ML imports occur only in the remote entry path."""
from __future__ import annotations

import argparse
import builtins
import contextlib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import socket
import sys
import time
import wave

SOURCE_REVISION = '5de7a54aa4e5e2baadb0182dde554908b48b85c2'
MODEL_REVISION = '71ccd1d0081b430592cea481f4307e764e07bc64'
MODEL_ID = 'ResembleAI/chatterbox-nano'
EXCLUDED = frozenset(('triton', 'gradio', 'pykakasi', 'spacy-pkuseg'))
TEXTS = ('The morning train will arrive at the next platform.',
         'Please put the blue folder beside the window.',
         'We can finish the drawing after lunch.')
WARMUP = 'This is a short warm up before the timed measurements.'
ERRORS = frozenset('''hidden_network_attempt compiler_execution_attempt
source_manifest_invalid source_file_set_mismatch source_hash_mismatch
source_symlink_rejected model_manifest_invalid model_file_set_mismatch
model_hash_mismatch model_symlink_rejected dependency_inventory_mismatch
dependency_duplicate excluded_dependency_present owner_profile_invalid
fixture_identity_mismatch kaggle_python_required unexpected_preloaded_ml
triton_importable cuda_reference_mismatch cuda_probe_invalid
source_package_missing model_conditioning_invalid real_perth_required
generation_settings_invalid audio_invalid watermark_unavailable
watermark_nonfinite watermark_baseline_mismatch guard_attempt_detected
fresh_output_required output_budget_exceeded worker_unexpected_failure'''.split())


class WorkerError(Exception):
    """Fixed public error codes only."""


def failure_code(error):
    return str(error) if type(error) is WorkerError and str(error) in ERRORS else 'worker_unexpected_failure'


def failure_details(error):
    """Preserve useful frame locations without message, source line or locals."""
    error_type=type(error).__name__
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,99}',error_type):
        error_type='Exception'
    frames=[]
    tb=error.__traceback__
    while tb is not None:
        code=tb.tb_frame.f_code
        filename=Path(code.co_filename).name
        function=code.co_name
        if not re.fullmatch('[A-Za-z0-9_.-]{1,120}\\.py',filename):
            filename='<redacted>'
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,99}|<(?:module|listcomp|dictcomp|setcomp|genexpr|lambda)>',function):
            function='<redacted>'
        frames.append({'file':filename,'function':function,'line':tb.tb_lineno})
        tb=tb.tb_next
    return {'error':failure_code(error),'error_type':error_type,'frames':frames[-8:]}


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    if len(raw) > 1024**2:
        raise WorkerError('output_budget_exceeded')
    with Path(path).open('xb') as stream:
        stream.write(raw)


def _valid_name(name, suffix=None):
    if not isinstance(name, str) or '\\' in name or not name or len(name)>512:
        return False
    p = PurePosixPath(name)
    return (not p.is_absolute() and all(x not in ('', '.', '..') for x in name.split('/'))
            and all(ord(x)>=32 for x in name) and (suffix is None or name.endswith(suffix)))


def verify_source(root, manifest):
    root = Path(root)
    if (not isinstance(manifest, dict) or not 1<=len(manifest)<=1000
            or any(not _valid_name(n,'.py') or not isinstance(h,str)
                   or not re.fullmatch('[0-9a-f]{64}',h) for n,h in manifest.items())):
        raise WorkerError('source_manifest_invalid')
    paths = list(root.rglob('*'))
    if root.is_symlink() or any(p.is_symlink() for p in paths):
        raise WorkerError('source_symlink_rejected')
    actual = {p.relative_to(root).as_posix():p for p in paths if p.is_file() and p.suffix=='.py'}
    if set(actual)!=set(manifest):
        raise WorkerError('source_file_set_mismatch')
    hashes = {n:digest_file(p) for n,p in actual.items()}
    if hashes!=manifest:
        raise WorkerError('source_hash_mismatch')
    return hashes


def verify_model(root, files):
    root = Path(root)
    if (not isinstance(files,dict) or not 1<=len(files)<=32
            or any(not _valid_name(n) or '/' in n or not isinstance(v,dict)
                   or not isinstance(v.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',v['sha256'])
                   or not isinstance(v.get('bytes'),int) or not 0<v['bytes']<=2*1024**3
                   for n,v in files.items())):
        raise WorkerError('model_manifest_invalid')
    paths=list(root.rglob('*'))
    if root.is_symlink() or any(p.is_symlink() for p in paths):
        raise WorkerError('model_symlink_rejected')
    if {p.relative_to(root).as_posix() for p in paths if p.is_file()}!=set(files):
        raise WorkerError('model_file_set_mismatch')
    result={}
    for name,record in files.items():
        path=root/name
        if path.stat().st_size!=record['bytes'] or digest_file(path)!=record['sha256']:
            raise WorkerError('model_hash_mismatch')
        result[name]={'bytes':record['bytes'],'sha256':record['sha256']}
    return result


def normalize(name):
    return re.sub('[-_.]+','-',name).lower()


def verify_distributions(profile):
    expected={normalize(a['name']):a['version'] for a in profile['runtime']['artifacts']}
    expected['pip']=next(a['version'] for a in profile['runtime']['bootstrap_artifacts'] if a['name']=='pip')
    expected['chatterbox-tts']='0.1.7'
    actual={}
    for dist in importlib.metadata.distributions():
        name=normalize(dist.metadata['Name'])
        if name in EXCLUDED:
            raise WorkerError('excluded_dependency_present')
        if name in actual:
            raise WorkerError('dependency_duplicate')
        actual[name]=dist.version
    if actual!=expected:
        raise WorkerError('dependency_inventory_mismatch')
    return actual


def validate_profile(profile):
    try:
        valid=(profile['owner_approved'] is True and profile['owner_decision']=='D-95'
               and profile['policy']['triton_omission_approved'] is True
               and len(profile['policy']['additional_gcc_components'])==4
               and all(x['owner_scope_approved'] is True for x in profile['policy']['additional_gcc_components'])
               and profile['runtime']['chatterbox_source']['revision']==SOURCE_REVISION
               and profile['runtime']['python_version']=='3.11.16'
               and profile['model']['model_id']==MODEL_ID and profile['model']['revision']==MODEL_REVISION
               and len(profile['model']['files'])==9
               and profile['fixture']['voice']=='built-in' and profile['fixture']['cloning'] is False)
    except (KeyError,TypeError):
        valid=False
    if not valid:
        raise WorkerError('owner_profile_invalid')
    fixture=profile['fixture']
    if (fixture['text_set_sha256']!=hashlib.sha256('\n'.join(TEXTS).encode()).hexdigest()
            or fixture['warmup_text_sha256']!=hashlib.sha256(WARMUP.encode()).hexdigest()
            or fixture['warmup_seed']!=1000 or fixture['measured_seeds']!=[1001,1002,1003]
            or fixture['baseline_watermark_scores']!=[1.0,1.0,1.0]):
        raise WorkerError('fixture_identity_mismatch')


@contextlib.contextmanager
def offline_guard():
    state,saved={'blocked_calls':0},[]
    def deny(*_args,**_kwargs):
        state['blocked_calls']+=1
        raise WorkerError('hidden_network_attempt')
    def replace(owner,name,value):
        saved.append((owner,name,getattr(owner,name)));setattr(owner,name,value)
    keys=('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY')
    old={key:os.environ.get(key) for key in keys}
    try:
        os.environ.update({key:'1' for key in keys})
        for name in ('getaddrinfo','gethostbyname','gethostbyname_ex','create_connection'):
            replace(socket,name,deny)
        for name in ('connect','connect_ex','sendto','sendmsg','send','sendall'):
            if hasattr(socket.socket,name):
                original=getattr(socket.socket,name)
                def guarded(sock,*args,_original=original,**kwargs):
                    return deny() if sock.family in (socket.AF_INET,socket.AF_INET6) else _original(sock,*args,**kwargs)
                replace(socket.socket,name,guarded)
        yield state
    finally:
        for owner,name,value in reversed(saved):setattr(owner,name,value)
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


# Patch public entry points and lazy implementation entry points, allowing normal
# lazy Dynamo/config imports. This is an eager-path guard, not a general OS sandbox.
COMPILER_ENTRIES={
    'torch':('compile',),
    'torch.compiler':('compile',),
    'torch._dynamo':('optimize','optimize_assert','export','explain'),
    'torch._dynamo.eval_frame':('optimize','optimize_assert','export','explain'),
    'torch._inductor':('compile','aot_compile'),
    'torch._inductor.compile_fx':('compile_fx','compile_fx_inner','compile_fx_aot'),
    'torch._library.triton':('wrap_triton',),
    'torch.utils.cpp_extension':('load','load_inline','_jit_compile'),
    'torch.jit':('script','trace','trace_module'),
}


@contextlib.contextmanager
def eager_guard():
    state={'compiler_attempts':0,'triton_absence_checks':0}
    saved=[]
    original_import=builtins.__import__
    original_module=importlib.import_module
    original_find=importlib.util.find_spec
    def deny(*_args,**_kwargs):
        state['compiler_attempts']+=1
        raise WorkerError('compiler_execution_attempt')
    def patch_loaded():
        for name,entries in COMPILER_ENTRIES.items():
            module=sys.modules.get(name)
            if module is None:continue
            for entry in entries:
                value=vars(module).get(entry)
                if callable(value) and value is not deny:
                    saved.append((module,entry,value));setattr(module,entry,deny)
    def is_triton(name):return name=='triton' or name.startswith('triton.')
    def absent(name):
        state['triton_absence_checks']+=1
        raise ModuleNotFoundError('triton is excluded by D-95',name='triton')
    def guarded_import(name,globals=None,locals=None,fromlist=(),level=0):
        if level==0 and is_triton(name):return absent(name)
        value=original_import(name,globals,locals,fromlist,level)
        if name=='torch' or name.startswith('torch.'):patch_loaded()
        return value
    def guarded_module(name,package=None):
        if is_triton(name):return absent(name)
        value=original_module(name,package)
        if name=='torch' or name.startswith('torch.'):patch_loaded()
        return value
    def guarded_find(name,package=None):
        return None if is_triton(name) else original_find(name,package)
    try:
        builtins.__import__=guarded_import
        importlib.import_module=guarded_module
        importlib.util.find_spec=guarded_find
        patch_loaded()
        yield state
    finally:
        builtins.__import__=original_import
        importlib.import_module=original_module
        importlib.util.find_spec=original_find
        for module,name,value in reversed(saved):setattr(module,name,value)


def record_watermark(row,score,baseline):
    if not math.isfinite(score):
        row['watermark']={'status':'nonfinite'}
        raise WorkerError('watermark_nonfinite')
    row['watermark']={'status':'baseline_matched' if score==baseline else 'baseline_mismatch',
                      'raw_score':score,'baseline_raw_score':baseline,
                      'production_threshold_established':False}
    if score!=baseline:
        raise WorkerError('watermark_baseline_mismatch')


def cuda_probe(torch):
    if (not torch.cuda.is_available() or torch.cuda.device_count()!=1
            or torch.cuda.get_device_name(0)!='Tesla T4' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0'):
        raise WorkerError('cuda_reference_mismatch')
    torch.manual_seed(1000)
    x=torch.arange(64,device='cuda',dtype=torch.float32).reshape(1,1,4,16)/64
    with torch.inference_mode():
        product=x @ x.transpose(-1,-2)
        output=torch.nn.functional.scaled_dot_product_attention(x,x,x,dropout_p=0.0)
    torch.cuda.synchronize()
    if not (torch.isfinite(product).all().item() and torch.isfinite(output).all().item()):
        raise WorkerError('cuda_probe_invalid')
    properties=torch.cuda.get_device_properties(0)
    return {'gpu':torch.cuda.get_device_name(0),'visible_devices':1,'cuda_visible_devices':'0',
            'vram_bytes':properties.total_memory,'compute_capability':list(torch.cuda.get_device_capability(0)),
            'torch_cuda_version':torch.version.cuda,'python':platform.python_version(),
            'finite_cuda_tensor':True,'finite_cuda_sdpa':True}


def generation_defaults(method):
    result={}
    for name,p in inspect.signature(method).parameters.items():
        if p.default is inspect.Parameter.empty:continue
        value=p.default
        if value is None or isinstance(value,(bool,int,str)) or isinstance(value,float) and math.isfinite(value):
            result[name]=value
        else:raise WorkerError('generation_settings_invalid')
    return result


def infer(torch,module,model_dir,output,profile,result):
    import soundfile as sf
    import perth
    result['model_files']=verify_model(model_dir,profile['model']['files'])
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    started=time.perf_counter()
    model=module.ChatterboxTurboTTS.from_local(model_dir,device='cuda',nano=True)
    torch.cuda.synchronize();result['load_s']=time.perf_counter()-started
    if model.conds is None or model.model_label!='Nano':
        raise WorkerError('model_conditioning_invalid')
    real=getattr(perth,'PerthImplicitWatermarker',None)
    if not isinstance(real,type) or type(model.watermarker) is not real or not real.__module__.startswith('perth.'):
        raise WorkerError('real_perth_required')
    result['watermarker_class']=real.__module__+'.'+real.__name__
    result['generation_defaults']=generation_defaults(model.generate)
    result['sample_rate']=model.sr
    for i,text in enumerate((WARMUP,)+TEXTS):
        torch.manual_seed(1000+i);torch.cuda.synchronize();started=time.perf_counter()
        with torch.inference_mode():wav=model.generate(text)
        torch.cuda.synchronize();seconds=time.perf_counter()-started
        if wav.ndim not in (1,2) or wav.numel()!=wav.shape[-1] or not torch.isfinite(wav).all().item():
            raise WorkerError('audio_invalid')
        duration=wav.shape[-1]/model.sr
        if not (math.isfinite(seconds) and seconds>0 and math.isfinite(duration) and 0<duration<=60):
            raise WorkerError('audio_invalid')
        row={'index':i-1,'seed':1000+i,'audio_s':duration,'generation_s':seconds,
             'rtf':seconds/duration,'cuda_peak_bytes':torch.cuda.max_memory_allocated()}
        if i==0:
            result['warmup_excluded']=row
            continue
        result['lines'].append(row)
        audio=wav.detach().float().cpu().numpy().reshape(-1)
        if float(abs(audio).max())<=0:raise WorkerError('audio_invalid')
        filename=f'line_{i-1:03}.wav';target=output/filename
        if target.exists() or target.is_symlink():raise WorkerError('fresh_output_required')
        sf.write(target,audio,model.sr,subtype='PCM_16')
        with wave.open(str(target),'rb') as saved:
            channels,width,rate,frames=saved.getnchannels(),saved.getsampwidth(),saved.getframerate(),saved.getnframes()
        if channels!=1 or width!=2 or rate!=model.sr or frames!=len(audio):raise WorkerError('audio_invalid')
        row['file']={'name':filename,'sha256':digest_file(target),'bytes':target.stat().st_size,
                     'format':'WAV','subtype':'PCM_16','channels':channels,'sample_rate':rate,'frames':frames}
        try:score=float(model.watermarker.get_watermark(audio,sample_rate=model.sr))
        except Exception:
            row['watermark']={'status':'unavailable'}
            raise WorkerError('watermark_unavailable') from None
        record_watermark(row,score,profile['fixture']['baseline_watermark_scores'][i-1])
    seconds=sum(row['generation_s'] for row in result['lines'])
    duration=sum(row['audio_s'] for row in result['lines'])
    result.update(total_generation_s=seconds,total_audio_s=duration,rtf=seconds/duration,
                  cuda_peak_bytes=torch.cuda.max_memory_allocated())


def run(args):
    result={'schema_version':1,'kind':'voxshift-eager-'+args.mode,'status':'running',
            'source_revision':SOURCE_REVISION,'model_revision':MODEL_REVISION,'model_id':MODEL_ID,
            'owner_decision':'D-95','voice':'built-in','labels':['AI-generated TTS test'],
            'lines':[],'production_cleared':False,'inference_run':False}
    started=time.monotonic();output=Path(args.output)
    filename='probe.json' if args.mode=='probe' else 'worker.json'
    try:
        if platform.system()!='Linux' or not Path('/kaggle/working').is_dir() or platform.python_version()!='3.11.16':
            raise WorkerError('kaggle_python_required')
        if output.is_symlink() or output.parent!=Path('/kaggle/working') or (output/filename).exists():
            raise WorkerError('fresh_output_required')
        output.mkdir(exist_ok=True)
        profile=json.loads(Path(args.profile).read_text());validate_profile(profile)
        result['profile_sha256']=digest_file(args.profile)
        result['worker_sha256']=digest_file(__file__)
        result['text_set_sha256']=profile['fixture']['text_set_sha256']
        result['versions']=verify_distributions(profile)
        if any(n=='torch' or n.startswith('torch.') or n=='triton' or n.startswith('triton.') for n in sys.modules):
            raise WorkerError('unexpected_preloaded_ml')
        if importlib.util.find_spec('triton') is not None:raise WorkerError('triton_importable')
        source_spec=importlib.util.find_spec('chatterbox')
        if source_spec is None or not source_spec.origin:raise WorkerError('source_package_missing')
        source_manifest=json.loads(Path(args.source_manifest).read_text())
        result['source_files']=verify_source(Path(source_spec.origin).parent,source_manifest)
        result['source_manifest_sha256']=digest_file(args.source_manifest)
        with offline_guard() as network,eager_guard() as compiler:
            result['network']=network;result['compiler']=compiler
            # Exclusions are enforced by failing their imports, not substitute modules.
            for name in ('gradio','pykakasi','spacy_pkuseg'):sys.modules[name]=None
            import torch
            import chatterbox.tts_turbo as module
            result['hardware']=cuda_probe(torch)
            result['hardware']['free_scratch_bytes']=shutil.disk_usage('/tmp').free
            if args.mode=='infer':
                if args.model_dir is None:raise WorkerError('model_manifest_invalid')
                result['inference_run']=True
                infer(torch,module,Path(args.model_dir),output,profile,result)
            if network['blocked_calls'] or compiler['compiler_attempts']:
                raise WorkerError('guard_attempt_detected')
        result['status']='completed'
    except Exception as error:
        result.update(status='failed',**failure_details(error))
    result['total_seconds']=round(time.monotonic()-started,6)
    if output.is_dir() and output.parent==Path('/kaggle/working') and not output.is_symlink():
        write_json(output/filename,result)
    print(json.dumps({'mode':args.mode,'status':result['status'],'error':result.get('error')}),flush=True)
    return 0 if result['status']=='completed' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('probe','infer'),required=True)
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--model-dir',type=Path)
    try:return run(p.parse_args())
    except Exception:
        print(json.dumps({'status':'failed','error':'worker_unexpected_failure'}),flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())

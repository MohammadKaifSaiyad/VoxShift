#!/usr/bin/env python3
"""D-96 offline Chatterbox Multilingual V3 worker (tr/en, built-in voice).

Adapted from the completed D-95 Nano worker. ML imports occur only in the remote entry path.
"""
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
import types
import unicodedata
import wave

SOURCE_REVISION = '5de7a54aa4e5e2baadb0182dde554908b48b85c2'
MODEL_REVISION = '5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18'
MODEL_ID = 'ResembleAI/chatterbox'
LOADER = 'ChatterboxMultilingualTTS.from_local(path, device="cuda", t3_model="v3")'
T3_FILE = 't3_mtl23ls_v3.safetensors'
VOCAB_FILE = 'grapheme_mtl_merged_expanded_v1.json'
MODEL_FILES = frozenset(('conds.pt', VOCAB_FILE, 's3gen.pt', T3_FILE, 've.pt'))
OVERLAY_TARGET = 'chatterbox/models/tokenizers/tokenizer.py'
RUNTIME_PROFILE_PATH = 'docs/proposals/2026-11-07-eager-tts-trial.json'
LABEL = 'AI-generated TTS test'
EXCLUDED = frozenset(('triton', 'gradio', 'pykakasi', 'spacy-pkuseg'))
# Self-authored synthetic fixture. English and warmup are the D-91/D-95 lines; text is never logged or returned.
TEXTS = ('The morning train will arrive at the next platform.',
         'Please put the blue folder beside the window.',
         'We can finish the drawing after lunch.')
TEXTS_TR = ('Bugün hava çok güzel, dışarıda yürüyüş yapmak istiyorum.',
            'Işıklar söndüğünde küçük şehir sessizliğe büründü.',
            'Öğleden sonra çay içip eski günlerden konuştuk.')
WARMUP = 'This is a short warm up before the timed measurements.'
WARMUP_SEED = 1000
# (explicit language_id, measured seeds, lines); measured in this order after one English warmup.
FIXTURE = (('en', (1001, 1002, 1003), TEXTS), ('tr', (2001, 2002, 2003), TEXTS_TR))
# Names MTLTokenizer must no longer reach (the reviewed generator's FORBIDDEN_NAMES plus the removed attribute).
FORBIDDEN_TOKENIZER_NAMES = frozenset(('ChineseCangjieConverter', 'hiragana_normalize', 'add_hebrew_diacritics',
                                       'korean_normalize', 'add_russian_stress', 'hf_hub_download',
                                       'cangjie_converter'))
ERRORS = frozenset('''hidden_network_attempt compiler_execution_attempt
source_manifest_invalid source_file_set_mismatch source_hash_mismatch
source_symlink_rejected model_manifest_invalid model_file_set_mismatch
model_hash_mismatch model_symlink_rejected dependency_inventory_mismatch
dependency_duplicate excluded_dependency_present owner_profile_invalid
fixture_identity_mismatch kaggle_python_required unexpected_preloaded_ml
triton_importable cuda_reference_mismatch cuda_probe_invalid
source_package_missing model_conditioning_invalid real_perth_required
generation_settings_invalid audio_invalid watermark_unavailable
watermark_nonfinite guard_attempt_detected
fresh_output_required output_budget_exceeded worker_unexpected_failure
tokenizer_overlay_invalid tokenizer_reference_present model_selector_mismatch
hub_call_attempt cangjie_call_attempt pkuseg_call_attempt guard_target_missing
reference_audio_attempt token_sequence_invalid'''.split())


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


def digest_file(path, algorithm='sha256', prefix=b''):
    digest = hashlib.new(algorithm, prefix)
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


def overlay_manifest(manifest, spec):
    """Expected installed sources: the reviewed manifest with exactly the one overlaid file changed."""
    name = 'models/tokenizers/tokenizer.py'
    try:
        valid=(isinstance(manifest,dict) and spec['installed_target']==OVERLAY_TARGET=='chatterbox/'+name
               and manifest[name]==spec['required_installed_sha256_before_replacement']
               and re.fullmatch('[0-9a-f]{64}',spec['overlay_sha256']) is not None
               and spec['overlay_sha256']!=manifest[name])
    except (KeyError,TypeError):
        valid=False
    if not valid:
        raise WorkerError('tokenizer_overlay_invalid')
    return {**manifest,name:spec['overlay_sha256']}


def code_references(code):
    """Forbidden names reachable from a code object, without executing it."""
    found=set()
    def walk(item):
        found.update(FORBIDDEN_TOKENIZER_NAMES.intersection(item.co_names+item.co_varnames+item.co_freevars))
        for constant in item.co_consts:
            if isinstance(constant,types.CodeType):walk(constant)
    walk(code)
    return sorted(found)


def tokenizer_references(cls):
    """Model-free proof that MTLTokenizer no longer reaches the Chinese converter or other removed paths."""
    codes=[getattr(getattr(value,'__func__',value),'__code__',None) for value in vars(cls).values()]
    codes=[code for code in codes if isinstance(code,types.CodeType)]
    if not isinstance(cls,type) or '__init__' not in vars(cls) or not codes:
        raise WorkerError('tokenizer_overlay_invalid')
    return sorted({name for code in codes for name in code_references(code)})


def model_records(profile):
    """LFS files: full SHA256. The one non-LFS vocabulary: byte size and git blob SHA-1."""
    try:
        records={}
        for item in profile['model']['files']:
            lfs=item['upstream_lfs_sha256']
            if lfs is None:
                if item['path']!=VOCAB_FILE:raise WorkerError('model_manifest_invalid')
                records[item['path']]={'bytes':item['bytes'],'git_blob_sha1':item['git_blob_sha1']}
            else:
                if item['path']==VOCAB_FILE:raise WorkerError('model_manifest_invalid')
                records[item['path']]={'bytes':item['bytes'],'sha256':lfs}
        if set(records)!=MODEL_FILES or len(profile['model']['files'])!=len(MODEL_FILES):
            raise WorkerError('model_manifest_invalid')
    except (KeyError,TypeError):
        raise WorkerError('model_manifest_invalid') from None
    return records


def _valid_model_record(record):
    if not isinstance(record,dict) or not isinstance(record.get('bytes'),int) or isinstance(record['bytes'],bool) \
            or not 0<record['bytes']<=2*1024**3 or ('sha256' in record)==('git_blob_sha1' in record):
        return False
    key,size=('sha256',64) if 'sha256' in record else ('git_blob_sha1',40)
    return isinstance(record[key],str) and re.fullmatch('[0-9a-f]{%d}'%size,record[key]) is not None


def verify_model(root, files):
    root = Path(root)
    if (not isinstance(files,dict) or not 1<=len(files)<=32
            or any(not _valid_name(n) or '/' in n or not _valid_model_record(v)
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
        if path.stat().st_size!=record['bytes']:
            raise WorkerError('model_hash_mismatch')
        actual=digest_file(path)
        if 'sha256' in record:
            if actual!=record['sha256']:
                raise WorkerError('model_hash_mismatch')
            result[name]={'bytes':record['bytes'],'sha256':actual,'identity':'sha256'}
        else:
            # git blob SHA-1 = sha1(b"blob <len>\0" + data); the computed SHA256 is recorded, not pinned.
            if digest_file(path,'sha1',b'blob %d\0'%record['bytes'])!=record['git_blob_sha1']:
                raise WorkerError('model_hash_mismatch')
            result[name]={'bytes':record['bytes'],'sha256':actual,'git_blob_sha1':record['git_blob_sha1'],
                          'identity':'size_and_git_blob_sha1','sha256_recorded_not_pinned':True}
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


def text_set_sha256(lines):
    """Same scheme as the D-91/D-95 fixture: SHA256 of the UTF-8 lines joined by one newline."""
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def clip_plan():
    """(kind, language_id, measured index, seed) in execution order; kind is 'warmup' or the language."""
    return [('warmup','en',None,WARMUP_SEED)]+[(language,language,index,seed)
            for language,seeds,_ in FIXTURE for index,seed in enumerate(seeds)]


def validate_profile(profile, base, base_sha256):
    """profile: the D-96 V3 profile. base: the D-95 runtime profile it reuses unchanged, by SHA256."""
    try:
        evidence=profile['evidence_inputs'][0]
        valid=(profile['owner_approved'] is True and profile['owner_decision']=='D-96'
               and evidence['path']==RUNTIME_PROFILE_PATH and evidence['sha256']==base_sha256
               and base['owner_approved'] is True and base['owner_decision']=='D-95'
               and profile['policy']['new_runtime_components']==[]
               and base['policy']['triton_omission_approved'] is True
               and len(base['policy']['additional_gcc_components'])==4
               and all(x['owner_scope_approved'] is True for x in base['policy']['additional_gcc_components'])
               and profile['runtime']['chatterbox_source']==base['runtime']['chatterbox_source']
               and profile['runtime']['chatterbox_source']['revision']==SOURCE_REVISION
               and profile['runtime']['python_version']=='3.11.16'==base['runtime']['python_version']
               and profile['runtime']['tokenizer_overlay']['installed_target']==OVERLAY_TARGET
               and profile['runtime']['tokenizer_overlay']['languages']==['tr','en']
               and profile['model']['model_id']==MODEL_ID and profile['model']['revision']==MODEL_REVISION
               and profile['model']['loader']==LOADER
               and len(profile['model']['files'])==5
               and profile['fixture']['voice']=='built-in conds.pt' and profile['fixture']['cloning'] is False
               and profile['fixture']['external_media'] is False)
    except (KeyError,TypeError,IndexError):
        valid=False
    if not valid:
        raise WorkerError('owner_profile_invalid')
    fixture=profile['fixture'];keys={'en':'english','tr':'turkish'}
    try:
        matched=(fixture['warmup_seed']==WARMUP_SEED and fixture['labels']==[LABEL]
                 and fixture['watermark_baseline'] is None      # V3 has no baseline; none may be invented
                 and base['fixture']['warmup_text_sha256']==hashlib.sha256(WARMUP.encode()).hexdigest()
                 and all(unicodedata.is_normalized('NFC',line) for _,_,lines in FIXTURE for line in lines)
                 and all(len(lines)==len(seeds)==3 and fixture[keys[language]]['measured_seeds']==list(seeds)
                         # A null (unpinned) hash never matches.
                         and fixture[keys[language]]['text_set_sha256']==text_set_sha256(lines)
                         for language,seeds,lines in FIXTURE))
    except (KeyError,TypeError):
        matched=False
    if not matched:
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


@contextlib.contextmanager
def call_guard():
    """Refuse and count hub, Cangjie and pkuseg use. Entered after (stacked on) the eager guard.

    Yields (state, protect); protect(owner, names, key, code) replaces existing callables only.
    """
    state={'hub_calls':0,'cangjie_calls':0,'pkuseg_imports':0};saved=[]
    outer_import=builtins.__import__
    outer_module=importlib.import_module
    def denier(key,code):
        def deny(*_args,**_kwargs):
            state[key]+=1
            raise WorkerError(code)
        return deny
    def protect(owner,names,key,code):
        for name in names:
            if not callable(getattr(owner,name,None)):
                raise WorkerError('guard_target_missing')
            saved.append((owner,name,getattr(owner,name)));setattr(owner,name,denier(key,code))
    refuse_pkuseg=denier('pkuseg_imports','pkuseg_call_attempt')
    def is_pkuseg(name):return isinstance(name,str) and name.split('.')[0] in ('spacy_pkuseg','pkuseg')
    def guarded_import(name,globals=None,locals=None,fromlist=(),level=0):
        if level==0 and is_pkuseg(name):refuse_pkuseg()
        return outer_import(name,globals,locals,fromlist,level)
    def guarded_module(name,package=None):
        if is_pkuseg(name):refuse_pkuseg()
        return outer_module(name,package)
    try:
        builtins.__import__=guarded_import
        importlib.import_module=guarded_module
        yield state,protect
    finally:
        builtins.__import__=outer_import
        importlib.import_module=outer_module
        for owner,name,value in reversed(saved):setattr(owner,name,value)


def record_watermark(row,score):
    """V3 has no baseline: require a finite real-detector score and record it; never judge it here."""
    if not math.isfinite(score):
        row['watermark']={'status':'nonfinite'}
        raise WorkerError('watermark_nonfinite')
    row['watermark']={'status':'finite_recorded','raw_score':score,'equals_one':score==1.0,
                      'baseline_available':False,'production_threshold_established':False}


def token_digest(ids):
    """Count and SHA256 of the comma-joined decimal token IDs; the text itself is never recorded."""
    if (not isinstance(ids,list) or not 1<=len(ids)<=4096
            or any(type(value) is not int or value<0 for value in ids)):
        raise WorkerError('token_sequence_invalid')
    return {'token_count':len(ids),
            'token_ids_sha256':hashlib.sha256(','.join(map(str,ids)).encode('ascii')).hexdigest()}


def record_loads(original,model_dir,loads):
    """Wrap the loader module's safetensors entry: only the pinned V3 T3 file, from the verified folder, once."""
    root=Path(model_dir).resolve()
    def load(path,*args,**kwargs):
        target=Path(path)
        if target.name!=T3_FILE or target.resolve().parent!=root or loads:
            loads.append('rejected')
            raise WorkerError('model_selector_mismatch')
        loads.append(target.name)
        return original(path,*args,**kwargs)
    return load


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


def check_tokenizer(module,tokenizer_module,source_root,result):
    """Model-free: the imported tokenizer is the verified overlay file and no longer reaches removed paths."""
    cls=getattr(tokenizer_module,'MTLTokenizer',None)
    target=Path(source_root)/'models/tokenizers/tokenizer.py'
    origin=getattr(tokenizer_module,'__file__',None)
    if (not isinstance(cls,type) or getattr(module,'MTLTokenizer',None) is not cls
            or not isinstance(origin,str) or Path(origin).resolve()!=target.resolve()):
        raise WorkerError('tokenizer_overlay_invalid')
    references=tokenizer_references(cls)
    result['tokenizer_overlay'].update(converter_references=references,overlay_active=not references)
    if references:
        raise WorkerError('tokenizer_reference_present')
    table=getattr(module,'MULTILINGUAL_T3_MODELS',None);resolver=getattr(module,'_resolve_multilingual_t3_model',None)
    selected=table.get('v3') if isinstance(table,dict) else None
    result['t3_selector_file']=selected if isinstance(selected,str) and len(selected)<=64 else None
    if selected!=T3_FILE or not callable(resolver) or resolver('v3')!=T3_FILE:
        raise WorkerError('model_selector_mismatch')


def infer(torch,module,tokenizer_module,model_dir,output,profile,result):
    import soundfile as sf
    import perth
    result['model_files']=verify_model(model_dir,model_records(profile))
    # Selector proof, three independent layers: the verified folder holds no other T3 file, the pinned
    # table maps "v3" to the pinned name, and the loader's safetensors entry is recorded and restricted.
    table=getattr(module,'MULTILINGUAL_T3_MODELS',None);original=getattr(module,'load_safetensors',None)
    if not isinstance(table,dict) or table.get('v3')!=T3_FILE or not callable(original):
        raise WorkerError('model_selector_mismatch')
    loads=[];module.load_safetensors=record_loads(original,model_dir,loads)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    started=time.perf_counter()
    try:
        model=module.ChatterboxMultilingualTTS.from_local(model_dir,device='cuda',t3_model='v3')
    finally:
        module.load_safetensors=original
    torch.cuda.synchronize();result['load_s']=time.perf_counter()-started
    if loads!=[T3_FILE]:
        raise WorkerError('model_selector_mismatch')
    result.update(loaded_t3_file=T3_FILE,t3_selector='v3',safetensors_loads=list(loads))
    if model.conds is None:
        raise WorkerError('model_conditioning_invalid')
    if type(model.tokenizer) is not tokenizer_module.MTLTokenizer or hasattr(model.tokenizer,'cangjie_converter'):
        raise WorkerError('tokenizer_overlay_invalid')
    # Built-in voice only: any attempt to build conditionals from reference audio is refused and counted.
    reference={'attempts':0}
    def refuse_reference(*_args,**_kwargs):
        reference['attempts']+=1
        raise WorkerError('reference_audio_attempt')
    model.prepare_conditionals=refuse_reference
    real=getattr(perth,'PerthImplicitWatermarker',None)
    if not isinstance(real,type) or type(model.watermarker) is not real or not real.__module__.startswith('perth.'):
        raise WorkerError('real_perth_required')
    result['watermarker_class']=real.__module__+'.'+real.__name__
    result['generation_defaults']=generation_defaults(model.generate)
    if result['generation_defaults'].get('audio_prompt_path',False) is not None:
        raise WorkerError('generation_settings_invalid')
    result['effective_settings']={'device':'cuda','t3_model':'v3','language_ids':[x[0] for x in FIXTURE],
                                  'audio_prompt_path':None,'overrides':{}}
    result['sample_rate']=model.sr
    texts={language:lines for language,_,lines in FIXTURE}
    for kind,language,index,seed in clip_plan():
        text=WARMUP if kind=='warmup' else texts[language][index]
        tokens=model.tokenizer.text_to_tokens(module.punc_norm(text),language_id=language)
        counted=token_digest([int(value) for value in tokens.reshape(-1).tolist()])
        torch.manual_seed(seed);torch.cuda.synchronize();started=time.perf_counter()
        with torch.inference_mode():wav=model.generate(text,language_id=language)
        torch.cuda.synchronize();seconds=time.perf_counter()-started
        if wav.ndim not in (1,2) or wav.numel()!=wav.shape[-1] or not torch.isfinite(wav).all().item():
            raise WorkerError('audio_invalid')
        duration=wav.shape[-1]/model.sr
        if not (math.isfinite(seconds) and seconds>0 and math.isfinite(duration) and 0<duration<=60):
            raise WorkerError('audio_invalid')
        row={'language':language,'index':index,'seed':seed,'audio_s':duration,'generation_s':seconds,
             'rtf':seconds/duration,'cuda_peak_bytes':torch.cuda.max_memory_allocated(),**counted}
        if kind=='warmup':
            result['warmup_excluded']=row
            continue
        row['label']=LABEL
        result['lines'].append(row)
        audio=wav.detach().float().cpu().numpy().reshape(-1)
        if float(abs(audio).max())<=0:raise WorkerError('audio_invalid')
        filename=f'{language}_line_{index:03}.wav';target=output/filename
        if target.exists() or target.is_symlink():raise WorkerError('fresh_output_required')
        sf.write(target,audio,model.sr,subtype='PCM_16')
        with wave.open(str(target),'rb') as saved:
            channels,width,rate,frames=saved.getnchannels(),saved.getsampwidth(),saved.getframerate(),saved.getnframes()
        if channels!=1 or width!=2 or rate!=model.sr or frames!=len(audio):raise WorkerError('audio_invalid')
        row['file']={'name':filename,'sha256':digest_file(target),'bytes':target.stat().st_size,'label':LABEL,
                     'format':'WAV','subtype':'PCM_16','channels':channels,'sample_rate':rate,'frames':frames}
        try:score=float(model.watermarker.get_watermark(audio,sample_rate=model.sr))
        except Exception:
            row['watermark']={'status':'unavailable'}
            raise WorkerError('watermark_unavailable') from None
        record_watermark(row,score)
    if reference['attempts']:
        raise WorkerError('reference_audio_attempt')
    result.update(voice='built-in conds.pt',reference_audio_used=False,languages={})
    for language,_,_ in FIXTURE:
        rows=[row for row in result['lines'] if row['language']==language]
        seconds=sum(row['generation_s'] for row in rows);duration=sum(row['audio_s'] for row in rows)
        result['languages'][language]={'lines':len(rows),'generation_s':seconds,'audio_s':duration,'rtf':seconds/duration}
    equal=sum(row['watermark']['equals_one'] for row in result['lines'])
    # No threshold is invented: any score other than 1.0 leaves watermark acceptance open for review.
    result['watermark_summary']={'baseline_available':False,'measured':len(result['lines']),'equal_to_one':equal,
                                 'acceptance':'open_for_owner_review'}
    seconds=sum(row['generation_s'] for row in result['lines'])
    duration=sum(row['audio_s'] for row in result['lines'])
    result.update(total_generation_s=seconds,total_audio_s=duration,rtf=seconds/duration,
                  cuda_peak_bytes=torch.cuda.max_memory_allocated())


def run(args):
    result={'schema_version':1,'kind':'voxshift-v3-'+args.mode,'status':'running',
            'source_revision':SOURCE_REVISION,'model_revision':MODEL_REVISION,'model_id':MODEL_ID,
            'owner_decision':'D-96','voice':'built-in conds.pt','labels':[LABEL],
            'lines':[],'production_cleared':False,'inference_run':False}
    started=time.monotonic();output=Path(args.output)
    filename='probe.json' if args.mode=='probe' else 'worker.json'
    try:
        if platform.system()!='Linux' or not Path('/kaggle/working').is_dir() or platform.python_version()!='3.11.16':
            raise WorkerError('kaggle_python_required')
        if output.is_symlink() or output.parent!=Path('/kaggle/working') or (output/filename).exists():
            raise WorkerError('fresh_output_required')
        output.mkdir(exist_ok=True)
        profile=json.loads(Path(args.profile).read_bytes());base=json.loads(Path(args.runtime_profile).read_bytes())
        result['runtime_profile_sha256']=digest_file(args.runtime_profile)
        validate_profile(profile,base,result['runtime_profile_sha256'])
        result['profile_sha256']=digest_file(args.profile)
        result['worker_sha256']=digest_file(__file__)
        result['text_set_sha256']={language:text_set_sha256(lines) for language,_,lines in FIXTURE}
        result['versions']=verify_distributions(base)
        if any(n=='torch' or n.startswith('torch.') or n=='triton' or n.startswith('triton.') for n in sys.modules):
            raise WorkerError('unexpected_preloaded_ml')
        if importlib.util.find_spec('triton') is not None:raise WorkerError('triton_importable')
        source_spec=importlib.util.find_spec('chatterbox')
        if source_spec is None or not source_spec.origin:raise WorkerError('source_package_missing')
        source_root=Path(source_spec.origin).parent
        source_manifest=json.loads(Path(args.source_manifest).read_text())
        overlay=profile['runtime']['tokenizer_overlay']
        # Exactly one deliberate difference from the reviewed manifest: the overlaid tokenizer file.
        result['source_files']=verify_source(source_root,overlay_manifest(source_manifest,overlay))
        result['source_manifest_sha256']=digest_file(args.source_manifest)
        result['tokenizer_overlay']={'installed_target':OVERLAY_TARGET,'languages':['tr','en'],
            'upstream_sha256':overlay['required_installed_sha256_before_replacement'],
            'installed_sha256':result['source_files']['models/tokenizers/tokenizer.py'],
            'manifest_differences':1,'overlay_active':False}
        with offline_guard() as network,eager_guard() as compiler,call_guard() as (calls,protect):
            result['network']=network;result['compiler']=compiler;result['guarded_calls']=calls
            # Exclusions are enforced by failing their imports, not substitute modules.
            for name in ('gradio','pykakasi','spacy_pkuseg'):sys.modules[name]=None
            import torch
            import huggingface_hub
            import chatterbox.mtl_tts as module
            import chatterbox.models.tokenizers.tokenizer as tokenizer_module
            protect(huggingface_hub,('hf_hub_download','snapshot_download'),'hub_calls','hub_call_attempt')
            protect(module,('snapshot_download',),'hub_calls','hub_call_attempt')
            protect(tokenizer_module,('hf_hub_download',),'hub_calls','hub_call_attempt')
            protect(tokenizer_module,('ChineseCangjieConverter',),'cangjie_calls','cangjie_call_attempt')
            check_tokenizer(module,tokenizer_module,source_root,result)
            result['hardware']=cuda_probe(torch)
            result['hardware']['free_scratch_bytes']=shutil.disk_usage('/tmp').free
            if args.mode=='infer':
                if args.model_dir is None:raise WorkerError('model_manifest_invalid')
                result['inference_run']=True
                infer(torch,module,tokenizer_module,Path(args.model_dir),output,profile,result)
            if network['blocked_calls'] or compiler['compiler_attempts'] or any(calls.values()):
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
    p.add_argument('--runtime-profile',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--model-dir',type=Path)
    try:return run(p.parse_args())
    except Exception:
        print(json.dumps({'status':'failed','error':'worker_unexpected_failure'}),flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())

#!/usr/bin/env python3
"""Read two pinned OpenMP binaries as data on Kaggle; never load or execute them."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import zipfile

ARTIFACTS = (
    {'name': 'torch.whl', 'bytes': 766715424,
     'url': 'https://files.pythonhosted.org/packages/78/a9/97cbbc97002fff0de394a2da2cdfa859481fdca36996d7bd845d50aa9d8d/torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl',
     'sha256': '7979834102cd5b7a43cc64e87f2f3b14bd0e1458f06e9f88ffa386d07c7446e1'},
    {'name': 'libgomp.rpm', 'bytes': 162384,
     'url': 'https://vault.centos.org/7.9.2009/os/x86_64/Packages/libgomp-4.8.5-44.el7.x86_64.rpm',
     'sha256': 'ff6bf383a58e6a53b3ad221d5a41bb71ce18345c17b38ff05775b11df298b76c'},
)
TORCH_MEMBER = 'torch/lib/libgomp-a34b3233.so.1'
TORCH_LIBRARY_SHA = 'aa9c09dd9d3b8f42b355048284f2894f1b4023f676843a69084276e754914206'
RPM_LIBRARY_SHA = 'a34b323345bf3adaaf328c7b59be88cd8b197718c318847ed4be7e7b473747d0'
MAX_DOWNLOAD = 1024**3
MAX_LIBRARY = 2*1024**2


class AuditError(Exception):
    pass


def require_remote(system, working):
    if system != 'Linux' or working != Path('/kaggle/working') or not working.is_dir():
        raise AuditError('kaggle_linux_required')


def write_new_json(path, value):
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(raw)>1024**2:
        raise AuditError('report_budget_exceeded')
    with path.open('xb') as stream: stream.write(raw)


def wheel_member(path, expected):
    with zipfile.ZipFile(path) as archive:
        rows=[x for x in archive.infolist() if x.filename==TORCH_MEMBER]
        if len(rows)!=1 or not 0<rows[0].file_size<=MAX_LIBRARY:
            raise AuditError('wheel_member_rejected')
        if (rows[0].external_attr >> 16) & 0o170000 == 0o120000:
            raise AuditError('wheel_symlink_rejected')
        with archive.open(rows[0]) as stream: raw=stream.read(MAX_LIBRARY+1)
        if len(raw)!=rows[0].file_size or hashlib.sha256(raw).hexdigest()!=expected:
            raise AuditError('wheel_member_hash_mismatch')
        return raw


def download(item, scratch, deadline, counter):
    target=scratch/item['name']; digest=hashlib.sha256(); size=0
    host=urlsplit(item['url']).hostname
    request=Request(item['url'],headers={'User-Agent':'VoxShift-Phase0-StaticAudit/1'})
    with urlopen(request,timeout=30) as response, target.open('xb') as stream:
        parsed=urlsplit(response.url)
        if parsed.scheme!='https' or parsed.hostname!=host or parsed.username or parsed.password:
            raise AuditError('download_redirect_rejected')
        while True:
            if time.monotonic()>deadline: raise AuditError('audit_deadline_exceeded')
            raw=response.read(1024**2)
            if not raw: break
            size+=len(raw);counter[0]+=len(raw)
            if size>item['bytes'] or counter[0]>MAX_DOWNLOAD:
                raise AuditError('download_size_exceeded')
            if shutil.disk_usage(scratch).free<1024**3:
                raise AuditError('scratch_space_exhausted')
            digest.update(raw);stream.write(raw)
    if size!=item['bytes'] or digest.hexdigest()!=item['sha256']:
        raise AuditError('archive_hash_mismatch')
    return target, {**item,'full_hash_verified':True}


def main():
    require_remote(platform.system(),Path('/kaggle/working'))
    from compare_elf import rpm_member, compare_elf, AuditError as ParserError
    output=Path('/kaggle/working/voxshift-binary-audit')
    output.mkdir(exist_ok=False)
    result={'schema_version':1,'kind':'voxshift-static-openmp-comparison',
            'status':'running','binary_execution':False,'model_inference':False,
            'package_installation':False,'scope_approved':False,'artifacts':[],
            'cleanup_completed':False,'parser_sha256':hashlib.sha256(Path(__file__).with_name('compare_elf.py').read_bytes()).hexdigest(),
            'limitations':['No RPM GPG signature check or independent reproduction of the upstream wheel build.',
                           'Section/build-ID matches are evidence, not a complete byte-for-byte repair reconstruction or license approval.']}
    scratch=None;count=[0];started=time.monotonic()
    try:
        if shutil.disk_usage('/tmp').free<2*1024**3:
            raise AuditError('two_gib_free_scratch_required')
        scratch=Path(tempfile.mkdtemp(prefix='voxshift-binary-audit-',dir='/tmp'))
        paths=[]
        for item in ARTIFACTS:
            path,receipt=download(item,scratch,started+900,count)
            paths.append(path);result['artifacts'].append(receipt)
            print(json.dumps({'stage':'archive_verified','artifact':item['name']}),flush=True)
        original=rpm_member(paths[1].read_bytes())
        if hashlib.sha256(original).hexdigest()!=RPM_LIBRARY_SHA:
            raise AuditError('rpm_member_hash_mismatch')
        vendored=wheel_member(paths[0],TORCH_LIBRARY_SHA)
        result['original']={'bytes':len(original),'sha256':hashlib.sha256(original).hexdigest()}
        result['vendored']={'bytes':len(vendored),'sha256':hashlib.sha256(vendored).hexdigest()}
        result['comparison']=compare_elf(original,vendored)
        result['status']='completed'
    except (AuditError,ParserError) as error:
        result.update(status='failed',error=str(error))
    except Exception as error:
        result.update(status='failed',error='audit_unexpected_failure',error_type=type(error).__name__)
    finally:
        if scratch:
            shutil.rmtree(scratch,ignore_errors=True)
            result['cleanup_completed']=not scratch.exists()
            if not result['cleanup_completed']: result.update(status='failed',error='cleanup_failed')
        result['download_bytes']=count[0];result['total_seconds']=round(time.monotonic()-started,3)
        write_new_json(output/'comparison.json',result)
    print(json.dumps({'status':result['status'],'seconds':result['total_seconds']}))
    return 0 if result['status']=='completed' else 1


if __name__=='__main__': raise SystemExit(main())

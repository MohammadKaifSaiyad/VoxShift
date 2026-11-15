#!/usr/bin/env python3
"""Package reviewed audit sources and D-94 evidence for a private Kaggle run."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def prepare(target, owner, sources):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,49}', owner):
        raise ValueError('Invalid notebook owner')
    if set(sources) != {'run_audit.py', 'collect_env.py', 'd94-evidence.json'}:
        raise ValueError('Unexpected source files')
    if any(not isinstance(s, str) for s in sources.values()) or sum(len(s.encode()) for s in sources.values()) > 512 * 1024:
        raise ValueError('Invalid source size')
    policy = json.loads(sources['d94-evidence.json'])
    packages = policy.get('packages', [])
    names = {p.get('name', '') for p in packages}
    if (len(packages) != 14 or len(names) != 14 or 'numpy' not in names
            or sum(n.startswith('nvidia-') for n in names) != 13
            or any(p.get('policy_exception_approved') is not True for p in packages)):
        raise ValueError('D-94 approved evidence is required')
    for name in ('run_audit.py', 'collect_env.py'):
        compile(sources[name], name, 'exec')
    code = '''import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile

SOURCES = __SOURCES__

def main():
    if platform.system() != "Linux" or not Path("/kaggle").is_dir():
        raise RuntimeError("Kaggle execution required")
    output = Path("/kaggle/working/voxshift-env-audit")
    if output.exists():
        raise RuntimeError("Fresh output required")
    root = Path(tempfile.mkdtemp(prefix="voxshift-audit-source-", dir="/tmp"))
    result = {"schema_version": 1, "kind": "voxshift-audit-launcher",
              "modules": {k: hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()},
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        for name, source in SOURCES.items():
            (root / name).write_text(source)
        command = [sys.executable, "-S", str(root / "run_audit.py"),
                   "--output", str(output), "--policy", str(root / "d94-evidence.json"),
                   "--collector", str(root / "collect_env.py")]
        process = subprocess.Popen(command, start_new_session=True)
        try:
            result["returncode"] = process.wait(timeout=1170)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            result.update({"returncode": 1, "error": "launcher_timeout"})
        return result["returncode"]
    finally:
        shutil.rmtree(root)
        result["source_scratch_removed"] = not root.exists()
        output.mkdir(parents=True, exist_ok=True)
        (output / "launcher.json").write_text(json.dumps(result, indent=2) + "\\n")

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        raise SystemExit(1)
'''.replace('__SOURCES__', repr(sources))
    compile(code, 'run.py', 'exec')
    metadata = {'id': owner + '/voxshift-env-audit', 'title': 'voxshift-env-audit',
                'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
                'enable_internet': True, 'dataset_sources': [], 'competition_sources': [],
                'model_sources': [], 'kernel_sources': []}
    receipt = {'notebook': metadata['id'], 'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
               'modules': {k: hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target / 'run.py').write_text(code)
    (target / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (target / 'source-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sources = {name: (root / name).read_text() for name in ('run_audit.py', 'collect_env.py')}
    sources['d94-evidence.json'] = (root.parents[2] / 'docs/audits/2026-11-02-runtime-license-evidence.json').read_text()
    print(json.dumps(prepare(args.output, args.owner, sources)))


if __name__ == '__main__': main()

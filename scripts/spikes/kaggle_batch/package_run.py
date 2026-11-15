#!/usr/bin/env python3
"""Package only the synthetic Phase 0 experiment for a private Kaggle run."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def prepare(target, owner, mode, sources, checkpoint_sha256=None):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,49}", owner):
        raise ValueError("Invalid notebook owner")
    if mode not in ("start", "resume"):
        raise ValueError("Invalid experiment mode")
    if mode == "resume" and not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256 or ""):
        raise ValueError("Resume requires the independently verified checkpoint checksum")
    if set(sources) != {"smoke.py", "batch_protocol.py", "run_batch.py"}:
        raise ValueError("Unexpected source modules")
    # Kaggle scripts upload one code file. Materialize only these reviewed modules
    # remotely so the isolated subprocess can execute the same runner by path.
    code = '''import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

SOURCES = __SOURCES__
MODE = __MODE__
CHECKPOINT_SHA256 = __CHECKSUM__

def main():
    if platform.system() != "Linux" or not Path("/kaggle").is_dir():
        raise RuntimeError("This experiment runs only on Kaggle")
    root = Path(tempfile.mkdtemp(prefix="voxshift-batch-source-", dir="/tmp"))
    for name, source in SOURCES.items():
        (root / name).write_text(source)
    command = [sys.executable, str(root / "run_batch.py"), "--output",
               "/kaggle/working/voxshift-batch", "--stop-after", "6"]
    if MODE == "resume":
        matches = [p for p in Path("/kaggle/input").rglob("checkpoint.zip")
                   if p.is_file() and not p.is_symlink() and p.stat().st_size <= 64 * 1024 ** 2
                   and hashlib.sha256(p.read_bytes()).hexdigest() == CHECKPOINT_SHA256]
        if len(matches) != 1:
            raise RuntimeError("Exactly one verified checkpoint input is required")
        command += ["--resume-bundle", str(matches[0]),
                    "--expected-bundle-sha256", CHECKPOINT_SHA256]
    return subprocess.call(command)

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        raise SystemExit(1)
'''.replace("__SOURCES__", repr(sources)).replace("__MODE__", repr(mode)).replace("__CHECKSUM__", repr(checkpoint_sha256))
    compile(code, "run.py", "exec")
    name = "voxshift-batch-" + mode
    metadata = {"id": owner + "/" + name, "title": name, "code_file": "run.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "model_sources": [],
                "kernel_sources": [owner + "/voxshift-batch-start"] if mode == "resume" else []}
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target / "run.py").write_text(code)
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"notebook": metadata["id"], "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "modules": {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sources = {"smoke.py": (root.parent / "kaggle_smoke/run_smoke.py").read_text(),
               "batch_protocol.py": (root / "batch_protocol.py").read_text(),
               "run_batch.py": (root / "run_batch.py").read_text()}
    print(json.dumps(prepare(args.output, args.owner, args.mode, sources, args.checkpoint_sha256)))


if __name__ == "__main__":
    main()

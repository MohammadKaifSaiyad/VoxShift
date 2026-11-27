"""Remote-host preflight. Standard library only; must not import any dubber module."""

import json
import os
import shutil
import subprocess
import sys

_NVIDIA_SMI = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,driver_version",
    "--format=csv,noheader",
]


def _gpus() -> list[dict[str, str]]:
    try:
        out = subprocess.run(_NVIDIA_SMI, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    gpus = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gpus.append(dict(zip(("index", "name", "memory_total", "driver_version"), parts, strict=True)))
    return gpus


def remote_preflight() -> dict[str, object]:
    free: dict[str, int] = {}
    for p in ("/tmp", "/kaggle/working"):
        if os.path.isdir(p):
            try:
                free[p] = shutil.disk_usage(p)[2]
            except OSError:
                pass
    return {
        "python": sys.version.split()[0],
        "gpus": _gpus(),
        "free_bytes": free,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


if __name__ == "__main__":
    print(json.dumps(remote_preflight()))

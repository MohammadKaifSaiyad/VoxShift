"""Content hashing and stage input hashes (SPEC section 6.7)."""

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from functools import cache
from importlib.metadata import version
from pathlib import Path

_CHUNK = 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def input_hash(
    stage: str,
    stage_version: int,
    inputs: Mapping[str, str],
    config: Mapping[str, object],
    code_identity: str,
    db_state: Mapping[str, object],
) -> str:
    """Hash one structured object so parts cannot collide by concatenation."""
    return hashlib.sha256(
        canonical_json(
            {
                "stage": stage,
                "stage_version": stage_version,
                "inputs": dict(inputs),
                "config": dict(config),
                "code_identity": code_identity,
                "db_state": dict(db_state),
            }
        )
    ).hexdigest()


def short(h: str) -> str:
    return h[:12]


def code_identity_of(paths: Sequence[Path], version: str) -> str:
    """sha256 over sorted relative names and bytes of the given files plus a version string.

    Names are relative to the files' common parent directory.
    """
    files = sorted({Path(p).resolve() for p in paths})
    root = Path(os.path.commonpath([str(p.parent) for p in files])) if files else Path()
    h = hashlib.sha256()
    h.update(version.encode("utf-8"))
    for p in sorted(files, key=lambda q: q.relative_to(root).as_posix()):
        h.update(b"\0" + p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


@cache
def code_identity() -> str:
    """sha256 over sorted relative paths and bytes of the dubber package plus its version."""
    root = Path(__file__).resolve().parent
    files = [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]
    return code_identity_of(files, version("dubber"))

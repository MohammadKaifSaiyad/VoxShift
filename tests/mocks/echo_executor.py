"""Test-only stand-in for the remote executor (SPEC section 6.7).

`make_result` reads a batch directory written by `export_batch` and builds a result bundle that echoes
each input as `outputs/echo_<name>` (kind "analysis"). Each `mutate` value turns the valid bundle into
exactly one rejection case; see `MUTATIONS`.
"""

import hashlib
import json
import stat
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IDENTITY = ("job_id", "batch_id", "attempt", "schema_version", "input_hash", "snapshot_hash", "code_identity")
MIB = 1024 * 1024
BOMB_BYTES = 8 * MIB
_FILE = stat.S_IFREG | 0o644
_CORRUPT = b"CORRUPT-ME-CORRUPT-ME-CORRUPT-ME"
_NUL_PLACEHOLDER = b"outputs/nul@byte.txt"

MUTATIONS = (
    "alternate",  # valid but different content (conflicting re-import)
    "traversal",
    "absolute",
    "backslash",
    "drive_letter",
    "nul",
    "symlink",
    "output_outside",
    "duplicate",
    "duplicate_case",
    "path_conflict",
    "undeclared",
    "bad_manifest",
    "missing",
    "no_manifest",
    "no_result_json",
    "output_not_in_bundle",
    "bad_hash",
    "bad_size",
    "corrupt",
    "bomb",
    "bomb_lying",
    "huge_manifest",
    "big_central_directory",
    "bad_result_json",
    "steal_name",
    *(f"wrong_{field}" for field in IDENTITY),
)


@dataclass
class _Entry:
    name: str
    data: bytes
    compress: int = zipfile.ZIP_DEFLATED
    mode: int = _FILE
    declare: bool = True
    comment: bytes = b""  # stored in the central directory only


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _altered(value: Any) -> Any:
    if isinstance(value, int):
        return value + 1
    return value[:-1] + ("1" if value[-1] == "0" else "0")


def make_result(batch_dir: Path, out_zip: Path, *, mutate: str | None = None) -> Path:
    if mutate is not None and mutate not in MUTATIONS:
        raise ValueError(f"unknown mutation {mutate}")
    request = json.loads((batch_dir / "request.json").read_text(encoding="utf-8"))
    entries: list[_Entry] = []
    outputs: list[dict[str, str]] = []
    with zipfile.ZipFile(batch_dir / "input.zip") as zin:
        for item in request["inputs"]:
            data = zin.read(item["rel_path"])
            if mutate == "alternate":
                data += b"!"
            rel = f"outputs/echo_{item['name']}"
            entries.append(_Entry(rel, data))
            outputs.append({"name": f"echo_{item['name']}", "kind": "analysis", "rel_path": rel})
    result: dict[str, Any] = {k: request[k] for k in IDENTITY}
    result["outputs"] = outputs
    first = entries[0]
    overrides: dict[str, dict[str, Any]] = {}
    extra_declared: list[dict[str, Any]] = []
    manifest_extra: dict[str, Any] = {}
    manifest_raw: bytes | None = None
    result_raw: bytes | None = None
    patches: list[tuple[bytes, bytes]] = []

    if mutate == "traversal":
        entries.append(_Entry("outputs/../../../escape.txt", b"x"))
    elif mutate == "absolute":
        entries.append(_Entry("/tmp/voxshift-escape.txt", b"x"))
    elif mutate == "backslash":
        entries.append(_Entry("outputs\\evil.txt", b"x"))
    elif mutate == "drive_letter":
        entries.append(_Entry("C:/evil.txt", b"x"))
    elif mutate == "nul":
        entries.append(_Entry(_NUL_PLACEHOLDER.decode(), b"x", declare=False))
        patches.append((_NUL_PLACEHOLDER, _NUL_PLACEHOLDER.replace(b"@", b"\x00")))
    elif mutate == "symlink":
        entries.append(_Entry("outputs/link", b"../../../../etc/passwd", mode=stat.S_IFLNK | 0o777))
    elif mutate == "output_outside":
        outputs[0]["rel_path"] = "result.json"
    elif mutate == "duplicate":
        entries.append(_Entry(first.name, first.data, declare=False))
    elif mutate == "duplicate_case":
        entries.append(_Entry("outputs/" + first.name.split("/", 1)[1].upper(), first.data))
    elif mutate == "path_conflict":
        entries.append(_Entry(first.name + "/inner.txt", b"x"))
    elif mutate == "undeclared":
        entries.append(_Entry("outputs/extra.bin", b"extra", declare=False))
    elif mutate == "bad_manifest":
        manifest_raw = b"{not json"
    elif mutate == "missing":
        extra_declared.append({"rel_path": "outputs/ghost.bin", "bytes": 1, "sha256": "0" * 64})
    elif mutate == "output_not_in_bundle":
        outputs.append({"name": "ghost", "kind": "analysis", "rel_path": "outputs/ghost.bin"})
    elif mutate == "bad_hash":
        overrides[first.name] = {"sha256": "0" * 64}
    elif mutate == "bad_size":
        overrides[first.name] = {"bytes": len(first.data) + 1}
    elif mutate == "corrupt":
        entries.append(_Entry("outputs/corrupt.bin", _CORRUPT, compress=zipfile.ZIP_STORED))
        patches.append((_CORRUPT, _CORRUPT[:-1] + b"!"))
    elif mutate in ("bomb", "bomb_lying"):
        entries.append(_Entry("outputs/bomb.bin", bytes(BOMB_BYTES)))
        if mutate == "bomb_lying":
            overrides["outputs/bomb.bin"] = {"bytes": 1024}
    elif mutate == "huge_manifest":
        manifest_extra["padding"] = " " * (MIB + 1)
    elif mutate == "big_central_directory":
        first.comment = b"c" * 60_000  # few entries, but a central directory far above ~1 KiB/entry
    elif mutate == "bad_result_json":
        result_raw = b"[]"
    elif mutate == "steal_name":
        outputs[0]["name"] = request["inputs"][0]["name"]
    elif mutate is not None and mutate.startswith("wrong_"):
        field = mutate.removeprefix("wrong_")
        result[field] = _altered(result[field])

    if result_raw is None:
        result_raw = json.dumps(result, sort_keys=True, indent=2).encode("utf-8")
    if mutate != "no_result_json":
        entries.insert(0, _Entry("result.json", result_raw))
    declared = [
        {"rel_path": e.name, "bytes": len(e.data), "sha256": _sha(e.data), **overrides.get(e.name, {})}
        for e in entries
        if e.declare
    ] + extra_declared
    if manifest_raw is None:
        manifest = {"schema_version": 1, "entries": declared, **manifest_extra}
        manifest_raw = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate names are the point of some mutations
        with zipfile.ZipFile(out_zip, "w") as zf:
            if mutate != "no_manifest":
                zf.writestr(_info("result-manifest.json", _FILE), manifest_raw, zipfile.ZIP_DEFLATED)
            for e in entries:
                zi = _info(e.name, e.mode)
                zi.comment = e.comment
                zf.writestr(zi, e.data, e.compress)
    if patches:
        raw = out_zip.read_bytes()
        for old, new in patches:
            assert raw.count(old) >= 1, old
            raw = raw.replace(old, new)
        out_zip.write_bytes(raw)
    return out_zip


def _info(name: str, mode: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    zi.create_system = 3
    zi.external_attr = mode << 16
    return zi

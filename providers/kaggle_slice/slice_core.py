"""Pure, stdlib-only core of the remote slice runner (no ML, no `dubber` import).

It runs on Kaggle without the Mac package, so the few vocabulary literals shared with
`dubber.batch.manifest` are duplicated here; tests/providers/test_slice_core.py keeps them equal.
Segment text is written only to transcription.json and translations.json, never logged or printed.
"""

import hashlib
import json
import re
import shutil
import unicodedata
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Duplicated from dubber.batch.manifest (checked by a test).
SCHEMA_VERSION = 1
IDENTITY_FIELDS = (
    "job_id",
    "batch_id",
    "attempt",
    "schema_version",
    "input_hash",
    "snapshot_hash",
    "code_identity",
)
REQUEST = "request.json"
INPUT_MANIFEST = "input-manifest.json"
INPUT_ZIP = "input.zip"
RESULT_JSON = "result.json"
RESULT_MANIFEST = "result-manifest.json"
SOURCE_NAME = "source_16k_mono"

_CHUNK = 1024 * 1024
_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")
_COMMENTARY_STARTS = ("here is", "here's", "translation:")
_BULLETS = ("-", "*", "•", "–", "—")


@dataclass
class Seg:
    idx: int
    start: float
    end: float
    text: str
    no_speech_prob: float
    avg_logprob: float
    compression_ratio: float
    flags: list[str] = field(default_factory=list)
    skip_reason: str | None = None
    tgt: str | None = None
    tts_file: str | None = None
    gen_dur: float | None = None


def turkish_casefold(s: str) -> str:
    s = s.replace("İ", "i").replace("I", "ı").lower()
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return " ".join(s.split())


def load_blacklist(text: str) -> set[str]:
    out: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            folded = turkish_casefold(line)
            if folded:
                out.add(folded)
    return out


def _repeats_trigram(folded: str) -> bool:
    words = folded.split()
    grams = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
    return any(n >= 3 for n in grams.values())


def filter_segments(segs: list[Seg], blacklist: set[str]) -> list[Seg]:
    for s in segs:
        folded = turkish_casefold(s.text)
        if (
            (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)
            or s.compression_ratio > 2.4
            or folded in blacklist
            or _repeats_trigram(folded)
        ):
            s.skip_reason = "hallucination"
    return segs


def merge_segments(
    segs: list[Seg], *, max_gap: float = 0.3, max_len: float = 10.0, min_dur: float = 0.6, min_words: int = 2
) -> list[Seg]:
    merged: list[Seg] = []
    for s in segs:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.skip_reason is None
            and s.skip_reason is None
            and s.start - prev.end <= max_gap
            and s.end - prev.start <= max_len
        ):
            prev.end = s.end
            prev.text = f"{prev.text.rstrip()} {s.text.lstrip()}"
            prev.no_speech_prob = max(prev.no_speech_prob, s.no_speech_prob)
            prev.avg_logprob = min(prev.avg_logprob, s.avg_logprob)
            prev.compression_ratio = max(prev.compression_ratio, s.compression_ratio)
            prev.flags = sorted({*prev.flags, *s.flags})
        else:
            merged.append(s)
    for i, s in enumerate(merged):
        s.idx = i
        if s.skip_reason is None and (s.end - s.start < min_dur or len(s.text.split()) < min_words):
            s.skip_reason = "too_short"
    return merged


def valid_translation(src: str, tgt: str) -> bool:
    t = tgt.strip()
    if not t or turkish_casefold(t) == turkish_casefold(src):
        return False
    if any(c in _TURKISH_CHARS for c in t) or t.startswith(_BULLETS):
        return False
    low = t.lower()
    return not (low.startswith(_COMMENTARY_STARTS) or "translation:" in low)


# --- inputs ----------------------------------------------------------------------------------------

_BAD_INPUT = "Input verification failed: the uploaded dataset is missing or damaged."


def _fail() -> ValueError:
    return ValueError(_BAD_INPUT)


def _verify_stream(src: Any, size: int, sha: str, dest: Path | None) -> None:
    h = hashlib.sha256()
    n = 0
    out = dest.open("wb") if dest is not None else None
    try:
        while chunk := src.read(_CHUNK):
            n += len(chunk)
            if n > size:
                raise _fail()
            h.update(chunk)
            if out is not None:
                out.write(chunk)
    finally:
        if out is not None:
            out.close()
    if n != size or h.hexdigest() != sha:
        raise _fail()


def _unpacked(dataset_dir: Path, rel: str) -> Path:
    """`rel` in an unpacked input.zip: at the dataset root, or in a folder one level down. Kaggle unpacks
    an uploaded `input.zip` into `input/` and keeps no zip (first real run, 2026-12-22). The first file
    found is used; its bytes and sha256 are checked by the caller either way."""
    stem = dataset_dir / Path(INPUT_ZIP).stem
    others = sorted(d for d in dataset_dir.iterdir() if d.is_dir() and d != stem)
    for root in (dataset_dir, stem, *others):
        if (root / rel).is_file():
            return root / rel
    raise _fail()


def verify_inputs(dataset_dir: Path, work: Path) -> tuple[dict[str, Any], Path]:
    """Check every input-manifest entry (bytes and sha256) in any dataset layout (input.zip kept, or
    unpacked at the root or into a folder such as Kaggle's `input/`); return the request and the
    extracted 16 kHz WAV under `work`."""
    try:
        request = json.loads((dataset_dir / REQUEST).read_text(encoding="utf-8"))
        entries = json.loads((dataset_dir / INPUT_MANIFEST).read_text(encoding="utf-8"))["entries"]
        if not isinstance(request, dict) or not isinstance(entries, list):
            raise _fail()
        work.mkdir(parents=True, exist_ok=True)
        wav = work / f"{SOURCE_NAME}.wav"
        zpath = dataset_dir / INPUT_ZIP
        zf = zipfile.ZipFile(zpath) if zpath.is_file() else None
        found = False
        try:
            for e in entries:
                name, rel, size, sha = e["name"], e["rel_path"], e["bytes"], e["sha256"]
                if not (isinstance(rel, str) and rel.startswith("inputs/") and ".." not in rel.split("/")):
                    raise _fail()
                dest = wav if name == SOURCE_NAME else None
                if zf is not None:
                    with zf.open(rel) as src:
                        _verify_stream(src, size, sha, dest)
                else:
                    with _unpacked(dataset_dir, rel).open("rb") as src:
                        _verify_stream(src, size, sha, dest)
                found = found or dest is not None
        finally:
            if zf is not None:
                zf.close()
    except (ValueError, OSError, KeyError, TypeError, AttributeError, zipfile.BadZipFile, zlib.error):
        # ValueError covers our own failure plus JSON and UTF-8 decode errors: one fixed message for all
        raise _fail() from None
    if not found:
        raise _fail()
    return request, wav


_SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
LAYOUT_MAX_DEPTH = 3
LAYOUT_MAX_LINES = 40


def dataset_layout(dataset_dir: Path) -> list[str]:
    """Relative paths and sizes in the attached dataset, for the log when verification fails.

    Only names this runner expects to see pass through: any name outside [A-Za-z0-9_.-] is shown as
    `<name>`. At most LAYOUT_MAX_DEPTH levels and LAYOUT_MAX_LINES lines, then a count of the rest."""
    lines: list[str] = []

    def walk(folder: Path, prefix: str, depth: int) -> None:
        for p in sorted(folder.iterdir()):
            name = p.name if _SAFE_NAME.fullmatch(p.name) else "<name>"
            if p.is_dir():
                lines.append(f"{prefix}{name}/")
                if depth < LAYOUT_MAX_DEPTH:
                    walk(p, f"{prefix}{name}/", depth + 1)
            else:
                lines.append(f"{prefix}{name} ({p.stat().st_size} bytes)")

    try:
        walk(dataset_dir, "", 1)
    except OSError:
        lines.append("<unreadable>")
    if len(lines) > LAYOUT_MAX_LINES:
        lines = [*lines[:LAYOUT_MAX_LINES], f"... {len(lines) - LAYOUT_MAX_LINES} more"]
    return lines


# --- result ----------------------------------------------------------------------------------------


def _dump(doc: Any) -> bytes:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")


def write_result(
    work: Path, request: dict[str, Any], segs: list[Seg], report: dict[str, Any], out_zip: Path
) -> None:
    """Write result.zip (ZIP_STORED, no directory entries) in the layout the Mac importer accepts."""
    stage = work / "result_stage"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "outputs" / "tts").mkdir(parents=True)
    outputs: list[dict[str, str]] = []

    def add(name: str, kind: str, rel: str) -> None:
        outputs.append({"name": name, "kind": kind, "rel_path": rel})

    (stage / "outputs" / "transcription.json").write_bytes(
        _dump(
            {
                "schema_version": SCHEMA_VERSION,
                "segments": [
                    {
                        "idx": s.idx,
                        "start": s.start,
                        "end": s.end,
                        "text": s.text,
                        "no_speech_prob": s.no_speech_prob,
                        "avg_logprob": s.avg_logprob,
                        "compression_ratio": s.compression_ratio,
                        "flags": s.flags,
                        "skip_reason": s.skip_reason,
                    }
                    for s in segs
                ],
            }
        )
    )
    add("transcription", "transcript", "outputs/transcription.json")
    (stage / "outputs" / "translations.json").write_bytes(
        _dump(
            {
                "schema_version": SCHEMA_VERSION,
                "segments": [
                    {
                        "idx": s.idx,
                        "start": s.start,
                        "end": s.end,
                        "text": s.tgt,
                        "skip_reason": s.skip_reason,
                    }
                    for s in segs
                ],
            }
        )
    )
    add("translations", "translations", "outputs/translations.json")
    tts = [s for s in segs if s.tts_file]
    for s in tts:
        if s.tts_file is None:
            raise ValueError("segment has no TTS file")
        label = f"{s.idx:06d}"
        shutil.copyfile(s.tts_file, stage / "outputs" / "tts" / f"segment_{label}.wav")
        add(f"tts_{label}", "tts_segment", f"outputs/tts/segment_{label}.wav")
    skipped = Counter(s.skip_reason for s in segs if s.skip_reason)
    full = {
        **report,
        "counts": {
            "segments": len(segs),
            "skipped": dict(sorted(skipped.items())),
            "translated": sum(1 for s in segs if s.tgt is not None),
            "tts": len(tts),
        },
    }
    (stage / "outputs" / "report.json").write_bytes(_dump(full))
    add("report", "report", "outputs/report.json")

    result: dict[str, Any] = {k: request[k] for k in IDENTITY_FIELDS}
    result["outputs"] = outputs
    files: list[tuple[str, bytes | Path]] = [(RESULT_JSON, _dump(result))]
    files += [(o["rel_path"], stage / o["rel_path"]) for o in outputs]
    declared = []
    for rel, src in files:
        data = src if isinstance(src, bytes) else src.read_bytes()
        declared.append({"rel_path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = _dump({"schema_version": SCHEMA_VERSION, "entries": declared})

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(RESULT_MANIFEST, manifest)
        for rel, src in files:
            zf.writestr(rel, src if isinstance(src, bytes) else src.read_bytes())
    shutil.rmtree(stage, ignore_errors=True)

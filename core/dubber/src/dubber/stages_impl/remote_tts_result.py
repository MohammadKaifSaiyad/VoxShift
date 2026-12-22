"""The slice's Kaggle result as stage outputs and Segment rows (GENERATING_TTS, SPEC 6.6).

The bundle was already validated like an import (hashes, identity echo, safe names); this checks the
shape of what the engine will publish and of the segment documents. Errors carry fixed labels only,
never content (CLAUDE.md rule 8).
"""

import json
import logging
import math
import re
import wave
from pathlib import Path
from typing import Any

from dubber.batch.importer import StagedResult
from dubber.db.models import DubStatus, Segment, SkipReason
from dubber.engine.base import StageOutput

_log = logging.getLogger(__name__)
_JSON_CAP = 64 * 1024 * 1024
_KNOWN_SKIPS = frozenset(r.value for r in SkipReason)
_TTS_NAME = re.compile(r"tts_(\d{6})")
_FLAG = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_FIXED_OUTPUTS = {
    "transcription": ("transcript", "transcription/transcription.{h}.json"),
    "translations": ("translations", "translation/translations.{h}.json"),
    "report": ("report", "output/report.{h}.json"),
}


class MalformedResult(Exception):
    """Shape problem in the result; `where` is a fixed label, never content."""

    def __init__(self, where: str) -> None:
        super().__init__(where)
        self.where = where


def _read_doc(path: Path, where: str) -> list[dict[str, Any]]:
    try:
        if path.stat().st_size > _JSON_CAP:
            raise MalformedResult(where)
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        raise MalformedResult(where) from None
    segs = doc.get("segments") if isinstance(doc, dict) else None
    if not isinstance(segs, list) or not all(isinstance(x, dict) for x in segs):
        raise MalformedResult(where)
    return segs


def _int(v: object, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise MalformedResult(where)
    return v


def _num(v: object, where: str, *, optional: bool = False) -> float | None:
    if v is None and optional:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise MalformedResult(where)
    return float(v)


def _text(v: object, where: str, *, optional: bool = False) -> str | None:
    if v is None and optional:
        return None
    if not isinstance(v, str):
        raise MalformedResult(where)
    return v


def _skip(v: object, unknown: list[str]) -> str | None:
    """A SkipReason value, or None. Anything else (S21) is kept as tts_failed: the line stays original."""
    if v is None:
        return None
    if isinstance(v, str) and v in _KNOWN_SKIPS:
        return v
    unknown.append(type(v).__name__)
    return SkipReason.TTS_FAILED.value


def _flags(v: object) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(f, str) and _FLAG.fullmatch(f) for f in v):
        raise MalformedResult("flags")
    return list(v)


def _by_idx(segs: list[dict[str, Any]], where: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for seg in segs:
        idx = _int(seg.get("idx"), where)
        if idx in out:
            raise MalformedResult(where)
        out[idx] = seg
    return out


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            rate, frames = w.getframerate(), w.getnframes()
    except (wave.Error, EOFError, OSError):
        raise MalformedResult("tts wav") from None
    if rate <= 0:
        raise MalformedResult("tts wav")
    return frames / rate


def outputs_and_segments(
    staged: StagedResult, job_id: str, h: str
) -> tuple[list[StageOutput], list[Segment]]:
    """StageOutputs with §6.6 names, and the Segment rows (SYNTHESIZED with `tts_path`/`gen_dur`, or
    KEPT_ORIGINAL with the remote skip reason). Raises MalformedResult."""
    outputs: list[StageOutput] = []
    files: dict[str, Path] = {}
    tts: dict[int, Path] = {}
    for o in staged.outputs:
        if o.name in _FIXED_OUTPUTS:
            kind, final = _FIXED_OUTPUTS[o.name]
        elif m := _TTS_NAME.fullmatch(o.name):
            kind, final = "tts_segment", f"tts/segment_{m.group(1)}.{{h}}.wav"
            tts[int(m.group(1))] = o.path
        else:
            raise MalformedResult("output name")
        if o.kind != kind:
            raise MalformedResult("output kind")
        files[o.name] = o.path
        outputs.append(StageOutput(o.name, kind, o.path, final))
    if not _FIXED_OUTPUTS.keys() <= files.keys():
        raise MalformedResult("missing output")

    source = _by_idx(_read_doc(files["transcription"], "transcription"), "transcription")
    target = _by_idx(_read_doc(files["translations"], "translations"), "translations")
    if source.keys() != target.keys() or not tts.keys() <= source.keys():
        raise MalformedResult("segment index")
    rows: list[Segment] = []
    unknown: list[str] = []
    for idx in sorted(source):
        src, tgt = source[idx], target[idx]
        start = _num(src.get("start"), "start")
        end = _num(src.get("end"), "end")
        assert start is not None and end is not None
        if not 0 <= start <= end:
            raise MalformedResult("times")
        dubbed = idx in tts
        reason = _skip(tgt.get("skip_reason"), unknown) or _skip(src.get("skip_reason"), unknown)
        rows.append(
            Segment(
                job_id=job_id,
                idx=idx,
                src_start=start,
                src_end=end,
                src_text=_text(src.get("text"), "source text"),
                tgt_text=_text(tgt.get("text"), "target text", optional=True),
                no_speech_prob=_num(src.get("no_speech_prob"), "no_speech_prob", optional=True),
                avg_logprob=_num(src.get("avg_logprob"), "avg_logprob", optional=True),
                flags=_flags(src.get("flags")),
                dub_status=(DubStatus.SYNTHESIZED if dubbed else DubStatus.KEPT_ORIGINAL).value,
                skip_reason=None if dubbed else reason,
                tts_path=f"tts/segment_{idx:06d}.{h}.wav" if dubbed else None,
                gen_dur=_wav_seconds(tts[idx]) if dubbed else None,
            )
        )
    if unknown:  # value types only: a remote value is not echoed
        _log.warning("job %s: %d unknown skip reasons kept as tts_failed (%s)", job_id, len(unknown), unknown)
    return outputs, rows


__all__ = ["MalformedResult", "outputs_and_segments"]

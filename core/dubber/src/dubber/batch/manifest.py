"""Shared remote-batch vocabulary (SPEC section 6.7): file names, statuses, safe names, snapshot hash."""

import hashlib
import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from dubber.db.models import Job, SegmentOverride, SpeakerOverride
from dubber.errors import Fatal
from dubber.hashing import canonical_json
from dubber.stages import Stage

SCHEMA_VERSION = 1

REQUEST = "request.json"
INPUT_MANIFEST = "input-manifest.json"
INPUT_ZIP = "input.zip"
RESULT_ZIP = "result.zip"
RESULT_MANIFEST = "result-manifest.json"
RESULT_JSON = "result.json"
INPUTS_PREFIX = "inputs/"
OUTPUTS_PREFIX = "outputs/"

# RemoteBatch.execution_host is NOT NULL; before a remote run is recorded no host is known.
UNASSIGNED_HOST = "unassigned"


class BatchStatus(StrEnum):
    """RemoteBatch.status values (ruling R4)."""

    EXPORTED = "EXPORTED"
    SUBMITTED = "SUBMITTED"
    IMPORTED = "IMPORTED"
    CANCELLED = "CANCELLED"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"


OPEN_STATUSES = (BatchStatus.EXPORTED.value, BatchStatus.SUBMITTED.value)

# Fields a result must echo unchanged from the local request.json.
IDENTITY_FIELDS = (
    "job_id",
    "batch_id",
    "attempt",
    "schema_version",
    "input_hash",
    "snapshot_hash",
    "code_identity",
)

# Artifact.kind values (SPEC section 7.2).
ARTIFACT_KINDS = frozenset(
    {
        "source",
        "audio",
        "stem",
        "analysis",
        "transcript",
        "diarization",
        "segments",
        "embeddings",
        "review_clip",
        "reference",
        "conditioning",
        "translations",
        "tts_segment",
        "fit_segment",
        "mix",
        "video_mp4",
        "video_mkv",
        "srt",
        "report",
        "manifest",
    }
)

# One path component: ASCII letters, digits, '.', '_', '-'; never starting with '.' or '-'. This rules
# out '', '.', '..', drive letters, backslashes, NUL, spaces and Unicode look-alikes (APFS folds case
# and Unicode normalisation, so only ASCII names keep the case-insensitive duplicate check exact).
_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_MAX_PATH = 512


def safe_name(name: str) -> bool:
    return _COMPONENT.fullmatch(name) is not None


def safe_rel_path(path: str) -> bool:
    """A relative POSIX path whose every component is a safe name."""
    if not path or len(path) > _MAX_PATH:
        return False
    return all(safe_name(part) for part in path.split("/"))


def snapshot_hash(session: Session, job_id: str, stage: Stage) -> str:
    """Hash of the editable state a batch depends on; any local edit after export changes it."""
    job = session.get(Job, job_id)
    if job is None:
        raise Fatal("No such job.")
    speaker = session.scalars(
        select(SpeakerOverride)
        .where(SpeakerOverride.job_id == job_id)
        .order_by(SpeakerOverride.seq, SpeakerOverride.id)
    ).all()
    segment = session.scalars(
        select(SegmentOverride)
        .where(SegmentOverride.job_id == job_id)
        .order_by(SegmentOverride.seq, SegmentOverride.id)
    ).all()
    doc = {
        "stage": stage.value,
        "source_language": job.source_language,
        "target_language": job.target_language,
        "config_snapshot": job.config_snapshot,
        "pause_after_translation": job.pause_after_translation,
        "speaker_overrides": [
            {"id": o.id, "seq": o.seq, "action": o.action, "payload": o.payload} for o in speaker
        ],
        "segment_overrides": [
            {"id": o.id, "seq": o.seq, "segment_id": o.segment_id, "field": o.field, "value": o.value}
            for o in segment
        ],
    }
    return hashlib.sha256(canonical_json(doc)).hexdigest()


_DAMAGED = "The local files for this batch are missing or damaged; export a new batch."


def read_request(batch_dir: Path) -> dict[str, Any]:
    """The local request.json written at export (trusted, but checked for shape)."""
    try:
        doc = json.loads((batch_dir / REQUEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Fatal(_DAMAGED) from exc
    ok = (
        isinstance(doc, dict)
        and all(k in doc for k in IDENTITY_FIELDS)
        and isinstance(doc.get("stage"), str)
        and doc["stage"] in {s.value for s in Stage}
        and type(doc["attempt"]) is int
        and doc["attempt"] >= 1
        and isinstance(doc.get("config"), dict)
    )
    if not ok:
        raise Fatal(_DAMAGED)
    return doc


def write_json(path: Path, doc: object) -> str:
    """Write a new JSON file (never overwrites) and return the sha256 of its bytes."""
    data = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()

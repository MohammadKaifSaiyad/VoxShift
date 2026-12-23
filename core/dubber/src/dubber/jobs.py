"""Job creation and upload streaming (SPEC section 7.2). Never deletes or moves files in `create_job`."""

import contextlib
import hashlib
import os
import re
import uuid
from collections.abc import Iterable
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from dubber.config import GIB, Settings
from dubber.db.models import Job, JobStatus
from dubber.errors import Fatal
from dubber.hashing import canonical_json

_LANG = re.compile(r"^[a-z]{2,3}$")
_YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


class UploadTooLarge(Fatal):
    def __init__(self, max_bytes: int) -> None:
        gb = max_bytes / GIB
        super().__init__(f"The upload is larger than the {gb:g} GB limit (MAX_UPLOAD_GB).")


class JobRequest(BaseModel):
    source_path: Path | None = None
    source_url: str | None = None
    original_filename: str | None = None
    source_language: str = "tr"
    target_language: str = "en"
    consent_confirmed: bool
    pause_after_translation: bool = False
    audio_stream_index: int | None = None
    glossary: list[str] = Field(default_factory=list)


class UploadSink:
    """Exclusive-create file that hashes while writing and enforces a size limit."""

    def __init__(self, dest: Path, max_bytes: int) -> None:
        self._dest = dest
        self._max = max_bytes
        self._size = 0
        self._hash = hashlib.sha256()
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._f = dest.open("xb")
        self._closed = False

    def write(self, chunk: bytes) -> None:
        if self._size + len(chunk) > self._max:
            self.abort()
            raise UploadTooLarge(self._max)
        self._hash.update(chunk)
        self._size += len(chunk)
        self._f.write(chunk)

    def finish(self) -> tuple[str, int]:
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        self._closed = True
        return self._hash.hexdigest(), self._size

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(OSError):  # on a full disk the final flush fails; the file goes anyway
                self._f.close()
        self._dest.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc_type is not None:
            self.abort()


def stream_to_file(chunks: Iterable[bytes], dest: Path, max_bytes: int) -> tuple[str, int]:
    with UploadSink(dest, max_bytes) as sink:
        for chunk in chunks:
            if chunk:
                sink.write(chunk)
        return sink.finish()


def staged_upload_path(settings: Settings) -> Path:
    return settings.data_dir / "uploads" / f"{uuid.uuid4().hex}.part"


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.port:
        host = f"{host}:{parts.port}"
    if host == "youtu.be":
        vid = parts.path.strip("/").split("/")[0]
        return f"https://www.youtube.com/watch?v={vid}"
    if host in _YT_HOSTS:
        v = dict(parse_qsl(parts.query)).get("v")
        query = urlencode({"v": v}) if v else ""
        return urlunsplit(("https", "www.youtube.com", parts.path, query, ""))
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, host, parts.path, query, ""))


def _validate(req: JobRequest) -> None:
    if not req.consent_confirmed:
        raise ValueError("consent_confirmed must be true")
    if (req.source_path is None) == (req.source_url is None):
        raise ValueError("provide exactly one of source_path or source_url")
    for code in (req.source_language, req.target_language):
        if not _LANG.match(code):
            raise ValueError(f"invalid language code: {code!r}")
    if req.source_path is not None and not req.source_path.is_file():
        raise ValueError(f"source file does not exist: {req.source_path}")


def config_snapshot(settings: Settings, req: JobRequest) -> dict[str, Any]:
    return {
        "pipeline": settings.pipeline,
        "max_video_minutes": settings.max_video_minutes,
        "quiet_lufs": settings.quiet_lufs,
        "asr_norm_lufs": settings.asr_norm_lufs,
        "mp4_copy_codecs": list(settings.mp4_copy_codecs),
        "keep_intermediates": settings.keep_intermediates,
        "pause_after_translation": req.pause_after_translation,
        "audio_stream_index": req.audio_stream_index,
        "glossary": list(req.glossary),
    }


def create_job(
    session: Session, settings: Settings, req: JobRequest, *, source_sha256: str | None
) -> tuple[Job, bool]:
    _validate(req)
    snapshot = config_snapshot(settings, req)
    snapshot_hash = hashlib.sha256(canonical_json(snapshot)).hexdigest()
    if req.source_path is not None:
        if source_sha256 is None:
            raise ValueError("source_sha256 is required for uploads")
        source = source_sha256
    else:
        assert req.source_url is not None
        source = normalize_url(req.source_url)
    key = hashlib.sha256(
        canonical_json(
            {
                "source": source,
                "src": req.source_language,
                "tgt": req.target_language,
                "config": snapshot_hash,
            }
        )
    ).hexdigest()
    if req.source_path is not None:
        filename = req.original_filename or req.source_path.name
    else:
        filename = req.original_filename or source
    job = Job(
        status=JobStatus.QUEUED.value,
        source_type="upload" if req.source_path is not None else "url",
        source_url=req.source_url,
        original_filename=filename,
        source_sha256=source_sha256 if req.source_path is not None else None,
        source_language=req.source_language,
        target_language=req.target_language,
        consent_confirmed=True,
        idempotency_key=key,
        config_snapshot=snapshot,
        audio_stream_index=req.audio_stream_index,
        pause_after_translation=req.pause_after_translation,
        metadata_json={"upload_path": str(req.source_path)} if req.source_path is not None else {},
    )
    session.add(job)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = session.scalar(select(Job).where(Job.idempotency_key == key))
        if existing is None:
            raise
        return existing, False
    return job, True


RERUNNABLE = (JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.COMPLETED)


def requeue_for_rerun(session: Session, job_id: str) -> bool:
    """Put a finished job (FAILED, CANCELLED or COMPLETED) back in the queue. One conditional UPDATE, so
    a worker that already claimed the job wins: returns False when the job was not in a finished state."""
    res = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status.in_([s.value for s in RERUNNABLE]))
        .values(
            status=JobStatus.QUEUED.value,
            current_stage=None,
            progress=0.0,
            error_type=None,
            error_message=None,
            warnings=[],  # M2: a reused stage brings its own back (engine); none pile up
        )
    )
    session.commit()
    return bool(res.rowcount == 1)  # type: ignore[attr-defined]

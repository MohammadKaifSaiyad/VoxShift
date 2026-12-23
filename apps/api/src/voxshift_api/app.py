"""FastAPI app: reads and writes the database and files only; the worker runs stages."""

import errno
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from dubber.batch.manifest import BatchStatus
from dubber.config import Settings, get_settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun, utcnow
from dubber.db.session import open_db
from dubber.ffmpeg import require_ffmpeg
from dubber.jobs import (
    JobRequest,
    UploadSink,
    UploadTooLarge,
    create_job,
    requeue_for_rerun,
    staged_upload_path,
)
from dubber.remote.kaggle import KernelState
from dubber.remote.kaggle_batches import latest_batch, parse_iso, pending_cleanup_urls
from dubber.stages import Stage, job_pipeline
from dubber.storage import JobPaths
from dubber.url_ingest import UrlRejected, validate_url
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from python_multipart.multipart import MultipartParser, parse_options_header
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from voxshift_api.schemas import ArtifactOut, JobOut, JobSummary, KernelStateOut, RemoteOut, StageRunOut

_FIELD_MAX_BYTES = 64 * 1024
_MAX_PARTS = 32
_FILENAME_MAX = 255
_TRUE = {"true", "1", "on"}
_STAGE_ORDER = {s.value: i for i, s in enumerate(Stage)}
_NO_JOB = "No such job."
_DISK_FULL = "The disk is full; free some space and try again."
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_VITE_DEV_ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173")


def _allowed_origins(settings: Settings) -> frozenset[str]:
    """Origins whose pages may change state: this API's own address(es) and the Vite dev server."""
    port = settings.api_port
    origins = set(_VITE_DEV_ORIGINS)
    for name in settings.api_allowed_hosts:
        host = name.lower()
        origins |= {f"http://{host}:{port}", f"https://{host}:{port}"}
        if port == 80:
            origins.add(f"http://{host}")
        if port == 443:
            origins.add(f"https://{host}")
    return frozenset(origins)


class _RefuseCrossSiteWrites:
    """403 for a state-changing request sent by a page on another origin.

    The API has no authentication, and a form on any website can POST here without a CORS preflight.
    Browsers always send Origin with such requests; tools such as curl send none, so a missing Origin
    passes. Runs before the body is read, so a refused upload never touches the disk.
    """

    def __init__(self, app: ASGIApp, allowed: frozenset[str]) -> None:
        self.app = app
        self.allowed = allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in _SAFE_METHODS:
            origin = Headers(scope=scope).get("origin")
            if origin is not None and origin.strip().lower().rstrip("/") not in self.allowed:
                response = JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class _Rejected(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _FormReader:
    """Push-parser callbacks: text fields into memory (capped), the one file part into an UploadSink."""

    def __init__(self, settings: Settings, max_bytes: int) -> None:
        self._settings = settings
        self._max_bytes = max_bytes
        self.fields: dict[str, str] = {}
        self.filename: str | None = None
        self.staged: Path | None = None
        self.sink: UploadSink | None = None
        self.size = 0
        self.sha256 = ""
        self._parts = 0
        self._h_name = b""
        self._h_value = b""
        self._headers: dict[bytes, bytes] = {}
        self._name = ""
        self._kind = "skip"  # field | file | skip
        self._buf = bytearray()

    def callbacks(self) -> dict[str, Any]:
        return {
            "on_part_begin": self._part_begin,
            "on_part_data": self._part_data,
            "on_part_end": self._part_end,
            "on_header_field": self._header_field,
            "on_header_value": self._header_value,
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
        }

    def _part_begin(self) -> None:
        self._parts += 1
        if self._parts > _MAX_PARTS:
            raise _Rejected(413, f"The form has more than {_MAX_PARTS} fields.")
        self._headers = {}
        self._h_name = b""
        self._h_value = b""
        self._kind = "skip"
        self._buf = bytearray()

    def _header_field(self, data: bytes, start: int, end: int) -> None:
        self._h_name += data[start:end]

    def _header_value(self, data: bytes, start: int, end: int) -> None:
        self._h_value += data[start:end]

    def _header_end(self) -> None:
        self._headers[self._h_name.lower()] = self._h_value
        self._h_name = b""
        self._h_value = b""

    def _headers_finished(self) -> None:
        disp = self._headers.get(b"content-disposition", b"")
        _, params = parse_options_header(disp)
        self._name = params.get(b"name", b"").decode("utf-8", "replace")
        raw_filename = params.get(b"filename")
        if raw_filename is None:
            self._kind = "field"
            return
        filename = raw_filename.decode("utf-8", "replace")
        if not filename:
            return  # an empty file input: no file chosen
        if self._name != "file" or self.sink is not None or self.filename is not None:
            raise _Rejected(422, "Upload exactly one video file in the 'file' field.")
        self.filename = filename
        self.staged = staged_upload_path(self._settings)
        self.sink = UploadSink(self.staged, self._max_bytes)
        self._kind = "file"

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        if self._kind == "file":
            assert self.sink is not None
            self.sink.write(data[start:end])
        elif self._kind == "field":
            self._buf += data[start:end]
            if len(self._buf) > _FIELD_MAX_BYTES:
                raise _Rejected(413, f"The form field '{self._name}' is too large.")

    def _part_end(self) -> None:
        if self._kind == "field":
            self.fields[self._name] = self._buf.decode("utf-8", "replace")
        elif self._kind == "file":
            assert self.sink is not None
            self.sha256, self.size = self.sink.finish()
            self.sink = None

    def discard(self) -> None:
        if self.sink is not None:
            self.sink.abort()
            self.sink = None
        if self.staged is not None:
            self.staged.unlink(missing_ok=True)


def _display_filename(raw: str) -> str:
    name = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return name[:_FILENAME_MAX] or "upload"


def _optional_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError:
        raise _Rejected(422, "audio_stream_index must be a whole number.") from None


async def _read_form(request: Request, settings: Settings) -> _FormReader:
    max_bytes = int(settings.max_upload_gb * 2**30)
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes + 2**20:
        raise _Rejected(413, str(UploadTooLarge(max_bytes)))
    ctype, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise _Rejected(422, "Send the job as a multipart form.")
    reader = _FormReader(settings, max_bytes)
    parser = MultipartParser(boundary, reader.callbacks(), max_header_count=16)  # type: ignore[arg-type]
    try:
        async for chunk in request.stream():
            parser.write(chunk)
        parser.finalize()
    except UploadTooLarge as e:
        reader.discard()
        raise _Rejected(413, str(e)) from None
    except OSError as e:
        reader.discard()
        if e.errno == errno.ENOSPC:
            raise _Rejected(507, _DISK_FULL) from None
        raise
    except BaseException:
        reader.discard()
        raise
    return reader


def _aware(dt: datetime | None) -> datetime | None:
    return dt if dt is None or dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _kernel_state(value: object) -> KernelStateOut | None:
    """I2: the stored KernelState value ("running") as the API's upper-case name ("RUNNING")."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in {s.value for s in KernelState}:
        return "UNKNOWN"
    return cast(KernelStateOut, KernelState(value).name)


def _since(start: datetime | None, now: datetime) -> float | None:
    return max(0.0, (now - start).total_seconds()) if start is not None else None


def _remote_out(s: Session, job_id: str) -> RemoteOut | None:
    batch = latest_batch(s, job_id)
    if batch is None:
        return None
    now = utcnow()
    submitted = _aware(batch.submitted_at)
    waiting = batch.status == BatchStatus.SUBMITTED.value
    session_s = batch.transfer_metrics.get("session_s")
    return RemoteOut(
        batch_id=batch.batch_id,
        status=batch.status,
        kernel_state=_kernel_state(batch.queue_metrics.get("kernel_state")),
        submitted_at=submitted,
        remote_finished_at=_aware(batch.remote_finished_at),
        queued_or_running_s=_since(submitted, now) if waiting else None,
        running_s=_since(parse_iso(batch.queue_metrics.get("first_running_at")), now) if waiting else None,
        session_s=float(session_s) if isinstance(session_s, int | float) else None,
        cleanup_pending=pending_cleanup_urls(s, job_id=job_id),
    )


def _job_out(job: Job, settings: Settings, s: Session) -> JobOut:
    out = JobOut.model_validate(job)
    out.pipeline = [st.value for st in job_pipeline(job, settings)]
    out.remote = _remote_out(s, job.id)
    return out


def _frontend_dist() -> Path:
    env = os.environ.get("FRONTEND_DIST")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    require_ffmpeg(settings)
    sf: sessionmaker[Session] = open_db(settings)
    app = FastAPI(title="VoxShift", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.sessionmaker = sf
    # The last middleware added runs first: unknown Host names (DNS rebinding) are refused with 400,
    # then cross-site writes with 403.
    app.add_middleware(_RefuseCrossSiteWrites, allowed=_allowed_origins(settings))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.api_allowed_hosts))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"detail": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "The request was not valid."}, status_code=422)

    @app.exception_handler(_Rejected)
    async def _rejected(_request: Request, exc: _Rejected) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status)

    def _get_job(s: Session, job_id: str) -> Job:
        job = s.get(Job, job_id)
        if job is None:
            raise HTTPException(404, _NO_JOB)
        return job

    def _create(reader: _FormReader) -> tuple[Job, bool]:
        f = reader.fields
        consent = f.get("consent_confirmed", "").strip().lower() in _TRUE
        if not consent:
            raise _Rejected(422, "You must confirm you have the rights to dub this video (consent).")
        url = (f.get("source_url") or "").strip() or None
        if (reader.staged is None) == (url is None):
            raise _Rejected(422, "Provide exactly one of a video file or a source URL.")
        src = f.get("source_language", "tr").strip()
        tgt = f.get("target_language", "en").strip()
        if url is not None:
            try:
                validate_url(url, settings)
            except UrlRejected as e:
                raise _Rejected(422, str(e)) from None
        req = JobRequest(
            source_path=reader.staged,
            source_url=url,
            original_filename=_display_filename(reader.filename) if reader.filename else None,
            source_language=src,
            target_language=tgt,
            consent_confirmed=consent,
            pause_after_translation=f.get("pause_after_translation", "").strip().lower() in _TRUE,
            audio_stream_index=_optional_int(f.get("audio_stream_index")),
        )
        try:
            with sf() as s:
                return create_job(s, settings, req, source_sha256=reader.sha256 or None)
        except ValueError as e:
            raise _Rejected(422, str(e)) from None

    @app.post("/api/jobs")
    async def post_job(request: Request) -> JSONResponse:
        reader = await _read_form(request, settings)
        try:
            job, created = await run_in_threadpool(_create, reader)
        except BaseException:
            reader.discard()
            raise
        if not created:
            reader.discard()
        with sf() as s:
            body = _job_out(job, settings, s).model_dump(mode="json")
        return JSONResponse(body, status_code=201 if created else 200)

    @app.get("/api/jobs")
    def list_jobs() -> list[JobSummary]:
        with sf() as s:
            jobs = s.scalars(select(Job).order_by(Job.created_at.desc(), Job.id.desc())).all()
            return [JobSummary.model_validate(j) for j in jobs]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> JobOut:
        with sf() as s:
            return _job_out(_get_job(s, job_id), settings, s)

    @app.get("/api/jobs/{job_id}/stages")
    def get_stages(job_id: str) -> list[StageRunOut]:
        with sf() as s:
            _get_job(s, job_id)
            runs = s.scalars(select(StageRun).where(StageRun.job_id == job_id)).all()
            runs = sorted(runs, key=lambda r: (_STAGE_ORDER.get(r.stage, len(_STAGE_ORDER)), r.attempt))
            return [StageRunOut.model_validate(r) for r in runs]

    @app.get("/api/jobs/{job_id}/artifacts")
    def get_artifacts(job_id: str) -> list[ArtifactOut]:
        with sf() as s:
            _get_job(s, job_id)
            rows = s.scalars(
                select(Artifact)
                .where(Artifact.job_id == job_id, Artifact.downloadable.is_(True))
                .order_by(Artifact.created_at, Artifact.name)
            ).all()
            return [ArtifactOut.model_validate(a) for a in rows]

    def _serve(job_id: str, name: str, missing: str) -> FileResponse:
        with sf() as s:
            job = _get_job(s, job_id)
            art = s.scalar(
                select(Artifact).where(
                    Artifact.job_id == job_id, Artifact.name == name, Artifact.downloadable.is_(True)
                )
            )
            original = job.original_filename
        if art is None:
            raise HTTPException(404, missing)
        root = JobPaths(settings.data_dir, job_id).root.resolve()
        path = (root / art.path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, missing)
        filename = path.name
        if name == "dubbed":
            filename = f"{Path(original).stem or 'video'}_dubbed{path.suffix}"
        return FileResponse(path, filename=filename)

    @app.get("/api/jobs/{job_id}/download")
    def download_primary(job_id: str) -> FileResponse:
        return _serve(job_id, "dubbed", "No output yet.")

    @app.get("/api/jobs/{job_id}/download/{artifact_name:path}")
    def download_named(job_id: str, artifact_name: str) -> FileResponse:
        return _serve(job_id, artifact_name, "No such file.")

    def _transition(job_id: str, allowed: list[JobStatus], values: dict[str, Any], conflict: str) -> JobOut:
        with sf() as s:
            result = s.execute(
                update(Job)
                .where(Job.id == job_id, Job.status.in_([a.value for a in allowed]))
                .values(**values)
            )
            s.commit()
            job = _get_job(s, job_id)
            if result.rowcount != 1:  # type: ignore[attr-defined]
                raise HTTPException(409, conflict)
            return _job_out(job, settings, s)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> JobOut:
        return _transition(
            job_id,
            [JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED],
            {"status": JobStatus.CANCELLED.value},
            "The job cannot be cancelled in its current state.",
        )

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> JobOut:
        """Also runs a COMPLETED job again (the same conditional reset as `dubber jobs rerun`)."""
        with sf() as s:
            _get_job(s, job_id)
            if not requeue_for_rerun(s, job_id):
                raise HTTPException(409, "The job cannot be retried in its current state.")
            return _job_out(_get_job(s, job_id), settings, s)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    dist = _frontend_dist()
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app

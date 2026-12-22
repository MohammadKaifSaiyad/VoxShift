"""GENERATING_TTS for the demo slice: one private Kaggle run transcribes, translates and synthesizes
(D-104 to D-108; SPEC 6.7).

`run` exports the job's 16 kHz mono audio as a remote batch, uploads only that as a private Kaggle
dataset (D-106), pushes a private GPU script kernel built by `providers/kaggle_slice/package.py`, waits
for it, downloads and validates `result.zip` with the Phase 1 importer's checks, and returns the files as
ordinary StageOutputs; Segment rows go into the buffered stage session. The engine publishes and commits
them; `after_success` then marks the batch IMPORTED and deletes the Kaggle copies.

Rules this module keeps:
- Never two kernels for one input. A run first adopts this job's open batch for the same input hash.
  Slugs derive from the batch id and every remote object is recorded before it is created, so a crash
  after a push is found again (status check) instead of pushed again; a push whose outcome is unknown is
  likewise followed by a status check.
- Network trouble while waiting or downloading is retried in place with backoff, never resubmitted.
- The GPU budget (D-107) is checked before anything is uploaded or pushed.
- Batch bookkeeping uses short sessions of its own; `ctx.session` is never flushed (R17).
- Raw Kaggle CLI output goes only to the attempt's `kaggle.log`; logging carries ids, states and
  durations, never transcript or translation text (CLAUDE.md rule 8).
"""

import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn, TypeVar

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch.export import export_batch, record_remote_run
from dubber.batch.importer import ImportRejected, StagedResult, validate_and_stage
from dubber.batch.manifest import (
    INPUT_MANIFEST,
    INPUT_ZIP,
    OPEN_STATUSES,
    REQUEST,
    BatchStatus,
    read_request,
    snapshot_hash,
)
from dubber.config import Settings
from dubber.db.models import (
    Artifact,
    CleanupStatus,
    DubStatus,
    Job,
    JobStatus,
    RemoteBatch,
    RemoteCopy,
    Segment,
    StageRun,
    StageRunStatus,
    utcnow,
)
from dubber.engine.base import StageContext, StageOutput
from dubber.engine.runner import stage_input_hash
from dubber.errors import DubberError, Fatal, Retryable
from dubber.hashing import code_identity_of, short
from dubber.remote.kaggle import (
    KaggleClient,
    KaggleDatasetNotReady,
    KaggleNotFound,
    KaggleNotSetUp,
    KagglePushUnknown,
    KaggleTransient,
    KernelState,
)
from dubber.stages import Stage
from dubber.storage import JobPaths

_log = logging.getLogger(__name__)
_T = TypeVar("_T")

STAGE = Stage.GENERATING_TTS
PLATFORM = "kaggle"
SOURCE = "source_16k_mono"
PACKAGE_PATH = Path(__file__).resolve().parents[5] / "providers" / "kaggle_slice" / "package.py"

GIVE_UP_S = 24 * 3600.0  # stop waiting after this long without one successful status call
NOT_FOUND_GRACE_S = 600.0  # a kernel missing for this long is gone (not a hiccup right after a push)
_BACKOFF_S = (30.0, 60.0, 120.0, 240.0, 300.0)  # scaled by kaggle_poll_s / 30
_DEADLINE_MARGIN_S = 120  # S17: the runner's deadline is the kernel timeout minus this
_MAX_PUSH_TRIES = 3
_SOURCE_BYTES_PER_S = 16000 * 2  # 16 kHz mono s16
_ESTIMATE_BYTES_PER_S = 48000
_LOG_CAP = 10 * 1024 * 1024
_JSON_CAP = 64 * 1024 * 1024
_DATASET_FILES = (REQUEST, INPUT_MANIFEST, INPUT_ZIP)  # D-106: nothing else is uploaded
_DATASET_KIND = "input_dataset"
_KERNEL_KINDS = ("notebook", "output_version")
_TTS_NAME = re.compile(r"tts_(\d{6})")
_SKIP_REASON = re.compile(r"[a-z_]{1,32}")
_FLAG = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_FIXED_OUTPUTS = {
    "transcription": ("transcript", "transcription/transcription.{h}.json"),
    "translations": ("translations", "translation/translations.{h}.json"),
    "report": ("report", "output/report.{h}.json"),
}

CANCELLED_MESSAGE = "Cancelled while waiting for Kaggle."
LOST_MESSAGE = "This run no longer owns the job; the next run picks up the Kaggle batch."
NO_ANSWER_MESSAGE = (
    "Kaggle has not answered for 24 hours; the run may still finish there. Retry the job to check again."
)
NOT_ATTACHED_MESSAGE = "Kaggle could not attach the uploaded audio to the run; retry the job later."
GONE_MESSAGE = "The Kaggle run is no longer on Kaggle; retry the job to run it again."
KAGGLE_CANCELLED_MESSAGE = "The Kaggle run was cancelled on Kaggle; retry the job to run it again."
FAILED_MESSAGE = "The Kaggle run failed; see {log}."
NO_RESULT_MESSAGE = "The Kaggle run finished without a result; see {log}."
STALE_MESSAGE = "The job was edited while Kaggle was running; retry the job to run it again."
MALFORMED_MESSAGE = "The Kaggle result is malformed; retry the job to run it again."
CODE_CHANGED_MESSAGE = "The VoxShift code changed while this step was starting; retrying."
BUDGET_MESSAGE = (
    "Kaggle GPU budget ({budget:g} h, D-107) would be exceeded: {used:.2f} h used. "
    "Ask the owner before raising KAGGLE_GPU_BUDGET_HOURS."
)


# --- the runner package (loaded by path: providers/kaggle_slice never becomes a dubber import) ---------


def _package() -> ModuleType:
    """Load package.py fresh each time, so the kernel and the identity always match the files on disk."""
    spec = importlib.util.spec_from_file_location("voxshift_kaggle_slice_package", PACKAGE_PATH)
    if spec is None or spec.loader is None or not PACKAGE_PATH.is_file():
        raise Fatal("The Kaggle runner package (providers/kaggle_slice) is missing.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- small helpers ---------------------------------------------------------------------------------


def kernel_timeout_s(settings: Settings, audio_s: float) -> int:
    per_audio = settings.kaggle_timeout_floor_s + settings.kaggle_timeout_per_audio_s * audio_s
    return int(min(settings.kaggle_timeout_cap_s, per_audio))


def _audio_seconds(size_bytes: int) -> float:
    return size_bytes / _SOURCE_BYTES_PER_S


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _slugs(batch_id: str) -> tuple[str, str]:
    """(dataset slug, kernel slug): lower-case, 18-19 characters, fixed per batch."""
    return f"vs-in-{batch_id[:12]}", f"vs-run-{batch_id[:12]}"


def _url(target: str, ref: str) -> str:
    return f"https://www.kaggle.com/{'datasets' if target == 'dataset' else 'code'}/{ref}"


def _seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _bounded(start: datetime, end: datetime, cap: float | None) -> float:
    secs = max(0.0, (end - start).total_seconds())
    return min(secs, cap) if cap is not None else secs


def _copy_log(src: Path, dest: Path) -> bool:
    """Append at most _LOG_CAP bytes of `src` (a kernel log: stage names and counts only) to `dest`."""
    if not src.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as f, dest.open("ab") as out:
        out.write(f.read(_LOG_CAP))
    return True


def _note(dest: Path, line: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _session_factory(session: Session) -> sessionmaker[Session]:
    return sessionmaker(bind=session.get_bind(), expire_on_commit=False)


# --- the GPU budget (D-107, S6) ------------------------------------------------------------------------


def gpu_hours_used(session: Session) -> float:
    """Kaggle GPU hours already spent or committed, over all jobs.

    IMPORTED: the runner's own time (`transfer_metrics.session_s`), else submit-to-finish wall time.
    SUBMITTED, or ended without a known finish (a local cancel cannot stop the kernel): the full timeout.
    FAILED/CANCELLED/SUPERSEDED with a known finish: submit-to-finish, capped by the timeout.
    Batches never submitted cost nothing.
    """
    now = utcnow()
    total = 0.0
    batches = session.scalars(
        select(RemoteBatch).where(
            RemoteBatch.execution_host == PLATFORM, RemoteBatch.submitted_at.is_not(None)
        )
    ).all()
    for b in batches:
        assert b.submitted_at is not None
        if b.status == BatchStatus.IMPORTED.value:
            own = _seconds(b.transfer_metrics.get("session_s"))
            end = b.remote_finished_at or b.imported_at or now
            total += own if own is not None else _bounded(b.submitted_at, end, b.timeout_s)
        elif b.status == BatchStatus.SUBMITTED.value or b.remote_finished_at is None:
            total += b.timeout_s if b.timeout_s is not None else _bounded(b.submitted_at, now, None)
        else:
            total += _bounded(b.submitted_at, b.remote_finished_at, b.timeout_s)
    return total / 3600


def _check_budget(sf: sessionmaker[Session], settings: Settings, timeout_s: int) -> None:
    with sf() as s:
        used = gpu_hours_used(s)
    budget = settings.kaggle_gpu_budget_hours
    if used + timeout_s / 3600 > budget:
        raise Fatal(BUDGET_MESSAGE.format(budget=budget, used=used))


# --- batch bookkeeping (short sessions) ----------------------------------------------------------------


@dataclass(frozen=True)
class _Batch:
    batch_id: str
    status: str
    remote_run_id: str | None
    submitted_at: datetime | None
    setup_metrics: dict[str, Any]
    queue_metrics: dict[str, Any]

    @classmethod
    def of(cls, b: RemoteBatch) -> "_Batch":
        return cls(
            b.batch_id,
            b.status,
            b.remote_run_id,
            b.submitted_at,
            dict(b.setup_metrics),
            dict(b.queue_metrics),
        )


def _close(
    sf: sessionmaker[Session],
    batch_id: str,
    status: BatchStatus,
    *,
    finished: bool,
    submitted_at: datetime | None = None,
) -> None:
    """Move an open batch to `status`; `finished` records that the kernel is known to have stopped."""
    values: dict[str, Any] = {"status": status.value}
    if finished:
        values["remote_finished_at"] = func.coalesce(RemoteBatch.remote_finished_at, utcnow())
    if submitted_at is not None:  # kernels were pushed: their (short) GPU time counts (D-107)
        values["submitted_at"] = func.coalesce(RemoteBatch.submitted_at, submitted_at)
        values["execution_host"] = PLATFORM
    with sf() as s:
        s.execute(
            update(RemoteBatch)
            .where(RemoteBatch.batch_id == batch_id, RemoteBatch.status.in_(OPEN_STATUSES))
            .values(**values)
        )
        s.commit()


@contextmanager
def _fatal_fails_batch(sf: sessionmaker[Session], batch_id: str) -> Iterator[None]:
    """A Kaggle answer that rules this batch out (not a set-up problem the owner can fix) fails it."""
    try:
        yield
    except Fatal as exc:
        if not isinstance(exc, KaggleNotSetUp):
            _close(sf, batch_id, BatchStatus.FAILED, finished=True)
        raise


def _track(
    sf: sessionmaker[Session],
    batch_id: str,
    kind: str,
    ref: str,
    setup: dict[str, Any],
    timeout_s: int | None = None,
) -> None:
    """Record a remote copy (pending cleanup) before it is created, plus the batch's setup facts."""
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None:
            raise Fatal("The batch for this run is gone.")
        known = s.scalar(
            select(RemoteCopy.id).where(
                RemoteCopy.batch_id == batch_id,
                RemoteCopy.platform == PLATFORM,
                RemoteCopy.kind == kind,
                RemoteCopy.remote_object_id == ref,
                RemoteCopy.remote_object_version.is_(None),
            )
        )
        if known is None:
            s.add(
                RemoteCopy(
                    batch_id=batch_id,
                    platform=PLATFORM,
                    remote_object_id=ref,
                    kind=kind,
                    cleanup_status=CleanupStatus.PENDING.value,
                )
            )
        batch.setup_metrics = {**batch.setup_metrics, **setup}
        if timeout_s is not None:
            batch.timeout_s = float(timeout_s)
        s.commit()


def _record_state(
    sf: sessionmaker[Session], batch_id: str, state: KernelState, first_running_at: str | None
) -> None:
    now = utcnow()
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None:
            return
        batch.queue_metrics = {
            **batch.queue_metrics,
            "kernel_state": state.value,
            "updated_at": _iso(now),
            "first_running_at": first_running_at,
        }
        if state == KernelState.RUNNING and batch.remote_started_at is None:
            batch.remote_started_at = now
        if state in (KernelState.COMPLETE, KernelState.ERROR, KernelState.CANCELLED):
            batch.remote_finished_at = batch.remote_finished_at or now
        s.commit()


def _request(paths: JobPaths, batch_id: str) -> dict[str, Any] | None:
    try:
        return read_request(paths.batches_dir / batch_id)
    except Fatal:
        return None


def _adopt(sf: sessionmaker[Session], paths: JobPaths, job_id: str, ih: str) -> _Batch | None:
    """This job's open batch for exactly this input (a restart or a retry continues it)."""
    with sf() as s:
        rows = s.scalars(
            select(RemoteBatch).where(RemoteBatch.job_id == job_id, RemoteBatch.status.in_(OPEN_STATUSES))
        ).all()
    found: list[RemoteBatch] = []
    for b in rows:
        req = _request(paths, b.batch_id)
        if req is None:
            _log.warning("job %s: batch %s has unreadable local files; not adopting it", job_id, b.batch_id)
            continue
        if req["stage"] == STAGE.value and req["input_hash"] == ih and req["batch_id"] == b.batch_id:
            found.append(b)
    if not found:
        return None
    if len(found) > 1:
        _log.warning("job %s: %d open batches for one input; adopting the newest", job_id, len(found))
    epoch = datetime.min.replace(tzinfo=UTC)
    best = max(found, key=lambda b: (b.status == BatchStatus.SUBMITTED.value, b.submitted_at or epoch))
    return _Batch.of(best)


# --- talking to Kaggle while the job may be cancelled --------------------------------------------------


class _Remote:
    """One attempt's Kaggle conversation: the client, its log, patient retries and the cancel check."""

    def __init__(self, sf: sessionmaker[Session], settings: Settings, job_id: str, klog: Path) -> None:
        self.sf = sf
        self.settings = settings
        self.job_id = job_id
        self.klog = klog
        self.client = KaggleClient(settings)
        self.poll = max(settings.kaggle_poll_s, 0.001)
        self.batch_id: str | None = None

    def check_job(self) -> None:
        """Cancel (or any end state) closes the batch as CANCELLED; QUEUED means a Retry or a lease
        requeue gave the job to a new run, which adopts the open batch, so it is left alone."""
        with self.sf() as s:
            status = s.scalar(select(Job.status).where(Job.id == self.job_id))
        if status == JobStatus.RUNNING.value:
            return
        if status == JobStatus.QUEUED.value:
            _log.info("job %s: requeued while waiting for Kaggle; leaving the batch open", self.job_id)
            raise Fatal(LOST_MESSAGE)
        if self.batch_id is not None:
            _close(self.sf, self.batch_id, BatchStatus.CANCELLED, finished=False)
        _log.info("job %s: cancelled while waiting for Kaggle", self.job_id)
        raise Fatal(CANCELLED_MESSAGE)

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            time.sleep(min(left, self.poll))
            self.check_job()

    def patiently(self, call: Callable[[], _T]) -> _T:
        """Retry `call` through network trouble (backoff 30..300 s, scaled by kaggle_poll_s / 30)."""
        since = time.monotonic()
        step = 0
        while True:
            self.check_job()
            try:
                return call()
            except KaggleTransient:
                if time.monotonic() - since >= GIVE_UP_S:
                    raise Fatal(NO_ANSWER_MESSAGE) from None
                delay = _BACKOFF_S[min(step, len(_BACKOFF_S) - 1)] * self.poll / 30.0
                step += 1
                _log.info("job %s: Kaggle unreachable; retrying in %.0f s", self.job_id, delay)
                self.sleep(delay)

    def status(self, ref: str) -> KernelState:
        return self.patiently(lambda: self.client.status(ref, log_path=self.klog))


# --- the stage -----------------------------------------------------------------------------------------


class RemoteTtsStage:
    stage = STAGE
    version = 1
    config_keys: tuple[str, ...] = (
        "slice_asr_model",
        "slice_asr_beam_size",
        "slice_mt_model",
        "slice_tts_cfg",
        "slice_tts_exaggeration",
        "slice_tts_seed",
    )

    # -- engine hooks ------------------------------------------------------------------------------

    def code_identity(self) -> str:
        """This module plus everything that decides the remote result (the runner package)."""
        own = code_identity_of([Path(__file__)], f"dubber {package_version('dubber')} remote_tts")
        runner = str(_package().runner_code_identity())
        return hashlib.sha256(f"{own}\0{runner}".encode()).hexdigest()

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {SOURCE: _source(ctx).sha256}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {"source_language": ctx.job.source_language, "target_language": ctx.job.target_language}

    def estimate_bytes(self, ctx: StageContext) -> int:
        return int(_audio_seconds(_source(ctx).size) * _ESTIMATE_BYTES_PER_S)

    def after_success(
        self, sf: sessionmaker[Session], job_id: str, stage_run_id: str, settings: Settings
    ) -> None:
        """Mark the batch that produced this result IMPORTED and delete its Kaggle copies."""
        with sf() as s:
            run = s.get(StageRun, stage_run_id)
            if run is None or run.input_hash is None:
                return
            if run.status == StageRunStatus.SUCCEEDED.value:
                result_run: StageRun | None = run
            else:  # REUSED: the result lives in the latest SUCCEEDED run with this hash
                result_run = _latest_success(s, job_id, run.input_hash)
        if result_run is not None:
            _settle(sf, settings, job_id, result_run)

    # -- run ---------------------------------------------------------------------------------------

    def run(self, ctx: StageContext) -> list[StageOutput]:
        settings, paths, job_id = ctx.settings, ctx.paths, ctx.job.id
        sf = _session_factory(ctx.session)
        adir = paths.attempt_dir(STAGE, ctx.attempt)
        stderr = adir / "stderr.log"
        stderr_rel = stderr.relative_to(paths.root).as_posix()
        remote = _Remote(sf, settings, job_id, adir / "kaggle.log")

        ih = stage_input_hash(self, ctx)
        _check_recorded_hash(sf, job_id, ctx.attempt, ih)
        try:
            sweep_remote_cleanup(sf, settings)
        except Exception as exc:  # noqa: BLE001 - cleanup of earlier runs must not block this one
            _log.warning("job %s: remote cleanup sweep failed with %s", job_id, type(exc).__name__)
        username = remote.client.username(log_path=remote.klog)
        timeout = kernel_timeout_s(settings, _audio_seconds(_source(ctx).size))

        batch = _adopt(sf, paths, job_id, ih)
        kernel_ref: str | None = None
        if batch is not None:
            remote.batch_id = batch.batch_id
            _log.info("job %s: adopting %s batch %s", job_id, batch.status, batch.batch_id)
            kernel_ref = batch.remote_run_id if batch.status == BatchStatus.SUBMITTED.value else None
            if kernel_ref is None:
                kernel_ref = _pushed_before(remote, batch)
        if kernel_ref is None:
            _check_budget(sf, settings, timeout)
            if batch is None:
                exported = export_batch(
                    sf, settings, job_id, STAGE, [SOURCE], stage_version=self.version, input_hash=ih,
                    attempt=ctx.attempt,
                )  # fmt: skip
                batch = _Batch.of(exported)
                remote.batch_id = batch.batch_id
            kernel_ref = _submit(remote, batch.batch_id, paths, username, timeout, self.config_keys)
        assert batch is not None
        bdir = paths.batches_dir / batch.batch_id
        request = read_request(bdir)

        _wait(remote, batch, kernel_ref, ctx.tmp_dir, stderr, stderr_rel)
        staged = _fetch(remote, batch.batch_id, kernel_ref, bdir, ctx.tmp_dir, adir, stderr, stderr_rel)
        with sf() as s:
            current = snapshot_hash(s, job_id, STAGE)
        if current != request["snapshot_hash"]:
            _close(sf, batch.batch_id, BatchStatus.SUPERSEDED, finished=False)
            raise Fatal(STALE_MESSAGE)
        try:
            outputs, rows = _outputs_and_segments(staged, job_id, short(ih))
        except _Malformed as exc:
            _log.warning("job %s: batch %s result is malformed (%s)", job_id, batch.batch_id, exc.where)
            _close(sf, batch.batch_id, BatchStatus.FAILED, finished=True)
            raise Fatal(MALFORMED_MESSAGE) from None

        for old in ctx.session.scalars(select(Segment).where(Segment.job_id == job_id)).all():
            ctx.session.delete(old)  # buffered: the engine commits the swap with the artifacts
        ctx.session.add_all(rows)
        dubbed = sum(1 for r in rows if r.dub_status == DubStatus.SYNTHESIZED.value)
        if dubbed == 0:
            ctx.warnings.append("no_speech_dubbed")
        _log.info(
            "job %s: batch %s imported: %d segments, %d dubbed", job_id, batch.batch_id, len(rows), dubbed
        )
        return outputs


def _source(ctx: StageContext) -> Artifact:
    art = ctx.session.scalar(select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name == SOURCE))
    if art is None:
        raise Fatal("Required input 'source_16k_mono' is missing; run EXTRACTING_AUDIO first.")
    return art


def _check_recorded_hash(sf: sessionmaker[Session], job_id: str, attempt: int, ih: str) -> None:
    """The batch is named by the engine's hash for this attempt; a code edit in between must not split it."""
    with sf() as s:
        recorded = s.scalar(
            select(StageRun.input_hash).where(
                StageRun.job_id == job_id, StageRun.stage == STAGE.value, StageRun.attempt == attempt
            )
        )
    if recorded != ih:
        raise Retryable(CODE_CHANGED_MESSAGE)


def _pushed_before(remote: _Remote, batch: _Batch) -> str | None:
    """An EXPORTED batch whose kernel was pushed before a crash: adopt that kernel, never push again."""
    ref = batch.setup_metrics.get("kernel_ref")
    if not isinstance(ref, str):
        return None  # the push step was never reached
    try:
        remote.status(ref)
    except KaggleNotFound:
        return None
    record_remote_run(remote.sf, remote.job_id, batch.batch_id, PLATFORM, ref, 1)
    _log.info("job %s: batch %s: its kernel was already on Kaggle; adopted it", remote.job_id, batch.batch_id)
    return ref


def _dataset_folder(bdir: Path) -> Path:
    """batch_dir/dataset/ with exactly the request, the input manifest and input.zip (D-106)."""
    folder = bdir / "dataset"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    for name in _DATASET_FILES:
        try:
            os.link(bdir / name, folder / name)
        except OSError:
            shutil.copyfile(bdir / name, folder / name)
    return folder


def _submit(
    remote: _Remote, batch_id: str, paths: JobPaths, username: str, timeout: int, config_keys: Sequence[str]
) -> str:
    sf, client, klog = remote.sf, remote.client, remote.klog
    bdir = paths.batches_dir / batch_id
    ds_slug, kernel_slug = _slugs(batch_id)
    ds_ref, kernel_ref = f"{username}/{ds_slug}", f"{username}/{kernel_slug}"
    ready_poll = max(0.01, min(10.0, remote.settings.kaggle_poll_s))

    _track(sf, batch_id, _DATASET_KIND, ds_ref, {"dataset_ref": ds_ref})
    started = time.monotonic()
    with _fatal_fails_batch(sf, batch_id):
        client.create_dataset(_dataset_folder(bdir), ds_slug, ds_slug, log_path=klog)
        client.wait_dataset_ready(ds_ref, poll_s=ready_poll, log_path=klog)
        config: dict[str, Any] = {k: getattr(remote.settings, k) for k in config_keys}
        config["deadline_s"] = timeout - _DEADLINE_MARGIN_S  # S17
        try:
            kdir = _package().build_kernel(
                bdir / "kernel", dataset_ref=ds_ref, kernel_slug=kernel_slug, username=username, config=config
            )
        except ValueError as exc:  # fixed text from the packager (settings or names), never segment text
            raise Fatal(f"The Kaggle run could not be prepared: {exc}") from None
    upload_s = round(time.monotonic() - started, 3)
    _track(
        sf,
        batch_id,
        "notebook",
        kernel_ref,
        {"kernel_ref": kernel_ref, "kernel_timeout_s": timeout, "upload_s": upload_s},
        timeout_s=timeout,
    )
    remote.check_job()  # a cancel during the upload stops before any GPU time
    ref = _push(remote, Path(kdir), ds_ref, kernel_ref, timeout, ready_poll)
    record_remote_run(sf, remote.job_id, batch_id, PLATFORM, ref, 1)
    _log.info("job %s: batch %s submitted (timeout %d s)", remote.job_id, batch_id, timeout)
    return ref


def _push(remote: _Remote, kdir: Path, ds_ref: str, kernel_ref: str, timeout: int, ready_poll: float) -> str:
    """Push once. Dataset not attached yet: wait and push again (at most 3 pushes). Outcome unknown
    (S9): a kernel that exists is adopted; a 404 means nothing reached Kaggle, so push once more."""
    assert remote.batch_id is not None
    batch_id, client, klog = remote.batch_id, remote.client, remote.klog
    first_push = utcnow()
    not_ready = 0
    repushed = False
    while True:
        remote.check_job()
        try:
            with _fatal_fails_batch(remote.sf, batch_id):
                return client.push_kernel(kdir, timeout, log_path=klog)
        except KaggleDatasetNotReady:
            not_ready += 1
            _log.info("job %s: batch %s: dataset not attached yet (%d)", remote.job_id, batch_id, not_ready)
            if not_ready >= _MAX_PUSH_TRIES:
                _close(remote.sf, batch_id, BatchStatus.FAILED, finished=True, submitted_at=first_push)
                raise Fatal(NOT_ATTACHED_MESSAGE) from None
            with _fatal_fails_batch(remote.sf, batch_id):
                client.wait_dataset_ready(ds_ref, poll_s=ready_poll, log_path=klog)
        except KagglePushUnknown as unknown:
            _log.info("job %s: batch %s: push outcome unknown; checking", remote.job_id, batch_id)
            try:
                remote.status(kernel_ref)
            except KaggleNotFound:
                if repushed:
                    raise unknown from None  # Retryable: the next attempt adopts the batch and checks again
                repushed = True
                continue
            return kernel_ref


def _wait(remote: _Remote, batch: _Batch, ref: str, tmp_dir: Path, stderr: Path, stderr_rel: str) -> None:
    batch_id = batch.batch_id
    last = batch.queue_metrics.get("kernel_state")
    first_running = batch.queue_metrics.get("first_running_at")
    missing_since: float | None = None
    started = time.monotonic()
    while True:
        try:
            state = remote.status(ref)
        except KaggleNotFound:
            now = time.monotonic()
            missing_since = now if missing_since is None else missing_since
            if now - missing_since >= NOT_FOUND_GRACE_S:
                _close(remote.sf, batch_id, BatchStatus.FAILED, finished=True)
                raise Fatal(GONE_MESSAGE) from None
            remote.sleep(remote.poll)
            continue
        missing_since = None
        if state.value != last:
            if state == KernelState.RUNNING and first_running is None:
                first_running = _iso(utcnow())
            _record_state(remote.sf, batch_id, state, first_running)
            _log.info(
                "job %s: batch %s kernel %s after %.0f s", remote.job_id, batch_id, state.value,
                time.monotonic() - started,
            )  # fmt: skip
            last = state.value
        if state == KernelState.COMPLETE:
            return
        if state == KernelState.ERROR:
            _kernel_failed(remote, batch_id, ref, tmp_dir, stderr, stderr_rel)
        if state == KernelState.CANCELLED:
            _close(remote.sf, batch_id, BatchStatus.CANCELLED, finished=True)
            raise Fatal(KAGGLE_CANCELLED_MESSAGE)
        remote.sleep(remote.poll)  # QUEUED, RUNNING and UNKNOWN keep polling


def _kernel_failed(
    remote: _Remote, batch_id: str, ref: str, tmp_dir: Path, stderr: Path, stderr_rel: str
) -> NoReturn:
    _close(remote.sf, batch_id, BatchStatus.FAILED, finished=True)
    where = tmp_dir / "remote-error"
    saved = False
    try:
        remote.client.download_output(ref, where, log_path=remote.klog)
        saved = _copy_log(where / f"{ref.rsplit('/', 1)[-1]}.log", stderr)
    except DubberError as exc:  # best effort: the failure itself is what the owner needs to see
        _log.info("job %s: batch %s: no kernel log (%s)", remote.job_id, batch_id, type(exc).__name__)
    if not saved:
        _note(stderr, "The Kaggle run's own log could not be downloaded; see kaggle.log next to this file.")
    _log.info("job %s: batch %s: the Kaggle run failed", remote.job_id, batch_id)
    raise Fatal(FAILED_MESSAGE.format(log=stderr_rel))


def _fetch(
    remote: _Remote,
    batch_id: str,
    ref: str,
    bdir: Path,
    tmp_dir: Path,
    adir: Path,
    stderr: Path,
    stderr_rel: str,
) -> StagedResult:
    """Download the outputs (retrying through network trouble) and validate them like an import."""
    where = tmp_dir / "remote"
    started = time.monotonic()
    remote.patiently(lambda: remote.client.download_output(ref, where, log_path=remote.klog))
    download_s = round(time.monotonic() - started, 3)
    try:
        kernel_log = where / f"{ref.rsplit('/', 1)[-1]}.log"
        result_zip = where / "result.zip"
        if not result_zip.is_file():
            if not _copy_log(kernel_log, stderr):
                _note(stderr, "The Kaggle run left no result and no log.")
            _close(remote.sf, batch_id, BatchStatus.FAILED, finished=True)
            raise Fatal(NO_RESULT_MESSAGE.format(log=stderr_rel))
        _copy_log(kernel_log, adir / "kernel.log")
        result_bytes = result_zip.stat().st_size
        try:
            staged = validate_and_stage(remote.settings, bdir, result_zip, tmp_dir / "staged")
        except ImportRejected as exc:
            _log.warning("job %s: batch %s result rejected (%s)", remote.job_id, batch_id, exc.code)
            _close(remote.sf, batch_id, BatchStatus.FAILED, finished=True)
            raise
    finally:
        shutil.rmtree(where, ignore_errors=True)  # staging holds its own copy
    with remote.sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is not None and batch.status == BatchStatus.SUBMITTED.value:
            batch.result_manifest_sha256 = staged.manifest_sha256
            batch.transfer_metrics = {
                **batch.transfer_metrics,
                "download_s": download_s,
                "result_bytes": result_bytes,
            }
            s.commit()
    return staged


# --- the result: outputs and Segment rows --------------------------------------------------------------


class _Malformed(Exception):
    """Shape problem in the result; `where` is a fixed label, never content."""

    def __init__(self, where: str) -> None:
        super().__init__(where)
        self.where = where


def _read_doc(path: Path, where: str) -> list[dict[str, Any]]:
    try:
        if path.stat().st_size > _JSON_CAP:
            raise _Malformed(where)
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        raise _Malformed(where) from None
    segs = doc.get("segments") if isinstance(doc, dict) else None
    if not isinstance(segs, list) or not all(isinstance(x, dict) for x in segs):
        raise _Malformed(where)
    return segs


def _int(v: object, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise _Malformed(where)
    return v


def _num(v: object, where: str, *, optional: bool = False) -> float | None:
    if v is None and optional:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise _Malformed(where)
    return float(v)


def _text(v: object, where: str, *, optional: bool = False) -> str | None:
    if v is None and optional:
        return None
    if not isinstance(v, str):
        raise _Malformed(where)
    return v


def _skip(v: object) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str) or _SKIP_REASON.fullmatch(v) is None:
        raise _Malformed("skip_reason")
    return v


def _flags(v: object) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(f, str) and _FLAG.fullmatch(f) for f in v):
        raise _Malformed("flags")
    return list(v)


def _by_idx(segs: list[dict[str, Any]], where: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for seg in segs:
        idx = _int(seg.get("idx"), where)
        if idx in out:
            raise _Malformed(where)
        out[idx] = seg
    return out


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            rate, frames = w.getframerate(), w.getnframes()
    except (wave.Error, EOFError, OSError):
        raise _Malformed("tts wav") from None
    if rate <= 0:
        raise _Malformed("tts wav")
    return frames / rate


def _outputs_and_segments(
    staged: StagedResult, job_id: str, h: str
) -> tuple[list[StageOutput], list[Segment]]:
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
            raise _Malformed("output name")
        if o.kind != kind:
            raise _Malformed("output kind")
        files[o.name] = o.path
        outputs.append(StageOutput(o.name, kind, o.path, final))
    if not _FIXED_OUTPUTS.keys() <= files.keys():
        raise _Malformed("missing output")

    source = _by_idx(_read_doc(files["transcription"], "transcription"), "transcription")
    target = _by_idx(_read_doc(files["translations"], "translations"), "translations")
    if source.keys() != target.keys() or not tts.keys() <= source.keys():
        raise _Malformed("segment index")
    rows: list[Segment] = []
    for idx in sorted(source):
        src, tgt = source[idx], target[idx]
        start = _num(src.get("start"), "start")
        end = _num(src.get("end"), "end")
        assert start is not None and end is not None
        if not 0 <= start <= end:
            raise _Malformed("times")
        dubbed = idx in tts
        reason = _skip(tgt.get("skip_reason")) or _skip(src.get("skip_reason"))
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
    return outputs, rows


# --- cleanup: after success, and the sweep ---------------------------------------------------------------


def _latest_success(s: Session, job_id: str, ih: str) -> StageRun | None:
    return s.scalars(
        select(StageRun)
        .where(
            StageRun.job_id == job_id,
            StageRun.stage == STAGE.value,
            StageRun.status == StageRunStatus.SUCCEEDED.value,
            StageRun.input_hash == ih,
        )
        .order_by(StageRun.attempt.desc())
    ).first()


def _produced_by(batch: RemoteBatch, run: StageRun) -> bool:
    """A result run can only hold a batch's result if the batch was submitted before the run finished
    (a newer batch for the same input, e.g. after local result files were lost, is still in flight)."""
    if batch.submitted_at is None:
        return True
    return run.finished_at is not None and run.finished_at >= batch.submitted_at


def _settle(sf: sessionmaker[Session], settings: Settings, job_id: str, result_run: StageRun) -> None:
    """Finish the open batch whose result `result_run` holds, then clean up every Kaggle copy of
    this input's batches that is still pending (IMPORTED ones included: a retry after no_delete)."""
    paths = JobPaths(Path(settings.data_dir).resolve(), job_id)
    with sf() as s:
        rows = s.scalars(
            select(RemoteBatch).where(
                RemoteBatch.job_id == job_id,
                RemoteBatch.status.in_([*OPEN_STATUSES, BatchStatus.IMPORTED.value]),
            )
        ).all()
    mine = [b for b in rows if (req := _request(paths, b.batch_id)) and _same_input(req, b, result_run)]
    open_ = [b for b in mine if b.status in OPEN_STATUSES and _produced_by(b, result_run)]
    log_path = paths.attempt_dir(STAGE, result_run.attempt) / "kaggle.log"
    best_id: str | None = None
    if open_:
        epoch = datetime.min.replace(tzinfo=UTC)
        best_id = max(
            open_, key=lambda b: (b.status == BatchStatus.SUBMITTED.value, b.submitted_at or epoch)
        ).batch_id
        _mark_imported(sf, paths, best_id, result_run)
    for b in mine:
        if b.status == BatchStatus.IMPORTED.value or b.batch_id == best_id:
            _delete_copies(sf, settings, b.batch_id, log_path)


def _same_input(req: dict[str, Any], batch: RemoteBatch, run: StageRun) -> bool:
    return (
        req["stage"] == STAGE.value
        and req["input_hash"] == run.input_hash
        and req["batch_id"] == batch.batch_id
    )


def _mark_imported(sf: sessionmaker[Session], paths: JobPaths, batch_id: str, run: StageRun) -> None:
    now = utcnow()
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None or batch.status not in OPEN_STATUSES:
            return
        session_s = _runner_seconds(s, paths, batch.job_id, run.id)
        if session_s is None:  # S6: no runner time in the report: submit-to-finish wall time
            end = batch.remote_finished_at or now
            session_s = _bounded(batch.submitted_at, end, batch.timeout_s) if batch.submitted_at else 0.0
        res = s.execute(
            update(RemoteBatch)
            .where(RemoteBatch.batch_id == batch_id, RemoteBatch.status.in_(OPEN_STATUSES))
            .values(
                status=BatchStatus.IMPORTED.value,
                imported_at=now,
                stage_run_id=run.id,
                remote_finished_at=batch.remote_finished_at or now,
                transfer_metrics={**batch.transfer_metrics, "session_s": session_s},
            )
        )
        s.commit()
    if res.rowcount == 1:  # type: ignore[attr-defined]
        _log.info("batch %s imported by run %s (session %.0f s)", batch_id, run.id, session_s)


def _runner_seconds(s: Session, paths: JobPaths, job_id: str, run_id: str) -> float | None:
    rel = s.scalar(
        select(Artifact.path).where(
            Artifact.job_id == job_id, Artifact.stage_run_id == run_id, Artifact.name == "report"
        )
    )
    if rel is None:
        return None
    try:
        path = paths.root / rel
        if path.stat().st_size > _JSON_CAP:
            return None
        doc = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    return _seconds(doc.get("runner_elapsed_s")) if isinstance(doc, dict) else None


def _delete_copies(sf: sessionmaker[Session], settings: Settings, batch_id: str, log_path: Path) -> None:
    """Delete each pending Kaggle copy (kernel first: it uses the dataset). One that cannot be deleted
    stays PENDING with its URL, so the owner can remove it by hand (D-106)."""
    with sf() as s:
        copies = s.scalars(
            select(RemoteCopy).where(
                RemoteCopy.batch_id == batch_id,
                RemoteCopy.platform == PLATFORM,
                RemoteCopy.cleanup_status == CleanupStatus.PENDING.value,
            )
        ).all()
    groups: dict[tuple[str, str], list[str]] = {}
    for c in copies:
        target = "dataset" if c.kind == _DATASET_KIND else "kernel" if c.kind in _KERNEL_KINDS else None
        if target is not None:
            groups.setdefault((target, c.remote_object_id), []).append(c.id)
    if not groups:
        return
    client = KaggleClient(settings)
    for (target, ref), ids in sorted(groups.items(), key=lambda kv: kv[0][0] != "kernel"):
        deleted = False
        try:
            delete = client.delete_kernel if target == "kernel" else client.delete_dataset
            deleted = delete(ref, log_path=log_path)
        except DubberError as exc:
            _log.warning(
                "batch %s: could not delete the Kaggle %s (%s)", batch_id, target, type(exc).__name__
            )
        now = utcnow()
        values: dict[str, Any] = {"cleanup_requested_at": func.coalesce(RemoteCopy.cleanup_requested_at, now)}
        if deleted:
            values.update(
                cleanup_status=CleanupStatus.DELETED.value, deletion_confirmed_at=now, retention_note=None
            )
        else:
            values["retention_note"] = _url(target, ref)
        with sf() as s:
            s.execute(update(RemoteCopy).where(RemoteCopy.id.in_(ids)).values(**values))
            s.commit()
        _log.info(
            "batch %s: Kaggle %s %s", batch_id, target, "deleted" if deleted else "left for manual cleanup"
        )


def sweep_remote_cleanup(sf: sessionmaker[Session], settings: Settings) -> list[str]:
    """Best-effort cleanup the after_success hook may have missed (a crash after the success commit).

    Finishes EXPORTED/SUBMITTED GENERATING_TTS batches whose input already has a SUCCEEDED run that
    finished after the batch was submitted (and no run of that stage in progress), and retries IMPORTED
    batches with pending Kaggle copies. Returns the batch ids it handled.
    """
    with sf() as s:
        batches = s.scalars(
            select(RemoteBatch).where(RemoteBatch.status.in_([*OPEN_STATUSES, BatchStatus.IMPORTED.value]))
        ).all()
        busy = set(
            s.scalars(
                select(StageRun.job_id).where(
                    StageRun.stage == STAGE.value, StageRun.status == StageRunStatus.RUNNING.value
                )
            )
        )
        pending = set(
            s.scalars(
                select(RemoteCopy.batch_id).where(
                    RemoteCopy.platform == PLATFORM, RemoteCopy.cleanup_status == CleanupStatus.PENDING.value
                )
            )
        )
    handled: list[str] = []
    for b in batches:
        try:
            if _sweep_one(sf, settings, b, busy, pending):
                handled.append(b.batch_id)
        except Exception as exc:  # noqa: BLE001 - one batch must not stop the sweep
            _log.warning("remote cleanup of batch %s failed with %s", b.batch_id, type(exc).__name__)
    return handled


def _sweep_one(
    sf: sessionmaker[Session], settings: Settings, b: RemoteBatch, busy: set[str], pending: set[str]
) -> bool:
    paths = JobPaths(Path(settings.data_dir).resolve(), b.job_id)
    if b.status == BatchStatus.IMPORTED.value and b.batch_id not in pending:
        return False
    if b.status in OPEN_STATUSES and b.job_id in busy:
        return False
    req = _request(paths, b.batch_id)
    if req is None or req["stage"] != STAGE.value or req["batch_id"] != b.batch_id:
        return False
    with sf() as s:
        if b.status == BatchStatus.IMPORTED.value:
            run = s.get(StageRun, b.stage_run_id) if b.stage_run_id else None
        else:
            run = _latest_success(s, b.job_id, req["input_hash"])
    if b.status in OPEN_STATUSES:
        if run is None or not _produced_by(b, run):
            return False
        _mark_imported(sf, paths, b.batch_id, run)
    attempt = run.attempt if run is not None else None
    log_path = (
        paths.attempt_dir(STAGE, attempt) / "kaggle.log"
        if attempt
        else paths.batches_dir / b.batch_id / "kaggle.log"
    )
    _delete_copies(sf, settings, b.batch_id, log_path)
    return True


__all__ = ["RemoteTtsStage", "gpu_hours_used", "kernel_timeout_s", "sweep_remote_cleanup"]

"""GENERATING_TTS for the demo slice: one private Kaggle run transcribes, translates and synthesizes
(D-104 to D-108; SPEC 6.7).

`run` exports the job's 16 kHz mono audio as a remote batch, uploads only that as a private Kaggle
dataset (D-106), pushes a private GPU script kernel built by `providers/kaggle_slice/package.py`, waits
for it, downloads and validates `result.zip` with the Phase 1 importer's checks, and returns the files as
ordinary StageOutputs; Segment rows go into the buffered stage session. The engine publishes and commits
them; `after_success` then marks the batch IMPORTED and deletes the Kaggle copies. Batch bookkeeping,
the budget and cleanup live in `dubber.remote.kaggle_batches`; result parsing in `remote_tts_result`.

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
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version as package_version
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch.export import export_batch, record_remote_run
from dubber.batch.importer import ImportRejected, StagedResult, validate_and_stage
from dubber.batch.manifest import INPUT_MANIFEST, INPUT_ZIP, REQUEST, BatchStatus, read_request, snapshot_hash
from dubber.config import Settings
from dubber.db.models import (
    Artifact,
    DubStatus,
    Job,
    JobStatus,
    RemoteBatch,
    Segment,
    StageRun,
    StageRunStatus,
    utcnow,
)
from dubber.engine.base import StageContext, StageOutput
from dubber.engine.runner import stage_input_hash
from dubber.errors import DubberError, Fatal, Retryable
from dubber.hashing import code_identity_of, short
from dubber.remote import kaggle_batches as kb
from dubber.remote.kaggle import (
    KaggleClient,
    KaggleDatasetNotReady,
    KaggleNotFound,
    KaggleNotSetUp,
    KagglePushUnknown,
    KaggleSourcesInvalid,
    KaggleTransient,
    KernelState,
)
from dubber.stages import Stage
from dubber.stages_impl.remote_tts_result import MalformedResult, outputs_and_segments
from dubber.storage import JobPaths

_log = logging.getLogger(__name__)
_T = TypeVar("_T")

STAGE = Stage.GENERATING_TTS
SOURCE = "source_16k_mono"
PACKAGE_PATH = Path(__file__).resolve().parents[5] / "providers" / "kaggle_slice" / "package.py"

# Stop waiting after this long without one successful status call, and (M5) when the kernel is still
# QUEUED or UNKNOWN this long into one wait; a Retry waits again.
GIVE_UP_S = 24 * 3600.0
_NOT_STARTED = (KernelState.QUEUED, KernelState.UNKNOWN)
LOG_GIVE_UP_S = 600.0  # a failed run's log: retried this long, then left for the sweep (S23)
_BACKOFF_S = (30.0, 60.0, 120.0, 240.0, 300.0)  # scaled by kaggle_poll_s / 30
_POLLED_EVERY_S = 30.0  # queue_metrics.polled_at at most this often (scaled by kaggle_poll_s / 30)
_DEADLINE_MARGIN_S = 120  # S17: the runner's deadline is the kernel timeout minus this
_MAX_PUSH_TRIES = 3
_SOURCE_BYTES_PER_S = 16000 * 2  # 16 kHz mono s16
_ESTIMATE_BYTES_PER_S = 48000
_DATASET_FILES = (REQUEST, INPUT_MANIFEST, INPUT_ZIP)  # D-106: nothing else is uploaded

CANCELLED_MESSAGE = "Cancelled while waiting for Kaggle."
LOST_MESSAGE = "This run no longer owns the job; the next run picks up the Kaggle batch."
NO_ANSWER_MESSAGE = (
    "Kaggle has not answered for 24 hours; the run may still finish there. Retry the job to check again."
)
NOT_STARTED_MESSAGE = (
    "The Kaggle run has not started in 24 hours; it may still run there. Retry the job to wait again."
)
NOT_ATTACHED_MESSAGE = "Kaggle could not attach the uploaded audio to the run; retry the job later."
GONE_MESSAGE = "The Kaggle run is no longer on Kaggle; retry the job to run it again."
KAGGLE_CANCELLED_MESSAGE = "The Kaggle run was cancelled on Kaggle; retry the job to run it again."
FAILED_MESSAGE = "The Kaggle run failed; see {log}."
NO_RESULT_MESSAGE = "The Kaggle run finished without a result; see {log}."
STALE_MESSAGE = "The job was edited while Kaggle was running; retry the job to run it again."
MALFORMED_MESSAGE = "The Kaggle result is malformed; retry the job to run it again."
CODE_CHANGED_MESSAGE = "The VoxShift code changed while this step was starting; retrying."


def _package() -> ModuleType:
    """Load package.py by path, fresh each time, so the kernel and the identity match the files on disk
    (providers/kaggle_slice never becomes a dubber import)."""
    spec = importlib.util.spec_from_file_location("voxshift_kaggle_slice_package", PACKAGE_PATH)
    if spec is None or spec.loader is None or not PACKAGE_PATH.is_file():
        raise Fatal("The Kaggle runner package (providers/kaggle_slice) is missing.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernel_timeout_s(settings: Settings, audio_s: float) -> int:
    per_audio = settings.kaggle_timeout_floor_s + settings.kaggle_timeout_per_audio_s * audio_s
    return int(min(settings.kaggle_timeout_cap_s, per_audio))


def _audio_seconds(size_bytes: int) -> float:
    return size_bytes / _SOURCE_BYTES_PER_S


def _slugs(batch_id: str) -> tuple[str, str]:
    """(dataset slug, kernel slug): lower-case, 18-19 characters, fixed per batch."""
    return f"vs-in-{batch_id[:12]}", f"vs-run-{batch_id[:12]}"


def _note(dest: Path, line: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _session_factory(session: Session) -> sessionmaker[Session]:
    return sessionmaker(bind=session.get_bind(), expire_on_commit=False)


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
        if self.batch_id is not None:  # the kernel may still run: its copies wait for the sweep (S20)
            kb.close_batch(self.sf, self.batch_id, BatchStatus.CANCELLED, finished=False)
            kb.defer_copies(self.sf, self.batch_id)
        _log.info("job %s: cancelled while waiting for Kaggle", self.job_id)
        raise Fatal(CANCELLED_MESSAGE)

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            time.sleep(min(left, self.poll))
            self.check_job()

    def patiently(self, call: Callable[[], _T], give_up_s: float | None = None) -> _T:
        """Retry `call` through network trouble (backoff 30..300 s, scaled by kaggle_poll_s / 30) for
        up to `give_up_s` (default GIVE_UP_S) without one success."""
        since = time.monotonic()
        step = 0
        while True:
            self.check_job()
            try:
                return call()
            except KaggleTransient:
                if time.monotonic() - since >= (GIVE_UP_S if give_up_s is None else give_up_s):
                    raise Fatal(NO_ANSWER_MESSAGE) from None
                delay = _BACKOFF_S[min(step, len(_BACKOFF_S) - 1)] * self.poll / 30.0
                step += 1
                _log.info("job %s: Kaggle unreachable; retrying in %.0f s", self.job_id, delay)
                self.sleep(delay)

    def status(self, ref: str) -> KernelState:
        return self.patiently(lambda: self.client.status(ref, log_path=self.klog))

    def give_up(self, status: BatchStatus, *, stopped: bool = True) -> None:
        """Close the batch; when its kernel is known to have stopped, delete its copies now (S20)."""
        assert self.batch_id is not None
        kb.close_batch(self.sf, self.batch_id, status, finished=stopped)
        self.clean_now()

    def clean_now(self) -> None:
        assert self.batch_id is not None
        try:
            kb.clean_closed_batch(self.sf, self.settings, self.batch_id, self.klog)
        except Exception as exc:  # noqa: BLE001 - cleanup must never hide the failure being reported
            _log.warning(
                "job %s: cleanup of batch %s failed with %s", self.job_id, self.batch_id, type(exc).__name__
            )


class RemoteTtsStage:
    stage = STAGE
    version = 1
    # Numbers the runner reads; the models are pinned in the runner's pins.json, part of its identity (I4).
    config_keys: tuple[str, ...] = (
        "slice_asr_beam_size",
        "slice_tts_cfg",
        "slice_tts_exaggeration",
        "slice_tts_seed",
    )

    def code_identity(self) -> str:
        """This module, its result parser and everything that decides the remote result (the runner)."""
        own = code_identity_of(
            [Path(__file__), Path(__file__).with_name("remote_tts_result.py")],
            f"dubber {package_version('dubber')} remote_tts",
        )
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
                result_run = kb.latest_success(s, job_id, run.input_hash)
        if result_run is not None:
            kb.settle(sf, settings, job_id, result_run, keepalive=lambda: kb.touch_job(sf, job_id))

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
            kb.sweep_remote_cleanup(sf, settings, job_id=job_id)  # other jobs: worker, run, batch status
        except Exception as exc:  # noqa: BLE001 - cleanup of earlier runs must not block this one
            _log.warning("job %s: remote cleanup sweep failed with %s", job_id, type(exc).__name__)
        username = remote.client.username(log_path=remote.klog)
        timeout = kernel_timeout_s(settings, _audio_seconds(_source(ctx).size))

        with kb.listed_on_setup_failure(sf, lambda: remote.batch_id):  # D-106: nothing left unlisted
            batch = kb.adopt_open_batch(sf, paths, job_id, ih)
            kernel_ref: str | None = None
            if batch is not None:
                remote.batch_id = batch.batch_id
                _log.info("job %s: adopting %s batch %s", job_id, batch.status, batch.batch_id)
                kernel_ref = batch.remote_run_id if batch.status == BatchStatus.SUBMITTED.value else None
                if kernel_ref is None:
                    kernel_ref = _pushed_before(remote, batch)
            if kernel_ref is None:
                kb.check_budget(sf, settings, timeout, batch_id=batch.batch_id if batch else None)
                if batch is None:
                    exported = export_batch(
                        sf, settings, job_id, STAGE, [SOURCE], stage_version=self.version, input_hash=ih,
                        attempt=ctx.attempt,
                    )  # fmt: skip
                    batch = kb.OpenBatch.of(exported)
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
            remote.give_up(BatchStatus.SUPERSEDED)
            raise Fatal(STALE_MESSAGE)
        try:
            outputs, rows = outputs_and_segments(staged, job_id, short(ih))
        except MalformedResult as exc:
            _log.warning("job %s: batch %s result is malformed (%s)", job_id, batch.batch_id, exc.where)
            remote.give_up(BatchStatus.FAILED)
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


def _pushed_before(remote: _Remote, batch: kb.OpenBatch) -> str | None:
    """An EXPORTED batch whose kernel was pushed before a crash: adopt that kernel, never push again."""
    ref = batch.setup_metrics.get("kernel_ref")
    if not isinstance(ref, str):
        return None  # the push step was never reached
    pushed = kb.parse_iso(batch.setup_metrics.get("push_started_at"))
    while True:
        try:
            remote.status(ref)
            break
        except KaggleNotFound:  # right after a push a kernel can be invisible for a while (Minor 1)
            if pushed is None or (utcnow() - pushed).total_seconds() >= kb.NOT_FOUND_GRACE_S:
                return None
            remote.sleep(remote.poll)
    record_remote_run(remote.sf, remote.job_id, batch.batch_id, kb.PLATFORM, ref, 1)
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

    kb.track_copy(sf, batch_id, kb.DATASET_KIND, ds_ref, {"dataset_ref": ds_ref})
    started = time.monotonic()
    with kb.fatal_fails_batch(sf, batch_id, remote.clean_now):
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
    remote.check_job()  # a cancel during the upload stops before any GPU time
    setup = {"kernel_ref": kernel_ref, "kernel_timeout_s": timeout, "upload_s": upload_s}
    kb.track_copy(
        sf, batch_id, "notebook", kernel_ref, {**setup, "push_started_at": kb.iso(utcnow())}, timeout
    )
    ref = _push(remote, Path(kdir), ds_ref, kernel_ref, timeout, ready_poll)
    record_remote_run(sf, remote.job_id, batch_id, kb.PLATFORM, ref, 1)
    _log.info("job %s: batch %s submitted (timeout %d s)", remote.job_id, batch_id, timeout)
    return ref


def _push(remote: _Remote, kdir: Path, ds_ref: str, kernel_ref: str, timeout: int, ready_poll: float) -> str:
    """Push once. Dataset not attached yet: wait and push again (at most 3 pushes). Outcome unknown
    (S9): a kernel that exists is adopted; a 404 means nothing reached Kaggle, so push once more."""
    assert remote.batch_id is not None
    batch_id, client, klog = remote.batch_id, remote.client, remote.klog
    not_ready = 0
    repushed = False
    version_may_exist = False  # Kaggle accepted a push (dataset not attached, or a dead dataset source)
    while True:
        remote.check_job()
        try:
            try:
                return client.push_kernel(kdir, timeout, log_path=klog)
            except KaggleDatasetNotReady:
                version_may_exist = True
                not_ready += 1
                _log.info("job %s: batch %s: dataset not attached (%d)", remote.job_id, batch_id, not_ready)
                if not_ready >= _MAX_PUSH_TRIES:
                    raise Fatal(NOT_ATTACHED_MESSAGE) from None
                client.wait_dataset_ready(ds_ref, poll_s=ready_poll, log_path=klog)
            except KaggleSourcesInvalid:
                version_may_exist = True
                raise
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
        except Fatal as exc:
            if isinstance(exc, KaggleNotSetUp):
                raise
            if version_may_exist:  # it may still start: charged and kept until the sweep sees it stop
                kb.close_batch(remote.sf, batch_id, BatchStatus.FAILED, finished=False)
                kb.defer_copies(remote.sf, batch_id)
            else:  # nothing reached Kaggle: the copies can go now
                remote.give_up(BatchStatus.FAILED)
            raise


def _wait(
    remote: _Remote, batch: kb.OpenBatch, ref: str, tmp_dir: Path, stderr: Path, stderr_rel: str
) -> None:
    batch_id = batch.batch_id
    last = batch.queue_metrics.get("kernel_state")
    first_running = batch.queue_metrics.get("first_running_at")
    missing_since: float | None = None
    started = time.monotonic()
    polled = -math.inf
    while True:
        try:
            state = remote.status(ref)
        except KaggleNotFound:
            now = time.monotonic()
            missing_since = now if missing_since is None else missing_since
            if now - missing_since >= kb.NOT_FOUND_GRACE_S:
                remote.give_up(BatchStatus.FAILED)
                raise Fatal(GONE_MESSAGE) from None
            remote.sleep(remote.poll)
            continue
        missing_since = None
        changed = state.value != last
        if changed or time.monotonic() - polled >= _POLLED_EVERY_S * remote.poll / 30.0:
            if state == KernelState.RUNNING and first_running is None:
                first_running = kb.iso(utcnow())
            kb.record_poll(remote.sf, batch_id, state, first_running, changed=changed)
            polled = time.monotonic()
        if changed:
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
            _stopped_with_log(remote, BatchStatus.CANCELLED, ref, tmp_dir, stderr, stderr_rel)
            raise Fatal(KAGGLE_CANCELLED_MESSAGE)
        if state in _NOT_STARTED and time.monotonic() - started >= GIVE_UP_S:
            # M5: like the no-answer path, the batch stays open for a Retry, its copies listed (I1)
            _log.info("job %s: batch %s kernel still %s; giving up", remote.job_id, batch_id, state.value)
            raise Fatal(NOT_STARTED_MESSAGE)
        remote.sleep(remote.poll)  # QUEUED, RUNNING and UNKNOWN keep polling


def _kernel_failed(
    remote: _Remote, batch_id: str, ref: str, tmp_dir: Path, stderr: Path, stderr_rel: str
) -> NoReturn:
    _stopped_with_log(remote, BatchStatus.FAILED, ref, tmp_dir, stderr, stderr_rel)
    _log.info("job %s: batch %s: the Kaggle run failed", remote.job_id, batch_id)
    raise Fatal(FAILED_MESSAGE.format(log=stderr_rel))


def _stopped_with_log(
    remote: _Remote, status: BatchStatus, ref: str, tmp_dir: Path, stderr: Path, stderr_rel: str
) -> None:
    """The kernel stopped: close the batch and save the kernel's log into stderr.log, then delete the
    copies. A log Kaggle cannot hand over yet keeps the copies for the sweep, which saves it first (S23)."""
    assert remote.batch_id is not None
    kb.close_batch(remote.sf, remote.batch_id, status, finished=True)
    where = tmp_dir / "remote-error"
    try:
        remote.patiently(
            lambda: remote.client.download_output(ref, where, log_path=remote.klog), give_up_s=LOG_GIVE_UP_S
        )
    except DubberError as exc:  # the failure itself is what the owner needs to see first
        _log.info(
            "job %s: batch %s: kernel log not saved (%s)", remote.job_id, remote.batch_id, type(exc).__name__
        )
        _note(
            stderr,
            "The Kaggle run's own log could not be downloaded yet; "
            "the cleanup sweep will try to add it here.",
        )
        kb.defer_copies(remote.sf, remote.batch_id, log_to=stderr_rel)
        return
    if not kb.append_log(where / f"{ref.rsplit('/', 1)[-1]}.log", stderr):
        _note(stderr, "The Kaggle run left no log of its own; see kaggle.log next to this file.")
    remote.clean_now()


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
            if not kb.append_log(kernel_log, stderr):
                _note(stderr, "The Kaggle run left no result and no log.")
            remote.give_up(BatchStatus.FAILED)
            raise Fatal(NO_RESULT_MESSAGE.format(log=stderr_rel))
        kb.append_log(kernel_log, adir / "kernel.log")
        result_bytes = result_zip.stat().st_size
        try:
            staged = validate_and_stage(remote.settings, bdir, result_zip, tmp_dir / "staged")
        except ImportRejected as exc:
            _log.warning("job %s: batch %s result rejected (%s)", remote.job_id, batch_id, exc.code)
            remote.give_up(BatchStatus.FAILED)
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


__all__ = ["RemoteTtsStage", "kernel_timeout_s"]

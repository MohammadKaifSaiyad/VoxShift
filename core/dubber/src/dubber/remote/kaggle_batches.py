"""Bookkeeping for the slice's Kaggle batches (GENERATING_TTS; SPEC 6.7, D-106, D-107, S6, S18).

The GPU budget, the RemoteBatch/RemoteCopy rows a run writes in short sessions of its own, and the
cleanup of Kaggle copies: after a successful import (`settle`) and in the best-effort sweep. Logging
carries ids, states and counts only; raw CLI output goes to the `log_path` the caller names.
"""

import json
import logging
import math
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import and_, exists, func, or_, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch.manifest import OPEN_STATUSES, BatchStatus, read_request
from dubber.config import Settings
from dubber.db.models import (
    Artifact,
    CleanupStatus,
    Job,
    JobStatus,
    RemoteBatch,
    RemoteCopy,
    StageRun,
    StageRunStatus,
    utcnow,
)
from dubber.errors import DubberError, Fatal
from dubber.remote.kaggle import KaggleClient, KaggleNotFound, KaggleNotSetUp, KernelState
from dubber.stages import Stage
from dubber.storage import JobPaths

_log = logging.getLogger(__name__)

STAGE = Stage.GENERATING_TTS
PLATFORM = "kaggle"
DATASET_KIND = "input_dataset"
KERNEL_KINDS = ("notebook", "output_version")
CLOSED_STATUSES = (BatchStatus.FAILED.value, BatchStatus.CANCELLED.value, BatchStatus.SUPERSEDED.value)
NOT_FOUND_GRACE_S = 600.0  # a kernel can be invisible this long after its push; a 404 proves nothing then
RETRY_DELETE_AFTER_S = 3600.0  # Minor 5: a copy that could not be deleted is tried again at most hourly
LOG_MAX_TRIES = 3  # S24: a failed run's log is tried this often (hourly), then the copies go without it
LOG_GIVE_UP_AFTER_S = 24 * 3600.0  # S24: ... or this long after the batch closed, whichever comes first
LOG_GAVE_UP_NOTE = "The Kaggle log could not be downloaded; the remote copies were deleted without it."
_STOPPED = (KernelState.COMPLETE, KernelState.ERROR, KernelState.CANCELLED)
_JSON_CAP = 64 * 1024 * 1024
_LOG_CAP = 10 * 1024 * 1024

BUDGET_MESSAGE = (
    "Kaggle GPU budget ({budget:g} h, D-107) would be exceeded: {used:.2f} h used, "
    "and this run needs {need:.2f} h. "
)
BUDGET_ASK_OWNER = "Ask the owner before raising KAGGLE_GPU_BUDGET_HOURS."
BUDGET_REFRESH = (
    "Some of it is held by Kaggle runs that may have stopped since: run `dubber batch status` to "
    "refresh, then retry. Otherwise ask the owner before raising KAGGLE_GPU_BUDGET_HOURS."
)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def kaggle_url(target: str, ref: str) -> str:
    return f"https://www.kaggle.com/{'datasets' if target == 'dataset' else 'code'}/{ref}"


def append_log(src: Path, dest: Path) -> bool:
    """Append at most _LOG_CAP bytes of `src` (a kernel log: stage names and counts only) to `dest`."""
    if not src.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as f, dest.open("ab") as out:
        out.write(f.read(_LOG_CAP))
    return True


def _target(kind: str) -> str | None:
    return "dataset" if kind == DATASET_KIND else "kernel" if kind in KERNEL_KINDS else None


def _seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _bounded(start: datetime, end: datetime, cap: float | None) -> float:
    secs = max(0.0, (end - start).total_seconds())
    return min(secs, cap) if cap is not None else secs


# --- the GPU budget (D-107, S6) ------------------------------------------------------------------------


def gpu_hours_used(session: Session, *, exclude_batch_id: str | None = None) -> float:
    """Kaggle GPU hours already spent or committed, over all jobs.

    IMPORTED: the runner's own time (`transfer_metrics.session_s`), else submit-to-finish wall time.
    SUBMITTED, or ended without a known finish (a local cancel cannot stop the kernel): the full timeout.
    FAILED/CANCELLED/SUPERSEDED with a known finish: submit-to-finish, capped by the timeout.
    EXPORTED with a kernel ref (a push may have happened before a crash): the full timeout.
    Batches never pushed cost nothing.
    """
    now = utcnow()
    total = 0.0
    batches = session.scalars(
        select(RemoteBatch).where(
            or_(
                and_(RemoteBatch.execution_host == PLATFORM, RemoteBatch.submitted_at.is_not(None)),
                RemoteBatch.status == BatchStatus.EXPORTED.value,
            )
        )
    ).all()
    for b in batches:
        if b.batch_id == exclude_batch_id:
            continue
        if b.submitted_at is None:
            if isinstance(b.setup_metrics.get("kernel_ref"), str) and b.timeout_s is not None:
                total += b.timeout_s
            continue
        if b.status == BatchStatus.IMPORTED.value:
            own = _seconds(b.transfer_metrics.get("session_s"))
            end = b.remote_finished_at or b.imported_at or now
            total += own if own is not None else _bounded(b.submitted_at, end, b.timeout_s)
        elif b.status == BatchStatus.SUBMITTED.value or b.remote_finished_at is None:
            total += b.timeout_s if b.timeout_s is not None else _bounded(b.submitted_at, now, None)
        else:
            total += _bounded(b.submitted_at, b.remote_finished_at, b.timeout_s)
    return total / 3600


def latest_batch(session: Session, job_id: str) -> RemoteBatch | None:
    """The job's newest batch: by insertion order (`rowid`), so a batch still being uploaded (EXPORTED,
    not yet submitted) shows as the latest."""
    return session.scalars(
        select(RemoteBatch)
        .where(RemoteBatch.job_id == job_id)
        .order_by(text("remote_batches.rowid DESC"))
        .limit(1)
    ).first()


_IN_USE_JOB_STATUSES = (JobStatus.RUNNING.value, JobStatus.QUEUED.value)  # their open batch is in use
# An open batch whose job stopped outside the stage like this is adopted by no run (I1): it is closed.
_ORPHAN_CLOSE = {
    JobStatus.CANCELLED.value: (JobStatus.CANCELLED, BatchStatus.CANCELLED),
    JobStatus.COMPLETED.value: (JobStatus.COMPLETED, BatchStatus.SUPERSEDED),
}


def pending_cleanup_urls(session: Session, *, job_id: str | None = None) -> list[str]:
    """Kaggle URLs of copies left on Kaggle that no run is using, oldest first, each once (D-106, S20).

    Derived from the batch and job state at query time, so no way of stopping can leave a copy unlisted
    (I1): a PENDING copy is listed when its batch is no longer open (imported, failed, cancelled or
    superseded), or when its job is not RUNNING or QUEUED (a give-up, a crash, a Cancel, an interrupted
    `dubber run`). An open batch of a running or queued job is in use: that run adopts it.
    `retention_note` is not consulted.
    """
    q = (
        select(RemoteCopy.kind, RemoteCopy.remote_object_id)
        .join(RemoteBatch, RemoteBatch.batch_id == RemoteCopy.batch_id)
        .join(Job, Job.id == RemoteBatch.job_id)
        .where(
            RemoteCopy.platform == PLATFORM,
            RemoteCopy.cleanup_status == CleanupStatus.PENDING.value,
            or_(RemoteBatch.status.not_in(OPEN_STATUSES), Job.status.not_in(_IN_USE_JOB_STATUSES)),
        )
    )
    if job_id is not None:
        q = q.where(RemoteBatch.job_id == job_id)
    urls: dict[str, None] = {}
    for kind, ref in session.execute(q.order_by(text("remote_copies.rowid"))):
        target = _target(kind)
        if target is not None:
            urls.setdefault(kaggle_url(target, ref), None)
    return list(urls)


def sweep_may_free_hours(session: Session) -> bool:
    """Whether a cleanup sweep could lower `gpu_hours_used` (I3): a pushed batch with no known finish that
    no run is waiting on (closed, or open for a CANCELLED or COMPLETED job) is charged its full timeout
    until a sweep sees its kernel stop."""
    unfinished = and_(
        RemoteBatch.remote_finished_at.is_(None),
        or_(RemoteBatch.submitted_at.is_not(None), RemoteBatch.status == BatchStatus.EXPORTED.value),
    )
    orphaned = and_(
        RemoteBatch.status.in_(OPEN_STATUSES),
        exists().where(Job.id == RemoteBatch.job_id, Job.status.in_(list(_ORPHAN_CLOSE))),
    )
    q = select(RemoteBatch.batch_id).where(unfinished, or_(RemoteBatch.status.in_(CLOSED_STATUSES), orphaned))
    return session.scalars(q.limit(1)).first() is not None


def check_budget(
    sf: sessionmaker[Session], settings: Settings, timeout_s: int, *, batch_id: str | None = None
) -> None:
    """Refuse a push that could exceed the budget; `batch_id` (about to be pushed) is not counted twice.
    The message names this run's reservation (M6) and, when a sweep could free hours, how to refresh."""
    with sf() as s:
        used = gpu_hours_used(s, exclude_batch_id=batch_id)
        refresh = sweep_may_free_hours(s)
    budget = settings.kaggle_gpu_budget_hours
    need = timeout_s / 3600
    if used + need > budget:
        advice = BUDGET_REFRESH if refresh else BUDGET_ASK_OWNER
        raise Fatal(BUDGET_MESSAGE.format(budget=budget, used=used, need=need) + advice)


# --- batch bookkeeping (short sessions) ----------------------------------------------------------------


@dataclass(frozen=True)
class OpenBatch:
    batch_id: str
    status: str
    remote_run_id: str | None
    submitted_at: datetime | None
    setup_metrics: dict[str, Any]
    queue_metrics: dict[str, Any]

    @classmethod
    def of(cls, b: RemoteBatch) -> "OpenBatch":
        return cls(
            b.batch_id,
            b.status,
            b.remote_run_id,
            b.submitted_at,
            dict(b.setup_metrics),
            dict(b.queue_metrics),
        )


def close_batch(
    sf: sessionmaker[Session],
    batch_id: str,
    status: BatchStatus,
    *,
    finished: bool,
    job_status: JobStatus | None = None,
) -> bool:
    """Move an open batch to `status`; `finished` records that the kernel is known to have stopped.
    With `job_status`, only while the batch's job still has that status (one conditional UPDATE, so a
    Retry that requeued the job meanwhile wins). Returns whether this call closed the batch.

    A batch that never became SUBMITTED but whose push started (`kernel_ref` and `push_started_at` are
    recorded first) may have a kernel version on Kaggle: it is charged from the push like any other
    closed batch with no known finish (S23).
    """
    values: dict[str, Any] = {"status": status.value}
    if finished:
        values["remote_finished_at"] = func.coalesce(RemoteBatch.remote_finished_at, utcnow())
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None or batch.status not in OPEN_STATUSES:
            return False
        pushed = parse_iso(batch.setup_metrics.get("push_started_at"))
        if batch.submitted_at is None and isinstance(batch.setup_metrics.get("kernel_ref"), str) and pushed:
            values.update(submitted_at=pushed, execution_host=PLATFORM)
        stmt = update(RemoteBatch).where(
            RemoteBatch.batch_id == batch_id, RemoteBatch.status.in_(OPEN_STATUSES)
        )
        if job_status is not None:
            stmt = stmt.where(exists().where(Job.id == RemoteBatch.job_id, Job.status == job_status.value))
        res = s.execute(stmt.values(**values).execution_options(synchronize_session=False))
        s.commit()
    return bool(res.rowcount == 1)  # type: ignore[attr-defined]


@contextmanager
def fatal_fails_batch(
    sf: sessionmaker[Session], batch_id: str, cleanup: Callable[[], None] | None = None
) -> Iterator[None]:
    """A Kaggle answer that rules this batch out (not a set-up problem the owner can fix) fails it; no
    kernel of it runs (a failed upload or dataset step), so `cleanup` may delete its copies at once.

    Never wrap a push call in this: after a push Kaggle may hold a kernel version that can still start,
    and its copies must wait for the sweep (charged until it stops, S23), not be deleted at once.
    """
    try:
        yield
    except Fatal as exc:
        if not isinstance(exc, KaggleNotSetUp):
            close_batch(sf, batch_id, BatchStatus.FAILED, finished=True)
            if cleanup is not None:
                cleanup()
        raise


@contextmanager
def listed_on_setup_failure(sf: sessionmaker[Session], batch_id: Callable[[], str | None]) -> Iterator[None]:
    """A set-up failure (KaggleNotSetUp: the owner must fix the account) leaves the batch open, so a retry
    adopts it and reuses what is already on Kaggle. Until then, every copy the batch may have there is
    listed with its URL (D-106, S20) in `batch status` and the UI; deleting a copy clears its note."""
    try:
        yield
    except KaggleNotSetUp:
        bid = batch_id()
        if bid is not None:
            try:
                defer_copies(sf, bid)
            except Exception as exc:  # noqa: BLE001 - listing must never hide the set-up failure
                _log.warning("batch %s: could not list its Kaggle copies (%s)", bid, type(exc).__name__)
        raise


def track_copy(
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


def record_poll(
    sf: sessionmaker[Session],
    batch_id: str,
    state: KernelState,
    first_running_at: str | None,
    *,
    changed: bool,
) -> None:
    """queue_metrics for the UI: `polled_at` on every recorded poll (a live wait), and on a state change
    `kernel_state`, `updated_at` and `first_running_at`, with the batch's remote start and finish."""
    now = utcnow()
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None:
            return
        metrics = {**batch.queue_metrics, "polled_at": iso(now)}
        if changed:
            metrics.update(kernel_state=state.value, updated_at=iso(now), first_running_at=first_running_at)
            if state == KernelState.RUNNING and batch.remote_started_at is None:
                batch.remote_started_at = now
            if state in _STOPPED:
                batch.remote_finished_at = batch.remote_finished_at or now
        batch.queue_metrics = metrics
        s.commit()


def read_batch_request(paths: JobPaths, batch_id: str) -> dict[str, Any] | None:
    try:
        return read_request(paths.batches_dir / batch_id)
    except Fatal:
        return None


def adopt_open_batch(sf: sessionmaker[Session], paths: JobPaths, job_id: str, ih: str) -> OpenBatch | None:
    """This job's open batch for exactly this input (a restart or a retry continues it)."""
    with sf() as s:
        rows = s.scalars(
            select(RemoteBatch).where(RemoteBatch.job_id == job_id, RemoteBatch.status.in_(OPEN_STATUSES))
        ).all()
    found: list[RemoteBatch] = []
    for b in rows:
        req = read_batch_request(paths, b.batch_id)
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
    return OpenBatch.of(best)


# --- cleanup: after success, after a failure, and the sweep (D-106, S18, S20) -------------------------


def latest_success(s: Session, job_id: str, ih: str) -> StageRun | None:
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


def touch_job(sf: sessionmaker[Session], job_id: str) -> None:
    """Keep a RUNNING job's lease fresh while slow work runs outside a stage heartbeat (Minor 3)."""
    with sf() as s:
        s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
            .values(updated_at=utcnow())
            .execution_options(synchronize_session=False)
        )
        s.commit()


def settle(
    sf: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    result_run: StageRun,
    *,
    keepalive: Callable[[], None] | None = None,
) -> None:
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
    mine = [
        b for b in rows if (req := read_batch_request(paths, b.batch_id)) and _same_input(req, b, result_run)
    ]
    open_ = [b for b in mine if b.status in OPEN_STATUSES and _produced_by(b, result_run)]
    log_path = paths.attempt_dir(STAGE, result_run.attempt) / "kaggle.log"
    best_id: str | None = None
    if open_:
        epoch = datetime.min.replace(tzinfo=UTC)
        best_id = max(
            open_, key=lambda b: (b.status == BatchStatus.SUBMITTED.value, b.submitted_at or epoch)
        ).batch_id
        mark_imported(sf, paths, best_id, result_run)
    for b in mine:
        if b.status == BatchStatus.IMPORTED.value or b.batch_id == best_id:
            delete_copies(sf, settings, b.batch_id, log_path, keepalive=keepalive)


def _same_input(req: dict[str, Any], batch: RemoteBatch, run: StageRun) -> bool:
    return (
        req["stage"] == STAGE.value
        and req["input_hash"] == run.input_hash
        and req["batch_id"] == batch.batch_id
    )


def mark_imported(sf: sessionmaker[Session], paths: JobPaths, batch_id: str, run: StageRun) -> None:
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


def _pending(sf: sessionmaker[Session], batch_id: str) -> list[RemoteCopy]:
    with sf() as s:
        return list(
            s.scalars(
                select(RemoteCopy).where(
                    RemoteCopy.batch_id == batch_id,
                    RemoteCopy.platform == PLATFORM,
                    RemoteCopy.cleanup_status == CleanupStatus.PENDING.value,
                )
            )
        )


def delete_copies(
    sf: sessionmaker[Session],
    settings: Settings,
    batch_id: str,
    log_path: Path,
    *,
    keepalive: Callable[[], None] | None = None,
) -> int:
    """Delete each pending Kaggle copy (kernel first: it uses the dataset); returns the deletes tried.

    One that cannot be deleted stays PENDING with its URL, so the owner can remove it by hand (D-106),
    and is tried again at most once an hour (`cleanup_requested_at` is the last try). `keepalive` runs
    before each delete.
    """
    cutoff = utcnow() - timedelta(seconds=RETRY_DELETE_AFTER_S)
    groups: dict[tuple[str, str], list[str]] = {}
    for c in _pending(sf, batch_id):
        target = _target(c.kind)
        if target is None or (c.cleanup_requested_at is not None and c.cleanup_requested_at > cutoff):
            continue
        groups.setdefault((target, c.remote_object_id), []).append(c.id)
    if not groups:
        return 0
    client = KaggleClient(settings)
    for (target, ref), ids in sorted(groups.items(), key=lambda kv: kv[0][0] != "kernel"):
        if keepalive is not None:
            keepalive()
        deleted = False
        try:
            delete = client.delete_kernel if target == "kernel" else client.delete_dataset
            deleted = delete(ref, log_path=log_path)
        except DubberError as exc:
            _log.warning(
                "batch %s: could not delete the Kaggle %s (%s)", batch_id, target, type(exc).__name__
            )
        now = utcnow()
        values: dict[str, Any] = {"cleanup_requested_at": now}
        if deleted:
            values.update(
                cleanup_status=CleanupStatus.DELETED.value, deletion_confirmed_at=now, retention_note=None
            )
        else:
            values["retention_note"] = kaggle_url(target, ref)
        with sf() as s:
            s.execute(update(RemoteCopy).where(RemoteCopy.id.in_(ids)).values(**values))
            s.commit()
        _log.info(
            "batch %s: Kaggle %s %s", batch_id, target, "deleted" if deleted else "left for manual cleanup"
        )
    return len(groups)


def defer_copies(sf: sessionmaker[Session], batch_id: str, *, log_to: str | None = None) -> None:
    """Copies kept for now (their kernel may still run, or its log is not saved yet): list each with its
    URL (S20). `log_to` (relative to the job directory) asks the sweep to save the kernel log there before
    it deletes anything (S23)."""
    with sf() as s:
        if log_to is not None:
            batch = s.get(RemoteBatch, batch_id)
            if batch is not None:
                batch.setup_metrics = {**batch.setup_metrics, "log_to": log_to}
        for c in s.scalars(
            select(RemoteCopy).where(
                RemoteCopy.batch_id == batch_id,
                RemoteCopy.platform == PLATFORM,
                RemoteCopy.cleanup_status == CleanupStatus.PENDING.value,
            )
        ):
            target = _target(c.kind)
            if target is not None:
                c.retention_note = kaggle_url(target, c.remote_object_id)
        s.commit()


def clean_closed_batch(sf: sessionmaker[Session], settings: Settings, batch_id: str, log_path: Path) -> bool:
    """S20: delete the copies of a FAILED/CANCELLED/SUPERSEDED batch once its kernel has stopped.

    A known finish deletes at once. Otherwise the kernel is probed: a terminal state, or a 404 well after
    the push, records the finish (the budget then charges the real span) and deletes; QUEUED, RUNNING,
    unknown or no answer keeps the copies, listed with their URLs. Returns whether a delete was tried.
    """
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
    if batch is None or batch.status not in CLOSED_STATUSES:
        return False
    ref = batch.remote_run_id or batch.setup_metrics.get("kernel_ref")
    if batch.remote_finished_at is None:
        if isinstance(ref, str) and not _kernel_stopped(settings, batch, ref, log_path):
            defer_copies(sf, batch_id)
            return False
        with sf() as s:
            s.execute(
                update(RemoteBatch)
                .where(RemoteBatch.batch_id == batch_id)
                .values(remote_finished_at=func.coalesce(RemoteBatch.remote_finished_at, utcnow()))
            )
            s.commit()
    log_to = batch.setup_metrics.get("log_to")
    if (
        isinstance(log_to, str)
        and isinstance(ref, str)
        and not _log_settled(sf, settings, batch, ref, log_to, log_path)
    ):
        defer_copies(sf, batch_id)
        return False
    return delete_copies(sf, settings, batch_id, log_path) > 0


def _log_settled(
    sf: sessionmaker[Session], settings: Settings, batch: RemoteBatch, ref: str, log_to: str, log_path: Path
) -> bool:
    """Whether the copies may go: the pending log was saved, or it is given up (S24).

    At most one try an hour; after LOG_MAX_TRIES failed tries or LOG_GIVE_UP_AFTER_S after the batch
    closed, a fixed note goes into the log file and the copies are deleted without the log.
    """
    meta = batch.setup_metrics
    tries = meta.get("log_tries")
    tries = tries if isinstance(tries, int) and not isinstance(tries, bool) else 0
    now = utcnow()
    closed_s = (now - (batch.remote_finished_at or now)).total_seconds()
    if tries < LOG_MAX_TRIES and closed_s < LOG_GIVE_UP_AFTER_S:
        last = parse_iso(meta.get("log_last_try_at"))
        if last is not None and (now - last).total_seconds() < RETRY_DELETE_AFTER_S:
            return False  # tried within the hour
        saved = _save_log(settings, batch, ref, log_to, log_path)
        tries += 1
        _update_setup(sf, batch.batch_id, {"log_tries": tries, "log_last_try_at": iso(now)})
        if saved:
            _update_setup(sf, batch.batch_id, {}, drop="log_to")
            return True
        if tries < LOG_MAX_TRIES:
            return False
    dest = _log_dest(settings, batch, log_to)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("a", encoding="utf-8") as f:
            f.write(LOG_GAVE_UP_NOTE + "\n")
    _log.info("batch %s: kernel log given up after %d tries; deleting the copies", batch.batch_id, tries)
    _update_setup(sf, batch.batch_id, {}, drop="log_to")
    return True


def _update_setup(
    sf: sessionmaker[Session], batch_id: str, values: dict[str, Any], *, drop: str = ""
) -> None:
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is not None:
            merged = {**batch.setup_metrics, **values}
            batch.setup_metrics = {k: v for k, v in merged.items() if k != drop}
            s.commit()


def _log_dest(settings: Settings, batch: RemoteBatch, log_to: str) -> Path | None:
    """The job file a pending log goes to; None if `log_to` would leave the job directory."""
    root = JobPaths(Path(settings.data_dir).resolve(), batch.job_id).root.resolve()
    dest = (root / log_to).resolve()
    return dest if dest.is_relative_to(root) else None


def _save_log(settings: Settings, batch: RemoteBatch, ref: str, log_to: str, log_path: Path) -> bool:
    """Fetch the kernel's log into the job's `log_to` before the kernel is deleted (S23). False while
    Kaggle cannot answer; True once saved, or when there is nothing left to save (404, no log)."""
    dest = _log_dest(settings, batch, log_to)
    if dest is None:
        return True  # not a path of this job: nothing to write
    where = (
        JobPaths(Path(settings.data_dir).resolve(), batch.job_id).batches_dir / batch.batch_id / "log-fetch"
    )
    shutil.rmtree(where, ignore_errors=True)
    try:
        KaggleClient(settings).download_output(ref, where, log_path=log_path)
        append_log(where / f"{ref.rsplit('/', 1)[-1]}.log", dest)
    except KaggleNotFound:
        return True  # the kernel and its log are gone
    except DubberError as exc:
        _log.info("batch %s: kernel log not saved yet (%s)", batch.batch_id, type(exc).__name__)
        return False
    finally:
        shutil.rmtree(where, ignore_errors=True)
    return True


def _kernel_stopped(settings: Settings, batch: RemoteBatch, ref: str, log_path: Path) -> bool:
    try:
        state = KaggleClient(settings).status(ref, log_path=log_path)
    except KaggleNotFound:
        pushed = parse_iso(batch.setup_metrics.get("push_started_at")) or batch.submitted_at
        return pushed is None or (utcnow() - pushed).total_seconds() >= NOT_FOUND_GRACE_S
    except DubberError as exc:
        _log.info("batch %s: kernel state unknown (%s); cleanup later", batch.batch_id, type(exc).__name__)
        return False
    return state in _STOPPED


def sweep_remote_cleanup(
    sf: sessionmaker[Session], settings: Settings, *, job_id: str | None = None
) -> list[str]:
    """Best-effort cleanup that the run itself could not finish; `job_id` limits it to one job.

    - EXPORTED/SUBMITTED GENERATING_TTS batches whose input already has a SUCCEEDED run that finished
      after the batch was submitted (and no run of that stage in progress): IMPORTED, copies deleted
      (a crash between the success commit and `after_success`).
    - Other open batches of a job that stopped outside the stage (I1), with no run of that stage in
      progress: a CANCELLED job's batch is closed as CANCELLED and a COMPLETED job's (it finished on
      another input) as SUPERSEDED, then cleaned like any closed batch; a FAILED job's batch stays open
      for a Retry to adopt, its copies listed with their URLs.
    - IMPORTED batches with pending copies: deletes retried (at most hourly per copy).
    - FAILED/CANCELLED/SUPERSEDED batches with pending copies: `clean_closed_batch` (S20).
    Returns the batch ids where it marked a batch IMPORTED or tried a delete.
    """
    with sf() as s:
        q = select(RemoteBatch).where(
            RemoteBatch.status.in_([*OPEN_STATUSES, BatchStatus.IMPORTED.value, *CLOSED_STATUSES])
        )
        if job_id is not None:
            q = q.where(RemoteBatch.job_id == job_id)
        batches = s.scalars(q).all()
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
    if b.status not in OPEN_STATUSES and b.batch_id not in pending:
        return False
    if b.status in OPEN_STATUSES and b.job_id in busy:
        return False
    req = read_batch_request(paths, b.batch_id)
    if req is None or req["stage"] != STAGE.value or req["batch_id"] != b.batch_id:
        return False
    if b.status in CLOSED_STATUSES:
        return clean_closed_batch(sf, settings, b.batch_id, paths.batches_dir / b.batch_id / "kaggle.log")
    with sf() as s:
        if b.status == BatchStatus.IMPORTED.value:
            run = s.get(StageRun, b.stage_run_id) if b.stage_run_id else None
        else:
            run = latest_success(s, b.job_id, req["input_hash"])
    log_path = (
        paths.attempt_dir(STAGE, run.attempt) / "kaggle.log"
        if run is not None
        else paths.batches_dir / b.batch_id / "kaggle.log"
    )
    if b.status in OPEN_STATUSES:
        if run is None or not _produced_by(b, run):
            return _sweep_stopped_job(sf, settings, b, log_path)
        mark_imported(sf, paths, b.batch_id, run)
        delete_copies(sf, settings, b.batch_id, log_path)
        return True
    return delete_copies(sf, settings, b.batch_id, log_path) > 0


def _sweep_stopped_job(sf: sessionmaker[Session], settings: Settings, b: RemoteBatch, log_path: Path) -> bool:
    """An open batch with no result to import, and no run of the stage in progress (I1).

    CANCELLED or COMPLETED job: nothing will adopt the batch, so it is closed (its kernel may still run)
    and cleaned under S20: deleted once the kernel is seen stopped, else listed. FAILED job: kept open so
    a Retry adopts the kernel; its copies are listed with their URLs. Running or queued: left alone.
    """
    with sf() as s:
        status = s.scalar(select(Job.status).where(Job.id == b.job_id))
    if status in _ORPHAN_CLOSE:
        job_status, batch_status = _ORPHAN_CLOSE[status]
        if not close_batch(sf, b.batch_id, batch_status, finished=False, job_status=job_status):
            return False  # retried or claimed meanwhile
        _log.info("batch %s: job %s is %s; batch closed as %s", b.batch_id, b.job_id, status, batch_status)
        return clean_closed_batch(sf, settings, b.batch_id, log_path)
    if status == JobStatus.FAILED.value:
        defer_copies(sf, b.batch_id)
    return False


__all__ = [
    "BUDGET_ASK_OWNER",
    "BUDGET_MESSAGE",
    "BUDGET_REFRESH",
    "CLOSED_STATUSES",
    "DATASET_KIND",
    "KERNEL_KINDS",
    "NOT_FOUND_GRACE_S",
    "PLATFORM",
    "OpenBatch",
    "adopt_open_batch",
    "append_log",
    "check_budget",
    "clean_closed_batch",
    "close_batch",
    "defer_copies",
    "delete_copies",
    "fatal_fails_batch",
    "listed_on_setup_failure",
    "gpu_hours_used",
    "iso",
    "kaggle_url",
    "latest_success",
    "mark_imported",
    "parse_iso",
    "read_batch_request",
    "record_poll",
    "settle",
    "sweep_may_free_hours",
    "sweep_remote_cleanup",
    "touch_job",
    "track_copy",
]

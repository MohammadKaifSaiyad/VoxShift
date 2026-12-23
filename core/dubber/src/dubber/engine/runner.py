"""Run a job stage by stage (SPEC sections 6.6, 6.7, 8).

The database is authoritative. Each attempt gets a fresh session; the RUNNING StageRun is committed
before the stage runs, and everything a successful stage did is committed in one transaction.
"""

import json
import logging
import shutil
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath

from sqlalchemy import and_, event, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dubber import hashing
from dubber.config import GIB, Settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun, StageRunStatus, utcnow
from dubber.engine.base import StageContext, StageImpl, StageOutput
from dubber.engine.manifest import export_manifest
from dubber.errors import DubberError, Fatal, Retryable
from dubber.hashing import input_hash, sha256_file, short
from dubber.stages import PIPELINE_PHASE1, STAGE_WEIGHTS, Stage
from dubber.storage import JobPaths, publish

INTERRUPTED_MESSAGE = "Interrupted (worker stopped)"
_WARNINGS_KEY = "warnings"  # StageRun.metrics: the warnings this run added to the job (M2)
_log = logging.getLogger(__name__)


class StageContractError(Exception):
    """A stage broke the engine contract (bad output path, flush during run); reported as InternalError."""


class _AttemptTaken(Exception):
    """Another process recorded this attempt number first, so it owns the job now (I5)."""


@dataclass(frozen=True)
class _Failure:
    error_type: str
    message: str
    retryable: bool


@dataclass(frozen=True)
class _Reuse:
    ok: bool
    quarantine: list[Path]
    warnings: list[str] = field(default_factory=list)  # the reused run's own (M2)


def _config(settings: Settings, impl: StageImpl) -> dict[str, object]:
    raw = {k: getattr(settings, k) for k in impl.config_keys}
    normalised: dict[str, object] = json.loads(json.dumps(raw, default=str))
    return normalised


def stage_input_hash(impl: StageImpl, ctx: StageContext) -> str:
    """The input hash the engine records for `impl` in this context (SPEC 6.7). Stages that need it
    (a remote batch names its result by it) call this instead of repeating the formula."""
    own_identity = getattr(impl, "code_identity", None)
    identity = own_identity() if own_identity is not None else hashing.code_identity()
    return input_hash(
        impl.stage.value,
        impl.version,
        impl.inputs(ctx),
        _config(ctx.settings, impl),
        identity,
        impl.db_state(ctx),
    )


def _after_success(
    impl: StageImpl, sf: sessionmaker[Session], job_id: str, run_id: str, settings: Settings
) -> None:
    """Optional post-commit hook; it can never change the job, so failures are only logged (by type)."""
    hook = getattr(impl, "after_success", None)
    if hook is None:
        return
    try:
        hook(sf, job_id, run_id, settings)
    except Exception as exc:  # noqa: BLE001 - best effort by contract
        _log.warning(
            "job %s: after_success of %s failed with %s", job_id, impl.stage.value, type(exc).__name__
        )


def _next_attempt(s: Session, job_id: str, stage: Stage) -> int:
    top = s.scalar(
        select(func.max(StageRun.attempt)).where(StageRun.job_id == job_id, StageRun.stage == stage.value)
    )
    return (top or 0) + 1


def _commit_new_run(s: Session) -> None:
    """Commit a freshly added StageRun; a unique-key clash means another process owns this attempt."""
    try:
        s.commit()
    except IntegrityError:
        s.rollback()
        raise _AttemptTaken from None


def _set_progress(s: Session, job_id: str, progress: float) -> None:
    """Progress only for a job this run still owns: a Retry's reset must not be overwritten."""
    s.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
        .values(progress=progress)
        .execution_options(synchronize_session=False)
    )


def _status(sf: sessionmaker[Session], job_id: str) -> JobStatus:
    with sf() as s:
        status = s.scalar(select(Job.status).where(Job.id == job_id))
    if status is None:
        raise LookupError(f"Unknown job {job_id}")
    return JobStatus(status)


def _classify(exc: Exception, stage: Stage, stderr_rel: str, stderr_abs: Path) -> _Failure:
    if isinstance(exc, DubberError):
        return _Failure(type(exc).__name__, exc.user_message, isinstance(exc, Retryable))
    stderr_abs.parent.mkdir(parents=True, exist_ok=True)
    with stderr_abs.open("a", encoding="utf-8") as f:
        f.write("".join(traceback.format_exception(exc)))
    return _Failure("InternalError", f"Internal error during {stage.value}; see {stderr_rel}", False)


def _find_reuse(s: Session, job_id: str, stage: Stage, ih: str, paths: JobPaths) -> _Reuse:
    """Reuse only the latest SUCCEEDED run (it owns the current Artifact rows) and only on equal hash."""
    prior = s.scalars(
        select(StageRun)
        .where(
            StageRun.job_id == job_id,
            StageRun.stage == stage.value,
            StageRun.status == StageRunStatus.SUCCEEDED.value,
        )
        .order_by(StageRun.attempt.desc())
    ).first()
    if prior is None or prior.input_hash != ih:
        return _Reuse(False, [])
    arts = s.scalars(
        select(Artifact).where(Artifact.job_id == job_id, Artifact.stage_run_id == prior.id)
    ).all()
    ok = True
    changed: list[Path] = []
    for a in arts:
        f = paths.root / a.path
        if not f.is_file():
            ok = False
        elif sha256_file(f) != a.sha256:
            ok = False
            changed.append(f)
    recorded = prior.metrics.get(_WARNINGS_KEY)
    warnings = [str(w) for w in recorded] if isinstance(recorded, list) else []
    return _Reuse(ok, changed, warnings)


def _move_aside(f: Path, paths: JobPaths, stage: Stage, attempt: int, bucket: str) -> None:
    """Move f under runs/<stage>/<attempt>/<bucket>/; never overwrites (adds a numeric suffix)."""
    rel = f.relative_to(paths.root.resolve())
    base = paths.attempt_dir(stage, attempt) / bucket / rel
    for n in range(1000):
        dest = base if n == 0 else base.with_name(f"{base.name}.{n}")
        try:
            publish(f, dest)  # hard link then unlink: fails instead of replacing
        except FileExistsError:
            continue
        return
    raise StageContractError("Too many files already set aside for this output")


def _quarantine(files: list[Path], paths: JobPaths, stage: Stage, attempt: int) -> None:
    for f in files:
        _move_aside(f, paths, stage, attempt, "quarantine")


@dataclass(frozen=True)
class _Planned:
    out: StageOutput
    rel: str
    dest: Path
    sha: str


def _validate_outputs(ctx: StageContext, outputs: list[StageOutput], ih: str) -> list[_Planned]:
    """Phase 1 (R16): check and hash every output before touching the job directory."""
    root = ctx.paths.root.resolve()
    tmp_root = ctx.tmp_dir.resolve()
    planned: list[_Planned] = []
    names: set[str] = set()
    for out in outputs:
        if out.name in names:
            raise StageContractError(f"Duplicate output name: {out.name}")
        names.add(out.name)
        rel = out.final_rel.format(h=short(ih))
        if PurePosixPath(rel).is_absolute() or not PurePosixPath(rel).parts:
            raise StageContractError(f"Output path must be relative: {rel}")
        dest = (root / rel).resolve()
        if not dest.is_relative_to(root):
            raise StageContractError(f"Output path escapes the job directory: {rel}")
        top = dest.relative_to(root).parts
        if not top:
            raise StageContractError(f"Output path is the job directory itself: {rel}")
        if top == ("manifest.json",) or top[0] in ("runs", "batches"):
            raise StageContractError(f"Output path is reserved: {rel}")
        if dest.is_dir():
            raise StageContractError(f"Output path is an existing directory: {rel}")
        if any(q.dest == dest for q in planned):
            raise StageContractError(f"Duplicate output path: {rel}")
        tmp = out.tmp_path.resolve()
        if not tmp.is_relative_to(tmp_root) or not tmp.is_file():
            raise StageContractError(f"Output {out.name} is missing or outside the stage tmp dir")
        planned.append(_Planned(out, dest.relative_to(root).as_posix(), dest, sha256_file(tmp)))
    return planned


def _place_outputs(
    s: Session, job_id: str, planned: list[_Planned], stage: Stage, attempt: int, paths: JobPaths
) -> None:
    """Phase 2 (R16): file work only. Nothing is ever deleted or replaced in place."""
    recorded = set(s.scalars(select(Artifact.path).where(Artifact.job_id == job_id)))
    for p in planned:
        if p.dest.exists():
            if sha256_file(p.dest) == p.sha:
                p.out.tmp_path.unlink()
                continue
            bucket = "superseded" if p.rel in recorded else "quarantine"
            _move_aside(p.dest, paths, stage, attempt, bucket)
        publish(p.out.tmp_path, p.dest)


def _upsert_artifacts(s: Session, job_id: str, run_id: str, planned: list[_Planned]) -> None:
    for p in planned:
        values = {
            "stage_run_id": run_id,
            "kind": p.out.kind,
            "path": p.rel,
            "sha256": p.sha,
            "size": p.dest.stat().st_size,
            "downloadable": p.out.downloadable,
        }
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == p.out.name))
        if art is None:
            s.add(Artifact(job_id=job_id, name=p.out.name, **values))
        else:
            for k, v in values.items():
                setattr(art, k, v)


@contextmanager
def _heartbeat(sf: sessionmaker[Session], run_id: str, interval_s: float) -> Iterator[None]:
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(interval_s):
            try:
                with sf() as s:
                    s.execute(
                        update(StageRun)
                        .where(StageRun.id == run_id, StageRun.status == StageRunStatus.RUNNING.value)
                        .values(heartbeat_at=utcnow())
                    )
                    s.commit()
            except Exception:
                _log.warning("Heartbeat update failed; will retry")

    thread = threading.Thread(target=beat, name=f"heartbeat-{run_id}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _check_disk(impl: StageImpl, ctx: StageContext) -> None:
    """Disk guard (SPEC 6.4, edge case 37): fail early unless free space covers the estimate + reserve."""
    estimate = getattr(impl, "estimate_bytes", None)  # optional hook; absent means 0
    need = max(int(estimate(ctx)), 0) if estimate is not None else 0
    reserve_gb = ctx.settings.disk_reserve_gb
    where = ctx.paths.root
    while not where.exists() and where != where.parent:
        where = where.parent  # the job dir may not exist before its first stage
    free = shutil.disk_usage(where).free
    if free < need + reserve_gb * GIB:
        raise Fatal(
            f"Not enough free disk space: this step needs about {need / GIB:.1f} GB plus the "
            f"{reserve_gb:g} GB reserve (DISK_RESERVE_GB); {free / GIB:.1f} GB is free."
        )


def _run_guarded(s: Session, impl: StageImpl, ctx: StageContext) -> list[StageOutput]:
    """Run the stage; any flush while it runs would hold the SQLite write lock, so it is an error."""

    def guard(*_args: object) -> None:
        raise StageContractError("Stage flushed or committed the session while running")

    event.listen(s, "before_flush", guard)
    try:
        return impl.run(ctx)
    finally:
        event.remove(s, "before_flush", guard)


def _attempt(
    sf: sessionmaker[Session],
    job_id: str,
    stage: Stage,
    impl: StageImpl,
    settings: Settings,
    paths: JobPaths,
    worker_id: str,
    progress_after: float,
) -> _Failure | None:
    """One attempt: reuse, or run. Returns None on success/reuse, else the failure.

    After a SUCCEEDED or REUSED run is committed (and its session closed) the stage's optional
    `after_success` hook runs; it cannot change the outcome.
    """
    failure, done_run_id = _attempt_once(sf, job_id, stage, impl, settings, paths, worker_id, progress_after)
    if done_run_id is not None:
        _after_success(impl, sf, job_id, done_run_id, settings)
    return failure


def _attempt_once(
    sf: sessionmaker[Session],
    job_id: str,
    stage: Stage,
    impl: StageImpl,
    settings: Settings,
    paths: JobPaths,
    worker_id: str,
    progress_after: float,
) -> tuple[_Failure | None, str | None]:
    """(failure, None) or (None, id of the committed SUCCEEDED/REUSED StageRun)."""
    with sf() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise LookupError(f"Unknown job {job_id}")
        attempt = _next_attempt(s, job_id, stage)
        adir = paths.attempt_dir(stage, attempt)
        stderr_rel = (adir / "stderr.log").relative_to(paths.root).as_posix()
        ctx = StageContext(s, job, paths, settings, attempt, paths.tmp_dir(stage, attempt))
        try:
            config = _config(settings, impl)
            ih = stage_input_hash(impl, ctx)
            reuse = _find_reuse(s, job_id, stage, ih, paths)
        except Exception as exc:
            s.rollback()
            failure = _classify(exc, stage, stderr_rel, paths.root / stderr_rel)
            now = utcnow()
            s.add(
                StageRun(
                    job_id=job_id,
                    stage=stage.value,
                    attempt=attempt,
                    status=StageRunStatus.FAILED.value,
                    worker_id=worker_id,
                    started_at=now,
                    finished_at=now,
                    heartbeat_at=now,
                    error_type=failure.error_type,
                    error_message=failure.message,
                    stderr_path=stderr_rel,
                )
            )
            _commit_new_run(s)
            return failure, None

        now = utcnow()
        if reuse.ok:
            reused = StageRun(
                job_id=job_id,
                stage=stage.value,
                attempt=attempt,
                status=StageRunStatus.REUSED.value,
                input_hash=ih,
                effective_config=config,
                worker_id=worker_id,
                started_at=now,
                finished_at=now,
                heartbeat_at=now,
            )
            s.add(reused)
            _commit_new_run(s)
            if reuse.warnings:  # M2: a rerun starts with no warnings; the reused run's come back
                s.refresh(job, ["warnings"])
                job.warnings = list(dict.fromkeys([*job.warnings, *reuse.warnings]))
            _set_progress(s, job_id, progress_after)
            s.commit()
            return None, reused.id

        run = StageRun(
            job_id=job_id,
            stage=stage.value,
            attempt=attempt,
            status=StageRunStatus.RUNNING.value,
            input_hash=ih,
            effective_config=config,
            worker_id=worker_id,
            started_at=now,
            heartbeat_at=now,
            stderr_path=stderr_rel,
        )
        s.add(run)
        _commit_new_run(s)  # visible to other processes before the stage starts
        run_id = run.id
        interval = max(settings.lease_timeout_s / 3, 0.01)
        with _heartbeat(sf, run_id, interval):
            try:
                with s.no_autoflush:
                    _check_disk(impl, ctx)
                _quarantine(reuse.quarantine, paths, stage, attempt)
                ctx.tmp_dir.mkdir(parents=True, exist_ok=True)
                with s.no_autoflush:
                    outputs = _run_guarded(s, impl, ctx)
                    planned = _validate_outputs(ctx, outputs, ih)
                    _place_outputs(s, job_id, planned, stage, attempt, paths)
                    s.refresh(job, ["warnings"])
                _upsert_artifacts(s, job_id, run_id, planned)
                run.status = StageRunStatus.SUCCEEDED.value
                run.finished_at = run.heartbeat_at = utcnow()
                own = list(dict.fromkeys(ctx.warnings))
                run.metrics = {**run.metrics, _WARNINGS_KEY: own}  # for a later REUSED run (M2)
                job.warnings = list(dict.fromkeys([*job.warnings, *own]))
                _set_progress(s, job_id, progress_after)
                s.commit()
                return None, run_id
            except Exception as exc:
                s.rollback()
                failure = _classify(exc, stage, stderr_rel, paths.root / stderr_rel)
                shutil.rmtree(ctx.tmp_dir, ignore_errors=True)  # partial outputs go; stderr.log stays
                failed = s.get(StageRun, run_id)
                assert failed is not None
                failed.status = StageRunStatus.FAILED.value
                failed.finished_at = utcnow()
                failed.error_type = failure.error_type
                failed.error_message = failure.message
                s.commit()
                return failure, None


def _fail_job(sf: sessionmaker[Session], job_id: str, failure: _Failure) -> None:
    with sf() as s:
        s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
            .values(
                status=JobStatus.FAILED.value,
                error_type=failure.error_type,
                error_message=failure.message,
                updated_at=utcnow(),
            )
        )
        s.commit()


def run_job(
    sf: sessionmaker[Session],
    job_id: str,
    settings: Settings,
    *,
    worker_id: str,
    stages: Mapping[Stage, StageImpl],
    pipeline: Sequence[Stage] = PIPELINE_PHASE1,
    sleep: Callable[[float], None] = time.sleep,
) -> JobStatus:
    missing = [st.value for st in pipeline if st not in stages]
    if missing:
        raise ValueError(f"No implementation for stages: {', '.join(missing)}")
    paths = JobPaths(Path(settings.data_dir).resolve(), job_id)
    with sf() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise LookupError(f"Unknown job {job_id}")
        if job.status not in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
            return JobStatus(job.status)
        s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]))
            .values(status=JobStatus.RUNNING.value, error_type=None, error_message=None)
        )
        s.commit()
    if (status := _status(sf, job_id)) != JobStatus.RUNNING:
        return status

    total = sum(STAGE_WEIGHTS[st] for st in pipeline)
    done = 0.0
    for stage in pipeline:
        # Anything but RUNNING means this run lost the job (cancel, cancel+retry, another owner): stop.
        if (status := _status(sf, job_id)) != JobStatus.RUNNING:
            return status
        with sf() as s:
            s.execute(update(Job).where(Job.id == job_id).values(current_stage=stage.value))
            s.commit()
        done += STAGE_WEIGHTS[stage]
        progress = min(done / total, 1.0)
        failures = 0
        while True:
            try:
                failure = _attempt(sf, job_id, stage, stages[stage], settings, paths, worker_id, progress)
            except _AttemptTaken:
                _log.info("job %s: another process owns %s; stopping", job_id, stage.value)
                return _status(sf, job_id)
            if failure is None:
                break
            failures += 1
            if failure.retryable and failures < settings.stage_max_attempts:
                if (status := _status(sf, job_id)) != JobStatus.RUNNING:
                    return status
                sleep(settings.retry_base_s * 2 ** (failures - 1))
                if (status := _status(sf, job_id)) != JobStatus.RUNNING:
                    return status
                continue
            _fail_job(sf, job_id, failure)
            return _status(sf, job_id)
        with sf() as s:
            export_manifest(s, job_id, paths)

    with sf() as s:
        s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
            .values(status=JobStatus.COMPLETED.value, progress=1.0, updated_at=utcnow())
        )
        s.commit()
    return _status(sf, job_id)


def requeue_stale_jobs(session: Session, settings: Settings, now: datetime) -> list[str]:
    """Requeue RUNNING jobs that show no sign of life within the lease. The caller commits.

    Alive means the job row changed (claim, stage start or commit) or any of its StageRuns heartbeated
    after the cutoff, i.e. max(heartbeat, Job.updated_at) is the lease clock (R6, I5). Each requeue is a
    conditional UPDATE that re-checks all of this, so a job cancelled, finished or claimed again since it
    was read is left alone.
    """
    cutoff = now - timedelta(seconds=settings.lease_timeout_s)
    alive_run = exists().where(
        StageRun.job_id == Job.id,
        func.coalesce(StageRun.heartbeat_at, StageRun.started_at) >= cutoff,
    )
    stale = and_(Job.status == JobStatus.RUNNING.value, Job.updated_at < cutoff, ~alive_run)
    requeued: list[str] = []
    for job_id in session.scalars(select(Job.id).where(stale)).all():
        res = session.execute(
            update(Job)
            .where(Job.id == job_id, stale)
            .values(status=JobStatus.QUEUED.value, updated_at=now)
            .execution_options(synchronize_session=False)
        )
        if res.rowcount != 1:  # type: ignore[attr-defined]
            continue
        session.execute(
            update(StageRun)
            .where(StageRun.job_id == job_id, StageRun.status == StageRunStatus.RUNNING.value)
            .values(
                status=StageRunStatus.FAILED.value,
                finished_at=now,
                error_type="Interrupted",
                error_message=INTERRUPTED_MESSAGE,
            )
            .execution_options(synchronize_session=False)
        )
        requeued.append(job_id)
    return requeued


def abandon_job(
    sf: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    worker_id: str,
    *,
    requeue: bool,
    message: str = INTERRUPTED_MESSAGE,
) -> None:
    """Best effort after a worker lost control of `job_id` mid-run (interrupt or crash, I1).

    Marks this worker's RUNNING StageRuns FAILED/"Interrupted" and deletes their tmp dirs (stderr.log
    stays). With `requeue`, the job goes back to QUEUED only while it is still RUNNING and no other worker
    holds a RUNNING StageRun for it (Cancel, Retry and a new claim may have happened meanwhile).
    """
    now = utcnow()
    paths = JobPaths(Path(settings.data_dir).resolve(), job_id)
    with sf() as s:
        mine = s.execute(
            select(StageRun.id, StageRun.stage, StageRun.attempt).where(
                StageRun.job_id == job_id,
                StageRun.status == StageRunStatus.RUNNING.value,
                StageRun.worker_id == worker_id,
            )
        ).all()
        if mine:
            s.execute(
                update(StageRun)
                .where(
                    StageRun.id.in_([m.id for m in mine]),
                    StageRun.status == StageRunStatus.RUNNING.value,
                )
                .values(
                    status=StageRunStatus.FAILED.value,
                    finished_at=now,
                    error_type="Interrupted",
                    error_message=message,
                )
                .execution_options(synchronize_session=False)
            )
        if requeue:
            other_owner = exists().where(
                StageRun.job_id == Job.id,
                StageRun.status == StageRunStatus.RUNNING.value,
                StageRun.worker_id != worker_id,
            )
            s.execute(
                update(Job)
                .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value, ~other_owner)
                .values(status=JobStatus.QUEUED.value, updated_at=now)
                .execution_options(synchronize_session=False)
            )
        s.commit()
    for m in mine:
        shutil.rmtree(paths.tmp_dir(Stage(m.stage), m.attempt), ignore_errors=True)


__all__ = ["INTERRUPTED_MESSAGE", "abandon_job", "requeue_stale_jobs", "run_job", "stage_input_hash"]

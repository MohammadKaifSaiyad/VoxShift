"""Worker loop resilience: lease expiry without a restart, interrupts and crashes (SPEC 6.1, I1)."""

import threading
import time
from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.db.models import Job, JobStatus, StageRun, utcnow
from dubber.engine.base import StageContext, StageOutput
from dubber.stages import PIPELINE_PHASE1, Stage
from dubber.storage import JobPaths
from dubber.worker import run_worker
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker


def _job(db: sessionmaker[Session], status: JobStatus = JobStatus.QUEUED) -> str:
    with db() as s:
        job = Job(
            status=status.value,
            source_type="upload",
            original_filename="a.mp4",
            source_language="tr",
            target_language="en",
            idempotency_key=f"k-{time.monotonic_ns()}",
        )
        s.add(job)
        s.commit()
        return job.id


def _runs(db: sessionmaker[Session], job_id: str) -> list[StageRun]:
    with db() as s:
        return list(s.scalars(select(StageRun).where(StageRun.job_id == job_id).order_by(StageRun.attempt)))


def _status(db: sessionmaker[Session], job_id: str) -> str:
    with db() as s:
        job = s.get(Job, job_id)
        assert job is not None
        return job.status


class _Stage:
    """Writes a partial file in tmp, then raises `exc` (or succeeds when exc is None)."""

    version = 1
    config_keys: tuple[str, ...] = ()

    def __init__(self, stage: Stage, exc: BaseException | None = None) -> None:
        self.stage = stage
        self.exc = exc

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {}

    def run(self, ctx: StageContext) -> list[StageOutput]:
        tmp = ctx.tmp_dir / "partial.bin"
        tmp.write_bytes(b"x" * 1000)
        if self.exc is not None:
            raise self.exc
        return [StageOutput(self.stage.value.lower(), "audio", tmp, f"audio/{self.stage.value.lower()}.bin")]


def test_worker_requeues_a_job_whose_lease_expires_without_a_restart(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C and an immediate restart: the dead job still has a fresh heartbeat when the worker starts."""
    import dubber.worker as worker_mod

    fast = settings.model_copy(update={"lease_timeout_s": 0.5, "worker_poll_s": 0.02})
    jid = _job(db, JobStatus.RUNNING)
    now = utcnow()
    with db() as s:
        s.add(StageRun(job_id=jid, stage="INGESTING", attempt=1, status="RUNNING", worker_id="dead:1",
                       started_at=now, heartbeat_at=now))  # fmt: skip
        s.commit()
    monkeypatch.setattr(worker_mod, "claim_next_job", lambda session, worker_id: None)  # watch, never run
    stop = threading.Event()
    th = threading.Thread(target=run_worker, args=(fast,), kwargs={"stop": stop})
    th.start()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _status(db, jid) != "QUEUED":
            time.sleep(0.02)
    finally:
        stop.set()
        th.join(5)
    assert not th.is_alive()
    assert _status(db, jid) == "QUEUED"
    (r,) = _runs(db, jid)
    assert (r.status, r.error_type) == ("FAILED", "Interrupted")


def _registry(first: _Stage) -> dict[Stage, _Stage]:
    reg = {st: _Stage(st) for st in PIPELINE_PHASE1}
    reg[first.stage] = first
    return reg


def test_worker_interrupt_marks_the_stage_run_and_requeues_the_job(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubber.worker as worker_mod

    jid = _job(db)
    stage = _Stage(Stage.INGESTING, KeyboardInterrupt())
    monkeypatch.setattr(worker_mod, "build_stage_registry", lambda _s: _registry(stage))
    with pytest.raises(KeyboardInterrupt):
        run_worker(settings, once=True)
    assert _status(db, jid) == "QUEUED"
    (r,) = _runs(db, jid)
    assert (r.status, r.error_type, r.error_message) == (
        "FAILED",
        "Interrupted",
        "Interrupted (worker stopped)",
    )
    assert r.finished_at is not None
    paths = JobPaths(settings.data_dir, jid)
    assert not paths.tmp_dir(Stage.INGESTING, 1).exists()  # the partial is gone


def test_worker_interrupt_leaves_a_job_owned_by_another_worker(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel, Retry and a second worker's claim happened while this worker was still in the stage."""
    import dubber.worker as worker_mod

    jid = _job(db)

    def stolen(sf, job_id, settings, *, worker_id, stages, **kw):  # type: ignore[no-untyped-def]
        now = utcnow()
        with sf() as s:
            s.add(StageRun(job_id=job_id, stage="INGESTING", attempt=1, status="RUNNING", worker_id=worker_id,
                           started_at=now, heartbeat_at=now))  # fmt: skip
            s.add(StageRun(job_id=job_id, stage="INGESTING", attempt=2, status="RUNNING", worker_id="other:2",
                           started_at=now, heartbeat_at=now))  # fmt: skip
            s.commit()
        raise KeyboardInterrupt

    monkeypatch.setattr(worker_mod, "run_job", stolen)
    with pytest.raises(KeyboardInterrupt):
        run_worker(settings, once=True)
    assert _status(db, jid) == "RUNNING"  # the other worker keeps it
    mine, theirs = _runs(db, jid)
    assert (mine.status, mine.error_type) == ("FAILED", "Interrupted")
    assert (theirs.status, theirs.error_type) == ("RUNNING", None)


def test_worker_crash_marks_the_in_flight_stage_run_failed(
    settings: Settings,
    db: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import dubber.worker as worker_mod

    jid = _job(db)

    def crash(sf, job_id, settings, *, worker_id, stages, **kw):  # type: ignore[no-untyped-def]
        now = utcnow()
        with sf() as s:
            s.add(StageRun(job_id=job_id, stage="INGESTING", attempt=1, status="RUNNING", worker_id=worker_id,
                           started_at=now, heartbeat_at=now))  # fmt: skip
            s.commit()
        (JobPaths(settings.data_dir, job_id).tmp_dir(Stage.INGESTING, 1)).mkdir(parents=True)
        raise RuntimeError("secret transcript text")

    monkeypatch.setattr(worker_mod, "run_job", crash)
    run_worker(settings, once=True)
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None and (job.status, job.error_type) == ("FAILED", "InternalError")
    (r,) = _runs(db, jid)
    assert (r.status, r.error_type) == ("FAILED", "Interrupted")
    assert not JobPaths(settings.data_dir, jid).tmp_dir(Stage.INGESTING, 1).exists()
    assert "secret" not in caplog.text


def test_interrupted_tmp_cleanup_keeps_the_attempt_log(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubber.worker as worker_mod

    jid = _job(db)

    class _Logging(_Stage):
        def run(self, ctx: StageContext) -> list[StageOutput]:
            log: Path = ctx.paths.attempt_dir(self.stage, ctx.attempt) / "stderr.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("tool output\n")
            return super().run(ctx)

    stage = _Logging(Stage.INGESTING, KeyboardInterrupt())
    monkeypatch.setattr(worker_mod, "build_stage_registry", lambda _s: _registry(stage))
    with pytest.raises(KeyboardInterrupt):
        run_worker(settings, once=True)
    paths = JobPaths(settings.data_dir, jid)
    assert (paths.attempt_dir(Stage.INGESTING, 1) / "stderr.log").read_text() == "tool output\n"
    assert not paths.tmp_dir(Stage.INGESTING, 1).exists()


@pytest.mark.parametrize(("every", "at_least", "at_most"), [(0.05, 3, 1000), (3600.0, 1, 1)])
def test_worker_sweeps_remote_cleanup_at_start_and_then_at_most_hourly(
    settings: Settings,
    db: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    every: float,
    at_least: int,
    at_most: int,
) -> None:
    """I3: closed Kaggle batches are charged their full timeout until a sweep sees the kernel stop, so a
    long-lived worker sweeps again while it runs (at most once per SWEEP_EVERY_S, an hour), not only at
    start."""
    import dubber.worker as worker_mod

    assert worker_mod.SWEEP_EVERY_S == 3600.0
    sweeps: list[int] = []
    monkeypatch.setattr(worker_mod, "sweep_remote_cleanup", lambda _sf, _s: sweeps.append(1) or [])
    monkeypatch.setattr(worker_mod, "SWEEP_EVERY_S", every)
    fast = settings.model_copy(update={"worker_poll_s": 0.01})
    stop = threading.Event()
    th = threading.Thread(target=run_worker, args=(fast,), kwargs={"stop": stop})
    th.start()
    try:
        time.sleep(0.4)
    finally:
        stop.set()
        th.join(5)
    assert not th.is_alive()
    assert at_least <= len(sweeps) <= at_most

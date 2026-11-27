import json
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from dubber.config import Settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun, utcnow
from dubber.engine.base import StageContext, StageOutput
from dubber.engine.manifest import export_manifest
from dubber.engine.runner import requeue_stale_jobs, run_job
from dubber.errors import Fatal, Retryable
from dubber.stages import Stage
from dubber.storage import JobPaths
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

S1, S2 = Stage.INGESTING, Stage.EXTRACTING_AUDIO
PIPE = (S1, S2)


class Fake:
    """Writes one real file per run; `behaviour` may raise or mutate the context."""

    version = 1
    config_keys: tuple[str, ...] = ()

    def __init__(
        self,
        stage: Stage,
        content: bytes = b"data",
        final_rel: str | None = None,
        behaviour: Callable[[StageContext, int], None] | None = None,
    ) -> None:
        self.stage = stage
        self.content = content
        self.final_rel = final_rel or f"audio/{stage.value.lower()}.{{h}}.bin"
        self.behaviour = behaviour
        self.calls = 0

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {}

    def run(self, ctx: StageContext) -> list[StageOutput]:
        self.calls += 1
        if self.behaviour:
            self.behaviour(ctx, self.calls)
        tmp = ctx.tmp_dir / "out.bin"
        tmp.write_bytes(self.content)
        return [StageOutput(self.stage.value.lower(), "audio", tmp, self.final_rel, downloadable=True)]


def make_job(db: sessionmaker[Session], status: JobStatus = JobStatus.QUEUED) -> str:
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


def go(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    fakes: list[Fake],
    sleeps: list[float] | None = None,
) -> JobStatus:
    return run_job(
        db,
        job_id,
        settings,
        worker_id="w1",
        stages={f.stage: f for f in fakes},
        pipeline=PIPE,
        sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
    )


def runs(db: sessionmaker[Session], job_id: str, stage: Stage | None = None) -> list[StageRun]:
    with db() as s:
        q = select(StageRun).where(StageRun.job_id == job_id).order_by(StageRun.started_at, StageRun.attempt)
        if stage:
            q = q.where(StageRun.stage == stage.value)
        return list(s.scalars(q))


def set_queued(db: sessionmaker[Session], job_id: str) -> None:
    with db() as s:
        job = s.get(Job, job_id)
        assert job
        job.status = JobStatus.QUEUED.value
        s.commit()


def test_stage_runs_and_registers_artifacts(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    a, b = Fake(S1, b"one"), Fake(S2, b"two")
    assert go(db, settings, jid, [a, b]) == JobStatus.COMPLETED
    paths = JobPaths(settings.data_dir, jid)
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.status == "COMPLETED" and job.progress == 1.0 and job.error_type is None
        arts = {x.name: x for x in s.scalars(select(Artifact).where(Artifact.job_id == jid))}
    assert set(arts) == {"ingesting", "extracting_audio"}
    art = arts["ingesting"]
    assert (paths.root / art.path).read_bytes() == b"one" and art.size == 3 and art.downloadable
    assert art.path.startswith("audio/ingesting.") and not Path(art.path).is_absolute()
    sr = runs(db, jid, S1)[0]
    assert sr.status == "SUCCEEDED" and sr.attempt == 1 and sr.input_hash and sr.input_hash[:12] in art.path
    assert art.stage_run_id == sr.id and sr.stderr_path == "runs/INGESTING/1/stderr.log"
    assert (paths.attempt_dir(S1, 1) / "tmp").is_dir()
    assert not (paths.attempt_dir(S1, 1) / "tmp" / "out.bin").exists()


def test_non_queued_job_is_returned_unchanged(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db, JobStatus.COMPLETED)
    a = Fake(S1)
    assert go(db, settings, jid, [a, Fake(S2)]) == JobStatus.COMPLETED
    assert a.calls == 0 and runs(db, jid) == []


def test_same_input_hash_is_reused(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    a, b = Fake(S1), Fake(S2)
    go(db, settings, jid, [a, b])
    set_queued(db, jid)
    assert go(db, settings, jid, [a, b]) == JobStatus.COMPLETED
    assert (a.calls, b.calls) == (1, 1)
    rs = runs(db, jid, S1)
    assert [r.status for r in rs] == ["SUCCEEDED", "REUSED"]
    assert [r.attempt for r in rs] == [1, 2] and rs[0].input_hash == rs[1].input_hash


def test_changed_artifact_forces_rerun_and_quarantines(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    a, b = Fake(S1, b"good"), Fake(S2)
    go(db, settings, jid, [a, b])
    paths = JobPaths(settings.data_dir, jid)
    with db() as s:
        rel = s.scalars(select(Artifact).where(Artifact.name == "ingesting")).one().path
    (paths.root / rel).write_bytes(b"tampered")
    set_queued(db, jid)
    assert go(db, settings, jid, [a, b]) == JobStatus.COMPLETED
    assert a.calls == 2 and b.calls == 1
    assert (paths.root / rel).read_bytes() == b"good"
    assert (paths.attempt_dir(S1, 2) / "quarantine" / rel).read_bytes() == b"tampered"
    assert [r.status for r in runs(db, jid, S1)] == ["SUCCEEDED", "SUCCEEDED"]


def test_missing_artifact_forces_rerun(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    a = Fake(S1)
    go(db, settings, jid, [a, Fake(S2)])
    with db() as s:
        rel = s.scalars(select(Artifact).where(Artifact.name == "ingesting")).one().path
    (JobPaths(settings.data_dir, jid).root / rel).unlink()
    set_queued(db, jid)
    go(db, settings, jid, [a, Fake(S2)])
    assert a.calls == 2


def test_retryable_backs_off_then_succeeds(settings: Settings, db: sessionmaker[Session]) -> None:
    def flaky(ctx: StageContext, n: int) -> None:
        if n < 3:
            raise Retryable("temporary")

    jid = make_job(db)
    sleeps: list[float] = []
    assert go(db, settings, jid, [Fake(S1, behaviour=flaky), Fake(S2)], sleeps) == JobStatus.COMPLETED
    assert sleeps == [2.0, 4.0]
    rs = runs(db, jid, S1)
    assert [r.status for r in rs] == ["FAILED", "FAILED", "SUCCEEDED"] and [r.attempt for r in rs] == [
        1,
        2,
        3,
    ]
    assert rs[0].error_type == "Retryable"


def test_retries_exhausted_fails_job(settings: Settings, db: sessionmaker[Session]) -> None:
    def always(ctx: StageContext, n: int) -> None:
        raise Retryable("still down")

    jid = make_job(db)
    sleeps: list[float] = []
    assert go(db, settings, jid, [Fake(S1, behaviour=always), Fake(S2)], sleeps) == JobStatus.FAILED
    assert sleeps == [2.0, 4.0]
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type == "Retryable" and job.error_message == "still down"


def test_fatal_fails_job_with_readable_message(settings: Settings, db: sessionmaker[Session]) -> None:
    def boom(ctx: StageContext, n: int) -> None:
        ctx.job.source_sha256 = "x" * 64  # must be rolled back
        raise Fatal("The video has no audio track.")

    jid = make_job(db)
    nxt = Fake(S2)
    assert go(db, settings, jid, [Fake(S1, behaviour=boom), nxt]) == JobStatus.FAILED
    assert nxt.calls == 0
    with db() as s:
        job = s.get(Job, jid)
        assert job
        assert (job.error_type, job.error_message) == ("Fatal", "The video has no audio track.")
        assert job.source_sha256 is None
    (r,) = runs(db, jid, S1)
    assert r.status == "FAILED" and r.error_message == "The video has no audio track."


def test_unexpected_exception_is_internal_error(settings: Settings, db: sessionmaker[Session]) -> None:
    def boom(ctx: StageContext, n: int) -> None:
        raise RuntimeError("secret transcript text")

    jid = make_job(db)
    assert go(db, settings, jid, [Fake(S1, behaviour=boom), Fake(S2)]) == JobStatus.FAILED
    with db() as s:
        job = s.get(Job, jid)
        assert job
        assert job.error_type == "InternalError"
        assert job.error_message == "Internal error during INGESTING; see runs/INGESTING/1/stderr.log"
        assert "secret" not in (job.error_message or "")
    log = (JobPaths(settings.data_dir, jid).root / "runs/INGESTING/1/stderr.log").read_text()
    assert "RuntimeError: secret transcript text" in log


def test_success_commits_stage_mutations_and_warnings(settings: Settings, db: sessionmaker[Session]) -> None:
    def mutate(ctx: StageContext, n: int) -> None:
        ctx.job.source_sha256 = "a" * 64
        ctx.warnings.extend(["w1", "w1", "w2"])

    jid = make_job(db)
    go(db, settings, jid, [Fake(S1, behaviour=mutate), Fake(S2)])
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.source_sha256 == "a" * 64 and job.warnings == ["w1", "w2"]


def test_cancel_between_stages(settings: Settings, db: sessionmaker[Session]) -> None:
    def cancel(ctx: StageContext, n: int) -> None:
        ctx.job.status = JobStatus.CANCELLED.value

    jid = make_job(db)
    second = Fake(S2)
    assert go(db, settings, jid, [Fake(S1, behaviour=cancel), second]) == JobStatus.CANCELLED
    assert second.calls == 0
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.status == "CANCELLED"


def test_never_overwrites_published_files(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    dest = JobPaths(settings.data_dir, jid).root / "audio" / "fixed.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"other")
    assert go(db, settings, jid, [Fake(S1, b"mine", "audio/fixed.bin"), Fake(S2)]) == JobStatus.FAILED
    assert dest.read_bytes() == b"other"
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_message == "Output already exists and differs: audio/fixed.bin"
        assert s.scalars(select(Artifact)).all() == []


def test_identical_existing_output_is_kept(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    dest = JobPaths(settings.data_dir, jid).root / "audio" / "fixed.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"same")
    assert go(db, settings, jid, [Fake(S1, b"same", "audio/fixed.bin"), Fake(S2)]) == JobStatus.COMPLETED
    assert list((JobPaths(settings.data_dir, jid).tmp_dir(S1, 1)).iterdir()) == []


def test_escaping_output_path_is_rejected(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    assert go(db, settings, jid, [Fake(S1, final_rel="../evil.bin"), Fake(S2)]) == JobStatus.FAILED


def test_heartbeat_updates_while_stage_runs(settings: Settings, db: sessionmaker[Session]) -> None:
    fast = settings.model_copy(update={"lease_timeout_s": 0.3})
    seen: list[tuple[object, object]] = []

    def slow(ctx: StageContext, n: int) -> None:
        time.sleep(0.6)
        with db() as s:
            r = s.scalars(select(StageRun).where(StageRun.status == "RUNNING")).one()
            seen.append((r.started_at, r.heartbeat_at))

    jid = make_job(db)
    go(db, fast, jid, [Fake(S1, behaviour=slow), Fake(S2)])
    ((started, beat),) = seen
    assert beat > started  # type: ignore[operator]


def test_stale_running_job_is_requeued(settings: Settings, db: sessionmaker[Session]) -> None:
    now = utcnow()
    stale, fresh, bare = (make_job(db, JobStatus.RUNNING) for _ in range(3))
    old = now - timedelta(seconds=settings.lease_timeout_s + 30)
    with db() as s:
        s.add(StageRun(job_id=stale, stage=S1.value, status="RUNNING", started_at=old, heartbeat_at=old))
        s.add(StageRun(job_id=fresh, stage=S1.value, status="RUNNING", started_at=now, heartbeat_at=now))
        bj = s.get(Job, bare)
        assert bj
        bj.updated_at = old
        s.commit()
        assert sorted(requeue_stale_jobs(s, settings, now)) == sorted([stale, bare])
        s.commit()
    with db() as s:
        assert [s.get(Job, j).status for j in (stale, fresh, bare)] == ["QUEUED", "RUNNING", "QUEUED"]  # type: ignore[union-attr]
    (r,) = runs(db, stale)
    assert (r.status, r.error_type, r.error_message) == (
        "FAILED",
        "Interrupted",
        "Interrupted (worker stopped)",
    )
    assert runs(db, fresh)[0].status == "RUNNING"


def test_manifest_matches_artifact_rows(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    go(db, settings, jid, [Fake(S1, b"one"), Fake(S2, b"three")])
    paths = JobPaths(settings.data_dir, jid)
    doc = json.loads(paths.manifest_path.read_text())
    with db() as s:
        rows = s.scalars(select(Artifact).where(Artifact.job_id == jid).order_by(Artifact.name)).all()
        export_manifest(s, jid, paths)
        assert doc == json.loads(paths.manifest_path.read_text())
        assert doc["artifacts"] == [
            {"name": a.name, "kind": a.kind, "path": a.path, "size": a.size, "sha256": a.sha256} for a in rows
        ]
    assert [a["name"] for a in doc["artifacts"]] == ["extracting_audio", "ingesting"]
    assert not list(paths.root.glob("manifest.json.tmp"))

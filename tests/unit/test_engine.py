import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
from dubber import hashing
from dubber.config import Settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun, utcnow
from dubber.engine.base import StageContext, StageOutput
from dubber.engine.manifest import export_manifest
from dubber.engine.runner import requeue_stale_jobs, run_job
from dubber.errors import Fatal, Retryable
from dubber.hashing import sha256_file
from dubber.stages import Stage
from dubber.storage import JobPaths
from sqlalchemy import event, select, update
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
        self.state: dict[str, object] = {}

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return dict(self.state)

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


def cancel_via_api(db: sessionmaker[Session], job_id: str) -> None:
    with db() as s:
        job = s.get(Job, job_id)
        assert job
        job.status = JobStatus.CANCELLED.value
        s.commit()


def test_cancel_between_stages(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    second = Fake(S2)
    first = Fake(S1, behaviour=lambda ctx, n: cancel_via_api(db, jid))
    assert go(db, settings, jid, [first, second]) == JobStatus.CANCELLED
    assert second.calls == 0
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.status == "CANCELLED"


def test_cancel_before_retry_stops_without_sleeping(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)

    def cancel_then_fail(ctx: StageContext, n: int) -> None:
        cancel_via_api(db, jid)
        raise Retryable("temporary")

    a = Fake(S1, behaviour=cancel_then_fail)
    sleeps: list[float] = []
    assert go(db, settings, jid, [a, Fake(S2)], sleeps) == JobStatus.CANCELLED
    assert sleeps == [] and a.calls == 1


def test_reuse_requires_latest_succeeded_run_to_match(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    a, b = Fake(S1), Fake(S2)
    for state in ({"v": 1}, {"v": 2}, {"v": 1}):
        a.state = state
        go(db, settings, jid, [a, b])
        set_queued(db, jid)
    assert a.calls == 3
    assert [r.status for r in runs(db, jid, S1)] == ["SUCCEEDED"] * 3
    with db() as s:
        art = s.scalars(select(Artifact).where(Artifact.name == "ingesting")).one()
        last = runs(db, jid, S1)[-1]
        assert art.stage_run_id == last.id


def test_stage_sees_fresh_warnings_merge(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)

    def warn(ctx: StageContext, n: int) -> None:
        with db() as s2:
            j = s2.get(Job, jid)
            assert j
            j.warnings = ["api"]
            s2.commit()
        ctx.warnings.append("stage")

    go(db, settings, jid, [Fake(S1, behaviour=warn), Fake(S2)])
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.warnings == ["api", "stage"]


def test_rerun_keeps_the_warnings_of_reused_stages_without_piling_up(
    settings: Settings, db: sessionmaker[Session]
) -> None:
    """M2: "Run again" resets the job's warnings; a stage that is REUSED (it does not run, so it cannot
    warn again) brings back the warnings its SUCCEEDED run recorded, and a stage that runs again warns
    afresh, so the lines neither vanish nor pile up."""
    from dubber.jobs import requeue_for_rerun

    jid = make_job(db)
    a = Fake(S1, behaviour=lambda ctx, n: ctx.warnings.append("quiet_audio"))
    b = Fake(S2, behaviour=lambda ctx, n: ctx.warnings.append(f"{n} lines sped up"))
    assert go(db, settings, jid, [a, b]) == JobStatus.COMPLETED
    with db() as s:
        assert requeue_for_rerun(s, jid)
        job = s.get(Job, jid)
        assert job and job.warnings == []
    b.state = {"v": 2}  # S2's input changed: it runs again; S1 is reused
    assert go(db, settings, jid, [a, b]) == JobStatus.COMPLETED
    assert (a.calls, b.calls) == (1, 2)
    assert [r.status for r in runs(db, jid, S1)] == ["SUCCEEDED", "REUSED"]
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.warnings == ["quiet_audio", "2 lines sped up"]


class TwoOutputs(Fake):
    def run(self, ctx: StageContext) -> list[StageOutput]:
        good = ctx.tmp_dir / "good.bin"
        good.write_bytes(b"x")
        return [
            StageOutput("good", "audio", good, "audio/good.bin"),
            StageOutput("bad", "audio", ctx.tmp_dir / "missing.bin", "audio/bad.bin"),
        ]


def test_invalid_output_publishes_nothing(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    assert go(db, settings, jid, [TwoOutputs(S1), Fake(S2)]) == JobStatus.FAILED
    root = JobPaths(settings.data_dir, jid).root
    assert not (root / "audio" / "good.bin").exists()
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type == "InternalError"
        assert s.scalars(select(Artifact)).all() == []


@pytest.mark.parametrize("rel", ["../evil.bin", "/abs.bin", "manifest.json", "runs/x.bin", "batches/x.bin"])
def test_forbidden_output_path_is_internal_error(
    settings: Settings, db: sessionmaker[Session], rel: str
) -> None:
    jid = make_job(db)
    assert go(db, settings, jid, [Fake(S1, final_rel=rel), Fake(S2)]) == JobStatus.FAILED
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type == "InternalError"


def test_orphan_output_is_quarantined_not_replaced_in_place(
    settings: Settings, db: sessionmaker[Session]
) -> None:
    jid = make_job(db)
    root = JobPaths(settings.data_dir, jid).root
    dest = root / "audio" / "fixed.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"orphan")
    assert go(db, settings, jid, [Fake(S1, b"mine", "audio/fixed.bin"), Fake(S2)]) == JobStatus.COMPLETED
    assert dest.read_bytes() == b"mine"
    assert (root / "runs/INGESTING/1/quarantine/audio/fixed.bin").read_bytes() == b"orphan"


def test_recorded_output_that_differs_is_superseded(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    root = JobPaths(settings.data_dir, jid).root
    a = Fake(S1, b"old", "audio/fixed.bin")
    go(db, settings, jid, [a, Fake(S2)])
    set_queued(db, jid)
    a.state, a.content = {"v": 2}, b"new"
    assert go(db, settings, jid, [a, Fake(S2)]) == JobStatus.COMPLETED
    assert (root / "audio/fixed.bin").read_bytes() == b"new"
    assert (root / "runs/INGESTING/2/superseded/audio/fixed.bin").read_bytes() == b"old"
    with db() as s:
        art = s.scalars(select(Artifact).where(Artifact.name == "ingesting")).one()
        assert art.sha256 == sha256_file(root / "audio/fixed.bin")


def test_no_write_lock_held_while_stage_runs(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    started, release = threading.Event(), threading.Event()

    def block(ctx: StageContext, n: int) -> None:
        ctx.job.source_sha256 = "b" * 64
        ctx.session.scalars(select(Artifact)).all()  # would autoflush the mutation
        started.set()
        release.wait(10)

    result: list[JobStatus] = []
    th = threading.Thread(
        target=lambda: result.append(go(db, settings, jid, [Fake(S1, behaviour=block), Fake(S2)]))
    )
    th.start()
    try:
        assert started.wait(5)
        t0 = time.monotonic()
        with db() as s:
            j = s.get(Job, jid)
            assert j
            j.background_mode = "keep"
            s.commit()
        assert time.monotonic() - t0 < 1.0
    finally:
        release.set()
        th.join(10)
    assert result == [JobStatus.COMPLETED]


def test_flush_during_run_fails_as_internal_error(settings: Settings, db: sessionmaker[Session]) -> None:
    def flush(ctx: StageContext, n: int) -> None:
        ctx.job.source_sha256 = "c" * 64
        ctx.session.flush()

    jid = make_job(db)
    assert go(db, settings, jid, [Fake(S1, behaviour=flush), Fake(S2)]) == JobStatus.FAILED
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type == "InternalError" and job.source_sha256 is None


def test_identical_existing_output_is_kept(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    dest = JobPaths(settings.data_dir, jid).root / "audio" / "fixed.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"same")
    assert go(db, settings, jid, [Fake(S1, b"same", "audio/fixed.bin"), Fake(S2)]) == JobStatus.COMPLETED
    assert list((JobPaths(settings.data_dir, jid).tmp_dir(S1, 1)).iterdir()) == []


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
        for j in (stale, fresh, bare):
            row = s.get(Job, j)
            assert row
            row.updated_at = old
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


class Dup(Fake):
    def __init__(self, stage: Stage, rels: list[tuple[str, str]]) -> None:
        super().__init__(stage)
        self.rels = rels

    def run(self, ctx: StageContext) -> list[StageOutput]:
        outs = []
        for i, (name, rel) in enumerate(self.rels):
            f = ctx.tmp_dir / f"o{i}.bin"
            f.write_bytes(b"x%d" % i)
            outs.append(StageOutput(name, "audio", f, rel))
        return outs


@pytest.mark.parametrize(
    "rels",
    [
        [("a", "audio/a.bin"), ("a", "audio/b.bin")],
        [("a", "audio/a.bin"), ("b", "audio/x/../a.bin")],
        [("a", "audio/..")],
        [("a", "audio/dir")],
    ],
    ids=["dup-name", "dup-path", "job-root", "existing-dir"],
)
def test_invalid_output_sets_publish_nothing(
    settings: Settings, db: sessionmaker[Session], rels: list[tuple[str, str]]
) -> None:
    jid = make_job(db)
    root = JobPaths(settings.data_dir, jid).root
    (root / "audio" / "dir").mkdir(parents=True)
    assert go(db, settings, jid, [Dup(S1, rels), Fake(S2)]) == JobStatus.FAILED
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type == "InternalError"
        assert s.scalars(select(Artifact)).all() == []
    assert not (root / "audio" / "a.bin").exists()


def test_move_aside_never_overwrites(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)
    root = JobPaths(settings.data_dir, jid).root
    dest = root / "audio" / "fixed.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"orphan")
    taken = root / "runs/INGESTING/1/quarantine/audio/fixed.bin"
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"earlier")
    assert go(db, settings, jid, [Fake(S1, b"mine", "audio/fixed.bin"), Fake(S2)]) == JobStatus.COMPLETED
    assert taken.read_bytes() == b"earlier"
    kept = [p.read_bytes() for p in taken.parent.iterdir()]
    assert sorted(kept) == [b"earlier", b"orphan"]


@pytest.mark.parametrize("mode", ["relative", "symlink"])
def test_data_dir_forms_work_for_move_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from dubber.config import get_settings
    from dubber.db.session import open_db

    if mode == "relative":
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DATA_DIR", "data")
    else:
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real)
        monkeypatch.setenv("DATA_DIR", str(tmp_path / "link" / "data"))
    get_settings.cache_clear()
    try:
        cfg = get_settings()
        assert cfg.data_dir.is_absolute()
        sf = open_db(cfg)
        jid = make_job(sf)
        root = JobPaths(cfg.data_dir, jid).root
        orphan = root / "audio" / "fixed.bin"
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"orphan")
        a = Fake(S1, b"old", "audio/fixed.bin")
        assert go(sf, cfg, jid, [a, Fake(S2)]) == JobStatus.COMPLETED
        assert (root / "runs/INGESTING/1/quarantine/audio/fixed.bin").read_bytes() == b"orphan"
        set_queued(sf, jid)
        a.state, a.content = {"v": 2}, b"new"
        assert go(sf, cfg, jid, [a, Fake(S2)]) == JobStatus.COMPLETED
        assert (root / "runs/INGESTING/2/superseded/audio/fixed.bin").read_bytes() == b"old"
        assert orphan.read_bytes() == b"new"
    finally:
        get_settings.cache_clear()


def retry_via_api(db: sessionmaker[Session], job_id: str) -> None:
    """What POST /api/jobs/{id}/retry does."""
    with db() as s:
        s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status.in_(["FAILED", "CANCELLED"]))
            .values(status="QUEUED", current_stage=None, progress=0.0, error_type=None, error_message=None)
        )
        s.commit()


def test_cancel_then_retry_mid_stage_stops_the_old_run(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)

    def cancel_and_retry(ctx: StageContext, n: int) -> None:
        cancel_via_api(db, jid)
        retry_via_api(db, jid)

    second = Fake(S2)
    assert go(db, settings, jid, [Fake(S1, behaviour=cancel_and_retry), second]) == JobStatus.QUEUED
    assert second.calls == 0
    with db() as s:
        job = s.get(Job, jid)
        assert job and (job.status, job.current_stage, job.progress) == ("QUEUED", None, 0.0)
    assert [r.status for r in runs(db, jid, S1)] == ["SUCCEEDED"]  # kept, so the retried run reuses it


def test_retry_mid_stage_stops_before_backoff(settings: Settings, db: sessionmaker[Session]) -> None:
    jid = make_job(db)

    def retry_then_fail(ctx: StageContext, n: int) -> None:
        cancel_via_api(db, jid)
        retry_via_api(db, jid)
        raise Retryable("temporary")

    a = Fake(S1, behaviour=retry_then_fail)
    sleeps: list[float] = []
    assert go(db, settings, jid, [a, Fake(S2)], sleeps) == JobStatus.QUEUED
    assert sleeps == [] and a.calls == 1


def test_attempt_taken_by_another_process_does_not_fail_the_job(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubber.engine.runner as runner_mod

    jid = make_job(db)
    now = utcnow()
    with db() as s:
        s.add(StageRun(job_id=jid, stage=S1.value, attempt=1, status="RUNNING", worker_id="w2",
                       started_at=now, heartbeat_at=now))  # fmt: skip
        s.commit()
    # both processes computed the same next attempt number; the other one inserted first
    monkeypatch.setattr(runner_mod, "_next_attempt", lambda s, job_id, stage: 1)
    a = Fake(S1)
    assert go(db, settings, jid, [a, Fake(S2)]) == JobStatus.RUNNING
    assert a.calls == 0
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.status == "RUNNING" and job.error_type is None
    ((r),) = runs(db, jid)
    assert (r.worker_id, r.status) == ("w2", "RUNNING")


def test_fresh_job_row_keeps_a_just_claimed_job_alive(settings: Settings, db: sessionmaker[Session]) -> None:
    """A retried job claimed a moment ago still has its old, long-dead StageRuns."""
    jid = make_job(db, JobStatus.RUNNING)  # updated_at = now (the claim)
    old = utcnow() - timedelta(seconds=settings.lease_timeout_s * 10)
    with db() as s:
        s.add(StageRun(job_id=jid, stage=S1.value, status="FAILED", started_at=old, heartbeat_at=old))
        s.commit()
        assert requeue_stale_jobs(s, settings, utcnow()) == []
        s.commit()
    with db() as s:
        assert s.get(Job, jid).status == "RUNNING"  # type: ignore[union-attr]


@pytest.mark.parametrize("race", ["cancelled", "reclaimed"])
def test_requeue_is_conditional(settings: Settings, db: sessionmaker[Session], race: str) -> None:
    """Between reading the stale job and requeueing it, the job is cancelled or claimed again."""
    jid = make_job(db, JobStatus.RUNNING)
    old = utcnow() - timedelta(seconds=settings.lease_timeout_s * 10)
    with db() as s:
        s.add(StageRun(job_id=jid, stage=S1.value, status="RUNNING", started_at=old, heartbeat_at=old))
        row = s.get(Job, jid)
        assert row
        row.updated_at = old
        s.commit()

    def interfere() -> None:
        with db() as other:
            if race == "cancelled":
                other.execute(update(Job).where(Job.id == jid).values(status="CANCELLED"))
            else:
                other.execute(update(Job).where(Job.id == jid).values(updated_at=utcnow()))
            other.commit()

    engine = db.kw["bind"]
    fired: list[str] = []

    def before(conn, cursor, statement, params, context, executemany):  # type: ignore[no-untyped-def]
        if statement.startswith("UPDATE jobs") and not fired:
            fired.append(statement)
            interfere()

    event.listen(engine, "before_cursor_execute", before)
    try:
        with db() as s:
            assert requeue_stale_jobs(s, settings, utcnow()) == []
            s.commit()
    finally:
        event.remove(engine, "before_cursor_execute", before)
    assert fired
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.status == ("CANCELLED" if race == "cancelled" else "RUNNING")
    assert runs(db, jid)[0].status == "RUNNING"  # untouched: the job was not requeued


@pytest.mark.parametrize("exc", [Fatal("nope"), Retryable("later"), RuntimeError("secret transcript text")])
def test_ec32_failed_attempt_removes_tmp_but_keeps_stderr_log(
    settings: Settings, db: sessionmaker[Session], exc: Exception
) -> None:
    def fail(ctx: StageContext, n: int) -> None:
        (ctx.tmp_dir / "partial.wav").write_bytes(b"x" * 1000)
        log = ctx.paths.attempt_dir(S1, ctx.attempt) / "stderr.log"
        log.write_text(f"tool output {n}\n")
        raise exc

    jid = make_job(db)
    assert go(db, settings, jid, [Fake(S1, behaviour=fail), Fake(S2)]) == JobStatus.FAILED
    paths = JobPaths(settings.data_dir, jid)
    attempts = [r.attempt for r in runs(db, jid, S1)]
    assert attempts == ([1, 2, 3] if isinstance(exc, Retryable) else [1])
    for n in attempts:
        assert not paths.tmp_dir(S1, n).exists()
        assert (paths.attempt_dir(S1, n) / "stderr.log").read_text().startswith(f"tool output {n}\n")


class _Own(Fake):
    def code_identity(self) -> str:
        return "x"


def test_stage_code_identity_hook_replaces_package_identity(
    settings: Settings, db: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    def hashes(stage_cls: type[Fake], ident: str) -> str:
        monkeypatch.setattr(hashing, "code_identity", lambda: ident)
        jid = make_job(db)
        assert go(db, settings, jid, [stage_cls(S1), stage_cls(S2)]) == JobStatus.COMPLETED
        h = runs(db, jid, S1)[0].input_hash
        assert h
        return h

    assert hashes(_Own, "pkg-a") == hashes(_Own, "pkg-b")
    assert hashes(Fake, "pkg-a") != hashes(Fake, "pkg-b")


# --- stage_input_hash and the after_success hook (Task 6) ------------------------------------------


@pytest.mark.parametrize("base", [Fake, _Own])
def test_stage_input_hash_matches_the_engine_hash(
    settings: Settings, db: sessionmaker[Session], base: type[Fake]
) -> None:
    from dubber.engine.runner import stage_input_hash

    seen: list[str] = []

    class _Probe(base):  # type: ignore[valid-type,misc]
        def run(self, ctx: StageContext) -> list[StageOutput]:
            seen.append(stage_input_hash(self, ctx))
            return super().run(ctx)

    probe = _Probe(S1)
    probe.state = {"edited": 1}
    jid = make_job(db)
    assert go(db, settings, jid, [probe, Fake(S2)]) == JobStatus.COMPLETED
    assert seen == [runs(db, jid, S1)[0].input_hash]


class _Hooked(Fake):
    """Records each after_success call with the status its StageRun had when the hook ran."""

    def __init__(self, stage: Stage, *, fail: bool = False, **kw: object) -> None:
        super().__init__(stage, **kw)  # type: ignore[arg-type]
        self.fail = fail
        self.hook_calls: list[tuple[str, str, str]] = []

    def after_success(
        self, sf: sessionmaker[Session], job_id: str, stage_run_id: str, settings: Settings
    ) -> None:
        with sf() as s:
            run = s.get(StageRun, stage_run_id)
            assert run is not None
            self.hook_calls.append((job_id, run.stage, run.status))
        if self.fail:
            raise RuntimeError("secret transcript text")


def test_after_success_runs_after_the_commit_and_after_reuse(
    settings: Settings, db: sessionmaker[Session]
) -> None:
    jid = make_job(db)
    hooked = _Hooked(S1)
    assert go(db, settings, jid, [hooked, Fake(S2)]) == JobStatus.COMPLETED
    assert hooked.hook_calls == [(jid, S1.value, "SUCCEEDED")]  # already committed when the hook ran
    set_queued(db, jid)
    assert go(db, settings, jid, [hooked, Fake(S2)]) == JobStatus.COMPLETED
    assert hooked.calls == 1
    assert hooked.hook_calls == [(jid, S1.value, "SUCCEEDED"), (jid, S1.value, "REUSED")]


def test_after_success_is_not_called_for_a_failed_stage(
    settings: Settings, db: sessionmaker[Session]
) -> None:
    def boom(ctx: StageContext, n: int) -> None:
        raise Fatal("nope")

    jid = make_job(db)
    hooked = _Hooked(S1, behaviour=boom)
    assert go(db, settings, jid, [hooked, Fake(S2)]) == JobStatus.FAILED
    assert hooked.hook_calls == []


def test_a_failing_after_success_hook_never_fails_the_job(
    settings: Settings, db: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    jid = make_job(db)
    hooked = _Hooked(S1, fail=True)
    assert go(db, settings, jid, [hooked, Fake(S2)]) == JobStatus.COMPLETED
    assert [r.status for r in runs(db, jid)] == ["SUCCEEDED", "SUCCEEDED"]
    with db() as s:
        job = s.get(Job, jid)
        assert job and job.error_type is None and job.error_message is None
    assert "RuntimeError" in caplog.text  # logged by type only
    assert "secret transcript text" not in caplog.text

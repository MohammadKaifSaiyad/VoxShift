"""Resource edge cases: the disk guard (SPEC 6.4, edge case 37). Free space is faked, never filled."""

import shutil
from collections import namedtuple
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from dubber.config import GIB, Settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun
from dubber.engine.base import StageContext
from dubber.ffmpeg import ProbeResult
from dubber.stages import Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.render import RenderStage
from dubber.storage import JobPaths
from ingest_helpers import extract, ingest, load, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video

_Usage = namedtuple("_Usage", "total used free")


def _fake_free(monkeypatch: pytest.MonkeyPatch, free: list[int]) -> list[Path]:
    """Patch shutil.disk_usage to report free[0] bytes; returns the paths it was asked about."""
    asked: list[Path] = []

    def usage(path: str | Path) -> _Usage:
        asked.append(Path(path))
        return _Usage(1000 * GIB, 1000 * GIB - free[0], free[0])

    monkeypatch.setattr(shutil, "disk_usage", usage)
    return asked


def _run(db: sessionmaker[Session], jid: str, stage: Stage) -> StageRun:
    with db() as s:
        r = s.scalars(
            select(StageRun)
            .where(StageRun.job_id == jid, StageRun.stage == stage.value)
            .order_by(StageRun.attempt.desc())
        ).first()
        assert r is not None
        return r


def test_ec37_disk_guard(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"))
    asked = _fake_free(monkeypatch, [3 * GIB])  # under the default 5 GB reserve
    assert ingest(db, settings, jid) == JobStatus.FAILED
    message = (
        "Not enough free disk space: this step needs about 0.0 GB plus the 5 GB reserve "
        "(DISK_RESERVE_GB); 3.0 GB is free."
    )
    job = load(db, jid)
    assert (job.error_type, job.error_message) == ("Fatal", message)
    r = _run(db, jid, Stage.INGESTING)
    assert (r.status, r.error_message) == ("FAILED", message)
    paths = JobPaths(settings.data_dir, jid)
    assert not paths.tmp_dir(Stage.INGESTING, 1).exists()  # failed before the stage started
    with db() as s:
        assert s.scalars(select(Artifact).where(Artifact.job_id == jid)).all() == []
    root = paths.root.resolve()
    assert asked and all(root.is_relative_to(p) for p in asked)  # the job dir's filesystem


def test_ec37_disk_guard_counts_the_stage_estimate(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = settings.model_copy(update={"disk_reserve_gb": 1})
    jid = upload_job(db, cfg, make_video(tmp_path / "v.mp4"))
    assert ingest(db, cfg, jid) == JobStatus.COMPLETED
    with _ctx(db, cfg, jid) as ctx:
        need = ExtractAudioStage().estimate_bytes(ctx)
    assert need > 0
    free = [GIB + need - 1]
    _fake_free(monkeypatch, free)
    with db() as s:
        s.get(Job, jid).status = JobStatus.QUEUED.value  # type: ignore[union-attr]
        s.commit()
    assert extract(db, cfg, jid) == JobStatus.FAILED
    assert _run(db, jid, Stage.INGESTING).status == "REUSED"  # reuse needs no space
    failed = _run(db, jid, Stage.EXTRACTING_AUDIO)
    assert failed.status == "FAILED" and (failed.error_message or "").startswith("Not enough free disk space")
    free[0] = GIB + need
    with db() as s:
        s.get(Job, jid).status = JobStatus.QUEUED.value  # type: ignore[union-attr]
        s.commit()
    assert extract(db, cfg, jid) == JobStatus.COMPLETED


@contextmanager
def _ctx(db: sessionmaker[Session], settings: Settings, jid: str) -> Iterator[StageContext]:
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None
        paths = JobPaths(settings.data_dir, jid)
        yield StageContext(s, job, paths, settings, 1, paths.root / "unused-tmp")


def _duration(db: sessionmaker[Session], settings: Settings, jid: str) -> float:
    with db() as s:
        probe = s.scalars(select(Artifact).where(Artifact.job_id == jid, Artifact.name == "probe")).one()
        rel = probe.path
    text = (JobPaths(settings.data_dir, jid).root / rel).read_text("utf-8")
    return ProbeResult.model_validate_json(text).duration_s


def test_stage_disk_estimates(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"))
    with _ctx(db, settings, jid) as ctx:
        assert IngestStage().estimate_bytes(ctx) == 0  # a hard link; URL size is unknown up front
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    seconds = _duration(db, settings, jid)
    with db() as s:
        source_size = s.scalars(
            select(Artifact.size).where(Artifact.job_id == jid, Artifact.name == "source")
        ).one()
    with _ctx(db, settings, jid) as ctx:
        # 48 kHz stereo f32 master + 16 kHz mono s16 + the possible quiet-audio s16 copy
        assert ExtractAudioStage().estimate_bytes(ctx) == int(seconds * (48000 * 2 * 4 + 16000 * 2 * 2))
        # copied video (at most the source) + a 192 kb/s AAC dub track
        assert RenderStage().estimate_bytes(ctx) == source_size + int(seconds * 192000 / 8)

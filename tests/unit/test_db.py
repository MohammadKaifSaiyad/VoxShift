from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from dubber.config import Settings
from dubber.db.models import Artifact, Base, DubStatus, Job, JobStatus, SkipReason, StageRunStatus
from dubber.db.session import make_engine, migrate, open_db
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker


def _job(**kw: object) -> Job:
    base: dict[str, object] = {
        "source_type": "upload",
        "original_filename": "a.mp4",
        "source_language": "tr",
        "target_language": "en",
        "idempotency_key": "k1",
        "config_snapshot": {},
    }
    base.update(kw)
    return Job(**base)


def test_migration_creates_all_tables(db: sessionmaker[Session]) -> None:
    names = set(inspect(db.kw["bind"]).get_table_names()) - {"alembic_version"}
    assert names == {
        "jobs", "stage_runs", "remote_batches", "remote_copies", "artifacts", "segments",
        "speaker_profiles", "speaker_overrides", "segment_overrides", "voices", "metrics",
    }  # fmt: skip


def test_wal_mode(db: sessionmaker[Session]) -> None:
    with db() as s:
        assert s.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert s.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert s.execute(text("PRAGMA busy_timeout")).scalar() == 5000


def test_status_enums_match_spec() -> None:
    assert [e.value for e in JobStatus] == ["QUEUED", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED"]
    assert [e.value for e in StageRunStatus] == [
        "PENDING", "RUNNING", "SUCCEEDED", "REUSED", "SKIPPED", "FAILED", "CANCELLED",
    ]  # fmt: skip
    assert [e.value for e in DubStatus] == ["PENDING", "TRANSLATED", "SYNTHESIZED", "PLACED", "KEPT_ORIGINAL"]
    assert [e.value for e in SkipReason] == [
        "hallucination", "low_confidence", "ignored_speaker", "singing", "foreign_language",
        "translation_failed", "tts_failed", "fit_terminal", "user_skip",
        "too_short",  # ruling S21, the slice runner's filter (SPEC list extension recorded in Q-55)
    ]  # fmt: skip


def test_idempotency_key_unique(db: sessionmaker[Session]) -> None:
    with db() as s:
        s.add(_job())
        s.commit()
        s.add(_job())
        with pytest.raises(IntegrityError):
            s.commit()


def test_artifact_name_unique_per_job(db: sessionmaker[Session]) -> None:
    with db() as s:
        j1, j2 = _job(idempotency_key="a"), _job(idempotency_key="b")
        s.add_all([j1, j2])
        s.commit()
        s.add(Artifact(job_id=j1.id, kind="source", name="x", path="p", sha256="h", size=1))
        s.add(Artifact(job_id=j2.id, kind="source", name="x", path="p", sha256="h", size=1))
        s.commit()
        s.add(Artifact(job_id=j1.id, kind="audio", name="x", path="p", sha256="h", size=1))
        with pytest.raises(IntegrityError):
            s.commit()


def test_defaults_and_cascade(db: sessionmaker[Session]) -> None:
    with db() as s:
        j = _job(metadata_json={"a": 1})
        s.add(j)
        s.commit()
        assert len(j.id) == 32 and j.status == JobStatus.QUEUED
        assert j.created_at.tzinfo is not None
        s.add(Artifact(job_id=j.id, kind="source", name="x", path="p", sha256="h", size=1))
        s.commit()
        s.delete(j)
        s.commit()
        assert s.query(Artifact).count() == 0


def test_job_updated_at_changes(db: sessionmaker[Session]) -> None:
    with db() as s:
        j = _job()
        s.add(j)
        s.commit()
        before = j.updated_at
        j.progress = 0.5
        s.commit()
        assert j.updated_at > before


def test_migrated_schema_matches_models(db: sessionmaker[Session]) -> None:
    with db.kw["bind"].connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True})
        assert compare_metadata(ctx, Base.metadata) == []


def test_open_db_creates_dir_and_is_idempotent(settings: Settings) -> None:
    open_db(settings)
    open_db(settings)
    assert (Path(settings.data_dir) / "voxshift.db").exists()
    engine = make_engine(Path(settings.data_dir) / "voxshift.db")
    migrate(engine)

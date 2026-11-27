"""Shared helpers for INGESTING tests: build a job from a media file and run the real engine."""

from pathlib import Path

from dubber.config import Settings
from dubber.db.models import Job, JobStatus
from dubber.engine.runner import run_job
from dubber.hashing import sha256_file
from dubber.jobs import JobRequest, create_job, staged_upload_path
from dubber.stages import Stage
from dubber.stages_impl.ingest import IngestStage
from dubber.storage import JobPaths
from sqlalchemy.orm import Session, sessionmaker


def upload_job(
    db: sessionmaker[Session], settings: Settings, media: Path, *, audio_stream_index: int | None = None
) -> str:
    staged = staged_upload_path(settings)
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(media.read_bytes())
    req = JobRequest(
        source_path=staged,
        original_filename=media.name,
        consent_confirmed=True,
        audio_stream_index=audio_stream_index,
    )
    with db() as s:
        job, _ = create_job(s, settings, req, source_sha256=sha256_file(staged))
        return job.id


def ingest(db: sessionmaker[Session], settings: Settings, job_id: str) -> JobStatus:
    return run_job(
        db,
        job_id,
        settings,
        worker_id="w1",
        stages={Stage.INGESTING: IngestStage()},
        pipeline=(Stage.INGESTING,),
        sleep=lambda _s: None,
    )


def load(db: sessionmaker[Session], job_id: str) -> Job:
    with db() as s:
        job = s.get(Job, job_id)
        assert job is not None
        s.expunge(job)
        return job


def extract(db: sessionmaker[Session], settings: Settings, job_id: str) -> JobStatus:
    from dubber.stages_impl.extract_audio import ExtractAudioStage

    return run_job(
        db,
        job_id,
        settings,
        worker_id="w1",
        stages={Stage.INGESTING: IngestStage(), Stage.EXTRACTING_AUDIO: ExtractAudioStage()},
        pipeline=(Stage.INGESTING, Stage.EXTRACTING_AUDIO),
        sleep=lambda _s: None,
    )


def artifact_path(db: sessionmaker[Session], settings: Settings, job_id: str, name: str) -> Path:
    from dubber.db.models import Artifact
    from sqlalchemy import select

    with db() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == name))
        assert art is not None, name
        rel = art.path
    return JobPaths(settings.data_dir, job_id).root / rel

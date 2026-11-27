"""ec05: a video without an audio stream fails INGESTING with a readable message."""

from pathlib import Path

from dubber.config import Settings
from dubber.db.models import JobStatus
from ingest_helpers import ingest, load, upload_job
from sqlalchemy.orm import Session, sessionmaker

from media import make_video


def test_ec05_no_audio_stream(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", audio="none"))
    assert ingest(db, settings, jid) == JobStatus.FAILED
    job = load(db, jid)
    assert job.error_message == "The video has no audio stream."

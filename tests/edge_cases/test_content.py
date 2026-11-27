"""ec50: audio track selection."""

from pathlib import Path

from dubber.config import Settings
from dubber.db.models import JobStatus
from dubber.ffmpeg import probe
from dubber.stages_impl.ingest import select_audio_track
from ingest_helpers import ingest, load, upload_job
from sqlalchemy.orm import Session, sessionmaker

from media import make_video


def test_ec50_track_selection(settings: Settings, tmp_path: Path) -> None:
    pr = probe(make_video(tmp_path / "v.mkv", tracks=[("eng", True), ("tur", False)]), settings)
    tur = [s.index for s in pr.streams if s.language == "tur"][0]
    assert select_audio_track(pr, "tr", None) == (tur, "language")
    other = [s.index for s in pr.streams if s.language == "eng"][0]
    assert select_audio_track(pr, "tr", other) == (other, "override")
    pr2 = probe(make_video(tmp_path / "w.mkv", tracks=[("fra", False), ("deu", True)]), settings)
    deu = [s.index for s in pr2.streams if s.language == "deu"][0]
    assert select_audio_track(pr2, "tr", None) == (deu, "default")
    pr3 = probe(make_video(tmp_path / "x.mkv", tracks=[("fra", False), ("deu", False)]), settings)
    first = [s.index for s in pr3.streams if s.codec_type == "audio"][0]
    assert select_audio_track(pr3, "tr", None) == (first, "first")


def test_invalid_override_fails(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"), audio_stream_index=9)
    assert ingest(db, settings, jid) == JobStatus.FAILED
    assert load(db, jid).error_message == "Audio stream 9 does not exist in this video."


def test_stage_records_selection(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    media = make_video(tmp_path / "v.mkv", tracks=[("eng", True), ("tur", False)])
    jid = upload_job(db, settings, media)
    assert ingest(db, settings, jid) == JobStatus.COMPLETED
    job = load(db, jid)
    assert job.audio_stream_index is not None
    assert job.metadata_json["audio_track_reason"] == "language"
    assert "upload_path" in job.metadata_json

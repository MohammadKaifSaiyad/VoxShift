"""ec05 no audio stream; ec06 quiet audio; extracted audio formats."""

from pathlib import Path

from dubber.config import Settings
from dubber.db.models import Artifact, JobStatus, Metric
from dubber.ffmpeg import probe
from ingest_helpers import artifact_path, extract, ingest, load, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video


def test_ec05_no_audio_stream(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", audio="none"))
    assert ingest(db, settings, jid) == JobStatus.FAILED
    job = load(db, jid)
    assert job.error_message == "The video has no audio stream."


def _warnings(db: sessionmaker[Session], jid: str) -> list[object]:
    return list(load(db, jid).warnings)


def _extract_names(db: sessionmaker[Session], jid: str) -> set[str]:
    with db() as s:
        return set(s.scalars(select(Artifact.name).where(Artifact.job_id == jid)))


def test_ec06_quiet_audio(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    quiet = upload_job(db, settings, make_video(tmp_path / "q.mp4", volume_db=-55.0))
    assert extract(db, settings, quiet) == JobStatus.COMPLETED
    assert "source_16k_mono_asr" in _extract_names(db, quiet)
    assert "quiet_audio" in _warnings(db, quiet)
    assert artifact_path(db, settings, quiet, "source_16k_mono_asr").is_file()
    with db() as s:
        m = s.scalar(select(Metric).where(Metric.job_id == quiet, Metric.name == "source_lufs"))
        assert m is not None and m.unit == "LUFS" and m.value < settings.quiet_lufs

    loud = upload_job(db, settings, make_video(tmp_path / "l.mp4", volume_db=-20.0))
    assert extract(db, settings, loud) == JobStatus.COMPLETED
    assert "source_16k_mono_asr" not in _extract_names(db, loud)
    assert "quiet_audio" not in _warnings(db, loud)


def test_output_formats(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", audio="5.1"))
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    full = probe(artifact_path(db, settings, jid, "source_48k"), settings).streams[0]
    assert (full.codec_name, full.channels, full.sample_rate) == ("pcm_f32le", 2, 48000)
    mono = probe(artifact_path(db, settings, jid, "source_16k_mono"), settings).streams[0]
    assert (mono.codec_name, mono.channels, mono.sample_rate) == ("pcm_s16le", 1, 16000)
    assert "source_16k_mono_asr" not in _extract_names(db, jid)


def test_stereo_source_has_zero_offset(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", audio="stereo"))
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    assert load(db, jid).audio_offset_s == 0.0

"""RENDERING_VIDEO pass-through: stream-copied video, processed dub-slot track, original track."""

from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.db.models import Artifact, JobStatus
from dubber.engine.runner import run_job
from dubber.ffmpeg import ProbeResult, StreamInfo, probe
from dubber.stages import PIPELINE_PHASE1, Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.render import (
    RenderStage,
    choose_container,
    dub_track_offset,
    original_audio_args,
)
from ingest_helpers import artifact_path, load, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video


def render(db: sessionmaker[Session], settings: Settings, job_id: str) -> JobStatus:
    return run_job(
        db,
        job_id,
        settings,
        worker_id="w1",
        stages={
            Stage.INGESTING: IngestStage(),
            Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
            Stage.RENDERING_VIDEO: RenderStage(),
        },
        pipeline=PIPELINE_PHASE1,
        sleep=lambda _s: None,
    )


def _stream(index: int, kind: str, codec: str, start: float) -> StreamInfo:
    return StreamInfo(index=index, codec_type=kind, codec_name=codec, start_time=start)


def test_passthrough_has_copied_video_and_two_audio_tracks(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4"))
    assert render(db, settings, jid) == JobStatus.COMPLETED
    out = artifact_path(db, settings, jid, "dubbed")
    assert out.suffix == ".mp4"
    with db() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == jid, Artifact.name == "dubbed"))
        assert art is not None
        assert art.kind == "video_mp4"
        assert art.downloadable
    src = probe(artifact_path(db, settings, jid, "source"), settings)
    pr = probe(out, settings)
    videos = [s for s in pr.streams if s.codec_type == "video"]
    audios = [s for s in pr.streams if s.codec_type == "audio"]
    assert len(videos) == 1
    assert videos[0].codec_name == next(s.codec_name for s in src.streams if s.codec_type == "video")
    assert len(audios) == 2
    assert [a.default for a in audios] == [True, False]
    assert [a.language for a in audios] == ["eng", "tur"]
    assert audios[0].codec_name == "aac"
    import json
    import subprocess

    tags = json.loads(
        subprocess.run(
            [settings.ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )  # fmt: skip
    a_streams = [s for s in tags["streams"] if s["codec_type"] == "audio"]
    # MP4 has no track-title atom; FFmpeg stores the label as the handler name.
    assert a_streams[0]["tags"]["handler_name"] == "Pass-through (not dubbed)"
    assert a_streams[1]["tags"]["handler_name"] == "Original"
    assert tags["format"]["tags"]["comment"] == "Pass-through (Phase 1, not dubbed)"
    v_dur = float(next(s for s in tags["streams"] if s["codec_type"] == "video")["duration"])
    for a in a_streams:
        assert abs(float(a["duration"]) - v_dur) < 0.5


def test_vp8_source_renders_mkv(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mkv", vcodec="libvpx"))
    assert render(db, settings, jid) == JobStatus.COMPLETED
    out = artifact_path(db, settings, jid, "dubbed")
    assert out.suffix == ".mkv"
    with db() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == jid, Artifact.name == "dubbed"))
        assert art is not None and art.kind == "video_mkv"
    pr = probe(out, settings)
    assert len([s for s in pr.streams if s.codec_type == "audio"]) == 2
    assert [s for s in pr.streams if s.codec_type == "video"][0].codec_name == "vp8"
    assert load(db, jid).status == JobStatus.COMPLETED


def test_audio_offset_alignment_survives(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    """Source audio starts ~0.5 s after the first frame. The dub slot is already padded to the video
    clock, so it starts with the video and its sound begins where the original track's does."""
    import re
    import subprocess

    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", audio_offset_s=0.5))
    assert render(db, settings, jid) == JobStatus.COMPLETED
    out = artifact_path(db, settings, jid, "dubbed")
    pr = probe(out, settings)
    video = next(s for s in pr.streams if s.codec_type == "video")
    a0, a1 = [s for s in pr.streams if s.codec_type == "audio"]
    assert a0.start_time == pytest.approx(video.start_time, abs=0.05)
    assert a1.start_time == pytest.approx(0.5, abs=0.05)
    proc = subprocess.run(
        [settings.ffmpeg_bin, "-nostdin", "-i", str(out), "-map", "0:a:0",
         "-af", "silencedetect=noise=-50dB:d=0.1", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", proc.stderr)]
    assert ends
    assert ends[0] == pytest.approx(a1.start_time, abs=0.05)


def test_choose_container(settings: Settings) -> None:
    assert choose_container("h264", settings) == "mp4"
    assert choose_container("hevc", settings) == "mp4"
    assert choose_container("vp8", settings) == "mkv"


def test_dub_track_offset() -> None:
    # audio starts earlier than video: input 0 is shifted by F; dub slot must start at V - F
    pr = ProbeResult(
        format_name="x",
        duration_s=1,
        streams=[_stream(0, "video", "h264", 0.5), _stream(1, "audio", "aac", 0.0)],
    )
    assert dub_track_offset(pr) == pytest.approx(0.5)
    pr2 = ProbeResult(
        format_name="x",
        duration_s=1,
        streams=[_stream(0, "video", "h264", 0.0), _stream(1, "audio", "aac", 0.5)],
    )
    assert dub_track_offset(pr2) == 0.0
    pr3 = ProbeResult(format_name="x", duration_s=1, streams=[_stream(1, "audio", "aac", 0.5)])
    assert dub_track_offset(pr3) == 0.0


def test_original_audio_args() -> None:
    assert original_audio_args("aac", "mp4") == ["-c:a:1", "copy"]
    assert original_audio_args("vorbis", "mp4") == ["-c:a:1", "aac", "-b:a:1", "192k"]
    assert original_audio_args("vorbis", "mkv") == ["-c:a:1", "copy"]

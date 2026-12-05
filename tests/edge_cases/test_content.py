"""ec49 start offset, ec50 track selection and 5.1 downmix."""

import struct
import subprocess
from pathlib import Path

import pytest
from dubber.config import Settings
from dubber.db.models import JobStatus
from dubber.ffmpeg import probe
from dubber.stages_impl.extract_audio import downmix_filter, offset_filter
from dubber.stages_impl.ingest import select_audio_track
from ingest_helpers import artifact_path, extract, ingest, load, upload_job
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


def _channel_rms_db(path: Path, settings: Settings) -> list[float]:
    """Per-channel RMS (dBFS) via FFmpeg astats, parsed from stderr (-inf for digital silence)."""
    proc = subprocess.run(
        [settings.ffmpeg_bin, "-hide_banner", "-nostdin", "-i", str(path), "-vn",
         "-af", "astats=metadata=0:reset=0", "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    out: list[float] = []
    in_channel = False
    for line in proc.stderr.splitlines():
        if "] Channel:" in line:
            in_channel = True
        elif "] Overall" in line:
            in_channel = False
        elif in_channel and "RMS level dB:" in line:
            out.append(float(line.split(":")[1]))
    return out


def test_ec49_audio_start_offset(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    media = make_video(tmp_path / "v.mp4", audio_offset_s=0.5)
    jid = upload_job(db, settings, media)
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    assert load(db, jid).audio_offset_s == pytest.approx(0.5, abs=0.03)
    wav = artifact_path(db, settings, jid, "source_48k")
    assert probe(wav, settings).duration_s == pytest.approx(probe(media, settings).duration_s, abs=0.05)
    # the tone starts at 0.5 s: before 0.4 s is padding silence, after 0.55 s it is audible
    raw = subprocess.run(
        [settings.ffmpeg_bin, "-nostdin", "-v", "error", "-i", str(wav), "-t", "0.7", "-ac", "1",
         "-f", "s16le", "-"],
        capture_output=True, timeout=60,
    ).stdout  # fmt: skip
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    assert max(abs(x) for x in samples[: int(0.4 * 48000)]) == 0
    assert max(abs(x) for x in samples[int(0.55 * 48000) :]) > 1000


def test_ec50_downmix_51_itu(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    ref_media = make_video(tmp_path / "ref.mp4", audio="stereo", volume_db=-10.0)
    ref = _channel_rms_db(ref_media, settings)[0]
    fc = make_video(tmp_path / "fc.mkv", audio="5.1", tone_channel="FC", volume_db=-10.0)
    jid = upload_job(db, settings, fc)
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    assert load(db, jid).metadata_json["source_channel_layout"] == "5.1"
    left, right = _channel_rms_db(artifact_path(db, settings, jid, "source_48k"), settings)
    assert ref - left == pytest.approx(3.0, abs=0.5)
    assert ref - right == pytest.approx(3.0, abs=0.5)

    lfe = make_video(tmp_path / "lfe.mkv", audio="5.1", tone_channel="LFE", volume_db=-10.0)
    jid2 = upload_job(db, settings, lfe)
    assert extract(db, settings, jid2) == JobStatus.COMPLETED
    levels = _channel_rms_db(artifact_path(db, settings, jid2, "source_48k"), settings)
    assert len(levels) == 2 and all(lv < -60 for lv in levels)


def test_offset_filter() -> None:
    assert offset_filter(0.0) is None
    assert offset_filter(0.0004) is None
    assert offset_filter(0.5) == "adelay=500:all=1"
    assert offset_filter(-0.25) == "atrim=start=0.25,asetpts=PTS-STARTPTS"


def test_downmix_filter() -> None:
    assert downmix_filter("stereo", 2) is None
    assert downmix_filter(None, 1) is None
    back = "pan=stereo|FL=FL+0.7071*FC+0.7071*BL|FR=FR+0.7071*FC+0.7071*BR"
    side = "pan=stereo|FL=FL+0.7071*FC+0.7071*SL|FR=FR+0.7071*FC+0.7071*SR"
    assert downmix_filter("5.1", 6) == back  # byte-identical to the original 5.1 strings
    assert downmix_filter("5.1(side)", 6) == side
    assert downmix_filter(None, 6) == back  # assumed_5_1_layout
    assert downmix_filter("7.1", 8) == (
        "pan=stereo|FL=FL+0.7071*FC+0.7071*BL+0.7071*SL|FR=FR+0.7071*FC+0.7071*BR+0.7071*SR"
    )
    assert downmix_filter("7.1(wide)", 8) == (
        "pan=stereo|FL=FL+0.7071*FC+0.7071*BL+0.7071*FLC|FR=FR+0.7071*FC+0.7071*BR+0.7071*FRC"
    )
    assert downmix_filter("quad", 4) == "pan=stereo|FL=FL+0.7071*BL|FR=FR+0.7071*BR"
    assert downmix_filter("2.1", 3) == "pan=stereo|FL=FL|FR=FR"  # LFE dropped
    assert downmix_filter("3.0", 3) == "pan=stereo|FL=FL+0.7071*FC|FR=FR+0.7071*FC"
    assert downmix_filter("4.0", 4) == "pan=stereo|FL=FL+0.7071*FC+0.5*BC|FR=FR+0.7071*FC+0.5*BC"
    assert downmix_filter("5.0", 5) == "pan=stereo|FL=FL+0.7071*FC+0.7071*BL|FR=FR+0.7071*FC+0.7071*BR"
    assert downmix_filter("5.0(side)", 5) == side
    assert downmix_filter("6.1", 7) == (
        "pan=stereo|FL=FL+0.7071*FC+0.5*BC+0.7071*SL|FR=FR+0.7071*FC+0.5*BC+0.7071*SR"
    )
    # FFmpeg's description of a non-standard layout
    assert downmix_filter("4 channels (FL+FR+LFE+BC)", 4) == "pan=stereo|FL=FL+0.5*BC|FR=FR+0.5*BC"


@pytest.mark.parametrize(
    ("layout", "channels"),
    [(None, 4), (None, 8), ("ambisonic 1", 4), ("7.1", 6), ("4 channels (FL+FR+USR7+BC)", 4), ("4.0", 5)],
)
def test_downmix_filter_unknown_layout_falls_back(layout: str | None, channels: int) -> None:
    assert downmix_filter(layout, channels) is None  # the stage then relies on -ac 2 and warns


def test_ec50_downmix_71_itu(settings: Settings, db: sessionmaker[Session], tmp_path: Path) -> None:
    ref = _channel_rms_db(make_video(tmp_path / "ref.mp4", audio="stereo", volume_db=-10.0), settings)[0]
    fc = make_video(tmp_path / "fc.mkv", audio="7.1", tone_channel="FC", volume_db=-10.0)
    jid = upload_job(db, settings, fc)
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    job = load(db, jid)
    assert job.metadata_json["source_channel_layout"] == "7.1" and "downmix_fallback" not in job.warnings
    left, right = _channel_rms_db(artifact_path(db, settings, jid, "source_48k"), settings)
    assert ref - left == pytest.approx(3.0, abs=0.5)
    assert ref - right == pytest.approx(3.0, abs=0.5)


def test_ec50_downmix_quad_surround_stays_on_its_side(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    ref = _channel_rms_db(make_video(tmp_path / "ref.mp4", audio="stereo", volume_db=-10.0), settings)[0]
    bl = make_video(tmp_path / "bl.mkv", audio="quad", tone_channel="BL", volume_db=-10.0)
    jid = upload_job(db, settings, bl)
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    assert load(db, jid).metadata_json["source_channel_layout"] == "quad"
    left, right = _channel_rms_db(artifact_path(db, settings, jid, "source_48k"), settings)
    assert ref - left == pytest.approx(3.0, abs=0.5)
    assert right < -60


def test_ec50_unknown_layout_falls_back_with_warning(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    media = make_video(tmp_path / "u.mkv", audio="7.1-unlabelled", tone_channel="FL", volume_db=-10.0)
    jid = upload_job(db, settings, media)
    assert extract(db, settings, jid) == JobStatus.COMPLETED
    job = load(db, jid)
    assert job.metadata_json["source_channel_layout"] is None
    assert "downmix_fallback" in job.warnings and "assumed_5_1_layout" not in job.warnings
    levels = _channel_rms_db(artifact_path(db, settings, jid, "source_48k"), settings)
    assert len(levels) == 2 and levels[0] > -40  # FFmpeg's own -ac 2 downmix kept the tone

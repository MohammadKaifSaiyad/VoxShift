import ast
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from dubber import remote_doctor
from dubber.config import Settings
from dubber.doctor import run_doctor
from dubber.errors import DubberError, Fatal, LicenseBlockedError, NeedsSmallerConfig, Retryable
from dubber.ffmpeg import FFmpegError, integrated_lufs, probe, run_ffmpeg
from dubber.url_ingest import ytdlp_version_age_days

from media import make_video

FAKE = Path(__file__).parent.parent / "mocks" / "fake_ytdlp.py"


def test_error_hierarchy() -> None:
    err = LicenseBlockedError("blocked")
    assert isinstance(err, Fatal) and isinstance(err, DubberError)
    assert str(err) == err.user_message == "blocked"
    assert issubclass(Retryable, DubberError) and issubclass(NeedsSmallerConfig, DubberError)


def test_probe_reads_streams(settings: Settings, tmp_path: Path) -> None:
    res = probe(make_video(tmp_path / "a.mp4"), settings)
    kinds = {s.codec_type: s for s in res.streams}
    assert len(res.streams) == 2
    assert kinds["video"].codec_name == "h264"
    assert kinds["audio"].codec_name == "aac"
    assert kinds["audio"].channels == 2 and kinds["audio"].channel_layout == "stereo"
    assert kinds["audio"].language == "tur" and kinds["audio"].default is True
    assert abs(res.duration_s - 4.0) < 0.1


def test_probe_failure_is_readable(settings: Settings, tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(FFmpegError) as exc:
        probe(bad, settings)
    assert "Invalid data" not in exc.value.user_message


def test_make_video_tracks_offset_and_layout(settings: Settings, tmp_path: Path) -> None:
    res = probe(
        make_video(
            tmp_path / "m.mkv", tracks=[("tur", False), ("eng", True)], audio="5.1", audio_offset_s=0.5
        ),
        settings,
    )
    audio = [s for s in res.streams if s.codec_type == "audio"]
    assert [(a.language, a.default) for a in audio] == [("tur", False), ("eng", True)]
    assert all(a.channels == 6 and a.channel_layout == "5.1" for a in audio)
    video = next(s for s in res.streams if s.codec_type == "video")
    assert audio[0].start_time - video.start_time >= 0.4


def test_make_video_vp8_mkv_and_no_audio(settings: Settings, tmp_path: Path) -> None:
    res = probe(make_video(tmp_path / "v.mkv", vcodec="libvpx", audio="none"), settings)
    assert [s.codec_name for s in res.streams] == ["vp8"]


def test_integrated_lufs_tone_and_channel(settings: Settings, tmp_path: Path) -> None:
    loud = integrated_lufs(make_video(tmp_path / "l.mp4", volume_db=-10.0), settings)
    quiet = integrated_lufs(make_video(tmp_path / "q.mp4", volume_db=-30.0), settings)
    assert loud - quiet == pytest.approx(20.0, abs=1.5)
    fc = integrated_lufs(make_video(tmp_path / "f.mp4", audio="5.1", tone_channel="FC"), settings)
    assert fc > -60.0
    # BS.1770 excludes LFE, so an LFE-only tone measures as silence.
    lfe = integrated_lufs(make_video(tmp_path / "g.mp4", audio="5.1", tone_channel="LFE"), settings)
    assert lfe == float("-inf")
    silent = make_video(tmp_path / "z.mp4", volume_db=-200.0)
    assert integrated_lufs(silent, settings) == float("-inf")


def test_ffmpeg_error_is_readable_and_logs_stderr(settings: Settings, tmp_path: Path) -> None:
    log = tmp_path / "logs" / "stderr.log"
    missing = tmp_path / "no_such_input.mp4"
    with pytest.raises(FFmpegError) as exc:
        run_ffmpeg(["-i", str(missing), str(tmp_path / "out.mp4")], settings, log)
    assert log.read_text().strip()
    assert "no_such_input" in log.read_text()
    assert "no_such_input" not in exc.value.user_message
    assert str(log) in exc.value.user_message
    assert isinstance(exc.value, Fatal)


def test_run_ffmpeg_success_writes_file(settings: Settings, tmp_path: Path) -> None:
    src = make_video(tmp_path / "s.mp4")
    out = tmp_path / "o.wav"
    run_ffmpeg(["-i", str(src), "-vn", str(out)], settings, tmp_path / "e.log")
    assert out.stat().st_size > 0


def test_run_ffmpeg_appends_every_run_to_the_stage_log(settings: Settings, tmp_path: Path) -> None:
    """A stage runs FFmpeg several times against one stderr.log; an earlier run's output must survive."""
    log = tmp_path / "stderr.log"
    for name in ("first_missing.mp4", "second_missing.mp4"):
        with pytest.raises(FFmpegError):
            run_ffmpeg(["-i", str(tmp_path / name), str(tmp_path / "out.wav")], settings, log)
    text = log.read_text(errors="replace")
    assert "first_missing" in text and "second_missing" in text


def test_probe_tolerates_output_that_is_not_utf8(settings: Settings, tmp_path: Path) -> None:
    """Tags in old files are often Latin-1; one bad byte must not crash ingest."""
    payload = (
        b'{"format": {"format_name": "mov,mp4", "duration": "4.0", "tags": {"title": "Kud\xfcs"}},'
        b' "streams": [{"index": 0, "codec_type": "audio", "codec_name": "aac",'
        b' "tags": {"language": "tur", "title": "B\xf6l\xfcm \xff"}}]}'
    )
    fake = tmp_path / "ffprobe"
    fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.buffer.write({payload!r})\n")
    fake.chmod(0o755)
    res = probe(tmp_path / "any.mp4", settings.model_copy(update={"ffprobe_bin": str(fake)}))
    assert res.format_name == "mov,mp4" and res.duration_s == 4.0
    assert [(s.codec_type, s.language) for s in res.streams] == [("audio", "tur")]


def test_integrated_lufs_tolerates_stderr_that_is_not_utf8(settings: Settings, tmp_path: Path) -> None:
    """FFmpeg echoes the input's metadata tags on stderr before the ebur128 summary."""
    stderr = b"Input #0, mov,mp4:\n  Metadata:\n    title : Kud\xfcs \xff\n  Summary:\n    I:  -23.0 LUFS\n"
    fake = tmp_path / "ffmpeg"
    fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.buffer.write({stderr!r})\n")
    fake.chmod(0o755)
    cfg = settings.model_copy(update={"ffmpeg_bin": str(fake)})
    assert integrated_lufs(tmp_path / "any.wav", cfg) == -23.0


def test_doctor_all_green_with_real_tools(settings: Settings) -> None:
    checks = {c.name: c for c in run_doctor(settings)}
    for name in ("ffmpeg", "ffprobe", "aac encoder", "data dir writable", "free disk", "database migrated"):
        assert checks[name].ok and checks[name].required, name
    assert "yt-dlp" in checks and not checks["yt-dlp"].required
    assert "deno" in checks and not checks["deno"].required


def test_doctor_flags_stale_ytdlp(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_YTDLP_VERSION", "2025.10.14")
    s = settings.model_copy(update={"ytdlp_command": [sys.executable, str(FAKE)]})
    check = next(c for c in run_doctor(s) if c.name == "yt-dlp")
    assert check.ok is False and check.required is False
    assert "older than 60 days" in check.detail


def test_doctor_fresh_and_missing_ytdlp(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_YTDLP_VERSION", date.today().strftime("%Y.%m.%d"))
    s = settings.model_copy(update={"ytdlp_command": [sys.executable, str(FAKE)]})
    assert next(c for c in run_doctor(s) if c.name == "yt-dlp").ok is True
    gone = settings.model_copy(update={"ytdlp_command": ["/nonexistent/yt-dlp"]})
    check = next(c for c in run_doctor(gone) if c.name == "yt-dlp")
    assert check.ok is False and check.required is False


def test_ytdlp_version_age_days(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    s = settings.model_copy(update={"ytdlp_command": [sys.executable, str(FAKE)]})
    monkeypatch.setenv("FAKE_YTDLP_VERSION", "2026.11.20")
    assert ytdlp_version_age_days(s, today=date(2026, 11, 27)) == ("2026.11.20", 7)
    monkeypatch.setenv("FAKE_YTDLP_VERSION", "garbage")
    assert ytdlp_version_age_days(s) is None


def test_fake_ytdlp_logs_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_YTDLP_LOG", str(log))
    monkeypatch.setenv("FAKE_YTDLP_SOURCE", str(make_video(tmp_path / "src.mp4")))
    out = subprocess.run(
        [sys.executable, str(FAKE), "-o", str(tmp_path / "d" / "%(id)s.%(ext)s"), "--print", "x", "u"],
        capture_output=True, text=True, env=os.environ.copy(), check=True,
    )  # fmt: skip
    assert out.stdout.strip().endswith("fakeid.mp4") and (tmp_path / "d" / "fakeid.mp4").exists()
    assert json.loads(log.read_text().splitlines()[0])[0] == "-o"
    monkeypatch.setenv("FAKE_YTDLP_MODE", "private")
    bad = subprocess.run([sys.executable, str(FAKE), "u"], capture_output=True, text=True)
    assert bad.returncode == 1 and "Private video" in bad.stderr


def test_remote_preflight_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(remote_doctor.subprocess, "run", fake_run)
    monkeypatch.setattr(remote_doctor.shutil, "disk_usage", lambda _p: (10, 5, 5))
    out = remote_doctor.remote_preflight()
    assert {"python", "gpus", "free_bytes", "cuda_visible_devices"} <= set(out)
    assert out["gpus"] == []
    assert "/tmp" in out["free_bytes"]  # type: ignore[operator]


def test_remote_doctor_is_stdlib_only() -> None:
    tree = ast.parse(Path(remote_doctor.__file__).read_text())
    imported = {
        (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert imported <= set(sys.stdlib_module_names)
    code = f"import runpy; runpy.run_path({remote_doctor.__file__!r}, run_name='__main__')"
    out = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    assert "python" in json.loads(out.stdout)

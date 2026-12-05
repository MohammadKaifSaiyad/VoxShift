import pytest
from dubber.config import Settings
from dubber.doctor import run_doctor
from dubber.errors import Fatal
from dubber.ffmpeg import require_ffmpeg


def test_ec42_ffmpeg_missing(settings: Settings) -> None:
    s = settings.model_copy(update={"ffmpeg_bin": "/nonexistent/ffmpeg"})
    check = next(c for c in run_doctor(s) if c.name == "ffmpeg")
    assert check.ok is False and check.required is True
    with pytest.raises(Fatal, match="FFmpeg"):
        require_ffmpeg(s)

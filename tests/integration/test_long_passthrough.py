"""Phase 1 acceptance on the owner's real 5-minute clip (git-ignored, stays local)."""

import json
import subprocess
from pathlib import Path

import pytest
from dubber.cli import main
from dubber.config import Settings
from dubber.ffmpeg import probe

CLIP = Path(__file__).resolve().parents[2] / "media" / "o1b-cTUM_ig_5m.mp4"

pytestmark = pytest.mark.long


@pytest.mark.skipif(not CLIP.exists(), reason="media/o1b-cTUM_ig_5m.mp4 is absent")
def test_passthrough_on_5_minute_clip(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "--input", str(CLIP), "--confirm-consent"])
    out = capsys.readouterr().out
    assert code == 0
    output = Path(out.strip().splitlines()[-1])
    assert output.is_absolute() and output.exists()

    source = probe(CLIP, settings)
    result = probe(output, settings)
    videos = [s for s in result.streams if s.codec_type == "video"]
    audios = [s for s in result.streams if s.codec_type == "audio"]
    assert videos and videos[0].codec_name == "h264"
    assert abs(result.duration_s - source.duration_s) <= 0.1
    assert len(audios) == 2
    assert audios[0].default is True and audios[0].language == "eng"
    assert audios[1].language == "tur"

    # Per-stream durations are not in StreamInfo; measure them with ffprobe directly.
    def stream_durations(path: Path) -> dict[int, float]:
        raw = subprocess.run(
            [settings.ffprobe_bin, "-v", "error", "-print_format", "json", "-show_streams", str(path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {s["index"]: float(s.get("duration") or 0) for s in json.loads(raw)["streams"]}

    durs = stream_durations(output)
    video_d = durs[videos[0].index]
    for a in audios:
        assert abs(durs[a.index] - video_d) <= 0.5

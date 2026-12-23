"""Slice acceptance on the owner's real 5-minute clip with the fake Kaggle (git-ignored clip, stays local)."""

import json
import subprocess
from pathlib import Path

import pytest
from dubber.cli import main
from dubber.config import Settings
from dubber.ffmpeg import probe

CLIP = Path(__file__).resolve().parents[2] / "media" / "o1b-cTUM_ig_5m.mp4"

pytestmark = [pytest.mark.long, pytest.mark.slice]


@pytest.mark.skipif(not CLIP.exists(), reason="media/o1b-cTUM_ig_5m.mp4 is absent")
def test_slice_on_5_minute_clip_with_fake_kaggle(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = tmp_path / "fake"
    fake.mkdir()
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(fake))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", "tests.slice_fixtures:make_slice_result")
    monkeypatch.setenv("KAGGLE_USERNAME", "tester")
    monkeypatch.setenv("KAGGLE_POLL_S", "0.01")
    for var in ("FAKE_KAGGLE_MODE", "FAKE_KAGGLE_USER", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    assert settings.pipeline == "slice"

    code = main(["run", "--input", str(CLIP), "--confirm-consent"])
    out = capsys.readouterr()
    assert code == 0, out.err
    output = Path(out.out.strip().splitlines()[-1])
    assert output.is_absolute() and output.exists()

    source = probe(CLIP, settings)
    result = probe(output, settings)
    assert abs(result.duration_s - source.duration_s) <= 0.1
    raw = subprocess.run(
        [settings.ffprobe_bin, "-v", "error", "-show_streams", "-of", "json", str(output)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    audios = [s for s in json.loads(raw)["streams"] if s["codec_type"] == "audio"]
    assert len(audios) == 2
    assert audios[0]["tags"]["handler_name"] == "English (rough dub)"
    assert audios[0]["disposition"]["default"] == 1 and audios[1]["disposition"]["default"] == 0
    assert audios[0]["sample_rate"] == "48000"
    assert audios[0]["tags"]["language"] == "eng" and audios[1]["tags"]["language"] == "tur"
    calls = [json.loads(ln) for ln in (fake / "calls.jsonl").read_text().splitlines()]
    assert sum(1 for c in calls if c[:2] == ["kernels", "push"]) == 1

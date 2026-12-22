from pathlib import Path

import pytest
from dubber.config import Settings, get_settings
from dubber.stages import PIPELINE_PHASE1, PIPELINE_SLICE, STAGE_WEIGHTS, Stage, active_pipeline


def test_stage_names_and_order() -> None:
    assert [s.value for s in Stage] == [
        "INGESTING", "EXTRACTING_AUDIO", "SEPARATING_AUDIO", "DETECTING_SPEECH", "TRANSCRIBING",
        "ALIGNING_WORDS", "DIARIZING", "BUILDING_SEGMENTS", "BUILDING_SPEAKER_PROFILES", "CAST_REVIEW",
        "EXTRACTING_REFERENCES", "AUDITIONING_VOICES", "REGISTERING_VOICES", "TRANSLATING",
        "TRANSLATION_REVIEW", "GENERATING_TTS", "FIT_AND_PLACE", "MIXING_AUDIO", "RENDERING_VIDEO",
        "VALIDATING",
    ]  # fmt: skip
    assert PIPELINE_PHASE1 == (Stage.INGESTING, Stage.EXTRACTING_AUDIO, Stage.RENDERING_VIDEO)
    assert set(STAGE_WEIGHTS) == set(Stage)


def test_settings_defaults(settings, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    assert settings.data_dir == tmp_path / "data"
    assert (settings.max_video_minutes, settings.quiet_lufs, settings.api_host) == (120, -40.0, "127.0.0.1")
    assert settings.mp4_copy_codecs == ["h264", "hevc", "av1", "vp9"]
    assert settings.batch_max_bytes == 4 * 1024**3
    assert settings.batch_max_uncompressed_bytes == 8 * 1024**3
    assert settings.batch_max_entries == 10000


def test_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("MAX_VIDEO_MINUTES", "5")
    try:
        assert get_settings().max_video_minutes == 5
    finally:
        get_settings.cache_clear()


def test_data_dir_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = Settings(data_dir=Path("data"))
    assert cfg.data_dir == (tmp_path / "data").resolve()


def test_slice_settings_defaults(settings: Settings) -> None:
    assert Settings.model_fields["pipeline"].default == "slice"  # S1/S28; the fixture pins passthrough
    assert settings.pipeline == "passthrough"
    assert settings.kaggle_gpu_budget_hours == 10.0
    assert settings.slice_duck_db == -14.0
    assert settings.slice_tempo_cap == 1.25
    assert settings.kaggle_cli == [
        "uvx",
        "--python",
        "3.12",
        "--with",
        "six==1.17.0",
        "--from",
        "kaggle==2.2.5",
        "kaggle",
    ]


def test_active_pipeline(settings: Settings) -> None:
    assert PIPELINE_SLICE == (
        Stage.INGESTING, Stage.EXTRACTING_AUDIO, Stage.GENERATING_TTS,
        Stage.FIT_AND_PLACE, Stage.MIXING_AUDIO, Stage.RENDERING_VIDEO,
    )  # fmt: skip
    assert active_pipeline(settings.model_copy(update={"pipeline": "slice"})) == PIPELINE_SLICE
    assert active_pipeline(settings.model_copy(update={"pipeline": "passthrough"})) == PIPELINE_PHASE1

from pathlib import Path

import pytest
from dubber.config import Settings, get_settings
from dubber.stages import PIPELINE_PHASE1, PIPELINE_SLICE, STAGE_WEIGHTS, Stage, pipeline_for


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
    assert Settings.model_fields["kaggle_cli"].default == [  # the fixture points KAGGLE_CLI at the fake
        "uvx",
        "--python",
        "3.12",
        "--with",
        "six==1.17.0",
        "--from",
        "kaggle==2.2.5",
        "kaggle",
    ]


def test_pipeline_for(settings: Settings) -> None:
    assert PIPELINE_SLICE == (
        Stage.INGESTING, Stage.EXTRACTING_AUDIO, Stage.GENERATING_TTS,
        Stage.FIT_AND_PLACE, Stage.MIXING_AUDIO, Stage.RENDERING_VIDEO,
    )  # fmt: skip
    assert pipeline_for("slice") == PIPELINE_SLICE
    assert pipeline_for("passthrough") == PIPELINE_PHASE1


def test_no_model_names_outside_the_provider_package() -> None:
    """I4 (CLAUDE.md rule 4): the slice's models are pinned in providers/kaggle_slice/pins.json, part of
    the runner's code identity, and nowhere else: no setting, stage config key or Mac-side source names
    one."""
    import json

    from dubber.stages_impl.remote_tts import RemoteTtsStage

    root = Path(__file__).resolve().parents[2]
    pins = json.loads((root / "providers" / "kaggle_slice" / "pins.json").read_text(encoding="utf-8"))
    repos = {m["repo"] for m in pins["models"].values()}
    names = {n.lower() for n in repos | {r.rsplit("/", 1)[-1] for r in repos} | {"large-v3"}}
    assert [f for f in Settings.model_fields if "model" in f] == []
    assert [k for k in RemoteTtsStage.config_keys if "model" in k] == []
    sources = [
        p
        for d in ("core/dubber/src", "apps/api/src", "apps/frontend/src")
        for p in (root / d).rglob("*")
        if p.suffix in (".py", ".ts", ".tsx") and "__pycache__" not in p.parts
    ]
    assert sources
    found = {str(p.relative_to(root)): n for p in sources for n in names if n in p.read_text("utf-8").lower()}
    assert found == {}

"""Slice end to end against the fake Kaggle (Task 9): registry, per-job pipeline, dub render."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from dubber.config import Settings
from dubber.db.models import Job, StageRun
from dubber.ffmpeg import probe
from dubber.pipeline import build_stage_registry
from dubber.stages import PIPELINE_PHASE1, PIPELINE_SLICE, job_mode, job_pipeline
from dubber.worker import run_worker
from ingest_helpers import artifact_path, upload_job
from slice_fixtures import DEFAULT_SEGMENTS
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video

FAKE = Path(__file__).resolve().parents[1] / "mocks" / "fake_kaggle.py"


@pytest.fixture
def ks(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    d = tmp_path / "fake"
    d.mkdir()
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(d))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", "tests.slice_fixtures:make_slice_result")
    for var in ("FAKE_KAGGLE_MODE", "FAKE_KAGGLE_USER", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    return settings.model_copy(
        update={
            "kaggle_cli": [sys.executable, str(FAKE)],
            "kaggle_username": "tester",
            "kaggle_poll_s": 0.01,
            "pipeline": "slice",
        }
    )


def _rms_in(path: Path, stream: int, ffmpeg: str) -> float:
    """RMS of one audio stream inside the three dubbed segments."""
    out = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", f"0:a:{stream}", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    x = np.frombuffer(out, dtype=np.float32)
    inside = np.concatenate(
        [x[int(a * 16000 + 4000) : int(b * 16000 - 4000)] for a, b, _t, _e in DEFAULT_SEGMENTS]
    )
    return float(np.sqrt(np.mean(inside.astype(np.float64) ** 2)))


def _check_render_hash(db: sessionmaker[Session], ks: Settings, jid: str) -> None:
    """Slice-mode render inputs include `mixed`; switching the job's mode changes the input hash."""
    from dubber.engine.base import StageContext
    from dubber.engine.runner import stage_input_hash
    from dubber.stages_impl.render import RenderStage
    from dubber.storage import JobPaths

    with db() as s:
        job = s.get(Job, jid)
        assert job is not None
        ctx = StageContext(s, job, JobPaths(ks.data_dir, jid), ks, 1, ks.data_dir / "unused-tmp")
        impl = RenderStage()
        assert "mixed" in impl.inputs(ctx)
        slice_hash = stage_input_hash(impl, ctx)
        job.config_snapshot = {**job.config_snapshot, "pipeline": "passthrough"}
        assert stage_input_hash(impl, ctx) != slice_hash
        s.rollback()


@pytest.mark.slice
def test_slice_job_end_to_end_with_fake_kaggle(
    ks: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dubber.db.session import open_db

    db = open_db(ks)
    monkeypatch.setenv("PIPELINE", "slice")
    jid = upload_job(db, ks, make_video(tmp_path / "v.mp4", seconds=10.0))
    with db() as s:
        assert s.get(Job, jid).config_snapshot["pipeline"] == "slice"  # type: ignore[union-attr]
    run_worker(ks, once=True)
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None and job.status == "COMPLETED"
        runs = list(s.scalars(select(StageRun).where(StageRun.job_id == jid)))
    assert {r.stage: r.status for r in runs} == {st.value: "SUCCEEDED" for st in PIPELINE_SLICE}
    out = artifact_path(db, ks, jid, "dubbed")
    audios = [s for s in probe(out, ks).streams if s.codec_type == "audio"]
    assert len(audios) == 2
    assert [a.default for a in audios] == [True, False]
    tags = json.loads(
        subprocess.run(
            [ks.ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )  # fmt: skip
    a = [s for s in tags["streams"] if s["codec_type"] == "audio"]
    assert a[0]["tags"]["handler_name"] == "English (rough dub)"
    assert a[0]["tags"]["language"] == "eng" and a[1]["tags"]["language"] == "tur"
    assert tags["format"]["tags"]["comment"] == "Rough English dub (demo slice, D-105)"
    assert a[0]["sample_rate"] == "48000"
    _check_render_hash(db, ks, jid)
    assert _rms_in(out, 0, ks.ffmpeg_bin) > _rms_in(out, 1, ks.ffmpeg_bin)
    calls = [json.loads(ln) for ln in (tmp_path / "fake" / "calls.jsonl").read_text().splitlines()]
    assert sum(1 for c in calls if c[:2] == ["kernels", "push"]) == 1


def test_passthrough_job_created_before_the_flip_still_runs_three_stages(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", seconds=4.0))
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None and job.config_snapshot["pipeline"] == "passthrough"
    assert Settings.model_fields["pipeline"].default == "slice"  # the shipped default is now the slice
    flipped = settings.model_copy(update={"pipeline": "slice"})
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None
        assert job_pipeline(job, flipped) == PIPELINE_PHASE1
        job.config_snapshot = {k: v for k, v in job.config_snapshot.items() if k != "pipeline"}
        assert job_pipeline(job, flipped) == PIPELINE_PHASE1  # S29: no key means passthrough
        s.rollback()
    run_worker(settings.model_copy(update={"pipeline": "slice"}), once=True)
    with db() as s:
        assert s.get(Job, jid).status == "COMPLETED"  # type: ignore[union-attr]
        stages = {r.stage for r in s.scalars(select(StageRun).where(StageRun.job_id == jid))}
    assert stages == {st.value for st in PIPELINE_PHASE1}


def test_registry_covers_all_slice_and_phase1_stages(settings: Settings) -> None:
    reg = build_stage_registry(settings)
    assert set(PIPELINE_SLICE) | set(PIPELINE_PHASE1) <= set(reg)
    assert all(reg[st].stage == st for st in reg)


def test_job_without_pipeline_key_runs_three_stages_even_when_settings_say_slice(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    """S29: jobs created before the key existed are passthrough jobs; they never reach Kaggle."""
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", seconds=4.0))
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None
        job.config_snapshot = {k: v for k, v in job.config_snapshot.items() if k != "pipeline"}
        s.commit()
        assert job_mode(job) == "passthrough"
    run_worker(settings.model_copy(update={"pipeline": "slice"}), once=True)
    with db() as s:
        assert s.get(Job, jid).status == "COMPLETED"  # type: ignore[union-attr]
        stages = {r.stage for r in s.scalars(select(StageRun).where(StageRun.job_id == jid))}
    assert stages == {st.value for st in PIPELINE_PHASE1}


def test_render_hash_follows_the_jobs_mode_not_the_pipeline_setting(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    """M1 (S27/S29): the render mode is the job's own (`job_mode`, in db_state), so the PIPELINE setting
    is not a render config key: changing it must not re-render a finished job."""
    from dubber.engine.base import StageContext
    from dubber.engine.runner import stage_input_hash
    from dubber.stages_impl.render import RenderStage
    from dubber.storage import JobPaths

    assert "pipeline" not in RenderStage.config_keys
    jid = upload_job(db, settings, make_video(tmp_path / "v.mp4", seconds=4.0))
    run_worker(settings, once=True)
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None and job.status == "COMPLETED"
        paths = JobPaths(settings.data_dir, jid)
        hashes = {
            mode: stage_input_hash(
                RenderStage(),
                StageContext(
                    s, job, paths, settings.model_copy(update={"pipeline": mode}), 1, paths.root / "t"
                ),
            )
            for mode in ("passthrough", "slice")
        }
    assert hashes["passthrough"] == hashes["slice"]

"""CLI `run`, `jobs`, worker loop and job claiming."""

from pathlib import Path

import pytest
from dubber.cli import main
from dubber.config import Settings
from dubber.db.models import Job, StageRun
from dubber.ffmpeg import probe
from dubber.jobs import JobRequest, create_job
from dubber.worker import claim_next_job
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video


def test_cli_run_produces_passthrough(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    code = main(["run", "--input", str(video), "--confirm-consent"])
    out = capsys.readouterr().out
    assert code == 0
    printed = Path(out.strip().splitlines()[-1])
    assert printed.is_absolute() and printed.exists()
    audios = [s for s in probe(printed, settings).streams if s.codec_type == "audio"]
    assert len(audios) == 2


def test_cli_run_requires_consent(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    code = main(["run", "--input", str(video)])
    captured = capsys.readouterr()
    assert code == 2
    assert "consent" in (captured.out + captured.err).lower()
    assert "--confirm-consent" in (captured.out + captured.err)


def test_cli_run_missing_input_is_usage_error(settings: Settings, tmp_path: Path) -> None:
    assert main(["run", "--input", str(tmp_path / "nope.mp4"), "--confirm-consent"]) == 2


def test_cli_duplicate_run_of_completed_job(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 0
    first = capsys.readouterr().out.strip().splitlines()[-1]
    with db() as s:
        runs = s.scalar(select(func.count()).select_from(StageRun))
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 0
    second = capsys.readouterr().out.strip().splitlines()[-1]
    assert first == second
    with db() as s:
        assert s.scalar(select(func.count()).select_from(StageRun)) == runs


def test_jobs_show_unknown_id(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["jobs", "show", "nope"]) == 1
    assert "No job with id nope" in capsys.readouterr().out + ""


def test_worker_refuses_without_ffmpeg(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FFMPEG_BIN", "/nonexistent/ffmpeg")
    assert main(["worker", "--once"]) == 1
    assert capsys.readouterr().err.strip()


def test_claim_next_job_claims_each_job_once(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    ids = []
    for i in range(2):
        f = tmp_path / f"{i}.mp4"
        f.write_bytes(b"x")
        with db() as s:
            job, _ = create_job(
                s, settings, JobRequest(source_path=f, consent_confirmed=True), source_sha256=str(i) * 64
            )
            ids.append(job.id)
    with db() as a, db() as b:
        got = [claim_next_job(a, "w1"), claim_next_job(b, "w2"), claim_next_job(a, "w1")]
    assert got[0] == ids[0] and got[1] == ids[1] and got[2] is None
    with db() as s:
        assert {s.get(Job, i).status for i in ids} == {"RUNNING"}  # type: ignore[union-attr]

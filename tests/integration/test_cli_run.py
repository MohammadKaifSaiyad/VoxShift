"""CLI `run`, `jobs`, worker loop and job claiming."""

from pathlib import Path

import pytest
from dubber.cli import main
from dubber.config import Settings
from dubber.db.models import Job, StageRun
from dubber.ffmpeg import probe
from dubber.jobs import JobRequest, create_job
from dubber.worker import claim_next_job, run_worker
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


def _make_job(db: sessionmaker[Session], settings: Settings, media: Path) -> str:
    from dubber.hashing import sha256_file

    with db() as s:
        job, _ = create_job(
            s,
            settings,
            JobRequest(source_path=media, original_filename=media.name, consent_confirmed=True),
            source_sha256=sha256_file(media),
        )
        return job.id


def test_worker_survives_exception_escaping_run_job(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubber.worker as worker_mod

    first = _make_job(db, settings, make_video(tmp_path / "a.mp4"))
    second = _make_job(db, settings, make_video(tmp_path / "b.mp4", seconds=3.0))
    real = worker_mod.run_job

    def flaky(sf, job_id, *a, **kw):  # type: ignore[no-untyped-def]
        if job_id == first:
            raise RuntimeError("secret transcript text")
        return real(sf, job_id, *a, **kw)

    monkeypatch.setattr(worker_mod, "run_job", flaky)
    run_worker(settings, once=True)
    with db() as s:
        j1, j2 = s.get(Job, first), s.get(Job, second)
        assert j1 is not None and j2 is not None
        assert j1.status == "FAILED" and j1.error_type == "InternalError"
        assert j1.error_message == "Internal error while running the job; see the worker log."
        assert j2.status == "COMPLETED"


def test_worker_does_not_swallow_keyboard_interrupt(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubber.worker as worker_mod

    _make_job(db, settings, make_video(tmp_path / "a.mp4"))

    def boom(*a, **kw):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt

    monkeypatch.setattr(worker_mod, "run_job", boom)
    with pytest.raises(KeyboardInterrupt):
        run_worker(settings, once=True)


def test_cli_run_requeues_failed_duplicate(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    jid = _make_job(db, settings, video)
    with db() as s:
        j = s.get(Job, jid)
        assert j is not None
        j.status, j.current_stage, j.progress = "FAILED", "INGESTING", 0.4
        j.error_type, j.error_message = "Fatal", "old"
        s.commit()
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 0
    with db() as s:
        j = s.get(Job, jid)
        assert j is not None and j.status == "COMPLETED" and j.error_message is None


def test_cli_run_requeues_stale_running_duplicate(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path
) -> None:
    from datetime import timedelta

    from dubber.db.models import StageRun, utcnow

    video = make_video(tmp_path / "v.mp4")
    jid = _make_job(db, settings, video)
    old = utcnow() - timedelta(seconds=settings.lease_timeout_s * 5)
    with db() as s:
        j = s.get(Job, jid)
        assert j is not None
        j.status, j.updated_at = "RUNNING", old  # a dead worker's job row is as old as its heartbeat
        s.add(
            StageRun(
                job_id=jid, stage="INGESTING", attempt=1, status="RUNNING", started_at=old, heartbeat_at=old
            )
        )
        s.commit()
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 0
    with db() as s:
        j = s.get(Job, jid)
        assert j is not None and j.status == "COMPLETED"


def test_cli_run_fresh_running_job_is_not_stolen(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "v.mp4")
    jid = _make_job(db, settings, video)
    with db() as s:
        assert claim_next_job(s, "other-worker") == jid
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 1
    with db() as s:
        assert s.scalar(select(func.count()).select_from(StageRun)) == 0


def test_cli_run_reports_lost_claim(
    settings: Settings, db: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import dubber.cli as cli_mod

    monkeypatch.setattr(cli_mod, "claim_job", lambda session, job_id: False)
    video = make_video(tmp_path / "v.mp4")
    assert main(["run", "--input", str(video), "--confirm-consent"]) == 1
    assert "being processed by the worker" in capsys.readouterr().out
    with db() as s:
        assert s.scalar(select(func.count()).select_from(StageRun)) == 0

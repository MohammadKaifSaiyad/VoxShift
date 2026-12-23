"""GENERATING_TTS remote batch stage against the fake Kaggle CLI (D-106, D-107; Review Focus 1, 2, 3, 5)."""

import functools
import json
import logging
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from dubber import hashing
from dubber.config import Settings
from dubber.db.models import (
    Artifact,
    Job,
    JobStatus,
    RemoteBatch,
    RemoteCopy,
    Segment,
    SkipReason,
    StageRun,
    utcnow,
)
from dubber.engine.base import StageImpl
from dubber.engine.runner import abandon_job, run_job
from dubber.errors import Fatal
from dubber.hashing import short
from dubber.remote import kaggle_batches
from dubber.remote.kaggle import KaggleClient, KaggleNotFound, KagglePushUnknown, KaggleTransient, KernelState
from dubber.remote.kaggle_batches import gpu_hours_used, sweep_remote_cleanup
from dubber.stages import Stage
from dubber.stages_impl import remote_tts
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.remote_tts import RemoteTtsStage
from dubber.storage import JobPaths
from fastapi.testclient import TestClient
from ingest_helpers import upload_job
from slice_fixtures import DEFAULT_SEGMENTS, SECRET_SENTENCES
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session, sessionmaker
from voxshift_api.app import create_app

from media import make_video

FAKE = Path(__file__).resolve().parents[1] / "mocks" / "fake_kaggle.py"
TTS = Stage.GENERATING_TTS
PIPE = (Stage.INGESTING, Stage.EXTRACTING_AUDIO, TTS)
FACTORY = "tests.slice_fixtures:"


@pytest.fixture
def fake_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "fake"
    d.mkdir()
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(d))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + "make_slice_result")
    for var in ("FAKE_KAGGLE_MODE", "FAKE_KAGGLE_USER", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    return d


@pytest.fixture
def ks(settings: Settings, fake_dir: Path) -> Settings:
    return settings.model_copy(
        update={"kaggle_cli": [sys.executable, str(FAKE)], "kaggle_username": "tester", "kaggle_poll_s": 0.01}
    )


def _stages() -> dict[Stage, StageImpl]:
    return {
        Stage.INGESTING: IngestStage(),
        Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
        TTS: RemoteTtsStage(),
    }


def _run(db: sessionmaker[Session], settings: Settings, jid: str) -> JobStatus:
    return run_job(db, jid, settings, worker_id="w1", stages=_stages(), pipeline=PIPE, sleep=lambda _s: None)


def _job(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> str:
    return upload_job(db, settings, make_video(tmp_path / "v.mp4", seconds=4.0))


def _calls(fake_dir: Path) -> list[list[str]]:
    p = fake_dir / "calls.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def _count(fake_dir: Path, *prefix: str) -> int:
    return sum(1 for c in _calls(fake_dir) if c[: len(prefix)] == list(prefix))


def _batches(db: sessionmaker[Session], jid: str) -> list[RemoteBatch]:
    with db() as s:
        return list(s.scalars(select(RemoteBatch).where(RemoteBatch.job_id == jid)))


def _copies(db: sessionmaker[Session], batch_id: str) -> list[RemoteCopy]:
    with db() as s:
        return list(s.scalars(select(RemoteCopy).where(RemoteCopy.batch_id == batch_id)))


def _job_row(db: sessionmaker[Session], jid: str) -> Job:
    with db() as s:
        job = s.get(Job, jid)
        assert job is not None
        return job


def _tts_runs(db: sessionmaker[Session], jid: str) -> list[StageRun]:
    with db() as s:
        q = (
            select(StageRun)
            .where(StageRun.job_id == jid, StageRun.stage == TTS.value)
            .order_by(StageRun.attempt)
        )
        return list(s.scalars(q))


def _segments(db: sessionmaker[Session], jid: str) -> list[Segment]:
    with db() as s:
        return list(s.scalars(select(Segment).where(Segment.job_id == jid).order_by(Segment.idx)))


def _requeue(db: sessionmaker[Session], jid: str) -> None:
    """What the API's Retry does."""
    with db() as s:
        s.execute(
            update(Job)
            .where(Job.id == jid)
            .values(status="QUEUED", current_stage=None, progress=0.0, error_type=None, error_message=None)
        )
        s.commit()


def _audio_seconds(db: sessionmaker[Session], jid: str) -> float:
    with db() as s:
        size = s.scalar(
            select(Artifact.size).where(Artifact.job_id == jid, Artifact.name == "source_16k_mono")
        )
    assert size
    return size / 32000


@pytest.mark.parametrize("mode", ["dataset_forbidden_first", "outdated_warning"])
def test_remote_stage_survives_what_real_kaggle_answered(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Real runs, 2026-12-22: `datasets status` answered 403 while a new dataset was processing, and the
    pinned CLI started printing an upgrade warning on stdout. Neither may fail the job."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", mode)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"
    assert {c.cleanup_status for c in _copies(db, batch.batch_id)} == {"DELETED"}


def test_setup_failure_lists_the_uploaded_dataset_until_a_retry_deletes_it(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """D-106/S20: a set-up failure after the upload keeps the batch open for a retry; meanwhile the
    private dataset must be listed with its URL (`batch status`, the UI), not left on Kaggle unlisted."""
    from dubber.cli import main

    wait = KaggleClient.wait_dataset_ready
    monkeypatch.setattr(KaggleClient, "wait_dataset_ready", functools.partialmethod(wait, timeout_s=0.2))
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_forbidden")  # a lasting 403 after `datasets create`
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert "Kaggle is not set up" in (_job_row(db, jid).error_message or "")
    (batch,) = _batches(db, jid)
    assert batch.status == "EXPORTED"  # left open so a retry adopts it
    url = f"https://www.kaggle.com/datasets/tester/vs-in-{batch.batch_id[:12]}"
    (copy,) = _copies(db, batch.batch_id)
    assert (copy.kind, copy.cleanup_status, copy.retention_note) == ("input_dataset", "PENDING", url)
    with db() as s:
        assert kaggle_batches.pending_cleanup_urls(s, job_id=jid) == [url]
    capsys.readouterr()
    assert main(["batch", "status", "--job", jid]) == 0
    out = capsys.readouterr().out
    assert "cleanup pending" in out and url in out

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
    _requeue(db, jid)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (again,) = _batches(db, jid)
    assert again.batch_id == batch.batch_id and again.status == "IMPORTED"
    assert _count(fake_dir, "kernels", "push") == 1
    copies = _copies(db, batch.batch_id)
    assert {c.cleanup_status for c in copies} == {"DELETED"}
    assert all(c.retention_note is None for c in copies)
    with db() as s:
        assert kaggle_batches.pending_cleanup_urls(s, job_id=jid) == []


def test_remote_stage_success_imports_segments_and_cleans_up(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    paths = JobPaths(ks.data_dir, jid)
    (run,) = _tts_runs(db, jid)
    assert run.status == "SUCCEEDED" and run.input_hash
    h = short(run.input_hash)
    with db() as s:
        arts = {a.name: a for a in s.scalars(select(Artifact).where(Artifact.stage_run_id == run.id))}
    assert {n: (a.kind, a.path) for n, a in arts.items()} == {
        "transcription": ("transcript", f"transcription/transcription.{h}.json"),
        "translations": ("translations", f"translation/translations.{h}.json"),
        "report": ("report", f"output/report.{h}.json"),
        **{f"tts_{i:06d}": ("tts_segment", f"tts/segment_{i:06d}.{h}.wav") for i in range(3)},
    }
    assert all((paths.root / a.path).is_file() for a in arts.values())

    segs = _segments(db, jid)
    assert [sg.dub_status for sg in segs] == ["SYNTHESIZED"] * 3
    for sg, (start, end, tr, en) in zip(segs, DEFAULT_SEGMENTS, strict=True):
        assert (sg.src_start, sg.src_end, sg.src_text, sg.tgt_text) == (start, end, tr, en)
        assert sg.tts_path == f"tts/segment_{sg.idx:06d}.{h}.wav" and (paths.root / sg.tts_path).is_file()
        assert sg.gen_dur == pytest.approx((end - start) * 0.9, abs=0.01)
        assert sg.skip_reason is None and sg.flags == []
    assert "no_speech_dubbed" not in _job_row(db, jid).warnings

    assert _count(fake_dir, "kernels", "push") == 1
    assert _count(fake_dir, "datasets", "delete") == 1
    assert _count(fake_dir, "kernels", "delete") == 1
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED" and batch.stage_run_id == run.id and batch.imported_at is not None
    assert batch.execution_host == "kaggle" and batch.remote_run_id == f"tester/vs-run-{batch.batch_id[:12]}"
    assert batch.result_manifest_sha256 is not None and len(batch.result_manifest_sha256) == 64
    assert isinstance(batch.transfer_metrics["session_s"], float) and batch.transfer_metrics["session_s"] >= 0
    assert batch.queue_metrics["kernel_state"] == "complete" and batch.queue_metrics["updated_at"]
    assert batch.setup_metrics["dataset_ref"] == f"tester/vs-in-{batch.batch_id[:12]}"
    copies = _copies(db, batch.batch_id)
    assert sorted(c.kind for c in copies) == ["input_dataset", "notebook", "output_version"]
    assert all(c.cleanup_status == "DELETED" and c.deletion_confirmed_at is not None for c in copies)

    timeout = int(min(ks.kaggle_timeout_cap_s, ks.kaggle_timeout_floor_s + 3.0 * _audio_seconds(db, jid)))
    push = next(c for c in _calls(fake_dir) if c[:2] == ["kernels", "push"])
    assert push[push.index("--timeout") + 1] == str(timeout) and batch.timeout_s == timeout
    assert push[push.index("--accelerator") + 1] == "NvidiaTeslaT4"
    code = (paths.batches_dir / batch.batch_id / "kernel" / "run_slice.py").read_text()
    assert f'"deadline_s": {timeout - 120}' in code  # S17
    assert (paths.attempt_dir(TTS, 1) / "kaggle.log").is_file()


def test_only_16k_audio_uploaded(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    """D-106: the dataset holds the 16 kHz mono input and its manifests; never the video or 48 kHz audio."""
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (batch,) = _batches(db, jid)
    bdir = JobPaths(ks.data_dir, jid).batches_dir / batch.batch_id
    ds = bdir / "dataset"
    assert sorted(p.name for p in ds.iterdir()) == [
        "dataset-metadata.json",
        "input-manifest.json",
        "input.zip",
        "request.json",
    ]
    with zipfile.ZipFile(ds / "input.zip") as z:
        assert z.namelist() == ["inputs/source_16k_mono"]
    (create,) = [c for c in _calls(fake_dir) if c[:2] == ["datasets", "create"]]
    assert create[create.index("-p") + 1] == str(ds)
    meta = json.loads((ds / "dataset-metadata.json").read_text())
    assert meta["isPrivate"] is True and meta["id"] == f"tester/vs-in-{batch.batch_id[:12]}"
    kmeta = json.loads((bdir / "kernel" / "kernel-metadata.json").read_text())
    assert kmeta["is_private"] is True and kmeta["dataset_sources"] == [meta["id"]]
    assert kmeta["id"] == f"tester/vs-run-{batch.batch_id[:12]}"


def test_adopts_open_batch_after_restart(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 1: a worker stopped mid-wait; the next worker adopts the SUBMITTED batch."""
    import dubber.worker as worker_mod

    monkeypatch.setattr(worker_mod, "build_stage_registry", lambda _s: _stages())
    monkeypatch.setattr(worker_mod, "job_pipeline", lambda _j, _s: PIPE)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    real = KaggleClient.status

    def stop_after_first_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        real(self, ref, log_path=log_path)
        raise KeyboardInterrupt

    monkeypatch.setattr(KaggleClient, "status", stop_after_first_poll)
    with pytest.raises(KeyboardInterrupt):
        worker_mod.run_worker(ks, once=True)
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED" and _job_row(db, jid).status == "QUEUED"

    monkeypatch.setattr(KaggleClient, "status", real)
    worker_mod.run_worker(ks, once=True)
    assert _job_row(db, jid).status == "COMPLETED"
    assert _count(fake_dir, "kernels", "push") == 1
    assert _count(fake_dir, "datasets", "create") == 1
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"
    assert [(r.status, r.error_type) for r in _tts_runs(db, jid)] == [
        ("FAILED", "Interrupted"),
        ("SUCCEEDED", None),
    ]


def test_adopts_exported_batch_whose_push_went_through(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash after the push but before the batch was marked SUBMITTED must not push again."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    real = remote_tts.record_remote_run

    def crash(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_tts, "record_remote_run", crash)
    with pytest.raises(KeyboardInterrupt):
        _run(db, ks, jid)
    (batch,) = _batches(db, jid)
    assert batch.status == "EXPORTED" and _count(fake_dir, "kernels", "push") == 1
    assert {c.kind for c in _copies(db, batch.batch_id)} == {
        "input_dataset",
        "notebook",
    }  # tracked before use

    monkeypatch.setattr(remote_tts, "record_remote_run", real)
    abandon_job(db, ks, jid, "w1", requeue=True)  # what the worker does on an interrupt
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"


@pytest.mark.parametrize("went_through", [True, False])
def test_push_unknown_checks_status_before_pushing_again(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    went_through: bool,
) -> None:
    """S9: after a push of unknown outcome an existing kernel is adopted; a 404 pushes once more."""
    real = KaggleClient.push_kernel
    tries: list[int] = []

    def unknown_once(
        self: KaggleClient, folder: Path, timeout_s: int, *, log_path: Path | None = None
    ) -> str:
        tries.append(1)
        if len(tries) == 1:
            if went_through:
                real(self, folder, timeout_s, log_path=log_path)
            raise KagglePushUnknown()
        return real(self, folder, timeout_s, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "push_kernel", unknown_once)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1
    assert len(tries) == (1 if went_through else 2)


def test_dataset_that_never_attaches_fails_after_three_pushes(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_race")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _count(fake_dir, "kernels", "push") == 3
    job = _job_row(db, jid)
    assert job.error_type == "Fatal"
    assert job.error_message == "Kaggle could not attach the uploaded audio to the run; retry the job later."
    (batch,) = _batches(db, jid)
    assert batch.status == "FAILED"
    # the pushed (fail-fast) versions may still start: full timeout until a sweep sees them stop (S20)
    assert batch.execution_host == "kaggle" and batch.submitted_at and batch.remote_finished_at is None
    assert batch.timeout_s
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(batch.timeout_s / 3600)
    assert all(c.retention_note for c in _copies(db, batch.batch_id))
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]
    (batch,) = _batches(db, jid)
    assert batch.remote_finished_at is not None
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))


def test_transient_errors_do_not_fail_or_resubmit(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 2: a dropped status poll and a failed download are retried inside the wait."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "flaky")  # the first status call fails with a connection reset
    real = KaggleClient.download_output
    downloads: list[int] = []

    def flaky_download(self: KaggleClient, ref: str, dest: Path, *, log_path: Path | None = None) -> None:
        downloads.append(1)
        if len(downloads) == 1:
            raise KaggleTransient("Kaggle is unreachable right now; will retry.")
        real(self, ref, dest, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "download_output", flaky_download)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1
    assert _count(fake_dir, "kernels", "status") >= 2 and len(downloads) == 2
    assert [r.status for r in _tts_runs(db, jid)] == ["SUCCEEDED"]  # no engine-level retry either


def test_gives_up_after_a_day_without_answers_and_a_retry_adopts(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")  # every status call: 429
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_message == (
        "Kaggle has not answered for 24 hours; the run may still finish there. Retry the job to check again."
    )
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED"  # the kernel may still be running: keep it for adoption

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
    _requeue(db, jid)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1


@pytest.mark.parametrize("mode", ["queued_forever", "weird_status"])
def test_gives_up_on_a_kernel_that_never_starts_and_lists_it(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """M5: answered status calls do not keep the wait going forever. A kernel still QUEUED (or in a state
    Kaggle does not name, UNKNOWN) a day into the wait gives up like the no-answer path: the job fails,
    the batch stays open for a Retry, and its copies are listed (I1)."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", mode)
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_message == (
        "The Kaggle run has not started in 24 hours; it may still run there. Retry the job to wait again."
    )
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED"
    assert _count(fake_dir, "kernels", "push") == 1 and _count(fake_dir, "kernels", "status") >= 2
    assert _listed(db, jid) == _urls(batch.batch_id[:12])


def test_kernel_error_fails_job_readably(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    job = _job_row(db, jid)
    assert job.error_message == "The Kaggle run failed; see runs/GENERATING_TTS/1/stderr.log."
    log = (JobPaths(ks.data_dir, jid).root / "runs/GENERATING_TTS/1/stderr.log").read_text()
    assert "fake log" in log  # the kernel's own log
    (batch,) = _batches(db, jid)
    assert batch.status == "FAILED" and batch.remote_finished_at is not None

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
    _requeue(db, jid)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 2
    assert sorted(b.status for b in _batches(db, jid)) == ["FAILED", "IMPORTED"]


def test_cancel_while_waiting(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    real = KaggleClient.status

    def cancel_during_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        with db() as s:
            s.execute(update(Job).where(Job.id == jid).values(status="CANCELLED"))
            s.commit()
        return real(self, ref, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "status", cancel_during_poll)
    assert _run(db, ks, jid) == JobStatus.CANCELLED
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED"
    (run,) = _tts_runs(db, jid)
    assert (run.status, run.error_message) == ("FAILED", "Cancelled while waiting for Kaggle.")
    assert _count(fake_dir, "kernels", "output") == 0
    assert _segments(db, jid) == []


def test_budget_refuses_submission(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    low = ks.model_copy(update={"kaggle_gpu_budget_hours": 0.0001})
    jid = _job(db, low, tmp_path)
    assert _run(db, low, jid) == JobStatus.FAILED
    need = remote_tts.kernel_timeout_s(low, _audio_seconds(db, jid)) / 3600
    assert _job_row(db, jid).error_message == (
        "Kaggle GPU budget (0.0001 h, D-107) would be exceeded: 0.00 h used, "
        f"and this run needs {need:.2f} h. Ask the owner before raising KAGGLE_GPU_BUDGET_HOURS."
    )  # M6: the run's own reservation is named
    assert _count(fake_dir, "kernels", "push") == 0 and _count(fake_dir, "datasets", "create") == 0
    assert _batches(db, jid) == []


def test_budget_message_asks_for_a_refresh_when_a_sweep_may_free_hours(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    """I3: a closed batch with no known finish is charged its full timeout until a sweep sees its kernel
    stop; then the refusal says how to refresh, not only to ask the owner."""
    other = _other_job(db)
    with db() as s:
        s.add(_batch_row(other, "CANCELLED", submitted_at=utcnow() - timedelta(hours=1), timeout_s=3600.0))
        s.commit()
    tight = ks.model_copy(update={"kaggle_gpu_budget_hours": 1.2})
    jid = _job(db, tight, tmp_path)
    assert _run(db, tight, jid) == JobStatus.FAILED
    need = remote_tts.kernel_timeout_s(tight, _audio_seconds(db, jid)) / 3600
    assert _job_row(db, jid).error_message == (
        f"Kaggle GPU budget (1.2 h, D-107) would be exceeded: 1.00 h used, and this run needs {need:.2f} h. "
        "Some of it is held by Kaggle runs that may have stopped since: run `dubber batch status` to "
        "refresh, then retry. Otherwise ask the owner before raising KAGGLE_GPU_BUDGET_HOURS."
    )
    assert _count(fake_dir, "kernels", "push") == 0


def test_batch_status_sweeps_and_frees_a_cancelled_runs_hours(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """I3 end to end: `dubber batch status` sweeps first, so a cancelled job's stopped kernel is closed,
    its copies deleted and its hours charged at the real span before the totals are printed."""
    from dubber.cli import main

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    _requeue(db, jid)
    _cancel(db, jid)
    with db() as s:
        assert gpu_hours_used(s) > 0.5
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
    capsys.readouterr()
    assert main(["batch", "status", "--job", jid]) == 0
    out = capsys.readouterr().out
    assert "GPU hours used: 0.00 of 10 h" in out and "cleanup pending" not in out
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED"
    assert {c.cleanup_status for c in _copies(db, batch.batch_id)} == {"DELETED"}


def _batch_row(job_id: str, status: str, **kw: Any) -> RemoteBatch:
    return RemoteBatch(
        job_id=job_id,
        snapshot_hash="0" * 64,
        input_manifest_sha256="0" * 64,
        execution_host=kw.pop("execution_host", "kaggle"),
        status=status,
        **kw,
    )


def _other_job(db: sessionmaker[Session]) -> str:
    with db() as s:
        job = Job(
            status="COMPLETED",
            source_type="upload",
            original_filename="b.mp4",
            source_language="tr",
            target_language="en",
            idempotency_key="other-job",
        )
        s.add(job)
        s.commit()
        return job.id


def test_gpu_hours_used_counts_runs_conservatively(db: sessionmaker[Session]) -> None:
    """S6/D-107: runner time when known, the full timeout while a run may still be going, else wall time."""
    other = _other_job(db)
    now = utcnow()
    ago = lambda s: now - timedelta(seconds=s)  # noqa: E731
    with db() as s:
        s.add_all(
            [
                _batch_row(
                    other,
                    "IMPORTED",
                    submitted_at=ago(7200),
                    imported_at=now,
                    timeout_s=7200,
                    transfer_metrics={"session_s": 1800.0},
                ),  # 1800
                _batch_row(
                    other, "IMPORTED", submitted_at=ago(3600), imported_at=ago(3300), timeout_s=7200
                ),  # 300
                _batch_row(other, "SUBMITTED", submitted_at=now, timeout_s=3600),  # 3600
                _batch_row(
                    other, "FAILED", submitted_at=ago(3600), remote_finished_at=ago(3000), timeout_s=7200
                ),  # 600
                _batch_row(
                    other, "FAILED", submitted_at=ago(10800), remote_finished_at=now, timeout_s=900
                ),  # 900
                _batch_row(other, "CANCELLED", submitted_at=ago(60), timeout_s=1800),  # 1800: may still run
                _batch_row(other, "EXPORTED", timeout_s=9999),  # never submitted
                _batch_row(
                    other, "EXPORTED", timeout_s=600, setup_metrics={"kernel_ref": "t/k"}
                ),  # 600: pushed?
                _batch_row(other, "SUBMITTED", submitted_at=now, timeout_s=99999, execution_host="colab"),
            ]
        )
        s.commit()
        assert gpu_hours_used(s) == pytest.approx((1800 + 300 + 3600 + 600 + 900 + 1800 + 600) / 3600)


def test_budget_counts_other_jobs_runs(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    other = _other_job(db)
    with db() as s:
        s.add(_batch_row(other, "SUBMITTED", submitted_at=utcnow(), timeout_s=9.9 * 3600))
        s.commit()
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    message = _job_row(db, jid).error_message
    assert message is not None and message.startswith(
        "Kaggle GPU budget (10 h, D-107) would be exceeded: 9.90 h used, and this run needs 0.50 h."
    )
    assert "`dubber batch status`" in message  # the other job is COMPLETED: a sweep may free its hours
    assert _count(fake_dir, "kernels", "push") == 0


def test_rerun_after_local_code_change_reuses_remote(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    monkeypatch.setattr(hashing, "code_identity", lambda: "edited-locally")
    _requeue(db, jid)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    with db() as s:
        ingest = s.scalars(
            select(StageRun.status).where(StageRun.job_id == jid, StageRun.stage == "INGESTING")
        )
        assert list(ingest) == ["SUCCEEDED", "SUCCEEDED"]  # the local code change did re-run local stages
    assert [r.status for r in _tts_runs(db, jid)] == ["SUCCEEDED", "REUSED"]
    assert _count(fake_dir, "kernels", "push") == 1
    assert _count(fake_dir, "datasets", "delete") == 1 and _count(fake_dir, "kernels", "delete") == 1
    assert len(_segments(db, jid)) == 3


def test_new_remote_result_replaces_segment_rows(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path
) -> None:
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    first = {sg.id for sg in _segments(db, jid)}
    _requeue(db, jid)
    reseeded = ks.model_copy(update={"slice_tts_seed": ks.slice_tts_seed + 1})
    assert _run(db, reseeded, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 2
    segs = _segments(db, jid)
    assert len(segs) == 3 and not first & {sg.id for sg in segs}
    run = _tts_runs(db, jid)[-1]
    assert run.input_hash and all(sg.tts_path and short(run.input_hash) in sg.tts_path for sg in segs)


def test_no_delete_support_leaves_pending_cleanup(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "no_delete")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"
    copies = _copies(db, batch.batch_id)
    assert all(c.cleanup_status == "PENDING" and c.deletion_confirmed_at is None for c in copies)
    assert all(c.cleanup_requested_at is not None for c in copies)
    notes = {c.kind: c.retention_note for c in copies}
    b12 = batch.batch_id[:12]
    assert notes == {
        "input_dataset": f"https://www.kaggle.com/datasets/tester/vs-in-{b12}",
        "notebook": f"https://www.kaggle.com/code/tester/vs-run-{b12}",
        "output_version": f"https://www.kaggle.com/code/tester/vs-run-{b12}",
    }
    deletes = _count(fake_dir, "kernels", "delete") + _count(fake_dir, "datasets", "delete")
    assert sweep_remote_cleanup(db, ks) == []  # tried less than an hour ago: not again yet
    assert _count(fake_dir, "kernels", "delete") + _count(fake_dir, "datasets", "delete") == deletes
    with db() as s:
        s.execute(
            update(RemoteCopy)
            .where(RemoteCopy.batch_id == batch.batch_id)
            .values(cleanup_requested_at=utcnow() - timedelta(hours=2))
        )
        s.commit()
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]  # an hour later it tries again
    assert _count(fake_dir, "kernels", "delete") + _count(fake_dir, "datasets", "delete") == deletes + 2
    assert all(c.cleanup_status == "PENDING" for c in _copies(db, batch.batch_id))


def test_session_seconds_come_from_the_runner_report(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + "make_timed_result")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (batch,) = _batches(db, jid)
    assert batch.transfer_metrics["session_s"] == 123.5
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(123.5 / 3600)


def test_worker_start_sweeps_batches_left_after_a_crash(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the success commit and the cleanup leaves the batch SUBMITTED; the worker start
    finishes it (IMPORTED) and deletes the remote copies."""
    import dubber.worker as worker_mod

    real = RemoteTtsStage.after_success
    monkeypatch.setattr(RemoteTtsStage, "after_success", lambda *_a: None)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED" and _count(fake_dir, "datasets", "delete") == 0

    monkeypatch.setattr(RemoteTtsStage, "after_success", real)
    worker_mod.run_worker(ks, once=True)  # nothing queued: only the startup sweep runs
    (batch,) = _batches(db, jid)
    (run,) = _tts_runs(db, jid)
    assert batch.status == "IMPORTED" and batch.stage_run_id == run.id
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    assert _count(fake_dir, "datasets", "delete") == 1 and _count(fake_dir, "kernels", "delete") == 1
    assert sweep_remote_cleanup(db, ks) == []  # nothing left to do


def test_sweep_leaves_a_newer_batch_for_the_same_input_alone(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local result files lost: the stage runs again with the same input hash and a new batch. An old
    SUCCEEDED run must not let the sweep mark that in-flight batch IMPORTED or delete its kernel."""
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    with db() as s:
        rel = s.scalar(select(Artifact.path).where(Artifact.job_id == jid, Artifact.name == "tts_000001"))
    assert rel
    (JobPaths(ks.data_dir, jid).root / rel).unlink()

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    real = KaggleClient.status

    def stop_after_first_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        real(self, ref, log_path=log_path)
        raise KeyboardInterrupt

    monkeypatch.setattr(KaggleClient, "status", stop_after_first_poll)
    _requeue(db, jid)
    with pytest.raises(KeyboardInterrupt):
        _run(db, ks, jid)
    abandon_job(db, ks, jid, "w1", requeue=True)
    monkeypatch.setattr(KaggleClient, "status", real)
    assert sweep_remote_cleanup(db, ks) == []
    assert sorted(b.status for b in _batches(db, jid)) == ["IMPORTED", "SUBMITTED"]
    assert _count(fake_dir, "kernels", "delete") == 1  # only the first batch's kernel

    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 2
    assert sorted(b.status for b in _batches(db, jid)) == ["IMPORTED", "IMPORTED"]
    assert _count(fake_dir, "kernels", "delete") == 2


def test_retry_while_waiting_adopts_the_running_kernel(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 1: Cancel then Retry (or a lease requeue) while Kaggle runs leaves the job QUEUED; the
    old run stops without closing the batch, and the new run adopts the kernel."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    real = KaggleClient.status

    def requeue_during_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        _requeue(db, jid)
        return real(self, ref, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "status", requeue_during_poll)
    assert _run(db, ks, jid) == JobStatus.QUEUED
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED"
    (run,) = _tts_runs(db, jid)
    assert run.status == "FAILED" and run.error_message == remote_tts.LOST_MESSAGE

    monkeypatch.setattr(KaggleClient, "status", real)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"


def test_no_text_in_worker_logs(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Review Focus 3: transcript and translation text never reach logs, stderr.log or API errors."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + "make_secret_result")
    api_settings = ks.model_copy(update={"api_allowed_hosts": [*ks.api_allowed_hosts, "testserver"]})
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    jid = _job(db, ks, tmp_path)
    bodies: list[str] = []
    with TestClient(create_app(api_settings)) as client:
        assert _run(db, ks, jid) == JobStatus.FAILED
        failed = client.get(f"/api/jobs/{jid}").json()
        assert failed["error_message"]
        bodies.append(json.dumps({k: failed[k] for k in ("error_type", "error_message")}))
        monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
        _requeue(db, jid)
        assert _run(db, ks, jid) == JobStatus.COMPLETED
        done = client.get(f"/api/jobs/{jid}").json()
        bodies.append(json.dumps({k: done[k] for k in ("error_type", "error_message")}))
    assert [(sg.src_text, sg.tgt_text) for sg in _segments(db, jid)] == [
        SECRET_SENTENCES
    ]  # the text did arrive
    root = JobPaths(ks.data_dir, jid).root
    logs = {p.relative_to(root).as_posix(): p.read_text(errors="replace") for p in root.rglob("*.log")}
    assert "runs/GENERATING_TTS/1/stderr.log" in logs and "runs/GENERATING_TTS/2/kaggle.log" in logs
    with db() as s:
        messages = [m or "" for m in s.scalars(select(StageRun.error_message).where(StageRun.job_id == jid))]
    for sentence in SECRET_SENTENCES:
        assert sentence not in caplog.text
        assert all(sentence not in text for text in logs.values())
        assert all(sentence not in body for body in bodies)
        assert all(sentence not in m for m in messages)


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (
            "make_unvoiced_result",
            [("KEPT_ORIGINAL", "hallucination", []), ("KEPT_ORIGINAL", "too_short", ["x"])],
        ),
        ("make_empty_result", []),
    ],
)
def test_no_speech_dubbed_warning(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factory: str,
    expected: list[tuple[str, str, list[str]]],
) -> None:
    """Review Focus 5: nothing dubbable still completes the stage, with the warning."""
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + factory)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert "no_speech_dubbed" in _job_row(db, jid).warnings
    segs = _segments(db, jid)
    assert [(sg.dub_status, sg.skip_reason, sg.flags) for sg in segs] == expected
    assert all(sg.tts_path is None and sg.gen_dur is None and sg.tgt_text is None for sg in segs)
    (run,) = _tts_runs(db, jid)
    with db() as s:
        names = set(s.scalars(select(Artifact.name).where(Artifact.stage_run_id == run.id)))
    assert names == {"transcription", "translations", "report"}
    (batch,) = _batches(db, jid)
    assert batch.status == "IMPORTED"


# --- fix round 1 ---------------------------------------------------------------------------------------


def test_failed_success_commit_never_writes_segment_text(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rule 8: a failing success commit (Segment rows buffered) is written to stderr.log as a traceback;
    the SQL parameters, i.e. the transcript and translation, must not be in it."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + "make_secret_result")
    with db() as s:
        s.execute(
            text(
                "CREATE TRIGGER no_segments BEFORE INSERT ON segments "
                "BEGIN SELECT RAISE(ABORT, 'refused'); END"
            )
        )
        s.commit()
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    job = _job_row(db, jid)
    assert job.error_type == "InternalError"
    log = (JobPaths(ks.data_dir, jid).root / "runs/GENERATING_TTS/1/stderr.log").read_text()
    assert "refused" in log and "INSERT INTO segments" in log  # the forced failure is what was recorded
    for sentence in SECRET_SENTENCES:
        assert sentence not in log
        assert sentence not in caplog.text
        assert sentence not in (job.error_message or "")


def test_failed_run_deletes_its_kaggle_copies(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S20: the kernel stopped (ERROR seen), so its copies go right after its log is saved."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    (batch,) = _batches(db, jid)
    assert batch.status == "FAILED"
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    assert _count(fake_dir, "kernels", "delete") == 1 and _count(fake_dir, "datasets", "delete") == 1
    calls = [c[:2] for c in _calls(fake_dir)]
    assert calls.index(["kernels", "output"]) < calls.index(["kernels", "delete"])
    assert "fake log" in (JobPaths(ks.data_dir, jid).root / "runs/GENERATING_TTS/1/stderr.log").read_text()


def test_cancelled_run_keeps_copies_until_the_kernel_stops(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S20/C7: a local cancel cannot stop the kernel. Its copies stay (listed with URLs) and the budget
    charges the full timeout until a sweep sees the kernel stop; then they go and the real span counts."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    real = KaggleClient.status

    def cancel_during_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        with db() as s:
            s.execute(update(Job).where(Job.id == jid).values(status="CANCELLED"))
            s.commit()
        return real(self, ref, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "status", cancel_during_poll)
    assert _run(db, ks, jid) == JobStatus.CANCELLED
    monkeypatch.setattr(KaggleClient, "status", real)
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED" and batch.remote_finished_at is None and batch.timeout_s
    copies = _copies(db, batch.batch_id)
    assert all(c.cleanup_status == "PENDING" for c in copies)
    assert all((c.retention_note or "").startswith("https://www.kaggle.com/") for c in copies)
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(batch.timeout_s / 3600)

    assert sweep_remote_cleanup(db, ks) == []  # the kernel is RUNNING now: left alone
    assert all(c.cleanup_status == "PENDING" for c in _copies(db, batch.batch_id))
    assert _count(fake_dir, "kernels", "delete") == 0

    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]  # COMPLETE: it stopped
    (batch,) = _batches(db, jid)
    assert batch.remote_finished_at is not None and batch.submitted_at is not None
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    span = (batch.remote_finished_at - batch.submitted_at).total_seconds()
    assert span < batch.timeout_s
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(span / 3600)


def test_no_delete_leaves_urls_for_a_failed_run(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "no_delete")
    monkeypatch.setenv(
        "FAKE_KAGGLE_RESULT_FACTORY", "tests.mocks.kaggle_result_factory:factory"
    )  # not a bundle
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_type == "ImportRejected"
    (batch,) = _batches(db, jid)
    assert batch.status == "FAILED"
    copies = _copies(db, batch.batch_id)
    assert all(c.cleanup_status == "PENDING" and c.cleanup_requested_at is not None for c in copies)
    b12 = batch.batch_id[:12]
    assert {c.kind: c.retention_note for c in copies} == {
        "input_dataset": f"https://www.kaggle.com/datasets/tester/vs-in-{b12}",
        "notebook": f"https://www.kaggle.com/code/tester/vs-run-{b12}",
        "output_version": f"https://www.kaggle.com/code/tester/vs-run-{b12}",
    }


def _cancel(db: sessionmaker[Session], jid: str) -> None:
    """What the API's Cancel does: it closes no batch."""
    with db() as s:
        s.execute(update(Job).where(Job.id == jid).values(status="CANCELLED"))
        s.commit()


def _urls(b12: str) -> list[str]:
    return [
        f"https://www.kaggle.com/datasets/tester/vs-in-{b12}",
        f"https://www.kaggle.com/code/tester/vs-run-{b12}",
    ]


def _listed(db: sessionmaker[Session], jid: str | None = None) -> list[str]:
    with db() as s:
        return kaggle_batches.pending_cleanup_urls(s, job_id=jid)


def test_a_run_given_up_after_a_day_is_listed_and_a_cancel_cleans_it_up(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I1 (final review probe): a job that stops outside the stage (here the 24 h give-up) leaves its open
    batch on Kaggle. Its copies are listed with their URLs at once; a sweep keeps a FAILED job's batch
    open for a Retry, and closes a CANCELLED job's batch, deleting its copies once the kernel stopped."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED"
    urls = _urls(batch.batch_id[:12])
    assert _listed(db, jid) == urls and _listed(db) == urls

    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")  # the kernel has finished on Kaggle meanwhile
    assert sweep_remote_cleanup(db, ks) == []  # FAILED: kept open, so a Retry adopts the kernel
    (batch,) = _batches(db, jid)
    assert batch.status == "SUBMITTED"
    assert all(c.cleanup_status == "PENDING" and c.retention_note for c in _copies(db, batch.batch_id))
    assert _count(fake_dir, "kernels", "delete") == 0 and _listed(db, jid) == urls

    _requeue(db, jid)  # Retry: the next run adopts the batch, so its copies are in use
    assert _listed(db, jid) == []
    _cancel(db, jid)  # ... then Cancel before any worker picked the job up
    assert _listed(db, jid) == urls
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED" and batch.remote_finished_at is not None and batch.timeout_s
    assert {c.cleanup_status for c in _copies(db, batch.batch_id)} == {"DELETED"}
    assert _count(fake_dir, "kernels", "delete") == 1 and _count(fake_dir, "datasets", "delete") == 1
    assert _listed(db) == []
    with db() as s:
        assert gpu_hours_used(s) < batch.timeout_s / 3600  # the real span now, not the full timeout


def test_a_cancelled_jobs_open_batch_waits_for_its_kernel_to_stop(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I1/S20: the sweep closes a CANCELLED job's open batch, but deletes nothing while the kernel runs."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    _requeue(db, jid)
    _cancel(db, jid)
    monkeypatch.setattr(KaggleClient, "status", lambda *_a, **_k: KernelState.RUNNING)
    assert sweep_remote_cleanup(db, ks) == []
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED" and batch.remote_finished_at is None
    copies = _copies(db, batch.batch_id)
    assert all(c.cleanup_status == "PENDING" and c.retention_note for c in copies)
    assert _count(fake_dir, "kernels", "delete") == 0
    assert _listed(db, jid) == _urls(batch.batch_id[:12])
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(batch.timeout_s / 3600)


def test_retryable_failures_in_a_row_leave_the_upload_listed_for_a_retry(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I1: three Retryable failures in a row fail the job with its batch still open (EXPORTED): the
    uploaded dataset is listed at once, and a Retry adopts the batch and deletes it after the import."""
    real = KaggleClient.wait_dataset_ready

    def unreachable(self: KaggleClient, ref: str, **_kw: Any) -> None:
        raise KaggleTransient("Kaggle is unreachable right now; will retry.")

    monkeypatch.setattr(KaggleClient, "wait_dataset_ready", unreachable)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert [r.status for r in _tts_runs(db, jid)] == ["FAILED"] * ks.stage_max_attempts
    (batch,) = _batches(db, jid)
    assert batch.status == "EXPORTED"
    url = f"https://www.kaggle.com/datasets/tester/vs-in-{batch.batch_id[:12]}"
    assert _listed(db, jid) == [url]

    monkeypatch.setattr(KaggleClient, "wait_dataset_ready", real)
    _requeue(db, jid)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    (again,) = _batches(db, jid)
    assert again.batch_id == batch.batch_id and again.status == "IMPORTED"
    assert {c.cleanup_status for c in _copies(db, batch.batch_id)} == {"DELETED"}
    assert _listed(db, jid) == []


def test_pending_cleanup_is_derived_from_batch_and_job_state(db: sessionmaker[Session]) -> None:
    """I1(a): the listing never depends on `retention_note`. A copy is listed when its batch is closed or
    its job is not RUNNING/QUEUED; an open batch of a running or queued job is in use. Each URL once."""
    with db() as s:
        jobs: dict[str, str] = {}
        for status in ("RUNNING", "QUEUED", "FAILED", "CANCELLED", "COMPLETED"):
            job = Job(
                status=status, source_type="upload", original_filename="a.mp4", source_language="tr",
                target_language="en", idempotency_key=f"k-{status}",
            )  # fmt: skip
            s.add(job)
            s.flush()
            jobs[status] = job.id
        expected: list[str] = []
        for job_status, batch_status in [
            ("RUNNING", "SUBMITTED"),
            ("QUEUED", "EXPORTED"),
            ("RUNNING", "FAILED"),
            ("QUEUED", "IMPORTED"),
            ("FAILED", "SUBMITTED"),
            ("CANCELLED", "EXPORTED"),
            ("COMPLETED", "SUBMITTED"),
        ]:
            b = _batch_row(jobs[job_status], batch_status)
            s.add(b)
            s.flush()
            name = f"{job_status.lower()}-{batch_status.lower()}"
            for kind, ref in (
                ("input_dataset", f"tester/vs-in-{name}"),
                ("notebook", f"tester/vs-run-{name}"),
                ("output_version", f"tester/vs-run-{name}"),
            ):
                s.add(RemoteCopy(batch_id=b.batch_id, platform="kaggle", remote_object_id=ref, kind=kind,
                                 cleanup_status="PENDING"))  # fmt: skip
            s.add(RemoteCopy(batch_id=b.batch_id, platform="kaggle", remote_object_id=f"tester/gone-{name}",
                             kind="input_dataset", cleanup_status="DELETED"))  # fmt: skip
            s.flush()
            if batch_status not in ("SUBMITTED", "EXPORTED") or job_status not in ("RUNNING", "QUEUED"):
                expected += _urls(name)
        s.commit()
        assert kaggle_batches.pending_cleanup_urls(s) == expected
        assert kaggle_batches.pending_cleanup_urls(s, job_id=jobs["FAILED"]) == _urls("failed-submitted")
        assert kaggle_batches.pending_cleanup_urls(s, job_id=jobs["RUNNING"]) == _urls("running-failed")


def test_a_completed_jobs_orphaned_open_batch_is_superseded(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I1: a job that failed with its batch open and then completed on another input (a code change in
    between) never adopts that batch again: the sweep closes it as SUPERSEDED and cleans it up (S20)."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "rate_limited")
    monkeypatch.setattr(remote_tts, "GIVE_UP_S", 0.3)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    (old,) = _batches(db, jid)
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "ok")
    _requeue(db, jid)
    monkeypatch.setattr(RemoteTtsStage, "version", 2)  # another input hash: a new batch
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 2
    assert {b.batch_id: b.status for b in _batches(db, jid)}[old.batch_id] == "SUBMITTED"
    assert _listed(db, jid) == _urls(old.batch_id[:12])
    assert sweep_remote_cleanup(db, ks) == [old.batch_id]
    gone = {b.batch_id: b for b in _batches(db, jid)}[old.batch_id]
    assert gone.status == "SUPERSEDED" and gone.remote_finished_at is not None
    assert {c.cleanup_status for c in _copies(db, old.batch_id)} == {"DELETED"}
    assert _listed(db) == []


def test_an_interrupted_dubber_run_lists_its_batch_and_resumes_it(
    db: sessionmaker[Session],
    ks: Settings,
    fake_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """I1: Ctrl-C of `dubber run` while Kaggle runs must not leave the job RUNNING forever with its batch
    unlisted. The job fails as interrupted (its batch stays open and listed); running the same command
    again adopts the kernel instead of pushing a second one."""
    import dubber.cli as cli

    monkeypatch.setattr(cli, "build_stage_registry", lambda _s: _stages())
    monkeypatch.setattr(cli, "job_pipeline", lambda _j, _s: PIPE)
    monkeypatch.setenv("KAGGLE_USERNAME", "tester")
    monkeypatch.setenv("KAGGLE_POLL_S", "0.01")
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    real = KaggleClient.status

    def stop_after_first_poll(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        real(self, ref, log_path=log_path)
        raise KeyboardInterrupt

    monkeypatch.setattr(KaggleClient, "status", stop_after_first_poll)
    video = make_video(tmp_path / "v.mp4", seconds=4.0)
    assert cli.main(["run", "--input", str(video), "--confirm-consent"]) == 130
    with db() as s:
        (job,) = s.scalars(select(Job)).all()
    assert (job.status, job.error_type) == ("FAILED", "Interrupted")
    assert [(r.status, r.error_type) for r in _tts_runs(db, job.id)] == [("FAILED", "Interrupted")]
    (batch,) = _batches(db, job.id)
    assert batch.status == "SUBMITTED"
    assert _listed(db, job.id) == _urls(batch.batch_id[:12])

    monkeypatch.setattr(KaggleClient, "status", real)
    capsys.readouterr()
    cli.main(["run", "--input", str(video), "--confirm-consent"])  # 1: these three stages render nothing
    assert _job_row(db, job.id).status == "COMPLETED"
    assert _count(fake_dir, "kernels", "push") == 1
    (batch,) = _batches(db, job.id)
    assert batch.status == "IMPORTED" and _listed(db) == []


def _crash_before_submitted(
    db: sessionmaker[Session], ks: Settings, jid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run until the push returned, then die before the batch is marked SUBMITTED; release the job."""
    real = remote_tts.record_remote_run

    def crash(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_tts, "record_remote_run", crash)
    with pytest.raises(KeyboardInterrupt):
        _run(db, ks, jid)
    monkeypatch.setattr(remote_tts, "record_remote_run", real)
    abandon_job(db, ks, jid, "w1", requeue=True)


def test_adoption_waits_out_a_404_right_after_the_push(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minor 1: a kernel can be invisible for a moment after its push; within NOT_FOUND_GRACE_S of the
    push a 404 does not prove that nothing reached Kaggle."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    _crash_before_submitted(db, ks, jid, monkeypatch)
    (batch,) = _batches(db, jid)
    assert batch.status == "EXPORTED" and "push_started_at" in batch.setup_metrics
    real = KaggleClient.status
    misses: list[int] = []

    def not_visible_yet(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        if len(misses) < 2:
            misses.append(1)
            raise KaggleNotFound("Kaggle command failed: kernels status.")
        return real(self, ref, log_path=log_path)

    monkeypatch.setattr(KaggleClient, "status", not_visible_yet)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert len(misses) == 2 and _count(fake_dir, "kernels", "push") == 1


def test_adoption_pushes_once_the_grace_has_passed(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash during a push that never reached Kaggle: after the grace a 404 means push."""
    monkeypatch.setattr(kaggle_batches, "NOT_FOUND_GRACE_S", 0.2)
    jid = _job(db, ks, tmp_path)
    real = KaggleClient.push_kernel

    def die_before_sending(
        self: KaggleClient, folder: Path, timeout_s: int, *, log_path: Path | None = None
    ) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(KaggleClient, "push_kernel", die_before_sending)
    with pytest.raises(KeyboardInterrupt):
        _run(db, ks, jid)
    monkeypatch.setattr(KaggleClient, "push_kernel", real)
    abandon_job(db, ks, jid, "w1", requeue=True)
    (batch,) = _batches(db, jid)
    assert batch.status == "EXPORTED" and "push_started_at" in batch.setup_metrics
    # ~0.5 h timeout: charging this batch's possible earlier push as well as its push now would refuse
    tight = ks.model_copy(update={"kaggle_gpu_budget_hours": 0.8})
    assert _run(db, tight, jid) == JobStatus.COMPLETED
    assert _count(fake_dir, "kernels", "push") == 1


def test_in_run_sweep_only_touches_this_job(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minor 5: a run's own sweep is scoped to its job; other jobs wait for the worker-start sweep."""
    real = RemoteTtsStage.after_success
    monkeypatch.setattr(RemoteTtsStage, "after_success", lambda *_a: None)
    first = _job(db, ks, tmp_path)
    assert _run(db, ks, first) == JobStatus.COMPLETED
    monkeypatch.setattr(RemoteTtsStage, "after_success", real)
    second = upload_job(db, ks, make_video(tmp_path / "w.mp4", seconds=5.0))
    assert second != first
    assert _run(db, ks, second) == JobStatus.COMPLETED
    (left,) = _batches(db, first)
    assert left.status == "SUBMITTED"
    assert [b.status for b in _batches(db, second)] == ["IMPORTED"]
    assert sweep_remote_cleanup(db, ks) == [left.batch_id]


def test_queue_metrics_record_the_last_poll(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minor 6: polled_at moves on every (throttled) poll, also while the state stays the same."""
    jid = _job(db, ks, tmp_path)
    states = iter([KernelState.QUEUED, KernelState.QUEUED, KernelState.QUEUED, KernelState.COMPLETE])
    seen: list[dict[str, Any]] = []

    def scripted(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> KernelState:
        with db() as s:
            batch = s.scalars(select(RemoteBatch).where(RemoteBatch.job_id == jid)).one()
            seen.append(dict(batch.queue_metrics))
        return next(states)

    monkeypatch.setattr(KaggleClient, "status", scripted)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    before_last = seen[3]  # after three QUEUED polls
    assert before_last["kernel_state"] == "queued"
    assert datetime.fromisoformat(before_last["polled_at"]) > datetime.fromisoformat(
        before_last["updated_at"]
    )
    (batch,) = _batches(db, jid)
    assert datetime.fromisoformat(batch.queue_metrics["polled_at"]) >= datetime.fromisoformat(
        before_last["polled_at"]
    )


def test_cleanup_keeps_the_job_lease_fresh(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minor 3: after_success runs without a heartbeat; Job.updated_at is bumped before each delete."""
    jid = _job(db, ks, tmp_path)
    marks: dict[str, datetime] = {}

    def job_updated_at() -> datetime:
        with db() as s:
            value = s.scalar(select(Job.updated_at).where(Job.id == jid))
        assert value is not None
        return value

    real_mark = kaggle_batches.mark_imported
    real_kernel, real_dataset = KaggleClient.delete_kernel, KaggleClient.delete_dataset

    def slow_mark(*a: Any, **k: Any) -> None:
        real_mark(*a, **k)
        time.sleep(0.05)
        marks["imported"] = utcnow()

    def slow_kernel_delete(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> bool:
        marks["kernel_seen"] = job_updated_at()
        out = real_kernel(self, ref, log_path=log_path)
        time.sleep(0.05)
        marks["kernel_done"] = utcnow()
        return out

    def dataset_delete(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> bool:
        marks["dataset_seen"] = job_updated_at()
        return real_dataset(self, ref, log_path=log_path)

    monkeypatch.setattr(kaggle_batches, "mark_imported", slow_mark)
    monkeypatch.setattr(KaggleClient, "delete_kernel", slow_kernel_delete)
    monkeypatch.setattr(KaggleClient, "delete_dataset", dataset_delete)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert marks["kernel_seen"] > marks["imported"]  # bumped before the first delete
    assert marks["dataset_seen"] > marks["kernel_done"]  # and again between deletes


def test_unknown_skip_reason_is_kept_as_tts_failed(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S21: only SkipReason values are stored; anything else becomes tts_failed."""
    monkeypatch.setenv("FAKE_KAGGLE_RESULT_FACTORY", FACTORY + "make_odd_skip_result")
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.COMPLETED
    assert [(sg.dub_status, sg.skip_reason) for sg in _segments(db, jid)] == [
        ("KEPT_ORIGINAL", "tts_failed"),
        ("KEPT_ORIGINAL", "too_short"),
    ]
    assert SkipReason("too_short") == SkipReason.TOO_SHORT


# --- follow-up (S23) ------------------------------------------------------------------------------------


def _stderr(ks: Settings, jid: str, attempt: int = 1) -> str:
    p = JobPaths(ks.data_dir, jid).root / f"runs/GENERATING_TTS/{attempt}/stderr.log"
    return p.read_text() if p.exists() else ""


def _charged_until_stopped(db: sessionmaker[Session], ks: Settings, jid: str) -> None:
    """A batch whose kernel version may exist: listed with URLs and charged its full timeout until a
    sweep sees the kernel stop; then deleted and charged the real span."""
    (batch,) = _batches(db, jid)
    assert batch.execution_host == "kaggle" and batch.submitted_at is not None
    assert batch.remote_finished_at is None and batch.timeout_s
    copies = _copies(db, batch.batch_id)
    assert copies and all(c.cleanup_status == "PENDING" and c.retention_note for c in copies)
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(batch.timeout_s / 3600)
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]  # the fake kernel is COMPLETE
    (batch,) = _batches(db, jid)
    assert batch.remote_finished_at is not None
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))


def test_unsaved_failure_log_keeps_copies_until_a_sweep_saves_it(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S23 #1: deleting the kernel loses its log, so copies stay until the log is saved."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    monkeypatch.setattr(remote_tts, "LOG_GIVE_UP_S", 0.2, raising=False)
    real = KaggleClient.download_output

    def unreachable(self: KaggleClient, ref: str, dest: Path, *, log_path: Path | None = None) -> None:
        raise KaggleTransient("Kaggle is unreachable right now; will retry.")

    monkeypatch.setattr(KaggleClient, "download_output", unreachable)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_message == "The Kaggle run failed; see runs/GENERATING_TTS/1/stderr.log."
    assert "fake log" not in _stderr(ks, jid)
    (batch,) = _batches(db, jid)
    assert batch.status == "FAILED"
    assert all(c.cleanup_status == "PENDING" and c.retention_note for c in _copies(db, batch.batch_id))
    assert _count(fake_dir, "kernels", "delete") == 0

    monkeypatch.setattr(KaggleClient, "download_output", real)
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]
    assert "fake log" in _stderr(ks, jid)  # saved first, then deleted
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    calls = [c[:2] for c in _calls(fake_dir)]
    assert calls.index(["kernels", "output"]) < calls.index(["kernels", "delete"])


def test_kaggle_side_cancel_saves_the_log_before_cleanup(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(KaggleClient, "status", lambda self, ref, *, log_path=None: KernelState.CANCELLED)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_message == remote_tts.KAGGLE_CANCELLED_MESSAGE
    assert "fake log" in _stderr(ks, jid)
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED"
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    calls = [c[:2] for c in _calls(fake_dir)]
    assert calls.index(["kernels", "output"]) < calls.index(["kernels", "delete"])


def test_cancel_during_the_adoption_grace_is_charged(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S23 #2 (New #3): a batch whose push may have reached Kaggle is charged even if it never became
    SUBMITTED: closing it carries push_started_at into submitted_at."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "queued_then_complete")
    jid = _job(db, ks, tmp_path)
    _crash_before_submitted(db, ks, jid, monkeypatch)

    def cancel_while_invisible(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> Any:
        with db() as s:
            s.execute(update(Job).where(Job.id == jid).values(status="CANCELLED"))
            s.commit()
        raise KaggleNotFound("Kaggle command failed: kernels status.")

    monkeypatch.setattr(KaggleClient, "status", cancel_while_invisible)
    assert _run(db, ks, jid) == JobStatus.CANCELLED
    monkeypatch.undo()
    (batch,) = _batches(db, jid)
    assert batch.status == "CANCELLED"
    pushed = datetime.fromisoformat(batch.setup_metrics["push_started_at"])
    assert batch.submitted_at == pushed and batch.execution_host == "kaggle"
    assert batch.remote_finished_at is None and batch.timeout_s
    with db() as s:
        assert gpu_hours_used(s) == pytest.approx(batch.timeout_s / 3600)


def test_fatal_push_after_a_pushed_version_is_charged_until_it_stops(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S23 #3: once a push went through (here: accepted, dataset not attached), a later Fatal must not
    delete at once; the version may run."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_race")
    real = KaggleClient.push_kernel
    pushes: list[int] = []

    def second_push_fails(
        self: KaggleClient, folder: Path, timeout_s: int, *, log_path: Path | None = None
    ) -> str:
        pushes.append(1)
        if len(pushes) == 1:
            return real(self, folder, timeout_s, log_path=log_path)  # NotReady: a version exists
        raise Fatal("Kaggle command failed: kernels push.")

    monkeypatch.setattr(KaggleClient, "push_kernel", second_push_fails)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert len(pushes) == 2 and _job_row(db, jid).error_message == "Kaggle command failed: kernels push."
    assert _batches(db, jid)[0].status == "FAILED"
    _charged_until_stopped(db, ks, jid)


def test_push_accepted_with_a_dead_dataset_is_charged_until_it_stops(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S23 #3: Kaggle accepted the push but reports its dataset source failed: the version exists."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "dataset_race")
    real = KaggleClient.dataset_status
    seen: list[int] = []

    def fails_after_the_push(self: KaggleClient, ref: str, *, log_path: Path | None = None) -> str:
        seen.append(1)
        return real(self, ref, log_path=log_path) if len(seen) == 1 else "failed"

    monkeypatch.setattr(KaggleClient, "dataset_status", fails_after_the_push)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    assert _job_row(db, jid).error_message == "The Kaggle dataset for this run is missing or failed."
    assert _count(fake_dir, "kernels", "push") == 1
    _charged_until_stopped(db, ks, jid)


# --- follow-up 2 (S24): the failure-log retry is bounded ---------------------------------------------

GAVE_UP_NOTE = "The Kaggle log could not be downloaded; the remote copies were deleted without it."


def _failed_run_without_log(
    db: sessionmaker[Session], ks: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, RemoteBatch, list[int]]:
    """A Kaggle ERROR whose output can never be downloaded; returns (job, batch, download attempts)."""
    monkeypatch.setenv("FAKE_KAGGLE_MODE", "error")
    monkeypatch.setattr(remote_tts, "LOG_GIVE_UP_S", 0.2)
    tries: list[int] = []

    def unreachable(self: KaggleClient, ref: str, dest: Path, *, log_path: Path | None = None) -> None:
        tries.append(1)
        raise KaggleTransient("Kaggle is unreachable right now; will retry.")

    monkeypatch.setattr(KaggleClient, "download_output", unreachable)
    jid = _job(db, ks, tmp_path)
    assert _run(db, ks, jid) == JobStatus.FAILED
    (batch,) = _batches(db, jid)
    tries.clear()  # the run's own (patient) attempts do not count against the sweep's three
    return jid, batch, tries


def _age_batch(
    db: sessionmaker[Session], batch_id: str, *, log_try_h: float = 0, closed_h: float = 0
) -> None:
    with db() as s:
        batch = s.get(RemoteBatch, batch_id)
        assert batch is not None and batch.remote_finished_at is not None
        if log_try_h:
            batch.setup_metrics = {
                **batch.setup_metrics,
                "log_last_try_at": (utcnow() - timedelta(hours=log_try_h)).isoformat(),
            }
        if closed_h:
            batch.remote_finished_at = utcnow() - timedelta(hours=closed_h)
        s.commit()


def test_a_log_that_never_downloads_is_given_up_after_three_tries(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S24: D-106 minimal retention outweighs a debug log: three hourly tries, then delete without it."""
    jid, batch, tries = _failed_run_without_log(db, ks, tmp_path, monkeypatch)
    assert "the cleanup sweep will try to add it here" in _stderr(ks, jid)
    for n in (1, 2, 3):
        if n > 1:
            _age_batch(db, batch.batch_id, log_try_h=2)  # past the hourly throttle
        handled = sweep_remote_cleanup(db, ks)
        assert len(tries) == n
        if n < 3:
            assert handled == []
            assert all(c.cleanup_status == "PENDING" for c in _copies(db, batch.batch_id))
    assert handled == [batch.batch_id]
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    assert GAVE_UP_NOTE in _stderr(ks, jid)
    (batch,) = _batches(db, jid)
    assert "log_to" not in batch.setup_metrics and batch.setup_metrics["log_tries"] == 3
    assert sweep_remote_cleanup(db, ks) == [] and len(tries) == 3  # nothing left to try


def test_log_retries_are_throttled_to_once_an_hour(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _jid, batch, tries = _failed_run_without_log(db, ks, tmp_path, monkeypatch)
    assert sweep_remote_cleanup(db, ks) == [] and len(tries) == 1
    assert sweep_remote_cleanup(db, ks) == [] and len(tries) == 1  # within the hour: no `kernels output`
    assert all(c.cleanup_status == "PENDING" and c.retention_note for c in _copies(db, batch.batch_id))


def test_a_log_is_given_up_a_day_after_the_batch_closed(
    db: sessionmaker[Session], ks: Settings, fake_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jid, batch, tries = _failed_run_without_log(db, ks, tmp_path, monkeypatch)
    _age_batch(db, batch.batch_id, closed_h=25)
    assert sweep_remote_cleanup(db, ks) == [batch.batch_id]
    assert tries == []  # past the day: no further try
    assert all(c.cleanup_status == "DELETED" for c in _copies(db, batch.batch_id))
    assert GAVE_UP_NOTE in _stderr(ks, jid)

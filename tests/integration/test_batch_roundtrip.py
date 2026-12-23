"""Remote batch export, remote-run bookkeeping and hostile-bundle import (SPEC section 6.7)."""

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from dubber.batch import (
    ImportOutcome,
    ImportRejected,
    export_batch,
    import_result,
    record_remote_run,
    snapshot_hash,
    validate_and_stage,
)
from dubber.cli import main
from dubber.config import Settings
from dubber.db.models import (
    Artifact,
    Job,
    JobStatus,
    RemoteBatch,
    RemoteCopy,
    Segment,
    SegmentOverride,
    StageRun,
    StageRunStatus,
)
from dubber.errors import Fatal
from dubber.hashing import code_identity, input_hash, sha256_file
from dubber.stages import Stage
from dubber.storage import JobPaths
from mocks.echo_executor import IDENTITY, MIB, make_result
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

STAGE = Stage.TRANSCRIBING
INPUTS = {"source_16k_mono": b"RIFF-not-really-a-wav-" * 64, "probe": b'{"streams": [], "format": {}}'}
BATCH_FILES = {"request.json", "input-manifest.json", "input.zip"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_job(db: sessionmaker[Session], settings: Settings) -> str:
    """A job whose earlier stage produced two small artifacts (rows plus files)."""
    with db() as s:
        job = Job(
            status=JobStatus.RUNNING.value,
            source_type="upload",
            original_filename="a.mp4",
            source_language="tr",
            target_language="en",
            idempotency_key=uuid4().hex,
            config_snapshot={"quiet_lufs": -40.0, "pause_after_translation": True},
        )
        s.add(job)
        s.flush()
        run = StageRun(
            job_id=job.id,
            stage=Stage.EXTRACTING_AUDIO.value,
            attempt=1,
            status=StageRunStatus.SUCCEEDED.value,
            input_hash="0" * 64,
        )
        s.add(run)
        s.flush()
        root = JobPaths(settings.data_dir, job.id).root
        for name, data in INPUTS.items():
            rel = f"audio/{name}.bin"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
            s.add(
                Artifact(
                    job_id=job.id,
                    stage_run_id=run.id,
                    kind="audio",
                    name=name,
                    path=rel,
                    sha256=_sha(data),
                    size=len(data),
                )
            )
        s.commit()
        return job.id


@pytest.fixture
def job_id(db: sessionmaker[Session], settings: Settings) -> str:
    return _make_job(db, settings)


def _paths(settings: Settings, job_id: str) -> JobPaths:
    return JobPaths(settings.data_dir, job_id)


def _export(db: sessionmaker[Session], settings: Settings, job_id: str) -> tuple[RemoteBatch, Path]:
    batch = export_batch(db, settings, job_id, STAGE, list(INPUTS))
    return batch, _paths(settings, job_id).batches_dir / batch.batch_id


def _state(db: sessionmaker[Session], settings: Settings, job_id: str) -> tuple[int, int, dict[str, str]]:
    """Row counts plus every file under the job root with its hash."""
    with db() as s:
        runs = s.scalar(select(func.count()).select_from(StageRun)) or 0
        arts = s.scalar(select(func.count()).select_from(Artifact)) or 0
    root = _paths(settings, job_id).root
    files = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}
    return runs, arts, files


def _batch_row(db: sessionmaker[Session], batch_id: str) -> RemoteBatch:
    with db() as s:
        row = s.get(RemoteBatch, batch_id)
        assert row is not None
        return row


def _assert_rejected(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    batch_id: str,
    result_zip: Path,
    code: str,
) -> None:
    runs_dir = _paths(settings, job_id).runs_dir

    def runs_files() -> set[Path]:
        return {p for p in runs_dir.rglob("*") if p.is_file()} if runs_dir.exists() else set()

    before = _state(db, settings, job_id)
    runs_before = runs_files()
    with pytest.raises(ImportRejected) as ei:
        import_result(db, settings, job_id, batch_id, result_zip)
    assert ei.value.code == code
    assert ei.value.user_message
    assert _state(db, settings, job_id) == before  # no StageRun/Artifact rows, no file changes
    assert runs_files() == runs_before
    bdir = _paths(settings, job_id).batches_dir / batch_id
    if bdir.exists():
        assert not list(bdir.glob("staging-*"))


# --- export and remote-run bookkeeping ---------------------------------------------------------


def test_export_writes_request_manifest_and_zip(
    db: sessionmaker[Session], settings: Settings, job_id: str
) -> None:
    batch, bdir = _export(db, settings, job_id)
    assert len(batch.batch_id) == 32 and int(batch.batch_id, 16) >= 0
    assert {p.name for p in bdir.iterdir()} == BATCH_FILES

    request = json.loads((bdir / "request.json").read_text(encoding="utf-8"))
    assert set(request) == {
        "schema_version",
        "job_id",
        "batch_id",
        "stage",
        "attempt",
        "stage_version",
        "input_hash",
        "snapshot_hash",
        "code_identity",
        "config",
        "inputs",
    }
    assert request["schema_version"] == 1
    assert request["job_id"] == job_id and request["batch_id"] == batch.batch_id
    assert request["stage"] == STAGE.value and request["attempt"] == 1 and request["stage_version"] == 1
    assert request["code_identity"] == code_identity()
    assert request["inputs"] == [
        {"name": n, "rel_path": f"inputs/{n}", "bytes": len(d), "sha256": _sha(d)} for n, d in INPUTS.items()
    ]
    with db() as s:
        job = s.get(Job, job_id)
        assert job is not None
        snap = snapshot_hash(s, job_id, STAGE)
        config = dict(job.config_snapshot)
    assert request["snapshot_hash"] == snap and request["config"] == config
    assert request["input_hash"] == input_hash(
        STAGE.value,
        1,
        {n: _sha(d) for n, d in INPUTS.items()},
        config,
        code_identity(),
        {"snapshot_hash": snap},
    )

    with zipfile.ZipFile(bdir / "input.zip") as zf:
        assert [i.filename for i in zf.infolist()] == [f"inputs/{n}" for n in INPUTS]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        for n, d in INPUTS.items():
            assert zf.read(f"inputs/{n}") == d

    manifest_raw = (bdir / "input-manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    assert manifest == {
        "schema_version": 1,
        "job_id": job_id,
        "batch_id": batch.batch_id,
        "entries": request["inputs"],
    }

    row = _batch_row(db, batch.batch_id)
    assert row.status == "EXPORTED" and row.schema_version == 1 and row.stage_run_id is None
    assert row.snapshot_hash == snap
    assert row.input_manifest_sha256 == _sha(manifest_raw)


def test_export_attempt_follows_existing_stage_runs(
    db: sessionmaker[Session], settings: Settings, job_id: str
) -> None:
    with db() as s:
        s.add(StageRun(job_id=job_id, stage=STAGE.value, attempt=4, status=StageRunStatus.FAILED.value))
        s.commit()
    _, bdir = _export(db, settings, job_id)
    assert json.loads((bdir / "request.json").read_text(encoding="utf-8"))["attempt"] == 5


def test_export_rejects_unknown_or_corrupt_input(
    db: sessionmaker[Session], settings: Settings, job_id: str
) -> None:
    with pytest.raises(Fatal):
        export_batch(db, settings, job_id, STAGE, ["probe", "no_such_artifact"])
    (_paths(settings, job_id).root / "audio/probe.bin").write_bytes(b"tampered")
    with pytest.raises(Fatal):
        export_batch(db, settings, job_id, STAGE, list(INPUTS))
    with db() as s:
        assert s.scalar(select(func.count()).select_from(RemoteBatch)) == 0
    batches = _paths(settings, job_id).batches_dir
    assert not batches.exists() or not list(batches.iterdir())


def test_record_remote_run(db: sessionmaker[Session], settings: Settings, job_id: str) -> None:
    batch, _ = _export(db, settings, job_id)
    record_remote_run(db, job_id, batch.batch_id, "kaggle", "owner/voxshift-echo", 3)
    row = _batch_row(db, batch.batch_id)
    assert row.status == "SUBMITTED"
    assert row.execution_host == "kaggle"
    assert row.remote_run_id == "owner/voxshift-echo" and row.remote_run_version == "3"
    assert row.submitted_at is not None
    with db() as s:
        copies = s.scalars(select(RemoteCopy).where(RemoteCopy.batch_id == batch.batch_id)).all()
    assert sorted(c.kind for c in copies) == ["notebook", "output_version"]
    assert all(c.cleanup_status == "PENDING" and c.platform == "kaggle" for c in copies)
    with db() as s:  # the model default is the same single canonical value
        s.add(
            RemoteCopy(batch_id=batch.batch_id, platform="kaggle", remote_object_id="x", kind="input_dataset")
        )
        s.commit()
        assert set(s.scalars(select(RemoteCopy.cleanup_status))) == {"PENDING"}
    assert all(c.remote_object_id == "owner/voxshift-echo" for c in copies)


# --- successful import -------------------------------------------------------------------------


def test_roundtrip_imports_and_registers_artifacts(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    record_remote_run(db, job_id, batch.batch_id, "kaggle", "owner/voxshift-echo", 1)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    stale = bdir / "staging-left-by-a-crash"  # imports are serialised per job, so this is stale
    stale.mkdir()
    (stale / "partial.bin").write_bytes(b"x")

    outcome = import_result(db, settings, job_id, batch.batch_id, result_zip)

    assert outcome == ImportOutcome("imported", ["echo_probe", "echo_source_16k_mono"])
    request = json.loads((bdir / "request.json").read_text(encoding="utf-8"))
    root = _paths(settings, job_id).root
    with db() as s:
        run = s.scalar(select(StageRun).where(StageRun.job_id == job_id, StageRun.stage == STAGE.value))
        assert run is not None
        assert run.status == StageRunStatus.SUCCEEDED.value and run.attempt == 1
        assert run.input_hash == request["input_hash"]
        assert run.effective_config == request["config"]
        assert run.worker_id == "remote:kaggle"
        assert run.started_at is not None and run.finished_at is not None
        arts = {a.name: a for a in s.scalars(select(Artifact).where(Artifact.stage_run_id == run.id))}
    assert set(arts) == {"echo_probe", "echo_source_16k_mono"}
    for name, data in INPUTS.items():
        a = arts[f"echo_{name}"]
        assert a.kind == "analysis"
        assert a.path == f"runs/{STAGE.value}/1/out/echo_{name}"
        assert (root / a.path).read_bytes() == data
        assert a.sha256 == _sha(data) and a.size == len(data)

    row = _batch_row(db, batch.batch_id)
    assert row.status == "IMPORTED" and row.stage_run_id == run.id and row.imported_at is not None
    with zipfile.ZipFile(result_zip) as zf:
        manifest_raw = zf.read("result-manifest.json")
    assert row.result_manifest_sha256 == _sha(manifest_raw)
    assert (bdir / "result-manifest.json").read_bytes() == manifest_raw
    assert sha256_file(bdir / "result.zip") == sha256_file(result_zip)
    assert not list(bdir.glob("staging-*"))
    exported = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert {"echo_probe", "echo_source_16k_mono"} <= {a["name"] for a in exported["artifacts"]}


def test_reimport_is_idempotent(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    first = make_result(bdir, tmp_path / "a" / "result.zip")
    assert import_result(db, settings, job_id, batch.batch_id, first).status == "imported"
    with db() as s:
        worker = s.scalar(select(StageRun.worker_id).where(StageRun.stage == STAGE.value))
    assert worker == "remote:import"
    before = _state(db, settings, job_id)
    row_before = _batch_row(db, batch.batch_id)

    again = import_result(db, settings, job_id, batch.batch_id, first)
    rebuilt = make_result(bdir, tmp_path / "b" / "result.zip")  # same content, different file
    third = import_result(db, settings, job_id, batch.batch_id, rebuilt)

    for outcome in (again, third):
        assert outcome == ImportOutcome("already_imported", ["echo_probe", "echo_source_16k_mono"])
    assert _state(db, settings, job_id) == before
    row = _batch_row(db, batch.batch_id)
    assert (row.status, row.imported_at, row.stage_run_id) == (
        row_before.status,
        row_before.imported_at,
        row_before.stage_run_id,
    )


def test_db_failure_removes_published_files(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dubber.batch.importer as importer

    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    before = _state(db, settings, job_id)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(importer, "_upsert_artifacts", boom)
    with pytest.raises(RuntimeError):
        import_result(db, settings, job_id, batch.batch_id, result_zip)
    assert _state(db, settings, job_id) == before
    assert not (_paths(settings, job_id).attempt_dir(STAGE, 1) / "out").exists()
    assert _batch_row(db, batch.batch_id).status == "EXPORTED"

    monkeypatch.undo()
    assert import_result(db, settings, job_id, batch.batch_id, result_zip).status == "imported"


def test_import_sets_aside_orphaned_outputs_left_by_a_crash(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    """A hard kill between linking outputs and the commit leaves unregistered files (ruling R29).

    No StageRun holds the attempt, so no Artifact can point into `out/`: it is moved aside, never
    deleted, and the new result (different bytes, as remote ML output usually is) is placed.
    """
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    attempt_dir = _paths(settings, job_id).attempt_dir(STAGE, 1)
    planted = {"echo_probe": b"different bytes from the killed import", "sub/partial.bin": b"partial"}
    for rel, data in planted.items():
        (attempt_dir / "out" / rel).parent.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "out" / rel).write_bytes(data)

    outcome = import_result(db, settings, job_id, batch.batch_id, result_zip)

    assert outcome == ImportOutcome("imported", ["echo_probe", "echo_source_16k_mono"])
    out = attempt_dir / "out"
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == {
        "echo_probe",
        "echo_source_16k_mono",
    }
    assert (out / "echo_probe").read_bytes() == INPUTS["probe"]
    aside = sorted(attempt_dir.glob("orphaned-*"))
    assert len(aside) == 1 and re.fullmatch(r"orphaned-[0-9a-f]{32}", aside[0].name)
    for rel, data in planted.items():
        assert (aside[0] / rel).read_bytes() == data
    aside_rel = aside[0].relative_to(_paths(settings, job_id).root).as_posix() + "/"
    with db() as s:
        paths = set(s.scalars(select(Artifact.path).where(Artifact.job_id == job_id)))
    assert not any(p.startswith(aside_rel) for p in paths)


def test_stale_attempt_leaves_existing_outputs_in_place(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    """When a StageRun holds the attempt its `out/` files may be registered: never move them (R29)."""
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    with db() as s:
        s.add(StageRun(job_id=job_id, stage=STAGE.value, attempt=1, status=StageRunStatus.SUCCEEDED.value))
        s.commit()
    out = _paths(settings, job_id).attempt_dir(STAGE, 1) / "out"
    out.mkdir(parents=True)
    (out / "echo_probe").write_bytes(b"owned by the local run")
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, "stale_attempt")
    assert (out / "echo_probe").read_bytes() == b"owned by the local run"
    assert not list(out.parent.glob("orphaned-*"))


def test_rejects_snapshot_edited_just_before_commit(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The snapshot is checked again inside the commit transaction, after the StageRun INSERT."""
    import dubber.batch.importer as importer

    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    real_check = importer._check_current

    def check_then_edit(*args: Any, **kwargs: Any) -> None:
        real_check(*args, **kwargs)  # passes: nothing was edited yet
        with db() as s:  # a local edit lands after the earlier check, before the commit
            seg = Segment(job_id=job_id, idx=0, src_start=0.0, src_end=1.0)
            s.add(seg)
            s.flush()
            s.add(SegmentOverride(job_id=job_id, segment_id=seg.id, seq=1, field="tgt_text", value="edited"))
            s.commit()

    monkeypatch.setattr(importer, "_check_current", check_then_edit)
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, "stale_snapshot")
    assert _batch_row(db, batch.batch_id).status == "EXPORTED"
    assert not (_paths(settings, job_id).attempt_dir(STAGE, 1) / "out").exists()
    assert not (bdir / "result.zip").exists() and not (bdir / "result-manifest.json").exists()


# --- rejections: batch state ---------------------------------------------------------------------


def test_rejects_unknown_batch(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    _assert_rejected(db, settings, job_id, uuid4().hex, result_zip, "batch_unknown")
    other_job = _make_job(db, settings)
    _assert_rejected(db, settings, other_job, batch.batch_id, result_zip, "batch_unknown")


@pytest.mark.parametrize("status", ["CANCELLED", "SUPERSEDED"])
def test_rejects_cancelled_batch(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, status: str
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    with db() as s:
        row = s.get(RemoteBatch, batch.batch_id)
        assert row is not None
        row.status = status
        s.commit()
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, "batch_cancelled")


def test_rejects_conflicting_reimport(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    import_result(db, settings, job_id, batch.batch_id, make_result(bdir, tmp_path / "a.zip"))
    other = make_result(bdir, tmp_path / "b.zip", mutate="alternate")
    _assert_rejected(db, settings, job_id, batch.batch_id, other, "conflicting_reimport")


def test_rejects_stale_snapshot_after_local_edit(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    with db() as s:
        seg = Segment(job_id=job_id, idx=0, src_start=0.0, src_end=1.0)
        s.add(seg)
        s.flush()
        s.add(SegmentOverride(job_id=job_id, segment_id=seg.id, seq=1, field="tgt_text", value="edited"))
        s.commit()
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, "stale_snapshot")


def test_rejects_stale_attempt_and_supersedes_batch(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    with db() as s:  # the stage ran locally after the export and took the attempt number
        s.add(StageRun(job_id=job_id, stage=STAGE.value, attempt=1, status=StageRunStatus.FAILED.value))
        s.commit()
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, "stale_attempt")
    assert _batch_row(db, batch.batch_id).status == "SUPERSEDED"


# --- rejections: hostile bundles -----------------------------------------------------------------


def _reject(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    mutate: str | None,
    code: str,
) -> Path:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip", mutate=mutate)
    _assert_rejected(db, settings, job_id, batch.batch_id, result_zip, code)
    return result_zip


def test_rejects_oversized_bundle(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    small = settings.model_copy(update={"batch_max_bytes": 64})
    _reject(db, small, job_id, tmp_path, None, "bundle_too_large")


def test_rejects_too_many_entries(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    few = settings.model_copy(update={"batch_max_entries": 3})
    _reject(db, few, job_id, tmp_path, None, "bundle_too_large")


def test_rejects_decompression_bomb(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    capped = settings.model_copy(update={"batch_max_uncompressed_bytes": MIB})
    bomb = _reject(db, capped, job_id, tmp_path, "bomb", "bundle_too_large")
    assert bomb.stat().st_size < 64 * 1024  # small on disk, 8 MiB inflated


def test_rejects_bomb_that_lies_about_its_size(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    capped = settings.model_copy(update={"batch_max_uncompressed_bytes": MIB})
    _reject(db, capped, job_id, tmp_path, "bomb_lying", "hash_mismatch")


def test_rejects_oversized_manifest(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    _reject(db, settings, job_id, tmp_path, "huge_manifest", "bundle_too_large")


def test_rejects_oversized_central_directory_before_parsing_it(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """zipfile reads the whole central directory into memory; bound it from the end record first."""
    import dubber.batch.importer as importer

    def no_parse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the central directory was parsed")

    few = settings.model_copy(update={"batch_max_entries": 10})  # 4 entries, ~60 KB directory
    batch, bdir = _export(db, few, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip", mutate="big_central_directory")
    monkeypatch.setattr(importer.zipfile, "ZipFile", no_parse)  # after building the bundle
    _assert_rejected(db, few, job_id, batch.batch_id, result_zip, "bundle_too_large")


def test_reimport_bounds_the_central_directory_before_parsing_it(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An IMPORTED batch reads the user's file directly; that read must be bounded the same way."""
    import dubber.batch.importer as importer

    def no_parse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the central directory was parsed")

    few = settings.model_copy(update={"batch_max_entries": 10})
    batch, bdir = _export(db, few, job_id)
    first = make_result(bdir, tmp_path / "a.zip")
    assert import_result(db, few, job_id, batch.batch_id, first).status == "imported"
    hostile = make_result(bdir, tmp_path / "b.zip", mutate="big_central_directory")
    monkeypatch.setattr(importer.zipfile, "ZipFile", no_parse)  # after building the bundle
    _assert_rejected(db, few, job_id, batch.batch_id, hostile, "bundle_too_large")
    assert _batch_row(db, batch.batch_id).status == "IMPORTED"


@pytest.mark.parametrize(
    "change", ["no_end_rec_data", "no_ecd_size", "short_record", "dict_record", "str_fields"]
)
def test_changed_zipfile_internals_fail_closed(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The pre-check uses zipfile's private end-record reader; if it changes, refuse readably."""
    import dubber.batch.importer as importer

    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    zf_module = importer.zipfile  # patched after building the bundle
    if change == "no_end_rec_data":
        monkeypatch.delattr(zf_module, "_EndRecData")
    elif change == "no_ecd_size":
        monkeypatch.delattr(zf_module, "_ECD_SIZE")
    elif change == "short_record":
        monkeypatch.setattr(zf_module, "_EndRecData", lambda _f: [])
    elif change == "dict_record":
        monkeypatch.setattr(zf_module, "_EndRecData", lambda _f: {})
    else:
        monkeypatch.setattr(zf_module, "_EndRecData", lambda _f: ["?"] * 10)
    before = _state(db, settings, job_id)

    with pytest.raises(Fatal) as ei:
        import_result(db, settings, job_id, batch.batch_id, result_zip)

    assert not isinstance(ei.value, ImportRejected)
    assert ei.value.user_message == importer.ZIP_SUPPORT_CHANGED
    assert _state(db, settings, job_id) == before
    assert not list(bdir.glob("staging-*"))
    assert _batch_row(db, batch.batch_id).status == "EXPORTED"


@pytest.mark.parametrize(
    "mutate", ["traversal", "absolute", "backslash", "drive_letter", "nul", "symlink", "output_outside"]
)
def test_rejects_unsafe_entries(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "unsafe_entry")


@pytest.mark.parametrize("mutate", ["duplicate", "duplicate_case", "path_conflict"])
def test_rejects_duplicate_entries(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "duplicate_entry")


@pytest.mark.parametrize("mutate", ["undeclared", "bad_manifest"])
def test_rejects_undeclared_entries(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "undeclared_entry")


@pytest.mark.parametrize("mutate", ["missing", "no_manifest", "no_result_json", "output_not_in_bundle"])
def test_rejects_missing_entries(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "missing_entry")


def test_rejects_a_file_that_is_not_a_zip(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, _ = _export(db, settings, job_id)
    junk = tmp_path / "result.zip"
    junk.write_bytes(b"this is not a zip file")
    _assert_rejected(db, settings, job_id, batch.batch_id, junk, "missing_entry")


@pytest.mark.parametrize("mutate", ["bad_hash", "bad_size", "corrupt"])
def test_rejects_size_or_hash_mismatch(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "hash_mismatch")


@pytest.mark.parametrize("mutate", [*(f"wrong_{f}" for f in IDENTITY), "bad_result_json", "steal_name"])
def test_rejects_identity_mismatch(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str
) -> None:
    _reject(db, settings, job_id, tmp_path, mutate, "identity_mismatch")


# --- engine identity and validate-and-stage -----------------------------------------------------


def test_export_uses_given_identity(db: sessionmaker[Session], settings: Settings, job_id: str) -> None:
    batch = export_batch(db, settings, job_id, STAGE, list(INPUTS), input_hash="ab" * 32, attempt=7)
    request = json.loads(
        (_paths(settings, job_id).batches_dir / batch.batch_id / "request.json").read_text(encoding="utf-8")
    )
    assert request["input_hash"] == "ab" * 32 and request["attempt"] == 7


@pytest.mark.parametrize(
    ("ih", "attempt"), [("ab" * 32, 0), ("AB" * 32, 1), ("ab" * 31, 1), ("zz" * 32, 1), ("ab" * 32, None)]
)
def test_export_rejects_bad_identity(
    db: sessionmaker[Session], settings: Settings, job_id: str, ih: str, attempt: int | None
) -> None:
    with pytest.raises(Fatal):
        export_batch(db, settings, job_id, STAGE, list(INPUTS), input_hash=ih, attempt=attempt)


def _counts(db: sessionmaker[Session]) -> tuple[int, int, int]:
    with db() as s:
        return tuple(  # type: ignore[return-value]
            s.scalar(select(func.count()).select_from(m)) or 0 for m in (StageRun, Artifact, RemoteBatch)
        )


def test_validate_and_stage_writes_no_rows(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip")
    before = _counts(db)
    staging = tmp_path / "stage"
    staged = validate_and_stage(settings, bdir, result_zip, staging)
    assert _counts(db) == before
    assert _batch_row(db, batch.batch_id).status == "EXPORTED"
    assert sorted(o.name for o in staged.outputs) == sorted(f"echo_{n}" for n in INPUTS)
    for o in staged.outputs:
        assert o.kind == "analysis" and o.path.is_file() and o.path.is_relative_to(staging)
        assert o.path.read_bytes() == INPUTS[o.name.removeprefix("echo_")]
    assert staged.result["job_id"] == job_id and staged.result["batch_id"] == batch.batch_id
    with zipfile.ZipFile(result_zip) as zf:
        assert staged.manifest_sha256 == _sha(zf.read("result-manifest.json"))


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        ("traversal", "unsafe_entry"),
        ("bad_hash", "hash_mismatch"),
        ("wrong_job_id", "identity_mismatch"),
    ],
)
def test_validate_and_stage_rejects_like_import(
    db: sessionmaker[Session], settings: Settings, job_id: str, tmp_path: Path, mutate: str, code: str
) -> None:
    batch, bdir = _export(db, settings, job_id)
    result_zip = make_result(bdir, tmp_path / "result.zip", mutate=mutate)
    staging = tmp_path / "stage"
    before = _counts(db)
    with pytest.raises(ImportRejected) as ei:
        validate_and_stage(settings, bdir, result_zip, staging)
    assert ei.value.code == code
    assert not staging.exists() or not any(staging.iterdir())
    assert _counts(db) == before
    with pytest.raises(ImportRejected) as ei2:  # the importer agrees
        import_result(db, settings, job_id, batch.batch_id, result_zip)
    assert ei2.value.code == code


# --- CLI -----------------------------------------------------------------------------------------


def test_cli_batch_commands(
    db: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    export_args = ["batch", "export", "--job", job_id, "--stage", STAGE.value, "--input", *INPUTS]
    assert main(export_args) == 0
    batch_id, bdir_text = capsys.readouterr().out.strip().splitlines()[-2:]
    bdir = Path(bdir_text)
    assert bdir == _paths(settings, job_id).batches_dir / batch_id and (bdir / "input.zip").is_file()

    run_args = ["--platform", "kaggle", "--run-id", "owner/voxshift-echo", "--version", "2"]
    assert main(["batch", "remote-run", "--job", job_id, "--batch", batch_id, *run_args]) == 0
    capsys.readouterr()
    assert _batch_row(db, batch_id).status == "SUBMITTED"

    result_zip = make_result(bdir, tmp_path / "result.zip")
    import_args = ["batch", "import", "--job", job_id, "--batch", batch_id, "--result", str(result_zip)]
    assert main(import_args) == 0
    out = capsys.readouterr().out
    assert out.startswith("imported") and "echo_probe" in out
    assert main(import_args) == 0
    assert capsys.readouterr().out.startswith("already_imported")

    assert main(export_args) == 0
    second_id, second_dir = capsys.readouterr().out.strip().splitlines()[-2:]
    bad = make_result(Path(second_dir), tmp_path / "bad.zip", mutate="traversal")
    assert main(["batch", "import", "--job", job_id, "--batch", second_id, "--result", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "unsafe_entry" in err and "unsafe path" in err

    assert main(["batch", "status", "--job", job_id]) == 0
    lines = capsys.readouterr().out.splitlines()
    first_line = next(line for line in lines if line.startswith(batch_id))
    second_line = next(line for line in lines if line.startswith(second_id))
    assert "IMPORTED" in first_line and STAGE.value in first_line and "kaggle" in first_line
    assert "EXPORTED" in second_line

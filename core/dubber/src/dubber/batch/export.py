"""Export a stage's declared inputs as a remote batch, and record its remote run (SPEC section 6.7)."""

import hashlib
import re
import shutil
import stat
import zipfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch.manifest import (
    INPUT_MANIFEST,
    INPUT_ZIP,
    INPUTS_PREFIX,
    OPEN_STATUSES,
    REQUEST,
    SCHEMA_VERSION,
    UNASSIGNED_HOST,
    BatchStatus,
    safe_name,
    snapshot_hash,
    write_json,
)
from dubber.config import Settings
from dubber.db.models import Artifact, CleanupStatus, Job, RemoteBatch, RemoteCopy, StageRun, utcnow
from dubber.errors import Fatal
from dubber.hashing import code_identity
from dubber.hashing import input_hash as compute_input_hash
from dubber.stages import Stage
from dubber.storage import JobPaths

_CHUNK = 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")


def _next_attempt(s: Session, job_id: str, stage: Stage) -> int:
    top = s.scalar(
        select(func.max(StageRun.attempt)).where(StageRun.job_id == job_id, StageRun.stage == stage.value)
    )
    return (top or 0) + 1


def _write_input_zip(
    dest: Path, root: Path, sources: list[tuple[str, str, str, int]]
) -> list[dict[str, Any]]:
    """Stream each input into an uncompressed zip, verifying its sha256 and size on the way."""
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, rel, sha, size in sources:
            src = (root / rel).resolve()
            if not src.is_relative_to(root) or not src.is_file():
                raise Fatal(f"Input artifact {name} is missing on disk; re-run the stage that produced it.")
            info = zipfile.ZipInfo(INPUTS_PREFIX + name)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.file_size = size  # lets zipfile choose ZIP64 headers up front for large inputs
            h = hashlib.sha256()
            n = 0
            with src.open("rb") as f, zf.open(info, "w") as out:
                while chunk := f.read(_CHUNK):
                    h.update(chunk)
                    n += len(chunk)
                    out.write(chunk)
            if n != size or h.hexdigest() != sha:
                raise Fatal(f"Input artifact {name} failed verification; re-run the stage that produced it.")
            entries.append({"name": name, "rel_path": INPUTS_PREFIX + name, "bytes": n, "sha256": sha})
    return entries


def export_batch(
    sf: sessionmaker[Session],
    settings: Settings,
    job_id: str,
    stage: Stage,
    inputs: list[str],
    *,
    stage_version: int = 1,
    input_hash: str | None = None,
    attempt: int | None = None,
) -> RemoteBatch:
    if (input_hash is None) != (attempt is None):
        raise Fatal("Give both the input hash and the attempt, or neither.")
    if input_hash is not None and (
        _HASH.fullmatch(input_hash) is None or attempt is None or type(attempt) is not int or attempt < 1
    ):
        raise Fatal("The input hash must be 64 lowercase hex characters and the attempt at least 1.")
    names = list(inputs)
    if len(set(names)) != len(names) or not all(safe_name(n) for n in names):
        raise Fatal("Batch inputs must be distinct artifact names.")
    paths = JobPaths(Path(settings.data_dir).resolve(), job_id)
    root = paths.root.resolve()
    with sf() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise Fatal("No such job.")
        found = {
            a.name: a
            for a in s.scalars(select(Artifact).where(Artifact.job_id == job_id, Artifact.name.in_(names)))
        }
        for n in names:
            if n not in found:
                raise Fatal(f"Unknown input artifact {n}.")
        snap = snapshot_hash(s, job_id, stage)
        if attempt is None:
            attempt = _next_attempt(s, job_id, stage)
        config = dict(job.config_snapshot)
        sources = [(n, found[n].path, found[n].sha256, found[n].size) for n in names]

    batch_id = uuid4().hex
    bdir = paths.batches_dir / batch_id
    bdir.mkdir(parents=True)
    try:
        entries = _write_input_zip(bdir / INPUT_ZIP, root, sources)
        identity = code_identity()
        ih = input_hash or compute_input_hash(
            stage.value,
            stage_version,
            {e["name"]: e["sha256"] for e in entries},
            config,
            identity,
            {"snapshot_hash": snap},
        )
        request = {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "batch_id": batch_id,
            "stage": stage.value,
            "attempt": attempt,
            "stage_version": stage_version,
            "input_hash": ih,
            "snapshot_hash": snap,
            "code_identity": identity,
            "config": config,
            "inputs": entries,
        }
        write_json(bdir / REQUEST, request)
        manifest_sha = write_json(
            bdir / INPUT_MANIFEST,
            {"schema_version": SCHEMA_VERSION, "job_id": job_id, "batch_id": batch_id, "entries": entries},
        )
        batch = RemoteBatch(
            batch_id=batch_id,
            job_id=job_id,
            stage_run_id=None,
            schema_version=SCHEMA_VERSION,
            snapshot_hash=snap,
            input_manifest_sha256=manifest_sha,
            execution_host=UNASSIGNED_HOST,
            status=BatchStatus.EXPORTED.value,
        )
        with sf() as s:  # file work is done; one short write transaction
            s.add(batch)
            s.commit()
    except BaseException:
        shutil.rmtree(bdir, ignore_errors=True)
        raise
    return batch


def record_remote_run(
    sf: sessionmaker[Session], job_id: str, batch_id: str, platform: str, run_id: str, version: int
) -> None:
    """Mark the batch SUBMITTED and track the remote copies that will need cleanup (SPEC 6.7 item 5)."""
    if not platform or not run_id or version < 1:
        raise Fatal("Give the platform, the remote run id and a version of at least 1.")
    ver = str(version)
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
        if batch is None or batch.job_id != job_id:
            raise Fatal("No such batch for this job.")
        res = s.execute(
            update(RemoteBatch)
            .where(RemoteBatch.batch_id == batch_id, RemoteBatch.status.in_(OPEN_STATUSES))
            .values(
                status=BatchStatus.SUBMITTED.value,
                execution_host=platform,
                remote_run_id=run_id,
                remote_run_version=ver,
                submitted_at=utcnow(),
            )
        )
        if res.rowcount != 1:  # type: ignore[attr-defined]
            s.rollback()
            raise Fatal("This batch was already imported, cancelled or superseded; it cannot be submitted.")
        known = {
            (c.platform, c.kind, c.remote_object_id, c.remote_object_version)
            for c in s.scalars(select(RemoteCopy).where(RemoteCopy.batch_id == batch_id))
        }
        for kind, obj_version in (("notebook", None), ("output_version", ver)):
            if (platform, kind, run_id, obj_version) not in known:
                s.add(
                    RemoteCopy(
                        batch_id=batch_id,
                        platform=platform,
                        remote_object_id=run_id,
                        remote_object_version=obj_version,
                        kind=kind,
                        cleanup_status=CleanupStatus.PENDING.value,
                    )
                )
        s.commit()

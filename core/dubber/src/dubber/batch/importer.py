"""Import a remote result bundle (SPEC section 6.7 item 3). The bundle is hostile input.

Every check runs before anything is published: the bundle is copied into a fresh staging directory,
its entries are vetted, and each declared file is extracted with real byte counting and sha256
verification. Only then are outputs moved (never overwriting) into `runs/<stage>/<attempt>/out/`
and the database updated in one short transaction. No write transaction is open during file work.
Rejections never echo entry contents or names.
"""

import fcntl
import hashlib
import json
import logging
import os
import shutil
import stat
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch.manifest import (
    _DAMAGED,
    ARTIFACT_KINDS,
    IDENTITY_FIELDS,
    OPEN_STATUSES,
    OUTPUTS_PREFIX,
    RESULT_JSON,
    RESULT_MANIFEST,
    RESULT_ZIP,
    SCHEMA_VERSION,
    BatchStatus,
    read_request,
    safe_name,
    safe_rel_path,
    snapshot_hash,
)
from dubber.config import Settings
from dubber.db.models import Artifact, RemoteBatch, StageRun, StageRunStatus, utcnow
from dubber.engine.manifest import export_manifest
from dubber.errors import Fatal
from dubber.hashing import sha256_file
from dubber.stages import Stage
from dubber.storage import JobPaths, publish

_log = logging.getLogger(__name__)

RejectCode = Literal[
    "batch_unknown",
    "batch_cancelled",
    "bundle_too_large",
    "unsafe_entry",
    "duplicate_entry",
    "undeclared_entry",
    "missing_entry",
    "hash_mismatch",
    "identity_mismatch",
    "stale_snapshot",
    "stale_attempt",
    "conflicting_reimport",
]

REJECT_MESSAGES: dict[RejectCode, str] = {
    "batch_unknown": "No such batch for this job.",
    "batch_cancelled": "This batch was cancelled or superseded; export a new batch.",
    "bundle_too_large": "The result bundle is too large.",
    "unsafe_entry": "The result bundle contains an unsafe path.",
    "duplicate_entry": "The result bundle contains duplicate or conflicting entries.",
    "undeclared_entry": "The result bundle contains files its manifest does not properly declare.",
    "missing_entry": "The result bundle is missing a required or declared file.",
    "hash_mismatch": "A file in the result bundle does not match its declared size or SHA-256.",
    "identity_mismatch": "The result does not match this batch (job, attempt, inputs, code or outputs).",
    "stale_snapshot": "The job was edited after this batch was exported; export a new batch.",
    "stale_attempt": "This stage ran again after the batch was exported; export a new batch.",
    "conflicting_reimport": "This batch was already imported with a different result.",
}

ZIP_SUPPORT_CHANGED = (
    "This Python version's zip support cannot be checked safely, so results cannot be imported."
)

JSON_CAP = 1024 * 1024  # result-manifest.json and result.json are read with this bound
_CHUNK = 1024 * 1024
_SMALL_CHUNK = 64 * 1024
_UNSUPPORTED_FLAGS = 0x01 | 0x20 | 0x40  # encrypted, compressed patch data, strong encryption
_ALLOWED_TYPES = (0, stat.S_IFREG, stat.S_IFDIR)  # entry types from the high bits of external_attr
_CD_BYTES_PER_ENTRY = 1024  # generous bound for one central-directory record (46 bytes + name + extra)
_ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError)
_HEX = frozenset("0123456789abcdef")


class ImportRejected(Fatal):
    def __init__(self, code: RejectCode) -> None:
        super().__init__(REJECT_MESSAGES[code])
        self.code: RejectCode = code


@dataclass(frozen=True)
class ImportOutcome:
    status: Literal["imported", "already_imported"]
    artifacts: list[str]


@dataclass(frozen=True)
class _Declared:
    size: int
    sha256: str


@dataclass(frozen=True)
class _Output:
    name: str
    kind: str
    rel_path: str  # "outputs/..."

    @property
    def parts(self) -> list[str]:
        return self.rel_path.split("/")


class _Budget:
    """Total decompressed bytes allowed for the whole bundle, counted from real output."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def take(self, n: int) -> None:
        self.left -= n
        if self.left < 0:
            raise ImportRejected("bundle_too_large")


class _BatchChanged(Exception):
    """The batch left EXPORTED/SUBMITTED while this import was validating."""


# --- the bundle ------------------------------------------------------------------------------------


def _check_size(result_zip: Path, limit: int) -> None:
    try:
        st = result_zip.stat()
    except OSError:
        raise Fatal("The result file was not found.") from None
    if not stat.S_ISREG(st.st_mode):
        raise Fatal("The result file is not a regular file.")
    if st.st_size > limit:
        raise ImportRejected("bundle_too_large")


def _bounded_copy(src: Path, dest: Path, limit: int) -> None:
    """Copy the bundle into staging so every later read sees the same bytes; stop past the limit."""
    n = 0
    with src.open("rb") as f, dest.open("xb") as out:
        while chunk := f.read(_CHUNK):
            n += len(chunk)
            if n > limit:
                raise ImportRejected("bundle_too_large")
            out.write(chunk)


def _directory_too_large(bundle: Path, max_entries: int) -> bool:
    """Whether the end record declares more entries or central-directory bytes than allowed.

    The central directory itself is not parsed. This uses zipfile's private end-record reader; if a
    Python update removes or reshapes it, the import refuses with a fixed message (fails closed)
    rather than skipping the bound.
    """
    try:
        with bundle.open("rb") as f:
            end = zipfile._EndRecData(f)  # type: ignore[attr-defined]
        if end is None:
            raise ImportRejected("missing_entry")
        total = end[zipfile._ECD_ENTRIES_TOTAL]  # type: ignore[attr-defined]
        cd_size = end[zipfile._ECD_SIZE]  # type: ignore[attr-defined]
        if type(total) is not int or type(cd_size) is not int:
            raise Fatal(ZIP_SUPPORT_CHANGED)
        return total > max_entries or cd_size > max_entries * _CD_BYTES_PER_ENTRY
    except (AttributeError, TypeError, LookupError):
        raise Fatal(ZIP_SUPPORT_CHANGED) from None


def _open_zip(bundle: Path, max_entries: int) -> zipfile.ZipFile:
    """Open the bundle, first bounding its central directory from the end record.

    zipfile reads and parses the whole central directory before infolist() can be counted, so a
    bundle that is mostly central directory would otherwise cost gigabytes of memory.
    """
    try:
        if _directory_too_large(bundle, max_entries):
            raise ImportRejected("bundle_too_large")
        return zipfile.ZipFile(bundle)
    except UnicodeDecodeError:  # a name flagged UTF-8 that is not
        raise ImportRejected("unsafe_entry") from None
    except (*_ZIP_ERRORS, ValueError):
        raise ImportRejected("missing_entry") from None


def _check_entries(zf: zipfile.ZipFile, max_entries: int) -> dict[str, zipfile.ZipInfo]:
    """Vet every entry name and type; return the file entries by exact name."""
    infos = zf.infolist()
    if len(infos) > max_entries:
        raise ImportRejected("bundle_too_large")
    files: dict[str, zipfile.ZipInfo] = {}
    folded: set[str] = set()
    parents: set[str] = set()
    for info in infos:
        name = info.orig_filename
        if name != info.filename:  # zipfile silently cut a NUL (or translated a separator)
            raise ImportRejected("unsafe_entry")
        is_dir = name.endswith("/")
        path = name[:-1] if is_dir else name
        if not safe_rel_path(path):
            raise ImportRejected("unsafe_entry")
        if ((info.external_attr >> 16) & 0o170000) not in _ALLOWED_TYPES:  # symlinks, devices, fifos
            raise ImportRejected("unsafe_entry")
        if info.flag_bits & _UNSUPPORTED_FLAGS:
            raise ImportRejected("unsafe_entry")
        if is_dir:
            continue  # directory entries are allowed and ignored
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ImportRejected("unsafe_entry")
        key = path.casefold()
        if key in folded:
            raise ImportRejected("duplicate_entry")
        folded.add(key)
        parents.update(p.as_posix() for p in PurePosixPath(key).parents if p.as_posix() != ".")
        files[path] = info
    if folded & parents:  # a file where another entry needs a directory
        raise ImportRejected("duplicate_entry")
    return files


def _read_capped(zf: zipfile.ZipFile, info: zipfile.ZipInfo, budget: _Budget) -> bytes:
    buf = bytearray()
    try:
        with zf.open(info) as f:
            while chunk := f.read(_SMALL_CHUNK):
                buf += chunk
                if len(buf) > JSON_CAP:
                    raise ImportRejected("bundle_too_large")
                budget.take(len(chunk))
    except _ZIP_ERRORS:
        raise ImportRejected("hash_mismatch") from None
    return bytes(buf)


def _parse_json(raw: bytes, code: RejectCode) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ImportRejected(code) from None


def _parse_manifest(raw: bytes) -> dict[str, _Declared]:
    doc = _parse_json(raw, "undeclared_entry")
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        raise ImportRejected("undeclared_entry")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise ImportRejected("undeclared_entry")
    declared: dict[str, _Declared] = {}
    folded: set[str] = set()
    for e in entries:
        if not isinstance(e, dict):
            raise ImportRejected("undeclared_entry")
        rel, size, sha = e.get("rel_path"), e.get("bytes"), e.get("sha256")
        if not isinstance(rel, str) or type(size) is not int or size < 0:
            raise ImportRejected("undeclared_entry")
        if not isinstance(sha, str) or len(sha) != 64 or not set(sha) <= _HEX:
            raise ImportRejected("undeclared_entry")
        if not safe_rel_path(rel):
            raise ImportRejected("unsafe_entry")
        if rel.casefold() in folded:
            raise ImportRejected("duplicate_entry")
        folded.add(rel.casefold())
        declared[rel] = _Declared(size, sha)
    return declared


def _extract(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, decl: _Declared, files_dir: Path, budget: _Budget
) -> None:
    """Stream one entry to staging; stop the moment it exceeds its declared size or the bundle budget."""
    dest = files_dir.joinpath(*info.orig_filename.split("/"))
    if not dest.resolve().is_relative_to(files_dir.resolve()):  # defence in depth; names are vetted
        raise ImportRejected("unsafe_entry")
    h = hashlib.sha256()
    n = 0
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, dest.open("xb") as out:
            while chunk := src.read(_CHUNK):
                n += len(chunk)
                if n > decl.size:
                    raise ImportRejected("hash_mismatch")
                budget.take(len(chunk))
                h.update(chunk)
                out.write(chunk)
    except FileExistsError:
        raise ImportRejected("duplicate_entry") from None
    except _ZIP_ERRORS:
        raise ImportRejected("hash_mismatch") from None
    if n != decl.size or h.hexdigest() != decl.sha256:
        raise ImportRejected("hash_mismatch")


def _same(got: object, want: object) -> bool:
    return type(got) is type(want) and got == want


def _check_result(doc: Any, request: dict[str, Any], declared: dict[str, _Declared]) -> list[_Output]:
    """result.json is a proposal: it must echo the batch identity and name declared outputs only."""
    if not isinstance(doc, dict):
        raise ImportRejected("identity_mismatch")
    if not all(_same(doc.get(k), request[k]) for k in IDENTITY_FIELDS):
        raise ImportRejected("identity_mismatch")
    raw = doc.get("outputs")
    if not isinstance(raw, list):
        raise ImportRejected("identity_mismatch")
    outputs: list[_Output] = []
    names: set[str] = set()
    rels: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ImportRejected("identity_mismatch")
        name, kind, rel = item.get("name"), item.get("kind"), item.get("rel_path")
        if not isinstance(name, str) or not safe_name(name):
            raise ImportRejected("identity_mismatch")
        if not isinstance(kind, str) or kind not in ARTIFACT_KINDS or not isinstance(rel, str):
            raise ImportRejected("identity_mismatch")
        if not rel.startswith(OUTPUTS_PREFIX) or not safe_rel_path(rel):
            raise ImportRejected("unsafe_entry")
        if rel not in declared:
            raise ImportRejected("missing_entry")
        if name in names or rel.casefold() in rels:
            raise ImportRejected("duplicate_entry")
        names.add(name)
        rels.add(rel.casefold())
        outputs.append(_Output(name, kind, rel))
    return outputs


def _validate_bundle(
    bundle: Path, files_dir: Path, request: dict[str, Any], settings: Settings
) -> tuple[bytes, dict[str, _Declared], list[_Output]]:
    with _open_zip(bundle, settings.batch_max_entries) as zf:
        files = _check_entries(zf, settings.batch_max_entries)
        if RESULT_MANIFEST not in files:
            raise ImportRejected("missing_entry")
        budget = _Budget(settings.batch_max_uncompressed_bytes)
        manifest_raw = _read_capped(zf, files[RESULT_MANIFEST], budget)
        declared = _parse_manifest(manifest_raw)
        others = files.keys() - {RESULT_MANIFEST}
        if others - declared.keys():
            raise ImportRejected("undeclared_entry")
        if declared.keys() - others or RESULT_JSON not in declared:
            raise ImportRejected("missing_entry")
        if declared[RESULT_JSON].size > JSON_CAP:
            raise ImportRejected("bundle_too_large")
        # result.json first: a wrong identity is rejected before the large outputs are inflated.
        _extract(zf, files[RESULT_JSON], declared[RESULT_JSON], files_dir, budget)
        doc = _parse_json((files_dir / RESULT_JSON).read_bytes(), "identity_mismatch")
        outputs = _check_result(doc, request, declared)
        for name in sorted(others - {RESULT_JSON}):
            _extract(zf, files[name], declared[name], files_dir, budget)
    return manifest_raw, declared, outputs


# --- validate and stage (no database) --------------------------------------------------------------


@dataclass(frozen=True)
class StagedOutput:
    name: str
    kind: str
    path: Path  # the extracted file


@dataclass(frozen=True)
class StagedResult:
    outputs: list[StagedOutput]
    manifest_sha256: str  # of the raw result-manifest.json bytes
    result: dict[str, Any]  # the parsed result.json


def _stage_bundle(
    settings: Settings, request: dict[str, Any], result_zip: Path, staging: Path
) -> tuple[Path, Path, bytes, dict[str, _Declared], list[_Output]]:
    """Every bundle check that needs no database: size, bounded copy, central directory, entries,
    manifest, hashes, identity echo. Leaves `staging/bundle.zip` and `staging/files/`; on any failure
    removes what it created under `staging` before re-raising."""
    existed = staging.exists()
    staging.mkdir(parents=True, exist_ok=True)
    bundle = staging / "bundle.zip"
    files_dir = staging / "files"
    try:
        _check_size(result_zip, settings.batch_max_bytes)
        _bounded_copy(result_zip, bundle, settings.batch_max_bytes)
        manifest_raw, declared, outputs = _validate_bundle(bundle, files_dir, request, settings)
    except BaseException:
        if existed:
            shutil.rmtree(files_dir, ignore_errors=True)
            bundle.unlink(missing_ok=True)
        else:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return bundle, files_dir, manifest_raw, declared, outputs


def validate_and_stage(
    settings: Settings, batch_dir: Path, result_zip: Path, staging_dir: Path
) -> StagedResult:
    """Validate a hostile result bundle against `batch_dir/request.json` and extract it into
    `staging_dir` (owned by the caller). Writes nothing to the database and does not check the
    batch status or snapshot; the caller does. Raises ImportRejected, leaving `staging_dir` empty."""
    request = read_request(batch_dir)
    _bundle, files_dir, manifest_raw, _declared, outputs = _stage_bundle(
        settings, request, Path(result_zip), Path(staging_dir)
    )
    _bundle.unlink(missing_ok=True)
    doc = json.loads((files_dir / RESULT_JSON).read_bytes())
    return StagedResult(
        outputs=[StagedOutput(o.name, o.kind, files_dir.joinpath(*o.parts)) for o in outputs],
        manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
        result=doc,
    )


# --- the database ----------------------------------------------------------------------------------


def _load_batch(sf: sessionmaker[Session], job_id: str, batch_id: str) -> RemoteBatch:
    with sf() as s:
        batch = s.get(RemoteBatch, batch_id)
    if batch is None or batch.job_id != job_id:
        raise ImportRejected("batch_unknown")
    return batch


def _attempt_taken(s: Session, job_id: str, stage: Stage, attempt: int) -> bool:
    return (
        s.scalar(
            select(StageRun.id).where(
                StageRun.job_id == job_id, StageRun.stage == stage.value, StageRun.attempt == attempt
            )
        )
        is not None
    )


def _supersede(sf: sessionmaker[Session], batch_id: str) -> None:
    with sf() as s:
        s.execute(
            update(RemoteBatch)
            .where(RemoteBatch.batch_id == batch_id, RemoteBatch.status.in_(OPEN_STATUSES))
            .values(status=BatchStatus.SUPERSEDED.value)
        )
        s.commit()


def _check_current(
    sf: sessionmaker[Session], batch: RemoteBatch, stage: Stage, attempt: int, outputs: list[_Output]
) -> None:
    """The local state must still be the one the batch was exported from."""
    with sf() as s:
        if snapshot_hash(s, batch.job_id, stage) != batch.snapshot_hash:
            raise ImportRejected("stale_snapshot")
        taken = _attempt_taken(s, batch.job_id, stage, attempt)
        owners = s.execute(
            select(Artifact.name, StageRun.stage)
            .outerjoin(StageRun, Artifact.stage_run_id == StageRun.id)
            .where(Artifact.job_id == batch.job_id, Artifact.name.in_([o.name for o in outputs]))
        ).all()
    if taken:
        _supersede(sf, batch.batch_id)
        raise ImportRejected("stale_attempt")
    if any(owner != stage.value for _name, owner in owners):  # would replace another stage's artifact
        raise ImportRejected("identity_mismatch")


def _imported_outcome(
    sf: sessionmaker[Session], batch: RemoteBatch, manifest_sha: str | None
) -> ImportOutcome:
    if manifest_sha is None or manifest_sha != batch.result_manifest_sha256:
        raise ImportRejected("conflicting_reimport")
    with sf() as s:
        names = s.scalars(
            select(Artifact.name).where(
                Artifact.job_id == batch.job_id, Artifact.stage_run_id == batch.stage_run_id
            )
        ).all()
    return ImportOutcome("already_imported", sorted(names))


def _manifest_sha(result_zip: Path, max_entries: int) -> str | None:
    """sha256 of the bundle's single result-manifest.json (bounded read), or None.

    The user's file is opened through `_open_zip`, so its central directory is bounded first too.
    """
    try:
        with _open_zip(result_zip, max_entries) as zf:
            infos = [i for i in zf.infolist() if i.orig_filename == RESULT_MANIFEST]
            if len(infos) != 1:
                return None
            h = hashlib.sha256()
            n = 0
            with zf.open(infos[0]) as f:
                while chunk := f.read(_SMALL_CHUNK):
                    n += len(chunk)
                    if n > JSON_CAP:
                        return None
                    h.update(chunk)
            return h.hexdigest()
    except (*_ZIP_ERRORS, ValueError):
        return None


def _upsert_artifacts(
    s: Session,
    job_id: str,
    run_id: str,
    outputs: list[_Output],
    rels: dict[str, str],
    declared: dict[str, _Declared],
) -> None:
    for o in outputs:
        values = {
            "stage_run_id": run_id,
            "kind": o.kind,
            "path": rels[o.name],
            "sha256": declared[o.rel_path].sha256,
            "size": declared[o.rel_path].size,
            "downloadable": False,
        }
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == o.name))
        if art is None:
            s.add(Artifact(job_id=job_id, name=o.name, **values))
        else:
            for k, v in values.items():
                setattr(art, k, v)


# --- publishing ------------------------------------------------------------------------------------


class _Undo:
    """Files this import created, removed again if the database update fails."""

    def __init__(self, stop: Path) -> None:
        self.stop = stop
        self.files: list[Path] = []

    def run(self) -> None:
        for f in reversed(self.files):
            f.unlink(missing_ok=True)
            d = f.parent
            while d.is_relative_to(self.stop):  # prune now-empty dirs up to the attempt dir
                try:
                    d.rmdir()
                except OSError:
                    break
                d = d.parent


def _set_aside_orphans(
    sf: sessionmaker[Session], batch: RemoteBatch, stage: Stage, attempt: int, attempt_dir: Path
) -> None:
    """Move an unregistered `out/` aside before placing outputs (ruling R29).

    A hard kill between placing outputs and the commit leaves files no StageRun owns, and the next
    export gets the same attempt number. With no StageRun holding the attempt, no Artifact can point
    into `out/`, so it is moved to `orphaned-<id>/` (never deleted). Imports of a job are serialised.
    """
    with sf() as s:
        taken = _attempt_taken(s, batch.job_id, stage, attempt)
    if taken:
        _supersede(sf, batch.batch_id)
        raise ImportRejected("stale_attempt")
    with suppress(FileNotFoundError):  # usually there is nothing to set aside
        (attempt_dir / "out").rename(attempt_dir / f"orphaned-{uuid4().hex}")


def _place_outputs(
    outputs: list[_Output], declared: dict[str, _Declared], files_dir: Path, out_root: Path, undo: _Undo
) -> None:
    for o in outputs:
        dest = out_root.joinpath(*o.parts[1:])
        try:
            publish(files_dir.joinpath(*o.parts), dest)  # hard link: fails rather than overwrite
        except FileExistsError:
            if not dest.is_file() or sha256_file(dest) != declared[o.rel_path].sha256:
                raise Fatal("Different files for this attempt already exist; export a new batch.") from None
            continue
        undo.files.append(dest)


def _keep(src: Path, dest: Path, undo: _Undo) -> None:
    existed = dest.exists()
    os.replace(src, dest)
    if not existed:
        undo.files.append(dest)


def _commit(
    sf: sessionmaker[Session],
    batch: RemoteBatch,
    request: dict[str, Any],
    stage: Stage,
    attempt: int,
    outputs: list[_Output],
    rels: dict[str, str],
    declared: dict[str, _Declared],
    manifest_sha: str,
    started: datetime,
) -> None:
    host = batch.execution_host if batch.status == BatchStatus.SUBMITTED.value else "import"
    with sf() as s:
        try:
            now = utcnow()
            run = StageRun(
                job_id=batch.job_id,
                stage=stage.value,
                attempt=attempt,
                status=StageRunStatus.SUCCEEDED.value,
                input_hash=request["input_hash"],
                effective_config=request["config"],
                worker_id=f"remote:{host}",
                started_at=started,
                heartbeat_at=now,
                finished_at=now,
            )
            s.add(run)
            s.flush()  # IntegrityError if a local run took this attempt meanwhile
            # The INSERT holds SQLite's write lock until commit, so no local edit can land after this.
            if snapshot_hash(s, batch.job_id, stage) != batch.snapshot_hash:
                raise ImportRejected("stale_snapshot")
            res = s.execute(
                update(RemoteBatch)
                .where(RemoteBatch.batch_id == batch.batch_id, RemoteBatch.status.in_(OPEN_STATUSES))
                .values(
                    status=BatchStatus.IMPORTED.value,
                    result_manifest_sha256=manifest_sha,
                    imported_at=now,
                    stage_run_id=run.id,
                )
            )
            if res.rowcount != 1:  # type: ignore[attr-defined]
                raise _BatchChanged
            _upsert_artifacts(s, batch.job_id, run.id, outputs, rels, declared)
            s.commit()
        except BaseException:
            s.rollback()
            raise


# --- entry point -----------------------------------------------------------------------------------


def import_result(
    sf: sessionmaker[Session], settings: Settings, job_id: str, batch_id: str, result_zip: Path
) -> ImportOutcome:
    try:
        outcome = _import(sf, settings, job_id, batch_id, Path(result_zip))
    except ImportRejected as exc:
        _log.info("Rejected the result for batch %s: %s", batch_id, exc.code)
        raise
    _log.info("Batch %s: %s (%d artifacts)", batch_id, outcome.status, len(outcome.artifacts))
    return outcome


@contextmanager
def _job_import_lock(batches_dir: Path) -> Iterator[None]:
    """Serialise imports per job (advisory flock on the batches directory; creates no file).

    Two imports of one batch, or of two batches given the same attempt number, would otherwise
    share `runs/<stage>/<attempt>/out/`, and one's cleanup could remove files the other registered.
    """
    try:
        fd = os.open(batches_dir, os.O_RDONLY)
    except OSError:
        raise Fatal(_DAMAGED) from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the lock


def _import(
    sf: sessionmaker[Session], settings: Settings, job_id: str, batch_id: str, result_zip: Path
) -> ImportOutcome:
    started = utcnow()
    paths = JobPaths(Path(settings.data_dir).resolve(), job_id)
    _load_batch(sf, job_id, batch_id)
    with _job_import_lock(paths.batches_dir):
        return _import_locked(sf, settings, paths, job_id, batch_id, result_zip, started)


def _import_locked(
    sf: sessionmaker[Session],
    settings: Settings,
    paths: JobPaths,
    job_id: str,
    batch_id: str,
    result_zip: Path,
    started: datetime,
) -> ImportOutcome:
    batch = _load_batch(sf, job_id, batch_id)  # re-read under the lock
    if batch.status != BatchStatus.IMPORTED.value and batch.status not in OPEN_STATUSES:
        raise ImportRejected("batch_cancelled")
    _check_size(result_zip, settings.batch_max_bytes)
    if batch.status == BatchStatus.IMPORTED.value:
        return _imported_outcome(sf, batch, _manifest_sha(result_zip, settings.batch_max_entries))

    bdir = paths.batches_dir / batch.batch_id
    request = read_request(bdir)
    if request["batch_id"] != batch.batch_id or request["job_id"] != job_id:
        raise Fatal(_DAMAGED)
    stage, attempt = Stage(request["stage"]), int(request["attempt"])
    for leftover in bdir.glob("staging-*"):  # from a killed import; imports of a job are serialised
        shutil.rmtree(leftover, ignore_errors=True)
    staging = bdir / f"staging-{uuid4().hex}"
    try:
        bundle, files_dir, manifest_raw, declared, outputs = _stage_bundle(
            settings, request, result_zip, staging
        )
        manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
        _check_current(sf, batch, stage, attempt, outputs)

        attempt_dir = paths.attempt_dir(stage, attempt)
        out_root = attempt_dir / "out"
        rels = {o.name: out_root.joinpath(*o.parts[1:]).relative_to(paths.root).as_posix() for o in outputs}
        _set_aside_orphans(sf, batch, stage, attempt, attempt_dir)
        undo = _Undo(attempt_dir)
        try:
            _place_outputs(outputs, declared, files_dir, out_root, undo)
            (staging / RESULT_MANIFEST).write_bytes(manifest_raw)
            _keep(bundle, bdir / RESULT_ZIP, undo)
            _keep(staging / RESULT_MANIFEST, bdir / RESULT_MANIFEST, undo)
            _commit(sf, batch, request, stage, attempt, outputs, rels, declared, manifest_sha, started)
        except BaseException as exc:
            undo.run()
            if isinstance(exc, _BatchChanged):  # cancelled meanwhile (imports are serialised)
                raise ImportRejected("batch_cancelled") from None
            if isinstance(exc, IntegrityError):  # a local run took the attempt number meanwhile
                with sf() as s:
                    taken = _attempt_taken(s, job_id, stage, attempt)
                if taken:
                    _supersede(sf, batch.batch_id)
                    raise ImportRejected("stale_attempt") from None
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    with sf() as s:
        export_manifest(s, job_id, paths)
    return ImportOutcome("imported", sorted(o.name for o in outputs))

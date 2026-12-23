"""The `dubber` command line (SPEC section 6.1). Core never imports the API package."""

import argparse
import importlib
import ipaddress
import json
import logging
import socket
import sys
from pathlib import Path

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.batch import ImportRejected, export_batch, import_result, record_remote_run
from dubber.batch.manifest import read_request
from dubber.config import Settings
from dubber.db.models import Artifact, Job, JobStatus, RemoteBatch, StageRun, utcnow
from dubber.db.session import open_db
from dubber.doctor import run_doctor
from dubber.engine.runner import abandon_job, requeue_stale_jobs, run_job
from dubber.errors import DubberError
from dubber.hashing import sha256_file
from dubber.jobs import JobRequest, create_job, requeue_for_rerun
from dubber.pipeline import build_stage_registry
from dubber.remote.kaggle_batches import gpu_hours_used, pending_cleanup_urls, sweep_remote_cleanup
from dubber.remote_doctor import remote_preflight
from dubber.stages import Stage, job_pipeline
from dubber.storage import JobPaths
from dubber.url_ingest import UrlRejected, validate_url
from dubber.worker import claim_job, run_worker

CONSENT_MESSAGE = (
    "Consent is required: pass --confirm-consent to confirm you have the rights and "
    "consent to process this video."
)
CLI_WORKER_ID = "cli"
RUN_INTERRUPTED_MESSAGE = (
    "Interrupted (Ctrl-C). Run the same command again to continue; a Kaggle run still going is picked up."
)
_log = logging.getLogger("dubber.cli")


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dubber", description="VoxShift dubbing")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="create a job and run it in-process")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", metavar="FILE")
    src.add_argument("--url", metavar="URL")
    run.add_argument("--src", default="tr")
    run.add_argument("--tgt", default="en")
    run.add_argument("--audio-stream-index", type=int, default=None)
    run.add_argument("--confirm-consent", action="store_true")
    run.add_argument("--again", action="store_true", help="run a COMPLETED duplicate again")

    worker = sub.add_parser("worker", help="run the queue worker")
    worker.add_argument("--once", action="store_true", help="drain the queue and exit")

    jobs = sub.add_parser("jobs", help="inspect jobs")
    jsub = jobs.add_subparsers(dest="jobs_command", required=True)
    jsub.add_parser("list")
    show = jsub.add_parser("show")
    show.add_argument("id")
    rerun = jsub.add_parser("rerun", help="queue a finished job to run again")
    rerun.add_argument("id")

    doctor = sub.add_parser("doctor", help="check the environment")
    doctor.add_argument("--remote", action="store_true")

    sub.add_parser("api", help="start the API server")

    batch = sub.add_parser("batch", help="remote batch export and import (SPEC 6.7)")
    bsub = batch.add_subparsers(dest="batch_command", required=True)
    exp = bsub.add_parser("export", help="export a stage's input artifacts as a batch")
    exp.add_argument("--job", required=True)
    exp.add_argument("--stage", required=True, choices=[s.value for s in Stage])
    exp.add_argument("--input", required=True, nargs="+", metavar="NAME", dest="inputs")
    rr = bsub.add_parser("remote-run", help="record the remote run that executes a batch")
    rr.add_argument("--job", required=True)
    rr.add_argument("--batch", required=True)
    rr.add_argument("--platform", required=True)
    rr.add_argument("--run-id", required=True)
    rr.add_argument("--version", required=True, type=int)
    imp = bsub.add_parser("import", help="validate and import a result bundle")
    imp.add_argument("--job", required=True)
    imp.add_argument("--batch", required=True)
    imp.add_argument("--result", required=True, metavar="FILE.zip")
    status = bsub.add_parser("status", help="list a job's batches")
    status.add_argument("--job", required=True)
    return p


def _sweep(sf: sessionmaker[Session], settings: Settings) -> None:
    """The cross-job Kaggle cleanup sweep (I3): `dubber run` users may never start a worker. Best effort:
    errors are logged by type only, and deletes are throttled to one try an hour per copy."""
    try:
        handled = sweep_remote_cleanup(sf, settings)
    except Exception as e:  # noqa: BLE001 - never keeps the command from running
        _log.error("remote cleanup sweep failed with %s", type(e).__name__)
        return
    if handled:
        _log.info("remote cleanup handled %d batches", len(handled))


def _output_path(sf: sessionmaker[Session], settings: Settings, job_id: str) -> Path | None:
    with sf() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == "dubbed"))
        rel = art.path if art is not None else None
    return JobPaths(settings.data_dir, job_id).root / rel if rel else None


def _report(sf: sessionmaker[Session], settings: Settings, job_id: str, status: JobStatus) -> int:
    if status == JobStatus.COMPLETED:
        out = _output_path(sf, settings, job_id)
        if out is not None:
            print(out.resolve())
            return 0
        _err("The job completed but has no dubbed output.")
        return 1
    with sf() as s:
        job = s.get(Job, job_id)
        message = job.error_message if job is not None else None
    _err(f"Job {job_id} ended with status {status.value}." + (f" {message}" if message else ""))
    return 1


def _cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    if not args.confirm_consent:
        print(CONSENT_MESSAGE)
        return 2
    if args.input is not None:
        path = Path(args.input).expanduser().resolve()
        if not path.is_file():
            _err(f"Input file not found: {args.input}")
            return 2
        req = JobRequest(
            source_path=path,
            original_filename=path.name,
            source_language=args.src,
            target_language=args.tgt,
            audio_stream_index=args.audio_stream_index,
            consent_confirmed=True,
        )
        sha: str | None = sha256_file(path)
    else:
        try:
            url = validate_url(args.url, settings)
        except UrlRejected as e:
            _err(e.user_message)
            return 2
        req = JobRequest(
            source_url=url,
            source_language=args.src,
            target_language=args.tgt,
            audio_stream_index=args.audio_stream_index,
            consent_confirmed=True,
        )
        sha = None
    sf = open_db(settings)
    _sweep(sf, settings)
    try:
        with sf() as s:
            job, created = create_job(s, settings, req, source_sha256=sha)
            job_id = job.id
    except ValueError as e:
        _err(str(e))
        return 2
    if not created:
        early = _resume_existing(sf, settings, job_id, again=args.again)
        if early is not None:
            return early
    with sf() as s:
        if not claim_job(s, job_id):
            print(f"This job is being processed by the worker (id {job_id}); see `dubber jobs show`.")
            return 1
    with sf() as s:
        row = s.get(Job, job_id)
        assert row is not None
        pipeline = job_pipeline(row, settings)
    try:
        status = run_job(
            sf,
            job_id,
            settings,
            worker_id=CLI_WORKER_ID,
            stages=build_stage_registry(settings),
            pipeline=pipeline,
        )
    except KeyboardInterrupt:
        _release_interrupted(sf, settings, job_id)
        raise
    return _report(sf, settings, job_id, status)


def _release_interrupted(sf: sessionmaker[Session], settings: Settings, job_id: str) -> None:
    """Ctrl-C of `dubber run`: fail the job as interrupted instead of leaving it RUNNING with no process
    behind it (I1). An open Kaggle batch stays open, listed under cleanup pending meanwhile, and the next
    `dubber run` of the same input (or Retry) adopts its kernel instead of pushing another."""
    try:
        abandon_job(sf, settings, job_id, CLI_WORKER_ID, requeue=False, message=RUN_INTERRUPTED_MESSAGE)
        with sf() as s:
            s.execute(
                update(Job)
                .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
                .values(
                    status=JobStatus.FAILED.value,
                    error_type="Interrupted",
                    error_message=RUN_INTERRUPTED_MESSAGE,
                    updated_at=utcnow(),
                )
            )
            s.commit()
    except Exception as e:  # noqa: BLE001 - best effort; the lease check recovers the job later
        _log.error("could not release job %s: %s", job_id, type(e).__name__)


def _resume_existing(
    sf: sessionmaker[Session], settings: Settings, job_id: str, *, again: bool = False
) -> int | None:
    """Duplicate submission (R26). Returns an exit code to stop, or None to run the job."""
    with sf() as s:
        job = s.get(Job, job_id)
        assert job is not None
        if job.status == JobStatus.COMPLETED.value and not again:
            return _report(sf, settings, job_id, JobStatus.COMPLETED)
        if job.status in (JobStatus.FAILED.value, JobStatus.CANCELLED.value, JobStatus.COMPLETED.value):
            if not requeue_for_rerun(s, job_id):
                print(f"This job is being processed by the worker (id {job_id}); see `dubber jobs show`.")
                return 1
            return None
        if job.status == JobStatus.RUNNING.value:
            requeued = requeue_stale_jobs(s, settings, utcnow())
            s.commit()
            if job_id in requeued:
                return None
            print(f"This job is already running (id {job_id}).")
            return 1
    return None


def _cmd_jobs_rerun(settings: Settings, job_id: str) -> int:
    sf = open_db(settings)
    with sf() as s:
        if s.get(Job, job_id) is None:
            print(f"No job with id {job_id}")
            return 1
        if not requeue_for_rerun(s, job_id):
            print(f"Job {job_id} is not finished, so it cannot be run again; see `dubber jobs show`.")
            return 1
    print(f"Job {job_id} is queued; start `dubber worker` or `dubber run` to run it.")
    return 0


def _cmd_jobs_list(settings: Settings) -> int:
    sf = open_db(settings)
    with sf() as s:
        jobs = s.scalars(select(Job).order_by(Job.created_at.desc(), Job.id)).all()
    print(f"{'ID':<34}{'STATUS':<11}{'STAGE':<18}{'PROG':>5}  {'FILE':<30}CREATED")
    for j in jobs:
        print(
            f"{j.id:<34}{j.status:<11}{j.current_stage or '-':<18}{round(j.progress * 100):>4}%  "
            f"{j.original_filename[:30]:<30}{j.created_at:%Y-%m-%d %H:%M:%S}"
        )
    return 0


def _cmd_jobs_show(settings: Settings, job_id: str) -> int:
    sf = open_db(settings)
    with sf() as s:
        job = s.get(Job, job_id)
        if job is None:
            print(f"No job with id {job_id}")
            return 1
        runs = s.scalars(
            select(StageRun).where(StageRun.job_id == job_id).order_by(StageRun.started_at, StageRun.attempt)
        ).all()
        arts = s.scalars(select(Artifact).where(Artifact.job_id == job_id).order_by(Artifact.name)).all()
    root = JobPaths(settings.data_dir, job_id).root
    print(f"id:             {job.id}")
    print(f"status:         {job.status}")
    print(f"current_stage:  {job.current_stage or '-'}")
    print(f"progress:       {round(job.progress * 100)}%")
    print(f"file:           {job.original_filename}")
    print(f"languages:      {job.source_language} -> {job.target_language}")
    print(f"created_at:     {job.created_at:%Y-%m-%d %H:%M:%S}")
    if job.error_message:
        print(f"error:          {job.error_type}: {job.error_message}")
    print("stage runs:")
    for r in runs:
        err = f"  {r.error_type}: {r.error_message}" if r.error_message else ""
        print(f"  {r.stage:<20}attempt {r.attempt}  {r.status}{err}")
    print("artifacts:")
    for a in arts:
        print(f"  {a.name:<22}{a.kind:<12}{a.size:>12}  {root / a.path}")
    return 0


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    if args.remote:
        print(json.dumps(remote_preflight(), indent=2))
        return 0
    failed = False
    for c in run_doctor(settings):
        tag = "ok" if c.ok else ("FAIL" if c.required else "warn")
        failed = failed or (not c.ok and c.required)
        print(f"[{tag}] {c.name}: {c.detail}")
    return 1 if failed else 0


def _cmd_batch(args: argparse.Namespace, settings: Settings) -> int:
    sf = open_db(settings)
    batches_dir = JobPaths(settings.data_dir, args.job).batches_dir
    if args.batch_command == "export":
        batch = export_batch(sf, settings, args.job, Stage(args.stage), args.inputs)
        print(batch.batch_id)
        print(batches_dir / batch.batch_id)
        return 0
    if args.batch_command == "remote-run":
        record_remote_run(sf, args.job, args.batch, args.platform, args.run_id, args.version)
        print(f"Recorded {args.platform} run {args.run_id} version {args.version} for batch {args.batch}.")
        return 0
    if args.batch_command == "import":
        try:
            outcome = import_result(sf, settings, args.job, args.batch, Path(args.result).expanduser())
        except ImportRejected as e:
            _err(f"{e.user_message} (code: {e.code})")
            return 1
        print(f"{outcome.status}: {', '.join(outcome.artifacts) or '-'}")
        return 0
    _sweep(sf, settings)  # I3: the totals and the cleanup list below are fresh
    with sf() as s:
        rows = s.scalars(
            select(RemoteBatch).where(RemoteBatch.job_id == args.job).order_by(text("rowid"))
        ).all()
        used = gpu_hours_used(s)
        pending = pending_cleanup_urls(s)
    print(f"GPU hours used: {used:.2f} of {settings.kaggle_gpu_budget_hours:g} h")
    print(f"{'BATCH':<34}{'STATUS':<12}{'STAGE':<26}{'ATTEMPT':>7}  {'HOST':<12}REMOTE RUN")
    for b in rows:
        try:
            request = read_request(batches_dir / b.batch_id)
            stage, attempt = str(request["stage"]), str(request["attempt"])
        except DubberError:
            stage, attempt = "-", "-"
        run = f"{b.remote_run_id} v{b.remote_run_version}" if b.remote_run_id else "-"
        print(f"{b.batch_id:<34}{b.status:<12}{stage:<26}{attempt:>7}  {b.execution_host:<12}{run}")
    if pending:
        print("cleanup pending (delete these in Kaggle by hand):")
        for url in pending:
            print(f"  {url}")
    return 0


def _port_answering(host: str, port: int) -> bool:
    """True if another program already accepts connections on `port`.

    Checks 127.0.0.1, ::1 (where "localhost" usually goes first) and a numeric `host`, by
    connecting directly, so no name lookup happens. Another listener on the same port would
    otherwise answer the browser instead of VoxShift (for example a Docker container that
    publishes the port on every address).
    """
    candidates = {(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")}
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not ip.is_unspecified:
            candidates.add((socket.AF_INET6 if ip.version == 6 else socket.AF_INET, host))
    for family, address in sorted(candidates):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                s.connect((address, port))
                return True
        except OSError:
            continue
    return False


def _cmd_api(settings: Settings) -> int:
    try:
        uvicorn = importlib.import_module("uvicorn")
    except ImportError:
        _err("The API is not installed in this environment (uv sync).")
        return 1
    host, port = settings.api_host, settings.api_port
    if _port_answering(host, port):
        _err(
            f"Port {port} is already in use by another program, so the browser would reach that "
            "program instead of VoxShift. Start VoxShift on a free port, for example:\n"
            "  API_PORT=8010 uv run dubber api\n"
            "then open http://127.0.0.1:8010"
        )
        return 1
    print(f"VoxShift: open http://{host}:{port} in your browser (Ctrl-C to stop).", flush=True)
    uvicorn.run("voxshift_api.app:create_app", factory=True, host=settings.api_host, port=settings.api_port)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        settings = Settings()
        if args.command == "run":
            return _cmd_run(args, settings)
        if args.command == "worker":
            run_worker(settings, once=args.once)
            return 0
        if args.command == "jobs":
            if args.jobs_command == "list":
                return _cmd_jobs_list(settings)
            if args.jobs_command == "rerun":
                return _cmd_jobs_rerun(settings, args.id)
            return _cmd_jobs_show(settings, args.id)
        if args.command == "doctor":
            return _cmd_doctor(args, settings)
        if args.command == "batch":
            return _cmd_batch(args, settings)
        return _cmd_api(settings)
    except KeyboardInterrupt:
        return 130
    except DubberError as e:
        _err(e.user_message)
        return 1

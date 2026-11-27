"""The `dubber` command line (SPEC section 6.1). Core never imports the API package."""

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.config import Settings
from dubber.db.models import Artifact, Job, JobStatus, StageRun, utcnow
from dubber.db.session import open_db
from dubber.doctor import run_doctor
from dubber.engine.runner import requeue_stale_jobs, run_job
from dubber.errors import DubberError
from dubber.hashing import sha256_file
from dubber.jobs import JobRequest, create_job
from dubber.pipeline import build_stage_registry
from dubber.remote_doctor import remote_preflight
from dubber.storage import JobPaths
from dubber.url_ingest import UrlRejected, validate_url
from dubber.worker import claim_job, run_worker

CONSENT_MESSAGE = (
    "Consent is required: pass --confirm-consent to confirm you have the rights and "
    "consent to process this video."
)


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

    worker = sub.add_parser("worker", help="run the queue worker")
    worker.add_argument("--once", action="store_true", help="drain the queue and exit")

    jobs = sub.add_parser("jobs", help="inspect jobs")
    jsub = jobs.add_subparsers(dest="jobs_command", required=True)
    jsub.add_parser("list")
    show = jsub.add_parser("show")
    show.add_argument("id")

    doctor = sub.add_parser("doctor", help="check the environment")
    doctor.add_argument("--remote", action="store_true")

    sub.add_parser("api", help="start the API server")
    return p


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
    try:
        with sf() as s:
            job, created = create_job(s, settings, req, source_sha256=sha)
            job_id = job.id
    except ValueError as e:
        _err(str(e))
        return 2
    if not created:
        early = _resume_existing(sf, settings, job_id)
        if early is not None:
            return early
    with sf() as s:
        if not claim_job(s, job_id):
            print(f"This job is being processed by the worker (id {job_id}); see `dubber jobs show`.")
            return 1
    status = run_job(sf, job_id, settings, worker_id="cli", stages=build_stage_registry())
    return _report(sf, settings, job_id, status)


def _resume_existing(sf: sessionmaker[Session], settings: Settings, job_id: str) -> int | None:
    """Duplicate submission (R26). Returns an exit code to stop, or None to run the job."""
    with sf() as s:
        job = s.get(Job, job_id)
        assert job is not None
        if job.status == JobStatus.COMPLETED.value:
            return _report(sf, settings, job_id, JobStatus.COMPLETED)
        if job.status in (JobStatus.FAILED.value, JobStatus.CANCELLED.value):
            res = s.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status.in_([JobStatus.FAILED.value, JobStatus.CANCELLED.value]),
                )
                .values(
                    status=JobStatus.QUEUED.value,
                    current_stage=None,
                    progress=0.0,
                    error_type=None,
                    error_message=None,
                )
            )
            s.commit()
            if res.rowcount != 1:  # type: ignore[attr-defined]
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


def _cmd_api(settings: Settings) -> int:
    try:
        uvicorn = importlib.import_module("uvicorn")
    except ImportError:
        _err("The API is not installed in this environment (uv sync).")
        return 1
    uvicorn.run(
        "voxshift_api.app:create_app", factory=True, host=settings.api_host, port=settings.api_port
    )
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
            return _cmd_jobs_show(settings, args.id)
        if args.command == "doctor":
            return _cmd_doctor(args, settings)
        return _cmd_api(settings)
    except KeyboardInterrupt:
        return 130
    except DubberError as e:
        _err(e.user_message)
        return 1

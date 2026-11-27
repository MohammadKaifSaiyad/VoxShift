"""DB-backed worker loop: claim queued jobs and run them (SPEC section 6.1)."""

import logging
import os
import socket
import threading
import time

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from dubber.config import Settings
from dubber.db.models import Job, JobStatus, utcnow
from dubber.db.session import open_db
from dubber.engine.runner import requeue_stale_jobs, run_job
from dubber.ffmpeg import require_ffmpeg
from dubber.pipeline import build_stage_registry

log = logging.getLogger("dubber.worker")
INTERNAL_MESSAGE = "Internal error while running the job; see the worker log."


def claim_job(session: Session, job_id: str) -> bool:
    """Conditionally move one QUEUED job to RUNNING. True when this caller won the claim."""
    session.rollback()  # end any read transaction so the UPDATE sees committed state
    result = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.QUEUED.value)
        .values(status=JobStatus.RUNNING.value)
    )
    session.commit()
    return bool(result.rowcount == 1)  # type: ignore[attr-defined]


def claim_next_job(session: Session, worker_id: str) -> str | None:
    """Claim the oldest QUEUED job; None when the queue is empty."""
    ids = session.scalars(
        select(Job.id).where(Job.status == JobStatus.QUEUED.value).order_by(Job.created_at, Job.id)
    ).all()
    for job_id in ids:
        if claim_job(session, job_id):
            log.info("worker %s claimed job %s", worker_id, job_id)
            return job_id
    return None


def _mark_internal_failure(sf: sessionmaker[Session], job_id: str) -> None:
    with sf() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.RUNNING.value)
            .values(
                status=JobStatus.FAILED.value,
                error_type="InternalError",
                error_message=INTERNAL_MESSAGE,
            )
        )
        session.commit()


def run_worker(settings: Settings, *, once: bool = False, stop: threading.Event | None = None) -> None:
    require_ffmpeg(settings)
    sf = open_db(settings)
    with sf() as session:
        requeued = requeue_stale_jobs(session, settings, utcnow())
        session.commit()
    if requeued:
        log.info("requeued stale jobs: %s", ", ".join(requeued))
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    while stop is None or not stop.is_set():
        with sf() as session:
            job_id = claim_next_job(session, worker_id)
        if job_id is None:
            if once:
                return
            if stop is not None:
                stop.wait(settings.worker_poll_s)
            else:
                time.sleep(settings.worker_poll_s)
            continue
        try:
            status = run_job(sf, job_id, settings, worker_id=worker_id, stages=build_stage_registry())
        except Exception as e:  # noqa: BLE001 - one bad job must not kill the worker
            log.error("job %s failed with %s", job_id, type(e).__name__)
            try:
                _mark_internal_failure(sf, job_id)
            except Exception as e2:  # noqa: BLE001
                log.error("could not mark job %s failed: %s", job_id, type(e2).__name__)
            continue
        log.info("job %s finished with status %s", job_id, status.value)

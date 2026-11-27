"""DB-backed worker loop: claim queued jobs and run them (SPEC section 6.1)."""

import logging
import os
import socket
import threading
import time

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from dubber.config import Settings
from dubber.db.models import Job, JobStatus, utcnow
from dubber.db.session import open_db
from dubber.engine.runner import requeue_stale_jobs, run_job
from dubber.ffmpeg import require_ffmpeg
from dubber.pipeline import build_stage_registry

log = logging.getLogger("dubber.worker")


def claim_next_job(session: Session, worker_id: str) -> str | None:
    """Move the oldest QUEUED job to RUNNING with a conditional UPDATE; None when the queue is empty."""
    ids = session.scalars(
        select(Job.id).where(Job.status == JobStatus.QUEUED.value).order_by(Job.created_at, Job.id)
    ).all()
    session.rollback()  # end the read transaction so the UPDATE sees committed state
    for job_id in ids:
        result = session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.QUEUED.value)
            .values(status=JobStatus.RUNNING.value)
        )
        session.commit()
        if result.rowcount == 1:  # type: ignore[attr-defined]
            log.info("worker %s claimed job %s", worker_id, job_id)
            return job_id
    return None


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
        status = run_job(sf, job_id, settings, worker_id=worker_id, stages=build_stage_registry())
        log.info("job %s finished with status %s", job_id, status.value)

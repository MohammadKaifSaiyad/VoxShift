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
from dubber.engine.runner import INTERRUPTED_MESSAGE, abandon_job, requeue_stale_jobs, run_job
from dubber.ffmpeg import require_ffmpeg
from dubber.pipeline import build_stage_registry
from dubber.remote.kaggle_batches import sweep_remote_cleanup
from dubber.stages import job_pipeline

log = logging.getLogger("dubber.worker")
# I3: a closed Kaggle batch is charged its full timeout until a sweep sees its kernel stop, so the worker
# sweeps when it starts and then at most this often (between jobs).
SWEEP_EVERY_S = 3600.0
INTERNAL_MESSAGE = "Internal error while running the job; see the worker log."
CRASHED_STAGE_MESSAGE = "Interrupted (internal error in the worker; see the worker log)"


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


def _requeue_stale(sf: sessionmaker[Session], settings: Settings) -> None:
    try:
        with sf() as session:
            requeued = requeue_stale_jobs(session, settings, utcnow())
            session.commit()
    except Exception as e:  # noqa: BLE001 - a busy database must not kill the worker; try again later
        log.error("stale-job check failed with %s", type(e).__name__)
        return
    if requeued:
        log.info("requeued stale jobs: %s", ", ".join(requeued))


def _abandon(
    sf: sessionmaker[Session], settings: Settings, job_id: str, worker_id: str, *, requeue: bool, message: str
) -> None:
    try:
        abandon_job(sf, settings, job_id, worker_id, requeue=requeue, message=message)
    except Exception as e:  # noqa: BLE001 - best effort; the lease check recovers the job later
        log.error("could not release job %s: %s", job_id, type(e).__name__)


def _sweep_remote(sf: sessionmaker[Session], settings: Settings) -> None:
    """Finish remote cleanup the runs could not: Kaggle copies (D-106, S20), open batches of stopped jobs
    (I1)."""
    try:
        handled = sweep_remote_cleanup(sf, settings)
    except Exception as e:  # noqa: BLE001 - best effort; never keeps the worker from starting
        log.error("remote cleanup sweep failed with %s", type(e).__name__)
        return
    if handled:
        log.info("remote cleanup handled %d batches", len(handled))


def run_worker(settings: Settings, *, once: bool = False, stop: threading.Event | None = None) -> None:
    require_ffmpeg(settings)
    sf = open_db(settings)
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    # Re-check leases while running, not only at start: a worker restarted within the lease would
    # otherwise never requeue the job the previous process was killed in (I1).
    requeue_every = settings.lease_timeout_s / 3
    next_requeue = 0.0
    next_sweep = 0.0
    while stop is None or not stop.is_set():
        if time.monotonic() >= next_sweep:
            _sweep_remote(sf, settings)
            next_sweep = time.monotonic() + SWEEP_EVERY_S
        if time.monotonic() >= next_requeue:
            _requeue_stale(sf, settings)
            next_requeue = time.monotonic() + requeue_every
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
            with sf() as session:
                job = session.get(Job, job_id)
                assert job is not None
                pipeline = job_pipeline(job, settings)
            status = run_job(
                sf,
                job_id,
                settings,
                worker_id=worker_id,
                stages=build_stage_registry(settings),
                pipeline=pipeline,
            )
        except (KeyboardInterrupt, SystemExit):
            log.info("worker stopped during job %s; releasing it", job_id)
            _abandon(sf, settings, job_id, worker_id, requeue=True, message=INTERRUPTED_MESSAGE)
            raise
        except Exception as e:  # noqa: BLE001 - one bad job must not kill the worker
            log.error("job %s failed with %s", job_id, type(e).__name__)
            _abandon(sf, settings, job_id, worker_id, requeue=False, message=CRASHED_STAGE_MESSAGE)
            try:
                _mark_internal_failure(sf, job_id)
            except Exception as e2:  # noqa: BLE001
                log.error("could not mark job %s failed: %s", job_id, type(e2).__name__)
            continue
        log.info("job %s finished with status %s", job_id, status.value)

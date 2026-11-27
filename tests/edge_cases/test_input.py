"""ec35: duplicate submission yields the same job."""

from pathlib import Path

from dubber.config import Settings
from dubber.jobs import JobRequest, create_job, stream_to_file
from sqlalchemy.orm import Session, sessionmaker


def test_ec35_same_upload_twice_same_job(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    ids = []
    flags = []
    for i in range(2):
        dest = tmp_path / f"{i}.part"
        sha, _ = stream_to_file(iter([b"same-bytes"]), dest, 1024)
        with db() as s:
            job, created = create_job(
                s, settings, JobRequest(source_path=dest, consent_confirmed=True), source_sha256=sha
            )
            ids.append(job.id)
            flags.append(created)
    assert ids[0] == ids[1] and flags == [True, False]

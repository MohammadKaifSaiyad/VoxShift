"""manifest.json: the one published file that is rewritten (atomically)."""

import json
import os

from sqlalchemy import select
from sqlalchemy.orm import Session

from dubber.db.models import Artifact
from dubber.storage import JobPaths


def export_manifest(session: Session, job_id: str, paths: JobPaths) -> None:
    rows = session.scalars(select(Artifact).where(Artifact.job_id == job_id).order_by(Artifact.name)).all()
    doc = {
        "job_id": job_id,
        "artifacts": [
            {"name": a.name, "kind": a.kind, "path": a.path, "size": a.size, "sha256": a.sha256} for a in rows
        ],
    }
    paths.root.mkdir(parents=True, exist_ok=True)
    tmp = paths.manifest_path.with_name(paths.manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, paths.manifest_path)

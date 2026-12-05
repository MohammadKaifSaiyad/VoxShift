"""Job directory layout (SPEC section 6.6) and atomic publishing."""

import os
from pathlib import Path

from dubber.stages import Stage


class JobPaths:
    def __init__(self, data_dir: Path, job_id: str) -> None:
        self.root = data_dir / "jobs" / job_id

    @property
    def source_dir(self) -> Path:
        return self.root / "source"

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def batches_dir(self) -> Path:
        return self.root / "batches"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def attempt_dir(self, stage: Stage, attempt: int) -> Path:
        return self.runs_dir / stage.value / str(attempt)

    def tmp_dir(self, stage: Stage, attempt: int) -> Path:
        return self.attempt_dir(stage, attempt) / "tmp"


def publish(src: Path, dest: Path) -> None:
    """Move src to dest without overwriting (same filesystem).

    os.link fails atomically with FileExistsError if dest exists, so concurrent
    publishers cannot clobber each other; src is then unlinked.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dest)
    src.unlink()

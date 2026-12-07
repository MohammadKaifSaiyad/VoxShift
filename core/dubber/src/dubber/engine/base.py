"""Stage contract shared by every pipeline stage."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from sqlalchemy.orm import Session

from dubber.config import Settings
from dubber.db.models import Job
from dubber.stages import Stage
from dubber.storage import JobPaths


@dataclass(frozen=True)
class StageOutput:
    """One file produced in `tmp_path`; `final_rel` may contain `{h}` (short input hash)."""

    name: str
    kind: str
    tmp_path: Path
    final_rel: str
    downloadable: bool = False


@dataclass
class StageContext:
    """What a stage may touch.

    While `run` executes the session has autoflush off and a guard that fails the stage on any flush
    (a flush would hold the SQLite write lock through long work). Stages buffer changes to `job` and
    other ORM objects; the engine commits them with the artifacts. Never flush or commit; read
    queries are fine.
    """

    session: Session
    job: Job
    paths: JobPaths
    settings: Settings
    attempt: int
    tmp_dir: Path
    warnings: list[str] = field(default_factory=list)


class StageImpl(Protocol):
    """A pipeline stage.

    Optional hook, looked up with getattr (absent means 0): `estimate_bytes(ctx) -> int`, the disk space
    the stage needs. Before running the stage the engine requires that much free space plus
    DISK_RESERVE_GB (SPEC 6.4 disk guard). It must only read, like `inputs`.

    Optional hook, looked up with getattr: `code_identity() -> str`. When present it replaces the
    whole-package `hashing.code_identity()` in this stage's input hash, so a stage that lives outside
    the dubber package (or should only react to its own code) is invalidated by its own files only.
    """

    stage: Stage
    version: int
    config_keys: tuple[str, ...]

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        """Input artifact name -> sha256."""
        ...

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        """Editable database state that affects the output."""
        ...

    def run(self, ctx: StageContext) -> list[StageOutput]: ...

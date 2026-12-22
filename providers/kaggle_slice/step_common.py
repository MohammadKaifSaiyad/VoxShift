"""Shared harness of the per-family step scripts (stdlib only; S12/S13).

A step runs as `<venv>/bin/python <step>.py <work_dir>` and exchanges JSON and WAV files in `work_dir`.
Failures are recorded without exception messages or segment text: only the exception type and the
traceback frames as `file:line:function`. A failing step writes `error.json` and exits 1. A step whose
every item failed (N >= 1) fails too, reported as its first item's record (`ItemsFailed`), so the run
fails instead of returning a zero-dub result that would be reused.
"""

import json
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

ERROR_JSON = "error.json"
MAX_FRAMES = 40


def exc_name(exc: BaseException) -> str:
    t = type(exc)
    return t.__qualname__ if t.__module__ in ("builtins", "__main__") else f"{t.__module__}.{t.__qualname__}"


def _short(filename: str) -> str:
    path = filename.replace("\\", "/")
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in path:
            return path.split(marker, 1)[1]
    return path.rsplit("/", 1)[-1]


def frames(exc: BaseException) -> list[str]:
    """`file:line:function` for each traceback frame (innermost last); never the message."""
    tb = traceback.extract_tb(exc.__traceback__)
    return [f"{_short(f.filename)}:{f.lineno}:{f.name}" for f in tb][-MAX_FRAMES:]


class ItemsFailed(Exception):
    """Every item of a non-empty step failed; `record` holds the first item's error_type and frames."""

    def __init__(self, record: dict[str, Any]) -> None:
        super().__init__("every item failed")
        self.record = record


def error_fields(exc: BaseException) -> dict[str, Any]:
    """Per-item failure fields for a step's output file."""
    return {"error_type": exc_name(exc), "frames": frames(exc)}


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, doc: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def step_main(step: str, main: Callable[[Path], None]) -> None:
    work = Path(sys.argv[1])
    try:
        main(work)
    except ItemsFailed as failed:
        rec = failed.record
        write_json(
            work / ERROR_JSON,
            {"step": step, "exc_type": str(rec.get("error_type")), "frames": list(rec.get("frames") or [])},
        )
        sys.exit(1)
    except Exception as exc:  # recorded as type and frames only (S13)
        write_json(work / ERROR_JSON, {"step": step, "exc_type": exc_name(exc), "frames": frames(exc)})
        sys.exit(1)

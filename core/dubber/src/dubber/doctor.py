"""Environment checks for `dubber doctor`. Never raises; failures become ok=False."""

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import BaseModel
from sqlalchemy import text

from dubber.config import GIB, Settings
from dubber.db.session import MIGRATIONS_DIR, open_db
from dubber.remote.kaggle import KaggleClient
from dubber.remote.kaggle_batches import gpu_hours_used
from dubber.url_ingest import ytdlp_version_age_days

STALE_YTDLP_DAYS = 60


class Check(BaseModel):
    name: str
    ok: bool
    required: bool
    detail: str


def _tool_version(binary: str) -> Check:
    path = shutil.which(binary)
    if path is None:
        return Check(name=binary, ok=False, required=True, detail=f"{binary} not found on PATH")
    try:
        out = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return Check(name=binary, ok=False, required=True, detail=f"{binary} could not be run")
    first = out.stdout.splitlines()[0] if out.stdout else ""
    ok = out.returncode == 0
    return Check(name=binary, ok=ok, required=True, detail=first[:80] if ok else f"{binary} failed to run")


def _check_ffmpeg(s: Settings) -> Check:
    c = _tool_version(s.ffmpeg_bin)
    return c.model_copy(update={"name": "ffmpeg"})


def _check_ffprobe(s: Settings) -> Check:
    c = _tool_version(s.ffprobe_bin)
    return c.model_copy(update={"name": "ffprobe"})


def _check_aac(s: Settings) -> Check:
    try:
        out = subprocess.run(
            [s.ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return Check(name="aac encoder", ok=False, required=True, detail="could not list encoders")
    found = any(line.split()[1:2] == ["aac"] for line in out.stdout.splitlines())
    return Check(
        name="aac encoder", ok=found, required=True, detail="native aac available" if found else "missing"
    )


def _check_writable(s: Settings) -> Check:
    try:
        Path(s.data_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=s.data_dir):
            pass
    except OSError:
        return Check(name="data dir writable", ok=False, required=True, detail="cannot write to data dir")
    return Check(name="data dir writable", ok=True, required=True, detail=str(s.data_dir))


def _check_disk(s: Settings) -> Check:
    name = "free disk"
    p = Path(s.data_dir).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        free = shutil.disk_usage(p).free
    except OSError:
        return Check(name=name, ok=False, required=True, detail="could not read disk usage")
    detail = f"{free / GIB:.1f} GB free (need {s.disk_reserve_gb:g})"
    return Check(name=name, ok=free >= s.disk_reserve_gb * GIB, required=True, detail=detail)


def _check_db(s: Settings) -> Check:
    try:
        factory = open_db(s)
        cfg = Config()
        cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
        head = ScriptDirectory.from_config(cfg).get_current_head()
        with factory() as session:
            current = session.execute(text("select version_num from alembic_version")).scalar()
    except Exception:  # noqa: BLE001 - doctor must never raise
        return Check(name="database migrated", ok=False, required=True, detail="database could not be opened")
    return Check(name="database migrated", ok=current == head, required=True, detail=f"revision {current}")


def _check_ytdlp(s: Settings) -> Check:
    res = ytdlp_version_age_days(s)
    if res is None:
        return Check(name="yt-dlp", ok=False, required=False, detail="yt-dlp not available")
    version, age = res
    if age > STALE_YTDLP_DAYS:
        return Check(
            name="yt-dlp", ok=False, required=False, detail=f"{version} is older than {STALE_YTDLP_DAYS} days"
        )
    return Check(name="yt-dlp", ok=True, required=False, detail=version)


def _check_deno(_s: Settings) -> Check:
    path = shutil.which("deno")
    return Check(name="deno", ok=path is not None, required=False, detail=path or "deno not found")


def _kaggle_checks(s: Settings) -> list[Check]:
    """Kaggle CLI, token (present or absent only), username and GPU budget. Required in slice mode."""
    required = s.pipeline == "slice"
    res = KaggleClient(s).check()
    out = [
        Check(
            name="kaggle cli", ok=res.cli_ok, required=required, detail="runs" if res.cli_ok else res.detail
        ),
        Check(
            name="kaggle token present",
            ok=res.token_present,
            required=required,
            detail="present" if res.token_present else "absent (see the Kaggle setup notes)",
        ),
        Check(
            name="kaggle username",
            ok=res.username is not None,
            required=required,
            detail=res.username or "not found; set KAGGLE_USERNAME",
        ),
    ]
    try:
        with open_db(s)() as session:
            used = gpu_hours_used(session)
        left = max(0.0, s.kaggle_gpu_budget_hours - used)
        detail = f"{left:.1f} of {s.kaggle_gpu_budget_hours:g} h left"
        out.append(Check(name="gpu budget left", ok=left > 0, required=required, detail=detail))
    except Exception:  # noqa: BLE001 - doctor must never raise
        out.append(
            Check(
                name="gpu budget left", ok=False, required=required, detail="could not read the batch records"
            )
        )
    return out


def run_doctor(settings: Settings) -> list[Check]:
    checks: list[tuple[str, bool, Callable[[Settings], Check]]] = [
        ("ffmpeg", True, _check_ffmpeg),
        ("ffprobe", True, _check_ffprobe),
        ("aac encoder", True, _check_aac),
        ("data dir writable", True, _check_writable),
        ("free disk", True, _check_disk),
        ("database migrated", True, _check_db),
        ("yt-dlp", False, _check_ytdlp),
        ("deno", False, _check_deno),
    ]
    results: list[Check] = []
    for name, required, fn in checks:
        try:
            results.append(fn(settings))
        except Exception:  # noqa: BLE001 - doctor must never raise
            results.append(Check(name=name, ok=False, required=required, detail="check failed unexpectedly"))
    try:
        results.extend(_kaggle_checks(settings))
    except Exception:  # noqa: BLE001 - doctor must never raise
        results.append(
            Check(
                name="kaggle cli",
                ok=False,
                required=settings.pipeline == "slice",
                detail="check failed unexpectedly",
            )
        )
    return results

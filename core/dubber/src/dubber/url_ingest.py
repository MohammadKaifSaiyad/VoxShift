"""URL ingest helpers (extended by the URL ingest task)."""

import re
import subprocess
from datetime import date

from dubber.config import Settings

_VERSION_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})")


def ytdlp_version_age_days(settings: Settings, today: date | None = None) -> tuple[str, int] | None:
    try:
        proc = subprocess.run(
            [*settings.ytdlp_command, "--version"], capture_output=True, text=True, timeout=20
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    version = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
    m = _VERSION_RE.match(version)
    if not m:
        return None
    try:
        released = date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None
    return version, ((today or date.today()) - released).days

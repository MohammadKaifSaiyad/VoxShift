"""URL ingest helpers (extended by the URL ingest task)."""

import ipaddress
import json
import re
import socket
import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

from dubber.config import Settings
from dubber.errors import Fatal, Retryable

_VERSION_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})")


def ytdlp_version_age_days(settings: Settings, today: date | None = None) -> tuple[str, int] | None:
    try:
        proc = subprocess.run(
            [*settings.ytdlp_command, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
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


FORMAT = (
    "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a][ext=m4a]/b[vcodec^=avc1][ext=mp4]/bv*[ext=mp4]+ba[ext=m4a]/b"
)

_EXTRACTOR_HOSTS: dict[str, tuple[str, ...]] = {"youtube": ("youtube.com", "youtu.be")}
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_ULA = ipaddress.ip_network("fc00::/7")


class UrlRejected(Fatal):
    """The submitted URL is not acceptable."""


def _host_allowed(host: str, settings: Settings) -> bool:
    for name in settings.url_extractors:
        for base in _EXTRACTOR_HOSTS.get(name, ()):
            if host == base or (base != "youtu.be" and host.endswith("." + base)):
                return True
    return False


def _address_blocked(raw: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw.split("%", 1)[0])
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    return ip in _CGNAT if isinstance(ip, ipaddress.IPv4Address) else ip in _ULA


def validate_url(url: str, settings: Settings, resolver: Callable[..., list] = socket.getaddrinfo) -> str:
    try:
        parts = urlsplit(url.strip())
        port = parts.port
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        raise UrlRejected("That is not a valid link.") from None
    if parts.scheme not in ("http", "https"):
        raise UrlRejected("Only http(s) links are accepted.")
    if not host:
        raise UrlRejected("That is not a valid link.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UrlRejected("Links with embedded credentials are not allowed.")
    if port is not None and port not in (80, 443):
        raise UrlRejected("That address is not allowed.")
    if not _host_allowed(host, settings):
        raise UrlRejected("Only YouTube links are supported.")
    try:
        infos = resolver(host, port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise UrlRejected("Could not resolve the video's host.") from None
    if not infos:
        raise UrlRejected("Could not resolve the video's host.")
    for info in infos:
        if _address_blocked(str(info[4][0])):
            raise UrlRejected("That address is not allowed.")
    return url


class UrlMetadata(BaseModel):
    id: str
    title: str
    duration_s: float
    extractor: str


_PRIVATE = (
    "private video",
    "video unavailable",
    "has been removed",
    "not available",
    "members-only",
    "sign in",
)
_TRANSIENT = ("http error 5", "timed out", "connection reset", "temporary failure", "network is unreachable")


def _run(args: list[str], settings: Settings, stderr_log: Path) -> str:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=settings.ytdlp_timeout_s,
        )
    except FileNotFoundError:
        raise Fatal("yt-dlp is not installed; see `dubber doctor`.") from None
    except subprocess.TimeoutExpired as exc:
        _append(stderr_log, _text(exc.stderr) + "\n[timed out]\n")
        raise Retryable("Download failed; will retry.") from None
    _append(stderr_log, proc.stderr or "")
    if proc.returncode != 0:
        low = (proc.stderr or "").lower()
        if any(k in low for k in _PRIVATE):
            raise Fatal("The video is private or unavailable.")
        if any(k in low for k in _TRANSIENT):
            raise Retryable("Download failed; will retry.")
        raise Fatal("Download failed.")
    return proc.stdout


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if isinstance(value, str) else ""


def _append(path: Path, text: str) -> None:
    if not text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)


def fetch_metadata(url: str, settings: Settings, *, stderr_log: Path) -> UrlMetadata:
    out = _run(
        [*settings.ytdlp_command, "--dump-single-json", "--no-playlist", "--no-warnings", url],
        settings,
        stderr_log,
    )
    try:
        data = json.loads(out)
        return UrlMetadata(
            id=str(data["id"]),
            title=str(data.get("title") or ""),
            duration_s=float(data["duration"]),
            extractor=str(data.get("extractor") or ""),
        )
    except (ValueError, KeyError, TypeError):
        raise Fatal("Could not read the video's details.") from None


def download(url: str, dest_dir: Path, settings: Settings, *, stderr_log: Path) -> Path:
    out = _run(
        [
            *settings.ytdlp_command,
            "--no-playlist",
            "--no-warnings",
            "-f",
            FORMAT,
            "--merge-output-format",
            "mp4",
            "-o",
            str(dest_dir / "%(id)s.%(ext)s"),
            "--print",
            "after_move:filepath",
            url,
        ],
        settings,
        stderr_log,
    )
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        raise Fatal("Download failed.")
    path = Path(lines[-1])
    if not path.is_file() or not path.resolve().is_relative_to(dest_dir.resolve()):
        raise Fatal("Download failed.")
    return path

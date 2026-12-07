"""Wrapper around the official Kaggle CLI (run through `Settings.kaggle_cli`).

Raw CLI stdout/stderr go only to a caller-supplied log file; exceptions carry fixed text.
The token's contents are never read: only its presence is checked.
"""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dubber.config import Settings
from dubber.errors import Fatal, Retryable

DEFAULT_TIMEOUT_S = 120.0
DOWNLOAD_TIMEOUT_S = 1800.0
ACCELERATOR = "NvidiaTeslaT4"

_AUTH = ("401", "403", "unauthorized", "credentials")
_TRANSIENT = (
    "connection",
    "timed out",
    "timeout",
    "name resolution",
    "temporary failure",
    "network is unreachable",
    "nodename nor servname",
    "max retries exceeded",
)
_HTTP_5XX = re.compile(r"\b5\d\d\b")
_STATUS_RE = re.compile(r'has status "([^"]*)"')
_USERNAME_RE = re.compile(r"^\s*-?\s*username\s*:\s*(\S+)\s*$", re.MULTILINE | re.IGNORECASE)
# The CLI prints some server-side failures on stdout and still exits 0.
_STDOUT_ERRORS = ("creation error", "push error")


class KernelState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    ERROR = "error"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


class KaggleNotSetUp(Fatal):
    def __init__(self, reason: str) -> None:
        super().__init__(f"Kaggle is not set up: {reason}. Run `dubber doctor`.")


class KaggleTransient(Retryable):
    """Network or server hiccup; safe to retry."""


@dataclass
class KaggleCheck:
    cli_ok: bool
    token_present: bool
    username: str | None
    detail: str


_STATE_BY_NAME = {
    "QUEUED": KernelState.QUEUED,
    "NEW_SCRIPT": KernelState.QUEUED,
    "RUNNING": KernelState.RUNNING,
    "COMPLETE": KernelState.COMPLETE,
    "ERROR": KernelState.ERROR,
    "CANCEL_REQUESTED": KernelState.CANCELLED,
    "CANCEL_ACKNOWLEDGED": KernelState.CANCELLED,
    "CANCELLED": KernelState.CANCELLED,
}


def parse_kernel_state(stdout: str) -> KernelState:
    """Parse `<ref> has status "KernelWorkerStatus.COMPLETE"`; anything else is UNKNOWN."""
    m = _STATUS_RE.search(stdout)
    if not m:
        return KernelState.UNKNOWN
    name = m.group(1).rsplit(".", 1)[-1].strip().upper()
    return _STATE_BY_NAME.get(name, KernelState.UNKNOWN)


@dataclass
class _Result:
    returncode: int
    stdout: str
    stderr: str


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if isinstance(value, str) else ""


def _append(path: Path | None, text: str) -> None:
    if path is None or not text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)


class KaggleClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._username: str | None = None

    # -- plumbing ---------------------------------------------------------------------------

    def _exec(self, args: list[str], *, log_path: Path | None, timeout_s: float) -> _Result:
        label = " ".join(args[:2])
        try:
            proc = subprocess.run(
                [*self._settings.kaggle_cli, *args],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except FileNotFoundError:
            raise KaggleNotSetUp("the Kaggle CLI is not installed") from None
        except subprocess.TimeoutExpired as exc:
            _append(log_path, f"$ kaggle {label}\n{_text(exc.stdout)}{_text(exc.stderr)}\n[timed out]\n")
            raise KaggleTransient("Kaggle did not answer in time; will retry.") from None
        _append(
            log_path, f"$ kaggle {label} (exit {proc.returncode})\n{proc.stdout or ''}{proc.stderr or ''}\n"
        )
        return _Result(proc.returncode, proc.stdout or "", proc.stderr or "")

    def _map_failure(self, res: _Result, args: list[str]) -> Exception:
        low = (res.stderr + "\n" + res.stdout).lower()
        if any(k in low for k in _AUTH):
            return KaggleNotSetUp("Kaggle rejected the credentials")
        if any(k in low for k in _TRANSIENT) or _HTTP_5XX.search(low):
            return KaggleTransient("Kaggle is unreachable right now; will retry.")
        return Fatal(f"Kaggle command failed: {' '.join(args[:2])}.")

    def _run(self, args: list[str], *, log_path: Path | None, timeout_s: float = DEFAULT_TIMEOUT_S) -> str:
        res = self._exec(args, log_path=log_path, timeout_s=timeout_s)
        if res.returncode != 0:
            raise self._map_failure(res, args)
        if any(k in res.stdout.lower() for k in _STDOUT_ERRORS):
            raise Fatal(f"Kaggle command failed: {' '.join(args[:2])}.")
        return res.stdout

    # -- setup checks -----------------------------------------------------------------------

    def check(self, *, log_path: Path | None = None) -> KaggleCheck:
        """Never raises. Token presence is checked without reading the token."""
        kdir = Path.home() / ".kaggle"
        token = (
            bool(os.environ.get("KAGGLE_API_TOKEN"))
            or (kdir / "access_token").exists()
            or (kdir / "kaggle.json").exists()
        )
        try:
            res = self._exec(["--version"], log_path=log_path, timeout_s=DEFAULT_TIMEOUT_S)
            cli_ok = res.returncode == 0
        except (KaggleNotSetUp, KaggleTransient):
            cli_ok = False
        try:
            name: str | None = self.username(log_path=log_path)
        except (KaggleNotSetUp, KaggleTransient, Fatal):
            name = None
        if not cli_ok:
            detail = "the Kaggle CLI did not run"
        elif not token:
            detail = "no Kaggle token found"
        elif name is None:
            detail = "no Kaggle username; set KAGGLE_USERNAME"
        else:
            detail = "ok"
        return KaggleCheck(cli_ok=cli_ok, token_present=token, username=name, detail=detail)

    def username(self, *, log_path: Path | None = None) -> str:
        if self._settings.kaggle_username:
            return self._settings.kaggle_username
        if self._username:
            return self._username
        try:
            out = self._run(["config", "view"], log_path=log_path)
        except (Fatal, Retryable):
            out = ""
        m = _USERNAME_RE.search(out)
        if m and m.group(1).lower() != "none":
            self._username = m.group(1)
            return self._username
        raise KaggleNotSetUp("no Kaggle username; set KAGGLE_USERNAME")

    # -- datasets ---------------------------------------------------------------------------

    def create_dataset(self, folder: Path, slug: str, title: str, *, log_path: Path | None = None) -> str:
        ref = f"{self.username(log_path=log_path)}/{slug}"
        (folder / "dataset-metadata.json").write_text(
            json.dumps(
                {"title": title, "id": ref, "licenses": [{"name": "unknown"}], "isPrivate": True},
                indent=2,
            ),
            encoding="utf-8",
        )
        self._run(["datasets", "create", "-p", str(folder), "-q"], log_path=log_path)
        return ref

    def dataset_status(self, ref: str, *, log_path: Path | None = None) -> str:
        """Plain status text from `datasets status` (for example "ready")."""
        return self._run(["datasets", "status", ref], log_path=log_path).strip().lower()

    def delete_dataset(self, ref: str, *, log_path: Path | None = None) -> bool:
        return self._delete(["datasets", "delete", "-y", ref], log_path)

    # -- kernels ----------------------------------------------------------------------------

    def push_kernel(self, folder: Path, timeout_s: int, *, log_path: Path | None = None) -> str:
        try:
            meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
            ref = str(meta["id"])
        except (OSError, ValueError, KeyError, TypeError):
            raise Fatal("The kernel folder has no readable kernel-metadata.json.") from None
        if meta.get("is_private") is not True:
            raise Fatal("Refusing to push a kernel that is not marked private.")
        self._run(
            ["kernels", "push", "-p", str(folder), "--accelerator", ACCELERATOR, "--timeout", str(timeout_s)],
            log_path=log_path,
        )
        return ref

    def status(self, ref: str, *, log_path: Path | None = None) -> KernelState:
        return parse_kernel_state(self._run(["kernels", "status", ref], log_path=log_path))

    def download_output(self, ref: str, dest: Path, *, log_path: Path | None = None) -> None:
        """Download the kernel's output files into the directory `dest`."""
        dest.mkdir(parents=True, exist_ok=True)
        self._run(
            ["kernels", "output", ref, "-p", str(dest), "-o", "-q"],
            log_path=log_path,
            timeout_s=DOWNLOAD_TIMEOUT_S,
        )

    def delete_kernel(self, ref: str, *, log_path: Path | None = None) -> bool:
        return self._delete(["kernels", "delete", "-y", ref], log_path)

    def session_seconds(self, ref: str, *, log_path: Path | None = None) -> float | None:
        """The CLI (2.2.5) reports no session duration, so this is always None."""
        return None

    def _delete(self, args: list[str], log_path: Path | None) -> bool:
        res = self._exec(args, log_path=log_path, timeout_s=DEFAULT_TIMEOUT_S)
        if res.returncode == 0:
            return True
        if res.returncode == 2 and "invalid choice" in res.stderr.lower():
            return False
        raise self._map_failure(res, args)

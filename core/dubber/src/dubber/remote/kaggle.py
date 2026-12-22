"""Wrapper around the official Kaggle CLI (run through `Settings.kaggle_cli`).

Raw CLI stdout/stderr go only to a caller-supplied log file; exceptions carry fixed text.
The token's contents are never read: only its presence is checked.
"""

import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dubber.config import Settings
from dubber.errors import Fatal, Retryable

DEFAULT_TIMEOUT_S = 120.0
UPLOAD_TIMEOUT_S = 1800.0
PUSH_TIMEOUT_S = 1800.0
DOWNLOAD_TIMEOUT_S = 1800.0
KILL_GRACE_S = 5.0
KILL_WAIT_S = 10.0
ACCELERATOR = "NvidiaTeslaT4"
# `datasets status` prints the lower-cased DatabundleVersionStatus name; this is the ready one.
DATASET_READY = "ready"
_DATASET_DEAD = ("failed", "deleted")

_AUTH_RE = re.compile(r"\b40[13]\b")
_AUTH_PHRASES = ("unauthorized", "credentials", "authentication required")
_FORBIDDEN_ONLY_RE = re.compile(r"\b403\b")
_UNAUTHORIZED_RE = re.compile(r"\b401\b")
_RATE_RE = re.compile(r"\b429\b")
_RATE_PHRASES = ("too many requests", "rate limited")
_SERVER_PHRASES = ("server error", "service unavailable", "bad gateway", "gateway time-out")
_TRANSIENT_PHRASES = (
    "connection",
    "timed out",
    "name resolution",
    "temporary failure",
    "network is unreachable",
    "nodename nor servname",
    "max retries exceeded",
)
_NOT_FOUND_RE = re.compile(r"\b404\b")
_DENIED = "permission 'kernels.get' was denied"
_INVALID_SOURCES_RE = re.compile(r"not valid dataset sources[^\[]*\[([^\]]*)\]")
_REF_RE = re.compile(r"[\w.-]+/[\w.-]+")
_STATUS_RE = re.compile(r'has status "([^"]*)"')
_USERNAME_RE = re.compile(r"^\s*-?\s*username\s*:\s*(\S+)\s*$", re.MULTILINE | re.IGNORECASE)
_PUSH_URL_RE = re.compile(r"kaggle\.com/code/([\w.-]+/[\w.-]+)")
# The CLI prints some server-side failures on stdout and still exits 0.
_STDOUT_ERRORS = {"datasets create": "creation error", "kernels push": "push error"}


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


class KaggleForbidden(KaggleNotSetUp):
    """A bare 403 ("You don't have access to this resource"), with no sign of rejected credentials.

    Everywhere it is a set-up failure like any KaggleNotSetUp, except while waiting for a dataset we
    have just created: Kaggle answers 403 until a new private dataset is visible (first real 60-minute
    run, 2026-12-22)."""


class KaggleTransient(Retryable):
    """Network or server hiccup; safe to retry."""


class KaggleNotFound(Fatal):
    """Kaggle answered 404 / not found for the requested object."""


class KaggleSourcesInvalid(Fatal):
    """Kaggle accepted the push (a kernel version exists) but its dataset source is missing or failed."""

    def __init__(self) -> None:
        super().__init__("The Kaggle dataset for this run is missing or failed.")


class KaggleDatasetNotReady(Retryable):
    """The push ran but Kaggle could not attach the dataset yet."""

    def __init__(self) -> None:
        super().__init__("The Kaggle dataset is not ready yet.")


class KagglePushUnknown(Retryable):
    """A push may or may not have reached Kaggle; check `status(ref)` before pushing again."""

    def __init__(self, user_message: str = "The Kaggle push may or may not have gone through.") -> None:
        super().__init__(user_message)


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

    def _exec(
        self,
        args: list[str],
        *,
        log_path: Path | None,
        timeout_s: float | None = None,
        on_timeout: type[Retryable] = KaggleTransient,
    ) -> _Result:
        label = " ".join(args[:2])
        limit = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
        try:
            proc = subprocess.Popen(
                [*self._settings.kaggle_cli, *args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except OSError:
            raise KaggleNotSetUp("the Kaggle CLI is not installed or cannot run") from None
        try:
            out, err = proc.communicate(timeout=limit)
        except KeyboardInterrupt:
            _kill_group(proc)
            raise
        except subprocess.TimeoutExpired:
            out, err = _kill_group(proc)
            _append(log_path, f"$ kaggle {label}\n{out}{err}\n[timed out]\n")
            raise on_timeout("Kaggle did not answer in time; will retry.") from None
        _append(log_path, f"$ kaggle {label} (exit {proc.returncode})\n{out}{err}\n")
        return _Result(proc.returncode, out or "", err or "")

    @staticmethod
    def _failed(args: list[str]) -> Fatal:
        return Fatal(f"Kaggle command failed: {' '.join(args[:2])}.")

    def _map_failure(self, res: _Result, args: list[str]) -> Exception:
        low = (res.stderr + "\n" + res.stdout).lower()
        if res.returncode == 2 and ("usage:" in low or "error: argument" in low):
            return self._failed(args)
        if _DENIED in low:
            return Fatal("Kaggle denied access to this notebook; check the account in `dubber doctor`.")
        if _AUTH_RE.search(low) or any(k in low for k in _AUTH_PHRASES):
            bare_403 = (
                _FORBIDDEN_ONLY_RE.search(low) is not None
                and _UNAUTHORIZED_RE.search(low) is None
                and not any(k in low for k in _AUTH_PHRASES)
            )
            return (KaggleForbidden if bare_403 else KaggleNotSetUp)("Kaggle rejected the credentials")
        if _RATE_RE.search(low) or any(
            k in low for k in _RATE_PHRASES + _SERVER_PHRASES + _TRANSIENT_PHRASES
        ):
            return KaggleTransient("Kaggle is unreachable right now; will retry.")
        if _NOT_FOUND_RE.search(low) or "not found" in low:
            return KaggleNotFound(self._failed(args).user_message)
        return self._failed(args)

    def _run(
        self,
        args: list[str],
        *,
        log_path: Path | None,
        timeout_s: float | None = None,
        on_timeout: type[Retryable] = KaggleTransient,
    ) -> str:
        res = self._exec(args, log_path=log_path, timeout_s=timeout_s, on_timeout=on_timeout)
        if res.returncode != 0:
            raise self._map_failure(res, args)
        marker = _STDOUT_ERRORS.get(" ".join(args[:2]))
        if marker and marker in res.stdout.lower():
            raise self._failed(args)
        return res.stdout

    # -- setup checks -----------------------------------------------------------------------

    def check(self, *, log_path: Path | None = None) -> KaggleCheck:
        """Never raises. Token presence is checked without reading the token."""
        kdir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
        token = bool(os.environ.get("KAGGLE_API_TOKEN")) or any(
            (kdir / n).exists() for n in ("access_token", "kaggle.json", "credentials.json")
        )
        try:
            res = self._exec(["--version"], log_path=log_path)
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
        """Create a private dataset. Idempotent: an already-used slug (deterministic per batch) is fine."""
        ref = f"{self.username(log_path=log_path)}/{slug}"
        (folder / "dataset-metadata.json").write_text(
            json.dumps(
                {"title": title, "id": ref, "licenses": [{"name": "unknown"}], "isPrivate": True},
                indent=2,
            ),
            encoding="utf-8",
        )
        args = ["datasets", "create", "-p", str(folder), "-q"]
        res = self._exec(args, log_path=log_path, timeout_s=UPLOAD_TIMEOUT_S)
        if res.returncode != 0:
            raise self._map_failure(res, args)
        low = res.stdout.lower()
        if "creation error" not in low:
            return ref
        if f'requested slug "{slug.lower()}" is already in use' in low:
            try:
                self.dataset_status(ref, log_path=log_path)
            except KaggleNotFound:
                raise Fatal("The Kaggle dataset name is taken but the dataset is not visible.") from None
            return ref
        if "already in use" in low:
            raise Fatal("A Kaggle dataset with this title already exists.")
        raise self._failed(args)

    def dataset_status(self, ref: str, *, log_path: Path | None = None) -> str:
        """The status word from `datasets status` (lower-case, "ready" when usable): its last line that is
        not a CLI warning (kaggle 2.2.5 prints an upgrade warning on stdout once a newer release exists)."""
        out = self._run(["datasets", "status", ref], log_path=log_path)
        lines = [ln.strip() for ln in out.splitlines()]
        kept = [ln for ln in lines if ln and not ln.lower().startswith("warning:")]
        return kept[-1].lower() if kept else ""

    def wait_dataset_ready(
        self, ref: str, timeout_s: float = 600, poll_s: float = 10, *, log_path: Path | None = None
    ) -> None:
        """Poll a dataset we have just created until it is ready. Not visible yet (404, or a bare 403)
        and network trouble keep polling until the deadline; a 403 still there then is raised as is."""
        deadline = time.monotonic() + timeout_s
        while True:
            forbidden: KaggleForbidden | None = None
            try:
                state = self.dataset_status(ref, log_path=log_path)
            except (KaggleTransient, KaggleNotFound):
                state = ""  # not reachable or not visible yet; keep polling until the deadline
            except KaggleForbidden as exc:
                state, forbidden = "", exc  # a new private dataset answers 403 until it is visible
            if state == DATASET_READY:
                return
            if state in _DATASET_DEAD:
                raise Fatal("The Kaggle dataset failed to process.")
            if time.monotonic() >= deadline:
                if forbidden is not None:
                    raise forbidden
                raise KaggleTransient("The Kaggle dataset is still processing; will retry.")
            time.sleep(poll_s)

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
        args = [
            "kernels",
            "push",
            "-p",
            str(folder),
            "--accelerator",
            ACCELERATOR,
            "--timeout",
            str(timeout_s),
        ]
        res = self._exec(args, log_path=log_path, timeout_s=PUSH_TIMEOUT_S, on_timeout=KagglePushUnknown)
        if res.returncode != 0:
            exc = self._map_failure(res, args)
            if isinstance(exc, KaggleTransient):
                raise KagglePushUnknown() from None
            raise exc
        low = res.stdout.lower()
        if "push error" in low:
            raise self._failed(args)
        if "not valid dataset sources" in low:
            self._explain_invalid_sources(res.stdout, meta, log_path)
        m = _PUSH_URL_RE.search(res.stdout)
        return m.group(1) if m else ref

    def _explain_invalid_sources(self, stdout: str, meta: dict[str, object], log_path: Path | None) -> None:
        """Raise NotReady if every listed source exists and is ready or processing; Fatal otherwise."""
        m = _INVALID_SOURCES_RE.search(stdout)
        listed = _REF_RE.findall(m.group(1)) if m else []
        sources = listed or [str(d) for d in meta.get("dataset_sources") or []]  # type: ignore[attr-defined]
        for ref in sources:
            try:
                state = self.dataset_status(ref, log_path=log_path)
            except KaggleNotFound:
                raise KaggleSourcesInvalid() from None
            if state in _DATASET_DEAD:
                raise KaggleSourcesInvalid()
        raise KaggleDatasetNotReady()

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
        res = self._exec(args, log_path=log_path)
        if res.returncode == 0:
            return True
        low = (res.stderr + "\n" + res.stdout).lower()
        if res.returncode == 2 and "invalid choice" in low:
            return False
        exc = self._map_failure(res, args)
        if isinstance(exc, KaggleNotFound):
            return True  # already gone
        raise exc


def _kill_group(proc: "subprocess.Popen[str]") -> tuple[str, str]:
    """Stop the CLI and everything it started: SIGTERM, then SIGKILL after a short grace."""
    for sig, wait in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, KILL_WAIT_S)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=wait)
            return out or "", err or ""
        except subprocess.TimeoutExpired:
            continue
    return "", ""

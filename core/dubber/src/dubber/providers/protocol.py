"""Run a provider as an isolated subprocess: request.json in, result.json out."""

import json
import os
import signal
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from dubber.errors import DubberError, Fatal, LicenseBlockedError, NeedsSmallerConfig, Retryable

_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
_OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYTHONNOUSERSITE": "1",
}
_ERRORS: dict[str, type[DubberError]] = {
    "Retryable": Retryable,
    "NeedsSmallerConfig": NeedsSmallerConfig,
    "Fatal": Fatal,
    "LicenseBlockedError": LicenseBlockedError,
}
_DEFAULT_ERROR_MESSAGE = "The provider reported an error without details."
_NO_RESULT_MESSAGE = "The provider finished without a valid result."
_TIMEOUT_MESSAGE = "The provider timed out and was stopped."
_OOM_MESSAGE = "The provider was killed, likely out of memory; try a smaller configuration."
_BAD_EXIT_MESSAGE = "The provider exited abnormally."


class ProviderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    stage: str
    inputs: dict[str, str]
    config: dict[str, object]
    model_lock_ids: list[str]
    device: str


class ProviderResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    status: Literal["ok", "error"]
    error_type: Literal["Retryable", "NeedsSmallerConfig", "Fatal", "LicenseBlockedError"] | None = None
    error_message: str | None = None
    outputs: dict[str, str] = {}


def read_events(run_dir: Path) -> list[dict[str, object]]:
    path = run_dir / "events.ndjson"
    if not path.exists():
        return []
    events: list[dict[str, object]] = []
    for raw in path.read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue  # truncated or corrupt line
        if isinstance(rec, dict):
            events.append(rec)
    return events


def offline_env(base: Mapping[str, str]) -> dict[str, str]:
    env = {k: base[k] for k in _PASSTHROUGH if k in base}
    env.update(_OFFLINE)
    return env


def _stop_group(proc: "subprocess.Popen[bytes]", grace_s: float) -> None:
    pgid = proc.pid  # start_new_session makes the child its own group leader
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)  # also reaps stragglers in the group
    except ProcessLookupError:
        pass
    proc.wait()


def _load_result(run_dir: Path) -> ProviderResult:
    try:
        return ProviderResult.model_validate_json((run_dir / "result.json").read_bytes())
    except (OSError, ValidationError, ValueError):
        raise Fatal(_NO_RESULT_MESSAGE) from None


def run_provider(
    command: list[str],
    run_dir: Path,
    request: ProviderRequest,
    *,
    timeout_s: float,
    extra_env: Mapping[str, str] | None = None,
    kill_grace_s: float = 10.0,
) -> ProviderResult:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "request.json").write_text(request.model_dump_json(), encoding="utf-8")
    env = offline_env(os.environ)
    if extra_env:
        env.update(extra_env)
    with (run_dir / "stderr.log").open("ab") as log:
        proc = subprocess.Popen(
            [*command, str(run_dir)],
            cwd=run_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _stop_group(proc, kill_grace_s)
            raise Retryable(_TIMEOUT_MESSAGE) from None
        except BaseException:
            _stop_group(proc, kill_grace_s)
            raise
    if proc.returncode == -signal.SIGKILL:
        raise NeedsSmallerConfig(_OOM_MESSAGE)
    result = _load_result(run_dir)
    if result.status == "error":
        exc = _ERRORS.get(result.error_type or "Fatal", Fatal)
        raise exc(result.error_message or _DEFAULT_ERROR_MESSAGE)
    if proc.returncode != 0:
        raise Fatal(_BAD_EXIT_MESSAGE)
    return result

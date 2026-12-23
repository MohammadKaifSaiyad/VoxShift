"""Kaggle entry point of the demo-slice runner: stdlib-only orchestrator on Kaggle's system Python (S12).

`main()` verifies the attached dataset before installing anything (S8), installs one uv venv per model
family from pins.json (D-108), runs each step script as a subprocess in its venv, applies the slice_core
filters, and moves only result.zip into /kaggle/working (S5). Venvs, caches, step files and logs live
under /tmp. The kernel stdout carries only stage names, counts, durations, model ids and versions; step
output goes to files under <work>/logs, and step failures are reported as type and frames only (S13).
Every install command and step is bounded by the run deadline, T0 + config["deadline_s"] (S17); a command
still running then is killed with its whole process group and the run fails with nothing in
/kaggle/working.
"""

import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import slice_core
import step_common
from slice_core import Seg

PINS_NAME = "pins.json"
CONFIG_NAME = "config.json"
BLACKLIST_NAME = "hallucination_blacklist.tr.txt"
RESULT_ZIP = "result.zip"
UV_REQUIREMENTS = "uv-requirements.txt"
MT_BATCH = 16
MT_MAX_LENGTH = 512
TTS_SAMPLE_RATE = 24000
TTS_TRIM_PAD_S = 0.1
DEFAULT_DEADLINE_S = 3600.0  # used when the config carries no deadline_s
INSTALL_TIMEOUT_S = 1800.0  # one install command at most, within the run deadline
INSTALL_TAIL_ON_FAILURE = 40  # install-log lines shown in the runner log when a command fails
INSTALL_TAIL_ON_TIMEOUT = 20  # ... and when it times out (M7)
MAX_ITEM_ERRORS_LOGGED = 5

Log = Callable[[str], None]


def log(msg: str) -> None:
    print(f"[vs] {msg}", flush=True)


class RunnerError(Exception):
    """A runner failure with a fixed, text-free message."""


class StepFailed(RunnerError):
    def __init__(self, step: str, exc_type: str) -> None:
        super().__init__(f"The {step} step failed ({exc_type}).")
        self.step = step
        self.exc_type = exc_type


class DeadlineReached(RunnerError):
    def __init__(self) -> None:
        super().__init__("Run deadline reached.")


def run_deadline(t0: float, config: dict[str, Any]) -> float:
    """T0 + config["deadline_s"] (the Mac sets it to the kernel timeout minus 120 s), or T0 + 3600 s."""
    value = config.get("deadline_s", DEFAULT_DEADLINE_S)
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < math.inf:
        raise RunnerError("The run config has an invalid deadline_s.")
    return t0 + float(value)


def time_left(deadline: float) -> float:
    """Seconds until `deadline`; raises DeadlineReached when none are left."""
    left = deadline - time.time()
    if left <= 0:
        raise DeadlineReached()
    return left


@dataclass(frozen=True)
class TtsItem:
    idx: int
    text: str
    out: Path


@dataclass
class Models:
    """The three model families. Tests inject fakes; `real_models` runs the step subprocesses.

    `synthesize` takes the whole batch (one model load) and returns gen_dur per synthesized idx; a missing
    idx means that item failed (`tts_failed`). `translate` returns one line per input ("" when it failed).
    """

    transcribe: Callable[[Path, dict[str, Any]], list[Seg]]
    translate: Callable[[list[str], dict[str, Any]], list[str]]
    synthesize: Callable[[list[TtsItem], dict[str, Any]], dict[int, float]]


@dataclass(frozen=True)
class Env:
    python: str
    packages: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Paths:
    input_root: Path = Path("/kaggle/input")
    working: Path = Path("/kaggle/working")
    work: Path = Path("/tmp/vs_work")
    venvs: Path = Path("/tmp")
    cache: Path = Path("/tmp/vs_cache")
    src: Path = Path(__file__).resolve().parent

    @classmethod
    def from_env(cls) -> "Paths":
        d = cls()
        e = os.environ.get
        return cls(
            input_root=Path(e("VS_INPUT_ROOT", str(d.input_root))),
            working=Path(e("VS_WORKING", str(d.working))),
            work=Path(e("VS_WORK_DIR", str(d.work))),
            venvs=Path(e("VS_VENV_DIR", str(d.venvs))),
            cache=Path(e("VS_CACHE_DIR", str(d.cache))),
            src=Path(e("VS_SRC_DIR", str(d.src))),
        )

    def venv(self, family: str) -> Path:
        return self.venvs / f"vs_venv_{family}"


# --- the pipeline ----------------------------------------------------------------------------------


def run(
    dataset_dir: Path,
    work: Path,
    out_zip: Path,
    models: Models,
    log: Log,
    *,
    config: dict[str, Any] | None = None,
    blacklist: Iterable[str] = (),
    t0: float | None = None,
    extra: dict[str, Any] | None = None,
    verified: tuple[dict[str, Any], Path] | None = None,
) -> dict[str, Any]:
    """verify_inputs -> transcribe -> filter -> merge -> translate (validated) -> synthesize -> write_result.

    Returns the report as written to outputs/report.json (with counts). A partial MT or TTS failure keeps
    those segments original (`skip_reason`); a stage that failed on every one of its N >= 1 items fails
    the run, so no zero-dub result is written and reused."""
    t0 = time.time() if t0 is None else t0
    cfg = dict(config or {})
    work.mkdir(parents=True, exist_ok=True)
    if verified is None:
        verified = slice_core.verify_inputs(dataset_dir, work / "in")
        log("inputs verified")
    request, wav = verified

    t = time.time()
    segs = models.transcribe(wav, cfg)
    asr_s = time.time() - t
    log(f"asr: {len(segs)} raw segments in {asr_s:.1f} s")

    segs = slice_core.merge_segments(slice_core.filter_segments(segs, set(blacklist)))
    todo = [s for s in segs if s.skip_reason is None]
    log(f"filter and merge: {len(segs)} segments, {len(todo)} to translate")

    t = time.time()
    lines = models.translate([s.text for s in todo], cfg) if todo else []
    if len(lines) != len(todo):
        raise RunnerError("The translation step returned the wrong number of lines.")
    if todo and not any(isinstance(tgt, str) and tgt.strip() for tgt in lines):
        raise RunnerError("The translation step translated no line.")
    for s, tgt in zip(todo, lines, strict=True):
        if isinstance(tgt, str) and slice_core.valid_translation(s.text, tgt):
            s.tgt = tgt.strip()
        else:
            s.skip_reason = "translation_failed"
    mt_s = time.time() - t
    dub = [s for s in todo if s.skip_reason is None]
    log(f"mt: {len(dub)} translated, {len(todo) - len(dub)} rejected in {mt_s:.1f} s")

    t = time.time()
    tts_dir = work / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    items = [TtsItem(s.idx, s.tgt or "", tts_dir / f"segment_{s.idx:06d}.wav") for s in dub]
    durations = models.synthesize(items, cfg) if items else {}
    for s, item in zip(dub, items, strict=True):
        d = durations.get(s.idx)
        if isinstance(d, int | float) and 0.0 < d < float("inf") and item.out.is_file():
            s.tts_file, s.gen_dur = str(item.out), float(d)
        else:
            s.skip_reason = "tts_failed"
    tts_s = time.time() - t
    dubbed = sum(1 for s in segs if s.tts_file)
    log(f"tts: {dubbed} synthesized, {len(dub) - dubbed} failed in {tts_s:.1f} s")
    if items and not dubbed:
        raise RunnerError("The TTS step synthesized no segment.")

    report = {
        **(extra or {}),
        "runner": "kaggle_slice",
        "asr_s": round(asr_s, 3),
        "mt_s": round(mt_s, 3),
        "tts_s": round(tts_s, 3),
        "dubbed": dubbed,
        "runner_elapsed_s": round(time.time() - t0, 3),
    }
    slice_core.write_result(work, request, segs, report, out_zip)
    with zipfile.ZipFile(out_zip) as zf:
        full: dict[str, Any] = json.loads(zf.read("outputs/report.json"))
    log(f"result written: {dubbed} of {len(segs)} segments dubbed")
    return full


# --- step subprocesses (S12/S13) -------------------------------------------------------------------

_EXC_TYPE = re.compile(r"[\w.]{1,200}")
_FRAME = re.compile(r"[\w./<> -]{1,300}:\d{1,7}:[\w<>.]{1,200}")


def _record(raw: Any) -> tuple[str, list[str]]:
    """Exception type and frames from a step's error record; anything else in it is dropped."""
    if not isinstance(raw, dict):
        return "unknown", []
    exc_type = raw.get("exc_type", raw.get("error_type"))
    name = exc_type if isinstance(exc_type, str) and _EXC_TYPE.fullmatch(exc_type) else "unknown"
    found = raw.get("frames")
    frames = (
        [f for f in found if isinstance(f, str) and _FRAME.fullmatch(f)] if isinstance(found, list) else []
    )
    return name, frames


def _where(frames: list[str]) -> str:
    return " < ".join(reversed(frames[-6:])) or "no frames"


def _run_group(
    argv: list[str],
    *,
    stdout: Any,
    stderr: Any,
    env: dict[str, str] | None,
    timeout_s: float,
    cwd: Path | None = None,
) -> tuple[int, bytes | None]:
    """Run `argv` as the leader of a new process group and return (exit code, captured stdout). On timeout,
    kill the whole group (the command and anything it started) and re-raise TimeoutExpired."""
    with subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        env=env,
        cwd=cwd,
        start_new_session=True,
    ) as proc:
        try:
            out, _err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # the leader is not reaped yet, so its group id is ours
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        return proc.returncode, out


def run_step(
    script: Path, python: str, work: Path, *, env: dict[str, str] | None, timeout_s: float, log: Log
) -> None:
    """`<python> <script> <work>`, output to <work>/logs/<step>.log; raises StepFailed on any failure.

    `timeout_s` is the time left until the run deadline: a step still running then is killed with its
    process group and DeadlineReached is raised."""
    step = script.stem.removesuffix("_step")
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    error_json = work / step_common.ERROR_JSON
    error_json.unlink(missing_ok=True)
    t = time.time()
    with (logs / f"{step}.log").open("ab") as out:
        try:
            returncode, _ = _run_group(
                [python, str(script), str(work)],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=work,
                timeout_s=timeout_s,
            )
        except subprocess.TimeoutExpired:
            log(f"step {step}: killed at the run deadline after {time.time() - t:.0f} s")
            raise DeadlineReached() from None
    if returncode != 0:
        if error_json.is_file():
            try:
                exc_type, frames = _record(step_common.read_json(error_json))
            except (OSError, ValueError):
                exc_type, frames = "unknown", []
            log(f"step {step} failed: {exc_type} at {_where(frames)}")
        else:
            exc_type = f"exit code {returncode}"
            log(f"step {step} crashed with {exc_type} and no error record")
        raise StepFailed(step, exc_type)
    log(f"step {step}: done in {time.time() - t:.1f} s")


def _nvidia_lib_dirs(python: str) -> list[str]:
    """CUDA libraries the ASR venv's nvidia-* wheels ship (ctranslate2 loads them from LD_LIBRARY_PATH)."""
    venv = Path(python).parent.parent  # <venv>/bin/python; not resolved: it is a symlink
    return sorted(str(p) for p in venv.glob("lib/python3*/site-packages/nvidia/*/lib") if p.is_dir())


def real_models(
    pins: dict[str, Any],
    config: dict[str, Any],
    *,
    envs: dict[str, Env],
    step_dir: Path,
    work: Path,
    log: Log,
    env: dict[str, str] | None = None,
    deadline: float | None = None,
) -> Models:
    """Models whose calls run the step scripts in `step_dir`: ASR in the asr venv, MT and TTS in the tts
    venv (S12). Each step gets the time left until `deadline` (default: one hour from now)."""
    base_env = dict(os.environ if env is None else env)
    models = pins["models"]
    end = time.time() + DEFAULT_DEADLINE_S if deadline is None else deadline

    def call(step: str, family: str, out_name: str, doc: dict[str, Any]) -> Any:
        left = time_left(end)  # no step starts after the deadline
        work.mkdir(parents=True, exist_ok=True)
        (work / out_name).unlink(missing_ok=True)
        step_common.write_json(work / f"{step}_in.json", doc)
        child_env = dict(base_env)
        libs = _nvidia_lib_dirs(envs[family].python) if family == "asr" else []
        if libs:
            inherited = [p for p in base_env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
            child_env["LD_LIBRARY_PATH"] = os.pathsep.join([*libs, *inherited])
        run_step(
            step_dir / f"{step}_step.py",
            envs[family].python,
            work,
            env=child_env,
            timeout_s=left,
            log=log,
        )
        try:
            return step_common.read_json(work / out_name)
        except (OSError, ValueError):
            raise RunnerError(f"The {step} step wrote no readable output.") from None

    def transcribe(wav: Path, cfg: dict[str, Any]) -> list[Seg]:
        c = {**config, **cfg}
        doc = call(
            "asr",
            "asr",
            "asr_segments.json",
            {"wav": str(wav), **models["asr"], "beam_size": int(c["slice_asr_beam_size"])},
        )
        try:
            return [
                Seg(
                    idx=i,
                    start=float(d["start"]),
                    end=float(d["end"]),
                    text=str(d["text"]),
                    no_speech_prob=float(d["no_speech_prob"]),
                    avg_logprob=float(d["avg_logprob"]),
                    compression_ratio=float(d["compression_ratio"]),
                )
                for i, d in enumerate(doc["segments"])
            ]
        except (KeyError, TypeError, ValueError):
            raise RunnerError("The asr step wrote malformed segments.") from None

    def translate(texts: list[str], cfg: dict[str, Any]) -> list[str]:
        doc = call(
            "mt",
            "tts",
            "mt_out.json",
            {"texts": texts, **models["mt"], "batch_size": MT_BATCH, "max_length": MT_MAX_LENGTH},
        )
        errors = doc.get("errors") if isinstance(doc, dict) else None
        for err in (errors if isinstance(errors, list) else [])[:MAX_ITEM_ERRORS_LOGGED]:
            exc_type, frames = _record(err)
            log(f"mt batch failed: {exc_type} at {_where(frames)}")
        out = doc.get("texts") if isinstance(doc, dict) else None
        if not isinstance(out, list) or len(out) != len(texts):
            raise RunnerError("The mt step wrote malformed output.")
        return [t if isinstance(t, str) else "" for t in out]

    def synthesize(items: list[TtsItem], cfg: dict[str, Any]) -> dict[int, float]:
        c = {**config, **cfg}
        doc = call(
            "tts",
            "tts",
            "tts_out.json",
            {
                "items": [{"idx": i.idx, "text": i.text, "out": str(i.out)} for i in items],
                **models["tts"],
                "cfg_weight": float(c["slice_tts_cfg"]),
                "exaggeration": float(c["slice_tts_exaggeration"]),
                "seed": int(c["slice_tts_seed"]),
                "sample_rate": TTS_SAMPLE_RATE,
                "trim_pad_s": TTS_TRIM_PAD_S,
            },
        )
        rows = doc.get("items") if isinstance(doc, dict) else None
        if not isinstance(rows, list):
            raise RunnerError("The tts step wrote malformed output.")
        done: dict[int, float] = {}
        failed = 0
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("idx"), int):
                continue
            if isinstance(row.get("gen_dur"), int | float):
                done[row["idx"]] = float(row["gen_dur"])
                continue
            failed += 1
            if failed <= MAX_ITEM_ERRORS_LOGGED:
                exc_type, frames = _record(row)
                log(f"tts item {row['idx']} failed: {exc_type} at {_where(frames)}")
        return done

    return Models(transcribe=transcribe, translate=translate, synthesize=synthesize)


# --- environment (D-108) ---------------------------------------------------------------------------


def requirement(name: str, spec: str) -> str:
    return f"{name}{spec}" if spec[:1] in "<>=!~" else f"{name}=={spec}"


def _install_env(paths: Paths) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(
        {
            "UV_CACHE_DIR": str(paths.cache / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(paths.cache / "python"),
            "UV_NO_PROGRESS": "1",
            "PIP_CACHE_DIR": str(paths.cache / "pip"),
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "TZ": "UTC",  # uv reads the --exclude-newer date in the local time zone
        }
    )
    return env


def step_env(paths: Paths) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env.update(
        {
            "HF_HOME": str(paths.cache / "hf"),
            "TORCH_HOME": str(paths.cache / "torch"),
            "XDG_CACHE_HOME": str(paths.cache / "xdg"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            # transformers otherwise starts a non-daemon thread asking a Hub Space to convert the pinned
            # .bin weights (opus-mt ships no safetensors); it never changes what is loaded
            "DISABLE_SAFETENSORS_CONVERSION": "1",
        }
    )
    return env


def _tail(path: Path, n: int = 40) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line[:300] for line in lines[-n:]]


def _execute(
    argv: list[str],
    *,
    env: dict[str, str],
    log_file: Path,
    timeout_s: float,
    capture: bool = False,
    log: Log = log,
) -> str:
    """Run one install command, output appended to `log_file`; on failure or timeout print its tail and
    raise.

    Install output holds package names and versions only: it runs before any transcription exists."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    returncode: int | None = None
    stdout: bytes | None = None
    with log_file.open("ab") as out:
        try:
            returncode, stdout = _run_group(
                argv, stdout=subprocess.PIPE if capture else out, stderr=out, env=env, timeout_s=timeout_s
            )
        except subprocess.TimeoutExpired:
            pass  # returncode stays None
    if returncode is None:  # M7: timed out; show what it was doing when the limit hit
        for line in _tail(log_file, INSTALL_TAIL_ON_TIMEOUT):
            log(f"  | {line}")
        raise RunnerError("An install command timed out.")
    if returncode != 0:
        for line in _tail(log_file, INSTALL_TAIL_ON_FAILURE):
            log(f"  | {line}")
        raise RunnerError(f"An install command failed with exit code {returncode}.")
    return (stdout or b"").decode("utf-8", errors="replace") if capture else ""


def _uv_binary(target: Path) -> Path:
    uv = target / "bin" / "uv"
    if uv.is_file():
        return uv
    found = sorted(p for p in target.rglob("uv") if p.is_file() and p.parent.name == "bin")
    if not found:
        raise RunnerError("The uv binary is missing after its install.")
    return found[0]


def _freeze(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        name, sep, version = line.strip().partition("==")
        if sep and name and version:
            out[name] = version
    return out


def install_envs(
    pins: dict[str, Any],
    paths: Paths,
    log: Log,
    *,
    execute: Callable[..., str] | None = None,
    deadline: float | None = None,
) -> dict[str, Env]:
    """Pinned uv, then one venv per family: `uv pip install --exclude-newer <cutoff> <pinned packages>`.

    uv itself comes from one hash-pinned wheel (`pip --require-hashes --only-binary :all:`). Each command
    gets at most INSTALL_TIMEOUT_S and never runs past `deadline` (default: one hour from now)."""
    run_cmd = execute or functools.partial(_execute, log=log)
    end = time.time() + DEFAULT_DEADLINE_S if deadline is None else deadline

    def execute_bounded(argv: list[str], **kw: Any) -> str:
        left = time_left(end)
        try:
            return run_cmd(argv, timeout_s=min(INSTALL_TIMEOUT_S, left), **kw)
        except RunnerError:
            if time.time() >= end:
                raise DeadlineReached() from None
            raise

    time_left(end)
    env = _install_env(paths)
    logs = paths.work / "logs"
    target = paths.cache / "uv-tool"
    requirements = paths.cache / UV_REQUIREMENTS
    requirements.parent.mkdir(parents=True, exist_ok=True)
    pinned_uv = f"uv=={pins['uv']} --hash=sha256:{pins['uv_wheel']['sha256']}\n"
    requirements.write_text(pinned_uv, encoding="utf-8")
    t = time.time()
    execute_bounded(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--require-hashes",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--target",
            str(target),
            "-r",
            str(requirements),
        ],
        env=env,
        log_file=logs / "install_uv.log",
    )
    uv = str(_uv_binary(target))
    log(f"install uv {pins['uv']}: {time.time() - t:.1f} s")
    envs: dict[str, Env] = {}
    for family, names in pins["families"].items():
        t = time.time()
        venv = paths.venv(family)
        python = str(venv / "bin" / "python")
        reqs = [requirement(name, pins["packages"][name]) for name in names]
        log_file = logs / f"install_{family}.log"
        execute_bounded(
            [uv, "venv", "--clear", "--python", pins["python"], str(venv)], env=env, log_file=log_file
        )
        execute_bounded(
            [
                uv,
                "pip",
                "install",
                "--python",
                python,
                "--exclude-newer",
                pins["exclude_newer"],
                "--only-binary",
                ":all:",
                *reqs,
            ],
            env=env,
            log_file=log_file,
        )
        freeze = [uv, "pip", "freeze", "--python", python]
        packages = _freeze(execute_bounded(freeze, env=env, log_file=log_file, capture=True))
        envs[family] = Env(python=python, packages=packages)
        log(f"install {family}: {len(packages)} packages in {time.time() - t:.1f} s")
    return envs


# --- Kaggle entry ----------------------------------------------------------------------------------

_NO_DATASET = "No single VoxShift dataset (request.json) is attached under the input directory."


def find_dataset(input_root: Path) -> Path:
    """The one attached dataset folder holding request.json, also under nested mounts; the shallowest
    level with a match wins and must have exactly one."""
    for pattern in ("*/request.json", "*/*/request.json", "*/*/*/request.json"):
        found = sorted(p.parent for p in input_root.glob(pattern) if p.is_file())
        if len(found) == 1:
            return found[0]
        if found:
            break
    raise ValueError(_NO_DATASET)


def _gpu() -> list[str] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (
        [line.strip() for line in proc.stdout.splitlines() if line.strip()] if proc.returncode == 0 else None
    )


def _log_exception(exc: BaseException, log: Log) -> None:
    frames = step_common.frames(exc)
    detail = str(exc) if isinstance(exc, RunnerError) else step_common.exc_name(exc)
    log(f"runner failed: {detail} at {_where(frames)}")


def main(
    t0: float | None = None,
    *,
    paths: Paths | None = None,
    install: Callable[..., dict[str, Env]] | None = None,
    models_factory: Callable[..., Models] | None = None,
    log: Log = log,
    runner_identity: str | None = None,
) -> int:
    t0 = time.time() if t0 is None else t0
    paths = paths or Paths.from_env()
    install = install or install_envs
    models_factory = models_factory or real_models
    try:
        dataset_dir = find_dataset(paths.input_root)
    except ValueError as exc:  # a fixed message
        log(str(exc))
        return 1
    try:
        verified = slice_core.verify_inputs(dataset_dir, paths.work / "in")  # before any install (S8)
    except ValueError as exc:  # a fixed message; the layout shows file names we chose and sizes only
        log(str(exc))
        log("dataset layout: " + "; ".join(slice_core.dataset_layout(dataset_dir)))
        return 1
    log("inputs verified")
    try:
        pins = step_common.read_json(paths.src / PINS_NAME)
        config = step_common.read_json(paths.src / CONFIG_NAME)
        blacklist = slice_core.load_blacklist((paths.src / BLACKLIST_NAME).read_text(encoding="utf-8"))
        deadline = run_deadline(t0, config)
        log(f"run deadline: {deadline - t0:.0f} s after start")
        for family, model in pins["models"].items():
            log(f"model {family}: {model['repo']}@{model['revision']}")
        t = time.time()
        envs = install(pins, paths, log, deadline=deadline)
        install_s = time.time() - t
        log(f"install: {install_s:.1f} s")
        models = models_factory(
            pins,
            config,
            envs=envs,
            step_dir=paths.src,
            work=paths.work,
            log=log,
            env=step_env(paths),
            deadline=deadline,
        )
        extra = {
            "runner_code_identity": runner_identity,
            "install_s": round(install_s, 3),
            "models": pins["models"],
            "packages": pins["packages"],
            "exclude_newer": pins["exclude_newer"],
            "environment": {family: e.packages for family, e in envs.items()},
            "gpu": _gpu(),
        }
        local_zip = paths.work / RESULT_ZIP
        report = run(
            dataset_dir,
            paths.work,
            local_zip,
            models,
            log,
            config=config,
            blacklist=blacklist,
            t0=t0,
            extra=extra,
            verified=verified,
        )
        paths.working.mkdir(parents=True, exist_ok=True)
        shutil.move(str(local_zip), str(paths.working / RESULT_ZIP))  # the only file we put there (S5)
        log(f"done: {report['dubbed']} dubbed, runner_elapsed_s {report['runner_elapsed_s']:.0f}")
        return 0
    except Exception as exc:  # type and frames only; messages may carry text (S13)
        _log_exception(exc, log)
        return 1

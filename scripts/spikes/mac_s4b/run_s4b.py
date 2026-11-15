"""S4b: offline, built-in-voice Turbo/Nano timing; preflight uses only stdlib."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import contextlib
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import sys
import time
import warnings

GIB = 1024 ** 3
REPOS = {"turbo": "ResembleAI/chatterbox-turbo", "nano": "ResembleAI/chatterbox-nano"}
PACKAGES = ("chatterbox-tts", "torch", "torchaudio", "transformers", "huggingface-hub",
            "resemble-perth", "soundfile", "psutil", "numpy", "s3tokenizer")
BLOCKED_MODULES = ("pykakasi", "gradio", "spacy_pkuseg")
SENTENCES = (
    "The morning train will arrive at the next platform.",
    "Please put the blue folder beside the window.",
    "We can finish the drawing after lunch.",
    "A small boat crossed the quiet lake before the rain began.",
    "The first door on the left leads to the garden.",
    "Thank you for bringing the extra chairs today.",
    "Wait here.",
    "The weather report says the afternoon will be warm and sunny.",
    "I will check the schedule and call you tomorrow morning.",
    "There are three clean cups on the kitchen shelf.",
    "The path turns right just beyond the old wooden bridge.",
    "We have enough time to walk to the station together.",
)
WARMUP = "This is a short warm up before the timed measurements."


class PreflightError(Exception):
    """Only fixed, non-content-bearing validation messages belong here."""


class OfflineError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_snapshot(snapshot, manifest_path, variant):
    snapshot = Path(snapshot)
    try:
        manifest = json.loads(Path(manifest_path).read_text())
    except (OSError, ValueError):
        raise PreflightError("Manifest is missing or invalid JSON") from None
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise PreflightError("Manifest schema_version must be 1")
    if manifest.get("variant") != variant or manifest.get("model_id") != REPOS[variant]:
        raise PreflightError("Manifest model identity does not match the requested variant")
    revision = manifest.get("revision", "")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise PreflightError("Model revision must be a pinned 40-character commit SHA")
    if re.fullmatch(r"[0-9a-f]{40}", snapshot.name) and snapshot.name != revision:
        raise PreflightError("Snapshot directory revision disagrees with the manifest")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise PreflightError("Manifest requires per-file hashes")
    verified = {}
    for row in rows:
        if not isinstance(row, dict):
            raise PreflightError("Invalid manifest file entry")
        name, expected = row.get("path", ""), row.get("sha256", "")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or name in verified):
            raise PreflightError("Manifest paths must be unique flat filenames")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise PreflightError("Every manifest file requires a SHA256")
        path = snapshot / name
        if not path.is_file():
            raise PreflightError("A manifest file is missing from the local snapshot")
        if sha256(path) != expected:
            raise PreflightError("A local snapshot file fails its SHA256 check")
        verified[name] = {"sha256": expected, "bytes": path.stat().st_size}
    required = {"ve.safetensors", "s3gen_meanflow.safetensors", "conds.pt",
                "tokenizer_config.json", f"t3_{variant}_v1.safetensors"}
    if not required.issubset(verified):
        raise PreflightError("Snapshot manifest lacks required model, tokenizer, or built-in voice files")
    if "tokenizer.json" not in verified and not {"vocab.json", "merges.txt"}.issubset(verified):
        raise PreflightError("Tokenizer requires tokenizer.json or the complete vocab.json and merges.txt pair")
    loadable = {".safetensors", ".pt", ".pth", ".json", ".txt", ".model", ".bin", ".onnx"}
    if any(p.is_file() and p.suffix in loadable and p.relative_to(snapshot).as_posix() not in verified
           for p in snapshot.rglob("*")):
        raise PreflightError("Snapshot has loadable files not covered by the manifest")
    return {"model_id": manifest["model_id"], "variant": variant,
            "revision": revision, "manifest_sha256": sha256(manifest_path), "files": verified}


def inspect_loader(source, variant):
    try:
        tree = ast.parse(Path(source).read_text())
    except (OSError, SyntaxError, TypeError):
        raise PreflightError("Installed Chatterbox loader source is unavailable") from None
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ChatterboxTurboTTS"), None)
    method = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_local"), None) if cls else None
    if method is None:
        raise PreflightError("ChatterboxTurboTTS.from_local is not available")
    parameters = {n.arg for n in method.args.args + method.args.kwonlyargs}
    strings = {n.value for n in ast.walk(method) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    nano = "nano" in parameters and "t3_nano_v1.safetensors" in strings
    if variant == "nano" and not nano:
        raise PreflightError("Installed loader cannot load Nano; use a reviewed Nano-capable environment")
    return {"nano_supported": nano, "source_sha256": sha256(source)}


def disk_blocker(free_bytes, proposed_fetch=False):
    minimum = 25 if proposed_fetch else 2
    return f"At least {minimum} GiB free is required" if free_bytes < minimum * GIB else None


def disk_at(path):
    path = Path(path).absolute()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def installed_source():
    try:
        spec = importlib.util.find_spec("chatterbox")
        # A top-level spec does not execute __init__; finding a submodule spec can.
        locations = spec.submodule_search_locations if spec else ()
        return next((Path(base) / "tts_turbo.py" for base in locations or ()
                     if (Path(base) / "tts_turbo.py").is_file()), None)
    except (ImportError, ValueError):
        return None


def verify_loaded_source(module_path, inspected_source, expected_sha256):
    actual = Path(module_path).resolve()
    if actual != Path(inspected_source).resolve() or sha256(actual) != expected_sha256:
        raise PreflightError("Imported loader differs from the inspected source")
    return str(actual)


def preflight(args):
    report = {"status": "ready", "blockers": [], "variant": args.variant,
              "snapshot_present": Path(args.snapshot).is_dir(), "free_bytes": disk_at(args.snapshot),
              "proposed_fetch": getattr(args, "proposed_fetch", False)}
    try:
        report["model"] = validate_snapshot(args.snapshot, args.manifest, args.variant)
    except PreflightError as error:
        report["blockers"].append(str(error))
    source = getattr(args, "source", None) or installed_source()
    try:
        report["loader"] = inspect_loader(source, args.variant)
        report["loader"]["source_path"] = str(Path(source).absolute())
    except PreflightError as error:
        report["blockers"].append(str(error))
    report["packages"] = {}
    for name in PACKAGES:
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["blockers"].append(f"Required package is not installed: {name}")
    for location in (args.snapshot, getattr(args, "out", args.snapshot)):
        problem = disk_blocker(disk_at(location), report["proposed_fetch"])
        if problem and problem not in report["blockers"]:
            report["blockers"].append(problem)
    report["imported_ml_modules"] = [name for name in ("torch", "mlx", "chatterbox") if name in sys.modules]
    report["status"] = "blocked" if report["blockers"] else "ready"
    return report


def reserve_output(path):
    try:
        Path(path).mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise PreflightError("Output directory already exists; choose a new run directory") from None


@contextlib.contextmanager
def offline_guard():
    counts = {"blocked_calls": 0}
    saved = []
    env = {key: os.environ.get(key) for key in
           ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")}
    def deny(*_args, **_kwargs):
        counts["blocked_calls"] += 1
        raise OfflineError("Network access is blocked")
    def replace(owner, name, replacement):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)
    try:
        os.environ.update({key: "1" for key in env})
        for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "create_connection"):
            replace(socket, name, deny)
        for name in ("connect", "connect_ex", "sendto", "sendmsg", "send", "sendall"):
            if hasattr(socket.socket, name):
                original = getattr(socket.socket, name)
                def guarded(sock, *a, _original=original, **kw):
                    return deny() if sock.family in (socket.AF_INET, socket.AF_INET6) else _original(sock, *a, **kw)
                replace(socket.socket, name, guarded)
        yield counts
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def quiet_libraries():
    """Suppress Python/native output; retain warning category counts, never messages."""
    counts = Counter()
    sys.stdout.flush()
    sys.stderr.flush()
    copies = [os.dup(1), os.dup(2)]
    with open(os.devnull, "w") as sink, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                yield counts
        finally:
            sink.flush()
            for descriptor, saved in zip((1, 2), copies):
                os.dup2(saved, descriptor)
                os.close(saved)
            counts.update(w.category.__name__ for w in captured)


def run_benchmark(args):
    report = preflight(args)
    if report["blockers"]:
        return report
    reserve_output(args.out)
    result = {"spike": "S4b", "status": "running", "preflight": report,
              "device": args.device, "voice": "built-in", "lines": [],
              "text_set_sha256": hashlib.sha256("\n".join(SENTENCES).encode()).hexdigest(),
              "python": platform.python_version(), "platform": platform.platform()}
    output = Path(args.out) / "results.json"
    def save():
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    save()
    try:
        with offline_guard() as network:
            result["network"] = network
            for name in BLOCKED_MODULES:
                sys.modules[name] = None
            source = installed_source()
            result["source_files"] = {p.relative_to(source.parent).as_posix(): sha256(p)
                                      for p in sorted(source.parent.rglob("*.py"))}
            torch = importlib.import_module("torch")
            sf = importlib.import_module("soundfile")
            psutil = importlib.import_module("psutil")
            module = importlib.import_module("chatterbox.tts_turbo")
            result["loaded_module_file"] = verify_loaded_source(module.__file__, source, report["loader"]["source_sha256"])
            loader = module.ChatterboxTurboTTS
            result["hardware"] = {"machine": platform.machine(), "ram_bytes": psutil.virtual_memory().total,
                                  "logical_cpus": os.cpu_count()}
            if args.device == "mps" and not torch.backends.mps.is_available():
                raise PreflightError("MPS was requested but is unavailable")
            def sync():
                if args.device == "mps":
                    torch.mps.synchronize()
            def memory():
                reading = {"rss_bytes": psutil.Process().memory_info().rss,
                           "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)}
                if args.device == "mps":
                    reading.update(mps_live_bytes=torch.mps.current_allocated_memory(),
                                   mps_driver_bytes=torch.mps.driver_allocated_memory())
                return reading
            def cleanup():
                sync()
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
            sync()
            started = time.perf_counter()
            kwargs = {"nano": True} if args.variant == "nano" else {}
            model = loader.from_local(Path(args.snapshot), device=args.device, **kwargs)
            sync()
            result["load_s"] = time.perf_counter() - started
            if model.conds is None:
                raise PreflightError("Local model has no built-in conditioning; reference cloning is disallowed")
            if getattr(model, "model_label", args.variant).lower() != args.variant:
                raise PreflightError("Loaded model label disagrees with the requested variant")
            result["memory_after_load"] = memory()
            for index, text in enumerate((WARMUP,) + SENTENCES):
                seed = 999 + index
                torch.manual_seed(seed)
                sync()
                started = time.perf_counter()
                with torch.inference_mode():
                    wav = model.generate(text)
                sync()
                elapsed = time.perf_counter() - started
                reading = memory()
                duration = wav.shape[-1] / model.sr
                if not math.isfinite(duration) or duration <= 0 or not torch.isfinite(wav).all().item():
                    raise PreflightError("Generation returned no usable audio")
                row = {"index": index - 1, "seed": seed, "chars": len(text), "generation_s": elapsed,
                       "audio_s": duration, "rtf": elapsed / duration, "memory_after_generation": reading}
                audio = wav.detach().cpu().numpy().reshape(-1)
                if index:
                    sf.write(Path(args.out) / f"line_{index - 1:03}.wav", audio, model.sr)
                    try:
                        score = float(model.watermarker.get_watermark(audio, sample_rate=model.sr))
                        row["watermark"] = {"status": "measured", "raw_score": score} if math.isfinite(score) else {"status": "nonfinite"}
                    except Exception as error:
                        row["watermark"] = {"status": "unavailable", "error_type": type(error).__name__}
                del wav, audio
                started = time.perf_counter()
                cleanup()
                row["cleanup_s"] = time.perf_counter() - started
                row["memory_after_cleanup"] = memory()
                if index:
                    result["lines"].append(row)
                else:
                    result["warmup_excluded"] = row
                save()
            total_gen = sum(row["generation_s"] for row in result["lines"])
            total_audio = sum(row["audio_s"] for row in result["lines"])
            result.update(status="completed", total_generation_s=total_gen, total_audio_s=total_audio,
                          rtf=total_gen / total_audio, projected_tts_minutes=55 * 1.3 * total_gen / total_audio,
                          projection_assumptions={"speech_minutes": 55, "overhead_factor": 1.3, "pipeline_budget_minutes": 270},
                          network=network, blocked_optional_modules={name: sys.modules.get(name) is None for name in BLOCKED_MODULES})
            if network["blocked_calls"]:
                result["status"] = "blocked_network_attempt"
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__)
        if isinstance(error, PreflightError):
            result["blockers"] = [str(error)]
    save()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "bench"):
        sub = commands.add_parser(command)
        sub.add_argument("--variant", choices=tuple(REPOS), required=True)
        sub.add_argument("--snapshot", type=Path, required=True)
        sub.add_argument("--manifest", type=Path, required=True)
        if command == "preflight":
            sub.add_argument("--source", type=Path, help="inspect a loader source without importing it")
            sub.add_argument("--proposed-fetch", action="store_true", help="check the 25 GiB fetch gate; downloads nothing")
        else:
            sub.add_argument("--device", choices=("cpu", "mps"), default="cpu")
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            result = preflight(args)
        else:
            with quiet_libraries() as counts:
                result = run_benchmark(args)
            result["warning_categories"] = dict(counts)
            if result.get("spike") == "S4b":
                (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] in ("ready", "completed") else 1
    except Exception as error:
        failure = {"status": "failed", "error_type": type(error).__name__}
        if isinstance(error, PreflightError):
            failure["blockers"] = [str(error)]
        print(json.dumps(failure))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

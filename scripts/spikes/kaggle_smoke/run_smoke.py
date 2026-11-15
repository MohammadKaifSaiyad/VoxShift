#!/usr/bin/env python3
"""Private, synthetic Phase 0 Nano GPU smoke test. Runs models only inside Kaggle."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

SOURCE_REVISION = "5de7a54aa4e5e2baadb0182dde554908b48b85c2"
MODEL_REVISION = "71ccd1d0081b430592cea481f4307e764e07bc64"
MODEL_ID = "ResembleAI/chatterbox-nano"
MODEL_FILES = ("t3_nano_v1.safetensors", "s3gen_meanflow.safetensors", "ve.safetensors",
               "conds.pt", "added_tokens.json", "merges.txt", "special_tokens_map.json",
               "tokenizer_config.json", "vocab.json")
KNOWN_HASHES = {
    "t3_nano_v1.safetensors": "72b110185087d945dbdf54dee4e333848e1811bdd5fd6cb16ceb8da50006f0c9",
    "s3gen_meanflow.safetensors": "d65cb687a2ed581ee6cc297e919ffefa63386944f42364ae13b78a594945514f",
    "ve.safetensors": "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c",
    "conds.pt": "b1852099306fd6a7814eb9d0bd10186caba7249596cc23868f78a0eefbfa5033",
}
# Explicit runtime set; install Chatterbox itself with --no-deps afterwards.
# This is a throwaway test environment, not the production dependency/license lock.
DEPENDENCIES = (
    "setuptools==80.10.2", "numpy==1.26.4", "torch==2.6.0", "torchaudio==2.6.0",
    "librosa==0.11.0", "s3tokenizer==0.3.0", "transformers==5.2.0",
    "diffusers==0.29.0", "resemble-perth==1.0.1", "conformer==0.3.2",
    "safetensors==0.5.3", "pyloudnorm==0.2.0", "omegaconf==2.3.1",
    "soundfile==0.14.0", "psutil==7.2.2", "huggingface-hub==1.33.0",
)
BLOCKED = ("pykakasi", "gradio", "spacy_pkuseg")
TEXTS = ("The morning train will arrive at the next platform.",
         "Please put the blue folder beside the window.",
         "We can finish the drawing after lunch.")
WARMUP = "This is a short warm up before the timed measurements."
TIMEOUT_SECONDS = 1200


class SmokeError(Exception):
    """Fixed non-content-bearing failure messages only."""


def digest_file(path, algorithm="sha256", prefix=b""):
    digest = hashlib.new(algorithm)
    digest.update(prefix)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_download(path, etag, expected_sha256=None):
    path = Path(path)
    size = path.stat().st_size
    etag = etag.strip('"')
    actual = digest_file(path)
    if re.fullmatch(r"[0-9a-f]{64}", etag):
        valid = actual == etag
    elif re.fullmatch(r"[0-9a-f]{40}", etag):
        prefix = b"blob " + str(size).encode() + b"\0"
        valid = digest_file(path, "sha1", prefix) == etag
    else:
        valid = False
    if not valid or (expected_sha256 and actual != expected_sha256):
        raise SmokeError("Downloaded artifact failed its upstream hash check")
    return {"sha256": actual, "bytes": size, "upstream_etag": etag}


def require_kaggle(system=None, kaggle_root=Path("/kaggle")):
    if (system or platform.system()) != "Linux" or not Path(kaggle_root).is_dir():
        raise SmokeError("This experiment runs only in a Linux Kaggle session")


def rtf(seconds, duration):
    if not all(math.isfinite(x) for x in (seconds, duration)) or seconds <= 0 or duration <= 0:
        raise SmokeError("Timing or generated audio duration is invalid")
    return seconds / duration


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@contextlib.contextmanager
def offline_guard():
    counts, saved = {"blocked_calls": 0}, []
    def deny(*_a, **_kw):
        counts["blocked_calls"] += 1
        raise SmokeError("Network access is blocked during inference")
    def replace(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    old = {k: os.environ.get(k) for k in keys}
    try:
        os.environ.update({k: "1" for k in keys})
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
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def export_files(output):
    output = Path(output)
    names = ["results.json", "summary.md"] + sorted(p.name for p in output.glob("line_[0-9][0-9][0-9].wav"))
    if any(not (output / name).is_file() for name in names):
        raise SmokeError("Result export is incomplete")
    return names


def make_bundle(output):
    output = Path(output)
    manifest = {"schema_version": 1, "kind": "voxshift-kaggle-smoke",
                "files": {name: {"sha256": digest_file(output / name), "bytes": (output / name).stat().st_size}
                          for name in export_files(output)}}
    write_json(output / "bundle-manifest.json", manifest)
    bundle = output / "bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in list(manifest["files"]) + ["bundle-manifest.json"]:
            archive.write(output / name, arcname=name)
    validate_bundle(bundle)
    return bundle


def validate_bundle(bundle):
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(Path(n).name != n for n in names):
            raise SmokeError("Bundle contains unsafe or duplicate paths")
        try:
            manifest = json.loads(archive.read("bundle-manifest.json"))
        except (KeyError, ValueError):
            raise SmokeError("Bundle manifest is unavailable") from None
        files = manifest.get("files")
        if manifest.get("schema_version") != 1 or manifest.get("kind") != "voxshift-kaggle-smoke" or not isinstance(files, dict):
            raise SmokeError("Bundle schema is invalid")
        if set(names) != set(files) | {"bundle-manifest.json"}:
            raise SmokeError("Bundle has undeclared or missing files")
        for name, record in files.items():
            data = archive.read(name)
            if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise SmokeError("Bundle checksum validation failed")
    return manifest


def gpu_inventory():
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        raise SmokeError("No NVIDIA GPU was found; no setup was attempted") from None
    if run.returncode or not run.stdout.strip():
        raise SmokeError("No NVIDIA GPU was found; no setup was attempted")
    return [dict(zip(("index", "name", "memory_mib", "driver"), [s.strip() for s in line.split(",")]))
            for line in run.stdout.strip().splitlines()]


def run_command(command, env, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SmokeError("The 20-minute experiment deadline was reached")
    with open(os.devnull, "w") as sink:
        process = subprocess.Popen(command, env=env, stdout=sink, stderr=sink, start_new_session=True)
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise SmokeError("The 20-minute experiment deadline was reached") from None
    if code:
        raise SmokeError("A bounded setup or worker subprocess failed")


def fetch_model(scratch, output):
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
    records, total = {}, 0
    for name in MODEL_FILES:
        url = hf_hub_url(MODEL_ID, name, revision=MODEL_REVISION)
        metadata = get_hf_file_metadata(url, token=False)
        if metadata.commit_hash != MODEL_REVISION or not metadata.etag or metadata.size is None:
            raise SmokeError("Upstream metadata does not identify the pinned revision")
        total += metadata.size
        if total > 3 * 1024 ** 3:
            raise SmokeError("The minimal model download budget was exceeded")
        path = hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION,
                               local_dir=scratch / "model", token=False)
        records[name] = verify_download(path, metadata.etag, KNOWN_HASHES.get(name))
    write_json(output / "model-manifest.json", {"model_id": MODEL_ID,
               "revision": MODEL_REVISION, "files": records})


def benchmark(scratch, output):
    result = {"status": "running", "source_revision": SOURCE_REVISION,
              "model_revision": MODEL_REVISION, "model_id": MODEL_ID,
              "voice": "built-in", "lines": [], "text_set_sha256": hashlib.sha256("\n".join(TEXTS).encode()).hexdigest()}
    path = output / "worker.json"
    write_json(path, result)
    try:
        with offline_guard() as network:
            result["network"] = network
            for name in BLOCKED:
                sys.modules[name] = None
            import torch
            import soundfile as sf
            import psutil
            import chatterbox.tts_turbo as module
            if not torch.cuda.is_available():
                raise SmokeError("CUDA is unavailable in the isolated environment")
            source_root = Path(module.__file__).parent
            result["source_files"] = {p.relative_to(source_root).as_posix(): digest_file(p)
                                      for p in sorted(source_root.rglob("*.py"))}
            distribution = importlib.metadata.distribution("chatterbox-tts")
            direct = json.loads(distribution.read_text("direct_url.json") or "{}")
            if direct.get("vcs_info", {}).get("commit_id") != SOURCE_REVISION:
                raise SmokeError("Installed Chatterbox source revision does not match its pin")
            result["versions"] = {n: importlib.metadata.version(n) for n in
                                  ("chatterbox-tts", "torch", "torchaudio", "transformers", "s3tokenizer", "resemble-perth")}
            result["hardware"] = {"gpu": torch.cuda.get_device_name(0),
                                   "ram_bytes": psutil.virtual_memory().total,
                                   "free_scratch_bytes": shutil.disk_usage(scratch).free}
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            model = module.ChatterboxTurboTTS.from_local(scratch / "model", device="cuda", nano=True)
            torch.cuda.synchronize()
            result["load_s"] = time.perf_counter() - started
            if model.conds is None or model.model_label != "Nano":
                raise SmokeError("Expected Nano built-in voice conditioning is unavailable")
            for i, text in enumerate((WARMUP,) + TEXTS):
                torch.manual_seed(1000 + i)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    wav = model.generate(text)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                duration = wav.shape[-1] / model.sr
                if not torch.isfinite(wav).all().item():
                    raise SmokeError("Generated audio is not finite")
                row = {"index": i - 1, "seed": 1000 + i, "chars": len(text),
                       "audio_s": duration, "generation_s": seconds, "rtf": rtf(seconds, duration),
                       "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
                       "rss_bytes": psutil.Process().memory_info().rss}
                if i:
                    audio = wav.detach().float().cpu().numpy().reshape(-1)
                    if float(abs(audio).max()) <= 0:
                        raise SmokeError("Generated audio is silent")
                    sf.write(output / f"line_{i-1:03}.wav", audio, model.sr)
                    try:
                        score = float(model.watermarker.get_watermark(audio, sample_rate=model.sr))
                        row["watermark"] = {"status": "measured", "raw_score": score} if math.isfinite(score) else {"status": "nonfinite"}
                    except Exception as error:
                        row["watermark"] = {"status": "unavailable", "error_type": type(error).__name__}
                    result["lines"].append(row)
                else:
                    result["warmup_excluded"] = row
                write_json(path, result)
            seconds = sum(r["generation_s"] for r in result["lines"])
            duration = sum(r["audio_s"] for r in result["lines"])
            result.update(status="completed", total_generation_s=seconds, total_audio_s=duration,
                          rtf=rtf(seconds, duration), cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                          blocked_optional_modules={n: sys.modules.get(n) is None for n in BLOCKED})
            if network["blocked_calls"]:
                raise SmokeError("A hidden network attempt invalidated the run")
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__,
                      frames=[{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                              for f in traceback.extract_tb(error.__traceback__)])
    write_json(path, result)
    if result["status"] != "completed":
        raise SmokeError("The isolated inference worker failed")


def launch(output):
    require_kaggle()
    inventory = gpu_inventory()  # Before any pip, Python, source, or model download.
    output.mkdir(parents=True, exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix="voxshift-smoke-", dir="/tmp"))
    started, deadline = time.monotonic(), time.monotonic() + TIMEOUT_SECONDS
    result = {"schema_version": 1, "spike": "kaggle-smoke", "status": "running",
              "stage": "preflight", "gpus": inventory, "selected_gpu": 0,
              "initial_free_scratch_bytes": shutil.disk_usage(scratch).free,
              "source_revision": SOURCE_REVISION, "model_id": MODEL_ID,
              "model_revision": MODEL_REVISION, "timeout_seconds": TIMEOUT_SECONDS}
    env = dict(os.environ)
    for name in tuple(env):
        if any(part in name.upper() for part in ("TOKEN", "SECRET", "PASSWORD", "API_KEY")):
            env.pop(name, None)
    env.update(HF_HOME=str(scratch / "hf"), TORCH_HOME=str(scratch / "torch"),
               UV_CACHE_DIR=str(scratch / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(scratch / "python"),
               CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    def stage(name, command):
        result["stage"] = name
        write_json(output / "results.json", result)
        run_command(command, env, deadline)
    try:
        if shutil.disk_usage(scratch).free < 12 * 1024 ** 3:
            raise SmokeError("At least 12 GiB free scratch is required")
        uv = shutil.which("uv")
        if uv is None:
            stage("bootstrap_uv", [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                                    "--target", str(scratch / "bootstrap"), "uv==0.12.10"])
            uv = str(scratch / "bootstrap/bin/uv")
        stage("create_environment", [uv, "venv", "--python", "3.11", str(scratch / "venv")])
        python = str(scratch / "venv/bin/python")
        stage("install_explicit_dependencies", [uv, "pip", "install", "--python", python, *DEPENDENCIES])
        stage("install_pinned_source", [uv, "pip", "install", "--python", python, "--no-deps",
                                        "git+https://github.com/resemble-ai/chatterbox.git@" + SOURCE_REVISION])
        script = str(Path(__file__).resolve())
        stage("fetch_pinned_model", [python, script, "--phase", "download", "--scratch", str(scratch), "--output", str(output)])
        result["setup_s"] = time.monotonic() - started
        stage("offline_inference", [python, script, "--phase", "bench", "--scratch", str(scratch), "--output", str(output)])
        worker = json.loads((output / "worker.json").read_text())
        model_manifest = json.loads((output / "model-manifest.json").read_text())
        result.update(status="completed", worker=worker, model_manifest=model_manifest)
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__)
        if (output / "worker.json").is_file():
            result["worker"] = json.loads((output / "worker.json").read_text())
    result["elapsed_s"] = time.monotonic() - started
    write_json(output / "results.json", result)
    summary = ("# VoxShift Kaggle smoke test\n\n" + "Status: " + result["status"] + "\n\n"
               + "Built-in Nano voice; synthetic English; one GPU; no user media.\n"
               + "This is a compute/artifact smoke test, not full dubbing acceptance.\n")
    (output / "summary.md").write_text(summary)
    make_bundle(output)
    print(json.dumps({"status": result["status"], "stage": result["stage"], "elapsed_s": round(result["elapsed_s"], 1)}))
    return 0 if result["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("launch", "download", "bench"), default="launch")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/voxshift-smoke"))
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    try:
        require_kaggle()
        if args.phase == "launch":
            return launch(args.output)
        if args.scratch is None or not args.scratch.is_dir():
            raise SmokeError("Worker scratch directory is unavailable")
        if args.phase == "download":
            fetch_model(args.scratch, args.output)
        else:
            benchmark(args.scratch, args.output)
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

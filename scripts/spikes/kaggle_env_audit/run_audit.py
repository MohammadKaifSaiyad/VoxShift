#!/usr/bin/env python3
"""Bounded private Kaggle package audit; no TTS model or ML imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
import zipfile

TIMEOUT_SECONDS = 1120  # Reserve wrapper/session time for cleanup and saved evidence.
MAX_DOWNLOAD_BYTES = 6 * 1024**3
MAX_ARTIFACT_BYTES = 2 * 1024**3
MAX_OUTPUT_BYTES = 32 * 1024**2
MIN_FREE_BYTES = 12 * 1024**3
SOURCE_REVISION = "5de7a54aa4e5e2baadb0182dde554908b48b85c2"
DEPENDENCIES = (
    "setuptools==80.10.2", "numpy==1.26.4", "torch==2.6.0", "torchaudio==2.6.0",
    "librosa==0.11.0", "s3tokenizer==0.3.0", "transformers==5.2.0",
    "diffusers==0.29.0", "resemble-perth==1.0.1", "conformer==0.3.2",
    "safetensors==0.5.3", "pyloudnorm==0.2.0", "omegaconf==2.3.1",
    "soundfile==0.14.0", "psutil==7.2.2", "huggingface-hub==1.33.0",
)
BLOCKED = frozenset(("pykakasi", "gradio", "spacy-pkuseg"))
PIP_URL = "https://files.pythonhosted.org/packages/07/25/ee8c38ae72d66b844ce8eb9711ba905dba21ca1a8a0c960057c41cd23337/pip-26.3-py3-none-any.whl"
PIP_SHA256 = "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13"


class AuditError(Exception):
    """Only fixed non-sensitive error codes are emitted."""


def normalize_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def require_kaggle(system, working):
    if system != "Linux" or not working.is_dir() or working.resolve() != Path("/kaggle/working"):
        raise AuditError("kaggle_linux_required")


def safe_url(url, hosts=("files.pythonhosted.org",)):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in hosts or parsed.port not in (None, 443)
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise AuditError("artifact_origin_rejected")
    return url


def validate_resolution(report, policy):
    approved = {normalize_name(p["name"]): p for p in policy["packages"]}
    rows, seen = [], set()
    for item in report.get("install", []):
        metadata = item["metadata"]
        name, version = normalize_name(metadata["name"]), metadata["version"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,127}", name) or name in seen:
            raise AuditError("resolution_identity_rejected")
        seen.add(name)
        if name in BLOCKED or (name.startswith("nvidia-") and name not in approved):
            raise AuditError("resolution_package_rejected")
        expression = metadata.get("license_expression") or ""
        classifiers = metadata.get("classifier", metadata.get("classifiers", []))
        declared = metadata.get("license") or ""
        if name not in approved and (
                re.search(r"\bA?GPL(?:-|\b)", expression, re.I)
                or any(re.search(r"GNU (?:Affero )?General Public License|\bA?GPL(?:v[123]|\b)", c, re.I)
                       for c in classifiers)
                or re.fullmatch(r"(?:A?GPL)(?:[- v]?[123](?:\.[0-9])?)?(?:-only|-or-later|\+)?", declared.strip(), re.I)):
            raise AuditError("ordinary_gpl_runtime_rejected")
        info = item["download_info"]
        url = safe_url(info["url"])
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        sha = info.get("archive_info", {}).get("hashes", {}).get("sha256", "")
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or not re.fullmatch(r"[A-Za-z0-9_.+-]+", filename):
            raise AuditError("artifact_identity_rejected")
        if not filename.endswith((".whl", ".tar.gz", ".zip")):
            raise AuditError("artifact_format_rejected")
        if name in approved:
            p = approved[name]
            if (p.get("policy_exception_approved") is not True or version != p["version"]
                    or filename != p["wheel"]["filename"] or sha != p["wheel"]["upstream_sha256"]):
                raise AuditError("approved_artifact_changed")
        rows.append({"name": name, "version": version, "filename": filename, "url": url,
                     "sha256": sha, "kind": "wheel" if filename.endswith(".whl") else "sdist",
                     "policy_exception": "D-94" if name in approved else None})
    if not rows or not set(approved).issubset(seen):
        raise AuditError("approved_artifact_missing")
    return rows


def resolution_summary(report):
    """Retain reviewable package declarations before policy gates, never URLs."""
    rows = []
    for item in report.get("install", []):
        metadata = item.get("metadata", {})
        row = {}
        for key in ("name", "version", "license_expression", "license"):
            value = metadata.get(key)
            if isinstance(value, str):
                if len(value) <= 2048 and not re.search(r"https?://", value):
                    row[key] = value
                else:
                    row[key + "_sha256"] = hashlib.sha256(value.encode()).hexdigest()
        row["license_classifiers"] = [c for c in metadata.get("classifier", metadata.get("classifiers", []))
                                      if isinstance(c, str) and c.startswith("License ::") and len(c) <= 1024]
        rows.append(row)
    return rows


def verify_artifact(path, expected):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            size += len(block)
            if size > MAX_ARTIFACT_BYTES:
                raise AuditError("artifact_budget_exceeded")
            digest.update(block)
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        raise AuditError("artifact_hash_mismatch")
    return {"sha256": actual, "bytes": size, "sha256_computed": True,
            "full_hash_verified": expected is not None}


def audit_environment(scratch, inherited):
    # Copy only non-secret operational variables, never arbitrary host state.
    # Kaggle's host driver exposes NVML through its library search path. Keep
    # that path for nvidia-smi; do not inherit LD_PRELOAD or Python import paths.
    env = {k: inherited[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH") if k in inherited}
    env.update(HOME=str(scratch / "home"), TMPDIR=str(scratch / "tmp"),
               XDG_CACHE_HOME=str(scratch / "cache"), UV_CACHE_DIR=str(scratch / "uv-cache"),
               UV_PYTHON_INSTALL_DIR=str(scratch / "python"),
               PIP_CACHE_DIR=str(scratch / "pip-cache"), PIP_CONFIG_FILE=os.devnull,
               PIP_INDEX_URL="https://pypi.org/simple", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_NO_INPUT="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HOME=str(scratch / "hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
    return env


def validate_outputs(root, limit=MAX_OUTPUT_BYTES):
    total = 0
    for number, path in enumerate(root.rglob("*")):
        if number > 10000 or path.is_symlink():
            raise AuditError("output_path_rejected")
        if not path.is_file():
            continue
        if path.suffix not in (".json", ".txt"):
            raise AuditError("output_format_rejected")
        total += path.stat().st_size
        if total > limit:
            raise AuditError("output_budget_exceeded")
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
            if "\x00" in text:
                raise ValueError
            if path.suffix == ".json":
                json.loads(text)
        except (UnicodeError, ValueError):
            raise AuditError("output_text_rejected") from None
    return total


def parse_gpu_inventory(text):
    rows = []
    try:
        for line in text.strip().splitlines():
            index, name, memory, driver = [s.strip() for s in line.split(",")]
            if not index.isdecimal() or name != "Tesla T4" or not memory.isdecimal() or int(memory) < 14000:
                raise ValueError
            if not re.fullmatch(r"[0-9.]+", driver):
                raise ValueError
            rows.append({"index": int(index), "name": name, "memory_mib": int(memory), "driver": driver})
        if not rows or rows[0]["index"] != 0:
            raise ValueError
    except ValueError:
        raise AuditError("tesla_t4_required") from None
    return rows


class Session:
    def __init__(self, scratch, deadline):
        self.scratch, self.deadline = scratch, deadline
        self.env = audit_environment(scratch, os.environ)
        self.stages, self.downloaded_bytes = [], 0
        for name in ("home", "tmp", "artifacts", "built"):
            (scratch / name).mkdir()

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise AuditError("audit_deadline_exceeded")
        return left

    def run(self, label, args, capture=False):
        started = time.monotonic()
        self.remaining()
        if shutil.disk_usage(self.scratch).free < 1024**3:
            raise AuditError("scratch_free_space_exhausted")
        print(json.dumps({"stage": label, "status": "started"}), flush=True)
        log = self.scratch / "child.log"
        with log.open("wb") as stream:
            process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                       env=self.env, cwd=self.scratch, start_new_session=True)
            try:
                while process.poll() is None:
                    self.remaining()
                    if log.stat().st_size > 8 * 1024**2:
                        raise AuditError("child_log_budget_exceeded")
                    if shutil.disk_usage(self.scratch).free < 1024**3:
                        raise AuditError("scratch_free_space_exhausted")
                    time.sleep(min(.2, self.remaining()))
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        self.stages.append({"stage": label, "seconds": round(time.monotonic() - started, 3),
                            "exit_code": process.returncode})
        print(json.dumps({"stage": label, "status": "completed" if process.returncode == 0 else "failed",
                          "seconds": self.stages[-1]["seconds"]}), flush=True)
        if process.returncode:
            raise AuditError(label + "_failed")
        if capture:
            if log.stat().st_size > 65536:
                raise AuditError("child_capture_too_large")
            return log.read_text()
        log.unlink(missing_ok=True)

    def download(self, url, path, expected=None, limit=MAX_ARTIFACT_BYTES, hosts=("files.pythonhosted.org",)):
        safe_url(url, hosts)
        if shutil.disk_usage(self.scratch).free < 1024**3:
            raise AuditError("scratch_free_space_exhausted")
        try:
            with urlopen(Request(url, headers={"User-Agent": "VoxShift-Phase0-Audit/1"}),
                         timeout=min(30, self.remaining())) as response, path.open("xb") as stream:
                safe_url(response.url, hosts)
                size = 0
                while True:
                    self.remaining()
                    block = response.read(1024**2)
                    if not block:
                        break
                    size += len(block)
                    self.downloaded_bytes += len(block)
                    if size > limit or self.downloaded_bytes > MAX_DOWNLOAD_BYTES:
                        raise AuditError("download_budget_exceeded")
                    if shutil.disk_usage(self.scratch).free < 1024**3:
                        raise AuditError("scratch_free_space_exhausted")
                    stream.write(block)
            return verify_artifact(path, expected)
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def pypi_wheel(self, name, version, suffix):
        path = self.scratch / (name + "-pypi.json")
        url = "https://pypi.org/pypi/" + name + "/" + version + "/json"
        self.download(url, path, limit=4*1024**2, hosts=("pypi.org",))
        data = json.loads(path.read_text())
        matches = [x for x in data["urls"] if x["filename"].endswith(suffix) and not x.get("yanked")]
        if len(matches) != 1:
            raise AuditError("bootstrap_wheel_ambiguous")
        item = matches[0]
        return {"name": name, "version": version, "filename": item["filename"], "url": safe_url(item["url"]),
                "sha256": item["digests"]["sha256"], "metadata_sha256": verify_artifact(path, None)["sha256"],
                "license_expression": data["info"].get("license_expression"),
                "license_field": data["info"].get("license"),
                "vulnerability_ids": [x.get("id") for x in data.get("vulnerabilities", [])]}


def bootstrap(session, output, receipts):
    # Bootstrap is exact and isolated even if the host already happens to have uv.
    uv = session.pypi_wheel("uv", "0.12.10", "manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
    uv_path = session.scratch / "artifacts" / uv["filename"]
    uv.update(session.download(uv["url"], uv_path, uv["sha256"]))
    uv["role"] = "audit_bootstrap_tool"
    uv["license_files"] = []
    binary = session.scratch / "uv"
    with zipfile.ZipFile(uv_path) as archive:
        binaries = [x for x in archive.infolist() if x.filename.endswith(".data/scripts/uv")]
        if len(binaries) != 1 or binaries[0].file_size > 128 * 1024**2:
            raise AuditError("uv_wheel_layout_rejected")
        with archive.open(binaries[0]) as source, binary.open("xb") as target:
            shutil.copyfileobj(source, target, 1024**2)
        for member in archive.infolist():
            if ".dist-info/" in member.filename and re.search(r"(?:LICENSE|NOTICE|COPYING)", member.filename, re.I) and not member.is_dir():
                if member.file_size > 2 * 1024**2:
                    raise AuditError("bootstrap_notice_too_large")
                raw = archive.read(member).decode("utf-8").encode("utf-8")
                sha = hashlib.sha256(raw).hexdigest()
                target = output / "licenses" / "uv-bootstrap" / (sha + ".txt")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                uv["license_files"].append({"output_path": target.relative_to(output).as_posix(), "sha256": sha, "bytes": len(raw)})
    binary.chmod(0o700)
    uv["executable"] = verify_artifact(binary, None)
    receipts.append(uv)
    session.run("create_environment", [str(binary), "venv", "--python", "3.11", str(session.scratch / "venv")])
    python = session.scratch / "venv/bin/python"
    version = session.run("check_python", [str(python), "-S", "-c", "import sys; print('.'.join(map(str,sys.version_info[:3])))"], capture=True).strip()
    if not re.fullmatch(r"3\.11\.\d+", version):
        raise AuditError("python_311_required")
    interpreter = {"version": version, **verify_artifact(python, None), "publisher_archive_verified": False,
                   "limitation": "uv-managed/host interpreter and system libraries are not covered by runtime wheel evidence."}
    pip = {"name": "pip", "version": "26.3", "filename": "pip-26.3-py3-none-any.whl",
           "url": PIP_URL, "sha256": PIP_SHA256, "role": "audit_installer"}
    setuptools = session.pypi_wheel("setuptools", "80.10.2", "py3-none-any.whl")
    setuptools["role"] = "audit_build_and_runtime"
    paths = []
    for item in (pip, setuptools):
        path = session.scratch / "artifacts" / item["filename"]
        item.update(session.download(item["url"], path, item["sha256"]))
        paths.append(str(path))
        receipts.append(item)
    session.run("bootstrap_installers", [str(binary), "pip", "install", "--python", str(python), "--no-index", "--no-deps", *paths])
    return python, interpreter


def audit(output, policy_path, collector):
    require_kaggle(platform.system(), Path("/kaggle/working"))
    if platform.machine() != "x86_64":
        raise AuditError("linux_x86_64_required")
    output = output.absolute()
    if output.parent != Path("/kaggle/working") or output.exists() or output.is_symlink():
        raise AuditError("dedicated_new_output_required")
    output.mkdir()
    result = {"schema_version": 1, "kind": "voxshift-environment-audit-run", "status": "running",
              "production_cleared": False, "inference_run": False, "standalone_model_downloads": False,
              "source_revision": SOURCE_REVISION, "explicit_dependencies": list(DEPENDENCIES),
              "artifacts": [], "bootstrap_artifacts": [], "stages": [], "cleanup_completed": False,
              "limitations": ["License declarations/notices require human review; this is not clearance.",
                              "No inference, quality, offline-loader, performance or managed interpreter provenance proof.",
                              "pip resolution and uv-managed Python traffic are not part of the explicit artifact download byte count."]}
    started = time.monotonic()
    scratch = None
    session = None
    try:
        if shutil.disk_usage("/tmp").free < MIN_FREE_BYTES:
            raise AuditError("twelve_gib_free_scratch_required")
        policy = json.loads(policy_path.read_text())
        if len(policy["packages"]) != 14:
            raise AuditError("d94_policy_scope_invalid")
        result["policy_sha256"] = verify_artifact(policy_path, None)["sha256"]
        result["collector_sha256"] = verify_artifact(collector, None)["sha256"]
        scratch = Path(tempfile.mkdtemp(prefix="voxshift-env-audit-", dir="/tmp"))
        session = Session(scratch, started + TIMEOUT_SECONDS)
        result["host_driver_library_path_preserved"] = "LD_LIBRARY_PATH" in session.env
        inventory = session.run("gpu_inventory", ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"], capture=True)
        result["allocated_gpus"] = parse_gpu_inventory(inventory)
        result["cuda_visible_devices"] = "0"
        python, result["python"] = bootstrap(session, output, result["bootstrap_artifacts"])
        pip = [str(python), "-m", "pip", "--disable-pip-version-check"]
        report = scratch / "pip-report.json"
        session.run("resolve_dependencies", [*pip, "install", "--dry-run", "--ignore-installed", "--no-build-isolation", "--no-compile", "--report", str(report), *DEPENDENCIES])
        resolution = json.loads(report.read_text())
        (output / "resolution-summary.json").write_text(json.dumps({"packages": resolution_summary(resolution), "production_cleared": False}, indent=2) + "\n")
        rows = validate_resolution(resolution, policy)
        (output / "resolution.json").write_text(json.dumps({"artifacts": rows, "production_cleared": False}, indent=2) + "\n")
        wanted = dict(pin.split("==") for pin in DEPENDENCIES)
        actual = {r["name"]: r["version"] for r in rows}
        if any(actual.get(name) != version for name, version in wanted.items()):
            raise AuditError("explicit_runtime_pin_changed")
        artifacts = scratch / "artifacts"
        paths = []
        for row in rows:
            path = artifacts / row["filename"]
            receipt = verify_artifact(path, row["sha256"]) if path.exists() else session.download(row["url"], path, row["sha256"])
            row.update(receipt)
            result["artifacts"].append(row)
            paths.append(path)
        # All original runtime artifacts now have independent full SHA256 checks.
        session.env["PIP_NO_INDEX"] = "1"
        install_paths = []
        result["runtime_built_wheels"] = []
        for row, path in zip(rows, paths):
            if row["kind"] == "wheel":
                install_paths.append(str(path))
                continue
            built_dir = scratch / ("built-" + row["name"])
            built_dir.mkdir()
            session.run("build_runtime_sdist", [*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                        "--wheel-dir", str(built_dir), str(path)])
            built_files = list(built_dir.glob("*.whl"))
            if len(built_files) != 1:
                raise AuditError("runtime_build_ambiguous")
            built_receipt = {"source_name": row["name"], "source_sha256": row["sha256"],
                             "filename": built_files[0].name, **verify_artifact(built_files[0], None)}
            result["runtime_built_wheels"].append(built_receipt)
            install_paths.append(str(built_files[0]))
        session.run("install_verified_dependencies", [*pip, "install", "--no-index", "--no-deps", "--no-build-isolation", "--no-compile", *install_paths])
        source_url = "https://codeload.github.com/resemble-ai/chatterbox/tar.gz/" + SOURCE_REVISION
        source = scratch / "chatterbox-source.tar.gz"
        source_receipt = session.download(source_url, source, limit=64*1024**2, hosts=("codeload.github.com",))
        result["source_archive"] = {"url": source_url, "revision": SOURCE_REVISION, **source_receipt,
                                    "publisher_sha256_available": False}
        session.run("build_pinned_source", [*pip, "wheel", "--no-deps", "--no-index", "--no-build-isolation", "--wheel-dir", str(scratch / "built"), str(source)])
        built = list((scratch / "built").glob("*.whl"))
        if len(built) != 1:
            raise AuditError("source_build_ambiguous")
        result["source_built_wheel"] = {"filename": built[0].name, **verify_artifact(built[0], None)}
        session.run("install_pinned_source", [*pip, "install", "--no-index", "--no-deps", "--no-compile", str(built[0])])
        collected = scratch / "collected"
        collect_error = None
        try:
            session.run("collect_environment", [str(python), "-S", str(collector), "--env-root", str(scratch / "venv"),
                        "--site-packages", str(scratch / "venv/lib/python3.11/site-packages"), "--output", str(collected),
                        "--max-output-bytes", str(28 * 1024**2)])
        except AuditError as error:
            collect_error = error
        validate_outputs(collected, 28 * 1024**2)
        for path in collected.rglob("*"):
            if path.is_file():
                destination = output / path.relative_to(collected)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        if collect_error:
            raise collect_error
        result["status"] = "completed"
    except AuditError as error:
        result["status"], result["error"] = "failed", str(error)
    except Exception:
        result["status"], result["error"] = "failed", "audit_unexpected_failure"
    finally:
        if session:
            result["stages"] = session.stages
            result["explicit_download_bytes"] = session.downloaded_bytes
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
            result["cleanup_completed"] = not scratch.exists()
            if not result["cleanup_completed"]:
                result["status"], result["error"] = "failed", "scratch_cleanup_failed"
        result["total_seconds"] = round(time.monotonic() - started, 3)
        (output / "run.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        validate_outputs(output)
    print(json.dumps({"status": result["status"], "error": result.get("error"), "seconds": result["total_seconds"]}))
    return 0 if result["status"] == "completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("d94-evidence.json"))
    parser.add_argument("--collector", type=Path, default=Path(__file__).with_name("collect_env.py"))
    args = parser.parse_args(argv)
    try:
        return audit(args.output, args.policy.resolve(), args.collector.resolve())
    except AuditError as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())

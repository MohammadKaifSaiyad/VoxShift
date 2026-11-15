"""Bounded, model-free checkpoint transport for a synthetic Phase 0 spike.

This deliberately requires an exact job snapshot on resume. It is not the
application's editable state store, provider protocol, or full voice registry.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import wave
import zipfile

MAX_BUNDLE_BYTES = 64 * 1024 ** 2
MAX_MANIFEST_BYTES = 1024 ** 2
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_REVISION = re.compile(r"[a-f0-9]{40}\Z")
_JOB_KEYS = {"schema_version", "kind", "job_id", "stage", "source_sha256",
             "model", "voice", "config", "overrides_sha256", "items"}
_ROW_KEYS = {"item_hash", "file", "sha256", "bytes", "audio_s", "generation_s", "watermark_score"}


class BatchError(Exception):
    """Failures use fixed messages, never job text or supplied paths."""


def _require(condition, message):
    if not condition:
        raise BatchError(message)


def _matches(pattern, value):
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def _keys(value, expected):
    return isinstance(value, dict) and set(value) == expected


def _number(value, positive=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (not positive or value > 0))


def _json_value(value, depth=0):
    if depth > 20:
        return False
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_value(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _json_value(v, depth + 1) for k, v in value.items())
    return False


def _canonical_bytes(value):
    _require(_json_value(value), "Value is not bounded finite JSON")
    try:
        result = json.dumps(value, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise BatchError("Value cannot be serialized safely") from None
    _require(len(result) <= MAX_MANIFEST_BYTES, "JSON snapshot exceeds the size limit")
    return result


def canonical_hash(value):
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def validate_job(job):
    _require(_keys(job, _JOB_KEYS), "Job schema is invalid")
    _require(type(job["schema_version"]) is int and job["schema_version"] == 1
             and job["kind"] == "voxshift-kaggle-batch"
             and job["stage"] == "GENERATING_TTS", "Job schema is unsupported")
    _require(_matches(_ID, job["job_id"]), "Job identity is invalid")
    for key in ("source_sha256", "overrides_sha256"):
        _require(_matches(_HASH, job[key]), "Job hash is invalid")
    model = job["model"]
    _require(_keys(model, {"source_revision", "model_id", "revision"}), "Model schema is invalid")
    _require(_matches(_REVISION, model["revision"])
             and _matches(_REVISION, model["source_revision"]), "Model revision is invalid")
    _require(isinstance(model["model_id"], str)
             and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", model["model_id"])),
             "Model identity is invalid")
    voice = job["voice"]
    _require(_keys(voice, {"voice_id", "speaker_id", "conditioning_sha256"}), "Voice schema is invalid")
    _require(_matches(_ID, voice["voice_id"]) and _matches(_ID, voice["speaker_id"])
             and _matches(_HASH, voice["conditioning_sha256"]), "Voice identity is invalid")
    _require(type(job["config"]) is dict, "Config schema is invalid")
    items = job["items"]
    _require(type(items) is list and 1 <= len(items) <= 1000, "Job item count is invalid")
    seen = set()
    for item in items:
        _require(_keys(item, {"id", "text", "seed"}), "Item schema is invalid")
        _require(_matches(_ID, item["id"]) and item["id"] not in seen, "Item identity is invalid")
        seen.add(item["id"])
        _require(type(item["text"]) is str and 1 <= len(item["text"]) <= 4096
                 and bool(item["text"].strip()), "Item text is invalid")
        _require(type(item["seed"]) is int and 0 <= item["seed"] < 2 ** 32, "Item seed is invalid")
    _canonical_bytes(job)
    return job


def job_hash(job):
    validate_job(job)
    return canonical_hash(job)


def item_hash(job, item):
    validate_job(job)
    _require(item in job["items"], "Item is not in the job snapshot")
    return canonical_hash({"item": item, "voice": job["voice"], "model": job["model"],
                           "config": job["config"], "overrides_sha256": job["overrides_sha256"],
                           "stage": job["stage"], "schema_version": job["schema_version"]})


def empty_checkpoint(job):
    return {"schema_version": 1, "kind": "voxshift-kaggle-checkpoint",
            "job_hash": job_hash(job), "results": {}}


def _checkpoint_rows(job, checkpoint):
    expected_job_hash = job_hash(job)
    _require(_keys(checkpoint, {"schema_version", "kind", "job_hash", "results"}),
             "Checkpoint schema is invalid")
    _require(type(checkpoint["schema_version"]) is int and checkpoint["schema_version"] == 1
             and checkpoint["kind"] == "voxshift-kaggle-checkpoint", "Checkpoint schema is unsupported")
    _require(checkpoint["job_hash"] == expected_job_hash, "Checkpoint belongs to a different job snapshot")
    results = checkpoint["results"]
    _require(type(results) is dict, "Checkpoint results are invalid")
    items = {item["id"]: item for item in job["items"]}
    _require(set(results) <= set(items), "Checkpoint includes unknown items")
    rows = {}
    for identity, row in results.items():
        _require(_keys(row, _ROW_KEYS), "Checkpoint result schema is invalid")
        expected_hash = item_hash(job, items[identity])
        expected_file = identity + "." + expected_hash + ".wav"
        _require(row["item_hash"] == expected_hash and row["file"] == expected_file,
                 "Checkpoint item identity does not match")
        _require(_matches(_HASH, row["sha256"]), "Checkpoint file hash is invalid")
        _require(type(row["bytes"]) is int and 44 < row["bytes"] <= MAX_BUNDLE_BYTES,
                 "Checkpoint file size is invalid")
        _require(_number(row["audio_s"], positive=True) and row["audio_s"] <= 120
                 and _number(row["generation_s"], positive=True)
                 and _number(row["watermark_score"]), "Checkpoint metrics are invalid")
        rows[expected_file] = row
    _canonical_bytes(checkpoint)
    return rows


def _audio_duration(data):
    _require(44 < len(data) <= MAX_BUNDLE_BYTES, "Audio size is invalid")
    try:
        with wave.open(io.BytesIO(data), "rb") as stream:
            _require(stream.getnchannels() == 1 and stream.getsampwidth() == 2
                     and stream.getframerate() == 24000 and stream.getcomptype() == "NONE",
                     "Audio must be mono PCM16 at 24 kHz")
            count = stream.getnframes()
            _require(0 < count <= 120 * 24000, "Audio duration is outside the experiment limit")
            frames = stream.readframes(count)
            _require(len(frames) == count * 2, "Audio is truncated")
            _require(any(frames), "Audio is silent")
            return count / 24000
    except (wave.Error, EOFError, ValueError, OverflowError):
        raise BatchError("Audio format is invalid") from None


def _verify_audio(data, row):
    _require(len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"],
             "Checkpoint audio checksum failed")
    duration = _audio_duration(data)
    _require(abs(duration - row["audio_s"]) < 1e-9, "Checkpoint audio duration does not match")


def _read_audio(output_dir, rows):
    output_dir = Path(output_dir)
    _require(output_dir.is_dir() and not output_dir.is_symlink(), "Audio directory is unavailable")
    contents = {}
    total = 0
    try:
        for name, row in rows.items():
            path = output_dir / name
            _require(path.is_file() and not path.is_symlink(), "Audio file is unavailable")
            _require(path.stat().st_size == row["bytes"], "Checkpoint audio size does not match")
            total += row["bytes"]
            _require(total <= MAX_BUNDLE_BYTES - MAX_MANIFEST_BYTES, "Checkpoint exceeds the size limit")
            data = path.read_bytes()
            _verify_audio(data, row)
            contents[name] = data
    except OSError:
        raise BatchError("Checkpoint audio could not be read") from None
    return contents


def add_result(job, checkpoint, output_dir, item, metrics):
    rows = _checkpoint_rows(job, checkpoint)
    _read_audio(output_dir, rows)
    expected_hash = item_hash(job, item)
    _require(item["id"] not in checkpoint["results"], "Completed items are immutable")
    _require(_keys(metrics, {"generation_s", "watermark_score"})
             and _number(metrics["generation_s"], positive=True)
             and _number(metrics["watermark_score"]), "Result metrics are invalid")
    name = item["id"] + "." + expected_hash + ".wav"
    path = Path(output_dir) / name
    try:
        _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BUNDLE_BYTES,
                 "Result audio is unavailable")
        data = path.read_bytes()
    except OSError:
        raise BatchError("Result audio could not be read") from None
    duration = _audio_duration(data)
    checkpoint["results"][item["id"]] = {
        "item_hash": expected_hash, "file": name, "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data), "audio_s": duration, "generation_s": metrics["generation_s"],
        "watermark_score": metrics["watermark_score"],
    }
    return checkpoint


def export_checkpoint(job, checkpoint, output_dir, bundle_path):
    rows = _checkpoint_rows(job, checkpoint)
    contents = _read_audio(output_dir, rows)
    manifest = _canonical_bytes(checkpoint)
    bundle_path = Path(bundle_path)
    temp_path = None
    try:
        _require(bundle_path.parent.is_dir() and not bundle_path.is_symlink(),
                 "Checkpoint destination is unavailable")
        fd, name = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp", dir=bundle_path.parent)
        os.close(fd)
        temp_path = Path(name)
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("checkpoint.json", manifest)
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)
        _require(temp_path.stat().st_size <= MAX_BUNDLE_BYTES, "Checkpoint exceeds the size limit")
        with temp_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_path, bundle_path)
        return bundle_path
    except OSError:
        raise BatchError("Checkpoint could not be published") from None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _parse_checkpoint(data):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, "Checkpoint contains duplicate JSON keys")
            result[key] = value
        return result
    try:
        return json.loads(data, object_pairs_hook=unique_object)
    except (ValueError, UnicodeError, RecursionError):
        raise BatchError("Checkpoint JSON is invalid") from None


def import_checkpoint(job, bundle_path, output_dir):
    validate_job(job)
    bundle_path, output_dir = Path(bundle_path), Path(output_dir)
    contents = {}
    try:
        _require(bundle_path.is_file() and not bundle_path.is_symlink()
                 and bundle_path.stat().st_size <= MAX_BUNDLE_BYTES, "Checkpoint bundle is unavailable")
        with zipfile.ZipFile(bundle_path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            _require(len(names) == len(set(names)) and 1 <= len(names) <= len(job["items"]) + 1,
                     "Checkpoint has duplicate or excessive entries")
            _require(sum(info.file_size for info in infos) <= MAX_BUNDLE_BYTES,
                     "Checkpoint exceeds the size limit")
            for info in infos:
                mode = (info.external_attr >> 16) & 0xFFFF
                _require(not info.is_dir() and not info.flag_bits & 1
                         and stat.S_IFMT(mode) in (0, stat.S_IFREG)
                         and bool(re.fullmatch(r"[A-Za-z0-9_.-]+", info.filename)),
                         "Checkpoint contains unsafe entries")
            _require("checkpoint.json" in names, "Checkpoint manifest is missing")
            _require(archive.getinfo("checkpoint.json").file_size <= MAX_MANIFEST_BYTES,
                     "Checkpoint manifest exceeds the size limit")
            checkpoint = _parse_checkpoint(archive.read("checkpoint.json"))
            rows = _checkpoint_rows(job, checkpoint)
            _require(set(names) == set(rows) | {"checkpoint.json"}, "Checkpoint files do not match its manifest")
            for name, row in rows.items():
                _require(archive.getinfo(name).file_size == row["bytes"], "Checkpoint audio size does not match")
                data = archive.read(name)
                _verify_audio(data, row)
                contents[name] = data
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError):
        raise BatchError("Checkpoint bundle could not be read") from None

    # The complete archive has been verified; only now may the destination change.
    staging = None
    try:
        _require(not output_dir.is_symlink() and (not output_dir.exists()
                 or (output_dir.is_dir() and not any(output_dir.iterdir()))),
                 "Checkpoint destination must be empty")
        _require(output_dir.parent.is_dir(), "Checkpoint destination parent is unavailable")
        staging = Path(tempfile.mkdtemp(prefix=".resume-", dir=output_dir.parent))
        for name, data in contents.items():
            with (staging / name).open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(staging, output_dir)
        return checkpoint
    except OSError:
        raise BatchError("Checkpoint could not be imported") from None
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)

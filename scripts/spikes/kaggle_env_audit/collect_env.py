#!/usr/bin/env python3
"""Read an explicit installed environment without importing its package code.

Run with Python -S. This is evidence collection, never a license allowlist or a
claim of production clearance. Only JSON and bounded UTF-8 license text leave
the environment; native libraries and package assets are hashed in place.
"""
from __future__ import annotations

import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

BLOCKED = frozenset(("pykakasi", "gradio", "spacy-pkuseg"))
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_NOTICE_BYTES = 2 * 1024 * 1024
MAX_FILES = 200_000
MAX_HASH_BYTES = 32 * 1024 ** 3
MAX_DISTRIBUTIONS = 600
DEFAULT_OUTPUT_BYTES = 32 * 1024 * 1024
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.!+_-]{0,127}\Z")
NATIVE_RE = re.compile(r"(?:\.so(?:\.[0-9]+)*|\.dylib|\.dll|\.pyd|\.a)\Z", re.I)
NOTICE_RE = re.compile(r"(?:^|/)(?:licen[cs]e[^/]*|copying[^/]*|notice[^/]*|third.party[^/]*)\Z", re.I)


class AuditError(Exception):
    """A fixed machine-readable code, never a filesystem or package message."""


def normalize_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _safe_relative(root, base, value):
    """Resolve RECORD's normal ../bin entries but reject escapes and symlinks."""
    if not value or len(value) > 2048 or "\\" in value or any(ord(c) < 32 for c in value):
        raise AuditError("record_path_invalid")
    rel = Path(value)
    if rel.is_absolute():
        raise AuditError("record_path_invalid")
    path = Path(os.path.abspath(base / rel))
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise AuditError("record_path_invalid") from None
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise AuditError("record_path_invalid")
    return path


def _read_small(path, limit):
    if not path.is_file() or path.is_symlink():
        raise AuditError("audit_file_unavailable")
    if path.stat().st_size > limit:
        raise AuditError("audit_file_too_large")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise AuditError("audit_file_too_large")
    return raw


def _hash_file(path, algorithm, budget):
    if path.stat().st_size + budget[0] > MAX_HASH_BYTES:
        raise AuditError("hash_budget_exceeded")
    actual = hashlib.sha256()
    other = hashlib.new(algorithm) if algorithm != "sha256" else actual
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
            if other is not actual:
                other.update(block)
            size += len(block)
            budget[0] += len(block)
            if budget[0] > MAX_HASH_BYTES:
                raise AuditError("hash_budget_exceeded")
    return actual.hexdigest(), other.digest(), size


def _requirements(metadata):
    # Preserve constraints/markers but never copy authentication/query strings.
    values = []
    for value in metadata.get_all("Requires-Dist", []):
        if re.search(r"(?:https?|git\+https?|file)://", value, re.I):
            value = value.split("@", 1)[0].strip() + " @ [direct URL redacted]"
        values.append(value)
    return values


def _direct_source(path):
    raw = _read_small(path, MAX_METADATA_BYTES)
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("vcs_info", {}), dict):
        raise AuditError("direct_source_invalid")
    result = {"direct_url_sha256": hashlib.sha256(raw).hexdigest()}
    # Intentionally omit URLs and requested_revision (may contain credentials).
    vcs = data.get("vcs_info", {})
    if vcs.get("vcs") == "git" and re.fullmatch(r"[a-fA-F0-9]{40,64}", str(vcs.get("commit_id", ""))):
        result.update({"vcs": "git", "commit_id": vcs["commit_id"].lower()})
    return result


def _record(root, site, dist_path, budget, errors):
    rows, native, sources, notices = [], [], [], set()
    counts = {"verified": 0, "unhashed": 0, "missing_generated": 0,
              "missing": 0, "mismatched": 0, "invalid": 0}
    record = dist_path / "RECORD"
    try:
        raw = _read_small(record, MAX_RECORD_BYTES)
        text = raw.decode("utf-8")
    except (AuditError, UnicodeError):
        errors.add("record_unavailable")
        return {**counts, "entries": rows}, native, sources, notices
    seen = set()
    for entry in csv.reader(io.StringIO(text, newline="")):
        if len(rows) >= MAX_FILES:
            raise AuditError("record_entry_budget_exceeded")
        if len(entry) != 3:
            errors.add("record_row_invalid")
            counts["invalid"] += 1
            continue
        relative, declared_hash, declared_size = entry
        try:
            path = _safe_relative(root, site, relative)
        except AuditError:
            errors.add("record_path_invalid")
            counts["invalid"] += 1
            # The rejected value itself is not copied into output.
            continue
        key = path.relative_to(root).as_posix()
        if key in seen:
            errors.add("record_duplicate_path")
            counts["invalid"] += 1
            continue
        seen.add(key)
        row = {"path": key, "status": "pending"}
        rows.append(row)
        if not path.is_file():
            if not declared_hash and path.suffix == ".pyc":
                row["status"] = "missing_generated"
                counts["missing_generated"] += 1
            else:
                row["status"] = "missing"
                counts["missing"] += 1
                errors.add("record_file_missing")
            continue
        algorithm = "sha256"
        expected = None
        if declared_hash:
            try:
                algorithm, expected = declared_hash.split("=", 1)
                if algorithm not in ("sha256", "sha384", "sha512") or not re.fullmatch(r"[A-Za-z0-9_-]+", expected):
                    raise ValueError
                if len(base64.urlsafe_b64decode(expected + "=" * (-len(expected) % 4))) != hashlib.new(algorithm).digest_size:
                    raise ValueError
            except (ValueError, TypeError):
                row["status"] = "invalid_hash"
                counts["invalid"] += 1
                errors.add("record_hash_invalid")
                continue
        actual_sha256, actual_digest, size = _hash_file(path, algorithm, budget)
        row.update({"sha256": actual_sha256, "bytes": size})
        mismatch = False
        if expected is not None:
            row["record_algorithm"] = algorithm
            row["record_digest"] = expected
            encoded = base64.urlsafe_b64encode(actual_digest).rstrip(b"=").decode("ascii")
            if expected != encoded:
                errors.add("record_hash_mismatch")
                mismatch = True
        if declared_size:
            if not declared_size.isdecimal() or int(declared_size) != size:
                errors.add("record_size_mismatch")
                mismatch = True
        if mismatch:
            row["status"] = "mismatch"
            counts["mismatched"] += 1
        elif expected is None:
            row["status"] = "unhashed_observed"
            counts["unhashed"] += 1
        else:
            row["status"] = "verified"
            counts["verified"] += 1
        identity = {"path": key, "bytes": size, "sha256": actual_sha256}
        if NATIVE_RE.search(path.name):
            native.append(identity)
        if path.suffix == ".py":
            sources.append(identity)
        if NOTICE_RE.search(key) or "/licenses/" in key.lower():
            notices.add(path)
    return {**counts, "sha256": hashlib.sha256(raw).hexdigest(), "entries": rows}, native, sources, notices


def _flags(declaration, classifiers, notices):
    flags = set()
    if (not declaration or declaration.strip().lower() in ("unknown", "none", "noassertion")) and not classifiers:
        flags.add("license_declaration_missing")
    text = "\n".join([declaration or "", *classifiers, *notices]).lower()
    if re.search(r"\b[al]?gpl\b|gnu (?:lesser |affero )?general public", text):
        flags.add("copyleft_text_requires_review")
    if any(word in text for word in ("proprietary", "non-commercial", "noncommercial", "research only")):
        flags.add("restricted_text_requires_review")
    if "gcc runtime library exception" in text or "gcc-exception" in text:
        flags.add("gcc_exception_scope_requires_review")
    if not notices:
        flags.add("no_license_file_found")
    return sorted(flags)


def _unrecorded_native(root, site, recorded, budget, errors):
    """Discover bundled binaries absent from all installed RECORD manifests."""
    native = []
    count = 0
    for directory, dirs, files in os.walk(site, followlinks=False):
        count += len(dirs) + len(files)
        if count > MAX_FILES:
            raise AuditError("environment_entry_budget_exceeded")
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                errors.add("uninspected_symlink_directory")
        for name in files:
            if not NATIVE_RE.search(name):
                continue
            relative = (Path(directory) / name).relative_to(site).as_posix()
            try:
                path = _safe_relative(root, site, relative)
            except AuditError:
                errors.add("native_path_invalid")
                continue
            key = path.relative_to(root).as_posix()
            if key in recorded:
                continue
            sha, _, size = _hash_file(path, "sha256", budget)
            native.append({"path": key, "sha256": sha, "bytes": size})
            errors.add("unrecorded_native_file")
    return sorted(native, key=lambda item: item["path"])


def collect_environment(env_root, site_packages, output, max_output_bytes=DEFAULT_OUTPUT_BYTES):
    if not isinstance(max_output_bytes, int) or not 2048 <= max_output_bytes <= DEFAULT_OUTPUT_BYTES:
        raise AuditError("output_budget_invalid")
    root, site, out = Path(env_root), Path(site_packages), Path(output)
    if root.is_symlink() or site.is_symlink() or out.is_symlink():
        raise AuditError("audit_root_invalid")
    root, site, out = root.resolve(), site.resolve(), out.resolve()
    if not root.is_dir() or not site.is_dir():
        raise AuditError("audit_root_invalid")
    try:
        site_relative = site.relative_to(root).as_posix()
    except ValueError:
        raise AuditError("audit_root_invalid") from None
    if site == root or out == root or root in out.parents or out == site:
        raise AuditError("audit_output_invalid")
    # Validate the explicit site path and its internal ancestors without imports.
    _safe_relative(root, root, site_relative)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "environment.json").exists() or (out / "licenses").exists():
        raise AuditError("audit_output_already_exists")
    errors = set()
    report = {"schema_version": 1, "kind": "voxshift-environment-audit",
              "status": "running", "production_cleared": False,
              "site_packages": site_relative, "distributions": [],
              "excluded_present": [], "errors": [], "unrecorded_native_files": [],
              "method": "Explicit metadata/RECORD files and a site-packages native-file inventory; installed package code not imported. Runtime flags require human review."}
    budget = [0]
    notice_bytes = 0
    names = set()
    try:
        dist_paths = sorted(p for p in site.iterdir() if p.name.endswith((".dist-info", ".egg-info")))
        if not dist_paths:
            errors.add("no_distributions")
        if len(dist_paths) > MAX_DISTRIBUTIONS:
            raise AuditError("distribution_budget_exceeded")
        for dist_path in dist_paths:
            package_errors = set()
            dist = {"name": None, "version": None, "metadata_sha256": None,
                    "license_expression": None, "license_field": None,
                    "license_classifiers": [], "requires_dist": [],
                    "license_cleared": False, "record": {}, "native_files": [],
                    "source_files": [], "source_manifest_sha256": None,
                    "license_files": [], "direct_source": None,
                    "review_flags": [], "errors": []}
            report["distributions"].append(dist)
            try:
                dist_path = _safe_relative(root, site, dist_path.name)
                dist["metadata_directory"] = dist_path.relative_to(root).as_posix()
                if not dist_path.is_dir() or not dist_path.name.endswith(".dist-info"):
                    raise AuditError("distribution_format_unsupported")
                metadata_path = _safe_relative(root, dist_path, "METADATA")
                raw = _read_small(metadata_path, MAX_METADATA_BYTES)
                dist["metadata_sha256"] = hashlib.sha256(raw).hexdigest()
                metadata = BytesParser().parsebytes(raw, headersonly=True)
                name, version = metadata.get("Name", ""), metadata.get("Version", "")
                if not NAME_RE.fullmatch(name) or not VERSION_RE.fullmatch(version):
                    raise AuditError("distribution_identity_invalid")
                name = normalize_name(name)
                if name in names:
                    raise AuditError("duplicate_distribution")
                names.add(name)
                if name in BLOCKED:
                    report["excluded_present"].append(name)
                    package_errors.add("excluded_distribution")
                record, native, sources, notice_paths = _record(root, site, dist_path, budget, package_errors)
                declaration = metadata.get("License-Expression") or metadata.get("License")
                classifiers = [c for c in metadata.get_all("Classifier", []) if c.startswith("License ::")]
                dist.update({"name": name, "version": version,
                        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
                        "license_expression": metadata.get("License-Expression"),
                        "license_field": metadata.get("License"), "license_classifiers": classifiers,
                        "requires_dist": _requirements(metadata),
                        "license_cleared": False, "record": record, "native_files": native,
                        "source_files": sources, "source_manifest_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
                        "license_files": [], "direct_source": None, "review_flags": [], "errors": []})
                for declared in metadata.get_all("License-File", []):
                    notice_path = _safe_relative(root, dist_path, declared)
                    if not notice_path.exists():
                        notice_path = _safe_relative(root, dist_path / "licenses", declared)
                    if not notice_path.exists():
                        package_errors.add("declared_license_file_missing")
                    else:
                        notice_paths.add(notice_path)
                license_texts = []
                for notice in sorted(notice_paths):
                    raw_notice = _read_small(notice, MAX_NOTICE_BYTES)
                    try:
                        text = raw_notice.decode("utf-8")
                    except UnicodeError:
                        raise AuditError("license_not_utf8_text") from None
                    if "\x00" in text:
                        raise AuditError("license_not_utf8_text")
                    if notice_bytes + len(raw_notice) > max_output_bytes // 2:
                        raise AuditError("output_budget_exceeded")
                    sha = hashlib.sha256(raw_notice).hexdigest()
                    target = Path("licenses") / (name + "-" + hashlib.sha256(dist_path.name.encode()).hexdigest()[:12]) / (sha + ".txt")
                    destination = out / target
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not destination.exists():
                        destination.write_bytes(raw_notice)
                        notice_bytes += len(raw_notice)
                    dist["license_files"].append({"installed_path": notice.relative_to(root).as_posix(),
                        "output_path": target.as_posix(), "bytes": len(raw_notice), "sha256": sha})
                    license_texts.append(text)
                direct = dist_path / "direct_url.json"
                if direct.exists():
                    _safe_relative(root, dist_path, "direct_url.json")
                    dist["direct_source"] = _direct_source(direct)
                dist["review_flags"] = _flags(declaration, classifiers, license_texts)
            except AuditError as error:
                package_errors.add(str(error))
            except (OSError, ValueError, csv.Error, TypeError, KeyError):
                package_errors.add("distribution_read_failed")
            dist["errors"] = sorted(package_errors)
            errors.update(package_errors)
        recorded = {row["path"] for dist in report["distributions"]
                    for row in dist["record"].get("entries", [])}
        report["unrecorded_native_files"] = _unrecorded_native(root, site, recorded, budget, errors)
    except AuditError as error:
        errors.add(str(error))
    except OSError:
        errors.add("environment_read_failed")
    report["excluded_present"].sort()
    report["status"] = "failed" if errors else "completed"
    report["errors"] = sorted(errors)
    report["summary"] = {"distribution_count": len(report["distributions"]),
                         "hashed_input_bytes": budget[0], "exported_notice_bytes": notice_bytes,
                         "native_file_count": sum(len(d["native_files"]) for d in report["distributions"]),
                         "unrecorded_native_file_count": len(report["unrecorded_native_files"]),
                         "license_entry_count": sum(len(d["license_files"]) for d in report["distributions"])}
    payload = (json.dumps(report, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()
    if len(payload) + notice_bytes > max_output_bytes:
        errors.add("output_budget_exceeded")
        report = {"schema_version": 1, "kind": "voxshift-environment-audit", "status": "failed",
                  "production_cleared": False, "errors": sorted(errors), "distributions": [],
                  "excluded_present": report["excluded_present"], "summary": report["summary"]}
        payload = (json.dumps(report, indent=2) + "\n").encode()
    (out / "environment.json").write_bytes(payload)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-root", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-output-bytes", type=int, default=DEFAULT_OUTPUT_BYTES)
    args = parser.parse_args(argv)
    try:
        result = collect_environment(args.env_root, args.site_packages, args.output,
                                     max_output_bytes=args.max_output_bytes)
        print(json.dumps({"status": result["status"], "errors": result["errors"], "summary": result["summary"]}))
        return 0 if result["status"] == "completed" else 1
    except AuditError as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Offline safety and identity checks; no ML imports, models, or network required."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


RUNNER = Path(__file__).resolve().parents[2] / "scripts/spikes/mac_s4b/run_s4b.py"
spec = importlib.util.spec_from_file_location("mac_s4b", RUNNER)
s4b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4b)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / ("a" * 40)
        self.snapshot.mkdir()
        names = ["ve.safetensors", "t3_turbo_v1.safetensors",
                 "s3gen_meanflow.safetensors", "conds.pt", "tokenizer.json",
                 "tokenizer_config.json"]
        self.manifest = {
            "schema_version": 1, "variant": "turbo",
            "model_id": "ResembleAI/chatterbox-turbo", "revision": "a" * 40,
            "files": [],
        }
        for name in names:
            data = ("fixture:" + name).encode()
            (self.snapshot / name).write_bytes(data)
            self.manifest["files"].append({"path": name, "sha256": hashlib.sha256(data).hexdigest()})
        self.manifest_path = self.root / "manifest.json"
        self.save()
        self.source = self.root / "tts_turbo.py"
        self.source.write_text('class ChatterboxTurboTTS:\n    @classmethod\n    def from_local(cls, ckpt_dir, device):\n        return "t3_turbo_v1.safetensors"\n')

    def save(self):
        self.manifest_path.write_text(json.dumps(self.manifest))

    def validate(self, variant="turbo"):
        return s4b.validate_snapshot(self.snapshot, self.manifest_path, variant)

    def test_accepts_pinned_complete_hashed_snapshot(self):
        result = self.validate()
        self.assertEqual(result["revision"], "a" * 40)
        self.assertEqual(len(result["files"]), 6)

    def test_rejects_wrong_model_even_with_complete_files(self):
        self.manifest["model_id"] = "ResembleAI/chatterbox"
        self.save()
        with self.assertRaises(s4b.PreflightError):
            self.validate()

    def test_rejects_nano_claim_for_turbo_snapshot(self):
        with self.assertRaises(s4b.PreflightError):
            self.validate("nano")

    def test_requires_built_in_voice(self):
        (self.snapshot / "conds.pt").unlink()
        with self.assertRaises(s4b.PreflightError):
            self.validate()

    def test_detects_changed_weight_before_load(self):
        (self.snapshot / "ve.safetensors").write_bytes(b"changed")
        with self.assertRaises(s4b.PreflightError):
            self.validate()

    def test_rejects_unhashed_tokenizer_configuration(self):
        (self.snapshot / "special_tokens_map.json").write_text("{}")
        with self.assertRaises(s4b.PreflightError):
            self.validate()

    def slow_tokenizer(self, include_merges=True):
        (self.snapshot / "tokenizer.json").unlink()
        self.manifest["files"] = [row for row in self.manifest["files"] if row["path"] != "tokenizer.json"]
        for name in ("vocab.json", "merges.txt") if include_merges else ("vocab.json",):
            data = ("fixture:" + name).encode()
            (self.snapshot / name).write_bytes(data)
            self.manifest["files"].append({"path": name, "sha256": hashlib.sha256(data).hexdigest()})
        self.save()

    def test_accepts_complete_hashed_slow_tokenizer_without_tokenizer_json(self):
        self.slow_tokenizer()
        result = self.validate()
        self.assertIn("vocab.json", result["files"])
        self.assertIn("merges.txt", result["files"])

    def test_rejects_incomplete_slow_tokenizer_pair(self):
        self.slow_tokenizer(include_merges=False)
        with self.assertRaises(s4b.PreflightError):
            self.validate()

    def test_rejects_traversal_duplicate_and_unpinned_revision(self):
        for change in ("traversal", "duplicate", "revision"):
            with self.subTest(change=change):
                original = json.loads(self.manifest_path.read_text())
                if change == "traversal":
                    self.manifest["files"][0]["path"] = "../ve.safetensors"
                elif change == "duplicate":
                    self.manifest["files"].append(self.manifest["files"][0])
                else:
                    self.manifest["revision"] = "main"
                self.save()
                with self.assertRaises(s4b.PreflightError):
                    self.validate()
                self.manifest = original
                self.save()

    def test_nano_requires_explicit_loader_capability(self):
        with self.assertRaises(s4b.PreflightError):
            s4b.inspect_loader(self.source, "nano")
        self.source.write_text('class ChatterboxTurboTTS:\n    @classmethod\n    def from_local(cls, ckpt_dir, device, nano=False):\n        return "t3_nano_v1.safetensors" if nano else "t3_turbo_v1.safetensors"\n')
        self.assertTrue(s4b.inspect_loader(self.source, "nano")["nano_supported"])

    def test_finds_active_overlay_source_without_executing_package(self):
        overlay = self.root / "overlay"
        package = overlay / "chatterbox"
        package.mkdir(parents=True)
        sentinel = self.root / "package_was_imported"
        (package / "__init__.py").write_text(
            f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('executed')\n"
            "raise RuntimeError('Package must not execute in preflight')\n"
        )
        source = package / "tts_turbo.py"
        source.write_text(self.source.read_text())
        with mock.patch.object(sys, "path", [str(overlay)] + sys.path):
            importlib.invalidate_caches()
            selected = s4b.installed_source()
        self.assertEqual(selected, source)
        self.assertFalse(sentinel.exists())
        self.assertNotIn("chatterbox", sys.modules)

    def test_rejects_loader_path_or_content_drift(self):
        expected = hashlib.sha256(self.source.read_bytes()).hexdigest()
        other = self.root / "other_loader.py"
        other.write_bytes(self.source.read_bytes())
        with self.assertRaises(s4b.PreflightError):
            s4b.verify_loaded_source(other, self.source, expected)
        self.source.write_text("changed after inspection")
        with self.assertRaises(s4b.PreflightError):
            s4b.verify_loaded_source(self.source, self.source, expected)

    def test_existing_output_is_never_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        marker = output / "results.json"
        marker.write_text("original evidence")
        with self.assertRaises(s4b.PreflightError):
            s4b.reserve_output(output)
        self.assertEqual(marker.read_text(), "original evidence")

    def test_disk_policy_distinguishes_fetch_from_offline_benchmark(self):
        self.assertIsNone(s4b.disk_blocker(3 * s4b.GIB, proposed_fetch=False))
        self.assertIsNotNone(s4b.disk_blocker(3 * s4b.GIB, proposed_fetch=True))
        self.assertIsNotNone(s4b.disk_blocker(s4b.GIB, proposed_fetch=False))

    def test_preflight_runs_without_site_packages_or_torch(self):
        completed = subprocess.run([
            sys.executable, "-S", str(RUNNER), "preflight", "--variant", "turbo",
            "--snapshot", str(self.snapshot), "--manifest", str(self.manifest_path),
            "--source", str(self.source),
        ], capture_output=True, text=True)
        report = json.loads(completed.stdout)
        self.assertEqual(report["model"]["variant"], "turbo")
        self.assertNotIn("torch", report["imported_ml_modules"])
        self.assertEqual(completed.stderr, "")

    def test_main_suppresses_library_text_and_exception_message(self):
        secret = "DO NOT PRINT THIS TRANSCRIPT"
        def failed_benchmark(_):
            print(secret)
            print(secret, file=sys.stderr)
            raise RuntimeError(secret)
        output, errors = io.StringIO(), io.StringIO()
        with mock.patch.object(s4b, "run_benchmark", failed_benchmark):
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = s4b.main(["bench", "--variant", "turbo", "--snapshot", str(self.snapshot),
                                  "--manifest", str(self.manifest_path), "--out", str(self.root / "run")])
        self.assertNotEqual(code, 0)
        self.assertNotIn(secret, output.getvalue() + errors.getvalue())
        self.assertEqual(json.loads(output.getvalue())["error_type"], "RuntimeError")

    def test_network_guard_blocks_dns_direct_ip_and_datagrams(self):
        with s4b.offline_guard() as counter:
            with self.assertRaises(s4b.OfflineError):
                socket.getaddrinfo("example.invalid", 443)
            with socket.socket() as sock:
                with self.assertRaises(s4b.OfflineError):
                    sock.connect(("127.0.0.1", 9))
                with self.assertRaises(s4b.OfflineError):
                    sock.connect_ex(("127.0.0.1", 9))
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                with self.assertRaises(s4b.OfflineError):
                    sock.sendto(b"x", ("127.0.0.1", 9))
        self.assertEqual(counter["blocked_calls"], 4)

    def test_native_library_output_is_suppressed_on_failure(self):
        program = f'''
import importlib.util, os, sys, warnings
spec = importlib.util.spec_from_file_location("s4b", {str(RUNNER)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def fail(_):
    os.write(1, b"PRIVATE_NATIVE_OUTPUT")
    os.write(2, b"PRIVATE_NATIVE_OUTPUT")
    warnings.warn("PRIVATE_NATIVE_OUTPUT", UserWarning)
    raise RuntimeError("PRIVATE_NATIVE_OUTPUT")
module.run_benchmark = fail
raise SystemExit(module.main(["bench", "--variant", "turbo", "--snapshot", "/missing",
                             "--manifest", "/missing", "--out", "/missing"]))
'''
        completed = subprocess.run([sys.executable, "-S", "-c", program], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1)
        self.assertNotIn("PRIVATE_NATIVE_OUTPUT", completed.stdout + completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["error_type"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()

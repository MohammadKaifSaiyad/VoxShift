"""Model-free checks for the private Kaggle smoke-test boundary."""

import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
import zipfile

RUNNER = Path(__file__).resolve().parents[2] / "scripts/spikes/kaggle_smoke/run_smoke.py"
spec = importlib.util.spec_from_file_location("kaggle_smoke", RUNNER)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_submission_is_private_gpu_and_attaches_no_user_data(self):
        metadata = json.loads((RUNNER.parent / "kernel-metadata.template.json").read_text())
        self.assertIs(metadata["is_private"], True)
        self.assertIs(metadata["enable_gpu"], True)
        self.assertFalse(metadata["enable_tpu"])
        for key in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources"):
            self.assertEqual(metadata[key], [])

    def test_launcher_rejects_mac_before_any_setup(self):
        with self.assertRaises(smoke.SmokeError):
            smoke.require_kaggle("Darwin", self.root)
        with self.assertRaises(smoke.SmokeError):
            smoke.require_kaggle("Linux", self.root / "missing")

    def test_exact_lfs_and_git_blob_hashes_are_verified(self):
        p = self.root / "tokenizer_config.json"
        data = b'{"example":true}\n'
        p.write_bytes(data)
        self.assertEqual(smoke.verify_download(p, hashlib.sha256(data).hexdigest())["bytes"], len(data))
        git = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        self.assertEqual(smoke.verify_download(p, git)["sha256"], hashlib.sha256(data).hexdigest())

    def test_corrupt_weights_or_unknown_metadata_fail_closed(self):
        p = self.root / "weights"
        p.write_bytes(b"changed")
        for etag in ("0" * 64, "0" * 40, "unrecognized"):
            with self.subTest(etag=etag), self.assertRaises(smoke.SmokeError):
                smoke.verify_download(p, etag)

    def test_upstream_known_weight_hash_is_independent_of_etag(self):
        p = self.root / "weights"
        p.write_bytes(b"content")
        with self.assertRaises(smoke.SmokeError):
            smoke.verify_download(p, hashlib.sha256(b"content").hexdigest(), "0" * 64)

    def test_revisions_are_full_pins_and_unused_decoder_is_excluded(self):
        self.assertRegex(smoke.SOURCE_REVISION, r"^[a-f0-9]{40}$")
        self.assertRegex(smoke.MODEL_REVISION, r"^[a-f0-9]{40}$")
        self.assertNotIn("s3gen.safetensors", smoke.MODEL_FILES)
        self.assertIn("conds.pt", smoke.MODEL_FILES)
        self.assertIn("vocab.json", smoke.MODEL_FILES)
        self.assertIn("merges.txt", smoke.MODEL_FILES)

    def test_excluded_dependencies_are_not_installed(self):
        for forbidden in ("pykakasi", "gradio", "spacy-pkuseg"):
            self.assertFalse(any(p.lower().startswith(forbidden) for p in smoke.DEPENDENCIES))

    def test_network_guard_blocks_dns_and_direct_tcp_udp(self):
        with smoke.offline_guard() as counts:
            with self.assertRaises(smoke.SmokeError):
                socket.getaddrinfo("example.invalid", 443)
            with socket.socket() as sock:
                with self.assertRaises(smoke.SmokeError):
                    sock.connect(("127.0.0.1", 1))
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                with self.assertRaises(smoke.SmokeError):
                    sock.sendto(b"x", ("127.0.0.1", 1))
        self.assertEqual(counts["blocked_calls"], 3)

    def prepare_output(self):
        (self.root / "results.json").write_text(json.dumps({"status": "completed"}))
        (self.root / "summary.md").write_text("Synthetic smoke test\n")
        (self.root / "line_000.wav").write_bytes(b"synthetic fixture")

    def test_bundle_roundtrip_verifies_hashes_and_drops_weights(self):
        self.prepare_output()
        (self.root / "not-for-export.safetensors").write_bytes(b"weight")
        bundle = smoke.make_bundle(self.root)
        manifest = smoke.validate_bundle(bundle)
        self.assertEqual(set(manifest["files"]), {"results.json", "summary.md", "line_000.wav"})
        with zipfile.ZipFile(bundle) as archive:
            self.assertNotIn("not-for-export.safetensors", archive.namelist())

    def test_bundle_detects_modified_result(self):
        self.prepare_output()
        bundle = smoke.make_bundle(self.root)
        with zipfile.ZipFile(bundle) as archive:
            entries = {n: archive.read(n) for n in archive.namelist()}
        entries["results.json"] = b"changed"
        with zipfile.ZipFile(bundle, "w") as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        with self.assertRaises(smoke.SmokeError):
            smoke.validate_bundle(bundle)

    def test_bundle_refuses_undeclared_or_traversing_entries(self):
        self.prepare_output()
        bundle = smoke.make_bundle(self.root)
        with zipfile.ZipFile(bundle, "a") as archive:
            archive.writestr("../private.txt", "outside")
        with self.assertRaises(smoke.SmokeError):
            smoke.validate_bundle(bundle)

    def test_measurement_rejects_zero_nonfinite_or_missing_audio(self):
        for duration, seconds in ((0, 1), (1, -1), (float("nan"), 1), (1, float("inf"))):
            with self.subTest(duration=duration, seconds=seconds), self.assertRaises(smoke.SmokeError):
                smoke.rtf(seconds, duration)
        self.assertEqual(smoke.rtf(1, 2), 0.5)


if __name__ == "__main__":
    unittest.main()

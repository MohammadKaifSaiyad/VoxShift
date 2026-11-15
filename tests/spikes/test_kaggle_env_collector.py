"""Model-free tests for installed environment evidence, not license clearance."""
import base64
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[2] / "scripts/spikes/kaggle_env_audit/collect_env.py"


class CollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("voxshift_env_collector", MODULE)
        cls.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.audit)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = self.root / "env"
        self.site = self.env / "lib/python3.11/site-packages"
        self.site.mkdir(parents=True)
        self.out = self.root / "out"

    def fixture(self, name="example-demo", license_name="MIT", extra=None):
        folder = name.replace("-", "_")
        self.dist = self.site / (folder + "-1.0.dist-info")
        self.dist.mkdir()
        meta = "Name: " + name + "\nVersion: 1.0\nLicense-Expression: " + license_name
        meta += "\nRequires-Dist: other-package>=2; python_version >= '3.9'\n\n"
        files = {
            folder + "/__init__.py": b"raise RuntimeError('package must never be imported')\n",
            folder + "/LICENSE.txt": (license_name + " license text\n").encode(),
            folder + "/libexample.so.1": b"\x00native library bytes never imported\xff",
            folder + "-1.0.dist-info/METADATA": meta.encode(),
            "../../../bin/example-demo": b"#!/usr/bin/env python\n",
            "unsafe_startup.pth": b"import nonexistent_should_not_execute\n",
        }
        files.update(extra or {})
        self.rows = []
        for rel, raw in files.items():
            p = self.site / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
            self.rows.append([rel, "sha256=" + digest, str(len(raw))])
        self.rows.append([folder + "-1.0.dist-info/RECORD", "", ""])
        self.rows.append([folder + "/__pycache__/missing.cpython-311.pyc", "", ""])
        self.write_record()

    def write_record(self):
        with (self.dist / "RECORD").open("w", newline="") as stream:
            csv.writer(stream).writerows(self.rows)

    def collect(self, **kwargs):
        result = self.audit.collect_environment(self.env, self.site, self.out, **kwargs)
        self.assertEqual(result, json.loads((self.out / "environment.json").read_text()))
        return result

    def test_collects_native_hashes_notices_and_metadata_without_imports(self):
        self.fixture()
        result = self.collect()
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["production_cleared"])
        dist = result["distributions"][0]
        self.assertEqual(dist["name"], "example-demo")
        self.assertEqual(dist["license_expression"], "MIT")
        self.assertEqual(len(dist["requires_dist"]), 1)
        self.assertEqual(dist["record"]["verified"], 6)
        self.assertEqual(dist["record"]["missing_generated"], 1)
        native = dist["native_files"][0]
        self.assertEqual(native["sha256"], hashlib.sha256(b"\x00native library bytes never imported\xff").hexdigest())
        notice = dist["license_files"][0]
        self.assertEqual((self.out / notice["output_path"]).read_text(), "MIT license text\n")
        self.assertTrue(dist["source_manifest_sha256"])
        self.assertNotIn("example_demo", sys.modules)
        self.assertTrue(all(p.suffix in (".json", ".txt") for p in self.out.rglob("*") if p.is_file()))

    def test_record_tamper_is_failed_and_preserves_evidence(self):
        self.fixture()
        (self.site / "example_demo/__init__.py").write_bytes(b"tampered")
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("record_hash_mismatch", result["errors"])
        self.assertEqual(result["distributions"][0]["record"]["mismatched"], 1)

    def test_missing_hashed_file_fails_unhashed_generated_pyc_does_not(self):
        self.fixture()
        (self.site / "example_demo/libexample.so.1").unlink()
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("record_file_missing", result["errors"])
        self.assertEqual(result["distributions"][0]["record"]["missing_generated"], 1)

    def test_excluded_distribution_is_rejected_with_normalized_name(self):
        self.fixture(name="spacy_pkuseg")
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("excluded_distribution", result["errors"])
        self.assertEqual(result["excluded_present"], ["spacy-pkuseg"])

    def test_escaping_record_path_fails_without_exporting_external_content(self):
        self.fixture()
        secret = self.root / "secret.txt"
        secret.write_text("DO_NOT_EXPORT_PRIVATE_CONTENT")
        self.rows.append(["../../../../secret.txt", "", ""])
        self.write_record()
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("record_path_invalid", result["errors"])
        self.assertNotIn("DO_NOT_EXPORT_PRIVATE_CONTENT", json.dumps(result))

    def test_record_symlink_even_within_environment_fails(self):
        self.fixture()
        p = self.site / "example_demo/libexample.so.1"
        p.unlink()
        p.symlink_to(self.site / "example_demo/LICENSE.txt")
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("record_path_invalid", result["errors"])

    def test_duplicate_record_destination_fails(self):
        self.fixture()
        self.rows.append(self.rows[0])
        self.write_record()
        result = self.collect()
        self.assertIn("record_duplicate_path", result["errors"])

    def test_missing_record_fails(self):
        self.fixture()
        (self.dist / "RECORD").unlink()
        result = self.collect()
        self.assertIn("record_unavailable", result["errors"])

    def test_gpl_and_unknown_are_review_flags_not_automatic_clearance(self):
        self.fixture(license_name="GPL-3.0-or-later WITH GCC-exception-3.1")
        result = self.collect()
        dist = result["distributions"][0]
        self.assertIn("copyleft_text_requires_review", dist["review_flags"])
        self.assertFalse(dist["license_cleared"])
        self.assertEqual(result["status"], "completed")

    def test_unknown_declaration_requires_review(self):
        self.fixture(license_name="UNKNOWN")
        result = self.collect()
        self.assertIn("license_declaration_missing", result["distributions"][0]["review_flags"])

    def test_notice_failure_is_attributed_to_its_distribution(self):
        self.fixture(extra={"example_demo/NOTICE.txt": b"\x00not license text"})
        result = self.collect()
        self.assertIn("license_not_utf8_text", result["errors"])
        self.assertIn("license_not_utf8_text", result["distributions"][0]["errors"])

    def test_malformed_metadata_is_preserved_as_failed_distribution(self):
        self.fixture()
        (self.dist / "METADATA").write_text("Name: invalid/name\nVersion: 1.0\n")
        result = self.collect()
        self.assertEqual(result["summary"]["distribution_count"], 1)
        self.assertEqual(result["distributions"][0]["name"], None)
        self.assertIn("distribution_identity_invalid", result["distributions"][0]["errors"])

    def test_malformed_direct_url_is_structured_failure(self):
        self.fixture(extra={"example_demo-1.0.dist-info/direct_url.json": b"[]"})
        result = self.collect()
        self.assertIn("direct_source_invalid", result["errors"])
        self.assertIn("direct_source_invalid", result["distributions"][0]["errors"])

    def test_unrecorded_native_file_is_identified(self):
        self.fixture()
        hidden = self.site / "example_demo/unrecorded.so"
        hidden.write_bytes(b"unattributed binary")
        result = self.collect()
        self.assertEqual(result["status"], "failed")
        self.assertIn("unrecorded_native_file", result["errors"])
        self.assertEqual(result["unrecorded_native_files"][0]["sha256"], hashlib.sha256(hidden.read_bytes()).hexdigest())

    def test_direct_url_credentials_and_query_are_not_reported(self):
        direct = {"url": "https://user:TOP_SECRET@example.test/src.git?token=TOP_SECRET", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
        self.fixture(extra={"example_demo-1.0.dist-info/direct_url.json": json.dumps(direct).encode()})
        result = self.collect()
        text = (self.out / "environment.json").read_text()
        self.assertNotIn("TOP_SECRET", text)
        self.assertNotIn("user:", text)
        self.assertEqual(result["distributions"][0]["direct_source"]["commit_id"], "a" * 40)

    def test_no_dist_info_is_failure(self):
        result = self.collect()
        self.assertIn("no_distributions", result["errors"])

    def test_notice_export_and_report_are_size_bounded(self):
        self.fixture(extra={"example_demo/NOTICE.txt": b"x" * 6000})
        result = self.collect(max_output_bytes=4096)
        self.assertEqual(result["status"], "failed")
        self.assertIn("output_budget_exceeded", result["errors"])
        self.assertLessEqual(sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()), 4096)

    def test_cli_applies_reserved_output_budget(self):
        self.fixture(extra={"example_demo/NOTICE.txt": b"x" * 6000})
        result = subprocess.run([sys.executable, "-S", str(MODULE),
            "--env-root", str(self.env), "--site-packages", str(self.site),
            "--output", str(self.out), "--max-output-bytes", "4096"],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        report = json.loads((self.out / "environment.json").read_text())
        self.assertIn("output_budget_exceeded", report["errors"])
        self.assertLessEqual(sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()), 4096)


if __name__ == "__main__":
    unittest.main()

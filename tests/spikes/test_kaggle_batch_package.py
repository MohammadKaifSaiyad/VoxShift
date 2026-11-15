"""Submission boundaries for the synthetic restart experiment; no ML or network."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[2] / "scripts/spikes/kaggle_batch/package_run.py"
SPEC = importlib.util.spec_from_file_location("package_run", PATH)
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = {name: "# synthetic module\n" for name in
                        ("smoke.py", "batch_protocol.py", "run_batch.py")}

    def test_start_is_private_and_has_no_data_sources(self):
        target = self.root / "submission"
        package.prepare(target, "test-user", "start", self.sources)
        meta = json.loads((target / "kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertTrue(meta["enable_gpu"])
        for name in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources"):
            self.assertEqual(meta[name], [])
        self.assertEqual(set(p.name for p in target.iterdir()), {"run.py", "kernel-metadata.json"})
        compile((target / "run.py").read_text(), "run.py", "exec")

    def test_resume_pins_only_own_start_output_and_exact_checksum(self):
        target = self.root / "submission"
        package.prepare(target, "test-user", "resume", self.sources, "a" * 64)
        meta = json.loads((target / "kernel-metadata.json").read_text())
        self.assertEqual(meta["kernel_sources"], ["test-user/voxshift-batch-start"])
        code = (target / "run.py").read_text()
        self.assertIn("a" * 64, code)
        self.assertIn("--expected-bundle-sha256", code)
        compile(code, "run.py", "exec")

    def test_resume_without_checksum_or_invalid_owner_creates_nothing(self):
        for owner, mode, checksum in (("test-user", "resume", None),
                                      ("../owner", "start", None),
                                      ("test-user", "resume", "bad"),
                                      ("test-user", "unknown", None)):
            with self.subTest(owner=owner, mode=mode):
                target = self.root / "invalid"
                with self.assertRaises(ValueError):
                    package.prepare(target, owner, mode, self.sources, checksum)
                self.assertFalse(target.exists())

    def test_existing_submission_is_never_overwritten(self):
        target = self.root / "existing"
        target.mkdir()
        (target / "keep").write_text("keep")
        with self.assertRaises(FileExistsError):
            package.prepare(target, "test-user", "start", self.sources)
        self.assertEqual((target / "keep").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()

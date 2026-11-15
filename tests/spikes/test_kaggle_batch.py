"""Model-free contract checks for the Phase 0 checkpoint transport."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import struct
import tempfile
import unittest
import wave
import zipfile

RUNNER = Path(__file__).resolve().parents[2] / "scripts/spikes/kaggle_batch/batch_protocol.py"
spec = importlib.util.spec_from_file_location("batch_protocol", RUNNER)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "generated"
        self.output.mkdir()
        self.job = {
            "schema_version": 1, "kind": "voxshift-kaggle-batch",
            "job_id": "synthetic_1", "stage": "GENERATING_TTS",
            "source_sha256": "a" * 64,
            "model": {"source_revision": "b" * 40, "model_id": "example/synthetic",
                      "revision": "c" * 40},
            "voice": {"voice_id": "built_in", "speaker_id": "speaker_1",
                      "conditioning_sha256": "d" * 64},
            "config": {"generation": "upstream_defaults"},
            "overrides_sha256": "e" * 64,
            "items": [{"id": "line_000", "text": "Private synthetic sentence one.", "seed": 123},
                      {"id": "line_001", "text": "Private synthetic sentence two.", "seed": 456}],
        }

    def audio(self, item=None, *, rate=24000, channels=1, width=2, silent=False):
        item = item or self.job["items"][0]
        path = self.output / (item["id"] + "." + batch.item_hash(self.job, item) + ".wav")
        with wave.open(str(path), "wb") as stream:
            stream.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            stream.writeframes((b"\0" * width if silent else struct.pack("<h", 1234)[:width]) * 240)
        return path

    def checkpoint(self):
        checkpoint = batch.empty_checkpoint(self.job)
        self.audio()
        batch.add_result(self.job, checkpoint, self.output, self.job["items"][0],
                         {"generation_s": 0.2, "watermark_score": 1.0})
        return checkpoint

    def bundle(self):
        checkpoint = self.checkpoint()
        path = self.root / "checkpoint.zip"
        batch.export_checkpoint(self.job, checkpoint, self.output, path)
        return path, checkpoint

    def rewrite(self, path, mutate):
        with zipfile.ZipFile(path) as archive:
            entries = {n: archive.read(n) for n in archive.namelist()}
        mutate(entries)
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries.items():
                archive.writestr(name, data)

    def test_partial_roundtrip_preserves_completed_audio_and_can_finish(self):
        bundle, checkpoint = self.bundle()
        destination = self.root / "resumed"
        resumed = batch.import_checkpoint(self.job, bundle, destination)
        self.assertEqual(resumed, checkpoint)
        row = resumed["results"]["line_000"]
        original = (self.output / row["file"]).read_bytes()
        self.assertEqual((destination / row["file"]).read_bytes(), original)
        self.output = destination
        self.audio(self.job["items"][1])
        batch.add_result(self.job, resumed, destination, self.job["items"][1],
                         {"generation_s": 0.3, "watermark_score": 0.9})
        batch.export_checkpoint(self.job, resumed, destination, self.root / "complete.zip")
        self.assertEqual(len(resumed["results"]), 2)
        self.assertEqual((destination / row["file"]).read_bytes(), original)

    def test_hashes_are_canonical_and_cover_every_identity_input(self):
        self.assertEqual(batch.canonical_hash({"b": 2, "a": 1}), batch.canonical_hash({"a": 1, "b": 2}))
        original = batch.job_hash(self.job)
        segment = batch.item_hash(self.job, self.job["items"][0])
        changes = (
            lambda j: j["items"][0].update(text="Changed sentence"),
            lambda j: j["items"][0].update(seed=124),
            lambda j: j["voice"].update(voice_id="different"),
            lambda j: j["voice"].update(conditioning_sha256="f" * 64),
            lambda j: j["model"].update(revision="f" * 40),
            lambda j: j["model"].update(source_revision="f" * 40),
            lambda j: j["config"].update(temperature=0.5),
            lambda j: j.update(overrides_sha256="f" * 64),
        )
        bundle, _ = self.bundle()
        for index, change in enumerate(changes):
            changed = copy.deepcopy(self.job)
            change(changed)
            with self.subTest(index=index):
                self.assertNotEqual(batch.job_hash(changed), original)
                self.assertNotEqual(batch.item_hash(changed, changed["items"][0]), segment)
                with self.assertRaises(batch.BatchError):
                    batch.import_checkpoint(changed, bundle, self.root / ("bad" + str(index)))

    def test_different_job_or_source_cannot_reuse_checkpoint(self):
        bundle, _ = self.bundle()
        for field, value in (("job_id", "another_job"), ("source_sha256", "f" * 64)):
            changed = copy.deepcopy(self.job)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(batch.BatchError):
                batch.import_checkpoint(changed, bundle, self.root / "other")

    def test_corrupt_audio_is_rejected_before_destination_exists(self):
        bundle, checkpoint = self.bundle()
        name = checkpoint["results"]["line_000"]["file"]
        self.rewrite(bundle, lambda entries: entries.update({name: b"corrupt"}))
        destination = self.root / "not_created"
        with self.assertRaises(batch.BatchError):
            batch.import_checkpoint(self.job, bundle, destination)
        self.assertFalse(destination.exists())

    def test_checkpoint_schema_and_reported_duration_are_verified(self):
        for field, value in (("audio_s", 123.0), ("item_hash", "0" * 64),
                             ("generation_s", 0), ("bytes", 1), ("watermark_score", float("inf"))):
            bundle, _ = self.bundle()
            def change(entries):
                checkpoint = json.loads(entries["checkpoint.json"])
                checkpoint["results"]["line_000"][field] = value
                entries["checkpoint.json"] = json.dumps(checkpoint).encode()
            self.rewrite(bundle, change)
            with self.subTest(field=field), self.assertRaises(batch.BatchError):
                batch.import_checkpoint(self.job, bundle, self.root / "bad")

    def test_foreign_fields_and_dialogue_are_not_exported(self):
        bundle, checkpoint = self.bundle()
        with zipfile.ZipFile(bundle) as archive:
            content = archive.read("checkpoint.json").decode()
            self.assertNotIn("Private synthetic", content)
            self.assertEqual(len(archive.namelist()), 2)
        checkpoint["results"]["line_000"]["text"] = "secret"
        with self.assertRaises(batch.BatchError):
            batch.export_checkpoint(self.job, checkpoint, self.output, self.root / "leak.zip")
        self.assertFalse((self.root / "leak.zip").exists())

    def test_bundle_rejects_extra_missing_duplicate_and_unsafe_entries(self):
        for name in ("../outside", "/absolute", "folder/file", "back\\slash", "private.txt", "checkpoint.json"):
            bundle, _ = self.bundle()
            with zipfile.ZipFile(bundle, "a") as archive:
                # zipfile warns for duplicate names; the importer must refuse them.
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(name, b"extra")
            with self.subTest(name=name), self.assertRaises(batch.BatchError):
                batch.import_checkpoint(self.job, bundle, self.root / "bad")
        bundle, checkpoint = self.bundle()
        self.rewrite(bundle, lambda entries: entries.pop(checkpoint["results"]["line_000"]["file"]))
        with self.assertRaises(batch.BatchError):
            batch.import_checkpoint(self.job, bundle, self.root / "missing")

    def test_symlink_zip_entry_is_rejected(self):
        bundle, checkpoint = self.bundle()
        with zipfile.ZipFile(bundle) as archive:
            entries = {n: archive.read(n) for n in archive.namelist()}
        name = checkpoint["results"]["line_000"]["file"]
        with zipfile.ZipFile(bundle, "w") as archive:
            for key, data in entries.items():
                info = zipfile.ZipInfo(key)
                if key == name:
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, data)
        with self.assertRaises(batch.BatchError):
            batch.import_checkpoint(self.job, bundle, self.root / "bad")

    def test_existing_destination_is_preserved(self):
        bundle, _ = self.bundle()
        destination = self.root / "existing"
        destination.mkdir()
        (destination / "keep").write_bytes(b"preserve")
        with self.assertRaises(batch.BatchError):
            batch.import_checkpoint(self.job, bundle, destination)
        self.assertEqual((destination / "keep").read_bytes(), b"preserve")
        self.assertEqual(len(list(destination.iterdir())), 1)

    def test_empty_destination_is_supported(self):
        bundle, checkpoint = self.bundle()
        destination = self.root / "empty"
        destination.mkdir()
        self.assertEqual(batch.import_checkpoint(self.job, bundle, destination), checkpoint)

    def test_bad_audio_format_silence_and_metrics_rejected(self):
        for options in ({"rate": 16000}, {"channels": 2}, {"width": 1}, {"silent": True}):
            self.audio(**options)
            with self.subTest(options=options), self.assertRaises(batch.BatchError):
                batch.add_result(self.job, batch.empty_checkpoint(self.job), self.output,
                                 self.job["items"][0], {"generation_s": 1.0, "watermark_score": 1.0})
        self.audio()
        for metrics in ({"generation_s": 0, "watermark_score": 1},
                        {"generation_s": 1, "watermark_score": float("nan")},
                        {"generation_s": True, "watermark_score": 1}):
            with self.subTest(metrics=metrics), self.assertRaises(batch.BatchError):
                batch.add_result(self.job, batch.empty_checkpoint(self.job), self.output,
                                 self.job["items"][0], metrics)

    def test_completed_result_cannot_be_replaced(self):
        checkpoint = self.checkpoint()
        before = copy.deepcopy(checkpoint)
        with self.assertRaises(batch.BatchError):
            batch.add_result(self.job, checkpoint, self.output, self.job["items"][0],
                             {"generation_s": 2.0, "watermark_score": 0.1})
        self.assertEqual(checkpoint, before)

    def test_job_schema_refuses_unsafe_ids_duplicates_nonfinite_and_unknown_keys(self):
        changes = (
            lambda j: j["items"][0].update(id="../outside"),
            lambda j: j["items"][1].update(id="line_000"),
            lambda j: j["items"][0].update(seed=True),
            lambda j: j["config"].update(temperature=float("nan")),
            lambda j: j.update(schema_version=2),
            lambda j: j.update(unexpected="secret"),
            lambda j: j["voice"].update(conditioning_sha256="wrong"),
        )
        for index, change in enumerate(changes):
            changed = copy.deepcopy(self.job)
            change(changed)
            with self.subTest(index=index), self.assertRaises(batch.BatchError):
                batch.validate_job(changed)

    def test_truncated_wave_is_rejected_even_with_matching_manifest_hash(self):
        bundle, checkpoint = self.bundle()
        name = checkpoint["results"]["line_000"]["file"]
        def truncate(entries):
            entries[name] = entries[name][:-4]
            manifest = json.loads(entries["checkpoint.json"])
            row = manifest["results"]["line_000"]
            row["bytes"] = len(entries[name])
            row["sha256"] = hashlib.sha256(entries[name]).hexdigest()
            entries["checkpoint.json"] = json.dumps(manifest).encode()
        self.rewrite(bundle, truncate)
        with self.assertRaises(batch.BatchError):
            batch.import_checkpoint(self.job, bundle, self.root / "bad")


if __name__ == "__main__":
    unittest.main()

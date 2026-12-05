import json
from pathlib import Path

import pytest
from dubber.checkpoints import ItemCheckpoint
from dubber.stages import Stage
from dubber.storage import JobPaths, publish


def test_paths_follow_spec_layout(tmp_path: Path) -> None:
    p = JobPaths(tmp_path, "j1")
    root = tmp_path / "jobs" / "j1"
    assert p.root == root
    assert p.source_dir == root / "source"
    assert p.audio_dir == root / "audio"
    assert p.output_dir == root / "output"
    assert p.runs_dir == root / "runs"
    assert p.batches_dir == root / "batches"
    assert p.manifest_path == root / "manifest.json"
    assert p.attempt_dir(Stage.INGESTING, 2) == root / "runs/INGESTING/2"
    assert p.tmp_dir(Stage.INGESTING, 2) == root / "runs/INGESTING/2/tmp"


def test_publish_moves_and_creates_parent(tmp_path: Path) -> None:
    src = tmp_path / "a.tmp"
    src.write_text("x")
    dest = tmp_path / "d" / "a.wav"
    publish(src, dest)
    assert dest.read_text() == "x"
    assert not src.exists()


def test_publish_refuses_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "a.tmp"
    src.write_text("new")
    dest = tmp_path / "a.wav"
    dest.write_text("old")
    with pytest.raises(FileExistsError):
        publish(src, dest)
    assert dest.read_text() == "old"
    assert src.read_text() == "new"


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    cp = ItemCheckpoint(tmp_path / "run")
    cp.record("s1", {"ok": True})
    cp.record("s2", {"n": 2})
    assert cp.completed() == {"s1": {"ok": True}, "s2": {"n": 2}}


def test_checkpoint_ignores_truncated_last_line(tmp_path: Path) -> None:
    cp = ItemCheckpoint(tmp_path)
    cp.record("s1", {"ok": True})
    with (tmp_path / "items.ndjson").open("a") as f:
        f.write(json.dumps({"item_id": "s2", "payload": {}})[:10])
    assert cp.completed() == {"s1": {"ok": True}}
    assert ItemCheckpoint(tmp_path / "none").completed() == {}

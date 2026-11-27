"""Per-item checkpoints so a retried stage skips finished work."""

import json
import os
from pathlib import Path


class ItemCheckpoint:
    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / "items.ndjson"

    def record(self, item_id: str, payload: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"item_id": item_id, "payload": payload}, sort_keys=True)
        with self.path.open("ab+") as f:
            prefix = b""
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    prefix = b"\n"  # fence off a truncated previous line
            f.write(prefix + line.encode("utf-8") + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def completed(self) -> dict[str, dict[str, object]]:
        done: dict[str, dict[str, object]] = {}
        if not self.path.exists():
            return done
        for raw in self.path.read_bytes().split(b"\n"):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                done[rec["item_id"]] = rec["payload"]
            except (ValueError, KeyError, TypeError):
                continue  # truncated or corrupt line
        return done

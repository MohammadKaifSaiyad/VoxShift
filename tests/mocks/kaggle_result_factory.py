"""Tiny result factory for fake-Kaggle tests: lists the dataset's WAV names in result.zip."""

import zipfile
from pathlib import Path


def factory(dataset_dir: Path, out_zip: Path) -> None:
    with zipfile.ZipFile(out_zip, "w") as z:
        z.writestr("seen.txt", ",".join(sorted(p.name for p in dataset_dir.glob("*.wav"))))

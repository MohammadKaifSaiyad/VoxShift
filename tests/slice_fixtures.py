"""Builds a valid slice result.zip from a batch dataset, without ML (the fake Kaggle's result factory).

Uses the real `slice_core.write_result`, so the fake and the real runner share one result writer.
Self-contained on purpose: the fake Kaggle runs this in a subprocess where only the repo root is on
sys.path, so it adds providers/kaggle_slice itself and shells out to `ffmpeg` on PATH. `make_batch`
(for tests) imports the Mac package lazily for the same reason.
"""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dubber.config import Settings
    from sqlalchemy.orm import Session, sessionmaker

_PROVIDER = Path(__file__).resolve().parents[1] / "providers" / "kaggle_slice"
if str(_PROVIDER) not in sys.path:
    sys.path.insert(0, str(_PROVIDER))

import slice_core  # noqa: E402

SECRET_SENTENCES = ("Bu cümle asla loglanmamalı.", "This sentence must never be logged.")

DEFAULT_SEGMENTS: list[tuple[float, float, str, str]] = [
    (0.0, 2.0, "Merhaba arkadaşlar, hoş geldiniz.", "Hello friends, welcome."),
    (2.5, 5.0, "Bugün size güzel bir hikaye anlatacağım.", "Today I will tell you a nice story."),
    (5.5, 8.0, "Hadi başlayalım.", "Let us begin."),
]


def _sine(path: Path, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"sine=frequency=220:sample_rate=24000:duration={seconds}",
            "-ac", "1", "-c:a", "pcm_s16le", str(path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )  # fmt: skip


def make_slice_result(
    dataset_dir: Path,
    out_zip: Path,
    *,
    segments: list[tuple[float, float, str, str]] | None = None,
    tts_dur: float | None = None,
    report: dict[str, object] | None = None,
) -> Path:
    out_zip = Path(out_zip)
    with tempfile.TemporaryDirectory(prefix="voxshift-slice-") as tmp:
        work = Path(tmp)
        request, _wav = slice_core.verify_inputs(Path(dataset_dir), work / "in")
        segs: list[slice_core.Seg] = []
        for i, (start, end, tr, en) in enumerate(segments if segments is not None else DEFAULT_SEGMENTS):
            dur = tts_dur if tts_dur is not None else (end - start) * 0.9
            wav = work / f"tts_{i:06d}.wav"
            _sine(wav, dur)
            segs.append(
                slice_core.Seg(
                    idx=i,
                    start=start,
                    end=end,
                    text=tr,
                    no_speech_prob=0.01,
                    avg_logprob=-0.2,
                    compression_ratio=1.1,
                    tgt=en,
                    tts_file=str(wav),
                    gen_dur=dur,
                )
            )
        full = {"runner": "fixture", "models": {"asr": "fixture", "mt": "fixture", "tts": "fixture"}}
        slice_core.write_result(work, request, segs, {**full, **(report or {})}, out_zip)
    return out_zip


# More `FAKE_KAGGLE_RESULT_FACTORY` targets (the fake calls factory(dataset_dir, out_zip)).


def make_secret_result(dataset_dir: Path, out_zip: Path) -> Path:
    """One dubbed segment whose source and target are SECRET_SENTENCES (no-text-in-logs tests)."""
    return make_slice_result(dataset_dir, out_zip, segments=[(0.0, 2.0, *SECRET_SENTENCES)])


def make_timed_result(dataset_dir: Path, out_zip: Path) -> Path:
    """The default result with the runner's own session time in report.json (S6)."""
    return make_slice_result(dataset_dir, out_zip, report={"runner_elapsed_s": 123.5})


def make_empty_result(dataset_dir: Path, out_zip: Path) -> Path:
    """Music only: the transcriber found no segment at all."""
    return make_slice_result(dataset_dir, out_zip, segments=[])


def make_unvoiced_result(dataset_dir: Path, out_zip: Path) -> Path:
    """Every segment was filtered remotely, so nothing was translated or synthesized."""
    out_zip = Path(out_zip)
    with tempfile.TemporaryDirectory(prefix="voxshift-slice-") as tmp:
        work = Path(tmp)
        request, _wav = slice_core.verify_inputs(Path(dataset_dir), work / "in")
        common = {"no_speech_prob": 0.5, "avg_logprob": -1.2, "compression_ratio": 1.0}
        segs = [
            slice_core.Seg(
                idx=0, start=0.0, end=1.5, text="Altyazı M.K.", skip_reason="hallucination", **common
            ),
            slice_core.Seg(
                idx=1, start=2.0, end=2.4, text="Evet.", flags=["x"], skip_reason="too_short", **common
            ),
        ]
        report = {"runner": "fixture", "models": {"asr": "fixture", "mt": "fixture", "tts": "fixture"}}
        slice_core.write_result(work, request, segs, report, out_zip)
    return out_zip


def make_batch(db: "sessionmaker[Session]", settings: "Settings", tmp_path: Path) -> tuple[Path, str]:
    """A RUNNING job with a 2 s source_16k_mono artifact, exported as a batch; returns (batch dir, job id)."""
    from dubber.batch import export_batch
    from dubber.db.models import Artifact, Job, JobStatus, StageRun, StageRunStatus
    from dubber.stages import Stage
    from dubber.storage import JobPaths

    wav = tmp_path / "src.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         "sine=frequency=300:sample_rate=16000:duration=2", "-ac", "1", str(wav)],
        check=True,
        timeout=60,
    )  # fmt: skip
    data = wav.read_bytes()
    with db() as s:
        job = Job(
            status=JobStatus.RUNNING.value,
            source_type="upload",
            original_filename="a.mp4",
            source_language="tr",
            target_language="en",
            idempotency_key="k1",
            config_snapshot={},
        )
        s.add(job)
        s.flush()
        run = StageRun(
            job_id=job.id,
            stage=Stage.EXTRACTING_AUDIO.value,
            attempt=1,
            status=StageRunStatus.SUCCEEDED.value,
            input_hash="0" * 64,
        )
        s.add(run)
        s.flush()
        root = JobPaths(settings.data_dir, job.id).root
        (root / "audio").mkdir(parents=True, exist_ok=True)
        (root / "audio" / "source_16k_mono.wav").write_bytes(data)
        s.add(
            Artifact(
                job_id=job.id,
                stage_run_id=run.id,
                kind="audio",
                name="source_16k_mono",
                path="audio/source_16k_mono.wav",
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
            )
        )
        s.commit()
        job_id = job.id
    batch = export_batch(db, settings, job_id, Stage.TRANSCRIBING, ["source_16k_mono"])
    return JobPaths(settings.data_dir, job_id).batches_dir / batch.batch_id, job_id


def make_odd_skip_result(dataset_dir: Path, out_zip: Path) -> Path:
    """Two filtered segments, one with a skip reason the Mac does not know (S21: kept as tts_failed)."""
    out_zip = Path(out_zip)
    with tempfile.TemporaryDirectory(prefix="voxshift-slice-") as tmp:
        work = Path(tmp)
        request, _wav = slice_core.verify_inputs(Path(dataset_dir), work / "in")
        common = {"no_speech_prob": 0.5, "avg_logprob": -1.2, "compression_ratio": 1.0}
        segs = [
            slice_core.Seg(idx=0, start=0.0, end=1.5, text="Müzik.", skip_reason="music_detected", **common),
            slice_core.Seg(idx=1, start=2.0, end=2.4, text="Evet.", skip_reason="too_short", **common),
        ]
        report = {"runner": "fixture", "models": {"asr": "fixture", "mt": "fixture", "tts": "fixture"}}
        slice_core.write_result(work, request, segs, report, out_zip)
    return out_zip

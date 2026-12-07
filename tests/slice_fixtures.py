"""Builds a valid slice result.zip from a batch dataset, without ML (the fake Kaggle's result factory).

Uses the real `slice_core.write_result`, so the fake and the real runner share one result writer.
Self-contained on purpose: the fake Kaggle runs this in a subprocess where only the repo root is on
sys.path, so it adds providers/kaggle_slice itself and shells out to `ffmpeg` on PATH.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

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
        report = {"runner": "fixture", "models": {"asr": "fixture", "mt": "fixture", "tts": "fixture"}}
        slice_core.write_result(work, request, segs, report, out_zip)
    return out_zip

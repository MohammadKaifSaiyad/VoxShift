"""MIXING_AUDIO: duck envelope, gain matching and the chunked two-pass mix (Review Focus 4, 5)."""

import math
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from dubber import hashing
from dubber.audio_np import open_wav_memmap, wav_data, wav_frames
from dubber.config import Settings
from dubber.db.models import Artifact, DubStatus, Job, JobStatus, Metric, Segment
from dubber.engine.base import StageContext, StageImpl
from dubber.engine.runner import run_job
from dubber.stages import Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.mix import MixStage, duck_envelope, duck_envelope_chunk
from dubber.storage import JobPaths
from ingest_helpers import artifact_path, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video

SR = 48000
MIX = Stage.MIXING_AUDIO


def _db(x: float) -> float:
    return 10 ** (x / 20)


def _rms_db(x: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) + 1e-12)


def test_envelope_levels() -> None:
    n = 4 * SR
    env = duck_envelope(n, SR, [(1.0, 3.0)], -14.0, 0.05)
    assert env.shape == (n,)
    assert 20 * math.log10(env[2 * SR]) == pytest.approx(-14.0, abs=0.1)
    assert np.all(env[: SR - 1] == 1.0)
    assert np.all(env[3 * SR + 1 :] == 1.0)
    ramp = env[SR : SR + int(0.05 * SR) + 1]
    assert np.all(np.diff(ramp) <= 0)
    assert ramp[0] == pytest.approx(1.0)
    assert ramp[-1] == pytest.approx(_db(-14.0), rel=1e-5)
    assert env[SR + int(0.05 * SR) + 5] == pytest.approx(_db(-14.0), rel=1e-5)  # flat after the ramp
    up = env[3 * SR - int(0.05 * SR) : 3 * SR + 1]
    assert np.all(np.diff(up) >= 0)


def test_short_span_gets_shorter_ramps() -> None:
    env = duck_envelope(SR, SR, [(0.5, 0.58)], -14.0, 0.05)  # 80 ms span, two 40 ms ramps
    assert env.min() == pytest.approx(_db(-14.0), rel=1e-3)
    assert env[: int(0.5 * SR) - 1].min() == 1.0


def test_envelope_chunk_equals_full() -> None:
    spans = [(0.2, 0.9), (1.5, 1.52), (2.0, 3.4)]
    n = 4 * SR + 123
    full = duck_envelope(n, SR, spans, -14.0, 0.05)
    for chunk in (1000, 7777, SR):
        parts = [
            duck_envelope_chunk(c0, min(chunk, n - c0), SR, spans, -14.0, 0.05) for c0 in range(0, n, chunk)
        ]
        assert np.abs(np.concatenate(parts) - full).max() <= 1e-7


def test_wav_data_on_ffmpeg_file(tmp_path: Path) -> None:
    path = tmp_path / "ff.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=0.5", "-ac", "2", "-c:a", "pcm_f32le",
         "-metadata", "title=x", str(path)],
        check=True,
    )  # fmt: skip
    off, frames, ch, sr, tag = wav_data(path)
    assert (frames, ch, sr, tag) == (24000, 2, SR, 3)
    assert off > 44  # FFmpeg adds a LIST chunk
    data = np.memmap(path, dtype="<f4", mode="r", offset=off, shape=(frames, ch))
    assert 0.05 < np.abs(data).max() < 0.2  # FFmpeg's sine amplitude is 1/8
    assert wav_frames(path)[0] == frames


def test_wav_data_extensible(tmp_path: Path) -> None:
    path = tmp_path / "ext.wav"
    guid = struct.pack("<H", 3) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 2, SR, SR * 8, 8, 32, 22, 32, 3) + guid
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", 16) + bytes(16)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body)
    off, frames, ch, sr, tag = wav_data(path)
    assert (off, frames, ch, sr, tag) == (12 + 8 + 40 + 8, 2, 2, SR, 3)


def _write(path: Path, data: np.ndarray) -> str:
    ch = 1 if data.ndim == 1 else data.shape[1]
    mm = open_wav_memmap(path, data.shape[0], ch, SR)
    mm[:] = data
    mm.flush()
    del mm
    return hashing.sha256_file(path)


def _make_job(
    db: sessionmaker[Session],
    settings: Settings,
    tmp_path: Path,
    source: np.ndarray,
    dialogue: np.ndarray,
    segs: list[tuple[float, float, float]],
) -> str:
    """A job whose source_48k and dialogue artifacts hold the given samples, with SYNTHESIZED segments."""
    job_id = upload_job(db, settings, make_video(tmp_path / "in.mp4", seconds=2.0))
    stages: dict[Stage, StageImpl] = {
        Stage.INGESTING: IngestStage(),
        Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
    }
    pipe = (Stage.INGESTING, Stage.EXTRACTING_AUDIO)
    assert (
        run_job(db, job_id, settings, worker_id="w1", stages=stages, pipeline=pipe, sleep=lambda _s: None)
        == JobStatus.COMPLETED
    )
    paths = JobPaths(settings.data_dir, job_id)
    dlg_rel = "mix/dialogue.test.wav"
    dlg_sha = _write(paths.root / dlg_rel, dialogue)
    with db() as s:
        src = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == "source_48k"))
        assert src is not None
        src.sha256 = _write(paths.root / src.path, source)
        s.add(Artifact(job_id=job_id, kind="mix", name="dialogue", path=dlg_rel, sha256=dlg_sha,
                       size=(paths.root / dlg_rel).stat().st_size))  # fmt: skip
        for i, (start, end, clip) in enumerate(segs):
            s.add(
                Segment(
                    job_id=job_id,
                    idx=i,
                    src_start=start,
                    src_end=end,
                    dub_status=DubStatus.SYNTHESIZED.value,
                    tts_path=f"tts/s{i}.wav",
                    gen_dur=clip,
                )
            )
        job = s.get(Job, job_id)
        assert job is not None
        job.status = JobStatus.QUEUED.value
        s.commit()
    return job_id


def _mix(db: sessionmaker[Session], settings: Settings, job_id: str) -> JobStatus:
    return run_job(
        db, job_id, settings, worker_id="w1", stages={MIX: MixStage()}, pipeline=(MIX,), sleep=lambda _s: None
    )


def _mixed(db: sessionmaker[Session], settings: Settings, job_id: str) -> np.ndarray:
    path = artifact_path(db, settings, job_id, "mixed")
    off, frames, ch, sr, _tag = wav_data(path)
    assert (ch, sr) == (2, SR)
    return np.array(np.memmap(path, dtype="<f4", mode="r", offset=off, shape=(frames, ch)))


def _tone(seconds: float, amp: float, freq: float = 440.0) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _metric(db: sessionmaker[Session], job_id: str, name: str) -> float:
    with db() as s:
        m = s.scalar(select(Metric).where(Metric.job_id == job_id, Metric.name == name))
        assert m is not None
        return float(m.value)


def test_mix_ducks_only_under_spans(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    n = 6 * SR
    source = _tone(6.0, 0.3)
    job_id = _make_job(db, settings, tmp_path, source, np.zeros(n, dtype=np.float32), [(2.0, 4.0, 2.0)])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    mixed = _mixed(db, settings, job_id)
    assert mixed.shape == (n, 2)
    inside = slice(int(2.2 * SR), int(3.8 * SR))
    assert _rms_db(mixed[inside]) - _rms_db(source[inside]) == pytest.approx(-14.0, abs=0.5)
    outside = np.r_[0 : int(1.9 * SR), int(4.1 * SR) : n]
    assert np.array_equal(mixed[outside], source[outside])
    assert _metric(db, job_id, "dub_gain_db") == 0.0  # silent dialogue
    with db() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == "mixed"))
        assert art is not None
        assert art.kind == "mix"
        assert art.path.startswith("mix/mixed.")
        assert wav_frames(JobPaths(settings.data_dir, job_id).root / art.path) == (n, 2, SR)


def test_gain_clamped(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    n = 4 * SR
    source = _tone(4.0, 0.1 * math.sqrt(2))  # -20 dBFS RMS
    dlg = _tone(4.0, 0.001 * math.sqrt(2))[:, 0].copy()  # -60 dBFS RMS
    job_id = _make_job(db, settings, tmp_path, source, dlg, [(1.0, 3.0, 2.0)])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    assert _metric(db, job_id, "dub_gain_db") == pytest.approx(12.0)
    mixed = _mixed(db, settings, job_id)
    mid = int(2.0 * SR)
    expect = source[mid, 0] * _db(-14.0) + dlg[mid] * _db(12.0)
    assert mixed[mid, 0] == pytest.approx(expect, abs=1e-6)
    assert mixed.shape[0] == n


def test_gain_matches_within_clamp(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    source = _tone(4.0, 0.2)
    dlg = _tone(4.0, 0.1, 330.0)[:, 0].copy()
    job_id = _make_job(db, settings, tmp_path, source, dlg, [(1.0, 3.0, 2.0)])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    assert _metric(db, job_id, "dub_gain_db") == pytest.approx(6.0206, abs=0.01)


def test_chunked_equals_unchunked(settings: Settings, tmp_path: Path) -> None:
    from dubber.db.session import open_db

    rng = np.random.default_rng(1)
    source = (rng.standard_normal((5 * SR, 2)) * 0.1).astype(np.float32)
    dlg = (rng.standard_normal(5 * SR) * 0.05).astype(np.float32)
    segs = [(0.3, 1.2, 0.9), (1.25, 2.0, 0.7), (3.0, 3.01, 0.01), (3.5, 4.8, 1.2)]
    outs = []
    for chunk_s, sub in ((0.37, "a"), (60.0, "b")):
        cfg = settings.model_copy(update={"slice_chunk_s": chunk_s, "data_dir": tmp_path / sub / "data"})
        db = open_db(cfg)
        job_id = _make_job(db, cfg, tmp_path / sub, source, dlg, segs)
        assert _mix(db, cfg, job_id) == JobStatus.COMPLETED
        outs.append(_mixed(db, cfg, job_id))
    assert np.abs(outs[0] - source).max() > 0.01
    assert np.array_equal(outs[0], outs[1])


def test_no_spans_is_original(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    source = _tone(3.0, 0.2)
    job_id = _make_job(db, settings, tmp_path, source, np.zeros(3 * SR, dtype=np.float32), [])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    assert np.array_equal(_mixed(db, settings, job_id), source)
    assert _metric(db, job_id, "dub_gain_db") == 0.0


def test_unplaced_clip_does_not_duck(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    source = _tone(3.0, 0.2)
    job_id = _make_job(db, settings, tmp_path, source, np.zeros(3 * SR, dtype=np.float32), [(1.0, 2.0, 0.0)])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    assert np.array_equal(_mixed(db, settings, job_id), source)


def test_nearby_spans_merge_and_span_covers_long_clip() -> None:
    from dubber.stages_impl.mix import merge_spans

    assert merge_spans([(1.0, 2.0), (2.05, 3.0), (3.5, 4.0)], 0.05) == [(1.0, 3.0), (3.5, 4.0)]
    assert merge_spans([(1.0, 2.0), (2.1, 3.0)], 0.05) == [(1.0, 2.0), (2.1, 3.0)]  # gap == 2 x ramp: kept
    assert merge_spans([], 0.05) == []


def test_length_mismatch_uses_source_length(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    source = _tone(3.0, 0.2)
    dlg = (np.ones(2 * SR) * 0.05).astype(np.float32)  # shorter than the source
    job_id = _make_job(db, settings, tmp_path, source, dlg, [(0.5, 1.5, 1.0)])
    assert _mix(db, settings, job_id) == JobStatus.COMPLETED
    mixed = _mixed(db, settings, job_id)
    assert mixed.shape[0] == 3 * SR
    assert np.array_equal(mixed[2 * SR + 10 :], source[2 * SR + 10 :])


def test_estimate_and_config_keys(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    assert MixStage.config_keys == ("slice_duck_db", "slice_ramp_s", "slice_dub_gain_clamp_db")
    job_id = _make_job(db, settings, tmp_path, _tone(3.0, 0.2), np.zeros(3 * SR, dtype=np.float32), [])
    estimates: list[int] = []

    class Spy(MixStage):
        def estimate_bytes(self, ctx: StageContext) -> int:
            estimates.append(super().estimate_bytes(ctx))
            return estimates[-1]

    stages: dict[Stage, StageImpl] = {MIX: Spy()}
    assert (
        run_job(db, job_id, settings, worker_id="w1", stages=stages, pipeline=(MIX,), sleep=lambda _s: None)
        == JobStatus.COMPLETED
    )
    assert estimates == [3 * SR * 8 + 64 * 1024 * 1024]

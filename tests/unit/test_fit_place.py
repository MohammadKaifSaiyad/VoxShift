"""FIT_AND_PLACE: pure fit planning plus the chunked numpy timeline (Review Focus 4, 5)."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from dubber import hashing
from dubber.audio_np import open_wav_memmap, read_wav_f32, wav_frames
from dubber.config import Settings
from dubber.db.models import Artifact, DubStatus, Job, JobStatus, Metric, Segment
from dubber.db.session import open_db
from dubber.engine.base import StageContext, StageImpl, StageOutput
from dubber.engine.runner import run_job
from dubber.stages import Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.fit_place import FitPlaceStage, plan_fit
from dubber.stages_impl.ingest import IngestStage
from dubber.storage import JobPaths
from ingest_helpers import artifact_path, upload_job
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from media import make_video

FIT = Stage.FIT_AND_PLACE
PIPE = (Stage.INGESTING, Stage.EXTRACTING_AUDIO, FIT)
SR = 48000


def _stages() -> dict[Stage, StageImpl]:
    return {
        Stage.INGESTING: IngestStage(),
        Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
        FIT: FitPlaceStage(),
    }


def test_plan_fit_cases(settings: Settings) -> None:
    far = 1000.0
    # clip 2.0 s into a 3.0 s slot
    p = plan_fit([(0, 0.0, 3.0, 2.0), (1, 3.0, 6.0, 1.0)], 10.0, settings)
    assert (p[0].tempo, p[0].truncated, p[0].out_dur) == (1.0, False, 2.0)
    # clip 3.5 s, span 3.0 s, next far away: available 3.75 s
    p = plan_fit([(0, 0.0, 3.0, 3.5), (1, far, far + 1, 1.0)], far + 5, settings)
    assert (p[0].tempo, p[0].truncated, p[0].out_dur) == (1.0, False, 3.5)
    # clip 4.5 s, span 3.0 s, next start +3.0 s: tempo 1.25, out 3.6 s, truncated to 3.0 s
    p = plan_fit([(0, 0.0, 3.0, 4.5), (1, 3.0, 6.0, 1.0)], 10.0, settings)
    assert p[0].tempo == pytest.approx(1.25)
    assert p[0].truncated
    assert p[0].out_dur == pytest.approx(3.0)
    # short span 0.8 s, clip 1.1 s, next start +0.8 s: cap 1.5, tempo 1.375, out 0.8 s
    p = plan_fit([(0, 0.0, 0.8, 1.1), (1, 0.8, 2.0, 0.5)], 10.0, settings)
    assert p[0].tempo == pytest.approx(1.375)
    assert not p[0].truncated
    assert p[0].out_dur == pytest.approx(0.8)
    # the last segment is bounded by the audio length
    p = plan_fit([(0, 9.0, 9.5, 0.4)], 9.6, settings)
    assert p[0].start == 9.0
    assert p[0].tempo == 1.0


def _tone(path: Path, seconds: float, freq: int = 440) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
         f"sine=frequency={freq}:sample_rate=24000:duration={seconds}", "-ac", "1", "-c:a", "pcm_s16le",
         str(path)],
        check=True,
    )  # fmt: skip
    return path


def _make_job(
    db: sessionmaker[Session],
    settings: Settings,
    tmp_path: Path,
    segs: list[tuple[float, float, float]],
    *,
    seconds: float = 6.0,
    status: str = DubStatus.SYNTHESIZED.value,
) -> str:
    """A job with a real source_48k and one sine tts clip per (start, end, clip_dur)."""
    job_id = upload_job(db, settings, make_video(tmp_path / "in.mp4", seconds=seconds))
    assert (
        run_job(
            db, job_id, settings, worker_id="w1", stages=_stages(), pipeline=PIPE[:2], sleep=lambda _s: None
        )
        == JobStatus.COMPLETED
    )
    paths = JobPaths(settings.data_dir, job_id)
    with db() as s:
        for i, (start, end, clip) in enumerate(segs):
            rel = f"tts/segment_{i:06d}.abc.wav"
            f = _tone(paths.root / rel, clip)
            s.add(Artifact(job_id=job_id, kind="tts_segment", name=f"tts_{i:06d}", path=rel,
                           sha256=hashing.sha256_file(f), size=f.stat().st_size))  # fmt: skip
            s.add(Segment(job_id=job_id, idx=i, src_start=start, src_end=end, dub_status=status,
                          tts_path=rel, gen_dur=clip))  # fmt: skip
        job = s.get(Job, job_id)
        assert job is not None
        job.status = JobStatus.QUEUED.value  # the setup run completed; queue it for the FIT run
        s.commit()
    return job_id


def _fit(db: sessionmaker[Session], settings: Settings, job_id: str) -> JobStatus:
    return run_job(
        db, job_id, settings, worker_id="w1", stages=_stages(), pipeline=PIPE, sleep=lambda _s: None
    )


def _dialogue(db: sessionmaker[Session], settings: Settings, job_id: str) -> np.ndarray:
    return read_wav_f32(artifact_path(db, settings, job_id, "dialogue"), SR, settings)


def test_dialogue_length_equals_source(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    job_id = _make_job(db, settings, tmp_path, [(1.0, 3.0, 1.5)])
    assert _fit(db, settings, job_id) == JobStatus.COMPLETED
    src = artifact_path(db, settings, job_id, "source_48k")
    out = artifact_path(db, settings, job_id, "dialogue")
    assert wav_frames(out) == (wav_frames(src)[0], 1, SR)
    with db() as s:
        art = s.scalar(select(Artifact).where(Artifact.job_id == job_id, Artifact.name == "dialogue"))
        assert art is not None
        assert art.kind == "mix"
        assert art.path.startswith("mix/dialogue.")


def test_clip_lands_at_start(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    job_id = _make_job(db, settings, tmp_path, [(2.0, 4.0, 1.0)])
    assert _fit(db, settings, job_id) == JobStatus.COMPLETED
    data = _dialogue(db, settings, job_id)
    onset = int(np.argmax(np.abs(data) > 0.05)) / SR
    assert abs(onset - 2.0) < 0.010
    assert np.abs(data[: int(1.9 * SR)]).max() == 0.0
    assert np.abs(data[int(3.2 * SR) :]).max() == 0.0


def test_truncated_and_sped_up_reports(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    # 2.0 s span, next line starts at +2.0 s; clip 4.0 s: tempo 1.25 then truncated to 2.0 s
    job_id = _make_job(db, settings, tmp_path, [(0.5, 2.5, 4.0), (2.5, 4.5, 1.0)])
    assert _fit(db, settings, job_id) == JobStatus.COMPLETED
    with db() as s:
        metrics = {m.name: m.value for m in s.scalars(select(Metric).where(Metric.job_id == job_id))}
        job = s.get(Job, job_id)
        assert job is not None
        assert metrics["fit_placed"] == 2
        assert metrics["fit_tempo_gt_1_10"] == 1
        assert metrics["fit_truncated"] == 1
        assert "1 lines sped up, 1 truncated" in job.warnings
    data = _dialogue(db, settings, job_id)
    # the truncated clip ends inside its slot, fade leaves silence before the next line begins
    assert np.abs(data[int(2.55 * SR) : int(2.6 * SR)]).max() > 0.05  # next line's onset


def test_chunked_equals_unchunked(settings: Settings, tmp_path: Path) -> None:
    segs = [(0.3, 1.8, 1.5), (1.9, 3.0, 1.6), (3.2, 4.0, 1.2), (4.2, 5.8, 1.0)]
    outs = []
    for chunk_s, sub in ((0.5, "a"), (60.0, "b")):
        cfg = settings.model_copy(update={"slice_chunk_s": chunk_s, "data_dir": tmp_path / sub / "data"})
        db = open_db(cfg)
        job_id = _make_job(db, cfg, tmp_path / sub, segs)
        assert _fit(db, cfg, job_id) == JobStatus.COMPLETED
        path = artifact_path(db, cfg, job_id, "dialogue")
        frames, _, _ = wav_frames(path)
        outs.append(np.memmap(path, dtype="<f4", mode="r", offset=44, shape=(frames,)))
    assert np.abs(outs[0]).max() > 0.05
    assert np.array_equal(outs[0], outs[1])


def test_no_segments_writes_silence(db: sessionmaker[Session], settings: Settings, tmp_path: Path) -> None:
    job_id = _make_job(db, settings, tmp_path, [(1.0, 2.0, 1.0)], status=DubStatus.KEPT_ORIGINAL.value)
    assert _fit(db, settings, job_id) == JobStatus.COMPLETED
    data = _dialogue(db, settings, job_id)
    assert data.size == wav_frames(artifact_path(db, settings, job_id, "source_48k"))[0]
    assert not data.any()
    with db() as s:
        job = s.get(Job, job_id)
        assert job is not None
        assert not job.warnings


def test_open_wav_memmap_header(tmp_path: Path) -> None:
    path = tmp_path / "x.wav"
    mm = open_wav_memmap(path, 1000, 1, SR)
    mm[:] = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    mm.flush()
    del mm
    assert wav_frames(path) == (1000, 1, SR)
    out = subprocess.run(
        [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-of", "csv=p=0",
         "-show_entries", "stream=codec_name,sample_rate,channels", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert out.stdout.strip() == "pcm_f32le,48000,1"


class _Spy(FitPlaceStage):
    """Records the disk estimate and the clip files left in tmp_dir after run."""

    def __init__(self) -> None:
        self.estimates: list[int] = []
        self.leftovers: list[list[str]] = []

    def estimate_bytes(self, ctx: StageContext) -> int:
        self.estimates.append(super().estimate_bytes(ctx))
        return self.estimates[-1]

    def run(self, ctx: StageContext) -> list[StageOutput]:
        out = super().run(ctx)
        self.leftovers.append(sorted(p.name for p in ctx.tmp_dir.glob("clip_*.f32")))
        return out


def test_clip_files_removed_and_estimate_covers_clips(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: every clip is rendered before the timeline sweep starts deleting them, so the disk estimate
    counts the sum of all clips (not the largest one) next to the timeline."""
    import dubber.stages_impl.fit_place as fit_mod

    job_id = _make_job(db, settings, tmp_path, [(0.5, 2.5, 1.5), (3.0, 5.0, 1.8)])
    spy = _Spy()
    stages = {**_stages(), FIT: spy}
    peak: list[int] = []
    real_open = fit_mod.open_wav_memmap

    def open_timeline(out: Path, *args: object) -> object:  # every clip exists at this point
        peak.append(sum(p.stat().st_size for p in out.parent.glob("clip_*.f32")))
        return real_open(out, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(fit_mod, "open_wav_memmap", open_timeline)
    assert (
        run_job(db, job_id, settings, worker_id="w1", stages=stages, pipeline=PIPE, sleep=lambda _s: None)
        == JobStatus.COMPLETED
    )
    assert spy.leftovers == [[]]
    frames = wav_frames(artifact_path(db, settings, job_id, "source_48k"))[0]
    margin = 64 * 1024 * 1024
    assert spy.estimates and peak
    assert spy.estimates[0] == frames * 4 + (round(1.5 * SR) + round(1.8 * SR)) * 4 + margin
    assert spy.estimates[0] - margin >= frames * 4 + peak[0]


def test_zero_duration_clip_not_counted(
    db: sessionmaker[Session], settings: Settings, tmp_path: Path
) -> None:
    job_id = _make_job(db, settings, tmp_path, [(0.5, 2.0, 1.0), (3.0, 4.0, 1.0)])
    with db() as s:
        seg = s.scalars(select(Segment).where(Segment.job_id == job_id, Segment.idx == 1)).one()
        seg.gen_dur = 0.0
        s.commit()
    assert _fit(db, settings, job_id) == JobStatus.COMPLETED
    with db() as s:
        metrics = {m.name: m.value for m in s.scalars(select(Metric).where(Metric.job_id == job_id))}
    assert metrics["fit_placed"] == 1

"""FIT_AND_PLACE: speed clips up within a cap, truncate with a fade, place them on the source timeline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select

from dubber.audio_np import open_wav_memmap, wav_frames
from dubber.config import Settings
from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.ffmpeg import run_ffmpeg
from dubber.stages import Stage

from dubber.db.models import Artifact, DubStatus, Metric, Segment  # isort: skip

SR = 48000
_EPS = 1e-9
_MARGIN_BYTES = 64 * 1024 * 1024
_NOTABLE_TEMPO = 1.10  # lines sped up by more than this are reported


@dataclass
class Placement:
    idx: int
    start: float
    tempo: float
    out_dur: float
    truncated: bool


def plan_fit(segs: list[tuple[int, float, float, float]], audio_dur: float, s: Settings) -> list[Placement]:
    """segs: (idx, start, end, clip_dur) of the dubbed lines in start order."""
    plans: list[Placement] = []
    for i, (idx, start, end, clip) in enumerate(segs):
        next_start = segs[i + 1][1] if i + 1 < len(segs) else audio_dur
        span = end - start
        available = max(min(next_start - start, s.slice_slot_stretch * span), 0.0)
        tempo = 1.0
        if available > 0 and clip / available > 1.0:
            cap = s.slice_tempo_cap_short if span < s.slice_short_line_s else s.slice_tempo_cap
            tempo = min(clip / available, cap)
        out = clip / tempo
        truncated = out > available + _EPS
        if truncated:
            out = available
        plans.append(Placement(idx, start, tempo, out, truncated))
    return plans


def _dubbed(ctx: StageContext) -> list[Segment]:
    rows = ctx.session.scalars(
        select(Segment).where(
            Segment.job_id == ctx.job.id,
            Segment.dub_status == DubStatus.SYNTHESIZED.value,
            Segment.tts_path.is_not(None),
        )
    )
    return sorted(rows, key=lambda r: (r.src_start, r.idx))


def _tuples(rows: list[Segment]) -> list[tuple[int, float, float, float]]:
    return [(r.idx, r.src_start, r.src_end, r.gen_dur or 0.0) for r in rows]


def _source(ctx: StageContext) -> Path:
    art = ctx.session.scalar(
        select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name == "source_48k")
    )
    if art is None:
        raise Fatal("Required input 'source_48k' is missing; run EXTRACTING_AUDIO first.")
    return ctx.paths.root / art.path


class FitPlaceStage:
    stage = Stage.FIT_AND_PLACE
    version = 1
    config_keys: tuple[str, ...] = (
        "slice_tempo_cap",
        "slice_tempo_cap_short",
        "slice_short_line_s",
        "slice_slot_stretch",
        "slice_fade_s",
    )

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        arts = ctx.session.scalars(
            select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name.like("tts\\_%", escape="\\"))
        )
        out = {a.name: a.sha256 for a in arts}
        src = ctx.session.scalar(
            select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name == "source_48k")
        )
        if src is None:
            raise Fatal("Required input 'source_48k' is missing; run EXTRACTING_AUDIO first.")
        out["source_48k"] = src.sha256
        return out

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {
            "segments": sorted([r.idx, r.src_start, r.src_end, r.gen_dur, r.tts_path] for r in _dubbed(ctx))
        }

    def estimate_bytes(self, ctx: StageContext) -> int:
        """Timeline file, every raw clip and a margin: all clips are rendered before the sweep deletes
        them one by one (M3)."""
        total = wav_frames(_source(ctx))[0]
        plans = plan_fit(_tuples(_dubbed(ctx)), total / SR, ctx.settings)
        clips = sum(round(p.out_dur * SR) for p in plans if p.out_dur > 0)
        return total * 4 + clips * 4 + _MARGIN_BYTES

    def run(self, ctx: StageContext) -> list[StageOutput]:
        s = ctx.settings
        total, _, _ = wav_frames(_source(ctx))
        rows = _dubbed(ctx)
        by_idx = {r.idx: r for r in rows}
        plans = plan_fit(_tuples(rows), total / SR, s)

        log = ctx.paths.attempt_dir(Stage.FIT_AND_PLACE, ctx.attempt) / "stderr.log"
        placed = [p for p in plans if p.out_dur > 0]
        clips: list[tuple[int, Path, int]] = []  # (start frame, raw f32 file, frames), by start
        for n, p in enumerate(placed):
            chain = []
            if p.tempo > 1.0 + _EPS:
                chain.append(f"atempo={p.tempo:.9f}")
            if p.truncated:
                fade = min(s.slice_fade_s, p.out_dur)
                chain.append(f"afade=t=out:st={p.out_dur - fade:.6f}:d={fade:.6f}")
            raw = ctx.tmp_dir / f"clip_{n:06d}.f32"
            tts = ctx.paths.root / (by_idx[p.idx].tts_path or "")
            args = ["-i", str(tts)]
            if chain:
                args += ["-af", ",".join(chain)]
            args += [
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-t",
                f"{p.out_dur:.6f}",
                "-f",
                "f32le",
                "-c:a",
                "pcm_f32le",
                str(raw),
            ]
            run_ffmpeg(args, s, log)
            clips.append((round(p.start * SR), raw, raw.stat().st_size // 4))

        out = ctx.tmp_dir / "dialogue.wav"
        timeline = open_wav_memmap(out, total, 1, SR)
        chunk = max(int(s.slice_chunk_s * SR), 1)
        active: list[tuple[int, Path, int]] = []
        nxt = 0
        for c0 in range(0, total, chunk):
            c1 = min(c0 + chunk, total)
            while nxt < len(clips) and clips[nxt][0] < c1:
                active.append(clips[nxt])
                nxt += 1
            buf = np.zeros(c1 - c0, dtype=np.float32)
            still: list[tuple[int, Path, int]] = []
            for clip in active:
                start, raw, frames = clip
                lo, hi = max(start, c0), min(start + frames, c1)
                if lo < hi:
                    data = np.memmap(raw, dtype="<f4", mode="r", offset=(lo - start) * 4, shape=(hi - lo,))
                    buf[lo - c0 : hi - c0] += data
                    del data
                if start + frames <= c1:
                    raw.unlink(missing_ok=True)  # its last chunk is done
                else:
                    still.append(clip)
            active = still
            timeline[c0:c1] = buf
        for _start, raw, _frames in clips[nxt:] + active:  # clips beyond the timeline end
            raw.unlink(missing_ok=True)
        if total:
            timeline.flush()
        del timeline

        sped = sum(1 for p in placed if p.tempo > _NOTABLE_TEMPO)
        cut = sum(1 for p in placed if p.truncated)
        for name, value in (("fit_placed", len(placed)), ("fit_tempo_gt_1_10", sped), ("fit_truncated", cut)):
            ctx.session.add(
                Metric(
                    job_id=ctx.job.id, stage=Stage.FIT_AND_PLACE.value, name=name, value=value, unit="count"
                )
            )
        if sped or cut:
            ctx.warnings.append(f"{sped} lines sped up, {cut} truncated")
        return [StageOutput("dialogue", "mix", out, "mix/dialogue.{h}.wav")]

"""MIXING_AUDIO: duck the original under the dubbed spans, gain-match the dub, sum (numpy, chunked)."""

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select

from dubber.audio_np import open_wav_memmap, wav_data, wav_frames
from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.stages import Stage
from dubber.stages_impl.fit_place import _dubbed, _source, _tuples, plan_fit

from dubber.db.models import Artifact, Metric  # isort: skip

SR = 48000
_MARGIN_BYTES = 64 * 1024 * 1024
_FORMAT_IEEE_FLOAT = 3
_log = logging.getLogger(__name__)

Spans = list[tuple[float, float]]


def merge_spans(spans: Spans, ramp_s: float) -> Spans:
    """Sort, then join spans whose gap is under 2 x ramp_s."""
    merged: Spans = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] < 2 * ramp_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def duck_envelope_chunk(
    start_frame: int, n: int, sr: int, spans: Spans, duck_db: float, ramp_s: float
) -> "np.ndarray[tuple[int], np.dtype[np.float32]]":
    """Gain for frames [start_frame, start_frame + n): 1.0 outside the (disjoint) spans, ducked inside.

    Linear ramps of `ramp_s` sit inside each span's edges; a span shorter than 2 x ramp_s gets symmetric
    shorter ramps. Every sample depends only on its own time, so chunks equal slices of the full envelope.
    """
    t = (np.arange(start_frame, start_frame + n, dtype=np.float64)) / sr
    depth = 1.0 - 10 ** (duck_db / 20)
    env = np.ones(n, dtype=np.float64)
    lo_t, hi_t = t[0] if n else 0.0, t[-1] if n else 0.0
    for start, end in spans:
        if end < lo_t or start > hi_t:
            continue
        ramp = min(ramp_s, (end - start) / 2)
        inside = (t >= start) & (t <= end)
        if ramp > 0:
            f = np.minimum(np.clip((t - start) / ramp, 0.0, 1.0), np.clip((end - t) / ramp, 0.0, 1.0))
        else:
            f = np.ones(n, dtype=np.float64)
        env = np.where(inside, np.minimum(env, 1.0 - depth * f), env)
    return env.astype(np.float32)


def duck_envelope(
    n_frames: int, sr: int, spans: Spans, duck_db: float, ramp_s: float
) -> "np.ndarray[tuple[int], np.dtype[np.float32]]":
    return duck_envelope_chunk(0, n_frames, sr, spans, duck_db, ramp_s)


def _spans(ctx: StageContext) -> Spans:
    """Merged duck spans, rounded to 1 ms (S26): each placed clip covers its slot or its played length."""
    total = wav_frames(_source(ctx))[0]
    rows = _dubbed(ctx)
    plans = plan_fit(_tuples(rows), total / SR, ctx.settings)
    by_idx = {r.idx: r for r in rows}
    raw: Spans = []
    for p in plans:
        if p.out_dur > 0:
            row = by_idx[p.idx]
            raw.append((row.src_start, row.src_start + max(row.src_end - row.src_start, p.out_dur)))
    rounded = [(round(a, 3), round(b, 3)) for a, b in raw]
    return [(round(a, 3), round(b, 3)) for a, b in merge_spans(rounded, ctx.settings.slice_ramp_s)]


def _artifact(ctx: StageContext, name: str) -> Artifact:
    art = ctx.session.scalar(select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name == name))
    if art is None:
        raise Fatal(f"Required input '{name}' is missing; run the earlier stages first.")
    return art


def _open(path: Path, channels: int) -> tuple["np.memmap[Any, np.dtype[np.float32]] | None", int]:
    off, frames, ch, sr, tag = wav_data(path)
    if (ch, sr, tag) != (channels, SR, _FORMAT_IEEE_FLOAT):
        raise Fatal("The mix inputs must be 32-bit float 48 kHz WAV files.")
    if frames == 0:
        return None, 0
    shape = (frames,) if channels == 1 else (frames, channels)
    return np.memmap(path, dtype="<f4", mode="r", offset=off, shape=shape), frames  # type: ignore[return-value]


class MixStage:
    stage = Stage.MIXING_AUDIO
    version = 1
    config_keys: tuple[str, ...] = ("slice_duck_db", "slice_ramp_s", "slice_dub_gain_clamp_db")

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {name: _artifact(ctx, name).sha256 for name in ("source_48k", "dialogue")}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {"spans": [list(sp) for sp in _spans(ctx)]}

    def estimate_bytes(self, ctx: StageContext) -> int:
        return wav_frames(_source(ctx))[0] * 2 * 4 + _MARGIN_BYTES

    def run(self, ctx: StageContext) -> list[StageOutput]:
        s = ctx.settings
        spans = _spans(ctx)
        src, n_src = _open(_source(ctx), 2)
        dlg, n_dlg = _open(ctx.paths.root / _artifact(ctx, "dialogue").path, 1)
        if n_src != n_dlg:
            _log.warning("source and dialogue lengths differ: %d vs %d frames", n_src, n_dlg)
        chunk = max(int(s.slice_chunk_s * SR), 1)

        def dialogue(c0: int, c1: int) -> "np.ndarray[tuple[int], np.dtype[np.float32]]":
            buf = np.zeros(c1 - c0, dtype=np.float32)  # past the dialogue's end: silence
            hi = min(c1, n_dlg)
            if dlg is not None and c0 < hi:
                buf[: hi - c0] = dlg[c0:hi]
            return buf

        # Pass 1: RMS of both signals inside the spans, in float64.
        ranges = [(max(round(a * SR), 0), min(round(b * SR), n_src)) for a, b in spans]
        sq_orig = sq_dub = 0.0
        count = 0
        for c0 in range(0, n_src, chunk):
            c1 = min(c0 + chunk, n_src)
            for lo, hi in ranges:
                lo, hi = max(lo, c0), min(hi, c1)
                if lo >= hi or src is None:
                    continue
                sq_orig += float(np.sum(np.square(src[lo:hi].astype(np.float64))))
                sq_dub += float(np.sum(np.square(dialogue(lo, hi).astype(np.float64))))
                count += hi - lo
        g_db = 0.0
        if count and sq_orig > 0 and sq_dub > 0:
            rms_orig = math.sqrt(sq_orig / (count * 2))
            rms_dub = math.sqrt(sq_dub / count)
            clamp = s.slice_dub_gain_clamp_db
            g_db = round(max(-clamp, min(clamp, 20 * math.log10(rms_orig / rms_dub))), 4)
        gain = np.float32(10 ** (g_db / 20))

        # Pass 2: mixed = source x envelope + dialogue x gain.
        out = ctx.tmp_dir / "mixed.wav"
        mixed = open_wav_memmap(out, n_src, 2, SR)
        for c0 in range(0, n_src, chunk):
            c1 = min(c0 + chunk, n_src)
            env = duck_envelope_chunk(c0, c1 - c0, SR, spans, s.slice_duck_db, s.slice_ramp_s)
            assert src is not None
            mixed[c0:c1] = src[c0:c1] * env[:, None] + (dialogue(c0, c1) * gain)[:, None]
        if n_src:
            mixed.flush()
        del mixed

        ctx.session.add(
            Metric(
                job_id=ctx.job.id, stage=Stage.MIXING_AUDIO.value, name="dub_gain_db", value=g_db, unit="dB"
            )
        )
        return [StageOutput("mixed", "mix", out, "mix/mixed.{h}.wav")]

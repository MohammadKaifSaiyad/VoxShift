"""EXTRACTING_AUDIO: 48 kHz stereo master, 16 kHz mono model input, quiet-audio ASR copy (SPEC 8.2)."""

import re
from pathlib import Path

from sqlalchemy import select

from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.ffmpeg import ProbeResult, integrated_lufs, run_ffmpeg
from dubber.stages import Stage

from dubber.db.models import Artifact, Metric  # isort: skip

_LUFS_FLOOR = -70.0

# FFmpeg's standard layouts with more than two channels (`ffmpeg -layouts`, FFmpeg 9).
_LAYOUTS: dict[str, tuple[str, ...]] = {
    name: tuple(spec.split("+"))
    for name, spec in (
        ("2.1", "FL+FR+LFE"),
        ("3.0", "FL+FR+FC"),
        ("3.0(back)", "FL+FR+BC"),
        ("4.0", "FL+FR+FC+BC"),
        ("quad", "FL+FR+BL+BR"),
        ("quad(side)", "FL+FR+SL+SR"),
        ("3.1", "FL+FR+FC+LFE"),
        ("5.0", "FL+FR+FC+BL+BR"),
        ("5.0(side)", "FL+FR+FC+SL+SR"),
        ("4.1", "FL+FR+FC+LFE+BC"),
        ("5.1", "FL+FR+FC+LFE+BL+BR"),
        ("5.1(side)", "FL+FR+FC+LFE+SL+SR"),
        ("6.0", "FL+FR+FC+BC+SL+SR"),
        ("6.0(front)", "FL+FR+FLC+FRC+SL+SR"),
        ("3.1.2", "FL+FR+FC+LFE+TFL+TFR"),
        ("hexagonal", "FL+FR+FC+BL+BR+BC"),
        ("6.1", "FL+FR+FC+LFE+BC+SL+SR"),
        ("6.1(back)", "FL+FR+FC+LFE+BL+BR+BC"),
        ("6.1(front)", "FL+FR+LFE+FLC+FRC+SL+SR"),
        ("7.0", "FL+FR+FC+BL+BR+SL+SR"),
        ("7.0(front)", "FL+FR+FC+FLC+FRC+SL+SR"),
        ("7.1", "FL+FR+FC+LFE+BL+BR+SL+SR"),
        ("7.1(wide)", "FL+FR+FC+LFE+BL+BR+FLC+FRC"),
        ("7.1(wide-side)", "FL+FR+FC+LFE+FLC+FRC+SL+SR"),
        ("5.1.2", "FL+FR+FC+LFE+SL+SR+TFL+TFR"),
        ("5.1.2(back)", "FL+FR+FC+LFE+BL+BR+TFL+TFR"),
        ("octagonal", "FL+FR+FC+BL+BR+BC+SL+SR"),
        ("cube", "FL+FR+BL+BR+TFL+TFR+TBL+TBR"),
        ("5.1.4", "FL+FR+FC+LFE+SL+SR+TFL+TFR+TBL+TBR"),
        ("7.1.2", "FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR"),
        ("7.1.4", "FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR+TBL+TBR"),
        ("7.2.3", "FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR+TBC+LFE2"),
        ("9.1.4", "FL+FR+FC+LFE+BL+BR+FLC+FRC+SL+SR+TFL+TFR+TBL+TBR"),
        ("9.1.6", "FL+FR+FC+LFE+BL+BR+FLC+FRC+SL+SR+TFL+TFR+TBL+TBR+TSL+TSR"),
        ("hexadecagonal", "FL+FR+FC+BL+BR+BC+SL+SR+TFL+TFC+TFR+TBL+TBC+TBR+WL+WR"),
        ("22.2", "FL+FR+FC+LFE+BL+BR+FLC+FRC+BC+SL+SR+TC+TFL+TFC+TFR+TBL+TBC+TBR+LFE2+TSL+TSR+BFC+BFL+BFR"),
    )
}
# How ffprobe describes a non-standard layout, e.g. "4 channels (FL+FR+LFE+BC)".
_DESCRIBED = re.compile(r"\d+ channels \(([A-Za-z0-9+]+)\)")

# ITU-R BS.775 stereo gains (SPEC 8.2): front L/R 1.0; centre -3 dB into both; every other left or right
# channel (surrounds, front-of-centre, wide, heights) -3 dB into its side; any other centred channel
# (back, top) is split over both sides at 0.7071 x 0.7071 = 0.5 each; LFE dropped. Gains use `=`, so pan
# never normalises. Values are (into FL, into FR); "1" is written as the bare channel name.
_C, _H, _Q = "1", "0.7071", "0.5"
_GAINS: dict[str, tuple[str | None, str | None]] = {
    "FL": (_C, None), "FR": (None, _C), "FC": (_H, _H), "LFE": (None, None), "LFE2": (None, None),
    **{ch: (_H, None) for ch in ("BL", "SL", "FLC", "WL", "SDL", "TFL", "TBL", "TSL", "BFL", "SSL", "TTL")},
    **{ch: (None, _H) for ch in ("BR", "SR", "FRC", "WR", "SDR", "TFR", "TBR", "TSR", "BFR", "SSR", "TTR")},
    **{ch: (_Q, _Q) for ch in ("BC", "TC", "TFC", "TBC", "BFC")},
}  # fmt: skip
# Bytes per second written: 48 kHz stereo f32 master, 16 kHz mono s16, and the possible quiet-audio copy.
_BYTES_PER_S = 48000 * 2 * 4 + 16000 * 2 + 16000 * 2
# M4: no LIST/INFO chunk naming the FFmpeg build (ISFT), so an FFmpeg upgrade leaves the WAV bytes, and
# with them the GENERATING_TTS input hash (a Kaggle run), unchanged.
_BITEXACT = ["-fflags", "+bitexact", "-flags:a", "+bitexact"]


def offset_filter(offset_s: float) -> str | None:
    """Pad (positive) or trim (negative) the audio start so t=0 is the first video frame."""
    ms = round(offset_s * 1000)
    if ms == 0:
        return None
    if ms > 0:
        return f"adelay={ms}:all=1"
    return f"atrim=start={-ms / 1000:g},asetpts=PTS-STARTPTS"


def _layout_channels(layout: str | None, channels: int) -> tuple[str, ...] | None:
    if layout is None:
        return _LAYOUTS["5.1"] if channels == 6 else None  # 6 channels, no layout: assume 5.1
    names = _LAYOUTS.get(layout)
    if names is None and (m := _DESCRIBED.fullmatch(layout)):
        names = tuple(m[1].split("+"))
    if names is None or len(names) != channels or len(set(names)) != len(names):
        return None
    return names if all(n in _GAINS for n in names) else None


def downmix_filter(layout: str | None, channels: int) -> str | None:
    """Explicit ITU-R BS.775 `pan` for more than two channels (SPEC 8.2).

    None for two channels or fewer, and for a layout we cannot map (unknown, or its channel list does
    not match the channel count); the stage then falls back to FFmpeg's `-ac 2` and warns.
    """
    if channels <= 2:
        return None
    names = _layout_channels(layout, channels)
    if names is None:
        return None
    sides: tuple[list[str], list[str]] = ([], [])
    for name in names:
        for side, gain in zip(sides, _GAINS[name], strict=True):
            if gain is not None:
                side.append(name if gain == _C else f"{gain}*{name}")
    if not sides[0] or not sides[1]:
        return None
    return f"pan=stereo|FL={'+'.join(sides[0])}|FR={'+'.join(sides[1])}"


def _artifact_sha(ctx: StageContext, name: str) -> str:
    art = ctx.session.scalar(select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name == name))
    if art is None:
        raise Fatal(f"Required input '{name}' is missing; run INGESTING first.")
    return art.sha256


class ExtractAudioStage:
    stage = Stage.EXTRACTING_AUDIO
    version = 1
    config_keys: tuple[str, ...] = ("quiet_lufs", "asr_norm_lufs")

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {"source": _artifact_sha(ctx, "source"), "probe": _artifact_sha(ctx, "probe")}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        return {"audio_stream_index": ctx.job.audio_stream_index}

    def _source_and_probe(self, ctx: StageContext) -> tuple[Path, ProbeResult]:
        arts = {
            a.name: a
            for a in ctx.session.scalars(
                select(Artifact).where(Artifact.job_id == ctx.job.id, Artifact.name.in_(["source", "probe"]))
            )
        }
        if "source" not in arts or "probe" not in arts:
            raise Fatal("Required input 'source' is missing; run INGESTING first.")
        info = ProbeResult.model_validate_json((ctx.paths.root / arts["probe"].path).read_text("utf-8"))
        return ctx.paths.root / arts["source"].path, info

    def estimate_bytes(self, ctx: StageContext) -> int:
        return int(self._source_and_probe(ctx)[1].duration_s * _BYTES_PER_S)

    def run(self, ctx: StageContext) -> list[StageOutput]:
        job = ctx.job
        source, info = self._source_and_probe(ctx)
        audio = next((s for s in info.streams if s.index == job.audio_stream_index), None)
        if audio is None:
            raise Fatal("The selected audio stream is missing from the probe.")
        video = next((s for s in info.streams if s.codec_type == "video"), None)
        offset = audio.start_time - video.start_time if video is not None else 0.0

        channels = audio.channels or 2
        layout = audio.channel_layout
        if layout is None and channels == 6:
            ctx.warnings.append("assumed_5_1_layout")
        downmix = downmix_filter(layout, channels)
        if downmix is None and channels > 2:
            ctx.warnings.append("downmix_fallback")  # FFmpeg's own -ac 2 matrix below
        chain = [f for f in (downmix, offset_filter(offset)) if f]

        log = ctx.paths.attempt_dir(Stage.EXTRACTING_AUDIO, ctx.attempt) / "stderr.log"
        full = ctx.tmp_dir / "source_48k.wav"
        args = ["-i", str(source), "-map", f"0:{job.audio_stream_index}"]
        if chain:
            args += ["-af", ",".join(chain)]
        args += ["-ac", "2", "-ar", "48000", "-c:a", "pcm_f32le", *_BITEXACT, str(full)]
        run_ffmpeg(args, ctx.settings, log)

        mono = ctx.tmp_dir / "source_16k_mono.wav"
        run_ffmpeg(
            ["-i", str(full), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", *_BITEXACT, str(mono)],
            ctx.settings,
            log,
        )
        outputs = [
            StageOutput("source_48k", "audio", full, "audio/source_48k.{h}.wav"),
            StageOutput("source_16k_mono", "audio", mono, "audio/source_16k_mono.{h}.wav"),
        ]

        lufs = integrated_lufs(full, ctx.settings)
        if lufs < ctx.settings.quiet_lufs:
            asr = ctx.tmp_dir / "source_16k_mono_asr.wav"
            run_ffmpeg(
                ["-i", str(mono), "-af", f"loudnorm=I={ctx.settings.asr_norm_lufs:g}",
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", *_BITEXACT, str(asr)],
                ctx.settings,
                log,
            )  # fmt: skip
            outputs.append(
                StageOutput("source_16k_mono_asr", "audio", asr, "audio/source_16k_mono_asr.{h}.wav")
            )
            ctx.warnings.append("quiet_audio")
        ctx.session.add(
            Metric(
                job_id=job.id, stage=Stage.EXTRACTING_AUDIO.value, name="source_lufs",
                value=max(lufs, _LUFS_FLOOR), unit="LUFS",
            )
        )  # fmt: skip
        job.audio_offset_s = offset
        job.metadata_json = {**job.metadata_json, "source_channel_layout": layout}
        return outputs

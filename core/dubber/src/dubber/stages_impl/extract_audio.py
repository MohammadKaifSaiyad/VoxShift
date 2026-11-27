"""EXTRACTING_AUDIO: 48 kHz stereo master, 16 kHz mono model input, quiet-audio ASR copy (SPEC 8.2)."""

from sqlalchemy import select

from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.ffmpeg import ProbeResult, integrated_lufs, run_ffmpeg
from dubber.stages import Stage

from dubber.db.models import Artifact, Metric  # isort: skip

_ITU = "pan=stereo|FL=FL+0.7071*FC+0.7071*{l}|FR=FR+0.7071*FC+0.7071*{r}"
_LUFS_FLOOR = -70.0


def offset_filter(offset_s: float) -> str | None:
    """Pad (positive) or trim (negative) the audio start so t=0 is the first video frame."""
    ms = round(offset_s * 1000)
    if ms == 0:
        return None
    if ms > 0:
        return f"adelay={ms}:all=1"
    return f"atrim=start={-ms / 1000:g},asetpts=PTS-STARTPTS"


def downmix_filter(layout: str | None, channels: int) -> str | None:
    """ITU-R BS.775 stereo downmix for 5.1; LFE dropped. Gains use `=`, so no auto-normalisation."""
    if channels <= 2:
        return None
    if channels == 6 and layout in (None, "5.1"):
        return _ITU.format(l="BL", r="BR")
    if channels == 6 and layout == "5.1(side)":
        return _ITU.format(l="SL", r="SR")
    raise Fatal(f"Unsupported channel layout: {layout or f'{channels} channels'}.")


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

    def run(self, ctx: StageContext) -> list[StageOutput]:
        job = ctx.job
        arts = {
            a.name: a
            for a in ctx.session.scalars(
                select(Artifact).where(Artifact.job_id == job.id, Artifact.name.in_(["source", "probe"]))
            )
        }
        if "source" not in arts or "probe" not in arts:
            raise Fatal("Required input 'source' is missing; run INGESTING first.")
        source = ctx.paths.root / arts["source"].path
        info = ProbeResult.model_validate_json((ctx.paths.root / arts["probe"].path).read_text("utf-8"))
        audio = next((s for s in info.streams if s.index == job.audio_stream_index), None)
        if audio is None:
            raise Fatal("The selected audio stream is missing from the probe.")
        video = next((s for s in info.streams if s.codec_type == "video"), None)
        offset = audio.start_time - video.start_time if video is not None else 0.0

        channels = audio.channels or 2
        layout = audio.channel_layout
        if layout is None and channels == 6:
            ctx.warnings.append("assumed_5_1_layout")
        chain = [f for f in (downmix_filter(layout, channels), offset_filter(offset)) if f]

        log = ctx.paths.attempt_dir(Stage.EXTRACTING_AUDIO, ctx.attempt) / "stderr.log"
        full = ctx.tmp_dir / "source_48k.wav"
        args = ["-i", str(source), "-map", f"0:{job.audio_stream_index}"]
        if chain:
            args += ["-af", ",".join(chain)]
        args += ["-ac", "2", "-ar", "48000", "-c:a", "pcm_f32le", str(full)]
        run_ffmpeg(args, ctx.settings, log)

        mono = ctx.tmp_dir / "source_16k_mono.wav"
        run_ffmpeg(
            ["-i", str(full), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(mono)],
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
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(asr)],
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

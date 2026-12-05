"""RENDERING_VIDEO (Phase 1 pass-through): copied video, processed audio in the dub slot, original audio."""

from typing import Literal

from sqlalchemy import select

from dubber.config import Settings
from dubber.db.models import Artifact
from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.ffmpeg import ProbeResult, run_ffmpeg
from dubber.stages import Stage

_MP4_AUDIO_COPY = frozenset({"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"})
_DUB_BYTES_PER_S = 192000 // 8  # the 192 kb/s AAC dub track
_DUB_TITLE = "Pass-through (not dubbed)"
_LANG_639_2 = {
    "en": "eng", "tr": "tur", "de": "deu", "fr": "fra", "es": "spa", "it": "ita",
    "pt": "por", "ru": "rus", "ar": "ara", "ja": "jpn", "ko": "kor", "zh": "zho",
}  # fmt: skip


def lang3(code: str) -> str:
    code = code.strip().lower()
    return _LANG_639_2.get(code, code)


def choose_container(video_codec: str, settings: Settings) -> Literal["mp4", "mkv"]:
    return "mp4" if video_codec in settings.mp4_copy_codecs else "mkv"


def dub_track_offset(info: ProbeResult) -> float:
    """Delay for source_48k so its t=0 lands on the first video frame after FFmpeg shifts input 0 to 0."""
    video = next((s for s in info.streams if s.codec_type == "video"), None)
    if video is None or not info.streams:
        return 0.0
    earliest = min(s.start_time for s in info.streams)
    return max(0.0, video.start_time - earliest)


def original_audio_args(codec: str, container: str) -> list[str]:
    if container == "mp4" and codec not in _MP4_AUDIO_COPY:
        return ["-c:a:1", "aac", "-b:a:1", "192k"]
    return ["-c:a:1", "copy"]


def _artifacts(ctx: StageContext) -> dict[str, Artifact]:
    arts = {
        a.name: a
        for a in ctx.session.scalars(
            select(Artifact).where(
                Artifact.job_id == ctx.job.id, Artifact.name.in_(["source", "probe", "source_48k"])
            )
        )
    }
    for name in ("source", "probe", "source_48k"):
        if name not in arts:
            raise Fatal(f"Required input '{name}' is missing; run the earlier stages first.")
    return arts


class RenderStage:
    stage = Stage.RENDERING_VIDEO
    version = 1
    config_keys: tuple[str, ...] = ("mp4_copy_codecs",)

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        return {name: art.sha256 for name, art in _artifacts(ctx).items()}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        job = ctx.job
        return {
            "audio_stream_index": job.audio_stream_index,
            "source_language": job.source_language,
            "target_language": job.target_language,
        }

    def estimate_bytes(self, ctx: StageContext) -> int:
        """Copied video and original audio (at most the source) plus the new dub track."""
        arts = _artifacts(ctx)
        info = ProbeResult.model_validate_json((ctx.paths.root / arts["probe"].path).read_text("utf-8"))
        return arts["source"].size + int(info.duration_s * _DUB_BYTES_PER_S)

    def run(self, ctx: StageContext) -> list[StageOutput]:
        job = ctx.job
        arts = _artifacts(ctx)
        source = ctx.paths.root / arts["source"].path
        dub = ctx.paths.root / arts["source_48k"].path
        info = ProbeResult.model_validate_json((ctx.paths.root / arts["probe"].path).read_text("utf-8"))
        video = next((s for s in info.streams if s.codec_type == "video"), None)
        if video is None:
            raise Fatal("The source has no video stream to render.")
        original = next((s for s in info.streams if s.index == job.audio_stream_index), None)
        if original is None:
            raise Fatal("The selected audio stream is missing from the probe.")

        container = choose_container(video.codec_name, ctx.settings)
        offset = dub_track_offset(info)
        args = ["-i", str(source)]
        if offset > 0:
            args += ["-itsoffset", f"{offset:.6f}"]
        args += [
            "-i", str(dub),
            "-map", "0:v:0", "-map", "1:a:0", "-map", f"0:{original.index}",
            "-c:v", "copy",
        ]  # fmt: skip
        if container == "mp4" and video.codec_name == "hevc":
            args += ["-tag:v", "hvc1"]
        args += ["-c:a:0", "aac", "-b:a:0", "192k", *original_audio_args(original.codec_name, container)]
        args += [
            "-metadata:s:a:0", f"language={lang3(job.target_language)}",
            "-metadata:s:a:0", f"title={_DUB_TITLE}",
            "-metadata:s:a:0", f"handler_name={_DUB_TITLE}",
            "-disposition:a:0", "default",
            "-metadata:s:a:1", f"language={lang3(job.source_language)}",
            "-metadata:s:a:1", "title=Original",
            "-metadata:s:a:1", "handler_name=Original",
            "-disposition:a:1", "0",
            "-metadata", "comment=Pass-through (Phase 1, not dubbed)",
        ]  # fmt: skip
        if container == "mp4":
            args += ["-movflags", "+faststart"]
        out = ctx.tmp_dir / f"dubbed.{container}"
        args.append(str(out))
        log = ctx.paths.attempt_dir(Stage.RENDERING_VIDEO, ctx.attempt) / "stderr.log"
        run_ffmpeg(args, ctx.settings, log)
        return [
            StageOutput(
                "dubbed", f"video_{container}", out, f"output/dubbed.{{h}}.{container}", downloadable=True
            )
        ]

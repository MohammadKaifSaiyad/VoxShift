"""INGESTING: obtain the source, check limits, pick the audio track (SPEC section 8)."""

import os
import shutil
from hashlib import sha256
from pathlib import Path

from sqlalchemy import select

from dubber.engine.base import StageContext, StageOutput
from dubber.errors import Fatal
from dubber.ffmpeg import ProbeResult, probe
from dubber.hashing import sha256_file
from dubber.jobs import normalize_url
from dubber.stages import Stage
from dubber.url_ingest import download, fetch_metadata, validate_url

from dubber.db.models import Artifact  # isort: skip

_LANG_TAGS: dict[str, set[str]] = {"tr": {"tr", "tur"}, "en": {"en", "eng"}}
_MISSING_UPLOAD = "The uploaded file is missing; please upload it again."


def select_audio_track(
    probe_result: ProbeResult, source_language: str, override: int | None
) -> tuple[int, str]:
    audio = [s for s in probe_result.streams if s.codec_type == "audio"]
    if override is not None:
        if any(s.index == override for s in audio):
            return override, "override"
        raise Fatal(f"Audio stream {override} does not exist in this video.")
    wanted = _LANG_TAGS.get(source_language, {source_language})
    for s in audio:
        if (s.language or "").lower() in wanted:
            return s.index, "language"
    for s in audio:
        if s.default:
            return s.index, "default"
    return audio[0].index, "first"


def container_ext(format_name: str) -> str:
    if "mp4" in format_name or "mov" in format_name:
        return "mp4"
    if "matroska" in format_name or "webm" in format_name:
        return "mkv"
    return format_name.split(",")[0].strip() or "bin"


def _link_or_copy(src: Path, dest: Path) -> None:
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


class IngestStage:
    stage = Stage.INGESTING
    version = 1
    config_keys: tuple[str, ...] = ("max_video_minutes",)

    def inputs(self, ctx: StageContext) -> dict[str, str]:
        job = ctx.job
        if job.source_type == "url":
            return {"url": sha256(normalize_url(job.source_url or "").encode("utf-8")).hexdigest()}
        return {"upload": job.source_sha256 or ""}

    def db_state(self, ctx: StageContext) -> dict[str, object]:
        job = ctx.job
        return {
            "source_type": job.source_type,
            "source_language": job.source_language,
            "audio_override": job.config_snapshot.get("audio_stream_index"),
        }

    def estimate_bytes(self, ctx: StageContext) -> int:
        """Uploads are hard-linked (no new space); a URL's size is unknown before download. The guard
        still enforces DISK_RESERVE_GB."""
        return 0

    def _check_duration(self, minutes: float, ctx: StageContext) -> None:
        limit = ctx.settings.max_video_minutes
        if minutes > limit:
            raise Fatal(f"The video is {minutes:.1f} min; the limit is {limit:g} min (MAX_VIDEO_MINUTES).")

    def _upload_source(self, ctx: StageContext) -> Path:
        job = ctx.job
        staged = job.metadata_json.get("upload_path")
        src: Path | None = Path(staged) if isinstance(staged, str) and Path(staged).is_file() else None
        if src is None:
            art = ctx.session.scalar(
                select(Artifact).where(Artifact.job_id == job.id, Artifact.name == "source")
            )
            if art is not None and (ctx.paths.root / art.path).is_file():
                src = ctx.paths.root / art.path
        if src is None:
            raise Fatal(_MISSING_UPLOAD)
        dest = ctx.tmp_dir / "input.bin"
        dest.unlink(missing_ok=True)
        _link_or_copy(src, dest)
        return dest

    def _url_source(self, ctx: StageContext) -> Path:
        job = ctx.job
        url = job.source_url or ""
        validate_url(url, ctx.settings)
        log = ctx.paths.attempt_dir(Stage.INGESTING, ctx.attempt) / "stderr.log"
        meta = fetch_metadata(url, ctx.settings, stderr_log=log)
        self._check_duration(meta.duration_s / 60, ctx)
        downloaded = download(url, ctx.tmp_dir / "download", ctx.settings, stderr_log=log)
        dest = ctx.tmp_dir / "input.bin"
        os.replace(downloaded, dest)
        job.source_sha256 = sha256_file(dest)
        return dest

    def run(self, ctx: StageContext) -> list[StageOutput]:
        job = ctx.job
        raw = self._url_source(ctx) if job.source_type == "url" else self._upload_source(ctx)
        info = probe(raw, ctx.settings)
        self._check_duration(info.duration_s / 60, ctx)
        if not any(s.codec_type == "audio" for s in info.streams):
            raise Fatal("The video has no audio stream.")
        index, reason = select_audio_track(
            info, job.source_language, job.config_snapshot.get("audio_stream_index")
        )
        source = ctx.tmp_dir / f"source.{container_ext(info.format_name)}"
        os.replace(raw, source)
        probe_file = ctx.tmp_dir / "probe.json"
        probe_file.write_text(info.model_dump_json(indent=2), encoding="utf-8")
        job.audio_stream_index = index
        job.metadata_json = {**job.metadata_json, "audio_track_reason": reason}
        return [
            StageOutput("source", "source", source, f"source/{source.name}"),
            StageOutput("probe", "analysis", probe_file, "source/probe.json"),
        ]

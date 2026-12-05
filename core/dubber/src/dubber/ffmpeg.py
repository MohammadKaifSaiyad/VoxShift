"""FFmpeg/ffprobe wrapper. Tool stderr goes to log files, never into user messages."""

import json
import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel

from dubber.config import Settings
from dubber.errors import Fatal

_MISSING = "FFmpeg/ffprobe not found: install FFmpeg and run `dubber doctor`."


class FFmpegError(Fatal):
    pass


class StreamInfo(BaseModel):
    index: int
    codec_type: str
    codec_name: str
    channels: int | None = None
    channel_layout: str | None = None
    sample_rate: int | None = None
    language: str | None = None
    default: bool = False
    start_time: float = 0.0


class ProbeResult(BaseModel):
    format_name: str
    duration_s: float
    streams: list[StreamInfo]


def require_ffmpeg(settings: Settings) -> None:
    if shutil.which(settings.ffmpeg_bin) is None or shutil.which(settings.ffprobe_bin) is None:
        raise Fatal(_MISSING)


def _float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def probe(path: Path, settings: Settings) -> ProbeResult:
    cmd = [settings.ffprobe_bin, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=60)
    except FileNotFoundError:
        raise Fatal(_MISSING) from None
    except subprocess.TimeoutExpired:
        raise FFmpegError("Reading the media file timed out.") from None
    if proc.returncode != 0:
        raise FFmpegError("This file could not be read as a video or audio file.")
    try:
        data = json.loads(proc.stdout)
        fmt = data["format"]
        streams = [
            StreamInfo(
                index=int(s["index"]),
                codec_type=str(s.get("codec_type", "")),
                codec_name=str(s.get("codec_name", "")),
                channels=s.get("channels"),
                channel_layout=s.get("channel_layout"),
                sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None,
                language=(s.get("tags") or {}).get("language"),
                default=bool((s.get("disposition") or {}).get("default", 0)),
                start_time=_float(s.get("start_time")),
            )
            for s in data.get("streams", [])
        ]
        return ProbeResult(
            format_name=str(fmt.get("format_name", "")),
            duration_s=_float(fmt.get("duration")),
            streams=streams,
        )
    except (KeyError, ValueError, TypeError):
        raise FFmpegError("This file could not be read as a video or audio file.") from None


def run_ffmpeg(args: list[str], settings: Settings, stderr_log: Path) -> None:
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [settings.ffmpeg_bin, "-hide_banner", "-nostdin", "-n", *args]
    try:
        with stderr_log.open("ab") as fh:  # a stage may run FFmpeg several times into one log
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=fh)
    except FileNotFoundError:
        raise Fatal(_MISSING) from None
    if proc.returncode != 0:
        raise FFmpegError(f"FFmpeg failed to process the media. Details are in {stderr_log}.")


_LUFS_RE = re.compile(r"^\s*I:\s*(-?inf|-?\d+(?:\.\d+)?)\s*LUFS", re.MULTILINE)


def integrated_lufs(path: Path, settings: Settings) -> float:
    cmd = [
        settings.ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-i", str(path),
        "-vn", "-af", "ebur128", "-f", "null", "-",
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    except FileNotFoundError:
        raise Fatal(_MISSING) from None
    except subprocess.TimeoutExpired:
        raise FFmpegError("Measuring loudness timed out.") from None
    matches = _LUFS_RE.findall(proc.stderr)
    if proc.returncode != 0 or not matches:
        raise FFmpegError("Loudness could not be measured for this file.")
    value = float(matches[-1])
    # ebur128 prints -70.0 (its absolute floor) for silent input; report that as -inf.
    return float("-inf") if value <= -70.0 else value

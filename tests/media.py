"""Tiny real media fixtures built with FFmpeg lavfi sources (cached per process)."""

import atexit
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

_CACHE_DIR = Path(tempfile.mkdtemp(prefix="voxshift-media-"))
atexit.register(shutil.rmtree, _CACHE_DIR, ignore_errors=True)
_BUILT: dict[tuple[object, ...], Path] = {}

_LAYOUTS = {
    "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
    "7.1-unlabelled": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],  # PCM in MKV drops the layout
    "quad": ["FL", "FR", "BL", "BR"],
}


def _audio_input(
    kind: str, seconds: float, volume_db: float, tone_channel: str | None, offset: float
) -> tuple[list[str], str | None]:
    """Return (input args, optional -filter_complex fragment applied to this input)."""
    src = f"sine=frequency=440:sample_rate=48000:duration={seconds}"
    args: list[str] = []
    if offset:
        args += ["-itsoffset", str(offset)]
    args += ["-f", "lavfi", "-i", src]
    if kind in _LAYOUTS:
        pan = f"pan={kind.removesuffix('-unlabelled')}|" + "|".join(
            f"{ch}={'c0' if ch == (tone_channel or 'FL') else '0*c0'}" for ch in _LAYOUTS[kind]
        )
        return args, f"{pan},volume={volume_db}dB"
    if kind == "stereo":
        return args, f"pan=stereo|c0=c0|c1=c0,volume={volume_db}dB"
    return args, f"volume={volume_db}dB"


def make_video(
    path: Path,
    *,
    seconds: float = 4.0,
    vcodec: str = "libx264",
    audio: Literal["stereo", "5.1", "7.1", "7.1-unlabelled", "quad", "none"] = "stereo",
    tracks: list[tuple[str, bool]] | None = None,
    audio_offset_s: float = 0.0,
    volume_db: float = 0.0,
    tone_channel: str | None = None,
) -> Path:
    tracks = tracks if tracks is not None else [("tur", True)]
    path = Path(path)
    key = (path.suffix, seconds, vcodec, audio, tuple(tracks), audio_offset_s, volume_db, tone_channel)
    cached = _BUILT.get(key)
    if cached is None:
        name = hashlib.sha1(repr(key).encode()).hexdigest()[:16] + path.suffix
        cached = _CACHE_DIR / name
        _build(cached, seconds, vcodec, audio, tracks, audio_offset_s, volume_db, tone_channel)
        _BUILT[key] = cached
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, path)
    return path


def _build(
    out: Path,
    seconds: float,
    vcodec: str,
    audio: str,
    tracks: list[tuple[str, bool]],
    offset: float,
    volume_db: float,
    tone_channel: str | None,
) -> None:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=25:duration={seconds}",
    ]  # fmt: skip
    filters: list[str] = []
    n_audio = 0 if audio == "none" else len(tracks)
    for i in range(n_audio):
        args, flt = _audio_input(audio, seconds, volume_db, tone_channel, offset)
        cmd += args
        if flt:
            filters.append(f"[{i + 1}:a]{flt}[a{i}]")
    if filters:
        cmd += ["-filter_complex", ";".join(filters)]
    cmd += ["-map", "0:v"]
    for i in range(n_audio):
        cmd += ["-map", f"[a{i}]"]
    cmd += ["-c:v", vcodec, "-pix_fmt", "yuv420p"]
    if vcodec == "libvpx":
        cmd += ["-b:v", "500k"]
    if n_audio:
        acodec = "libopus" if out.suffix == ".mkv" and vcodec == "libvpx" else "aac"
        if audio == "7.1-unlabelled":
            acodec = "pcm_s16le"
        cmd += ["-c:a", acodec]
        for i, (lang, default) in enumerate(tracks[:n_audio]):
            cmd += [f"-metadata:s:a:{i}", f"language={lang}"]
            cmd += [f"-disposition:a:{i}", "default" if default else "0"]
    cmd += ["-t", str(seconds), str(out)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)

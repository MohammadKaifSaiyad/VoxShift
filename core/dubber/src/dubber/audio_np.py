"""WAV helpers on numpy: bounded-memory timeline files and short-clip reads (FIT_AND_PLACE, MIXING_AUDIO)."""

import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from dubber.config import Settings
from dubber.errors import Fatal
from dubber.ffmpeg import FFmpegError

_HEADER = 44  # RIFF + 16-byte fmt + data chunk header: the data region starts here
_FORMAT_IEEE_FLOAT = 3
_FORMAT_EXTENSIBLE = 0xFFFE


def open_wav_memmap(
    path: Path, frames: int, channels: int, sr: int
) -> "np.memmap[Any, np.dtype[np.float32]]":
    """Write a 32-bit IEEE-float WAV header and return a writable memmap of the (zeroed) data region."""
    data_bytes = frames * channels * 4
    if data_bytes + 36 > 0xFFFFFFFF:
        raise Fatal("The audio is too long for a WAV file.")
    header = (
        b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, _FORMAT_IEEE_FLOAT, channels, sr, sr * channels * 4, channels * 4, 32)
        + b"data" + struct.pack("<I", data_bytes)
    )  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(header)
        fh.truncate(_HEADER + data_bytes)  # sparse zeros
    shape = (frames,) if channels == 1 else (frames, channels)
    if frames == 0:
        return np.zeros(shape, dtype=np.float32).view(np.memmap)  # np.memmap cannot map zero bytes
    return np.memmap(path, dtype="<f4", mode="r+", offset=_HEADER, shape=shape)


def wav_frames(path: Path) -> tuple[int, int, int]:
    """(frames, channels, sample rate) from the RIFF chunks of a PCM or float WAV."""
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise FFmpegError("Not a WAV file.")
        channels = sr = bits = 0
        while chunk := fh.read(8):
            if len(chunk) < 8:
                break
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                fmt = fh.read(size + (size & 1))
                _tag, channels, sr, _rate, _align, bits = struct.unpack("<HHIIHH", fmt[:16])
            elif cid == b"data":
                if not channels or not bits:
                    raise FFmpegError("Not a WAV file.")
                return size // (channels * (bits // 8)), channels, sr
            else:
                fh.seek(size + (size & 1), 1)
    raise FFmpegError("Not a WAV file.")


def wav_data(path: Path) -> tuple[int, int, int, int, int]:
    """(data offset, frames, channels, sample rate, format tag) of a float or PCM WAV.

    Handles WAVE_FORMAT_EXTENSIBLE (the tag is then the sub-format's) and any extra chunks before `data`
    (FFmpeg writes LIST). A float WAV must be 32-bit, so the data region can be memory-mapped as `<f4`.
    """
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise FFmpegError("Not a WAV file.")
        channels = sr = bits = tag = 0
        while chunk := fh.read(8):
            if len(chunk) < 8:
                break
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                fmt = fh.read(size + (size & 1))
                tag, channels, sr, _rate, _align, bits = struct.unpack("<HHIIHH", fmt[:16])
                if tag == _FORMAT_EXTENSIBLE and size >= 26:
                    tag = struct.unpack("<H", fmt[24:26])[0]  # first two bytes of the sub-format GUID
            elif cid == b"data":
                if not channels or not bits:
                    raise FFmpegError("Not a WAV file.")
                if tag == _FORMAT_IEEE_FLOAT and bits != 32:
                    raise FFmpegError("Unsupported WAV sample format.")
                return fh.tell(), size // (channels * (bits // 8)), channels, sr, tag
            else:
                fh.seek(size + (size & 1), 1)
    raise FFmpegError("Not a WAV file.")


def read_wav_f32(path: Path, sr: int, settings: Settings) -> "np.ndarray[tuple[int], np.dtype[np.float32]]":
    """Decode any audio file to mono float32 at `sr` through FFmpeg. For short clips only."""
    cmd = [
        settings.ffmpeg_bin, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-c:a", "pcm_f32le", "-",
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
    except FileNotFoundError:
        raise Fatal("FFmpeg/ffprobe not found: install FFmpeg and run `dubber doctor`.") from None
    except subprocess.TimeoutExpired:
        raise FFmpegError("Reading audio timed out.") from None
    if proc.returncode != 0:
        raise FFmpegError("An audio file could not be decoded.")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()

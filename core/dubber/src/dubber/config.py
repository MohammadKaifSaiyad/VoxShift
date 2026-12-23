"""Runtime settings. Env names are the upper-case field names."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GIB = 1024**3


class Settings(BaseSettings):
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    data_dir: Path = Field(default=Path("data"), validate_default=True)
    max_video_minutes: float = 120
    max_upload_gb: float = 10
    disk_reserve_gb: float = 5
    keep_intermediates: bool = True
    quiet_lufs: float = -40.0
    asr_norm_lufs: float = -23.0
    mp4_copy_codecs: list[str] = ["h264", "hevc", "av1", "vp9"]
    url_extractors: list[str] = ["youtube"]
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # Host names the API answers to (DNS-rebinding guard); POSTs from other origins are refused.
    api_allowed_hosts: list[str] = ["127.0.0.1", "localhost"]
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    ytdlp_command: list[str] = ["yt-dlp"]
    ytdlp_timeout_s: float = 900
    stage_max_attempts: int = 3
    retry_base_s: float = 2.0
    worker_poll_s: float = 1.0
    lease_timeout_s: float = 60
    batch_max_bytes: int = 4 * GIB
    batch_max_uncompressed_bytes: int = 8 * GIB
    batch_max_entries: int = 10000
    pipeline: Literal["slice", "passthrough"] = "slice"
    kaggle_cli: list[str] = [
        "uvx",
        "--python",
        "3.12",
        "--with",
        "six==1.17.0",
        "--from",
        "kaggle==2.2.5",
        "kaggle",
    ]
    kaggle_username: str | None = None
    kaggle_poll_s: float = 30.0
    kaggle_gpu_budget_hours: float = 10.0
    kaggle_timeout_floor_s: float = 1800
    kaggle_timeout_per_audio_s: float = 3.0
    kaggle_timeout_cap_s: float = 43200
    # The slice's models are pinned in providers/kaggle_slice/pins.json only (I4, CLAUDE.md rule 4).
    slice_asr_beam_size: int = 5
    slice_tts_cfg: float = 0.5
    slice_tts_exaggeration: float = 0.5
    slice_tts_seed: int = 1234
    slice_tempo_cap: float = 1.25
    slice_tempo_cap_short: float = 1.5
    slice_short_line_s: float = 1.0
    slice_slot_stretch: float = 1.25
    slice_fade_s: float = 0.15
    slice_duck_db: float = -14.0
    slice_ramp_s: float = 0.05
    slice_dub_gain_clamp_db: float = 12.0
    slice_chunk_s: float = 60.0

    @field_validator("data_dir")
    @classmethod
    def _absolute_data_dir(cls, v: Path) -> Path:
        return v.expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Runtime settings. Env names are the upper-case field names."""

from functools import lru_cache
from pathlib import Path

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

    @field_validator("data_dir")
    @classmethod
    def _absolute_data_dir(cls, v: Path) -> Path:
        return v.expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()

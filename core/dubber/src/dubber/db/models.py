"""ORM models for SPEC sections 7.1 and 7.2.

Enum-valued columns are stored as plain strings; the StrEnums below are the Python-side vocabulary.
"""

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StageRunStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    REUSED = "REUSED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class CleanupStatus(StrEnum):
    """RemoteCopy.cleanup_status (SPEC 6.7 item 5); the column default is Python-side only."""

    PENDING = "PENDING"
    DELETED = "DELETED"


class DubStatus(StrEnum):
    PENDING = "PENDING"
    TRANSLATED = "TRANSLATED"
    SYNTHESIZED = "SYNTHESIZED"
    PLACED = "PLACED"
    KEPT_ORIGINAL = "KEPT_ORIGINAL"


class SkipReason(StrEnum):
    HALLUCINATION = "hallucination"
    LOW_CONFIDENCE = "low_confidence"
    IGNORED_SPEAKER = "ignored_speaker"
    SINGING = "singing"
    FOREIGN_LANGUAGE = "foreign_language"
    TRANSLATION_FAILED = "translation_failed"
    TTS_FAILED = "tts_failed"
    FIT_TERMINAL = "fit_terminal"
    USER_SKIP = "user_skip"
    TOO_SHORT = "too_short"  # S21 (Q-55): the slice runner drops lines too short to dub


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC datetimes; SQLite drops tzinfo, so restore it on read."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is not None and value.tzinfo is not None:
            return value.astimezone(UTC)
        return value

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON, datetime: UTCDateTime}


_CASCADE = "CASCADE"


def _pk() -> Mapped[str]:
    return mapped_column(String(32), primary_key=True, default=new_id)


def _job_fk() -> Mapped[str]:
    return mapped_column(String(32), ForeignKey("jobs.id", ondelete=_CASCADE), index=True)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = _pk()
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED.value, index=True)
    current_stage: Mapped[str | None] = mapped_column(String(32), default=None)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    source_type: Mapped[str] = mapped_column(String(8))
    source_url: Mapped[str | None] = mapped_column(Text, default=None)
    original_filename: Mapped[str] = mapped_column(Text)
    source_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    source_language: Mapped[str] = mapped_column(String(16))
    target_language: Mapped[str] = mapped_column(String(16))
    consent_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    background_mode: Mapped[str | None] = mapped_column(String(32), default=None)
    audio_stream_index: Mapped[int | None] = mapped_column(Integer, default=None)
    audio_offset_s: Mapped[float] = mapped_column(Float, default=0.0)
    pause_after_translation: Mapped[bool] = mapped_column(Boolean, default=True)
    cast_review_mode: Mapped[str] = mapped_column(String(8), default="human")
    error_type: Mapped[str | None] = mapped_column(String(64), default=None)
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    warnings: Mapped[list[Any]] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class StageRun(Base):
    __tablename__ = "stage_runs"
    __table_args__ = (UniqueConstraint("job_id", "stage", "attempt"),)

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    stage: Mapped[str] = mapped_column(String(32))
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(16), default=StageRunStatus.PENDING.value)
    input_hash: Mapped[str | None] = mapped_column(String(64), default=None)
    effective_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    worker_id: Mapped[str | None] = mapped_column(String(128), default=None)
    heartbeat_at: Mapped[datetime | None] = mapped_column(default=None)
    provider_pid: Mapped[int | None] = mapped_column(Integer, default=None)
    started_at: Mapped[datetime | None] = mapped_column(default=None)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)
    error_type: Mapped[str | None] = mapped_column(String(64), default=None)
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    stderr_path: Mapped[str | None] = mapped_column(Text, default=None)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class RemoteBatch(Base):
    __tablename__ = "remote_batches"

    batch_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = _job_fk()
    stage_run_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("stage_runs.id", ondelete=_CASCADE), default=None
    )
    schema_version: Mapped[int] = mapped_column(Integer, default=1)
    snapshot_hash: Mapped[str] = mapped_column(String(64))
    input_manifest_sha256: Mapped[str] = mapped_column(String(64))
    result_manifest_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    execution_host: Mapped[str] = mapped_column(String(64))
    remote_run_id: Mapped[str | None] = mapped_column(String(128), default=None)
    remote_run_version: Mapped[str | None] = mapped_column(String(64), default=None)
    status: Mapped[str] = mapped_column(String(16), default="EXPORTED")
    submitted_at: Mapped[datetime | None] = mapped_column(default=None)
    remote_started_at: Mapped[datetime | None] = mapped_column(default=None)
    remote_finished_at: Mapped[datetime | None] = mapped_column(default=None)
    imported_at: Mapped[datetime | None] = mapped_column(default=None)
    timeout_s: Mapped[float | None] = mapped_column(Float, default=None)
    transfer_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    setup_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    queue_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    cancellation_state: Mapped[str | None] = mapped_column(String(32), default=None)


class RemoteCopy(Base):
    __tablename__ = "remote_copies"

    id: Mapped[str] = _pk()
    batch_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("remote_batches.batch_id", ondelete=_CASCADE), index=True
    )
    platform: Mapped[str] = mapped_column(String(32))
    remote_object_id: Mapped[str] = mapped_column(String(256))
    remote_object_version: Mapped[str | None] = mapped_column(String(64), default=None)
    kind: Mapped[str] = mapped_column(String(32))
    cleanup_status: Mapped[str] = mapped_column(String(32), default=CleanupStatus.PENDING.value)
    cleanup_requested_at: Mapped[datetime | None] = mapped_column(default=None)
    deletion_confirmed_at: Mapped[datetime | None] = mapped_column(default=None)
    retention_note: Mapped[str | None] = mapped_column(Text, default=None)


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (UniqueConstraint("job_id", "name"),)

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    stage_run_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("stage_runs.id", ondelete="SET NULL"), default=None
    )
    kind: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(256))
    path: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    size: Mapped[int] = mapped_column(Integer)
    downloadable: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Segment(Base):
    __tablename__ = "segments"

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    idx: Mapped[int] = mapped_column(Integer)
    speaker_id: Mapped[str | None] = mapped_column(String(64), default=None)
    src_start: Mapped[float] = mapped_column(Float)
    src_end: Mapped[float] = mapped_column(Float)
    src_text: Mapped[str] = mapped_column(Text, default="")
    src_words: Mapped[list[Any]] = mapped_column(JSON, default=list)
    language: Mapped[str | None] = mapped_column(String(16), default=None)
    language_confidence: Mapped[float | None] = mapped_column(Float, default=None)
    asr_confidence: Mapped[float | None] = mapped_column(Float, default=None)
    avg_logprob: Mapped[float | None] = mapped_column(Float, default=None)
    no_speech_prob: Mapped[float | None] = mapped_column(Float, default=None)
    is_overlap: Mapped[bool] = mapped_column(Boolean, default=False)
    assignment_overlap: Mapped[float | None] = mapped_column(Float, default=None)
    speaker_cos: Mapped[float | None] = mapped_column(Float, default=None)
    speaker_margin: Mapped[float | None] = mapped_column(Float, default=None)
    speaker_confidence: Mapped[float | None] = mapped_column(Float, default=None)
    flags: Mapped[list[Any]] = mapped_column(JSON, default=list)
    available_s: Mapped[float | None] = mapped_column(Float, default=None)
    hard_limit_s: Mapped[float | None] = mapped_column(Float, default=None)
    tgt_text: Mapped[str | None] = mapped_column(Text, default=None)
    tts_text: Mapped[str | None] = mapped_column(Text, default=None)
    tgt_budget_chars: Mapped[int | None] = mapped_column(Integer, default=None)
    rewrite_count: Mapped[int] = mapped_column(Integer, default=0)
    dub_status: Mapped[str] = mapped_column(String(16), default=DubStatus.PENDING.value)
    skip_reason: Mapped[str | None] = mapped_column(String(32), default=None)
    voice_id: Mapped[str | None] = mapped_column(String(32), default=None)
    seed: Mapped[int | None] = mapped_column(Integer, default=None)
    tts_attempts: Mapped[int] = mapped_column(Integer, default=0)
    drift_cos: Mapped[float | None] = mapped_column(Float, default=None)
    seg_hash: Mapped[str | None] = mapped_column(String(64), default=None)
    tts_path: Mapped[str | None] = mapped_column(Text, default=None)
    gen_dur: Mapped[float | None] = mapped_column(Float, default=None)
    final_dur: Mapped[float | None] = mapped_column(Float, default=None)
    fit_method: Mapped[str | None] = mapped_column(String(32), default=None)
    placement_start: Mapped[float | None] = mapped_column(Float, default=None)
    ripple_delay_s: Mapped[float | None] = mapped_column(Float, default=None)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    warnings: Mapped[list[Any]] = mapped_column(JSON, default=list)


class SpeakerProfile(Base):
    __tablename__ = "speaker_profiles"

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    speaker_label: Mapped[str] = mapped_column(String(64))
    display_name: Mapped[str | None] = mapped_column(String(128), default=None)
    status: Mapped[str] = mapped_column(String(16), default="active")
    merged_into: Mapped[str | None] = mapped_column(String(32), default=None)
    speech_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    segment_count: Mapped[int] = mapped_column(Integer, default=0)
    gender: Mapped[str | None] = mapped_column(String(16), default=None)
    gender_confidence: Mapped[float | None] = mapped_column(Float, default=None)
    voice_id: Mapped[str | None] = mapped_column(String(32), default=None)
    reference_segment_ids: Mapped[list[Any]] = mapped_column(JSON, default=list)
    reference_quality: Mapped[float | None] = mapped_column(Float, default=None)
    similar_to: Mapped[list[Any]] = mapped_column(JSON, default=list)


class SpeakerOverride(Base):
    __tablename__ = "speaker_overrides"

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    seq: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(32))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class SegmentOverride(Base):
    __tablename__ = "segment_overrides"

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    segment_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("segments.id", ondelete=_CASCADE), index=True
    )
    seq: Mapped[int] = mapped_column(Integer)
    field: Mapped[str] = mapped_column(String(32))
    value: Mapped[Any] = mapped_column(JSON, default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Voice(Base):
    __tablename__ = "voices"

    voice_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = _job_fk()
    speaker_id: Mapped[str | None] = mapped_column(String(64), default=None)
    source: Mapped[str] = mapped_column(String(16))
    provider: Mapped[str] = mapped_column(String(64))
    model_lock_id: Mapped[str | None] = mapped_column(String(128), default=None)
    reference_path: Mapped[str | None] = mapped_column(Text, default=None)
    reference_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    conditioning_path: Mapped[str | None] = mapped_column(Text, default=None)
    conditioning_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    seed_list: Mapped[list[Any]] = mapped_column(JSON, default=list)
    exaggeration: Mapped[float | None] = mapped_column(Float, default=None)
    cfg_weight: Mapped[float | None] = mapped_column(Float, default=None)
    voice_cps: Mapped[float | None] = mapped_column(Float, default=None)
    audition_score: Mapped[float | None] = mapped_column(Float, default=None)
    fallback_reason: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Metric(Base):
    __tablename__ = "metrics"

    id: Mapped[str] = _pk()
    job_id: Mapped[str] = _job_fk()
    stage: Mapped[str | None] = mapped_column(String(32), default=None)
    name: Mapped[str] = mapped_column(String(128))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(32), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

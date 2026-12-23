"""Response models for the HTTP API (SPEC section 13 subset)."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class JobSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    current_stage: str | None
    progress: float
    original_filename: str
    created_at: datetime


KernelStateOut = Literal["QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCELLED", "UNKNOWN"]


class RemoteOut(BaseModel):
    """The job's latest Kaggle batch, for the job page. Ids, states and times only; never text.

    `kernel_state` is the last polled kernel state as an upper-case name (the stage stores the lower-case
    KernelState value). While the batch is SUBMITTED, `queued_or_running_s` counts from the submit and
    `running_s` from the kernel's first RUNNING poll."""

    batch_id: str
    status: str
    kernel_state: KernelStateOut | None
    submitted_at: datetime | None
    remote_finished_at: datetime | None
    queued_or_running_s: float | None
    running_s: float | None
    session_s: float | None
    cleanup_pending: list[str]


class JobOut(JobSummary):
    source_language: str
    target_language: str
    error_type: str | None
    error_message: str | None
    warnings: list[Any]
    pipeline: list[str] = Field(default_factory=list)
    remote: RemoteOut | None = None


class StageRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    stage: str
    attempt: int
    status: str
    started_at: datetime | None
    finished_at: datetime | None
    error_message: str | None


class ArtifactOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    kind: str
    size: int

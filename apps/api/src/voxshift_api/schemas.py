"""Response models for the HTTP API (SPEC section 13 subset)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class JobSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    current_stage: str | None
    progress: float
    original_filename: str
    created_at: datetime


class JobOut(JobSummary):
    source_language: str
    target_language: str
    error_type: str | None
    error_message: str | None
    warnings: list[Any]
    pipeline: list[str] = Field(default_factory=list)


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

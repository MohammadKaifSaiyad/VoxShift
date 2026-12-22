"""Canonical stage list (SPEC section 8.0)."""

from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from dubber.config import Settings

if TYPE_CHECKING:
    from dubber.db.models import Job


class Stage(StrEnum):
    INGESTING = "INGESTING"
    EXTRACTING_AUDIO = "EXTRACTING_AUDIO"
    SEPARATING_AUDIO = "SEPARATING_AUDIO"
    DETECTING_SPEECH = "DETECTING_SPEECH"
    TRANSCRIBING = "TRANSCRIBING"
    ALIGNING_WORDS = "ALIGNING_WORDS"
    DIARIZING = "DIARIZING"
    BUILDING_SEGMENTS = "BUILDING_SEGMENTS"
    BUILDING_SPEAKER_PROFILES = "BUILDING_SPEAKER_PROFILES"
    CAST_REVIEW = "CAST_REVIEW"
    EXTRACTING_REFERENCES = "EXTRACTING_REFERENCES"
    AUDITIONING_VOICES = "AUDITIONING_VOICES"
    REGISTERING_VOICES = "REGISTERING_VOICES"
    TRANSLATING = "TRANSLATING"
    TRANSLATION_REVIEW = "TRANSLATION_REVIEW"
    GENERATING_TTS = "GENERATING_TTS"
    FIT_AND_PLACE = "FIT_AND_PLACE"
    MIXING_AUDIO = "MIXING_AUDIO"
    RENDERING_VIDEO = "RENDERING_VIDEO"
    VALIDATING = "VALIDATING"


PIPELINE_PHASE1: tuple[Stage, ...] = (Stage.INGESTING, Stage.EXTRACTING_AUDIO, Stage.RENDERING_VIDEO)
PIPELINE_SLICE: tuple[Stage, ...] = (
    Stage.INGESTING,
    Stage.EXTRACTING_AUDIO,
    Stage.GENERATING_TTS,
    Stage.FIT_AND_PLACE,
    Stage.MIXING_AUDIO,
    Stage.RENDERING_VIDEO,
)


def pipeline_for(mode: object) -> tuple[Stage, ...]:
    return PIPELINE_SLICE if mode == "slice" else PIPELINE_PHASE1


def active_pipeline(settings: Settings) -> tuple[Stage, ...]:
    return pipeline_for(settings.pipeline)


def job_mode(job: "Job") -> Literal["slice", "passthrough"]:
    """A job's mode from its snapshot (S29). A missing key means passthrough: jobs created before the
    key existed are pass-through jobs and must never start uploading audio. `settings.pipeline` only
    matters when a new job is created (through `config_snapshot`)."""
    return "slice" if (job.config_snapshot or {}).get("pipeline") == "slice" else "passthrough"


def job_pipeline(job: "Job", settings: Settings) -> tuple[Stage, ...]:
    """The pipeline a job was created with (S4, S29)."""
    return pipeline_for(job_mode(job))


# Relative progress weights (sum to 1.0); used only for progress display.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.INGESTING: 0.02,
    Stage.EXTRACTING_AUDIO: 0.02,
    Stage.SEPARATING_AUDIO: 0.08,
    Stage.DETECTING_SPEECH: 0.04,
    Stage.TRANSCRIBING: 0.10,
    Stage.ALIGNING_WORDS: 0.05,
    Stage.DIARIZING: 0.06,
    Stage.BUILDING_SEGMENTS: 0.02,
    Stage.BUILDING_SPEAKER_PROFILES: 0.04,
    Stage.CAST_REVIEW: 0.01,
    Stage.EXTRACTING_REFERENCES: 0.02,
    Stage.AUDITIONING_VOICES: 0.06,
    Stage.REGISTERING_VOICES: 0.03,
    Stage.TRANSLATING: 0.08,
    Stage.TRANSLATION_REVIEW: 0.01,
    Stage.GENERATING_TTS: 0.20,
    Stage.FIT_AND_PLACE: 0.08,
    Stage.MIXING_AUDIO: 0.04,
    Stage.RENDERING_VIDEO: 0.03,
    Stage.VALIDATING: 0.01,
}

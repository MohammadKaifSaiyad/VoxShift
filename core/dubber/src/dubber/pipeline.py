"""Phase 1 stage registry."""

from dubber.engine.base import StageImpl
from dubber.stages import Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.render import RenderStage


def build_stage_registry() -> dict[Stage, StageImpl]:
    return {
        Stage.INGESTING: IngestStage(),
        Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
        Stage.RENDERING_VIDEO: RenderStage(),
    }

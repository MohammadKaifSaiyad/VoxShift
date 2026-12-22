"""Stage registry: every implementation; the per-job pipeline decides which of them run."""

from dubber.config import Settings
from dubber.engine.base import StageImpl
from dubber.stages import Stage
from dubber.stages_impl.extract_audio import ExtractAudioStage
from dubber.stages_impl.fit_place import FitPlaceStage
from dubber.stages_impl.ingest import IngestStage
from dubber.stages_impl.mix import MixStage
from dubber.stages_impl.remote_tts import RemoteTtsStage
from dubber.stages_impl.render import RenderStage


def build_stage_registry(settings: Settings) -> dict[Stage, StageImpl]:
    return {
        Stage.INGESTING: IngestStage(),
        Stage.EXTRACTING_AUDIO: ExtractAudioStage(),
        Stage.GENERATING_TTS: RemoteTtsStage(),
        Stage.FIT_AND_PLACE: FitPlaceStage(),
        Stage.MIXING_AUDIO: MixStage(),
        Stage.RENDERING_VIDEO: RenderStage(),
    }

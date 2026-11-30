export const STAGES = [
  "INGESTING",
  "EXTRACTING_AUDIO",
  "SEPARATING_AUDIO",
  "DETECTING_SPEECH",
  "TRANSCRIBING",
  "ALIGNING_WORDS",
  "DIARIZING",
  "BUILDING_SEGMENTS",
  "BUILDING_SPEAKER_PROFILES",
  "CAST_REVIEW",
  "EXTRACTING_REFERENCES",
  "AUDITIONING_VOICES",
  "REGISTERING_VOICES",
  "TRANSLATING",
  "TRANSLATION_REVIEW",
  "GENERATING_TTS",
  "FIT_AND_PLACE",
  "MIXING_AUDIO",
  "RENDERING_VIDEO",
  "VALIDATING",
] as const;

export const DEMO_PIPELINE: readonly string[] = ["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"];

export function stageLabel(name: string): string {
  const text = name.toLowerCase().replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

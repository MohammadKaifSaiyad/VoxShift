import { render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import JobPage from "../pages/JobPage";
import { STAGES, stageLabel } from "../stages";

describe("stages", () => {
  it("lists the 20 stages in order", () => {
    expect(STAGES).toEqual([
      "INGESTING", "EXTRACTING_AUDIO", "SEPARATING_AUDIO", "DETECTING_SPEECH", "TRANSCRIBING",
      "ALIGNING_WORDS", "DIARIZING", "BUILDING_SEGMENTS", "BUILDING_SPEAKER_PROFILES", "CAST_REVIEW",
      "EXTRACTING_REFERENCES", "AUDITIONING_VOICES", "REGISTERING_VOICES", "TRANSLATING",
      "TRANSLATION_REVIEW", "GENERATING_TTS", "FIT_AND_PLACE", "MIXING_AUDIO", "RENDERING_VIDEO", "VALIDATING",
    ]);
    expect(STAGES).toHaveLength(20);
    expect(STAGES[0]).toBe("INGESTING");
    expect(STAGES[1]).toBe("EXTRACTING_AUDIO");
    expect(STAGES[18]).toBe("RENDERING_VIDEO");
    expect(STAGES[19]).toBe("VALIDATING");
  });
  it("renders human labels", () => {
    expect(stageLabel("INGESTING")).toBe("Ingesting");
    expect(stageLabel("EXTRACTING_AUDIO")).toBe("Extracting audio");
  });

  it("JobPage takes the active stages from job.pipeline (passthrough: three of 20)", async () => {
    const job = {
      id: "j", status: "QUEUED", current_stage: null, progress: 0, original_filename: "a.mp4",
      created_at: "2026-11-30T10:00:00Z", source_language: "tr", target_language: "en",
      error_type: null, error_message: null, warnings: [], pipeline: ["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"],
    };
    vi.stubGlobal("fetch", vi.fn(async (u: string) =>
      new Response(JSON.stringify(u.endsWith("/stages") ? [] : job), { status: 200 })));
    const { container, findByText } = render(<JobPage id="j" />);
    await findByText("a.mp4");
    expect(container.querySelectorAll(".stages li")).toHaveLength(20);
    expect(container.querySelectorAll(".stages li:not(.off)")).toHaveLength(3);
    vi.unstubAllGlobals();
  });

  it("JobPage slice: six active stages, transcribing and translating run inside the remote batch", async () => {
    const job = {
      id: "j", status: "QUEUED", current_stage: null, progress: 0, original_filename: "a.mp4",
      created_at: "2026-11-30T10:00:00Z", source_language: "tr", target_language: "en",
      error_type: null, error_message: null, warnings: [], remote: null,
      pipeline: ["INGESTING", "EXTRACTING_AUDIO", "GENERATING_TTS", "FIT_AND_PLACE", "MIXING_AUDIO", "RENDERING_VIDEO"],
    };
    vi.stubGlobal("fetch", vi.fn(async (u: string) =>
      new Response(JSON.stringify(u.endsWith("/stages") ? [] : job), { status: 200 })));
    const { container, findByText, getByText } = render(<JobPage id="j" />);
    await findByText("a.mp4");
    expect(container.querySelectorAll(".stages li:not(.off)")).toHaveLength(6);
    const items = [...container.querySelectorAll(".stages li")];
    const line = (name: string) => items.find((li) => li.textContent?.startsWith(name))?.textContent;
    expect(line("Transcribing")).toContain("inside the remote batch");
    expect(line("Translating")).toContain("inside the remote batch");
    expect(line("Diarizing")).toContain("not built yet");
    expect(getByText(/Rough English dub: one built-in voice, simple timing; quality improves in later steps\./)).toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});

import { render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import JobPage from "../pages/JobPage";
import { DEMO_PIPELINE, STAGES, stageLabel } from "../stages";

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
  it("has exactly three active demo stages, all in STAGES", () => {
    expect(DEMO_PIPELINE).toEqual(["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"]);
    for (const s of DEMO_PIPELINE) expect(STAGES).toContain(s);
  });
  it("renders human labels", () => {
    expect(stageLabel("INGESTING")).toBe("Ingesting");
    expect(stageLabel("EXTRACTING_AUDIO")).toBe("Extracting audio");
  });

  it("JobPage shows exactly three active stages out of 20", async () => {
    const job = {
      id: "j", status: "QUEUED", current_stage: null, progress: 0, original_filename: "a.mp4",
      created_at: "2026-11-30T10:00:00Z", source_language: "tr", target_language: "en",
      error_type: null, error_message: null, warnings: [], pipeline: [...DEMO_PIPELINE],
    };
    vi.stubGlobal("fetch", vi.fn(async (u: string) =>
      new Response(JSON.stringify(u.endsWith("/stages") ? [] : job), { status: 200 })));
    const { container, findByText } = render(<JobPage id="j" />);
    await findByText("a.mp4");
    expect(container.querySelectorAll(".stages li")).toHaveLength(20);
    expect(container.querySelectorAll(".stages li:not(.off)")).toHaveLength(3);
    vi.unstubAllGlobals();
  });
});

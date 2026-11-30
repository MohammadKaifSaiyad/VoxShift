import { describe, expect, it } from "vitest";
import { DEMO_PIPELINE, STAGES, stageLabel } from "../stages";

describe("stages", () => {
  it("lists the 20 stages in order", () => {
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
});

import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import JobList from "../pages/JobList";

const row = (status: string) => ({
  id: "j1", status, current_stage: null, progress: 0, original_filename: "clip.mp4", created_at: "2026-11-30T10:00:00Z",
});

let fail = true;
beforeEach(() => {
  vi.useFakeTimers();
  fail = true;
  vi.stubGlobal("fetch", vi.fn(async () =>
    fail
      ? new Response(JSON.stringify({ detail: "Server unavailable." }), { status: 503 })
      : new Response(JSON.stringify([row("COMPLETED")]), { status: 200 })));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("JobList", () => {
  it("keeps polling after a failure and recovers", async () => {
    render(<JobList />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByRole("alert")).toHaveTextContent("Server unavailable.");
    fail = false;
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("clip.mp4")).toBeInTheDocument();
  });
});

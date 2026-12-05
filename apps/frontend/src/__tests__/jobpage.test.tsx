import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import JobPage from "../pages/JobPage";

const job = (status: string) => ({
  id: "j1",
  status,
  current_stage: status === "COMPLETED" ? null : "INGESTING",
  progress: status === "COMPLETED" ? 1 : 0.2,
  original_filename: "clip.mp4",
  created_at: "2026-11-30T10:00:00Z",
  source_language: "tr",
  target_language: "en",
  error_type: null,
  error_message: null,
  warnings: ["Gate allows everything"],
  pipeline: ["INGESTING", "EXTRACTING_AUDIO", "RENDERING_VIDEO"],
});

let status = "RUNNING";
let calls: string[] = [];

beforeEach(() => {
  vi.useFakeTimers();
  status = "RUNNING";
  calls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      calls.push(url);
      let body: unknown;
      if (url.endsWith("/stages")) body = [{ stage: "INGESTING", attempt: 1, status: "RUNNING", started_at: null, finished_at: null, error_message: null }];
      else if (url.endsWith("/artifacts")) body = [{ name: "dubbed", kind: "video", size: 10 }, { name: "source_48k", kind: "audio", size: 5 }, { name: "my file#1.txt", kind: "text", size: 1 }];
      else body = job(status);
      return new Response(JSON.stringify(body), { status: 200 });
    }),
  );
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const count = () => calls.filter((c) => c === "/api/jobs/j1").length;

describe("JobPage", () => {
  it("polls while RUNNING, stops after COMPLETED, then shows player and downloads", async () => {
    render(<JobPage id="j1" />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText(/pass-through/i)).toBeInTheDocument();
    expect(screen.getByText("Gate allows everything")).toBeInTheDocument();
    expect(screen.getAllByText(/not built yet/i)).toHaveLength(17);
    const first = count();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(count()).toBeGreaterThan(first);
    expect(document.querySelector("video")).toBeNull();

    status = "COMPLETED";
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    const video = document.querySelector("video")!;
    expect(video).toHaveAttribute("src", "/api/jobs/j1/download");
    expect(screen.getByRole("link", { name: /source_48k/ })).toHaveAttribute("href", "/api/jobs/j1/download/source_48k");

    expect(screen.getByRole("link", { name: /my file#1/ })).toHaveAttribute(
      "href",
      "/api/jobs/j1/download/my%20file%231.txt",
    );

    const after = calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000);
    });
    expect(calls.length).toBe(after);
  });

  it("stops polling on unmount", async () => {
    const { unmount } = render(<JobPage id="j1" />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    unmount();
    const n = calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000);
    });
    expect(calls.length).toBe(n);
  });
});

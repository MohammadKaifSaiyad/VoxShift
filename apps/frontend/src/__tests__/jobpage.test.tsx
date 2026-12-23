import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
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

  describe("remote line and Run again", () => {
    const slice = ["INGESTING", "EXTRACTING_AUDIO", "GENERATING_TTS", "FIT_AND_PLACE", "MIXING_AUDIO", "RENDERING_VIDEO"];
    const remote = (over: Record<string, unknown>) => ({
      batch_id: "b1", status: "SUBMITTED", kernel_state: null, submitted_at: "2026-11-30T10:00:00Z",
      remote_finished_at: null, queued_or_running_s: null, running_s: null, session_s: null, cleanup_pending: [],
      ...over,
    });
    let body: Record<string, unknown> = {};
    let posts: string[] = [];

    beforeEach(() => {
      posts = [];
      vi.stubGlobal(
        "fetch",
        vi.fn(async (url: string, init?: RequestInit) => {
          calls.push(url);
          if (init?.method === "POST") {
            posts.push(url);
            const cancel = url.endsWith("/cancel");
            status = cancel ? "CANCELLED" : "QUEUED";
            const out = { ...job(status), pipeline: slice, ...(cancel ? body : { remote: null }) };
            return new Response(JSON.stringify(out), { status: 200 });
          }
          let out: unknown;
          if (url.endsWith("/stages")) out = [];
          else if (url.endsWith("/artifacts")) out = [];
          else out = { ...job(status), pipeline: slice, ...body };
          return new Response(JSON.stringify(out), { status: 200 });
        }),
      );
    });

    async function show(extra: Record<string, unknown>, st = "RUNNING") {
      status = st;
      body = extra;
      render(<JobPage id="j1" />);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0);
      });
    }

    // The API's real values (I2): batch statuses EXPORTED/SUBMITTED/IMPORTED/FAILED/CANCELLED/SUPERSEDED,
    // kernel_state QUEUED/RUNNING/COMPLETE/ERROR/CANCELLED/UNKNOWN or null.
    it("renders the Kaggle line for queued, running, fetching and cleanup pending", async () => {
      await show({ remote: remote({ kernel_state: "QUEUED", queued_or_running_s: 12 * 60 + 5 }) });
      expect(screen.getByText("Kaggle: queued 12 min")).toBeInTheDocument();
      cleanup();
      await show({ remote: remote({ kernel_state: "UNKNOWN", queued_or_running_s: 3 * 60 }) });
      expect(screen.getByText("Kaggle: queued 3 min")).toBeInTheDocument();
      cleanup();
      // running counts from the kernel's start (running_s), not from the submit
      await show({ remote: remote({ kernel_state: "RUNNING", queued_or_running_s: 40 * 60, running_s: 4 * 60 }) });
      expect(screen.getByText("Kaggle: running 4 min")).toBeInTheDocument();
      cleanup();
      await show({ remote: remote({ status: "SUBMITTED", kernel_state: "COMPLETE" }) });
      expect(screen.getByText("Kaggle: fetching results")).toBeInTheDocument();
      cleanup();
      const url = "https://www.kaggle.com/datasets/tester/vs-in-aaa";
      await show({ remote: remote({ status: "IMPORTED", cleanup_pending: [url] }) }, "COMPLETED");
      expect(screen.getByText(/cleanup pending: delete/)).toBeInTheDocument();
      const link = screen.getByRole("link", { name: url });
      expect(link).toHaveAttribute("href", url);
      expect(link).toHaveAttribute("rel", expect.stringContaining("noreferrer"));
    });

    it("says fetching results only while the batch is still SUBMITTED", async () => {
      for (const st of ["IMPORTED", "FAILED", "CANCELLED", "SUPERSEDED"]) {
        await show({ remote: remote({ status: st, kernel_state: "COMPLETE" }) });
        expect(screen.queryByText(/fetching results/)).toBeNull();
        cleanup();
      }
    });

    it("renders uploading for an EXPORTED batch", async () => {
      await show({ remote: remote({ status: "EXPORTED" }) });
      expect(screen.getByText("Kaggle: uploading")).toBeInTheDocument();
    });

    it("renders only https://www.kaggle.com/ links as anchors", async () => {
      const bad = "javascript:alert(1)";
      const good = "https://www.kaggle.com/code/tester/vs-run-aaa";
      await show({ remote: remote({ status: "IMPORTED", cleanup_pending: [bad, good] }) }, "COMPLETED");
      expect(screen.getByRole("link", { name: good })).toHaveAttribute("href", good);
      expect(screen.queryByRole("link", { name: bad })).toBeNull();
      expect(screen.getByText(bad)).toBeInTheDocument();
    });

    it("does not say fetching results on a FAILED or CANCELLED job, but keeps cleanup links", async () => {
      const url = "https://www.kaggle.com/datasets/tester/vs-in-aaa";
      for (const st of ["FAILED", "CANCELLED"]) {
        await show({ remote: remote({ status: "SUBMITTED", kernel_state: "COMPLETE", cleanup_pending: [url] }) }, st);
        expect(screen.queryByText(/fetching results/)).toBeNull();
        expect(screen.queryByText(/queued|running/)).toBeNull();
        expect(screen.getByRole("link", { name: url })).toBeInTheDocument();
        cleanup();
      }
    });

    it("shows no Kaggle line without a batch, or once everything is imported and clean", async () => {
      await show({ remote: null });
      expect(screen.queryByText(/Kaggle:/)).toBeNull();
      cleanup();
      await show({ remote: remote({ status: "IMPORTED" }) }, "COMPLETED");
      expect(screen.queryByText(/Kaggle:/)).toBeNull();
      expect(screen.queryByText(/cleanup pending/)).toBeNull();
    });

    const CANCEL_NOTE = "The Kaggle run may continue until it finishes; its copies are deleted afterwards.";

    it("notes after Cancel that a queued or running Kaggle run may continue (M9)", async () => {
      await show({ remote: remote({ kernel_state: "RUNNING", running_s: 60 }) }, "RUNNING");
      expect(screen.queryByText(CANCEL_NOTE)).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0);
      });
      expect(posts).toEqual(["/api/jobs/j1/cancel"]);
      expect(screen.getByText(CANCEL_NOTE)).toBeInTheDocument();
      cleanup();
      // later, once the worker closed the batch: still not known to have stopped
      await show({ remote: remote({ status: "CANCELLED", kernel_state: "QUEUED" }) }, "CANCELLED");
      expect(screen.getByText(CANCEL_NOTE)).toBeInTheDocument();
    });

    it("has no cancel note once the kernel stopped, before any push, or for other end states", async () => {
      const cases: [Record<string, unknown>, string][] = [
        [remote({ status: "CANCELLED", remote_finished_at: "2026-11-30T11:00:00Z" }), "CANCELLED"],
        [remote({ status: "EXPORTED", submitted_at: null }), "CANCELLED"],
        [remote({ kernel_state: "RUNNING" }), "FAILED"],
        [remote({ status: "IMPORTED" }), "CANCELLED"],
      ];
      for (const [r, st] of cases) {
        await show({ remote: r }, st);
        expect(screen.queryByText(CANCEL_NOTE)).toBeNull();
        cleanup();
      }
    });

    it("shows Run again only for COMPLETED jobs, and it calls retry and restarts polling", async () => {
      await show({ remote: null }, "RUNNING");
      expect(screen.queryByRole("button", { name: "Run again" })).toBeNull();
      cleanup();
      await show({ remote: null }, "COMPLETED");
      fireEvent.click(screen.getByRole("button", { name: "Run again" }));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0);
      });
      expect(posts).toEqual(["/api/jobs/j1/retry"]);
      const n = count();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(4000);
      });
      expect(count()).toBeGreaterThan(n);
      expect(screen.queryByRole("button", { name: "Run again" })).toBeNull();
    });
  });
});

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import NewJob from "../pages/NewJob";

let sent: FormData | null = null;
let response = { status: 201, body: { id: "job1" } as unknown };

class FakeXHR {
  static last: FakeXHR;
  upload: { onprogress: ((e: unknown) => void) | null } = { onprogress: null };
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  status = 0;
  responseText = "";
  open = vi.fn();
  constructor() {
    FakeXHR.last = this;
  }
  send(body: FormData) {
    sent = body;
    this.upload.onprogress?.({ lengthComputable: true, loaded: 1, total: 2 });
    this.status = response.status;
    this.responseText = JSON.stringify(response.body);
    this.onload?.();
  }
}

beforeEach(() => {
  sent = null;
  response = { status: 201, body: { id: "job1" } };
  vi.stubGlobal("XMLHttpRequest", FakeXHR);
  window.location.hash = "#/new";
});
afterEach(() => vi.unstubAllGlobals());

const file = () => new File(["abc"], "clip.mp4", { type: "video/mp4" });

describe("NewJob", () => {
  it("disables submit without consent, enables with consent and a file", async () => {
    const user = userEvent.setup();
    render(<NewJob />);
    const submit = screen.getByRole("button", { name: /start/i });
    await user.upload(screen.getByLabelText(/video file/i), file());
    expect(submit).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: /rights to this video/i }));
    expect(submit).toBeEnabled();
  });

  it("sends consent_confirmed, the file and languages, then navigates", async () => {
    const user = userEvent.setup();
    render(<NewJob />);
    await user.upload(screen.getByLabelText(/video file/i), file());
    await user.click(screen.getByRole("checkbox", { name: /rights to this video/i }));
    await user.click(screen.getByRole("button", { name: /start/i }));
    await waitFor(() => expect(window.location.hash).toBe("#/jobs/job1"));
    expect(sent!.get("consent_confirmed")).toBe("true");
    expect((sent!.get("file") as File).name).toBe("clip.mp4");
    expect(sent!.get("source_language")).toBe("tr");
    expect(sent!.get("target_language")).toBe("en");
    expect(sent!.get("source_url")).toBeNull();
  });

  it("requires exactly one of file or URL", async () => {
    const user = userEvent.setup();
    render(<NewJob />);
    await user.click(screen.getByRole("checkbox", { name: /rights to this video/i }));
    const submit = screen.getByRole("button", { name: /start/i });
    expect(submit).toBeDisabled();
    await user.type(screen.getByLabelText(/youtube/i), "https://youtu.be/x");
    expect(submit).toBeEnabled();
    await user.upload(screen.getByLabelText(/video file/i), file());
    expect(submit).toBeDisabled();
  });

  it("shows the API error detail", async () => {
    response = { status: 422, body: { detail: "Provide exactly one of a video file or a source URL." } };
    const user = userEvent.setup();
    render(<NewJob />);
    await user.upload(screen.getByLabelText(/video file/i), file());
    await user.click(screen.getByRole("checkbox", { name: /rights to this video/i }));
    await user.click(screen.getByRole("button", { name: /start/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Provide exactly one of a video file or a source URL.");
  });
});

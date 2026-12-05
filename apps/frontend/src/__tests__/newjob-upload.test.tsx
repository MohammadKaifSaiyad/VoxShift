import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import NewJob from "../pages/NewJob";

class ManualXHR {
  static last: ManualXHR;
  upload: { onprogress: ((e: unknown) => void) | null } = { onprogress: null };
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onabort: (() => void) | null = null;
  ontimeout: (() => void) | null = null;
  status = 0;
  responseText = "";
  open = vi.fn();
  send = vi.fn();
  constructor() {
    ManualXHR.last = this;
  }
}

const NETWORK = "Upload failed — the connection closed (the file may be over the upload size limit).";

beforeEach(() => {
  vi.stubGlobal("XMLHttpRequest", ManualXHR);
  window.location.hash = "#/new";
});
afterEach(() => vi.unstubAllGlobals());

async function start() {
  const user = userEvent.setup();
  render(<NewJob />);
  await user.upload(screen.getByLabelText(/video file/i), new File(["abc"], "clip.mp4", { type: "video/mp4" }));
  await user.click(screen.getByRole("checkbox", { name: /rights to this video/i }));
  await user.click(screen.getByRole("button", { name: /start/i }));
  return user;
}

describe("NewJob upload states", () => {
  it("is indeterminate until the first progress event, then determinate", async () => {
    await start();
    const bar = screen.getByLabelText("Upload progress");
    expect(bar).not.toHaveAttribute("value");
    act(() => ManualXHR.last.upload.onprogress!({ lengthComputable: true, loaded: 1, total: 4 }));
    expect(screen.getByLabelText("Upload progress")).toHaveAttribute("value", "0.25");
  });

  it("shows Processing upload… at 100% until the response arrives", async () => {
    await start();
    expect(screen.queryByText(/processing upload/i)).toBeNull();
    act(() => ManualXHR.last.upload.onprogress!({ lengthComputable: true, loaded: 4, total: 4 }));
    expect(screen.getByText("Processing upload…")).toBeInTheDocument();
  });

  it.each(["onabort", "ontimeout"] as const)("%s rejects with the network message", async (ev) => {
    await start();
    act(() => ManualXHR.last[ev]!());
    expect(await screen.findByRole("alert")).toHaveTextContent(NETWORK);
  });

  it("hints when both a file and a link are given", async () => {
    const user = userEvent.setup();
    render(<NewJob />);
    expect(screen.queryByText("Choose a file or a link, not both.")).toBeNull();
    await user.upload(screen.getByLabelText(/video file/i), new File(["a"], "c.mp4", { type: "video/mp4" }));
    await user.type(screen.getByLabelText(/youtube/i), "https://youtu.be/x");
    expect(screen.getByText("Choose a file or a link, not both.")).toBeInTheDocument();
  });
});

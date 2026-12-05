import { useState } from "react";
import type { FormEvent } from "react";
import { createJob } from "../api";

const LANGUAGES: [string, string][] = [
  ["tr", "Turkish"],
  ["en", "English"],
  ["de", "German"],
  ["fr", "French"],
  ["es", "Spanish"],
  ["ar", "Arabic"],
  ["ru", "Russian"],
];

export default function NewJob() {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [source, setSource] = useState("tr");
  const [target, setTarget] = useState("en");
  const [consent, setConsent] = useState(false);
  const [pause, setPause] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const hasUrl = url.trim() !== "";
  const ready = consent && (file !== null) !== hasUrl && !busy;

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!ready) return;
    const form = new FormData();
    if (file) form.append("file", file);
    if (hasUrl) form.append("source_url", url.trim());
    form.append("source_language", source);
    form.append("target_language", target);
    form.append("consent_confirmed", "true");
    form.append("pause_after_translation", pause ? "true" : "false");
    setBusy(true);
    setError(null);
    setProgress(null);
    try {
      const job = await createJob(form, setProgress);
      window.location.hash = `#/jobs/${job.id}`;
    } catch (err) {
      setError(err instanceof Error ? err.message : "The request failed.");
      setBusy(false);
    }
  }

  const options = LANGUAGES.map(([code, name]) => (
    <option key={code} value={code}>
      {name} ({code})
    </option>
  ));

  return (
    <form onSubmit={submit}>
      <h1>New job</h1>
      <label>
        Video file
        <input type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
      </label>
      <p className="hint">or</p>
      <label>
        YouTube link
        <input type="url" value={url} placeholder="https://" onChange={(e) => setUrl(e.target.value)} />
      </label>
      <div className="row">
        <label>
          Source language
          <select value={source} onChange={(e) => setSource(e.target.value)}>{options}</select>
        </label>
        <label>
          Target language
          <select value={target} onChange={(e) => setTarget(e.target.value)}>{options}</select>
        </label>
      </div>
      <label className="check">
        <input type="checkbox" checked={pause} onChange={(e) => setPause(e.target.checked)} />
        Pause after translation
      </label>
      <p className="hint">Not active in this demo phase.</p>
      <label className="check">
        <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
        I have the rights to this video and consent to processing it.
      </label>
      {busy && file && (
        <>
          <progress {...(progress === null ? {} : { value: progress })} max={1} aria-label="Upload progress" />
          {progress !== null && progress >= 1 && <p className="hint">Processing upload…</p>}
        </>
      )}
      {error && <p role="alert" className="error">{error}</p>}
      <button type="submit" disabled={!ready}>Start dubbing job</button>
      {file !== null && hasUrl && <p className="hint">Choose a file or a link, not both.</p>}
    </form>
  );
}

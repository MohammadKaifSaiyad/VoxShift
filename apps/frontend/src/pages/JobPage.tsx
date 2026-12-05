import { useCallback, useEffect, useState } from "react";
import { cancelJob, getArtifacts, getJob, getStages, retryJob } from "../api";
import type { ArtifactOut, JobOut, StageRunOut } from "../api";
import { DEMO_PIPELINE, STAGES, stageLabel } from "../stages";

const TERMINAL = ["COMPLETED", "FAILED", "CANCELLED"];

function warningText(w: unknown): string {
  return typeof w === "string" ? w : JSON.stringify(w);
}

export default function JobPage({ id }: { id: string }) {
  const [job, setJob] = useState<JobOut | null>(null);
  const [runs, setRuns] = useState<StageRunOut[]>([]);
  const [artifacts, setArtifacts] = useState<ArtifactOut[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [epoch, setEpoch] = useState(0); // bumped by retry to restart polling

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function tick() {
      let done = false;
      try {
        const [j, r] = await Promise.all([getJob(id), getStages(id)]);
        if (cancelled) return;
        setJob(j);
        setRuns(r);
        setError(null);
        if (TERMINAL.includes(j.status)) {
          done = true;
          if (j.status === "COMPLETED") {
            const a = await getArtifacts(id);
            if (cancelled) return;
            setArtifacts(a);
          }
        }
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : "The request failed.");
      }
      if (!done && !cancelled) timer = setTimeout(tick, 2000);
    }
    void tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [id, epoch]);

  const act = useCallback(
    async (fn: (id: string) => Promise<JobOut>) => {
      try {
        setJob(await fn(id));
        setArtifacts([]);
        setEpoch((n) => n + 1);
      } catch (e) {
        setError(e instanceof Error ? e.message : "The request failed.");
      }
    },
    [id],
  );

  if (!job) {
    return error ? <p role="alert" className="error">{error}</p> : <p>Loading…</p>;
  }

  const latest = new Map<string, StageRunOut>();
  for (const r of runs) latest.set(r.stage, r);
  const active = job.pipeline.length > 0 ? job.pipeline : DEMO_PIPELINE;
  const canCancel = ["QUEUED", "RUNNING", "PAUSED"].includes(job.status);
  const canRetry = job.status === "FAILED" || job.status === "CANCELLED";

  return (
    <section>
      <p><a href="#/">← All jobs</a></p>
      <h1>{job.original_filename}</h1>
      <p>
        <span className={`status ${job.status}`}>{job.status}</span>{" "}
        {job.current_stage && <>· {stageLabel(job.current_stage)}</>}
      </p>
      <progress value={job.progress} max={1} aria-label="Job progress" /> {Math.round(job.progress * 100)}%
      <p className="note">This output is a pass-through: the video with its original audio, not yet dubbed.</p>
      {error && <p role="alert" className="error">{error}</p>}
      {job.error_message && <p className="error">{job.error_message}</p>}
      {job.warnings.length > 0 && (
        <ul className="warnings">
          {job.warnings.map((w, i) => <li key={i}>{warningText(w)}</li>)}
        </ul>
      )}
      <div className="row">
        {canCancel && <button onClick={() => void act(cancelJob)}>Cancel</button>}
        {canRetry && <button onClick={() => void act(retryJob)}>Retry</button>}
      </div>
      <h2>Stages</h2>
      <ol className="stages">
        {STAGES.map((s) => {
          const on = active.includes(s);
          const run = latest.get(s);
          return (
            <li key={s} className={on ? "" : "off"}>
              {stageLabel(s)} — {on ? (run ? run.status : "PENDING") : "not built yet"}
              {run?.error_message && <span className="error"> ({run.error_message})</span>}
            </li>
          );
        })}
      </ol>
      {job.status === "COMPLETED" && (
        <>
          <h2>Result</h2>
          <video controls src={`/api/jobs/${id}/download`} />
          {artifacts.length > 0 && (
            <>
              <h2>Downloads</h2>
              <ul>
                {artifacts.map((a) => (
                  <li key={a.name}>
                    <a href={`/api/jobs/${id}/download/${encodeURIComponent(a.name)}`}>{a.name}</a> ({a.kind}, {(a.size / 1048576).toFixed(1)} MB)
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </section>
  );
}

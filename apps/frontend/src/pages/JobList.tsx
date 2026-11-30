import { useEffect, useState } from "react";
import { listJobs } from "../api";
import type { JobSummary } from "../api";
import { stageLabel } from "../stages";

export default function JobList() {
  const [jobs, setJobs] = useState<JobSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function tick() {
      let active = false;
      try {
        const rows = await listJobs();
        if (cancelled) return;
        setJobs(rows);
        setError(null);
        active = rows.some((j) => j.status === "QUEUED" || j.status === "RUNNING");
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : "The request failed.");
        active = true; // keep retrying so the list recovers without a reload
      }
      if (active && !cancelled) timer = setTimeout(tick, 2000);
    }
    void tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  return (
    <section>
      <h1>Jobs</h1>
      <p><a className="button" href="#/new">New job</a></p>
      {error && <p role="alert" className="error">{error}</p>}
      {jobs && jobs.length === 0 && <p>No jobs yet.</p>}
      {jobs && jobs.length > 0 && (
        <div className="scroll">
          <table>
            <thead>
              <tr><th>Status</th><th>Stage</th><th>Progress</th><th>File</th><th>Created</th></tr>
            </thead>
            <tbody>
              {[...jobs]
                .sort((a, b) => b.created_at.localeCompare(a.created_at))
                .map((j) => (
                  <tr key={j.id}>
                    <td><span className={`status ${j.status}`}>{j.status}</span></td>
                    <td>{j.current_stage ? stageLabel(j.current_stage) : "—"}</td>
                    <td>{Math.round(j.progress * 100)}%</td>
                    <td><a href={`#/jobs/${j.id}`}>{j.original_filename}</a></td>
                    <td>{new Date(j.created_at).toLocaleString()}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

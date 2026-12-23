export interface JobSummary {
  id: string;
  status: string;
  current_stage: string | null;
  progress: number;
  original_filename: string;
  created_at: string;
}

/** The last polled Kaggle kernel state, as the API names it (upper case). */
export type KernelState = "QUEUED" | "RUNNING" | "COMPLETE" | "ERROR" | "CANCELLED" | "UNKNOWN";

export interface RemoteOut {
  batch_id: string;
  /** EXPORTED (uploading), SUBMITTED, IMPORTED, FAILED, CANCELLED or SUPERSEDED. */
  status: string;
  kernel_state: KernelState | null;
  submitted_at: string | null;
  remote_finished_at: string | null;
  /** While SUBMITTED: seconds since the submit. */
  queued_or_running_s: number | null;
  /** While SUBMITTED: seconds since the kernel was first seen running. */
  running_s: number | null;
  session_s: number | null;
  cleanup_pending: string[];
}

export interface JobOut extends JobSummary {
  source_language: string;
  target_language: string;
  error_type: string | null;
  error_message: string | null;
  warnings: unknown[];
  pipeline: string[];
  remote: RemoteOut | null;
}

export interface StageRunOut {
  stage: string;
  attempt: number;
  status: string;
  started_at: string | null;
  finished_at: string | null;
  error_message: string | null;
}

export interface ArtifactOut {
  name: string;
  kind: string;
  size: number;
}

const GENERIC = "The request failed.";

function detailOf(text: string): string {
  try {
    const d = (JSON.parse(text) as { detail?: unknown }).detail;
    if (typeof d === "string" && d) return d;
  } catch {
    /* not JSON */
  }
  return GENERIC;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  const text = await res.text();
  if (!res.ok) throw new Error(detailOf(text));
  return JSON.parse(text) as T;
}

export const listJobs = () => request<JobSummary[]>("/api/jobs");
export const getJob = (id: string) => request<JobOut>(`/api/jobs/${id}`);
export const getStages = (id: string) => request<StageRunOut[]>(`/api/jobs/${id}/stages`);
export const getArtifacts = (id: string) => request<ArtifactOut[]>(`/api/jobs/${id}/artifacts`);
export const cancelJob = (id: string) => request<JobOut>(`/api/jobs/${id}/cancel`, { method: "POST" });
export const retryJob = (id: string) => request<JobOut>(`/api/jobs/${id}/retry`, { method: "POST" });

export function createJob(form: FormData, onProgress?: (fraction: number) => void): Promise<JobOut> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.upload.onprogress = (e) => {
      if (onProgress && e.lengthComputable && e.total > 0) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      if (xhr.status === 200 || xhr.status === 201) {
        try {
          resolve(JSON.parse(xhr.responseText) as JobOut);
        } catch {
          reject(new Error("The server sent an unreadable response."));
        }
      } else {
        reject(new Error(detailOf(xhr.responseText)));
      }
    };
    const closed = () =>
      reject(new Error("Upload failed — the connection closed (the file may be over the upload size limit)."));
    xhr.onerror = closed;
    xhr.onabort = closed;
    xhr.ontimeout = closed;
    xhr.send(form);
  });
}

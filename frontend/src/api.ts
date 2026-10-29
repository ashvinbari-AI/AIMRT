export async function api<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const r = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...(options.headers || {}) } });
  const text = await r.text();
  let body: any = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = text; }
  if (!r.ok) {
    const detail = body && typeof body === 'object' ? (body.detail ?? body.error ?? JSON.stringify(body)) : text;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return body as T;
}

export const post = <T = any>(path: string, body: unknown = {}) =>
  api<T>(path, { method: 'POST', body: JSON.stringify(body) });

export interface Job { id: string; kind: string; status: string; started_at_ist: string; finished_at_ist?: string; message?: string }

/** Poll a background job until it finishes. */
export async function waitForJob(job: Job, onUpdate?: (j: Job) => void, intervalMs = 2500): Promise<Job> {
  let j = job;
  while (j.status === 'running') {
    await new Promise((res) => setTimeout(res, intervalMs));
    j = await api<Job>(`/api/jobs/${job.id}`);
    onUpdate?.(j);
  }
  return j;
}

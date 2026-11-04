// Phone mode: start_all.py --phone prints a link with ?token=...; keep that key and send it with every API call.
const KEY = 'imi_token';
(() => {
  const t = new URLSearchParams(location.search).get('token');
  if (t) { localStorage.setItem(KEY, t); history.replaceState(null, '', location.pathname + location.hash); }
})();
const token = () => localStorage.getItem(KEY) || '';

/** For plain links (e.g. the Excel download), which cannot send headers. */
export const withToken = (url: string) => (token() ? `${url}${url.includes('?') ? '&' : '?'}token=${encodeURIComponent(token())}` : url);

export async function api<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const auth: Record<string, string> = token() ? { 'X-IMI-Token': token() } : {};
  const r = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...auth, ...(options.headers || {}) } });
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

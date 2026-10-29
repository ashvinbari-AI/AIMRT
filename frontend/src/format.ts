export const num = (v: unknown, d = 2): string =>
  v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toFixed(d);

export const pct = (v: unknown, d = 2): string =>
  v == null || !Number.isFinite(Number(v)) ? '—' : `${Number(v) > 0 ? '+' : ''}${Number(v).toFixed(d)}%`;

/** Fraction (0.0123) to percent string. */
export const fpct = (v: unknown, d = 2): string =>
  v == null || !Number.isFinite(Number(v)) ? '—' : pct(Number(v) * 100, d);

export const prob = (v: unknown): string =>
  v == null || !Number.isFinite(Number(v)) ? '—' : `${(Number(v) * 100).toFixed(1)}%`;

export const inr = (v: unknown): string =>
  v == null || !Number.isFinite(Number(v)) ? '—' : `₹${Number(v).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;

export const ts = (v: string | null | undefined): string => {
  if (!v) return '—';
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? v : d.toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', dateStyle: 'medium', timeStyle: 'short' }) + ' IST';
};

export const cls = (v: unknown): string => (Number(v) > 0 ? 'pos' : Number(v) < 0 ? 'neg' : '');

export const STATUS_LABEL: Record<string, string> = {
  validated_weak_edge: 'Validated (weak edge)',
  forecast_skill_not_tradeable: 'Forecast skill, not tradeable',
  experimental_no_demonstrated_edge: 'Experimental — no demonstrated edge',
  insufficient_evidence: 'Insufficient evidence',
};

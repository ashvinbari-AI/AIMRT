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
  tradeable: 'Tradeable (backtest passed)',
};

/** Time only, e.g. "10:51 am", in IST. */
export const hm = (v: string | null | undefined): string => {
  if (!v) return '—';
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? v : d.toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour: 'numeric', minute: '2-digit' });
};

/** "Fri, 30 Oct 2026" from an ISO date. */
export const day = (v: string | null | undefined): string => {
  if (!v) return '—';
  const d = new Date(`${v}T12:00:00+05:30`);
  return Number.isNaN(d.getTime()) ? v : d.toLocaleDateString('en-IN', { timeZone: 'Asia/Kolkata', weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' });
};


export const PHASE_PLAIN: Record<string, string> = {
  before_preopen: 'Market not open yet (opens 9:15 am)',
  preopen_session: 'Pre-open auction (9:00–9:15 am)',
  market_open: 'Market is open',
  after_close: 'Market closed for today',
  non_trading_day: 'Market holiday / weekend',
};


/** External links (news feeds) are opened only if they are plain http(s) addresses. */
export const safeUrl = (u: string | null | undefined): string | undefined =>
  u && /^https?:\/\//i.test(u.trim()) ? u.trim() : undefined;

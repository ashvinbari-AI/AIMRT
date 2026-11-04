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

/** Plain-language verdict on how far the model can be trusted. */
export const STATUS_PLAIN: Record<string, { title: string; text: string; tone: 'ok' | 'warn' | 'bad' }> = {
  tradeable: { tone: 'ok', title: 'Passed the trading test, still risky',
    text: 'In 2 years of testing, its ranking held up every quarter and the top picks made money after costs. Past results can stop working; size trades small.' },
  validated_weak_edge: { tone: 'ok', title: 'Some proof it works, but the edge is small',
    text: 'On past data the top picks did slightly better than average after costs. Losses are still common.' },
  forecast_skill_not_tradeable: { tone: 'warn', title: 'Good for learning, not for real money',
    text: 'In 2 years of testing it ranked shares better than chance in every quarter, but buying its top picks every day would still have lost money after brokerage and realistic entry prices.' },
  experimental_no_demonstrated_edge: { tone: 'bad', title: 'Not proven',
    text: 'On past data it did no better than a simple guess. Treat every number here as an experiment.' },
  insufficient_evidence: { tone: 'bad', title: 'Not enough history to judge',
    text: 'There is not enough past data to tell whether these forecasts are any good.' },
};

export const CONF_PLAIN: Record<string, string> = { high: 'Good data', medium: 'Some data gaps', low: 'Weak data' };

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

import { useEffect, useState } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';
import { api } from '../api';
import { safeUrl, ts } from '../format';

export interface NewsItem {
  title: string; url: string; published_ist: string; source: string; trusted_source?: boolean; details?: string;
  reliability?: 'official' | 'high' | 'medium' | 'low'; reliability_reason?: string; corroborated_by?: string[];
}
type Item = NewsItem;
interface News {
  announcements: Item[]; articles: Item[]; days: number; sources_checked: string[];
  not_available: Record<string, string>; retrieved_at_ist: string; note: string;
}

const cache: Record<string, News> = {};
const REL_LABEL = { official: 'Official', high: 'High', medium: 'Medium', low: 'Low' } as const;

/** Reliability level of the source plus how many other outlets carried the same story. */
export function ReliabilityBadge({ item }: { item: NewsItem }) {
  const lvl = item.reliability ?? 'low';
  const n = item.corroborated_by?.length ?? 0;
  return (
    <>
      <span className={`rel rel-${lvl}`} title={item.reliability_reason}>{REL_LABEL[lvl]}</span>
      {n > 0 && <span className="rel rel-confirmed" title={`Also reported by: ${item.corroborated_by!.join(', ')}`}>Confirmed by {n + 1} sources</span>}
    </>
  );
}

/** Live news for one share: official NSE filings first, then Indian business-news headlines. */
export default function NewsPanel({ symbol }: { symbol: string }) {
  const [days, setDays] = useState(3);
  const [news, setNews] = useState<News | null>(cache[`${symbol}|3`] ?? null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function load(d = days, force = false) {
    const key = `${symbol}|${d}`;
    if (!force && cache[key]) { setNews(cache[key]); return; }
    setLoading(true); setError('');
    try {
      const n = await api<News>(`/api/news/${encodeURIComponent(symbol)}?days=${d}`);
      cache[key] = n; setNews(n);
    } catch (e: any) { setError(e.message); } finally { setLoading(false); }
  }
  useEffect(() => { load(days); }, [symbol, days]);

  return (
    <div>
      <h4>News &amp; filings <small className="muted">(evidence to verify, not a model input)</small></h4>
      <div className="row" style={{ marginTop: 0, marginBottom: 6 }}>
        <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
          <option value={1}>Last 1 day</option><option value={3}>Last 3 days</option>
          <option value={7}>Last 7 days</option><option value={14}>Last 14 days</option>
        </select>
        <button className="secondary" onClick={() => load(days, true)} disabled={loading}><RefreshCw size={13} />{loading ? 'Loading…' : 'Refresh'}</button>
      </div>
      {error && <p className="neg">{error}</p>}
      {news && <>
        <b className="small">Official NSE announcements</b>
        {news.announcements.length ? <ul>{news.announcements.map((a, i) => (
          <li key={i}><a href={safeUrl(a.url)} target="_blank" rel="noreferrer">{a.title} <ExternalLink size={11} /></a>
            {a.details && <small className="sub">{a.details}</small>}<small className="sub"><ReliabilityBadge item={a} /> NSE · {ts(a.published_ist)}</small></li>))}</ul>
          : <p className="muted small">No NSE filing in the last {Math.max(days, 7)} days.</p>}
        <b className="small">Headlines ({news.articles.length})</b>
        {news.articles.length ? <ul>{news.articles.map((a, i) => (
          <li key={i}><a href={safeUrl(a.url)} target="_blank" rel="noreferrer">{a.title} <ExternalLink size={11} /></a>
            <small className="sub"><ReliabilityBadge item={a} /> {a.source} · {ts(a.published_ist)}</small></li>))}</ul>
          : <p className="muted small">No headline naming this company in the last {days} day(s).</p>}
        <small className="muted sub">Checked: {news.sources_checked.join(', ')}. Not available: {Object.entries(news.not_available).map(([k, v]) => `${k} (${v})`).join('; ')}.
          Retrieved {ts(news.retrieved_at_ist)}.</small>
      </>}
    </div>
  );
}

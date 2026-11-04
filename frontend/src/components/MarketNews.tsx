import { useEffect, useState } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';
import { api } from '../api';
import { safeUrl, ts } from '../format';
import { ReliabilityBadge, type NewsItem } from './NewsPanel';

interface MarketNewsResp { items: (NewsItem & { india_relevant: boolean })[]; sources: Record<string, number>; retrieved_at_ist: string; note: string }

/** Market-wide headlines: LiveSquawk (global macro) + Indian publishers' market feeds, with reliability levels. */
export default function MarketNews() {
  const [data, setData] = useState<MarketNewsResp | null>(null);
  const [hours, setHours] = useState(6);
  const [indiaOnly, setIndiaOnly] = useState(false);
  const [minRel, setMinRel] = useState<'all' | 'confirmed'>('all');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function load() {
    setLoading(true); setError('');
    try { setData(await api<MarketNewsResp>(`/api/market-news?hours=${hours}&india_only=${indiaOnly}`)); }
    catch (e: any) { setError(e.message); } finally { setLoading(false); }
  }
  useEffect(() => { load(); }, [hours, indiaOnly]);

  const items = (data?.items || []).filter((i) => minRel === 'all' || (i.corroborated_by?.length ?? 0) > 0 || i.reliability === 'official');
  return (
    <details className="panel" open>
      <summary><b>Market news (live)</b> <small className="muted">LiveSquawk · Economic Times · CNBC-TV18 · Mint · Business Standard · NDTV Profit · Moneycontrol</small></summary>
      <div className="toolbar" style={{ marginTop: 10 }}>
        <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
          <option value={2}>Last 2 hours</option><option value={6}>Last 6 hours</option>
          <option value={12}>Last 12 hours</option><option value={24}>Last 24 hours</option>
        </select>
        <select value={minRel} onChange={(e) => setMinRel(e.target.value as any)}>
          <option value="all">All reliable sources</option>
          <option value="confirmed">Only stories confirmed by 2+ outlets</option>
        </select>
        <label className="check"><input type="checkbox" checked={indiaOnly} onChange={(e) => setIndiaOnly(e.target.checked)} />India-relevant only</label>
        <button className="secondary" onClick={load} disabled={loading}><RefreshCw size={13} />{loading ? 'Loading…' : 'Refresh'}</button>
      </div>
      {error && <p className="neg">{error}</p>}
      <div className="newsList">
        {items.map((i, k) => (
          <div key={k} className="newsItem">
            <div className="newsMeta"><span className="newsTime">{ts(i.published_ist).replace(' IST', '')}</span>
              <ReliabilityBadge item={i} /><span className="muted">{i.source}</span></div>
            <a href={safeUrl(i.url)} target="_blank" rel="noreferrer">{i.title} <ExternalLink size={11} /></a>
            {i.details && <small className="sub">{i.details}</small>}
          </div>
        ))}
        {data && items.length === 0 && <p className="muted">No items for these filters.</p>}
      </div>
      {data && <small className="muted sub">Items per source: {Object.entries(data.sources).map(([k, v]) => `${k} ${v}`).join(' · ')}. {data.note} Retrieved {ts(data.retrieved_at_ist)}.</small>}
    </details>
  );
}

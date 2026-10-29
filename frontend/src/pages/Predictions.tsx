import { Fragment, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, BrainCircuit, Download, ExternalLink, RefreshCw, Search } from 'lucide-react';
import { api, post, waitForJob } from '../api';
import { cls, inr, num, pct, prob, STATUS_LABEL, ts } from '../format';
import type { ForecastRow, Report } from '../types';

const retTier = (v: number) => (v >= 2 ? 'tier3' : v >= 1.5 ? 'tier2' : v >= 1 ? 'tier1' : '');

type SortKey = 'rank' | 'expected_return_pct' | 'prob_positive' | 'width' | 'symbol';

export default function Predictions({ onOpenStock, onPaper }: { onOpenStock: (s: string) => void; onPaper: (r: ForecastRow) => void }) {
  const [report, setReport] = useState<Report | null>(null);
  const [mode, setMode] = useState<'any' | 'preopen' | 'postopen'>('any');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [q, setQ] = useState('');
  const [conf, setConf] = useState<'all' | 'high' | 'medium' | 'low'>('all');
  const [showAll, setShowAll] = useState(false);
  const [minRet, setMinRet] = useState<number | null>(null);
  const [sort, setSort] = useState<SortKey>('rank');
  const [open, setOpen] = useState<string | null>(null);
  const [explain, setExplain] = useState<Record<string, any>>({});

  async function load(m = mode) {
    setError('');
    try {
      const r = await api<any>(`/api/report/latest?mode=${m}`);
      setReport(r.status === 'none' ? null : r);
      if (r.status === 'none') setError(r.message);
    } catch (e: any) { setError(e.message); }
  }
  useEffect(() => { load(); }, [mode]);

  async function generate(m: 'preopen' | 'postopen') {
    setBusy(`Starting ${m} report…`); setError('');
    try {
      const job = await post('/api/report/generate', { mode: m, refresh: true, with_news: true, use_gemini: false });
      const done = await waitForJob(job, (j) => setBusy(`${m}: ${j.message || j.status}`));
      if (done.status !== 'done') throw new Error(done.message || done.status);
      const r = await api<any>(`/api/report/latest?mode=${m}`);
      if (r.status === 'failed') setError(r.message);
      setMode(m); setReport(r.status === 'none' ? null : r);
    } catch (e: any) { setError(`Report generation failed: ${e.message}`); }
    finally { setBusy(''); }
  }

  async function explainRow(r: ForecastRow) {
    setExplain((x) => ({ ...x, [r.yahoo_symbol]: { loading: true } }));
    try {
      const res = await api(`/api/explain/${encodeURIComponent(r.yahoo_symbol)}`);
      setExplain((x) => ({ ...x, [r.yahoo_symbol]: res.explanation }));
    } catch (e: any) { setExplain((x) => ({ ...x, [r.yahoo_symbol]: { text: e.message, source: 'error', warnings: [] } })); }
  }

  const rows = useMemo(() => {
    if (!report?.rows) return [];
    let rs = report.rows.filter((r) => showAll || r.rank != null);
    if (conf !== 'all') rs = rs.filter((r) => r.data_confidence === conf);
    if (minRet != null) rs = rs.filter((r) => r.expected_return_pct >= minRet);
    if (q.trim()) {
      const s = q.trim().toUpperCase();
      rs = rs.filter((r) => r.symbol.toUpperCase().includes(s) || r.name.toUpperCase().includes(s));
    }
    const key = (r: ForecastRow): number | string => sort === 'width' ? r.interval_high_pct - r.interval_low_pct
      : sort === 'rank' ? (r.rank ?? 1e9) : (r[sort] as any);
    const asc = sort === 'rank' || sort === 'symbol' || sort === 'width';
    return [...rs].sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1); });
  }, [report, q, conf, sort, showAll, minRet]);

  const isPost = report?.mode === 'postopen';
  return (
    <section>
      <div className="toolbar">
        <div className="seg">
          {(['any', 'preopen', 'postopen'] as const).map((m) => (
            <button key={m} className={mode === m ? 'segBtn on' : 'segBtn'} onClick={() => setMode(m)}>
              {m === 'any' ? 'Latest' : m === 'preopen' ? '09:00 pre-open' : '09:20 post-open'}
            </button>
          ))}
        </div>
        <button onClick={() => generate('preopen')} disabled={!!busy}><RefreshCw size={15} />Generate pre-open</button>
        <button onClick={() => generate('postopen')} disabled={!!busy} className="secondary"><RefreshCw size={15} />Generate post-open update</button>
        <a className="btnLink" href="/api/report/export/csv"><Download size={15} />CSV</a>
        <a className="btnLink" href="/api/report/export/json"><Download size={15} />JSON</a>
      </div>
      {busy && <div className="notice info">{busy}</div>}
      {error && <div className="notice bad">{error}</div>}
      {report && (
        <>
          <div className="cards">
            <div className="card"><span>Target session</span><b>{report.target_session}</b><small>{report.mode} · prev session {report.previous_session}</small></div>
            <div className="card"><span>Forecast generated</span><b>{ts(report.generated_at_ist)}</b><small>phase: {report.session_phase_at_generation}</small></div>
            <div className={`card status-${report.model.status}`}><span>Model status</span><b>{STATUS_LABEL[report.model.status] || report.model.status}</b>
              <small>{report.model.version} · policy {report.model.ranking_policy}</small></div>
            <div className="card"><span>Coverage</span><b>{report.counts.ranked} ranked / {report.counts.universe}</b>
              <small>{report.counts.excluded_low_confidence} low-confidence · {report.counts.skipped} skipped</small></div>
            <div className="card"><span>Data</span><b>NIFTY last session {report.data.nsei_latest_session ?? '—'}</b><small>{report.data.source}</small></div>
          </div>
          {report.model.status_text && <div className="notice warn"><AlertTriangle size={15} /> {report.model.status_text}</div>}
          {report.warnings.length > 0 && (
            <ul className="warnings">{report.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
          )}
          {minRet != null && (
            <div className="notice warn"><AlertTriangle size={15} /> Showing {rows.length} stocks with model-expected return ≥ {minRet}%.
              On the out-of-sample holdout, stocks predicted ≥ 1% did <b>not</b> outperform (most closed lower). A higher predicted
              number is not a higher-confidence signal — check P(up) and the interval, and see Model Evaluation.</div>
          )}
          {report.summary && <div className="notice info"><b>Summary ({report.summary.source}):</b> {report.summary.text}</div>}
          <div className="toolbar">
            <label className="search"><Search size={15} /><input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter symbol or company" /></label>
            <select value={conf} onChange={(e) => setConf(e.target.value as any)}>
              <option value="all">All data confidence</option><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option>
            </select>
            <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
              <option value="rank">Sort: rank</option><option value="expected_return_pct">Sort: expected return</option>
              <option value="prob_positive">Sort: P(positive)</option><option value="width">Sort: narrowest interval</option>
              <option value="symbol">Sort: symbol</option>
            </select>
            <select value={minRet ?? ''} onChange={(e) => setMinRet(e.target.value === '' ? null : Number(e.target.value))}>
              <option value="">All expected returns</option>
              <option value="1">Expected return ≥ 1%</option>
              <option value="1.5">Expected return ≥ 1.5%</option>
              <option value="2">Expected return ≥ 2%</option>
            </select>
            <span className="legend"><i className="sw tier1" />≥ 1% <i className="sw tier2" />≥ 1.5% <i className="sw tier3" />≥ 2%</span>
            <label className="check"><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />Show unranked (insufficient evidence)</label>
          </div>
          <div className="tableWrap">
            <table>
              <thead><tr>
                <th>#</th><th>Symbol</th><th>Prev close</th><th>Latest</th><th>Exp. close</th><th>Exp. return</th>
                {isPost && <th>From open</th>}<th>P(up)</th><th>90% interval</th><th>Data</th><th>Main factors</th><th></th>
              </tr></thead>
              <tbody>
                {rows.map((r) => (
                  <Fragment key={r.yahoo_symbol}>
                    <tr className={`${retTier(r.expected_return_pct)} ${open === r.yahoo_symbol ? 'sel' : ''}`} onClick={() => setOpen(open === r.yahoo_symbol ? null : r.yahoo_symbol)}>
                      <td>{r.rank ?? '—'}</td>
                      <td><b>{r.symbol}</b><small className="sub">{r.name}</small></td>
                      <td>{inr(r.previous_close)}<small className="sub">{r.previous_close_date}</small></td>
                      <td>{r.latest_price ? <>{inr(r.latest_price)}<small className="sub">{ts(r.latest_price_ts_ist)}</small></> : <small className="muted">not observed</small>}</td>
                      <td>{inr(r.expected_close)}<small className="sub">{inr(r.expected_close_low)} – {inr(r.expected_close_high)}</small></td>
                      <td className={cls(r.expected_return_pct)}><b>{pct(r.expected_return_pct, 2)}</b></td>
                      {isPost && <td className={cls(r.expected_return_from_open_pct)}>{pct(r.expected_return_from_open_pct, 2)}</td>}
                      <td>{prob(r.prob_positive)}</td>
                      <td>{pct(r.interval_low_pct)} … {pct(r.interval_high_pct)}</td>
                      <td><span className={`badge ${r.data_confidence}`}>{r.data_confidence}</span></td>
                      <td className="factors">{r.main_factors_text || '—'}</td>
                      <td><button className="link" onClick={(e) => { e.stopPropagation(); onOpenStock(r.yahoo_symbol); }}>Details</button></td>
                    </tr>
                    {open === r.yahoo_symbol && (
                      <tr className="detail"><td colSpan={isPost ? 12 : 11}>
                        <div className="detailGrid">
                          <div>
                            <h4>Factors (linear contributions, log-odds)</h4>
                            <ul>{(r.main_factors.supporting || []).map((f) => <li key={f.feature} className="pos">+ {f.label} <small>({num(f.value, 4)}; {num(f.log_odds_contribution, 3)})</small></li>)}
                              {(r.main_factors.opposing || []).map((f) => <li key={f.feature} className="neg">− {f.label} <small>({num(f.value, 4)}; {num(f.log_odds_contribution, 3)})</small></li>)}</ul>
                            <small className="muted">{r.main_factors.method}</small>
                          </div>
                          <div>
                            <h4>News evidence (not a model input)</h4>
                            {r.catalysts.length ? <ul>{r.catalysts.map((a, i) => (
                              <li key={i}><a href={a.url} target="_blank" rel="noreferrer">{a.title} <ExternalLink size={11} /></a><small className="sub">{a.source} · {ts(a.published_ist)}</small></li>))}</ul>
                              : <p className="muted">{r.catalyst_summary}</p>}
                          </div>
                          <div>
                            <h4>Risk &amp; data quality</h4>
                            <p>{r.risk_warning}</p>
                            {r.data_issues.length > 0 && <ul>{r.data_issues.map((d, i) => <li key={i} className="neg">{d}</li>)}</ul>}
                            <small className="muted">Forecast {ts(r.forecast_timestamp_ist)} · model {r.model_version}</small>
                            <div className="row">
                              <button className="secondary" onClick={() => explainRow(r)}><BrainCircuit size={15} />Explain (Gemini, optional)</button>
                              {r.rank != null && <button className="secondary" onClick={() => onPaper(r)}>Paper trade…</button>}
                            </div>
                            {explain[r.yahoo_symbol] && (
                              <div className="explain">
                                {explain[r.yahoo_symbol].loading ? 'Generating…' : <>
                                  <small className="muted">source: {explain[r.yahoo_symbol].source}</small>
                                  <p>{explain[r.yahoo_symbol].text}</p>
                                  {(explain[r.yahoo_symbol].warnings || []).map((w: string, i: number) => <small key={i} className="neg">{w}</small>)}
                                </>}
                              </div>
                            )}
                          </div>
                        </div>
                      </td></tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
            {rows.length === 0 && <p className="muted pad">No rows match the filters.</p>}
          </div>
          {report.skipped.length > 0 && (
            <details className="pad"><summary>{report.skipped.length} skipped instruments</summary>
              <ul className="cols">{report.skipped.map((s) => <li key={s.ticker}>{s.ticker}: {s.reason}</li>)}</ul></details>
          )}
          <p className="muted small">{report.target_definition}. {report.disclaimer}</p>
        </>
      )}
    </section>
  );
}

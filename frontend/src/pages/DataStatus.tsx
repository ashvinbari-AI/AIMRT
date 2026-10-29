import { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api, post, waitForJob } from '../api';
import { ts } from '../format';

export default function DataStatus() {
  const [d, setD] = useState<any>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const load = () => api('/api/data/status').then(setD).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  async function prepare() {
    setError('');
    try {
      const job = await post('/api/data/prepare');
      await waitForJob(job, (j) => setBusy(`prepare: ${j.message}`));
      await load();
    } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const u = d?.universe || {};
  return (
    <section>
      <div className="toolbar">
        <button onClick={prepare} disabled={!!busy}><RefreshCw size={15} />Refresh data (holidays, universe if &gt;7 days old, daily candles, outcomes)</button>
        <button className="secondary" onClick={load}>Reload</button>
      </div>
      {busy && <div className="notice info">{busy}</div>}
      {error && <div className="notice bad">{error}</div>}
      {d && <>
        <div className="cards">
          <div className="card"><span>Provider</span><b>{d.provider}</b><small>{d.provider_notes?.[0]}</small></div>
          <div className="card"><span>Last successful retrieval</span><b>{ts(d.last_successful_fetch?.finished_at_ist)}</b><small>{d.last_successful_fetch?.operation}</small></div>
          <div className="card"><span>Latest observation</span><b>{d.latest_observation ?? '—'}</b><small>expected completed session {d.expected_latest_completed_session}</small></div>
          <div className={d.stale_count ? 'card warnCard' : 'card'}><span>Stale universe instruments</span><b>{d.stale_count}</b><small>of {d.instruments_cached} cached</small></div>
          <div className="card"><span>Session phase</span><b>{d.session_phase}</b><small>calendar: {d.calendar?.source === 'none' ? 'weekends only' : 'NSE holiday-master'} {d.calendar?.years_covered?.join(', ')}</small></div>
        </div>
        {d.calendar?.warning && <div className="notice warn">{d.calendar.warning}</div>}
        <div className="grid2">
          <div className="panel">
            <h3>Universe</h3>
            <p className="small">Built {ts(u.built_at_ist)} · {u.candidates_eq_series} NSE EQ-series candidates · provider returned {u.data_returned} · <b>{u.selected} selected</b></p>
            <table className="kv"><tbody>{Object.entries(u.excluded_counts || {}).map(([k, v]) => <tr key={k}><td>excluded: {k}</td><td>{String(v)}</td></tr>)}</tbody></table>
            <p className="small muted">Rules: {JSON.stringify(u.rules)}. {u.note}</p>
          </div>
          <div className="panel">
            <h3>Benchmarks</h3>
            <table className="kv"><tbody>{(d.benchmarks || []).map((b: any) => <tr key={b.yahoo_symbol}><td>{b.yahoo_symbol}</td><td>last {b.last_observation} · retrieved {ts(b.retrieved_at_ist)}</td></tr>)}</tbody></table>
            <h3>Last scheduled/manual run</h3>
            <pre className="pre">{JSON.stringify(d.last_run, null, 2)}</pre>
          </div>
        </div>
        {d.stale_instruments?.length > 0 && <div className="panel"><h3>Stale instruments</h3>
          <ul className="cols">{d.stale_instruments.map((s: any) => <li key={s.ticker}>{s.ticker}: {s.last_observation}</li>)}</ul></div>}
        <div className="panel">
          <h3>Recent provider fetches</h3>
          <div className="tableWrap"><table><thead><tr><th>Finished</th><th>Operation</th><th>OK</th><th>Requested</th><th>Returned</th><th>Latest observation</th><th>Error</th></tr></thead>
            <tbody>{d.recent_fetches.map((f: any) => <tr key={f.id}><td>{ts(f.finished_at_ist)}</td><td>{f.operation}</td><td>{f.ok ? 'yes' : 'no'}</td><td>{f.n_requested}</td>
              <td>{f.n_returned}</td><td>{f.latest_observation}</td><td className="neg">{f.error}</td></tr>)}</tbody></table></div>
        </div>
        <div className="panel">
          <h3>Background jobs</h3>
          <div className="tableWrap"><table><thead><tr><th>Started</th><th>Kind</th><th>Status</th><th>Message</th></tr></thead>
            <tbody>{d.jobs.map((j: any) => <tr key={j.id}><td>{ts(j.started_at_ist)}</td><td>{j.kind}</td><td>{j.status}</td><td>{j.message}</td></tr>)}</tbody></table></div>
        </div>
      </>}
    </section>
  );
}

import { useEffect, useState } from 'react';
import { Search } from 'lucide-react';
import { CartesianGrid, ComposedChart, Area, Line, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend, ReferenceLine } from 'recharts';
import { api } from '../api';
import { cls, fpct, inr, num, pct, prob, ts } from '../format';

const TECH = ['f_r1', 'f_r5', 'f_r20', 'f_rsi14', 'f_macd', 'f_atr14_pct', 'f_vol20', 'f_sma20_gap', 'f_sma50_gap', 'f_relvol1', 'f_dist_high20'];

export default function StockDetail({ symbol, onSymbol }: { symbol: string; onSymbol: (s: string) => void }) {
  const [input, setInput] = useState(symbol);
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setInput(symbol);
    if (!symbol) return;
    setLoading(true); setError('');
    api(`/api/stock/${encodeURIComponent(symbol)}`).then(setData).catch((e) => { setData(null); setError(e.message); }).finally(() => setLoading(false));
  }, [symbol]);

  const f = data?.latest_forecast;
  const rel = data?.holdout_reliability;
  return (
    <section>
      <form className="toolbar" onSubmit={(e) => { e.preventDefault(); onSymbol(input.trim().toUpperCase()); }}>
        <label className="search"><Search size={15} /><input value={input} onChange={(e) => setInput(e.target.value)} placeholder="NSE symbol e.g. RELIANCE" /></label>
        <button type="submit">Load</button>
      </form>
      {loading && <div className="notice info">Loading…</div>}
      {error && <div className="notice bad">{error}</div>}
      {!symbol && <p className="muted">Pick a stock from Daily Predictions or type an NSE symbol.</p>}
      {data && (
        <>
          <h2>{data.meta.symbol} <small className="muted">{data.meta.name} · {data.ticker} · last candle {data.last_candle_date}</small></h2>
          <div className="grid2">
            <div className="panel">
              <h3>Daily close (last 250 sessions)</h3>
              <ResponsiveContainer width="100%" height={280}>
                <ComposedChart data={data.history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f6e3d2" />
                  <XAxis dataKey="date" minTickGap={40} tick={{ fontSize: 11 }} />
                  <YAxis domain={['auto', 'auto']} tick={{ fontSize: 11 }} width={60} />
                  <Tooltip />
                  <Line type="monotone" dataKey="close" stroke="#ea580c" dot={false} strokeWidth={1.8} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
            <div className="panel">
              <h3>Latest forecast</h3>
              {f ? (
                <table className="kv"><tbody>
                  <tr><td>Target session</td><td>{f.target_session} ({f.mode})</td></tr>
                  <tr><td>Rank</td><td>{f.rank ?? 'not ranked'}</td></tr>
                  <tr><td>Previous close</td><td>{inr(f.previous_close)} ({f.previous_close_date})</td></tr>
                  <tr><td>Expected return</td><td className={cls(f.expected_return_pct)}>{pct(f.expected_return_pct)}</td></tr>
                  <tr><td>Expected close</td><td>{inr(f.expected_close)} (90%: {inr(f.expected_close_low)} – {inr(f.expected_close_high)})</td></tr>
                  <tr><td>P(close &gt; prev close)</td><td>{prob(f.prob_positive)}</td></tr>
                  <tr><td>Data confidence</td><td><span className={`badge ${f.data_confidence}`}>{f.data_confidence}</span></td></tr>
                  <tr><td>Model</td><td>{f.model_version} ({f.model_status})</td></tr>
                  <tr><td>Forecast time</td><td>{ts(f.forecast_timestamp_ist)}</td></tr>
                </tbody></table>
              ) : <p className="muted">Not in the latest report.</p>}
              <h3>Technical features (completed candles)</h3>
              <table className="kv"><tbody>
                {TECH.map((k) => <tr key={k}><td>{data.technical_labels[k] || k}</td>
                  <td>{k === 'f_rsi14' || k === 'f_relvol1' ? num(data.technical[k], 2) : fpct(data.technical[k], 2)}</td></tr>)}
              </tbody></table>
            </div>
          </div>
          <div className="panel">
            <h3>Forecast vs actual — chronological holdout (out-of-sample)</h3>
            {rel?.available ? (
              <>
                <p className="small">Holdout {rel.period[0]} → {rel.period[1]}, {rel.n} forecasts · directional accuracy {prob(rel.directional_accuracy)} ·
                  MAE {num(rel.mae_pct, 2)}% · Brier {num(rel.brier, 4)} · 90% interval coverage {prob(rel.interval_coverage)}</p>
                <ResponsiveContainer width="100%" height={260}>
                  <ComposedChart data={rel.series}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f6e3d2" />
                    <XAxis dataKey="date" minTickGap={40} tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} unit="%" width={50} />
                    <Tooltip />
                    <Legend />
                    <ReferenceLine y={0} stroke="#999" />
                    <Area dataKey="hi_pct" name="interval high" stroke="none" fill="#ffe2c6" />
                    <Area dataKey="lo_pct" name="interval low" stroke="none" fill="#ffffff" />
                    <Line dataKey="actual_pct" name="actual %" stroke="#b5452f" dot={false} strokeWidth={1.2} />
                    <Line dataKey="expected_pct" name="expected %" stroke="#ea580c" dot={false} strokeWidth={1.8} />
                  </ComposedChart>
                </ResponsiveContainer>
                <small className="muted">Source: {rel.source_file}. These are historical out-of-sample predictions from the pre-open model.</small>
              </>
            ) : <p className="muted">No holdout predictions for this stock (not in the training universe or model not trained yet).</p>}
          </div>
          <div className="panel">
            <h3>Live forecast history</h3>
            {data.forecast_history.length ? (
              <div className="tableWrap"><table>
                <thead><tr><th>Target</th><th>Mode</th><th>Rank</th><th>Expected</th><th>P(up)</th><th>Interval</th><th>Actual</th><th>Inside interval</th></tr></thead>
                <tbody>{data.forecast_history.map((h: any, i: number) => (
                  <tr key={i}><td>{h.target_session}</td><td>{h.mode}</td><td>{h.rank ?? '—'}</td>
                    <td className={cls(h.expected_return_pct)}>{pct(h.expected_return_pct)}</td><td>{prob(h.prob_positive)}</td>
                    <td>{pct(h.interval_low_pct)} … {pct(h.interval_high_pct)}</td>
                    <td className={cls(h.actual_return_pct)}>{h.actual_return_pct == null ? 'pending' : pct(h.actual_return_pct)}</td>
                    <td>{h.actual_return_pct == null ? '—' : (h.actual_return_pct >= h.interval_low_pct && h.actual_return_pct <= h.interval_high_pct ? 'yes' : 'no')}</td></tr>))}
                </tbody></table></div>
            ) : <p className="muted">No stored live forecasts yet.</p>}
          </div>
        </>
      )}
    </section>
  );
}

import { Fragment, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Brain, CheckCircle2, XCircle } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api';
import { day as fmtDay, pct } from '../format';

interface DayRow {
  date: string; shares: number; predicted_up: number; predicted_down: number; actually_up: number; actually_down: number;
  right: number; right_pct: number; avg_pct: number; top10_pct: number; bottom10_pct: number; top10_vs_avg: number;
}
interface Money { status?: string; daily_bars?: any; real_prices?: { ok: boolean; sessions: number; net_per_day_pct: number; win_days: number; entry: string } }
interface Summary {
  days: number; first_day: string; last_day: string; forecasts: number; right_pct: number; always_up_right_pct: number;
  always_down_right_pct: number; days_more_right_than_wrong: number; predicted_up_right_pct: number | null;
  predicted_down_right_pct: number | null; top10_avg_pct: number; bottom10_avg_pct: number; avg_share_pct: number;
  top10_beat_avg_days: number; money: Money;
}
interface DetailRow { rank: number; symbol: string; name: string; predicted_pct: number; actual_pct: number; predicted: string; actual: string; right: boolean }

function Mark({ ok, text }: { ok: boolean; text: string }) {
  return <span className={ok ? 'up' : 'down'}>{ok ? <CheckCircle2 size={14} /> : <XCircle size={14} />} {ok ? 'right' : 'wrong'}
    <small className="sub">{text}</small></span>;
}

const ACTION_TEXT: Record<string, string> = {
  daily_refit: "Learned from today's results (models refitted with the newest data)",
  full_retrain: 'Live results had drifted: full retrain and new 2-year test',
};

/** Self-learning: health of live results vs the backtest, and what the evening job did each day. */
function LearningPanel({ health }: { health: any }) {
  const modes = health?.modes || {};
  const log: any[] = [...(health?.learning_log || [])].reverse().slice(0, 7);
  return (
    <div className="panel">
      <h3><Brain size={18} /> Self-learning</h3>
      <p className="muted small">Every trading evening (7 pm) the system grades the day's forecasts, checks whether live results are as good as
        the backtest, and retrains on the new data. If live results get worse, it automatically does a full retrain and re-test.</p>
      <div className="tiles">
        {(['preopen', 'postopen'] as const).map((m) => {
          const h = modes[m];
          const tone = h?.status === 'ok' ? 'up' : h?.status === 'warning' ? 'down' : 'muted';
          return (
            <div className="tile" key={m}><span>{m === 'preopen' ? '09:00 forecast' : '09:20 forecast'} health</span>
              <b className={tone}>{h?.status === 'ok' ? 'Working as tested' : h?.status === 'warning' ? 'Worse than tested' : 'Too early to judge'}</b>
              <small>{h?.message || 'No graded days yet.'}</small></div>);
        })}
      </div>
      {log.length > 0 && <ul className="small">{log.map((l, i) => (
        <li key={i}>{fmtDay(l.at_ist?.slice(0, 10))}: {ACTION_TEXT[l.action] || l.action || 'graded only'} · {l.graded ?? 0} report(s) graded</li>))}</ul>}
    </div>
  );
}

/** The walk-forward backtest, day by day: what the model said each morning and what really happened. */
export default function PastResults() {
  const [mode, setMode] = useState<'preopen' | 'postopen'>('preopen');
  const [data, setData] = useState<{ status: string; message?: string; summary?: Summary; days?: DayRow[] } | null>(null);
  const [live, setLive] = useState<any[]>([]);
  const [health, setHealth] = useState<any>(null);
  const [nDays, setNDays] = useState(30);
  const [open, setOpen] = useState<string | null>(null);
  const [detail, setDetail] = useState<DetailRow[] | null>(null);
  const [dtab, setDtab] = useState<'up' | 'down'>('up');
  const [error, setError] = useState('');

  useEffect(() => {
    setData(null); setOpen(null); setError('');
    api(`/api/backtest/daily?mode=${mode}`).then(setData).catch((e) => setError(e.message));
  }, [mode]);
  useEffect(() => { api('/api/accuracy/history').then((r) => setLive(r.rows || [])).catch(() => setLive([])); }, []);
  useEffect(() => { api('/api/model/health').then(setHealth).catch(() => setHealth(null)); }, []);

  async function openDay(d: string) {
    if (open === d) { setOpen(null); return; }
    setOpen(d); setDetail(null); setDtab('up');
    try { setDetail((await api(`/api/backtest/day/${d}?mode=${mode}`)).rows); } catch { setDetail([]); }
  }

  const s = data?.summary;
  const days = useMemo(() => [...(data?.days || [])].reverse(), [data]);
  const real = s?.money?.real_prices;
  const basis = mode === 'postopen' ? 'from the open to the close' : 'from the previous close to the close';
  const shown = (detail || []).filter((r) => r.predicted === dtab);

  return (
    <section className="home">
      <div className="hero">
        <div>
          <h2>Past results: would this system have worked?</h2>
          <p>Every row below is a <b>test day in the past</b>. For each day the model was trained only on data from
            <b> before</b> that morning, made its forecast for every share, and was then checked against what really happened.
            This is how you check a system before risking money.</p>
        </div>
        <div className="seg">
          <button className={mode === 'preopen' ? 'segBtn on' : 'segBtn'} onClick={() => setMode('preopen')}>09:00 morning forecast</button>
          <button className={mode === 'postopen' ? 'segBtn on' : 'segBtn'} onClick={() => setMode('postopen')}>09:20 after-open forecast</button>
        </div>
      </div>
      {error && <div className="notice bad">{error}</div>}
      {data?.status === 'none' && <div className="notice info">{data.message}</div>}
      {!data && !error && <p className="muted">Loading 2 years of test results…</p>}

      {s && <>
        <div className="trust trust-bad">
          <AlertTriangle size={22} />
          <div>
            <b>Would it have made money? {real?.ok && real.net_per_day_pct > 0 ? 'Yes, a little.' : 'No.'}</b>
            {real?.ok ? <p>Buying the model's top 10 shares at the {real.entry} and selling at 3:30 pm, using real prices over the last
              {' '}{real.sessions} trading days, returned <b>{pct(real.net_per_day_pct)} per day</b> after brokerage and taxes, and made money on
              {' '}only {Math.round(real.win_days * 100)}% of days. With ₹1,00,000 that is about
              {' '}<b>₹{Math.round(Math.abs(real.net_per_day_pct) * 1000).toLocaleString('en-IN')} {real.net_per_day_pct < 0 ? 'lost' : 'gained'} per day</b>.
              The model is better than guessing at <i>ranking</i> shares, but not by enough to beat trading costs.</p>
              : <p>No real-price check is available yet.</p>}
          </div>
        </div>

        <div className="tiles">
          <div className="tile"><span>Test period</span><b>{s.days} trading days</b>
            <small>{fmtDay(s.first_day)} to {fmtDay(s.last_day)} · {s.forecasts.toLocaleString('en-IN')} forecasts</small></div>
          <div className="tile"><span>Up/down right</span><b>{s.right_pct.toFixed(1)}%</b>
            <small>A coin toss is 50%. Always saying "down" would have been right {s.always_down_right_pct.toFixed(1)}%.</small></div>
          <div className="tile"><span>When it said "down"</span><b>{s.predicted_down_right_pct?.toFixed(1)}% really fell</b>
            <small>When it said "up": {s.predicted_up_right_pct?.toFixed(1)}% really rose</small></div>
          <div className="tile"><span>Top 10 vs average share</span><b className="up">{pct(s.top10_avg_pct - s.avg_share_pct)}</b>
            <small>per day, {basis}; better on {s.top10_beat_avg_days} of {s.days} days. You cannot buy at yesterday's close, so this is not profit.</small></div>
        </div>

        <LearningPanel health={health} />

        <div className="panel">
          <h3>% of forecasts right, each day</h3>
          <p className="muted small">Above the dashed 50% line = better than a coin toss that day. Hover to see the day.</p>
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <LineChart data={data!.days} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#f0edf7" vertical={false} />
                <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#7a7391' }} minTickGap={60} tickLine={false} axisLine={{ stroke: '#e2dcf2' }} />
                <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tick={{ fontSize: 11, fill: '#7a7391' }} tickLine={false} axisLine={false} unit="%" width={44} />
                <ReferenceLine y={50} stroke="#7a7391" strokeDasharray="4 4" label={{ value: 'coin toss 50%', position: 'insideTopRight', fontSize: 11, fill: '#7a7391' }} />
                <Tooltip formatter={(v: number) => [`${v.toFixed(1)}% right`, '']} labelFormatter={(l: string) => fmtDay(l)} separator="" />
                <Line type="monotone" dataKey="right_pct" stroke="#6d28d9" strokeWidth={2} dot={false} activeDot={{ r: 5 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3>Day by day (latest first)</h3>
          <p className="muted small">Click a day to see every share: what the model predicted and what really happened.</p>
          <div className="tableWrap">
            <table>
              <thead><tr><th>Day</th><th>Predicted up / down</th><th>Really went up / down</th><th>Forecasts right</th>
                <th>Top 10 picks</th><th>Average share</th></tr></thead>
              <tbody>
                {days.slice(0, nDays).map((d) => (<Fragment key={d.date}>
                  <tr className={open === d.date ? 'sel clickable' : 'clickable'} onClick={() => openDay(d.date)}>
                    <td><b>{fmtDay(d.date)}</b></td>
                    <td><span className="up">{d.predicted_up} up</span> / <span className="down">{d.predicted_down} down</span></td>
                    <td><span className="up">{d.actually_up} up</span> / <span className="down">{d.actually_down} down</span></td>
                    <td>{d.right_pct >= 50 ? <CheckCircle2 size={14} className="up" /> : <XCircle size={14} className="down" />}
                      {' '}{d.right} of {d.shares} ({d.right_pct.toFixed(0)}%)</td>
                    <td className={d.top10_pct >= 0 ? 'up' : 'down'}>{pct(d.top10_pct)}</td>
                    <td className={d.avg_pct >= 0 ? 'up' : 'down'}>{pct(d.avg_pct)}</td>
                  </tr>
                  {open === d.date && (
                    <tr className="detail"><td colSpan={6}>
                      {!detail ? <p className="muted">Loading…</p> : <>
                        <div className="seg" style={{ marginBottom: 8, width: 'fit-content' }}>
                          <button className={dtab === 'up' ? 'segBtn on' : 'segBtn'} onClick={() => setDtab('up')}>Predicted UP ({detail.filter((r) => r.predicted === 'up').length})</button>
                          <button className={dtab === 'down' ? 'segBtn on' : 'segBtn'} onClick={() => setDtab('down')}>Predicted DOWN ({detail.filter((r) => r.predicted === 'down').length})</button>
                        </div>
                        <p className="small">Right: <b>{shown.filter((r) => r.right).length}</b> · Wrong: <b>{shown.filter((r) => !r.right).length}</b></p>
                        <div className="tableWrap" style={{ maxHeight: 360 }}>
                          <table>
                            <thead><tr><th>Rank</th><th>Share</th><th>Predicted</th><th>Really</th><th>Result</th></tr></thead>
                            <tbody>{shown.map((r) => (
                              <tr key={r.symbol}>
                                <td>{r.rank}</td><td><b>{r.symbol}</b><small className="sub">{r.name}</small></td>
                                <td className={r.predicted_pct >= 0 ? 'up' : 'down'}>{pct(r.predicted_pct)}</td>
                                <td className={r.actual_pct >= 0 ? 'up' : 'down'}>{pct(r.actual_pct)}</td>
                                <td>{r.right ? <span className="up"><CheckCircle2 size={14} /> right</span> : <span className="down"><XCircle size={14} /> wrong</span>}</td>
                              </tr>))}
                            </tbody>
                          </table>
                        </div>
                      </>}
                    </td></tr>
                  )}
                </Fragment>))}
              </tbody>
            </table>
          </div>
          {days.length > nDays && <button className="secondary more" onClick={() => setNDays(nDays + 60)}>
            Show older days ({days.length - nDays} more)</button>}
        </div>
      </>}

      <div className="panel">
        <h3>Live track record (real reports, after the fact)</h3>
        <p className="muted small">Every morning report is graded automatically after the market closes. This is the real-world check:
          trust it only after 20 to 60 days of results.</p>
        {live.length === 0 ? <p className="muted">No graded reports yet.</p> : (
          <div className="tableWrap">
            <table>
              <thead><tr><th>Day</th><th>Report</th><th>Predicted up</th><th>Really up</th><th>Direction right</th>
                <th>Market call</th><th>Share ranking</th><th>Top 10</th><th>Average share</th><th></th></tr></thead>
              <tbody>{[...live].reverse().map((r) => (<Fragment key={r.report_id}>
                <tr>
                  <td><b>{fmtDay(r.target_session)}</b></td><td>{r.mode === 'postopen' ? '09:20' : '09:00'}</td>
                  <td>{Math.round(r.share_predicted_up * 100)}%</td><td>{Math.round(r.share_actually_up * 100)}%</td>
                  <td>{(r.hit_rate * 100).toFixed(0)}%</td>
                  <td>{r.market_call_right == null ? '—' : <Mark ok={!!r.market_call_right}
                    text={`said ${pct(r.market_pred_pct)}, was ${pct(r.nifty_actual_pct)}`} />}</td>
                  <td>{r.ranking_ic == null ? '—' : <Mark ok={r.ranking_ic > 0}
                    text={`top 10 ${pct(r.top10_vs_avg_pct)} vs avg`} />}</td>
                  <td className={r.top10_ret_pct >= 0 ? 'up' : 'down'}>{pct(r.top10_ret_pct)}</td>
                  <td className={r.universe_ret_pct >= 0 ? 'up' : 'down'}>{pct(r.universe_ret_pct)}</td>
                  <td className="muted small">{r.final ? 'final' : 'provisional'}</td>
                </tr>
                {r.verdict && <tr className="detail"><td colSpan={10} className="small">{r.verdict}</td></tr>}
              </Fragment>))}
              </tbody>
            </table>
          </div>)}
      </div>
    </section>
  );
}

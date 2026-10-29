import { useEffect, useState } from 'react';
import { CartesianGrid, Line, ResponsiveContainer, Scatter, ComposedChart, Tooltip, XAxis, YAxis, Legend } from 'recharts';
import { api, post, waitForJob } from '../api';
import { num, pct, prob, STATUS_LABEL, ts } from '../format';

function MetricsTable({ wf }: { wf: Record<string, any> }) {
  return (
    <div className="tableWrap"><table>
      <thead><tr><th>Model</th><th>Forecasts</th><th>MAE</th><th>RMSE</th><th>Directional acc.</th><th>Brier</th><th>Brier skill</th>
        <th>90% coverage</th><th>Top-k precision</th><th>Top-k mean return</th><th>vs universe</th><th>vs NIFTY</th><th>Open→close net</th></tr></thead>
      <tbody>{Object.entries(wf).map(([k, r]: [string, any]) => r && r.top_k ? (
        <tr key={k}><td><b>{k}</b></td><td>{r.n_forecasts?.toLocaleString()}</td><td>{num(r.mae_pct, 3)}%</td><td>{num(r.rmse_pct, 3)}%</td>
          <td>{prob(r.directional_accuracy)}</td><td>{num(r.brier, 5)}</td><td>{num(r.brier_skill_score, 4)}</td><td>{prob(r.interval_coverage)}</td>
          <td>{prob(r.top_k.precision_at_k)}</td><td>{pct(r.top_k.mean_actual_ret_pct, 3)}</td><td>{pct(r.top_k.mean_excess_vs_universe_pct, 3)}</td>
          <td>{pct(r.top_k.mean_excess_vs_nifty_pct, 3)}</td><td>{pct(r.top_k.sim_open_to_close_net_mean_pct, 3)}</td></tr>) : null)}
      </tbody></table></div>
  );
}

function Calibration({ bins }: { bins: any[] }) {
  const data = bins.map((b) => ({ predicted: b.mean_predicted, observed: b.observed_positive_rate, n: b.n }));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <ComposedChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#f6e3d2" />
        <XAxis type="number" dataKey="predicted" domain={[0, 1]} tick={{ fontSize: 11 }} name="predicted" />
        <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} width={40} />
        <Tooltip formatter={(v: any) => num(v, 3)} />
        <Legend />
        <Line data={[{ predicted: 0, observed: 0 }, { predicted: 1, observed: 1 }]} dataKey="observed" name="perfect calibration" stroke="#aaa" dot={false} strokeDasharray="4 4" />
        <Scatter dataKey="observed" name="observed positive rate" fill="#ea580c" />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function Breakdowns({ b }: { b: any }) {
  if (!b) return null;
  return (
    <div className="tableWrap"><table>
      <thead><tr><th>Group</th><th>Segment</th><th>n</th><th>Directional acc.</th><th>Brier</th><th>Mean actual</th><th>Top-k excess</th></tr></thead>
      <tbody>{Object.entries(b).flatMap(([g, segs]: [string, any]) => Object.entries(segs).map(([s, r]: [string, any]) => (
        <tr key={g + s}><td>{g}</td><td>{s}</td><td>{r.n}</td><td>{prob(r.directional_accuracy)}</td><td>{num(r.brier, 4)}</td>
          <td>{pct(r.mean_actual_ret_pct, 3)}</td><td>{pct(r.top_k_mean_excess_pct, 3)}</td></tr>)))}
      </tbody></table></div>
  );
}

function ModeBlock({ name, m }: { name: string; m: any }) {
  if (!m) return <div className="panel"><h3>{name}</h3><p className="muted">No trained model yet. Run training.</p></div>;
  const ev = m.evaluation || {};
  const h = ev.holdout || m.metrics?.holdout;
  const s = ev.sanity_shuffled_target || m.metrics?.sanity;
  return (
    <div className="panel">
      <h3>{name} <span className={`pill status-${m.status}`}>{STATUS_LABEL[m.status] || m.status}</span></h3>
      <p className="small">{m.metrics?.status_text}</p>
      <p className="small">Active model <b>{m.version}</b> ({m.model_type}), trained {ts(m.trained_at_ist)} on {m.train_start} → {m.train_end} ({m.n_rows?.toLocaleString()} rows) ·
        ranking policy <b>{m.policy}</b>. {ev.selection_reason}</p>
      <h4>Walk-forward (expanding window, {ev.folds?.length ?? '?'} folds, retrain every ~quarter)</h4>
      {ev.walk_forward && <MetricsTable wf={ev.walk_forward} />}
      <h4>Final chronological holdout {h?.period ? `(${h.period[0]} → ${h.period[1]})` : ''} — evaluated once</h4>
      {h && <MetricsTable wf={{ [`${m.model_type} (policy ${m.policy})`]: h }} />}
      {h?.top_k && <p className="small">Simulation: {h.top_k.sim_note} Hit rate {prob(h.top_k.sim_open_to_close_net_hit_rate)}, cumulative {pct(h.top_k.sim_cumulative_net_pct, 1)},
        assumed round-trip cost {h.round_trip_cost_pct_assumed}%.</p>}
      <div className="grid2">
        <div><h4>Probability calibration (holdout)</h4>{h?.calibration && <Calibration bins={h.calibration} />}</div>
        <div><h4>Integrity checks</h4>
          <ul className="checks">
            <li className={ev.lookahead_truncation_test?.passed ? 'pos' : 'neg'}>Truncation look-ahead test: {ev.lookahead_truncation_test?.passed ? 'passed' : 'FAILED'} ({ev.lookahead_truncation_test?.rows_checked} rows, max diff {num(ev.lookahead_truncation_test?.max_discrepancy, 8)})</li>
            <li className={ev.point_in_time_audit?.passed ? 'pos' : 'neg'}>Point-in-time timestamp audit: {ev.point_in_time_audit?.passed ? 'passed' : 'FAILED'}</li>
            <li className={ev.leakage_screen?.passed ? 'pos' : 'neg'}>Leakage correlation screen (vs {ev.leakage_screen?.screened_against}): {ev.leakage_screen?.passed ? 'passed' : 'flagged ' + JSON.stringify(ev.leakage_screen?.flagged)} (max |ρ| {num(ev.leakage_screen?.max_abs_corr, 3)} {ev.leakage_screen?.max_feature})</li>
            <li className={s?.passed ? 'pos' : 'neg'}>Shuffled-target control: Brier skill {num(s?.shuffled_target_brier_skill, 5)}, directional {prob(s?.shuffled_target_directional_accuracy)} ({s?.passed ? 'no spurious skill' : 'SUSPICIOUS'})</li>
            <li>Usable rows {ev.usable_rows?.toLocaleString()} · excluded {ev.excluded_rows?.toLocaleString()} · sessions {ev.n_sessions}</li>
          </ul>
        </div>
      </div>
      <h4>Holdout by market regime and liquidity</h4>
      <Breakdowns b={h?.breakdowns} />
      {ev.limitations && <><h4>Known limitations</h4><ul className="small">{ev.limitations.map((l: string, i: number) => <li key={i}>{l}</li>)}</ul></>}
    </div>
  );
}

export default function Evaluation() {
  const [m, setM] = useState<any>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const load = () => api('/api/model/metrics').then(setM).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  async function run(path: string, body: any = {}) {
    setError('');
    try {
      const job = await post(path, body);
      setBusy(`${job.kind}: ${job.message}`);
      const done = await waitForJob(job, (j) => setBusy(`${j.kind}: ${j.message}`), 4000);
      if (done.status !== 'done') setError(`${done.kind} ${done.status}: ${done.message}`);
      await load();
    } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const ov = m?.overnight;
  const lt = m?.live_tracking;
  return (
    <section>
      <div className="toolbar">
        <button onClick={() => run('/api/model/train')} disabled={!!busy}>Retrain + re-evaluate (≈7 min)</button>
        <button className="secondary" onClick={() => run('/api/backtest/overnight')} disabled={!!busy}>Run next-session (overnight) backtest</button>
      </div>
      {busy && <div className="notice info">{busy}</div>}
      {error && <div className="notice bad">{error}</div>}
      <div className="notice warn">Metrics below are computed only on out-of-sample periods. Past performance does not predict future results; a positive backtest is not a guarantee.</div>
      {m && <>
        <ModeBlock name="Pre-open model (09:00 forecast)" m={m.preopen} />
        <ModeBlock name="Post-open model (09:20 update)" m={m.postopen} />
        <div className="panel">
          <h3>Next-session (overnight) model — separate target {ov && <span className={`pill status-${ov.status}`}>{STATUS_LABEL[ov.status] || ov.status}</span>}</h3>
          {ov ? <>
            <p className="small">{ov.target_definition}. {ov.trade_simulation}. Generated {ts(ov.generated_at_ist)}.</p>
            {ov.walk_forward && <MetricsTable wf={ov.walk_forward} />}
            <h4>Holdout</h4>{ov.holdout && <MetricsTable wf={{ [ov.chosen_model]: ov.holdout }} />}
            <small className="muted">“Open→close net” here is the close-to-next-close return after delivery charges.</small>
          </> : <p className="muted">Not run yet.</p>}
        </div>
        <div className="panel">
          <h3>Live forecast tracking</h3>
          {lt?.n ? <div className="tableWrap"><table><thead><tr><th>Mode</th><th>n</th><th>MAE</th><th>Directional</th><th>Brier</th><th>Coverage</th><th>Top-k n</th><th>Top-k mean actual</th><th>Top-k precision</th></tr></thead>
            <tbody>{Object.entries(lt.by_mode).map(([k, r]: [string, any]) => <tr key={k}><td>{k}</td><td>{r.n}</td><td>{num(r.mae_pct, 3)}%</td><td>{prob(r.directional_accuracy)}</td>
              <td>{num(r.brier, 4)}</td><td>{prob(r.interval_coverage)}</td><td>{r.top_k_n}</td><td>{pct(r.top_k_mean_actual_pct, 3)}</td><td>{prob(r.top_k_precision)}</td></tr>)}</tbody></table></div>
            : <p className="muted">{lt?.message || 'No realised outcomes yet.'}</p>}
        </div>
      </>}
    </section>
  );
}


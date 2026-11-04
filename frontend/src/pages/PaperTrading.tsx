import { useEffect, useState } from 'react';
import { api, post } from '../api';
import { cls, inr, pct, prob, ts } from '../format';
import type { ForecastRow } from '../types';

export default function PaperTrading({ prefill, onConsumed }: { prefill: ForecastRow | null; onConsumed: () => void }) {
  const [j, setJ] = useState<any>(null);
  const [error, setError] = useState('');
  const [form, setForm] = useState({ ticker: '', symbol: '', entry: '', stop: '', target: '' });
  const [src, setSrc] = useState<ForecastRow | null>(null);
  const [sizing, setSizing] = useState<any>(null);
  const [check, setCheck] = useState<{ pass: boolean; checks: { rule: string; ok: boolean; detail: string }[] } | null>(null);
  const load = () => api('/api/paper/journal').then(setJ).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  useEffect(() => {
    if (!prefill) return;
    const entry = prefill.latest_price ?? prefill.opening_price ?? prefill.previous_close;
    const lowFrac = Math.min(-0.005, prefill.interval_low_pct / 100 / 2);
    setSrc(prefill);
    setForm({ ticker: prefill.yahoo_symbol, symbol: prefill.symbol, entry: entry.toFixed(2),
      stop: (entry * (1 + lowFrac)).toFixed(2), target: '' });
    setSizing(null);
    onConsumed();
  }, [prefill]);

  async function size() {
    setError(''); setSizing(null); setCheck(null);
    try {
      const sz = await post('/api/paper/size', { entry_price: Number(form.entry), stop_loss: Number(form.stop) });
      setSizing(sz);
      // Risk checklist for exactly this trade (same rules the server enforces on approval).
      setCheck(await post('/api/paper/check', { ticker: form.ticker, entry_price: Number(form.entry), stop_loss: Number(form.stop),
        target_price: form.target ? Number(form.target) : null, quantity: sz.quantity }));
    } catch (e: any) { setError(e.message); }
  }

  async function approve() {
    if (!sizing?.quantity) return;
    const msg = `PAPER-ONLY BUY ${form.symbol} × ${sizing.quantity} @ ₹${form.entry}, stop ₹${form.stop}.\n` +
      `Planned loss at stop incl. estimated costs ≈ ₹${sizing.planned_loss_at_stop_inr}. Gaps/slippage can exceed this.\n\nNo broker order will be sent. Approve?`;
    if (!window.confirm(msg)) return;
    try {
      await post('/api/paper/open', {
        ticker: form.ticker, symbol: form.symbol, entry_price: Number(form.entry), stop_loss: Number(form.stop),
        target_price: form.target ? Number(form.target) : null, quantity: sizing.quantity, manual_approval: true,
        model_version: src?.model_version, data_source: src ? `forecast ${src.mode} ${src.target_session}` : 'manual',
        data_timestamp: src?.latest_price_ts_ist ?? src?.forecast_timestamp_ist, notes: 'Manually approved paper entry',
      });
      setSizing(null); setSrc(null); setForm({ ticker: '', symbol: '', entry: '', stop: '', target: '' });
      await load();
    } catch (e: any) { setError(`Rejected: ${e.message}`); }
  }

  async function close(t: any) {
    const v = window.prompt(`Simulated exit price for ${t.symbol} (₹):`);
    if (v === null) return;
    const price = Number(v);
    if (!(price > 0)) { alert('Enter a positive price.'); return; }
    try { await post(`/api/paper/close/${t.id}`, { exit_price: price }); await load(); }
    catch (e: any) { setError(e.message); }
  }

  const a = j?.account;
  return (
    <section>
      <details className="panel help" open={!j?.trades?.length}>
        <summary><b>What is practice trading and how do I use it?</b></summary>
        <p>Practice trading is <b>pretend trading with pretend money</b> (₹10,000 to start). Nothing is sent to any broker and no real money
          is used. You learn, and you find out honestly whether following the forecasts makes money. <b>Only think about real money
          if this practice account made money over at least 2–3 months.</b></p>
        <ol>
          <li>After 09:20, open <b>Today</b>, click a share in the <b>Gain</b> list, then click <b>“Practice trade (no real money)”</b>.</li>
          <li>Check the boxes below: <b>Share code</b> and <b>Buy price</b> (use the current market price) are filled in for you.
            <b>Stop-loss</b> is the price where you sell to stop a loss.</li>
          <li>Click <b>“Calculate size”</b>. The app tells you how many shares to buy so you never lose more than about 1% of your money on one trade.</li>
          <li>Click <b>“Approve PAPER entry”</b>.</li>
          <li>Before 3:30 pm, click <b>“Close…”</b> in the journal and type the share's current price.</li>
          <li>Your profit or loss <b>after brokerage and taxes</b> appears in the journal and in <b>“Net simulated P&amp;L”</b> at the top.</li>
        </ol>
      </details>
      <div className="notice warn">Paper trading only — this app never sends broker orders. Gaps, slippage and missing data can cause losses larger than the planned ₹ risk.</div>
      {error && <div className="notice bad">{error}</div>}
      {a && <div className="cards">
        <div className="card"><span>Starting capital</span><b>{inr(a.starting_capital_inr)}</b><small>equity {inr(a.equity_inr)}</small></div>
        <div className="card"><span>Risk budget / trade</span><b>{inr(a.risk_budget_per_trade_inr)}</b><small>max {a.max_open_positions} open positions</small></div>
        <div className="card"><span>Cash available</span><b>{inr(a.cash_available_inr)}</b><small>open exposure {inr(a.open_gross_exposure_inr)}</small></div>
        <div className="card"><span>Today realised</span><b className={cls(a.today_realized_pnl_inr)}>{inr(a.today_realized_pnl_inr)}</b><small>daily loss limit {inr(a.daily_loss_limit_inr)}</small></div>
        <div className="card"><span>Net simulated P&amp;L</span><b className={cls(j.net_pnl_inr)}>{inr(j.net_pnl_inr)}</b><small>gross {inr(j.gross_pnl_inr)} · costs {inr(j.estimated_costs_inr)}</small></div>
      </div>}
      <div className="panel">
        <h3>New simulated entry (manual approval)</h3>
        {src && <p className="small">From forecast: <b>{src.symbol}</b> rank {src.rank}, expected {pct(src.expected_return_pct)}, P(up) {prob(src.prob_positive)},
          90% interval {pct(src.interval_low_pct)}…{pct(src.interval_high_pct)}, model {src.model_version}. Entry prefilled from the
          {src.latest_price ? ` latest observed price (${ts(src.latest_price_ts_ist)})` : ' previous close — no live price observed; edit it'}; stop prefilled at half the lower interval bound.</p>}
        <div className="formRow">
          <label>Share code (Ticker)<input value={form.ticker} onChange={(e) => setForm({ ...form, ticker: e.target.value.toUpperCase(), symbol: e.target.value.toUpperCase().replace('.NS', '') })} placeholder="RELIANCE.NS" /></label>
          <label>Buy price ₹<input value={form.entry} onChange={(e) => setForm({ ...form, entry: e.target.value })} /></label>
          <label>Stop-loss ₹ (sell if it falls to)<input value={form.stop} onChange={(e) => setForm({ ...form, stop: e.target.value })} /></label>
          <label>Target ₹ (sell for profit; optional)<input value={form.target} onChange={(e) => setForm({ ...form, target: e.target.value })} /></label>
          <button onClick={size} disabled={!form.ticker || !form.entry || !form.stop}>Calculate size</button>
        </div>
        {sizing && <div className="sizing">
          <p>Quantity <b>{sizing.quantity}</b> · risk/share {inr(sizing.risk_per_share)} · gross value {inr(sizing.gross_value_inr)} ·
            planned loss at stop incl. costs <b>{inr(sizing.planned_loss_at_stop_inr)}</b> (budget {inr(sizing.risk_budget_inr)})</p>
          {sizing.estimated_costs_at_stop && <p className="small muted">Estimated round-trip costs at stop {inr(sizing.estimated_costs_at_stop.total_estimated_cost)}
            (brokerage {inr(sizing.estimated_costs_at_stop.brokerage_estimate)}, STT {inr(sizing.estimated_costs_at_stop.stt_estimate)}, slippage {inr(sizing.estimated_costs_at_stop.slippage_estimate)}). {sizing.estimated_costs_at_stop.disclaimer}</p>}
          {sizing.reason_if_zero && <p className="neg">{sizing.reason_if_zero}</p>}
          {check && <div className={`riskBox ${check.pass ? 'pass' : 'block'}`}>
            <b>{check.pass ? '✅ Risk check: PASS. This trade follows every rule.' : '❌ Risk check: BLOCKED. Fix the red items first.'}</b>
            <ul>{check.checks.map((c) => <li key={c.rule} className={c.ok ? '' : 'bad'}>{c.ok ? '✅' : '❌'} <b>{c.rule}</b>
              <small className="sub">{c.detail}</small></li>)}</ul>
          </div>}
          <button onClick={approve} disabled={!sizing.quantity || (check != null && !check.pass)}>Approve PAPER entry…</button>
        </div>}
      </div>
      <div className="panel">
        <h3>Trade journal</h3>
        <div className="tableWrap"><table>
          <thead><tr><th>Entry time</th><th>Symbol</th><th>Status</th><th>Qty</th><th>Entry</th><th>Stop</th><th>Target</th><th>Planned loss</th>
            <th>Exit</th><th>Gross</th><th>Costs</th><th>Net</th><th>Model / source</th><th></th></tr></thead>
          <tbody>{(j?.trades || []).slice().reverse().map((t: any) => (
            <tr key={t.id}><td>{ts(t.entry_time_ist)}</td><td><b>{t.symbol}</b></td><td>{t.status}</td><td>{t.quantity}</td>
              <td>{inr(t.entry_price)}</td><td>{inr(t.stop_loss)}</td><td>{inr(t.target_price)}</td><td>{inr(t.planned_loss_including_costs_inr)}</td>
              <td>{t.exit_price ? <>{inr(t.exit_price)}<small className="sub">{ts(t.exit_time_ist)}</small></> : '—'}</td>
              <td className={cls(t.gross_pnl_inr)}>{inr(t.gross_pnl_inr)}</td><td>{inr(t.estimated_costs_inr)}</td>
              <td className={cls(t.net_pnl_inr)}><b>{inr(t.net_pnl_inr)}</b></td>
              <td><small>{t.model_version || '—'}<br />{t.data_source}</small></td>
              <td>{t.status === 'OPEN' && <button className="secondary" onClick={() => close(t)}>Close…</button>}</td></tr>))}
          </tbody></table></div>
        {!j?.trades?.length && <p className="muted">No paper trades yet.</p>}
      </div>
    </section>
  );
}

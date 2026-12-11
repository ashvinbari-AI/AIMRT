import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CalendarClock, CheckCircle2, RefreshCw, XCircle, FileSpreadsheet, Search, Star, TrendingDown, TrendingUp } from 'lucide-react';
import { api, withToken } from '../api';
import { day, inr, pct } from '../format';

interface Idea {
  rank: number; symbol: string; name: string; sector?: string | null; price: number; expected_pct: number;
  expected_change_inr: number; expected_price: number; low_price: number; high_price: number; relative_pct: number;
  prob_gain: number; events?: string[]; helped_by?: string[]; held_back_by?: string[];
  past_win_rate?: number; past_avg_pct?: number; rank_group?: string;
  target_stop?: TS | null;
}
interface TS {
  cases: number; target_first: number; stop_first: number; neither: number; median_days_to_target: number | null;
  hold_win_rate?: number; hold_avg_pct?: number; from?: string;
}
// "Loss-making" = the share's own history of buy, hold 20 sessions, sell lost money on average, or won less than half
// the time, or it has under ~2 years of history (new listings). Such shares are left out of the top 10.
const goodHistory = (ts?: TS | null) => !!ts && ts.cases >= 450 && (ts.hold_win_rate ?? 0) >= 0.5 && (ts.hold_avg_pct ?? -1) > 0;
interface Sim {
  avg_per_hold_pct: number; avg_universe_per_hold_pct: number; win_periods: number; per_share_win_rate: number;
  avg_winning_trade_pct: number; avg_losing_trade_pct: number; worst_trade_pct: number; cumulative_pct: number;
  per_year_pct: number; worst_start_cumulative_pct: number; best_start_cumulative_pct: number; max_drawdown_pct: number;
  round_trip_cost_pct: number; years: number;
}
interface SwingReport {
  status?: string; message?: string; generated_at_ist: string; forecast_session: string; hold_sessions: number;
  entry: string; exit: string; rows: Idea[]; buy_day?: string; sell_day?: string; target_pct?: number; stop_pct?: number;
  evaluation: { rank_ic?: number; quarters_ic_above_003?: number; quarters?: number; simulation?: Sim; test_period?: string[];
    target_stop_top1?: TS | null; win_rate_by_rank?: Bucket[] };
}
interface Bucket { bucket: string; win_rate: number; avg_pct: number; median_pct: number }

/** When to buy and sell, and what this share did in its own past with the same plan. */
function PlanBox({ r, H, buy, sell }: { r: Idea; H: number; buy?: string; sell?: string }) {
  const ts = r.target_stop;
  return (
    <div className="reasons">
      <b>Plan for {r.symbol}</b>
      <ul>
        <li>🟢 <b>Buy</b> on {buy ? day(buy) : 'today'} between 3:25 and 3:30 pm, around <b>{inr(r.price)}</b> (delivery / CNC).</li>
        <li>🔴 <b>Sell</b> on <b>{sell ? day(sell) : `trading day ${H}`}</b> at the close, whether it is up or down. Do not sell early:
          {' '}in our 2-year test, selling early at +8% or at a −10% stop-loss turned a profit into a small loss, because the
          {' '}shares that went on to rise the most were sold too soon.</li>
        {ts?.hold_win_rate != null && <li>📜 <b>History</b> (since {ts.from ? day(ts.from) : '—'}, {ts.cases} tries): buying on any day and selling
          {' '}{H} trading days later made money <b>{Math.round(ts.hold_win_rate * 100)}%</b> of the time, average
          {' '}<b className={(ts.hold_avg_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(ts.hold_avg_pct)}</b> after costs.</li>}
      </ul>
    </div>
  );
}

/** "How much will it gain?": the model's guess next to what shares at the same rank really did in the 2-year test. */
function GainBox({ r, b }: { r: Idea; b?: Bucket }) {
  const lo = (r.low_price / r.price - 1) * 100, hi = (r.high_price / r.price - 1) * 100;
  return (
    <div className="reasons">
      <b>How much will it gain?</b> Nobody can know the exact number in advance. What we know:
      <ul>
        <li>Model's guess: <b className={r.expected_pct >= 0 ? 'up' : 'down'}>{pct(r.expected_pct)}</b> ({inr(r.expected_change_inr)} per share).</li>
        {b && <li>Shares ranked {b.bucket} in the 2-year test: <b>half ended above {pct(b.median_pct)}</b> (the usual result),
          {' '}average {pct(b.avg_pct)} (a few big winners pull the average up), and {Math.round(b.win_rate * 100)}% made money after costs.</li>}
        <li>Possible range (9 out of 10 times): <b className="down">{pct(lo, 0)}</b> to <b className="up">{pct(hi, 0)}</b>. Loss is possible on every share.</li>
      </ul>
    </div>
  );
}

/** This share's own history: with a +T% target and a -S% stop-loss, which came first within H sessions? */
function TargetStop({ ts, T, S, H, price }: { ts: TS; T: number; S: number; H: number; price: number }) {
  const pc = (v: number) => `${Math.round(v * 100)}%`;
  return (
    <div className="tsBox">
      <div className="tsHead">🎯 Target <b>{inr(price * (1 + T / 100))}</b> (+{T}%) or 🛑 stop-loss <b>{inr(price * (1 - S / 100))}</b> (−{S}%):
        {' '}what came first within {H} days in this share's past?</div>
      <div className="tsBar" title={`target first ${pc(ts.target_first)}, stop first ${pc(ts.stop_first)}, neither ${pc(ts.neither)}`}>
        <i className="t" style={{ width: pc(ts.target_first) }} /><i className="n" style={{ width: pc(ts.neither) }} />
        <i className="s" style={{ width: pc(ts.stop_first) }} />
      </div>
      <small>🎯 target first <b>{pc(ts.target_first)}</b>{ts.median_days_to_target ? ` (usually in ${ts.median_days_to_target} days)` : ''} ·
        {' '}🛑 stop first <b>{pc(ts.stop_first)}</b> · neither {pc(ts.neither)} · from {ts.cases} past days
        {ts.cases < 500 && <b className="down"> · short history, less reliable</b>}</small>
    </div>
  );
}

interface CheckList {
  buy_day: string; sell_day?: string; finished: boolean; days_held: number | null; hold_sessions: number;
  avg_pct: number | null; up: number; n: number; nifty_pct: number | null; day_avg_pct?: number | null; last_close_day?: string | null;
  picks: { symbol: string; buy_price: number | null; now_price: number | null; move_pct: number | null; expected_pct: number;
    day_pct?: number | null }[];
}
interface CheckRes { status: string; message?: string; checked_at_ist?: string; lists: CheckList[];
  finished?: { lists: number; beat_nifty: number; avg_pct: number | null } }

/** Past lists vs today's prices: how each saved top 10 is really doing. */
function CheckPanel() {
  const [c, setC] = useState<CheckRes | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [open, setOpen] = useState<string | null>(null);
  async function run(refresh: boolean) {
    setBusy(true); setErr('');
    try { setC(await api<CheckRes>(`/api/swing/check${refresh ? '?refresh=true' : ''}`)); } catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  }
  return (
    <div className="panel">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <h3 style={{ margin: 0 }}>Check: my past lists vs today's price</h3>
        <button disabled={busy} onClick={() => run(!!c)}><RefreshCw size={15} className={busy ? 'spin' : ''} />
          {busy ? 'Checking prices…' : c ? 'Check again' : 'Check now'}</button>
      </div>
      <p className="small muted">Every day's top 10 is saved. "Now" is the latest closing price (the sell-day close once the hold is over,
        after costs). You do not need to give a reward by hand: every evening the model learns from these same real prices.</p>
      {err && <div className="notice bad">{err}</div>}
      {c?.status === 'none' && <div className="notice info">{c.message}</div>}
      {c?.finished && c.finished.lists > 0 && <p className="small"><b>Finished lists: {c.finished.lists}</b> · beat NIFTY in {c.finished.beat_nifty}
        {' '}· average <b className={(c.finished.avg_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(c.finished.avg_pct)}</b> per share after costs</p>}
      {c?.lists.map((l) => (
        <div key={l.buy_day} className="checkList">
          <button className="checkHead" onClick={() => setOpen(open === l.buy_day ? null : l.buy_day)}>
            <span><b>Bought {day(l.buy_day)}</b> → sell {l.sell_day ? day(l.sell_day) : '—'} · {l.finished ? 'finished' : `day ${l.days_held ?? 0} of ${l.hold_sessions}`}</span>
            <span>Today <b className={(l.day_avg_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(l.day_avg_pct)}</b>
              {' '}· since buying <b className={(l.avg_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(l.avg_pct)}</b> ({l.up} of {l.n} up)
              {' '}· NIFTY {pct(l.nifty_pct)}</span>
          </button>
          {open === l.buy_day && (
            <div className="tableWrap"><table>
              <thead><tr><th>Share</th><th>Bought at</th><th>Now</th>
                <th>Today{l.last_close_day ? ` (${day(l.last_close_day)})` : ''}</th><th>Since buying</th><th>Model said</th><th></th></tr></thead>
              <tbody>{l.picks.map((p) => (
                <tr key={p.symbol}><td><b>{p.symbol}</b></td><td>{inr(p.buy_price)}</td><td>{inr(p.now_price)}</td>
                  <td className={(p.day_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(p.day_pct)}</td>
                  <td className={(p.move_pct ?? 0) >= 0 ? 'up' : 'down'}><b>{pct(p.move_pct)}</b></td><td>{pct(p.expected_pct)} in {l.hold_sessions} days</td>
                  <td>{p.move_pct == null || p.move_pct === 0 ? '' : p.move_pct > 0 ? <CheckCircle2 size={15} className="up" /> : <XCircle size={15} className="down" />}</td></tr>))}
              </tbody></table></div>)}
        </div>))}
    </div>
  );
}

/** "Buy at today's close, hold 20 trading days": ranked ideas with the honest 2-year test result next to them. */
export default function HoldIdeas() {
  const [rep, setRep] = useState<SwingReport | null>(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState<'best' | 'avoid'>('best');
  const [q, setQ] = useState('');
  const [shown, setShown] = useState(10);
  useEffect(() => { api<SwingReport>('/api/swing/latest').then(setRep).catch((e) => setError(e.message)); }, []);

  const list = useMemo(() => {
    const rows = rep?.rows || [];
    // "Best" shows only shares the model expects to rise; the rest go to "Avoid".
    // Best: the 10 highest expected gains among shares the model expects to rise AND whose own history was profitable.
    const ordered = tab === 'best'
      ? rows.filter((r) => r.expected_pct > 0 && goodHistory(r.target_stop)).sort((a, b) => b.expected_pct - a.expected_pct).slice(0, 10)
      : [...rows].reverse();
    const s = q.trim().toUpperCase();
    return s ? ordered.filter((r) => r.symbol.toUpperCase().includes(s) || r.name.toUpperCase().includes(s)) : ordered;
  }, [rep, tab, q]);
  const stars = tab === 'best' ? list : [];

  const H = rep?.hold_sessions ?? 20;
  const sim = rep?.evaluation?.simulation;
  return (
    <section className="home">
      <div className="hero">
        <div>
          <h2><CalendarClock size={22} style={{ verticalAlign: -3 }} /> Hold ideas: buy today, hold about 1 month</h2>
          <p>Each idea means: <b>buy near today's closing price (3:25–3:30 pm)</b>, keep it for <b>{H} trading days</b> (about 4 weeks),
            then sell. The list is ranked by which shares the model expects to do best over that time.</p>
          {rep?.forecast_session && <p className="muted small">Made for {day(rep.forecast_session)} · model {(rep as any).model_version}</p>}
        </div>
        {rep?.rows && <a className="btnLink excel" href={withToken('/api/export/excel')} download><FileSpreadsheet size={16} />Download Excel</a>}
      </div>
      {error && <div className="notice bad">{error}</div>}
      {rep?.status === 'none' && <div className="notice info">{rep.message}</div>}

      <CheckPanel />

      {sim && (
        <div className="trust trust-warn">
          <AlertTriangle size={22} />
          <div>
            <b>How did this work in the past? Tested on {sim.years} years ({rep!.evaluation.test_period?.map((d) => day(d)).join(' to ')}).</b>
            <p>Buying the top 10 every {H} days and selling {H} days later returned on average <b>{pct(sim.avg_per_hold_pct)} per hold
              after costs</b> (all shares: {pct(sim.avg_universe_per_hold_pct)}). Over 2 years that adds up to <b>{pct(sim.cumulative_pct, 0)}</b>
              {' '}(about {pct(sim.per_year_pct, 0)} a year). <b>But</b> it depended a lot on luck: depending on the start day, the 2-year result was
              between <b>{pct(sim.worst_start_cumulative_pct, 0)}</b> and <b>{pct(sim.best_start_cumulative_pct, 0)}</b>. At one point the account was
              {' '}<b>{pct(sim.max_drawdown_pct, 0)}</b> down. Only {Math.round(sim.per_share_win_rate * 100)}% of single shares made money
              (average win {pct(sim.avg_winning_trade_pct, 1)}, average loss {pct(sim.avg_losing_trade_pct, 1)}, worst {pct(sim.worst_trade_pct, 0)}).</p>
            <p>The model's ranking skill is weak (steady in only {rep!.evaluation.quarters_ic_above_003} of {rep!.evaluation.quarters} quarters), and
              the test uses today's list of shares, so shares that crashed and disappeared are missing. Real results are likely <b>worse</b>.</p>
            <p><b>If you use it: split your money equally over all 10 shares, never put everything in one share, and use only money you can afford to lose.</b></p>
          </div>
        </div>
      )}

      {rep?.rows && (
        <div className="panel">
          <div className="bigTabs">
            <button className={tab === 'best' ? 'bigTab gainTab on' : 'bigTab gainTab'} onClick={() => { setTab('best'); setShown(10); }}>
              <TrendingUp size={20} /> Best chance of profit</button>
            <button className={tab === 'avoid' ? 'bigTab downTab on' : 'bigTab downTab'} onClick={() => { setTab('avoid'); setShown(10); }}>
              <TrendingDown size={20} /> Avoid (weakest)</button>
          </div>
          {tab === 'best' && <p className="small">Sorted with the <b>best chance first</b>. In the 2-year test, shares in the
            {' '}<b>⭐ top 1%</b> (the first {Math.max(1, Math.round((rep.rows.length || 0) / 100))} here) made money after costs
            {' '}<b>{Math.round((rep.rows[0]?.past_win_rate ?? 0) * 100)}%</b> of the time, average {pct(rep.rows[0]?.past_avg_pct)} per 20 days.
            {' '}The rest of the list did worse. Even the best is only slightly better than a coin toss: spread your money.
            {rep.evaluation.target_stop_top1 && <> With a <b>+{rep.target_pct ?? 5}% target</b> and a <b>−{rep.stop_pct ?? 5}% stop-loss</b>,
              {' '}top-1% picks reached the target first <b>{Math.round(rep.evaluation.target_stop_top1.target_first * 100)}%</b> of the time
              {' '}and hit the stop-loss first {Math.round(rep.evaluation.target_stop_top1.stop_first * 100)}%.</>}</p>}
          {tab === 'best' && stars.length > 0 && (
            <div className="starBox">
              <b className="starTitle"><Star size={16} className="bestStar" /> Today's top {stars.length} (highest expected gain first)</b>
              <div className="starChips">{stars.map((r) => (
                <span key={r.symbol} className="starChip"><b>{r.symbol}</b> <span className="up">{pct(r.expected_pct)}</span></span>))}
              </div>
              <p>Only shares the model expects to rise <b>and</b> that made money in their own past (bought on any day in the last
                {' '}2–5 years, held {H} trading days) are shown. Shares with a losing history or less than 2 years of history are left out.</p>
              <p><b>Buy:</b> {rep?.buy_day ? day(rep.buy_day) : 'today'}, near the closing price (3:25–3:30 pm), as delivery (CNC).
                {' '}<b>Sell:</b> on <b>{rep?.sell_day ? day(rep.sell_day) : `the ${H}th trading day`}</b> at the close, whatever the price.
                {' '}<b>Split your money equally over all {stars.length}</b>. A good past does not promise a good future: some will lose.</p>
            </div>)}
          <label className="search wide"><Search size={16} /><input value={q} onChange={(e) => { setQ(e.target.value); setShown(10); }}
            placeholder="Search a share, e.g. TATA" /></label>
          <div className="cardList">
            {list.slice(0, shown).map((r) => (
              <div className="stock" key={r.symbol}>
                <div className="stockTop">
                  <div className="stockName">
                    <span className="rankTag">#{r.rank}</span>{r.rank_group === 'top 1%' && <Star size={15} className="bestStar" />}
                    <b>{r.symbol}</b><small>{r.name}</small>
                    {r.sector && <span className="tag">{r.sector}</span>}
                    {(r.events || []).map((e) => <span key={e} className="tag event">{e}</span>)}
                  </div>
                  <div className={`bigMove ${r.expected_pct >= 0 ? 'up' : 'down'}`}>
                    {pct(r.expected_pct)}<small>expected in {H} trading days</small>
                  </div>
                </div>
                <div className={`targetLine ${r.expected_pct >= 0 ? 'upBox' : 'downBox'}`}>
                  <CalendarClock size={18} />
                  <span>{rep!.sell_day ? <>By <b>{day(rep!.sell_day)}</b> ({H} trading days)</> : <>In {H} trading days</>}:{' '}
                    <b>{inr(r.price)} → {inr(r.expected_price)}</b>, that is <b>{r.expected_change_inr >= 0 ? '+' : '−'}{inr(Math.abs(r.expected_change_inr))}
                    {' '}per share ({pct(r.expected_pct)})</b> expected</span>
                </div>
                <PlanBox r={r} H={H} buy={rep!.buy_day} sell={rep!.sell_day} />
                <GainBox r={r} b={rep!.evaluation.win_rate_by_rank?.find((x) => x.bucket === r.rank_group)} />
                {r.target_stop && <TargetStop ts={r.target_stop} T={rep!.target_pct ?? 5} S={rep!.stop_pct ?? 5} H={H} price={r.price} />}
                {(r.helped_by?.length || r.held_back_by?.length || r.events?.length) ? (
                  <div className="reasons">
                    <b>Why?</b>
                    <ul>
                      {(r.events || []).map((e) => <li key={e}>📰 News: {e}</li>)}
                      {(r.helped_by || []).map((x) => <li key={x}>✅ {x}</li>)}
                      {(r.held_back_by || []).map((x) => <li key={x}>⚠️ Against it: {x}</li>)}
                    </ul>
                  </div>) : null}
                <div className="whyLine">
                  Buy around <b>{inr(r.price)}</b> → expected about <b>{inr(r.expected_price)}</b>
                  {' '}({r.expected_change_inr >= 0 ? '+' : '−'}{inr(Math.abs(r.expected_change_inr))} per share) after {H} trading days.
                  {' '}Example: 10 shares cost {inr(r.price * 10)}; expected value {inr(r.expected_price * 10)}.
                  {(r.past_win_rate ?? r.prob_gain) < 0.55 && r.expected_pct > 0 && <> <b>Note:</b> this is an <i>average</i>. About half of picks like this
                    {' '}lose money; the average is positive because a few winners gain a lot. That is why you split money over 10 shares.</>}
                </div>
                <div className="stockFacts">
                  <div><span>Could end between</span><b>{inr(r.low_price)} – {inr(r.high_price)}</b><small>9 out of 10 times (estimate)</small></div>
                  <div><span>Chance of profit (2-year test)</span>
                    {r.past_win_rate != null ? <>
                      <div className="meter small"><i style={{ width: `${Math.round(r.past_win_rate * 100)}%` }} className={r.past_win_rate >= 0.5 ? '' : 'low'} /></div>
                      <small><b>{Math.round(r.past_win_rate * 100)}%</b> of shares ranked {r.rank_group} made money
                        {r.past_avg_pct != null && <> (avg {pct(r.past_avg_pct)})</>}</small></> : <small>—</small>}</div>
                  <div><span>vs average share</span><b className={r.relative_pct >= 0 ? 'up' : 'down'}>{pct(r.relative_pct)}</b></div>
                  <div><span>Price used</span><b>{inr(r.price)}</b><small>last close; buy near today's close</small></div>
                </div>
              </div>
            ))}
          </div>
          {list.length > shown && <button className="secondary more" onClick={() => setShown(shown + 20)}>Show more ({list.length - shown} left)</button>}
        </div>
      )}

      <details className="panel help">
        <summary><b>How to use hold ideas (step by step)</b></summary>
        <ol>
          <li>Open this tab in the afternoon. Take the <b>top 10</b> in "Best to hold".</li>
          <li>Split your money <b>equally</b> over the 10 shares. Buy near the closing price (3:25–3:30 pm), as <b>delivery</b> (CNC), not intraday.</li>
          <li>Write down the sell date shown on each card{rep?.sell_day ? <> (<b>{day(rep.sell_day)}</b>)</> : ''}. On that day, sell all 10, whatever the result.</li>
          <li>Then repeat with the new top 10. Do not buy a new set every day: one set at a time.</li>
          <li>First follow 2–3 rounds (2–3 months) on paper or with a very small amount before using real money.</li>
        </ol>
      </details>
    </section>
  );
}

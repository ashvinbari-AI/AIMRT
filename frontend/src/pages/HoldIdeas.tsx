import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CalendarClock, FileSpreadsheet, Search, Star, TrendingDown, TrendingUp } from 'lucide-react';
import { api, withToken } from '../api';
import { day, inr, pct } from '../format';

interface Idea {
  rank: number; symbol: string; name: string; sector?: string | null; price: number; expected_pct: number;
  expected_change_inr: number; expected_price: number; low_price: number; high_price: number; relative_pct: number;
  prob_gain: number; events?: string[]; helped_by?: string[]; held_back_by?: string[];
  past_win_rate?: number; past_avg_pct?: number; rank_group?: string;
  target_stop?: { cases: number; target_first: number; stop_first: number; neither: number; median_days_to_target: number | null } | null;
}
interface TS { cases: number; target_first: number; stop_first: number; neither: number; median_days_to_target: number | null }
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

/** "Buy at today's close, hold 20 trading days": ranked ideas with the honest 2-year test result next to them. */
export default function HoldIdeas() {
  const [rep, setRep] = useState<SwingReport | null>(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState<'best' | 'avoid'>('best');
  const [q, setQ] = useState('');
  const [shown, setShown] = useState(10);
  const [starOnly, setStarOnly] = useState(true);
  useEffect(() => { api<SwingReport>('/api/swing/latest').then(setRep).catch((e) => setError(e.message)); }, []);

  const list = useMemo(() => {
    const rows = rep?.rows || [];
    // "Best" shows only shares the model expects to rise; the rest go to "Avoid".
    const ordered = tab === 'best' ? rows.filter((r) => r.expected_pct > 0 && (!starOnly || r.rank_group === 'top 1%')) : [...rows].reverse();
    const s = q.trim().toUpperCase();
    return s ? ordered.filter((r) => r.symbol.toUpperCase().includes(s) || r.name.toUpperCase().includes(s)) : ordered;
  }, [rep, tab, q, starOnly]);
  const stars = (rep?.rows || []).filter((r) => r.rank_group === 'top 1%' && r.expected_pct > 0);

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
            <div className="notice info">
              <b><Star size={15} className="bestStar" /> Today's star picks ({stars.length}):</b>{' '}
              {stars.map((r, i) => <span key={r.symbol}>{i ? ', ' : ''}<b>{r.symbol}</b> <span className="up">{pct(r.expected_pct)}</span></span>)}.
              {' '}These are the model's strongest picks. In the 2-year test, stars like these made money
              {' '}<b>{Math.round((stars[0].past_win_rate ?? 0) * 100)}%</b> of the time, so not every star wins.
              {' '}<b>Split your money equally over all {stars.length}</b>, not just one.
              <div><label><input type="checkbox" checked={starOnly} onChange={(e) => { setStarOnly(e.target.checked); setShown(10); }} />
                {' '}Show only star picks</label></div>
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
          <li>First do this in <b>Practice trading</b> for 2–3 rounds (2–3 months) before using real money.</li>
        </ol>
      </details>
    </section>
  );
}

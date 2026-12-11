import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Newspaper, RefreshCw, Sunrise, XCircle } from 'lucide-react';
import { api, post, waitForJob } from '../api';
import { day, hm, inr, pct, safeUrl } from '../format';

interface Pick {
  symbol: string; name: string; sector?: string | null; buy_price: number; expected_pct: number; low_close?: number; high_close?: number;
  preopen_buy_share?: number | null; preopen_gap_pct?: number | null; why: string[];
  news: { title: string; source?: string; url?: string; at?: string }[]; close?: number | null; result_pct?: number | null;
  group?: { from: number; to: number; win_pct: number; avg_pct: number; cases: number } | null;
}
interface Track {
  days: number; profit_days?: number; beat_average_days?: number; avg_pct?: number; picks_won?: number; picks?: number;
  history?: { session: string; avg_pct: number; all_shares_avg_pct: number | null; won: number; n: number }[];
}
interface Today {
  status: string; message?: string; session?: string; made_at_ist?: string; candidates?: number; picks?: Pick[]; more?: Pick[]; sell_by?: string;
  fii_dii?: { who: string; date: string; net_cr: number | null }[]; deals_day?: string | null;
  grade?: { final: boolean; avg_pct: number | null; won: number; n: number; all_shares_avg_pct: number | null };
  track_record: Track;
  chance?: { pct: number; basis: string; avg_pct?: number } | null;
}

/** "Today's shares" (made at ~9:20): a short list with buy price, sell time, plain reasons and its live track record. */
export default function TodayPicks() {
  const [d, setD] = useState<Today | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const load = () => api<Today>('/api/today/latest').then(setD).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  async function run() {
    setError(''); setBusy('Starting…');
    try {
      const job = await post('/api/today/run');
      const done = await waitForJob(job, (j) => setBusy(j.message || j.status));
      if (done.status !== 'done') throw new Error(done.message || done.status);
      await load();
    } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const isToday = d?.session === new Date().toLocaleDateString('en-CA', { timeZone: 'Asia/Kolkata' });
  const t = d?.track_record;
  const card = (p: Pick, i: number) => (
    <div className="stock" key={p.symbol}>
      <div className="stockTop">
        <div className="stockName"><span className="rankTag">#{i + 1}</span><b>{p.symbol}</b><small>{p.name}</small>
          {p.sector && <span className="tag">{p.sector}</span>}</div>
        <div className={`bigMove ${p.expected_pct >= 0 ? 'up' : 'down'}`}>{pct(p.expected_pct)}<small>expected by the close</small>
          {d?.chance && <small className={d!.chance!.pct >= 55 ? 'up' : 'muted'}><b>{d!.chance!.pct}% chance</b> of profit</small>}
          {p.group && <small className={p.group.win_pct >= 53 ? 'up' : 'muted'}>rank {p.group.from}–{p.group.to} in 2-year test: won {p.group.win_pct}%, avg {pct(p.group.avg_pct)}</small>}</div>
      </div>
      <div className="targetLine upBox">
        <span>🟢 <b>Buy</b> near <b>{inr(p.buy_price)}</b> (today's opening price) · 🔴 <b>Sell</b> by <b>{d?.sell_by ?? '15:15'}</b>, whatever the price.
          {' '}₹10,000 → expected about <b>{inr(10000 * p.expected_pct / 100)}</b>; likely close {inr(p.low_close)} – {inr(p.high_close)}.</span>
      </div>
      {p.result_pct != null && (
        <div className={`targetLine ${p.result_pct >= 0 ? 'upBox' : 'downBox'}`}>
          {p.result_pct >= 0 ? <CheckCircle2 size={16} /> : <XCircle size={16} />}
          <span>Result: closed at <b>{inr(p.close)}</b> → <b>{pct(p.result_pct)}</b> after costs</span>
        </div>)}
      <div className="reasons"><b>Why?</b>
        <ul>{p.why.map((w) => <li key={w}>✅ {w}</li>)}</ul>
      </div>
      {p.news.length > 0 && (
        <div className="reasons"><b><Newspaper size={14} style={{ verticalAlign: -2 }} /> News</b>
          <ul>{p.news.map((n) => (
            <li key={n.title}>{safeUrl(n.url) ? <a href={safeUrl(n.url)} target="_blank" rel="noreferrer">{n.title}</a> : n.title}
              {n.source && <small className="muted"> · {n.source}</small>}</li>))}</ul>
        </div>)}
    </div>);
  return (
    <section className="home">
      <div className="hero">
        <div>
          <h2><Sunrise size={22} style={{ verticalAlign: -3 }} /> Today's shares {d?.session && <>· {day(d.session)}</>}</h2>
          <p>Open this after <b>9:20 am</b>. Buy near the price shown, <b>sell the same day by 3:15 pm</b> (intraday).</p>
          {d?.made_at_ist && <p className="muted small">Made at {hm(d.made_at_ist)} · checked {d.candidates} shares</p>}
        </div>
        <button className="big" disabled={!!busy} onClick={run}><RefreshCw size={16} className={busy ? 'spin' : ''} />
          {busy ? 'Working…' : isToday ? 'Make again' : "Make today's list"}</button>
      </div>
      {busy && <div className="workBar"><span className="spinDot" /> {busy}</div>}
      {error && <div className="notice bad">{error}</div>}

      <div className={`trust ${t && t.days >= 10 && (t.avg_pct ?? 0) > 0 ? 'trust-ok' : 'trust-warn'}`}>
        <AlertTriangle size={22} />
        <div>
          {t && t.days > 0 ? <>
            <b>Real results of this list so far ({t.days} day{t.days > 1 ? 's' : ''}):</b>{' '}
            made money on <b>{t.profit_days}</b> day(s), beat the average share on <b>{t.beat_average_days}</b> day(s),
            {' '}average <b className={(t.avg_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(t.avg_pct)}</b> per share per day after costs
            {' '}({t.picks_won} of {t.picks} picks won).
            {t.days < 20 && <> Too few days to trust yet: wait for 20.</>}
          </> : <><b>This list is new and not tested yet.</b> NSE gives no free history of pre-open orders or big deals, so it is
            checked live instead: every evening the app records how each pick really did. The score appears here from the first evening.</>}
          <p style={{ margin: '6px 0 0' }}>Until the score is good for 20 days, only watch the list; do not use real money.</p>
        </div>
      </div>

      {d?.chance && <div className="notice info">
        <b>Chance of profit for these picks: about {d.chance.pct} in 100</b> ({d.chance.basis}
        {d.chance.avg_pct != null && <>; average {pct(d.chance.avg_pct)} per day after costs</>}). 50 in 100 is a coin toss. The same chance is
        {' '}shown on every card because the model cannot yet tell which single pick is surer than another.</div>}
      {d?.status === 'none' && <div className="notice info">{d.message}</div>}
      {d?.fii_dii && d.fii_dii.length > 0 && (
        <div className="notice info">Big money on {d.fii_dii[0].date}:{' '}
          {d.fii_dii.map((f) => <span key={f.who}> {f.who} <b className={(f.net_cr ?? 0) >= 0 ? 'up' : 'down'}>
            {(f.net_cr ?? 0) >= 0 ? 'bought' : 'sold'} ₹{Math.abs(f.net_cr ?? 0).toLocaleString('en-IN')} cr</b> ·</span>)}
        </div>)}

      {d?.status === 'ok' && (d.picks?.length ? (
        <div className="cardList">
          {d.picks!.map((p, i) => card(p, i))}
        </div>
      ) : null)}
      {d?.status === 'ok' && !!d.more?.length && (<>
        <h3 style={{ marginTop: 18 }}>More shares (#{(d.picks?.length ?? 0) + 1}–{(d.picks?.length ?? 0) + d.more.length}) · lower chance</h3>
        <p className="small muted">These also passed every check, but in the 2-year test shares at these ranks won only about half the time
          (close to a coin toss). Shown so you can see more choices; the top 10 above are the better bet.</p>
        <div className="cardList">{d.more.map((p, i) => card(p, (d.picks?.length ?? 0) + i))}</div>
      </>)}
      {d?.status === 'ok' && !d.picks?.length && (<div className="notice info">No share passed all the checks today (bad news, a big sale by a large investor, or an opening
        jump/fall above 5% removes a share). On such days it is better not to trade.</div>)}

      <details className="panel help">
        <summary><b>How this list is made</b></summary>
        <ol>
          <li>The 9:20 forecast: shares the model expects to rise from today's opening price.</li>
          <li>Removed: bad news (fraud, raid, downgrade, loss…), a big investor selling yesterday (NSE bulk/block deals), or an opening move above ±5%.</li>
          <li>Small extra points: good news (order win, approval…), a big investor buying, more buyers than sellers before the open (NSE pre-open).</li>
          <li>Top {d?.picks?.length || 10} are shown, then up to 10 more with a lower chance. Every evening the real result is recorded and the score at the top is updated.</li>
        </ol>
        <p className="small">Sources: Yahoo Finance prices, NSE (pre-open, bulk/block deals, FII/DII, company filings), Economic Times, Moneycontrol,
          Mint, Business Standard, CNBC-TV18, NDTV Profit, Hindu BusinessLine, Google News.</p>
      </details>
    </section>
  );
}

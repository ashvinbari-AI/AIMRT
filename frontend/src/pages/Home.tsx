import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, FileSpreadsheet, Globe, Info, RefreshCw, Search, Star, TrendingDown, TrendingUp, XCircle } from 'lucide-react';
import { api, post, waitForJob, withToken } from '../api';
import { CONF_PLAIN, day, hm, inr, pct, STATUS_PLAIN } from '../format';
import type { ForecastRow, Report, Scorecard, ScoreRow, ScoreSummary, TradeableSummary } from '../types';
import NewsPanel from '../components/NewsPanel';

interface Props { phase?: string; onOpenStock: (s: string) => void; onPaper: (r: ForecastRow) => void; onSystem?: () => void }

/** Simple, plain-language view of today's forecast: best and weakest shares, and how the forecast is doing. */
export default function Home({ phase, onOpenStock, onPaper, onSystem }: Props) {
  const [report, setReport] = useState<Report | null>(null);
  const [score, setScore] = useState<Scorecard | null>(null);
  const [busy, setBusy] = useState('');
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState('');
  const [q, setQ] = useState('');
  const [tab, setTab] = useState<'gain' | 'down'>('gain');
  const [tabQ, setTabQ] = useState('');
  const [shown, setShown] = useState(30);
  const [health, setHealth] = useState<any>(null);
  useEffect(() => { api('/api/model/health').then(setHealth).catch(() => setHealth(null)); }, []);
  const [trainDue, setTrainDue] = useState(false);
  useEffect(() => { api('/api/system/status').then((s) => setTrainDue(s.models.some((m: any) => m.training_due || m.missing))).catch(() => {}); }, []);
  const [open, setOpen] = useState<string | null>(null);

  async function load() {
    try {
      const r = await api<any>('/api/report/latest?mode=any');
      setReport(r.status === 'none' ? null : r);
    } catch (e: any) { setError(e.message); }
  }
  useEffect(() => { load(); }, []);

  // Before 9:20 the morning (pre-open) forecast is the right one; during market hours use the opening price too.
  const freshMode: 'preopen' | 'postopen' = phase === 'market_open' ? 'postopen' : 'preopen';

  async function makeForecast() {
    setError(''); setScore(null);
    setBusy('Starting… this usually takes 2–5 minutes.');
    try {
      const job = await post('/api/report/generate', { mode: freshMode, refresh: true, with_news: true, use_gemini: false });
      const done = await waitForJob(job, (j) => setBusy(`Working: ${j.message || j.status}`));
      if (done.status !== 'done') throw new Error(done.message || done.status);
      await load();
    } catch (e: any) { setError(`Could not make the forecast: ${e.message}`); }
    finally { setBusy(''); }
  }

  async function checkScore(refresh = false) {
    setChecking(true); setError('');
    try { setScore(await api<Scorecard>(`/api/report/scorecard?mode=any${refresh ? '&refresh=true' : ''}`)); }
    catch (e: any) { setError(`Could not check live prices: ${e.message}`); }
    finally { setChecking(false); }
  }

  const fromOpen = report?.mode === 'postopen';
  // The number the report ranks by: move from today's open (post-open) or from yesterday's close (pre-open).
  const move = (r: ForecastRow) => (fromOpen ? r.expected_return_from_open_pct ?? r.expected_return_pct : r.expected_return_pct);
  const basis = fromOpen ? "from today's opening price" : "from yesterday's closing price";

  const ranked = useMemo(() => (report?.rows || []).filter((r) => r.rank != null), [report]);
  // Model v3 reports carry a relative forecast (vs the average share); older reports only the expected return.
  const relative = ranked.some((r) => r.expected_relative_pct != null);
  // Gain tab: every share forecast to close higher (best first). Down tab: every share forecast to close lower (worst first).
  const gainers = useMemo(() => ranked.filter((r) => move(r) > 0).sort((a, b) => move(b) - move(a)), [ranked]);
  const fallers = useMemo(() => ranked.filter((r) => move(r) <= 0).sort((a, b) => move(a) - move(b)), [ranked]);
  const tabRows = useMemo(() => {
    const s = tabQ.trim().toUpperCase();
    const list = tab === 'gain' ? gainers : fallers;
    return s ? list.filter((r) => r.symbol.toUpperCase().includes(s) || r.name.toUpperCase().includes(s)) : list;
  }, [tab, tabQ, gainers, fallers]);
  const found = useMemo(() => {
    const s = q.trim().toUpperCase();
    if (!s || !report) return [];
    return report.rows.filter((r) => r.symbol.toUpperCase().includes(s) || r.name.toUpperCase().includes(s)).slice(0, 12);
  }, [q, report]);

  const status = report ? STATUS_PLAIN[report.model.status] : null;
  const marketPct = report?.rows.find((r) => r.market_expected_pct != null)?.market_expected_pct;
  // Open on the tab that has shares (on a predicted down day the Gain tab is empty).
  useEffect(() => { if (report) setTab(gainers.length || !fallers.length ? 'gain' : 'down'); }, [report?.id]);
  const card = (r: ForecastRow) => (
    <StockCard key={r.yahoo_symbol} r={r} move={move(r)} basis={fromOpen ? 'from open' : 'from yesterday'}
      live={score?.rows?.[r.yahoo_symbol]} open={open === r.yahoo_symbol}
      onToggle={() => setOpen(open === r.yahoo_symbol ? null : r.yahoo_symbol)} onOpenStock={onOpenStock} onPaper={onPaper} />
  );

  return (
    <section className="home">
      <div className="hero">
        <div>
          <h2>{report ? <>Forecast for {day(report.target_session)}</> : 'No forecast yet'}</h2>
          {report && <p>
            Made at <b>{hm(report.generated_at_ist)}</b> on {day(report.generated_at_ist.slice(0, 10))}
            {fromOpen ? ', after the market opened. It predicts how much each share moves from today\'s opening price to the 3:30 pm close.'
              : ', before the market opened. It predicts each share\'s 3:30 pm closing price compared with yesterday\'s close.'}
          </p>}
          {!report && <p>Press the button to make your first forecast.</p>}
        </div>
        <div className="heroAct">
          <button className="big" onClick={makeForecast} disabled={!!busy}><RefreshCw size={17} />Make a fresh forecast</button>
          <small>{freshMode === 'postopen' ? 'Uses today\'s opening prices' : 'Morning forecast for the next trading day'}</small>
          {report && <a className="btnLink excel" href={withToken('/api/export/excel')} download><FileSpreadsheet size={16} />Download Excel</a>}
        </div>
      </div>
      {busy && <div className="notice info"><RefreshCw size={15} className="spin" /> {busy}</div>}
      {error && <div className="notice bad">{error}</div>}

      {report && status && (
        <div className={`trust trust-${status.tone}`}>
          <AlertTriangle size={20} />
          <div><b>How much can I trust this? {status.title}.</b><p>{status.text} This is not investment advice.</p></div>
        </div>
      )}

      {trainDue && <div className="notice warn">The weekly training is due.{' '}
        <button className="link" onClick={onSystem}>Open System → Train now</button> (best on a weekend; takes about 45 minutes).</div>}

      {report && health?.modes?.[report.mode]?.status === 'warning' && (
        <div className="trust trust-bad"><AlertTriangle size={20} />
          <div><b>Warning: the model is doing worse live than in its tests.</b><p>{health.modes[report.mode].message}</p></div></div>
      )}

      {report && marketPct != null && (
        <div className="marketLine">
          <Globe size={18} />
          <span>Overnight world markets point to NIFTY <b className={marketPct >= 0 ? 'up' : 'down'}>{pct(marketPct)}</b>
            {fromOpen ? ' from the open to the close' : ' today'}. The model expects <b className="up">{gainers.length} shares to rise</b> and{' '}
            <b className="down">{fallers.length} to fall</b>.</span>
        </div>
      )}

      {report?.tradeable_summary && <TradePicks s={report.tradeable_summary} />}

      {report && (
        <div className="panel">
          <div className="panelHead">
            <h3>How is this forecast doing right now?</h3>
            <button className="secondary" onClick={() => checkScore(!!score)} disabled={checking}>
              <RefreshCw size={14} className={checking ? 'spin' : ''} />{checking ? 'Checking ~800 live prices (about 1 minute)…' : score ? 'Check again' : 'Check with live prices'}
            </button>
          </div>
          {!score && !checking && <p className="muted">Compares every forecast with the current market price. A forecast counts as <b>right</b> if the share is moving in the predicted direction ({basis}).</p>}
          {score && score.status !== 'ok' && <p className="muted">{score.message}</p>}
          {score?.status === 'ok' && <>
            <div className="tiles">
              <ScoreTile label="Top 20 picks" s={score.top20} />
              <ScoreTile label="Top 50 picks" s={score.top50} />
              <ScoreTile label={`All ${score.all?.n ?? ''} shares`} s={score.all} />
              <div className="tile"><span>NIFTY 50 today</span><b className={(score.nifty_pct ?? 0) >= 0 ? 'up' : 'down'}>{pct(score.nifty_pct)}</b>
                <small>the overall market, for comparison</small></div>
            </div>
            <p className="muted small">{score.final ? 'Market has closed: these are close to final.' : `Checked at ${hm(score.checked_at_ist)}. Not final until the market closes at 3:30 pm.`}
              {' '}Each card below now also shows the share's live move.</p>
          </>}
        </div>
      )}

      {report && (
        <div className="panel">
          <div className="bigTabs">
            <button className={tab === 'gain' ? 'bigTab gainTab on' : 'bigTab gainTab'} onClick={() => { setTab('gain'); setShown(30); }}>
              <TrendingUp size={20} /> Expected to GAIN <span className="count">{gainers.length}</span></button>
            <button className={tab === 'down' ? 'bigTab downTab on' : 'bigTab downTab'} onClick={() => { setTab('down'); setShown(30); }}>
              <TrendingDown size={20} /> Expected to go DOWN <span className="count">{fallers.length}</span></button>
          </div>
          <p className="muted small">
            {tab === 'gain' ? `Every ranked share the model expects to close higher ${basis}, biggest expected gain first.`
              : `Every ranked share the model expects to close lower ${basis}, biggest expected fall first.`}
            {relative && ' Each card says why: the expected market move, how the share should do against other shares, and the main reasons.'}
            {' '}{ranked.length < report.rows.length && `${report.rows.length - ranked.length} shares with weak data are left out.`}
          </p>
          {tabRows.length === 0 && !tabQ && <div className="notice info">
            {tab === 'gain' ? 'The model expects no share to close higher today. Usually this means overnight world markets point to a falling market.'
              : 'The model expects no share to close lower today.'}</div>}
          <label className="search wide"><Search size={16} /><input value={tabQ} onChange={(e) => { setTabQ(e.target.value); setShown(30); }}
            placeholder={`Search in this list (${tab === 'gain' ? gainers.length : fallers.length} shares)`} /></label>
          <div className="cardList">{tabRows.slice(0, shown).map(card)}</div>
          {tabRows.length > shown && <button className="secondary more" onClick={() => setShown(shown + 50)}>
            Show more ({tabRows.length - shown} left)</button>}
        </div>
      )}

      {report && (
        <div className="panel">
          <h3>Find a share in this forecast</h3>
          <label className="search wide"><Search size={16} /><input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Type a name or symbol, e.g. INFY or Tata" /></label>
          {q.trim() && found.length === 0 && <p className="muted">No share matches “{q}”.</p>}
          <div className="cardList grid">{found.map(card)}</div>
        </div>
      )}

      <details className="panel help">
        <summary><Info size={16} /> <b>How to read this page</b></summary>
        <ul>
          <li><b>Expected move</b>: the model's best single guess for the share's % change {basis}. Green means up, red means down.</li>
          <li><b>Likely close</b>: the price the model expects at 3:30 pm. The range below it (“could be …”) is where the price should end up on about 9 out of 10 days.</li>
          <li><b>Chance of closing higher</b> (morning forecast only): how likely the model thinks it is that the share closes above yesterday's price. 50% means a coin toss.</li>
          <li><b>Morning vs. after-open forecast</b>: the morning forecast compares with yesterday's close. The after-open forecast compares with today's opening price, so a share that opened sharply down can still be “expected to rise” from there.</li>
          <li><b>Data quality</b>: “Weak data” means prices were missing or stale, so the forecast is less reliable and the share is not ranked.</li>
          <li><b>Rank #</b>: the model's order of preference. #1 is the share it expects to do best compared with other shares.</li>
          <li><b>Badges</b>: the share's sector, NSE events (results, order wins, rating changes…) and ⭐ if it passes the trade filter.</li>
          <li>Tap any card to see <b>why</b> the model thinks so, the latest <b>news</b>, and buttons for the chart or a practice (paper) trade.</li>
          <li>Need every share and every number? Use <b>Advanced → Full table</b> at the top.</li>
        </ul>
      </details>
    </section>
  );
}

/** One plain-language sentence: market forecast + how the share should do vs others + the main reasons + NSE events. */
function whyText(r: ForecastRow, basis: string): string {
  const parts: string[] = [];
  if (r.market_expected_pct != null) {
    parts.push(`The overall market (NIFTY) is expected to ${r.market_expected_pct >= 0 ? 'rise' : 'fall'} ${Math.abs(r.market_expected_pct).toFixed(2)}% ${basis}.`);
  }
  if (r.expected_relative_pct != null) {
    const rel = r.expected_relative_pct;
    parts.push(`This share should do ${Math.abs(rel).toFixed(2)}% ${rel >= 0 ? 'better' : 'worse'} than the average share.`);
  }
  const up = (r.main_factors?.supporting || []).map((f) => f.label).slice(0, 3);
  const dn = (r.main_factors?.opposing || []).map((f) => f.label).slice(0, 2);
  if (up.length) parts.push(`Helped by: ${up.join(', ')}.`);
  if (dn.length) parts.push(`Held back by: ${dn.join(', ')}.`);
  if (r.events?.length) parts.push(`News: ${r.events.join('; ')}.`);
  return parts.join(' ') || r.main_factors_text || 'No explanation available.';
}

function TradePicks({ s }: { s: TradeableSummary }) {
  const list = s.status === 'tradeable' ? s.picks : s.watchlist || [];
  return (
    <div className={`panel ${s.status === 'tradeable' ? 'picksOk' : 'picksNo'}`}>
      <h3><Star size={18} /> {s.status === 'tradeable' ? 'Tradeable picks' : 'Tradeable picks: none today'}</h3>
      <p className="small">{s.status === 'tradeable' ? s.note
        : 'In 2 years of testing, buying the top picks would have lost money after brokerage once you account for real entry prices. '
          + 'So nothing is marked tradeable. The shares below pass every other check (strong forecast, high probability, liquid, '
          + 'enough history, 2+ supporting signals). Use them for practice trading only.'}</p>
      {list.length === 0 ? <p className="muted">No share passes all the checks today.</p> : (
        <div className="pickRow">{list.map((p) => (
          <div key={p.symbol} className="pick">
            <b>{p.symbol}</b> <span className={p.expected_return_pct >= 0 ? 'up' : 'down'}>{pct(p.expected_return_pct)}</span>
            <small>{Math.round(p.prob_positive * 100)}% chance up · {p.trade_signals || '—'}</small>
          </div>))}
        </div>)}
    </div>
  );
}

function ScoreTile({ label, s }: { label: string; s?: ScoreSummary | null }) {
  if (!s) return null;
  const rate = Math.round((s.right / s.n) * 100);
  return (
    <div className="tile">
      <span>{label}</span>
      <b><span className="up">{s.right} right</span> · <span className="down">{s.wrong} wrong</span></b>
      <div className="meter"><i style={{ width: `${rate}%` }} /></div>
      <small>{rate}% right · average move now <b className={s.avg_actual_pct >= 0 ? 'up' : 'down'}>{pct(s.avg_actual_pct)}</b> vs {pct(s.avg_predicted_pct)} expected</small>
    </div>
  );
}

function StockCard({ r, move, basis, live, open, onToggle, onOpenStock, onPaper }: {
  r: ForecastRow; move: number; basis: string; live?: ScoreRow; open: boolean; onToggle: () => void;
  onOpenStock: (s: string) => void; onPaper: (r: ForecastRow) => void;
}) {
  const chance = Math.round(r.prob_positive * 100);
  return (
    <div className={`stock ${open ? 'open' : ''}`}>
      <div className="stockTop" onClick={onToggle}>
        <div className="stockName">
          {r.rank != null ? <span className="rankTag">#{r.rank}</span> : <span className="rankTag off">not ranked</span>}
          <b>{r.symbol}</b><small>{r.name}</small>
          {r.passes_trade_filter && <span className="tag star" title="Passes the trade filter">⭐</span>}
          {r.sector && <span className="tag">{r.sector}</span>}
          {(r.events || []).map((e) => <span key={e} className="tag event">{e}</span>)}
        </div>
        <div className={`bigMove ${move >= 0 ? 'up' : 'down'}`}>
          {move >= 0 ? <TrendingUp size={16} /> : <TrendingDown size={16} />}{pct(move)}
          <small>expected {basis}</small>
          {r.expected_relative_pct != null && <small className={r.expected_relative_pct >= 0 ? 'up' : 'down'}>
            {pct(r.expected_relative_pct)} vs average share</small>}
        </div>
        {open ? <ChevronUp size={18} className="muted" /> : <ChevronDown size={18} className="muted" />}
      </div>
      <div className="whyLine" onClick={onToggle}><b>Why:</b> {whyText(r, basis)}</div>
      <div className="stockFacts" onClick={onToggle}>
        <div><span>Likely close</span><b>{inr(r.expected_close)}</b><small>could be {inr(r.expected_close_low)} – {inr(r.expected_close_high)}</small></div>
        {basis === 'from open' ? <>
          <div><span>Today's open</span><b>{inr(r.opening_price)}</b></div>
          <div><span>Yesterday's close</span><b>{inr(r.previous_close)}</b></div>
        </> : <>
          <div><span>Yesterday's close</span><b>{inr(r.previous_close)}</b></div>
          <div><span>Chance of closing higher</span>
            <div className="meter small"><i style={{ width: `${chance}%` }} className={chance >= 50 ? '' : 'low'} /></div><small>{chance}%</small></div>
        </>}
        <div><span>Data quality</span><b className={`q-${r.data_confidence}`}>{CONF_PLAIN[r.data_confidence]}</b></div>
      </div>
      {live && (
        <div className={`liveLine ${live.direction_right ? 'right' : 'wrong'}`}>
          {live.direction_right ? <CheckCircle2 size={15} /> : <XCircle size={15} />}
          Now {inr(live.price)} · moved <b>{pct(live.move_pct)}</b> {basis} → {live.direction_right ? 'forecast right so far' : 'forecast wrong so far'}
          {!live.in_range && <span className="muted"> (outside the expected range)</span>}
        </div>
      )}
      {open && (
        <div className="stockMore">
          <div>
            <h4>Why the model thinks so</h4>
            <p>{whyText(r, basis)}</p>
            <p className="muted small">Technical detail: {r.main_factors_text || '—'}</p>
            <h4>Risks</h4>
            <p>{r.risk_warning}</p>
            {r.data_issues.length > 0 && <ul>{r.data_issues.map((d, i) => <li key={i} className="down">{d}</li>)}</ul>}
            <div className="row">
              <button className="secondary" onClick={() => onOpenStock(r.yahoo_symbol)}>See chart &amp; full details</button>
              {r.rank != null && <button className="secondary" onClick={() => onPaper(r)}>Practice trade (no real money)</button>}
            </div>
          </div>
          <NewsPanel symbol={r.yahoo_symbol} />
        </div>
      )}
    </div>
  );
}

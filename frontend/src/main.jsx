import React, {useEffect, useMemo, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Activity, RefreshCw, Search, TrendingUp, TrendingDown, BrainCircuit, Newspaper, ShieldAlert, Clock3, Download, ExternalLink} from 'lucide-react';
import {ResponsiveContainer, LineChart, Line, Tooltip, XAxis, YAxis, CartesianGrid} from 'recharts';
import './style.css';

const fmt = (v, digits=2) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toFixed(digits);
const pct = (v) => v == null ? '—' : `${Number(v)>0?'+':''}${fmt(v)}%`;
function App(){
  const [status,setStatus]=useState(null), [scan,setScan]=useState(null), [loading,setLoading]=useState(false);
  const [limit,setLimit]=useState(100), [filter,setFilter]=useState(''), [sort,setSort]=useState('gainers');
  const [selected,setSelected]=useState(null), [detail,setDetail]=useState(null), [explanation,setExplanation]=useState(null);
  const [prediction,setPrediction]=useState(null), [backtest,setBacktest]=useState(null), [error,setError]=useState('');
  const [intraday,setIntraday]=useState(null), [intradayLoading,setIntradayLoading]=useState(false), [paperJournal,setPaperJournal]=useState(null), [tradeBusy,setTradeBusy]=useState(false), [btIntraday,setBtIntraday]=useState(null), [btOvernight,setBtOvernight]=useState(null), [intradayExplain,setIntradayExplain]=useState(null);
  async function api(path, options={}){const r=await fetch(path,{...options,headers:{'Content-Type':'application/json',...(options.headers||{})}}); if(!r.ok) throw new Error(await r.text()); return r.json();}
  async function loadIntraday(){setIntradayLoading(true);try{setIntraday(await api('/api/intraday/watchlist?limit=50&refresh=true'));setPaperJournal(await api('/api/paper/journal'));}catch(e){setError(`Intraday watchlist unavailable: ${e.message}`)}finally{setIntradayLoading(false)}}
  async function approvePaperTrade(s){if(!s?.ticker||!s?.price||!s?.stop_loss||!s?.suggested_quantity)return; if(!window.confirm(`Create PAPER-ONLY BUY for ${s.symbol}, ${s.suggested_quantity} shares at approx ₹${fmt(s.price)}? This will not place a broker order.`))return;setTradeBusy(true);try{await api('/api/paper/open',{method:'POST',body:JSON.stringify({ticker:s.ticker,symbol:s.symbol,entry_price:s.price,stop_loss:s.stop_loss,target_price:s.target_2R,quantity:s.suggested_quantity,notes:'User manually approved paper-only entry from watchlist'})});setPaperJournal(await api('/api/paper/journal'));alert('Paper trade recorded locally. No real order was sent.')}catch(e){alert(`Paper trade rejected: ${e.message}`)}finally{setTradeBusy(false)}}
  async function closePaperTrade(t){const v=window.prompt(`Paper exit price for ${t.symbol} (₹):`);if(v===null)return;const price=Number(v);if(!(price>0)){alert('Enter a positive price.');return}try{await api(`/api/paper/close/${t.id}`,{method:'POST',body:JSON.stringify({exit_price:price,notes:'Manually closed paper trade'})});setPaperJournal(await api('/api/paper/journal'))}catch(e){alert(e.message)}}
  async function runIntradayBacktest(ticker){try{setBtIntraday(await api(`/api/intraday/backtest/${encodeURIComponent(ticker)}`))}catch(e){setBtIntraday({error:e.message})}}
  async function runOvernightBacktest(ticker){try{setBtOvernight(await api(`/api/overnight/backtest/${encodeURIComponent(ticker)}`))}catch(e){setBtOvernight({error:e.message})}}
  async function explainIntraday(ticker){try{setIntradayExplain({loading:true});setIntradayExplain(await api(`/api/intraday/explain/${encodeURIComponent(ticker)}`))}catch(e){setIntradayExplain({error:e.message})}}
  async function refreshScan(force=false){
    setLoading(true);setError('');
    try {const d=await api(`/api/scan?limit=${limit}&refresh=${force}`);setScan(d); if(d.results?.length && !selected) selectStock(d.results[0].yahoo_symbol);}
    catch(e){setError(`Scan failed: ${e.message}. Is the Python backend running?`);}
    finally{setLoading(false);}
  }
  async function selectStock(ticker){
    setSelected(ticker);setDetail(null);setExplanation(null);setPrediction(null);setBacktest(null);
    try{setDetail(await api(`/api/stock/${encodeURIComponent(ticker)}`));}catch(e){setError(e.message);}
  }
  async function explain(){
    if(!selected)return;setExplanation({loading:true});
    try{setExplanation(await api(`/api/explain/${encodeURIComponent(selected)}`));}
    catch(e){setExplanation({summary:`Explanation unavailable: ${e.message}`,articles:[]});}
  }
  async function predict(){
    if(!selected)return;
    try{setPrediction(await api(`/api/predict/${encodeURIComponent(selected)}`));}catch(e){setPrediction({message:e.message});}
  }
  async function test(){
    if(!selected)return;setBacktest({loading:true});
    try{setBacktest(await api(`/api/backtest/${encodeURIComponent(selected)}`));}catch(e){setBacktest({error:e.message});}
  }
  useEffect(()=>{api('/api/status').then(setStatus).catch(e=>setError(`Backend unavailable: ${e.message}`)); api('/api/paper/journal').then(setPaperJournal).catch(()=>{});},[]);
  const rows=useMemo(()=>{
    const r=(scan?.results||[]).filter(x=>(`${x.symbol} ${x.name} ${x.exchange}`).toLowerCase().includes(filter.toLowerCase()));
    return r.sort((a,b)=>sort==='losers'?a.change_pct-b.change_pct:sort==='volume'?(b.relative_volume||0)-(a.relative_volume||0):b.change_pct-a.change_pct);
  },[scan,filter,sort]);
  function downloadCSV(){
    const r=rows; if(!r.length)return;
    const keys=['symbol','name','exchange','price','change_pct','volume','relative_volume','last_candle_date','data_age_days','stale'];
    const csv=[keys.join(','),...r.map(x=>keys.map(k=>JSON.stringify(x[k]??'')).join(','))].join('\n');
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='market_scan.csv';a.click();URL.revokeObjectURL(a.href);
  }
  return <div className="app">
    <header><div className="brand"><div className="brandIcon"><Activity/></div><div><h1>Market Intelligence</h1><p>Indian equities · NSE / BSE · local research</p></div></div>
      <div className="headRight"><span className="status"><i/> Local backend {status?'connected':'checking'}</span><button onClick={()=>refreshScan(true)} disabled={loading}><RefreshCw size={16}/>{loading?'Scanning…':'Refresh scan'}</button></div>
    </header>
    <div className="notice"><ShieldAlert size={17}/><span>Research only. Daily candle data is not live intraday data. Free-source coverage and freshness vary; verify all material news and never trade solely on an AI output.</span></div>
    {error&&<div className="error">{error}</div>}
    <section className="stats">
      <div className="stat"><span>Symbols scanned</span><strong>{scan?.successful_count??'—'}</strong><small>{scan?`${scan.failed_count} unavailable`:'Run a scan to load data'}</small></div>
      <div className="stat"><span>Top daily gainer</span><strong className="green">{scan?.results?.length?pct(Math.max(...scan.results.map(x=>x.change_pct??-999))):'—'}</strong><small>Latest available daily candle</small></div>
      <div className="stat"><span>Data type</span><strong className="compact">Daily OHLCV</strong><small>Yahoo Finance · unofficial</small></div>
      <div className="stat"><span>Gemini</span><strong className="compact">{status?.gemini_configured?'Configured':'Optional'}</strong><small>{status?.gemini_configured?'Server-side key detected':'Rule-based analysis still works'}</small></div>
    </section>
    <section className="panel" style={{margin:'18px 0'}}>
      <div className="panelHead"><div><h2>Intraday watchlist · same-day only</h2><p>₹10,000 simulator · ₹100 planned risk per trade · 5-minute bars · manual paper approval only</p></div><button onClick={loadIntraday} disabled={intradayLoading}><RefreshCw size={15}/>{intradayLoading?'Loading…':'Build morning watchlist'}</button></div>
      <div className="notice"><ShieldAlert size={16}/><span>Yahoo/yfinance intraday bars are unofficial and may be delayed or missing. A stale feed blocks the tradeable flag. Confirm prices in your broker app; this dashboard never sends real orders.</span></div>
      {intraday&&<><div className="metricGrid"><div><span>Universe attempted</span><b>{intraday.universe_count}</b></div><div><span>Symbols with bars</span><b>{intraday.results_count}</b></div><div><span>Risk budget</span><b>₹{fmt(intraday.risk_budget_inr)}</b></div><div><span>Failed symbols</span><b>{intraday.failed_count}</b></div></div>
      <div className="tableWrap"><table><thead><tr><th>Stock / score</th><th>Price</th><th>VWAP</th><th>Rel. volume</th><th>Stop / 2R target</th><th>Qty</th><th>Freshness / action</th></tr></thead><tbody>{(intraday.results||[]).slice(0,30).map(s=><tr key={s.ticker}><td><b>{s.symbol}</b><small>{s.name}</small><small>Score {s.score}/100</small><small>{(s.reasons||[]).join(' · ')}</small></td><td>₹{fmt(s.price)}</td><td>₹{fmt(s.vwap)}</td><td>{s.relative_volume==null?'—':`${fmt(s.relative_volume)}×`}</td><td>{s.stop_loss?`₹${fmt(s.stop_loss)} / ₹${fmt(s.target_2R)}`:'—'}</td><td>{s.suggested_quantity}</td><td><small className={s.freshness?.fresh?'fresh':'stale'}>{s.freshness?.latest_bar_ist||'No timestamp'} · {s.freshness?.age_minutes==null?'—':`${fmt(s.freshness.age_minutes,1)} min`}</small><small>{s.tradeable_signal?'Rule conditions pass (not a recommendation)':'Not eligible / stale / insufficient risk sizing'}</small><button disabled={!s.tradeable_signal||tradeBusy} onClick={()=>approvePaperTrade(s)}>Approve PAPER</button><button className="secondary" onClick={()=>explainIntraday(s.ticker)}>Gemini explain</button><button className="secondary" onClick={()=>{setSelected(s.ticker);runIntradayBacktest(s.ticker);runOvernightBacktest(s.ticker)}}>Backtests</button></td></tr>)}</tbody></table></div>
      <p className="muted">Rank formula: VWAP +20, EMA trend +20, relative volume +0/10/20, opening-range breakout +25, positive candle +15. It is a transparent heuristic, not a probability. Backtests use separate methodologies.</p></>}
      {paperJournal&&<><h3>Paper trade journal · {paperJournal.mode}</h3><div className="metricGrid"><div><span>Open positions</span><b>{paperJournal.open_count}</b></div><div><span>Closed trades</span><b>{paperJournal.closed_count}</b></div><div><span>Net P&amp;L after estimated costs</span><b>₹{fmt(paperJournal.net_pnl_inr)}</b></div></div><div className="tableWrap"><table><thead><tr><th>Stock</th><th>Entry / stop / target</th><th>Qty</th><th>Status / P&amp;L</th><th>Action</th></tr></thead><tbody>{(paperJournal.trades||[]).slice().reverse().map(t=><tr key={t.id}><td><b>{t.symbol}</b><small>{t.entry_time_ist}</small></td><td>₹{fmt(t.entry_price)} / ₹{fmt(t.stop_loss)} / ₹{fmt(t.target_price)}</td><td>{t.quantity}</td><td>{t.status}{t.net_pnl_inr!=null?` · net ₹${fmt(t.net_pnl_inr)}`:''}</td><td>{t.status==='OPEN'&&<button onClick={()=>closePaperTrade(t)}>Close PAPER</button>}</td></tr>)}</tbody></table></div></>}
      {intradayExplain&&<div className="resultPanel"><h3>Evidence-grounded Gemini explanation</h3><p>{intradayExplain.loading?'Preparing explanation…':intradayExplain.summary||intradayExplain.message||intradayExplain.error||'No explanation available'}</p>{intradayExplain.facts&&<pre style={{whiteSpace:'pre-wrap',fontSize:12}}>{JSON.stringify(intradayExplain.facts,null,2)}</pre>}<p className="muted">{intradayExplain.warning||'AI interpretation is not a trading instruction.'}</p>{intradayExplain.articles?.map((a,i)=><div className="article" key={i}><a href={a.url} target="_blank" rel="noreferrer">{a.title}</a><small>{a.source} · {a.published}</small></div>)}</div>}
      {btIntraday&&<div className="resultPanel"><h3>Same-day intraday backtest (5-minute ORB)</h3><p>{btIntraday.error||`${btIntraday.trades_count} trades · win rate ${btIntraday.win_rate==null?'—':pct(btIntraday.win_rate*100)} · net ₹${fmt(btIntraday.net_pnl_inr)} · estimated costs ₹${fmt(btIntraday.estimated_costs_inr)}`}</p><p className="muted">{btIntraday.disclaimer}</p></div>}
      {btOvernight&&<div className="resultPanel"><h3>Separate overnight backtest (daily candles)</h3><p>{btOvernight.error||`${btOvernight.trades_count} trades · win rate ${btOvernight.win_rate==null?'—':pct(btOvernight.win_rate*100)} · net ₹${fmt(btOvernight.net_pnl_inr)} · estimated costs ₹${fmt(btOvernight.estimated_costs_inr)}`}</p><p className="muted">{btOvernight.disclaimer}</p></div>}
    </section>
    <main className="layout">
      <section className="panel marketPanel">
        <div className="panelHead"><div><h2>Market scanner</h2><p>{scan?`Fetched ${new Date(scan.as_of_utc).toLocaleString()} · ${scan.data_type}`:'Choose a scan size and load daily prices.'}</p></div><button className="secondary" onClick={downloadCSV}><Download size={15}/> CSV</button></div>
        <div className="controls"><div className="search"><Search size={16}/><input placeholder="Search symbol or company…" value={filter} onChange={e=>setFilter(e.target.value)}/></div>
          <select value={limit} onChange={e=>setLimit(Number(e.target.value))}><option value={25}>25 symbols</option><option value={50}>50 symbols</option><option value={100}>100 symbols</option><option value={250}>250 symbols</option><option value={500}>500 symbols</option><option value={1000}>1000 symbols</option></select>
          <select value={sort} onChange={e=>setSort(e.target.value)}><option value="gainers">Top gainers</option><option value="losers">Top losers</option><option value="volume">Relative volume</option></select>
          <button onClick={()=>refreshScan(false)} disabled={loading}>Scan</button>
        </div>
        {!scan&&!loading?<div className="empty"><TrendingUp size={28}/><h3>Ready to scan</h3><p>Start with 25–100 symbols. A full-universe scan can be slow and free data sources may throttle requests.</p><button onClick={()=>refreshScan(false)}>Start scan</button></div>:loading&&!scan?<div className="empty"><RefreshCw className="spin"/><h3>Loading daily market data…</h3><p>This can take a while when many symbols are selected.</p></div>:
        <div className="tableWrap"><table><thead><tr><th>Stock</th><th>Last close</th><th>Change</th><th>Rel. vol.</th><th>Data date</th></tr></thead><tbody>
          {rows.map(r=><tr key={r.yahoo_symbol} onClick={()=>selectStock(r.yahoo_symbol)} className={selected===r.yahoo_symbol?'selected':''}>
            <td><b>{r.symbol}</b><small>{r.name}</small></td><td>₹{fmt(r.price)}</td><td className={r.change_pct>=0?'green':'red'}>{pct(r.change_pct)}</td><td>{r.relative_volume==null?'—':`${fmt(r.relative_volume)}×`}</td><td><span className={r.stale?'stale':'fresh'}>{r.last_candle_date}{r.stale?' · stale':''}</span></td>
          </tr>)}
        </tbody></table>{rows.length===0&&<div className="empty">No matching symbols.</div>}</div>}
        <div className="footnote">A scan is limited to the first N rows in data/universe.csv. It does not imply complete exchange-wide coverage until the universe file is verified.</div>
      </section>
      <section className="rightCol">
        <section className="panel detailPanel">
          <div className="panelHead"><div><h2>Stock intelligence</h2><p>{detail?.stock?`${detail.stock.name} · ${detail.stock.yahoo_symbol}`:'Select a stock from the scanner'}</p></div></div>
          {detail?.stock?<><div className="quote"><div><span>Latest adjusted close</span><strong>₹{fmt(detail.stock.price)}</strong><small>{detail.stock.last_candle_date} · {detail.stock.data_age_days} day(s) old</small></div><strong className={detail.stock.change_pct>=0?'green':'red'}>{pct(detail.stock.change_pct)}</strong></div>
            <div className="chart"><ResponsiveContainer width="100%" height={190}><LineChart data={detail.history}><CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb"/><XAxis dataKey="date" tick={{fontSize:10}} tickFormatter={v=>v.slice(5)}/><YAxis domain={['auto','auto']} tick={{fontSize:10}}/><Tooltip/><Line type="monotone" dataKey="close" stroke="#287c62" dot={false} strokeWidth={2}/></LineChart></ResponsiveContainer></div>
            <div className="signalGrid"><div><span>Relative volume</span><b>{detail.stock.relative_volume==null?'—':`${fmt(detail.stock.relative_volume)}×`}</b></div><div><span>20-day average</span><b>₹{fmt(detail.stock.sma20)}</b></div><div><span>50-day average</span><b>₹{fmt(detail.stock.sma50)}</b></div><div><span>20-day high</span><b>₹{fmt(detail.stock.high20)}</b></div></div>
            <div className="actions"><button onClick={explain}><BrainCircuit size={15}/> Explain move</button><button className="secondary" onClick={predict}>Next-session estimate</button><button className="secondary" onClick={test}>Backtest</button></div>
          </>:<div className="empty smallEmpty">Choose a row to see its price history and analysis.</div>}
        </section>
        {explanation&&<section className="panel resultPanel"><h2><BrainCircuit size={17}/> Why did it move?</h2>{explanation.loading?<p>Checking headlines and preparing explanation…</p>:<><p className="summary">{explanation.summary}</p><p className="muted">{explanation.caution}</p>{explanation.articles?.map((a,i)=><div className="article" key={i}><a href={a.url} target="_blank" rel="noreferrer">{a.title} <ExternalLink size={12}/></a><small>{a.source} · {a.published}</small></div>)}</>}</section>}
        {prediction&&<section className="panel resultPanel"><h2><TrendingUp size={17}/> Next-session estimate</h2>{prediction.probability_next_session_return_over_0_5pct!=null?<><div className="prob">{Math.round(prediction.probability_next_session_return_over_0_5pct*100)}<small>%</small></div><p>{prediction.target}</p><p className="muted">{prediction.warning}</p></>:<p>{prediction.message||prediction.error||JSON.stringify(prediction)}</p>}</section>}
        {backtest&&<section className="panel resultPanel"><h2><Activity size={17}/> Walk-forward backtest</h2>{backtest.loading?<p>Testing historical predictions…</p>:backtest.error||backtest.message?<p>{backtest.error||backtest.message}</p>:<><div className="metricGrid"><div><span>Test predictions</span><b>{backtest.test_predictions}</b></div><div><span>Signals ≥60%</span><b>{backtest.signals}</b></div><div><span>Signal hit rate</span><b>{backtest.signal_hit_rate==null?'—':pct(backtest.signal_hit_rate*100)}</b></div><div><span>Mean next return</span><b>{backtest.mean_next_session_return==null?'—':pct(backtest.mean_next_session_return*100)}</b></div></div><p className="muted">{backtest.disclaimer}</p></>}</section>}
      </section>
    </main>
    <footer><span>Market Intelligence · Local-only dashboard</span><span>Data timestamps are displayed per stock; never treat missing data as zero.</span></footer>
  </div>
}
createRoot(document.getElementById('root')).render(<App/>);

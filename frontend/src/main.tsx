import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, CalendarClock, Sunrise, Cpu, Database, History, Settings, LineChart, ShieldCheck, Table2 } from 'lucide-react';
import { api } from './api';
import { hm, PHASE_PLAIN } from './format';
import PastResults from './pages/PastResults';
import HoldIdeas from './pages/HoldIdeas';
import TodayPicks from './pages/TodayPicks';
import SystemPage from './pages/SystemPage';
import Predictions from './pages/Predictions';
import StockDetail from './pages/StockDetail';
import Evaluation from './pages/Evaluation';
import DataStatus from './pages/DataStatus';
import './style.css';

type Page = 'today' | 'hold' | 'system' | 'past' | 'predictions' | 'stock' | 'evaluation' | 'data';

function App() {
  // The open tab is kept in the address (#past, #hold …) so a tab can be bookmarked or reloaded.
  const PAGES: Page[] = ['today', 'hold', 'system', 'past', 'predictions', 'stock', 'evaluation', 'data'];
  const fromHash = (): Page => (PAGES.includes(location.hash.slice(1) as Page) ? (location.hash.slice(1) as Page) : 'today');
  const [page, setPageState] = useState<Page>(fromHash);
  const setPage = (p: Page) => { setPageState(p); history.replaceState(null, '', `#${p}`); };
  const [symbol, setSymbol] = useState<string>('');
  const [health, setHealth] = useState<any>(null);
  const [work, setWork] = useState<{ task: string; message: string; updated_at_ist: string } | null>(null);
  // Long-running work (backtests, training, evening learning): show the latest step, refreshed every 10 s.
  useEffect(() => {
    const poll = () => api('/api/progress').then((r) => {
      const p = r.progress;
      const fresh = p?.updated_at_ist && Date.now() - new Date(p.updated_at_ist).getTime() < 20 * 60 * 1000;
      setWork(p && !p.done && fresh ? p : null);
    }).catch(() => setWork(null));
    poll();
    const t = setInterval(poll, 10000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    api('/api/health').then(setHealth).catch(() => setHealth(null));
    const t = setInterval(() => api('/api/health').then(setHealth).catch(() => setHealth(null)), 60000);
    return () => clearInterval(t);
  }, []);

  const openStock = (s: string) => { setSymbol(s); setPage('stock'); };
  const tabs: [Page, string, React.ReactNode, string][] = [
    ['today', "Today's shares", <Sunrise size={16} />, 'Today'],
    ['hold', 'Hold ideas (1 month)', <CalendarClock size={16} />, 'Hold'],
  ];
  // Less-used pages live in the settings (gear) menu.
  const menu: [Page, string, React.ReactNode][] = [
    ['system', 'System: train & learn', <Cpu size={15} />],
    ['past', 'Past results (backtest)', <History size={15} />],
    ['evaluation', 'Is it accurate?', <ShieldCheck size={15} />],
    ['stock', 'Look up a share', <LineChart size={15} />],
    ['predictions', 'Full table', <Table2 size={15} />],
    ['data', 'Data health', <Database size={15} />],
  ];
  const [menuOpen, setMenuOpen] = useState(false);
  const inMenu = menu.find(([k]) => k === page);
  const phase = health?.session_phase as string | undefined;

  return (
    <div className="app">
      <header>
        <div className="brand">
          <div className="brandIcon"><Activity /></div>
          <div>
            <h1>Indian Market Intelligence</h1>
            <p>Daily forecasts for NSE shares, in plain words · for learning only</p>
          </div>
        </div>
        <div className="status">
          {health ? (
            <><span className={`marketPill ${phase === 'market_open' ? 'live' : ''}`}><span className="dot ok" />{PHASE_PLAIN[phase ?? ''] ?? phase}</span>
              <small>{hm(health.server_time_ist)} IST</small></>
          ) : (<span className="marketPill"><span className="dot bad" />App backend is not running. Start it with start_backend.bat</span>)}
        </div>
      </header>
      {work && <div className="workBar"><span className="spinDot" /> <b>Working: {work.task}</b> · {work.message}
        <small> (updated {hm(work.updated_at_ist)})</small></div>}
      <nav>
        {tabs.map(([k, label, icon]) => (
          <button key={k} className={page === k ? 'tab active' : 'tab'} onClick={() => setPage(k)}>{icon}{label}</button>
        ))}
        {inMenu && <button className="tab active">{inMenu[2]}{inMenu[1]}</button>}
        <span className="navSpacer" />
        <div className="gearWrap">
          <button className={menuOpen ? 'tab gear on' : 'tab gear'} onClick={() => setMenuOpen(!menuOpen)} aria-label="More pages and settings">
            <Settings size={18} /><span className="gearText">More</span></button>
          {menuOpen && <>
            <div className="menuBackdrop" onClick={() => setMenuOpen(false)} />
            <div className="gearMenu">
              {menu.map(([k, label, icon]) => (
                <button key={k} className={page === k ? 'menuItem on' : 'menuItem'} onClick={() => { setPage(k); setMenuOpen(false); }}>
                  {icon}{label}</button>))}
            </div>
          </>}
        </div>
      </nav>
      <main>
        {page === 'system' && <SystemPage />}
        {page === 'today' && <TodayPicks />}
        {page === 'hold' && <HoldIdeas />}
        {page === 'past' && <PastResults />}
        {page === 'predictions' && <Predictions onOpenStock={openStock} />}
        {page === 'stock' && <StockDetail symbol={symbol} onSymbol={setSymbol} />}
        {page === 'evaluation' && <Evaluation />}
        {page === 'data' && <DataStatus />}
      </main>
      {/* Phone: app-style bar at the bottom of the screen (the top tabs are hidden there by CSS). */}
      <nav className="bottomNav" aria-label="Main pages">
        {tabs.map(([k, , icon, short]) => (
          <button key={k} className={page === k ? 'bnItem on' : 'bnItem'} onClick={() => { setPage(k); setMenuOpen(false); scrollTo(0, 0); }}>
            {icon}<span>{short}</span></button>
        ))}
        <button className={menuOpen || inMenu ? 'bnItem on' : 'bnItem'} onClick={() => setMenuOpen(!menuOpen)}>
          <Settings size={16} /><span>More</span></button>
        {menuOpen && <>
          <div className="menuBackdrop" onClick={() => setMenuOpen(false)} />
          <div className="bnSheet">
            {menu.map(([k, label, icon]) => (
              <button key={k} className={page === k ? 'menuItem on' : 'menuItem'} onClick={() => { setPage(k); setMenuOpen(false); scrollTo(0, 0); }}>
                {icon}{label}</button>))}
          </div>
        </>}
      </nav>
      <footer>
        Forecasts are computer estimates built from free, unofficial price data (Yahoo Finance). They are often wrong.
        Do not use them alone to buy or sell. This app never places real orders.
      </footer>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<App />);

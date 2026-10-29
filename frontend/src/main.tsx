import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, BarChart3, Database, LineChart, ShieldCheck, Wallet } from 'lucide-react';
import { api } from './api';
import { ts } from './format';
import Predictions from './pages/Predictions';
import StockDetail from './pages/StockDetail';
import Evaluation from './pages/Evaluation';
import DataStatus from './pages/DataStatus';
import PaperTrading from './pages/PaperTrading';
import type { ForecastRow } from './types';
import './style.css';

type Page = 'predictions' | 'stock' | 'evaluation' | 'data' | 'paper';

const TITLES: Record<Page, string> = {
  predictions: 'Daily Predictions',
  stock: 'Stock Details',
  evaluation: 'Model Evaluation',
  data: 'Data Status',
  paper: 'Paper Trading',
};

function App() {
  const [page, setPage] = useState<Page>('predictions');
  const [symbol, setSymbol] = useState<string>('');
  const [health, setHealth] = useState<any>(null);
  const [tradeFrom, setTradeFrom] = useState<ForecastRow | null>(null);

  useEffect(() => {
    api('/api/health').then(setHealth).catch(() => setHealth(null));
    const t = setInterval(() => api('/api/health').then(setHealth).catch(() => setHealth(null)), 60000);
    return () => clearInterval(t);
  }, []);

  const openStock = (s: string) => { setSymbol(s); setPage('stock'); };
  const paperFrom = (r: ForecastRow) => { setTradeFrom(r); setPage('paper'); };
  const sections: [string, [Page, React.ReactNode][]][] = [
    ['Overview', [['predictions', <BarChart3 size={19} />], ['stock', <LineChart size={19} />]]],
    ['Model', [['evaluation', <ShieldCheck size={19} />]]],
    ['Data', [['data', <Database size={19} />]]],
    ['Simulator', [['paper', <Wallet size={19} />]]],
  ];

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandIcon"><Activity size={22} /></div>
          <div>
            <h1>Market Intelligence AI</h1>
            <p>NSE · same-day forecasts</p>
          </div>
        </div>
        <nav>
          {sections.map(([title, items]) => (
            <div key={title} className="navGroup">
              <div className="navTitle">{title}</div>
              {items.map(([k, icon]) => (
                <button key={k} className={page === k ? 'navItem active' : 'navItem'} onClick={() => setPage(k)}>
                  {icon}{TITLES[k]}
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div className="sideCard">
          <div className="avatar">PT</div>
          <div><b>Paper mode</b><small>No real orders · research only</small></div>
        </div>
      </aside>
      <div className="content">
        <header className="topbar">
          <h2>{TITLES[page]}</h2>
          <div className="status">
            {health ? (
              <>
                <span className="dot ok" /> API online · {ts(health.server_time_ist)} · <b>{health.session_phase}</b>
                <span className="chip">next session {health.next_target_session}</span>
                <span className="chip">Gemini {health.gemini_configured ? 'configured' : 'off'}</span>
              </>
            ) : (<><span className="dot bad" /> Backend offline — run start_backend.bat</>)}
          </div>
        </header>
        <main>
          {page === 'predictions' && <Predictions onOpenStock={openStock} onPaper={paperFrom} />}
          {page === 'stock' && <StockDetail symbol={symbol} onSymbol={setSymbol} />}
          {page === 'evaluation' && <Evaluation />}
          {page === 'data' && <DataStatus />}
          {page === 'paper' && <PaperTrading prefill={tradeFrom} onConsumed={() => setTradeFrom(null)} />}
          <footer>
            Forecasts are statistical estimates from unofficial free data (Yahoo Finance via yfinance). They can be wrong,
            are not guaranteed, and must not be used as the sole basis for any trade. No real orders are ever placed.
          </footer>
        </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<App />);

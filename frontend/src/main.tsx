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
  const tabs: [Page, string, React.ReactNode][] = [
    ['predictions', 'Daily Predictions', <BarChart3 size={16} />],
    ['stock', 'Stock Details', <LineChart size={16} />],
    ['evaluation', 'Model Evaluation', <ShieldCheck size={16} />],
    ['data', 'Data Status', <Database size={16} />],
    ['paper', 'Paper Trading', <Wallet size={16} />],
  ];

  return (
    <div className="app">
      <header>
        <div className="brand">
          <div className="brandIcon"><Activity /></div>
          <div>
            <h1>Indian Market Intelligence AI</h1>
            <p>NSE same-day close-return forecasts · research &amp; paper trading only · not investment advice</p>
          </div>
        </div>
        <div className="status">
          {health ? (
            <>
              <span className="dot ok" /> API online · {ts(health.server_time_ist)} · phase <b>{health.session_phase}</b>
              <br />next target session <b>{health.next_target_session}</b> · Gemini {health.gemini_configured ? 'configured' : 'off'}
            </>
          ) : (<><span className="dot bad" /> Backend offline — run start_backend.bat</>)}
        </div>
      </header>
      <nav>
        {tabs.map(([k, label, icon]) => (
          <button key={k} className={page === k ? 'tab active' : 'tab'} onClick={() => setPage(k)}>{icon}{label}</button>
        ))}
      </nav>
      <main>
        {page === 'predictions' && <Predictions onOpenStock={openStock} onPaper={paperFrom} />}
        {page === 'stock' && <StockDetail symbol={symbol} onSymbol={setSymbol} />}
        {page === 'evaluation' && <Evaluation />}
        {page === 'data' && <DataStatus />}
        {page === 'paper' && <PaperTrading prefill={tradeFrom} onConsumed={() => setTradeFrom(null)} />}
      </main>
      <footer>
        Forecasts are statistical estimates from unofficial free data (Yahoo Finance via yfinance). They can be wrong,
        are not guaranteed, and must not be used as the sole basis for any trade. No real orders are ever placed.
      </footer>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<App />);

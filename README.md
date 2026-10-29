# Indian Market Intelligence (local-first)

A runnable starter for Indian listed-equity research using free software, Yahoo Finance through `yfinance` (unofficial, best-effort), optional Gemini explanations, and local historical backtesting.

## Important limitations
- This is a research/education tool, not an investment adviser or trading system.
- The default scan is based on **daily candles**. It does not claim to provide live or intraday prices.
- Yahoo Finance is an unofficial source. Coverage, delays, rate limits, ticker mappings and availability vary. Do not redistribute data unless permitted.
- NSE universe sync is best-effort. BSE-exclusive securities can be added through `data/universe.csv` using Yahoo symbols ending in `.BO`. There is no guarantee that every listed share has a usable free Yahoo symbol.
- Gemini explains supplied evidence; it is not the source of market facts. If no evidence is available, the app says so. Gemini free quotas/model availability can change.
- Predictions are experimental probabilities, not guaranteed outcomes. Historical results do not predict future performance.

## Requirements
- Windows 10/11
- Python 3.11 or 3.12
- Node.js 20+ (LTS)
- Internet connection for market data/news and optional Gemini
- No database server required

## 1. Configure backend
Open PowerShell in this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
Copy-Item .env.example .env
```

Edit `.env` in Notepad and put your existing Gemini key after `GEMINI_API_KEY=`. Do not share the key or commit `.env` to GitHub. Gemini is optional; all non-LLM analysis works without it.

## 2. Create/update the stock universe
```powershell
python backend\sync_universe.py
```
This tries to download the current NSE equity list from an official NSE archive URL. If the source blocks the request or changes format, download the equity securities CSV manually from:
https://www.nseindia.com/static/market-data/securities-available-for-trading
and save it as `data/nse_equities.csv`.

The sync script creates/updates `data/universe.csv`. For BSE-exclusive shares, download the relevant official BSE scrip/security list and append rows to `data/universe.csv` with columns:
`symbol,name,exchange,yahoo_symbol`
Example: `500325,RELIANCE INDUSTRIES,BSE,RELIANCE.BO`
Use the correct Yahoo symbol where available. Do not assume BSE scrip codes always map cleanly to Yahoo symbols.

## 3. Start backend
From project root, with venv active:
```powershell
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
Keep this terminal open. Check http://127.0.0.1:8000/api/status and http://127.0.0.1:8000/docs.

## 4. Start React dashboard
Open a second PowerShell in the project root:
```powershell
cd frontend
npm install
npm run dev
```
Open the local URL printed by Vite (usually http://localhost:5173).

## How it works
- **Scan**: downloads recent daily candles for a universe in chunks. A full-universe scan can be slow and may hit source limits. Start with 50–100 tickers in `data/universe.csv`, verify, then expand.
- **Freshness**: each row reports the latest candle date and age in days. A market holiday/weekend is normal; stale dates are flagged. This is daily data, not live data.
- **Why moved**: the app searches Google News RSS for the selected company/symbol and passes returned headlines/URLs plus price facts to Gemini. Headlines are evidence to investigate, not proof of causation. If Gemini is not configured or rate-limited, a rule-based explanation is returned.
- **Prediction**: logistic regression predicts whether next-day return exceeds a configurable benchmark target using lagged returns, volatility and moving-average features. Backtest uses chronological out-of-sample predictions. It is a baseline, not a reliable trading signal.
- **Data files**: cached candles and scan snapshots are stored under `data/cache/` and `data/reports/`.

## Safe operation
- Never put API keys in frontend code.
- Never make trades automatically from this starter.
- Check company announcements at official NSE/BSE pages before relying on a news explanation.
- Include brokerage, STT, exchange charges, GST, stamp duty, slippage and liquidity in any real strategy evaluation.

---

# Short-term trading module (manual approval, paper-only)

This project now includes a same-day intraday research workflow for a ₹10,000 simulator and 1% risk budget (₹100 planned loss per trade). **It does not place real orders.** The watchlist uses the current `data/universe.csv`, restricted to rows marked NSE with Yahoo symbols ending `.NS`, then caps the list at `MAX_SCAN_SYMBOLS`.

## Intraday features

- **Premarket candidate list:** before the current session has intraday bars, candidates are ranked from the last available daily candle. They are marked `PREMARKET_CANDIDATE_ONLY`, have no suggested quantity or stop, and cannot be paper-approved. Free public data does not reliably expose NSE pre-open order-book data.
- **Intraday scan:** after enough 5-minute bars exist, the app calculates session VWAP, 9/20 EMA, rolling bar-volume ratio and the first-three-bar (15-minute) opening range.
- **Explainable score (0–100):** above VWAP +20; EMA9 > EMA20 +20; relative volume ≥1.5× +20 (≥1× +10); close above opening-range high +25; positive last candle +15. This is a heuristic score, not a probability. The dashboard requires score ≥60, a fresh feed and non-zero risk-sized quantity to mark a candidate eligible; eligibility is not a buy instruction.
- **Entry idea for research:** wait until after the 15-minute opening range; require a close above the opening high, above VWAP, with volume confirmation. Do not use the rule if bars are stale or incomplete. Avoid initiating new simulated entries late in the session; evaluate exits before the close.
- **Stop/target:** the watchlist estimates a stop from the lower of 1.5× rolling true-range proxy and opening-range low; target is 2R. This can make a trade too wide for the capital budget, in which case quantity is zero. Actual stop execution can gap through a stop.
- **Sizing:** risk budget is `₹10,000 × 1% = ₹100`; quantity is the minimum of `floor(₹100 / (entry − stop))` and `floor(₹10,000 / entry)`. The simulator reduces quantity further when estimated round-trip costs at the stop would exceed the ₹100 budget. It is still not a guarantee of maximum loss because real slippage, charges and gap risk can be larger than estimates.
- **Manual approval:** “Approve PAPER” creates a local journal record only after confirmation; it never calls a broker. Maximum open paper positions default to 2. Open positions can be manually closed by entering a simulated exit price.
- **Journal:** saved to `data/reports/paper_trades.json`; watchlist snapshot to `data/reports/morning_watchlist.json`; intraday cache under `data/cache/`.
- **Costs:** P&L includes configurable estimated brokerage, STT, exchange transaction charges, SEBI fee, stamp duty, GST and slippage. Estimates are illustrative, not an exact broker contract note. Adjust to the actual broker tariff and verify current rates.
- **Separate backtests:** `/api/intraday/backtest/RELIANCE.NS` runs a same-day 5-minute opening-range diagnostic on up to approximately 60 days of 5-minute bars where the provider supplies them; `/api/overnight/backtest/RELIANCE.NS` separately tests a daily-candle overnight rule. These are not directly comparable because data intervals, holding periods and available history differ. Both include estimated costs and disclose limitations.
- **Gemini:** the “Gemini explain” action calls `/api/intraday/explain/{ticker}` on demand. It sends only technical facts and retrieved headlines to the Gemini model configured by `GEMINI_MODEL`; it does not send your `.env` file or API key to the browser. Gemini is optional and must not decide entries/exits.

## Windows setup / run

Use the same setup steps above. Copy `.env.example` to `.env`, keep your existing `GEMINI_API_KEY` value only in `.env`, and review these settings:

```dotenv
SIM_CAPITAL=10000
RISK_PER_TRADE_PCT=1.0
MAX_OPEN_PAPER_POSITIONS=2
INTRADAY_STALE_MINUTES=15
SIM_SLIPPAGE_BPS=5
MAX_SCAN_SYMBOLS=250
GEMINI_MODEL=gemini-2.5-flash
```

Start the backend with `start_backend.bat` and the UI with `start_frontend.bat` (or follow the manual commands above). The local API docs are at `http://127.0.0.1:8000/docs`.

## Key endpoints

- `GET /api/intraday/status`
- `GET /api/intraday/watchlist?limit=50&refresh=true`
- `GET /api/intraday/explain/RELIANCE.NS`
- `GET /api/intraday/backtest/RELIANCE.NS`
- `GET /api/overnight/backtest/RELIANCE.NS`
- `GET /api/paper/journal`
- `POST /api/paper/open` — local paper entry only
- `POST /api/paper/close/{trade_id}` — local paper close only

## Data / compliance limits

`yfinance` documents that intraday history is limited (for example, intraday intervals cannot extend beyond the most recent 60 days, and 1-minute data is more restricted); it is an unofficial interface intended for personal/research use. It is not a dependable live execution feed. See [yfinance history docs](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html) and [yfinance disclaimer](https://ranaroussi.github.io/yfinance/). The app shows the latest bar timestamp and flags bars older than `INTRADAY_STALE_MINUTES` during market hours, but freshness checks cannot prove that the provider's data is complete or exchange-real-time.

Keep this in manual/paper mode. If you later add broker API orders or automated execution, review the current SEBI/exchange/broker requirements first; see the [SEBI retail algo-trading circular](https://www.sebi.gov.in/legal/circulars/feb-2025/safer-participation-of-retail-investors-in-algorithmic-trading_91614.html) and relevant exchange/broker rules. Nothing here promises returns or constitutes a recommendation to buy or sell a security.

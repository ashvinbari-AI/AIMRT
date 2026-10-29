# Indian Market Intelligence AI

A local Windows application that ranks liquid NSE stocks every trading day by their **model-estimated same-day closing
return**, with calibrated probabilities, prediction intervals, data-quality flags and honest walk-forward evaluation.

> **Research and paper trading only.** No broker integration, no real orders. Forecasts are statistical estimates from
> unofficial free data and can be wrong. Nothing here is investment advice, and no profit is implied or guaranteed.

---

## What it does

| Time (IST) | Step | Output |
|---|---|---|
| 08:30 | **Prepare**: NSE holiday list, liquid universe (weekly), daily candles, realised outcomes of past forecasts, retrain if model > 7 days old | `data/logs/` |
| 09:00 | **Pre-open report**: features from completed sessions + last US close → forecasts for today's close vs previous close | `data/reports/latest_morning_gainer_report.{csv,json}` |
| ~09:20 | **Post-open update**: adds today's opening price (first 5-minute bar, timestamp-checked) | same files + `latest_postopen_report.json` |

Every report row contains: rank, NSE symbol, company, previous close, latest observed price (only if actually observed,
with timestamp), expected close and 90% range, expected return %, calibrated P(close > previous close), interval,
data confidence + issues, model version and status, main contributing factors, recent headlines, risk warning, and the
forecast timestamp. History snapshots go to `data/reports/history/`, structured records to `data/imi.sqlite3`.

### Prediction target
`actual_return_pct = (actual_close / previous_close − 1) × 100` for the session being forecast.
A separate **next-session** model (`next_session_close / current_session_close − 1`, forecast after the close, no
overnight US data, delivery costs) is evaluated independently and never mixed into the same-day report.

### Engine
* **Universe**: official NSE `EQUITY_L.csv`, EQ series only → all shares by 60-session median traded value (cap 1,000) (≥ ₹10 cr/day,
  price ≥ ₹20, ≤ 3 zero-volume days). Every exclusion is counted with its reason.
* **Features** (44, all point-in-time): returns 1–20 d, gaps, ranges, SMA/EMA/MACD, RSI, ATR, realised volatility,
  relative volume, traded value, NIFTY 50 / India VIX regime, last S&P 500 / Nasdaq session, cross-sectional ranks;
  post-open adds today's opening gap and NIFTY's opening gap.
* **Models**: unconditional baseline, Logistic Regression + Ridge, and scikit-learn HistGradientBoosting — pooled across
  stocks. The simplest model that performs adequately in walk-forward validation is kept.
* **Calibration**: Platt scaling fitted on the last 20% of each training window (chronologically after the fit window).
* **Intervals**: volatility-scaled conformal residual quantiles from the same calibration window (90% target).
* **Validation**: expanding-window walk-forward (retrain every 63 sessions) + a final untouched 126-session holdout.
  Reports MAE, RMSE, directional accuracy, Brier score/skill, calibration bins, interval coverage, top-k precision,
  top-k mean and excess return (vs universe and NIFTY), open→close net simulation after costs, and breakdowns by
  market regime, VIX regime and liquidity.
* **Leakage defences**: (1) all indicators are shifted one session; (2) every row carries as-of dates that are audited;
  (3) a truncation test recomputes features after deleting all data from the forecast date onward and requires identical
  values; (4) a correlation screen against the unknown part of the outcome; (5) a shuffled-target control model. Tests
  prove that a deliberately future-dated feature is caught.
* **Model status** shown on every report:
  `validated_weak_edge` (forecast skill **and** positive net top-k open→close return in walk-forward and holdout) ·
  `forecast_skill_not_tradeable` · `experimental_no_demonstrated_edge` · `insufficient_evidence`.

---

## Install (Windows 10/11, PowerShell)

Requirements: Python 3.12 (`py -3.12`), Node.js 20+ LTS, internet access.

```powershell
cd C:\path\to\indian_market_intelligence
.\setup_windows.bat
```

`setup_windows.bat` creates `.venv`, installs pinned packages, creates `.env` from `.env.example` **only if `.env`
does not exist**, syncs the NSE symbol list, downloads five years of daily data for the liquid universe, trains and
evaluates the models (~10 minutes), and installs the dashboard packages.

Manual equivalent:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python backend\sync_universe.py --liquid
python backend\run_report.py prepare --train-if-stale
cd frontend; npm install; cd ..
```

Optional: add your key to `.env` as `GEMINI_API_KEY=...` (never commit `.env`). Gemini only rewrites the model's own
numbers and supplied headlines into plain language; reports are generated without it. `REPORT_USE_GEMINI=false` by
default so scheduled runs make no API calls; the dashboard's "Explain" button calls it on demand.

## Start

Two windows:

```powershell
.\start_backend.bat      # API on http://127.0.0.1:8000  (docs: /docs)
.\start_frontend.bat     # dashboard on http://127.0.0.1:5173
```

## Run with Docker (one command)

Requires Docker Desktop (running). From the project folder:

```powershell
docker compose up -d --build
```

Or double-click **`start_docker.bat`**. Then open **http://localhost:8090** (API docs: http://localhost:8090/docs).

* One container serves the API **and** the dashboard, and runs the daily jobs itself on NSE trading days
  (08:30 prepare, 09:00 pre-open report, 09:20 post-open update, IST). No Task Scheduler needed — but Docker Desktop
  and the PC must be running at those times.
* `./data` is mounted into the container, so reports, models, the SQLite database and paper trades are shared with the
  non-Docker setup and survive restarts. On an empty `data` folder the first start downloads everything and trains
  the models automatically (~30 minutes; progress under **Data Status → Background jobs**).
* Your `.env` (Gemini key) is read at runtime and is **not** copied into the image. Port is bound to 127.0.0.1 only.
* Don't run the Docker container and `start_backend.bat` at the same time — they share the same `data` folder.

```powershell
docker compose logs -f        # live logs
docker compose down           # stop
docker compose up -d --build  # rebuild after code changes
```

## Generate a report now

```powershell
.\.venv\Scripts\python.exe backend\run_report.py preopen     # pre-open forecast (target = today before 15:30, else next session)
.\.venv\Scripts\python.exe backend\run_report.py postopen    # only between 09:16 and 15:30 IST on a trading day
.\.venv\Scripts\python.exe backend\run_report.py status
```

Or use **Generate pre-open / Generate post-open update** on the Daily Predictions page.
Other commands: `prepare`, `train`, `backtest-overnight`, `outcomes`.

## Schedule the 09:00 report

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1   # install (08:30, 09:00, 09:20 IST, Mon–Fri)
powershell -ExecutionPolicy Bypass -File scripts\inspect_scheduled_tasks.ps1   # last/next run, result, log tail
powershell -ExecutionPolicy Bypass -File scripts\run_scheduled_task_now.ps1 -Name "IMI-AI Morning Report"
powershell -ExecutionPolicy Bypass -File scripts\remove_scheduled_tasks.ps1    # remove
```

Tasks run as your user while you are logged on. Weekends are not scheduled; NSE holidays (official holiday-master list)
are skipped by the program with a `market_closed` status. A PC that was asleep runs missed tasks on wake: a late
pre-open report is labelled as generated after the open, and a post-open run after 15:30 refuses with a clear message.
If the PC is not set to IST the installer converts the times.

## Dashboard pages
* **Daily Predictions** – latest report, model status, warnings, search/filter/sort, factors, headlines, CSV/JSON export.
* **Stock Details** – price chart, technical features, latest forecast, holdout forecast-vs-actual with interval,
  live forecast history with realised outcomes.
* **Model Evaluation** – walk-forward and holdout metrics per model, calibration plot, integrity checks, regime and
  liquidity breakdowns, overnight model, live tracking.
* **Data Status** – provider health, last retrieval, latest observation, stale instruments, universe exclusions, jobs.
* **Paper Trading** – ₹10,000 simulator, ₹100 (1%) risk budget, sizing preview, manual approval, journal with
  estimated charges and slippage, daily loss limit (₹200) and exposure limit.

## API (FastAPI, `http://127.0.0.1:8000/docs`)
`GET /api/health` · `GET /api/data/status` · `GET /api/universe` · `GET /api/report/latest?mode=` ·
`GET /api/report/history` · `POST /api/report/generate` · `GET /api/report/export/{csv|json}` · `GET /api/stock/{symbol}` ·
`GET /api/explain/{symbol}` · `POST /api/backtest/sameday` · `POST /api/backtest/overnight` · `GET /api/model/metrics` ·
`POST /api/model/train` · `POST /api/data/prepare` · `GET /api/jobs/{id}` · `GET /api/paper/journal` ·
`POST /api/paper/size` · `POST /api/paper/open` · `POST /api/paper/close/{id}` · legacy `GET /api/intraday/watchlist`.
Long operations run as background jobs; poll `/api/jobs/{id}`.

## Tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend; npm run build
```

Tests use synthetic data in a temporary folder (no network, Gemini disabled) and cover feature values on known data,
one-session shift, point-in-time audit, truncation look-ahead (and detection of an injected future feature), leakage
screen, chronological folds and holdout, learning a planted signal while a shuffled control shows none, calibration and
interval coverage, report CSV/JSON schema, stale-symbol and stale-benchmark flags, post-open bar-timestamp rules,
weekend/holiday skips, outcome filling, cost model, sizing, approval/limits and journal persistence, and API validation.

## Data sources and limitations
* **Prices**: Yahoo Finance via `yfinance` — unofficial, best-effort, may be delayed, revised or rate-limited; not
  licensed for redistribution. Daily candles for history; 5-minute bars (delayed) for the opening price and latest price.
* **No pre-open order-book data** (NSE indicative open is not available from a free authorised source), no sector,
  fundamental or historical news features. News headlines (Google News RSS, published before the forecast time) are
  attached as evidence to verify, not used by the model.
* **Survivorship bias**: the universe is today's liquid stocks applied to history; delisted names are missing. A
  point-in-time traded-value filter is applied during training to reduce, not remove, this bias.
* Costs (brokerage, STT, exchange, SEBI, stamp, GST, slippage) are estimates; verify against your broker's contract note.
* Daily price bands, halts, gaps and news can move prices far outside the interval; paper losses can exceed ₹100.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use the `.bat` files |
| `No trained 'preopen' model` | `python backend\run_report.py train` (≈7 min) |
| `Liquid universe is empty` | `python backend\sync_universe.py --liquid`; if NSE blocks the download, save the CSV from nseindia.com as `data\nse_equities.csv` and rerun |
| Many `stale` / low-confidence rows | Yahoo has not published the last session yet — rerun later; check **Data Status** |
| `NIFTY 50 latest completed session ... expected ...` warning | provider lag or an unlisted holiday; report status becomes `partial` |
| Post-open run refuses | it needs today's opening price: run 09:16–15:30 IST on a trading day |
| Gemini `quota_or_rate_limited` | free quota reached; rule-based text is used automatically |
| Dashboard shows "Backend offline" | start `start_backend.bat`; port 8000 must be free |
| Scheduled task did not run | `scripts\inspect_scheduled_tasks.ps1`; tasks need you logged on; see `data\logs\scheduled_*.log` |

## Project layout
```
backend/app/config.py          settings (.env), secret redaction
backend/app/market_calendar.py NSE trading calendar (official holiday API, cached)
backend/app/providers.py       provider adapter (Yahoo), cache, observation metadata
backend/app/universe.py        liquid universe builder
backend/app/features.py        point-in-time features + look-ahead tests
backend/app/modeling.py        models, calibration, intervals, walk-forward, metrics
backend/app/pipeline.py        prepare / train / report / outcomes / jobs
backend/app/paper.py           paper trading, costs, limits (SQLite)
backend/app/news_llm.py        news retrieval, optional Gemini explanations
backend/app/main.py            FastAPI routes
backend/app/trading.py         legacy 5-minute rule watchlist + ORB diagnostic
backend/run_report.py          CLI used by Task Scheduler
backend/tests/                 pytest suite
frontend/src/                  React + TypeScript dashboard
scripts/                       Task Scheduler install / inspect / run / remove
```

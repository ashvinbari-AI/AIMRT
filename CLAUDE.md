# CLAUDE.md — rules for this project

## The goal (owner's words, simplified)
Every trading day, tell me **which NSE shares will gain today, how much (target price), and how sure we are** —
using news, past price data and outside (third-party) data. The highest-gain shares and their target amount matter most.
The owner is a beginner who will trade real money, so **honesty beats nice-looking numbers**.

## Rules for every change
1. **Prove it before keeping it.** A new data source or feature is added one at a time and kept only if the
   walk-forward backtest (net of costs) gets better. Record the result in `data/backtests/research/`.
   If no history exists to backtest, say so on screen ("not backtested") and grade it live every day.
2. **No look-ahead.** Every feature must be known at the time of the forecast (09:00 pre-open / 09:20 post-open).
   Keep the leakage tests in `backend/tests` passing.
3. **Show the real record.** Every list shows its own graded live results and "% chance" from real outcomes,
   after costs. Never hide losing days. Never promise profit. No broker orders from this app.
4. **Targets must be honest.** A target price is the model's expected close with its range; show how often similar
   targets were actually reached.
5. **Build our own history.** Data NSE gives only for today (pre-open book, bulk/block deals, FII/DII) is archived
   daily to `data/history/nse_daily/<date>.json.gz` (`today_agent.archive`). Never delete it — after ~60 sessions
   it becomes backtestable.
6. **Self-learning loop stays on:** evening grade → health check → refit / full retrain (`pipeline.evening_learn`).
7. **Declined:** desiquant S3 news archive — do not suggest it again. Groww Trading API (paid) — owner uses only
   the Groww phone app; do not ask again.
8. **Tested and rejected** (do not retry without new data): Hold ideas "skip a share already picked in the last
   5/10/20 sessions" — worse in both years (`swing20_norepeat.json`). S11 chart indicators (ADX, Bollinger,
   EMA 9/20/50, previous-day breakout, candles, MACD cross, RSI divergence; `signals/technical.py`) — no clear gain
   on daily, 09:20 or hold-20 (`s11*.json`, `swing20_tech.json`). VWAP / opening range need minute data.
9. **`hold_share.py`** (root, + `hold_share.bat`) is the owner's standalone 1-month hold list: buy rate, sell rate,
   range, stop, chance → `hold_share/hold_share_<date>.csv`. Keep its columns stable; it reads
   `latest_swing_report.json` and makes a new one if today's is missing.
10. **Removed (2026-11-23, owner's request):** Practice trading (paper.py, its page, `/api/paper/*`) and Top gainers
    (gainers.py, its page, its evening replay). Do not bring them back. Costs now live in `app/costs.py`.

## Working with the owner
- Reply in simple English or romanized Marathi, short, no jargon. Lead with the result, then the honest caveat.
- After each request, append `{date, you_said, what_changed}` to `data/reports/user_lessons.json`
  (shown on the System page), written in the same simple romanized Marathi style.
- `start_all.py` runs the server with auto-reload; if a new page shows "Not Found", the server needs a restart.
- Run tests: `cd backend && ../.venv/Scripts/python -m pytest -q`.

## Data sources (all free unless noted)
Yahoo daily candles, NSE (universe, events, delivery, F&O, pre-open, large deals, FII/DII, filings), publisher RSS
news + Gemini summaries, global cues (US indices, crude, USD/INR, yields, metals).
Next candidates, in order of expected value: (1) a free broker API (Upstox / Angel One / Dhan) for intraday
history — lets us backtest the 9:15–9:30 move and targets (only if the owner opens such an account; they have Groww app only); (2) our own pre-open archive once ~60 days exist;
(3) GIFT Nifty at 09:00 for market direction. Paid "tip"/analyst-target sites are not used: no history to test them.

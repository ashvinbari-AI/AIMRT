"""FastAPI backend for Indian Market Intelligence AI. Interactive docs: http://127.0.0.1:8000/docs

API keys stay server-side; no route returns secrets. Paper-trading routes never contact a broker.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import db, market_calendar as cal, paper, pipeline, providers, universe
from .config import IST, settings
from .features import FEATURE_LABELS, adjusted, stock_indicators
from .modeling import load_active
from .news_llm import explain_forecast, gather_news, market_news

pipeline.setup_logging()
log = logging.getLogger("imi.api")
app = FastAPI(title="Indian Market Intelligence AI", version="2.0.0",
              description="NSE same-day close-return forecasts with walk-forward validation. Research only; "
                          "paper trading only; not investment advice.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])
SYMBOL_RE = re.compile(r"^[A-Za-z0-9&_\-^.]{1,30}$")


@app.on_event("startup")
def _startup():
    pipeline.mark_interrupted_jobs()
    from . import scheduler
    scheduler.start_if_enabled()
    n = paper.migrate_json_journal()
    if n:
        log.info("migrated %s legacy paper trades into SQLite", n)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "internal_error", "detail": str(exc)[:300]})


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve(symbol: str) -> tuple[str, dict]:
    if not SYMBOL_RE.match(symbol or ""):
        raise HTTPException(400, "Invalid symbol")
    s = symbol.upper()
    liq = universe.load_liquid()
    m = liq[(liq["yahoo_symbol"].str.upper() == s) | (liq["symbol"].str.upper() == s)]
    if m.empty:
        master = universe.load_master()
        m = master[(master["yahoo_symbol"].str.upper() == s) | (master["symbol"].str.upper() == s)]
    if m.empty:
        raise HTTPException(404, f"{symbol} is not in the NSE symbol list")
    r = m.iloc[0].to_dict()
    return r["yahoo_symbol"], r


# ----------------------------------------------------------------------------- health / status
@app.get("/api/health")
def health():
    models = db.rows("SELECT version, horizon, status, trained_at_ist FROM model_runs WHERE is_active=1")
    return {"status": "ok", "server_time_ist": datetime.now(IST).isoformat(), "session_phase": cal.session_phase(),
            "next_target_session": str(cal.target_session()), "active_models": models,
            "gemini_configured": settings.gemini_configured, "mode": "research + paper trading only",
            "scheduler": __import__("app.scheduler", fromlist=["status"]).status()}


@app.get("/api/status")
def legacy_status():
    return health()


@app.get("/api/data/status")
def data_status():
    obs = db.rows("SELECT * FROM observations_meta WHERE interval='1d'")
    hol = cal.holidays()
    now = datetime.now(IST)
    expected_prev = cal.previous_trading_day(cal.target_session(now, hol), hol)
    liq = set(pipeline.universe_tickers())
    stale = [o for o in obs if o["yahoo_symbol"] in liq and o["last_observation"] < str(expected_prev)]
    latest = max((o["last_observation"] for o in obs), default=None)
    return _clean({
        "provider": providers.YahooProvider.name,
        "provider_notes": ["Unofficial source; no SLA, possible delays and rate limits.",
                           "No NSE pre-open order-book data is available from this source.",
                           "5-minute intraday bars may be delayed; each report shows the bar timestamp used."],
        "calendar": cal.calendar_status(), "session_phase": cal.session_phase(now, hol),
        "expected_latest_completed_session": str(expected_prev),
        "universe": universe.liquid_meta(), "instruments_cached": len(obs), "latest_observation": latest,
        "stale_instruments": [{"ticker": o["yahoo_symbol"], "last_observation": o["last_observation"]} for o in stale][:100],
        "stale_count": len(stale),
        "benchmarks": [o for o in obs if o["yahoo_symbol"].startswith("^")],
        "recent_fetches": db.rows("SELECT * FROM provider_log ORDER BY id DESC LIMIT 15"),
        "last_successful_fetch": db.one("SELECT * FROM provider_log WHERE ok=1 ORDER BY id DESC LIMIT 1"),
        "last_run": _read_json(settings.reports_dir / "last_run_status.json"),
        "jobs": db.rows("SELECT * FROM jobs ORDER BY started_at_ist DESC LIMIT 10"),
    })


@app.get("/api/universe")
def get_universe():
    liq = universe.load_liquid()
    return _clean({"meta": universe.liquid_meta(), "count": len(liq), "items": liq.replace({np.nan: None}).to_dict("records")})


# ----------------------------------------------------------------------------- reports
@app.get("/api/report/latest")
def report_latest(mode: Literal["any", "preopen", "postopen"] = "any"):
    p = settings.reports_dir / ("latest_morning_gainer_report.json" if mode == "any" else f"latest_{mode}_report.json")
    rep = _read_json(p)
    if not rep:
        return {"status": "none", "message": "No report generated yet. Use POST /api/report/generate."}
    return _clean(rep)


@app.get("/api/report/history")
def report_history(limit: int = Query(30, ge=1, le=500)):
    return {"reports": db.rows("SELECT id, mode, target_session, generated_at_ist, status, model_version, model_status, "
                               "n_universe, n_analyzed, n_skipped, n_excluded, retrospective FROM reports "
                               "ORDER BY generated_at_ist DESC LIMIT ?", (limit,)),
            "live_tracking": pipeline.live_tracking_summary()}


@app.get("/api/report/id/{report_id}")
def report_by_id(report_id: str):
    r = db.one("SELECT json_path FROM reports WHERE id=?", (report_id,))
    if not r:
        raise HTTPException(404, "report not found")
    from .modeling import _local_path
    return _clean(_read_json(_local_path(r["json_path"], settings.history_dir)))


@app.get("/api/report/export/{fmt}")
def report_export(fmt: Literal["csv", "json"]):
    p = settings.reports_dir / f"latest_morning_gainer_report.{fmt}"
    if not p.exists():
        raise HTTPException(404, "No report yet")
    return FileResponse(p, filename=p.name, media_type="text/csv" if fmt == "csv" else "application/json")


class GenerateRequest(BaseModel):
    mode: Literal["preopen", "postopen"] = "preopen"
    refresh: bool = True
    with_news: bool = True
    use_gemini: bool = False


@app.post("/api/report/generate")
def report_generate(req: GenerateRequest):
    job = pipeline.start_job(f"report_{req.mode}", lambda **_: pipeline.generate_report(
        req.mode, refresh=req.refresh, with_news=req.with_news, use_gemini=req.use_gemini))
    return job


# ----------------------------------------------------------------------------- stock detail
@app.get("/api/stock/{symbol}")
def stock(symbol: str):
    t, meta = _resolve(symbol)
    df = providers.read_cached_daily(t)
    if df.empty:
        res = providers.update_daily([t], period="1y")
        df = providers.read_cached_daily(t)
        if df.empty:
            raise HTTPException(404, f"No daily data available from the provider for {t} ({res.get('error') or 'no rows'})")
    ind = stock_indicators(adjusted(df)).iloc[-1]
    hist = df.tail(250)
    history = [{"date": str(i.date()), "open": float(r.Open), "high": float(r.High), "low": float(r.Low),
                "close": float(r.Close), "volume": float(r.Volume or 0)} for i, r in hist.iterrows()]
    forecasts = db.rows("""SELECT f.target_session, f.mode, f.forecast_ts_ist, f.rank, f.expected_return_pct, f.prob_positive,
                           f.interval_low_pct, f.interval_high_pct, f.actual_return_pct, f.previous_close, f.actual_close,
                           f.data_confidence, f.model_version FROM forecasts f JOIN reports r ON r.id=f.report_id
                           WHERE f.yahoo_symbol=? ORDER BY f.forecast_ts_ist DESC LIMIT 60""", (t,))
    latest_row = None
    rep = _read_json(settings.reports_dir / "latest_morning_gainer_report.json") or {}
    for r in rep.get("rows", []):
        if r["yahoo_symbol"] == t:
            latest_row = r
    reliability = _holdout_reliability(t)
    return _clean({"meta": meta, "ticker": t, "last_candle_date": str(df.index.max().date()),
                   "technical": {k: (None if pd.isna(v) else float(v)) for k, v in ind.items()},
                   "technical_labels": FEATURE_LABELS, "history": history, "latest_forecast": latest_row,
                   "forecast_history": forecasts, "holdout_reliability": reliability,
                   "note": "Technical values are computed from completed daily candles (adjusted)."})


def _holdout_reliability(t: str) -> dict:
    files = sorted(settings.backtests_dir.glob("sameday_preopen_holdout_predictions_*.csv"))
    if not files:
        return {"available": False}
    h = pd.read_csv(files[-1])
    h = h[h["ticker"] == t]
    if h.empty:
        return {"available": False}
    y = h["target_ret"]
    return {"available": True, "source_file": files[-1].name, "n": int(len(h)),
            "period": [h["date"].min(), h["date"].max()],
            "directional_accuracy": float((np.sign(h["exp_ret"]) == np.sign(y)).mean()),
            "mae_pct": float((h["exp_ret"] - y).abs().mean() * 100),
            "brier": float(((h["prob"] - (y > 0)) ** 2).mean()),
            "interval_coverage": float(((y >= h["lo"]) & (y <= h["hi"])).mean()),
            "series": [{"date": d, "expected_pct": round(e * 100, 3), "actual_pct": round(a * 100, 3), "lo_pct": round(lo * 100, 3),
                        "hi_pct": round(hi * 100, 3)} for d, e, a, lo, hi in
                       zip(h["date"], h["exp_ret"], y, h["lo"], h["hi"])][-120:]}


@app.get("/api/explain/{symbol}")
def explain(symbol: str):
    t, _ = _resolve(symbol)
    rep = _read_json(settings.reports_dir / "latest_morning_gainer_report.json") or {}
    row = next((r for r in rep.get("rows", []) if r["yahoo_symbol"] == t), None)
    if not row:
        raise HTTPException(404, "Symbol not in the latest report")
    if not row.get("catalysts") and not row.get("announcements"):
        n = gather_news(row["name"], row["symbol"], days=3)
        row = {**row, "catalysts": n["articles"], "announcements": n["announcements"]}
    return _clean({"symbol": row["symbol"], "explanation": explain_forecast(row), "generated_at_ist": datetime.now(IST).isoformat()})


@app.get("/api/market-news")
def market_news_route(hours: int = Query(12, ge=1, le=72), india_only: bool = False):
    """Market-wide headlines: LiveSquawk public feed + Indian publishers' market RSS, with reliability levels."""
    return _clean(market_news(hours=hours, india_relevant_only=india_only))


@app.get("/api/news/{symbol}")
def news(symbol: str, days: int = Query(3, ge=1, le=14)):
    """Official NSE announcements + Indian business-news headlines for any NSE share (on demand, cached 10 min)."""
    t, meta = _resolve(symbol)
    return _clean(gather_news(str(meta.get("name") or meta.get("symbol")), str(meta.get("symbol") or t.replace(".NS", "")), days=days))


# ----------------------------------------------------------------------------- models / backtests
@app.get("/api/model/metrics")
def model_metrics():
    out = {}
    for mode in ("preopen", "postopen"):
        m, run = load_active(mode)
        out[mode] = None if not run else {k: run.get(k) for k in ["version", "model_type", "status", "trained_at_ist",
                                                                  "train_start", "train_end", "n_rows", "policy", "metrics"]}
        full = _read_json(settings.backtests_dir / f"sameday_{mode}_latest.json")
        if full and out[mode] is not None:
            out[mode]["evaluation"] = {k: full.get(k) for k in ["walk_forward", "holdout", "folds", "sanity_shuffled_target",
                                                               "leakage_screen", "lookahead_truncation_test", "point_in_time_audit",
                                                               "selection_reason", "limitations", "usable_rows", "excluded_rows",
                                                               "n_sessions", "data_sources", "generated_at_ist"]}
    ov = _read_json(settings.backtests_dir / "overnight_latest.json")
    out["overnight"] = None if not ov else {k: ov.get(k) for k in ["status", "chosen_model", "ranking_policy", "walk_forward",
                                                                   "holdout", "target_definition", "trade_simulation",
                                                                   "sanity_shuffled_target", "generated_at_ist", "limitations"]}
    out["live_tracking"] = pipeline.live_tracking_summary()
    return _clean(out)


class BacktestRequest(BaseModel):
    mode: Literal["preopen", "postopen"] = "preopen"


@app.post("/api/backtest/sameday")
def backtest_sameday(req: BacktestRequest):
    return pipeline.start_job(f"backtest_{req.mode}", pipeline.backtest, req.mode)


@app.post("/api/backtest/overnight")
def backtest_overnight():
    return pipeline.start_job("backtest_overnight", pipeline.backtest, "overnight")


@app.post("/api/model/train")
def model_train():
    return pipeline.start_job("train", pipeline.train)


@app.post("/api/data/prepare")
def data_prepare():
    return pipeline.start_job("prepare", lambda **_: pipeline.prepare())


@app.get("/api/jobs")
def jobs():
    return db.rows("SELECT * FROM jobs ORDER BY started_at_ist DESC LIMIT 20")


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not j:
        raise HTTPException(404, "job not found")
    return j


# ----------------------------------------------------------------------------- paper trading
class SizeRequest(BaseModel):
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)


class PaperOpenRequest(BaseModel):
    ticker: str = Field(min_length=3, max_length=30, pattern=r"^[A-Za-z0-9&_\-]+\.NS$")
    symbol: str = ""
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_price: float | None = Field(default=None, gt=0)
    quantity: int = Field(gt=0, le=1_000_000)
    manual_approval: bool = False
    forecast_id: int | None = None
    model_version: str | None = None
    data_source: str | None = None
    data_timestamp: str | None = None
    notes: str = Field(default="Manual approval for paper trade only", max_length=500)


class PaperCloseRequest(BaseModel):
    exit_price: float = Field(gt=0)
    notes: str = Field(default="Manual paper close", max_length=500)


@app.get("/api/paper/journal")
def paper_journal():
    return _clean(paper.journal_summary())


@app.post("/api/paper/size")
def paper_size(req: SizeRequest):
    try:
        return paper.size_position(req.entry_price, req.stop_loss, paper.account_state()["cash_available_inr"])
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/paper/open")
def paper_open(req: PaperOpenRequest):
    try:
        return paper.paper_open(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/paper/close/{trade_id}")
def paper_close(trade_id: str, req: PaperCloseRequest):
    if not re.match(r"^[a-f0-9]{8}$", trade_id):
        raise HTTPException(400, "Invalid trade id")
    try:
        return paper.paper_close(trade_id, req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))


# ----------------------------------------------------------------------------- legacy intraday watchlist
from . import trading as trading_module  # noqa: E402


@app.get("/api/intraday/watchlist")
def intraday_watchlist(limit: int = Query(default=30, ge=1, le=200), refresh: bool = True):
    return _clean(trading_module.build_watchlist(limit=limit, refresh=refresh))


@app.get("/api/intraday/backtest/{ticker}")
def intraday_backtest(ticker: str):
    t, _ = _resolve(ticker)
    return _clean(trading_module.backtest_intraday(t))


# ----------------------------------------------------------------------------- built dashboard (Docker / single-port mode)
from .config import ROOT as _ROOT
_DIST = _ROOT / "frontend" / "dist"
if _DIST.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="dashboard")

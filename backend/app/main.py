from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pandas as pd
from .core import (ROOT, DATA, utc_now, load_universe, scan_market, get_history,
                   analyze_history, news_for_stock, rule_explanation, gemini_explanation,
                   prediction_for_stock, run_backtest, MAX_SCAN)

app = FastAPI(title="Indian Market Intelligence API", version="1.0.0",
              description="Local-first research tool; daily candles are not live market data.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
                   allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

@app.get("/api/status")
def status():
    u=load_universe()
    return {"status":"ok","server_time_utc":utc_now(),"universe_file":str(DATA/"universe.csv"),
            "universe_count":len(u),"default_scan_limit":MAX_SCAN,
            "data_source":"Yahoo Finance via yfinance; unofficial and best-effort",
            "data_mode":"daily candles; not live intraday","gemini_configured":bool(__import__("os").getenv("GEMINI_API_KEY","").strip())}

@app.get("/api/universe")
def universe():
    df=load_universe()
    return {"count":len(df),"items":df.head(10000).to_dict("records")}

@app.get("/api/scan")
def scan(limit: int = Query(default=100, ge=1, le=2000), refresh: bool = False):
    return scan_market(limit=limit, refresh=refresh)

@app.get("/api/stock/{ticker}")
def stock(ticker: str):
    if "/" in ticker or ".." in ticker:
        raise HTTPException(400,"Invalid ticker")
    u=load_universe()
    matches=u[u["yahoo_symbol"].str.upper()==ticker.upper()]
    if matches.empty:
        # Allow direct Yahoo symbol for testing, but no path characters.
        if not all(c.isalnum() or c in ".-_^=&" for c in ticker):
            raise HTTPException(400,"Invalid ticker")
        meta={"symbol":ticker.split(".")[0],"name":ticker,"exchange":"BSE" if ticker.endswith(".BO") else "NSE"}
        ysym=ticker
    else:
        meta=matches.iloc[0].to_dict(); ysym=meta["yahoo_symbol"]
    df=get_history(ysym, period="1y", refresh=True)
    if df.empty: raise HTTPException(404,"No daily history available from the free source for this ticker.")
    a=analyze_history(ysym,df,meta)
    hist=[]
    for idx,row in df.tail(120).iterrows():
        hist.append({"date":str(pd.Timestamp(idx).date()),"close":float(row["Close"]),
                     "volume":float(row.get("Volume",0) or 0)})
    return {"stock":a,"history":hist}

@app.get("/api/explain/{ticker}")
def explain(ticker: str):
    result=stock(ticker)
    s=result["stock"]
    articles=news_for_stock(s["name"],s["symbol"])
    out=gemini_explanation(s,articles) or rule_explanation(s,articles)
    out["stock"]=s
    out["generated_at_utc"]=utc_now()
    return out

@app.get("/api/predict/{ticker}")
def predict(ticker: str):
    return prediction_for_stock(ticker)

@app.get("/api/backtest/{ticker}")
def backtest(ticker: str, threshold: float = Query(default=0.005, ge=-0.1, le=0.1)):
    return run_backtest(ticker,threshold)

@app.get("/api/news/{ticker}")
def news(ticker: str):
    result=stock(ticker)
    s=result["stock"]
    return {"symbol":s["symbol"],"articles":news_for_stock(s["name"],s["symbol"]),"as_of_utc":utc_now()}

# Short-term trading research endpoints. All order endpoints are PAPER ONLY.
from pydantic import BaseModel, Field
from . import trading as trading_module

class PaperOpenRequest(BaseModel):
    ticker: str = Field(min_length=3, max_length=30)
    symbol: str = ""
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_price: float | None = Field(default=None, gt=0)
    quantity: int = Field(gt=0, le=1000000)
    notes: str = "Manual approval for paper trade only"

class PaperCloseRequest(BaseModel):
    exit_price: float = Field(gt=0)
    notes: str = "Manual paper close"

@app.get("/api/intraday/status")
def intraday_status():
    return {"mode":"PAPER_ONLY_NO_BROKER_ORDER","market_timezone":"Asia/Kolkata","bar_interval":"5m",
            "stale_threshold_minutes":trading_module.STALE_MINUTES,"capital_inr":trading_module.CAPITAL,
            "risk_budget_inr":round(trading_module.CAPITAL*trading_module.RISK_PCT/100,2),
            "source":"Yahoo Finance via yfinance (unofficial; no real-time guarantee)",
            "warning":"Not a broker feed. During market hours stale bars are blocked from tradeable_signal."}

@app.get("/api/intraday/watchlist")
def intraday_watchlist(limit: int = Query(default=50, ge=1, le=500), refresh: bool = True):
    return trading_module.build_watchlist(limit=limit, refresh=refresh)

@app.get("/api/intraday/backtest/{ticker}")
def intraday_backtest(ticker: str):
    if "/" in ticker or ".." in ticker or not all(c.isalnum() or c in ".-_^=&" for c in ticker):
        raise HTTPException(400,"Invalid ticker")
    return trading_module.backtest_intraday(ticker)

@app.get("/api/overnight/backtest/{ticker}")
def overnight_backtest(ticker: str):
    if "/" in ticker or ".." in ticker or not all(c.isalnum() or c in ".-_^=&" for c in ticker):
        raise HTTPException(400,"Invalid ticker")
    return trading_module.backtest_overnight(ticker)

@app.get("/api/paper/journal")
def paper_journal(): return trading_module.journal_summary()

@app.post("/api/paper/open")
def paper_open(req: PaperOpenRequest):
    try: return trading_module.paper_open(req.model_dump())
    except ValueError as e: raise HTTPException(400,str(e))

@app.post("/api/paper/close/{trade_id}")
def paper_close(trade_id: str, req: PaperCloseRequest):
    try: return trading_module.paper_close(trade_id,req.model_dump())
    except ValueError as e: raise HTTPException(400,str(e))

@app.get("/api/intraday/explain/{ticker}")
def intraday_explain(ticker: str):
    if "/" in ticker or ".." in ticker or not all(c.isalnum() or c in ".-_^=&" for c in ticker):
        raise HTTPException(400,"Invalid ticker")
    try: return trading_module.explain_intraday(ticker)
    except ValueError as e: raise HTTPException(400,str(e))

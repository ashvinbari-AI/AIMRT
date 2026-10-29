from pathlib import Path
from datetime import datetime, timezone
import os, json, math, time, re
import numpy as np
import pandas as pd
import yfinance as yf
import requests
import feedparser
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
CACHE = DATA / "cache"
REPORTS = DATA / "reports"
CACHE.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
MAX_SCAN = int(os.getenv("MAX_SCAN_SYMBOLS", "250"))
HISTORY_PERIOD = os.getenv("HISTORY_PERIOD", "1y")
STALE_AFTER = int(os.getenv("STALE_AFTER_DAYS", "4"))

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def load_universe():
    p = DATA / "universe.csv"
    if not p.exists():
        # Safe starter universe; replace with a synced official universe.
        starter = [
            ("RELIANCE","Reliance Industries","NSE","RELIANCE.NS"),
            ("TCS","Tata Consultancy Services","NSE","TCS.NS"),
            ("HDFCBANK","HDFC Bank","NSE","HDFCBANK.NS"),
            ("INFY","Infosys","NSE","INFY.NS"),
            ("ICICIBANK","ICICI Bank","NSE","ICICIBANK.NS"),
            ("SBIN","State Bank of India","NSE","SBIN.NS"),
            ("ITC","ITC","NSE","ITC.NS"),
            ("LT","Larsen & Toubro","NSE","LT.NS"),
            ("BHARTIARTL","Bharti Airtel","NSE","BHARTIARTL.NS"),
            ("AXISBANK","Axis Bank","NSE","AXISBANK.NS"),
        ]
        pd.DataFrame(starter, columns=["symbol","name","exchange","yahoo_symbol"]).to_csv(p,index=False)
    df = pd.read_csv(p).fillna("")
    for c in ["symbol","name","exchange","yahoo_symbol"]:
        if c not in df: df[c] = ""
    df["yahoo_symbol"] = df["yahoo_symbol"].astype(str).str.strip()
    return df[df["yahoo_symbol"].str.len() > 0].drop_duplicates("yahoo_symbol")

def cache_path(ticker):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", ticker)
    return CACHE / f"{safe}.csv"

def get_history(ticker, period=HISTORY_PERIOD, refresh=False):
    p = cache_path(ticker)
    if not refresh and p.exists():
        try:
            df = pd.read_csv(p, parse_dates=["Date"], index_col="Date")
            if not df.empty and (pd.Timestamp.now(tz="UTC") - pd.Timestamp(df.index.max()).tz_localize("UTC") if pd.Timestamp(df.index.max()).tzinfo is None else pd.Timestamp.now(tz="UTC") - pd.Timestamp(df.index.max())).total_seconds() < 4*3600:
                return df
        except Exception:
            pass
    try:
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, threads=False, timeout=20)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename_axis("Date")
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_csv(p, index=True)
        return df
    except Exception as e:
        print(f"History failed for {ticker}: {e}")
        return pd.DataFrame()

def clean_num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

def analyze_history(ticker, df, meta=None):
    if df is None or df.empty or len(df) < 2:
        return None
    df = df.dropna(subset=["Close"]).copy()
    if len(df) < 2: return None
    close = df["Close"].astype(float)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    change = (float(last["Close"]) / float(prev["Close"]) - 1) * 100 if float(prev["Close"]) else 0
    vol = df["Volume"].astype(float) if "Volume" in df else pd.Series(dtype=float)
    avg_vol = float(vol.iloc[-21:-1].mean()) if len(vol) > 2 else 0
    rel_vol = float(vol.iloc[-1] / avg_vol) if avg_vol > 0 else None
    sma20 = float(close.tail(20).mean())
    sma50 = float(close.tail(50).mean()) if len(close) >= 50 else None
    high20 = float(df["High"].tail(20).max()) if "High" in df else None
    last_date = pd.Timestamp(df.index[-1])
    if last_date.tzinfo is not None: last_date = last_date.tz_convert(None)
    age = max(0, (pd.Timestamp.now().normalize() - last_date.normalize()).days)
    meta = meta or {}
    return {
        "symbol": str(meta.get("symbol") or ticker.split(".")[0]),
        "name": str(meta.get("name") or ticker),
        "exchange": str(meta.get("exchange") or ("BSE" if ticker.endswith(".BO") else "NSE")),
        "yahoo_symbol": ticker,
        "price": clean_num(last["Close"]),
        "previous_close": clean_num(prev["Close"]),
        "change_pct": clean_num(change),
        "volume": clean_num(last.get("Volume")),
        "avg_volume_20d": clean_num(avg_vol),
        "relative_volume": clean_num(rel_vol),
        "sma20": clean_num(sma20),
        "sma50": clean_num(sma50),
        "high20": clean_num(high20),
        "last_candle_date": last_date.strftime("%Y-%m-%d"),
        "data_age_days": age,
        "stale": age > STALE_AFTER,
        "data_type": "daily_adjusted_candles_unofficial_yfinance",
        "data_fetched_at_utc": utc_now(),
    }

def scan_market(limit=None, refresh=False):
    universe = load_universe()
    max_count = min(len(universe), int(limit or MAX_SCAN))
    universe = universe.head(max_count)
    results, errors = [], []
    for i, row in enumerate(universe.to_dict("records"), 1):
        ticker = row["yahoo_symbol"]
        df = get_history(ticker, refresh=refresh)
        if df.empty:
            errors.append(ticker)
        else:
            item = analyze_history(ticker, df, row)
            if item: results.append(item)
        if i % 25 == 0:
            time.sleep(0.15)
    out = pd.DataFrame(results)
    if not out.empty:
        out = out.sort_values("change_pct", ascending=False)
        out.to_json(REPORTS / "latest_scan.json", orient="records", indent=2)
    return {
        "as_of_utc": utc_now(),
        "source": "Yahoo Finance via yfinance (unofficial, best effort)",
        "data_type": "daily candles; not live intraday data",
        "universe_count": int(len(universe)),
        "successful_count": len(results),
        "failed_count": len(errors),
        "failed_symbols_sample": errors[:25],
        "results": results,
    }

def news_for_stock(name, symbol, max_items=6):
    query = requests.utils.quote(f'"{name}" stock India')
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        articles = []
        for e in feed.entries[:max_items]:
            articles.append({
                "title": str(getattr(e, "title", "")),
                "url": str(getattr(e, "link", "")),
                "published": str(getattr(e, "published", "")),
                "source": str(getattr(getattr(e, "source", {}), "title", "")) if getattr(e, "source", None) else "",
            })
        return articles
    except Exception:
        return []

def rule_explanation(stock, articles):
    move = stock.get("change_pct") or 0
    rv = stock.get("relative_volume")
    signals=[]
    if move >= 2: signals.append("The latest daily candle shows a positive move of at least 2%.")
    elif move > 0: signals.append("The latest daily candle is positive, but the move alone does not establish a catalyst.")
    elif move < 0: signals.append("The latest daily candle is negative; this is not a gainer on the latest candle.")
    if rv is not None and rv >= 1.5: signals.append(f"Volume is about {rv:.1f} times its recent 20-session average.")
    elif rv is not None: signals.append(f"Volume is about {rv:.1f} times its recent 20-session average.")
    if stock.get("price") and stock.get("sma20") and stock["price"] > stock["sma20"]:
        signals.append("Price is above its 20-session moving average.")
    if articles:
        signals.append("News headlines were found for further verification; headline timing and relevance must be checked.")
    else:
        signals.append("No relevant headline was retrieved by the free news search. The catalyst is unknown.")
    return {"summary":" ".join(signals),"evidence_quality":"rule_based; catalyst not confirmed","articles":articles,
            "caution":"Correlation is not causation. Verify material events against official company/exchange disclosures."}

def gemini_explanation(stock, articles):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        prompt = f"""
You are an evidence-grounded stock-market research assistant, not an investment adviser.
Use only the supplied data. Never invent news, prices, dates, causes, or facts.
If the supplied evidence does not prove the catalyst, explicitly say "cause not confirmed".
Distinguish observed facts from hypotheses. Mention that daily candle data is not live.
Return concise plain text with: Observed move; Technical/volume signals; News evidence with dates/source; Plausible explanation vs confirmed facts; Risks and missing evidence.
Stock data JSON: {json.dumps(stock, ensure_ascii=False)}
News headlines JSON: {json.dumps(articles, ensure_ascii=False)}
"""
        response = client.models.generate_content(model=model, contents=prompt)
        return {"summary": response.text or "Gemini returned an empty response.",
                "evidence_quality":"Gemini synthesis of supplied data; verify original sources",
                "articles":articles,
                "caution":"AI-generated interpretation can be wrong. Headlines are not proof of causation."}
    except Exception as e:
        return {"summary":f"Gemini unavailable; using rule-based fallback. Details: {str(e)[:220]}",
                "evidence_quality":"fallback","articles":articles,
                "caution":"Verify material events against official company/exchange disclosures."}

def features_for_history(df):
    d = df.copy()
    close = d["Close"].astype(float)
    d["ret1"] = close.pct_change()
    d["ret2"] = close.pct_change(2)
    d["ret5"] = close.pct_change(5)
    d["volatility10"] = d["ret1"].rolling(10).std()
    d["sma_gap20"] = close / close.rolling(20).mean() - 1
    d["sma_gap50"] = close / close.rolling(50).mean() - 1
    if "Volume" in d:
        d["volume_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean()
    else:
        d["volume_ratio"] = 1.0
    d["target_return"] = close.shift(-1) / close - 1
    return d.replace([np.inf, -np.inf], np.nan)

def run_backtest(ticker, threshold=0.005):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    df = get_history(ticker, period="5y", refresh=True)
    if df.empty or len(df) < 180:
        return {"symbol":ticker,"error":"Not enough historical data for a chronological backtest (need at least ~180 daily candles)."}
    d = features_for_history(df)
    cols = ["ret1","ret2","ret5","volatility10","sma_gap20","sma_gap50","volume_ratio"]
    d = d.dropna(subset=["target_return"])
    # Features at t predict next session outcome t+1. Keep rows with usable features, impute remaining values inside model.
    X = d[cols].replace([np.inf,-np.inf],np.nan)
    y = (d["target_return"] > threshold).astype(int)
    first_test = max(120, int(len(d)*0.70))
    preds=[]
    for i in range(first_test, len(d)):
        train_end = i
        if train_end < 100: continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        model.fit(X.iloc[:train_end], y.iloc[:train_end])
        p = float(model.predict_proba(X.iloc[[i]])[0][1])
        preds.append({"date":str(pd.Timestamp(d.index[i]).date()),"probability":p,
                      "actual_return":float(d["target_return"].iloc[i]),
                      "actual_positive":int(y.iloc[i])})
    if not preds:
        return {"symbol":ticker,"error":"No out-of-sample predictions could be generated."}
    p_df=pd.DataFrame(preds)
    selected=p_df[p_df["probability"]>=0.60]
    # Simple long-only diagnostic; not a strategy recommendation. Assumes close-to-close return after signal.
    trades=len(selected)
    hit=float((selected["actual_return"]>threshold).mean()) if trades else None
    avg=float(selected["actual_return"].mean()) if trades else None
    cumulative=float((1+selected["actual_return"]).prod()-1) if trades else None
    return {
        "symbol":ticker,"target":"next-session return > {:.2%}".format(threshold),
        "test_predictions":len(p_df),"signal_threshold_probability":0.60,"signals":trades,
        "signal_hit_rate":hit,"mean_next_session_return":avg,"compounded_return_before_costs":cumulative,
        "base_rate":float(y.iloc[first_test:].mean()),"brier_score":None,
        "disclaimer":"Exploratory walk-forward test; excludes fees, taxes, slippage, survivorship bias and execution constraints. Not proof of future edge.",
        "recent_predictions":preds[-20:],
    }

def prediction_for_stock(ticker):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    df = get_history(ticker, period="5y", refresh=False)
    if df.empty or len(df) < 150:
        return {"symbol":ticker,"status":"insufficient_data","message":"Need at least 150 daily candles."}
    d = features_for_history(df)
    cols = ["ret1","ret2","ret5","volatility10","sma_gap20","sma_gap50","volume_ratio"]
    # Latest row features are known at latest candle close; target is next session.
    latest = d.iloc[[-1]][cols]
    train = d.dropna(subset=["target_return"])
    X = train[cols]
    y = (train["target_return"] > 0.005).astype(int)
    if len(train) < 100 or y.nunique() < 2:
        return {"symbol":ticker,"status":"insufficient_data","message":"Not enough varied historical outcomes."}
    model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced"))
    model.fit(X,y)
    prob=float(model.predict_proba(latest)[0][1])
    return {"symbol":ticker,"status":"experimental","probability_next_session_return_over_0_5pct":prob,
            "latest_candle_date":str(pd.Timestamp(df.index[-1]).date()),
            "target":"next-session close-to-close return greater than +0.5%",
            "model":"LogisticRegression on lagged price/volume features",
            "warning":"Experimental estimate, not a recommendation; model may be poorly calibrated and does not include news or transaction costs."}

"""Intraday research, risk sizing, paper trading and backtests.

Free-source prices are best-effort and NOT guaranteed real-time. Never use this
module to place live orders. All paper orders are local records only.
"""
from pathlib import Path
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo
import json, math, os, uuid
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
REPORTS = DATA / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
IST = ZoneInfo("Asia/Kolkata")
CAPITAL = float(os.getenv("SIM_CAPITAL", "10000"))
RISK_PCT = float(os.getenv("RISK_PER_TRADE_PCT", "1.0"))
MAX_OPEN = int(os.getenv("MAX_OPEN_PAPER_POSITIONS", "2"))
STALE_MINUTES = int(os.getenv("INTRADAY_STALE_MINUTES", "15"))


def now_ist(): return datetime.now(IST)
def iso_now(): return now_ist().isoformat()
def safe_float(v, default=None):
    try:
        x=float(v)
        return x if math.isfinite(x) else default
    except Exception: return default

def load_json(path, default):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except Exception: return default

def save_json(path, obj): path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def universe():
    p=DATA/"universe.csv"
    if not p.exists(): return pd.DataFrame(columns=["symbol","name","exchange","yahoo_symbol"])
    d=pd.read_csv(p).fillna("")
    for c in ["symbol","name","exchange","yahoo_symbol"]:
        if c not in d: d[c]=""
    d["yahoo_symbol"]=d["yahoo_symbol"].astype(str).str.strip()
    # Prioritize NSE only for this version; limit universe to configured scan size.
    d=d[d["exchange"].astype(str).str.upper().eq("NSE") & d["yahoo_symbol"].str.endswith(".NS")]
    return d.drop_duplicates("yahoo_symbol").head(int(os.getenv("MAX_SCAN_SYMBOLS","250")))

def fetch_intraday(ticker, refresh=True, period="5d"):
    """5-minute bars; yfinance history is limited and not an exchange-grade live feed."""
    cache=DATA/"cache"/f"intraday_{ticker.replace('.','_')}.csv"
    DATA.joinpath("cache").mkdir(parents=True, exist_ok=True)
    if not refresh and cache.exists():
        try:
            df=pd.read_csv(cache, parse_dates=["Datetime"], index_col="Datetime")
            if not df.empty: return _normalize(df)
        except Exception: pass
    try:
        if period == "60d":
            start=(now_ist().date()-timedelta(days=59)).isoformat()
            end=(now_ist().date()+timedelta(days=1)).isoformat()
            df=yf.download(ticker, start=start, end=end, interval="5m", auto_adjust=False, progress=False, threads=False, timeout=20)
        else:
            df=yf.download(ticker, period="5d", interval="5m", auto_adjust=False, progress=False, threads=False, timeout=15)
        if df is None or df.empty: return pd.DataFrame()
        if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
        df=df.rename_axis("Datetime")
        df.index=pd.to_datetime(df.index)
        df=_normalize(df)
        if not df.empty: df.to_csv(cache, index_label="Datetime")
        return df
    except Exception: return pd.DataFrame()

def _normalize(df):
    d=df.copy()
    d.columns=[str(c).title() for c in d.columns]
    required=[c for c in ["Open","High","Low","Close","Volume"] if c in d.columns]
    d=d[required].dropna(subset=["Close"]).sort_index()
    d=d[~d.index.duplicated(keep="last")]
    if d.index.tz is None: d.index=d.index.tz_localize(IST, ambiguous="NaT", nonexistent="shift_forward")
    else: d.index=d.index.tz_convert(IST)
    return d

def freshness(df):
    if df.empty: return {"fresh":False,"age_minutes":None,"latest_bar_ist":None,"reason":"No intraday bars returned"}
    stamp=pd.Timestamp(df.index.max()).to_pydatetime()
    age=max(0.0,(now_ist()-stamp).total_seconds()/60)
    # During market hours, flag bars older than configured threshold. Outside hours, still report age.
    n=now_ist(); market_day=n.weekday()<5; market_open=dtime(9,15)<=n.time()<=dtime(15,30)
    fresh=(age<=STALE_MINUTES) if market_day and market_open else True
    return {"fresh":fresh,"age_minutes":round(age,1),"latest_bar_ist":stamp.isoformat(),
            "reason":"Within configured age threshold" if fresh else f"Latest bar is {age:.1f} minutes old; threshold {STALE_MINUTES} minutes"}

def enrich_intraday(df):
    d=df.copy()
    if d.empty: return d
    typical=(d["High"]+d["Low"]+d["Close"])/3
    vol=d["Volume"].fillna(0).clip(lower=0)
    d["VWAP"]=(typical*vol).groupby(d.index.date).cumsum()/vol.groupby(d.index.date).cumsum().replace(0,np.nan)
    d["ATR"]=(d["High"]-d["Low"]).rolling(14,min_periods=3).mean()
    d["VolAvg"]=vol.rolling(20,min_periods=5).mean()
    d["RelVol"]=vol/d["VolAvg"].replace(0,np.nan)
    d["EMA9"]=d["Close"].ewm(span=9,adjust=False).mean()
    d["EMA20"]=d["Close"].ewm(span=20,adjust=False).mean()
    d["SessionDate"]=[x.date() for x in d.index]
    return d

def score_stock(row, session):
    # 0-100 explainable rule score, not a calibrated probability.
    pts={"above_vwap":20 if row.Close>row.VWAP else 0,
         "ema_trend":20 if row.EMA9>row.EMA20 else 0,
         "relative_volume":20 if safe_float(row.RelVol,0)>=1.5 else (10 if safe_float(row.RelVol,0)>=1 else 0),
         "opening_range_breakout":25 if row.Close>session["opening_high"] else 0,
         "positive_bar_momentum":15 if row.Close>row.Open else 0}
    total=sum(pts.values())
    reasons=[]
    for k,v in pts.items():
        labels={"above_vwap":"Price above session VWAP","ema_trend":"9-EMA above 20-EMA","relative_volume":f"Relative bar volume {safe_float(row.RelVol,0):.2f}x","opening_range_breakout":"Close above first-15-minute high" if pts[k] else "No confirmed opening-range breakout","positive_bar_momentum":"Latest 5-minute candle closed above open"}
        if v: reasons.append(labels[k])
    if not reasons: reasons=["No positive rule conditions currently confirmed"]
    return total,pts,reasons

def build_watchlist(limit=50, refresh=True):
    u=universe().head(max(1,min(int(limit),500)))
    results=[]; failed=[]
    for row in u.to_dict("records"):
        ticker=row["yahoo_symbol"]
        bars=fetch_intraday(ticker, refresh=refresh)
        if bars.empty: failed.append(ticker); continue
        d=enrich_intraday(bars)
        today=now_ist().date()
        session=d[d["SessionDate"]==today]
        if session.empty:
            # Pre-market candidate list from daily history; explicitly not an intraday signal.
            try:
                daily=yf.download(ticker,period="3mo",interval="1d",auto_adjust=False,progress=False,threads=False,timeout=12)
                if isinstance(daily.columns,pd.MultiIndex): daily.columns=daily.columns.get_level_values(0)
                daily=daily.dropna(subset=["Close"])
                if len(daily)<22: continue
                lastd=daily.iloc[-1]; prevd=daily.iloc[-2]
                chg=(float(lastd.Close)/float(prevd.Close)-1)*100 if float(prevd.Close) else 0
                avg=float(daily.Volume.iloc[-21:-1].mean()) if len(daily)>2 else 0
                rv=float(lastd.Volume/avg) if avg>0 else None
                score=(25 if chg>0 else 0)+(25 if rv is not None and rv>=1.5 else 10 if rv is not None and rv>=1 else 0)+(25 if float(lastd.Close)>float(daily.Close.tail(20).mean()) else 0)+(25 if chg>=1 else 0)
                results.append({"symbol":row.get("symbol"),"name":row.get("name"),"exchange":"NSE","ticker":ticker,
                  "price":round(float(lastd.Close),2),"score":score,"score_components":{"positive_previous_session":25 if chg>0 else 0,"relative_volume":25 if rv is not None and rv>=1.5 else 10 if rv is not None and rv>=1 else 0,"above_sma20":25 if float(lastd.Close)>float(daily.Close.tail(20).mean()) else 0,"prior_move":25 if chg>=1 else 0},
                  "reasons":[f"Previous daily candle change {chg:+.2f}%",f"Previous session relative volume {rv:.2f}x" if rv is not None else "Previous session relative volume unavailable","PRE-MARKET CANDIDATE ONLY — wait for intraday confirmation"],
                  "relative_volume":rv,"vwap":None,"ema9":None,"ema20":None,"opening_range_high":None,"opening_range_low":None,"stop_loss":None,"target_2R":None,
                  "risk_budget_inr":round(CAPITAL*RISK_PCT/100,2),"suggested_quantity":0,"estimated_gross_value":0,
                  "freshness":{"fresh":False,"age_minutes":None,"latest_bar_ist":str(pd.Timestamp(daily.index[-1]).date()),"reason":"Daily historical candle only; intraday confirmation unavailable"},
                  "data_source":"Yahoo Finance via yfinance (unofficial; best-effort)","data_interval":"1d premarket candidate","tradeable_signal":False,"mode":"PREMARKET_CANDIDATE_ONLY","as_of_ist":iso_now()})
            except Exception: failed.append(ticker)
            continue
        # Opening range = first 3 five-minute candles; don't score until >= 4 bars.
        session=session.between_time("09:15","15:30")
        if len(session)<4: continue
        opening=session.iloc[:3]
        opening_high=float(opening["High"].max())
        opening_low=float(opening["Low"].min())
        last=session.iloc[-1]
        sess={"opening_high":opening_high,"opening_low":opening_low}
        score,parts,reasons=score_stock(last,sess)
        fresh=freshness(bars)
        current=now_ist()
        entry_window=(current.weekday()<5 and dtime(9,30)<=current.time()<=dtime(14,45) and session.index[-1].date()==current.date())
        risk_atr=safe_float(last.get("ATR"),None)
        entry=safe_float(last.Close)
        stop=None if risk_atr is None else round(min(entry-risk_atr*1.5, opening_low),2)
        if stop is not None and stop>=entry: stop=round(entry-max(risk_atr or 0, entry*0.005),2)
        risk_per_share=(entry-stop) if stop and entry>stop else None
        risk_budget=CAPITAL*RISK_PCT/100
        qty_by_risk=math.floor(risk_budget/risk_per_share) if risk_per_share and risk_per_share>0 else 0
        qty_by_capital=math.floor(CAPITAL/entry) if entry>0 else 0
        qty=max(0,min(qty_by_risk,qty_by_capital))
        # Include estimated round-trip costs at the stop in the ₹100 risk budget.
        while qty>0 and risk_per_share and ((risk_per_share*qty)+estimate_costs(entry*qty,stop*qty)["total_estimated_cost"] > risk_budget):
            qty-=1
        results.append({"symbol":row.get("symbol"),"name":row.get("name"),"exchange":"NSE","ticker":ticker,
          "price":round(entry,2),"score":score,"score_components":parts,"reasons":reasons,"mode":"INTRADAY_CONFIRMED_CANDIDATE",
          "relative_volume":safe_float(last.get("RelVol")),"vwap":safe_float(last.get("VWAP")),
          "ema9":safe_float(last.get("EMA9")),"ema20":safe_float(last.get("EMA20")),
          "opening_range_high":round(opening_high,2),"opening_range_low":round(opening_low,2),
          "stop_loss":stop,"target_2R":round(entry+2*(entry-stop),2) if stop and entry>stop else None,
          "risk_budget_inr":round(risk_budget,2),"suggested_quantity":qty,
          "estimated_gross_value":round(qty*entry,2),"freshness":fresh,
          "data_source":"Yahoo Finance via yfinance (unofficial; best-effort)","data_interval":"5m","tradeable_signal":bool(entry_window and fresh["fresh"] and score>=60 and qty>0),
          "as_of_ist":iso_now()})
    results.sort(key=lambda x:(x["freshness"]["fresh"],x["score"]),reverse=True)
    out={"as_of_ist":iso_now(),"capital_inr":CAPITAL,"risk_pct":RISK_PCT,"risk_budget_inr":round(CAPITAL*RISK_PCT/100,2),
         "source":"Yahoo Finance via yfinance; unofficial and not guaranteed real-time","interval":"5m",
         "universe_count":len(u),"results_count":len(results),"failed_count":len(failed),"failed_symbols":failed[:30],"results":results,
         "warning":"Rule score is not a probability or recommendation. Free intraday feed may be delayed, incomplete or stale; manually verify with your broker before any decision."}
    save_json(REPORTS/"morning_watchlist.json",out)
    return out

def estimate_costs(buy_value, sell_value, brokerage_per_order=20.0, slippage_bps=5.0):
    """Approximate NSE cash intraday charges; edit to match broker tariff and current taxes."""
    turnover=max(0,buy_value)+max(0,sell_value)
    brokerage=min(brokerage_per_order,buy_value*0.0003)+min(brokerage_per_order,sell_value*0.0003)
    stt=max(0,sell_value)*0.00025
    exchange=turnover*0.0000297
    sebi=turnover*0.000001
    stamp=max(0,buy_value)*0.00003
    gst=0.18*(brokerage+exchange+sebi)
    slippage=turnover*(slippage_bps/10000)
    return {"brokerage_estimate":round(brokerage,2),"stt_estimate":round(stt,2),"exchange_txn_estimate":round(exchange,2),
      "sebi_fee_estimate":round(sebi,2),"stamp_duty_estimate":round(stamp,2),"gst_estimate":round(gst,2),
      "slippage_estimate":round(slippage,2),"total_estimated_cost":round(brokerage+stt+exchange+sebi+stamp+gst+slippage,2),
      "disclaimer":"Illustrative only. Rates, rounding, broker plan and exchange levies can change; verify with broker contract note."}

def journal_path(): return DATA/"reports"/"paper_trades.json"
def get_journal(): return load_json(journal_path(),{"trades":[]})
def paper_open(payload):
    ticker=str(payload.get("ticker","")).strip()
    if not ticker or not ticker.endswith(".NS"): raise ValueError("Only NSE Yahoo symbols ending .NS are accepted in paper mode")
    price=safe_float(payload.get("entry_price")); stop=safe_float(payload.get("stop_loss"))
    qty=int(safe_float(payload.get("quantity"),0) or 0)
    if not price or not stop or price<=stop or qty<1: raise ValueError("Require entry_price > stop_loss and quantity >= 1")
    if price*qty>CAPITAL: raise ValueError("Position gross value exceeds simulator capital")
    risk=(price-stop)*qty
    costs_at_stop=estimate_costs(price*qty,stop*qty,slippage_bps=float(os.getenv("SIM_SLIPPAGE_BPS","5")))
    planned_loss_including_costs=risk+costs_at_stop["total_estimated_cost"]
    if planned_loss_including_costs>CAPITAL*RISK_PCT/100+0.01: raise ValueError("Planned stop loss plus estimated costs exceeds the 1% simulator risk budget")
    j=get_journal(); open_trades=[t for t in j["trades"] if t["status"]=="OPEN"]
    if len(open_trades)>=MAX_OPEN: raise ValueError(f"Maximum open paper positions ({MAX_OPEN}) reached")
    trade={"id":str(uuid.uuid4())[:8],"ticker":ticker,"symbol":payload.get("symbol",ticker.split('.')[0]),
      "side":"BUY","entry_price":round(price,2),"stop_loss":round(stop,2),"target_price":safe_float(payload.get("target_price"),round(price+2*(price-stop),2)),
      "quantity":qty,"planned_risk_inr":round(risk,2),"estimated_costs_at_stop":costs_at_stop,
      "planned_loss_including_costs_inr":round(planned_loss_including_costs,2),"entry_time_ist":iso_now(),"status":"OPEN","exit_price":None,"exit_time_ist":None,
      "gross_pnl_inr":None,"estimated_costs":None,"net_pnl_inr":None,"notes":str(payload.get("notes","Manual approval confirmed for PAPER trade only"))}
    j["trades"].append(trade); save_json(journal_path(),j); return {"trade":trade,"journal_count":len(j["trades"]),"mode":"PAPER_ONLY_NO_BROKER_ORDER"}

def paper_close(trade_id, payload):
    j=get_journal(); price=safe_float(payload.get("exit_price")); found=None
    if not price or price<=0: raise ValueError("exit_price must be positive")
    for t in j["trades"]:
        if t["id"]==trade_id and t["status"]=="OPEN": found=t; break
    if not found: raise ValueError("Open paper trade not found")
    buy=found["entry_price"]*found["quantity"]; sell=price*found["quantity"]
    costs=estimate_costs(buy,sell,slippage_bps=float(os.getenv("SIM_SLIPPAGE_BPS","5")))
    gross=(price-found["entry_price"])*found["quantity"]
    found.update({"exit_price":round(price,2),"exit_time_ist":iso_now(),"status":"CLOSED","gross_pnl_inr":round(gross,2),
      "estimated_costs":costs,"net_pnl_inr":round(gross-costs["total_estimated_cost"],2),"exit_notes":str(payload.get("notes","Manual paper close"))})
    save_json(journal_path(),j); return {"trade":found,"mode":"PAPER_ONLY_NO_BROKER_ORDER"}

def journal_summary():
    j=get_journal(); ts=j["trades"]; closed=[t for t in ts if t["status"]=="CLOSED"]
    return {"trades":ts,"open_count":sum(t["status"]=="OPEN" for t in ts),"closed_count":len(closed),
      "net_pnl_inr":round(sum(t.get("net_pnl_inr") or 0 for t in closed),2),"mode":"PAPER_ONLY_NO_BROKER_ORDER"}

def backtest_intraday(ticker, days=5, slippage_bps=5):
    """Illustrative 5-minute opening-range breakout backtest; data history is short/limited."""
    df=fetch_intraday(ticker,refresh=True,period="60d")
    if df.empty: return {"ticker":ticker,"error":"No 5-minute intraday bars available from free source."}
    d=enrich_intraday(df); trades=[]
    for date,session in d.groupby("SessionDate"):
        session=session.between_time("09:30","14:45")
        all_day=d[d["SessionDate"]==date].between_time("09:15","15:30")
        if len(all_day)<8 or len(session)<2: continue
        opening=all_day.iloc[:3]; oh=float(opening.High.max()); ol=float(opening.Low.min())
        entry_idx=None
        for idx,row in session.iterrows():
            if row.Close>oh and row.Close>row.VWAP and safe_float(row.RelVol,0)>=1.0:
                entry_idx=idx; entry=float(row.Close); atr=safe_float(row.ATR,entry*0.005); stop=min(entry-max(atr or 0,entry*0.005),ol)
                if stop>=entry: stop=entry-max(atr or 0,entry*0.005)
                break
        if entry_idx is None: continue
        remaining=all_day[all_day.index>entry_idx]
        target=entry+2*(entry-stop); exit_price=float(remaining.iloc[-1].Close) if not remaining.empty else entry
        exit_reason="end_of_day"
        for _,bar in remaining.iterrows():
            # Conservative collision rule: if stop and target touched in same bar, assume stop first.
            if float(bar.Low)<=stop: exit_price=stop; exit_reason="stop_loss"; break
            if float(bar.High)>=target: exit_price=target; exit_reason="target_2R"; break
        qty=min(math.floor((CAPITAL*RISK_PCT/100)/max(entry-stop,0.01)),math.floor(CAPITAL/entry))
        if qty<1: continue
        gross=(exit_price-entry)*qty; costs=estimate_costs(entry*qty,exit_price*qty,slippage_bps=slippage_bps)
        trades.append({"date":str(date),"entry_time":entry_idx.isoformat(),"entry":round(entry,2),"stop":round(stop,2),"target":round(target,2),
          "exit":round(exit_price,2),"exit_reason":exit_reason,"quantity":qty,"gross_pnl":round(gross,2),"costs":costs["total_estimated_cost"],"net_pnl":round(gross-costs["total_estimated_cost"],2)})
    return summarize_backtest(ticker,"intraday_same_day_5m_ORB",trades,"Free-source 5m history is short and may be delayed/incomplete; this is a diagnostic, not a validated strategy.")

def backtest_overnight(ticker, period="5y", slippage_bps=5):
    """Separate daily-candle overnight diagnostic: buy after close signal, exit next close."""
    try: df=yf.download(ticker,period=period,interval="1d",auto_adjust=False,progress=False,threads=False,timeout=20)
    except Exception: df=pd.DataFrame()
    if df is None or df.empty: return {"ticker":ticker,"error":"No daily data available."}
    if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
    d=df.dropna(subset=["Close"]).copy(); d["SMA20"]=d.Close.rolling(20).mean(); d["VOL20"]=d.Volume.rolling(20).mean()
    trades=[]
    for i in range(20,len(d)-1):
        row=d.iloc[i]; nxt=d.iloc[i+1]
        # Signal at close i; entry at next open to avoid same-close look-ahead; exit next close.
        if row.Close>row.SMA20 and row.Volume>row.VOL20 and safe_float(row.Close/row.Open-1,0)>0:
            entry=safe_float(nxt.Open); exitp=safe_float(nxt.Close)
            if not entry or not exitp: continue
            stop=entry*0.99; qty=min(math.floor((CAPITAL*RISK_PCT/100)/(entry-stop)),math.floor(CAPITAL/entry))
            if qty<1: continue
            gross=(exitp-entry)*qty; costs=estimate_costs(entry*qty,exitp*qty,slippage_bps=slippage_bps)
            trades.append({"date":str(pd.Timestamp(d.index[i+1]).date()),"entry":round(entry,2),"exit":round(exitp,2),"quantity":qty,
              "gross_pnl":round(gross,2),"costs":costs["total_estimated_cost"],"net_pnl":round(gross-costs["total_estimated_cost"],2),"stop_reference":round(stop,2)})
    return summarize_backtest(ticker,"overnight_daily_close_to_next_close",trades,"Separate overnight test; next-open entry and next-close exit; daily bars cannot model intraday stop execution or gap risk fully.")

def summarize_backtest(ticker, kind, trades, disclaimer):
    net=[x["net_pnl"] for x in trades]; gross=[x["gross_pnl"] for x in trades]
    wins=sum(x>0 for x in net); losses=sum(x<0 for x in net)
    return {"ticker":ticker,"strategy":kind,"trades_count":len(trades),"wins":wins,"losses":losses,
      "win_rate":round(wins/len(trades),4) if trades else None,"gross_pnl_inr":round(sum(gross),2),"estimated_costs_inr":round(sum(x["costs"] for x in trades),2),
      "net_pnl_inr":round(sum(net),2),"average_net_per_trade_inr":round(sum(net)/len(net),2) if net else None,"trades":trades,
      "disclaimer":disclaimer+" Excludes survivorship bias and may use incomplete free-source data. Historical results do not predict future outcomes."}

def explain_intraday(ticker):
    """Optional on-demand Gemini synthesis; technical data and news are supplied facts only."""
    key=os.getenv("GEMINI_API_KEY","").strip()
    if not key: return {"status":"not_configured","message":"GEMINI_API_KEY is not set; technical ranking still works without Gemini."}
    matches=universe(); m=matches[matches.yahoo_symbol.str.upper()==ticker.upper()]
    if m.empty: raise ValueError("Ticker is not in the current liquid NSE universe file")
    row=m.iloc[0].to_dict(); bars=fetch_intraday(ticker,refresh=False)
    if bars.empty: return {"status":"no_data","message":"No intraday bars available for this symbol."}
    d=enrich_intraday(bars); session=d[d.SessionDate==now_ist().date()]
    if session.empty: session=d.tail(30)
    last=session.iloc[-1]
    articles=[]
    try:
        from .core import news_for_stock
        articles=news_for_stock(str(row.get("name",ticker)),str(row.get("symbol",ticker)),max_items=5)
    except Exception: pass
    facts={"ticker":ticker,"last_bar_ist":str(session.index[-1]),"close":safe_float(last.Close),"open":safe_float(last.Open),
           "vwap":safe_float(last.get("VWAP")),"ema9":safe_float(last.get("EMA9")),"ema20":safe_float(last.get("EMA20")),
           "relative_volume":safe_float(last.get("RelVol")),"source":"Yahoo Finance via yfinance, unofficial, best effort"}
    try:
        from google import genai
        client=genai.Client(api_key=key)
        response=client.models.generate_content(model=os.getenv("GEMINI_MODEL","gemini-2.5-flash"),contents=(
          "You are an evidence-grounded market research explainer, not an adviser. Use only the JSON facts below. "
          "Do not infer that a headline caused a move. Separate facts from hypotheses; say cause unconfirmed if not proven. "
          "Mention stale/delayed-data limitations, risks, and that this is not a buy/sell instruction.\nFACTS="+
          json.dumps(facts,ensure_ascii=False)+"\nNEWS_HEADLINES="+json.dumps(articles,ensure_ascii=False)))
        return {"status":"ok","summary":response.text or "No explanation returned","facts":facts,"articles":articles,
                "warning":"Gemini may be wrong; verify headlines and prices independently."}
    except Exception as e:
        return {"status":"fallback","summary":"Gemini unavailable; inspect the technical facts and original headlines manually.","facts":facts,
                "articles":articles,"error":str(e)[:200]}

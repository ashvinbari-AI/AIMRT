"""Check past Hold-ideas lists against today's prices.

Each day's top 10 (the same shares the Hold-ideas page shows: expected to rise and with a profitable own history)
is saved to data/reports/swing_history/<buy day>.json. check() then compares every saved pick with its latest
closing price: buy = close of the buy day, now = latest close (or the close on the sell day once the hold is over).
The model does not need a manual reward: the evening learning refits on these same realised prices.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from .config import IST, settings

DIR = settings.reports_dir / "swing_history"


def good_history(ts: dict | None) -> bool:
    """Same rule as the page: >= ~2 years of history, won at least half the time, positive average after costs."""
    return bool(ts) and ts.get("cases", 0) >= 450 and (ts.get("hold_win_rate") or 0) >= 0.5 and (ts.get("hold_avg_pct") or -1) > 0


def top10(rep: dict) -> list[dict]:
    rows = [r for r in rep.get("rows", []) if r.get("expected_pct", 0) > 0 and good_history(r.get("target_stop"))]
    rows.sort(key=lambda r: -r["expected_pct"])
    return rows[:10]


def archive(rep: dict) -> None:
    """Save the day's shown top 10 (called whenever a Hold-ideas report is written)."""
    if not rep.get("rows") or not rep.get("buy_day"):
        return
    DIR.mkdir(parents=True, exist_ok=True)
    picks = [{k: r.get(k) for k in ("symbol", "name", "yahoo_symbol", "price", "expected_pct", "rank")} for r in top10(rep)]
    (DIR / f"{rep['buy_day']}.json").write_text(json.dumps(
        {"buy_day": rep["buy_day"], "sell_day": rep.get("sell_day"), "hold_sessions": rep.get("hold_sessions", 20),
         "model_version": rep.get("model_version"), "picks": picks}, indent=1, default=str), encoding="utf-8")


def _closes(tickers: list[str], start: str) -> dict[str, pd.Series]:
    import yfinance as yf
    raw = yf.download(tickers, start=start, interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            s = raw[t]["Close"].dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            out[t] = s
        except Exception:
            continue
    return out


def check(lists: int = 30) -> dict:
    from .modeling import round_trip_cost_pct
    files = sorted(DIR.glob("*.json"))[-lists:] if DIR.exists() else []
    saved = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not saved:
        return {"status": "none", "lists": [], "message": "No saved lists yet. Each day's top 10 is saved from now on."}
    tick = sorted({p["yahoo_symbol"] for s in saved for p in s["picks"]} | {"^NSEI"})
    start = (pd.Timestamp(min(s["buy_day"] for s in saved)) - pd.Timedelta(days=7)).date().isoformat()
    px = _closes(tick, start)
    cost = round_trip_cost_pct(delivery=True) * 100
    today = pd.Timestamp(datetime.now(IST).date())
    out = []
    for s in reversed(saved):
        buy, sell = pd.Timestamp(s["buy_day"]), pd.Timestamp(s["sell_day"]) if s.get("sell_day") else None
        over = sell is not None and today >= sell

        def at(series: pd.Series | None, day: pd.Timestamp, on_or_before: bool = True):
            if series is None or series.empty:
                return None
            x = series[series.index <= day] if on_or_before else series
            return float(x.iloc[-1]) if len(x) else None

        def now_px(series):
            return at(series, sell) if over else at(series, today)

        rows = []
        for p in s["picks"]:
            sr = px.get(p["yahoo_symbol"])
            b = at(sr, buy) if sr is not None and buy in sr.index else p["price"]   # buy day's close once known
            n = now_px(sr)
            mv = None if n is None or not b else (n / b - 1) * 100 - (cost if over else 0)
            last2 = sr[sr.index <= today].tail(2) if sr is not None else None      # latest close vs the one before
            day_pct = (last2.iloc[-1] / last2.iloc[-2] - 1) * 100 if last2 is not None and len(last2) == 2 else None
            rows.append({**p, "buy_price": round(b, 2) if b else None, "now_price": round(n, 2) if n else None,
                         "move_pct": round(mv, 2) if mv is not None else None,
                         "day_pct": round(float(day_pct), 2) if day_pct is not None else None})
        moves = [r["move_pct"] for r in rows if r["move_pct"] is not None]
        nf = px.get("^NSEI")
        nb, nn = at(nf, buy), now_px(nf)
        held = int(((nf.index > buy) & (nf.index <= (sell if over else today))).sum()) if nf is not None else None
        days = [r["day_pct"] for r in rows if r["day_pct"] is not None]
        out.append({"buy_day": s["buy_day"], "sell_day": s.get("sell_day"), "finished": over, "days_held": held,
                    "day_avg_pct": round(sum(days) / len(days), 2) if days else None,
                    "last_close_day": str(nf.index[nf.index <= today][-1].date()) if nf is not None and (nf.index <= today).any() else None,
                    "hold_sessions": s.get("hold_sessions", 20), "picks": rows,
                    "avg_pct": round(sum(moves) / len(moves), 2) if moves else None, "up": sum(m > 0 for m in moves),
                    "n": len(moves), "nifty_pct": round((nn / nb - 1) * 100, 2) if nb and nn else None})
    done = [x for x in out if x["finished"] and x["avg_pct"] is not None]
    return {"status": "ok", "checked_at_ist": datetime.now(IST).isoformat(timespec="minutes"), "lists": out,
            "finished": {"lists": len(done), "beat_nifty": sum(x["nifty_pct"] is not None and x["avg_pct"] > x["nifty_pct"] for x in done),
                         "avg_pct": round(sum(x["avg_pct"] for x in done) / len(done), 2) if done else None}}

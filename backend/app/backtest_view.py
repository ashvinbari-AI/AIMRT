"""Day-by-day view of the walk-forward backtest for the dashboard's "Past results" page.

Source: data/backtests/v3_<mode>_predictions.csv.gz, written by every v3 training run (model_v3.train). Each row is a
forecast the model made for a past session using only data from before that session, plus what really happened.
Pre-open rows compare close vs previous close; post-open rows compare close vs the open.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import db, universe
from .config import settings

_cache: dict = {}


def pred_file(mode: str):
    return settings.backtests_dir / f"v3_{mode}_predictions.csv.gz"


def _load(mode: str) -> pd.DataFrame | None:
    p = pred_file(mode)
    if not p.exists():
        return None
    key = (mode, p.stat().st_mtime)
    if key not in _cache:
        P = pd.read_csv(p, parse_dates=["date"])
        P["pred_up"] = P["pred_ret"] > 0
        P["went_up"] = P["ret"] > 0
        P["right"] = P["pred_up"] == P["went_up"]
        _cache.clear()
        _cache[key] = P
    return _cache[key]


def _money_check(mode: str) -> dict:
    r = db.one("SELECT metrics FROM model_runs WHERE horizon=? AND is_active=1", (mode,))
    m = json.loads(r["metrics"]) if r and r["metrics"] else {}
    return {"status": m.get("status"), "daily_bars": m.get("trade_simulation"), "real_prices": m.get("intraday_check")}


def daily(mode: str = "preopen") -> dict:
    P = _load(mode)
    if P is None:
        return {"status": "none", "message": "No backtest yet. It is created by the weekly model training."}
    g = P.groupby("date")
    rank = P.groupby("date")["pred"].rank(ascending=False, method="first")
    top10 = P[rank <= 10].groupby("date")["ret"].mean()
    bot10 = P[P.groupby("date")["pred"].rank(method="first") <= 10].groupby("date")["ret"].mean()
    D = pd.DataFrame({
        "shares": g.size(), "predicted_up": g["pred_up"].sum(), "actually_up": g["went_up"].sum(),
        "right": g["right"].sum(), "avg_pct": g["ret"].mean() * 100,
        "top10_pct": top10 * 100, "bottom10_pct": bot10 * 100,
    })
    D["predicted_down"] = D["shares"] - D["predicted_up"]
    D["actually_down"] = D["shares"] - D["actually_up"]
    D["right_pct"] = D["right"] / D["shares"] * 100
    D["top10_vs_avg"] = D["top10_pct"] - D["avg_pct"]
    D = D.reset_index()
    D["date"] = D["date"].dt.strftime("%Y-%m-%d")
    always_up = float(P["went_up"].mean() * 100)
    summary = {
        "mode": mode, "days": int(len(D)), "first_day": D["date"].iloc[0], "last_day": D["date"].iloc[-1],
        "forecasts": int(len(P)), "right_pct": float(P["right"].mean() * 100),
        "always_up_right_pct": always_up, "always_down_right_pct": 100 - always_up,
        "days_more_right_than_wrong": int((D["right_pct"] > 50).sum()),
        "predicted_up_right_pct": float(P.loc[P["pred_up"], "went_up"].mean() * 100) if P["pred_up"].any() else None,
        "predicted_down_right_pct": float((~P.loc[~P["pred_up"], "went_up"]).mean() * 100) if (~P["pred_up"]).any() else None,
        "top10_avg_pct": float(D["top10_pct"].mean()), "bottom10_avg_pct": float(D["bottom10_pct"].mean()),
        "avg_share_pct": float(D["avg_pct"].mean()), "top10_beat_avg_days": int((D["top10_vs_avg"] > 0).sum()),
        "money": _money_check(mode),
    }
    D["cum_top10_vs_avg"] = D["top10_vs_avg"].cumsum()
    D = D.replace([np.inf, -np.inf], np.nan).round(3)
    return {"status": "ok", "summary": summary,
            "days": json.loads(D.to_json(orient="records"))}


def day_detail(mode: str, day: str) -> dict:
    P = _load(mode)
    if P is None:
        return {"status": "none", "rows": []}
    S = P[P["date"] == pd.Timestamp(day)].copy()
    if S.empty:
        return {"status": "none", "rows": []}
    names = universe.load_liquid().set_index("yahoo_symbol")["name"].to_dict() if universe.LIQUID.exists() else {}
    S["rank"] = S["pred"].rank(ascending=False, method="first").astype(int)
    S = S.sort_values("rank")
    rows = [{"rank": int(r["rank"]), "symbol": r["ticker"].replace(".NS", ""), "name": names.get(r["ticker"], ""),
             "predicted_pct": round(r["pred_ret"] * 100, 2), "actual_pct": round(r["ret"] * 100, 2),
             "predicted": "up" if r["pred_up"] else "down", "actual": "up" if r["went_up"] else "down",
             "right": bool(r["right"])} for _, r in S.iterrows()]
    return {"status": "ok", "date": day, "mode": mode, "rows": rows}

"""1-Month Plan: NIFTY 200 shares, buy at the close, sell at a target, a -5% stop-loss or after 20 sessions.

Only price-based, point-in-time inputs (free data): 12-month momentum skipping the last month, distance from the
52-week high, 60-day volatility, trend vs the 200-day average. Rules and the target are chosen on the development
period only (DEV_END and before) and then reported unchanged on the later test period, so the test is not tuned.

Known bias: the share list is today's NIFTY 200, so shares that fell out of the index in the past are missing.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from .config import IST, ROOT, settings
from .features import adjusted
from .modeling import round_trip_cost_pct

H, STOP, K = 20, 0.05, 10
TARGETS = (0.06, 0.08, 0.10, None)              # None = no target, hold to day 20 unless stopped
DEV_END = pd.Timestamp("2024-10-31")
LIST = ROOT / "data" / "nifty200.csv"
FILE = settings.reports_dir / "latest_month_plan.json"


def load(tickers: list[str] | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    from . import providers
    names = pd.read_csv(LIST)
    panel = {}
    for s in names["Symbol"]:
        raw = providers.read_cached_daily(f"{s}.NS")
        if len(raw) > 300:
            panel[s] = adjusted(raw.sort_index()).dropna(subset=["Close", "High", "Low", "Open"])
    return panel, names.set_index("Symbol")


def features(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for s, a in panel.items():
        c = a["Close"]
        f = pd.DataFrame({
            "mom12_1": c.shift(20) / c.shift(250) - 1,
            "mom6": c / c.shift(125) - 1,
            "hi52": c / a["High"].rolling(250).max(),
            "vol60": c.pct_change().rolling(60).std(),
            "above200": (c > c.rolling(200).mean()).astype(float),
            "close": c,
        })
        f["ticker"] = s
        rows.append(f.dropna())
    X = pd.concat(rows).reset_index().rename(columns={"Date": "date", "index": "date"}).set_index(["date", "ticker"]).sort_index()
    return X


def _rank(X: pd.DataFrame, col: str, asc: bool = True) -> pd.Series:
    return X[col].groupby(level="date").rank(pct=True, ascending=asc)


SCORES = {
    "momentum": lambda X: _rank(X, "mom12_1"),
    "momentum+52w high": lambda X: _rank(X, "mom12_1") + _rank(X, "hi52"),
    "momentum+52w high+low volatility": lambda X: _rank(X, "mom12_1") + _rank(X, "hi52") + _rank(X, "vol60", asc=False),
    "6m momentum+low volatility": lambda X: _rank(X, "mom6") + _rank(X, "vol60", asc=False),
}


def trade(a: dict, i: int, target: float | None) -> tuple[float, str, int]:
    """Buy at close of row i; exit at stop / target (gap-aware) or the close H rows later. Same-day both = stop.
    a: numpy arrays o, h, l, c of one share."""
    entry = a["c"][i]
    stop, tgt = entry * (1 - STOP), (entry * (1 + target) if target else np.inf)
    o, h, lo = a["o"][i + 1: i + 1 + H], a["h"][i + 1: i + 1 + H], a["l"][i + 1: i + 1 + H]
    hit_s, hit_t = np.flatnonzero(lo <= stop), np.flatnonzero(h >= tgt)
    ds = hit_s[0] if len(hit_s) else H
    dt = hit_t[0] if len(hit_t) else H
    if ds < H and ds <= dt:
        return min(o[ds], stop) / entry - 1, "stop", int(ds) + 1
    if dt < H:
        return max(o[dt], tgt) / entry - 1, "target", int(dt) + 1
    return a["c"][i + H] / entry - 1, "time", H


def backtest(panel, X, score_name: str, target, trend_filter: bool, nifty: pd.Series) -> pd.DataFrame:
    """Every H sessions (all H start offsets, to remove start-day luck) buy the top K by score. One row per trade."""
    sc = SCORES[score_name](X)
    if trend_filter:
        sc = sc.where(X["above200"] > 0)
    dates = sorted(X.index.get_level_values("date").unique())
    dates = [d for d in dates if d <= dates[-1 - H]] if len(dates) > H else []
    pos = {s: {d: i for i, d in enumerate(a.index)} for s, a in panel.items()}
    arr = {s: {"o": a["Open"].to_numpy(), "h": a["High"].to_numpy(), "l": a["Low"].to_numpy(), "c": a["Close"].to_numpy()}
           for s, a in panel.items()}
    by_date = {d: g.droplevel("date") for d, g in sc.dropna().groupby(level="date")}
    cost = round_trip_cost_pct(delivery=True)
    out = []
    for off in range(H):
        for d in dates[off::H]:
            g = by_date.get(d)
            if g is None:
                continue
            top = g.nlargest(K)
            for s in top.index:
                i = pos[s].get(d)
                if i is None or i + H >= len(panel[s]):
                    continue
                r, how, days = trade(arr[s], i, target)
                out.append({"offset": off, "date": d, "ticker": s, "ret": r - cost, "exit": how, "days": days})
    T = pd.DataFrame(out)
    if len(T):
        fwd = nifty.shift(-H) / nifty - 1
        T["nifty"] = T["date"].map(fwd)
    return T


def summarize(T: pd.DataFrame) -> dict:
    if T is None or T.empty:
        return {}
    basket = T.groupby(["offset", "date"]).agg(ret=("ret", "mean"), nifty=("nifty", "first"))
    eq = basket.groupby(level="offset")["ret"].apply(lambda r: (1 + r).prod() - 1)
    nq = basket.groupby(level="offset")["nifty"].apply(lambda r: (1 + r.fillna(0)).prod() - 1)
    years = (T["date"].max() - T["date"].min()).days / 365.25 or 1
    return {
        "trades": int(len(T)), "win_rate": float((T["ret"] > 0).mean()),
        "target_hit": float((T["exit"] == "target").mean()), "stopped": float((T["exit"] == "stop").mean()),
        "avg_trade_pct": float(T["ret"].mean() * 100), "avg_win_pct": float(T.loc[T["ret"] > 0, "ret"].mean() * 100),
        "avg_loss_pct": float(T.loc[T["ret"] <= 0, "ret"].mean() * 100),
        "avg_month_pct": float(basket["ret"].mean() * 100), "avg_month_nifty_pct": float(basket["nifty"].mean() * 100),
        "months_beat_nifty": float((basket["ret"] > basket["nifty"]).mean()),
        "per_year_pct": float(((1 + eq.mean()) ** (1 / years) - 1) * 100),
        "nifty_per_year_pct": float(((1 + nq.mean()) ** (1 / years) - 1) * 100),
        "worst_month_pct": float(basket["ret"].min() * 100),
        "from": str(T["date"].min().date()), "to": str(T["date"].max().date()),
    }


def research(progress=print) -> dict:
    """Pick the rule on the development period, then report it untouched on the test period."""
    from . import providers
    panel, _ = load()
    nifty = providers.read_cached_daily("^NSEI").sort_index()["Close"]
    X = features(panel)
    grid = []
    for name in SCORES:
        for tgt in TARGETS:
            for trend in (False, True):
                T = backtest(panel, X, name, tgt, trend, nifty)
                dev = summarize(T[T["date"] <= DEV_END])
                grid.append({"score": name, "target": tgt, "trend_filter": trend, "dev": dev, "_T": T})
                progress(f"{name:35s} target={tgt} trend={trend}: dev {dev.get('per_year_pct', 0):+.1f}%/yr "
                         f"(NIFTY {dev.get('nifty_per_year_pct', 0):+.1f}%), win {dev.get('win_rate', 0):.0%}")
    best = max(grid, key=lambda g: g["dev"].get("per_year_pct", -1e9) - g["dev"].get("nifty_per_year_pct", 0))
    T = best["_T"]
    test = summarize(T[T["date"] > DEV_END])
    # chance of the target/stop/time exit for the chosen rule, by score rank inside the top K (test period)
    res = {"evaluated_at_ist": datetime.now(IST).isoformat(timespec="minutes"), "universe": "NIFTY 200 (today's list)",
           "hold_sessions": H, "stop_pct": STOP * 100, "picks": K, "dev_end": str(DEV_END.date()),
           "chosen": {"score": best["score"], "target_pct": (best["target"] or 0) * 100 or None,
                      "trend_filter": best["trend_filter"]},
           "dev": best["dev"], "test": test,
           "grid": [{k: v for k, v in g.items() if k != "_T"} for g in grid]}
    (settings.reports_dir / "month_plan_research.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res

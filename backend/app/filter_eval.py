"""Backtest of the Strategy-10 trade filter on walk-forward (out-of-sample) predictions.

Simulation: buy the day's tradeable shares at the open, sell at the close, equal weight, minus estimated round-trip
costs. Compared with the plain top-10 by forecast and with the average share on the same days.
"""
from __future__ import annotations

import pandas as pd

from .config import settings
from .modeling import round_trip_cost_pct
from .trade_filter import tradeable

RESEARCH = settings.backtests_dir / "research"


def load_preds(name: str) -> pd.DataFrame:
    return pd.read_csv(RESEARCH / f"{name}_predictions.csv.gz", parse_dates=["date"]).set_index(["date", "ticker"])


def simulate(picks: pd.Series, oc: pd.Series, cost: float) -> dict:
    """picks: bool per (date, ticker). Daily equal-weight open-to-close return of the picks, net of cost."""
    sel = oc[picks.reindex(oc.index).fillna(False)]
    if sel.empty:
        return {"days_with_picks": 0}
    daily = sel.groupby(level="date").mean() - cost
    uni = oc.groupby(level="date").mean().reindex(daily.index)
    return {"days_with_picks": int(len(daily)), "picks_per_day": float(sel.groupby(level="date").size().mean()),
            "net_per_day_pct": float(daily.mean() * 100), "win_days": float((daily > 0).mean()),
            "vs_universe_pct": float((daily + cost - uni).mean() * 100),
            "cumulative_net_pct": float(((1 + daily).prod() - 1) * 100),
            "worst_day_pct": float(daily.min() * 100)}


def evaluate(X: pd.DataFrame, rank_preds: str, prob_preds: str | None, mode: str, grid=None) -> pd.DataFrame:
    P = load_preds(rank_preds)
    prob = load_preds(prob_preds)["prob"].reindex(P.index) if prob_preds else P["prob"]
    Xt = X.reindex(P.index)
    hist = X.groupby(level="ticker").cumcount().reindex(P.index)
    oc = Xt["oc_ret"].where(Xt["oc_ret"].abs() <= 0.35).dropna()
    cost = round_trip_cost_pct()
    rows = []
    top10 = P["pred"].groupby(level="date").rank(ascending=False, method="first") <= 10
    rows.append({"rule": "plain top-10 by forecast", **simulate(top10, oc, cost)})
    for min_prob, min_agree in grid or [(0.55, 2), (0.5, 2), (0.55, 1), (0.6, 2), (0.55, 3)]:
        t = tradeable(Xt, P["pred"], prob, mode=mode, min_prob=min_prob, min_agree=min_agree, history=hist)
        rows.append({"rule": f"tradeable: prob>={min_prob}, agree>={min_agree}", **simulate(t["tradeable"], oc, cost)})
    out = pd.DataFrame(rows).set_index("rule")
    out.attrs["cost_pct"] = cost * 100
    return out

"""'Target first or stop-loss first?' replay on NSE daily prices.

For a buy at the close of day i, look at the next H sessions' highs and lows:
  target - the high reached entry x (1 + T) before the low touched entry x (1 - S)
  stop   - the low touched entry x (1 - S) first (also when both happen on the same day: daily bars cannot show the
           order inside a day, so we assume the worse case)
  neither- neither level was touched within H sessions (the trade ends at the H-th close)
Prices are split/dividend adjusted. Used by the Hold-ideas tab (app/swing_model.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .features import adjusted

TARGET, STOP, HOLD = 0.05, 0.05, 20


def outcomes(raw: pd.DataFrame, T: float = TARGET, S: float = STOP, H: int = HOLD) -> pd.DataFrame:
    """One row per possible entry date: outcome, sessions until it happened, and the return at the H-th close."""
    a = adjusted(raw.sort_index()).dropna(subset=["Close", "High", "Low"])
    n = len(a)
    if n <= H + 1:
        return pd.DataFrame(columns=["outcome", "days", "end_ret"])
    c, h, lo = a["Close"].to_numpy(), a["High"].to_numpy(), a["Low"].to_numpy()
    entry = c[: n - H]
    hw, lw = sliding_window_view(h[1:], H)[: n - H], sliding_window_view(lo[1:], H)[: n - H]
    up, dn = hw >= entry[:, None] * (1 + T), lw <= entry[:, None] * (1 - S)
    first_up = np.where(up.any(1), up.argmax(1), H)
    first_dn = np.where(dn.any(1), dn.argmax(1), H)
    out = np.where(dn.any(1) & (first_dn <= first_up), "stop", np.where(up.any(1), "target", "neither"))
    days = np.where(out == "stop", first_dn + 1, np.where(out == "target", first_up + 1, H))
    return pd.DataFrame({"outcome": out, "days": days, "end_ret": c[H:] / entry - 1}, index=a.index[: n - H])


def summary(o: pd.DataFrame) -> dict | None:
    if o is None or len(o) < 100:
        return None
    share = o["outcome"].value_counts(normalize=True)
    tgt = o[o["outcome"] == "target"]
    from .modeling import round_trip_cost_pct
    net = o["end_ret"].astype(float) - round_trip_cost_pct(delivery=True)     # plain "buy, hold H sessions, sell", after costs
    return {"cases": int(len(o)), "target_first": round(float(share.get("target", 0)), 3),
            "stop_first": round(float(share.get("stop", 0)), 3), "neither": round(float(share.get("neither", 0)), 3),
            "median_days_to_target": int(tgt["days"].median()) if len(tgt) else None,
            "hold_win_rate": round(float((net > 0).mean()), 3), "hold_avg_pct": round(float(net.mean() * 100), 2),
            "from": str(o.index.min().date())}


def bucket_summary(P: pd.DataFrame, panel: dict, top: float = 0.99) -> dict | None:
    """Same replay, but only on the days the model ranked a share in its top 1% (walk-forward predictions)."""
    pr = P["pred"].groupby(level="date").rank(pct=True)
    picks = P[pr > top]
    rows = []
    for t, g in picks.groupby(level="ticker"):
        if t not in panel:
            continue
        o = outcomes(panel[t])
        rows.append(o.reindex(g.index.get_level_values("date")).dropna(subset=["outcome"]))
    return summary(pd.concat(rows)) if rows else None

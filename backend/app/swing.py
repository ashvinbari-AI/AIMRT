"""Swing ("buy and hold for H sessions") strategy: trade simulation on walk-forward predictions.

Rules simulated (no overlap, so every rupee is in one trade at a time):
  every H sessions: buy the top-k shares by forecast at that day's close, equal weight;
  sell all of them at the close H sessions later; pay delivery costs (STT both sides, stamp, DP charge, slippage).
To remove luck from the start date, the simulation is repeated for every possible start offset (0..H-1) and averaged.
"""
from __future__ import annotations

import pandas as pd

from .modeling import round_trip_cost_pct


def simulate(P: pd.DataFrame, H: int, k: int = 10) -> dict:
    """P: walk-forward predictions with columns pred (forecast score) and ret (the H-day return actually realised)."""
    cost = round_trip_cost_pct(delivery=True)
    dates = sorted(P.index.get_level_values("date").unique())
    runs, trades = [], []
    for offset in range(H):
        entry = dates[offset::H]
        sub = P[P.index.get_level_values("date").isin(entry)]
        top = sub[sub["pred"].groupby(level="date").rank(ascending=False, method="first") <= k]
        net = top["ret"] - cost
        period = net.groupby(level="date").mean()
        uni = sub["ret"].groupby(level="date").mean() - cost
        equity = (1 + period).cumprod()
        runs.append({"periods": len(period), "avg_period_pct": period.mean() * 100,
                     "win_periods": (period > 0).mean(), "avg_universe_pct": uni.mean() * 100,
                     "cumulative_pct": (equity.iloc[-1] - 1) * 100 if len(equity) else 0.0,
                     "max_drawdown_pct": ((equity / equity.cummax()) - 1).min() * 100 if len(equity) else 0.0})
        trades.append(net)
    T = pd.concat(trades)
    R = pd.DataFrame(runs)
    years = len(dates) / 250
    return {
        "hold_sessions": H, "picks_per_trade": k, "round_trip_cost_pct": cost * 100,
        "periods_per_run": int(R["periods"].mean()),
        "avg_per_hold_pct": float(R["avg_period_pct"].mean()),              # top-k basket, net of costs
        "avg_universe_per_hold_pct": float(R["avg_universe_pct"].mean()),   # buying every share instead
        "win_periods": float(R["win_periods"].mean()),
        "per_share_win_rate": float((T > 0).mean()),
        "avg_winning_trade_pct": float(T[T > 0].mean() * 100), "avg_losing_trade_pct": float(T[T <= 0].mean() * 100),
        "worst_trade_pct": float(T.min() * 100), "best_trade_pct": float(T.max() * 100),
        "cumulative_pct": float(R["cumulative_pct"].mean()),
        "per_year_pct": float(((1 + R["cumulative_pct"].mean() / 100) ** (1 / years) - 1) * 100) if years > 0 else None,
        "worst_start_cumulative_pct": float(R["cumulative_pct"].min()),
        "best_start_cumulative_pct": float(R["cumulative_pct"].max()),
        "max_drawdown_pct": float(R["max_drawdown_pct"].mean()),
        "years": round(years, 2),
    }

"""Strategy 1 - relative performance.

Instead of "will this share go up?", ask "will this share beat NIFTY 50 today?". The market's direction moves
every share together and is hard to forecast; the difference between shares is what a ranking can use.

  * target: excess return = stock close-to-close return - NIFTY 50 close-to-close return (same session)
  * features: each stock feature is replaced by its percentile rank across all stocks on that date, centred on 0
    (-0.5 = lowest, +0.5 = highest), so a value means "relative to other shares today", not an absolute level.
"""
from __future__ import annotations

import pandas as pd

from ..features import CROSS_FEATURES, STOCK_FEATURES


def excess_target(X: pd.DataFrame, nifty_ret: pd.Series) -> pd.Series:
    """Stock return minus NIFTY's return on the same date. NaN where either is missing."""
    mkt = nifty_ret.reindex(X.index.get_level_values("date")).to_numpy()
    return (X["target_ret"] - mkt).rename("excess_ret")


def add_daily_ranks(X: pd.DataFrame, cols: list[str] | None = None, prefix: str = "r_") -> tuple[pd.DataFrame, list[str]]:
    """Per-date percentile rank of each column, centred on zero. Returns the frame and the new column names."""
    cols = cols or (STOCK_FEATURES + [c for c in CROSS_FEATURES if not c.startswith("x_rank")])
    g = X.groupby(level="date")
    new = {f"{prefix}{c}": g[c].rank(pct=True) - 0.5 for c in cols if c in X}
    return X.assign(**new), list(new)


def universe_excess_target(X: pd.DataFrame) -> pd.Series:
    """Stock return minus the equal-weight average return of all shares on the same date.
    Removes the whole-market move and the mid/small-cap vs NIFTY swing, leaving pure stock selection."""
    return (X["target_ret"] - X.groupby(level="date")["target_ret"].transform("mean")).rename("universe_excess_ret")

"""Strategy 10 - the "tradeable" flag.

A share is tradeable only when every gate passes:
  1. rank   - in the top decile of the day's relative-return forecast
  2. prob   - calibrated P(close above reference) >= `min_prob`
  3. liquid - 20-day median traded value >= MIN_TRADED_VALUE_CR crore
  4. history- more than 250 sessions of price history and high data confidence
  5. agree  - at least `min_agree` independent supporting signals:
                event    order win, rating upgrade, or results due tomorrow (pre-results run-up)
                sector   share's sector in the top 30% of sectors over 5 sessions
                delivery previous-session delivery % in the top 30% of shares
                gap      (post-open only) opened within +/-1.5% of the previous close, i.e. no gap to chase or fade
At most `max_picks` tradeable shares per day (highest forecast first).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MIN_TRADED_VALUE_CR = 25.0
MIN_HISTORY = 250


def signal_votes(X: pd.DataFrame, mode: str) -> pd.DataFrame:
    """One 0/1 column per supporting signal (missing data counts as 'no')."""
    v = pd.DataFrame(index=X.index)
    ev = X.reindex(columns=["ev_order", "ev_rating_up", "ev_res_tomorrow"]).fillna(0)
    v["event"] = (ev.sum(axis=1) > 0).astype(int)
    v["sector"] = (X.get("s_sec_rank_r5", pd.Series(np.nan, index=X.index)) >= 0.7).astype(int)
    v["delivery"] = (X.get("fl_deliv_rank", pd.Series(np.nan, index=X.index)) >= 0.2).astype(int)
    if mode == "postopen":
        v["gap"] = (X.get("o_gap_open", pd.Series(np.nan, index=X.index)).abs() <= 0.015).astype(int)
    return v


def tradeable(X: pd.DataFrame, pred: pd.Series, prob: pd.Series, mode: str = "preopen", min_prob: float = 0.55,
              min_agree: int = 2, max_picks: int = 10, history: pd.Series | None = None,
              confidence: pd.Series | None = None) -> pd.DataFrame:
    """Returns columns: tradeable (bool), votes (int), reasons (str). X/pred/prob share the (date, ticker) index."""
    votes = signal_votes(X, mode)
    n_votes = votes.sum(axis=1)
    top_dec = pred.groupby(level="date").rank(pct=True) > 0.9
    liquid = X["f_log_tv20"] >= math.log(MIN_TRADED_VALUE_CR * 1e7)
    hist_ok = (history if history is not None else X.groupby(level="ticker").cumcount()) > MIN_HISTORY
    conf_ok = confidence.eq("high") if confidence is not None else True
    ok = top_dec & (prob >= min_prob) & liquid & hist_ok & conf_ok & (n_votes >= min_agree)
    # Cap the number of picks per day by forecast.
    score = pred.where(ok)
    keep = score.groupby(level="date").rank(ascending=False, method="first") <= max_picks
    ok = ok & keep
    reasons = votes.apply(lambda r: ", ".join(k for k, val in r.items() if val), axis=1)
    return pd.DataFrame({"tradeable": ok, "votes": n_votes, "reasons": reasons}, index=X.index)

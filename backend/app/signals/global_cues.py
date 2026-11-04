"""Strategy 3 - overnight global cues (Yahoo Finance daily bars, free).

All cue bars used for session t are dated strictly before t. Each of these closes before 09:00 IST on t:
US indices and the US 10-year yield (~01:30-02:30 IST), NYMEX/COMEX futures (02:30 IST), USD/INR (~04:30 IST).

Two uses:
  1. market model: predicts NIFTY 50's same-session return from the cues -> the up/down call for every share
  2. stock features: each share's own sensitivity to each cue (rolling 250-session beta, estimated only from
     past data) multiplied by last night's cue move. This lets the data decide that IT shares follow Nasdaq and
     oil marketers react to crude, instead of a hand-written sector table.

Not included: GIFT Nifty (no free price history, so it cannot be backtested) and Asian markets (mid-session at
09:00 IST; a daily bar cannot tell us where they stood at that moment).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUES = {
    "^GSPC": "S&P 500", "^IXIC": "Nasdaq", "CL=F": "WTI crude oil", "INR=X": "USD/INR", "^TNX": "US 10-year yield",
    "GC=F": "Gold", "HG=F": "Copper", "SI=F": "Silver", "^INDIAVIX": "India VIX",
}
CUE_KEYS = {"^GSPC": "spx", "^IXIC": "ixic", "CL=F": "crude", "INR=X": "usdinr", "^TNX": "us10y", "GC=F": "gold",
            "HG=F": "copper", "SI=F": "silver", "^INDIAVIX": "vix"}
BETA_CUES = ["^IXIC", "CL=F", "INR=X", "^TNX", "HG=F", "GC=F"]


def cue_returns(market: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily % change of each cue, indexed by the cue's own bar date (yield: change in level, not %)."""
    cols = {}
    for t, k in CUE_KEYS.items():
        df = market.get(t)
        if df is None or df.empty:
            continue
        c = df["Close"].astype(float)
        cols[k] = c.diff() / 10 if t == "^TNX" else c.pct_change(fill_method=None)   # ^TNX is yield x 10
        if t in ("CL=F",):                     # futures roll / negative-price day of Apr-2020: clip silly moves
            cols[k] = cols[k].clip(-0.25, 0.25)
    return pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)


def last_before(cues: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """For each NSE session, the latest cue move dated strictly before it (NaN if older than 4 days)."""
    out = {}
    for k in cues:
        s = cues[k].dropna()
        idx = np.searchsorted(s.index.values, sessions.values, side="left") - 1
        v = np.where(idx >= 0, s.to_numpy()[np.clip(idx, 0, None)], np.nan)
        age = (sessions.values - s.index.values[np.clip(idx, 0, None)]).astype("timedelta64[D]").astype(float)
        out[f"g_{k}_r1"] = np.where((idx >= 0) & (age <= 4), v, np.nan)
    return pd.DataFrame(out, index=sessions)


def add_global_features(X: pd.DataFrame, market: dict[str, pd.DataFrame], beta_window: int = 250) -> tuple[pd.DataFrame, list[str]]:
    """Adds g_<cue>_r1 (same for every share) and gb_<cue> = share's past beta to the cue x last night's move."""
    sessions = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    G = last_before(cue_returns(market), sessions)
    dates = X.index.get_level_values("date")
    X = X.copy()
    for c in G:
        X[c] = G[c].reindex(dates).to_numpy()
    # Rolling beta of each share's same-session return on the cue move seen before that session.
    # Uses only sessions before t (shift(1)), so the beta for t never includes t's own return.
    ret = X["target_ret"].unstack("ticker")
    new = []
    for t in BETA_CUES:
        k = CUE_KEYS[t]
        col = f"g_{k}_r1"
        if col not in G:
            continue
        cue = G[col].reindex(ret.index)
        cov = ret.mul(cue, axis=0).rolling(beta_window, min_periods=120).mean() - \
            ret.rolling(beta_window, min_periods=120).mean().mul(cue.rolling(beta_window, min_periods=120).mean(), axis=0)
        var = cue.rolling(beta_window, min_periods=120).var(ddof=0)
        beta = cov.div(var, axis=0).shift(1)
        expo = beta.mul(cue, axis=0).stack().rename(f"gb_{k}")
        X = X.join(expo)
        new.append(f"gb_{k}")
    return X, [c for c in G.columns] + new


def nifty_frame(X: pd.DataFrame, nifty_ret: pd.Series, extra: list[str] | None = None) -> pd.DataFrame:
    """One row per session for the market model: global cues + NIFTY's own recent behaviour (+ `extra` columns such
    as NIFTY's opening gap in post-open mode); target = the given NIFTY return series."""
    cols = [c for c in X.columns if c.startswith("g_")] + ["m_nsei_r1", "m_nsei_r5", "m_nsei_vol20", "m_nsei_above_sma50",
                                                         "m_vix", "m_vix_chg1"] + list(extra or [])
    M = X[cols].groupby(level="date").first()
    M["y"] = nifty_ret.reindex(M.index)
    return M

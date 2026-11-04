"""Strategy 5 - money flow (NSE full bhavcopy: delivery %, number of trades).

For the forecast of session t, only the bhavcopy of the previous session p (published the evening of p) is used:

  fl_deliv          delivery % on p (share of traded quantity actually taken into demat - "real" buying/selling)
  fl_deliv_rel      delivery % on p divided by its own 20-session average before p
  fl_deliv_rank     delivery % on p ranked across shares that day (-0.5 lowest .. +0.5 highest)
  fl_accum          fl_deliv_rel x sign of p's return: high delivery on an up day = accumulation, on a down day =
                    distribution
  fl_trades_spike   number of trades on p / 20-session average (retail rush)

Volume spike (today's volume / 20-day average) already exists as f_relvol1.
Not included: FII/DII net buying (NSE publishes only the latest day, so there is no history to backtest) and
bulk/block deals (NSE's historical endpoint is blocked for scripts). Both can be logged daily from now on.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..sources import nse

FLOW_FEATURES = ["fl_deliv", "fl_deliv_rel", "fl_deliv_rank", "fl_accum", "fl_trades_spike"]


def load_delivery(dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Long frame (date, symbol, deliv_per, trades) from the cached daily files."""
    frames = []
    for d in dates:
        df = nse.delivery_day(pd.Timestamp(d).date()) if pd.Timestamp(d).date() < date.today() else None
        if df is not None and len(df):
            frames.append(df.assign(date=pd.Timestamp(d)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def add_flow_features(X: pd.DataFrame) -> pd.DataFrame:
    sessions = sorted(X.index.get_level_values("date").unique())
    D = load_delivery(sessions)
    X = X.copy()
    if D.empty:
        X[FLOW_FEATURES] = np.nan
        return X
    dp = D.pivot_table(index="date", columns="symbol", values="deliv_per")
    tr = D.pivot_table(index="date", columns="symbol", values="trades")
    feats = {
        "fl_deliv": dp,
        "fl_deliv_rel": dp / dp.shift(1).rolling(20, min_periods=10).mean(),
        "fl_deliv_rank": dp.rank(axis=1, pct=True) - 0.5,
        "fl_trades_spike": tr / tr.shift(1).rolling(20, min_periods=10).mean(),
    }
    # Values dated p feed the forecast for the next session: join on the row's as-of date (previous session).
    prev = pd.to_datetime(X["asof_stock"]).to_numpy()
    sym = X.index.get_level_values("ticker").str.replace(r"\.NS$", "", regex=True)
    key = pd.MultiIndex.from_arrays([prev, sym])
    for name, wide in feats.items():
        long = wide.replace([np.inf, -np.inf], np.nan).stack()
        X[name] = long.reindex(key).to_numpy()
    X["fl_accum"] = X["fl_deliv_rel"] * np.sign(X["f_r1"])
    return X

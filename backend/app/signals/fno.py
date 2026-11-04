"""Strategy 6 - F&O positioning (NSE F&O bhavcopy; only ~180 shares have stock futures/options).

From the previous session p's bhavcopy (published the evening of p), for the forecast of session t:

  fo_is_fno         1 if the share had stock futures on p, else 0 (other features NaN for non-F&O shares)
  fo_oi_chg_pct     change in total futures open interest on p, as % of the OI before p
  fo_long_buildup   price up and OI up on p       (new longs)
  fo_short_buildup  price down and OI up on p     (new shorts)
  fo_short_cover    price up and OI down on p     (shorts exiting)
  fo_long_unwind    price down and OI down on p   (longs exiting)
  fo_pcr            put OI / call OI across all strikes and expiries
  fo_pcr_chg        PCR on p minus its 5-session average before p

The F&O bhavcopy carries total OI per contract; an expiry day rolls OI into the next month, which shows up as large
negative changes. Those are damped by summing OI across all expiries of a share.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..sources import nse

FNO_FEATURES = ["fo_is_fno", "fo_oi_chg_pct", "fo_long_buildup", "fo_short_buildup", "fo_short_cover", "fo_long_unwind",
                "fo_pcr", "fo_pcr_chg"]


def add_fno_features(X: pd.DataFrame) -> pd.DataFrame:
    sessions = sorted(X.index.get_level_values("date").unique())
    frames = []
    for d in sessions:
        if pd.Timestamp(d).date() >= date.today():
            continue
        df = nse.fno_day(pd.Timestamp(d).date())
        if df is not None and len(df):
            frames.append(df.assign(date=pd.Timestamp(d)))
    X = X.copy()
    if not frames:
        X[FNO_FEATURES] = np.nan
        return X
    F = pd.concat(frames, ignore_index=True)
    oi = F.pivot_table(index="date", columns="symbol", values="fut_oi")
    chg = F.pivot_table(index="date", columns="symbol", values="fut_oi_chg")
    pcr = F.pivot_table(index="date", columns="symbol", values="put_oi") / \
        F.pivot_table(index="date", columns="symbol", values="call_oi").replace(0, np.nan)
    wide = {"fo_oi_chg_pct": chg / (oi - chg).replace(0, np.nan),
            "fo_pcr": pcr,
            "fo_pcr_chg": pcr - pcr.shift(1).rolling(5, min_periods=3).mean()}
    prev = pd.to_datetime(X["asof_stock"]).to_numpy()
    sym = X.index.get_level_values("ticker").str.replace(r"\.NS$", "", regex=True)
    key = pd.MultiIndex.from_arrays([prev, sym])
    for name, w in wide.items():
        X[name] = w.replace([np.inf, -np.inf], np.nan).clip(-5, 5).stack().reindex(key).to_numpy()
    covered = pd.Series(prev).between(F["date"].min(), F["date"].max()).to_numpy()
    X["fo_is_fno"] = np.where(covered, X["fo_oi_chg_pct"].notna().astype(float), np.nan)
    up, oi_up = X["f_r1"] > 0, X["fo_oi_chg_pct"] > 0
    has = X["fo_oi_chg_pct"].notna()
    for name, m in {"fo_long_buildup": up & oi_up, "fo_short_buildup": ~up & oi_up,
                    "fo_short_cover": up & ~oi_up, "fo_long_unwind": ~up & ~oi_up}.items():
        X[name] = np.where(has, m.astype(float), np.nan)
    return X

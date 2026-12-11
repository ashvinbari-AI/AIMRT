"""Strategy 11 - classic chart indicators the model did not have yet (owner's list, 2026-11-19).

Already in the model before this (features.py): RSI(14), MACD(12,26,9) + histogram, ATR(14), relative volume vs
its 20-day average, return vs NIFTY (5 days), distance from SMA 5/20/50, previous day's range and close location.

Added here, all computed on completed daily candles and shifted one session (row t sees data up to t-1 only):
  t_adx14, t_di_diff        ADX(14) trend strength, +DI minus -DI (direction)
  t_bb_pctb, t_bb_width     Bollinger(20,2): where the close sits in the band, band width
  t_bb_squeeze              band width vs its own 120-day range (0 = tightest = squeeze)
  t_ema9_20, t_ema20_50     EMA gaps; t_ema_align = +1 if 9>20>50, -1 if 9<20<50, else 0
  t_brk_prev_high/low       close vs the day before's high / low (breakout or breakdown)
  t_vol_surge               volume more than 2x its 20-day average (yes/no)
  t_rs20                    20-day return minus NIFTY's 20-day return
  t_body, t_upper_wick, t_lower_wick   candle shape (share of the day's range)
  t_bull_engulf, t_bear_engulf         engulfing candles
  t_macd_cross              MACD line crossed its signal line: +1 up, -1 down, 0 none
  t_rsi_bear_div            close at a 20-day high but RSI 5+ points under its 20-day high (bearish divergence)
Post-open only (known at 09:15):
  o_open_vs_prev_high, o_open_vs_prev_low   today's open vs yesterday's high / low

Not possible yet: VWAP and the 15-30 minute opening range need minute-by-minute prices; free sources give only
~60 days of those, too little to test. They wait for an intraday data source.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import _rsi, adjusted

TECH_FEATURES = ["t_adx14", "t_di_diff", "t_bb_pctb", "t_bb_width", "t_bb_squeeze", "t_ema9_20", "t_ema20_50",
                 "t_ema_align", "t_brk_prev_high", "t_brk_prev_low", "t_vol_surge", "t_rs20", "t_body",
                 "t_upper_wick", "t_lower_wick", "t_bull_engulf", "t_bear_engulf", "t_macd_cross", "t_rsi_bear_div"]
TECH_POSTOPEN = ["o_open_vs_prev_high", "o_open_vs_prev_low"]
LABELS = {
    "t_adx14": "trend strength (ADX)", "t_di_diff": "trend direction (+DI vs -DI)",
    "t_bb_pctb": "position in Bollinger band", "t_bb_width": "Bollinger band width",
    "t_bb_squeeze": "Bollinger squeeze (narrow band)", "t_ema9_20": "EMA 9 vs EMA 20", "t_ema20_50": "EMA 20 vs EMA 50",
    "t_ema_align": "EMA 9/20/50 lined up", "t_brk_prev_high": "close vs the previous day's high",
    "t_brk_prev_low": "close vs the previous day's low", "t_vol_surge": "volume surge (2x average)",
    "t_rs20": "last month's move vs NIFTY", "t_body": "candle body size", "t_upper_wick": "upper wick (selling from top)",
    "t_lower_wick": "lower wick (buying from bottom)", "t_bull_engulf": "bullish engulfing candle",
    "t_bear_engulf": "bearish engulfing candle", "t_macd_cross": "MACD crossover",
    "t_rsi_bear_div": "RSI bearish divergence", "o_open_vs_prev_high": "today's open vs yesterday's high",
    "o_open_vs_prev_low": "today's open vs yesterday's low",
}


def indicators(a: pd.DataFrame, nifty_r20: pd.Series | None = None) -> pd.DataFrame:
    """As of each row's close (inclusive); the caller shifts by one session."""
    c, o, h, l, v = a["Close"], a["Open"], a["High"], a["Low"], a["Volume"]
    out = pd.DataFrame(index=a.index)
    # ADX(14), Wilder smoothing
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    w = dict(alpha=1 / 14, adjust=False, min_periods=14)
    atr = tr.ewm(**w).mean().replace(0, np.nan)
    pdi, ndi = 100 * pdm.ewm(**w).mean() / atr, 100 * ndm.ewm(**w).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    out["t_adx14"] = dx.ewm(**w).mean()
    out["t_di_diff"] = pdi - ndi
    # Bollinger (20, 2)
    m, s = c.rolling(20, min_periods=20).mean(), c.rolling(20, min_periods=20).std()
    width = (4 * s / m)
    out["t_bb_pctb"] = (c - (m - 2 * s)) / (4 * s).replace(0, np.nan)
    out["t_bb_width"] = width
    lo, hi = width.rolling(120, min_periods=60).min(), width.rolling(120, min_periods=60).max()
    out["t_bb_squeeze"] = (width - lo) / (hi - lo).replace(0, np.nan)
    # EMA 9 / 20 / 50
    e9, e20, e50 = (c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (9, 20, 50))
    out["t_ema9_20"], out["t_ema20_50"] = e9 / e20 - 1, e20 / e50 - 1
    out["t_ema_align"] = np.select([(e9 > e20) & (e20 > e50), (e9 < e20) & (e20 < e50)], [1.0, -1.0], 0.0)
    out.loc[e50.isna(), "t_ema_align"] = np.nan
    # Previous day's high / low breakout
    out["t_brk_prev_high"] = c / h.shift(1) - 1
    out["t_brk_prev_low"] = c / l.shift(1) - 1
    # Volume surge
    vavg = v.shift(1).rolling(20, min_periods=15).mean().replace(0, np.nan)
    out["t_vol_surge"] = (v / vavg > 2).astype(float).where(vavg.notna())
    # Relative strength vs NIFTY, 20 days
    if nifty_r20 is not None:
        out["t_rs20"] = c.pct_change(20, fill_method=None) - nifty_r20.reindex(a.index)
    else:
        out["t_rs20"] = np.nan
    # Candle shape and engulfing
    rng = (h - l).replace(0, np.nan)
    out["t_body"] = (c - o) / rng
    out["t_upper_wick"] = (h - np.maximum(c, o)) / rng
    out["t_lower_wick"] = (np.minimum(c, o) - l) / rng
    po, pc = o.shift(1), c.shift(1)
    out["t_bull_engulf"] = ((pc < po) & (c > o) & (o <= pc) & (c >= po)).astype(float)
    out["t_bear_engulf"] = ((pc > po) & (c < o) & (o >= pc) & (c <= po)).astype(float)
    # MACD crossover
    e12, e26 = c.ewm(span=12, adjust=False, min_periods=12).mean(), c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = e12 - e26
    hist = macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["t_macd_cross"] = np.sign(hist).diff().fillna(0).clip(-1, 1).where(hist.notna())
    # RSI bearish divergence
    rsi = _rsi(c)
    at_high = c >= c.rolling(20, min_periods=20).max()
    out["t_rsi_bear_div"] = (at_high & (rsi < rsi.rolling(20, min_periods=20).max() - 5)).astype(float).where(rsi.notna())
    return out.replace([np.inf, -np.inf], np.nan)


def add_technical_features(X: pd.DataFrame, panel: dict, market: dict) -> pd.DataFrame:
    """Join the shifted indicators onto X (index date, ticker). Rows on or after each date in X never feed it:
    for a live target date the stock's bars from that date on are dropped before computing."""
    X = X.copy()
    n = market.get("^NSEI")
    nr20 = n["Close"].astype(float).pct_change(20, fill_method=None) if n is not None and not n.empty else None
    last = X.index.get_level_values("date").max()
    parts = []
    for t, raw in panel.items():
        if raw is None or len(raw) < 30:
            continue
        df = raw.sort_index()
        df = df[df.index < last]                              # bars of the newest date are never inputs
        df = pd.concat([df, pd.DataFrame(index=pd.DatetimeIndex([last], name=df.index.name), columns=df.columns)])
        a = adjusted(df.astype(float))
        f = indicators(a, nr20).shift(1)
        f["_prev_hi"] = (df["High"] / df["Close"] - 1).shift(1)        # raw prices, as live
        f["_prev_lo"] = (df["Low"] / df["Close"] - 1).shift(1)
        f["ticker"] = t
        f.index.name = "date"
        parts.append(f.reset_index())
    T = pd.concat(parts, ignore_index=True)
    T["date"] = pd.to_datetime(T["date"])
    T = T.drop_duplicates(["date", "ticker"], keep="last").set_index(["date", "ticker"])
    T = T.reindex(X.index)
    for col in TECH_FEATURES:
        X[col] = T[col].to_numpy()
    gap = X["o_gap_open"] if "o_gap_open" in X else pd.Series(np.nan, index=X.index)
    X["o_open_vs_prev_high"] = (1 + gap) / (1 + T["_prev_hi"].to_numpy()) - 1
    X["o_open_vs_prev_low"] = (1 + gap) / (1 + T["_prev_lo"].to_numpy()) - 1
    return X.replace([np.inf, -np.inf], np.nan)

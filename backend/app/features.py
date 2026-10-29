"""Point-in-time feature engineering for same-day close-return forecasting.

Row (date=t, ticker) describes the forecast for session t. Target: close_t / close_{t-1} - 1.

* `preopen` (09:00 IST): only completed sessions <= t-1, plus US index closes dated < t
  (US close is ~01:30-02:30 IST, before 09:00 IST).
* `postopen` (~09:20 IST): pre-open features + today's opening price (known at 09:15) and NIFTY's open.
* `overnight` (after close of t-1, before US close): like preopen but US data must be dated < t-1.

Indicators are computed per stock on completed candles and then shifted by one session, so the row for
t can never see t's high/low/close/volume. The same code path builds live rows (a placeholder row is
appended for the target session) and training rows, and `lookahead_check` verifies that features for t are
unchanged when every observation from t onward is deleted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STOCK_FEATURES = [
    "f_r1", "f_r2", "f_r3", "f_r5", "f_r10", "f_r20", "f_gap", "f_intraday", "f_range", "f_clv",
    "f_sma5_gap", "f_sma20_gap", "f_sma50_gap", "f_macd", "f_macd_hist", "f_rsi14", "f_atr14_pct",
    "f_vol10", "f_vol20", "f_vol_ratio", "f_dist_high20", "f_dist_low20", "f_relvol1", "f_relvol5",
    "f_log_tv20", "f_up_days10",
]
MARKET_FEATURES = ["m_nsei_r1", "m_nsei_r5", "m_nsei_vol20", "m_nsei_above_sma50", "m_vix", "m_vix_chg1",
                   "m_spx_r1", "m_ixic_r1"]
CROSS_FEATURES = ["x_rs5", "x_rank_r1", "x_rank_r5", "x_rank_relvol1"]
POSTOPEN_FEATURES = ["o_gap_open", "o_gap_open_atr", "o_nsei_gap_open", "o_rel_gap"]

FEATURE_SETS = {
    "preopen": STOCK_FEATURES + MARKET_FEATURES + CROSS_FEATURES,
    "overnight": STOCK_FEATURES + MARKET_FEATURES + CROSS_FEATURES,
    "postopen": STOCK_FEATURES + MARKET_FEATURES + CROSS_FEATURES + POSTOPEN_FEATURES,
}

FEATURE_LABELS = {
    "f_r1": "previous-session return", "f_r2": "2-session return", "f_r3": "3-session return",
    "f_r5": "5-session return", "f_r10": "10-session return", "f_r20": "20-session return",
    "f_gap": "previous-session opening gap", "f_intraday": "previous-session open-to-close move",
    "f_range": "previous-session high-low range", "f_clv": "previous close location in day range",
    "f_sma5_gap": "distance from 5-day SMA", "f_sma20_gap": "distance from 20-day SMA",
    "f_sma50_gap": "distance from 50-day SMA", "f_macd": "MACD (12/26) / price", "f_macd_hist": "MACD histogram",
    "f_rsi14": "RSI(14)", "f_atr14_pct": "ATR(14) % of price", "f_vol10": "10-day realized volatility",
    "f_vol20": "20-day realized volatility", "f_vol_ratio": "volatility 10d/60d ratio",
    "f_dist_high20": "distance from 20-day high", "f_dist_low20": "distance from 20-day low",
    "f_relvol1": "previous-session relative volume", "f_relvol5": "5-day relative volume",
    "f_log_tv20": "log median traded value (20d)", "f_up_days10": "share of up days (10d)",
    "m_nsei_r1": "NIFTY 50 previous-session return", "m_nsei_r5": "NIFTY 50 5-session return",
    "m_nsei_vol20": "NIFTY 50 20-day volatility", "m_nsei_above_sma50": "NIFTY 50 above 50-day SMA",
    "m_vix": "India VIX level", "m_vix_chg1": "India VIX 1-day change",
    "m_spx_r1": "S&P 500 last US-session return", "m_ixic_r1": "Nasdaq last US-session return",
    "x_rs5": "5-day return relative to NIFTY", "x_rank_r1": "cross-sectional rank of previous return",
    "x_rank_r5": "cross-sectional rank of 5-day return", "x_rank_relvol1": "cross-sectional rank of relative volume",
    "o_gap_open": "today's opening gap vs previous close", "o_gap_open_atr": "opening gap in ATR units",
    "o_nsei_gap_open": "NIFTY 50 opening gap", "o_rel_gap": "opening gap relative to NIFTY gap",
}


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((down == 0) & (up > 0), 100.0)   # only gains -> 100
    return rsi.mask((down == 0) & (up == 0), 50.0)  # flat -> neutral


def adjusted(df: pd.DataFrame) -> pd.DataFrame:
    """Dividend/split-consistent OHLC using Yahoo's Adj Close / Close ratio."""
    d = df.copy()
    if "Adj Close" in d and d["Adj Close"].notna().any():
        f = (d["Adj Close"] / d["Close"]).replace([np.inf, -np.inf], np.nan).ffill().fillna(1.0)
    else:
        f = pd.Series(1.0, index=d.index)
    out = pd.DataFrame(index=d.index)
    for c in ["Open", "High", "Low", "Close"]:
        out[c] = d[c] * f
    out["Volume"] = d.get("Volume", pd.Series(np.nan, index=d.index))
    out["RawClose"] = d["Close"]
    out["RawOpen"] = d["Open"]
    return out


def stock_indicators(a: pd.DataFrame) -> pd.DataFrame:
    """Indicators as of each row's close (inclusive). Caller must shift before use as features."""
    c, o, h, l, v = a["Close"], a["Open"], a["High"], a["Low"], a["Volume"]
    r1 = c.pct_change(fill_method=None)
    ind = pd.DataFrame(index=a.index)
    ind["f_r1"] = r1
    for n in (2, 3, 5, 10, 20):
        ind[f"f_r{n}"] = c.pct_change(n, fill_method=None)
    ind["f_gap"] = o / c.shift(1) - 1
    ind["f_intraday"] = c / o - 1
    ind["f_range"] = (h - l) / c
    ind["f_clv"] = ((c - l) / (h - l).replace(0, np.nan)).clip(0, 1)
    for n in (5, 20, 50):
        ind[f"f_sma{n}_gap"] = c / c.rolling(n, min_periods=n).mean() - 1
    ema12, ema26 = c.ewm(span=12, adjust=False, min_periods=12).mean(), c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = (ema12 - ema26) / c
    ind["f_macd"] = macd
    ind["f_macd_hist"] = macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()
    ind["f_rsi14"] = _rsi(c)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    ind["f_atr14_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    ind["f_vol10"] = r1.rolling(10, min_periods=10).std()
    ind["f_vol20"] = r1.rolling(20, min_periods=20).std()
    ind["f_vol_ratio"] = ind["f_vol10"] / r1.rolling(60, min_periods=40).std()
    ind["f_dist_high20"] = c / h.rolling(20, min_periods=20).max() - 1
    ind["f_dist_low20"] = c / l.rolling(20, min_periods=20).min() - 1
    vbase = v.shift(1).rolling(20, min_periods=15).mean().replace(0, np.nan)
    ind["f_relvol1"] = v / vbase
    ind["f_relvol5"] = v.rolling(5, min_periods=5).mean() / v.shift(5).rolling(20, min_periods=15).mean().replace(0, np.nan)
    tv = (a["RawClose"] * v).rolling(20, min_periods=15).median()
    ind["f_log_tv20"] = np.log(tv.where(tv > 0))
    ind["f_up_days10"] = (r1 > 0).astype(float).rolling(10, min_periods=10).mean()
    return ind.replace([np.inf, -np.inf], np.nan)


def market_indicators(df: pd.DataFrame | None, prefix: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    c = df["Close"].astype(float)
    r1 = c.pct_change(fill_method=None)
    out = pd.DataFrame(index=df.index)
    if prefix == "nsei":
        out["m_nsei_r1"] = r1
        out["m_nsei_r5"] = c.pct_change(5, fill_method=None)
        out["m_nsei_vol20"] = r1.rolling(20, min_periods=15).std()
        out["m_nsei_above_sma50"] = (c > c.rolling(50, min_periods=50).mean()).astype(float).where(c.rolling(50).count() >= 50)
    elif prefix == "vix":
        out["m_vix"] = c
        out["m_vix_chg1"] = r1
    else:
        out[f"m_{prefix}_r1"] = r1
    out[f"asof_{prefix}"] = out.index
    return out.replace([np.inf, -np.inf], np.nan)


def _asof_join(left: pd.DataFrame, right: pd.DataFrame, key: str) -> pd.DataFrame:
    """Attach the latest right-row whose date is strictly before left[key] (no same-date matches)."""
    if right.empty:
        return left
    asof_col = next(c for c in right.columns if c.startswith("asof_"))
    r = right.sort_index().reset_index(drop=True)
    r["_k"] = pd.to_datetime(r[asof_col])
    l = left.reset_index()
    l["_lk"] = pd.to_datetime(l[key])
    has = l["_lk"].notna()
    lk = l[has].sort_values("_lk")
    m = pd.merge_asof(lk, r, left_on="_lk", right_on="_k", direction="backward", allow_exact_matches=False)
    m = pd.concat([m, l[~has]], ignore_index=True)
    return m.drop(columns=["_k", "_lk"]).set_index(["date", "ticker"]).sort_index()


def build_features(panel: dict[str, pd.DataFrame], market: dict[str, pd.DataFrame], mode: str = "preopen",
                   target_date: pd.Timestamp | None = None, live_open: dict[str, float] | None = None,
                   live_nsei_open: float | None = None) -> pd.DataFrame:
    """Long frame indexed by (date, ticker) with features, point-in-time audit columns and targets.

    For live forecasting pass `target_date` (the session being forecast): any provider rows on or after it are
    discarded and a placeholder row is appended. For postopen live rows pass `live_open` (ticker -> today's
    opening price) and `live_nsei_open`.
    """
    if mode not in FEATURE_SETS:
        raise ValueError(f"unknown mode {mode}")
    frames = []
    tdate = pd.Timestamp(target_date).normalize() if target_date is not None else None
    for t, raw in panel.items():
        if raw is None or raw.empty or len(raw) < 30:
            continue
        df = raw.sort_index()
        if tdate is not None:
            df = df[df.index < tdate]
            if df.empty:
                continue
            placeholder = pd.DataFrame({c: [np.nan] for c in df.columns}, index=pd.DatetimeIndex([tdate], name=df.index.name))
            if mode == "postopen" and live_open and t in live_open and live_open[t]:
                placeholder["Open"] = float(live_open[t])
                if "Adj Close" in df:
                    placeholder["Adj Close"] = np.nan
            df = pd.concat([df, placeholder])
        a = adjusted(df)
        ind = stock_indicators(a)
        feat = ind.shift(1)
        feat["asof_stock"] = pd.Series(a.index, index=a.index).shift(1)
        feat["prev_close"] = a["RawClose"].shift(1)
        feat["prev_close_adj"] = a["Close"].shift(1)
        feat["target_ret"] = a["Close"] / a["Close"].shift(1) - 1
        feat["oc_ret"] = a["Close"] / a["Open"] - 1
        feat["actual_close"] = a["RawClose"]
        # Raw (split-adjusted, not dividend-adjusted) prices: identical computation live and in history.
        feat["o_gap_open"] = a["RawOpen"] / a["RawClose"].shift(1) - 1
        feat["o_gap_open_atr"] = feat["o_gap_open"] / feat["f_atr14_pct"].replace(0, np.nan)
        feat["ticker"] = t
        feat.index.name = "date"
        frames.append(feat.reset_index())
    if not frames:
        return pd.DataFrame()
    X = pd.concat(frames, ignore_index=True)
    X["date"] = pd.to_datetime(X["date"])
    X = X.set_index(["date", "ticker"]).sort_index()

    # Market features: strictly-previous observation dates.
    nsei = market_indicators(market.get("^NSEI"), "nsei")
    vix = market_indicators(market.get("^INDIAVIX"), "vix")
    spx = market_indicators(market.get("^GSPC"), "spx")
    ixic = market_indicators(market.get("^IXIC"), "ixic")
    X = X.reset_index()
    X["us_key"] = X["asof_stock"] if mode == "overnight" else X["date"]
    X = X.set_index(["date", "ticker"])
    for m in (nsei, vix):
        X = _asof_join(X, m, "date")
    for m in (spx, ixic):
        X = _asof_join(X, m, "us_key")
    for col in MARKET_FEATURES + ["asof_nsei", "asof_vix", "asof_spx", "asof_ixic"]:
        if col not in X:
            X[col] = np.nan

    # NIFTY opening gap (postopen): same-session open, known at 09:15.
    X["o_nsei_gap_open"] = np.nan
    n = market.get("^NSEI")
    if n is not None and not n.empty:
        ng = (n["Open"] / n["Close"].shift(1) - 1).rename("o_nsei_gap_open")
        if tdate is not None:
            ng = ng[ng.index < tdate]
            if live_nsei_open:
                prev = n[n.index < tdate]["Close"]
                if len(prev):
                    ng.loc[tdate] = live_nsei_open / float(prev.iloc[-1]) - 1
        dates = X.index.get_level_values("date")
        X["o_nsei_gap_open"] = ng.reindex(dates).to_numpy()
    X["o_rel_gap"] = X["o_gap_open"] - X["o_nsei_gap_open"]

    # Cross-sectional features (same information set across stocks on a date).
    X["x_rs5"] = X["f_r5"] - X["m_nsei_r5"]
    g = X.groupby(level="date")
    X["x_rank_r1"] = g["f_r1"].rank(pct=True)
    X["x_rank_r5"] = g["f_r5"].rank(pct=True)
    X["x_rank_relvol1"] = g["f_relvol1"].rank(pct=True)

    if mode != "postopen":
        X[POSTOPEN_FEATURES] = np.nan
    return X.drop(columns=["us_key"]).replace([np.inf, -np.inf], np.nan)


def point_in_time_violations(X: pd.DataFrame, mode: str) -> dict:
    """Audit the as-of columns: every input observation date must precede the forecast session."""
    dates = X.index.get_level_values("date")
    out = {}
    for col in ["asof_stock", "asof_nsei", "asof_vix", "asof_spx", "asof_ixic"]:
        if col in X:
            a = pd.to_datetime(X[col])
            bad = (a.notna() & (a.to_numpy() >= dates.to_numpy())).sum()
            out[col] = int(bad)
    if mode == "overnight":
        for col in ["asof_spx", "asof_ixic"]:
            if col in X:
                a, s = pd.to_datetime(X[col]), pd.to_datetime(X["asof_stock"])
                out[col + "_vs_prev_session"] = int((a.notna() & s.notna() & (a >= s)).sum())
    return out


def lookahead_check(panel: dict[str, pd.DataFrame], market: dict[str, pd.DataFrame], mode: str,
                    dates: list[pd.Timestamp], tickers: list[str] | None = None, builder=build_features) -> dict:
    """Truncation test: features for session t computed from the full history must equal features computed
    after deleting every observation dated >= t (postopen keeps only t's opening price)."""
    cols = FEATURE_SETS[mode]
    tickers = tickers or list(panel)[:10]
    sub = {t: panel[t] for t in tickers if t in panel}
    full = builder(sub, market, mode=mode)
    worst, checked, mismatches = 0.0, 0, []
    for d in dates:
        d = pd.Timestamp(d).normalize()
        trunc_mkt = {k: v[v.index < d] for k, v in market.items()}
        if mode == "postopen" and "^NSEI" in market and d in market["^NSEI"].index:
            nsei_open = float(market["^NSEI"].loc[d, "Open"])
        else:
            nsei_open = None
        opens = {t: float(df.loc[d, "Open"]) for t, df in sub.items() if d in df.index} if mode == "postopen" else None
        live = builder(sub, trunc_mkt, mode=mode, target_date=d, live_open=opens, live_nsei_open=nsei_open)
        if live.empty:
            continue
        # Cross-sectional ranks depend on which tickers have rows on d; compare only on common tickers.
        for t in sub:
            if (d, t) not in full.index or (d, t) not in live.index:
                continue
            a = full.loc[(d, t), cols].astype(float).to_numpy()
            b = live.loc[(d, t), cols].astype(float).to_numpy()
            both = ~(np.isnan(a) & np.isnan(b))
            diff = np.abs(np.nan_to_num(a[both], nan=1e9) - np.nan_to_num(b[both], nan=-1e9))
            rel = diff / np.maximum(1e-9, np.abs(np.nan_to_num(a[both])))
            m = float(np.nanmax(np.minimum(diff, rel))) if diff.size else 0.0
            checked += 1
            if m > 1e-6:
                bad = [cols[i] for i in range(len(cols)) if not (np.isnan(a[i]) and np.isnan(b[i]))
                       and (np.isnan(a[i]) != np.isnan(b[i]) or abs(a[i] - b[i]) > 1e-6 * max(1.0, abs(a[i])))]
                mismatches.append({"date": str(d.date()), "ticker": t, "features": bad[:8]})
            worst = max(worst, m)
    return {"mode": mode, "rows_checked": checked, "max_discrepancy": worst, "passed": checked > 0 and not mismatches,
            "mismatches": mismatches[:20]}

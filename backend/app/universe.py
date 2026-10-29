"""NSE symbol list and liquid-universe construction.

The symbol master is the official NSE EQUITY_L.csv (synced by backend/sync_universe.py). Only EQ-series
securities are considered for the liquid universe (BE/BZ are trade-for-trade / surveillance series).
Liquidity is measured from the provider's daily candles: median traded value (close x volume) over the
last 60 completed sessions. The universe reflects *current* listings, which introduces survivorship bias
into historical evaluation (delisted names are absent); this is disclosed in every evaluation.
"""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd

from . import providers
from .config import IST, settings

log = logging.getLogger("imi.universe")
MASTER = settings.data_dir / "universe.csv"
LIQUID = settings.data_dir / "universe_liquid.csv"
LIQUID_META = settings.data_dir / "universe_liquid_meta.json"

BENCHMARKS = {
    "^NSEI": "NIFTY 50 index",
    "^INDIAVIX": "India VIX",
    "^GSPC": "S&P 500 (prior US session, closes before IST 09:00)",
    "^IXIC": "Nasdaq Composite (prior US session)",
}


def load_master() -> pd.DataFrame:
    if not MASTER.exists():
        return pd.DataFrame(columns=["symbol", "name", "exchange", "yahoo_symbol", "series", "isin"])
    df = pd.read_csv(MASTER, dtype=str).fillna("")
    for c in ["symbol", "name", "exchange", "yahoo_symbol", "series", "isin"]:
        if c not in df:
            df[c] = ""
    df["yahoo_symbol"] = df["yahoo_symbol"].str.strip()
    return df[df["yahoo_symbol"].str.len() > 0].drop_duplicates("yahoo_symbol")


def nse_eq_candidates() -> pd.DataFrame:
    m = load_master()
    nse = m[m["exchange"].str.upper().eq("NSE") & m["yahoo_symbol"].str.endswith(".NS")]
    if (nse["series"] != "").any():
        nse = nse[nse["series"].str.upper().eq("EQ")]
    return nse


def liquidity_stats(df: pd.DataFrame, lookback: int = 60) -> dict:
    d = df.dropna(subset=["Close"]).tail(lookback)
    tv = (d["Close"] * d["Volume"]).replace([np.inf, -np.inf], np.nan)
    return {"median_traded_value_cr": float(np.nanmedian(tv) / 1e7) if len(tv) else 0.0,
            "zero_volume_days": int((d["Volume"] <= 0).sum()) if "Volume" in d else lookback,
            "sessions_observed": int(len(d)), "last_close": float(d["Close"].iloc[-1]) if len(d) else None,
            "last_date": str(d.index.max().date()) if len(d) else None}


def build_liquid_universe(provider=None, scan_limit: int | None = None) -> dict:
    """Screen NSE EQ symbols on 3 months of daily data and keep the most liquid names."""
    provider = provider or providers.YahooProvider()
    cands = nse_eq_candidates()
    if scan_limit:
        cands = cands.head(scan_limit)
    tickers = cands["yahoo_symbol"].tolist()
    started = datetime.now(IST)
    data = provider.daily(tickers, period="3mo")
    providers._log_fetch(getattr(provider, "name", "provider"), "liquidity_screen_3mo", started, len(tickers), data)
    rows, reasons = [], {}
    for r in cands.to_dict("records"):
        t = r["yahoo_symbol"]
        df = data.get(t)
        if df is None or df.empty:
            reasons[t] = "no_data_from_provider"
            continue
        s = liquidity_stats(df)
        if s["sessions_observed"] < 40:
            reasons[t] = "fewer_than_40_recent_sessions"
        elif s["zero_volume_days"] > 3:
            reasons[t] = "zero_volume_days"
        elif (s["last_close"] or 0) < settings.min_price_inr:
            reasons[t] = f"price_below_{settings.min_price_inr:g}"
        elif s["median_traded_value_cr"] < settings.min_median_traded_value_cr:
            reasons[t] = "below_min_traded_value"
        else:
            rows.append({**r, **s})
    liquid = pd.DataFrame(rows)
    if not liquid.empty:
        liquid = liquid.sort_values("median_traded_value_cr", ascending=False)
        overflow = liquid.iloc[settings.universe_top_n:]
        for t in overflow["yahoo_symbol"]:
            reasons[t] = "outside_top_n_by_traded_value"
        liquid = liquid.head(settings.universe_top_n)
        liquid.to_csv(LIQUID, index=False)
    counts = pd.Series(list(reasons.values())).value_counts().to_dict() if reasons else {}
    meta = {"built_at_ist": datetime.now(IST).isoformat(), "source": getattr(provider, "name", "provider"),
            "candidates_eq_series": len(cands), "data_returned": len(data), "selected": int(len(liquid)),
            "excluded_counts": counts, "rules": {
                "series": "EQ only", "lookback_sessions": 60,
                "min_median_traded_value_cr": settings.min_median_traded_value_cr,
                "min_price_inr": settings.min_price_inr, "max_zero_volume_days": 3, "top_n": settings.universe_top_n},
            "note": "Current listings only (survivorship bias in history). Spread data is not available from the free source."}
    import json
    LIQUID_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_liquid() -> pd.DataFrame:
    if not LIQUID.exists():
        return pd.DataFrame(columns=["symbol", "name", "yahoo_symbol", "median_traded_value_cr"])
    return pd.read_csv(LIQUID, dtype={"symbol": str, "name": str, "yahoo_symbol": str})


def liquid_meta() -> dict:
    import json
    try:
        return json.loads(LIQUID_META.read_text(encoding="utf-8"))
    except Exception:
        return {}

"""Provider-independent market-data adapter.

`MarketDataProvider` is the interface; `YahooProvider` is the only implementation shipped. Yahoo Finance
(via yfinance) is unofficial: coverage, delays and rate limits are not guaranteed, it does not provide
NSE pre-open order-book data, and intraday bars may be delayed. Every fetch is logged with retrieval
time and the latest observation timestamp so freshness can be audited.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta
from typing import Protocol

import pandas as pd

from . import db
from .config import IST, settings

log = logging.getLogger("imi.providers")
OHLCV = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


class MarketDataProvider(Protocol):
    name: str

    def daily(self, tickers: list[str], period: str | None = None, start: str | None = None) -> dict[str, pd.DataFrame]: ...

    def intraday(self, tickers: list[str], interval: str = "5m", period: str = "1d") -> dict[str, pd.DataFrame]: ...


def _split_download(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in level0:
                out[t] = raw[t].copy()
    else:
        out[tickers[0]] = raw.copy()
    clean = {}
    for t, df in out.items():
        df = df.dropna(how="all")
        if "Close" not in df or df["Close"].dropna().empty:
            continue
        df = df[[c for c in OHLCV if c in df.columns]].dropna(subset=["Close"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        clean[t] = df
    return clean


class YahooProvider:
    name = "Yahoo Finance via yfinance (unofficial, best-effort)"

    def __init__(self, chunk_size: int = 100, retries: int = 2, timeout: int = 30):
        self.chunk_size, self.retries, self.timeout = chunk_size, retries, timeout

    def _download(self, tickers: list[str], **kw) -> dict[str, pd.DataFrame]:
        import yfinance as yf
        result: dict[str, pd.DataFrame] = {}
        for i in range(0, len(tickers), self.chunk_size):
            chunk = tickers[i:i + self.chunk_size]
            for attempt in range(self.retries + 1):
                try:
                    raw = yf.download(chunk, group_by="ticker", auto_adjust=False, progress=False,
                                      threads=True, timeout=self.timeout, **kw)
                    got = _split_download(raw, chunk)
                    result.update(got)
                    missing = [t for t in chunk if t not in got]
                    if missing and attempt < self.retries and len(missing) < len(chunk):
                        chunk = missing  # retry only failures
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                except Exception as e:
                    log.warning("yfinance chunk failed (attempt %s): %s", attempt + 1, e)
                    time.sleep(2 * (attempt + 1))
        return result

    def daily(self, tickers, period=None, start=None):
        kw = {"interval": "1d"}
        if start:
            kw["start"] = start
        else:
            kw["period"] = period or settings.history_period
        out = self._download(list(tickers), **kw)
        for df in out.values():
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.index.name = "Date"
        return out

    def intraday(self, tickers, interval="5m", period="1d"):
        out = self._download(list(tickers), interval=interval, period=period)
        for t, df in out.items():
            idx = pd.to_datetime(df.index)
            df.index = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
            df.index.name = "Datetime"
        return out


def _log_fetch(provider: str, op: str, started: datetime, n_req: int, data: dict[str, pd.DataFrame], err: str | None = None):
    latest = None
    if data:
        latest = str(max(pd.Timestamp(df.index.max()) for df in data.values()))
    db.insert("provider_log", {"provider": provider, "operation": op, "started_at_ist": started.isoformat(),
                               "finished_at_ist": datetime.now(IST).isoformat(), "ok": int(bool(data) and not err),
                               "n_requested": n_req, "n_returned": len(data), "latest_observation": latest, "error": err})


def _cache_file(ticker: str):
    return settings.daily_cache / (re.sub(r"[^A-Za-z0-9_.^-]", "_", ticker).replace("^", "IDX_") + ".csv")


def read_cached_daily(ticker: str) -> pd.DataFrame:
    p = _cache_file(ticker)
    if not p.exists():
        return pd.DataFrame(columns=OHLCV)
    try:
        df = pd.read_csv(p, parse_dates=["Date"], index_col="Date")
        return df.sort_index()
    except Exception:
        return pd.DataFrame(columns=OHLCV)


def _years(period: str) -> float:
    m = re.match(r"(\d+)(y|mo|d)", period or "5y")
    if not m:
        return 5
    n, u = int(m.group(1)), m.group(2)
    return n if u == "y" else n / 12 if u == "mo" else n / 365


def update_daily(tickers: list[str], provider: MarketDataProvider | None = None, period: str | None = None,
                 force_full: bool = False) -> dict:
    """Incrementally refresh the per-ticker daily cache.

    Tickers whose cache already spans the requested history get the last ~1 month re-downloaded and
    merged (overwriting recent rows so late corrections from the source are picked up).
    """
    provider = provider or YahooProvider()
    period = period or settings.history_period
    need_start = pd.Timestamp.now().normalize() - pd.Timedelta(days=int(_years(period) * 365) - 10)
    full, incremental = [], []
    for t in tickers:
        c = read_cached_daily(t)
        if force_full or c.empty or c.index.min() > need_start:
            full.append(t)
        else:
            incremental.append(t)
    started = datetime.now(IST)
    fetched: dict[str, pd.DataFrame] = {}
    err = None
    try:
        if full:
            fetched.update(provider.daily(full, period=period))
        if incremental:
            fetched.update(provider.daily(incremental, period="1mo"))
    except Exception as e:
        err = str(e)[:300]
        log.exception("daily update failed")
    _log_fetch(getattr(provider, "name", "provider"), f"daily_update(full={len(full)},incr={len(incremental)})",
               started, len(tickers), fetched, err)
    retrieved = datetime.now(IST).isoformat()
    updated = 0
    for t, new in fetched.items():
        old = read_cached_daily(t)
        merged = new if old.empty or t in full else pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
        merged = merged[[c for c in OHLCV if c in merged.columns]]
        merged.to_csv(_cache_file(t), index_label="Date")
        updated += 1
        db.insert("observations_meta", {
            "yahoo_symbol": t, "interval": "1d", "source": getattr(provider, "name", "provider"), "timezone": "Asia/Kolkata (exchange date)",
            "first_observation": str(merged.index.min().date()), "last_observation": str(merged.index.max().date()),
            "retrieved_at_ist": retrieved, "n_rows": int(len(merged)),
            "quality": "ok" if merged["Close"].notna().all() else "has_missing_close"}, replace=True)
    failed = [t for t in tickers if t not in fetched]
    return {"requested": len(tickers), "updated": updated, "failed": failed, "error": err, "retrieved_at_ist": retrieved}


def load_panel(tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        df = read_cached_daily(t)
        if not df.empty:
            out[t] = df
    return out


def fetch_intraday_snapshot(tickers: list[str], provider: MarketDataProvider | None = None,
                            as_of: datetime | None = None) -> dict[str, dict]:
    """Today's opening price and latest observed price from 5-minute bars, using only bars that had
    completed by `as_of`. Returns per-ticker observation metadata; never substitutes daily data."""
    provider = provider or YahooProvider()
    as_of = as_of or datetime.now(IST)
    started = datetime.now(IST)
    err = None
    try:
        bars = provider.intraday(tickers, interval="5m", period="1d")
    except Exception as e:
        bars, err = {}, str(e)[:300]
    _log_fetch(getattr(provider, "name", "provider"), "intraday_5m_snapshot", started, len(tickers), bars, err)
    retrieved = datetime.now(IST).isoformat()
    out = {}
    for t, df in bars.items():
        today = df[df.index.date == as_of.date()]
        # A 5-minute bar stamped 09:15 is complete at 09:20; only use bars whose end time <= as_of.
        done = today[today.index + timedelta(minutes=5) <= as_of]
        if today.empty:
            continue
        first = today.iloc[0]
        rec = {"source": getattr(provider, "name", "provider"), "interval": "5m", "timezone": "Asia/Kolkata",
               "retrieved_at_ist": retrieved,
               "open_price": float(first["Open"]) if today.index[0].time().strftime("%H:%M") == "09:15" else None,
               "open_bar_ts_ist": today.index[0].isoformat()}
        if not done.empty:
            last = done.iloc[-1]
            rec.update({"latest_price": float(last["Close"]),
                        "latest_bar_ts_ist": done.index[-1].isoformat(),
                        "latest_bar_end_ist": (done.index[-1] + timedelta(minutes=5)).isoformat(),
                        "age_minutes": round((as_of - (done.index[-1] + timedelta(minutes=5))).total_seconds() / 60, 1)})
        out[t] = rec
    return out

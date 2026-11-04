"""NSE public website / archive client (free, no login, no API key).

NSE's JSON API needs the cookies set by its home page, rejects bursts and sometimes answers 401/403/503, so this
client keeps one session, waits between calls, refreshes cookies on failure and caches every response on disk
under data/cache/nse/. A failed call returns None; callers treat that as "no data", never as an error.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import requests

from ..config import settings

if TYPE_CHECKING:
    import pandas as pd

log = logging.getLogger("imi.nse")
CACHE = settings.cache_dir / "nse"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
           "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}

OFFLINE = os.getenv("NSE_OFFLINE", "").lower() in {"1", "true", "yes"}   # tests: never touch the network
_session: requests.Session | None = None
_last_call = 0.0


QUICK = False   # set by refresh_nse_data(quick=True): the 09:00 report must not wait minutes for a slow NSE site


def _get(url: str, timeout: int = 30, min_gap: float = 0.7, retries: int = 3) -> requests.Response | None:
    global _session, _last_call
    if OFFLINE:
        return None
    if QUICK:
        timeout, retries = min(timeout, 8), 1
    for attempt in range(retries):
        try:
            if _session is None:
                _session = requests.Session()
                _session.headers.update(HEADERS)
                _session.get("https://www.nseindia.com/", timeout=timeout)
            wait = min_gap - (time.time() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.time()
            r = _session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            log.info("NSE %s -> HTTP %s (attempt %s)", url, r.status_code, attempt + 1)
        except Exception as e:
            log.info("NSE %s failed (attempt %s): %s", url, attempt + 1, e)
        _session = None  # refresh cookies
        time.sleep(3 * (attempt + 1))
    return None


def _cached_json(kind: str, key: str, url: str, refresh: bool = False):
    """JSON from cache or NSE. Responses for ranges that ended before today never change, so they are kept."""
    p = CACHE / kind / f"{key}.json.gz"
    if p.exists() and not refresh:
        return json.loads(gzip.decompress(p.read_bytes()))
    r = _get(url)
    if r is None:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(gzip.compress(json.dumps(data).encode()))
    return data


def _fmt(d: date) -> str:
    return d.strftime("%d-%m-%Y")


def _ranges(start: date, end: date, days: int):
    d = start
    while d <= end:
        e = min(end, d + timedelta(days=days - 1))
        yield d, e
        d = e + timedelta(days=1)


def _fetch_range(kind: str, url_tpl: str, start: date, end: date, chunk_days: int, progress=None) -> list[dict]:
    out = []
    today = date.today()
    for a, b in _ranges(start, end, chunk_days):
        key = f"{a:%Y%m%d}_{b:%Y%m%d}"
        data = _cached_json(kind, key, url_tpl.format(a=_fmt(a), b=_fmt(b)), refresh=b >= today - timedelta(days=1))
        rows = data.get("data", data) if isinstance(data, dict) else data
        if isinstance(rows, list):
            out.extend(rows)
        elif progress:
            progress(f"{kind} {key}: no data")
        if progress:
            progress(f"{kind} {key}: {len(rows) if isinstance(rows, list) else 0} rows")
    return out


def announcements(start: date, end: date, progress=None) -> list[dict]:
    """All corporate announcements (timestamped with an_dt) between two dates."""
    return _fetch_range("announcements", "https://www.nseindia.com/api/corporate-announcements?index=equities"
                        "&from_date={a}&to_date={b}", start, end, 2, progress)


def results_filings(start: date, end: date, progress=None) -> list[dict]:
    """Financial-results filings (broadCastDate = when the market saw them; xbrl = link to the numbers)."""
    return _fetch_range("results", "https://www.nseindia.com/api/corporates-financial-results?index=equities"
                        "&from_date={a}&to_date={b}&period=Quarterly", start, end, 7, progress)


def event_calendar(start: date, end: date, progress=None) -> list[dict]:
    """Scheduled board meetings (purpose e.g. 'Financial Results') by meeting date."""
    return _fetch_range("calendar", "https://www.nseindia.com/api/event-calendar?index=equities"
                        "&from_date={a}&to_date={b}", start, end, 14, progress)


def archive_file(url: str, name: str) -> Path | None:
    """Download a file from nsearchives (bhavcopies, index lists) once and keep it."""
    p = CACHE / "archives" / name
    if p.exists():
        return p
    r = _get(url, min_gap=0.4)
    if r is None or not r.content:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(r.content)
    return p


def delivery_day(d: date) -> "pd.DataFrame | None":
    """Delivery data for one session from NSE's full bhavcopy (EQ series): symbol, deliv_per, trades, qty.
    Only the needed columns are kept (data/cache/nse/delivery/YYYYMMDD.csv.gz). None on holidays / failures."""
    import io

    import pandas as pd
    p = CACHE / "delivery" / f"{d:%Y%m%d}.csv.gz"
    if p.exists():
        return pd.read_csv(p) if p.stat().st_size > 40 else None
    r = _get(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv", min_gap=0.3, retries=2)
    p.parent.mkdir(parents=True, exist_ok=True)
    if r is None:
        if d < date.today():
            p.write_text("")          # remember holidays / missing days
        return None
    try:
        df = pd.read_csv(io.BytesIO(r.content), skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        df["SERIES"], df["DELIV_PER"]  # noqa: B018 - must be a real bhavcopy
    except Exception:
        log.info("delivery %s: not a bhavcopy, skipped (will retry next run)", d)
        return None
    df = df[df["SERIES"].str.strip() == "EQ"]
    out = pd.DataFrame({"symbol": df["SYMBOL"].str.strip(),
                        "deliv_per": pd.to_numeric(df["DELIV_PER"], errors="coerce"),
                        "trades": pd.to_numeric(df["NO_OF_TRADES"], errors="coerce"),
                        "qty": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce")})
    out.to_csv(p, index=False, compression="gzip")
    return out


def fno_day(d: date) -> "pd.DataFrame | None":
    """Per-share F&O totals for one session from NSE's F&O bhavcopy (old format before Jul-2024, new after):
    symbol, fut_oi, fut_oi_chg, call_oi, put_oi. Cached in data/cache/nse/fno/YYYYMMDD.csv.gz."""
    import io
    import zipfile

    import pandas as pd
    p = CACHE / "fno" / f"{d:%Y%m%d}.csv.gz"
    if p.exists():
        return pd.read_csv(p) if p.stat().st_size > 40 else None
    new = d >= date(2024, 7, 8)
    mon = f"{d:%b}".upper()
    url = (f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip" if new else
           f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip")
    r = _get(url, min_gap=0.3, retries=2)
    p.parent.mkdir(parents=True, exist_ok=True)
    if r is None:
        if d < date.today():
            p.write_text("")
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        df.columns = [c.strip() for c in df.columns]
        if new:
            df = df.rename(columns={"FinInstrmTp": "inst", "TckrSymb": "symbol", "OptnTp": "opt", "OpnIntrst": "oi",
                                    "ChngInOpnIntrst": "oi_chg"})
            fut, opt = df["inst"] == "STF", df["inst"] == "STO"
        else:
            df = df.rename(columns={"INSTRUMENT": "inst", "SYMBOL": "symbol", "OPTION_TYP": "opt", "OPEN_INT": "oi",
                                    "CHG_IN_OI": "oi_chg"})
            fut, opt = df["inst"] == "FUTSTK", df["inst"] == "OPTSTK"
    except Exception:
        log.info("fno %s: not a bhavcopy, skipped (will retry next run)", d)
        return None
    f = df[fut].groupby("symbol")[["oi", "oi_chg"]].sum().rename(columns={"oi": "fut_oi", "oi_chg": "fut_oi_chg"})
    o = df[opt].groupby(["symbol", "opt"])["oi"].sum().unstack()
    out = f.join(o.rename(columns={"CE": "call_oi", "PE": "put_oi"})[["call_oi", "put_oi"]], how="left").reset_index()
    out.to_csv(p, index=False, compression="gzip")
    return out

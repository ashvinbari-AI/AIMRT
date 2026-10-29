"""NSE equity (CM segment) trading calendar.

Holidays are fetched from the official NSE holiday-master API and cached to data/nse_holidays.json.
If the API is unreachable the cached file is used; if neither exists only weekends are excluded and
callers receive a warning (holiday detection then relies on the absence of fresh exchange data).
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, time, timedelta

import requests

from .config import IST, settings

log = logging.getLogger("imi.calendar")
HOLIDAY_FILE = settings.data_dir / "nse_holidays.json"
NSE_HOLIDAY_URL = "https://www.nseindia.com/api/holiday-master?type=trading"
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://www.nseindia.com/resources/exchange-communication-holidays",
}


def now_ist() -> datetime:
    return datetime.now(IST)


def refresh_holidays(timeout: int = 15) -> dict:
    """Download the official CM-segment holiday list. Returns status metadata."""
    try:
        s = requests.Session()
        s.headers.update(_HEADERS)
        s.get("https://www.nseindia.com/", timeout=timeout)
        r = s.get(NSE_HOLIDAY_URL, timeout=timeout)
        r.raise_for_status()
        cm = r.json().get("CM", [])
        days = sorted({datetime.strptime(x["tradingDate"], "%d-%b-%Y").date().isoformat() for x in cm})
        if not days:
            raise ValueError("NSE response contained no CM holidays")
        existing = _load_file()
        merged = sorted(set(existing.get("holidays", [])) | set(days))
        payload = {"source": NSE_HOLIDAY_URL, "segment": "CM", "retrieved_at_ist": now_ist().isoformat(),
                   "holidays": merged,
                   "descriptions": {**existing.get("descriptions", {}),
                                    **{datetime.strptime(x["tradingDate"], "%d-%b-%Y").date().isoformat(): x.get("description", "")
                                       for x in cm}}}
        HOLIDAY_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"ok": True, "count": len(days)}
    except Exception as e:  # network, format or block
        log.warning("NSE holiday refresh failed: %s", e)
        return {"ok": False, "error": str(e)[:200]}


def _load_file() -> dict:
    try:
        return json.loads(HOLIDAY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def holidays() -> set[date]:
    return {date.fromisoformat(d) for d in _load_file().get("holidays", [])}


def calendar_status() -> dict:
    f = _load_file()
    years = sorted({d[:4] for d in f.get("holidays", [])})
    current_year = str(now_ist().year)
    return {"source": f.get("source", "none"), "retrieved_at_ist": f.get("retrieved_at_ist"),
            "years_covered": years, "holiday_count": len(f.get("holidays", [])),
            "covers_current_year": current_year in years,
            "warning": None if current_year in years else
            "Official NSE holiday list for the current year is not cached; only weekends are excluded."}


def is_trading_day(d: date, hol: set[date] | None = None) -> bool:
    hol = holidays() if hol is None else hol
    return d.weekday() < 5 and d not in hol


def next_trading_day(d: date, hol: set[date] | None = None) -> date:
    hol = holidays() if hol is None else hol
    x = d + timedelta(days=1)
    while not is_trading_day(x, hol):
        x += timedelta(days=1)
    return x


def previous_trading_day(d: date, hol: set[date] | None = None) -> date:
    hol = holidays() if hol is None else hol
    x = d - timedelta(days=1)
    while not is_trading_day(x, hol):
        x -= timedelta(days=1)
    return x


def target_session(at: datetime | None = None, hol: set[date] | None = None) -> date:
    """The session a 'same-day' forecast generated at `at` refers to.

    Today if it is a trading day and the session has not closed; otherwise the next trading day.
    """
    at = at or now_ist()
    hol = holidays() if hol is None else hol
    d = at.date()
    if is_trading_day(d, hol) and at.time() < MARKET_CLOSE:
        return d
    return next_trading_day(d, hol)


def session_phase(at: datetime | None = None, hol: set[date] | None = None) -> str:
    at = at or now_ist()
    hol = holidays() if hol is None else hol
    if not is_trading_day(at.date(), hol):
        return "non_trading_day"
    t = at.time()
    if t < time(9, 0):
        return "before_preopen"
    if t < MARKET_OPEN:
        return "preopen_session"
    if t <= MARKET_CLOSE:
        return "market_open"
    return "after_close"

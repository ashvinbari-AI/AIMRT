"""Backfill free historical data from NSE into data/cache/nse/ (safe to re-run: cached files are skipped).

    python backend/fetch_history.py events            # announcements, results filings, results calendar
    python backend/fetch_history.py events --start 2021-10-01
    python backend/fetch_history.py delivery          # delivery % per share per day (full bhavcopy)
    python backend/fetch_history.py fno               # F&O open interest per share per day
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.sources import nse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["events", "delivery", "fno"])
    ap.add_argument("--start", default="2021-10-01")
    ap.add_argument("--end", default=str(date.today()))
    a = ap.parse_args()
    s, e = date.fromisoformat(a.start), date.fromisoformat(a.end)
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.what == "events":
        print("results filings:", len(nse.results_filings(s, e, log)))
        print("results calendar:", len(nse.event_calendar(s, e, log)))
        print("announcements:", len(nse.announcements(s, e, log)))
    if a.what in ("delivery", "fno"):
        from datetime import timedelta
        fetch = nse.delivery_day if a.what == "delivery" else nse.fno_day
        d, n = s, 0
        while d <= e:
            if d.weekday() < 5 and fetch(d) is not None:
                n += 1
                if n % 50 == 0:
                    log(f"{a.what}: {n} sessions, at {d}")
            d += timedelta(days=1)
        print(f"{a.what} sessions:", n)


if __name__ == "__main__":
    main()

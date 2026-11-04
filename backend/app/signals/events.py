"""Strategy 2 - earnings and corporate events (NSE results filings, results calendar, announcements).

Every NSE filing has a timestamp. For a forecast made at 09:00 IST on session t, an event is usable only if it was
published before 09:00 on t. Events are split by when they appeared relative to the previous session p:

  * overnight - after p's close (15:30) and before 09:00 on t: not yet in any price, the market reacts on t
  * prev_day  - during p's trading hours: the market has partly reacted already

Features (0/1 flags unless noted; NaN before the downloaded history starts):
  ev_res_overnight / ev_res_prev_day   quarterly results published in that window
  ev_res_today / ev_res_tomorrow       results board meeting scheduled for t / the next session (calendar)
  ev_res_recent5                       results published in the 5 sessions before p (post-results drift)
  ev_order, ev_rating_up, ev_rating_down, ev_penalty, ev_takeover, ev_deal, ev_price_query
                                       announcement types, overnight or prev_day
  ev_material_overnight                number of non-routine announcements published overnight
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from ..sources import nse

log = logging.getLogger("imi.events")

ROUTINE = {"Shareholders meeting", "Loss of Share Certificates", "Trading Window", "Issue of Duplicate Share Certificate",
           "Copy of Newspaper Publication", "Certificate under SEBI (Depositories and Participants) Regulations, 2018",
           "Record Date", "Corrigendum", "Analysts/Institutional Investor Meet/Con. Call Updates", "ESOP/ESOS/ESPS",
           "Change in Director(s)", "Appointment", "Cessation", "Resignation", "Resignation of Independent director",
           "Allotment of Securities", "Options to purchase securities", "Change in Management"}

# Announcement type -> feature, by NSE's category ("desc") or words in the summary text.
def _types(desc: str, text: str) -> set[str]:
    d, t = (desc or "").lower(), (text or "").lower()
    out = set()
    if "bagging" in d or "orders/contracts" in d or ("order" in t and ("receiv" in t or "bag" in t or "award" in t)):
        out.add("ev_order")
    if "credit rating" in d or "rating" in d:
        if any(w in t for w in ("upgrade", "upgraded", "revised upward", "positive")):
            out.add("ev_rating_up")
        elif any(w in t for w in ("downgrade", "downgraded", "revised downward", "negative", "withdrawn")):
            out.add("ev_rating_down")
    if "action(s)" in d or "penalt" in t or "show cause" in t or "sebi order" in t or "insolvency" in d or "litigation" in d:
        out.add("ev_penalty")
    if "takeover" in d or "sast" in d or "promoter" in t and ("acqui" in t or "purchase" in t):
        out.add("ev_takeover")
    if "acquisition" in d or "amalgamation" in d or "merger" in d or "scheme of arrangement" in d or "buyback" in d or "buy back" in d:
        out.add("ev_deal")
    if "spurt" in d or "price movement" in d or "clarification" in d:
        out.add("ev_price_query")
    return out


ANN_FLAGS = ["ev_order", "ev_rating_up", "ev_rating_down", "ev_penalty", "ev_takeover", "ev_deal", "ev_price_query"]
EVENT_FEATURES = ["ev_res_overnight", "ev_res_prev_day", "ev_res_today", "ev_res_tomorrow", "ev_res_recent5",
                  *ANN_FLAGS, "ev_material_overnight"]


def _assign_sessions(ts: pd.Series, sessions: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Map timestamps to (session t whose 09:00 forecast first sees them, window 'overnight'|'prev_day')."""
    cut = sessions + pd.Timedelta(hours=9)
    idx = np.searchsorted(cut.values, ts.values, side="left")
    ok = (idx > 0) & (idx < len(sessions))
    sess = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    win = pd.Series(None, index=ts.index, dtype=object)
    sess[ok] = sessions[idx[ok]]
    prev_close = sessions[np.clip(idx - 1, 0, len(sessions) - 1)] + pd.Timedelta(hours=15, minutes=30)
    win[ok] = np.where(ts.values[ok] > prev_close[ok], "overnight", "prev_day")
    return sess, win


def load_events(start: date, end: date) -> dict[str, pd.DataFrame]:
    """Downloaded (cached) NSE data as tidy frames: symbol, ts, and type columns."""
    res = pd.DataFrame(nse.results_filings(start, end))
    ann = pd.DataFrame(nse.announcements(start, end))
    cal = pd.DataFrame(nse.event_calendar(start, end))
    out = {}
    if not res.empty:
        res["ts"] = pd.to_datetime(res["broadCastDate"].fillna(res["filingDate"]), format="mixed", errors="coerce")
        out["results"] = res[["symbol", "ts", "relatingTo", "xbrl", "consolidated"]].dropna(subset=["ts"])
    if not ann.empty:
        ann["ts"] = pd.to_datetime(ann["an_dt"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
        ann["types"] = [_types(d, t) for d, t in zip(ann["desc"], ann["attchmntText"])]
        ann["material"] = ~ann["desc"].isin(ROUTINE)
        out["announcements"] = ann[["symbol", "ts", "desc", "attchmntText", "types", "material"]].dropna(subset=["ts"])
    if not cal.empty:
        cal["day"] = pd.to_datetime(cal["date"], format="%d-%b-%Y", errors="coerce")
        cal = cal[cal["purpose"].fillna("").str.contains("result", case=False)]
        out["calendar"] = cal[["symbol", "day", "purpose"]].dropna(subset=["day"])
    return out


def add_event_features(X: pd.DataFrame, events: dict[str, pd.DataFrame], coverage_start: pd.Timestamp) -> pd.DataFrame:
    """Attach EVENT_FEATURES to X (index date, ticker like 'TCS.NS')."""
    sessions = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    sym = X.index.get_level_values("ticker").str.replace(r"\.NS$", "", regex=True)
    key = pd.MultiIndex.from_arrays([X.index.get_level_values("date"), sym])
    F = pd.DataFrame(0.0, index=key, columns=EVENT_FEATURES)

    def mark(frame, col, count=False):
        """Set col for every (session, symbol) in frame: 1 (flag) or the number of items (count=True)."""
        if frame.empty:
            return
        s = frame.groupby(["session", "symbol"]).size()
        s = (s if count else s.clip(upper=1)).reindex(F.index).dropna()
        F.loc[s.index, col] = s.to_numpy()

    res = events.get("results", pd.DataFrame())
    if not res.empty:
        r = res.copy()
        r["session"], r["window"] = _assign_sessions(r["ts"], sessions)
        r = r.dropna(subset=["session"]).drop_duplicates(["session", "symbol", "window"])
        mark(r[r["window"] == "overnight"], "ev_res_overnight")
        mark(r[r["window"] == "prev_day"], "ev_res_prev_day")
        # Post-results drift: results first seen 2..6 sessions before t.
        pos = pd.Series(np.arange(len(sessions)), index=sessions)
        rr = r[["session", "symbol"]].copy()
        rr["i"] = pos.reindex(rr["session"]).to_numpy()
        for lag in range(1, 6):
            lagged = rr.assign(session=sessions[np.clip(rr["i"] + lag, 0, len(sessions) - 1)].values)
            lagged = lagged[rr["i"] + lag < len(sessions)]
            mark(lagged, "ev_res_recent5")
    cal = events.get("calendar", pd.DataFrame())
    if not cal.empty:
        c = cal.rename(columns={"day": "session"})
        c = c[c["session"].isin(sessions)]
        mark(c, "ev_res_today")
        nxt = pd.Series(sessions[1:], index=sessions[:-1])          # session -> next session
        prev_of = pd.Series(nxt.index, index=nxt.values)            # next session -> session
        c2 = c.assign(session=prev_of.reindex(c["session"]).to_numpy()).dropna(subset=["session"])
        mark(c2, "ev_res_tomorrow")
    ann = events.get("announcements", pd.DataFrame())
    if not ann.empty:
        a = ann.copy()
        a["session"], a["window"] = _assign_sessions(a["ts"], sessions)
        a = a.dropna(subset=["session"])
        for flag in ANN_FLAGS:
            mark(a[a["types"].map(lambda s, f=flag: f in s)], flag)
        mark(a[(a["window"] == "overnight") & a["material"]], "ev_material_overnight", count=True)
    F.loc[F.index.get_level_values(0) < coverage_start] = np.nan
    F.index = X.index
    return X.join(F)

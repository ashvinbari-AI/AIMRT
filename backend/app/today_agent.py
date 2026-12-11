"""'Today's shares' agent (run at ~09:20): the post-open forecast plus same-day evidence, cut to a short list.

Evidence, all free:
  model         latest post-open report (expected move from today's open)
  pre-open      NSE pre-open session (09:00-09:08): total buy vs sell quantity per share, and the opening (IEP) move
  large deals   NSE bulk / block deals of the previous session (named buyers and sellers)
  FII / DII     NSE provisional institutional flows of the previous session (market mood, shown only)
  news          NSE filings + publisher headlines already in the report, and market feeds matched by company name

The selection rule below is NOT backtested: NSE does not offer free history of pre-open orders or large deals.
Every day's list is saved and graded after the close (entry = today's open, exit = close, minus intraday costs),
so the page shows the rule's real track record as it builds up. Data: data/reports/today_agent/<date>.json.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from .config import IST, settings

DIR = settings.reports_dir / "today_agent"
HISTORY = settings.reports_dir / "history"           # saved reports, by id
TOP = 10          # main list (graded and counted in the track record)
MORE = 10         # extra shares shown below it, lower chance (graded, not counted)
NEG = re.compile(r"\b(fraud|raid|resign\w*|penalt\w*|downgrad\w*|default\w*|plunge\w*|crash\w*|slump\w*|probe|"
                 r"sebi order|insolvenc\w*|pledge\w*|loss widen\w*|net loss|tumble\w*|sell-?off|block deal sell)\b", re.I)
POS = re.compile(r"\b(order win|bags?|wins?|secures?|approval|approved|upgrad\w*|record|buyback|bonus|"
                 r"acquisition|acquires?|profit (?:rises|jumps|up)|surges?|rall(?:y|ies)|partnership|contract)\b", re.I)


def _num(x) -> float | None:
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return None


def fetch_preopen() -> dict[str, dict]:
    from .sources import nse
    r = nse._get("https://www.nseindia.com/api/market-data-pre-open?key=ALL", timeout=20)
    out = {}
    if r is None:
        return out
    for row in r.json().get("data", []):
        m, d = row.get("metadata", {}), (row.get("detail") or {}).get("preOpenMarket", {})
        buy, sell = _num(d.get("totalBuyQuantity")), _num(d.get("totalSellQuantity"))
        out[m.get("symbol")] = {"iep_pct": _num(m.get("pChange")), "buy_qty": buy, "sell_qty": sell,
                                "buy_share": buy / (buy + sell) if buy is not None and sell and buy + sell > 0 else None}
    return out


def fetch_large_deals() -> tuple[dict[str, list], str | None]:
    from .sources import nse
    r = nse._get("https://www.nseindia.com/api/snapshot-capital-market-largedeal", timeout=20)
    if r is None:
        return {}, None
    j, out = r.json(), {}
    for kind, key in (("Bulk deal", "BULK_DEALS_DATA"), ("Block deal", "BLOCK_DEALS_DATA")):
        for d in j.get(key) or []:
            if d.get("buySell") in ("BUY", "SELL"):
                out.setdefault(d["symbol"], []).append({"kind": kind, "side": d["buySell"], "client": d.get("clientName"),
                                                        "qty": _num(d.get("qty")), "price": _num(d.get("watp"))})
    return out, j.get("as_on_date")


def fetch_fii_dii() -> list[dict]:
    from .sources import nse
    r = nse._get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=20)
    if r is None:
        return []
    return [{"who": x.get("category"), "date": x.get("date"), "net_cr": _num(x.get("netValue"))} for x in r.json()]


def _headlines() -> list[dict]:
    try:
        from .news_llm import market_news
        return [i for i in market_news(hours=20, max_items=3000, filings=True).get("items", [])
                if i.get("source") != "LiveSquawk"]
    except Exception:
        return []


def _name_key(name: str) -> str:
    """First distinctive word of the company name, e.g. 'Juniper Green Energy Limited' -> 'juniper'."""
    words = [w for w in re.findall(r"[a-z0-9&]+", name.lower()) if w not in {"the", "of", "and", "india", "indian", "ltd", "limited"}]
    return words[0] if words and len(words[0]) >= 4 else ""


def _news_for(row: dict, headlines: list[dict]) -> list[dict]:
    items = [{"title": a.get("title", "") + (" – " + a["details"] if a.get("details") else ""), "source": a.get("source"),
              "url": a.get("url"), "at": a.get("published_ist")} for a in (row.get("announcements") or [])]
    items += [{"title": c.get("title", ""), "source": c.get("source"), "url": c.get("url"), "at": c.get("published_ist")}
              for c in (row.get("catalysts") or [])]
    key, sym = _name_key(row.get("name", "")), row["symbol"].lower()
    for h in headlines:
        full = h["title"] + (" – " + h["details"] if h.get("details") else "")
        t = full.lower()
        if re.search(rf"\b{re.escape(sym)}\b", t) or (key and re.search(rf"\b{re.escape(key)}\b", t)):
            items.append({"title": full[:300], "source": h.get("source"), "url": h.get("url"), "at": h.get("published_ist")})
    seen, out = set(), []
    for i in items:
        k = i["title"][:80].lower()
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out[:6]


def pick(rows: list[dict], pre: dict, deals: dict, headlines: list[dict], top: int = TOP + MORE) -> tuple[list[dict], int]:
    """Candidates: ranked shares the model expects to rise from the open with decent data. Then drop any that
    opened more than 5% up or down (a shock the model has not seen enough of), or has bad news / a large sale.
    Order by the model's forecast with small bonuses for buying evidence. The pre-open buy/sell balance is only a
    bonus, not a filter: the model favours shares that opened lower, where sellers usually outnumber buyers.
    Returns (picks, candidates checked)."""
    cands = [r for r in rows if r.get("rank") is not None and (r.get("expected_return_from_open_pct") or 0) > 0
             and r.get("data_confidence") != "low" and r.get("opening_price")]
    cands.sort(key=lambda r: -r["expected_return_from_open_pct"])
    cands = cands[:60]
    out = []
    for r in cands:
        p = pre.get(r["symbol"], {})
        news = _news_for(r, headlines)
        d = deals.get(r["symbol"], [])
        bad = [n["title"] for n in news if NEG.search(n["title"])]
        sold = [x for x in d if x["side"] == "SELL"]
        gap = p.get("iep_pct")
        if gap is None and r.get("previous_close"):
            gap = (r["opening_price"] / r["previous_close"] - 1) * 100
        if bad or sold or abs(gap or 0) > 5:
            continue
        good = [n["title"] for n in news if POS.search(n["title"])]
        bought = [x for x in d if x["side"] == "BUY"]
        score = r["expected_return_from_open_pct"] + 0.3 * bool(good) + 0.3 * bool(bought) + \
            (0.3 * (p["buy_share"] - 0.5) if p.get("buy_share") is not None else 0)
        why = [f"Model: expects {r['expected_return_from_open_pct']:+.2f}% from today's open"
               f" ({r['expected_relative_pct']:+.2f}% vs the average share)" if r.get("expected_relative_pct") is not None
               else f"Model: expects {r['expected_return_from_open_pct']:+.2f}% from today's open"]
        if p.get("buy_share") is not None:
            ratio = p["buy_qty"] / p["sell_qty"] if p.get("sell_qty") else None
            why.append(f"Pre-open: buyers {ratio:.1f}x sellers" if ratio else "Pre-open: only buyers, no sellers")
        if gap:
            why.append(f"Opened {gap:+.1f}% vs yesterday's close")
        for x in bought[:2]:
            why.append(f"{x['kind']}: {x['client']} bought {x['qty']:,.0f} shares" if x.get("qty") else f"{x['kind']}: {x['client']} bought")
        for g in good[:2]:
            why.append(f"News: {g}")
        out.append({"symbol": r["symbol"], "name": r["name"], "yahoo_symbol": r["yahoo_symbol"], "sector": r.get("sector"),
                    "buy_price": round(r["opening_price"], 2), "expected_pct": round(r["expected_return_from_open_pct"], 2),
                    "expected_close": r.get("expected_close"), "low_close": r.get("expected_close_low"),
                    "high_close": r.get("expected_close_high"), "preopen_buy_share": p.get("buy_share"),
                    "preopen_gap_pct": round(gap, 2) if gap is not None else None, "deals": d, "news": news, "why": why, "score": round(score, 3)})
    out.sort(key=lambda x: -x["score"])
    out = out[:top]
    groups = rank_groups()
    for i, x in enumerate(out, 1):
        x["group"] = next((g for g in groups if g["from"] <= i <= g["to"]), None)
    return out, len(cands)


_GROUPS: dict = {}


def rank_groups() -> list[dict]:
    """How shares at each rank of the 09:20 model really did in its 2-year walk-forward test (buy at the open, sell at
    the close, after intraday costs). Read from data/backtests/research/s8_predictions.csv.gz; cached per file date."""
    import pandas as pd
    from .modeling import round_trip_cost_pct
    f = settings.backtests_dir / "research" / "s8_predictions.csv.gz"
    if not f.exists():
        return []
    key = f.stat().st_mtime
    if _GROUPS.get("key") != key:
        P = pd.read_csv(f, usecols=["date", "pred", "ret"]).dropna()
        P["rk"] = P.groupby("date")["pred"].rank(ascending=False, method="first")
        net = P["ret"] - round_trip_cost_pct(delivery=False)
        out = []
        for a, b in ((1, 5), (6, 10), (11, 15), (16, 20)):
            m = (P["rk"] >= a) & (P["rk"] <= b)
            out.append({"from": a, "to": b, "win_pct": round(100 * float((net[m] > 0).mean())),
                        "avg_pct": round(float(net[m].mean() * 100), 2), "cases": int(m.sum())})
        _GROUPS.update(key=key, groups=out)
    return _GROUPS["groups"]


ARCHIVE = settings.data_dir / "history" / "nse_daily"


def archive(day: str, pre: dict, deals: dict, deals_day: str | None, fii: list) -> None:
    """Keep the whole NSE pre-open book (every share), bulk/block deals and FII/DII for the day. NSE gives no free
    history of these, so we build our own: after ~60 sessions they can be backtested as model features.
    Never overwrites a day that already has pre-open data."""
    import gzip
    f = ARCHIVE / f"{day}.json.gz"
    if not pre or f.exists():
        return
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    blob = {"session": day, "saved_at_ist": datetime.now(IST).isoformat(timespec="minutes"),
            "preopen": pre, "large_deals": deals, "deals_day": deals_day, "fii_dii": fii}
    f.write_bytes(gzip.compress(json.dumps(blob, default=str).encode("utf-8")))


def build(progress=None) -> dict:
    """Make today's list from the latest post-open report. Saved as data/reports/today_agent/<date>.json."""
    say = progress or (lambda m: None)
    rep = _read(settings.reports_dir / "latest_postopen_report.json")
    today = datetime.now(IST).date().isoformat()
    if not rep or rep.get("target_session") != today:
        return {"status": "none", "message": "Today's 9:20 forecast is not ready yet. It is made after 9:20 on a trading day."}
    say("today: NSE pre-open, bulk/block deals, FII/DII, headlines")
    pre = fetch_preopen()
    deals, deals_day = fetch_large_deals()
    fii = fetch_fii_dii()
    archive(today, pre, deals, deals_day, fii)
    found, n = pick(rep["rows"], pre, deals, _headlines())
    picks, more = found[:TOP], found[TOP:]
    out = {"status": "ok", "session": today, "made_at_ist": datetime.now(IST).isoformat(timespec="minutes"),
           "report_id": rep.get("id"), "model_version": rep["rows"][0].get("model_version") if rep["rows"] else None,
           "candidates": n, "picks": picks, "more": more, "fii_dii": fii, "deals_day": deals_day,
           "sources": {"preopen": len(pre), "large_deals": sum(len(v) for v in deals.values()), "fii_dii": len(fii)},
           "sell_by": "15:15", "rule": "not backtested: graded live every day"}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{today}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def grade_all() -> int:
    """After the close: return of each pick from today's open to the close, minus intraday costs, vs the average
    ranked share of the same report. Days already graded as final are skipped."""
    from .accuracy import actual_closes
    from .modeling import round_trip_cost_pct
    cost = round_trip_cost_pct(delivery=False) * 100
    n = 0
    for f in sorted(DIR.glob("*.json")) if DIR.exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("status") != "ok" or (d.get("grade") or {}).get("final"):
            continue
        rep = _read(HISTORY / f"{d['report_id']}.json") or {}
        rows = [r for r in rep.get("rows", []) if r.get("rank") is not None and r.get("opening_price")]
        extra = d.get("more") or []
        tick = list({p["yahoo_symbol"] for p in d["picks"] + extra} | {r["yahoo_symbol"] for r in rows})
        if not tick:
            continue
        closes, final, _ = actual_closes(tick, d["session"])
        if closes.empty:
            continue
        for p in d["picks"] + extra:
            c = closes.get(p["yahoo_symbol"])
            p["close"] = None if c is None else round(float(c), 2)
            p["result_pct"] = None if c is None else round(float((c / p["buy_price"] - 1) * 100 - cost), 2)
        res = [p["result_pct"] for p in d["picks"] if p.get("result_pct") is not None]
        allr = [float((closes[r["yahoo_symbol"]] / r["opening_price"] - 1) * 100 - cost) for r in rows if r["yahoo_symbol"] in closes]
        d["grade"] = {"final": bool(final), "avg_pct": round(sum(res) / len(res), 2) if res else None,
                      "won": int(sum(x > 0 for x in res)), "n": len(res),
                      "all_shares_avg_pct": round(sum(allr) / len(allr), 2) if allr else None}
        f.write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
        n += 1
    return n


def track_record(days: int = 20) -> dict:
    g = []
    for f in sorted(DIR.glob("*.json"))[-days * 2:] if DIR.exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        gr = d.get("grade") or {}
        if gr.get("final") and gr.get("avg_pct") is not None:
            g.append({"session": d["session"], **gr})
    g = g[-days:]
    if not g:
        return {"days": 0}
    beat = sum(x["all_shares_avg_pct"] is not None and x["avg_pct"] > x["all_shares_avg_pct"] for x in g)
    return {"days": len(g), "profit_days": sum(x["avg_pct"] > 0 for x in g), "beat_average_days": beat,
            "avg_pct": round(sum(x["avg_pct"] for x in g) / len(g), 2),
            "picks_won": sum(x["won"] for x in g), "picks": sum(x["n"] for x in g), "history": list(reversed(g))}


def chance(tr: dict | None = None) -> dict | None:
    """The honest 'chance of profit' shown on every card: the live record once it has 20 graded days, before that the
    model's own test on real 09:20 prices (5-minute bars, last ~55 sessions, top 10, after intraday costs)."""
    tr = tr if tr is not None else track_record()
    if tr.get("days", 0) >= 20 and tr.get("picks"):
        return {"pct": round(100 * tr["picks_won"] / tr["picks"]), "basis": f"this list's real results, last {tr['days']} days"}
    from . import db
    r = db.one("SELECT metrics FROM model_runs WHERE horizon='postopen' AND is_active=1")
    try:
        ic = json.loads(r["metrics"]).get("intraday_check") or {}
    except Exception:
        ic = {}
    if ic.get("ok"):
        return {"pct": round(100 * ic["win_days"]), "basis": f"model test on real 9:20 prices, {ic['sessions']} days",
                "avg_pct": round(ic["net_per_day_pct"], 2)}
    return None


def latest() -> dict:
    files = sorted(DIR.glob("*.json")) if DIR.exists() else []
    d = json.loads(files[-1].read_text(encoding="utf-8")) if files else {"status": "none",
                                                                         "message": "No list yet. It is made after 9:20 on trading days."}
    d["track_record"] = track_record()
    d["chance"] = chance(d["track_record"])
    return d


def _read(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

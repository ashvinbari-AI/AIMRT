"""News retrieval (Google News RSS) and optional Gemini explanations.

News is *not* a model feature: the free RSS feed has no reliable historical archive, so news cannot be
backtested without look-ahead risk. Headlines are attached to forecasts as evidence to verify, filtered to
items published before the forecast timestamp. Gemini only rewrites supplied facts; it never produces prices
or probabilities, and the report pipeline works without it.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

import requests

from .config import IST, gemini_key, redact, settings


def safe_url(u) -> str:
    """Only http(s) links from external feeds are kept; anything else (javascript:, data:, ...) becomes ''."""
    u = str(u or "").strip()
    return u if re.match(r"^https?://", u, re.IGNORECASE) else ""

log = logging.getLogger("imi.news")


# Indian business-news publishers searched explicitly (Google News site: queries; links go to the publisher).
TRUSTED_SOURCES = {
    "economictimes.indiatimes.com": "The Economic Times", "etnownews.com": "ET Now", "ndtvprofit.com": "NDTV Profit",
    "cnbctv18.com": "CNBC-TV18", "moneycontrol.com": "Moneycontrol", "livemint.com": "Mint",
    "business-standard.com": "Business Standard", "thehindubusinessline.com": "BusinessLine",
    "financialexpress.com": "Financial Express", "reuters.com": "Reuters",
}
TRUSTED_NAMES = {"the economic times", "et now", "ndtv profit", "cnbc tv18", "cnbc-tv18", "moneycontrol", "moneycontrol.com",
                 "livemint", "mint", "business standard", "the hindu businessline", "businessline", "financial express",
                 "the financial express", "reuters"}
NOT_AVAILABLE = {
    "LiveSquawk audio squawk": "paid real-time service; only its public 'latest news' page is used",
    "ScoutQuest": "no public news feed found",
}
_GENERIC = {"limited", "ltd", "ltd.", "industries", "industry", "corporation", "corp", "company", "co", "enterprises",
            "services", "technologies", "holdings", "india", "of", "the", "and", "&"}
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}
_SUFFIX = re.compile(r"\s+-\s+[^-]+$")   # " - Publisher" appended by Google News
_cache: dict = {}


def _clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\b(Limited|Ltd\.?)\b", "", name or "", flags=re.I)).strip()


def _match_terms(name: str, symbol: str) -> list[str]:
    """Phrases a headline must contain to count as being about this company."""
    clean = _clean_name(name)
    core = " ".join(w for w in clean.split() if w.lower() not in _GENERIC)
    terms = {clean.lower()}
    if core and (len(core.split()) > 1 or len(core) >= 4):
        terms.add(core.lower())
    if symbol and symbol.isalpha() and len(symbol) >= 3:
        terms.add(symbol.lower())
    return [t for t in terms if t]


def _has(text: str, term: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text) is not None


def _relevant(title: str, terms: list[str]) -> bool:
    t = title.lower()
    return any(_has(t, term) for term in terms)


# Market context required for headlines from non-finance outlets (names like "Eternal" are common words).
_MARKET_WORDS = re.compile(
    r"\b(stocks?|share price|shares of|target|nse|bse|sensex|nifty|results?|q[1-4]|quarter|profit|revenue|ebitda|"
    r"brokerage|ipo|dividend|stake|m-?cap|market cap|rating|upgrade|downgrade|buy|sell|hold|order|deal|acquisition|"
    r"merger|board|earnings|guidance|block deal|fii|dii|rally|slumps?|surges?|jumps?|falls?|gains?)\b", re.I)


# Non-trusted outlets must also show Indian-market context (foreign firms share names, e.g. Taiwan's Eternal Materials).
_INDIA_CONTEXT = re.compile(r"(\b(nse|bse|sensex|nifty|inr|rs\.?|crore|lakh|india|indian|mumbai|dalal street|sebi)\b|₹)", re.I)
INDIAN_OUTLETS = {"goodreturns", "upstox", "business today", "zee business", "the hindu", "hindustan times", "india today",
                  "news18", "cnbc tv18 hindi", "the times of india", "times of india", "groww", "trendlyne", "5paisa",
                  "angel one", "outlook business", "fortune india", "inc42", "entrackr", "moneylife", "bq prime",
                  "the hindu businessline", "deccan herald", "economic times hindi"}


def _look_alikes(name: str, symbol: str, terms: list[str]) -> list[str]:
    """Names of *other* listed companies that contain this company's match terms (e.g. Reliance Power vs Reliance)."""
    try:
        from .universe import load_master
        m = load_master()
    except Exception:
        return []
    own = _clean_name(name).lower()
    out = set()
    for n, s in zip(m["name"], m["symbol"]):
        other = _clean_name(str(n)).lower()
        if s == symbol or not other or other == own:
            continue
        if any(_has(other, t) for t in terms) and len(other) > min(len(t) for t in terms):
            out.add(other)
    return sorted(out, key=len, reverse=True)


def _about_other_company(title: str, own_terms: list[str], own_full: str, look_alikes: list[str]) -> bool:
    t = title.lower()
    if own_full and _has(t, own_full):
        return False
    for other in look_alikes:
        core = " ".join(w for w in other.split() if w not in _GENERIC)
        for phrase in {other, core} - {""}:
            if phrase not in own_terms and _has(t, phrase):
                return True
    return False


def _google(query: str, timeout: int = 10) -> list:
    import feedparser
    url = f"https://news.google.com/rss/search?q={requests.utils.quote(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        return feedparser.parse(requests.get(url, timeout=timeout, headers=_UA).content).entries
    except Exception as e:
        log.info("google news query failed: %s", e)
        return []


def news_for_stock(name: str, symbol: str, before: datetime | None = None, max_age_hours: int = 72,
                   max_items: int = 12, timeout: int = 10) -> list[dict]:
    """Headlines naming the company: Indian business publishers first, then other outlets.
    Only items published before `before` and within `max_age_hours` are kept."""
    before = before or datetime.now(IST)
    clean = _clean_name(name) or symbol
    days = max(1, -(-max_age_hours // 24))
    sites = " OR ".join(f"site:{d}" for d in TRUSTED_SOURCES)
    queries = [f'"{clean}" when:{days}d ({sites})', f'"{clean}" (share OR shares OR stock OR NSE) when:{days}d']
    if symbol and symbol.isalpha() and symbol.lower() != clean.lower():
        queries.append(f'"{symbol}" NSE when:{days}d')
    terms = _match_terms(name, symbol)
    look_alikes = _look_alikes(name, symbol, terms)
    own_full = clean.lower()
    seen, out = set(), []
    for q in queries:
        for e in _google(q, timeout):
            raw = str(getattr(e, "title", ""))
            try:
                pub = parsedate_to_datetime(getattr(e, "published", "")).astimezone(IST)
            except Exception:
                continue
            if pub > before or pub < before - timedelta(hours=max_age_hours) or not _relevant(raw, terms):
                continue
            title = _SUFFIX.sub("", raw)
            key = re.sub(r"[^a-z0-9]", "", title.lower())[:90]
            if key in seen:
                continue
            seen.add(key)
            src_obj = getattr(e, "source", None)
            src = str(getattr(src_obj, "title", "")) if src_obj else ""
            href = str(getattr(src_obj, "href", "")) if src_obj else ""
            trusted = src.lower() in TRUSTED_NAMES or any(d in href for d in TRUSTED_SOURCES)
            if not trusted and not _MARKET_WORDS.search(title):
                continue  # e.g. a band or game that shares the company's name
            if not trusted and src.lower() not in INDIAN_OUTLETS and not _INDIA_CONTEXT.search(title):
                continue  # e.g. a foreign company with the same name
            if _about_other_company(title, terms, own_full, look_alikes):
                continue  # e.g. "Reliance Power" when looking for Reliance Industries
            out.append({"title": title[:300], "url": safe_url(getattr(e, "link", "")), "published_ist": pub.isoformat(),
                        "source": src, "trusted_source": trusted,
                        "retrieved_via": "Google News RSS (verify on the publisher / NSE filings)"})
    out.sort(key=lambda x: x["published_ist"], reverse=True)
    out.sort(key=lambda x: not x["trusted_source"])   # stable: trusted publishers first, newest first within each
    return out[:max_items]


def nse_announcements(symbol: str, before: datetime | None = None, days: int = 7, max_items: int = 8,
                      timeout: int = 15) -> list[dict]:
    """Official corporate announcements filed on NSE (the most reliable catalyst evidence)."""
    before = before or datetime.now(IST)
    try:
        s = requests.Session()
        s.headers.update({**_UA, "Accept": "application/json",
                          "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements"})
        s.get("https://www.nseindia.com/", timeout=timeout)
        r = s.get("https://www.nseindia.com/api/corporate-announcements",
                  params={"index": "equities", "symbol": symbol}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log.info("NSE announcements failed for %s: %s", symbol, e)
        return []
    out = []
    for a in data if isinstance(data, list) else []:
        try:
            pub = datetime.strptime(a.get("an_dt", ""), "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
        except Exception:
            continue
        if pub > before or pub < before - timedelta(days=days):
            continue
        out.append({"title": str(a.get("desc", ""))[:200], "details": str(a.get("attchmntText", "") or "")[:600],
                    "url": safe_url(a.get("attchmntFile")), "published_ist": pub.isoformat(),
                    "source": "NSE corporate announcement (official)", "trusted_source": True})
    out.sort(key=lambda x: x["published_ist"], reverse=True)
    return out[:max_items]


# ----------------------------------------------------------------------------- reliability ("confidence") of news
RELIABILITY_ORDER = {"official": 0, "high": 1, "medium": 2, "low": 3}
_STOP = {"with", "from", "that", "this", "after", "over", "into", "amid", "says", "will", "have", "more", "than",
         "what", "when", "your", "their", "about", "shares", "stock", "stocks", "share", "price", "today", "news"}


def reliability(item: dict) -> tuple[str, str]:
    src = (item.get("source") or "").lower()
    if "nse corporate announcement" in src:
        return "official", "Company filing on the stock exchange"
    if item.get("trusted_source") or src.startswith("livesquawk"):
        return "high", "Established financial news organisation"
    if src in INDIAN_OUTLETS:
        return "medium", "Indian finance / broker website"
    return "low", "Smaller or aggregator website — verify before relying on it"


def _tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) >= 4 and w not in _STOP}


def annotate(items: list[dict]) -> list[dict]:
    """Add reliability level and cross-source corroboration (same story reported by other outlets)."""
    toks = [_tokens(i["title"]) for i in items]
    for k, it in enumerate(items):
        lvl, why = reliability(it)
        it["reliability"], it["reliability_reason"] = lvl, why
        others = set()
        for j, other in enumerate(items):
            if j == k or other.get("source") == it.get("source") or not toks[k] or not toks[j]:
                continue
            shared = len(toks[k] & toks[j])
            overlap = shared / max(1, min(len(toks[k]), len(toks[j])))
            if shared >= 3 and overlap >= 0.6:  # same story, not just the same company name
                others.add(other.get("source"))
        it["corroborated_by"] = sorted(s for s in others if s)
    return items


# ----------------------------------------------------------------------------- market-wide news
LIVESQUAWK_URL = "https://www.livesquawk.com/latest-news"
MARKET_FEEDS = {
    "The Economic Times": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "CNBC-TV18": "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/market.xml",
    "Moneycontrol": "https://www.moneycontrol.com/rss/latestnews.xml",
    "Mint": "https://www.livemint.com/rss/markets",
    "Business Standard": "https://www.business-standard.com/rss/markets-106.rss",
    "NDTV Profit": "https://feeds.feedburner.com/ndtvprofit-latest",
    "Hindu BusinessLine": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    "Moneycontrol Buzzing Stocks": "https://www.moneycontrol.com/rss/buzzingstocks.xml",
    "ET Stocks News": "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms",
    # Regulators and central banks (market-wide context)
    "RBI Press Releases": "https://rbi.org.in/pressreleases_rss.xml",
    "RBI Notifications": "https://rbi.org.in/notifications_rss.xml",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    "European Central Bank": "https://www.ecb.europa.eu/rss/press.html",
}
# Official NSE filing feeds: hundreds of items a day, so they are used to match news to single shares (Today's
# shares agent) and are kept out of the market headline panel. Checked 2026-11-16; SEBI's feed was empty and BSE's
# corporate-action feed has no publish dates (the same actions are in NSE's feed), so neither is used.
FILING_FEEDS = {
    "NSE Announcements": "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml",
    "NSE Corporate Actions": "https://nsearchives.nseindia.com/content/RSS/Corporate_action.xml",
    "NSE Board Meetings": "https://nsearchives.nseindia.com/content/RSS/Board_Meetings.xml",
}
_INDIA_MACRO = re.compile(r"\b(india|indian|nifty|sensex|rbi|reserve bank|rupee|inr|sebi|nse|bse|fii|dii|gift nifty|crude|brent|"
                          r"fed|fomc|us yields?|treasury|dollar index|opec)\b", re.I)
_market_cache: dict = {}


def livesquawk_latest(timeout: int = 15) -> list[dict]:
    """Public 'Newsfeed highlights' from LiveSquawk (personal, non-commercial use per its terms; source credited)."""
    import html as _html
    try:
        page = requests.get(LIVESQUAWK_URL, headers=_UA, timeout=timeout).text
    except Exception as e:
        log.info("LiveSquawk fetch failed: %s", e)
        return []
    out = []
    for block in re.split(r"<div class='latest__news__each ", page)[1:]:
        t = re.search(r"latest_news_each_title'>(.*?)</div>", block, re.S)
        tm = re.search(r"data-item-time='(\d+)'", block)
        if not t or not tm:
            continue
        body = re.search(r"latest_news__each__body'>(.*?)</div>", block, re.S)
        details = _html.unescape(re.sub(r"<[^>]+>", " ", body.group(1))) if body else ""
        out.append({"title": _html.unescape(re.sub(r"<[^>]+>", "", t.group(1))).strip()[:300],
                    "details": re.sub(r"\s+", " ", details).strip()[:600], "url": LIVESQUAWK_URL,
                    "published_ist": datetime.fromtimestamp(int(tm.group(1)), IST).isoformat(),
                    "source": "LiveSquawk", "trusted_source": True,
                    "retrieved_via": "livesquawk.com public newsfeed (personal, non-commercial use; © Global News Services)"})
    return out


def _rss(name: str, url: str, timeout: int = 12) -> list[dict]:
    import feedparser
    try:
        f = feedparser.parse(requests.get(url, headers=_UA, timeout=timeout).content)
    except Exception as e:
        log.info("feed %s failed: %s", name, e)
        return []
    out = []
    for e in f.entries:
        raw = getattr(e, "published", "") or getattr(e, "updated", "")
        try:
            pub = parsedate_to_datetime(raw).astimezone(IST)
        except Exception:
            try:                                     # NSE feeds: "16-Nov-2026 16:11:47", in IST
                pub = datetime.strptime(raw.strip(), "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
            except Exception:
                continue
        details = re.sub(r"<[^>]+>|\s+", " ", str(getattr(e, "summary", ""))).strip()[:400]
        title = str(getattr(e, "title", "")).strip()[:300]
        out.append({"title": title, "details": details if details and details != title else "",
                    "url": safe_url(getattr(e, "link", "")), "published_ist": pub.isoformat(), "source": name,
                    "trusted_source": True, "retrieved_via": "publisher RSS feed"})
    return out


def market_news(hours: int = 12, india_relevant_only: bool = False, max_items: int = 60, filings: bool = False) -> dict:
    """Market-wide headlines: LiveSquawk (global macro) + Indian business publishers' market feeds. Cached 5 min.
    filings=True also adds the NSE filing feeds (for matching news to single shares, not for display)."""
    key = (hours, india_relevant_only, max_items, filings)
    hit = _market_cache.get(key)
    if hit and (datetime.now(IST) - hit[0]).total_seconds() < 300:
        return hit[1]
    from concurrent.futures import ThreadPoolExecutor
    feeds = {**MARKET_FEEDS, **(FILING_FEEDS if filings else {})}
    jobs = {"LiveSquawk": livesquawk_latest, **{n: (lambda n=n, u=u: _rss(n, u)) for n, u in feeds.items()}}
    with ThreadPoolExecutor(max_workers=12) as ex:
        res = {n: ex.submit(fn) for n, fn in jobs.items()}
        got = {n: f.result() for n, f in res.items()}
    cutoff = datetime.now(IST) - timedelta(hours=hours)
    items, seen = [], set()
    for n, lst in got.items():
        for it in lst:
            if datetime.fromisoformat(it["published_ist"]) < cutoff:
                continue
            k = re.sub(r"[^a-z0-9]", "", it["title"].lower())[:90]
            if k in seen:
                continue
            seen.add(k)
            it["india_relevant"] = n != "LiveSquawk" or bool(_INDIA_MACRO.search(it["title"] + " " + it.get("details", "")))
            items.append(it)
    if india_relevant_only:
        items = [i for i in items if i["india_relevant"]]
    items.sort(key=lambda x: x["published_ist"], reverse=True)
    items = annotate(items[:max_items])
    out = {"items": items, "hours": hours, "retrieved_at_ist": datetime.now(IST).isoformat(),
           "sources": {n: len(v) for n, v in got.items()},
           "note": "LiveSquawk content is shown for personal, non-commercial use as permitted by its terms; "
                   "headlines are context, not trade signals or model inputs."}
    _market_cache[key] = (datetime.now(IST), out)
    return out


def gather_news(name: str, symbol: str, days: int = 3, before: datetime | None = None) -> dict:
    """All evidence for one stock: official NSE filings + publisher headlines. Cached for 10 minutes."""
    key = (symbol, days, before.isoformat() if before else None)
    hit = _cache.get(key)
    if hit and (datetime.now(IST) - hit[0]).total_seconds() < 600:
        return hit[1]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(nse_announcements, symbol, before, max(days, 7))
        fn = ex.submit(news_for_stock, name, symbol, before, days * 24)
        ann, arts = annotate(fa.result()), annotate(fn.result())
    # LiveSquawk headlines that name this company (rare: its feed is mostly global macro).
    terms = _match_terms(name, symbol)
    ls = [i for i in livesquawk_latest() if _relevant(i["title"] + " " + i.get("details", ""), terms)
          and (before is None or datetime.fromisoformat(i["published_ist"]) <= before)]
    arts = annotate(sorted(arts + ls, key=lambda x: x["published_ist"], reverse=True)) if ls else arts
    res = {"symbol": symbol, "announcements": ann, "articles": arts, "days": days,
           "sources_checked": ["NSE corporate announcements (official)"] + list(TRUSTED_SOURCES.values())
                              + ["LiveSquawk latest news", "other outlets via Google News"],
           "not_available": NOT_AVAILABLE, "retrieved_at_ist": datetime.now(IST).isoformat(),
           "note": "Headlines are evidence to verify, not proof of cause, and are not model inputs."}
    _cache[key] = (datetime.now(IST), res)
    return res


def _numbers(text: str) -> set[float]:
    return {round(float(x), 1) for x in re.findall(r"-?\d+(?:\.\d+)?", text or "")}


def gemini_generate(prompt: str, facts: dict | list) -> dict:
    """Call Gemini if configured. Returns {status, text, warnings}. Never raises; never returns the key."""
    if not settings.gemini_configured:
        return {"status": "not_configured", "text": None, "warnings": ["Gemini not configured; rule-based text used."]}
    try:
        from google import genai
        client = genai.Client(api_key=gemini_key())
        resp = client.models.generate_content(model=settings.gemini_model, contents=prompt)
        text = (resp.text or "").strip()
    except Exception as e:
        msg = redact(str(e))[:240]
        status = "quota_or_rate_limited" if re.search(r"429|quota|RESOURCE_EXHAUSTED", msg, re.I) else "error"
        return {"status": status, "text": None, "warnings": [f"Gemini unavailable ({status}): {msg}"]}
    if not text:
        return {"status": "empty", "text": None, "warnings": ["Gemini returned no text."]}
    supplied = _numbers(json.dumps(facts, default=str))
    unknown = [n for n in _numbers(text) if abs(n) >= 1 and n not in supplied and n not in {2025.0, 2026.0, 2027.0}]
    warnings = []
    if unknown:
        warnings.append(f"Response contains figures not present in supplied data ({unknown[:5]}); treat with caution.")
    return {"status": "ok", "text": text[:4000], "warnings": warnings, "model": settings.gemini_model}


PROMPT_RULES = (
    "You are an evidence-grounded market research explainer, not an investment adviser. Use ONLY the JSON supplied. "
    "Never invent prices, news, dates, probabilities or causes. Do not state any number that is not in the JSON. "
    "Say 'catalyst not confirmed' unless a supplied headline clearly establishes it. Separate observed facts from "
    "hypotheses. Mention data limitations and that this is not a buy/sell instruction. Plain text, under 180 words.\n")


def explain_forecast(row: dict) -> dict:
    facts = {k: row.get(k) for k in ["symbol", "name", "target_session", "forecast_timestamp_ist", "previous_close",
                                       "expected_return_pct", "prob_positive", "interval_low_pct", "interval_high_pct",
                                       "data_confidence", "model_status", "main_factors", "risk_warning"]}
    facts["headlines"] = row.get("catalysts") or []
    facts["nse_announcements"] = row.get("announcements") or []
    res = gemini_generate(PROMPT_RULES + "FORECAST_JSON=" + json.dumps(facts, ensure_ascii=False, default=str), facts)
    if res["text"] is None:
        res["text"] = rule_summary(row)
        res["source"] = "rule_based_fallback"
    else:
        res["source"] = "gemini"
    return res


def rule_summary(row: dict) -> str:
    f = row.get("main_factors") or {}
    sup = ", ".join(x["label"] for x in f.get("supporting", [])[:3]) or "none"
    opp = ", ".join(x["label"] for x in f.get("opposing", [])[:3]) or "none"
    n = len(row.get("catalysts") or []) + len(row.get("announcements") or [])
    return (f"Model estimate for {row.get('symbol')} on {row.get('target_session')}: expected "
            f"{row.get('expected_return_pct')}% vs previous close (90% interval {row.get('interval_low_pct')}% to "
            f"{row.get('interval_high_pct')}%), calibrated P(positive close) {row.get('prob_positive')}. "
            f"Factors supporting: {sup}. Factors against: {opp}. "
            f"{n} recent headline(s) retrieved; catalyst not confirmed. Model status: {row.get('model_status')}. "
            "Not a buy/sell instruction.")


def morning_summary(report: dict) -> dict:
    top = [{k: r.get(k) for k in ["rank", "symbol", "expected_return_pct", "prob_positive", "interval_low_pct",
                                   "interval_high_pct", "data_confidence"]} for r in report.get("rows", [])[:10]]
    facts = {"target_session": report.get("target_session"), "mode": report.get("mode"),
             "model_status": report.get("model", {}).get("status"), "top": top, "warnings": report.get("warnings", [])}
    res = gemini_generate(PROMPT_RULES + "Write a short morning summary of this model output.\nREPORT_JSON=" +
                          json.dumps(facts, default=str), facts)
    if res["text"] is None:
        res["text"] = (f"{len(report.get('rows', []))} stocks ranked for {report.get('target_session')} "
                       f"({report.get('mode')}). Model status: {facts['model_status']}. See warnings.")
        res["source"] = "rule_based_fallback"
    else:
        res["source"] = "gemini"
    return res

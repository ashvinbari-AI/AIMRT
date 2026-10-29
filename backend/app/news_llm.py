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

log = logging.getLogger("imi.news")


def news_for_stock(name: str, symbol: str, before: datetime | None = None, max_age_hours: int = 72,
                   max_items: int = 5, timeout: int = 10) -> list[dict]:
    import feedparser
    before = before or datetime.now(IST)
    clean = re.sub(r"\b(Limited|Ltd\.?)\b", "", name or symbol).strip()
    q = requests.utils.quote(f'"{clean}" OR "{symbol}" NSE stock')
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        feed = feedparser.parse(r.content)
    except Exception as e:
        log.info("news fetch failed for %s: %s", symbol, e)
        return []
    out = []
    for e in feed.entries:
        try:
            pub = parsedate_to_datetime(getattr(e, "published", "")).astimezone(IST)
        except Exception:
            continue
        if pub > before or pub < before - timedelta(hours=max_age_hours):
            continue
        src = getattr(e, "source", None)
        out.append({"title": str(getattr(e, "title", ""))[:300], "url": str(getattr(e, "link", "")),
                    "published_ist": pub.isoformat(), "source": str(getattr(src, "title", "")) if src else "",
                    "retrieved_via": "Google News RSS (aggregator; verify on the original publisher / NSE filings)"})
    out.sort(key=lambda x: x["published_ist"], reverse=True)
    return out[:max_items]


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
    n = len(row.get("catalysts") or [])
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

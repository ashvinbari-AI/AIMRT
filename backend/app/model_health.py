"""Is the model still working as well live as it did in its backtest?

Reads the graded reports (data/reports/accuracy_history.csv, written by accuracy.py) and compares the last 20
final trading days per mode with simple floors. Result goes to data/reports/model_health.json and the dashboard.

  ok            enough live days and nothing below the floors
  warning       live results have drifted: the evening job then runs a full retrain (new walk-forward test)
  insufficient  fewer than MIN_DAYS graded days - too early to judge
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from .accuracy import HISTORY
from .config import IST, settings

FILE = settings.reports_dir / "model_health.json"
WINDOW, MIN_DAYS = 20, 10
FLOORS = {"ranking_ic": 0.0, "market_call_right": 0.40}   # mean ranking score must stay positive; market call >= 40%


def check(mode: str) -> dict:
    if not HISTORY.exists():
        return {"status": "insufficient", "days": 0, "message": "No graded reports yet."}
    H = pd.read_csv(HISTORY)
    H = H[(H["mode"] == mode) & (H["final"] == True)]  # noqa: E712
    H = H.sort_values("target_session").drop_duplicates("target_session", keep="last").tail(WINDOW)
    out = {"days": int(len(H))}
    for col in ("ranking_ic", "market_call_right", "top10_vs_avg_pct", "hit_rate"):
        if col in H and H[col].notna().any():
            out[col] = float(H[col].astype(float).mean())
    if len(H) < MIN_DAYS:
        out.update(status="insufficient", message=f"Only {len(H)} graded days; the health check starts after {MIN_DAYS}.")
        return out
    problems = []
    if out.get("ranking_ic", 1) <= FLOORS["ranking_ic"]:
        problems.append(f"share ranking has not worked over the last {len(H)} days (average score {out['ranking_ic']:+.3f})")
    if out.get("market_call_right", 1) < FLOORS["market_call_right"]:
        problems.append(f"market direction was right on only {out['market_call_right']:.0%} of the last {len(H)} days")
    out["status"] = "warning" if problems else "ok"
    out["message"] = ("Live results are worse than the backtest: " + "; ".join(problems) +
                      ". The model is being fully retrained and re-tested. Be extra careful."
                      if problems else f"Live results over the last {len(H)} days are in line with the backtest.")
    return out


def check_all() -> dict:
    res = {m: check(m) for m in ("preopen", "postopen")}
    prev = _read()
    prev.update({"checked_at_ist": datetime.now(IST).isoformat(timespec="minutes"), "modes": res})
    FILE.write_text(json.dumps(prev, indent=2, default=str), encoding="utf-8")
    return res


def record_learning(summary: dict) -> None:
    d = _read()
    log = d.get("learning_log", [])
    log.append({"at_ist": datetime.now(IST).isoformat(timespec="minutes"), "action": summary.get("learn"),
                "graded": summary.get("graded"), "health": summary.get("health")})
    d["learning_log"] = log[-60:]
    FILE.write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")


def _read() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}

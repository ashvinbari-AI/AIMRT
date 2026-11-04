"""In-process daily scheduler for Docker / always-on use (Windows Task Scheduler is the alternative).

Enabled with ENABLE_SCHEDULER=true. On NSE trading days (IST):
  08:30-09:00  prepare: holidays, universe (weekly), daily candles, outcomes; retrain if model is stale
  09:00-15:30  pre-open report (a late run is labelled as generated after the open)
  09:20-15:30  post-open update
  19:00-23:30  evening learning: grade today's reports, health check, refit on today's data (full retrain on drift)
Each job runs at most once per day; state survives restarts (data/logs/scheduler_state.json).
With AUTO_BOOTSTRAP=true a fresh data folder is initialised first (symbol list, history, models).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time as _time
from datetime import datetime, time

from . import market_calendar as cal, pipeline, universe
from .config import IST, ROOT, settings

log = logging.getLogger("imi.scheduler")
STATE = settings.logs_dir / "scheduler_state.json"
JOBS = [("prepare", time(8, 30), time(9, 0)), ("preopen", time(9, 0), time(15, 30)), ("postopen", time(9, 20), time(15, 30)),
        ("evening", time(19, 0), time(23, 30))]  # after NSE publishes the day's bhavcopies
_lock = threading.Lock()  # bootstrap and scheduled jobs never overlap
_started = False


def _on(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _mark(key: str, result: str) -> None:
    s = _state()
    s[key] = {"at_ist": datetime.now(IST).isoformat(), "result": result}
    s = dict(sorted(s.items())[-60:])
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def _model_stale() -> bool:
    return any(pipeline.model_stale(m) for m in ("preopen", "postopen"))


def needs_bootstrap() -> bool:
    return not universe.LIQUID.exists() or _model_stale()


def bootstrap(progress=None) -> dict:
    """First-run initialisation: NSE symbol list + liquid universe, 5y history, models (~30 min)."""
    with _lock:
        say = progress or (lambda m: log.info(m))
        if not universe.LIQUID.exists():
            say("bootstrap: syncing NSE symbol list and liquid universe")
            subprocess.run([sys.executable, str(ROOT / "backend" / "sync_universe.py"), "--liquid"], check=True)
        say("bootstrap: downloading history and holidays")
        pipeline.prepare()
        if _model_stale():
            say("bootstrap: training models (walk-forward + holdout)")
            pipeline.train(progress=say)
        return {"status": "done"}


def run_job(name: str) -> str:
    with _lock:
        if name == "prepare":
            pipeline.prepare()
            if _model_stale():
                pipeline.train()
            return "ok"
        if name == "evening":
            res = pipeline.evening_learn()
            return str(res.get("learn", "graded only"))
        rep = pipeline.generate_report(name, scheduled=True)
        return rep.get("status", "unknown")


def _loop() -> None:
    log.info("scheduler started (IST trading days: %s)", ", ".join(f"{n}@{t:%H:%M}" for n, t, _ in JOBS))
    while True:
        try:
            now = datetime.now(IST)
            if cal.is_trading_day(now.date()):
                for name, start, end in JOBS:
                    key = f"{now.date()}_{name}"
                    if start <= now.time() < end and key not in _state():
                        pipeline.write_status("scheduler_job_start", job=name)
                        try:
                            res = run_job(name)
                        except Exception as e:  # keep the loop alive; status is recorded
                            log.exception("scheduled %s failed", name)
                            res = f"failed: {str(e)[:200]}"
                        _mark(key, res)
                        pipeline.write_status("scheduler_job_done", job=name, result=res)
        except Exception:
            log.exception("scheduler loop error")
        _time.sleep(20)


def start_if_enabled() -> None:
    global _started
    if _started:
        return
    _started = True
    if _on("AUTO_BOOTSTRAP") and needs_bootstrap():
        pipeline.start_job("bootstrap", bootstrap)
    if _on("ENABLE_SCHEDULER"):
        threading.Thread(target=_loop, name="imi-scheduler", daemon=True).start()


def status() -> dict:
    return {"enabled": _on("ENABLE_SCHEDULER"), "auto_bootstrap": _on("AUTO_BOOTSTRAP"),
            "jobs": [{"job": n, "window_ist": f"{s:%H:%M}-{e:%H:%M}"} for n, s, e in JOBS], "recent_runs": _state()}

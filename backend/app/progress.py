"""Progress of long-running work (backtests, training, evening learning) for the dashboard header.

Command-line runs and background jobs call `report(task, message)`; the dashboard polls /api/progress.
Stored in data/logs/progress.json so it works across processes (a CLI run and the API server).
"""
from __future__ import annotations

import json
from datetime import datetime

from .config import IST, settings

FILE = settings.logs_dir / "progress.json"


def report(task: str, message: str, done: bool = False) -> None:
    """Record the latest step of `task`. Never raises: progress display must not break the work itself."""
    try:
        FILE.write_text(json.dumps({"task": task, "message": message[:300], "done": done,
                                    "updated_at_ist": datetime.now(IST).isoformat(timespec="seconds")}), encoding="utf-8")
    except Exception:
        pass


def printer(task: str):
    """A progress callback that prints (for the terminal) and records (for the dashboard)."""
    def say(message: str) -> None:
        print(message, flush=True)
        report(task, message)
    return say


def current() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}

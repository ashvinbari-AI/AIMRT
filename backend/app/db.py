"""Local SQLite storage for forecasts, outcomes, model metadata, provider logs and paper trades."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,                 -- preopen | postopen
    target_session TEXT NOT NULL,       -- YYYY-MM-DD trading date being forecast
    generated_at_ist TEXT NOT NULL,
    status TEXT NOT NULL,               -- ok | partial | failed | market_closed
    model_version TEXT,
    model_status TEXT,
    n_universe INTEGER, n_analyzed INTEGER, n_skipped INTEGER, n_excluded INTEGER,
    retrospective INTEGER DEFAULT 0,
    json_path TEXT, csv_path TEXT,
    warnings TEXT
);
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id TEXT NOT NULL REFERENCES reports(id),
    rank INTEGER,
    symbol TEXT NOT NULL, yahoo_symbol TEXT NOT NULL, name TEXT,
    mode TEXT NOT NULL, target_session TEXT NOT NULL, forecast_ts_ist TEXT NOT NULL,
    previous_close REAL, previous_close_date TEXT,
    latest_price REAL, latest_price_ts_ist TEXT,
    expected_return_pct REAL, expected_close REAL, prob_positive REAL,
    interval_low_pct REAL, interval_high_pct REAL,
    data_confidence TEXT, model_version TEXT, model_status TEXT,
    payload TEXT,                        -- full JSON row
    actual_close REAL, actual_return_pct REAL, outcome_updated_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_forecasts_symbol ON forecasts(yahoo_symbol, target_session);
CREATE INDEX IF NOT EXISTS ix_forecasts_report ON forecasts(report_id);
CREATE TABLE IF NOT EXISTS model_runs (
    version TEXT PRIMARY KEY,
    horizon TEXT NOT NULL,              -- preopen | postopen | overnight
    model_type TEXT NOT NULL,
    trained_at_ist TEXT NOT NULL,
    train_start TEXT, train_end TEXT, n_rows INTEGER,
    features TEXT, metrics TEXT, status TEXT, artifact_path TEXT,
    is_active INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS provider_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT, operation TEXT, started_at_ist TEXT, finished_at_ist TEXT,
    ok INTEGER, n_requested INTEGER, n_returned INTEGER,
    latest_observation TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS observations_meta (
    yahoo_symbol TEXT NOT NULL, interval TEXT NOT NULL,
    source TEXT, timezone TEXT, first_observation TEXT, last_observation TEXT,
    retrieved_at_ist TEXT, n_rows INTEGER, quality TEXT,
    PRIMARY KEY (yahoo_symbol, interval)
);
CREATE TABLE IF NOT EXISTS paper_trades (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL, symbol TEXT, side TEXT DEFAULT 'BUY',
    entry_price REAL NOT NULL, stop_loss REAL NOT NULL, target_price REAL,
    quantity INTEGER NOT NULL,
    planned_risk_inr REAL, planned_loss_including_costs_inr REAL,
    entry_time_ist TEXT, status TEXT NOT NULL,
    exit_price REAL, exit_time_ist TEXT,
    gross_pnl_inr REAL, estimated_costs_inr REAL, net_pnl_inr REAL,
    forecast_id INTEGER, model_version TEXT, data_source TEXT, data_timestamp TEXT,
    notes TEXT, exit_notes TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT, status TEXT, started_at_ist TEXT, finished_at_ist TEXT,
    message TEXT, result_path TEXT
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    p = path or settings.db_path
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    # WAL by default; DELETE inside Docker, where Windows bind mounts handle WAL's shared memory poorly.
    mode = "DELETE" if os.getenv("SQLITE_JOURNAL_MODE", "WAL").upper() == "DELETE" else "WAL"
    con.execute(f"PRAGMA journal_mode={mode}")
    con.execute("PRAGMA foreign_keys=ON")
    return con


@contextmanager
def session(path: Path | None = None):
    con = connect(path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(path: Path | None = None) -> None:
    with session(path) as con:
        con.executescript(SCHEMA)


def rows(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with session() as con:
        return [dict(r) for r in con.execute(sql, tuple(params)).fetchall()]


def one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    r = rows(sql, params)
    return r[0] if r else None


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    with session() as con:
        cur = con.execute(sql, tuple(params))
        return cur.lastrowid


def insert(table: str, record: dict, replace: bool = False) -> int:
    rec = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in record.items()}
    cols = ",".join(rec)
    q = ",".join("?" for _ in rec)
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    return execute(f"{verb} INTO {table} ({cols}) VALUES ({q})", rec.values())


init_db()

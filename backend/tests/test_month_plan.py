"""1-Month Plan backtest rules, per-share hold history, and the System page improvement endpoint."""
import json

import numpy as np
import pandas as pd

from app import month_plan as mp
from app.target_stop import outcomes, summary


def _bars(o, h, l, c):
    return {"o": np.array(o, float), "h": np.array(h, float), "l": np.array(l, float), "c": np.array(c, float)}


def test_trade_exits_stop_target_time_and_gaps(monkeypatch):
    monkeypatch.setattr(mp, "H", 3)
    monkeypatch.setattr(mp, "STOP", 0.05)
    flat = [100, 100, 100, 100]
    # day 2 touches the target only
    r, how, d = mp.trade(_bars(flat, [100, 101, 111, 100], [100, 99, 99, 99], [100, 100, 108, 105]), 0, 0.10)
    assert (how, d) == ("target", 2) and abs(r - 0.10) < 1e-9
    # same day touches both: the worse case (stop) is assumed
    r, how, _ = mp.trade(_bars(flat, [100, 112, 100, 100], [100, 94, 100, 100], [100, 100, 100, 100]), 0, 0.10)
    assert how == "stop" and abs(r + 0.05) < 1e-9
    # opens below the stop: exit at the open, not at the stop price
    r, how, _ = mp.trade(_bars([100, 90, 90, 90], [100, 91, 91, 91], [100, 89, 89, 89], [100, 90, 90, 90]), 0, 0.10)
    assert how == "stop" and abs(r + 0.10) < 1e-9
    # nothing touched: sell at the close H sessions later
    r, how, d = mp.trade(_bars(flat, [100, 101, 101, 101], [100, 99, 99, 99], [100, 100, 100, 102]), 0, 0.10)
    assert (how, d) == ("time", 3) and abs(r - 0.02) < 1e-9


def test_features_use_only_past_prices():
    idx = pd.bdate_range("2020-01-01", periods=400)
    c = pd.Series(np.linspace(100, 200, 400), index=idx)
    a = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c})
    X = mp.features({"A": a})
    X2 = mp.features({"A": a.assign(Close=a["Close"].where(a.index <= idx[300], 1.0))})   # change the future only
    d = idx[300]
    pd.testing.assert_series_equal(X.xs(d, level="date").iloc[0], X2.xs(d, level="date").iloc[0])


def test_summarize_counts_wins_and_beats_nifty():
    T = pd.DataFrame({"offset": [0, 0, 0, 0], "date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-02-01"] * 2),
                      "ticker": list("ABAB"), "ret": [0.10, -0.02, 0.01, 0.03], "exit": ["time"] * 4, "days": [20] * 4,
                      "nifty": [0.0, 0.0, 0.05, 0.05]})
    s = mp.summarize(T)
    assert s["win_rate"] == 0.75 and abs(s["avg_month_pct"] - 3.0) < 1e-9 and s["months_beat_nifty"] == 0.5


def test_hold_history_is_after_costs():
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = pd.Series(100 * 1.002 ** np.arange(300), index=idx)          # +0.2%/day: every 20-day hold gains ~4%
    raw = pd.DataFrame({"Open": up, "High": up, "Low": up, "Close": up, "Adj Close": up, "Volume": 1e6})
    s = summary(outcomes(raw))
    assert s["hold_win_rate"] == 1.0 and 3.0 < s["hold_avg_pct"] < 4.0 and s["from"] == "2020-01-01"


def test_improvement_endpoint_lists_lessons_and_models(tmp_data):
    from fastapi.testclient import TestClient
    from app.config import settings
    from app.main import app
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "user_lessons.json").write_text(
        json.dumps([{"date": "2026-11-04", "you_said": "x", "what_changed": "y"}]), encoding="utf-8")
    r = TestClient(app).get("/api/system/improvement")
    assert r.status_code == 200
    j = r.json()
    assert j["lessons"][0]["you_said"] == "x" and isinstance(j["models"], list)

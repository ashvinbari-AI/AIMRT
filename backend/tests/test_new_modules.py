"""Unit tests for the scorecard, swing simulation, grading diagnosis, health check, backtest view, hold-ideas helpers,
progress file, and the security fixes (link filtering, Excel formula injection, phone-mode key, input validation)."""
import io
import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config import settings


def _preds(days=60, n=40, skill=1.0, seed=3):
    """Synthetic walk-forward predictions: ret = skill * pred + noise."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2026-01-01", periods=days), [f"S{i:02d}.NS" for i in range(n)]],
                                     names=["date", "ticker"])
    pred = rng.normal(0, 0.01, len(idx))
    ret = skill * pred + rng.normal(0, 0.01, len(idx))
    return pd.DataFrame({"pred": pred, "prob": 0.5 + pred, "y": ret, "ret": ret, "pred_ret": pred,
                         "base_rate": 0.5, "base_mean": 0.0}, index=idx)


# ----------------------------------------------------------------------------- evaluation / swing
def test_scorecard_separates_skill_from_noise():
    from app.evaluation import scorecard
    good, noise = scorecard(_preds(skill=1.0)), scorecard(_preds(skill=0.0))
    assert good["rank_ic"] > 0.5 and good["top10_vs_universe_pct"] > 0 and good["bottom10_vs_universe_pct"] < 0
    assert abs(noise["rank_ic"]) < 0.05
    assert 0 <= good["hit_rate"] <= 1 and good["sessions"] == 60


def test_walk_forward_embargo_keeps_training_away_from_test(synthetic, monkeypatch):
    """With embargo=E, every model is trained only on sessions at least E sessions before its test block."""
    from app import evaluation
    from app.features import FEATURE_SETS, build_features
    panel, market = synthetic
    X = build_features(panel, market, mode="preopen")
    seen = []
    real_fit = evaluation.fit_model

    def spy(tr, *a, **k):
        seen.append(tr.index.get_level_values("date").max())
        return real_fit(tr, *a, **k)
    monkeypatch.setattr(evaluation, "fit_model", spy)
    _, P = evaluation.walk_forward_test(X, FEATURE_SETS["preopen"], mode="preopen", model_type="linear",
                                        test_days=120, step=60, embargo=10, log=lambda m: None)
    dates = np.array(sorted(evaluation.valid_rows(X, "preopen").index.get_level_values("date").unique()))
    starts = sorted(P.index.get_level_values("date").unique())[::60]
    for last_train, start in zip(seen, starts):
        assert np.searchsorted(dates, start) - np.searchsorted(dates, last_train) > 10


def test_swing_simulation_rewards_skill_and_counts_non_overlapping_holds():
    from app.swing import simulate
    good, noise = simulate(_preds(skill=3.0), H=5, k=5), simulate(_preds(skill=0.0), H=5, k=5)
    assert good["periods_per_run"] == 12                          # 60 sessions / 5-session holds
    assert good["avg_per_hold_pct"] > noise["avg_per_hold_pct"]
    assert good["round_trip_cost_pct"] > 0.3                      # delivery costs are charged


# ----------------------------------------------------------------------------- grading, health, backtest view
def test_diagnose_splits_market_call_and_ranking():
    from app.accuracy import diagnose
    R = pd.DataFrame({"market_expected_pct": -0.5, "expected_relative_pct": np.linspace(-1, 1, 30),
                      "actual_return_pct": np.linspace(-1, 1, 30) + 0.8, "actual_close": 100.0, "opening_price": 99.0})
    out = diagnose(R, "preopen", {"open": 100, "close": 101, "prev_close": 100}, R.sort_values("expected_relative_pct").iloc[::-1])
    assert out["market_call_right"] is False and out["ranking_ic"] > 0.9
    assert "Market call WRONG" in out["verdict"] and "Share ranking WORKED" in out["verdict"]
    assert "market direction was wrong, not the share picks" in out["verdict"]


def _history(rows):
    from app.accuracy import HISTORY
    pd.DataFrame(rows).to_csv(HISTORY, index=False)


def test_model_health_states():
    from app import model_health
    day = lambda i: f"2026-09-{i + 1:02d}"  # noqa: E731
    _history([{"target_session": day(i), "mode": "preopen", "final": True, "ranking_ic": 0.05, "market_call_right": True,
               "hit_rate": 0.55} for i in range(5)])
    assert model_health.check("preopen")["status"] == "insufficient"
    _history([{"target_session": day(i), "mode": "preopen", "final": True, "ranking_ic": 0.05, "market_call_right": i % 2 == 0,
               "hit_rate": 0.55} for i in range(12)])
    assert model_health.check("preopen")["status"] == "ok"
    _history([{"target_session": day(i), "mode": "preopen", "final": True, "ranking_ic": -0.04, "market_call_right": True,
               "hit_rate": 0.5} for i in range(12)])
    h = model_health.check("preopen")
    assert h["status"] == "warning" and "ranking has not worked" in h["message"]


def test_backtest_view_daily_and_day_detail():
    from app import backtest_view
    P = _preds(days=10, n=20).reset_index()
    P.to_csv(backtest_view.pred_file("preopen"), index=False, compression="gzip")
    d = backtest_view.daily("preopen")
    assert d["status"] == "ok" and len(d["days"]) == 10
    first = d["days"][0]
    assert first["predicted_up"] + first["predicted_down"] == first["shares"] == 20
    assert 0 <= first["right_pct"] <= 100 and d["summary"]["days"] == 10
    det = backtest_view.day_detail("preopen", first["date"])
    assert len(det["rows"]) == 20 and det["rows"][0]["rank"] == 1 and {"predicted", "actual", "right"} <= set(det["rows"][0])


# ----------------------------------------------------------------------------- hold ideas helpers
def test_plain_reasons_are_readable():
    from app.swing_model import plain_reason
    assert plain_reason({"feature": "r_f_rsi14", "label": "x", "value": 0.3}) == "RSI (how much it rose recently): higher than most shares"
    assert plain_reason({"feature": "fo_long_buildup", "label": "x", "value": 1.0}).startswith("F&O: long build-up")
    assert plain_reason({"feature": "s_sec_rank_r5", "label": "x", "value": 0.2}).endswith("among the weakest sectors")
    assert plain_reason({"feature": "unknown_feature", "label": "fallback label", "value": 1}) == "fallback label"


def test_win_rate_by_rank_orders_buckets():
    from app.swing_model import win_rate_by_rank
    b = win_rate_by_rank(_preds(days=40, n=200, skill=3.0))
    assert [x["bucket"] for x in b] == ["top 1%", "top 1-5%", "top 5-10%", "top 10-20%", "the rest"]
    assert b[0]["avg_pct"] > b[-1]["avg_pct"] and sum(x["forecasts"] for x in b) == 40 * 200


def test_progress_round_trip():
    from app import progress
    progress.report("Backtest x", "fold 2")
    assert progress.current()["message"] == "fold 2" and progress.current()["done"] is False
    progress.report("Backtest x", "finished", done=True)
    assert progress.current()["done"] is True


# ----------------------------------------------------------------------------- security
def test_only_http_links_from_news_feeds():
    from app.news_llm import safe_url
    assert safe_url("https://economictimes.com/x") == "https://economictimes.com/x"
    assert safe_url("javascript:alert(1)") == "" and safe_url(" data:text/html,hi") == "" and safe_url(None) == ""


def test_excel_cells_cannot_run_formulas():
    from app.main import _excel_safe
    df = pd.DataFrame({"t": ["=HYPERLINK(\"http://x\")", "+1", "@SUM(A1)", "normal", "-3 news"], "n": [-1.5, 2, 3, 4, 5]})
    out = _excel_safe(df)
    assert out["t"].tolist() == ["'=HYPERLINK(\"http://x\")", "'+1", "'@SUM(A1)", "normal", "'-3 news"]
    assert out["n"].tolist() == [-1.5, 2, 3, 4, 5]                 # numbers untouched


def test_excel_export_has_four_safe_sheets():
    import openpyxl
    from app.main import app
    rows = [{"rank": i + 1, "symbol": f"S{i}", "name": "=cmd|' /C calc'!A0" if i == 0 else f"Co {i}", "yahoo_symbol": f"S{i}.NS",
             "previous_close": 100.0, "expected_close": 101.0, "expected_return_pct": 1.0 if i % 2 else -1.0,
             "expected_close_low": 95.0, "expected_close_high": 105.0, "prob_positive": 0.5, "data_confidence": "high",
             "main_factors_text": "", "catalyst_summary": ""} for i in range(6)]
    rep = {"target_session": "2026-11-02", "mode": "preopen", "generated_at_ist": "2026-11-01T09:00:00+05:30",
           "model": {"status": "forecast_skill_not_tradeable"}, "rows": rows}
    (settings.reports_dir / "latest_morning_gainer_report.json").write_text(json.dumps(rep), encoding="utf-8")
    r = TestClient(app).get("/api/export/excel")
    assert r.status_code == 200 and "spreadsheetml" in r.headers["content-type"]
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    assert wb.sheetnames == ["Gain", "Down", "Hold ideas (20 days)", "Read me"]
    names = [c.value for c in wb["Down"]["C"]][1:]
    assert all(not str(v).startswith("=") for v in names) and any(str(v).startswith("'=") for v in names)


def test_invalid_day_is_rejected_not_crashing():
    from app.main import app
    assert TestClient(app).get("/api/backtest/day/../../etc").status_code in (400, 404)
    assert TestClient(app).get("/api/backtest/day/2026-13").status_code == 400


def test_phone_mode_key_required_for_other_devices(monkeypatch):
    from app.main import app
    monkeypatch.setenv("IMI_LAN_TOKEN", "s3cret-key")
    phone = TestClient(app, client=("192.168.1.20", 50000))
    assert phone.get("/api/health").status_code == 401
    assert phone.post("/api/model/learn", json={}).status_code == 401
    assert phone.get("/api/health", headers={"X-IMI-Token": "s3cret-key"}).status_code == 200
    assert phone.get("/api/health?token=s3cret-key").status_code == 200
    assert phone.get("/api/health", headers={"X-IMI-Token": "wrong"}).status_code == 401
    assert TestClient(app, client=("127.0.0.1", 50000)).get("/api/health").status_code == 200   # this PC never needs it
    monkeypatch.delenv("IMI_LAN_TOKEN")
    assert phone.get("/api/health").status_code == 200                                         # normal mode: no key


def test_symbols_are_validated():
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/news/..%2F..%2Fwindows").status_code in (400, 404)
    assert c.get("/api/stock/A;rm -rf").status_code == 400


def test_nse_client_offline_in_tests():
    from app.sources import nse
    assert nse.OFFLINE and nse._get("https://www.nseindia.com/api/anything") is None


def test_events_window_overnight_vs_previous_day():
    from app.signals.events import _assign_sessions
    sessions = pd.DatetimeIndex(["2026-10-29", "2026-10-30", "2026-11-02"])
    ts = pd.Series(pd.to_datetime(["2026-10-29 11:00", "2026-10-29 18:30", "2026-10-31 10:00", "2026-11-02 08:59"]))
    sess, win = _assign_sessions(ts, sessions)
    assert [str(s.date()) for s in sess] == ["2026-10-30", "2026-10-30", "2026-11-02", "2026-11-02"]
    assert win.tolist() == ["prev_day", "overnight", "overnight", "overnight"]


def test_ab_test_detects_real_difference_and_ignores_noise(monkeypatch):
    from app import abtest
    data = {"good": _preds(days=200, skill=1.0, seed=1), "noisy": _preds(days=200, skill=0.0, seed=1),
            "noisy2": _preds(days=200, skill=0.0, seed=2)}
    monkeypatch.setattr(abtest, "load", lambda name: data[name])
    better = abtest.compare("noisy", "good")["metrics"]["rank_ic"]
    assert better["verdict"] == "B better" and better["p_value"] < 0.001 and better["ci95"][0] > 0
    same = abtest.compare("noisy", "noisy2")["metrics"]["rank_ic"]
    assert same["verdict"] == "no real difference"


def test_system_status_and_one_heavy_job_at_a_time(monkeypatch):
    from app import db, pipeline
    from app.main import app
    c = TestClient(app)
    s = c.get("/api/system/status").json()
    assert {"models", "running", "last_learning", "max_age_days"} <= set(s)
    started = []
    monkeypatch.setattr(pipeline, "start_job", lambda kind, fn: started.append(kind) or {"id": "x", "kind": kind})
    db.execute("DELETE FROM jobs WHERE kind IN ('train','learn')")
    assert c.post("/api/model/learn").json()["kind"] == "learn"
    db.insert("jobs", {"id": "busy1", "kind": "train", "status": "running", "started_at_ist": "2026-11-01T10:00:00+05:30",
                       "message": "fold 3"})
    assert c.post("/api/model/learn").json()["id"] == "busy1"         # training running -> learning is not started
    assert started == ["learn"]
    db.execute("DELETE FROM jobs WHERE id='busy1'")


def test_technical_features_no_lookahead():
    """Indicators for date d must not change when every bar from d onward is deleted."""
    import numpy as np
    import pandas as pd
    from app.signals.technical import TECH_FEATURES, add_technical_features
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=260)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
    df = pd.DataFrame({"Open": c * (1 + rng.normal(0, .005, len(idx))), "High": c * 1.02, "Low": c * 0.98, "Close": c,
                       "Adj Close": c, "Volume": rng.integers(1e5, 1e6, len(idx)).astype(float)}, index=idx)
    nifty = df.copy()
    d = idx[200]
    full_X = pd.DataFrame({"o_gap_open": 0.01}, index=pd.MultiIndex.from_product([idx[150:], ["A.NS"]], names=["date", "ticker"]))
    full = add_technical_features(full_X, {"A.NS": df}, {"^NSEI": nifty})
    live_X = pd.DataFrame({"o_gap_open": 0.01}, index=pd.MultiIndex.from_product([idx[150:201], ["A.NS"]], names=["date", "ticker"]))
    live = add_technical_features(live_X, {"A.NS": df[df.index < d]}, {"^NSEI": nifty[nifty.index < d]})
    cols = TECH_FEATURES + ["o_open_vs_prev_high", "o_open_vs_prev_low"]
    a, b = full.loc[(d, "A.NS"), cols].astype(float), live.loc[(d, "A.NS"), cols].astype(float)
    assert a.notna().sum() >= len(cols) - 1
    assert np.allclose(a.fillna(-9), b.fillna(-9))

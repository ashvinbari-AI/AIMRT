"""Integration: train on synthetic data, generate reports with Gemini disabled, verify schemas and data-quality flags."""
import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from app import market_calendar as cal, pipeline
from app.config import IST, settings


class FakeProvider:
    name = "synthetic test provider"

    def __init__(self, panel, market, target):
        self.panel, self.market, self.target = panel, market, target

    def daily(self, tickers, period=None, start=None):
        return {}

    def intraday(self, tickers, interval="5m", period="1d"):
        out = {}
        src = {**self.panel, **self.market}
        for t in tickers:
            if t not in src:
                continue
            last = float(src[t]["Close"].iloc[-1])
            idx = pd.DatetimeIndex([datetime.combine(self.target, datetime.min.time()).replace(hour=9, minute=m, tzinfo=IST)
                                    for m in (15, 20, 25)])
            out[t] = pd.DataFrame({"Open": [last * 1.01, last * 1.012, last * 1.013], "High": last * 1.02,
                                   "Low": last * 0.99, "Close": [last * 1.011, last * 1.013, last * 1.014],
                                   "Volume": 1000.0}, index=idx)
        return out


@pytest.fixture(scope="module")
def trained(synthetic, setup_universe):
    panel, market = synthetic
    summary = pipeline.train(modes=("preopen", "postopen"), model_types=("baseline", "linear"), panel=panel, market=market)
    return summary


def _target_after(panel):
    last = next(iter(panel.values())).index.max()
    return (last + pd.offsets.BDay(1)).date()


def test_training_saves_models_and_evaluations(trained):
    for mode in ("preopen", "postopen"):
        assert trained[mode]["model"].startswith(mode)
        ev = json.loads((settings.backtests_dir / f"sameday_{mode}_latest.json").read_text())
        assert ev["lookahead_truncation_test"]["passed"]
        assert ev["point_in_time_audit"]["passed"]


def test_preopen_report_schema_without_gemini(trained, synthetic):
    panel, market = synthetic
    target = _target_after(panel)
    at = datetime.combine(target, datetime.min.time()).replace(hour=9, tzinfo=IST)
    rep = pipeline.generate_report("preopen", refresh=False, at=at, with_news=False, use_gemini=False,
                                   panel=panel, market=market)
    assert rep["status"] == "ok", rep.get("message") or rep.get("warnings")
    assert rep["target_session"] == str(target)
    assert rep["previous_session"] == str(cal.previous_trading_day(target))
    assert "summary" not in rep                                # Gemini not used
    ranked = [r for r in rep["rows"] if r["rank"]]
    assert [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    for r in ranked:
        assert 0 <= r["prob_positive"] <= 1
        assert r["interval_low_pct"] <= r["expected_return_pct"] <= r["interval_high_pct"]
        assert r["latest_price"] is None                       # 09:00: no observed price yet
        assert r["expected_close"] == pytest.approx(r["previous_close"] * (1 + r["expected_return_pct"] / 100), rel=1e-3)
        assert r["forecast_timestamp_ist"] == at.isoformat()
        assert r["model_version"] and r["model_status"]
    csv = pd.read_csv(settings.reports_dir / "latest_morning_gainer_report.csv")
    assert list(csv.columns) == pipeline.REPORT_COLUMNS
    js = json.loads((settings.reports_dir / "latest_morning_gainer_report.json").read_text())
    assert {"id", "status", "mode", "target_session", "generated_at_ist", "model", "data", "counts", "rows", "warnings"} <= set(js)
    assert list(settings.history_dir.glob(f"{rep['id']}.*"))


def test_stale_symbol_flagged_and_not_ranked(trained, synthetic):
    panel, market = synthetic
    target = _target_after(panel)
    stale = dict(panel)
    t = next(iter(panel))
    stale[t] = panel[t].iloc[:-5]
    at = datetime.combine(target, datetime.min.time()).replace(hour=9, tzinfo=IST)
    rep = pipeline.generate_report("preopen", refresh=False, at=at, with_news=False, use_gemini=False, panel=stale, market=market)
    row = next(r for r in rep["rows"] if r["yahoo_symbol"] == t)
    assert row["data_confidence"] == "low" and row["rank"] is None
    assert any("not the previous trading session" in i for i in row["data_issues"])


def test_stale_benchmark_produces_warning(trained, synthetic):
    panel, market = synthetic
    target = _target_after(panel)
    mk = {k: (v.iloc[:-3] if k == "^NSEI" else v) for k, v in market.items()}
    at = datetime.combine(target, datetime.min.time()).replace(hour=9, tzinfo=IST)
    rep = pipeline.generate_report("preopen", refresh=False, at=at, with_news=False, use_gemini=False, panel=panel, market=mk)
    assert rep["status"] != "ok"
    assert any("NIFTY 50 latest completed session" in w for w in rep["warnings"])


def test_postopen_uses_only_completed_bars(trained, synthetic):
    panel, market = synthetic
    target = _target_after(panel)
    at = datetime.combine(target, datetime.min.time()).replace(hour=9, minute=25, tzinfo=IST)
    prov = FakeProvider(panel, market, target)
    rep = pipeline.generate_report("postopen", refresh=False, at=at, with_news=False, use_gemini=False,
                                   panel=panel, market=market, provider=prov)
    assert rep["status"] in ("ok", "partial"), rep
    r = next(x for x in rep["rows"] if x["rank"] == 1)
    # The 09:25 bar ends at 09:30 (> 09:25) so the latest usable bar is the 09:20 bar.
    assert r["latest_price_ts_ist"].startswith(f"{target}T09:25")
    assert r["opening_price"] is not None
    assert r["features"]["o_gap_open"] == pytest.approx(r["opening_price"] / r["previous_close"] - 1, abs=1e-4)


def test_postopen_before_open_refuses(trained):
    at = datetime(2026, 10, 29, 9, 5, tzinfo=IST)
    rep = pipeline.generate_report("postopen", refresh=False, at=at, with_news=False, panel={}, market={})
    assert rep["status"] == "failed" and "opening price" in rep["message"]


def test_scheduled_run_skips_weekend_and_holiday(trained):
    for at in (datetime(2026, 10, 31, 9, 0, tzinfo=IST), datetime(2026, 10, 2, 9, 0, tzinfo=IST)):
        rep = pipeline.generate_report("preopen", at=at, scheduled=True, refresh=False)
        assert rep["status"] == "market_closed"


def test_outcomes_are_filled_from_cache(trained, synthetic, tmp_data):
    from app import db, providers
    panel, market = synthetic
    target = _target_after(panel)
    t = next(iter(panel))
    df = panel[t].copy()
    nxt = pd.DataFrame({c: [float(df[c].iloc[-1]) * (1.02 if c != "Volume" else 1)] for c in df.columns},
                       index=pd.DatetimeIndex([pd.Timestamp(target)], name="Date"))
    pd.concat([df, nxt]).to_csv(providers._cache_file(t), index_label="Date")
    res = pipeline.update_outcomes(now=datetime.combine(target, datetime.min.time()).replace(hour=18, tzinfo=IST))
    assert res["filled"] >= 1
    f = db.one("SELECT * FROM forecasts WHERE yahoo_symbol=? AND actual_close IS NOT NULL", (t,))
    assert f["actual_return_pct"] == pytest.approx((f["actual_close"] / f["previous_close"] - 1) * 100, abs=1e-2)


def test_calendar_rules():
    hol = {pd.Timestamp("2026-10-02").date()}
    fri_after_close = datetime(2026, 10, 30, 16, 0, tzinfo=IST)
    assert cal.target_session(fri_after_close, hol).isoformat() == "2026-11-02"
    assert cal.target_session(datetime(2026, 10, 29, 9, 0, tzinfo=IST), hol).isoformat() == "2026-10-29"
    assert cal.previous_trading_day(pd.Timestamp("2026-10-05").date(), hol).isoformat() == "2026-10-01"
    assert cal.session_phase(datetime(2026, 10, 31, 10, 0, tzinfo=IST), hol) == "non_trading_day"

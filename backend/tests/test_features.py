import numpy as np
import pandas as pd
import pytest

from app.features import (FEATURE_SETS, adjusted, build_features, lookahead_check, point_in_time_violations,
                          stock_indicators)
from app.modeling import leakage_screen, valid_rows


def _frame(close, open_=None, high=None, low=None, vol=None):
    n = len(close)
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = np.asarray(close, float)
    return pd.DataFrame({"Open": close if open_ is None else open_, "High": close if high is None else high,
                         "Low": close if low is None else low, "Close": close, "Adj Close": close,
                         "Volume": np.full(n, 1000.0) if vol is None else vol}, index=idx)


def test_known_values_returns_sma_rsi_atr():
    close = 100 * 1.01 ** np.arange(60)            # +1% every day
    df = _frame(close, high=close * 1.02, low=close * 0.98)
    ind = stock_indicators(adjusted(df))
    assert ind["f_r1"].iloc[-1] == pytest.approx(0.01)
    assert ind["f_r5"].iloc[-1] == pytest.approx(1.01 ** 5 - 1)
    sma20 = close[-20:].mean()
    assert ind["f_sma20_gap"].iloc[-1] == pytest.approx(close[-1] / sma20 - 1)
    assert ind["f_rsi14"].iloc[-1] == pytest.approx(100.0)   # no down days
    # Constant daily growth -> zero return dispersion
    assert ind["f_vol20"].iloc[-1] == pytest.approx(0.0, abs=1e-12)


def test_atr_on_constant_range():
    close = np.full(40, 100.0)
    ind = stock_indicators(adjusted(_frame(close, high=close + 2, low=close - 2)))
    assert ind["f_atr14_pct"].iloc[-1] == pytest.approx(0.04)   # TR = H-L = 4 on price 100
    assert ind["f_rsi14"].iloc[-1] == pytest.approx(50.0)       # flat series -> neutral


def test_rsi_falls_on_down_trend():
    close = 100 * 0.99 ** np.arange(40)
    assert stock_indicators(adjusted(_frame(close)))["f_rsi14"].iloc[-1] == pytest.approx(0.0, abs=1e-9)


def test_features_are_shifted_one_session(synthetic):
    panel, market = synthetic
    t = next(iter(panel))
    X = build_features({t: panel[t]}, market, "preopen")
    ind = stock_indicators(adjusted(panel[t]))
    d = panel[t].index
    # Feature for session d[100] equals the indicator computed at the close of d[99].
    assert X.loc[(d[100], t), "f_r1"] == pytest.approx(ind.loc[d[99], "f_r1"])
    assert X.loc[(d[100], t), "target_ret"] == pytest.approx(panel[t]["Close"].iloc[100] / panel[t]["Close"].iloc[99] - 1)
    assert pd.Timestamp(X.loc[(d[100], t), "asof_stock"]) == d[99]


def test_point_in_time_audit_clean(synthetic):
    panel, market = synthetic
    for mode in ("preopen", "postopen", "overnight"):
        X = build_features(panel, market, mode)
        assert not any(point_in_time_violations(X, mode).values()), mode


def test_overnight_uses_older_us_data(synthetic):
    panel, market = synthetic
    t = next(iter(panel))
    pre = build_features({t: panel[t]}, market, "preopen")
    ovn = build_features({t: panel[t]}, market, "overnight")
    d = panel[t].index[300]
    assert pd.Timestamp(pre.loc[(d, t), "asof_spx"]) < d
    assert pd.Timestamp(ovn.loc[(d, t), "asof_spx"]) < pd.Timestamp(ovn.loc[(d, t), "asof_stock"])


@pytest.mark.parametrize("mode", ["preopen", "postopen", "overnight"])
def test_truncation_lookahead_passes(synthetic, mode):
    panel, market = synthetic
    dates = list(next(iter(panel.values())).index[[150, 400, -1]])
    res = lookahead_check(panel, market, mode, dates, list(panel)[:5])
    assert res["rows_checked"] >= 10 and res["passed"], res


def test_truncation_detects_future_dated_feature(synthetic):
    """A builder that leaks the same-day close into a feature must be caught."""
    panel, market = synthetic

    def leaky(p, m, mode="preopen", **kw):
        X = build_features(p, m, mode=mode, **kw)
        X["f_r1"] = X["target_ret"]          # future (same-session close) information
        return X

    dates = list(next(iter(panel.values())).index[[200, 450]])
    res = lookahead_check(panel, market, "preopen", dates, list(panel)[:4], builder=leaky)
    assert not res["passed"] and any("f_r1" in m["features"] for m in res["mismatches"])


def test_leakage_screen_flags_injected_feature(synthetic):
    panel, market = synthetic
    X = valid_rows(build_features(panel, market, "preopen"), "preopen")
    assert leakage_screen(X, "preopen")["passed"]
    X2 = X.copy()
    X2["f_relvol1"] = X2["target_ret"] + np.random.default_rng(0).normal(0, 0.002, len(X2))
    res = leakage_screen(X2, "preopen")
    assert not res["passed"] and "f_relvol1" in res["flagged"]


def test_live_row_ignores_provider_rows_on_target_date(synthetic):
    panel, market = synthetic
    t = next(iter(panel))
    d = panel[t].index[350]
    live = build_features({t: panel[t]}, market, "preopen", target_date=d)
    trunc = build_features({t: panel[t][panel[t].index < d]}, {k: v[v.index < d] for k, v in market.items()}, "preopen", target_date=d)
    a = live.loc[(d, t), FEATURE_SETS["preopen"]].astype(float)
    b = trunc.loc[(d, t), FEATURE_SETS["preopen"]].astype(float)
    pd.testing.assert_series_equal(a, b, check_names=False)
    assert np.isnan(live.loc[(d, t), "target_ret"])

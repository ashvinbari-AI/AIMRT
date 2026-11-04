"""Model v3 on synthetic data, offline (NSE_OFFLINE=1): point-in-time features, training, prediction, trade filter."""
import numpy as np
import pandas as pd

from app import model_v3
from app.trade_filter import tradeable


def _frame(synthetic, **kw):
    panel, market = synthetic
    return model_v3.build_frame(panel, model_v3.market_data(market), "preopen", **kw)


def test_new_features_have_no_lookahead(synthetic):
    """Features for session t must be identical whether built from full history or with everything from t deleted."""
    panel, market = synthetic
    X, feats, _ = _frame(synthetic)
    t = X.index.get_level_values("date").unique()[-40]
    trunc_p = {k: v[v.index < t] for k, v in panel.items()}
    trunc_m = {k: v[v.index < t] for k, v in market.items()}
    L, _, _ = model_v3.build_frame(trunc_p, model_v3.market_data(trunc_m), "preopen", target_date=t)
    new = [f for f in feats if f.startswith(("r_", "g_", "gb_", "ev_", "s_"))]
    a = X.xs(t, level="date")[new].astype(float).sort_index()
    b = L.xs(t, level="date")[new].astype(float).sort_index()
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_relative_target_is_centred_each_day(synthetic):
    X, _, _ = _frame(synthetic)
    y = model_v3.rank_target(X, "preopen").dropna()
    assert y.groupby(level="date").mean().abs().max() < 1e-12


def test_train_and_predict_gives_up_and_down_calls(synthetic):
    panel, market = synthetic
    b, _ = model_v3.train("preopen", panel, market, progress=lambda m: None, evaluate=False)
    t = pd.Timestamp(next(iter(panel.values())).index[-1]) + pd.offsets.BDay(1)
    X, _, M = model_v3.build_frame(panel, model_v3.market_data(market), "preopen", target_date=t)
    from app.modeling import valid_rows
    V = valid_rows(X[X.index.get_level_values("date") == t], "preopen", require_target=False)
    p = b.predict(V, M[M.index == t])
    assert len(p) == len(V) > 0
    assert p["prob"].between(0, 1).all() and np.isfinite(p["exp_ret"]).all()
    assert np.allclose(p["exp_ret"], p["relative"] + p["market"])          # up/down = relative + market forecast
    assert p["relative"].min() < 0 < p["relative"].max()                    # relative forecasts can be negative
    assert (p["lo"] < p["exp_ret"]).all() and (p["exp_ret"] < p["hi"]).all()
    assert len(b.contributions(V)) == len(V)


def test_trade_filter_requires_every_gate():
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2026-01-05")], [f"S{i}" for i in range(20)]], names=["date", "ticker"])
    X = pd.DataFrame({"f_log_tv20": np.log(50e7), "ev_order": 0.0, "s_sec_rank_r5": 0.9, "fl_deliv_rank": 0.3}, index=idx)
    pred = pd.Series(np.arange(20, dtype=float), index=idx)              # S19, S18 are the top decile
    prob = pd.Series(0.6, index=idx)
    hist = pd.Series(300, index=idx)
    t = tradeable(X, pred, prob, history=hist)
    assert t.loc[t["tradeable"]].index.get_level_values("ticker").tolist() == ["S18", "S19"]
    prob2 = prob.copy()
    prob2.loc[(slice(None), "S19")] = 0.5                                 # probability gate
    X2 = X.copy()
    X2.loc[(slice(None), "S18"), "f_log_tv20"] = np.log(5e7)             # liquidity gate
    t2 = tradeable(X2, pred, prob2, history=hist)
    assert not t2["tradeable"].any()
    X3 = X.assign(s_sec_rank_r5=0.1)                                       # only 1 supporting signal left
    assert not tradeable(X3, pred, prob, history=hist)["tradeable"].any()


def test_status_needs_real_intraday_profit():
    good_rank = {"rank_ic": 0.05, "rank_ic_by_quarter": {"2025Q1": 0.05, "2025Q2": 0.04}, "top_decile_vs_universe_pct": 0.2}
    trade = {"net_per_day_pct": 0.3, "recent_net_per_day_pct": 0.2}
    assert model_v3.v3_status(good_rank, trade, {"ok": True, "net_per_day_pct": 0.1}) == "tradeable"
    assert model_v3.v3_status(good_rank, trade, {"ok": True, "net_per_day_pct": -0.1}) == "forecast_skill_not_tradeable"
    assert model_v3.v3_status(good_rank, trade, None) == "forecast_skill_not_tradeable"


def test_target_stop_replay_counts_same_day_as_stop():
    """+5% target vs -5% stop: first touch wins; if both are touched on the same day, assume the stop (worse case)."""
    from app.target_stop import outcomes
    idx = pd.bdate_range("2026-01-01", periods=30)
    c = np.full(30, 100.0)
    h, lo = c + 1, c - 1
    h[2] = 106                      # entry day 0: target touched on day 2 ...
    lo[5] = 94                      # ... stop only later -> target
    h[12], lo[12] = 106, 94         # entry day 10: both on day 12 -> stop
    df = pd.DataFrame({"Open": c, "High": h, "Low": lo, "Close": c, "Adj Close": c, "Volume": 1.0}, index=idx)
    o = outcomes(df, 0.05, 0.05, 5)
    assert o.iloc[0]["outcome"] == "target" and o.iloc[0]["days"] == 2
    assert o.iloc[10]["outcome"] == "stop" and o.iloc[10]["days"] == 2
    assert o.iloc[20]["outcome"] == "neither"

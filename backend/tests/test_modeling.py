import numpy as np
import pandas as pd

from app.features import build_features
from app.modeling import fit_model, valid_rows, walk_forward
from conftest import make_panel


def test_walk_forward_is_chronological_and_reports_metrics(synthetic):
    panel, market = synthetic
    X = build_features(panel, market, "preopen")
    res = walk_forward(X, "preopen", model_types=("baseline", "linear"))
    assert res["status"] in {"validated_weak_edge", "experimental_no_demonstrated_edge", "insufficient_evidence"}
    folds = res["folds"]
    assert len(folds) >= 2
    for f in folds:
        assert f["train_end"] < f["test_start"] <= f["test_end"]
    for a, b in zip(folds, folds[1:]):
        assert a["test_end"] < b["test_start"]
    assert folds[-1]["test_end"] < res["holdout"]["period"][0]          # holdout is after all walk-forward folds
    for key in ["mae_pct", "rmse_pct", "directional_accuracy", "brier", "brier_skill_score", "interval_coverage", "top_k", "calibration"]:
        assert key in res["holdout"]
    tk = res["holdout"]["top_k"]
    assert {"precision_at_k", "mean_actual_ret_pct", "mean_excess_vs_universe_pct", "sim_open_to_close_net_mean_pct"} <= set(tk)
    assert "market_regime" in res["holdout"]["breakdowns"] and "liquidity" in res["holdout"]["breakdowns"]


def test_learns_real_signal_and_shuffled_target_has_no_skill(synthetic):
    """Synthetic returns have AR(1) mean reversion; the model should find it, the shuffled control should not."""
    panel, market = synthetic
    X = build_features(panel, market, "preopen")
    res = walk_forward(X, "preopen", model_types=("baseline", "linear"))
    assert res["walk_forward"]["linear"]["brier_skill_score"] > 0.01
    assert res["holdout"]["directional_accuracy"] > 0.55
    assert res["sanity_shuffled_target"]["passed"]
    assert res["leakage_screen"]["passed"]


def test_no_signal_data_is_not_validated():
    panel, market = make_panel(n_tickers=10, n_days=620, seed=5, mean_reversion=0.0)
    X = build_features(panel, market, "preopen")
    res = walk_forward(X, "preopen", model_types=("baseline", "linear"))
    assert res["status"] != "validated_weak_edge" or res["holdout"]["brier_skill_score"] < 0.01


def test_probabilities_calibrated_and_intervals_cover(synthetic):
    panel, market = synthetic
    V = valid_rows(build_features(panel, market, "preopen"), "preopen")
    dates = sorted(V.index.get_level_values("date").unique())
    cut = dates[int(len(dates) * 0.75)]
    m = fit_model(V[V.index.get_level_values("date") < cut], "preopen", "linear")
    test = V[V.index.get_level_values("date") >= cut]
    P = m.predict(test)
    assert P["prob"].between(0, 1).all()
    assert (P["lo"] <= P["exp_ret"]).all() and (P["exp_ret"] <= P["hi"]).all()
    cover = ((test["target_ret"] >= P["lo"]) & (test["target_ret"] <= P["hi"])).mean()
    assert 0.8 <= cover <= 0.97
    # Calibration: mean predicted probability close to realised frequency
    assert abs(P["prob"].mean() - (test["target_ret"] > 0).mean()) < 0.05


def test_training_uses_only_dates_before_test(synthetic):
    panel, market = synthetic
    V = valid_rows(build_features(panel, market, "preopen"), "preopen")
    dates = sorted(V.index.get_level_values("date").unique())
    tr = V[V.index.get_level_values("date") < dates[300]]
    m = fit_model(tr, "preopen", "linear")
    assert pd.Timestamp(m.train_end) < dates[300]
    assert pd.Timestamp(m.calib_stats["calibration_start"]) > pd.Timestamp(m.train_start)


def test_gbm_model_fits(synthetic):
    panel, market = synthetic
    V = valid_rows(build_features(panel, market, "postopen"), "postopen")
    m = fit_model(V, "postopen", "gbm")
    P = m.predict(V.tail(50))
    assert np.isfinite(P[["exp_ret", "prob", "lo", "hi"]].to_numpy()).all()
    c = m.contributions(V.tail(3))
    assert len(c) == 3 and "supporting" in c[0]

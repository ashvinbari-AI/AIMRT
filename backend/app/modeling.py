"""Prediction engine: pooled cross-sectional models for same-day close return.

Models compared with chronological (expanding-window) walk-forward validation:
  * baseline  - unconditional mean return / base rate from the training window
  * linear    - LogisticRegression (P(return>0)) + Ridge (expected return)
  * gbm       - sklearn HistGradientBoosting classifier + regressor

Each fitted model splits its training window chronologically: the first 80% of dates fit the estimators,
the last 20% fit (a) Platt scaling of the probability and (b) volatility-scaled conformal residual quantiles
for the prediction interval. Nothing from the evaluation window is used for fitting, scaling or calibration
(preprocessing lives inside sklearn pipelines fitted on training rows only).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import IST, settings
from .features import FEATURE_LABELS, FEATURE_SETS

log = logging.getLogger("imi.model")
MAX_ABS_TARGET = 0.35          # larger daily moves are treated as data/corporate-action errors
MIN_TRADEABLE_NET_PCT = 0.05   # per-trade net return (%) a ranking policy needs to override the default
RANKING_POLICIES = ["expected_return", "probability", "risk_adjusted", "expected_from_open"]
STATUS_TEXT = {
    "validated_weak_edge": "Forecast skill and positive net top-k open-to-close return in both walk-forward and holdout.",
    "forecast_skill_not_tradeable": "Probabilities/returns beat the baseline out of sample, but the top-ranked stocks did not "
                                    "earn a positive open-to-close return after estimated costs.",
    "experimental_no_demonstrated_edge": "Out-of-sample evaluation did not beat the unconditional baseline.",
    "insufficient_evidence": "Too few out-of-sample forecasts to judge.",
    "tradeable": "Rank IC above 0.03 in at least 80% of walk-forward quarters, top decile beat the average share, and "
                 "the top-10 earned a positive return after estimated costs, both in the daily-bar backtest and re-priced with real "
                 "intraday entry prices over the last ~55 sessions.",
}


def policies_for(mode: str) -> list[str]:
    return RANKING_POLICIES if mode == "postopen" else RANKING_POLICIES[:3]


# ----------------------------------------------------------------------------- data prep
def valid_rows(X: pd.DataFrame, mode: str, require_target: bool = True) -> pd.DataFrame:
    need = ["f_r20", "f_vol20", "f_sma50_gap", "f_atr14_pct", "m_nsei_r1"]
    if mode == "postopen":
        need.append("o_gap_open")
    ok = X[need].notna().all(axis=1)
    if require_target:
        ok &= X["target_ret"].notna() & (X["target_ret"].abs() <= MAX_ABS_TARGET)
        ok &= X["prev_close"].notna()
    # Point-in-time liquidity (trailing 20d median traded value) to limit survivorship of current liquidity.
    min_tv = math.log(max(settings.min_median_traded_value_cr * 0.5, 0.1) * 1e7)
    ok &= X["f_log_tv20"].fillna(-np.inf) >= min_tv
    return X[ok]


def _dates(X: pd.DataFrame) -> np.ndarray:
    return np.array(sorted(X.index.get_level_values("date").unique()))


# ----------------------------------------------------------------------------- model object
@dataclass
class FittedModel:
    mode: str
    model_type: str
    features: list[str]
    clf: object = None
    reg: object = None
    explainer: object = None           # linear logistic pipeline used for feature contributions
    platt: tuple[float, float] = (1.0, 0.0)
    resid_q: tuple[float, float] = (-1.645, 1.645)
    vol_fallback: float = 0.02
    base_rate: float = 0.5
    mean_ret: float = 0.0
    clip: tuple[float, float] = (-0.1, 0.1)
    train_start: str = ""
    train_end: str = ""
    n_rows: int = 0
    version: str = ""
    calib_stats: dict = field(default_factory=dict)

    # -- inference
    def _raw(self, X: pd.DataFrame):
        F = X[self.features].astype(float)
        if self.model_type == "baseline":
            n = len(F)
            return np.full(n, self.base_rate), np.full(n, self.mean_ret)
        p = self.clf.predict_proba(F)[:, 1]
        r = self.reg.predict(F)
        return p, np.clip(r, *self.clip)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        p_raw, r = self._raw(X)
        a, b = self.platt
        if self.model_type == "baseline":
            prob = p_raw
        else:
            z = np.log(np.clip(p_raw, 1e-6, 1 - 1e-6) / (1 - np.clip(p_raw, 1e-6, 1 - 1e-6)))
            prob = 1 / (1 + np.exp(-(a * z + b)))
        vol = X["f_vol20"].astype(float).fillna(self.vol_fallback).clip(lower=0.003).to_numpy()
        out = pd.DataFrame({"exp_ret": r, "prob_raw": p_raw, "prob": prob,
                            "lo": r + self.resid_q[0] * vol, "hi": r + self.resid_q[1] * vol}, index=X.index)
        out["risk_adj"] = out["exp_ret"] / (out["hi"] - out["lo"]).clip(lower=1e-4)
        return out

    def contributions(self, X: pd.DataFrame, top: int = 3) -> list[dict]:
        """Per-row top positive/negative feature contributions (log-odds) from the linear explainer."""
        if self.explainer is None:
            return [{} for _ in range(len(X))]
        imp, sc, lr = self.explainer.named_steps["simpleimputer"], self.explainer.named_steps["standardscaler"], \
            self.explainer.named_steps["logisticregression"]
        Z = sc.transform(imp.transform(X[self.features].astype(float)))
        C = Z * lr.coef_[0]
        res = []
        for i in range(len(X)):
            order = np.argsort(C[i])
            pos = [(self.features[j], C[i, j]) for j in order[::-1][:top] if C[i, j] > 0]
            neg = [(self.features[j], C[i, j]) for j in order[:top] if C[i, j] < 0]
            res.append({"supporting": [{"feature": f, "label": FEATURE_LABELS.get(f, f), "value": _num(X.iloc[i][f]),
                                        "log_odds_contribution": round(float(c), 4)} for f, c in pos],
                        "opposing": [{"feature": f, "label": FEATURE_LABELS.get(f, f), "value": _num(X.iloc[i][f]),
                                      "log_odds_contribution": round(float(c), 4)} for f, c in neg],
                        "method": "linear logistic contributions (exact for linear model; surrogate explanation for gbm)"})
        return res


def _num(v):
    try:
        x = float(v)
        return round(x, 6) if math.isfinite(x) else None
    except Exception:
        return None


def _linear_clf():
    # keep_empty_features: an all-missing column (e.g. a data source down) must keep its position, or the
    # per-feature explanations in contributions() would be attributed to the wrong feature names.
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))


def _make(model_type: str):
    if model_type == "linear":
        return _linear_clf(), make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0))
    if model_type == "gbm":
        kw = dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=400,
                  l2_regularization=1.0, random_state=7)
        return HistGradientBoostingClassifier(**kw), HistGradientBoostingRegressor(**kw)
    raise ValueError(model_type)


def fit_model(train: pd.DataFrame, mode: str, model_type: str, calib_frac: float = 0.2,
              coverage: float | None = None, y_override: pd.Series | None = None,
              features: list[str] | None = None) -> FittedModel:
    coverage = coverage or settings.interval_coverage
    feats = list(features) if features else FEATURE_SETS[mode]
    # A feature with no data at all in the training window (e.g. a data source not downloaded yet) carries no
    # information and breaks histogram binning: drop it and record that it was dropped.
    empty = [f for f in feats if train[f].isna().all()]
    if empty:
        log.warning("fit_model %s/%s: dropping %d features with no training data: %s", mode, model_type, len(empty), empty[:10])
        feats = [f for f in feats if f not in empty]
    dates = _dates(train)
    cut = dates[int(len(dates) * (1 - calib_frac))]
    fit_part = train[train.index.get_level_values("date") < cut]
    cal_part = train[train.index.get_level_values("date") >= cut]
    y_all = (y_override if y_override is not None else train["target_ret"]).astype(float)
    y_fit, y_cal = y_all.loc[fit_part.index], y_all.loc[cal_part.index]
    lo_c, hi_c = np.nanpercentile(y_fit, [0.5, 99.5])
    m = FittedModel(mode=mode, model_type=model_type, features=feats,
                    base_rate=float((y_fit > 0).mean()), mean_ret=float(y_fit.mean()), clip=(float(lo_c), float(hi_c)),
                    vol_fallback=float(fit_part["f_vol20"].median()),
                    train_start=str(pd.Timestamp(dates[0]).date()), train_end=str(pd.Timestamp(dates[-1]).date()),
                    n_rows=int(len(train)))
    F_fit = fit_part[feats].astype(float)
    if model_type != "baseline":
        clf, reg = _make(model_type)
        clf.fit(F_fit, (y_fit > 0).astype(int))
        reg.fit(F_fit, y_fit.clip(lo_c, hi_c))
        m.clf, m.reg = clf, reg
        p_cal = clf.predict_proba(cal_part[feats].astype(float))[:, 1]
        z = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) / (1 - np.clip(p_cal, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        platt = LogisticRegression(C=1e4, max_iter=1000).fit(z, (y_cal > 0).astype(int))
        m.platt = (float(platt.coef_[0][0]), float(platt.intercept_[0]))
    m.explainer = m.clf if model_type == "linear" else _linear_clf().fit(F_fit, (y_fit > 0).astype(int))
    pc = m.predict(cal_part)
    vol = cal_part["f_vol20"].astype(float).fillna(m.vol_fallback).clip(lower=0.003)
    z_res = (y_cal - pc["exp_ret"]) / vol
    a = (1 - coverage) / 2
    m.resid_q = (float(np.nanquantile(z_res, a)), float(np.nanquantile(z_res, 1 - a)))
    m.calib_stats = {"calibration_start": str(pd.Timestamp(cut).date()), "calibration_rows": int(len(cal_part)),
                     "fit_rows": int(len(fit_part)), "coverage_target": coverage, "dropped_empty_features": empty}
    h = hashlib.sha1(json.dumps([mode, model_type, m.train_start, m.train_end, m.n_rows]).encode(), usedforsecurity=False).hexdigest()[:6]
    m.version = f"{mode}-{model_type}-{m.train_end.replace('-', '')}-{h}"
    return m


# ----------------------------------------------------------------------------- metrics
def _brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def _logloss(p, y):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def round_trip_cost_pct(notional: float | None = None, delivery: bool = False) -> float:
    from .costs import estimate_costs
    n = notional or settings.sim_capital
    c = estimate_costs(n, n, slippage_bps=settings.slippage_bps, delivery=delivery)
    return c["total_estimated_cost"] / n


def evaluate_predictions(P: pd.DataFrame, top_k: int, policy: str = "expected_return",
                         market_ret: pd.Series | None = None, delivery_costs: bool = False) -> dict:
    """P: rows (date,ticker) with exp_ret, prob, lo, hi, risk_adj, target_ret, oc_ret, baseline_prob,
    f_log_tv20, m_nsei_above_sma50, m_vix."""
    if P.empty:
        return {"n_forecasts": 0, "status": "inconclusive", "reason": "no out-of-sample forecasts"}
    y = P["target_ret"].astype(float)
    yb = (y > 0).astype(int)
    err = (P["exp_ret"] - y) * 100
    cost = round_trip_cost_pct(delivery=delivery_costs)
    out = {
        "n_forecasts": int(len(P)), "n_sessions": int(P.index.get_level_values("date").nunique()),
        "n_stocks": int(P.index.get_level_values("ticker").nunique()),
        "period": [str(pd.Timestamp(P.index.get_level_values("date").min()).date()),
                   str(pd.Timestamp(P.index.get_level_values("date").max()).date())],
        "mae_pct": float(err.abs().mean()), "rmse_pct": float(np.sqrt((err ** 2).mean())),
        "baseline_mae_pct": float(((P["baseline_ret"] - y) * 100).abs().mean()) if "baseline_ret" in P else None,
        "directional_accuracy": float((np.sign(P["exp_ret"]) == np.sign(y)).mean()),
        "prob_directional_accuracy": float(((P["prob"] >= 0.5).astype(int) == yb).mean()),
        "base_rate_positive": float(yb.mean()),
        "brier": _brier(P["prob"], yb), "log_loss": _logloss(P["prob"], yb),
        "interval_coverage": float(((y >= P["lo"]) & (y <= P["hi"])).mean()),
        "interval_mean_width_pct": float(((P["hi"] - P["lo"]) * 100).mean()),
        "round_trip_cost_pct_assumed": round(cost * 100, 4),
    }
    if "baseline_prob" in P:
        bb = _brier(P["baseline_prob"], yb)
        out["baseline_brier"] = bb
        out["brier_skill_score"] = float(1 - out["brier"] / bb) if bb > 0 else None
    # Calibration bins
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(P["prob"], bins) - 1, 0, 9)
    cal = []
    for b in range(10):
        m = idx == b
        if m.sum() >= 20:
            cal.append({"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int(m.sum()),
                        "mean_predicted": float(P["prob"][m].mean()), "observed_positive_rate": float(yb[m].mean())})
    out["calibration"] = cal
    out["top_k"] = topk_stats(P, top_k, policy, cost, market_ret)
    has_open = "o_gap_open" in P and P["o_gap_open"].notna().any()
    out["by_policy"] = {pol: topk_stats(P, top_k, pol, cost, market_ret, brief=True)
                        for pol in (RANKING_POLICIES if has_open else RANKING_POLICIES[:3])}
    # Regime / liquidity breakdowns (directional accuracy + top-k excess)
    groups = {}
    if "m_nsei_above_sma50" in P:
        reg = P["m_nsei_above_sma50"].map({1.0: "nifty_above_50dma", 0.0: "nifty_below_50dma"}).fillna("unknown")
        groups["market_regime"] = reg
    if "m_vix" in P and P["m_vix"].notna().any():
        groups["vix_regime"] = pd.qcut(P["m_vix"].rank(method="first"), 3, labels=["low_vix", "mid_vix", "high_vix"]).astype(str)
    if "f_log_tv20" in P:
        groups["liquidity"] = P.groupby(level="date")["f_log_tv20"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"]) if len(s) >= 3 else "mid").astype(str)
    br = {}
    for gname, lab in groups.items():
        br[gname] = {}
        for g in sorted(lab.unique()):
            sub = P[lab == g]
            if len(sub) < 50:
                continue
            ys = sub["target_ret"]
            br[gname][g] = {"n": int(len(sub)),
                            "directional_accuracy": float((np.sign(sub["exp_ret"]) == np.sign(ys)).mean()),
                            "brier": _brier(sub["prob"], (ys > 0).astype(int)),
                            "mean_actual_ret_pct": float(ys.mean() * 100),
                            "top_k_mean_excess_pct": topk_stats(sub, max(1, top_k // 2), policy, cost, None, brief=True)["mean_excess_vs_universe_pct"]}
    out["breakdowns"] = br
    return out


def _policy_score(P: pd.DataFrame, policy: str) -> pd.Series:
    if policy == "expected_from_open":
        gap = P["o_gap_open"] if "o_gap_open" in P else pd.Series(np.nan, index=P.index)
        return ((1 + P["exp_ret"]) / (1 + gap) - 1).fillna(P["exp_ret"])
    return {"expected_return": P["exp_ret"], "probability": P["prob"], "risk_adjusted": P["risk_adj"]}[policy]


def topk_stats(P: pd.DataFrame, k: int, policy: str, cost: float, market_ret: pd.Series | None, brief: bool = False) -> dict:
    s = _policy_score(P, policy).rename("score")
    D = P.assign(score=s)
    rows = []
    for d, g in D.groupby(level="date"):
        top = g.nlargest(min(k, len(g)), "score")
        rec = {"date": d, "top_mean_ret": top["target_ret"].mean(), "top_precision": (top["target_ret"] > 0).mean(),
               "universe_mean_ret": g["target_ret"].mean(), "top_oc_net": (top["oc_ret"] - cost).mean(),
               "universe_oc": g["oc_ret"].mean()}
        if market_ret is not None and d in market_ret.index:
            rec["market_ret"] = market_ret.loc[d]
        rows.append(rec)
    R = pd.DataFrame(rows)
    if R.empty:
        return {}
    res = {"policy": policy, "k": k, "sessions": int(len(R)),
           "precision_at_k": float(R["top_precision"].mean()),
           "mean_actual_ret_pct": float(R["top_mean_ret"].mean() * 100),
           "mean_excess_vs_universe_pct": float((R["top_mean_ret"] - R["universe_mean_ret"]).mean() * 100),
           "share_sessions_beating_universe": float((R["top_mean_ret"] > R["universe_mean_ret"]).mean()),
           "sim_open_to_close_net_mean_pct": float(R["top_oc_net"].mean() * 100)}
    if brief:
        return res
    if "market_ret" in R:
        res["mean_excess_vs_nifty_pct"] = float((R["top_mean_ret"] - R["market_ret"]).mean() * 100)
    oc = R["top_oc_net"].dropna()
    res.update({
        "sim_open_to_close_net_mean_pct": float(oc.mean() * 100) if len(oc) else None,
        "sim_open_to_close_net_hit_rate": float((oc > 0).mean()) if len(oc) else None,
        "sim_cumulative_net_pct": float(((1 + oc).prod() - 1) * 100) if len(oc) else None,
        "sim_note": "Equal-weight top-k over the simulated holding period (same-day: open to close; overnight: close to "
                    "next close) minus estimated round-trip costs; ignores fill uncertainty, liquidity and capital limits.",
        "universe_mean_ret_pct": float(R["universe_mean_ret"].mean() * 100),
    })
    return res


# ----------------------------------------------------------------------------- walk-forward
def _predict_frame(m: FittedModel, test: pd.DataFrame, base: FittedModel | None, trade_return: str = "oc_ret") -> pd.DataFrame:
    P = m.predict(test)
    keep = ["target_ret", "oc_ret", "f_log_tv20", "m_nsei_above_sma50", "m_vix", "f_vol20", "o_gap_open"]
    P = P.join(test[keep])
    if trade_return != "oc_ret":
        P["oc_ret"] = test[trade_return]  # simulated holding-period return used by topk_stats
    P["baseline_prob"] = base.base_rate if base else m.base_rate
    P["baseline_ret"] = base.mean_ret if base else m.mean_ret
    P["model_version"] = m.version
    return P


def walk_forward(X: pd.DataFrame, mode: str, model_types=("baseline", "linear", "gbm"), top_k: int | None = None,
                 min_train_days: int | None = None, step_days: int | None = None, holdout_days: int | None = None,
                 market_ret: pd.Series | None = None, progress=None, trade_return: str = "oc_ret",
                 delivery_costs: bool = False) -> dict:
    top_k = top_k or settings.top_k
    min_train = min_train_days or settings.wf_min_train_days
    step = step_days or settings.wf_step_days
    hold = holdout_days if holdout_days is not None else settings.holdout_days
    V = valid_rows(X, mode)
    dates = _dates(V)
    excluded = int(len(X) - len(V))
    if len(dates) < min_train + step + hold:
        return {"status": "inconclusive", "reason": f"only {len(dates)} usable sessions; need "
                f"{min_train + step + hold} for walk-forward + holdout", "n_sessions": int(len(dates))}
    wf_end = len(dates) - hold
    folds, preds = [], {mt: [] for mt in model_types}
    for start in range(min_train, wf_end, step):
        tr_dates, te_dates = dates[:start], dates[start:min(start + step, wf_end)]
        tr = V[V.index.get_level_values("date") < te_dates[0]]
        te = V[V.index.get_level_values("date").isin(te_dates)]
        base = None
        for mt in model_types:
            m = fit_model(tr, mode, mt)
            if mt == "baseline":
                base = m
            preds[mt].append(_predict_frame(m, te, base, trade_return))
        folds.append({"train_end": str(pd.Timestamp(tr_dates[-1]).date()), "test_start": str(pd.Timestamp(te_dates[0]).date()),
                      "test_end": str(pd.Timestamp(te_dates[-1]).date()), "train_rows": int(len(tr)), "test_rows": int(len(te))})
        if progress:
            progress(f"{mode}: fold {len(folds)} trained (test {folds[-1]['test_start']}..{folds[-1]['test_end']})")
    ev = dict(market_ret=market_ret, delivery_costs=delivery_costs)
    wf = {mt: evaluate_predictions(pd.concat(preds[mt]), top_k, "expected_return", **ev) for mt in model_types}
    chosen_type, chosen_policy, why = select(wf, model_types)

    # Final untouched holdout: train on everything before it, evaluate once.
    h_dates = dates[wf_end:]
    tr = V[V.index.get_level_values("date") < h_dates[0]]
    te = V[V.index.get_level_values("date") >= h_dates[0]]
    base = fit_model(tr, mode, "baseline")
    chosen = base if chosen_type == "baseline" else fit_model(tr, mode, chosen_type)
    HP = _predict_frame(chosen, te, base, trade_return)
    holdout = evaluate_predictions(HP, top_k, chosen_policy, **ev)
    holdout_preds = HP.reset_index()[["date", "ticker", "exp_ret", "prob", "lo", "hi", "target_ret", "model_version"]]

    # Sanity: a model trained on shuffled targets must not show skill.
    rng = np.random.default_rng(11)
    shuffled = pd.Series(rng.permutation(tr["target_ret"].to_numpy()), index=tr.index)
    sm = fit_model(tr, mode, "linear", y_override=shuffled)
    SP = _predict_frame(sm, te, base, trade_return)
    sres = evaluate_predictions(SP, top_k, "expected_return", **ev)
    sanity = {"shuffled_target_brier_skill": sres.get("brier_skill_score"),
              "shuffled_target_directional_accuracy": sres["directional_accuracy"],
              "shuffled_target_top_k_excess_pct": sres["top_k"].get("mean_excess_vs_universe_pct"),
              "expectation": "near-zero/negative skill; material skill here would indicate leakage"}
    sanity["passed"] = (sanity["shuffled_target_brier_skill"] or 0) < 0.005
    screen = leakage_screen(tr, mode)

    wf_chosen = dict(wf[chosen_type])
    wf_chosen["top_k"] = topk_stats(pd.concat(preds[chosen_type]), top_k, chosen_policy,
                                    round_trip_cost_pct(delivery=delivery_costs), market_ret)
    status = model_status(wf_chosen, holdout, chosen_type)
    return {"mode": mode, "status": status, "status_text": STATUS_TEXT[status], "chosen_model": chosen_type,
            "ranking_policy": chosen_policy, "walk_forward_chosen_policy_top_k": wf_chosen["top_k"],
            "selection_reason": why, "top_k": top_k, "folds": folds, "walk_forward": wf, "holdout": holdout,
            "holdout_model_version": chosen.version, "sanity_shuffled_target": sanity, "leakage_screen": screen,
            "usable_rows": int(len(V)), "excluded_rows": excluded, "n_sessions": int(len(dates)),
            "holdout_predictions": holdout_preds}


def select(wf: dict, model_types) -> tuple[str, str, str]:
    """Simplest adequate model: prefer linear; use gbm only if clearly better out of sample."""
    def score(mt):
        r = wf.get(mt, {})
        return r.get("brier_skill_score") or -1, (r.get("top_k") or {}).get("mean_excess_vs_universe_pct") or -1
    lin_b, lin_x = score("linear") if "linear" in model_types else (-1, -1)
    gbm_b, gbm_x = score("gbm") if "gbm" in model_types else (-1, -1)
    if "gbm" in model_types and gbm_b > lin_b + 0.002 and gbm_x > lin_x:
        mt, why = "gbm", f"gbm beat linear on walk-forward Brier skill ({gbm_b:.4f} vs {lin_b:.4f}) and top-k excess"
    elif "linear" in model_types and (lin_b > 0 or lin_x > 0):
        mt, why = "linear", f"linear kept as simplest adequate model (Brier skill {lin_b:.4f}, top-k excess {lin_x:.3f}%)"
    elif "gbm" in model_types and (gbm_b > 0 or gbm_x > 0):
        mt, why = "gbm", f"only gbm showed any out-of-sample skill (Brier skill {gbm_b:.4f})"
    else:
        mt, why = ("linear" if "linear" in model_types else model_types[0],
                   "no model beat the baseline out of sample; linear retained for ranking but marked experimental")
    # Ranking policy: the report's stated target (expected return vs previous close) unless another policy earned a
    # materially positive walk-forward net tradeable return (entry at the open, exit at the close, after costs).
    pols = wf[mt].get("by_policy", {})
    best = max(pols, key=lambda p: pols[p].get("sim_open_to_close_net_mean_pct", -1e9)) if pols else "expected_return"
    best_net = pols.get(best, {}).get("sim_open_to_close_net_mean_pct", -1e9) if pols else -1e9
    if best_net >= MIN_TRADEABLE_NET_PCT:
        return mt, best, why + f"; ranking policy '{best}' had a walk-forward top-k net tradeable return of {best_net:.3f}%"
    return mt, "expected_return", why + (f"; no policy reached {MIN_TRADEABLE_NET_PCT}% walk-forward net tradeable return "
                                         f"(best '{best}' {best_net:.3f}%), so stocks are ranked by expected return vs previous close")


def model_status(wf_res: dict, holdout: dict, model_type: str) -> str:
    if holdout.get("n_forecasts", 0) < 500:
        return "insufficient_evidence"
    if model_type == "baseline":
        return "experimental_no_demonstrated_edge"
    hb = holdout.get("brier_skill_score") or 0
    wb = wf_res.get("brier_skill_score") or 0
    h_net = (holdout.get("top_k") or {}).get("sim_open_to_close_net_mean_pct")
    w_net = (wf_res.get("top_k") or {}).get("sim_open_to_close_net_mean_pct")
    if hb <= 0 or wb <= 0:
        return "experimental_no_demonstrated_edge"
    if (h_net or 0) > 0 and (w_net or 0) > 0:
        return "validated_weak_edge"
    return "forecast_skill_not_tradeable"


def leakage_screen(train: pd.DataFrame, mode: str, threshold: float = 0.3) -> dict:
    """Flag features whose correlation with the still-unknown part of the outcome is implausibly high.

    Pre-open/overnight: nothing about session t is known, so the whole target is unknown. Post-open: the opening
    gap is legitimately known at 09:15, so features are screened against the open-to-close return instead.
    """
    feats = FEATURE_SETS[mode]
    unknown = "oc_ret" if mode == "postopen" else "target_ret"
    sample = train.sample(min(len(train), 60000), random_state=3)
    corr = sample[feats].astype(float).corrwith(sample[unknown].astype(float), method="spearman").abs()
    flagged = corr[corr > threshold].round(3).to_dict()
    return {"threshold_abs_spearman": threshold, "screened_against": unknown, "flagged": flagged, "passed": not flagged,
            "max_abs_corr": float(corr.max()) if len(corr) else None,
            "max_feature": str(corr.idxmax()) if len(corr) and corr.notna().any() else None}


# ----------------------------------------------------------------------------- persistence
def save_model(m: FittedModel, metrics: dict, status: str, policy: str) -> str:
    from . import db
    path = settings.models_dir / f"{m.version}.joblib"
    joblib.dump({"model": m, "policy": policy, "status": status}, path)
    with db.session() as con:
        con.execute("UPDATE model_runs SET is_active=0 WHERE horizon=?", (m.mode,))
    db.insert("model_runs", {"version": m.version, "horizon": m.mode, "model_type": m.model_type,
                             "trained_at_ist": datetime.now(IST).isoformat(), "train_start": m.train_start,
                             "train_end": m.train_end, "n_rows": m.n_rows, "features": m.features,
                             "metrics": metrics, "status": status, "artifact_path": str(path), "is_active": 1}, replace=True)
    return str(path)


def _local_path(stored: str, folder):
    """Stored paths may come from another OS (e.g. Windows path read inside Docker); fall back to the file name."""
    from pathlib import Path, PureWindowsPath
    p = Path(stored)
    if p.exists():
        return p
    return Path(folder) / PureWindowsPath(stored).name


def load_active(mode: str) -> tuple[FittedModel | None, dict | None]:
    from . import db
    r = db.one("SELECT * FROM model_runs WHERE horizon=? AND is_active=1 ORDER BY trained_at_ist DESC LIMIT 1", (mode,))
    if not r:
        return None, None
    try:
        obj = joblib.load(_local_path(r["artifact_path"], settings.models_dir))
    except Exception as e:
        log.warning("could not load model %s: %s", r["version"], e)
        return None, r
    r["policy"] = obj.get("policy", "expected_return")
    r["metrics"] = json.loads(r["metrics"]) if isinstance(r["metrics"], str) else r["metrics"]
    return obj["model"], r

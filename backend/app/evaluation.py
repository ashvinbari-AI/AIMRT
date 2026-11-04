"""Walk-forward research harness and the scorecard metrics used to accept or reject a strategy.

Each experiment supplies a feature frame X (one row per date x ticker, built point-in-time by features.py and the
signal modules), a feature list and a target. `walk_forward_test` then:

  1. takes the last `test_days` completed sessions as the test period,
  2. trains on all sessions strictly before each test block (expanding window, retrained every `step` sessions),
  3. predicts every stock for every test session, and
  4. scores those out-of-sample predictions with `scorecard`.

Nothing from a test block is used to fit, scale or calibrate the model that predicts it.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .modeling import fit_model, valid_rows

TOP_KS = (10, 20)


# ----------------------------------------------------------------------------- metrics
def _daily_spearman(P: pd.DataFrame, pred: str, actual: str) -> pd.Series:
    """Cross-sectional Spearman correlation between prediction and outcome, one value per session."""
    def ic(g):
        if len(g) < 20 or g[pred].nunique() < 2:
            return np.nan
        return g[pred].rank().corr(g[actual].rank())
    return P.groupby(level="date")[[pred, actual]].apply(ic).dropna()


def scorecard(P: pd.DataFrame) -> dict:
    """P columns: pred (expected value of the model's target), prob (P(target > 0)), y (the model's target),
    ret (raw close-to-close return), pred_ret (model's implied raw return), base_rate, base_mean (training baselines).

    Returns the metrics shown in the before/after tables. Returns are in %, averaged per session.
    """
    yb = (P["y"] > 0).astype(int)
    out = {"sessions": int(P.index.get_level_values("date").nunique()), "forecasts": int(len(P))}
    # Direction: model sign vs actual sign of its own target, and vs a baseline that always predicts the
    # training-period majority sign.
    out["hit_rate"] = float((np.sign(P["pred"]) == np.sign(P["y"])).mean())
    out["baseline_hit_rate"] = float((np.sign(P["base_mean"]) == np.sign(P["y"])).mean())
    # Plain up/down hit rate on the raw return, so every experiment is comparable with the original model.
    out["updown_hit_rate"] = float((np.sign(P["pred_ret"]) == np.sign(P["ret"])).mean())
    out["share_predicted_up"] = float((P["pred_ret"] > 0).mean())
    # Probability quality.
    out["brier"] = float(((P["prob"] - yb) ** 2).mean())
    out["baseline_brier"] = float(((P["base_rate"] - yb) ** 2).mean())
    out["brier_skill"] = float(1 - out["brier"] / out["baseline_brier"]) if out["baseline_brier"] > 0 else None
    out["prob_spread_p10_p90"] = [float(P["prob"].quantile(0.1)), float(P["prob"].quantile(0.9))]
    # Ranking quality.
    ic = _daily_spearman(P, "pred", "ret")
    out["rank_ic"] = float(ic.mean())
    out["rank_ic_tstat"] = float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if len(ic) > 2 else None
    out["rank_ic_positive_days"] = float((ic > 0).mean())
    # Rank IC per quarter: "consistently above 0.03" is judged on these.
    q = ic.groupby(pd.PeriodIndex(ic.index, freq="Q")).mean()
    out["rank_ic_by_quarter"] = {str(k): round(float(v), 4) for k, v in q.items()}
    # Top-k and bottom-k return vs the equal-weight universe on the same day.
    uni = P.groupby(level="date")["ret"].mean()
    for k in TOP_KS:
        top = P.groupby(level="date", group_keys=False).apply(lambda g, k=k: g.nlargest(k, "pred"))["ret"].groupby(level="date").mean()
        bot = P.groupby(level="date", group_keys=False).apply(lambda g, k=k: g.nsmallest(k, "pred"))["ret"].groupby(level="date").mean()
        out[f"top{k}_ret_pct"] = float(top.mean() * 100)
        out[f"top{k}_vs_universe_pct"] = float((top - uni).mean() * 100)
        out[f"top{k}_beat_universe_days"] = float((top > uni).mean())
        out[f"bottom{k}_vs_universe_pct"] = float((bot - uni).mean() * 100)
    dec = P.groupby(level="date", group_keys=False).apply(
        lambda g: g.nlargest(max(1, len(g) // 10), "pred"))["ret"].groupby(level="date").mean()
    out["top_decile_vs_universe_pct"] = float((dec - uni).mean() * 100)
    out["universe_ret_pct"] = float(uni.mean() * 100)
    return out


# ----------------------------------------------------------------------------- walk-forward
def walk_forward_test(X: pd.DataFrame, features: list[str], target: pd.Series | None = None, mode: str = "preopen",
                      model_type: str = "gbm", test_days: int = 500, step: int = 63, market_pred: pd.Series | None = None,
                      ret_col: str = "target_ret", embargo: int = 0, log=print) -> tuple[dict, pd.DataFrame]:
    """Expanding-window walk-forward over the last `test_days` sessions.

    target: per-row training/evaluation target (default: raw close-to-close return `target_ret`).
    market_pred: optional per-date forecast of NIFTY's return, added to excess-return predictions to give an
    up/down call on the raw return. If omitted, the training-period mean of the raw return minus the target is used.
    ret_col: the raw return the forecasts are scored on (post-open mode: "oc_ret", open to close).
    embargo: sessions dropped from the end of each training window. Needed for multi-day targets: a 10-day return
        that starts 3 sessions before the test block ends inside it, so training on it would leak test outcomes.
    """
    V = valid_rows(X, mode)
    y = (target if target is not None else V["target_ret"]).reindex(V.index)
    V = V[y.notna()]
    y = y.loc[V.index]
    dates = np.array(sorted(V.index.get_level_values("date").unique()))
    test_dates = dates[-test_days:]
    preds = []
    t0 = time.time()
    for i in range(0, len(test_dates), step):
        block = test_dates[i:i + step]
        dv = V.index.get_level_values("date")
        cut = dates[max(0, np.searchsorted(dates, block[0]) - embargo)]
        tr, te = V[dv < cut], V[dv.isin(block)]
        m = fit_model(tr, mode, model_type, y_override=y.loc[tr.index], features=features)
        p = m.predict(te)
        P = pd.DataFrame({"pred": p["exp_ret"], "prob": p["prob"], "y": y.loc[te.index], "ret": te[ret_col],
                          "base_rate": m.base_rate, "base_mean": m.mean_ret}, index=te.index)
        # Implied raw return: excess forecast + expected market move (or the training mean gap if no market model).
        gap = float((tr[ret_col] - y.loc[tr.index]).mean())
        mk = market_pred.reindex(te.index.get_level_values("date")).to_numpy() if market_pred is not None else gap
        P["pred_ret"] = P["pred"] + np.nan_to_num(mk, nan=gap)
        preds.append(P)
        log(f"  fold {i // step + 1}: train to {pd.Timestamp(tr.index.get_level_values('date').max()).date()}, "
            f"test {pd.Timestamp(block[0]).date()}..{pd.Timestamp(block[-1]).date()} ({time.time() - t0:.0f}s)")
    P = pd.concat(preds)
    return scorecard(P), P


# ----------------------------------------------------------------------------- tables
ROWS = [
    ("Up/down hit rate (raw return)", "updown_hit_rate", "{:.1%}"),
    ("Hit rate on model's own target", "hit_rate", "{:.1%}"),
    ("  baseline (always majority sign)", "baseline_hit_rate", "{:.1%}"),
    ("Share of forecasts 'up'", "share_predicted_up", "{:.0%}"),
    ("Top-10 avg return vs universe", "top10_vs_universe_pct", "{:+.3f}%"),
    ("Top-20 avg return vs universe", "top20_vs_universe_pct", "{:+.3f}%"),
    ("Top decile vs universe", "top_decile_vs_universe_pct", "{:+.3f}%"),
    ("Bottom-20 vs universe (fallers)", "bottom20_vs_universe_pct", "{:+.3f}%"),
    ("Rank IC (Spearman), mean", "rank_ic", "{:+.4f}"),
    ("Rank IC t-stat", "rank_ic_tstat", "{:+.2f}"),
    ("Days with positive rank IC", "rank_ic_positive_days", "{:.0%}"),
    ("Brier score (lower is better)", "brier", "{:.4f}"),
    ("Brier skill vs base rate", "brier_skill", "{:+.4f}"),
]


def comparison_table(results: dict[str, dict]) -> str:
    """Markdown table: one column per experiment."""
    names = list(results)
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key, fmt in ROWS:
        vals = []
        for n in names:
            v = results[n].get(key)
            vals.append("—" if v is None else fmt.format(v))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- calibration (strategy 9)
def isotonic_oos(P: pd.DataFrame, score: str = "pred_ret", label: str = "ret", block: str = "Q") -> pd.Series:
    """P(label > 0) from an isotonic map score -> outcome, fitted only on earlier blocks' out-of-sample rows.
    The first block has no history and gets NaN."""
    from sklearn.isotonic import IsotonicRegression
    d = P.index.get_level_values("date")
    per = pd.PeriodIndex(d, freq=block)
    out = pd.Series(np.nan, index=P.index)
    for b in sorted(per.unique())[1:]:
        past, now = per < b, per == b
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98)
        iso.fit(P.loc[past, score], (P.loc[past, label] > 0).astype(float))
        out[now] = iso.predict(P.loc[now, score])
    return out


def reliability(prob: pd.Series, y: pd.Series, bins=(0, .3, .4, .45, .5, .55, .6, .7, 1.0)) -> pd.DataFrame:
    """How often 'X% likely up' actually went up."""
    cut = pd.cut(prob, bins, include_lowest=True)
    t = pd.DataFrame({"p": prob, "y": (y > 0).astype(float)}).groupby(cut, observed=True).agg(
        forecasts=("p", "size"), avg_predicted=("p", "mean"), actually_up=("y", "mean"))
    return t


def stacked_prob_oos(P: pd.DataFrame, block: str = "Q", extra: pd.Series | None = None) -> pd.Series:
    """P(raw return > 0) from the NIFTY forecast (pred_ret - pred), the share's excess forecast (pred) and optionally
    another model's probability (`extra`, used as log-odds), combined by logistic regression and then
    isotonic-calibrated. Both steps are fitted only on earlier blocks' out-of-sample rows."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    Z = pd.DataFrame({"mkt": P["pred_ret"] - P["pred"], "stock": P["pred"]}, index=P.index)
    if extra is not None:
        e = extra.reindex(P.index).clip(0.01, 0.99)
        Z["extra"] = np.log(e / (1 - e))
        Z = Z.fillna(0.0)
    y = (P["ret"] > 0).astype(int)
    per = pd.PeriodIndex(P.index.get_level_values("date"), freq=block)
    out = pd.Series(np.nan, index=P.index)
    for b in sorted(per.unique())[1:]:
        past, now = per < b, per == b
        sd = Z[past].std()
        lr = LogisticRegression(C=1.0).fit(Z[past] / sd, y[past])
        s_past = lr.decision_function(Z[past] / sd)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98).fit(s_past, y[past])
        out[now] = iso.predict(lr.decision_function(Z[now] / sd))
    return out

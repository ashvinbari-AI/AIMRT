"""A/B test between two models (experiments) on the same days: is B really better than A, or is it luck?

Both models' walk-forward predictions (data/backtests/research/<name>_predictions.csv.gz) are compared day by day on
the sessions they share. For each metric the daily difference B - A is computed, then:
  * paired t-test on the daily differences            -> p-value (chance of a difference this big by luck alone)
  * block bootstrap over days (blocks of 20 sessions) -> 95% confidence interval for the mean difference;
    blocks keep neighbouring days together, because market days are not independent.
Verdict: "B better" / "A better" only if the confidence interval excludes zero AND p < 0.05; otherwise "no real
difference". Metrics: daily rank IC (ranking quality) and top-10 return minus the average share (stock picking).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import settings

RESEARCH = settings.backtests_dir / "research"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESEARCH / f"{name}_predictions.csv.gz", parse_dates=["date"]).set_index(["date", "ticker"])


def daily_metrics(P: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    def per_day(g):
        ic = g["pred"].rank().corr(g["ret"].rank()) if len(g) >= 20 else np.nan
        top = g.nlargest(k, "pred")["ret"].mean() - g["ret"].mean()
        return pd.Series({"rank_ic": ic, "top10_vs_avg_pct": top * 100})
    return P.groupby(level="date")[["pred", "ret"]].apply(per_day)


def _t_pvalue(d: np.ndarray) -> float:
    """Two-sided p-value of a paired t-test (normal approximation; n is in the hundreds)."""
    n = len(d)
    if n < 3 or d.std(ddof=1) == 0:
        return 1.0
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    return float(math.erfc(abs(t) / math.sqrt(2)))


def _block_bootstrap(d: np.ndarray, block: int = 20, reps: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(d)
    starts = np.arange(max(1, n - block + 1))
    means = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in rng.choice(starts, size=math.ceil(n / block))])[:n]
        means[r] = d[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a: str, b: str, k: int = 10) -> dict:
    A, B = daily_metrics(load(a), k), daily_metrics(load(b), k)
    days = A.index.intersection(B.index)
    out = {"A": a, "B": b, "days": int(len(days)), "metrics": {}}
    for m in ("rank_ic", "top10_vs_avg_pct"):
        d = (B.loc[days, m] - A.loc[days, m]).dropna().to_numpy()
        lo, hi = _block_bootstrap(d)
        p = _t_pvalue(d)
        verdict = ("B better" if lo > 0 and p < 0.05 else "A better" if hi < 0 and p < 0.05 else "no real difference")
        out["metrics"][m] = {"A_mean": float(A.loc[days, m].mean()), "B_mean": float(B.loc[days, m].mean()),
                             "diff_mean": float(d.mean()), "ci95": [lo, hi], "p_value": p,
                             "B_better_days": float((d > 0).mean()), "verdict": verdict}
    return out

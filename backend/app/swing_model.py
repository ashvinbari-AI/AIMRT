"""Hold ideas: "buy at today's close, hold 20 sessions" forecasts for the dashboard's Hold-ideas tab.

Chosen by backtest (backend/backtest.py swing5/swing10/swing20 + app/swing.py): over 2 years of walk-forward tests,
holding the top-10 shares for 20 sessions earned +1.8% per hold after delivery costs (5 sessions: +0.06%,
10 sessions: +0.5%). The ranking skill behind it is weak (rank IC ~0.01) and the result depends heavily on luck
and the start date, which the tab states next to every forecast.

Same features as model v3's pre-open model (known before 09:00 on day t). Entry: close of day t. Exit: close of t+20.
  rank model  GBM on the 20-session return relative to the average share -> ranking
  prob model  GBM on the raw 20-session return -> P(gain), the expected range
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime

import joblib
import pandas as pd

from .config import IST, settings
from .modeling import FittedModel, fit_model, valid_rows

log = logging.getLogger("imi.swing")
H = 20
FILE = settings.reports_dir / "latest_swing_report.json"


@dataclass
class SwingBundle:
    features: list[str]
    rank_model: FittedModel
    prob_model: FittedModel
    universe_mean: float                 # average 20-session return of all shares in training (the drift)
    version: str = ""
    evaluation: dict = field(default_factory=dict)

    def predict(self, V: pd.DataFrame) -> pd.DataFrame:
        rk, pb = self.rank_model.predict(V), self.prob_model.predict(V)
        rel = rk["exp_ret"]
        exp = rel + self.universe_mean
        vol = V["f_vol20"].astype(float).fillna(self.prob_model.vol_fallback).clip(lower=0.003)
        q0, q1 = self.prob_model.resid_q
        return pd.DataFrame({"relative": rel, "exp_ret": exp, "prob": pb["prob"],
                             "lo": exp + q0 * vol, "hi": exp + q1 * vol}, index=V.index)


RANK_BUCKETS = [(0.99, "top 1%"), (0.95, "top 1-5%"), (0.90, "top 5-10%"), (0.80, "top 10-20%"), (0.0, "the rest")]


def win_rate_by_rank(P: pd.DataFrame) -> list[dict]:
    """How often shares at each forecast rank really made money after delivery costs, in the walk-forward test.
    This is the honest 'chance of profit' shown on the cards (the probability model itself did not separate winners)."""
    from .modeling import round_trip_cost_pct
    net = P["ret"] - round_trip_cost_pct(delivery=True)
    pr = P["pred"].groupby(level="date").rank(pct=True)
    out, upper = [], 1.01
    for lo, name in RANK_BUCKETS:
        m = (pr > lo) & (pr <= upper)
        out.append({"bucket": name, "from_pct": lo, "forecasts": int(m.sum()), "win_rate": float((net[m] > 0).mean()),
                    "avg_pct": float(net[m].mean() * 100), "median_pct": float(net[m].median() * 100)})
        upper = lo
    return out


def _bucket_target_stop(P: pd.DataFrame, panel: dict) -> dict | None:
    from .target_stop import bucket_summary
    return bucket_summary(P, panel)


def forward_return(X: pd.DataFrame, panel: dict) -> pd.Series:
    from .experiments import add_forward_returns
    return add_forward_returns(X[[]].assign(_=0), panel, (H,))[f"fwd{H}"]


def train(X: pd.DataFrame, feats: list[str], panel: dict, progress=print, evaluate: bool = True) -> SwingBundle:
    """X: model v3 pre-open training frame (from model_v3.build_frame)."""
    from .evaluation import walk_forward_test
    from .swing import simulate
    X = X.copy()
    X[f"fwd{H}"] = forward_return(X, panel)
    fwd = X[f"fwd{H}"]
    rel = fwd - fwd.groupby(level="date").transform("mean")
    res = {}
    if evaluate:
        progress("hold ideas: walk-forward test (20-session holds, 2 years)")
        sc, P = walk_forward_test(X, feats, rel, mode="preopen", ret_col=f"fwd{H}", embargo=H, log=progress)
        res = {"evaluated_at_ist": datetime.now(IST).isoformat(), "rank_ic": sc["rank_ic"],
               "rank_ic_tstat": sc["rank_ic_tstat"], "quarters_ic_above_003": sum(v > 0.03 for v in sc["rank_ic_by_quarter"].values()),
               "quarters": len(sc["rank_ic_by_quarter"]), "simulation": simulate(P, H, 10),
               "win_rate_by_rank": win_rate_by_rank(P),
               "target_stop_top1": _bucket_target_stop(P, panel),
               "test_period": [str(P.index.get_level_values("date").min().date()), str(P.index.get_level_values("date").max().date())]}
    V = valid_rows(X, "preopen")
    V = V[fwd.reindex(V.index).notna()]
    progress(f"hold ideas: fitting on {len(V):,} rows")
    rank_m = fit_model(V, "preopen", "gbm", y_override=rel.loc[V.index], features=feats)
    prob_m = fit_model(V, "preopen", "gbm", y_override=fwd.loc[V.index], features=feats)
    d = V.index.get_level_values("date")
    return SwingBundle(features=feats, rank_model=rank_m, prob_model=prob_m,
                       universe_mean=float(fwd.loc[V.index].groupby(level="date").mean().mean()),
                       version=f"swing{H}-{d.max():%Y%m%d}", evaluation=res)


def save(b: SwingBundle) -> None:
    joblib.dump(b, settings.models_dir / "swing_active.joblib")


def load() -> SwingBundle | None:
    p = settings.models_dir / "swing_active.joblib"
    try:
        return joblib.load(p) if p.exists() else None
    except Exception as e:
        log.warning("could not load hold-ideas model: %s", e)
        return None


# Plain-language names for the model's inputs (feature name without the "r_" ranked-vs-other-shares prefix).
PLAIN = {
    "f_r1": "yesterday's price move", "f_r2": "last 2 days' price move", "f_r3": "last 3 days' price move",
    "f_r5": "last week's price move", "f_r10": "last 2 weeks' price move", "f_r20": "last month's price move",
    "f_sma5_gap": "price vs its 5-day average", "f_sma20_gap": "price vs its 20-day average",
    "f_sma50_gap": "price vs its 50-day average (medium-term trend)", "f_macd": "trend strength (MACD)",
    "f_macd_hist": "trend turning (MACD histogram)", "f_rsi14": "RSI (how much it rose recently)",
    "f_vol10": "price swings in the last 2 weeks", "f_vol20": "price swings in the last month",
    "f_vol_ratio": "price swings getting bigger or smaller", "f_atr14_pct": "daily price range",
    "f_dist_high20": "distance from its 1-month high", "f_dist_low20": "distance from its 1-month low",
    "f_relvol1": "yesterday's trading volume", "f_relvol5": "last week's trading volume",
    "f_log_tv20": "how heavily it is traded (liquidity)", "f_up_days10": "number of up days in the last 2 weeks",
    "f_gap": "yesterday's opening gap", "f_intraday": "yesterday's open-to-close move", "f_range": "yesterday's high-low range",
    "f_clv": "where it closed in yesterday's range", "x_rs5": "last week's move vs NIFTY",
    "fl_deliv": "delivery % (real buying, not intraday)", "fl_deliv_rel": "delivery % vs its usual level",
    "fl_deliv_rank": "delivery % vs other shares", "fl_accum": "high-delivery buying or selling",
    "fl_trades_spike": "number of trades vs usual",
    "s_sec_r1": "its sector's move yesterday", "s_sec_r5": "its sector's move last week",
    "s_rel_sec_r1": "yesterday's move vs its sector", "s_rel_sec_r5": "last week's move vs its sector",
    "s_sec_rank_r1": "its sector's strength yesterday", "s_sec_rank_r5": "its sector's strength last week",
    "s_sec_breadth": "how many shares in its sector rose",
}
FLAGS = {  # yes/no inputs: only the "yes" meaning is shown
    "m_nsei_above_sma50": ("NIFTY is in an uptrend (above its 50-day average)",
                           "NIFTY is in a downtrend; in the past, shares like this one held up better than others then"),
    "fo_long_buildup": ("F&O: long build-up (big traders betting on a rise)", None),
    "fo_short_buildup": ("F&O: short build-up (big traders betting on a fall)", None),
    "fo_short_cover": ("F&O: short covering", None), "fo_long_unwind": ("F&O: long unwinding", None),
    "fo_is_fno": ("an F&O share (large, well-tracked company)", "not an F&O share"),
}


def plain_reason(f: dict) -> str:
    """'price vs its 50-day average: higher than most shares' from a contributions() entry."""
    key, val = f.get("feature", ""), f.get("value")
    if key in FLAGS:
        yes, no = FLAGS[key]
        return (yes if (val or 0) > 0.5 else no) or f["label"]
    if key.startswith("ev_"):
        return f["label"].capitalize()
    ranked = key.startswith("r_")
    name = PLAIN.get(key[2:] if ranked else key)
    if name is None:
        return f["label"]
    if val is not None and (ranked or key == "fl_deliv_rank"):            # ranks centred on 0
        return f"{name}: {'higher' if val > 0 else 'lower'} than most shares"
    if val is not None and key.startswith("s_sec_rank"):                    # ranks from 0 (weakest) to 1 (strongest)
        return f"{name}: {'among the strongest' if val >= 0.5 else 'among the weakest'} sectors"
    return name


def write_report(V: pd.DataFrame, rows_by_ticker: dict, target: str, generated_at: str) -> dict | None:
    """Hold-ideas list from the same live rows as the pre-open report. Saved to latest_swing_report.json."""
    b = load()
    if b is None or V.empty:
        return None
    from . import market_calendar as cal
    p = b.predict(V)
    reasons = b.rank_model.contributions(V)            # per row: features pushing the forecast up / down
    # Sell date: H trading sessions after the buy day (weekends and NSE holidays skipped).
    hol = cal.holidays()
    exit_day = pd.Timestamp(target).date()
    for _ in range(H):
        exit_day = cal.next_trading_day(exit_day, hol)
    out = []
    for i, ((_, t), r) in enumerate(p.iterrows()):
        base = rows_by_ticker.get(t)
        if not base or base.get("rank") is None:          # same data-quality gate as the daily report
            continue
        price = base["previous_close"]
        out.append({"symbol": base["symbol"], "name": base["name"], "yahoo_symbol": t, "sector": base.get("sector"),
                    "price": price, "expected_pct": round(r["exp_ret"] * 100, 2),
                    "expected_change_inr": round(price * r["exp_ret"], 2), "expected_price": round(price * (1 + r["exp_ret"]), 2),
                    "low_price": round(price * (1 + r["lo"]), 2), "high_price": round(price * (1 + r["hi"]), 2),
                    "relative_pct": round(r["relative"] * 100, 2), "prob_gain": round(float(r["prob"]), 3),
                    "events": base.get("events", []), "score": float(r["relative"]),
                    "helped_by": [plain_reason(f) for f in reasons[i].get("supporting", [])[:3]],
                    "held_back_by": [plain_reason(f) for f in reasons[i].get("opposing", [])[:2]]})
    out.sort(key=lambda x: -x["score"])
    from .target_stop import STOP, TARGET
    add_history(out)
    buckets = b.evaluation.get("win_rate_by_rank") or []
    n = len(out)
    for i, x in enumerate(out, 1):
        x["rank"] = i
        pr = 1 - (i - 1) / n if n else 0
        bk = next((bk for bk in buckets if pr > bk["from_pct"]), None)
        if bk:
            x["past_win_rate"], x["past_avg_pct"], x["rank_group"] = round(bk["win_rate"], 3), round(bk["avg_pct"], 2), bk["bucket"]
    rep = {"generated_at_ist": generated_at, "forecast_session": target, "hold_sessions": H, "model_version": b.version,
           "buy_day": target, "sell_day": str(exit_day), "target_pct": TARGET * 100, "stop_pct": STOP * 100,
           "entry": "buy at the close of the forecast day (around 15:25-15:30)", "exit": f"sell at the close {H} trading days later",
           "evaluation": b.evaluation, "rows": out}
    FILE.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    from .swing_check import archive
    archive(rep)
    return rep


def add_history(rows: list[dict]) -> None:
    """Each share's own 5-year replay: +5% target vs -5% stop, and plain buy-hold-sell over H sessions."""
    from . import providers
    from .target_stop import outcomes, summary
    for x in rows:
        try:
            x["target_stop"] = summary(outcomes(providers.read_cached_daily(x["yahoo_symbol"])))
        except Exception:
            x["target_stop"] = None


def latest() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "none", "message": "No hold ideas yet. They are made with the 09:00 report."}

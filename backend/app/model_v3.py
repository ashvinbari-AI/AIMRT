"""Model v3: the strategies that passed the walk-forward backtest (backend/backtest.py), used for live reports.

Three models per mode, all trained on point-in-time features:
  rank model    GBM; target = share's return minus the average share's return (S1). Decides the ranking.
                Pre-open: close vs previous close. Post-open (S8): open to close.
  prob model    GBM; target = raw return. Gives prob_positive = P(close > previous close) and the price range (S9).
  market model  Ridge on overnight global cues; forecasts NIFTY's move (S3). Turns the relative forecast into an
                up/down call: expected return = relative forecast + market forecast.

Features: per-day ranked technicals (S1), NSE events (S2), global cues and each share's beta to them (S3), sector
strength (S4), delivery % (S5), F&O open interest (S6); post-open adds today's opening gap (S8).
Rejected in the backtest and therefore not used: isotonic/stacked re-calibration (worse Brier than Platt),
GBM + linear blend (worse top-k), NIFTY instead of average share as the S1 benchmark (weaker ranking).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import providers
from .config import IST, settings
from .evaluation import walk_forward_test
from .features import FEATURE_LABELS, MARKET_FEATURES, POSTOPEN_FEATURES, build_features
from .modeling import FittedModel, fit_model, round_trip_cost_pct, valid_rows
from .signals.events import EVENT_FEATURES, add_event_features, load_events
from .signals.flow import FLOW_FEATURES, add_flow_features
from .signals.fno import FNO_FEATURES, add_fno_features
from .signals.global_cues import CUES, add_global_features, nifty_frame
from .signals.relative import add_daily_ranks, universe_excess_target
from .signals.sectors import SECTOR_FEATURES, add_sector_features

log = logging.getLogger("imi.v3")
EVENTS_START = date(2021, 10, 1)

EVENT_TEXT = {
    "ev_res_overnight": "Quarterly results published after the previous close",
    "ev_res_prev_day": "Quarterly results published during the previous session",
    "ev_res_today": "Results board meeting scheduled today",
    "ev_res_tomorrow": "Results due next session",
    "ev_order": "Order win announced",
    "ev_rating_up": "Credit rating upgraded",
    "ev_rating_down": "Credit rating downgraded",
    "ev_penalty": "Regulatory action / penalty / litigation filing",
    "ev_takeover": "Takeover-code (SAST) disclosure",
    "ev_deal": "Merger / acquisition / buyback filing",
    "ev_price_query": "Exchange query on price or volume movement",
}

# Readable names for the factor explanations.
FEATURE_LABELS.update({f"r_{k}": f"{v} (vs other shares)" for k, v in list(FEATURE_LABELS.items())})
FEATURE_LABELS.update({
    **{k: v.lower() for k, v in EVENT_TEXT.items()}, "ev_res_recent5": "results in the last week",
    "ev_material_overnight": "number of overnight filings",
    "g_spx_r1": "S&P 500 overnight", "g_ixic_r1": "Nasdaq overnight", "g_crude_r1": "crude oil overnight",
    "g_usdinr_r1": "USD/INR overnight", "g_us10y_r1": "US 10-year yield change", "g_gold_r1": "gold overnight",
    "g_copper_r1": "copper overnight", "g_silver_r1": "silver overnight", "g_vix_r1": "India VIX change",
    "gb_ixic": "share's sensitivity to Nasdaq x last night", "gb_crude": "share's sensitivity to crude x last night",
    "gb_usdinr": "share's sensitivity to USD/INR x last night", "gb_us10y": "share's sensitivity to US yields x last night",
    "gb_copper": "share's sensitivity to copper x last night", "gb_gold": "share's sensitivity to gold x last night",
    "s_sec_r1": "sector's previous-session return", "s_sec_r5": "sector's 5-session return",
    "s_rel_sec_r1": "return vs own sector (1 day)", "s_rel_sec_r5": "return vs own sector (5 days)",
    "s_sec_rank_r1": "sector strength rank (1 day)", "s_sec_rank_r5": "sector strength rank (5 days)",
    "s_sec_breadth": "share of sector stocks that rose",
    "fl_deliv": "delivery %", "fl_deliv_rel": "delivery % vs its 20-day average", "fl_deliv_rank": "delivery % vs other shares",
    "fl_accum": "high-delivery buying / selling", "fl_trades_spike": "number of trades vs 20-day average",
    "fo_is_fno": "F&O stock", "fo_oi_chg_pct": "futures open-interest change", "fo_long_buildup": "long build-up",
    "fo_short_buildup": "short build-up", "fo_short_cover": "short covering", "fo_long_unwind": "long unwinding",
    "fo_pcr": "put-call ratio", "fo_pcr_chg": "put-call ratio change",
})


# ----------------------------------------------------------------------------- features
def market_data(market: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """Benchmarks + global cue series from the daily cache."""
    out = dict(market or {})
    out.update({k: v for k, v in providers.load_panel(list(CUES)).items() if k not in out})
    return out


def build_frame(panel: dict, market: dict, mode: str, target_date=None, live_open=None, live_nsei_open=None,
                events_from: date | None = None) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Feature frame for training (target_date None) or one live session. Returns (X, features, market rows)."""
    X = build_features(panel, market, mode=mode, target_date=target_date, live_open=live_open,
                       live_nsei_open=live_nsei_open)
    X, feats = add_daily_ranks(X)
    feats = feats + MARKET_FEATURES
    if mode == "postopen":
        X, ranked_open = add_daily_ranks(X, ["o_gap_open", "o_gap_open_atr", "o_rel_gap"])
        feats += ranked_open + POSTOPEN_FEATURES
    X, gfeats = add_global_features(X, market)
    end = X.index.get_level_values("date").max().date()
    start = events_from or EVENTS_START
    X = add_event_features(X, load_events(start, end), coverage_start=pd.Timestamp(start) + pd.Timedelta(days=7))
    X = add_sector_features(X)
    X = add_flow_features(X)
    X = add_fno_features(X)
    feats += gfeats + EVENT_FEATURES + SECTOR_FEATURES + FLOW_FEATURES + FNO_FEATURES
    M = nifty_frame(X, _nifty_target(market, mode), extra=["o_nsei_gap_open"] if mode == "postopen" else None)
    return X, feats, M


def _nifty_target(market: dict, mode: str) -> pd.Series:
    n = market["^NSEI"]
    c = n["Close"].astype(float)
    return (c / n["Open"].astype(float) - 1) if mode == "postopen" else c.pct_change(fill_method=None)


def rank_target(X: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "postopen":
        oc = X["oc_ret"].where(X["oc_ret"].abs() <= 0.35)
        return oc - oc.groupby(level="date").transform("mean")
    return universe_excess_target(X)


# ----------------------------------------------------------------------------- bundle
@dataclass
class V3Bundle:
    mode: str
    features: list[str]
    rank_model: FittedModel
    prob_model: FittedModel
    market_model: object
    market_features: list[str]
    version: str = ""
    model_type: str = "v3"
    train_start: str = ""
    train_end: str = ""
    n_rows: int = 0
    evaluation: dict = field(default_factory=dict)

    def predict(self, V: pd.DataFrame, M_today: pd.DataFrame) -> pd.DataFrame:
        """V: valid live rows for one session; M_today: that session's market-model row."""
        rk = self.rank_model.predict(V)
        pb = self.prob_model.predict(V)
        mkt = float(self.market_model.predict(M_today[self.market_features])[0]) if len(M_today) else 0.0
        rel = rk["exp_ret"]
        move = rel + mkt                                   # pre-open: vs previous close; post-open: from the open
        if self.mode == "postopen":
            gap = V["o_gap_open"].astype(float).fillna(0.0)
            exp_ret = (1 + gap) * (1 + move) - 1
            from_open = move
        else:
            exp_ret, from_open = move, pd.Series(np.nan, index=V.index)
        vol = V["f_vol20"].astype(float).fillna(self.prob_model.vol_fallback).clip(lower=0.003)
        q0, q1 = self.prob_model.resid_q
        out = pd.DataFrame({"exp_ret": exp_ret, "from_open": from_open, "relative": rel, "market": mkt,
                            "prob": pb["prob"], "prob_raw": pb["prob_raw"],
                            "lo": exp_ret + q0 * vol, "hi": exp_ret + q1 * vol}, index=V.index)
        out["risk_adj"] = out["exp_ret"] / (out["hi"] - out["lo"]).clip(lower=1e-4)
        out["rank_score"] = rel
        return out

    def contributions(self, V: pd.DataFrame) -> list[dict]:
        return self.rank_model.contributions(V)


def _fit_market(M: pd.DataFrame, feats: list[str]):
    M = M.dropna(subset=["y"])
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0)).fit(M[feats], M["y"])


# ----------------------------------------------------------------------------- status
def intraday_check(P: pd.DataFrame, mode: str, k: int = 10, sessions: int = 55) -> dict:
    """Top-k picks of the last ~55 walk-forward sessions, priced with real 5-minute bars (Yahoo keeps 60 days).

    Yahoo's daily Open often differs from the first traded price (median 0.3% on the post-open picks, biased low), so
    a daily-bar backtest can "buy" at prices that never traded. Entry here: the 09:15 bar's open (pre-open report) or
    the 09:20 price (post-open report); exit: the last 5-minute bar's close."""
    dates = sorted(P.index.get_level_values("date").unique())[-sessions:]
    sub = P[P.index.get_level_values("date").isin(dates)]
    top = sub[sub["pred"].groupby(level="date").rank(ascending=False, method="first") <= k]
    try:
        bars = providers.YahooProvider().intraday(sorted(top.index.get_level_values("ticker").unique()), "5m", "60d")
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}
    rets = []
    for d, t in top.index:
        b = bars.get(t)
        day = b[b.index.date == d.date()] if b is not None else None
        if day is None or len(day) < 3 or day.index[0].strftime("%H:%M") != "09:15":
            continue
        entry = day["Close"].iloc[0] if mode == "postopen" else day["Open"].iloc[0]
        rets.append((d, day["Close"].iloc[-1] / entry - 1))
    if not rets:
        return {"ok": False, "error": "no intraday bars"}
    daily = pd.DataFrame(rets, columns=["date", "r"]).groupby("date")["r"].mean() - round_trip_cost_pct()
    return {"ok": True, "sessions": int(len(daily)), "net_per_day_pct": float(daily.mean() * 100),
            "win_days": float((daily > 0).mean()), "entry": "09:20 price" if mode == "postopen" else "09:15 open"}


def v3_status(rank_res: dict, trade: dict, intraday: dict | None = None) -> str:
    """Walk-forward verdict. 'tradeable' needs ranking skill that is consistent across quarters AND money after costs,
    both in the daily-bar simulation and when re-priced with real intraday entry prices."""
    q = list((rank_res.get("rank_ic_by_quarter") or {}).values())
    consistent = bool(q) and np.mean([v > 0.03 for v in q]) >= 0.8 and rank_res.get("rank_ic", 0) > 0.03
    decile_ok = rank_res.get("top_decile_vs_universe_pct", 0) > 0
    net_ok = (trade.get("net_per_day_pct") or -1) > 0 and (trade.get("recent_net_per_day_pct") or -1) > 0         and bool(intraday and intraday.get("ok") and intraday["net_per_day_pct"] > 0)
    if consistent and decile_ok and net_ok:
        return "tradeable"
    if rank_res.get("rank_ic", 0) > 0.02 and decile_ok:
        return "forecast_skill_not_tradeable"
    if rank_res.get("rank_ic", 0) > 0:
        return "experimental_no_demonstrated_edge"
    return "insufficient_evidence"


def _trade_sim(P: pd.DataFrame, X: pd.DataFrame, k: int = 10) -> dict:
    """Top-k by forecast, bought at the open and sold at the close, minus estimated costs."""
    oc = X["oc_ret"].reindex(P.index)
    top = P["pred"].groupby(level="date").rank(ascending=False, method="first") <= k
    daily = oc[top].groupby(level="date").mean() - round_trip_cost_pct()
    recent = daily.iloc[-63:]
    return {"k": k, "net_per_day_pct": float(daily.mean() * 100), "win_days": float((daily > 0).mean()),
            "recent_net_per_day_pct": float(recent.mean() * 100), "sessions": int(len(daily)),
            "note": "daily bars: entry at Yahoo's daily Open, which is often not a traded price; see intraday_check"}


# ----------------------------------------------------------------------------- training
def train(mode: str, panel: dict, market: dict, progress=print, evaluate: bool = True) -> tuple[V3Bundle, dict]:
    market = market_data(market)
    progress(f"v3 {mode}: building features")
    X, feats, M = build_frame(panel, market, mode)
    today = pd.Timestamp(datetime.now(IST).date())
    X = X[X.index.get_level_values("date") < today]
    y_rank = rank_target(X, mode)
    mfeats = [c for c in M.columns if c != "y"]
    res = {}
    if evaluate:
        progress(f"v3 {mode}: walk-forward test of the ranking model")
        ret_col = "oc_ret" if mode == "postopen" else "target_ret"
        rank_res, P = walk_forward_test(X, feats, y_rank, mode=mode, ret_col=ret_col, log=progress)
        progress(f"v3 {mode}: walk-forward test of the probability model")
        prob_res, _ = walk_forward_test(X, feats, None, mode=mode, log=progress)
        P.reset_index().to_csv(settings.backtests_dir / f"v3_{mode}_predictions.csv.gz", index=False, compression="gzip")
        trade = _trade_sim(P, X)
        progress(f"v3 {mode}: re-pricing recent picks with real intraday prices")
        intraday = intraday_check(P, mode)
        status = v3_status(rank_res, trade, intraday)
        res = {"status": status, "evaluated_at_ist": datetime.now(IST).isoformat(), "intraday_check": intraday, "rank_model": rank_res, "prob_model": {k: prob_res[k] for k in
               ("brier", "baseline_brier", "brier_skill", "updown_hit_rate", "prob_spread_p10_p90")},
               "trade_simulation": trade}
    V = valid_rows(X, mode)
    y = y_rank.reindex(V.index)
    Vr = V[y.notna()]
    progress(f"v3 {mode}: fitting production models on {len(V):,} rows")
    rank_m = fit_model(Vr, mode, "gbm", y_override=y.loc[Vr.index], features=feats)
    prob_m = fit_model(V, mode, "gbm", features=feats)
    M_tr = M[M.index < today]
    mkt_m = _fit_market(M_tr, mfeats)
    dates = V.index.get_level_values("date")
    h = hashlib.sha1(json.dumps([mode, str(dates.max()), len(V), len(feats)]).encode(), usedforsecurity=False).hexdigest()[:6]
    b = V3Bundle(mode=mode, features=feats, rank_model=rank_m, prob_model=prob_m, market_model=mkt_m,
                 market_features=mfeats, version=f"{mode}-v3-{dates.max():%Y%m%d}-{h}",
                 train_start=str(dates.min().date()), train_end=str(dates.max().date()), n_rows=int(len(V)), evaluation=res)
    return b, res


def refit(mode: str, panel: dict, market: dict, progress=print) -> V3Bundle | None:
    """Daily learning step: refit the three models on all data including the latest session, keeping the last full
    walk-forward evaluation and status (those are only recomputed by the weekly full training). ~5-10 minutes."""
    from .modeling import load_active
    old, run = load_active(mode)
    if old is None or getattr(old, "model_type", "") != "v3":
        return None
    b, _ = train(mode, panel, market, progress=progress, evaluate=False)
    res = old.evaluation or (run or {}).get("metrics") or {}
    b.evaluation = res
    save(b, res, write_evaluation=False)
    return b


def save(b: V3Bundle, res: dict, write_evaluation: bool = True) -> str:
    from . import db
    path = settings.models_dir / f"{b.version}.joblib"
    status = res.get("status", "insufficient_evidence")
    joblib.dump({"model": b, "policy": "relative_return", "status": status}, path)
    with db.session() as con:
        con.execute("UPDATE model_runs SET is_active=0 WHERE horizon=?", (b.mode,))
    db.insert("model_runs", {"version": b.version, "horizon": b.mode, "model_type": "v3",
                             "trained_at_ist": datetime.now(IST).isoformat(), "train_start": b.train_start,
                             "train_end": b.train_end, "n_rows": b.n_rows, "features": b.features,
                             "metrics": res, "status": status, "artifact_path": str(path), "is_active": 1}, replace=True)
    if write_evaluation:
        (settings.backtests_dir / f"v3_{b.mode}_latest.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return str(path)

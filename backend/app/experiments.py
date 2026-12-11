"""Strategy experiments for backend/backtest.py.

Each experiment's `build()` returns (X, features, target, market_pred):
  X           feature frame indexed by (date, ticker), from features.build_features plus signal modules
  features    columns the model may use
  target      per-row training target (None = raw close-to-close return)
  market_pred optional per-date NIFTY forecast used to turn an excess-return forecast into an up/down call
"""
from __future__ import annotations

import pickle
from datetime import datetime
from functools import lru_cache

import pandas as pd

from . import pipeline
from .config import IST, settings
from .features import FEATURE_SETS, build_features

CACHE = settings.data_dir / "cache_research"


@lru_cache(maxsize=4)
def base_frame(mode: str = "preopen") -> tuple[pd.DataFrame, dict]:
    """Point-in-time feature frame for completed sessions only (today's unfinished bar is dropped).
    Cached on disk per last-session date because building it for ~800 stocks takes a minute or two."""
    panel, market = pipeline.load_data()
    today = pd.Timestamp(datetime.now(IST).date())
    done = pd.Timestamp(datetime.now(IST).date()) if datetime.now(IST).hour >= 16 else today - pd.Timedelta(days=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"X_{mode}_{done.date()}.pkl"
    if f.exists():
        X = pickle.loads(f.read_bytes())
    else:
        X = build_features(panel, market, mode=mode)
        X = X[X.index.get_level_values("date") <= done]
        for old in CACHE.glob(f"X_{mode}_*.pkl"):
            old.unlink()
        f.write_bytes(pickle.dumps(X))
    return X, market


def nifty_returns(market: dict) -> pd.Series:
    """NIFTY 50 close-to-close return per date (the same-day market move the excess target subtracts)."""
    c = market["^NSEI"]["Close"].astype(float)
    return c.pct_change(fill_method=None)


# ----------------------------------------------------------------------------- experiments
def exp_baseline():
    """The model in production today: GBM, technical + market features, raw return target."""
    X, _ = base_frame("preopen")
    return X, FEATURE_SETS["preopen"], None, None


REGISTRY = {
    "baseline": {"title": "Current model (GBM, raw return target, technical + market features)", "build": exp_baseline},
}


# ----------------------------------------------------------------------------- strategy 1
def exp_s1():
    """Excess-return target; stock features ranked per day; market features kept as-is (same for every stock)."""
    from .features import MARKET_FEATURES
    from .signals.relative import add_daily_ranks, excess_target
    X, market = base_frame("preopen")
    X, ranked = add_daily_ranks(X)
    return X, ranked + MARKET_FEATURES, excess_target(X, nifty_returns(market)), None


def exp_s1_raw():
    """Excess-return target with the original (un-normalised) features, to isolate the effect of ranking."""
    from .signals.relative import excess_target
    X, market = base_frame("preopen")
    return X, FEATURE_SETS["preopen"], excess_target(X, nifty_returns(market)), None


REGISTRY.update({
    "s1": {"title": "S1: excess return vs NIFTY + per-day ranked features", "build": exp_s1},
    "s1_raw": {"title": "S1 variant: excess return target, original features", "build": exp_s1_raw},
})


def exp_s1_univ():
    """Like s1, but the target is the return relative to the average share (not NIFTY)."""
    from .features import MARKET_FEATURES
    from .signals.relative import add_daily_ranks, universe_excess_target
    X, _ = base_frame("preopen")
    X, ranked = add_daily_ranks(X)
    return X, ranked + MARKET_FEATURES, universe_excess_target(X), None


REGISTRY["s1_univ"] = {"title": "S1 variant: return vs average share + ranked features", "build": exp_s1_univ}


# ----------------------------------------------------------------------------- shared building blocks
def s1_frame(mode: str = "preopen"):
    """The accepted Strategy-1 setup: features ranked per day + market features, target = return vs average share.
    Post-open (S8): adds today's opening-gap features and predicts the open-to-close move vs the average share."""
    from .features import MARKET_FEATURES, POSTOPEN_FEATURES
    from .signals.relative import add_daily_ranks, universe_excess_target
    X, market = base_frame(mode)
    X, ranked = add_daily_ranks(X)
    if mode == "postopen":
        X, ranked_open = add_daily_ranks(X, ["o_gap_open", "o_gap_open_atr", "o_rel_gap"])
        oc = X["oc_ret"].where(X["oc_ret"].abs() <= 0.35)
        target = (oc - oc.groupby(level="date").transform("mean")).rename("universe_excess_oc")
        return X, ranked + ranked_open + MARKET_FEATURES + POSTOPEN_FEATURES, target, market
    return X, ranked + MARKET_FEATURES, universe_excess_target(X), market


def market_model_preds(M: pd.DataFrame, feats: list[str], test_days: int = 500, step: int = 63,
                       report: dict | None = None) -> pd.Series:
    """Walk-forward forecast of NIFTY's same-session return, one row per session.
    Ridge regression on standardised cues: ~1,000 daily rows are too few for boosting trees."""
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    M = M.dropna(subset=["y"])
    dates = M.index[-test_days:]
    out = []
    for i in range(0, len(dates), step):
        block = dates[i:i + step]
        tr, te = M[M.index < block[0]], M.loc[block]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0)).fit(tr[feats], tr["y"])
        out.append(pd.Series(m.predict(te[feats]), index=te.index))
    p = pd.concat(out)
    if report is not None:
        y = M.loc[p.index, "y"]
        report.update({"market_hit_rate": float((np.sign(p) == np.sign(y)).mean()),
                       "market_always_up_hit_rate": float((y > 0).mean()),
                       "market_corr": float(p.corr(y))})
    return p


# ----------------------------------------------------------------------------- strategy 2
def exp_s2():
    """S1 + NSE events (results timing, announcement types)."""
    from .signals.events import EVENT_FEATURES, add_event_features, load_events
    X, feats, target, _ = s1_frame()
    start = pd.Timestamp("2021-10-01")
    ev = load_events(start.date(), X.index.get_level_values("date").max().date())
    X = add_event_features(X, ev, coverage_start=start + pd.Timedelta(days=7))
    return X, feats + EVENT_FEATURES, target, None


# ----------------------------------------------------------------------------- strategy 3
def global_market():
    from . import providers
    from .signals.global_cues import CUES
    return providers.load_panel(list(CUES))


def exp_s3():
    """S1 + overnight global cues (raw cue moves + each share's past beta x cue) + NIFTY direction model."""
    from .signals.global_cues import add_global_features, nifty_frame
    X, feats, target, market = s1_frame()
    X, gfeats = add_global_features(X, global_market())
    M = nifty_frame(X, nifty_returns(market))
    mfeats = [c for c in M.columns if c != "y"]
    rep = {}
    mp = market_model_preds(M, mfeats, report=rep)
    print("  market model:", {k: round(v, 4) for k, v in rep.items()})
    # Excess vs the average share + forecast of the average share's move (NIFTY forecast is the closest proxy).
    return X, feats + gfeats, target, mp


def exp_s3_market_only():
    """S1 stock model unchanged; only the up/down call comes from the global-cue NIFTY model."""
    from .signals.global_cues import add_global_features, nifty_frame
    X, feats, target, market = s1_frame()
    X, _ = add_global_features(X, global_market())
    M = nifty_frame(X, nifty_returns(market))
    rep = {}
    mp = market_model_preds(M, [c for c in M.columns if c != "y"], report=rep)
    print("  market model:", {k: round(v, 4) for k, v in rep.items()})
    return X, feats, target, mp


REGISTRY.update({
    "s2": {"title": "S1 + S2: NSE results timing and announcement types", "build": exp_s2},
    "s3": {"title": "S1 + S3: global cues as stock features + NIFTY direction model", "build": exp_s3},
    "s3_mkt": {"title": "S1 + S3 market model only (up/down call)", "build": exp_s3_market_only},
})


# ----------------------------------------------------------------------------- strategy 4
def s3_frame(mode: str = "preopen"):
    """Accepted so far: S1 + S3 (global cue features and NIFTY direction model)."""
    from .signals.global_cues import add_global_features, nifty_frame
    X, feats, target, market = s1_frame(mode)
    X, gfeats = add_global_features(X, global_market())
    if mode == "postopen":   # NIFTY's open-to-close move, knowing its opening gap
        n = market["^NSEI"]
        M = nifty_frame(X, (n["Close"] / n["Open"] - 1).astype(float), extra=["o_nsei_gap_open"])
    else:
        M = nifty_frame(X, nifty_returns(market))
    mp = market_model_preds(M, [c for c in M.columns if c != "y"])
    return X, feats + gfeats, target, mp


def exp_s4():
    """S1 + S3 + sector strength."""
    from .signals.sectors import SECTOR_FEATURES, add_sector_features
    X, feats, target, mp = s3_frame()
    X = add_sector_features(X)
    return X, feats + SECTOR_FEATURES, target, mp


REGISTRY["s4"] = {"title": "S1 + S3 + S4: sector strength", "build": exp_s4}


# ----------------------------------------------------------------------------- accepted so far, combined
def accepted_frame(mode: str = "preopen"):
    """Everything kept so far: S1 (target + ranks) + S2 (events) + S3 (global cues, market model) + S4 (sectors)."""
    from .signals.events import EVENT_FEATURES, add_event_features, load_events
    from .signals.sectors import SECTOR_FEATURES, add_sector_features
    X, feats, target, mp = s3_frame(mode)
    start = pd.Timestamp("2021-10-01")
    X = add_event_features(X, load_events(start.date(), X.index.get_level_values("date").max().date()),
                           coverage_start=start + pd.Timedelta(days=7))
    X = add_sector_features(X)
    return X, feats + EVENT_FEATURES + SECTOR_FEATURES, target, mp


REGISTRY["s1234"] = {"title": "Accepted: S1 + S2 + S3 + S4", "build": accepted_frame}


# ----------------------------------------------------------------------------- strategy 5
def exp_s5(mode: str = "preopen"):
    """Accepted (S1-S4) + delivery % and trade-count flow."""
    from .signals.flow import FLOW_FEATURES, add_flow_features
    X, feats, target, mp = accepted_frame(mode)
    return add_flow_features(X), feats + FLOW_FEATURES, target, mp


REGISTRY["s5"] = {"title": "S1-S4 + S5: delivery % and trade-count flow", "build": exp_s5}


# ----------------------------------------------------------------------------- strategy 6
def exp_s6(mode: str = "preopen"):
    """Accepted so far (S1-S5) + F&O open interest, buildup type and put-call ratio."""
    from .signals.fno import FNO_FEATURES, add_fno_features
    X, feats, target, mp = exp_s5(mode)
    return add_fno_features(X), feats + FNO_FEATURES, target, mp


REGISTRY["s6"] = {"title": "S1-S5 + S6: F&O OI change, buildup type, put-call ratio", "build": exp_s6}


# ----------------------------------------------------------------------------- strategy 9
def exp_s9_prob():
    """Accepted features, but trained on the raw up/down target: tests whether P(up) improves over the current model."""
    X, feats, _, _ = accepted_frame()
    return X, feats, None, None


def exp_s9_linear():
    """Accepted setup with a linear model (Ridge + logistic) instead of GBM, for a GBM+linear rank blend."""
    return accepted_frame()


REGISTRY.update({
    "s9_prob": {"title": "S9: accepted features, raw up/down target (probability model)", "build": exp_s9_prob},
    "s9_lin": {"title": "S9: accepted setup, linear model (for the GBM+linear blend)", "build": exp_s9_linear,
               "model_type": "linear"},
})


# ----------------------------------------------------------------------------- strategy 8
def exp_s8_old():
    """The current post-open model (09:20, raw return target), scored on the open-to-close move."""
    X, _ = base_frame("postopen")
    return X, FEATURE_SETS["postopen"], X["oc_ret"].where(X["oc_ret"].abs() <= 0.35), None


REGISTRY.update({
    "s8_old": {"title": "Current post-open model (open-to-close target)", "build": exp_s8_old, "mode": "postopen",
               "ret": "oc_ret"},
    "s8": {"title": "S1-S6 in post-open mode: open-to-close move vs average share", "build": lambda: exp_s6("postopen"),
           "mode": "postopen", "ret": "oc_ret"},
})


def exp_final_prob():
    """S9 probability model on the final feature set (S1-S6), raw up/down target -> prob_positive."""
    X, feats, _, _ = exp_s6()
    return X, feats, None, None


REGISTRY["final_prob"] = {"title": "S9: P(close > previous close) on S1-S6 features", "build": exp_final_prob}


# ----------------------------------------------------------------------------- swing (hold for several days)
def add_forward_returns(X: pd.DataFrame, panel: dict, horizons=(5, 10, 20)) -> pd.DataFrame:
    """fwd{H}: return from the close of session t to the close H sessions later (split/dividend adjusted).
    Entry at t's close is a price a trader can actually get (the official close is a VWAP of the last 30 minutes)."""
    from .features import adjusted
    X = X.copy()
    for H in horizons:
        parts = []
        for t, raw in panel.items():
            c = adjusted(raw.sort_index())["Close"]
            parts.append(((c.shift(-H) / c) - 1).rename(t))
        W = pd.concat(parts, axis=1)
        s = W.stack()
        s.index.names = ["date", "ticker"]
        X[f"fwd{H}"] = s.reindex(X.index).where(lambda v: v.abs() <= 1.0)
    return X


def swing_experiment(H: int):
    """S1-S6 features at the morning of t; target = H-day return from t's close, relative to the average share."""
    X, feats, _, _ = exp_s6("preopen")
    panel, _ = pipeline.load_data()
    X = add_forward_returns(X, panel, (H,))
    fwd = X[f"fwd{H}"]
    target = (fwd - fwd.groupby(level="date").transform("mean")).rename(f"rel_fwd{H}")
    return X, feats, target, None


REGISTRY.update({f"swing{H}": {"title": f"Swing: hold {H} sessions (close to close), vs average share",
                               "build": (lambda H=H: swing_experiment(H)), "ret": f"fwd{H}", "embargo": H}
                 for H in (5, 10, 20)})

# Tried and rejected (2026-10-31): RRG sector-rotation features (RS-Ratio / RS-Momentum vs NIFTY) on swing20 made
# every metric worse (IC 0.010 -> 0.002, 2-year total +49% -> +37%); results kept in data/backtests/research/swing20_rrg*.


# ----------------------------------------------------------------------------- strategy 11: chart indicators
def _with_tech(X, feats, mode: str):
    from .signals.technical import TECH_FEATURES, TECH_POSTOPEN, add_technical_features
    panel, market = pipeline.load_data()
    X = add_technical_features(X, panel, market)
    return X, feats + TECH_FEATURES + (TECH_POSTOPEN if mode == "postopen" else [])


def exp_s11(mode: str = "preopen"):
    """S1-S6 + ADX, Bollinger, EMA 9/20/50, previous-day breakout, candles, MACD cross, RSI divergence."""
    X, feats, target, mp = exp_s6(mode)
    X, feats = _with_tech(X, feats, mode)
    return X, feats, target, mp


def swing_tech(H: int = 20):
    X, feats, target, mp = swing_experiment(H)
    X, feats = _with_tech(X, feats, "preopen")
    return X, feats, target, mp


REGISTRY.update({
    "s11": {"title": "S1-S6 + S11: chart indicators (ADX, Bollinger, EMA, breakout, candles)", "build": exp_s11},
    "s11_post": {"title": "S8 + S11: chart indicators + open vs yesterday's high/low (09:20)",
                 "build": lambda: exp_s11("postopen"), "mode": "postopen", "ret": "oc_ret"},
    "swing20_tech": {"title": "Swing 20 + S11 chart indicators", "build": swing_tech, "ret": "fwd20", "embargo": 20},
})
# Tried and rejected (2026-11-20): S11 chart indicators. Daily top-10 vs average +0.623% -> +0.605% (s6 -> s11),
# 09:20 unchanged (+0.800% -> +0.803%), hold-20 top-10 mixed (year 1 +1.55% -> +1.49%, year 2 +2.59% -> +2.67%).
# Not added to the live models; module kept in app/signals/technical.py for later retests.

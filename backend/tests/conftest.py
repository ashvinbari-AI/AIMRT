"""Test isolation: a temporary data directory, small walk-forward windows, Gemini disabled, no network."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TMP = Path(tempfile.mkdtemp(prefix="imi_test_"))
os.environ.update({
    "IMI_DATA_DIR": str(TMP), "GEMINI_DISABLED": "1", "WF_MIN_TRAIN_DAYS": "200", "WF_STEP_DAYS": "60",
    "HOLDOUT_DAYS": "80", "REPORT_TOP_K": "5", "MIN_MEDIAN_TRADED_VALUE_CR": "1", "MIN_HISTORY_DAYS": "250",
    "SIM_CAPITAL": "10000", "RISK_PER_TRADE_PCT": "1.0", "MAX_OPEN_PAPER_POSITIONS": "2", "DAILY_LOSS_LIMIT_INR": "200",
    "SIM_SLIPPAGE_BPS": "5", "MODEL_MAX_AGE_DAYS": "3650", "MAX_POSITION_PCT": "100",
    # Legacy tests exercise the v2 engine; tests/test_v3.py covers v3 explicitly. No NSE/Yahoo calls in tests.
    "MODEL_ENGINE": "v2", "NSE_OFFLINE": "1",
})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_panel(n_tickers=12, n_days=620, seed=1, mean_reversion=0.0, start="2023-01-02"):
    """Synthetic OHLCV on business days. Optional AR(1) in daily returns to create a learnable signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    panel = {}
    mkt = rng.normal(0, 0.008, n_days)
    for i in range(n_tickers):
        r = np.zeros(n_days)
        eps = rng.normal(0, 0.015, n_days)
        for t in range(1, n_days):
            r[t] = -mean_reversion * r[t - 1] + 0.6 * mkt[t] + eps[t]
        close = 100 * (1 + i * 0.1) * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.003, n_days)
        open_ = np.r_[close[0], close[:-1] * (1 + gap[1:])]
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n_days)))
        vol = rng.lognormal(14, 0.3, n_days)
        panel[f"SYN{i:02d}.NS"] = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                                                 "Adj Close": close, "Volume": vol}, index=pd.DatetimeIndex(dates, name="Date"))
    nsei_c = 20000 * np.exp(np.cumsum(mkt))
    nsei = pd.DataFrame({"Open": np.r_[nsei_c[0], nsei_c[:-1]], "High": nsei_c * 1.004, "Low": nsei_c * 0.996, "Close": nsei_c,
                         "Adj Close": nsei_c, "Volume": 0.0}, index=pd.DatetimeIndex(dates, name="Date"))
    vix_c = 15 + rng.normal(0, 1, n_days).cumsum() * 0.1
    vix = nsei.assign(Close=vix_c, Open=vix_c, High=vix_c, Low=vix_c, **{"Adj Close": vix_c})
    us = 5000 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
    spx = nsei.assign(Close=us, Open=us, High=us, Low=us, **{"Adj Close": us})
    return panel, {"^NSEI": nsei, "^INDIAVIX": vix, "^GSPC": spx, "^IXIC": spx.copy()}


@pytest.fixture(scope="session")
def tmp_data():
    return TMP


@pytest.fixture(scope="session")
def synthetic():
    return make_panel(mean_reversion=0.25)


@pytest.fixture(scope="session")
def setup_universe(synthetic):
    """Write a liquid-universe file and an official-style holiday file into the temp data dir."""
    from app import universe
    from app.config import settings
    panel, _ = synthetic
    pd.DataFrame([{"symbol": t.replace(".NS", ""), "name": f"Synthetic {t}", "exchange": "NSE", "yahoo_symbol": t,
                   "series": "EQ", "median_traded_value_cr": 50.0} for t in panel]).to_csv(universe.LIQUID, index=False)
    (settings.data_dir / "nse_holidays.json").write_text(json.dumps(
        {"source": "test", "holidays": ["2026-01-26", "2026-03-03", "2026-10-02"]}), encoding="utf-8")
    return panel

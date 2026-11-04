"""Central configuration. Values come from .env; secrets are never logged or returned by the API."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

IST = ZoneInfo("Asia/Kolkata")


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except ValueError:
        return default


def _b(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("IMI_DATA_DIR", str(ROOT / "data"))))

    # Universe / liquidity
    universe_top_n: int = field(default_factory=lambda: _i("UNIVERSE_TOP_N", 1000))
    min_median_traded_value_cr: float = field(default_factory=lambda: _f("MIN_MEDIAN_TRADED_VALUE_CR", 10.0))
    min_history_days: int = field(default_factory=lambda: _i("MIN_HISTORY_DAYS", 250))
    min_price_inr: float = field(default_factory=lambda: _f("MIN_PRICE_INR", 20.0))
    history_period: str = field(default_factory=lambda: os.getenv("TRAIN_HISTORY_PERIOD", "5y"))

    # Model / evaluation
    top_k: int = field(default_factory=lambda: _i("REPORT_TOP_K", 20))
    model_max_age_days: int = field(default_factory=lambda: _i("MODEL_MAX_AGE_DAYS", 7))
    # v3 = relative-return model with events, global cues, sectors, delivery and F&O (see app/model_v3.py);
    # v2 = the earlier technical-only model.
    model_engine: str = field(default_factory=lambda: os.getenv("MODEL_ENGINE", "v3"))
    wf_min_train_days: int = field(default_factory=lambda: _i("WF_MIN_TRAIN_DAYS", 500))
    wf_step_days: int = field(default_factory=lambda: _i("WF_STEP_DAYS", 63))
    holdout_days: int = field(default_factory=lambda: _i("HOLDOUT_DAYS", 126))
    interval_coverage: float = field(default_factory=lambda: _f("INTERVAL_COVERAGE", 0.90))

    # Data quality
    stale_after_days: int = field(default_factory=lambda: _i("STALE_AFTER_DAYS", 4))
    intraday_stale_minutes: int = field(default_factory=lambda: _i("INTRADAY_STALE_MINUTES", 15))

    # Paper trading (never submits real orders)
    sim_capital: float = field(default_factory=lambda: _f("SIM_CAPITAL", 10000))
    risk_per_trade_pct: float = field(default_factory=lambda: _f("RISK_PER_TRADE_PCT", 1.0))
    max_open_positions: int = field(default_factory=lambda: _i("MAX_OPEN_PAPER_POSITIONS", 2))
    daily_loss_limit_inr: float = field(default_factory=lambda: _f("DAILY_LOSS_LIMIT_INR", 200))
    # Risk checks before every practice trade (app/paper.py risk_checks).
    max_trades_per_day: int = field(default_factory=lambda: _i("MAX_TRADES_PER_DAY", 10))          # one hold-ideas basket
    max_position_pct: float = field(default_factory=lambda: _f("MAX_POSITION_PCT", 20.0))           # of capital, per share
    min_reward_risk: float = field(default_factory=lambda: _f("MIN_REWARD_RISK", 1.0))              # target gain / stop loss
    slippage_bps: float = field(default_factory=lambda: _f("SIM_SLIPPAGE_BPS", 5))

    # Gemini (optional; explanations only)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    report_use_gemini: bool = field(default_factory=lambda: _b("REPORT_USE_GEMINI", False))
    news_top_n: int = field(default_factory=lambda: _i("REPORT_NEWS_TOP_N", 20))

    @property
    def gemini_configured(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY", "").strip()) and not _b("GEMINI_DISABLED", False)

    # Derived paths
    @property
    def cache_dir(self) -> Path: return self.data_dir / "cache"
    @property
    def daily_cache(self) -> Path: return self.data_dir / "cache" / "daily"
    @property
    def reports_dir(self) -> Path: return self.data_dir / "reports"
    @property
    def history_dir(self) -> Path: return self.data_dir / "reports" / "history"
    @property
    def backtests_dir(self) -> Path: return self.data_dir / "backtests"
    @property
    def logs_dir(self) -> Path: return self.data_dir / "logs"
    @property
    def models_dir(self) -> Path: return self.data_dir / "models"
    @property
    def db_path(self) -> Path: return self.data_dir / "imi.sqlite3"

    def ensure_dirs(self) -> None:
        for p in [self.data_dir, self.cache_dir, self.daily_cache, self.reports_dir, self.history_dir,
                  self.backtests_dir, self.logs_dir, self.models_dir]:
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()


def gemini_key() -> str:
    """Only accessor for the secret. Never include the return value in logs or responses."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def redact(text: str) -> str:
    key = gemini_key()
    return text.replace(key, "***") if key and text else text

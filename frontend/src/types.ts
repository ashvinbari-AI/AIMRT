export interface Factor { feature: string; label: string; value: number | null; log_odds_contribution: number }
export interface Article { title: string; url: string; published_ist: string; source: string }

export interface ForecastRow {
  rank: number | null;
  symbol: string;
  name: string;
  yahoo_symbol: string;
  previous_close: number;
  previous_close_date: string | null;
  latest_price: number | null;
  latest_price_ts_ist: string | null;
  opening_price: number | null;
  expected_return_pct: number;
  expected_return_from_open_pct: number | null;
  expected_close: number;
  expected_close_low: number;
  expected_close_high: number;
  interval_low_pct: number;
  interval_high_pct: number;
  prob_positive: number;
  data_confidence: 'high' | 'medium' | 'low';
  data_issues: string[];
  model_version: string;
  model_status: string;
  main_factors: { supporting?: Factor[]; opposing?: Factor[]; method?: string };
  main_factors_text: string;
  catalysts: Article[];
  catalyst_summary: string;
  risk_warning: string;
  forecast_timestamp_ist: string;
  target_session: string;
  mode: string;
  median_traded_value_cr: number | null;
  // model v3 (optional: older reports do not have them)
  expected_relative_pct?: number;
  market_expected_pct?: number;
  direction?: 'up' | 'down';
  sector?: string | null;
  events?: string[];
  passes_trade_filter?: boolean;
  tradeable?: boolean;
  trade_signals?: string;
}

export interface TradePick {
  rank: number | null; symbol: string; name: string; expected_return_pct: number; expected_relative_pct?: number;
  prob_positive: number; trade_signals: string; sector?: string | null; events?: string[];
}
export interface TradeableSummary { status: 'tradeable' | 'not_validated'; picks: TradePick[]; watchlist?: TradePick[]; note: string }

export interface Report {
  id: string;
  status: string;
  message?: string;
  mode: string;
  target_session: string;
  previous_session: string;
  generated_at_ist: string;
  session_phase_at_generation: string;
  target_definition: string;
  model: { version: string; type: string; status: string; status_text?: string; ranking_policy: string; trained_at_ist: string; train_window: string[]; holdout: any };
  data: { source: string; nsei_latest_session: string | null; intraday_snapshot_count: number; daily_refresh: any; calendar: any };
  counts: { universe: number; analyzed: number; ranked: number; excluded_low_confidence: number; skipped: number };
  skipped: { ticker: string; reason: string }[];
  warnings: string[];
  rows: ForecastRow[];
  summary?: { text: string; source: string; warnings: string[] };
  tradeable_summary?: TradeableSummary | null;
  disclaimer: string;
}

export interface ScoreSummary { n: number; right: number; wrong: number; went_up: number; avg_actual_pct: number; avg_predicted_pct: number; in_range: number }
export interface ScoreRow { symbol: string; yahoo_symbol: string; rank: number | null; price: number; actual_pct: number; move_pct: number; predicted_pct: number; direction_right: boolean; in_range: boolean }
export interface Scorecard {
  status: 'ok' | 'none' | 'not_started' | 'old';
  message?: string;
  final?: boolean;
  checked_at_ist?: string;
  mode?: string;
  basis?: 'from_open' | 'from_previous_close';
  nifty_pct?: number | null;
  all?: ScoreSummary | null;
  top20?: ScoreSummary | null;
  top50?: ScoreSummary | null;
  rows?: Record<string, ScoreRow>;
}

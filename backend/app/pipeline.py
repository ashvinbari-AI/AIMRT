"""Orchestration: data preparation, training/evaluation, daily report generation and outcome tracking."""
from __future__ import annotations

import json
import logging
import logging.handlers
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import db, market_calendar as cal, providers, universe
from .config import IST, settings
from .features import FEATURE_SETS, build_features, lookahead_check, point_in_time_violations
from .modeling import STATUS_TEXT, fit_model, load_active, save_model, valid_rows, walk_forward
from .news_llm import gather_news, morning_summary

log = logging.getLogger("imi.pipeline")
REPORT_COLUMNS = [
    "rank", "symbol", "name", "yahoo_symbol", "previous_close", "previous_close_date", "latest_price",
    "latest_price_ts_ist", "opening_price", "expected_close", "expected_close_low", "expected_close_high",
    "expected_return_pct", "expected_return_from_open_pct",
    "prob_positive", "interval_low_pct", "interval_high_pct", "data_confidence", "data_issues", "model_version",
    "model_status", "main_factors_text", "catalyst_summary", "risk_warning", "forecast_timestamp_ist",
    "target_session", "mode",
]


def setup_logging() -> None:
    root = logging.getLogger("imi")
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fh = logging.handlers.RotatingFileHandler(settings.logs_dir / "imi.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root.addHandler(sh)


def write_status(event: str, **kw) -> None:
    rec = {"event": event, "at_ist": datetime.now(IST).isoformat(), **kw}
    with open(settings.logs_dir / "status.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    log.info("%s %s", event, {k: v for k, v in kw.items() if k != "traceback"})


# ----------------------------------------------------------------------------- data
def universe_tickers() -> list[str]:
    liq = universe.load_liquid()
    return liq["yahoo_symbol"].tolist()


def prepare(refresh_universe_days: int = 7, provider=None) -> dict:
    """Refresh holidays, the liquid universe (weekly) and the daily cache; fill realised outcomes."""
    out = {"holidays": cal.refresh_holidays()}
    meta = universe.liquid_meta()
    stale_universe = True
    if meta.get("built_at_ist"):
        stale_universe = datetime.now(IST) - datetime.fromisoformat(meta["built_at_ist"]) > timedelta(days=refresh_universe_days)
    if stale_universe or not universe.LIQUID.exists():
        out["universe"] = universe.build_liquid_universe(provider)
    tick = universe_tickers() + list(universe.BENCHMARKS)
    out["daily"] = providers.update_daily(tick, provider)
    out["outcomes"] = update_outcomes()
    write_status("prepare_done", failed=len(out["daily"]["failed"]), updated=out["daily"]["updated"])
    return out


def load_data(tickers: list[str] | None = None):
    tickers = tickers or universe_tickers()
    panel = providers.load_panel(tickers)
    market = providers.load_panel(list(universe.BENCHMARKS))
    return panel, market


def market_returns(market: dict) -> pd.Series | None:
    n = market.get("^NSEI")
    return None if n is None or n.empty else n["Close"].pct_change(fill_method=None)


# ----------------------------------------------------------------------------- training
def train(modes=("preopen", "postopen"), model_types=("baseline", "linear", "gbm"), progress=None, panel=None,
          market=None, save: bool = True) -> dict:
    if panel is None:
        panel, market = load_data()
    if not panel:
        raise RuntimeError("No cached daily data. Run prepare first.")
    summary = {}
    for mode in modes:
        X = build_features(panel, market, mode=mode)
        res = _evaluate_mode(X, panel, market, mode, model_types, progress)
        if res.get("status") == "inconclusive":
            summary[mode] = res
            continue
        V = valid_rows(X, mode)
        final = fit_model(V, mode, res["chosen_model"])
        res["production_model_version"] = final.version
        res["production_train_window"] = [final.train_start, final.train_end]
        path = _save_eval(res, f"sameday_{mode}")
        if save:
            save_model(final, _metrics_summary(res), res["status"], res["ranking_policy"])
        summary[mode] = {"status": res["status"], "model": final.version, "evaluation_file": path,
                         "chosen_model": res["chosen_model"], "ranking_policy": res["ranking_policy"]}
        write_status("model_trained", mode=mode, version=final.version, status=res["status"])
    return summary


def _evaluate_mode(X, panel, market, mode, model_types, progress, trade_return="oc_ret", delivery=False) -> dict:
    pit = point_in_time_violations(X, mode)
    V = valid_rows(X, mode)
    dates = sorted(V.index.get_level_values("date").unique())
    sample_dates = [dates[i] for i in np.linspace(len(dates) // 3, len(dates) - 1, 4).astype(int)] if len(dates) > 10 else []
    tick = sorted(panel, key=lambda t: -len(panel[t]))[:8]
    look = lookahead_check(panel, market, mode, sample_dates, tick) if sample_dates else {"passed": False, "rows_checked": 0}
    res = walk_forward(X, mode, model_types, market_ret=market_returns(market), progress=progress,
                       trade_return=trade_return, delivery_costs=delivery)
    res["point_in_time_audit"] = {"violations": pit, "passed": not any(pit.values())}
    res["lookahead_truncation_test"] = look
    res["data_sources"] = {"prices": providers.YahooProvider.name, "universe": "NSE EQUITY_L.csv (EQ series) + liquidity screen",
                           "benchmarks": universe.BENCHMARKS}
    res["limitations"] = [
        "Universe is today's liquid NSE stocks applied to history (survivorship bias; delisted names absent).",
        "Yahoo daily candles are unofficial; adjusted prices may contain errors around corporate actions.",
        "No pre-open order-book, news, sector or fundamental features (no reliable point-in-time free source).",
        "Trade simulation assumes fills at the official open and close prices with estimated costs.",
    ]
    res["generated_at_ist"] = datetime.now(IST).isoformat()
    return res


def _metrics_summary(res: dict) -> dict:
    def brief(r):
        if not r or "top_k" not in r:
            return r
        return {k: r.get(k) for k in ["n_forecasts", "n_sessions", "period", "mae_pct", "rmse_pct", "directional_accuracy",
                                      "brier", "baseline_brier", "brier_skill_score", "interval_coverage",
                                      "interval_mean_width_pct", "base_rate_positive"]} | {"top_k": r.get("top_k"), "calibration": r.get("calibration")}
    return {"status": res["status"], "status_text": res.get("status_text"), "chosen_model": res["chosen_model"],
            "ranking_policy": res["ranking_policy"], "walk_forward_chosen_policy_top_k": res.get("walk_forward_chosen_policy_top_k"),
            "selection_reason": res["selection_reason"], "walk_forward": {k: brief(v) for k, v in res["walk_forward"].items()},
            "holdout": brief(res["holdout"]), "sanity": res["sanity_shuffled_target"],
            "lookahead_passed": res["lookahead_truncation_test"].get("passed"),
            "point_in_time_passed": res["point_in_time_audit"]["passed"], "leakage_screen_passed": res["leakage_screen"]["passed"]}


def _save_eval(res: dict, name: str) -> str:
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    hp = res.pop("holdout_predictions", None)
    if hp is not None:
        hp.to_csv(settings.backtests_dir / f"{name}_holdout_predictions_{stamp}.csv", index=False)
    path = settings.backtests_dir / f"{name}_{stamp}.json"
    path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (settings.backtests_dir / f"{name}_latest.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return str(path)


def backtest(kind: str, model_types=("baseline", "linear", "gbm"), progress=None) -> dict:
    panel, market = load_data()
    if kind == "overnight":
        X = build_features(panel, market, mode="overnight")
        res = _evaluate_mode(X, panel, market, "overnight", model_types, progress, trade_return="target_ret", delivery=True)
        res["target_definition"] = "next_session_return = next_session_close / current_session_close - 1 (forecast after the close; no overnight US data)"
        res["trade_simulation"] = "buy at close, sell next close, delivery charges (STT both sides, DP charge)"
    else:
        mode = "postopen" if kind == "postopen" else "preopen"
        X = build_features(panel, market, mode=mode)
        res = _evaluate_mode(X, panel, market, mode, model_types, progress)
        res["target_definition"] = "same_day_return = close / previous_close - 1"
    if res.get("status") != "inconclusive":
        res["file"] = _save_eval(res, f"{'overnight' if kind == 'overnight' else 'sameday_' + res['mode']}")
    return res


# ----------------------------------------------------------------------------- report
def _confidence(row: pd.Series, last_date, expected_prev, n_hist: int, mode: str, mkt_ok: bool) -> tuple[str, list[str]]:
    issues = []
    if last_date is None or pd.Timestamp(last_date).date() != expected_prev:
        issues.append(f"latest completed candle {last_date} is not the previous trading session {expected_prev}")
    if n_hist < settings.min_history_days:
        issues.append(f"only {n_hist} sessions of history")
    if not mkt_ok:
        issues.append("benchmark (NIFTY/VIX/US) inputs missing or stale")
    if mode == "postopen" and pd.isna(row.get("o_gap_open")):
        issues.append("today's opening price not observed")
    if pd.isna(row.get("f_relvol1")) or pd.isna(row.get("f_vol20")):
        issues.append("incomplete recent volume/volatility history")
    if any("not the previous trading session" in i or "opening price not observed" in i for i in issues):
        return "low", issues
    return ("medium" if issues else "high"), issues


def _risk_warning(r: pd.Series, liq_cr: float | None) -> str:
    w = []
    vol = r.get("f_vol20")
    if pd.notna(vol) and vol > 0.03:
        w.append(f"high volatility ({vol * 100:.1f}% daily std)")
    if pd.notna(r.get("f_r1")) and abs(r["f_r1"]) > 0.08:
        w.append("large previous-session move (gap/reversal risk)")
    if liq_cr is not None and liq_cr < 25:
        w.append("lower liquidity within universe")
    if pd.notna(r.get("m_vix")) and r["m_vix"] > 20:
        w.append("elevated India VIX")
    w.append("daily price limits, gaps and news can move prices beyond the interval")
    return "; ".join(w)


def generate_report(mode: str = "preopen", refresh: bool = True, at: datetime | None = None, scheduled: bool = False,
                    provider=None, with_news: bool = True, use_gemini: bool | None = None, panel=None, market=None) -> dict:
    setup_logging()
    at = at or datetime.now(IST)
    hol = cal.holidays()
    report_id = f"{at.strftime('%Y%m%d_%H%M%S')}_{mode}_{uuid.uuid4().hex[:4]}"
    warnings = []
    cstat = cal.calendar_status()
    if cstat["warning"]:
        warnings.append(cstat["warning"])
    if scheduled and not cal.is_trading_day(at.date(), hol):
        res = {"id": report_id, "status": "market_closed", "mode": mode, "generated_at_ist": at.isoformat(),
               "message": f"{at.date()} is not an NSE trading day (weekend/holiday); no forecast generated."}
        write_status("report_skipped_market_closed", **res)
        _write_run_status(res)
        return res
    target = cal.target_session(at, hol)
    expected_prev = cal.previous_trading_day(target, hol)
    phase = cal.session_phase(at, hol)
    if mode == "postopen" and (target != at.date() or at.time() < cal.MARKET_OPEN):
        res = {"id": report_id, "status": "failed", "mode": mode, "generated_at_ist": at.isoformat(),
               "message": "Post-open update needs today's opening price: run between 09:16 and 15:30 IST on a trading day."}
        _write_run_status(res)
        return res
    if mode == "preopen" and target == at.date() and at.time() >= cal.MARKET_OPEN:
        warnings.append(f"Generated at {at.strftime('%H:%M')} IST after the open; uses pre-open information only "
                        "(no prices from today's session), so it is not a true 09:00 forecast.")
    if phase == "after_close" or (target != at.date()):
        warnings.append(f"Forecast is for the next trading session {target}.")
    if phase == "after_close" and at.hour < 18:
        warnings.append("Generated soon after the close: today's closing prices from the free source may still be revised "
                        "(the official NSE close is a 30-minute VWAP). Regenerate before the next open for final data.")

    try:
        tickers = universe_tickers()
        if not tickers:
            raise RuntimeError("Liquid universe is empty; run prepare (python backend/run_report.py prepare).")
        fetch = None
        if refresh and panel is None:
            fetch = providers.update_daily(tickers + list(universe.BENCHMARKS), provider)
            if fetch["error"] or fetch["updated"] == 0:
                warnings.append(f"Market-data refresh problem: {fetch['error'] or 'no symbols updated'}; using cache where available.")
        if panel is None:
            panel, market = load_data(tickers)
        model, mrun = load_active(mode)
        if model is None:
            raise RuntimeError(f"No trained '{mode}' model. Run: python backend/run_report.py train")
        age = (at.date() - datetime.fromisoformat(mrun["trained_at_ist"]).date()).days
        if age > settings.model_max_age_days:
            warnings.append(f"Model was trained {age} days ago (max {settings.model_max_age_days}); retrain recommended.")

        snap, live_open, nsei_open = {}, None, None
        if at.date() == target and at.time() >= cal.MARKET_OPEN:
            snap = providers.fetch_intraday_snapshot(tickers + ["^NSEI"], provider, as_of=at)
            if mode == "postopen":
                live_open = {t: s["open_price"] for t, s in snap.items() if s.get("open_price")}
                nsei_open = (snap.get("^NSEI") or {}).get("open_price")
                if not nsei_open:
                    warnings.append("NIFTY opening value not observed; index-gap feature missing.")
                if len(live_open) < 0.5 * len(tickers):
                    warnings.append(f"Opening price observed for only {len(live_open)}/{len(tickers)} stocks.")
        X = build_features(panel, market, mode=mode, target_date=pd.Timestamp(target), live_open=live_open, live_nsei_open=nsei_open)
        rowsX = X[X.index.get_level_values("date") == pd.Timestamp(target)].droplevel("date") if not X.empty else pd.DataFrame()

        n_m = market.get("^NSEI")
        nsei_last = None if n_m is None or n_m.empty else n_m[n_m.index < pd.Timestamp(target)].index.max()
        mkt_ok = nsei_last is not None and nsei_last.date() == expected_prev
        if not mkt_ok:
            warnings.append(f"NIFTY 50 latest completed session is {nsei_last.date() if nsei_last is not None else 'missing'}, "
                            f"expected {expected_prev}: provider data may be stale or {expected_prev} was not a session.")
        liq = universe.load_liquid().set_index("yahoo_symbol")
        out_rows, skipped = [], []
        V = valid_rows(rowsX.assign(date=pd.Timestamp(target)).set_index("date", append=True).swaplevel(), mode,
                       require_target=False) if not rowsX.empty else pd.DataFrame()
        valid_t = set(V.index.get_level_values("ticker")) if not V.empty else set()
        for t in tickers:
            if t not in panel:
                skipped.append({"ticker": t, "reason": "no_daily_data"})
            elif t not in rowsX.index:
                skipped.append({"ticker": t, "reason": "insufficient_history_for_features"})
            elif t not in valid_t:
                skipped.append({"ticker": t, "reason": "required_features_missing" + (" (no opening price)" if mode == "postopen" else "")})
        preds = model.predict(V) if not V.empty else pd.DataFrame()
        contribs = model.contributions(V) if not V.empty else []
        policy = mrun.get("policy", "expected_return")
        news_rows = {}
        for i, ((_, t), p) in enumerate(preds.iterrows()):
            r = V.iloc[i]
            hist = panel[t]
            last_date = hist[hist.index < pd.Timestamp(target)].index.max()
            n_hist = int((hist.index < pd.Timestamp(target)).sum())
            conf, issues = _confidence(r, last_date, expected_prev, n_hist, mode, mkt_ok)
            meta = liq.loc[t] if t in liq.index else {}
            prev = float(r["prev_close"])
            s = snap.get(t, {})
            exp_ret = float(p["exp_ret"])
            gap = r.get("o_gap_open")
            from_open = (1 + exp_ret) / (1 + float(gap)) - 1 if mode == "postopen" and pd.notna(gap) else None
            row = {
                "symbol": str(meta.get("symbol", t.replace(".NS", ""))), "name": str(meta.get("name", t)), "yahoo_symbol": t,
                "previous_close": round(prev, 2), "previous_close_date": str(last_date.date()) if pd.notna(last_date) else None,
                "latest_price": s.get("latest_price"), "latest_price_ts_ist": s.get("latest_bar_end_ist"),
                "latest_price_source": s.get("source") if s.get("latest_price") else None,
                "opening_price": s.get("open_price"),
                "expected_return_pct": round(exp_ret * 100, 3), "expected_close": round(prev * (1 + exp_ret), 2),
                "expected_return_from_open_pct": None if from_open is None else round(from_open * 100, 3),
                "expected_close_low": round(prev * (1 + float(p["lo"])), 2), "expected_close_high": round(prev * (1 + float(p["hi"])), 2),
                "interval_low_pct": round(float(p["lo"]) * 100, 2), "interval_high_pct": round(float(p["hi"]) * 100, 2),
                "interval_coverage_target": settings.interval_coverage,
                "prob_positive": round(float(p["prob"]), 4), "prob_raw_uncalibrated": round(float(p["prob_raw"]), 4),
                "rank_score": float({"expected_return": p["exp_ret"], "probability": p["prob"], "risk_adjusted": p["risk_adj"],
                                     "expected_from_open": from_open if from_open is not None else p["exp_ret"]}[policy]),
                "data_confidence": conf, "data_issues": issues,
                "model_version": model.version, "model_status": mrun["status"],
                "main_factors": contribs[i] if i < len(contribs) else {},
                "risk_warning": _risk_warning(r, float(meta["median_traded_value_cr"]) if len(meta) else None),
                "features": {k: (None if pd.isna(r.get(k)) else round(float(r.get(k)), 6)) for k in FEATURE_SETS[mode]},
                "forecast_timestamp_ist": at.isoformat(), "target_session": str(target), "mode": mode,
                "median_traded_value_cr": round(float(meta["median_traded_value_cr"]), 2) if len(meta) else None,
            }
            mf = row["main_factors"]
            row["main_factors_text"] = "; ".join(
                [f"+ {x['label']}" for x in mf.get("supporting", [])[:3]] + [f"- {x['label']}" for x in mf.get("opposing", [])[:2]])
            out_rows.append(row)
        # Ranking: documented policy, low-confidence rows are never ranked.
        ranked = sorted([r for r in out_rows if r["data_confidence"] != "low"], key=lambda r: -r["rank_score"])
        unranked = [r for r in out_rows if r["data_confidence"] == "low"]
        for k, r in enumerate(ranked, 1):
            r["rank"] = k
        for r in unranked:
            r["rank"] = None
            r["risk_warning"] = "INSUFFICIENT EVIDENCE (data quality); not ranked. " + r["risk_warning"]
        rows = ranked + unranked
        if with_news and rows:
            top = [r for r in ranked[:settings.news_top_n]]
            with ThreadPoolExecutor(max_workers=4) as ex:
                res_news = list(ex.map(lambda r: gather_news(r["name"], r["symbol"], days=3, before=at), top))
            for r, n in zip(top, res_news):
                news_rows[r["yahoo_symbol"]] = n
        for r in rows:
            n = news_rows.get(r["yahoo_symbol"])
            r["catalysts"] = n["articles"] if n else []
            r["announcements"] = n["announcements"] if n else []
            items = r["announcements"][:2] + r["catalysts"][:3]
            r["catalyst_summary"] = ("; ".join(f"{a['title']} ({a['source']}, {a['published_ist'][:16]})" for a in items)
                                     if items else ("No NSE filing or headline found in the last 3 days" if n
                                                    else "News not pre-fetched for this rank; open the row to load it"))
        status = "ok" if ranked and mkt_ok and not (fetch and fetch["error"]) else ("partial" if ranked else "failed")
        if mrun["status"] != "validated_weak_edge":
            warnings.append(f"Model status '{mrun['status']}': {STATUS_TEXT.get(mrun['status'], '')} "
                            "Treat rankings as experimental research output, not trade signals.")
        report = {
            "id": report_id, "status": status, "mode": mode, "target_session": str(target),
            "previous_session": str(expected_prev), "generated_at_ist": at.isoformat(), "session_phase_at_generation": phase,
            "retrospective": False,
            "target_definition": "expected_return_pct = (expected_close / previous_close - 1) * 100, before costs",
            "model": {"version": model.version, "type": model.model_type, "status": mrun["status"],
                      "status_text": STATUS_TEXT.get(mrun["status"]), "ranking_policy": policy,
                      "trained_at_ist": mrun["trained_at_ist"], "train_window": [mrun["train_start"], mrun["train_end"]],
                      "holdout": (mrun.get("metrics") or {}).get("holdout", {})},
            "data": {"source": providers.YahooProvider.name, "daily_refresh": fetch, "nsei_latest_session": str(nsei_last.date()) if nsei_last is not None else None,
                     "intraday_snapshot_count": len(snap), "calendar": cstat},
            "counts": {"universe": len(tickers), "analyzed": len(out_rows), "ranked": len(ranked),
                       "excluded_low_confidence": len(unranked), "skipped": len(skipped)},
            "skipped": skipped, "warnings": warnings, "rows": rows,
            "disclaimer": "Research output, not investment advice. Probabilities are model estimates calibrated on past data; "
                          "they are not guarantees. Never trade solely on this report.",
        }
        if use_gemini if use_gemini is not None else settings.report_use_gemini:
            report["summary"] = morning_summary(report)
        _save_report(report)
        write_status("report_generated", id=report_id, mode=mode, target=str(target), status=status, ranked=len(ranked))
        _write_run_status({k: report[k] for k in ["id", "status", "mode", "target_session", "generated_at_ist", "counts", "warnings"]})
        return report
    except Exception as e:
        res = {"id": report_id, "status": "failed", "mode": mode, "generated_at_ist": at.isoformat(), "message": str(e)[:500],
               "warnings": warnings}
        write_status("report_failed", **res, traceback=traceback.format_exc()[-2000:])
        _write_run_status(res)
        return res


def _write_run_status(rec: dict) -> None:
    (settings.reports_dir / "last_run_status.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")


def report_frame(report: dict) -> pd.DataFrame:
    df = pd.DataFrame(report["rows"])
    if df.empty:
        return pd.DataFrame(columns=REPORT_COLUMNS)
    df["data_issues"] = df["data_issues"].apply(lambda x: " | ".join(x) if isinstance(x, list) else x)
    return df.reindex(columns=REPORT_COLUMNS)


def _save_report(report: dict) -> None:
    stamp = report["id"]
    hist_json = settings.history_dir / f"{stamp}.json"
    hist_csv = settings.history_dir / f"{stamp}.csv"
    text = json.dumps(report, indent=2, default=str)
    hist_json.write_text(text, encoding="utf-8")
    report_frame(report).to_csv(hist_csv, index=False, encoding="utf-8-sig")
    if not report.get("retrospective"):
        (settings.reports_dir / "latest_morning_gainer_report.json").write_text(text, encoding="utf-8")
        report_frame(report).to_csv(settings.reports_dir / "latest_morning_gainer_report.csv", index=False, encoding="utf-8-sig")
        (settings.reports_dir / f"latest_{report['mode']}_report.json").write_text(text, encoding="utf-8")
    db.insert("reports", {"id": report["id"], "mode": report["mode"], "target_session": report["target_session"],
                          "generated_at_ist": report["generated_at_ist"], "status": report["status"],
                          "model_version": report["model"]["version"], "model_status": report["model"]["status"],
                          "n_universe": report["counts"]["universe"], "n_analyzed": report["counts"]["analyzed"],
                          "n_skipped": report["counts"]["skipped"], "n_excluded": report["counts"]["excluded_low_confidence"],
                          "retrospective": int(bool(report.get("retrospective"))), "json_path": str(hist_json),
                          "csv_path": str(hist_csv), "warnings": report["warnings"]})
    with db.session() as con:
        for r in report["rows"]:
            con.execute(
                """INSERT INTO forecasts (report_id, rank, symbol, yahoo_symbol, name, mode, target_session, forecast_ts_ist,
                   previous_close, previous_close_date, latest_price, latest_price_ts_ist, expected_return_pct, expected_close,
                   prob_positive, interval_low_pct, interval_high_pct, data_confidence, model_version, model_status, payload)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (report["id"], r["rank"], r["symbol"], r["yahoo_symbol"], r["name"], r["mode"], r["target_session"],
                 r["forecast_timestamp_ist"], r["previous_close"], r["previous_close_date"], r["latest_price"],
                 r["latest_price_ts_ist"], r["expected_return_pct"], r["expected_close"], r["prob_positive"],
                 r["interval_low_pct"], r["interval_high_pct"], r["data_confidence"], r["model_version"], r["model_status"],
                 json.dumps({k: r.get(k) for k in ["main_factors", "catalysts", "risk_warning", "data_issues"]}, default=str)))


def update_outcomes(now: datetime | None = None) -> dict:
    """Fill actual closes for past forecasts from the daily cache (official close may be revised by source)."""
    now = now or datetime.now(IST)
    pending = db.rows("SELECT id, yahoo_symbol, target_session, previous_close FROM forecasts WHERE actual_close IS NULL")
    done = 0
    cache = {}
    for f in pending:
        d = pd.Timestamp(f["target_session"])
        if d.date() > now.date() or (d.date() == now.date() and now.time() < datetime.strptime("16:00", "%H:%M").time()):
            continue
        t = f["yahoo_symbol"]
        if t not in cache:
            cache[t] = providers.read_cached_daily(t)
        df = cache[t]
        if df.empty or d not in df.index:
            continue
        close = float(df.loc[d, "Close"])
        ret = (close / f["previous_close"] - 1) * 100 if f["previous_close"] else None
        db.execute("UPDATE forecasts SET actual_close=?, actual_return_pct=?, outcome_updated_at=? WHERE id=?",
                   (round(close, 2), None if ret is None else round(ret, 3), now.isoformat(), f["id"]))
        done += 1
    return {"pending": len(pending), "filled": done}


def live_tracking_summary() -> dict:
    """Realised accuracy of stored (non-retrospective) forecasts."""
    r = db.rows("""SELECT f.mode, f.rank, f.expected_return_pct, f.prob_positive, f.actual_return_pct, f.interval_low_pct,
                   f.interval_high_pct FROM forecasts f JOIN reports p ON p.id=f.report_id
                   WHERE f.actual_return_pct IS NOT NULL AND p.retrospective=0""")
    if not r:
        return {"n": 0, "message": "No realised outcomes yet for live forecasts."}
    df = pd.DataFrame(r)
    out = {}
    for mode, g in df.groupby("mode"):
        top = g[g["rank"].notna() & (g["rank"] <= settings.top_k)]
        out[mode] = {"n": int(len(g)), "mae_pct": float((g.expected_return_pct - g.actual_return_pct).abs().mean()),
                     "directional_accuracy": float((np.sign(g.expected_return_pct) == np.sign(g.actual_return_pct)).mean()),
                     "brier": float(((g.prob_positive - (g.actual_return_pct > 0)) ** 2).mean()),
                     "interval_coverage": float(((g.actual_return_pct >= g.interval_low_pct) & (g.actual_return_pct <= g.interval_high_pct)).mean()),
                     "top_k_n": int(len(top)), "top_k_mean_actual_pct": float(top.actual_return_pct.mean()) if len(top) else None,
                     "top_k_precision": float((top.actual_return_pct > 0).mean()) if len(top) else None}
    return {"n": int(len(df)), "by_mode": out}


# ----------------------------------------------------------------------------- background jobs
_jobs_lock = threading.Lock()


def start_job(kind: str, fn, *args, **kw) -> dict:
    with _jobs_lock:
        running = db.one("SELECT * FROM jobs WHERE kind=? AND status='running'", (kind,))
        if running:
            return running
        jid = uuid.uuid4().hex[:10]
        db.insert("jobs", {"id": jid, "kind": kind, "status": "running", "started_at_ist": datetime.now(IST).isoformat(),
                           "message": "started"})

    def progress(msg):
        db.execute("UPDATE jobs SET message=? WHERE id=?", (msg[:300], jid))

    def run():
        try:
            res = fn(*args, progress=progress, **kw) if "progress" in fn.__code__.co_varnames else fn(*args, **kw)
            msg = res.get("status") if isinstance(res, dict) else "done"
            path = res.get("file") if isinstance(res, dict) else None
            db.execute("UPDATE jobs SET status='done', finished_at_ist=?, message=?, result_path=? WHERE id=?",
                       (datetime.now(IST).isoformat(), str(msg)[:300], path, jid))
        except Exception as e:
            log.exception("job %s failed", kind)
            db.execute("UPDATE jobs SET status='failed', finished_at_ist=?, message=? WHERE id=?",
                       (datetime.now(IST).isoformat(), str(e)[:300], jid))

    threading.Thread(target=run, daemon=True).start()
    return db.one("SELECT * FROM jobs WHERE id=?", (jid,))


def mark_interrupted_jobs() -> None:
    db.execute("UPDATE jobs SET status='interrupted', message='server restarted during job' WHERE status='running'")

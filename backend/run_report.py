"""Command-line entry point (used by Task Scheduler and run_morning_report.bat).

    python backend/run_report.py prepare            # holidays, liquid universe (weekly), daily data, outcomes
    python backend/run_report.py train              # walk-forward evaluation + production models
    python backend/run_report.py learn              # evening: grade today, health check, refit on today's data
    python backend/run_report.py preopen [--scheduled] [--no-refresh] [--no-news]
    python backend/run_report.py postopen [--scheduled]
    python backend/run_report.py auto               # prepare (+ train if stale) then the right report for the time
    python backend/run_report.py backtest-overnight
    python backend/run_report.py outcomes
    python backend/run_report.py status

Exit code is 0 on success or a skipped non-trading day, 1 on failure.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import db, market_calendar as cal, pipeline  # noqa: E402
from app.config import IST  # noqa: E402


def _print(obj):
    print(json.dumps(obj, indent=2, default=str)[:6000])


def _model_stale(mode: str) -> bool:
    return pipeline.model_stale(mode)


def main(argv: list[str]) -> int:
    pipeline.setup_logging()
    cmd = argv[0] if argv else "status"
    flags = set(argv[1:])
    scheduled = "--scheduled" in flags
    try:
        if cmd == "prepare":
            out = pipeline.prepare()
            if "--train-if-stale" in flags and (_model_stale("preopen") or _model_stale("postopen")):
                out["train"] = pipeline.train(progress=print)
            _print(out)
            return 0
        if cmd in ("train", "learn"):
            from app import progress
            task = "Training" if cmd == "train" else "Evening learning"
            say = progress.printer(task)
            _print(pipeline.train(progress=say) if cmd == "train" else pipeline.evening_learn(progress=say))
            progress.report(task, "finished", done=True)
            return 0
        if cmd in ("preopen", "postopen"):
            rep = pipeline.generate_report(cmd, refresh="--no-refresh" not in flags, scheduled=scheduled,
                                           with_news="--no-news" not in flags,
                                           use_gemini=False if "--no-gemini" in flags else None)
            _print({k: rep.get(k) for k in ["id", "status", "mode", "target_session", "generated_at_ist", "counts", "warnings", "message"]})
            if rep.get("rows"):
                print("\nTop 10 (rank, symbol, expected %, P(up), 90% interval, confidence):")
                for r in [x for x in rep["rows"] if x["rank"]][:10]:
                    print(f"{r['rank']:>3} {r['symbol']:<12} {r['expected_return_pct']:>7.3f}% {r['prob_positive']:.3f} "
                          f"[{r['interval_low_pct']:.2f}%, {r['interval_high_pct']:.2f}%] {r['data_confidence']}")
            return 0 if rep["status"] in ("ok", "partial", "market_closed") else 1
        if cmd == "auto":
            now = datetime.now(IST)
            if not cal.is_trading_day(now.date()):
                print(f"{now.date()} is not an NSE trading day; nothing to do.")
                return 0
            mode = "postopen" if now.time() >= cal.MARKET_OPEN else "preopen"
            rep = pipeline.generate_report(mode, scheduled=True)
            _print({k: rep.get(k) for k in ["id", "status", "mode", "target_session", "counts", "warnings", "message"]})
            return 0 if rep["status"] in ("ok", "partial", "market_closed") else 1
        if cmd == "backtest-overnight":
            res = pipeline.backtest("overnight", progress=print)
            _print({k: res.get(k) for k in ["status", "chosen_model", "ranking_policy", "file", "selection_reason"]})
            return 0
        if cmd == "outcomes":
            _print(pipeline.update_outcomes())
            return 0
        if cmd == "status":
            _print({"calendar": cal.calendar_status(), "phase": cal.session_phase(),
                    "target_session": str(cal.target_session()),
                    "models": db.rows("SELECT version,horizon,status,trained_at_ist FROM model_runs WHERE is_active=1"),
                    "last_reports": db.rows("SELECT id,status,target_session FROM reports ORDER BY generated_at_ist DESC LIMIT 5")})
            return 0
        print(__doc__)
        return 1
    except Exception as e:
        pipeline.write_status("cli_failed", command=cmd, error=str(e)[:500])
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

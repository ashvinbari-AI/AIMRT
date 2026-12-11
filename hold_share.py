"""Hold share: the 1-month (20 trading days) hold list on its own, with buy and sell prices.

Run:   .venv\\Scripts\\python hold_share.py            (or double-click hold_share.bat)
       .venv\\Scripts\\python hold_share.py --fresh    (always make a new forecast, takes a few minutes)
       .venv\\Scripts\\python hold_share.py --top 30   (how many rows to print; the file always has all)

Output: hold_share/hold_share_<date>.csv  (opens in Excel), one row per share the model expects to gain.

Columns:
  buy_rate     today's price the forecast starts from (yesterday's close). Buy near today's close (15:25-15:30).
  sell_rate    model's expected price after 20 trading days (sell on sell_day at the close)
  sell_low / sell_high   90% range of that price: the real result can land anywhere in it
  stop_loss    5% below buy_rate
  chance_%     how often shares at this rank really made a profit after costs (2-year test), not a promise
  target_first_%   in this share's own 5-year history: how often +5% came before -5%

Honest note: only the top ~1-5% of the list showed an edge in testing (+1.8% per 20-day hold after costs, about half
the shares won). Lower down the chance is close to a coin toss even if "expected gain" is positive.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

from app import market_calendar as cal  # noqa: E402
from app.config import IST, settings  # noqa: E402

REPORT = settings.reports_dir / "latest_swing_report.json"
OUT = ROOT / "hold_share"
COLS = ["rank", "symbol", "name", "sector", "buy_day", "buy_rate", "sell_day", "sell_rate", "expected_gain_pct",
        "sell_low", "sell_high", "stop_loss", "chance_pct", "rank_group", "target_first_pct", "why"]


def _read() -> dict | None:
    try:
        return json.loads(REPORT.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_report(fresh: bool) -> dict:
    """Today's hold list. Made by the app every morning; made here if missing (a few minutes)."""
    rep = _read()
    now = datetime.now(IST)
    today = now.date()
    trading = cal.is_trading_day(today)
    if fresh or (trading and (not rep or rep.get("forecast_session") != today.isoformat())):
        print("Making a new forecast (downloads prices, takes a few minutes)...")
        from app import pipeline
        pipeline.setup_logging()
        pipeline.generate_report("preopen", refresh=True)
        rep = _read()
    if not rep:
        raise SystemExit("No hold list yet. Check that the models are trained (python backend/run_report.py train).")
    if rep.get("forecast_session") != today.isoformat():
        print(f"Note: market closed today; showing the list made for {rep.get('forecast_session')}.")
    return rep


def rows_of(rep: dict) -> list[dict]:
    out = []
    for r in rep["rows"]:
        if (r.get("expected_pct") or 0) <= 0:
            continue
        ts = r.get("target_stop") or {}
        out.append({
            "rank": r.get("rank"), "symbol": r["symbol"], "name": r.get("name"), "sector": r.get("sector"),
            "buy_day": rep.get("buy_day"), "buy_rate": round(r["price"], 2),
            "sell_day": rep.get("sell_day"), "sell_rate": round(r["expected_price"], 2),
            "expected_gain_pct": r["expected_pct"],
            "sell_low": round(r["low_price"], 2) if r.get("low_price") else None,
            "sell_high": round(r["high_price"], 2) if r.get("high_price") else None,
            "stop_loss": round(r["price"] * (1 - rep.get("stop_pct", 5) / 100), 2),
            "chance_pct": round(100 * r["past_win_rate"]) if r.get("past_win_rate") is not None else None,
            "rank_group": r.get("rank_group"),
            "target_first_pct": round(100 * ts["target_first"]) if ts.get("target_first") is not None else None,
            "why": "; ".join(r.get("helped_by") or []),
        })
    out.sort(key=lambda x: x["rank"] or 10**9)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="1-month hold list with buy and sell prices")
    ap.add_argument("--fresh", action="store_true", help="make a new forecast even if today's exists")
    ap.add_argument("--top", type=int, default=20, help="rows to print (the CSV has all)")
    a = ap.parse_args()
    rep = get_report(a.fresh)
    rows = rows_of(rep)
    OUT.mkdir(exist_ok=True)
    f = OUT / f"hold_share_{rep.get('forecast_session')}.csv"
    with f.open("w", newline="", encoding="utf-8-sig") as fh:          # utf-8-sig: Excel opens it cleanly
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nHold share list for {rep.get('buy_day')}  ->  sell on {rep.get('sell_day')} (20 trading days)")
    print(f"Model {rep.get('model_version')}. {len(rows)} shares expected to gain. Saved: {f}\n")
    print(f"{'#':>3}  {'Share':<12} {'Buy':>9} {'Sell':>9} {'Gain':>6} {'Stop':>9} {'Chance':>6}  Group")
    for r in rows[:a.top]:
        print(f"{r['rank']:>3}  {r['symbol']:<12} {r['buy_rate']:>9.2f} {r['sell_rate']:>9.2f} "
              f"{r['expected_gain_pct']:>+5.1f}% {r['stop_loss']:>9.2f} {str(r['chance_pct']) + '%':>6}  {r['rank_group']}")
    print("\nChance = how often shares at this rank really made a profit after costs in a 2-year test. Not a promise.")
    print("Only the top 1-5% showed an edge; below that it is close to a coin toss. Do not put much money in one share.")


if __name__ == "__main__":
    main()

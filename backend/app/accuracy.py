"""Daily accuracy of saved forecast reports against actual closing prices (Yahoo Finance).

grade(report) -> (per-share frame, summary); save() writes data/reports/graded/<session>_<mode>.csv and one row per
report in data/reports/accuracy_history.csv; grade_all() grades every saved report that has no final grade yet.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import IST, settings

log = logging.getLogger("imi.accuracy")
HISTORY = settings.reports_dir / "accuracy_history.csv"
GRADED = settings.reports_dir / "graded"


def actual_closes(tickers: list[str], session: str) -> tuple[pd.Series, bool, dict]:
    """Close (or latest price) on `session` for each ticker. Returns (prices, final?, NIFTY open/close/previous close)."""
    import yfinance as yf
    day = pd.Timestamp(session)
    raw = yf.download(tickers + ["^NSEI"], start=str((day - pd.Timedelta(days=7)).date()),
                      end=str((day + pd.Timedelta(days=3)).date()),
                      interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
    out, nifty = {}, {}
    for t in tickers + ["^NSEI"]:
        try:
            df = raw[t].dropna(subset=["Close"])
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            if day in df.index:
                out[t] = float(df.loc[day, "Close"])
                if t == "^NSEI":
                    before = df[df.index < day]
                    nifty = {"open": float(df.loc[day, "Open"]), "close": float(df.loc[day, "Close"]),
                             "prev_close": float(before["Close"].iloc[-1]) if len(before) else None}
        except Exception:
            continue
    now = datetime.now(IST)
    final = now.date() > day.date() or (now.date() == day.date() and now.hour * 60 + now.minute >= 16 * 60)
    return pd.Series(out, dtype=float), final, nifty


def grade(report: dict) -> tuple[pd.DataFrame, dict] | None:
    R = pd.DataFrame(report["rows"])
    if R.empty:
        return None
    px, final, nifty = actual_closes(R["yahoo_symbol"].tolist(), report["target_session"])
    if px.empty:
        print(f"No prices yet for {report['target_session']}")
        return None
    R["actual_close"] = R["yahoo_symbol"].map(px)
    R = R.dropna(subset=["actual_close"])
    R["actual_return_pct"] = (R["actual_close"] / R["previous_close"] - 1) * 100
    R["direction_right"] = np.sign(R["expected_return_pct"]) == np.sign(R["actual_return_pct"])
    R["in_range"] = R["actual_close"].between(R["expected_close_low"], R["expected_close_high"])
    uni = R["actual_return_pct"].mean()
    ranked = R[R["rank"].notna()].sort_values("rank")
    s = {"target_session": report["target_session"], "mode": report["mode"], "report_id": report.get("id"),
         "model_version": report["model"]["version"], "final": final, "graded_at_ist": datetime.now(IST).isoformat(timespec="minutes"),
         "n": len(R), "share_predicted_up": float((R["expected_return_pct"] > 0).mean()),
         "share_actually_up": float((R["actual_return_pct"] > 0).mean()),
         "hit_rate": float(R["direction_right"].mean()), "in_range_rate": float(R["in_range"].mean()),
         "mae_pct": float((R["expected_return_pct"] - R["actual_return_pct"]).abs().mean()),
         "universe_ret_pct": float(uni),
         "rank_ic": float(R["expected_return_pct"].rank().corr(R["actual_return_pct"].rank())),
         "brier": float(((R["prob_positive"] - (R["actual_return_pct"] > 0)) ** 2).mean())}
    for k in (10, 20):
        top = ranked.head(k)
        s[f"top{k}_ret_pct"] = float(top["actual_return_pct"].mean()) if len(top) else None
        s[f"top{k}_vs_universe_pct"] = float(top["actual_return_pct"].mean() - uni) if len(top) else None
        s[f"top{k}_hit_rate"] = float(top["direction_right"].mean()) if len(top) else None
    s.update(diagnose(R, report["mode"], nifty, ranked))
    if "tradeable" in R:
        t = R[R["tradeable"] == True]  # noqa: E712
        s["tradeable_n"] = int(len(t))
        s["tradeable_ret_pct"] = float(t["actual_return_pct"].mean()) if len(t) else None
    return R, s


def diagnose(R: pd.DataFrame, mode: str, nifty: dict, ranked: pd.DataFrame) -> dict:
    """Split a day's result into its two parts, because they fail for different reasons:
      market call - did the NIFTY forecast get the direction right? (moves every share's up/down call together)
      ranking     - did the shares forecast to do better than others really do better? (the stock-picking part)"""
    out = {}
    from_open = mode == "postopen"
    if nifty.get("close"):
        base = nifty.get("open") if from_open else nifty.get("prev_close")
        if base:
            out["nifty_actual_pct"] = (nifty["close"] / base - 1) * 100
    if "market_expected_pct" in R and R["market_expected_pct"].notna().any():
        out["market_pred_pct"] = float(R["market_expected_pct"].dropna().iloc[0])
    if "nifty_actual_pct" in out and "market_pred_pct" in out:
        out["market_call_right"] = bool(np.sign(out["market_pred_pct"]) == np.sign(out["nifty_actual_pct"]))
    if "expected_relative_pct" in R and R["expected_relative_pct"].notna().sum() > 20:
        move = (R["actual_close"] / R["opening_price"] - 1) * 100 if from_open and "opening_price" in R \
            else R["actual_return_pct"]
        out["ranking_ic"] = float(R["expected_relative_pct"].rank().corr(move.rank()))
        top = move.reindex(ranked.head(10).index).dropna()       # top-10 shares with a known closing price
        out["top10_vs_avg_pct"] = float(top.mean() - move.mean()) if len(top) else None
    mk, rk = out.get("market_call_right"), out.get("ranking_ic")
    parts = []
    if mk is not None:
        parts.append(f"Market call {'RIGHT' if mk else 'WRONG'}: expected NIFTY {out['market_pred_pct']:+.2f}%, "
                     f"actual {out['nifty_actual_pct']:+.2f}%.")
    if rk is not None:
        good = rk > 0
        t10 = out.get("top10_vs_avg_pct")
        parts.append(f"Share ranking {'WORKED' if good else 'FAILED'}: "
                     + (f"top 10 did {t10:+.2f}% vs the average share " if t10 is not None else "")
                     + f"(ranking score {rk:+.3f}).")
    if mk is False and rk is not None and rk > 0:
        parts.append("Most up/down calls were wrong because the market direction was wrong, not the share picks.")
    out["verdict"] = " ".join(parts)
    return out


def save(R: pd.DataFrame, s: dict) -> None:
    GRADED.mkdir(parents=True, exist_ok=True)
    R.drop(columns=[c for c in ("main_factors", "catalysts", "data_issues") if c in R]).to_csv(
        GRADED / f"{s['target_session']}_{s['mode']}.csv", index=False)
    hist = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
    if not hist.empty and "report_id" in hist:
        hist = hist[hist["report_id"] != s["report_id"]]          # re-grading replaces the provisional row
    pd.concat([hist, pd.DataFrame([s])], ignore_index=True).to_csv(HISTORY, index=False)


def show(s: dict) -> None:
    tag = "FINAL" if s["final"] else "PROVISIONAL (market not closed)"
    print(f"\n{s['target_session']} {s['mode']} - {tag}")
    print(f"  shares graded {s['n']}; predicted up {s['share_predicted_up']:.0%}, actually up {s['share_actually_up']:.0%}")
    print(f"  direction right {s['hit_rate']:.1%}; inside range {s['in_range_rate']:.1%}; rank IC {s['rank_ic']:+.3f}")
    print(f"  top-10 {s['top10_ret_pct']:+.2f}% ({s['top10_vs_universe_pct']:+.2f}% vs avg share), "
          f"top-20 {s['top20_ret_pct']:+.2f}% ({s['top20_vs_universe_pct']:+.2f}%); avg share {s['universe_ret_pct']:+.2f}%")


def grade_all(files: list[Path] | None = None, quiet: bool = False) -> list[dict]:
    """Grade saved reports whose target session has started and that have no final grade yet."""
    done = set(pd.read_csv(HISTORY).query("final == True")["report_id"]) if HISTORY.exists() else set()
    files = files or sorted((settings.reports_dir / "history").glob("*.json"))
    out = []
    for f in files:
        rep = json.loads(Path(f).read_text(encoding="utf-8"))
        if rep.get("id") in done or rep.get("retrospective") or not rep.get("rows"):
            continue
        if rep["target_session"] > datetime.now(IST).date().isoformat():
            continue
        try:
            res = grade(rep)
        except Exception as e:      # one bad report must not stop grading the others (or the learning after it)
            log.warning("could not grade %s: %s", rep.get("id"), e)
            continue
        if res:
            save(*res)
            out.append(res[1])
            if not quiet:
                show(res[1])
    return out

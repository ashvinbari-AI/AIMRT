"""A/B test two backtested models: is B really better than A, or is the difference luck?

    python backend/abtest.py baseline s6          # one comparison
    python backend/abtest.py --decisions          # re-check every keep/reject decision made so far

Uses the walk-forward predictions saved by backend/backtest.py. See app/abtest.py for the method.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import abtest  # noqa: E402
from app.config import settings  # noqa: E402

# (A, B, what was decided) for each strategy step, in the order they were made.
DECISIONS = [
    ("baseline", "s1_univ", "S1 relative target: kept"),
    ("s1_univ", "s1", "S1 vs NIFTY instead of vs average share: rejected"),
    ("s1_univ", "s2", "S2 NSE events: kept"),
    ("s1_univ", "s3", "S3 global cues: kept"),
    ("s3", "s4", "S4 sectors: kept"),
    ("s4", "s1234", "S1-S4 combined"),
    ("s1234", "s5", "S5 delivery %: kept"),
    ("s5", "s6", "S6 F&O: kept"),
    ("s1234", "s9_lin", "S9 linear model instead of GBM: rejected"),
    ("s8_old", "s8", "S8 new post-open model: kept"),
    ("baseline", "s6", "Overall: old pre-open model vs new"),
    ("swing20", "swing20_rrg", "RRG features on 20-day holds: rejected"),
]


def show(r: dict, note: str = "") -> None:
    print(f"\n{r['A']} (A) vs {r['B']} (B)  {note}  [{r['days']} common days]")
    for m, v in r["metrics"].items():
        print(f"  {m:18s} A {v['A_mean']:+.4f}  B {v['B_mean']:+.4f}  diff {v['diff_mean']:+.4f}  "
              f"95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p_value']:.3f}  B better on {v['B_better_days']:.0%} of days"
              f"  -> {v['verdict']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--decisions", action="store_true")
    a = ap.parse_args()
    pairs = DECISIONS if a.decisions else [(a.a, a.b, "")]
    results = []
    for x, y, note in pairs:
        if not ((abtest.RESEARCH / f"{x}_predictions.csv.gz").exists() and (abtest.RESEARCH / f"{y}_predictions.csv.gz").exists()):
            print(f"\nskip {x} vs {y}: run backend/backtest.py {x} {y} first")
            continue
        r = abtest.compare(x, y)
        r["note"] = note
        show(r, note)
        results.append(r)
    (settings.backtests_dir / "abtest_latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

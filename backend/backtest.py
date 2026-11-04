"""Walk-forward backtest of strategy experiments.

    python backend/backtest.py baseline s1            # run experiments, print a before/after table
    python backend/backtest.py --list                 # show available experiments
    python backend/backtest.py s1 --test-days 250 --step 21

Every run is saved to data/backtests/research/<name>.json and appended to data/backtests/research_history.csv.
Experiments are defined in app/experiments.py; each one is a feature set plus a training target.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from app import experiments, progress  # noqa: E402
from app.config import IST, settings  # noqa: E402
from app.evaluation import comparison_table, walk_forward_test  # noqa: E402

OUT = settings.backtests_dir / "research"
HISTORY = settings.backtests_dir / "research_history.csv"


def run(name: str, test_days: int, step: int) -> dict:
    exp = experiments.REGISTRY[name]
    say = progress.printer(f"Backtest {name}")
    say(f"\n=== {name}: {exp['title']} ===")
    say(f"{name}: building features (a few minutes)")
    X, feats, target, market_pred = exp["build"]()
    res, P = walk_forward_test(X, feats, target, mode=exp.get("mode", "preopen"), test_days=test_days, step=step,
                               model_type=exp.get("model_type", "gbm"), ret_col=exp.get("ret", "target_ret"),
                               embargo=exp.get("embargo", 0),
                               market_pred=market_pred, log=lambda m: say(f"{name}: {m.strip()}"))
    res.update({"experiment": name, "title": exp["title"], "n_features": len(feats), "features": feats,
                "test_days": test_days, "retrain_every": step, "run_at_ist": datetime.now(IST).isoformat()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    P.reset_index().to_csv(OUT / f"{name}_predictions.csv.gz", index=False, compression="gzip")
    flat = {k: v for k, v in res.items() if not isinstance(v, (list, dict))}
    pd.DataFrame([flat]).to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
    return res


def load(name: str) -> dict | None:
    p = OUT / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="experiments to run (see --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--test-days", type=int, default=500, help="sessions in the test period (default 500 = ~2 years)")
    ap.add_argument("--step", type=int, default=63, help="retrain every N sessions (default 63 = quarterly)")
    ap.add_argument("--cached", action="store_true", help="reuse saved results instead of re-running")
    a = ap.parse_args()
    if a.list or not a.names:
        for k, v in experiments.REGISTRY.items():
            print(f"{k:12s} {v['title']}")
        return
    results = {}
    for n in a.names:
        r = load(n) if a.cached else None
        results[n] = r or run(n, a.test_days, a.step)
    progress.report("Backtest", f"finished: {', '.join(a.names)}", done=True)
    print("\n" + comparison_table(results))


if __name__ == "__main__":
    main()

"""Grade forecast reports against actual closing prices and keep a daily accuracy history.

    python backend/evaluate.py                                  # latest report
    python backend/evaluate.py data/reports/history/<file>.json # a specific saved report
    python backend/evaluate.py --all                            # every saved report not graded yet

Per-share results: data/reports/graded/<target_session>_<mode>.csv; one summary row per report:
data/reports/accuracy_history.csv. Before 16:00 IST on the target day the result is marked provisional.
The scheduler runs the --all step every morning during prepare.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.accuracy import grade_all  # noqa: E402
from app.config import settings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="?", help="report JSON (default: latest)")
    ap.add_argument("--all", action="store_true", help="grade every saved report that has no final grade yet")
    a = ap.parse_args()
    files = None if a.all else [Path(a.report) if a.report else settings.reports_dir / "latest_morning_gainer_report.json"]
    grade_all(files)


if __name__ == "__main__":
    main()

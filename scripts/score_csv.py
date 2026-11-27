"""Score a class CSV from the command line.

Usage:  python scripts/score_csv.py input.csv output.csv --week 12
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from student_success import config  # noqa: E402
from student_success.engine import Engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("output")
ap.add_argument("--week", type=int, default=12, help=f"Checkpoint week {config.CHECKPOINT_WEEKS}")
args = ap.parse_args()

engine = Engine()
raw = pd.read_csv(args.input)
res, notes = engine.prepare(raw, args.week)
if len(res.problems):
    bad = Path(args.output).with_name("rejected_rows.csv")
    res.problems.to_csv(bad, index=False)
    print(f"{len(res.problems)} invalid rows written to {bad}")
scored = engine.score(res.clean, args.week)
ids = [c for c in ("student_id", "student_name", "course_id") if c in raw.columns]
out = pd.concat([raw.loc[res.clean.index, ids], scored.round(4)], axis=1).sort_values("risk_probability", ascending=False)
out.to_csv(args.output, index=False)
print(f"Scored {len(out)} students with the week-{engine.nearest_week(args.week)} model -> {args.output}")
print(out["risk_tier"].value_counts().to_string())

"""Create the CSV template and a demo class (real held-out students, pseudonymised)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from student_success import config, training  # noqa: E402
from student_success.features import ADV_FEATURES, ADV_SPEC, BASE_FEATURES, COHORT_COLUMNS  # noqa: E402

df = training.load_processed()
demo = df[(df.code_presentation == config.TEST_PRESENTATION) & (df.week == 12)]
demo = demo.sample(300, random_state=7).reset_index(drop=True)
out = pd.DataFrame({"student_id": [f"S{i + 1:04d}" for i in range(len(demo))],
                    "course_id": demo["code_module"]})
for c in BASE_FEATURES:
    out[c] = demo[c].round(1) if c == "avg_score" else demo[c].round(0).astype("Int64")
for c in ADV_FEATURES:
    out[c] = demo[c].round(1) if not ADV_SPEC[c].integer else demo[c].round(0).astype("Int64")
out["final_result"] = demo["final_result"]
config.SAMPLE_DIR.mkdir(exist_ok=True)
out.to_csv(config.SAMPLE_DIR / "demo_class_week12.csv", index=False)

tmpl = out.drop(columns=["final_result"]).head(3).copy()
tmpl["student_id"] = ["A001", "A002", "A003"]
tmpl.to_csv(config.SAMPLE_DIR / "template.csv", index=False)
print("demo rows:", len(out), "| courses:", out.course_id.nunique())

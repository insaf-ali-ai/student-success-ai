"""Generate the model card, a metrics table and figures from training metadata."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def metrics_table(meta: dict) -> pd.DataFrame:
    rows = []
    for w, c in meta["checkpoints"].items():
        m = c["metrics"]
        rows.append({"week": int(w), "model": c["best_model"], "n_test": m["n"], "at_risk_rate": m["prevalence"],
                     "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"], "ece": m["ece"],
                     "recall": m["recall"], "precision": m["precision"], "f1": m["f1"],
                     "recall_top20": m["recall_top20"], "lift_top20": m["lift_top20"],
                     "outcome_accuracy": c["outcome_metrics"]["accuracy"]})
    return pd.DataFrame(rows).sort_values("week")


def write_reports(meta: dict, out_dir: Path = config.REPORTS_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = metrics_table(meta)
    table.round(4).to_csv(out_dir / "metrics_by_week.csv", index=False)

    md = [f"# Model Card: {config.APP_NAME}", "",
          f"Designed and developed by **{config.AUTHOR}**. Version {meta['version']}, trained {meta['created_utc']} UTC.", "",
          "## Intended use",
          "Early identification of university students who may not complete a course successfully "
          "(fail or withdraw), so that staff can offer support. Predictions are probabilities that support "
          "human decisions. They must not be used to grade, discipline, or exclude students.", "",
          "## Training data",
          meta["dataset"],
          f"Out-of-time evaluation: the newest presentation ({meta['test_presentation']}) is held out and every "
          "student who appears in it is removed from the training data.", "",
          "## Target",
          "At risk = final result of Fail or Withdrawn. Probabilities are calibrated (isotonic regression).", "",
          "## Performance on the hold-out presentation", "",
          table.round(3)[["week", "model", "n_test", "at_risk_rate", "roc_auc", "pr_auc", "brier", "ece",
                          "recall_top20", "lift_top20"]].to_markdown(index=False)
          if _has_tabulate() else table.round(3).to_string(index=False), "",
          "`recall_top20` is the share of all at-risk students found when staff contact the 20% of students with "
          "the highest predicted risk. `lift_top20` compares that group with random selection.", ""]
    md += ["## Fairness audit",
           "Gender, disability, age band, deprivation band (IMD) and region are NOT model inputs. "
           "They are used only to audit error rates on the hold-out set (see `models/metadata.json`). "
           "Prior education level is a model input and is also audited. "
           "Gaps in true-positive and false-positive rates between groups should be reviewed before deployment.", ""]
    for w in ("8", "12"):
        c = meta["checkpoints"].get(w)
        if not c:
            continue
        md.append(f"### Week {w}")
        for attr, a in c["fairness"].items():
            md.append(f"- {attr}: true-positive-rate gap {a['tpr_gap']:.3f}, false-positive-rate gap {a['fpr_gap']:.3f}")
        md.append("")
    md += ["## Limitations",
           "- Trained on one distance-learning university (UK, 2013-2014). Behaviour, grading and LMS usage at other "
           "institutions differ. Check the drift report in the app and calibrate on local data before relying on scores.",
           "- Correlation, not causation: what-if results show how the model responds, not guaranteed effects.",
           "- Student-level click counts depend on how an LMS logs activity.",
           "- The four-outcome probabilities are indicative and are rescaled to agree with the calibrated risk.", ""]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(md), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(table["week"], table["roc_auc"], marker="o", label="ROC AUC")
        ax[0].plot(table["week"], table["pr_auc"], marker="s", label="PR AUC")
        ax[0].set_xlabel("Week of course"); ax[0].set_ylabel("Score"); ax[0].set_ylim(0.5, 1)
        ax[0].set_title("Early-warning accuracy by week"); ax[0].legend(); ax[0].grid(alpha=.3)
        c = meta["checkpoints"]["8"]["metrics"]["calibration"]
        ax[1].plot([0, 1], [0, 1], "--", color="gray"); ax[1].plot(c["mean_pred"], c["frac_pos"], marker="o")
        ax[1].set_xlabel("Predicted risk"); ax[1].set_ylabel("Observed at-risk rate")
        ax[1].set_title("Calibration at week 8 (hold-out)"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / "performance.png", dpi=130)
    except Exception:  # noqa: BLE001
        pass


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False

"""
Feature schema, derived features and input validation.

Every number the model sees is computed here, both at training time and at
scoring time, so the two can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import MAX_DAYS_SINCE_ACTIVITY


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str            # profile | engagement | assessment
    lo: float
    hi: float
    integer: bool = True
    nullable: bool = False
    step: float = 1.0


# Base inputs a university has to supply (all measured up to the chosen week).
BASE_SPECS: list[FeatureSpec] = [
    # Student profile
    FeatureSpec("prev_attempts", "profile", 0, 10),
    FeatureSpec("studied_credits", "profile", 0, 700),
    FeatureSpec("education_level", "profile", 0, 4),
    FeatureSpec("registered_days_before_start", "profile", -120, 400, nullable=True),
    # LMS engagement
    FeatureSpec("total_clicks", "engagement", 0, 300_000),
    FeatureSpec("active_days", "engagement", 0, 400),
    FeatureSpec("clicks_last_14d", "engagement", 0, 100_000),
    FeatureSpec("clicks_prev_14d", "engagement", 0, 100_000),
    FeatureSpec("days_since_last_activity", "engagement", 0, 365),
    # Assessments
    FeatureSpec("assessments_due", "assessment", 0, 30),
    FeatureSpec("assessments_submitted", "assessment", 0, 30),
    FeatureSpec("avg_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("late_submissions", "assessment", 0, 30),
]
BASE_FEATURES = [s.name for s in BASE_SPECS]
SPEC = {s.name: s for s in BASE_SPECS}


# Optional "advanced" inputs: richer signals a university may also have. All may be left empty.
ADVANCED_SPECS: list[FeatureSpec] = [
    FeatureSpec("weighted_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("min_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("last_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("missed_weight_pct", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("avg_days_late", "assessment", -200, 200, integer=False, nullable=True, step=0.5),
    FeatureSpec("days_since_last_submission", "assessment", 0, 365, nullable=True),
    FeatureSpec("clicks_content", "engagement", 0, 300_000),
    FeatureSpec("clicks_forum", "engagement", 0, 100_000),
    FeatureSpec("clicks_quiz", "engagement", 0, 100_000),
    FeatureSpec("clicks_home", "engagement", 0, 100_000),
    FeatureSpec("distinct_resources", "engagement", 0, 10_000),
    FeatureSpec("active_weeks", "engagement", 0, 60),
    FeatureSpec("longest_gap_days", "engagement", 0, 400),
    FeatureSpec("clicks_w1", "engagement", 0, 100_000),
    FeatureSpec("clicks_w2", "engagement", 0, 100_000),
    FeatureSpec("clicks_w3", "engagement", 0, 100_000),
    FeatureSpec("clicks_w4", "engagement", 0, 100_000),
    FeatureSpec("first_activity_day", "engagement", -400, 400, nullable=True),
    FeatureSpec("pre_start_clicks", "engagement", 0, 100_000),
]
ADVANCED_FEATURES = [s.name for s in ADVANCED_SPECS]
ADV_SPEC = {s.name: s for s in ADVANCED_SPECS}

# Optional class-level reference values (used to compare a student with peers).
COHORT_COLUMNS = ["cohort_median_clicks", "cohort_median_active_days"]

DERIVED_FEATURES = [
    "submission_rate",
    "late_rate",
    "engagement_trend",
    "clicks_per_active_day",
    "clicks_vs_cohort",
    "active_days_vs_cohort",
]
MODEL_FEATURES = BASE_FEATURES + DERIVED_FEATURES

# Advanced (optional) inputs: richer LMS and assessment signals. When all are available the
# "advanced" model tier is used, otherwise the portable "core" tier.
ADV_SPECS: list[FeatureSpec] = [
    FeatureSpec("clicks_last_7d", "engagement", 0, 50_000),
    FeatureSpec("first_activity_day", "engagement", -120, 400),
    FeatureSpec("active_weeks", "engagement", 0, 60),
    FeatureSpec("longest_gap_days", "engagement", 0, 400),
    FeatureSpec("weekly_clicks_cv", "engagement", 0, 20, integer=False, step=0.05),
    FeatureSpec("clicks_forum", "engagement", 0, 300_000),
    FeatureSpec("clicks_content", "engagement", 0, 300_000),
    FeatureSpec("clicks_quiz", "engagement", 0, 300_000),
    FeatureSpec("clicks_home", "engagement", 0, 300_000),
    FeatureSpec("weighted_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("last_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("min_score", "assessment", 0, 100, integer=False, nullable=True, step=0.5),
    FeatureSpec("missed_weight_pct", "assessment", 0, 100, integer=False, step=1.0),
    FeatureSpec("avg_days_late", "assessment", -200, 200, integer=False, nullable=True, step=0.5),
]
ADV_FEATURES = [s.name for s in ADV_SPECS]
ADV_SPEC = {s.name: s for s in ADV_SPECS}
ADV_DERIVED = ["forum_share", "quiz_share", "recent_share_7d", "score_range", "last_vs_avg_score"]
MODEL_FEATURES_ADV = MODEL_FEATURES + ADV_FEATURES + ADV_DERIVED
TIERS = ("core", "advanced")


EDUCATION_LEVELS = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}

# Features a university can act on (used for what-if analysis and advice).
ACTIONABLE = ["days_since_last_activity", "clicks_last_14d", "assessments_submitted",
              "total_clicks", "active_days", "avg_score"]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features. Missing cohort columns give NaN ratios."""
    out = df.copy()
    for col in BASE_FEATURES + COHORT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    due = out["assessments_due"]
    sub = out["assessments_submitted"]
    out["submission_rate"] = np.where(due > 0, sub / due.where(due > 0), np.nan)
    out["late_rate"] = np.where(sub > 0, out["late_submissions"] / sub.where(sub > 0), np.nan)
    out["engagement_trend"] = np.log1p(out["clicks_last_14d"]) - np.log1p(out["clicks_prev_14d"])
    out["clicks_per_active_day"] = out["total_clicks"] / out["active_days"].clip(lower=1)
    out["clicks_vs_cohort"] = out["total_clicks"] / out["cohort_median_clicks"].clip(lower=1)
    out["active_days_vs_cohort"] = out["active_days"] / out["cohort_median_active_days"].clip(lower=1)
    for col in ADV_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    tc = out["total_clicks"].clip(lower=1)
    out["forum_share"] = out["clicks_forum"] / tc
    out["quiz_share"] = out["clicks_quiz"] / tc
    out["recent_share_7d"] = out["clicks_last_7d"] / out["clicks_last_14d"].clip(lower=1)
    out["score_range"] = out["avg_score"] - out["min_score"]
    out["last_vs_avg_score"] = out["last_score"] - out["avg_score"]
    return out


def has_advanced(df: pd.DataFrame) -> pd.Series:
    """Rows that contain every advanced input."""
    cols = [c for c in ADV_FEATURES if c in df.columns]
    if len(cols) < len(ADV_FEATURES):
        return pd.Series(False, index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)


def model_matrix(df: pd.DataFrame, tier: str = "core") -> pd.DataFrame:
    cols = MODEL_FEATURES_ADV if tier == "advanced" else MODEL_FEATURES
    return derive_features(df)[cols].astype(float)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ValidationResult:
    clean: pd.DataFrame
    problems: pd.DataFrame           # rows that were rejected, with a reason
    notes: list[tuple[str, dict]]    # (message_key, params) for soft fixes
    missing_columns: list[str]


def validate_frame(df: pd.DataFrame, min_base_columns: int = 6) -> ValidationResult:
    """Coerce, range-check and sanity-check input rows. Never raises on bad data."""
    work = df.copy()
    present = [c for c in BASE_FEATURES if c in work.columns]
    missing = [c for c in BASE_FEATURES if c not in work.columns]
    if len(present) < min_base_columns:
        raise ValueError(
            f"At least {min_base_columns} of the {len(BASE_FEATURES)} required columns must be present; "
            f"found {len(present)}."
        )
    for col in BASE_FEATURES + COHORT_COLUMNS:
        if col not in work.columns:
            work[col] = np.nan
        work[col] = pd.to_numeric(work[col], errors="coerce")

    reasons = pd.Series("", index=work.index, dtype=object)
    for spec in BASE_SPECS:
        s = work[spec.name]
        if spec.name in missing:
            continue
        original_blank = df[spec.name].isna() | (df[spec.name].astype(str).str.strip() == "")
        garbage = s.isna() & ~original_blank
        infinite = ~np.isfinite(s.astype(float)) & s.notna()
        bad_missing = s.isna() & original_blank & (not spec.nullable)
        out_range = s.notna() & ~infinite & ((s < spec.lo) | (s > spec.hi))
        reasons[garbage | infinite] += f"{spec.name}: not a number; "
        reasons[out_range] += f"{spec.name}: outside {spec.lo:g} to {spec.hi:g}; "
        reasons[bad_missing] += f"{spec.name}: missing; "
    for col in COHORT_COLUMNS:
        bad = work[col].notna() & (work[col] < 0)
        reasons[bad] += f"{col}: negative; "
    for spec in ADV_SPECS:
        if spec.name in work.columns:
            work[spec.name] = pd.to_numeric(work[spec.name], errors="coerce")
            v = work[spec.name]
            bad = v.notna() & ((v < spec.lo) | (v > spec.hi))
            reasons[bad] += f"{spec.name}: outside {spec.lo:g} to {spec.hi:g}; "

    # Cross-field logic
    logic = work["active_days"].notna() & work["total_clicks"].notna() & (work["active_days"] > work["total_clicks"])
    reasons[logic] += "active_days cannot exceed total_clicks; "

    reject = reasons != ""
    problems = df.loc[reject].copy()
    problems.insert(0, "problem", reasons[reject])
    clean = work.loc[~reject].copy()

    notes: list[tuple[str, dict]] = []
    n = int((clean["days_since_last_activity"] > MAX_DAYS_SINCE_ACTIVITY).sum())
    clean["days_since_last_activity"] = clean["days_since_last_activity"].clip(upper=MAX_DAYS_SINCE_ACTIVITY)
    if n:
        notes.append(("note_capped_inactivity", {"n": n, "cap": MAX_DAYS_SINCE_ACTIVITY}))
    over = clean["assessments_submitted"] > clean["assessments_due"]
    if over.any():
        clean.loc[over, "assessments_submitted"] = clean.loc[over, "assessments_due"]
        notes.append(("note_clipped_submitted", {"n": int(over.sum())}))
    late = clean["late_submissions"] > clean["assessments_submitted"]
    if late.any():
        clean.loc[late, "late_submissions"] = clean.loc[late, "assessments_submitted"]
        notes.append(("note_clipped_late", {"n": int(late.sum())}))
    return ValidationResult(clean, problems, notes, missing)

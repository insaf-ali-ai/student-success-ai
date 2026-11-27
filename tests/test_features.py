import numpy as np
import pandas as pd
import pytest

from student_success.features import BASE_FEATURES, derive_features, validate_frame


def _row(**kw):
    base = dict(prev_attempts=0, studied_credits=60, education_level=2, registered_days_before_start=30,
                total_clicks=500, active_days=20, clicks_last_14d=50, clicks_prev_14d=60,
                days_since_last_activity=3, assessments_due=2, assessments_submitted=2, avg_score=70.0,
                late_submissions=0)
    base.update(kw)
    return base


def test_derived_values():
    d = derive_features(pd.DataFrame([_row(cohort_median_clicks=250, cohort_median_active_days=10)])).iloc[0]
    assert d["submission_rate"] == 1.0
    assert d["clicks_vs_cohort"] == 2.0
    assert d["active_days_vs_cohort"] == 2.0
    assert d["clicks_per_active_day"] == 25.0


def test_no_division_by_zero():
    d = derive_features(pd.DataFrame([_row(assessments_due=0, assessments_submitted=0, active_days=0, total_clicks=0)])).iloc[0]
    assert np.isnan(d["submission_rate"]) and np.isnan(d["late_rate"])
    assert np.isfinite(d["clicks_per_active_day"])


def test_validation_rejects_bad_rows():
    df = pd.DataFrame([_row(), _row(total_clicks=-5), _row(avg_score=140), _row(active_days=900, total_clicks=1000),
                       _row(prev_attempts="abc")])
    res = validate_frame(df)
    assert len(res.clean) == 1 and len(res.problems) == 4


def test_validation_soft_fixes():
    df = pd.DataFrame([_row(assessments_due=2, assessments_submitted=5, late_submissions=9, days_since_last_activity=200)])
    res = validate_frame(df)
    r = res.clean.iloc[0]
    assert r["assessments_submitted"] == 2 and r["late_submissions"] == 2 and r["days_since_last_activity"] == 90
    assert len(res.notes) == 3


def test_requires_enough_columns():
    with pytest.raises(ValueError):
        validate_frame(pd.DataFrame({"total_clicks": [1]}))


def test_missing_avg_score_is_allowed():
    res = validate_frame(pd.DataFrame([_row(avg_score=np.nan)]))
    assert len(res.clean) == 1


def test_base_feature_count():
    assert len(BASE_FEATURES) == 13


def test_advanced_features_are_derived_and_detected():
    from student_success.features import ADV_FEATURES, has_advanced
    row = _row(**{c: 1.0 for c in ADV_FEATURES})
    df = pd.DataFrame([row, _row()])
    assert list(has_advanced(df)) == [True, False]
    assert "forum_share" in derive_features(df).columns

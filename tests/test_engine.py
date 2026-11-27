import pandas as pd
import pytest

from student_success import config
from student_success.engine import Engine


@pytest.fixture(scope="module")
def engine():
    return Engine()


def _student(**kw):
    base = dict(prev_attempts=0, studied_credits=60, education_level=2, registered_days_before_start=30,
                total_clicks=600, active_days=30, clicks_last_14d=80, clicks_prev_14d=90, days_since_last_activity=2,
                assessments_due=2, assessments_submitted=2, avg_score=75.0, late_submissions=0,
                cohort_median_clicks=500, cohort_median_active_days=25)
    base.update(kw)
    return base


def test_probabilities_are_valid(engine):
    res, _ = engine.prepare(pd.DataFrame([_student(), _student(total_clicks=10, active_days=2)]), 8)
    s = engine.score(res.clean, 8)
    assert s["risk_probability"].between(0, 1).all()
    outcome = s[[f"p_{o.lower()}" for o in config.OUTCOMES]].sum(axis=1)
    assert (outcome - 1).abs().max() < 1e-6


def test_risk_moves_in_the_right_direction(engine):
    good = engine.score_dict(_student(), 12)["risk_probability"]
    bad = engine.score_dict(_student(total_clicks=30, active_days=3, clicks_last_14d=0, days_since_last_activity=60,
                                     assessments_submitted=0, avg_score=30.0), 12)["risk_probability"]
    assert bad > good + 0.2


def test_risk_decreases_with_more_weeks_of_evidence(engine):
    aucs = [engine.checkpoint(w)["metrics"]["roc_auc"] for w in engine.weeks]
    assert aucs[-1] > aucs[0] + 0.1


def test_explanations_and_whatif(engine):
    row = _student(assessments_submitted=0, days_since_last_activity=40, avg_score=40.0)
    expl = engine.explain(row, 8)
    assert expl.iloc[0]["impact"] != 0
    wi = engine.what_if(row, 8)
    assert len(wi) >= 2 and (wi["change"] <= 0.0001).all()
    assert any(k == "rec_inactive" for k, _ in engine.recommendations(row, 8))


def test_drift_detects_shift(engine):
    df = pd.DataFrame([_student(total_clicks=50000 + i, active_days=300) for i in range(80)])
    drift = engine.drift_report(df, 8)
    assert (drift["status"] == "high").any()


def test_nearest_week(engine):
    assert engine.nearest_week(10) in (8, 12) and engine.nearest_week(99) == 32


def test_advanced_tier_is_used_when_inputs_are_complete(engine):
    adv = dict(clicks_last_7d=40, first_activity_day=-5, active_weeks=8, longest_gap_days=6, weekly_clicks_cv=0.8,
               clicks_forum=40, clicks_content=400, clicks_quiz=60, clicks_home=100, weighted_score=72.0,
               last_score=70.0, min_score=60.0, missed_weight_pct=0.0, avg_days_late=-1.0)
    res, _ = engine.prepare(pd.DataFrame([_student(), _student(**adv)]), 12)
    s = engine.score(res.clean, 12)
    assert list(s["model_tier"]) == ["core", "advanced"]
    assert s["risk_probability"].between(0, 1).all()


def test_accuracy_reaches_high_levels_late_in_the_course(engine):
    late = engine.checkpoint(30, "advanced")["metrics"]
    assert late["accuracy"] > 0.88 and late["roc_auc"] > 0.93

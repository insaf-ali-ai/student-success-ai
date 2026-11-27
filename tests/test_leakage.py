"""The point-in-time builder must never use information from after the checkpoint day."""
import numpy as np
import pandas as pd

from student_success import data


def _toy():
    master = pd.DataFrame({
        "code_module": ["AAA"] * 3, "code_presentation": ["2014J"] * 3, "id_student": [1, 2, 3],
        "cohort_idx": [0, 0, 0], "gender": ["M", "F", "M"], "region": ["x"] * 3, "imd_band": ["0-10%"] * 3,
        "age_band": ["0-35"] * 3, "disability": ["N"] * 3,
        "highest_education": ["A Level or Equivalent"] * 3, "num_of_prev_attempts": [0, 1, 0],
        "studied_credits": [60, 60, 60], "date_registration": [-30.0, -10.0, -5.0],
        "date_unregistration": [np.nan, 20.0, np.nan], "final_result": ["Pass", "Withdrawn", "Fail"]})
    master["key"] = data.make_key(master["cohort_idx"], master["id_student"])
    master = master.set_index("key", drop=False)
    k = master["key"].tolist()
    daily = pd.DataFrame({"key": [k[0], k[0], k[0], k[2]], "date": np.array([5, 40, 90, 10], dtype="int16"),
                          "clicks": [10, 100, 1000, 7]})
    sub = pd.DataFrame({"key": [k[0], k[0]], "cohort_idx": [0, 0], "due_date": [30.0, 80.0],
                        "date_submitted": [28.0, 95.0], "score": [80.0, 60.0]})
    due = pd.DataFrame({"cohort_idx": [0, 0], "id_assessment": [1, 2], "due_date": [30.0, 80.0]})
    return master, daily, sub, due


def test_only_past_events_are_used():
    master, daily, sub, due = _toy()
    f = data.build_checkpoint(master, daily, sub, due, day=45).set_index("id_student")
    assert f.loc[1, "total_clicks"] == 110          # day-90 clicks excluded
    assert f.loc[1, "assessments_due"] == 1         # second assessment is due on day 80
    assert f.loc[1, "assessments_submitted"] == 1
    assert f.loc[1, "avg_score"] == 80.0            # day-95 submission excluded


def test_already_withdrawn_students_are_excluded():
    master, daily, sub, due = _toy()
    assert 2 not in data.build_checkpoint(master, daily, sub, due, day=35)["id_student"].tolist()
    assert 2 in data.build_checkpoint(master, daily, sub, due, day=7)["id_student"].tolist()


def test_advanced_features_also_ignore_the_future():
    master, daily, sub, due = _toy()
    f = data.build_checkpoint(master, daily, sub, due, day=45).set_index("id_student")
    assert f.loc[1, "active_weeks"] == 2 and f.loc[1, "clicks_last_7d"] == 100
    assert f.loc[1, "weighted_score"] == 80.0 and f.loc[1, "longest_gap_days"] == 35


def test_inactive_student_defaults():
    master, daily, sub, due = _toy()
    f = data.build_checkpoint(master, daily, sub, due, day=35).set_index("id_student")
    assert f.loc[3, "days_since_last_activity"] == 25 and f.loc[3, "assessments_submitted"] == 0

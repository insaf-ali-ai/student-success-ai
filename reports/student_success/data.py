"""
Build leakage-safe, point-in-time feature tables from the OULAD raw files.

For a checkpoint day D the features of a student only use events with date <= D,
and only students still enrolled on day D are included. This is exactly the
information a university would have on that day.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AT_RISK_OUTCOMES, CHECKPOINT_WEEKS, MAX_DAYS_SINCE_ACTIVITY
from .features import ADV_FEATURES, BASE_FEATURES, COHORT_COLUMNS, EDUCATION_LEVELS

log = logging.getLogger(__name__)
KEY_MULT = 10_000_000  # key = cohort_index * KEY_MULT + id_student
DEMOGRAPHICS = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]

# 0 forum / collaboration, 1 learning content, 2 quizzes, 3 home page, 4 other
ACTIVITY_GROUPS = {"forumng": 0, "oucollaborate": 0, "ouwiki": 0, "ouelluminate": 0,
                   "oucontent": 1, "resource": 1, "page": 1, "subpage": 1, "url": 1, "folder": 1,
                   "glossary": 1, "htmlactivity": 1, "repeatactivity": 1, "dualpane": 1, "sharedsubpage": 1,
                   "quiz": 2, "externalquiz": 2, "questionnaire": 2, "dataplus": 2, "homepage": 3}


def _read(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?"], encoding="latin-1", **kw)


def make_key(cohort_idx, id_student):
    return np.asarray(cohort_idx, dtype="int64") * KEY_MULT + np.asarray(id_student, dtype="int64")


def aggregate_vle_daily(path: Path, cohort_map: dict, site_group: dict, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Collapse 10M click rows into one row per (student-course, day, activity group)."""
    parts = []
    reader = pd.read_csv(
        path, usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
        dtype={"id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"}, chunksize=chunksize)
    for i, ch in enumerate(reader):
        cohort = (ch["code_module"].astype(str) + "|" + ch["code_presentation"].astype(str)).map(cohort_map)
        key = make_key(cohort.to_numpy(), ch["id_student"].to_numpy())
        grp = ch["id_site"].map(site_group).fillna(4).astype("int8").to_numpy()
        tmp = pd.DataFrame({"key": key, "date": ch["date"].to_numpy(), "grp": grp, "clicks": ch["sum_click"].to_numpy()})
        parts.append(tmp.groupby(["key", "date", "grp"], sort=False)["clicks"].sum().reset_index())
        log.info("VLE chunk %d aggregated", i + 1)
    daily = pd.concat(parts, ignore_index=True)
    daily = daily.groupby(["key", "date", "grp"], sort=False)["clicks"].sum().reset_index()
    daily["date"] = daily["date"].astype("int16")
    return daily


def prepare_tables(raw_dir: Path):
    """Return (master, assess_sub, assess_due, cohort_map, site_group)."""
    raw_dir = Path(raw_dir)
    info = _read(raw_dir / "studentInfo.csv")
    reg = _read(raw_dir / "studentRegistration.csv")
    assess = _read(raw_dir / "assessments.csv")
    sa = _read(raw_dir / "studentAssessment.csv")
    vle = _read(raw_dir / "vle.csv", usecols=["id_site", "activity_type"])

    cohorts = info[["code_module", "code_presentation"]].drop_duplicates().sort_values(
        ["code_presentation", "code_module"]).reset_index(drop=True)
    cohort_map = {f"{m}|{p}": i for i, (m, p) in enumerate(zip(cohorts.code_module, cohorts.code_presentation))}

    master = info.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
    master["cohort_idx"] = (master["code_module"] + "|" + master["code_presentation"]).map(cohort_map)
    master["key"] = make_key(master["cohort_idx"], master["id_student"])
    master = master.set_index("key", drop=False)

    assess = assess[assess["assessment_type"] != "Exam"].dropna(subset=["date"]).copy()
    assess["cohort_idx"] = (assess["code_module"] + "|" + assess["code_presentation"]).map(cohort_map)
    assess = assess.rename(columns={"date": "due_date"})
    assess_due = assess[["cohort_idx", "id_assessment", "due_date", "weight"]]

    sub = sa.merge(assess[["id_assessment", "cohort_idx", "due_date", "weight"]], on="id_assessment", how="inner")
    sub["key"] = make_key(sub["cohort_idx"], sub["id_student"])
    sub = sub[["key", "cohort_idx", "due_date", "weight", "date_submitted", "score"]]
    site_group = {int(s): ACTIVITY_GROUPS.get(a, 4) for s, a in zip(vle["id_site"], vle["activity_type"])}
    return master, sub, assess_due, cohort_map, site_group


def build_checkpoint(master: pd.DataFrame, daily: pd.DataFrame, sub: pd.DataFrame,
                     assess_due: pd.DataFrame, day: int) -> pd.DataFrame:
    """Features for every student still enrolled on `day`, using data up to `day` only."""
    enrolled = master[master["date_unregistration"].isna() | (master["date_unregistration"] > day)].copy()

    # ---- LMS engagement (core) ------------------------------------------------------
    dg = daily[daily["date"] <= day]
    d = dg.groupby(["key", "date"], sort=False)["clicks"].sum().reset_index()
    g = d.groupby("key").agg(total_clicks=("clicks", "sum"), active_days=("date", "size"), last_day=("date", "max"))
    last14 = d[d["date"] > day - 14].groupby("key")["clicks"].sum().rename("clicks_last_14d")
    prev14 = d[(d["date"] <= day - 14) & (d["date"] > day - 28)].groupby("key")["clicks"].sum().rename("clicks_prev_14d")
    enrolled = enrolled.join([g, last14, prev14], how="left")
    for c in ["total_clicks", "active_days", "clicks_last_14d", "clicks_prev_14d"]:
        enrolled[c] = enrolled[c].fillna(0).astype(float)
    enrolled["days_since_last_activity"] = (day - enrolled["last_day"]).clip(upper=MAX_DAYS_SINCE_ACTIVITY)
    enrolled["days_since_last_activity"] = enrolled["days_since_last_activity"].fillna(MAX_DAYS_SINCE_ACTIVITY)

    # ---- LMS engagement (advanced) -------------------------------------------------------
    first = d.groupby("key")["date"].min().rename("first_activity_day")
    d7 = d[d["date"] > day - 7].groupby("key")["clicks"].sum().rename("clicks_last_7d")
    wk = d.assign(wk=d["date"] // 7)
    active_weeks = wk[wk["date"] >= 0].groupby("key")["wk"].nunique().rename("active_weeks")
    ds = d.sort_values(["key", "date"])
    max_gap = ds["date"].diff().where(ds["key"].eq(ds["key"].shift())).groupby(ds["key"]).max().rename("max_gap")
    weekly = wk.groupby(["key", "wk"])["clicks"].sum().groupby("key")
    cv = (weekly.std().fillna(0) / weekly.mean().clip(lower=1)).rename("weekly_clicks_cv")
    if "grp" in dg.columns:
        grp = dg.groupby(["key", "grp"])["clicks"].sum().unstack(fill_value=0).reindex(columns=[0, 1, 2, 3], fill_value=0)
        grp.columns = ["clicks_forum", "clicks_content", "clicks_quiz", "clicks_home"]
    else:
        grp = pd.DataFrame(columns=["clicks_forum", "clicks_content", "clicks_quiz", "clicks_home"])
    enrolled = enrolled.join([first, d7, active_weeks, max_gap, cv, grp], how="left")
    for c in ["clicks_last_7d", "active_weeks", "weekly_clicks_cv", "clicks_forum", "clicks_content",
              "clicks_quiz", "clicks_home"]:
        enrolled[c] = enrolled[c].fillna(0).astype(float)
    enrolled["first_activity_day"] = enrolled["first_activity_day"].fillna(day).astype(float)
    tail = (day - enrolled["last_day"]).fillna(day + 28)
    enrolled["longest_gap_days"] = np.maximum(enrolled["max_gap"].fillna(0), tail).clip(upper=400).astype(float)

    # ---- Assessments (core) ---------------------------------------------------------------
    if "weight" not in sub.columns:
        sub = sub.assign(weight=1.0)
    if "weight" not in assess_due.columns:
        assess_due = assess_due.assign(weight=1.0)
    due_n = assess_due[assess_due["due_date"] <= day].groupby("cohort_idx").size().rename("assessments_due")
    enrolled = enrolled.join(due_n, on="cohort_idx")
    enrolled["assessments_due"] = enrolled["assessments_due"].fillna(0).astype(float)

    s = sub[sub["date_submitted"] <= day]
    s_due = s[s["due_date"] <= day]
    avg = s.groupby("key")["score"].mean().rename("avg_score")
    n_sub = s_due.groupby("key").size().rename("assessments_submitted")
    n_late = s_due[s_due["date_submitted"] > s_due["due_date"]].groupby("key").size().rename("late_submissions")
    enrolled = enrolled.join([avg, n_sub, n_late], how="left")
    enrolled["assessments_submitted"] = enrolled["assessments_submitted"].fillna(0).astype(float)
    enrolled["late_submissions"] = enrolled["late_submissions"].fillna(0).astype(float)

    # ---- Assessments (advanced) ----------------------------------------------------------------
    sw = s.assign(ws=s["score"] * s["weight"])
    wsum = sw.groupby("key").agg(ws=("ws", "sum"), w=("weight", "sum"))
    wscore = (wsum["ws"] / wsum["w"].replace(0, np.nan)).rename("weighted_score")
    mn = s.groupby("key")["score"].min().rename("min_score")
    last = s.sort_values("date_submitted").groupby("key")["score"].last().rename("last_score")
    late_d = (s_due["date_submitted"] - s_due["due_date"]).groupby(s_due["key"]).mean().rename("avg_days_late")
    got_w = s_due.groupby("key")["weight"].sum().rename("got_w")
    due_w = assess_due[assess_due["due_date"] <= day].groupby("cohort_idx")["weight"].sum().rename("due_w")
    enrolled = enrolled.join([wscore, mn, last, late_d, got_w], how="left").join(due_w, on="cohort_idx")
    enrolled["missed_weight_pct"] = np.where(
        enrolled["due_w"] > 0, 100 * (1 - enrolled["got_w"].fillna(0) / enrolled["due_w"]), 0.0).clip(0, 100)

    # ---- Profile ---------------------------------------------------------------------------------
    enrolled["prev_attempts"] = enrolled["num_of_prev_attempts"].astype(float)
    enrolled["studied_credits"] = enrolled["studied_credits"].astype(float)
    enrolled["education_level"] = enrolled["highest_education"].map(EDUCATION_LEVELS).astype(float)
    enrolled["registered_days_before_start"] = -enrolled["date_registration"].astype(float)

    # ---- Cohort reference values (peer comparison) ------------------------------------------------
    med = enrolled.groupby("cohort_idx").agg(cohort_median_clicks=("total_clicks", "median"),
                                              cohort_median_active_days=("active_days", "median"))
    enrolled = enrolled.join(med, on="cohort_idx")
    enrolled["week"] = day // 7
    enrolled["at_risk"] = enrolled["final_result"].isin(AT_RISK_OUTCOMES).astype(int)
    cols = (["code_module", "code_presentation", "id_student", "week", "final_result", "at_risk"]
            + DEMOGRAPHICS + BASE_FEATURES + ADV_FEATURES + COHORT_COLUMNS)
    return enrolled[cols].reset_index(drop=True)


def build_all(raw_dir: Path, weeks=CHECKPOINT_WEEKS) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    master, sub, assess_due, cohort_map, site_group = prepare_tables(raw_dir)
    log.info("Aggregating VLE clicks (this reads ~450 MB, please wait)...")
    daily = aggregate_vle_daily(raw_dir / "studentVle.csv", cohort_map, site_group)
    log.info("Daily table: %d rows", len(daily))
    frames = []
    for w in weeks:
        f = build_checkpoint(master, daily, sub, assess_due, int(w) * 7)
        log.info("Week %d: %d students, at-risk rate %.1f%%", w, len(f), 100 * f["at_risk"].mean())
        frames.append(f)
    return pd.concat(frames, ignore_index=True)

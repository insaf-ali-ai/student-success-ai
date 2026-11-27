"""
Student Success Early-Warning System
Designed and developed by Insaf.

Run:  python -m streamlit run app.py
Optional: set the APP_PASSWORD environment variable to require a password.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from student_success import auth, cases, config, history, report, ui
from student_success.engine import Engine, EngineError, risk_tier
from student_success.features import (ADV_FEATURES, ADV_SPEC, ADV_SPECS, BASE_FEATURES, BASE_SPECS, COHORT_COLUMNS,
                                      SPEC)
from student_success.i18n import LANGUAGES, RTL, t

st.set_page_config(page_title=config.APP_NAME, page_icon="🎓", layout="wide")

TIERS = ["Low", "Medium", "High"]
TIER_COLORS = ui.TIER_COLORS
OUTCOME_COLORS = {"Distinction": "#0ea5e9", "Pass": "#16a34a", "Fail": "#f59e0b", "Withdrawn": "#dc2626"}
ID_COLUMNS = ["student_id", "student_name", "course_id"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_engine() -> Engine:
    return Engine()


def fmt(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    x = float(x)
    return f"{x:,.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:.{digits}f}"


def password_gate(tr) -> None:
    secret = os.environ.get("APP_PASSWORD")
    if not secret:
        try:
            secret = st.secrets.get("APP_PASSWORD")
        except Exception:  # noqa: BLE001
            secret = None
    if not secret or st.session_state.get("authed"):
        return
    st.title("🎓 " + tr("login_title"))
    pw = st.text_input(tr("password"), type="password")
    if pw:
        if pw == secret:
            st.session_state["authed"] = True
            st.rerun()
        st.error(tr("wrong_password"))
    st.stop()


def preset_values(engine: Engine, week: int, kind: str) -> dict:
    typ = dict(engine.typical(week))
    if kind == "strong":
        vals = dict(engine.checkpoint(week)["reference_success"])
    elif kind == "risk":
        vals = dict(typ)
        due = typ.get("assessments_due") or 0
        vals.update(total_clicks=typ["total_clicks"] * 0.25, active_days=typ["active_days"] * 0.3,
                    clicks_last_14d=0, clicks_prev_14d=typ["clicks_prev_14d"] * 0.3,
                    days_since_last_activity=30 if week > 0 else 0,
                    assessments_submitted=max(0, due - 2), avg_score=45, late_submissions=1 if due > 2 else 0,
                    prev_attempts=1)
    else:
        vals = typ
    return vals


def default_for(spec, value):
    lo, hi = spec.lo, spec.hi
    if value is None or (isinstance(value, float) and np.isnan(value)):
        value = (lo + hi) / 20 if spec.name == "avg_score" else lo
    value = float(np.clip(value, lo, hi))
    return round(value, 1) if not spec.integer else int(round(value))


def apply_preset(engine: Engine, week: int) -> None:
    kind = st.session_state.get(f"preset_{week}", "custom")
    if kind == "custom":
        return
    vals = preset_values(engine, week, kind)
    for spec in BASE_SPECS:
        st.session_state[f"{week}_{spec.name}"] = default_for(spec, vals.get(spec.name))
    st.session_state[f"{week}_noscore"] = False
    for col in COHORT_COLUMNS:
        st.session_state[f"{week}_{col}"] = int(round(engine.typical(week).get(col) or 0))


def number_field(tr, name: str, week: int, engine: Engine):
    spec = SPEC.get(name) or ADV_SPEC[name]
    key = f"{week}_{name}"
    tier = "advanced" if name in ADV_SPEC else "core"
    st.session_state.setdefault(key, default_for(spec, engine.typical(week, tier).get(name)))
    if spec.integer:
        return st.number_input(tr(f"feat_{name}"), int(spec.lo), int(spec.hi), step=1, key=key)
    return st.number_input(tr(f"feat_{name}"), float(spec.lo), float(spec.hi), step=spec.step, key=key)


def risk_gauge(p: float, tier: str, tr, lang: str):
    th = config.RISK_THRESHOLDS
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".0f"},
        title={"text": tr("res_risk")},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": TIER_COLORS[tier], "thickness": 0.35},
               "steps": [{"range": [0, th["low"] * 100], "color": "rgba(22,163,74,.18)"},
                         {"range": [th["low"] * 100, th["high"] * 100], "color": "rgba(245,158,11,.18)"},
                         {"range": [th["high"] * 100, 100], "color": "rgba(220,38,38,.18)"}]}))
    return ui.plot_layout(fig, lang, 270)


STATUS_KEY = {"Open": "open", "In progress": "progress", "Resolved": "resolved", "Dismissed": "dismissed"}


def case_payload(frame: pd.DataFrame, week_: int, model_tier_col: str = "model_tier") -> list[dict]:
    ref_col = next((c for c in ("student_name", "student_id") if c in frame.columns), None)
    return [{"student_ref": (r[ref_col] if ref_col else f"row {i}"), "course_id": r.get("course_id", ""), "week": week_,
             "risk_probability": r["risk_pct"] / 100, "risk_tier": r["risk_level"],
             "model_tier": r.get(model_tier_col, "core")} for i, r in frame.iterrows()]


# ---------------------------------------------------------------------------
# language + engine
# ---------------------------------------------------------------------------
with st.sidebar:
    lang = st.selectbox("🌐 Language / زبان / ٻولي", list(LANGUAGES), format_func=LANGUAGES.get, key="lang")


def tr(key: str, **kw) -> str:
    return t(key, lang, **kw)


ui.inject_css(lang)
user = auth.login_gate(tr)
writer = auth.can_write(user)

try:
    engine = load_engine()
except EngineError as exc:
    st.error(tr("model_error", err=str(exc)))
    st.stop()

ui.hero(tr("app_title"), tr("app_subtitle"), tr("credit", author=config.AUTHOR))

with st.sidebar:
    week = st.select_slider(tr("week_label"), options=engine.weeks, value=8 if 8 in engine.weeks else engine.weeks[0],
                            format_func=lambda w: tr("week_n", n=w), help=tr("week_help"), key="week")
    th = config.RISK_THRESHOLDS
    st.caption(tr("risk_legend", low=int(th["low"] * 100), high=int(th["high"] * 100)))
    st.info(tr("disclaimer"))
    if engine.version_warning:
        st.warning(tr("version_warning", v=engine.version_warning.split(" -> ")[0]))
    st.caption(f"v{config.VERSION} · {tr('credit', author=config.AUTHOR)}")
    if auth.auth_enabled():
        st.success(tr("signed_in_as", name=user["username"], role=tr(f"role_{user['role']}")))
        if st.button(tr("logout")):
            cases.audit(user["username"], "logout")
            st.session_state.pop("user", None)
            st.rerun()
    if not writer:
        st.warning(tr("read_only"))

(tab_overview, tab_student, tab_class, tab_cases, tab_hist, tab_perf, tab_rai, tab_help) = st.tabs(
    [tr("tab_overview"), tr("tab_student"), tr("tab_class"), tr("tab_cases"), tr("tab_history"), tr("tab_model"),
     tr("tab_resp"), tr("tab_help")])

# ===========================================================================
# TAB 0: OVERVIEW
# ===========================================================================
with tab_overview:
    st.subheader(tr("ov_title"))
    kp = cases.kpis()
    cols = st.columns(4)
    with cols[0]:
        ui.kpi(tr("ov_open"), kp["open"], color="#1d4ed8")
    with cols[1]:
        ui.kpi(tr("ov_high"), kp["high_open"], color="#dc2626")
    with cols[2]:
        ui.kpi(tr("ov_overdue"), kp["overdue"], color="#f59e0b")
    with cols[3]:
        ui.kpi(tr("ov_resolved"), kp["resolved_30d"], color="#16a34a")
    all_cases = cases.list_cases()
    if all_cases.empty:
        st.info(tr("ov_empty"))
        demo_path = config.SAMPLE_DIR / "demo_class_week12.csv"
        if demo_path.exists() and st.button("✨ " + tr("ov_load_demo"), disabled=not writer):
            demo = pd.read_csv(demo_path)
            dres, _ = engine.prepare(demo, 12)
            dsc = engine.score(dres.clean, 12)
            dout = pd.DataFrame({"student_id": demo.loc[dres.clean.index, "student_id"],
                                 "course_id": demo.loc[dres.clean.index, "course_id"],
                                 "risk_pct": dsc["risk_probability"] * 100, "risk_level": dsc["risk_tier"],
                                 "model_tier": dsc["model_tier"]})
            top = dout[dout["risk_level"] == "High"].sort_values("risk_pct", ascending=False).head(25)
            cases.create_cases(case_payload(top, engine.nearest_week(12)), user["username"], "demo")
            st.rerun()
    else:
        left_, right_ = st.columns([1.5, 1], gap="large")
        with left_:
            st.markdown(f"**{tr('ov_attention')}**")
            act = all_cases[all_cases["status"].isin(["Open", "In progress"])].head(12)
            st.dataframe(pd.DataFrame({tr("col_id"): act["student_ref"], "course_id": act["course_id"],
                                       tr("col_risk_pct"): (act["risk_probability"] * 100).round(0),
                                       tr("col_level"): act["risk_tier"].map(lambda x: tr(f"tier_{x.lower()}")),
                                       tr("cs_due"): act["due_date"], tr("cs_advisor"): act["advisor"]}),
                         hide_index=True, width="stretch",
                         column_config={tr("col_risk_pct"): st.column_config.ProgressColumn(
                             tr("col_risk_pct"), min_value=0, max_value=100, format="%d%%")})
        with right_:
            by = pd.Series(kp["by_status"]).reindex(cases.STATUSES).fillna(0).reset_index()
            by.columns = ["status", "n"]
            by["label"] = by["status"].map(lambda x: tr(f"st_{STATUS_KEY[x]}"))
            fig = px.bar(by, x="label", y="n", color="status", title=tr("ov_by_status"),
                         color_discrete_map={"Open": "#1d4ed8", "In progress": "#f59e0b", "Resolved": "#16a34a",
                                             "Dismissed": "#94a3b8"})
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
            st.plotly_chart(ui.plot_layout(fig, lang, 330), width="stretch")

# ===========================================================================
# TAB 1: SINGLE STUDENT
# ===========================================================================
with tab_student:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader(tr("st_inputs"))
        st.selectbox(tr("preset"), ["custom", "typical", "strong", "risk"], key=f"preset_{week}",
                     format_func=lambda k: tr(f"preset_{k}"), on_change=apply_preset, args=(engine, week))
        with st.container(border=True):
            st.markdown(f"**{tr('grp_profile')}**")
            c1, c2 = st.columns(2)
            with c1:
                number_field(tr, "prev_attempts", week, engine)
                number_field(tr, "education_level", week, engine)
            with c2:
                number_field(tr, "studied_credits", week, engine)
                number_field(tr, "registered_days_before_start", week, engine)
        with st.container(border=True):
            st.markdown(f"**{tr('grp_engagement')}**")
            c1, c2 = st.columns(2)
            with c1:
                number_field(tr, "total_clicks", week, engine)
                number_field(tr, "clicks_last_14d", week, engine)
                number_field(tr, "days_since_last_activity", week, engine)
            with c2:
                number_field(tr, "active_days", week, engine)
                number_field(tr, "clicks_prev_14d", week, engine)
        with st.container(border=True):
            st.markdown(f"**{tr('grp_assessment')}**")
            c1, c2 = st.columns(2)
            with c1:
                number_field(tr, "assessments_due", week, engine)
                number_field(tr, "late_submissions", week, engine)
            with c2:
                number_field(tr, "assessments_submitted", week, engine)
                no_score = st.checkbox(tr("no_score"), key=f"{week}_noscore",
                                       value=st.session_state.get(f"{week}_noscore", False))
                if not no_score:
                    number_field(tr, "avg_score", week, engine)
        if engine.has_advanced_models:
            with st.expander(tr("adv_title")):
                st.checkbox(tr("adv_use"), key=f"{week}_useadv")
                st.caption(tr("adv_note"))
                if st.session_state.get(f"{week}_useadv"):
                    ac1, ac2 = st.columns(2)
                    for i, spec_ in enumerate(ADV_SPECS):
                        with (ac1 if i % 2 == 0 else ac2):
                            number_field(tr, spec_.name, week, engine)
        with st.expander(tr("grp_class")):
            for col in COHORT_COLUMNS:
                key = f"{week}_{col}"
                st.session_state.setdefault(key, int(round(engine.typical(week).get(col) or 0)))
                st.number_input(tr(f"feat_{col}"), 0, 300000, step=1, key=key)

    row = {name: st.session_state.get(f"{week}_{name}") for name in BASE_FEATURES}
    if st.session_state.get(f"{week}_noscore"):
        row["avg_score"] = np.nan
    for col in COHORT_COLUMNS:
        row[col] = st.session_state.get(f"{week}_{col}")
    for name in ADV_FEATURES:
        row[name] = st.session_state.get(f"{week}_{name}") if st.session_state.get(f"{week}_useadv") else np.nan

    with right:
        try:
            res, notes = engine.prepare(pd.DataFrame([row]), week)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        if len(res.problems):
            st.error(tr("invalid_inputs", details=res.problems["problem"].iloc[0]))
        else:
            clean_row = res.clean.iloc[0].to_dict()
            scored = engine.score(res.clean, week).iloc[0]
            p, tier = float(scored["risk_probability"]), scored["risk_tier"]

            st.subheader(tr("res_title"))
            st.caption(tr("model_tier_used", name=tr(f"tier_{scored['model_tier']}_name")))
            g1, g2 = st.columns([1, 1])
            with g1:
                st.plotly_chart(risk_gauge(p, tier, tr, lang), width="stretch")
            with g2:
                st.metric(tr("res_tier"), tr(f"tier_{tier.lower()}"))
                ui.tier_banner(tier, tr(f"tier_msg_{tier.lower()}"))
            mix = pd.DataFrame({"outcome": config.OUTCOMES,
                                "label": [tr(f"out_{o.lower()}") for o in config.OUTCOMES],
                                "pct": [scored[f"p_{o.lower()}"] * 100 for o in config.OUTCOMES]})
            fig = px.bar(mix, x="pct", y="label", orientation="h", color="outcome", color_discrete_map=OUTCOME_COLORS,
                         text=mix["pct"].map(lambda v: f"{v:.0f}%"), title=tr("outcome_mix"))
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, xaxis_range=[0, 100])
            st.plotly_chart(ui.plot_layout(fig, lang, 230), width="stretch")

            # ---- why -----------------------------------------------------------------
            st.subheader(tr("why_title"))
            expl = engine.explain(clean_row, week)
            expl = expl[expl["impact"].abs() >= 0.005]
            if expl.empty:
                st.info(tr("no_drivers"))
            else:
                for _, r in expl[expl["impact"] > 0.02].head(3).iterrows():
                    st.markdown("🔴 " + tr("expl_raises", feature=tr(f"feat_{r['feature']}"), value=fmt(r["value"]),
                                           ref=fmt(r["reference"]), pts=round(abs(r["impact"]) * 100)))
                for _, r in expl[expl["impact"] < -0.02].head(2).iterrows():
                    st.markdown("🟢 " + tr("expl_lowers", feature=tr(f"feat_{r['feature']}"), value=fmt(r["value"]),
                                           ref=fmt(r["reference"]), pts=round(abs(r["impact"]) * 100)))
                plot = expl.head(8).sort_values("impact")
                plot = plot.assign(label=plot["feature"].map(lambda f: tr(f"feat_{f}")), pts=plot["impact"] * 100)
                fig = go.Figure(go.Bar(x=plot["pts"], y=plot["label"], orientation="h",
                                       marker_color=["#dc2626" if v > 0 else "#16a34a" for v in plot["pts"]],
                                       hovertemplate="%{y}<br>%{x:+.1f}<extra></extra>"))
                fig.update_layout(xaxis_title=tr("impact_axis"))
                st.plotly_chart(ui.plot_layout(fig, lang, 60 + 38 * len(plot)), width="stretch")
                st.caption(tr("why_caption"))

            # ---- actions ------------------------------------------------------------------
            st.subheader(tr("rec_title"))
            recs = engine.recommendations(clean_row, week)
            if recs:
                for key, params in recs:
                    st.markdown("✅ " + tr(key, **params))
            else:
                st.success(tr("rec_none"))

            st.subheader(tr("whatif_title"))
            wi = engine.what_if(clean_row, week)
            if wi.empty:
                st.info(tr("whatif_none"))
            else:
                show = pd.DataFrame({tr("col_scenario"): wi["scenario"].map(tr),
                                     tr("col_before"): (wi["risk_before"] * 100).round(0).astype(int).astype(str) + "%",
                                     tr("col_after"): (wi["risk_after"] * 100).round(0).astype(int).astype(str) + "%",
                                     tr("col_change"): (wi["change"] * 100).round(0).astype(int)})
                fig = go.Figure(go.Bar(x=wi["risk_after"] * 100, y=wi["scenario"].map(tr), orientation="h",
                                       marker_color="#1d4ed8", text=(wi["risk_after"] * 100).round(0).astype(int).astype(str) + "%"))
                fig.add_vline(x=p * 100, line_dash="dash", line_color="#64748b")
                fig.update_layout(xaxis_range=[0, 100], xaxis_title=tr("col_after") + " (%)")
                st.plotly_chart(ui.plot_layout(fig, lang, 70 + 48 * len(wi)), width="stretch")
                st.dataframe(show, hide_index=True, width="stretch")
                st.caption(tr("whatif_caption"))

            ref = st.text_input(tr("student_ref"), key="student_ref")
            if st.button("📌 " + tr("cs_create"), disabled=not writer):
                n_ = cases.create_cases([{"student_ref": ref or "student", "course_id": "", "week": engine.nearest_week(week),
                                          "risk_probability": p, "risk_tier": tier, "model_tier": scored["model_tier"]}],
                                        user["username"], "single")
                st.toast(tr("cs_created", n=n_))
            if st.button("💾 " + tr("save"), disabled=not writer):
                history.save([{"student_ref": ref, "risk_probability": p, "risk_tier": tier,
                               "inputs": {k: (None if pd.isna(v) else v) for k, v in clean_row.items()}}],
                             "single", week)
                st.toast(tr("saved"))

# ===========================================================================
# TAB 2: WHOLE CLASS
# ===========================================================================
with tab_class:
    st.subheader(tr("cl_title"))
    st.write(tr("cl_intro"))
    d1, d2 = st.columns(2)
    for col, fname, label in ((d1, "template.csv", "cl_template"), (d2, "demo_class_week12.csv", "cl_sample")):
        path = config.SAMPLE_DIR / fname
        if path.exists():
            col.download_button("⬇️ " + tr(label), path.read_bytes(), fname, "text/csv", key=f"dl_{fname}")

    uploaded = st.file_uploader(tr("cl_upload"), type=["csv"])
    use_demo = st.checkbox(tr("cl_demo"))
    batch, batch_week = None, week
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded, encoding_errors="replace")
        except Exception as exc:  # noqa: BLE001
            st.error(tr("cl_read_error", err=str(exc)))
    elif use_demo and (config.SAMPLE_DIR / "demo_class_week12.csv").exists():
        batch = pd.read_csv(config.SAMPLE_DIR / "demo_class_week12.csv")
        batch_week = engine.nearest_week(12)

    if batch is not None:
        st.caption(tr("cl_week_note", n=engine.nearest_week(batch_week)))
        try:
            res, notes = engine.prepare(batch, batch_week)
        except ValueError as exc:
            st.error(tr("cl_error", err=str(exc)))
            st.stop()
        if res.missing_columns:
            st.warning(tr("cl_missing_cols", cols=", ".join(res.missing_columns)))
        for key, params in notes:
            st.info(tr(key, **params))
        if len(res.problems):
            st.warning(tr("cl_rejected", n=len(res.problems)))
            st.dataframe(res.problems.head(200), hide_index=True, width="stretch")
        clean = res.clean
        if clean.empty:
            st.error(tr("cl_no_rows"))
            st.stop()

        scored = engine.score(clean, batch_week)
        out = pd.DataFrame(index=clean.index)
        for c in ID_COLUMNS:
            if c in batch.columns:
                out[c] = batch.loc[clean.index, c]
        if not any(c in out.columns for c in ID_COLUMNS):
            out["student_id"] = [f"row {i + 1}" for i in clean.index]
        out["risk_pct"] = (scored["risk_probability"] * 100).round(1)
        out["risk_level"] = scored["risk_tier"]
        for o in config.OUTCOMES:
            out[f"p_{o.lower()}_pct"] = (scored[f"p_{o.lower()}"] * 100).round(1)
        out["model_tier"] = scored["model_tier"]
        for c in BASE_FEATURES:
            out[c] = clean[c]
        out = out.sort_values("risk_pct", ascending=False)
        n_adv = int((out["model_tier"] == "advanced").sum())
        if n_adv:
            st.info(tr("cl_tier_note", adv=n_adv, core=len(out) - n_adv))

        m = st.columns(5)
        m[0].metric(tr("cl_students"), f"{len(out):,}")
        m[1].metric("🔴 " + tr("cl_high"), int((out["risk_level"] == "High").sum()))
        m[2].metric("🟡 " + tr("cl_medium"), int((out["risk_level"] == "Medium").sum()))
        m[3].metric("🟢 " + tr("cl_low"), int((out["risk_level"] == "Low").sum()))
        m[4].metric(tr("cl_mean"), f"{out['risk_pct'].mean():.0f}%")

        hist_df = out.assign(level=out["risk_level"].map(lambda x: tr(f"tier_{x.lower()}")))
        fig = px.histogram(hist_df, x="risk_pct", color="level", nbins=20, range_x=[0, 100],
                           color_discrete_map={tr(f"tier_{k.lower()}"): v for k, v in TIER_COLORS.items()},
                           title=tr("cl_hist_title"), labels={"risk_pct": tr("cl_hist_x"), "count": tr("cl_hist_y")})
        fig.update_layout(yaxis_title=tr("cl_hist_y"), legend_title=None, bargap=0.05)
        st.plotly_chart(ui.plot_layout(fig, lang, 300), width="stretch")

        def display(frame: pd.DataFrame) -> pd.DataFrame:
            d = frame.copy()
            d["risk_level"] = d["risk_level"].map(lambda x: tr(f"tier_{x.lower()}"))
            names = {"risk_pct": tr("col_risk_pct"), "risk_level": tr("col_level"), "student_id": tr("col_id"),
                     "student_name": tr("col_id"), "course_id": "course_id",
                     **{c: tr(f"feat_{c}") for c in BASE_FEATURES},
                     **{f"p_{o.lower()}_pct": tr(f"out_{o.lower()}") + " %" for o in config.OUTCOMES}}
            return d.rename(columns=names)

        st.markdown(f"#### 🔴 {tr('cl_priority')}")
        top_n = st.slider(tr("cl_priority_n"), 5, int(min(200, max(len(out), 6))), int(min(20, len(out))))
        sel = st.dataframe(display(out.head(top_n)), hide_index=True, width="stretch", on_select="rerun",
                           selection_mode="single-row", key="priority_table")
        st.caption(tr("cl_select_hint"))
        picked = list(sel.selection.rows) if sel is not None and sel.selection is not None else []
        if picked:
            sidx = out.head(top_n).index[picked[0]]
            srow = clean.loc[sidx].to_dict()
            srow_out = out.loc[sidx]
            with st.container(border=True):
                st.subheader(f"{tr('cl_detail')}: {srow_out.get('student_id', srow_out.get('student_name', ''))}")
                stier = srow_out["risk_level"]
                ui.tier_banner(stier, f"{tr('res_risk')}: {srow_out['risk_pct']:.0f}% · {tr('tier_' + stier.lower())}")
                sx = engine.explain(srow, batch_week)
                for _, r_ in sx[sx["impact"] > 0.02].head(3).iterrows():
                    st.markdown("🔴 " + tr("expl_raises", feature=tr(f"feat_{r_['feature']}"), value=fmt(r_["value"]),
                                           ref=fmt(r_["reference"]), pts=round(abs(r_["impact"]) * 100)))
                for key_, params_ in engine.recommendations(srow, batch_week):
                    st.markdown("✅ " + tr(key_, **params_))
                if st.button("📌 " + tr("cs_create"), key="case_from_row", disabled=not writer):
                    n_ = cases.create_cases(case_payload(out.loc[[sidx]], engine.nearest_week(batch_week)),
                                            user["username"], "class")
                    st.toast(tr("cs_created", n=n_))
        with st.expander(tr("cl_all")):
            st.dataframe(display(out), hide_index=True, width="stretch")

        b1, b2 = st.columns(2)
        b1.download_button("⬇️ " + tr("cl_download"), out.to_csv(index=False).encode("utf-8-sig"), "risk_scores.csv",
                           "text/csv")
        r1, r2 = st.columns(2)
        r1.download_button("🖨️ " + tr("rep_download"),
                           report.build_html(out, engine.nearest_week(batch_week), tr, lang).encode("utf-8"),
                           "class_risk_report.html", "text/html")
        r1.caption(tr("rep_hint"))
        if r2.button("📌 " + tr("cs_create_high"), disabled=not writer):
            n_ = cases.create_cases(case_payload(out[out["risk_level"] == "High"], engine.nearest_week(batch_week)),
                                    user["username"], "class")
            st.toast(tr("cs_created", n=n_))
        if b2.button("💾 " + tr("cl_save_all"), disabled=not writer):
            ref_col = next((c for c in ("student_id", "student_name") if c in out.columns), None)
            payload = [{"student_ref": r[ref_col] if ref_col else "", "risk_probability": r["risk_pct"] / 100,
                        "risk_tier": r["risk_level"], "inputs": {c: (None if pd.isna(r[c]) else r[c]) for c in BASE_FEATURES}}
                       for _, r in out.iterrows()]
            n = history.save(payload, "batch", engine.nearest_week(batch_week))
            st.toast(tr("cl_saved", n=n))

        # ---- compatibility check --------------------------------------------------------------
        st.markdown(f"#### {tr('drift_title')}")
        drift = engine.drift_report(clean, batch_week)
        if drift.empty:
            st.caption("-")
        else:
            n_high = int((drift["status"] == "high").sum())
            (st.warning if n_high else st.success)(tr("drift_warn", n=n_high) if n_high else tr("drift_ok"))
            dshow = pd.DataFrame({tr("col_feature"): drift["feature"].map(lambda f: tr(f"feat_{f}")),
                                  "PSI": drift["psi"].round(3),
                                  tr("col_status"): drift["status"].map(lambda s: tr(f"status_{s}"))})
            with st.expander(tr("drift_title")):
                st.dataframe(dshow, hide_index=True, width="stretch")
                st.caption(tr("drift_caption"))

        # ---- back-test ----------------------------------------------------------------------------
        if "final_result" in batch.columns:
            bt = engine.backtest(scored, batch.loc[clean.index, "final_result"])
            if bt:
                st.markdown(f"#### {tr('bt_title')}")
                k = st.columns(3)
                k[0].metric(tr("bt_auc"), f"{bt['roc_auc']:.2f}")
                k[1].metric(tr("bt_recall20"), f"{bt['recall_top20'] * 100:.0f}%")
                k[2].metric(tr("bt_lift"), f"{bt['lift_top20']:.1f}x")

# ===========================================================================
# TAB 3: CASES
# ===========================================================================
with tab_cases:
    st.subheader(tr("cs_title"))
    wanted = st.multiselect(tr("cs_filter"), cases.STATUSES, default=["Open", "In progress"],
                            format_func=lambda x: tr(f"st_{STATUS_KEY[x]}"))
    dfc = cases.list_cases(wanted)
    if dfc.empty:
        st.info(tr("cs_empty"))
    else:
        view = dfc[["id", "student_ref", "course_id", "week", "risk_probability", "risk_tier", "status", "advisor",
                    "due_date", "notes"]].copy()
        view["risk_probability"] = (view["risk_probability"] * 100).round(0)
        view["due_date"] = pd.to_datetime(view["due_date"]).dt.date
        edited = st.data_editor(
            view, hide_index=True, width="stretch", key="cases_editor",
            disabled=["id", "student_ref", "course_id", "week", "risk_probability", "risk_tier"] if writer else True,
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "student_ref": tr("col_id"), "week": tr("col_week"),
                "risk_probability": st.column_config.ProgressColumn(tr("col_risk_pct"), min_value=0, max_value=100, format="%d%%"),
                "risk_tier": tr("col_level"),
                "status": st.column_config.SelectboxColumn(tr("cs_status"), options=cases.STATUSES, required=True),
                "advisor": st.column_config.TextColumn(tr("cs_advisor")),
                "due_date": st.column_config.DateColumn(tr("cs_due")),
                "notes": st.column_config.TextColumn(tr("cs_notes"), width="large")})
        if st.button("💾 " + tr("cs_save"), disabled=not writer):
            norm = lambda x: "" if pd.isna(x) else str(x)  # noqa: E731
            changes = []
            for i in range(len(view)):
                a, b = view.iloc[i], edited.iloc[i]
                if any(norm(a[c]) != norm(b[c]) for c in ("status", "advisor", "due_date", "notes")):
                    changes.append({"id": int(a["id"]), "status": b["status"], "advisor": norm(b["advisor"]),
                                    "due_date": norm(b["due_date"]), "notes": norm(b["notes"])})
            st.toast(tr("cs_saved", n=cases.update_cases(changes, user["username"])))
            st.rerun()
        with st.expander(tr("cs_events")):
            pick = st.selectbox(tr("cs_pick"), view["id"].tolist())
            st.dataframe(cases.events(int(pick)), hide_index=True, width="stretch")

# ===========================================================================
# TAB 3: HISTORY
# ===========================================================================
with tab_hist:
    st.subheader(tr("hi_title"))
    hist = history.load()
    if hist.empty:
        st.info(tr("hi_empty"))
    else:
        f1, f2 = st.columns(2)
        levels = f1.multiselect(tr("hi_filter"), TIERS, default=TIERS, format_func=lambda x: tr(f"tier_{x.lower()}"))
        query = f2.text_input(tr("hi_search"))
        view = hist[hist["risk_tier"].isin(levels)]
        if query:
            view = view[view["student_ref"].fillna("").str.contains(query, case=False)]
        k = st.columns(3)
        k[0].metric(tr("hi_records"), len(view))
        k[1].metric(tr("cl_mean"), f"{view['risk_probability'].mean() * 100:.0f}%" if len(view) else "-")
        k[2].metric("🔴 " + tr("cl_high"), int((view["risk_tier"] == "High").sum()))
        if len(view) > 1:
            fig = px.scatter(view.sort_values("id").assign(risk=view["risk_probability"] * 100,
                                                            level=view["risk_tier"].map(lambda x: tr(f"tier_{x.lower()}"))),
                             x="created_at", y="risk", color="level", hover_data=["student_ref", "week"],
                             color_discrete_map={tr(f"tier_{k_.lower()}"): v for k_, v in TIER_COLORS.items()})
            fig.update_layout(xaxis_title=tr("col_time"), yaxis_title=tr("col_risk_pct"), legend_title=None)
            st.plotly_chart(ui.plot_layout(fig, lang, 280), width="stretch")
        table = pd.DataFrame({tr("col_time"): view["created_at"], tr("col_id"): view["student_ref"],
                              tr("col_week"): view["week"], tr("col_risk_pct"): (view["risk_probability"] * 100).round(1),
                              tr("col_level"): view["risk_tier"].map(lambda x: tr(f"tier_{x.lower()}")),
                              tr("col_source"): view["source"]})
        st.dataframe(table, hide_index=True, width="stretch")
        h1, h2 = st.columns(2)
        h1.download_button("⬇️ " + tr("hi_download"), view.to_csv(index=False).encode("utf-8-sig"), "history.csv", "text/csv")
        with h2:
            sure = st.checkbox(tr("hi_confirm"))
            if st.button("🗑️ " + tr("hi_clear"), disabled=not sure):
                history.clear()
                st.rerun()
    st.caption(tr("hi_privacy"))
    if user["role"] == "admin":
        with st.expander(tr("au_title")):
            st.dataframe(cases.audit_log(), hide_index=True, width="stretch")

# ===========================================================================
# TAB 4: MODEL PERFORMANCE
# ===========================================================================
with tab_perf:
    meta = engine.meta
    st.subheader(tr("pf_title"))
    st.write(tr("pf_intro", pres=meta["test_presentation"]))
    tiers = ["core", "advanced"] if engine.has_advanced_models else ["core"]
    rows = []
    for tier_ in tiers:
        for w in engine.weeks:
            ck_ = engine.checkpoint(w, tier_)
            m = ck_["metrics"]
            rows.append({"tier": tr(f"tier_{tier_}_name"), "week": w, "roc_auc": m["roc_auc"], "accuracy": m["accuracy"],
                         "recall_top20": m["recall_top20"], "pr_auc": m["pr_auc"], "lift_top20": m["lift_top20"],
                         "brier": m["brier"], "ece": m["ece"], "model": ck_["best_model"]})
    perf = pd.DataFrame(rows)
    long = perf.melt(id_vars=["week", "tier"], value_vars=["roc_auc", "accuracy", "recall_top20"], var_name="metric")
    long["metric"] = long["metric"].map({"roc_auc": tr("m_auc"), "accuracy": tr("m_acc"), "recall_top20": tr("m_recall20")})
    fig = px.line(long, x="week", y="value", color="metric", line_dash="tier", markers=True, title=tr("pf_by_week"))
    fig.update_layout(yaxis_range=[0.2, 1], xaxis_title=tr("week_label"), yaxis_title=None, legend_title=None)
    st.plotly_chart(ui.plot_layout(fig, lang, 360), width="stretch")
    st.caption(tr("pf_metric_help"))

    sel = st.selectbox(tr("week_label"), engine.weeks, index=engine.weeks.index(engine.nearest_week(week)),
                       format_func=lambda w: tr("week_n", n=w), key="perf_week")
    tier_sel = st.radio(tr("pf_tier"), tiers, format_func=lambda x: tr(f"tier_{x}_name"), horizontal=True) if len(tiers) > 1 else "core"
    ck = engine.checkpoint(sel, tier_sel)
    mt = ck["metrics"]
    st.markdown(f"**{tr('pf_week_detail', n=sel)}** · {tr('pf_chosen', name=ck['best_model'])}")
    k = st.columns(6)
    k[0].metric(tr("m_auc"), f"{mt['roc_auc']:.3f}")
    k[1].metric(tr("m_acc"), f"{mt['accuracy'] * 100:.1f}%")
    k[2].metric(tr("m_recall20"), f"{mt['recall_top20'] * 100:.0f}%")
    k[3].metric(tr("m_pr"), f"{mt['pr_auc']:.3f}")
    k[4].metric(tr("m_brier"), f"{mt['brier']:.3f}")
    k[5].metric(tr("m_ece"), f"{mt['ece']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        cal = mt["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), showlegend=False))
        fig.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers", line=dict(color="#1d4ed8"),
                                 showlegend=False))
        fig.update_layout(title=tr("pf_calibration"), xaxis_title=tr("pf_cal_x"), yaxis_title=tr("pf_cal_y"))
        st.plotly_chart(ui.plot_layout(fig, lang, 330), width="stretch")
    with c2:
        rc = mt["roc_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"), showlegend=False))
        fig.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], mode="lines", fill="tozeroy", line=dict(color="#0ea5e9"),
                                 showlegend=False))
        fig.update_layout(title=tr("pf_roc"), xaxis_title="False-positive rate", yaxis_title="True-positive rate")
        st.plotly_chart(ui.plot_layout(fig, lang, 330), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        imp = pd.Series(ck["importance"]).sort_values(ascending=False).head(10)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=[tr(f"feat_{f}") for f in imp.index], orientation="h", marker_color="#1d4ed8"))
        fig.update_layout(title=tr("pf_importance"), xaxis_title="Δ ROC AUC")
        st.plotly_chart(ui.plot_layout(fig, lang, 380), width="stretch")
    with c4:
        cand = pd.DataFrame([{"Model": k_, "CV AUC": v["cv_auc"]} for k_, v in ck["candidates"].items()])
        fig = px.bar(cand, x="CV AUC", y="Model", orientation="h", title=tr("pf_candidates"), text=cand["CV AUC"].round(3))
        fig.update_layout(xaxis_range=[0.5, 1])
        st.plotly_chart(ui.plot_layout(fig, lang, 380), width="stretch")
    st.caption(tr("pf_train_info", n_train=f"{ck['n_train']:,}", n_test=f"{ck['n_test']:,}", date=meta["created_utc"]))
    with st.expander(tr("pf_table")):
        st.dataframe(perf.round(3), hide_index=True, width="stretch")

# ===========================================================================
# TAB 5: RESPONSIBLE AI
# ===========================================================================
with tab_rai:
    st.subheader(tr("rai_title"))
    st.markdown(f"**{tr('rai_intended_title')}**")
    st.write(tr("rai_intended"))
    st.markdown(f"**{tr('rai_notused_title')}**")
    st.write(tr("rai_notused"))

    fw = st.selectbox(tr("week_label"), engine.weeks, index=engine.weeks.index(engine.nearest_week(8)),
                      format_func=lambda w: tr("week_n", n=w), key="fair_week")
    st.markdown(f"**{tr('rai_fair_title', n=fw)}**")
    st.caption(tr("rai_fair_caption"))
    fair = engine.checkpoint(fw)["fairness"]
    gaps_t = [v["tpr_gap"] for v in fair.values() if v["tpr_gap"] is not None]
    gaps_f = [v["fpr_gap"] for v in fair.values() if v["fpr_gap"] is not None]
    if gaps_t and gaps_f:
        st.warning(tr("rai_fair_gaps", tpr=round(max(gaps_t) * 100), fpr=round(max(gaps_f) * 100)))
    for attr, v in fair.items():
        with st.expander(tr(f"attr_{attr}")):
            tab = pd.DataFrame(v["groups"])
            st.dataframe(pd.DataFrame({
                tr("col_group"): tab["group"], tr("col_n"): tab["n"],
                tr("col_base"): (tab["base_rate"] * 100).round(1), tr("col_flag"): (tab["flag_rate"] * 100).round(1),
                tr("col_tpr"): (tab["tpr"] * 100).round(1), tr("col_fpr"): (tab["fpr"] * 100).round(1)}),
                hide_index=True, width="stretch")

    st.markdown(f"**{tr('rai_limits_title')}**")
    for k_ in ("rai_l1", "rai_l2", "rai_l3", "rai_l4"):
        st.markdown("- " + tr(k_))
    st.markdown(f"**{tr('rai_data')}**")
    st.caption(config.DATASET_CITATION)
    st.caption(tr("rai_privacy"))

# ===========================================================================
# TAB 6: GUIDE
# ===========================================================================
with tab_help:
    st.subheader(tr("gd_title"))
    for i, k_ in enumerate(("gd1", "gd2", "gd3", "gd4"), 1):
        st.markdown(f"{i}. {tr(k_)}")
    st.markdown(f"**{tr('gd_dict')}**")
    dd = pd.DataFrame([{tr("col_name"): s.name, tr("col_meaning"): tr(f"feat_{s.name}"),
                        tr("col_range"): f"{s.lo:g} – {s.hi:g}" + (" (optional)" if s.nullable else "")}
                       for s in BASE_SPECS])
    st.dataframe(dd, hide_index=True, width="stretch")
    st.caption(tr("gd_note"))
    st.markdown(f"**{tr('gd_about')}**")
    st.write(tr("gd_about_text", app=config.APP_NAME, version=config.VERSION, author=config.AUTHOR))

ui.footer(f"{config.APP_NAME} · v{config.VERSION} · {tr('credit', author=config.AUTHOR)}")

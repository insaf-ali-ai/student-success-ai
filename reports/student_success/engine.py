"""Scoring engine: loads trained checkpoint models and turns student records into
calibrated risk, explanations, what-if scenarios, advice and data-drift checks."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config
from .features import (ACTIONABLE, ADV_FEATURES, BASE_FEATURES, COHORT_COLUMNS, SPEC, derive_features,
                       has_advanced, model_matrix, validate_frame)


class EngineError(RuntimeError):
    pass


def risk_tier(p: float) -> str:
    t = config.RISK_THRESHOLDS
    return "Low" if p < t["low"] else ("Medium" if p < t["high"] else "High")


class Engine:
    def __init__(self, models_dir: Path = config.MODELS_DIR):
        self.dir = Path(models_dir)
        meta_path = self.dir / "metadata.json"
        if not meta_path.exists():
            raise EngineError("Trained models were not found. Run: python scripts/train_model.py")
        self.meta = json.loads(meta_path.read_text())
        self.weeks: list[int] = [int(w) for w in self.meta["weeks"]]
        self._bundles: dict[int, dict] = {}

    # ---- housekeeping --------------------------------------------------------
    @property
    def version_warning(self) -> str | None:
        trained = self.meta.get("sklearn_version")
        if trained and trained != sklearn.__version__:
            return f"{trained} -> {sklearn.__version__}"
        return None

    def nearest_week(self, week: int) -> int:
        return min(self.weeks, key=lambda w: abs(w - week))

    @property
    def has_advanced_models(self) -> bool:
        return bool(self.meta.get("checkpoints_adv"))

    def checkpoint(self, week: int, tier: str = "core") -> dict:
        key = "checkpoints_adv" if tier == "advanced" else "checkpoints"
        return self.meta[key][str(self.nearest_week(week))]

    def bundle(self, week: int, tier: str = "core") -> dict:
        week = self.nearest_week(week)
        cache_key = (week, tier)
        if cache_key not in self._bundles:
            path = self.dir / f"week_{week:02d}{'_adv' if tier == 'advanced' else ''}.joblib"
            try:
                self._bundles[cache_key] = joblib.load(path)
            except Exception as exc:  # noqa: BLE001
                raise EngineError(
                    f"Could not load {path.name} ({exc}). The model was trained with scikit-learn "
                    f"{self.meta.get('sklearn_version')}; you have {sklearn.__version__}. "
                    "Re-train with: python scripts/train_model.py") from exc
        return self._bundles[cache_key]

    def typical(self, week: int, tier: str = "core") -> dict:
        return self.checkpoint(week, tier)["typical"]

    # ---- preparation ------------------------------------------------------------
    def prepare(self, df: pd.DataFrame, week: int):
        """Validate input and attach class reference values. Returns (ValidationResult, notes)."""
        res = validate_frame(df)
        clean, notes = res.clean, list(res.notes)
        typ = self.typical(week)
        group = clean["course_id"] if "course_id" in clean.columns else pd.Series("all", index=clean.index)
        defaulted = False
        for col, src in (("cohort_median_clicks", "total_clicks"), ("cohort_median_active_days", "active_days")):
            given = clean[col].notna()
            computed = clean.groupby(group)[src].transform("median")
            sizes = clean.groupby(group)[src].transform("size")
            use_batch = ~given & (sizes >= config.MIN_ROWS_FOR_COHORT_STATS)
            clean.loc[use_batch, col] = computed[use_batch]
            fallback = clean[col].isna()
            if fallback.any():
                defaulted = True
                clean.loc[fallback, col] = typ.get(col)
        if defaulted:
            notes.append(("note_default_cohort", {}))
        return res, notes

    # ---- scoring -------------------------------------------------------------------
    def _score_tier(self, clean: pd.DataFrame, week: int, tier: str) -> pd.DataFrame:
        b = self.bundle(week, tier)
        X = model_matrix(clean, tier)[b["features"]]
        p = b["risk"].predict_proba(X)[:, 1]
        pm = b["outcome"].predict_proba(X)
        a = pm[:, :2].sum(1, keepdims=True)
        r = pm[:, 2:].sum(1, keepdims=True)
        pm[:, :2] = pm[:, :2] * ((1 - p)[:, None] / np.where(a > 0, a, 1))
        pm[:, 2:] = pm[:, 2:] * (p[:, None] / np.where(r > 0, r, 1))
        out = pd.DataFrame({"risk_probability": p, "risk_tier": [risk_tier(x) for x in p]}, index=clean.index)
        for i, name in enumerate(config.OUTCOMES):
            out[f"p_{name.lower()}"] = pm[:, i]
        out["model_tier"] = tier
        return out

    def score(self, clean: pd.DataFrame, week: int, tier: str = "auto") -> pd.DataFrame:
        """tier: 'core' (13 portable inputs), 'advanced' (needs the extra inputs) or 'auto' (per row)."""
        week = self.nearest_week(week)
        if tier == "auto":
            adv = has_advanced(clean) if self.has_advanced_models else pd.Series(False, index=clean.index)
        else:
            adv = pd.Series(tier == "advanced", index=clean.index)
        parts = []
        for flag, name in ((~adv, "core"), (adv, "advanced")):
            if flag.any():
                parts.append(self._score_tier(clean[flag], week, name))
        return pd.concat(parts).reindex(clean.index)

    def score_dict(self, row: dict, week: int) -> pd.Series:
        df = pd.DataFrame([row])
        return self.score(df, week).iloc[0]

    # ---- explanations ----------------------------------------------------------------
    def explain(self, row: dict, week: int) -> pd.DataFrame:
        """Per-input effect on risk, relative to a typical successful student (positive = raises risk)."""
        week = self.nearest_week(week)
        scored = self.score_dict(row, week)
        tier = scored["model_tier"]
        ref = self.checkpoint(week, tier)["reference_success"]
        base_p = scored["risk_probability"]
        rows = []
        names = BASE_FEATURES + (ADV_FEATURES if tier == "advanced" else [])
        for f in names:
            if f not in self.bundle(week, tier)["features"]:
                continue
            alt = dict(row)
            alt[f] = ref.get(f)
            if alt[f] is None or (isinstance(row.get(f), float) and np.isnan(row.get(f))) or alt[f] == row.get(f):
                impact = 0.0
            else:
                impact = float(base_p - self.score_dict(alt, week)["risk_probability"])
            rows.append({"feature": f, "value": row.get(f), "reference": ref.get(f), "impact": impact})
        return pd.DataFrame(rows).sort_values("impact", ascending=False, key=lambda s: s.abs()).reset_index(drop=True)

    # ---- what-if ------------------------------------------------------------------------
    def what_if(self, row: dict, week: int) -> pd.DataFrame:
        week = self.nearest_week(week)
        base = float(self.score_dict(row, week)["risk_probability"])
        typ_clicks = row.get("cohort_median_clicks") or 0
        typ_days = row.get("cohort_median_active_days") or 0

        def sc(**changes):
            r = dict(row)
            r.update(changes)
            return float(self.score_dict(r, week)["risk_probability"])

        scenarios = {}
        due, sub = row.get("assessments_due", 0) or 0, row.get("assessments_submitted", 0) or 0
        if due > sub:
            scenarios["whatif_submit_all"] = sc(assessments_submitted=due)
        if (row.get("days_since_last_activity") or 0) > 3:
            scenarios["whatif_return_active"] = sc(
                days_since_last_activity=2,
                clicks_last_14d=max(row.get("clicks_last_14d") or 0, 40))
        if (row.get("total_clicks") or 0) < typ_clicks:
            scenarios["whatif_class_engagement"] = sc(total_clicks=typ_clicks,
                                                      active_days=max(row.get("active_days") or 0, typ_days))
        score = row.get("avg_score")
        if score is not None and not (isinstance(score, float) and np.isnan(score)) and score < 90:
            scenarios["whatif_score_plus10"] = sc(avg_score=min(100.0, score + 10))
        if len(scenarios) > 1:
            combined = dict(row)
            if due > sub:
                combined["assessments_submitted"] = due
            if (row.get("days_since_last_activity") or 0) > 3:
                combined.update(days_since_last_activity=2, clicks_last_14d=max(row.get("clicks_last_14d") or 0, 40))
            if (row.get("total_clicks") or 0) < typ_clicks:
                combined.update(total_clicks=typ_clicks, active_days=max(row.get("active_days") or 0, typ_days))
            if score is not None and not (isinstance(score, float) and np.isnan(score)) and score < 90:
                combined["avg_score"] = min(100.0, score + 10)
            scenarios["whatif_all"] = float(self.score_dict(combined, week)["risk_probability"])
        out = pd.DataFrame([{"scenario": k, "risk_before": base, "risk_after": v, "change": v - base}
                            for k, v in scenarios.items()])
        return out.sort_values("change").reset_index(drop=True) if len(out) else out

    # ---- advice -----------------------------------------------------------------------------
    def recommendations(self, row: dict, week: int) -> list[tuple[str, dict]]:
        d = derive_features(pd.DataFrame([row])).iloc[0]
        recs: list[tuple[str, dict]] = []
        if d["days_since_last_activity"] >= 14:
            recs.append(("rec_inactive", {"days": int(d["days_since_last_activity"])}))
        if d["assessments_due"] > 0 and d["submission_rate"] < 0.7:
            missing = int(d["assessments_due"] - d["assessments_submitted"])
            recs.append(("rec_missing_assessments", {"n": missing}))
        if pd.notna(d["avg_score"]) and d["avg_score"] < 50:
            recs.append(("rec_low_score", {"score": round(float(d["avg_score"]))}))
        if pd.notna(d["late_rate"]) and d["late_rate"] > 0.4:
            recs.append(("rec_late", {"pct": int(round(d["late_rate"] * 100))}))
        if week > 0 and pd.notna(d["engagement_trend"]) and d["engagement_trend"] < -0.7:
            recs.append(("rec_dropping", {}))
        if pd.notna(d["clicks_vs_cohort"]) and d["clicks_vs_cohort"] < 0.5 and week > 0:
            recs.append(("rec_low_engagement", {"pct": int(round(d["clicks_vs_cohort"] * 100))}))
        if d["prev_attempts"] >= 1:
            recs.append(("rec_repeat", {"n": int(d["prev_attempts"])}))
        return recs

    # ---- data drift ----------------------------------------------------------------------------
    def drift_report(self, df: pd.DataFrame, week: int) -> pd.DataFrame:
        """Population Stability Index of each input against the training data."""
        ref = self.checkpoint(self.nearest_week(week))["drift_reference"]
        rows = []
        for col, r in ref.items():
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) < config.MIN_ROWS_FOR_DRIFT:
                continue
            edges = np.array([-np.inf if e is None and i == 0 else (np.inf if e is None else e)
                              for i, e in enumerate(r["edges"])])
            counts, _ = np.histogram(s, bins=edges)
            actual = np.clip(counts / max(counts.sum(), 1), 1e-4, None)
            expected = np.clip(np.array(r["expected"]), 1e-4, None)
            psi = float(np.sum((actual - expected) * np.log(actual / expected)))
            rows.append({"feature": col, "psi": psi,
                         "status": "stable" if psi < 0.1 else ("moderate" if psi < 0.25 else "high")})
        return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True) if rows else pd.DataFrame(
            columns=["feature", "psi", "status"])

    # ---- back-test ---------------------------------------------------------------------------------
    def backtest(self, scored: pd.DataFrame, outcome: pd.Series) -> dict | None:
        from .training import risk_metrics
        y = outcome.astype(str).isin(config.AT_RISK_OUTCOMES).astype(int).to_numpy()
        if len(y) < 30 or y.min() == y.max():
            return None
        return risk_metrics(y, scored["risk_probability"].to_numpy())

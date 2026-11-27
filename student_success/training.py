"""
Training pipeline: out-of-time evaluation, tuning, calibration, fairness audit,
drift references and model card.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import (ADV_FEATURES, BASE_FEATURES, COHORT_COLUMNS, MODEL_FEATURES, MODEL_FEATURES_ADV,
                       model_matrix)

log = logging.getLogger(__name__)
AUDIT_ATTRIBUTES = ["gender", "disability", "age_band", "imd_band", "highest_education", "region"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clean(obj):
    """Make nested structures JSON-safe (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else round(v, 6)
    return obj


def _group_cv(n_splits: int):
    try:
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    except TypeError:  # older scikit-learn
        return GroupKFold(n_splits=n_splits)


def load_processed(path: Path = config.PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_out_of_time(df: pd.DataFrame):
    """Newest presentation = test. Students seen in the test set are removed from training."""
    test = df[df["code_presentation"] == config.TEST_PRESENTATION]
    train = df[df["code_presentation"] != config.TEST_PRESENTATION]
    train = train[~train["id_student"].isin(set(test["id_student"]))]
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
def candidates(use_lightgbm: bool = False) -> dict:
    out = {
        "Logistic Regression": (
            Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                      ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000))]),
            {"clf__C": [0.03, 0.1, 0.3, 1, 3, 10]}, 6),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=config.SEED, early_stopping=True),
            {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [3, 4, 6, None], "max_leaf_nodes": [15, 31],
             "min_samples_leaf": [20, 50, 100], "l2_regularization": [0.0, 1.0, 10.0], "max_iter": [150, 250]}, 5),
    }
    out["Extra Trees"] = (
        Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                  ("clf", ExtraTreesClassifier(n_estimators=150, random_state=config.SEED, n_jobs=1))]),
        {"clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [3, 8, 15], "clf__max_features": ["sqrt", 0.5]}, 3)
    if not use_lightgbm:
        return out
    try:
        from lightgbm import LGBMClassifier
        out["LightGBM"] = (
            LGBMClassifier(random_state=config.SEED, verbose=-1, n_jobs=1),
            {"n_estimators": [100, 200], "learning_rate": [0.03, 0.05, 0.1], "num_leaves": [8, 15, 31],
             "min_child_samples": [20, 50, 100], "reg_lambda": [0.0, 1.0, 10.0], "subsample": [0.8, 1.0],
             "subsample_freq": [1]}, 5)
    except Exception:  # noqa: BLE001
        log.info("LightGBM not installed; skipping that candidate.")
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def risk_metrics(y, p, thr=config.DECISION_THRESHOLD) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    k = max(int(0.2 * len(y)), 1)
    top = np.argsort(-p)[:k]
    fpr, tpr, _ = roc_curve(y, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 40).astype(int))
    q = pd.qcut(pd.Series(p), 10, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).agg(
        mean_pred=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size"))
    return {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": _ece(y, p), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_top20": float(y[top].mean()), "recall_top20": float(y[top].sum() / max(y.sum(), 1)),
        "lift_top20": float(y[top].mean() / max(y.mean(), 1e-9)),
        "roc_curve": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
        "calibration": {"mean_pred": cal["mean_pred"].tolist(), "frac_pos": cal["frac_pos"].tolist(),
                        "n": cal["n"].tolist()},
    }


def fairness_audit(test: pd.DataFrame, p: np.ndarray, thr=config.DECISION_THRESHOLD, min_n=200) -> dict:
    y = test["at_risk"].to_numpy()
    out = {}
    for attr in AUDIT_ATTRIBUTES:
        vals = test[attr].fillna("Unknown").astype(str)
        rows = []
        for g, idx in vals.groupby(vals).groups.items():
            ii = test.index.get_indexer(idx)
            if len(ii) < min_n:
                continue
            yy, pp = y[ii], p[ii]
            pred = pp >= thr
            row = {"group": g, "n": int(len(ii)), "base_rate": float(yy.mean()),
                   "mean_risk": float(pp.mean()), "flag_rate": float(pred.mean()),
                   "tpr": float(pred[yy == 1].mean()) if (yy == 1).any() else None,
                   "fpr": float(pred[yy == 0].mean()) if (yy == 0).any() else None,
                   "auc": float(roc_auc_score(yy, pp)) if 0 < yy.mean() < 1 else None}
            rows.append(row)
        if rows:
            tprs = [r["tpr"] for r in rows if r["tpr"] is not None]
            fprs = [r["fpr"] for r in rows if r["fpr"] is not None]
            out[attr] = {"groups": rows,
                         "tpr_gap": float(max(tprs) - min(tprs)) if tprs else None,
                         "fpr_gap": float(max(fprs) - min(fprs)) if fprs else None}
    return out


def drift_reference(X: pd.DataFrame) -> dict:
    ref = {}
    for col in BASE_FEATURES:
        s = X[col].dropna()
        if s.nunique() < 3:
            continue
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(s, bins=edges)
        ref[col] = {"edges": [None if not np.isfinite(e) else float(e) for e in edges],
                    "expected": (counts / counts.sum()).tolist()}
    return ref


# ---------------------------------------------------------------------------
# One checkpoint
# ---------------------------------------------------------------------------
def fit_checkpoint(train: pd.DataFrame, test: pd.DataFrame, week: int, n_jobs: int = 1,
                   use_lightgbm: bool = False, tier: str = "core") -> tuple[dict, dict]:
    t0 = time.time()
    Xtr, ytr, groups = model_matrix(train, tier), train["at_risk"].to_numpy(), train["id_student"].to_numpy()
    Xte, yte = model_matrix(test, tier), test["at_risk"].to_numpy()
    # Drop columns that carry no information at this checkpoint (e.g. no assessment due yet).
    feats = [c for c in (MODEL_FEATURES_ADV if tier == "advanced" else MODEL_FEATURES)
             if Xtr[c].nunique(dropna=True) > 1]
    Xtr, Xte = Xtr[feats], Xte[feats]
    cv = _group_cv(3)

    # 1) tuned candidates, compared by grouped cross-validation on the training period
    results, fitted = {}, {}
    for name, (est, grid, n_iter) in candidates(use_lightgbm).items():
        search = RandomizedSearchCV(est, grid, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                    random_state=config.SEED, n_jobs=n_jobs, refit=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(Xtr, ytr, groups=groups)
        results[name] = {"cv_auc": float(search.best_score_), "params": _clean(search.best_params_)}
        fitted[name] = search.best_estimator_
        log.info("  week %2d %-22s CV AUC %.4f", week, name, search.best_score_)
    # soft-voting ensemble of the tuned models
    members = [(n, fitted[n]) for n in ("HistGradientBoosting", "Extra Trees", "Logistic Regression") if n in fitted]
    ens = VotingClassifier(members, voting="soft")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ens_scores = cross_val_score(ens, Xtr, ytr, groups=groups, cv=cv, scoring="roc_auc")
        ens.fit(Xtr, ytr)
    results["Soft-Voting Ensemble"] = {"cv_auc": float(ens_scores.mean()), "params": {}}
    fitted["Soft-Voting Ensemble"] = ens
    log.info("  week %2d %-22s CV AUC %.4f", week, "Soft-Voting Ensemble", ens_scores.mean())
    best = max(results, key=lambda k: results[k]["cv_auc"])

    # 2) probability calibration on grouped folds
    splits = list(cv.split(Xtr, ytr, groups))
    cal = CalibratedClassifierCV(clone(fitted[best]), method="isotonic", cv=splits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal.fit(Xtr, ytr)
    raw_p = fitted[best].predict_proba(Xte)[:, 1]
    p = cal.predict_proba(Xte)[:, 1]
    metrics = risk_metrics(yte, p)
    metrics["brier_uncalibrated"] = float(brier_score_loss(yte, raw_p))
    metrics["ece_uncalibrated"] = _ece(yte, raw_p)

    # 3) four-outcome model (indicative probabilities)
    ymc_tr = train["final_result"].map({o: i for i, o in enumerate(config.OUTCOMES)}).to_numpy()
    ymc_te = test["final_result"].map({o: i for i, o in enumerate(config.OUTCOMES)}).to_numpy()
    outcome = HistGradientBoostingClassifier(random_state=config.SEED, early_stopping=True, max_iter=200,
                                             learning_rate=0.05, max_depth=4, min_samples_leaf=50)
    outcome.fit(Xtr, ymc_tr)
    pm = outcome.predict_proba(Xte)
    outcome_metrics = {"accuracy": float(accuracy_score(ymc_te, pm.argmax(1))),
                       "macro_f1": float(f1_score(ymc_te, pm.argmax(1), average="macro")),
                       "log_loss": float(log_loss(ymc_te, pm, labels=list(range(4))))}

    # 4) global importance, fairness, drift and reference values
    sample = Xte.sample(min(3000, len(Xte)), random_state=config.SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = permutation_importance(cal, sample, yte[Xte.index.get_indexer(sample.index)], scoring="roc_auc",
                                     n_repeats=4, random_state=config.SEED, n_jobs=1)
    importance = dict(zip(feats, imp.importances_mean.tolist()))

    ok = train["at_risk"] == 0
    num_cols = BASE_FEATURES + COHORT_COLUMNS + (ADV_FEATURES if tier == "advanced" else [])
    info = {
        "week": week, "tier": tier, "features": feats,
        "best_model": best, "candidates": results,
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_prevalence": float(ytr.mean()),
        "metrics": metrics, "outcome_metrics": outcome_metrics,
        "importance": importance,
        "fairness": fairness_audit(test.reset_index(drop=True), p),
        "drift_reference": drift_reference(train[BASE_FEATURES]),
        "typical": train[num_cols].median().to_dict(),
        "reference_success": train.loc[ok, num_cols].median().to_dict(),
        "feature_ranges": {c: [float(train[c].quantile(0.01)), float(train[c].quantile(0.99))] for c in BASE_FEATURES + ADV_FEATURES},
        "seconds": round(time.time() - t0, 1),
    }
    return info, {"risk": cal, "outcome": outcome, "features": feats}


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def train_all(df: pd.DataFrame, out_dir: Path = config.MODELS_DIR, weeks=None, use_lightgbm: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weeks = list(weeks or config.CHECKPOINT_WEEKS)
    train_all_, test_all = split_out_of_time(df)
    log.info("Train rows (all weeks): %d | Test rows: %d", len(train_all_), len(test_all))

    checkpoints, checkpoints_adv = {}, {}
    for w in weeks:
        tr = train_all_[train_all_["week"] == w].reset_index(drop=True)
        te = test_all[test_all["week"] == w].reset_index(drop=True)
        for tier, store, suffix in (("core", checkpoints, ""), ("advanced", checkpoints_adv, "_adv")):
            info, bundle = fit_checkpoint(tr, te, w, use_lightgbm=use_lightgbm, tier=tier)
            joblib.dump(bundle, out_dir / f"week_{w:02d}{suffix}.joblib", compress=3)
            store[str(w)] = info
            log.info("Week %2d %-8s done: %s | test AUC %.3f | acc %.3f | %.0fs", w, tier, info["best_model"],
                     info["metrics"]["roc_auc"], info["metrics"]["accuracy"], info["seconds"])

    # merge with earlier runs so weeks can be trained in several batches
    prev_path = out_dir / "metadata.json"
    if prev_path.exists():
        try:
            prev = json.loads(prev_path.read_text())
            if prev.get("sklearn_version") == sklearn.__version__:
                checkpoints = {**prev.get("checkpoints", {}), **_clean(checkpoints)}
                checkpoints_adv = {**prev.get("checkpoints_adv", {}), **_clean(checkpoints_adv)}
                weeks = sorted({int(w) for w in checkpoints})
        except Exception:  # noqa: BLE001
            pass
    fingerprint = hashlib.sha256(Path(config.PROCESSED_PATH).read_bytes()).hexdigest()[:16] \
        if Path(config.PROCESSED_PATH).exists() else "n/a"
    metadata = {
        "app": config.APP_NAME, "author": config.AUTHOR, "version": config.VERSION,
        "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "data_fingerprint": fingerprint, "dataset": config.DATASET_CITATION,
        "test_presentation": config.TEST_PRESENTATION,
        "model_features": MODEL_FEATURES, "base_features": BASE_FEATURES,
        "outcomes": config.OUTCOMES, "risk_thresholds": config.RISK_THRESHOLDS,
        "decision_threshold": config.DECISION_THRESHOLD,
        "weeks": weeks, "checkpoints": checkpoints, "checkpoints_adv": checkpoints_adv,
        "adv_features": ADV_FEATURES, "model_features_adv": MODEL_FEATURES_ADV,
    }
    (out_dir / "metadata.json").write_text(json.dumps(_clean(metadata), indent=1))
    return metadata

"""
Train, compare and select models for the KPI: P(SLA breach) at order time.

Models compared
  1. Logistic Regression  - interpretable linear baseline
  2. Random Forest        - bagged trees, captures non-linearity
  3. Gradient Boosting    - boosted trees, usually best on tabular data
Protocol
  * stratified 80/20 train/test split
  * 5-fold stratified cross-validation on the training set
  * decision threshold chosen on out-of-fold predictions (maximise F1),
    then applied unchanged to the untouched test set
  * extra temporal back-test (train on the past, test on the future)
"""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (ARTIFACTS, CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE, TARGET)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3,
                                                class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.06, max_depth=4,
                                                        subsample=0.85, random_state=RANDOM_STATE),
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def evaluate(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, yhat)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat)),
        "accuracy": float(accuracy_score(y, yhat)),
        "brier": float(brier_score_loss(y, p)),
        "confusion_matrix": confusion_matrix(y, yhat).tolist(),
    }


def _downsample_curve(x, y, n=120):
    idx = np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)
    return np.asarray(x)[idx].round(4).tolist(), np.asarray(y)[idx].round(4).tolist()


def train_all(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, curves = {}, {}
    for name, clf in make_models().items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", clf)])
        t0 = time.time()
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        cv_auc = roc_auc_score(y_tr, oof)
        fold_aucs = [roc_auc_score(y_tr.iloc[te], oof[te]) for _, te in cv.split(X_tr, y_tr)]
        thr = best_f1_threshold(y_tr, oof)
        pipe.fit(X_tr, y_tr)
        train_secs = time.time() - t0
        t1 = time.time()
        p_te = pipe.predict_proba(X_te)[:, 1]
        infer_ms = (time.time() - t1) / len(X_te) * 1000
        m = evaluate(y_te, p_te, thr)
        m.update(cv_roc_auc_mean=float(np.mean(fold_aucs)), cv_roc_auc_std=float(np.std(fold_aucs)),
                 threshold=thr, train_seconds=round(train_secs, 1), inference_ms_per_order=round(infer_ms, 4))
        results[name] = m
        fpr, tpr, _ = roc_curve(y_te, p_te)
        prec, rec, _ = precision_recall_curve(y_te, p_te)
        curves[name] = {"roc": _downsample_curve(fpr, tpr), "pr": _downsample_curve(rec, prec)}
        joblib.dump(pipe, ARTIFACTS / f"model_{name.lower().replace(' ', '_')}.joblib")
        print(f"  {name:20s} test AUC={m['roc_auc']:.3f}  F1={m['f1']:.3f}  CV AUC={m['cv_roc_auc_mean']:.3f}  ({train_secs:.0f}s)")

    # Selection rule: highest PR-AUC (best for imbalanced positives), tie-break ROC-AUC
    best = max(results, key=lambda k: (round(results[k]["pr_auc"], 3), results[k]["roc_auc"]))
    best_pipe = joblib.load(ARTIFACTS / f"model_{best.lower().replace(' ', '_')}.joblib")

    # feature importances (native) for tree models / coefficients for LR
    importances = {}
    for name in results:
        pipe = joblib.load(ARTIFACTS / f"model_{name.lower().replace(' ', '_')}.joblib")
        names = pipe.named_steps["prep"].get_feature_names_out()
        mdl = pipe.named_steps["model"]
        vals = np.abs(mdl.coef_[0]) if hasattr(mdl, "coef_") else mdl.feature_importances_
        s = pd.Series(vals, index=[n.split("__", 1)[1] for n in names]).sort_values(ascending=False).head(15)
        importances[name] = {"features": s.index.tolist(), "values": s.round(5).tolist()}

    # Temporal back-test for the selected model: train <= 2026-02-28, test after
    cut = pd.Timestamp("2026-03-01")
    past, future = df[df["order_timestamp"] < cut], df[df["order_timestamp"] >= cut]
    tpipe = Pipeline([("prep", make_preprocessor()), ("model", make_models()[best])])
    tpipe.fit(past[FEATURES], past[TARGET])
    pf = tpipe.predict_proba(future[FEATURES])[:, 1]
    temporal = evaluate(future[TARGET], pf, results[best]["threshold"])
    temporal.update(train_period=f"{past['order_timestamp'].min().date()} to 2026-02-28",
                    test_period=f"2026-03-01 to {future['order_timestamp'].max().date()}",
                    n_train=int(len(past)), n_test=int(len(future)))

    meta = {"best_model": best, "threshold": results[best]["threshold"], "features": FEATURES,
            "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
            "kpi": "Probability that an order breaches its delivery SLA (Standard 72h / Express 48h / Critical 36h), predicted at order time",
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "base_rate": float(y.mean())}
    joblib.dump({"pipeline": best_pipe, "meta": meta}, ARTIFACTS / "best_model.joblib")
    out = {"results": results, "curves": curves, "importances": importances,
           "temporal_backtest": temporal, "meta": meta}
    (ARTIFACTS / "model_comparison.json").write_text(json.dumps(out, indent=2))
    # keep the test split for explainability
    X_te.assign(**{TARGET: y_te}).to_csv(ARTIFACTS / "test_set.csv", index=False)
    print(f"Best model: {best}")
    return out

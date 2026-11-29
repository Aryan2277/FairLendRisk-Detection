"""Train baseline models, cross-validate them, log every run to MLflow, tune the decision
threshold and save the best model.

Workflow
  1. Each model is scored with stratified K-fold cross-validation on the TRAIN set only.
     The preprocessing sits inside the pipeline, so it is re-fitted on each fold's training
     part (no leakage into the validation part).
  2. Each model is then fitted on the full train set and evaluated ONCE on the test set.
  3. The best model is chosen by cross-validated ROC-AUC (never by test score).
  4. The decision threshold of the best model is tuned on out-of-fold predictions
     (train data only), because the default 0.5 is a poor fit for a ~24% default rate.
"""
import hashlib
import json
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, make_scorer,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (TRAIN_CSV, TEST_CSV, TARGET, RANDOM_STATE, MODEL_EXCLUDE,
                    MLFLOW_DB, EXPERIMENT_NAME, METRICS_JSON, MODEL_PATH, MODEL_META,
                    MODEL_SELECTION_METRIC, CV_FOLDS, THRESHOLD_METRIC)

CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def file_md5(path):
    """Fingerprint of a data file, so each run records exactly which data it used."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def build_preprocessor(X, scale):
    """Fill missing values and turn text columns into numbers.
    Fitted on training data only, then reused unchanged on the test data."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:                                   # only logistic regression needs scaling
        num_steps.append(("scale", StandardScaler()))

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])


def get_models(scale_pos_weight):
    """name -> (model, needs_scaling). Every model handles the ~24% / 76% class imbalance
    with class weights (src/imbalance_study.py compares this with resampling)."""
    return {
        "dummy": (DummyClassifier(strategy="prior"), False),
        "logreg": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
        "decision_tree": (DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, class_weight="balanced",
            random_state=RANDOM_STATE), False),
        "random_forest": (RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE), False),
        "extra_trees": (ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE), False),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, class_weight="balanced",
            random_state=RANDOM_STATE), False),
        "xgboost": (XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            n_jobs=-1, random_state=RANDOM_STATE), False),
        "lightgbm": (LGBMClassifier(
            n_estimators=300, learning_rate=0.1, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1), False),
    }


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]           # probability of default
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, proba


def excl_zero_income_scores(y, proba, income):
    """Zero-income loans are almost all defaults (99%), so they are easy to classify and
    lift the overall score. These scores leave them out, as a more honest comparison."""
    keep = (income != 0).to_numpy()
    return {"roc_auc_excl_zero_income": roc_auc_score(y[keep], proba[keep]),
            "pr_auc_excl_zero_income": average_precision_score(y[keep], proba[keep])}


def tune_threshold(y_true, proba, metric):
    """Threshold that maximises F-beta (metric 'f1' -> beta 1, 'f2' -> beta 2)."""
    beta = float(metric[1:])
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    fbeta = (1 + beta**2) * prec * rec / np.maximum(beta**2 * prec + rec, 1e-12)
    i = int(np.argmax(fbeta))
    return float(thr[i]), float(fbeta[i])


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    features = [c for c in train.columns if c not in [TARGET] + MODEL_EXCLUDE]
    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    print(f"Features: {len(features)} | train rows: {len(train):,} | test rows: {len(test):,} "
          f"| default rate {pos / (neg + pos):.3f} | {CV_FOLDS}-fold CV")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    all_metrics, fitted = {}, {}
    for name, (estimator, scale) in get_models(neg / pos).items():
        pipe = Pipeline([("prep", build_preprocessor(X_train, scale)), ("model", estimator)])
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=CV_SCORING,
                                   n_jobs=1, error_score="raise")
            cv_metrics = {}
            for k in CV_SCORING:
                cv_metrics[f"cv_{k}_mean"] = float(np.mean(cvres[f"test_{k}"]))
                cv_metrics[f"cv_{k}_std"] = float(np.std(cvres[f"test_{k}"]))

            pipe.fit(X_train, y_train)
            metrics, proba = evaluate(pipe, X_test, y_test)
            metrics.update(excl_zero_income_scores(y_test, proba, X_test["income"]))
            metrics.update(cv_metrics)
            metrics["seconds"] = time.time() - t0

            mlflow.log_param("model", name)
            mlflow.log_param("n_features", len(features))
            mlflow.log_param("excluded_features", ",".join(MODEL_EXCLUDE))
            mlflow.log_param("cv_folds", CV_FOLDS)
            mlflow.log_param("train_csv_md5", file_md5(TRAIN_CSV))
            mlflow.log_params({f"model__{k}": v for k, v in estimator.get_params().items()
                               if v is not None})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            # signature + example record exactly which input columns the model expects
            sample = X_train.head(1000)
            mlflow.sklearn.log_model(
                pipe, "model", serialization_format="cloudpickle",
                signature=infer_signature(sample, pipe.predict_proba(sample)),
                input_example=X_train.head(3))

        all_metrics[name] = metrics
        fitted[name] = pipe
        print(f"{name:22s} CV AUC={metrics['cv_roc_auc_mean']:.3f}+/-{metrics['cv_roc_auc_std']:.3f} | "
              f"test AUC={metrics['roc_auc']:.3f} (excl. zero income {metrics['roc_auc_excl_zero_income']:.3f}) "
              f"PR-AUC={metrics['pr_auc']:.3f} precision={metrics['precision']:.3f} "
              f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} ({metrics['seconds']:.0f}s)")

    METRICS_JSON.parent.mkdir(exist_ok=True)
    METRICS_JSON.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # Best model = highest cross-validated ROC-AUC (test set is not used for selection).
    candidates = {n: m for n, m in all_metrics.items() if n != "dummy"}
    best = max(candidates, key=lambda n: candidates[n][MODEL_SELECTION_METRIC])
    print(f"\nBest model by {MODEL_SELECTION_METRIC}: {best}")

    # Tune the decision threshold on out-of-fold predictions (train data only).
    oof = cross_val_predict(clone(fitted[best]), X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=1)[:, 1]
    threshold, oof_score = tune_threshold(y_train, oof, THRESHOLD_METRIC)
    tuned, _ = evaluate(fitted[best], X_test, y_test, threshold)
    default, _ = evaluate(fitted[best], X_test, y_test, 0.5)
    print(f"Tuned threshold ({THRESHOLD_METRIC}, from out-of-fold predictions): {threshold:.3f}")
    for label, m in (("threshold 0.50", default), (f"threshold {threshold:.2f}", tuned)):
        print(f"  {label}: precision={m['precision']:.3f} recall={m['recall']:.3f} "
              f"f1={m['f1']:.3f} accuracy={m['accuracy']:.3f}")
    with mlflow.start_run(run_name=f"{best}_tuned_threshold"):
        mlflow.log_param("model", best)
        mlflow.log_param("threshold_metric", THRESHOLD_METRIC)
        mlflow.log_metric("threshold", threshold)
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in tuned.items()})

    # Save the best model (full pipeline: preprocessing + model) as a standalone file,
    # so the API, SHAP and fairness code can load exactly what was trained.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(fitted[best], MODEL_PATH)
    MODEL_META.write_text(json.dumps({
        "model": best,
        "selected_by": MODEL_SELECTION_METRIC,
        "threshold": threshold,
        "threshold_metric": THRESHOLD_METRIC,
        "threshold_selected_on": "out-of-fold predictions on the train set",
        "target": TARGET,
        "input_columns": features,
        "excluded_from_model": MODEL_EXCLUDE,
        "train_csv_md5": file_md5(TRAIN_CSV),
        "test_metrics_at_0.5": default,
        "test_metrics_at_tuned_threshold": tuned,
    }, indent=2), encoding="utf-8")
    print(f"Saved best model ({best}) to {MODEL_PATH.name} and {MODEL_META.name}")


if __name__ == "__main__":
    main()

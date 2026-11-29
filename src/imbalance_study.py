"""Compare ways of handling the class imbalance (about 24% of loans default).

Strategies compared, for Logistic Regression and XGBoost:
  none          no correction at all (the model sees the raw 76% / 24% split)
  class_weight  defaulted loans count more in the loss (what train.py uses)
  undersample   randomly drop non-default rows until the classes are balanced
  smote         create synthetic default rows from neighbouring real ones

Resampling happens INSIDE each cross-validation fold and only on that fold's training part,
so the validation part always keeps the real class balance and nothing leaks.
Scores come from out-of-fold predictions on the TRAIN set; the test set is not used here.

Output: reports/imbalance_comparison.csv
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from config import TRAIN_CSV, TARGET, RANDOM_STATE, MODEL_EXCLUDE, CV_FOLDS, ROOT
from train import build_preprocessor, tune_threshold

OUT_CSV = ROOT / "reports" / "imbalance_comparison.csv"
STRATEGIES = ["none", "class_weight", "undersample", "smote"]


def make_estimator(model, strategy, scale_pos_weight):
    weighted = strategy == "class_weight"
    if model == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced" if weighted else None)
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1, eval_metric="logloss",
        scale_pos_weight=scale_pos_weight if weighted else 1.0,
        n_jobs=-1, random_state=RANDOM_STATE)


def make_pipeline(model, strategy, X, scale_pos_weight):
    steps = [("prep", build_preprocessor(X, scale=(model == "logreg")))]
    if strategy == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=RANDOM_STATE)))
    elif strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", make_estimator(model, strategy, scale_pos_weight)))
    return ImbPipeline(steps)


def main():
    train = pd.read_csv(TRAIN_CSV)
    features = [c for c in train.columns if c not in [TARGET] + MODEL_EXCLUDE]
    X, y = train[features], train[TARGET]
    spw = (y == 0).sum() / (y == 1).sum()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for model in ["logreg", "xgboost"]:
        for strategy in STRATEGIES:
            pipe = make_pipeline(model, strategy, X, spw)
            proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            pred = (proba >= 0.5).astype(int)
            thr, f1_tuned = tune_threshold(y, proba, "f1")
            rows.append({
                "model": model, "strategy": strategy,
                "roc_auc": roc_auc_score(y, proba),
                "pr_auc": average_precision_score(y, proba),
                "precision@0.5": precision_score(y, pred, zero_division=0),
                "recall@0.5": recall_score(y, pred, zero_division=0),
                "f1@0.5": f1_score(y, pred, zero_division=0),
                "best_threshold": thr,
                "f1@best_threshold": f1_tuned,
            })
            r = rows[-1]
            print(f"{model:8s} {strategy:13s} AUC={r['roc_auc']:.3f} PR-AUC={r['pr_auc']:.3f} | "
                  f"at 0.5: precision={r['precision@0.5']:.3f} recall={r['recall@0.5']:.3f} "
                  f"f1={r['f1@0.5']:.3f} | tuned threshold {thr:.2f}: f1={f1_tuned:.3f}")

    OUT_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()

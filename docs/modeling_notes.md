# Modeling notes

Generated from `reports/metrics.json`, `reports/imbalance_comparison.csv` and `models/model_meta.json`
(re-run `dvc repro` to refresh the numbers).

## Row policy (decided by the team)

| Rows | Count | Default rate | Decision |
|---|---:|---:|---|
| `age` missing | 200 | 100% | **Removed.** No demographic information to model or audit. |
| `income == 0` | 1,260 | 99.4% | **Kept.** Zero income is a valid applicant condition. |

After the filter: 148,470 rows, default rate 24.5% (train 118,776 / test 29,694, stratified, seed 42).

Consequences to be aware of:
- Zero-income loans are almost all defaults, so they are easy to classify and raise the overall score.
  To keep the comparison honest, every model is also scored **excluding** zero-income rows
  (`roc_auc_excl_zero_income`).
- A model trained without the missing-age rows never saw such applicants, so the API must reject them or
  send them to manual review.

## Models and cross-validation

8 models, each scored with stratified 5-fold cross-validation on the **train set only** (preprocessing is
inside the pipeline, so it is re-fitted on every fold), then fitted on the full train set and evaluated once
on the test set. The best model is chosen by **CV ROC-AUC**, not by the test score.

| Model | CV ROC-AUC (5-fold, train) | Test ROC-AUC | Test AUC excl. zero income | Test PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| dummy | 0.500 ± 0.000 | 0.500 | 0.500 | 0.245 | 0.000 | 0.000 | 0.000 |
| logreg | 0.710 ± 0.004 | 0.707 | 0.703 | 0.479 | 0.377 | 0.631 | 0.472 |
| decision_tree | 0.737 ± 0.004 | 0.736 | 0.727 | 0.535 | 0.461 | 0.549 | 0.502 |
| random_forest | 0.758 ± 0.004 | 0.759 | 0.751 | 0.566 | 0.448 | 0.622 | 0.521 |
| extra_trees | 0.730 ± 0.003 | 0.733 | 0.731 | 0.523 | 0.406 | 0.636 | 0.495 |
| hist_gradient_boosting | 0.768 ± 0.003 | 0.771 | 0.763 | 0.595 | 0.456 | 0.640 | 0.532 |
| xgboost | 0.769 ± 0.003 | 0.772 | 0.764 | 0.597 | 0.457 | 0.641 | 0.534 |
| lightgbm | 0.767 ± 0.004 | 0.771 | 0.763 | 0.597 | 0.459 | 0.639 | 0.535 |

Selected model: **xgboost** (highest CV ROC-AUC). The gaps between XGBoost, LightGBM and
HistGradientBoosting are within one standard deviation across folds, so they should be treated as tied.

## Class imbalance (about 24.5% of loans default)

Compared with out-of-fold predictions on the train set (resampling happens inside each fold, on the
fold's training part only):

| Model | Strategy | ROC-AUC | PR-AUC | Precision@0.5 | Recall@0.5 | F1@0.5 | Best threshold | F1 at best threshold |
|---|---|---|---|---|---|---|---|---|
| logreg | none | 0.711 | 0.485 | 0.660 | 0.180 | 0.283 | 0.24 | 0.475 |
| logreg | class_weight | 0.710 | 0.480 | 0.380 | 0.630 | 0.474 | 0.50 | 0.474 |
| logreg | undersample | 0.710 | 0.480 | 0.379 | 0.630 | 0.474 | 0.51 | 0.475 |
| logreg | smote | 0.709 | 0.481 | 0.379 | 0.629 | 0.473 | 0.45 | 0.475 |
| xgboost | none | 0.769 | 0.595 | 0.730 | 0.296 | 0.421 | 0.26 | 0.532 |
| xgboost | class_weight | 0.769 | 0.594 | 0.455 | 0.635 | 0.530 | 0.52 | 0.532 |
| xgboost | undersample | 0.766 | 0.588 | 0.445 | 0.644 | 0.526 | 0.55 | 0.529 |
| xgboost | smote | 0.769 | 0.594 | 0.734 | 0.294 | 0.420 | 0.27 | 0.532 |

Findings:
- **ROC-AUC and PR-AUC barely change with the strategy.** Imbalance handling does not improve how well the
  model ranks applicants. It moves where the 0.5 cutoff falls.
- **With no correction the model is too cautious:** at 0.5 it catches only 18% (Logistic Regression) to 30% (XGBoost)
  of defaults.
- **Class weights, undersampling and (for Logistic Regression) SMOTE all give similar results.** After tuning
  the threshold, F1 is about the same for every strategy.
- **Decision:** class weights plus a tuned threshold. It needs no extra data processing and no synthetic rows.
  SMOTE creates fractional values in one-hot columns, so it was kept only as a comparison.

## Decision threshold

The threshold for xgboost was tuned on out-of-fold predictions (train data only) to maximise
F1: **0.521**. Class weights already moved the scores close to 0.5, so the
gain is small:

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| 0.50 | 0.457 | 0.641 | 0.534 | 0.725 |
| 0.521 | 0.478 | 0.611 | 0.537 | 0.741 |

If the lender cares more about catching defaults than about false alarms, set `THRESHOLD_METRIC = "f2"`
in `src/config.py` to favour recall.

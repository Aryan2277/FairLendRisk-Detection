"""Project settings for FairLend. Change the policy here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_CSV = ROOT / "data" / "processed" / "clean.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"

TARGET = "Status"          # 1 = defaulted, 0 = did not default
TEST_SIZE = 0.2
RANDOM_STATE = 42          # fixed seed so the split is identical on every machine

# Columns removed before modelling, with the reason for each.
DROP_COLUMNS = {
    "ID": "row identifier, no predictive meaning",
    "year": "constant value (2019)",
    "rate_of_interest": "leakage: filled in only for loans that did not default",
    "Interest_rate_spread": "leakage: filled in only for loans that did not default",
    "Upfront_charges": "leakage: filled in only for loans that did not default",
    "credit_type": "leakage: category EQUI is 100% default; other categories carry no signal",
    "property_value": "leakage: missing in 100% of rows that defaulted",
    "LTV": "leakage: missing in 100% of rows that defaulted",
    "dtir1": "leakage: missing far more often for defaulted loans (68% vs 16%)",
}

# Row filters applied in prepare.py.
#   age missing -> 200 rows, all defaulted
#   income == 0 -> 1,260 rows, 99.4% defaulted
# Zero income is treated as a VALID applicant condition, so those rows are KEPT.
# Missing age is still removed (flip DROP_MISSING_AGE to compare results).
# NOTE: a model trained without the missing-age rows never saw such applicants,
# so the API must handle them itself (e.g. reject or send to manual review).
DROP_ZERO_INCOME = False
DROP_MISSING_AGE = True

# Sensitive attributes: kept in the data for the fairness audit later.
SENSITIVE_COLS = ["Gender", "age"]


# Columns kept in train/test files but NOT given to the model as inputs.
# Gender stays available for the fairness audit later.
MODEL_EXCLUDE = ["Gender"]

# Experiment tracking
MLFLOW_DB = ROOT / "mlflow.db"          # MLflow stores run info in this small database file
EXPERIMENT_NAME = "fairlend-baseline"
METRICS_JSON = ROOT / "reports" / "metrics.json"

# Trained model handed to the API / registry / fairness work (tracked by DVC, not Git).
MODEL_PATH = ROOT / "models" / "model.joblib"      # full pipeline: preprocessing + model
MODEL_META = ROOT / "models" / "model_meta.json"   # input columns, model name, metrics
MODEL_SELECTION_METRIC = "cv_roc_auc_mean"         # best model chosen on CV, never on the test set

# Cross-validation and imbalance handling (used by train.py)
CV_FOLDS = 5               # stratified, so every fold keeps the ~24% default rate
THRESHOLD_METRIC = "f1"    # decision threshold is tuned on out-of-fold predictions
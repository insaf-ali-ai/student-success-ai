"""Central configuration: branding, paths, checkpoints and risk policy."""

from pathlib import Path

# ---- Branding -------------------------------------------------------------
APP_NAME = "Student Success Early-Warning System"
AUTHOR = "Insaf"
VERSION = "1.0.0"
DATASET_CITATION = (
    "Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics "
    "dataset. Scientific Data 4, 170171. Licensed CC BY 4.0."
)

# ---- Paths ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
PROCESSED_PATH = DATA_DIR / "processed" / "checkpoint_features.csv.gz"
REPORTS_DIR = ROOT / "reports"
SAMPLE_DIR = ROOT / "sample_data"
DB_PATH = ROOT / "history.db"
METADATA_PATH = MODELS_DIR / "metadata.json"

# ---- Modelling ------------------------------------------------------------
# Weeks after course start at which a prediction can be made.
CHECKPOINT_WEEKS = [0, 4, 8, 12, 16, 20, 26, 30, 32]
# Out-of-time hold-out: the most recent presentation is never used for training.
TEST_PRESENTATION = "2014J"
OUTCOMES = ["Distinction", "Pass", "Fail", "Withdrawn"]
AT_RISK_OUTCOMES = {"Fail", "Withdrawn"}
SEED = 42

# ---- Risk policy ----------------------------------------------------------
# Calibrated probability of NOT completing successfully (Fail or Withdrawn).
RISK_THRESHOLDS = {"low": 0.35, "high": 0.65}
DECISION_THRESHOLD = 0.5  # used for accuracy / fairness reporting only
MAX_DAYS_SINCE_ACTIVITY = 90  # cap used for "days since last activity"
MIN_ROWS_FOR_COHORT_STATS = 30
MIN_ROWS_FOR_DRIFT = 50

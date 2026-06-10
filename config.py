# =============================================================================
# config.py — Central Configuration for House Price Prediction 2025
# =============================================================================

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR    = os.path.join(DATA_DIR, "raw")
PROC_DATA_DIR   = os.path.join(DATA_DIR, "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR       = os.path.join(OUTPUTS_DIR, "plots")
METRICS_DIR     = os.path.join(OUTPUTS_DIR, "metrics")

# ── Data Files ────────────────────────────────────────────────────────────────
RAW_DATA_FILE   = os.path.join(RAW_DATA_DIR,  "housing.csv")
PROC_DATA_FILE  = os.path.join(PROC_DATA_DIR, "housing_processed.csv")

# ── Model Persistence ─────────────────────────────────────────────────────────
MODEL_FILE      = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_FILE     = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_FILE    = os.path.join(MODELS_DIR, "feature_names.pkl")

# ── Target & Feature Columns ─────────────────────────────────────────────────
TARGET_COLUMN = "SalePrice"

NUMERIC_FEATURES = [
    "LotArea", "YearBuilt", "YearRemodAdd", "TotalBsmtSF",
    "GrLivArea", "FullBath", "BedroomAbvGr", "TotRmsAbvGrd",
    "GarageCars", "GarageArea", "OverallQual", "OverallCond",
]

CATEGORICAL_FEATURES = [
    "Neighborhood", "HouseStyle", "SaleCondition",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ── Model Hyperparameters ─────────────────────────────────────────────────────
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
CV_FOLDS      = 5

RIDGE_ALPHA   = 10.0

RF_PARAMS = {
    "n_estimators":     200,
    "max_depth":        15,
    "min_samples_split": 4,
    "min_samples_leaf":  2,
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,
}

# ── Plot Aesthetics ───────────────────────────────────────────────────────────
PLOT_STYLE   = "seaborn-v0_8-whitegrid"
PLOT_PALETTE = "coolwarm"
FIGURE_DPI   = 150
FIGURE_SIZE  = (12, 7)

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = os.path.join(OUTPUTS_DIR, "training.log")

# ── Ensure All Directories Exist ──────────────────────────────────────────────
for _dir in [RAW_DATA_DIR, PROC_DATA_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# =============================================================================
# preprocess.py — Data Preprocessing Pipeline
# =============================================================================

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATA_FILE, PROC_DATA_FILE, TARGET_COLUMN,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES,
    TEST_SIZE, RANDOM_STATE,
)
from utils import get_logger, timer, display_dataframe_info, missing_value_report

logger = get_logger("Preprocess")


# ── 1. Load ───────────────────────────────────────────────────────────────────

@timer
def load_raw_data(filepath: str = RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw CSV and run basic sanity checks."""
    logger.info(f"Loading raw data from: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Raw data not found at '{filepath}'.\n"
            "Run:  python generate_dataset.py"
        )
    df = pd.read_csv(filepath)
    display_dataframe_info(df, "Raw Dataset")
    return df


# ── 2. Missing Values ─────────────────────────────────────────────────────────

@timer
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputation strategy:
      • Numeric  → median (robust to outliers)
      • Categorical → mode
    """
    logger.info("Handling missing values …")
    report = missing_value_report(df)
    if not report.empty:
        logger.info(f"\n{report.to_string()}")

    df = df.copy()

    # Numeric imputation
    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  Imputed {col} with median = {median_val:.2f}")

    # Categorical imputation
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"  Imputed {col} with mode = '{mode_val}'")

    remaining = df.isnull().sum().sum()
    logger.info(f"  ✅ Missing values after imputation: {remaining}")
    return df


# ── 3. Feature Engineering ────────────────────────────────────────────────────

@timer
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that improve predictive power."""
    logger.info("Engineering new features …")
    df = df.copy()

    df["HouseAge"]       = 2024 - df["YearBuilt"]
    df["YearsSinceRemod"] = 2024 - df["YearRemodAdd"]
    df["TotalSF"]        = df["TotalBsmtSF"] + df["GrLivArea"]
    df["QualCondScore"]  = df["OverallQual"] * df["OverallCond"]
    df["BathPerBed"]     = df["FullBath"] / (df["BedroomAbvGr"].replace(0, 1))
    df["GaragePerCar"]   = df["GarageArea"] / (df["GarageCars"].replace(0, 1))

    new_features = [
        "HouseAge", "YearsSinceRemod", "TotalSF",
        "QualCondScore", "BathPerBed", "GaragePerCar",
    ]
    logger.info(f"  New features added: {new_features}")
    return df


# ── 4. Encode Categorical Features ───────────────────────────────────────────

@timer
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns (drop_first to avoid multicollinearity)."""
    logger.info("Encoding categorical features …")
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)
    logger.info(f"  Shape after encoding: {df.shape}")
    return df


# ── 5. Remove Outliers ────────────────────────────────────────────────────────

@timer
def remove_outliers(df: pd.DataFrame, col: str = TARGET_COLUMN, z_thresh: float = 3.5) -> pd.DataFrame:
    """Remove rows where the target exceeds z_thresh standard deviations."""
    before = len(df)
    mean, std = df[col].mean(), df[col].std()
    mask = np.abs((df[col] - mean) / std) < z_thresh
    df   = df[mask].reset_index(drop=True)
    logger.info(f"  Outlier removal: {before - len(df)} rows dropped (z > {z_thresh})")
    return df


# ── 6. Train / Test Split + Scaling ─────────────────────────────────────────

@timer
def split_and_scale(df: pd.DataFrame):
    """
    Returns
    -------
    X_train, X_test, y_train, y_test  (scaled numpy arrays / Series)
    scaler                             (fitted StandardScaler)
    feature_names                      (list of column names)
    """
    logger.info("Splitting and scaling data …")

    # Separate features and target
    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])

    # Drop non-modelling columns if present
    drop_cols = [c for c in ["YearBuilt", "YearRemodAdd"] if c in X.columns]
    X = X.drop(columns=drop_cols)

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    logger.info(f"  Train size : {X_train.shape}")
    logger.info(f"  Test size  : {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, feature_names


# ── 7. Full Pipeline ──────────────────────────────────────────────────────────

@timer
def run_preprocessing_pipeline():
    """Execute the complete preprocessing pipeline end-to-end."""
    logger.info("🚀 Starting preprocessing pipeline")

    df = load_raw_data()
    df = handle_missing_values(df)
    df = engineer_features(df)
    df = remove_outliers(df)
    df = encode_categoricals(df)

    # Persist processed data
    os.makedirs(os.path.dirname(PROC_DATA_FILE), exist_ok=True)
    df.to_csv(PROC_DATA_FILE, index=False)
    logger.info(f"  💾 Processed data saved → {PROC_DATA_FILE}")

    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    logger.info("✅  Preprocessing pipeline complete.")
    return X_train, X_test, y_train, y_test, scaler, feature_names


# ── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_preprocessing_pipeline()

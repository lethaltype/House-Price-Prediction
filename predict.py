# =============================================================================
# predict.py — Prediction Script for New House Data
# =============================================================================
# Usage (interactive):
#   python predict.py
#
# Usage (batch CSV):
#   python predict.py --input data/new_houses.csv --output outputs/predictions.csv
#
# Usage (single house JSON):
#   python predict.py --json '{"GrLivArea":1800,"OverallQual":7,"YearBuilt":2005,...}'
# =============================================================================

import os
import sys
import json
import argparse

import numpy  as np
import pandas as pd

from config     import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES
from save_model import load_model
from utils      import get_logger, print_section

logger = get_logger("Predict")

# ── Default example house ─────────────────────────────────────────────────────
EXAMPLE_HOUSE = {
    "LotArea":       9600,
    "YearBuilt":     2005,
    "YearRemodAdd":  2010,
    "TotalBsmtSF":   950,
    "GrLivArea":     1800,
    "FullBath":      2,
    "BedroomAbvGr":  3,
    "TotRmsAbvGrd":  7,
    "GarageCars":    2,
    "GarageArea":    440,
    "OverallQual":   7,
    "OverallCond":   5,
    "Neighborhood":  "CollgCr",
    "HouseStyle":    "2Story",
    "SaleCondition": "Normal",
}


# ── Feature Engineering (mirrors preprocess.py) ───────────────────────────────

def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering as during training."""
    df = df.copy()
    df["HouseAge"]        = 2024 - df["YearBuilt"]
    df["YearsSinceRemod"] = 2024 - df["YearRemodAdd"]
    df["TotalSF"]         = df["TotalBsmtSF"] + df["GrLivArea"]
    df["QualCondScore"]   = df["OverallQual"]  * df["OverallCond"]
    df["BathPerBed"]      = df["FullBath"] / (df["BedroomAbvGr"].replace(0, 1))
    df["GaragePerCar"]    = df["GarageArea"]   / (df["GarageCars"].replace(0, 1))
    return df


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the same categorical columns as during training."""
    from config import CATEGORICAL_FEATURES
    return pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)


def _align_to_training(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Ensure the prediction DataFrame has exactly the columns that the model
    was trained on (add missing dummies as 0, drop extras).
    """
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    return df[feature_names]


# ── Core Prediction Function ──────────────────────────────────────────────────

def predict(house_data: dict | list[dict]) -> pd.DataFrame:
    """
    Predict sale prices for one or more houses.

    Parameters
    ----------
    house_data : dict or list of dicts with house feature values

    Returns
    -------
    DataFrame with input features + PredictedPrice column
    """
    if isinstance(house_data, dict):
        house_data = [house_data]

    model, scaler, feature_names = load_model()

    df = pd.DataFrame(house_data)

    # Fill any missing numeric fields with sensible defaults
    defaults = {
        "LotArea": 9000, "YearBuilt": 2000, "YearRemodAdd": 2005,
        "TotalBsmtSF": 900, "GrLivArea": 1500, "FullBath": 2,
        "BedroomAbvGr": 3, "TotRmsAbvGrd": 7, "GarageCars": 2,
        "GarageArea": 440, "OverallQual": 6, "OverallCond": 5,
        "Neighborhood": "CollgCr", "HouseStyle": "1Story",
        "SaleCondition": "Normal",
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    df = _engineer(df)
    df = _encode(df)

    # Drop training-time exclusions
    drop_cols = [c for c in ["YearBuilt", "YearRemodAdd"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    df_aligned = _align_to_training(df, feature_names)
    X_scaled   = scaler.transform(df_aligned)
    prices     = model.predict(X_scaled)

    result = pd.DataFrame(house_data)
    result["PredictedPrice"] = prices.round(0).astype(int)
    return result


# ── Interactive CLI ───────────────────────────────────────────────────────────

def interactive_predict() -> None:
    """Walk the user through entering house features interactively."""
    print_section("🏡 Interactive House Price Predictor")
    print("Press ENTER to accept the default value shown in [ ].\n")

    prompts = [
        ("GrLivArea",    "Above-ground living area (sq ft)",  1500),
        ("TotalBsmtSF",  "Total basement area (sq ft)",       900),
        ("OverallQual",  "Overall quality (1–10)",            6),
        ("OverallCond",  "Overall condition (1–10)",          5),
        ("YearBuilt",    "Year built",                        2000),
        ("YearRemodAdd", "Year remodelled",                   2005),
        ("LotArea",      "Lot area (sq ft)",                  9000),
        ("GrLivArea",    "Garage area (sq ft)",               440),
        ("GarageCars",   "Garage car capacity",               2),
        ("FullBath",     "Number of full bathrooms",          2),
        ("BedroomAbvGr", "Number of bedrooms above grade",    3),
        ("TotRmsAbvGrd", "Total rooms above grade",           7),
    ]

    house = dict(EXAMPLE_HOUSE)   # start from defaults
    for field, label, default in prompts:
        raw = input(f"  {label} [{default}]: ").strip()
        try:
            house[field] = float(raw) if raw else default
        except ValueError:
            house[field] = default

    result = predict(house)
    price  = result["PredictedPrice"].iloc[0]

    print("\n" + "="*55)
    print("  PREDICTED SALE PRICE")
    print("="*55)
    print(f"  💰  ${price:,.0f}")
    print("="*55 + "\n")


# ── Batch CSV Prediction ──────────────────────────────────────────────────────

def batch_predict(input_path: str, output_path: str) -> None:
    """Predict prices for every row in a CSV file."""
    logger.info(f"Batch prediction from: {input_path}")
    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    df      = pd.read_csv(input_path)
    result  = predict(df.to_dict("records"))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info(f"  ✅ {len(result)} predictions saved → {output_path}")
    print(result[["PredictedPrice"]].describe().round(0))


# ── Demo: Single House Example ────────────────────────────────────────────────

def demo_prediction() -> None:
    """Predict price for the built-in example house."""
    print_section("🏡  Demo Prediction — Example House")
    result = predict(EXAMPLE_HOUSE)
    price  = result["PredictedPrice"].iloc[0]

    print("\n  Input Features:")
    for k, v in EXAMPLE_HOUSE.items():
        print(f"    {k:20s}: {v}")

    print(f"\n  💰  Predicted Sale Price: ${price:,.0f}\n")


# ── Argparse entry point ──────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="House Price Prediction — Inference")
    p.add_argument("--input",       type=str, help="Path to input CSV for batch prediction")
    p.add_argument("--output",      type=str, default="outputs/predictions.csv",
                   help="Path to save batch prediction results")
    p.add_argument("--json",        type=str, help="Single house as JSON string")
    p.add_argument("--interactive", action="store_true", help="Run interactive CLI predictor")
    p.add_argument("--demo",        action="store_true", help="Run demo prediction")
    return p.parse_args()


def main():
    args = parse_args()

    if args.input:
        batch_predict(args.input, args.output)
    elif args.json:
        house  = json.loads(args.json)
        result = predict(house)
        price  = result["PredictedPrice"].iloc[0]
        print(f"  💰  Predicted Sale Price: ${price:,.0f}")
    elif args.interactive:
        interactive_predict()
    else:
        # Default: demo then prompt for interactive
        demo_prediction()
        again = input("Run interactive predictor? [y/N]: ").strip().lower()
        if again == "y":
            interactive_predict()


if __name__ == "__main__":
    main()

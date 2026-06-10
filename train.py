# =============================================================================
# train.py — Main Training Orchestrator
# =============================================================================
# Usage:
#   python generate_dataset.py   # once, to create synthetic data
#   python train.py              # runs full pipeline
# =============================================================================

import os
import sys
import time
import argparse

from utils          import get_logger, print_section, timestamp
from preprocess     import run_preprocessing_pipeline
from eda            import run_eda
from model_selection import run_model_selection
from evaluation     import evaluate_all_models, run_full_evaluation
from save_model     import save_model

logger = get_logger("Train")


def parse_args():
    parser = argparse.ArgumentParser(
        description="House Price Prediction 2025 — Training Pipeline"
    )
    parser.add_argument(
        "--skip-eda", action="store_true",
        help="Skip EDA plots (faster iteration)"
    )
    parser.add_argument(
        "--model", choices=["LinearRegression", "RidgeRegression", "RandomForest"],
        default=None,
        help="Force selection of a specific model instead of best CV model"
    )
    return parser.parse_args()


def main():
    args  = parse_args()
    start = time.perf_counter()

    print_section("🏡  House Price Prediction 2025 — Training Pipeline")
    logger.info(f"Run ID: {timestamp()}")

    # ── Step 1: EDA ───────────────────────────────────────────────────────────
    if not args.skip_eda:
        print_section("Step 1/5 — Exploratory Data Analysis")
        try:
            run_eda()
        except FileNotFoundError as e:
            logger.error(f"{e}\n  Run:  python generate_dataset.py  first.")
            sys.exit(1)
    else:
        logger.info("Step 1/5 — EDA skipped (--skip-eda flag)")

    # ── Step 2: Preprocessing ─────────────────────────────────────────────────
    print_section("Step 2/5 — Data Preprocessing")
    try:
        X_train, X_test, y_train, y_test, scaler, feature_names = run_preprocessing_pipeline()
    except FileNotFoundError as e:
        logger.error(f"{e}\n  Run:  python generate_dataset.py  first.")
        sys.exit(1)

    # ── Step 3: Model Selection ───────────────────────────────────────────────
    print_section("Step 3/5 — Model Selection & Cross-Validation")
    best_name, best_model, cv_results, all_models = run_model_selection(X_train, y_train)

    if args.model:
        best_name  = args.model
        best_model = all_models[best_name]
        logger.info(f"  Override: using forced model → {best_name}")

    # ── Step 4: Evaluate All Models on Test Set ───────────────────────────────
    print_section("Step 4/5 — Test-Set Evaluation")
    # Fit all models before evaluation
    for name, model in all_models.items():
        model.fit(X_train, y_train)

    test_metrics = evaluate_all_models(all_models, X_train, X_test, y_train, y_test)

    # Full diagnostic for best model
    best_model.fit(X_train, y_train)
    best_metrics = run_full_evaluation(best_model, best_name, X_test, y_test, feature_names)

    # ── Step 5: Save Best Model ───────────────────────────────────────────────
    print_section("Step 5/5 — Saving Best Model")
    save_model(
        model=best_model,
        scaler=scaler,
        feature_names=feature_names,
        metadata={
            "best_model":    best_name,
            "cv_r2":         float(cv_results.loc[best_name, "CV_R2_Mean"]),
            "test_r2":       best_metrics["R2"],
            "test_rmse":     best_metrics["RMSE"],
            "test_mae":      best_metrics["MAE"],
            "test_mape":     best_metrics["MAPE"],
            "n_train":       int(X_train.shape[0]),
            "n_test":        int(X_test.shape[0]),
        }
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - start
    print_section("✅  Training Complete")
    logger.info(f"  Best Model : {best_name}")
    logger.info(f"  Test R²    : {best_metrics['R2']:.4f}")
    logger.info(f"  Test RMSE  : ${best_metrics['RMSE']:,.0f}")
    logger.info(f"  Test MAE   : ${best_metrics['MAE']:,.0f}")
    logger.info(f"  Test MAPE  : {best_metrics['MAPE']:.1f}%")
    logger.info(f"  Wall time  : {elapsed:.1f}s")
    logger.info("  Run  python predict.py  to make predictions on new data.")


if __name__ == "__main__":
    main()

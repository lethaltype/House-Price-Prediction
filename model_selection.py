# =============================================================================
# model_selection.py — Model Definitions & Cross-Validated Comparison
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model  import LinearRegression, Ridge
from sklearn.ensemble      import RandomForestRegressor
from sklearn.model_selection import cross_validate, KFold

from config import (
    RANDOM_STATE, CV_FOLDS, RIDGE_ALPHA, RF_PARAMS, FIGURE_SIZE,
)
from utils import get_logger, timer, set_plot_style, save_figure, print_section

logger = get_logger("ModelSelection")


# ── Model Registry ────────────────────────────────────────────────────────────

def get_models() -> dict:
    """Return a dictionary of {name: sklearn estimator}."""
    return {
        "LinearRegression": LinearRegression(),
        "RidgeRegression":  Ridge(alpha=RIDGE_ALPHA),
        "RandomForest":     RandomForestRegressor(**RF_PARAMS),
    }


# ── Cross-Validation ──────────────────────────────────────────────────────────

@timer
def cross_validate_models(
    models: dict,
    X_train: np.ndarray,
    y_train: pd.Series,
) -> pd.DataFrame:
    """
    Run K-Fold CV for every model and return a summary DataFrame.

    Metrics computed: RMSE, MAE, R²
    """
    logger.info(f"Running {CV_FOLDS}-fold cross-validation …")
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, model in models.items():
        logger.info(f"  ▶  {name}")
        cv = cross_validate(
            model, X_train, y_train,
            cv=kf,
            scoring={
                "r2":      "r2",
                "neg_mae": "neg_mean_absolute_error",
                "neg_mse": "neg_mean_squared_error",
            },
            return_train_score=True,
            n_jobs=-1,
        )
        rmse_scores = np.sqrt(-cv["test_neg_mse"])
        results.append({
            "Model":        name,
            "CV_R2_Mean":   cv["test_r2"].mean(),
            "CV_R2_Std":    cv["test_r2"].std(),
            "CV_RMSE_Mean": rmse_scores.mean(),
            "CV_RMSE_Std":  rmse_scores.std(),
            "CV_MAE_Mean":  (-cv["test_neg_mae"]).mean(),
            "Train_R2":     cv["train_r2"].mean(),
        })
        logger.info(
            f"     R² = {cv['test_r2'].mean():.4f} ± {cv['test_r2'].std():.4f}  |  "
            f"RMSE = {rmse_scores.mean():,.0f} ± {rmse_scores.std():,.0f}"
        )

    df_results = pd.DataFrame(results).set_index("Model")
    return df_results


# ── Select Best Model ─────────────────────────────────────────────────────────

def select_best_model(cv_results: pd.DataFrame, models: dict):
    """Return the best model name and instance based on highest CV R²."""
    best_name = cv_results["CV_R2_Mean"].idxmax()
    best_model = models[best_name]
    logger.info(f"  🏆 Best model selected: {best_name} "
                f"(CV R² = {cv_results.loc[best_name, 'CV_R2_Mean']:.4f})")
    return best_name, best_model


# ── Visualisations ────────────────────────────────────────────────────────────

@timer
def plot_cv_comparison(cv_results: pd.DataFrame) -> None:
    """Side-by-side bar charts comparing CV metrics across models."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Cross-Validation Model Comparison", fontsize=16, fontweight="bold")

    colors = ["#4C72B0", "#55A868", "#C44E52"]

    # R² Score
    bars = axes[0].bar(
        cv_results.index, cv_results["CV_R2_Mean"],
        yerr=cv_results["CV_R2_Std"], color=colors,
        capsize=5, edgecolor="white", error_kw={"linewidth": 1.5},
    )
    axes[0].set_title("R² Score (higher is better)", fontweight="bold")
    axes[0].set_ylabel("R²")
    axes[0].set_ylim(0, 1.05)
    for bar, val in zip(bars, cv_results["CV_R2_Mean"]):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    # RMSE
    bars = axes[1].bar(
        cv_results.index, cv_results["CV_RMSE_Mean"],
        yerr=cv_results["CV_RMSE_Std"], color=colors,
        capsize=5, edgecolor="white", error_kw={"linewidth": 1.5},
    )
    axes[1].set_title("RMSE (lower is better)", fontweight="bold")
    axes[1].set_ylabel("RMSE ($)")
    for bar, val in zip(bars, cv_results["CV_RMSE_Mean"]):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                     f"${val:,.0f}", ha="center", fontsize=9, fontweight="bold")

    # MAE
    bars = axes[2].bar(
        cv_results.index, cv_results["CV_MAE_Mean"],
        color=colors, edgecolor="white",
    )
    axes[2].set_title("MAE (lower is better)", fontweight="bold")
    axes[2].set_ylabel("MAE ($)")
    for bar, val in zip(bars, cv_results["CV_MAE_Mean"]):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                     f"${val:,.0f}", ha="center", fontsize=9, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    save_figure(fig, "08_cv_model_comparison.png")


@timer
def plot_train_vs_cv_r2(cv_results: pd.DataFrame) -> None:
    """Grouped bars: Train R² vs CV R² (diagnose over-fitting)."""
    set_plot_style()
    x = np.arange(len(cv_results))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, cv_results["Train_R2"],   width, label="Train R²",  color="#4C72B0", edgecolor="white")
    ax.bar(x + width/2, cv_results["CV_R2_Mean"], width, label="CV R²",     color="#55A868", edgecolor="white",
           yerr=cv_results["CV_R2_Std"], capsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels(cv_results.index, rotation=15)
    ax.set_ylim(0, 1.1)
    ax.set_title("Train vs CV R² — Overfitting Diagnostic", fontsize=14, fontweight="bold")
    ax.set_ylabel("R²")
    ax.legend()
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_figure(fig, "09_train_vs_cv_r2.png")


# ── CLI ───────────────────────────────────────────────────────────────────────

@timer
def run_model_selection(X_train, y_train):
    """Full model-selection workflow. Returns (best_name, best_model, cv_results)."""
    print_section("Model Selection & Cross-Validation")

    models     = get_models()
    cv_results = cross_validate_models(models, X_train, y_train)

    print_section("Cross-Validation Results")
    print(cv_results.round(4).to_string())

    plot_cv_comparison(cv_results)
    plot_train_vs_cv_r2(cv_results)

    best_name, best_model = select_best_model(cv_results, models)
    logger.info("✅  Model selection complete.")
    return best_name, best_model, cv_results, models


if __name__ == "__main__":
    from preprocess import run_preprocessing_pipeline
    X_train, X_test, y_train, y_test, scaler, feature_names = run_preprocessing_pipeline()
    run_model_selection(X_train, y_train)

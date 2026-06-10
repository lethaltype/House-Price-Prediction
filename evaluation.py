# =============================================================================
# evaluation.py — Model Evaluation & Diagnostic Visualisations
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config import FIGURE_SIZE
from utils import (
    get_logger, timer, set_plot_style, save_figure,
    save_metrics, print_section,
)

logger = get_logger("Evaluation")


# ── Core Metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, label: str = "") -> dict:
    """Return RMSE, MAE, R², and MAPE for a set of predictions."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1, None))) * 100

    metrics = {
        "RMSE":  round(rmse, 2),
        "MAE":   round(mae,  2),
        "R2":    round(r2,   4),
        "MAPE":  round(mape, 2),
    }
    if label:
        logger.info(
            f"  [{label}]  R² = {r2:.4f}  |  RMSE = ${rmse:,.0f}"
            f"  |  MAE = ${mae:,.0f}  |  MAPE = {mape:.1f}%"
        )
    return metrics


def evaluate_all_models(
    models: dict,
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: pd.Series,
    y_test:  pd.Series,
) -> pd.DataFrame:
    """
    Fit all models on the training set, evaluate on the test set,
    and return a comparison DataFrame.
    """
    print_section("Test-Set Evaluation — All Models")
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        m = compute_metrics(y_test, y_pred, label=name)
        m["Model"] = name
        rows.append(m)

    df = pd.DataFrame(rows).set_index("Model")
    print(df.to_string())
    save_metrics(df.reset_index().to_dict("list"), "all_model_metrics.json")
    return df


# ── Visualisations ────────────────────────────────────────────────────────────

@timer
def plot_actual_vs_predicted(y_test, y_pred, model_name: str = "Model") -> None:
    """Scatter plot: actual vs predicted prices with perfect-prediction line."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(9, 8))

    ax.scatter(y_test, y_pred, alpha=0.4, s=20, color="#4C72B0", label="Predictions")

    # Perfect prediction line
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Perfect Prediction")

    # ±15 % tolerance band
    ax.fill_between([lo, hi], [lo*0.85, hi*0.85], [lo*1.15, hi*1.15],
                    alpha=0.08, color="green", label="±15% band")

    metrics = compute_metrics(y_test, y_pred)
    ax.set_title(
        f"{model_name} — Actual vs Predicted\n"
        f"R² = {metrics['R2']:.4f}  |  RMSE = ${metrics['RMSE']:,.0f}  |  MAE = ${metrics['MAE']:,.0f}",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Actual Sale Price ($)")
    ax.set_ylabel("Predicted Sale Price ($)")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "10_actual_vs_predicted.png")


@timer
def plot_residuals(y_test, y_pred, model_name: str = "Model") -> None:
    """Residuals vs predicted + residual histogram."""
    set_plot_style()
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{model_name} — Residual Analysis", fontsize=15, fontweight="bold")

    # Residuals vs Fitted
    axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color="#4C72B0")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].axhline( residuals.std(), color="orange", linestyle=":", alpha=0.7, label="+1σ")
    axes[0].axhline(-residuals.std(), color="orange", linestyle=":", alpha=0.7, label="-1σ")
    axes[0].set_xlabel("Predicted Sale Price ($)")
    axes[0].set_ylabel("Residuals ($)")
    axes[0].set_title("Residuals vs Fitted")
    axes[0].legend()

    # Residual histogram
    axes[1].hist(residuals, bins=50, color="#55A868", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="red", linewidth=1.5, linestyle="--")
    axes[1].set_xlabel("Residuals ($)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residual Distribution  (σ = ${residuals.std():,.0f})")

    plt.tight_layout()
    save_figure(fig, "11_residuals.png")


@timer
def plot_feature_importance(model, feature_names: list, top_n: int = 20) -> None:
    """
    Feature importance bar chart.
    Works with RandomForest (feature_importances_) and linear models (coef_).
    """
    set_plot_style()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title       = "Random Forest — Feature Importances (MDI)"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        title       = "Linear Model — |Coefficient| Importance"
    else:
        logger.warning("Model has no feature_importances_ or coef_ — skipping plot.")
        return

    fi = pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    colors  = sns.color_palette("Blues_r", n_colors=len(fi))
    fi.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    save_figure(fig, "12_feature_importance.png")


@timer
def plot_error_distribution(y_test, y_pred, model_name: str = "Model") -> None:
    """Histogram of absolute percentage errors."""
    set_plot_style()
    ape = np.abs((y_test - y_pred) / np.clip(np.abs(y_test), 1, None)) * 100

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.hist(ape, bins=50, color="#C44E52", edgecolor="white", alpha=0.85)
    ax.axvline(ape.median(), color="blue",  linewidth=1.5, linestyle="--",
               label=f"Median = {ape.median():.1f}%")
    ax.axvline(10, color="green", linewidth=1.5, linestyle=":",
               label="10% threshold")
    ax.set_xlabel("Absolute Percentage Error (%)")
    ax.set_ylabel("Count")
    ax.set_title(f"{model_name} — Error Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "13_error_distribution.png")


@timer
def plot_prediction_confidence(y_test, y_pred, model_name: str = "Model") -> None:
    """Sorted actual vs predicted — visualise prediction confidence."""
    set_plot_style()
    sort_idx = np.argsort(y_test.values)
    actual   = y_test.values[sort_idx]
    pred     = y_pred[sort_idx]
    x        = np.arange(len(actual))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, actual, label="Actual",    color="#4C72B0", linewidth=1.2, alpha=0.8)
    ax.plot(x, pred,   label="Predicted", color="#C44E52", linewidth=1.2, alpha=0.8, linestyle="--")
    ax.fill_between(x, actual, pred, alpha=0.15, color="grey", label="Error")
    ax.set_xlabel("Houses (sorted by actual price)")
    ax.set_ylabel("Sale Price ($)")
    ax.set_title(f"{model_name} — Sorted Predictions vs Actuals", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "14_prediction_confidence.png")


# ── Full Evaluation Workflow ──────────────────────────────────────────────────

@timer
def run_full_evaluation(best_model, best_name, X_test, y_test, feature_names):
    """Generate all diagnostic plots for the best model."""
    print_section(f"Full Evaluation — {best_name}")
    y_pred = best_model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred, label=best_name)

    plot_actual_vs_predicted(y_test, y_pred, best_name)
    plot_residuals(y_test, y_pred, best_name)
    plot_feature_importance(best_model, feature_names)
    plot_error_distribution(y_test, y_pred, best_name)
    plot_prediction_confidence(y_test, y_pred, best_name)

    save_metrics(metrics, "best_model_metrics.json")
    logger.info("✅  Evaluation complete. All plots saved.")
    return metrics

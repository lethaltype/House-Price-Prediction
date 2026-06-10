# =============================================================================
# eda.py — Exploratory Data Analysis
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from config import (
    RAW_DATA_FILE, TARGET_COLUMN,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    FIGURE_SIZE,
)
from utils import (
    get_logger, timer, set_plot_style, save_figure,
    missing_value_report, check_outliers_iqr, print_section,
)

logger = get_logger("EDA")


@timer
def load_data(filepath: str = RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw data for EDA."""
    logger.info(f"Loading data from {filepath}")
    return pd.read_csv(filepath)


@timer
def plot_target_distribution(df: pd.DataFrame) -> None:
    """Histogram + Q-Q plot of SalePrice and log(SalePrice)."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Target Variable — SalePrice Distribution", fontsize=16, fontweight="bold")

    # Raw price histogram
    axes[0, 0].hist(df[TARGET_COLUMN], bins=50, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[0, 0].set_title("SalePrice — Histogram")
    axes[0, 0].set_xlabel("Sale Price ($)")
    axes[0, 0].set_ylabel("Frequency")

    # Log price histogram
    log_price = np.log1p(df[TARGET_COLUMN])
    axes[0, 1].hist(log_price, bins=50, color="#55A868", edgecolor="white", alpha=0.85)
    axes[0, 1].set_title("log(SalePrice) — Histogram")
    axes[0, 1].set_xlabel("log(Sale Price)")
    axes[0, 1].set_ylabel("Frequency")

    # Q-Q plot — raw
    stats.probplot(df[TARGET_COLUMN], dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("SalePrice — Q-Q Plot")

    # Q-Q plot — log
    stats.probplot(log_price, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("log(SalePrice) — Q-Q Plot")

    plt.tight_layout()
    save_figure(fig, "01_target_distribution.png")
    logger.info("  Target distribution plot saved.")


@timer
def plot_missing_values(df: pd.DataFrame) -> None:
    """Bar chart of missing-value percentages."""
    report = missing_value_report(df)
    if report.empty:
        logger.info("  No missing values found — skipping plot.")
        return

    set_plot_style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    report["Missing %"].plot(kind="barh", ax=ax, color="#C44E52", edgecolor="white")
    ax.set_title("Missing Values by Column (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Missing %")
    ax.set_ylabel("Column")
    for bar in ax.patches:
        ax.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%",
            va="center", fontsize=9,
        )
    plt.tight_layout()
    save_figure(fig, "02_missing_values.png")


@timer
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of Pearson correlations among numeric features + target."""
    set_plot_style()
    cols = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    corr = df[cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, linewidths=0.5,
        annot_kws={"size": 8}, ax=ax,
    )
    ax.set_title("Correlation Heatmap — Numeric Features", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "03_correlation_heatmap.png")


@timer
def plot_top_correlations(df: pd.DataFrame, top_n: int = 10) -> None:
    """Horizontal bar chart — features most correlated with SalePrice."""
    set_plot_style()
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    corr = df[cols + [TARGET_COLUMN]].corr()[TARGET_COLUMN].drop(TARGET_COLUMN)
    corr = corr.abs().sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4C72B0" if v >= 0 else "#C44E52" for v in corr.values]
    corr.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title(f"Top {top_n} Features Correlated with SalePrice", fontsize=14, fontweight="bold")
    ax.set_xlabel("|Pearson Correlation|")
    ax.axvline(0.5, color="red", linestyle="--", alpha=0.6, label="r = 0.5")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "04_top_correlations.png")


@timer
def plot_scatter_vs_target(df: pd.DataFrame) -> None:
    """Scatter plots: top numeric features vs SalePrice."""
    set_plot_style()
    key_features = [
        ("GrLivArea",   "Above-ground Living Area (sq ft)"),
        ("OverallQual", "Overall Quality Score"),
        ("TotalBsmtSF", "Total Basement Area (sq ft)"),
        ("GarageArea",  "Garage Area (sq ft)"),
    ]
    key_features = [(c, l) for c, l in key_features if c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Key Features vs SalePrice", fontsize=16, fontweight="bold")

    for ax, (col, label) in zip(axes.flat, key_features):
        ax.scatter(df[col], df[TARGET_COLUMN], alpha=0.35, s=15, color="#4C72B0")
        # Trend line
        m, b = np.polyfit(df[col].fillna(df[col].median()), df[TARGET_COLUMN], 1)
        x_line = np.linspace(df[col].min(), df[col].max(), 200)
        ax.plot(x_line, m * x_line + b, "r-", linewidth=1.5, label="Trend")
        ax.set_xlabel(label)
        ax.set_ylabel("Sale Price ($)")
        ax.set_title(col)
        ax.legend()

    plt.tight_layout()
    save_figure(fig, "05_scatter_vs_target.png")


@timer
def plot_categorical_boxplots(df: pd.DataFrame) -> None:
    """Box plots: categorical feature distributions against SalePrice."""
    set_plot_style()
    cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if not cats:
        return

    fig, axes = plt.subplots(1, len(cats), figsize=(6 * len(cats), 6))
    if len(cats) == 1:
        axes = [axes]

    for ax, col in zip(axes, cats):
        order = (
            df.groupby(col)[TARGET_COLUMN].median()
            .sort_values(ascending=False).index
        )
        sns.boxplot(data=df, x=col, y=TARGET_COLUMN, order=order,
                    palette="Set2", ax=ax)
        ax.set_title(f"SalePrice by {col}", fontsize=13, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Sale Price ($)")
        ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_figure(fig, "06_categorical_boxplots.png")


@timer
def plot_price_per_year(df: pd.DataFrame) -> None:
    """Line plot — median SalePrice by YearBuilt."""
    if "YearBuilt" not in df.columns:
        return
    set_plot_style()
    yearly = df.groupby("YearBuilt")[TARGET_COLUMN].median().reset_index()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(yearly["YearBuilt"], yearly[TARGET_COLUMN],
            color="#4C72B0", linewidth=1.5, alpha=0.8)
    ax.fill_between(yearly["YearBuilt"], yearly[TARGET_COLUMN],
                    alpha=0.15, color="#4C72B0")
    ax.set_title("Median SalePrice by Year Built", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year Built")
    ax.set_ylabel("Median Sale Price ($)")
    plt.tight_layout()
    save_figure(fig, "07_price_by_year.png")


@timer
def print_statistical_summary(df: pd.DataFrame) -> None:
    """Print descriptive statistics for key numeric features."""
    print_section("Statistical Summary")
    cols = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    print(df[cols].describe().round(2).to_string())

    print_section("Outlier Report (IQR Method)")
    for col in [c for c in NUMERIC_FEATURES[:6] if c in df.columns]:
        info = check_outliers_iqr(df[col].dropna())
        print(f"  {col:20s} → {info['n_outliers']:4d} outliers "
              f"({info['outlier_pct']:.1f}%)  "
              f"[{info['lower_bound']:>10.1f}, {info['upper_bound']:>10.1f}]")


# ── Full EDA Workflow ─────────────────────────────────────────────────────────

@timer
def run_eda():
    """Execute the full EDA workflow and save all plots."""
    print_section("Exploratory Data Analysis")
    logger.info("🔍 Starting EDA …")

    df = load_data()

    print_statistical_summary(df)
    plot_target_distribution(df)
    plot_missing_values(df)
    plot_correlation_heatmap(df)
    plot_top_correlations(df)
    plot_scatter_vs_target(df)
    plot_categorical_boxplots(df)
    plot_price_per_year(df)

    logger.info("✅  EDA complete. All plots saved to outputs/plots/")


if __name__ == "__main__":
    run_eda()

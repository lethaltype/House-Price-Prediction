# =============================================================================
# utils.py — Shared Utility Functions
# =============================================================================

import os
import logging
import json
import time
import functools
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LOG_LEVEL, LOG_FILE, PLOTS_DIR, FIGURE_DPI


# ── Logger Setup ──────────────────────────────────────────────────────────────

def get_logger(name: str = "HousePricePrediction") -> logging.Logger:
    """Return a configured logger writing to both console and file."""
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        fh = logging.FileHandler(LOG_FILE)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:
        pass

    return logger


logger = get_logger()


# ── Timing Decorator ─────────────────────────────────────────────────────────

def timer(func):
    """Decorator: log the execution time of any function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"⏱  {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


# ── DataFrame Helpers ─────────────────────────────────────────────────────────

def display_dataframe_info(df: pd.DataFrame, label: str = "DataFrame") -> None:
    """Print concise summary info about a DataFrame."""
    logger.info(f"\n{'='*55}")
    logger.info(f"  {label}")
    logger.info(f"{'='*55}")
    logger.info(f"  Shape          : {df.shape}")
    logger.info(f"  Memory usage   : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    logger.info(f"  Missing values : {df.isnull().sum().sum()}")
    logger.info(f"  Dtypes         : {dict(df.dtypes.value_counts())}")


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing values per column."""
    total   = df.isnull().sum()
    percent = (total / len(df) * 100).round(2)
    report  = pd.DataFrame({"Missing Count": total, "Missing %": percent})
    return report[report["Missing Count"] > 0].sort_values("Missing %", ascending=False)


def check_outliers_iqr(series: pd.Series) -> dict:
    """Detect outliers using the IQR method."""
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR     = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outliers = series[(series < lower) | (series > upper)]
    return {
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "n_outliers":  len(outliers),
        "outlier_pct": round(len(outliers) / len(series) * 100, 2),
    }


# ── Plot Helpers ──────────────────────────────────────────────────────────────

def save_figure(fig: plt.Figure, filename: str, subdir: str = "") -> str:
    """Save a matplotlib figure and return its path."""
    dest_dir = os.path.join(PLOTS_DIR, subdir) if subdir else PLOTS_DIR
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  📊 Plot saved → {path}")
    return path


def set_plot_style():
    """Apply a clean, professional matplotlib style."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "axes.titlesize":    14,
        "axes.labelsize":    12,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "figure.titlesize":  16,
    })


# ── Metrics Persistence ───────────────────────────────────────────────────────

def save_metrics(metrics: dict, filename: str = "metrics.json") -> str:
    """Persist an evaluation-metrics dictionary as JSON."""
    from config import METRICS_DIR
    os.makedirs(METRICS_DIR, exist_ok=True)
    path = os.path.join(METRICS_DIR, filename)

    # Make numpy types JSON-serialisable
    serialisable = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            serialisable[k] = {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                               for kk, vv in v.items()}
        else:
            serialisable[k] = float(v) if isinstance(v, (np.floating, np.integer)) else v

    with open(path, "w") as f:
        json.dump(serialisable, f, indent=4)
    logger.info(f"  💾 Metrics saved → {path}")
    return path


# ── Misc ──────────────────────────────────────────────────────────────────────

def timestamp() -> str:
    """Return a filesystem-safe timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def print_section(title: str, width: int = 55) -> None:
    """Print a formatted section header to stdout."""
    border = "=" * width
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")

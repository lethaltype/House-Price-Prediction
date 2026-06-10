# =============================================================================
# save_model.py — Model Persistence (Save & Load)
# =============================================================================

import os
import pickle
import json
from datetime import datetime

from config import MODEL_FILE, SCALER_FILE, FEATURE_FILE, METRICS_DIR
from utils  import get_logger, timer

logger = get_logger("SaveModel")


# ── Save ──────────────────────────────────────────────────────────────────────

@timer
def save_model(model, scaler, feature_names: list, metadata: dict = None) -> None:
    """
    Persist the trained model, scaler, and feature list to disk.

    Parameters
    ----------
    model         : fitted sklearn estimator
    scaler        : fitted StandardScaler
    feature_names : list of feature column names (in training order)
    metadata      : optional dict of extra info (metrics, timestamp, …)
    """
    # Ensure destination exists
    for path in [MODEL_FILE, SCALER_FILE, FEATURE_FILE]:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"  💾 Model saved   → {MODEL_FILE}")

    with open(SCALER_FILE, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"  💾 Scaler saved  → {SCALER_FILE}")

    with open(FEATURE_FILE, "wb") as f:
        pickle.dump(feature_names, f)
    logger.info(f"  💾 Features saved → {FEATURE_FILE}")

    # Save metadata / model card
    meta = {
        "model_type":     type(model).__name__,
        "n_features":     len(feature_names),
        "feature_names":  feature_names,
        "saved_at":       datetime.now().isoformat(),
        "model_file":     MODEL_FILE,
        "scaler_file":    SCALER_FILE,
        **(metadata or {}),
    }
    meta_path = os.path.join(METRICS_DIR, "model_card.json")
    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)
    logger.info(f"  📋 Model card    → {meta_path}")


# ── Load ──────────────────────────────────────────────────────────────────────

@timer
def load_model():
    """
    Load and return the saved model, scaler, and feature names.

    Returns
    -------
    model, scaler, feature_names
    """
    for path, label in [(MODEL_FILE, "Model"), (SCALER_FILE, "Scaler"), (FEATURE_FILE, "Features")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{label} file not found at '{path}'.\n"
                "Run:  python train.py"
            )

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    logger.info(f"  ✅ Model loaded   ← {MODEL_FILE}  [{type(model).__name__}]")

    with open(SCALER_FILE, "rb") as f:
        scaler = pickle.load(f)
    logger.info(f"  ✅ Scaler loaded  ← {SCALER_FILE}")

    with open(FEATURE_FILE, "rb") as f:
        feature_names = pickle.load(f)
    logger.info(f"  ✅ Features loaded ← {FEATURE_FILE}  [{len(feature_names)} features]")

    return model, scaler, feature_names


# ── Inspect Saved Model ───────────────────────────────────────────────────────

def inspect_saved_model() -> None:
    """Print a summary of the saved model artefacts."""
    meta_path = os.path.join(METRICS_DIR, "model_card.json")
    if not os.path.exists(meta_path):
        logger.warning("No model card found. Run train.py first.")
        return

    with open(meta_path) as f:
        card = json.load(f)

    print("\n" + "="*55)
    print("  MODEL CARD")
    print("="*55)
    for key, val in card.items():
        if key == "feature_names":
            print(f"  {'feature_names':20s}: [{', '.join(val[:5])}, …]")
        else:
            print(f"  {key:20s}: {val}")
    print("="*55 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    inspect_saved_model()

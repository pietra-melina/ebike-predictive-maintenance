"""
Binary Classification: Predict component failure within 7 days.
Trains RandomForest and XGBoost, evaluates, and saves the best model.
"""

import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    RocCurveDisplay,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATA_PATH   = ROOT / "data" / "ebike_features.csv"
MODEL_PATH  = ROOT / "models" / "failure_model.pkl"
IMAGES_PATH = ROOT / "images"
IMAGES_PATH.mkdir(exist_ok=True)

# ── Feature columns used for training ─────────────────────────────────────────
FEATURE_COLS = [
    "speed_kmh", "motor_torque_nm", "road_incline_percent",
    "battery_level_percent", "energy_consumption_wh",
    "motor_temperature_c", "cadence_rpm", "ride_duration_min",
    "user_aggressiveness_score", "bike_age_months", "cumulative_km",
    "energy_per_km", "incline_adjusted_consumption", "torque_speed_ratio",
    "thermal_stress_index", "hour_of_day", "is_peak_hour",
    "rolling_mean_speed_5r", "rolling_torque_mean_5r",
    "rolling_temp_mean_5r", "rolling_energy_mean_5r",
    "temperature_trend_5r", "battery_avg_last5", "battery_drop_rate",
]
TARGET = "failure_within_7_days"


def load_data():
    df = pd.read_csv(DATA_PATH)
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available]
    y = df[TARGET]
    logger.info("Class balance: %.2f%% failures", y.mean() * 100)
    return X, y


def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model":     name,
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    logger.info("[%s] ROC-AUC=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f",
                name, metrics["roc_auc"], metrics["precision"],
                metrics["recall"], metrics["f1"])
    print("\n" + classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(IMAGES_PATH / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)
    return metrics


def plot_feature_importance(model, feature_names: list, model_name: str):
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf", model)
    else:
        clf = model

    if not hasattr(clf, "feature_importances_"):
        return

    importances = pd.Series(clf.feature_importances_, index=feature_names).nlargest(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Feature Importance — {model_name}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(IMAGES_PATH / "feature_importance_failure.png", dpi=150)
    plt.close(fig)


def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
    }

    results = []
    best_auc, best_model, best_name = 0, None, ""

    for name, clf in models.items():
        logger.info("Training %s ...", name)
        clf.fit(X_train, y_train)
        metrics = evaluate(name, clf, X_test, y_test)
        results.append(metrics)

        if metrics["roc_auc"] > best_auc:
            best_auc   = metrics["roc_auc"]
            best_model = clf
            best_name  = name

    logger.info("Best model: %s  (ROC-AUC=%.4f)", best_name, best_auc)
    plot_feature_importance(best_model, list(X.columns), best_name)

    # Save best model with metadata
    artifact = {
        "model":        best_model,
        "feature_cols": list(X.columns),
        "model_name":   best_name,
        "roc_auc":      best_auc,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    logger.info("Model saved to %s", MODEL_PATH)

    return artifact


if __name__ == "__main__":
    train()

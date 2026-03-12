"""
Regression: Predict battery drain (Wh) per ride segment.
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

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
DATA_PATH   = ROOT / "data" / "ebike_features.csv"
MODEL_PATH  = ROOT / "models" / "battery_model.pkl"
IMAGES_PATH = ROOT / "images"
IMAGES_PATH.mkdir(exist_ok=True)

FEATURE_COLS = [
    "speed_kmh", "motor_torque_nm", "road_incline_percent",
    "battery_level_percent", "motor_temperature_c",
    "cadence_rpm", "ride_duration_min", "user_aggressiveness_score",
    "bike_age_months", "cumulative_km",
    "energy_per_km", "incline_adjusted_consumption",
    "torque_speed_ratio", "thermal_stress_index",
    "hour_of_day", "is_peak_hour",
    "rolling_mean_speed_5r", "rolling_torque_mean_5r",
    "rolling_energy_mean_5r", "energy_avg_last5",
    "battery_avg_last5", "battery_drop_rate",
]
TARGET = "predicted_battery_drain"


def load_data():
    df = pd.read_csv(DATA_PATH)
    available = [c for c in FEATURE_COLS if c in df.columns]
    return df[available], df[TARGET]


def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)

    metrics = {"model": name, "rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}
    logger.info("[%s] RMSE=%.4f  MAE=%.4f  R2=%.4f", name, rmse, mae, r2)

    # Residual plot
    residuals = y_test.values - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=5, color="steelblue")
    axes[0].axhline(0, color="red", lw=1)
    axes[0].set(title=f"Residuals — {name}", xlabel="Predicted", ylabel="Residual")

    axes[1].scatter(y_test, y_pred, alpha=0.3, s=5, color="darkorange")
    lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[1].plot(lim, lim, "r--", lw=1)
    axes[1].set(title="Actual vs Predicted", xlabel="Actual", ylabel="Predicted")

    fig.tight_layout()
    fig.savefig(IMAGES_PATH / f"battery_residuals_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)
    return metrics


def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=4,
            n_jobs=-1, random_state=42
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1,
        ),
    }

    results, best_r2, best_model, best_name = [], -np.inf, None, ""

    for name, reg in models.items():
        logger.info("Training %s ...", name)
        reg.fit(X_train, y_train)
        metrics = evaluate(name, reg, X_test, y_test)
        results.append(metrics)
        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]; best_model = reg; best_name = name

    logger.info("Best model: %s  (R2=%.4f)", best_name, best_r2)

    # Feature importance plot
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=X.columns).nlargest(20)
        fig, ax = plt.subplots(figsize=(8, 6))
        imp.sort_values().plot(kind="barh", ax=ax, color="darkorange")
        ax.set_title(f"Feature Importance — Battery Model ({best_name})")
        fig.tight_layout()
        fig.savefig(IMAGES_PATH / "feature_importance_battery.png", dpi=150)
        plt.close(fig)

    artifact = {
        "model": best_model,
        "feature_cols": list(X.columns),
        "model_name": best_name,
        "r2": best_r2,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    logger.info("Battery model saved to %s", MODEL_PATH)
    return artifact


if __name__ == "__main__":
    train()

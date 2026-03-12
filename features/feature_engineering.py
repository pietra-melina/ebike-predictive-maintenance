"""
Feature Engineering Pipeline for eBike Predictive Maintenance
Computes rolling statistics, temporal aggregations, and derived features.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values(["bike_id", "timestamp"]).reset_index(drop=True)
    logger.info("Loaded %d rows, %d bikes", len(df), df["bike_id"].nunique())
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Physics-based derived features."""
    # Distance proxy (speed × duration in hours)
    df["estimated_distance_km"] = (df["speed_kmh"] * df["ride_duration_min"] / 60).round(3)
    # Avoid division by zero
    df["energy_per_km"] = (
        df["energy_consumption_wh"] / df["estimated_distance_km"].replace(0, np.nan)
    ).round(3)

    df["incline_adjusted_consumption"] = (
        df["energy_consumption_wh"] * (1 + 0.05 * df["road_incline_percent"].clip(0))
    ).round(3)

    df["torque_speed_ratio"] = (
        df["motor_torque_nm"] / df["speed_kmh"].replace(0, np.nan)
    ).round(4)

    df["thermal_stress_index"] = (
        df["motor_temperature_c"] * df["motor_torque_nm"] / 100
    ).round(3)

    # Hour / weekday
    df["hour_of_day"]   = df["timestamp"].dt.hour
    df["day_of_week"]   = df["timestamp"].dt.dayofweek
    df["is_peak_hour"]  = df["hour_of_day"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list[int] = [5, 10]) -> pd.DataFrame:
    """Per-bike rolling window statistics."""
    df = df.sort_values(["bike_id", "timestamp"]).copy()

    roll_cols = {
        "speed_kmh":             "rolling_mean_speed",
        "motor_torque_nm":       "rolling_torque_mean",
        "motor_temperature_c":   "rolling_temp_mean",
        "energy_consumption_wh": "rolling_energy_mean",
    }

    for window in windows:
        suffix = f"_{window}r"
        for src_col, base_name in roll_cols.items():
            df[base_name + suffix] = (
                df.groupby("bike_id")[src_col]
                  .transform(lambda x: x.rolling(window, min_periods=1).mean())
                  .round(3)
            )

        # Temperature trend (slope proxy: mean difference over window)
        df[f"temperature_trend_{window}r"] = (
            df.groupby("bike_id")["motor_temperature_c"]
              .transform(lambda x: x.diff().rolling(window, min_periods=1).mean())
              .round(4)
        )

    return df


def add_temporal_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate statistics over the last N rides per bike.
    Mimics a streaming aggregation that would run in production.
    """
    df = df.sort_values(["bike_id", "timestamp"]).copy()

    for n in [5, 10]:
        df[f"battery_avg_last{n}"] = (
            df.groupby("bike_id")["battery_level_percent"]
              .transform(lambda x: x.shift(1).rolling(n, min_periods=1).mean())
              .round(3)
        )
        df[f"energy_avg_last{n}"] = (
            df.groupby("bike_id")["energy_consumption_wh"]
              .transform(lambda x: x.shift(1).rolling(n, min_periods=1).mean())
              .round(3)
        )

    # Battery drop rate (Δ battery / ride)
    df["battery_drop_rate"] = (
        df.groupby("bike_id")["battery_level_percent"]
          .transform(lambda x: x.diff().abs().rolling(5, min_periods=1).mean())
          .round(4)
    )

    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: derived → rolling → temporal → clean."""
    df = add_derived_features(df)
    df = add_rolling_features(df)
    df = add_temporal_aggregations(df)

    # Drop rows with NaN targets
    df = df.dropna(subset=["failure_within_7_days", "predicted_battery_drain"])

    # Fill remaining NaN from rolling ops with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    logger.info("Feature matrix ready: %d rows × %d cols", *df.shape)
    return df


if __name__ == "__main__":
    raw_path  = Path(__file__).parent.parent / "data" / "ebike_sensor_data.csv"
    save_path = Path(__file__).parent.parent / "data" / "ebike_features.csv"

    raw = load_raw_data(raw_path)
    feat = build_feature_matrix(raw)
    feat.to_csv(save_path, index=False)
    logger.info("Features saved to %s", save_path)
    print(feat.dtypes)

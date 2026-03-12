"""
eBike IoT Sensor Data Simulator
Generates realistic telemetry data for 50,000+ ride segments
across a fleet of electric bikes.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


def simulate_ebike_data(n_samples: int = 55000, n_bikes: int = 100, seed: int = 42) -> pd.DataFrame:
    """
    Simulate realistic IoT telemetry for an eBike fleet.

    Correlations modelled:
    - High torque + steep incline → higher energy consumption
    - High motor temperature → increased failure probability
    - Aggressive riders → faster battery drain & higher temperature
    """
    rng = np.random.default_rng(seed)

    # ── Temporal backbone ────────────────────────────────────────────────────
    start = pd.Timestamp("2023-01-01")
    timestamps = pd.date_range(start, periods=n_samples, freq="10min")

    # ── Bike identifiers ─────────────────────────────────────────────────────
    bike_ids = rng.integers(1, n_bikes + 1, size=n_samples)

    # Bike-level attributes (age, cumulative km → drives failure probability)
    bike_age_months   = {i: rng.integers(1, 48) for i in range(1, n_bikes + 1)}
    bike_total_km     = {i: bike_age_months[i] * rng.uniform(150, 400) for i in range(1, n_bikes + 1)}

    age_vec  = np.array([bike_age_months[b]  for b in bike_ids])
    km_vec   = np.array([bike_total_km[b]    for b in bike_ids])

    # ── Rider behaviour ───────────────────────────────────────────────────────
    user_aggressiveness = rng.uniform(0.1, 1.0, n_samples)   # 0 = gentle, 1 = aggressive

    # ── Environmental / terrain ───────────────────────────────────────────────
    road_incline_pct = rng.normal(3, 4, n_samples).clip(-10, 20)   # terrain gradient
    hour_of_day      = np.array([t.hour for t in timestamps])
    # Rush-hour speeds are lower
    rush_hour_factor = np.where((hour_of_day >= 7) & (hour_of_day <= 9) |
                                 (hour_of_day >= 17) & (hour_of_day <= 19), 0.8, 1.0)

    # ── Kinematic signals ─────────────────────────────────────────────────────
    base_speed     = rng.normal(22, 6, n_samples).clip(5, 45)
    speed_kmh      = base_speed * rush_hour_factor * (1 - 0.02 * road_incline_pct.clip(0))

    cadence_rpm    = (70 + 20 * user_aggressiveness + rng.normal(0, 5, n_samples)).clip(40, 120)

    # Torque correlated with incline and aggressiveness
    motor_torque_nm = (
        20
        + 3 * road_incline_pct.clip(0)
        + 15 * user_aggressiveness
        + rng.normal(0, 4, n_samples)
    ).clip(5, 80)

    # ── Thermal & electrical signals ─────────────────────────────────────────
    # Temperature rises with torque, incline, age, and sustained riding
    motor_temp_c = (
        35
        + 0.4  * motor_torque_nm
        + 0.5  * road_incline_pct.clip(0)
        + 0.15 * age_vec
        + 5    * user_aggressiveness
        + rng.normal(0, 4, n_samples)
    ).clip(20, 110)

    # Battery level: starts high, drains with usage; aggressive riders drain faster
    battery_level_pct = (
        85
        - 0.3  * motor_torque_nm
        - 0.5  * road_incline_pct.clip(0)
        - 10   * user_aggressiveness
        + rng.normal(0, 6, n_samples)
    ).clip(5, 100)

    ride_duration_min = rng.exponential(30, n_samples).clip(3, 180)

    # Energy consumption correlated with torque, incline, speed, aggressiveness
    energy_consumption_wh = (
        5
        + 0.25 * motor_torque_nm
        + 0.35 * road_incline_pct.clip(0)
        + 0.08 * speed_kmh
        + 8    * user_aggressiveness
        + 0.05 * ride_duration_min
        + rng.normal(0, 2, n_samples)
    ).clip(1, 80)

    # ── Labels ────────────────────────────────────────────────────────────────
    # Failure probability: driven by temperature, age, km, torque
    failure_logit = (
        -6
        + 0.04  * motor_temp_c
        + 0.01  * age_vec
        + 0.0002 * km_vec
        + 0.02  * motor_torque_nm
        - 0.01  * battery_level_pct
        + rng.normal(0, 0.5, n_samples)
    )
    failure_prob  = 1 / (1 + np.exp(-failure_logit))
    failure_label = (rng.random(n_samples) < failure_prob).astype(int)

    # Battery drain regression target (Wh used relative to capacity)
    predicted_battery_drain = (
        energy_consumption_wh
        + 0.1 * ride_duration_min
        + 3   * user_aggressiveness
        + rng.normal(0, 1.5, n_samples)
    ).clip(1, 100)

    # ── Assemble DataFrame ────────────────────────────────────────────────────
    df = pd.DataFrame({
        "timestamp":                  timestamps,
        "bike_id":                    bike_ids,
        "speed_kmh":                  speed_kmh.round(2),
        "motor_torque_nm":            motor_torque_nm.round(2),
        "road_incline_percent":       road_incline_pct.round(2),
        "battery_level_percent":      battery_level_pct.round(2),
        "energy_consumption_wh":      energy_consumption_wh.round(2),
        "motor_temperature_c":        motor_temp_c.round(2),
        "cadence_rpm":                cadence_rpm.round(2),
        "ride_duration_min":          ride_duration_min.round(2),
        "user_aggressiveness_score":  user_aggressiveness.round(4),
        "bike_age_months":            age_vec,
        "cumulative_km":              km_vec.round(1),
        "failure_within_7_days":      failure_label,
        "predicted_battery_drain":    predicted_battery_drain.round(2),
    })

    logger.info("Generated %d rows | failure rate: %.2f%%",
                len(df), df["failure_within_7_days"].mean() * 100)
    return df


if __name__ == "__main__":
    output_path = Path(__file__).parent / "ebike_sensor_data.csv"
    df = simulate_ebike_data()
    df.to_csv(output_path, index=False)
    logger.info("Dataset saved to %s", output_path)
    print(df.describe())

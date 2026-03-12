"""
eBike Predictive Maintenance — FastAPI Service
Exposes failure-probability and battery-drain prediction endpoints.
"""

import pickle
import logging
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent

app = FastAPI(
    title="eBike Predictive Maintenance API",
    description=(
        "Real-time inference API for eBike failure prediction and "
        "battery consumption estimation. Built for fleet operators and "
        "smart mobility platforms."
    ),
    version="1.0.0",
)

# ── Model loading ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_failure_model():
    path = ROOT / "models" / "failure_model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Failure model not found at {path}. Run train_failure_model.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)

@lru_cache(maxsize=1)
def load_battery_model():
    path = ROOT / "models" / "battery_model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Battery model not found at {path}. Run train_battery_model.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Request / Response schemas ─────────────────────────────────────────────────

class FailureRequest(BaseModel):
    speed_kmh:              float = Field(..., ge=0,   le=60,  json_schema_extra={"example": 22.0})
    motor_torque_nm:        float = Field(..., ge=0,   le=80,  json_schema_extra={"example": 48.0})
    road_incline_percent:   float = Field(..., ge=-15, le=25,  json_schema_extra={"example": 6.0})
    motor_temperature_c:    float = Field(..., ge=10,  le=120, json_schema_extra={"example": 72.0})
    cadence_rpm:            float = Field(..., ge=0,   le=130, json_schema_extra={"example": 85.0})
    battery_level_percent:  float = Field(default=80.0, ge=0, le=100)
    ride_duration_min:      float = Field(default=30.0, ge=0, le=300)
    user_aggressiveness_score: float = Field(default=0.5, ge=0, le=1)
    bike_age_months:        int   = Field(default=12,   ge=0, le=60)
    cumulative_km:          float = Field(default=2000.0, ge=0)

class FailureResponse(BaseModel):
    failure_probability: float
    risk_level: str
    model_used: str

class BatteryRequest(BaseModel):
    speed_kmh:            float = Field(..., ge=0,   le=60,  json_schema_extra={"example": 20.0})
    road_incline_percent: float = Field(..., ge=-15, le=25,  json_schema_extra={"example": 5.0})
    ride_duration_min:    float = Field(..., ge=0,   le=300, json_schema_extra={"example": 45.0})
    motor_torque_nm:      float = Field(default=30.0, ge=0, le=80)
    motor_temperature_c:  float = Field(default=50.0, ge=10, le=120)
    cadence_rpm:          float = Field(default=75.0, ge=0, le=130)
    user_aggressiveness_score: float = Field(default=0.5, ge=0, le=1)
    battery_level_percent:     float = Field(default=80.0, ge=0, le=100)
    bike_age_months:      int   = Field(default=12, ge=0, le=60)
    cumulative_km:        float = Field(default=2000.0, ge=0)

class BatteryResponse(BaseModel):
    predicted_battery_consumption_wh: float
    estimated_range_reduction_pct: float
    model_used: str


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_feature_row(data: dict, feature_cols: list) -> pd.DataFrame:
    """
    Build a single-row DataFrame with all expected model features.
    Missing features are imputed with sensible defaults.
    """
    defaults = {
        "energy_per_km": data.get("motor_torque_nm", 30) * 0.1,
        "incline_adjusted_consumption": data.get("motor_torque_nm", 30) * 0.12,
        "torque_speed_ratio": data.get("motor_torque_nm", 30) / max(data.get("speed_kmh", 20), 1),
        "thermal_stress_index": data.get("motor_temperature_c", 50) * data.get("motor_torque_nm", 30) / 100,
        "hour_of_day": 12,
        "is_peak_hour": 0,
        "rolling_mean_speed_5r": data.get("speed_kmh", 20),
        "rolling_torque_mean_5r": data.get("motor_torque_nm", 30),
        "rolling_temp_mean_5r": data.get("motor_temperature_c", 50),
        "rolling_energy_mean_5r": 15.0,
        "temperature_trend_5r": 0.0,
        "battery_avg_last5": data.get("battery_level_percent", 80),
        "battery_drop_rate": 2.0,
        "energy_avg_last5": 15.0,
    }
    row = {**defaults, **data}
    return pd.DataFrame([{col: row.get(col, 0.0) for col in feature_cols}])


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "eBike Predictive Maintenance API", "version": "1.0.0"}

@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/predict-failure", response_model=FailureResponse, tags=["Prediction"])
def predict_failure(req: FailureRequest):
    """
    Predict the probability of a component failure within the next 7 days
    based on the current ride telemetry.
    """
    try:
        artifact = load_failure_model()
        model    = artifact["model"]
        features = artifact["feature_cols"]
        X = _build_feature_row(req.model_dump(), features)
        prob = float(model.predict_proba(X)[0, 1])
        risk = "HIGH" if prob >= 0.6 else "MEDIUM" if prob >= 0.3 else "LOW"
        return FailureResponse(
            failure_probability=round(prob, 4),
            risk_level=risk,
            model_used=artifact.get("model_name", "unknown"),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Failure prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-battery", response_model=BatteryResponse, tags=["Prediction"])
def predict_battery(req: BatteryRequest):
    """
    Estimate the battery energy consumption (Wh) for the given ride parameters.
    """
    try:
        artifact = load_battery_model()
        model    = artifact["model"]
        features = artifact["feature_cols"]
        X = _build_feature_row(req.model_dump(), features)
        consumption = float(model.predict(X)[0])
        consumption = max(0.0, consumption)
        # Approximate range reduction assuming 500 Wh full battery
        range_reduction = round(consumption / 500 * 100, 2)
        return BatteryResponse(
            predicted_battery_consumption_wh=round(consumption, 2),
            estimated_range_reduction_pct=range_reduction,
            model_used=artifact.get("model_name", "unknown"),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Battery prediction error")
        raise HTTPException(status_code=500, detail=str(e))

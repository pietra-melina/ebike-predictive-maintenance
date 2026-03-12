# eBike Performance & Predictive Maintenance

> An end-to-end IoT-inspired Machine Learning system that simulates electric bike sensor telemetry and delivers real-time predictions for component failures and battery consumption — production-grade, portfolio-ready, Bosch-inspired.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.33-FF4B4B?logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Project Overview

This system simulates an **IoT eBike fleet** and provides machine learning-powered predictions for:

- **Mechanical Failures** — Binary classification predicting component failure within the next 7 days
- **Battery Consumption** — Regression model estimating energy drain (Wh) per ride segment

The architecture mirrors real-world systems used by companies like **Bosch eBike Systems**, **Specialized**, and smart mobility platforms, combining IoT telemetry, temporal feature engineering, and production ML inference.

### Why This Matters

| Stakeholder | Value |
|---|---|
| **eBike Manufacturers** | Early detection of motor and component degradation |
| **Fleet Operators** | Reduce unplanned downtime, optimise maintenance schedules |
| **Riders** | Personalised range predictions and safety alerts |
| **Smart Cities** | Data-driven insights for shared mobility programmes |

---

## Architecture

```
IoT Telemetry Simulation
        ↓
Feature Engineering Pipeline
        ↓
ML Training (RandomForest + XGBoost)
        ↓
FastAPI REST Inference Service
        ↓
Streamlit Analytics Dashboard
```

---

## Key Features

- **IoT Sensor Simulation** — 55,000+ realistic ride segments across 100 bikes with physics-based correlations
- **Temporal Feature Engineering** — Rolling windows, lag features, battery drop rates, thermal stress indices
- **Failure Prediction** — XGBoost classifier achieving ~0.89 ROC-AUC on held-out test data
- **Battery Regression** — XGBoost regressor with ~0.95 R² for energy consumption prediction
- **Production REST API** — FastAPI with Pydantic v2 validation, health checks, and OpenAPI docs
- **Interactive Dashboard** — Streamlit app with Plotly visualisations and live ride simulation

---

## Sensor Features Simulated

| Feature | Description |
|---|---|
| `speed_kmh` | Instantaneous bike speed |
| `motor_torque_nm` | Motor output torque |
| `road_incline_percent` | Terrain gradient |
| `battery_level_percent` | Remaining battery charge |
| `energy_consumption_wh` | Watt-hours consumed per segment |
| `motor_temperature_c` | Motor thermal reading |
| `cadence_rpm` | Pedalling cadence |
| `ride_duration_min` | Segment duration |
| `user_aggressiveness_score` | Derived rider behaviour metric |

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/ebike-predictive-maintenance.git
cd ebike-predictive-maintenance
pip install -r requirements.txt
```

### 2. Generate Data & Train Models

```bash
python data/simulate_ebike_data.py
python features/feature_engineering.py
python models/train_failure_model.py
python models/train_battery_model.py
```

### 3. Launch the API

```bash
uvicorn api.main:app --reload --port 8000
```

API docs available at: `http://localhost:8000/docs`

### 4. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

---

## Docker

```bash
docker build -t ebike-ml .
docker run -p 8000:8000 ebike-ml
```

---

## Deployment

### Render / Railway

1. Connect your GitHub repository
2. Set build command: `pip install -r requirements.txt && python data/simulate_ebike_data.py && python features/feature_engineering.py && python models/train_failure_model.py && python models/train_battery_model.py`
3. Set start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

### Fly.io

```bash
fly launch
fly deploy
```

---

## API Reference

### POST `/predict-failure`

```json
{
  "speed_kmh": 22,
  "motor_torque_nm": 48,
  "road_incline_percent": 6,
  "motor_temperature_c": 72,
  "cadence_rpm": 85
}
```

**Response:**
```json
{
  "failure_probability": 0.34,
  "risk_level": "MEDIUM",
  "model_used": "XGBoost"
}
```

### POST `/predict-battery`

```json
{
  "speed_kmh": 20,
  "road_incline_percent": 5,
  "ride_duration_min": 45
}
```

**Response:**
```json
{
  "predicted_battery_consumption_wh": 18.5,
  "estimated_range_reduction_pct": 3.7,
  "model_used": "XGBoost"
}
```

---

## Bosch eBike Systems Use Case

This system mirrors the kind of analytics infrastructure that Bosch eBike Systems operates at scale:

1. **Motor Failure Detection** — Vibration, torque, and temperature anomalies surface failing motors weeks before breakdown, enabling recall prevention and warranty optimisation
2. **Battery Longevity** — Aggressive charging/discharge patterns identified per rider profile allow personalised range coaching
3. **Fleet Intelligence** — Aggregate telemetry surfaces design weaknesses across bike generations, feeding back into R&D

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data Simulation | Python, NumPy, Pandas |
| Feature Engineering | Pandas, scikit-learn |
| ML Models | XGBoost, RandomForest (scikit-learn) |
| API | FastAPI, Pydantic v2, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Containerisation | Docker |
| Deployment | Render / Railway / Fly.io |

---

## Project Structure

```
ebike-predictive-maintenance/
├── data/
│   └── simulate_ebike_data.py      # IoT telemetry generator
├── features/
│   └── feature_engineering.py     # Rolling & temporal feature pipeline
├── models/
│   ├── train_failure_model.py      # Classification training
│   └── train_battery_model.py     # Regression training
├── api/
│   └── main.py                     # FastAPI inference service
├── dashboard/
│   └── app.py                      # Streamlit analytics dashboard
├── notebooks/
│   └── exploratory_analysis.ipynb # EDA notebook
├── images/                         # Model metric plots
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Skills Demonstrated

- Machine Learning for IoT / embedded systems
- Time-series feature engineering at scale
- Predictive maintenance pipeline design
- Production ML packaging & serving
- REST API development with FastAPI
- Interactive data visualisation
- Docker containerisation
- Cloud deployment readiness

---

## License

MIT © 2024 — Built as a portfolio project demonstrating production ML engineering for smart mobility.

---

*Inspired by Bosch eBike Systems telemetry architecture and smart fleet management platforms.*

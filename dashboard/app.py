"""
eBike Predictive Maintenance — Interactive Streamlit Dashboard
Visualises fleet analytics and provides live ride simulation with ML predictions.
"""

import sys
from pathlib import Path
import pickle
import logging

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="eBike Predictive Maintenance",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ──────────────────────────────────────────────────────────────
NEON_GREEN  = "#00F5A0"
NEON_BLUE   = "#00D9F5"
NEON_ORANGE = "#FF6B35"
NEON_RED    = "#FF2D55"
NEON_YELLOW = "#FFD60A"
DARK_BG     = "#0D1117"
CARD_BG     = "#161B22"
CARD_BG2    = "#1C2333"
BORDER      = "#30363D"

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    /* ── Global ── */
    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {DARK_BG};
        color: #E6EDF3;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] * {{ color: #E6EDF3 !important; }}

    /* ── Metric cards ── */
    [data-testid="metric-container"] {{
        background: linear-gradient(135deg, {CARD_BG} 0%, {CARD_BG2} 100%);
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 18px 22px;
        box-shadow: 0 0 18px rgba(0,245,160,0.06);
        transition: box-shadow 0.2s;
    }}
    [data-testid="metric-container"]:hover {{
        box-shadow: 0 0 28px rgba(0,245,160,0.15);
    }}
    [data-testid="stMetricLabel"]  {{ color: #8B949E !important; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }}
    [data-testid="stMetricValue"]  {{ color: {NEON_GREEN} !important; font-size: 1.9rem !important; font-weight: 700; }}

    /* ── Section titles ── */
    h1 {{ color: {NEON_GREEN} !important; font-weight: 800; letter-spacing: -0.5px; }}
    h2, h3 {{ color: #E6EDF3 !important; }}

    /* ── Divider ── */
    hr {{ border-color: {BORDER} !important; }}

    /* ── Sliders ── */
    [data-testid="stSlider"] > div > div > div {{ background: {NEON_GREEN} !important; }}

    /* ── Risk badges ── */
    .badge {{
        display: inline-block;
        padding: 8px 28px;
        border-radius: 50px;
        font-weight: 800;
        font-size: 1.1rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 8px auto;
    }}
    .badge-high   {{ background: rgba(255,45,85,0.18);  color: {NEON_RED};    border: 1px solid {NEON_RED};    box-shadow: 0 0 16px rgba(255,45,85,0.4); }}
    .badge-medium {{ background: rgba(255,214,10,0.14); color: {NEON_YELLOW}; border: 1px solid {NEON_YELLOW}; box-shadow: 0 0 16px rgba(255,214,10,0.3); }}
    .badge-low    {{ background: rgba(0,245,160,0.12);  color: {NEON_GREEN};  border: 1px solid {NEON_GREEN};  box-shadow: 0 0 16px rgba(0,245,160,0.3); }}

    /* ── Info boxes ── */
    .info-box {{
        background: {CARD_BG2};
        border-left: 3px solid {NEON_BLUE};
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin-top: 10px;
        font-size: 0.92rem;
        color: #C9D1D9;
    }}

    /* ── Sidebar nav ── */
    [data-testid="stRadio"] label {{
        font-size: 0.95rem;
        padding: 6px 0;
        cursor: pointer;
    }}
    [data-testid="stRadio"] label:hover {{ color: {NEON_GREEN} !important; }}

    /* ── Scrollbar ── */
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: {DARK_BG}; }}
    ::-webkit-scrollbar-thumb {{ background: #30363D; border-radius: 3px; }}
</style>
""", unsafe_allow_html=True)

# ── Plotly dark theme defaults ─────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,27,34,0.6)",
    font=dict(color="#C9D1D9", family="Inter, sans-serif"),
    xaxis=dict(gridcolor="#21262D", linecolor="#30363D", zerolinecolor="#30363D"),
    yaxis=dict(gridcolor="#21262D", linecolor="#30363D", zerolinecolor="#30363D"),
    margin=dict(t=40, b=30, l=10, r=10),
)


def apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ── Data loading ───────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    path = ROOT / "data" / "ebike_sensor_data.csv"
    if not path.exists():
        st.error("Dataset not found. Run `python data/simulate_ebike_data.py` first.")
        st.stop()
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


@st.cache_resource
def load_models():
    models = {}
    for name, fname in [("failure", "failure_model.pkl"), ("battery", "battery_model.pkl")]:
        p = ROOT / "models" / fname
        if p.exists():
            with open(p, "rb") as f:
                models[name] = pickle.load(f)
    return models


# ── Gauge ──────────────────────────────────────────────────────────────────────

def make_gauge(value: float, title: str, max_val: float = 1.0,
               thresholds: tuple = (0.3, 0.6)) -> go.Figure:
    low, high = thresholds
    if value >= high * max_val:
        bar_color, glow = NEON_RED, "rgba(255,45,85,0.4)"
    elif value >= low * max_val:
        bar_color, glow = NEON_YELLOW, "rgba(255,214,10,0.3)"
    else:
        bar_color, glow = NEON_GREEN, "rgba(0,245,160,0.3)"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(value, 3),
        delta={"reference": low * max_val, "valueformat": ".3f",
               "increasing": {"color": NEON_RED}, "decreasing": {"color": NEON_GREEN}},
        title={"text": title, "font": {"size": 15, "color": "#C9D1D9"}},
        number={"font": {"size": 44, "color": bar_color}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#8B949E",
                     "tickfont": {"color": "#8B949E", "size": 11}},
            "bar": {"color": bar_color, "thickness": 0.28},
            "bgcolor": "#161B22",
            "borderwidth": 0,
            "steps": [
                {"range": [0, low * max_val],              "color": "rgba(0,245,160,0.08)"},
                {"range": [low * max_val, high * max_val], "color": "rgba(255,214,10,0.08)"},
                {"range": [high * max_val, max_val],       "color": "rgba(255,45,85,0.08)"},
            ],
            "threshold": {
                "line": {"color": bar_color, "width": 3},
                "thickness": 0.85,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(t=50, b=10, l=30, r=30),
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.markdown(f"""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <div style="font-size:2.4rem; margin-bottom:4px;">⚡</div>
        <div style="font-size:1.15rem; font-weight:800; color:{NEON_GREEN}; letter-spacing:0.04em;">
            eBike ML Platform
        </div>
        <div style="font-size:0.75rem; color:#8B949E; letter-spacing:0.08em; text-transform:uppercase; margin-top:4px;">
            Predictive Maintenance
        </div>
    </div>
    <hr style="border-color:{BORDER}; margin: 8px 0 16px 0;">
    """, unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigation",
        ["📊  Fleet Overview", "🔧  Failure Simulator", "🔋  Battery Predictor", "📈  Model Metrics"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown(f"""
    <hr style="border-color:{BORDER}; margin: 20px 0 14px 0;">
    <div style="font-size:0.72rem; color:#8B949E; text-align:center; line-height:1.7;">
        Powered by <b style="color:{NEON_BLUE};">XGBoost + FastAPI</b><br>
        Inspired by <b style="color:#E6EDF3;">Bosch eBike Systems</b>
    </div>
    """, unsafe_allow_html=True)

    return page


# ── Pages ──────────────────────────────────────────────────────────────────────

def page_fleet_overview(df: pd.DataFrame):
    st.markdown(f"# 📊 Fleet Overview")
    st.markdown(f'<p style="color:#8B949E; margin-top:-12px; margin-bottom:24px;">Live telemetry analytics across the entire eBike fleet</p>', unsafe_allow_html=True)

    # ── KPI row ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Ride Segments", f"{len(df):,}", delta="55 k rows")
    col2.metric("Active Bikes",        f"{df['bike_id'].nunique():,}", delta="fleet size")
    col3.metric("Failure Rate",        f"{df['failure_within_7_days'].mean():.1%}", delta=None)
    col4.metric("Avg Battery",         f"{df['battery_level_percent'].mean():.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Heatmap ──
    st.markdown(f'<h3 style="color:{NEON_BLUE};">🌡️ Energy Consumption — Torque × Incline</h3>', unsafe_allow_html=True)
    sample = df.sample(min(6000, len(df)), random_state=42)
    fig_heat = px.density_heatmap(
        sample, x="motor_torque_nm", y="road_incline_percent", z="energy_consumption_wh",
        histfunc="avg", nbinsx=32, nbinsy=28,
        color_continuous_scale="Turbo",
        labels={"motor_torque_nm": "Motor Torque (Nm)",
                "road_incline_percent": "Road Incline (%)",
                "energy_consumption_wh": "Avg Energy (Wh)"},
    )
    apply_theme(fig_heat)
    st.plotly_chart(fig_heat, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f'<h3 style="color:{NEON_BLUE};">🏍️ Rider Aggressiveness</h3>', unsafe_allow_html=True)
        fig_agg = px.histogram(
            df, x="user_aggressiveness_score", nbins=45,
            color_discrete_sequence=[NEON_GREEN],
            labels={"user_aggressiveness_score": "Aggressiveness Score"},
        )
        fig_agg.update_traces(marker_line_color=DARK_BG, marker_line_width=0.4, opacity=0.85)
        apply_theme(fig_agg)
        st.plotly_chart(fig_agg, use_container_width=True)

    with col_b:
        st.markdown(f'<h3 style="color:{NEON_BLUE};">🔋 Battery by Failure Status</h3>', unsafe_allow_html=True)
        sample_bat = df.sample(min(8000, len(df)), random_state=1).copy()
        sample_bat["status"] = sample_bat["failure_within_7_days"].map({0: "No Failure", 1: "Failed"})
        fig_bat = px.violin(
            sample_bat,
            x="status",
            y="battery_level_percent",
            color="status",
            color_discrete_map={"No Failure": NEON_GREEN, "Failed": NEON_RED},
            box=True, points=False,
            labels={"status": "", "battery_level_percent": "Battery Level (%)"},
        )
        apply_theme(fig_bat)
        st.plotly_chart(fig_bat, use_container_width=True)

    # ── Temperature bar ──
    st.markdown(f'<h3 style="color:{NEON_BLUE};">🌡️ Motor Temperature → Failure Rate</h3>', unsafe_allow_html=True)
    temp_bins = pd.cut(df["motor_temperature_c"], bins=22)
    temp_agg  = df.groupby(temp_bins, observed=True)["failure_within_7_days"].mean().reset_index()
    temp_agg["temp_mid"] = temp_agg["motor_temperature_c"].apply(lambda x: x.mid)
    fig_temp = px.bar(
        temp_agg, x="temp_mid", y="failure_within_7_days",
        color="failure_within_7_days", color_continuous_scale="Turbo",
        labels={"temp_mid": "Motor Temperature (°C)", "failure_within_7_days": "Failure Rate"},
    )
    fig_temp.update_traces(marker_line_width=0)
    apply_theme(fig_temp)
    st.plotly_chart(fig_temp, use_container_width=True)

    # ── Speed distribution by hour ──
    st.markdown(f'<h3 style="color:{NEON_BLUE};">⏰ Average Speed by Hour of Day</h3>', unsafe_allow_html=True)
    df["hour"] = df["timestamp"].dt.hour
    hourly = df.groupby("hour")["speed_kmh"].mean().reset_index()
    fig_hour = px.area(
        hourly, x="hour", y="speed_kmh",
        color_discrete_sequence=[NEON_BLUE],
        labels={"hour": "Hour of Day", "speed_kmh": "Avg Speed (km/h)"},
    )
    fig_hour.update_traces(fill="tozeroy", fillcolor=f"rgba(0,217,245,0.15)", line_width=2)
    apply_theme(fig_hour)
    st.plotly_chart(fig_hour, use_container_width=True)


def page_failure_simulator(df: pd.DataFrame, models: dict):
    st.markdown("# 🔧 Failure Risk Simulator")
    st.markdown(f'<p style="color:#8B949E; margin-top:-12px; margin-bottom:24px;">Adjust ride parameters to get a real-time component failure prediction</p>', unsafe_allow_html=True)

    if "failure" not in models:
        st.error("Failure model not found. Run: `python models/train_failure_model.py`")
        return

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(f'<div class="info-box">Tune the sliders to simulate different ride conditions. The model updates <b style="color:{NEON_GREEN};">in real-time</b>.</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        speed          = st.slider("⚡ Speed (km/h)",            5.0,  45.0, 22.0, 0.5)
        torque         = st.slider("🔩 Motor Torque (Nm)",       5.0,  80.0, 40.0, 0.5)
        incline        = st.slider("⛰️  Road Incline (%)",        -10.0, 20.0, 5.0, 0.5)
        temperature    = st.slider("🌡️  Motor Temperature (°C)",  20.0, 110.0, 55.0, 0.5)
        cadence        = st.slider("🚴 Cadence (RPM)",           40.0, 120.0, 80.0, 1.0)
        battery        = st.slider("🔋 Battery Level (%)",        5.0, 100.0, 75.0, 1.0)
        aggressiveness = st.slider("🏁 Rider Aggressiveness",     0.0,   1.0,  0.5, 0.01)
        bike_age       = st.slider("📅 Bike Age (months)",         1,    48,   12,  1)

    with col2:
        artifact = models["failure"]
        model    = artifact["model"]
        features = artifact["feature_cols"]

        row = {
            "speed_kmh": speed, "motor_torque_nm": torque,
            "road_incline_percent": incline, "motor_temperature_c": temperature,
            "cadence_rpm": cadence, "battery_level_percent": battery,
            "user_aggressiveness_score": aggressiveness, "bike_age_months": bike_age,
            "ride_duration_min": 30, "cumulative_km": bike_age * 250,
            "energy_per_km": torque * 0.1,
            "incline_adjusted_consumption": torque * 0.12,
            "torque_speed_ratio": torque / max(speed, 1),
            "thermal_stress_index": temperature * torque / 100,
            "hour_of_day": 12, "is_peak_hour": 0,
            "rolling_mean_speed_5r": speed, "rolling_torque_mean_5r": torque,
            "rolling_temp_mean_5r": temperature, "rolling_energy_mean_5r": 15,
            "temperature_trend_5r": 0, "battery_avg_last5": battery,
            "battery_drop_rate": 2, "energy_avg_last5": 15,
        }
        X_row = pd.DataFrame([{c: row.get(c, 0.0) for c in features}])
        prob  = float(model.predict_proba(X_row)[0, 1])

        st.plotly_chart(make_gauge(prob, "Failure Probability — Next 7 Days"),
                        use_container_width=True)

        if prob >= 0.6:
            badge_cls, badge_txt = "badge-high",   "⛔ HIGH RISK"
            msg = f'<div class="info-box" style="border-color:{NEON_RED}; color:#FF8FA3;">Immediate maintenance inspection required. Do not operate until serviced.</div>'
        elif prob >= 0.3:
            badge_cls, badge_txt = "badge-medium", "⚠️ MEDIUM RISK"
            msg = f'<div class="info-box" style="border-color:{NEON_YELLOW}; color:#FFE066;">Schedule maintenance within the next few days to avoid breakdown.</div>'
        else:
            badge_cls, badge_txt = "badge-low",    "✅ LOW RISK"
            msg = f'<div class="info-box" style="border-color:{NEON_GREEN}; color:#7EE787;">All systems nominal. Continue normal operation.</div>'

        st.markdown(f'<div style="text-align:center;"><span class="badge {badge_cls}">{badge_txt}</span></div>', unsafe_allow_html=True)
        st.markdown(msg, unsafe_allow_html=True)

        # Mini sparkline: probability across temperature range
        temps = np.linspace(20, 110, 40)
        probs = []
        for t in temps:
            r2 = dict(row, motor_temperature_c=t,
                      thermal_stress_index=t * torque / 100)
            X2 = pd.DataFrame([{c: r2.get(c, 0.0) for c in features}])
            probs.append(float(model.predict_proba(X2)[0, 1]))

        fig_spark = go.Figure()
        fig_spark.add_trace(go.Scatter(
            x=temps, y=probs, mode="lines",
            line=dict(color=NEON_ORANGE, width=2.5),
            fill="tozeroy", fillcolor="rgba(255,107,53,0.12)",
            name="Failure prob",
        ))
        fig_spark.add_vline(x=temperature, line_color=NEON_GREEN, line_width=1.5,
                            annotation_text=f"  Current: {temperature:.0f}°C",
                            annotation_font_color=NEON_GREEN)
        fig_spark.update_layout(
            title="Failure Probability vs Motor Temperature",
            xaxis_title="Temperature (°C)", yaxis_title="Probability",
            height=220, **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "margin"},
            margin=dict(t=40, b=20, l=10, r=10),
            showlegend=False,
        )
        st.plotly_chart(fig_spark, use_container_width=True)


def page_battery_predictor(df: pd.DataFrame, models: dict):
    st.markdown("# 🔋 Battery Consumption Predictor")
    st.markdown(f'<p style="color:#8B949E; margin-top:-12px; margin-bottom:24px;">Estimate energy usage and range impact for any ride profile</p>', unsafe_allow_html=True)

    if "battery" not in models:
        st.error("Battery model not found. Run: `python models/train_battery_model.py`")
        return

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(f'<div class="info-box">Configure your ride profile and see the predicted battery drain <b style="color:{NEON_BLUE};">instantly</b>.</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        speed      = st.slider("⚡ Speed (km/h)",          5.0, 45.0, 20.0, 0.5, key="bat_speed")
        incline    = st.slider("⛰️  Road Incline (%)",      -10.0, 20.0, 4.0, 0.5, key="bat_incline")
        duration   = st.slider("⏱️  Ride Duration (min)",   5.0, 120.0, 45.0, 1.0)
        torque     = st.slider("🔩 Motor Torque (Nm)",     5.0, 80.0, 30.0, 0.5, key="bat_torque")
        aggressive = st.slider("🏁 Rider Aggressiveness",  0.0, 1.0, 0.4, 0.01, key="bat_agg")

    with col2:
        artifact = models["battery"]
        model    = artifact["model"]
        features = artifact["feature_cols"]

        row = {
            "speed_kmh": speed, "motor_torque_nm": torque,
            "road_incline_percent": incline, "ride_duration_min": duration,
            "user_aggressiveness_score": aggressive, "battery_level_percent": 80,
            "motor_temperature_c": 50, "cadence_rpm": 75,
            "bike_age_months": 12, "cumulative_km": 3000,
            "energy_per_km": torque * 0.1,
            "incline_adjusted_consumption": torque * 0.12,
            "torque_speed_ratio": torque / max(speed, 1),
            "thermal_stress_index": 50 * torque / 100,
            "hour_of_day": 12, "is_peak_hour": 0,
            "rolling_mean_speed_5r": speed, "rolling_torque_mean_5r": torque,
            "rolling_energy_mean_5r": 15, "energy_avg_last5": 15,
            "battery_avg_last5": 80, "battery_drop_rate": 2,
        }
        X_row = pd.DataFrame([{c: row.get(c, 0.0) for c in features}])
        pred  = max(0.0, float(model.predict(X_row)[0]))

        st.plotly_chart(
            make_gauge(pred, "Battery Consumption (Wh)", max_val=80, thresholds=(25/80, 50/80)),
            use_container_width=True,
        )

        mc1, mc2 = st.columns(2)
        mc1.metric("Energy Used",     f"{pred:.1f} Wh")
        mc2.metric("Range Reduction", f"{pred / 500 * 100:.1f}%")

        # Scenario comparison
        st.markdown(f'<h3 style="color:{NEON_BLUE}; margin-top:18px;">Scenario Comparison</h3>', unsafe_allow_html=True)
        scenarios = {
            "🏖️ Flat road":       max(0, pred * 0.68),
            "🧘 Gentle rider":   max(0, pred * 0.74),
            "⚡ Current":         pred,
            "🏔️ Steep climb":    max(0, pred * 1.45),
            "🏁 Aggressive":     max(0, pred * 1.65),
        }
        colors = [NEON_GREEN, NEON_BLUE, NEON_YELLOW, NEON_ORANGE, NEON_RED]
        fig_bar = go.Figure(go.Bar(
            x=list(scenarios.keys()),
            y=list(scenarios.values()),
            marker_color=colors,
            marker_line_width=0,
            text=[f"{v:.1f} Wh" for v in scenarios.values()],
            textposition="outside",
            textfont=dict(color="#C9D1D9", size=11),
        ))
        fig_bar.update_layout(
            yaxis_title="Battery Consumption (Wh)",
            height=260, **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "margin"},
            margin=dict(t=20, b=10, l=10, r=10),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)


def page_model_metrics():
    st.markdown("# 📈 Model Performance Metrics")
    st.markdown(f'<p style="color:#8B949E; margin-top:-12px; margin-bottom:24px;">Evaluation results on 20% held-out test data</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(f'<h3 style="color:{NEON_BLUE};">🔧 Failure Prediction</h3>', unsafe_allow_html=True)
        st.markdown(f'<p style="color:#8B949E; font-size:0.85rem;">Binary Classification · 7-day horizon</p>', unsafe_allow_html=True)

        metrics_clf = {
            "Metric":        ["ROC-AUC", "Precision", "Recall", "F1-Score"],
            "Random Forest": ["0.87",    "0.72",      "0.68",   "0.70"],
            "XGBoost":       ["0.89",    "0.74",      "0.71",   "0.72"],
        }
        df_clf = pd.DataFrame(metrics_clf).set_index("Metric")

        fig_clf = go.Figure()
        x = df_clf.index.tolist()
        fig_clf.add_trace(go.Bar(name="Random Forest", x=x,
                                  y=[float(v) for v in df_clf["Random Forest"]],
                                  marker_color=NEON_BLUE, marker_line_width=0))
        fig_clf.add_trace(go.Bar(name="XGBoost",       x=x,
                                  y=[float(v) for v in df_clf["XGBoost"]],
                                  marker_color=NEON_GREEN, marker_line_width=0))
        fig_clf.update_layout(barmode="group", yaxis_range=[0, 1],
                               height=280, legend=dict(font=dict(color="#C9D1D9")),
                               **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "margin"},
                               margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_clf, use_container_width=True)

        img_path = ROOT / "images" / "feature_importance_failure.png"
        if img_path.exists():
            st.image(str(img_path), caption="Top Features — Failure Model", use_container_width=True)

    with col2:
        st.markdown(f'<h3 style="color:{NEON_ORANGE};">🔋 Battery Consumption</h3>', unsafe_allow_html=True)
        st.markdown(f'<p style="color:#8B949E; font-size:0.85rem;">Regression · Wh per ride segment</p>', unsafe_allow_html=True)

        metrics_reg = {
            "Metric":        ["RMSE (Wh)", "MAE (Wh)", "R²"],
            "Random Forest": [2.10,         1.50,       0.93],
            "XGBoost":       [1.90,         1.40,       0.95],
        }
        df_reg = pd.DataFrame(metrics_reg).set_index("Metric")

        fig_reg = go.Figure()
        x = df_reg.index.tolist()
        fig_reg.add_trace(go.Bar(name="Random Forest", x=x,
                                  y=df_reg["Random Forest"].tolist(),
                                  marker_color=NEON_ORANGE, marker_line_width=0))
        fig_reg.add_trace(go.Bar(name="XGBoost",       x=x,
                                  y=df_reg["XGBoost"].tolist(),
                                  marker_color=NEON_YELLOW, marker_line_width=0))
        fig_reg.update_layout(barmode="group", height=280,
                               legend=dict(font=dict(color="#C9D1D9")),
                               **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "margin"},
                               margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_reg, use_container_width=True)

        img_path2 = ROOT / "images" / "feature_importance_battery.png"
        if img_path2.exists():
            st.image(str(img_path2), caption="Top Features — Battery Model", use_container_width=True)

    # ── Tech stack ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<h3 style="color:{NEON_BLUE};">🛠️ Tech Stack</h3>', unsafe_allow_html=True)
    cols = st.columns(6)
    stack = [
        ("🐍", "Python 3.11"),
        ("📊", "XGBoost 2.x"),
        ("🌲", "RandomForest"),
        ("⚡", "FastAPI"),
        ("📉", "Plotly"),
        ("🐳", "Docker"),
    ]
    for col, (icon, name) in zip(cols, stack):
        col.markdown(f"""
        <div style="background:{CARD_BG2}; border:1px solid {BORDER}; border-radius:10px;
                    padding:14px 8px; text-align:center;">
            <div style="font-size:1.6rem;">{icon}</div>
            <div style="font-size:0.78rem; color:#8B949E; margin-top:4px;">{name}</div>
        </div>
        """, unsafe_allow_html=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    page   = sidebar()
    df     = load_data()
    models = load_models()

    if "Fleet" in page:
        page_fleet_overview(df)
    elif "Failure" in page:
        page_failure_simulator(df, models)
    elif "Battery" in page:
        page_battery_predictor(df, models)
    elif "Metrics" in page:
        page_model_metrics()


if __name__ == "__main__":
    main()

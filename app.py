"""
Streamlit Dashboard — Multi-Horizon AOP Early Warning System
=============================================================
TWO MODES:
  🟢 Live Simulation — data streams automatically, cycling through
     Normal → Deterioration → AOP → Recovery (like a real NICU monitor)
  🔵 Manual Mode — adjust sliders yourself to explore specific values

Run with:  streamlit run app.py
"""

import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from clinical_logic import (EventTracker, classify_risk, detect_event,
                            get_recommendation, risk_color)
from setup import setup_if_needed

# -------------------------------
# Auto-setup on first cloud launch
# -------------------------------
setup_if_needed()

# -------------------------------
# Configuration
# -------------------------------
HORIZONS = [30, 60, 120]
WINDOW_SIZE = 120

st.set_page_config(
    page_title="AOP Early Warning System",
    page_icon="🫁",
    layout="wide",
)


# =========================================================================
# SIMULATION ENGINE — generates realistic second-by-second vital signs
# =========================================================================
# The simulation cycles through 5 clinical phases:
#   1. NORMAL        — stable baseline (40-60s)
#   2. DETERIORATION — gradual decline (30-60s), the early-warning window
#   3. APNEA         — RR collapses, HR/SpO2 drop sharply (20-30s)
#   4. RECOVERY      — vitals climb back to baseline (20-30s)
#   5. STABLE        — brief post-recovery rest (20-40s), then back to NORMAL
# =========================================================================

def init_simulation_state():
    """Set up (or reset) the simulation state machine."""
    st.session_state.sim_phase = "NORMAL"
    st.session_state.sim_phase_tick = 0
    st.session_state.sim_phase_duration = np.random.randint(40, 61)
    # Current smooth targets (what the vitals are trending toward)
    st.session_state.sim_hr = 150.0
    st.session_state.sim_spo2 = 97.0
    st.session_state.sim_rr = 45.0


def next_sim_sample():
    """
    Advance the simulation by 1 second. Returns (HR, SpO2, RR).
    Transitions between phases automatically.
    """
    s = st.session_state
    s.sim_phase_tick += 1

    # ---- Phase transitions ----
    if s.sim_phase_tick >= s.sim_phase_duration:
        s.sim_phase_tick = 0
        if s.sim_phase == "NORMAL":
            s.sim_phase = "DETERIORATION"
            s.sim_phase_duration = np.random.randint(30, 61)
        elif s.sim_phase == "DETERIORATION":
            s.sim_phase = "APNEA"
            s.sim_phase_duration = np.random.randint(20, 31)
        elif s.sim_phase == "APNEA":
            s.sim_phase = "RECOVERY"
            s.sim_phase_duration = np.random.randint(20, 31)
        elif s.sim_phase == "RECOVERY":
            s.sim_phase = "STABLE"
            s.sim_phase_duration = np.random.randint(20, 41)
        elif s.sim_phase == "STABLE":
            s.sim_phase = "NORMAL"
            s.sim_phase_duration = np.random.randint(40, 61)

    # ---- Phase-specific vital-sign targets ----
    progress = s.sim_phase_tick / max(s.sim_phase_duration, 1)

    if s.sim_phase == "NORMAL":
        target_hr, target_spo2, target_rr = 150, 97, 45

    elif s.sim_phase == "DETERIORATION":
        # Gradual decline — this is the window the 120s model should detect
        target_hr = 150 - 55 * progress      # 150 → 95
        target_spo2 = 97 - 10 * progress     # 97 → 87
        target_rr = 45 - 40 * progress       # 45 → 5

    elif s.sim_phase == "APNEA":
        # Collapsed vitals — active apnea
        target_hr = 80 + np.random.uniform(-5, 5)
        target_spo2 = 82 + np.random.uniform(-3, 3)
        target_rr = 2 + np.random.uniform(-1, 2)

    elif s.sim_phase == "RECOVERY":
        # Climbing back toward baseline
        target_hr = 80 + 70 * progress       # 80 → 150
        target_spo2 = 82 + 15 * progress     # 82 → 97
        target_rr = 5 + 40 * progress        # 5 → 45

    elif s.sim_phase == "STABLE":
        target_hr, target_spo2, target_rr = 150, 97, 45

    # ---- Smooth interpolation + noise (feels like a real monitor) ----
    smoothing = 0.3  # how fast vitals move toward target (0=instant, 1=frozen)
    s.sim_hr = s.sim_hr * smoothing + target_hr * (1 - smoothing)
    s.sim_spo2 = s.sim_spo2 * smoothing + target_spo2 * (1 - smoothing)
    s.sim_rr = s.sim_rr * smoothing + target_rr * (1 - smoothing)

    # Add natural physiological noise
    hr = np.clip(s.sim_hr + np.random.normal(0, 2), 40, 220)
    spo2 = np.clip(s.sim_spo2 + np.random.normal(0, 0.5), 60, 100)
    rr = np.clip(s.sim_rr + np.random.normal(0, 1.5), 0, 90)

    return round(hr, 1), round(spo2, 1), round(rr, 1)


# =========================================================================
# SESSION STATE INITIALIZATION
# =========================================================================
if "hr_history" not in st.session_state:
    st.session_state.hr_history = deque(maxlen=WINDOW_SIZE)
    st.session_state.spo2_history = deque(maxlen=WINDOW_SIZE)
    st.session_state.rr_history = deque(maxlen=WINDOW_SIZE)
    st.session_state.prob_history = {h: deque(maxlen=WINDOW_SIZE) for h in HORIZONS}
    st.session_state.event_tracker = EventTracker()
    st.session_state.is_live = True   # start in live mode by default
    st.session_state.sim_speed = 1.0
    init_simulation_state()
    # Pre-fill baseline
    for _ in range(WINDOW_SIZE):
        st.session_state.hr_history.append(150)
        st.session_state.spo2_history.append(97)
        st.session_state.rr_history.append(45)
        for h in HORIZONS:
            st.session_state.prob_history[h].append(0.05)


# =========================================================================
# LOAD MODELS
# =========================================================================
@st.cache_resource
def load_models():
    return joblib.load("aop_models.pkl")

models = load_models()


# =========================================================================
# HEADER
# =========================================================================
st.title("🫁 AOP Early Warning & Decision Support System")
st.caption("Multi-horizon apnea prediction (30 s • 60 s • 120 s) — MVP")


# =========================================================================
# SIDEBAR — MODE SELECTION + CONTROLS
# =========================================================================
with st.sidebar:
    st.header("⚙️ Control Panel")

    # ---- Mode toggle ----
    mode = st.radio(
        "Mode",
        ["🟢 Live Simulation", "🔵 Manual Input"],
        index=0 if st.session_state.is_live else 1,
        help="Live = auto-cycling scenarios · Manual = you set the vitals",
    )
    st.session_state.is_live = (mode == "🟢 Live Simulation")

    if st.session_state.is_live:
        # ---- Live mode controls ----
        st.divider()
        st.subheader("▶️ Live Simulation")

        speed = st.select_slider(
            "Update speed",
            options=[0.5, 1.0, 1.5, 2.0, 3.0],
            value=st.session_state.sim_speed,
            format_func=lambda x: f"{x}x",
        )
        st.session_state.sim_speed = speed

        # Show current simulation phase
        phase = st.session_state.sim_phase
        phase_icons = {
            "NORMAL": "🟢 Normal",
            "DETERIORATION": "🟡 Deteriorating",
            "APNEA": "🔴 Apnea",
            "RECOVERY": "🔵 Recovery",
            "STABLE": "🟢 Stabilizing",
        }
        phase_tick = st.session_state.sim_phase_tick
        phase_dur = st.session_state.sim_phase_duration
        st.markdown(f"**Phase:** {phase_icons.get(phase, phase)}")
        st.progress(min(phase_tick / max(phase_dur, 1), 1.0))
        st.caption(f"Tick {phase_tick} / {phase_dur}")

        if st.button("🔄 Reset Simulation"):
            init_simulation_state()
            for _ in range(WINDOW_SIZE):
                st.session_state.hr_history.append(150)
                st.session_state.spo2_history.append(97)
                st.session_state.rr_history.append(45)
                for h in HORIZONS:
                    st.session_state.prob_history[h].append(0.05)
            st.rerun()

    else:
        # ---- Manual mode controls ----
        st.divider()
        st.subheader("📊 Set Vitals Manually")

        hr = st.slider("Heart Rate (HR) — bpm", 40, 220, 150, step=1)
        spo2 = st.slider("Oxygen Saturation (SpO₂) — %", 60, 100, 97, step=1)
        rr = st.slider("Respiratory Rate (RR) — breaths/min", 0, 90, 45, step=1)

        st.divider()
        st.subheader("🎬 Quick Scenarios")

        if st.button("✅ Normal Vitals"):
            for _ in range(WINDOW_SIZE):
                st.session_state.hr_history.append(150)
                st.session_state.spo2_history.append(97)
                st.session_state.rr_history.append(45)
            st.rerun()

        if st.button("📉 Gradual Deterioration"):
            for i in range(WINDOW_SIZE):
                p = i / WINDOW_SIZE
                st.session_state.hr_history.append(150 - 25 * p)
                st.session_state.spo2_history.append(97 - 6 * p)
                st.session_state.rr_history.append(45 - 20 * p)
            st.rerun()

        if st.button("🚨 Simulate AOP Episode"):
            for _ in range(95):
                st.session_state.hr_history.append(150)
                st.session_state.spo2_history.append(97)
                st.session_state.rr_history.append(45)
            for _ in range(25):
                st.session_state.hr_history.append(85)
                st.session_state.spo2_history.append(82)
                st.session_state.rr_history.append(2)
            st.rerun()

        if st.button("💨 Simulate Periodic Breathing"):
            seq_hr, seq_spo2, seq_rr = [], [], []
            for _ in range(5):
                seq_hr.extend([150]*15);  seq_spo2.extend([97]*15);  seq_rr.extend([45]*15)
                seq_hr.extend([150]*7);   seq_spo2.extend([97]*7);   seq_rr.extend([2]*7)
            pad = WINDOW_SIZE - len(seq_hr)
            st.session_state.hr_history = deque([150]*pad + seq_hr, maxlen=WINDOW_SIZE)
            st.session_state.spo2_history = deque([97]*pad + seq_spo2, maxlen=WINDOW_SIZE)
            st.session_state.rr_history = deque([45]*pad + seq_rr, maxlen=WINDOW_SIZE)
            st.rerun()


# =========================================================================
# GET CURRENT VITALS (from simulation or manual sliders)
# =========================================================================
if st.session_state.is_live:
    hr, spo2, rr = next_sim_sample()
else:
    # hr, spo2, rr already set by sliders above
    pass

# Append to rolling window
st.session_state.hr_history.append(hr)
st.session_state.spo2_history.append(spo2)
st.session_state.rr_history.append(rr)


# =========================================================================
# RUN ALL THREE MODEL PREDICTIONS
# =========================================================================
features = pd.DataFrame([[hr, spo2, rr]], columns=["HR", "SpO2", "RR"])
probabilities = {}
risk_levels = {}
for h in HORIZONS:
    p = float(models[h].predict_proba(features)[0, 1])
    probabilities[h] = p
    risk_levels[h] = classify_risk(p)
    st.session_state.prob_history[h].append(p)

primary_horizon = 60
primary_risk = risk_levels[primary_horizon]


# =========================================================================
# DETECTION + RECOMMENDATION
# =========================================================================
hr_w = list(st.session_state.hr_history)
spo2_w = list(st.session_state.spo2_history)
rr_w = list(st.session_state.rr_history)

current_event = detect_event(hr_w, spo2_w, rr_w)
st.session_state.event_tracker.log_event(current_event)
recommendation = get_recommendation(primary_risk, current_event)


# =================================================================
# LIVE VITALS BAR (always visible at top in live mode)
# =================================================================
if st.session_state.is_live:
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.metric("❤️ HR", f"{hr:.0f} bpm")
    with v2:
        st.metric("🫁 SpO₂", f"{spo2:.0f} %")
    with v3:
        st.metric("💨 RR", f"{rr:.0f} bpm")
    with v4:
        phase = st.session_state.sim_phase
        phase_icon = {"NORMAL": "🟢", "DETERIORATION": "🟡",
                      "APNEA": "🔴", "RECOVERY": "🔵", "STABLE": "🟢"}
        st.metric("📡 Phase", f"{phase_icon.get(phase, '⚪')} {phase}")
    st.divider()


# =================================================================
# MULTI-HORIZON RISK PANEL
# =================================================================
st.subheader("⚡ Multi-Horizon Apnea Prediction")

cols = st.columns(3)
horizon_labels = {30: "30 seconds", 60: "60 seconds", 120: "120 seconds"}
horizon_descriptions = {
    30: "Imminent — react NOW",
    60: "Short-term warning",
    120: "Early heads-up",
}

for col, h in zip(cols, HORIZONS):
    with col:
        risk = risk_levels[h]
        prob = probabilities[h]
        color = risk_color(risk)
        st.markdown(
            f"""
            <div style="background:{color}; padding:18px; border-radius:10px;
                        text-align:center; color:white; margin-bottom:10px;">
                <div style="font-size:13px; opacity:0.85;">PREDICTION HORIZON</div>
                <div style="font-size:24px; font-weight:bold;">{horizon_labels[h]}</div>
                <div style="font-size:11px; opacity:0.85; margin-top:4px;">
                    {horizon_descriptions[h]}
                </div>
                <hr style="border-color:rgba(255,255,255,0.3); margin:10px 0;">
                <div style="font-size:36px; font-weight:bold;">{prob*100:.1f}%</div>
                <div style="font-size:18px;">Risk: {risk}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(prob)

st.divider()

# =================================================================
# CURRENT EVENT DISPLAY
# =================================================================
event_color = {"AOP": "#dc3545", "PB": "#ffc107", "None": "#28a745"}[current_event]
event_label = {"AOP": "🚨 AOP DETECTED",
               "PB": "💨 Periodic Breathing",
               "None": "✅ No Active Event"}[current_event]

st.markdown(
    f"""
    <div style="background:{event_color}; padding:15px; border-radius:10px;
                text-align:center; color:white;">
        <div style="font-size:13px; opacity:0.9;">CURRENT DETECTED EVENT</div>
        <div style="font-size:28px; font-weight:bold;">{event_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# =================================================================
# CLINICAL RECOMMENDATION
# =================================================================
st.subheader("🩺 Clinical Recommendation")
st.caption(f"Based on the {primary_horizon}-second horizon (primary clinical action window)")

urgency_icon = {
    "EMERGENCY": "🔴", "URGENT": "🟠", "CAUTION": "🟡",
    "INFORMATIONAL": "🔵", "ROUTINE": "🟢",
}.get(recommendation["urgency"], "⚪")

st.markdown(f"### {urgency_icon} {recommendation['title']}")
st.markdown(f"**Urgency: `{recommendation['urgency']}`**")
st.markdown("**Recommended Actions:**")
for action in recommendation["actions"]:
    st.markdown(f"- {action}")

st.divider()

# =================================================================
# EVENT TRACKING
# =================================================================
st.subheader("📈 Event Tracking")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("AOP events — last 60 minutes",
              st.session_state.event_tracker.aop_count_last_hour())
with c2:
    st.metric("AOP events — last 24 hours",
              st.session_state.event_tracker.aop_count_last_24h())
with c3:
    last_ts, last_type = st.session_state.event_tracker.get_last_event()
    if last_ts:
        elapsed = (datetime.now() - last_ts).total_seconds()
        if elapsed < 60:
            elapsed_str = f"{int(elapsed)} seconds ago"
        elif elapsed < 3600:
            elapsed_str = f"{int(elapsed // 60)} minutes ago"
        else:
            elapsed_str = f"{int(elapsed // 3600)} hours ago"
        st.metric("Last detected event", last_type,
                  delta=elapsed_str, delta_color="off")
    else:
        st.metric("Last detected event", "None")

st.divider()

# =================================================================
# VITAL SIGNS TREND — 120 SECONDS
# =================================================================
st.subheader("📊 Vital Signs — Last 120 Seconds")
st.caption("Solid line = patient value · Gray line = clinical alert threshold")

time_axis = np.arange(-WINDOW_SIZE + 1, 1)

hr_arr = np.array(st.session_state.hr_history)
spo2_arr = np.array(st.session_state.spo2_history)
rr_arr = np.array(st.session_state.rr_history)

chart_cols = st.columns(3)

with chart_cols[0]:
    st.markdown("**❤️ Heart Rate (bpm)**")
    hr_df = pd.DataFrame({
        "HR": hr_arr,
        "Bradycardia (<100)": [100] * WINDOW_SIZE,
    }, index=time_axis)
    st.line_chart(hr_df, height=220, color=["#e63946", "#888888"])
    st.caption(f"Now: **{hr:.0f}** · Min: {hr_arr.min():.0f} · Mean: {hr_arr.mean():.0f}")

with chart_cols[1]:
    st.markdown("**🫁 SpO₂ (%)**")
    spo2_df = pd.DataFrame({
        "SpO2": spo2_arr,
        "Desaturation (<90)": [90] * WINDOW_SIZE,
    }, index=time_axis)
    st.line_chart(spo2_df, height=220, color=["#2a9d8f", "#888888"])
    st.caption(f"Now: **{spo2:.0f}%** · Min: {spo2_arr.min():.0f}% · Mean: {spo2_arr.mean():.0f}%")

with chart_cols[2]:
    st.markdown("**💨 Respiratory Rate (bpm)**")
    rr_df = pd.DataFrame({
        "RR": rr_arr,
        "Apnea (<5)": [5] * WINDOW_SIZE,
    }, index=time_axis)
    st.line_chart(rr_df, height=220, color=["#264653", "#888888"])
    st.caption(f"Now: **{rr:.0f}** · Min: {rr_arr.min():.0f} · Mean: {rr_arr.mean():.0f}")

st.divider()

# =================================================================
# PROBABILITY TREND — ALL 3 HORIZONS
# =================================================================
st.subheader("🤖 Apnea Probability Trend (all 3 horizons)")

prob_df = pd.DataFrame({
    "30s horizon": [p * 100 for p in st.session_state.prob_history[30]],
    "60s horizon": [p * 100 for p in st.session_state.prob_history[60]],
    "120s horizon": [p * 100 for p in st.session_state.prob_history[120]],
}, index=time_axis)
st.line_chart(prob_df, height=260, color=["#dc3545", "#fd7e14", "#0d6efd"])
st.caption("🔴 30s  🟠 60s  🔵 120s — watch the 120s line rise first as deterioration begins.")

# =================================================================
# FOOTER
# =================================================================
st.divider()
st.caption(
    "⚠️ **Disclaimer:** MVP for demonstration only. "
    "Not validated for clinical use. Always defer to qualified medical judgment."
)

# =================================================================
# AUTO-REFRESH for live simulation mode
# =================================================================
if st.session_state.is_live:
    delay = 1.0 / st.session_state.sim_speed
    time.sleep(delay)
    st.rerun()

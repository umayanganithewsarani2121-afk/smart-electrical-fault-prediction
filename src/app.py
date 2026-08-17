import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from datetime import datetime

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="Smart Electrical Fault Prediction System",
    page_icon="⚡",
    layout="wide"
)

# ====================== LOAD MODEL ======================
@st.cache_resource
def load_model():
    model = joblib.load("../models/fault_model.joblib")
    scaler = joblib.load("../models/scaler.joblib")
    return model, scaler

model, scaler = load_model()

# Fault labels
FAULT_LABELS = {
    0: "Normal",
    1: "Overload",
    2: "Overheating",
    3: "Voltage Instability",
    4: "Short Circuit Risk"
}

FAULT_COLORS = {
    0: "green",
    1: "orange",
    2: "red",
    3: "blue",
    4: "purple"
}

# ====================== TITLE ======================
st.title("⚡ Smart Electrical Fault Prediction System")
st.markdown("### Machine Learning-Based Real-Time Monitoring (Digital Twin)")
st.markdown("---")

# ====================== SIDEBAR ======================
st.sidebar.header("⚙️ Control Panel")

mode = st.sidebar.radio("Select Mode", ["Live Simulation", "Manual Input"])

st.sidebar.markdown("---")
st.sidebar.info("This system uses a Random Forest model trained on simulated electrical data.")

# ====================== LIVE SIMULATION MODE ======================
if mode == "Live Simulation":
    st.subheader("📡 Live Sensor Simulation")

    col1, col2, col3 = st.columns(3)
    with col1:
        speed = st.slider("Simulation Speed (seconds)", 1, 5, 2)
    with col2:
        auto_refresh = st.checkbox("Auto Refresh", value=True)
    with col3:
        if st.button("🔄 Generate New Reading"):
            st.rerun()

    # Simulate realistic sensor data
    def generate_live_reading():
        # Mostly normal, occasionally fault
        fault_chance = np.random.random()

        if fault_chance < 0.70:  # Normal
            voltage = np.random.normal(230, 4)
            current = np.random.normal(10, 1.2)
            temperature = np.random.normal(45, 4)
            frequency = np.random.normal(50, 0.15)
        elif fault_chance < 0.80:  # Overload
            voltage = np.random.normal(225, 6)
            current = np.random.normal(18, 2)
            temperature = np.random.normal(65, 6)
            frequency = np.random.normal(49.8, 0.2)
        elif fault_chance < 0.88:  # Overheating
            voltage = np.random.normal(228, 5)
            current = np.random.normal(12, 1.5)
            temperature = np.random.normal(85, 8)
            frequency = np.random.normal(50, 0.2)
        elif fault_chance < 0.95:  # Voltage Instability
            voltage = np.random.normal(195, 12)
            current = np.random.normal(11, 1.5)
            temperature = np.random.normal(50, 5)
            frequency = np.random.normal(49.5, 0.4)
        else:  # Short Circuit Risk
            voltage = np.random.normal(210, 15)
            current = np.random.normal(28, 4)
            temperature = np.random.normal(75, 10)
            frequency = np.random.normal(48.5, 0.8)

        power = voltage * current * np.random.uniform(0.85, 0.95)
        return {
            "Voltage": round(voltage, 2),
            "Current": round(current, 2),
            "Temperature": round(temperature, 2),
            "Power": round(power, 2),
            "Frequency": round(frequency, 2)
        }

    # Generate reading
    reading = generate_live_reading()

    # Prepare for prediction
    features = np.array([[reading["Voltage"], reading["Current"],
                          reading["Temperature"], reading["Power"],
                          reading["Frequency"]]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    confidence = round(probabilities[prediction] * 100, 2)

    # ====================== DISPLAY METRICS ======================
    st.markdown("### Real-Time Electrical Parameters")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Voltage (V)", f"{reading['Voltage']}")
    m2.metric("Current (A)", f"{reading['Current']}")
    m3.metric("Temperature (°C)", f"{reading['Temperature']}")
    m4.metric("Power (W)", f"{reading['Power']}")
    m5.metric("Frequency (Hz)", f"{reading['Frequency']}")

    st.markdown("---")

    # ====================== PREDICTION RESULT ======================
    st.markdown("### Fault Prediction")

    fault_name = FAULT_LABELS[prediction]
    color = FAULT_COLORS[prediction]

    if prediction == 0:
        st.success(f"**Status: {fault_name}**  |  Confidence: {confidence}%")
    elif prediction in [1, 3]:
        st.warning(f"**Status: {fault_name}**  |  Confidence: {confidence}%")
    else:
        st.error(f"**Status: {fault_name}**  |  Confidence: {confidence}%")

    # Probability distribution
    st.markdown("#### Prediction Confidence for All Classes")
    prob_df = pd.DataFrame({
        "Fault Type": [FAULT_LABELS[i] for i in range(5)],
        "Probability (%)": [round(p * 100, 2) for p in probabilities]
    })
    st.bar_chart(prob_df.set_index("Fault Type"))

    # Timestamp
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Auto refresh
    if auto_refresh:
        time.sleep(speed)
        st.rerun()

# ====================== MANUAL INPUT MODE ======================
else:
    st.subheader("✍️ Manual Parameter Input")

    col1, col2 = st.columns(2)

    with col1:
        voltage = st.number_input("Voltage (V)", min_value=100.0, max_value=300.0, value=230.0, step=0.1)
        current = st.number_input("Current (A)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
        temperature = st.number_input("Temperature (°C)", min_value=20.0, max_value=120.0, value=45.0, step=0.1)

    with col2:
        power = st.number_input("Power (W)", min_value=0.0, max_value=15000.0, value=2000.0, step=1.0)
        frequency = st.number_input("Frequency (Hz)", min_value=40.0, max_value=60.0, value=50.0, step=0.01)

    if st.button("🔍 Predict Fault", type="primary"):
        features = np.array([[voltage, current, temperature, power, frequency]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = round(probabilities[prediction] * 100, 2)

        fault_name = FAULT_LABELS[prediction]

        st.markdown("---")
        st.markdown("### 🔮 Prediction Result")

        if prediction == 0:
            st.success(f"**Predicted Condition: {fault_name}**")
        elif prediction in [1, 3]:
            st.warning(f"**Predicted Condition: {fault_name}**")
        else:
            st.error(f"**Predicted Condition: {fault_name}**")

        st.write(f"**Confidence:** {confidence}%")

        # Show all probabilities
        st.markdown("#### Detailed Probabilities")
        for i, prob in enumerate(probabilities):
            st.write(f"- {FAULT_LABELS[i]}: **{round(prob*100, 2)}%**")

# ====================== FOOTER ======================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        Smart Electrical Fault Prediction System | Digital Twin + Machine Learning<br>
        Built with Python • Scikit-learn • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
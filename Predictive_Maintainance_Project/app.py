import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL AND SCALER
# --------------------------------------------------

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 30px;
}

.info-box {
    padding: 20px;
    border-radius: 10px;
    border: 1px solid #444;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">⚙️ Predictive Maintenance System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict machine failure before it happens using sensor readings.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("📊 About the Project")

    st.write(
        """
        This system uses machine sensor readings to predict
        whether a machine is likely to fail.

        **Machine Learning Model:** Random Forest

        **Input Parameters:**
        - Machine Type
        - Air Temperature
        - Process Temperature
        - Rotational Speed
        - Torque
        - Tool Wear
        """
    )

    st.divider()

    st.info(
        "💡 Enter the current machine sensor readings "
        "and click Predict Machine Failure."
    )


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("🔧 Machine Sensor Readings")

col1, col2 = st.columns(2)


with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temperature = st.number_input(
        "Air Temperature [K]",
        min_value=250.0,
        max_value=350.0,
        value=300.0,
        step=0.1
    )

    process_temperature = st.number_input(
        "Process Temperature [K]",
        min_value=250.0,
        max_value=400.0,
        value=310.0,
        step=0.1
    )


with col2:

    rotational_speed = st.number_input(
        "Rotational Speed [rpm]",
        min_value=500,
        max_value=3000,
        value=1500,
        step=10
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear [min]",
        min_value=0,
        max_value=300,
        value=100,
        step=1
    )


st.divider()


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

predict_button = st.button(
    "🔮 Predict Machine Failure",
    use_container_width=True
)


if predict_button:

    # Convert machine type to numerical value
    type_mapping = {
        "L": 0,
        "M": 1,
        "H": 2
    }

    machine_type_encoded = type_mapping[machine_type]


    # Create input dataframe
    input_data = pd.DataFrame(
        [[
            machine_type_encoded,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear
        ]],
        columns=[
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    )


    # Scale input
    input_scaled = scaler.transform(input_data)


    # Prediction
    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]
    probability_percentage = probability * 100


    # --------------------------------------------------
    # RESULT
    # --------------------------------------------------

    st.divider()

    st.subheader("📊 Prediction Result")




    # FAILURE
    if prediction == 1:

        st.error(
            "⚠️ MACHINE FAILURE PREDICTED!"
        )

        st.warning(
            "🔧 Maintenance should be performed soon."
        )

    # NORMAL
    else:

        st.success(
            "✅ MACHINE IS UNLIKELY TO FAIL"
        )

        st.info(
            "The machine appears to be operating normally."
        )


    # --------------------------------------------------
    # PROBABILITY
    # --------------------------------------------------

    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Failure Probability",
            f"{probability_percentage:.2f}%"
        )


    # --------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------

    with col2:

        if probability_percentage < 30:

            risk = "LOW"

        elif probability_percentage < 70:

            risk = "MEDIUM"

        else:

            risk = "HIGH"


        st.metric(
            "Risk Level",
            risk
        )


    # --------------------------------------------------
    # PROGRESS BAR
    # --------------------------------------------------

    st.write("### Failure Probability")

    st.progress(
        probability
    )


    st.caption(
        "The probability is estimated using the trained "
        "machine learning model."
    )

    # --------------------------------------------------
# SENSOR SUMMARY
# --------------------------------------------------

st.divider()

st.subheader("🔍 Sensor Reading Summary")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Air Temperature", f"{air_temperature:.1f} K")

with col2:
    st.metric("Process Temperature", f"{process_temperature:.1f} K")

with col3:
    st.metric("Rotational Speed", f"{rotational_speed} rpm")

with col4:
    st.metric("Torque", f"{torque:.1f} Nm")

with col5:
    st.metric("Tool Wear", f"{tool_wear} min")


# --------------------------------------------------
# RECOMMENDED ACTION
# --------------------------------------------------

st.subheader("🛠️ Recommended Action")

if probability_percentage >= 70:

    st.error(
        "🔴 HIGH RISK: Schedule maintenance immediately "
        "and inspect the machine."
    )

elif probability_percentage >= 30:

    st.warning(
        "🟠 MEDIUM RISK: Monitor the machine closely "
        "and consider maintenance soon."
    )

else:

    st.success(
        "🟢 LOW RISK: Continue normal operation and "
        "perform routine maintenance."
    )

# ============================================================
# CURRENT SENSOR READINGS
# ============================================================

st.divider()

st.subheader("📡 Current Sensor Readings")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🌡️ Air Temperature", f"{air_temperature:.2f} K")
    st.metric("⚙️ Rotational Speed", f"{rotational_speed:.0f} rpm")

with col2:
    st.metric("🔥 Process Temperature", f"{process_temperature:.2f} K")
    st.metric("🔧 Torque", f"{torque:.2f} Nm")

with col3:
    st.metric("🛠️ Tool Wear", f"{tool_wear:.0f} min")
    st.metric("🏭 Machine Type", machine_type)


# ============================================================
# RISK LEVEL EXPLANATION
# ============================================================

st.subheader("📖 Risk Level Guide")

risk_col1, risk_col2, risk_col3 = st.columns(3)

with risk_col1:
    st.success(
        "🟢 LOW RISK\n\n"
        "Machine is operating normally. "
        "Continue routine maintenance."
    )

with risk_col2:
    st.warning(
        "🟠 MEDIUM RISK\n\n"
        "Monitor the machine closely "
        "and consider maintenance soon."
    )

with risk_col3:
    st.error(
        "🔴 HIGH RISK\n\n"
        "Schedule maintenance immediately "
        "and inspect the machine."
    )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("🤖 Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Machine Learning Model",
        "Random Forest"
    )

with col2:
    st.metric(
        "Model Accuracy",
        "98.55%"
    )

with col3:
    st.metric(
        "Prediction Type",
        "Binary Classification"
    )

st.caption(
    "The model was trained using machine sensor readings "
    "to predict whether a machine is likely to fail."
)

# ================= PREDICTION HISTORY =================

st.divider()

st.subheader("📋 Prediction History")

if "history" not in st.session_state:
    st.session_state.history = []

# Save current prediction
if prediction is not None:
    history_record = {
        "Machine Type": machine_type,
        "Air Temperature": air_temperature,
        "Process Temperature": process_temperature,
        "Rotational Speed": rotational_speed,
        "Torque": torque,
        "Tool Wear": tool_wear,
        "Prediction": "Failure" if prediction == 1 else "No Failure",
        "Failure Probability": f"{probability_percentage:.2f}%"
    }

    if not st.session_state.history or st.session_state.history[-1] != history_record:
        st.session_state.history.append(history_record)

# Display history
if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("🗑️ Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions have been recorded yet.")

    # ================= DASHBOARD SUMMARY =================

st.divider()

st.subheader("📊 Prediction Summary")

if st.session_state.history:

    # Convert history into DataFrame
    summary_df = pd.DataFrame(st.session_state.history)

    # Calculate totals
    total_predictions = len(summary_df)
    total_failures = (summary_df["Prediction"] == "Failure").sum()
    total_normal = (summary_df["Prediction"] == "No Failure").sum()

    # Display summary numbers
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🔢 Total Predictions", total_predictions)

    with col2:
        st.metric("⚠️ Failures Predicted", total_failures)

    with col3:
        st.metric("✅ Normal Predictions", total_normal)


    # ================= PREDICTION DISTRIBUTION =================

    st.subheader("📈 Prediction Distribution")

    prediction_counts = summary_df["Prediction"].value_counts()

    st.bar_chart(prediction_counts)


    # ================= FAILURE PROBABILITY =================

    st.subheader("🎯 Failure Probability History")

    probability_values = (
        summary_df["Failure Probability"]
        .str.replace("%", "", regex=False)
        .astype(float)
    )

    probability_chart = pd.DataFrame({
        "Failure Probability (%)": probability_values
    })

    st.line_chart(probability_chart)


else:

    st.info("Make some predictions to see the dashboard statistics.")
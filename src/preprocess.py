import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from tensorflow.keras.models import load_model


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

REGRESSOR_PATH = os.path.join(
    MODEL_DIR, "wqi_regressor.keras"
)

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR, "quality_classifier.keras"
)

SCALER_PATH = os.path.join(
    MODEL_DIR, "feature_scaler.pkl"
)

ENCODER_PATH = os.path.join(
    MODEL_DIR, "label_encoder.pkl"
)


# ============================================================
# FEATURE ORDER
# IMPORTANT: Must match preprocess.py / config.py
# ============================================================

FEATURE_NAMES = [
    "temperature_C",
    "pH",
    "dissolved_oxygen_mgL",
    "turbidity_NTU",
    "ammonia_mgL",
    "nitrate_mgL",
    "phosphate_mgL",
    "conductivity_uScm",
    "rainfall_mm",
    "water_level_cm"
]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Pond Water Quality Prediction",
    page_icon="💧",
    layout="centered"
)


# ============================================================
# TITLE
# ============================================================

st.title("💧 Pond Water Quality Prediction System")

st.write(
    "Enter the water quality parameters below to predict "
    "Water Quality Index (WQI) and overall water quality."
)

st.divider()


# ============================================================
# CHECK FILES
# ============================================================

required_files = [
    REGRESSOR_PATH,
    CLASSIFIER_PATH,
    SCALER_PATH,
    ENCODER_PATH
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:

    st.error("Required model files are missing:")

    for file in missing_files:
        st.write(file)

    st.stop()


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():

    # Keras models
    regressor = load_model(REGRESSOR_PATH)

    classifier = load_model(CLASSIFIER_PATH)

    # IMPORTANT:
    # preprocess.py uses joblib.dump()
    # Therefore we MUST use joblib.load() here.

    scaler = joblib.load(SCALER_PATH)

    label_encoder = joblib.load(ENCODER_PATH)

    return (
        regressor,
        classifier,
        scaler,
        label_encoder
    )


try:

    regressor, classifier, scaler, encoder = load_models()

except Exception as e:

    st.error("Unable to load the trained models.")

    st.exception(e)

    st.stop()


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("🌊 Enter Water Quality Parameters")


col1, col2 = st.columns(2)


with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=-10.0,
        max_value=60.0,
        value=25.0,
        step=0.1
    )

    ph = st.number_input(
        "pH",
        min_value=0.0,
        max_value=14.0,
        value=7.0,
        step=0.1
    )

    dissolved_oxygen = st.number_input(
        "Dissolved Oxygen (mg/L)",
        min_value=0.0,
        max_value=30.0,
        value=6.0,
        step=0.1
    )

    turbidity = st.number_input(
        "Turbidity (NTU)",
        min_value=0.0,
        max_value=1000.0,
        value=5.0,
        step=0.1
    )

    ammonia = st.number_input(
        "Ammonia (mg/L)",
        min_value=0.0,
        max_value=100.0,
        value=0.5,
        step=0.01
    )


with col2:

    nitrate = st.number_input(
        "Nitrate (mg/L)",
        min_value=0.0,
        max_value=500.0,
        value=10.0,
        step=0.1
    )

    phosphate = st.number_input(
        "Phosphate (mg/L)",
        min_value=0.0,
        max_value=100.0,
        value=1.0,
        step=0.01
    )

    conductivity = st.number_input(
        "Conductivity (µS/cm)",
        min_value=0.0,
        max_value=10000.0,
        value=500.0,
        step=1.0
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=1000.0,
        value=5.0,
        step=0.1
    )

    water_level = st.number_input(
        "Water Level (cm)",
        min_value=0.0,
        max_value=1000.0,
        value=100.0,
        step=0.1
    )


st.divider()


# ============================================================
# PREDICTION
# ============================================================

if st.button(
    "🔍 Predict Water Quality",
    type="primary",
    use_container_width=True
):

    # --------------------------------------------------------
    # Create input data
    # --------------------------------------------------------

    input_data = pd.DataFrame(
        [[
            temperature,
            ph,
            dissolved_oxygen,
            turbidity,
            ammonia,
            nitrate,
            phosphate,
            conductivity,
            rainfall,
            water_level
        ]],
        columns=FEATURE_NAMES
    )


    # --------------------------------------------------------
    # Scale input
    # --------------------------------------------------------

    try:

        scaled_input = scaler.transform(
            input_data[FEATURE_NAMES].values
        ).astype(np.float32)

    except Exception as e:

        st.error("Error while scaling the input data.")

        st.exception(e)

        st.stop()


    # --------------------------------------------------------
    # Predict WQI
    # --------------------------------------------------------

    try:

        wqi_output = regressor.predict(
            scaled_input,
            verbose=0
        )

        predicted_wqi = float(
            np.asarray(wqi_output).reshape(-1)[0]
        )

    except Exception as e:

        st.error("Error while predicting WQI.")

        st.exception(e)

        st.stop()


    # --------------------------------------------------------
    # Predict Quality Class
    # --------------------------------------------------------

    try:

        classifier_output = classifier.predict(
            scaled_input,
            verbose=0
        )

        probabilities = np.asarray(
            classifier_output
        ).reshape(-1)

        predicted_index = int(
            np.argmax(probabilities)
        )

        confidence = float(
            np.max(probabilities)
        )

        predicted_quality = encoder.inverse_transform(
            [predicted_index]
        )[0]

    except Exception as e:

        st.error("Error while predicting water quality.")

        st.exception(e)

        st.stop()


    # --------------------------------------------------------
    # Keep WQI in 0-100 range
    # --------------------------------------------------------

    predicted_wqi = max(
        0.0,
        min(100.0, predicted_wqi)
    )


    # ========================================================
    # RESULTS
    # ========================================================

    st.success("Prediction completed successfully! 🎉")

    st.subheader("📊 Prediction Results")


    result_col1, result_col2 = st.columns(2)


    with result_col1:

        st.metric(
            "Predicted WQI",
            f"{predicted_wqi:.2f}"
        )


    with result_col2:

        st.metric(
            "Confidence",
            f"{confidence * 100:.1f}%"
        )


    # --------------------------------------------------------
    # Quality status
    # --------------------------------------------------------

    quality = str(predicted_quality).strip().lower()


    if quality == "good":

        st.success(
            f"💧 Overall Water Quality: **{predicted_quality}**"
        )

    elif quality == "moderate":

        st.warning(
            f"⚠️ Overall Water Quality: **{predicted_quality}**"
        )

    elif quality == "poor":

        st.error(
            f"🚨 Overall Water Quality: **{predicted_quality}**"
        )

    else:

        st.info(
            f"Overall Water Quality: **{predicted_quality}**"
        )


    # ========================================================
    # CLASS PROBABILITIES
    # ========================================================

    st.subheader("📈 Classification Probabilities")


    probability_df = pd.DataFrame(
        {
            "Water Quality": encoder.classes_,
            "Probability (%)": probabilities * 100
        }
    )


    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # INPUT SUMMARY
    # ========================================================

    st.subheader("🧪 Input Parameters")


    display_data = pd.DataFrame(
        {
            "Parameter": FEATURE_NAMES,
            "Value": [
                temperature,
                ph,
                dissolved_oxygen,
                turbidity,
                ammonia,
                nitrate,
                phosphate,
                conductivity,
                rainfall,
                water_level
            ]
        }
    )


    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Pond Water Quality Prediction System | "
    "Machine Learning based WQI prediction"
)

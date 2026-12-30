
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Load trained model, scaler and columns
@st.cache_resource
def load_models():
    model = joblib.load("knn_heart_model.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    columns = joblib.load("heart_columns.pkl")
    return model, scaler, columns

try:
    model, scaler, expected_columns = load_models()
except Exception as e:
    st.error("Unable to load model files.")
    st.exception(e)
    st.stop()

# Application title
st.title("❤️ Heart Disease Prediction")
st.markdown(
    "Enter patient medical details to predict the heart disease indicator."
)

st.info("This application uses a K-Nearest Neighbors (KNN) machine learning model.")

# Patient information
st.subheader("Patient Information")

age = st.slider("Age", 29, 77, 40)

sex = st.selectbox(
    "Sex",
    [1, 0],
    format_func=lambda x: "Male" if x == 1 else "Female"
)

# Medical information
st.subheader("Medical Details")

cp = st.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3],
    format_func=lambda x: {
        0: "Typical Angina",
        1: "Atypical Angina",
        2: "Non-Anginal Pain",
        3: "Asymptomatic"
    }[x]
)

trestbps = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=94,
    max_value=200,
    value=120
)

chol = st.number_input(
    "Cholesterol (mg/dL)",
    min_value=126,
    max_value=564,
    value=200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

restecg = st.selectbox(
    "Resting ECG",
    [0, 1, 2]
)

thalach = st.slider(
    "Maximum Heart Rate",
    71, 202, 150
)

exang = st.selectbox(
    "Exercise-Induced Angina",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)",
    0.0, 6.2, 1.0, step=0.1
)

slope = st.selectbox(
    "ST Slope",
    [0, 1, 2]
)

ca = st.selectbox(
    "Number of Major Vessels",
    [0, 1, 2, 3, 4]
)

thal = st.selectbox(
    "Thalassemia",
    [0, 1, 2, 3]
)

# Prediction button
if st.button("Predict Heart Disease", type="primary"):

    # Create input dictionary
    raw_input = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    # Convert input into DataFrame
    input_df = pd.DataFrame([raw_input])

    # Match training column order
    input_df = input_df[expected_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict result
    prediction = model.predict(scaled_input)[0]

    # Display result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Heart Disease Indicator: Positive")
    else:
        st.success("✅ Heart Disease Indicator: Negative")

    # Display prediction probability if available
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_input)[0]

        st.write("Prediction probabilities")

        st.write(
            f"Negative: {probabilities[0] * 100:.2f}%"
        )

        st.write(
            f"Positive: {probabilities[1] * 100:.2f}%"
        )

    st.caption(
        "Educational machine-learning prediction only. "
        "This result is not a medical diagnosis."
    )

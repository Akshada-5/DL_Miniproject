import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# --- Load model and scaler ---
model = load_model('C:/Users/Lenovo/Downloads/Deep-Learning-Projects-main/Deep-Learning-Projects-main/models/heart_model.h5')
scaler = joblib.load('models/scaler.pkl')

st.title("💓 Heart Disease Prediction Dashboard")
st.write("Enter the patient's health parameters below:")

# --- User Inputs ---
age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex", [("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]
restecg = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate", 60, 250, 150)
exang = st.selectbox("Exercise Induced Angina", [("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]
oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope (0–2)", [0, 1, 2])
ca = st.selectbox("No. of Major Vessels (0–4)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thalassemia (1–3)", [1, 2, 3])

# --- Prediction Button ---
if st.button("🔍 Predict"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0][0]

    if prediction > 0.5:
        st.error(f"⚠️ High Risk of Heart Disease ({prediction:.2f})")
    else:
        st.success(f"✅ No Heart Disease Likely ({prediction:.2f})")

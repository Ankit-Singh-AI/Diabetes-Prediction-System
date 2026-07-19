import streamlit as st
import pickle
import numpy as np

# Load Model and Scaler
model = pickle.load(open("diabetes_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction System")
st.write("Enter the details below to predict whether the person is diabetic or not.")

# Input Fields
pregnancies = st.number_input("Pregnancies", min_value=0)
glucose = st.number_input("Glucose", min_value=0)
blood_pressure = st.number_input("Blood Pressure", min_value=0)
skin_thickness = st.number_input("Skin Thickness", min_value=0)
insulin = st.number_input("Insulin", min_value=0)
bmi = st.number_input("BMI", min_value=0.0, format="%.2f")
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
age = st.number_input("Age", min_value=1)

# Prediction Button
if st.button("Predict"):

    input_data = np.array([[pregnancies,
                            glucose,
                            blood_pressure,
                            skin_thickness,
                            insulin,
                            bmi,
                            dpf,
                            age]])

    # Scale Input
    input_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("🔴 The Person is Diabetic")

        st.subheader("Possible Risk Factors")

        if glucose > 140:
            st.warning("⚠️ High Glucose Level Detected")

        if bmi > 30:
            st.warning("⚠️ High BMI - This may increase diabetes risk")

        if age > 45:
            st.warning("⚠️ Age above 45 years is a risk factor")

        if dpf > 0.5:
            st.warning("⚠️ Family history may increase diabetes risk")

    else:
        st.success("🟢 The Person is Not Diabetic")
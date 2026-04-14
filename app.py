import streamlit as st
import numpy as np
import pickle

# load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Boston House Price Prediction")

# 13 input fields

# Feature names (ONLY names)
feature_names = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX",
    "RM", "AGE", "DIS", "RAD", "TAX",
    "PTRATIO", "B", "LSTAT"
]

# Store values here
features = []

# Create input fields
for name in feature_names:
    val = st.number_input(f"{name}")
    features.append(val)

# Predict
if st.button("Predict"):
    input_array = np.array(features).reshape(1, -1)
    prediction = model.predict(input_array)

    st.success(f"Predicted Price: {prediction[0]}")


    
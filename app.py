import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction")

size = st.number_input("Size (SqFt)")
bhk = st.number_input("BHK", min_value=1)

city = st.selectbox(
    "City",
    ["Delhi", "Mumbai", "Chennai","Ludhiana","Pune","Jodhpur","Jaipur","Ahmedabad","Gurgaon","cuttack"]
)
Property_Type = st.number_input("Property_Type",min_value=0,step=1)

# Encode city
city_map = {
    "Cuttack":9,
    "Gurgaon":8,
    "Ahmedabad":7,
    "Jaipur":6,
    "Jodhpur":5,
    "Pune":4,
    "Ludhiana":3,
    "Delhi": 1,
    "Mumbai": 2,
    "Chennai": 0
}

city_encoded = city_map[city]

if st.button("Predict Price"):
    features = np.array(
        [[size, bhk, city_encoded,Property_Type]]
    )

    prediction = model.predict(features)

    st.success(
        f"Predicted Price: ₹ {prediction[0]:.2f} Lakhs"
    )
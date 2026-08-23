import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏠 House Price Prediction")
st.write("Predict an estimated property selling price using a trained ML model.")

model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

area = st.number_input("Area (sq ft)", min_value=100, value=1000, step=50)
bedrooms = st.number_input("Bedrooms", min_value=1, value=2, step=1)
bathrooms = st.number_input("Bathrooms", min_value=1, value=2, step=1)
kitchen = st.number_input("Kitchen", min_value=1, value=1, step=1)
hall = st.number_input("Hall", min_value=1, value=1, step=1)
balcony = st.number_input("Balcony", min_value=0, value=1, step=1)
location = st.selectbox("Location", ["rural", "semi-urban", "urban"])

if st.button("Predict Price"):
    location_encoded = encoder.transform([location])[0]

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "kitchen": kitchen,
        "hall": hall,
        "balcony": balcony,
        "location_encoded": location_encoded
    }])

    ml_price = model.predict(input_data)[0]

    rates = {
        "rural": 500,
        "semi-urban": 1500,
        "urban": 3000
    }

    market_price = area * rates[location]
    selling_price = int((ml_price + market_price) / 2)
    rent_price = int(selling_price * 0.005)

    st.success(f"Estimated Selling Price: ₹ {selling_price:,.0f}")
    st.info(f"Estimated Monthly Rent: ₹ {rent_price:,.0f}")
    st.write(f"ML Predicted Price: ₹ {ml_price:,.0f}")
    st.write(f"Market-based Price: ₹ {market_price:,.0f}")

import joblib
import pandas as pd

# Load trained model and encoder
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

def indian_currency(value):
    return f"₹ {value:,.0f}"

# Example user input
area = 1200
bedrooms = 3
bathrooms = 2
kitchen = 1
hall = 1
balcony = 2
location = "urban"

# Encode location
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

# Simple market-rate rule
rates = {
    "rural": 500,
    "semi-urban": 1500,
    "urban": 3000
}

market_price = area * rates[location]

# Hybrid estimate
selling_price = int((ml_price + market_price) / 2)

# Approx. monthly rent
rent_price = int(selling_price * 0.005)

print("ML Predicted Price :", indian_currency(ml_price))
print("Market Price       :", indian_currency(market_price))
print("Estimated Selling  :", indian_currency(selling_price))
print("Estimated Rent/Month:", indian_currency(rent_price))

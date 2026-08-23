import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("data.csv")

print("First 5 rows:")
print(df.head())

# -----------------------------
# 2. Basic data cleaning
# -----------------------------
df = df.drop_duplicates()
df = df.dropna()

# -----------------------------
# 3. Encode categorical location
# -----------------------------
encoder = LabelEncoder()
df["location_encoded"] = encoder.fit_transform(df["location"])

# -----------------------------
# 4. Select features and target
# -----------------------------
features = [
    "area",
    "bedrooms",
    "bathrooms",
    "kitchen",
    "hall",
    "balcony",
    "location_encoded"
]

X = df[features]
y = df["price"]

# -----------------------------
# 5. Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# 6. Train model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 7. Predict
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# 8. Evaluate
# -----------------------------
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-----------------")
print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"RMSE: {np.sqrt(mse):.2f}")
print(f"R2  : {r2:.2f}")

# -----------------------------
# 9. Save model
# -----------------------------
joblib.dump(model, "model.pkl")
joblib.dump(encoder, "encoder.pkl")

print("\nSaved model.pkl and encoder.pkl")

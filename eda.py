import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data.csv")

print(df.info())
print("\nStatistics:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nLocation counts:")
print(df["location"].value_counts())

plt.figure(figsize=(8, 5))
plt.scatter(df["area"], df["price"])
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("Area vs House Price")
plt.tight_layout()
plt.savefig("area_vs_price.png")
plt.close()

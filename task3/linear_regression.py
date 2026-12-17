
# LINEAR REGRESSION
# Dataset: House Price Prediction

# 1. Import Libraries

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create output folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)


# 2. Load Dataset

df = pd.read_csv("dataset/Housing.csv")

print("\n--- Dataset Overview ---")
print(df.head())
print("\nShape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nStatistics:\n", df.describe())


# 3. Simple Linear Regression
# Feature: Area
# Target: Price

X_simple = df[["area"]]
y = df["price"]

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

simple_predictions = simple_model.predict(X_test_s)


# Evaluate Simple Linear Regression

simple_mae = mean_absolute_error(y_test_s, simple_predictions)
simple_mse = mean_squared_error(y_test_s, simple_predictions)
simple_rmse = simple_mse ** 0.5
simple_r2 = r2_score(y_test_s, simple_predictions)

print("\n--- Simple Linear Regression ---")
print("MAE:", simple_mae)
print("MSE:", simple_mse)
print("RMSE:", simple_rmse)
print("R2 Score:", simple_r2)


# Visualize Simple Linear Regression

plt.figure(figsize=(8, 5))
plt.scatter(X_test_s["area"], y_test_s, label="Actual Prices")
plt.plot(
    X_test_s["area"],
    simple_predictions,
    color="red",
    label="Regression Line"
)
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Simple Linear Regression")
plt.legend()
plt.tight_layout()
plt.savefig("visualizations/simple_regression.png", dpi=300)
plt.show()
plt.close()


# 4. Multiple Linear Regression
# Features: Area, Bedrooms, Bathrooms, Stories, Parking

features = ["area", "bedrooms", "bathrooms", "stories", "parking"]

X_multiple = df[features]

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multiple, y, test_size=0.2, random_state=42
)

multiple_model = LinearRegression()
multiple_model.fit(X_train_m, y_train_m)

multiple_predictions = multiple_model.predict(X_test_m)


# Evaluate Multiple Linear Regression

multiple_mae = mean_absolute_error(y_test_m, multiple_predictions)
multiple_mse = mean_squared_error(y_test_m, multiple_predictions)
multiple_rmse = multiple_mse ** 0.5
multiple_r2 = r2_score(y_test_m, multiple_predictions)

print("\n--- Multiple Linear Regression ---")
print("MAE:", multiple_mae)
print("MSE:", multiple_mse)
print("RMSE:", multiple_rmse)
print("R2 Score:", multiple_r2)


# Visualize Actual vs Predicted Prices

plt.figure(figsize=(8, 5))
plt.scatter(y_test_m, multiple_predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Multiple Linear Regression")
plt.tight_layout()
plt.savefig("visualizations/multiple_regression.png", dpi=300)
plt.show()
plt.close()


# 5. Feature Coefficients

coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": multiple_model.coef_
})

print("\n--- Feature Coefficients ---")
print(coefficients)

plt.figure(figsize=(8, 5))
plt.bar(coefficients["Feature"], coefficients["Coefficient"])
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Multiple Regression Feature Coefficients")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("visualizations/feature_coefficients.png", dpi=300)
plt.show()
plt.close()


# 6. Save Predictions

results = pd.DataFrame({
    "Actual Price": y_test_m.values,
    "Predicted Price": multiple_predictions
})

results.to_csv("output/predictions.csv", index=False)


# 7. Save Model Performance

with open("output/model_metrics.txt", "w") as file:
    file.write("SIMPLE LINEAR REGRESSION\n")
    file.write(f"MAE: {simple_mae:.2f}\n")
    file.write(f"MSE: {simple_mse:.2f}\n")
    file.write(f"RMSE: {simple_rmse:.2f}\n")
    file.write(f"R2 Score: {simple_r2:.4f}\n")

    file.write("\nMULTIPLE LINEAR REGRESSION\n")
    file.write(f"MAE: {multiple_mae:.2f}\n")
    file.write(f"MSE: {multiple_mse:.2f}\n")
    file.write(f"RMSE: {multiple_rmse:.2f}\n")
    file.write(f"R2 Score: {multiple_r2:.4f}\n")


# 8. Final Summary

print("\n--- Model Comparison ---")
print("Simple Regression R2:", simple_r2)
print("Multiple Regression R2:", multiple_r2)

print("\nLinear Regression Completed Successfully!")
print("Visualizations saved in visualizations folder.")
print("Results saved in output folder.")

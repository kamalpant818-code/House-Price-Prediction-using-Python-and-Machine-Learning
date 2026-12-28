
# HOUSE PRICE PREDICTION PROJECT

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Load Dataset
print("Loading Housing Dataset...")

housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# 2. Data Analysis
print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# 3. Data Visualization
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], bins=30, kde=True)
plt.title("House Price Distribution")
plt.xlabel("House Value (in $100,000)")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.show()

# 4. Separate Features and Target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Create ML Pipeline
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LinearRegression()
)

# 7. Train Model
print("\nTraining Model...")
model.fit(X_train, y_train)

print("Model Training Completed!")

# 8. Predictions
y_pred = model.predict(X_test)

# 9. Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", mse ** 0.5)
print("R2 Score:", r2)

# 10. Actual vs Predicted Graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.3)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.show()

# 11. Save Trained Model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/house_price_model.pkl")

print("\nModel saved successfully!")
print("Project Training Completed!")


# HOUSE PRICE PREDICTION APPLICATION

import joblib
import pandas as pd

# Load trained model
model = joblib.load("model/house_price_model.pkl")

print("\n================================")
print("     HOUSE PRICE PREDICTOR")
print("================================")

print("\nEnter House Details:\n")

# Take input from user
med_inc = float(input("Median Income (in $10,000): "))
house_age = float(input("House Age (years): "))
rooms = float(input("Average Rooms: "))
bedrooms = float(input("Average Bedrooms: "))
population = float(input("Population: "))
occupancy = float(input("Average Occupancy: "))
latitude = float(input("Latitude: "))
longitude = float(input("Longitude: "))

# Prepare input data
data = pd.DataFrame([[
    med_inc,
    house_age,
    rooms,
    bedrooms,
    population,
    occupancy,
    latitude,
    longitude
]], columns=[
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
])

# Predict price
prediction = model.predict(data)[0]

# Convert into dollars
price = prediction * 100000

print("\n================================")
print("       PREDICTION RESULT")
print("================================")

print(f"Estimated House Value: ${price:,.2f}")

print("\nPrediction Completed!")

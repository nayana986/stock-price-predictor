# ================================
# STOCK PRICE PREDICTOR (DEBUG VERSION)
# ================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

print("🚀 Starting program...")

# Step 1: Download Stock Data
stock = 'AAPL'   # You can change to RELIANCE.NS

try:
    data = yf.download(stock, start='2015-01-01', end='2024-01-01')
    print("✅ Data downloaded successfully")
except Exception as e:
    print("❌ Error downloading data:", e)
    exit()

# Step 2: Check Data
if data.empty:
    print("❌ No data found. Check internet or stock name.")
    exit()

print(data.head())

# Step 3: Use Close price
data = data[['Close']]

# Step 4: Convert to numpy
dataset = data.values
print("📊 Dataset shape:", dataset.shape)

# Step 5: Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Step 6: Create training data
x = []
y = []

for i in range(60, len(scaled_data)):
    x.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

x, y = np.array(x), np.array(y)

print("✅ Training data created")

# Step 7: Split data
split = int(0.8 * len(x))

x_train = x[:split]
y_train = y[:split]

x_test = x[split:]
y_test = y[split:]

# Step 8: Reshape for model
x_train = x_train.reshape(x_train.shape[0], -1)
x_test = x_test.reshape(x_test.shape[0], -1)

# Step 9: Train model
model = LinearRegression()
model.fit(x_train, y_train)

print("✅ Model training complete")

# Step 10: Predict
predictions = model.predict(x_test)

print("✅ Prediction done")

# Step 11: Convert back to original values
predictions = scaler.inverse_transform(predictions.reshape(-1, 1))
y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

# Step 12: Plot graph
plt.figure(figsize=(10,5))
plt.plot(y_test, label='Actual Price')
plt.plot(predictions, label='Predicted Price')
plt.title(f"{stock} Stock Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()

print("📈 Showing graph...")
plt.show(block=True)

# Step 13: Evaluate
mse = mean_squared_error(y_test, predictions)
print("📉 Mean Squared Error:", mse)

print("🎉 Program Finished Successfully!")
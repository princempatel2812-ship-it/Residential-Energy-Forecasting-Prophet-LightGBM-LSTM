import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Hides annoying TensorFlow info warnings

print("Loading data and scaling for neural network...")
df = pd.read_csv('data/processed/energydata_features.csv', index_col='date', parse_dates=True)
target = 'Appliances'

# Train/Test Split
test_size = 14 * 24
forecast_horizon = 24

train = df.iloc[:-test_size].copy()
test = df.iloc[-test_size:].copy()

X_train = train.drop(columns=[target]).values
y_train = train[target].values.reshape(-1, 1)

X_test_24 = test.drop(columns=[target]).iloc[:forecast_horizon].values
actuals = test[target].iloc[:forecast_horizon]

# 1. Scale the data (Crucial for LSTMs)
X_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_train_scaled = X_scaler.fit_transform(X_train)
y_train_scaled = y_scaler.fit_transform(y_train)
X_test_24_scaled = X_scaler.transform(X_test_24)

# 2. Reshape input to be 3D [samples, time steps, features] for LSTM
X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_24_reshaped = X_test_24_scaled.reshape((X_test_24_scaled.shape[0], 1, X_test_24_scaled.shape[1]))

print("Building and training LSTM Architecture...")
# 3. Build LSTM Model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(X_train_reshaped.shape[1], X_train_reshaped.shape[2])))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

# Train the model (keeping epochs low so it runs quickly)
model.fit(X_train_reshaped, y_train_scaled, epochs=20, batch_size=32, verbose=0)

print("Generating 24-hour forecast...")
# 4. Predict and Inverse Scale
predictions_scaled = model.predict(X_test_24_reshaped, verbose=0)
predictions = y_scaler.inverse_transform(predictions_scaled).flatten()

# 5. Evaluate
rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae = mean_absolute_error(actuals, predictions)

# Calculate naive baseline MAE on the training set for MASE
naive_mae = mean_absolute_error(train[target].iloc[1:], train[target].iloc[:-1])
mase = mae / naive_mae if naive_mae != 0 else np.nan
bias = np.mean(predictions - actuals.values)

print(f"\n--- LSTM Forecast Results ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MASE: {mase:.3f}")
print(f"Bias: {bias:.2f}")

# 6. Plotting
plt.figure(figsize=(12, 6))
plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions, label='LSTM Forecast', color='red', linestyle=':')
plt.title(f'LSTM 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 6. Plotting
# Assign to 'fig' to prevent blank saves
fig = plt.figure(figsize=(12, 6))

plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions, label='LSTM Forecast', color='red', linestyle=':')
plt.title(f'LSTM 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Force save the exact object before displaying
fig.savefig("outputs/figures/lstm_forecast.png", dpi=300)
plt.show()
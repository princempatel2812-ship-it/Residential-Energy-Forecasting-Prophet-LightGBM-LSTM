import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

print("Loading engineered features data...")
# Load the features dataset we already built
df = pd.read_csv('data/processed/energydata_features.csv', index_col='date', parse_dates=True)
target = 'Appliances'

# Train/Test Split (14 days test, 24h horizon)
test_size = 14 * 24
forecast_horizon = 24

train = df.iloc[:-test_size].copy()
test = df.iloc[-test_size:].copy()

# Features and Target
X_train = train.drop(columns=[target])
y_train = train[target]

# For the forecast horizon, we take the first 24 hours of the test set features
X_test_24 = test.drop(columns=[target]).iloc[:forecast_horizon]
actuals = test[target].iloc[:forecast_horizon]

print("Fitting LightGBM model... (Leaf-wise tree growth)")
# Initialize and fit LightGBM
# verbose=-1 keeps the terminal output clean
model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
model.fit(X_train, y_train)

print("Generating 24-hour forecast...")
predictions = model.predict(X_test_24)

# Evaluate
rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae = mean_absolute_error(actuals, predictions)

# Calculate naive baseline MAE on the training set for MASE
naive_mae = mean_absolute_error(train[target].iloc[1:], train[target].iloc[:-1])
mase = mae / naive_mae if naive_mae != 0 else np.nan
bias = np.mean(predictions - actuals.values)

print(f"\n--- LightGBM Forecast Results ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MASE: {mase:.3f}")
print(f"Bias: {bias:.2f}")

# Plotting
plt.figure(figsize=(12, 6))
plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions, label='LightGBM Forecast', color='green', linestyle='-.')
plt.title(f'LightGBM 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
# 7. Plotting
# Assign to 'fig' to prevent blank saves
fig = plt.figure(figsize=(12, 6))

plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions, label='LightGBM Forecast', color='green', linestyle='-.')
plt.title(f'LightGBM 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Force save the exact object before displaying
fig.savefig("outputs/figures/lightgbm_forecast.png", dpi=300)
plt.show()
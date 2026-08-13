import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error

print("Loading data...")
# 1. Load Data
# We parse the dates but don't set it as the index yet, so we can rename it for Prophet
df = pd.read_csv('data/processed/energydata_hourly.csv', parse_dates=['date'])

# Prophet strictly requires the time column to be 'ds' and the target to be 'y'
prophet_df = df[['date', 'Appliances']].rename(columns={'date': 'ds', 'Appliances': 'y'})

# 2. Train/Test Split (14 days test, 24h horizon)
test_size = 14 * 24
forecast_horizon = 24

train = prophet_df.iloc[:-test_size].copy()
test = prophet_df.iloc[-test_size:].copy()
actuals = test['y'].iloc[:forecast_horizon]

print("Fitting Prophet model... (This is usually much faster than SARIMA)")
# 3. Initialize and Fit Prophet
# We explicitly turn on daily and weekly seasonality
model = Prophet(yearly_seasonality=False, daily_seasonality=True, weekly_seasonality=True)
model.fit(train)

# 4. Create Future Dataframe for the next 24 hours
# This automatically generates the next 24 hourly timestamps
future = model.make_future_dataframe(periods=forecast_horizon, freq='h')

# 5. Predict
print("Generating 24-hour forecast...")
forecast = model.predict(future)

# Extract just the 24 hour predictions (the last 24 rows of the 'yhat' column)
predictions = forecast['yhat'].iloc[-forecast_horizon:]

# 6. Evaluate
rmse = np.sqrt(mean_squared_error(actuals, predictions))
mae = mean_absolute_error(actuals, predictions)

# Calculate naive baseline MAE on the training set for MASE
naive_mae = mean_absolute_error(train['y'].iloc[1:], train['y'].iloc[:-1])
mase = mae / naive_mae if naive_mae != 0 else np.nan
bias = np.mean(predictions.values - actuals.values)

print(f"\n--- Prophet Forecast Results ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MASE: {mase:.3f}")
print(f"Bias: {bias:.2f}")

# 7. Plotting
plt.figure(figsize=(12, 6))
plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions.values, label='Prophet Forecast', color='blue', linestyle='--')
plt.title(f'Prophet 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 7. Plotting
# We assign the plot to a specific variable named 'fig'
fig = plt.figure(figsize=(12, 6)) 

plt.plot(actuals.values, label='Actual Usage', color='black')
plt.plot(predictions.values, label='Prophet Forecast', color='blue', linestyle='--')
plt.title(f'Prophet 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Hours into Test Set')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# We force Matplotlib to save this exact 'fig' object
fig.savefig("outputs/figures/prophet_forecast.png", dpi=300)

# Finally, display it on screen
plt.show()
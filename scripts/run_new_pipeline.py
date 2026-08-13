import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from prophet import Prophet
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Ensure output directories exist
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/metrics", exist_ok=True)
os.makedirs("outputs/forecasts", exist_ok=True)

print("--- Step 1: Loading Data ---")
df_hourly = pd.read_csv('data/processed/energydata_hourly.csv', parse_dates=['date'])
df_features = pd.read_csv('data/processed/energydata_features.csv', index_col='date', parse_dates=True)

target = 'Appliances'
test_size = 14 * 24
forecast_horizon = 24

train_hourly = df_hourly.iloc[:-test_size].copy()
test_hourly = df_hourly.iloc[-test_size:].copy()

actuals = test_hourly['Appliances'].iloc[:forecast_horizon].values
actuals_dates = test_hourly['date'].iloc[:forecast_horizon]

# Training set naive MAE for MASE calculations
naive_mae_train = mean_absolute_error(train_hourly['Appliances'].iloc[1:], train_hourly['Appliances'].iloc[:-1])

metrics_list = []
forecast_df = pd.DataFrame({'date': actuals_dates, 'Actual': actuals})

def calc_metrics(name, actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    mase = mae / naive_mae_train if naive_mae_train != 0 else np.nan
    bias = np.mean(pred - actual)
    metrics_list.append({
        'Model': name,
        'MAE (Wh)': round(mae, 2),
        'RMSE (Wh)': round(rmse, 2),
        'MASE': round(mase, 3),
        'Bias (Wh)': round(bias, 2)
    })

print("--- Step 2: Running Benchmarks ---")
# Benchmark 1: Mean
calc_metrics("Mean", actuals, np.full(forecast_horizon, train_hourly['Appliances'].mean()))

# Benchmark 2: Naive
calc_metrics("Naive", actuals, np.full(forecast_horizon, train_hourly['Appliances'].iloc[-1]))

# Benchmark 3: Daily Seasonal Naive
calc_metrics("Daily Seasonal Naive", actuals, train_hourly['Appliances'].iloc[-24:].values)

# Benchmark 4: Weekly Seasonal Naive
calc_metrics("Weekly Seasonal Naive", actuals, train_hourly['Appliances'].iloc[-168:-168+24].values)

# Benchmark 5: Drift
drift_val = (train_hourly['Appliances'].iloc[-1] - train_hourly['Appliances'].iloc[0]) / (len(train_hourly) - 1)
calc_metrics("Drift", actuals, train_hourly['Appliances'].iloc[-1] + drift_val * np.arange(1, forecast_horizon + 1))

print("--- Step 3: Running Prophet ---")
prophet_df = train_hourly[['date', 'Appliances']].rename(columns={'date': 'ds', 'Appliances': 'y'})
p_model = Prophet(yearly_seasonality=False, daily_seasonality=True, weekly_seasonality=True)
p_model.fit(prophet_df)
future = p_model.make_future_dataframe(periods=forecast_horizon, freq='h')
p_forecast = p_model.predict(future)
prophet_preds = p_forecast['yhat'].iloc[-forecast_horizon:].values

calc_metrics("Prophet", actuals, prophet_preds)
forecast_df['Prophet'] = prophet_preds

print("--- Step 4: Running LightGBM ---")
train_feat = df_features.iloc[:-test_size].copy()
test_feat = df_features.iloc[-test_size:].copy()

X_train_lgb = train_feat.drop(columns=[target])
y_train_lgb = train_feat[target]
X_test_lgb = test_feat.drop(columns=[target]).iloc[:forecast_horizon]

lgb_model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
lgb_model.fit(X_train_lgb, y_train_lgb)
lgb_preds = lgb_model.predict(X_test_lgb)

calc_metrics("LightGBM", actuals, lgb_preds)
forecast_df['LightGBM'] = lgb_preds

print("--- Step 5: Running LSTM ---")
X_tr_lstm = X_train_lgb.values
y_tr_lstm = y_train_lgb.values.reshape(-1, 1)
X_te_lstm = X_test_lgb.values

x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

X_tr_scaled = x_scaler.fit_transform(X_tr_lstm)
y_tr_scaled = y_scaler.fit_transform(y_tr_lstm)
X_te_scaled = x_scaler.transform(X_te_lstm)

X_tr_reshaped = X_tr_scaled.reshape((X_tr_scaled.shape[0], 1, X_tr_scaled.shape[1]))
X_te_reshaped = X_te_scaled.reshape((X_te_scaled.shape[0], 1, X_te_scaled.shape[1]))

lstm_model = Sequential([
    LSTM(50, activation='relu', input_shape=(X_tr_reshaped.shape[1], X_tr_reshaped.shape[2])),
    Dense(1)
])
lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_tr_reshaped, y_tr_scaled, epochs=20, batch_size=32, verbose=0)

lstm_preds_scaled = lstm_model.predict(X_te_reshaped, verbose=0)
lstm_preds = y_scaler.inverse_transform(lstm_preds_scaled).flatten()

calc_metrics("LSTM", actuals, lstm_preds)
forecast_df['LSTM'] = lstm_preds

# Save CSVs
results_df = pd.DataFrame(metrics_list)
results_df.to_csv("outputs/metrics/new_model_comparison.csv", index=False)
forecast_df.to_csv("outputs/forecasts/new_forecasts.csv", index=False)

print("\n=== FINAL METRICS SUMMARY ===")
print(results_df.to_string(index=False))

# Summary Plot
plt.figure(figsize=(14, 7))
plt.plot(actuals_dates, actuals, label='Actual Usage', color='black', linewidth=2)
plt.plot(actuals_dates, prophet_preds, label='Prophet', color='blue', linestyle='--')
plt.plot(actuals_dates, lgb_preds, label='LightGBM', color='green', linestyle='-.')
plt.plot(actuals_dates, lstm_preds, label='LSTM', color='red', linestyle=':')

plt.title('24-Hour Forecast Overlay: Prophet vs LightGBM vs LSTM')
plt.xlabel('Timestamp')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/figures/new_forecast_comparison.png", dpi=300)
plt.show()

print("\nPipeline execution complete! CSVs and plots saved to outputs/")
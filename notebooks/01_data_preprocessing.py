import os
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

os.makedirs("outputs/figures", exist_ok=True)

# Load hourly data
df = pd.read_csv("data/processed/energydata_hourly.csv", index_col="date", parse_dates=True)
series = df["Appliances"].dropna()

# 1. ADF Test Function
def run_adf(s, name="Original Series"):
    res = adfuller(s)
    print(f"--- ADF Test ({name}) ---")
    print(f"ADF Statistic: {res[0]:.4f}")
    print(f"p-value: {res[1]:.4f}")
    print("Stationary\n" if res[1] <= 0.05 else "Non-Stationary\n")

run_adf(series, "Original Series")

# 2. First Differencing
diff_series = series.diff().dropna()
run_adf(diff_series, "1st Differenced Series")

# 3. Plot ACF, PACF, and Differencing Comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Original vs Differenced
axes[0, 0].plot(series.values[:168], color="black")
axes[0, 0].set_title("Original Series (1 Week)")

axes[0, 1].plot(diff_series.values[:168], color="orange")
axes[0, 1].set_title("1st Differenced Series (1 Week)")

# ACF & PACF Plots
plot_acf(series, lags=48, ax=axes[1, 0])
axes[1, 0].set_title("ACF Plot (Original Series)")

plot_pacf(series, lags=48, ax=axes[1, 1], method="ywm")
axes[1, 1].set_title("PACF Plot (Original Series)")

plt.tight_layout()
fig.savefig("outputs/figures/stationarity_acf_pacf_analysis.png", dpi=300)
plt.show()
# Predictive Modeling of Residential Energy: A Comparison of Statistical, Machine Learning, and Deep Learning Approaches

**Author:** Prince Patel 
**Program:** MSc Data Science, University of Hertfordshire  
**Module:** Data Analysis with AI

## Project Overview
This repository contains a comparative analysis of advanced time-series forecasting architectures for predicting household smart-meter energy consumption over a 24-hour horizon. The project evaluates whether deep learning and feature-based machine learning offer justifiable accuracy improvements over robust additive statistical decomposition frameworks.

The models evaluated in this pipeline include:
* **Additive Statistical Modeling:** Meta Prophet
* **Feature-Based Machine Learning:** LightGBM (Leaf-wise Gradient Boosting)
* **Deep Learning:** LSTM (Long Short-Term Memory Neural Network)

## Repository Structure
```text
Energy_Forecasting_Project_V2/
├── README.md
├── requirements.txt
├── data/
│   └── processed/
│       ├── energydata_hourly.csv
│       └── energydata_features.csv
├── notebooks/
│   ├── 01_data_preprocessing.py
│   ├── 02_prophet_model.py
│   ├── 03_lightgbm_model.py
│   └── 04_lstm_model.py
├── scripts/
│   └── run_new_pipeline.py
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   └── metrics/

Setup and Installation: 
Ensure Python 3.9+ is installed.
Create and activate a virtual environment.
Install the required dependencies:
pip install -r requirements.txt

Note: TensorFlow requires specific configurations if running with GPU acceleration on Windows. CPU execution is sufficient for this project.

Execution
You can explore the individual models via the scripts in the notebooks/ folder, or execute the master pipeline to generate all combined metrics and figures simultaneously.

Run the Master Pipeline:
python scripts/run_new_pipeline.py

This script will:

Train and evaluate all benchmark heuristics (Mean, Naive, Seasonal Naives, Drift).

Train, predict, and evaluate Prophet, LightGBM, and LSTM architectures.

Output a combined evaluation CSV to outputs/metrics/new_model_comparison.csv.

Generate a high-resolution forecast overlay chart to outputs/figures/new_forecast_comparison.png.

Key Findings
The Prophet additive model is the definitive recommendation for practical smart-home deployment. It achieved the lowest overall error (RMSE: 158.66 Wh) and the best scaled error (MASE: 0.438). It successfully utilized dual daily and weekly Fourier seasonality terms to track human behavior without the extreme negative bias (-124.72 Wh) demonstrated by the LSTM network, proving highly efficient for deployment on low-power edge hardware.
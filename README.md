# Short-Term Electricity Load Forecasting (Python)

A beginner-friendly, reproducible Python time-series project for **24-hour-ahead hourly electricity demand (load) forecasting**, using a time-ordered train/test split so future data does not leak into training.

## What It Does
- Builds time features (hour of day using sine/cosine, weekend flag) and past load lags (1 hour, 24 hours, and 168 hours ago) plus temperature.
- Compares models against simple baselines (**Seasonal Naive** and **Ridge Regression**).
- Measures accuracy using **MAE**, **RMSE**, and **MAPE**.

## How to Run
1. Install the required packages:
   `pip install -r requirements.txt`
2. Run the script:
   `python forecast.py`

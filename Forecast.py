"""
24-Hour-Ahead Short-Term Electricity Load Forecasting
Compares Seasonal Naive baselines against Ridge Regression and Random Forest
using a strict chronological (leakage-free) train/test split.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def generate_sample_load_data(days: int = 120, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic hourly electricity load (MW) and ambient temperature (C)
    with daily, weekly, and temperature-driven demand patterns.
    Replace this function with pd.read_csv(...) for ENTSO-E / PJM data.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    hours = timestamps.hour.values
    dow = timestamps.dayofweek.values
    day_index = np.arange(len(timestamps)) / 24.0

    # Ambient temperature: seasonal drift + diurnal cycle + noise
    temp_c = (
        18.0
        + 6.0 * np.sin(2 * np.pi * day_index / 90.0)
        + 5.0 * np.sin(2 * np.pi * (hours - 8) / 24.0)
        + rng.normal(0, 1.5, len(timestamps))
    )

    # Load: base + morning/evening peaks + weekend dip + cooling/heating sensitivity
    diurnal = (
        80 * np.sin(2 * np.pi * (hours - 6) / 24.0)
        + 35 * np.sin(4 * np.pi * (hours - 16) / 24.0)
    )
    weekend_effect = np.where(dow >= 5, -60.0, 0.0)
    temp_effect = 4.5 * np.abs(temp_c - 18.0)
    noise = rng.normal(0, 15.0, len(timestamps))

    load_mw = 500.0 + diurnal + weekend_effect + temp_effect + noise
    return pd.DataFrame({"timestamp": timestamps, "load_mw": load_mw, "temp_c": temp_c})


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates calendar encodings and historical lag features (no future leakage)."""
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["timestamp"].dt.hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["timestamp"].dt.hour / 24.0)
    out["is_weekend"] = (out["timestamp"].dt.dayofweek >= 5).astype(int)

    # Lagged load values available at forecast origin
    out["lag_1"] = out["load_mw"].shift(1)
    out["lag_24"] = out["load_mw"].shift(24)
    out["lag_168"] = out["load_mw"].shift(168)

    # Rolling mean over prior 24 hours (shifted by 1 to avoid leakage)
    out["rolling_mean_24"] = out["load_mw"].shift(1).rolling(24).mean()

    return out.dropna().reset_index(drop=True)


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Model": name,
        "MAE (MW)": round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE (MW)": round(root_mean_squared_error(y_true, y_pred), 2),
        "MAPE (%)": round(mape(y_true, y_pred), 2),
    }


def main():
    raw_df = generate_sample_load_data(days=120)
    data = build_features(raw_df)

    feature_cols = [
        "temp_c",
        "hour_sin",
        "hour_cos",
        "is_weekend",
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
    ]

    # Strict chronological split: last 14 days (336 hours) as test set
    test_hours = 14 * 24
    train_df = data.iloc[:-test_hours]
    test_df = data.iloc[-test_hours:]

    X_train, y_train = train_df[feature_cols], train_df["load_mw"].values
    X_test, y_test = test_df[feature_cols], test_df["load_mw"].values

    results = [
        evaluate("Seasonal Naive (t-24)", y_test, test_df["lag_24"].values),
        evaluate("Seasonal Naive (t-168)", y_test, test_df["lag_168"].values),
    ]

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    results.append(evaluate("Ridge Regression", y_test, ridge.predict(X_test)))

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results.append(evaluate("Random Forest", y_test, rf.predict(X_test)))

    print("\n=== Test Set Performance (Last 14 Days, Chronological Split) ===")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
    

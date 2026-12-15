import numpy as np
import pandas as pd


def apply_probability_threshold(probabilities, threshold=0.5, positive_index=1):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 1:
        return (probabilities >= threshold).astype(int)
    if probabilities.shape[1] <= positive_index:
        positive_index = probabilities.shape[1] - 1
    return (probabilities[:, positive_index] >= threshold).astype(int)


def build_conformal_interval(y_true, y_calibration_true, y_calibration_pred,
                             prediction, coverage=0.90):
    residuals = np.abs(
        np.asarray(y_calibration_true).reshape(-1)
        - np.asarray(y_calibration_pred).reshape(-1)
    )
    if residuals.size == 0:
        return float(prediction), float(prediction)
    quantile = float(np.quantile(residuals, coverage))
    return float(prediction - quantile), float(prediction + quantile)


def split_time_series(df, target_column, horizon=10):
    if target_column not in df.columns:
        raise ValueError("Target column is required for time-series forecasting.")
    values = pd.to_numeric(df[target_column], errors="coerce").dropna()
    if len(values) < 4:
        raise ValueError("At least 4 numeric observations are required.")
    return values.iloc[:-horizon] if len(values) > horizon + 2 else values.iloc[:-2], \
        values.iloc[-horizon:] if len(values) > horizon + 2 else values.iloc[-2:]


def naive_forecast(df, target_column, horizon=10):
    values = pd.to_numeric(df[target_column], errors="coerce").dropna()
    if len(values) < 3:
        raise ValueError("At least 3 numeric observations are required.")
    horizon = min(max(int(horizon), 1), 365)
    window = max(1, min(7, len(values)))
    forecast_value = float(values.iloc[-window:].mean())
    forecast = pd.DataFrame({
        "Step": range(1, horizon + 1),
        "Forecast": [forecast_value] * horizon,
    })
    return forecast


def class_distribution_report(y):
    distribution = pd.Series(y).value_counts(dropna=False).sort_index()
    total = len(distribution)
    report = pd.DataFrame({
        "Class": distribution.index.astype(str),
        "Count": distribution.values,
        "Share": distribution.values / max(total, 1),
    })
    if len(report) > 1:
        minority = report["Count"].min()
        majority = report["Count"].max()
        report["Imbalance ratio"] = round(majority / max(minority, 1), 2)
    return report

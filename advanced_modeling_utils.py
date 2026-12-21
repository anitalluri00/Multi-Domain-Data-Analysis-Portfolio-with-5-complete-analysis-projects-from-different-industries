import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_model_data(
    features,
    target,
    test_size=0.2,
    calibration_size=0.2,
    classification=False,
    random_state=42,
):
    if not 0 < test_size < 1 or not 0 < calibration_size < 1:
        raise ValueError("Test and calibration proportions must be between 0 and 1.")

    stratify = target if classification else None
    development_x, test_x, development_y, test_y = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    calibration_stratify = development_y if classification else None
    train_x, calibration_x, train_y, calibration_y = train_test_split(
        development_x,
        development_y,
        test_size=calibration_size,
        random_state=random_state,
        stratify=calibration_stratify,
    )
    if len(train_x) < 2 or len(test_x) < 2:
        raise ValueError(
            "At least two training rows and two test rows are required for evaluation."
        )
    return train_x, train_y, calibration_x, calibration_y, test_x, test_y


def apply_probability_threshold(probabilities, threshold=0.5, positive_index=1):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 1:
        return (probabilities >= threshold).astype(int)
    if probabilities.shape[1] <= positive_index:
        positive_index = probabilities.shape[1] - 1
    return (probabilities[:, positive_index] >= threshold).astype(int)


def build_conformal_interval(
    y_calibration_true,
    y_calibration_pred,
    prediction,
    coverage=0.90,
):
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be between 0 and 1.")

    calibration_true = np.asarray(y_calibration_true).reshape(-1)
    calibration_pred = np.asarray(y_calibration_pred).reshape(-1)
    if calibration_true.size != calibration_pred.size:
        raise ValueError("Calibration targets and predictions must have equal lengths.")
    residuals = np.abs(
        calibration_true - calibration_pred
    )
    if residuals.size == 0:
        return float(prediction), float(prediction)
    quantile_level = min(np.ceil((residuals.size + 1) * coverage) / residuals.size, 1)
    quantile = float(np.quantile(residuals, quantile_level, method="higher"))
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
    total = int(distribution.sum())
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

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_datetime_columns(dataframe: pd.DataFrame) -> list[str]:
    candidates = []
    for column in dataframe.columns:
        series = dataframe[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            candidates.append(column)
            continue
        if not any(token in str(column).casefold() for token in ("date", "time", "timestamp")):
            continue
        sample = series.dropna().head(1000)
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            candidates.append(column)
    return candidates


def _seasonal_naive(history: pd.Series, horizon: int, period: int) -> np.ndarray:
    if period < 1:
        raise ValueError("Seasonal period must be at least 1.")
    if len(history) < period:
        raise ValueError(
            f"At least {period} observations are needed for seasonal period {period}."
        )
    pattern = history.iloc[-period:].to_numpy(dtype=float)
    return np.resize(pattern, horizon)


def _accuracy_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    denominator = np.abs(actual) + np.abs(predicted)
    smape_values = np.divide(
        2 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors, dtype=float),
        where=denominator != 0,
    )
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "sMAPE (%)": float(np.mean(smape_values) * 100),
    }


def seasonal_naive_forecast(
    dataframe: pd.DataFrame,
    date_column: str,
    target_column: str,
    *,
    frequency: str = "D",
    seasonal_period: int = 7,
    horizon: int = 7,
    backtest_splits: int = 5,
    coverage: float = 0.9,
) -> dict[str, object]:
    if date_column not in dataframe.columns or target_column not in dataframe.columns:
        raise ValueError("Choose existing date and numeric target columns.")
    if date_column == target_column:
        raise ValueError("Date and target columns must be different.")
    if seasonal_period < 1 or horizon < 1 or backtest_splits < 2:
        raise ValueError("Seasonal period and horizon must be positive; use at least 2 backtests.")
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be between 0 and 1.")

    working = dataframe[[date_column, target_column]].copy()
    working[date_column] = pd.to_datetime(working[date_column], errors="coerce")
    working[target_column] = pd.to_numeric(working[target_column], errors="coerce")
    working = working.dropna().sort_values(date_column)
    if working.empty:
        raise ValueError("No rows have both a valid date and numeric target.")
    period_count = len(
        pd.date_range(
            start=working[date_column].min(),
            end=working[date_column].max(),
            freq=frequency,
        )
    )
    if period_count > 100_000:
        raise ValueError(
            "The selected frequency creates over 100,000 time steps; choose a coarser frequency."
        )

    series = (
        working.set_index(date_column)[target_column]
        .resample(frequency)
        .mean()
        .dropna()
    )
    minimum_history = max(3, seasonal_period)
    if len(series) <= minimum_history + horizon:
        raise ValueError(
            "Not enough time periods for rolling backtests. Add more history or "
            "reduce the seasonal period and forecast horizon."
        )

    last_origin = len(series) - horizon
    origin_count = min(backtest_splits, last_origin - minimum_history + 1)
    origins = np.unique(
        np.linspace(minimum_history, last_origin, num=origin_count, dtype=int)
    )
    actual_values = []
    predicted_values = []
    backtest_rows = []
    for origin in origins:
        history = series.iloc[:origin]
        actual = series.iloc[origin : origin + horizon].to_numpy(dtype=float)
        predicted = _seasonal_naive(history, len(actual), seasonal_period)
        actual_values.extend(actual.tolist())
        predicted_values.extend(predicted.tolist())
        backtest_rows.append(
            {
                "Origin": str(history.index[-1]),
                **_accuracy_metrics(actual, predicted),
            }
        )

    actual_array = np.asarray(actual_values, dtype=float)
    predicted_array = np.asarray(predicted_values, dtype=float)
    metrics = _accuracy_metrics(actual_array, predicted_array)
    absolute_errors = np.abs(actual_array - predicted_array)
    interval_radius = float(np.quantile(absolute_errors, coverage, method="higher"))

    future_values = _seasonal_naive(series, horizon, seasonal_period)
    offset = pd.tseries.frequencies.to_offset(frequency)
    future_index = pd.date_range(
        start=series.index[-1] + offset,
        periods=horizon,
        freq=frequency,
    )
    forecast = pd.DataFrame(
        {
            "Date": future_index,
            "Forecast": future_values,
            "Lower": future_values - interval_radius,
            "Upper": future_values + interval_radius,
        }
    )
    return {
        "history": series.rename("Observed").rename_axis("Date").reset_index(),
        "forecast": forecast,
        "backtests": pd.DataFrame(backtest_rows),
        "metrics": metrics,
        "coverage": coverage,
        "interval_radius": interval_radius,
        "seasonal_period": seasonal_period,
        "frequency": frequency,
    }

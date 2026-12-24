from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def _psi(reference_share: np.ndarray, current_share: np.ndarray) -> float:
    epsilon = 1e-6
    reference_share = np.clip(reference_share, epsilon, None)
    current_share = np.clip(current_share, epsilon, None)
    return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))


def _numeric_bins(reference: pd.Series) -> np.ndarray:
    values = (
        pd.to_numeric(reference, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )
    if not values.size:
        return np.array([-np.inf, np.inf])
    quantiles = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
    if len(quantiles) <= 1:
        value = float(quantiles[0])
        delta = max(abs(value) * 0.001, 1e-6)
        return np.array([-np.inf, value - delta, value + delta, np.inf])
    return np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))


def _categorical_distribution(
    series: pd.Series,
    categories: list[str],
    other_label: str,
    missing_label: str,
) -> np.ndarray:
    values = series.astype("string").fillna(missing_label)
    allowed = set(categories) - {other_label}
    values = values.where(values.isin(allowed), other_label)
    counts = values.value_counts(normalize=True)
    return np.array([float(counts.get(category, 0.0)) for category in categories])


def compare_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    threshold: float = 0.2,
) -> pd.DataFrame:
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must both contain rows.")
    if not 0 < threshold:
        raise ValueError("Drift threshold must be positive.")

    rows = []
    for column in sorted(set(reference.columns).intersection(current.columns)):
        reference_series = reference[column]
        current_series = current[column]
        reference_missing = float(reference_series.isna().mean())
        current_missing = float(current_series.isna().mean())
        is_numeric = (
            pd.api.types.is_numeric_dtype(reference_series)
            and pd.api.types.is_numeric_dtype(current_series)
        )

        if is_numeric:
            reference_values = pd.to_numeric(
                reference_series,
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            current_values = pd.to_numeric(
                current_series,
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            reference_missing = 1 - len(reference_values) / len(reference_series)
            current_missing = 1 - len(current_values) / len(current_series)
            bins = _numeric_bins(reference_series)
            reference_counts = np.histogram(reference_values, bins=bins)[0]
            current_counts = np.histogram(current_values, bins=bins)[0]
            reference_share = np.append(
                reference_counts / max(len(reference_series), 1),
                reference_missing,
            )
            current_share = np.append(
                current_counts / max(len(current_series), 1),
                current_missing,
            )
            psi = _psi(reference_share, current_share)
            if not reference_values.size or not current_values.size:
                ks_p_value = np.nan
            else:
                ks_p_value = float(
                    ks_2samp(reference_values, current_values).pvalue
                )
            feature_type = "Numeric"
        else:
            reference_values = reference_series.astype("string").fillna("(missing)")
            current_values = current_series.astype("string").fillna("(missing)")
            combined = pd.concat([reference_values, current_values])
            existing_values = set(combined.dropna().astype(str))
            missing_label = "__MISSING__"
            while missing_label in existing_values:
                missing_label = f"_{missing_label}"
            other_label = "__OTHER__"
            while other_label in existing_values or other_label == missing_label:
                other_label = f"_{other_label}"
            combined = combined.astype("string").fillna(missing_label)
            top_categories = combined.value_counts().head(99).index.astype(str).tolist()
            categories = [*top_categories, other_label]
            reference_share = _categorical_distribution(
                reference_series,
                categories,
                other_label,
                missing_label,
            )
            current_share = _categorical_distribution(
                current_series,
                categories,
                other_label,
                missing_label,
            )
            psi = _psi(reference_share, current_share)
            ks_p_value = np.nan
            feature_type = "Categorical"

        status = "Drift detected" if pd.notna(psi) and psi >= threshold else "Stable"
        rows.append(
            {
                "Feature": column,
                "Type": feature_type,
                "Reference missing %": reference_missing * 100,
                "Current missing %": current_missing * 100,
                "Missing-rate change (pp)": (
                    current_missing - reference_missing
                )
                * 100,
                "PSI": psi,
                "KS p-value": ks_p_value,
                "Status": status,
            }
        )

    if not rows:
        raise ValueError("Reference and current datasets have no shared feature columns.")
    return pd.DataFrame(rows).sort_values("PSI", ascending=False, na_position="last")


def calculate_prediction_metrics(
    actual,
    predicted,
    task_type: str,
) -> dict[str, float | str | None]:
    actual_series = pd.Series(actual).reset_index(drop=True)
    predicted_series = pd.Series(predicted).reset_index(drop=True)
    if len(actual_series) != len(predicted_series):
        raise ValueError("Actual and predicted values must have equal lengths.")
    if actual_series.empty:
        raise ValueError("At least one actual/predicted pair is required.")
    paired = pd.DataFrame({"actual": actual_series, "predicted": predicted_series})
    paired = paired.dropna()
    if paired.empty:
        raise ValueError("No complete actual/predicted pairs were found.")

    if task_type == "Classification":
        actual_labels = paired["actual"].astype(str)
        predicted_labels = paired["predicted"].astype(str)
        return {
            "Task": task_type,
            "Rows": int(len(paired)),
            "Accuracy": float(accuracy_score(actual_labels, predicted_labels)),
            "Macro precision": float(
                precision_score(
                    actual_labels,
                    predicted_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "Macro recall": float(
                recall_score(
                    actual_labels,
                    predicted_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "Macro F1": float(
                f1_score(
                    actual_labels,
                    predicted_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    if task_type != "Regression":
        raise ValueError("Task type must be Classification or Regression.")

    actual_numeric = pd.to_numeric(paired["actual"], errors="coerce")
    predicted_numeric = pd.to_numeric(paired["predicted"], errors="coerce")
    numeric = pd.DataFrame(
        {"actual": actual_numeric, "predicted": predicted_numeric}
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.empty:
        raise ValueError("Regression monitoring requires numeric actual and predicted values.")
    return {
        "Task": task_type,
        "Rows": int(len(numeric)),
        "MAE": float(mean_absolute_error(numeric["actual"], numeric["predicted"])),
        "RMSE": float(
            np.sqrt(mean_squared_error(numeric["actual"], numeric["predicted"]))
        ),
        "R²": (
            float(r2_score(numeric["actual"], numeric["predicted"]))
            if len(numeric) > 1
            else None
        ),
    }

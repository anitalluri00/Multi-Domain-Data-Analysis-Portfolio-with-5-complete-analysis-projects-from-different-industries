import numpy as np
import pandas as pd


def remove_duplicates(df, subset=None):
    if subset:
        return df.drop_duplicates(subset=subset)
    return df.drop_duplicates()


def treat_outliers(df, columns=None, method="cap"):
    cleaned = df.copy()
    columns = columns or cleaned.select_dtypes(include=np.number).columns.tolist()

    for column in columns:
        if column not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[column], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        if method == "cap":
            cleaned[column] = series.clip(lower=lower, upper=upper)
        elif method == "remove":
            cleaned = cleaned.loc[
                (series.isna()) | ((series >= lower) & (series <= upper))
            ]
    return cleaned


def validate_schema(df, required_columns=None, expected_types=None):
    issues = []
    required_columns = required_columns or []
    expected_types = expected_types or {}

    for column in required_columns:
        if column not in df.columns:
            issues.append(f"Missing required column: {column}")

    for column, expected in expected_types.items():
        if column not in df.columns:
            issues.append(f"Missing schema column: {column}")
            continue
        actual_numeric = pd.api.types.is_numeric_dtype(df[column])
        if expected == "numeric" and not actual_numeric:
            issues.append(f"Column '{column}' must be numeric")
        if expected == "categorical" and actual_numeric:
            issues.append(f"Column '{column}' must be categorical")
    return issues


def calculate_drift(reference, current, threshold=0.1):
    reports = []
    for column in sorted(set(reference.columns).intersection(current.columns)):
        reference_series = reference[column].dropna()
        current_series = current[column].dropna()
        if reference_series.empty or current_series.empty:
            continue

        if pd.api.types.is_numeric_dtype(reference_series) and pd.api.types.is_numeric_dtype(current_series):
            reference_mean = float(reference_series.mean())
            current_mean = float(current_series.mean())
            scale = max(abs(reference_mean), float(reference_series.std()), 1.0)
            drift_score = abs(current_mean - reference_mean) / scale
        else:
            reference_distribution = reference_series.astype(str).value_counts(normalize=True)
            current_distribution = current_series.astype(str).value_counts(normalize=True)
            categories = set(reference_distribution.index).union(current_distribution.index)
            drift_score = float(sum(
                abs(reference_distribution.get(category, 0.0) - current_distribution.get(category, 0.0))
                for category in categories
            ) / 2.0)

        reports.append({
            "Column": column,
            "Drift score": round(drift_score, 4),
            "Status": "Drift detected" if drift_score >= threshold else "Stable",
        })
    return pd.DataFrame(reports)


def preview_train_test_split(df, target_column, test_size=0.2, random_state=42):
    if target_column not in df.columns:
        return None, None
    train_count = max(1, int(len(df) * (1.0 - test_size)))
    train = df.iloc[:train_count].copy()
    test = df.iloc[train_count:].copy()
    return train, test

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def adjust_p_values(p_values, method: str = "Holm") -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if not finite_positions.size:
        return adjusted

    finite_values = values[finite_positions]
    if np.any((finite_values < 0) | (finite_values > 1)):
        raise ValueError("p-values must be between 0 and 1.")
    order = np.argsort(finite_values)
    sorted_values = finite_values[order]
    count = len(sorted_values)

    if method == "Holm":
        corrected = np.maximum.accumulate(
            sorted_values * np.arange(count, 0, -1)
        )
    elif method == "Benjamini-Hochberg":
        ranks = np.arange(1, count + 1)
        corrected = np.minimum.accumulate(
            (sorted_values * count / ranks)[::-1]
        )[::-1]
    else:
        raise ValueError("Correction method must be Holm or Benjamini-Hochberg.")

    corrected = np.clip(corrected, 0.0, 1.0)
    finite_adjusted = np.empty(count, dtype=float)
    finite_adjusted[order] = corrected
    adjusted[finite_positions] = finite_adjusted
    return adjusted


def _bootstrap_difference(
    first: np.ndarray,
    second: np.ndarray,
    statistic: str,
    iterations: int,
    random_state: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(random_state)
    differences = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        first_sample = rng.choice(first, size=len(first), replace=True)
        second_sample = rng.choice(second, size=len(second), replace=True)
        if statistic == "median":
            differences[iteration] = np.median(second_sample) - np.median(first_sample)
        else:
            differences[iteration] = np.mean(second_sample) - np.mean(first_sample)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return float(lower), float(upper)


def compare_two_groups(
    dataframe: pd.DataFrame,
    group_column: str,
    outcome_columns: list[str],
    *,
    correction: str = "Holm",
    bootstrap_iterations: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    if group_column not in dataframe.columns:
        raise ValueError(f"Unknown group column: {group_column}")
    if not outcome_columns:
        raise ValueError("Select at least one numeric outcome column.")
    if bootstrap_iterations < 100:
        raise ValueError("Use at least 100 bootstrap iterations.")

    groups = dataframe[group_column].dropna().unique()
    if len(groups) != 2:
        raise ValueError("Choose a grouping column with exactly two non-missing groups.")

    first_label, second_label = groups
    rows = []
    for outcome_index, outcome_column in enumerate(outcome_columns):
        if outcome_column not in dataframe.columns:
            raise ValueError(f"Unknown outcome column: {outcome_column}")
        if not pd.api.types.is_numeric_dtype(dataframe[outcome_column]):
            raise ValueError(f"Outcome column '{outcome_column}' must be numeric.")

        subset = dataframe[[group_column, outcome_column]].dropna()
        first = pd.to_numeric(
            subset.loc[subset[group_column] == first_label, outcome_column],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        second = pd.to_numeric(
            subset.loc[subset[group_column] == second_label, outcome_column],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        if len(first) < 3 or len(second) < 3:
            raise ValueError(
                f"Outcome '{outcome_column}' needs at least 3 valid rows in each group."
            )

        first_normality_p = float(
            stats.shapiro(first[:5000]).pvalue if len(first) >= 3 else np.nan
        )
        second_normality_p = float(
            stats.shapiro(second[:5000]).pvalue if len(second) >= 3 else np.nan
        )
        variance_p = float(stats.levene(first, second, center="median").pvalue)
        approximately_normal = first_normality_p >= 0.05 and second_normality_p >= 0.05

        if approximately_normal:
            test = stats.ttest_ind(second, first, equal_var=False)
            test_name = "Welch's t-test"
            effect = float(np.mean(second) - np.mean(first))
            pooled_variance = (
                ((len(first) - 1) * np.var(first, ddof=1))
                + ((len(second) - 1) * np.var(second, ddof=1))
            ) / (len(first) + len(second) - 2)
            pooled_sd = float(np.sqrt(pooled_variance))
            correction_factor = 1 - 3 / (4 * (len(first) + len(second)) - 9)
            effect_size = (
                correction_factor * effect / pooled_sd if pooled_sd > 0 else 0.0
            )
            effect_size_name = "Hedges' g"
            ci_low, ci_high = _bootstrap_difference(
                first,
                second,
                "mean",
                bootstrap_iterations,
                random_state + outcome_index,
            )
            effect_name = "Mean difference"
        else:
            test = stats.mannwhitneyu(first, second, alternative="two-sided")
            test_name = "Mann–Whitney U"
            effect = float(np.median(second) - np.median(first))
            effect_size = 1 - (2 * float(test.statistic)) / (len(first) * len(second))
            effect_size_name = "Rank-biserial correlation"
            ci_low, ci_high = _bootstrap_difference(
                first,
                second,
                "median",
                bootstrap_iterations,
                random_state + outcome_index,
            )
            effect_name = "Median difference"

        rows.append(
            {
                "Outcome": outcome_column,
                "Group 1": str(first_label),
                "Group 2": str(second_label),
                "Group 1 n": len(first),
                "Group 2 n": len(second),
                "Test": test_name,
                "Effect": effect_name,
                "Effect estimate": effect,
                "95% CI lower": ci_low,
                "95% CI upper": ci_high,
                "Effect size": effect_size,
                "Effect size type": effect_size_name,
                "p-value": float(test.pvalue),
                "Group 1 Shapiro p": first_normality_p,
                "Group 2 Shapiro p": second_normality_p,
                "Levene p": variance_p,
            }
        )

    result = pd.DataFrame(rows)
    result["Adjusted p-value"] = adjust_p_values(
        result["p-value"].to_numpy(),
        correction,
    )
    result["Correction"] = correction
    result["Significant (adjusted p < 0.05)"] = result["Adjusted p-value"] < 0.05
    return result

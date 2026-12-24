from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _encode_covariates(frame: pd.DataFrame) -> pd.DataFrame:
    encoded_parts = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            median = numeric.median()
            numeric = numeric.fillna(median if pd.notna(median) else 0)
            numeric.name = f"numeric__{column}"
            encoded_parts.append(numeric)
        else:
            if series.nunique(dropna=True) > 30:
                raise ValueError(
                    f"Covariate '{column}' has over 30 categories; exclude or group it first."
                )
            missing_label = "__MISSING__"
            existing_values = set(series.dropna().astype(str))
            while missing_label in existing_values:
                missing_label = f"_{missing_label}"
            categorical = series.astype("string").fillna(missing_label)
            encoded_parts.append(
                pd.get_dummies(
                    categorical,
                    prefix=f"categorical__{column}",
                    drop_first=True,
                    dtype=float,
                )
            )
    if not encoded_parts:
        return pd.DataFrame(index=frame.index)
    encoded = pd.concat(encoded_parts, axis=1).astype(float)
    encoded = encoded.loc[:, encoded.nunique(dropna=False) > 1]
    if encoded.shape[1] > 50:
        raise ValueError(
            "Selected covariates expand to over 50 features; reduce the covariate set."
        )
    return encoded


def _propensity_scores(
    covariates: np.ndarray,
    treatment: np.ndarray,
) -> np.ndarray:
    prevalence = float(np.mean(treatment))
    if covariates.shape[1] == 0:
        return np.full(len(treatment), prevalence, dtype=float)
    if len(np.unique(treatment)) != 2:
        raise ValueError("Both treatment groups must be represented.")
    standardized = StandardScaler().fit_transform(covariates)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(standardized, treatment)
    return model.predict_proba(standardized)[:, 1]


def _weighted_effect(
    outcome: np.ndarray,
    treatment: np.ndarray,
    covariates: np.ndarray,
) -> tuple[float, np.ndarray]:
    propensity = np.clip(
        _propensity_scores(covariates, treatment),
        0.01,
        0.99,
    )
    treated_weights = 1 / propensity[treatment == 1]
    control_weights = 1 / (1 - propensity[treatment == 0])
    treated_mean = float(
        np.average(outcome[treatment == 1], weights=treated_weights)
    )
    control_mean = float(
        np.average(outcome[treatment == 0], weights=control_weights)
    )
    return treated_mean - control_mean, propensity


def _standardized_mean_differences(
    covariates: np.ndarray,
    treatment: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    if covariates.shape[1] == 0:
        return np.array([], dtype=float)
    treated = treatment == 1
    control = treatment == 0
    if weights is None:
        treated_weights = np.ones(treated.sum(), dtype=float)
        control_weights = np.ones(control.sum(), dtype=float)
    else:
        treated_weights = weights[treated]
        control_weights = weights[control]

    treated_values = covariates[treated]
    control_values = covariates[control]
    treated_mean = np.average(treated_values, axis=0, weights=treated_weights)
    control_mean = np.average(control_values, axis=0, weights=control_weights)
    treated_variance = np.average(
        np.square(treated_values - treated_mean),
        axis=0,
        weights=treated_weights,
    )
    control_variance = np.average(
        np.square(control_values - control_mean),
        axis=0,
        weights=control_weights,
    )
    pooled_sd = np.sqrt((treated_variance + control_variance) / 2)
    differences = treated_mean - control_mean
    return np.divide(
        differences,
        pooled_sd,
        out=np.zeros_like(differences, dtype=float),
        where=pooled_sd > 0,
    )


def estimate_ipw_effect(
    dataframe: pd.DataFrame,
    treatment_column: str,
    outcome_column: str,
    control_value,
    treated_value,
    covariate_columns: list[str] | None = None,
    *,
    bootstrap_iterations: int = 200,
    random_state: int = 42,
) -> dict[str, object]:
    covariate_columns = list(covariate_columns or [])
    if treatment_column not in dataframe or outcome_column not in dataframe:
        raise ValueError("Choose existing treatment and outcome columns.")
    if treatment_column == outcome_column:
        raise ValueError("Treatment and outcome columns must be different.")
    if control_value == treated_value:
        raise ValueError("Control and treatment values must be different.")
    if bootstrap_iterations < 50:
        raise ValueError("Use at least 50 bootstrap iterations.")
    if any(
        column not in dataframe.columns
        or column in {treatment_column, outcome_column}
        for column in covariate_columns
    ):
        raise ValueError("Covariates must be existing columns distinct from treatment and outcome.")

    columns = [treatment_column, outcome_column, *covariate_columns]
    working = dataframe[columns].copy()
    working[outcome_column] = pd.to_numeric(
        working[outcome_column],
        errors="coerce",
    )
    working[outcome_column] = working[outcome_column].replace(
        [np.inf, -np.inf], np.nan
    )
    working = working.dropna(subset=[treatment_column, outcome_column])
    working = working.loc[
        working[treatment_column].isin([control_value, treated_value])
    ].copy()
    if len(working) < 20:
        raise ValueError("At least 20 complete treatment and outcome rows are required.")

    treatment = (working[treatment_column] == treated_value).to_numpy(dtype=int)
    if treatment.sum() < 5 or (1 - treatment).sum() < 5:
        raise ValueError("Each treatment group needs at least 5 complete rows.")
    outcome = working[outcome_column].to_numpy(dtype=float)
    encoded = _encode_covariates(working[covariate_columns])
    covariates = encoded.to_numpy(dtype=float)

    effect, propensity = _weighted_effect(outcome, treatment, covariates)
    weights = np.where(treatment == 1, 1 / propensity, 1 / (1 - propensity))
    weight_cap = float(np.quantile(weights, 0.99))
    clipped_weights = np.minimum(weights, weight_cap)
    before_balance = _standardized_mean_differences(covariates, treatment)
    after_balance = _standardized_mean_differences(
        covariates,
        treatment,
        clipped_weights,
    )

    rng = np.random.default_rng(random_state)
    treated_indices = np.flatnonzero(treatment == 1)
    control_indices = np.flatnonzero(treatment == 0)
    bootstrap_effects = []
    for _ in range(bootstrap_iterations):
        sample_indices = np.concatenate(
            [
                rng.choice(treated_indices, size=len(treated_indices), replace=True),
                rng.choice(control_indices, size=len(control_indices), replace=True),
            ]
        )
        sampled_treatment = treatment[sample_indices]
        sampled_outcome = outcome[sample_indices]
        sampled_propensity = propensity[sample_indices]
        sampled_weights = np.where(
            sampled_treatment == 1,
            1 / sampled_propensity,
            1 / (1 - sampled_propensity),
        )
        sampled_effect = float(
            np.average(
                sampled_outcome[sampled_treatment == 1],
                weights=sampled_weights[sampled_treatment == 1],
            )
            - np.average(
                sampled_outcome[sampled_treatment == 0],
                weights=sampled_weights[sampled_treatment == 0],
            )
        )
        if np.isfinite(sampled_effect):
            bootstrap_effects.append(sampled_effect)

    if len(bootstrap_effects) < max(30, bootstrap_iterations // 2):
        raise ValueError(
            "Too few valid bootstrap samples; check treatment-group overlap and covariates."
        )
    ci_low, ci_high = np.quantile(bootstrap_effects, [0.025, 0.975])
    treated_effective_n = float(
        np.square(clipped_weights[treatment == 1].sum())
        / np.square(clipped_weights[treatment == 1]).sum()
    )
    control_effective_n = float(
        np.square(clipped_weights[treatment == 0].sum())
        / np.square(clipped_weights[treatment == 0]).sum()
    )
    outside_overlap = float(
        np.mean((propensity < 0.05) | (propensity > 0.95))
    )

    balance = pd.DataFrame(
        {
            "Covariate": encoded.columns,
            "SMD before weighting": before_balance,
            "SMD after weighting": after_balance,
        }
    )
    return {
        "effect": float(effect),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "control_value": str(control_value),
        "treated_value": str(treated_value),
        "control_mean": float(outcome[treatment == 0].mean()),
        "treated_mean": float(outcome[treatment == 1].mean()),
        "rows": len(working),
        "control_rows": int((treatment == 0).sum()),
        "treated_rows": int((treatment == 1).sum()),
        "outside_overlap_fraction": outside_overlap,
        "effective_control_n": control_effective_n,
        "effective_treated_n": treated_effective_n,
        "balance": balance,
        "assumptions": [
            "Treatment is binary and the outcome is numeric.",
            "Conditional exchangeability: selected covariates capture all important confounders.",
            "Positivity: each covariate profile has a non-zero chance of either treatment.",
            "Consistency and no interference between observations.",
            "Propensity scores use regularized logistic regression and are clipped to [0.01, 0.99]; balance diagnostics cap weights at the 99th percentile.",
            "The confidence interval is a stratified bootstrap conditional on the fitted propensity scores; it does not include propensity-model refitting uncertainty.",
        ],
    }

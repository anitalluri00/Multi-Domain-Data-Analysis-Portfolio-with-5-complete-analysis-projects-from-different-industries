from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


SOURCE_ROW_ID = "Source row ID"
SOURCE_IDENTIFIER = "Source identifier"
_OUTPUT_COLUMNS = {
    SOURCE_ROW_ID,
    SOURCE_IDENTIFIER,
    "Cluster assignment",
    "Anomaly flag",
    "Anomaly score",
    "Anomaly percentile",
}
_MAX_CATEGORICAL_LEVELS = 20
_MAX_DENSITY_ROWS = 20_000
_MAX_HIERARCHICAL_ROWS = 10_000
_MAX_DIAGNOSTIC_ROWS = 5_000


def _source_row_ids(dataframe: pd.DataFrame) -> list[str]:
    row_ids = dataframe.index.map(str).tolist()
    if dataframe.index.is_unique:
        return row_ids
    return [f"{row_id}#{position + 1}" for position, row_id in enumerate(row_ids)]


def _prepare_features(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    *,
    numeric_imputation: str = "median",
    numeric_constant: float = 0.0,
    categorical_imputation: str = "most_frequent",
    categorical_constant: str = "(missing)",
    scale_numeric: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    selected_features = list(features)
    if dataframe.empty:
        raise ValueError("Unsupervised analysis requires at least one row.")
    if not selected_features:
        raise ValueError("Select at least one feature.")
    if len(selected_features) != len(set(selected_features)):
        raise ValueError("Feature selections must be unique.")

    missing_features = set(selected_features) - set(dataframe.columns)
    if missing_features:
        raise ValueError(f"Selected features are missing: {sorted(missing_features)}.")
    if _OUTPUT_COLUMNS.intersection(selected_features):
        raise ValueError("Selected features conflict with reserved analysis output columns.")
    if numeric_imputation not in {"median", "mean", "constant"}:
        raise ValueError("Numeric imputation must be median, mean, or constant.")
    if categorical_imputation not in {"most_frequent", "constant"}:
        raise ValueError("Categorical imputation must be most_frequent or constant.")
    if not np.isfinite(numeric_constant):
        raise ValueError("Numeric constant imputation must be finite.")

    numeric_features = [
        column
        for column in selected_features
        if pd.api.types.is_numeric_dtype(dataframe[column])
        and not pd.api.types.is_bool_dtype(dataframe[column])
    ]
    categorical_features = [
        column for column in selected_features if column not in numeric_features
    ]
    transformed_parts = []
    imputation_details = {}

    if numeric_features:
        numeric = dataframe.loc[:, numeric_features].apply(
            pd.to_numeric,
            errors="coerce",
        )
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        empty_features = numeric.columns[numeric.isna().all()].tolist()
        if empty_features:
            raise ValueError(
                f"Selected features have no usable numeric values: {empty_features}."
            )
        if numeric_imputation == "constant":
            numeric = numeric.fillna(numeric_constant)
        elif numeric_imputation == "mean":
            numeric = numeric.fillna(numeric.mean())
        else:
            numeric = numeric.fillna(numeric.median())
        values = numeric.to_numpy(dtype=float)
        if scale_numeric:
            values = StandardScaler().fit_transform(values)
        transformed_parts.append(
            pd.DataFrame(
                values,
                index=dataframe.index,
                columns=[f"numeric__{column}" for column in numeric_features],
            )
        )
        imputation_details["numeric"] = numeric_imputation

    grouped_categories = []
    if categorical_features:
        categorical = pd.DataFrame(index=dataframe.index)
        for column in categorical_features:
            series = dataframe[column].astype("string")
            observed = set(series.dropna().astype(str))
            missing_label = "__MISSING__"
            while missing_label in observed:
                missing_label = f"_{missing_label}"

            if categorical_imputation == "constant":
                fill_value = str(categorical_constant)
            else:
                mode = series.dropna().mode()
                fill_value = str(mode.iloc[0]) if not mode.empty else missing_label
            series = series.fillna(fill_value)

            unique_values = series.nunique(dropna=True)
            if unique_values > _MAX_CATEGORICAL_LEVELS:
                other_label = "__OTHER__"
                while other_label in set(series.astype(str)):
                    other_label = f"_{other_label}"
                missing_label = "__MISSING__"
                while missing_label in set(series.astype(str)):
                    missing_label = f"_{missing_label}"

                counts = series.value_counts()
                frequent = [
                    value
                    for value in counts.index.astype(str).tolist()
                    if value != fill_value
                ][:_MAX_CATEGORICAL_LEVELS - 2]
                keep = {*frequent, fill_value}
                series = series.where(series.astype(str).isin(keep), other_label)
                grouped_categories.append(column)
            categorical[column] = series.astype(str)

        encoded = pd.get_dummies(
            categorical,
            prefix=[f"categorical__{column}" for column in categorical.columns],
            dtype=float,
        )
        transformed_parts.append(encoded)
        imputation_details["categorical"] = categorical_imputation
        imputation_details["grouped_rare_categories"] = grouped_categories

    transformed = pd.concat(transformed_parts, axis=1)
    transformed = transformed.replace([np.inf, -np.inf], np.nan)
    if transformed.isna().any().any():
        raise ValueError("Feature preprocessing produced missing or infinite values.")
    configuration = {
        "selected_features": selected_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_imputation": numeric_imputation,
        "numeric_constant": numeric_constant if numeric_imputation == "constant" else None,
        "categorical_imputation": categorical_imputation,
        "categorical_constant": (
            categorical_constant if categorical_imputation == "constant" else None
        ),
        "scale_numeric": scale_numeric,
        "encoded_feature_count": transformed.shape[1],
        "rare_categories_grouped": grouped_categories,
    }
    return transformed, configuration


def _fit_kmeans(
    values: np.ndarray,
    n_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        centers, labels = kmeans2(
            values,
            n_clusters,
            iter=20,
            minit="++",
            missing="raise",
            seed=random_state,
        )
    except ClusterError as exc:
        raise ValueError(
            "K-means could not form the requested number of non-empty clusters."
        ) from exc
    if len(np.unique(labels)) < 2:
        raise ValueError(
            "K-means produced fewer than two non-empty clusters. "
            "Try a different feature selection or cluster count."
        )
    return centers, labels


def _assign_to_centers(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return cdist(values, centers, metric="sqeuclidean").argmin(axis=1)


def _metric_sample(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    max_rows: int = _MAX_DIAGNOSTIC_ROWS,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    valid_positions = np.flatnonzero(labels != -1)
    valid_labels = labels[valid_positions]
    clusters = np.unique(valid_labels)
    if len(clusters) < 2 or len(clusters) >= len(valid_positions):
        return np.empty((0, values.shape[1])), np.array([], dtype=int)
    if len(clusters) > max_rows:
        return np.empty((0, values.shape[1])), np.array([], dtype=int)
    if len(valid_positions) <= max_rows:
        return values[valid_positions], valid_labels

    rng = np.random.default_rng(random_state)
    selected = []
    for cluster in clusters:
        cluster_positions = valid_positions[valid_labels == cluster]
        selected.append(int(rng.choice(cluster_positions)))
    selected = list(dict.fromkeys(selected))
    available = np.setdiff1d(valid_positions, np.asarray(selected, dtype=int))
    remaining = max_rows - len(selected)
    if remaining:
        selected.extend(
            rng.choice(available, size=min(remaining, len(available)), replace=False).tolist()
        )
    selected = np.asarray(selected, dtype=int)
    return values[selected], labels[selected]


def _validation_metrics(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    random_state: int = 42,
) -> dict[str, float | int | None]:
    metric_values, metric_labels = _metric_sample(
        values,
        labels,
        random_state=random_state,
    )
    if len(metric_labels) == 0:
        return {
            "Silhouette": None,
            "Davies-Bouldin": None,
            "Calinski-Harabasz": None,
            "Validation rows": 0,
        }
    unique_labels = np.unique(metric_labels)
    return {
        "Silhouette": float(silhouette_score(metric_values, metric_labels)),
        "Davies-Bouldin": float(
            davies_bouldin_score(metric_values, metric_labels)
        ),
        "Calinski-Harabasz": float(
            calinski_harabasz_score(metric_values, metric_labels)
        ),
        "Validation rows": len(metric_labels),
    }


def _cluster_profile(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    labels: np.ndarray,
) -> pd.DataFrame:
    rows = []
    values = dataframe.loc[:, list(features)]
    for cluster in np.unique(labels):
        subset = values.iloc[np.flatnonzero(labels == cluster)]
        row = {"Cluster assignment": int(cluster)}
        for column in features:
            series = subset[column]
            if pd.api.types.is_numeric_dtype(series):
                row[column] = float(pd.to_numeric(series, errors="coerce").mean())
            else:
                modes = series.dropna().astype(str).mode()
                row[column] = modes.iloc[0] if not modes.empty else "(missing)"
        rows.append(row)
    return pd.DataFrame(rows)


def _cluster_outputs(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    labels: np.ndarray,
    identifier_column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assignments = dataframe.loc[:, list(features)].copy()
    assignments.insert(0, SOURCE_ROW_ID, _source_row_ids(dataframe))
    if identifier_column is not None:
        if identifier_column not in dataframe.columns:
            raise ValueError(f"Unknown source identifier column: {identifier_column}")
        assignments.insert(
            1,
            SOURCE_IDENTIFIER,
            dataframe[identifier_column].astype("string").fillna("").to_numpy(),
        )
    assignments["Cluster assignment"] = labels
    summary = (
        pd.DataFrame({"Cluster assignment": labels})
        .groupby("Cluster assignment", as_index=False)
        .size()
        .rename(columns={"size": "Rows"})
    )
    summary["Share"] = summary["Rows"] / len(dataframe)
    profile = _cluster_profile(dataframe, features, labels)
    return assignments, summary, profile


def analyze_clusters(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    *,
    algorithm: str = "K-means",
    n_clusters: int = 3,
    eps: float = 0.5,
    min_samples: int = 5,
    numeric_imputation: str = "median",
    numeric_constant: float = 0.0,
    categorical_imputation: str = "most_frequent",
    categorical_constant: str = "(missing)",
    scale_numeric: bool = True,
    identifier_column: str | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    if len(dataframe) < 3:
        raise ValueError("Clustering requires at least three rows.")
    if algorithm not in {"K-means", "DBSCAN", "Agglomerative"}:
        raise ValueError("Choose K-means, DBSCAN, or Agglomerative clustering.")
    transformed, preprocessing = _prepare_features(
        dataframe,
        features,
        numeric_imputation=numeric_imputation,
        numeric_constant=numeric_constant,
        categorical_imputation=categorical_imputation,
        categorical_constant=categorical_constant,
        scale_numeric=scale_numeric,
    )
    values = transformed.to_numpy(dtype=float)
    if len(np.unique(values, axis=0)) < 2:
        raise ValueError("Selected features have no variation for clustering.")

    elbow_curve = pd.DataFrame()
    stability_score = None
    if algorithm == "K-means":
        max_clusters = min(10, len(dataframe) - 1)
        if not 2 <= n_clusters <= max_clusters:
            raise ValueError(
                f"Choose between 2 and {max_clusters} clusters for this dataset."
            )
        if len(values) > _MAX_DIAGNOSTIC_ROWS:
            rng = np.random.default_rng(random_state)
            diagnostic_positions = np.sort(
                rng.choice(
                    len(values),
                    size=_MAX_DIAGNOSTIC_ROWS,
                    replace=False,
                )
            )
        else:
            diagnostic_positions = np.arange(len(values))
        diagnostic_values = values[diagnostic_positions]

        curve_rows = []
        for cluster_count in range(2, max_clusters + 1):
            try:
                centers, sample_labels = _fit_kmeans(
                    diagnostic_values,
                    cluster_count,
                    random_state,
                )
            except ValueError:
                curve_rows.append(
                    {
                        "Clusters": cluster_count,
                        "Sample inertia": None,
                        "Silhouette": None,
                        "Davies-Bouldin": None,
                        "Calinski-Harabasz": None,
                    }
                )
                continue
            inertia = float(
                np.square(
                    diagnostic_values - centers[sample_labels]
                ).sum()
            )
            curve_rows.append(
                {
                    "Clusters": cluster_count,
                    "Sample inertia": inertia,
                    **_validation_metrics(
                        diagnostic_values,
                        sample_labels,
                        random_state=random_state,
                    ),
                }
            )
        elbow_curve = pd.DataFrame(curve_rows)
        selected_curve = elbow_curve.loc[
            elbow_curve["Clusters"] == n_clusters
        ]
        if selected_curve.empty or selected_curve["Sample inertia"].isna().all():
            raise ValueError(
                "The requested cluster count could not be validated. "
                "Try another cluster count or feature set."
            )

        centers, _ = _fit_kmeans(values, n_clusters, random_state)
        labels = _assign_to_centers(values, centers)
        diagnostic_labels = _assign_to_centers(diagnostic_values, centers)
        validation = _validation_metrics(
            diagnostic_values,
            diagnostic_labels,
            random_state=random_state,
        )
        inertia = float(np.square(values - centers[labels]).sum())

        stability_scores = []
        if len(diagnostic_values) >= max(10, n_clusters * 2):
            rng = np.random.default_rng(random_state + 1)
            subsample_size = max(
                n_clusters * 2,
                int(len(diagnostic_values) * 0.8),
            )
            for repeat in range(3):
                positions = rng.choice(
                    len(diagnostic_values),
                    size=min(subsample_size, len(diagnostic_values) - 1),
                    replace=False,
                )
                try:
                    repeat_centers, _ = _fit_kmeans(
                        diagnostic_values[positions],
                        n_clusters,
                        random_state + repeat + 1,
                    )
                except ValueError:
                    continue
                repeat_labels = _assign_to_centers(
                    diagnostic_values,
                    repeat_centers,
                )
                stability_scores.append(
                    float(adjusted_rand_score(diagnostic_labels, repeat_labels))
                )
        if stability_scores:
            stability_score = float(np.mean(stability_scores))
        metrics = {
            **validation,
            "Inertia": inertia,
            "Clusters": int(len(np.unique(labels))),
            "Noise points": 0,
        }
    elif algorithm == "DBSCAN":
        if len(values) > _MAX_DENSITY_ROWS:
            raise ValueError(
                f"DBSCAN is limited to {_MAX_DENSITY_ROWS:,} rows to control memory use."
            )
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("DBSCAN epsilon must be a positive finite number.")
        if not 2 <= min_samples <= len(values):
            raise ValueError("DBSCAN min_samples must be between 2 and the row count.")
        labels = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            algorithm="kd_tree",
        ).fit_predict(values)
        validation = _validation_metrics(
            values,
            labels,
            random_state=random_state,
        )
        metrics = {
            **validation,
            "Inertia": None,
            "Clusters": int(len(set(labels) - {-1})),
            "Noise points": int(np.count_nonzero(labels == -1)),
        }
    else:
        if len(values) > _MAX_HIERARCHICAL_ROWS:
            raise ValueError(
                "Agglomerative clustering is limited to "
                f"{_MAX_HIERARCHICAL_ROWS:,} rows because it requires quadratic memory."
            )
        if not 2 <= n_clusters < len(values):
            raise ValueError(
                "Choose at least 2 clusters and fewer clusters than input rows."
            )
        labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(values)
        validation = _validation_metrics(
            values,
            labels,
            random_state=random_state,
        )
        metrics = {
            **validation,
            "Inertia": None,
            "Clusters": int(len(np.unique(labels))),
            "Noise points": 0,
        }

    assignments, summary, profile = _cluster_outputs(
        dataframe,
        features,
        labels,
        identifier_column,
    )
    return {
        "assignments": assignments,
        "summary": summary,
        "profile": profile,
        "metrics": metrics,
        "elbow_curve": elbow_curve,
        "stability_score": stability_score,
        "preprocessing": preprocessing,
        "preprocessed_preview": transformed.head(10),
        "algorithm": algorithm,
    }


def detect_anomalies(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    *,
    algorithm: str = "Isolation Forest",
    contamination: float = 0.05,
    n_neighbors: int = 20,
    numeric_imputation: str = "median",
    numeric_constant: float = 0.0,
    categorical_imputation: str = "most_frequent",
    categorical_constant: str = "(missing)",
    scale_numeric: bool = True,
    identifier_column: str | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int, dict[str, object]]:
    if len(dataframe) < 3:
        raise ValueError("Anomaly detection requires at least three rows.")
    if algorithm not in {"Isolation Forest", "Local Outlier Factor"}:
        raise ValueError("Choose Isolation Forest or Local Outlier Factor.")
    if not 0 < contamination <= 0.5:
        raise ValueError("Expected anomaly share must be greater than 0 and no more than 0.5.")

    transformed, preprocessing = _prepare_features(
        dataframe,
        features,
        numeric_imputation=numeric_imputation,
        numeric_constant=numeric_constant,
        categorical_imputation=categorical_imputation,
        categorical_constant=categorical_constant,
        scale_numeric=scale_numeric,
    )
    values = transformed.to_numpy(dtype=float)
    if algorithm == "Isolation Forest":
        detector = IsolationForest(
            contamination=contamination,
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        )
        labels = detector.fit_predict(values)
        scores = -detector.score_samples(values)
    else:
        if not 2 <= n_neighbors < len(values):
            raise ValueError("LOF neighbors must be between 2 and one fewer than the row count.")
        detector = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            n_jobs=-1,
        )
        labels = detector.fit_predict(values)
        scores = -detector.negative_outlier_factor_

    results = dataframe.loc[:, list(features)].copy()
    results.insert(0, SOURCE_ROW_ID, _source_row_ids(dataframe))
    if identifier_column is not None:
        if identifier_column not in dataframe.columns:
            raise ValueError(f"Unknown source identifier column: {identifier_column}")
        results.insert(
            1,
            SOURCE_IDENTIFIER,
            dataframe[identifier_column].astype("string").fillna("").to_numpy(),
        )
    results["Anomaly flag"] = labels == -1
    results["Anomaly score"] = scores
    results["Anomaly percentile"] = results["Anomaly score"].rank(pct=True)
    results = results.sort_values("Anomaly score", ascending=False)
    return results, int(np.count_nonzero(labels == -1)), preprocessing


def cluster_numeric_data(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    n_clusters: int,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    result = analyze_clusters(
        dataframe,
        features,
        algorithm="K-means",
        n_clusters=n_clusters,
        random_state=random_state,
    )
    score = result["metrics"]["Silhouette"]
    if score is None:
        raise ValueError("Could not calculate the silhouette score.")
    return (
        result["assignments"],
        result["summary"],
        result["profile"],
        float(score),
    )


def detect_numeric_anomalies(
    dataframe: pd.DataFrame,
    features: Sequence[str],
    contamination: float = 0.05,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int]:
    results, anomaly_count, _ = detect_anomalies(
        dataframe,
        features,
        contamination=contamination,
        random_state=random_state,
    )
    return results, anomaly_count

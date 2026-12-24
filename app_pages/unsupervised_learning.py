import re

import numpy as np
import pandas as pd
import streamlit as st

from unsupervised_utils import analyze_clusters, detect_anomalies


def _safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return safe or "dataset"


def _format_metric(value) -> str:
    return f"{value:.3f}" if isinstance(value, (float, int, np.number)) else "—"


def _preprocessing_controls(dataset_name: str) -> dict[str, object]:
    with st.expander("Review feature preprocessing", expanded=False):
        numeric_imputation = st.selectbox(
            "Numeric missing-value strategy",
            ["median", "mean", "constant"],
            key=f"unsupervised_numeric_imputation_{dataset_name}",
        )
        numeric_constant = 0.0
        if numeric_imputation == "constant":
            numeric_constant = st.number_input(
                "Numeric fill value",
                value=0.0,
                key=f"unsupervised_numeric_constant_{dataset_name}",
            )
        categorical_imputation = st.selectbox(
            "Categorical missing-value strategy",
            ["most_frequent", "constant"],
            format_func=lambda value: (
                "Most frequent" if value == "most_frequent" else "Custom value"
            ),
            key=f"unsupervised_categorical_imputation_{dataset_name}",
        )
        categorical_constant = "(missing)"
        if categorical_imputation == "constant":
            categorical_constant = st.text_input(
                "Categorical fill value",
                value="(missing)",
                key=f"unsupervised_categorical_constant_{dataset_name}",
            )
        scale_numeric = st.checkbox(
            "Standardize numeric features",
            value=True,
            key=f"unsupervised_scale_numeric_{dataset_name}",
            help="Recommended for distance-based clustering and Local Outlier Factor.",
        )
        st.caption(
            "Categorical features are one-hot encoded. Levels beyond the 20 most "
            "frequent are grouped as Other. Numeric and categorical settings apply "
            "before fitting the selected method."
        )
    return {
        "numeric_imputation": numeric_imputation,
        "numeric_constant": numeric_constant,
        "categorical_imputation": categorical_imputation,
        "categorical_constant": categorical_constant,
        "scale_numeric": scale_numeric,
    }


def _feature_candidates(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str] | None,
) -> tuple[list[str], list[str], list[str]]:
    numeric = [
        column
        for column in numeric_columns
        if column in dataframe.columns
        and pd.api.types.is_numeric_dtype(dataframe[column])
        and not pd.api.types.is_bool_dtype(dataframe[column])
    ]
    if categorical_columns is None:
        categorical_source = dataframe.columns
    else:
        categorical_source = categorical_columns

    categorical = []
    high_cardinality = []
    for column in categorical_source:
        if column not in dataframe.columns or column in numeric:
            continue
        if pd.api.types.is_numeric_dtype(dataframe[column]) or pd.api.types.is_datetime64_any_dtype(
            dataframe[column]
        ):
            continue
        unique_count = dataframe[column].nunique(dropna=True)
        if unique_count > 100:
            high_cardinality.append(column)
        else:
            categorical.append(column)
    return numeric, categorical, high_cardinality


def _render_clustering(
    dataframe: pd.DataFrame,
    features: list[str],
    dataset_name: str,
    identifier_column: str | None,
    preprocessing: dict[str, object],
) -> None:
    algorithm = st.selectbox(
        "Clustering algorithm",
        ["K-means", "DBSCAN", "Agglomerative"],
        key=f"cluster_algorithm_{dataset_name}",
    )
    max_clusters = min(10, len(dataframe) - 1)
    n_clusters = min(3, max_clusters)
    eps = 0.5
    min_samples = 5

    if algorithm in {"K-means", "Agglomerative"}:
        n_clusters = st.slider(
            "Number of clusters",
            min_value=2,
            max_value=max_clusters,
            value=min(3, max_clusters),
            key=f"cluster_count_{dataset_name}",
        )
    if algorithm == "DBSCAN":
        density_col, samples_col = st.columns(2)
        with density_col:
            eps = st.slider(
                "DBSCAN epsilon",
                min_value=0.05,
                max_value=3.0,
                value=0.5,
                step=0.05,
                key=f"dbscan_eps_{dataset_name}",
                help="Neighborhood radius in the preprocessed feature space.",
            )
        with samples_col:
            min_samples = st.number_input(
                "DBSCAN minimum neighborhood size",
                min_value=2,
                max_value=len(dataframe),
                value=min(5, len(dataframe)),
                key=f"dbscan_min_samples_{dataset_name}",
            )

    if algorithm == "K-means":
        st.caption(
            "The elbow and validation curves use a reproducible sample of up to "
            "5,000 rows. Final assignments are generated for every row."
        )
    elif algorithm == "DBSCAN":
        st.caption(
            "DBSCAN can label records as noise (-1). Its memory use can grow "
            "quadratically; this workflow limits it to 20,000 rows."
        )
    else:
        st.caption(
            "Agglomerative clustering builds a hierarchy and uses quadratic memory; "
            "this workflow limits it to 10,000 rows."
        )

    if st.button(
        "Run clustering",
        key=f"run_clustering_{dataset_name}",
        type="primary",
    ):
        try:
            with st.spinner("Preparing features and fitting clusters..."):
                result = analyze_clusters(
                    dataframe,
                    features,
                    algorithm=algorithm,
                    n_clusters=n_clusters,
                    eps=eps,
                    min_samples=int(min_samples),
                    identifier_column=identifier_column,
                    **preprocessing,
                )
        except ValueError as exc:
            st.error(str(exc))
            return

        st.subheader("Cluster validation")
        metrics = result["metrics"]
        metric_names = [
            "Clusters",
            "Silhouette",
            "Davies-Bouldin",
            "Calinski-Harabasz",
        ]
        metric_columns = st.columns(len(metric_names))
        for column, metric_name in zip(metric_columns, metric_names):
            column.metric(metric_name, _format_metric(metrics.get(metric_name)))
        if metrics["Noise points"]:
            st.metric("Noise points", f"{metrics['Noise points']:,}")
        if algorithm == "K-means":
            stability = result["stability_score"]
            st.metric(
                "Subsample stability (ARI)",
                _format_metric(stability),
                help="Mean adjusted Rand index from three 80% subsample refits; 1 is identical.",
            )
            elbow_curve = result["elbow_curve"]
            st.subheader("Elbow curve")
            st.line_chart(
                elbow_curve.set_index("Clusters")[["Sample inertia"]]
            )
            st.subheader("Validation by cluster count")
            st.line_chart(
                elbow_curve.set_index("Clusters")[
                    ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]
                ]
            )
            st.dataframe(elbow_curve, hide_index=True)
            st.caption(
                "Use the elbow and validation metrics as diagnostics, not automatic "
                "proof of the correct cluster count. Lower Davies–Bouldin and higher "
                "silhouette/Calinski–Harabasz are generally preferred."
            )
        st.subheader("Cluster sizes")
        st.dataframe(result["summary"], hide_index=True)
        if algorithm == "DBSCAN":
            st.caption("Cluster assignment -1 denotes noise rather than a cluster.")
        if len(features) >= 2:
            st.scatter_chart(
                result["assignments"],
                x=features[0],
                y=features[1],
                color="Cluster assignment",
            )
        else:
            st.bar_chart(
                result["profile"],
                x="Cluster assignment",
                y=features[0],
            )
        st.subheader("Cluster profiles")
        st.dataframe(result["profile"], hide_index=True)
        st.caption(
            "Showing up to 1,000 assigned rows. Source row ID uses the input "
            "DataFrame index; choose a business identifier above for durable joins."
        )
        st.dataframe(result["assignments"].head(1_000), hide_index=True)
        st.download_button(
            "Download all cluster assignments (.csv)",
            data=result["assignments"].to_csv(index=False).encode("utf-8"),
            file_name=f"{_safe_filename(dataset_name)}_cluster_assignments.csv",
            mime="text/csv",
            key=f"download_clusters_{dataset_name}",
        )
        with st.expander("Preprocessing actually applied"):
            st.json(result["preprocessing"])
            st.dataframe(result["preprocessed_preview"], hide_index=True)


def _render_anomaly_detection(
    dataframe: pd.DataFrame,
    features: list[str],
    dataset_name: str,
    identifier_column: str | None,
    preprocessing: dict[str, object],
) -> None:
    algorithm = st.selectbox(
        "Anomaly detector",
        ["Isolation Forest", "Local Outlier Factor"],
        key=f"anomaly_algorithm_{dataset_name}",
    )
    contamination = st.slider(
        "Expected anomaly share",
        min_value=0.01,
        max_value=0.25,
        value=0.05,
        step=0.01,
        key=f"anomaly_contamination_{dataset_name}",
        help="This sets the detector's flagging threshold; it is not an estimated probability.",
    )
    n_neighbors = min(20, len(dataframe) - 1)
    if algorithm == "Local Outlier Factor":
        n_neighbors = st.slider(
            "Local Outlier Factor neighbors",
            min_value=2,
            max_value=len(dataframe) - 1,
            value=max(2, n_neighbors),
            key=f"lof_neighbors_{dataset_name}",
        )
        st.caption(
            "LOF compares local density with neighboring records. Standardizing "
            "numeric features is recommended."
        )
    else:
        st.caption(
            "Isolation Forest isolates records using random partitions. Scores and "
            "percentiles rank unusual records; they are not probabilities."
        )

    if st.button(
        "Detect anomalies",
        key=f"detect_anomalies_{dataset_name}",
        type="primary",
    ):
        try:
            with st.spinner("Preparing features and scoring records..."):
                results, anomaly_count, applied_preprocessing = detect_anomalies(
                    dataframe,
                    features,
                    algorithm=algorithm,
                    contamination=contamination,
                    n_neighbors=n_neighbors,
                    identifier_column=identifier_column,
                    **preprocessing,
                )
        except ValueError as exc:
            st.error(str(exc))
            return

        flagged = results.loc[results["Anomaly flag"]]
        st.metric(
            "Flagged records",
            f"{anomaly_count:,}",
            delta=f"{anomaly_count / len(dataframe):.1%} of rows",
        )
        st.caption(
            "Showing up to 100 flagged rows, sorted by relative anomaly score. "
            "The full output includes scores and flags for every row."
        )
        st.dataframe(flagged.head(100), hide_index=True)
        st.download_button(
            "Download all anomaly scores (.csv)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name=f"{_safe_filename(dataset_name)}_anomaly_scores.csv",
            mime="text/csv",
            key=f"download_anomalies_{dataset_name}",
        )
        st.download_button(
            "Download flagged records only (.csv)",
            data=flagged.to_csv(index=False).encode("utf-8"),
            file_name=f"{_safe_filename(dataset_name)}_flagged_records.csv",
            mime="text/csv",
            key=f"download_flagged_{dataset_name}",
        )
        with st.expander("Preprocessing actually applied"):
            st.json(applied_preprocessing)


def render_unsupervised_learning(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    dataset_name: str,
    categorical_columns: list[str] | None = None,
) -> None:
    st.subheader("Unsupervised learning")
    st.caption(
        "Explore segments and unusual records without using the selected prediction target."
    )
    if len(dataframe) < 3:
        st.info("At least three rows are required for unsupervised analysis.")
        return

    numeric, categorical, high_cardinality = _feature_candidates(
        dataframe,
        numeric_columns,
        categorical_columns,
    )
    if high_cardinality:
        st.caption(
            "High-cardinality columns excluded from feature choices: "
            + ", ".join(high_cardinality)
        )
    feature_options = [*numeric, *categorical]
    if not feature_options:
        st.info("No eligible numeric or categorical features were detected.")
        return

    method = st.selectbox(
        "Analysis method",
        ["Clustering", "Anomaly detection"],
        key=f"unsupervised_method_{dataset_name}",
    )
    features = st.multiselect(
        "Features (numeric and categorical)",
        options=feature_options,
        default=numeric[: min(5, len(numeric))],
        key=f"unsupervised_features_{dataset_name}",
    )
    if not features:
        st.info("Select one or more features to continue.")
        return
    identifier_options = ["No additional identifier", *dataframe.columns]
    identifier_choice = st.selectbox(
        "Business identifier column (optional)",
        identifier_options,
        key=f"unsupervised_identifier_{dataset_name}",
        help="Copied to the result exports so you can join rows back to source systems.",
    )
    identifier_column = (
        None
        if identifier_choice == "No additional identifier"
        else identifier_choice
    )
    preprocessing = _preprocessing_controls(dataset_name)

    if method == "Clustering":
        _render_clustering(
            dataframe,
            features,
            dataset_name,
            identifier_column,
            preprocessing,
        )
    else:
        _render_anomaly_detection(
            dataframe,
            features,
            dataset_name,
            identifier_column,
            preprocessing,
        )

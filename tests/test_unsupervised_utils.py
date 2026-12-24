import numpy as np
import pandas as pd
import pytest

from unsupervised_utils import (
    SOURCE_ROW_ID,
    analyze_clusters,
    cluster_numeric_data,
    detect_anomalies,
    detect_numeric_anomalies,
)


def test_kmeans_finds_separated_groups_and_reports_quality():
    frame = pd.DataFrame({
        "income": [-2.0, -1.8, -2.2, 2.0, 1.8, 2.2],
        "spend": [-1.0, -1.1, -0.8, 1.0, 0.9, 1.1],
    })

    assignments, summary, profile, score = cluster_numeric_data(
        frame,
        ["income", "spend"],
        n_clusters=2,
    )

    labels = assignments["Cluster assignment"]
    assert labels.iloc[:3].nunique() == labels.iloc[3:].nunique() == 1
    assert labels.iloc[0] != labels.iloc[3]
    assert summary["Rows"].sum() == len(frame)
    assert summary["Share"].sum() == pytest.approx(1.0)
    assert list(profile.columns) == ["Cluster assignment", "income", "spend"]
    assert score > 0.8


def test_clustering_imputes_missing_values():
    frame = pd.DataFrame({
        "x": [0.0, 1.0, np.nan, 10.0, 11.0, 12.0],
        "y": [0.0, 1.0, 0.5, 10.0, 11.0, 12.0],
    })

    assignments, _, _, _ = cluster_numeric_data(frame, ["x", "y"], n_clusters=2)

    assert assignments["Cluster assignment"].notna().all()


def test_clustering_rejects_features_without_numeric_values():
    frame = pd.DataFrame({"value": [np.nan, np.nan, np.nan]})

    with pytest.raises(ValueError, match="no usable numeric values"):
        cluster_numeric_data(frame, ["value"], n_clusters=2)


def test_clustering_rejects_degenerate_groups():
    frame = pd.DataFrame({"constant": [1.0, 1.0, 1.0]})

    with pytest.raises(ValueError, match="no variation"):
        cluster_numeric_data(frame, ["constant"], n_clusters=2)


def test_isolation_forest_ranks_extreme_record_as_anomaly():
    normal = np.linspace(-1.0, 1.0, 30)
    frame = pd.DataFrame({
        "x": [*normal, 25.0],
        "y": [*(normal * 0.5), 22.0],
    })

    results, anomaly_count = detect_numeric_anomalies(
        frame,
        ["x", "y"],
        contamination=0.05,
    )

    assert anomaly_count >= 1
    assert bool(results.iloc[0]["Anomaly flag"])
    assert results.index[0] == len(frame) - 1
    assert results.iloc[0][SOURCE_ROW_ID] == str(len(frame) - 1)


def test_kmeans_reports_validation_curve_stability_and_traceable_ids():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "customer_id": [f"customer-{index}" for index in range(80)],
            "x": np.concatenate([rng.normal(-3, 0.2, 40), rng.normal(3, 0.2, 40)]),
            "y": np.concatenate([rng.normal(-2, 0.2, 40), rng.normal(2, 0.2, 40)]),
            "segment": ["left"] * 40 + ["right"] * 40,
        },
        index=np.arange(100, 180),
    )

    result = analyze_clusters(
        frame,
        ["x", "y", "segment"],
        n_clusters=2,
        identifier_column="customer_id",
    )

    assert result["elbow_curve"]["Clusters"].tolist() == list(range(2, 11))
    assert result["metrics"]["Davies-Bouldin"] is not None
    assert result["metrics"]["Calinski-Harabasz"] is not None
    assert 0 <= result["stability_score"] <= 1
    assert result["assignments"][SOURCE_ROW_ID].tolist() == [str(i) for i in range(100, 180)]
    assert result["assignments"]["Source identifier"].iloc[0] == "customer-0"
    assert "categorical__segment_left" in result["preprocessed_preview"].columns


def test_dbscan_and_agglomerative_support_mixed_features():
    frame = pd.DataFrame(
        {
            "value": [-2.0, -2.1, -1.9, 2.0, 2.1, 1.9, 20.0],
            "segment": ["A", "A", "A", "B", "B", "B", "outlier"],
        }
    )

    density_result = analyze_clusters(
        frame,
        ["value", "segment"],
        algorithm="DBSCAN",
        eps=0.5,
        min_samples=2,
        scale_numeric=False,
    )
    hierarchical_result = analyze_clusters(
        frame,
        ["value", "segment"],
        algorithm="Agglomerative",
        n_clusters=2,
    )

    assert density_result["metrics"]["Noise points"] >= 1
    assert density_result["assignments"]["Cluster assignment"].eq(-1).any()
    assert len(hierarchical_result["summary"]) == 2
    assert hierarchical_result["assignments"][SOURCE_ROW_ID].tolist() == [
        str(index) for index in range(len(frame))
    ]


def test_local_outlier_factor_returns_relative_scores_and_full_rows():
    normal = np.linspace(-1.0, 1.0, 30)
    frame = pd.DataFrame(
        {
            "x": [*normal, 25.0],
            "category": ["usual"] * 30 + ["rare"],
        },
        index=[*range(30), 99],
    )

    results, anomaly_count, preprocessing = detect_anomalies(
        frame,
        ["x", "category"],
        algorithm="Local Outlier Factor",
        contamination=0.05,
        n_neighbors=5,
    )

    assert anomaly_count >= 1
    assert bool(results.iloc[0]["Anomaly flag"])
    assert results.iloc[0][SOURCE_ROW_ID] == "99"
    assert results["Anomaly percentile"].between(0, 1).all()
    assert preprocessing["categorical_features"] == ["category"]


def test_duplicate_source_indexes_get_unique_trace_ids():
    frame = pd.DataFrame({"value": [0.0, 1.0, 10.0, 11.0]}, index=[4, 4, 8, 8])

    assignments, _, _, _ = cluster_numeric_data(frame, ["value"], n_clusters=2)

    assert assignments[SOURCE_ROW_ID].is_unique
    assert assignments[SOURCE_ROW_ID].tolist() == ["4#1", "4#2", "8#3", "8#4"]

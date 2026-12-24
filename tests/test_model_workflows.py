import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from analysis_workflow import IQRCapper, build_preprocessing_pipeline
from explainability_utils import build_individual_explanation, calculate_fairness


def test_preprocessing_pipeline_handles_missing_and_unseen_values():
    training = pd.DataFrame({
        "age": [20.0, None, 40.0, 50.0],
        "segment": ["basic", "pro", "basic", "pro"],
        "review": [
            "reliable support team",
            "fast delivery service",
            "helpful product team",
            "reliable delivery service",
        ],
    })
    pipeline = build_preprocessing_pipeline(
        ["age"],
        ["segment"],
        text_cols=["review"],
    )
    transformed = pipeline.fit_transform(training)
    unseen = pipeline.transform(
        pd.DataFrame({
            "age": [30.0],
            "segment": ["enterprise"],
            "review": ["excellent support team"],
        })
    )

    assert transformed.shape[0] == len(training)
    assert unseen.shape == (1, transformed.shape[1])
    assert np.isfinite(unseen).all()


def test_iqr_capper_limits_extreme_values():
    values = np.array([[0.0], [1.0], [2.0], [3.0], [100.0]])

    transformed = IQRCapper().fit_transform(values)

    assert transformed[-1, 0] == 6.0


def test_individual_explanation_rejects_out_of_range_row():
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    model = LinearRegression().fit(frame, [2.0, 4.0, 6.0])

    with pytest.raises(IndexError, match="outside the input data"):
        build_individual_explanation(model, frame, row_index=3)


def test_fairness_report_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        calculate_fairness([0, 1], [0], ["A", "B"])

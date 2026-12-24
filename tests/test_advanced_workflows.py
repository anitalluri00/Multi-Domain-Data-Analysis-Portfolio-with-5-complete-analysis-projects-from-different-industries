import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from causal_analysis import estimate_ipw_effect
from model_monitoring import calculate_prediction_metrics, compare_feature_drift
from reporting_utils import build_reproducibility_report
from statistical_inference import adjust_p_values, compare_two_groups
from timeseries_utils import detect_datetime_columns, seasonal_naive_forecast


def test_multiple_testing_corrections_preserve_input_order():
    p_values = np.array([0.03, 0.001, 0.2])

    holm = adjust_p_values(p_values, "Holm")
    benjamini_hochberg = adjust_p_values(p_values, "Benjamini-Hochberg")

    assert holm.tolist() == pytest.approx([0.06, 0.003, 0.2])
    assert benjamini_hochberg.tolist() == pytest.approx([0.045, 0.003, 0.2])


def test_group_comparison_reports_effect_interval_assumptions_and_adjusted_p():
    rng = np.random.default_rng(42)
    dataframe = pd.DataFrame(
        {
            "group": ["control"] * 80 + ["treated"] * 80,
            "outcome": np.concatenate(
                [rng.normal(0, 1, 80), rng.normal(1, 1, 80)]
            ),
            "skewed": np.concatenate(
                [rng.exponential(1, 80), rng.exponential(2, 80)]
            ),
        }
    )

    result = compare_two_groups(
        dataframe,
        "group",
        ["outcome", "skewed"],
        bootstrap_iterations=200,
    )

    assert result["Outcome"].tolist() == ["outcome", "skewed"]
    assert result["Test"].iloc[0] == "Welch's t-test"
    assert result["Test"].iloc[1] == "Mann–Whitney U"
    assert result.loc[0, "95% CI lower"] < result.loc[0, "Effect estimate"]
    assert result.loc[0, "Effect estimate"] < result.loc[0, "95% CI upper"]
    assert result["Adjusted p-value"].between(0, 1).all()


def test_group_comparison_rejects_more_than_two_groups():
    dataframe = pd.DataFrame(
        {"group": ["a", "a", "b", "b", "c", "c"], "value": range(6)}
    )

    with pytest.raises(ValueError, match="exactly two"):
        compare_two_groups(dataframe, "group", ["value"], bootstrap_iterations=100)


def test_seasonal_forecast_detects_dates_and_backtests_by_time():
    dates = pd.date_range("2022-01-01", periods=48, freq="MS")
    dataframe = pd.DataFrame(
        {
            "event_date": dates.astype(str),
            "value": np.tile(np.arange(12, dtype=float), 4),
        }
    )

    assert detect_datetime_columns(dataframe) == ["event_date"]
    result = seasonal_naive_forecast(
        dataframe,
        "event_date",
        "value",
        frequency="MS",
        seasonal_period=12,
        horizon=3,
    )

    assert result["forecast"]["Forecast"].tolist() == [0, 1, 2]
    assert result["metrics"]["MAE"] == pytest.approx(0)
    assert (result["forecast"]["Lower"] <= result["forecast"]["Forecast"]).all()
    assert (result["forecast"]["Forecast"] <= result["forecast"]["Upper"]).all()
    assert len(result["backtests"]) >= 2


def test_seasonal_forecast_requires_sufficient_history():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "value": range(8),
        }
    )

    with pytest.raises(ValueError, match="Not enough time periods"):
        seasonal_naive_forecast(
            dataframe,
            "date",
            "value",
            frequency="D",
            seasonal_period=7,
            horizon=2,
        )


def test_ipw_effect_adjusts_for_observed_confounding_and_reports_balance():
    rng = np.random.default_rng(7)
    size = 500
    confounder = rng.normal(size=size)
    probability = 1 / (1 + np.exp(-confounder))
    treatment = rng.binomial(1, probability)
    outcome = 3 * treatment + 2 * confounder + rng.normal(0, 0.5, size)
    dataframe = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcome,
            "confounder": confounder,
        }
    )

    result = estimate_ipw_effect(
        dataframe,
        "treatment",
        "outcome",
        0,
        1,
        ["confounder"],
        bootstrap_iterations=50,
    )

    assert result["effect"] == pytest.approx(3, abs=0.4)
    assert result["ci_low"] < result["effect"] < result["ci_high"]
    assert abs(result["balance"]["SMD after weighting"].iloc[0]) < abs(
        result["balance"]["SMD before weighting"].iloc[0]
    )
    assert any("exchangeability" in assumption for assumption in result["assumptions"])


def test_drift_and_prediction_metrics_cover_numeric_and_categorical_features():
    reference = pd.DataFrame(
        {
            "amount": np.arange(100, dtype=float),
            "segment": ["A"] * 90 + ["B"] * 10,
            "sparse": [0.0] * 100,
        }
    )
    current = pd.DataFrame(
        {
            "amount": np.arange(100, dtype=float) + 100,
            "segment": ["A"] * 20 + ["C"] * 80,
            "sparse": [0.0] * 20 + [np.nan] * 80,
        }
    )

    drift = compare_feature_drift(reference, current)
    classification = calculate_prediction_metrics(
        [0, 1, 1],
        ["0", "0", "1"],
        "Classification",
    )
    regression = calculate_prediction_metrics(
        [1.0, 2.0, 3.0],
        [1.0, 2.5, 2.0],
        "Regression",
    )

    assert set(drift["Feature"]) == {"amount", "segment", "sparse"}
    assert (drift["Status"] == "Drift detected").all()
    assert classification["Accuracy"] == pytest.approx(2 / 3)
    assert regression["MAE"] == pytest.approx(0.5)


def test_reproducibility_exports_escape_html_and_exclude_raw_data_by_default():
    dataframe = pd.DataFrame({"value": [1.0, np.nan], "label": ["<script>", "ok"]})
    html_report, package = build_reproducibility_report(
        "<dataset>",
        dataframe,
        {"inference": pd.DataFrame({"p": [0.01], "estimate": [float("nan")]})},
    )

    assert b"&lt;dataset&gt;" in html_report
    assert b"<script>" not in html_report
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        names = set(archive.namelist())
        assert "report.html" in names
        assert "dataset_profile.csv" in names
        assert "artifacts/inference.csv" in names
        assert not any(name.endswith("_data.csv") for name in names)

    _, package_with_data = build_reproducibility_report(
        "sample",
        dataframe,
        {},
        include_data=True,
    )
    with zipfile.ZipFile(io.BytesIO(package_with_data)) as archive:
        assert "sample_data.csv" in archive.namelist()


def test_additional_workflow_ui_renders_each_workflow():
    app = AppTest.from_string(
        "import pandas as pd\n"
        "from app_pages.advanced_workflows import render_additional_workflows\n"
        "def no_database():\n"
        "    raise ValueError('Database is unavailable in this UI test.')\n"
        "frame = pd.DataFrame({"
        "'date': pd.date_range('2022-01-01', periods=48, freq='MS').astype(str), "
        "'group': ['control'] * 24 + ['treated'] * 24, "
        "'outcome': list(range(24)) + list(range(24, 48)), "
        "'feature': list(range(48))})\n"
        "render_additional_workflows("
        "'sample', frame, get_private_mysql_config=no_database)"
    ).run(timeout=30)

    assert not app.exception
    choices = [
        "Time-series forecasting",
        "Causal analysis",
        "Model monitoring",
        "Reproducible report",
    ]
    for choice in choices:
        app.selectbox(key="additional_workflow_sample").select(choice).run()
        assert not app.exception

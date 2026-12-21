import pandas as pd
import io
import zipfile

from pandas.testing import assert_frame_equal

from data_loader import extract_datetime_features, read_uploaded_files, safe_upload_name
from model_utils import (
    build_html_report,
    build_pdf_report,
    build_profile,
    build_reproducibility_package,
    calculate_readiness,
)
from multi_domain_analysis_app import (
    autonomous_target_detection,
    autonomous_type_inference,
    build_preprocessing_pipeline,
)
from mlops_utils import (
    build_feature_schema,
    init_experiment_store,
    list_experiments,
    list_registered_models,
    register_model,
    save_experiment,
    validate_inference_payload,
)
from explainability_utils import (
    build_feature_interactions,
    build_individual_explanation,
    build_partial_dependence,
    calculate_fairness,
)
from usability_utils import filter_dataset, friendly_error, register_session_dataset
from data_quality_utils import (
    calculate_drift,
    preview_train_test_split,
    remove_duplicates,
    treat_outliers,
    validate_schema,
)
from advanced_modeling_utils import (
    apply_probability_threshold,
    build_conformal_interval,
    class_distribution_report,
    naive_forecast,
    split_model_data,
)


def test_safe_upload_name_removes_paths_and_spaces():
    assert safe_upload_name("../bad name.csv") == "bad_name.csv"


def test_datetime_feature_extraction():
    df = pd.DataFrame({"created_at": ["2024-01-15 10:30:00", "2024-03-20 18:45:00"]})
    result = extract_datetime_features(df, ["created_at"])

    assert "created_at_year" in result
    assert "created_at_month" in result
    assert "created_at_weekday" in result


def test_dataset_profile_and_readiness():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "target": ["yes", "no", "yes"],
        "value": [10.0, None, 30.0],
    })
    profile = build_profile(df)
    score, checks = calculate_readiness(df)

    assert len(profile) == 3
    assert "Missing %" in profile.columns
    assert 0 <= score <= 100
    assert "Missing rate" in checks


def test_autonomous_target_detection_prefers_target_keyword():
    df = pd.DataFrame({
        "customer_id": range(20),
        "target": [0, 1] * 10,
        "amount": range(20),
    })
    target = autonomous_target_detection(df, ["customer_id"])
    assert target == "target"


def test_autonomous_target_detection_handles_empty_data():
    assert autonomous_target_detection(pd.DataFrame(), []) is None


def test_autonomous_type_inference():
    df = pd.DataFrame({
        "number": [1.0, 2.0, 3.0, 4.0],
        "category": ["a", "b", "a", "b"],
        "review": ["This is a detailed customer review", "Another detailed review"] * 2,
    })
    num_cols, cat_cols, text_cols, drop_cols = autonomous_type_inference(df)
    assert "number" in num_cols
    assert "category" in cat_cols
    assert "review" in text_cols


class UploadedFile(io.BytesIO):
    def __init__(self, name, content):
        super().__init__(content)
        self.name = name


def test_html_report_contains_profile_and_leaderboard():
    profile = pd.DataFrame({"Column": ["target"], "Missing": [0]})
    leaderboard = pd.DataFrame({"Model": ["Logistic Regression"], "Score": [0.91]})
    report = build_html_report(
        "Test report",
        profile,
        leaderboard,
        {"Dataset readiness": "<p>Score: 90/100</p>"},
    )

    assert report.startswith(b"<!doctype html>")
    assert b"Test report" in report
    assert b"Logistic Regression" in report
    assert b"target" in report


def test_combined_csv_upload_preview():
    first = UploadedFile("one.csv", b"a,b\n1,x\n")
    second = UploadedFile("two.csv", b"a,b\n2,y\n")
    combined = read_uploaded_files([first, second])

    assert combined is not None
    assert list(combined.columns) == ["a", "b"]
    assert len(combined) == 2


def test_zip_upload_supports_csv_members():
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("data/train.csv", "feature,target\n1,yes\n")
    archive_buffer.seek(0)
    uploaded = UploadedFile("dataset.zip", archive_buffer.getvalue())

    combined = read_uploaded_files([uploaded])

    assert combined is not None
    assert list(combined.columns) == ["feature", "target", "__source_file"]
    assert combined.iloc[0]["target"] == "yes"


def test_feature_schema_and_inference_validation(tmp_path):
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "segment": ["basic", "pro", "enterprise"],
    })
    schema = build_feature_schema(df)

    assert validate_inference_payload({"age": 25, "segment": "pro"}, schema) == []
    errors = validate_inference_payload({"age": 100, "segment": "unknown"}, schema)
    assert any("above training maximum" in error for error in errors)
    assert any("outside" in error for error in errors)


def test_text_feature_schema_accepts_unseen_text():
    schema = build_feature_schema(
        pd.DataFrame({"review": ["great service", "fast delivery"]}),
        text_columns=["review"],
    )

    assert schema["review"] == {"type": "text"}
    assert validate_inference_payload({"review": "a new review"}, schema) == []


def test_model_data_splits_are_disjoint_and_stratified():
    features = pd.DataFrame({"value": range(100)})
    target = pd.Series([0, 1] * 50)

    train_x, train_y, calibration_x, calibration_y, test_x, test_y = split_model_data(
        features,
        target,
        classification=True,
    )

    assert set(train_x.index).isdisjoint(calibration_x.index)
    assert set(train_x.index).isdisjoint(test_x.index)
    assert set(calibration_x.index).isdisjoint(test_x.index)
    assert train_y.value_counts(normalize=True).to_dict() == target.value_counts(normalize=True).to_dict()
    assert set(calibration_y.unique()) == set(test_y.unique()) == {0, 1}


def test_tfidf_pipeline_does_not_learn_from_test_text():
    training = pd.DataFrame({
        "review": [
            "service was nice",
            "delivery was fast",
            "food tasted good",
            "staff were helpful",
        ],
    })
    test = pd.DataFrame({"review": ["zebraonly novelword"]})
    preprocessor = build_preprocessing_pipeline(
        [],
        [],
        text_cols=["review"],
    )

    preprocessor.fit(training)
    vocabulary = preprocessor.named_transformers_["text"].named_steps["tfidf"].vocabulary_

    assert "zebraonly" not in vocabulary
    assert preprocessor.transform(test).shape == (1, len(vocabulary))


def test_text_preprocessor_runs_inside_cross_validation():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline

    features = pd.DataFrame({
        "review": [
            "service was nice",
            "delivery was fast",
            "food tasted good",
            "staff were helpful",
        ] * 6,
    })
    target = [0, 1, 0, 1] * 6
    pipeline = Pipeline([
        ("preprocessor", build_preprocessing_pipeline([], [], text_cols=["review"])),
        ("model", LogisticRegression(max_iter=200)),
    ])

    scores = cross_val_score(
        pipeline,
        features,
        target,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    )

    assert len(scores) == 3
    assert all(pd.notna(scores))


def test_persistent_experiment_and_model_registry(tmp_path):
    db_path = tmp_path / "experiments.db"
    init_experiment_store(db_path)
    experiment_id = save_experiment(
        db_path,
        {
            "dataset_name": "test.csv",
            "target_column": "target",
            "task_type": "Classification",
            "folds": 5,
            "search_strategy": "Cross-validation",
            "scoring_metric": "f1_weighted",
            "leaderboard_json": '[{"Model": "Logistic Regression", "Score": 0.9}]',
            "metadata_json": '{"feature_count": 2}',
        },
    )
    from sklearn.linear_model import LogisticRegression

    pipeline = LogisticRegression()
    model_id, version = register_model(
        db_path,
        experiment_id,
        "Logistic Regression",
        pipeline,
        '{"target": "target"}',
    )

    assert experiment_id > 0
    assert model_id > 0
    assert version == 1
    assert len(list_experiments(db_path)) == 1
    assert list_registered_models(db_path)[0]["status"] == "active"


def test_explainability_helpers():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    frame = pd.DataFrame({
        "income": [20.0, 30.0, 40.0, 50.0, 60.0],
        "experience": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    target = pd.Series([25.0, 35.0, 45.0, 55.0, 65.0])
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
    pipe.fit(frame, target)

    pdp = build_partial_dependence(pipe, frame, "income")
    prediction, explanation = build_individual_explanation(pipe, frame, 0)
    interaction = build_feature_interactions(
        pipe,
        frame,
        target,
        "income",
        "experience",
    )

    assert not pdp.empty
    assert "Average response" in pdp.columns
    assert prediction == prediction
    assert "Approximate effect" in explanation.columns
    assert isinstance(interaction, float)


def test_fairness_audit_has_group_gaps():
    report = calculate_fairness(
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        ["A", "A", "B", "B"],
    )

    assert set(report["Group"]) == {"A", "B"}
    assert "Accuracy" in report.columns
    assert "Selection rate" in report.columns


def test_class_distribution_shares_sum_to_one():
    report = class_distribution_report([0, 0, 0, 1, 1, 1, 1, 1])

    assert report["Share"].sum() == 1
    assert report["Share"].tolist() == [3 / 8, 5 / 8]


def test_pdf_report_and_reproducibility_package():
    profile = pd.DataFrame({
        "Column": ["age", "target"],
        "Missing": [0, 0],
    })
    leaderboard = pd.DataFrame({
        "Model": ["Logistic Regression"],
        "CV Mean (f1_weighted)": [0.91],
    })
    processed = pd.DataFrame({"age": [20, 30], "target": [0, 1]})

    pdf = build_pdf_report(
        "Test PDF report",
        profile,
        leaderboard,
        readiness_score=95,
    )
    package = build_reproducibility_package(
        "Test package",
        processed,
        profile,
        leaderboard,
        {"target_column": "target", "fold_count": 5},
        {"dataset": "test.csv", "target": "target"},
    )

    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 100
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        names = set(archive.namelist())
        assert "processed_data.csv" in names
        assert "preprocessing_config.json" in names
        assert "experiment_metadata.json" in names
        assert "README.txt" in names


def test_dataset_filtering():
    df = pd.DataFrame({
        "name": ["Alpha", "Beta", "Gamma"],
        "value": [10, 20, 30],
    })

    filtered = filter_dataset(df, "alp", "name", max_rows=10)

    assert len(filtered) == 1
    assert filtered.iloc[0]["name"] == "Alpha"
    assert len(filter_dataset(df, "5", "All columns", max_rows=10)) >= 0


def test_session_dataset_registration():
    class SessionState(dict):
        pass

    state = SessionState()
    df = pd.DataFrame({"value": [1, 2]})
    register_session_dataset("sales.csv", df, state)

    assert "sales.csv" in state["dataset_sessions"]
    assert len(state["dataset_sessions"]["sales.csv"]) == 2


def test_friendly_error():
    message = friendly_error("File import", ValueError("invalid format"))

    assert "File import failed" in message
    assert "invalid format" in message


def test_duplicate_and_outlier_cleanup():
    df = pd.DataFrame({
        "value": [10, 10, 11, 12, 100],
        "category": ["a", "a", "b", "b", "c"],
    })

    unique = remove_duplicates(df)
    capped = treat_outliers(df, ["value"], method="cap")
    removed = treat_outliers(df, ["value"], method="remove")

    assert len(unique) == 4
    assert capped["value"].max() < 100
    assert len(removed) < len(df)


def test_schema_validation():
    df = pd.DataFrame({"age": [20, 30], "name": ["A", "B"]})

    no_issues = validate_schema(
        df,
        required_columns=["age"],
        expected_types={"age": "numeric", "name": "categorical"},
    )
    issues = validate_schema(
        df,
        required_columns=["missing"],
        expected_types={"age": "categorical"},
    )

    assert no_issues == []
    assert any("Missing required column" in issue for issue in issues)
    assert any("must be categorical" in issue for issue in issues)


def test_drift_and_split_preview():
    reference = pd.DataFrame({"value": [10, 11, 12], "group": ["A", "A", "B"]})
    current = pd.DataFrame({"value": [100, 110, 120], "group": ["C", "C", "C"]})

    drift = calculate_drift(reference, current, threshold=0.1)
    train, test = preview_train_test_split(
        pd.DataFrame({"feature": range(10), "target": [0, 1] * 5}),
        "target",
        test_size=0.2,
    )

    assert len(drift) == 2
    assert (drift["Status"] == "Drift detected").all()
    assert len(train) == 8
    assert len(test) == 2


def test_probability_threshold_and_conformal_interval():
    probabilities = [[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]]
    predictions = apply_probability_threshold(probabilities, threshold=0.5)

    low, high = build_conformal_interval(
        [10, 11, 15],
        [10, 12, 14],
        13,
        coverage=0.90,
    )

    assert predictions.tolist() == [0, 1, 0]
    assert low <= 13 <= high


def test_class_distribution_and_naive_forecast():
    report = class_distribution_report([0, 0, 0, 1])
    forecast = naive_forecast(
        pd.DataFrame({"value": [10, 12, 14, 16]}),
        "value",
        horizon=3,
    )

    assert len(report) == 2
    assert report["Count"].sum() == 4
    assert len(forecast) == 3

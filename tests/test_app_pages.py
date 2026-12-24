from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_main_app_renders_without_exceptions():
    app = AppTest.from_file(str(PROJECT_ROOT / "multi_domain_analysis_app.py"))

    app.run(timeout=30)

    assert not app.exception
    assert any("AutoML & diagnostics studio" in title.value for title in app.title)


def test_model_analysis_renders_guided_steps():
    app = AppTest.from_string(
        "import pandas as pd\n"
        "from app_pages.model_analysis import run_autonomous_eda_and_models\n"
        "from explainability_utils import build_feature_interactions, "
        "build_individual_explanation, build_partial_dependence, calculate_fairness\n"
        "def no_database():\n"
        "    raise ValueError('Database is unavailable in this UI test.')\n"
        "frame = pd.DataFrame({'sales': range(40), "
        "'visitors': range(100, 140), 'target': [0, 1] * 20})\n"
        "run_autonomous_eda_and_models(\n"
        "    'Sample dataset', frame,\n"
        "    get_private_mysql_config=no_database,\n"
        "    build_feature_interactions=build_feature_interactions,\n"
        "    build_individual_explanation=build_individual_explanation,\n"
        "    build_partial_dependence=build_partial_dependence,\n"
        "    calculate_fairness=calculate_fairness,\n"
        ")"
    ).run(timeout=30)

    assert not app.exception
    assert any("Dataset overview" in element.value for element in app.subheader)
    assert any("Model training" in element.value for element in app.subheader)


def test_import_history_page_shows_empty_state():
    app = AppTest.from_string(
        "from app_pages.import_history import render_import_history\n"
        "render_import_history([])"
    ).run()

    assert not app.exception
    assert app.subheader[0].value == "Dataset import history"
    assert app.info[0].value == "No dataset imports have been recorded."


def test_import_history_page_renders_records():
    app = AppTest.from_string(
        "from app_pages.import_history import render_import_history\n"
        "render_import_history([{'status': 'failed', 'error_message': 'bad row'}])"
    ).run()

    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["status"] == "failed"


def test_unsupervised_page_runs_clustering_and_anomaly_detection():
    app = AppTest.from_string(
        "import pandas as pd\n"
        "from app_pages.unsupervised_learning import render_unsupervised_learning\n"
        "frame = pd.DataFrame({'x': [-2, -1.8, -2.2, 2, 1.8, 2.2], "
        "'y': [-1, -1.1, -0.8, 1, 0.9, 1.1]})\n"
        "render_unsupervised_learning(frame, ['x', 'y'], 'sample')"
    ).run()

    assert not app.exception
    app.button(key="run_clustering_sample").click().run()
    assert not app.exception
    assert any(metric.label == "Silhouette" for metric in app.metric)
    assert any(
        "Source row ID" in element.value.columns
        for element in app.dataframe
        if isinstance(element.value, pd.DataFrame)
    )

    app.selectbox(key="unsupervised_method_sample").select(
        "Anomaly detection"
    ).run()
    app.button(key="detect_anomalies_sample").click().run()
    assert not app.exception
    assert any(metric.label == "Flagged records" for metric in app.metric)

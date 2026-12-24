import hashlib
import json
import logging
import re

import pandas as pd
import streamlit as st

from causal_analysis import estimate_ipw_effect
from model_monitoring import calculate_prediction_metrics, compare_feature_drift
from mysql_data import (
    MySQLStorageError,
    list_mysql_monitoring_runs,
    save_mysql_monitoring_run,
)
from reporting_utils import build_reproducibility_report
from statistical_inference import compare_two_groups
from timeseries_utils import detect_datetime_columns, seasonal_naive_forecast


logger = logging.getLogger(__name__)
MAX_MONITOR_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_MONITOR_UPLOAD_ROWS = 100_000


def _artifact_store(dataset_name):
    stores = st.session_state.setdefault("workflow_artifacts", {})
    return stores.setdefault(dataset_name, {})


def _dataset_key(prefix, dataset_name):
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", dataset_name)
    return f"{prefix}_{safe_name}"


def _dataframe_fingerprint(dataframe):
    digest = hashlib.sha256()
    digest.update("\0".join(map(str, dataframe.columns)).encode("utf-8"))
    digest.update(
        pd.util.hash_pandas_object(dataframe, index=True).values.tobytes()
    )
    return digest.hexdigest()


def _render_statistical_inference(dataset_name, dataframe):
    st.subheader("Statistical inference")
    st.caption(
        "Compare two groups across numeric outcomes. Normality checks guide "
        "Welch's t-test versus Mann–Whitney; confidence intervals use bootstrap resampling."
    )
    group_columns = [
        column
        for column in dataframe.columns
        if dataframe[column].dropna().nunique() == 2
    ]
    numeric_columns = [
        column
        for column in dataframe.select_dtypes(include="number").columns
        if column not in group_columns or dataframe[column].dropna().nunique() > 2
    ]
    if not group_columns or not numeric_columns:
        st.info("This workflow needs a two-group column and at least one numeric outcome.")
        return

    with st.form(_dataset_key("inference_form", dataset_name)):
        group_column = st.selectbox(
            "Grouping column",
            group_columns,
            key=_dataset_key("inference_group", dataset_name),
        )
        outcome_columns = st.multiselect(
            "Numeric outcomes",
            numeric_columns,
            default=numeric_columns[: min(3, len(numeric_columns))],
            key=_dataset_key("inference_outcomes", dataset_name),
        )
        correction = st.selectbox(
            "Multiple-comparison correction",
            ["Holm", "Benjamini-Hochberg"],
            key=_dataset_key("inference_correction", dataset_name),
        )
        submitted = st.form_submit_button("Run group comparisons", type="primary")

    if submitted:
        try:
            results = compare_two_groups(
                dataframe,
                group_column,
                outcome_columns,
                correction=correction,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            _artifact_store(dataset_name)["statistical_inference"] = results
            st.dataframe(results, hide_index=True)
            st.caption(
                "Welch's test does not assume equal variances. Shapiro and Levene "
                "p-values are diagnostics, not proof that assumptions hold. "
                "These group comparisons do not establish causality."
            )


def _render_time_series(dataset_name, dataframe):
    st.subheader("Time-series forecasting")
    st.caption(
        "Aggregate observations by time period, backtest a seasonal-naive baseline, "
        "and estimate forecast intervals from rolling-origin errors."
    )
    date_columns = detect_datetime_columns(dataframe)
    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    if not date_columns or not numeric_columns:
        st.info("No parseable date/time column and numeric target were detected.")
        return

    frequency_labels = {
        "Daily": "D",
        "Weekly": "W",
        "Monthly": "MS",
        "Quarterly": "QS",
    }
    with st.form(_dataset_key("forecast_form", dataset_name)):
        date_column = st.selectbox(
            "Date/time column",
            date_columns,
            key=_dataset_key("forecast_date", dataset_name),
        )
        target_column = st.selectbox(
            "Numeric target",
            numeric_columns,
            key=_dataset_key("forecast_target", dataset_name),
        )
        frequency_label = st.selectbox(
            "Aggregation frequency",
            list(frequency_labels),
            index=2,
            key=_dataset_key("forecast_frequency", dataset_name),
        )
        default_period = {
            "Daily": 7,
            "Weekly": 52,
            "Monthly": 12,
            "Quarterly": 4,
        }[frequency_label]
        seasonal_period = st.number_input(
            "Seasonal period (number of aggregated time steps)",
            min_value=1,
            max_value=365,
            value=default_period,
            key=_dataset_key("forecast_period", dataset_name),
        )
        horizon = st.number_input(
            "Forecast horizon (time steps)",
            min_value=1,
            max_value=365,
            value=6 if frequency_label in {"Monthly", "Quarterly"} else 14,
            key=_dataset_key("forecast_horizon", dataset_name),
        )
        submitted = st.form_submit_button("Backtest and forecast", type="primary")

    if submitted:
        try:
            result = seasonal_naive_forecast(
                dataframe,
                date_column,
                target_column,
                frequency=frequency_labels[frequency_label],
                seasonal_period=int(seasonal_period),
                horizon=int(horizon),
            )
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
        else:
            _artifact_store(dataset_name)["time_series_forecast"] = result
            metric_columns = st.columns(3)
            for column, (metric, value) in zip(
                metric_columns,
                result["metrics"].items(),
            ):
                column.metric(metric, f"{value:.3f}")
            history = result["history"].set_index("Date")
            forecast = result["forecast"].set_index("Date")
            chart = history.join(forecast[["Forecast", "Lower", "Upper"]], how="outer")
            st.line_chart(chart)
            st.subheader("Forecast and interval")
            st.dataframe(result["forecast"], hide_index=True)
            st.subheader("Rolling-origin backtests")
            st.dataframe(result["backtests"], hide_index=True)
            st.caption(
                f"Intervals target {result['coverage']:.0%} coverage using pooled "
                "absolute backtest errors; they are empirical, not a guarantee."
            )


def _render_causal_analysis(dataset_name, dataframe):
    st.subheader("Causal analysis")
    st.caption(
        "Estimate a binary-treatment average effect with propensity-score weighting. "
        "A causal interpretation requires the assumptions below to be plausible."
    )
    treatment_columns = [
        column
        for column in dataframe.columns
        if dataframe[column].dropna().nunique() == 2
    ]
    outcome_columns = dataframe.select_dtypes(include="number").columns.tolist()
    if not treatment_columns or not outcome_columns:
        st.info("This workflow needs a binary treatment column and a numeric outcome.")
        return

    with st.form(_dataset_key("causal_form", dataset_name)):
        treatment_column = st.selectbox(
            "Treatment column",
            treatment_columns,
            key=_dataset_key("causal_treatment", dataset_name),
        )
        treatment_values = dataframe[treatment_column].dropna().unique().tolist()
        control_value = st.selectbox(
            "Control group",
            treatment_values,
            key=_dataset_key("causal_control", dataset_name),
        )
        treated_value = st.selectbox(
            "Treatment group",
            treatment_values,
            index=1,
            key=_dataset_key("causal_treated", dataset_name),
        )
        outcome_column = st.selectbox(
            "Numeric outcome",
            outcome_columns,
            key=_dataset_key("causal_outcome", dataset_name),
        )
        candidate_covariates = [
            column
            for column in dataframe.columns
            if column not in {treatment_column, outcome_column}
        ]
        covariate_columns = st.multiselect(
            "Pre-treatment covariates",
            candidate_covariates,
            key=_dataset_key("causal_covariates", dataset_name),
            help="Select confounders measured before treatment. Do not select post-treatment variables.",
        )
        bootstrap_iterations = st.slider(
            "Bootstrap iterations",
            min_value=50,
            max_value=500,
            value=200,
            step=50,
            key=_dataset_key("causal_bootstrap", dataset_name),
        )
        submitted = st.form_submit_button("Estimate treatment effect", type="primary")

    if submitted:
        if control_value == treated_value:
            st.error("Choose different control and treatment groups.")
            return
        try:
            result = estimate_ipw_effect(
                dataframe,
                treatment_column,
                outcome_column,
                control_value,
                treated_value,
                covariate_columns,
                bootstrap_iterations=bootstrap_iterations,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            _artifact_store(dataset_name)["causal_analysis"] = result
            st.metric(
                "IPW-adjusted average treatment effect",
                f"{result['effect']:.4g}",
                help="Treated minus control, after inverse-probability weighting.",
            )
            st.caption(
                f"95% bootstrap interval: {result['ci_low']:.4g} to "
                f"{result['ci_high']:.4g} · "
                f"{result['treated_rows']:,} treated and "
                f"{result['control_rows']:,} control observations"
            )
            if result["outside_overlap_fraction"] > 0.1:
                st.warning(
                    f"{result['outside_overlap_fraction']:.1%} of propensity scores "
                    "are outside [0.05, 0.95]; limited overlap may make this estimate unstable."
                )
            st.subheader("Covariate balance")
            if result["balance"].empty:
                st.info(
                    "No covariates were selected, so this is an unadjusted group "
                    "difference rather than a confounding-adjusted estimate."
                )
            else:
                st.dataframe(result["balance"], hide_index=True)
                st.caption(
                    "Absolute standardized mean differences below 0.1 are often "
                    "used as a balance heuristic, not as a proof of exchangeability."
                )
            with st.expander("Interpretation assumptions"):
                for assumption in result["assumptions"]:
                    st.markdown(f"- {assumption}")
                st.warning(
                    "Unmeasured confounding, poor overlap, post-treatment covariates, "
                    "or interference can invalidate a causal interpretation."
                )


def _read_monitoring_upload(uploaded_file):
    if uploaded_file.size > MAX_MONITOR_UPLOAD_BYTES:
        raise ValueError("Current-batch CSV files must be 50 MB or smaller.")
    uploaded_file.seek(0)
    try:
        dataframe = pd.read_csv(
            uploaded_file,
            nrows=MAX_MONITOR_UPLOAD_ROWS + 1,
        )
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
        raise ValueError("The production batch could not be read as a CSV.") from exc
    finally:
        uploaded_file.seek(0)
    if len(dataframe) > MAX_MONITOR_UPLOAD_ROWS:
        raise ValueError(
            f"Production batch exceeds the {MAX_MONITOR_UPLOAD_ROWS:,}-row limit."
        )
    if dataframe.empty:
        raise ValueError("The production batch CSV has no data rows.")
    return dataframe


def _render_model_monitoring(
    dataset_name,
    dataframe,
    get_private_mysql_config,
    owner_id,
):
    st.subheader("Model monitoring")
    st.caption(
        "Use the selected dataset as a reference and upload a recent production batch. "
        "Only aggregate drift and optional quality metrics are saved; raw rows are not."
    )
    uploaded_file = st.file_uploader(
        "Current production batch (CSV, up to 100,000 rows)",
        type=["csv"],
        key=_dataset_key("monitor_upload", dataset_name),
    )
    if uploaded_file is None:
        st.info("Upload a current batch to compare it with the selected reference dataset.")
        current = None
    else:
        try:
            current = _read_monitoring_upload(uploaded_file)
        except ValueError as exc:
            st.error(str(exc))
            current = None

    if current is not None:
        current_fingerprint = _dataframe_fingerprint(current)
        reference_fingerprint = _dataframe_fingerprint(dataframe)
        common_columns = [
            column
            for column in dataframe.columns
            if column in current.columns
        ]
        if not common_columns:
            st.error("The reference and production batch have no shared feature columns.")
            return

        with st.form(_dataset_key("monitor_form", dataset_name)):
            actual_column = st.selectbox(
                "Actual outcome (optional)",
                ["Not available", *current.columns],
                key=_dataset_key("monitor_actual", dataset_name),
            )
            prediction_column = st.selectbox(
                "Model prediction (optional)",
                ["Not available", *current.columns],
                key=_dataset_key("monitor_prediction", dataset_name),
            )
            task_type = st.selectbox(
                "Prediction task",
                ["Classification", "Regression"],
                key=_dataset_key("monitor_task", dataset_name),
            )
            model_name = st.text_input(
                "Model name or version (optional)",
                key=_dataset_key("monitor_model_name", dataset_name),
            )
            threshold = st.slider(
                "PSI drift threshold",
                min_value=0.05,
                max_value=0.50,
                value=0.20,
                step=0.05,
                key=_dataset_key("monitor_threshold", dataset_name),
            )
            submitted = st.form_submit_button("Compare production batch", type="primary")

        if submitted:
            if (
                actual_column != "Not available"
                and prediction_column != "Not available"
                and actual_column == prediction_column
            ):
                st.error("Choose different actual-outcome and prediction columns.")
                return
            excluded = {
                column
                for column in (actual_column, prediction_column)
                if column != "Not available"
            }
            feature_columns = [
                column for column in common_columns if column not in excluded
            ]
            if not feature_columns:
                st.error("At least one shared feature must remain after exclusions.")
                return
            try:
                drift = compare_feature_drift(
                    dataframe[feature_columns],
                    current[feature_columns],
                    threshold=threshold,
                )
                performance = None
                if (
                    actual_column != "Not available"
                    and prediction_column != "Not available"
                ):
                    performance = calculate_prediction_metrics(
                        current[actual_column],
                        current[prediction_column],
                        task_type,
                    )
            except ValueError as exc:
                st.error(str(exc))
            else:
                monitor_result = {
                    "drift": drift,
                    "performance": performance,
                    "reference_rows": len(dataframe),
                    "current_rows": len(current),
                    "dataset_name": dataset_name,
                    "model_name": model_name.strip() or None,
                    "owner_id": owner_id,
                    "current_fingerprint": current_fingerprint,
                    "reference_fingerprint": reference_fingerprint,
                }
                st.session_state[_dataset_key("monitor_result", dataset_name)] = (
                    monitor_result
                )
                _artifact_store(dataset_name)["model_monitoring"] = {
                    "drift": drift,
                    "performance": performance,
                    "reference_rows": len(dataframe),
                    "current_rows": len(current),
                    "model_name": model_name.strip() or None,
                }

    result_key = _dataset_key("monitor_result", dataset_name)
    result = st.session_state.get(result_key)
    if result and current is not None and (
        result["current_fingerprint"] != current_fingerprint
        or result["reference_fingerprint"] != reference_fingerprint
    ):
        st.session_state.pop(result_key)
        result = None
    elif current is None:
        st.session_state.pop(result_key, None)
        result = None
    if result:
        st.dataframe(result["drift"], hide_index=True)
        if result["performance"] is not None:
            st.subheader("Production prediction quality")
            metrics = result["performance"]
            metric_items = [
                (name, value)
                for name, value in metrics.items()
                if name != "Task"
            ]
            metric_columns = st.columns(min(4, len(metric_items)))
            for column, (name, value) in zip(metric_columns, metric_items):
                display_value = (
                    f"{value:.4g}"
                    if isinstance(value, (float, int))
                    else value or "—"
                )
                column.metric(name, display_value)
        if owner_id is None:
            st.info(
                "Sign in to save monitoring history. The comparison remains available "
                "for this session."
            )
        if st.button(
            "Save monitoring run",
            type="primary",
            disabled=owner_id is None,
            key=_dataset_key("save_monitoring", dataset_name),
        ):
            try:
                run_id = save_mysql_monitoring_run(
                    get_private_mysql_config(),
                    {
                        "owner_id": owner_id,
                        "dataset_name": dataset_name,
                        "model_name": result["model_name"],
                        "reference_rows": result["reference_rows"],
                        "current_rows": result["current_rows"],
                        "drift_json": result["drift"].to_json(orient="records"),
                        "performance_json": (
                            json.dumps(result["performance"], allow_nan=False)
                            if result["performance"] is not None
                            else None
                        ),
                    },
                )
            except (ImportError, MySQLStorageError, ValueError):
                logger.exception("Could not save model monitoring history")
                st.error(
                    "Monitoring completed, but history could not be saved. "
                    "Check database configuration and table permissions."
                )
            else:
                st.success(f"Monitoring run {run_id} saved. No source rows were stored.")
                st.session_state.pop(_dataset_key("monitor_history", dataset_name), None)

    if st.button(
        "Load saved monitoring history",
        disabled=owner_id is None,
        key=_dataset_key("load_monitor_history", dataset_name),
    ):
        try:
            history = list_mysql_monitoring_runs(
                get_private_mysql_config(),
                owner_id,
                dataset_name=dataset_name,
            )
        except (ImportError, MySQLStorageError, ValueError):
            logger.exception("Could not load model monitoring history")
            st.error(
                "Monitoring history is unavailable. Check database configuration "
                "and table permissions."
            )
        else:
            st.session_state[_dataset_key("monitor_history", dataset_name)] = history

    history = st.session_state.get(_dataset_key("monitor_history", dataset_name), [])
    if history:
        history_rows = []
        for entry in history:
            drift_records = json.loads(entry["drift_json"])
            drift_frame = pd.DataFrame(drift_records)
            performance = (
                json.loads(entry["performance_json"])
                if entry["performance_json"]
                else {}
            )
            history_rows.append(
                {
                    "Run": entry["id"],
                    "Created": entry["created_at"],
                    "Dataset": entry["dataset_name"],
                    "Model": entry["model_name"],
                    "Reference rows": entry["reference_rows"],
                    "Current rows": entry["current_rows"],
                    "Drifted features": int(
                        (drift_frame["Status"] == "Drift detected").sum()
                    )
                    if "Status" in drift_frame
                    else 0,
                    "Task": performance.get("Task"),
                    "Accuracy": performance.get("Accuracy"),
                    "Macro F1": performance.get("Macro F1"),
                    "MAE": performance.get("MAE"),
                    "RMSE": performance.get("RMSE"),
                    "R²": performance.get("R²"),
                }
            )
        st.subheader("Saved monitoring history")
        history_frame = pd.DataFrame(history_rows)
        st.dataframe(history_frame, hide_index=True)
        drift_trend = history_frame[["Created", "Drifted features"]].copy()
        drift_trend["Created"] = pd.to_datetime(
            drift_trend["Created"],
            errors="coerce",
        )
        st.subheader("Feature-drift trend")
        st.line_chart(
            drift_trend.dropna(subset=["Created"]).set_index("Created")
        )
        metric_columns = [
            column
            for column in ("Accuracy", "Macro F1", "MAE", "RMSE", "R²")
            if history_frame[column].notna().any()
        ]
        if metric_columns:
            chart_data = history_frame[["Created", *metric_columns]].copy()
            chart_data["Created"] = pd.to_datetime(
                chart_data["Created"],
                errors="coerce",
            )
            st.subheader("Prediction-quality trend")
            st.line_chart(
                chart_data.dropna(subset=["Created"]).set_index("Created")[
                    metric_columns
                ]
            )
    elif history == [] and _dataset_key("monitor_history", dataset_name) in st.session_state:
        st.info("No monitoring runs are saved for this dataset owner yet.")


def _render_reproducible_report(dataset_name, dataframe):
    st.subheader("Reproducible report")
    st.caption(
        "Export dataset structure, analysis outputs, configuration, and runtime "
        "versions. Raw records are excluded unless you explicitly opt in."
    )
    artifacts = dict(_artifact_store(dataset_name))
    current_model_run = (
        st.session_state.get("analysis_dataset_name") == dataset_name
    )
    leaderboard = (
        st.session_state.get("leaderboard") if current_model_run else None
    )
    if isinstance(leaderboard, pd.DataFrame):
        artifacts["model_leaderboard"] = leaderboard
    configuration = (
        dict(st.session_state.get("preprocessing_config", {}))
        if current_model_run
        else {}
    )
    configuration.update(
        {
            "dataset_name": dataset_name,
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "target_column": st.session_state.get("preprocessing_config", {}).get(
                "target_column"
            ),
        }
    )
    include_data = st.checkbox(
        "Include the full dataset in the ZIP (may contain sensitive information)",
        value=False,
        key=_dataset_key("report_include_data", dataset_name),
    )
    if not artifacts:
        st.info(
            "Run one of the additional workflows or train models first; their "
            "results will appear in the export."
        )
    if st.button(
        "Build reproducibility exports",
        type="primary",
        key=_dataset_key("build_report", dataset_name),
    ):
        report_html, package = build_reproducibility_report(
            dataset_name,
            dataframe,
            artifacts,
            configuration=configuration,
            include_data=include_data,
        )
        st.session_state[_dataset_key("report_output", dataset_name)] = (
            report_html,
            package,
        )

    report_output = st.session_state.get(
        _dataset_key("report_output", dataset_name)
    )
    if report_output:
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", dataset_name).strip("_")
        st.download_button(
            "Download HTML report",
            data=report_output[0],
            file_name=f"{safe_name or 'analysis'}_report.html",
            mime="text/html",
            key=_dataset_key("download_html_report", dataset_name),
        )
        st.download_button(
            "Download reproducibility ZIP",
            data=report_output[1],
            file_name=f"{safe_name or 'analysis'}_reproducibility.zip",
            mime="application/zip",
            key=_dataset_key("download_zip_report", dataset_name),
        )


def render_additional_workflows(
    dataset_name,
    dataframe,
    *,
    get_private_mysql_config,
    owner_id=None,
):
    st.subheader("Additional analysis workflows")
    workflow = st.selectbox(
        "Choose a workflow",
        [
            "Statistical inference",
            "Time-series forecasting",
            "Causal analysis",
            "Model monitoring",
            "Reproducible report",
        ],
        key=_dataset_key("additional_workflow", dataset_name),
    )
    if workflow == "Statistical inference":
        _render_statistical_inference(dataset_name, dataframe)
    elif workflow == "Time-series forecasting":
        _render_time_series(dataset_name, dataframe)
    elif workflow == "Causal analysis":
        _render_causal_analysis(dataset_name, dataframe)
    elif workflow == "Model monitoring":
        _render_model_monitoring(
            dataset_name,
            dataframe,
            get_private_mysql_config,
            owner_id,
        )
    else:
        _render_reproducible_report(dataset_name, dataframe)

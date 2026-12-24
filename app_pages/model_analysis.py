import importlib
import io
import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, f1_score, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from advanced_modeling_utils import (
    apply_probability_threshold,
    build_conformal_interval,
    class_distribution_report,
    naive_forecast,
    split_model_data,
)
from analysis_workflow import (
    autonomous_target_detection,
    autonomous_type_inference,
    build_preprocessing_pipeline,
)
from data_loader import extract_datetime_features
from data_quality_utils import (
    calculate_drift,
    preview_train_test_split,
    remove_duplicates,
    treat_outliers,
    validate_schema,
)
from mlops_utils import build_feature_schema, validate_inference_payload
from model_utils import (
    build_html_report,
    build_pdf_report,
    build_profile,
    build_reproducibility_package,
    calculate_readiness,
    plot_confusion_matrix,
    plot_residuals,
)
from mysql_data import (
    list_mysql_experiments,
    list_mysql_registered_models,
    load_mysql_registered_model,
    register_mysql_model,
    save_mysql_experiment,
)
from usability_utils import filter_dataset, register_session_dataset
from app_pages.unsupervised_learning import render_unsupervised_learning
from app_pages.advanced_workflows import render_additional_workflows

logger = logging.getLogger(__name__)


def run_autonomous_eda_and_models(
    name,
    dataframe,
    *,
    get_private_mysql_config,
    build_feature_interactions,
    build_individual_explanation,
    build_partial_dependence,
    calculate_fairness,
    dataset_owner_id=None,
):
    st.header(name)
    st.caption(
        "Follow the analysis steps from left to right. Your selected dataset "
        "and preprocessing choices carry through each step."
    )
    df = dataframe.copy()

    if df.empty or len(df.columns) == 0:
        st.error("The selected dataset contains no tabular rows to analyze.")
        return

    register_session_dataset(name, df, st.session_state)

    st.subheader("Dataset search")
    search_col, search_text_col = st.columns([1, 2])
    with search_col:
        preview_column = st.selectbox(
            "Search column",
            ["All columns", *df.columns],
            key=f"search_column_{name}",
        )
    with search_text_col:
        preview_search = st.text_input(
            "Search values",
            key=f"dataset_search_{name}",
            placeholder="Search any value",
        )
    max_preview_rows = min(500, len(df))
    preview_rows = st.slider(
        "Preview rows",
        1,
        max_preview_rows,
        min(50, max_preview_rows),
        key=f"preview_rows_{name}",
    )
    preview_df = filter_dataset(
        df,
        preview_search,
        None if preview_column == "All columns" else preview_column,
        preview_rows,
    )
    st.caption(f"Showing {len(preview_df):,} matching rows")
    st.dataframe(preview_df, hide_index=True)

    num_cols, cat_cols, text_cols, drop_cols = autonomous_type_inference(df)
    detected_target = autonomous_target_detection(df, drop_cols)
    if detected_target is None:
        st.error("A target column could not be detected because the dataset has no columns.")
        return

    with st.expander("Configure target, features, and preprocessing", expanded=False):
        target_col = st.selectbox(
            "Target column",
            df.columns,
            index=list(df.columns).index(detected_target),
            key=f"target_{name}",
        )
        excluded_cols = st.multiselect(
            "Exclude features",
            [c for c in df.columns if c != target_col],
            default=drop_cols,
            key=f"excluded_{name}",
        )
        numeric_imputation = st.selectbox(
            "Numeric missing values",
            ["median", "mean", "constant"],
            index=0,
            key=f"num_impute_{name}",
        )
        categorical_imputation = st.text_input(
            "Categorical missing placeholder",
            value="missing",
            key=f"cat_impute_{name}",
        )
        quality_action_col, quality_outlier_col = st.columns(2)
        with quality_action_col:
            remove_duplicate_rows = st.checkbox(
                "Remove duplicate rows",
                value=False,
                key=f"remove_duplicates_{name}",
            )
        with quality_outlier_col:
            outlier_method = st.selectbox(
                "Outlier treatment",
                ["Keep", "Cap", "Remove"],
                index=0,
                key=f"outlier_method_{name}",
            )
            if outlier_method == "Remove":
                st.caption(
                    "Row removal is applied to the displayed dataset only. "
                    "Model evaluation keeps original rows to avoid filtering the full dataset before splitting."
                )
        test_size = st.slider(
            "Test split proportion",
            0.10,
            0.40,
            0.20,
            0.05,
            key=f"test_size_{name}",
        )
        high_cardinality_limit = st.number_input(
            "Maximum categorical unique values",
            min_value=2,
            max_value=1000,
            value=100,
            step=10,
            key=f"cardinality_{name}",
        )
        high_cardinality_cols = [
            c for c in cat_cols
            if c not in drop_cols and df[c].nunique(dropna=True) > high_cardinality_limit
        ]
        if high_cardinality_cols:
            st.caption(f"High-cardinality columns excluded: {', '.join(high_cardinality_cols)}")
        drop_cols = list(set(drop_cols + high_cardinality_cols))
        if numeric_imputation == "constant":
            numeric_constant = st.number_input("Numeric fill value", value=0.0)
        else:
            numeric_constant = 0.0
        date_candidates = [
            c for c in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[c])
            or ("date" in c.lower() or "time" in c.lower())
        ]
        date_cols = st.multiselect(
            "Extract date/time features",
            options=date_candidates,
            key=f"dates_{name}",
        )

    if date_cols:
        df = extract_datetime_features(df, date_cols)
        num_cols, cat_cols, text_cols, drop_cols = autonomous_type_inference(df)

    if remove_duplicate_rows:
        before_duplicate_count = len(df)
        df = remove_duplicates(df)
        st.caption(
            f"Removed {before_duplicate_count - len(df):,} duplicate rows."
        )

    modeling_df = df.copy()
    if outlier_method != "Keep":
        df = treat_outliers(
            df,
            num_cols,
            method=outlier_method.lower(),
        )

    drop_cols = list(set(drop_cols + excluded_cols))
    num_cols = [c for c in num_cols if c not in drop_cols and c != target_col]
    cat_cols = [c for c in cat_cols if c not in drop_cols and c != target_col]
    text_cols = [c for c in text_cols if c not in drop_cols and c != target_col]

    # Overview KPI Metrics
    st.subheader("Dataset overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Total Features", f"{df.shape[1]}")
    m3.metric("Missing Rate", f"{(df.isna().mean().mean() * 100):.1f}%")
    m4.metric("Target", f"{target_col}")
    st.caption(f"Working set: {df.memory_usage().sum() / (1024 * 1024):.2f} MB")

    # Exclude target from input transformations
    num_cols = [c for c in num_cols if c != target_col]
    cat_cols = [c for c in cat_cols if c != target_col]
    text_cols = [c for c in text_cols if c != target_col]

    (
        quality_tab,
        exploration_tab,
        pca_tab,
        unsupervised_tab,
        training_tab,
        prediction_tab,
        explainability_tab,
        registry_tab,
    ) = st.tabs(
        [
            "01 Quality",
            "02 Explore",
            "03 PCA",
            "04 Unsupervised",
            "05 Train",
            "06 Predict",
            "07 Explain",
            "08 Registry",
        ]
    )

    # TAB 1: Data Audit
    with quality_tab:
        st.caption("Check readiness, schema, missing values, drift, and split quality.")
        st.subheader("Data hygiene and integrity")
        score, readiness_checks = calculate_readiness(df)
        metric_col, detail_col = st.columns([1, 3])
        with metric_col:
            st.metric("Dataset readiness", f"{score}/100")
        with detail_col:
            st.write(
                " | ".join(
                    f"{check}: {status}"
                    for check, (_, status) in readiness_checks.items()
                )
            )

        st.subheader("Dataset profile")
        st.dataframe(build_profile(df), hide_index=True)

        required_column = st.text_input(
            "Schema required column",
            key=f"required_column_{name}",
            placeholder="Optional column name",
        )
        schema_issues = validate_schema(
            df,
            required_columns=[required_column] if required_column else [],
        )
        if required_column:
            if schema_issues:
                st.error("\n".join(schema_issues))
            else:
                st.success(f"Required column '{required_column}' is present.")

        st.subheader("Drift and split preview")
        drift_col, split_col = st.columns(2)
        with drift_col:
            drift_threshold = st.slider(
                "Drift alert threshold",
                0.05,
                0.50,
                0.10,
                0.05,
                key=f"drift_threshold_{name}",
            )
            if len(df) >= 20:
                midpoint = len(df) // 2
                drift = calculate_drift(
                    df.iloc[:midpoint],
                    df.iloc[midpoint:],
                    threshold=drift_threshold,
                )
                if not drift.empty:
                    st.dataframe(drift, hide_index=True)
            else:
                st.caption("At least 20 rows are needed for drift preview.")

        with split_col:
            train_preview, test_preview = preview_train_test_split(
                df,
                target_col,
                test_size=test_size,
            )
            if train_preview is not None:
                st.metric("Training preview", f"{len(train_preview):,} rows")
                st.metric("Test preview", f"{len(test_preview):,} rows")

        if is_numeric := any(df[col].nunique() > 20 for col in df.select_dtypes(include=np.number).columns):
            outlier_columns = []
            for col in df.select_dtypes(include=np.number).columns:
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0 and (((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()):
                    outlier_columns.append(col)
            st.write(f"**Potential outlier columns:** `{outlier_columns if outlier_columns else 'None'}`")

        class_imbalance = df[target_col].value_counts(normalize=True, dropna=False)
        if len(class_imbalance) <= 20:
            st.caption(
                f"Target distribution: {', '.join(f'{label}={share:.1%}' for label, share in class_imbalance.items())}"
            )
        c1, c2 = st.columns(2)
        with c1:
            duplicate_rows = df.duplicated().sum()
            st.write(f"**Duplicate Rows:** `{duplicate_rows}` ({duplicate_rows/max(len(df), 1)*100:.2f}%)")
            zero_var_cols = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].std() == 0]
            st.write(f"**Zero-Variance Attributes (Constants):** `{zero_var_cols if zero_var_cols else 'None'}`")
            st.write(f"**Suppressed ID Columns:** `{drop_cols if drop_cols else 'None'}`")

        with c2:
            st.write(f"**Identified Numeric Fields:** `{len(num_cols)}`")
            st.write(f"**Identified Categorical Fields:** `{len(cat_cols)}`")
            st.write(f"**Identified Free-Text Fields:** `{len(text_cols)}`")

        missing_summary = df.isna().mean().sort_values(ascending=False)
        missing_summary = missing_summary[missing_summary > 0]
        if not missing_summary.empty:
            st.subheader("Missing Feature Intensity (>0%)")
            st.bar_chart(missing_summary.head(20))

    # TAB 2: Distributions & Correlations
    with exploration_tab:
        st.caption("Inspect distributions, correlations, and the time-series baseline.")
        if num_cols:
            st.subheader("Correlation analysis")
            corr_cols = num_cols[:15]
            corr = df[corr_cols].corr()
            fig, ax = plt.subplots(figsize=(7, 4.5))
            cax = ax.matshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
            fig.colorbar(cax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(corr_cols)))
            ax.set_yticks(range(len(corr_cols)))
            ax.set_xticklabels(corr_cols, rotation=45, ha="left", fontsize=8)
            ax.set_yticklabels(corr_cols, fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

            col_to_plot = st.selectbox("Inspect Numeric Distribution", num_cols, index=0)
            st.line_chart(np.histogram(df[col_to_plot].dropna(), bins=40)[0])

            st.subheader("Tabular time-series forecast")
            forecast_target = st.selectbox(
                "Forecast target",
                num_cols,
                key=f"forecast_target_{name}",
            )
            forecast_horizon = st.slider(
                "Forecast horizon",
                1,
                30,
                10,
                key=f"forecast_horizon_{name}",
            )
            try:
                forecast_df = naive_forecast(
                    df,
                    forecast_target,
                    horizon=forecast_horizon,
                )
                st.line_chart(forecast_df, x="Step", y="Forecast")
                st.caption(
                    "Rolling-window baseline forecast; use a dedicated time-series model for seasonality or autoregression."
                )
            except Exception as exc:
                st.caption(f"Forecast unavailable: {exc}")
        else:
            st.info("No numerical attributes detected for correlation tracking.")

    # TAB 3: PCA
    with pca_tab:
        st.caption("Review how much variance is retained by lower-dimensional components.")
        st.subheader("Principal component analysis")
        if len(num_cols) >= 2:
            clean_pca_data = df[num_cols].dropna()
            if len(clean_pca_data) > 10000:
                clean_pca_data = clean_pca_data.sample(10000, random_state=42)

            scaled_data = StandardScaler().fit_transform(clean_pca_data)
            pca = PCA(n_components=min(10, scaled_data.shape[1]))
            pca.fit(scaled_data)
            var_curve = pd.DataFrame(
                {"Cumulative Explained Variance": np.cumsum(pca.explained_variance_ratio_)},
                index=[f"PC {i+1}" for i in range(len(pca.explained_variance_ratio_))],
            )
            st.line_chart(var_curve)
        else:
            st.info("Requires at least 2 numerical dimensions.")

    # TAB 4: AutoML Tournament with Cross-Validation
    with training_tab:
        st.caption("Compare supervised models using held-out evaluation and cross-validation.")
        st.subheader(f"Model training — target: `{target_col}`")
        tune_option = st.selectbox(
            "Search strategy",
            ["Cross-validation", "Grid tuning", "Randomized tuning"],
            index=0,
            key=f"search_strategy_{name}",
        )
        fold_count = st.slider("Cross-validation folds", 2, 10, 5)
        target_series = df[target_col].dropna()

        is_classification = (
            pd.api.types.is_string_dtype(target_series)
            or pd.api.types.is_object_dtype(target_series)
            or target_series.nunique() <= 10
        )
        st.caption(f"Task Topology: **{'Classification' if is_classification else 'Regression'}**")

        model_text_cols = text_cols[:1]
        ignored_text_cols = set(text_cols[1:])
        feature_cols = [
            c for c in modeling_df.columns
            if c not in drop_cols and c != target_col and c not in ignored_text_cols
        ]
        X = modeling_df[feature_cols].copy()
        y = modeling_df[target_col].copy()

        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]

        if is_classification:
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))
            st.session_state["target_classes"] = list(le.classes_)
        else:
            y = pd.to_numeric(y, errors="coerce")
            valid_y = ~np.isnan(y)
            X = X.loc[valid_y]
            y = y[valid_y]

        model_splits = None
        split_error = None
        try:
            model_splits = split_model_data(
                X,
                y,
                test_size=test_size,
                calibration_size=0.2,
                classification=is_classification,
            )
        except ValueError as exc:
            split_error = str(exc)
        if model_splits is not None:
            (
                X_train,
                y_train,
                X_calibration,
                y_calibration,
                X_test,
                y_test,
            ) = model_splits
            minimum_class_count = (
                int(pd.Series(y_train).value_counts().min())
                if is_classification
                else None
            )
            st.caption(
                f"Model split: {len(X_train):,} training, "
                f"{len(X_calibration):,} calibration, {len(X_test):,} test rows."
            )
        else:
            minimum_class_count = None

        preprocessor = build_preprocessing_pipeline(
            num_cols,
            cat_cols,
            text_cols=model_text_cols,
            outlier_method=outlier_method,
            numeric_imputation=numeric_imputation,
            categorical_imputation=categorical_imputation,
            numeric_constant=numeric_constant,
        )

        # Model suites
        if is_classification:
            candidate_models = {
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Decision Tree": DecisionTreeClassifier(max_depth=6),
                "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=6, n_jobs=-1),
                "Gradient Boosting": GradientBoostingClassifier(n_estimators=40, max_depth=4),
            }
            try:
                xgboost_module = importlib.import_module("xgboost")
                lightgbm_module = importlib.import_module("lightgbm")
                XGBClassifier = xgboost_module.XGBClassifier
                LGBMClassifier = lightgbm_module.LGBMClassifier
                include_boosted = st.checkbox("Include XGBoost and LightGBM", value=False)
                if include_boosted:
                    candidate_models["XGBoost"] = XGBClassifier(
                        n_estimators=60,
                        max_depth=4,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    )
                    candidate_models["LightGBM"] = LGBMClassifier(
                        n_estimators=60,
                        max_depth=4,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=-1,
                    )
            except Exception as exc:
                st.caption(f"Boosted models unavailable: {exc}")
            scoring_metric = "f1_weighted"
        else:
            candidate_models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(max_depth=6),
                "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=6, n_jobs=-1),
                "Gradient Boosting": GradientBoostingRegressor(n_estimators=40, max_depth=4),
            }
            try:
                xgboost_module = importlib.import_module("xgboost")
                lightgbm_module = importlib.import_module("lightgbm")
                XGBRegressor = xgboost_module.XGBRegressor
                LGBMRegressor = lightgbm_module.LGBMRegressor
                include_boosted = st.checkbox("Include XGBoost and LightGBM", value=False)
                if include_boosted:
                    candidate_models["XGBoost"] = XGBRegressor(
                        n_estimators=60,
                        max_depth=4,
                        random_state=42,
                        n_jobs=-1,
                    )
                    candidate_models["LightGBM"] = LGBMRegressor(
                        n_estimators=60,
                        max_depth=4,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=-1,
                    )
            except Exception as exc:
                st.caption(f"Boosted models unavailable: {exc}")
            scoring_metric = "r2"

        if is_classification:
            st.subheader("Class distribution")
            st.dataframe(class_distribution_report(y), hide_index=True)
            imbalance_weighting = st.checkbox(
                "Use balanced class weights",
                value=False,
            )
            if imbalance_weighting:
                for model_name, model in candidate_models.items():
                    if hasattr(model, "class_weight"):
                        model.set_params(class_weight="balanced")

        run_col, cancel_col = st.columns(2)
        run_tournament = run_col.button(
            "Train and compare models",
            type="primary",
        )
        cancel_tournament = cancel_col.button("Cancel")

        if cancel_tournament:
            st.session_state["cancel_tournament"] = True
            st.info("Tournament cancellation requested.")
        else:
            st.session_state["cancel_tournament"] = False

        if run_tournament:
            for key in (
                "leaderboard",
                "fitted_pipelines",
                "features_spec",
                "training_features",
                "training_target",
                "test_features",
                "test_target",
                "modeling_features",
                "modeling_target",
                "feature_schema",
                "calibration_target",
                "calibration_predictions",
                "best_parameters",
                "latest_experiment_id",
            ):
                st.session_state.pop(key, None)

        if run_tournament and split_error:
            st.error(f"Cannot create train/calibration/test partitions: {split_error}")
        elif (
            run_tournament
            and is_classification
            and minimum_class_count is not None
            and minimum_class_count < fold_count
        ):
            st.error(
                f"The least frequent class has {minimum_class_count} training rows, "
                f"but {fold_count} cross-validation folds were selected. "
                "Reduce the fold count or use a dataset with more examples per class."
            )
        elif run_tournament and len(X_train) < fold_count:
            st.error(
                f"The training partition has {len(X_train)} rows, fewer than the "
                f"{fold_count} cross-validation folds selected."
            )
        elif run_tournament:
            st.session_state["cancel_tournament"] = False
            leaderboard = []
            fitted_pipelines = {}

            progress_bar = st.progress(0)
            total_steps = len(candidate_models)

            cv = (
                StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
                if is_classification
                else KFold(n_splits=fold_count, shuffle=True, random_state=42)
            )

            for idx, (m_name, model_obj) in enumerate(candidate_models.items()):
                if st.session_state.get("cancel_tournament"):
                    st.warning("Tournament cancelled. No partial leaderboard was published.")
                    break
                pipe = Pipeline([("preprocessor", preprocessor), ("model", model_obj)])
                try:
                    if tune_option in ("Grid tuning", "Randomized tuning"):
                        model_key = "model"
                        param_grid = {}
                        if isinstance(model_obj, (RandomForestClassifier, RandomForestRegressor)):
                            param_grid = {
                                f"{model_key}__n_estimators": [30, 50, 80],
                                f"{model_key}__max_depth": [4, 6, 10, None],
                            }
                        elif isinstance(model_obj, (GradientBoostingClassifier, GradientBoostingRegressor)):
                            param_grid = {
                                f"{model_key}__n_estimators": [30, 40, 60],
                                f"{model_key}__learning_rate": [0.05, 0.1, 0.2],
                            }
                        elif isinstance(model_obj, (DecisionTreeClassifier, DecisionTreeRegressor)):
                            param_grid = {f"{model_key}__max_depth": [4, 6, 10, None]}

                        if param_grid:
                            if tune_option == "Grid tuning":
                                search = GridSearchCV(
                                    pipe,
                                    param_grid,
                                    cv=cv,
                                    scoring=scoring_metric,
                                    n_jobs=-1,
                                )
                            else:
                                search = RandomizedSearchCV(
                                    pipe,
                                    param_grid,
                                    n_iter=min(4, np.prod([len(v) for v in param_grid.values()])),
                                    cv=cv,
                                    scoring=scoring_metric,
                                    random_state=42,
                                    n_jobs=-1,
                                )
                            search.fit(X_train, y_train)
                            pipe = search.best_estimator_
                            best_index = search.best_index_
                            scores = np.asarray([
                                search.cv_results_[f"split{fold}_test_score"][best_index]
                                for fold in range(cv.get_n_splits())
                            ])
                            st.session_state.setdefault("best_parameters", {})[m_name] = search.best_params_
                        else:
                            scores = cross_val_score(
                                pipe,
                                X_train,
                                y_train,
                                cv=cv,
                                scoring=scoring_metric,
                                n_jobs=-1,
                            )
                            pipe.fit(X_train, y_train)
                    else:
                        scores = cross_val_score(
                            pipe,
                            X_train,
                            y_train,
                            cv=cv,
                            scoring=scoring_metric,
                            n_jobs=-1,
                        )
                        pipe.fit(X_train, y_train)
                    fitted_pipelines[m_name] = pipe
                    test_predictions = pipe.predict(X_test)
                    test_score = (
                        f1_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0,
                        )
                        if is_classification
                        else r2_score(y_test, test_predictions)
                    )

                    leaderboard.append(
                        {
                            "Model": m_name,
                            f"CV Mean ({scoring_metric})": round(float(np.mean(scores)), 4),
                            "Score Variance (Std)": round(float(np.std(scores)), 4),
                            f"Test ({scoring_metric})": round(float(test_score), 4),
                        }
                    )
                except Exception as e:
                    leaderboard.append(
                        {
                            "Model": m_name,
                            f"CV Mean ({scoring_metric})": -999,
                            "Score Variance (Std)": 0,
                            "Error": str(e),
                        }
                    )

                progress_bar.progress((idx + 1) / total_steps)

            lb_df = pd.DataFrame(leaderboard)
            if fitted_pipelines:
                successful_rows = lb_df[lb_df["Model"].isin(fitted_pipelines)]
                failed_rows = lb_df[~lb_df["Model"].isin(fitted_pipelines)]
                lb_df = pd.concat(
                    [
                        successful_rows.sort_values(
                            by=f"CV Mean ({scoring_metric})",
                            ascending=False,
                        ),
                        failed_rows,
                    ],
                    ignore_index=True,
                )
            else:
                lb_df = lb_df.sort_values(
                    by=f"CV Mean ({scoring_metric})",
                    ascending=False,
                )
            st.session_state["leaderboard"] = lb_df
            st.session_state["fitted_pipelines"] = fitted_pipelines
            st.session_state["features_spec"] = X_train.iloc[0:1]
            st.session_state["training_features"] = X_train
            st.session_state["training_target"] = y_train
            st.session_state["test_features"] = X_test
            st.session_state["test_target"] = y_test
            st.session_state["modeling_features"] = X
            st.session_state["modeling_target"] = y
            st.session_state["analysis_dataset_name"] = name
            st.session_state["feature_schema"] = build_feature_schema(
                X_train,
                text_columns=model_text_cols,
            )
            best_model_name = next(
                (name for name in lb_df["Model"] if name in fitted_pipelines),
                None,
            )
            if best_model_name is not None:
                calibration_pipeline = fitted_pipelines[best_model_name]
                st.session_state["calibration_target"] = y_calibration
                st.session_state["calibration_predictions"] = (
                    calibration_pipeline.predict(X_calibration)
                )
            st.session_state["task_type"] = "Classification" if is_classification else "Regression"
            st.session_state["preprocessing_config"] = {
                "target_column": target_col,
                "excluded_features": excluded_cols,
                "numeric_imputation": numeric_imputation,
                "numeric_constant": numeric_constant,
                "categorical_imputation": categorical_imputation,
                "high_cardinality_limit": high_cardinality_limit,
                "date_features": date_cols,
                "numeric_features": num_cols,
                "categorical_features": cat_cols,
                "text_features": model_text_cols,
                "fold_count": fold_count,
                "search_strategy": tune_option,
                "scoring_metric": scoring_metric,
                "test_size": test_size,
                "calibration_size": 0.2,
                "random_state": 42,
            }

            experiment_metadata = {
                "target": target_col,
                "feature_count": int(X.shape[1]),
                "row_count": int(X_train.shape[0]),
                "calibration_rows": int(X_calibration.shape[0]),
                "test_rows": int(X_test.shape[0]),
                "best_parameters": st.session_state.get("best_parameters", {}),
            }
            try:
                experiment_id = save_mysql_experiment(
                    get_private_mysql_config(),
                    {
                        "dataset_name": name,
                        "target_column": target_col,
                        "task_type": st.session_state["task_type"],
                        "folds": fold_count,
                        "search_strategy": tune_option,
                        "scoring_metric": scoring_metric,
                        "leaderboard_json": lb_df.to_json(orient="records"),
                        "metadata_json": json.dumps(experiment_metadata),
                    },
                )
            except (ImportError, RuntimeError, ValueError):
                logger.exception("Could not save experiment history to MySQL")
                st.session_state.pop("latest_experiment_id", None)
                st.error("The analysis completed, but its experiment history could not be saved.")
            else:
                st.session_state["latest_experiment_id"] = experiment_id

        if (
            "leaderboard" in st.session_state
            and st.session_state.get("fitted_pipelines")
        ):
            st.subheader("Model comparison")
            st.dataframe(st.session_state["leaderboard"])

            best_model_name = st.session_state["leaderboard"].iloc[0]["Model"]
            st.success(f"🏆 Top Candidate: **{best_model_name}**")

            # Serialization export
            best_pipe = st.session_state["fitted_pipelines"][best_model_name]
            buffer = io.BytesIO()
            joblib.dump(best_pipe, buffer)
            st.download_button(
                label=f"💾 Download Optimized {best_model_name} (.joblib)",
                data=buffer.getvalue(),
                file_name=f"{best_model_name.replace(' ', '_').lower()}_pipeline.joblib",
                mime="application/octet-stream",
            )

            if st.button(
                "Register best model",
                disabled="latest_experiment_id" not in st.session_state,
            ):
                try:
                    model_id, model_version = register_mysql_model(
                        get_private_mysql_config(),
                        st.session_state["latest_experiment_id"],
                        best_model_name,
                        best_pipe,
                        json.dumps({
                            "dataset": name,
                            "target": target_col,
                            "task": st.session_state["task_type"],
                            "metric": scoring_metric,
                            "folds": fold_count,
                            "feature_schema": st.session_state["feature_schema"],
                        }),
                    )
                except (ImportError, RuntimeError, ValueError):
                    logger.exception("Could not register model in MySQL")
                    st.error("The model could not be registered in MySQL.")
                else:
                    st.success(
                        f"Registered {best_model_name} as version {model_version} "
                        f"(ID {model_id})."
                    )
        elif "leaderboard" in st.session_state:
            st.warning("No candidate model trained successfully. Review the errors in the tournament results.")

    # TAB 5: Dynamic Inference Engine
    with prediction_tab:
        st.caption("Use a fitted model to make predictions on new feature values.")
        st.subheader("Prediction")
        if not st.session_state.get("fitted_pipelines"):
            st.info("Complete step 05 Train before using interactive prediction.")
        else:
            best_model_name = st.session_state["leaderboard"].iloc[0]["Model"]
            pipe = st.session_state["fitted_pipelines"][best_model_name]
            feature_sample = st.session_state["features_spec"]

            with st.form("inference_form"):
                st.write("Provide custom inputs to test production predictions:")
                input_payload = {}
                col_inputs = st.columns(3)

                for idx, col_name in enumerate(feature_sample.columns):
                    with col_inputs[idx % 3]:
                        val = feature_sample[col_name].iloc[0]
                        if pd.api.types.is_numeric_dtype(feature_sample[col_name]):
                            input_payload[col_name] = st.number_input(
                                f"{col_name}", value=float(val) if pd.notna(val) else 0.0
                            )
                        else:
                            input_payload[col_name] = st.text_input(
                                f"{col_name}", value=str(val) if pd.notna(val) else ""
                            )

                submitted = st.form_submit_button("Predict")
                if submitted:
                    infer_df = pd.DataFrame([input_payload])
                    schema_errors = validate_inference_payload(
                        input_payload,
                        st.session_state["feature_schema"],
                    )
                    if schema_errors:
                        st.error("Inference payload rejected:\n- " + "\n- ".join(schema_errors))
                        st.stop()
                    prediction = pipe.predict(infer_df)[0]

                    if is_classification and "target_classes" in st.session_state:
                        class_label = st.session_state["target_classes"][int(prediction)]
                        st.success(f"**Predicted Outcome:** `{class_label}` (Class ID: {prediction})")
                        if hasattr(pipe, "predict_proba"):
                            probabilities = pipe.predict_proba(infer_df)[0]
                            threshold = st.slider(
                                "Positive-class threshold",
                                0.05,
                                0.95,
                                0.50,
                                0.05,
                                key=f"inference_threshold_{name}",
                            )
                            threshold_prediction = apply_probability_threshold(
                                pipe.predict_proba(infer_df),
                                threshold=threshold,
                            )[0]
                            probabilities = pipe.predict_proba(infer_df)[0]
                            probability_table = pd.DataFrame({
                                "Class": st.session_state["target_classes"],
                                "Probability": probabilities,
                            }).sort_values("Probability", ascending=False)
                            st.dataframe(probability_table, hide_index=True)
                            st.caption(
                                f"Threshold-adjusted class ID: `{threshold_prediction}`"
                            )
                    else:
                        st.success(f"**Predicted Continuous Value:** `{prediction:.4f}`")
                        if (
                            "calibration_target" in st.session_state
                            and "calibration_predictions" in st.session_state
                        ):
                            calibration_target = np.asarray(
                                st.session_state["calibration_target"]
                            )
                            calibration_predictions = np.asarray(
                                st.session_state["calibration_predictions"]
                            )
                            residual_std = float(np.std(
                                calibration_target - calibration_predictions
                            ))
                            conformal_low, conformal_high = build_conformal_interval(
                                calibration_target,
                                calibration_predictions,
                                prediction,
                                coverage=0.90,
                            )
                            st.caption(
                                f"Approximate 95% interval: "
                                f"`{prediction - 1.96 * residual_std:.4f}` to "
                                f"`{prediction + 1.96 * residual_std:.4f}`"
                            )
                            st.caption(
                                f"Conformal 90% interval: "
                                f"`{conformal_low:.4f}` to `{conformal_high:.4f}`"
                            )


    with explainability_tab:
        st.caption("Review model behavior, fairness diagnostics, and exportable reports.")
        st.subheader("Explainability and export")
        if not st.session_state.get("fitted_pipelines"):
            st.info("Run the tournament before generating explainability or reports.")
        else:
            best_model_name = st.session_state["leaderboard"].iloc[0]["Model"]
            best_pipe = st.session_state["fitted_pipelines"][best_model_name]
            X_train = st.session_state["training_features"]
            y_train = st.session_state["training_target"]
            X_evaluation = st.session_state["test_features"]
            y_evaluation = st.session_state["test_target"]

            try:
                result = permutation_importance(
                    best_pipe,
                    X_evaluation,
                    y_evaluation,
                    n_repeats=5,
                    random_state=42,
                    n_jobs=-1,
                )
                importance = pd.DataFrame({
                    "Feature": X_train.columns,
                    "Importance": result.importances_mean,
                    "Std": result.importances_std,
                }).sort_values("Importance", ascending=False)
                st.bar_chart(importance.set_index("Feature")[["Importance"]])
            except Exception as exc:
                st.caption(f"Permutation importance unavailable: {exc}")

            try:
                predictions = best_pipe.predict(X_evaluation)
                if is_classification:
                    fig = plot_confusion_matrix(
                        y_evaluation,
                        predictions,
                        st.session_state["target_classes"],
                    )
                    st.pyplot(fig)
                    plt.close(fig)
                    if hasattr(best_pipe, "predict_proba") and len(st.session_state["target_classes"]) == 2:
                        probabilities = best_pipe.predict_proba(X_evaluation)[:, 1]
                        binary_y = np.asarray(y_evaluation)
                        if binary_y.min() == 0:
                            from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
                            roc_col, pr_col = st.columns(2)
                            with roc_col:
                                roc_fig, roc_ax = plt.subplots()
                                RocCurveDisplay.from_predictions(binary_y, probabilities, ax=roc_ax)
                                roc_ax.set_title("ROC curve")
                                st.pyplot(roc_fig)
                                plt.close(roc_fig)
                            with pr_col:
                                pr_fig, pr_ax = plt.subplots()
                                PrecisionRecallDisplay.from_predictions(binary_y, probabilities, ax=pr_ax)
                                pr_ax.set_title("Precision-recall curve")
                                st.pyplot(pr_fig)
                                plt.close(pr_fig)
                else:
                    fig = plot_residuals(y_evaluation, predictions)
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as exc:
                st.caption(f"Diagnostic plot unavailable: {exc}")

            try:
                shap = importlib.import_module("shap")

                st.subheader("SHAP feature impact")
                sample = X_train.head(min(100, len(X_train)))
                transformed = best_pipe.named_steps["preprocessor"].transform(sample)
                model = best_pipe.named_steps["model"]
                explainer = shap.Explainer(model, transformed)
                shap_values = explainer(transformed)
                shap_fig = plt.figure()
                shap.summary_plot(shap_values, transformed, show=False)
                st.pyplot(shap_fig)
                plt.close(shap_fig)
            except Exception as exc:
                st.caption(f"SHAP summary unavailable: {exc}")

            st.caption("Permutation-based model comparison")
            comparison_names = st.session_state["leaderboard"]["Model"].head(2).tolist()
            if len(comparison_names) >= 2:
                comparison_results = []
                for model_name in comparison_names:
                    try:
                        comparison_pipe = st.session_state["fitted_pipelines"][model_name]
                        result = permutation_importance(
                            comparison_pipe,
                            X_evaluation,
                            y_evaluation,
                            n_repeats=3,
                            random_state=42,
                            n_jobs=-1,
                        )
                        comparison_results.append(
                            pd.DataFrame({
                                "Feature": X_train.columns,
                                model_name: result.importances_mean,
                            })
                        )
                    except Exception:
                        continue
                if comparison_results:
                    comparison_df = comparison_results[0]
                    for result_df in comparison_results[1:]:
                        comparison_df = comparison_df.merge(result_df, on="Feature", how="outer")
                    st.dataframe(comparison_df.fillna(0), hide_index=True)

            st.subheader("Partial dependence")
            numeric_features = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
            if numeric_features:
                selected_feature = st.selectbox(
                    "Feature for partial dependence",
                    numeric_features,
                    key=f"pdp_{name}",
                )
                try:
                    pdp = build_partial_dependence(best_pipe, X_train, selected_feature)
                    st.line_chart(pdp, x="Feature value", y="Average response")
                except Exception as exc:
                    st.caption(f"Partial dependence unavailable: {exc}")
            else:
                st.caption("Partial dependence requires at least one numeric feature.")

            st.subheader("Individual prediction explanation")
            row_index = st.slider(
                "Training row",
                0,
                max(0, len(X_train) - 1),
                0,
                key=f"explanation_row_{name}",
            )
            try:
                prediction, explanation = build_individual_explanation(
                    best_pipe,
                    X_train,
                    row_index,
                )
                st.metric("Row prediction", f"{prediction:.4f}")
                st.dataframe(explanation, hide_index=True)
            except Exception as exc:
                st.caption(f"Individual explanation unavailable: {exc}")

            st.subheader("Feature interaction")
            if len(X_train.columns) >= 2:
                interaction_a, interaction_b = st.columns(2)
                with interaction_a:
                    feature_a = st.selectbox(
                        "First feature",
                        X_train.columns,
                        key=f"interaction_a_{name}",
                    )
                with interaction_b:
                    remaining_features = [c for c in X_train.columns if c != feature_a]
                    feature_b = st.selectbox(
                        "Second feature",
                        remaining_features,
                        key=f"interaction_b_{name}",
                    )
                try:
                    interaction_effect = build_feature_interactions(
                        best_pipe,
                        X_train,
                        y_train,
                        feature_a,
                        feature_b,
                    )
                    st.metric("Extreme-pair interaction effect", f"{interaction_effect:.4f}")
                except Exception as exc:
                    st.caption(f"Feature interaction unavailable: {exc}")

            if is_classification:
                st.subheader("Basic fairness audit")
                sensitive_candidates = [
                    c for c in df.columns
                    if c != target_col and df[c].nunique(dropna=True) <= 20
                ]
                if sensitive_candidates:
                    sensitive_column = st.selectbox(
                        "Sensitive or protected attribute",
                        sensitive_candidates,
                        key=f"sensitive_{name}",
                    )
                    try:
                        predictions = best_pipe.predict(X_evaluation)
                        sensitive_values = modeling_df.loc[
                            X_evaluation.index,
                            sensitive_column,
                        ].values
                        fairness = calculate_fairness(
                            y_evaluation,
                            predictions,
                            sensitive_values,
                        )
                        st.dataframe(fairness, hide_index=True)
                    except Exception as exc:
                        st.caption(f"Fairness audit unavailable: {exc}")
                else:
                    st.caption("No suitable sensitive attribute was detected.")

            if st.session_state.get("best_parameters"):
                st.subheader("Tuned parameters")
                st.json(st.session_state["best_parameters"])

            report_bytes = build_html_report(
                f"{name} analysis report",
                build_profile(df),
                st.session_state["leaderboard"],
                {
                    "Dataset readiness": f"<p>Readiness score: <strong>{score}/100</strong></p>",
                    "Experiment history": "<p>Training configuration and leaderboard results are included in this export.</p>",
                },
            )
            st.download_button(
                "Download HTML report",
                data=report_bytes,
                file_name=f"{safe_name if (safe_name := name.replace(' ', '_')) else 'analysis'}_report.html",
                mime="text/html",
            )
            st.download_button(
                "Download leaderboard (.csv)",
                data=st.session_state["leaderboard"].to_csv(index=False).encode("utf-8"),
                file_name="model_leaderboard.csv",
                mime="text/csv",
            )

            st.subheader("PDF and reproducibility exports")
            pdf_bytes = build_pdf_report(
                f"{name} analysis report",
                build_profile(df),
                st.session_state["leaderboard"],
                readiness_score=score,
            )
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"{name.replace(' ', '_')}_report.pdf",
                mime="application/pdf",
            )

            modeling_export_df = st.session_state["modeling_features"].copy()
            modeling_export_df[target_col] = st.session_state["modeling_target"]
            st.download_button(
                "Download modeling dataset (.csv)",
                data=modeling_export_df.to_csv(index=False).encode("utf-8"),
                file_name="modeling_dataset.csv",
                mime="text/csv",
            )

            preprocessing_json = json.dumps(
                st.session_state["preprocessing_config"],
                indent=2,
                default=str,
            )
            st.download_button(
                "Download preprocessing configuration",
                data=preprocessing_json.encode("utf-8"),
                file_name="preprocessing_config.json",
                mime="application/json",
            )

            package_bytes = build_reproducibility_package(
                f"{name} analysis report",
                modeling_export_df,
                build_profile(df),
                st.session_state["leaderboard"],
                st.session_state["preprocessing_config"],
                {
                    "dataset": name,
                    "target": target_col,
                    "task": st.session_state["task_type"],
                    "experiment_id": st.session_state.get("latest_experiment_id"),
                    "best_parameters": st.session_state.get("best_parameters", {}),
                },
            )
            st.download_button(
                "Download reproducibility package (.zip)",
                data=package_bytes,
                file_name=f"{name.replace(' ', '_')}_reproducibility.zip",
                mime="application/zip",
            )

    with registry_tab:
        st.caption("Compare previous runs and inspect registered model versions.")
        st.subheader("Experiment history")
        try:
            history_config = get_private_mysql_config()
            experiments = list_mysql_experiments(history_config)
            registered = list_mysql_registered_models(history_config)
        except (ImportError, RuntimeError, ValueError):
            logger.exception("Could not load MySQL experiment history and model registry")
            experiments = None
            registered = None
            st.error("Experiment history and registered models are temporarily unavailable.")

        if experiments:
            experiment_rows = []
            for experiment in experiments:
                experiment_rows.append({
                    "Run ID": experiment["id"],
                    "Created": experiment["created_at"],
                    "Dataset": experiment["dataset_name"],
                    "Target": experiment["target_column"],
                    "Task": experiment["task_type"],
                    "Folds": experiment["folds"],
                    "Search": experiment["search_strategy"],
                    "Metric": experiment["scoring_metric"],
                })
            experiment_df = pd.DataFrame(experiment_rows)
            st.dataframe(experiment_df, hide_index=True)

            compare_ids = st.multiselect(
                "Compare experiment runs",
                options=[row["Run ID"] for row in experiment_rows],
            )
            if len(compare_ids) >= 2:
                comparison_rows = []
                for experiment in experiments:
                    if experiment["id"] in compare_ids:
                        leaderboard = json.loads(experiment["leaderboard_json"])
                        score_key = next(
                            (key for key in leaderboard[0] if key.startswith("CV Mean")),
                            None,
                        ) if leaderboard else None
                        comparison_rows.append({
                            "Run ID": experiment["id"],
                            "Dataset": experiment["dataset_name"],
                            "Best model": leaderboard[0]["Model"] if leaderboard else "None",
                            "Best score": leaderboard[0].get(score_key) if score_key else None,
                        })
                st.dataframe(pd.DataFrame(comparison_rows), hide_index=True)
        elif experiments is not None:
            st.info("Run an experiment tournament to create persistent history.")

        st.subheader("Model registry")
        if registered:
            st.dataframe(pd.DataFrame(registered), hide_index=True)
            model_options = {
                f"{row['model_name']} v{row['version']} (ID {row['id']})": row["id"]
                for row in registered
            }
            selected_label = st.selectbox("Registered model", list(model_options))
            selected_id = model_options[selected_label]
            try:
                loaded = load_mysql_registered_model(history_config, selected_id)
            except (ImportError, RuntimeError, ValueError):
                logger.exception("Could not load registered model %s", selected_id)
                loaded = None
                st.error("The selected model could not be loaded from MySQL.")
            if loaded:
                loaded_pipeline, metadata_json = loaded
                metadata = json.loads(metadata_json)
                st.json(metadata)
                st.download_button(
                    "Download model metadata",
                    data=metadata_json.encode("utf-8"),
                    file_name=f"model_{selected_id}_metadata.json",
                    mime="application/json",
                )
                model_buffer = io.BytesIO()
                joblib.dump(loaded_pipeline, model_buffer)
                st.download_button(
                    "Download registered model",
                    data=model_buffer.getvalue(),
                    file_name=f"registered_model_{selected_id}.joblib",
                    mime="application/octet-stream",
                )
                can_retrain = (
                    "training_features" in st.session_state
                    and not st.session_state["training_features"].empty
                    and "training_target" in st.session_state
                    and "latest_experiment_id" in st.session_state
                    and bool(st.session_state.get("fitted_pipelines"))
                )
                if st.button("Retrain selected model", disabled=not can_retrain):
                    loaded_pipeline.fit(
                        st.session_state["training_features"],
                        st.session_state["training_target"],
                    )
                    try:
                        retrained_id, retrained_version = register_mysql_model(
                            history_config,
                            st.session_state["latest_experiment_id"],
                            metadata["target"] + "_" + metadata.get("task", "model"),
                            loaded_pipeline,
                            json.dumps({**metadata, "retrained": True}),
                        )
                    except (ImportError, RuntimeError, ValueError):
                        logger.exception("Could not register the retrained model in MySQL")
                        st.error("The retrained model could not be registered in MySQL.")
                    else:
                        st.success(
                            f"Retraining registered as version {retrained_version} "
                            f"(ID {retrained_id})."
                        )
                if not can_retrain:
                    st.caption("Run a training tournament in this session before retraining a registered model.")
        elif registered is not None:
            st.info("Register the tournament winner to populate the model registry.")

    with unsupervised_tab:
        render_unsupervised_learning(
            df,
            num_cols,
            name,
            categorical_columns=cat_cols,
        )

    render_additional_workflows(
        name,
        df,
        get_private_mysql_config=get_private_mysql_config,
        owner_id=dataset_owner_id,
    )

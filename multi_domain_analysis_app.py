import io
import hashlib
import importlib
import logging
import mimetypes
import os
import json
import tempfile
from pathlib import Path

import joblib
from cycler import cycler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import streamlit as st
from dotenv import load_dotenv
from dataset_io import (
    DatasetProfile,
    DatasetValidationError,
    MAX_FILE_BYTES,
    MAX_IMPORT_ROWS,
    SUPPORTED_DATASET_SUFFIXES,
    profile_dataset_file,
)

load_dotenv()
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = MAX_FILE_BYTES
MAX_UPLOAD_ROWS = MAX_IMPORT_ROWS

from data_loader import extract_datetime_features
from mysql_data import (
    get_mysql_config,
    list_dataset_imports,
    list_prebuilt_dataset_tables,
    list_uploaded_datasets,
    load_prebuilt_dataset,
    load_uploaded_dataset,
    load_mysql_registered_model,
    list_mysql_experiments,
    list_mysql_registered_models,
    register_mysql_model,
    save_mysql_experiment,
    store_uploaded_dataset_file,
    MySQLStorageError,
)
from prebuilt_datasets import PREBUILT_DATASETS
from model_utils import (
    build_html_report,
    build_pdf_report,
    build_profile,
    build_reproducibility_package,
    calculate_readiness,
    plot_confusion_matrix,
    plot_residuals,
)
from mlops_utils import (
    build_feature_schema,
    validate_inference_payload,
)

try:
    explainability_utils = importlib.import_module("explainability_utils")
except ModuleNotFoundError:
    def build_feature_interactions(model, X, y, feature_a, feature_b):
        working = X.copy()
        working = working.select_dtypes(include=[np.number]).dropna()
        if feature_a not in working or feature_b not in working:
            raise ValueError("Interaction features must be numeric.")

        first = working[feature_a]
        second = working[feature_b]
        high_a = first.quantile(0.75)
        low_a = first.quantile(0.25)
        high_b = second.quantile(0.75)
        low_b = second.quantile(0.25)

        scenarios = pd.DataFrame({feature_a: [low_a, low_a, high_a, high_a],
                                  feature_b: [low_b, high_b, low_b, high_b]})
        for column in X.columns:
            if column not in scenarios:
                scenarios[column] = X[column].dropna().iloc[0]
        scenarios = scenarios[X.columns]

        predictions = np.asarray(model.predict(scenarios))
        if predictions.ndim > 1:
            predictions = predictions[:, -1]
        return float(predictions[3] - predictions[1] - predictions[2] + predictions[0])

    def build_individual_explanation(model, X, row_index):
        row = X.iloc[[row_index]]
        prediction = model.predict(row)
        value = np.asarray(prediction).reshape(-1)[0]

        explanation_rows = []
        baseline = X.dropna().mean(numeric_only=True)
        for column in X.columns:
            if pd.api.types.is_numeric_dtype(X[column]):
                contribution = float(row[column].iloc[0] - baseline.get(column, 0))
            else:
                contribution = 0.0
            explanation_rows.append({"Feature": column, "Value": row[column].iloc[0],
                                     "Deviation from mean": contribution})
        return value, pd.DataFrame(explanation_rows)

    def build_partial_dependence(model, X, feature):
        working = X.copy()
        values = np.linspace(working[feature].quantile(0.05),
                              working[feature].quantile(0.95), 30)
        responses = []
        for value in values:
            scenario = working.copy()
            scenario[feature] = value
            predicted = np.asarray(model.predict(scenario))
            if predicted.ndim > 1:
                predicted = predicted.mean(axis=1)
            responses.append(float(np.mean(predicted)))
        return pd.DataFrame({"Feature value": values, "Average response": responses})

    def calculate_fairness(y_true, y_pred, sensitive_values):
        frame = pd.DataFrame({"actual": y_true, "predicted": y_pred,
                              "group": np.asarray(sensitive_values)})
        rows = []
        for group, group_frame in frame.groupby("group", dropna=False):
            positive_rate = float((group_frame["predicted"] == 1).mean())
            accuracy = float((group_frame["actual"] == group_frame["predicted"]).mean())
            rows.append({"Group": str(group), "Positive prediction rate": positive_rate,
                         "Accuracy": accuracy, "Count": len(group_frame)})
        return pd.DataFrame(rows)
else:
    build_feature_interactions = explainability_utils.build_feature_interactions
    build_individual_explanation = explainability_utils.build_individual_explanation
    build_partial_dependence = explainability_utils.build_partial_dependence
    calculate_fairness = explainability_utils.calculate_fairness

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

st.set_page_config(
    layout="wide",
    page_title="AutoML & diagnostics studio",
    page_icon=":material/insights:",
)

def get_active_theme_type():
    theme_context = getattr(st.context, "theme", None)
    return getattr(theme_context, "type", "light")


def get_private_mysql_config():
    environment = dict(os.environ)
    required_keys = ("DB_HOST", "DB_USER", "DB_PASSWORD", "DB_NAME")
    if all(environment.get(key) for key in required_keys):
        return get_mysql_config(environment, require_database=True)

    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        secrets = {}
    settings = dict(secrets)
    settings.update({key: value for key, value in environment.items() if value})
    return get_mysql_config(settings, require_database=True)


def get_private_upload_mysql_config():
    environment = dict(os.environ)
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        secrets = {}
    settings = dict(secrets)
    settings.update({key: value for key, value in environment.items() if value})

    upload_settings = dict(settings)
    upload_settings["DB_NAME"] = settings.get("UPLOAD_DB_NAME", "")
    upload_settings["DB_USER"] = settings.get("UPLOAD_DB_USER", "")
    upload_settings["DB_PASSWORD"] = settings.get("UPLOAD_DB_PASSWORD", "")
    config = get_mysql_config(upload_settings, require_database=True)
    if config["database"] == settings.get("DB_NAME", "").strip():
        raise ValueError("Set UPLOAD_DB_NAME to a separate database from DB_NAME.")
    return config


def get_import_notification_settings():
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        secrets = {}
    keys = (
        "IMPORT_ALERT_WEBHOOK_URL",
        "IMPORT_SMTP_HOST",
        "IMPORT_SMTP_PORT",
        "IMPORT_SMTP_FROM",
        "IMPORT_SMTP_USER",
        "IMPORT_SMTP_PASSWORD",
        "IMPORT_ALERT_EMAILS",
    )
    return {key: secrets[key] for key in keys if secrets.get(key)}


def get_authenticated_owner_id(user):
    subject = getattr(user, "sub", None)
    issuer = getattr(user, "iss", None)
    if not subject or not issuer:
        raise ValueError("The configured identity provider must supply issuer and subject claims.")
    return hashlib.sha256(f"{issuer}\0{subject}".encode("utf-8")).hexdigest()


def _stage_uploaded_file(uploaded_file) -> tuple[Path, str, int]:
    suffix = Path(uploaded_file.name).suffix.casefold()
    if suffix not in SUPPORTED_DATASET_SUFFIXES:
        raise ValueError("Choose a CSV, XLSX, or Parquet file.")
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise ValueError("Files must be 500 MB or smaller.")

    digest = hashlib.sha256()
    staged_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="dataset-upload-",
            suffix=suffix,
            delete=False,
        ) as staged_file:
            staged_path = Path(staged_file.name)
            uploaded_file.seek(0)
            size = 0
            while True:
                chunk = uploaded_file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError("Files must be 500 MB or smaller.")
                digest.update(chunk)
                staged_file.write(chunk)
        uploaded_file.seek(0)
        return staged_path, digest.hexdigest(), size
    except Exception:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        uploaded_file.seek(0)
        raise


def _hash_uploaded_file(uploaded_file) -> str:
    digest = hashlib.sha256()
    uploaded_file.seek(0)
    while True:
        chunk = uploaded_file.read(1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
    uploaded_file.seek(0)
    return digest.hexdigest()


def _discard_pending_upload() -> None:
    pending = st.session_state.pop("pending_dataset_upload", None)
    if pending and pending.get("path"):
        Path(pending["path"]).unlink(missing_ok=True)


def _is_import_admin(user) -> bool:
    if not getattr(user, "is_logged_in", False):
        return False
    if getattr(user, "email_verified", None) is not True:
        return False
    try:
        secret_admin_emails = st.secrets.get("IMPORT_ADMIN_EMAILS", "")
    except FileNotFoundError:
        secret_admin_emails = ""
    configured_admin_emails = os.environ.get(
        "IMPORT_ADMIN_EMAILS",
        str(secret_admin_emails),
    )
    admin_emails = {
        email.strip().casefold()
        for email in configured_admin_emails.split(",")
        if email.strip()
    }
    email = getattr(user, "email", "")
    return bool(
        admin_emails
        and isinstance(email, str)
        and email
        and email.casefold() in admin_emails
    )


def _render_import_history() -> None:
    user = getattr(st, "user", None)
    if not _is_import_admin(user):
        return
    st.subheader("Dataset import history")
    try:
        imports = list_dataset_imports(get_private_mysql_config())
    except (ImportError, MySQLStorageError, ValueError):
        logger.exception("Could not load import history for the authorized admin")
        st.error("Import history is temporarily unavailable.")
        return
    if not imports:
        st.info("No dataset imports have been recorded.")
        return
    history = pd.DataFrame(imports)
    st.dataframe(
        history,
        column_config={
            "error_message": st.column_config.TextColumn("Error details", width="large"),
        },
        hide_index=True,
    )


if get_active_theme_type() == "dark":
    chart_colors = ["#60A5FA", "#34D399", "#F472B6", "#A78BFA", "#F87171", "#FBBF24"]
    chart_background = "#111827"
    chart_foreground = "#E5E7EB"
    chart_grid = "#374151"
else:
    chart_colors = ["#2563EB", "#059669", "#DB2777", "#7C3AED", "#DC2626", "#D97706"]
    chart_background = "#FFFFFF"
    chart_foreground = "#1F2937"
    chart_grid = "#E5E7EB"

plt.rcParams.update(
    {
        "axes.prop_cycle": cycler(color=chart_colors),
        "axes.facecolor": chart_background,
        "axes.edgecolor": chart_grid,
        "axes.labelcolor": chart_foreground,
        "figure.facecolor": chart_background,
        "grid.color": chart_grid,
        "savefig.facecolor": chart_background,
        "text.color": chart_foreground,
        "xtick.color": chart_foreground,
        "ytick.color": chart_foreground,
    }
)

if "dataset_sessions" not in st.session_state:
    st.session_state["dataset_sessions"] = {}

# ----------------- AUTONOMOUS INFERENCE & AUDITING ----------------- #


def autonomous_type_inference(df):
    num_cols = []
    cat_cols = []
    text_cols = []
    drop_cols = []

    n_rows = len(df)
    for col in df.columns:
        series = df[col].dropna()
        if len(series) == 0:
            drop_cols.append(col)
            continue

        unique_cnt = series.nunique()
        unique_ratio = unique_cnt / max(1, n_rows)

        if pd.api.types.is_numeric_dtype(series):
            if unique_cnt <= 2:
                cat_cols.append(col)
            elif unique_ratio > 0.95 and unique_cnt > 1000:
                drop_cols.append(col)
            else:
                num_cols.append(col)
        else:
            sample_text = series.astype(str).head(100)
            avg_word_count = sample_text.apply(lambda x: len(x.split())).mean()
            if avg_word_count > 3:
                text_cols.append(col)
            elif unique_ratio > 0.8 and unique_cnt > 500:
                drop_cols.append(col)
            else:
                cat_cols.append(col)

    return num_cols, cat_cols, text_cols, drop_cols


def autonomous_target_detection(df, drop_cols):
    if df.empty or len(df.columns) == 0:
        return None

    priority_keywords = [
        "target",
        "label",
        "class",
        "churn",
        "fraud",
        "is_fraud",
        "status",
        "price",
        "sentiment",
    ]
    candidates = [c for c in df.columns if c not in drop_cols]

    for p in priority_keywords:
        for c in candidates:
            if p == c.lower() or p in c.lower().split("_"):
                return c

    for c in reversed(candidates):
        if df[c].nunique() in (2, 3):
            return c

    return candidates[-1] if candidates else df.columns[-1]

def build_preprocessing_pipeline(
    num_cols,
    cat_cols,
    text_cols=None,
    outlier_method="Keep",
    numeric_imputation="median",
    categorical_imputation="missing",
    numeric_constant=0.0,
):
    transformers = []
    if num_cols:
        numeric_imputer = (
            SimpleImputer(strategy="constant", fill_value=numeric_constant)
            if numeric_imputation == "constant"
            else SimpleImputer(strategy=numeric_imputation)
        )
        numeric_steps = [("imputer", numeric_imputer)]
        if outlier_method == "Cap":
            numeric_steps.append(("outlier_capper", IQRCapper()))
        numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            (
                "num",
                Pipeline(numeric_steps),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value=categorical_imputation),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                max_categories=15,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    if text_cols:
        transformers.append(
            (
                "text",
                Pipeline(
                    [
                        (
                            "flatten",
                            FunctionTransformer(_flatten_text_column, validate=False),
                        ),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                max_features=25,
                                stop_words="english",
                            ),
                        ),
                    ]
                ),
                text_cols,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


class IQRCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        first_quartile = np.quantile(values, 0.25, axis=0)
        third_quartile = np.quantile(values, 0.75, axis=0)
        spread = third_quartile - first_quartile
        self.lower_bounds_ = first_quartile - 1.5 * spread
        self.upper_bounds_ = third_quartile + 1.5 * spread
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)


def _flatten_text_column(values):
    return (
        pd.Series(np.asarray(values).reshape(-1))
        .fillna("")
        .astype(str)
        .to_numpy()
    )


# ----------------- MAIN EDA & EXECUTION ENGINE ----------------- #


def run_autonomous_eda_and_models(name, dataframe):
    st.header(name)
    st.caption("Review data quality, explore features, and train a model.")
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
        numeric_imputation = st.segmented_control(
            "Numeric missing values",
            ["median", "mean", "constant"],
            default="median",
            key=f"num_impute_{name}",
        ) or "median"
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
            outlier_method = st.segmented_control(
                "Outlier treatment",
                ["Keep", "Cap", "Remove"],
                default="Keep",
                key=f"outlier_method_{name}",
            ) or "Keep"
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
        date_cols = st.pills(
            "Extract date/time features",
            date_candidates,
            selection_mode="multi",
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
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Total Features", f"{df.shape[1]}")
    m3.metric("Missing Rate", f"{(df.isna().mean().mean() * 100):.1f}%")
    m4.metric("RAM Allocated", f"{df.memory_usage().sum() / (1024 * 1024):.2f} MB")
    m5.metric("Detected Target", f"{target_col}")

    # Exclude target from input transformations
    num_cols = [c for c in num_cols if c != target_col]
    cat_cols = [c for c in cat_cols if c != target_col]
    text_cols = [c for c in text_cols if c != target_col]

    t1, t2, t3, t4, t5, t6, t7 = st.tabs(
        [
            "Quality",
            "Explore",
            "PCA",
            "Train",
            "Predict",
            "Explain",
            "Registry",
        ]
    )

    # TAB 1: Data Audit
    with t1:
        st.subheader("Data Hygiene & Integrity Check")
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
    with t2:
        if num_cols:
            st.subheader("Correlation Spectrum")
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
    with t3:
        st.subheader("Principal Component Analysis")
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
    with t4:
        st.subheader(f"Tournament Optimization — Target: `{target_col}`")
        tune_option = st.segmented_control(
            "Search strategy",
            ["Cross-validation", "Grid tuning", "Randomized tuning"],
            default="Cross-validation",
        ) or "Cross-validation"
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

        toolbar = st.container(horizontal=True)
        with toolbar:
            run_tournament = st.button(
                "Run tournament",
                type="primary",
            )
            cancel_tournament = st.button(
                "Cancel",
            )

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
            st.subheader("Tournament Leaderboard")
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
    with t5:
        st.subheader("Real-Time Prediction Interface")
        if not st.session_state.get("fitted_pipelines"):
            st.info("Run the Tournament in Tab 4 first to enable interactive inference.")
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


    with t6:
        st.subheader("Explainability & export")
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

    with t7:
        st.subheader("Persistent experiment history")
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


# ----------------- INGESTION SELECTION ----------------- #

BACKGROUND_THEMES = {
    "default": {
        "image": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=1800&q=82",
        "accent": "#4F46E5",
        "accent_dark": "#3730A3",
        "tint": "79, 70, 229",
        "overlay": "rgba(248, 250, 252, 0.82)",
    },
    "Finance": {
        "image": "https://images.unsplash.com/photo-1554224155-6726b3ff858f?auto=format&fit=crop&w=1800&q=82",
        "accent": "#0F766E",
        "accent_dark": "#115E59",
        "tint": "15, 118, 110",
        "overlay": "rgba(240, 253, 250, 0.82)",
    },
    "Text and NLP": {
        "image": "https://images.unsplash.com/photo-1455390582262-044cdead277a?auto=format&fit=crop&w=1800&q=82",
        "accent": "#7C3AED",
        "accent_dark": "#5B21B6",
        "tint": "124, 58, 237",
        "overlay": "rgba(250, 245, 255, 0.84)",
    },
    "Environment": {
        "image": "https://images.unsplash.com/photo-1469474968028-56623f02e42e?auto=format&fit=crop&w=1800&q=82",
        "accent": "#15803D",
        "accent_dark": "#166534",
        "tint": "21, 128, 61",
        "overlay": "rgba(240, 253, 244, 0.84)",
    },
    "Research": {
        "image": "https://images.unsplash.com/photo-1532094349884-543bc11b234d?auto=format&fit=crop&w=1800&q=82",
        "accent": "#2563EB",
        "accent_dark": "#1D4ED8",
        "tint": "37, 99, 235",
        "overlay": "rgba(239, 246, 255, 0.84)",
    },
    "Education": {
        "image": "https://images.unsplash.com/photo-1523050854058-8df90110c9f1?auto=format&fit=crop&w=1800&q=82",
        "accent": "#C2410C",
        "accent_dark": "#9A3412",
        "tint": "194, 65, 12",
        "overlay": "rgba(255, 247, 237, 0.84)",
    },
    "Computer vision": {
        "image": "https://images.unsplash.com/photo-1555949963-aa79dcee981c?auto=format&fit=crop&w=1800&q=82",
        "accent": "#0891B2",
        "accent_dark": "#0E7490",
        "tint": "8, 145, 178",
        "overlay": "rgba(236, 254, 255, 0.84)",
    },
    "Upload files": {
        "image": "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1800&q=82",
        "accent": "#2563EB",
        "accent_dark": "#1E40AF",
        "tint": "37, 99, 235",
        "overlay": "rgba(239, 246, 255, 0.84)",
    },
    "MySQL": {
        "image": "https://images.unsplash.com/photo-1544383835-bda2bc66a55d?auto=format&fit=crop&w=1800&q=82",
        "accent": "#0369A1",
        "accent_dark": "#075985",
        "tint": "3, 105, 161",
        "overlay": "rgba(240, 249, 255, 0.84)",
    },
}


def apply_front_page_background(theme_name="default"):
    theme = BACKGROUND_THEMES[theme_name]
    image_url = theme["image"]
    is_dark = get_active_theme_type() == "dark"
    overlay = "rgba(15, 23, 42, 0.90)" if is_dark else theme["overlay"]
    tint_overlay = "rgba(15, 23, 42, 0.90)" if is_dark else "rgba(var(--studio-tint), 0.86)"
    card_background = (
        "rgba(17, 24, 39, 0.92)"
        if is_dark
        else "rgba(255, 255, 255, 0.92)"
    )
    card_shadow = "rgba(0, 0, 0, 0.24)" if is_dark else "rgba(15, 23, 42, 0.08)"
    st.html(f"""
    <style>
      :root {{
        --studio-accent: {theme["accent"]};
        --studio-accent-dark: {theme["accent_dark"]};
        --studio-tint: {theme["tint"]};
      }}

      .stApp {{
        background:
          linear-gradient(135deg, {overlay}, {tint_overlay}),
          url("{image_url}") center / cover fixed no-repeat;
      }}

      [data-testid="stHeader"] {{
        background: transparent;
      }}

      [data-testid="stVerticalBlockBorderWrapper"],
      [data-testid="stMetric"] {{
        background: {card_background};
        border-color: rgba(var(--studio-tint), 0.20);
        box-shadow: 0 8px 24px {card_shadow};
      }}

      [data-testid="stMetric"]:hover,
      [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: rgba(var(--studio-tint), 0.42);
        box-shadow: 0 18px 42px rgba(var(--studio-tint), 0.14);
      }}

      .stButton > button[kind="primary"],
      .stDownloadButton > button[kind="primary"] {{
        background: var(--studio-accent);
        border-color: var(--studio-accent);
      }}

      .stButton > button[kind="primary"]:hover,
      .stDownloadButton > button[kind="primary"]:hover {{
        background: var(--studio-accent-dark);
        border-color: var(--studio-accent-dark);
      }}
    </style>
    """)


apply_front_page_background()
st.title(":material/insights: AutoML & diagnostics studio")
st.caption("Explore curated datasets from the app's managed data service.")

if st.session_state["dataset_sessions"]:
    with st.sidebar:
        st.subheader("Recent datasets")
        dataset_names = list(st.session_state["dataset_sessions"].keys())
        for dataset_name in dataset_names[-5:]:
            st.caption(dataset_name)

hero_left, hero_right = st.columns([3, 2], vertical_alignment="center")
with hero_left:
    st.markdown(
        "### One workspace for the complete analysis workflow\n"
        "Choose a curated dataset. Access to the private data service stays on the server."
    )
with hero_right:
    overview_1, overview_2 = st.columns(2)
    with overview_1:
        with st.container(border=True):
            st.metric("Curated datasets", str(len(PREBUILT_DATASETS)))
    with overview_2:
        with st.container(border=True):
            st.metric("Workflow", "End-to-end")

st.subheader("Choose a prebuilt dataset")
predefined = PREBUILT_DATASETS

st.subheader("Private uploaded datasets")
try:
    auth_settings = st.secrets.get("auth", {})
except FileNotFoundError:
    auth_settings = {}
streamlit_user = getattr(st, "user", None)

if not auth_settings:
    st.info("Private uploads require an OpenID Connect provider configured in Streamlit secrets.")
elif not getattr(streamlit_user, "is_logged_in", False):
    if st.button("Sign in to manage private datasets", icon=":material/login:"):
        st.login()
else:
    try:
        owner_id = get_authenticated_owner_id(streamlit_user)
        mysql_config = get_private_mysql_config()
        upload_mysql_config = get_private_upload_mysql_config()
        saved_uploads = list_uploaded_datasets(mysql_config, owner_id)
    except (ImportError, MySQLStorageError, ValueError):
        logger.exception("Could not load the signed-in user's uploaded datasets")
        st.error("Private datasets are temporarily unavailable. Please contact the administrator.")
    else:
        if st.button("Sign out", icon=":material/logout:"):
            st.session_state.pop("selected_uploaded_dataset", None)
            _discard_pending_upload()
            st.logout()

        _render_import_history()

        with st.expander("Upload a private dataset"):
            with st.form("upload_private_dataset"):
                upload_name = st.text_input("Dataset name", max_chars=255)
                uploaded_file = st.file_uploader(
                    "CSV, Excel, or Parquet file",
                    type=["csv", "xlsx", "parquet"],
                )
                preview_submitted = st.form_submit_button(
                    "Validate and preview",
                    type="primary",
                )

            if preview_submitted:
                if uploaded_file is None:
                    st.error("Choose a CSV, XLSX, or Parquet file.")
                elif not upload_name.strip():
                    st.error("Enter a dataset name before previewing.")
                else:
                    _discard_pending_upload()
                    staged_path = None
                    try:
                        staged_path, file_hash, file_size = _stage_uploaded_file(
                            uploaded_file
                        )
                        profile = profile_dataset_file(staged_path)
                    except DatasetValidationError as exc:
                        if staged_path is not None:
                            staged_path.unlink(missing_ok=True)
                        st.error(str(exc))
                        if exc.reject_details:
                            st.dataframe(
                                pd.DataFrame(exc.reject_details),
                                hide_index=True,
                            )
                    except (ImportError, ValueError, OSError):
                        if staged_path is not None:
                            staged_path.unlink(missing_ok=True)
                        logger.exception("Could not validate uploaded dataset")
                        st.error("The selected file could not be validated.")
                    else:
                        st.session_state["pending_dataset_upload"] = {
                            "path": str(staged_path),
                            "file_hash": file_hash,
                            "file_name": uploaded_file.name,
                            "file_size": file_size,
                            "dataset_name": upload_name.strip(),
                            "columns": profile.columns,
                            "mysql_types": profile.mysql_types,
                            "rows": profile.rows,
                            "sample": profile.sample,
                        }

            pending_upload = st.session_state.get("pending_dataset_upload")
            if pending_upload:
                file_matches = False
                if uploaded_file is not None:
                    file_matches = (
                        uploaded_file.name == pending_upload["file_name"]
                        and uploaded_file.size == pending_upload["file_size"]
                        and _hash_uploaded_file(uploaded_file)
                        == pending_upload["file_hash"]
                    )
                if not file_matches:
                    _discard_pending_upload()
                    st.warning("The selected file changed; validate it again before importing.")
                else:
                    st.caption(
                        f"Validated {pending_upload['file_name']}: "
                        f"{pending_upload['rows']:,} rows, "
                        f"{len(pending_upload['columns'])} columns, "
                        f"{pending_upload['file_size'] / (1024 * 1024):.1f} MB."
                    )
                    st.dataframe(pending_upload["sample"], hide_index=True)
                    if st.button("Import validated dataset", type="primary"):
                        profile = DatasetProfile(
                            columns=pending_upload["columns"],
                            mysql_types=pending_upload["mysql_types"],
                            rows=pending_upload["rows"],
                            sample=pending_upload["sample"],
                            reject_count=0,
                            reject_details=[],
                        )
                        try:
                            store_uploaded_dataset_file(
                                mysql_config,
                                upload_mysql_config,
                                owner_id,
                                pending_upload["dataset_name"],
                                pending_upload["file_name"],
                                mimetypes.guess_type(pending_upload["file_name"])[0]
                                or "application/octet-stream",
                                Path(pending_upload["path"]),
                                profile,
                                get_import_notification_settings(),
                            )
                        except (ImportError, MySQLStorageError, ValueError, OSError):
                            logger.exception("Could not import uploaded dataset into MySQL")
                            st.error(
                                "The dataset could not be saved. Please contact the administrator."
                            )
                        else:
                            _discard_pending_upload()
                            st.session_state["upload_saved_notice"] = (
                                "Private dataset stored in MySQL. The full table remains "
                                "available; loading it for analysis is a separate step."
                            )
                            st.rerun()
                    if st.button("Discard preview"):
                        _discard_pending_upload()
                        st.rerun()

        if st.session_state.pop("upload_saved_notice", None):
            st.success(
                "Private dataset stored in MySQL. The full table remains available; "
                "loading it for analysis is a separate step."
            )
        if saved_uploads:
            upload_by_id = {item["id"]: item for item in saved_uploads}
            selected_upload_id = st.selectbox(
                "Saved private datasets",
                options=list(upload_by_id),
                format_func=lambda dataset_id: (
                    f"{upload_by_id[dataset_id]['dataset_name']} "
                    f"({upload_by_id[dataset_id]['file_name']})"
                ),
            )
            load_full_upload = st.checkbox(
                "Load all rows into memory for analysis",
                value=False,
                key=f"load_full_upload_{selected_upload_id}",
                help=(
                    "By default, the app loads at most the first 100,000 rows. "
                    "The complete dataset remains stored in MySQL."
                ),
            )
            if st.button("Load private dataset"):
                try:
                    stored_upload = load_uploaded_dataset(
                        mysql_config,
                        owner_id,
                        selected_upload_id,
                    )
                    if stored_upload is None:
                        raise ValueError("The selected private dataset was not found.")
                    if not stored_upload["table_name"]:
                        raise ValueError(
                            "This upload has not been converted to a queryable table. "
                            "Run the trusted seeder to migrate existing uploads."
                        )
                    if stored_upload["database_name"] != upload_mysql_config["database"]:
                        raise ValueError(
                            "The uploaded dataset is mapped to an unexpected database."
                        )
                    uploaded_dataframe = load_prebuilt_dataset(
                        upload_mysql_config,
                        stored_upload["table_name"],
                        limit=None if load_full_upload else 100_000,
                    )
                except (
                    ImportError,
                    MySQLStorageError,
                    ValueError,
                ):
                    logger.exception("Could not load selected private dataset from MySQL")
                    st.error("The selected dataset could not be loaded.")
                else:
                    st.session_state.pop("selected_prebuilt_dataset", None)
                    st.session_state["selected_uploaded_dataset"] = {
                        "id": selected_upload_id,
                        "name": stored_upload["dataset_name"],
                        "owner_id": owner_id,
                        "data": uploaded_dataframe,
                        "sampled": not load_full_upload,
                    }

cards = st.columns(3)
for index, (domain, dataset) in enumerate(predefined.items()):
    with cards[index % 3]:
        with st.container(border=True):
            st.markdown(f":material/{dataset['icon']}: **{domain}**")
            st.markdown(dataset["name"])
            st.caption(dataset["description"])

choice = st.selectbox(
    "Prebuilt dataset",
    [item["name"] for item in predefined.values()],
)
selected_domain = next(
    domain
    for domain, dataset in predefined.items()
    if dataset["name"] == choice
)
apply_front_page_background(selected_domain)
selected_dataset = predefined[selected_domain]
curated_mysql_config = None
try:
    curated_mysql_config = get_private_mysql_config()
    registered_files = list_prebuilt_dataset_tables(
        curated_mysql_config,
        selected_domain,
    )
except (ImportError, MySQLStorageError, ValueError):
    registered_files = []
if registered_files:
    files_by_table = {
        item["table_name"]: item
        for item in registered_files
    }
    selected_table_name = st.selectbox(
        "Dataset file",
        list(files_by_table),
        format_func=lambda table_name: (
            f"{files_by_table[table_name]['source_file']} "
            f"({files_by_table[table_name]['rows_count']:,} rows)"
        ),
    )
    selected_file_info = files_by_table[selected_table_name]
else:
    selected_file_info = {
        "table_name": selected_dataset["table"],
        "source_file": selected_dataset["name"],
        "rows_count": 0,
    }
    st.caption("No per-file import registry is available yet; using the dataset's default table.")
selected_table_name = selected_file_info["table_name"]
load_full_curated = False
if selected_file_info["rows_count"] > 100_000 or not registered_files:
    load_full_curated = st.checkbox(
        "Load all rows into memory for analysis",
        value=False,
        help=(
            "By default, the app loads at most the first 100,000 rows. "
            "The complete dataset remains stored in MySQL."
        ),
    )

loaded_dataset = st.session_state.get("selected_prebuilt_dataset")
if loaded_dataset and (
    loaded_dataset["domain"] != selected_domain
    or loaded_dataset.get("table_name") != selected_table_name
):
    st.session_state.pop("selected_prebuilt_dataset", None)

if st.button("Load dataset", type="primary"):
    st.session_state.pop("selected_uploaded_dataset", None)
    st.session_state.pop("selected_prebuilt_dataset", None)
    try:
        if curated_mysql_config is None:
            curated_mysql_config = get_private_mysql_config()
        dataframe = load_prebuilt_dataset(
            curated_mysql_config,
            selected_table_name,
            limit=None if load_full_curated else 100_000,
        )
    except ValueError:
        logger.exception("Private dataset configuration is incomplete")
        st.error(
            "Prebuilt datasets are temporarily unavailable. "
            "Please contact the administrator."
        )
    except (ImportError, RuntimeError):
        logger.exception(
            "Could not load prebuilt dataset %s",
            selected_dataset["table"],
        )
        st.error(
            "This dataset is temporarily unavailable. "
            "Please contact the administrator."
        )
    else:
        st.session_state["selected_prebuilt_dataset"] = {
            "domain": selected_domain,
            "name": f"{selected_dataset['name']} — {selected_file_info['source_file']}",
            "table_name": selected_table_name,
            "data": dataframe,
            "sampled": not load_full_curated,
        }

loaded_upload = st.session_state.get("selected_uploaded_dataset")
active_owner_id = None
if getattr(streamlit_user, "is_logged_in", False):
    try:
        active_owner_id = get_authenticated_owner_id(streamlit_user)
    except ValueError:
        logger.exception("The signed-in user has no stable OIDC identity")

if loaded_upload and loaded_upload["owner_id"] == active_owner_id:
    if loaded_upload.get("sampled"):
        st.info(
            "Analysis is using at most the first 100,000 rows; "
            "the full dataset remains in MySQL."
        )
    run_autonomous_eda_and_models(
        loaded_upload["name"],
        dataframe=loaded_upload["data"],
    )
else:
    st.session_state.pop("selected_uploaded_dataset", None)
    loaded_dataset = st.session_state.get("selected_prebuilt_dataset")
    if loaded_dataset and loaded_dataset["domain"] == selected_domain:
        if loaded_dataset["data"].empty:
            st.warning("The selected dataset contains no rows.")
        else:
            if loaded_dataset.get("sampled"):
                st.info(
                    "Analysis is using at most the first 100,000 rows; "
                    "the full dataset remains in MySQL."
                )
            run_autonomous_eda_and_models(
                loaded_dataset["name"],
                dataframe=loaded_dataset["data"],
            )

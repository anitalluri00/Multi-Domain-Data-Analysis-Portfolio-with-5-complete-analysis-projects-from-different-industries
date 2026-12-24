import hashlib
import importlib
import logging
import mimetypes
import os
import tempfile
from pathlib import Path

from cycler import cycler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from mysql_data import (
    get_mysql_config,
    list_dataset_imports,
    list_prebuilt_dataset_tables,
    list_uploaded_datasets,
    load_prebuilt_dataset,
    load_uploaded_dataset,
    store_uploaded_dataset_file,
    MySQLStorageError,
)
from prebuilt_datasets import PREBUILT_DATASETS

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

from app_pages.import_history import render_import_history
from app_pages.model_analysis import run_autonomous_eda_and_models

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
    try:
        imports = list_dataset_imports(get_private_mysql_config())
    except (ImportError, MySQLStorageError, ValueError):
        logger.exception("Could not load import history for the authorized admin")
        st.error("Import history is temporarily unavailable.")
        return
    render_import_history(imports)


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

# ----------------- MAIN EDA & EXECUTION ENGINE ----------------- #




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
st.caption(
    "Step 1: choose data. Then review quality, explore patterns, train models, "
    "and explain results."
)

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

st.subheader("Step 1: Choose a dataset")
st.caption("Start with a curated dataset or sign in below to work with a private upload.")
predefined = PREBUILT_DATASETS

st.subheader("Private datasets")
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
        get_private_mysql_config=get_private_mysql_config,
        build_feature_interactions=build_feature_interactions,
        build_individual_explanation=build_individual_explanation,
        build_partial_dependence=build_partial_dependence,
        calculate_fairness=calculate_fairness,
        dataset_owner_id=loaded_upload["owner_id"],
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
                get_private_mysql_config=get_private_mysql_config,
                build_feature_interactions=build_feature_interactions,
                build_individual_explanation=build_individual_explanation,
                build_partial_dependence=build_partial_dependence,
                calculate_fairness=calculate_fairness,
                dataset_owner_id=active_owner_id,
            )

# AutoML and data diagnostics studio

This repository is one reusable Streamlit studio for dataset profiling,
preprocessing, model evaluation, explainability, and experiment tracking. It is
not a bundle of five pre-authored industry case studies: the included Kaggle
datasets are curated examples that the app reads from private MySQL storage.

## Features

- Curated Kaggle datasets imported into private MySQL tables
- Analysis access limited to approved curated datasets and the signed-in user's uploads
- Automatic type and target detection
- Manual target, feature, imputation, date, and cardinality controls
- Data profiles, readiness scores, drift checks, and train/test previews
- Duplicate removal and IQR outlier handling
- Randomized and grid hyperparameter tuning
- Classification models: Logistic Regression, Decision Tree, Random Forest, and
  Gradient Boosting; optional XGBoost and LightGBM
- Regression models: Linear Regression, Decision Tree, Random Forest, and
  Gradient Boosting; optional XGBoost and LightGBM
- PCA for dimensionality reduction and exploratory analysis
- K-means, DBSCAN, and agglomerative clustering with elbow, silhouette,
  Davies–Bouldin, Calinski–Harabasz, and subsample-stability diagnostics
- Mixed numeric/categorical preprocessing with configurable imputation and scaling
- Isolation Forest and Local Outlier Factor anomaly scoring, source-row traceability,
  and complete CSV downloads for cluster assignments and flagged records
- Seasonal-naive forecasting with rolling-origin backtests and empirical intervals
- Welch/Mann–Whitney group comparisons, bootstrap confidence intervals, effect sizes,
  assumption diagnostics, and Holm/Benjamini-Hochberg corrections
- Propensity-weighted binary treatment effects with overlap and balance diagnostics
- Production-batch feature drift and optional prediction-quality monitoring with model/version labels and owner-scoped history
- Permutation importance, SHAP, PDP, interaction, and fairness reports
- Cross-validation and held-out test metrics, with calibration-set regression intervals
- HTML, PDF, CSV, JSON, and reproducibility ZIP exports with runtime and workflow metadata
- MySQL-backed experiment history, model registry, and authenticated owner-scoped
  private CSV uploads
- Docker, Docker Compose, Streamlit, and Azure Container Apps deployment

## Data-science concept coverage

| Area | Current coverage |
|---|---|
| Data preparation and EDA | Import validation, profiling, type inference, missing values, drift, and outliers |
| Supervised learning | Classification, regression, cross-validation, and hyperparameter tuning |
| Unsupervised learning | K-means, DBSCAN, agglomerative clustering, elbow/stability diagnostics, mixed-feature preprocessing, Isolation Forest, and Local Outlier Factor |
| Dimensionality reduction | PCA and explained variance |
| Statistical inference | Welch/Mann–Whitney comparisons, bootstrap intervals, effect sizes, and Holm/BH correction |
| Causal analysis | Binary-treatment inverse-probability weighting, bootstrap intervals, overlap and balance diagnostics |
| Time series | Seasonal-naive forecasts, rolling-origin backtests, empirical intervals, and MAE/RMSE/sMAPE |
| Interpretation and operations | Explainability, fairness, feature drift, optional production metrics, experiment history, and model registry |
| Reproducibility | HTML/ZIP exports with configuration and package versions; source rows are opt-in |

## Code structure

The Streamlit entry point handles configuration and dataset selection. The
model-analysis workflow is in [app_pages/model_analysis.py](./app_pages/model_analysis.py);
import history and additional workflow UIs are in
[app_pages/import_history.py](./app_pages/import_history.py) and
[app_pages/advanced_workflows.py](./app_pages/advanced_workflows.py). Reusable
inference, forecasting, causal, monitoring, and report logic is in
[analysis_workflow.py](./analysis_workflow.py),
[statistical_inference.py](./statistical_inference.py),
[timeseries_utils.py](./timeseries_utils.py),
[causal_analysis.py](./causal_analysis.py),
[model_monitoring.py](./model_monitoring.py), and
[reporting_utils.py](./reporting_utils.py).
The UI starts with dataset selection, then uses numbered steps for quality,
exploration, dimensionality reduction, unsupervised and supervised modeling,
prediction, explainability, and the model registry.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python seed_prebuilt_mysql.py
streamlit run multi_domain_analysis_app.py
```

Open `http://localhost:8501`.

Configure `DB_HOST`, `DB_NAME`, and `DB_PORT` in `.env`; create the database
named by `DB_NAME` before importing. For physical upload tables, also create a
separate database named by `UPLOAD_DB_NAME` and configure `UPLOAD_DB_USER` and
`UPLOAD_DB_PASSWORD`. The trusted seeder uses `SEED_DB_USER` and
`SEED_DB_PASSWORD`. Imports and uploads are limited to 500 MB and 5 million
rows per file and are parsed in bounded chunks. Kaggle
credentials may be needed for downloads; configure them only in the trusted
backend environment or deployment secrets.

The seeder creates application metadata tables, including `analysis_experiments`,
`analysis_model_monitoring`,
`analysis_dataset_imports`, snapshot state, per-file table mappings, and
uploaded-dataset metadata. To add a curated dataset, register it in
`PREBUILT_DATASETS` in [prebuilt_datasets.py](./prebuilt_datasets.py) with a
unique table name, then run `python seed_prebuilt_mysql.py` from the trusted
import environment. Every supported CSV, XLSX, and Parquet file in each
downloaded dataset is validated and imported to its own table. Types include
ISO dates and exact decimals; the importer profiles files first and then streams
them through staging tables.

On each run, a dataset with reviewed `key_columns` (or `file_key_columns` for
different file schemas) is reconciled as a complete snapshot: keyed rows are
inserted/updated and source rows no longer present are deleted. The importer
validates key uniqueness before applying changes. Without configured keys, it
atomically replaces the whole table, preserving duplicate rows. Run
`python seed_prebuilt_mysql.py --dry-run` to see schemas and suggested key
columns; suggestions are never enabled automatically. New nullable columns and
safe type widenings are applied automatically. Removed columns or changed key
definitions require an explicit trusted refresh.

Each curated and user-upload import records read/insert/update/delete/reject
counts, source file, and errors in `analysis_dataset_imports`. Optional SMTP
email and Slack-compatible webhook alerts are configured with `IMPORT_SMTP_*`,
`IMPORT_ALERT_EMAILS`, and `IMPORT_ALERT_WEBHOOK_URL`. For Streamlit deployments,
provide these as app secrets or environment variables. Row-level validation
reports contain row numbers and issue codes, not source values, and are written
to `IMPORT_REPORT_DIR`
(default `import_reports`). A host scheduler can run
`python scheduled_dataset_import.py`; it uses a MySQL advisory lock to avoid
overlapping scheduled jobs. Example daily cron entry:

```cron
0 2 * * * cd /path/to/project && .venv/bin/python scheduled_dataset_import.py >> /var/log/dataset-import.log 2>&1
```

In the registry, optional `validation` rules support required columns,
non-empty columns, numeric minimum/maximum bounds, allowed values, and regular
expression patterns. Review key candidates and set keys only when they are
unique and stable for that source.

The app uses `DB_USER` and `DB_PASSWORD` for `DB_NAME`: grant it `SELECT` on
configured prebuilt tables and `analysis_prebuilt_dataset_tables`; grant
`SELECT`/`INSERT`/`UPDATE` on `analysis_dataset_imports` and
`SELECT`/`INSERT`/`UPDATE` on
`analysis_experiments`, `analysis_model_registry`, and
`analysis_model_version_counters`; grant `SELECT`/`INSERT` on
`analysis_model_monitoring`; and grant `SELECT`/`INSERT` on the
uploaded-dataset metadata tables. Keep prebuilt-table creation and replacement
privileges on the trusted seeder account.

Private uploads require OIDC. The signed-in owner-to-table mapping is stored
in `DB_NAME`; queryable rows are stored in generated tables in the separate
`UPLOAD_DB_NAME`. New uploads do not retain the original file bytes in MySQL.
Uploads accept CSV, XLSX, and Parquet, and provide validation plus a preview
before import. The upload database account needs `CREATE`, `ALTER`, `DROP`,
`INSERT`, and `SELECT` there. The app defaults to loading at most 100,000 rows
for interactive analysis; users can explicitly opt into loading the whole
table. An admin-only import-history dashboard requires a verified OIDC email
listed in `IMPORT_ADMIN_EMAILS`. The UI does not expose database selection,
table browsing, or connection details.

Configure OIDC and database values in `.streamlit/secrets.toml` or the hosting
platform's secret store. Keep seeder and alert credentials in the trusted
scheduled-import environment, not the public app. Use the provider's registered
redirect URL ending in `/oauth2callback` and keep client credentials and the
cookie secret private. Keep `.env` private; it is excluded from Git and Docker
build contexts. Keep the MySQL service off public ingress and allow connections
only from the app host or its private network.

New experiment history and registered models are stored in MySQL, so they
persist across app restarts and can be shared by multiple app instances.
Existing history in a previous local `experiments.db` is not automatically
migrated.
Monitoring history is also stored in MySQL and scoped to the signed-in user;
anonymous users can compare batches for the current session but cannot persist
their monitoring history. Source rows are never stored; only aggregate metrics
and model/dataset identifiers are retained.
The monitoring workflow accepts a current-batch CSV up to 50 MB and 100,000 rows.

## Test

```bash
pytest -q tests
python -m py_compile \
  multi_domain_analysis_app.py \
  analysis_workflow.py \
  statistical_inference.py \
  timeseries_utils.py \
  causal_analysis.py \
  model_monitoring.py \
  reporting_utils.py \
  app_pages/advanced_workflows.py \
  app_pages/import_history.py \
  app_pages/model_analysis.py \
  app_pages/unsupervised_learning.py \
  data_loader.py \
  dataset_io.py \
  mysql_data.py \
  prebuilt_datasets.py \
  seed_prebuilt_mysql.py \
  scheduled_dataset_import.py \
  import_notifications.py \
  unsupervised_utils.py \
  data_quality_utils.py \
  advanced_modeling_utils.py \
  explainability_utils.py \
  mlops_utils.py \
  model_utils.py \
  usability_utils.py
```

## Docker

```bash
docker compose up --build
```

The application is available at `http://localhost:8501`. Container health is exposed at `/_stcore/health`.

See [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Cloud and Azure Container Apps instructions.

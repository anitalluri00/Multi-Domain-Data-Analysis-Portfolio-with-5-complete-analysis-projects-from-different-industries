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
- Permutation importance, SHAP, PDP, interaction, and fairness reports
- Cross-validation and held-out test metrics, with calibration-set regression intervals
- HTML, PDF, CSV, JSON, and reproducibility ZIP exports
- MySQL-backed experiment history, model registry, and authenticated owner-scoped
  private CSV uploads
- Docker, Docker Compose, Streamlit, and Azure Container Apps deployment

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
`analysis_model_version_counters`; and grant `SELECT`/`INSERT` on the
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

## Test

```bash
pytest -q tests
python -m py_compile \
  multi_domain_analysis_app.py \
  data_loader.py \
  mysql_data.py \
  prebuilt_datasets.py \
  seed_prebuilt_mysql.py \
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

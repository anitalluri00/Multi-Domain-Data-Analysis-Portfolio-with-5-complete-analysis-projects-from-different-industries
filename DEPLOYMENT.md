# Deployment guide

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python seed_prebuilt_mysql.py
streamlit run multi_domain_analysis_app.py
```

Open `http://localhost:8501`.

## Docker

```bash
docker compose up --build
```

Stop the service with:

```bash
docker compose down
```

The container health endpoint is `/_stcore/health`. Kaggle credentials should be stored in environment variables or Streamlit secrets, never in the repository.

## Private MySQL prebuilt datasets

The public app does not expose a MySQL browser or accept client-selected SQL
tables. An operator imports the curated data from a trusted backend environment:

1. Create the private databases named by `DB_NAME` and `UPLOAD_DB_NAME`.
   Configure `DB_HOST`, `DB_PORT`, `SEED_DB_USER`, and `SEED_DB_PASSWORD` for a
   trusted account that can create/replace curated tables and initialize the
   application tables.
2. Run `python seed_prebuilt_mysql.py --dry-run` to validate all supported
   files and review schemas/key candidates. Then run
   `python seed_prebuilt_mysql.py` after configuring any stable key columns in
   the registry. Re-run the seeder when upgrading to create new application
   metadata tables such as `analysis_model_monitoring`. Each CSV, XLSX, or
   Parquet file is imported to its own table.
   The importer streams in chunks and caps each file at 500 MB and 5 million
   rows. It also migrates legacy uploaded CSV blobs into `UPLOAD_DB_NAME`.
3. Configure the app with `DB_HOST`, `DB_NAME`, `DB_PORT`, `DB_USER`, and
   `DB_PASSWORD`. Grant the app account `SELECT` on the configured prebuilt tables;
   `SELECT`, `INSERT`, and `UPDATE` on `analysis_dataset_imports` and
   `analysis_prebuilt_dataset_tables`; `SELECT`, `INSERT`, and `UPDATE` on `analysis_experiments`,
   `analysis_model_registry`, and `analysis_model_version_counters`; `SELECT`
   and `INSERT` on `analysis_model_monitoring`; and
   `SELECT` and `INSERT` on `analysis_uploaded_datasets` and
   `analysis_uploaded_dataset_tables`. Do not grant this account DDL access to
   `DB_NAME`.
4. Configure `UPLOAD_DB_NAME`, `UPLOAD_DB_USER`, and `UPLOAD_DB_PASSWORD` for
   the upload schema. Grant that upload account `CREATE`, `ALTER`, `DROP`,
   `INSERT`, and `SELECT` on `UPLOAD_DB_NAME` only. Keep the upload database
   separate from `DB_NAME`; curated tables remain protected from upload DDL.

Register curated datasets in `PREBUILT_DATASETS` in `prebuilt_datasets.py`.
Every supported file found in the downloaded dataset is validated, profiled,
and written to its own table. Configure `key_columns` for a shared schema or
`file_key_columns` for per-file keys. Keyed imports insert new rows, update
changed rows, and delete rows absent from the source snapshot. Run
`python seed_prebuilt_mysql.py --dry-run` to print inferred types and suggested
key columns; candidates are not used unless explicitly configured. Without
reviewed keys, the importer atomically replaces the whole table, preserving
duplicate rows. Compatible schema changes add nullable columns or widen types;
removed columns and changed keys require a trusted refresh.

Import history records read/insert/update/delete/reject counts, source file, and
errors for curated imports and user uploads. Optional notifications use
`IMPORT_ALERT_WEBHOOK_URL` and SMTP settings
(`IMPORT_SMTP_HOST`, `IMPORT_SMTP_PORT`, `IMPORT_SMTP_USER`,
`IMPORT_SMTP_PASSWORD`, `IMPORT_SMTP_FROM`, `IMPORT_ALERT_EMAILS`). Validation
reject reports contain row numbers and issue codes, not source values, and are
written to `IMPORT_REPORT_DIR` (default `import_reports`).
For uploads, set notification values as app environment variables or Streamlit
secrets; for scheduled imports, set them in the trusted scheduler environment.

For daily scheduled imports on a trusted host, use `scheduled_dataset_import.py`
with that host's scheduler. It uses a MySQL advisory lock to prevent overlapping
scheduled jobs. Example cron entry:

```cron
0 2 * * * cd /path/to/project && .venv/bin/python scheduled_dataset_import.py >> ~/dataset-import.log 2>&1
```

Keep app credentials in the hosting platform's secret store, not in source
control. Keep seeding credentials only in the trusted one-time import
environment; never add them to the public app. Do not expose MySQL on public
ingress; restrict its firewall or private endpoint to the application
host/network. The network configuration is provider-specific and must be
completed for the chosen hosting platform.

## Authenticated private CSV uploads

The upload section uses Streamlit's OIDC authentication. Configure one OIDC
provider in Streamlit secrets (do not commit these values):

```toml
[auth]
redirect_uri = "https://your-app.example.com/oauth2callback"
cookie_secret = "generate-a-long-random-secret"
client_id = "provider-client-id"
client_secret = "provider-client-secret"
server_metadata_url = "https://your-provider/.well-known/openid-configuration"
```

Register the exact redirect URI with the identity provider. For local
development, use `http://localhost:8501/oauth2callback`. The app derives a
private owner ID from the provider's issuer and subject claims; it does not
accept a user-supplied owner ID. Metadata and the owner-to-table mapping are
stored in `analysis_uploaded_datasets` and
`analysis_uploaded_dataset_tables` in `DB_NAME`. New uploads retain only the
metadata and mapping; the original file bytes are not retained. Each upload's
queryable rows are stored in a generated SQL table in the separate
`UPLOAD_DB_NAME` database.
The app uses `UPLOAD_DB_USER`/`UPLOAD_DB_PASSWORD` for those tables; grant that
account `CREATE`, `ALTER`, `DROP`, `INSERT`, and `SELECT` only on the upload
database. Uploads accept CSV, XLSX, and Parquet, with preview and validation
before import. Limits are 500 MB and 5 million rows; Streamlit and the hosting
platform must have enough memory and request capacity. The app loads at most
100,000 rows for analysis by default, while the full dataset remains in MySQL.
An admin-only import-history dashboard requires a verified OIDC email in
`IMPORT_ADMIN_EMAILS`. Running the trusted seeder migrates existing blob-only
uploads.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a Streamlit Community Cloud app.
3. Set the main file to `multi_domain_analysis_app.py`.
4. Add required secrets under the app's **Secrets** settings.
5. Add the OIDC `[auth]` settings shown above if private uploads are needed.
6. Add verified admin emails to `IMPORT_ADMIN_EMAILS` if the import dashboard
   is needed. Grant the runtime account `SELECT` on `analysis_dataset_imports`
   and `analysis_prebuilt_dataset_tables`.
7. Seed the private MySQL tables from a trusted backend, then verify the app
   can load the curated datasets.

Run `seed_prebuilt_mysql.py` from a trusted machine that can reach both Kaggle
and the private MySQL host before publishing the app. Add only the app's
runtime database credentials to Streamlit secrets:

```toml
DB_HOST = "private-mysql-host"
DB_NAME = "analytics"
DB_USER = "app_runtime"
DB_PASSWORD = "replace-with-secret"
DB_PORT = 3306
UPLOAD_DB_NAME = "analytics_uploads"
UPLOAD_DB_USER = "upload_runtime"
UPLOAD_DB_PASSWORD = "replace-with-upload-secret"
IMPORT_ADMIN_EMAILS = "admin@example.com"
```

Keep `SEED_DB_USER` and `SEED_DB_PASSWORD` on the trusted seeding machine/job,
not in the public app's secrets. Configure MySQL firewall/private networking
to allow only the app host. New experiment history and registered models are
stored in MySQL. Existing records in a previous local SQLite store are not
automatically migrated.

## Azure Container Apps

Build and push an image to Azure Container Registry:

```bash
az acr build \
  --registry <registry-name> \
  --image multi-domain-analysis:<tag> \
  .
```

Create the Container App:

```bash
az containerapp up \
  --name multi-domain-analysis \
  --resource-group <resource-group> \
  --environment <environment-name> \
  --ingress external \
  --target-port 8501 \
  --image <registry-name>.azurecr.io/multi-domain-analysis:<tag>
```

Configure secrets in Container Apps rather than `Dockerfile` or source code:

```bash
az containerapp secret set \
  --name multi-domain-analysis \
  --resource-group <resource-group> \
  --secrets kaggle-username=<username> kaggle-key=<key>
```

For private MySQL, put the app's runtime `DB_USER` and `DB_PASSWORD` in
Container Apps secrets, and connect through a private endpoint/VNet. Do not
enable public MySQL access. Run the seeder as a separate trusted operation with
the higher-privilege `SEED_DB_USER` and `SEED_DB_PASSWORD`; do not give those
credentials to the public app. If private CSV uploads are enabled, also
configure `UPLOAD_DB_NAME`, `UPLOAD_DB_USER`, and `UPLOAD_DB_PASSWORD` as app
settings/secrets, using a separate database and an upload account restricted to
that database. Configure `IMPORT_ADMIN_EMAILS` as an app setting if the
admin-only import history page is required. Keep webhook and SMTP alert
credentials on the trusted scheduled-import host, not in the public app.

Experiment history and registered models use the configured private MySQL
database. Configure secrets in Container Apps rather than `Dockerfile` or
source code, and ensure the application has an Azure-managed identity.

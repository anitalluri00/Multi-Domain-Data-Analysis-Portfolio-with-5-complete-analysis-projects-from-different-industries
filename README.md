# AutoML and data diagnostics studio

This repository is one reusable Streamlit studio for dataset profiling,
preprocessing, model evaluation, explainability, and experiment tracking. It is
not a bundle of five pre-authored industry case studies: the included Kaggle
datasets are examples that users can analyze interactively.

## Features

- CSV, Excel, Parquet, ZIP, and Kaggle dataset ingestion
- Automatic type and target detection
- Manual target, feature, imputation, date, and cardinality controls
- Data profiles, readiness scores, drift checks, and train/test previews
- Duplicate removal and IQR outlier handling
- Randomized and grid hyperparameter tuning
- XGBoost, LightGBM, Random Forest, Gradient Boosting, and baseline models
- Permutation importance, SHAP, PDP, interaction, and fairness reports
- Cross-validation and held-out test metrics, with calibration-set regression intervals
- HTML, PDF, CSV, JSON, and reproducibility ZIP exports
- SQLite experiment and model registry (persistent in Docker Compose through a named volume)
- Docker, Docker Compose, Streamlit, and Azure Container Apps deployment

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run multi_domain_analysis_app.py
```

Open `http://localhost:8501`.

To load data from MySQL, set `DB_HOST`, `DB_USER`, `DB_PASSWORD`, and `DB_PORT`
in `.env`. `DB_NAME` is optional: leave it blank to browse accessible
non-system databases on that server. Choose **MySQL**, connect, select a
database, list its tables, and load a table preview. The MySQL account only sees
databases and tables it has permission to access; ask your database
administrator to grant the required permissions. Keep `.env` private; it is
excluded from Git and Docker build contexts. For Docker Compose, the same `.env`
values are passed to the container.

Local runs store experiment history in `experiments.db` by default. Set
`EXPERIMENT_DB_PATH` to choose another location. Docker Compose stores the
database in its `experiment_data` named volume; `docker compose down -v`
deletes that volume and its history.

## Test

```bash
pytest -q tests
python -m py_compile \
  multi_domain_analysis_app.py \
  data_loader.py \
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

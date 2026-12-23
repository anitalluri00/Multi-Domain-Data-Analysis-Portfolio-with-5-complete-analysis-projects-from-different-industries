import pandas as pd
import pytest

import import_notifications
import scheduled_dataset_import
import seed_prebuilt_mysql


def test_seed_imports_each_registered_dataset_with_import_account(monkeypatch, tmp_path):
    finance_path = tmp_path / "finance"
    education_path = tmp_path / "education"
    finance_path.mkdir()
    education_path.mkdir()
    (finance_path / "z_later.csv").write_text("value\n2\n", encoding="utf-8")
    (finance_path / "a_first.csv").write_text("value\n1\n", encoding="utf-8")
    (education_path / "papers.csv").write_text("value\n3\n", encoding="utf-8")
    captured = {}

    monkeypatch.setattr(seed_prebuilt_mysql, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "initialize_mysql_application_tables",
        lambda config: captured.update(schema_config=config),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "download_kaggle_dataset",
        lambda key: str(finance_path if key == "public/finance" else education_path),
    )
    import_ids = iter((1, 2, 3))
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "start_dataset_import",
        lambda config, dataset_name, table_name, source_file=None: (
            captured.setdefault("source_files", []).append(source_file)
            or next(import_ids)
        ),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "finish_dataset_import",
        lambda config, import_id, **values: captured.setdefault(
            "import_results", []
        ).append((import_id, values)),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "list_unmapped_uploaded_datasets",
        lambda config: [],
    )
    monkeypatch.setattr(seed_prebuilt_mysql, "send_import_alert", lambda event: [])
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "_profile_dataset_file",
        lambda path, dataset: seed_prebuilt_mysql.DatasetProfile(
            columns=["value"],
            mysql_types=["BIGINT"],
            rows=1,
            sample=pd.DataFrame({"value": [1]}),
            reject_count=0,
            reject_details=[],
        ),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "PREBUILT_DATASETS",
        {
            "Finance": {
                "key": "public/finance",
                "table": "prebuilt_finance",
            },
            "Education": {
                "key": "public/education",
                "table": "prebuilt_education",
            },
        },
    )

    def store(config, table_name, chunks, columns, mysql_types, **kwargs):
        captured["config"] = config
        captured.setdefault("stored_tables", []).append(table_name)
        dataframe = pd.concat(list(chunks), ignore_index=True)
        captured.setdefault("dataframes", []).append(dataframe)
        return len(dataframe)

    monkeypatch.setattr(seed_prebuilt_mysql, "replace_streamed_table", store)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "record_prebuilt_dataset_table",
        lambda *args: None,
    )
    monkeypatch.setenv("DB_HOST", "mysql.internal")
    monkeypatch.setenv("DB_NAME", "analytics")
    monkeypatch.setenv("DB_USER", "app_runtime")
    monkeypatch.setenv("DB_PASSWORD", "runtime-password")
    monkeypatch.setenv("SEED_DB_USER", "dataset_importer")
    monkeypatch.setenv("SEED_DB_PASSWORD", "import-password")

    seed_prebuilt_mysql.seed_prebuilt_datasets()

    assert captured["config"]["user"] == "dataset_importer"
    assert captured["config"]["password"] == "import-password"
    assert captured["schema_config"] == captured["config"]
    assert captured["stored_tables"][0] == "prebuilt_finance"
    assert captured["stored_tables"][1].startswith("prebuilt_finance_z_later_")
    assert captured["stored_tables"][2] == "prebuilt_education"
    assert [
        dataframe.to_dict(orient="records")
        for dataframe in captured["dataframes"]
    ] == [[{"value": "1"}], [{"value": "2"}], [{"value": "3"}]]
    assert [values["status"] for _, values in captured["import_results"]] == [
        "succeeded",
        "succeeded",
        "succeeded",
    ]
    assert [values["rows_inserted"] for _, values in captured["import_results"]] == [1, 1, 1]
    assert captured["source_files"] == [
        "a_first.csv",
        "z_later.csv",
        "papers.csv",
    ]


def test_read_dataset_csv_rejects_duplicate_original_headers(tmp_path):
    csv_file = tmp_path / "duplicate_headers.csv"
    csv_file.write_text("value,value\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unique, non-empty"):
        seed_prebuilt_mysql._read_dataset_csv(csv_file, "Finance")


def test_read_dataset_csv_rejects_blank_headers(tmp_path):
    csv_file = tmp_path / "blank_header.csv"
    csv_file.write_text(",value\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unique, non-empty"):
        seed_prebuilt_mysql._read_dataset_csv(csv_file, "Finance")


def test_read_dataset_csv_infers_iso_date_and_decimal_types(tmp_path):
    csv_file = tmp_path / "typed.csv"
    csv_file.write_text(
        "created,amount\n2025-01-02,123456789012345.67\n2025-01-03,0.01\n",
        encoding="utf-8",
    )

    dataframe = seed_prebuilt_mysql._read_dataset_csv(csv_file, "Finance")

    assert dataframe.iloc[0]["created"].isoformat() == "2025-01-02T00:00:00"
    assert str(dataframe.iloc[0]["amount"]) == "123456789012345.67"


def test_seed_records_failure_and_raises_after_attempting_dataset(monkeypatch, tmp_path):
    results = []
    monkeypatch.setattr(seed_prebuilt_mysql, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "initialize_mysql_application_tables",
        lambda config: None,
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "PREBUILT_DATASETS",
        {"Finance": {"key": "public/finance", "table": "prebuilt_finance"}},
    )
    monkeypatch.setattr(seed_prebuilt_mysql, "download_kaggle_dataset", lambda key: str(tmp_path))
    monkeypatch.setattr(seed_prebuilt_mysql, "start_dataset_import", lambda *args: 21)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "finish_dataset_import",
        lambda config, import_id, **values: results.append(values),
    )
    monkeypatch.setattr(seed_prebuilt_mysql, "list_unmapped_uploaded_datasets", lambda config: [])
    monkeypatch.setenv("DB_HOST", "mysql.internal")
    monkeypatch.setenv("DB_NAME", "analytics")
    monkeypatch.setenv("SEED_DB_USER", "dataset_importer")
    monkeypatch.setenv("SEED_DB_PASSWORD", "import-password")

    with pytest.raises(RuntimeError, match="Finance"):
        seed_prebuilt_mysql.seed_prebuilt_datasets()

    assert results == [
        {
            "status": "failed",
            "rows_read": 0,
            "rows_inserted": 0,
            "error_message": (
                "RuntimeError: No supported CSV, XLSX, or Parquet files found "
                "for Finance."
            ),
        }
    ]


def test_migrate_legacy_upload_creates_physical_table_and_metadata(monkeypatch):
    captured = {}
    uploaded = {
        "id": "89a60f5a-2db0-4df9-a58e-0c8e736e56c0",
        "owner_id": "owner-hash",
        "dataset_name": "Private transactions",
        "file_name": "transactions.csv",
        "content": b"date,amount\n2025-01-02,12.35\n",
    }

    monkeypatch.setattr(seed_prebuilt_mysql, "start_dataset_import", lambda *args: 31)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "replace_prebuilt_table",
        lambda config, table, dataframe: captured.update(
            database=config["database"],
            table=table,
            dataframe=dataframe,
        ) or len(dataframe),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "register_uploaded_dataset_table",
        lambda config, dataset_id, owner_id, database_name, table_name: captured.update(
            registered=(dataset_id, owner_id, database_name, table_name),
        ),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "finish_dataset_import",
        lambda config, import_id, **values: captured.update(import_result=values),
    )

    failures = seed_prebuilt_mysql.migrate_legacy_uploaded_datasets(
        {"database": "analytics"},
        {"database": "uploads"},
        [uploaded],
    )

    assert failures == []
    assert captured["database"] == "uploads"
    assert captured["table"] == "upload_89a60f5a2db04df9a58e0c8e736e56c0"
    assert captured["registered"] == (
        uploaded["id"],
        "owner-hash",
        "uploads",
        captured["table"],
    )
    assert captured["dataframe"].iloc[0]["date"].isoformat() == "2025-01-02T00:00:00"
    assert captured["import_result"]["status"] == "succeeded"


def test_dry_run_reports_candidate_keys_without_database_access(
    monkeypatch,
    tmp_path,
    capsys,
):
    source = tmp_path / "finance.csv"
    source.write_text("transaction_id,amount\n1,10.25\n2,20.50\n", encoding="utf-8")
    monkeypatch.setattr(seed_prebuilt_mysql, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "PREBUILT_DATASETS",
        {
            "Finance": {
                "key": "public/finance",
                "table": "prebuilt_finance",
            }
        },
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "download_kaggle_dataset",
        lambda key: str(tmp_path),
    )
    monkeypatch.setattr(
        seed_prebuilt_mysql,
        "start_dataset_import",
        lambda *args: pytest.fail("dry-run must not write import history"),
    )

    seed_prebuilt_mysql.seed_prebuilt_datasets(dry_run=True)

    output = capsys.readouterr().out
    assert "2 rows" in output
    assert "candidate keys requiring review=['transaction_id']" in output


def test_send_import_alert_posts_json_webhook(monkeypatch):
    class Response:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    captured = {}
    monkeypatch.setenv("IMPORT_ALERT_WEBHOOK_URL", "https://alerts.example/hook")
    monkeypatch.delenv("IMPORT_SMTP_HOST", raising=False)
    monkeypatch.setattr(
        import_notifications.urllib.request,
        "urlopen",
        lambda request, timeout: captured.update(
            url=request.full_url,
            body=request.data,
            timeout=timeout,
        ) or Response(),
    )

    failures = seed_prebuilt_mysql.send_import_alert(
        {"status": "succeeded", "dataset": "Finance"}
    )

    assert failures == []
    assert captured["url"] == "https://alerts.example/hook"
    assert '"dataset": "Finance"' in captured["body"].decode("utf-8")
    assert captured["timeout"] == 10


def test_send_import_alert_accepts_streamlit_settings(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    captured = {}
    monkeypatch.delenv("IMPORT_ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("IMPORT_SMTP_HOST", raising=False)
    monkeypatch.setattr(
        import_notifications.urllib.request,
        "urlopen",
        lambda request, timeout: captured.update(url=request.full_url) or Response(),
    )

    failures = import_notifications.send_import_alert(
        {"status": "succeeded", "dataset": "Finance"},
        {"IMPORT_ALERT_WEBHOOK_URL": "https://alerts.example/from-secrets"},
    )

    assert failures == []
    assert captured["url"] == "https://alerts.example/from-secrets"


def test_scheduled_import_uses_mysql_lock(monkeypatch):
    class Cursor:
        def __init__(self):
            self.queries = []

        def execute(self, query, parameters):
            self.queries.append((query, parameters))

        def fetchone(self):
            return (1,)

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.closed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            pass

        def close(self):
            self.closed = True

    connection = Connection()
    ran = []
    monkeypatch.setattr(scheduled_dataset_import, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        scheduled_dataset_import,
        "_connect",
        lambda config: connection,
    )
    monkeypatch.setattr(
        scheduled_dataset_import,
        "seed_prebuilt_datasets",
        lambda: ran.append(True),
    )
    monkeypatch.setenv("DB_HOST", "mysql.internal")
    monkeypatch.setenv("DB_NAME", "analytics")
    monkeypatch.setenv("SEED_DB_USER", "importer")
    monkeypatch.setenv("SEED_DB_PASSWORD", "secret")

    scheduled_dataset_import.main()

    assert ran == [True]
    assert connection.closed
    assert [query for query, _ in connection._cursor.queries] == [
        "SELECT GET_LOCK(%s, 0)",
        "SELECT RELEASE_LOCK(%s)",
    ]

import re
from decimal import Decimal

import pandas as pd
import pytest  # type: ignore

import import_notifications
import mysql_data


def test_get_mysql_config_requires_server_credentials():
    with pytest.raises(ValueError, match="DB_PASSWORD"):
        mysql_data.get_mysql_config({
            "DB_HOST": "localhost",
            "DB_USER": "analyst",
        })


def test_get_mysql_config_allows_database_to_be_omitted():
    config = mysql_data.get_mysql_config({
        "DB_HOST": "localhost",
        "DB_USER": "analyst",
        "DB_PASSWORD": "secret",
    })

    assert config == {
        "host": "localhost",
        "user": "analyst",
        "password": "secret",
        "port": 3306,
    }


def test_get_mysql_config_can_require_database_name():
    with pytest.raises(ValueError, match="DB_NAME"):
        mysql_data.get_mysql_config(
            {
                "DB_HOST": "localhost",
                "DB_USER": "analyst",
                "DB_PASSWORD": "secret",
            },
            require_database=True,
        )


def test_get_mysql_config_parses_port():
    config = mysql_data.get_mysql_config({
        "DB_HOST": "localhost",
        "DB_USER": "analyst",
        "DB_PASSWORD": " secret ",
        "DB_NAME": "analytics",
        "DB_PORT": "3307",
    })

    assert config == {
        "host": "localhost",
        "user": "analyst",
        "password": " secret ",
        "database": "analytics",
        "port": 3307,
    }


def test_load_mysql_table_quotes_identifiers_and_closes_connection(monkeypatch):
    class Cursor:
        description = [("column",), ("__dataset_key_hash",)]

        def execute(self, query):
            self.query = query

        def fetchall(self):
            return [(1, b"private-key-hash")]

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    result = mysql_data.load_mysql_table(
        {"database": "data`base"},
        "table`name",
    )

    assert isinstance(result, pd.DataFrame)
    assert result.to_dict(orient="records") == [{"column": 1}]
    assert connection._cursor.query == (
        "SELECT * FROM `data``base`.`table``name`"
    )
    assert connection._cursor.closed
    assert connection.closed


def test_replace_prebuilt_table_batches_and_atomically_replaces(monkeypatch):
    class Cursor:
        def __init__(self):
            self.executed = []
            self.batches = []
            self.closed = False

        def execute(self, query, parameters=None):
            self.executed.append((query, parameters))

        def fetchone(self):
            return ("existing",)

        def executemany(self, query, rows):
            self.batches.append((query, rows))

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.commits = 0
            self.closed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.commits += 1

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)
    dataframe = pd.DataFrame({"amount": [1.5, None, 3.0], "label": ["a", "b", "c"]})

    row_count = mysql_data.replace_prebuilt_table(
        {"database": "analytics"},
        "prebuilt_finance",
        dataframe,
        batch_size=2,
    )

    assert row_count == 3
    assert len(connection._cursor.batches) == 2
    assert connection._cursor.batches[0][1] == [(1.5, "a"), (None, "b")]
    create_statement = next(
        query
        for query, _ in connection._cursor.executed
        if query.startswith("CREATE TABLE")
    )
    assert "`amount` DOUBLE NULL" in create_statement
    assert "`label` LONGTEXT NULL" in create_statement
    assert any(
        query.startswith("RENAME TABLE `prebuilt_finance`")
        for query, _ in connection._cursor.executed
    )
    assert connection._cursor.closed
    assert connection.closed


def test_mysql_column_type_maps_supported_pandas_dtypes():
    cases = (
        (pd.Series([True]), "BOOLEAN"),
        (pd.Series([1], dtype="int64"), "BIGINT"),
        (pd.Series([1.5]), "DOUBLE"),
        (pd.Series([Decimal("1.25")]), "DECIMAL(3, 2)"),
        (pd.Series(pd.to_datetime(["2025-01-01"])), "DATETIME"),
        (pd.Series(["text"]), "LONGTEXT"),
    )

    for series, expected_type in cases:
        assert mysql_data._mysql_column_type(series) == expected_type


def test_prepare_mysql_dataframe_infers_iso_dates_and_exact_decimals():
    dataframe = mysql_data.prepare_mysql_dataframe(
        pd.DataFrame(
            {
                "created": ["2025-01-02", "2025-01-03", ""],
                "amount": ["123456789012345.67", "0.01", ""],
                "account": ["0012", "0013", ""],
            }
        )
    )

    assert mysql_data._mysql_column_type(dataframe["created"]) == "DATETIME"
    assert mysql_data._mysql_column_type(dataframe["amount"]) == "DECIMAL(17, 2)"
    assert mysql_data._mysql_column_type(dataframe["account"]) == "LONGTEXT"
    assert dataframe["amount"].iloc[0] == Decimal("123456789012345.67")


def test_validate_mysql_columns_rejects_case_insensitive_duplicates():
    with pytest.raises(ValueError, match="unique, non-empty"):
        mysql_data.validate_mysql_columns(["RecordID", "recordid"])


def test_append_new_prebuilt_rows_creates_table_and_hashes_unique_rows(monkeypatch):
    class Cursor:
        def execute(self, query, parameters):
            self.query = query

        def fetchone(self):
            return None

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            pass

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)
    captured = {}
    monkeypatch.setattr(
        mysql_data,
        "replace_prebuilt_table",
        lambda config, table, dataframe, batch_size: captured.update(
            table=table,
            dataframe=dataframe,
        ),
    )
    monkeypatch.setattr(
        mysql_data,
        "_insert_dataset_import_keys",
        lambda config, table, key_schema_hash, row_hashes: captured.update(
            hashes=row_hashes,
        ),
    )
    progress = []

    inserted = mysql_data.append_new_prebuilt_rows(
        {"database": "analytics"},
        "prebuilt_finance",
        pd.DataFrame({"value": [1, 1, 2]}),
        progress_callback=progress.append,
    )

    assert inserted == 2
    assert captured["table"] == "prebuilt_finance"
    assert captured["dataframe"].to_dict(orient="records") == [
        {"value": 1},
        {"value": 2},
    ]
    assert len(captured["hashes"]) == 2
    assert progress == [2]


def test_append_new_prebuilt_rows_skips_known_fingerprints(monkeypatch):
    first_hash = mysql_data._row_fingerprint((1,))

    class CatalogCursor:
        def __init__(self):
            self.query = ""

        def execute(self, query, parameters):
            self.query = query

        def fetchone(self):
            return (1,)

        def fetchall(self):
            if "INFORMATION_SCHEMA.COLUMNS" in self.query:
                return [("value", "bigint")]
            raise AssertionError("Unexpected catalog query")

        def close(self):
            pass

    class BatchCursor:
        def __init__(self):
            self.query = ""
            self.inserted = []

        def execute(self, query, parameters):
            self.query = query

        def fetchall(self):
            return [(first_hash,)]

        def executemany(self, query, rows):
            self.inserted.append((query, rows))

        def close(self):
            pass

    class Connection:
        def __init__(self, cursor):
            self._cursor = cursor
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            pass

    catalog_connection = Connection(CatalogCursor())
    batch_connection = Connection(BatchCursor())
    connections = iter((catalog_connection, batch_connection))
    monkeypatch.setattr(mysql_data, "_connect", lambda config: next(connections))

    inserted = mysql_data.append_new_prebuilt_rows(
        {"database": "analytics"},
        "prebuilt_finance",
        pd.DataFrame({"value": [1, 2]}),
    )

    assert inserted == 1
    assert batch_connection._cursor.inserted[0][1] == [(2,)]
    assert batch_connection._cursor.inserted[1][1][0][2] == mysql_data._row_fingerprint((2,))
    assert batch_connection.committed


def test_append_new_prebuilt_rows_rebuilds_legacy_column_types(monkeypatch):
    class Cursor:
        def __init__(self):
            self.query = ""

        def execute(self, query, parameters):
            self.query = query

        def fetchone(self):
            if "COUNT(*)" in self.query:
                return (0,)
            return (1,)

        def fetchall(self):
            return [("amount", "longtext")]

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            pass

    captured = {}
    monkeypatch.setattr(mysql_data, "_connect", lambda config: Connection())
    monkeypatch.setattr(
        mysql_data,
        "replace_prebuilt_table",
        lambda config, table, dataframe, batch_size: captured.update(
            table=table,
            dataframe=dataframe,
        ),
    )
    monkeypatch.setattr(
        mysql_data,
        "_insert_dataset_import_keys",
        lambda config, table, key_schema_hash, row_hashes: captured.update(
            hashes=row_hashes,
        ),
    )

    inserted = mysql_data.append_new_prebuilt_rows(
        {"database": "analytics"},
        "prebuilt_finance",
        pd.DataFrame({"amount": [Decimal("1.25")]}),
    )

    assert inserted == 1
    assert captured["table"] == "prebuilt_finance"
    assert captured["dataframe"]["amount"].tolist() == [Decimal("1.25")]


def test_reconcile_prebuilt_snapshot_updates_and_deletes_by_key(monkeypatch):
    key_schema_hash = mysql_data._snapshot_key_schema_hash(["id"])

    class Cursor:
        def __init__(self, *, metadata=False):
            self.metadata = metadata
            self.query = ""
            self.executed = []
            self.rowcount = 0

        def execute(self, query, parameters=None):
            self.query = query
            self.executed.append((query, parameters))
            if query.startswith("DELETE target"):
                self.rowcount = 1

        def executemany(self, query, rows):
            self.executed.append((query, rows))

        def fetchone(self):
            if "INFORMATION_SCHEMA.TABLES" in self.query:
                return (1,)
            if "key_schema_hash" in self.query:
                return (key_schema_hash,)
            if self.query.startswith("SELECT COUNT(*)") and "WHERE" in self.query:
                return (1,)
            if self.query.startswith("SELECT COUNT(*)"):
                return (1,)
            return None

        def fetchall(self):
            if "INFORMATION_SCHEMA.COLUMNS" in self.query:
                return [
                    ("id", "bigint"),
                    ("value", "longtext"),
                    ("__dataset_key_hash", "binary(32)"),
                ]
            return []

        def close(self):
            pass

    class Connection:
        def __init__(self, *, metadata=False):
            self._cursor = Cursor(metadata=metadata)
            self.commits = 0

        def cursor(self):
            return self._cursor

        def commit(self):
            self.commits += 1

        def rollback(self):
            pass

        def close(self):
            pass

    connections = [Connection(metadata=True), Connection()]
    connection_iterator = iter(connections)
    monkeypatch.setattr(mysql_data, "_connect", lambda config: next(connection_iterator))

    result = mysql_data.reconcile_prebuilt_snapshot(
        {"database": "analytics"},
        "prebuilt_finance",
        iter([pd.DataFrame({"id": [1, 2], "value": ["changed", "new"]})]),
        ["id", "value"],
        ["BIGINT", "LONGTEXT"],
        ["id"],
        batch_size=10,
    )

    assert result == {
        "rows_read": 2,
        "rows_inserted": 1,
        "rows_updated": 1,
        "rows_deleted": 1,
    }
    statements = "\n".join(query for query, _ in connections[1]._cursor.executed)
    assert "ON DUPLICATE KEY UPDATE" in statements
    assert "DELETE target" in statements
    assert "__dataset_key_hash" in statements


def test_merge_mysql_column_types_only_widens_without_float_precision_loss():
    assert mysql_data.merge_mysql_column_types("BIGINT", "DECIMAL(20, 2)") == (
        "DECIMAL(21, 2)"
    )
    assert mysql_data.merge_mysql_column_types("DECIMAL(18, 2)", "DOUBLE") == "LONGTEXT"


def test_dataset_import_history_records_completion(monkeypatch):
    class Cursor:
        lastrowid = 17
        rowcount = 1

        def __init__(self):
            self.executed = []

        def execute(self, query, parameters):
            self.executed.append((query, parameters))

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.commits = 0

        def cursor(self):
            return self._cursor

        def commit(self):
            self.commits += 1

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            pass

    all_connections = [Connection(), Connection()]
    connections = iter(all_connections)
    monkeypatch.setattr(mysql_data, "_connect", lambda config: next(connections))

    import_id = mysql_data.start_dataset_import(
        {"database": "analytics"},
        "Finance",
        "prebuilt_finance",
        "monthly/data.csv",
    )
    mysql_data.finish_dataset_import(
        {"database": "analytics"},
        import_id,
        status="succeeded",
        rows_read=12,
        rows_inserted=4,
    )

    assert import_id == 17
    assert "analysis_dataset_imports" in all_connections[0]._cursor.executed[0][0]
    assert all_connections[0]._cursor.executed[0][1][2] == "monthly/data.csv"
    assert "UPDATE analysis_dataset_imports" in all_connections[1]._cursor.executed[0][0]
    assert all(connection.commits == 1 for connection in all_connections)


def test_replace_prebuilt_table_creates_when_table_is_missing(monkeypatch):
    class Cursor:
        def __init__(self):
            self.executed = []

        def execute(self, query, parameters=None):
            self.executed.append(query)

        def fetchone(self):
            return None

        def executemany(self, query, rows):
            pass

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def commit(self):
            pass

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            pass

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    mysql_data.replace_prebuilt_table(
        {"database": "analytics"},
        "prebuilt_finance",
        pd.DataFrame({"value": [1]}),
    )

    assert any(
        query.startswith("RENAME TABLE `") and " TO `prebuilt_finance`" in query
        for query in connection._cursor.executed
    )


def test_replace_prebuilt_table_rejects_unsafe_table_name():
    with pytest.raises(ValueError, match="safe identifiers"):
        mysql_data.replace_prebuilt_table(
            {"database": "analytics"},
            "prebuilt_finance; DROP TABLE users",
            pd.DataFrame({"value": [1]}),
        )


def test_list_mysql_tables_binds_database_name_and_closes_connection(monkeypatch):
    class Cursor:
        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def fetchall(self):
            return [("customers",)]

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    tables = mysql_data.list_mysql_tables({"database": "analytics"})

    assert tables == ["customers"]
    assert connection._cursor.parameters == ("analytics",)
    assert connection._cursor.closed
    assert connection.closed


def test_list_mysql_databases_excludes_system_schemas_and_closes_connection(monkeypatch):
    class Cursor:
        def execute(self, query):
            self.query = query

        def fetchall(self):
            return [("analytics",), ("reporting",)]

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            self.closed = True

    connection = Connection()
    connection_config = {}

    def connect(config):
        connection_config.update(config)
        return connection

    monkeypatch.setattr(mysql_data, "_connect", connect)

    databases = mysql_data.list_mysql_databases({
        "host": "localhost",
        "database": "default_schema",
    })

    assert databases == ["analytics", "reporting"]
    assert "database" not in connection_config
    assert "INFORMATION_SCHEMA.SCHEMATA" in connection._cursor.query
    assert "'performance_schema'" in connection._cursor.query
    assert connection._cursor.closed
    assert connection.closed


def test_list_mysql_tables_requires_database():
    with pytest.raises(ValueError, match="Select a database"):
        mysql_data.list_mysql_tables({"host": "localhost"})


def test_initialize_mysql_application_tables_creates_separate_tables(monkeypatch):
    class Cursor:
        def __init__(self):
            self.statements = []

        def execute(self, statement, parameters=None):
            self.statements.append(statement)

        def fetchall(self):
            return [
                ("source_file",),
                ("rows_updated",),
                ("rows_deleted",),
                ("rows_rejected",),
            ]

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            pass

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    mysql_data.initialize_mysql_application_tables({"database": "analytics"})

    statements = "\n".join(connection._cursor.statements)
    assert "analysis_experiments" in statements
    assert "analysis_model_monitoring" in statements
    assert "analysis_model_registry" in statements
    assert "analysis_uploaded_datasets" in statements
    assert "analysis_uploaded_dataset_tables" in statements
    assert "analysis_dataset_imports" in statements
    assert "analysis_dataset_import_keys" in statements
    assert connection.committed
    assert connection._cursor.closed
    assert connection.closed


def test_save_mysql_experiment_uses_bound_values_and_returns_id(monkeypatch):
    class Cursor:
        lastrowid = 42

        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)
    record = {
        "dataset_name": "Finance",
        "target_column": "fraud",
        "task_type": "classification",
        "folds": 5,
        "search_strategy": "grid",
        "scoring_metric": "f1_weighted",
        "leaderboard_json": "[]",
        "metadata_json": "{}",
    }

    experiment_id = mysql_data.save_mysql_experiment(
        {"database": "analytics"},
        record,
    )

    assert experiment_id == 42
    assert "INSERT INTO analysis_experiments" in connection._cursor.query
    assert connection._cursor.parameters[1:] == (
        "Finance",
        "fraud",
        "classification",
        5,
        "grid",
        "f1_weighted",
        "[]",
        "{}",
    )
    assert connection.committed
    assert connection.closed


def test_register_mysql_model_increments_version_and_archives_previous(monkeypatch):
    class Cursor:
        lastrowid = 9

        def __init__(self):
            self.executed = []

        def execute(self, query, parameters):
            self.executed.append((query, parameters))

        def fetchone(self):
            return (3,)

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    model_id, version = mysql_data.register_mysql_model(
        {"database": "analytics"},
        12,
        "Random Forest",
        {"fitted": True},
        "{}",
    )

    assert (model_id, version) == (9, 4)
    assert connection._cursor.executed[0][0].lstrip().startswith(
        "INSERT INTO analysis_model_version_counters"
    )
    assert connection._cursor.executed[-1][0].lstrip().startswith(
        "UPDATE analysis_model_registry"
    )
    assert connection._cursor.executed[-1][1] == ("Random Forest", 9)
    assert connection.committed
    assert connection.closed


def test_load_uploaded_dataset_query_is_scoped_to_owner(monkeypatch):
    class Cursor:
        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def fetchone(self):
            return (
                "dataset-456",
                "Finance",
                "finance.csv",
                "text/csv",
                "2026-01-01",
                b"amount\n12\n",
                "user_uploads",
                "upload_abc123",
            )

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    result = mysql_data.load_uploaded_dataset(
        {"database": "analytics"},
        "user-123",
        "dataset-456",
    )

    assert result["database_name"] == "user_uploads"
    assert result["table_name"] == "upload_abc123"
    assert result["content"] == b"amount\n12\n"
    assert "WHERE d.id = %s AND d.owner_id = %s" in connection._cursor.query
    assert connection._cursor.parameters == ("dataset-456", "user-123")
    assert connection.closed


def test_list_uploaded_datasets_is_scoped_to_owner(monkeypatch):
    class Cursor:
        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def fetchall(self):
            return [
                (
                    "dataset-1",
                    "Finance",
                    "finance.csv",
                    "2026-01-01",
                    "user_uploads",
                    "upload_abc123",
                )
            ]

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()

        def cursor(self):
            return self._cursor

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)

    datasets = mysql_data.list_uploaded_datasets(
        {"database": "analytics"},
        " user-123 ",
    )

    assert datasets == [
        {
            "id": "dataset-1",
            "dataset_name": "Finance",
            "file_name": "finance.csv",
            "created_at": "2026-01-01",
            "database_name": "user_uploads",
            "table_name": "upload_abc123",
        }
    ]
    assert "WHERE d.owner_id = %s" in connection._cursor.query
    assert connection._cursor.parameters == ("user-123",)
    assert connection._cursor.closed
    assert connection.closed


def test_store_uploaded_dataset_persists_owner_and_file_bytes(monkeypatch):
    class Cursor:
        def __init__(self):
            self.executed = []

        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters
            self.executed.append((query, parameters))

        def close(self):
            self.closed = True

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)
    created = {}

    def create_table(config, table_name, dataframe):
        created["table_name"] = table_name
        created["database"] = config["database"]
        created["dataframe"] = dataframe
        return len(dataframe)

    monkeypatch.setattr(mysql_data, "replace_prebuilt_table", create_table)

    dataset_id = mysql_data.store_uploaded_dataset(
        {"database": "analytics"},
        {"database": "user_uploads"},
        " user-123 ",
        "private data",
        "data.csv",
        "text/csv",
        b"amount\n12\n",
        pd.DataFrame({"amount": [12]}),
    )

    assert len(dataset_id) == 36
    assert re.fullmatch(r"upload_[0-9a-f]{32}", created["table_name"])
    assert created["database"] == "user_uploads"
    metadata_query, metadata_parameters = next(
        (query, parameters)
        for query, parameters in connection._cursor.executed
        if "INSERT INTO analysis_uploaded_datasets" in query
    )
    table_query, table_parameters = next(
        (query, parameters)
        for query, parameters in connection._cursor.executed
        if "INSERT INTO analysis_uploaded_dataset_tables" in query
    )
    assert "INSERT INTO analysis_uploaded_dataset_tables" in table_query
    assert "INSERT INTO analysis_uploaded_datasets" in metadata_query
    assert metadata_parameters[0] == dataset_id
    assert metadata_parameters[1:5] == (
        "user-123",
        "private data",
        "data.csv",
        "text/csv",
    )
    assert metadata_parameters[-1] == b"amount\n12\n"
    assert table_parameters[:4] == (
        dataset_id,
        "user-123",
        "user_uploads",
        created["table_name"],
    )
    assert created["dataframe"].to_dict(orient="records") == [{"amount": 12}]
    assert connection.committed
    assert connection.closed


def test_store_uploaded_dataset_requires_owner_id():
    with pytest.raises(ValueError, match="owner ID"):
        mysql_data.store_uploaded_dataset(
            {"database": "analytics"},
            {"database": "user_uploads"},
            " ",
            "dataset",
            "data.csv",
            "text/csv",
            b"value\n1\n",
            pd.DataFrame({"value": [1]}),
        )


def test_store_uploaded_dataset_file_streams_rows_without_retaining_source_bytes(
    monkeypatch,
    tmp_path,
):
    from dataset_io import DatasetProfile

    source = tmp_path / "large.csv"
    source.write_text("record_id,amount\n1,12.25\n", encoding="utf-8")

    class Cursor:
        def __init__(self):
            self.executed = []

        def execute(self, query, parameters):
            self.executed.append((query, parameters))

        def close(self):
            pass

    class Connection:
        def __init__(self):
            self._cursor = Cursor()
            self.committed = False

        def cursor(self):
            return self._cursor

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("Unexpected rollback")

        def close(self):
            pass

    connection = Connection()
    monkeypatch.setattr(mysql_data, "_connect", lambda config: connection)
    captured = {}
    monkeypatch.setattr(
        mysql_data,
        "start_dataset_import",
        lambda config, dataset, table, source_file=None: 23,
    )
    monkeypatch.setattr(
        mysql_data,
        "finish_dataset_import",
        lambda config, import_id, **values: captured.setdefault(
            "import_results", []
        ).append((import_id, values)),
    )
    monkeypatch.setattr(
        import_notifications,
        "send_import_alert",
        lambda event, settings=None: captured.setdefault("alerts", []).append(
            (event, settings)
        )
        or [],
    )
    monkeypatch.setattr(
        mysql_data,
        "replace_streamed_table",
        lambda config, table, chunks, columns, mysql_types: captured.update(
            database=config["database"],
            table=table,
            columns=columns,
            mysql_types=mysql_types,
        ) or 1,
    )
    profile = DatasetProfile(
        columns=["record_id", "amount"],
        mysql_types=["BIGINT", "DECIMAL(4, 2)"],
        rows=1,
        sample=pd.DataFrame({"record_id": [1], "amount": [Decimal("12.25")]}),
        reject_count=0,
        reject_details=[],
    )

    dataset_id = mysql_data.store_uploaded_dataset_file(
        {"database": "analytics"},
        {"database": "user_uploads"},
        "owner-1",
        "large upload",
        source.name,
        "text/csv",
        source,
        profile,
        {"IMPORT_ALERT_EMAILS": "admin@example.com"},
    )

    metadata_parameters = next(
        parameters
        for query, parameters in connection._cursor.executed
        if "INSERT INTO analysis_uploaded_datasets" in query
    )
    assert captured["database"] == "user_uploads"
    assert captured["columns"] == profile.columns
    assert metadata_parameters[0] == dataset_id
    assert metadata_parameters[-1] == b""
    assert connection.committed
    assert captured["import_results"] == [
        (
            23,
            {
                "status": "succeeded",
                "rows_read": 1,
                "rows_inserted": 1,
            },
        )
    ]
    assert captured["alerts"][0][0]["source_file"] == source.name
    assert captured["alerts"][0][1] == {
        "IMPORT_ALERT_EMAILS": "admin@example.com"
    }

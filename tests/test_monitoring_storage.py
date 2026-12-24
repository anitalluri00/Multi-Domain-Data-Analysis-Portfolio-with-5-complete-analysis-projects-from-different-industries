import mysql_data
import pytest


def test_save_monitoring_run_uses_bound_values_and_returns_id(monkeypatch):
    class Cursor:
        lastrowid = 17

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

    run_id = mysql_data.save_mysql_monitoring_run(
        {"database": "analytics"},
        {
            "owner_id": "owner-hash",
            "dataset_name": "sample",
            "model_name": "classifier-v2",
            "reference_rows": 100,
            "current_rows": 25,
            "drift_json": "[]",
            "performance_json": None,
        },
    )

    assert run_id == 17
    assert "INSERT INTO analysis_model_monitoring" in connection._cursor.query
    assert connection._cursor.parameters[1:] == (
        "owner-hash",
        "sample",
        "classifier-v2",
        100,
        25,
        "[]",
        None,
    )
    assert connection.committed
    assert connection.closed


def test_list_monitoring_runs_scopes_history_to_owner(monkeypatch):
    class Cursor:
        description = [
            ("id",),
            ("created_at",),
            ("dataset_name",),
            ("model_name",),
            ("reference_rows",),
            ("current_rows",),
            ("drift_json",),
            ("performance_json",),
        ]

        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def fetchall(self):
            return [(17, "2026-01-01", "sample", "classifier-v2", 100, 25, "[]", None)]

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

    history = mysql_data.list_mysql_monitoring_runs(
        {"database": "analytics"},
        "owner-hash",
        dataset_name="sample",
    )

    assert len(history) == 1
    assert history[0]["id"] == 17
    assert "WHERE owner_id = %s" in connection._cursor.query
    assert connection._cursor.parameters == ("owner-hash", "sample", 50)
    assert connection.closed


def test_monitoring_storage_rejects_missing_owner_scope():
    with pytest.raises(ValueError, match="owner scope"):
        mysql_data.list_mysql_monitoring_runs({"database": "analytics"}, "")

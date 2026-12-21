import pandas as pd
import pytest  # type: ignore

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
        description = [("column",)]

        def execute(self, query):
            self.query = query

        def fetchall(self):
            return [(1,)]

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

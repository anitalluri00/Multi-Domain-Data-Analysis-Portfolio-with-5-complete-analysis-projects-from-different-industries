import os
from collections.abc import Mapping

import pandas as pd


def get_mysql_config(environ: Mapping[str, str] | None = None) -> dict:
    values = os.environ if environ is None else environ
    required = {
        "host": "DB_HOST",
        "user": "DB_USER",
        "password": "DB_PASSWORD",
    }
    config = {
        key: values.get(env_name, "")
        for key, env_name in required.items()
    }
    for key in ("host", "user"):
        config[key] = config[key].strip()
    missing = [
        env_name
        for key, env_name in required.items()
        if not config[key]
    ]
    if missing:
        raise ValueError(f"Set the required MySQL environment variables: {', '.join(missing)}.")

    database = values.get("DB_NAME", "").strip()
    if database:
        config["database"] = database

    try:
        config["port"] = int(values.get("DB_PORT", "3306"))
    except ValueError as exc:
        raise ValueError("DB_PORT must be a valid integer.") from exc

    return config


def _connect(config: Mapping[str, object]):
    try:
        mysql_connector = __import__("mysql.connector", fromlist=["connect"])
    except ImportError as exc:
        raise ImportError(
            "MySQL support is missing. Install it with: pip install mysql-connector-python"
        ) from exc

    return mysql_connector.connect(**config)


def list_mysql_databases(config: Mapping[str, object]) -> list[str]:
    server_config = {key: value for key, value in config.items() if key != "database"}
    connection = _connect(server_config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT SCHEMA_NAME
                FROM INFORMATION_SCHEMA.SCHEMATA
                WHERE LOWER(SCHEMA_NAME) NOT IN (
                    'information_schema',
                    'mysql',
                    'performance_schema',
                    'sys'
                )
                ORDER BY SCHEMA_NAME
                """
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            cursor.close()
    finally:
        connection.close()


def list_mysql_tables(config: Mapping[str, object]) -> list[str]:
    database = config.get("database")
    if not database:
        raise ValueError("Select a database before listing its tables.")

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_TYPE = 'BASE TABLE'
                ORDER BY TABLE_NAME
                """,
                (database,),
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            cursor.close()
    finally:
        connection.close()


def _quote_identifier(identifier: str) -> str:
    return f"`{identifier.replace('`', '``')}`"


def load_mysql_table(config: Mapping[str, object], table_name: str) -> pd.DataFrame:
    database = config.get("database")
    if not database:
        raise ValueError("Select a database before loading a table.")

    query = (
        f"SELECT * FROM {_quote_identifier(str(database))}."
        f"{_quote_identifier(table_name)}"
    )
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]
            return pd.DataFrame(rows, columns=columns)
        finally:
            cursor.close()
    finally:
        connection.close()

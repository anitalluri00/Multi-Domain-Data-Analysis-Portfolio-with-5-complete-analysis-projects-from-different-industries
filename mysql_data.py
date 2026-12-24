import csv
import io
import hashlib
import json
import joblib
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from uuid import uuid4

import pandas as pd


logger = logging.getLogger(__name__)


class MySQLStorageError(RuntimeError):
    pass


def get_mysql_config(
    environ: Mapping[str, str] | None = None,
    *,
    require_database: bool = False,
) -> dict:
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
    if require_database and not database:
        raise ValueError("Set DB_NAME to the private prebuilt-data database.")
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

    try:
        return mysql_connector.connect(**config)
    except mysql_connector.Error as exc:
        raise MySQLStorageError(
            "Unable to connect to the configured MySQL server."
        ) from exc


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


def _validate_table_name(table_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", table_name):
        raise ValueError("MySQL table names must be safe identifiers of at most 64 characters.")


def validate_mysql_columns(columns: Sequence[object]) -> list[str]:
    names = [str(column) for column in columns]
    normalized_names = [name.casefold() for name in names]
    if (
        not names
        or len(set(normalized_names)) != len(names)
        or any(
            not name.strip()
            or len(name) > 64
            or any(ord(character) < 32 or ord(character) == 127 for character in name)
            or name.casefold() == "__dataset_key_hash"
            for name in names
        )
    ):
        raise ValueError(
            "Dataset columns must have unique, non-empty names of at most 64 characters "
            "and must not use reserved internal names."
        )
    return names


def prepare_mysql_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    prepared = dataframe.copy()
    date_pattern = re.compile(
        r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}"
        r"(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    )
    integer_pattern = re.compile(r"[+-]?\d+")
    decimal_pattern = re.compile(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    )

    for column in prepared.columns:
        series = prepared[column]
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue

        raw_values = series.tolist()
        if any(
            not isinstance(value, (str, int, float, bool, Decimal, datetime, date))
            and not _is_missing_scalar(value)
            for value in raw_values
        ):
            continue
        text_values = [
            "" if _is_missing_scalar(value) else str(value).strip()
            for value in raw_values
        ]
        populated = [value for value in text_values if value]
        if not populated:
            prepared[column] = pd.Series(
                [None] * len(series),
                index=series.index,
                dtype=object,
            )
            continue

        converted_values: list[object]
        lowered = [value.casefold() for value in populated]
        if all(value in {"true", "false"} for value in lowered):
            bool_values = iter(value == "true" for value in lowered)
            converted_values = [
                next(bool_values) if value else None
                for value in text_values
            ]
        elif all(date_pattern.fullmatch(value) for value in populated):
            parsed_dates = pd.to_datetime(
                populated,
                format="ISO8601",
                errors="raise",
                utc=True,
            ).tz_convert(None)
            parsed_values = iter(value.to_pydatetime() for value in parsed_dates)
            converted_values = [
                next(parsed_values) if value else None
                for value in text_values
            ]
        elif all(decimal_pattern.fullmatch(value) for value in populated):
            has_leading_zero = any(
                re.fullmatch(r"[+-]?0\d+", value)
                for value in populated
            )
            if has_leading_zero and all(integer_pattern.fullmatch(value) for value in populated):
                continue

            try:
                decimals = [Decimal(value) for value in populated]
            except InvalidOperation:
                continue
            if all(value == value.to_integral_value() for value in decimals):
                integer_values = [int(value) for value in decimals]
                if all(-(2**63) <= value < 2**63 for value in integer_values):
                    numeric_values = iter(integer_values)
                else:
                    numeric_values = iter(decimals)
            else:
                numeric_values = iter(decimals)
            converted_values = [
                next(numeric_values) if value else None
                for value in text_values
            ]
        else:
            continue

        prepared[column] = pd.Series(
            converted_values,
            index=series.index,
            dtype=object,
        )

    return prepared


def prepare_mysql_csv(file_bytes: bytes, max_rows: int) -> pd.DataFrame:
    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("CSV file content must be non-empty bytes.")
    if max_rows < 1:
        raise ValueError("max_rows must be greater than zero.")

    with io.TextIOWrapper(io.BytesIO(file_bytes), encoding="utf-8-sig") as source:
        header = next((row for row in csv.reader(source) if row), None)
    if header is None:
        raise ValueError("CSV file must include a header row.")
    validate_mysql_columns(header)

    dataframe = pd.read_csv(
        io.BytesIO(file_bytes),
        dtype=str,
        keep_default_na=False,
        nrows=max_rows + 1,
    )
    if dataframe.empty:
        raise ValueError("CSV file must include at least one data row.")
    validate_mysql_columns(dataframe.columns)
    if len(dataframe) > max_rows:
        raise ValueError(f"CSV file exceeds the {max_rows:,}-row limit.")
    return prepare_mysql_dataframe(dataframe)


def _mysql_decimal_type(values: Sequence[Decimal]) -> str:
    scale = max(max(0, -value.as_tuple().exponent) for value in values)
    integer_digits = max(
        max(0, len(value.as_tuple().digits) + value.as_tuple().exponent)
        for value in values
    )
    precision = max(1, integer_digits + scale)
    if precision > 65 or scale > 30:
        raise ValueError("A decimal column exceeds MySQL DECIMAL precision limits.")
    return f"DECIMAL({precision}, {scale})"


def _mysql_column_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "DATETIME"
    values = [value for value in series.tolist() if not _is_missing_scalar(value)]
    if values and all(isinstance(value, bool) for value in values):
        return "BOOLEAN"
    if values and all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return "BIGINT"
    if values and all(isinstance(value, Decimal) for value in values):
        return _mysql_decimal_type(values)
    if values and all(isinstance(value, (date, datetime)) for value in values):
        return "DATETIME"
    return "LONGTEXT"


def merge_mysql_column_types(current: str | None, incoming: str) -> str:
    if current is None or current == incoming:
        return incoming
    if current == "LONGTEXT" or incoming == "LONGTEXT":
        return "LONGTEXT"
    numeric_types = {"BOOLEAN": 0, "BIGINT": 1, "DECIMAL": 2, "DOUBLE": 3}
    current_name = current.split("(", 1)[0].upper()
    incoming_name = incoming.split("(", 1)[0].upper()
    if current_name not in numeric_types or incoming_name not in numeric_types:
        return "LONGTEXT"
    if current_name == incoming_name == "DOUBLE":
        return "DOUBLE"
    if "DOUBLE" in {current_name, incoming_name}:
        return "LONGTEXT"
    if current_name != "DECIMAL" and incoming_name != "DECIMAL":
        return max((current_name, incoming_name), key=numeric_types.__getitem__)
    if current_name != "DECIMAL":
        current = "DECIMAL(19, 0)" if current_name == "BIGINT" else "DECIMAL(1, 0)"
    if incoming_name != "DECIMAL":
        incoming = "DECIMAL(19, 0)" if incoming_name == "BIGINT" else "DECIMAL(1, 0)"
    current_precision, current_scale = (
        int(part.strip()) for part in current[8:-1].split(",")
    )
    incoming_precision, incoming_scale = (
        int(part.strip()) for part in incoming[8:-1].split(",")
    )
    scale = max(current_scale, incoming_scale)
    integer_digits = max(
        current_precision - current_scale,
        incoming_precision - incoming_scale,
    )
    precision = integer_digits + scale
    if precision > 65 or scale > 30:
        return "LONGTEXT"
    return f"DECIMAL({precision}, {scale})"


def _mysql_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if hasattr(value, "item"):
        return value.item()
    return value


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    try:
        return bool(missing)
    except (TypeError, ValueError):
        return False


def replace_prebuilt_table(
    config: Mapping[str, object],
    table_name: str,
    dataframe: pd.DataFrame,
    batch_size: int = 1000,
) -> int:
    database = config.get("database")
    if not database:
        raise ValueError("Set DB_NAME before importing prebuilt datasets.")
    _validate_table_name(table_name)
    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("Cannot store an empty prebuilt dataset.")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    columns = validate_mysql_columns(dataframe.columns)

    suffix = uuid4().hex[:12]
    staging_table = f"_{table_name[:40]}_stage_{suffix}"
    backup_table = f"_{table_name[:40]}_previous_{suffix}"
    quoted_table = _quote_identifier(table_name)
    quoted_staging = _quote_identifier(staging_table)
    quoted_backup = _quote_identifier(backup_table)
    quoted_columns = ", ".join(_quote_identifier(column) for column in columns)
    column_definitions = ", ".join(
        f"{_quote_identifier(column)} {_mysql_column_type(dataframe.iloc[:, index])} NULL"
        for index, column in enumerate(columns)
    )
    placeholders = ", ".join(["%s"] * len(columns))
    insert_query = (
        f"INSERT INTO {quoted_staging} ({quoted_columns}) "
        f"VALUES ({placeholders})"
    )

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(f"DROP TABLE IF EXISTS {quoted_staging}")
            cursor.execute(
                f"CREATE TABLE {quoted_staging} ({column_definitions}) "
                "ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4"
            )

            for start in range(0, len(dataframe), batch_size):
                batch = dataframe.iloc[start : start + batch_size]
                rows = [
                    tuple(_mysql_value(value) for value in row)
                    for row in batch.itertuples(index=False, name=None)
                ]
                cursor.executemany(insert_query, rows)
                connection.commit()

            cursor.execute(
                """
                SELECT 1
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (database, table_name),
            )
            table_exists = cursor.fetchone() is not None
            if table_exists:
                cursor.execute(f"DROP TABLE IF EXISTS {quoted_backup}")
                cursor.execute(
                    f"RENAME TABLE {quoted_table} TO {quoted_backup}, "
                    f"{quoted_staging} TO {quoted_table}"
                )
                cursor.execute(f"DROP TABLE {quoted_backup}")
            else:
                cursor.execute(f"RENAME TABLE {quoted_staging} TO {quoted_table}")
            connection.commit()
        except Exception as exc:
            connection.rollback()
            try:
                cursor.execute(f"DROP TABLE IF EXISTS {quoted_staging}")
                connection.commit()
            except Exception:
                logger.exception(
                    "Could not clean up failed MySQL staging table %s",
                    staging_table,
                )
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError(
                    f"Could not replace MySQL table {table_name}."
                ) from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()

    return len(dataframe)


def _fingerprint_value(value: object) -> list[str | None]:
    value = _mysql_value(value)
    if value is None:
        return ["null", None]
    if isinstance(value, bool):
        return ["bool", str(value)]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, Decimal):
        decimal_text = format(value, "f")
        if "." in decimal_text:
            decimal_text = decimal_text.rstrip("0").rstrip(".")
        return ["decimal", decimal_text or "0"]
    if isinstance(value, datetime):
        return ["datetime", value.isoformat()]
    if isinstance(value, float):
        decimal_text = format(Decimal(str(value)), "f")
        if "." in decimal_text:
            decimal_text = decimal_text.rstrip("0").rstrip(".")
        return ["decimal", decimal_text or "0"]
    return ["text", str(value)]


def _row_fingerprint(row: Sequence[object]) -> bytes:
    encoded = json.dumps(
        [_fingerprint_value(value) for value in row],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def _insert_dataset_import_keys(
    config: Mapping[str, object],
    table_name: str,
    key_schema_hash: bytes,
    row_hashes: Sequence[bytes],
) -> None:
    if not row_hashes:
        return
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            insert_query = """
                INSERT IGNORE INTO analysis_dataset_import_keys (
                    table_name, key_schema_hash, row_hash
                ) VALUES (%s, %s, %s)
            """
            for start in range(0, len(row_hashes), 1000):
                batch = row_hashes[start : start + 1000]
                cursor.executemany(
                    insert_query,
                    [(table_name, key_schema_hash, row_hash) for row_hash in batch],
                )
                connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def append_new_prebuilt_rows(
    config: Mapping[str, object],
    table_name: str,
    dataframe: pd.DataFrame,
    *,
    key_columns: Sequence[str] | None = None,
    batch_size: int = 1000,
    progress_callback: Callable[[int], None] | None = None,
) -> int:
    database = config.get("database")
    if not database:
        raise ValueError("Set DB_NAME before importing prebuilt datasets.")
    _validate_table_name(table_name)
    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("Cannot store an empty prebuilt dataset.")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    dataframe = prepare_mysql_dataframe(dataframe)
    columns = validate_mysql_columns(dataframe.columns)
    if isinstance(key_columns, str):
        raise ValueError("key_columns must be a sequence of column names, not a string.")
    selected_keys = list(key_columns) if key_columns else columns
    missing_keys = [column for column in selected_keys if column not in columns]
    if not selected_keys or missing_keys:
        raise ValueError(
            f"Incremental key columns are missing from {table_name}: {missing_keys or selected_keys}."
        )
    if len({column.casefold() for column in selected_keys}) != len(selected_keys):
        raise ValueError("Incremental key columns must be unique.")
    key_indices = [columns.index(column) for column in selected_keys]
    key_schema_hash = hashlib.sha256(
        json.dumps(selected_keys, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).digest()
    expected_types = [
        _mysql_column_type(dataframe.iloc[:, index])
        for index in range(len(columns))
    ]

    unique_rows: list[tuple[object, ...]] = []
    unique_hashes: list[bytes] = []
    seen_hashes: set[bytes] = set()
    for row in dataframe.itertuples(index=False, name=None):
        key_hash = _row_fingerprint(tuple(row[index] for index in key_indices))
        if key_hash in seen_hashes:
            continue
        seen_hashes.add(key_hash)
        unique_rows.append(tuple(row))
        unique_hashes.append(key_hash)

    connection = _connect(config)
    rebuild_legacy_table = False
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT 1
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (database, table_name),
            )
            table_exists = cursor.fetchone() is not None
            if table_exists:
                cursor.execute(
                    """
                    SELECT COLUMN_NAME, COLUMN_TYPE
                    FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                    ORDER BY ORDINAL_POSITION
                    """,
                    (database, table_name),
                )
                existing_schema = cursor.fetchall()
                existing_columns = [row[0] for row in existing_schema]
                names_match = [column.casefold() for column in existing_columns] == [
                    column.casefold() for column in columns
                ]

            if table_exists and names_match:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM analysis_dataset_import_keys
                    WHERE table_name = %s AND key_schema_hash = %s
                    """,
                    (table_name, key_schema_hash),
                )
                keys_initialized = cursor.fetchone()[0] > 0
            else:
                keys_initialized = False
            if table_exists and (
                not names_match
                or [
                    str(row[1]).replace(" ", "").casefold()
                    for row in existing_schema
                ]
                != [
                    (
                        "tinyint(1)"
                        if mysql_type == "BOOLEAN"
                        else mysql_type.replace(" ", "").casefold()
                    )
                    for mysql_type in expected_types
                ]
            ):
                if keys_initialized:
                    raise ValueError(
                        f"The schema for {table_name} changed. Run a trusted full "
                        "refresh before continuing incremental imports."
                    )
                rebuild_legacy_table = True
        finally:
            cursor.close()
    finally:
        connection.close()

    if not table_exists or rebuild_legacy_table:
        initial_dataframe = pd.DataFrame(unique_rows, columns=columns)
        replace_prebuilt_table(config, table_name, initial_dataframe, batch_size)
        if progress_callback:
            progress_callback(len(unique_rows))
        _insert_dataset_import_keys(
            config,
            table_name,
            key_schema_hash,
            unique_hashes,
        )
        return len(unique_rows)

    if not keys_initialized:
        existing_dataframe = load_mysql_table(config, table_name)
        validate_mysql_columns(existing_dataframe.columns)
        if key_columns:
            missing_existing_keys = [
                column for column in selected_keys if column not in existing_dataframe.columns
            ]
            if missing_existing_keys:
                raise ValueError(
                    f"Incremental key columns are missing from the existing "
                    f"{table_name} table: {missing_existing_keys}."
                )
        existing_key_indices = [
            existing_dataframe.columns.get_loc(column)
            for column in selected_keys
        ]
        existing_hashes = [
            _row_fingerprint(tuple(row[index] for index in existing_key_indices))
            for row in existing_dataframe.itertuples(index=False, name=None)
        ]
        _insert_dataset_import_keys(
            config,
            table_name,
            key_schema_hash,
            existing_hashes,
        )

    inserted_count = 0
    quoted_table = _quote_identifier(table_name)
    quoted_columns = ", ".join(_quote_identifier(column) for column in columns)
    placeholders = ", ".join(["%s"] * len(columns))
    insert_query = (
        f"INSERT INTO {quoted_table} ({quoted_columns}) "
        f"VALUES ({placeholders})"
    )
    for start in range(0, len(unique_rows), batch_size):
        batch_rows = unique_rows[start : start + batch_size]
        batch_hashes = unique_hashes[start : start + batch_size]
        connection = _connect(config)
        try:
            cursor = connection.cursor()
            try:
                placeholders_for_keys = ", ".join(["%s"] * len(batch_hashes))
                cursor.execute(
                    f"""
                    SELECT row_hash
                    FROM analysis_dataset_import_keys
                    WHERE table_name = %s AND key_schema_hash = %s
                      AND row_hash IN ({placeholders_for_keys})
                    """,
                    (table_name, key_schema_hash, *batch_hashes),
                )
                existing_hashes = {row[0] for row in cursor.fetchall()}
                new_rows = [
                    row
                    for row, row_hash in zip(batch_rows, batch_hashes)
                    if row_hash not in existing_hashes
                ]
                new_hashes = [
                    row_hash
                    for row_hash in batch_hashes
                    if row_hash not in existing_hashes
                ]
                if new_rows:
                    cursor.executemany(
                        insert_query,
                        [
                            tuple(_mysql_value(value) for value in row)
                            for row in new_rows
                        ],
                    )
                    cursor.executemany(
                        """
                        INSERT INTO analysis_dataset_import_keys (
                            table_name, key_schema_hash, row_hash
                        ) VALUES (%s, %s, %s)
                        """,
                        [
                            (table_name, key_schema_hash, row_hash)
                            for row_hash in new_hashes
                        ],
                    )
                    connection.commit()
                    inserted_count += len(new_rows)
                    if progress_callback:
                        progress_callback(inserted_count)
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        finally:
            connection.close()

    return inserted_count


_DATASET_KEY_HASH_COLUMN = "__dataset_key_hash"


def _normalize_mysql_column_type(mysql_type: str) -> str:
    normalized = mysql_type.replace(" ", "").upper()
    if normalized == "TINYINT(1)":
        return "BOOLEAN"
    if normalized.startswith("DECIMAL(") and normalized.endswith(")"):
        precision, scale = normalized[8:-1].split(",")
        return f"DECIMAL({int(precision)}, {int(scale)})"
    if normalized in {"TINYINT", "SMALLINT", "MEDIUMINT", "INT", "INTEGER", "BIGINT"}:
        return "BIGINT"
    if normalized in {"FLOAT", "DOUBLE", "REAL"}:
        return "DOUBLE"
    if normalized.startswith("DATETIME") or normalized == "TIMESTAMP":
        return "DATETIME"
    if normalized in {"TEXT", "TINYTEXT", "MEDIUMTEXT", "LONGTEXT", "JSON"}:
        return "LONGTEXT"
    return normalized


def _validate_mysql_type(mysql_type: str) -> str:
    normalized = mysql_type.strip().upper()
    if normalized in {"BOOLEAN", "BIGINT", "DOUBLE", "DATETIME", "LONGTEXT"}:
        return normalized
    match = re.fullmatch(r"DECIMAL\((\d{1,2}),\s*(\d{1,2})\)", normalized)
    if match:
        precision, scale = (int(value) for value in match.groups())
        if 1 <= precision <= 65 and 0 <= scale <= min(30, precision):
            return f"DECIMAL({precision}, {scale})"
    raise ValueError(f"Unsupported inferred MySQL column type: {mysql_type!r}.")


def _snapshot_key_schema_hash(key_columns: Sequence[str]) -> bytes:
    return hashlib.sha256(
        json.dumps(list(key_columns), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).digest()


def reconcile_prebuilt_snapshot(
    config: Mapping[str, object],
    table_name: str,
    chunks,
    columns: Sequence[str],
    mysql_types: Sequence[str],
    key_columns: Sequence[str],
    *,
    batch_size: int = 1000,
    progress_callback: Callable[[int], None] | None = None,
) -> dict[str, int]:
    database = config.get("database")
    if not database:
        raise ValueError("Set DB_NAME before importing prebuilt datasets.")
    _validate_table_name(table_name)
    column_names = validate_mysql_columns(columns)
    if _DATASET_KEY_HASH_COLUMN.casefold() in {
        column.casefold() for column in column_names
    }:
        raise ValueError(f"Column name {_DATASET_KEY_HASH_COLUMN!r} is reserved.")
    if len(mysql_types) != len(column_names):
        raise ValueError("Inferred schema does not match the dataset columns.")
    safe_types = [_validate_mysql_type(mysql_type) for mysql_type in mysql_types]
    if not key_columns or isinstance(key_columns, str):
        raise ValueError("Explicit key_columns are required for snapshot reconciliation.")
    selected_keys = list(key_columns)
    missing_keys = [column for column in selected_keys if column not in column_names]
    if missing_keys:
        raise ValueError(f"Snapshot key columns are missing: {missing_keys}.")
    if len({column.casefold() for column in selected_keys}) != len(selected_keys):
        raise ValueError("Snapshot key columns must be unique.")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    key_schema_hash = _snapshot_key_schema_hash(selected_keys)
    quoted_table = _quote_identifier(table_name)
    existing_schema: list[tuple[str, str]] = []
    table_exists = False
    table_state = None
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT 1
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (database, table_name),
            )
            table_exists = cursor.fetchone() is not None
            if table_exists:
                cursor.execute(
                    """
                    SELECT COLUMN_NAME, COLUMN_TYPE
                    FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                    ORDER BY ORDINAL_POSITION
                    """,
                    (database, table_name),
                )
                existing_schema = cursor.fetchall()
                cursor.execute(
                    """
                    SELECT key_schema_hash
                    FROM analysis_dataset_table_state
                    WHERE table_name = %s
                    """,
                    (table_name,),
                )
                state_row = cursor.fetchone()
                table_state = state_row[0] if state_row else None
        finally:
            cursor.close()
    finally:
        connection.close()

    existing_columns = {
        name: _normalize_mysql_column_type(mysql_type)
        for name, mysql_type in existing_schema
        if name.casefold() != _DATASET_KEY_HASH_COLUMN.casefold()
    }
    has_internal_key = any(
        name.casefold() == _DATASET_KEY_HASH_COLUMN.casefold()
        for name, _ in existing_schema
    )
    if has_internal_key and table_state != key_schema_hash:
        raise ValueError(
            f"Key configuration for {table_name} changed or has no migration state. "
            "Run a trusted full refresh before continuing."
        )
    if has_internal_key and set(existing_columns) - set(column_names):
        removed = sorted(set(existing_columns) - set(column_names))
        raise ValueError(
            f"Columns were removed from {table_name}: {removed}. "
            "Destructive schema changes require a trusted full refresh."
        )

    target_types: dict[str, str] = {}
    for column, incoming_type in zip(column_names, safe_types):
        target_types[column] = merge_mysql_column_types(
            existing_columns.get(column),
            incoming_type,
        )

    stage_table = f"_dataset_stage_{uuid4().hex[:24]}"
    backup_table = f"_dataset_previous_{uuid4().hex[:24]}"
    quoted_stage = _quote_identifier(stage_table)
    quoted_backup = _quote_identifier(backup_table)
    definitions = ", ".join(
        f"{_quote_identifier(column)} {target_types[column]} NULL"
        for column in column_names
    )
    create_statement = (
        f"CREATE TABLE {quoted_stage} ({definitions}, "
        f"{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} BINARY(32) NOT NULL, "
        f"UNIQUE KEY uq_dataset_snapshot_key "
        f"({_quote_identifier(_DATASET_KEY_HASH_COLUMN)})) "
        "ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4"
    )
    insert_columns = ", ".join(
        [_quote_identifier(column) for column in column_names]
        + [_quote_identifier(_DATASET_KEY_HASH_COLUMN)]
    )
    placeholders = ", ".join(["%s"] * (len(column_names) + 1))
    insert_statement = (
        f"INSERT INTO {quoted_stage} ({insert_columns}) VALUES ({placeholders})"
    )
    key_indices = [column_names.index(column) for column in selected_keys]
    rows_read = 0
    stage_created = False
    stage_connection = _connect(config)
    try:
        cursor = stage_connection.cursor()
        try:
            cursor.execute(f"DROP TABLE IF EXISTS {quoted_stage}")
            cursor.execute(create_statement)
            stage_created = True
            for dataframe in chunks:
                if list(dataframe.columns) != column_names:
                    raise ValueError("Dataset columns changed while importing the snapshot.")
                prepared = prepare_mysql_dataframe(dataframe)
                batch: list[tuple[object, ...]] = []
                for row in prepared.itertuples(index=False, name=None):
                    key_values = tuple(row[index] for index in key_indices)
                    if any(
                        value is None
                        or _is_missing_scalar(value)
                        or (isinstance(value, str) and not value.strip())
                        for value in key_values
                    ):
                        raise ValueError(
                            f"Snapshot key columns {selected_keys} contain an empty value "
                            f"at data row {rows_read + len(batch) + 1}."
                        )
                    batch.append(
                        tuple(_mysql_value(value) for value in row)
                        + (_row_fingerprint(key_values),)
                    )
                    if len(batch) >= batch_size:
                        try:
                            cursor.executemany(insert_statement, batch)
                        except Exception as exc:
                            if exc.__class__.__module__.startswith("mysql.connector"):
                                raise ValueError(
                                    "Snapshot key columns are not unique; configure a "
                                    "unique key or composite key before importing."
                                ) from exc
                            raise
                        stage_connection.commit()
                        rows_read += len(batch)
                        batch.clear()
                        if progress_callback:
                            progress_callback(rows_read)
                if batch:
                    try:
                        cursor.executemany(insert_statement, batch)
                    except Exception as exc:
                        if exc.__class__.__module__.startswith("mysql.connector"):
                            raise ValueError(
                                "Snapshot key columns are not unique; configure a "
                                "unique key or composite key before importing."
                            ) from exc
                        raise
                    stage_connection.commit()
                    rows_read += len(batch)
                    if progress_callback:
                        progress_callback(rows_read)

            if rows_read == 0:
                raise ValueError("Cannot import an empty dataset snapshot.")
            if table_exists and has_internal_key:
                _apply_safe_schema_changes(
                    cursor,
                    quoted_table,
                    existing_columns,
                    target_types,
                )
                non_key_columns = [
                    column for column in column_names if column not in selected_keys
                ]
                if non_key_columns:
                    difference_clause = " OR ".join(
                        f"NOT (target.{_quote_identifier(column)} <=> "
                        f"snapshot.{_quote_identifier(column)})"
                        for column in non_key_columns
                    )
                    cursor.execute(
                        f"SELECT COUNT(*) FROM {quoted_table} AS target "
                        f"INNER JOIN {quoted_stage} AS snapshot "
                        f"ON target.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} = "
                        f"snapshot.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} "
                        f"WHERE {difference_clause}"
                    )
                    rows_updated = cursor.fetchone()[0]
                else:
                    rows_updated = 0
                cursor.execute(
                    f"SELECT COUNT(*) FROM {quoted_table} AS target "
                    f"INNER JOIN {quoted_stage} AS snapshot "
                    f"ON target.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} = "
                    f"snapshot.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)}"
                )
                existing_matches = cursor.fetchone()[0]
                rows_inserted = rows_read - existing_matches
                update_assignments = ", ".join(
                    f"{_quote_identifier(column)} = VALUES({_quote_identifier(column)})"
                    for column in column_names
                ) or (
                    f"{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} = "
                    f"VALUES({_quote_identifier(_DATASET_KEY_HASH_COLUMN)})"
                )
                cursor.execute(
                    f"INSERT INTO {quoted_table} ({insert_columns}) "
                    f"SELECT {insert_columns} FROM {quoted_stage} "
                    f"ON DUPLICATE KEY UPDATE {update_assignments}"
                )
                cursor.execute(
                    f"DELETE target FROM {quoted_table} AS target "
                    f"LEFT JOIN {quoted_stage} AS snapshot "
                    f"ON target.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} = "
                    f"snapshot.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} "
                    f"WHERE snapshot.{_quote_identifier(_DATASET_KEY_HASH_COLUMN)} IS NULL"
                )
                rows_deleted = cursor.rowcount
                _write_dataset_table_state(
                    cursor,
                    table_name,
                    key_schema_hash,
                    target_types,
                )
                stage_connection.commit()
            else:
                cursor.execute(
                    """
                    SELECT 1
                    FROM INFORMATION_SCHEMA.TABLES
                    WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                    """,
                    (database, table_name),
                )
                exists_now = cursor.fetchone() is not None
                if exists_now:
                    cursor.execute(f"DROP TABLE IF EXISTS {quoted_backup}")
                    cursor.execute(
                        f"RENAME TABLE {quoted_table} TO {quoted_backup}, "
                        f"{quoted_stage} TO {quoted_table}"
                    )
                    cursor.execute(f"DROP TABLE {quoted_backup}")
                else:
                    cursor.execute(f"RENAME TABLE {quoted_stage} TO {quoted_table}")
                stage_created = False
                _write_dataset_table_state(
                    cursor,
                    table_name,
                    key_schema_hash,
                    target_types,
                )
                stage_connection.commit()
                rows_inserted = rows_read
                rows_updated = 0
                rows_deleted = 0
        except Exception:
            stage_connection.rollback()
            if stage_created:
                try:
                    cursor.execute(f"DROP TABLE IF EXISTS {quoted_stage}")
                    stage_connection.commit()
                except Exception:
                    logger.exception("Could not clean up failed staging table %s", stage_table)
            raise
        finally:
            cursor.close()
    finally:
        stage_connection.close()
    return {
        "rows_read": rows_read,
        "rows_inserted": rows_inserted,
        "rows_updated": rows_updated,
        "rows_deleted": rows_deleted,
    }


def replace_streamed_table(
    config: Mapping[str, object],
    table_name: str,
    chunks,
    columns: Sequence[str],
    mysql_types: Sequence[str],
    *,
    batch_size: int = 1000,
    progress_callback: Callable[[int], None] | None = None,
    clear_dataset_state: bool = False,
) -> int:
    if not config.get("database"):
        raise ValueError("Set DB_NAME before importing a dataset.")
    _validate_table_name(table_name)
    column_names = validate_mysql_columns(columns)
    if len(mysql_types) != len(column_names):
        raise ValueError("Inferred schema does not match the dataset columns.")
    safe_types = [_validate_mysql_type(mysql_type) for mysql_type in mysql_types]
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    stage_table = f"_dataset_stage_{uuid4().hex[:24]}"
    backup_table = f"_dataset_previous_{uuid4().hex[:24]}"
    quoted_table = _quote_identifier(table_name)
    quoted_stage = _quote_identifier(stage_table)
    quoted_backup = _quote_identifier(backup_table)
    column_definitions = ", ".join(
        f"{_quote_identifier(column)} {mysql_type} NULL"
        for column, mysql_type in zip(column_names, safe_types)
    )
    quoted_columns = ", ".join(_quote_identifier(column) for column in column_names)
    placeholders = ", ".join(["%s"] * len(column_names))
    insert_query = (
        f"INSERT INTO {quoted_stage} ({quoted_columns}) VALUES ({placeholders})"
    )
    connection = _connect(config)
    stage_created = False
    rows_read = 0
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(f"DROP TABLE IF EXISTS {quoted_stage}")
            cursor.execute(
                f"CREATE TABLE {quoted_stage} ({column_definitions}) "
                "ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4"
            )
            stage_created = True
            batch: list[tuple[object, ...]] = []
            for dataframe in chunks:
                if list(dataframe.columns) != column_names:
                    raise ValueError("Dataset columns changed while importing.")
                prepared = prepare_mysql_dataframe(dataframe)
                for row in prepared.itertuples(index=False, name=None):
                    batch.append(tuple(_mysql_value(value) for value in row))
                    if len(batch) >= batch_size:
                        cursor.executemany(insert_query, batch)
                        connection.commit()
                        rows_read += len(batch)
                        batch.clear()
                        if progress_callback:
                            progress_callback(rows_read)
            if batch:
                cursor.executemany(insert_query, batch)
                connection.commit()
                rows_read += len(batch)
                if progress_callback:
                    progress_callback(rows_read)
            if rows_read == 0:
                raise ValueError("Cannot import an empty dataset.")
            cursor.execute(
                """
                SELECT 1
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (config["database"], table_name),
            )
            if cursor.fetchone() is not None:
                cursor.execute(f"DROP TABLE IF EXISTS {quoted_backup}")
                cursor.execute(
                    f"RENAME TABLE {quoted_table} TO {quoted_backup}, "
                    f"{quoted_stage} TO {quoted_table}"
                )
                cursor.execute(f"DROP TABLE {quoted_backup}")
            else:
                cursor.execute(f"RENAME TABLE {quoted_stage} TO {quoted_table}")
            stage_created = False
            if clear_dataset_state:
                cursor.execute(
                    "DELETE FROM analysis_dataset_table_state WHERE table_name = %s",
                    (table_name,),
                )
            connection.commit()
        except Exception:
            connection.rollback()
            if stage_created:
                try:
                    cursor.execute(f"DROP TABLE IF EXISTS {quoted_stage}")
                    connection.commit()
                except Exception:
                    logger.exception("Could not clean up failed staging table %s", stage_table)
            raise
        finally:
            cursor.close()
    finally:
        connection.close()
    return rows_read


def _apply_safe_schema_changes(
    cursor,
    quoted_table: str,
    existing_columns: Mapping[str, str],
    target_types: Mapping[str, str],
) -> None:
    for column, mysql_type in target_types.items():
        quoted_column = _quote_identifier(column)
        current_type = existing_columns.get(column)
        if current_type is None:
            cursor.execute(
                f"ALTER TABLE {quoted_table} ADD COLUMN {quoted_column} "
                f"{mysql_type} NULL"
            )
        elif current_type != mysql_type:
            cursor.execute(
                f"ALTER TABLE {quoted_table} MODIFY COLUMN {quoted_column} "
                f"{mysql_type} NULL"
            )


def _write_dataset_table_state(
    cursor,
    table_name: str,
    key_schema_hash: bytes,
    schema: Mapping[str, str],
) -> None:
    cursor.execute(
        """
        INSERT INTO analysis_dataset_table_state (
            table_name, key_schema_hash, schema_json, updated_at
        ) VALUES (%s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            key_schema_hash = VALUES(key_schema_hash),
            schema_json = VALUES(schema_json),
            updated_at = VALUES(updated_at)
        """,
        (
            table_name,
            key_schema_hash,
            json.dumps(schema, sort_keys=True),
            datetime.now(timezone.utc).replace(tzinfo=None),
        ),
    )


def load_mysql_table(
    config: Mapping[str, object],
    table_name: str,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    database = config.get("database")
    if not database:
        raise ValueError("Select a database before loading a table.")
    if limit is not None and limit < 1:
        raise ValueError("Table row limit must be greater than zero.")

    query = (
        f"SELECT * FROM {_quote_identifier(str(database))}."
        f"{_quote_identifier(table_name)}"
    )
    if limit is not None:
        query += f" LIMIT {limit}"
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            try:
                cursor.execute(query)
                rows = cursor.fetchall()
                columns = [column[0] for column in cursor.description]
                visible_indices = [
                    index
                    for index, column in enumerate(columns)
                    if not column.casefold().startswith("__dataset_")
                ]
                columns = [columns[index] for index in visible_indices]
                rows = [
                    tuple(row[index] for index in visible_indices)
                    for row in rows
                ]
                return pd.DataFrame(rows, columns=columns)
            except Exception as exc:
                if exc.__class__.__module__.startswith("mysql.connector"):
                    raise MySQLStorageError(
                        "Unable to load the configured MySQL table."
                    ) from exc
                raise
        finally:
            cursor.close()
    finally:
        connection.close()


def count_mysql_table_rows(config: Mapping[str, object], table_name: str) -> int:
    if not config.get("database"):
        raise ValueError("Select a database before counting table rows.")
    _validate_table_name(table_name)
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                f"SELECT COUNT(*) FROM {_quote_identifier(table_name)}"
            )
            result = cursor.fetchone()
            return int(result[0])
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not count rows in the selected table.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def load_prebuilt_dataset(
    config: Mapping[str, object],
    table_name: str,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    if not config.get("database"):
        raise ValueError("Set DB_NAME before loading prebuilt datasets.")
    _validate_table_name(table_name)
    dataframe = load_mysql_table(config, table_name, limit=limit)
    for column in dataframe.columns:
        values = [
            value
            for value in dataframe[column].tolist()
            if not _is_missing_scalar(value)
        ]
        if values and all(isinstance(value, Decimal) for value in values):
            dataframe[column] = pd.to_numeric(dataframe[column], errors="raise")
    return dataframe


def initialize_mysql_application_tables(config: Mapping[str, object]) -> None:
    if not config.get("database"):
        raise ValueError("Set DB_NAME before initializing application storage.")

    statements = (
        """
        CREATE TABLE IF NOT EXISTS analysis_experiments (
            id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
            created_at DATETIME(6) NOT NULL,
            dataset_name VARCHAR(255) NOT NULL,
            target_column VARCHAR(255) NOT NULL,
            task_type VARCHAR(32) NOT NULL,
            folds INT NOT NULL,
            search_strategy VARCHAR(100) NOT NULL,
            scoring_metric VARCHAR(100) NOT NULL,
            leaderboard_json LONGTEXT NOT NULL,
            metadata_json LONGTEXT NOT NULL,
            INDEX idx_analysis_experiments_created_at (created_at)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_model_monitoring (
            id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
            created_at DATETIME(6) NOT NULL,
            owner_id VARCHAR(191) NOT NULL,
            dataset_name VARCHAR(255) NOT NULL,
            model_name VARCHAR(255) NULL,
            reference_rows BIGINT NOT NULL,
            current_rows BIGINT NOT NULL,
            drift_json LONGTEXT NOT NULL,
            performance_json LONGTEXT NULL,
            INDEX idx_analysis_monitoring_owner_created (owner_id, created_at)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_dataset_import_keys (
            table_name VARCHAR(64) NOT NULL,
            key_schema_hash BINARY(32) NOT NULL,
            row_hash BINARY(32) NOT NULL,
            PRIMARY KEY (table_name, key_schema_hash, row_hash)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_dataset_table_state (
            table_name VARCHAR(64) NOT NULL PRIMARY KEY,
            key_schema_hash BINARY(32) NOT NULL,
            schema_json LONGTEXT NOT NULL,
            updated_at DATETIME(6) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_prebuilt_dataset_tables (
            table_name VARCHAR(64) NOT NULL PRIMARY KEY,
            dataset_name VARCHAR(255) NOT NULL,
            source_file VARCHAR(1024) NOT NULL,
            rows_count BIGINT NOT NULL DEFAULT 0,
            updated_at DATETIME(6) NOT NULL,
            INDEX idx_analysis_prebuilt_tables_dataset (dataset_name)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_model_registry (
            id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
            experiment_id BIGINT NOT NULL,
            created_at DATETIME(6) NOT NULL,
            model_name VARCHAR(255) NOT NULL,
            version INT NOT NULL,
            status VARCHAR(16) NOT NULL,
            pipeline_blob LONGBLOB NOT NULL,
            metadata_json LONGTEXT NOT NULL,
            UNIQUE KEY uq_analysis_model_version (model_name, version),
            INDEX idx_analysis_model_created_at (created_at),
            CONSTRAINT fk_analysis_model_experiment
                FOREIGN KEY (experiment_id)
                REFERENCES analysis_experiments (id)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_model_version_counters (
            model_name VARCHAR(255) NOT NULL PRIMARY KEY,
            last_version INT NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_dataset_imports (
            id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
            dataset_name VARCHAR(255) NOT NULL,
            table_name VARCHAR(64) NOT NULL,
            source_file VARCHAR(1024) NULL,
            started_at DATETIME(6) NOT NULL,
            completed_at DATETIME(6) NULL,
            status VARCHAR(16) NOT NULL,
            rows_read BIGINT NOT NULL DEFAULT 0,
            rows_inserted BIGINT NOT NULL DEFAULT 0,
            rows_updated BIGINT NOT NULL DEFAULT 0,
            rows_deleted BIGINT NOT NULL DEFAULT 0,
            rows_rejected BIGINT NOT NULL DEFAULT 0,
            error_message LONGTEXT NULL,
            INDEX idx_analysis_dataset_imports_started_at (started_at),
            INDEX idx_analysis_dataset_imports_dataset (dataset_name, started_at)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_uploaded_datasets (
            id CHAR(36) NOT NULL PRIMARY KEY,
            owner_id VARCHAR(191) NOT NULL,
            dataset_name VARCHAR(255) NOT NULL,
            file_name VARCHAR(255) NOT NULL,
            content_type VARCHAR(127) NOT NULL,
            created_at DATETIME(6) NOT NULL,
            dataset_blob LONGBLOB NOT NULL,
            INDEX idx_analysis_uploaded_owner (owner_id, created_at)
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS analysis_uploaded_dataset_tables (
            dataset_id CHAR(36) NOT NULL PRIMARY KEY,
            owner_id VARCHAR(191) NOT NULL,
            database_name VARCHAR(64) NOT NULL,
            table_name VARCHAR(64) NOT NULL UNIQUE,
            created_at DATETIME(6) NOT NULL,
            INDEX idx_analysis_uploaded_table_owner (owner_id, created_at),
            CONSTRAINT fk_analysis_uploaded_table_dataset
                FOREIGN KEY (dataset_id)
                REFERENCES analysis_uploaded_datasets (id)
                ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARACTER SET=utf8mb4
        """,
    )
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            for statement in statements:
                cursor.execute(statement)
            cursor.execute(
                """
                SELECT COLUMN_NAME
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
                """,
                (config["database"], "analysis_dataset_imports"),
            )
            audit_columns = {row[0].casefold() for row in cursor.fetchall()}
            for column, definition in (
                ("source_file", "VARCHAR(1024) NULL"),
                ("rows_updated", "BIGINT NOT NULL DEFAULT 0"),
                ("rows_deleted", "BIGINT NOT NULL DEFAULT 0"),
                ("rows_rejected", "BIGINT NOT NULL DEFAULT 0"),
            ):
                if column not in audit_columns:
                    cursor.execute(
                        f"ALTER TABLE analysis_dataset_imports "
                        f"ADD COLUMN {column} {definition}"
                    )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def start_dataset_import(
    config: Mapping[str, object],
    dataset_name: str,
    table_name: str,
    source_file: str | None = None,
) -> int:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_dataset_imports (
                    dataset_name, table_name, source_file, started_at, status
                ) VALUES (%s, %s, %s, %s, 'running')
                """,
                (
                    dataset_name,
                    table_name,
                    source_file,
                    datetime.now(timezone.utc).replace(tzinfo=None),
                ),
            )
            connection.commit()
            return cursor.lastrowid
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not start the dataset import record.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def finish_dataset_import(
    config: Mapping[str, object],
    import_id: int,
    *,
    status: str,
    rows_read: int,
    rows_inserted: int,
    rows_updated: int = 0,
    rows_deleted: int = 0,
    rows_rejected: int = 0,
    error_message: str | None = None,
) -> None:
    if status not in {"succeeded", "failed"}:
        raise ValueError("Dataset import status must be 'succeeded' or 'failed'.")
    if min(rows_read, rows_inserted, rows_updated, rows_deleted, rows_rejected) < 0:
        raise ValueError("Dataset import row counts are invalid.")
    if status == "succeeded" and error_message:
        raise ValueError("Successful dataset imports cannot include an error message.")

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                UPDATE analysis_dataset_imports
                SET completed_at = %s,
                    status = %s,
                    rows_read = %s,
                    rows_inserted = %s,
                    rows_updated = %s,
                    rows_deleted = %s,
                    rows_rejected = %s,
                    error_message = %s
                WHERE id = %s AND status = 'running'
                """,
                (
                    datetime.now(timezone.utc).replace(tzinfo=None),
                    status,
                    rows_read,
                    rows_inserted,
                    rows_updated,
                    rows_deleted,
                    rows_rejected,
                    error_message[:2000] if error_message else None,
                    import_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Dataset import record {import_id} is not running.")
            connection.commit()
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not finish the dataset import record.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_dataset_imports(
    config: Mapping[str, object],
    *,
    limit: int = 100,
) -> list[dict[str, object]]:
    if not 1 <= limit <= 1000:
        raise ValueError("Import history limit must be between 1 and 1,000.")
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT id, dataset_name, table_name, source_file, started_at, completed_at,
                       status, rows_read, rows_inserted, rows_updated,
                       rows_deleted, rows_rejected, error_message
                FROM analysis_dataset_imports
                ORDER BY started_at DESC, id DESC
                LIMIT %s
                """,
                (limit,),
            )
            columns = [
                "id",
                "dataset_name",
                "table_name",
                "source_file",
                "started_at",
                "completed_at",
                "status",
                "rows_read",
                "rows_inserted",
                "rows_updated",
                "rows_deleted",
                "rows_rejected",
                "error_message",
            ]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not read dataset import history.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def record_prebuilt_dataset_table(
    config: Mapping[str, object],
    dataset_name: str,
    source_file: str,
    table_name: str,
    rows_count: int,
) -> None:
    _validate_table_name(table_name)
    if rows_count < 0:
        raise ValueError("Dataset row count cannot be negative.")
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_prebuilt_dataset_tables (
                    table_name, dataset_name, source_file, rows_count, updated_at
                ) VALUES (%s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    dataset_name = VALUES(dataset_name),
                    source_file = VALUES(source_file),
                    rows_count = VALUES(rows_count),
                    updated_at = VALUES(updated_at)
                """,
                (
                    table_name,
                    dataset_name,
                    source_file,
                    rows_count,
                    datetime.now(timezone.utc).replace(tzinfo=None),
                ),
            )
            connection.commit()
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError(
                    "Could not register the imported dataset table."
                ) from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_prebuilt_dataset_tables(
    config: Mapping[str, object],
    dataset_name: str,
) -> list[dict[str, object]]:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT table_name, source_file, rows_count, updated_at
                FROM analysis_prebuilt_dataset_tables
                WHERE dataset_name = %s
                ORDER BY source_file, table_name
                """,
                (dataset_name,),
            )
            return [
                {
                    "table_name": row[0],
                    "source_file": row[1],
                    "rows_count": row[2],
                    "updated_at": row[3],
                }
                for row in cursor.fetchall()
            ]
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not list imported dataset tables.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def save_mysql_experiment(config: Mapping[str, object], record: Mapping[str, object]) -> int:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_experiments (
                    created_at, dataset_name, target_column, task_type, folds,
                    search_strategy, scoring_metric, leaderboard_json, metadata_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    datetime.now(timezone.utc).replace(tzinfo=None),
                    record["dataset_name"],
                    record["target_column"],
                    record["task_type"],
                    record["folds"],
                    record["search_strategy"],
                    record["scoring_metric"],
                    record["leaderboard_json"],
                    record["metadata_json"],
                ),
            )
            experiment_id = int(cursor.lastrowid)
            connection.commit()
            return experiment_id
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not save the experiment to MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_mysql_experiments(config: Mapping[str, object]) -> list[dict]:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT id, created_at, dataset_name, target_column, task_type,
                       folds, search_strategy, scoring_metric, leaderboard_json,
                       metadata_json
                FROM analysis_experiments
                ORDER BY created_at DESC, id DESC
                """
            )
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not read experiment history from MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def save_mysql_monitoring_run(
    config: Mapping[str, object],
    record: Mapping[str, object],
) -> int:
    required = (
        "owner_id",
        "dataset_name",
        "reference_rows",
        "current_rows",
        "drift_json",
    )
    if any(key not in record for key in required):
        raise ValueError("Monitoring record is missing required fields.")
    if not record["owner_id"] or not record["dataset_name"]:
        raise ValueError("Monitoring records require an owner and dataset name.")
    if int(record["reference_rows"]) < 1 or int(record["current_rows"]) < 1:
        raise ValueError("Monitoring row counts must be positive.")

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_model_monitoring (
                    created_at, owner_id, dataset_name, model_name,
                    reference_rows, current_rows, drift_json, performance_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    datetime.now(timezone.utc).replace(tzinfo=None),
                    record["owner_id"],
                    record["dataset_name"],
                    record.get("model_name"),
                    int(record["reference_rows"]),
                    int(record["current_rows"]),
                    record["drift_json"],
                    record.get("performance_json"),
                ),
            )
            run_id = int(cursor.lastrowid)
            connection.commit()
            return run_id
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not save model monitoring history.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_mysql_monitoring_runs(
    config: Mapping[str, object],
    owner_id: str,
    dataset_name: str | None = None,
    limit: int = 50,
) -> list[dict]:
    if not owner_id:
        raise ValueError("Monitoring history requires an owner scope.")
    if not 1 <= limit <= 500:
        raise ValueError("Monitoring history limit must be between 1 and 500.")

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            query = """
                SELECT id, created_at, dataset_name, model_name, reference_rows,
                       current_rows, drift_json, performance_json
                FROM analysis_model_monitoring
                WHERE owner_id = %s
            """
            parameters: list[object] = [owner_id]
            if dataset_name is not None:
                query += " AND dataset_name = %s"
                parameters.append(dataset_name)
            query += " ORDER BY created_at DESC, id DESC LIMIT %s"
            parameters.append(limit)
            cursor.execute(query, tuple(parameters))
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not read model monitoring history.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def register_mysql_model(
    config: Mapping[str, object],
    experiment_id: int,
    model_name: str,
    pipeline,
    metadata: str,
) -> tuple[int, int]:
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_model_version_counters (model_name, last_version)
                VALUES (%s, 0)
                ON DUPLICATE KEY UPDATE last_version = last_version
                """,
                (model_name,),
            )
            cursor.execute(
                """
                SELECT last_version
                FROM analysis_model_version_counters
                WHERE model_name = %s
                FOR UPDATE
                """,
                (model_name,),
            )
            version = int(cursor.fetchone()[0]) + 1
            cursor.execute(
                """
                UPDATE analysis_model_version_counters
                SET last_version = %s
                WHERE model_name = %s
                """,
                (version, model_name),
            )
            cursor.execute(
                """
                INSERT INTO analysis_model_registry (
                    experiment_id, created_at, model_name, version, status,
                    pipeline_blob, metadata_json
                ) VALUES (%s, %s, %s, %s, 'active', %s, %s)
                """,
                (
                    experiment_id,
                    datetime.now(timezone.utc).replace(tzinfo=None),
                    model_name,
                    version,
                    buffer.getvalue(),
                    metadata,
                ),
            )
            model_id = int(cursor.lastrowid)
            cursor.execute(
                """
                UPDATE analysis_model_registry
                SET status = 'archived'
                WHERE model_name = %s AND id != %s
                """,
                (model_name, model_id),
            )
            connection.commit()
            return model_id, version
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not register the model in MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_mysql_registered_models(config: Mapping[str, object]) -> list[dict]:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT id, experiment_id, created_at, model_name, version, status
                FROM analysis_model_registry
                ORDER BY created_at DESC, id DESC
                """
            )
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not read registered models from MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def load_mysql_registered_model(
    config: Mapping[str, object],
    model_id: int,
):
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT pipeline_blob, metadata_json
                FROM analysis_model_registry
                WHERE id = %s
                """,
                (model_id,),
            )
            row = cursor.fetchone()
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not load the registered model from MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()

    if row is None:
        return None
    return joblib.load(io.BytesIO(row[0])), row[1]


def store_uploaded_dataset(
    config: Mapping[str, object],
    upload_config: Mapping[str, object],
    owner_id: str,
    dataset_name: str,
    file_name: str,
    content_type: str,
    dataset_bytes: bytes,
    dataframe: pd.DataFrame,
) -> str:
    if not owner_id.strip():
        raise ValueError("An authenticated owner ID is required for uploaded datasets.")
    if not dataset_name.strip() or not file_name.strip():
        raise ValueError("Dataset and file names must not be empty.")
    if not content_type.strip():
        raise ValueError("Uploaded dataset content type must not be empty.")
    if not isinstance(dataset_bytes, bytes) or not dataset_bytes:
        raise ValueError("Uploaded dataset content must be non-empty bytes.")
    if not upload_config.get("database"):
        raise ValueError("Set UPLOAD_DB_NAME before creating uploaded dataset tables.")
    if upload_config["database"] == config.get("database"):
        raise ValueError("Uploaded dataset tables must use a separate MySQL database.")

    owner_id = owner_id.strip()
    dataset_id = str(uuid4())
    table_name = f"upload_{uuid4().hex}"
    dataframe = prepare_mysql_dataframe(dataframe)
    replace_prebuilt_table(upload_config, table_name, dataframe)

    try:
        connection = _connect(config)
        try:
            cursor = connection.cursor()
            try:
                created_at = datetime.now(timezone.utc).replace(tzinfo=None)
                cursor.execute(
                    """
                    INSERT INTO analysis_uploaded_datasets (
                        id, owner_id, dataset_name, file_name, content_type,
                        created_at, dataset_blob
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        dataset_id,
                        owner_id,
                        dataset_name,
                        file_name,
                        content_type,
                        created_at,
                        dataset_bytes,
                    ),
                )
                cursor.execute(
                    """
                    INSERT INTO analysis_uploaded_dataset_tables (
                        dataset_id, owner_id, database_name, table_name, created_at
                    ) VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        dataset_id,
                        owner_id,
                        upload_config["database"],
                        table_name,
                        created_at,
                    ),
                )
                connection.commit()
            except Exception as exc:
                connection.rollback()
                if exc.__class__.__module__.startswith("mysql.connector"):
                    raise MySQLStorageError(
                        "Could not store the uploaded dataset metadata in MySQL."
                    ) from exc
                raise
            finally:
                cursor.close()
        finally:
            connection.close()
    except Exception:
        try:
            _drop_mysql_table(upload_config, table_name)
        except Exception:
            logger.exception(
                "Could not remove orphan uploaded dataset table %s",
                table_name,
            )
        raise

    return dataset_id


def store_uploaded_dataset_file(
    config: Mapping[str, object],
    upload_config: Mapping[str, object],
    owner_id: str,
    dataset_name: str,
    file_name: str,
    content_type: str,
    file_path,
    profile,
    notification_settings: Mapping[str, object] | None = None,
) -> str:
    if not owner_id.strip():
        raise ValueError("An authenticated owner ID is required for uploaded datasets.")
    if not dataset_name.strip() or not file_name.strip():
        raise ValueError("Dataset and file names must not be empty.")
    if not content_type.strip():
        raise ValueError("Uploaded dataset content type must not be empty.")
    if not upload_config.get("database"):
        raise ValueError("Set UPLOAD_DB_NAME before creating uploaded dataset tables.")
    if upload_config["database"] == config.get("database"):
        raise ValueError("Uploaded dataset tables must use a separate MySQL database.")

    from dataset_io import iter_dataset_chunks
    from import_notifications import send_import_alert

    owner_id = owner_id.strip()
    dataset_id = str(uuid4())
    table_name = f"upload_{uuid4().hex}"
    import_id = start_dataset_import(
        config,
        dataset_name,
        table_name,
        file_name,
    )
    rows_inserted = 0
    try:
        rows_inserted = replace_streamed_table(
            upload_config,
            table_name,
            iter_dataset_chunks(file_path),
            profile.columns,
            profile.mysql_types,
        )
        if rows_inserted != profile.rows:
            raise ValueError(
                f"Expected {profile.rows:,} rows but imported {rows_inserted:,}."
            )
        connection = _connect(config)
        try:
            cursor = connection.cursor()
            try:
                created_at = datetime.now(timezone.utc).replace(tzinfo=None)
                cursor.execute(
                    """
                    INSERT INTO analysis_uploaded_datasets (
                        id, owner_id, dataset_name, file_name, content_type,
                        created_at, dataset_blob
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        dataset_id,
                        owner_id,
                        dataset_name,
                        file_name,
                        content_type,
                        created_at,
                        b"",
                    ),
                )
                cursor.execute(
                    """
                    INSERT INTO analysis_uploaded_dataset_tables (
                        dataset_id, owner_id, database_name, table_name, created_at
                    ) VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        dataset_id,
                        owner_id,
                        upload_config["database"],
                        table_name,
                        created_at,
                    ),
                )
                connection.commit()
            except Exception as exc:
                connection.rollback()
                if exc.__class__.__module__.startswith("mysql.connector"):
                    raise MySQLStorageError(
                        "Could not store the uploaded dataset metadata in MySQL."
                    ) from exc
                raise
            finally:
                cursor.close()
        finally:
            connection.close()
    except Exception as exc:
        try:
            _drop_mysql_table(upload_config, table_name)
        except Exception:
            logger.exception(
                "Could not remove orphan uploaded dataset table %s",
                table_name,
            )
        error_message = f"{type(exc).__name__}: {exc}"
        finish_dataset_import(
            config,
            import_id,
            status="failed",
            rows_read=profile.rows,
            rows_inserted=0,
            error_message=error_message,
        )
        notification_failures = send_import_alert(
            {
                "status": "failed",
                "dataset": dataset_name,
                "source_file": file_name,
                "table": table_name,
                "rows_read": profile.rows,
                "error": error_message,
            },
            notification_settings,
        )
        if notification_failures:
            logger.error("Upload import alert delivery failed: %s", notification_failures)
        raise

    finish_dataset_import(
        config,
        import_id,
        status="succeeded",
        rows_read=profile.rows,
        rows_inserted=rows_inserted,
    )
    notification_failures = send_import_alert(
        {
            "status": "succeeded",
            "dataset": dataset_name,
            "source_file": file_name,
            "table": table_name,
            "rows_read": profile.rows,
            "rows_inserted": rows_inserted,
        },
        notification_settings,
    )
    if notification_failures:
        logger.error("Upload import alert delivery failed: %s", notification_failures)
    return dataset_id


def _drop_mysql_table(config: Mapping[str, object], table_name: str) -> None:
    _validate_table_name(table_name)
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(f"DROP TABLE IF EXISTS {_quote_identifier(table_name)}")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def register_uploaded_dataset_table(
    config: Mapping[str, object],
    dataset_id: str,
    owner_id: str,
    database_name: str,
    table_name: str,
) -> None:
    if not owner_id.strip():
        raise ValueError("An authenticated owner ID is required for uploaded datasets.")
    _validate_table_name(table_name)
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO analysis_uploaded_dataset_tables (
                    dataset_id, owner_id, database_name, table_name, created_at
                ) VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    dataset_id,
                    owner_id.strip(),
                    database_name,
                    table_name,
                    datetime.now(timezone.utc).replace(tzinfo=None),
                ),
            )
            connection.commit()
        except Exception as exc:
            connection.rollback()
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError(
                    "Could not register the uploaded dataset table in MySQL."
                ) from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()


def list_unmapped_uploaded_datasets(config: Mapping[str, object]) -> list[dict]:
    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT d.id, d.owner_id, d.dataset_name, d.file_name, d.dataset_blob
                FROM analysis_uploaded_datasets AS d
                LEFT JOIN analysis_uploaded_dataset_tables AS t
                    ON t.dataset_id = d.id AND t.owner_id = d.owner_id
                WHERE t.dataset_id IS NULL
                ORDER BY d.created_at, d.id
                """
            )
            rows = cursor.fetchall()
        finally:
            cursor.close()
    finally:
        connection.close()

    return [
        {
            "id": row[0],
            "owner_id": row[1],
            "dataset_name": row[2],
            "file_name": row[3],
            "content": row[4],
        }
        for row in rows
    ]


def list_uploaded_datasets(
    config: Mapping[str, object],
    owner_id: str,
) -> list[dict]:
    if not owner_id.strip():
        raise ValueError("An authenticated owner ID is required to list uploaded datasets.")
    owner_id = owner_id.strip()

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT d.id, d.dataset_name, d.file_name, d.created_at,
                       t.database_name, t.table_name
                FROM analysis_uploaded_datasets AS d
                LEFT JOIN analysis_uploaded_dataset_tables AS t
                    ON t.dataset_id = d.id AND t.owner_id = d.owner_id
                WHERE d.owner_id = %s
                ORDER BY d.created_at DESC, d.id DESC
                """,
                (owner_id,),
            )
            rows = cursor.fetchall()
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not list uploaded datasets from MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()

    return [
        {
            "id": row[0],
            "dataset_name": row[1],
            "file_name": row[2],
            "created_at": row[3],
            "database_name": row[4],
            "table_name": row[5],
        }
        for row in rows
    ]


def load_uploaded_dataset(
    config: Mapping[str, object],
    owner_id: str,
    dataset_id: str,
) -> dict | None:
    if not owner_id.strip():
        raise ValueError("An authenticated owner ID is required to load uploaded datasets.")
    owner_id = owner_id.strip()

    connection = _connect(config)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                SELECT d.id, d.dataset_name, d.file_name, d.content_type,
                       d.created_at, d.dataset_blob, t.database_name, t.table_name
                FROM analysis_uploaded_datasets AS d
                LEFT JOIN analysis_uploaded_dataset_tables AS t
                    ON t.dataset_id = d.id AND t.owner_id = d.owner_id
                WHERE d.id = %s AND d.owner_id = %s
                """,
                (dataset_id, owner_id),
            )
            row = cursor.fetchone()
        except Exception as exc:
            if exc.__class__.__module__.startswith("mysql.connector"):
                raise MySQLStorageError("Could not load the uploaded dataset from MySQL.") from exc
            raise
        finally:
            cursor.close()
    finally:
        connection.close()

    if row is None:
        return None
    return {
        "id": row[0],
        "dataset_name": row[1],
        "file_name": row[2],
        "content_type": row[3],
        "created_at": row[4],
        "content": row[5],
        "database_name": row[6],
        "table_name": row[7],
    }

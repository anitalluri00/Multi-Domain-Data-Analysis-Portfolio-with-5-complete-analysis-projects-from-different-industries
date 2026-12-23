import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import pandas as pd

from mysql_data import (
    _mysql_column_type,
    _is_missing_scalar,
    merge_mysql_column_types,
    prepare_mysql_dataframe,
    validate_mysql_columns,
)


SUPPORTED_DATASET_SUFFIXES = {".csv", ".xlsx", ".parquet"}
DEFAULT_CHUNK_ROWS = 5_000
MAX_IMPORT_ROWS = 5_000_000
MAX_FILE_BYTES = 500 * 1024 * 1024
MAX_REJECT_DETAILS = 1_000
_INTERNAL_COLUMN_PREFIX = "__dataset_"


@dataclass(frozen=True)
class DatasetProfile:
    columns: list[str]
    mysql_types: list[str]
    rows: int
    sample: pd.DataFrame
    reject_count: int
    reject_details: list[dict[str, object]]


class DatasetValidationError(ValueError):
    def __init__(
        self,
        message: str,
        reject_count: int,
        reject_details: list[dict[str, object]],
        rows_read: int,
    ):
        super().__init__(message)
        self.reject_count = reject_count
        self.reject_details = reject_details
        self.rows_read = rows_read


def discover_dataset_files(dataset_path: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in dataset_path.rglob("*")
            if path.is_file() and path.suffix.casefold() in SUPPORTED_DATASET_SUFFIXES
        ),
        key=lambda path: path.relative_to(dataset_path).as_posix().casefold(),
    )


def validate_file_size(path: Path, max_bytes: int = MAX_FILE_BYTES) -> None:
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Dataset file exceeds the {max_bytes // (1024 * 1024)} MB limit.")


def _read_csv_header(path: Path) -> list[str]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            header = next((row for row in csv.reader(source) if row), None)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"Could not read the CSV header in {path.name}.") from exc
    if header is None:
        raise ValueError(f"CSV file {path.name} has no header row.")
    return validate_mysql_columns(header)


def _read_excel_header(path: Path) -> list[str]:
    try:
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = workbook.active
            header = next(worksheet.iter_rows(values_only=True), None)
        finally:
            workbook.close()
    except Exception as exc:
        raise ValueError(f"Could not read the Excel workbook {path.name}.") from exc
    if header is None or any(value is None or not str(value).strip() for value in header):
        raise ValueError(f"Excel file {path.name} has blank or missing header names.")
    return validate_mysql_columns(header)


def dataset_headers(path: Path) -> list[str]:
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return _read_csv_header(path)
    if suffix == ".xlsx":
        return _read_excel_header(path)
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet

            return validate_mysql_columns(parquet.ParquetFile(path).schema.names)
        except Exception as exc:
            raise ValueError(f"Could not read the Parquet schema in {path.name}.") from exc
    raise ValueError(f"Unsupported dataset file format: {path.suffix or '(none)'}")


def iter_dataset_chunks(
    path: Path,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> Iterator[pd.DataFrame]:
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be greater than zero.")
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        _read_csv_header(path)
        try:
            chunks = pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig",
                chunksize=chunk_rows,
            )
            yield from chunks
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse CSV file {path.name}.") from exc
        return

    if suffix == ".xlsx":
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                worksheet = workbook.active
                rows = worksheet.iter_rows(values_only=True)
                header = next(rows, None)
                if header is None:
                    raise ValueError(f"Excel file {path.name} has no header row.")
                columns = validate_mysql_columns(header)
                batch: list[tuple[object, ...]] = []
                for row in rows:
                    if all(value is None or value == "" for value in row):
                        continue
                    batch.append(tuple(row[: len(columns)]))
                    if len(batch) == chunk_rows:
                        yield pd.DataFrame(batch, columns=columns)
                        batch.clear()
                if batch:
                    yield pd.DataFrame(batch, columns=columns)
            finally:
                workbook.close()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not parse Excel file {path.name}.") from exc
        return

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet

            reader = parquet.ParquetFile(path)
            for batch in reader.iter_batches(batch_size=chunk_rows):
                yield batch.to_pandas()
        except Exception as exc:
            raise ValueError(f"Could not parse Parquet file {path.name}.") from exc
        return

    raise ValueError(f"Unsupported dataset file format: {path.suffix or '(none)'}")


def _validate_rows(
    dataframe: pd.DataFrame,
    rules: Mapping[str, object],
    first_row_number: int,
) -> tuple[int, list[dict[str, object]]]:
    issues: list[dict[str, object]] = []
    issue_count = 0
    required_columns = set(rules.get("required_columns", []))
    non_null_columns = set(rules.get("non_null_columns", []))
    minimums = rules.get("minimums", {})
    maximums = rules.get("maximums", {})
    allowed_values = rules.get("allowed_values", {})
    patterns = rules.get("patterns", {})
    constrained_columns = (
        required_columns
        | non_null_columns
        | set(minimums)
        | set(maximums)
        | set(allowed_values)
        | set(patterns)
    )
    missing = constrained_columns - set(dataframe.columns)
    if missing:
        raise ValueError(f"Validation rules refer to missing columns: {sorted(missing)}.")
    if not constrained_columns:
        return 0, []

    for offset, row in enumerate(dataframe.itertuples(index=False, name=None)):
        row_number = first_row_number + offset
        values = dict(zip(dataframe.columns, row))
        row_issues: list[dict[str, object]] = []
        for column in non_null_columns:
            value = values[column]
            if _is_missing_scalar(value) or (isinstance(value, str) and not value.strip()):
                row_issues.append(
                    {"row_number": row_number, "column": column, "reason": "required_value_missing"}
                )
        for bound_rules, comparison, reason in (
            (minimums, lambda value, bound: value < bound, "below_minimum"),
            (maximums, lambda value, bound: value > bound, "above_maximum"),
        ):
            for column, bound in bound_rules.items():
                value = values[column]
                if _is_missing_scalar(value) or value == "":
                    continue
                try:
                    invalid = comparison(float(value), float(bound))
                    issue_reason = reason
                except (TypeError, ValueError):
                    invalid = True
                    issue_reason = "not_numeric"
                if invalid:
                    row_issues.append(
                        {"row_number": row_number, "column": column, "reason": issue_reason}
                    )
        for column, allowed in allowed_values.items():
            value = values[column]
            if not _is_missing_scalar(value) and value not in allowed:
                row_issues.append(
                    {"row_number": row_number, "column": column, "reason": "value_not_allowed"}
                )
        for column, pattern in patterns.items():
            value = values[column]
            if not _is_missing_scalar(value) and not re.fullmatch(
                str(pattern),
                str(value),
            ):
                row_issues.append(
                    {"row_number": row_number, "column": column, "reason": "pattern_mismatch"}
                )
        if row_issues:
            issue_count += 1
            if len(issues) < MAX_REJECT_DETAILS:
                issues.extend(row_issues[: MAX_REJECT_DETAILS - len(issues)])
    return issue_count, issues


def profile_dataset_file(
    path: Path,
    *,
    max_rows: int = MAX_IMPORT_ROWS,
    max_bytes: int = MAX_FILE_BYTES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    validation: Mapping[str, object] | None = None,
) -> DatasetProfile:
    validate_file_size(path, max_bytes)
    columns = dataset_headers(path)
    inferred_types: list[str | None] = [None] * len(columns)
    sample_parts: list[pd.DataFrame] = []
    reject_details: list[dict[str, object]] = []
    row_count = 0
    reject_count = 0
    rules = validation or {}

    for raw_chunk in iter_dataset_chunks(path, chunk_rows=chunk_rows):
        if list(raw_chunk.columns) != columns:
            raise ValueError(f"Column names changed while reading {path.name}.")
        if raw_chunk.empty:
            continue
        prepared = prepare_mysql_dataframe(raw_chunk)
        validate_mysql_columns(prepared.columns)
        if len(sample_parts) < 1:
            sample_parts.append(prepared.head(25))
        chunk_reject_count, chunk_issues = _validate_rows(
            prepared,
            rules,
            row_count + 2,
        )
        reject_count += chunk_reject_count
        if len(reject_details) < MAX_REJECT_DETAILS:
            reject_details.extend(chunk_issues[: MAX_REJECT_DETAILS - len(reject_details)])
        for index, column in enumerate(columns):
            values = prepared.iloc[:, index].tolist()
            if not any(
                value is not None
                and not _is_missing_scalar(value)
                and not (isinstance(value, str) and not value.strip())
                for value in values
            ):
                continue
            inferred_types[index] = merge_mysql_column_types(
                inferred_types[index],
                _mysql_column_type(prepared.iloc[:, index]),
            )
        row_count += len(prepared)
        if row_count > max_rows:
            raise ValueError(f"Dataset exceeds the {max_rows:,}-row import limit.")

    if row_count == 0:
        raise ValueError(f"Dataset file {path.name} contains no data rows.")
    if reject_count:
        raise DatasetValidationError(
            f"Dataset validation rejected {reject_count:,} rows; "
            f"first {len(reject_details)} row-level issue(s) are available for the report.",
            reject_count,
            reject_details,
            row_count,
        )
    return DatasetProfile(
        columns=columns,
        mysql_types=[mysql_type or "LONGTEXT" for mysql_type in inferred_types],
        rows=row_count,
        sample=pd.concat(sample_parts, ignore_index=True),
        reject_count=reject_count,
        reject_details=reject_details,
    )


def candidate_key_columns(columns: list[str]) -> list[str]:
    return [
        column
        for column in columns
        if re.search(r"(^id$|(?:_id|_key|_uuid|_code)$|^uuid$)", column, re.IGNORECASE)
        and not column.startswith(_INTERNAL_COLUMN_PREFIX)
    ]

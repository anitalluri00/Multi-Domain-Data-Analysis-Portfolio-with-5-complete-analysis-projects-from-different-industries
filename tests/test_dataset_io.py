import pandas as pd
import pytest
from decimal import Decimal

from dataset_io import (
    DatasetValidationError,
    candidate_key_columns,
    discover_dataset_files,
    iter_dataset_chunks,
    profile_dataset_file,
)


def test_profiles_csv_in_bounded_chunks_and_infers_dates_and_decimals(tmp_path):
    source = tmp_path / "transactions.csv"
    source.write_text(
        "transaction_id,created_at,amount\n"
        "a1,2025-01-02,12.35\n"
        "a2,2025-01-03,0.10\n",
        encoding="utf-8",
    )

    profile = profile_dataset_file(source, chunk_rows=1)
    chunks = list(iter_dataset_chunks(source, chunk_rows=1))

    assert profile.columns == ["transaction_id", "created_at", "amount"]
    assert profile.mysql_types == ["LONGTEXT", "DATETIME", "DECIMAL(4, 2)"]
    assert profile.rows == 2
    assert len(chunks) == 2
    assert profile.sample["amount"].tolist() == [Decimal("12.35")]
    assert candidate_key_columns(profile.columns) == ["transaction_id"]


def test_profiles_excel_and_parquet(tmp_path):
    data = pd.DataFrame({"record_id": [1, 2], "value": [1.25, 2.5]})
    excel_path = tmp_path / "records.xlsx"
    parquet_path = tmp_path / "records.parquet"
    data.to_excel(excel_path, index=False)
    data.to_parquet(parquet_path, index=False)

    assert profile_dataset_file(excel_path, chunk_rows=1).rows == 2
    assert profile_dataset_file(parquet_path, chunk_rows=1).rows == 2
    assert len(list(iter_dataset_chunks(excel_path, chunk_rows=1))) == 2
    assert len(list(iter_dataset_chunks(parquet_path, chunk_rows=1))) == 2


def test_discovery_includes_supported_files_and_sorts_paths(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "z.csv").write_text("id\n1\n", encoding="utf-8")
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    (nested / "b.parquet").touch()

    assert [path.name for path in discover_dataset_files(tmp_path)] == [
        "b.parquet",
        "z.csv",
    ]


def test_profile_reports_row_level_validation_failures(tmp_path):
    source = tmp_path / "ages.csv"
    source.write_text("record_id,age\n1,12\n2,-1\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError) as error:
        profile_dataset_file(
            source,
            chunk_rows=1,
            validation={
                "non_null_columns": ["record_id"],
                "minimums": {"age": 0},
            },
        )

    assert error.value.reject_count == 1
    assert error.value.rows_read == 2
    assert error.value.reject_details == [
        {"row_number": 3, "column": "age", "reason": "below_minimum"}
    ]


def test_profile_enforces_byte_and_row_limits(tmp_path):
    source = tmp_path / "too_many.csv"
    source.write_text("id\n1\n2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="1-row import limit"):
        profile_dataset_file(source, max_rows=1)
    with pytest.raises(ValueError, match="0 MB limit"):
        profile_dataset_file(source, max_bytes=1)

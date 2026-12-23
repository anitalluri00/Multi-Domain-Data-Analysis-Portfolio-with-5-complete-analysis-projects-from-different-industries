import argparse
import csv
import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
from dotenv import load_dotenv

from dataset_io import (
    DatasetProfile,
    DatasetValidationError,
    MAX_FILE_BYTES,
    MAX_IMPORT_ROWS,
    candidate_key_columns,
    discover_dataset_files,
    iter_dataset_chunks,
    profile_dataset_file,
)
from import_notifications import send_import_alert
from mysql_data import (
    finish_dataset_import,
    get_mysql_config,
    initialize_mysql_application_tables,
    list_unmapped_uploaded_datasets,
    prepare_mysql_csv,
    prepare_mysql_dataframe,
    reconcile_prebuilt_snapshot,
    record_prebuilt_dataset_table,
    register_uploaded_dataset_table,
    replace_prebuilt_table,
    replace_streamed_table,
    start_dataset_import,
    validate_mysql_columns,
)
from prebuilt_datasets import PREBUILT_DATASETS, download_kaggle_dataset


MAX_LEGACY_UPLOAD_BYTES = 25 * 1024 * 1024
logger = logging.getLogger(__name__)


def _read_dataset_csv(csv_file: Path, domain: str) -> pd.DataFrame:
    try:
        with csv_file.open(encoding="utf-8-sig", newline="") as source:
            header = next((row for row in csv.reader(source) if row), None)
    except csv.Error as exc:
        raise ValueError(f"Could not parse the CSV header for the {domain} dataset.") from exc

    if header is None:
        raise ValueError(f"The first CSV for the {domain} dataset has no header.")
    validate_mysql_columns(header)

    dataframe = pd.read_csv(
        csv_file,
        dtype=str,
        keep_default_na=False,
        nrows=MAX_IMPORT_ROWS + 1,
    )
    if dataframe.empty:
        raise ValueError(f"The first CSV for the {domain} dataset contains no rows.")
    if len(dataframe) > MAX_IMPORT_ROWS:
        raise ValueError(
            f"The first CSV for the {domain} dataset exceeds the "
            f"{MAX_IMPORT_ROWS:,}-row import limit."
        )
    validate_mysql_columns(dataframe.columns)
    return prepare_mysql_dataframe(dataframe)


def _table_name_for_file(base_table: str, source_file: str, first_file: bool) -> str:
    if first_file:
        return base_table
    stem = Path(source_file).stem.casefold()
    slug = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_") or "file"
    suffix_hash = hashlib.sha256(source_file.encode("utf-8")).hexdigest()[:8]
    suffix = f"_{slug[:18]}_{suffix_hash}"
    return f"{base_table[:64 - len(suffix)]}{suffix}"


def _keys_for_file(
    dataset: Mapping[str, object],
    relative_file: str,
) -> Sequence[str] | None:
    by_file = dataset.get("file_key_columns", {})
    if isinstance(by_file, Mapping):
        configured = by_file.get(relative_file)
        if configured:
            return configured
    keys = dataset.get("key_columns")
    return keys if keys else None


def _write_reject_report(
    table_name: str,
    details: list[dict[str, object]],
) -> Path:
    report_dir = Path(os.environ.get("IMPORT_REPORT_DIR", "import_reports"))
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{table_name}_rejected_rows.csv"
    with report_path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(
            report,
            fieldnames=("row_number", "column", "reason"),
        )
        writer.writeheader()
        writer.writerows(details)
    return report_path


def _profile_dataset_file(
    path: Path,
    dataset: Mapping[str, object],
) -> DatasetProfile:
    validation = dataset.get("validation", {})
    if not isinstance(validation, Mapping):
        raise ValueError("Dataset validation rules must be a mapping.")
    return profile_dataset_file(
        path,
        max_rows=MAX_IMPORT_ROWS,
        max_bytes=MAX_FILE_BYTES,
        validation=validation,
    )


def _process_dataset_file(
    config: dict,
    domain: str,
    dataset: Mapping[str, object],
    dataset_root: Path,
    source_path: Path,
    *,
    dry_run: bool,
) -> bool:
    relative_file = source_path.relative_to(dataset_root).as_posix()
    table_name = _table_name_for_file(
        str(dataset["table"]),
        relative_file,
        first_file=relative_file == discover_dataset_files(dataset_root)[0].relative_to(dataset_root).as_posix(),
    )
    import_id = (
        None
        if dry_run
        else start_dataset_import(config, domain, table_name, relative_file)
    )
    try:
        profile = _profile_dataset_file(source_path, dataset)
    except DatasetValidationError as exc:
        if dry_run:
            report_path = _write_reject_report(table_name, exc.reject_details)
            print(
                f"Validation failed for {domain}/{relative_file}: {exc}; "
                f"report: {report_path}"
            )
            return False
        report_path = _write_reject_report(table_name, exc.reject_details)
        message = f"{exc}; row-level report: {report_path}"
        finish_dataset_import(
            config,
            import_id,
            status="failed",
            rows_read=exc.rows_read,
            rows_inserted=0,
            rows_rejected=exc.reject_count,
            error_message=message,
        )
        send_import_alert(
            {
                "status": "failed",
                "dataset": domain,
                "source_file": relative_file,
                "table": table_name,
                "error": message,
            }
        )
        logger.error("Dataset validation failed for %s/%s: %s", domain, relative_file, message)
        return False
    except Exception as exc:
        if dry_run:
            print(
                f"Validation failed for {domain}/{relative_file}: "
                f"{type(exc).__name__}: {exc}"
            )
            return False
        message = f"{type(exc).__name__}: {exc}"
        finish_dataset_import(
            config,
            import_id,
            status="failed",
            rows_read=0,
            rows_inserted=0,
            error_message=message,
        )
        send_import_alert(
            {
                "status": "failed",
                "dataset": domain,
                "source_file": relative_file,
                "table": table_name,
                "error": message,
            }
        )
        logger.error("Dataset validation failed for %s/%s: %s", domain, relative_file, message)
        return False

    keys = _keys_for_file(dataset, relative_file)
    candidates = candidate_key_columns(profile.columns)
    if dry_run:
        print(
            f"{domain}/{relative_file}: {profile.rows:,} rows, "
            f"{len(profile.columns)} columns, MySQL types={profile.mysql_types}, "
            f"candidate keys requiring review={candidates or 'none'}"
        )
        if keys:
            print(f"  configured key columns: {list(keys)}")
        return True

    if import_id is None:
        raise RuntimeError("Import audit record was not created.")
    rows_inserted = rows_updated = rows_deleted = 0
    try:
        chunks = iter_dataset_chunks(source_path)
        if keys:
            result = reconcile_prebuilt_snapshot(
                config,
                table_name,
                chunks,
                profile.columns,
                profile.mysql_types,
                keys,
            )
            rows_inserted = result["rows_inserted"]
            rows_updated = result["rows_updated"]
            rows_deleted = result["rows_deleted"]
        else:
            rows_inserted = replace_streamed_table(
                config,
                table_name,
                chunks,
                profile.columns,
                profile.mysql_types,
                clear_dataset_state=True,
            )
        record_prebuilt_dataset_table(
            config,
            domain,
            relative_file,
            table_name,
            profile.rows,
        )
        finish_dataset_import(
            config,
            import_id,
            status="succeeded",
            rows_read=profile.rows,
            rows_inserted=rows_inserted,
            rows_updated=rows_updated,
            rows_deleted=rows_deleted,
        )
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        finish_dataset_import(
            config,
            import_id,
            status="failed",
            rows_read=profile.rows,
            rows_inserted=rows_inserted,
            rows_updated=rows_updated,
            rows_deleted=rows_deleted,
            error_message=message,
        )
        send_import_alert(
            {
                "status": "failed",
                "dataset": domain,
                "source_file": relative_file,
                "table": table_name,
                "rows_read": profile.rows,
                "error": message,
            }
        )
        logger.error("Dataset import failed for %s/%s: %s", domain, relative_file, message)
        return False

    alert_failures = send_import_alert(
        {
            "status": "succeeded",
            "dataset": domain,
            "source_file": relative_file,
            "table": table_name,
            "rows_read": profile.rows,
            "rows_inserted": rows_inserted,
            "rows_updated": rows_updated,
            "rows_deleted": rows_deleted,
        }
    )
    if alert_failures:
        logger.error("Import succeeded but notification delivery failed: %s", alert_failures)
    mode = "keyed snapshot" if keys else "atomic full snapshot (no reviewed key configured)"
    print(
        f"Imported {domain}/{relative_file} to {config['database']}.{table_name}: "
        f"{profile.rows:,} rows; inserted {rows_inserted:,}, updated "
        f"{rows_updated:,}, deleted {rows_deleted:,} ({mode})."
    )
    return True


def migrate_legacy_uploaded_datasets(
    config: dict,
    upload_config: dict,
    unmapped_uploads: list[dict],
) -> list[str]:
    failures = []
    for uploaded in unmapped_uploads:
        table_name = f"upload_{uploaded['id'].replace('-', '')}"
        import_id = start_dataset_import(
            config,
            f"Upload migration: {uploaded['dataset_name']}",
            table_name,
            uploaded["file_name"],
        )
        rows_read = 0
        rows_inserted = 0
        try:
            file_bytes = uploaded["content"]
            if len(file_bytes) > MAX_LEGACY_UPLOAD_BYTES:
                raise ValueError("The uploaded CSV exceeds the 25 MB migration limit.")
            dataframe = prepare_mysql_csv(file_bytes, MAX_IMPORT_ROWS)
            rows_read = len(dataframe)
            rows_inserted = replace_prebuilt_table(
                upload_config,
                table_name,
                dataframe,
            )
            register_uploaded_dataset_table(
                config,
                uploaded["id"],
                uploaded["owner_id"],
                str(upload_config["database"]),
                table_name,
            )
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            finish_dataset_import(
                config,
                import_id,
                status="failed",
                rows_read=rows_read,
                rows_inserted=rows_inserted,
                error_message=error_message,
            )
            logger.error(
                "Could not migrate uploaded dataset %s: %s",
                uploaded["id"],
                error_message,
            )
            failures.append(uploaded["id"])
            continue

        finish_dataset_import(
            config,
            import_id,
            status="succeeded",
            rows_read=rows_read,
            rows_inserted=rows_inserted,
        )
        print(
            f"Migrated uploaded dataset {uploaded['id']} to "
            f"{config['database']}.{table_name} ({rows_inserted:,} rows)."
        )
    return failures


def seed_prebuilt_datasets(*, dry_run: bool = False) -> None:
    load_dotenv()
    config = {}
    seed_environment = dict(os.environ)
    if not dry_run:
        seed_user = os.environ.get("SEED_DB_USER", "").strip()
        seed_password = os.environ.get("SEED_DB_PASSWORD", "")
        if not seed_user or not seed_password:
            raise ValueError("Set SEED_DB_USER and SEED_DB_PASSWORD for the one-time import.")
        seed_environment["DB_USER"] = seed_user
        seed_environment["DB_PASSWORD"] = seed_password
        config = get_mysql_config(seed_environment, require_database=True)
        initialize_mysql_application_tables(config)

    failures: list[str] = []
    for domain, dataset in PREBUILT_DATASETS.items():
        try:
            dataset_path = Path(download_kaggle_dataset(dataset["key"]))
            data_files = discover_dataset_files(dataset_path)
            if not data_files:
                raise RuntimeError(
                    f"No supported CSV, XLSX, or Parquet files found for {domain}."
                )
            for source_path in data_files:
                ok = _process_dataset_file(
                    config,
                    domain,
                    dataset,
                    dataset_path,
                    source_path,
                    dry_run=dry_run,
                )
                if not ok:
                    failures.append(f"{domain}/{source_path.name}")
        except Exception as exc:
            if dry_run:
                logger.error("Dataset dry-run failed for %s: %s", domain, exc)
                print(f"Dry-run failed for {domain}: {type(exc).__name__}: {exc}")
            else:
                table_name = str(dataset["table"])
                import_id = start_dataset_import(
                    config,
                    domain,
                    table_name,
                )
                message = f"{type(exc).__name__}: {exc}"
                finish_dataset_import(
                    config,
                    import_id,
                    status="failed",
                    rows_read=0,
                    rows_inserted=0,
                    error_message=message,
                )
                send_import_alert(
                    {
                        "status": "failed",
                        "dataset": domain,
                        "table": table_name,
                        "error": message,
                    }
                )
                logger.error("Dataset discovery failed for %s: %s", domain, message)
                failures.append(domain)

    if dry_run:
        if failures:
            raise RuntimeError(
                "Dataset dry-run failed for: " + ", ".join(failures)
            )
        return

    unmapped_uploads = list_unmapped_uploaded_datasets(config)
    migration_failures = []
    if unmapped_uploads:
        upload_environment = dict(seed_environment)
        upload_environment["DB_NAME"] = os.environ.get("UPLOAD_DB_NAME", "").strip()
        upload_config = get_mysql_config(upload_environment, require_database=True)
        if upload_config["database"] == config["database"]:
            raise ValueError("Set UPLOAD_DB_NAME to a separate database from DB_NAME.")
        migration_failures = migrate_legacy_uploaded_datasets(
            config,
            upload_config,
            unmapped_uploads,
        )
    if failures or migration_failures:
        failure_summary = failures + [
            f"upload:{dataset_id}" for dataset_id in migration_failures
        ]
        raise RuntimeError(
            "One or more dataset imports failed: " + ", ".join(failure_summary)
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import registered datasets into MySQL.")
    parser.add_argument(
        "--dry-run",
        "--suggest-keys",
        action="store_true",
        help="Download and validate every supported file, then report schema and candidate keys without writing to MySQL.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    seed_prebuilt_datasets(dry_run=_parse_args().dry_run)

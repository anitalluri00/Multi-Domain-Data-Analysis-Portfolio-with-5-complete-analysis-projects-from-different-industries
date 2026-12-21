import io
import joblib
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DB_PATH = Path(os.environ.get("EXPERIMENT_DB_PATH", "experiments.db"))


def init_experiment_store(db_path=None):
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                target_column TEXT NOT NULL,
                task_type TEXT NOT NULL,
                folds INTEGER NOT NULL,
                search_strategy TEXT NOT NULL,
                scoring_metric TEXT NOT NULL,
                leaderboard_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                pipeline_blob BLOB NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            )
            """
        )


def save_experiment(db_path, record):
    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO experiments (
                created_at, dataset_name, target_column, task_type, folds,
                search_strategy, scoring_metric, leaderboard_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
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
        return int(cursor.lastrowid)


def register_model(db_path, experiment_id, model_name, pipeline, metadata):
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    with sqlite3.connect(db_path) as connection:
        version = connection.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM model_registry WHERE model_name = ?",
            (model_name,),
        ).fetchone()[0]
        cursor = connection.execute(
            """
            INSERT INTO model_registry (
                experiment_id, created_at, model_name, version,
                status, pipeline_blob, metadata_json
            ) VALUES (?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                experiment_id,
                datetime.now(timezone.utc).isoformat(),
                model_name,
                version,
                sqlite3.Binary(buffer.getvalue()),
                metadata,
            ),
        )
        connection.execute(
            "UPDATE model_registry SET status = 'archived' WHERE model_name = ? AND id != ?",
            (model_name, cursor.lastrowid),
        )
        return int(cursor.lastrowid), int(version)


def list_experiments(db_path):
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def list_registered_models(db_path):
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT id, experiment_id, created_at, model_name, version, status FROM model_registry ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def load_registered_model(db_path, model_id):
    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT pipeline_blob, metadata_json FROM model_registry WHERE id = ?",
            (model_id,),
        ).fetchone()
    if row is None:
        return None
    return joblib.load(io.BytesIO(row[0])), row[1]


def build_feature_schema(feature_frame, text_columns=None):
    schema = {}
    text_columns = set(text_columns or [])
    for column in feature_frame.columns:
        series = feature_frame[column]
        if column in text_columns:
            schema[column] = {"type": "text"}
        elif pd.api.types.is_numeric_dtype(series):
            clean = pd.to_numeric(series, errors="coerce").dropna()
            schema[column] = {
                "type": "numeric",
                "minimum": float(clean.min()) if not clean.empty else None,
                "maximum": float(clean.max()) if not clean.empty else None,
            }
        else:
            schema[column] = {
                "type": "categorical",
                "allowed": sorted(map(str, series.dropna().astype(str).unique().tolist()))[:100],
            }
    return schema


def validate_inference_payload(payload, feature_schema):
    errors = []
    for column, rules in feature_schema.items():
        if column not in payload:
            errors.append(f"Missing feature: {column}")
            continue
        value = payload[column]
        if rules["type"] == "numeric":
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                errors.append(f"{column} must be numeric")
                continue
            if rules["minimum"] is not None and numeric < rules["minimum"]:
                errors.append(f"{column} is below training minimum {rules['minimum']}")
            if rules["maximum"] is not None and numeric > rules["maximum"]:
                errors.append(f"{column} is above training maximum {rules['maximum']}")
        elif rules["type"] == "categorical" and rules["allowed"]:
            if str(value) not in rules["allowed"]:
                errors.append(f"{column} is outside the known training categories")
    return errors

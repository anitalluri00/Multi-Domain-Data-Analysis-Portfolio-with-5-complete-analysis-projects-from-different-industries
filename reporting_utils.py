from __future__ import annotations

import html
import io
import json
import math
import platform
import re
import zipfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd


def _safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return safe or "analysis"


def _json_value(value):
    if isinstance(value, pd.DataFrame):
        return _json_value(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _dataset_profile(dataframe: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Column": column,
                "Type": str(dataframe[column].dtype),
                "Rows": len(dataframe),
                "Missing": int(dataframe[column].isna().sum()),
                "Missing %": float(dataframe[column].isna().mean() * 100),
                "Unique": int(dataframe[column].nunique(dropna=True)),
            }
            for column in dataframe.columns
        ]
    )


def build_reproducibility_report(
    dataset_name: str,
    dataframe: pd.DataFrame,
    artifacts: dict[str, object],
    *,
    configuration: dict[str, object] | None = None,
    include_data: bool = False,
) -> tuple[bytes, bytes]:
    profile = _dataset_profile(dataframe)
    timestamp = datetime.now(timezone.utc).isoformat()
    environment = {
        "generated_at_utc": timestamp,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: _package_version(package)
            for package in ("numpy", "pandas", "scipy", "scikit-learn", "streamlit")
        },
        "random_state": 42,
    }

    artifact_sections = []
    archive_buffer = io.BytesIO()
    safe_dataset_name = _safe_filename(dataset_name)
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "dataset_profile.csv",
            profile.to_csv(index=False),
        )
        archive.writestr(
            "environment.json",
            json.dumps(environment, indent=2, default=str),
        )
        archive.writestr(
            "configuration.json",
            json.dumps(_json_value(configuration or {}), indent=2, default=str),
        )

        for workflow_name, result in artifacts.items():
            safe_workflow = _safe_filename(workflow_name)
            if isinstance(result, pd.DataFrame):
                artifact_sections.append(
                    (
                        workflow_name,
                        result.to_html(index=False, border=0, escape=True),
                    )
                )
                archive.writestr(
                    f"artifacts/{safe_workflow}.csv",
                    result.to_csv(index=False),
                )
            else:
                safe_result = _json_value(result)
                archive.writestr(
                    f"artifacts/{safe_workflow}.json",
                    json.dumps(safe_result, indent=2, default=str, allow_nan=False),
                )
                if isinstance(safe_result, dict):
                    for child_name, child_value in safe_result.items():
                        if isinstance(child_value, list) and child_value and all(
                            isinstance(row, dict) for row in child_value
                        ):
                            child_frame = pd.DataFrame(child_value)
                            archive.writestr(
                                f"artifacts/{safe_workflow}_{_safe_filename(str(child_name))}.csv",
                                child_frame.to_csv(index=False),
                            )
                    summary = pd.DataFrame(
                        {
                            "Setting": list(safe_result.keys()),
                            "Value": [
                                json.dumps(value, default=str)
                                if isinstance(value, (dict, list))
                                else str(value)
                                for value in safe_result.values()
                            ],
                        }
                    )
                    artifact_sections.append(
                        (
                            workflow_name,
                            summary.to_html(index=False, border=0, escape=True),
                        )
                    )

        if include_data:
            archive.writestr(
                f"{safe_dataset_name}_data.csv",
                dataframe.to_csv(index=False),
            )

        profile_html = profile.to_html(index=False, border=0, escape=True)
        section_html = "".join(
            f"<h2>{html.escape(title)}</h2>{content}"
            for title, content in artifact_sections
        )
        report_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(dataset_name)} report</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#243247}}
table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{border:1px solid #d5dbe5;padding:.5rem;text-align:left}}
th{{background:#eef2f8}}h1,h2{{color:#263b65}}small{{color:#52627a}}</style></head>
<body><h1>{html.escape(dataset_name)} analysis report</h1>
<small>Generated {html.escape(timestamp)} · {len(dataframe):,} rows · {len(dataframe.columns)} columns</small>
<h2>Dataset profile</h2>{profile_html}{section_html}
<h2>Reproducibility details</h2><pre>{html.escape(json.dumps(environment, indent=2))}</pre>
<p>Raw dataset rows are {"" if include_data else "not "}included in the ZIP export.</p>
</body></html>""".encode("utf-8")
        archive.writestr("report.html", report_html)

    return report_html, archive_buffer.getvalue()

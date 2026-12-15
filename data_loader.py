import os
import tempfile
import zipfile
import re

import pandas as pd


def safe_upload_name(name):
    name = os.path.basename(str(name))
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def read_uploaded_files(uploaded_files, max_rows=100000):
    frames = []

    for upload in uploaded_files:
        name = safe_upload_name(upload.name)
        suffix = os.path.splitext(name)[1].lower()

        if suffix == ".zip":
            temp_dir = tempfile.mkdtemp()
            with zipfile.ZipFile(upload) as archive:
                for member in archive.infolist():
                    member_name = safe_upload_name(member.filename)
                    if member.is_dir() or not member_name.lower().endswith((".csv", ".xlsx", ".parquet")):
                        continue
                    member_path = os.path.join(temp_dir, member_name)
                    with open(member_path, "wb") as extracted:
                        extracted.write(archive.read(member))
                    suffix_inner = os.path.splitext(member_name)[1].lower()
                    if suffix_inner == ".csv":
                        frame = pd.read_csv(member_path, nrows=max_rows)
                    elif suffix_inner == ".xlsx":
                        frame = pd.read_excel(member_path, nrows=max_rows)
                    else:
                        frame = pd.read_parquet(member_path)
                    frame["__source_file"] = member_name
                    frames.append(frame)
        elif suffix == ".csv":
            frames.append(pd.read_csv(upload, nrows=max_rows))
        elif suffix == ".xlsx":
            frames.append(pd.read_excel(upload, nrows=max_rows))
        elif suffix == ".parquet":
            frames.append(pd.read_parquet(upload))

    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]

    columns = list(dict.fromkeys(col for frame in frames for col in frame.columns))
    aligned = [frame.reindex(columns=columns) for frame in frames]
    return pd.concat(aligned, ignore_index=True)


def extract_datetime_features(df, datetime_columns):
    enriched = df.copy()
    for column in datetime_columns:
        parsed = pd.to_datetime(enriched[column], errors="coerce")
        prefix = f"{column}_"
        enriched[f"{prefix}year"] = parsed.dt.year
        enriched[f"{prefix}month"] = parsed.dt.month
        enriched[f"{prefix}day"] = parsed.dt.day
        enriched[f"{prefix}weekday"] = parsed.dt.weekday
        enriched[f"{prefix}hour"] = parsed.dt.hour
    return enriched

import io
import json
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)


def build_profile(df):
    rows = []
    for column in df.columns:
        series = df[column]
        rows.append({
            "Column": column,
            "Type": str(series.dtype),
            "Missing": int(series.isna().sum()),
            "Missing %": round(float(series.isna().mean() * 100), 2),
            "Unique": int(series.nunique(dropna=True)),
            "Examples": ", ".join(map(str, series.dropna().head(3).tolist())),
        })
    return pd.DataFrame(rows)

def calculate_readiness(df):
    checks = {}
    missing_rate = float(df.isna().mean().mean())
    duplicate_rate = float(df.duplicated().mean())
    constant_columns = sum(df[col].nunique(dropna=True) <= 1 for col in df.columns)
    checks["Missing rate"] = (missing_rate, "Good" if missing_rate < 0.05 else "Review")
    checks["Duplicate rate"] = (duplicate_rate, "Good" if duplicate_rate < 0.01 else "Review")
    checks["Constant columns"] = (constant_columns, "Good" if constant_columns == 0 else "Review")
    penalties = missing_rate * 40 + duplicate_rate * 30
    penalties += (constant_columns / max(len(df.columns), 1)) * 30
    score = max(0, int(round(100 - penalties)))
    return score, checks


def plot_confusion_matrix(y_true, y_pred, labels):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred),
        display_labels=labels,
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    fig.tight_layout()
    return fig


def plot_residuals(y_true, y_pred):
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set(title="Residuals vs predictions", xlabel="Prediction", ylabel="Residual")
    axes[1].hist(residuals, bins=30)
    axes[1].set(title="Residual distribution", xlabel="Residual")
    fig.tight_layout()
    return fig


def build_html_report(title, profile, leaderboard, extra_sections=None):
    sections = extra_sections or {}
    profile_html = profile.to_html(index=False, border=0, escape=True)
    leaderboard_html = (
        leaderboard.to_html(index=False, border=0, escape=True)
        if leaderboard is not None
        else ""
    )
    extra_html = "".join(
        f"<h2>{section_title}</h2>{content}"
        for section_title, content in sections.items()
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:Arial,sans-serif;margin:40px;color:#25324a}}
table{{border-collapse:collapse;width:100%;margin-bottom:24px}}
th,td{{border:1px solid #ddd;padding:8px;text-align:left;font-size:13px}}
th{{background:#edf2f7}}h1,h2{{color:#5b21b6}}</style></head>
<body><h1>{title}</h1>{extra_html}<h2>Dataset profile</h2>{profile_html}
<h2>Model leaderboard</h2>{leaderboard_html}</body></html>""".encode("utf-8")


def build_pdf_report(title, profile, leaderboard, readiness_score=None):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    output = io.BytesIO()
    document = SimpleDocTemplate(output, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]

    if readiness_score is not None:
        story.append(Paragraph(f"Dataset readiness score: {readiness_score}/100", styles["Heading2"]))

    story.append(Paragraph("Dataset profile", styles["Heading2"]))
    profile_data = [profile.columns.tolist()] + profile.fillna("").astype(str).values.tolist()
    profile_table = Table(profile_data[:41], repeatRows=1)
    profile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
    ]))
    story.append(profile_table)

    if leaderboard is not None:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Model leaderboard", styles["Heading2"]))
        leaderboard_data = [
            leaderboard.columns.tolist(),
            *leaderboard.fillna("").astype(str).values.tolist(),
        ]
        leaderboard_table = Table(leaderboard_data, repeatRows=1)
        leaderboard_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
        ]))
        story.append(leaderboard_table)

    document.build(story)
    return output.getvalue()


def build_reproducibility_package(
    title,
    processed_df,
    profile,
    leaderboard,
    preprocessing_config,
    experiment_metadata,
):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("processed_data.csv", processed_df.to_csv(index=False))
        archive.writestr("dataset_profile.csv", profile.to_csv(index=False))
        archive.writestr("model_leaderboard.csv", leaderboard.to_csv(index=False))
        archive.writestr(
            "preprocessing_config.json",
            json.dumps(preprocessing_config, indent=2, default=str),
        )
        archive.writestr(
            "experiment_metadata.json",
            json.dumps(experiment_metadata, indent=2, default=str),
        )
        archive.writestr(
            "README.txt",
            (
                f"{title}\n\n"
                "Contents:\n"
                "- processed_data.csv: feature matrix plus target, when available\n"
                "- dataset_profile.csv: profile summary\n"
                "- model_leaderboard.csv: cross-validation results\n"
                "- preprocessing_config.json: imputation and feature settings\n"
                "- experiment_metadata.json: experiment configuration and target\n"
            ),
        )
    return output.getvalue()

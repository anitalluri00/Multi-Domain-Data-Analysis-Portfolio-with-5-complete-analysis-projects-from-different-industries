import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import partial_dependence
from sklearn.metrics import accuracy_score, f1_score


def build_partial_dependence(pipe, frame, feature):
    values = partial_dependence(
        pipe,
        frame,
        features=[feature],
        kind="average",
        grid_resolution=30,
    )
    grid = values["grid_values"][0]
    average = values["average"][0]
    if average.ndim > 1:
        average = average[-1]
    return pd.DataFrame({"Feature value": grid, "Average response": average})


def build_feature_interactions(pipe, frame, y, feature_a, feature_b):
    baseline = pipe.predict(frame)
    low_a = frame.copy()
    low_a[feature_a] = frame[feature_a].min()
    high_a = frame.copy()
    high_a[feature_a] = frame[feature_a].max()

    low_low = low_a.copy()
    low_low[feature_b] = frame[feature_b].min()
    high_high = high_a.copy()
    high_high[feature_b] = frame[feature_b].max()

    interaction = pipe.predict(high_high) - pipe.predict(low_low)
    if np.issubdtype(np.asarray(interaction).dtype, np.floating):
        effect = float(np.mean(interaction - np.mean(baseline)))
    else:
        effect = float(np.mean(interaction != np.asarray(baseline)))
    return effect


def build_individual_explanation(pipe, frame, row_index=0):
    row = frame.iloc[[row_index]].copy()
    baseline = float(np.mean(pipe.predict(frame)))
    prediction = float(np.asarray(pipe.predict(row))[0])
    contributions = []
    for column in frame.columns:
        perturbed = row.copy()
        if pd.api.types.is_numeric_dtype(frame[column]):
            perturbed[column] = frame[column].median()
        else:
            perturbed[column] = frame[column].mode(dropna=True).iloc[0] if not frame[column].mode(dropna=True).empty else ""
        perturbed_prediction = float(np.asarray(pipe.predict(perturbed))[0])
        contributions.append({
            "Feature": column,
            "Approximate effect": prediction - perturbed_prediction,
        })
    return prediction, pd.DataFrame(contributions).sort_values(
        "Approximate effect",
        key=np.abs,
        ascending=False,
    )


def calculate_fairness(y_true, y_pred, sensitive_values):
    data = pd.DataFrame({
        "truth": np.asarray(y_true).reshape(-1),
        "prediction": np.asarray(y_pred).reshape(-1),
        "group": sensitive_values,
    })
    rows = []
    for group, subset in data.groupby("group", dropna=False):
        rows.append({
            "Group": str(group),
            "Selection rate": float(np.mean(subset["prediction"] == 1)) if subset["prediction"].nunique() else 0.0,
            "Accuracy": float(accuracy_score(subset["truth"], subset["prediction"])),
            "F1": float(f1_score(subset["truth"], subset["prediction"], average="weighted", zero_division=0)),
            "Count": int(len(subset)),
        })
    report = pd.DataFrame(rows)
    if len(report) > 1:
        report["Selection-rate gap"] = report["Selection rate"] - report["Selection rate"].max()
        report["Accuracy gap"] = report["Accuracy"] - report["Accuracy"].max()
    return report

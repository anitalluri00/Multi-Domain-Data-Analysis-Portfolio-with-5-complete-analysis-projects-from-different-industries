import numpy as np
import pandas as pd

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
    grid = values.get("grid_values", values.get("values"))[0]
    average = values["average"][0]
    if average.ndim > 1:
        average = average[-1]
    return pd.DataFrame({"Feature value": grid, "Average response": average})


def build_feature_interactions(pipe, frame, y, feature_a, feature_b):
    if feature_a not in frame or feature_b not in frame:
        raise ValueError("Both interaction features must be present in the input data.")
    if frame.empty:
        raise ValueError("Interaction analysis requires at least one row.")

    baseline = np.asarray(pipe.predict(frame))
    low_a = frame.copy()
    low_a[feature_a] = frame[feature_a].min()
    high_a = frame.copy()
    high_a[feature_a] = frame[feature_a].max()

    low_low = low_a.copy()
    low_low[feature_b] = frame[feature_b].min()
    high_high = high_a.copy()
    high_high[feature_b] = frame[feature_b].max()

    interaction = np.asarray(pipe.predict(high_high)) - np.asarray(pipe.predict(low_low))
    if np.issubdtype(interaction.dtype, np.floating):
        return float(np.mean(interaction - np.mean(baseline)))
    return float(np.mean(interaction != baseline))


def build_individual_explanation(pipe, frame, row_index=0):
    if row_index < 0 or row_index >= len(frame):
        raise IndexError("row_index is outside the input data.")

    row = frame.iloc[[row_index]].copy()
    prediction = np.asarray(pipe.predict(row)).reshape(-1)[0]
    contributions = []
    for column in frame.columns:
        perturbed = row.copy()
        if pd.api.types.is_numeric_dtype(frame[column]):
            perturbed[column] = frame[column].median()
        else:
            mode = frame[column].mode(dropna=True)
            perturbed[column] = mode.iloc[0] if not mode.empty else ""
        perturbed_prediction = np.asarray(pipe.predict(perturbed)).reshape(-1)[0]
        contributions.append({
            "Feature": column,
            "Approximate effect": float(prediction - perturbed_prediction),
        })
    explanation = pd.DataFrame(contributions).sort_values(
        "Approximate effect",
        key=np.abs,
        ascending=False,
    )
    return float(prediction), explanation


def calculate_fairness(y_true, y_pred, sensitive_values):
    truth = np.asarray(y_true).reshape(-1)
    prediction = np.asarray(y_pred).reshape(-1)
    groups = np.asarray(sensitive_values).reshape(-1)
    if not (len(truth) == len(prediction) == len(groups)):
        raise ValueError("Truth, predictions, and sensitive values must have equal lengths.")

    data = pd.DataFrame({
        "truth": truth,
        "prediction": prediction,
        "group": groups,
    })
    rows = []
    for group, subset in data.groupby("group", dropna=False):
        rows.append({
            "Group": str(group),
            "Selection rate": float(np.mean(subset["prediction"] == 1)),
            "Accuracy": float(accuracy_score(subset["truth"], subset["prediction"])),
            "F1": float(f1_score(
                subset["truth"],
                subset["prediction"],
                average="weighted",
                zero_division=0,
            )),
            "Count": int(len(subset)),
        })

    report = pd.DataFrame(rows)
    if len(report) > 1:
        report["Selection-rate gap"] = report["Selection rate"] - report["Selection rate"].max()
        report["Accuracy gap"] = report["Accuracy"] - report["Accuracy"].max()
    return report

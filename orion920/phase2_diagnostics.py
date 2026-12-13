
from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ["DOWN", "FLAT", "UP"]


def _confusion_matrix(actual, predicted):
    matrix = np.zeros((3, 3), dtype=int)

    for true_label, pred_label in zip(actual, predicted):
        if true_label in CLASSES and pred_label in CLASSES:
            i = CLASSES.index(true_label)
            j = CLASSES.index(pred_label)
            matrix[i, j] += 1

    return matrix


def _classification_metrics(matrix):
    total = matrix.sum()

    if total == 0:
        return {}

    rows = []

    for i, label in enumerate(CLASSES):
        tp = matrix[i, i]
        actual_count = matrix[i, :].sum()
        predicted_count = matrix[:, i].sum()

        recall = tp / actual_count if actual_count else np.nan
        precision = tp / predicted_count if predicted_count else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        rows.append({
            "class": label,
            "actual_count": int(actual_count),
            "predicted_count": int(predicted_count),
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    details = pd.DataFrame(rows)

    return {
        "observations": int(total),
        "accuracy": float(np.trace(matrix) / total),
        "balanced_accuracy": float(details["recall"].mean()),
        "macro_precision": float(details["precision"].mean()),
        "macro_recall": float(details["recall"].mean()),
        "macro_f1": float(details["f1_score"].mean()),
        "class_metrics": details,
        "confusion_matrix": matrix,
    }


def run_model_diagnostics(predictions, fold_details=None):
    """
    Audit existing walk-forward predictions.
    No model fitting or trading signals.
    """

    if predictions is None or predictions.empty:
        return {
            "status": "No predictions available.",
            "overall": pd.DataFrame(),
            "class_metrics": pd.DataFrame(),
            "fold_audit": pd.DataFrame(),
            "prediction_bias": pd.DataFrame(),
            "confusion_matrices": {},
        }

    required = ["outcome", "predicted_outcome"]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    data = predictions.copy()

    data["outcome"] = (
        data["outcome"].astype(str).str.upper()
    )

    data["predicted_outcome"] = (
        data["predicted_outcome"].astype(str).str.upper()
    )

    data = data[
        data["outcome"].isin(CLASSES)
        & data["predicted_outcome"].isin(CLASSES)
    ].copy()

    if data.empty:
        return {
            "status": "No valid class predictions.",
            "overall": pd.DataFrame(),
            "class_metrics": pd.DataFrame(),
            "fold_audit": pd.DataFrame(),
            "prediction_bias": pd.DataFrame(),
            "confusion_matrices": {},
        }

    group_columns = [
        col for col in [
            "timeframe_minutes",
            "horizon_minutes"
        ]
        if col in data.columns
    ]

    overall_rows = []
    class_rows = []
    confusion_matrices = {}

    grouped = (
        data.groupby(group_columns)
        if group_columns
        else [(("ALL",), data)]
    )

    for key, group in grouped:
        if not isinstance(key, tuple):
            key = (key,)

        matrix = _confusion_matrix(
            group["outcome"].tolist(),
            group["predicted_outcome"].tolist()
        )

        metrics = _classification_metrics(matrix)

        if not metrics:
            continue

        record = dict(zip(group_columns, key))
        record.update({
            name: value
            for name, value in metrics.items()
            if name not in [
                "class_metrics",
                "confusion_matrix"
            ]
        })

        overall_rows.append(record)

        class_table = metrics["class_metrics"].copy()

        for name, value in zip(group_columns, key):
            class_table[name] = value

        class_rows.append(class_table)

        confusion_matrices[key] = matrix

    overall = pd.DataFrame(overall_rows)

    class_metrics = (
        pd.concat(class_rows, ignore_index=True)
        if class_rows else pd.DataFrame()
    )

    bias_rows = []

    for label in CLASSES:
        actual_count = int(
            (data["outcome"] == label).sum()
        )

        predicted_count = int(
            (data["predicted_outcome"] == label).sum()
        )

        bias_rows.append({
            "class": label,
            "actual_count": actual_count,
            "predicted_count": predicted_count,
            "actual_percentage": (
                actual_count / len(data) * 100
            ),
            "predicted_percentage": (
                predicted_count / len(data) * 100
            ),
            "prediction_minus_actual": (
                predicted_count - actual_count
            ),
        })

    prediction_bias = pd.DataFrame(bias_rows)

    fold_audit = pd.DataFrame()

    if (
        fold_details is not None
        and not fold_details.empty
        and "fold" in fold_details.columns
    ):
        fold_audit = fold_details.copy()

        fold_audit["performance_status"] = np.where(
            fold_audit["balanced_accuracy"] >= 0.50,
            "Above 50% balanced accuracy",
            "Below 50% balanced accuracy"
        )

    return {
        "status": "Diagnostics completed.",
        "overall": overall,
        "class_metrics": class_metrics,
        "fold_audit": fold_audit,
        "prediction_bias": prediction_bias,
        "confusion_matrices": confusion_matrices,
    }
  
